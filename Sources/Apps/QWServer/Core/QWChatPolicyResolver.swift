// QWChatPolicyResolver.swift — Consolidated thinking, stream parser, sampling,
// token-constraint budget, and prefix-cache/speculation policy resolution.

import Foundation
import QWCore
import QWDecision
import QWEngine
import QWHead
import QWToken

public struct QWServerContextLengthError: Error, CustomStringConvertible, Sendable {
    public let promptTokens: Int
    public let maxContext: Int

    public init(promptTokens: Int, maxContext: Int) {
        self.promptTokens = promptTokens
        self.maxContext = maxContext
    }

    public var description: String {
        "This model's maximum context length is \(maxContext) tokens. However, your messages resulted in \(promptTokens) tokens. Please reduce the length of the messages."
    }
}

/// Resolved thinking enablement and token-budget policy for a chat turn.
public struct QWChatThinkingPolicy: Sendable, Equatable {
    public let shouldThink: Bool
    public let thinkingBudget: Int?

    public init(shouldThink: Bool, thinkingBudget: Int?) {
        self.shouldThink = shouldThink
        self.thinkingBudget = thinkingBudget
    }
}

/// Consolidated endpoint parser and template gating policy for a chat turn.
public struct QWChatStreamPolicy: Sendable, Equatable {
    public let hasActiveTools: Bool
    public let isJsonResponseFormat: Bool
    public let allowToolCalls: Bool
    public let shouldThink: Bool
    public let thinkingBudget: Int?
    public let allowReasoningTags: Bool

    public init(
        hasActiveTools: Bool,
        isJsonResponseFormat: Bool,
        allowToolCalls: Bool,
        shouldThink: Bool,
        thinkingBudget: Int?,
        allowReasoningTags: Bool
    ) {
        self.hasActiveTools = hasActiveTools
        self.isJsonResponseFormat = isJsonResponseFormat
        self.allowToolCalls = allowToolCalls
        self.shouldThink = shouldThink
        self.thinkingBudget = thinkingBudget
        self.allowReasoningTags = allowReasoningTags
    }
}

/// Resolved context and max-new-token generation budget for a request.
public struct QWChatBudgetResolution: Sendable, Equatable {
    public let effectiveMaxContext: Int
    public let requestedMaxNew: Int
    public let clampedMaxNew: Int

    public init(effectiveMaxContext: Int, requestedMaxNew: Int, clampedMaxNew: Int) {
        self.effectiveMaxContext = effectiveMaxContext
        self.requestedMaxNew = requestedMaxNew
        self.clampedMaxNew = clampedMaxNew
    }
}

/// Merged sampling parameters and provenance label for logging.
public struct QWChatSamplingResolution: Sendable {
    public let parameters: QWSamplingParameters
    public let hasRequestOverride: Bool
    public let sourceLabel: String

    public init(parameters: QWSamplingParameters, hasRequestOverride: Bool, sourceLabel: String) {
        self.parameters = parameters
        self.hasRequestOverride = hasRequestOverride
        self.sourceLabel = sourceLabel
    }
}

/// Resolved KV prefix-cache retention and exact-speculation flags.
public struct QWChatCachePolicy: Sendable, Equatable {
    public let usePrefixCache: Bool
    public let cacheSalt: String?
    public let retainPrefixLength: Int?
    public let exactSpeculation: Bool

    public init(
        usePrefixCache: Bool,
        cacheSalt: String?,
        retainPrefixLength: Int?,
        exactSpeculation: Bool
    ) {
        self.usePrefixCache = usePrefixCache
        self.cacheSalt = cacheSalt
        self.retainPrefixLength = retainPrefixLength
        self.exactSpeculation = exactSpeculation
    }
}

/// Single authority for chat/completion policy resolution across handlers, preparers, and engine execution.
public enum QWChatPolicyResolver {

    private static let effortThinkingCaps: [String: Int] = [
        "low": 256, "min": 256, "minimal": 256, "light": 256, "fast": 256, "quick": 256,
        "medium": 1024, "mid": 1024, "med": 1024, "normal": 1024, "auto": 1024, "default": 1024,
        "high": 4096, "xhigh": 8192, "max": 8192, "maximum": 8192, "deep": 8192,
    ]

    private static let templateEffortSafetyCaps: [String: Int] = [
        "low": 1024, "min": 1024, "minimal": 1024, "light": 1024, "fast": 1024, "quick": 1024,
        "medium": 2048, "mid": 2048, "med": 2048, "normal": 2048,
        "high": 6144, "xhigh": 10240, "max": 10240, "maximum": 10240, "deep": 10240,
    ]

    public static func thinkingCap(forEffort raw: String?) -> Int? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !trimmed.isEmpty else {
            return nil
        }
        return effortThinkingCaps[trimmed]
    }

    public static func isAutoReasoningEffort(_ raw: String?) -> Bool {
        raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "auto"
    }

    public static func buildAutoEffortRouterPrompt(messages: [ChatMessage]) -> String? {
        guard let lastUserIdx = messages.lastIndex(where: { $0.role.lowercased() == "user" }) else {
            return nil
        }
        let latestUser = messages[lastUserIdx].extractTextContent().trimmingCharacters(in: .whitespacesAndNewlines)
        guard !latestUser.isEmpty else { return nil }
        let priorTurns: [(idx: Int, role: String, text: String)] = messages[..<lastUserIdx].enumerated().compactMap { idx, msg in
            let role = msg.role.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard role != "system" else { return nil }
            let snippet = msg.extractTextContent().trimmingCharacters(in: .whitespacesAndNewlines)
            guard !snippet.isEmpty else { return nil }
            return (idx: idx, role: role, text: snippet)
        }
        if latestUser.count < 160, !priorTurns.isEmpty {
            let tail = Array(priorTurns.suffix(2))
            let anchorUser = priorTurns.last(where: { $0.role == "user" && $0.text.count >= 40 })
                ?? priorTurns.first(where: { $0.role == "user" })
            var priorLines: [String] = []
            if let anchor = anchorUser, !tail.contains(where: { $0.idx == anchor.idx }) {
                priorLines.append("user: \(String(anchor.text.prefix(480)))")
            }
            for item in tail {
                priorLines.append("\(item.role): \(String(item.text.prefix(240)))")
            }
            let combined = priorLines.joined(separator: "\n")
            return String("Prior context:\n\(combined)\n\nCurrent request:\n\(latestUser)".prefix(1200))
        }
        return String(latestUser.prefix(1200))
    }

    public static func resolvedStickyTemplateEffort(fallbackEffort: String?) -> String {
        guard let raw = fallbackEffort?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !raw.isEmpty, raw != "auto", raw != "default" else {
            return "xhigh"
        }
        if effortThinkingCaps[raw] != nil { return raw }
        return normalizeReasoningEffort(raw, fallback: "xhigh")
    }

    public static func estimateContextTokens(for request: ChatCompletionRequest) -> Int {
        var totalUtf8Bytes = 0
        var mediaTokens = 0
        for msg in request.messages {
            totalUtf8Bytes += msg.extractTextContent().utf8.count
            if let reasoning = msg.reasoningContent {
                totalUtf8Bytes += reasoning.utf8.count
            }
            if let toolCalls = msg.toolCalls {
                for tc in toolCalls {
                    totalUtf8Bytes += tc.function.name.utf8.count
                    totalUtf8Bytes += tc.function.arguments.utf8.count
                    totalUtf8Bytes += 32
                }
            }
            if let content = msg.content {
                mediaTokens += content.imageUrls.count * 1024
                mediaTokens += content.videoInputs.count * 2048
            }
        }
        if let tools = request.tools {
            for tool in tools {
                totalUtf8Bytes += estimatedJsonUtf8Bytes(tool)
            }
        }
        return max(1, (totalUtf8Bytes / 4) + mediaTokens)
    }

    private static func estimatedJsonUtf8Bytes(_ value: QWJson) -> Int {
        switch value {
        case .undefined, .null:
            return 4
        case .bool:
            return 5
        case .int, .double:
            return 8
        case .string(let s):
            return s.utf8.count + 2
        case .array(let items):
            var bytes = 2
            for item in items {
                bytes += estimatedJsonUtf8Bytes(item) + 1
            }
            return bytes
        case .object(let pairs):
            var bytes = 2
            for (key, val) in pairs {
                bytes += key.utf8.count + 4
                bytes += estimatedJsonUtf8Bytes(val)
            }
            return bytes
        }
    }

    public static func resolveAutoDecisionRoute(
        from routeRes: QWRouteTurnResult,
        confidenceThreshold: Double = 0.70,
        costlyRiskThreshold: Double = 0.70,
        fallbackEffort: String? = nil
    ) -> (effort: String, headerValue: String, reason: String, applyEffort: Bool) {
        let confStr = String(format: "%.2f", routeRes.confidence)
        let effort = routeRes.recommendedEffort
        if routeRes.stickyGuardApplied {
            let preservedEffort: String
            if let raw = fallbackEffort?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
               !raw.isEmpty {
                if raw == "auto" {
                    preservedEffort = "xhigh"
                } else if effortThinkingCaps[raw] != nil {
                    preservedEffort = raw
                } else {
                    preservedEffort = effort
                }
            } else {
                preservedEffort = effort
            }
            let header = preservedEffort == effort
                ? "sticky->\(preservedEffort) (\(confStr))"
                : "sticky->\(preservedEffort) (\(confStr), budget=\(effort))"
            return (effort, header, "sticky", false)
        }
        if routeRes.confidence < confidenceThreshold && routeRes.costlyRisk < costlyRiskThreshold {
            let chosenEffort: String
            if let raw = fallbackEffort?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
               !raw.isEmpty,
               raw != "auto",
               effortThinkingCaps[raw] != nil {
                chosenEffort = raw
            } else {
                chosenEffort = effort
            }
            return (chosenEffort, "\(routeRes.difficulty)->\(chosenEffort) (\(confStr), fallback)", "fallback", true)
        }
        return (effort, "\(routeRes.difficulty)->\(effort) (\(confStr))", "override", true)
    }

    public struct AutoSamplingBucket: Sendable, Equatable {
        public let temperature: Double
        public let topP: Double
        public let label: String
    }

    public static func resolveAutoSamplingBucket(
        from routeRes: QWRouteTurnResult,
        hasTools: Bool,
        confidenceThreshold: Double = 0.70,
        baseTemperature: Double? = nil
    ) -> AutoSamplingBucket? {
        guard routeRes.mode != .off else { return nil }
        guard routeRes.confidence >= confidenceThreshold else { return nil }
        if let base = baseTemperature, base <= 0.0 || base >= 0.8 {
            return nil
        }
        let dom = routeRes.domain.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let diff = routeRes.difficulty.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let raw: AutoSamplingBucket
        if hasTools || dom == "code" || dom == "math" || dom == "tool" {
            raw = AutoSamplingBucket(temperature: 0.2, topP: 0.95, label: "precise")
        } else if dom == "creative" {
            raw = AutoSamplingBucket(temperature: 0.8, topP: 0.95, label: "creative")
        } else if diff == "deep" {
            raw = AutoSamplingBucket(temperature: 0.5, topP: 0.95, label: "reasoning")
        } else {
            raw = AutoSamplingBucket(temperature: 0.4, topP: 0.95, label: "balanced")
        }
        guard let base = baseTemperature else { return raw }
        let floor = min(base, (base * 0.7 * 100.0).rounded() / 100.0)
        return AutoSamplingBucket(temperature: max(raw.temperature, floor), topP: raw.topP, label: raw.label)
    }

    public static func normalizeReasoningEffort(
        _ raw: String?,
        fallback: String = "xhigh",
        supportedEfforts: Set<String>? = nil
    ) -> String {
        if let allowed = supportedEfforts {
            let activeAllowed = allowed.filter { $0 != "off" && $0 != "none" && $0 != "no_think" }
            if !activeAllowed.isEmpty {
                func pick(_ candidate: String?) -> String? {
                    guard let trimmed = candidate?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                          !trimmed.isEmpty,
                          trimmed != "auto",
                          trimmed != "default" else {
                        return nil
                    }
                    if activeAllowed.contains(trimmed) { return trimmed }
                    let preferences: [String]
                    switch trimmed {
                    case "xhigh", "max", "maximum", "deep":
                        preferences = ["xhigh", "max", "high", "medium", "low"]
                    case "high":
                        preferences = ["high", "max", "xhigh", "medium", "low"]
                    case "medium", "mid", "med", "normal":
                        preferences = ["medium", "high", "low", "max", "xhigh"]
                    case "low", "min", "minimal", "light", "fast", "quick", "none", "off", "no_think", "false", "disabled", "disable":
                        preferences = ["low", "medium", "high", "max", "xhigh"]
                    default:
                        preferences = []
                    }
                    return preferences.first(where: { activeAllowed.contains($0) })
                }
                return pick(raw)
                    ?? pick(fallback)
                    ?? ["xhigh", "max", "high", "medium", "low"].first(where: { activeAllowed.contains($0) })
                    ?? activeAllowed.sorted().first
                    ?? "xhigh"
            }
        }
        let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        switch trimmed {
        case "xhigh", "high", "max", "maximum", "deep":
            return "xhigh"
        case "medium", "mid", "med", "normal":
            return "medium"
        case "low", "min", "minimal", "light", "fast", "quick", "none", "off", "false", "disabled", "disable":
            return "low"
        default:
            let trimmedFallback = fallback.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if trimmedFallback.isEmpty || trimmedFallback == trimmed || trimmedFallback == "auto" || trimmedFallback == "default" {
                return "xhigh"
            }
            return normalizeReasoningEffort(trimmedFallback, fallback: "xhigh")
        }
    }

    public static func effectiveEnableThinking(for request: ChatCompletionRequest, defaultValue: Bool) -> Bool {
        if request.isAssistantPrefill { return false }
        let kwargThinking = request.chatTemplateKwargs?.enableThinking ?? request.chatTemplateKwargs?.reasoning
        if let fmtType = request.responseFormatType, (fmtType == "json_object" || fmtType == "json_schema") {
            return request.enableThinking ?? kwargThinking ?? request.reasoning?.enabled ?? false
        }
        if let explicit = request.enableThinking ?? kwargThinking ?? request.reasoning?.enabled {
            return explicit
        }
        if let effort = request.rawReasoningEffort?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !effort.isEmpty {
            return !(effort == "none" || effort == "off" || effort == "no_think" || effort == "false" || effort == "disabled" || effort == "disable")
        }
        if let budget = request.reasoningBudget { return budget > 0 }
        return defaultValue
    }

    public static func reservedThinkingBudget(
        maxNewTokens: Int,
        clampedFallback: Bool = false,
        hasActiveTools: Bool = false
    ) -> Int? {
        let maxNew = max(0, maxNewTokens)
        if maxNew <= 32 {
            return clampedFallback ? max(1, maxNew / 2) : nil
        }
        let reserve: Int
        if (hasActiveTools && maxNew >= 2048) || maxNew >= 4096 {
            reserve = min(2048, max(1024, maxNew / 8))
        } else {
            reserve = min(256, max(16, maxNew / 4))
        }
        return max(16, maxNew - reserve)
    }

    public static func resolveThinkingPolicy(
        for request: ChatCompletionRequest,
        defaultEnableThinking: Bool,
        defaultMaxTokens: Int,
        modelMaxLength: Int? = nil,
        overrideMaxNewTokens: Int? = nil,
        templateHandlesReasoningEffort: Bool = false,
        defaultReasoningEffort: String? = nil
    ) -> QWChatThinkingPolicy {
        guard effectiveEnableThinking(for: request, defaultValue: defaultEnableThinking) else {
            return QWChatThinkingPolicy(shouldThink: false, thinkingBudget: nil)
        }
        let fmtType = request.responseFormatType
        let isJsonFormat = fmtType == "json_object" || fmtType == "json_schema"
        let hasActiveTools = !(request.allActiveTools?.isEmpty ?? true) && !request.isToolChoiceNone
        let maxNew = max(
            0,
            overrideMaxNewTokens ?? request.maxTokens ?? request.maxCompletionTokens ?? modelMaxLength ?? defaultMaxTokens
        )
        let reserved = reservedThinkingBudget(maxNewTokens: maxNew, hasActiveTools: hasActiveTools)
        if request.reasoningBudget == nil && reserved == nil && !request.hasExplicitThinkingSetting && !isJsonFormat {
            return QWChatThinkingPolicy(shouldThink: false, thinkingBudget: nil)
        }
        if request.reasoningBudget == nil {
            let effortSource = request.rawReasoningEffort ?? (templateHandlesReasoningEffort ? defaultReasoningEffort : nil)
            if let raw = effortSource?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
               let cap = templateHandlesReasoningEffort ? templateEffortSafetyCaps[raw] : effortThinkingCaps[raw] {
                let budget = reserved.map { min(cap, $0) } ?? max(1, min(cap, maxNew / 2))
                return QWChatThinkingPolicy(shouldThink: true, thinkingBudget: budget)
            }
            if !request.hasExplicitThinkingSetting || isJsonFormat {
                if let reserved {
                    return QWChatThinkingPolicy(shouldThink: true, thinkingBudget: reserved)
                }
                return isJsonFormat
                    ? QWChatThinkingPolicy(shouldThink: true, thinkingBudget: max(1, maxNew / 2))
                    : QWChatThinkingPolicy(shouldThink: false, thinkingBudget: nil)
            }
            return QWChatThinkingPolicy(shouldThink: true, thinkingBudget: reserved)
        }
        return QWChatThinkingPolicy(shouldThink: true, thinkingBudget: request.reasoningBudget.map { max(0, $0) })
    }

    /// Resolves unified tool, JSON-format, thinking, and parser-tag policies across endpoints and preparers.
    public static func resolveStreamPolicy(
        for request: ChatCompletionRequest,
        defaultEnableThinking: Bool,
        defaultMaxTokens: Int,
        modelMaxLength: Int? = nil,
        supportsThinkingTags: Bool,
        thinkingExplicitlyDisabled: Bool = false,
        overrideMaxNewTokens: Int? = nil,
        templateHandlesReasoningEffort: Bool = false,
        defaultReasoningEffort: String? = nil
    ) -> QWChatStreamPolicy {
        let hasActiveTools = !(request.allActiveTools?.isEmpty ?? true) && !request.isToolChoiceNone
        let fmtType = request.responseFormatType
        let isJsonResponseFormat = (fmtType == "json_schema" || fmtType == "json_object") && !hasActiveTools
        let thinking = resolveThinkingPolicy(
            for: request,
            defaultEnableThinking: defaultEnableThinking,
            defaultMaxTokens: defaultMaxTokens,
            modelMaxLength: modelMaxLength,
            overrideMaxNewTokens: overrideMaxNewTokens,
            templateHandlesReasoningEffort: templateHandlesReasoningEffort,
            defaultReasoningEffort: defaultReasoningEffort
        )
        let shouldThink = thinking.shouldThink && supportsThinkingTags && !thinkingExplicitlyDisabled
        let thinkingBudget = (supportsThinkingTags && !thinkingExplicitlyDisabled) ? thinking.thinkingBudget : nil
        let allowReasoningTags = (!isJsonResponseFormat || shouldThink) && !thinkingExplicitlyDisabled
        return QWChatStreamPolicy(
            hasActiveTools: hasActiveTools,
            isJsonResponseFormat: isJsonResponseFormat,
            allowToolCalls: hasActiveTools,
            shouldThink: shouldThink,
            thinkingBudget: thinkingBudget,
            allowReasoningTags: allowReasoningTags
        )
    }

    public static func capToolCalls(
        _ calls: [ToolCall]?,
        parallelToolCalls: Bool?,
        maxToolCalls: Int? = nil
    ) -> [ToolCall]? {
        guard let calls, !calls.isEmpty else { return nil }
        var limit = calls.count
        if parallelToolCalls == false { limit = min(limit, 1) }
        if let maxToolCalls { limit = min(limit, max(0, maxToolCalls)) }
        let sliced = Array(calls.prefix(limit))
        return sliced.isEmpty ? nil : sliced
    }

    public static func effectiveContextBudget(configMaxContext: Int, backendContextBudget: Int) -> Int {
        min(configMaxContext, backendContextBudget > 0 ? backendContextBudget : configMaxContext)
    }

    public static func resolveChatBudget(
        for request: ChatCompletionRequest,
        promptTokenCount: Int,
        config: QWEngineLifecycleActor.Config,
        backendContextBudget: Int
    ) throws -> QWChatBudgetResolution {
        let effectiveMaxContext = effectiveContextBudget(
            configMaxContext: config.maxContext,
            backendContextBudget: backendContextBudget
        )
        guard promptTokenCount < effectiveMaxContext else {
            throw QWServerContextLengthError(promptTokens: promptTokenCount, maxContext: effectiveMaxContext)
        }
        let requestedMaxNew = request.maxTokens ?? request.maxCompletionTokens
            ?? config.modelMaxLength.map { max(1, $0 - promptTokenCount) }
            ?? config.maxTokens
        let clampedMaxNew = min(requestedMaxNew, max(1, effectiveMaxContext - promptTokenCount))
        return QWChatBudgetResolution(
            effectiveMaxContext: effectiveMaxContext,
            requestedMaxNew: requestedMaxNew,
            clampedMaxNew: clampedMaxNew
        )
    }

    public static func makeThinkingBudgetConstraint(
        maxThinkingTokens: Int,
        endThinkTokenId: Int,
        endThinkCloseTag: String? = nil,
        startsInThinking: Bool = true,
        openThinkTokenId: Int? = nil,
        vocabularySize: Int,
        tokenizer: QWTokenizer,
        supportsTokenConstraints: Bool,
        inner: (any QWTokenConstraint)?,
        emitPostEndThinkNewlines: Bool = true
    ) -> QWThinkingBudgetConstraint? {
        if tokenizer.tokenId(for: "<|content_thinking|>") != nil {
            return nil
        }
        let resolvedPiece = tokenizer.piece(endThinkTokenId)
        let hasKnownEndThink = (resolvedPiece.map { QWChatStreamParser.isThinkCloseTag($0) } ?? false)
            || (endThinkCloseTag.flatMap { tokenizer.tokenId(for: $0) } != nil)
        guard supportsTokenConstraints,
              endThinkTokenId >= 0,
              endThinkTokenId < vocabularySize,
              (hasKnownEndThink || endThinkTokenId != QWModelSpecialTokens().endThinkTokenId) else {
            return nil
        }
        let tokenBytes = QWStructuredOutput.tokenBytes(for: tokenizer, vocabulary: vocabularySize)
        var newlineTokenId: Int? = nil
        var postEndThinkTokenIds: [Int] = []
        var softCloseGraceTokens = 0
        if maxThinkingTokens >= 128 {
            if let encodedNL = try? tokenizer.encode("\n", addSpecialTokens: false),
               encodedNL.count == 1,
               let nlId = encodedNL.first,
               nlId >= 0, nlId < vocabularySize, nlId != endThinkTokenId,
               nlId < tokenBytes.count, tokenBytes[nlId] == [0x0A] {
                newlineTokenId = nlId
            } else {
                for (idx, bytes) in tokenBytes.prefix(vocabularySize).enumerated()
                where idx != endThinkTokenId && bytes == [0x0A] {
                    newlineTokenId = idx
                    break
                }
            }
            if emitPostEndThinkNewlines {
                if let encodedDoubleNL = try? tokenizer.encode("\n\n", addSpecialTokens: false),
                   (1...2).contains(encodedDoubleNL.count),
                   encodedDoubleNL.allSatisfy({ $0 >= 0 && $0 < vocabularySize && $0 != endThinkTokenId && $0 < tokenBytes.count }),
                   encodedDoubleNL.flatMap({ tokenBytes[$0] ?? [] }) == [0x0A, 0x0A] {
                    postEndThinkTokenIds = encodedDoubleNL
                } else if let nl = newlineTokenId {
                    postEndThinkTokenIds = [nl, nl]
                }
            }
            softCloseGraceTokens = min(32, max(8, maxThinkingTokens / 16))
        }
        return QWThinkingBudgetConstraint(
            maxThinkingTokens: maxThinkingTokens,
            endThinkTokenId: endThinkTokenId,
            endThinkCloseTag: endThinkCloseTag,
            startsInThinking: startsInThinking,
            openThinkTokenId: openThinkTokenId,
            vocabularySize: vocabularySize,
            tokenBytes: tokenBytes,
            inner: inner,
            newlineTokenId: newlineTokenId,
            postEndThinkTokenIds: postEndThinkTokenIds,
            softCloseGraceTokens: softCloseGraceTokens
        )
    }

    public static func resolveActiveConstraint(
        prepared: QWPreparedChatPrompt,
        request: ChatCompletionRequest,
        didHealPeel: Bool,
        healConstraint: (any QWTokenConstraint)?,
        requestedMaxNew: Int,
        clampedMaxNew: Int,
        tokenizer: QWTokenizer,
        vocabularySize: Int,
        supportsTokenConstraints: Bool
    ) -> (any QWTokenConstraint)? {
        if !didHealPeel, prepared.shouldThink, request.reasoningBudget == nil,
           clampedMaxNew < requestedMaxNew,
           let clampedBudget = reservedThinkingBudget(
               maxNewTokens: clampedMaxNew,
               clampedFallback: true,
               hasActiveTools: prepared.hasActiveTools
           ) {
            if let existing = prepared.thinkingBudget, clampedBudget >= existing {
                return healConstraint
            }
            let effectiveBudget = prepared.thinkingBudget.map { min($0, clampedBudget) } ?? clampedBudget
            if let constraint = makeThinkingBudgetConstraint(
                maxThinkingTokens: effectiveBudget,
                endThinkTokenId: prepared.endThinkTokenId,
                endThinkCloseTag: prepared.endThinkCloseTag,
                startsInThinking: prepared.startsInThinking,
                openThinkTokenId: prepared.openThinkTokenId,
                vocabularySize: vocabularySize,
                tokenizer: tokenizer,
                supportsTokenConstraints: supportsTokenConstraints,
                inner: prepared.innerConstraint,
                emitPostEndThinkNewlines: prepared.innerConstraint == nil
            ) {
                return constraint
            }
        }
        return healConstraint
    }

    public static func resolveSampling(
        temperature: Double?,
        topP: Double?,
        topK: Int?,
        repetitionPenalty: Double?,
        seed: Int?,
        config: QWEngineLifecycleActor.Config
    ) -> QWChatSamplingResolution {
        let parameters = config.samplingParameters.merging(
            temperature: temperature,
            topP: topP,
            topK: topK,
            repetitionPenalty: repetitionPenalty,
            seed: seed
        )
        let hasOverride = temperature != nil || topP != nil || topK != nil
            || repetitionPenalty != nil || seed != nil
        let sourceLabel = hasOverride
            ? "request override"
            : QWEngineLifecycleActor.samplingParamsSourceLabel(config.sourceSummary)
        return QWChatSamplingResolution(
            parameters: parameters,
            hasRequestOverride: hasOverride,
            sourceLabel: sourceLabel
        )
    }

    public static func resolveSampling(
        for request: ChatCompletionRequest,
        config: QWEngineLifecycleActor.Config
    ) -> QWChatSamplingResolution {
        resolveSampling(
            temperature: request.temperature,
            topP: request.topP,
            topK: request.topK,
            repetitionPenalty: request.repetitionPenalty,
            seed: request.seed,
            config: config
        )
    }

    public static func resolveSampling(
        for request: CompletionRequest,
        config: QWEngineLifecycleActor.Config
    ) -> QWChatSamplingResolution {
        resolveSampling(
            temperature: request.temperature,
            topP: request.topP,
            topK: request.topK,
            repetitionPenalty: request.repetitionPenalty,
            seed: request.seed,
            config: config
        )
    }

    public static func resolveCacheAndSpeculation(
        for request: ChatCompletionRequest,
        systemPrefixTokenCount: Int?,
        penultimateTurnTokenCount: Int? = nil,
        totalPromptTokens: Int? = nil,
        firstVisualTokenOffset: Int,
        isConstrainedJson: Bool,
        hasExplicitSeed: Bool,
        isGreedy: Bool = false
    ) -> QWChatCachePolicy {
        let usePrefixCache = request.effectiveCachePrompt
        let cacheSalt = request.effectiveCacheSalt
        let ceiling = min(firstVisualTokenOffset, totalPromptTokens.map { max(0, $0 - 4) } ?? Int.max)
        let retainPrefixLength: Int?
        if usePrefixCache, let pen = penultimateTurnTokenCount, pen >= 128, pen < ceiling {
            retainPrefixLength = pen
        } else if usePrefixCache, let sys = systemPrefixTokenCount, sys >= 128, sys < firstVisualTokenOffset {
            retainPrefixLength = sys
        } else {
            retainPrefixLength = nil
        }
        let exactSpeculation = isConstrainedJson || hasExplicitSeed || isGreedy || request.effectiveExactSpeculation
        return QWChatCachePolicy(
            usePrefixCache: usePrefixCache,
            cacheSalt: cacheSalt,
            retainPrefixLength: retainPrefixLength,
            exactSpeculation: exactSpeculation
        )
    }

    public static func buildLedgerConfig(
        request: ChatCompletionRequest,
        config: QWEngineLifecycleActor.Config,
        hasMountedManifest: Bool,
        trace: QWRequestTraceContext? = nil
    ) -> [String: String] {
        var out: [String: String] = [
            "kvMode": String(describing: config.kvMode),
            "mtpDrafts": String(config.mtpDrafts),
            "speculative": config.speculativeDecodingEnabled ? "on" : "off",
            "cachePrompt": request.effectiveCachePrompt ? "on" : "off",
            "memPack": hasMountedManifest ? "mounted" : (request.effectiveUseMemoryPack ? "auto" : "off"),
            "route": trace?.route ?? "/v1/chat/completions",
            "client": trace?.client ?? QWClientIdentity.resolve(headers: request.httpHeaders ?? [:]).client
        ]
        if let peer = trace?.peerHost { out["peer"] = peer }
        if let sid = request.effectiveSessionId { out["sessionId"] = sid }
        if let preset = request.effectivePresetId { out["preset"] = preset }
        if let salt = request.effectiveCacheSalt { out["cacheKey"] = salt }
        if request.effectiveExactSpeculation { out["exactSpec"] = "on" }
        if let user = request.effectiveUser { out["user"] = user }
        return out
    }
}
