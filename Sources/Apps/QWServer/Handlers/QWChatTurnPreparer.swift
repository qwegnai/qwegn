// QWChatTurnPreparer.swift — Deep module preparing chat prompts, system-message
// synthesis (JSON schema & forced tool choice), Jinja wire rendering, stop
// tokens, and token-level grammar/tool constraints for QWServer chat execution.

import Foundation
import QWCore
import QWEngine
import QWHead
import QWMM
import QWToken

/// Immutable prepared chat turn produced by `QWChatTurnPreparer`.
public struct QWPreparedChatPrompt: @unchecked Sendable {
    public let messages: [QWJson]
    public let templateOptions: QWChatTemplateOptions
    public let wire: String
    public let hasActiveTools: Bool
    public let shouldThink: Bool
    public let effectiveReasoningEffort: String?
    public let openingSystemPrompt: String?
    public let thinkingBudget: Int?
    public let startsInThinking: Bool
    public let isAssistantPrefill: Bool
    public let isConstrainedJson: Bool
    public let enforceJson: Bool
    public let jsonConstraint: QWStructuredOutputConstraint?
    public let innerConstraint: (any QWTokenConstraint)?
    public let activeConstraint: (any QWTokenConstraint)?
    public let stops: Set<Int>
    public let imEndTokenId: Int
    public let openThinkTokenId: Int?
    public let endThinkTokenId: Int
    public let endThinkCloseTag: String
    public let toolCallEnvelope: QWToolCallEnvelope
    public let userTextContainsImEnd: Bool
    public let customStopStrings: [String]
}

/// Pure, in-process chat turn preparer testable directly at its interface.
public enum QWChatTurnPreparer {

    /// Synthesizes system instructions, renders the chat template wire string,
    /// and builds token-level grammar or tool-call constraints for `request`.
    public static func preparePrompt(
        request: ChatCompletionRequest,
        config: QWEngineLifecycleActor.Config,
        chatTemplate: QWChatTemplate,
        tokenizer tok: QWTokenizer,
        descriptor: QWModelDescriptor,
        supportsTokenConstraints: Bool,
        memoryManifest: QWMemoryManifest? = nil,
        mountedVaultSet: QWMountedVaultSet? = nil,
        effectiveMaxNewTokens: Int? = nil
    ) throws -> QWPreparedChatPrompt {
        try preparePrompt(
            request: request,
            config: config,
            chatTemplate: chatTemplate,
            tokenizer: tok,
            specialTokensFallback: descriptor.specialTokens,
            vocabularySize: descriptor.vocab,
            supportsTokenConstraints: supportsTokenConstraints,
            memoryManifest: memoryManifest,
            mountedVaultSet: mountedVaultSet,
            effectiveMaxNewTokens: effectiveMaxNewTokens,
            descriptor: descriptor
        )
    }

    /// Synthesizes system instructions, renders the chat template wire string,
    /// and builds token-level grammar or tool-call constraints for `request`.
    public static func preparePrompt(
        request: ChatCompletionRequest,
        config: QWEngineLifecycleActor.Config,
        chatTemplate: QWChatTemplate,
        tokenizer tok: QWTokenizer,
        specialTokensFallback: QWModelSpecialTokens = QWModelSpecialTokens(),
        vocabularySize: Int,
        supportsTokenConstraints: Bool,
        memoryManifest: QWMemoryManifest? = nil,
        mountedVaultSet: QWMountedVaultSet? = nil,
        effectiveMaxNewTokens: Int? = nil,
        descriptor: QWModelDescriptor? = nil
    ) throws -> QWPreparedChatPrompt {
        let fmtType = request.responseFormatType
        let isAssistantPrefill = request.isAssistantPrefill
        let streamPolicy = QWChatPolicyResolver.resolveStreamPolicy(
            for: request,
            defaultEnableThinking: config.enableThinking,
            defaultMaxTokens: config.maxTokens,
            modelMaxLength: config.modelMaxLength,
            supportsThinkingTags: chatTemplate.supportsThinkingTags,
            overrideMaxNewTokens: effectiveMaxNewTokens,
            templateHandlesReasoningEffort: chatTemplate.handlesReasoningEffortInTemplate,
            defaultReasoningEffort: config.reasoningEffort
        )
        let hasActiveTools = streamPolicy.hasActiveTools
        let shouldThink = streamPolicy.shouldThink
        let thinkingBudget = streamPolicy.thinkingBudget

        var extraSystemLines: [String] = []
        if let fmtType, (fmtType == "json_schema" || fmtType == "json_object") {
            let nested = request.responseFormat?.get("json_schema").get("schema") ?? .undefined
            let schemaVal = nested.isUndefined ? (request.responseFormat?.get("schema") ?? .undefined) : nested
            let schemaEncoder = JSONEncoder()
            schemaEncoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            if fmtType == "json_schema", !schemaVal.isUndefined,
               let data = try? schemaEncoder.encode(schemaVal),
               let rawSchemaStr = String(data: data, encoding: .utf8) {
                let schemaStr = rawSchemaStr
                    .replacingOccurrences(of: "<", with: "\\u003c")
                    .replacingOccurrences(of: ">", with: "\\u003e")
                extraSystemLines.append(
                    "When providing your final answer (not calling a tool), you MUST output ONLY a single raw, valid JSON object conforming strictly to this JSON Schema (include all required properties with their exact types, no additional properties beyond the schema, no markdown code fences, and no prose):\n\(schemaStr)"
                )
            } else {
                extraSystemLines.append(
                    "When providing your final answer (not calling a tool), you MUST output ONLY a single raw, valid JSON object (no markdown code fences and no prose)."
                )
            }
        }
        if hasActiveTools, let forcedTool = request.forcedToolChoiceName {
            if !chatTemplate.usesStandardToolCallHint {
                if forcedTool.isEmpty {
                    extraSystemLines.append("You MUST call at least one of the provided tools in this response.")
                } else {
                    extraSystemLines.append("You MUST call the tool '\(forcedTool)' in this response.")
                }
            } else {
                if forcedTool.isEmpty {
                    extraSystemLines.append("You MUST call at least one of the provided tools in this response using <tool_call>.")
                } else {
                    extraSystemLines.append("You MUST call the tool '\(forcedTool)' in this response using <tool_call>.")
                }
            }
            if request.parallelToolCalls == false {
                extraSystemLines.append("Call at most ONE tool in this response; do not emit multiple tool calls.")
            }
        }

        var msgs = request.toQWJsonMessages()
        if let descriptor {
            let videoInputs = request.extractVideoInputs()
            let fallbackCounts = videoInputs.map { QWVideoDecoder.resolvedFallbackFrameCount(for: $0) }
            var vidCursor = 0
            for idx in msgs.indices {
                guard case .object(var pairs) = msgs[idx],
                      let contentIdx = pairs.firstIndex(where: { $0.0 == "content" }),
                      case .string(let rawContent) = pairs[contentIdx].1,
                      (rawContent.contains(QWMultimodalTagResolver.canonicalImageMarker)
                       || rawContent.contains(QWMultimodalTagResolver.canonicalVideoMarker)) else {
                    continue
                }
                let markerCount = max(0, rawContent.components(
                    separatedBy: QWMultimodalTagResolver.canonicalVideoMarker
                ).count - 1)
                let sliceEnd = min(fallbackCounts.count, vidCursor + markerCount)
                let msgCounts = vidCursor < sliceEnd ? Array(fallbackCounts[vidCursor..<sliceEnd]) : []
                vidCursor += markerCount
                let normalized = QWMultimodalTagResolver.normalizeMediaMarkers(
                    in: rawContent,
                    tokenizer: tok,
                    descriptor: descriptor,
                    videoFallbackFrameCounts: msgCounts
                )
                if normalized != rawContent {
                    pairs[contentIdx].1 = .string(normalized)
                    msgs[idx] = .object(pairs)
                }
            }
        }
        if let manifest = memoryManifest {
            Self.applyMemoryVaultAndTailDelta(
                to: &msgs,
                manifest: manifest,
                mountedVaultSet: mountedVaultSet,
                isAssistantPrefill: isAssistantPrefill
            )
        }
        if !config.systemPrompt.isEmpty {
            let hasSystem = request.messages.contains(where: {
                let r = $0.role.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                return r == "system" || r == "developer"
            })
            if !hasSystem {
                msgs.insert(.object([("role", .string("system")), ("content", .string(config.systemPrompt))]), at: 0)
            }
        }
        if !extraSystemLines.isEmpty {
            let extraBlock = extraSystemLines.joined(separator: "\n\n")
            if let first = msgs.first, case .string(let r) = first.get("role"), r == "system",
               case .string(let existing) = first.get("content") {
                let combined = existing.isEmpty ? extraBlock : (existing + "\n\n" + extraBlock)
                msgs[0] = .object([("role", .string("system")), ("content", .string(combined))])
            } else {
                msgs.insert(.object([("role", .string("system")), ("content", .string(extraBlock))]), at: 0)
            }
        }

        var tplOpts = QWChatTemplateOptions()
        tplOpts.addGenerationPrompt = true
        tplOpts.enableThinking = .bool(shouldThink)
        tplOpts.reasoning = .bool(shouldThink)
        var resolvedEffort: String? = nil
        if shouldThink {
            let effort = request.effectiveReasoningEffort(
                defaultValue: config.reasoningEffort,
                supportedEfforts: chatTemplate.supportedReasoningEfforts
            )
            resolvedEffort = effort
            tplOpts.reasoningEffort = .string(effort)
        } else if chatTemplate.supportedReasoningEfforts?.contains("none") == true {
            resolvedEffort = "none"
            tplOpts.reasoningEffort = .string("none")
        }
        let openingSystemPrompt: String? = {
            for msg in request.messages {
                let r = msg.role.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if r == "system" || r == "developer" {
                    return msg.extractTextContent()
                }
                break
            }
            return nil
        }()
        if hasActiveTools, let tools = request.tools {
            tplOpts.tools = .array(tools)
        }

        let grammar = try QWStructuredOutput.grammar(for: request)
        let toolCallEnvelope = chatTemplate.toolCallEnvelope
        let toolCallOpenTokens: [Int] = {
            guard hasActiveTools else { return [] }
            if let single = tok.tokenId(for: toolCallEnvelope.openTag) {
                return [single]
            }
            if (toolCallEnvelope != .standard || chatTemplate.rawSource.contains(toolCallEnvelope.openTag)),
               let multi = try? tok.encode(toolCallEnvelope.openTag, addSpecialTokens: false),
               !multi.isEmpty {
                return multi
            }
            if toolCallEnvelope != .standard,
               let fallback = tok.tokenId(for: QWToolCallEnvelope.standard.openTag) {
                return [fallback]
            }
            return []
        }()
        let enforceJson = grammar != nil && supportsTokenConstraints
            && (!hasActiveTools || !toolCallOpenTokens.isEmpty)
        if grammar != nil && !enforceJson && QWStructuredOutput.isStrict(request) {
            throw QWJSONSchemaError("strict json_schema needs an engine with constrained decoding")
        }
        let isConstrainedJson = (fmtType == "json_schema" || fmtType == "json_object") && !enforceJson
            && !hasActiveTools && !shouldThink && !isAssistantPrefill && !(request.logprobs ?? false)

        var wire: String
        if isAssistantPrefill, let lastMsg = request.messages.last {
            let prefixMsgs = Array(msgs.dropLast())
            wire = try chatTemplate.render(messages: prefixMsgs, options: tplOpts)
            if chatTemplate.isInkling2Template {
                wire += "<|message_model|><|content_text|>"
            } else if chatTemplate.isChannelProtocol {
                wire += " to=user<|message|>"
            }
            wire += lastMsg.extractTextContent()
        } else {
            wire = try chatTemplate.render(messages: msgs, options: tplOpts)
            if chatTemplate.isInkling2Template && !shouldThink && (!hasActiveTools || enforceJson || isConstrainedJson) {
                wire += "<|message_model|><|content_text|>"
            } else if chatTemplate.isChannelProtocol && !shouldThink && (!hasActiveTools || enforceJson || isConstrainedJson) {
                wire += " to=user<|message|>"
            }
            if isConstrainedJson {
                wire += "{"
            }
        }

        let specialTokens = tok.resolveSpecialTokens(fallback: specialTokensFallback)
        var stops: Set<Int> = specialTokens.defaultStopTokenIds
        if chatTemplate.isInkling2Template && !shouldThink && !hasActiveTools,
           let endMsgId = tok.tokenId(for: "<|end_message|>") {
            stops.insert(endMsgId)
        }
        let imEndTokenId = specialTokens.imEndTokenId
        let openThinkTokenId = chatTemplate.thinkOpenTag.flatMap { tok.tokenId(for: $0) }
        let endThinkTokenId = chatTemplate.thinkCloseTag.flatMap { tok.tokenId(for: $0) }
            ?? specialTokens.endThinkTokenId
        let startsInThinking = shouldThink
            && (chatTemplate.thinkOpenTag.map { wire.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix($0) } ?? false)
        let endThinkCloseTag: String = {
            if let piece = tok.piece(endThinkTokenId), QWChatStreamParser.isThinkCloseTag(piece) {
                return piece
            }
            return chatTemplate.thinkCloseTag ?? "</think>"
        }()
        let imEndMarker = tok.piece(imEndTokenId) ?? "<|im_end|>"
        let userTextContainsImEnd = request.messages.contains { $0.extractTextContent().contains(imEndMarker) }
        if userTextContainsImEnd {
            stops.remove(imEndTokenId)
        }
        let resolvedToolEndToken: Int? = tok.tokenId(for: toolCallEnvelope.closeTag)
            ?? (toolCallEnvelope == .standard ? tok.tokenId(for: QWToolCallEnvelope.standard.closeTag) : nil)
        let forceToolOnly = request.forcedToolChoiceName != nil && hasActiveTools && supportsTokenConstraints
            && !toolCallEnvelope.closeTag.isEmpty && request.allActiveTools != nil && !toolCallOpenTokens.isEmpty
        let canComposeTool = hasActiveTools && supportsTokenConstraints && !toolCallEnvelope.closeTag.isEmpty
            && request.allActiveTools != nil && !toolCallOpenTokens.isEmpty
        let table: QWJSONTokenTable? = (enforceJson || canComposeTool)
            ? QWStructuredOutput.tokenTable(for: tok, vocabulary: vocabularySize)
            : nil
        var builtToolConstraint: QWToolCallConstraint?
        if canComposeTool, let table, let tools = request.allActiveTools {
            let requireNow = request.forcedToolChoiceName != nil
            let startsThinkingForTool = requireNow ? startsInThinking : false
            builtToolConstraint = QWToolCallConstraint(
                tools: tools, forcedToolName: request.forcedToolChoiceName,
                table: table, toolCallOpenTokens: toolCallOpenTokens,
                toolCallEndToken: resolvedToolEndToken,
                toolCallCloseTag: toolCallEnvelope.closeTag,
                requireToolCall: requireNow,
                startsInThinking: startsThinkingForTool, endThinkToken: endThinkTokenId,
                endThinkCloseTag: endThinkCloseTag)
        }
        var builtConstraint: QWStructuredOutputConstraint?
        if enforceJson, !forceToolOnly, let grammar, let table {
            var constraintStops = specialTokens.defaultStopTokenIds
            if chatTemplate.isInkling2Template, let endMsgId = tok.tokenId(for: "<|end_message|>") {
                constraintStops.insert(endMsgId)
            }
            let constraintEndThink = (chatTemplate.isInkling2Template ? tok.tokenId(for: "<|content_text|>") : nil)
                ?? endThinkTokenId
            let constraint = QWStructuredOutputConstraint(
                grammar: grammar, table: table, stopTokens: constraintStops,
                startsInThinking: startsInThinking, endThinkToken: constraintEndThink,
                endThinkCloseTag: endThinkCloseTag,
                toolCallOpenTokens: toolCallOpenTokens,
                toolCallConstraint: builtToolConstraint)
            if isAssistantPrefill, let lastMsg = request.messages.last {
                try constraint.consumePrefix(lastMsg.extractTextContent())
            }
            builtConstraint = constraint
        }
        let jsonConstraint = builtConstraint
        let innerConstraint: (any QWTokenConstraint)? = jsonConstraint ?? builtToolConstraint
        let activeConstraint: (any QWTokenConstraint)?
        if let thinkingBudget, shouldThink {
            activeConstraint = QWChatPolicyResolver.makeThinkingBudgetConstraint(
                maxThinkingTokens: thinkingBudget,
                endThinkTokenId: endThinkTokenId,
                endThinkCloseTag: endThinkCloseTag,
                startsInThinking: startsInThinking,
                openThinkTokenId: openThinkTokenId,
                vocabularySize: vocabularySize,
                tokenizer: tok,
                supportsTokenConstraints: supportsTokenConstraints,
                inner: innerConstraint,
                emitPostEndThinkNewlines: innerConstraint == nil
            ) ?? innerConstraint
        } else {
            activeConstraint = innerConstraint
        }
        let customStopStrings: [String] = (request.ignoreEos == true)
            ? []
            : (request.stop ?? []).filter { !$0.isEmpty }

        return QWPreparedChatPrompt(
            messages: msgs,
            templateOptions: tplOpts,
            wire: wire,
            hasActiveTools: hasActiveTools,
            shouldThink: shouldThink,
            effectiveReasoningEffort: resolvedEffort,
            openingSystemPrompt: openingSystemPrompt,
            thinkingBudget: thinkingBudget,
            startsInThinking: startsInThinking,
            isAssistantPrefill: isAssistantPrefill,
            isConstrainedJson: isConstrainedJson,
            enforceJson: enforceJson,
            jsonConstraint: jsonConstraint,
            innerConstraint: innerConstraint,
            activeConstraint: activeConstraint,
            stops: stops,
            imEndTokenId: imEndTokenId,
            openThinkTokenId: openThinkTokenId,
            endThinkTokenId: endThinkTokenId,
            endThinkCloseTag: endThinkCloseTag,
            toolCallEnvelope: toolCallEnvelope,
            userTextContainsImEnd: userTextContainsImEnd,
            customStopStrings: customStopStrings
        )
    }

    /// Injects causal Vault recalls on user and active tool turns and appends any external
    /// working-tree delta to the final message so historical prefix tokens never shift.
    private static func applyMemoryVaultAndTailDelta(
        to msgs: inout [QWJson],
        manifest: QWMemoryManifest,
        mountedVaultSet: QWMountedVaultSet?,
        isAssistantPrefill: Bool
    ) {
        let hasVaultFiles = manifest.files.contains(where: { !$0.inCortex })
            || (mountedVaultSet.map { $0.packs.count > 1 } ?? false)
        var seenVaultPaths: Set<String> = []
        var agentModifiedPaths: Set<String> = []
        var priorDeltaDigests: [String: String] = [:]
        var lastAssistantToolQuery = ""
        var transcriptPrefix = ""
        var cumulativeVaultRecallTokens = 0

        let lastEligibleTailIdx: Int? = {
            guard !isAssistantPrefill else { return nil }
            for i in msgs.indices.reversed() {
                let r = role(of: msgs[i])
                if r == "user" || r == "tool" { return i }
            }
            return nil
        }()

        for idx in msgs.indices {
            let msgRole = role(of: msgs[idx])
            let msgText = textContent(of: msgs[idx])
            transcriptPrefix += "\u{1F}\(idx):\(msgRole):\(msgText)"
            if msgRole == "assistant" {
                lastAssistantToolQuery = extractAssistantToolStepContext(
                    from: msgs[idx],
                    manifest: manifest,
                    seenVaultPaths: &seenVaultPaths,
                    agentModifiedPaths: &agentModifiedPaths
                )
                continue
            }
            let isLastToolOfStep = (msgRole == "tool")
                && ((idx == msgs.count - 1) || (role(of: msgs[idx + 1]) != "tool"))
            let isRecallTurn = (msgRole == "user") || isLastToolOfStep
            guard isRecallTurn else { continue }

            let isHistoricalTurn = (lastEligibleTailIdx == nil) || (idx < lastEligibleTailIdx!)
            if hasVaultFiles && !msgText.contains("<|memory_vault_recall|>") {
                let queryText = (msgRole == "user")
                    ? msgText
                    : (lastAssistantToolQuery + "\n" + String(msgText.prefix(1500)))
                if msgRole == "tool" { lastAssistantToolQuery = "" }
                let remainingVaultBudget = QWMemoryVault.defaultConversationVaultRecallTokenBudget - cumulativeVaultRecallTokens
                let turnRecallBudget = min(QWMemoryVault.defaultVaultRecallTokenBudget, remainingVaultBudget)
                if turnRecallBudget >= 256 {
                    let recall = QWMemoryVault.recallTurnContext(
                        query: queryText,
                        manifest: manifest,
                        vaultSet: mountedVaultSet,
                        excludedPaths: seenVaultPaths,
                        maxTokens: turnRecallBudget,
                        preserveHistoricalSnapshot: isHistoricalTurn
                    )
                    if !recall.isEmpty {
                        seenVaultPaths.formUnion(recall.recalledFiles)
                        cumulativeVaultRecallTokens += max(1, recall.estimatedTokens)
                        msgs[idx] = appendingContent(recall.recallBlock, to: msgs[idx])
                    }
                }
            } else if msgRole == "tool" {
                lastAssistantToolQuery = ""
            }

            if !msgText.contains("<|memory_delta|>") {
                let turnKey = QWMemoryVault.turnFingerprint(transcriptPrefix)
                let tailDelta = QWMemoryVault.resolveTurnTailDelta(
                    manifest: manifest,
                    turnKey: turnKey,
                    excludingPaths: agentModifiedPaths.union(seenVaultPaths),
                    priorDiskDigests: priorDeltaDigests,
                    isHistorical: isHistoricalTurn
                )
                if !tailDelta.deltaBlock.isEmpty {
                    msgs[idx] = appendingContent(tailDelta.deltaBlock, to: msgs[idx])
                }
                for (path, digest) in tailDelta.diskDigests {
                    priorDeltaDigests[path] = digest
                }
            }
        }
    }

    private static func extractAssistantToolStepContext(
        from msg: QWJson,
        manifest: QWMemoryManifest,
        seenVaultPaths: inout Set<String>,
        agentModifiedPaths: inout Set<String>
    ) -> String {
        var queryParts: [String] = []
        let content = textContent(of: msg)
        if !content.isEmpty { queryParts.append(String(content.prefix(600))) }
        if case .string(let reasoning) = msg.get("reasoning_content"), !reasoning.isEmpty {
            queryParts.append(String(reasoning.suffix(600)))
        }
        guard case .array(let calls) = msg.get("tool_calls") else {
            return queryParts.joined(separator: "\n")
        }
        for call in calls {
            let fnObj = call.get("function")
            let fnName: String
            if case .string(let n) = fnObj.get("name") { fnName = n.lowercased() } else { fnName = "" }
            let argsObj = fnObj.get("arguments")
            var rawPath: String?
            for key in ["path", "file_path", "TargetFile", "file"] {
                if case .string(let p) = argsObj.get(key), !p.isEmpty {
                    rawPath = p
                    break
                }
            }
            if let rawPath {
                queryParts.append(rawPath)
                if let rel = resolveManifestRelativePath(rawPath, in: manifest) {
                    if ["read_file", "write_file", "patch", "edit_file", "replace_in_file"].contains(fnName) {
                        seenVaultPaths.insert(rel)
                    }
                    if ["write_file", "patch", "edit_file", "replace_in_file"].contains(fnName) {
                        agentModifiedPaths.insert(rel)
                    }
                }
            }
            for key in ["command", "pattern", "query", "symbol"] {
                if case .string(let val) = argsObj.get(key), !val.isEmpty {
                    queryParts.append(String(val.prefix(400)))
                }
            }
        }
        return queryParts.joined(separator: "\n")
    }

    private static func resolveManifestRelativePath(_ rawPath: String, in manifest: QWMemoryManifest) -> String? {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let rootPrefix = manifest.rootPath.hasSuffix("/") ? manifest.rootPath : (manifest.rootPath + "/")
        let candidate: String
        if trimmed.hasPrefix(rootPrefix) {
            candidate = String(trimmed.dropFirst(rootPrefix.count))
        } else if trimmed.hasPrefix("./") {
            candidate = String(trimmed.dropFirst(2))
        } else {
            candidate = trimmed
        }
        if manifest.files.contains(where: { $0.relativePath == candidate }) {
            return candidate
        }
        return manifest.files.first(where: { candidate.hasSuffix("/" + $0.relativePath) })?.relativePath
    }

    private static func role(of msg: QWJson) -> String {
        if case .string(let r) = msg.get("role") { return r }
        return ""
    }

    private static func textContent(of msg: QWJson) -> String {
        if case .string(let s) = msg.get("content") { return s }
        return ""
    }

    private static func appendingContent(_ suffix: String, to message: QWJson) -> QWJson {
        guard !suffix.isEmpty, case .object(var pairs) = message else { return message }
        for idx in pairs.indices where pairs[idx].0 == "content" {
            if case .string(let existing) = pairs[idx].1 {
                pairs[idx].1 = .string(existing + suffix)
                return .object(pairs)
            } else if case .null = pairs[idx].1 {
                pairs[idx].1 = .string(suffix)
                return .object(pairs)
            }
        }
        pairs.append(("content", .string(suffix)))
        return .object(pairs)
    }
}
