import Foundation
import Jinja
import QWCore
import QWToken

public struct QWChatTemplateOptions: Sendable {
    public var addGenerationPrompt = true
    public var tools: QWJson = .undefined
    public var reasoningEffort: QWJson = .undefined
    public var enableThinking: QWJson = .undefined
    public var reasoning: QWJson = .undefined
    public var preserveThinking: QWJson = .undefined
    public var addVisionId = false

    public init() {}
}

public enum QWChatTemplateError: Error, CustomStringConvertible, Sendable {
    case emptyConversation

    public var description: String {
        switch self {
        case .emptyConversation:
            return "Cannot apply chat template to an empty conversation"
        }
    }
}

public struct QWChatTemplate: Sendable {
    private let template: Template
    private let tokenizerContext: [String: QWJson]
    public let rawSource: String
    public let isInkling2Template: Bool
    public let isChannelProtocol: Bool
    private let usesGlobalSettingProtocol: Bool
    private let usesHyV4Protocol: Bool
    public let toolCallEnvelope: QWToolCallEnvelope
    public let thinkOpenTag: String?
    public let thinkCloseTag: String?
    public let supportsThinkingTags: Bool
    public let defaultsToThinking: Bool
    public let prefillsThinkingOpenTag: Bool
    public let supportedReasoningEfforts: Set<String>?
    public let handlesReasoningEffortInTemplate: Bool
    public var usesStandardToolCallHint: Bool { !isInkling2Template && toolCallEnvelope == .standard }

    public init(source: String, tokenizerContext: [String: QWJson] = [:]) throws {
        let normalizedSource = Self.normalizePythonJinjaSyntax(source)
        let compiledTemplate = try Template(normalizedSource, with: Template.Options(lstripBlocks: true, trimBlocks: true))
        self.template = compiledTemplate
        self.tokenizerContext = tokenizerContext
        self.rawSource = source
        self.isInkling2Template = source.contains("<|content_thinking|>") && source.contains("<|message_model|>")
        self.isChannelProtocol = source.contains("<|start|>") && source.contains("<|message|>") && source.contains("<|eom|>")
        self.usesGlobalSettingProtocol = source.contains("<|ernie:im_start|>") && source.contains("<ernie:global_setting>")
        self.usesHyV4Protocol = source.contains("<｜hy_start") && source.contains("<｜hy_middle")
        self.toolCallEnvelope = QWToolCallEnvelope.detect(in: normalizedSource)
        let detectedThink = self.usesHyV4Protocol
            ? (open: "<think:opensource>", close: "</think:opensource>")
            : Self.detectThinkTags(in: normalizedSource)
        self.thinkOpenTag = detectedThink?.open
        self.thinkCloseTag = detectedThink?.close
        self.supportsThinkingTags = Self.supportsThinkingTags(inNormalizedSource: normalizedSource, detectedThink: detectedThink)
        let efforts = Self.detectSupportedReasoningEfforts(in: normalizedSource)
            ?? Self.probeSupportedReasoningEfforts(
                source: normalizedSource, template: compiledTemplate, tokenizerContext: tokenizerContext
            )
        self.supportedReasoningEfforts = efforts
        self.handlesReasoningEffortInTemplate = Self.detectHandlesReasoningEffort(
            source: normalizedSource,
            template: compiledTemplate,
            tokenizerContext: tokenizerContext,
            supportedEfforts: efforts,
            usesGlobalSettingProtocol: self.usesGlobalSettingProtocol,
            usesHyV4Protocol: self.usesHyV4Protocol
        )
        self.prefillsThinkingOpenTag = Self.detectPrefillsThinkingOpenTag(
            template: compiledTemplate, tokenizerContext: tokenizerContext,
            openTag: detectedThink?.open, supportedEfforts: efforts,
            usesGlobalSettingProtocol: self.usesGlobalSettingProtocol,
            usesHyV4Protocol: self.usesHyV4Protocol
        )
        self.defaultsToThinking = Self.detectDefaultsToThinking(
            template: compiledTemplate,
            tokenizerContext: tokenizerContext,
            supportsThinkingTags: self.supportsThinkingTags,
            usesGlobalSettingProtocol: self.usesGlobalSettingProtocol,
            usesHyV4Protocol: self.usesHyV4Protocol,
            isInkling2Template: self.isInkling2Template,
            isChannelProtocol: self.isChannelProtocol
        )
    }

    public static func supportsThinkingTags(inSource source: String) -> Bool {
        let normalized = normalizePythonJinjaSyntax(source)
        return supportsThinkingTags(inNormalizedSource: normalized, detectedThink: detectThinkTags(in: normalized))
    }

    private static func supportsThinkingTags(
        inNormalizedSource normalized: String,
        detectedThink: (open: String, close: String)?
    ) -> Bool {
        let isInkling2 = normalized.contains("<|content_thinking|>") && normalized.contains("<|message_model|>")
        let isChannel = normalized.contains("<|start|>") && normalized.contains("<|message|>") && normalized.contains("<|eom|>")
        let isHyV4 = normalized.contains("<｜hy_start") && normalized.contains("<｜hy_middle")
        return detectedThink != nil || isInkling2 || isChannel || isHyV4
    }

    /// Probes `chat_template.jinja` or `tokenizer_config.json` in `packPath` without compiling Jinja or loading weights.
    public static func detectSupportsThinkingTags(atPackPath packPath: String) -> Bool? {
        guard let source = loadTemplateSource(atPackPath: packPath) else { return nil }
        return supportsThinkingTags(inSource: source)
    }

    /// Probes whether the pack's chat template enables thinking by default when `enable_thinking` is omitted.
    public static func detectDefaultEnableThinking(atPackPath packPath: String) -> Bool? {
        guard let source = loadTemplateSource(atPackPath: packPath),
              let tpl = try? QWChatTemplate(source: source) else {
            return nil
        }
        return tpl.defaultsToThinking
    }

    private static func loadTemplateSource(atPackPath packPath: String) -> String? {
        let expanded = packPath.trimmingCharacters(in: .whitespacesAndNewlines).expandingTildePath
        guard !expanded.isEmpty else { return nil }
        let fm = FileManager.default
        guard fm.fileExists(atPath: expanded) else { return nil }
        let assets = QWModelRoot(url: URL(fileURLWithPath: expanded)).assets
        let jinjaURL = assets.appendingPathComponent("chat_template.jinja")
        if fm.fileExists(atPath: jinjaURL.path),
           let source = try? String(contentsOf: jinjaURL, encoding: .utf8) {
            return source
        }
        let tokCfgURL = assets.appendingPathComponent("tokenizer_config.json")
        guard fm.fileExists(atPath: tokCfgURL.path),
              let data = try? Data(contentsOf: tokCfgURL),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rawTemplate = obj["chat_template"] else {
            return nil
        }
        if let str = rawTemplate as? String {
            return str
        }
        if let entries = rawTemplate as? [[String: Any]], !entries.isEmpty {
            let selected = entries.first(where: { ($0["name"] as? String) == "default" })
                ?? (entries.count == 1 ? entries[0] : nil)
            if let str = selected?["template"] as? String {
                return str
            }
        }
        return nil
    }

    private static func detectThinkTags(in source: String) -> (open: String, close: String)? {
        if let regex = try? NSRegularExpression(pattern: #"</?((?:[A-Za-z0-9_]+:)?think(?::[A-Za-z0-9_]+)?)>"#),
           let match = regex.firstMatch(in: source, range: NSRange(source.startIndex..<source.endIndex, in: source)),
           let nameRange = Range(match.range(at: 1), in: source) {
            let tagName = String(source[nameRange])
            return ("<\(tagName)>", "</\(tagName)>")
        }
        if source.contains("[THINK]") || source.contains("[/THINK]") {
            return ("[THINK]", "[/THINK]")
        }
        return nil
    }

    private static func detectPrefillsThinkingOpenTag(
        template: Template,
        tokenizerContext: [String: QWJson],
        openTag: String?,
        supportedEfforts: Set<String>?,
        usesGlobalSettingProtocol: Bool,
        usesHyV4Protocol: Bool
    ) -> Bool {
        if usesHyV4Protocol { return true }
        guard let openTag, !openTag.isEmpty else { return false }
        let effort = QWChatPolicyResolver.normalizeReasoningEffort(
            "high", fallback: "xhigh", supportedEfforts: supportedEfforts
        )
        if usesGlobalSettingProtocol {
            var opts = QWChatTemplateOptions()
            opts.addGenerationPrompt = true
            opts.enableThinking = .bool(true)
            opts.reasoning = .bool(true)
            opts.reasoningEffort = .string(effort)
            let msg: QWJson = .object([("role", .string("user")), ("content", .string("hi"))])
            guard let rendered = try? Self.renderErnie(messages: [msg], options: opts) else { return true }
            return rendered.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix(openTag)
        }
        var ctx = tokenizerContext.mapValues(Self.value(from:))
        ctx["__qw_dict"] = .function(Self.pythonCompatibleDict)
        ctx["messages"] = .array([.object(["role": .string("user"), "content": .string("hi")])])
        ctx["add_generation_prompt"] = .boolean(true)
        ctx["tools"] = .undefined
        ctx["enable_thinking"] = .boolean(true)
        ctx["reasoning"] = .boolean(true)
        ctx["reasoning_effort"] = .string(effort)
        ctx["preserve_thinking"] = .undefined
        ctx["add_vision_id"] = .boolean(false)
        guard let rendered = try? template.render(ctx) else { return true }
        return rendered.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix(openTag)
    }

    private static func detectDefaultsToThinking(
        template: Template,
        tokenizerContext: [String: QWJson],
        supportsThinkingTags: Bool,
        usesGlobalSettingProtocol: Bool,
        usesHyV4Protocol: Bool,
        isInkling2Template: Bool,
        isChannelProtocol: Bool
    ) -> Bool {
        if !supportsThinkingTags { return false }
        if usesGlobalSettingProtocol || usesHyV4Protocol || isInkling2Template || isChannelProtocol {
            return true
        }
        var base = tokenizerContext.mapValues(Self.value(from:))
        base["__qw_dict"] = .function(Self.pythonCompatibleDict)
        base["messages"] = .array([.object(["role": .string("user"), "content": .string("hi")])])
        base["add_generation_prompt"] = .boolean(true)
        base["tools"] = .undefined
        base["reasoning_effort"] = .undefined
        base["preserve_thinking"] = .undefined
        base["add_vision_id"] = .boolean(false)

        var ctxDef = base
        ctxDef["enable_thinking"] = .undefined
        ctxDef["reasoning"] = .undefined
        var ctxOn = base
        ctxOn["enable_thinking"] = .boolean(true)
        ctxOn["reasoning"] = .boolean(true)
        var ctxOff = base
        ctxOff["enable_thinking"] = .boolean(false)
        ctxOff["reasoning"] = .boolean(false)

        guard let rDef = try? template.render(ctxDef),
              let rOn = try? template.render(ctxOn),
              let rOff = try? template.render(ctxOff) else {
            return true
        }
        return !(rOn != rOff && rDef == rOff)
    }

    private static func detectSupportedReasoningEfforts(in source: String) -> Set<String>? {
        guard let guardRe = try? NSRegularExpression(
                  pattern: #"[A-Za-z0-9_]*reasoning_effort\s+not\s+in\s*[\(\[\{]([^\)\]\}]+)[\)\]\}]"#
              ),
              let itemRe = try? NSRegularExpression(pattern: #"['"]([A-Za-z0-9_.-]+)['"]"#),
              let match = guardRe.firstMatch(in: source, range: NSRange(source.startIndex..<source.endIndex, in: source)),
              let tupleRange = Range(match.range(at: 1), in: source) else {
            return nil
        }
        let tupleSlice = String(source[tupleRange])
        let items = itemRe.matches(in: tupleSlice, range: NSRange(tupleSlice.startIndex..<tupleSlice.endIndex, in: tupleSlice))
            .compactMap { m -> String? in
                guard let r = Range(m.range(at: 1), in: tupleSlice) else { return nil }
                return String(tupleSlice[r]).lowercased()
            }
        return items.isEmpty ? nil : Set(items)
    }

    private static func probeSupportedReasoningEfforts(
        source: String,
        template: Template,
        tokenizerContext: [String: QWJson]
    ) -> Set<String>? {
        guard source.contains("reasoning_effort"), source.contains("raise_exception") else {
            return nil
        }
        let candidates = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
        var base = tokenizerContext.mapValues(Self.value(from:))
        base["__qw_dict"] = .function(Self.pythonCompatibleDict)
        base["messages"] = .array([.object(["role": .string("user"), "content": .string("hi")])])
        base["add_generation_prompt"] = .boolean(true)
        base["tools"] = .undefined
        base["enable_thinking"] = .boolean(true)
        base["reasoning"] = .boolean(true)
        base["preserve_thinking"] = .undefined
        base["add_vision_id"] = .boolean(false)
        var accepted: Set<String> = []
        for eff in candidates {
            var ctx = base
            ctx["reasoning_effort"] = .string(eff)
            if (try? template.render(ctx)) != nil {
                accepted.insert(eff)
            }
        }
        return (!accepted.isEmpty && accepted.count < candidates.count) ? accepted : nil
    }

    private static func detectHandlesReasoningEffort(
        source: String,
        template: Template,
        tokenizerContext: [String: QWJson],
        supportedEfforts: Set<String>?,
        usesGlobalSettingProtocol: Bool,
        usesHyV4Protocol: Bool
    ) -> Bool {
        if usesHyV4Protocol { return false }
        if usesGlobalSettingProtocol { return true }
        guard source.contains("reasoning_effort") else { return false }
        let lowEff = QWChatPolicyResolver.normalizeReasoningEffort(
            "low", fallback: "low", supportedEfforts: supportedEfforts
        )
        var highEff = QWChatPolicyResolver.normalizeReasoningEffort(
            "high", fallback: "xhigh", supportedEfforts: supportedEfforts
        )
        if highEff == lowEff {
            highEff = QWChatPolicyResolver.normalizeReasoningEffort(
                "max", fallback: "xhigh", supportedEfforts: supportedEfforts
            )
        }
        guard lowEff != highEff else { return false }
        var base = tokenizerContext.mapValues(Self.value(from:))
        base["__qw_dict"] = .function(Self.pythonCompatibleDict)
        base["messages"] = .array([.object(["role": .string("user"), "content": .string("hi")])])
        base["add_generation_prompt"] = .boolean(true)
        base["tools"] = .undefined
        base["enable_thinking"] = .boolean(true)
        base["reasoning"] = .boolean(true)
        base["preserve_thinking"] = .undefined
        base["add_vision_id"] = .boolean(false)
        var ctxLow = base; ctxLow["reasoning_effort"] = .string(lowEff)
        var ctxHigh = base; ctxHigh["reasoning_effort"] = .string(highEff)
        guard let rLow = try? template.render(ctxLow),
              let rHigh = try? template.render(ctxHigh) else {
            return false
        }
        return rLow != rHigh
    }

    /// Resolves `requested` (falling back to `fallback`) against `supportedReasoningEfforts` when declared by the template.
    public func resolveReasoningEffort(_ requested: String?, fallback: String = "xhigh") -> String {
        QWChatPolicyResolver.normalizeReasoningEffort(
            requested, fallback: fallback, supportedEfforts: supportedReasoningEfforts
        )
    }

    public func tokenizerTokenString(_ key: String) -> String? {
        guard case .string(let token) = tokenizerContext[key], !token.isEmpty else { return nil }
        return token
    }

    /// Normalizes Python Jinja2 syntax (`m.content.0`, `call` variables, and `namespace(items=...)`
    /// attributes shadowed by `swift-jinja` dictionary methods) outside string literals.
    private static func normalizePythonJinjaSyntax(_ source: String) -> String {
        var source = source
        if let genRegex = try? NSRegularExpression(pattern: #"\{%-?\s*/?(?:end)?generation\s*-?%\}"#) {
            let r = NSRange(source.startIndex..<source.endIndex, in: source)
            source = genRegex.stringByReplacingMatches(in: source, range: r, withTemplate: "")
        }
        if let leadingRange = source.range(of: #"^[ \t\r\n]+(?=\{[{%#]-)"#, options: .regularExpression) {
            source.removeSubrange(leadingRange)
        }
        let shadowedNSPairs = Self.detectShadowedNamespaceAttributes(in: source)
        guard let intAttrRegex = try? NSRegularExpression(pattern: #"(\b[A-Za-z_][A-Za-z0-9_]*|\])\.([0-9]+)\b"#),
              let callIdentRegex = try? NSRegularExpression(pattern: #"\bcall\b"#),
              let dictCallRegex = try? NSRegularExpression(pattern: #"(?<![A-Za-z0-9_.])dict(\s*\()"#),
              let dictUnpackPairRegex = try? NSRegularExpression(
                  pattern: #"([,(]\s*)\*\*\s*\{\s*([^:{}]+?)\s*:\s*([^:{}]+?)\s*\}"#
              ),
              let dictUnpackRegex = try? NSRegularExpression(pattern: #"([,(]\s*)\*\*(\s*\{)"#),
              let nsKwargRegex = try? NSRegularExpression(
                  pattern: #"(?<![!<>=\w.])(items|keys|values|get)(\s*=(?!=))"#
              ) else {
            return source
        }
        let hasCallBlock = source.contains("endcall")
        let nsMemberRegexes: [(NSRegularExpression, String)] = shadowedNSPairs.compactMap { nsVar, attr in
            let escVar = NSRegularExpression.escapedPattern(for: nsVar)
            let escAttr = NSRegularExpression.escapedPattern(for: attr)
            guard let re = try? NSRegularExpression(pattern: "\\b\(escVar)\\.\(escAttr)\\b(?!\\s*\\()") else {
                return nil
            }
            return (re, "\(nsVar).__qw_ns_\(attr)")
        }
        var inNamespaceSetTag = false
        func rewriteCodeSegment(_ segment: Substring, isStatementHead: Bool) -> String {
            var current = String(segment)
            if isStatementHead && !shadowedNSPairs.isEmpty,
               current.range(of: #"^[-+]?\s*set\s+[A-Za-z_][A-Za-z0-9_]*\s*=\s*namespace\s*\("#, options: .regularExpression) != nil {
                inNamespaceSetTag = true
            }
            for _ in 0..<8 {
                let range = NSRange(current.startIndex..<current.endIndex, in: current)
                let next = intAttrRegex.stringByReplacingMatches(in: current, range: range, withTemplate: "$1[$2]")
                if next == current { break }
                current = next
            }
            if !shadowedNSPairs.isEmpty {
                if inNamespaceSetTag {
                    let range = NSRange(current.startIndex..<current.endIndex, in: current)
                    current = nsKwargRegex.stringByReplacingMatches(
                        in: current, range: range, withTemplate: "__qw_ns_$1$2"
                    )
                }
                for (re, replacement) in nsMemberRegexes {
                    let range = NSRange(current.startIndex..<current.endIndex, in: current)
                    current = re.stringByReplacingMatches(in: current, range: range, withTemplate: replacement)
                }
            }
            if !hasCallBlock {
                let range = NSRange(current.startIndex..<current.endIndex, in: current)
                current = callIdentRegex.stringByReplacingMatches(in: current, range: range, withTemplate: "__qw_call")
            } else if !isStatementHead || current.range(of: #"^[-+]?\s*call\b"#, options: .regularExpression) == nil {
                let range = NSRange(current.startIndex..<current.endIndex, in: current)
                current = callIdentRegex.stringByReplacingMatches(in: current, range: range, withTemplate: "__qw_call")
            }
            let dictRange = NSRange(current.startIndex..<current.endIndex, in: current)
            current = dictCallRegex.stringByReplacingMatches(in: current, range: dictRange, withTemplate: "__qw_dict$1")
            let pairRange = NSRange(current.startIndex..<current.endIndex, in: current)
            current = dictUnpackPairRegex.stringByReplacingMatches(
                in: current, range: pairRange, withTemplate: "$1[[$2, $3]]"
            )
            let unpackRange = NSRange(current.startIndex..<current.endIndex, in: current)
            current = dictUnpackRegex.stringByReplacingMatches(in: current, range: unpackRange, withTemplate: "$1$2")
            return current
        }

        var out = ""
        out.reserveCapacity(source.count)
        var i = source.startIndex
        var inTag = false
        var isStatementHead = false
        var tagClose = ""
        var codeStart = source.startIndex

        while i < source.endIndex {
            if !inTag {
                let rest = source[i...]
                if rest.hasPrefix("{{") || rest.hasPrefix("{%") {
                    out += source[codeStart..<i]
                    tagClose = rest.hasPrefix("{{") ? "}}" : "%}"
                    isStatementHead = (tagClose == "%}")
                    let tagOpenEnd = source.index(i, offsetBy: 2)
                    out += source[i..<tagOpenEnd]
                    i = tagOpenEnd
                    codeStart = i
                    inTag = true
                    continue
                }
                if rest.hasPrefix("{#") {
                    out += source[codeStart..<i]
                    if let commentEnd = rest.range(of: "#}")?.upperBound {
                        out += source[i..<commentEnd]
                        i = commentEnd
                        codeStart = i
                        continue
                    }
                    out += source[i...]
                    return out
                }
                i = source.index(after: i)
                continue
            }

            let ch = source[i]
            if ch == "\"" || ch == "'" {
                out += rewriteCodeSegment(source[codeStart..<i], isStatementHead: isStatementHead)
                isStatementHead = false
                let quoteStart = i
                var escaped = false
                i = source.index(after: i)
                while i < source.endIndex {
                    let c = source[i]
                    if escaped {
                        escaped = false
                    } else if c == "\\" {
                        escaped = true
                    } else if c == ch {
                        i = source.index(after: i)
                        break
                    }
                    i = source.index(after: i)
                }
                out += source[quoteStart..<i]
                codeStart = i
                continue
            }

            if source[i...].hasPrefix(tagClose) {
                out += rewriteCodeSegment(source[codeStart..<i], isStatementHead: isStatementHead)
                isStatementHead = false
                inNamespaceSetTag = false
                let tagEnd = source.index(i, offsetBy: 2)
                out += source[i..<tagEnd]
                i = tagEnd
                codeStart = i
                inTag = false
                continue
            }
            i = source.index(after: i)
        }
        if codeStart < source.endIndex {
            out += inTag
                ? rewriteCodeSegment(source[codeStart..<source.endIndex], isStatementHead: isStatementHead)
                : String(source[codeStart..<source.endIndex])
        }
        return out
    }

    private static func detectShadowedNamespaceAttributes(in source: String) -> [(String, String)] {
        guard source.contains("namespace(") || source.contains("namespace ("),
              let headRegex = try? NSRegularExpression(
                  pattern: #"\bset\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*namespace\s*\("#
              ),
              let kwRegex = try? NSRegularExpression(pattern: #"\b(items|keys|values|get)\s*="#) else {
            return []
        }
        var pairs: [(String, String)] = []
        let fullRange = NSRange(source.startIndex..<source.endIndex, in: source)
        for m in headRegex.matches(in: source, range: fullRange) {
            guard let varRange = Range(m.range(at: 1), in: source),
                  let callEnd = Range(m.range, in: source)?.upperBound else { continue }
            let nsVar = String(source[varRange])
            var idx = callEnd
            var depth = 1
            while idx < source.endIndex && depth > 0 {
                let ch = source[idx]
                if ch == "(" { depth += 1 }
                else if ch == ")" { depth -= 1 }
                idx = source.index(after: idx)
            }
            let argSlice = String(source[callEnd..<idx])
            let argRange = NSRange(argSlice.startIndex..<argSlice.endIndex, in: argSlice)
            for km in kwRegex.matches(in: argSlice, range: argRange) {
                guard let attrRange = Range(km.range(at: 1), in: argSlice) else { continue }
                let attr = String(argSlice[attrRange])
                if !pairs.contains(where: { $0.0 == nsVar && $0.1 == attr }) {
                    pairs.append((nsVar, attr))
                }
            }
        }
        return pairs
    }

    public func render(messages: [QWJson],
                       options: QWChatTemplateOptions = QWChatTemplateOptions()) throws -> String {
        guard !messages.isEmpty else {
            throw QWChatTemplateError.emptyConversation
        }
        if isInkling2Template {
            return try renderInkling2(messages: messages, options: options)
        }
        if usesGlobalSettingProtocol {
            return try Self.renderErnie(messages: messages, options: options)
        }
        if usesHyV4Protocol {
            return try renderHyV4(messages: messages, options: options)
        }
        var context = tokenizerContext.mapValues(Self.value(from:))
        context["__qw_dict"] = .function(Self.pythonCompatibleDict)
        let effectiveMessages = escapesStringSpecialTokensForMedia
            ? Self.expandStructuredMediaMessages(messages)
            : messages
        context["messages"] = .array(effectiveMessages.map(Self.value(from:)))
        context["add_generation_prompt"] = .boolean(options.addGenerationPrompt)
        context["tools"] = Self.value(from: options.tools)
        let effectiveThinking = (options.enableThinking == .undefined) ? options.reasoning : options.enableThinking
        let effectiveReasoning = (options.reasoning == .undefined) ? options.enableThinking : options.reasoning
        context["reasoning_effort"] = Self.value(from: options.reasoningEffort)
        context["enable_thinking"] = .init(Self.value(from: effectiveThinking))
        context["reasoning"] = Self.value(from: effectiveReasoning)
        context["preserve_thinking"] = Self.value(from: options.preserveThinking)
        context["add_vision_id"] = .boolean(options.addVisionId)
        var rendered = try template.render(context)
        if options.addGenerationPrompt,
           case .bool(false) = effectiveThinking,
           let openThink = thinkOpenTag,
           let closeThink = thinkCloseTag,
           rendered.hasSuffix(openThink) {
            rendered += closeThink
        }
        return rendered
    }

    private static let pythonCompatibleDict: @Sendable ([Value], [String: Value], Environment) throws -> Value = {
        args, kwargs, _ in
        var ordered = OrderedDictionary<ObjectKey, Value>()
        for arg in args {
            switch arg {
            case .object(let existing):
                for (k, v) in existing { ordered[k] = v }
            case .array(let items):
                for item in items {
                    guard case .array(let pair) = item, pair.count == 2 else { continue }
                    switch pair[0] {
                    case .string(let s): ordered[.string(s)] = pair[1]
                    case .int(let n): ordered[.int(n)] = pair[1]
                    default: break
                    }
                }
            default:
                break
            }
        }
        for (key, value) in kwargs.sorted(by: { $0.key < $1.key }) {
            ordered[.string(key)] = value
        }
        return .object(ordered)
    }

    /// True when the Jinja template escapes `<|` in string `content` and expects structured media part arrays.
    public var escapesStringSpecialTokensForMedia: Bool {
        (rawSource.contains("replace('<|'") && rawSource.contains("part_type in ['image'"))
            || rawSource.contains("[\"image\", \"image_url\"]")
            || rawSource.contains("['image', 'image_url']")
    }

    private static let mediaMarkerTokens: [(marker: String, type: String)] = [
        ("<|vision_start|><|image_pad|><|vision_end|>", "image"),
        ("<|vision_start|><|video_pad|><|vision_end|>", "video"),
        ("<|patch|>", "image"),
        ("<|video|>", "video"),
        ("<｜deepseek_image｜>", "image"),
    ]

    private static func expandStructuredMediaMessages(_ messages: [QWJson]) -> [QWJson] {
        messages.map { msg in
            guard case .object(var pairs) = msg,
                  let idx = pairs.firstIndex(where: { $0.0 == "content" }),
                  case .string(let text) = pairs[idx].1,
                  mediaMarkerTokens.contains(where: { text.contains($0.marker) }) else {
                return msg
            }
            var parts: [QWJson] = []
            var cursor = text.startIndex
            while cursor < text.endIndex {
                var earliest: (range: Range<String.Index>, type: String)?
                for entry in mediaMarkerTokens {
                    if let r = text.range(of: entry.marker, range: cursor..<text.endIndex) {
                        if earliest == nil || r.lowerBound < earliest!.range.lowerBound {
                            earliest = (r, entry.type)
                        }
                    }
                }
                guard let match = earliest else {
                    let tail = String(text[cursor...])
                    if !tail.isEmpty {
                        parts.append(.object([("type", .string("text")), ("text", .string(tail))]))
                    }
                    break
                }
                if match.range.lowerBound > cursor {
                    let prefix = String(text[cursor..<match.range.lowerBound])
                    parts.append(.object([("type", .string("text")), ("text", .string(prefix))]))
                }
                parts.append(.object([("type", .string(match.type))]))
                cursor = match.range.upperBound
            }
            pairs[idx].1 = .array(parts)
            return .object(pairs)
        }
    }

    private static func value(from json: QWJson) -> Value {
        switch json {
        case .undefined: return .undefined
        case .null: return .null
        case .bool(let value): return .boolean(value)
        case .int(let value): return .int(value)
        case .double(let value): return .double(value)
        case .string(let value): return .string(value)
        case .array(let values): return .array(values.map(Self.value(from:)))
        case .object(let pairs):
            var object = OrderedDictionary<String, Value>()
            for (key, value) in pairs {
                object[key] = Self.value(from: value)
            }
            return .object(object)
        }
    }
}
