// QWToolCallConstraint.swift — request-local token constraint that restricts
// tool-call function and parameter names inside tool blocks across Qwen XML,
// GCML (<｜GCML｜tool_calls>), GLM XML, and JSON formats to declared schemas.

import Foundation
import QWCore
import QWHead
import QWToken

/// Constrains tool and parameter names inside `<tool_call>` / `<｜GCML｜tool_calls>` blocks
/// to the request's declared tool names and parameter schemas.
public final class QWToolCallConstraint: QWTokenConstraint, @unchecked Sendable {
    private enum TagKind {
        case header
        case function
        case parameter
        case argKey
        case jsonFunction
        case zeroArgClose
        case zeroArgJson
    }

    private static let endThinkUTF8 = Array("</think>".utf8)
    private static let functionCloseUTF8 = Array("</function>".utf8)
    private static let invokeCloseUTF8 = Array("</invoke>".utf8)
    private static let zeroArgJsonUTF8 = Array("{}".utf8)
    static let gcmlInvokePrefix = "<｜GCML｜invoke name=\""
    private static let gcmlInvokeOpenUTF8 = Array("<｜GCML｜invoke".utf8)
    private static let gcmlInvokeCloseUTF8 = Array("</｜GCML｜invoke>".utf8)
    private static let gcmlParamOpenUTF8 = Array("<｜GCML｜parameter".utf8)
    static let dsmlInvokePrefix = "<｜DSML｜ invoke name=\""
    private static let dsmlInvokeOpenUTF8 = Array("<｜DSML｜ invoke".utf8)
    private static let dsmlInvokeCloseUTF8 = Array("</｜DSML｜ invoke>".utf8)
    private static let dsmlParamOpenUTF8 = Array("<｜DSML｜ parameter".utf8)
    static let atemInvokePrefix = "<atem:invoke name=\""
    private static let atemInvokeOpenUTF8 = Array("<atem:invoke".utf8)
    private static let atemInvokeCloseUTF8 = Array("</atem:invoke>".utf8)
    private static let atemParamOpenUTF8 = Array("<atem:parameter".utf8)
    private static let hyV4CallOpenUTF8 = Array("<tool_call:opensource>".utf8)
    private static let hyV4CallCloseUTF8 = Array("</tool_call:opensource>".utf8)
    private static let hyV4ArgKeyOpenUTF8 = Array("<arg_key:opensource>".utf8)
    private static let hyV4ArgValOpenUTF8 = Array("<arg_value:opensource>".utf8)
    private static let hyV4ArgValCloseUTF8 = Array("</arg_value:opensource>".utf8)
    private static let paramCloseUTF8 = Array("</parameter>".utf8)
    private static let gcmlParamCloseUTF8 = Array("</｜GCML｜parameter>".utf8)
    private static let dsmlParamCloseUTF8 = Array("</｜DSML｜ parameter>".utf8)
    private static let atemParamCloseUTF8 = Array("</atem:parameter>".utf8)
    private static let argValCloseUTF8 = Array("</arg_value>".utf8)

    private let table: QWJSONTokenTable
    private let toolCallOpenTokens: [Int]
    private let toolCallEndToken: Int?
    private let requireToolCall: Bool
    private let endThinkToken: Int?
    private let toolCloseBytesList: [[UInt8]]
    private let toolClosePrefixes: [String]
    private let endThinkBytesList: [[UInt8]]
    private let recentCap: Int
    private let recentThinkCap: Int
    private let isStrictXMLOrHyV4: Bool
    private let headerTargets: [[UInt8]]
    private let toolTargets: [[UInt8]]
    private let xmlInvokeTargets: [[UInt8]]
    private let jsonToolTargets: [[UInt8]]
    private let parameterTargetsByTool: [String: [[UInt8]]]
    private let gcmlParameterTargetsByTool: [String: [[UInt8]]]
    private let argKeyTargetsByTool: [String: [[UInt8]]]
    private let zeroArgTools: Set<String>

    private var inThinking: Bool
    private var hasStartedToolCall = false
    private var openPrefixMatched = 0
    private var recentThinkBytes: [UInt8] = []
    private var inToolCall = false
    private var currentToolName: String?
    private var recentBytes: [UInt8] = []
    private var activeTag: (kind: TagKind, targets: [[UInt8]], prefix: [UInt8])?
    private var inJsonBody = false
    private var jsonDepth = 0
    private var jsonInString = false
    private var jsonEscaped = false
    private var activeParamCloseBytes: [UInt8]? = nil
    private var pendingParamCloseBytes: [UInt8]? = nil
    private var pendingInvokeCloseBytes: [UInt8]? = nil

    private var mustEmitToolCallNow: Bool {
        requireToolCall && !hasStartedToolCall && !inThinking && !toolCallOpenTokens.isEmpty
    }

    public var allowsSpeculation: Bool {
        QWConstrainedSpeculationGate.isEnabled ? true : !mustEmitToolCallNow
    }
    public var isUnconstrainedNow: Bool { !inToolCall && activeTag == nil && !mustEmitToolCallNow }
    public var speculationBoundaryToken: Int? {
        if requireToolCall && !hasStartedToolCall && inThinking {
            return endThinkToken
        }
        return openPrefixMatched < toolCallOpenTokens.count ? toolCallOpenTokens[openPrefixMatched] : toolCallOpenTokens.first
    }

    private init(cloning other: QWToolCallConstraint) {
        self.table = other.table
        self.toolCallOpenTokens = other.toolCallOpenTokens
        self.toolCallEndToken = other.toolCallEndToken
        self.requireToolCall = other.requireToolCall
        self.endThinkToken = other.endThinkToken
        self.toolCloseBytesList = other.toolCloseBytesList
        self.toolClosePrefixes = other.toolClosePrefixes
        self.endThinkBytesList = other.endThinkBytesList
        self.recentCap = other.recentCap
        self.recentThinkCap = other.recentThinkCap
        self.isStrictXMLOrHyV4 = other.isStrictXMLOrHyV4
        self.headerTargets = other.headerTargets
        self.toolTargets = other.toolTargets
        self.xmlInvokeTargets = other.xmlInvokeTargets
        self.jsonToolTargets = other.jsonToolTargets
        self.parameterTargetsByTool = other.parameterTargetsByTool
        self.gcmlParameterTargetsByTool = other.gcmlParameterTargetsByTool
        self.argKeyTargetsByTool = other.argKeyTargetsByTool
        self.zeroArgTools = other.zeroArgTools
        self.inThinking = other.inThinking
        self.hasStartedToolCall = other.hasStartedToolCall
        self.openPrefixMatched = other.openPrefixMatched
        self.recentThinkBytes = other.recentThinkBytes
        self.inToolCall = other.inToolCall
        self.currentToolName = other.currentToolName
        self.recentBytes = other.recentBytes
        self.activeTag = other.activeTag
        self.inJsonBody = other.inJsonBody
        self.jsonDepth = other.jsonDepth
        self.jsonInString = other.jsonInString
        self.jsonEscaped = other.jsonEscaped
        self.activeParamCloseBytes = other.activeParamCloseBytes
        self.pendingParamCloseBytes = other.pendingParamCloseBytes
        self.pendingInvokeCloseBytes = other.pendingInvokeCloseBytes
    }

    public func makeSpeculativeProbe() -> (any QWTokenConstraint)? {
        QWToolCallConstraint(cloning: self)
    }

    public func proposeCanonicalDrafts(maxCount: Int) -> [Int] {
        guard QWConstrainedSpeculationGate.isEnabled, maxCount > 0 else { return [] }
        let probe = QWToolCallConstraint(cloning: self)
        var out: [Int] = []
        while out.count < maxCount && probe.mustEmitToolCallNow,
              probe.openPrefixMatched < probe.toolCallOpenTokens.count {
            let startTok = probe.toolCallOpenTokens[probe.openPrefixMatched]
            guard (try? probe.accept(startTok)) != nil else { return out }
            out.append(startTok)
        }
        while out.count < maxCount, probe.inToolCall, let tag = probe.activeTag {
            let allMatching = tag.targets.filter { $0.starts(with: tag.prefix) }
            let preferred: [[UInt8]]
            if tag.prefix.isEmpty && (tag.kind == .parameter || tag.kind == .function) {
                let eqForms = allMatching.filter { $0.first == UInt8(ascii: "=") }
                preferred = eqForms.isEmpty ? allMatching : eqForms
            } else {
                preferred = allMatching
            }
            guard let first = preferred.first else { break }
            var lcpEnd = first.count
            for other in preferred.dropFirst() {
                let bound = min(lcpEnd, other.count)
                var idx = tag.prefix.count
                while idx < bound && first[idx] == other[idx] { idx += 1 }
                lcpEnd = idx
                if lcpEnd <= tag.prefix.count { break }
            }
            guard lcpEnd > tag.prefix.count else { break }
            let suffix = Array(first[tag.prefix.count..<lcpEnd])
            var excluded: Set<Int> = []
            if let endTok = probe.toolCallEndToken { excluded.insert(endTok) }
            let res = table.greedyTokenizePrefix(
                bytes: suffix,
                maxTokens: maxCount - out.count,
                excludedTokens: excluded
            ) { tok in
                guard (try? probe.accept(tok)) != nil else { return false }
                return true
            }
            guard !res.tokens.isEmpty else { break }
            out.append(contentsOf: res.tokens)
            if res.consumedBytes < suffix.count { break }
        }
        return out
    }

    public init?(tools: [QWJson], forcedToolName: String?,
                 table: QWJSONTokenTable, toolCallToken: Int? = nil,
                 toolCallOpenTokens: [Int]? = nil,
                 toolCallEndToken: Int?,
                 toolCallCloseTag: String? = nil,
                 requireToolCall: Bool = false, startsInThinking: Bool = false,
                 endThinkToken: Int? = nil, endThinkCloseTag: String? = nil) {
        var names: [String] = []
        var paramsByTool: [String: [[UInt8]]] = [:]
        var gcmlParamsByTool: [String: [[UInt8]]] = [:]
        var argKeysByTool: [String: [[UInt8]]] = [:]
        var zeroArg: Set<String> = []
        for item in tools {
            let fn = item.get("function").isUndefined ? item : item.get("function")
            guard case .string(let rawName) = fn.get("name") else { continue }
            let name = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { continue }
            if let forced = forcedToolName, !forced.isEmpty, name != forced { continue }
            if !names.contains(name) { names.append(name) }
            let params = fn.get("parameters").isUndefined ? fn.get("input_schema") : fn.get("parameters")
            let allowExtra: Bool
            if case .bool(true) = params.get("additionalProperties") {
                allowExtra = true
            } else {
                allowExtra = false
            }
            let propsVal = params.get("properties")
            if !allowExtra {
                if case .object(let props) = propsVal {
                    if props.isEmpty { zeroArg.insert(name) }
                } else if case .string("object") = params.get("type"), propsVal.isUndefined {
                    zeroArg.insert(name)
                }
            }
            if !allowExtra, case .object(let props) = propsVal, !props.isEmpty {
                var pList = props.map { Array(("=" + $0.0 + ">").utf8) }
                pList.append(contentsOf: props.map { Array((" name=\"" + $0.0 + "\">").utf8) })
                pList.append(contentsOf: props.map { Array((" name=\"" + $0.0 + "\" string=\"true\">").utf8) })
                pList.append(contentsOf: props.map { Array((" name=\"" + $0.0 + "\" string=\"false\">").utf8) })
                paramsByTool[name] = pList
                var gcmlList = props.map { Array((" name=\"" + $0.0 + "\" string=\"true\">").utf8) }
                gcmlList.append(contentsOf: props.map { Array((" name=\"" + $0.0 + "\" string=\"false\">").utf8) })
                gcmlList.append(contentsOf: props.map { Array((" name=\"" + $0.0 + "\">").utf8) })
                gcmlParamsByTool[name] = gcmlList
                argKeysByTool[name] = props.map { Array(($0.0 + "</arg_key>").utf8) }
                    + props.map { Array(($0.0 + "</arg_key:opensource>").utf8) }
            }
        }
        guard !names.isEmpty else { return nil }
        let resolvedOpen = toolCallOpenTokens ?? (toolCallToken.map { [$0] } ?? [])
        let firstOpenId = resolvedOpen.count == 1 ? resolvedOpen[0] : nil
        let derivedCloseTag: String = {
            if let explicit = toolCallCloseTag, !explicit.isEmpty { return explicit }
            if let endId = toolCallEndToken, endId >= 0, endId < table.bytes.count, let eb = table.bytes[endId],
               let s = String(bytes: eb, encoding: .utf8), !s.isEmpty {
                return s
            }
            if let openId = firstOpenId, openId >= 0, openId < table.bytes.count, let ob = table.bytes[openId],
               let s = String(bytes: ob, encoding: .utf8),
               let env = QWToolCallEnvelope.fromOpenTag(s) {
                return env.closeTag
            }
            return QWToolCallEnvelope.standard.closeTag
        }()
        let closeTags: [String] = derivedCloseTag.isEmpty ? [QWToolCallEnvelope.standard.closeTag] : [derivedCloseTag]
        var thinkTags: [[UInt8]] = []
        if let explicitThink = endThinkCloseTag, !explicitThink.isEmpty {
            thinkTags.append(Array(explicitThink.utf8))
        } else if let et = endThinkToken, et >= 0, et < table.bytes.count, let tb = table.bytes[et],
                  let s = String(bytes: tb, encoding: .utf8), QWChatStreamParser.isThinkCloseTag(s) {
            thinkTags.append(tb)
        } else {
            thinkTags.append(Self.endThinkUTF8)
        }

        self.table = table
        self.toolCallOpenTokens = resolvedOpen
        self.toolCallEndToken = toolCallEndToken
        self.requireToolCall = requireToolCall
        self.endThinkToken = endThinkToken
        self.toolCloseBytesList = closeTags.map { Array($0.utf8) }
        self.toolClosePrefixes = closeTags.map { $0.hasSuffix(">") ? String($0.dropLast()) : $0 }
        self.endThinkBytesList = thinkTags
        self.recentCap = max(48, closeTags.map(\.utf8.count).max() ?? 12)
        self.recentThinkCap = max(24, thinkTags.map(\.count).max() ?? 8)
        self.inThinking = startsInThinking
        let bundle = Self.buildTargets(
            names: names,
            paramsByTool: paramsByTool,
            gcmlParamsByTool: gcmlParamsByTool,
            argKeysByTool: argKeysByTool,
            zeroArg: zeroArg,
            closeTags: closeTags
        )
        self.isStrictXMLOrHyV4 = bundle.isStrictXMLOrHyV4
        self.toolTargets = bundle.toolTargets
        self.xmlInvokeTargets = bundle.xmlInvokeTargets
        self.jsonToolTargets = bundle.jsonToolTargets
        self.headerTargets = bundle.headerTargets
        self.parameterTargetsByTool = bundle.parameterTargetsByTool
        self.gcmlParameterTargetsByTool = bundle.gcmlParameterTargetsByTool
        self.argKeyTargetsByTool = bundle.argKeyTargetsByTool
        self.zeroArgTools = bundle.zeroArgTools
    }

    @inline(__always)
    private static func isWhitespace(_ b: UInt8) -> Bool {
        b == 0x20 || b == 0x0A || b == 0x0D || b == 0x09
    }

    func enterToolCallForDelegation() { enterToolCall() }

    private func enterToolCall() {
        hasStartedToolCall = true
        inThinking = false
        openPrefixMatched = 0
        recentThinkBytes.removeAll(keepingCapacity: false)
        inToolCall = true
        currentToolName = nil
        recentBytes.removeAll(keepingCapacity: true)
        activeTag = (.header, headerTargets, [])
        inJsonBody = false
        jsonDepth = 0
        jsonInString = false
        jsonEscaped = false
        activeParamCloseBytes = nil
        pendingParamCloseBytes = nil
        pendingInvokeCloseBytes = nil
    }

    private func resetToolCallState() {
        inToolCall = false
        openPrefixMatched = 0
        currentToolName = nil
        recentBytes.removeAll(keepingCapacity: true)
        activeTag = nil
        inJsonBody = false
        jsonDepth = 0
        jsonInString = false
        jsonEscaped = false
        activeParamCloseBytes = nil
        pendingParamCloseBytes = nil
        pendingInvokeCloseBytes = nil
    }

    private func stepJsonByte(_ b: UInt8) {
        if jsonInString {
            if jsonEscaped { jsonEscaped = false }
            else if b == 0x5C { jsonEscaped = true }
            else if b == 0x22 { jsonInString = false }
            return
        }
        if b == 0x22 { jsonInString = true }
        else if b == 0x7B { jsonDepth += 1 }
        else if b == 0x7D {
            jsonDepth = max(0, jsonDepth - 1)
            if jsonDepth == 0 { inJsonBody = false }
        }
    }

    public func allowedTokens() throws -> [Int]? {
        var out: [Int] = []
        guard try writeAllowedTokens(into: &out) else { return nil }
        return out
    }

    public func writeAllowedTokens(into scratch: inout [Int]) throws -> Bool {
        if mustEmitToolCallNow, openPrefixMatched < toolCallOpenTokens.count {
            scratch.removeAll(keepingCapacity: true)
            scratch.append(toolCallOpenTokens[openPrefixMatched])
            return true
        }
        guard inToolCall, let tag = activeTag else { return false }
        let trie = table.fullTrie
        let targets = tag.targets
        let prefix = tag.prefix
        let kind = tag.kind
        let allIndices = Array(targets.indices)
        var out: [Int] = []
        var includeFreeJson = false

        let initialActive = targets.indices.filter { targets[$0].starts(with: prefix) }
        var stack: [(node: Int, depth: Int, active: [Int])] = [(0, 0, initialActive)]
        while let (node, depth, active) = stack.popLast() {
            let start = Int(trie.childStart[node])
            let end = start + Int(trie.childCount[node])
            let pos = prefix.count + depth
            for k in start..<end {
                let b = trie.childByte[k]
                let child = Int(trie.childNode[k])
                if (kind == .header && pos == 0) || (kind == .zeroArgClose && pos == 0) || (kind == .zeroArgJson && (pos == 0 || pos == 1)) {
                    if Self.isWhitespace(b) {
                        let ts = Int(trie.tokenStart[child])
                        for ti in ts..<(ts + Int(trie.tokenCount[child])) {
                            out.append(Int(trie.tokens[ti]))
                        }
                        stack.append((child, depth, kind == .header ? allIndices : active))
                        continue
                    }
                    if kind == .header && b == UInt8(ascii: "{") && !isStrictXMLOrHyV4 {
                        includeFreeJson = true
                        continue
                    }
                }
                var nextActive: [Int] = []
                for idx in active {
                    let t = targets[idx]
                    if pos < t.count {
                        if t[pos] == b { nextActive.append(idx) }
                    } else if kind == .jsonFunction {
                        if b == 0x2C || b == 0x7D || Self.isWhitespace(b) {
                            nextActive.append(idx)
                        }
                    } else if kind == .zeroArgClose {
                        if Self.isWhitespace(b) || b == UInt8(ascii: "<") {
                            nextActive.append(idx)
                        }
                    } else if kind == .zeroArgJson {
                        if b == 0x2C || b == 0x7D || Self.isWhitespace(b) || b == UInt8(ascii: "<") {
                            nextActive.append(idx)
                        }
                    } else if kind == .parameter || b == 0x0A || b == 0x0D || b == UInt8(ascii: "<") {
                        nextActive.append(idx)
                    }
                }
                guard !nextActive.isEmpty else { continue }
                let ts = Int(trie.tokenStart[child])
                for ti in ts..<(ts + Int(trie.tokenCount[child])) {
                    out.append(Int(trie.tokens[ti]))
                }
                stack.append((child, depth + 1, nextActive))
            }
        }
        if kind == .header, let endTok = toolCallEndToken,
           targets.contains(where: { t in toolCloseBytesList.contains(where: { t == prefix + $0 }) }) {
            out.append(endTok)
        }
        let vocab = table.vocabulary
        out.removeAll { $0 < 0 || $0 >= vocab }
        out.sort()
        scratch.removeAll(keepingCapacity: true)
        if includeFreeJson {
            let freeJson = table.freeJsonHeaderTokens
            scratch.reserveCapacity(out.count + freeJson.count)
            var i = 0
            var j = 0
            var last = -1
            while i < out.count || j < freeJson.count {
                let nextVal: Int
                if i < out.count && (j >= freeJson.count || out[i] <= freeJson[j]) {
                    nextVal = out[i]
                    i += 1
                } else {
                    nextVal = freeJson[j]
                    j += 1
                }
                if nextVal != last {
                    scratch.append(nextVal)
                    last = nextVal
                }
            }
        } else {
            var last = -1
            for tok in out where tok != last {
                scratch.append(tok)
                last = tok
            }
        }
        return !scratch.isEmpty
    }

    public func accept(_ token: Int) throws {
        if !inToolCall && !inThinking && !toolCallOpenTokens.isEmpty {
            if mustEmitToolCallNow {
                guard token == toolCallOpenTokens[openPrefixMatched] else {
                    throw QWTokenConstraintError.rejectedToken(token)
                }
                openPrefixMatched += 1
                if openPrefixMatched >= toolCallOpenTokens.count { enterToolCall() }
                return
            }
            if token == toolCallOpenTokens[openPrefixMatched] {
                openPrefixMatched += 1
                if openPrefixMatched >= toolCallOpenTokens.count { enterToolCall() }
                return
            }
            openPrefixMatched = (token == toolCallOpenTokens[0]) ? 1 : 0
            return
        }
        let insideJsonString = inJsonBody && jsonInString
        let insideGuardedBody = (inJsonBody && (jsonInString || jsonDepth > 0)) || activeParamCloseBytes != nil
        let blockEndTok = insideJsonString || (isStrictXMLOrHyV4 && activeParamCloseBytes != nil)
        if let endTok = toolCallEndToken, token == endTok, !blockEndTok {
            resetToolCallState()
            return
        }
        if inThinking {
            if let et = endThinkToken, token == et {
                inThinking = false
                openPrefixMatched = 0
                recentThinkBytes.removeAll(keepingCapacity: false)
                return
            }
            if token >= 0, token < table.vocabulary, let bytes = table.bytes[token], !bytes.isEmpty {
                recentThinkBytes.append(contentsOf: bytes)
                if recentThinkBytes.count > recentThinkCap {
                    recentThinkBytes.removeFirst(recentThinkBytes.count - recentThinkCap)
                }
                if endThinkBytesList.contains(where: { recentThinkBytes.suffix($0.count).elementsEqual($0) }) {
                    inThinking = false
                    openPrefixMatched = 0
                    recentThinkBytes.removeAll(keepingCapacity: false)
                }
            }
            return
        }
        if inToolCall && !insideGuardedBody && toolCallOpenTokens.count == 1 && token == toolCallOpenTokens[0] {
            enterToolCall()
            return
        }
        guard inToolCall, token >= 0, token < table.vocabulary,
              let bytes = table.bytes[token] else { return }

        for b in bytes {
            if let closeBytes = activeParamCloseBytes {
                recentBytes.append(b)
                if recentBytes.count > recentCap {
                    recentBytes.removeFirst(recentBytes.count - recentCap)
                }
                if recentBytes.suffix(closeBytes.count).elementsEqual(closeBytes) {
                    activeParamCloseBytes = nil
                    recentBytes.removeAll(keepingCapacity: true)
                }
                continue
            }
            if var tag = activeTag {
                if tag.kind == .header && tag.prefix.isEmpty {
                    if Self.isWhitespace(b) { continue }
                    if !isStrictXMLOrHyV4 && b == UInt8(ascii: "{") {
                        activeTag = nil
                        inJsonBody = true
                        jsonDepth = 1
                        jsonInString = false
                        jsonEscaped = false
                        recentBytes = [b]
                        continue
                    }
                }
                if tag.kind == .jsonFunction {
                    if inJsonBody { stepJsonByte(b) }
                    if b == UInt8(ascii: "\"") {
                        currentToolName = String(decoding: tag.prefix, as: UTF8.self)
                        activeTag = nil
                        recentBytes.removeAll(keepingCapacity: true)
                    } else {
                        tag.prefix.append(b)
                        activeTag = tag.targets.contains(where: { $0.starts(with: tag.prefix) }) ? tag : nil
                    }
                    continue
                }
                if tag.kind == .zeroArgJson {
                    if inJsonBody { stepJsonByte(b) }
                    if (tag.prefix.isEmpty || tag.prefix.count == 1) && Self.isWhitespace(b) { continue }
                    if tag.prefix.isEmpty && b == UInt8(ascii: "{") {
                        tag.prefix.append(b)
                        activeTag = tag
                        continue
                    }
                    if tag.prefix.count == 1 && b == UInt8(ascii: "}") {
                        activeTag = nil
                        recentBytes.removeAll(keepingCapacity: true)
                        continue
                    }
                    activeTag = nil
                    continue
                }
                if tag.kind == .zeroArgClose {
                    if tag.prefix.isEmpty && Self.isWhitespace(b) { continue }
                    if b == UInt8(ascii: ">") {
                        currentToolName = nil
                        activeTag = nil
                        recentBytes.removeAll(keepingCapacity: true)
                        continue
                    }
                    tag.prefix.append(b)
                    activeTag = tag.targets.contains(where: { $0.starts(with: tag.prefix) }) ? tag : nil
                    continue
                }
                if b == UInt8(ascii: ">") {
                    switch tag.kind {
                    case .function:
                        if tag.prefix.first == UInt8(ascii: "=") {
                            currentToolName = String(decoding: tag.prefix.dropFirst(), as: UTF8.self)
                        } else if let str = String(bytes: tag.prefix, encoding: .utf8),
                                  str.hasPrefix(" name=\""), str.hasSuffix("\"") {
                            currentToolName = String(str.dropFirst(7).dropLast(1))
                        }
                        let closeTarget = pendingInvokeCloseBytes
                            ?? (tag.prefix.first == UInt8(ascii: "=") ? Self.functionCloseUTF8 : Self.invokeCloseUTF8)
                        pendingInvokeCloseBytes = nil
                        if let tool = currentToolName, zeroArgTools.contains(tool) {
                            activeTag = (.zeroArgClose, [closeTarget], [])
                        } else {
                            activeTag = nil
                        }
                    case .header:
                        let str = String(decoding: tag.prefix, as: UTF8.self)
                        var headerCloseTarget: [UInt8]? = nil
                        if str == "<tool_call:opensource" {
                            activeTag = (.header, headerTargets, [])
                        } else if str.hasSuffix("</tool_call:opensource") {
                            currentToolName = nil
                            activeTag = nil
                        } else if str.hasPrefix("<function=") {
                            currentToolName = String(str.dropFirst(10))
                            headerCloseTarget = Self.functionCloseUTF8
                        } else if str.hasPrefix("<invoke name=\""), str.hasSuffix("\"") {
                            currentToolName = String(str.dropFirst(14).dropLast(1))
                            headerCloseTarget = Self.invokeCloseUTF8
                        } else if str.hasPrefix(Self.gcmlInvokePrefix), str.hasSuffix("\"") {
                            currentToolName = String(str.dropFirst(Self.gcmlInvokePrefix.count).dropLast(1))
                            headerCloseTarget = Self.gcmlInvokeCloseUTF8
                        } else if str.hasPrefix(Self.dsmlInvokePrefix), str.hasSuffix("\"") {
                            currentToolName = String(str.dropFirst(Self.dsmlInvokePrefix.count).dropLast(1))
                            headerCloseTarget = Self.dsmlInvokeCloseUTF8
                        } else if str.hasPrefix(Self.atemInvokePrefix), str.hasSuffix("\"") {
                            currentToolName = String(str.dropFirst(Self.atemInvokePrefix.count).dropLast(1))
                            headerCloseTarget = Self.atemInvokeCloseUTF8
                        } else if str.hasPrefix(Self.atemInvokePrefix), str.hasSuffix("\"/") {
                            currentToolName = nil; activeTag = nil
                        } else if str.hasSuffix("<arg_key") || str.hasSuffix("<arg_key:opensource") {
                            let dropCount = str.hasSuffix("<arg_key:opensource") ? 19 : 8
                            let tool = str.dropLast(dropCount).trimmingCharacters(in: .whitespacesAndNewlines)
                            currentToolName = tool
                            if let pTargets = argKeyTargetsByTool[tool], !pTargets.isEmpty {
                                activeTag = (.argKey, pTargets, [])
                            } else {
                                activeTag = nil
                            }
                        } else if toolClosePrefixes.contains(where: { str.hasSuffix($0) }) {
                            resetToolCallState()
                        } else {
                            activeTag = nil
                        }
                        if let headerCloseTarget {
                            if let tool = currentToolName, zeroArgTools.contains(tool) {
                                activeTag = (.zeroArgClose, [headerCloseTarget], [])
                            } else {
                                activeTag = nil
                            }
                        }
                    case .parameter:
                        activeParamCloseBytes = pendingParamCloseBytes
                        pendingParamCloseBytes = nil
                        activeTag = nil
                    case .argKey, .jsonFunction, .zeroArgClose, .zeroArgJson:
                        activeTag = nil
                    }
                    recentBytes.removeAll(keepingCapacity: true)
                } else {
                    tag.prefix.append(b)
                    if tag.targets.contains(where: { $0.starts(with: tag.prefix) }) {
                        activeTag = tag
                    } else {
                        pendingParamCloseBytes = nil
                        activeTag = nil
                    }
                }
            } else {
                if inJsonBody {
                    let wasOpen = jsonDepth > 0 || jsonInString
                    stepJsonByte(b)
                    if wasOpen {
                        recentBytes.append(b)
                        if recentBytes.count > recentCap {
                            recentBytes.removeFirst(recentBytes.count - recentCap)
                        }
                        if currentToolName == nil && jsonDepth == 1 && jsonInString && !jsonEscaped,
                           (recentBytes.suffix(8).elementsEqual("\"name\":\"".utf8)
                            || recentBytes.suffix(9).elementsEqual("\"name\": \"".utf8)
                            || recentBytes.suffix(12).elementsEqual("\"function\":\"".utf8)
                            || recentBytes.suffix(13).elementsEqual("\"function\": \"".utf8)) {
                            activeTag = (.jsonFunction, jsonToolTargets, [])
                        } else if let tool = currentToolName, zeroArgTools.contains(tool), jsonDepth == 1, !jsonInString,
                                  (recentBytes.suffix(12).elementsEqual("\"arguments\":".utf8)
                                   || recentBytes.suffix(13).elementsEqual("\"parameters\":".utf8)) {
                            activeTag = (.zeroArgJson, [Self.zeroArgJsonUTF8], [])
                        }
                        continue
                    }
                }
                recentBytes.append(b)
                if recentBytes.count > recentCap {
                    recentBytes.removeFirst(recentBytes.count - recentCap)
                }
                if recentBytes.suffix(9).elementsEqual("<function".utf8) {
                    pendingInvokeCloseBytes = Self.functionCloseUTF8
                    activeTag = (.function, toolTargets, [])
                } else if recentBytes.suffix(7).elementsEqual("<invoke".utf8) {
                    pendingInvokeCloseBytes = Self.invokeCloseUTF8
                    activeTag = (.function, xmlInvokeTargets, [])
                } else if recentBytes.suffix(Self.gcmlInvokeOpenUTF8.count).elementsEqual(Self.gcmlInvokeOpenUTF8) {
                    pendingInvokeCloseBytes = Self.gcmlInvokeCloseUTF8
                    activeTag = (.function, xmlInvokeTargets, [])
                } else if recentBytes.suffix(Self.dsmlInvokeOpenUTF8.count).elementsEqual(Self.dsmlInvokeOpenUTF8) {
                    pendingInvokeCloseBytes = Self.dsmlInvokeCloseUTF8
                    activeTag = (.function, xmlInvokeTargets, [])
                } else if recentBytes.suffix(Self.atemInvokeOpenUTF8.count).elementsEqual(Self.atemInvokeOpenUTF8) {
                    pendingInvokeCloseBytes = Self.atemInvokeCloseUTF8
                    activeTag = (.function, xmlInvokeTargets, [])
                } else if recentBytes.suffix(9).elementsEqual("</invoke>".utf8)
                    || recentBytes.suffix(Self.gcmlInvokeCloseUTF8.count).elementsEqual(Self.gcmlInvokeCloseUTF8)
                    || recentBytes.suffix(Self.dsmlInvokeCloseUTF8.count).elementsEqual(Self.dsmlInvokeCloseUTF8)
                    || recentBytes.suffix(Self.atemInvokeCloseUTF8.count).elementsEqual(Self.atemInvokeCloseUTF8)
                    || recentBytes.suffix(Self.hyV4CallCloseUTF8.count).elementsEqual(Self.hyV4CallCloseUTF8) {
                    currentToolName = nil
                } else if recentBytes.suffix(Self.hyV4CallOpenUTF8.count).elementsEqual(Self.hyV4CallOpenUTF8) {
                    currentToolName = nil
                    activeTag = (.header, headerTargets, [])
                } else if recentBytes.suffix(Self.gcmlParamOpenUTF8.count).elementsEqual(Self.gcmlParamOpenUTF8) {
                    pendingParamCloseBytes = Self.gcmlParamCloseUTF8
                    if let tool = currentToolName, let pTargets = gcmlParameterTargetsByTool[tool], !pTargets.isEmpty {
                        activeTag = (.parameter, pTargets, [])
                    }
                } else if recentBytes.suffix(Self.dsmlParamOpenUTF8.count).elementsEqual(Self.dsmlParamOpenUTF8) {
                    pendingParamCloseBytes = Self.dsmlParamCloseUTF8
                    if let tool = currentToolName, let pTargets = gcmlParameterTargetsByTool[tool], !pTargets.isEmpty {
                        activeTag = (.parameter, pTargets, [])
                    }
                } else if recentBytes.suffix(Self.atemParamOpenUTF8.count).elementsEqual(Self.atemParamOpenUTF8) {
                    pendingParamCloseBytes = Self.atemParamCloseUTF8
                    if let tool = currentToolName, let pTargets = parameterTargetsByTool[tool], !pTargets.isEmpty {
                        activeTag = (.parameter, pTargets, [])
                    }
                } else if recentBytes.suffix(10).elementsEqual("<parameter".utf8) {
                    pendingParamCloseBytes = Self.paramCloseUTF8
                    if let tool = currentToolName, let pTargets = parameterTargetsByTool[tool], !pTargets.isEmpty {
                        activeTag = (.parameter, pTargets, [])
                    }
                } else if recentBytes.suffix(11).elementsEqual("<arg_value>".utf8) {
                    activeParamCloseBytes = Self.argValCloseUTF8
                } else if recentBytes.suffix(Self.hyV4ArgValOpenUTF8.count).elementsEqual(Self.hyV4ArgValOpenUTF8) {
                    activeParamCloseBytes = Self.hyV4ArgValCloseUTF8
                } else if recentBytes.suffix(9).elementsEqual("<arg_key>".utf8)
                    || recentBytes.suffix(Self.hyV4ArgKeyOpenUTF8.count).elementsEqual(Self.hyV4ArgKeyOpenUTF8),
                          let tool = currentToolName,
                          let pTargets = argKeyTargetsByTool[tool],
                          !pTargets.isEmpty {
                    activeTag = (.argKey, pTargets, [])
                } else if b == UInt8(ascii: ">"), let pending = pendingParamCloseBytes {
                    activeParamCloseBytes = pending
                    pendingParamCloseBytes = nil
                    recentBytes.removeAll(keepingCapacity: true)
                } else if currentToolName == nil,
                          (recentBytes.suffix(8).elementsEqual("\"name\":\"".utf8)
                           || recentBytes.suffix(9).elementsEqual("\"name\": \"".utf8)
                           || recentBytes.suffix(12).elementsEqual("\"function\":\"".utf8)
                           || recentBytes.suffix(13).elementsEqual("\"function\": \"".utf8)) {
                    activeTag = (.jsonFunction, jsonToolTargets, [])
                } else if toolCloseBytesList.contains(where: { recentBytes.suffix($0.count).elementsEqual($0) }) {
                    resetToolCallState()
                }
            }
        }
    }
}
