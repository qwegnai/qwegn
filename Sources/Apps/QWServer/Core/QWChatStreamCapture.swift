// QWChatStreamCapture.swift — Incremental decode-token capture handling
// special-token think tags, stop sequences, JSON boundaries, and tool envelopes.

import Foundation
import QWCli
import QWCore
import QWEngine
import QWHead
import QWToken

final class ChatStreamCapture: @unchecked Sendable {
    private static let endThinkUTF8 = Array("</think>".utf8)
    private static let funcOpenUTF8 = Array("<function=".utf8)
    private static let funcCloseUTF8 = Array("</function>".utf8)
    private static let invokeOpenUTF8 = Array("<invoke ".utf8)
    private static let invokeCloseUTF8 = Array("</invoke>".utf8)
    private static let gcmlInvokeOpenUTF8 = Array("<｜GCML｜invoke ".utf8)
    private static let gcmlInvokeCloseUTF8 = Array("</｜GCML｜invoke>".utf8)
    private static let dsmlInvokeOpenUTF8 = Array("<｜DSML｜ invoke ".utf8)
    private static let dsmlInvokeCloseUTF8 = Array("</｜DSML｜ invoke>".utf8)
    private static let atemInvokeOpenUTF8 = Array("<atem:invoke ".utf8)
    private static let atemInvokeCloseUTF8 = Array("</atem:invoke>".utf8)
    private static let hyV4CallOpenUTF8 = Array("<tool_call:opensource>".utf8)
    private static let hyV4CallCloseUTF8 = Array("</tool_call:opensource>".utf8)

    private let lock = NSLock()
    let tok: QWTokenizer
    let stopScanner: QWEngineLifecycleActor.IncrementalStopScanner
    let openThinkTag: String
    let endThinkCloseTag: String
    let endThinkTargets: [[UInt8]]
    let toolEnvelopes: [QWToolCallEnvelope]
    let toolOpenTargets: [[UInt8]]
    let toolCloseTargets: [[UInt8]]
    var streamDecoder: QWStreamDecoder
    var fullUTF8: [UInt8]
    var emittedUTF8Count = 0
    var remainingHealUTF8: Int
    var healedConsumedTokens = 0
    var hasReceivedPiece = false
    var ttftSec: Double?
    let openThinkTokenId: Int?
    var inThinking: Bool
    var reasoningTokenCount = 0
    var matchedStopSequence: String?
    var stoppedByCustomRule = false
    var jsonTracker = QWEngineLifecycleActor.IncrementalJSONObjectTracker()
    var sawToolCallOpen = false
    var sawInk2ToolOpen = false
    let isInkling2: Bool
    let ink2MessageModelId: Int?
    let ink2ThinkingId: Int?
    let ink2TextId: Int?
    let ink2InvokeToolId: Int?
    let ink2EndMessageId: Int?
    let ink2ControlIds: Set<Int>
    let preservedSpecialIds: Set<Int>
    let onToken: ((String) -> Void)?
    let onTokenLogprob: ((ChatLogprobTokenEntry) -> Void)?
    let modelBackend: any QWModelBackend

    init(
        tok: QWTokenizer,
        isInkling2: Bool,
        isChannelProtocol: Bool = false,
        hasActiveTools: Bool,
        initialPrefix: String,
        initialHealUTF8: Int,
        startsInThinking: Bool,
        openThinkTokenId: Int?,
        openThinkTag: String = "<think>",
        customStops: [String],
        endThinkCloseTag: String,
        toolCallEnvelope: QWToolCallEnvelope,
        onToken: ((String) -> Void)?,
        onTokenLogprob: ((ChatLogprobTokenEntry) -> Void)?,
        modelBackend: any QWModelBackend
    ) {
        self.tok = tok
        self.isInkling2 = isInkling2
        self.ink2MessageModelId = isInkling2 ? tok.tokenId(for: "<|message_model|>") : nil
        self.ink2ThinkingId = isInkling2 ? tok.tokenId(for: "<|content_thinking|>") : nil
        self.ink2TextId = isInkling2 ? tok.tokenId(for: "<|content_text|>") : nil
        self.ink2InvokeToolId = isInkling2 ? tok.tokenId(for: "<|content_invoke_tool_json|>") : nil
        self.ink2EndMessageId = isInkling2 ? tok.tokenId(for: "<|end_message|>") : nil
        let ink2Ids = Set([self.ink2MessageModelId, self.ink2ThinkingId, self.ink2TextId, self.ink2InvokeToolId, self.ink2EndMessageId].compactMap { $0 })
        self.ink2ControlIds = ink2Ids
        var preserved = ink2Ids
        if isChannelProtocol { for marker in QWToolCallParser.channelAllMarkers { if let cid = tok.tokenId(for: marker) { preserved.insert(cid) } } }
        self.stopScanner = QWEngineLifecycleActor.IncrementalStopScanner(stops: customStops)
        self.openThinkTag = openThinkTag
        self.endThinkCloseTag = endThinkCloseTag
        let closeBytes = Array(endThinkCloseTag.utf8)
        self.endThinkTargets = closeBytes.isEmpty ? [Self.endThinkUTF8] : [closeBytes]
        let envs = (toolCallEnvelope == .standard) ? [.standard] : [toolCallEnvelope, .standard]
        self.toolEnvelopes = envs
        if hasActiveTools {
            for env in envs {
                if let openId = tok.tokenId(for: env.openTag) { preserved.insert(openId) }
                if !env.closeTag.isEmpty, let closeId = tok.tokenId(for: env.closeTag) { preserved.insert(closeId) }
            }
            if envs.contains(.mistral) {
                for marker in ["[ARGS]", "[CALL_ID]"] {
                    if let mid = tok.tokenId(for: marker) { preserved.insert(mid) }
                }
            }
        }
        self.preservedSpecialIds = preserved
        self.toolOpenTargets = envs.compactMap { $0.openTag.isEmpty ? nil : Array($0.openTag.utf8) }
        self.toolCloseTargets = envs.compactMap { $0.closeTag.isEmpty ? nil : Array($0.closeTag.utf8) }
        self.streamDecoder = QWStreamDecoder(tok)
        let initialBytes = Array(initialPrefix.utf8)
        self.fullUTF8 = initialBytes
        self.jsonTracker.advance(utf8: initialBytes)
        self.remainingHealUTF8 = initialHealUTF8
        self.openThinkTokenId = openThinkTokenId
        self.inThinking = startsInThinking
        self.onToken = onToken
        self.onTokenLogprob = onTokenLogprob
        self.modelBackend = modelBackend
    }

    private static func matchesAt(_ utf8: [UInt8], offset: Int, needle: [UInt8]) -> Bool {
        for j in 0..<needle.count where utf8[offset + j] != needle[j] { return false }
        return true
    }

    static func containsBytesNearTail(_ utf8: [UInt8], needle: [UInt8], prevCount: Int) -> Bool {
        guard utf8.count >= needle.count else { return false }
        let start = max(0, prevCount - needle.count)
        let lastStart = utf8.count - needle.count
        guard start <= lastStart else { return false }
        for i in start...lastStart where utf8[i] == needle[0] && matchesAt(utf8, offset: i, needle: needle) {
            return true
        }
        return false
    }

    static func lastOffsetOfBytes(_ utf8: [UInt8], needle: [UInt8]) -> Int? {
        guard utf8.count >= needle.count else { return nil }
        for i in stride(from: utf8.count - needle.count, through: 0, by: -1)
        where utf8[i] == needle[0] && matchesAt(utf8, offset: i, needle: needle) {
            return i
        }
        return nil
    }

    private func appendPieceLocked(_ piece: String) -> Int {
        let prevCount = fullUTF8.count
        fullUTF8.append(contentsOf: piece.utf8)
        jsonTracker.advance(utf8: fullUTF8)
        if !sawToolCallOpen && toolOpenTargets.contains(where: {
            Self.containsBytesNearTail(fullUTF8, needle: $0, prevCount: prevCount)
        }) {
            sawToolCallOpen = true
        }
        return prevCount
    }

    private func isInsideUnclosedPair(_ open: [UInt8], _ close: [UInt8]) -> Bool {
        guard let lo = Self.lastOffsetOfBytes(fullUTF8, needle: open) else { return false }
        guard let lc = Self.lastOffsetOfBytes(fullUTF8, needle: close) else { return true }
        return lo > lc
    }

    private func insideOpenToolFunctionLocked() -> Bool {
        if isInsideUnclosedPair(Self.funcOpenUTF8, Self.funcCloseUTF8)
            || isInsideUnclosedPair(Self.invokeOpenUTF8, Self.invokeCloseUTF8)
            || isInsideUnclosedPair(Self.gcmlInvokeOpenUTF8, Self.gcmlInvokeCloseUTF8)
            || isInsideUnclosedPair(Self.dsmlInvokeOpenUTF8, Self.dsmlInvokeCloseUTF8)
            || isInsideUnclosedPair(Self.atemInvokeOpenUTF8, Self.atemInvokeCloseUTF8)
            || isInsideUnclosedPair(Self.hyV4CallOpenUTF8, Self.hyV4CallCloseUTF8) {
            return true
        }
        if sawToolCallOpen,
           let lo = toolOpenTargets.compactMap({ Self.lastOffsetOfBytes(fullUTF8, needle: $0) }).max() {
            let tail = String(decoding: fullUTF8[lo...], as: UTF8.self)
            if QWToolCallParser.firstCompleteToolCallEnd(in: tail, envelopes: toolEnvelopes) == nil {
                return true
            }
        }
        return false
    }

    private func emitAndReturnStringLocked(upTo utf8Limit: Int) -> String? {
        guard onToken != nil else {
            emittedUTF8Count = max(emittedUTF8Count, min(utf8Limit, fullUTF8.count))
            return nil
        }
        let clamped = min(utf8Limit, fullUTF8.count)
        guard clamped > emittedUTF8Count else { return nil }
        if let str = String(bytes: fullUTF8[emittedUTF8Count..<clamped], encoding: .utf8) {
            emittedUTF8Count = clamped
            return str.isEmpty ? nil : str
        }
        return nil
    }

    func processToken(
        _ id: Int,
        inferStart: Date,
        promptTokCount: Int,
        telemetry: QWEngineTelemetryRegistry,
        userTextContainsImEnd: Bool,
        imEndTokenId: Int,
        endThinkTokenId: Int,
        isConstrainedJson: Bool,
        stopOnSingleTool: Bool
    ) -> (shouldContinue: Bool, emitChunk: String?) {
        lock.withLock {
            if ttftSec == nil {
                ttftSec = max(0.0001, Date().timeIntervalSince(inferStart))
                telemetry.beginDecode(promptTokens: promptTokCount)
            } else {
                telemetry.recordDecodeToken()
            }
            let wasInThinking = inThinking
            var enteredThinkingByOpenToken = false
            if isInkling2 {
                if id == ink2ThinkingId {
                    inThinking = true
                } else if id == ink2EndMessageId || id == ink2MessageModelId || id == ink2TextId || id == ink2InvokeToolId {
                    inThinking = false
                    if id == ink2InvokeToolId { sawInk2ToolOpen = true }
                } else if inThinking {
                    reasoningTokenCount += 1
                }
            } else if !inThinking && !hasReceivedPiece, let openId = openThinkTokenId, id == openId {
                inThinking = true
                enteredThinkingByOpenToken = true
            } else if inThinking {
                reasoningTokenCount += 1
                if id == endThinkTokenId { inThinking = false }
            }
            var piece = ""
            if userTextContainsImEnd && id == imEndTokenId {
                let insideOpenJson = isConstrainedJson && (jsonTracker.completedByteOffset == nil)
                if insideOpenToolFunctionLocked() || insideOpenJson {
                    piece = tok.piece(imEndTokenId) ?? "<|im_end|>"
                } else {
                    stoppedByCustomRule = true
                    return (false, nil)
                }
            } else if let decoded = try? streamDecoder.decode(id, skipSpecialTokens: !preservedSpecialIds.contains(id)) {
                let insideOpenJson = isConstrainedJson && (jsonTracker.completedByteOffset == nil)
                let preserveEndThink = wasInThinking || insideOpenToolFunctionLocked() || insideOpenJson
                if decoded.isEmpty && enteredThinkingByOpenToken {
                    piece = openThinkTag
                } else if decoded.isEmpty && preserveEndThink && id == endThinkTokenId {
                    piece = endThinkCloseTag
                } else {
                    piece = decoded
                }
            }
            guard !piece.isEmpty else { return (true, nil) }

            if remainingHealUTF8 > 0 {
                let pBytes = Array(piece.utf8)
                if pBytes.count <= remainingHealUTF8 {
                    remainingHealUTF8 -= pBytes.count
                    healedConsumedTokens += 1
                    return (true, nil)
                }
                let tail = Array(pBytes.dropFirst(remainingHealUTF8))
                remainingHealUTF8 = 0
                piece = String(decoding: tail, as: UTF8.self)
                guard !piece.isEmpty else { return (true, nil) }
            }

            if !hasReceivedPiece {
                hasReceivedPiece = true
                if isConstrainedJson {
                    let trimmed = piece.drop(while: { $0.isWhitespace })
                    if trimmed.hasPrefix("{") { piece = String(trimmed.dropFirst()) }
                }
            }
            let prevCount = appendPieceLocked(piece)
            if inThinking && endThinkTargets.contains(where: {
                Self.containsBytesNearTail(fullUTF8, needle: $0, prevCount: prevCount)
            }) {
                inThinking = false
            }

            if !stopScanner.isEmpty, let match = stopScanner.firstMatch(in: fullUTF8, previousCount: prevCount) {
                matchedStopSequence = match.stop
                stoppedByCustomRule = true
                fullUTF8.removeSubrange(match.byteOffset..<fullUTF8.count)
                return (false, emitAndReturnStringLocked(upTo: fullUTF8.count))
            }
            if isConstrainedJson, let jsonEnd = jsonTracker.completedByteOffset {
                fullUTF8.removeSubrange(jsonEnd..<fullUTF8.count)
                stoppedByCustomRule = true
                return (false, emitAndReturnStringLocked(upTo: fullUTF8.count))
            }
            if stopOnSingleTool && isInkling2 && sawInk2ToolOpen && id == ink2EndMessageId {
                stoppedByCustomRule = true
                return (false, emitAndReturnStringLocked(upTo: fullUTF8.count))
            }
            if stopOnSingleTool && sawToolCallOpen
                && toolCloseTargets.contains(where: { Self.containsBytesNearTail(fullUTF8, needle: $0, prevCount: prevCount) }) {
                let text = String(decoding: fullUTF8, as: UTF8.self)
                if let closeEnd = QWToolCallParser.firstCompleteToolCallEnd(in: text, envelopes: toolEnvelopes) {
                    fullUTF8 = Array(text[..<closeEnd].utf8)
                    stoppedByCustomRule = true
                    return (false, emitAndReturnStringLocked(upTo: fullUTF8.count))
                }
            }
            let safeUTF8 = stopScanner.isEmpty
                ? fullUTF8.count
                : max(0, fullUTF8.count - stopScanner.heldSuffixUTF8Count(in: fullUTF8))
            return (true, emitAndReturnStringLocked(upTo: safeUTF8))
        }
    }

    func markStoppedByConstraint() {
        lock.withLock { stoppedByCustomRule = true }
    }

    func emitRemainderAndSnapshot() -> (
        fullText: String,
        ttftSec: Double?,
        matchedStopSequence: String?,
        stoppedByCustomRule: Bool,
        healedConsumedTokens: Int,
        reasoningTokenCount: Int,
        finalChunk: String?
    ) {
        lock.withLock {
            let tail = streamDecoder.flush()
            if !tail.isEmpty && !stoppedByCustomRule {
                let prev = appendPieceLocked(tail)
                if !stopScanner.isEmpty && matchedStopSequence == nil,
                   let match = stopScanner.firstMatch(in: fullUTF8, previousCount: prev) {
                    matchedStopSequence = match.stop
                    stoppedByCustomRule = true
                    fullUTF8.removeSubrange(match.byteOffset..<fullUTF8.count)
                }
            }
            let chunk = emitAndReturnStringLocked(upTo: fullUTF8.count)
            return (String(decoding: fullUTF8, as: UTF8.self), ttftSec, matchedStopSequence,
                    stoppedByCustomRule, healedConsumedTokens, reasoningTokenCount, chunk)
        }
    }
}
