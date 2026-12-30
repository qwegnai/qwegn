// QWThinkingBudgetConstraint.swift — Token constraint capping thinking tokens
// and forcing </think> before max_tokens exhaustion while composing cleanly
// with an inner structured-output or tool-call constraint.

import Foundation
import QWHead

public final class QWThinkingBudgetConstraint: QWTokenConstraint, @unchecked Sendable {
    private static let endThinkBytes = Array("</think>".utf8)

    private let lock = NSLock()
    private let maxThinkingTokens: Int
    private let endThinkTokenId: Int
    private let forcedEndThinkAllowed: [Int]
    private let newlineTokenId: Int?
    private let postEndThinkTokenIds: [Int]
    private let softCloseGraceTokens: Int
    private let vocabularySize: Int
    private let hasValidEndThink: Bool
    private let forwardEndThinkToInner: Bool
    private let table: QWJSONTokenTable?
    private let tokenBytes: [[UInt8]?]?
    private let endThinkCloseBytesList: [[UInt8]]
    private let recentCap: Int
    private let openThinkTokenId: Int?
    private let inner: (any QWTokenConstraint)?
    private let isSpeculativeProbe: Bool

    private var awaitingThinkOpen: Bool
    private var inThinking: Bool
    private var thinkingTokens: Int = 0
    private var thinkingBytes: Int = 0
    private var recentUTF8: [UInt8] = []
    private var loopTailUTF8: [UInt8] = []
    private var forceCloseTriggered: Bool = false
    private var loopBreakReason: QWThinkingLoopDetector.Reason? = nil
    private var needsLeadingNewline: Bool = false
    private var postEndThinkActive: Bool = false
    private var postEndThinkIndex: Int = 0

    private enum AcceptAction {
        case none
        case single(Int)
        case endThinkForced(emitEndThink: Bool, checkPost: Bool)
        case trailingAfterEndThink(emitEndThink: Bool, bytes: [UInt8])
    }

    public init(
        maxThinkingTokens: Int,
        endThinkTokenId: Int,
        endThinkCloseTag: String? = nil,
        startsInThinking: Bool = true,
        openThinkTokenId: Int? = nil,
        vocabularySize: Int,
        table: QWJSONTokenTable? = nil,
        tokenBytes: [[UInt8]?]? = nil,
        inner: (any QWTokenConstraint)? = nil,
        forwardEndThinkToInner: Bool = true,
        newlineTokenId: Int? = nil,
        postEndThinkTokenIds: [Int] = [],
        softCloseGraceTokens: Int = 0
    ) {
        self.maxThinkingTokens = max(0, maxThinkingTokens)
        self.endThinkTokenId = endThinkTokenId
        self.forcedEndThinkAllowed = [endThinkTokenId]
        self.vocabularySize = vocabularySize
        let validId = endThinkTokenId >= 0 && endThinkTokenId < vocabularySize
        self.hasValidEndThink = validId
        self.newlineTokenId = newlineTokenId.flatMap {
            ($0 >= 0 && $0 < vocabularySize && $0 != endThinkTokenId) ? $0 : nil
        }
        self.postEndThinkTokenIds = postEndThinkTokenIds.filter {
            $0 >= 0 && $0 < vocabularySize && $0 != endThinkTokenId
        }
        self.softCloseGraceTokens = max(0, softCloseGraceTokens)
        self.forwardEndThinkToInner = forwardEndThinkToInner
        self.table = table
        let resolvedBytes = tokenBytes ?? table?.bytes
        self.tokenBytes = resolvedBytes
        var targets: [[UInt8]] = []
        if let tag = endThinkCloseTag, !tag.isEmpty {
            targets.append(Array(tag.utf8))
        } else if validId, let tb = resolvedBytes, endThinkTokenId < tb.count, let bytes = tb[endThinkTokenId],
                  let s = String(bytes: bytes, encoding: .utf8), QWChatStreamParser.isThinkCloseTag(s) {
            targets.append(bytes)
        } else {
            targets.append(Self.endThinkBytes)
        }
        self.endThinkCloseBytesList = targets
        let resolvedOpenThinkId = openThinkTokenId.flatMap {
            ($0 >= 0 && $0 < vocabularySize && $0 != endThinkTokenId) ? $0 : nil
        }
        self.openThinkTokenId = resolvedOpenThinkId
        self.awaitingThinkOpen = !startsInThinking && resolvedOpenThinkId != nil
        self.inThinking = startsInThinking
        let cap = max(64, targets.map(\.count).max() ?? 8)
        self.recentCap = cap
        self.inner = inner
        self.isSpeculativeProbe = false
        self.recentUTF8.reserveCapacity(cap * 2)
    }

    private init(
        cloning other: QWThinkingBudgetConstraint,
        awaitingThinkOpen: Bool,
        inThinking: Bool,
        thinkingTokens: Int,
        recentUTF8: [UInt8],
        forceCloseTriggered: Bool,
        needsLeadingNewline: Bool,
        postEndThinkActive: Bool,
        postEndThinkIndex: Int,
        innerClone: (any QWTokenConstraint)?
    ) {
        self.maxThinkingTokens = other.maxThinkingTokens
        self.endThinkTokenId = other.endThinkTokenId
        self.forcedEndThinkAllowed = other.forcedEndThinkAllowed
        self.newlineTokenId = other.newlineTokenId
        self.postEndThinkTokenIds = other.postEndThinkTokenIds
        self.softCloseGraceTokens = other.softCloseGraceTokens
        self.vocabularySize = other.vocabularySize
        self.hasValidEndThink = other.hasValidEndThink
        self.forwardEndThinkToInner = other.forwardEndThinkToInner
        self.table = other.table
        self.tokenBytes = other.tokenBytes
        self.endThinkCloseBytesList = other.endThinkCloseBytesList
        self.recentCap = other.recentCap
        self.openThinkTokenId = other.openThinkTokenId
        self.inner = innerClone
        self.isSpeculativeProbe = true
        self.awaitingThinkOpen = awaitingThinkOpen
        self.inThinking = inThinking
        self.thinkingTokens = thinkingTokens
        self.recentUTF8 = recentUTF8
        self.forceCloseTriggered = forceCloseTriggered
        self.needsLeadingNewline = needsLeadingNewline
        self.postEndThinkActive = postEndThinkActive
        self.postEndThinkIndex = postEndThinkIndex
    }

    /// Non-nil when the in-engine `<think>` paraphrase loop-breaker forced an early close.
    public var triggeredLoopBreakReason: QWThinkingLoopDetector.Reason? {
        lock.withLock { loopBreakReason }
    }

    public var allowsSpeculation: Bool {
        if QWConstrainedSpeculationGate.isEnabled {
            return inner?.allowsSpeculation ?? true
        }
        switch currentAllowedDecision() {
        case .forceNewline, .forceEndThink, .forcePostEndThink:
            return false
        case .unconstrained, .forwardInner, .forwardInnerOrOpenThink:
            return inner?.allowsSpeculation ?? true
        }
    }

    public func makeSpeculativeProbe() -> (any QWTokenConstraint)? {
        cloneConcrete()
    }

    private func cloneConcrete() -> QWThinkingBudgetConstraint? {
        let snap = lock.withLock {
            (awaitingThinkOpen, inThinking, thinkingTokens, recentUTF8, forceCloseTriggered, needsLeadingNewline, postEndThinkActive, postEndThinkIndex)
        }
        let innerClone: (any QWTokenConstraint)?
        if let inner {
            guard let cloned = inner.makeSpeculativeProbe() else { return nil }
            innerClone = cloned
        } else {
            innerClone = nil
        }
        return QWThinkingBudgetConstraint(
            cloning: self,
            awaitingThinkOpen: snap.0,
            inThinking: snap.1,
            thinkingTokens: snap.2,
            recentUTF8: snap.3,
            forceCloseTriggered: snap.4,
            needsLeadingNewline: snap.5,
            postEndThinkActive: snap.6,
            postEndThinkIndex: snap.7,
            innerClone: innerClone
        )
    }

    public func proposeCanonicalDrafts(maxCount: Int) -> [Int] {
        guard QWConstrainedSpeculationGate.isEnabled, maxCount > 0 else { return [] }
        switch currentAllowedDecision() {
        case .unconstrained:
            return []
        case .forwardInner, .forwardInnerOrOpenThink:
            return inner?.proposeCanonicalDrafts(maxCount: maxCount) ?? []
        case .forceNewline, .forceEndThink, .forcePostEndThink:
            guard let probe = cloneConcrete() else {
                return [endThinkTokenId]
            }
            var out: [Int] = []
            while out.count < maxCount {
                let tok: Int
                switch probe.currentAllowedDecision() {
                case .forceNewline(let t): tok = t
                case .forceEndThink: tok = endThinkTokenId
                case .forcePostEndThink(let t): tok = t
                case .unconstrained, .forwardInner, .forwardInnerOrOpenThink:
                    if out.count < maxCount {
                        out.append(contentsOf: probe.proposeCanonicalDrafts(maxCount: maxCount - out.count))
                    }
                    return out
                }
                out.append(tok)
                guard (try? probe.accept(tok)) != nil else { return out }
            }
            return out
        }
    }

    public var isUnconstrainedNow: Bool {
        let state: (awaitingOpen: Bool, inThinking: Bool, allowSpec: Bool, forcingPost: Bool) = lock.withLock {
            if awaitingThinkOpen {
                return (true, false, true, false)
            }
            if !inThinking {
                let forcingPost = postEndThinkActive && postEndThinkIndex < postEndThinkTokenIds.count
                return (false, false, true, forcingPost)
            }
            if !hasValidEndThink || forceCloseTriggered { return (false, true, false, false) }
            return (false, true, (maxThinkingTokens - thinkingTokens) > 16, false)
        }
        if state.awaitingOpen { return inner?.isUnconstrainedNow ?? true }
        if state.forcingPost { return false }
        if state.inThinking { return state.allowSpec }
        return inner?.isUnconstrainedNow ?? true
    }

    public var speculationBoundaryToken: Int? {
        let thinkingBoundary: (active: Bool, token: Int?) = lock.withLock {
            if inThinking {
                return (true, hasValidEndThink ? endThinkTokenId : nil)
            }
            return (false, nil)
        }
        if thinkingBoundary.active {
            return thinkingBoundary.token ?? inner?.speculationBoundaryToken
        }
        return inner?.speculationBoundaryToken
    }

    private enum AllowedDecision {
        case forceNewline(Int)
        case forceEndThink
        case forcePostEndThink(Int)
        case unconstrained
        case forwardInner
        case forwardInnerOrOpenThink(Int)
    }

    private func currentAllowedDecision() -> AllowedDecision {
        lock.withLock {
            if awaitingThinkOpen {
                if let openId = openThinkTokenId {
                    return .forwardInnerOrOpenThink(openId)
                }
                return .forwardInner
            }
            if !inThinking {
                if postEndThinkActive && postEndThinkIndex < postEndThinkTokenIds.count {
                    return .forcePostEndThink(postEndThinkTokenIds[postEndThinkIndex])
                }
                return .forwardInner
            }
            if hasValidEndThink {
                let hardCap = maxThinkingTokens + softCloseGraceTokens
                if forceCloseTriggered || thinkingTokens >= hardCap {
                    if needsLeadingNewline, let nl = newlineTokenId, thinkingTokens <= hardCap {
                        return .forceNewline(nl)
                    }
                    return .forceEndThink
                }
            }
            return .unconstrained
        }
    }

    public func allowedTokens() throws -> [Int]? {
        switch currentAllowedDecision() {
        case .forceNewline(let nl):
            return [nl]
        case .forceEndThink:
            return forcedEndThinkAllowed
        case .forcePostEndThink(let tok):
            return [tok]
        case .unconstrained:
            return nil
        case .forwardInner:
            return try inner?.allowedTokens()
        case .forwardInnerOrOpenThink(let openId):
            guard var innerAllowed = try inner?.allowedTokens() else { return nil }
            if !innerAllowed.contains(openId) {
                innerAllowed.append(openId)
                innerAllowed.sort()
            }
            return innerAllowed
        }
    }

    public func writeAllowedTokens(into scratch: inout [Int]) throws -> Bool {
        switch currentAllowedDecision() {
        case .forceNewline(let nl):
            scratch.removeAll(keepingCapacity: true)
            scratch.append(nl)
            return true
        case .forceEndThink:
            scratch.removeAll(keepingCapacity: true)
            scratch.append(endThinkTokenId)
            return true
        case .forcePostEndThink(let tok):
            scratch.removeAll(keepingCapacity: true)
            scratch.append(tok)
            return true
        case .unconstrained:
            return false
        case .forwardInner:
            return try inner?.writeAllowedTokens(into: &scratch) ?? false
        case .forwardInnerOrOpenThink(let openId):
            guard try inner?.writeAllowedTokens(into: &scratch) ?? false else { return false }
            if !scratch.contains(openId) {
                scratch.append(openId)
                scratch.sort()
            }
            return true
        }
    }

    public func accept(_ token: Int) throws {
        let action: AcceptAction = lock.withLock { acceptLocked(token) }
        switch action {
        case .none:
            break
        case .single(let tok):
            try inner?.accept(tok)
        case .endThinkForced(let emitEndThink, let checkPost):
            if emitEndThink {
                try inner?.accept(endThinkTokenId)
            }
            if checkPost {
                let innerUnconstrained = (try? inner?.allowedTokens()) == nil
                if innerUnconstrained {
                    lock.withLock {
                        if !inThinking {
                            postEndThinkActive = true
                            postEndThinkIndex = 0
                        }
                    }
                }
            }
        case .trailingAfterEndThink(let emitEndThink, let trailingBytes):
            try forwardTrailingAfterEndThink(emitEndThink: emitEndThink, trailingBytes: trailingBytes)
        }
    }

    private func acceptLocked(_ token: Int) -> AcceptAction {
        if awaitingThinkOpen {
            awaitingThinkOpen = false
            if let openId = openThinkTokenId, token == openId {
                inThinking = true
                return .none
            }
            inThinking = false
            return .single(token)
        }
        guard inThinking else {
            if postEndThinkActive {
                postEndThinkIndex += 1
                if postEndThinkIndex >= postEndThinkTokenIds.count {
                    postEndThinkActive = false
                }
            }
            return .single(token)
        }
        if hasValidEndThink && token == endThinkTokenId {
            let wasForced = forceCloseTriggered || thinkingTokens >= maxThinkingTokens
            inThinking = false
            forceCloseTriggered = false
            needsLeadingNewline = false
            recentUTF8.removeAll(keepingCapacity: false)
            loopTailUTF8.removeAll(keepingCapacity: false)
            thinkingBytes = 0
            let checkPost = wasForced && !postEndThinkTokenIds.isEmpty
            return .endThinkForced(emitEndThink: forwardEndThinkToInner, checkPost: checkPost)
        }
        if forceCloseTriggered && needsLeadingNewline && token == newlineTokenId {
            thinkingTokens += 1
            needsLeadingNewline = false
            appendRecentBytesLocked([UInt8(ascii: "\n")])
            return .none
        }
        thinkingTokens += 1
        if let tokenBytes, token >= 0, token < tokenBytes.count, token < vocabularySize,
           let bytes = tokenBytes[token], !bytes.isEmpty {
            appendRecentBytesLocked(bytes)
            if !isSpeculativeProbe {
                appendLoopTailBytesLocked(bytes)
            }
            if let action = checkMultiTokenEndThinkLocked() {
                return action
            }
        }
        if inThinking && hasValidEndThink && !forceCloseTriggered && !isSpeculativeProbe
            && thinkingBytes >= QWThinkingLoopDetector.minThinkingBytes
            && (thinkingTokens % QWThinkingLoopDetector.checkStrideTokens == 0),
           let reason = QWThinkingLoopDetector.detect(
               tailUTF8: loopTailUTF8,
               totalThinkingBytes: thinkingBytes
           ) {
            forceCloseTriggered = true
            loopBreakReason = reason
            needsLeadingNewline = (newlineTokenId != nil) && (recentUTF8.last != UInt8(ascii: "\n"))
            return .none
        }
        if inThinking && hasValidEndThink && thinkingTokens >= maxThinkingTokens {
            let hardCap = maxThinkingTokens + softCloseGraceTokens
            if softCloseGraceTokens == 0 || thinkingTokens >= hardCap || Self.endsAtNaturalBoundary(recentUTF8) {
                forceCloseTriggered = true
                needsLeadingNewline = (newlineTokenId != nil) && (recentUTF8.last != UInt8(ascii: "\n"))
            }
        }
        return .none
    }

    private func appendLoopTailBytesLocked(_ bytes: [UInt8]) {
        thinkingBytes += bytes.count
        loopTailUTF8.append(contentsOf: bytes)
        if loopTailUTF8.count > QWThinkingLoopDetector.tailCompactThresholdBytes {
            let keep = QWThinkingLoopDetector.tailRetainBytes
            let drop = loopTailUTF8.count - keep
            loopTailUTF8.withUnsafeMutableBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                memmove(base, base.advanced(by: drop), keep)
            }
            loopTailUTF8.removeLast(drop)
        }
    }

    private func appendRecentBytesLocked(_ bytes: [UInt8]) {
        recentUTF8.append(contentsOf: bytes)
        if recentUTF8.count > recentCap {
            let drop = recentUTF8.count - recentCap
            recentUTF8.withUnsafeMutableBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                memmove(base, base.advanced(by: drop), recentCap)
            }
            recentUTF8.removeLast(drop)
        }
    }

    private func checkMultiTokenEndThinkLocked() -> AcceptAction? {
        var matchEnd: Int?
        for target in endThinkCloseBytesList {
            if let end = Self.endOfSubslice(recentUTF8, target), matchEnd.map({ end < $0 }) ?? true {
                matchEnd = end
            }
        }
        guard let matchEnd else { return nil }
        inThinking = false
        forceCloseTriggered = false
        needsLeadingNewline = false
        let trailingBytes = Array(recentUTF8[matchEnd...])
        recentUTF8.removeAll(keepingCapacity: false)
        loopTailUTF8.removeAll(keepingCapacity: false)
        thinkingBytes = 0
        let emitEndThink = hasValidEndThink && forwardEndThinkToInner
        if !emitEndThink && trailingBytes.isEmpty { return AcceptAction.none }
        if emitEndThink && trailingBytes.isEmpty { return .single(endThinkTokenId) }
        return .trailingAfterEndThink(emitEndThink: emitEndThink, bytes: trailingBytes)
    }

    private func forwardTrailingAfterEndThink(emitEndThink: Bool, trailingBytes: [UInt8]) throws {
        if emitEndThink {
            try inner?.accept(endThinkTokenId)
        }
        if !trailingBytes.isEmpty {
            let toks: [Int]
            if let table {
                let excluded: Set<Int> = hasValidEndThink ? [endThinkTokenId] : []
                let limit = vocabularySize
                toks = table.greedyTokenizePrefix(
                    bytes: trailingBytes,
                    maxTokens: trailingBytes.count,
                    excludedTokens: excluded,
                    acceptToken: { $0 < limit }
                ).tokens
            } else if let tokenBytes {
                toks = decomposeBytes(trailingBytes, using: tokenBytes)
            } else {
                toks = []
            }
            for tok in toks {
                try inner?.accept(tok)
            }
        }
    }

    private static func endsAtNaturalBoundary(_ utf8: [UInt8]) -> Bool {
        guard let last = utf8.last else { return false }
        if last == 0x0A || last == 0x0D { return true }
        var idx = utf8.count - 1
        var skipped = 0
        while idx >= 0 && skipped < 2 {
            let b = utf8[idx]
            if b == 0x20 || b == 0x09 || b == UInt8(ascii: "\"") || b == UInt8(ascii: "'")
                || b == UInt8(ascii: ")") || b == UInt8(ascii: "]") || b == UInt8(ascii: "*") {
                idx -= 1
                skipped += 1
            } else {
                break
            }
        }
        guard idx >= 0 else { return false }
        let b = utf8[idx]
        return b == 0x2E || b == 0x21 || b == 0x3F || b == 0x3A
    }

    private func decomposeBytes(_ target: [UInt8], using table: [[UInt8]?]) -> [Int] {
        var out: [Int] = []
        var offset = 0
        while offset < target.count {
            var bestLen = 0
            var bestToken = -1
            let remaining = target.count - offset
            for tok in 0..<min(vocabularySize, table.count) where tok != endThinkTokenId {
                guard let b = table[tok], !b.isEmpty, b.count <= remaining, b.count > bestLen else { continue }
                if target[offset..<(offset + b.count)].elementsEqual(b) {
                    bestLen = b.count
                    bestToken = tok
                    if bestLen == remaining { break }
                }
            }
            guard bestToken >= 0, bestLen > 0 else { break }
            out.append(bestToken)
            offset += bestLen
        }
        return out
    }

    private static func endOfSubslice(_ haystack: [UInt8], _ needle: [UInt8]) -> Int? {
        guard !needle.isEmpty, haystack.count >= needle.count else { return nil }
        let limit = haystack.count - needle.count
        for i in 0...limit where haystack[i] == needle[0] {
            var match = true
            for j in 1..<needle.count where haystack[i + j] != needle[j] {
                match = false
                break
            }
            if match { return i + needle.count }
        }
        return nil
    }
}
