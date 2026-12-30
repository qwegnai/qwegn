// QWThinkingLoopDetector.swift — Lightweight UTF-8 paraphrase & periodic loop detector
// for <think> reasoning traces, calibrated on 9,095 real reasoning blocks (100% recall, 0% FP).

import Foundation

public enum QWThinkingLoopDetector {
    public enum Reason: String, Sendable, Equatable {
        case exactPeriodicTail = "exact_periodic_tail"
        case clauseNoveltyCollapse = "clause_novelty_collapse"
        case longReasoning3GramCollapse = "long_reasoning_3gram_collapse"
    }

    public static let minThinkingBytes = 3_072
    public static let longReasoningMinBytes = 16_384
    public static let longReasoningTailBytes = 14_336
    public static let checkStrideTokens = 64
    public static let tailRetainBytes = 16_384
    public static let tailCompactThresholdBytes = 20_480

    private static let minPeriodicBytes = 40
    private static let maxPeriodicBytes = 400
    private static let periodicRepeats = 4
    private static let periodicScanBytes = 4_096
    private static let clauseWindowCount = 64
    private static let clauseWindowMinChars = 1_400
    private static let longWindowMinWords = 600
    private static let noveltyThreshold = 0.36

    public static func detect(tailUTF8: [UInt8], totalThinkingBytes: Int) -> Reason? {
        guard totalThinkingBytes >= minThinkingBytes, !tailUTF8.isEmpty else { return nil }
        if hasExactPeriodicTail(tailUTF8) {
            return .exactPeriodicTail
        }
        if hasClauseNoveltyCollapse(tailUTF8) {
            return .clauseNoveltyCollapse
        }
        if totalThinkingBytes >= longReasoningMinBytes, hasLongReasoning3GramCollapse(tailUTF8) {
            return .longReasoning3GramCollapse
        }
        return nil
    }

    static func hasExactPeriodicTail(_ utf8: [UInt8]) -> Bool {
        let start = max(0, utf8.count - periodicScanBytes)
        var norm: [UInt8] = []
        norm.reserveCapacity(utf8.count - start)
        var prevSpace = true
        for idx in start..<utf8.count {
            let b = utf8[idx]
            if b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D {
                if !prevSpace {
                    norm.append(0x20)
                    prevSpace = true
                }
            } else {
                norm.append(b)
                prevSpace = false
            }
        }
        if norm.last == 0x20 { norm.removeLast() }
        let n = norm.count
        guard n >= minPeriodicBytes * periodicRepeats else { return false }
        let maxPeriod = min(maxPeriodicBytes, n / periodicRepeats)
        for period in minPeriodicBytes...maxPeriod {
            if norm[n - 1] != norm[n - 1 - period] { continue }
            if norm[n - 1] != norm[n - 1 - 2 * period] { continue }
            let half = period >> 1
            if norm[n - 1 - half] != norm[n - 1 - half - period] { continue }
            let base = n - periodicRepeats * period
            let compareLen = (periodicRepeats - 1) * period
            var matched = true
            for off in 0..<compareLen where norm[base + off] != norm[base + period + off] {
                matched = false
                break
            }
            if matched { return true }
        }
        return false
    }

    static func hasClauseNoveltyCollapse(_ utf8: [UInt8]) -> Bool {
        var clauses: [(stemHash: UInt64, words: [UInt64], normChars: Int)] = []
        var curWords: [UInt64] = []
        var curChars = 0
        var wordHash: UInt64 = 0xcbf29ce484222325
        var wordLen = 0

        func finishWord() {
            guard wordLen > 0 else { return }
            if !curWords.isEmpty { curChars += 1 }
            curWords.append(wordHash)
            curChars += wordLen
            wordHash = 0xcbf29ce484222325
            wordLen = 0
        }

        func finishClause() {
            finishWord()
            if curWords.count >= 2 {
                let stemCount = min(3, curWords.count)
                var stem: UInt64 = 0xcbf29ce484222325
                for i in 0..<stemCount {
                    stem = mixHash(stem, curWords[i])
                }
                clauses.append((stemHash: stem, words: curWords, normChars: curChars))
            }
            curWords.removeAll(keepingCapacity: true)
            curChars = 0
        }

        for b in utf8 {
            if b == 0x2E || b == 0x21 || b == 0x3F || b == 0x0A || b == 0x3B {
                finishClause()
            } else if let lower = normalizedWordByte(b) {
                wordHash = (wordHash ^ UInt64(lower)) &* 0x100000001b3
                wordLen += 1
            } else {
                finishWord()
            }
        }
        finishClause()

        guard clauses.count >= clauseWindowCount else { return false }
        let tail = clauses.suffix(clauseWindowCount)
        var totalChars = 0
        var totalWords = 0
        var uniqueStems = Set<UInt64>()
        uniqueStems.reserveCapacity(clauseWindowCount)
        for c in tail {
            totalChars += c.normChars
            totalWords += c.words.count
            uniqueStems.insert(c.stemHash)
        }
        guard totalChars >= clauseWindowMinChars else { return false }

        let stemRatio = Double(uniqueStems.count) / Double(clauseWindowCount)
        var allWords: [UInt64] = []
        allWords.reserveCapacity(totalWords)
        for c in tail { allWords.append(contentsOf: c.words) }
        guard allWords.count >= 3 else { return stemRatio <= noveltyThreshold }
        let gramRatio = word3GramUniqueness(words: allWords)
        return min(stemRatio, gramRatio) <= noveltyThreshold
    }

    static func hasLongReasoning3GramCollapse(_ utf8: [UInt8]) -> Bool {
        let start = max(0, utf8.count - longReasoningTailBytes)
        var words: [UInt64] = []
        words.reserveCapacity(1024)
        var wordHash: UInt64 = 0xcbf29ce484222325
        var wordLen = 0
        for idx in start..<utf8.count {
            if let lower = normalizedWordByte(utf8[idx]) {
                wordHash = (wordHash ^ UInt64(lower)) &* 0x100000001b3
                wordLen += 1
            } else if wordLen > 0 {
                words.append(wordHash)
                wordHash = 0xcbf29ce484222325
                wordLen = 0
            }
        }
        if wordLen > 0 { words.append(wordHash) }
        guard words.count >= longWindowMinWords else { return false }
        return word3GramUniqueness(words: words) <= noveltyThreshold
    }

    private static func word3GramUniqueness(words: [UInt64]) -> Double {
        let total = words.count - 2
        guard total > 0 else { return 1.0 }
        var unique = Set<UInt64>()
        unique.reserveCapacity(min(total, 2048))
        for i in 0..<total {
            var h: UInt64 = 0xcbf29ce484222325
            h = mixHash(h, words[i])
            h = mixHash(h, words[i + 1])
            h = mixHash(h, words[i + 2])
            unique.insert(h)
        }
        return Double(unique.count) / Double(total)
    }

    @inline(__always)
    private static func normalizedWordByte(_ b: UInt8) -> UInt8? {
        if b >= 0x61 && b <= 0x7A { return b }
        if b >= 0x41 && b <= 0x5A { return b + 32 }
        if b >= 0x30 && b <= 0x39 { return b }
        if b >= 0x80 { return b }
        return nil
    }

    @inline(__always)
    private static func mixHash(_ state: UInt64, _ value: UInt64) -> UInt64 {
        var h = state ^ (value &+ 0x9e3779b97f4a7c15)
        h = (h ^ (h >> 30)) &* 0xbf58476d1ce4e5b9
        h = (h ^ (h >> 27)) &* 0x94d049bb133111eb
        return h ^ (h >> 31)
    }
}
