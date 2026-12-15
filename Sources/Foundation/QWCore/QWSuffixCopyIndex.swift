// QWSuffixCopyIndex.swift — Committed-only intrusive 4-gram hash-chain index for O(1)
// long-context (64K-2M+) PLD suffix lookup with zero steady-state decode allocations.

import Foundation

/// Intrusive 4-gram hash-chain over committed token history (`O(1)` incremental ingest,
/// `O(1)` bounded-hop lookup across arbitrary `64K–2M+` prefixes, zero early-prefix eviction).
public final class QWSuffixCopyIndex: @unchecked Sendable {
    public static let minIndexedLength = 4096
    private static let bucketBits = 18
    private static let bucketCount = 1 << bucketBits
    private static let bucketMask = bucketCount - 1
    private static let maxWalkHops = 64
    private static let maxTotalWalkSteps = 256

    private var head: ContiguousArray<Int32> = []
    private var prevPos: ContiguousArray<Int32> = []
    public private(set) var indexedCount: Int = 0
    private var sentinelFirst: Int64 = 0
    private var sentinelMid: Int64 = 0
    private var sentinelLast: Int64 = 0

    public init() {}

    public func reset() {
        if !head.isEmpty {
            head.withUnsafeMutableBufferPointer { $0.initialize(repeating: -1) }
        }
        indexedCount = 0
        sentinelFirst = 0
        sentinelMid = 0
        sentinelLast = 0
    }

    @inline(__always)
    private static func hash4(_ a: Int, _ b: Int, _ c: Int, _ d: Int) -> Int {
        var h = UInt64(bitPattern: Int64(a)) &* 0x9E37_79B9_7F4A_7C15
        h ^= (UInt64(bitPattern: Int64(b)) &* 0xBF58_476D_1CE4_E5B9)
        h ^= (UInt64(bitPattern: Int64(c)) &* 0x94D0_49BB_1331_11EB)
        h ^= (UInt64(bitPattern: Int64(d)) &* 0xD6E8_FEB8_6659_FD93)
        h ^= h >> 30
        h &*= 0xBF58_476D_1CE4_E5B9
        h ^= h >> 27
        return Int(truncatingIfNeeded: h) & bucketMask
    }

    /// Incrementally indexes committed tokens in `history` (lazily allocating only at `>= minIndexedLength`).
    public func ingestCommitted<T: FixedWidthInteger>(_ history: [T]) {
        let count = history.count
        guard count >= Self.minIndexedLength else {
            if indexedCount > 0 { reset() }
            return
        }
        if indexedCount > 0 {
            if count < indexedCount
                || Int64(history[0]) != sentinelFirst
                || Int64(history[indexedCount >> 1]) != sentinelMid
                || Int64(history[indexedCount - 1]) != sentinelLast {
                reset()
            }
        }
        if head.isEmpty {
            head = ContiguousArray<Int32>(repeating: -1, count: Self.bucketCount)
        }
        let targetCap = max(count + 4096, prevPos.count)
        if prevPos.count < count {
            let newSize = max(targetCap, prevPos.count * 2)
            prevPos.reserveCapacity(newSize)
            prevPos.append(contentsOf: repeatElement(Int32(-1), count: newSize - prevPos.count))
        }
        let startPos = indexedCount
        guard count > startPos else { return }
        history.withUnsafeBufferPointer { buf in
            head.withUnsafeMutableBufferPointer { hPtr in
                prevPos.withUnsafeMutableBufferPointer { pPtr in
                    let lo = max(3, startPos)
                    if startPos < 3 {
                        for pos in startPos..<min(3, count) {
                            pPtr[pos] = -1
                        }
                    }
                    if lo < count {
                        for pos in lo..<count {
                            let h = Self.hash4(
                                Int(buf[pos - 3]), Int(buf[pos - 2]),
                                Int(buf[pos - 1]), Int(buf[pos])
                            )
                            pPtr[pos] = hPtr[h]
                            hPtr[h] = Int32(pos)
                        }
                    }
                }
            }
        }
        indexedCount = count
        sentinelFirst = Int64(history[0])
        sentinelMid = Int64(history[count >> 1])
        sentinelLast = Int64(history[count - 1])
    }

    /// Bounded-hop O(1) suffix match over the full indexed history `[0 ..< history.count)`.
    /// Returns the longest match in `[minMatchLen ... maxMatchLen]` ending at `<= maxEndPos`.
    public func matchSuffix<T: FixedWidthInteger>(
        history: [T],
        extraToken: T?,
        maxCount: Int,
        minMatchLen: Int,
        maxMatchLen: Int,
        maxEndPos: Int? = nil
    ) -> (tokens: [Int], matchLen: Int)? {
        guard maxCount > 0, minMatchLen >= 4, maxMatchLen >= minMatchLen else { return nil }
        let baseCount = history.count
        let seqCount = baseCount + (extraToken != nil ? 1 : 0)
        guard seqCount > minMatchLen, indexedCount == baseCount, !head.isEmpty else { return nil }
        let maxN = min(maxMatchLen, seqCount - 1)
        guard maxN >= minMatchLen else { return nil }
        let startEnd = min(baseCount - 1, min(seqCount - 2, maxEndPos ?? (seqCount - 2)))
        guard startEnd >= minMatchLen - 1 else { return nil }

        return history.withUnsafeBufferPointer { buf in
            @inline(__always) func tok(_ idx: Int) -> Int {
                idx < baseCount ? Int(buf[idx]) : Int(extraToken!)
            }
            let t0 = tok(seqCount - 4)
            let t1 = tok(seqCount - 3)
            let t2 = tok(seqCount - 2)
            let t3 = tok(seqCount - 1)
            let bucket = Self.hash4(t0, t1, t2, t3)
            var pos = Int(head[bucket])
            var bestLen = 0
            var bestEnd = -1
            var hops = 0
            var steps = 0
            while pos >= minMatchLen - 1 && hops < Self.maxWalkHops && steps < Self.maxTotalWalkSteps {
                steps += 1
                let nextPos = Int(prevPos[pos])
                if pos <= startEnd {
                    hops += 1
                    if Int(buf[pos]) == t3 && Int(buf[pos - 1]) == t2
                        && Int(buf[pos - 2]) == t1 && Int(buf[pos - 3]) == t0 {
                        let limit = min(maxN, pos + 1)
                        var m = 4
                        while m < limit && Int(buf[pos - m]) == tok(seqCount - 1 - m) {
                            m += 1
                        }
                        if m >= minMatchLen && m > bestLen {
                            bestLen = m
                            bestEnd = pos
                            if bestLen == maxN { break }
                        }
                    }
                }
                pos = nextPos
            }
            guard bestLen >= minMatchLen, bestEnd >= 0 else { return nil }
            let avail = min(maxCount, seqCount - 1 - bestEnd)
            guard avail > 0 else { return nil }
            var out: [Int] = []
            out.reserveCapacity(avail)
            for k in 1...avail {
                out.append(tok(bestEnd + k))
            }
            return (tokens: out, matchLen: bestLen)
        }
    }
}
