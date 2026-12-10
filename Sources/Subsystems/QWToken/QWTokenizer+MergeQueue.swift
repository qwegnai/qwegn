// QWTokenizer+MergeQueue.swift — O(N log N) rank-batched min-heap + linked-list BPE merger for long words.
import Foundation

private struct BPEPairCandidate {
    let rank: Int
    let leftPos: Int32
    let leftVer: UInt32
    let rightVer: UInt32

    @inline(__always)
    static func comesBefore(_ lhs: BPEPairCandidate, _ rhs: BPEPairCandidate) -> Bool {
        if lhs.rank != rhs.rank { return lhs.rank < rhs.rank }
        return lhs.leftPos < rhs.leftPos
    }
}

private struct BPEMinHeap {
    private var storage: [BPEPairCandidate] = []

    var isEmpty: Bool { storage.isEmpty }
    var topRank: Int? { storage.first?.rank }

    mutating func reserveCapacity(_ capacity: Int) {
        storage.reserveCapacity(capacity)
    }

    @inline(__always)
    mutating func push(_ item: BPEPairCandidate) {
        var idx = storage.count
        storage.append(item)
        while idx > 0 {
            let parent = (idx - 1) >> 1
            if BPEPairCandidate.comesBefore(storage[idx], storage[parent]) {
                storage.swapAt(idx, parent)
                idx = parent
            } else {
                break
            }
        }
    }

    @inline(__always)
    mutating func pop() -> BPEPairCandidate {
        let top = storage[0]
        let last = storage.removeLast()
        if !storage.isEmpty {
            storage[0] = last
            siftDown(0)
        }
        return top
    }

    @inline(__always)
    private mutating func siftDown(_ start: Int) {
        let count = storage.count
        var idx = start
        while true {
            let left = (idx << 1) + 1
            if left >= count { break }
            let right = left + 1
            var best = left
            if right < count && BPEPairCandidate.comesBefore(storage[right], storage[left]) {
                best = right
            }
            if BPEPairCandidate.comesBefore(storage[best], storage[idx]) {
                storage.swapAt(idx, best)
                idx = best
            } else {
                break
            }
        }
    }
}

extension QWTokenizer {
    /// Rank-batched O(N log N) BPE merge preserving bit-exact parity with `bpeMergeInPlace`.
    func bpeMergeLongWordInPlace(_ word: inout [UInt32]) {
        let n = word.count
        guard n > 1 else { return }

        var syms = word
        var prev = [Int32](repeating: -1, count: n)
        var next = [Int32](repeating: -1, count: n)
        var alive = [Bool](repeating: true, count: n)
        var version = [UInt32](repeating: 0, count: n)

        for i in 0..<n {
            if i > 0 { prev[i] = Int32(i - 1) }
            if i + 1 < n { next[i] = Int32(i + 1) }
        }

        var heap = BPEMinHeap()
        heap.reserveCapacity(n)
        for i in 0..<(n - 1) {
            let k = (UInt64(syms[i]) << 32) | UInt64(syms[i + 1])
            if let rule = mergeRules[k] {
                heap.push(BPEPairCandidate(
                    rank: rule.rank, leftPos: Int32(i), leftVer: 0, rightVer: 0
                ))
            }
        }

        var mergedInBatch: [Int32] = []
        mergedInBatch.reserveCapacity(16)

        while let curRank = heap.topRank {
            mergedInBatch.removeAll(keepingCapacity: true)
            while let topRank = heap.topRank, topRank == curRank {
                let cand = heap.pop()
                let u = Int(cand.leftPos)
                guard alive[u], version[u] == cand.leftVer else { continue }
                let v = Int(next[u])
                guard v >= 0, alive[v], version[v] == cand.rightVer else { continue }
                let k = (UInt64(syms[u]) << 32) | UInt64(syms[v])
                guard let rule = mergeRules[k], rule.rank == curRank else { continue }

                syms[u] = rule.merged
                version[u] &+= 1
                alive[v] = false
                let w = Int(next[v])
                next[u] = Int32(w)
                if w >= 0 { prev[w] = Int32(u) }
                mergedInBatch.append(Int32(u))
            }

            // Enqueue newly formed adjacencies after finishing the curRank pass
            // so left-to-right non-overlapping pass order stays identical.
            for idx in mergedInBatch {
                let u = Int(idx)
                guard alive[u] else { continue }
                let pu = Int(prev[u])
                if pu >= 0 && alive[pu] {
                    let lk = (UInt64(syms[pu]) << 32) | UInt64(syms[u])
                    if let lRule = mergeRules[lk] {
                        heap.push(BPEPairCandidate(
                            rank: lRule.rank, leftPos: Int32(pu),
                            leftVer: version[pu], rightVer: version[u]
                        ))
                    }
                }
                let nu = Int(next[u])
                if nu >= 0 && alive[nu] {
                    let rk = (UInt64(syms[u]) << 32) | UInt64(syms[nu])
                    if let rRule = mergeRules[rk] {
                        heap.push(BPEPairCandidate(
                            rank: rRule.rank, leftPos: Int32(u),
                            leftVer: version[u], rightVer: version[nu]
                        ))
                    }
                }
            }
        }

        word.removeAll(keepingCapacity: true)
        var cur = 0
        while cur >= 0 {
            if alive[cur] { word.append(syms[cur]) }
            cur = Int(next[cur])
        }
    }
}
