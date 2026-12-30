// QWRadixPrefixTree.swift — 256-token page-chunked Radix tree for O(pages) prefix lookup.

import Foundation

/// Environment gate for H1.3 Radix-tree KV lookup, periodic checkpoints, and page deduplication.
public enum QWRadixKVGate {
    public static var isEnabled: Bool {
        ProcessInfo.processInfo.environment["QW_RADIX_KV"] != "0"
    }
}

/// Environment gate, context/latency-bounded slice resolver, and decode-weighted cadence planner
/// for scheduler-level prefill-decode interleaving.
public enum QWInterleavedPrefillGate {
    public static let defaultSliceTokens = 512
    public static let minDynamicSliceTokens = 64
    public static let defaultTargetSliceMs: Double = 30.0
    public static let maxDecodeStepsPerSlice = 8

    public static func explicitSliceOverride(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int? {
        guard let raw = environment["QW_INTERLEAVED_PREFILL_SLICE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty,
              let parsed = Int(raw) else {
            return nil
        }
        if parsed <= 0 { return 0 }
        return max(32, (parsed / 32) * 32)
    }

    public static var sliceTokens: Int {
        explicitSliceOverride() ?? defaultSliceTokens
    }

    public static var isEnabled: Bool {
        sliceTokens > 0
    }

    /// Context-depth fallback slice budget (`512` `<32K`, `256` `32K..<96K`, `128` `96K..<160K`, `64` `>=160K`).
    public static func contextDepthSliceTokens(
        prefillCursor: Int,
        maxSliceTokens: Int = defaultSliceTokens
    ) -> Int {
        let ceiling = max(32, (max(32, maxSliceTokens) / 32) * 32)
        let tier: Int
        if prefillCursor < 32_768 {
            tier = 512
        } else if prefillCursor < 98_304 {
            tier = 256
        } else if prefillCursor < 163_840 {
            tier = 128
        } else {
            tier = 64
        }
        let clamped = min(ceiling, max(min(minDynamicSliceTokens, ceiling), tier))
        return max(32, (clamped / 32) * 32)
    }

    /// Resolves the 32-aligned prefill slice row count when decode peers are active.
    public static func adaptiveSliceTokens(
        prefillCursor: Int,
        measuredMsPerToken: Double?,
        maxChunkRows: Int,
        targetSliceMs: Double = defaultTargetSliceMs,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        let safeMaxChunk = max(32, maxChunkRows)
        if let explicit = explicitSliceOverride(environment: environment) {
            if explicit <= 0 { return safeMaxChunk }
            return min(safeMaxChunk, explicit)
        }
        let maxAuto = min(safeMaxChunk, defaultSliceTokens)
        guard maxAuto > 32 else { return 32 }
        let floorTokens = min(minDynamicSliceTokens, maxAuto)
        let depthTokens = contextDepthSliceTokens(prefillCursor: prefillCursor, maxSliceTokens: maxAuto)
        guard let msPerTok = measuredMsPerToken, msPerTok.isFinite, msPerTok > 0 else {
            return depthTokens
        }
        let rawFeedback = Int((max(1.0, targetSliceMs) / msPerTok).rounded(.down))
        let alignedFeedback = max(32, (max(floorTokens, rawFeedback) / 32) * 32)
        let upperCap = min(maxAuto, max(depthTokens, min(maxAuto, depthTokens * 2)))
        return min(upperCap, max(floorTokens, alignedFeedback))
    }

    /// Computes how many decode steps (`1...maxSteps`) execute before the next prefill slice
    /// so foreground decode retains `>= ~55%` GPU duty cycle during deep-context background prefill.
    public static func decodeStepsBeforePrefillSlice(
        lastPrefillSliceMs: Double?,
        lastDecodeStepMs: Double?,
        prefillCursor: Int = 0,
        minSteps: Int = 1,
        maxSteps: Int = maxDecodeStepsPerSlice
    ) -> Int {
        let lo = max(1, minSteps)
        let hi = max(lo, maxSteps)
        guard let sliceMs = lastPrefillSliceMs, sliceMs.isFinite, sliceMs > 0 else {
            if prefillCursor >= 98_304 { return min(hi, max(lo, 4)) }
            if prefillCursor >= 32_768 { return min(hi, max(lo, 2)) }
            return lo
        }
        let decMs = (lastDecodeStepMs.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }) ?? 14.0
        if sliceMs <= decMs * 1.15 {
            return lo
        }
        let targetDecodeMs = sliceMs * 1.25
        let needed = Int(ceil(targetDecodeMs / max(0.5, decMs)))
        return min(hi, max(lo, needed))
    }
}

/// Thread-safe 256-token page-chunked Radix tree indexing cached prompt prefixes by `(mode, tokens)`.
public final class QWRadixPrefixTree<Key: Hashable & Sendable>: @unchecked Sendable {
    public struct CheckpointMatch: Sendable {
        public let key: Key
        public let matchedTokens: Int
        public let isSharedBase: Bool
    }

    public struct SharedPageDonorMatch: Sendable {
        public let donorKey: Key
        public let pageAlignedTokens: Int
    }

    private struct StoredCheckpoint {
        let key: Key
        let tailTokens: [Int]
        let tokenCount: Int
        let allowsSuffix: Bool
        let isSharedBase: Bool
    }

    private struct ChildEntry {
        let tokens: [Int32]
        let node: Node
    }

    private final class Node {
        var childrenByHash: [UInt64: [ChildEntry]] = [:]
        var checkpoints: [StoredCheckpoint] = []
        var suffixCapableKeys: Set<Key> = []

        func child(matching buf: UnsafeBufferPointer<Int>, start: Int, count: Int, hash: UInt64) -> Node? {
            guard let bucket = childrenByHash[hash] else { return nil }
            for entry in bucket where entry.tokens.count == count {
                var ok = true
                for i in 0..<count where entry.tokens[i] != Int32(truncatingIfNeeded: buf[start + i]) {
                    ok = false
                    break
                }
                if ok { return entry.node }
            }
            return nil
        }

        func getOrCreateChild(matching buf: UnsafeBufferPointer<Int>, start: Int, count: Int, hash: UInt64) -> Node {
            if let existing = child(matching: buf, start: start, count: count, hash: hash) {
                return existing
            }
            var stored: [Int32] = []
            stored.reserveCapacity(count)
            for i in 0..<count {
                stored.append(Int32(truncatingIfNeeded: buf[start + i]))
            }
            let created = Node()
            childrenByHash[hash, default: []].append(ChildEntry(tokens: stored, node: created))
            return created
        }
    }

    public let pageTokens: Int
    private let lock = NSLock()
    private var rootsByMode: [String: Node] = [:]
    private var keyPaths: [Key: (mode: String, edges: [(hash: UInt64, node: Node)])] = [:]
    private var recentPromptsByMode: [String: [[Int]]] = [:]
    private let maxRecentPromptsPerMode = 16

    public init(pageTokens: Int = 256) {
        self.pageTokens = max(1, pageTokens)
    }

    @inline(__always)
    private static func hashPage(_ buf: UnsafeBufferPointer<Int>, start: Int, count: Int) -> UInt64 {
        var h: UInt64 = 0xcbf29ce484222325
        let prime: UInt64 = 0x100000001b3
        let end = start + count
        var idx = start
        while idx < end {
            let v = UInt64(bitPattern: Int64(buf[idx]))
            h = (h ^ (v & 0xFF)) &* prime
            h = (h ^ ((v >> 8) & 0xFF)) &* prime
            h = (h ^ ((v >> 16) & 0xFF)) &* prime
            h = (h ^ ((v >> 24) & 0xFF)) &* prime
            idx += 1
        }
        return h
    }

    public func insert(
        key: Key,
        tokens: [Int],
        mode: String,
        allowsSuffix: Bool,
        isSharedBase: Bool
    ) {
        guard !tokens.isEmpty, !mode.isEmpty else { return }
        lock.withLock {
            removeLocked(key: key)
            let root = rootsByMode[mode] ?? {
                let created = Node()
                rootsByMode[mode] = created
                return created
            }()
            let fullPages = tokens.count / pageTokens
            var current = root
            var edges: [(hash: UInt64, node: Node)] = []
            edges.reserveCapacity(fullPages)
            tokens.withUnsafeBufferPointer { buf in
                for p in 0..<fullPages {
                    let start = p * pageTokens
                    let h = Self.hashPage(buf, start: start, count: pageTokens)
                    let next = current.getOrCreateChild(matching: buf, start: start, count: pageTokens, hash: h)
                    if allowsSuffix {
                        next.suffixCapableKeys.insert(key)
                    }
                    edges.append((hash: h, node: next))
                    current = next
                }
            }
            let tailStart = fullPages * pageTokens
            let tail = tailStart < tokens.count ? Array(tokens[tailStart..<tokens.count]) : []
            current.checkpoints.append(StoredCheckpoint(
                key: key,
                tailTokens: tail,
                tokenCount: tokens.count,
                allowsSuffix: allowsSuffix,
                isSharedBase: isSharedBase
            ))
            current.checkpoints.sort { $0.tokenCount > $1.tokenCount }
            keyPaths[key] = (mode: mode, edges: edges)
            recordRecentPromptLocked(tokens: tokens, mode: mode)
        }
    }

    public func remove(key: Key) {
        lock.withLock {
            removeLocked(key: key)
        }
    }

    /// Finds the longest valid checkpoint prefix (`< tokens.count` or `<= tokens.count` when `allowExact`) in `O(pages)`.
    public func lookupLongestCheckpoint(
        tokens: [Int],
        mode: String,
        fallbackSharedBaseMode: String? = nil,
        allowExact: Bool = true
    ) -> CheckpointMatch? {
        guard !tokens.isEmpty else { return nil }
        return lock.withLock {
            if let hit = lookupInModeLocked(
                tokens: tokens, mode: mode, sharedBaseOnly: false, allowExact: allowExact
            ) {
                return hit
            }
            if let baseMode = fallbackSharedBaseMode, baseMode != mode {
                return lookupInModeLocked(
                    tokens: tokens, mode: baseMode, sharedBaseOnly: true, allowExact: allowExact
                )
            }
            return nil
        }
    }

    /// Returns a suffix-capable donor key sharing the deepest `256`-token page boundary `< tokens.count`.
    public func lookupDeepestSharedPage(
        tokens: [Int],
        mode: String,
        fallbackSharedBaseMode: String? = nil,
        minExclusiveTokens: Int = 0
    ) -> SharedPageDonorMatch? {
        let maxUsableTokens = tokens.count - 1
        let maxPages = maxUsableTokens / pageTokens
        guard maxPages > 0 else { return nil }
        return lock.withLock {
            if let donor = deepestDonorInModeLocked(
                tokens: tokens, mode: mode, maxPages: maxPages, minExclusiveTokens: minExclusiveTokens
            ) {
                return donor
            }
            if let baseMode = fallbackSharedBaseMode, baseMode != mode {
                return deepestDonorInModeLocked(
                    tokens: tokens, mode: baseMode, maxPages: maxPages, minExclusiveTokens: minExclusiveTokens
                )
            }
            return nil
        }
    }

    /// Computes the longest common prefix (`>= minTokens` and `< tokens.count`) with recently seen prompts in `mode`.
    public func longestBranchPrefixLength(
        tokens: [Int],
        mode: String,
        minTokens: Int = 128
    ) -> Int? {
        guard tokens.count > minTokens else { return nil }
        return lock.withLock {
            guard let recent = recentPromptsByMode[mode] else { return nil }
            var best = 0
            for prev in recent {
                let bound = min(tokens.count, prev.count)
                var common = 0
                while common < bound && tokens[common] == prev[common] {
                    common += 1
                }
                if common >= minTokens && common < tokens.count && common < prev.count {
                    best = max(best, common)
                }
            }
            return best >= minTokens ? best : nil
        }
    }

    private func recordRecentPromptLocked(tokens: [Int], mode: String) {
        var list = recentPromptsByMode[mode] ?? []
        if let dupIdx = list.firstIndex(of: tokens) {
            list.remove(at: dupIdx)
        }
        list.append(tokens)
        if list.count > maxRecentPromptsPerMode {
            list.removeFirst(list.count - maxRecentPromptsPerMode)
        }
        recentPromptsByMode[mode] = list
    }

    private func lookupInModeLocked(
        tokens: [Int],
        mode: String,
        sharedBaseOnly: Bool,
        allowExact: Bool
    ) -> CheckpointMatch? {
        guard let root = rootsByMode[mode] else { return nil }
        let queryPages = tokens.count / pageTokens
        var pathNodes: [Node] = [root]
        pathNodes.reserveCapacity(queryPages + 1)
        var current = root
        var matchedFullPages = 0
        tokens.withUnsafeBufferPointer { buf in
            for p in 0..<queryPages {
                let start = p * pageTokens
                let h = Self.hashPage(buf, start: start, count: pageTokens)
                guard let next = current.child(matching: buf, start: start, count: pageTokens, hash: h) else {
                    break
                }
                current = next
                matchedFullPages = p + 1
                pathNodes.append(next)
            }
        }
        for depth in stride(from: matchedFullPages, through: 0, by: -1) {
            let node = pathNodes[depth]
            let baseCount = depth * pageTokens
            for cp in node.checkpoints {
                if sharedBaseOnly && !cp.isSharedBase { continue }
                if cp.tokenCount > tokens.count { continue }
                if cp.tokenCount == tokens.count {
                    if !allowExact { continue }
                } else if !cp.allowsSuffix {
                    continue
                }
                if cp.tailTokens.isEmpty {
                    return CheckpointMatch(key: cp.key, matchedTokens: cp.tokenCount, isSharedBase: cp.isSharedBase)
                }
                let remEnd = baseCount + cp.tailTokens.count
                guard remEnd <= tokens.count else { continue }
                var matchesTail = true
                for i in 0..<cp.tailTokens.count where tokens[baseCount + i] != cp.tailTokens[i] {
                    matchesTail = false
                    break
                }
                if matchesTail {
                    return CheckpointMatch(key: cp.key, matchedTokens: cp.tokenCount, isSharedBase: cp.isSharedBase)
                }
            }
        }
        return nil
    }

    private func deepestDonorInModeLocked(
        tokens: [Int],
        mode: String,
        maxPages: Int,
        minExclusiveTokens: Int
    ) -> SharedPageDonorMatch? {
        guard let root = rootsByMode[mode] else { return nil }
        var current = root
        var best: SharedPageDonorMatch?
        tokens.withUnsafeBufferPointer { buf in
            for p in 0..<maxPages {
                let start = p * pageTokens
                let h = Self.hashPage(buf, start: start, count: pageTokens)
                guard let next = current.child(matching: buf, start: start, count: pageTokens, hash: h) else {
                    break
                }
                current = next
                let alignedTokens = (p + 1) * pageTokens
                if alignedTokens > minExclusiveTokens, let donorKey = next.suffixCapableKeys.first {
                    best = SharedPageDonorMatch(donorKey: donorKey, pageAlignedTokens: alignedTokens)
                }
            }
        }
        return best
    }

    private func removeLocked(key: Key) {
        guard let info = keyPaths.removeValue(forKey: key),
              let root = rootsByMode[info.mode] else { return }
        var current = root
        for edge in info.edges {
            edge.node.suffixCapableKeys.remove(key)
            current = edge.node
        }
        current.checkpoints.removeAll { $0.key == key }
        for i in stride(from: info.edges.count - 1, through: 0, by: -1) {
            let child = info.edges[i].node
            let hash = info.edges[i].hash
            let parent = i == 0 ? root : info.edges[i - 1].node
            if child.childrenByHash.isEmpty && child.checkpoints.isEmpty && child.suffixCapableKeys.isEmpty {
                if var bucket = parent.childrenByHash[hash] {
                    bucket.removeAll { $0.node === child }
                    if bucket.isEmpty {
                        parent.childrenByHash.removeValue(forKey: hash)
                    } else {
                        parent.childrenByHash[hash] = bucket
                    }
                }
            } else {
                break
            }
        }
        if root.childrenByHash.isEmpty && root.checkpoints.isEmpty {
            rootsByMode.removeValue(forKey: info.mode)
        }
    }
}
