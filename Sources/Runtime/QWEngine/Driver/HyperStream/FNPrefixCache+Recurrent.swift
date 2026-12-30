// FNPrefixCache+Recurrent.swift — Descendant KV slicing, unified KV layout math,
// LSA cluster rebuilds, and sparse periodic checkpoint planning for QWHyperStreamRuntime.

import Foundation
import QWCore
import QWGEMM
import QWAttn

extension QWHyperStreamRuntime {
    static let recurrentCheckpointKVThresholdBytes = 64 << 20
    static let maxHyperStreamPeriodicCheckpoints = 4

    /// Unified byte-stride math for one `FNGPUAttnDecodeState` (trunk QSA or MTP).
    struct FNAttnKVLayout {
        let kvRowStride: Int
        let metaRowStride: Int
        let idxRowStride: Int
        let poolBlockStride: Int
        let pooledBufferBytes: Int
        let isMZFPolar: Bool
        let polarNibbleBytes: Int
        let polarRmsByteOff: Int
        let polarPendingRowBytes: Int

        init(_ a: FNGPUAttnDecodeState) {
            let cap = max(1, a.capacity)
            self.kvRowStride = a.k.bytes / cap
            self.metaRowStride = (a.kMeta.bytes > 2) ? (a.kMeta.bytes / cap) : 0
            if a.hasIndexCache {
                let polar = a.mzfMode.usesPolarSidecars && a.pooledPolarRmsByteOff > 0
                self.isMZFPolar = polar
                if polar {
                    let nibBytes = max(64, a.indexHeadDim / 2)
                    self.idxRowStride = 0
                    self.polarNibbleBytes = nibBytes
                    self.poolBlockStride = nibBytes + 2
                    self.pooledBufferBytes = a.pooled.bytes
                    self.polarRmsByteOff = a.pooledPolarRmsByteOff
                    self.polarPendingRowBytes = max(2, a.indexHeadDim * 2)
                } else {
                    self.idxRowStride = a.indexK.bytes / cap
                    self.polarNibbleBytes = 0
                    self.poolBlockStride = a.pooled.bytes / max(1, cap / 4)
                    self.pooledBufferBytes = a.pooled.bytes
                    self.polarRmsByteOff = 0
                    self.polarPendingRowBytes = 0
                }
            } else {
                self.isMZFPolar = false
                self.idxRowStride = 0
                self.polarNibbleBytes = 0
                self.poolBlockStride = 0
                self.pooledBufferBytes = 0
                self.polarRmsByteOff = 0
                self.polarPendingRowBytes = 0
            }
        }

        func fullBytes(tokens N: Int, clampedToBuffer: Bool = true) -> Int {
            if isMZFPolar {
                guard N > 0 else { return 0 }
                let blocks = (N + 3) / 4
                let maxBlocks = max(1, polarRmsByteOff / max(1, polarNibbleBytes))
                let effBlocks = clampedToBuffer ? min(maxBlocks, blocks) : blocks
                let pendingBytes = min(N, 4) * polarPendingRowBytes
                return 2 * (kvRowStride * N) + 2 * (metaRowStride * N) + effBlocks * poolBlockStride + pendingBytes
            }
            let rawPool = poolBlockStride * ((N + 3) / 4)
            let pool = clampedToBuffer ? min(pooledBufferBytes, rawPool) : rawPool
            return 2 * (kvRowStride * N) + 2 * (metaRowStride * N) + (idxRowStride * N) + pool
        }

        func recurrentBytes(tokens N: Int = 4, isMTP: Bool) -> Int {
            if isMZFPolar {
                let pendingBytes = min(max(0, N), 4) * polarPendingRowBytes
                let poolBytes = N > 0 ? poolBlockStride : 0
                return (isMTP ? (2 * kvRowStride + 2 * metaRowStride) : 0) + poolBytes + pendingBytes
            }
            return isMTP ? (2 * kvRowStride + 2 * metaRowStride + idxRowStride + poolBlockStride) : poolBlockStride
        }
    }

    struct FNDescendantKVSource {
        let data: Data
        let tokenCount: Int
        let layerOffsets: [Int]
        let mtpOffset: Int
    }

    struct FNPrefixDiskEntry {
        let url: URL
        let len: Int
        let hex: String
        let fileSize: Int
    }

    struct FNColdDiskSnapshot {
        var entries: [FNPrefixDiskEntry]? = nil
        var synced: Bool = false
    }

    struct FNRetainPlan: Equatable {
        let points: [Int]
        let periodicPoints: Set<Int>
        let canHoldFullDescendant: Bool
    }

    /// Snapshots `cacheDir` entries; skips `ssdWriteQueue` sync when `sync == false` to keep warm hits stall-free.
    func snapshotColdPrefixEntries(in cacheDir: URL, sync: Bool = true) -> [FNPrefixDiskEntry] {
        if sync { Self.drainSSDWriteQueue() }
        let fm = FileManager.default
        guard let files = try? fm.contentsOfDirectory(
            at: cacheDir, includingPropertiesForKeys: [.fileSizeKey]
        ) else {
            return []
        }
        var out: [FNPrefixDiskEntry] = []
        for file in files where file.pathExtension == "qwcache" && file.lastPathComponent.hasPrefix("fn_entry_") {
            let parts = file.deletingPathExtension().lastPathComponent.split(separator: "_")
            guard parts.count == 4, let len = Int(parts[3]), len > 0 else { continue }
            let size = (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            out.append(FNPrefixDiskEntry(url: file, len: len, hex: String(parts[2]), fileSize: size))
        }
        return out
    }

    /// Returns cached cold entries when synced; never poisons `snapshot` with an unsynced listing during in-flight writes.
    func ensureColdDiskSnapshot(in cacheDir: URL, sync: Bool, snapshot: inout FNColdDiskSnapshot) -> [FNPrefixDiskEntry] {
        if snapshot.synced, let cached = snapshot.entries { return cached }
        if sync {
            let entries = snapshotColdPrefixEntries(in: cacheDir, sync: true)
            snapshot.entries = entries
            snapshot.synced = true
            return entries
        }
        let anyInFlight = Self.hasAnyInFlightColdWrite()
        let entries = snapshotColdPrefixEntries(in: cacheDir, sync: false)
        if !anyInFlight {
            snapshot.entries = entries
            snapshot.synced = true
        }
        return entries
    }

    /// Computes exact byte offsets for a full (`!isCompact && !isRecurrentOnly`) `.qwcache` blob of length `M`
    /// purely from `M` (never clamping against current `a.pooled.bytes` across `--max-context` restarts).
    func validateAndLocateFullDescendant(
        data: Data,
        expectedTokens: ArraySlice<Int64>,
        requireMTP: Bool
    ) -> FNDescendantKVSource? {
        let N = expectedTokens.count
        let hdrSize = MemoryLayout<FNPrefixHeader>.size
        guard N > 0, data.count >= hdrSize else { return nil }
        return data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> FNDescendantKVSource? in
            guard let base = raw.baseAddress,
                  let hdr = FNPrefixHeader.read(from: base, count: data.count) else { return nil }
            let M = Int(hdr.tokenCount)
            let isCompact = (hdr.hasMTP & FNPrefixHeader.compactInPlaceBit) != 0
            let isRecurrent = (hdr.hasMTP & FNPrefixHeader.recurrentOnlyBit) != 0
            let descHasMTP = (hdr.hasMTP & 1) != 0
            guard hdr.magic == FNPrefixHeader.magic,
                  hdr.version == FNPrefixHeader.version,
                  !isCompact, !isRecurrent,
                  M >= N,
                  hdr.kvModeCode == kvModeCode(kvMode),
                  (!requireMTP || descHasMTP),
                  Int(hdr.vocabCount) == vocab,
                  Int(hdr.hiddenSize) == hidden,
                  Int(hdr.widthSize) == width,
                  Int(hdr.hcSize) == hc else {
                return nil
            }
            var offset = hdrSize
            let tokBytes = M * MemoryLayout<Int64>.size
            guard offset + tokBytes <= data.count else { return nil }
            let storedToks = UnsafeBufferPointer(
                start: base.advanced(by: offset).assumingMemoryBound(to: Int64.self),
                count: M
            )
            for (i, t) in expectedTokens.enumerated() where storedToks[i] != t { return nil }
            offset += tokBytes + (vocab + width + hidden + hc) * MemoryLayout<Float>.size
            var layerOffsets = [Int](repeating: 0, count: layerRecords.count)
            for (i, rec) in layerRecords.enumerated() {
                layerOffsets[i] = offset
                if let g = rec.gdn { offset += g.states[0].bytes + g.convState[0].bytes }
                if let p = rec.weights.ple { offset += p.history[0].bytes }
                if let a = rec.attnState {
                    offset += FNAttnKVLayout(a).fullBytes(tokens: M, clampedToBuffer: false)
                }
            }
            let mtpOffset = offset
            if descHasMTP, let mtp = self.mtp {
                offset += FNAttnKVLayout(mtp.attnState1).fullBytes(tokens: M, clampedToBuffer: false)
            }
            guard offset <= data.count else { return nil }
            return FNDescendantKVSource(data: data, tokenCount: M, layerOffsets: layerOffsets, mtpOffset: mtpOffset)
        }
    }

    /// Searches Tier-1 warm store then Tier-2 cold SSD for any full descendant blob whose prefix `0..<N` matches.
    func findFullDescendantKVSource(
        expectedTokens: ArraySlice<Int64>,
        requireMTP: Bool,
        rootHash: UInt64? = nil,
        cacheDir: URL?,
        diskSnapshot: inout FNColdDiskSnapshot
    ) -> FNDescendantKVSource? {
        let N = expectedTokens.count
        if let warm = prefixCacheWarmStore {
            for candidate in warm.fullCandidates(minTokens: N, rootHash: rootHash) {
                if let src = validateAndLocateFullDescendant(
                    data: candidate.blob, expectedTokens: expectedTokens, requireMTP: requireMTP
                ) {
                    warm.touch(name: candidate.name)
                    return src
                }
            }
        }
        guard prefixCacheSSDByteLimit > 0, let cacheDir else { return nil }
        let entries = ensureColdDiskSnapshot(in: cacheDir, sync: true, snapshot: &diskSnapshot)
        guard !entries.isEmpty else { return nil }
        let diskCandidates = entries.filter { cand in
            guard cand.len >= N else { return false }
            let minBytes = estimateMinimumFullBlobBytes(tokenCount: cand.len, requireMTP: requireMTP)
            return cand.fileSize == 0 || cand.fileSize >= minBytes
        }.sorted { $0.len < $1.len }
        for cand in diskCandidates {
            guard let mapped = try? Data(contentsOf: cand.url, options: .mappedIfSafe) else { continue }
            if let src = validateAndLocateFullDescendant(
                data: mapped, expectedTokens: expectedTokens, requireMTP: requireMTP
            ) {
                let donorURL = cand.url
                Self.ssdWriteQueue.async { QWPrefixColdStore.touch(donorURL) }
                return src
            }
        }
        return nil
    }

    /// Minimum byte size of a full (`!isRecurrentOnly`) `.qwcache` blob of `tokenCount` tokens (without DFlash tail).
    func estimateMinimumFullBlobBytes(tokenCount N: Int, requireMTP: Bool) -> Int {
        var bytes = MemoryLayout<FNPrefixHeader>.size
            + N * MemoryLayout<Int64>.size
            + (vocab + width + hidden + hc) * MemoryLayout<Float>.size
        for rec in layerRecords {
            if let g = rec.gdn { bytes += g.states[0].bytes + g.convState[0].bytes }
            if let p = rec.weights.ple { bytes += p.history[0].bytes }
            if let a = rec.attnState {
                bytes += FNAttnKVLayout(a).fullBytes(tokens: N, clampedToBuffer: false)
            }
        }
        if requireMTP, let mtp = self.mtp {
            bytes += FNAttnKVLayout(mtp.attnState1).fullBytes(tokens: N, clampedToBuffer: false)
        }
        return bytes
    }

    /// Computes exact attention KV bytes (trunk QSA + MTP) for `tokenCount` tokens.
    func estimateAttentionKVBytes(tokenCount N: Int, hasMTP: Bool) -> Int {
        guard N > 0 else { return 0 }
        var total = 0
        for rec in layerRecords {
            if let a = rec.attnState { total += FNAttnKVLayout(a).fullBytes(tokens: N) }
        }
        if hasMTP, let mtp = self.mtp {
            total += FNAttnKVLayout(mtp.attnState1).fullBytes(tokens: N)
        }
        return total
    }

    /// Computes recurrent-only checkpoint byte size (GDN + PLE + boundary + logits + trailing pooled blocks + DFlash).
    func estimateRecurrentCheckpointBytes(tokenCount N: Int, hasMTP: Bool, hasDFlash: Bool) -> Int {
        var bytes = MemoryLayout<FNPrefixHeader>.size
            + N * MemoryLayout<Int64>.size
            + (vocab + width + hidden + hc) * MemoryLayout<Float>.size
        for rec in layerRecords {
            if let g = rec.gdn { bytes += g.states[0].bytes + g.convState[0].bytes }
            if let p = rec.weights.ple { bytes += p.history[0].bytes }
            if let a = rec.attnState { bytes += FNAttnKVLayout(a).recurrentBytes(tokens: N, isMTP: false) }
        }
        if hasMTP, let mtp = self.mtp {
            bytes += FNAttnKVLayout(mtp.attnState1).recurrentBytes(tokens: N, isMTP: true)
        }
        if hasDFlash, let dflash = self.dflash {
            bytes += FNGPUDFlash.prefixPayloadBytes(config: dflash.config, tokenCount: N)
        }
        return bytes
    }

    /// Pure budget/stride planner for sparse HyperStream periodic checkpoints (`<= 4` including tail anchor).
    static func planSparsePeriodicCheckpoints(
        matchedTokens: Int,
        firstVis: Int,
        promptCount: Int,
        fullBytes: Int,
        recurrentBytes: Int,
        activeTierBudget: Int
    ) -> [Int] {
        let uncached = max(0, firstVis - matchedTokens)
        guard uncached >= 8192, activeTierBudget >= fullBytes + 2 * recurrentBytes else { return [] }
        let maxByBudget = max(1, min(maxHyperStreamPeriodicCheckpoints,
                                     (activeTierBudget * 3 / 10) / max(1, recurrentBytes)))
        let rawStride = max(4096, uncached / max(1, maxByBudget))
        let periodicStep = ((rawStride + 4095) / 4096) * 4096
        var periodic: [Int] = []
        var cursor = ((matchedTokens / periodicStep) + 1) * periodicStep
        while cursor <= firstVis - 2048 {
            if cursor >= 128 && cursor < promptCount { periodic.append(cursor) }
            cursor += periodicStep
        }
        if periodicStep > 4096 && firstVis >= 8192 {
            let tailAnchor = ((firstVis - 1024) / 4096) * 4096
            if tailAnchor > matchedTokens + 2048, tailAnchor < firstVis - 64,
               !periodic.contains(where: { abs($0 - tailAnchor) < 2048 }) {
                if periodic.count >= maxByBudget { periodic.removeLast() }
                periodic.append(tailAnchor)
            }
        }
        return periodic.prefix(maxByBudget).sorted()
    }

    /// Plans one 64-aligned near-tail recurrent-only checkpoint (~192..255 tokens before `firstVis`)
    /// so partial-suffix rewrites avoid re-prefilling long unchanged prefixes.
    static func planNearTailRecurrentCheckpoint(
        matchedTokens: Int,
        firstVis: Int,
        promptCount: Int,
        existingPoints: [Int],
        fullBytes: Int,
        recurrentBytes: Int,
        activeTierBudget: Int
    ) -> Int? {
        guard firstVis >= 1024,
              firstVis - matchedTokens >= 512,
              activeTierBudget >= fullBytes + recurrentBytes else { return nil }
        let tailLow = firstVis - 384
        let tailHigh = firstVis - 128
        if existingPoints.contains(where: { $0 >= tailLow && $0 <= tailHigh }) { return nil }
        let anchor = ((firstVis - 192) / 64) * 64
        guard anchor >= 128, anchor > matchedTokens + 64, anchor <= tailHigh, anchor < promptCount else {
            return nil
        }
        return anchor
    }

    static func planRetainPoints(
        explicitRetainLength: Int?,
        matchedTokens: Int,
        firstVisualTokenOffset: Int,
        promptCount: Int,
        sharedBranchPrefixLength: Int?,
        includeTrailingAutoRetain: Bool,
        fullBytes: Int,
        recurrentBytes: Int,
        warmCanHoldFull: Bool,
        warmByteLimit: Int,
        ssdByteLimit: Int,
        hasCacheDir: Bool
    ) -> FNRetainPlan {
        let firstVis = min(promptCount, max(0, firstVisualTokenOffset))
        let ssdCanHoldFull = ssdByteLimit > 0 && hasCacheDir && fullBytes <= ssdByteLimit
        guard warmCanHoldFull || ssdCanHoldFull else {
            return FNRetainPlan(points: [], periodicPoints: [], canHoldFullDescendant: false)
        }
        let activeTierBudget = max(warmCanHoldFull ? warmByteLimit : 0, ssdCanHoldFull ? ssdByteLimit : 0)
        let explicitAndBranch = QWTwoTierPrefixCache.computeRetainPoints(
            explicitRetainLength: explicitRetainLength,
            matchedTokens: matchedTokens,
            firstVisualTokenOffset: firstVis,
            promptCount: promptCount,
            sharedBranchPrefixLength: sharedBranchPrefixLength,
            periodicCheckpointInterval: 0,
            includeTrailingAutoRetain: includeTrailingAutoRetain
        ).filter { $0 >= 128 && $0 < promptCount && $0 > matchedTokens }
        let periodicList = Self.planSparsePeriodicCheckpoints(
            matchedTokens: matchedTokens, firstVis: firstVis, promptCount: promptCount,
            fullBytes: fullBytes, recurrentBytes: recurrentBytes, activeTierBudget: activeTierBudget
        )
        let explicitSet = Set(explicitAndBranch)
        var periodicOnly = Set(periodicList.filter { pt in
            !explicitSet.contains(pt) && !explicitAndBranch.contains(where: { abs($0 - pt) < 2048 })
        })
        if let nearTail = Self.planNearTailRecurrentCheckpoint(
            matchedTokens: matchedTokens, firstVis: firstVis, promptCount: promptCount,
            existingPoints: Array(explicitSet.union(periodicOnly)),
            fullBytes: fullBytes, recurrentBytes: recurrentBytes, activeTierBudget: activeTierBudget
        ) {
            periodicOnly.insert(nearTail)
        }
        let merged = Array(explicitSet.union(periodicOnly)).sorted()
        return FNRetainPlan(
            points: merged,
            periodicPoints: periodicOnly,
            canHoldFullDescendant: true
        )
    }

    /// Computes one-shot intermediate retain offsets anchored to the initial post-restore position.
    func computeHyperStreamRetainPlan(
        explicitRetainLength: Int?,
        matchedTokens: Int,
        firstVisualTokenOffset: Int,
        promptCount: Int,
        cacheHistory: [Int64],
        useSpec: Bool
    ) -> FNRetainPlan {
        let hasMTP = (useSpec || hasPrefixCacheTier) && mtp != nil
        let hasDFlash = isSingleStreamDFlashSlot
            && (useSpec || hasPrefixCacheTier) && dflash != nil && dflashPrefixMarker != nil
        let fullBytes = estimateAttentionKVBytes(tokenCount: promptCount, hasMTP: hasMTP)
            + estimateRecurrentCheckpointBytes(tokenCount: promptCount, hasMTP: hasMTP, hasDFlash: hasDFlash)
        let recBytes = estimateRecurrentCheckpointBytes(tokenCount: promptCount, hasMTP: hasMTP, hasDFlash: hasDFlash)
        return Self.planRetainPoints(
            explicitRetainLength: explicitRetainLength,
            matchedTokens: matchedTokens,
            firstVisualTokenOffset: firstVisualTokenOffset,
            promptCount: promptCount,
            sharedBranchPrefixLength: prefixCacheWarmStore?.sharedBranchPrefixLength(for: cacheHistory),
            includeTrailingAutoRetain: prefixCacheWarmStore?.hasSharedBase == true,
            fullBytes: fullBytes,
            recurrentBytes: recBytes,
            warmCanHoldFull: prefixCacheWarmStore?.canHold(bytes: fullBytes) == true,
            warmByteLimit: prefixCacheWarmStore?.byteLimit ?? 0,
            ssdByteLimit: prefixCacheSSDByteLimit,
            hasCacheDir: prefixCacheDirectory != nil
        )
    }

    /// Rebuilds QSA and MTP `lsaClusters` across `0..<count` after KV restoration or in-place tail truncation.
    func rebuildLSAClustersIfNeeded(count: Int, includeMTP: Bool) throws {
        var needsLegacyWard = false
        for rec in layerRecords {
            if let clusters = rec.attnState?.lsaClusters {
                if clusters.isEmeans { clusters.resetWatermark() }
                else { needsLegacyWard = true }
            }
        }
        if includeMTP, let clusters = mtp?.attnState1.lsaClusters {
            if clusters.isEmeans { clusters.resetWatermark() }
            else { needsLegacyWard = true }
        }
        guard needsLegacyWard, count >= 512, let (cb, enc) = arena.hal.begin() else { return }
        var encEnded = false
        defer { if !encEnded { enc.endEncoding() } }
        for rec in layerRecords {
            if let a = rec.attnState, let clusters = a.lsaClusters, !clusters.isEmeans {
                try QWQSAEncoders.encodeLSAClusterRange(
                    enc, hal: arena.hal, pooled: a.pooled, clusters: clusters,
                    pos0: 0, count: count, indexDim: rec.attn?.indexHeadDim ?? 128,
                    polarRmsByteOff: a.pooledPolarRmsByteOff
                )
            }
        }
        if includeMTP, let mtp = self.mtp, let clusters = mtp.attnState1.lsaClusters, !clusters.isEmeans {
            let idxDim = layerRecords.compactMap { $0.attn?.indexHeadDim }.first ?? 128
            try QWQSAEncoders.encodeLSAClusterRange(
                enc, hal: arena.hal, pooled: mtp.attnState1.pooled, clusters: clusters,
                pos0: 0, count: count, indexDim: idxDim,
                polarRmsByteOff: mtp.attnState1.pooledPolarRmsByteOff
            )
        }
        encEnded = true
        arena.hal.end(cb, enc)
        cb.waitUntilCompleted()
        if let err = cb.error { throw err }
    }

    /// Rebuilds Separate-K/V Page-256 `GQA-FMSA-2` multipoles across `0..<count` after `.qwcache` restore.
    func rebuildMZFMultipolesIfNeeded(
        count: Int, includeMTP: Bool, inPlaceKV: Bool, hasMTPSeed: Bool
    ) throws {
        guard mzfMode.usesFMSA2 else { return }
        if !inPlaceKV {
            for rec in layerRecords { rec.attnState?.multipoleState?.resetActiveSlot() }
            if includeMTP { mtp?.attnState1.multipoleState?.resetActiveSlot() }
        }
        let trunkTarget = max(0, count) >> 8
        let mtpCount = hasMTPSeed ? max(0, count - 1) : max(0, count)
        let mtpTarget = mtpCount >> 8
        let needsTrunk = trunkTarget > 0 && layerRecords.contains {
            ($0.attnState?.multipoleState?.builtPages ?? trunkTarget) < trunkTarget
        }
        let needsMTP = includeMTP && mtpTarget > 0
            && ((mtp?.attnState1.multipoleState?.builtPages ?? mtpTarget) < mtpTarget)
        guard needsTrunk || needsMTP, let (cb, enc) = arena.hal.begin() else { return }
        var encEnded = false
        defer { if !encEnded { enc.endEncoding() } }
        if needsTrunk {
            for rec in layerRecords {
                if let a = rec.attnState, let m = rec.attn {
                    try QWQSAEncoders.encodeStateUpdateMultipoles(
                        enc, hal: arena.hal, state: a, kvHeads: m.kvHeads, pos0: 0, count: count
                    )
                }
            }
        }
        if needsMTP, let mtp = self.mtp, case .attention(let m) = mtp.layer.mixer {
            try QWQSAEncoders.encodeStateUpdateMultipoles(
                enc, hal: arena.hal, state: mtp.attnState1, kvHeads: m.kvHeads, pos0: 0, count: mtpCount
            )
        }
        encEnded = true
        arena.hal.end(cb, enc)
        cb.waitUntilCompleted()
        if let err = cb.error { throw err }
    }

    func hasPrefixCacheEntry(named name: String, cacheDir: URL?) -> Bool {
        if prefixCacheWarmStore?.contains(name: name) == true { return true }
        if prefixCacheSSDByteLimit > 0, let cacheDir {
            Self.syncColdWriteIfInFlight(name)
            if FileManager.default.fileExists(atPath: cacheDir.appendingPathComponent(name).path) {
                return true
            }
        }
        return false
    }

    func copyRestoredLayers(
        srcAddr: Int, offsets: [Int], tokenCount N: Int,
        isRecurrentOnly: Bool, isLegacyCompact: Bool, inPlaceKV: Bool,
        descendant: FNDescendantKVSource?
    ) {
        let runCopy: (Int) -> Void = { descAddr in
            DispatchQueue.concurrentPerform(iterations: self.layerRecords.count) { idx in
                let rec = self.layerRecords[idx]
                var off = offsets[idx]
                let basePtr = UnsafeRawPointer(bitPattern: srcAddr)!
                if let g = rec.gdn {
                    let sBytes = g.states[0].bytes, csBytes = g.convState[0].bytes
                    self.arena.cpuPointer(of: g.states[0]).copyMemory(from: basePtr.advanced(by: off), byteCount: sBytes)
                    off += sBytes; g.stateParity = 0; g.clearDeferredReplay()
                    self.arena.cpuPointer(of: g.convState[0]).copyMemory(from: basePtr.advanced(by: off), byteCount: csBytes)
                    off += csBytes; g.convParity = 0
                }
                if let p = rec.weights.ple {
                    let hBytes = p.history[0].bytes
                    self.arena.cpuPointer(of: p.history[0]).copyMemory(from: basePtr.advanced(by: off), byteCount: hBytes)
                    off += hBytes; p.parity = 0
                }
                guard let a = rec.attnState else { return }
                self.copyRestoredAttentionLayer(
                    rec: rec, attn: a, layerIdx: idx, basePtr: basePtr, srcOff: off,
                    tokenCount: N, isRecurrentOnly: isRecurrentOnly, isLegacyCompact: isLegacyCompact,
                    inPlaceKV: inPlaceKV, descendant: descendant, descAddr: descAddr
                )
            }
        }
        if let desc = descendant {
            desc.data.withUnsafeBytes { (dRaw: UnsafeRawBufferPointer) in
                runCopy(dRaw.baseAddress.map { Int(bitPattern: $0) } ?? 0)
            }
        } else {
            runCopy(0)
        }
    }

    private func copySlicedKVPrefix(
        into a: FNGPUAttnDecodeState, layout L: FNAttnKVLayout,
        from srcPtr: UnsafeRawPointer, sourceStartOff: Int,
        sourceTokens M: Int, copyTokens N: Int, includePartialPoolBlock: Bool
    ) {
        var off = sourceStartOff
        let kvBytes = L.kvRowStride * N, metaBytes = L.metaRowStride * N
        arena.cpuPointer(of: a.k).copyMemory(from: srcPtr.advanced(by: off), byteCount: kvBytes); off += L.kvRowStride * M
        arena.cpuPointer(of: a.v).copyMemory(from: srcPtr.advanced(by: off), byteCount: kvBytes); off += L.kvRowStride * M
        if L.metaRowStride > 0 {
            arena.cpuPointer(of: a.kMeta).copyMemory(from: srcPtr.advanced(by: off), byteCount: metaBytes); off += L.metaRowStride * M
            arena.cpuPointer(of: a.vMeta).copyMemory(from: srcPtr.advanced(by: off), byteCount: metaBytes); off += L.metaRowStride * M
        }
        if L.isMZFPolar {
            let nib = L.polarNibbleBytes
            let maxB = max(1, L.polarRmsByteOff / max(1, nib))
            let copyBlocks = min(maxB, includePartialPoolBlock ? ((N + 3) / 4) : (N / 4))
            let poolDst = arena.cpuPointer(of: a.pooled)
            if copyBlocks > 0 {
                poolDst.copyMemory(from: srcPtr.advanced(by: off), byteCount: copyBlocks * nib)
            }
            off += ((M + 3) / 4) * nib
            if copyBlocks > 0 && L.polarRmsByteOff + copyBlocks * 2 <= L.pooledBufferBytes {
                poolDst.advanced(by: L.polarRmsByteOff)
                    .copyMemory(from: srcPtr.advanced(by: off), byteCount: copyBlocks * 2)
            }
            off += ((M + 3) / 4) * 2
            if M == N {
                _ = a.restoreTrailingIndexKRows(arena: arena, from: srcPtr.advanced(by: off), tokenCount: N)
            }
            return
        }
        let idxBytes = L.idxRowStride * N
        if L.idxRowStride > 0 {
            arena.cpuPointer(of: a.indexK).copyMemory(from: srcPtr.advanced(by: off), byteCount: idxBytes); off += L.idxRowStride * M
        }
        let poolBlocks = includePartialPoolBlock ? ((N + 3) / 4) : (N / 4)
        let poolBytes = L.poolBlockStride > 0 ? min(L.pooledBufferBytes, L.poolBlockStride * poolBlocks) : 0
        if poolBytes > 0 {
            arena.cpuPointer(of: a.pooled).copyMemory(from: srcPtr.advanced(by: off), byteCount: poolBytes)
        }
    }

    private func restorePolarTailBlockAndRing(
        into a: FNGPUAttnDecodeState, layout L: FNAttnKVLayout,
        nibblesSrc: UnsafeRawPointer, rmsSrc: UnsafeRawPointer,
        trailingIdxSrc: UnsafeRawPointer, tokenCount N: Int, copyPoolBlock: Bool
    ) {
        guard N > 0 else { return }
        if copyPoolBlock {
            let nib = L.polarNibbleBytes
            let lastBlock = (N - 1) / 4
            let poolDst = arena.cpuPointer(of: a.pooled)
            if (lastBlock + 1) * nib <= L.polarRmsByteOff {
                poolDst.advanced(by: lastBlock * nib).copyMemory(from: nibblesSrc, byteCount: nib)
            }
            if L.polarRmsByteOff + (lastBlock + 1) * 2 <= L.pooledBufferBytes {
                poolDst.advanced(by: L.polarRmsByteOff + lastBlock * 2).copyMemory(from: rmsSrc, byteCount: 2)
            }
        }
        _ = a.restoreTrailingIndexKRows(arena: arena, from: trailingIdxSrc, tokenCount: N)
    }

    private func copyRestoredAttentionLayer(
        rec: LayerRecord, attn a: FNGPUAttnDecodeState, layerIdx idx: Int,
        basePtr: UnsafeRawPointer, srcOff: Int, tokenCount N: Int,
        isRecurrentOnly: Bool, isLegacyCompact: Bool, inPlaceKV: Bool,
        descendant: FNDescendantKVSource?, descAddr: Int
    ) {
        let L = FNAttnKVLayout(a)
        if isRecurrentOnly {
            if !inPlaceKV, let desc = descendant, descAddr != 0 {
                var dOff = desc.layerOffsets[idx]
                if let g = rec.gdn { dOff += g.states[0].bytes + g.convState[0].bytes }
                if let p = rec.weights.ple { dOff += p.history[0].bytes }
                copySlicedKVPrefix(
                    into: a, layout: L, from: UnsafeRawPointer(bitPattern: descAddr)!,
                    sourceStartOff: dOff, sourceTokens: desc.tokenCount, copyTokens: N,
                    includePartialPoolBlock: false
                )
            }
            if L.isMZFPolar {
                restorePolarTailBlockAndRing(
                    into: a, layout: L,
                    nibblesSrc: basePtr.advanced(by: srcOff),
                    rmsSrc: basePtr.advanced(by: srcOff + L.polarNibbleBytes),
                    trailingIdxSrc: basePtr.advanced(by: srcOff + L.poolBlockStride),
                    tokenCount: N, copyPoolBlock: N % 4 != 0
                )
            } else if L.poolBlockStride > 0 && N > 0 && N % 4 != 0 {
                let lastBlock = (N - 1) / 4
                if (lastBlock + 1) * L.poolBlockStride <= L.pooledBufferBytes {
                    arena.cpuPointer(of: a.pooled).advanced(by: lastBlock * L.poolBlockStride)
                        .copyMemory(from: basePtr.advanced(by: srcOff), byteCount: L.poolBlockStride)
                }
            }
            return
        }
        guard !isLegacyCompact else { return }
        if !inPlaceKV {
            copySlicedKVPrefix(
                into: a, layout: L, from: basePtr, sourceStartOff: srcOff,
                sourceTokens: N, copyTokens: N, includePartialPoolBlock: true
            )
        } else if L.isMZFPolar && N > 0 {
            let nib = L.polarNibbleBytes
            let maxBlocks = max(1, L.polarRmsByteOff / max(1, nib))
            let totalBlocks = min(maxBlocks, (N + 3) / 4)
            let lastBlock = (N - 1) / 4
            let pooledStartOff = srcOff + 2 * (L.kvRowStride * N) + 2 * (L.metaRowStride * N)
            restorePolarTailBlockAndRing(
                into: a, layout: L,
                nibblesSrc: basePtr.advanced(by: pooledStartOff + lastBlock * nib),
                rmsSrc: basePtr.advanced(by: pooledStartOff + totalBlocks * nib + lastBlock * 2),
                trailingIdxSrc: basePtr.advanced(by: pooledStartOff + totalBlocks * L.poolBlockStride),
                tokenCount: N, copyPoolBlock: N % 4 != 0
            )
        } else if L.poolBlockStride > 0 && N > 0 && N % 4 != 0 {
            let lastBlock = (N - 1) / 4
            let pooledStartOff = srcOff + 2 * (L.kvRowStride * N) + 2 * (L.metaRowStride * N) + (L.idxRowStride * N)
            let poolBytes = min(L.pooledBufferBytes, L.poolBlockStride * ((N + 3) / 4))
            if (lastBlock + 1) * L.poolBlockStride <= poolBytes {
                arena.cpuPointer(of: a.pooled).advanced(by: lastBlock * L.poolBlockStride)
                    .copyMemory(from: basePtr.advanced(by: pooledStartOff + lastBlock * L.poolBlockStride),
                                byteCount: L.poolBlockStride)
            }
        }
    }

    func copyRestoredMTPCache(
        mtp: FNGPUMTP, base: UnsafeRawPointer, mtpSrcOffset: Int, tokenCount N: Int,
        isCompactOrRecurrent: Bool, isRecurrentOnly: Bool, inPlaceKV: Bool,
        descendant: FNDescendantKVSource?
    ) {
        let a = mtp.attnState1
        let L = FNAttnKVLayout(a)
        var mOff = mtpSrcOffset
        if isCompactOrRecurrent {
            if isRecurrentOnly && !inPlaceKV, let desc = descendant {
                desc.data.withUnsafeBytes { (dRaw: UnsafeRawBufferPointer) in
                    guard let dBase = dRaw.baseAddress else { return }
                    copySlicedKVPrefix(
                        into: a, layout: L, from: dBase, sourceStartOff: desc.mtpOffset,
                        sourceTokens: desc.tokenCount, copyTokens: N, includePartialPoolBlock: false
                    )
                }
            }
            let lastRow = N - 1
            a.multipoleState?.clampRollback(pos0: lastRow)
            arena.cpuPointer(of: a.k).advanced(by: lastRow * L.kvRowStride).copyMemory(from: base.advanced(by: mOff), byteCount: L.kvRowStride); mOff += L.kvRowStride
            arena.cpuPointer(of: a.v).advanced(by: lastRow * L.kvRowStride).copyMemory(from: base.advanced(by: mOff), byteCount: L.kvRowStride); mOff += L.kvRowStride
            if L.metaRowStride > 0 {
                arena.cpuPointer(of: a.kMeta).advanced(by: lastRow * L.metaRowStride).copyMemory(from: base.advanced(by: mOff), byteCount: L.metaRowStride); mOff += L.metaRowStride
                arena.cpuPointer(of: a.vMeta).advanced(by: lastRow * L.metaRowStride).copyMemory(from: base.advanced(by: mOff), byteCount: L.metaRowStride); mOff += L.metaRowStride
            }
            if L.isMZFPolar {
                restorePolarTailBlockAndRing(
                    into: a, layout: L,
                    nibblesSrc: base.advanced(by: mOff),
                    rmsSrc: base.advanced(by: mOff + L.polarNibbleBytes),
                    trailingIdxSrc: base.advanced(by: mOff + L.poolBlockStride),
                    tokenCount: N, copyPoolBlock: true
                )
                return
            }
            if L.idxRowStride > 0 {
                arena.cpuPointer(of: a.indexK).advanced(by: lastRow * L.idxRowStride).copyMemory(from: base.advanced(by: mOff), byteCount: L.idxRowStride); mOff += L.idxRowStride
            }
            let lastBlock = lastRow / 4
            if L.poolBlockStride > 0 && (lastBlock + 1) * L.poolBlockStride <= L.pooledBufferBytes {
                arena.cpuPointer(of: a.pooled).advanced(by: lastBlock * L.poolBlockStride).copyMemory(from: base.advanced(by: mOff), byteCount: L.poolBlockStride)
            }
            return
        }
        if !inPlaceKV {
            copySlicedKVPrefix(
                into: a, layout: L, from: base, sourceStartOff: mOff,
                sourceTokens: N, copyTokens: N, includePartialPoolBlock: true
            )
            return
        }
        guard N > 0 else { return }
        let lastRow = N - 1
        a.multipoleState?.clampRollback(pos0: lastRow)
        let kvBytes = L.kvRowStride * N, metaBytes = L.metaRowStride * N, idxBytes = L.idxRowStride * N
        arena.cpuPointer(of: a.k).advanced(by: lastRow * L.kvRowStride).copyMemory(from: base.advanced(by: mOff + lastRow * L.kvRowStride), byteCount: L.kvRowStride); mOff += kvBytes
        arena.cpuPointer(of: a.v).advanced(by: lastRow * L.kvRowStride).copyMemory(from: base.advanced(by: mOff + lastRow * L.kvRowStride), byteCount: L.kvRowStride); mOff += kvBytes
        if metaBytes > 0 {
            arena.cpuPointer(of: a.kMeta).advanced(by: lastRow * L.metaRowStride).copyMemory(from: base.advanced(by: mOff + lastRow * L.metaRowStride), byteCount: L.metaRowStride); mOff += metaBytes
            arena.cpuPointer(of: a.vMeta).advanced(by: lastRow * L.metaRowStride).copyMemory(from: base.advanced(by: mOff + lastRow * L.metaRowStride), byteCount: L.metaRowStride); mOff += metaBytes
        }
        if L.isMZFPolar {
            let nib = L.polarNibbleBytes
            let maxBlocks = max(1, L.polarRmsByteOff / max(1, nib))
            let totalBlocks = min(maxBlocks, (N + 3) / 4)
            let lastBlock = lastRow / 4
            restorePolarTailBlockAndRing(
                into: a, layout: L,
                nibblesSrc: base.advanced(by: mOff + lastBlock * nib),
                rmsSrc: base.advanced(by: mOff + totalBlocks * nib + lastBlock * 2),
                trailingIdxSrc: base.advanced(by: mOff + totalBlocks * L.poolBlockStride),
                tokenCount: N, copyPoolBlock: true
            )
            return
        }
        if L.idxRowStride > 0 {
            arena.cpuPointer(of: a.indexK).advanced(by: lastRow * L.idxRowStride).copyMemory(from: base.advanced(by: mOff + lastRow * L.idxRowStride), byteCount: L.idxRowStride); mOff += idxBytes
        }
        let lastBlock = lastRow / 4
        let poolBytes = L.poolBlockStride > 0 ? min(L.pooledBufferBytes, L.poolBlockStride * ((N + 3) / 4)) : 0
        if L.poolBlockStride > 0 && (lastBlock + 1) * L.poolBlockStride <= poolBytes {
            arena.cpuPointer(of: a.pooled).advanced(by: lastBlock * L.poolBlockStride)
                .copyMemory(from: base.advanced(by: mOff + lastBlock * L.poolBlockStride), byteCount: L.poolBlockStride)
        }
    }
}
