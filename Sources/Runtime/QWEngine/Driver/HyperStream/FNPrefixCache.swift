// FNPrefixCache.swift — The two-tier prefix cache for QWHyperStreamRuntime (Qwen3.8-Flash-Next).
// Saves and restores GDN recurrent/conv state, PLE n-gram history, QSA KV/indexK/pooled state,
// MTP KV/indexK/pooled state, and head logits across CLI runs and server restarts.
// The RAM holds the hot prefixes; the disk holds the persistent copy.

import Foundation
import QWAlloc
import QWCore
import QWGEMM
import QWHead
import QWAttn
import QWHyperPLE

extension QWHyperStreamRuntime {
    static let ssdWriteQueue = DispatchQueue(label: "qwg.fn.prefix-cache.ssd", qos: .utility)

    /// The cache's own size on disk: how many saved prefixes the directory holds and how many bytes they take.
    static func diskState(in dir: URL) -> (entries: Int, bytes: Int)? {
        QWPrefixColdStore.diskState(in: dir, filePrefix: "fn_entry_", pathExtension: "qwcache", syncQueue: ssdWriteQueue)
    }

    struct FNPrefixHeader {
        static let magic: UInt64 = 0x5157464E_43414348 // "QWFNCACH"
        static let version: UInt32 = 2
        static let compactInPlaceBit: UInt32 = 2
        static let dflashBit: UInt32 = 4
        static let recurrentOnlyBit: UInt32 = 8
        static let intermediateBit: UInt32 = 16
        static let noLogitsBit: UInt32 = 32
        var magic: UInt64
        var version: UInt32
        var tokenCount: UInt32
        var kvModeCode: UInt32
        var hasMTP: UInt32
        var lastArgmax: Int32
        var mtpDraft: Int32
        var vocabCount: UInt32
        var hiddenSize: UInt32
        var widthSize: UInt32
        var hcSize: UInt32

        static func read(from base: UnsafeRawPointer, count: Int) -> FNPrefixHeader? {
            let hdrSize = MemoryLayout<FNPrefixHeader>.size
            guard count >= hdrSize else { return nil }
            var hdr = FNPrefixHeader(magic: 0, version: 0, tokenCount: 0, kvModeCode: 0,
                                     hasMTP: 0, lastArgmax: 0, mtpDraft: 0,
                                     vocabCount: 0, hiddenSize: 0, widthSize: 0, hcSize: 0)
            withUnsafeMutableBytes(of: &hdr) { (dst: UnsafeMutableRawBufferPointer) in
                dst.copyMemory(from: UnsafeRawBufferPointer(start: base, count: hdrSize))
            }
            return hdr
        }

        static func readFromFile(at url: URL) -> FNPrefixHeader? {
            let fd = Darwin.open(url.path, O_RDONLY)
            guard fd >= 0 else { return nil }
            defer { _ = Darwin.close(fd) }
            let hdrSize = MemoryLayout<FNPrefixHeader>.size
            var buf = [UInt8](repeating: 0, count: hdrSize)
            let got = buf.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) -> Int in
                guard let dst = raw.baseAddress else { return -1 }
                return Darwin.pread(fd, dst, hdrSize, 0)
            }
            guard got == hdrSize else { return nil }
            return buf.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> FNPrefixHeader? in
                guard let base = raw.baseAddress else { return nil }
                return read(from: base, count: raw.count)
            }
        }
    }

    struct FNRestoredPrefix {
        let matched: Int
        let lastArgmax: Int
        let mtpDraft: Int
        let dflashCacheOffset: Int
        var tier: FNPrefixCacheTier = .coldSSD
    }

    private struct FNValidatedRestorePlan {
        let hdr: FNPrefixHeader
        let tokenCount: Int
        let isLegacyCompact: Bool
        let isRecurrentOnly: Bool
        let isIntermediate: Bool
        let wantDFlash: Bool
        let logitsSrcOff: Int
        let h2Src: UnsafeRawPointer
        let moeSrc: UnsafeRawPointer
        let injSrc: UnsafeRawPointer
        let layerOffsets: [Int]
        let mtpSrcOffset: Int
        let dflashOffset: Int
        let inPlaceKV: Bool
        let descendant: FNDescendantKVSource?
    }

    static func fnPrefixHash(
        tokens: ArraySlice<Int64>, kvMode: FNKVStorageMode, hasMTP: Bool, dflashMarker: String? = nil
    ) -> UInt64 {
        let modeTag = dflashMarker.map { "\(kvMode.rawValue)|\($0)" } ?? kvMode.rawValue
        return QWPrefixHash.fnv1a64(tokens: tokens, modeTag: modeTag, hasMTP: hasMTP)
    }

    func kvModeCode(_ mode: FNKVStorageMode) -> UInt32 {
        switch mode {
        case .f32: return 0
        case .f16: return 1
        case .q8:  return 2
        case .q4:  return 3
        }
    }

    func lookupAndRestorePrefixCache(
        history: [Int64],
        rawHistory: [Int64]? = nil,
        useSpec: Bool,
        cacheDir: URL?,
        gpuSec: inout Double,
        allowExact: Bool = true
    ) throws -> FNRestoredPrefix? {
        guard !history.isEmpty else { return nil }
        let rawHist = rawHistory ?? history
        let primaryHasMTP = (useSpec || hasPrefixCacheTier) && mtp != nil
        let candidateMTPFlags: [Bool] = (useSpec && mtp != nil)
            ? [true]
            : (mtp != nil ? (primaryHasMTP ? [true, false] : [false, true]) : [false])
        let candidateMarkers: [String?] = {
            if isSingleStreamDFlashSlot { return [dflashPrefixMarker] }
            if let marker = dflashPrefixMarker { return [nil, marker] }
            return [nil]
        }()
        var diskSnapshot: [FNPrefixDiskEntry]? = nil
        if let warmHit = try lookupWarmPrefixTier(
            history: history, rawHist: rawHist, candidateMarkers: candidateMarkers,
            candidateMTPFlags: candidateMTPFlags, allowExact: allowExact,
            cacheDir: cacheDir, diskSnapshot: &diskSnapshot, gpuSec: &gpuSec
        ) {
            return warmHit
        }
        guard prefixCacheSSDByteLimit > 0, let cacheDir else { return nil }
        return try lookupColdPrefixTier(
            history: history, rawHist: rawHist, candidateMarkers: candidateMarkers,
            candidateMTPFlags: candidateMTPFlags, allowExact: allowExact,
            cacheDir: cacheDir, diskSnapshot: &diskSnapshot, gpuSec: &gpuSec
        )
    }

    private func lookupWarmPrefixTier(
        history: [Int64], rawHist: [Int64],
        candidateMarkers: [String?], candidateMTPFlags: [Bool], allowExact: Bool,
        cacheDir: URL?, diskSnapshot: inout [FNPrefixDiskEntry]?, gpuSec: inout Double
    ) throws -> FNRestoredPrefix? {
        guard let warm = prefixCacheWarmStore else { return nil }
        if allowExact {
            for marker in candidateMarkers {
                for hasMTP in candidateMTPFlags {
                    let h = Self.fnPrefixHash(tokens: history[...], kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker)
                    let name = String(format: "fn_entry_%016llx_%d.qwcache", h, history.count)
                    let rHash = FNPrefixWarmStore.rootHash(history: history, kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker)
                    if let blob = warm.blob(name: name),
                       var restored = try? restorePrefix(data: blob, expectedTokens: history[...], hasMTP: hasMTP,
                                                         isExact: true, nextTokenAfterPrefix: nil, rootHash: rHash,
                                                         cacheDir: cacheDir, diskSnapshot: &diskSnapshot, gpuSec: &gpuSec) {
                        restored.tier = .warmRAM
                        return restored
                    }
                }
            }
        }
        var warmCandidates: [(name: String, hit: QWTwoTierPrefixCache.WarmLookupHit<Data>, hasMTP: Bool, marker: String?)] = []
        for marker in candidateMarkers {
            for hasMTP in candidateMTPFlags {
                for item in warm.orderedPrefixCandidates(history: history, rawHistory: rawHist,
                                                         kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker) {
                    warmCandidates.append((item.name, item.hit, hasMTP, marker))
                }
            }
        }
        warmCandidates.sort { $0.hit.matchedTokens > $1.hit.matchedTokens }
        for cand in warmCandidates {
            let expectedToks = cand.hit.isUnsaltedSharedBase
                ? rawHist.prefix(cand.hit.matchedTokens)
                : history.prefix(cand.hit.matchedTokens)
            let rHash = FNPrefixWarmStore.rootHash(history: Array(expectedToks), kvMode: kvMode,
                                                   hasMTP: cand.hasMTP, dflashMarker: cand.marker)
            if var restored = try? restorePrefix(data: cand.hit.value, expectedTokens: expectedToks,
                                                 hasMTP: cand.hasMTP, isExact: false,
                                                 nextTokenAfterPrefix: Int32(rawHist[cand.hit.matchedTokens]),
                                                 rootHash: rHash, cacheDir: cacheDir,
                                                 diskSnapshot: &diskSnapshot, gpuSec: &gpuSec) {
                warm.touch(name: cand.name)
                restored.tier = .warmRAM
                return restored
            }
        }
        return nil
    }

    private func lookupColdPrefixTier(
        history: [Int64], rawHist: [Int64],
        candidateMarkers: [String?], candidateMTPFlags: [Bool], allowExact: Bool,
        cacheDir: URL, diskSnapshot: inout [FNPrefixDiskEntry]?, gpuSec: inout Double
    ) throws -> FNRestoredPrefix? {
        if diskSnapshot == nil { diskSnapshot = snapshotColdPrefixEntries(in: cacheDir) }
        guard let entries = diskSnapshot, !entries.isEmpty else { return nil }
        if allowExact {
            let exactEntries = entries.filter { $0.len == history.count }
            for marker in candidateMarkers {
                for hasMTP in candidateMTPFlags {
                    let expectedHex = String(format: "%016llx", Self.fnPrefixHash(
                        tokens: history[...], kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker))
                    if let match = exactEntries.first(where: { $0.hex == expectedHex }),
                       let restored = try? readPrefixFile(url: match.url, expectedTokens: history[...],
                                                            hasMTP: hasMTP, matchedMarker: marker, isExact: true,
                                                            nextTokenAfterPrefix: nil, cacheDir: cacheDir,
                                                            diskSnapshot: &diskSnapshot, gpuSec: &gpuSec) {
                        return restored
                    }
                }
            }
        }
        let prefixCandidates = entries.filter { $0.len > 0 && $0.len < history.count }.sorted { $0.len > $1.len }
        for cand in prefixCandidates {
            let prefixSlice = history.prefix(cand.len)
            for marker in candidateMarkers {
                for hasMTP in candidateMTPFlags {
                    let expectedHex = String(format: "%016llx", Self.fnPrefixHash(
                        tokens: prefixSlice, kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker))
                    if cand.hex == expectedHex,
                       let restored = try? readPrefixFile(url: cand.url, expectedTokens: prefixSlice,
                                                            hasMTP: hasMTP, matchedMarker: marker, isExact: false,
                                                            nextTokenAfterPrefix: Int32(rawHist[cand.len]),
                                                            cacheDir: cacheDir, diskSnapshot: &diskSnapshot,
                                                            gpuSec: &gpuSec) {
                        return restored
                    }
                }
            }
        }
        return nil
    }

    private func readPrefixFile(
        url: URL, expectedTokens: ArraySlice<Int64>, hasMTP: Bool, matchedMarker: String?,
        isExact: Bool, nextTokenAfterPrefix: Int32?, cacheDir: URL?,
        diskSnapshot: inout [FNPrefixDiskEntry]?, gpuSec: inout Double
    ) throws -> FNRestoredPrefix? {
        let data: Data
        if let warm = prefixCacheWarmStore, warm.canHold(bytes: Self.fileSize(at: url)) {
            data = try Data(contentsOf: url)
        } else {
            data = try Data(contentsOf: url, options: .mappedIfSafe)
        }
        let tokArray = Array(expectedTokens)
        let rHash = FNPrefixWarmStore.rootHash(history: tokArray, kvMode: kvMode, hasMTP: hasMTP, dflashMarker: matchedMarker)
        guard let restored = try restorePrefix(data: data, expectedTokens: expectedTokens,
                                               hasMTP: hasMTP, isExact: isExact,
                                               nextTokenAfterPrefix: nextTokenAfterPrefix,
                                               rootHash: rHash, cacheDir: cacheDir,
                                               diskSnapshot: &diskSnapshot, gpuSec: &gpuSec) else { return nil }
        if let warm = prefixCacheWarmStore, warm.canHold(bytes: data.count) {
            let isShared = warm.isSharedBaseEntry(url.lastPathComponent)
            let flags = Self.readHeaderFlags(from: data)
            let isCheckpoint = (flags & (FNPrefixHeader.recurrentOnlyBit | FNPrefixHeader.intermediateBit)) != 0
            if isShared {
                warm.store(name: url.lastPathComponent, blob: data, slot: nil, rootHash: nil, history: tokArray, isSharedBase: true)
            } else if isCheckpoint {
                warm.store(name: url.lastPathComponent, blob: data, slot: nil, rootHash: rHash,
                           history: tokArray, isSharedBase: false, isBranchCheckpoint: true)
            } else {
                _ = warm.storeWithSlotPinning(
                    name: url.lastPathComponent, blob: data, history: tokArray,
                    kvMode: kvMode, hasMTP: hasMTP, dflashMarker: matchedMarker, isSharedBase: false
                )
            }
        }
        return restored
    }

    private static func readHeaderFlags(from data: Data) -> UInt32 {
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> UInt32 in
            guard let base = raw.baseAddress, let hdr = FNPrefixHeader.read(from: base, count: raw.count) else { return 0 }
            return hdr.hasMTP
        }
    }

    /// The size of a file on disk, or zero when it cannot be read.
    static func fileSize(at url: URL) -> Int {
        (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
    }

    /// Validates header, token table, payload bounds, DFlash metadata, and KV source before mutating GPU arenas.
    private func validateAndPlanRestore(
        base: UnsafeRawPointer, dataCount: Int, expectedTokens: ArraySlice<Int64>,
        hasMTP: Bool, isExact: Bool, rootHash: UInt64?, cacheDir: URL?,
        diskSnapshot: inout [FNPrefixDiskEntry]?
    ) -> FNValidatedRestorePlan? {
        let hdrSize = MemoryLayout<FNPrefixHeader>.size
        guard let hdr = FNPrefixHeader.read(from: base, count: dataCount) else { return nil }
        let N = Int(hdr.tokenCount)
        let isLegacyCompact = (hdr.hasMTP & FNPrefixHeader.compactInPlaceBit) != 0
        let isRecurrentOnly = (hdr.hasMTP & FNPrefixHeader.recurrentOnlyBit) != 0
        let isIntermediate = (hdr.hasMTP & FNPrefixHeader.intermediateBit) != 0
        let isNoLogits = (hdr.hasMTP & FNPrefixHeader.noLogitsBit) != 0
        let wantDFlash = (isSingleStreamDFlashSlot && dflash != nil && dflashPrefixMarker != nil)
        let fileHasDFlash = (hdr.hasMTP & FNPrefixHeader.dflashBit) != 0
        guard !(isExact && isNoLogits),
              hdr.magic == FNPrefixHeader.magic, hdr.version == FNPrefixHeader.version,
              N == expectedTokens.count, N <= activeCapacity,
              hdr.kvModeCode == kvModeCode(kvMode),
              (hdr.hasMTP & 1) == (hasMTP ? 1 : 0),
              (!wantDFlash || fileHasDFlash),
              Int(hdr.vocabCount) == vocab, Int(hdr.hiddenSize) == hidden,
              Int(hdr.widthSize) == width, Int(hdr.hcSize) == hc else { return nil }
        var offset = hdrSize
        let tokBytes = N * MemoryLayout<Int64>.size
        guard offset + tokBytes <= dataCount else { return nil }
        let storedToks = UnsafeBufferPointer(start: base.advanced(by: offset).assumingMemoryBound(to: Int64.self), count: N)
        for (i, t) in expectedTokens.enumerated() where storedToks[i] != t { return nil }
        offset += tokBytes
        let logitBytes = vocab * MemoryLayout<Float>.size
        let logitsSrcOff = offset
        offset += logitBytes
        let h2Bytes = width * MemoryLayout<Float>.size, moeBytes = hidden * MemoryLayout<Float>.size, injBytes = hc * MemoryLayout<Float>.size
        guard offset + h2Bytes + moeBytes + injBytes <= dataCount else { return nil }
        let h2Src = base.advanced(by: offset); offset += h2Bytes
        let moeSrc = base.advanced(by: offset); offset += moeBytes
        let injSrc = base.advanced(by: offset); offset += injBytes
        var layerOffsets = [Int](repeating: 0, count: layerRecords.count)
        for (i, rec) in layerRecords.enumerated() {
            layerOffsets[i] = offset
            if let g = rec.gdn { offset += g.states[0].bytes + g.convState[0].bytes }
            if let p = rec.weights.ple { offset += p.history[0].bytes }
            if let a = rec.attnState {
                let L = FNAttnKVLayout(a)
                if isRecurrentOnly { offset += L.recurrentBytes(isMTP: false) }
                else if !isLegacyCompact { offset += L.fullBytes(tokens: N) }
            }
        }
        let mtpSrcOffset = offset
        if hasMTP, let mtp = self.mtp {
            let L = FNAttnKVLayout(mtp.attnState1)
            if isLegacyCompact || isRecurrentOnly {
                guard N > 0 else { return nil }
                offset += L.recurrentBytes(isMTP: true)
            } else {
                offset += L.fullBytes(tokens: N)
            }
        }
        let dflashOffset = offset
        if wantDFlash {
            guard let dflash = self.dflash, let marker = dflashPrefixMarker,
                  FNGPUDFlash.validatePrefixPayload(
                      from: base, dataCount: dataCount, offset: dflashOffset,
                      dflash: dflash, expectedMarker: marker, expectedTokens: N
                  ) else { return nil }
        }
        guard offset <= dataCount else { return nil }
        let inPlaceKV = residentKVWatermark.canReuseInPlace(expectedTokens: expectedTokens, hasMTP: hasMTP || wantDFlash)
        if isLegacyCompact && !inPlaceKV { return nil }
        let descendant: FNDescendantKVSource?
        if isRecurrentOnly && !inPlaceKV {
            guard let found = findFullDescendantKVSource(
                expectedTokens: expectedTokens, requireMTP: hasMTP, rootHash: rootHash,
                cacheDir: cacheDir, diskSnapshot: &diskSnapshot
            ) else { return nil }
            descendant = found
        } else {
            descendant = nil
        }
        return FNValidatedRestorePlan(
            hdr: hdr, tokenCount: N, isLegacyCompact: isLegacyCompact, isRecurrentOnly: isRecurrentOnly,
            isIntermediate: isIntermediate, wantDFlash: wantDFlash, logitsSrcOff: logitsSrcOff,
            h2Src: h2Src, moeSrc: moeSrc, injSrc: injSrc, layerOffsets: layerOffsets,
            mtpSrcOffset: mtpSrcOffset, dflashOffset: dflashOffset, inPlaceKV: inPlaceKV, descendant: descendant
        )
    }

    /// Puts a saved prefix back into the engine's state; validates all bounds and KV sources before mutating GPU arenas.
    private func restorePrefix(
        data: Data, expectedTokens: ArraySlice<Int64>, hasMTP: Bool, isExact: Bool,
        nextTokenAfterPrefix: Int32?, rootHash: UInt64?, cacheDir: URL?,
        diskSnapshot: inout [FNPrefixDiskEntry]?, gpuSec: inout Double
    ) throws -> FNRestoredPrefix? {
        var pendingInPlaceKV = false
        var pendingPrevHighWater = 0
        var pendingN = 0
        var pendingMTPSeedToken: Int32? = nil
        var pendingMTPProjectLast = false
        let restored: FNRestoredPrefix? = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> FNRestoredPrefix? in
            guard let base = raw.baseAddress,
                  let plan = validateAndPlanRestore(
                      base: base, dataCount: data.count, expectedTokens: expectedTokens,
                      hasMTP: hasMTP, isExact: isExact, rootHash: rootHash,
                      cacheDir: cacheDir, diskSnapshot: &diskSnapshot
                  ) else { return nil }
            let N = plan.tokenCount
            if isExact {
                let logitsPtr = arena.cpuPointer(of: head.logits)
                withExtendedLifetime(head.logits.region.buffer) {
                    logitsPtr.copyMemory(from: base.advanced(by: plan.logitsSrcOff), byteCount: vocab * MemoryLayout<Float>.size)
                }
                arena.write(head.token, from: [plan.hdr.lastArgmax])
            }
            let prevWater = highWaterPos
            wipeSessionTail(from: N)
            highWaterPos = N
            copyRestoredLayers(
                srcAddr: Int(bitPattern: base), offsets: plan.layerOffsets, tokenCount: N,
                isRecurrentOnly: plan.isRecurrentOnly, isLegacyCompact: plan.isLegacyCompact,
                inPlaceKV: plan.inPlaceKV, descendant: plan.descendant
            )
            if hasMTP, let mtp = self.mtp {
                copyRestoredMTPCache(
                    mtp: mtp, base: base, mtpSrcOffset: plan.mtpSrcOffset, tokenCount: N,
                    isCompactOrRecurrent: plan.isLegacyCompact || plan.isRecurrentOnly,
                    isRecurrentOnly: plan.isRecurrentOnly, inPlaceKV: plan.inPlaceKV, descendant: plan.descendant
                )
                let seedTok: Int32? = !isExact ? nextTokenAfterPrefix : (plan.isIntermediate ? plan.hdr.lastArgmax : nil)
                if let seedTok, let lastDecodeSlot = decodeStack.slots.last {
                    let s = lastDecodeSlot.scratch
                    arena.cpuPointer(of: s.h2).copyMemory(from: plan.h2Src, byteCount: width * MemoryLayout<Float>.size)
                    arena.cpuPointer(of: s.moeOut).copyMemory(from: plan.moeSrc, byteCount: hidden * MemoryLayout<Float>.size)
                    arena.cpuPointer(of: s.injB).copyMemory(from: plan.injSrc, byteCount: hc * MemoryLayout<Float>.size)
                    pendingMTPSeedToken = seedTok
                    pendingMTPProjectLast = isExact && plan.isIntermediate
                }
            }
            var restoredDFlashOffset = 0
            if plan.wantDFlash, let dflash = self.dflash, let marker = dflashPrefixMarker {
                var dfOff = plan.dflashOffset
                guard let off = FNGPUDFlash.restorePrefixPayload(
                    from: base, dataCount: data.count, offset: &dfOff,
                    dflash: dflash, expectedMarker: marker, expectedTokens: N
                ) else {
                    residentKVHistory.removeAll(keepingCapacity: true)
                    residentKVHasMTP = false
                    return nil
                }
                restoredDFlashOffset = off
            }
            residentKVWatermark.recordRestored(expectedTokens: expectedTokens,
                                               hasMTP: hasMTP || plan.wantDFlash, inPlace: plan.inPlaceKV)
            pendingInPlaceKV = plan.inPlaceKV
            pendingPrevHighWater = prevWater
            pendingN = N
            return FNRestoredPrefix(matched: N, lastArgmax: Int(plan.hdr.lastArgmax),
                                    mtpDraft: Int(plan.hdr.mtpDraft), dflashCacheOffset: restoredDFlashOffset)
        }
        guard var hit = restored else { return nil }
        // Rebuild LSA clusters BEFORE MTP re-seeding so MTP row (N - 1) selects over fresh clusters.
        if !pendingInPlaceKV || pendingN < pendingPrevHighWater {
            try rebuildLSAClustersIfNeeded(count: pendingN, includeMTP: hasMTP)
        }
        if let nextTok = pendingMTPSeedToken, let mtp = self.mtp, let lastDecodeSlot = decodeStack.slots.last {
            let s = lastDecodeSlot.scratch
            let preInj = (base: s.h2, src: s.moeOut, scale: s.injB)
            let updatedDraft = try mtp.forwardPrefill(streamBuf: decodeStack.lastStreamTensor, preInject: preInj,
                                                      nextTokens: [nextTok], startPos: pendingN - 1,
                                                      prefillScratch: mtp.scratch1, projectLastRow: pendingMTPProjectLast)
            gpuSec += mtp.lastGPUMillis / 1000.0
            if pendingMTPProjectLast {
                hit = FNRestoredPrefix(matched: hit.matched, lastArgmax: hit.lastArgmax,
                                       mtpDraft: updatedDraft, dflashCacheOffset: hit.dflashCacheOffset, tier: hit.tier)
            }
        }
        return hit
    }
}
