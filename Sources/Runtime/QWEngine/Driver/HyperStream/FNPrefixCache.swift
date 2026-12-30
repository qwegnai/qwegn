// FNPrefixCache.swift — The two-tier prefix cache for QWHyperStreamRuntime (Qwen3.8-Flash-Next).
// Saves and restores GDN recurrent/conv state, PLE n-gram history, QSA KV/indexK/pooled state,
// MTP KV/indexK/pooled state, and head logits across CLI runs and server restarts.
// The RAM holds the hot prefixes; the disk holds the persistent copy.

import Foundation
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWAttn
import QWHyperPLE

extension QWHyperStreamRuntime {
    private static let ssdQueueKey = DispatchSpecificKey<UInt8>()
    static let ssdWriteQueue: DispatchQueue = {
        let q = DispatchQueue(label: "qwg.fn.prefix-cache.ssd", qos: .utility)
        q.setSpecific(key: ssdQueueKey, value: 1)
        return q
    }()
    private static let ssdInFlightLock = NSLock()
    nonisolated(unsafe) private static var ssdInFlightCounts: [String: Int] = [:]

    static func drainSSDWriteQueue() {
        guard DispatchQueue.getSpecific(key: ssdQueueKey) == nil else { return }
        ssdWriteQueue.sync {}
    }

    static func beginInFlightColdWrite(_ filename: String) {
        ssdInFlightLock.withLock { ssdInFlightCounts[filename, default: 0] += 1 }
    }

    static func endInFlightColdWrite(_ filename: String) {
        ssdInFlightLock.withLock {
            guard let cur = ssdInFlightCounts[filename] else { return }
            if cur <= 1 { ssdInFlightCounts.removeValue(forKey: filename) }
            else { ssdInFlightCounts[filename] = cur - 1 }
        }
    }

    static func syncColdWriteIfInFlight(_ filename: String) {
        let inFlight = ssdInFlightLock.withLock { (ssdInFlightCounts[filename] ?? 0) > 0 }
        if inFlight { drainSSDWriteQueue() }
    }

    static func hasAnyInFlightColdWrite() -> Bool {
        ssdInFlightLock.withLock { !ssdInFlightCounts.isEmpty }
    }

    static func hasInFlightColdWriteLongerThan(_ minExclusive: Int, maxTokens: Int) -> Bool {
        ssdInFlightLock.withLock {
            for (name, count) in ssdInFlightCounts where count > 0 {
                if let len = FNPrefixWarmStore.tokenCount(in: name),
                   len > minExclusive && len <= maxTokens {
                    return true
                }
            }
            return false
        }
    }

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
        let fileHasDFlash: Bool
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

    var usesMZFPolarSidecars: Bool { mzfMode.usesPolarSidecars }

    func composePrefixMarker(dflashMarker: String?) -> String? {
        switch (dflashMarker, usesMZFPolarSidecars) {
        case (let df?, true):  return "\(df)+mzf_polar"
        case (let df?, false): return df
        case (nil, true):      return "mzf_polar"
        case (nil, false):     return nil
        }
    }

    var activeEffectivePrefixMarker: String? {
        composePrefixMarker(dflashMarker: activeDFlashPrefixMarker)
    }

    func allEffectivePrefixMarkers() -> [String?] {
        let base = composePrefixMarker(dflashMarker: nil)
        if let df = dflashPrefixMarker { return [composePrefixMarker(dflashMarker: df), base] }
        return [base]
    }

    func candidatePrefixMarkers() -> [String?] {
        let raw: [String?] = {
            if isSingleStreamDFlashSlot {
                return dflashPrefixMarker.map { [$0, nil] } ?? [nil]
            }
            if let marker = dflashPrefixMarker { return [nil, marker] }
            return [nil]
        }()
        return raw.map { composePrefixMarker(dflashMarker: $0) }
    }

    func kvModeCode(_ mode: FNKVStorageMode) -> UInt32 {
        let code: UInt32 = switch mode {
        case .f32: 0
        case .f16: 1
        case .q8:  2
        case .q4:  3
        }
        return usesMZFPolarSidecars ? (code | 0x100) : code
    }

    struct FNRestoreRejection {
        let reason: String
        let isBenign: Bool

        init(_ reason: String, isBenign: Bool = false) {
            self.reason = reason
            self.isBenign = isBenign
        }
    }

    struct FNRestoreDiagnostics {
        var firstRejectReason: String?
        var firstRejectIsBenign = false
        var emittedIOFailure = false

        mutating func recordReject(tier: String, tokenCount: Int, rejection: FNRestoreRejection?) {
            guard let rejection else { return }
            if firstRejectReason == nil || (firstRejectIsBenign && !rejection.isBenign) {
                firstRejectReason = "\(tier) (\(tokenCount) tok): \(rejection.reason)"
                firstRejectIsBenign = rejection.isBenign
            }
        }

        var unrecoveredFailureMessage: String? {
            guard !emittedIOFailure, !firstRejectIsBenign else { return nil }
            return firstRejectReason
        }
    }

    private func emitRestoreFailure(_ message: String) {
        if let sink = onCacheEvent {
            sink(.ioFailure(operation: .restore, message: message))
        } else {
            NSLog("Prefix cache restore failed: %@", message)
        }
    }

    static let orphanedRecurrentDonorReason = "recurrent checkpoint has no surviving full KV donor"

    private func attemptCandidateRestore(
        tier: String,
        tokenCount: Int,
        diagnostics: inout FNRestoreDiagnostics,
        _ body: (inout FNRestoreRejection?) throws -> FNRestoredPrefix?
    ) throws -> FNRestoredPrefix? {
        var rejection: FNRestoreRejection?
        do {
            if let restored = try body(&rejection) { return restored }
            diagnostics.recordReject(tier: tier, tokenCount: tokenCount, rejection: rejection)
            return nil
        } catch {
            let message = "\(tier) (\(tokenCount) tok): \(error)"
            diagnostics.emittedIOFailure = true
            emitRestoreFailure(message)
            if QWHal.isCommandQueuePoisonError(error) { throw error }
            return nil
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
            : (mtp != nil ? (primaryHasMTP ? [true, false] : [false, true]) : [false, true])
        let candidateMarkers: [String?] = candidatePrefixMarkers()
        var diskSnapshot = FNColdDiskSnapshot()
        var diagnostics = FNRestoreDiagnostics()
        var hit: FNRestoredPrefix? = nil
        defer {
            if hit == nil, let reason = diagnostics.unrecoveredFailureMessage {
                emitRestoreFailure(reason)
            }
        }
        if let warmHit = try lookupWarmPrefixTier(
            history: history, rawHist: rawHist, candidateMarkers: candidateMarkers,
            candidateMTPFlags: candidateMTPFlags, allowExact: allowExact,
            cacheDir: cacheDir, diskSnapshot: &diskSnapshot, gpuSec: &gpuSec,
            diagnostics: &diagnostics
        ) {
            hit = warmHit
            return warmHit
        }
        guard prefixCacheSSDByteLimit > 0, let cacheDir else { return nil }
        hit = try lookupColdPrefixTier(
            history: history, rawHist: rawHist, candidateMarkers: candidateMarkers,
            candidateMTPFlags: candidateMTPFlags, allowExact: allowExact,
            cacheDir: cacheDir, diskSnapshot: &diskSnapshot, gpuSec: &gpuSec,
            diagnostics: &diagnostics
        )
        return hit
    }

    private func lookupWarmPrefixTier(
        history: [Int64], rawHist: [Int64],
        candidateMarkers: [String?], candidateMTPFlags: [Bool], allowExact: Bool,
        cacheDir: URL?, diskSnapshot: inout FNColdDiskSnapshot, gpuSec: inout Double,
        diagnostics: inout FNRestoreDiagnostics
    ) throws -> FNRestoredPrefix? {
        guard let warm = prefixCacheWarmStore else { return nil }
        if allowExact {
            for marker in candidateMarkers {
                for hasMTP in candidateMTPFlags {
                    let h = Self.fnPrefixHash(tokens: history[...], kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker)
                    let name = String(format: "fn_entry_%016llx_%d.qwcache", h, history.count)
                    let rHash = FNPrefixWarmStore.rootHash(history: history, kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker)
                    if let blob = warm.blob(name: name, touchOnHit: false) {
                        var localRej: FNRestoreRejection?
                        if var restored = try attemptCandidateRestore(tier: "warm RAM", tokenCount: history.count, diagnostics: &diagnostics, { rej in
                            let out = try restorePrefix(data: blob, expectedTokens: history[...], hasMTP: hasMTP,
                                                        isExact: true, nextTokenAfterPrefix: nil, rootHash: rHash,
                                                        cacheDir: cacheDir, diskSnapshot: &diskSnapshot, gpuSec: &gpuSec,
                                                        rejection: &rej)
                            localRej = rej
                            return out
                        }) {
                            warm.touch(name: name)
                            restored.tier = .warmRAM
                            return restored
                        }
                        if localRej?.reason == Self.orphanedRecurrentDonorReason {
                            warm.forget(name: name)
                        }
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
        var probedColdCeiling = allowExact ? (history.count + 1) : history.count
        for cand in warmCandidates {
            let candLen = cand.hit.matchedTokens
            if prefixCacheSSDByteLimit > 0, let cacheDir, candLen < probedColdCeiling - 1 {
                let probeExact = allowExact && probedColdCeiling > history.count
                if let coldBetter = try lookupColdPrefixTier(
                    history: history, rawHist: rawHist, candidateMarkers: candidateMarkers,
                    candidateMTPFlags: candidateMTPFlags, allowExact: probeExact,
                    cacheDir: cacheDir, diskSnapshot: &diskSnapshot, gpuSec: &gpuSec,
                    diagnostics: &diagnostics,
                    minTokensExclusive: candLen, maxTokensInclusive: probedColdCeiling - 1,
                    syncOnlyAbove: candLen
                ) {
                    return coldBetter
                }
                probedColdCeiling = candLen + 1
            }
            let expectedToks = cand.hit.isUnsaltedSharedBase
                ? rawHist.prefix(candLen)
                : history.prefix(candLen)
            let rHash = FNPrefixWarmStore.rootHash(history: Array(expectedToks), kvMode: kvMode,
                                                   hasMTP: cand.hasMTP, dflashMarker: cand.marker)
            var localRej: FNRestoreRejection?
            if var restored = try attemptCandidateRestore(tier: "warm RAM", tokenCount: candLen, diagnostics: &diagnostics, { rej in
                let out = try restorePrefix(data: cand.hit.value, expectedTokens: expectedToks,
                                            hasMTP: cand.hasMTP, isExact: false,
                                            nextTokenAfterPrefix: Int32(rawHist[candLen]),
                                            rootHash: rHash, cacheDir: cacheDir,
                                            diskSnapshot: &diskSnapshot, gpuSec: &gpuSec,
                                            rejection: &rej)
                localRej = rej
                return out
            }) {
                warm.touch(name: cand.name)
                restored.tier = .warmRAM
                return restored
            }
            if localRej?.reason == Self.orphanedRecurrentDonorReason {
                warm.forget(name: cand.name)
            }
        }
        return nil
    }

    private func lookupColdPrefixTier(
        history: [Int64], rawHist: [Int64],
        candidateMarkers: [String?], candidateMTPFlags: [Bool], allowExact: Bool,
        cacheDir: URL, diskSnapshot: inout FNColdDiskSnapshot, gpuSec: inout Double,
        diagnostics: inout FNRestoreDiagnostics,
        minTokensExclusive: Int = 0, maxTokensInclusive: Int = Int.max,
        syncOnlyAbove: Int? = nil
    ) throws -> FNRestoredPrefix? {
        let maxBound = min(history.count, maxTokensInclusive)
        let shouldSync = syncOnlyAbove.map {
            Self.hasInFlightColdWriteLongerThan($0, maxTokens: maxBound)
        } ?? true
        let entries = ensureColdDiskSnapshot(in: cacheDir, sync: shouldSync, snapshot: &diskSnapshot)
        guard !entries.isEmpty else { return nil }
        if allowExact && history.count > minTokensExclusive && history.count <= maxTokensInclusive {
            let exactEntries = entries.filter { $0.len == history.count }
            for marker in candidateMarkers {
                for hasMTP in candidateMTPFlags {
                    let expectedHex = String(format: "%016llx", Self.fnPrefixHash(
                        tokens: history[...], kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker))
                    if let match = exactEntries.first(where: { $0.hex == expectedHex }),
                       let restored = try attemptCandidateRestore(tier: "cold SSD", tokenCount: history.count, diagnostics: &diagnostics, { rej in
                           try readPrefixFile(url: match.url, expectedTokens: history[...],
                                              hasMTP: hasMTP, matchedMarker: marker, isExact: true,
                                              nextTokenAfterPrefix: nil, cacheDir: cacheDir,
                                              diskSnapshot: &diskSnapshot, gpuSec: &gpuSec,
                                              rejection: &rej)
                       }) {
                        return restored
                    }
                }
            }
        }
        let prefixCandidates = entries.filter {
            $0.len > minTokensExclusive && $0.len < history.count && $0.len <= maxTokensInclusive
        }.sorted { $0.len > $1.len }
        for cand in prefixCandidates {
            let prefixSlice = history.prefix(cand.len)
            for marker in candidateMarkers {
                for hasMTP in candidateMTPFlags {
                    let expectedHex = String(format: "%016llx", Self.fnPrefixHash(
                        tokens: prefixSlice, kvMode: kvMode, hasMTP: hasMTP, dflashMarker: marker))
                    if cand.hex == expectedHex,
                       let restored = try attemptCandidateRestore(tier: "cold SSD", tokenCount: cand.len, diagnostics: &diagnostics, { rej in
                           try readPrefixFile(url: cand.url, expectedTokens: prefixSlice,
                                              hasMTP: hasMTP, matchedMarker: marker, isExact: false,
                                              nextTokenAfterPrefix: Int32(rawHist[cand.len]),
                                              cacheDir: cacheDir, diskSnapshot: &diskSnapshot,
                                              gpuSec: &gpuSec, rejection: &rej)
                       }) {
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
        diskSnapshot: inout FNColdDiskSnapshot, gpuSec: inout Double,
        rejection: inout FNRestoreRejection?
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
                                               diskSnapshot: &diskSnapshot, gpuSec: &gpuSec,
                                               rejection: &rejection) else { return nil }
        Self.ssdWriteQueue.async { QWPrefixColdStore.touch(url) }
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

    private func validateRestoreHeader(
        _ hdr: FNPrefixHeader,
        expectedCount: Int,
        hasMTP: Bool,
        isExact: Bool
    ) -> FNRestoreRejection? {
        let isNoLogits = (hdr.hasMTP & FNPrefixHeader.noLogitsBit) != 0
        if isExact && isNoLogits { return FNRestoreRejection("exact match has no logits (periodic checkpoint)", isBenign: true) }
        guard hdr.magic == FNPrefixHeader.magic, hdr.version == FNPrefixHeader.version else {
            return FNRestoreRejection("invalid prefix cache header magic or version")
        }
        let N = Int(hdr.tokenCount)
        guard N == expectedCount, N <= activeCapacity else {
            return FNRestoreRejection("token count \(N) mismatches expected \(expectedCount) or exceeds capacity \(activeCapacity)")
        }
        guard hdr.kvModeCode == kvModeCode(kvMode),
              (hdr.hasMTP & 1) == (hasMTP ? 1 : 0) else {
            return FNRestoreRejection("kvMode or MTP flag mismatch")
        }
        guard Int(hdr.vocabCount) == vocab, Int(hdr.hiddenSize) == hidden,
              Int(hdr.widthSize) == width, Int(hdr.hcSize) == hc else {
            return FNRestoreRejection("model geometry mismatch")
        }
        return nil
    }

    private func computeRestoreLayerOffsets(
        startOffset: Int, tokenCount N: Int, isRecurrentOnly: Bool, isLegacyCompact: Bool
    ) -> (layerOffsets: [Int], nextOffset: Int) {
        var offset = startOffset
        var layerOffsets = [Int](repeating: 0, count: layerRecords.count)
        for (i, rec) in layerRecords.enumerated() {
            layerOffsets[i] = offset
            if let g = rec.gdn { offset += g.states[0].bytes + g.convState[0].bytes }
            if let p = rec.weights.ple { offset += p.history[0].bytes }
            if let a = rec.attnState {
                let L = FNAttnKVLayout(a)
                if isRecurrentOnly { offset += L.recurrentBytes(tokens: N, isMTP: false) }
                else if !isLegacyCompact { offset += L.fullBytes(tokens: N) }
            }
        }
        return (layerOffsets, offset)
    }

    /// Validates header, token table, payload bounds, DFlash metadata, and KV source before mutating GPU arenas.
    private func validateAndPlanRestore(
        base: UnsafeRawPointer, dataCount: Int, expectedTokens: ArraySlice<Int64>,
        hasMTP: Bool, isExact: Bool, rootHash: UInt64?, cacheDir: URL?,
        diskSnapshot: inout FNColdDiskSnapshot,
        rejection: inout FNRestoreRejection?
    ) -> FNValidatedRestorePlan? {
        let hdrSize = MemoryLayout<FNPrefixHeader>.size
        guard let hdr = FNPrefixHeader.read(from: base, count: dataCount) else {
            rejection = FNRestoreRejection("truncated prefix cache header")
            return nil
        }
        let N = Int(hdr.tokenCount)
        let isLegacyCompact = (hdr.hasMTP & FNPrefixHeader.compactInPlaceBit) != 0
        let isRecurrentOnly = (hdr.hasMTP & FNPrefixHeader.recurrentOnlyBit) != 0
        let isIntermediate = (hdr.hasMTP & FNPrefixHeader.intermediateBit) != 0
        let wantDFlash = (isSingleStreamDFlashSlot && dflash != nil && dflashPrefixMarker != nil)
        if let hdrRej = validateRestoreHeader(
            hdr, expectedCount: expectedTokens.count, hasMTP: hasMTP, isExact: isExact
        ) {
            rejection = hdrRej
            return nil
        }
        var offset = hdrSize
        let tokBytes = N * MemoryLayout<Int64>.size
        guard offset + tokBytes <= dataCount else {
            rejection = FNRestoreRejection("truncated token table")
            return nil
        }
        let storedToks = UnsafeBufferPointer(start: base.advanced(by: offset).assumingMemoryBound(to: Int64.self), count: N)
        for (i, t) in expectedTokens.enumerated() where storedToks[i] != t {
            rejection = FNRestoreRejection("token mismatch at index \(i)")
            return nil
        }
        offset += tokBytes
        let logitsSrcOff = offset
        offset += vocab * MemoryLayout<Float>.size
        let h2Bytes = width * MemoryLayout<Float>.size, moeBytes = hidden * MemoryLayout<Float>.size, injBytes = hc * MemoryLayout<Float>.size
        guard offset + h2Bytes + moeBytes + injBytes <= dataCount else {
            rejection = FNRestoreRejection("truncated boundary state payload")
            return nil
        }
        let h2Src = base.advanced(by: offset); offset += h2Bytes
        let moeSrc = base.advanced(by: offset); offset += moeBytes
        let injSrc = base.advanced(by: offset); offset += injBytes
        let layout = computeRestoreLayerOffsets(
            startOffset: offset, tokenCount: N, isRecurrentOnly: isRecurrentOnly, isLegacyCompact: isLegacyCompact
        )
        let layerOffsets = layout.layerOffsets
        offset = layout.nextOffset
        let mtpSrcOffset = offset
        if hasMTP, let mtp = self.mtp {
            let L = FNAttnKVLayout(mtp.attnState1)
            if isLegacyCompact || isRecurrentOnly {
                guard N > 0 else { rejection = FNRestoreRejection("empty recurrent MTP checkpoint"); return nil }
                offset += L.recurrentBytes(tokens: N, isMTP: true)
            } else {
                offset += L.fullBytes(tokens: N)
            }
        }
        guard offset <= dataCount else {
            rejection = FNRestoreRejection("truncated KV payload (\(dataCount) < \(offset) bytes)")
            return nil
        }
        let fileHasDFlash = (hdr.hasMTP & FNPrefixHeader.dflashBit) != 0
        let dflashOffset = offset
        if wantDFlash && fileHasDFlash {
            guard !(hasMTP && self.mtp == nil) else {
                rejection = FNRestoreRejection("MTP layout unavailable for DFlash offset")
                return nil
            }
            guard let dflash = self.dflash, let marker = dflashPrefixMarker,
                  FNGPUDFlash.validatePrefixPayload(
                      from: base, dataCount: dataCount, offset: dflashOffset,
                      dflash: dflash, expectedMarker: marker, expectedTokens: N
                  ) else { rejection = FNRestoreRejection("DFlash payload mismatch or truncation"); return nil }
        }
        let inPlaceKV = residentKVWatermark.canReuseInPlace(
            expectedTokens: expectedTokens,
            hasMTP: (hasMTP && self.mtp != nil) || (wantDFlash && fileHasDFlash)
        )
        if isLegacyCompact && !inPlaceKV {
            rejection = FNRestoreRejection("legacy compact entry lacks resident in-place KV")
            return nil
        }
        let descendant: FNDescendantKVSource?
        if isRecurrentOnly && !inPlaceKV {
            guard let found = findFullDescendantKVSource(
                expectedTokens: expectedTokens, requireMTP: hasMTP, rootHash: rootHash,
                cacheDir: cacheDir, diskSnapshot: &diskSnapshot
            ) else { rejection = FNRestoreRejection(Self.orphanedRecurrentDonorReason); return nil }
            descendant = found
        } else {
            descendant = nil
        }
        return FNValidatedRestorePlan(
            hdr: hdr, tokenCount: N, isLegacyCompact: isLegacyCompact, isRecurrentOnly: isRecurrentOnly,
            isIntermediate: isIntermediate, wantDFlash: wantDFlash, fileHasDFlash: fileHasDFlash,
            logitsSrcOff: logitsSrcOff,
            h2Src: h2Src, moeSrc: moeSrc, injSrc: injSrc, layerOffsets: layerOffsets,
            mtpSrcOffset: mtpSrcOffset, dflashOffset: dflashOffset, inPlaceKV: inPlaceKV, descendant: descendant
        )
    }

    private func finalizeRestoredGPUState(
        hit initialHit: FNRestoredPrefix,
        inPlaceKV: Bool,
        tokenCount: Int,
        prevHighWater: Int,
        hasMTP: Bool,
        mtpSeedToken: Int32?,
        projectLast: Bool,
        gpuSec: inout Double
    ) throws -> FNRestoredPrefix {
        var hit = initialHit
        do {
            // Rebuild LSA clusters and MZF multipoles BEFORE MTP re-seeding so MTP row (N - 1) reads fresh caches.
            if !inPlaceKV || tokenCount < prevHighWater {
                try rebuildLSAClustersIfNeeded(count: tokenCount, includeMTP: hasMTP)
            }
            try rebuildMZFMultipolesIfNeeded(
                count: tokenCount, includeMTP: hasMTP, inPlaceKV: inPlaceKV, hasMTPSeed: mtpSeedToken != nil
            )
            if let nextTok = mtpSeedToken, let mtp = self.mtp, let lastDecodeSlot = decodeStack.slots.last {
                let s = lastDecodeSlot.scratch
                let preInj = (base: s.h2, src: s.moeOut, scale: s.injB)
                let updatedDraft = try mtp.forwardPrefill(streamBuf: decodeStack.lastStreamTensor, preInject: preInj,
                                                          nextTokens: [nextTok], startPos: tokenCount - 1,
                                                          prefillScratch: mtp.scratch1, projectLastRow: projectLast)
                gpuSec += mtp.lastGPUMillis / 1000.0
                if projectLast {
                    hit = FNRestoredPrefix(matched: hit.matched, lastArgmax: hit.lastArgmax,
                                           mtpDraft: updatedDraft, dflashCacheOffset: hit.dflashCacheOffset, tier: hit.tier)
                }
            }
        } catch {
            highWaterPos = max(highWaterPos, prevHighWater)
            residentKVHistory.removeAll(keepingCapacity: true)
            residentKVHasMTP = false
            throw error
        }
        return hit
    }

    /// Puts a saved prefix back into the engine's state; validates all bounds and KV sources before mutating GPU arenas.
    private func restorePrefix(
        data: Data, expectedTokens: ArraySlice<Int64>, hasMTP: Bool, isExact: Bool,
        nextTokenAfterPrefix: Int32?, rootHash: UInt64?, cacheDir: URL?,
        diskSnapshot: inout FNColdDiskSnapshot, gpuSec: inout Double,
        rejection: inout FNRestoreRejection?
    ) throws -> FNRestoredPrefix? {
        var pendingInPlaceKV = false
        var pendingHasMTPWatermark = false
        var pendingPrevHighWater = 0
        var pendingN = 0
        var pendingMTPSeedToken: Int32? = nil
        var pendingMTPProjectLast = false
        let restored: FNRestoredPrefix? = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> FNRestoredPrefix? in
            guard let base = raw.baseAddress,
                  let plan = validateAndPlanRestore(
                      base: base, dataCount: data.count, expectedTokens: expectedTokens,
                      hasMTP: hasMTP, isExact: isExact, rootHash: rootHash,
                      cacheDir: cacheDir, diskSnapshot: &diskSnapshot, rejection: &rejection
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
                if plan.fileHasDFlash {
                    var dfOff = plan.dflashOffset
                    guard let off = FNGPUDFlash.restorePrefixPayload(
                        from: base, dataCount: data.count, offset: &dfOff,
                        dflash: dflash, expectedMarker: marker, expectedTokens: N
                    ) else {
                        highWaterPos = max(highWaterPos, prevWater)
                        residentKVHistory.removeAll(keepingCapacity: true)
                        residentKVHasMTP = false
                        rejection = FNRestoreRejection("DFlash payload restore failed")
                        return nil
                    }
                    restoredDFlashOffset = off
                } else if let dSlot = dflash.sessionSlots.first {
                    let kDst = dSlot.kSlab.region.pointer.advanced(by: dSlot.kSlab.offset)
                    let vDst = dSlot.vSlab.region.pointer.advanced(by: dSlot.vSlab.offset)
                    withExtendedLifetime(dSlot) {
                        memset(kDst, 0, dSlot.kSlab.bytes)
                        memset(vDst, 0, dSlot.vSlab.bytes)
                    }
                    dSlot.validStart = N
                    restoredDFlashOffset = N
                }
            }
            pendingInPlaceKV = plan.inPlaceKV
            pendingHasMTPWatermark = (hasMTP && self.mtp != nil) || (plan.wantDFlash && plan.fileHasDFlash)
            pendingPrevHighWater = prevWater
            pendingN = N
            return FNRestoredPrefix(matched: N, lastArgmax: Int(plan.hdr.lastArgmax),
                                    mtpDraft: Int(plan.hdr.mtpDraft), dflashCacheOffset: restoredDFlashOffset)
        }
        guard let initialHit = restored else { return nil }
        let hit = try finalizeRestoredGPUState(
            hit: initialHit, inPlaceKV: pendingInPlaceKV, tokenCount: pendingN,
            prevHighWater: pendingPrevHighWater, hasMTP: hasMTP && self.mtp != nil,
            mtpSeedToken: pendingMTPSeedToken, projectLast: pendingMTPProjectLast, gpuSec: &gpuSec
        )
        residentKVWatermark.recordRestored(expectedTokens: expectedTokens,
                                           hasMTP: pendingHasMTPWatermark, inPlace: pendingInPlaceKV)
        return hit
    }
}
