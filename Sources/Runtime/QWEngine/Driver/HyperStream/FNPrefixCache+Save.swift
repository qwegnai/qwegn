// FNPrefixCache+Save.swift — Prefix serialization and standalone base mounts for QWHyperStreamRuntime.

import Foundation
import QWAlloc
import QWCore
import QWGEMM
import QWHead
import QWAttn
import QWHyperPLE

extension QWHyperStreamRuntime {
    struct FNPrefixSavePlan {
        let filename: String
        let hasMTP: Bool
        let hasDFlash: Bool
        let effectiveMarker: String?
        let isRecurrentOnly: Bool
        let preferRecurrent: Bool
        let fitsWarm: Bool
        let fitsCold: Bool
        let fullTotalBytes: Int
        let totalBytes: Int
        let kvOnlyBytes: Int
        let layerOffsets: [Int]
        let mtpOffset: Int
    }

    func savePrefixCache(
        history: [Int64],
        lastChunkRows: Int,
        useSpec: Bool,
        lastArgmax: Int,
        mtpDraft: Int,
        cacheDir: URL?,
        isSharedBase: Bool = false,
        isIntermediate: Bool = false,
        hasFullDescendantCapacity: Bool = true,
        skipLogits: Bool = false,
        forceRecurrentOnly: Bool = false,
        customOutputFileURL: URL? = nil
    ) {
        try? savePrefixCacheOrThrow(
            history: history,
            lastChunkRows: lastChunkRows,
            useSpec: useSpec,
            lastArgmax: lastArgmax,
            mtpDraft: mtpDraft,
            cacheDir: cacheDir,
            isSharedBase: isSharedBase,
            isIntermediate: isIntermediate,
            hasFullDescendantCapacity: hasFullDescendantCapacity,
            skipLogits: skipLogits,
            forceRecurrentOnly: forceRecurrentOnly,
            customOutputFileURL: customOutputFileURL
        )
    }

    func savePrefixCacheOrThrow(
        history: [Int64],
        lastChunkRows: Int,
        useSpec: Bool,
        lastArgmax: Int,
        mtpDraft: Int,
        cacheDir: URL?,
        isSharedBase: Bool = false,
        isIntermediate: Bool = false,
        hasFullDescendantCapacity: Bool = true,
        skipLogits: Bool = false,
        forceRecurrentOnly: Bool = false,
        customOutputFileURL: URL? = nil
    ) throws {
        let N = history.count
        guard N > 0 else { return }
        materializeDeferredGDNStates()
        if customOutputFileURL == nil {
            guard prefixCacheSSDByteLimit > 0 || prefixCacheWarmStore != nil else { return }
            guard N >= 128 else { return }
        }
        guard let plan = measurePrefixSavePlan(
            history: history, useSpec: useSpec, cacheDir: cacheDir,
            isSharedBase: isSharedBase, isIntermediate: isIntermediate,
            hasFullDescendantCapacity: hasFullDescendantCapacity,
            skipLogits: skipLogits, forceRecurrentOnly: forceRecurrentOnly,
            customOutputFileURL: customOutputFileURL
        ) else { return }
        if customOutputFileURL == nil && !plan.fitsWarm && !plan.fitsCold {
            if let warm = prefixCacheWarmStore, warm.isEnabled {
                onCacheSkippedOversize?(N, plan.fullTotalBytes, warm.byteLimit, .warmRAM)
            } else if prefixCacheSSDByteLimit > 0 {
                onCacheSkippedOversize?(N, plan.fullTotalBytes, prefixCacheSSDByteLimit, .coldSSD)
            }
            return
        }
        if prefixCacheSSDByteLimit > 0, let cacheDir {
            try? FileManager.default.createDirectory(
                at: cacheDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]
            )
        }
        let rootHash = FNPrefixWarmStore.rootHash(history: history, kvMode: kvMode,
                                                  hasMTP: plan.hasMTP, dflashMarker: plan.effectiveMarker)
        var resolvedSlot: Int? = nil
        if plan.fitsWarm, !isSharedBase, !isIntermediate, let warm = prefixCacheWarmStore {
            let slot = warm.resolveSlot(rootHash: rootHash, history: history, kvMode: kvMode,
                                        hasMTP: plan.hasMTP, dflashMarker: plan.effectiveMarker)
            resolvedSlot = slot
            warm.prepareSlotForStore(slot: slot, rootHash: rootHash, history: history,
                                     incomingBytes: plan.totalBytes, kvMode: kvMode,
                                     hasMTP: plan.hasMTP, dflashMarker: plan.effectiveMarker)
        }
        let out = serializePrefixBlob(
            plan: plan, history: history, lastChunkRows: lastChunkRows,
            lastArgmax: lastArgmax, mtpDraft: mtpDraft,
            isIntermediate: isIntermediate, skipLogits: skipLogits
        )
        try commitPrefixBlobToTiers(
            out: out, plan: plan, history: history, rootHash: rootHash, resolvedSlot: resolvedSlot,
            cacheDir: cacheDir, isSharedBase: isSharedBase, isIntermediate: isIntermediate,
            customOutputFileURL: customOutputFileURL
        )
    }

    func existingEntryAllowsUpgrade(
        filename: String, cacheDir: URL?, incomingRecurrentOnly: Bool, incomingSkipLogits: Bool, incomingBytes: Int
    ) -> Bool {
        let warm = prefixCacheWarmStore
        let inWarm = warm?.contains(name: filename) == true
        let diskURL = (prefixCacheSSDByteLimit > 0) ? cacheDir?.appendingPathComponent(filename) : nil
        if !inWarm, diskURL != nil { Self.syncColdWriteIfInFlight(filename) }
        let onDisk = diskURL.map { FileManager.default.fileExists(atPath: $0.path) } ?? false
        guard inWarm || onDisk else { return true }
        if inWarm, let warm {
            if !incomingSkipLogits && warm.isNoLogits(name: filename) { return true }
            if !incomingRecurrentOnly && warm.isRecurrentOnly(name: filename) { return true }
            return false
        }
        if onDisk, let diskURL {
            if let hdr = FNPrefixHeader.readFromFile(at: diskURL), hdr.magic == FNPrefixHeader.magic {
                let diskNoLogits = (hdr.hasMTP & FNPrefixHeader.noLogitsBit) != 0
                let diskRecurrent = (hdr.hasMTP & (FNPrefixHeader.recurrentOnlyBit | FNPrefixHeader.compactInPlaceBit)) != 0
                if (!incomingSkipLogits && diskNoLogits) || (!incomingRecurrentOnly && diskRecurrent) { return true }
            }
            if let warm, warm.canHold(bytes: incomingBytes) { return true }
            return false
        }
        return false
    }

    struct FNPrefixTierFlags: Equatable {
        let isRecurrentOnly: Bool
        let preferRecurrent: Bool
        let fitsWarm: Bool
        let fitsCold: Bool
    }

    static func resolvePrefixSaveTierFlags(
        hasCustomOutput: Bool,
        isSharedBase: Bool,
        isIntermediate: Bool,
        hasFullDescendantCapacity: Bool,
        forceRecurrentOnly: Bool,
        kvOnlyBytes: Int,
        fullTotalBytes: Int,
        recTotalBytes: Int,
        warmCanHoldFull: Bool,
        warmCanHoldRec: Bool,
        ssdByteLimit: Int,
        hasCacheDir: Bool
    ) -> FNPrefixTierFlags {
        let ssdEligible = ssdByteLimit > 0 && hasCacheDir && !isSharedBase
        let preferRecurrent = !hasCustomOutput && !isSharedBase && isIntermediate
            && hasFullDescendantCapacity
            && (forceRecurrentOnly || kvOnlyBytes > Self.recurrentCheckpointKVThresholdBytes)
        let fitsWarmFull = !preferRecurrent && warmCanHoldFull
        let fitsColdFull = !preferRecurrent && ssdEligible && fullTotalBytes <= ssdByteLimit
        let coldFitsRec = preferRecurrent && ssdEligible && recTotalBytes <= ssdByteLimit
        let isRecurrentOnly = !hasCustomOutput && !isSharedBase
            && preferRecurrent && (warmCanHoldRec || coldFitsRec)
        let fitsWarm = fitsWarmFull || (isRecurrentOnly && warmCanHoldRec)
        let fitsCold = fitsColdFull || (isRecurrentOnly && coldFitsRec)
        return FNPrefixTierFlags(
            isRecurrentOnly: isRecurrentOnly,
            preferRecurrent: preferRecurrent,
            fitsWarm: fitsWarm,
            fitsCold: fitsCold
        )
    }

    func measurePrefixSavePlan(
        history: [Int64], useSpec: Bool, cacheDir: URL?,
        isSharedBase: Bool, isIntermediate: Bool, hasFullDescendantCapacity: Bool,
        skipLogits: Bool, forceRecurrentOnly: Bool, customOutputFileURL: URL?
    ) -> FNPrefixSavePlan? {
        let N = history.count
        let hasMTP = (useSpec || hasPrefixCacheTier) && mtp != nil
        let hasDFlash = isSingleStreamDFlashSlot
            && (useSpec || hasPrefixCacheTier) && dflash != nil && dflashPrefixMarker != nil
        let effectiveMarker = composePrefixMarker(dflashMarker: hasDFlash ? dflashPrefixMarker : nil)
        let hash = Self.fnPrefixHash(tokens: history[...], kvMode: kvMode, hasMTP: hasMTP, dflashMarker: effectiveMarker)
        let filename = String(format: "fn_entry_%016llx_%d.qwcache", hash, N)
        let baseBytes = MemoryLayout<FNPrefixHeader>.size + N * MemoryLayout<Int64>.size
            + (vocab + width + hidden + hc) * MemoryLayout<Float>.size
        var fullLayerOffsets = [Int](repeating: 0, count: layerRecords.count)
        var recLayerOffsets = [Int](repeating: 0, count: layerRecords.count)
        var fullTotal = baseBytes, recTotal = baseBytes, kvOnlyBytes = 0
        for (i, rec) in layerRecords.enumerated() {
            fullLayerOffsets[i] = fullTotal
            recLayerOffsets[i] = recTotal
            if let g = rec.gdn {
                let gBytes = g.states[g.stateParity & QWFourSlotRollbackRing.ringMask].bytes
                    + g.convState[g.convParity & QWFourSlotRollbackRing.ringMask].bytes
                fullTotal += gBytes; recTotal += gBytes
            }
            if let p = rec.weights.ple {
                let pBytes = p.history[p.parity & QWFourSlotRollbackRing.ringMask].bytes
                fullTotal += pBytes; recTotal += pBytes
            }
            if let a = rec.attnState {
                let L = FNAttnKVLayout(a)
                let layerKV = L.fullBytes(tokens: N)
                fullTotal += layerKV; kvOnlyBytes += layerKV
                recTotal += L.recurrentBytes(tokens: N, isMTP: false)
            }
        }
        let fullMTPOffset = fullTotal, recMTPOffset = recTotal
        if hasMTP, let mtp = self.mtp {
            let L = FNAttnKVLayout(mtp.attnState1)
            let mtpKV = L.fullBytes(tokens: N)
            fullTotal += mtpKV; kvOnlyBytes += mtpKV
            recTotal += L.recurrentBytes(tokens: N, isMTP: true)
        }
        if hasDFlash, let dflash = self.dflash {
            let dflashBytes = FNGPUDFlash.prefixPayloadBytes(config: dflash.config, tokenCount: N)
            fullTotal += dflashBytes; recTotal += dflashBytes
        }
        let flags = Self.resolvePrefixSaveTierFlags(
            hasCustomOutput: customOutputFileURL != nil,
            isSharedBase: isSharedBase,
            isIntermediate: isIntermediate,
            hasFullDescendantCapacity: hasFullDescendantCapacity,
            forceRecurrentOnly: forceRecurrentOnly,
            kvOnlyBytes: kvOnlyBytes,
            fullTotalBytes: fullTotal,
            recTotalBytes: recTotal,
            warmCanHoldFull: prefixCacheWarmStore?.canHold(bytes: fullTotal) == true,
            warmCanHoldRec: prefixCacheWarmStore?.canHold(bytes: recTotal) == true,
            ssdByteLimit: prefixCacheSSDByteLimit,
            hasCacheDir: cacheDir != nil
        )
        let isRecurrentOnly = flags.isRecurrentOnly
        let totalBytes = isRecurrentOnly ? recTotal : fullTotal
        if customOutputFileURL == nil,
           !existingEntryAllowsUpgrade(filename: filename, cacheDir: cacheDir,
                                       incomingRecurrentOnly: isRecurrentOnly,
                                       incomingSkipLogits: skipLogits, incomingBytes: totalBytes) {
            return nil
        }
        return FNPrefixSavePlan(
            filename: filename, hasMTP: hasMTP, hasDFlash: hasDFlash, effectiveMarker: effectiveMarker,
            isRecurrentOnly: isRecurrentOnly, preferRecurrent: flags.preferRecurrent,
            fitsWarm: flags.fitsWarm, fitsCold: flags.fitsCold, fullTotalBytes: fullTotal,
            totalBytes: totalBytes, kvOnlyBytes: kvOnlyBytes,
            layerOffsets: isRecurrentOnly ? recLayerOffsets : fullLayerOffsets,
            mtpOffset: isRecurrentOnly ? recMTPOffset : fullMTPOffset
        )
    }

    private func collectSaveLayerChunks(tokenCount N: Int, isRecurrentOnly: Bool) -> [[(addr: Int, bytes: Int)]] {
        layerRecords.map { rec in
            var chunks: [(addr: Int, bytes: Int)] = []
            if let g = rec.gdn {
                let s = g.states[g.stateParity & QWFourSlotRollbackRing.ringMask]
                let cs = g.convState[g.convParity & QWFourSlotRollbackRing.ringMask]
                chunks.append((Int(bitPattern: arena.cpuPointer(of: s)), s.bytes))
                chunks.append((Int(bitPattern: arena.cpuPointer(of: cs)), cs.bytes))
            }
            if let p = rec.weights.ple {
                let h = p.history[p.parity & QWFourSlotRollbackRing.ringMask]
                chunks.append((Int(bitPattern: arena.cpuPointer(of: h)), h.bytes))
            }
            if let a = rec.attnState {
                let L = FNAttnKVLayout(a)
                if L.isMZFPolar {
                    appendMZFPolarChunks(for: a, layout: L, tokenCount: N, isRecurrentOnly: isRecurrentOnly, isMTP: false, into: &chunks)
                } else if isRecurrentOnly {
                    if L.poolBlockStride > 0 {
                        let lastBlock = max(0, N - 1) / 4
                        let blockOff = min(lastBlock * L.poolBlockStride, max(0, L.pooledBufferBytes - L.poolBlockStride))
                        chunks.append((Int(bitPattern: arena.cpuPointer(of: a.pooled).advanced(by: blockOff)), L.poolBlockStride))
                    }
                } else {
                    let kvBytes = L.kvRowStride * N, metaBytes = L.metaRowStride * N, idxBytes = L.idxRowStride * N
                    let poolBytes = L.poolBlockStride > 0 ? min(L.pooledBufferBytes, L.poolBlockStride * ((N + 3) / 4)) : 0
                    chunks.append((Int(bitPattern: arena.cpuPointer(of: a.k)), kvBytes))
                    chunks.append((Int(bitPattern: arena.cpuPointer(of: a.v)), kvBytes))
                    if metaBytes > 0 {
                        chunks.append((Int(bitPattern: arena.cpuPointer(of: a.kMeta)), metaBytes))
                        chunks.append((Int(bitPattern: arena.cpuPointer(of: a.vMeta)), metaBytes))
                    }
                    if idxBytes > 0 { chunks.append((Int(bitPattern: arena.cpuPointer(of: a.indexK)), idxBytes)) }
                    if poolBytes > 0 { chunks.append((Int(bitPattern: arena.cpuPointer(of: a.pooled)), poolBytes)) }
                }
            }
            return chunks
        }
    }

    private func appendMZFPolarChunks(
        for a: FNGPUAttnDecodeState, layout L: FNAttnKVLayout, tokenCount N: Int,
        isRecurrentOnly: Bool, isMTP: Bool, into chunks: inout [(addr: Int, bytes: Int)]
    ) {
        guard N > 0 else { return }
        if isRecurrentOnly {
            if isMTP {
                let lastRow = N - 1
                chunks.append((Int(bitPattern: arena.cpuPointer(of: a.k).advanced(by: lastRow * L.kvRowStride)), L.kvRowStride))
                chunks.append((Int(bitPattern: arena.cpuPointer(of: a.v).advanced(by: lastRow * L.kvRowStride)), L.kvRowStride))
                if L.metaRowStride > 0 {
                    chunks.append((Int(bitPattern: arena.cpuPointer(of: a.kMeta).advanced(by: lastRow * L.metaRowStride)), L.metaRowStride))
                    chunks.append((Int(bitPattern: arena.cpuPointer(of: a.vMeta).advanced(by: lastRow * L.metaRowStride)), L.metaRowStride))
                }
            }
            let nib = L.polarNibbleBytes
            let lastBlock = (N - 1) / 4
            let poolBase = arena.cpuPointer(of: a.pooled)
            chunks.append((Int(bitPattern: poolBase.advanced(by: lastBlock * nib)), nib))
            chunks.append((Int(bitPattern: poolBase.advanced(by: L.polarRmsByteOff + lastBlock * 2)), 2))
        } else {
            let nib = L.polarNibbleBytes
            let kvBytes = L.kvRowStride * N, metaBytes = L.metaRowStride * N
            let maxBlocks = max(1, L.polarRmsByteOff / max(1, nib))
            let poolBlocks = min(maxBlocks, (N + 3) / 4)
            chunks.append((Int(bitPattern: arena.cpuPointer(of: a.k)), kvBytes))
            chunks.append((Int(bitPattern: arena.cpuPointer(of: a.v)), kvBytes))
            if metaBytes > 0 {
                chunks.append((Int(bitPattern: arena.cpuPointer(of: a.kMeta)), metaBytes))
                chunks.append((Int(bitPattern: arena.cpuPointer(of: a.vMeta)), metaBytes))
            }
            if poolBlocks > 0 {
                let poolBase = arena.cpuPointer(of: a.pooled)
                chunks.append((Int(bitPattern: poolBase), poolBlocks * nib))
                chunks.append((Int(bitPattern: poolBase.advanced(by: L.polarRmsByteOff)), poolBlocks * 2))
            }
        }
        let pendingCount = min(N, 4)
        let idxBase = arena.cpuPointer(of: a.indexK)
        let mask = Int(a.indexKRingMask)
        let startP = N - pendingCount
        for j in 0..<pendingCount {
            let p = startP + j
            let slot = (a.indexKRingMask == 0xFFFF_FFFF) ? p : (p & mask)
            chunks.append((Int(bitPattern: idxBase.advanced(by: slot * L.polarPendingRowBytes)), L.polarPendingRowBytes))
        }
    }

    private func collectSaveMTPChunks(tokenCount N: Int, isRecurrentOnly: Bool) -> [(ptr: UnsafeRawPointer, bytes: Int)] {
        guard let mtp = self.mtp else { return [] }
        let a = mtp.attnState1
        let L = FNAttnKVLayout(a)
        if L.isMZFPolar {
            var rawChunks: [(addr: Int, bytes: Int)] = []
            appendMZFPolarChunks(for: a, layout: L, tokenCount: N, isRecurrentOnly: isRecurrentOnly, isMTP: true, into: &rawChunks)
            return rawChunks.map { (UnsafeRawPointer(bitPattern: $0.addr)!, $0.bytes) }
        }
        var out: [(ptr: UnsafeRawPointer, bytes: Int)] = []
        if isRecurrentOnly {
            let lastRow = max(0, N - 1)
            let lastBlock = lastRow / 4
            out.append((UnsafeRawPointer(arena.cpuPointer(of: a.k).advanced(by: lastRow * L.kvRowStride)), L.kvRowStride))
            out.append((UnsafeRawPointer(arena.cpuPointer(of: a.v).advanced(by: lastRow * L.kvRowStride)), L.kvRowStride))
            if L.metaRowStride > 0 {
                out.append((UnsafeRawPointer(arena.cpuPointer(of: a.kMeta).advanced(by: lastRow * L.metaRowStride)), L.metaRowStride))
                out.append((UnsafeRawPointer(arena.cpuPointer(of: a.vMeta).advanced(by: lastRow * L.metaRowStride)), L.metaRowStride))
            }
            if L.idxRowStride > 0 {
                out.append((UnsafeRawPointer(arena.cpuPointer(of: a.indexK).advanced(by: lastRow * L.idxRowStride)), L.idxRowStride))
            }
            if L.poolBlockStride > 0 {
                let blockOff = min(lastBlock * L.poolBlockStride, max(0, L.pooledBufferBytes - L.poolBlockStride))
                out.append((UnsafeRawPointer(arena.cpuPointer(of: a.pooled).advanced(by: blockOff)), L.poolBlockStride))
            }
        } else {
            let kvBytes = L.kvRowStride * N, metaBytes = L.metaRowStride * N, idxBytes = L.idxRowStride * N
            let poolBytes = L.poolBlockStride > 0 ? min(L.pooledBufferBytes, L.poolBlockStride * ((N + 3) / 4)) : 0
            out.append((UnsafeRawPointer(arena.cpuPointer(of: a.k)), kvBytes))
            out.append((UnsafeRawPointer(arena.cpuPointer(of: a.v)), kvBytes))
            if metaBytes > 0 {
                out.append((UnsafeRawPointer(arena.cpuPointer(of: a.kMeta)), metaBytes))
                out.append((UnsafeRawPointer(arena.cpuPointer(of: a.vMeta)), metaBytes))
            }
            if idxBytes > 0 { out.append((UnsafeRawPointer(arena.cpuPointer(of: a.indexK)), idxBytes)) }
            if poolBytes > 0 { out.append((UnsafeRawPointer(arena.cpuPointer(of: a.pooled)), poolBytes)) }
        }
        return out
    }

    func writeHeaderAndBoundary(
        to dstBase: UnsafeMutableRawPointer,
        plan: FNPrefixSavePlan, history: [Int64], lastChunkRows: Int,
        lastArgmax: Int, mtpDraft: Int, isIntermediate: Bool, skipLogits: Bool
    ) {
        let N = history.count
        let hdrBytes = MemoryLayout<FNPrefixHeader>.size, tokBytes = N * MemoryLayout<Int64>.size
        let logitBytes = vocab * MemoryLayout<Float>.size
        let h2Bytes = width * MemoryLayout<Float>.size, moeBytes = hidden * MemoryLayout<Float>.size, injBytes = hc * MemoryLayout<Float>.size
        let hdrFlags: UInt32 = (plan.hasMTP ? 1 : 0)
            | (plan.hasDFlash ? FNPrefixHeader.dflashBit : 0)
            | (plan.isRecurrentOnly ? FNPrefixHeader.recurrentOnlyBit : 0)
            | (isIntermediate ? FNPrefixHeader.intermediateBit : 0)
            | (skipLogits ? FNPrefixHeader.noLogitsBit : 0)
        var hdr = FNPrefixHeader(
            magic: FNPrefixHeader.magic, version: FNPrefixHeader.version, tokenCount: UInt32(N),
            kvModeCode: kvModeCode(kvMode), hasMTP: hdrFlags,
            lastArgmax: Int32(lastArgmax), mtpDraft: Int32(mtpDraft),
            vocabCount: UInt32(vocab), hiddenSize: UInt32(hidden), widthSize: UInt32(width), hcSize: UInt32(hc)
        )
        let headLogitsPtr = UnsafeRawPointer(arena.cpuPointer(of: head.logits))
        let boundaryPtrs: (h2: UnsafeRawPointer, moe: UnsafeRawPointer, inj: UnsafeRawPointer)?
        if lastChunkRows == 1, let lastSlot = decodeStack.slots.last {
            let s = lastSlot.scratch
            boundaryPtrs = (UnsafeRawPointer(arena.cpuPointer(of: s.h2)),
                            UnsafeRawPointer(arena.cpuPointer(of: s.moeOut)),
                            UnsafeRawPointer(arena.cpuPointer(of: s.injB)))
        } else if let cached = cachedPrefill, let pArena = prefillArena, let lastSlot = cached.stack.slots.last {
            let s = lastSlot.scratch, r = max(0, lastChunkRows - 1)
            boundaryPtrs = (UnsafeRawPointer(pArena.cpuPointer(of: s.h2).advanced(by: r * h2Bytes)),
                            UnsafeRawPointer(pArena.cpuPointer(of: s.moeOut).advanced(by: r * moeBytes)),
                            UnsafeRawPointer(pArena.cpuPointer(of: s.injB).advanced(by: r * injBytes)))
        } else {
            boundaryPtrs = nil
        }
        var writeOffset = 0
        func appendRaw(_ src: UnsafeRawPointer, _ count: Int) {
            guard count > 0 else { return }
            dstBase.advanced(by: writeOffset).copyMemory(from: src, byteCount: count)
            writeOffset += count
        }
        withUnsafeBytes(of: &hdr) { (hdrBuf: UnsafeRawBufferPointer) in
            if let p = hdrBuf.baseAddress { appendRaw(p, hdrBytes) }
        }
        history.withUnsafeBytes { (histBuf: UnsafeRawBufferPointer) in
            if let p = histBuf.baseAddress { appendRaw(p, tokBytes) }
        }
        if skipLogits {
            memset(dstBase.advanced(by: writeOffset), 0, logitBytes)
            writeOffset += logitBytes
        } else {
            appendRaw(headLogitsPtr, logitBytes)
        }
        if let b = boundaryPtrs {
            appendRaw(b.h2, h2Bytes); appendRaw(b.moe, moeBytes); appendRaw(b.inj, injBytes)
        } else {
            memset(dstBase.advanced(by: writeOffset), 0, h2Bytes + moeBytes + injBytes)
        }
    }

    private func serializePrefixBlob(
        plan: FNPrefixSavePlan, history: [Int64], lastChunkRows: Int,
        lastArgmax: Int, mtpDraft: Int, isIntermediate: Bool, skipLogits: Bool
    ) -> Data {
        let N = history.count
        let layerChunks = collectSaveLayerChunks(tokenCount: N, isRecurrentOnly: plan.isRecurrentOnly)
        let mtpChunks = plan.hasMTP ? collectSaveMTPChunks(tokenCount: N, isRecurrentOnly: plan.isRecurrentOnly) : []
        var out = Data(count: plan.totalBytes)
        withExtendedLifetime((arena, prefillArena)) {
            out.withUnsafeMutableBytes { (rawOut: UnsafeMutableRawBufferPointer) in
                guard let dstBase = rawOut.baseAddress else { return }
                writeHeaderAndBoundary(
                    to: dstBase, plan: plan, history: history, lastChunkRows: lastChunkRows,
                    lastArgmax: lastArgmax, mtpDraft: mtpDraft, isIntermediate: isIntermediate, skipLogits: skipLogits
                )
                let dstAddr = Int(bitPattern: dstBase), offsets = plan.layerOffsets
                DispatchQueue.concurrentPerform(iterations: layerChunks.count) { idx in
                    var off = offsets[idx]
                    let basePtr = UnsafeMutableRawPointer(bitPattern: dstAddr)!
                    for (srcAddr, count) in layerChunks[idx] where count > 0 {
                        basePtr.advanced(by: off).copyMemory(from: UnsafeRawPointer(bitPattern: srcAddr)!, byteCount: count)
                        off += count
                    }
                }
                var writeOffset = plan.mtpOffset
                for (src, count) in mtpChunks where count > 0 {
                    dstBase.advanced(by: writeOffset).copyMemory(from: src, byteCount: count)
                    writeOffset += count
                }
                if plan.hasDFlash, let dflash = self.dflash, let marker = dflashPrefixMarker {
                    FNGPUDFlash.appendPrefixPayload(to: dstBase, at: &writeOffset, dflash: dflash, marker: marker, tokenCount: N)
                }
            }
        }
        return out
    }

    func commitPrefixBlobToTiers(
        out: Data, plan: FNPrefixSavePlan, history: [Int64], rootHash: UInt64, resolvedSlot: Int?,
        cacheDir: URL?, isSharedBase: Bool, isIntermediate: Bool, customOutputFileURL: URL?
    ) throws {
        let N = history.count
        let fm = FileManager.default
        var storedWarm = false
        if let warm = prefixCacheWarmStore, warm.isEnabled,
           (isSharedBase ? (out.count <= warm.byteLimit) : warm.canHold(bytes: out.count)) {
            if isSharedBase {
                warm.store(name: plan.filename, blob: out, slot: nil, rootHash: nil, history: history, isSharedBase: true)
            } else if isIntermediate {
                let kvModeCopy = kvMode
                let hasMTPCopy = plan.hasMTP
                let markerCopy = plan.effectiveMarker
                warm.store(name: plan.filename, blob: out, slot: nil, rootHash: rootHash,
                           history: history, isSharedBase: false, isBranchCheckpoint: true,
                           protectingBranch: { cand in
                               FNPrefixWarmStore.isPrefixAncestor(
                                   name: cand, history: history, kvMode: kvModeCopy,
                                   hasMTP: hasMTPCopy, dflashMarker: markerCopy
                               )
                           })
            } else if let resolvedSlot {
                warm.store(name: plan.filename, blob: out, slot: resolvedSlot, rootHash: rootHash, history: history, isSharedBase: false)
            } else {
                _ = warm.storeWithSlotPinning(
                    name: plan.filename, blob: out, history: history,
                    kvMode: kvMode, hasMTP: plan.hasMTP, dflashMarker: plan.effectiveMarker, isSharedBase: false
                )
            }
            onCacheRetained?(N, out.count, warm.state.bytes, warm.byteLimit, .warmRAM)
            storedWarm = true
        }
        if let customOutputFileURL {
            try fm.createDirectory(at: customOutputFileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try out.write(to: customOutputFileURL, options: .atomic)
        }
        let allowColdSpill = !plan.isRecurrentOnly || plan.preferRecurrent
        var storedCold = false
        if allowColdSpill,
           QWTwoTierPrefixCache.shouldSpillToCold(
               isSharedBase: isSharedBase, warmHasSharedBase: prefixCacheWarmStore?.hasSharedBase == true,
               ssdByteLimit: prefixCacheSSDByteLimit, entryBytes: out.count, maxSpillBytes: Int.max
           ),
           let cacheDir, customOutputFileURL == nil, out.count <= prefixCacheSSDByteLimit {
            let limit = prefixCacheSSDByteLimit
            let snapshot = out
            storedCold = true
            if !storedWarm {
                let estTotal = min(limit, (Self.diskState(in: cacheDir)?.bytes ?? 0) + out.count)
                onCacheRetained?(N, out.count, estTotal, limit, .coldSSD)
            }
            let onEvent = onCacheEvent
            let filename = plan.filename
            Self.beginInFlightColdWrite(filename)
            Self.ssdWriteQueue.async {
                defer { Self.endInFlightColdWrite(filename) }
                Self.makeRoom(in: cacheDir, for: snapshot.count, limit: limit)
                do {
                    try snapshot.write(to: cacheDir.appendingPathComponent(filename), options: .atomic)
                } catch {
                    let message = "cold SSD (\(N) tok): \(error)"
                    if let onEvent {
                        DispatchQueue.global(qos: .utility).async {
                            onEvent(.ioFailure(operation: .write, message: message))
                        }
                    } else {
                        NSLog("Prefix cache write failed: %@", message)
                    }
                }
            }
        }
        if !storedWarm && !storedCold && customOutputFileURL == nil {
            if let warm = prefixCacheWarmStore, warm.isEnabled {
                onCacheSkippedOversize?(N, out.count, warm.byteLimit, .warmRAM)
            } else if prefixCacheSSDByteLimit > 0 {
                onCacheSkippedOversize?(N, out.count, prefixCacheSSDByteLimit, .coldSSD)
            }
        }
    }

    /// Prefills `tokens`, writes a standalone `.qwcache` file at `outputURL`, and optionally pins it in warm RAM.
    public func buildStandalonePrefixCache(
        tokens: [Int],
        outputURL: URL,
        pinAsSharedBase: Bool = true,
        onPrefillProgress: (@Sendable (Int, Int) -> Void)?
    ) throws -> Int {
        guard !tokens.isEmpty else {
            throw NSError(domain: "QWEngine", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "cannot build empty standalone prefix cache"])
        }
        ensureWarmPrefixStore(minimumByteLimit: QWResidencyAdmission.minViableWarmCacheBytes)
        try preparePrefill(forTokenCount: tokens.count + 16)
        var session = FNGPUSessionData(
            history: tokens.map(Int64.init),
            sampler: QWSampler(config: .greedy),
            useSpec: mtp != nil || dflash != nil,
            onPrefillProgress: onPrefillProgress
        )
        session.restoreDone = true
        wipeSessionState(overwriteTokens: tokens.count)
        residentKVHasMTP = mtp != nil || dflash != nil
        highWaterPos = max(highWaterPos, min(activeCapacity, tokens.count + 4))
        beginSession(&session, maxNew: 1)
        let first: Int
        do {
            first = try encodePrefillChunk(&session, chunk: 0..<tokens.count, runsHead: true)
        } catch {
            recoverFromCommandQueueFault(error)
            throw error
        }
        try savePrefixCacheOrThrow(
            history: session.history,
            lastChunkRows: max(1, session.lastRows),
            useSpec: mtp != nil || dflash != nil,
            lastArgmax: first,
            mtpDraft: session.mtpDraft,
            cacheDir: nil,
            isSharedBase: pinAsSharedBase,
            customOutputFileURL: outputURL
        )
        evictPrefillScratchIfNeeded()
        let writtenBytes = Self.fileSize(at: outputURL)
        if pinAsSharedBase {
            _ = try mountStandalonePrefixCache(from: outputURL)
        }
        return writtenBytes
    }

    /// Mounts a standalone `.qwcache` file from `fileURL` into the warm prefix store as `isSharedBase: true`.
    public func mountStandalonePrefixCache(from fileURL: URL) throws -> (tokens: [Int], byteCount: Int) {
        let data = try Data(contentsOf: fileURL)
        let hdrSize = MemoryLayout<FNPrefixHeader>.size
        let hdrOpt: FNPrefixHeader? = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else { return nil }
            return FNPrefixHeader.read(from: base, count: raw.count)
        }
        guard let hdr = hdrOpt else {
            throw NSError(domain: "QWEngine", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "invalid HyperStream .qwcache header"])
        }
        let n = Int(hdr.tokenCount)
        let liveKVCode = kvModeCode(kvMode)
        if hdr.magic == FNPrefixHeader.magic, hdr.version == FNPrefixHeader.version,
           (hdr.kvModeCode ^ liveKVCode) == 0x100 {
            let fileHasPolar = (hdr.kvModeCode & 0x100) != 0
            let hint = fileHasPolar
                ? "restart with --mzf-mode auto/polar_nax or rebuild .qwcache"
                : "restart with --mzf-mode off or rebuild .qwcache"
            throw NSError(domain: "QWEngine", code: 3, userInfo: [
                NSLocalizedDescriptionKey:
                    "HyperStream .qwcache MZF layout mismatch (cache=\(fileHasPolar ? "polar" : "fp16"), live=\(mzfMode.usesPolarSidecars ? "polar" : "fp16")); \(hint)"
            ])
        }
        guard hdr.magic == FNPrefixHeader.magic, hdr.version == FNPrefixHeader.version,
              hdr.kvModeCode == liveKVCode,
              Int(hdr.vocabCount) == vocab, Int(hdr.hiddenSize) == hidden,
              Int(hdr.widthSize) == width, Int(hdr.hcSize) == hc,
              n > 0, n <= activeCapacity else {
            throw NSError(domain: "QWEngine", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "HyperStream .qwcache geometry, capacity, or kvMode mismatch"])
        }
        let tokBytes = n * MemoryLayout<Int64>.size
        guard data.count >= hdrSize + tokBytes else {
            throw NSError(domain: "QWEngine", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "truncated HyperStream .qwcache token table"])
        }
        let history: [Int64] = try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else {
                throw NSError(domain: "QWEngine", code: 2,
                              userInfo: [NSLocalizedDescriptionKey: "empty HyperStream .qwcache payload"])
            }
            let ptr = base.advanced(by: hdrSize).assumingMemoryBound(to: Int64.self)
            return Array(UnsafeBufferPointer(start: ptr, count: n))
        }
        let hasMTP = (hdr.hasMTP & 1) != 0
        let fileHasDFlash = (hdr.hasMTP & FNPrefixHeader.dflashBit) != 0
        if fileHasDFlash, let dflash = self.dflash, let marker = dflashPrefixMarker {
            guard FNGPUDFlash.validatePrefixBlob(data: data, expectedMarker: marker, expectedTokens: n, config: dflash.config) else {
                throw NSError(domain: "QWEngine", code: 3,
                              userInfo: [NSLocalizedDescriptionKey: "HyperStream .qwcache DFlash state or drafter geometry mismatch"])
            }
        }
        let effectiveMarker = composePrefixMarker(dflashMarker: fileHasDFlash ? dflashPrefixMarker : nil)
        let hash = Self.fnPrefixHash(tokens: history[...], kvMode: kvMode, hasMTP: hasMTP,
                                      dflashMarker: effectiveMarker)
        let filename = String(format: "fn_entry_%016llx_%d.qwcache", hash, n)
        ensureWarmPrefixStore(minimumByteLimit: data.count + (256 << 20))
        prefixCacheWarmStore?.store(name: filename, blob: data, slot: nil, rootHash: nil, history: history, isSharedBase: true)
        return (history.map(Int.init), data.count)
    }

    /// Unmounts all pinned shared-base prefixes from the warm prefix store.
    public func unmountSharedBasePrefixes() {
        prefixCacheWarmStore?.removeSharedBaseEntries()
    }

    /// Makes room in the cold tier: the oldest saved prefixes go first when the disk is at its limit.
    static func makeRoom(in dir: URL, for bytes: Int, limit: Int) {
        QWPrefixColdStore.makeRoom(in: dir, for: bytes, limit: limit, filePrefix: "fn_entry_", pathExtension: "qwcache")
    }
}
