// FNPrefixCache+DeferredSave.swift — Two-phase prefix cache serialization that captures
// mutable pre-decode state at T0 and defers immutable KV copying until post-response finish.

import Foundation
import QWAlloc
import QWAttn
import QWCore
import QWGEMM
import QWHyperPLE

struct FNDeferredPrefixSave {
    let filename: String
    let hasMTP: Bool
    let hasDFlash: Bool
    let effectiveMarker: String?
    let fitsWarm: Bool
    let fitsCold: Bool
    let fullTotalBytes: Int
    let totalBytes: Int
    let kvOnlyBytes: Int
    let layerOffsets: [Int]
    let mtpOffset: Int
    let history: [Int64]
    let cacheDir: URL?
    let headerAndBoundaryBlob: Data
    let layerMutableBlobs: [Data]
    let layerLastPoolBlocks: [Data?]
    let layerPolarRmsTails: [Data?]
    let layerPolarTrailingIdxK: [Data?]
    let dflashBlob: Data
}

extension QWHyperStreamRuntime {
    static let deferredPrefixSaveKVThresholdBytes = 32 << 20

    static func splitPooledBytesForDeferredSave(
        tokenCount N: Int,
        poolBlockStride: Int,
        pooledBufferBytes: Int
    ) -> (fullBytes: Int, tailBytes: Int) {
        guard N > 0, poolBlockStride > 0, pooledBufferBytes > 0 else { return (0, 0) }
        let totalPoolBytes = min(pooledBufferBytes, poolBlockStride * ((N + 3) / 4))
        guard N % 4 != 0 else { return (totalPoolBytes, 0) }
        let fullBytes = min(totalPoolBytes, poolBlockStride * (N / 4))
        return (fullBytes, max(0, totalPoolBytes - fullBytes))
    }

    func captureDeferredPrefixSave(
        history: [Int64], lastChunkRows: Int, useSpec: Bool,
        lastArgmax: Int, mtpDraft: Int, cacheDir: URL?, forceDefer: Bool = false
    ) -> FNDeferredPrefixSave? {
        let N = history.count
        guard N > 0 else { return nil }
        guard mtp == nil, currentPartitionSlot == 0, currentPartitionTotalSlots == 1 else {
            savePrefixCache(history: history, lastChunkRows: lastChunkRows, useSpec: useSpec,
                            lastArgmax: lastArgmax, mtpDraft: mtpDraft, cacheDir: cacheDir)
            return nil
        }
        materializeDeferredGDNStates()
        guard prefixCacheSSDByteLimit > 0 || prefixCacheWarmStore != nil else { return nil }
        guard N >= 128 || forceDefer else { return nil }
        guard let plan = measurePrefixSavePlan(
            history: history, useSpec: useSpec, cacheDir: cacheDir,
            isSharedBase: false, isIntermediate: false, hasFullDescendantCapacity: true,
            skipLogits: false, forceRecurrentOnly: false, customOutputFileURL: nil
        ) else { return nil }
        if !plan.fitsWarm && !plan.fitsCold {
            if let warm = prefixCacheWarmStore, warm.isEnabled {
                onCacheSkippedOversize?(N, plan.fullTotalBytes, warm.byteLimit, .warmRAM)
            } else if prefixCacheSSDByteLimit > 0 {
                onCacheSkippedOversize?(N, plan.fullTotalBytes, prefixCacheSSDByteLimit, .coldSSD)
            }
            return nil
        }
        if !forceDefer && (plan.isRecurrentOnly || plan.kvOnlyBytes <= Self.deferredPrefixSaveKVThresholdBytes) {
            savePrefixCache(history: history, lastChunkRows: lastChunkRows, useSpec: useSpec,
                            lastArgmax: lastArgmax, mtpDraft: mtpDraft, cacheDir: cacheDir)
            return nil
        }
        let baseBytes = MemoryLayout<FNPrefixHeader>.size + N * MemoryLayout<Int64>.size
            + (vocab + width + hidden + hc) * MemoryLayout<Float>.size
        var hdrBlob = Data(count: baseBytes)
        let (layerMutableBlobs, layerLastPoolBlocks, layerPolarRmsTails, layerPolarTrailingIdxK) =
            withExtendedLifetime((arena, prefillArena)) {
                hdrBlob.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
                    guard let dst = raw.baseAddress else { return }
                    writeHeaderAndBoundary(
                        to: dst, plan: plan, history: history, lastChunkRows: lastChunkRows,
                        lastArgmax: lastArgmax, mtpDraft: mtpDraft, isIntermediate: false, skipLogits: false
                    )
                }
                return captureMutableLayerSlices(tokenCount: N)
            }
        var dflashBlob = Data()
        if plan.hasDFlash, let dflash = self.dflash, let marker = dflashPrefixMarker {
            let dBytes = FNGPUDFlash.prefixPayloadBytes(config: dflash.config, tokenCount: N)
            dflashBlob = Data(count: dBytes)
            dflashBlob.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
                guard let dst = raw.baseAddress else { return }
                var off = 0
                FNGPUDFlash.appendPrefixPayload(to: dst, at: &off, dflash: dflash, marker: marker, tokenCount: N)
            }
        }
        return FNDeferredPrefixSave(
            filename: plan.filename, hasMTP: plan.hasMTP, hasDFlash: plan.hasDFlash,
            effectiveMarker: plan.effectiveMarker, fitsWarm: plan.fitsWarm, fitsCold: plan.fitsCold,
            fullTotalBytes: plan.fullTotalBytes, totalBytes: plan.totalBytes, kvOnlyBytes: plan.kvOnlyBytes,
            layerOffsets: plan.layerOffsets, mtpOffset: plan.mtpOffset, history: history,
            cacheDir: cacheDir, headerAndBoundaryBlob: hdrBlob,
            layerMutableBlobs: layerMutableBlobs, layerLastPoolBlocks: layerLastPoolBlocks,
            layerPolarRmsTails: layerPolarRmsTails, layerPolarTrailingIdxK: layerPolarTrailingIdxK,
            dflashBlob: dflashBlob
        )
    }

    private func captureMutableLayerSlices(tokenCount N: Int) -> ([Data], [Data?], [Data?], [Data?]) {
        var mutableBlobs: [Data] = []
        var tailBlocks: [Data?] = []
        var rmsTails: [Data?] = []
        var trailingIdx: [Data?] = []
        mutableBlobs.reserveCapacity(layerRecords.count)
        tailBlocks.reserveCapacity(layerRecords.count)
        rmsTails.reserveCapacity(layerRecords.count)
        trailingIdx.reserveCapacity(layerRecords.count)
        for rec in layerRecords {
            var chunks: [(UnsafeRawPointer, Int)] = []
            var total = 0
            if let g = rec.gdn {
                let s = g.states[g.stateParity & QWFourSlotRollbackRing.ringMask]
                let cs = g.convState[g.convParity & QWFourSlotRollbackRing.ringMask]
                chunks.append((UnsafeRawPointer(arena.cpuPointer(of: s)), s.bytes))
                chunks.append((UnsafeRawPointer(arena.cpuPointer(of: cs)), cs.bytes))
                total += s.bytes + cs.bytes
            }
            if let p = rec.weights.ple {
                let h = p.history[p.parity & QWFourSlotRollbackRing.ringMask]
                chunks.append((UnsafeRawPointer(arena.cpuPointer(of: h)), h.bytes))
                total += h.bytes
            }
            var mData = Data(count: total)
            mData.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
                guard let dst = raw.baseAddress else { return }
                var off = 0
                for (src, count) in chunks where count > 0 {
                    dst.advanced(by: off).copyMemory(from: src, byteCount: count)
                    off += count
                }
            }
            mutableBlobs.append(mData)
            if let a = rec.attnState, FNAttnKVLayout(a).isMZFPolar {
                let L = FNAttnKVLayout(a)
                let nib = L.polarNibbleBytes
                let fullBlocks = N / 4
                if N > 0 && N % 4 != 0 && (fullBlocks + 1) * nib <= L.polarRmsByteOff {
                    let poolBase = UnsafeRawPointer(arena.cpuPointer(of: a.pooled))
                    var nibData = Data(count: nib)
                    nibData.withUnsafeMutableBytes { (r: UnsafeMutableRawBufferPointer) in
                        r.baseAddress?.copyMemory(from: poolBase.advanced(by: fullBlocks * nib), byteCount: nib)
                    }
                    var rms = Data(count: 2)
                    rms.withUnsafeMutableBytes { (r: UnsafeMutableRawBufferPointer) in
                        r.baseAddress?.copyMemory(from: poolBase.advanced(by: L.polarRmsByteOff + fullBlocks * 2), byteCount: 2)
                    }
                    tailBlocks.append(nibData)
                    rmsTails.append(rms)
                } else {
                    tailBlocks.append(nil)
                    rmsTails.append(nil)
                }
                trailingIdx.append(a.captureTrailingIndexKRows(arena: arena, tokenCount: N))
            } else {
                tailBlocks.append(capturePartialLastPoolBlock(rec: rec, tokenCount: N))
                rmsTails.append(nil)
                trailingIdx.append(nil)
            }
        }
        return (mutableBlobs, tailBlocks, rmsTails, trailingIdx)
    }

    private func capturePartialLastPoolBlock(rec: LayerRecord, tokenCount N: Int) -> Data? {
        guard let a = rec.attnState else { return nil }
        let L = FNAttnKVLayout(a)
        let split = Self.splitPooledBytesForDeferredSave(
            tokenCount: N, poolBlockStride: L.poolBlockStride, pooledBufferBytes: L.pooledBufferBytes
        )
        guard split.tailBytes > 0 else { return nil }
        var tb = Data(count: split.tailBytes)
        let src = UnsafeRawPointer(arena.cpuPointer(of: a.pooled).advanced(by: split.fullBytes))
        tb.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            raw.baseAddress?.copyMemory(from: src, byteCount: split.tailBytes)
        }
        return tb
    }

    func assembleDeferredPrefixBlob(snap: FNDeferredPrefixSave) -> Data {
        let N = snap.history.count
        var out = Data(count: snap.totalBytes)
        let isPolarByLayer: [Bool] = layerRecords.map { rec in
            rec.attnState.map { FNAttnKVLayout($0).isMZFPolar } ?? false
        }
        let polarFullRmsChunks: [(addr: Int, bytes: Int)] = layerRecords.map { rec in
            guard let a = rec.attnState else { return (0, 0) }
            let L = FNAttnKVLayout(a)
            guard L.isMZFPolar else { return (0, 0) }
            let fullBlocks = min(max(1, L.polarRmsByteOff / max(1, L.polarNibbleBytes)), N / 4)
            guard fullBlocks > 0 else { return (0, 0) }
            return (Int(bitPattern: arena.cpuPointer(of: a.pooled).advanced(by: L.polarRmsByteOff)), fullBlocks * 2)
        }
        let kvLayerChunks: [[(addr: Int, bytes: Int)]] = layerRecords.map { rec in
            guard let a = rec.attnState else { return [] }
            let L = FNAttnKVLayout(a)
            let kvBytes = L.kvRowStride * N, metaBytes = L.metaRowStride * N
            var chunks: [(addr: Int, bytes: Int)] = [
                (Int(bitPattern: arena.cpuPointer(of: a.k)), kvBytes),
                (Int(bitPattern: arena.cpuPointer(of: a.v)), kvBytes)
            ]
            if metaBytes > 0 {
                chunks.append((Int(bitPattern: arena.cpuPointer(of: a.kMeta)), metaBytes))
                chunks.append((Int(bitPattern: arena.cpuPointer(of: a.vMeta)), metaBytes))
            }
            if L.isMZFPolar {
                let nib = L.polarNibbleBytes
                let fullBlocks = min(max(1, L.polarRmsByteOff / max(1, nib)), N / 4)
                if fullBlocks > 0 {
                    chunks.append((Int(bitPattern: arena.cpuPointer(of: a.pooled)), fullBlocks * nib))
                }
            } else {
                let idxBytes = L.idxRowStride * N
                let fullPoolBytes = Self.splitPooledBytesForDeferredSave(
                    tokenCount: N, poolBlockStride: L.poolBlockStride, pooledBufferBytes: L.pooledBufferBytes
                ).fullBytes
                if idxBytes > 0 { chunks.append((Int(bitPattern: arena.cpuPointer(of: a.indexK)), idxBytes)) }
                if fullPoolBytes > 0 { chunks.append((Int(bitPattern: arena.cpuPointer(of: a.pooled)), fullPoolBytes)) }
            }
            return chunks
        }
        withExtendedLifetime(arena) {
            out.withUnsafeMutableBytes { (rawOut: UnsafeMutableRawBufferPointer) in
                guard let dstBase = rawOut.baseAddress else { return }
                snap.headerAndBoundaryBlob.withUnsafeBytes { (rawHdr: UnsafeRawBufferPointer) in
                    if let src = rawHdr.baseAddress, rawHdr.count > 0 {
                        dstBase.copyMemory(from: src, byteCount: rawHdr.count)
                    }
                }
                let dstAddr = Int(bitPattern: dstBase), offsets = snap.layerOffsets
                let mBlobs = snap.layerMutableBlobs, tailBlocks = snap.layerLastPoolBlocks
                let rmsTails = snap.layerPolarRmsTails, trailingIdx = snap.layerPolarTrailingIdxK
                DispatchQueue.concurrentPerform(iterations: kvLayerChunks.count) { idx in
                    var off = offsets[idx]
                    let basePtr = UnsafeMutableRawPointer(bitPattern: dstAddr)!
                    mBlobs[idx].withUnsafeBytes { (rawM: UnsafeRawBufferPointer) in
                        if let src = rawM.baseAddress, rawM.count > 0 {
                            basePtr.advanced(by: off).copyMemory(from: src, byteCount: rawM.count)
                            off += rawM.count
                        }
                    }
                    for (srcAddr, count) in kvLayerChunks[idx] where count > 0 {
                        basePtr.advanced(by: off).copyMemory(from: UnsafeRawPointer(bitPattern: srcAddr)!, byteCount: count)
                        off += count
                    }
                    if let tb = tailBlocks[idx], !tb.isEmpty {
                        tb.withUnsafeBytes { (rawT: UnsafeRawBufferPointer) in
                            if let src = rawT.baseAddress, rawT.count > 0 {
                                basePtr.advanced(by: off).copyMemory(from: src, byteCount: rawT.count)
                                off += rawT.count
                            }
                        }
                    }
                    if isPolarByLayer[idx] {
                        let fullRms = polarFullRmsChunks[idx]
                        if fullRms.bytes > 0 {
                            basePtr.advanced(by: off).copyMemory(
                                from: UnsafeRawPointer(bitPattern: fullRms.addr)!, byteCount: fullRms.bytes)
                            off += fullRms.bytes
                        }
                        if let rt = rmsTails[idx], !rt.isEmpty {
                            rt.withUnsafeBytes { (rawR: UnsafeRawBufferPointer) in
                                if let src = rawR.baseAddress, rawR.count > 0 {
                                    basePtr.advanced(by: off).copyMemory(from: src, byteCount: rawR.count)
                                    off += rawR.count
                                }
                            }
                        }
                        if let ti = trailingIdx[idx], !ti.isEmpty {
                            ti.withUnsafeBytes { (rawI: UnsafeRawBufferPointer) in
                                if let src = rawI.baseAddress, rawI.count > 0 {
                                    basePtr.advanced(by: off).copyMemory(from: src, byteCount: rawI.count)
                                }
                            }
                        }
                    }
                }
                if !snap.dflashBlob.isEmpty {
                    snap.dflashBlob.withUnsafeBytes { (rawD: UnsafeRawBufferPointer) in
                        if let src = rawD.baseAddress, rawD.count > 0 {
                            dstBase.advanced(by: snap.mtpOffset).copyMemory(from: src, byteCount: rawD.count)
                        }
                    }
                }
            }
        }
        return out
    }

    public func finalizeDeferredPrefixSave(_ session: inout FNGPUSessionData) {
        guard let snap = session.deferredPrefixSave else { return }
        session.deferredPrefixSave = nil
        guard currentPartitionSlot == 0, currentPartitionTotalSlots == 1 else { return }
        guard existingEntryAllowsUpgrade(
            filename: snap.filename, cacheDir: snap.cacheDir,
            incomingRecurrentOnly: false, incomingSkipLogits: false, incomingBytes: snap.totalBytes
        ) else { return }
        if prefixCacheSSDByteLimit > 0, let cacheDir = snap.cacheDir {
            try? FileManager.default.createDirectory(
                at: cacheDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]
            )
        }
        let plan = FNPrefixSavePlan(
            filename: snap.filename, hasMTP: snap.hasMTP, hasDFlash: snap.hasDFlash,
            effectiveMarker: snap.effectiveMarker, isRecurrentOnly: false, preferRecurrent: false,
            fitsWarm: snap.fitsWarm, fitsCold: snap.fitsCold, fullTotalBytes: snap.fullTotalBytes,
            totalBytes: snap.totalBytes, kvOnlyBytes: snap.kvOnlyBytes,
            layerOffsets: snap.layerOffsets, mtpOffset: snap.mtpOffset
        )
        let rootHash = FNPrefixWarmStore.rootHash(
            history: snap.history, kvMode: kvMode, hasMTP: plan.hasMTP, dflashMarker: plan.effectiveMarker
        )
        var resolvedSlot: Int? = nil
        if plan.fitsWarm, let warm = prefixCacheWarmStore {
            let slot = warm.resolveSlot(rootHash: rootHash, history: snap.history, kvMode: kvMode,
                                        hasMTP: plan.hasMTP, dflashMarker: plan.effectiveMarker)
            resolvedSlot = slot
            warm.prepareSlotForStore(slot: slot, rootHash: rootHash, history: snap.history,
                                     incomingBytes: plan.totalBytes, kvMode: kvMode,
                                     hasMTP: plan.hasMTP, dflashMarker: plan.effectiveMarker)
        }
        let out = assembleDeferredPrefixBlob(snap: snap)
        try? commitPrefixBlobToTiers(
            out: out, plan: plan, history: snap.history, rootHash: rootHash, resolvedSlot: resolvedSlot,
            cacheDir: snap.cacheDir, isSharedBase: false, isIntermediate: false, customOutputFileURL: nil
        )
    }
}
