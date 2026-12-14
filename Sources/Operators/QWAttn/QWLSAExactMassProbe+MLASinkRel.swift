// QWLSAExactMassProbe+MLASinkRel.swift — Exact-vs-ULSA softmax mass retention probes
// for Decoupled-RoPE MLA-DSA (`GigaChat4`) and Sink-Rel (`Inkling-2`) decode.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWKV

extension QWLSAExactMassProbe {
    private static func readMLACLatentHalf(
        poolBase: UnsafeRawPointer,
        pageID: Int,
        pageOff: Int,
        halfRank: Int,
        mode: QWKVMode,
        into dst: inout [Float],
        dstOffset: Int
    ) {
        switch mode {
        case .f16:
            let p = poolBase.assumingMemoryBound(to: Float16.self).advanced(by: (pageID * 256 + pageOff) * halfRank)
            for c in 0..<halfRank { dst[dstOffset + c] = Float(p[c]) }
        case .q8:
            let dataBytes = 256 * halfRank
            let pageBytes = dataBytes + 512
            let base = poolBase.advanced(by: pageID * pageBytes)
            let sc = Float(base.advanced(by: dataBytes + pageOff * 2).assumingMemoryBound(to: Float16.self).pointee)
            let q = base.advanced(by: pageOff * halfRank).assumingMemoryBound(to: Int8.self)
            for c in 0..<halfRank { dst[dstOffset + c] = Float(q[c]) * sc }
        case .q4:
            let groups = max(1, halfRank / 128)
            let dataBytes = 128 * halfRank
            let pageBytes = dataBytes + 256 * groups * 4
            let base = poolBase.advanced(by: pageID * pageBytes)
            let sm = base.advanced(by: dataBytes).assumingMemoryBound(to: Float16.self)
                .advanced(by: pageOff * groups * 2)
            let q = base.advanced(by: pageOff * (halfRank / 2)).assumingMemoryBound(to: UInt8.self)
            for g in 0..<groups {
                let sc = Float(sm[g * 2])
                let mn = Float(sm[g * 2 + 1])
                let c0 = g * 128
                let c1 = min(halfRank, c0 + 128)
                var c = c0
                while c < c1 {
                    let b = q[c >> 1]
                    dst[dstOffset + c] = Float(b & 0x0F) * sc + mn
                    if c + 1 < c1 { dst[dstOffset + c + 1] = Float(b >> 4) * sc + mn }
                    c += 2
                }
            }
        }
    }

    /// Probes exact vs MLA-DSA+e-means softmax mass retention (`GigaChat4`).
    public static func probeMLADSA(
        layerIndex: Int,
        pos: Int,
        qHeads: Int,
        kvLoraRank: Int,
        ropeDim: Int,
        softmaxScale: Float,
        qRopeOffset: Int,
        qAbs: QWTensorValue,
        mlaQFull: QWTensorValue,
        kView: QWKVLayerView,
        vView: QWKVLayerView,
        kPeCache: QWTensorValue,
        blockList: QWTensorValue,
        slots: Int
    ) {
        let totalKeys = pos + 1
        let activeSlots = min(totalKeys, slots)
        let (mask, selKeys) = buildSelectedMaskFromBlocks(
            blockList: blockList, blockCount: activeSlots, blockSize: 1,
            totalKeys: totalKeys, includeTailStart: totalKeys
        )
        var qAbsHost = [Float](repeating: 0, count: qHeads * kvLoraRank)
        let qaPtr = qAbs.region.pointer.advanced(by: qAbs.offset).assumingMemoryBound(to: Float16.self)
        withExtendedLifetime(qAbs.region.buffer) {
            for i in 0..<(qHeads * kvLoraRank) { qAbsHost[i] = Float(qaPtr[i]) * softmaxScale }
        }
        var qRopeHost = [Float](repeating: 0, count: qHeads * ropeDim)
        let qrPtr = mlaQFull.region.pointer.advanced(by: mlaQFull.offset)
            .assumingMemoryBound(to: Float16.self).advanced(by: qRopeOffset)
        withExtendedLifetime(mlaQFull.region.buffer) {
            for i in 0..<(qHeads * ropeDim) { qRopeHost[i] = Float(qrPtr[i]) * softmaxScale }
        }
        let nPages = (totalKeys + 255) / 256
        var kTab = [Int32](repeating: 0, count: nPages)
        var vTab = [Int32](repeating: 0, count: nPages)
        let ktP = kView.table.region.pointer.advanced(by: kView.table.offset).assumingMemoryBound(to: Int32.self)
        let vtP = vView.table.region.pointer.advanced(by: vView.table.offset).assumingMemoryBound(to: Int32.self)
        withExtendedLifetime((kView.table.region.buffer, vView.table.region.buffer)) {
            for i in 0..<nPages { kTab[i] = ktP[i]; vTab[i] = vtP[i] }
        }
        let halfRank = kvLoraRank / 2
        let shards = min(16, max(1, totalKeys / 4096))
        let chunk = (totalKeys + shards - 1) / shards
        let mergedBox = MergedAccBox(heads: qHeads)
        let qAbsSnap = qAbsHost
        let qRopeSnap = qRopeHost
        let kTabSnap = kTab
        let vTabSnap = vTab
        let kPoolPtr = UncheckedRawPtr(raw: kView.pool.pointer)
        let vPoolPtr = UncheckedRawPtr(raw: vView.pool.pointer)
        let kPeRaw = UncheckedRawPtr(raw: kPeCache.region.pointer.advanced(by: kPeCache.offset))
        let mode = kView.mode
        withExtendedLifetime((kView.pool.buffer, vView.pool.buffer, kPeCache.region.buffer)) {
            DispatchQueue.concurrentPerform(iterations: shards) { s in
                let lo = s * chunk
                let hi = min(totalKeys, lo + chunk)
                guard lo < hi else { return }
                var local = [OnlineHeadAccumulator](repeating: OnlineHeadAccumulator(), count: qHeads)
                var cVec = [Float](repeating: 0, count: kvLoraRank)
                var peVec = [Float](repeating: 0, count: ropeDim)
                let kPePtr = kPeRaw.raw.assumingMemoryBound(to: Float16.self)
                for j in lo..<hi {
                    let isSel = mask[j] != 0
                    let pSlot = j >> 8
                    let pOff = j & 255
                    readMLACLatentHalf(poolBase: kPoolPtr.raw, pageID: Int(kTabSnap[pSlot]), pageOff: pOff,
                                       halfRank: halfRank, mode: mode, into: &cVec, dstOffset: 0)
                    readMLACLatentHalf(poolBase: vPoolPtr.raw, pageID: Int(vTabSnap[pSlot]), pageOff: pOff,
                                       halfRank: halfRank, mode: mode, into: &cVec, dstOffset: halfRank)
                    if ropeDim > 0 {
                        let kp = kPePtr.advanced(by: j * ropeDim)
                        for r in 0..<ropeDim { peVec[r] = Float(kp[r]) }
                    }
                    for h in 0..<qHeads {
                        let qaOff = h * kvLoraRank
                        var dot: Float = 0
                        for c in 0..<kvLoraRank { dot += qAbsSnap[qaOff + c] * cVec[c] }
                        if ropeDim > 0 {
                            let qrOff = h * ropeDim
                            for r in 0..<ropeDim { dot += qRopeSnap[qrOff + r] * peVec[r] }
                        }
                        local[h].add(score: dot, selected: isSel)
                    }
                }
                mergedBox.merge(local)
            }
        }
        let metrics = mergedBox.snapshot().map { $0.finalize() }
        emit(aggregate(arch: "mla-dsa", layerIndex: layerIndex, pos: pos, nKeys: totalKeys, selectedKeys: selKeys, heads: metrics))
    }

    private static func readSinkRelKey(
        kCache: UnsafeRawPointer,
        kMeta: UnsafeRawPointer,
        rowHead: Int,
        headDim: Int,
        kvMode: QWKVMode,
        into dst: inout [Float]
    ) {
        switch kvMode {
        case .f16:
            let p = kCache.assumingMemoryBound(to: Float16.self).advanced(by: rowHead * headDim)
            for d in 0..<headDim { dst[d] = Float(p[d]) }
        case .q8:
            let sc = Float(kMeta.assumingMemoryBound(to: Float16.self)[rowHead])
            let p = kCache.assumingMemoryBound(to: Int8.self).advanced(by: rowHead * headDim)
            for d in 0..<headDim { dst[d] = Float(p[d]) * sc }
        case .q4:
            let sm = kMeta.assumingMemoryBound(to: Float16.self).advanced(by: rowHead * 2)
            let sc = Float(sm[0])
            let mn = Float(sm[1])
            let p = kCache.assumingMemoryBound(to: UInt8.self).advanced(by: rowHead * (headDim / 2))
            var d = 0
            while d < headDim {
                let b = p[d >> 1]
                dst[d] = Float(b & 0x0F) * sc + mn
                dst[d + 1] = Float(b >> 4) * sc + mn
                d += 2
            }
        }
    }

    /// Probes exact vs ULSA MH-Direct softmax mass retention on Sink-Rel decode (`Inkling-2`).
    public static func probeSinkRel(
        layerIndex: Int,
        pos: Int,
        config: QWSinkRelConfig,
        q: QWTensorValue,
        r: QWTensorValue?,
        relProj: QWTensorValue?,
        sink: QWTensorValue?,
        kv: QWSinkRelKVCache,
        blockList: QWTensorValue,
        blockCount: QWTensorValue
    ) {
        let totalKeys = pos + 1
        let completeBlocks = totalKeys / 4
        let rawCount = blockCount.region.pointer.advanced(by: blockCount.offset)
            .assumingMemoryBound(to: UInt32.self).pointee
        let uCount = min(Int(rawCount), completeBlocks)
        let (mask, selKeys) = buildSelectedMaskFromBlocks(
            blockList: blockList, blockCount: uCount, blockSize: 4,
            totalKeys: totalKeys, includeTailStart: completeBlocks * 4
        )
        let nH = config.nH, nKV = config.nKV, headDim = config.headDim
        let gqa = max(1, nH / max(1, nKV))
        let scale = 1.0 / Float(headDim).squareRoot()
        var qHost = [Float](repeating: 0, count: nH * headDim)
        let qPtr = q.region.pointer.advanced(by: q.offset).assumingMemoryBound(to: UInt16.self)
        withExtendedLifetime(q.region.buffer) {
            for i in 0..<(nH * headDim) { qHost[i] = bf16ToFloat(qPtr[i]) * scale }
        }
        var sinkHost = [Float?](repeating: nil, count: nH)
        if config.hasSink, let sink {
            let sPtr = sink.region.pointer.advanced(by: sink.offset).assumingMemoryBound(to: UInt16.self)
            withExtendedLifetime(sink.region.buffer) {
                for h in 0..<nH { sinkHost[h] = bf16ToFloat(sPtr[h]) }
            }
        }
        var relBiasHost = [Float]()
        let relExt = (config.hasRelBias && config.dRel > 0 && config.relExtent > 0 && r != nil && relProj != nil)
            ? config.relExtent : 0
        if relExt > 0, let r, let relProj {
            relBiasHost = [Float](repeating: 0, count: nH * relExt)
            let dRel = config.dRel
            let rPtr = r.region.pointer.advanced(by: r.offset).assumingMemoryBound(to: UInt16.self)
            let rpPtr = relProj.region.pointer.advanced(by: relProj.offset).assumingMemoryBound(to: UInt16.self)
            withExtendedLifetime((r.region.buffer, relProj.region.buffer)) {
                var rVals = [Float](repeating: 0, count: nH * dRel)
                for i in 0..<(nH * dRel) { rVals[i] = bf16ToFloat(rPtr[i]) }
                for dr in 0..<dRel {
                    let rowBase = dr * relExt
                    for dist in 0..<relExt {
                        let w = bf16ToFloat(rpPtr[rowBase + dist])
                        for h in 0..<nH {
                            relBiasHost[h * relExt + dist] += rVals[h * dRel + dr] * w
                        }
                    }
                }
            }
        }
        let shards = min(16, max(1, totalKeys / 4096))
        let chunk = (totalKeys + shards - 1) / shards
        let mergedBox = MergedAccBox(heads: nH)
        let qSnap = qHost
        let relSnap = relBiasHost
        let kPtr = UncheckedRawPtr(raw: kv.kCache.pointer)
        let mPtr = UncheckedRawPtr(raw: kv.kMeta?.pointer ?? kv.kCache.pointer)
        let mode = config.kvMode
        withExtendedLifetime((kv.kCache.buffer, kv.kMeta?.buffer)) {
            DispatchQueue.concurrentPerform(iterations: shards) { s in
                let lo = s * chunk
                let hi = min(totalKeys, lo + chunk)
                guard lo < hi else { return }
                var local = [OnlineHeadAccumulator](repeating: OnlineHeadAccumulator(), count: nH)
                var kVec = [Float](repeating: 0, count: headDim)
                for j in lo..<hi {
                    let isSel = mask[j] != 0
                    let dist = pos - j
                    for kvh in 0..<nKV {
                        readSinkRelKey(
                            kCache: kPtr.raw, kMeta: mPtr.raw, rowHead: j * nKV + kvh,
                            headDim: headDim, kvMode: mode, into: &kVec
                        )
                        let h0 = kvh * gqa
                        for g in 0..<gqa {
                            let h = h0 + g
                            let qOff = h * headDim
                            var dot: Float = 0
                            for d in 0..<headDim { dot += qSnap[qOff + d] * kVec[d] }
                            if dist < relExt { dot += relSnap[h * relExt + dist] }
                            local[h].add(score: dot, selected: isSel)
                        }
                    }
                }
                mergedBox.merge(local)
            }
        }
        let finalAccs = mergedBox.snapshot()
        let metrics = (0..<nH).map { finalAccs[$0].finalize(sinkLogit: sinkHost[$0]) }
        emit(aggregate(arch: "sink-rel", layerIndex: layerIndex, pos: pos, nKeys: totalKeys, selectedKeys: selKeys, heads: metrics))
    }
}
