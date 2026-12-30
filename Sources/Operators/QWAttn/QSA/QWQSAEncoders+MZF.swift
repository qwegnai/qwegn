// QWQSAEncoders+MZF.swift — MZF-QSA state-aware prep, Split-SoA Polar-LM4 key pooling,
// Multi-Query Apple10 NAX Polar-LM4 scoring, and Separate-K/V GQA-FMSA-2 multipole encoders.

import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL

extension QWQSAEncoders {
    internal struct QSAMZFIndexPrepParams {
        var T: UInt32
        var pos0: UInt32
        var rowStride: UInt32
        var iqOff: UInt32
        var ikOff: UInt32
        var idxKRingMask: UInt32
    }

    internal struct QSAMZFIndexPoolParams {
        var startBlock: UInt32
        var numBlocks: UInt32
        var compress: UInt32
        var idxKRingMask: UInt32
        var polarRmsByteOff: UInt32
    }

    internal struct QSAMZFScoreParams {
        var T: UInt32
        var topK: UInt32
        var pos0: UInt32
        var scoreStride: UInt32
        var polarRmsByteOff: UInt32
    }

    internal struct QSAMZFMultipoleBuildParams {
        var startPage: UInt32
        var numPages: UInt32
        var nkv: UInt32
        var kvMode: UInt32
    }

    internal struct QSAMZFFMSABlendParams {
        var T: UInt32
        var pos0: UInt32
        var nh: UInt32
        var nkv: UInt32
        var splits: UInt32
        var blockTopK: UInt32
        var listStride: UInt32
        var hasOut16: UInt32
    }

    private static func kvModeCode(_ mode: FNKVStorageMode) -> UInt32 {
        switch mode {
        case .f32: return 0
        case .f16: return 1
        case .q8:  return 2
        case .q4:  return 3
        }
    }

    /// State-aware attention prep handling both linear `indexK` and `MZF-QSA` power-of-two `indexK` ring writes.
    public static func encodeStateAttnPrepF32(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        state c: QWQSACacheState,
        src: QWTensorValue,
        qNorm: QWTensorValue,
        kNorm: QWTensorValue,
        cos: QWTensorValue,
        sin: QWTensorValue,
        q: QWTensorValue,
        k: QWTensorValue,
        v: QWTensorValue,
        gate: QWTensorValue,
        rows: Int,
        pos0: Int,
        heads: Int,
        kvHeads: Int,
        rowStride: Int,
        writeIdxK: Bool,
        rawIkOff: Int,
        kMeta: QWTensorValue?,
        vMeta: QWTensorValue?
    ) throws {
        if !writeIdxK || !c.hasIndexCache || rawIkOff <= 0 {
            try encodeAttnPrepF32(
                enc, hal: hal, src: src, qNorm: qNorm, kNorm: kNorm, cos: cos, sin: sin,
                q: q, k: k, v: v, gate: gate, rows: rows, heads: heads, kvHeads: kvHeads,
                rowStride: rowStride, idxK: nil, ikOff: 0, kvMode: c.kvMode, kMeta: kMeta, vMeta: vMeta
            )
            return
        }
        if c.indexKRingMask == 0xFFFF_FFFF {
            let idxD = max(1, c.indexHeadDim)
            let idxView = c.indexK.slice(byteOffset: pos0 * idxD * 2, count: rows * idxD, dtype: .f16)
            try encodeAttnPrepF32(
                enc, hal: hal, src: src, qNorm: qNorm, kNorm: kNorm, cos: cos, sin: sin,
                q: q, k: k, v: v, gate: gate, rows: rows, heads: heads, kvHeads: kvHeads,
                rowStride: rowStride, idxK: idxView, ikOff: rawIkOff, kvMode: c.kvMode, kMeta: kMeta, vMeta: vMeta
            )
        } else {
            let packedOff = c.packedAttnPrepIkOff(rawIkOff: rawIkOff, pos0: pos0)
            try encodeAttnPrepF32(
                enc, hal: hal, src: src, qNorm: qNorm, kNorm: kNorm, cos: cos, sin: sin,
                q: q, k: k, v: v, gate: gate, rows: rows, heads: heads, kvHeads: kvHeads,
                rowStride: rowStride, idxK: c.indexK, ikOff: packedOff, kvMode: c.kvMode, kMeta: kMeta, vMeta: vMeta
            )
        }
    }

    /// State-aware QSA `index_prep`: dispatches ring-indexed + FWHT32 `qwg_qsa_mzf_index_prep` when `MZF-QSA` is active.
    public static func encodeStateIndexPrep(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        state c: QWQSACacheState,
        src: QWTensorValue,
        iqNorm: QWTensorValue,
        cos: QWTensorValue,
        sin: QWTensorValue,
        idxQ: QWTensorValue,
        rows: Int,
        pos0: Int,
        rowStride: Int,
        iqOff: Int,
        ikOff: Int
    ) throws {
        if !c.mzfMode.usesPolarSidecars {
            let idxD = hal.geometry.indexerHeadDim > 0 ? hal.geometry.indexerHeadDim : 128
            let idxView = c.indexK.slice(byteOffset: pos0 * idxD * 2, count: rows * idxD, dtype: .f16)
            try encodeIndexPrep(
                enc, hal: hal, src: src, iqNorm: iqNorm, cos: cos, sin: sin,
                idxQ: idxQ, idxK: idxView, rows: rows, rowStride: rowStride, iqOff: iqOff, ikOff: ikOff
            )
            return
        }
        let idxH = hal.geometry.indexerHeads > 0 ? hal.geometry.indexerHeads : 4
        let idxD = hal.geometry.indexerHeadDim > 0 ? hal.geometry.indexerHeadDim : 128
        let pso = try hal.pipeline("qwg_qsa_mzf_index_prep")
        guard (idxD == 128 || idxD == 256),
              idxD <= pso.effectiveMaxThreadsPerThreadgroup(simulatedMax: hal.caps.threadsPerTG) else {
            throw QWQSAError.unsupportedGeometry("qsa_mzf_index_prep idxD=\(idxD) unsupported")
        }
        var prm = QSAMZFIndexPrepParams(
            T: UInt32(rows), pos0: UInt32(pos0), rowStride: UInt32(rowStride),
            iqOff: UInt32(iqOff), ikOff: UInt32(ikOff), idxKRingMask: c.indexKRingMask
        )
        enc.setComputePipelineState(pso)
        enc.bindTensors(src, iqNorm, cos, sin, idxQ, c.indexK, startIndex: 0)
        enc.setBytes(&prm, length: MemoryLayout<QSAMZFIndexPrepParams>.stride, index: 6)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: rows * (idxH + 1), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: idxD, height: 1, depth: 1),
            pipeline: pso, simulatedMax: hal.caps.threadsPerTG
        )
    }

    /// State-aware 4-token key pooling: dispatches `qwg_qsa_mzf_index_pool_lm4` (reading `cos/sin` directly at `b0 * compress`).
    public static func encodeStateIndexPool(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        state c: QWQSACacheState,
        ikNorm: QWTensorValue,
        startBlock b0: Int,
        blocks newBlocks: Int,
        compress: Int,
        rotaryDim: Int
    ) throws {
        guard newBlocks > 0 else { return }
        let idxD = hal.geometry.indexerHeadDim > 0 ? hal.geometry.indexerHeadDim : 128
        if !c.mzfMode.usesPolarSidecars {
            try encodeIndexPool(
                enc, hal: hal,
                idxK: c.indexK.slice(byteOffset: b0 * compress * idxD * 2, count: newBlocks * compress * idxD, dtype: .f16),
                ikNorm: ikNorm,
                bcos: c.bcos.slice(byteOffset: b0 * rotaryDim * 4, count: newBlocks * rotaryDim, dtype: .f32),
                bsin: c.bsin.slice(byteOffset: b0 * rotaryDim * 4, count: newBlocks * rotaryDim, dtype: .f32),
                pooled: c.pooled.slice(byteOffset: b0 * idxD * 2, count: newBlocks * idxD, dtype: .f16),
                blocks: newBlocks, compress: compress
            )
            return
        }
        let pso = try hal.pipeline("qwg_qsa_mzf_index_pool_lm4")
        guard (idxD == 128 || idxD == 256),
              idxD <= pso.effectiveMaxThreadsPerThreadgroup(simulatedMax: hal.caps.threadsPerTG) else {
            throw QWQSAError.unsupportedGeometry("qsa_mzf_index_pool_lm4 idxD=\(idxD) unsupported")
        }
        let ropeStart = b0 * compress * rotaryDim
        let ropeCount = newBlocks * compress * rotaryDim
        let cosBase = c.cos.slice(byteOffset: ropeStart * 4, count: ropeCount, dtype: .f32)
        let sinBase = c.sin.slice(byteOffset: ropeStart * 4, count: ropeCount, dtype: .f32)
        var prm = QSAMZFIndexPoolParams(
            startBlock: UInt32(b0),
            numBlocks: UInt32(newBlocks),
            compress: UInt32(compress),
            idxKRingMask: c.indexKRingMask,
            polarRmsByteOff: UInt32(c.pooledPolarRmsByteOff)
        )
        enc.setComputePipelineState(pso)
        enc.bindTensors(c.indexK, ikNorm, cosBase, sinBase, c.pooled, startIndex: 0)
        enc.setBytes(&prm, length: MemoryLayout<QSAMZFIndexPoolParams>.stride, index: 5)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: newBlocks, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: idxD, height: 1, depth: 1),
            pipeline: pso, simulatedMax: hal.caps.threadsPerTG
        )
    }

    /// Dispatches Multi-Query Apple10 NAX (`subRows >= 2`) or vector (`subRows < 2`) Polar-LM4 QSA Stage-1 block scoring.
    internal static func encodeMZFPolarQSAScores(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        qSlice: QWTensorValue,
        pooled: QWTensorValue,
        scores: QWTensorValue,
        subRows: Int,
        blockTopK: Int,
        subPos0: Int,
        subMaxBlocks: Int,
        polarRmsByteOff: Int,
        idxH: Int,
        idxD: Int
    ) throws {
        var prm = QSAMZFScoreParams(
            T: UInt32(subRows),
            topK: UInt32(blockTopK),
            pos0: UInt32(subPos0),
            scoreStride: UInt32(subMaxBlocks),
            polarRmsByteOff: UInt32(polarRmsByteOff)
        )
        let canNAX = hal.caps.isMetal4TensorCapable && (subRows >= 2 || idxH >= 16)
            && (idxD == 128 || idxD == 256) && (idxH == 4 || idxH % 16 == 0)
        if canNAX {
            let naxPSO = try hal.pipeline("qwg_qsa_mzf_scores_nax_lm4")
            let useTwoSG = (subRows <= 4 && idxH == 4 && idxD == 128)
            enc.setComputePipelineState(naxPSO)
            enc.bindTensors(qSlice, pooled, scores, startIndex: 0)
            enc.setBytes(&prm, length: MemoryLayout<QSAMZFScoreParams>.stride, index: 3)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: (subMaxBlocks + 63) / 64, height: (subRows + 7) / 8, depth: 1),
                threadsPerThreadgroup: MTLSize(width: useTwoSG ? 64 : 128, height: 1, depth: 1),
                pipeline: naxPSO, simulatedMax: hal.caps.threadsPerTG
            )
            return
        }
        if !hal.caps.isMetal4TensorCapable && hal.caps.supportsSimdgroupMMA && subRows >= 4
            && (idxD == 128 || idxD == 256) {
            let mmaPSO = try hal.pipeline("qwg_qsa_mzf_scores_mma_lm4")
            if mmaPSO.effectiveMaxThreadsPerThreadgroup(simulatedMax: hal.caps.threadsPerTG) >= 256 {
                enc.setComputePipelineState(mmaPSO)
                enc.bindTensors(qSlice, pooled, scores, startIndex: 0)
                enc.setBytes(&prm, length: MemoryLayout<QSAMZFScoreParams>.stride, index: 3)
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: max(1, (subMaxBlocks + 31) / 32), height: (subRows + 15) / 16, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                    pipeline: mmaPSO, simulatedMax: hal.caps.threadsPerTG
                )
                return
            }
        }
        let vecPSO = try hal.pipeline("qwg_qsa_mzf_scores_lm4")
        enc.setComputePipelineState(vecPSO)
        enc.bindTensors(qSlice, pooled, scores, startIndex: 0)
        enc.setBytes(&prm, length: MemoryLayout<QSAMZFScoreParams>.stride, index: 3)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: max(1, (subMaxBlocks + 255) / 256), height: subRows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
            pipeline: vecPSO, simulatedMax: hal.caps.threadsPerTG
        )
    }

    /// Incrementally builds Separate-K/V Page-256 `GQA-FMSA-2` multipoles whenever completed tokens cross 256-token boundaries.
    public static func encodeStateUpdateMultipoles(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        state c: QWQSACacheState,
        kvHeads: Int,
        pos0: Int,
        count: Int
    ) throws {
        guard c.mzfMode.usesFMSA2, let mp = c.multipoleState else { return }
        mp.clampRollback(pos0: pos0)
        let targetPages = min(mp.activeMaxPages, max(0, (pos0 + count) >> 8))
        let startPage = mp.builtPages
        guard targetPages > startPage else { return }
        let pso = try hal.pipeline("qwg_qsa_mzf_build_page_multipoles")
        var prm = QSAMZFMultipoleBuildParams(
            startPage: UInt32(startPage),
            numPages: UInt32(targetPages - startPage),
            nkv: UInt32(max(1, kvHeads)),
            kvMode: kvModeCode(c.kvMode)
        )
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        enc.setComputePipelineState(pso)
        enc.bindTensors(c.k, c.v, c.kMeta, c.vMeta, mp.activeBuffer, startIndex: 0)
        enc.setBytes(&prm, length: MemoryLayout<QSAMZFMultipoleBuildParams>.stride, index: 5)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: targetPages - startPage, height: max(1, kvHeads), depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
            pipeline: pso, simulatedMax: hal.caps.threadsPerTG
        )
        mp.builtPages = targetPages
    }

    /// Fuses unselected Page-256 `GQA-FMSA-2` far-field mass + Hadamard Tweedie dipole with `(partO, partML)` + sigmoid gate + FWHT32.
    internal static func encodeFMSA2Blend(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        q: QWTensorValue,
        list: QWTensorValue,
        mp: QWQSACacheState.MultipoleState,
        partO: QWTensorValue,
        partML: QWTensorValue,
        gate: QWTensorValue,
        out: QWTensorValue,
        out16: QWTensorValue?,
        rows: Int,
        pos0: Int,
        heads: Int,
        kvHeads: Int,
        splits: Int,
        blockTopK: Int
    ) throws {
        let safeNKV = max(1, kvHeads)
        let gqa = heads / safeNKV
        let gpuCores = max(1, hal.caps.gpuCores)
        let mqTGs = ((heads + 7) / 8) * ((rows + 1) / 2)
        let mh4TGs = ((heads + 3) / 4) * rows
        // Keep low-row decode/verify on 1H-4SG (full core saturation + 4-SG page split); pack MQ/4H only when saturated.
        let useMQ = rows >= 2 && mqTGs >= 3 * gpuCores && kvHeads > 0 && heads >= safeNKV
            && (heads % safeNKV == 0) && gqa >= 8 && (gqa % 8 == 0)
        let pso = try hal.pipeline(useMQ ? "qwg_qsa_mzf_fmsa2_blend_mq" : "qwg_qsa_mzf_fmsa2_blend")
        let useMultiHead4 = !useMQ && rows >= 2 && heads >= 4 && mh4TGs >= 4 * gpuCores
        let flags: UInt32 = (out16 != nil ? 1 : 0) | (useMultiHead4 ? 2 : 0)
        var prm = QSAMZFFMSABlendParams(
            T: UInt32(rows),
            pos0: UInt32(pos0),
            nh: UInt32(heads),
            nkv: UInt32(safeNKV),
            splits: UInt32(max(1, splits)),
            blockTopK: UInt32(blockTopK),
            listStride: UInt32(blockTopK),
            hasOut16: flags
        )
        enc.setComputePipelineState(pso)
        enc.bindTensors(q, list, mp.activeBuffer, partO, partML, gate, out, out16 ?? out, startIndex: 0)
        enc.setBytes(&prm, length: MemoryLayout<QSAMZFFMSABlendParams>.stride, index: 8)
        let grid: MTLSize
        if useMQ {
            grid = MTLSize(width: (heads + 7) / 8, height: (rows + 1) / 2, depth: 1)
        } else {
            let gridW = useMultiHead4 ? ((heads + 3) / 4) : heads
            grid = MTLSize(width: gridW, height: rows, depth: 1)
        }
        enc.dispatchCheckedThreadgroups(
            grid,
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
            pipeline: pso, simulatedMax: hal.caps.threadsPerTG
        )
    }

    /// Tiles prefill `(sparse_gated_nax -> fmsa2_blend)` in `256`-row slices so `attnOut32` (`4.2 MiB`) stays L2/SLC-hot.
    internal static func encodePrefillFMSA2Tiled(
        _ enc: inout any MTLComputeCommandEncoder,
        hal: QWHal,
        attnPSO: any MTLComputePipelineState,
        q: QWTensorValue,
        k: QWTensorValue,
        v: QWTensorValue,
        gate: QWTensorValue,
        list: QWTensorValue,
        out: QWTensorValue,
        out16: QWTensorValue?,
        kMeta: QWTensorValue?,
        vMeta: QWTensorValue?,
        mp: QWQSACacheState.MultipoleState,
        nearML: QWTensorValue,
        rows: Int,
        heads: Int,
        kvHeads: Int,
        pos0: Int,
        blockTopK: Int,
        stage: ((String, inout any MTLComputeCommandEncoder) throws -> Void)? = nil
    ) throws {
        let dHead = hal.geometry.headDim > 0 ? hal.geometry.headDim : 256
        let rowElems = heads * dHead
        let tileRows = 256
        var r0 = 0
        while r0 < rows {
            if r0 > 0 { try stage?("fn.qsa_sparse_nax", &enc) }
            let subRows = min(tileRows, rows - r0)
            let qSub = q.slice(byteOffset: r0 * rowElems * 4, count: subRows * rowElems, dtype: .f32)
            let gSub = gate.slice(byteOffset: r0 * rowElems * 4, count: subRows * rowElems, dtype: .f32)
            let lSub = list.slice(byteOffset: r0 * blockTopK * 4, count: subRows * blockTopK, dtype: .i32)
            // Reuse offset 0 of attnOut32 when writing final half activations to out16 (4.2 MiB L2/SLC-pinned).
            let partOSub = (out16 != nil)
                ? out.slice(byteOffset: 0, count: subRows * rowElems, dtype: .f32)
                : out.slice(byteOffset: r0 * rowElems * 4, count: subRows * rowElems, dtype: .f32)
            let o16Sub = out16?.slice(byteOffset: r0 * rowElems * 2, count: subRows * rowElems, dtype: .f16)
            let mlSub = nearML.slice(byteOffset: 0, count: subRows * heads * 2, dtype: .f32)
            enc.setComputePipelineState(attnPSO)
            enc.bindTensors(qSub, k, v, gSub, lSub, partOSub, startIndex: 0)
            enc.setUInt32s(subRows, heads, kvHeads, pos0 + r0, startIndex: 6)
            (kMeta ?? k).bind(enc, index: 10)
            (vMeta ?? v).bind(enc, index: 11)
            mlSub.bind(enc, index: 12)
            enc.setUInt32s(2, startIndex: 13)
            enc.dispatchThreadgroups(
                MTLSize(width: subRows, height: kvHeads, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            enc.memoryBarrier(scope: .buffers)
            try stage?("fn.qsa_fmsa2_blend", &enc)
            try encodeFMSA2Blend(
                enc, hal: hal, q: qSub, list: lSub, mp: mp, partO: partOSub, partML: mlSub,
                gate: gSub, out: partOSub, out16: o16Sub, rows: subRows, pos0: pos0 + r0,
                heads: heads, kvHeads: kvHeads, splits: 1, blockTopK: blockTopK
            )
            if r0 + subRows < rows { enc.memoryBarrier(scope: .buffers) }
            r0 += subRows
        }
    }
}
