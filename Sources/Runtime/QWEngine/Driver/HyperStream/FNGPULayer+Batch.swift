import Foundation
import Metal
import QWCore
import QWQuant
import QWHAL
import QWAlloc
import QWGEMM
import QWGDN
import QWAttn
import QWHyperPLE

// Multi-session batched layer passes (B active decode slots sharing weight projections).
extension FNGPULayerPasses {
    /// Multi-session batched PLE over `B` active slots (`1 <= B <= 4`), sharing weight projections while stepping each slot's PLE history.
    static func pleBatch(_ enc: any MTLComputeCommandEncoder, hal: QWHal, layerIndex: Int, p: FNGPUPLE, s: FNGPUScratch,
                         stream: QWTensorValue, out: QWTensorValue, activeSlots: [Int],
                         slotStates: inout [FNBatchSlotState], plePreRotated: Bool = false) throws {
        let B = activeSlots.count, W = s.width, H = s.hidden, C = s.hc, E = p.embedDim
        let e = s.pleEmbed
        let rotEmbed: QWTensorValue
        if hal.weightBasis.rotatesActivations && !plePreRotated {
            try QWGemm.encodeH32F32(enc, hal: hal, x: e, out: s.rot32, rows: B, hidden: E)
            barrier(enc)
            rotEmbed = s.rot32
        } else {
            rotEmbed = e
        }
        try QWGemm.encodeFnHCNorm(enc, hal: hal, x: stream, weight: p.normQuery, xn: s.pleQueryN, rows: B, width: W, hidden: H, eps: p.eps)
        try denseProj(enc, hal: hal, s: s, weight: p.keyValueBank, x: rotEmbed, y: s.pleKV, rows: B)
        barrier(enc)
        if pleFusedEnabled {
            try QWGemm.encodeFnPLEFusedGateNorm(
                enc, hal: hal, kv: s.pleKV, queryNorm: s.pleQueryN, normKey: p.normKey, normConv: p.normConv,
                gv: s.pleGV, gvNorm: s.pleGVN, rows: B, hidden: H, hc: C, kvStride: W + H, eps: p.eps)
        } else {
            try pleBatchKeyGate(enc, hal: hal, p: p, s: s, rows: B, strided: true)
            barrier(enc)
            try QWGemm.encodeFnHCNorm(enc, hal: hal, x: s.pleGV, weight: p.normConv, xn: s.pleGVN, rows: B, width: W, hidden: H, eps: p.eps)
        }
        barrier(enc)
        for b in 0..<B {
            let slotIdx = activeSlots[b]
            let pleGV = s.pleGV.slice(byteOffset: b * W * 4, count: W, dtype: .f32)
            let pleGVN = s.pleGVN.slice(byteOffset: b * W * 4, count: W, dtype: .f32)
            let rowStream = stream.slice(byteOffset: b * W * 4, count: W, dtype: .f32)
            let rowOut = out.slice(byteOffset: b * W * 4, count: W, dtype: .f32)
            let par = slotStates[slotIdx].pleParity[layerIndex] & QWFourSlotRollbackRing.ringMask
            let parNext = (par + 1) & QWFourSlotRollbackRing.ringMask
            let histPair = slotStates[slotIdx].pleHistory[layerIndex]
            try QWGemm.encodeFnPLEConv(enc, hal: hal, gv: pleGV, gvNorm: pleGVN, convWeight: p.convW, out: rowOut, rows: 1,
                                       width: W, kernel: p.kernel, dilation: p.dilation, hist: histPair[par], residual: rowStream)
            try QWGemm.encodeFnPLEHistory(enc, hal: hal, oldHist: histPair[par], gvNorm: pleGVN, newHist: histPair[parNext],
                                          width: W, historyRows: p.historyRows, rows: 1)
            slotStates[slotIdx].pleParity[layerIndex] = parNext
        }
        barrier(enc)
    }

    /// Multi-session batched GDN over `B` active slots (`1 <= B <= 4`), sharing `inProjBA`, `qkvZ`/`qkv`+`z`, and `out` projections.
    static func gdnBatch(_ enc: any MTLComputeCommandEncoder, ctx: FNGPUContext, layerIndex: Int, g: FNGPUGDNMixer, s: FNGPUScratch,
                         out: QWTensorValue, activeSlots: [Int], slotStates: inout [FNBatchSlotState]) throws {
        let hal = ctx.hal, B = activeSlots.count
        let CONV = g.convDim, VH = g.vHeads, VALUE = g.vHeads * g.vDim
        try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: g.inProjBA, x: s.rot32, y: s.gdnBA, rows: B)
        let interleaved = g.qkvZ != nil
        if let qkvZ = g.qkvZ {
            try denseProj(enc, hal: hal, s: s, weight: qkvZ, x: s.rot32, y: s.qkvZ32, rows: B)
        } else {
            try denseProj(enc, hal: hal, s: s, weight: g.qkv, x: s.rot32, y: s.qkv32, rows: B)
            try denseProj(enc, hal: hal, s: s, weight: g.z, x: s.rot32, y: s.z32, rows: B)
        }
        barrier(enc)
        let xStride = interleaved ? (CONV + VALUE) : CONV
        let zStride = interleaved ? (CONV + VALUE) : VALUE
        let baStride = 2 * VH
        if (2...8).contains(B) {
            var stIns: [QWTensorValue] = []
            var stOuts: [QWTensorValue] = []
            var recStates: [QWTensorValue] = []
            stIns.reserveCapacity(B); stOuts.reserveCapacity(B); recStates.reserveCapacity(B)
            for b in 0..<B {
                let slotIdx = activeSlots[b]
                let p0 = slotStates[slotIdx].gdnConvParity[layerIndex] & QWFourSlotRollbackRing.ringMask
                let p1 = (p0 + 1) & QWFourSlotRollbackRing.ringMask
                slotStates[slotIdx].gdnConvParity[layerIndex] = p1
                let convPair = slotStates[slotIdx].gdnConvState[layerIndex]
                stIns.append(convPair[p0]); stOuts.append(convPair[p1])
                let sp = slotStates[slotIdx].gdnStateParity[layerIndex] & QWFourSlotRollbackRing.ringMask
                recStates.append(slotStates[slotIdx].gdnStates[layerIndex][sp])
            }
            let xBatch = interleaved ? s.qkvZ32 : s.qkv32
            let aBatch = view(s.gdnBA, byteOffset: VH * 4, count: B * baStride - VH, dtype: .f32)
            try QWGDNF32.encodeConvPrepBatchF32(
                enc, hal: hal, x: xBatch, w: g.conv, stIns: stIns, stOuts: stOuts,
                b: s.gdnBA, a: aBatch, aLog: g.aLog, dtBias: g.dtBias,
                y: s.yDense32, glog: s.glog, beta: s.beta, xStride: xStride, baStride: baStride
            )
            barrier(enc)
            let zBatch = interleaved
                ? view(s.qkvZ32, byteOffset: CONV * 4, count: B * xStride - CONV, dtype: .f32)
                : s.z32
            try QWGDNF32.encodeRecurrentBatchF32(
                enc, hal: hal, y: s.yDense32, betas: s.beta, glog: s.glog,
                states: recStates, z: zBatch, zStride: zStride,
                normWeight: g.normWeight, out: s.outNorm32
            )
            barrier(enc)
        } else {
            for b in 0..<B {
                let slotIdx = activeSlots[b]
                let p0 = slotStates[slotIdx].gdnConvParity[layerIndex] & QWFourSlotRollbackRing.ringMask
                let p1 = (p0 + 1) & QWFourSlotRollbackRing.ringMask
                slotStates[slotIdx].gdnConvParity[layerIndex] = p1
                let convPair = slotStates[slotIdx].gdnConvState[layerIndex]
                let xRow = view(interleaved ? s.qkvZ32 : s.qkv32, byteOffset: b * xStride * 4, count: xStride, dtype: .f32)
                let bRow = view(s.gdnBA, byteOffset: b * baStride * 4, count: baStride, dtype: .f32)
                let aRow = view(s.gdnBA, byteOffset: (b * baStride + VH) * 4, count: VH, dtype: .f32)
                let yRow = view(s.yDense32, byteOffset: b * CONV * 4, count: CONV, dtype: .f32)
                let glogRow = view(s.glog, byteOffset: b * VH * 4, count: VH, dtype: .f32)
                let betaRow = view(s.beta, byteOffset: b * VH * 4, count: VH, dtype: .f32)
                try QWGDNF32.encodeConvPrepF32(enc, hal: hal, x: xRow, w: g.conv,
                                               stIn: convPair[p0], stOut: convPair[p1],
                                               b: bRow, a: aRow, aLog: g.aLog, dtBias: g.dtBias,
                                               y: yRow, glog: glogRow, beta: betaRow,
                                               rows: 1, xStride: xStride, baStride: baStride)
            }
            barrier(enc)
            for b in 0..<B {
                let slotIdx = activeSlots[b]
                let sp = slotStates[slotIdx].gdnStateParity[layerIndex] & QWFourSlotRollbackRing.ringMask
                let st = slotStates[slotIdx].gdnStates[layerIndex][sp]
                let yRow = view(s.yDense32, byteOffset: b * CONV * 4, count: CONV, dtype: .f32)
                let glogRow = view(s.glog, byteOffset: b * VH * 4, count: VH, dtype: .f32)
                let betaRow = view(s.beta, byteOffset: b * VH * 4, count: VH, dtype: .f32)
                let zRow = interleaved
                    ? view(s.qkvZ32, byteOffset: (b * xStride + CONV) * 4, count: VALUE, dtype: .f32)
                    : view(s.z32, byteOffset: b * VALUE * 4, count: VALUE, dtype: .f32)
                let outNormRow = view(s.outNorm32, byteOffset: b * VALUE * 4, count: VALUE, dtype: .f32)
                try QWGDNF32.encodeRecurrentRowsF32(enc, hal: hal, y: yRow, betas: betaRow, glog: glogRow,
                                                    state: st, stateRow0: st, z: zRow, zStride: zStride,
                                                    normWeight: g.normWeight, out: outNormRow, rows: 1)
            }
            barrier(enc)
        }
        try denseProj(enc, hal: hal, s: s, weight: g.out, x: s.outNorm32, y: out, rows: B)
        barrier(enc)
    }

    /// Multi-session batched full-attention decode over `B` active slots (`1 <= B <= 4`), sharing `a.bank` and `a.oProj`.
    static func attentionDecodeBatch(_ enc: any MTLComputeCommandEncoder, ctx: FNGPUContext, a: FNGPUAttnMixer,
                                     c: FNGPUAttnDecodeState, out: QWTensorValue,
                                     activeSlots: [Int], positions: [Int], totalSlots: Int) throws {
        let hal = ctx.hal, B = activeSlots.count
        let NH = a.heads, NKV = a.kvHeads, D = a.headDim, ROT = a.rotaryDim, ID = a.indexHeadDim
        let NI = a.indexHeads, BK = a.blockTopK, BN = a.bankRows
        try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: a.bank, x: c.rot32, y: c.src, rows: B)
        barrier(enc)
        var anyPool = false
        var anySelect = false
        let hasQSA = a.hasQSA
        for b in 0..<B {
            c.selectPartition(slot: activeSlots[b], totalSlots: totalSlots, mixer: a)
            let pos = positions[b]
            let needSelect = hasQSA && ((pos + 1) / a.compress > a.blockTopK)
            if needSelect { anySelect = true }
            if hasQSA && (pos + 1) % a.compress == 0 { anyPool = true }
            let rSrc = view(c.src, byteOffset: b * BN * 4, count: BN, dtype: .f32)
            let rQ = view(c.q, byteOffset: b * NH * D * 4, count: NH * D, dtype: .f32)
            let rGate = view(c.gateF, byteOffset: b * NH * D * 4, count: NH * D, dtype: .f32)
            let cosP = view(c.cos, byteOffset: pos * ROT * 4, count: ROT, dtype: .f32)
            let sinP = view(c.sin, byteOffset: pos * ROT * 4, count: ROT, dtype: .f32)
            let idxKView: QWTensorValue? = hasQSA ? view(c.indexK, byteOffset: pos * ID * 2, count: ID, dtype: .f16) : nil
            let kv = c.kvViews(pos: pos, count: 1, kvHeads: NKV, headDim: D)
            try QWQSAEncoders.encodeAttnPrepF32(enc, hal: hal, src: rSrc, qNorm: a.qNorm, kNorm: a.kNorm, cos: cosP, sin: sinP,
                                           q: rQ, k: kv.k, v: kv.v,
                                           gate: rGate, rows: 1, heads: NH, kvHeads: NKV, rowStride: a.bankRows,
                                           idxK: needSelect ? nil : idxKView, ikOff: hasQSA ? a.ikOff : 0,
                                           kvMode: c.kvMode, kMeta: kv.kMeta, vMeta: kv.vMeta)
            if needSelect, let iqNorm = a.iqNorm, let idxK = idxKView {
                let rIdxQ = view(c.idxQ, byteOffset: b * NI * ID * 4, count: NI * ID, dtype: .f32)
                try QWQSAEncoders.encodeIndexPrep(enc, hal: hal, src: rSrc, iqNorm: iqNorm, cos: cosP, sin: sinP, idxQ: rIdxQ,
                                             idxK: idxK, rows: 1, rowStride: a.bankRows, iqOff: a.iqOff, ikOff: a.ikOff)
            }
        }
        barrier(enc)
        if anyPool, let ikNorm = a.ikNorm {
            for b in 0..<B {
                let pos = positions[b]
                guard (pos + 1) % a.compress == 0 else { continue }
                c.selectPartition(slot: activeSlots[b], totalSlots: totalSlots, mixer: a)
                let blk = (pos + 1) / a.compress - 1
                try QWQSAEncoders.encodeIndexPool(enc, hal: hal,
                                             idxK: view(c.indexK, byteOffset: blk * a.compress * ID * 2, count: a.compress * ID, dtype: .f16),
                                             ikNorm: ikNorm,
                                             bcos: view(c.bcos, byteOffset: blk * ROT * 4, count: ROT, dtype: .f32),
                                             bsin: view(c.bsin, byteOffset: blk * ROT * 4, count: ROT, dtype: .f32),
                                             pooled: view(c.pooled, byteOffset: blk * ID * 2, count: ID, dtype: .f16),
                                             blocks: 1, compress: a.compress)
            }
            if anySelect { barrier(enc) }
        }
        if anySelect {
            let maxBlocks = max(1, c.qsaScores.shape.elementCount / max(1, c.rows))
            for b in 0..<B {
                let pos = positions[b]
                guard (pos + 1) / a.compress > a.blockTopK else { continue }
                c.selectPartition(slot: activeSlots[b], totalSlots: totalSlots, mixer: a)
                let rIdxQ = view(c.idxQ, byteOffset: b * NI * ID * 4, count: NI * ID, dtype: .f32)
                let rList = view(c.list, byteOffset: b * BK * 4, count: BK, dtype: .i32)
                let rScores = view(c.qsaScores, byteOffset: b * maxBlocks * 4, count: maxBlocks, dtype: .i32)
                let rPartS: QWTensorValue? = b < min(c.rows, 8)
                    ? view(c.qsaTopKPartScores, byteOffset: b * 4096 * 4, count: 4096, dtype: .i32) : nil
                let rPartI: QWTensorValue? = b < min(c.rows, 8)
                    ? view(c.qsaTopKPartIdx, byteOffset: b * 4096 * 4, count: 4096, dtype: .i32) : nil
                try QWQSAEncoders.encodeQSASelect(enc, hal: hal, idxQ: rIdxQ, pooled: c.pooled, list: rList, rows: 1,
                                             blockTopK: a.blockTopK, pos0: pos, scores: rScores,
                                             partScores: rPartS, partIdx: rPartI)
            }
            barrier(enc)
        }
        for b in 0..<B {
            c.selectPartition(slot: activeSlots[b], totalSlots: totalSlots, mixer: a)
            let pos = positions[b]
            let rQ = view(c.q, byteOffset: b * NH * D * 4, count: NH * D, dtype: .f32)
            let rGate = view(c.gateF, byteOffset: b * NH * D * 4, count: NH * D, dtype: .f32)
            let rList = hasQSA ? view(c.list, byteOffset: b * BK * 4, count: BK, dtype: .i32) : c.list
            let rAttn = view(c.attnOut, byteOffset: b * NH * D * 4, count: NH * D, dtype: .f32)
            let rPartO: QWTensorValue? = b < min(c.rows, 8)
                ? view(c.splitPartO, byteOffset: b * NH * c.maxSplits * D * 4, count: NH * c.maxSplits * D, dtype: .f32)
                : nil
            let rPartML: QWTensorValue? = b < min(c.rows, 8)
                ? view(c.splitPartML, byteOffset: b * NH * c.maxSplits * 2 * 4, count: NH * c.maxSplits * 2, dtype: .f32)
                : nil
            try QWQSAEncoders.encodeAttnSparseGatedF32(enc, hal: hal, q: rQ, k: c.k, v: c.v, gate: rGate, list: rList,
                                                  out: rAttn, rows: 1, heads: NH, kvHeads: NKV, pos0: pos,
                                                  kvMode: c.kvMode, kMeta: c.kMeta, vMeta: c.vMeta,
                                                  splitPartO: rPartO, splitPartML: rPartML,
                                                  maxSplits: c.maxSplits)
        }
        barrier(enc)
        try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: a.oProj, x: c.attnOut, y: out, rows: B)
        barrier(enc)
    }

    /// Multi-session batched decoder layer over `B` active slots (`1 <= B <= 4`).
    static func layerBatch(_ enc: inout any MTLComputeCommandEncoder, ctx: FNGPUContext, layer L: FNGPULayerWeights,
                           s: FNGPUScratch, stream: QWTensorValue, out: QWTensorValue,
                           attnState: FNGPUAttnDecodeState?, activeSlots: [Int], positions: [Int],
                           totalSlots: Int, slotStates: inout [FNBatchSlotState],
                           inInject: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? = nil,
                           deferOutInject: Bool = false, plePreRotated: Bool = false,
                           coldCtx: FNGPUColdContext? = nil) throws {
        let hal = ctx.hal, B = activeSlots.count
        var h = stream
        var attnInject = inInject
        if let p = L.ple {
            if let inj = attnInject {
                try QWGemm.encodeFnInject(enc, hal: hal, base: inj.base, src: inj.src, inj: inj.scale,
                                          out: stream, rows: B, hidden: s.hidden, hc: s.hc)
                barrier(enc)
                attnInject = nil
            }
            try pleBatch(enc, hal: hal, layerIndex: L.index, p: p, s: s, stream: stream, out: s.h,
                         activeSlots: activeSlots, slotStates: &slotStates, plePreRotated: plePreRotated)
            h = s.h
        }
        try hcMix(enc, hal: hal, hc: L.attnHC, s: s, stream: h, mixed: s.mixedA, inj: s.injA,
                  rotMixed: attnState?.rot32,
                  injectBase: attnInject?.base, injectSrc: attnInject?.src, injectScale: attnInject?.scale,
                  rows: B)
        switch L.mixer {
        case .gdn(let g):
            try gdnBatch(enc, ctx: ctx, layerIndex: L.index, g: g, s: s, out: s.oG,
                         activeSlots: activeSlots, slotStates: &slotStates)
        case .attention(let a):
            if let c = attnState {
                try attentionDecodeBatch(enc, ctx: ctx, a: a, c: c, out: s.oG,
                                         activeSlots: activeSlots, positions: positions, totalSlots: totalSlots)
            }
        }
        try hcMix(enc, hal: hal, hc: L.mlpHC, s: s, stream: s.h2, mixed: s.mixedB, inj: s.injB,
                  injectBase: h, injectSrc: s.oG, injectScale: s.injA, rows: B)
        try ffn(&enc, ctx: ctx, ffn: L.ffn, s: s, mixed: s.mixedB, out: s.moeOut, rows: B, coldCtx: coldCtx)
        if !deferOutInject {
            try QWGemm.encodeFnInject(enc, hal: hal, base: s.h2, src: s.moeOut, inj: s.injB, out: out, rows: B, hidden: s.hidden, hc: s.hc)
            barrier(enc)
        }
    }
}
