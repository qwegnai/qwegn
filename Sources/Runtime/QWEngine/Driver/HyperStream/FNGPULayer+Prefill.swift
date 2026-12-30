// FNGPULayer+Prefill.swift — Batched prefill attention and decoder layer passes for HyperStream trunks.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWGEMM
import QWHAL

/// Controls whether the final prefill layer computes all rows, updates caches only, or computes only row `T - 1`.
public enum FNPrefillTailMode: Sendable {
    case full
    case cacheOnly
    case lastRowOnly
}

extension FNGPULayerPasses {
    /// Prefill attention over `T` rows in f32, writing K/V and QSA indices into the decode cache.
    static func attentionPrefill(_ enc: any MTLComputeCommandEncoder, ctx: FNGPUContext, a: FNGPUAttnMixer,
                                 c: FNGPUAttnDecodeState, s: FNGPUScratch, pos: Int, out: QWTensorValue,
                                 cacheOnly: Bool = false, lastRowOnly: Bool = false) throws {
        var active = enc
        try attentionPrefillInOut(&active, ctx: ctx, a: a, c: c, s: s, pos: pos, out: out,
                                  cacheOnly: cacheOnly, lastRowOnly: lastRowOnly, stage: nil)
    }

    private static func attentionPrefillLastRow(
        _ enc: inout any MTLComputeCommandEncoder, ctx: FNGPUContext, a: FNGPUAttnMixer,
        c: FNGPUAttnDecodeState, s: FNGPUScratch, pos: Int, out: QWTensorValue,
        needSelect: Bool, stage: ((String, inout any MTLComputeCommandEncoder) throws -> Void)?
    ) throws {
        let hal = ctx.hal, T = s.T, NH = a.heads, NKV = a.kvHeads, D = a.headDim, ID = a.indexHeadDim
        let r = T - 1, posLast = pos + r
        let qLast = view(s.q32, byteOffset: r * NH * D * 4, count: NH * D, dtype: .f32)
        let gateLast = view(s.gateF32, byteOffset: r * NH * D * 4, count: NH * D, dtype: .f32)
        let listLast = a.hasQSA ? view(s.list, byteOffset: r * a.blockTopK * 4, count: a.blockTopK, dtype: .i32) : s.list
        let attnLast = view(s.attnOut32, byteOffset: r * NH * D * 4, count: NH * D, dtype: .f32)
        let outLast = view(out, byteOffset: r * s.hidden * 4, count: s.hidden, dtype: .f32)
        if needSelect {
            try stage?("fn.qsa_select", &enc)
            let idxQLast = view(s.idxQ, byteOffset: r * a.indexHeads * ID * 4, count: a.indexHeads * ID, dtype: .f32)
            try QWQSAEncoders.encodeQSASelect(
                enc, hal: hal, idxQ: idxQLast, pooled: c.pooled, list: listLast, rows: 1,
                blockTopK: a.blockTopK, pos0: posLast, scores: s.qsaScores,
                lsaClusters: c.lsaClusters, partScores: c.qsaTopKPartScores, partIdx: c.qsaTopKPartIdx,
                mzfMode: c.mzfMode, polarRmsByteOff: c.pooledPolarRmsByteOff)
            barrier(enc)
        }
        try stage?("fn.qsa_sparse_nax", &enc)
        try QWQSAEncoders.encodeAttnSparseGatedF32InOut(
            &enc, hal: hal, q: qLast, k: c.k, v: c.v, gate: gateLast, list: listLast,
            out: attnLast, rows: 1, heads: NH, kvHeads: NKV, pos0: posLast,
            kvMode: c.kvMode, kMeta: c.kMeta, vMeta: c.vMeta,
            splitPartO: c.splitPartO, splitPartML: c.splitPartML,
            maxSplits: c.maxSplits, blockTopK: a.blockTopK, compress: a.compress,
            multipoleState: c.multipoleState, stage: stage)
        barrier(enc)
        try stage?("fn.qsa_oproj", &enc)
        try denseProj(enc, hal: hal, s: s, weight: a.oProj, x: attnLast, y: outLast, rows: 1)
        barrier(enc)
    }

    static func attentionPrefillInOut(_ enc: inout any MTLComputeCommandEncoder, ctx: FNGPUContext, a: FNGPUAttnMixer,
                                      c: FNGPUAttnDecodeState, s: FNGPUScratch, pos: Int, out: QWTensorValue,
                                      cacheOnly: Bool = false, lastRowOnly: Bool = false,
                                      stage: ((String, inout any MTLComputeCommandEncoder) throws -> Void)? = nil) throws {
        let hal = ctx.hal, T = s.T
        let NH = a.heads, NKV = a.kvHeads, D = a.headDim, ROT = a.rotaryDim, ID = a.indexHeadDim
        try stage?("fn.qsa_bank", &enc)
        try denseProj(enc, hal: hal, s: s, weight: a.bank, x: s.rot32, y: s.src, rows: T,
                      x16Precast: (hal.caps.supportsSimdgroupMMA && T >= 64) ? s.naxX16 : nil)
        barrier(enc)
        try stage?("fn.qsa_prep_pool", &enc)
        let cos = view(c.cos, byteOffset: pos * ROT * 4, count: T * ROT, dtype: .f32)
        let sin = view(c.sin, byteOffset: pos * ROT * 4, count: T * ROT, dtype: .f32)
        let hasQSA = a.hasQSA
        let needSelect = hasQSA && ((pos + T) / a.compress > a.blockTopK)
        let selectStart = (lastRowOnly && T > 1) ? (T - 1) : max(0, a.blockTopK * a.compress - pos)
        let selectRows = hasQSA ? (T - selectStart) : 0
        let kv = c.kvViews(pos: pos, count: T, kvHeads: NKV, headDim: D)
        let prepWritesIdxK = hasQSA && !(needSelect && !cacheOnly && selectStart == 0)
        try QWQSAEncoders.encodeStateAttnPrepF32(
            enc, hal: hal, state: c, src: s.src, qNorm: a.qNorm, kNorm: a.kNorm, cos: cos, sin: sin,
            q: s.q32, k: kv.k, v: kv.v, gate: s.gateF32, rows: T, pos0: pos, heads: NH, kvHeads: NKV,
            rowStride: a.bankRows, writeIdxK: prepWritesIdxK, rawIkOff: hasQSA ? a.ikOff : 0,
            kMeta: kv.kMeta, vMeta: kv.vMeta)
        if needSelect && !cacheOnly && selectRows > 0, let iqNorm = a.iqNorm {
            if prepWritesIdxK { barrier(enc) }
            let srcSel = view(s.src, byteOffset: selectStart * a.bankRows * 4, count: selectRows * a.bankRows, dtype: .f32)
            let cosSel = view(c.cos, byteOffset: (pos + selectStart) * ROT * 4, count: selectRows * ROT, dtype: .f32)
            let sinSel = view(c.sin, byteOffset: (pos + selectStart) * ROT * 4, count: selectRows * ROT, dtype: .f32)
            let idxQSel = view(s.idxQ, byteOffset: selectStart * a.indexHeads * ID * 4, count: selectRows * a.indexHeads * ID, dtype: .f32)
            try QWQSAEncoders.encodeStateIndexPrep(
                enc, hal: hal, state: c, src: srcSel, iqNorm: iqNorm, cos: cosSel, sin: sinSel,
                idxQ: idxQSel, rows: selectRows, pos0: pos + selectStart,
                rowStride: a.bankRows, iqOff: a.iqOff, ikOff: a.ikOff)
        }
        barrier(enc)
        let b0 = pos / a.compress, b1 = (pos + T) / a.compress, newBlocks = hasQSA ? (b1 - b0) : 0
        if newBlocks > 0, let ikNorm = a.ikNorm {
            try QWQSAEncoders.encodeStateIndexPool(
                enc, hal: hal, state: c, ikNorm: ikNorm,
                startBlock: b0, blocks: newBlocks, compress: a.compress, rotaryDim: ROT)
            if let clusters = c.lsaClusters {
                _ = try QWQSAEncoders.encodeLSAClusterRange(
                    enc, hal: hal, pooled: c.pooled, clusters: clusters,
                    pos0: pos, count: T, indexDim: ID, polarRmsByteOff: c.pooledPolarRmsByteOff,
                    deferEmeans: true)
            }
            if needSelect { barrier(enc) }
        }
        if hasQSA {
            if c.mzfMode.usesFMSA2, let mp = c.multipoleState {
                let targetPages = min(mp.activeMaxPages, max(0, (pos + T) >> 8))
                let clampedBuilt = min(mp.builtPages, max(0, pos) >> 8)
                if targetPages > clampedBuilt {
                    try stage?("fn.qsa_multipole", &enc)
                }
            }
            try QWQSAEncoders.encodeStateUpdateMultipoles(enc, hal: hal, state: c, kvHeads: NKV, pos0: pos, count: T)
        }
        if cacheOnly { barrier(enc); return }
        if lastRowOnly && T > 1 {
            try attentionPrefillLastRow(&enc, ctx: ctx, a: a, c: c, s: s, pos: pos, out: out,
                                        needSelect: needSelect, stage: stage)
            return
        }
        if needSelect && selectRows > 0 {
            try stage?("fn.qsa_select", &enc)
            let idxQSel = view(s.idxQ, byteOffset: selectStart * a.indexHeads * ID * 4, count: selectRows * a.indexHeads * ID, dtype: .f32)
            let listSel = view(s.list, byteOffset: selectStart * a.blockTopK * 4, count: selectRows * a.blockTopK, dtype: .i32)
            try QWQSAEncoders.encodeQSASelect(
                enc, hal: hal, idxQ: idxQSel, pooled: c.pooled, list: listSel, rows: selectRows,
                blockTopK: a.blockTopK, pos0: pos + selectStart, scores: s.qsaScores,
                lsaClusters: c.lsaClusters,
                partScores: c.qsaTopKPartScores, partIdx: c.qsaTopKPartIdx,
                mzfMode: c.mzfMode, polarRmsByteOff: c.pooledPolarRmsByteOff)
            barrier(enc)
        }
        let useNaxAttnOut = hal.caps.supportsSimdgroupMMA && T >= 64 && a.oProj.containerKind != .bf16
            && a.oProj.n % 64 == 0 && a.oProj.k % 64 == 0 && a.oProj.k <= s.maxProjWidth
        try stage?("fn.qsa_sparse_nax", &enc)
        try QWQSAEncoders.encodeAttnSparseGatedF32InOut(
            &enc, hal: hal, q: s.q32, k: c.k, v: c.v, gate: s.gateF32, list: s.list,
            out: s.attnOut32, rows: T, heads: NH, kvHeads: NKV, pos0: pos,
            kvMode: c.kvMode, kMeta: c.kMeta, vMeta: c.vMeta,
            out16: useNaxAttnOut ? s.naxX16 : nil,
            splitPartO: hasQSA ? nil : c.splitPartO,
            splitPartML: hasQSA ? nil : c.splitPartML,
            maxSplits: c.maxSplits, blockTopK: a.blockTopK, compress: a.compress,
            multipoleState: c.multipoleState, fmsaNearML: s.qsaNearML, stage: stage)
        barrier(enc)
        try stage?("fn.qsa_oproj", &enc)
        try denseProj(enc, hal: hal, s: s, weight: a.oProj, x: s.attnOut32, y: out, rows: T,
                      x16Precast: useNaxAttnOut ? s.naxX16 : nil)
        barrier(enc)
    }

    /// One decoder layer for a prefill chunk of `T` tokens, optionally restricting the final layer to cache-only or row `T - 1`.
    public static func layerPrefill(_ enc: inout any MTLComputeCommandEncoder, cb: any MTLCommandBuffer,
                                     ctx: FNGPUContext, layer L: FNGPULayerWeights,
                                     s: FNGPUScratch, stream: QWTensorValue, out: QWTensorValue,
                                     attnState: FNGPUAttnDecodeState?, pos: Int, pleEmbed: QWTensorValue? = nil,
                                     inInject: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? = nil,
                                     deferOutInject: Bool = false,
                                     tailMode: FNPrefillTailMode = .full,
                                     onAttnMixed: ((_ enc: any MTLComputeCommandEncoder, _ mixedA: QWTensorValue) -> Void)? = nil,
                                     plePreRotated: Bool = false) throws {
        var activeCB = cb
        try layerPrefillInOut(&enc, cb: &activeCB, ctx: ctx, layer: L, s: s, stream: stream, out: out,
                              attnState: attnState, pos: pos, pleEmbed: pleEmbed,
                              inInject: inInject, deferOutInject: deferOutInject, tailMode: tailMode,
                              onAttnMixed: onAttnMixed, plePreRotated: plePreRotated, coldCtx: nil)
    }

    static func layerPrefillInOut(_ enc: inout any MTLComputeCommandEncoder, cb: inout any MTLCommandBuffer,
                                  ctx: FNGPUContext, layer L: FNGPULayerWeights,
                                  s: FNGPUScratch, stream: QWTensorValue, out: QWTensorValue,
                                  attnState: FNGPUAttnDecodeState?, pos: Int, pleEmbed: QWTensorValue? = nil,
                                  inInject: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? = nil,
                                  deferOutInject: Bool = false,
                                  tailMode: FNPrefillTailMode = .full,
                                  onAttnMixed: ((_ enc: any MTLComputeCommandEncoder, _ mixedA: QWTensorValue) -> Void)? = nil,
                                  plePreRotated: Bool = false,
                                  coldCtx: FNGPUColdContext? = nil,
                                  stage: ((String, inout any MTLComputeCommandEncoder) throws -> Void)? = nil) throws {
        let hal = ctx.hal, T = s.T, H = s.hidden, W = s.width, C = s.hc
        var h = stream
        var attnInject = inInject
        if let p = L.ple {
            try stage?("fn.ple", &enc)
            try QWPLEOperator.encode(enc, hal: hal, p: p, s: s, stream: stream, out: s.h, embed: pleEmbed,
                                     inInject: attnInject, plePreRotated: plePreRotated)
            attnInject = nil; h = s.h
        }
        try stage?("fn.hc_attn", &enc)
        try QWHCOperator.encodeMix(enc, hal: hal, hc: L.attnHC, s: s, stream: h, mixed: s.mixedA, inj: s.injA,
                                   injectBase: attnInject?.base, injectSrc: attnInject?.src, injectScale: attnInject?.scale)
        onAttnMixed?(enc, s.mixedA)
        switch L.mixer {
        case .gdn(let g):
            try stage?("fn.gdn", &enc)
            try gdn(enc, ctx: ctx, g: g, s: s, mixed: s.mixedA, out: s.oG, tailMode: tailMode)
        case .attention(let a):
            if let c = attnState {
                try QWQSAOperator.encodePrefill(&enc, ctx: ctx, a: a, c: c, s: s, pos: pos, out: s.oG,
                                                cacheOnly: tailMode == .cacheOnly,
                                                lastRowOnly: tailMode == .lastRowOnly,
                                                stage: stage)
            }
        }
        if tailMode == .cacheOnly { return }
        if tailMode == .lastRowOnly && T > 1 {
            let r = T - 1
            let hLast = view(h, byteOffset: r * W * 4, count: W, dtype: .f32)
            let oGLast = view(s.oG, byteOffset: r * H * 4, count: H, dtype: .f32)
            let injALast = view(s.injA, byteOffset: r * C * 4, count: C, dtype: .f32)
            let h2Last = view(s.h2, byteOffset: r * W * 4, count: W, dtype: .f32)
            let mixedBLast = view(s.mixedB, byteOffset: r * H * 4, count: H, dtype: .f32)
            let injBLast = view(s.injB, byteOffset: r * C * 4, count: C, dtype: .f32)
            let moeOutLast = view(s.moeOut, byteOffset: r * H * 4, count: H, dtype: .f32)
            let outLast = view(out, byteOffset: r * W * 4, count: W, dtype: .f32)
            try stage?("fn.hc_mlp", &enc)
            try QWHCOperator.encodeMix(enc, hal: hal, hc: L.mlpHC, s: s, stream: h2Last, mixed: mixedBLast, inj: injBLast,
                                       rotMixed: nil, injectBase: hLast, injectSrc: oGLast, injectScale: injALast, rows: 1)
            try stage?("fn.ffn", &enc)
            try ffn(&enc, ctx: ctx, ffn: L.ffn, s: s, mixed: mixedBLast, out: moeOutLast,
                    rows: 1, x16Precast: nil, cb: cb, coldCtx: coldCtx, stage: stage)
            if let coldCtx { cb = coldCtx.cb }
            if !deferOutInject {
                try stage?("fn.hc_inject", &enc)
                try QWHCOperator.encodeInject(enc, hal: hal, base: h2Last, src: moeOutLast, scale: injBLast,
                                              out: outLast, rows: 1, hidden: H, hc: C)
            }
            return
        }
        let forceMlpRot32: Bool = {
            guard case .dense(let d) = L.ffn, d.gateUp.containerKind != .bf16 else { return false }
            return !canUseDenseFusedSwiGLUNax(hal: hal, m: d, rows: T)
        }()
        try stage?("fn.hc_mlp", &enc)
        try QWHCOperator.encodeMix(enc, hal: hal, hc: L.mlpHC, s: s, stream: s.h2, mixed: s.mixedB, inj: s.injB,
                                   rotMixed: forceMlpRot32 ? s.rot32 : nil,
                                   injectBase: h, injectSrc: s.oG, injectScale: s.injA)
        try stage?("fn.ffn", &enc)
        try ffn(&enc, ctx: ctx, ffn: L.ffn, s: s, mixed: s.mixedB, out: s.moeOut,
                x16Precast: T > 8 ? s.naxX16 : nil, cb: cb, coldCtx: coldCtx, stage: stage)
        if let coldCtx { cb = coldCtx.cb }
        if !deferOutInject {
            try stage?("fn.hc_inject", &enc)
            try QWHCOperator.encodeInject(enc, hal: hal, base: s.h2, src: s.moeOut, scale: s.injB,
                                          out: out, rows: T, hidden: H, hc: C)
        }
    }
}
