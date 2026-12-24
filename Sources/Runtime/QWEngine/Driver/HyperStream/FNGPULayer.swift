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

/// Encodes one FlashNext decoder layer on the GPU. Each phase is barrier-separated; per-token loops never interleave
/// dependent stages (the lesson from the GDN out_proj mismatch).
public enum FNGPULayerPasses {
    public static func view(_ t: QWTensorValue, byteOffset: Int, count: Int, dtype: QWDType) -> QWTensorValue {
        t.slice(byteOffset: byteOffset, count: count, dtype: dtype)
    }

    static let pleFusedEnabled = ProcessInfo.processInfo.environment["QW_FN_PLE_FUSED"] != "0"
    private static let gdnBAFusedEnabled = ProcessInfo.processInfo.environment["QW_FN_GDN_BA_FUSED"] != "0"

    static func barrier(_ enc: any MTLComputeCommandEncoder) { enc.memoryBarrier(scope: .buffers) }

    /// Dense HQ4/AQ/BF16 projection over T rows using the shared QWGemm.encodeDenseProjF32 dispatcher.
    static func denseProj(_ enc: any MTLComputeCommandEncoder, hal: QWHal, s: FNGPUScratch, weight: QWWeightView,
                           x: QWTensorValue, y: QWTensorValue, rows: Int,
                           epi: UInt32 = 0, scale: Float = 1,
                           x16Precast: QWTensorValue? = nil) throws {
        if weight.containerKind == .bf16 && epi == 0 && scale == 1 {
            try QWGemmFP.encodeBF16(
                enc, hal: hal,
                weight: QWGemmFP.BF16Bank(weights: weight.blocks, n: weight.n, k: weight.k),
                x: QWFPBufferSlice(x), y: QWFPBufferSlice(y),
                m: rows, inDtype: .f32, outDtype: .f32)
            return
        }
        try QWGemm.encodeDenseProjF32(enc, hal: hal, weight: weight, x: x, y: y,
                                      naxX16: s.naxX16, naxY16: s.naxY16, maxTileWidth: s.maxProjWidth,
                                      rows: rows, epi: epi, scale: scale, x16Precast: x16Precast)
    }

    /// HC mixer: normalized stream -> low-rank gate -> mixed (H), rotated mixed (H), and injection (C).
    public static func hcMix(_ enc: any MTLComputeCommandEncoder, hal: QWHal, hc: FNGPUHC, s: FNGPUScratch,
                             stream: QWTensorValue, mixed: QWTensorValue, inj: QWTensorValue,
                             rotMixed: QWTensorValue? = nil,
                             injectBase: QWTensorValue? = nil, injectSrc: QWTensorValue? = nil,
                             injectScale: QWTensorValue? = nil,
                             rows: Int? = nil) throws {
        let T = rows ?? s.T, W = s.width, H = s.hidden, C = s.hc
        let rotOut = rotMixed ?? s.rot32
        if hc.down.containerKind == .bf16 || hc.up.containerKind == .bf16 {
            if let base = injectBase, let src = injectSrc, let scale = injectScale {
                try QWGemm.encodeFnHCInjectNorm(enc, hal: hal, base: base, src: src, inj: scale,
                                                xOut: stream, weight: hc.norm, xn: s.hcXN,
                                                rows: T, width: W, hidden: H, eps: hc.eps)
            } else {
                try QWGemm.encodeFnHCNorm(enc, hal: hal, x: stream, weight: hc.norm, xn: s.hcXN,
                                          rows: T, width: W, hidden: H, eps: hc.eps)
            }
            barrier(enc)
            try denseProj(enc, hal: hal, s: s, weight: hc.down, x: s.hcXN, y: s.hcLow, rows: T)
            barrier(enc)
            try QWGemm.encodeFnHCLowEpilogue(enc, hal: hal, yLow: s.hcLow, rows: T,
                                             lowrank: hc.down.n, scale: Float(C), out16: nil)
            barrier(enc)
            try denseProj(enc, hal: hal, s: s, weight: hc.up, x: s.hcLow, y: s.hcGate, rows: T)
            barrier(enc)
            try QWGemm.encodeFnHCMixRot(enc, hal: hal, gate: s.hcGate, xn: s.hcXN, mixed: mixed, rotMixed: rotOut,
                                        rows: T, hidden: H, hc: C, rotMixed16: T > 8 ? s.naxX16 : nil,
                                        applySigmoid: true, skipRot32: false,
                                        injWeight: hc.injectBF16, injOut: inj, xnRecompute: nil)
            barrier(enc)
            return
        }
        let canNax = hal.caps.supportsSimdgroupMMA
        let useNaxDown = canNax && T >= 64 && hc.down.n % 64 == 0 && hc.down.k % 64 == 0 && hc.down.k <= s.width
        let rot16Pre: QWTensorValue? = useNaxDown ? s.naxX16 : nil
        if T <= 8,
           try QWGemm.encodeFnHCNormDownInjectDecode(enc, hal: hal, downWeight: hc.down, x: injectBase ?? stream,
                                                     src: injectSrc, inj: injectScale,
                                                     xOut: injectBase != nil ? stream : nil,
                                                     normWeight: hc.norm, xn: s.hcXN, yLow: s.hcLow,
                                                     injWeight: hc.injectBF16, yInj: inj, width: W, hidden: H,
                                                     eps: hc.eps, hc: C, scale: Float(C), rows: T) {
            barrier(enc)
            try QWGemm.encodeFnHCUpMixRot(enc, hal: hal, upWeight: hc.up, hcLow: s.hcLow, xn: s.hcXN,
                                          mixed: mixed, rotMixed: rotOut, rows: T, hidden: H, hc: C)
            barrier(enc)
            return
        }
        if let base = injectBase, let src = injectSrc, let scale = injectScale {
            try QWGemm.encodeFnHCInjectNormRot(enc, hal: hal, base: base, src: src, inj: scale, xOut: stream,
                                               weight: hc.norm, xn: s.hcXN, rot: s.hcRotW, rows: T,
                                               width: W, hidden: H, eps: hc.eps, rot16: rot16Pre, rinvOnly: T > 8)
        } else {
            try QWGemm.encodeFnHCNormRot(enc, hal: hal, x: stream, weight: hc.norm, xn: s.hcXN, rot: s.hcRotW, rows: T,
                                         width: W, hidden: H, eps: hc.eps, rot16: rot16Pre, rinvOnly: T > 8)
        }
        barrier(enc)
        if T <= 8 {
            try QWGemm.encodeFnHCDownInjectDecode(enc, hal: hal, downWeight: hc.down, xRot: s.hcRotW, yLow: s.hcLow,
                                                  injWeight: hc.injectBF16, xXn: s.hcXN, yInj: inj,
                                                  hc: C, scale: Float(C), rows: T)
            barrier(enc)
            try QWGemm.encodeFnHCUpMixRot(enc, hal: hal, upWeight: hc.up, hcLow: s.hcLow, xn: s.hcXN,
                                          mixed: mixed, rotMixed: rotOut, rows: T, hidden: H, hc: C)
            barrier(enc)
        } else {
            let useNaxUp = canNax && T >= 64 && hc.up.n % 64 == 0 && hc.up.k % 64 == 0 && hc.up.k <= s.width
            let isTile16HC = hc.down.isInt8NAX || hc.up.isInt8NAX
            let applyUpSig = useNaxUp || hc.up.isInt8NAX
            let gateOut = useNaxUp ? view(s.hcGate, byteOffset: 0, count: T * W, dtype: .f16) : s.hcGate
            if useNaxDown || isTile16HC {
                try denseProj(enc, hal: hal, s: s, weight: hc.down, x: s.hcRotW, y: s.hcLow, rows: T, epi: 0, scale: 1,
                              x16Precast: useNaxDown ? s.naxX16 : nil)
                barrier(enc)
                try QWGemm.encodeFnHCLowEpilogue(enc, hal: hal, yLow: s.hcLow, rows: T, lowrank: hc.down.n, scale: Float(C), out16: useNaxUp ? s.naxX16 : nil)
                barrier(enc)
                try denseProj(enc, hal: hal, s: s, weight: hc.up, x: s.hcLow, y: gateOut, rows: T, epi: applyUpSig ? 0 : 2, scale: 1,
                              x16Precast: useNaxUp ? s.naxX16 : nil)
            } else {
                try denseProj(enc, hal: hal, s: s, weight: hc.down, x: s.hcRotW, y: s.hcLow, rows: T, epi: 3, scale: Float(C))
                barrier(enc)
                try denseProj(enc, hal: hal, s: s, weight: hc.up, x: s.hcLow, y: gateOut, rows: T, epi: useNaxUp ? 0 : 2, scale: 1)
            }
            barrier(enc)
            let skipRot32 = canNax && T >= 64 && rotMixed == nil && H % 64 == 0 && H <= s.width
            try QWGemm.encodeFnHCMixRot(enc, hal: hal, gate: gateOut, xn: s.hcXN, mixed: mixed, rotMixed: rotOut,
                                        rows: T, hidden: H, hc: C, rotMixed16: T > 8 ? s.naxX16 : nil,
                                        applySigmoid: applyUpSig, skipRot32: skipRot32, injWeight: hc.injectBF16, injOut: inj,
                                        xnRecompute: (stream, hc.norm))
            barrier(enc)
        }
    }

    static func gdn(_ enc: any MTLComputeCommandEncoder, ctx: FNGPUContext, g: FNGPUGDNMixer, s: FNGPUScratch,
                    mixed: QWTensorValue, out: QWTensorValue,
                    tailMode: FNPrefillTailMode = .full) throws {
        let hal = ctx.hal, T = s.T, H = s.hidden
        let CONV = g.convDim, VH = g.vHeads, VALUE = g.vHeads * g.vDim
        // s.rot32 is already populated by hcMix; for T <= 8 inProjBA and qkvZ keep the T = 1
        // kernel family (rows-parameterized V4 GEMVs — bit-identical per-row reduction order).
        let useFusedBA = gdnBAFusedEnabled && g.inProjBA32 != nil
        if T <= 8, let qkvZ = g.qkvZ {
            if g.inProjBA.containerKind == .bf16 {
                try denseProj(enc, hal: hal, s: s, weight: g.inProjBA, x: mixed, y: s.gdnBA, rows: T)
            } else {
                try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: g.inProjBA, x: s.rot32, y: s.gdnBA, rows: T)
            }
            try denseProj(enc, hal: hal, s: s, weight: qkvZ, x: s.rot32, y: s.qkvZ32, rows: T)
        } else if let qkvZ = g.qkvZ {
            try denseProj(enc, hal: hal, s: s, weight: qkvZ, x: s.rot32, y: s.qkvZ32, rows: T,
                          x16Precast: T >= 64 ? s.naxX16 : nil)
            if let ba32 = g.inProjBA32, useFusedBA {
                try QWGemm.encodeF32Gemv(enc, hal: hal, weight: ba32, x: mixed, y: s.gdnBA,
                                         rows: T, n: 2 * VH, k: H, epilogue: 0, scale: 1)
            } else {
                try QWGemm.encodeF32Gemv(enc, hal: hal, weight: g.inProjB, x: mixed, y: s.gdnB, rows: T, n: VH, k: H, epilogue: 0, scale: 1)
                try QWGemm.encodeF32Gemv(enc, hal: hal, weight: g.inProjA, x: mixed, y: s.gdnA, rows: T, n: VH, k: H, epilogue: 0, scale: 1)
            }
        } else {
            if let ba32 = g.inProjBA32, useFusedBA {
                try QWGemm.encodeF32Gemv(enc, hal: hal, weight: ba32, x: mixed, y: s.gdnBA,
                                         rows: T, n: 2 * VH, k: H, epilogue: 0, scale: 1)
            } else {
                try QWGemm.encodeF32Gemv(enc, hal: hal, weight: g.inProjB, x: mixed, y: s.gdnB, rows: T, n: VH, k: H, epilogue: 0, scale: 1)
                try QWGemm.encodeF32Gemv(enc, hal: hal, weight: g.inProjA, x: mixed, y: s.gdnA, rows: T, n: VH, k: H, epilogue: 0, scale: 1)
            }
            try denseProj(enc, hal: hal, s: s, weight: g.qkv, x: s.rot32, y: s.qkv32, rows: T,
                          x16Precast: T >= 64 ? s.naxX16 : nil)
            try denseProj(enc, hal: hal, s: s, weight: g.z, x: s.rot32, y: s.z32, rows: T,
                          x16Precast: T >= 64 ? s.naxX16 : nil)
        }
        barrier(enc)
        if T <= 8 {
            let p0 = g.convParity & QWFourSlotRollbackRing.ringMask
            g.convParity = (p0 + T) & QWFourSlotRollbackRing.ringMask
            let interleaved = g.qkvZ != nil
            let baInterleaved = interleaved || useFusedBA
            let xIn = interleaved ? s.qkvZ32 : s.qkv32
            let xStride = interleaved ? (CONV + VALUE) : CONV
            let zStride = interleaved ? (CONV + VALUE) : VALUE
            let baStride = baInterleaved ? 2 * VH : VH
            let bIn = baInterleaved ? s.gdnBA : s.gdnB
            let aIn = baInterleaved
                ? view(s.gdnBA, byteOffset: VH * 4, count: T * baStride - VH, dtype: .f32)
                : s.gdnA
            let zIn = interleaved
                ? view(s.qkvZ32, byteOffset: CONV * 4, count: T * (CONV + VALUE) - CONV, dtype: .f32)
                : s.z32
            try QWGDNF32.encodeConvPrepF32(enc, hal: hal, x: xIn, w: g.conv,
                                           stIn: g.convState[p0],
                                           stOut: g.convState[(p0 + 1) & QWFourSlotRollbackRing.ringMask],
                                           b: bIn, a: aIn,
                                           aLog: g.aLog, dtBias: g.dtBias,
                                           y: s.yDense32, glog: s.glog, beta: s.beta,
                                           rows: T, xStride: xStride, baStride: baStride,
                                           ringBase: g.convState[0], ringParity: p0)
            barrier(enc)
            if T == 1 {
                if g.pendingReplayCount > 0, let replayLog = g.replayLog {
                    let inSlot = g.deferredBaseSlot & QWFourSlotRollbackRing.ringMask
                    let outSlot = inSlot == 0 ? 1 : 0
                    try QWGDNF32.encodeRecurrentRowsF32(
                        enc, hal: hal, y: s.yDense32, betas: s.beta, glog: s.glog,
                        state: g.states[inSlot], z: zIn, zStride: zStride,
                        normWeight: g.normWeight, out: s.outNorm32, rows: 1,
                        deferred: .init(stateEnd: g.states[outSlot], replayLog: replayLog,
                                        replayCount: g.pendingReplayCount, readBank: g.replayBank))
                    g.stateParity = outSlot
                    g.clearDeferredReplay()
                } else {
                    let stIn = g.states[g.stateParity & QWFourSlotRollbackRing.ringMask]
                    try QWGDNF32.encodeRecurrentRowsF32(enc, hal: hal, y: s.yDense32, betas: s.beta, glog: s.glog,
                                                        state: stIn, z: zIn, zStride: zStride,
                                                        normWeight: g.normWeight, out: s.outNorm32, rows: 1)
                    g.lastVerifyUsedDeferred = false
                }
            } else if let replayLog = g.replayLog, try QWGDNF32.supportsDeferredReplay(hal: hal) {
                let oldReplay = g.pendingReplayCount
                let inSlot = (oldReplay > 0 ? g.deferredBaseSlot : g.stateParity) & QWFourSlotRollbackRing.ringMask
                let needsMid = (oldReplay + (T - 1)) > QWGDNF32.deferredReplayBankRows
                let readBank = g.replayBank
                if needsMid {
                    let midSlot = inSlot == 0 ? 1 : 0
                    let endSlot = 2
                    let writeBank = 1 - readBank
                    try QWGDNF32.encodeRecurrentRowsF32(
                        enc, hal: hal, y: s.yDense32, betas: s.beta, glog: s.glog,
                        state: g.states[inSlot], z: zIn, zStride: zStride,
                        normWeight: g.normWeight, out: s.outNorm32, rows: T,
                        deferred: .init(stateEnd: g.states[endSlot], replayLog: replayLog,
                                        stateMid: g.states[midSlot], replayCount: oldReplay, readBank: readBank))
                    g.lastVerifyUsedDeferred = true
                    g.lastVerifyPreBaseSlot = midSlot
                    g.lastVerifyLogStart = 0
                    g.lastVerifyLogBank = writeBank
                    g.lastVerifyRows = T
                    g.stateParity = endSlot
                    g.deferredBaseSlot = endSlot
                    g.replayBank = writeBank
                    g.pendingReplayCount = 0
                } else {
                    let endSlot = inSlot == 0 ? 1 : 0
                    try QWGDNF32.encodeRecurrentRowsF32(
                        enc, hal: hal, y: s.yDense32, betas: s.beta, glog: s.glog,
                        state: g.states[inSlot], z: zIn, zStride: zStride,
                        normWeight: g.normWeight, out: s.outNorm32, rows: T,
                        deferred: .init(stateEnd: g.states[endSlot], replayLog: replayLog,
                                        replayCount: oldReplay, readBank: readBank))
                    g.lastVerifyUsedDeferred = true
                    g.lastVerifyPreBaseSlot = inSlot
                    g.lastVerifyLogStart = oldReplay
                    g.lastVerifyLogBank = readBank
                    g.lastVerifyRows = T
                    g.stateParity = endSlot
                    g.deferredBaseSlot = endSlot
                    g.replayBank = readBank
                    g.pendingReplayCount = 0
                }
            } else {
                let sp0 = g.stateParity & QWFourSlotRollbackRing.ringMask
                g.stateParity = (sp0 + T) & QWFourSlotRollbackRing.ringMask
                try QWGDNF32.encodeRecurrentRowsF32(enc, hal: hal, y: s.yDense32, betas: s.beta, glog: s.glog,
                                                    state: g.states[sp0], z: zIn, zStride: zStride,
                                                    normWeight: g.normWeight, out: s.outNorm32, rows: T,
                                                    ringBase: g.states[0], ringParity: sp0)
                g.lastVerifyUsedDeferred = false
            }
            barrier(enc)
        } else {
            if g.pendingReplayCount > 0, let replayLog = g.replayLog {
                let inSlot = g.deferredBaseSlot & QWFourSlotRollbackRing.ringMask
                let outSlot = inSlot == 0 ? 1 : 0
                try QWGDNF32.encodeRecurrentRowsF32(
                    enc, hal: hal, y: s.yDense32, betas: s.beta, glog: s.glog,
                    state: g.states[inSlot], z: s.outNorm32, zStride: g.vHeads * g.vDim,
                    normWeight: g.normWeight, out: s.outNorm32, rows: 0,
                    deferred: .init(stateEnd: g.states[outSlot], replayLog: replayLog,
                                    replayCount: g.pendingReplayCount, readBank: g.replayBank))
                g.stateParity = outSlot
                g.clearDeferredReplay()
                barrier(enc)
            }
            let p0 = g.convParity & QWFourSlotRollbackRing.ringMask
            let p1 = (p0 + 1) & QWFourSlotRollbackRing.ringMask
            let st = g.convState[p0], stNext = g.convState[p1]
            g.convParity = p1
            let interleaved = g.qkvZ != nil
            let xIn = interleaved ? s.qkvZ32 : s.qkv32
            let xStride = interleaved ? (CONV + VALUE) : CONV
            let zIn = interleaved ? view(s.qkvZ32, byteOffset: CONV * 4, count: T * (CONV + VALUE) - CONV, dtype: .f32) : s.z32
            let zStride = interleaved ? (CONV + VALUE) : VALUE
            let baStride = useFusedBA ? 2 * VH : VH
            let bIn = useFusedBA ? s.gdnBA : s.gdnB
            let aIn = useFusedBA
                ? view(s.gdnBA, byteOffset: VH * 4, count: T * baStride - VH, dtype: .f32)
                : s.gdnA
            try QWGDNF32.encodeConvPrepSeqF32(enc, hal: hal, x: xIn, w: g.conv, stIn: st, stOut: stNext,
                                              b: bIn, a: aIn, aLog: g.aLog, dtBias: g.dtBias,
                                              y: s.yDense32, glog: s.glog, beta: s.beta,
                                              rows: T, xStride: xStride, baStride: baStride)
            barrier(enc)
            let useNaxOut = tailMode == .full && hal.caps.supportsSimdgroupMMA && T >= 64
                && g.out.n % 64 == 0 && g.out.k % 64 == 0 && g.out.k <= s.width
            try QWGDNF32.encodeRecurrentSeqF32(enc, hal: hal, y: s.yDense32, betas: s.beta, glog: s.glog,
                                               state: g.state, z: zIn, normWeight: g.normWeight, out: s.outNorm32,
                                               tokens: T, convDim: CONV, vHeads: VH, zStride: zStride,
                                               out16: useNaxOut ? s.naxX16 : nil)
            barrier(enc)
        }
        if tailMode == .cacheOnly { return }
        if tailMode == .lastRowOnly && T > 1 {
            let r = T - 1
            let inLast = view(s.outNorm32, byteOffset: r * VALUE * 4, count: VALUE, dtype: .f32)
            let outLast = view(out, byteOffset: r * H * 4, count: H, dtype: .f32)
            try denseProj(enc, hal: hal, s: s, weight: g.out, x: inLast, y: outLast, rows: 1)
            barrier(enc)
            return
        }
        let useNaxOut = hal.caps.supportsSimdgroupMMA && T >= 64 && g.out.n % 64 == 0 && g.out.k % 64 == 0 && g.out.k <= s.width
        try denseProj(enc, hal: hal, s: s, weight: g.out, x: s.outNorm32, y: out, rows: T,
                      x16Precast: useNaxOut ? s.naxX16 : nil)
        barrier(enc)
    }

    /// One decode-path attention row (`row` of a row-tiled state; row 0 for T = 1). The K/V and index
    /// caches are absolute-indexed by `pos`; the new K/V goes at `pos`, QSA + sparse attention read `pos0`.
    /// Every scratch buffer is sliced to this row; output is the o_proj row f32 [hidden].
    static func attentionDecode(_ enc: any MTLComputeCommandEncoder, ctx: FNGPUContext, a: FNGPUAttnMixer,
                                c: FNGPUAttnDecodeState, pos: Int, out: QWTensorValue,
                                row: Int = 0) throws {
        let hal = ctx.hal
        let NH = a.heads, NKV = a.kvHeads, D = a.headDim, ROT = a.rotaryDim, ID = a.indexHeadDim
        let NI = a.indexHeads, BK = a.blockTopK, BN = a.bankRows, H = c.hidden
        let rRot = view(c.rot32, byteOffset: row * H * 4, count: H, dtype: .f32)
        let rSrc = view(c.src, byteOffset: row * BN * 4, count: BN, dtype: .f32)
        let rQ = view(c.q, byteOffset: row * NH * D * 4, count: NH * D, dtype: .f32)
        let rGate = view(c.gateF, byteOffset: row * NH * D * 4, count: NH * D, dtype: .f32)
        let hasQSA = a.hasQSA
        let rIdxQ = hasQSA ? view(c.idxQ, byteOffset: row * NI * ID * 4, count: NI * ID, dtype: .f32) : c.idxQ
        let rList = hasQSA ? view(c.list, byteOffset: row * BK * 4, count: BK, dtype: .i32) : c.list
        let rAttn = view(c.attnOut, byteOffset: row * NH * D * 4, count: NH * D, dtype: .f32)
        let rOut = view(out, byteOffset: row * H * 4, count: H, dtype: .f32)
        let cosP = view(c.cos, byteOffset: pos * ROT * 4, count: ROT, dtype: .f32)
        let sinP = view(c.sin, byteOffset: pos * ROT * 4, count: ROT, dtype: .f32)
        try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: a.bank, x: rRot, y: rSrc)
        barrier(enc)
        let needSelect = hasQSA && ((pos + 1) / a.compress > a.blockTopK)
        let idxKView: QWTensorValue? = hasQSA ? view(c.indexK, byteOffset: pos * ID * 2, count: ID, dtype: .f16) : nil
        let kv = c.kvViews(pos: pos, count: 1, kvHeads: NKV, headDim: D)
        try QWQSAEncoders.encodeAttnPrepF32(enc, hal: hal, src: rSrc, qNorm: a.qNorm, kNorm: a.kNorm, cos: cosP, sin: sinP,
                                       q: rQ, k: kv.k, v: kv.v,
                                       gate: rGate, rows: 1, heads: NH, kvHeads: NKV, rowStride: a.bankRows,
                                       idxK: needSelect ? nil : idxKView, ikOff: hasQSA ? a.ikOff : 0,
                                       kvMode: c.kvMode, kMeta: kv.kMeta, vMeta: kv.vMeta)
        if needSelect, let iqNorm = a.iqNorm, let idxK = idxKView {
            try QWQSAEncoders.encodeIndexPrep(enc, hal: hal, src: rSrc, iqNorm: iqNorm, cos: cosP, sin: sinP, idxQ: rIdxQ,
                                         idxK: idxK, rows: 1, rowStride: a.bankRows, iqOff: a.iqOff, ikOff: a.ikOff)
        }
        barrier(enc)
        if hasQSA && (pos + 1) % a.compress == 0, let ikNorm = a.ikNorm {
            let b = (pos + 1) / a.compress - 1
            try QWQSAEncoders.encodeIndexPool(enc, hal: hal,
                                         idxK: view(c.indexK, byteOffset: b * a.compress * ID * 2, count: a.compress * ID, dtype: .f16),
                                         ikNorm: ikNorm,
                                         bcos: view(c.bcos, byteOffset: b * ROT * 4, count: ROT, dtype: .f32),
                                         bsin: view(c.bsin, byteOffset: b * ROT * 4, count: ROT, dtype: .f32),
                                         pooled: view(c.pooled, byteOffset: b * ID * 2, count: ID, dtype: .f16),
                                         blocks: 1, compress: a.compress)
            if let clusters = c.lsaClusters {
                _ = try QWQSAEncoders.encodeLSAClusterRange(enc, hal: hal, pooled: c.pooled, clusters: clusters,
                                                       pos0: pos, count: 1, indexDim: ID)
            }
            if needSelect { barrier(enc) }
        }
        if needSelect {
            let maxBlocks = max(1, c.qsaScores.shape.elementCount / max(1, c.rows))
            let rScores = view(c.qsaScores, byteOffset: row * maxBlocks * 4, count: maxBlocks, dtype: .i32)
            let partOff = row < min(c.rows, 8) ? (row * 4096) : 0
            let rPartS: QWTensorValue? = row < min(c.rows, 8)
                ? view(c.qsaTopKPartScores, byteOffset: partOff * 4, count: 4096, dtype: .i32) : nil
            let rPartI: QWTensorValue? = row < min(c.rows, 8)
                ? view(c.qsaTopKPartIdx, byteOffset: partOff * 4, count: 4096, dtype: .i32) : nil
            try QWQSAEncoders.encodeQSASelect(enc, hal: hal, idxQ: rIdxQ, pooled: c.pooled, list: rList, rows: 1,
                                         blockTopK: a.blockTopK, pos0: pos, scores: rScores,
                                         lsaClusters: c.lsaClusters, partScores: rPartS, partIdx: rPartI)
            barrier(enc)
        }
        let partOSlice: QWTensorValue? = row < min(c.rows, 8)
            ? view(c.splitPartO, byteOffset: row * NH * c.maxSplits * D * 4, count: NH * c.maxSplits * D, dtype: .f32)
            : nil
        let partMLSlice: QWTensorValue? = row < min(c.rows, 8)
            ? view(c.splitPartML, byteOffset: row * NH * c.maxSplits * 2 * 4, count: NH * c.maxSplits * 2, dtype: .f32)
            : nil
        try QWQSAEncoders.encodeAttnSparseGatedF32(enc, hal: hal, q: rQ, k: c.k, v: c.v, gate: rGate, list: rList,
                                              out: rAttn, rows: 1, heads: NH, kvHeads: NKV, pos0: pos,
                                              kvMode: c.kvMode, kMeta: c.kMeta, vMeta: c.vMeta,
                                              splitPartO: partOSlice, splitPartML: partMLSlice,
                                              maxSplits: c.maxSplits)
        barrier(enc)
        try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: a.oProj, x: rAttn, y: rOut)
        barrier(enc)
    }

    static func probeQSAMassIfNeeded(
        slot: FNGPUDecodeStack.Slot,
        layerIndex: Int,
        totalLayers: Int,
        pos: Int,
        ctx: FNGPUContext,
        cb: inout any MTLCommandBuffer,
        enc: inout any MTLComputeCommandEncoder,
        openEnc: inout (any MTLComputeCommandEncoder)?,
        cbs: inout [any MTLCommandBuffer]
    ) throws {
        guard case .attention(let a) = slot.weights.mixer, let c = slot.attn,
              a.hasQSA, ((pos + 1) / a.compress > a.blockTopK),
              QWLSAExactMassProbe.shouldProbe(arch: "qsa", layerIndex: layerIndex, totalLayers: totalLayers, pos: pos) else {
            return
        }
        openEnc = nil
        ctx.hal.end(cb, enc)
        cbs.append(cb)
        cb.waitUntilCompleted()
        if cb.status != .completed || cb.error != nil {
            throw ctx.hal.annotatedCommandBufferError(cb, context: "qsa mass probe flush L\(layerIndex)")
        }
        let kvModeRaw: Int = switch c.kvMode {
        case .f32: 0
        case .f16: 1
        case .q8:  2
        case .q4:  3
        }
        QWLSAExactMassProbe.probeQSA(
            layerIndex: layerIndex, pos: pos, qHeads: a.heads, kvHeads: a.kvHeads,
            headDim: a.headDim, compress: a.compress, blockTopK: a.blockTopK,
            kvModeRaw: kvModeRaw, q: c.q, k: c.k, kMeta: c.kMeta, list: c.list
        )
        guard let nextPair = ctx.hal.beginUnretained(.concurrent) else {
            throw NSError(domain: "FNGPUDecodeStack", code: 2, userInfo: [NSLocalizedDescriptionKey: "no command buffer after qsa mass probe"])
        }
        cb = nextPair.0
        enc = nextPair.1
        openEnc = enc
    }

    /// Verify rows of a full-attention layer: rows t = 0..<T sit at positions pos + t. Projections, K/V/index
    /// writes, sparse attention and o_proj run once for all rows; index pooling runs per completed block.
    static func attentionDecodeRows(_ enc: any MTLComputeCommandEncoder, ctx: FNGPUContext, a: FNGPUAttnMixer,
                                    c: FNGPUAttnDecodeState, pos: Int, out: QWTensorValue, rows T: Int) throws {
        let hasQSA = a.hasQSA
        let needFirst = hasQSA && ((pos + 1) / a.compress > a.blockTopK)
        let needLast = hasQSA && ((pos + T) / a.compress > a.blockTopK)
        if T == 1 || (needFirst != needLast) {
            for t in 0..<T {
                try attentionDecode(enc, ctx: ctx, a: a, c: c, pos: pos + t, out: out, row: t)
            }
            return
        }
        let needSelect = needFirst
        let hal = ctx.hal
        let NH = a.heads, NKV = a.kvHeads, D = a.headDim, ROT = a.rotaryDim, ID = a.indexHeadDim
        let cosView = view(c.cos, byteOffset: pos * ROT * 4, count: T * ROT, dtype: .f32)
        let sinView = view(c.sin, byteOffset: pos * ROT * 4, count: T * ROT, dtype: .f32)
        let idxKView: QWTensorValue? = hasQSA ? view(c.indexK, byteOffset: pos * ID * 2, count: T * ID, dtype: .f16) : nil
        let kv = c.kvViews(pos: pos, count: T, kvHeads: NKV, headDim: D)
        try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: a.bank, x: c.rot32, y: c.src, rows: T)
        barrier(enc)
        try QWQSAEncoders.encodeAttnPrepF32(enc, hal: hal, src: c.src, qNorm: a.qNorm, kNorm: a.kNorm,
                                       cos: cosView, sin: sinView,
                                       q: c.q, k: kv.k, v: kv.v,
                                       gate: c.gateF, rows: T, heads: NH, kvHeads: NKV, rowStride: a.bankRows,
                                       idxK: needSelect ? nil : idxKView,
                                       ikOff: hasQSA ? a.ikOff : 0,
                                       kvMode: c.kvMode, kMeta: kv.kMeta, vMeta: kv.vMeta)
        if needSelect, let iqNorm = a.iqNorm, let idxK = idxKView {
            try QWQSAEncoders.encodeIndexPrep(enc, hal: hal, src: c.src, iqNorm: iqNorm, cos: cosView, sin: sinView,
                                         idxQ: c.idxQ, idxK: idxK, rows: T, rowStride: a.bankRows,
                                         iqOff: a.iqOff, ikOff: a.ikOff)
        }
        barrier(enc)
        let b0 = pos / a.compress, b1 = (pos + T) / a.compress, newBlocks = hasQSA ? (b1 - b0) : 0
        if newBlocks > 0, let ikNorm = a.ikNorm {
            try QWQSAEncoders.encodeIndexPool(enc, hal: hal,
                                         idxK: view(c.indexK, byteOffset: b0 * a.compress * ID * 2, count: newBlocks * a.compress * ID, dtype: .f16),
                                         ikNorm: ikNorm,
                                         bcos: view(c.bcos, byteOffset: b0 * ROT * 4, count: newBlocks * ROT, dtype: .f32),
                                         bsin: view(c.bsin, byteOffset: b0 * ROT * 4, count: newBlocks * ROT, dtype: .f32),
                                         pooled: view(c.pooled, byteOffset: b0 * ID * 2, count: newBlocks * ID, dtype: .f16),
                                         blocks: newBlocks, compress: a.compress)
            if let clusters = c.lsaClusters {
                _ = try QWQSAEncoders.encodeLSAClusterRange(enc, hal: hal, pooled: c.pooled, clusters: clusters,
                                                       pos0: pos, count: T, indexDim: ID)
            }
            if needSelect { barrier(enc) }
        }
        if needSelect {
            try QWQSAEncoders.encodeQSASelect(enc, hal: hal, idxQ: c.idxQ, pooled: c.pooled, list: c.list, rows: T,
                                         blockTopK: a.blockTopK, pos0: pos, scores: c.qsaScores,
                                         lsaClusters: c.lsaClusters,
                                         partScores: c.qsaTopKPartScores, partIdx: c.qsaTopKPartIdx)
            barrier(enc)
        }
        let useSplitBuf = T <= min(c.rows, 8) || !a.hasQSA
        try QWQSAEncoders.encodeAttnSparseGatedF32(enc, hal: hal, q: c.q, k: c.k, v: c.v, gate: c.gateF, list: c.list,
                                              out: c.attnOut, rows: T, heads: NH, kvHeads: NKV, pos0: pos,
                                              kvMode: c.kvMode, kMeta: c.kMeta, vMeta: c.vMeta,
                                              splitPartO: useSplitBuf ? c.splitPartO : nil,
                                              splitPartML: useSplitBuf ? c.splitPartML : nil,
                                              maxSplits: c.maxSplits,
                                              unionPacked: useSplitBuf ? c.qsaUnionPacked : nil,
                                              unionCnt: useSplitBuf ? c.qsaUnionCnt : nil,
                                              blockTopK: a.blockTopK,
                                              compress: a.compress)
        barrier(enc)
        try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: a.oProj, x: c.attnOut, y: out, rows: T)
        barrier(enc)
    }

    static func moe(_ enc: inout any MTLComputeCommandEncoder, ctx: FNGPUContext, m: FNGPUMoE, s: FNGPUScratch,
                    mixed: QWTensorValue, out: QWTensorValue, rows: Int? = nil,
                    cb: (any MTLCommandBuffer)? = nil,
                    coldCtx: FNGPUColdContext? = nil) throws {
        let T = rows ?? s.T
        if m.coldStreamer != nil {
            guard let coldCtx else {
                throw QWEngineDriverError.state("cold MoE layer requires FNGPUColdContext")
            }
            coldCtx.enc = enc
            try coldCtx.encodeColdMoE(ctx: ctx, m: m, s: s, mixed: mixed, out: out, rows: T)
            enc = coldCtx.enc
            return
        }
        let weights = QWMoEOperator.Weights(
            router: m.gateAndSharedBF16,
            decodeRouterOverride: QWGemm.encodeFnRouterBF16Decode,
            gateUp: m.gateUp,
            down: m.down,
            sharedGateUp: m.sharedGateUp,
            sharedDown: m.sharedDown,
            sharedGateScalar: m.sharedGateScalar,
            latentD: m.latentD,
            latentU: m.latentU,
            latentLabels: m.latentLabels,
            numLatentGroups: m.numLatentGroups,
            latentDim: m.latentDim,
            hidden: s.hidden,
            experts: m.experts,
            topK: m.topK,
            intermediate: m.intermediate,
            sharedIntermediate: m.sharedIntermediate,
            normTopK: true,
            reuseExpertsAcrossTokens: false,
            fpGateUp: m.fpGateUp,
            fpUp: m.fpUp,
            fpDown: m.fpDown,
            exactFP32Router: m.exactFP32Router
        )
        let needCompactActive = m.gateUp.isInt8NAX || m.down.isInt8NAX || m.gateUp.isSWAR || m.down.isSWAR
        let scratch = QWMoEOperator.Scratch(
            xRot32: s.rot32, xPlain32: mixed,
            logits: s.logits, idx: s.idx, wts: s.wRoute,
            gu32: s.gu32, act32: s.act32,
            guSh32: s.guSh32, actSh32: s.actSh32,
            shared: s.sh, gate: s.sg,
            expOff: s.expOff, sortedPair: s.sortedPair,
            sortedTok: s.sortedTok, invPerm: s.invPerm,
            tileE: s.tileE, tileR: s.tileR, tileCount: s.tileCount,
            gu16: s.gu, dnHi: s.dnHi, dnAcc: s.dnAcc,
            naxX16: s.naxX16, naxY16: s.naxY16,
            groupIds: s.groupIds, onesRoute: s.onesRoute,
            xLatent32: s.xLatent32, xLatent16: s.xLatent16,
            zLatent32: s.zLatent32,
            latentStage1Plan: s.latentStage1Plan,
            latentStage4Plan: s.latentStage4Plan,
            maxTileWidth: s.width,
            activeExperts: needCompactActive ? s.activeExperts : nil,
            activeIndirect: needCompactActive ? s.activeIndirect : nil
        )
        let rotateFn: ((inout any MTLComputeCommandEncoder) throws -> Void)? =
            cb.map { buf in { try ctx.hal.rotateEncoder(buf, &$0) } }
        let usePrecast16 = (m.fpGateUp == nil && m.gateUp.containerKind != .bf16 && T >= 64
            && m.gateUp.isRotated == ctx.hal.weightBasis.rotatesActivations)
        try QWMoEOperator.encodeResident(
            &enc, hal: ctx.hal, weights: weights, scratch: scratch,
            input: .f32PreRotated(plain: mixed, rotated: s.rot32, prefillPrecast16: usePrecast16 ? s.naxX16 : nil),
            out32: out, rows: T, supportsGroupedNaxPrefill: true, concurrentBarriers: true,
            rotateEncoder: rotateFn
        )
    }

    /// One decoder layer: stream in (f32 [T, W]) -> stream out. PLE (when present) runs first, then attention-side HC and mixer,
    /// injection, MLP-side HC and MoE, second injection. With `attnState` set, attention is the cached decode step at `pos`.
    public static func layer(_ enc: any MTLComputeCommandEncoder, ctx: FNGPUContext, layer L: FNGPULayerWeights,
                             s: FNGPUScratch, stream: QWTensorValue, out: QWTensorValue,
                             attnState: FNGPUAttnDecodeState? = nil, pos: Int = 0,
                             inInject: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? = nil,
                             deferOutInject: Bool = false,
                             onAttnMixed: ((_ enc: any MTLComputeCommandEncoder, _ mixedA: QWTensorValue) -> Void)? = nil,
                             plePreRotated: Bool = false) throws {
        var active = enc
        try layerInOut(&active, ctx: ctx, layer: L, s: s, stream: stream, out: out,
                       attnState: attnState, pos: pos, inInject: inInject,
                       deferOutInject: deferOutInject, onAttnMixed: onAttnMixed,
                       plePreRotated: plePreRotated, coldCtx: nil)
    }

    static func layerInOut(_ enc: inout any MTLComputeCommandEncoder, ctx: FNGPUContext, layer L: FNGPULayerWeights,
                           s: FNGPUScratch, stream: QWTensorValue, out: QWTensorValue,
                           attnState: FNGPUAttnDecodeState? = nil, pos: Int = 0,
                           inInject: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? = nil,
                           deferOutInject: Bool = false,
                           onAttnMixed: ((_ enc: any MTLComputeCommandEncoder, _ mixedA: QWTensorValue) -> Void)? = nil,
                           plePreRotated: Bool = false,
                           coldCtx: FNGPUColdContext? = nil) throws {
        let hal = ctx.hal
        var h = stream
        var attnInject = inInject
        if let p = L.ple {
            try QWPLEOperator.encode(enc, hal: hal, p: p, s: s, stream: stream, out: s.h,
                                     inInject: attnInject, plePreRotated: plePreRotated)
            attnInject = nil; h = s.h
        }
        try QWHCOperator.encodeMix(enc, hal: hal, hc: L.attnHC, s: s, stream: h, mixed: s.mixedA, inj: s.injA,
                                   rotMixed: attnState?.rot32,
                                   injectBase: attnInject?.base, injectSrc: attnInject?.src, injectScale: attnInject?.scale)
        onAttnMixed?(enc, s.mixedA)
        switch L.mixer {
        case .gdn(let g):
            try gdn(enc, ctx: ctx, g: g, s: s, mixed: s.mixedA, out: s.oG)
        case .attention(let a):
            if let c = attnState {
                // One decode row per token: row t attends causally at absolute position pos + t.
                try QWQSAOperator.encodeDecodeRows(enc, ctx: ctx, a: a, c: c, pos: pos, out: s.oG, rows: s.T)
            }
        }
        try QWHCOperator.encodeMix(enc, hal: hal, hc: L.mlpHC, s: s, stream: s.h2, mixed: s.mixedB, inj: s.injB,
                                   injectBase: h, injectSrc: s.oG, injectScale: s.injA)
        try ffn(&enc, ctx: ctx, ffn: L.ffn, s: s, mixed: s.mixedB, out: s.moeOut, coldCtx: coldCtx)
        if !deferOutInject {
            try QWHCOperator.encodeInject(enc, hal: hal, base: s.h2, src: s.moeOut, scale: s.injB,
                                          out: out, rows: s.T, hidden: s.hidden, hc: s.hc)
        }
    }
}
