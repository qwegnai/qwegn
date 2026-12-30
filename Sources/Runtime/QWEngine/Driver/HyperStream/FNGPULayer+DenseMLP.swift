// FNGPULayer+DenseMLP.swift — Dense SwiGLU MLP execution and FFN dispatch for HyperStream trunks.
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWQuant

extension FNGPULayerPasses {
    static func canUseDenseFusedSwiGLUNax(hal: QWHal, m: FNGPUDenseMLP, rows T: Int) -> Bool {
        hal.caps.supportsSimdgroupMMA
            && T >= 64
            && m.gateUp.containerKind != .bf16
            && m.down.containerKind != .bf16
            && m.gateUp.k % 64 == 0
            && m.intermediate % 64 == 0
            && QWGemm.supportsDenseSwiGLUNax(m.gateUp, useNAX: hal.caps.isMetal4TensorCapable)
    }

    static func ffn(_ enc: inout any MTLComputeCommandEncoder, ctx: FNGPUContext, ffn: FNGPUFFN, s: FNGPUScratch,
                    mixed: QWTensorValue, out: QWTensorValue, rows: Int? = nil,
                    x16Precast: QWTensorValue? = nil, cb: (any MTLCommandBuffer)? = nil,
                    coldCtx: FNGPUColdContext? = nil,
                    stage: ((String, inout any MTLComputeCommandEncoder) throws -> Void)? = nil) throws {
        switch ffn {
        case .moe(let m):
            try moe(&enc, ctx: ctx, m: m, s: s, mixed: mixed, out: out, rows: rows, cb: cb,
                    coldCtx: coldCtx, stage: stage)
        case .dense(let d):
            try denseMLP(enc, ctx: ctx, m: d, s: s, mixed: mixed, out: out, rows: rows, x16Precast: x16Precast)
        }
    }

    public static func denseMLP(_ enc: any MTLComputeCommandEncoder, ctx: FNGPUContext, m: FNGPUDenseMLP,
                                s: FNGPUScratch, mixed: QWTensorValue, out: QWTensorValue,
                                rows: Int? = nil, x16Precast: QWTensorValue? = nil) throws {
        let hal = ctx.hal
        let T = rows ?? s.T
        let I = m.intermediate
        guard T > 0, I > 0 else { return }

        if canUseDenseFusedSwiGLUNax(hal: hal, m: m, rows: T) {
            let x16: QWTensorValue
            if let pre = x16Precast {
                x16 = pre.slice(byteOffset: 0, count: T * m.gateUp.k, dtype: .f16)
            } else {
                x16 = view(s.naxX16, byteOffset: 0, count: T * m.gateUp.k, dtype: .f16)
                try QWGemm.encodeCast(enc, hal: hal, x32: s.rot32, y16: x16, count: T * m.gateUp.k)
                barrier(enc)
            }
            let act16 = view(s.dnHi, byteOffset: 0, count: T * I, dtype: .f16)
            try QWGemm.encodeDenseSwiGLUNax(enc, hal: hal, weight: m.gateUp, x16: x16, out16: act16,
                                            rows: T, intermediate: I)
            barrier(enc)
            try QWGemm.encodeNaxF32(enc, hal: hal, weight: m.down, x16: act16, y16: act16, y32: out, rows: T)
            barrier(enc)
            return
        }

        if m.gateUp.containerKind == .bf16 || m.down.containerKind == .bf16 {
            let gateIn = (m.gateUp.containerKind == .bf16) ? mixed : s.rot32
            let gatePrecast: QWTensorValue? = (m.gateUp.containerKind == .bf16) ? nil : x16Precast
            try denseProj(enc, hal: hal, s: s, weight: m.gateUp, x: gateIn, y: s.gu32, rows: T, x16Precast: gatePrecast)
            barrier(enc)
            let rotDown = (m.down.containerKind != .bf16) && hal.weightBasis.rotatesActivations
            try QWGemmFP.encodeSwiGLUSoftcap(
                enc, hal: hal,
                gu: QWFPBufferSlice(s.gu32), act: QWFPBufferSlice(s.act32),
                rows: T, intermediate: I,
                inDtype: .f32, outDtype: .f32,
                rotateFwht32: rotDown
            )
            barrier(enc)
            try denseProj(enc, hal: hal, s: s, weight: m.down, x: s.act32, y: out, rows: T)
            barrier(enc)
            return
        }

        let useGatePrecast = hal.caps.supportsSimdgroupMMA && T >= 64 && m.gateUp.k % 64 == 0
        try denseProj(enc, hal: hal, s: s, weight: m.gateUp, x: s.rot32, y: s.gu32, rows: T,
                      x16Precast: useGatePrecast ? x16Precast : nil)
        barrier(enc)
        let useDownNax = hal.caps.supportsSimdgroupMMA && T >= 64 && I % 64 == 0
        let act16: QWTensorValue? = useDownNax ? view(s.dnHi, byteOffset: 0, count: T * I, dtype: .f16) : nil
        try QWGemm.encodeSiluMulF32(enc, hal: hal, gu: s.gu32, act: s.act32, rows: T, intermediate: I, act16: act16)
        barrier(enc)
        if let a16 = act16 {
            try QWGemm.encodeNaxF32(enc, hal: hal, weight: m.down, x16: a16, y16: a16, y32: out, rows: T)
        } else {
            try denseProj(enc, hal: hal, s: s, weight: m.down, x: s.act32, y: out, rows: T)
        }
        barrier(enc)
    }
}
