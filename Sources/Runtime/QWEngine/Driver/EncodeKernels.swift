// EncodeKernels.swift — QWEngineDriver EncodeKernels family (split from QWEngineDriver.swift; same-module extension).
import Foundation
import Darwin
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWNorm
import QWRope
import QWKV
import QWAttn
import QWGDN
import QWHead
import QWMTP
import QWQuant

extension QWEngineDriver {
    /// A path that reads the INCUMBENT's container must REFUSE the family's,
    /// by name: the two layouts differ, and the incumbent's kernel would read
    /// the family's blocks as if they were its own.
    static func requireIncumbentContainer(_ view: QWWeightView, _ what: String) throws {
        guard view.isIncumbentContainer else {
            throw QWEngineDriverError.state(
                "\(what) reads the incumbent's container, and this view is in the "
                + "size-preserving family")
        }
    }

    func encodeGemvH16(_ enc: any MTLComputeCommandEncoder, pso: any MTLComputePipelineState,
                               n: Int, k: Int, x: QWTensorValue, wQ4: QWWeightView,
                               y16: QWTensorValue, y32: QWTensorValue?) {
        QWGemm.encodeGemvH16(enc, pso: pso, n: n, k: k, x: x, wQ4: wQ4, y16: y16, y32: y32)
    }

    static func resolveWeightPSO(
        for wQ4: QWWeightView,
        weightFormat: QWWeightFormat,
        hal: QWHal,
        defaultPSO: (any MTLComputePipelineState)?,
        opName: String,
        incumbentKernel: String,
        swigluClamp: QWSwiGLUClampSpec? = nil,
        aqSingleRow: Bool = false,
        aqKernel: () -> String?
    ) throws -> any MTLComputePipelineState {
        let matchesDefault = swigluClamp == nil
            && wQ4.isIncumbentContainer == weightFormat.denseIsIncumbentContainer
            && wQ4.bits == weightFormat.bits
            && wQ4.groupSize == weightFormat.groupSize
            && wQ4.isSHVQ == weightFormat.denseIsSHVQ
        if matchesDefault, let defaultPSO { return defaultPSO }
        let name = wQ4.isIncumbentContainer ? incumbentKernel : aqKernel()
        guard let kernelName = name else {
            throw QWEngineDriverError.unsupportedModel(
                "no \(opName) kernel for \(wQ4.bits)-bit group \(wQ4.groupSize)")
        }
        return try hal.pipeline(
            kernelName,
            swigluClamp: swigluClamp,
            aqSingleRow: aqSingleRow && !wQ4.isIncumbentContainer
        )
    }

    /// Selects rows4 / rows2 / rows1 dispatch for incumbent HQ4 decode GEMVs on M1-M4 (`!isMetal4TensorCapable`).
    static func selectIncumbentGemvRowsMode(
        n: Int, isMetal4TensorCapable: Bool, gpuCores: Int
    ) -> (nArg: Int, tgCount: Int) {
        QWGemm.selectIncumbentGemvRowsMode(
            n: n, isMetal4TensorCapable: isMetal4TensorCapable, gpuCores: gpuCores)
    }

    func gemvH16T4(_ enc: any MTLComputeCommandEncoder,
                   n: Int, k: Int, x: QWTensorValue, gs: QWTensorValue,
                   wQ4: QWWeightView, y16: QWTensorValue, y32: QWTensorValue? = nil) throws {
        _ = gs
        if y32 != nil {
            // The dual-store kernel writes f32 and f16 from one launch, and
            // the family has no twin for it — its decode GEMV writes f16 only.
            try Self.requireIncumbentContainer(wQ4, "the dual-store decode GEMV")
        }
        if wQ4.isSWAR {
            try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: wQ4, x: x, y: y16, rows: 1, nOverride: n)
            return
        }
        if wQ4.isInt8NAX {
            try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: wQ4, x: x, y: y16, rows: 1, nOverride: n)
            return
        }
        let pso: any MTLComputePipelineState
        if y32 != nil {
            pso = psoGEMVDxH16DualT4
        } else {
            pso = try Self.resolveWeightPSO(
                for: wQ4, weightFormat: weightFormat, hal: hal,
                defaultPSO: psoGEMVDxH16T4, opName: "decode GEMV",
                incumbentKernel: "qwg_gemv_q4g_dx_h16_t4",
                aqSingleRow: true,
                aqKernel: { QWGemmAQ.decodeKernelName(bits: wQ4.bits, group: wQ4.groupSize, isSHVQ: wQ4.isSHVQ) }
            )
        }
        QWGemm.encodeGemvH16T4(enc, hal: hal, pso: pso, n: n, k: k, x: x, wQ4: wQ4, y16: y16, y32: y32)
    }

    func gemvH16GdnInProjT4(_ enc: any MTLComputeCommandEncoder,
                            n: Int, k: Int, x: QWTensorValue, gs: QWTensorValue,
                            wQ4: QWWeightView, y16: QWTensorValue, y32: QWTensorValue? = nil,
                            aLog: QWTensorValue, dtBias: QWTensorValue,
                            betas: QWTensorValue, glog: QWTensorValue) throws {
        _ = gs
        if wQ4.isInt8NAX {
            let aRow0 = geometry.gdnQKVChannels + geometry.gdnZChannels
            try QWGemmW4A8.encodeGdnInProjDecode(
                enc, hal: hal, weight: wQ4, x: x, y16: y16, y32: y32,
                aLog: aLog, dtBias: dtBias, betas: betas, glog: glog,
                rows: 1, totalN: n, aRow0: aRow0, vHeads: geometry.gdnVHeads
            )
            return
        }
        let pso = try Self.resolveWeightPSO(
            for: wQ4, weightFormat: weightFormat, hal: hal,
            defaultPSO: psoGEMVDxH16GdnInProjT4, opName: "GDN decode",
            incumbentKernel: "qwg_gemv_q4g_dx_h16_gdn_inproj_t4",
            aqSingleRow: true,
            aqKernel: { QWGemmAQ.gdnInProjDecodeKernelName(bits: wQ4.bits, group: wQ4.groupSize, isSHVQ: wQ4.isSHVQ) }
        )
        QWGemm.encodeGemvH16GdnInProjT4(
            enc, hal: hal, pso: pso, n: n, k: k, x: x, wQ4: wQ4,
            y16: y16, y32: y32, aLog: aLog, dtBias: dtBias, betas: betas, glog: glog)
    }

    @discardableResult
    func gemmBatchedH16(_ enc: any MTLComputeCommandEncoder,
                        m: Int, n: Int, k: Int,
                        x: QWTensorValue, wQ4: QWWeightView,
                        y16: QWTensorValue,
                        xStride: Int? = nil, yStride: Int? = nil,
                        y32Out: QWTensorValue? = nil,
                        skipQuantA8: Bool = false,
                        quantLease: QWA8QuantLease? = nil) throws -> QWA8QuantLease? {
        if wQ4.isSWAR {
            let target = y32Out ?? y16
            try QWGemmSWAR.encodeProjection(
                enc, hal: hal, weight: wQ4, x: x, y: target,
                rows: m, nOverride: n, xStride: xStride, yStride: yStride
            )
            return nil
        }
        if wQ4.isInt8NAX {
            let target = y32Out ?? y16
            return try QWGemmW4A8.encodeProjection(
                enc, hal: hal, weight: wQ4, x: x, y: target,
                rows: m, nOverride: n, xStride: xStride, yStride: yStride,
                skipQuantA8: skipQuantA8,
                quantLease: quantLease
            )
        }
        if wQ4.containerKind == .bf16 {
            let inDt = QWFPElemDtype(qwdType: x.shape.dtype) ?? .f16
            let target = y32Out ?? y16
            let outDt: QWFPElemDtype = (y32Out != nil) ? .f32 : (QWFPElemDtype(qwdType: y16.shape.dtype) ?? .f16)
            try QWGemmFP.encodeBF16(
                enc, hal: hal,
                weight: QWGemmFP.BF16Bank(weights: wQ4.blocks, n: n, k: k),
                x: QWFPBufferSlice(x), y: QWFPBufferSlice(target),
                m: m, inDtype: inDt, outDtype: outDt,
                strideX: xStride, strideY: yStride)
            return nil
        }
        if let y32Out, xStride == nil, yStride == nil,
           wQ4.containerKind != .f16, wQ4.n == n, wQ4.k == k, wQ4.k % 64 == 0,
           hal.caps.supportsSimdgroupMMA {
            try QWGemm.encodeNaxF32(enc, hal: hal, weight: wQ4, x16: x, y16: x, y32: y32Out, rows: m)
            return nil
        }
        let useNAX = hal.caps.isMetal4TensorCapable
        guard hal.caps.supportsSimdgroupMMA else {
            throw QWEngineDriverError.unsupportedModel("prefill H16 GEMM requires Apple7+ simdgroup or Apple10+ NAX hardware")
        }
        let pso = try Self.resolveWeightPSO(
            for: wQ4, weightFormat: weightFormat, hal: hal,
            defaultPSO: psoGemmBatchedH16, opName: "prefill GEMM",
            incumbentKernel: useNAX ? "qwg_gemm_q4g_h16" : "qwg_gemm_q4g_sg",
            aqKernel: { QWGemmAQ.gemmKernelName(bits: wQ4.bits, group: wQ4.groupSize, isSHVQ: wQ4.isSHVQ, useNAX: useNAX) }
        )
        QWGemm.encodeBatchedH16(
            enc, hal: hal, pso: pso, m: m, n: n, k: k,
            x: x, wQ4: wQ4, y16: y16, xStride: xStride, yStride: yStride)
        if let y32Out {
            try QWGemm.encodeCastF16ToF32(enc, hal: hal, x16: y16, y32: y32Out, count: m * n)
        }
        return nil
    }

    @discardableResult
    func gemmBatchedH16SwiGLU(_ enc: any MTLComputeCommandEncoder,
                              m: Int, i: Int, k: Int,
                              x: QWTensorValue, wQ4: QWWeightView,
                              out16: QWTensorValue,
                              xStride: Int? = nil, yStride: Int? = nil,
                              swigluClamp: QWSwiGLUClampSpec? = nil,
                              skipQuantA8: Bool = false,
                              quantLease: QWA8QuantLease? = nil) throws -> QWA8QuantLease? {
        if wQ4.isSWAR {
            try QWGemmSWAR.encodeSwiGLU(
                enc, hal: hal, weight: wQ4, x: x, out16: out16,
                rows: m, intermediate: i, xStride: xStride, yStride: yStride,
                swigluClamp: swigluClamp
            )
            return nil
        }
        if wQ4.isInt8NAX {
            return try QWGemmW4A8.encodeSwiGLU(
                enc, hal: hal, weight: wQ4, x: x, out16: out16,
                rows: m, intermediate: i, xStride: xStride, yStride: yStride,
                swigluClamp: swigluClamp, skipQuantA8: skipQuantA8,
                quantLease: quantLease
            )
        }
        let useNAX = hal.caps.isMetal4TensorCapable
        guard hal.caps.supportsSimdgroupMMA else {
            throw QWEngineDriverError.unsupportedModel("fused SwiGLU GEMM requires Apple7+ simdgroup or Apple10+ NAX hardware")
        }
        let pso = try Self.resolveWeightPSO(
            for: wQ4, weightFormat: weightFormat, hal: hal,
            defaultPSO: psoGemmBatchedH16SwiGLU, opName: "fused SwiGLU GEMM",
            incumbentKernel: useNAX ? "qwg_gemm_q4g_h16_swiglu" : "qwg_gemm_q4g_sg_swiglu",
            swigluClamp: swigluClamp,
            aqKernel: { QWGemmAQ.swigluGemmKernelName(bits: wQ4.bits, group: wQ4.groupSize, isSHVQ: wQ4.isSHVQ, useNAX: useNAX) }
        )
        QWGemm.encodeBatchedH16SwiGLU(
            enc, hal: hal, pso: pso, m: m, i: i, k: k,
            x: x, wQ4: wQ4, out16: out16, xStride: xStride, yStride: yStride)
        return nil
    }

    func gemmBatchedH16GdnInProj(_ enc: any MTLComputeCommandEncoder,
                                 m: Int, n: Int, k: Int,
                                 x: QWTensorValue, wQ4: QWWeightView,
                                 qkv16: QWTensorValue, z16: QWTensorValue, y32: QWTensorValue) throws {
        if wQ4.isInt8NAX {
            try QWGemmW4A8.encodeGdnInProjPrefill(
                enc, hal: hal, weight: wQ4, x: x, qkv16: qkv16, z16: z16, y32: y32,
                rows: m, totalN: n, qkvChannels: geometry.gdnQKVChannels, zChannels: geometry.gdnZChannels
            )
            return
        }
        if wQ4.containerKind == .bf16 {
            let qkvC = geometry.gdnQKVChannels
            let zC = geometry.gdnZChannels
            let abCols = n - qkvC - zC
            let inDt = QWFPElemDtype(qwdType: x.shape.dtype) ?? .f16
            let wSlice = QWFPBufferSlice(wQ4.blocks)
            let xSlice = QWFPBufferSlice(x)
            try QWGemmFP.encodeBF16(
                enc, hal: hal,
                weight: QWGemmFP.BF16Bank(weights: wSlice.slice(byteOffset: 0, bytes: qkvC * k * 2), n: qkvC, k: k),
                x: xSlice, y: QWFPBufferSlice(qkv16), m: m, inDtype: inDt, outDtype: .f16)
            try QWGemmFP.encodeBF16(
                enc, hal: hal,
                weight: QWGemmFP.BF16Bank(weights: wSlice.slice(byteOffset: qkvC * k * 2, bytes: zC * k * 2), n: zC, k: k),
                x: xSlice, y: QWFPBufferSlice(z16), m: m, inDtype: inDt, outDtype: .f16)
            if abCols > 0 {
                try QWGemmFP.encodeBF16(
                    enc, hal: hal,
                    weight: QWGemmFP.BF16Bank(
                        weights: wSlice.slice(byteOffset: (qkvC + zC) * k * 2, bytes: abCols * k * 2),
                        n: abCols, k: k),
                    x: xSlice, y: QWFPBufferSlice(y32), m: m, inDtype: inDt, outDtype: .f32)
            }
            return
        }
        guard let pso = psoGemmBatchedH16GdnInProj else {
            preconditionFailure("GDN in-proj batched GEMM requires Apple7+ simdgroup or Apple10+ NAX hardware")
        }
        QWGemm.encodeBatchedH16GdnInProj(
            enc, hal: hal, pso: pso, m: m, n: n, k: k,
            qkvChannels: geometry.gdnQKVChannels, zChannels: geometry.gdnZChannels,
            x: x, wQ4: wQ4, qkv16: qkv16, z16: z16, y32: y32)
    }

    func encodeSiluMulF16(_ enc: any MTLComputeCommandEncoder,
                          gu: QWTensorValue, out: QWTensorValue,
                          m: Int, i: Int,
                          swigluClamp: QWSwiGLUClampSpec? = nil) throws {
        let pso = try swigluClamp.map { try hal.pipeline("qwg_silu_mul_f16", swigluClamp: $0) } ?? psoSiluMulF16
        enc.setComputePipelineState(pso)
        enc.bindTensors(gu, out, startIndex: 0)
        enc.setUInt32s(m, i, startIndex: 2)
        // grid.x covers ceil(I/8) = 2176 = 17 * 128 — 128 threads/TG has zero tail waste.
        // The grid is rounded UP to the threadgroup, so an intermediate that
        // is not a multiple of 1024 still dispatches; the tail is absorbed.
        enc.dispatchThreadgroups(MTLSize(width: Self.siluThreadgroups(i: i), height: m, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    func encodePagedKVWrite(_ enc: any MTLComputeCommandEncoder,
                            kv: (k: QWKVLayerView, v: QWKVLayerView),
                            k: QWTensorValue, v: QWTensorValue,
                            startPos: Int, t: Int) {
        // The specialized writer's row stride and per-head scale/group map
        // require 4 KV heads × 256 halves (1024-half row stride); others use general.
        let general = !geometry.matchesKVStride1024Kernel
        enc.setComputePipelineState(general ? psoKVPagedWriteGeneral : psoKVPagedWrite)
        enc.setBuffer(kv.k.pool.buffer, offset: kv.k.pool.base, index: 0)
        enc.setBuffer(kv.v.pool.buffer, offset: kv.v.pool.base, index: 1)
        enc.bindTensors(kv.k.table, kv.v.table, k, v, startIndex: 2)
        let q8U: Int
        switch kv.k.mode {
        case .f16: q8U = 0
        case .q8:  q8U = 1
        case .q4:  q8U = 2
        @unknown default: fatalError("encodePagedKVWrite: unknown KV mode")
        }
        enc.setUInt32s(startPos, t, q8U, startIndex: 6)
        enc.dispatchThreadgroups(MTLSize(width: geometry.kvHeads, height: t, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Whether the attention zero-pad serves the specialized non-paged prefill kernel.
    public static func zeroPadServes(geometry: QWModelGeometry) -> Bool {
        geometry.matchesHead256GQA6Kernel && geometry.hasPackedAttnOutputGate
            && (geometry.descriptor.slidingWindow ?? 0) == 0
    }

    /// The threadgroup count for the SwiGLU kernel's grid. Rounded UP to
    /// the threadgroup so an intermediate that is not a multiple of 1024
    /// still dispatches; the kernel's `mi >= I` bound absorbs the tail.
    public static func siluThreadgroups(i: Int) -> Int {
        let cols = (i + 7) / 8
        return (cols + 127) / 128
    }

    /// The threadgroup count for the zero-pad's grid, rounded up to the
    /// threadgroup for the same reason.
    public static func zeroPadThreadgroups(qProjOut: Int) -> Int {
        (qProjOut + 255) / 256
    }

    /// The 27B's prefill pad: the NAX prefill reads whole 64-row tiles,
    /// so the chunk's last tile is zero-filled. The kernel writes with the
    /// 27B's own row strides, so it serves that geometry only.
    func encodeZeroPadAttn(_ enc: any MTLComputeCommandEncoder,
                           q: QWTensorValue, k: QWTensorValue, v: QWTensorValue,
                           t: Int, sp: Int) throws {
        // The standard path does not pad at all: its general prefill
        // dispatches one threadgroup per real query and reads only the
        // chunk's T rows, and its K/V live in the pool (C105).
        guard Self.zeroPadServes(geometry: geometry) else {
            throw QWEngineDriverError.state(
                "geometry does not support NAX zero-pad: q \(geometry.qProjOut) "
                + "kv \(geometry.kvChannels)")
        }
        enc.setComputePipelineState(psoZeroPadAttn)
        enc.bindTensors(q, k, v, startIndex: 0)
        enc.setUInt32s(t, sp, geometry.qProjOut, geometry.kvChannels, startIndex: 3)
        // The grid is rounded UP to the threadgroup so a q width that is not
        // a multiple of 256 still dispatches; the kernel's `col < 12288`
        // bound absorbs the tail, and the mapping is unchanged.
        enc.dispatchThreadgroups(MTLSize(width: Self.zeroPadThreadgroups(qProjOut: geometry.qProjOut),
                                         height: sp - t, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func mlpSiluPairH16(_ enc: any MTLComputeCommandEncoder,
                        x: QWTensorValue, gs: QWTensorValue, wQ4: QWWeightView,
                        h16: QWTensorValue, fuseFwht32: Bool = false,
                        swigluClamp: QWSwiGLUClampSpec? = nil) throws {
        _ = gs
        if wQ4.isSWAR {
            try QWGemmSWAR.encodeSwiGLU(
                enc, hal: hal, weight: wQ4, x: x, out16: h16,
                rows: 1, intermediate: wQ4.n / 2, swigluClamp: swigluClamp,
                rotateOut: fuseFwht32 && wQ4.isRotated
            )
            return
        }
        if wQ4.isInt8NAX {
            try QWGemmW4A8.encodeSwiGLU(
                enc, hal: hal, weight: wQ4, x: x, out16: h16,
                rows: 1, intermediate: wQ4.n / 2, swigluClamp: swigluClamp,
                rotateOut: fuseFwht32 && wQ4.isRotated
            )
            return
        }
        let pso = try Self.resolveWeightPSO(
            for: wQ4, weightFormat: weightFormat, hal: hal,
            defaultPSO: psoGEMVSiluPairH16, opName: "MLP SiLU pair GEMV",
            incumbentKernel: "qwg_gemv_q4g_silu_pair_dx_h16",
            swigluClamp: swigluClamp,
            aqSingleRow: true,
            aqKernel: { QWGemmAQ.siluPairKernelName(bits: wQ4.bits, group: wQ4.groupSize, isSHVQ: wQ4.isSHVQ) }
        )
        QWGemm.encodeMlpSiluPairH16(
            enc, pso: pso, x: x, wQ4: wQ4, h16: h16, fuseFwht32: fuseFwht32)
    }

    func encodeFwht32Fast(_ enc: any MTLComputeCommandEncoder,
                          x: QWTensorValue, count: Int? = nil) {
        let n = count ?? x.shape.elementCount
        enc.setComputePipelineState(psoFwht32)
        x.bind(enc, index: 0)
        enc.setUInt32s(n, startIndex: 1)
        let nBlocks = n / 32
        enc.dispatchThreadgroups(MTLSize(width: nBlocks, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    func encodeRMSNormFast(_ enc: any MTLComputeCommandEncoder,
                                   x: QWTensorValue, gamma: QWTensorValue,
                                   out: QWTensorValue, rows: Int = 1) throws {
        try checkNormGeometry()
        enc.setComputePipelineState(psoRMSNorm)
        enc.bindTensors(x, gamma, out, startIndex: 0)
        enc.setUInt32s(geometry.hidden / 8, startIndex: 3)
        enc.setPod(geometry.rmsEps, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        hal.w4a8Scratch?.invalidateQuantTag()
    }

    /// The norm family's contract: uint4 rows that rotate into the H_32
    /// basis in groups of 32 halves, so the hidden must be a multiple of
    /// 256. The kernels do not refuse it, so the driver does.
    func checkNormGeometry() throws {
        guard geometry.hidden % 256 == 0 else {
            throw QWEngineDriverError.state(
                "the norm family needs a hidden that is a multiple of 256, got \(geometry.hidden)")
        }
    }

    func canFusePreMoENorm(weights: LayerW, rows: Int, isolated: Bool = false) -> Bool {
        guard weights.moe != nil, weights.postSelfAttnNorm == nil,
              weights.moe?.coldStreamer == nil, !QWMoEChain.coldTimingProxy else { return false }
        if isolated && (weights.gatedNorms != nil || weights.moe?.fpGateUp != nil) { return false }
        if weights.mhc != nil {
            return mhcSplit != nil && rows <= QWMHCSplitRouter.maxRows
        }
        return true
    }

    func canSkipPreMoERot32(weights: LayerW, scratch: MoEScratch, rows: Int) -> Bool {
        guard let moe = weights.moe, moe.latent == nil,
              rows >= 64, geometry.supportsGroupedNAXMoEPrefill,
              hal.caps.supportsSimdgroupMMA else { return false }
        let hasGroupedNaxScratch = scratch.expOff != nil && scratch.sortedPair != nil
            && scratch.sortedTok != nil && scratch.invPerm != nil
            && scratch.tileE != nil && scratch.tileR != nil
            && scratch.tileCount != nil && scratch.dnHi != nil
            && scratch.naxX16 != nil
            && (scratch.gu16 != nil || QWGemm.supportsMoEGateUpNaxSwiglu(moe.gateUp, useNAX: hal.caps.isMetal4TensorCapable))
        guard hasGroupedNaxScratch else { return false }
        let H = geometry.hidden
        let ISh = geometry.sharedExpertIntermediate
        return ISh == 0 || (H % 64 == 0 && (2 * ISh) % 64 == 0)
    }

    func encodeRMSNormResidualFast(_ enc: any MTLComputeCommandEncoder,
                                           x: QWTensorValue, gamma: QWTensorValue,
                                           out: QWTensorValue, residual: QWTensorValue,
                                           rows: Int = 1, rowParallel: Bool = true,
                                           moeBridge: (xRot32: QWTensorValue, xPlain32: QWTensorValue, skipRot32: Bool)? = nil) throws {
        try checkNormGeometry()
        let hiddenU4 = geometry.hidden / 8
        // Decode/verify use a threadgroup per row (not latency-bound, and verify matches serial
        // decode numerics); prefill fills the GPU anyway and keeps the simdgroup kernel
        // (`rowParallel: false`) so its output is unchanged.
        let widePSO = (moeBridge != nil) ? psoRMSNormResidualMoEWide : psoRMSNormResidualWide
        let wide = rowParallel && hiddenU4 % 32 == 0 && hiddenU4 <= min(640, widePSO.effectiveMaxThreadsPerThreadgroup)
        let pso: any MTLComputePipelineState
        if moeBridge != nil {
            pso = wide ? psoRMSNormResidualMoEWide : psoRMSNormResidualMoE
        } else {
            pso = wide ? psoRMSNormResidualWide : psoRMSNormResidual
        }
        enc.setComputePipelineState(pso)
        enc.bindTensors(x, gamma, out, startIndex: 0)
        var packedU4 = UInt32(hiddenU4)
        if let moeBridge, moeBridge.skipRot32 { packedU4 |= 0x8000_0000 }
        enc.setBytes(&packedU4, length: 4, index: 3)
        enc.setPod(geometry.rmsEps, index: 4)
        residual.bind(enc, index: 5)
        if let moeBridge {
            moeBridge.xRot32.bind(enc, index: 6)
            moeBridge.xPlain32.bind(enc, index: 7)
        }
        if wide {
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: hiddenU4, height: 1, depth: 1),
                pipeline: pso
            )
            hal.w4a8Scratch?.invalidateQuantTag()
            return
        }
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
            pipeline: pso
        )
        hal.w4a8Scratch?.invalidateQuantTag()
    }

    /// Post-MLP layer boundary: fuses residual + next-layer norm except at inter-loop
    /// final-norm boundaries, where unrotated `finalNorm` runs on the residual before `ln1`.
    func encodePostMLPLayerBoundary(
        _ enc: any MTLComputeCommandEncoder,
        virtualLayer: Int,
        hasNextLayer: Bool,
        branch: QWTensorValue,
        residual: QWTensorValue,
        nextGamma: QWTensorValue,
        outNorm: QWTensorValue,
        rows: Int = 1,
        rowParallel: Bool = true,
        insertBarriers: Bool = false
    ) throws {
        if hasNextLayer,
           let loop = geometry.loopSettings,
           loop.isInterLoopFinalNormBoundary(afterVirtualLayer: virtualLayer) {
            let H = geometry.hidden
            try QWNorm.encodeAddResidualF16(
                enc, hal: hal,
                residual: residual, branch: branch, count: rows * H)
            if insertBarriers { enc.memoryBarrier(scope: .buffers) }
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal,
                x: residual, gamma: finalNorm, out: residual,
                rows: rows, hidden: H, eps: geometry.rmsEps, hasUnitOffset: true)
            if insertBarriers { enc.memoryBarrier(scope: .buffers) }
            try encodeRMSNormFast(enc, x: residual, gamma: nextGamma, out: outNorm, rows: rows)
            if insertBarriers { enc.memoryBarrier(scope: .buffers) }
            return
        }
        try encodeRMSNormResidualFast(
            enc, x: branch, gamma: nextGamma, out: outNorm, residual: residual,
            rows: rows, rowParallel: rowParallel)
        if insertBarriers { enc.memoryBarrier(scope: .buffers) }
    }

}
