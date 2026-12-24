import Metal
import QWAlloc
import QWCore
import QWHAL

// The sparse-MoE router dispatch (Sources/QWMetal/subsystems/qwrouter.metal).
// It lives in the operator target because two engines route: the hybrid one
// and the standard path's sparse layer.
extension QWGemm {
    /// idx i32 [rows, topK] and wts f32 [rows, topK] from logits f32 [rows, experts] (rank order, ties to lower index).
    public static func encodeFnMoeRoute(_ enc: any MTLComputeCommandEncoder, hal: QWHal, logits: QWTensorValue,
                                        idx: QWTensorValue, wts: QWTensorValue, rows: Int, experts: Int,
                                        topK: Int, normTopK: Bool,
                                        guSh: QWTensorValue? = nil, actSh: QWTensorValue? = nil,
                                        sharedIntermediate: Int = 0,
                                        bias: QWTensorValue? = nil,
                                        expertBudget: Int = 0,
                                        splitFeature: Bool = false,
                                        routedScaleParam: QWTensorValue? = nil,
                                        latentLabels: QWTensorValue? = nil,
                                        groupIds: QWTensorValue? = nil,
                                        numGroups: Int = 0,
                                        useSigmoid: Bool = false,
                                        useSqrtSoftplus: Bool = false,
                                        biasVL: QWTensorValue? = nil,
                                        imageMask: QWTensorValue? = nil,
                                        nGroup: Int = 1,
                                        topkGroup: Int = 1,
                                        groupTopM: Int = 1,
                                        sharedSwigluClamp: QWSwiGLUClampSpec? = nil) throws {
        precondition(experts % 32 == 0 && experts <= 1024 && topK <= 32,
                     "route needs E % 32 == 0, E <= 1024, K <= 32")
        let hasShared = guSh != nil && actSh != nil && sharedIntermediate > 0
        let hasBiasVL = bias != nil && biasVL != nil && imageMask != nil
        let gCount = max(1, min(64, nGroup))
        let gTopK = max(1, min(gCount, topkGroup))
        let normFlags = (normTopK ? 1 : 0)
            | (bias != nil ? 2 : 0)
            | (splitFeature ? 8 : 0)
            | (routedScaleParam != nil ? 16 : 0)
            | (useSigmoid ? 32 : 0)
            | (useSqrtSoftplus ? 64 : 0)
            | (hasBiasVL ? 128 : 0)
            | ((gCount & 0xFF) << 8)
            | ((gTopK & 0xFF) << 16)
            | (groupTopM >= 2 ? (1 << 24) : 0)
        let clamp = hasShared ? sharedSwigluClamp : nil
        let decodePSO = try hal.pipeline("qwg_moe_route_decode", swigluClamp: clamp)
        let canUseDecode = (rows == 1 || hasShared)
            && !hasBiasVL
            && decodePSO.effectiveMaxThreadsPerThreadgroup >= 512
        if canUseDecode {
            enc.setComputePipelineState(decodePSO)
            enc.bindTensors(logits, idx, wts, startIndex: 0)
            enc.setUInt32s(experts, topK, normFlags, startIndex: 3)
            (bias ?? logits).bind(enc, index: 9)
            (routedScaleParam ?? logits).bind(enc, index: 10)
            (latentLabels ?? idx).bind(enc, index: 11)
            (groupIds ?? idx).bind(enc, index: 12)
            enc.setUInt32s(numGroups, startIndex: 13)
            if let gu = guSh, let act = actSh, sharedIntermediate > 0 {
                enc.bindTensors(gu, act, startIndex: 6)
                enc.setUInt32s(sharedIntermediate, startIndex: 8)
                enc.dispatchCheckedThreadgroups(MTLSize(width: 2, height: rows, depth: 1),
                                                threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1),
                                                pipeline: decodePSO)
            } else {
                enc.bindTensors(logits, logits, startIndex: 6)
                enc.setUInt32s(0, startIndex: 8)
                enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: rows, depth: 1),
                                                threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1),
                                                pipeline: decodePSO)
            }
        } else {
            let routePSO = try hal.pipeline("qwg_moe_route")
            enc.setComputePipelineState(routePSO)
            enc.bindTensors(logits, idx, wts, startIndex: 0)
            enc.setUInt32s(experts, topK, normFlags, startIndex: 3)
            (bias ?? logits).bind(enc, index: 6)
            (routedScaleParam ?? logits).bind(enc, index: 7)
            (latentLabels ?? idx).bind(enc, index: 8)
            (groupIds ?? idx).bind(enc, index: 9)
            enc.setUInt32s(numGroups, startIndex: 10)
            (biasVL ?? bias ?? logits).bind(enc, index: 11)
            (imageMask ?? idx).bind(enc, index: 12)
            enc.dispatchCheckedThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
                                            pipeline: routePSO)
            if let gu = guSh, let act = actSh, sharedIntermediate > 0 {
                try encodeSiluMulF32(enc, hal: hal, gu: gu, act: act, rows: rows,
                                     intermediate: sharedIntermediate, swigluClamp: sharedSwigluClamp)
            }
        }
        if expertBudget > 0 && rows > 1 && rows <= 16 && topK <= 16 && expertBudget < rows * topK && rows * topK <= 256 {
            guard decodePSO.effectiveMaxThreadsPerThreadgroup >= 256 else {
                throw QWGemmError.badShape("qwg_moe_route_decode union-prune requires >= 256 threads/TG")
            }
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(decodePSO)
            enc.bindTensors(logits, idx, wts, startIndex: 0)
            enc.setUInt32s(rows, topK, normFlags | 4, startIndex: 3)
            enc.bindTensors(logits, logits, startIndex: 6)
            enc.setUInt32s(max(topK, expertBudget), startIndex: 8)
            (bias ?? logits).bind(enc, index: 9)
            (routedScaleParam ?? logits).bind(enc, index: 10)
            (latentLabels ?? idx).bind(enc, index: 11)
            (groupIds ?? idx).bind(enc, index: 12)
            enc.setUInt32s(0, startIndex: 13)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                                            pipeline: decodePSO)
        }
    }

    /// Router logits for T rows: y[t, e] = x[t] . W[e], f32 or bf16 weights and f32/f16 activations, tiled over tokens and experts.
    public static func encodeFnRouterGemm(_ enc: any MTLComputeCommandEncoder, hal: QWHal, weight: QWTensorValue,
                                          x: QWTensorValue, y: QWTensorValue, rows: Int, n: Int, k: Int,
                                          shGateWeight: QWTensorValue? = nil,
                                          shGateOut: QWTensorValue? = nil,
                                          exactFP32: Bool = false) throws {
        precondition(k % 32 == 0, "router GEMM needs K % 32 == 0")
        let hasShGate = (shGateWeight != nil && shGateOut != nil) ? 1 : 0
        // NAX path: bf16 or f32 W (split into bf16 hi+lo), f32 or f16 X; ~3x the simdgroup kernel at prefill sizes.
        if !exactFP32,
           hal.caps.isMetal4TensorCapable,
           weight.shape.dtype == .bf16 || weight.shape.dtype == .f32,
           x.shape.dtype == .f32 || x.shape.dtype == .f16,
           n % 64 == 0 && rows >= 64 {
            let kernelName = weight.shape.dtype == .f32 ? "qwg_router_nax_f32" : "qwg_router_nax"
            let flags = hasShGate | (x.shape.dtype == .f16 ? 2 : 0)
            let naxPSO = try hal.pipeline(kernelName)
            enc.setComputePipelineState(naxPSO)
            enc.bindTensors(weight, x, y, startIndex: 0)
            enc.setUInt32s(rows, n, k, startIndex: 3)
            (shGateWeight ?? weight).bind(enc, index: 7)
            (shGateOut ?? y).bind(enc, index: 8)
            enc.setUInt32s(flags, startIndex: 9)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: n / 64 + hasShGate, height: (rows + 63) / 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                pipeline: naxPSO
            )
            return
        }
        if rows <= 8 {
            precondition(x.shape.dtype == .f32, "qwg_router_gemv requires f32 activations")
        } else {
            precondition(x.shape.dtype == .f32 || x.shape.dtype == .f16,
                         "qwg_router_gemm requires f32 or f16 activations")
        }
        let routerPSO = try hal.pipeline(rows <= 8 ? "qwg_router_gemv" : "qwg_router_gemm")
        enc.setComputePipelineState(routerPSO)
        enc.bindTensors(weight, x, y, startIndex: 0)
        let weightMode = (weight.shape.dtype == .bf16) ? 1 : (weight.shape.dtype == .f16 ? 2 : 0)
        enc.setUInt32s(rows, n, k, weightMode, startIndex: 3)
        (shGateWeight ?? weight).bind(enc, index: 7)
        (shGateOut ?? y).bind(enc, index: 8)
        let routerFlags = hasShGate | (rows > 8 && x.shape.dtype == .f16 ? 2 : 0)
        enc.setUInt32s(routerFlags, startIndex: 9)
        if rows <= 8 {
            let tpg = 64
            let sgs = n + hasShGate
            let sgPerTG = tpg / 32
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: (sgs + sgPerTG - 1) / sgPerTG, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: tpg, height: 1, depth: 1),
                pipeline: routerPSO
            )
            return
        }
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: (n + 31) / 32, height: (rows + 31) / 32, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
            pipeline: routerPSO
        )
    }
}
