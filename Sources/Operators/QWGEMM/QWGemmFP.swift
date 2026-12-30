// QWGemmFP.swift — Generalized BF16 NAX/GEMV, NVFP4_G16, and MXFP8_G32
// MoE grouped-NAX prefill, active-bucket compact decode/verify, and combine encoders.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

/// Canonical generalized FP element dtype, buffer slice, and MoE bank definitions live in `QWAlloc`.
public typealias QWFPElemDtype = QWAlloc.QWFPElemDtype
public typealias QWFPBufferSlice = QWAlloc.QWFPBufferSlice
public typealias QWMoEExpertBank = QWAlloc.QWMoEExpertBank

private struct QWGemmFPBF16Params {
    var m: UInt32
    var n: UInt32
    var k: UInt32
    var strideX: UInt32
    var strideY: UInt32
    var inIsF32: UInt32
    var outIsF32: UInt32
    var addResidual: UInt32
    var softcap: Float
}

internal struct QWGemmFPMoENaxParams {
    var experts: UInt32
    var n: UInt32
    var k: UInt32
    var yStride: UInt32
    var yColOff: UInt32
    var inDtype: UInt32
    var outDtype: UInt32
    var flags: UInt32
}

internal struct QWGemmFPCompactMoEParams {
    var n: UInt32
    var k: UInt32
    var topK: UInt32
    var numExperts: UInt32
    var wExpertRows: UInt32
    var upRowBias: UInt32
    var inDtype: UInt32
    var outDtype: UInt32
    var flags: UInt32
    var gateCap: Float
    var upCap: Float
}

internal struct QWGemmFPSwiGLUParams {
    var m: UInt32
    var i: UInt32
    var gateCap: Float
    var upCap: Float
    var flags: UInt32
}

internal struct QWGemmFPCombineParams {
    var hidden: UInt32
    var topK: UInt32
    var tokens: UInt32
    var inDtype: UInt32
    var outDtype: UInt32
    var sharedDtype: UInt32
    var flags: UInt32
}

/// Dispatchers for BF16, NVFP4_G16, MXFP8_G32, and MXFP4_G32 linear and MoE kernels.
public enum QWGemmFP {
    public typealias BF16Bank = QWAlloc.QWBF16Bank
    public typealias NVFP4Bank = QWAlloc.QWNVFP4Bank
    public typealias MXFP8Bank = QWAlloc.QWMXFP8Bank
    public typealias MXFP4Bank = QWAlloc.QWMXFP4Bank
    public typealias BF16MoEBank = QWAlloc.QWBF16MoEBank

    /// Single source of truth for active-bucket indirect dispatch buffer layout (`48 B`).
    public struct MoEActiveBucketPlan: Sendable {
        public static let indirectBufferBytes: Int = 48
        public static let gateUpIndirectByteOffset: Int = 16
        public static let downIndirectByteOffset: Int = 32

        public let experts: Int
        public let gateUpGridX: Int
        public let downGridX: Int

        public init(experts: Int, intermediate: Int, hidden: Int, downTileRows: Int = 32) {
            self.experts = experts
            self.gateUpGridX = max(1, (intermediate + 31) / 32)
            self.downGridX = max(1, (hidden + downTileRows - 1) / downTileRows)
        }
    }

    /// Prewarms Metal compute pipelines used by BF16, NVFP4, and MXFP8 linear/MoE operators.
    public static func prewarm(hal: QWHal) throws {
        var names = (1...8).map { "qwg_gemv_bf16_rows2_m\($0)" }
        names.append(contentsOf: (1...4).map { "qwg_gemv_bf16_rows4_m\($0)" })
        names.append(contentsOf: [
            "qwg_moe_group_build_buckets_f32",
            "qwg_moe_build_active_buckets",
            "qwg_moe_compact_nvfp4_gate_up_swiglu",
            "qwg_moe_compact_nvfp4_gate_up_swiglu_t1",
            "qwg_moe_compact_nvfp4_down",
            "qwg_moe_compact_nvfp4_down_t1",
            "qwg_moe_compact_mxfp8_gate_up_swiglu",
            "qwg_moe_compact_mxfp8_gate_up_swiglu_t1",
            "qwg_moe_compact_mxfp8_down",
            "qwg_moe_compact_mxfp8_down_t1",
            "qwg_moe_compact_mxfp4_gate_up_swiglu",
            "qwg_moe_compact_mxfp4_gate_up_swiglu_t1",
            "qwg_moe_compact_mxfp4_down",
            "qwg_moe_compact_mxfp4_down_t1",
            "qwg_moe_compact_mxfp4_down_relu2",
            "qwg_moe_compact_mxfp4_down_t1_relu2",
            "qwg_moe_compact_bf16_gate_up_swiglu",
            "qwg_moe_compact_bf16_gate_up_swiglu_t1",
            "qwg_moe_compact_bf16_down",
            "qwg_moe_compact_bf16_down_t1",
            "qwg_swiglu_softcap_f16",
            "qwg_moe_down_reduce_combine_bf16"
        ])
        if hal.caps.isMetal4TensorCapable {
            names.append(contentsOf: [
                "qwg_gemm_bf16_nax_bm32",
                "qwg_gemm_bf16_nax_bm64",
                "qwg_gemm_bf16_nax_swiglu_bm32",
                "qwg_gemm_bf16_nax_swiglu_bm64",
                "qwg_moe_gather_x",
                "qwg_moe_nax_gemm_nvfp4_g16",
                "qwg_moe_nax_gemm_nvfp4_g16_swiglu",
                "qwg_moe_nax_gemm_mxfp8_g32",
                "qwg_moe_nax_gemm_mxfp8_g32_swiglu",
                "qwg_moe_nax_gemm_mxfp4_g32",
                "qwg_moe_nax_gemm_mxfp4_g32_swiglu",
                "qwg_moe_nax_gemm_bf16",
                "qwg_moe_nax_gemm_bf16_swiglu"
            ])
        } else if hal.caps.supportsSimdgroupMMA {
            names.append(contentsOf: [
                "qwg_gemm_bf16_sg_bm32",
                "qwg_gemm_bf16_sg_bm64",
                "qwg_moe_gather_x",
                "qwg_moe_sg_gemm_nvfp4_g16",
                "qwg_moe_sg_gemm_nvfp4_g16_swiglu",
                "qwg_moe_sg_gemm_mxfp8_g32",
                "qwg_moe_sg_gemm_mxfp8_g32_swiglu",
                "qwg_moe_sg_gemm_mxfp4_g32",
                "qwg_moe_sg_gemm_mxfp4_g32_swiglu",
                "qwg_moe_sg_gemm_bf16",
                "qwg_moe_sg_gemm_bf16_swiglu"
            ])
        }
        try hal.prewarm(specs: names.map { QWHalPipelineSpec(name: $0) })
    }

    /// Auto-selects direct-register NAX / simdgroup MMA (`M > 8`) or row-paired GEMV.
    public static func encodeBF16(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        weight: BF16Bank, x: QWFPBufferSlice, y: QWFPBufferSlice,
        m: Int, inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        strideX: Int? = nil, strideY: Int? = nil,
        addResidual: Bool = false, softcap: Float = 0,
        minNaxRows: Int = 9
    ) throws {
        guard m > 0, weight.n > 0, weight.k > 0 else { return }
        if m >= minNaxRows && hal.caps.supportsSimdgroupMMA {
            try encodeBF16NAX(enc, hal: hal, weight: weight, x: x, y: y, m: m,
                              inDtype: inDtype, outDtype: outDtype,
                              strideX: strideX, strideY: strideY,
                              addResidual: addResidual, softcap: softcap)
        } else {
            try encodeBF16Gemv(enc, hal: hal, weight: weight, x: x, y: y, m: m,
                               inDtype: inDtype, outDtype: outDtype,
                               strideX: strideX, strideY: strideY,
                               addResidual: addResidual, softcap: softcap)
        }
    }

    /// Encodes `BF16` GEMM (`BM=32/64, BN=64`) using NAX on Apple10+ or `simdgroup_half8x8` on Apple7+.
    public static func encodeBF16NAX(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        weight: BF16Bank, x: QWFPBufferSlice, y: QWFPBufferSlice,
        m: Int, inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        strideX: Int? = nil, strideY: Int? = nil,
        addResidual: Bool = false, softcap: Float = 0
    ) throws {
        let useNAX = hal.caps.isMetal4TensorCapable
        guard hal.caps.supportsSimdgroupMMA else {
            throw QWGemmError.badShape("qwg_gemm_bf16_nax_bm32 requires Apple7+ simdgroup or Metal 4 NAX tensor support")
        }
        guard m > 0, weight.n > 0, weight.k > 0 else { return }
        let sx = strideX ?? weight.k
        let sy = strideY ?? weight.n
        let nTiles = (weight.n + 63) / 64
        let chunk = QWGemm.naxRowChunk(rows: m, k: weight.k, gpuCores: hal.caps.gpuCores)
        var lastKernel: String? = nil
        var r0 = 0
        while r0 < m {
            let r = min(chunk, m - r0)
            let useBM64 = (r >= 48) && (useNAX
                ? (nTiles * ((r + 63) / 64) >= max(1, hal.caps.gpuCores) * 2)
                : QWGemm.selectDenseSGBm(rows: r, nTiles: nTiles, caps: hal.caps) == 64)
            let kName = useBM64
                ? (useNAX ? "qwg_gemm_bf16_nax_bm64" : "qwg_gemm_bf16_sg_bm64")
                : (useNAX ? "qwg_gemm_bf16_nax_bm32" : "qwg_gemm_bf16_sg_bm32")
            let bm = useBM64 ? 64 : 32
            if kName != lastKernel {
                enc.setComputePipelineState(try hal.pipeline(kName))
                weight.weights.bind(enc, index: 0)
                lastKernel = kName
            }
            let xSlice = r0 == 0 ? x : x.slice(byteOffset: r0 * sx * inDtype.byteSize)
            let ySlice = r0 == 0 ? y : y.slice(byteOffset: r0 * sy * outDtype.byteSize)
            let params = QWGemmFPBF16Params(
                m: UInt32(r), n: UInt32(weight.n), k: UInt32(weight.k),
                strideX: UInt32(sx), strideY: UInt32(sy),
                inIsF32: inDtype.bf16KernelCode, outIsF32: outDtype.bf16KernelCode,
                addResidual: addResidual ? 1 : 0, softcap: softcap)
            xSlice.bind(enc, index: 1)
            xSlice.bind(enc, index: 2)
            ySlice.bind(enc, index: 3)
            ySlice.bind(enc, index: 4)
            enc.setPod(params, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: nTiles, height: (r + bm - 1) / bm, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            r0 += r
        }
    }

    /// Encodes fused BF16 Gate+Up + SwiGLU NAX GEMM (`BM=32/64, BI=32, BK=32`).
    /// Expects `weight` laid out as `[W_gate (I x K); W_up (I x K)]` with `weight.n == 2 * intermediate`.
    public static func encodeBF16SwiGLUNAX(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        weight: BF16Bank, x: QWFPBufferSlice, y: QWFPBufferSlice,
        m: Int, intermediate: Int,
        inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        strideX: Int? = nil, strideY: Int? = nil,
        swigluClamp: QWSwiGLUClampSpec? = nil
    ) throws {
        guard hal.caps.isMetal4TensorCapable else {
            throw QWGemmError.badShape("qwg_gemm_bf16_nax_swiglu requires Metal 4 NAX tensor support")
        }
        guard m > 0, intermediate > 0, weight.k > 0 else { return }
        guard weight.n == 2 * intermediate, weight.k % 32 == 0,
              inDtype == .bf16 || inDtype == .f16 else {
            throw QWGemmError.badShape("qwg_gemm_bf16_nax_swiglu invalid shape/dtype n=\(weight.n) I=\(intermediate) k=\(weight.k)")
        }
        let sx = strideX ?? weight.k
        let sy = strideY ?? intermediate
        guard (weight.weights.offset & 7) == 0, (x.offset & 7) == 0, (sx & 3) == 0 else {
            throw QWGemmError.badShape("qwg_gemm_bf16_nax_swiglu requires 8-byte aligned W/x and strideX%4==0")
        }
        let nTiles = (intermediate + 31) / 32
        let chunk = QWGemm.naxRowChunk(rows: m, k: weight.k, gpuCores: hal.caps.gpuCores)
        var lastKernel: String? = nil
        var r0 = 0
        while r0 < m {
            let r = min(chunk, m - r0)
            let useBM64 = (r >= 48) && (nTiles * ((r + 63) / 64) >= max(1, hal.caps.gpuCores) * 2)
            let kName = useBM64 ? "qwg_gemm_bf16_nax_swiglu_bm64" : "qwg_gemm_bf16_nax_swiglu_bm32"
            let bm = useBM64 ? 64 : 32
            if kName != lastKernel {
                enc.setComputePipelineState(try hal.pipeline(kName, swigluClamp: swigluClamp))
                weight.weights.bind(enc, index: 0)
                lastKernel = kName
            }
            let xSlice = r0 == 0 ? x : x.slice(byteOffset: r0 * sx * inDtype.byteSize)
            let ySlice = r0 == 0 ? y : y.slice(byteOffset: r0 * sy * outDtype.byteSize)
            let params = QWGemmFPBF16Params(
                m: UInt32(r), n: UInt32(intermediate), k: UInt32(weight.k),
                strideX: UInt32(sx), strideY: UInt32(sy),
                inIsF32: inDtype.bf16KernelCode, outIsF32: outDtype.bf16KernelCode,
                addResidual: 0, softcap: 0)
            xSlice.bind(enc, index: 1)
            ySlice.bind(enc, index: 2)
            ySlice.bind(enc, index: 3)
            enc.setPod(params, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: nTiles, height: (r + bm - 1) / bm, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            r0 += r
        }
    }

    /// Encodes row-paired `BF16` GEMV across arbitrary `M` in chunks of `1..8`.
    public static func encodeBF16Gemv(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        weight: BF16Bank, x: QWFPBufferSlice, y: QWFPBufferSlice,
        m: Int, inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        strideX: Int? = nil, strideY: Int? = nil,
        addResidual: Bool = false, softcap: Float = 0,
        rowsPerSimdgroup: Int? = nil
    ) throws {
        guard m > 0, weight.n > 0, weight.k > 0 else { return }
        let rowsSG: Int
        if let explicit = rowsPerSimdgroup {
            guard explicit == 2 || explicit == 4 else {
                throw QWGemmError.badShape("BF16 GEMV rowsPerSimdgroup must be 2 or 4")
            }
            rowsSG = explicit
        } else {
            rowsSG = 2
        }
        let sx = strideX ?? weight.k
        let sy = strideY ?? weight.n
        let rowsPerTG = 4 * rowsSG
        let gridX = (weight.n + rowsPerTG - 1) / rowsPerTG
        let maxChunk = (rowsSG == 4) ? 4 : 8
        var mOff = 0
        while mOff < m {
            let chunk = min(maxChunk, m - mOff)
            let kName = rowsSG == 4
                ? "qwg_gemv_bf16_rows4_m\(chunk)"
                : "qwg_gemv_bf16_rows2_m\(chunk)"
            let xSlice = x.slice(byteOffset: mOff * sx * inDtype.byteSize)
            let ySlice = y.slice(byteOffset: mOff * sy * outDtype.byteSize)
            let params = QWGemmFPBF16Params(
                m: UInt32(chunk), n: UInt32(weight.n), k: UInt32(weight.k),
                strideX: UInt32(sx), strideY: UInt32(sy),
                inIsF32: inDtype.bf16KernelCode, outIsF32: outDtype.bf16KernelCode,
                addResidual: addResidual ? 1 : 0, softcap: softcap)
            enc.setComputePipelineState(try hal.pipeline(kName))
            weight.weights.bind(enc, index: 0)
            xSlice.bind(enc, index: 1)
            xSlice.bind(enc, index: 2)
            ySlice.bind(enc, index: 3)
            ySlice.bind(enc, index: 4)
            enc.setPod(params, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: gridX, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            mOff += chunk
        }
    }
}
