// QWGemmFP+MoEBlockFP.swift — MXFP4_G32 & BF16 grouped-NAX/SG MoE and BF16 cast encoders.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

private struct QWGemmFPBlockMoESwigluParams {
    var experts: UInt32
    var n: UInt32
    var k: UInt32
    var wRows: UInt32
    var inDtype: UInt32
    var outDtype: UInt32
    var flags: UInt32
    var gateCap: Float
    var upCap: Float
}

extension QWGemmFP {
    /// Encodes `qwg_hf_cast_{f32,f16}_to_bf16` with atomic non-finite checking (`errFlag` 4 B).
    public static func encodeCastToBF16(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        src: QWFPBufferSlice, srcDtype: QWFPElemDtype,
        dst: QWFPBufferSlice, count: Int,
        errFlag: QWFPBufferSlice
    ) throws {
        guard count > 0 else { return }
        let kernelName: String
        switch srcDtype {
        case .f32: kernelName = "qwg_hf_cast_f32_to_bf16"
        case .f16: kernelName = "qwg_hf_cast_f16_to_bf16"
        case .bf16: return
        }
        let pso = try hal.pipeline(kernelName)
        enc.setComputePipelineState(pso)
        src.bind(enc, index: 0)
        dst.bind(enc, index: 1)
        errFlag.bind(enc, index: 2)
        var countU = UInt32(count)
        enc.setBytes(&countU, length: 4, index: 3)
        let groups4 = (count + 3) / 4
        let gridX = (groups4 + 255) / 256
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: gridX, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
            pipeline: pso
        )
    }

    /// Encodes grouped-NAX/SG GEMM over `MXFP4_G32` expert bank (`buffers 0..10`).
    public static func encodeMoENaxMXFP4(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        bank: MXFP4Bank, x: QWFPBufferSlice, y: QWFPBufferSlice,
        expertOff: QWTensorValue, tileE: QWTensorValue, tileR: QWTensorValue,
        tileCount: QWTensorValue, tilePlan: QWGemm.MoETilePlan,
        inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        nOverride: Int? = nil, yStride: Int? = nil, yColOff: Int = 0,
        sortedTok: QWTensorValue? = nil, isDownIndirect: Bool = false
    ) throws {
        let useNAX = hal.caps.isMetal4TensorCapable
        guard hal.caps.supportsSimdgroupMMA else {
            throw QWGemmError.badShape("qwg_moe_nax_gemm_mxfp4_g32 requires Apple7+ simdgroup or Metal 4 NAX support")
        }
        if useNAX {
            precondition(inDtype == .bf16, "MXFP4 NAX MoE requires .bf16 input activation")
        } else {
            guard inDtype == .f16 || inDtype == .bf16 || inDtype == .f32 else {
                throw QWGemmError.badShape("MXFP4 SG MoE requires .f16/.bf16/.f32 input activation")
            }
        }
        let nProj = nOverride ?? bank.rowsPerExpert
        guard nProj > 0, bank.k > 0, bank.k % 32 == 0 else {
            throw QWGemmError.badShape("MXFP4 MoE requires k % 32 == 0 and n > 0")
        }
        guard tileCount.shape.elementCount >= tilePlan.scratchInts else {
            throw QWGemmError.badShape("tileCount buffer too small for MoETilePlan")
        }
        let colTiles = (nProj + 63) / 64
        let flags: UInt32 = (sortedTok != nil ? 2 : 0)
        let params = QWGemmFPMoENaxParams(
            experts: UInt32(bank.experts), n: UInt32(nProj), k: UInt32(bank.k),
            yStride: UInt32(yStride ?? nProj), yColOff: UInt32(yColOff),
            inDtype: inDtype.rawValue, outDtype: outDtype.rawValue, flags: flags)
        let kName = useNAX ? "qwg_moe_nax_gemm_mxfp4_g32" : "qwg_moe_sg_gemm_mxfp4_g32"
        enc.setComputePipelineState(try hal.pipeline(kName))
        bank.weights.bind(enc, index: 0)
        bank.scales.bind(enc, index: 1)
        x.bind(enc, index: 2)
        y.bind(enc, index: 3)
        enc.bindTensors(expertOff, tileE, tileR, tileCount, startIndex: 4)
        enc.setPod(params, index: 8)
        (sortedTok ?? expertOff).bind(enc, index: 10)
        let baseByteOffset = tileCount.region.base + tileCount.offset
            + (isDownIndirect ? tilePlan.downIndirectByteOffset : 16)
        QWGemm.dispatchTileChunks(
            enc, indirectBuffer: tileCount.region.buffer,
            baseByteOffset: baseByteOffset, colTiles: colTiles,
            maxTiles: tilePlan.maxTiles, flags: 0, flagsIndex: 9)
    }

    /// Encodes fused grouped-NAX/SG `gate_up + softcap/clamped SwiGLU` over `MXFP4_G32` (`buffers 0..10`).
    public static func encodeMoENaxMXFP4SwiGLU(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        bank: MXFP4Bank, x: QWFPBufferSlice, actOut: QWFPBufferSlice,
        expertOff: QWTensorValue, tileE: QWTensorValue, tileR: QWTensorValue,
        tileCount: QWTensorValue, tilePlan: QWGemm.MoETilePlan,
        intermediate: Int, inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        gateCap: Float = 0, upCap: Float = 0,
        swigluClamp: QWSwiGLUClampSpec? = nil,
        sortedTok: QWTensorValue? = nil
    ) throws {
        let useNAX = hal.caps.isMetal4TensorCapable
        guard hal.caps.supportsSimdgroupMMA else {
            throw QWGemmError.badShape("qwg_moe_nax_gemm_mxfp4_g32_swiglu requires Apple7+ simdgroup or Metal 4 NAX support")
        }
        if useNAX {
            precondition(inDtype == .bf16, "MXFP4 NAX SwiGLU requires .bf16 input activation")
        }
        guard intermediate > 0, bank.rowsPerExpert >= 2 * intermediate, bank.k > 0, bank.k % 32 == 0 else {
            throw QWGemmError.badShape("MXFP4 SwiGLU requires concat gate_up weights and k % 32 == 0")
        }
        guard tileCount.shape.elementCount >= tilePlan.scratchInts else {
            throw QWGemmError.badShape("tileCount buffer too small for MoETilePlan")
        }
        let colTiles = (intermediate + 31) / 32
        guard tilePlan.guColTiles == colTiles else {
            throw QWGemmError.badShape("MoETilePlan guColTiles=\(tilePlan.guColTiles) != BN32 colTiles=\(colTiles) (pass gateUpRows=2*I)")
        }
        let hasSoftcap = (gateCap > 0 || upCap > 0)
        let clamp = hasSoftcap ? nil : swigluClamp
        let flags: UInt32 = (sortedTok != nil ? 2 : 0)
        var params = QWGemmFPBlockMoESwigluParams(
            experts: UInt32(bank.experts), n: UInt32(intermediate), k: UInt32(bank.k),
            wRows: UInt32(bank.rowsPerExpert),
            inDtype: inDtype.rawValue, outDtype: outDtype.rawValue,
            flags: flags, gateCap: gateCap, upCap: upCap)
        let kName = useNAX ? "qwg_moe_nax_gemm_mxfp4_g32_swiglu" : "qwg_moe_sg_gemm_mxfp4_g32_swiglu"
        enc.setComputePipelineState(try hal.pipeline(kName, swigluClamp: clamp))
        bank.weights.bind(enc, index: 0)
        bank.scales.bind(enc, index: 1)
        x.bind(enc, index: 2)
        actOut.bind(enc, index: 3)
        enc.bindTensors(expertOff, tileE, tileR, tileCount, startIndex: 4)
        enc.setBytes(&params, length: MemoryLayout<QWGemmFPBlockMoESwigluParams>.stride, index: 8)
        (sortedTok ?? expertOff).bind(enc, index: 10)
        QWGemm.dispatchTileChunks(
            enc, indirectBuffer: tileCount.region.buffer,
            baseByteOffset: tileCount.region.base + tileCount.offset + 16,
            colTiles: colTiles, maxTiles: tilePlan.maxTiles, flags: 0, flagsIndex: 9)
    }

    /// Encodes grouped-NAX/SG GEMM over contiguous `BF16` MoE expert bank (`buffers 0..9`, no scale buffer).
    public static func encodeMoENaxBF16(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        bank: BF16MoEBank, x: QWFPBufferSlice, y: QWFPBufferSlice,
        expertOff: QWTensorValue, tileE: QWTensorValue, tileR: QWTensorValue,
        tileCount: QWTensorValue, tilePlan: QWGemm.MoETilePlan,
        inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        nOverride: Int? = nil, yStride: Int? = nil, yColOff: Int = 0,
        sortedTok: QWTensorValue? = nil, isDownIndirect: Bool = false
    ) throws {
        let useNAX = hal.caps.isMetal4TensorCapable
        guard hal.caps.supportsSimdgroupMMA else {
            throw QWGemmError.badShape("qwg_moe_nax_gemm_bf16 requires Apple7+ simdgroup or Metal 4 NAX support")
        }
        if useNAX {
            precondition(inDtype == .bf16, "BF16 NAX MoE requires .bf16 input activation")
        }
        let nProj = nOverride ?? bank.rowsPerExpert
        guard nProj > 0, bank.k > 0 else {
            throw QWGemmError.badShape("BF16 MoE requires positive n and k")
        }
        guard tileCount.shape.elementCount >= tilePlan.scratchInts else {
            throw QWGemmError.badShape("tileCount buffer too small for MoETilePlan")
        }
        let colTiles = (nProj + 63) / 64
        let flags: UInt32 = (sortedTok != nil ? 2 : 0)
        let params = QWGemmFPMoENaxParams(
            experts: UInt32(bank.experts), n: UInt32(nProj), k: UInt32(bank.k),
            yStride: UInt32(yStride ?? nProj), yColOff: UInt32(yColOff),
            inDtype: inDtype.rawValue, outDtype: outDtype.rawValue, flags: flags)
        let kName = useNAX ? "qwg_moe_nax_gemm_bf16" : "qwg_moe_sg_gemm_bf16"
        enc.setComputePipelineState(try hal.pipeline(kName))
        bank.weights.bind(enc, index: 0)
        x.bind(enc, index: 1)
        y.bind(enc, index: 2)
        enc.bindTensors(expertOff, tileE, tileR, tileCount, startIndex: 3)
        enc.setPod(params, index: 7)
        (sortedTok ?? expertOff).bind(enc, index: 9)
        let baseByteOffset = tileCount.region.base + tileCount.offset
            + (isDownIndirect ? tilePlan.downIndirectByteOffset : 16)
        QWGemm.dispatchTileChunks(
            enc, indirectBuffer: tileCount.region.buffer,
            baseByteOffset: baseByteOffset, colTiles: colTiles,
            maxTiles: tilePlan.maxTiles, flags: 0, flagsIndex: 8)
    }

    /// Encodes fused grouped-NAX/SG `gate_up + softcap/clamped SwiGLU` over `BF16` MoE bank (`buffers 0..9`).
    public static func encodeMoENaxBF16SwiGLU(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        bank: BF16MoEBank, x: QWFPBufferSlice, actOut: QWFPBufferSlice,
        expertOff: QWTensorValue, tileE: QWTensorValue, tileR: QWTensorValue,
        tileCount: QWTensorValue, tilePlan: QWGemm.MoETilePlan,
        intermediate: Int, inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        gateCap: Float = 0, upCap: Float = 0,
        swigluClamp: QWSwiGLUClampSpec? = nil,
        sortedTok: QWTensorValue? = nil
    ) throws {
        let useNAX = hal.caps.isMetal4TensorCapable
        guard hal.caps.supportsSimdgroupMMA else {
            throw QWGemmError.badShape("qwg_moe_nax_gemm_bf16_swiglu requires Apple7+ simdgroup or Metal 4 NAX support")
        }
        if useNAX {
            precondition(inDtype == .bf16, "BF16 NAX SwiGLU requires .bf16 input activation")
        }
        guard intermediate > 0, bank.rowsPerExpert >= 2 * intermediate, bank.k > 0 else {
            throw QWGemmError.badShape("BF16 SwiGLU requires concat gate_up weights and positive k")
        }
        guard tileCount.shape.elementCount >= tilePlan.scratchInts else {
            throw QWGemmError.badShape("tileCount buffer too small for MoETilePlan")
        }
        let colTiles = (intermediate + 31) / 32
        guard tilePlan.guColTiles == colTiles else {
            throw QWGemmError.badShape("MoETilePlan guColTiles=\(tilePlan.guColTiles) != BN32 colTiles=\(colTiles) (pass gateUpRows=2*I)")
        }
        let hasSoftcap = (gateCap > 0 || upCap > 0)
        let clamp = hasSoftcap ? nil : swigluClamp
        let flags: UInt32 = (sortedTok != nil ? 2 : 0)
        var params = QWGemmFPBlockMoESwigluParams(
            experts: UInt32(bank.experts), n: UInt32(intermediate), k: UInt32(bank.k),
            wRows: UInt32(bank.rowsPerExpert),
            inDtype: inDtype.rawValue, outDtype: outDtype.rawValue,
            flags: flags, gateCap: gateCap, upCap: upCap)
        let kName = useNAX ? "qwg_moe_nax_gemm_bf16_swiglu" : "qwg_moe_sg_gemm_bf16_swiglu"
        enc.setComputePipelineState(try hal.pipeline(kName, swigluClamp: clamp))
        bank.weights.bind(enc, index: 0)
        x.bind(enc, index: 1)
        actOut.bind(enc, index: 2)
        enc.bindTensors(expertOff, tileE, tileR, tileCount, startIndex: 3)
        enc.setBytes(&params, length: MemoryLayout<QWGemmFPBlockMoESwigluParams>.stride, index: 7)
        (sortedTok ?? expertOff).bind(enc, index: 9)
        QWGemm.dispatchTileChunks(
            enc, indirectBuffer: tileCount.region.buffer,
            baseByteOffset: tileCount.region.base + tileCount.offset + 16,
            colTiles: colTiles, maxTiles: tilePlan.maxTiles, flags: 0, flagsIndex: 8)
    }
}
