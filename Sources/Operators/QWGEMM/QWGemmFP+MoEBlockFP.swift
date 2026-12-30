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
        sortedTok: QWTensorValue? = nil, isDownIndirect: Bool = false,
        clampedReLU2: Bool = false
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
        let kName: String
        if clampedReLU2 {
            kName = useNAX ? "qwg_moe_nax_gemm_mxfp4_g32_relu2" : "qwg_moe_sg_gemm_mxfp4_g32_relu2"
        } else {
            kName = useNAX ? "qwg_moe_nax_gemm_mxfp4_g32" : "qwg_moe_sg_gemm_mxfp4_g32"
        }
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
        sortedTok: QWTensorValue? = nil, isDownIndirect: Bool = false,
        clampedReLU2: Bool = false
    ) throws {
        let useNAX = hal.caps.isMetal4TensorCapable
        guard hal.caps.supportsSimdgroupMMA else {
            throw QWGemmError.badShape("qwg_moe_nax_gemm_bf16 requires Apple7+ simdgroup or Metal 4 NAX support")
        }
        guard !clampedReLU2 else {
            throw QWGemmError.badShape("encodeMoENaxBF16 does not support clampedReLU2")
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

    /// Encodes compact active-expert `MXFP4_G32` fused gate+up+SwiGLU (`T = 1..8`).
    public static func encodeMoECompactMXFP4GateUpSwiGLU(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        x: QWFPBufferSlice, gate: MXFP4Bank, up: MXFP4Bank? = nil,
        expertOff: QWFPBufferSlice, activeExperts: QWFPBufferSlice,
        activeArgs: QWFPBufferSlice, sortedTok: QWFPBufferSlice,
        sortedPairIdx: QWFPBufferSlice, actOut: QWFPBufferSlice,
        intermediate: Int, topK: Int,
        inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        gateCap: Float = 0, upCap: Float = 0,
        swigluClamp: QWSwiGLUClampSpec? = nil,
        sortedOrder: Bool = true, useIndirectDispatch: Bool = true,
        maxActiveExperts: Int? = nil, directT1: Bool = false,
        clampedReLU2: Bool = false
    ) throws {
        guard intermediate > 0, gate.k > 0, gate.k % 32 == 0 else {
            throw QWGemmError.badShape("MXFP4 compact gate_up requires k % 32 == 0")
        }
        let upBank = up ?? gate
        let isConcat = (up == nil)
        if isConcat && gate.rowsPerExpert < 2 * intermediate {
            throw QWGemmError.badShape("Concat gateUp MXFP4 bank rowsPerExpert \(gate.rowsPerExpert) < \(2 * intermediate)")
        }
        let flags: UInt32 = (sortedOrder ? 2 : 0) | (directT1 ? 4 : 0)
        let params = QWGemmFPCompactMoEParams(
            n: UInt32(intermediate), k: UInt32(gate.k), topK: UInt32(topK),
            numExperts: UInt32(gate.experts), wExpertRows: UInt32(gate.rowsPerExpert),
            upRowBias: UInt32(isConcat ? intermediate : 0),
            inDtype: inDtype.rawValue, outDtype: outDtype.rawValue,
            flags: flags, gateCap: gateCap, upCap: upCap)
        let kName = directT1 ? "qwg_moe_compact_mxfp4_gate_up_swiglu_t1" : "qwg_moe_compact_mxfp4_gate_up_swiglu"
        let pso = try hal.pipeline(kName, swigluClamp: (gateCap > 0 || upCap > 0) ? nil : swigluClamp)
        enc.setComputePipelineState(pso)
        x.bind(enc, index: 0)
        gate.weights.bind(enc, index: 1)
        gate.scales.bind(enc, index: 2)
        upBank.weights.bind(enc, index: 3)
        upBank.scales.bind(enc, index: 4)
        expertOff.bind(enc, index: 5)
        activeExperts.bind(enc, index: 6)
        activeArgs.bind(enc, index: 7)
        sortedTok.bind(enc, index: 8)
        sortedPairIdx.bind(enc, index: 9)
        actOut.bind(enc, index: 10)
        enc.setPod(params, index: 11)
        try dispatchCompactGrid(
            enc, pipeline: pso, name: kName, activeArgs: activeArgs,
            indirectOffset: MoEActiveBucketPlan.gateUpIndirectByteOffset,
            gridX: (intermediate + 31) / 32,
            maxActive: directT1 ? topK : (maxActiveExperts ?? gate.experts),
            useIndirect: directT1 ? false : useIndirectDispatch)
    }

    /// Encodes compact active-expert `MXFP4_G32` down projection (`T = 1..8`).
    public static func encodeMoECompactMXFP4Down(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        actIn: QWFPBufferSlice, down: MXFP4Bank,
        expertOff: QWFPBufferSlice, activeExperts: QWFPBufferSlice,
        activeArgs: QWFPBufferSlice, sortedPairIdx: QWFPBufferSlice,
        slotOut: QWFPBufferSlice, topK: Int,
        inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        sortedOrder: Bool = true, useIndirectDispatch: Bool = true,
        maxActiveExperts: Int? = nil, directT1: Bool = false,
        clampedReLU2: Bool = false,
        broadcastRow0: Bool = false,
        sortedTok: QWFPBufferSlice? = nil
    ) throws {
        guard down.rowsPerExpert > 0, down.k > 0, down.k % 32 == 0 else {
            throw QWGemmError.badShape("MXFP4 compact down requires k % 32 == 0")
        }
        let useSortedTok = !directT1 && sortedTok != nil
        let useRows16 = directT1 && !clampedReLU2 && down.rowsPerExpert <= 1024
        let flags: UInt32 = (sortedOrder ? 2 : 0) | (directT1 ? 4 : 0)
            | ((directT1 && broadcastRow0) ? 8 : 0) | (useSortedTok ? 16 : 0) | (useRows16 ? 32 : 0)
        let params = QWGemmFPCompactMoEParams(
            n: UInt32(down.rowsPerExpert), k: UInt32(down.k), topK: UInt32(topK),
            numExperts: UInt32(down.experts), wExpertRows: UInt32(down.rowsPerExpert),
            upRowBias: 0, inDtype: inDtype.rawValue, outDtype: outDtype.rawValue,
            flags: flags, gateCap: 0, upCap: 0)
        let kName: String
        if clampedReLU2 {
            kName = directT1 ? "qwg_moe_compact_mxfp4_down_t1_relu2" : "qwg_moe_compact_mxfp4_down_relu2"
        } else {
            kName = directT1 ? "qwg_moe_compact_mxfp4_down_t1" : "qwg_moe_compact_mxfp4_down"
        }
        let pso = try hal.pipeline(kName)
        enc.setComputePipelineState(pso)
        actIn.bind(enc, index: 0)
        down.weights.bind(enc, index: 1)
        down.scales.bind(enc, index: 2)
        expertOff.bind(enc, index: 3)
        activeExperts.bind(enc, index: 4)
        activeArgs.bind(enc, index: 5)
        sortedPairIdx.bind(enc, index: 6)
        slotOut.bind(enc, index: 7)
        enc.setPod(params, index: 8)
        if !directT1 { (sortedTok ?? sortedPairIdx).bind(enc, index: 9) }
        try dispatchCompactGrid(
            enc, pipeline: pso, name: kName, activeArgs: activeArgs,
            indirectOffset: MoEActiveBucketPlan.downIndirectByteOffset,
            gridX: useRows16 ? (down.rowsPerExpert + 15) / 16 : (down.rowsPerExpert + 31) / 32,
            maxActive: directT1 ? topK : (maxActiveExperts ?? down.experts),
            useIndirect: directT1 ? false : useIndirectDispatch,
            threadsPerTG: useRows16 ? 128 : 256)
    }

    /// Encodes compact active-expert `BF16` fused gate+up+SwiGLU (`T = 1..8`).
    public static func encodeMoECompactBF16GateUpSwiGLU(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        x: QWFPBufferSlice, gate: BF16MoEBank, up: BF16MoEBank? = nil,
        expertOff: QWFPBufferSlice, activeExperts: QWFPBufferSlice,
        activeArgs: QWFPBufferSlice, sortedTok: QWFPBufferSlice,
        sortedPairIdx: QWFPBufferSlice, actOut: QWFPBufferSlice,
        intermediate: Int, topK: Int,
        inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        gateCap: Float = 0, upCap: Float = 0,
        swigluClamp: QWSwiGLUClampSpec? = nil,
        sortedOrder: Bool = true, useIndirectDispatch: Bool = true,
        maxActiveExperts: Int? = nil, directT1: Bool = false,
        clampedReLU2: Bool = false
    ) throws {
        guard intermediate > 0, gate.k > 0 else {
            throw QWGemmError.badShape("BF16 compact gate_up requires positive intermediate and k")
        }
        let upBank = up ?? gate
        let isConcat = (up == nil)
        if isConcat && gate.rowsPerExpert < 2 * intermediate {
            throw QWGemmError.badShape("Concat gateUp BF16 bank rowsPerExpert \(gate.rowsPerExpert) < \(2 * intermediate)")
        }
        let flags: UInt32 = (sortedOrder ? 2 : 0) | (directT1 ? 4 : 0)
        let params = QWGemmFPCompactMoEParams(
            n: UInt32(intermediate), k: UInt32(gate.k), topK: UInt32(topK),
            numExperts: UInt32(gate.experts), wExpertRows: UInt32(gate.rowsPerExpert),
            upRowBias: UInt32(isConcat ? intermediate : 0),
            inDtype: inDtype.rawValue, outDtype: outDtype.rawValue,
            flags: flags, gateCap: gateCap, upCap: upCap)
        let kName = directT1 ? "qwg_moe_compact_bf16_gate_up_swiglu_t1" : "qwg_moe_compact_bf16_gate_up_swiglu"
        let pso = try hal.pipeline(kName, swigluClamp: (gateCap > 0 || upCap > 0) ? nil : swigluClamp)
        enc.setComputePipelineState(pso)
        x.bind(enc, index: 0)
        gate.weights.bind(enc, index: 1)
        upBank.weights.bind(enc, index: 2)
        expertOff.bind(enc, index: 3)
        activeExperts.bind(enc, index: 4)
        activeArgs.bind(enc, index: 5)
        sortedTok.bind(enc, index: 6)
        sortedPairIdx.bind(enc, index: 7)
        actOut.bind(enc, index: 8)
        enc.setPod(params, index: 9)
        try dispatchCompactGrid(
            enc, pipeline: pso, name: kName, activeArgs: activeArgs,
            indirectOffset: MoEActiveBucketPlan.gateUpIndirectByteOffset,
            gridX: (intermediate + 31) / 32,
            maxActive: directT1 ? topK : (maxActiveExperts ?? gate.experts),
            useIndirect: directT1 ? false : useIndirectDispatch)
    }

    /// Encodes compact active-expert `BF16` down projection (`T = 1..8`).
    public static func encodeMoECompactBF16Down(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        actIn: QWFPBufferSlice, down: BF16MoEBank,
        expertOff: QWFPBufferSlice, activeExperts: QWFPBufferSlice,
        activeArgs: QWFPBufferSlice, sortedPairIdx: QWFPBufferSlice,
        slotOut: QWFPBufferSlice, topK: Int,
        inDtype: QWFPElemDtype, outDtype: QWFPElemDtype,
        sortedOrder: Bool = true, useIndirectDispatch: Bool = true,
        maxActiveExperts: Int? = nil, directT1: Bool = false,
        clampedReLU2: Bool = false
    ) throws {
        guard down.rowsPerExpert > 0, down.k > 0 else {
            throw QWGemmError.badShape("BF16 compact down requires positive dimensions")
        }
        let flags: UInt32 = (sortedOrder ? 2 : 0) | (directT1 ? 4 : 0)
        let params = QWGemmFPCompactMoEParams(
            n: UInt32(down.rowsPerExpert), k: UInt32(down.k), topK: UInt32(topK),
            numExperts: UInt32(down.experts), wExpertRows: UInt32(down.rowsPerExpert),
            upRowBias: 0, inDtype: inDtype.rawValue, outDtype: outDtype.rawValue,
            flags: flags, gateCap: 0, upCap: 0)
        let kName = directT1 ? "qwg_moe_compact_bf16_down_t1" : "qwg_moe_compact_bf16_down"
        let pso = try hal.pipeline(kName)
        enc.setComputePipelineState(pso)
        actIn.bind(enc, index: 0)
        down.weights.bind(enc, index: 1)
        expertOff.bind(enc, index: 2)
        activeExperts.bind(enc, index: 3)
        activeArgs.bind(enc, index: 4)
        sortedPairIdx.bind(enc, index: 5)
        slotOut.bind(enc, index: 6)
        enc.setPod(params, index: 7)
        try dispatchCompactGrid(
            enc, pipeline: pso, name: kName, activeArgs: activeArgs,
            indirectOffset: MoEActiveBucketPlan.downIndirectByteOffset,
            gridX: (down.rowsPerExpert + 31) / 32,
            maxActive: directT1 ? topK : (maxActiveExperts ?? down.experts),
            useIndirect: directT1 ? false : useIndirectDispatch)
    }
}
