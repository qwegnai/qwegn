// QWGemmSWAR+MoE.swift — Compact decode and globally pre-quantized grouped MoE encoders for SWAR_W3.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWGemmSWAR {
    struct MoECompactParams {
        var n: UInt32
        var k: UInt32
        var numExperts: UInt32
        var residentE: UInt32
        var flags: UInt32
        var gateCap: Float
        var upCap: Float
    }

    struct MoENaxParams {
        var experts: UInt32
        var n: UInt32
        var k: UInt32
        var kg: UInt32
        var rowTiles: UInt32
        var colTiles: UInt32
    }

    private static func align256(_ bytes: Int) -> Int {
        ((max(1, bytes) + 255) / 256) * 256
    }

    public static func requiredMoESpecs(
        bits: Int = 3,
        useNAX: Bool,
        hasMoESoftcap: Bool = false,
        swigluClamps: [QWSwiGLUClampSpec] = [],
        swigluRotated: Bool? = nil
    ) -> [QWHalPipelineSpec] {
        guard bits == 3 else { return [] }
        let sr = swigluRotated
        var specs: [QWHalPipelineSpec] = [
            QWHalPipelineSpec(name: "qwg_quant_a8_perrow"),
            QWHalPipelineSpec(name: "qwg_moe_compact_swar3_gateup_f32"),
            QWHalPipelineSpec(name: "qwg_moe_compact_swar3_down_f32"),
        ]
        if hasMoESoftcap {
            specs.append(QWHalPipelineSpec(name: "qwg_moe_compact_swar3_gateup_f32", hasSoftcap: true))
        }
        for clamp in swigluClamps {
            specs.append(QWHalPipelineSpec(name: "qwg_moe_compact_swar3_gateup_f32", swigluClamp: clamp))
        }
        let gu = useNAX ? "qwg_moe_swar3_gateup_nax" : "qwg_moe_swar3_gateup_sg"
        let guS = useNAX ? "qwg_moe_swar3_gateup_swiglu_nax" : "qwg_moe_swar3_gateup_swiglu_sg"
        let dn = useNAX ? "qwg_moe_swar3_down_nax" : "qwg_moe_swar3_down_sg"
        specs.append(QWHalPipelineSpec(name: gu))
        specs.append(QWHalPipelineSpec(name: guS, swigluRotated: sr))
        specs.append(QWHalPipelineSpec(name: dn))
        for clamp in swigluClamps {
            specs.append(QWHalPipelineSpec(name: guS, swigluClamp: clamp, swigluRotated: sr))
        }
        return specs
    }

    public static func compactGateUpKernelName(bits: Int) -> String? {
        bits == 3 ? "qwg_moe_compact_swar3_gateup_f32" : nil
    }

    public static func compactDownKernelName(bits: Int) -> String? {
        bits == 3 ? "qwg_moe_compact_swar3_down_f32" : nil
    }

    public static func groupedGateUpKernelName(useNAX: Bool) -> String {
        useNAX ? "qwg_moe_swar3_gateup_nax" : "qwg_moe_swar3_gateup_sg"
    }

    public static func groupedGateUpSwiGLUKernelName(useNAX: Bool) -> String {
        useNAX ? "qwg_moe_swar3_gateup_swiglu_nax" : "qwg_moe_swar3_gateup_swiglu_sg"
    }

    public static func groupedDownKernelName(useNAX: Bool) -> String {
        useNAX ? "qwg_moe_swar3_down_nax" : "qwg_moe_swar3_down_sg"
    }

    public static func encodeCompactMoEGateUp(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        gateUp: QWWeightView, x: QWTensorValue,
        expertOff: QWTensorValue, activeExperts: QWTensorValue, activeIndirect: QWTensorValue,
        sortedTok: QWTensorValue, sortedPairIdx: QWTensorValue, actBuf: QWTensorValue,
        coldGateUp: QWWeightView?,
        intermediate: Int, hidden: Int, experts: Int, residentE: Int,
        activeGridY: Int, applyFwht: Bool, gateSoftcap: Float, upSoftcap: Float,
        swigluClamp: QWSwiGLUClampSpec?
    ) throws {
        let hasSoftcap = (gateSoftcap > 0 || upSoftcap > 0)
        enc.setComputePipelineState(try hal.pipeline(
            "qwg_moe_compact_swar3_gateup_f32",
            swigluClamp: hasSoftcap ? nil : swigluClamp,
            hasSoftcap: hasSoftcap
        ))
        gateUp.blocks.bind(enc, index: 0)
        x.bind(enc, index: 1)
        expertOff.bind(enc, index: 2)
        activeExperts.bind(enc, index: 3)
        activeIndirect.bind(enc, index: 4)
        sortedTok.bind(enc, index: 5)
        sortedPairIdx.bind(enc, index: 6)
        actBuf.bind(enc, index: 7)
        var params = MoECompactParams(
            n: UInt32(2 * intermediate), k: UInt32(hidden),
            numExperts: UInt32(experts), residentE: UInt32(residentE),
            flags: applyFwht ? 1 : 0, gateCap: gateSoftcap, upCap: upSoftcap
        )
        enc.setBytes(&params, length: MemoryLayout<MoECompactParams>.stride, index: 8)
        (coldGateUp ?? gateUp).blocks.bind(enc, index: 9)
        enc.dispatchThreadgroups(
            MTLSize(width: (intermediate + 31) / 32, height: activeGridY, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public static func encodeCompactMoEDown(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        down: QWWeightView, actBuf: QWTensorValue,
        expertOff: QWTensorValue, activeExperts: QWTensorValue, activeIndirect: QWTensorValue,
        sortedPairIdx: QWTensorValue, dnAccBuf: QWTensorValue,
        coldDown: QWWeightView?,
        hidden: Int, intermediate: Int, experts: Int, residentE: Int,
        activeGridY: Int
    ) throws {
        enc.setComputePipelineState(try hal.pipeline("qwg_moe_compact_swar3_down_f32"))
        down.blocks.bind(enc, index: 0)
        actBuf.bind(enc, index: 1)
        expertOff.bind(enc, index: 2)
        activeExperts.bind(enc, index: 3)
        activeIndirect.bind(enc, index: 4)
        sortedPairIdx.bind(enc, index: 5)
        dnAccBuf.bind(enc, index: 6)
        var params = MoECompactParams(
            n: UInt32(hidden), k: UInt32(intermediate),
            numExperts: UInt32(experts), residentE: UInt32(residentE),
            flags: 0, gateCap: 0, upCap: 0
        )
        enc.setBytes(&params, length: MemoryLayout<MoECompactParams>.stride, index: 7)
        (coldDown ?? down).blocks.bind(enc, index: 8)
        enc.dispatchThreadgroups(
            MTLSize(width: (hidden + 63) / 64, height: activeGridY, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    private static func resolveQuantTokens(xe: QWTensorValue, k: Int) -> Int {
        max(1, xe.shape.elementCount / max(1, k))
    }

    public static func encodeMoEGateUp(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, xe: QWTensorValue,
        bank: QWWeightView, expertOff: QWTensorValue, tileE: QWTensorValue,
        tileR: QWTensorValue, tileCount: QWTensorValue, gu16: QWTensorValue,
        rowsPerExpert: Int, tilePlan: QWGemm.MoETilePlan,
        sortedTok: QWTensorValue? = nil,
        coldBank: QWWeightView? = nil,
        tileFilter: QWGemm.MoETileFilter = .all,
        scratch explicitScratch: QWW4A8Scratch? = nil
    ) throws {
        guard bank.isSWAR, hal.caps.supportsSimdgroupMMA, rowsPerExpert % 16 == 0, bank.k % 64 == 0 else {
            throw QWGemmError.badWeights("encodeMoEGateUp \(bank.formatName) requires SWAR_W3 and simdgroup MMA")
        }
        let tokens = resolveQuantTokens(xe: xe, k: bank.k)
        let xqBytes = align256(tokens * bank.k)
        let xscBytes = align256(tokens * 4)
        let needBytes = xqBytes + xscBytes
        let scratch = try explicitScratch ?? QWGemmW4A8.resolveMoEScratch(hal: hal, rows: tokens, k: bank.k)
        guard scratch.byteLength >= needBytes else {
            throw QWGemmError.badWeights("QWW4A8Scratch byteLength \(scratch.byteLength) < SWAR MoE gateUp \(needBytes)")
        }
        let xqOffset = scratch.xqOffset
        let xscOffset = scratch.xqOffset + xqBytes
        try encodeQuantA8PerRow(
            enc, hal: hal, x: xe, rows: tokens, k: bank.k,
            dstBuffer: scratch.buffer, xqOffset: xqOffset, xscOffset: xscOffset,
            scratchForTag: scratch
        )
        let useNAX = hal.caps.isMetal4TensorCapable
        let residentE = bank.n / rowsPerExpert
        let experts = residentE + (coldBank?.n ?? 0) / rowsPerExpert
        let packedExperts = coldBank != nil
            ? ((UInt32(residentE & 0xFFFF) << 16) | UInt32(experts & 0xFFFF))
            : UInt32(experts)
        let colTiles = (rowsPerExpert + 63) / 64
        let grp = MoENaxParams(
            experts: packedExperts, n: UInt32(rowsPerExpert), k: UInt32(bank.k),
            kg: UInt32(bank.k / 64), rowTiles: 0, colTiles: UInt32(colTiles)
        )
        enc.setComputePipelineState(try hal.pipeline(groupedGateUpKernelName(useNAX: useNAX)))
        bank.blocks.bind(enc, index: 0)
        enc.setBuffer(scratch.buffer, offset: xqOffset, index: 1)
        enc.setBuffer(scratch.buffer, offset: xscOffset, index: 2)
        gu16.bind(enc, index: 3)
        enc.bindTensors(expertOff, tileE, tileR, tileCount, startIndex: 4)
        enc.setPod(grp, index: 8)
        enc.bindTensors(sortedTok ?? tileE, startIndex: 10)
        enc.setUInt32s(sortedTok != nil ? 1 : 0, startIndex: 11)
        (coldBank ?? bank).blocks.bind(enc, index: 12)
        QWGemm.dispatchTileChunks(
            enc, indirectBuffer: tileCount.region.buffer,
            baseByteOffset: tileCount.region.base + tileCount.offset + 16,
            colTiles: colTiles, maxTiles: tilePlan.maxTiles,
            flags: tileFilter.rawValue, flagsIndex: 9
        )
    }

    public static func encodeMoEGateUpSwiGLU(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, xe: QWTensorValue,
        bank: QWWeightView, expertOff: QWTensorValue, tileE: QWTensorValue,
        tileR: QWTensorValue, tileCount: QWTensorValue, out16: QWTensorValue,
        intermediate: Int, tilePlan: QWGemm.MoETilePlan,
        sortedTok: QWTensorValue? = nil,
        coldBank: QWWeightView? = nil,
        tileFilter: QWGemm.MoETileFilter = .all,
        swigluClamp: QWSwiGLUClampSpec? = nil,
        scratch explicitScratch: QWW4A8Scratch? = nil
    ) throws {
        let rowsPerExpert = 2 * intermediate
        guard bank.isSWAR, hal.caps.supportsSimdgroupMMA, intermediate % 32 == 0, bank.k % 64 == 0 else {
            throw QWGemmError.badWeights("encodeMoEGateUpSwiGLU \(bank.formatName) requires SWAR_W3, I%32==0, K%64==0")
        }
        let tokens = resolveQuantTokens(xe: xe, k: bank.k)
        let xqBytes = align256(tokens * bank.k)
        let xscBytes = align256(tokens * 4)
        let needBytes = xqBytes + xscBytes
        let scratch = try explicitScratch ?? QWGemmW4A8.resolveMoEScratch(hal: hal, rows: tokens, k: bank.k)
        guard scratch.byteLength >= needBytes else {
            throw QWGemmError.badWeights("QWW4A8Scratch byteLength \(scratch.byteLength) < SWAR MoE gateUpSwiGLU \(needBytes)")
        }
        let xqOffset = scratch.xqOffset
        let xscOffset = scratch.xqOffset + xqBytes
        try encodeQuantA8PerRow(
            enc, hal: hal, x: xe, rows: tokens, k: bank.k,
            dstBuffer: scratch.buffer, xqOffset: xqOffset, xscOffset: xscOffset,
            scratchForTag: scratch
        )
        let useNAX = hal.caps.isMetal4TensorCapable
        let residentE = bank.n / rowsPerExpert
        let experts = residentE + (coldBank?.n ?? 0) / rowsPerExpert
        let packedExperts = coldBank != nil
            ? ((UInt32(residentE & 0xFFFF) << 16) | UInt32(experts & 0xFFFF))
            : UInt32(experts)
        let colTiles = intermediate / 32
        let grp = MoENaxParams(
            experts: packedExperts, n: UInt32(rowsPerExpert), k: UInt32(bank.k),
            kg: UInt32(bank.k / 64), rowTiles: 0, colTiles: UInt32(colTiles)
        )
        let swRot: Bool? = (bank.isRotated != hal.weightBasis.rotatesActivations) ? bank.isRotated : nil
        enc.setComputePipelineState(try hal.pipeline(
            groupedGateUpSwiGLUKernelName(useNAX: useNAX), swigluClamp: swigluClamp, swigluRotated: swRot
        ))
        bank.blocks.bind(enc, index: 0)
        enc.setBuffer(scratch.buffer, offset: xqOffset, index: 1)
        enc.setBuffer(scratch.buffer, offset: xscOffset, index: 2)
        out16.bind(enc, index: 3)
        enc.bindTensors(expertOff, tileE, tileR, tileCount, startIndex: 4)
        enc.setPod(grp, index: 8)
        enc.bindTensors(sortedTok ?? tileE, startIndex: 10)
        enc.setUInt32s(sortedTok != nil ? 1 : 0, startIndex: 11)
        (coldBank ?? bank).blocks.bind(enc, index: 12)
        QWGemm.dispatchTileChunks(
            enc, indirectBuffer: tileCount.region.buffer,
            baseByteOffset: tileCount.region.base + tileCount.offset + 16,
            colTiles: colTiles, maxTiles: tilePlan.maxTiles,
            flags: tileFilter.rawValue, flagsIndex: 9
        )
    }

    public static func encodeMoEDown(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, xHi: QWTensorValue,
        bank: QWWeightView, expertOff: QWTensorValue, tileE: QWTensorValue,
        tileR: QWTensorValue, tileCount: QWTensorValue, y: QWTensorValue,
        rowsPerExpert: Int, tilePlan: QWGemm.MoETilePlan,
        coldBank: QWWeightView? = nil,
        tileFilter: QWGemm.MoETileFilter = .all,
        deadGu16: QWTensorValue? = nil,
        scratch explicitScratch: QWW4A8Scratch? = nil
    ) throws {
        guard bank.isSWAR, hal.caps.supportsSimdgroupMMA, rowsPerExpert % 16 == 0, bank.k % 64 == 0 else {
            throw QWGemmError.badWeights("encodeMoEDown \(bank.formatName) requires SWAR_W3 and simdgroup MMA")
        }
        let pairs = resolveQuantTokens(xe: xHi, k: bank.k)
        let xqBytes = align256(pairs * bank.k)
        let xscBytes = align256(pairs * 4)
        let needBytes = xqBytes + xscBytes

        let dstBuffer: any MTLBuffer
        let xqOffset: Int
        let xscOffset: Int
        let tagScratch: QWW4A8Scratch?
        if let gu = deadGu16, gu.bytes >= needBytes {
            dstBuffer = gu.region.buffer
            xqOffset = gu.region.base + gu.offset
            xscOffset = xqOffset + xqBytes
            tagScratch = nil
        } else {
            let scratch = try explicitScratch ?? QWGemmW4A8.resolveMoEScratch(hal: hal, rows: pairs, k: bank.k)
            guard scratch.byteLength >= needBytes else {
                throw QWGemmError.badWeights("QWW4A8Scratch byteLength \(scratch.byteLength) < SWAR MoE down \(needBytes)")
            }
            dstBuffer = scratch.buffer
            xqOffset = scratch.xqOffset
            xscOffset = scratch.xqOffset + xqBytes
            tagScratch = scratch
        }
        try encodeQuantA8PerRow(
            enc, hal: hal, x: xHi, rows: pairs, k: bank.k,
            dstBuffer: dstBuffer, xqOffset: xqOffset, xscOffset: xscOffset,
            scratchForTag: tagScratch
        )
        let useNAX = hal.caps.isMetal4TensorCapable
        let residentE = bank.n / rowsPerExpert
        let experts = residentE + (coldBank?.n ?? 0) / rowsPerExpert
        let packedExperts = coldBank != nil
            ? ((UInt32(residentE & 0xFFFF) << 16) | UInt32(experts & 0xFFFF))
            : UInt32(experts)
        let colTiles = (rowsPerExpert + 63) / 64
        let grp = MoENaxParams(
            experts: packedExperts, n: UInt32(rowsPerExpert), k: UInt32(bank.k),
            kg: UInt32(bank.k / 64), rowTiles: 0, colTiles: UInt32(colTiles)
        )
        enc.setComputePipelineState(try hal.pipeline(groupedDownKernelName(useNAX: useNAX)))
        bank.blocks.bind(enc, index: 0)
        enc.setBuffer(dstBuffer, offset: xqOffset, index: 1)
        enc.setBuffer(dstBuffer, offset: xscOffset, index: 2)
        y.bind(enc, index: 3)
        enc.bindTensors(expertOff, tileE, tileR, tileCount, startIndex: 4)
        enc.setPod(grp, index: 8)
        (coldBank ?? bank).blocks.bind(enc, index: 10)
        let tbFlags: UInt32 = ((y.shape.dtype == .f16) ? 0x8000_0000 : 0) | tileFilter.rawValue
        let tcBase = tileCount.region.base + tileCount.offset
        QWGemm.dispatchTileChunks(
            enc, indirectBuffer: tileCount.region.buffer,
            baseByteOffset: tcBase + tilePlan.downIndirectByteOffset,
            colTiles: colTiles, maxTiles: tilePlan.maxTiles,
            flags: tbFlags, flagsIndex: 9
        )
    }
}
