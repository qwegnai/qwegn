// QWGemmW4A8+MoE.swift — Indexed MoE Tile16_W4A8/W8A8 compact, T=1 direct, and pre-quantized grouped NAX encoders.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWGemmW4A8 {
    public static func requiredMoESpecs(
        group: Int,
        bits: Int = 4,
        useNAX: Bool,
        hasMoESoftcap: Bool = false,
        swigluClamps: [QWSwiGLUClampSpec] = [],
        tile16DirectBias: Bool? = nil,
        swigluRotated: Bool? = nil
    ) -> [QWHalPipelineSpec] {
        guard let guC = compactGateUpKernelName(group: group, bits: bits),
              let dnC = compactDownKernelName(group: group, bits: bits),
              let guR1 = r1GateUpKernelName(group: group, bits: bits),
              let dnComb = downSharedCombineKernelName(group: group, bits: bits),
              let guN = naxGateUpKernelName(group: group, bits: bits),
              let guSN = naxGateUpSwiGLUKernelName(group: group, bits: bits),
              let dnN = naxDownKernelName(group: group, bits: bits) else { return [] }
        let db = tile16DirectBias
        let sr = swigluRotated
        var specs: [QWHalPipelineSpec] = [
            QWHalPipelineSpec(name: "qwg_quant_a8_g\(group)"),
            QWHalPipelineSpec(name: guC, tile16DirectBias: db),
            QWHalPipelineSpec(name: dnC, tile16DirectBias: db),
            QWHalPipelineSpec(name: guR1, tile16DirectBias: db, swigluRotated: sr),
            QWHalPipelineSpec(name: dnComb, tile16DirectBias: db),
        ]
        if hasMoESoftcap {
            specs.append(QWHalPipelineSpec(name: guC, hasSoftcap: true, tile16DirectBias: db))
            specs.append(QWHalPipelineSpec(name: guR1, hasSoftcap: true, tile16DirectBias: db, swigluRotated: sr))
        }
        for clamp in swigluClamps {
            specs.append(QWHalPipelineSpec(name: guC, swigluClamp: clamp, tile16DirectBias: db))
            specs.append(QWHalPipelineSpec(name: guR1, swigluClamp: clamp, tile16DirectBias: db, swigluRotated: sr))
        }
        if useNAX {
            specs.append(QWHalPipelineSpec(name: guN, tile16DirectBias: db))
            specs.append(QWHalPipelineSpec(name: guSN, tile16DirectBias: db, swigluRotated: sr))
            specs.append(QWHalPipelineSpec(name: dnN, tile16DirectBias: db))
            for clamp in swigluClamps {
                specs.append(QWHalPipelineSpec(name: guSN, swigluClamp: clamp, tile16DirectBias: db, swigluRotated: sr))
            }
        }
        return specs
    }

    public static func compactGateUpKernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_moe_compact_\(p)_g\(group)_gateup_f32"
    }

    public static func compactDownKernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_moe_compact_\(p)_g\(group)_down_f32"
    }

    public static func r1GateUpKernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_moe_gateup_\(p)_g\(group)_f32_r1"
    }

    public static func downSharedCombineKernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_moe_down_shared_combine_\(p)_g\(group)_f32"
    }

    internal static func r1GateUpPipeline(
        hal: QWHal, bank: QWWeightView, clamp: QWSwiGLUClampSpec?, hasSoftcap: Bool
    ) throws -> any MTLComputePipelineState {
        guard let name = r1GateUpKernelName(group: bank.groupSize, bits: bank.bits) else {
            throw QWGemmError.badWeights("no W\(bank.bits)A8 moe gateup r1 kernel for group \(bank.groupSize)")
        }
        let cross: Bool? = (bank.isRotated != hal.weightBasis.rotatesActivations) ? bank.isRotated : nil
        return try hal.pipeline(name, swigluClamp: clamp, hasSoftcap: hasSoftcap, tile16DirectBias: cross, swigluRotated: cross)
    }

    internal static func downSharedCombinePipeline(hal: QWHal, bank: QWWeightView) throws -> any MTLComputePipelineState {
        guard let name = downSharedCombineKernelName(group: bank.groupSize, bits: bank.bits) else {
            throw QWGemmError.badWeights("no W\(bank.bits)A8 moe down combine kernel for group \(bank.groupSize)")
        }
        let cross: Bool? = (bank.isRotated != hal.weightBasis.rotatesActivations) ? bank.isRotated : nil
        return try hal.pipeline(name, tile16DirectBias: cross)
    }

    public static func naxGateUpKernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_moe_\(p)_g\(group)_gateup_nax"
    }

    public static func naxGateUpSwiGLUKernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_moe_\(p)_g\(group)_gateup_swiglu_nax"
    }

    public static func naxDownKernelName(group: Int, bits: Int = 4) -> String? {
        guard supports(bits: bits, group: group), let p = formatPrefix(bits: bits) else { return nil }
        return "qwg_moe_\(p)_g\(group)_down_nax"
    }

    /// Reuses `hal.w4a8Scratch` whenever `maxRows * maxK >= rows * k` (exact for `k % 64 == 0`).
    internal static func resolveMoEScratch(hal: QWHal, rows: Int, k: Int) throws -> QWW4A8Scratch {
        if let existing = hal.w4a8Scratch, existing.maxRows * existing.maxK >= rows * k {
            return existing
        }
        return try hal.prepareW4A8Scratch(maxRows: rows, maxK: k)
    }

    public static func encodeMoEGateUpNax(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, xe: QWTensorValue,
        bank: QWWeightView, expertOff: QWTensorValue, tileE: QWTensorValue,
        tileR: QWTensorValue, tileCount: QWTensorValue, gu16: QWTensorValue,
        rowsPerExpert: Int, tilePlan: QWGemm.MoETilePlan,
        sortedTok: QWTensorValue? = nil,
        coldBank: QWWeightView? = nil,
        tileFilter: QWGemm.MoETileFilter = .all,
        tokens: Int? = nil
    ) throws {
        guard bank.isInt8NAX, hal.caps.isMetal4TensorCapable, let name = naxGateUpKernelName(group: bank.groupSize, bits: bank.bits) else {
            throw QWGemmError.badWeights("encodeMoEGateUpNax \(bank.formatName) requires Metal 4 NAX and W4A8/W8A8 weights")
        }
        precondition(rowsPerExpert % 16 == 0 && bank.k % bank.groupSize == 0,
                     "W4A8 MoE NAX gate/up requires N%16==0 and K%G==0")
        let xRows = max(1, sortedTok == nil ? tilePlan.pairs : (tokens ?? min(xe.shape.elementCount / bank.k, tilePlan.pairs)))
        let scratch = try resolveMoEScratch(hal: hal, rows: xRows, k: bank.k)
        try encodeQuantA8(enc, hal: hal, x: xe, xByteOffset: 0, rows: xRows, k: bank.k,
                          group: bank.groupSize, xStride: bank.k, scratch: scratch)
        let residentE = bank.n / rowsPerExpert
        let experts = residentE + (coldBank?.n ?? 0) / rowsPerExpert
        let packedExperts = coldBank != nil
            ? ((UInt32(residentE & 0xFFFF) << 16) | UInt32(experts & 0xFFFF))
            : UInt32(experts)
        let colTiles = (rowsPerExpert + 63) / 64
        let grp = QWNaxGroupedParams(
            experts: packedExperts, n: UInt32(rowsPerExpert), k: UInt32(bank.k),
            blocksPerRow: UInt32(bank.k / bank.groupSize), rowTiles: UInt32(xRows), colTiles: UInt32(colTiles))
        let directBias: Bool? = (bank.isRotated != hal.weightBasis.rotatesActivations) ? bank.isRotated : nil
        enc.setComputePipelineState(try hal.pipeline(name, tile16DirectBias: directBias))
        bank.blocks.bind(enc, index: 0)
        enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
        enc.bindTensors(gu16, expertOff, tileE, tileR, tileCount, startIndex: 2)
        enc.setPod(grp, index: 7)
        enc.bindTensors(sortedTok ?? tileE, startIndex: 9)
        enc.setUInt32s(sortedTok != nil ? 1 : 0, startIndex: 10)
        (coldBank ?? bank).blocks.bind(enc, index: 11)
        enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 12)
        enc.setBuffer(scratch.buffer, offset: scratch.xsumOffset, index: 13)
        QWGemm.dispatchTileChunks(
            enc, indirectBuffer: tileCount.region.buffer,
            baseByteOffset: tileCount.region.base + tileCount.offset + 16,
            colTiles: colTiles, maxTiles: tilePlan.maxTiles,
            flags: tileFilter.rawValue, flagsIndex: 8)
    }

    public static func encodeMoEGateUpSwiGLUNax(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, xe: QWTensorValue,
        bank: QWWeightView, expertOff: QWTensorValue, tileE: QWTensorValue,
        tileR: QWTensorValue, tileCount: QWTensorValue, out16: QWTensorValue,
        intermediate: Int, tilePlan: QWGemm.MoETilePlan,
        sortedTok: QWTensorValue? = nil,
        coldBank: QWWeightView? = nil,
        tileFilter: QWGemm.MoETileFilter = .all,
        swigluClamp: QWSwiGLUClampSpec? = nil,
        tokens: Int? = nil,
        skipQuantA8: Bool = false
    ) throws {
        guard bank.isInt8NAX, hal.caps.isMetal4TensorCapable, let name = naxGateUpSwiGLUKernelName(group: bank.groupSize, bits: bank.bits) else {
            throw QWGemmError.badWeights("encodeMoEGateUpSwiGLUNax \(bank.formatName) requires Metal 4 NAX and W4A8/W8A8 weights")
        }
        let rowsPerExpert = 2 * intermediate
        precondition(intermediate % 32 == 0 && bank.k % bank.groupSize == 0,
                     "W4A8 MoE NAX SwiGLU requires I%32==0 and K%G==0")
        let xRows = max(1, sortedTok == nil ? tilePlan.pairs : (tokens ?? min(xe.shape.elementCount / bank.k, tilePlan.pairs)))
        let scratch = try resolveMoEScratch(hal: hal, rows: xRows, k: bank.k)
        if !skipQuantA8 {
            try encodeQuantA8(enc, hal: hal, x: xe, xByteOffset: 0, rows: xRows, k: bank.k,
                              group: bank.groupSize, xStride: bank.k, scratch: scratch)
        }
        let residentE = bank.n / rowsPerExpert
        let experts = residentE + (coldBank?.n ?? 0) / rowsPerExpert
        let packedExperts = coldBank != nil
            ? ((UInt32(residentE & 0xFFFF) << 16) | UInt32(experts & 0xFFFF))
            : UInt32(experts)
        let colTiles = intermediate / 32
        let grp = QWNaxGroupedParams(
            experts: packedExperts, n: UInt32(rowsPerExpert), k: UInt32(bank.k),
            blocksPerRow: UInt32(bank.k / bank.groupSize), rowTiles: UInt32(xRows), colTiles: UInt32(colTiles))
        let directBias: Bool? = (bank.isRotated != hal.weightBasis.rotatesActivations) ? bank.isRotated : nil
        let swRot: Bool? = (bank.isRotated != hal.weightBasis.rotatesActivations) ? bank.isRotated : nil
        enc.setComputePipelineState(try hal.pipeline(name, swigluClamp: swigluClamp, tile16DirectBias: directBias, swigluRotated: swRot))
        bank.blocks.bind(enc, index: 0)
        enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
        enc.bindTensors(out16, expertOff, tileE, tileR, tileCount, startIndex: 2)
        enc.setPod(grp, index: 7)
        enc.bindTensors(sortedTok ?? tileE, startIndex: 9)
        enc.setUInt32s(sortedTok != nil ? 1 : 0, startIndex: 10)
        (coldBank ?? bank).blocks.bind(enc, index: 11)
        enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 12)
        enc.setBuffer(scratch.buffer, offset: scratch.xsumOffset, index: 13)
        QWGemm.dispatchTileChunks(
            enc, indirectBuffer: tileCount.region.buffer,
            baseByteOffset: tileCount.region.base + tileCount.offset + 16,
            colTiles: colTiles, maxTiles: tilePlan.maxTiles,
            flags: tileFilter.rawValue, flagsIndex: 8)
    }

    public static func encodeMoEDownNax(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, xHi: QWTensorValue,
        bank: QWWeightView, expertOff: QWTensorValue, tileE: QWTensorValue,
        tileR: QWTensorValue, tileCount: QWTensorValue, y: QWTensorValue,
        rowsPerExpert: Int, tilePlan: QWGemm.MoETilePlan,
        coldBank: QWWeightView? = nil,
        tileFilter: QWGemm.MoETileFilter = .all
    ) throws {
        guard bank.isInt8NAX, hal.caps.isMetal4TensorCapable, let name = naxDownKernelName(group: bank.groupSize, bits: bank.bits) else {
            throw QWGemmError.badWeights("encodeMoEDownNax \(bank.formatName) requires Metal 4 NAX and W4A8/W8A8 weights")
        }
        precondition(rowsPerExpert % 16 == 0 && bank.k % bank.groupSize == 0,
                     "W4A8 MoE NAX down requires N%16==0 and K%G==0")
        let xRows = max(1, tilePlan.pairs)
        let scratch = try resolveMoEScratch(hal: hal, rows: xRows, k: bank.k)
        try encodeQuantA8(enc, hal: hal, x: xHi, xByteOffset: 0, rows: xRows, k: bank.k,
                          group: bank.groupSize, xStride: bank.k, scratch: scratch)
        let residentE = bank.n / rowsPerExpert
        let experts = residentE + (coldBank?.n ?? 0) / rowsPerExpert
        let packedExperts = coldBank != nil
            ? ((UInt32(residentE & 0xFFFF) << 16) | UInt32(experts & 0xFFFF))
            : UInt32(experts)
        let colTiles = (rowsPerExpert + 63) / 64
        let grp = QWNaxGroupedParams(
            experts: packedExperts, n: UInt32(rowsPerExpert), k: UInt32(bank.k),
            blocksPerRow: UInt32(bank.k / bank.groupSize), rowTiles: UInt32(xRows), colTiles: UInt32(colTiles))
        let directBias: Bool? = (bank.isRotated != hal.weightBasis.rotatesActivations) ? bank.isRotated : nil
        enc.setComputePipelineState(try hal.pipeline(name, tile16DirectBias: directBias))
        bank.blocks.bind(enc, index: 0)
        enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
        enc.bindTensors(y, expertOff, tileE, tileR, tileCount, startIndex: 2)
        enc.setPod(grp, index: 7)
        (coldBank ?? bank).blocks.bind(enc, index: 9)
        enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 10)
        enc.setBuffer(scratch.buffer, offset: scratch.xsumOffset, index: 11)
        let tbFlags: UInt32 = ((y.shape.dtype == .f16) ? 0x8000_0000 : 0) | tileFilter.rawValue
        let tcBase = tileCount.region.base + tileCount.offset
        QWGemm.dispatchTileChunks(
            enc, indirectBuffer: tileCount.region.buffer,
            baseByteOffset: tcBase + tilePlan.downIndirectByteOffset,
            colTiles: colTiles, maxTiles: tilePlan.maxTiles,
            flags: tbFlags, flagsIndex: 8)
    }
}
