// QWGemmW4A8+MoE.swift — Indexed MoE Tile16_W4A8 (G64/G128/G256) compact decode and grouped NAX encoders.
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
        swigluClamps: [QWSwiGLUClampSpec] = []
    ) -> [QWHalPipelineSpec] {
        guard let guC = compactGateUpKernelName(group: group, bits: bits),
              let dnC = compactDownKernelName(group: group, bits: bits),
              let guN = naxGateUpKernelName(group: group, bits: bits),
              let guSN = naxGateUpSwiGLUKernelName(group: group, bits: bits),
              let dnN = naxDownKernelName(group: group, bits: bits) else { return [] }
        var specs: [QWHalPipelineSpec] = [
            QWHalPipelineSpec(name: guC),
            QWHalPipelineSpec(name: dnC),
        ]
        if hasMoESoftcap {
            specs.append(QWHalPipelineSpec(name: guC, hasSoftcap: true))
        }
        for clamp in swigluClamps {
            specs.append(QWHalPipelineSpec(name: guC, swigluClamp: clamp))
        }
        if useNAX {
            specs.append(QWHalPipelineSpec(name: guN))
            specs.append(QWHalPipelineSpec(name: guSN))
            specs.append(QWHalPipelineSpec(name: dnN))
            for clamp in swigluClamps {
                specs.append(QWHalPipelineSpec(name: guSN, swigluClamp: clamp))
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

    public static func encodeMoEGateUpNax(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, xe: QWTensorValue,
        bank: QWWeightView, expertOff: QWTensorValue, tileE: QWTensorValue,
        tileR: QWTensorValue, tileCount: QWTensorValue, gu16: QWTensorValue,
        rowsPerExpert: Int, tilePlan: QWGemm.MoETilePlan,
        sortedTok: QWTensorValue? = nil,
        coldBank: QWWeightView? = nil,
        tileFilter: QWGemm.MoETileFilter = .all
    ) throws {
        guard bank.isInt8NAX, hal.caps.isMetal4TensorCapable, let name = naxGateUpKernelName(group: bank.groupSize, bits: bank.bits) else {
            throw QWGemmError.badWeights("encodeMoEGateUpNax \(bank.formatName) requires Metal 4 NAX and W4A8/W8A8 weights")
        }
        precondition(rowsPerExpert % 16 == 0 && bank.k % bank.groupSize == 0,
                     "W4A8 MoE NAX gate/up requires N%16==0 and K%G==0")
        let residentE = bank.n / rowsPerExpert
        let experts = residentE + (coldBank?.n ?? 0) / rowsPerExpert
        let packedExperts = coldBank != nil
            ? ((UInt32(residentE & 0xFFFF) << 16) | UInt32(experts & 0xFFFF))
            : UInt32(experts)
        let colTiles = (rowsPerExpert + 63) / 64
        let grp = QWNaxGroupedParams(
            experts: packedExperts, n: UInt32(rowsPerExpert), k: UInt32(bank.k),
            blocksPerRow: UInt32(bank.k / bank.groupSize), rowTiles: 0, colTiles: UInt32(colTiles))
        enc.setComputePipelineState(try hal.pipeline(name))
        enc.bindTensors(bank.blocks, xe, gu16, expertOff, tileE, tileR, tileCount, startIndex: 0)
        enc.setPod(grp, index: 7)
        enc.bindTensors(sortedTok ?? tileE, startIndex: 9)
        enc.setUInt32s(sortedTok != nil ? 1 : 0, startIndex: 10)
        (coldBank ?? bank).blocks.bind(enc, index: 11)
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
        swigluClamp: QWSwiGLUClampSpec? = nil
    ) throws {
        guard bank.isInt8NAX, hal.caps.isMetal4TensorCapable, let name = naxGateUpSwiGLUKernelName(group: bank.groupSize, bits: bank.bits) else {
            throw QWGemmError.badWeights("encodeMoEGateUpSwiGLUNax \(bank.formatName) requires Metal 4 NAX and W4A8/W8A8 weights")
        }
        let rowsPerExpert = 2 * intermediate
        precondition(intermediate % 32 == 0 && bank.k % bank.groupSize == 0,
                     "W4A8 MoE NAX SwiGLU requires I%32==0 and K%G==0")
        let residentE = bank.n / rowsPerExpert
        let experts = residentE + (coldBank?.n ?? 0) / rowsPerExpert
        let packedExperts = coldBank != nil
            ? ((UInt32(residentE & 0xFFFF) << 16) | UInt32(experts & 0xFFFF))
            : UInt32(experts)
        let colTiles = intermediate / 32
        let grp = QWNaxGroupedParams(
            experts: packedExperts, n: UInt32(rowsPerExpert), k: UInt32(bank.k),
            blocksPerRow: UInt32(bank.k / bank.groupSize), rowTiles: 0, colTiles: UInt32(colTiles))
        enc.setComputePipelineState(try hal.pipeline(name, swigluClamp: swigluClamp))
        enc.bindTensors(bank.blocks, xe, out16, expertOff, tileE, tileR, tileCount, startIndex: 0)
        enc.setPod(grp, index: 7)
        enc.bindTensors(sortedTok ?? tileE, startIndex: 9)
        enc.setUInt32s(sortedTok != nil ? 1 : 0, startIndex: 10)
        (coldBank ?? bank).blocks.bind(enc, index: 11)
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
        let residentE = bank.n / rowsPerExpert
        let experts = residentE + (coldBank?.n ?? 0) / rowsPerExpert
        let packedExperts = coldBank != nil
            ? ((UInt32(residentE & 0xFFFF) << 16) | UInt32(experts & 0xFFFF))
            : UInt32(experts)
        let colTiles = (rowsPerExpert + 63) / 64
        let grp = QWNaxGroupedParams(
            experts: packedExperts, n: UInt32(rowsPerExpert), k: UInt32(bank.k),
            blocksPerRow: UInt32(bank.k / bank.groupSize), rowTiles: 0, colTiles: UInt32(colTiles))
        enc.setComputePipelineState(try hal.pipeline(name))
        enc.bindTensors(bank.blocks, xHi, y, expertOff, tileE, tileR, tileCount, startIndex: 0)
        enc.setPod(grp, index: 7)
        (coldBank ?? bank).blocks.bind(enc, index: 9)
        let tbFlags: UInt32 = ((y.shape.dtype == .f16) ? 0x8000_0000 : 0) | tileFilter.rawValue
        let tcBase = tileCount.region.base + tileCount.offset
        QWGemm.dispatchTileChunks(
            enc, indirectBuffer: tileCount.region.buffer,
            baseByteOffset: tcBase + tilePlan.downIndirectByteOffset,
            colTiles: colTiles, maxTiles: tilePlan.maxTiles,
            flags: tbFlags, flagsIndex: 8)
    }
}
