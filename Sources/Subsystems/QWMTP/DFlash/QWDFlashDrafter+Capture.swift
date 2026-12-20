// QWDFlashDrafter+Capture.swift — Target hidden-state tap capture and proposal staging.

import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWLoad

/// Lightweight target hidden-state capture view shared by DFlash2 speculation and offline tap export.
public struct QWTapCaptureSink: @unchecked Sendable {
    public let targetLayerIds: [Int]
    public let targetLayerSlotMap: [Int]
    public let usesVirtualLayerCapture: Bool
    public let hiddenSize: Int
    public let maxRows: Int
    public let buffer: QWTensorValue
    public let requiresUseResource: Bool
    public let hcTapReduction: QWDFlashConfig.HCTapReduction
    let psoCaptureTarget: any MTLComputePipelineState
    let psoCaptureHC: any MTLComputePipelineState

    public init(
        targetLayerIds: [Int],
        targetLayerSlotMap: [Int],
        usesVirtualLayerCapture: Bool,
        hiddenSize: Int,
        maxRows: Int,
        buffer: QWTensorValue,
        requiresUseResource: Bool,
        hcTapReduction: QWDFlashConfig.HCTapReduction = .streamMean,
        psoCaptureTarget: any MTLComputePipelineState,
        psoCaptureHC: any MTLComputePipelineState
    ) {
        self.targetLayerIds = targetLayerIds
        self.targetLayerSlotMap = targetLayerSlotMap
        self.usesVirtualLayerCapture = usesVirtualLayerCapture
        self.hiddenSize = hiddenSize
        self.maxRows = maxRows
        self.buffer = buffer
        self.requiresUseResource = requiresUseResource
        self.hcTapReduction = hcTapReduction
        self.psoCaptureTarget = psoCaptureTarget
        self.psoCaptureHC = psoCaptureHC
    }

    public static func makeUnrotated(
        hal: QWHal,
        geometry: QWModelGeometry,
        targetLayerIds: [Int],
        virtualLayerCapture: Bool,
        maxRows: Int,
        hcTapReduction: QWDFlashConfig.HCTapReduction = .streamMean,
        maxBufferBytes: Int = 256 << 20
    ) throws -> (sink: QWTapCaptureSink, effectiveMaxRows: Int) {
        guard geometry.hidden > 0, geometry.hidden % 8 == 0 else {
            throw QWDFlashError.state("tap capture requires hidden divisible by 8 (got \(geometry.hidden))")
        }
        guard !targetLayerIds.isEmpty, Set(targetLayerIds).count == targetLayerIds.count else {
            throw QWDFlashError.state("tap capture requires non-empty unique targetLayerIds")
        }
        let layerBound = virtualLayerCapture ? max(geometry.numLayers, geometry.numVirtualLayers) : geometry.numLayers
        var slotMap = [Int](repeating: -1, count: layerBound + 1)
        for (slot, lid) in targetLayerIds.enumerated() {
            guard (0...layerBound).contains(lid) else {
                throw QWDFlashError.state("tap layer id \(lid) out of range 0...\(layerBound)")
            }
            slotMap[lid] = slot
        }
        let bytesPerRow = targetLayerIds.count * geometry.hidden * 2
        let effectiveRows = min(max(1, maxRows), max(1, maxBufferBytes / max(1, bytesPerRow)))
        let bufBytes = max(16, effectiveRows * bytesPerRow)
        guard let mtlBuf = hal.device.makeBuffer(length: bufBytes, options: .storageModeShared) else {
            throw QWDFlashError.state("failed to allocate \(bufBytes)-byte tap capture buffer")
        }
        let region = QWMRegion(buffer: mtlBuf, base: 0, length: bufBytes)
        let tv = QWTensorValue(
            region: region,
            offset: 0,
            shape: QWTensorShape([effectiveRows * targetLayerIds.count * geometry.hidden], .f16)
        )
        let psoTarget = try hal.pipeline(
            "qwg_dflash_capture_target_hidden",
            fcDrafterRotated: false,
            fcHeadRotated: false
        )
        let psoHC = try hal.pipeline(
            "qwg_dflash_capture_hc_hidden",
            fcDrafterRotated: false,
            fcHeadRotated: false
        )
        let sink = QWTapCaptureSink(
            targetLayerIds: targetLayerIds,
            targetLayerSlotMap: slotMap,
            usesVirtualLayerCapture: virtualLayerCapture,
            hiddenSize: geometry.hidden,
            maxRows: effectiveRows,
            buffer: tv,
            requiresUseResource: true,
            hcTapReduction: hcTapReduction,
            psoCaptureTarget: psoTarget,
            psoCaptureHC: psoHC
        )
        return (sink, effectiveRows)
    }

    @inline(__always)
    public func slot(forVirtualLayer v: Int, physicalLayer p: Int) -> Int {
        let idx = usesVirtualLayerCapture ? v : p
        guard (0..<targetLayerSlotMap.count).contains(idx) else { return -1 }
        return targetLayerSlotMap[idx]
    }

    public func encodeCaptureTargetHidden(
        _ enc: any MTLComputeCommandEncoder,
        source: QWTensorValue,
        srcRowOffset: Int,
        dstRowOffset: Int,
        rows: Int,
        slot: Int
    ) {
        guard rows > 0,
              dstRowOffset >= 0,
              dstRowOffset + rows <= maxRows,
              (0..<targetLayerIds.count).contains(slot) else { return }
        if requiresUseResource {
            enc.useResource(buffer.region.buffer, usage: .write)
        }
        enc.setComputePipelineState(psoCaptureTarget)
        source.bind(enc, index: 0)
        buffer.bind(enc, index: 1)
        var sOff = UInt32(srcRowOffset), dOff = UInt32(dstRowOffset), slotU = UInt32(slot)
        var hiddenU4 = UInt32(hiddenSize / 8)
        var totalSlots = UInt32(targetLayerIds.count)
        enc.setBytes(&sOff, length: 4, index: 2)
        enc.setBytes(&dOff, length: 4, index: 3)
        enc.setBytes(&slotU, length: 4, index: 4)
        enc.setBytes(&hiddenU4, length: 4, index: 5)
        enc.setBytes(&totalSlots, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public func encodeCaptureHCTargetHidden(
        _ enc: any MTLComputeCommandEncoder,
        base: QWTensorValue,
        srcRowOffset: Int,
        dstRowOffset: Int,
        rows: Int,
        slot: Int,
        hc: Int,
        deferredInject: (src: QWTensorValue, inj: QWTensorValue, isMHC: Bool)? = nil
    ) {
        guard rows > 0,
              hc > 0,
              dstRowOffset >= 0,
              dstRowOffset + rows <= maxRows,
              (0..<targetLayerIds.count).contains(slot) else { return }
        if requiresUseResource {
            enc.useResource(buffer.region.buffer, usage: .write)
        }
        enc.setComputePipelineState(psoCaptureHC)
        base.bind(enc, index: 0)
        if let inj = deferredInject {
            inj.src.bind(enc, index: 1)
            inj.inj.bind(enc, index: 2)
        } else {
            base.bind(enc, index: 1)
            base.bind(enc, index: 2)
        }
        buffer.bind(enc, index: 3)
        var sOff = UInt32(srcRowOffset), dOff = UInt32(dstRowOffset), slotU = UInt32(slot)
        var hiddenU4 = UInt32(hiddenSize / 8)
        var totalSlots = UInt32(targetLayerIds.count)
        var hcU = UInt32(hc)
        var flagsU = UInt32(deferredInject.map { $0.isMHC ? 2 : 1 } ?? 0)
        enc.setBytes(&sOff, length: 4, index: 4)
        enc.setBytes(&dOff, length: 4, index: 5)
        enc.setBytes(&slotU, length: 4, index: 6)
        enc.setBytes(&hiddenU4, length: 4, index: 7)
        enc.setBytes(&totalSlots, length: 4, index: 8)
        enc.setBytes(&hcU, length: 4, index: 9)
        enc.setBytes(&flagsU, length: 4, index: 10)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
}

extension QWDFlashDrafter {
    public var tapCaptureSink: QWTapCaptureSink {
        QWTapCaptureSink(
            targetLayerIds: config.targetLayerIds,
            targetLayerSlotMap: targetLayerSlotMap,
            usesVirtualLayerCapture: usesVirtualLayerCapture,
            hiddenSize: config.hiddenSize,
            maxRows: config.maxCacheSize,
            buffer: targetHidden,
            requiresUseResource: false,
            hcTapReduction: config.hcTapReduction,
            psoCaptureTarget: psoCaptureTarget,
            psoCaptureHC: psoCaptureHC
        )
    }

    public func encodeCaptureTargetHidden(
        _ enc: any MTLComputeCommandEncoder,
        source: QWTensorValue,
        srcRowOffset: Int,
        dstRowOffset: Int,
        rows: Int,
        slot: Int
    ) {
        tapCaptureSink.encodeCaptureTargetHidden(
            enc, source: source, srcRowOffset: srcRowOffset, dstRowOffset: dstRowOffset, rows: rows, slot: slot
        )
    }

    public func encodeCaptureHCTargetHidden(
        _ enc: any MTLComputeCommandEncoder,
        base: QWTensorValue,
        srcRowOffset: Int,
        dstRowOffset: Int,
        rows: Int,
        slot: Int,
        hc: Int,
        deferredInject: (src: QWTensorValue, inj: QWTensorValue, isMHC: Bool)? = nil
    ) {
        tapCaptureSink.encodeCaptureHCTargetHidden(
            enc, base: base, srcRowOffset: srcRowOffset, dstRowOffset: dstRowOffset,
            rows: rows, slot: slot, hc: hc, deferredInject: deferredInject
        )
    }

    public func encodeStagePropBF16(
        _ enc: any MTLComputeCommandEncoder,
        table: QWTensorValue,
        propX: QWTensorValue,
        anchorToken: Int,
        maskToken: Int,
        rows: Int
    ) {
        encodeStagePropBF16(
            enc, tableBuffer: table.region.buffer, byteOffset: table.region.base + table.offset,
            propX: propX, anchorToken: anchorToken, maskToken: maskToken, rows: rows
        )
    }

    public func encodeStagePropBF16(
        _ enc: any MTLComputeCommandEncoder,
        tableBuffer: any MTLBuffer,
        byteOffset: Int,
        propX: QWTensorValue,
        anchorToken: Int,
        maskToken: Int,
        rows: Int
    ) {
        guard rows > 0 else { return }
        let rowStrideBytes = max(2, config.hiddenSize * 2)
        let tableRows = max(1, (tableBuffer.length - byteOffset) / rowStrideBytes)
        let embedVocab = min(config.vocabSize, tableRows)
        let safeAnchor = Self.clampToken(anchorToken, vocab: embedVocab)
        let safeMask = Self.clampToken(maskToken, vocab: embedVocab)
        let unitNormEps: Float = 0.0
        enc.setComputePipelineState(psoStagePropBF16)
        enc.setBuffer(tableBuffer, offset: byteOffset, index: 0)
        propX.bind(enc, index: 1)
        var anchorI = Int32(safeAnchor), maskI = Int32(safeMask)
        var hiddenU = UInt32(config.hiddenSize), vocabU = UInt32(embedVocab)
        var epsF = unitNormEps
        enc.setBytes(&anchorI, length: 4, index: 2)
        enc.setBytes(&maskI, length: 4, index: 3)
        enc.setBytes(&hiddenU, length: 4, index: 4)
        enc.setBytes(&vocabU, length: 4, index: 5)
        enc.setBytes(&epsF, length: 4, index: 6)
        let gridW = unitNormEps > 0.0 ? 1 : ((config.hiddenSize + 255) / 256)
        enc.dispatchThreadgroups(MTLSize(width: gridW, height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public func encodeStageProp(
        _ enc: any MTLComputeCommandEncoder,
        embedTable: QWDeviceEmbedTable,
        propX: QWTensorValue,
        anchorToken: Int,
        maskToken: Int,
        rows: Int
    ) throws {
        guard rows > 0 else { return }
        let embedVocab = min(config.vocabSize, embedTable.vocab)
        let safeAnchor = Self.clampToken(anchorToken, vocab: embedVocab)
        let safeMask = Self.clampToken(maskToken, vocab: embedVocab)
        switch embedTable.storage {
        case .bf16(let table):
            encodeStagePropBF16(enc, table: table, propX: propX,
                                anchorToken: safeAnchor, maskToken: safeMask, rows: rows)
        case .nativeAffine(let blocks, let bits, let group):
            let tokBuf = propTokens.region.buffer
            let tokPtr = tokBuf.contents()
                .advanced(by: propTokens.region.base + propTokens.offset)
                .assumingMemoryBound(to: Int32.self)
            withExtendedLifetime(tokBuf) {
                tokPtr[0] = Int32(safeAnchor)
                for r in 1..<rows { tokPtr[r] = Int32(safeMask) }
            }
            try QWGemmAQ.encodeEmbedAQ(
                enc, hal: hal, blocks: blocks,
                token: propTokens.slice(byteOffset: 0, count: rows),
                out: propX, hidden: config.hiddenSize, hc: 1, bits: bits, group: group, rows: rows
            )
        }
    }

    private struct DFlashTapPackP {
        var srcPlaneStrideU4: UInt32
        var srcRowOffset: UInt32
        var dstRowOffset: UInt32
        var hiddenU4: UInt32
        var totalSlots: UInt32
        var useRowMap: UInt32
        var rowMap: (
            UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
            UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
        )
    }

    public func encodePackBF16Taps(
        _ enc: any MTLComputeCommandEncoder,
        source: any MTLBuffer,
        srcOffset: Int = 0,
        srcPlaneStrideElems: Int,
        srcRowOffset: Int = 0,
        dstRowOffset: Int = 0,
        rows: Int,
        rowMap: [Int]? = nil
    ) {
        invalidatePreprojectedContext()
        let totalSlots = config.targetLayerIds.count
        guard rows > 0, totalSlots > 0 else { return }
        if let rowMap {
            precondition(rows <= 16, "encodePackBF16Taps rowMap supports at most 16 rows, got \(rows)")
            precondition(rowMap.count == rows, "encodePackBF16Taps rowMap count \(rowMap.count) != rows \(rows)")
        }
        let useMap = (rowMap != nil)
        func rm(_ idx: Int) -> UInt32 {
            guard useMap, let rowMap, idx < rowMap.count else { return 0 }
            return UInt32(rowMap[idx])
        }
        var p = DFlashTapPackP(
            srcPlaneStrideU4: UInt32(srcPlaneStrideElems / 8),
            srcRowOffset: UInt32(srcRowOffset),
            dstRowOffset: UInt32(dstRowOffset),
            hiddenU4: UInt32(config.hiddenSize / 8),
            totalSlots: UInt32(totalSlots),
            useRowMap: useMap ? 1 : 0,
            rowMap: (rm(0), rm(1), rm(2), rm(3), rm(4), rm(5), rm(6), rm(7),
                     rm(8), rm(9), rm(10), rm(11), rm(12), rm(13), rm(14), rm(15))
        )
        enc.setComputePipelineState(psoPackBF16Taps)
        enc.setBuffer(source, offset: srcOffset, index: 0)
        targetHidden.bind(enc, index: 1)
        enc.setBytes(&p, length: MemoryLayout<DFlashTapPackP>.stride, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: totalSlots, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }
}
