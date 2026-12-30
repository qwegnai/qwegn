// QWDFlashDrafter+Context.swift — Drafter context KV projection, zero-barrier head overlap,
// optional drafter-embedded draft_lm_head loader, and draft-vocab resolution.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWLoad
import QWQuant

extension QWDFlashDrafter {
    struct PreprojectedContextState: Sendable, Equatable {
        let generation: UInt64
        let startPosition: Int
        let projectedRows: Int
        var armed: Bool
    }

    private static let envDSpineSerial: Bool =
        ProcessInfo.processInfo.environment["QW_DSPINE_SERIAL"] == "1"
    private static let envDFlashPreprojEnabled: Bool =
        ProcessInfo.processInfo.environment["QW_DFLASH_PREPROJ"] != "0"

    public var usesConcurrentProposeEncoder: Bool {
        guard mlaState == nil, w4a8Scratch == nil else { return false }
        if config.isDSpine, Self.envDSpineSerial {
            return false
        }
        return true
    }

    /// Draft vocab rows honoring `QWG_DRAFT_VOCAB` override, `config.draftVocabSize`, `ownDraftHeadRows`, or `defaultCap`.
    public func effectiveDraftVocab(fullVocab: Int, defaultCap: Int? = nil) -> Int? {
        if let raw = ProcessInfo.processInfo.environment["QWG_DRAFT_VOCAB"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           let value = Int(raw) {
            return (value > 0 && value < fullVocab) ? value : nil
        }
        let packCap = config.draftVocabSize ?? (ownDraftHeadRows > 0 ? ownDraftHeadRows : nil)
        if let cap = packCap ?? defaultCap, cap > 0, cap < fullVocab {
            return cap
        }
        return nil
    }

    static func loadOptionalDraftHead(
        pack: QWQuant.Pack?,
        io: PlaneIO?,
        wSub: QWSubAllocator,
        hal: QWHal,
        hiddenSize: Int
    ) throws -> QWWeightView? {
        guard let pack, let io else { return nil }
        let name: String
        if pack.tensors["draft_lm_head.weight"] != nil {
            name = "draft_lm_head.weight"
        } else if pack.tensors["lm_head.weight"] != nil {
            name = "lm_head.weight"
        } else {
            return nil
        }
        let span = try QWCheckpointTensorLoader.span(pack, name)
        guard span.rows > 0, span.cols == hiddenSize else {
            throw QWDFlashError.weightMissing(
                name, "draft_lm_head shape [\(span.rows), \(span.cols)] incompatible with hidden \(hiddenSize)"
            )
        }
        return try loadQuantWeight(pack: pack, io: io, wSub: wSub, hal: hal, name: name, n: span.rows, k: hiddenSize)
    }

    public func invalidatePreprojectedContext() {
        preprojLock.withLock {
            preprojectedContext = nil
        }
    }

    @discardableResult
    public func markContextPreprojected(startPosition: Int, projectedRows: Int) -> UInt64 {
        preprojLock.withLock {
            nextPreprojGeneration &+= 1
            if nextPreprojGeneration == 0 { nextPreprojGeneration = 1 }
            let gen = nextPreprojGeneration
            preprojectedContext = PreprojectedContextState(
                generation: gen,
                startPosition: startPosition,
                projectedRows: projectedRows,
                armed: false
            )
            return gen
        }
    }

    public func armPreprojectedContext(generation: UInt64) {
        guard generation != 0 else {
            invalidatePreprojectedContext()
            return
        }
        preprojLock.withLock {
            guard var cur = preprojectedContext, cur.generation == generation else {
                preprojectedContext = nil
                return
            }
            cur.armed = true
            preprojectedContext = cur
        }
    }

    func consumePreprojectedContext(startPosition: Int, totalCount: Int) -> Int? {
        preprojLock.withLock {
            let saved = preprojectedContext
            preprojectedContext = nil
            guard let pre = saved,
                  pre.armed,
                  pre.startPosition == startPosition,
                  totalCount > 0,
                  totalCount <= config.maxCacheSize,
                  totalCount <= pre.projectedRows else {
                return nil
            }
            return pre.projectedRows
        }
    }

    public func canPreprojectContext(rows: Int, finalSlotTapped: Bool) -> Bool {
        guard Self.envDFlashPreprojEnabled,
              mlaState == nil,
              !finalSlotTapped,
              rows > 0,
              rows <= config.maxCacheSize,
              config.numLayers >= 1 else {
            return false
        }
        let layerElems = rows * 2 * config.numKeyValueHeads * config.headDim
        return kvCtx.shape.elementCount >= config.numLayers * layerElems
    }

    /// Stage 1 of overlapped context pre-projection (`targetHidden -> hCtx`), no trailing barrier.
    public func encodeContextProjectionFC(_ enc: any MTLComputeCommandEncoder, rows: Int) throws {
        guard rows > 0, rows <= config.maxCacheSize, mlaState == nil else { return }
        try encodeLinearMatmul(enc, weight: fc, input: targetHidden, output: hCtx, rows: rows)
    }

    /// Stage 2 of overlapped context pre-projection (`hCtx -> normed hCtx`), no trailing barrier.
    public func encodeContextProjectionNorm(_ enc: any MTLComputeCommandEncoder, rows: Int) {
        guard rows > 0, rows <= config.maxCacheSize, mlaState == nil else { return }
        encodeRMSNorm(enc, x: hCtx, gamma: hiddenNorm, y: hCtx, yRot: hCtx, rows: rows, mode: 1)
    }

    /// Stage 3 of overlapped context pre-projection (`hCtx -> kvCtx` across all drafter layers), no trailing barrier.
    public func encodeContextProjectionKV(_ enc: any MTLComputeCommandEncoder, rows: Int) throws {
        guard rows > 0, rows <= config.maxCacheSize, mlaState == nil else { return }
        let layerElems = rows * 2 * config.numKeyValueHeads * config.headDim
        guard kvCtx.shape.elementCount >= config.numLayers * layerElems else { return }
        var canReuseQuantA8 = false
        for l in 0..<config.numLayers {
            let dst = kvCtx.slice(byteOffset: l * layerElems * 2, count: layerElems, dtype: .f16)
            let isW4A8Layer: Bool
            if case .quant(let w) = layers[l].kvProj, w.isInt8NAX || w.isSWAR,
               w.k <= (w4a8Scratch?.maxK ?? 0), rows <= (w4a8Scratch?.maxRows ?? 0) {
                isW4A8Layer = true
            } else {
                isW4A8Layer = false
            }
            let skipQuant = canReuseQuantA8 && isW4A8Layer
            try encodeLinearMatmul(enc, weight: layers[l].kvProj, input: hCtx, output: dst,
                                   rows: rows, skipQuantA8: skipQuant)
            canReuseQuantA8 = isW4A8Layer
        }
    }

    /// Commits `rows` (`1 <= rows <= projectedRows`) from pre-projected `kvCtx` into `slot`'s rotating KV cache.
    public func encodeContextKVCommit(
        _ enc: any MTLComputeCommandEncoder,
        slot: QWDFlashSessionSlot,
        startPosition: Int,
        rows: Int,
        projectedRows: Int
    ) {
        guard rows > 0, projectedRows >= rows, mlaState == nil else { return }
        let projectedLayerElems = projectedRows * 2 * config.numKeyValueHeads * config.headDim
        let commitLayerElems = rows * 2 * config.numKeyValueHeads * config.headDim
        var cOff = UInt32(startPosition), eps = config.rmsNormEps
        var maxCacheU = UInt32(config.maxCacheSize), kvHeadsU = UInt32(config.numKeyValueHeads)
        let ropeGrid = MTLSize(width: rows, height: config.numKeyValueHeads, depth: 1)
        let ropeTptg = MTLSize(width: 32, height: 1, depth: 1)
        enc.setComputePipelineState(psoRopeKVCtx)
        for l in 0..<config.numLayers {
            let kvSlice = kvCtx.slice(byteOffset: l * projectedLayerElems * 2, count: commitLayerElems, dtype: .f16)
            kvSlice.bind(enc, index: 0)
            layers[l].kNorm.bind(enc, index: 1)
            invFreq.bind(enc, index: 2)
            slot.kLayers[l].bind(enc, index: 3)
            slot.vLayers[l].bind(enc, index: 4)
            enc.setBytes(&cOff, length: 4, index: 5)
            enc.setBytes(&eps, length: 4, index: 6)
            enc.setBytes(&maxCacheU, length: 4, index: 7)
            enc.setBytes(&kvHeadsU, length: 4, index: 8)
            enc.dispatchThreadgroups(ropeGrid, threadsPerThreadgroup: ropeTptg)
        }
        if enc.dispatchType == .concurrent {
            enc.memoryBarrier(scope: .buffers)
        }
    }

    public func encodeContextUpdate(
        _ cb: any MTLCommandBuffer,
        slot: QWDFlashSessionSlot,
        startPosition: Int,
        totalCount: Int,
        srcRowOffset: Int = 0
    ) throws {
        let captureRows = min(totalCount, config.maxCacheSize)
        guard captureRows > 0 else { return }
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw QWDFlashError.state("QWDFlashDrafter: failed to create context encoder")
        }
        defer { enc.endEncoding() }
        try encodeContextUpdate(
            enc, slot: slot, startPosition: startPosition,
            totalCount: totalCount, srcRowOffset: srcRowOffset
        )
    }

    public func encodeContextUpdate(
        _ enc: any MTLComputeCommandEncoder,
        slot: QWDFlashSessionSlot,
        startPosition: Int,
        totalCount: Int,
        srcRowOffset: Int = 0
    ) throws {
        if let mla = mlaState {
            guard srcRowOffset == 0 else {
                throw QWDFlashError.state("MLA DFlash context update does not support non-zero srcRowOffset=\(srcRowOffset)")
            }
            invalidatePreprojectedContext()
            try encodeMLAContextUpdate(enc, slot: slot, startPosition: startPosition, totalCount: totalCount, mla: mla)
            return
        }
        if srcRowOffset == 0,
           let projectedRows = consumePreprojectedContext(startPosition: startPosition, totalCount: totalCount) {
            encodeContextKVCommit(
                enc, slot: slot, startPosition: startPosition, rows: totalCount, projectedRows: projectedRows
            )
            return
        }
        let captureRows = min(totalCount, config.maxCacheSize)
        guard captureRows > 0 else { return }
        let needsBarriers = enc.dispatchType == .concurrent
        @inline(__always) func bar() { if needsBarriers { enc.memoryBarrier(scope: .buffers) } }
        let posOffset = startPosition + (totalCount - captureRows)
        let rowDrop = srcRowOffset + (totalCount - captureRows)
        let rowStrideBytes = config.targetLayerIds.count * config.hiddenSize * 2
        let fcInput: QWTensorValue
        if rowDrop > 0 {
            guard targetHidden.bytes >= (rowDrop + captureRows) * rowStrideBytes else {
                throw QWDFlashError.state(
                    "QWDFlashDrafter: targetHidden too small for srcRowOffset=\(srcRowOffset) captureRows=\(captureRows)"
                )
            }
            fcInput = targetHidden.slice(
                byteOffset: rowDrop * rowStrideBytes,
                count: captureRows * config.targetLayerIds.count * config.hiddenSize,
                dtype: .f16
            )
        } else {
            fcInput = targetHidden
        }

        try encodeLinearMatmul(enc, weight: fc, input: fcInput, output: hCtx, rows: captureRows)
        bar()
        encodeRMSNorm(enc, x: hCtx, gamma: hiddenNorm, y: hCtx, yRot: hCtx, rows: captureRows, mode: 1)
        bar()

        let layerElems = captureRows * 2 * config.numKeyValueHeads * config.headDim
        if config.numLayers > 1 && kvCtx.shape.elementCount >= config.numLayers * layerElems {
            for l in 0..<config.numLayers {
                let dst = kvCtx.slice(byteOffset: l * layerElems * 2, count: layerElems, dtype: .f16)
                try encodeLinearMatmul(enc, weight: layers[l].kvProj, input: hCtx, output: dst, rows: captureRows)
            }
            bar()
            encodeContextKVCommit(
                enc, slot: slot, startPosition: posOffset, rows: captureRows, projectedRows: captureRows
            )
        } else {
            var cOff = UInt32(posOffset), eps = config.rmsNormEps
            var maxCacheU = UInt32(config.maxCacheSize), kvHeadsU = UInt32(config.numKeyValueHeads)
            let ropeGrid = MTLSize(width: captureRows, height: config.numKeyValueHeads, depth: 1)
            let ropeTptg = MTLSize(width: 32, height: 1, depth: 1)
            for l in 0..<config.numLayers {
                try encodeLinearMatmul(enc, weight: layers[l].kvProj, input: hCtx, output: kvCtx, rows: captureRows)
                bar()
                enc.setComputePipelineState(psoRopeKVCtx)
                kvCtx.bind(enc, index: 0)
                layers[l].kNorm.bind(enc, index: 1)
                invFreq.bind(enc, index: 2)
                slot.kLayers[l].bind(enc, index: 3)
                slot.vLayers[l].bind(enc, index: 4)
                enc.setBytes(&cOff, length: 4, index: 5)
                enc.setBytes(&eps, length: 4, index: 6)
                enc.setBytes(&maxCacheU, length: 4, index: 7)
                enc.setBytes(&kvHeadsU, length: 4, index: 8)
                enc.dispatchThreadgroups(ropeGrid, threadsPerThreadgroup: ropeTptg)
                bar()
            }
        }
    }
}
