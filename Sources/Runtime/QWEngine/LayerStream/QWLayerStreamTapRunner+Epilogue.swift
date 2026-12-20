// QWLayerStreamTapRunner+Epilogue.swift — GPU F32/F16->BF16 tap encoders,
// transient Prelude embedding fill, and post-layer Epilogue norm + LM head + GPU TopK-LSE.
import Darwin
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWLoad
import QWNorm
import QWQuant

enum QWLayerStreamTapMetal {
    struct QWHFF32TapParams {
        var rows: UInt32
        var hidden: UInt32
        var streams: UInt32
        var meanStreams: UInt32
        var dstRowStride: UInt32
        var dstColOffset: UInt32
        var srcRowOffset: UInt32
        var dstRowOffset: UInt32
    }

    static func encodeF32ToBF16Tap(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        src: any MTLBuffer,
        srcByteOffset: Int,
        dst: any MTLBuffer,
        dstByteOffset: Int,
        errFlag: any MTLBuffer,
        errFlagOffset: Int = 0,
        rows: Int,
        hidden: Int,
        streams: Int,
        meanStreams: Bool,
        dstRowStride: Int,
        dstColOffset: Int = 0,
        srcRowOffset: Int = 0,
        dstRowOffset: Int = 0
    ) throws {
        guard rows > 0 else { return }
        let pso = try hal.pipeline("qwg_hf_f32_to_bf16_tap")
        var p = QWHFF32TapParams(
            rows: UInt32(rows),
            hidden: UInt32(hidden),
            streams: UInt32(max(1, streams)),
            meanStreams: meanStreams ? 1 : 0,
            dstRowStride: UInt32(dstRowStride),
            dstColOffset: UInt32(dstColOffset),
            srcRowOffset: UInt32(srcRowOffset),
            dstRowOffset: UInt32(dstRowOffset)
        )
        let outCols = meanStreams ? hidden : (max(1, streams) * hidden)
        let gx = (outCols + 3) / 4
        enc.setComputePipelineState(pso)
        enc.setBuffer(src, offset: srcByteOffset, index: 0)
        enc.setBuffer(dst, offset: dstByteOffset, index: 1)
        enc.setBuffer(errFlag, offset: errFlagOffset, index: 2)
        enc.setBytes(&p, length: MemoryLayout<QWHFF32TapParams>.stride, index: 3)
        enc.dispatchThreads(
            MTLSize(width: gx, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, gx), height: 1, depth: 1))
    }

    static func encodeF16ToBF16Cast(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        src: any MTLBuffer,
        srcByteOffset: Int,
        dst: any MTLBuffer,
        dstByteOffset: Int,
        errFlag: any MTLBuffer,
        errFlagOffset: Int = 0,
        count: Int
    ) throws {
        guard count > 0 else { return }
        let pso = try hal.pipeline("qwg_hf_cast_f16_to_bf16")
        var cnt = UInt32(count)
        let gx = (count + 3) / 4
        enc.setComputePipelineState(pso)
        enc.setBuffer(src, offset: srcByteOffset, index: 0)
        enc.setBuffer(dst, offset: dstByteOffset, index: 1)
        enc.setBuffer(errFlag, offset: errFlagOffset, index: 2)
        enc.setBytes(&cnt, length: 4, index: 3)
        enc.dispatchThreads(
            MTLSize(width: gx, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, gx), height: 1, depth: 1))
    }

    static func readErrFlag(_ buf: any MTLBuffer, offset: Int = 0) -> UInt32 {
        let ptr = buf.contents().advanced(by: offset).assumingMemoryBound(to: UInt32.self)
        return withExtendedLifetime(buf) { ptr[0] }
    }

    static func zeroErrFlag(_ buf: any MTLBuffer, offset: Int = 0) {
        let ptr = buf.contents().advanced(by: offset).assumingMemoryBound(to: UInt32.self)
        withExtendedLifetime(buf) { ptr[0] = 0 }
    }

    static func verifyBF16Finite(_ ptr: UnsafePointer<UInt16>, count: Int) -> Int? {
        for i in 0..<count where (ptr[i] & 0x7F80) == 0x7F80 { return i }
        return nil
    }
}

// MARK: - Prelude & Epilogue Execution

extension QWLayerStreamTapRunner {
    static func runPrelude(
        hal: QWHal,
        geometry: QWModelGeometry,
        source: any QWStreamingCheckpointSource,
        activeInputIds: [Int32],
        pingPong: QWActivationPingPongStore,
        ink2Host: QWInkling2StreamingHost?
    ) throws -> Int {
        let totalTokens = activeInputIds.count
        let h = geometry.hidden
        let v = geometry.vocab
        let mdl = QWStreamMaterializer.modelPrefix(source: source)
        let embName = QWStreamMaterializer.firstExisting(source, [
            "\(mdl)embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight"
        ]) ?? "\(mdl)embed_tokens.weight"
        let embBytes = v * h * 2 + (ink2Host != nil ? h * 2 : 0) + (4 << 20)
        var preludeArena: QWSubArena? = try QWStreamArenaFactory.makeSubArena(
            device: hal.device, bytes: embBytes, label: "layerstream.prelude")
        defer { QWStreamArenaFactory.releaseSubArena(&preludeArena) }
        guard let pArena = preludeArena else { return 0 }

        let embTV = try source.loadTensor(names: [embName], dtype: .bf16, transform: .none, into: pArena, hal: hal)
        let chunkCap = min(totalTokens, ink2Host?.session.maxChunk ?? 4096)
        let stageBytes = max(4096, chunkCap * pingPong.layout.rowBytes)
        guard let stageBuf = hal.device.makeBuffer(length: stageBytes, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "prelude.stage", asked: stageBytes, free: 0)
        }

        if let ink = ink2Host {
            let normTV = try source.loadTensor(names: ["\(mdl)embed_norm.weight"], dtype: .bf16, transform: .none, into: pArena, hal: hal)
            let embSlice = QWStreamMaterializer.sliceFrom(embTV)
            let normSlice = QWStreamMaterializer.sliceFrom(normTV)
            var tok0 = 0
            while tok0 < totalTokens {
                let n = min(chunkCap, totalTokens - tok0)
                let idDst = ink.session.tokIdsBuf.contents().assumingMemoryBound(to: Int32.self)
                withExtendedLifetime(ink.session.tokIdsBuf) {
                    activeInputIds.withUnsafeBufferPointer { src in
                        idDst.update(from: src.baseAddress!.advanced(by: tok0), count: n)
                    }
                }
                guard let cb = hal.makeCommandBuffer(retained: false),
                      let enc = cb.makeComputeCommandEncoder() else {
                    throw QWEngineDriverError.state("failed to create Inkling-2 prelude encoder")
                }
                hal.touchKeepAlive(enc)
                ink.forward.encodeEmbedChunk(
                    enc, t: n, tokIdsBuf: ink.session.tokIdsBuf,
                    outBuf: stageBuf, embedTokens: embSlice, embedNorm: normSlice)
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                if cb.error != nil || cb.status == .error {
                    throw hal.annotatedCommandBufferError(cb, context: "Inkling-2 prelude failed")
                }
                try pingPong.copyToWriteStream(tokenStart: tok0, tokenCount: n, from: stageBuf)
                tok0 += n
            }
        } else {
            let embPtr = embTV.region.pointer.advanced(by: embTV.offset).assumingMemoryBound(to: UInt16.self)
            let isHyper = (geometry.descriptor.hcCount ?? 1) > 1 && geometry.mhcConfig == nil
            let hc = isHyper ? (geometry.descriptor.hcCount ?? 1) : 1
            let rowWidth = pingPong.layout.residualWidth
            let isF32 = pingPong.layout.elemDtype == .f32
            var tok0 = 0
            while tok0 < totalTokens {
                let n = min(chunkCap, totalTokens - tok0)
                let rawDst = stageBuf.contents()
                withExtendedLifetime((embTV.region.buffer, stageBuf)) {
                    if isF32 {
                        let dstF32 = rawDst.assumingMemoryBound(to: Float.self)
                        if rowWidth > h && !isHyper {
                            memset(rawDst, 0, n * rowWidth * 4)
                        }
                        for i in 0..<n {
                            let tok = Int(activeInputIds[tok0 + i])
                            let srcRow = embPtr.advanced(by: tok * h)
                            let dstRow = dstF32.advanced(by: i * rowWidth)
                            for c in 0..<hc {
                                let outC = dstRow.advanced(by: c * h)
                                for j in 0..<h { outC[j] = Float(bitPattern: UInt32(srcRow[j]) << 16) }
                            }
                        }
                    } else {
                        let dstF16 = rawDst.assumingMemoryBound(to: UInt16.self)
                        for i in 0..<n {
                            let tok = Int(activeInputIds[tok0 + i])
                            let srcRow = embPtr.advanced(by: tok * h)
                            QWQuant.bf16ToF16Array(src: srcRow, dst: dstF16.advanced(by: i * h), count: h)
                        }
                    }
                }
                try pingPong.copyToWriteStream(tokenStart: tok0, tokenCount: n, from: stageBuf)
                tok0 += n
            }
        }
        try pingPong.flipAfterLayer()
        return pArena.region.length + stageBuf.length
    }

    // MARK: - Epilogue

    struct EpilogueInputs {
        let hal: QWHal
        let geometry: QWModelGeometry
        let source: any QWStreamingCheckpointSource
        let pingPong: QWActivationPingPongStore
        let totalTokens: Int
        let topK: Int
        let finalTapSlot: Int?
        let supervisedFlatPositions: [Int]?
        let ink2FinalBlocksSlots: [Int]
        let callbacks: QWLayerStreamTapCallbacks
    }

    static func runEpilogue(_ input: EpilogueInputs) throws -> (emitted: Int, extraWiredBytes: Int) {
        guard input.finalTapSlot != nil || input.topK > 0 else { return (0, 0) }
        let hal = input.hal, geo = input.geometry, src = input.source
        let d = geo.descriptor
        let h = geo.hidden
        let vHead = d.inkling2Config?.unpaddedVocabSize ?? geo.vocab
        let softcap = geo.finalLogitSoftcapping ?? 0.0
        let mdl = QWStreamMaterializer.modelPrefix(source: src)
        let isInk2 = d.inkling2Config != nil
        let isHyper = (d.hcCount ?? 1) > 1 && geo.mhcConfig == nil

        let headName = QWStreamMaterializer.firstExisting(src, [
            "lm_head.weight", "\(mdl)lm_head.weight", "language_model.lm_head.weight",
            "\(mdl)embed_tokens.weight", "model.embed_tokens.weight"
        ]) ?? "lm_head.weight"
        let storedHeadRows = (input.topK > 0) ? (src.tensorShape(headName)?.first ?? max(vHead, geo.vocab)) : vHead
        if input.topK > 0, storedHeadRows < vHead {
            throw QWStreamingSourceError.invalidShape(
                name: headName, expected: "[>=\(vHead), \(h)]", actual: "[\(storedHeadRows), \(h)]")
        }

        let headSlabBytes = input.topK > 0 ? max(vHead, storedHeadRows) * h * 2 : 0
        let epiBytes = max(src.epilogueSlabBytes + (16 << 20), headSlabBytes + (32 << 20))
        var epiArena: QWSubArena? = try QWStreamArenaFactory.makeSubArena(
            device: hal.device, bytes: epiBytes, label: "layerstream.epilogue")
        defer { QWStreamArenaFactory.releaseSubArena(&epiArena) }
        guard let arena = epiArena else { return (0, 0) }

        let headBatch = 64
        let lmHeadView: QWWeightView?
        if input.topK > 0 {
            let rawHead = try src.loadLinearView(
                names: [headName], n: storedHeadRows, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
            if storedHeadRows > vHead {
                guard let trimmed = QWWeightView(
                    blocks: rawHead.blocks, n: vHead, k: h, containerKind: rawHead.containerKind
                ) else {
                    throw QWStreamingSourceError.invalidLayout(
                        name: headName, reason: "failed to slice padded lm_head \(storedHeadRows) -> \(vHead)")
                }
                lmHeadView = trimmed
            } else {
                lmHeadView = rawHead
            }
        } else {
            lmHeadView = nil
        }
        let multiMax = try QWStreamMaterializer.loadMultiMax(source: src, geometry: geo, arena: arena, hal: hal)
        let mhcExit = try QWStreamMaterializer.loadMHCExitHead(source: src, geometry: geo, arena: arena, hal: hal)

        let normShift = QWStreamMaterializer.normShift(geometry: geo)
        let finalGated: QWGatedNormWeights? = try geo.gatedNormConfig.map { cfg in
            try QWStreamMaterializer.loadGatedNorm(
                source: src, prefix: "\(mdl)norm.", dim: h, config: cfg, geometry: geo, arena: arena, hal: hal)
        }
        let finalNormTV: QWTensorValue?
        if isInk2 {
            finalNormTV = try src.loadTensor(names: ["\(mdl)norm.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal)
        } else if isHyper {
            finalNormTV = nil
        } else if let fg = finalGated {
            finalNormTV = fg.weight
        } else {
            let nName = QWStreamMaterializer.firstExisting(src, ["\(mdl)norm.weight", "model.norm.weight"]) ?? "\(mdl)norm.weight"
            finalNormTV = try src.loadTensor(names: [nName], dtype: .f16, transform: normShift, into: arena, hal: hal)
        }
        let ink2FinalQ: Ink2Slice? = isInk2
            ? QWStreamMaterializer.sliceFrom(try src.loadTensor(names: ["\(mdl)final_input.query"], dtype: .f32, transform: .none, into: arena, hal: hal))
            : nil

        var hyperHeadArena: QWArena?
        let hyperHead: FNGPUHead?
        if isHyper, let hc = d.hcCount, let lowrank = d.hcLowrank {
            let mixPfx = "\(mdl)hyper_connection_mixer."
            let mDown = try src.loadLinearView(names: ["\(mixPfx)input_mix_weight_down.weight"], n: lowrank, k: hc * h, dtype: .bf16, transform: .none, into: arena, hal: hal)
            let mUp = try src.loadLinearView(names: ["\(mixPfx)input_mix_weight_up.weight"], n: hc * h, k: lowrank, dtype: .bf16, transform: .none, into: arena, hal: hal)
            let mNorm = try src.loadTensor(names: ["\(mixPfx)hc_norm.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
            let actNeed = qwAlignUp(headBatch * (hc * h * 4 + lowrank * 4 + h * 8 + vHead * 4) + (32 << 20), 4096)
            let hArena = try QWArena(hal: hal, weights: 1 << 20, activations: actNeed, kv: 1 << 20, gdnStates: 1 << 20)
            hyperHeadArena = hArena
            let stubHead = lmHeadView ?? mDown
            hyperHead = try FNGPUHead(
                arena: hArena, hal: hal, head: stubHead, mixerDown: mDown, mixerUp: mUp,
                normWeight: mNorm, eps: d.rmsEps, hidden: h, hc: hc, lowrank: lowrank, maxRows: headBatch)
        } else {
            hyperHead = nil
        }
        let extraWired = arena.region.length + (hyperHeadArena?.committedBytes ?? 0)
        let emitted = try streamEpilogueBatches(
            input: input, headBatch: headBatch, vHead: vHead, softcap: softcap,
            lmHeadView: lmHeadView, multiMax: multiMax, mhcExit: mhcExit,
            finalGated: finalGated, finalNormTV: finalNormTV,
            ink2FinalQ: ink2FinalQ, hyperHead: hyperHead)
        return (emitted, extraWired)
    }

    private static func streamEpilogueBatches(
        input: EpilogueInputs,
        headBatch: Int,
        vHead: Int,
        softcap: Float,
        lmHeadView: QWWeightView?,
        multiMax: QWTensorValue?,
        mhcExit: QWEngineDriver.MHCExitHeadWeights?,
        finalGated: QWGatedNormWeights?,
        finalNormTV: QWTensorValue?,
        ink2FinalQ: Ink2Slice?,
        hyperHead: FNGPUHead?
    ) throws -> Int {
        let hal = input.hal, geo = input.geometry, d = geo.descriptor
        let h = geo.hidden, pp = input.pingPong
        let isInk2 = d.inkling2Config != nil
        let resRowBytes = pp.layout.rowBytes
        let topK = input.topK
        let useGPUTopK = topK > 0 && topK <= QWHead.maxGPUTopK

        let workBytes = qwAlignUp(
            headBatch * max(resRowBytes, h * 4) * 4
            + (isInk2 ? 8 * headBatch * h * 2 + headBatch * h * 4 : 0)
            + (topK > 0 ? headBatch * vHead * 4 + headBatch * topK * 8 : 0)
            + (16 << 20), 4096)
        let workArena = try QWStreamArenaFactory.makeSubArena(device: hal.device, bytes: workBytes, label: "epi.work", untracked: false)
        let rawInTV = try workArena.allocate(QWTensorShape([headBatch * pp.layout.residualWidth], pp.layout.elemDtype))
        let normF16TV = try workArena.allocate(QWTensorShape([headBatch * h], .f16))
        let normBF16TV = try workArena.allocate(QWTensorShape([headBatch * h], .bf16))
        let tapOutTV = try workArena.allocate(QWTensorShape([headBatch * h], .bf16))
        let errTV = try workArena.allocate(QWTensorShape([4], .i32))
        let headInDtype: QWDType = isInk2
            ? ((lmHeadView?.containerKind == .bf16 || lmHeadView == nil) ? .bf16 : .f16)
            : (hyperHead != nil ? .f32 : .f16)
        let supNormTV = try workArena.allocate(QWTensorShape([headBatch * h], headInDtype))

        let ink2RingTV: QWTensorValue? = isInk2 ? try workArena.allocate(QWTensorShape([8 * headBatch * h], .bf16)) : nil
        let ink2AROutTV: QWTensorValue? = isInk2 ? try workArena.allocate(QWTensorShape([headBatch * h], .f32)) : nil
        let logitsTV: QWTensorValue? = topK > 0 ? try workArena.allocate(QWTensorShape([headBatch * vHead], .f32)) : nil
        let outIdxTV: QWTensorValue? = topK > 0 ? try workArena.allocate(QWTensorShape([headBatch * topK], .i32)) : nil
        let outLpTV: QWTensorValue? = topK > 0 ? try workArena.allocate(QWTensorShape([headBatch * topK], .f16)) : nil
        let topKScratch: (any MTLBuffer)? = useGPUTopK
            ? hal.device.makeBuffer(length: try QWHead.topKLSEScratchLayout(rows: headBatch, vocab: vHead, topK: topK).totalBytes,
                                    options: .storageModeShared) : nil
        let sampler = QWSampler(config: .greedy)

        // When final tap is NOT requested and supervisedFlatPositions is supplied, stream ONLY supervised tokens!
        let onlySupervised = (input.finalTapSlot == nil) && (input.supervisedFlatPositions != nil)
        let iterCount = onlySupervised ? input.supervisedFlatPositions!.count : input.totalTokens
        var supCursor = 0
        var topKEmitted = 0
        var idx0 = 0

        while idx0 < iterCount {
            let m = min(headBatch, iterCount - idx0)
            if onlySupervised {
                let positions = input.supervisedFlatPositions!
                for r in 0..<m {
                    try pp.copyFromReadStream(
                        tokenStart: positions[idx0 + r], tokenCount: 1,
                        into: rawInTV.region.buffer, dstOffset: rawInTV.region.base + rawInTV.offset + r * resRowBytes)
                }
                if isInk2, let ringTV = ink2RingTV {
                    for s in input.ink2FinalBlocksSlots {
                        for r in 0..<m {
                            try pp.readInk2Plane(
                                .blocksRing(s), tokenStart: positions[idx0 + r], tokenCount: 1,
                                into: ringTV.region.buffer,
                                dstOffset: ringTV.region.base + ringTV.offset + (s * m + r) * h * 2)
                        }
                    }
                }
            } else {
                try pp.copyFromReadStream(
                    tokenStart: idx0, tokenCount: m,
                    into: rawInTV.region.buffer, dstOffset: rawInTV.region.base + rawInTV.offset)
                if isInk2, let ringTV = ink2RingTV {
                    for s in input.ink2FinalBlocksSlots {
                        try pp.readInk2Plane(
                            .blocksRing(s), tokenStart: idx0, tokenCount: m,
                            into: ringTV.region.buffer,
                            dstOffset: ringTV.region.base + ringTV.offset + s * m * h * 2)
                    }
                }
            }

            QWLayerStreamTapMetal.zeroErrFlag(errTV.region.buffer, offset: errTV.region.base + errTV.offset)
            guard let cb = hal.makeCommandBuffer(retained: false),
                  let enc = cb.makeComputeCommandEncoder() else {
                throw QWEngineDriverError.state("failed to create epilogue command encoder")
            }
            hal.touchKeepAlive(enc)

            let (normedTapInput, normedHeadInput) = try encodeEpilogueNorm(
                enc, hal: hal, geometry: geo, source: input.source,
                rawIn: rawInTV, m: m, normF16: normF16TV, normBF16: normBF16TV,
                mhcExit: mhcExit, finalGated: finalGated, finalNormTV: finalNormTV,
                ink2FinalQ: ink2FinalQ, ink2BlocksSlots: input.ink2FinalBlocksSlots,
                ink2Ring: ink2RingTV, ink2AROut: ink2AROutTV, hyperHead: hyperHead,
                headIsBF16: lmHeadView?.containerKind == .bf16,
                headIsRotated: lmHeadView?.isRotated ?? input.source.weightBasis.rotatesActivations)

            if input.finalTapSlot != nil {
                enc.memoryBarrier(scope: .buffers)
                try encodeEpilogueTapCapture(
                    enc, hal: hal, normed: normedTapInput, dstTap: tapOutTV, errTV: errTV, rows: m, hidden: h)
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if cb.error != nil || cb.status == .error {
                throw hal.annotatedCommandBufferError(cb, context: "layerstream epilogue norm failed")
            }

            if let finalSlot = input.finalTapSlot {
                if QWLayerStreamTapMetal.readErrFlag(errTV.region.buffer, offset: errTV.region.base + errTV.offset) != 0 {
                    throw QWTapExportError.nonFiniteTap(rowIndex: 0, tokenOffset: idx0, elementIndex: 0)
                }
                let tPtr = tapOutTV.region.pointer.advanced(by: tapOutTV.offset).assumingMemoryBound(to: UInt16.self)
                try withExtendedLifetime(tapOutTV.region.buffer) {
                    if isInk2, let bad = QWLayerStreamTapMetal.verifyBF16Finite(tPtr, count: m * h) {
                        throw QWTapExportError.nonFiniteTap(rowIndex: 0, tokenOffset: idx0 + bad / h, elementIndex: bad % h)
                    }
                    try input.callbacks.onTargetTapSlice?(finalSlot, idx0, m, UnsafeBufferPointer(start: tPtr, count: m * h))
                }
            }

            if topK > 0, let headView = lmHeadView, let logits = logitsTV, let outIdx = outIdxTV, let outLp = outLpTV {
                let headInput: QWTensorValue
                let headRows: Int
                if onlySupervised || input.supervisedFlatPositions == nil {
                    headInput = normedHeadInput
                    headRows = m
                } else {
                    let supPos = input.supervisedFlatPositions!
                    var picked = 0
                    let elemB = normedHeadInput.shape.dtype == .f32 ? 4 : 2
                    let srcBase = normedHeadInput.region.pointer.advanced(by: normedHeadInput.offset)
                    let dstBase = supNormTV.region.pointer.advanced(by: supNormTV.offset)
                    withExtendedLifetime((normedHeadInput.region.buffer, supNormTV.region.buffer)) {
                        while supCursor < supPos.count && supPos[supCursor] < idx0 + m {
                            let localR = supPos[supCursor] - idx0
                            dstBase.advanced(by: picked * h * elemB)
                                .copyMemory(from: srcBase.advanced(by: localR * h * elemB), byteCount: h * elemB)
                            picked += 1
                            supCursor += 1
                        }
                    }
                    headInput = supNormTV
                    headRows = picked
                }
                if headRows > 0 {
                    try runHeadAndTopK(
                        hal: hal, geometry: geo, source: input.source, headView: headView,
                        headInput: headInput, rows: headRows, vocab: vHead, topK: topK, softcap: softcap,
                        multiMax: multiMax, logits: logits, outIdx: outIdx, outLp: outLp,
                        errTV: errTV, topKScratch: topKScratch, sampler: sampler,
                        tokenStartForError: topKEmitted, onTopKChunk: input.callbacks.onTopKChunk)
                    topKEmitted += headRows
                }
            }
            idx0 += m
        }
        return topKEmitted
    }

    private static func encodeEpilogueNorm(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        geometry: QWModelGeometry,
        source: any QWStreamingCheckpointSource,
        rawIn: QWTensorValue,
        m: Int,
        normF16: QWTensorValue,
        normBF16: QWTensorValue,
        mhcExit: QWEngineDriver.MHCExitHeadWeights?,
        finalGated: QWGatedNormWeights?,
        finalNormTV: QWTensorValue?,
        ink2FinalQ: Ink2Slice?,
        ink2BlocksSlots: [Int],
        ink2Ring: QWTensorValue?,
        ink2AROut: QWTensorValue?,
        hyperHead: FNGPUHead?,
        headIsBF16: Bool,
        headIsRotated: Bool
    ) throws -> (tap: QWTensorValue, head: QWTensorValue) {
        let h = geometry.hidden
        if let hh = hyperHead {
            let streamSlice = rawIn.slice(byteOffset: 0, count: m * hh.hc * h, dtype: .f32)
            try hh.encodeMixerOnly(enc, hal: hal, stream: streamSlice, rows: m)
            let tapT = hh.mixedHidden.slice(byteOffset: 0, count: m * h, dtype: .f32)
            let headT = headIsBF16 ? tapT : hh.rotM.slice(byteOffset: 0, count: m * h, dtype: .f32)
            return (tapT, headT)
        }
        if let ink = geometry.descriptor.inkling2Config, let fq = ink2FinalQ, let fnW = finalNormTV,
           let ringTV = ink2Ring, let arOut = ink2AROut {
            let pAR = try hal.pipeline("qwg_ink2_attn_res")
            let pNorm = try hal.pipeline("qwg_ink2_rms_norm")
            var sArr = [UInt32](repeating: 0, count: 8)
            for (i, s) in ink2BlocksSlots.prefix(8).enumerated() { sArr[i] = UInt32(s) }
            var arp = QWInkling2Forward.AttnResP(
                T: UInt32(m), H: UInt32(h), nBlocks: UInt32(ink2BlocksSlots.count),
                numQ: 1, blockStride: UInt32(m * h), partialIsF32: 0,
                normalizeValues: ink.attnResNormalizeValues ? 1 : 0, eps: 1e-6,
                slots: (sArr[0], sArr[1], sArr[2], sArr[3], sArr[4], sArr[5], sArr[6], sArr[7]))
            enc.setComputePipelineState(pAR)
            ringTV.bind(enc, index: 0)
            rawIn.bind(enc, index: 1)
            arOut.bind(enc, index: 2)
            enc.setBuffer(fq.buffer, offset: fq.offset, index: 3)
            arOut.bind(enc, index: 4)
            enc.setBytes(&arp, length: MemoryLayout<QWInkling2Forward.AttnResP>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: m, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            var np = QWInkling2Forward.NormP(rows: UInt32(m), dim: UInt32(h), inIsF32: 1, eps: geometry.rmsEps)
            enc.setComputePipelineState(pNorm)
            rawIn.bind(enc, index: 0)
            arOut.bind(enc, index: 1)
            fnW.bind(enc, index: 2)
            normBF16.bind(enc, index: 3)
            enc.setBytes(&np, length: MemoryLayout<QWInkling2Forward.NormP>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            let bf = normBF16.slice(byteOffset: 0, count: m * h, dtype: .bf16)
            if headIsBF16 { return (bf, bf) }
            enc.memoryBarrier(scope: .buffers)
            let pCvt = try hal.pipeline("qwg_ink2_bf16_to_f16_fwht32")
            let out16 = normF16.slice(byteOffset: 0, count: m * h, dtype: .f16)
            var cnt = UInt32(m * h)
            var flags: UInt32 = headIsRotated ? 1 : 0
            enc.setComputePipelineState(pCvt)
            bf.bind(enc, index: 0)
            out16.bind(enc, index: 1)
            enc.setBytes(&cnt, length: 4, index: 2)
            enc.setBytes(&flags, length: 4, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (m * h + 255) / 256, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            return (bf, out16)
        }
        let out16 = normF16.slice(byteOffset: 0, count: m * h, dtype: .f16)
        if let exitH = mhcExit, let fnW = finalNormTV, let mhc = geometry.mhcConfig {
            let pso = try hal.pipeline("qwg_mhc_exit_head_f16")
            let streamSlice = rawIn.slice(byteOffset: 0, count: m * mhc.streams * h, dtype: .f32)
            enc.setComputePipelineState(pso)
            enc.bindTensors(streamSlice, exitH.headW, exitH.headB, fnW, out16, startIndex: 0)
            out16.bind(enc, index: 5)
            enc.setUInt32s(h, startIndex: 6)
            enc.setPod(geometry.rmsEps, index: 7)
            enc.setPod(mhc.preScale, index: 8)
            enc.setUInt32s(1, startIndex: 9)
            enc.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            return (out16, out16)
        }
        let inSlice = rawIn.slice(byteOffset: 0, count: m * h, dtype: rawIn.shape.dtype)
        if let fg = finalGated {
            try QWNorm.encodeGatedRMSNorm(
                enc, hal: hal, x: inSlice, weights: fg, out: out16,
                eps: geometry.rmsEps, hidden: h, applyFwht32: source.weightBasis.rotatesActivations)
            return (out16, out16)
        }
        guard let fnW = finalNormTV else {
            throw QWEngineDriverError.state("missing final_norm weight for epilogue")
        }
        if rawIn.shape.dtype == .f32 {
            try QWNorm.encodeRMSNormF32In(
                enc, hal: hal, x32: inSlice, gamma: fnW, out: out16, rows: m, geometry: geometry)
            return (out16, out16)
        }
        try QWNorm.encode(enc, hal: hal, variant: .rmsnorm, x: inSlice, gamma: fnW, out: out16, geometry: geometry)
        return (out16, out16)
    }

    private static func encodeEpilogueTapCapture(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        normed: QWTensorValue,
        dstTap: QWTensorValue,
        errTV: QWTensorValue,
        rows: Int,
        hidden: Int
    ) throws {
        let srcOff = normed.region.base + normed.offset
        let dstOff = dstTap.region.base + dstTap.offset
        let errOff = errTV.region.base + errTV.offset
        switch normed.shape.dtype {
        case .f32:
            try QWLayerStreamTapMetal.encodeF32ToBF16Tap(
                enc, hal: hal, src: normed.region.buffer, srcByteOffset: srcOff,
                dst: dstTap.region.buffer, dstByteOffset: dstOff,
                errFlag: errTV.region.buffer, errFlagOffset: errOff,
                rows: rows, hidden: hidden, streams: 1, meanStreams: false, dstRowStride: hidden)
        case .f16:
            try QWLayerStreamTapMetal.encodeF16ToBF16Cast(
                enc, hal: hal, src: normed.region.buffer, srcByteOffset: srcOff,
                dst: dstTap.region.buffer, dstByteOffset: dstOff,
                errFlag: errTV.region.buffer, errFlagOffset: errOff, count: rows * hidden)
        case .bf16:
            let pso = try hal.pipeline("qwg_ink2_copy_bf16")
            var cnt = UInt32(rows * hidden)
            enc.setComputePipelineState(pso)
            enc.setBuffer(normed.region.buffer, offset: srcOff, index: 0)
            enc.setBuffer(dstTap.region.buffer, offset: dstOff, index: 1)
            enc.setBytes(&cnt, length: 4, index: 2)
            let total = (rows * hidden + 7) / 8
            enc.dispatchThreads(MTLSize(width: total, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(256, total), height: 1, depth: 1))
        default:
            throw QWEngineDriverError.state("unsupported epilogue tap dtype \(normed.shape.dtype)")
        }
    }

    private static func runHeadAndTopK(
        hal: QWHal,
        geometry: QWModelGeometry,
        source: any QWStreamingCheckpointSource,
        headView: QWWeightView,
        headInput: QWTensorValue,
        rows: Int,
        vocab: Int,
        topK: Int,
        softcap: Float,
        multiMax: QWTensorValue?,
        logits: QWTensorValue,
        outIdx: QWTensorValue,
        outLp: QWTensorValue,
        errTV: QWTensorValue,
        topKScratch: (any MTLBuffer)?,
        sampler: QWSampler,
        tokenStartForError: Int,
        onTopKChunk: ((_ tokenStart: Int, _ tokenCount: Int, _ indices: [Int32], _ logprobsF16Bits: [UInt16]) throws -> Void)?
    ) throws {
        let h = geometry.hidden
        QWLayerStreamTapMetal.zeroErrFlag(errTV.region.buffer, offset: errTV.region.base + errTV.offset)
        guard let cb = hal.makeCommandBuffer(retained: false),
              let enc = cb.makeComputeCommandEncoder() else {
            throw QWEngineDriverError.state("failed to create head command encoder")
        }
        hal.touchKeepAlive(enc)

        let logitScale = geometry.logitOutputMultiplier
        let activeLogits = logits.slice(byteOffset: 0, count: rows * vocab, dtype: .f32)
        if headView.containerKind == .bf16 {
            let inDt: QWFPElemDtype = headInput.shape.dtype == .bf16 ? .bf16 : (headInput.shape.dtype == .f32 ? .f32 : .f16)
            try QWGemmFP.encodeBF16(
                enc, hal: hal,
                weight: QWGemmFP.BF16Bank(weights: headView.blocks, n: vocab, k: h),
                x: QWFPBufferSlice(headInput), y: QWFPBufferSlice(activeLogits),
                m: rows, inDtype: inDt, outDtype: .f32, softcap: logitScale != 1.0 ? 0.0 : softcap)
            if logitScale != 1.0 {
                enc.memoryBarrier(scope: .buffers)
                try QWHead.encodeSoftcapF32(enc, hal: hal, logits: activeLogits,
                                            count: rows * vocab, softcap: softcap, logitScale: logitScale)
            }
        } else if headView.containerKind == .f16 {
            var r0 = 0
            while r0 < rows {
                let subM = min(16, rows - r0)
                let xSub = headInput.slice(byteOffset: r0 * h * 2, count: subM * h, dtype: .f16)
                let ySub = activeLogits.slice(byteOffset: r0 * vocab * 4, count: subM * vocab, dtype: .f32)
                try QWHead.encodeF16(enc, hal: hal, w: headView.blocks, x: xSub, y: ySub, geometry: geometry, M: subM, N: vocab, softcap: softcap, logitScale: logitScale)
                r0 += subM
            }
        } else {
            if headInput.shape.dtype == .f32 {
                try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: headView, x: headInput, y: activeLogits, rows: rows)
                if softcap > 0 || logitScale != 1.0 {
                    enc.memoryBarrier(scope: .buffers)
                    try QWHead.encodeSoftcapF32(enc, hal: hal, logits: activeLogits, count: rows * vocab, softcap: softcap, logitScale: logitScale)
                }
            } else if hal.caps.isMetal4TensorCapable && h % 64 == 0 && rows >= 2
                && ((headView.n % 64) == 0 || !headView.isIncumbentContainer) {
                try QWGemm.encodeNaxF32(enc, hal: hal, weight: headView, x16: headInput, y16: headInput, y32: activeLogits, rows: rows)
                if softcap > 0 || logitScale != 1.0 {
                    enc.memoryBarrier(scope: .buffers)
                    try QWHead.encodeSoftcapF32(enc, hal: hal, logits: activeLogits, count: rows * vocab, softcap: softcap, logitScale: logitScale)
                }
            } else {
                var r0 = 0
                while r0 < rows {
                    let subM = min(16, rows - r0)
                    let xSub = headInput.slice(byteOffset: r0 * h * 2, count: subM * h, dtype: .f16)
                    let ySub = activeLogits.slice(byteOffset: r0 * vocab * 4, count: subM * vocab, dtype: .f32)
                    if subM == 1 {
                        try QWHead.encodeQ4g(enc, hal: hal, weight: headView, x: xSub, y: ySub, softcap: softcap, logitScale: logitScale)
                    } else {
                        try QWHead.encodeBatched(enc, hal: hal, view: headView, x: xSub, y: ySub, m: subM, softcap: softcap, logitScale: logitScale)
                    }
                    r0 += subM
                }
            }
        }

        if let mm = multiMax {
            enc.memoryBarrier(scope: .buffers)
            try QWHead.encodeMultiMax(enc, hal: hal, logits: activeLogits, params: mm, count: rows * vocab)
        }
        if let scratch = topKScratch, topK <= QWHead.maxGPUTopK {
            enc.memoryBarrier(scope: .buffers)
            try QWHead.encodeTopKLSE(
                enc, hal: hal, logits: activeLogits, scratch: scratch,
                outIndices: outIdx.slice(byteOffset: 0, count: rows * topK, dtype: .i32),
                outLogprobsF16: outLp.slice(byteOffset: 0, count: rows * topK, dtype: .f16),
                nonFiniteCount: errTV, rows: rows, vocab: vocab, topK: topK)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if cb.error != nil || cb.status == .error {
            throw hal.annotatedCommandBufferError(cb, context: "layerstream epilogue head failed")
        }

        if topK <= QWHead.maxGPUTopK {
            if QWLayerStreamTapMetal.readErrFlag(errTV.region.buffer, offset: errTV.region.base + errTV.offset) != 0 {
                throw QWTapExportError.nonFiniteLogits(rowIndex: 0, tokenOffset: tokenStartForError)
            }
            var ids = [Int32](repeating: 0, count: rows * topK)
            var lps = [UInt16](repeating: 0, count: rows * topK)
            let iSrc = outIdx.region.pointer.advanced(by: outIdx.offset).assumingMemoryBound(to: Int32.self)
            let lSrc = outLp.region.pointer.advanced(by: outLp.offset).assumingMemoryBound(to: UInt16.self)
            withExtendedLifetime((outIdx.region.buffer, outLp.region.buffer)) {
                ids.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: iSrc, count: rows * topK) }
                lps.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: lSrc, count: rows * topK) }
            }
            try onTopKChunk?(tokenStartForError, rows, ids, lps)
            return
        }

        var ids = [Int32](repeating: 0, count: rows * topK)
        var lps = [UInt16](repeating: 0, count: rows * topK)
        let lPtr = activeLogits.region.pointer.advanced(by: activeLogits.offset).assumingMemoryBound(to: Float.self)
        try withExtendedLifetime(activeLogits.region.buffer) {
            try ids.withUnsafeMutableBufferPointer { iBuf in
                try lps.withUnsafeMutableBufferPointer { lBuf in
                    for r in 0..<rows {
                        let rowBuf = UnsafeBufferPointer(start: lPtr.advanced(by: r * vocab), count: vocab)
                        do {
                            try sampler.extractTopKLogprobs(
                                logits: rowBuf, topK: topK,
                                intoIndices: iBuf.baseAddress!.advanced(by: r * topK),
                                intoLogprobsF16Bits: lBuf.baseAddress!.advanced(by: r * topK))
                        } catch {
                            throw QWTapExportError.nonFiniteLogits(rowIndex: 0, tokenOffset: tokenStartForError + r)
                        }
                    }
                }
            }
        }
        try onTopKChunk?(tokenStartForError, rows, ids, lps)
    }
}
