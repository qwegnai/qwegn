// QWWideResidualForward+SparseMQA.swift — NoPE Sparse MQA + DSA lightning-indexer attention pass.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWGEMM

extension QWWideResidualForward {
    private struct SMQAKVWriteParams {
        var T: UInt32
        var pos0: UInt32
        var qDim: UInt32
        var kvDim: UInt32
        var qkvStride: UInt32
    }

    private struct SMQAIdxQNormParams {
        var T: UInt32
        var hidden: UInt32
        var eps: Float
    }

    private struct SMQAIdxKNormParams {
        var T: UInt32
        var pos0: UInt32
        var idxDim: UInt32
        var idxHeads: UInt32
        var kStride: UInt32
        var wStride: UInt32
        var eps: Float
        var weightsScale: Float
    }

    private struct SMQAIdxScoreParams {
        var T: UInt32
        var pos0: UInt32
        var idxDim: UInt32
        var idxHeads: UInt32
        var topK: UInt32
        var scoreStride: UInt32
        var listStride: UInt32
    }

    private struct SMQAAttnParams {
        var T: UInt32
        var pos0: UInt32
        var qHeads: UInt32
        var headDim: UInt32
        var topK: UInt32
        var listStride: UInt32
        var numSplits: UInt32
        var splitChunk: UInt32
        var outFlags: UInt32
        var scale: Float
    }

    func encodeSparseMQA(
        cb: any MTLCommandBuffer,
        enc: inout any MTLComputeCommandEncoder,
        weight: QWWideResidualWeights.SparseMQAW,
        pool: WRKVPool,
        t: Int,
        posOffset: Int,
        updateState: Bool
    ) throws {
        guard let smqa = session.smqaConfig else {
            throw QWWideResidualError.missingConfig("SparseMQAConfig")
        }
        profiler?.switchStage("smqa_proj", cb: cb, enc: &enc, hal: hal)
        let _ = updateState
        let d = session.descriptor
        let h = d.hidden
        let qHeads = d.qHeads
        let headDim = d.headDim
        let qDim = qHeads * headDim
        let kvDim = d.kvHeads * headDim
        let qkvStride = qDim + 2 * kvDim
        let idxH = smqa.indexNHeads
        let idxD = smqa.indexHeadDim

        let maxEndPos = posOffset + t
        let useSparse = (maxEndPos > smqa.indexTopK)

        try encodeLinear(
            enc, weight: weight.qkvProj,
            xRotF16: session.normRotABuf, xRawBF16: session.normRawABuf,
            yBF16: session.smqaQkvBuf, m: t
        )

        try QWGemmFP.encodeBF16(
            enc, hal: hal, weight: weight.idxWk,
            x: QWFPBufferSlice(buffer: session.normRawABuf, offset: 0, bytes: t * h * 2),
            y: QWFPBufferSlice(buffer: session.smqaIdxKBuf, offset: 0, bytes: t * idxD * 2),
            m: t, inDtype: .bf16, outDtype: .bf16, minNaxRows: 17
        )
        if useSparse {
            var qnp = SMQAIdxQNormParams(T: UInt32(t), hidden: UInt32(h), eps: smqa.indexNormEps)
            enc.setComputePipelineState(pSMQAIdxQNorm)
            enc.setBuffer(session.normRawABuf, offset: 0, index: 0)
            enc.setBuffer(weight.qIdxNormW.buffer, offset: weight.qIdxNormW.offset, index: 1)
            enc.setBuffer(weight.qIdxNormB.buffer, offset: weight.qIdxNormB.offset, index: 2)
            enc.setBuffer(session.embedOutBuf, offset: 0, index: 3)
            enc.setBytes(&qnp, length: MemoryLayout<SMQAIdxQNormParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            try QWGemmFP.encodeBF16(
                enc, hal: hal, weight: weight.idxWeightsProj,
                x: QWFPBufferSlice(buffer: session.normRawABuf, offset: 0, bytes: t * h * 2),
                y: QWFPBufferSlice(buffer: session.smqaIdxWRawBuf, offset: 0, bytes: t * idxH * 2),
                m: t, inDtype: .bf16, outDtype: .bf16, minNaxRows: 17
            )
            enc.memoryBarrier(scope: .buffers)

            switch weight.idxWqB {
            case .quant:
                try encodeLinear(enc, weight: weight.idxWqB, xRotF16: session.embedOutBuf, xRawBF16: nil, yBF16: session.smqaIdxQBuf, m: t)
            case .bf16(let bank):
                try QWGemmFP.encodeBF16(
                    enc, hal: hal,
                    weight: bank,
                    x: QWFPBufferSlice(buffer: session.normRawABuf, offset: 0, bytes: t * h * 2),
                    y: QWFPBufferSlice(buffer: session.smqaIdxQBuf, offset: 0, bytes: t * idxH * idxD * 2),
                    m: t, inDtype: .bf16, outDtype: .bf16, minNaxRows: 17
                )
            }
        } else {
            enc.memoryBarrier(scope: .buffers)
        }

        profiler?.switchStage("smqa_kv_idx", cb: cb, enc: &enc, hal: hal)
        var kvp = SMQAKVWriteParams(T: UInt32(t), pos0: UInt32(posOffset), qDim: UInt32(qDim), kvDim: UInt32(kvDim), qkvStride: UInt32(qkvStride))
        enc.setComputePipelineState(pSMQAKVWrite)
        enc.setBuffer(session.smqaQkvBuf, offset: 0, index: 0)
        enc.setBuffer(pool.kPool, offset: 0, index: 1)
        enc.setBuffer(pool.vPool, offset: 0, index: 2)
        enc.setBuffer(session.primarySlot.pageTableBuf, offset: 0, index: 3)
        enc.setBytes(&kvp, length: MemoryLayout<SMQAKVWriteParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: t, height: 2, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let usePolarIdx = session.mzfMode.usesPolarSidecars && pSMQAMZFIdxKNormPack != nil
        let smqaCoarseSpec = QWIndexerCoarseSpec(
            numIndexedLayers: max(1, session.primarySlot.smqaPools.count),
            indexHeads: idxH,
            indexDim: idxD,
            usesPolarSidecars: usePolarIdx,
            usesNAXFlat: usePolarIdx && pSMQAMZFIdxScoreNAXLM4 != nil,
            usesZonoCone: false,
            probeClusters: QWWideResidualSession.smqaEmeansProbeClusters,
            candCap: QWWideResidualSession.smqaEmeansCandCap,
            hardware: QWLSARooflineHardware(caps: hal.caps)
        )
        let canUseSMQAEmeans = useSparse && pool.emeansCentroids != nil && session.smqaEmeansScratch != nil
            && idxD == 128 && idxH <= 4
            && QWIndexerCoarseRoofline.shouldUseCoarseEmeans(
                activePools: maxEndPos, flatBufferCap: session.smqaScoreStride,
                spec: smqaCoarseSpec, rows: t
            )
        let preRotateQ = usePolarIdx && useSparse && !canUseSMQAEmeans && maxEndPos <= session.smqaScoreStride && idxD == 128 && idxH <= 4
        let wScale = Float(1.0 / Double(idxD * idxH).squareRoot())
        var iknp = SMQAIdxKNormParams(
            T: UInt32(t), pos0: UInt32(posOffset), idxDim: UInt32(idxD),
            idxHeads: UInt32(idxH) | (preRotateQ ? 0x8000_0000 : 0),
            kStride: UInt32(idxD), wStride: useSparse ? UInt32(idxH) : 0, eps: smqa.indexNormEps, weightsScale: wScale
        )
        enc.setComputePipelineState(usePolarIdx ? pSMQAMZFIdxKNormPack! : pSMQAIdxKNorm)
        enc.setBuffer(session.smqaIdxKBuf, offset: 0, index: 0)
        enc.setBuffer(session.smqaIdxWRawBuf, offset: 0, index: 1)
        enc.setBuffer(weight.idxKNormW.buffer, offset: weight.idxKNormW.offset, index: 2)
        enc.setBuffer(weight.idxKNormB.buffer, offset: weight.idxKNormB.offset, index: 3)
        enc.setBuffer(pool.idxKPool, offset: 0, index: 4)
        enc.setBuffer(session.primarySlot.pageTableBuf, offset: 0, index: 5)
        enc.setBuffer(session.smqaIdxWBuf, offset: 0, index: 6)
        enc.setBytes(&iknp, length: MemoryLayout<SMQAIdxKNormParams>.stride, index: 7)
        if usePolarIdx {
            enc.setBuffer(session.smqaIdxQBuf, offset: 0, index: 8)
        }
        enc.dispatchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: usePolarIdx ? 128 : 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        let listStride = min(session.capacity, max(smqa.indexTopK, 256))
        pool.clampWatermark(pos0: posOffset)
        if useSparse {
            let usedEmeans = canUseSMQAEmeans
                && encodeSMQAEmeansSelection(
                    enc, pool: pool, t: t, posOffset: posOffset,
                    idxH: idxH, idxD: idxD, topK: smqa.indexTopK,
                    listStride: listStride, usePolarIdx: usePolarIdx
                )
            if !usedEmeans {
                let chunkMax = session.idxScoreChunkT
                let canTiledScore = idxH <= 4 && idxD <= 128 && idxD % 4 == 0
                let strideScores = min(session.smqaScoreStride, max(1, maxEndPos))
                var t0 = 0
                while t0 < t {
                    let cT = min(chunkMax, t - t0)
                    let endValid = posOffset + t0 + cT
                    var sp = SMQAIdxScoreParams(
                        T: UInt32(cT), pos0: UInt32(posOffset + t0), idxDim: UInt32(idxD),
                        idxHeads: UInt32(idxH) | (preRotateQ ? 0x8000_0000 : 0), topK: UInt32(smqa.indexTopK),
                        scoreStride: UInt32(strideScores), listStride: UInt32(listStride)
                    )
                    if usePolarIdx, let naxScore = pSMQAMZFIdxScoreNAXLM4 {
                        enc.setComputePipelineState(naxScore)
                        enc.setBuffer(session.smqaIdxQBuf, offset: t0 * idxH * idxD * 2, index: 0)
                        enc.setBuffer(session.smqaIdxWBuf, offset: t0 * idxH * 4, index: 1)
                        enc.setBuffer(pool.idxKPool, offset: 0, index: 2)
                        enc.setBuffer(session.primarySlot.pageTableBuf, offset: 0, index: 3)
                        enc.setBuffer(session.smqaIdxScoreBuf, offset: 0, index: 4)
                        enc.setBytes(&sp, length: MemoryLayout<SMQAIdxScoreParams>.stride, index: 5)
                        enc.dispatchThreadgroups(MTLSize(width: (endValid + 63) / 64, height: (cT + 3) / 4, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                    } else if usePolarIdx, let lm4Score = pSMQAMZFIdxScoreLM4 {
                        enc.setComputePipelineState(lm4Score)
                        enc.setBuffer(session.smqaIdxQBuf, offset: t0 * idxH * idxD * 2, index: 0)
                        enc.setBuffer(session.smqaIdxWBuf, offset: t0 * idxH * 4, index: 1)
                        enc.setBuffer(pool.idxKPool, offset: 0, index: 2)
                        enc.setBuffer(session.primarySlot.pageTableBuf, offset: 0, index: 3)
                        enc.setBuffer(session.smqaIdxScoreBuf, offset: 0, index: 4)
                        enc.setBytes(&sp, length: MemoryLayout<SMQAIdxScoreParams>.stride, index: 5)
                        enc.dispatchThreadgroups(MTLSize(width: (endValid + 31) / 32, height: (cT + 3) / 4, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    } else {
                        let useTiled = canTiledScore && cT >= 4
                        enc.setComputePipelineState(useTiled ? pSMQAIdxScoreTiled : pSMQAIdxScore)
                        enc.setBuffer(session.smqaIdxQBuf, offset: t0 * idxH * idxD * 2, index: 0)
                        enc.setBuffer(session.smqaIdxWBuf, offset: t0 * idxH * 4, index: 1)
                        enc.setBuffer(pool.idxKPool, offset: 0, index: 2)
                        enc.setBuffer(session.primarySlot.pageTableBuf, offset: 0, index: 3)
                        enc.setBuffer(session.smqaIdxScoreBuf, offset: 0, index: 4)
                        enc.setBytes(&sp, length: MemoryLayout<SMQAIdxScoreParams>.stride, index: 5)
                        enc.dispatchThreadgroups(MTLSize(width: (endValid + 7) / 8, height: useTiled ? (cT + 3) / 4 : cT, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                    enc.memoryBarrier(scope: .buffers)

                    let minValidLen = posOffset + t0 + 1
                    if cT <= 8 && smqa.indexTopK > 0 && smqa.indexTopK <= 2048
                        && minValidLen >= max(8_192, 12 * smqa.indexTopK) {
                        enc.setComputePipelineState(pSMQAMZFTopKPart)
                        enc.setBuffer(session.smqaIdxScoreBuf, offset: 0, index: 0)
                        enc.setBuffer(session.smqaTopKPartScoresBuf, offset: 0, index: 1)
                        enc.setBuffer(session.smqaTopKPartIdxBuf, offset: 0, index: 2)
                        enc.setBytes(&sp, length: MemoryLayout<SMQAIdxScoreParams>.stride, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: 8, height: cT, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                        enc.memoryBarrier(scope: .buffers)

                        enc.setComputePipelineState(pSMQAMZFTopKMerge)
                        enc.setBuffer(session.smqaTopKPartScoresBuf, offset: 0, index: 0)
                        enc.setBuffer(session.smqaTopKPartIdxBuf, offset: 0, index: 1)
                        enc.setBuffer(session.smqaIdxTopKBuf, offset: t0 * listStride * 4, index: 2)
                        enc.setBuffer(session.smqaIdxCountsBuf, offset: t0 * 4, index: 3)
                        enc.setBytes(&sp, length: MemoryLayout<SMQAIdxScoreParams>.stride, index: 4)
                        enc.dispatchThreadgroups(MTLSize(width: cT, height: 1, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    } else {
                        enc.setComputePipelineState(pSMQAIdxSelect)
                        enc.setBuffer(session.smqaIdxScoreBuf, offset: 0, index: 0)
                        enc.setBuffer(session.smqaIdxTopKBuf, offset: t0 * listStride * 4, index: 1)
                        enc.setBuffer(session.smqaIdxCountsBuf, offset: t0 * 4, index: 2)
                        enc.setBytes(&sp, length: MemoryLayout<SMQAIdxScoreParams>.stride, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: cT, height: 1, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                    enc.memoryBarrier(scope: .buffers)
                    t0 += cT
                }
            }
        }

        let effectiveKeys = useSparse ? smqa.indexTopK : maxEndPos
        profiler?.switchStage("smqa_attn", cb: cb, enc: &enc, hal: hal)
        let maxSplits = session.smqaMaxSplits
        let tokensPerSplit = t == 1 ? 64 : 128
        let numSplits = (effectiveKeys >= 128 && t <= QWWideResidualSession.maxSplitAttnRows)
            ? min(maxSplits, max(1, (effectiveKeys + tokensPerSplit - 1) / tokensPerSplit))
            : 1
        let useNax = (qHeads == 16 && headDim == 256)
            && (numSplits > 1 ? (useSparse ? pSMQANaxSparseSplit : pSMQANaxDenseSplit) : (useSparse ? pSMQANaxSparseAttn : pSMQANaxDenseAttn)) != nil
        let rawChunk = max(1, (effectiveKeys + numSplits - 1) / numSplits)
        let splitChunk = (useNax && numSplits > 1) ? ((rawChunk + 31) & ~31) : rawChunk
        let oFlags: UInt32 = (weight.oProj.needsF16Input ? 1 : 0) | (weight.oProj.needsF16Input ? 0 : 2)
        var ap = SMQAAttnParams(
            T: UInt32(t), pos0: UInt32(posOffset), qHeads: UInt32(qHeads), headDim: UInt32(headDim),
            topK: UInt32(smqa.indexTopK), listStride: UInt32(listStride),
            numSplits: UInt32(numSplits), splitChunk: UInt32(splitChunk), outFlags: oFlags,
            scale: Float(1.0 / Double(headDim).squareRoot())
        )
        let pso: any MTLComputePipelineState
        if useNax {
            pso = (numSplits > 1 ? (useSparse ? pSMQANaxSparseSplit : pSMQANaxDenseSplit) : (useSparse ? pSMQANaxSparseAttn : pSMQANaxDenseAttn))!
        } else {
            pso = useSparse ? pSMQASparseAttn : pSMQADenseAttn
        }
        enc.setComputePipelineState(pso)
        enc.setBuffer(session.smqaQkvBuf, offset: 0, index: 0)
        enc.setBuffer(pool.kPool, offset: 0, index: 1)
        enc.setBuffer(pool.vPool, offset: 0, index: 2)
        enc.setBuffer(session.primarySlot.pageTableBuf, offset: 0, index: 3)
        enc.setBuffer(session.smqaIdxTopKBuf, offset: 0, index: 4)
        enc.setBuffer(session.smqaIdxCountsBuf, offset: 0, index: 5)
        enc.setBuffer(session.smqaPartOBuf, offset: 0, index: 6)
        enc.setBuffer(session.smqaPartMLBuf, offset: 0, index: 7)
        enc.setBuffer(session.smqaAttnOutBuf, offset: 0, index: 8)
        enc.setBuffer(session.denseInterBuf, offset: 0, index: 9)
        enc.setBytes(&ap, length: MemoryLayout<SMQAAttnParams>.stride, index: 10)
        enc.dispatchThreadgroups(MTLSize(width: numSplits, height: t, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: useNax ? 128 : 256, height: 1, depth: 1))
        if numSplits > 1 {
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(pSMQASplitCombine)
            enc.setBuffer(session.smqaPartOBuf, offset: 0, index: 0)
            enc.setBuffer(session.smqaPartMLBuf, offset: 0, index: 1)
            enc.setBuffer(session.smqaAttnOutBuf, offset: 0, index: 2)
            enc.setBuffer(session.denseInterBuf, offset: 0, index: 3)
            enc.setBytes(&ap, length: MemoryLayout<SMQAAttnParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (qHeads + 7) / 8, height: t, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.memoryBarrier(scope: .buffers)
        profiler?.switchStage("smqa_oproj", cb: cb, enc: &enc, hal: hal)

        try encodeLinear(
            enc, weight: weight.oProj,
            xRotF16: session.smqaAttnOutBuf, xRawBF16: session.denseInterBuf,
            yBF16: session.updABuf, m: t
        )
    }

    private func encodeSMQAEmeansSelection(
        _ enc: any MTLComputeCommandEncoder,
        pool: WRKVPool,
        t: Int,
        posOffset: Int,
        idxH: Int,
        idxD: Int,
        topK: Int,
        listStride: Int,
        usePolarIdx: Bool
    ) -> Bool {
        guard idxD == 128, idxH > 0, idxH <= 4,
              let eScratch = session.smqaEmeansScratch,
              let centBuf = pool.emeansCentroids,
              let memBuf = pool.emeansMembers,
              let spanBuf = pool.emeansSpans,
              let pStage = pSMQAEmeansStageMacros,
              let pCoarse = pSMQAEmeansScoreCoarse,
              let pCands = pSMQAEmeansScoreCands,
              let pFallback = pSMQAEmeansFlatFallback,
              let pipes = pSMQAEmeansPipes else {
            return false
        }
        let probe = QWWideResidualSession.smqaEmeansProbeClusters
        let totalBg = QWCoarsePoolIndex.batchGeometry(
            pos0: posOffset, units: t, budgetBlocks: topK,
            windowBlocks: 0, hasSink: false, writeCount: true,
            probeClusters: probe, poolShift: 0)
        guard totalBg.shouldPrune else { return false }

        let targetMacros = min(pool.maxEmeansMacros, max(0, totalBg.numMacros))
        let prevMacros = pool.watermarkBox.clusteredMacros
        if targetMacros > prevMacros {
            let stageCapMacros = max(1, session.smqaIdxScoreBuf.length / (1024 * 128 * 2))
            let isPolarU: UInt32 = usePolarIdx ? 1 : 0
            var m0 = prevMacros
            while m0 < targetMacros {
                let chunkM = min(stageCapMacros, targetMacros - m0)
                var stPrm = SIMD4<UInt32>(UInt32(m0), UInt32(chunkM), isPolarU, 128)
                enc.setComputePipelineState(pStage)
                enc.setBuffer(pool.idxKPool, offset: 0, index: 0)
                enc.setBuffer(session.primarySlot.pageTableBuf, offset: 0, index: 1)
                enc.setBuffer(session.smqaIdxScoreBuf, offset: 0, index: 2)
                enc.setBytes(&stPrm, length: 16, index: 3)
                enc.dispatchThreadgroups(
                    MTLSize(width: 4, height: chunkM, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                var startZero: UInt32 = 0
                var countU = UInt32(chunkM)
                var dimU: UInt32 = 128
                enc.setComputePipelineState(pipes.cluster1024)
                enc.setBuffer(session.smqaIdxScoreBuf, offset: 0, index: 0)
                enc.setBuffer(centBuf, offset: m0 * 64 * 128 * 2, index: 1)
                enc.setBuffer(memBuf, offset: m0 * 1024 * 2, index: 2)
                enc.setBuffer(spanBuf, offset: m0 * 64 * 4, index: 3)
                enc.setBytes(&startZero, length: 4, index: 4)
                enc.setBytes(&countU, length: 4, index: 5)
                enc.setBytes(&dimU, length: 4, index: 6)
                enc.dispatchThreadgroups(
                    MTLSize(width: chunkM, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                m0 += chunkM
            }
            pool.watermarkBox.clusteredMacros = targetMacros
        }

        let csr = QWCoarsePoolIndex.LayerCSR(
            centroids: QWTensorValue(region: QWMRegion(buffer: centBuf, base: 0, length: centBuf.length), offset: 0,
                                     shape: QWTensorShape([pool.maxEmeansMacros * 64, 128], .f16)),
            memberPools: QWTensorValue(region: QWMRegion(buffer: memBuf, base: 0, length: memBuf.length), offset: 0,
                                       shape: QWTensorShape([pool.maxEmeansMacros * 512], .i32)),
            clusterSpans: QWTensorValue(region: QWMRegion(buffer: spanBuf, base: 0, length: spanBuf.length), offset: 0,
                                        shape: QWTensorShape([pool.maxEmeansMacros * 64], .i32)),
            maxMacros: pool.maxEmeansMacros
        )
        let plen = MemoryLayout<QWCoarsePoolIndex.SelectParams>.stride
        let tpg256 = MTLSize(width: 256, height: 1, depth: 1)
        let polarFlag: UInt32 = usePolarIdx ? 0x80 : 0
        var r0 = 0
        while r0 < t {
            let subT = min(eScratch.maxBatchRows, t - r0)
            let bg = QWCoarsePoolIndex.batchGeometry(
                pos0: posOffset + r0, units: subT, budgetBlocks: topK,
                windowBlocks: 0, hasSink: false, writeCount: true,
                probeClusters: probe, poolShift: 0)
            let shouldPrune = bg.shouldPrune
            var ePrm = QWCoarsePoolIndex.SelectParams(
                T: subT, pos0: posOffset + r0, indexDim: 128, budgetBlocks: topK,
                windowBlocks: 0, hasSink: false, writeCount: true, listStride: listStride,
                rowStep: 1, maxRow: subT, clusterStride: eScratch.clusterStride,
                probeClusters: shouldPrune ? probe : 0, candCap: eScratch.candCap,
                qChannels: 0, idxHeads: idxH, poolShift: 0, polarRmsByteOff: 0,
                flags: polarFlag)
            if shouldPrune && bg.numClusters > 0 {
                enc.setComputePipelineState(pCoarse)
                enc.setBuffer(session.smqaIdxQBuf, offset: r0 * idxH * idxD * 2, index: 0)
                enc.setBuffer(session.smqaIdxWBuf, offset: r0 * idxH * 4, index: 1)
                csr.centroids.bind(enc, index: 2)
                csr.clusterSpans.bind(enc, index: 3)
                eScratch.cScore.bind(enc, index: 4)
                eScratch.uHist.bind(enc, index: 5)
                enc.setBytes(&ePrm, length: plen, index: 6)
                enc.dispatchThreadgroups(
                    MTLSize(width: (bg.numClusters + 255) / 256, height: subT, depth: 1),
                    threadsPerThreadgroup: tpg256)
                enc.memoryBarrier(scope: .buffers)
            }
            let listTV = QWTensorValue(
                region: QWMRegion(buffer: session.smqaIdxTopKBuf, base: 0, length: session.smqaIdxTopKBuf.length),
                offset: r0 * listStride * 4,
                shape: QWTensorShape([subT, listStride], .i32))
            let cntTV = QWTensorValue(
                region: QWMRegion(buffer: session.smqaIdxCountsBuf, base: 0, length: session.smqaIdxCountsBuf.length),
                offset: r0 * 4,
                shape: QWTensorShape([subT], .i32))
            QWCoarsePoolIndex.encodeHistCollectScoreFinalize(
                enc, pipelines: pipes, csr: csr, scratch: eScratch,
                blockList: listTV, blockCount: cntTV, params: &ePrm,
                numClusters: shouldPrune ? bg.numClusters : 0, maxMiddlePools: bg.middleEnd,
                encodeScoreCands: { enc, maxCand, prm in
                    enc.setComputePipelineState(pCands)
                    enc.setBuffer(session.smqaIdxQBuf, offset: r0 * idxH * idxD * 2, index: 0)
                    enc.setBuffer(session.smqaIdxWBuf, offset: r0 * idxH * 4, index: 1)
                    enc.setBuffer(pool.idxKPool, offset: 0, index: 2)
                    enc.setBuffer(session.primarySlot.pageTableBuf, offset: 0, index: 3)
                    eScratch.candState.bind(enc, index: 4)
                    eScratch.candPools.bind(enc, index: 5)
                    eScratch.candU.bind(enc, index: 6)
                    enc.setBytes(&prm, length: plen, index: 7)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (maxCand + 7) / 8, height: subT, depth: 1),
                        threadsPerThreadgroup: tpg256)
                },
                encodeFlatFallback: { enc, prm in
                    enc.setComputePipelineState(pFallback)
                    enc.setBuffer(session.smqaIdxQBuf, offset: r0 * idxH * idxD * 2, index: 0)
                    enc.setBuffer(session.smqaIdxWBuf, offset: r0 * idxH * 4, index: 1)
                    enc.setBuffer(pool.idxKPool, offset: 0, index: 2)
                    enc.setBuffer(session.primarySlot.pageTableBuf, offset: 0, index: 3)
                    eScratch.candState.bind(enc, index: 4)
                    listTV.bind(enc, index: 5)
                    cntTV.bind(enc, index: 6)
                    enc.setBytes(&prm, length: plen, index: 7)
                    enc.dispatchThreadgroups(
                        MTLSize(width: subT, height: 1, depth: 1),
                        threadsPerThreadgroup: tpg256)
                }
            )
            enc.memoryBarrier(scope: .buffers)
            r0 += subT
        }
        return true
    }
}
