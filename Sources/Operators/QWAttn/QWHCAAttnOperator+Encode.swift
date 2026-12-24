// QWHCAAttnOperator+Encode.swift — HCA compression, attention, VHA, and grouped WoA passes.
import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM

extension QWHCAAttnOperator {
    public func encodeInPrepAndCompress(_ enc: any MTLComputeCommandEncoder,
                                        hcaW: LayerWeights,
                                        hcaLayer: Int,
                                        pos0: Int,
                                        rows: Int,
                                        physicalLayer: Int? = nil) {
        guard hcaLayer >= 0, hcaLayer < layers.count, rows > 0 else { return }
        let ls = layers[hcaLayer]
        let ratio = compressRatio(forHcaLayer: hcaLayer, physicalLayer: physicalLayer)
        let activeInvFreq = (ratio == 0) ? invFreqSWABuf : invFreqBuf
        let activeMscale = (ratio == 0) ? swaRopeMscale : ropeMscale
        let skipCompWrite = (!ls.isKVSource || ratio == 0)
        let skipAPE = !hcaConfig.hasCompressorAPE || hcaW.ape == nil
        let packedRatio = UInt32(ratio)
            | (skipCompWrite ? 0x10000 : 0)
            | (skipAPE ? 0x20000 : 0)
        var inP = InPrepParams(
            T: UInt32(rows),
            pos0: UInt32(pos0),
            qLoraRank: UInt32(qLoraRank),
            headDim: UInt32(headDim),
            nopeDim: UInt32(nopeDim),
            ropeDim: UInt32(ropeDim),
            compressRatio: packedRatio,
            ringMask: UInt32(ringCap - 1),
            rmsEps: geometry.rmsEps,
            mscale: activeMscale
        )
        enc.setComputePipelineState(psoInPrep)
        fusedInScratch.bind(enc, index: 0)
        hcaW.qNormW.bind(enc, index: 1)
        hcaW.kvNormW.bind(enc, index: 2)
        (hcaW.ape ?? zeroSinkBuf).bind(enc, index: 3)
        activeInvFreq.bind(enc, index: 4)
        qrScratch.bind(enc, index: 5)
        ls.swaKV.bind(enc, index: 6)
        ls.compKvPend.bind(enc, index: 7)
        ls.compScorePend.bind(enc, index: 8)
        enc.setBytes(&inP, length: MemoryLayout<InPrepParams>.stride, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        guard ls.isKVSource, ratio > 0 else { return }
        let startBlock = pos0 / ratio
        let endBlock = (pos0 + rows) / ratio
        let numBlocks = endBlock - startBlock
        let useLearnedK = learnedIndexerAllocated && hcaW.indexerWK != nil && ls.pooledKeys != nil
        let hasLsa = !useLearnedK && lsaAllocated && hcaW.lsaWKIdx != nil && ls.pooledKeys != nil && ratio == compressRatio
        let lsaFlags: UInt32 = (useLearnedK ? 2 : (hasLsa ? 1 : 0)) | (kvModeCode << 8)
        if numBlocks > 0 {
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            var cP = CompressParams(
                startBlock: UInt32(startBlock),
                numBlocks: UInt32(numBlocks),
                compressRatio: UInt32(ratio),
                headDim: UInt32(headDim),
                nopeDim: UInt32(nopeDim),
                ropeDim: UInt32(ropeDim),
                ringMask: UInt32(ringCap - 1),
                indexDim: UInt32(indexDim),
                rmsEps: geometry.rmsEps,
                mscale: ropeMscale,
                hasLSA: lsaFlags
            )
            enc.setComputePipelineState(psoCompressBlocks)
            ls.compKvPend.bind(enc, index: 0)
            ls.compScorePend.bind(enc, index: 1)
            (hcaW.compNormW ?? hcaW.kvNormW).bind(enc, index: 2)
            invFreqBuf.bind(enc, index: 3)
            (hcaW.indexerWK ?? hcaW.lsaWKIdx ?? ls.compKV).bind(enc, index: 4)
            ls.compKV.bind(enc, index: 5)
            (ls.pooledKeys ?? ls.compKV).bind(enc, index: 6)
            enc.setBytes(&cP, length: MemoryLayout<CompressParams>.stride, index: 7)
            (hcaW.indexerKNormW ?? hcaW.compNormW ?? hcaW.kvNormW).bind(enc, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: numBlocks, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        if hasLsa {
            updateCoarseClusters(enc, ls: ls, hcaLayer: hcaLayer, pos0: pos0, rows: rows)
        }
    }

    /// Runs the 2-level learned compressed-KV indexer after `idxQScratch` has been projected by `indexerWQB`.
    public func encodeLearnedIndexerSelection(_ enc: any MTLComputeCommandEncoder,
                                              hcaW: LayerWeights,
                                              ln1: QWTensorValue,
                                              hcaLayer: Int,
                                              pos0: Int,
                                              rows: Int,
                                              physicalLayer: Int) {
        guard learnedIndexerAllocated,
              hcaConfig.isIndexSource(layer: physicalLayer),
              hcaLayer >= 0, hcaLayer < layers.count, rows > 0,
              let psoPrep = psoIdxPrep,
              let psoScoreL1 = psoIdxScoreL1,
              let psoScoreL2 = psoIdxScoreL2,
              let psoTopK = psoIdxTopK,
              let idxQ = idxQScratch,
              let idxW = idxWScratch,
              let idxScores = idxScoreScratch,
              let bList = blockListScratch,
              let bCount = blockCountScratch,
              let wProj = hcaW.indexerWeightsProj,
              let indexK = layers[hcaLayer].pooledKeys else { return }
        let ratio = compressRatio(forHcaLayer: hcaLayer, physicalLayer: physicalLayer)
        guard ratio > 0 else { return }
        let isCandSrc = (hcaConfig.candidateSourceLayerId == physicalLayer)
        let usesCand = hcaConfig.usesCandidates(layer: physicalLayer)
        let candB = candBlocksScratch ?? bList
        let candC = candBlockCountScratch ?? bCount

        let maxCompEnd = (pos0 + rows) / ratio
        if maxCompEnd == 0 {
            var zP = IdxTopKParams(
                batchRows: UInt32(rows), rowOffset: 0, pos0: UInt32(pos0), compressRatio: UInt32(ratio),
                scoreStride: UInt32(idxScoreStride), outStride: UInt32(listStride),
                candStride: UInt32(max(1, candStride)), topK: UInt32(hcaConfig.indexTopK),
                blockSize: UInt32(max(1, hcaConfig.candidateBlockSize)), mode: 0
            )
            enc.setComputePipelineState(psoTopK)
            idxScores.bind(enc, index: 0)
            candB.bind(enc, index: 1)
            candC.bind(enc, index: 2)
            bList.bind(enc, index: 3)
            bCount.bind(enc, index: 4)
            enc.setBytes(&zP, length: MemoryLayout<IdxTopKParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            if isCandSrc, let cb = candBlocksScratch, let cc = candBlockCountScratch {
                zP.mode = 1
                zP.outStride = UInt32(candStride)
                zP.topK = UInt32(hcaConfig.candidateTopKBlocks)
                cb.bind(enc, index: 3)
                cc.bind(enc, index: 4)
                enc.setBytes(&zP, length: MemoryLayout<IdxTopKParams>.stride, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            return
        }

        let wScale = 1.0 / sqrt(Float(hcaConfig.indexHeadDim * hcaConfig.indexHeads))
        var prepP = IdxPrepParams(
            T: UInt32(rows), pos0: UInt32(pos0), hidden: UInt32(geometry.hidden),
            indexHeads: UInt32(hcaConfig.indexHeads), indexHeadDim: UInt32(hcaConfig.indexHeadDim),
            ropeDim: UInt32(ropeDim), mscale: ropeMscale, weightScale: wScale
        )
        enc.setComputePipelineState(psoPrep)
        idxQ.bind(enc, index: 0)
        ln1.bind(enc, index: 1)
        wProj.bind(enc, index: 2)
        invFreqBuf.bind(enc, index: 3)
        idxW.bind(enc, index: 4)
        enc.setBytes(&prepP, length: MemoryLayout<IdxPrepParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: hcaConfig.indexHeads, height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        QWCoarsePoolIndex.barrierIfConcurrent(enc)

        let blkSz = max(1, hcaConfig.candidateBlockSize)
        var rowOff = 0
        while rowOff < rows {
            let batch = min(idxBatchRows, rows - rowOff)
            let batchCompMax = (pos0 + rowOff + batch) / ratio
            if usesCand, let cb = candBlocksScratch, let cc = candBlockCountScratch {
                let maxBlk = min(hcaConfig.candidateTopKBlocks, max(1, (batchCompMax + blkSz - 1) / blkSz))
                let maxCols = maxBlk * blkSz
                var sP = IdxScoreParams(
                    batchRows: UInt32(batch), rowOffset: UInt32(rowOff), pos0: UInt32(pos0),
                    compressRatio: UInt32(ratio), indexHeads: UInt32(hcaConfig.indexHeads),
                    indexHeadDim: UInt32(hcaConfig.indexHeadDim), scoreStride: UInt32(idxScoreStride),
                    candStride: UInt32(candStride), blockSize: UInt32(blkSz), maxCols: UInt32(maxCols)
                )
                enc.setComputePipelineState(psoScoreL2)
                idxQ.bind(enc, index: 0)
                idxW.bind(enc, index: 1)
                indexK.bind(enc, index: 2)
                cb.bind(enc, index: 3)
                cc.bind(enc, index: 4)
                idxScores.bind(enc, index: 5)
                enc.setBytes(&sP, length: MemoryLayout<IdxScoreParams>.stride, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: (maxCols + 3) / 4, height: batch, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                QWCoarsePoolIndex.barrierIfConcurrent(enc)
                var kP = IdxTopKParams(
                    batchRows: UInt32(batch), rowOffset: UInt32(rowOff), pos0: UInt32(pos0),
                    compressRatio: UInt32(ratio), scoreStride: UInt32(idxScoreStride),
                    outStride: UInt32(listStride), candStride: UInt32(candStride),
                    topK: UInt32(hcaConfig.indexTopK), blockSize: UInt32(blkSz), mode: 2
                )
                enc.setComputePipelineState(psoTopK)
                idxScores.bind(enc, index: 0)
                cb.bind(enc, index: 1)
                cc.bind(enc, index: 2)
                bList.bind(enc, index: 3)
                bCount.bind(enc, index: 4)
                enc.setBytes(&kP, length: MemoryLayout<IdxTopKParams>.stride, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: batch, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            } else {
                let maxCols = max(1, batchCompMax)
                var sP = IdxScoreParams(
                    batchRows: UInt32(batch), rowOffset: UInt32(rowOff), pos0: UInt32(pos0),
                    compressRatio: UInt32(ratio), indexHeads: UInt32(hcaConfig.indexHeads),
                    indexHeadDim: UInt32(hcaConfig.indexHeadDim), scoreStride: UInt32(idxScoreStride),
                    candStride: UInt32(max(1, candStride)), blockSize: UInt32(blkSz), maxCols: UInt32(maxCols)
                )
                enc.setComputePipelineState(psoScoreL1)
                idxQ.bind(enc, index: 0)
                idxW.bind(enc, index: 1)
                indexK.bind(enc, index: 2)
                idxScores.bind(enc, index: 3)
                enc.setBytes(&sP, length: MemoryLayout<IdxScoreParams>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: (maxCols + 3) / 4, height: batch, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                QWCoarsePoolIndex.barrierIfConcurrent(enc)
                if isCandSrc, let cb = candBlocksScratch, let cc = candBlockCountScratch {
                    var cP = IdxTopKParams(
                        batchRows: UInt32(batch), rowOffset: UInt32(rowOff), pos0: UInt32(pos0),
                        compressRatio: UInt32(ratio), scoreStride: UInt32(idxScoreStride),
                        outStride: UInt32(candStride), candStride: UInt32(candStride),
                        topK: UInt32(hcaConfig.candidateTopKBlocks), blockSize: UInt32(blkSz), mode: 1
                    )
                    enc.setComputePipelineState(psoTopK)
                    idxScores.bind(enc, index: 0)
                    cb.bind(enc, index: 1)
                    cc.bind(enc, index: 2)
                    cb.bind(enc, index: 3)
                    cc.bind(enc, index: 4)
                    enc.setBytes(&cP, length: MemoryLayout<IdxTopKParams>.stride, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: batch, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                var kP = IdxTopKParams(
                    batchRows: UInt32(batch), rowOffset: UInt32(rowOff), pos0: UInt32(pos0),
                    compressRatio: UInt32(ratio), scoreStride: UInt32(idxScoreStride),
                    outStride: UInt32(listStride), candStride: UInt32(max(1, candStride)),
                    topK: UInt32(hcaConfig.indexTopK), blockSize: UInt32(blkSz), mode: 0
                )
                enc.setComputePipelineState(psoTopK)
                idxScores.bind(enc, index: 0)
                candB.bind(enc, index: 1)
                candC.bind(enc, index: 2)
                bList.bind(enc, index: 3)
                bCount.bind(enc, index: 4)
                enc.setBytes(&kP, length: MemoryLayout<IdxTopKParams>.stride, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: batch, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            rowOff += batch
        }
    }

    public func encodeQPrepAttendVHAAndWoA(_ enc: any MTLComputeCommandEncoder,
                                           hcaW: LayerWeights,
                                           zGatedOut: QWTensorValue,
                                           hcaLayer: Int,
                                           pos0: Int,
                                           rows: Int,
                                           skipExitRotation: Bool = false,
                                           physicalLayer: Int? = nil,
                                           stage: ((String) -> (any MTLComputeCommandEncoder)?)? = nil) {
        guard hcaLayer >= 0, hcaLayer < layers.count, rows > 0 else { return }
        var enc = enc
        func mark(_ name: String) { if let e = stage?(name) { enc = e } }
        let ls = layers[hcaLayer]
        let ratio = compressRatio(forHcaLayer: hcaLayer, physicalLayer: physicalLayer)
        let activeInvFreq = (ratio == 0) ? invFreqSWABuf : invFreqBuf
        let activeMscale = (ratio == 0) ? swaRopeMscale : ropeMscale

        mark("hca.q_prep")
        let packedIdxDim = UInt32(indexDim) | (hcaConfig.usePerHeadQNorm ? 0 : 0x8000_0000)
        var qP = QPrepParams(
            T: UInt32(rows),
            pos0: UInt32(pos0),
            qHeads: UInt32(qHeads),
            headDim: UInt32(headDim),
            nopeDim: UInt32(nopeDim),
            ropeDim: UInt32(ropeDim),
            qUpStride: UInt32(qUpStride),
            indexDim: packedIdxDim,
            rmsEps: geometry.rmsEps,
            mscale: activeMscale
        )
        enc.setComputePipelineState(psoQPrep)
        qUpGateScratch.bind(enc, index: 0)
        activeInvFreq.bind(enc, index: 1)
        enc.setBytes(&qP, length: MemoryLayout<QPrepParams>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (qHeads + 7) / 8, height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let maxTotalComp = ratio > 0 ? ((pos0 + rows) / ratio) : 0
        let useLearnedList = learnedIndexerAllocated && ratio > 0
        let useSparseLsa = !useLearnedList
            && lsaAllocated
            && ratio == compressRatio
            && maxTotalComp > compBudget
            && hcaW.lsaWQIdx != nil
            && hcaW.lsaWKIdx != nil
            && ls.pooledKeys != nil
        if useSparseLsa {
            mark("hca.lsa_select")
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            encodeLSASelection(enc, ls: ls, wqIdx: hcaW.lsaWQIdx!, qPrepParams: &qP, pos0: pos0, rows: rows)
        }

        mark("hca.attn")
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        let sinkTensor = hcaW.attnSink ?? zeroSinkBuf
        let blockListMode: UInt32 = useLearnedList ? 2 : (useSparseLsa ? 1 : 0)
        let sinkAndKVMode: UInt32 = (hcaW.attnSink != nil ? 1 : 0) | (kvModeCode << 8)
        var attP = AttnParams(
            T: UInt32(rows),
            pos0: UInt32(pos0),
            qHeads: UInt32(qHeads),
            headDim: UInt32(headDim),
            qUpStride: UInt32(qUpStride),
            compressRatio: UInt32(ratio),
            slidingWindow: UInt32(slidingWindow),
            ringMask: UInt32(ringCap - 1),
            compBudget: UInt32(compBudget),
            listStride: UInt32(listStride),
            useBlockList: blockListMode,
            hasSink: sinkAndKVMode
        )
        let minTotalComp = ratio > 0 ? ((pos0 + 1) / ratio) : 0
        let approxSlots = min((useSparseLsa || useLearnedList) ? compBudget : minTotalComp, minTotalComp)
            + min(pos0 + 1, slidingWindow)
        let useSplit = attnSplits > 1 && rows <= Self.splitMaxRows && approxSlots >= 64
        let nSplit = useSplit ? attnSplits : 1
        let useNAX = psoAttnNAX != nil && headDim == 512 && qHeads % 16 == 0
        let useNAXPrefill = useNAX && !useSplit && rows >= 16 && psoAttnNAXPrefill != nil
        if let naxPrefillPSO = psoAttnNAXPrefill, useNAXPrefill {
            enc.setComputePipelineState(naxPrefillPSO)
        } else if let naxPSO = psoAttnNAX, useNAX {
            enc.setComputePipelineState(naxPSO)
        } else {
            enc.setComputePipelineState(psoAttnMMA)
        }
        qUpGateScratch.bind(enc, index: 0)
        ls.compKV.bind(enc, index: 1)
        ls.swaKV.bind(enc, index: 2)
        (blockListScratch ?? zeroSinkBuf).bind(enc, index: 3)
        (blockCountScratch ?? zeroSinkBuf).bind(enc, index: 4)
        sinkTensor.bind(enc, index: 5)
        (useSplit ? partOScratch : attScratch).bind(enc, index: 6)
        partMLScratch.bind(enc, index: 7)
        enc.setBytes(&attP, length: MemoryLayout<AttnParams>.stride, index: 8)
        let hgPerTG = useNAX ? 32 : 16
        let tgThreads = 256
        let gridSize = useNAXPrefill
            ? MTLSize(width: (qHeads + hgPerTG - 1) / hgPerTG, height: rows, depth: 1)
            : MTLSize(width: rows, height: (qHeads + hgPerTG - 1) / hgPerTG, depth: nSplit)
        enc.dispatchThreadgroups(gridSize,
                                 threadsPerThreadgroup: MTLSize(width: tgThreads, height: 1, depth: 1))
        if useSplit {
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            var nSplitU = UInt32(nSplit)
            enc.setComputePipelineState(psoAttnCombine)
            partOScratch.bind(enc, index: 0)
            partMLScratch.bind(enc, index: 1)
            sinkTensor.bind(enc, index: 2)
            attScratch.bind(enc, index: 3)
            enc.setBytes(&attP, length: MemoryLayout<AttnParams>.stride, index: 4)
            enc.setBytes(&nSplitU, length: 4, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: rows * qHeads, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        mark("hca.vha_invrope")
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        let isRawWoA = (hcaW.woA == nil && hcaW.woARawF16 != nil)
        let skipInterFwht = isRawWoA || (hcaW.woA.map { !$0.containerKind.isRotated } ?? false)
        var vhaP = VhaInvRopeParams(
            T: UInt32(rows),
            pos0: UInt32(pos0),
            qHeads: UInt32(qHeads),
            headDim: UInt32(headDim),
            nopeDim: UInt32(nopeDim),
            ropeDim: UInt32(ropeDim),
            invMscale: activeMscale > 0 ? (1.0 / activeMscale) : 1.0,
            hasVHA: (hcaW.vhaMix != nil ? 1 : 0) | (skipInterFwht ? 0x10000 : 0)
        )
        let useVhaNAX = hcaVhaNAXEnabled
            && rows >= 16
            && (headDim % 128) == 0
            && qHeads <= 64
            && (qHeads % 16) == 0
            && psoVhaInvRopeNAX != nil
        if let vhaNaxPSO = psoVhaInvRopeNAX, useVhaNAX {
            enc.setComputePipelineState(vhaNaxPSO)
        } else {
            enc.setComputePipelineState(psoVhaInvRope)
        }
        attScratch.bind(enc, index: 0)
        (hcaW.vhaMix ?? attScratch).bind(enc, index: 1)
        activeInvFreq.bind(enc, index: 2)
        zVhaScratch.bind(enc, index: 3)
        enc.setBytes(&vhaP, length: MemoryLayout<VhaInvRopeParams>.stride, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: useVhaNAX ? (headDim / 128) : (headDim / 32), height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        mark("hca.grouped_wo_a")
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        encodeGroupedWoA(enc, hcaW: hcaW, zGatedOut: zGatedOut, rows: rows, skipExitRotation: skipExitRotation)
    }
}
