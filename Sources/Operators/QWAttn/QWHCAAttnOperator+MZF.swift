// QWHCAAttnOperator+MZF.swift — Multi-TG Stage-2A/2B Top-K, ZonoCone-8 L1 prefill,
// and sublinear 64K-1M e-means learned-indexer dispatch for HCA.

import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL

extension QWHCAAttnOperator {
    public static let hcaFlatScoreCap = 65_536
    public static let learnedEmeansProbeClusters = 544
    public static let learnedEmeansCandCap = 20_480
    internal static let topKMultiTGBatchCap = 8

    internal struct MLAMZFZonoPrepParams {
        var T: UInt32
        var qChannels: UInt32
        var qFullStride: UInt32
        var idxHeads: UInt32
        var idxDim: UInt32
    }

    internal struct MLAIndexerCompatParams {
        var T: UInt32
        var pos0: UInt32
        var qChannels: UInt32
        var idxHeads: UInt32
        var idxDim: UInt32
        var topKPools: UInt32
        var listStride: UInt32
        var scoreStride: UInt32
    }

    internal struct EmeansCandBlkParams {
        var T: UInt32
        var rowOffset: UInt32
        var pos0: UInt32
        var compressRatio: UInt32
        var blockSize: UInt32
        var blkScoreStride: UInt32
        var candCap: UInt32
        var flatContig: UInt32
    }

    /// Dispatches 8-TG Stage-2A/2B Top-K for small-batch decode/verify (`batchRows <= 8`) once item count beats single-TG scan (`>= max(8192, 12 * topK)`).
    internal func encodeHCATopK(
        _ enc: any MTLComputeCommandEncoder,
        scores: QWTensorValue,
        scoreStride: Int,
        candBlocks: QWTensorValue,
        candBlockCount: QWTensorValue,
        outList: QWTensorValue,
        outCount: QWTensorValue,
        batchRows: Int,
        rowOffset: Int,
        pos0: Int,
        ratio: Int,
        outStride: Int,
        topK: Int,
        blockSize: Int,
        mode: UInt32,
        maxItems: Int
    ) {
        let minRowSlots = (mode <= 1) ? ((pos0 + rowOffset) / max(1, ratio) + 1) : maxItems
        let minItems = (mode == 1) ? ((minRowSlots + max(1, blockSize) - 1) / max(1, blockSize)) : minRowSlots
        let canMultiTG = batchRows > 0 && batchRows <= Self.topKMultiTGBatchCap
            && topK > 0 && topK <= 2048
            && minItems >= max(8_192, 12 * topK)
            && maxItems >= minItems
            && psoIdxTopKPart != nil && psoIdxTopKMerge != nil
            && topkPartScoresScratch != nil && topkPartIdxScratch != nil
        if canMultiTG,
           let pPart = psoIdxTopKPart,
           let pMerge = psoIdxTopKMerge,
           let partS = topkPartScoresScratch,
           let partI = topkPartIdxScratch {
            let plen = MemoryLayout<IdxTopKParams>.stride
            let tpg256 = MTLSize(width: 256, height: 1, depth: 1)
            var prm = IdxTopKParams(
                batchRows: UInt32(batchRows),
                rowOffset: UInt32(rowOffset),
                pos0: UInt32(pos0),
                compressRatio: UInt32(ratio),
                scoreStride: UInt32(scoreStride),
                outStride: UInt32(outStride),
                candStride: UInt32(max(1, candStride)),
                topK: UInt32(topK),
                blockSize: UInt32(blockSize),
                mode: mode
            )
            enc.setComputePipelineState(pPart)
            scores.bind(enc, index: 0)
            candBlockCount.bind(enc, index: 1)
            partS.bind(enc, index: 2)
            partI.bind(enc, index: 3)
            enc.setBytes(&prm, length: plen, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 8, height: batchRows, depth: 1), threadsPerThreadgroup: tpg256)
            enc.memoryBarrier(scope: .buffers)

            enc.setComputePipelineState(pMerge)
            partS.bind(enc, index: 0)
            partI.bind(enc, index: 1)
            candBlocks.bind(enc, index: 2)
            outList.bind(enc, index: 3)
            outCount.bind(enc, index: 4)
            enc.setBytes(&prm, length: plen, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: batchRows, height: 1, depth: 1), threadsPerThreadgroup: tpg256)
            return
        }

        guard let psoTopK = psoIdxTopK else { return }
        var kP = IdxTopKParams(
            batchRows: UInt32(batchRows),
            rowOffset: UInt32(rowOffset),
            pos0: UInt32(pos0),
            compressRatio: UInt32(ratio),
            scoreStride: UInt32(scoreStride),
            outStride: UInt32(outStride),
            candStride: UInt32(max(1, candStride)),
            topK: UInt32(topK),
            blockSize: UInt32(blockSize),
            mode: mode
        )
        enc.setComputePipelineState(psoTopK)
        scores.bind(enc, index: 0)
        candBlocks.bind(enc, index: 1)
        candBlockCount.bind(enc, index: 2)
        outList.bind(enc, index: 3)
        outCount.bind(enc, index: 4)
        enc.setBytes(&kP, length: MemoryLayout<IdxTopKParams>.stride, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: batchRows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Encodes ZonoCone-8 query compression across `[0 ..< rows)` when L1 prefill (`rows >= 8`) reaches `>= 8192` compressed slots.
    /// Number of unique KV-source HCA layers that own pooled index buffers in SLC.
    internal var indexedKVSourceLayerCount: Int {
        max(1, layers.reduce(0) { $0 + (($1.isKVSource && $1.pooledKeys != nil) ? 1 : 0) })
    }

    internal func canUseZonoConePrep(rows: Int, maxCompEnd: Int, usePolar: Bool) -> Bool {
        usePolar && rows >= 8 && maxCompEnd >= 12_288
            && hcaConfig.indexHeadDim == 128
            && hcaConfig.indexHeads > 16 && hcaConfig.indexHeads <= 64
            && psoZonoPrep != nil && zonoQScratch != nil && zonoWScratch != nil
    }

    internal func learnedEmeansBatchCap(pos0: Int, rows: Int, ratio: Int, isCandSrc: Bool, blkSz: Int) -> Int {
        guard isCandSrc else { return selectBatchRows }
        let totalScoreWords = idxBatchRows * idxScoreStride
        let maxNumBlocks = max(1, ((pos0 + rows) / max(1, ratio) + blkSz - 1) / blkSz)
        let blkStride = max(64, (maxNumBlocks + 63) & ~63)
        return max(1, min(selectBatchRows, totalScoreWords / max(64, blkStride)))
    }

    internal func encodeZonoConePrepIfBeneficial(
        _ enc: any MTLComputeCommandEncoder,
        idxQ: QWTensorValue,
        idxW: QWTensorValue,
        rows: Int,
        maxCompEnd: Int,
        usePolar: Bool
    ) -> Bool {
        guard canUseZonoConePrep(rows: rows, maxCompEnd: maxCompEnd, usePolar: usePolar),
              let pZonoPrep = psoZonoPrep,
              let zQ = zonoQScratch,
              let zW = zonoWScratch else {
            return false
        }
        var zp = MLAMZFZonoPrepParams(
            T: UInt32(rows),
            qChannels: 0,
            qFullStride: UInt32(hcaConfig.indexHeads * 128),
            idxHeads: UInt32(hcaConfig.indexHeads),
            idxDim: 128
        )
        enc.setComputePipelineState(pZonoPrep)
        idxQ.bind(enc, index: 0)
        idxW.bind(enc, index: 1)
        zQ.bind(enc, index: 2)
        zW.bind(enc, index: 3)
        enc.setBytes(&zp, length: MemoryLayout<MLAMZFZonoPrepParams>.stride, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        return true
    }

    /// Sublinear (> 65,536 slots) learned L1 selection via `.mla` `QWCoarseSelectionPipeline` (+ `isCandSrc` candidate-block extraction).
    internal func encodeSublinearLearnedL1(
        _ enc: any MTLComputeCommandEncoder,
        hcaLayer: Int,
        ratio: Int,
        pos0: Int,
        rows: Int,
        usePolar: Bool,
        hasZono: Bool,
        isCandSrc: Bool,
        blkSz: Int,
        idxQ: QWTensorValue,
        idxW: QWTensorValue,
        indexK: QWTensorValue,
        idxScores: QWTensorValue,
        bList: QWTensorValue,
        bCount: QWTensorValue
    ) -> Bool {
        guard ratio > 0, ratio.nonzeroBitCount == 1,
              let coarse = coarsePipeline,
              coarse.variant == .mla else {
            return false
        }
        let ls = layers[hcaLayer]
        let srcHca = ls.kvSourceHcaLayer
        guard let csr = ls.coarseCSR else { return false }
        let layerShift = ratio.trailingZeroBitCount
        let polarOff = usePolar ? ls.pooledPolarRmsByteOff : 0
        coarse.clampWatermark(layerIndex: srcHca, pos0: pos0, poolShift: layerShift)

        let totalScoreWords = idxBatchRows * idxScoreStride
        let maxNumBlocks = max(1, ((pos0 + rows) / ratio + blkSz - 1) / blkSz)
        let blkStride = isCandSrc ? max(64, (maxNumBlocks + 63) & ~63) : 64
        let eBatchCap = isCandSrc
            ? max(1, min(selectBatchRows, totalScoreWords / max(64, blkStride)))
            : selectBatchRows
        guard !isCandSrc || (eBatchCap >= 1 && blkStride <= totalScoreWords) else {
            return false
        }

        let qRowElems = hcaConfig.indexHeads * hcaConfig.indexHeadDim
        let probe = Self.learnedEmeansProbeClusters
        var r0 = 0
        while r0 < rows {
            if r0 > 0 { QWCoarsePoolIndex.barrierIfConcurrent(enc) }
            let batch = min(eBatchCap, rows - r0)
            let bg = QWCoarsePoolIndex.batchGeometry(
                pos0: pos0 + r0, units: batch, budgetBlocks: hcaConfig.indexTopK,
                windowBlocks: 0, hasSink: false, writeCount: true,
                probeClusters: probe, poolShift: layerShift)
            let shouldPrune = bg.shouldPrune
            if shouldPrune && bg.numMacros > 0 {
                coarse.ensureClustersUpToDate(
                    enc, pooledKeys: indexK, csr: csr, layerIndex: srcHca,
                    targetMacros: bg.numMacros, indexDim: hcaConfig.indexHeadDim,
                    polarRmsByteOff: polarOff, postBarrier: true)
            }
            let qSub = QWTensorValue(
                region: idxQ.region, offset: idxQ.offset + r0 * qRowElems * 2,
                shape: QWTensorShape([batch, qRowElems], .f16))
            let wSub = QWTensorValue(
                region: idxW.region, offset: idxW.offset + r0 * hcaConfig.indexHeads * 4,
                shape: QWTensorShape([batch, hcaConfig.indexHeads], .f32))
            let zQSub: QWTensorValue? = (hasZono && batch >= 8) ? zonoQScratch.map {
                QWTensorValue(region: $0.region, offset: $0.offset + r0 * 8 * 128 * 2,
                              shape: QWTensorShape([batch, 8 * 128], .f16))
            } : nil
            let zWSub: QWTensorValue? = (hasZono && batch >= 8) ? zonoWScratch.map {
                QWTensorValue(region: $0.region, offset: $0.offset + r0 * 8 * 4,
                              shape: QWTensorShape([batch, 8], .f32))
            } : nil
            let listSub = QWTensorValue(
                region: bList.region, offset: bList.offset + r0 * listStride * 4,
                shape: QWTensorShape([batch, listStride], .i32))
            let countSub = QWTensorValue(
                region: bCount.region, offset: bCount.offset + r0 * 4,
                shape: QWTensorShape([batch], .i32))
            var ePrm = QWCoarsePoolIndex.SelectParams(
                T: batch, pos0: pos0 + r0, indexDim: hcaConfig.indexHeadDim,
                budgetBlocks: hcaConfig.indexTopK, windowBlocks: 0,
                hasSink: false, writeCount: true, listStride: listStride,
                rowStep: 1, maxRow: batch, clusterStride: csr.maxClusters,
                probeClusters: shouldPrune ? probe : 0,
                candCap: coarse.scratch.candCap, qChannels: 0,
                idxHeads: hcaConfig.indexHeads, poolShift: layerShift,
                polarRmsByteOff: polarOff)

            if isCandSrc,
               let cb = candBlocksScratch, let cc = candBlockCountScratch,
               let pClear = psoEmeansClearBlk, let pScatter = psoEmeansScatterCandBlk {
                let batchMaxBlocks = max(1, ((pos0 + r0 + batch) / ratio + blkSz - 1) / blkSz)
                var clrP = EmeansCandBlkParams(
                    T: UInt32(batch), rowOffset: UInt32(r0), pos0: UInt32(pos0),
                    compressRatio: UInt32(ratio), blockSize: UInt32(blkSz),
                    blkScoreStride: UInt32(blkStride), candCap: UInt32(coarse.scratch.candCap),
                    flatContig: shouldPrune ? 0 : 1)
                enc.setComputePipelineState(pClear)
                idxScores.bind(enc, index: 0)
                enc.setBytes(&clrP, length: MemoryLayout<EmeansCandBlkParams>.stride, index: 1)
                enc.dispatchThreadgroups(
                    MTLSize(width: (blkStride + 255) / 256, height: batch, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                coarse.encodeSelection(
                    enc, query: qSub, idxWeights: wSub, pooledKeys: indexK, csr: csr,
                    blockList: listSub, blockCount: countSub, params: &ePrm,
                    batchUnits: batch, numClusters: bg.numClusters, middleEnd: bg.middleEnd,
                    shouldPrune: shouldPrune, zonoQ: zQSub, zonoW: zWSub,
                    beforeFinalize: { enc, maxCand, prm in
                        var scP = clrP
                        scP.flatContig = (prm.probeClusters == 0) ? 1 : 0
                        enc.setComputePipelineState(pScatter)
                        coarse.scratch.candState.bind(enc, index: 0)
                        coarse.scratch.candPools.bind(enc, index: 1)
                        coarse.scratch.candU.bind(enc, index: 2)
                        idxScores.bind(enc, index: 3)
                        enc.setBytes(&scP, length: MemoryLayout<EmeansCandBlkParams>.stride, index: 4)
                        enc.dispatchThreadgroups(
                            MTLSize(width: (maxCand + 255) / 256, height: batch, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                )
                enc.memoryBarrier(scope: .buffers)
                encodeHCATopK(
                    enc, scores: idxScores, scoreStride: blkStride,
                    candBlocks: cb, candBlockCount: cc, outList: cb, outCount: cc,
                    batchRows: batch, rowOffset: r0, pos0: pos0, ratio: ratio,
                    outStride: candStride, topK: hcaConfig.candidateTopKBlocks,
                    blockSize: blkSz, mode: 3, maxItems: batchMaxBlocks)
            } else {
                coarse.encodeSelection(
                    enc, query: qSub, idxWeights: wSub, pooledKeys: indexK, csr: csr,
                    blockList: listSub, blockCount: countSub, params: &ePrm,
                    batchUnits: batch, numClusters: bg.numClusters, middleEnd: bg.middleEnd,
                    shouldPrune: shouldPrune, zonoQ: zQSub, zonoW: zWSub)
            }
            r0 += batch
        }
        return true
    }
}
