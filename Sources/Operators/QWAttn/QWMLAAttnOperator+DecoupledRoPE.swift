// QWMLAAttnOperator+DecoupledRoPE.swift — Decoupled-RoPE + DSA pipeline, shared
// indexer selection / absorb / proj_uv helpers, and DSA `.qwcache` state snapshot.

import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWQuant
import QWGEMM
import QWKV

extension QWMLAAttnOperator {
    internal static let flashIndexerDecodeEnvEnabled =
        ProcessInfo.processInfo.environment["QW_MLA_FLASHINDEXER_DECODE"] != "0"

    internal struct DSALatentPrepParams {
        var T: UInt32
        var pos0: UInt32
        var qLoraRank: UInt32
        var kvLoraRank: UInt32
        var ropeDim: UInt32
        var idxDim: UInt32
        var latentStride: UInt32
        var kvMode: UInt32
        var rmsEps: Float
        var kNormEps: Float
        var mscale: Float
        var useHadamard: UInt32
        var ropeFlags: UInt32
        var gatedFlags: UInt32
        var qAGateRank: UInt32
        var kvAGateRank: UInt32
        var qAGatingWeight: Float
        var kvAGatingWeight: Float
        var alphaQ: Float
        var alphaKV: Float
        var kPeRingMask: UInt32 = 0
        var kPendRingMask: UInt32 = 0
    }

    internal struct KeyCompressParams {
        var startGroup: UInt32
        var numGroups: UInt32
        var idxDim: UInt32
        var ropeDim: UInt32
        var kpool: UInt32
        var ringMask: UInt32
        var ropeFlags: UInt32
        var rmsEps: Float
        var mscale: Float
        var polarRmsByteOff: UInt32 = 0
    }

    internal struct QRopeIdxPrepParams {
        var T: UInt32
        var pos0: UInt32
        var qHeads: UInt32
        var idxHeads: UInt32
        var ropeDim: UInt32
        var idxDim: UInt32
        var qRopeOffset: UInt32
        var qChannels: UInt32
        var qFullStride: UInt32
        var mscale: Float
        var useHadamard: UInt32
        var ropeFlags: UInt32
    }

    internal struct DSASparseAttnParams {
        var T: UInt32
        var pos0: UInt32
        var qHeads: UInt32
        var headDim: UInt32
        var kvLoraRank: UInt32
        var topK: UInt32
        var windowTokens: UInt32
        var listStride: UInt32
        var kvMode: UInt32
        var ropeDim: UInt32
        var qRopeOffset: UInt32
        var qFullStride: UInt32
        var hasSink: UInt32
        var softmaxScale: Float
        var kPeRingMask: UInt32 = 0
    }

    internal struct VHAGateParams {
        var T: UInt32
        var qHeads: UInt32
        var vHeadDim: UInt32
        var gateStride: UInt32
        var oGateOffset: UInt32
        var hasVHA: UInt32
        var hasOGate: UInt32
    }

    internal struct HeadGateProjParams {
        var T: UInt32
        var hidden: UInt32
        var nGate: UInt32
    }

    internal func stageMRoPEPositions(_ mropePositions: [Int32]?, rows: Int) -> Bool {
        guard mropeLayout != .none1D, let pos = mropePositions, pos.count >= 3 * rows, rows > 0 else {
            return false
        }
        let dst = region.pointer.advanced(by: mropePosScratch.offset)
        pos.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            if let src = raw.baseAddress {
                dst.copyMemory(from: src, byteCount: 3 * rows * MemoryLayout<Int32>.stride)
            }
        }
        return true
    }

    internal func encodeDSALatentPrepAndCluster(_ enc: any MTLComputeCommandEncoder,
                                                ln1: QWTensorValue,
                                                mlaW: LayerWeights,
                                                kv: (k: QWKVLayerView, v: QWKVLayerView),
                                                fullAttnLayer: Int,
                                                pos0: Int,
                                                rows: Int,
                                                mropePositions: [Int32]? = nil) {
        guard fullAttnLayer >= 0, fullAttnLayer < layers.count, rows > 0 else { return }
        let ls = layers[fullAttnLayer]
        let stagePolarKPe = mzfMode.usesPolarSidecars && ls.kPePolarScaleByteOff > 0
        let stagePolarIdx = mzfMode.usesPolarSidecars && ls.pooledPolarRmsByteOff > 0 && !ls.hasKeyCompressor
        let stagePolar = stagePolarKPe || stagePolarIdx
        let kPe = stagePolarKPe ? mzfScratch.stageKPe : (ls.kPeCache ?? mlaLatentScratch)
        let pooledDst = stagePolarIdx ? mzfScratch.stageKIdx : ls.pooledKeys
        let hasMRoPE = stageMRoPEPositions(mropePositions, rows: rows)
        var dsaP = buildDSALatentPrepParams(
            mlaW: mlaW, state: ls, kvMode: kv.k.mode, pos0: pos0, rows: rows, hasMRoPE: hasMRoPE
        )
        if stagePolar { dsaP.ropeFlags |= 32 }
        let qAW = mlaW.qAGatedNorm?.weight ?? mlaW.qANormW
        let kvAW = mlaW.kvAGatedNorm?.weight ?? mlaW.kvANormW
        let tgHBytes = ((max(512, max(qLoraRank, kvLoraRank)) * 2 + 15) & ~15)

        let lsInvFreq = (ls.invFreqIndex == 1 ? (swaInvFreqBuf ?? invFreqBuf) : invFreqBuf)
        guard let psoDSALatentPrep else { return }
        enc.setComputePipelineState(psoDSALatentPrep)
        mlaLatentScratch.bind(enc, index: 0)
        qAW.bind(enc, index: 1)
        kvAW.bind(enc, index: 2)
        mlaW.kNormW.bind(enc, index: 3)
        mlaW.kNormB.bind(enc, index: 4)
        lsInvFreq.bind(enc, index: 5)
        qResidScratch.bind(enc, index: 6)
        kv.k.pool.bindTo(enc, index: 7)
        kv.v.pool.bindTo(enc, index: 8)
        kv.k.table.bind(enc, index: 9)
        kv.v.table.bind(enc, index: 10)
        kPe.bind(enc, index: 11)
        pooledDst.bind(enc, index: 12)
        enc.setBytes(&dsaP, length: MemoryLayout<DSALatentPrepParams>.stride, index: 13)
        mropePosScratch.bind(enc, index: 14)
        ropeAxisMapBuf.bind(enc, index: 15)
        (mlaW.qAGatedNorm?.gateUp ?? qAW).bind(enc, index: 16)
        (mlaW.qAGatedNorm?.gateDown ?? qAW).bind(enc, index: 17)
        (mlaW.kvAGatedNorm?.gateUp ?? kvAW).bind(enc, index: 18)
        (mlaW.kvAGatedNorm?.gateDown ?? kvAW).bind(enc, index: 19)
        ls.kPending.bind(enc, index: 20)
        (ls.mropePosPending ?? mropePosScratch).bind(enc, index: 21)
        enc.setThreadgroupMemoryLength(tgHBytes, index: 0)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        if stagePolar {
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            encodeMZFPackSidecars(enc, ls: ls, stageRowOffset: 0, pos0: pos0, rows: rows)
        }
        if mzfMode.usesFMSA2, ls.multipoleState != nil {
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            encodeMZFUpdateMultipoles(enc, ls: ls, kv: kv, completedTokens: pos0 + rows)
        }

        if ls.hasKeyCompressor, let compW = mlaW.keyCompressor, let psoComp = psoCompressKeysGated,
           let mpPend = ls.mropePosPending {
            let kp = max(1, compW.kpool)
            let startG = pos0 / kp
            let endG = (pos0 + rows) / kp
            if endG > startG {
                QWCoarsePoolIndex.barrierIfConcurrent(enc)
                var cp = KeyCompressParams(
                    startGroup: UInt32(startG), numGroups: UInt32(endG - startG),
                    idxDim: UInt32(idxDim), ropeDim: UInt32(ropeDim), kpool: UInt32(kp),
                    ringMask: UInt32(ringCap - 1), ropeFlags: hasMRoPE ? 2 : 0,
                    rmsEps: compW.rmsEps, mscale: ropeMscale,
                    polarRmsByteOff: UInt32(ls.pooledPolarRmsByteOff)
                )
                enc.setComputePipelineState(psoComp)
                ls.kPending.bind(enc, index: 0)
                mpPend.bind(enc, index: 1)
                compW.valueProj.bind(enc, index: 2)
                compW.gateProj.bind(enc, index: 3)
                compW.posBias.bind(enc, index: 4)
                compW.normW.bind(enc, index: 5)
                lsInvFreq.bind(enc, index: 6)
                ropeAxisMapBuf.bind(enc, index: 7)
                ls.pooledKeys.bind(enc, index: 8)
                enc.setBytes(&cp, length: MemoryLayout<KeyCompressParams>.stride, index: 9)
                enc.dispatchThreadgroups(MTLSize(width: endG - startG, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: min(128, max(32, idxDim)), height: 1, depth: 1))
            }
        }

        let effDense = isLayerDenseOnly(mlaW, state: ls)
        if !effDense, idxHeads > 0, idxDim > 0, let psoGateWeightsProj {
            var gwP = LatentPrepParams(
                T: UInt32(rows),
                pos0: UInt32(pos0),
                hidden: UInt32(geometry.hidden),
                qLoraRank: UInt32(qLoraRank),
                kvLoraRank: UInt32(kvLoraRank),
                idxDim: UInt32(idxDim),
                idxHeads: UInt32(idxHeads),
                ringMask: UInt32(ringCap - 1),
                rmsEps: geometry.rmsEps,
                kNormEps: 1e-6,
                kvMode: Self.kvModeCode(kv.k.mode) | 0x100
            )
            enc.setComputePipelineState(psoGateWeightsProj)
            ln1.bind(enc, index: 0)
            mlaW.wGateWeights.bind(enc, index: 1)
            ls.gatePending.bind(enc, index: 2)
            idxWeightsScratch.bind(enc, index: 3)
            enc.setBytes(&gwP, length: MemoryLayout<LatentPrepParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (idxHeads + 7) / 8, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            updateCoarseClusters(enc, ls: ls, fullAttnLayer: fullAttnLayer, pos0: pos0, rows: rows)
        }
    }

    internal func encodeIndexerSelection(_ enc: any MTLComputeCommandEncoder,
                                         ls: LayerState,
                                         pos0: Int,
                                         rows: Int,
                                         probeClusters: Int,
                                         windowBlocks: Int,
                                         qFullOverride: QWTensorValue? = nil,
                                         idxWeightsOverride: QWTensorValue? = nil,
                                         activeIdxHeads: Int? = nil,
                                         activeQChannels: Int? = nil) {
        let tg256 = MTLSize(width: 256, height: 1, depth: 1)
        let selQFull = qFullOverride ?? mlaQFullScratch
        let selIdxW = idxWeightsOverride ?? idxWeightsScratch
        let effIdxHeads = activeIdxHeads ?? idxHeads
        let effQChannels = activeQChannels ?? qChannels
        let effQFullStride = effQChannels + effIdxHeads * idxDim
        let effSplit = (effIdxHeads == 8 || effIdxHeads == 16 || effIdxHeads == 32 || effIdxHeads == 64) ? psoIndexerSplit : nil
        let expandFlag: UInt32 = ls.hasKeyCompressor ? 0x2000 : 0
        let packedIdxHeads: UInt32 = (poolShift == 2 && windowBlocks == 0 && expandFlag == 0)
            ? UInt32(effIdxHeads)
            : (UInt32(effIdxHeads & 0xFF) | 0x1000 | expandFlag | (UInt32(poolShift & 0xF) << 8) | (UInt32(windowBlocks) << 16))
        var rowStart = isDecoupledDSA ? max(0, (topKPools + windowBlocks) - pos0) : 0
        while rowStart < rows {
            let batchRows = min(selectBatchRows, rows - rowStart)
            let qFullSub = selQFull.slice(byteOffset: rowStart * effQFullStride * 2,
                                          count: batchRows * effQFullStride, dtype: .f16)
            let idxWSub = selIdxW.slice(byteOffset: rowStart * effIdxHeads * 4,
                                        count: batchRows * effIdxHeads, dtype: .f32)
            let listSub = blockListScratch.slice(byteOffset: rowStart * listStride * 4,
                                                 count: batchRows * listStride, dtype: .i32)
            let countSub = blockCountScratch.slice(byteOffset: rowStart * 4,
                                                   count: batchRows, dtype: .i32)
            if emeansCoarseEnabled,
               !ls.hasKeyCompressor,
               let coarsePipeline,
               let csr = ls.coarseCSR {
                let budgetPools = ls.hasKeyCompressor ? max(0, (topKPools >> poolShift) - 1) : topKPools
                let bg = QWCoarsePoolIndex.batchGeometry(
                    pos0: pos0 + rowStart, units: batchRows, budgetBlocks: budgetPools,
                    windowBlocks: windowBlocks, hasSink: false, writeCount: true,
                    probeClusters: probeClusters, poolShift: poolShift)
                let coarseSpec = coarseRooflineSpec(
                    effIdxHeads: effIdxHeads, expandGroups: ls.hasKeyCompressor,
                    usesZonoCone: false, probeClusters: probeClusters,
                    candCap: coarsePipeline.scratch.candCap
                )
                let useCoarse = QWIndexerCoarseRoofline.shouldUseCoarseEmeans(
                    activePools: bg.middleEnd, spec: coarseSpec, rows: rows
                )
                if bg.shouldPrune && useCoarse {
                    coarsePipeline.ensureClustersUpToDate(
                        enc, pooledKeys: ls.pooledKeys, csr: csr,
                        layerIndex: ls.fullAttentionIndex, targetMacros: bg.numMacros,
                        indexDim: idxDim, polarRmsByteOff: ls.pooledPolarRmsByteOff, postBarrier: true)
                    var ePrm = QWCoarsePoolIndex.SelectParams(
                        T: batchRows, pos0: pos0 + rowStart, indexDim: idxDim,
                        budgetBlocks: budgetPools, windowBlocks: windowBlocks, hasSink: false,
                        writeCount: true, listStride: listStride, rowStep: 1, maxRow: batchRows,
                        clusterStride: coarsePipeline.scratch.clusterStride, probeClusters: probeClusters,
                        candCap: coarsePipeline.scratch.candCap, qChannels: effQChannels, idxHeads: effIdxHeads,
                        poolShift: poolShift, polarRmsByteOff: ls.pooledPolarRmsByteOff)
                    coarsePipeline.encodeSelection(
                        enc, query: qFullSub, idxWeights: idxWSub, pooledKeys: ls.pooledKeys,
                        csr: csr, blockList: listSub, blockCount: countSub, params: &ePrm,
                        batchUnits: batchRows, numClusters: bg.numClusters,
                        middleEnd: bg.middleEnd, shouldPrune: true, postBarrier: true)
                    rowStart += batchRows
                    continue
                }
            }

            let maxPools = (pos0 + rowStart + batchRows) >> poolShift
            let budgetPools = ls.hasKeyCompressor ? max(0, (topKPools >> poolShift) - 1) : topKPools
            if maxPools > budgetPools + windowBlocks {
                var idxP = IndexerParams(
                    T: UInt32(batchRows),
                    pos0: UInt32(pos0 + rowStart),
                    qChannels: UInt32(effQChannels),
                    idxHeads: packedIdxHeads,
                    idxDim: UInt32(idxDim),
                    topKPools: UInt32(topKPools),
                    listStride: UInt32(listStride),
                    scoreStride: UInt32(maxBlocks)
                )
                qFullSub.bind(enc, index: 0)
                idxWSub.bind(enc, index: 1)
                ls.pooledKeys.bind(enc, index: 2)
                scoreScratch.bind(enc, index: 3)
                listSub.bind(enc, index: 4)
                countSub.bind(enc, index: 5)
                enc.setBytes(&idxP, length: MemoryLayout<IndexerParams>.stride, index: 6)
                if let split = effSplit {
                    let midPools = ls.hasKeyCompressor
                        ? ((pos0 + rowStart + batchRows - 1) >> poolShift)
                        : (maxPools - windowBlocks)
                    enc.setComputePipelineState(split.score)
                    enc.dispatchThreadgroups(MTLSize(width: (midPools + 63) / 64, height: batchRows, depth: 1),
                                             threadsPerThreadgroup: tg256)
                    QWCoarsePoolIndex.barrierIfConcurrent(enc)
                    let minRowMid = ls.hasKeyCompressor
                        ? ((pos0 + rowStart) >> poolShift)
                        : (((pos0 + rowStart + 1) >> poolShift) - windowBlocks)
                    encodeFlatTopKSelect(enc, selectPSO: split.select, idxP: &idxP, listSub: listSub, countSub: countSub,
                                         batchRows: batchRows, minMidPools: minRowMid, budgetPools: budgetPools, alwaysBarrier: false)
                } else {
                    guard let psoIndexerScoreSelect else { return }
                    enc.setComputePipelineState(psoIndexerScoreSelect)
                    enc.dispatchThreadgroups(MTLSize(width: batchRows, height: 1, depth: 1), threadsPerThreadgroup: tg256)
                }
                QWCoarsePoolIndex.barrierIfConcurrent(enc)
            } else if !isDecoupledDSA {
                var idxP = IndexerParams(
                    T: UInt32(batchRows),
                    pos0: UInt32(pos0 + rowStart),
                    qChannels: UInt32(effQChannels),
                    idxHeads: packedIdxHeads,
                    idxDim: UInt32(idxDim),
                    topKPools: UInt32(topKPools),
                    listStride: UInt32(listStride),
                    scoreStride: UInt32(maxBlocks)
                )
                qFullSub.bind(enc, index: 0)
                idxWSub.bind(enc, index: 1)
                ls.pooledKeys.bind(enc, index: 2)
                scoreScratch.bind(enc, index: 3)
                listSub.bind(enc, index: 4)
                countSub.bind(enc, index: 5)
                enc.setBytes(&idxP, length: MemoryLayout<IndexerParams>.stride, index: 6)
                guard let selPSO = effSplit?.select ?? psoIndexerScoreSelect else { return }
                enc.setComputePipelineState(selPSO)
                enc.dispatchThreadgroups(MTLSize(width: batchRows, height: 1, depth: 1), threadsPerThreadgroup: tg256)
                QWCoarsePoolIndex.barrierIfConcurrent(enc)
            }
            rowStart += batchRows
        }
    }

    internal func encodeDSAScoreSelectAbsorbAttendAndProjUV(_ enc: any MTLComputeCommandEncoder,
                                                            mlaW: LayerWeights,
                                                            kv: (k: QWKVLayerView, v: QWKVLayerView),
                                                            attOut: QWTensorValue,
                                                            fullAttnLayer: Int,
                                                            pos0: Int,
                                                            rows: Int,
                                                            ln1: QWTensorValue? = nil,
                                                            mropePositions: [Int32]? = nil,
                                                            externalGatePrecomputed: Bool = false,
                                                            stage: ((String) -> (any MTLComputeCommandEncoder)?)? = nil) {
        guard fullAttnLayer >= 0, fullAttnLayer < layers.count, rows > 0 else { return }
        var enc = enc
        func mark(_ name: String) { if let e = stage?(name) { enc = e } }
        let ls = layers[fullAttnLayer]
        let lsQHeads = effectiveQHeads(for: mlaW, state: ls)
        let lsQRopeOffset = lsQHeads * nopeDim
        let lsWin = ls.isSliding ? ls.slidingWindow : windowTokens
        let lsInvFreq = (ls.invFreqIndex == 1 ? (swaInvFreqBuf ?? invFreqBuf) : invFreqBuf)
        let lsKPeRingMask = UInt32(ls.kPeRingCap > 0 ? (ls.kPeRingCap - 1) : 0)
        let kPe = ls.kPeCache ?? mlaLatentScratch
        let hasMRoPE = stageMRoPEPositions(mropePositions, rows: rows)
        let ropeFlags: UInt32 = (ropeInterleave ? 1 : 0) | (hasMRoPE ? 2 : 0) | (ls.hasKeyCompressor ? 8 : 0)
        let effDense = isLayerDenseOnly(mlaW, state: ls)
        let inheritedMTPRow: Int? = (effDense && rows == 1 && pos0 + 1 > topKPools + lsWin)
            ? inheritedMTPBlockListRow(forPos: pos0, fullAttnLayer: fullAttnLayer)
            : nil
        let effIdxHeads = effDense ? 0 : idxHeads
        let effIdxDim = effDense ? 0 : idxDim
        let effTopK = (effDense && inheritedMTPRow == nil) ? 0 : topKPools
        let effectiveKeys = ls.isSliding
            ? min(pos0 + rows, lsWin)
            : (effTopK > 0 ? min(pos0 + rows, effTopK + lsWin) : (pos0 + rows))
        let lsSplits = ls.isSliding
            ? min(attnSplits, max(4, (effectiveKeys + 31) / 32))
            : attnSplits
        let callQChannels = qChannels(for: mlaW, state: ls)
        let callQFullStride = qFullStride(for: mlaW, state: ls)
        let effOGateInQKV = oGateInQKV || mlaW.oGateInQKV
        let callLatStride = latentStride(for: mlaW, state: ls)

        // 0. In-place RoPE (GPT-J or NeoX; 1D or 3D MRoPE) on q_rope + optional NeoX/trailing/H_128 on q_idx.
        mark("mla.q_rope_idx")
        var qrP = QRopeIdxPrepParams(
            T: UInt32(rows),
            pos0: UInt32(pos0),
            qHeads: UInt32(lsQHeads),
            idxHeads: UInt32(effIdxHeads),
            ropeDim: UInt32(ropeDim),
            idxDim: UInt32(effIdxDim),
            qRopeOffset: UInt32(lsQRopeOffset),
            qChannels: UInt32(callQChannels),
            qFullStride: UInt32(callQFullStride),
            mscale: ropeMscale,
            useHadamard: (useFastHadamard || ls.pooledPolarRmsByteOff > 0) ? 1 : 0,
            ropeFlags: ropeFlags
        )
        guard let psoQRopeIdxPrep else { return }
        enc.setComputePipelineState(psoQRopeIdxPrep)
        mlaQFullScratch.bind(enc, index: 0)
        lsInvFreq.bind(enc, index: 1)
        enc.setBytes(&qrP, length: MemoryLayout<QRopeIdxPrepParams>.stride, index: 2)
        mropePosScratch.bind(enc, index: 3)
        ropeAxisMapBuf.bind(enc, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: lsQHeads + effIdxHeads, height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        QWCoarsePoolIndex.barrierIfConcurrent(enc)

        let extGateMode = !effOGateInQKV && (
            outputGateMode == .headWiseFromHidden
            || outputGateMode == .elementWiseFromHidden
            || mlaW.oGateProj != nil
            || mlaW.oGateF16 != nil
        )
        let extGateCols = outputGateMode == .headWiseFromHidden ? lsQHeads : (lsQHeads * vHeadDim)
        if !externalGatePrecomputed, extGateMode, let ln1 {
            if let gateProj = mlaW.oGateProj {
                let gateOut = oGateScratch.slice(byteOffset: 0, count: rows * extGateCols, dtype: .f16)
                try? encodeMLAWeightViewH16(enc, x: ln1, weight: gateProj, y16: gateOut, rows: rows)
            } else if let gateF16 = mlaW.oGateF16 {
                var hgP = HeadGateProjParams(
                    T: UInt32(rows),
                    hidden: UInt32(geometry.hidden),
                    nGate: UInt32(extGateCols)
                )
                enc.setComputePipelineState(psoHeadGateProj)
                ln1.bind(enc, index: 0)
                gateF16.bind(enc, index: 1)
                oGateScratch.bind(enc, index: 2)
                enc.setBytes(&hgP, length: MemoryLayout<HeadGateProjParams>.stride, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: extGateCols, height: rows, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }

        // 1. Exact dense bypass at seqLen <= topK + windowTokens (or O(1)-SRAM dense stream when effDense).
        mark("mla.score_select")
        if !effDense, pos0 + rows > effTopK + lsWin {
            let allowFlashDecode = Self.flashIndexerDecodeEnvEnabled
            let useFlashIndexer = flashIndexerEnabled
                && (rows >= 16 || allowFlashDecode)
                && effIdxHeads > Self.flashIndexerSelHeads
                && effIdxHeads <= 64
                && geometry.hidden > 0
            if useFlashIndexer,
               let gateW = mlaW.flashGateW,
               let bias = mlaW.flashBias,
               let ln1,
               let psoFlashIndexerSelectHeads {
                enc.useResource(gateW.region.buffer, usage: .read)
                enc.useResource(bias.region.buffer, usage: .read)
                var fiP = FlashIndexerParams(
                    T: UInt32(rows),
                    hidden: UInt32(geometry.hidden),
                    fullIdxHeads: UInt32(effIdxHeads),
                    selHeads: UInt32(Self.flashIndexerSelHeads),
                    idxDim: UInt32(effIdxDim),
                    qChannels: UInt32(callQChannels),
                    qFullStride: UInt32(callQFullStride)
                )
                enc.setComputePipelineState(psoFlashIndexerSelectHeads)
                ln1.bind(enc, index: 0)
                gateW.bind(enc, index: 1)
                bias.bind(enc, index: 2)
                idxWeightsScratch.bind(enc, index: 3)
                mlaQFullScratch.bind(enc, index: 4)
                flashQSelScratch.bind(enc, index: 5)
                flashWSelScratch.bind(enc, index: 6)
                enc.setBytes(&fiP, length: MemoryLayout<FlashIndexerParams>.stride, index: 7)
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                    pipeline: psoFlashIndexerSelectHeads
                )
                QWCoarsePoolIndex.barrierIfConcurrent(enc)
                if !encodeMZFIndexerSelection(
                    enc, ls: ls, fullAttnLayer: fullAttnLayer, pos0: pos0, rows: rows,
                    windowBlocks: windowTokens, effIdxHeads: Self.flashIndexerSelHeads, effQChannels: 0,
                    qFullOverride: flashQSelScratch, idxWeightsOverride: flashWSelScratch
                ) {
                    encodeIndexerSelection(enc, ls: ls, pos0: pos0, rows: rows,
                                           probeClusters: Self.dsaEmeansProbeClusters,
                                           windowBlocks: windowTokens,
                                           qFullOverride: flashQSelScratch,
                                           idxWeightsOverride: flashWSelScratch,
                                           activeIdxHeads: Self.flashIndexerSelHeads,
                                           activeQChannels: 0)
                }
            } else if !encodeMZFIndexerSelection(
                enc, ls: ls, fullAttnLayer: fullAttnLayer, pos0: pos0, rows: rows, windowBlocks: windowTokens,
                effIdxHeads: effIdxHeads, effQChannels: callQChannels
            ) {
                encodeIndexerSelection(enc, ls: ls, pos0: pos0, rows: rows,
                                       probeClusters: Self.dsaEmeansProbeClusters,
                                       windowBlocks: windowTokens,
                                       activeIdxHeads: effIdxHeads,
                                       activeQChannels: callQChannels)
            }
            lastIndexedSelectionPos0 = pos0
            lastIndexedSelectionRows = rows
            lastIndexedSelectionMinPos = topKPools + windowTokens
        } else if !effDense {
            lastIndexedSelectionPos0 = 0
            lastIndexedSelectionRows = 0
            lastIndexedSelectionMinPos = 0
        }

        // 2. Absorb W_{UK, h} into q_nope -> qAbs [rows, qHeads, kvLoraRank]
        let baseInc = Self.kvBIncumbentCode(for: mlaW.kvBProj.containerKind)
        let hasInlineOrFlagGate = mlaW.hasOGate
            || outputGateMode == .elementWiseFromQLora
            || (geometry.mlaConfig == nil && geometry.attnOutputGate)
        let hasAnyOGate = effOGateInQKV || extGateMode || hasInlineOrFlagGate
        let needsPostEpilogue = (mlaW.vhaMix != nil) || hasAnyOGate
        var absP = AbsorbParams(
            T: UInt32(rows),
            qHeads: UInt32(lsQHeads),
            nopeDim: UInt32(nopeDim),
            vHeadDim: UInt32(vHeadDim),
            kvLoraRank: UInt32(kvLoraRank),
            qFullStride: UInt32(callQFullStride),
            bits: UInt32(mlaW.kvBProj.bits),
            group: UInt32(mlaW.kvBProj.groupSize),
            isIncumbent: baseInc | (needsPostEpilogue ? 0x10000 : 0)
        )
        let mTiles = (rows + 7) / 8
        mark("mla.absorb_q")
        encodeAbsorbQ(enc, kvBProj: mlaW.kvBProj, absP: &absP, rows: rows, mTiles: mTiles)

        // 3. Decoupled-RoPE DSA or dense-stream attention (c_KV + k_pe + attn_sink) -> uLat
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        let sinkTensor = mlaW.attnSink ?? zeroSinkBuf
        let maxSeq = pos0 + rows
        let fmsaActive = mzfMode.usesFMSA2 && !effDense && ls.multipoleState != nil
            && effTopK > 0 && maxSeq > effTopK + lsWin && (maxSeq >> 8) > 0
        let nearMLRelOff = fmsaActive ? (mzfScratch.nearML.offset - uLatScratch.offset) : 0
        var attnP = DSASparseAttnParams(
            T: UInt32(rows),
            pos0: UInt32(pos0),
            qHeads: UInt32(lsQHeads),
            headDim: UInt32(nopeDim + ropeDim),
            kvLoraRank: UInt32(kvLoraRank),
            topK: UInt32(effTopK),
            windowTokens: UInt32(lsWin),
            listStride: UInt32(listStride),
            kvMode: Self.kvModeCode(kv.k.mode),
            ropeDim: UInt32(ropeDim) | UInt32(nearMLRelOff),
            qRopeOffset: UInt32(lsQRopeOffset),
            qFullStride: UInt32(callQFullStride),
            hasSink: (mlaW.attnSink != nil ? UInt32(1) : UInt32(0)) | UInt32(ls.kPePolarScaleByteOff),
            softmaxScale: effectiveSoftmaxScale(for: mlaW),
            kPeRingMask: lsKPeRingMask
        )
        mark("mla.sparse_attn")
        let supportsNAXRopeDim = (ropeDim == 0 || ropeDim == 32 || ropeDim == 64 || ropeDim == 128)
        let supportsMMARopeDim = supportsNAXRopeDim
        let dsaNaxH16PSO = psoDSASparseAttnNAX?.forMode(attnP.kvMode)
        let naxAvail = (dsaNaxH16PSO != nil) && supportsNAXRopeDim
        let dsaMMA256Ok = supportsMMARopeDim
            && (psoDSASparseAttnMMA?.effectiveMaxThreadsPerThreadgroup ?? 0) >= 256
        let useMMA = sparseAttnMMAEnabled && attnP.kvMode <= 2 && rows >= 16
            && kvLoraRank == 512 && lsQHeads % 16 == 0
            && (naxAvail || dsaMMA256Ok)
        let rawSplit = (sparseAttnMMAEnabled && !useMMA && attnP.kvMode <= 2 && rows <= Self.splitMaxRows
            && lsQHeads % 16 == 0 && kvLoraRank == 512 && supportsNAXRopeDim)
            ? psoDSASparseAttnSplit : nil
        let rawSplitAttend = rawSplit.map { (ls.kPePolarScaleByteOff > 0 ? $0.attendPolar : nil) ?? $0.attend.forMode(attnP.kvMode) }
        let splitAttendOk = rawSplit.map { sp in
            (rawSplitAttend?.effectiveMaxThreadsPerThreadgroup ?? 0) >= sp.attendThreads
        } ?? false
        let split = splitAttendOk ? rawSplit : nil
        let splitAttendPSO = splitAttendOk ? rawSplitAttend : nil
        let allowShared = dsaSharedMode != "0" && dsaSharedMode != "h16"
        let useH64 = (split == nil) && useMMA && naxAvail && allowShared && dsaSharedMode != "h32"
            && lsQHeads % 64 == 0 && (psoDSASparseAttnNAXH64?.effectiveMaxThreadsPerThreadgroup ?? 0) >= 512
        let useH32 = (split == nil) && useMMA && naxAvail && allowShared && !useH64
            && lsQHeads % 32 == 0 && (psoDSASparseAttnNAXH32?.effectiveMaxThreadsPerThreadgroup ?? 0) >= 256
        let dsaNaxPSO = useH64 ? psoDSASparseAttnNAXH64 : (useH32 ? psoDSASparseAttnNAXH32 : dsaNaxH16PSO)
        let dsaFallbackPSO = useMMA ? (naxAvail ? dsaNaxPSO : psoDSASparseAttnMMA) : psoDSASparseAttn
        guard let activeAttnPSO = splitAttendPSO ?? dsaFallbackPSO else { return }
        enc.setComputePipelineState(activeAttnPSO)
        let activeBlockList: QWTensorValue = if let inheritedMTPRow {
            blockListScratch.slice(byteOffset: inheritedMTPRow * listStride * 4, count: listStride, dtype: .i32)
        } else {
            blockListScratch
        }
        qAbsScratch.bind(enc, index: 0)
        kv.k.pool.bindTo(enc, index: 1)
        kv.v.pool.bindTo(enc, index: 2)
        kv.k.table.bind(enc, index: 3)
        kv.v.table.bind(enc, index: 4)
        activeBlockList.bind(enc, index: 5)
        (split != nil ? partOScratch : uLatScratch).bind(enc, index: 6)
        enc.setBytes(&attnP, length: MemoryLayout<DSASparseAttnParams>.stride, index: 7)
        if let split, let splitAttend = splitAttendPSO {
            partMLScratch.bind(enc, index: 8)
            mlaQFullScratch.bind(enc, index: 9)
            kPe.bind(enc, index: 10)
            sinkTensor.bind(enc, index: 11)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: rows, height: lsQHeads / 16, depth: lsSplits),
                threadsPerThreadgroup: MTLSize(
                    width: splitAttend.clampedPowerOfTwoThreads(split.attendThreads, unit: split.attendThreads),
                    height: 1, depth: 1
                ),
                pipeline: splitAttend
            )
            var nSplitU = UInt32(lsSplits)
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            enc.setComputePipelineState(split.combine)
            partOScratch.bind(enc, index: 0)
            partMLScratch.bind(enc, index: 1)
            uLatScratch.bind(enc, index: 2)
            enc.setBytes(&attnP, length: MemoryLayout<DSASparseAttnParams>.stride, index: 3)
            enc.setBytes(&nSplitU, length: 4, index: 4)
            sinkTensor.bind(enc, index: 5)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: rows * lsQHeads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                pipeline: split.combine
            )
        } else if useMMA {
            mlaQFullScratch.bind(enc, index: 8)
            kPe.bind(enc, index: 9)
            sinkTensor.bind(enc, index: 10)
            if useH64 {
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: rows, height: lsQHeads / 64, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1),
                    pipeline: activeAttnPSO
                )
            } else if useH32 {
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: rows, height: lsQHeads / 32, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                    pipeline: activeAttnPSO
                )
            } else if naxAvail {
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: rows, height: lsQHeads / 16, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                    pipeline: activeAttnPSO
                )
            } else {
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: rows, height: lsQHeads / 16, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                    pipeline: activeAttnPSO
                )
            }
        } else {
            mlaQFullScratch.bind(enc, index: 8)
            kPe.bind(enc, index: 9)
            sinkTensor.bind(enc, index: 10)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: lsQHeads * rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                pipeline: activeAttnPSO
            )
        }
        if fmsaActive {
            encodeMZFFMSA2Blend(
                enc, ls: ls, mlaW: mlaW, activeBlockList: activeBlockList,
                qAbs: qAbsScratch, qFull: mlaQFullScratch, nearML: mzfScratch.nearML,
                uLat: uLatScratch, pos0: pos0, rows: rows, lsQHeads: lsQHeads,
                effTopK: effTopK, lsWin: lsWin, callQFullStride: callQFullStride
            )
        }

        // 4. Value up-projection -> yVhaScratch (if VHA/o_gate active) or directly attOut
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        mark("mla.proj_uv")
        let projDst = needsPostEpilogue ? yVhaScratch : attOut
        encodeProjUV(enc, kvBProj: mlaW.kvBProj, dst: projDst, absP: &absP, rows: rows, mTiles: mTiles)

        if needsPostEpilogue {
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            mark("mla.vha_gate")
            let gateCode: UInt32 = switch outputGateMode {
            case .headWiseFromHidden: 2
            case .elementWiseFromHidden, .elementWiseFromQLora: 1
            case .none: hasAnyOGate ? 1 : 0
            }
            let gateSrc: QWTensorValue
            let resolvedGateStride: Int
            let resolvedGateOffset: Int
            if effOGateInQKV {
                gateSrc = mlaLatentScratch
                resolvedGateStride = callLatStride
                resolvedGateOffset = qLoraRank + kvLoraRank + ropeDim + effIdxDim
            } else if extGateMode {
                gateSrc = oGateScratch
                resolvedGateStride = extGateCols
                resolvedGateOffset = 0
            } else {
                gateSrc = mlaQFullScratch
                resolvedGateStride = callQFullStride
                resolvedGateOffset = lsQHeads * (nopeDim + ropeDim)
            }
            var vgP = VHAGateParams(
                T: UInt32(rows),
                qHeads: UInt32(lsQHeads),
                vHeadDim: UInt32(vHeadDim),
                gateStride: UInt32(resolvedGateStride),
                oGateOffset: UInt32(resolvedGateOffset),
                hasVHA: mlaW.vhaMix != nil ? 1 : 0,
                hasOGate: gateCode
            )
            guard let psoVHAGateRot else { return }
            enc.setComputePipelineState(psoVHAGateRot)
            yVhaScratch.bind(enc, index: 0)
            gateSrc.bind(enc, index: 1)
            (mlaW.vhaMix ?? yVhaScratch).bind(enc, index: 2)
            attOut.bind(enc, index: 3)
            enc.setBytes(&vgP, length: MemoryLayout<VHAGateParams>.stride, index: 4)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: vHeadDim / 32, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                pipeline: psoVHAGateRot
            )
        }
    }
}
