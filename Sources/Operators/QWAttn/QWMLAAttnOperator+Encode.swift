// QWMLAAttnOperator+Encode.swift — Indexer snapshot/restore and Metal encode passes for MLA.
import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWKV

extension QWMLAAttnOperator {
    internal static func kvBIncumbentCode(for containerKind: QWWeightView.ContainerKind) -> UInt32 {
        switch containerKind {
        case .incumbentHQ4G32: return 1
        case .shvq: return 2
        case .f16: return 3
        case .bf16: return 4
        case .rotatedHQ, .nativeAffine: return 0
        case .w4a8Swiz, .w8a8Swiz, .swar:
            preconditionFailure("QWMLAAttnOperator: kvBProj does not support Tile16/SWAR container (use HQ/SHVQ/FP16)")
        }
    }

    private func supportsKVBLQuant(_ absP: AbsorbParams) -> (supported: Bool, isSub2SHVQ: Bool, isF16: Bool) {
        let inc = absP.isIncumbent & 0xFF
        let isSub2SHVQ = inc == 2 && (absP.bits == 1 || absP.bits == 15)
        let isF16 = (inc == 3)
        let pow2Group = absP.group >= 32 && (absP.group & (absP.group - 1)) == 0 && (kvLoraRank % Int(absP.group) == 0)
        let quantOK = pow2Group && (
            inc == 1
            || (inc == 2 && (isSub2SHVQ || (absP.bits >= 2 && absP.bits <= 4)))
            || (inc == 0 && (absP.bits == 2 || absP.bits == 3 || absP.bits == 4 || absP.bits == 6 || absP.bits == 8))
        )
        return (quantOK, isSub2SHVQ, isF16)
    }

    @discardableResult
    internal func encodeAbsorbQ(_ enc: any MTLComputeCommandEncoder,
                                kvBProj: QWWeightView,
                                absP: inout AbsorbParams,
                                rows: Int,
                                mTiles: Int) -> Bool {
        precondition((absP.isIncumbent & 0xFF) != 4, "QWMLAAttnOperator: kvBProj must be .f16 or quantized (not .bf16)")
        let (quantOK, isSub2SHVQ, isF16) = supportsKVBLQuant(absP)
        let naxProjAvail = hal.caps.isMetal4TensorCapable && sparseAttnMMAEnabled && projNAXEnabled && rows >= 16
        let naxPSO = isSub2SHVQ ? psoAbsorbQNAXSub2 : psoAbsorbQNAX
        let absorbNAX = naxProjAvail && naxPSO != nil
            && kvLoraRank >= 32 && (kvLoraRank % 32 == 0)
            && nopeDim > 0 && (nopeDim % 4 == 0)
            && (isF16 || quantOK)
        let absorbMMA = !absorbNAX && sparseAttnMMAEnabled && rows >= 16 && (isF16 || quantOK)
            && nopeDim >= 32 && (nopeDim % 32 == 0) && kvLoraRank >= 128 && (kvLoraRank % 128 == 0)
        let fallbackPSO: (any MTLComputePipelineState)? = isSub2SHVQ
            ? (psoAbsorbQSub2 ?? (try? hal.pipeline("qwg_mla_absorb_q_sub2")))
            : psoAbsorbQ
        let mmaPSO: (any MTLComputePipelineState)? = isSub2SHVQ
            ? (psoAbsorbQMMASub2 ?? (try? hal.pipeline("qwg_mla_absorb_q_mma_sub2")))
            : psoAbsorbQMMA
        let chosenPSO: (any MTLComputePipelineState)? = (absorbNAX && naxPSO != nil)
            ? naxPSO
            : (absorbMMA ? mmaPSO : fallbackPSO)
        guard let pso = chosenPSO else { return false }
        enc.setComputePipelineState(pso)
        mlaQFullScratch.bind(enc, index: 0)
        kvBProj.blocks.bind(enc, index: 1)
        qAbsScratch.bind(enc, index: 2)
        enc.setBytes(&absP, length: MemoryLayout<AbsorbParams>.stride, index: 3)
        if absorbNAX {
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: (kvLoraRank + 63) / 64, height: (rows + 63) / 64, depth: Int(absP.qHeads)),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                pipeline: pso
            )
        } else if absorbMMA {
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: Int(absP.qHeads), height: (rows + 31) / 32, depth: kvLoraRank / 128),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                pipeline: pso
            )
        } else {
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: Int(absP.qHeads), height: mTiles, depth: 1),
                threadsPerThreadgroup: MTLSize(width: pso.clampedPowerOfTwoThreads(512, unit: 128), height: 1, depth: 1),
                pipeline: pso
            )
        }
        return absorbNAX || absorbMMA
    }

    internal func encodeProjUV(_ enc: any MTLComputeCommandEncoder,
                               kvBProj: QWWeightView,
                               dst: QWTensorValue,
                               absP: inout AbsorbParams,
                               rows: Int,
                               mTiles: Int) {
        precondition((absP.isIncumbent & 0xFF) != 4, "QWMLAAttnOperator: kvBProj must be .f16 or quantized (not .bf16)")
        let (quantOK, isSub2SHVQ, isF16) = supportsKVBLQuant(absP)
        let skipFwht = (absP.isIncumbent & 0x10000) != 0
        let naxProjAvail = hal.caps.isMetal4TensorCapable && sparseAttnMMAEnabled && projNAXEnabled && rows >= 16
        let naxPSO = isSub2SHVQ ? psoProjUVNAXSub2 : psoProjUVNAX
        let projUVNAX = naxProjAvail && naxPSO != nil
            && kvLoraRank >= 32 && (kvLoraRank % 32 == 0)
            && vHeadDim >= 32 && (skipFwht ? (vHeadDim % 4 == 0) : (vHeadDim % 32 == 0))
            && (isF16 || quantOK)
        let projUVMMA = !projUVNAX && sparseAttnMMAEnabled && rows >= 16 && (isF16 || quantOK)
            && kvLoraRank >= 32 && (kvLoraRank % 32 == 0)
            && vHeadDim >= 128 && (vHeadDim % 128) == 0
        let projFallbackPSO: (any MTLComputePipelineState)? = isSub2SHVQ
            ? (psoProjUVSub2 ?? (try? hal.pipeline("qwg_mla_proj_uv_sub2")))
            : psoProjUV
        let projMMAPSO: (any MTLComputePipelineState)? = isSub2SHVQ
            ? (psoProjUVMMASub2 ?? (try? hal.pipeline("qwg_mla_proj_uv_mma_sub2")))
            : psoProjUVMMA
        let chosenProjPSO: (any MTLComputePipelineState)? = (projUVNAX && naxPSO != nil)
            ? naxPSO
            : (projUVMMA ? projMMAPSO : projFallbackPSO)
        guard let projPSO = chosenProjPSO else { return }
        enc.setComputePipelineState(projPSO)
        uLatScratch.bind(enc, index: 0)
        kvBProj.blocks.bind(enc, index: 1)
        dst.bind(enc, index: 2)
        enc.setBytes(&absP, length: MemoryLayout<AbsorbParams>.stride, index: 3)
        if projUVNAX {
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: (vHeadDim + 63) / 64, height: (rows + 63) / 64, depth: Int(absP.qHeads)),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                pipeline: projPSO
            )
        } else if projUVMMA {
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: Int(absP.qHeads), height: (rows + 31) / 32, depth: vHeadDim / 128),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                pipeline: projPSO
            )
        } else {
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: Int(absP.qHeads), height: mTiles, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                pipeline: projPSO
            )
        }
    }

    public func indexerStateBytes(position: Int) -> Int {
        if isDecoupledDSA {
            var total = 0
            for ls in layers {
                if ls.hasIndexer {
                    let pRows = ls.hasKeyCompressor ? (position >> poolShift) : position
                    total += Self.sidecarSnapshotBytes(
                        rows: pRows, fullRowBytes: idxDim * 2, polarScaleRelByteOff: ls.pooledPolarRmsByteOff
                    )
                    if ls.hasKeyCompressor {
                        let kp = 1 << poolShift
                        let openCount = position - (position / kp) * kp
                        total += openCount * (idxDim * 2 + 12)
                    }
                }
                if ls.kPeCache != nil {
                    let peRows = ls.kPeRingCap > 0 ? min(position, ls.kPeRingCap) : position
                    total += Self.sidecarSnapshotBytes(
                        rows: peRows, fullRowBytes: ropeDim * 2, polarScaleRelByteOff: ls.kPePolarScaleByteOff
                    )
                }
            }
            return total
        }
        let rowBytes = idxDim * 2
        var total = 0
        for ls in layers where ls.hasIndexer {
            total += Self.sidecarSnapshotBytes(
                rows: position / 4, fullRowBytes: rowBytes, polarScaleRelByteOff: ls.pooledPolarRmsByteOff
            ) + 2 * (position % 4) * rowBytes
        }
        return total
    }

    public func captureIndexerState(position: Int) -> Data {
        if isDecoupledDSA { return captureDSAIndexerState(position: position) }
        precondition(position >= 0 && position / 4 <= maxBlocks)
        let rowBytes = idxDim * 2
        let pRows = position / 4
        let openStart = pRows * 4
        var out = Data(capacity: indexerStateBytes(position: position))
        let base = region.pointer
        for ls in layers where ls.hasIndexer {
            Self.appendSidecarSnapshot(
                into: &out, basePtr: base, offset: ls.pooledKeys.offset,
                polarScaleRelByteOff: ls.pooledPolarRmsByteOff, rows: pRows, fullRowBytes: rowBytes
            )
            for ring in [ls.kPending, ls.gatePending] {
                for p in openStart..<position {
                    let row = p & (ringCap - 1)
                    out.append(base.advanced(by: ring.offset + row * rowBytes).assumingMemoryBound(to: UInt8.self),
                               count: rowBytes)
                }
            }
        }
        return out
    }

    public func restoreIndexerState(_ data: Data, position: Int) -> Bool {
        if isDecoupledDSA { return restoreDSAIndexerState(data, position: position) }
        guard position >= 0, position / 4 <= maxBlocks,
              data.count == indexerStateBytes(position: position) else { return false }
        let rowBytes = idxDim * 2
        let pRows = position / 4
        let openStart = pRows * 4
        let base = region.pointer
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let srcBase = raw.baseAddress else { return }
            var src = 0
            for ls in layers where ls.hasIndexer {
                Self.restoreSidecarSnapshot(
                    from: srcBase, cursor: &src, basePtr: base, offset: ls.pooledKeys.offset,
                    polarScaleRelByteOff: ls.pooledPolarRmsByteOff, rows: pRows, fullRowBytes: rowBytes
                )
                for ring in [ls.kPending, ls.gatePending] {
                    for p in openStart..<position {
                        let row = p & (ringCap - 1)
                        base.advanced(by: ring.offset + row * rowBytes)
                            .copyMemory(from: srcBase.advanced(by: src), byteCount: rowBytes)
                        src += rowBytes
                    }
                }
            }
        }
        resetCoarseWatermarks()
        return true
    }

    /// Bytes needed to capture live multi-session indexer pools, preserving full `ringCap` open rows and optional MTP layer cursor.
    public func liveSessionStashBytes(trunkPosition: Int, mtpLayerIndex: Int?, mtpPosition: Int) -> Int {
        if isDecoupledDSA {
            return liveDSASessionStashBytes(trunkPosition: trunkPosition, mtpLayerIndex: mtpLayerIndex, mtpPosition: mtpPosition)
        }
        let rowBytes = idxDim * 2
        let ringBytes = 2 * ringCap * rowBytes
        var total = 0
        for (i, ls) in layers.enumerated() where ls.hasIndexer {
            let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
            total += Self.sidecarSnapshotBytes(
                rows: pos / 4, fullRowBytes: rowBytes, polarScaleRelByteOff: ls.pooledPolarRmsByteOff
            ) + ringBytes
        }
        return total
    }

    public func captureLiveSessionStash(trunkPosition: Int, mtpLayerIndex: Int?, mtpPosition: Int) -> Data {
        if isDecoupledDSA {
            return captureDSALiveSessionStash(trunkPosition: trunkPosition, mtpLayerIndex: mtpLayerIndex, mtpPosition: mtpPosition)
        }
        precondition(trunkPosition >= 0 && mtpPosition >= 0)
        let rowBytes = idxDim * 2
        let ringBytes = ringCap * rowBytes
        var out = Data(capacity: liveSessionStashBytes(trunkPosition: trunkPosition, mtpLayerIndex: mtpLayerIndex, mtpPosition: mtpPosition))
        let base = region.pointer
        for (i, ls) in layers.enumerated() where ls.hasIndexer {
            let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
            precondition(pos / 4 <= maxBlocks)
            Self.appendSidecarSnapshot(
                into: &out, basePtr: base, offset: ls.pooledKeys.offset,
                polarScaleRelByteOff: ls.pooledPolarRmsByteOff, rows: pos / 4, fullRowBytes: rowBytes
            )
            out.append(base.advanced(by: ls.kPending.offset).assumingMemoryBound(to: UInt8.self), count: ringBytes)
            out.append(base.advanced(by: ls.gatePending.offset).assumingMemoryBound(to: UInt8.self), count: ringBytes)
        }
        return out
    }

    public func restoreLiveSessionStash(_ data: Data, trunkPosition: Int, mtpLayerIndex: Int?, mtpPosition: Int) -> Bool {
        if isDecoupledDSA {
            return restoreDSALiveSessionStash(data, trunkPosition: trunkPosition, mtpLayerIndex: mtpLayerIndex, mtpPosition: mtpPosition)
        }
        guard trunkPosition >= 0, mtpPosition >= 0,
              data.count == liveSessionStashBytes(trunkPosition: trunkPosition, mtpLayerIndex: mtpLayerIndex, mtpPosition: mtpPosition) else {
            return false
        }
        for (i, ls) in layers.enumerated() where ls.hasIndexer {
            let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
            if pos / 4 > maxBlocks { return false }
        }
        let rowBytes = idxDim * 2
        let ringBytes = ringCap * rowBytes
        let base = region.pointer
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let srcBase = raw.baseAddress else { return }
            var src = 0
            for (i, ls) in layers.enumerated() where ls.hasIndexer {
                let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
                Self.restoreSidecarSnapshot(
                    from: srcBase, cursor: &src, basePtr: base, offset: ls.pooledKeys.offset,
                    polarScaleRelByteOff: ls.pooledPolarRmsByteOff, rows: pos / 4, fullRowBytes: rowBytes
                )
                base.advanced(by: ls.kPending.offset).copyMemory(from: srcBase.advanced(by: src), byteCount: ringBytes)
                src += ringBytes
                base.advanced(by: ls.gatePending.offset).copyMemory(from: srcBase.advanced(by: src), byteCount: ringBytes)
                src += ringBytes
            }
        }
        resetCoarseWatermarks()
        return true
    }

    public func encodeLatentPrepAndPool(_ enc: any MTLComputeCommandEncoder,
                                        ln1: QWTensorValue,
                                        mlaW: LayerWeights,
                                        kv: (k: QWKVLayerView, v: QWKVLayerView),
                                        fullAttnLayer: Int,
                                        pos0: Int,
                                        rows: Int,
                                        mropePositions: [Int32]? = nil) {
        if isDecoupledDSA {
            encodeDSALatentPrepAndCluster(enc, ln1: ln1, mlaW: mlaW, kv: kv,
                                          fullAttnLayer: fullAttnLayer, pos0: pos0, rows: rows,
                                          mropePositions: mropePositions)
            return
        }
        guard fullAttnLayer >= 0, fullAttnLayer < layers.count, rows > 0 else { return }
        let ls = layers[fullAttnLayer]
        var prepP = LatentPrepParams(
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
            kvMode: Self.kvModeCode(kv.k.mode)
        )

        guard let psoLatentPrep else { return }
        enc.setComputePipelineState(psoLatentPrep)
        mlaLatentScratch.bind(enc, index: 0)
        ln1.bind(enc, index: 1)
        mlaW.qANormW.bind(enc, index: 2)
        mlaW.kvANormW.bind(enc, index: 3)
        mlaW.kNormW.bind(enc, index: 4)
        mlaW.kNormB.bind(enc, index: 5)
        mlaW.wGateWeights.bind(enc, index: 6)
        qResidScratch.bind(enc, index: 7)
        kv.k.pool.bindTo(enc, index: 8)
        kv.v.pool.bindTo(enc, index: 9)
        kv.k.table.bind(enc, index: 10)
        kv.v.table.bind(enc, index: 11)
        ls.kPending.bind(enc, index: 12)
        ls.gatePending.bind(enc, index: 13)
        idxWeightsScratch.bind(enc, index: 14)
        enc.setBytes(&prepP, length: MemoryLayout<LatentPrepParams>.stride, index: 15)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        if let psoGateWeightsProj {
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            enc.setComputePipelineState(psoGateWeightsProj)
            ln1.bind(enc, index: 0)
            mlaW.wGateWeights.bind(enc, index: 1)
            ls.gatePending.bind(enc, index: 2)
            idxWeightsScratch.bind(enc, index: 3)
            enc.setBytes(&prepP, length: MemoryLayout<LatentPrepParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (idxDim + idxHeads + 7) / 8, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        let startBlock = pos0 / 4
        let endBlock = (pos0 + rows) / 4
        let numBlocks = endBlock - startBlock
        if numBlocks > 0, let ape = mlaW.ape, let psoPoolKeys {
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            var sB = UInt32(startBlock)
            var nB = UInt32(numBlocks)
            var dU = UInt32(idxDim)
            var rM = UInt32(ringCap - 1)
            var rmsOffU = UInt32(ls.pooledPolarRmsByteOff)
            enc.setComputePipelineState(psoPoolKeys)
            ls.kPending.bind(enc, index: 0)
            ls.gatePending.bind(enc, index: 1)
            ape.bind(enc, index: 2)
            ls.pooledKeys.bind(enc, index: 3)
            enc.setBytes(&sB, length: 4, index: 4)
            enc.setBytes(&nB, length: 4, index: 5)
            enc.setBytes(&dU, length: 4, index: 6)
            enc.setBytes(&rM, length: 4, index: 7)
            enc.setBytes(&rmsOffU, length: 4, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: numBlocks, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: min(128, idxDim), height: 1, depth: 1))
        }
        updateCoarseClusters(enc, ls: ls, fullAttnLayer: fullAttnLayer, pos0: pos0, rows: rows)
    }

    internal func updateCoarseClusters(_ enc: any MTLComputeCommandEncoder,
                                       ls: LayerState,
                                       fullAttnLayer: Int,
                                       pos0: Int,
                                       rows: Int) {
        guard emeansCoarseEnabled, let coarsePipeline, let csr = ls.coarseCSR else { return }
        let probe = isDecoupledDSA ? Self.dsaEmeansProbeClusters : Self.emeansProbeClusters
        let coarseSpec = coarseRooflineSpec(
            effIdxHeads: max(1, idxHeads), expandGroups: ls.hasKeyCompressor,
            usesZonoCone: mzfUseNAX && mzfMode.usesZonoCone && !ls.hasKeyCompressor,
            probeClusters: probe, candCap: coarsePipeline.scratch.candCap
        )
        let slcMinTok = slcFlatScanMaxPools << poolShift
        let rooflineMinTok = QWIndexerCoarseRoofline.coarseActivationPools(
            spec: coarseSpec, rows: max(rows, QWIndexerCoarseRoofline.smallBatchRowCap + 1)
        ) << poolShift
        let eagerMinTok = max(rooflineMinTok, slcMinTok)
        if (mzfMode.usesPolarSidecars || mzfMode.usesZonoCone || ls.hasKeyCompressor)
            && (pos0 + rows < eagerMinTok) {
            coarsePipeline.clampWatermark(layerIndex: fullAttnLayer, pos0: pos0, poolShift: poolShift)
            return
        }
        coarsePipeline.updateClusters(
            enc, pooledKeys: ls.pooledKeys, csr: csr,
            layerIndex: fullAttnLayer, pos0: pos0, rows: rows,
            indexDim: idxDim, poolShift: poolShift,
            polarRmsByteOff: ls.pooledPolarRmsByteOff, postBarrier: true)
    }

    internal func encodeFlatTopKSelect(
        _ enc: any MTLComputeCommandEncoder,
        selectPSO: any MTLComputePipelineState,
        idxP: inout IndexerParams,
        listSub: QWTensorValue,
        countSub: QWTensorValue,
        batchRows: Int,
        minMidPools: Int,
        budgetPools: Int,
        alwaysBarrier: Bool
    ) {
        let tg256 = MTLSize(width: 256, height: 1, depth: 1)
        let prmLen = MemoryLayout<IndexerParams>.stride
        let neededPartElems = batchRows * 8 * budgetPools
        if batchRows <= 8, budgetPools > 0, budgetPools <= 2048,
           topkPartScoresScratch.shape.elementCount >= neededPartElems,
           topkPartIdxScratch.shape.elementCount >= neededPartElems,
           minMidPools >= max(8_192, 12 * budgetPools),
           let partPSO = psoIndexerTopKPart, let mergePSO = psoIndexerTopKMerge {
            enc.setComputePipelineState(partPSO)
            scoreScratch.bind(enc, index: 3)
            topkPartScoresScratch.bind(enc, index: 4)
            topkPartIdxScratch.bind(enc, index: 5)
            enc.setBytes(&idxP, length: prmLen, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 8, height: batchRows, depth: 1), threadsPerThreadgroup: tg256)
            if alwaysBarrier { enc.memoryBarrier(scope: .buffers) } else { QWCoarsePoolIndex.barrierIfConcurrent(enc) }
            enc.setComputePipelineState(mergePSO)
            topkPartScoresScratch.bind(enc, index: 0)
            topkPartIdxScratch.bind(enc, index: 1)
            listSub.bind(enc, index: 4)
            countSub.bind(enc, index: 5)
            enc.setBytes(&idxP, length: prmLen, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: batchRows, height: 1, depth: 1), threadsPerThreadgroup: tg256)
        } else {
            enc.setComputePipelineState(selectPSO)
            scoreScratch.bind(enc, index: 3)
            listSub.bind(enc, index: 4)
            countSub.bind(enc, index: 5)
            enc.setBytes(&idxP, length: prmLen, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: batchRows, height: 1, depth: 1), threadsPerThreadgroup: tg256)
        }
    }

    public func encodeScoreSelectAbsorbAttendAndProjUV(_ enc: any MTLComputeCommandEncoder,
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
        if isDecoupledDSA {
            encodeDSAScoreSelectAbsorbAttendAndProjUV(
                enc, mlaW: mlaW, kv: kv, attOut: attOut,
                fullAttnLayer: fullAttnLayer, pos0: pos0, rows: rows,
                ln1: ln1, mropePositions: mropePositions,
                externalGatePrecomputed: externalGatePrecomputed, stage: stage)
            return
        }
        guard fullAttnLayer >= 0, fullAttnLayer < layers.count, rows > 0 else { return }
        var enc = enc
        func mark(_ name: String) { if let e = stage?(name) { enc = e } }
        let ls = layers[fullAttnLayer]
        mark("mla.score_select")

        if mzfMode.usesPolarSidecars, ls.pooledPolarRmsByteOff > 0, let psoH = psoQRopeIdxPrep {
            var qrP = QRopeIdxPrepParams(
                T: UInt32(rows), pos0: UInt32(pos0), qHeads: 0, idxHeads: UInt32(idxHeads),
                ropeDim: 0, idxDim: UInt32(idxDim), qRopeOffset: 0,
                qChannels: UInt32(qChannels), qFullStride: UInt32(qFullStride),
                mscale: 1.0, useHadamard: 1, ropeFlags: 0
            )
            enc.setComputePipelineState(psoH)
            mlaQFullScratch.bind(enc, index: 0)
            invFreqBuf.bind(enc, index: 1)
            enc.setBytes(&qrP, length: MemoryLayout<QRopeIdxPrepParams>.stride, index: 2)
            mropePosScratch.bind(enc, index: 3)
            ropeAxisMapBuf.bind(enc, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: idxHeads, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
        }
        if !encodeMZFIndexerSelection(enc, ls: ls, fullAttnLayer: fullAttnLayer, pos0: pos0, rows: rows,
                                      windowBlocks: 0, effIdxHeads: idxHeads, effQChannels: qChannels) {
            encodeIndexerSelection(enc, ls: ls, pos0: pos0, rows: rows,
                                   probeClusters: Self.emeansProbeClusters, windowBlocks: 0)
        }

        let isIncumbent = Self.kvBIncumbentCode(for: mlaW.kvBProj.containerKind)
        var absP = AbsorbParams(
            T: UInt32(rows),
            qHeads: UInt32(qHeads),
            nopeDim: UInt32(nopeDim),
            vHeadDim: UInt32(vHeadDim),
            kvLoraRank: UInt32(kvLoraRank),
            qFullStride: UInt32(qFullStride),
            bits: UInt32(mlaW.kvBProj.bits),
            group: UInt32(mlaW.kvBProj.groupSize),
            isIncumbent: isIncumbent
        )
        let mTiles = (rows + 7) / 8
        mark("mla.absorb_q")
        encodeAbsorbQ(enc, kvBProj: mlaW.kvBProj, absP: &absP, rows: rows, mTiles: mTiles)

        var attnP = SparseAttnParams(
            T: UInt32(rows),
            pos0: UInt32(pos0),
            qHeads: UInt32(qHeads),
            headDim: UInt32(nopeDim),
            kvLoraRank: UInt32(kvLoraRank),
            topKPools: UInt32(topKPools),
            listStride: UInt32(listStride),
            kvMode: Self.kvModeCode(kv.k.mode)
        )
        mark("mla.sparse_attn")
        let mma256Ok = (psoSparseAttnMMA?.effectiveMaxThreadsPerThreadgroup ?? 0) >= 256
        let naxH16PSO = psoSparseAttnNAX?.forMode(attnP.kvMode)
        let naxH32PSO = psoSparseAttnNAXH32?.forMode(attnP.kvMode)
        let naxH16Ok = naxH16PSO != nil
        let rawUseMMA = sparseAttnMMAEnabled && attnP.kvMode <= 2 && rows >= 16
            && kvLoraRank == 512 && qHeads % 16 == 0
        let useMMA = rawUseMMA && (naxH16Ok || mma256Ok)
        let splitAttendPSO = psoSparseAttnSplit?.attend.forMode(attnP.kvMode)
        let splitTptgOk = psoSparseAttnSplit.map { (splitAttendPSO?.effectiveMaxThreadsPerThreadgroup ?? 0) >= $0.attendThreads } ?? false
        let split = (sparseAttnMMAEnabled && !useMMA && attnP.kvMode <= 2 && rows <= Self.splitMaxRows
            && qHeads % 16 == 0 && splitTptgOk) ? psoSparseAttnSplit : nil
        let useH32 = split == nil && useMMA && qHeads % 32 == 0
            && (naxH32PSO?.effectiveMaxThreadsPerThreadgroup ?? 0) >= 256
        let naxPSO = useH32 ? naxH32PSO : naxH16PSO
        let fallbackSparsePSO = useMMA ? (naxPSO ?? psoSparseAttnMMA) : psoSparseAttn
        guard let activeAttnPSO = (split != nil ? splitAttendPSO : fallbackSparsePSO) else { return }
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        enc.setComputePipelineState(activeAttnPSO)
        qAbsScratch.bind(enc, index: 0)
        kv.k.pool.bindTo(enc, index: 1)
        kv.v.pool.bindTo(enc, index: 2)
        kv.k.table.bind(enc, index: 3)
        kv.v.table.bind(enc, index: 4)
        blockListScratch.bind(enc, index: 5)
        (split != nil ? partOScratch : uLatScratch).bind(enc, index: 6)
        enc.setBytes(&attnP, length: MemoryLayout<SparseAttnParams>.stride, index: 7)
        if let split, let splitAttend = splitAttendPSO {
            partMLScratch.bind(enc, index: 8)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: rows, height: qHeads / 16, depth: attnSplits),
                threadsPerThreadgroup: MTLSize(
                    width: splitAttend.clampedPowerOfTwoThreads(split.attendThreads, unit: split.attendThreads),
                    height: 1, depth: 1
                ),
                pipeline: splitAttend
            )
            var nSplitU = UInt32(attnSplits)
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            enc.setComputePipelineState(split.combine)
            partOScratch.bind(enc, index: 0)
            partMLScratch.bind(enc, index: 1)
            uLatScratch.bind(enc, index: 2)
            enc.setBytes(&attnP, length: MemoryLayout<SparseAttnParams>.stride, index: 3)
            enc.setBytes(&nSplitU, length: 4, index: 4)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: rows * qHeads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                pipeline: split.combine
            )
        } else if useMMA {
            let gridSize = useH32
                ? MTLSize(width: qHeads / 32, height: rows, depth: 1)
                : MTLSize(width: rows, height: qHeads / 16, depth: 1)
            let mmaThreads = (useH32 || naxPSO == nil) ? 256 : 128
            enc.dispatchCheckedThreadgroups(
                gridSize,
                threadsPerThreadgroup: MTLSize(
                    width: activeAttnPSO.clampedPowerOfTwoThreads(mmaThreads, unit: mmaThreads),
                    height: 1, depth: 1
                ),
                pipeline: activeAttnPSO
            )
        } else {
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: qHeads * rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                pipeline: activeAttnPSO
            )
        }

        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        mark("mla.proj_uv")
        encodeProjUV(enc, kvBProj: mlaW.kvBProj, dst: attOut, absP: &absP, rows: rows, mTiles: mTiles)
    }

    internal func encodeMLAWeightViewH16(
        _ enc: any MTLComputeCommandEncoder,
        x: QWTensorValue,
        weight: QWWeightView,
        y16: QWTensorValue,
        rows: Int
    ) throws {
        guard rows > 0 else { return }
        switch weight.containerKind {
        case .f16:
            var hgP = HeadGateProjParams(
                T: UInt32(rows),
                hidden: UInt32(weight.k),
                nGate: UInt32(weight.n)
            )
            enc.setComputePipelineState(psoHeadGateProj)
            x.bind(enc, index: 0)
            weight.blocks.bind(enc, index: 1)
            y16.bind(enc, index: 2)
            enc.setBytes(&hgP, length: MemoryLayout<HeadGateProjParams>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: weight.n, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        case .bf16:
            try QWGemmFP.encodeBF16(
                enc, hal: hal,
                weight: QWGemmFP.BF16Bank(weights: weight.blocks, n: weight.n, k: weight.k),
                x: QWFPBufferSlice(x), y: QWFPBufferSlice(y16),
                m: rows, inDtype: QWFPElemDtype(qwdType: x.shape.dtype) ?? .f16, outDtype: .f16
            )
        case .swar:
            try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: weight, x: x, y: y16, rows: rows)
        case .w4a8Swiz, .w8a8Swiz:
            try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: weight, x: x, y: y16, rows: rows)
        case .shvq(let bits, let group), .rotatedHQ(let bits, let group), .nativeAffine(let bits, let group):
            if rows > 8, (weight.k % 64) == 0, hal.caps.supportsSimdgroupMMA,
               let kName = QWGemmAQ.gemmKernelName(bits: bits, group: group,
                                                   isSHVQ: weight.containerKind.isSHVQ,
                                                   useNAX: hal.caps.isMetal4TensorCapable) {
                let pso = try hal.pipeline(kName)
                QWGemm.encodeBatchedH16(enc, hal: hal, pso: pso, m: rows, n: weight.n, k: weight.k,
                                        x: x, wQ4: weight, y16: y16)
                return
            }
            try QWGemmAQ.encodeDecodeT4(
                enc, hal: hal, blocks: weight.blocks, x: x, y16: y16,
                n: weight.n, k: weight.k, bits: bits, group: group,
                rows: rows, isSHVQ: weight.containerKind.isSHVQ
            )
        case .incumbentHQ4G32:
            if rows > 8, (weight.k % 64) == 0, hal.caps.supportsSimdgroupMMA {
                let kName = hal.caps.isMetal4TensorCapable ? "qwg_gemm_q4g_h16" : "qwg_gemm_q4g_sg"
                let pso = try hal.pipeline(kName)
                QWGemm.encodeBatchedH16(enc, hal: hal, pso: pso, m: rows, n: weight.n, k: weight.k,
                                        x: x, wQ4: weight, y16: y16)
                return
            }
            let plan = QWGemm.plan(QWGemmShape(m: 1, n: weight.n, k: weight.k), dtype: .q4g, epi: .none, outDtype: .f16)
            for b in 0..<rows {
                let xRow = (rows == 1) ? x : x.slice(byteOffset: b * weight.k * 2, count: weight.k, dtype: .f16)
                let yRow = (rows == 1) ? y16 : y16.slice(byteOffset: b * weight.n * 2, count: weight.n, dtype: .f16)
                try QWGemm.encodeH16(enc, hal: hal, plan: plan, x: xRow, wQ4: weight, y16: yRow)
            }
        }
    }
}
