// QWHCAAttnOperator+Snapshot.swift — HCA Weight-SVD LSA + e-means selection,
// grouped low-rank wo_a dispatch, and `.qwcache` state snapshot / restore.

import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM

extension QWHCAAttnOperator {

    internal func updateCoarseClusters(_ enc: any MTLComputeCommandEncoder,
                                       ls: LayerState,
                                       hcaLayer: Int,
                                       pos0: Int,
                                       rows: Int) {
        guard emeansCoarseEnabled,
              let coarsePipeline,
              let csr = ls.coarseCSR,
              let pKeys = ls.pooledKeys else { return }
        coarsePipeline.updateClusters(
            enc, pooledKeys: pKeys, csr: csr, layerIndex: hcaLayer,
            pos0: pos0, rows: rows, indexDim: indexDim, poolShift: poolShift)
    }

    internal func encodeLSASelection(_ enc: any MTLComputeCommandEncoder,
                                     ls: LayerState,
                                     wqIdx: QWTensorValue,
                                     qPrepParams: inout QPrepParams,
                                     pos0: Int,
                                     rows: Int) {
        guard let qIdx = qIdxScratch,
              let bList = blockListScratch,
              let bCount = blockCountScratch,
              let pKeys = ls.pooledKeys,
              let coarsePipeline,
              let csr = ls.coarseCSR else { return }

        let tg256 = MTLSize(width: 256, height: 1, depth: 1)
        enc.setComputePipelineState(psoLsaQPrep)
        qUpGateScratch.bind(enc, index: 0)
        wqIdx.bind(enc, index: 1)
        qIdx.bind(enc, index: 2)
        enc.setBytes(&qPrepParams, length: MemoryLayout<QPrepParams>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: tg256)
        QWCoarsePoolIndex.barrierIfConcurrent(enc)

        var rowStart = 0
        while rowStart < rows {
            let batchRows = min(selectBatchRows, rows - rowStart)
            let bg = QWCoarsePoolIndex.batchGeometry(
                pos0: pos0 + rowStart, units: batchRows, budgetBlocks: lsaBudgetBlocks,
                windowBlocks: 0, hasSink: true, writeCount: true,
                probeClusters: Self.emeansProbeClusters, poolShift: poolShift)
            if bg.isDense {
                rowStart += batchRows
                continue
            }
            let qSub = qIdx.slice(byteOffset: rowStart * indexDim * 2, count: batchRows * indexDim, dtype: .f16)
            let listSub = bList.slice(byteOffset: rowStart * listStride * 4, count: batchRows * listStride, dtype: .i32)
            let countSub = bCount.slice(byteOffset: rowStart * 4, count: batchRows, dtype: .i32)
            let lsaCoarseSpec = QWIndexerCoarseSpec(
                numIndexedLayers: indexedKVSourceLayerCount,
                indexHeads: 1,
                indexDim: max(16, indexDim),
                usesPolarSidecars: false,
                usesNAXFlat: coarsePipeline.loaded.scoreCandsNAX != nil && (indexDim == 64 || indexDim == 128),
                usesZonoCone: false,
                probeClusters: Self.emeansProbeClusters,
                candCap: coarsePipeline.scratch.candCap,
                hardware: QWLSARooflineHardware(caps: hal.caps)
            )
            let usePrune = emeansCoarseEnabled && bg.shouldPrune
                && QWIndexerCoarseRoofline.shouldUseCoarseEmeans(
                    activePools: bg.middleEnd, flatBufferCap: coarsePipeline.scratch.candCap,
                    spec: lsaCoarseSpec, rows: batchRows
                )
            var ePrm = QWCoarsePoolIndex.SelectParams(
                T: batchRows, pos0: pos0 + rowStart, indexDim: indexDim,
                budgetBlocks: lsaBudgetBlocks, windowBlocks: 0, hasSink: true,
                writeCount: true, listStride: listStride, rowStep: 1, maxRow: batchRows,
                clusterStride: coarsePipeline.scratch.clusterStride,
                probeClusters: usePrune ? Self.emeansProbeClusters : 0,
                candCap: coarsePipeline.scratch.candCap, poolShift: poolShift)
            coarsePipeline.encodeSelection(
                enc, query: qSub, pooledKeys: pKeys, csr: csr,
                blockList: listSub, blockCount: countSub, params: &ePrm,
                batchUnits: batchRows, numClusters: bg.numClusters,
                middleEnd: bg.middleEnd, shouldPrune: usePrune, postBarrier: true)
            rowStart += batchRows
        }
    }

    internal func encodeGroupedWoA(_ enc: any MTLComputeCommandEncoder,
                                   hcaW: LayerWeights,
                                   zGatedOut: QWTensorValue,
                                   rows: Int,
                                   skipExitRotation: Bool) {
        let baseInc: UInt32
        let bits: UInt32
        let group: UInt32
        if let w = hcaW.woA {
            switch w.containerKind {
            case .incumbentHQ4G32: baseInc = 1
            case .shvq: baseInc = 2
            case .f16: baseInc = 3
            case .bf16: baseInc = 4
            case .rotatedHQ, .nativeAffine: baseInc = 0
            case .w4a8Swiz, .w8a8Swiz, .swar:
                preconditionFailure("QWHCAAttnOperator: woA does not support Tile16/SWAR container (use HQ/SHVQ/FP16)")
            }
            precondition(baseInc != 4, "QWHCAAttnOperator: woA must be .f16 or quantized (not .bf16)")
            bits = UInt32(w.bits)
            group = UInt32(w.groupSize)
        } else if hcaW.woARawF16 != nil {
            baseInc = 3
            bits = 16
            group = 32
        } else {
            return
        }
        let isShvq4 = (baseInc == 2 && bits == 4)
        let isSub2SHVQ = baseInc == 2 && (bits == 1 || bits == 15)
        let skipOGate = !hcaConfig.hasOutputGate
        let woP = GroupedWoAParams(
            T: UInt32(rows),
            oGroups: UInt32(oGroups),
            oLoraRank: UInt32(oLoraRank),
            groupIn: UInt32(groupIn),
            qUpStride: UInt32(qUpStride),
            oGateOffset: UInt32(oGateOffset),
            bits: bits,
            group: group,
            isIncumbent: baseInc | (skipExitRotation ? 0x10000 : 0) | (skipOGate ? 0x20000 : 0)
        )
        let naxModePSO: (any MTLComputePipelineState)? = {
            if baseInc == 1 { return psoGroupedWoANAXHQ4 ?? psoGroupedWoANAX }
            if baseInc == 0 && bits == 8 { return psoGroupedWoANAXAQ8 ?? psoGroupedWoANAX }
            if baseInc == 0 && bits == 4 { return psoGroupedWoANAXAQ4 ?? psoGroupedWoANAX }
            return psoGroupedWoANAX
        }()
        let naxPSO = isShvq4 ? psoGroupedWoANAXShvq4
            : (isSub2SHVQ ? psoGroupedWoANAXSub2 : naxModePSO)
        let naxT16PSO = isShvq4 ? psoGroupedWoANAXT16Shvq4
            : (isSub2SHVQ ? psoGroupedWoANAXT16Sub2 : psoGroupedWoANAXT16)
        let allowNAX = hcaWoANAXEnabled && (naxPSO != nil || naxT16PSO != nil)
            && (oLoraRank % 64 == 0) && (groupIn % 32 == 0)
        let useNax0 = allowNAX && rows >= Self.woANaxMinRows
        let useMma0 = !useNax0 && rows >= 9 && (oLoraRank % 32 == 0) && (groupIn % 32 == 0)
        let kEff = max(1, qHeads * headDim + oGroups * oLoraRank)
        let chunkRows = (useNax0 || useMma0)
            ? QWGemm.naxRowChunk(rows: rows, k: kEff, gpuCores: hal.caps.gpuCores)
            : rows

        var rowStart = 0
        var activeMode = -1
        while rowStart < rows {
            let chunk = min(chunkRows, rows - rowStart)
            let useT16 = chunk <= 16 && naxT16PSO != nil
            let chosenNaxPSO = useT16 ? naxT16PSO : naxPSO
            let useNAX = allowNAX && chosenNaxPSO != nil && chunk >= Self.woANaxMinRows
            let useMMA = !useNAX && chunk >= 9 && (oLoraRank % 32 == 0) && (groupIn % 32 == 0)
            let useMR = !useNAX && !useMMA && chunk > 1 && chunk <= 8 && (oLoraRank % 32 == 0) && (groupIn % 32 == 0)
            let useMRFast = useMR && chunk <= 4
            let mode = useNAX ? (useT16 ? 4 : 0) : (useMMA ? 1 : (useMRFast ? 5 : (useMR ? 2 : 3)))
            if mode != activeMode {
                activeMode = mode
                if let chosenNaxPSO, useNAX {
                    enc.setComputePipelineState(chosenNaxPSO)
                } else if useMMA {
                    enc.setComputePipelineState(isSub2SHVQ ? psoGroupedWoAMMASub2 : psoGroupedWoAMMA)
                } else if useMR {
                    if chunk <= 4 && (groupIn % 32 == 0) {
                        if baseInc == 1 {
                            enc.setComputePipelineState(psoGroupedWoAGemvMRHQ4)
                        } else if baseInc == 0 && bits == 8 && group == 32 {
                            enc.setComputePipelineState(psoGroupedWoAGemvMRAQ8)
                        } else if baseInc == 0 && bits == 4 && group == 32 {
                            enc.setComputePipelineState(psoGroupedWoAGemvMRAQ4)
                        } else {
                            enc.setComputePipelineState(isSub2SHVQ ? psoGroupedWoAGemvMRSub2 : psoGroupedWoAGemvMR)
                        }
                    } else {
                        enc.setComputePipelineState(isSub2SHVQ ? psoGroupedWoAGemvMRSub2 : psoGroupedWoAGemvMR)
                    }
                } else {
                    if (groupIn % 32 == 0) && baseInc == 1 {
                        enc.setComputePipelineState(psoGroupedWoAGemvHQ4)
                    } else if (groupIn % 32 == 0) && baseInc == 0 && bits == 8 && group == 32 {
                        enc.setComputePipelineState(psoGroupedWoAGemvAQ8)
                    } else if (groupIn % 32 == 0) && baseInc == 0 && bits == 4 && group == 32 {
                        enc.setComputePipelineState(psoGroupedWoAGemvAQ4)
                    } else {
                        enc.setComputePipelineState(isSub2SHVQ ? psoGroupedWoAGemvSub2 : psoGroupedWoAGemv)
                    }
                }
            }
            let zVhaSub = rowStart == 0 && chunk == rows ? zVhaScratch
                : zVhaScratch.slice(byteOffset: rowStart * oGroups * groupIn * 2, count: chunk * oGroups * groupIn, dtype: .f16)
            let qUpSub = rowStart == 0 && chunk == rows ? qUpGateScratch
                : qUpGateScratch.slice(byteOffset: rowStart * qUpStride * 2, count: chunk * qUpStride, dtype: .f16)
            let zOutSub = rowStart == 0 && chunk == rows ? zGatedOut
                : zGatedOut.slice(byteOffset: rowStart * oGroups * oLoraRank * 2, count: chunk * oGroups * oLoraRank, dtype: .f16)
            var subP = woP
            subP.T = UInt32(chunk)
            zVhaSub.bind(enc, index: 0)
            if let w = hcaW.woA {
                w.blocks.bind(enc, index: 1)
            } else if let raw = hcaW.woARawF16 {
                raw.bind(enc, index: 1)
            }
            qUpSub.bind(enc, index: 2)
            zOutSub.bind(enc, index: 3)
            enc.setBytes(&subP, length: MemoryLayout<GroupedWoAParams>.stride, index: 4)
            if useNAX {
                let gridH = useT16 ? ((chunk + 15) / 16) : ((chunk + 63) / 64)
                enc.dispatchThreadgroups(
                    MTLSize(width: oLoraRank / 64, height: gridH, depth: oGroups),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if useMMA {
                enc.dispatchThreadgroups(
                    MTLSize(width: oGroups, height: (chunk + 31) / 32, depth: (oLoraRank + 127) / 128),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if useMR {
                enc.dispatchThreadgroups(
                    MTLSize(width: oLoraRank / 32, height: oGroups, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            } else {
                enc.dispatchThreadgroups(
                    MTLSize(width: oLoraRank / 32, height: oGroups, depth: chunk),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            rowStart += chunk
        }
    }

    public func stateBytes(position: Int) -> Int {
        guard position >= 0 else { return 0 }
        let swaCount = min(position, slidingWindow)
        let swaBytes = swaCount * headDim * 2
        let f32RowBytes = headDim * 4
        var total = 0
        for ls in layers {
            total += swaBytes
            if ls.isKVSource && ls.compressRatio > 0 {
                let r = ls.compressRatio
                let numComp = position / r
                let openCount = position - numComp * r
                total += numComp * compRowBytes
                if (lsaAllocated || learnedIndexerAllocated), ls.pooledKeys != nil {
                    total += (mzfMode.usesPolarSidecars && ls.pooledPolarRmsByteOff > 0)
                        ? (numComp * 66)
                        : (numComp * indexDim * 2)
                }
                total += openCount * f32RowBytes * (r > 1 ? 2 : 1)
            }
        }
        return total
    }

    public func captureState(position: Int) -> Data {
        precondition(position >= 0 && position <= maxContext)
        let swaCount = min(position, slidingWindow)
        let swaStart = position - swaCount
        let f16RowBytes = headDim * 2
        let f32RowBytes = headDim * 4
        var out = Data(capacity: stateBytes(position: position))
        let base = region.pointer
        for ls in layers {
            if ls.isKVSource && ls.compressRatio > 0 {
                let r = ls.compressRatio
                let numComp = position / r
                let compBytes = numComp * compRowBytes
                let isPolar = mzfMode.usesPolarSidecars && ls.pooledPolarRmsByteOff > 0
                let pooledBytes = (lsaAllocated || learnedIndexerAllocated)
                    ? (isPolar ? (numComp * 66) : (numComp * indexDim * 2))
                    : 0
                if compBytes > 0 {
                    out.append(base.advanced(by: ls.compKV.offset).assumingMemoryBound(to: UInt8.self),
                               count: compBytes)
                }
                if pooledBytes > 0, let pk = ls.pooledKeys {
                    if isPolar {
                        out.append(base.advanced(by: pk.offset).assumingMemoryBound(to: UInt8.self),
                                   count: numComp * 64)
                        out.append(base.advanced(by: pk.offset + ls.pooledPolarRmsByteOff).assumingMemoryBound(to: UInt8.self),
                                   count: numComp * 2)
                    } else {
                        out.append(base.advanced(by: pk.offset).assumingMemoryBound(to: UInt8.self),
                                   count: pooledBytes)
                    }
                }
                let openStart = numComp * r
                let rings = r > 1 ? [ls.compKvPend, ls.compScorePend] : [ls.compKvPend]
                for ring in rings {
                    for p in openStart..<position {
                        let slot = p & (ringCap - 1)
                        out.append(base.advanced(by: ring.offset + slot * f32RowBytes).assumingMemoryBound(to: UInt8.self),
                                   count: f32RowBytes)
                    }
                }
            }
            for p in swaStart..<position {
                let slot = p & (ringCap - 1)
                out.append(base.advanced(by: ls.swaKV.offset + slot * f16RowBytes).assumingMemoryBound(to: UInt8.self),
                           count: f16RowBytes)
            }
        }
        return out
    }

    public func restoreState(_ data: Data, position: Int) -> Bool {
        guard position >= 0, position <= maxContext,
              data.count == stateBytes(position: position) else { return false }
        let swaCount = min(position, slidingWindow)
        let swaStart = position - swaCount
        let f16RowBytes = headDim * 2
        let f32RowBytes = headDim * 4
        let base = region.pointer
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let srcBase = raw.baseAddress else { return }
            var src = 0
            for ls in layers {
                if ls.isKVSource && ls.compressRatio > 0 {
                    let r = ls.compressRatio
                    let numComp = position / r
                    let compBytes = numComp * compRowBytes
                    let isPolar = mzfMode.usesPolarSidecars && ls.pooledPolarRmsByteOff > 0
                    let pooledBytes = (lsaAllocated || learnedIndexerAllocated)
                        ? (isPolar ? (numComp * 66) : (numComp * indexDim * 2))
                        : 0
                    if compBytes > 0 {
                        base.advanced(by: ls.compKV.offset)
                            .copyMemory(from: srcBase.advanced(by: src), byteCount: compBytes)
                        src += compBytes
                    }
                    if pooledBytes > 0, let pk = ls.pooledKeys {
                        if isPolar {
                            let nibB = numComp * 64, rmsB = numComp * 2
                            base.advanced(by: pk.offset)
                                .copyMemory(from: srcBase.advanced(by: src), byteCount: nibB)
                            src += nibB
                            base.advanced(by: pk.offset + ls.pooledPolarRmsByteOff)
                                .copyMemory(from: srcBase.advanced(by: src), byteCount: rmsB)
                            src += rmsB
                        } else {
                            base.advanced(by: pk.offset)
                                .copyMemory(from: srcBase.advanced(by: src), byteCount: pooledBytes)
                            src += pooledBytes
                        }
                    }
                    let openStart = numComp * r
                    let rings = r > 1 ? [ls.compKvPend, ls.compScorePend] : [ls.compKvPend]
                    for ring in rings {
                        for p in openStart..<position {
                            let slot = p & (ringCap - 1)
                            base.advanced(by: ring.offset + slot * f32RowBytes)
                                .copyMemory(from: srcBase.advanced(by: src), byteCount: f32RowBytes)
                            src += f32RowBytes
                        }
                    }
                }
                for p in swaStart..<position {
                    let slot = p & (ringCap - 1)
                    base.advanced(by: ls.swaKV.offset + slot * f16RowBytes)
                        .copyMemory(from: srcBase.advanced(by: src), byteCount: f16RowBytes)
                    src += f16RowBytes
                }
            }
        }
        resetCoarseWatermarks()
        return true
    }
}
