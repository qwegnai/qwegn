// QWMLAAttnOperator+BatchDecodeNoPE.swift — Multi-slot B=1..8 batched decode for NoPE MLA.
import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWKV

extension QWMLAAttnOperator {
    internal func encodeNoPEDecodeBatch(
        _ enc: any MTLComputeCommandEncoder,
        ln1: QWTensorValue,
        mlaW: LayerWeights,
        slots: [DecodeBatchSlot],
        attOut: QWTensorValue,
        qFullPrecomputed: Bool,
        encodeBatchProj: ((_ enc: any MTLComputeCommandEncoder, _ x: QWTensorValue, _ weight: QWWeightView, _ y16: QWTensorValue, _ rows: Int) throws -> Void)?
    ) throws {
        let B = slots.count
        let H = geometry.hidden
        let callLatStride = latentStride
        let callQFullStride = qFullStride
        for b in 0..<B {
            let slot = slots[b]
            let ls = slot.state
            let latRow = mlaLatentScratch.slice(byteOffset: b * callLatStride * 2, count: callLatStride, dtype: .f16)
            let ln1Row = ln1.slice(byteOffset: b * H * 2, count: H, dtype: .f16)
            let qResRow = qLoraRank > 0
                ? qResidScratch.slice(byteOffset: b * qLoraRank * 2, count: qLoraRank, dtype: .f16)
                : qResidScratch
            let idxWRow = idxWeightsScratch.slice(byteOffset: b * max(1, idxHeads) * 4, count: max(1, idxHeads), dtype: .f32)
            var prepP = LatentPrepParams(
                T: 1, pos0: UInt32(slot.position), hidden: UInt32(H),
                qLoraRank: UInt32(qLoraRank), kvLoraRank: UInt32(kvLoraRank),
                idxDim: UInt32(idxDim), idxHeads: UInt32(idxHeads),
                ringMask: UInt32(ringCap - 1), rmsEps: geometry.rmsEps,
                kNormEps: 1e-6, kvMode: Self.kvModeCode(slot.kv.k.mode)
            )
            guard let psoLatentPrep else { return }
            enc.setComputePipelineState(psoLatentPrep)
            latRow.bind(enc, index: 0)
            ln1Row.bind(enc, index: 1)
            mlaW.qANormW.bind(enc, index: 2)
            mlaW.kvANormW.bind(enc, index: 3)
            mlaW.kNormW.bind(enc, index: 4)
            mlaW.kNormB.bind(enc, index: 5)
            mlaW.wGateWeights.bind(enc, index: 6)
            qResRow.bind(enc, index: 7)
            slot.kv.k.pool.bindTo(enc, index: 8)
            slot.kv.v.pool.bindTo(enc, index: 9)
            slot.kv.k.table.bind(enc, index: 10)
            slot.kv.v.table.bind(enc, index: 11)
            ls.kPending.bind(enc, index: 12)
            ls.gatePending.bind(enc, index: 13)
            idxWRow.bind(enc, index: 14)
            enc.setBytes(&prepP, length: MemoryLayout<LatentPrepParams>.stride, index: 15)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            if let psoGateWeightsProj {
                enc.memoryBarrier(scope: .buffers)
                enc.setComputePipelineState(psoGateWeightsProj)
                ln1Row.bind(enc, index: 0)
                mlaW.wGateWeights.bind(enc, index: 1)
                ls.gatePending.bind(enc, index: 2)
                idxWRow.bind(enc, index: 3)
                enc.setBytes(&prepP, length: MemoryLayout<LatentPrepParams>.stride, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: (idxDim + idxHeads + 7) / 8, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            let numBlocks = ((slot.position + 1) / 4) - (slot.position / 4)
            if numBlocks > 0, let ape = mlaW.ape, let psoPoolKeys {
                enc.memoryBarrier(scope: .buffers)
                var sB = UInt32(slot.position / 4), nB = UInt32(numBlocks), dU = UInt32(idxDim)
                var rM = UInt32(ringCap - 1), rmsOffU = UInt32(ls.pooledPolarRmsByteOff)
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
        }
        enc.memoryBarrier(scope: .buffers)

        if !qFullPrecomputed {
            let qBIn = isDirectQ
                ? ln1.slice(byteOffset: 0, count: B * H, dtype: .f16)
                : qResidScratch.slice(byteOffset: 0, count: B * qLoraRank, dtype: .f16)
            let qFullRows = mlaQFullScratch.slice(byteOffset: 0, count: B * callQFullStride, dtype: .f16)
            if let proj = encodeBatchProj {
                try proj(enc, qBIn, mlaW.qBProj, qFullRows, B)
            } else {
                try encodeMLAWeightViewH16(enc, x: qBIn, weight: mlaW.qBProj, y16: qFullRows, rows: B)
            }
            enc.memoryBarrier(scope: .buffers)
        }

        let isInc = Self.kvBIncumbentCode(for: mlaW.kvBProj.containerKind)
        var absP = AbsorbParams(
            T: UInt32(B), qHeads: UInt32(qHeads), nopeDim: UInt32(nopeDim), vHeadDim: UInt32(vHeadDim),
            kvLoraRank: UInt32(kvLoraRank), qFullStride: UInt32(callQFullStride),
            bits: UInt32(mlaW.kvBProj.bits), group: UInt32(mlaW.kvBProj.groupSize), isIncumbent: isInc
        )
        let mTiles = (B + 7) / 8
        encodeAbsorbQ(enc, kvBProj: mlaW.kvBProj, absP: &absP, rows: B, mTiles: mTiles)
        enc.memoryBarrier(scope: .buffers)
        encodeNoPEBatchAttention(enc, slots: slots, callQFullStride: callQFullStride)
        enc.memoryBarrier(scope: .buffers)
        encodeProjUV(enc, kvBProj: mlaW.kvBProj, dst: attOut, absP: &absP, rows: B, mTiles: mTiles)
    }

    private func encodeNoPEBatchAttention(
        _ enc: any MTLComputeCommandEncoder,
        slots: [DecodeBatchSlot],
        callQFullStride: Int
    ) {
        let B = slots.count
        for b in 0..<B {
            let slot = slots[b]
            if slot.state.hasIndexer, idxHeads > 0 {
                let qFullRow = mlaQFullScratch.slice(byteOffset: b * callQFullStride * 2, count: callQFullStride, dtype: .f16)
                let idxWRow = idxWeightsScratch.slice(byteOffset: b * max(1, idxHeads) * 4, count: max(1, idxHeads), dtype: .f32)
                let listRow = blockListScratch.slice(byteOffset: b * listStride * 4, count: listStride, dtype: .i32)
                let countRow = blockCountScratch.slice(byteOffset: b * 4, count: 1, dtype: .i32)
                if mzfMode.usesPolarSidecars, slot.state.pooledPolarRmsByteOff > 0, let psoH = psoQRopeIdxPrep {
                    var qrP = QRopeIdxPrepParams(
                        T: 1, pos0: UInt32(slot.position), qHeads: 0, idxHeads: UInt32(idxHeads),
                        ropeDim: 0, idxDim: UInt32(idxDim), qRopeOffset: 0,
                        qChannels: UInt32(qChannels), qFullStride: UInt32(callQFullStride),
                        mscale: 1.0, useHadamard: 1, ropeFlags: 0
                    )
                    enc.setComputePipelineState(psoH)
                    qFullRow.bind(enc, index: 0); invFreqBuf.bind(enc, index: 1)
                    enc.setBytes(&qrP, length: MemoryLayout<QRopeIdxPrepParams>.stride, index: 2)
                    mropePosScratch.bind(enc, index: 3); ropeAxisMapBuf.bind(enc, index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: idxHeads, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    enc.memoryBarrier(scope: .buffers)
                }
                var idxP = IndexerParams(
                    T: 1, pos0: UInt32(slot.position), qChannels: UInt32(qChannels),
                    idxHeads: UInt32(idxHeads), idxDim: UInt32(idxDim),
                    topKPools: UInt32(topKPools), listStride: UInt32(listStride), scoreStride: UInt32(maxBlocks)
                )
                let midPools = ((slot.position + 1) >> poolShift) - windowTokens
                if !encodeMZFBatchSlotIndexerSelect(
                    enc, qFullRow: qFullRow, idxWRow: idxWRow, ls: slot.state,
                    listRow: listRow, countRow: countRow, midPools: midPools,
                    effIdxHeads: idxHeads, idxP: &idxP
                ) {
                    encodeBatchSlotIndexerSelect(
                        enc, qFullRow: qFullRow, idxWRow: idxWRow, pooledKeys: slot.state.pooledKeys,
                        listRow: listRow, countRow: countRow, midPools: midPools,
                        effIdxHeads: idxHeads, idxP: &idxP
                    )
                }
            }
        }
        let disjointNoPE = slotPartials(slot: B - 1) != nil
        var nopeCombines: [(b: Int, params: SparseAttnParams, partO: QWTensorValue, partML: QWTensorValue)] = []
        nopeCombines.reserveCapacity(B)
        for b in 0..<B {
            let slot = slots[b]
            let listRow = blockListScratch.slice(byteOffset: b * listStride * 4, count: listStride, dtype: .i32)
            let qAbsRow = qAbsScratch.slice(byteOffset: b * qHeads * kvLoraRank * 2, count: qHeads * kvLoraRank, dtype: .f16)
            let uLatRow = uLatScratch.slice(byteOffset: b * qHeads * kvLoraRank * 2, count: qHeads * kvLoraRank, dtype: .f16)
            let kvCode = Self.kvModeCode(slot.kv.k.mode)
            var attnP = SparseAttnParams(
                T: 1, pos0: UInt32(slot.position), qHeads: UInt32(qHeads), headDim: UInt32(nopeDim),
                kvLoraRank: UInt32(kvLoraRank), topKPools: UInt32(topKPools), listStride: UInt32(listStride),
                kvMode: kvCode
            )
            let rawSplitAttend = psoSparseAttnSplit?.attend.forMode(kvCode)
            let splitTptgOk = psoSparseAttnSplit.map {
                (rawSplitAttend?.effectiveMaxThreadsPerThreadgroup ?? 0) >= $0.attendThreads
            } ?? false
            let split = (sparseAttnMMAEnabled && kvCode <= 2 && qHeads % 16 == 0 && splitTptgOk)
                ? psoSparseAttnSplit : nil
            let splitAttend = split != nil ? rawSplitAttend : nil
            guard let attendPSO = splitAttend ?? psoSparseAttn else { return }
            let slotParts = split != nil ? (disjointNoPE ? slotPartials(slot: b) : (partOScratch, partMLScratch)) : nil
            enc.setComputePipelineState(attendPSO)
            qAbsRow.bind(enc, index: 0)
            slot.kv.k.pool.bindTo(enc, index: 1); slot.kv.v.pool.bindTo(enc, index: 2)
            slot.kv.k.table.bind(enc, index: 3); slot.kv.v.table.bind(enc, index: 4)
            listRow.bind(enc, index: 5)
            (slotParts?.partO ?? uLatRow).bind(enc, index: 6)
            enc.setBytes(&attnP, length: MemoryLayout<SparseAttnParams>.stride, index: 7)
            if let split, let splitAttend, let parts = slotParts {
                parts.partML.bind(enc, index: 8)
                let tpg = splitAttend.clampedPowerOfTwoThreads(split.attendThreads, unit: split.attendThreads)
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: 1, height: qHeads / 16, depth: attnSplits),
                    threadsPerThreadgroup: MTLSize(width: tpg, height: 1, depth: 1), pipeline: splitAttend)
                if disjointNoPE {
                    nopeCombines.append((b, attnP, parts.partO, parts.partML))
                } else {
                    var nSplitU = UInt32(attnSplits)
                    enc.memoryBarrier(scope: .buffers)
                    enc.setComputePipelineState(split.combine)
                    parts.partO.bind(enc, index: 0); parts.partML.bind(enc, index: 1); uLatRow.bind(enc, index: 2)
                    enc.setBytes(&attnP, length: MemoryLayout<SparseAttnParams>.stride, index: 3)
                    enc.setBytes(&nSplitU, length: 4, index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: qHeads, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    if b + 1 < B { enc.memoryBarrier(scope: .buffers) }
                }
            } else {
                enc.dispatchThreadgroups(MTLSize(width: qHeads, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        }
        if !nopeCombines.isEmpty, let split = psoSparseAttnSplit {
            var nSplitU = UInt32(attnSplits)
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(split.combine)
            for item in nopeCombines {
                var attnP = item.params
                let uLatRow = uLatScratch.slice(byteOffset: item.b * qHeads * kvLoraRank * 2, count: qHeads * kvLoraRank, dtype: .f16)
                item.partO.bind(enc, index: 0); item.partML.bind(enc, index: 1); uLatRow.bind(enc, index: 2)
                enc.setBytes(&attnP, length: MemoryLayout<SparseAttnParams>.stride, index: 3)
                enc.setBytes(&nSplitU, length: 4, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: qHeads, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }
    }
}
