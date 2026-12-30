// QWHybridLayerKernels+BatchMLA.swift — B=2..8 multi-session batched attention
// decode for both MLA/DSA and standard GQA layers.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWGEMM
import QWHAL
import QWKV
import QWNorm
import QWRope

extension FullAttentionLayerKernel {
    static func encodeAttentionBatch(
        driver: QWEngineDriver,
        enc: any MTLComputeCommandEncoder,
        sessions: [QWEngineSession],
        layer l: Int,
        weights lw: QWEngineDriver.LayerW
    ) throws {
        let B = sessions.count
        let psc = driver.psc
        let geometry = driver.geometry
        let w = lw.attn!
        let H = geometry.hidden
        let fullAttnIdx = driver.attnIndexMap[l]
        let batchMLP = try driver.sharedBatchMLP()
        enc.useResource(batchMLP.downRows.region.buffer, usage: [.read, .write])
        enc.useResource(batchMLP.sums.region.buffer, usage: [.read, .write])

        if let mla = driver.mlaOperator, let mlaW = w.mla {
            let activeLn1 = driver.prefixRows(psc.ln1, rows: B, cols: H, dt: .f16)
            let latOut = driver.prefixRows(mla.mlaLatentScratch, rows: B, cols: w.qkvProj.n, dt: .f16)
            let vCols = w.o.k
            let activeAttOut = driver.prefixRows(psc.attOut, rows: B, cols: vCols, dt: .f16)
            try batchMLP.encodeProjection(
                enc, input: activeLn1, weight: w.qkvProj, output: latOut, activeRows: B)
            enc.memoryBarrier(scope: .buffers)
            var slots: [QWMLAAttnOperator.DecodeBatchSlot] = []
            slots.reserveCapacity(B)
            for b in 0..<B {
                let sess = sessions[b]
                guard let mlaState = sess.mlaBatchState, fullAttnIdx < mlaState.layers.count else {
                    throw QWEngineDriverError.state("missing per-session MLA batch state")
                }
                slots.append(QWMLAAttnOperator.DecodeBatchSlot(
                    kv: sess.attnKVViews[fullAttnIdx],
                    position: sess.position,
                    state: mlaState.layers[fullAttnIdx],
                    mropePositions: sess.mropeSlice(
                        pos: sess.position, count: 1, mropeLayout: mla.mropeLayout),
                    sessionState: mlaState
                ))
            }
            try mla.encodeDecodeBatch(
                enc, ln1: activeLn1, mlaW: mlaW, slots: slots, attOut: activeAttOut,
                encodeBatchProj: { projEnc, x, weight, y16, rows in
                    try batchMLP.encodeProjection(
                        projEnc, input: x, weight: weight, output: y16, activeRows: rows)
                    projEnc.memoryBarrier(scope: .buffers)
                })
            enc.memoryBarrier(scope: .buffers)
            try batchMLP.encodeProjection(
                enc, input: activeAttOut, weight: w.o,
                output: driver.prefixRows(psc.o16, rows: B, cols: H, dt: .f16),
                activeRows: B)
            enc.memoryBarrier(scope: .buffers)
            if let oBias = w.oBias {
                try QWNorm.encodeAddBiasF16(
                    enc, hal: driver.hal,
                    x: driver.prefixRows(psc.o16, rows: B, cols: H, dt: .f16),
                    bias: oBias, rows: B, cols: H)
                enc.memoryBarrier(scope: .buffers)
            }
            return
        }

        let qOut = geometry.qProjOut, qC = geometry.qChannels, kvC = geometry.kvChannels
        guard let attnDecode = driver.attnDecode else {
            throw QWEngineDriverError.state("batched attention requires attnDecode")
        }
        if let gateProj = w.gateProj {
            let gateSlice = driver.prefixRows(psc.attnGate16, rows: B, cols: geometry.qHeads, dt: .f16)
            try batchMLP.encodeProjection(
                enc, input: driver.prefixRows(psc.ln1, rows: B, cols: H, dt: .f16),
                weight: gateProj, output: gateSlice, activeRows: B)
        }
        let pk = driver.perKindRopeTables[w.layerKind]
        let usesPerKindZeroTail = (pk != nil && pk!.rotaryDims != geometry.rotaryDims && pk!.rotaryDims % 16 != 0)
        let qTmp = driver.prefixRows(psc.attnY16, rows: B, cols: qOut, dt: .f16)
        let kOff = ((B * qOut * 2 + 15) & ~15)
        let kTmp = QWTensorValue(region: psc.attnY16.region, offset: psc.attnY16.offset + kOff,
                                 shape: QWTensorShape([B * kvC], .f16))
        let rowScales = (w.gateRank1 != nil || w.oRank1 != nil) ? sessions.map(\.rank1AdapterScale) : nil
        if usesPerKindZeroTail {
            let ln1Slice = driver.prefixRows(psc.ln1, rows: B, cols: H, dt: .f16)
            try batchMLP.encodeProjection(enc, input: ln1Slice, weight: w.q, output: qTmp, activeRows: B)
            try driver.encodeAttnGateRank1IfNeeded(
                enc, attn: w, x: ln1Slice, y: qTmp, rows: B, yRowStride: qOut,
                perRowScales: rowScales, emitBarrier: true)
            try batchMLP.encodeProjection(enc, input: ln1Slice, weight: w.k, output: kTmp, activeRows: B)
            try batchMLP.encodeProjection(
                enc, input: ln1Slice, weight: w.v,
                output: driver.prefixRows(psc.attV16, rows: B, cols: kvC, dt: .f16), activeRows: B)
            enc.memoryBarrier(scope: .buffers)
            try encodePerKindQKNorm(
                enc, driver: driver, w: w,
                qIn: qTmp, kIn: kTmp, vIn: driver.prefixRows(psc.attV16, rows: B, cols: kvC, dt: .f16),
                rows: B)
            enc.memoryBarrier(scope: .buffers)
        } else {
            let ln1Slice = driver.prefixRows(psc.ln1, rows: B, cols: H, dt: .f16)
            let attnYSlice = driver.prefixRows(psc.attnY16, rows: B, cols: geometry.attnTotalN, dt: .f16)
            try batchMLP.encodeProjection(
                enc,
                input: ln1Slice,
                weight: w.qkvProj,
                output: attnYSlice,
                activeRows: B)
            try driver.encodeAttnGateRank1IfNeeded(
                enc, attn: w, x: ln1Slice, y: attnYSlice, rows: B, yRowStride: geometry.attnTotalN,
                perRowScales: rowScales, emitBarrier: true)
            enc.memoryBarrier(scope: .buffers)
        }
        let layerSW = geometry.virtualLayerSlidingWindow(l)
        for b in 0..<B {
            let sess = sessions[b]
            let ropePos = max(0, sess.position + sess.roundRecord.mropeDelta)
            let qRow = driver.stridedRow(psc.attQR16, row: b, cols: qOut, dt: .f16)
            let kRow = driver.stridedRow(psc.attKR16, row: b, cols: kvC, dt: .f16)
            let vRow = driver.stridedRow(psc.attV16, row: b, cols: kvC, dt: .f16)
            if usesPerKindZeroTail, let pk {
                let qRowIn = driver.stridedRow(qTmp, row: b, cols: qOut, dt: .f16)
                let kRowIn = driver.stridedRow(kTmp, row: b, cols: kvC, dt: .f16)
                try QWRopeApply.encodeZeroTail(
                    enc, hal: driver.hal, x: qRowIn, out: qRow, table: pk.table,
                    seqLen: 1, numHeads: geometry.qHeads, headDim: geometry.headDim,
                    rotaryDims: pk.rotaryDims, posOffset: ropePos, zeroTail: false)
                try QWRopeApply.encodeZeroTail(
                    enc, hal: driver.hal, x: kRowIn, out: kRow, table: pk.table,
                    seqLen: 1, numHeads: geometry.kvHeads, headDim: geometry.headDim,
                    rotaryDims: pk.rotaryDims, posOffset: ropePos, zeroTail: false)
            } else {
                let isNoPE = geometry.virtualLayerIsNoPE(l)
                let yRow = driver.stridedRow(psc.attnY16, row: b, cols: geometry.attnTotalN, dt: .f16)
                let pkTable = isNoPE ? nil : pk.map {
                    $0.table.slice(byteOffset: ropePos * $0.rotaryDims * 4, count: $0.rotaryDims, dtype: .f32)
                }
                try driver.ropeApply.encodeExtractQK(
                    enc, hal: driver.hal,
                    attnY: yRow, qOut: qRow, kOut: kRow, vOut: vRow,
                    wq: w.wq, wk: w.wkTiled, qkvBias: w.qkvBias,
                    positionStart: ropePos, count: 1, customTable: pkTable,
                    rotaryDims: isNoPE ? 0 : pk?.rotaryDims)
            }
        }
        enc.memoryBarrier(scope: .buffers)
        let batchPartials = try driver.sharedBatchAttentionPartials(rows: B)
        if let batchPartials {
            enc.useResource(batchPartials.region.buffer, usage: [.read, .write])
        }
        let lsa = (layerSW == 0) ? driver.lsaOperator : nil
        var slotSparseSelections: [(isSparse: Bool, list: QWTensorValue, count: QWTensorValue)?] =
            Array(repeating: nil, count: B)
        if let lsa {
            var anySparse = false
            for b in 0..<B {
                let sess = sessions[b]
                guard let lsaState = sess.lsaBatchState else {
                    throw QWEngineDriverError.state("missing per-session LSA batch state")
                }
                let pos = sess.position
                let views = sess.attnKVViews[fullAttnIdx]
                let qRow = driver.stridedRow(psc.attQR16, row: b, cols: qOut, dt: .f16)
                let kRow = driver.stridedRow(psc.attKR16, row: b, cols: kvC, dt: .f16)
                let useOnlineKappa = sess.stochastic.map { !$0.config.isGreedy && !$0.config.hasExplicitSeed } ?? false
                let decThresh = lsa.decodeSparseThreshold(
                    kvBits: views.k.mode.bitsPerElement, sequenceLength: pos, useOnlineKappa: useOnlineKappa)
                let isSparse = pos >= decThresh
                if isSparse { anySparse = true }
                let sel = lsa.encodeBatchSlotIndexAndSelect(
                    enc, qgate: qRow, kIn: kRow, sessionState: lsaState,
                    fullAttnLayer: fullAttnIdx, pos0: pos, slotIndex: b, isSparse: isSparse)
                slotSparseSelections[b] = (isSparse: isSparse, list: sel.list, count: sel.count)
            }
            if anySparse { enc.memoryBarrier(scope: .buffers) }
        }
        for b in 0..<B {
            let sess = sessions[b]
            let pos = sess.position
            let views = sess.attnKVViews[fullAttnIdx]
            let qRow = driver.stridedRow(psc.attQR16, row: b, cols: qOut, dt: .f16)
            let kRow = driver.stridedRow(psc.attKR16, row: b, cols: kvC, dt: .f16)
            let vRow = driver.stridedRow(psc.attV16, row: b, cols: kvC, dt: .f16)
            let oRow = driver.stridedRow(psc.attOut, row: b, cols: qC, dt: .f16)
            let slotPartials: QWMRegion = batchPartials.map { bp in
                QWMRegion(buffer: bp.region.buffer, base: bp.region.base + b * bp.rowBytes, length: bp.rowBytes)
            } ?? driver.sc.partials
            if let lsa, let sel = slotSparseSelections[b], sel.isSparse {
                let activeKeys = min(pos + 1, lsa.effectiveBudget(forSequenceLength: pos + 1) + 640)
                try attnDecode.encodeSparse(
                    enc, qgate: qRow, kv: views, knew: kRow, vnew: vRow,
                    partials: slotPartials, out: oRow,
                    blockList: sel.list, blockCount: sel.count,
                    C: pos,
                    splits: QWAttnDecode.splits(forKeys: activeKeys, kvHeads: geometry.kvHeads, gpuCores: driver.hal.caps.gpuCores),
                    listStride: lsa.listStride)
            } else {
                let activeKeys = layerSW > 0 ? min(pos + 1, layerSW) : (pos + 1)
                try attnDecode.encode(
                    enc, qgate: qRow, kv: views, knew: kRow, vnew: vRow,
                    partials: slotPartials, out: oRow,
                    C: pos, splits: QWAttnDecode.splits(forKeys: activeKeys, kvHeads: geometry.kvHeads, gpuCores: driver.hal.caps.gpuCores),
                    slidingWindow: layerSW)
            }
            if batchPartials == nil && b + 1 < B {
                enc.memoryBarrier(scope: .buffers)
            }
        }
        enc.memoryBarrier(scope: .buffers)
        if w.gateProj != nil, let gatePSO = driver.headwiseGatePSO {
            try encodeHeadwiseGate(
                enc, hal: driver.hal, pso: gatePSO,
                attOut: driver.prefixRows(psc.attOut, rows: B, cols: qC, dt: .f16),
                gate: driver.prefixRows(psc.attnGate16, rows: B, cols: geometry.qHeads, dt: .f16),
                seqLen: B, qHeads: geometry.qHeads, headDim: geometry.headDim)
            enc.memoryBarrier(scope: .buffers)
        }
        let batchAttOut = driver.prefixRows(psc.attOut, rows: B, cols: qC, dt: .f16)
        let batchO16 = driver.prefixRows(psc.o16, rows: B, cols: H, dt: .f16)
        try batchMLP.encodeProjection(
            enc,
            input: batchAttOut,
            weight: w.o,
            output: batchO16,
            activeRows: B)
        try driver.encodeAttnORank1IfNeeded(
            enc, attn: w, x: batchAttOut, y: batchO16, rows: B,
            perRowScales: rowScales, emitBarrier: true)
        enc.memoryBarrier(scope: .buffers)
        if let oBias = w.oBias {
            try QWNorm.encodeAddBiasF16(
                enc, hal: driver.hal,
                x: driver.prefixRows(psc.o16, rows: B, cols: H, dt: .f16),
                bias: oBias, rows: B, cols: H)
            enc.memoryBarrier(scope: .buffers)
        }
    }

    static func encodeHeadwiseGate(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        pso: any MTLComputePipelineState,
        attOut: QWTensorValue,
        gate: QWTensorValue,
        seqLen: Int,
        qHeads: Int,
        headDim: Int
    ) throws {
        _ = hal
        struct GateParams { var seqLen, qHeads, headDim: UInt32 }
        var params = GateParams(seqLen: UInt32(seqLen), qHeads: UInt32(qHeads), headDim: UInt32(headDim))
        enc.setComputePipelineState(pso)
        attOut.bind(enc, index: 0)
        gate.bind(enc, index: 1)
        enc.setBytes(&params, length: MemoryLayout<GateParams>.stride, index: 2)
        let tgW = min(headDim, 32)
        let tgH = min(qHeads, 4)
        enc.dispatchThreads(
            MTLSize(width: headDim, height: qHeads, depth: seqLen),
            threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1))
    }

    static func encodePerKindQKNorm(
        _ enc: any MTLComputeCommandEncoder,
        driver: QWEngineDriver,
        w: QWEngineDriver.AttnW,
        qIn: QWTensorValue,
        kIn: QWTensorValue,
        vIn: QWTensorValue?,
        rows: Int
    ) throws {
        let g = driver.geometry
        let qOut = g.qProjOut
        let kvC = g.kvChannels
        if let qkvBias = w.qkvBias {
            let qb = qkvBias.slice(byteOffset: 0, count: qOut, dtype: .f16)
            let kb = qkvBias.slice(byteOffset: qOut * 2, count: kvC, dtype: .f16)
            try QWNorm.encodeAddBiasF16(enc, hal: driver.hal, x: qIn, bias: qb, rows: rows, cols: qOut)
            try QWNorm.encodeAddBiasF16(enc, hal: driver.hal, x: kIn, bias: kb, rows: rows, cols: kvC)
            if let vIn {
                let vb = qkvBias.slice(byteOffset: (qOut + kvC) * 2, count: kvC, dtype: .f16)
                try QWNorm.encodeAddBiasF16(enc, hal: driver.hal, x: vIn, bias: vb, rows: rows, cols: kvC)
            }
        }
        if let wq = w.wq {
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: driver.hal, x: qIn, gamma: wq, out: qIn,
                rows: rows * g.qHeads, hidden: g.headDim, eps: g.rmsEps, hasUnitOffset: true)
        }
        if let wk = w.wkTiled {
            let wkOne = wk.slice(byteOffset: 0, count: g.headDim, dtype: .f16)
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: driver.hal, x: kIn, gamma: wkOne, out: kIn,
                rows: rows * g.kvHeads, hidden: g.headDim, eps: g.rmsEps, hasUnitOffset: true)
        }
    }
}
