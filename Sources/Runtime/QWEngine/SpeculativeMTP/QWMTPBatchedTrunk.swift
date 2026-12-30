import Metal
import QWAlloc
import QWAttn
import QWCore
import QWGEMM
import QWHAL
import QWKV
import QWRope

struct QWMTPBatchedTrunk {
    let hal: QWHal
    let geometry: QWModelGeometry
    let gdnProjection: QWTensorValue
    let attentionProjection: QWTensorValue
    let outputInputs: QWTensorValue
    let controls: QWTensorValue
    let gdnPipeline: any MTLComputePipelineState
    let gdnPipelines: [Int: any MTLComputePipelineState]
    private let gdnRowPairedPipelines: [Int: any MTLComputePipelineState]
    let rows: Int
    let qkv: [QWTensorValue]
    let z: [QWTensorValue]
    let beta: [QWTensorValue]
    let decay: [QWTensorValue]
    let q: [QWTensorValue]
    let k: [QWTensorValue]
    let v: [QWTensorValue]
    let outputs: [QWTensorValue]

    static func allocationBytes(geometry: QWModelGeometry, rows: Int) -> Int {
        precondition((2...16).contains(rows))
        func aligned(_ bytes: Int) -> Int { (bytes + 255) / 256 * 256 }
        let kdaFgbMax = geometry.gdnVectorDecay
            ? max(geometry.kdaFgbChannels, 2 * geometry.gdnZChannels + geometry.gdnVHeads)
            : 0
        let gdnCols = geometry.gdnVectorDecay
            ? max(geometry.gdnTotalN, geometry.gdnQKVChannels + kdaFgbMax)
            : geometry.gdnTotalN
        let projCols = max(1, max(gdnCols, geometry.attnProjTotalN))
        let hcaOutCols = geometry.hcaConfig.map { max(1, $0.oGroups) * $0.oLoraRank } ?? 0
        let outCols = max(1, max(geometry.gdnZChannels,
                                 max(geometry.maxQHeads * geometry.headDim,
                                     max(geometry.maxQHeads * geometry.vHeadDim, hcaOutCols))))
        let ctrlCols = max(1, 2 * geometry.gdnVHeads)
        return aligned(rows * projCols * 2) +
            aligned(rows * outCols * 2) + aligned(rows * ctrlCols * 4)
    }

    init(geometry: QWModelGeometry, hal: QWHal, allocator: QWSubAllocator, rows: Int) throws {
        self.hal = hal
        self.geometry = geometry
        guard (2...16).contains(rows) else { throw QWEngineDriverError.state("batched trunk requires B=2...16") }
        self.rows = rows
        let maxKernelRows = min(8, rows)
        var pipelines: [Int: any MTLComputePipelineState] = [:]
        for count in 2...min(maxKernelRows, QWMTPBatchedMLP.rowPairedMinimumRows - 1) {
            pipelines[count] = try hal.pipeline("qwm_gdn_projection_m\(count)")
        }
        var rowPaired: [Int: any MTLComputePipelineState] = [:]
        for count in 2...maxKernelRows where count >= QWMTPBatchedMLP.rowPairedMinimumRows {
            rowPaired[count] = try hal.pipeline("qwm_gdn_projection_rp_m\(count)")
        }
        guard let maximumPipeline = (maxKernelRows >= QWMTPBatchedMLP.rowPairedMinimumRows
            ? rowPaired[maxKernelRows] : pipelines[maxKernelRows]) else {
            throw QWEngineDriverError.state("batched trunk maximum-row pipeline is unavailable")
        }
        gdnPipeline = maximumPipeline
        gdnPipelines = pipelines
        gdnRowPairedPipelines = rowPaired
        let gdnVH = max(1, geometry.gdnVHeads)
        let ctrlStride = 2 * gdnVH
        let kdaFgbMax = geometry.gdnVectorDecay
            ? max(geometry.kdaFgbChannels, 2 * geometry.gdnZChannels + geometry.gdnVHeads)
            : 0
        let gdnCols = geometry.gdnVectorDecay
            ? max(geometry.gdnTotalN, geometry.gdnQKVChannels + kdaFgbMax)
            : geometry.gdnTotalN
        let projCols = max(1, max(gdnCols, geometry.attnProjTotalN))
        let hcaOutCols = geometry.hcaConfig.map { max(1, $0.oGroups) * $0.oLoraRank } ?? 0
        let outCols = max(1, max(geometry.gdnZChannels,
                                 max(geometry.maxQHeads * geometry.headDim,
                                     max(geometry.maxQHeads * geometry.vHeadDim, hcaOutCols))))
        let projection = try allocator.allocate(QWTensorShape([rows * projCols], .f16))
        let inputs = try allocator.allocate(QWTensorShape([rows * outCols], .f16))
        let parameters = try allocator.allocate(QWTensorShape([rows * ctrlStride], .f32))
        gdnProjection = projection
        attentionProjection = QWTensorValue(region: projection.region, offset: projection.offset,
            shape: QWTensorShape([max(1, rows * geometry.attnProjTotalN)], .f16))
        outputInputs = inputs
        controls = parameters
        func views(_ storage: QWTensorValue, stride: Int, start: Int, count: Int, dtype: QWDType) -> [QWTensorValue] {
            let bytes = dtype == .f16 ? 2 : 4
            return (0..<rows).map {
                QWTensorValue(region: storage.region, offset: storage.offset + ($0 * stride + start) * bytes,
                              shape: QWTensorShape([max(1, count)], dtype))
            }
        }
        qkv = views(projection, stride: projCols, start: 0,
                    count: geometry.gdnQKVChannels, dtype: .f16)
        z = views(projection, stride: projCols, start: geometry.gdnQKVChannels,
                  count: geometry.gdnZChannels, dtype: .f16)
        beta = views(parameters, stride: ctrlStride, start: 0, count: gdnVH, dtype: .f32)
        decay = views(parameters, stride: ctrlStride, start: gdnVH, count: gdnVH, dtype: .f32)
        q = views(projection, stride: geometry.attnProjTotalN, start: 0,
                  count: geometry.qProjOut, dtype: .f16)
        k = views(projection, stride: geometry.attnProjTotalN, start: geometry.attnKRow0,
                  count: geometry.kvChannels, dtype: .f16)
        v = views(projection, stride: geometry.attnProjTotalN, start: geometry.attnVRow0,
                  count: geometry.kvChannels, dtype: .f16)
        outputs = views(inputs, stride: outCols, start: 0,
                        count: outCols, dtype: .f16)
    }

    func gdnPipeline(forActiveRows activeRows: Int, rowPaired: Bool = false, isAQ4: Bool = false) throws -> any MTLComputePipelineState {
        guard (2...rows).contains(activeRows) else {
            throw QWEngineDriverError.state("invalid batched trunk active row count")
        }
        if isAQ4 {
            let name = rowPaired ? "qwm_gdn_projection_rp_m\(activeRows)" : "qwm_gdn_projection_m\(activeRows)"
            return try hal.pipeline(name, isAQ4: true)
        }
        guard let pipeline = (rowPaired ? gdnRowPairedPipelines : gdnPipelines)[activeRows] else {
            throw QWEngineDriverError.state("invalid batched trunk active row count")
        }
        return pipeline
    }

    func validate(_ row: Int) throws {
        guard (0..<rows).contains(row) else { throw QWEngineDriverError.state("invalid batched trunk row") }
    }
}

extension QWEngineDriver {
    func encodeVerificationLayerInputProjection(
        _ enc: any MTLComputeCommandEncoder,
        weights: LayerW,
        activeNormalized: QWTensorValue,
        mtpBatchedTrunk: QWMTPBatchedTrunk,
        mtpBatchedMLP: QWMTPBatchedMLP,
        activeRows: Int,
        rank1UniformScale: Float = 0,
        rank1RowScales: [Float]? = nil
    ) throws {
        switch weights.kind {
        case .gdn, .gdnMoe:
            let w = weights.gdn!
            if geometry.gdnVectorDecay {
                let qkvC = geometry.gdnQKVChannels
                let fgbC = geometry.kdaFgbChannels
                if let qkvFgbProj = w.qkvFgbProj {
                    let mergedOut = prefixRows(mtpBatchedTrunk.gdnProjection, rows: activeRows, cols: qkvFgbProj.n, dt: .f16)
                    try mtpBatchedMLP.encodeProjection(enc, input: activeNormalized, weight: qkvFgbProj,
                                                       output: mergedOut, activeRows: activeRows)
                } else {
                    let qkvOut = prefixRows(mtpBatchedTrunk.gdnProjection, rows: activeRows, cols: qkvC, dt: .f16)
                    try mtpBatchedMLP.encodeProjection(enc, input: activeNormalized, weight: w.inProj,
                                                       output: qkvOut, activeRows: activeRows)
                    if let fgbProj = w.fgbProj, let fgb16 = psc.fgb16 {
                        let fgbOut = prefixRows(fgb16, rows: activeRows, cols: fgbC, dt: .f16)
                        try mtpBatchedMLP.encodeProjection(enc, input: activeNormalized, weight: fgbProj,
                                                           output: fgbOut, activeRows: activeRows)
                    }
                }
            } else {
                try mtpBatchedMLP.encodeGDNProjection(enc, input: activeNormalized, weight: w.inProj,
                    output: mtpBatchedTrunk.gdnProjection,
                    controls: QWMTPBatchedMLP.GDNControls(aLog: w.aLog, bias: w.dtBias,
                                                          output: mtpBatchedTrunk.controls),
                    trunk: mtpBatchedTrunk,
                    activeRows: activeRows)
            }
        case .fullAttention, .moe:
            let wAttn = weights.attn!.qkvProj
            if let mla = mlaOperator, weights.attn?.mla != nil {
                let latentOut = prefixRows(mla.mlaLatentScratch, rows: activeRows, cols: wAttn.n, dt: .f16)
                try mtpBatchedMLP.encodeProjection(enc, input: activeNormalized, weight: wAttn,
                                                   output: latentOut, activeRows: activeRows)
            } else {
                let attnOutSlice = prefixRows(mtpBatchedTrunk.attentionProjection, rows: activeRows, cols: wAttn.n, dt: .f16)
                try mtpBatchedMLP.encodeProjection(enc, input: activeNormalized, weight: wAttn,
                                                   output: attnOutSlice, activeRows: activeRows)
                try encodeAttnGateRank1IfNeeded(
                    enc, attn: weights.attn!, x: activeNormalized, y: attnOutSlice,
                    rows: activeRows, yRowStride: wAttn.n,
                    uniformScale: rank1UniformScale, perRowScales: rank1RowScales,
                    emitBarrier: true
                )
            }
            if let mbsa = mbsaOperator, let idxProj = weights.attn?.mbsa?.qkvIdxProj {
                let idxCols = (geometry.kvHeads + 1) * geometry.headDim
                let idxOut = prefixRows(mbsa.idxQKVScratch, rows: activeRows, cols: idxCols, dt: .f16)
                try mtpBatchedMLP.encodeProjection(enc, input: activeNormalized, weight: idxProj,
                                                   output: idxOut, activeRows: activeRows)
            }
        case .hca, .hcaMoe:
            guard let hca = hcaOperator, let wFusedIn = weights.hca?.wFusedIn else {
                throw QWEngineDriverError.state("HCA verification layer missing operator or wFusedIn")
            }
            let fusedInOut = prefixRows(hca.fusedInScratch, rows: activeRows, cols: wFusedIn.n, dt: .f16)
            try mtpBatchedMLP.encodeProjection(enc, input: activeNormalized, weight: wFusedIn,
                                               output: fusedInOut, activeRows: activeRows)
        case .shortConv, .shortConvMoe:
            throw QWEngineDriverError.state("batched MTP verification does not support shortConv layers")
        }
    }

    func encodeVerificationLayerCore(
        _ enc: any MTLComputeCommandEncoder,
        session: QWEngineSession,
        layer: Int,
        weights: LayerW,
        activeNormalized: QWTensorValue,
        checkpoint: QWGDNReplayCheckpoint,
        mtpBatchedTrunk: QWMTPBatchedTrunk,
        mtpBatchedMLP: QWMTPBatchedMLP,
        partials: QWMRegion?,
        activeRows: Int
    ) throws {
        switch weights.kind {
        case .gdn, .gdnMoe:
            try encodeVerificationGDNCore(
                enc, session: session, layer: layer, weights: weights,
                activeNormalized: activeNormalized, checkpoint: checkpoint,
                mtpBatchedTrunk: mtpBatchedTrunk, activeRows: activeRows)
        case .fullAttention, .moe:
            try encodeVerificationAttnCore(
                enc, session: session, layer: layer, weights: weights,
                activeNormalized: activeNormalized, mtpBatchedTrunk: mtpBatchedTrunk,
                mtpBatchedMLP: mtpBatchedMLP, partials: partials, activeRows: activeRows)
        case .hca, .hcaMoe:
            try encodeVerificationHCACore(
                enc, session: session, layer: layer, weights: weights,
                activeNormalized: activeNormalized,
                mtpBatchedTrunk: mtpBatchedTrunk, mtpBatchedMLP: mtpBatchedMLP, activeRows: activeRows)
        case .shortConv, .shortConvMoe:
            throw QWEngineDriverError.state("batched MTP verification does not support shortConv layers")
        }
    }

    private func encodeVerificationGDNCore(
        _ enc: any MTLComputeCommandEncoder,
        session: QWEngineSession,
        layer: Int,
        weights: LayerW,
        activeNormalized: QWTensorValue,
        checkpoint: QWGDNReplayCheckpoint,
        mtpBatchedTrunk: QWMTPBatchedTrunk,
        activeRows: Int
    ) throws {
        let w = weights.gdn!, index = gdnIndexMap[layer]
        let gdnOut = prefixRows(mtpBatchedTrunk.outputInputs, rows: activeRows,
                                cols: geometry.gdnZChannels, dt: .f16)
        if geometry.gdnVectorDecay, let fgb16 = psc.fgb16 {
            let qkvC = geometry.gdnQKVChannels
            let fgbC = w.fgbProj?.n ?? geometry.kdaFgbChannels
            let mergedStride = w.qkvFgbProj?.n ?? 0
            let fgbView: QWTensorValue = mergedStride > 0
                ? QWTensorValue(region: mtpBatchedTrunk.gdnProjection.region,
                                offset: mtpBatchedTrunk.gdnProjection.offset + qkvC * 2,
                                shape: QWTensorShape([(activeRows - 1) * mergedStride + fgbC], .f16))
                : prefixRows(fgb16, rows: activeRows, cols: fgbC, dt: .f16)
            let xStride: Int? = mergedStride > 0 ? mergedStride : nil
            if let fB = w.fB, let gB = w.gB {
                try checkpoint.encodeBatchedKDA(
                    enc, conv: gdnConv, decoder: gdnDecode,
                    layer: index, activeRows: activeRows,
                    gdnProjection: mtpBatchedTrunk.gdnProjection,
                    fgbProjection: fgbView,
                    fBWeight: fB, gBWeight: gB, aLog: w.aLog, dtBias: w.dtBias,
                    convWeight: w.conv, normWeight: w.normW,
                    zScratch: psc.z16,
                    ring: session.ring[index], state: session.rec[index],
                    output: gdnOut,
                    xStride: xStride, fgbRowStride: mergedStride)
            } else {
                try checkpoint.encodeBatchedKDADirect(
                    enc, conv: gdnConv, decoder: gdnDecode,
                    layer: index, activeRows: activeRows,
                    gdnProjection: mtpBatchedTrunk.gdnProjection,
                    fgbProjection: fgbView,
                    ln1: activeNormalized, bProjF16: w.bProjF16,
                    aLog: w.aLog, dtBias: w.dtBias,
                    convWeight: w.conv, normWeight: w.normW,
                    zScratch: psc.z16,
                    ring: session.ring[index], state: session.rec[index],
                    output: gdnOut,
                    xStride: xStride, fgbRowStride: mergedStride)
            }
        } else {
            try checkpoint.encodeBatchedGDN(
                enc, conv: gdnConv, decoder: gdnDecode,
                layer: index, activeRows: activeRows,
                gdnProjection: mtpBatchedTrunk.gdnProjection, controls: mtpBatchedTrunk.controls,
                convWeight: w.conv, normWeight: w.normW,
                ring: session.ring[index], state: session.rec[index],
                output: gdnOut)
        }
    }

    /// Shared LSA sparse threshold for speculative verify windows (`verifyNAX` vs batched decode).
    func mtpVerifySparseThreshold(
        activeRows: Int, kvMode: QWKVMode, sequenceLength: Int, useOnlineKappa: Bool = false
    ) -> Int {
        guard let lsa = lsaOperator else {
            return lsaConfig.denseBypassThreshold(forSequenceLength: sequenceLength)
        }
        return lsa.verifySparseThreshold(
            activeRows: activeRows,
            supportsVerifyNAX: attnDecode?.supportsVerifyNAX ?? false,
            kvBits: kvMode.bitsPerElement,
            hasTiledSparseVerify: attnDecode?.supportsVerifyNAXSparse ?? false,
            sequenceLength: sequenceLength,
            useOnlineKappa: useOnlineKappa
        )
    }

    private func encodeVerificationAttnCore(
        _ enc: any MTLComputeCommandEncoder,
        session: QWEngineSession,
        layer: Int,
        weights: LayerW,
        activeNormalized: QWTensorValue,
        mtpBatchedTrunk: QWMTPBatchedTrunk,
        mtpBatchedMLP: QWMTPBatchedMLP,
        partials: QWMRegion?,
        activeRows: Int
    ) throws {
        let fullAttnIdx = attnIndexMap[layer]
        let views = session.attnKVViews[fullAttnIdx]
        let attnOutCols = weights.attn!.o.k
        let attnOut = prefixRows(mtpBatchedTrunk.outputInputs, rows: activeRows,
                                 cols: attnOutCols, dt: .f16)
        if let mla = mlaOperator, let mlaW = weights.attn?.mla {
            let mropePos = session.mropeSlice(pos: session.position, count: activeRows, mropeLayout: mla.mropeLayout)
            mla.encodeLatentPrepAndPool(
                enc, ln1: activeNormalized, mlaW: mlaW,
                kv: views, fullAttnLayer: fullAttnIdx,
                pos0: session.position, rows: activeRows,
                mropePositions: mropePos)
            enc.memoryBarrier(scope: .buffers)
            let qInView = mla.isDirectQ
                ? activeNormalized
                : prefixRows(mla.qResidScratch, rows: activeRows, cols: mlaW.qBProj.k, dt: .f16)
            let qFullView = prefixRows(mla.mlaQFullScratch, rows: activeRows, cols: mlaW.qBProj.n, dt: .f16)
            try mtpBatchedMLP.encodeProjection(enc, input: qInView, weight: mlaW.qBProj,
                                               output: qFullView, activeRows: activeRows)
            mla.encodeScoreSelectAbsorbAttendAndProjUV(
                enc, mlaW: mlaW, kv: views, attOut: attnOut,
                fullAttnLayer: fullAttnIdx, pos0: session.position, rows: activeRows,
                ln1: activeNormalized, mropePositions: mropePos)
            if let dfly = dflyDrafter, let dfSlot = session.dflySlot {
                let physLayer = geometry.executionPlan.indices.contains(layer) ? geometry.executionPlan[layer] : layer
                dfly.encodeCaptureIndexSnapshot(
                    enc, mla: mla, slot: dfSlot, physicalLayer: physLayer,
                    srcRowOffset: 0, dstSlotOffset: 0, rows: activeRows)
            }
            enc.memoryBarrier(scope: .buffers)
            return
        }
        guard let partials, let attnDecode else {
            throw QWEngineDriverError.state("GQA verification requires shared attention partials and attnDecode")
        }
        let keys = prefixRows(psc.attKR16, rows: activeRows, cols: geometry.kvChannels, dt: .f16)
        let values = prefixRows(psc.attV16, rows: activeRows, cols: geometry.kvChannels, dt: .f16)
        let qgate = prefixRows(psc.attQR16, rows: activeRows, cols: geometry.qProjOut, dt: .f16)
        let qkvCols = weights.attn!.qkvProj.n
        let ropePos = max(0, session.position + session.roundRecord.mropeDelta)
        let pkRope = perKindRopeTables[weights.attn!.layerKind]
        if let pk = pkRope, pk.rotaryDims != geometry.rotaryDims, pk.rotaryDims % 16 != 0 {
            let w = weights.attn!
            let qOut = geometry.qProjOut, kvC = geometry.kvChannels
            let qTmp = prefixRows(psc.attnY16, rows: activeRows, cols: qOut, dt: .f16)
            let kOff = (activeRows * qOut * 2 + 15) & ~15
            let kTmp = QWTensorValue(region: psc.attnY16.region, offset: psc.attnY16.offset + kOff,
                                     shape: QWTensorShape([activeRows * kvC], .f16))
            try mtpBatchedMLP.encodeProjection(enc, input: activeNormalized, weight: w.q, output: qTmp, activeRows: activeRows)
            try mtpBatchedMLP.encodeProjection(enc, input: activeNormalized, weight: w.k, output: kTmp, activeRows: activeRows)
            try mtpBatchedMLP.encodeProjection(enc, input: activeNormalized, weight: w.v, output: values, activeRows: activeRows)
            enc.memoryBarrier(scope: .buffers)
            try FullAttentionLayerKernel.encodePerKindQKNorm(
                enc, driver: self, w: w, qIn: qTmp, kIn: kTmp, vIn: values, rows: activeRows)
            enc.memoryBarrier(scope: .buffers)
            try QWRopeApply.encodeZeroTail(
                enc, hal: hal, x: qTmp, out: qgate, table: pk.table,
                seqLen: activeRows, numHeads: geometry.qHeads, headDim: geometry.headDim,
                rotaryDims: pk.rotaryDims, posOffset: ropePos, zeroTail: false)
            try QWRopeApply.encodeZeroTail(
                enc, hal: hal, x: kTmp, out: keys, table: pk.table,
                seqLen: activeRows, numHeads: geometry.kvHeads, headDim: geometry.headDim,
                rotaryDims: pk.rotaryDims, posOffset: ropePos, zeroTail: false)
        } else {
            let isNoPE = geometry.virtualLayerIsNoPE(layer)
            let attnY = prefixRows(mtpBatchedTrunk.attentionProjection, rows: activeRows, cols: qkvCols, dt: .f16)
            let activeTable = isNoPE ? nil : pkRope.map {
                $0.table.slice(byteOffset: ropePos * $0.rotaryDims * 4, count: activeRows * $0.rotaryDims, dtype: .f32)
            }
            try ropeApply.encodeExtractQK(enc, hal: hal, attnY: attnY,
                qOut: qgate, kOut: keys, vOut: values,
                wq: weights.attn!.wq, wk: weights.attn!.wkTiled,
                qkvBias: weights.attn!.qkvBias,
                positionStart: ropePos, count: activeRows,
                inRowCols: qkvCols,
                customTable: activeTable,
                rotaryDims: isNoPE ? 0 : pkRope?.rotaryDims)
        }
        enc.memoryBarrier(scope: .buffers)
        let layerSW = geometry.virtualLayerSlidingWindow(layer)
        let effSeqLen = session.position + activeRows / 2
        let useOnlineKappa = session.stochastic.map { !$0.config.isGreedy && !$0.config.hasExplicitSeed } ?? false
        let mtpSparseThreshold = mtpVerifySparseThreshold(
            activeRows: activeRows, kvMode: views.k.mode,
            sequenceLength: effSeqLen, useOnlineKappa: useOnlineKappa)
        let isSparseVerify = useOnlineKappa
            ? QWLSARooflineCalibrator.shouldActivateSparse(
                effectiveLength: effSeqLen, threshold: mtpSparseThreshold,
                wasPreviouslySparse: session.lsaWasSparseVerify(rows: activeRows))
            : (effSeqLen >= mtpSparseThreshold)
        let useTiledSparseVerify = attnDecode.supportsVerifyNAXSparse
            ? (QWAttnDecode.verifyNAXMinRows...16).contains(activeRows)
            : (9...16).contains(activeRows)
        if layerSW == 0, let lsa = lsaOperator {
            lsa.encodeIndexAndCluster(enc, qgate: qgate, kIn: keys,
                                      fullAttnLayer: fullAttnIdx,
                                      pos0: session.position, rows: activeRows,
                                      qMode: isSparseVerify ? (useTiledSparseVerify ? .anchor0 : .allRows) : .none)
        }
        if let mbsa = mbsaOperator, let mbsaW = weights.attn?.mbsa,
           session.position + activeRows <= mbsa.maxContext {
            if mbsaW.qkvIdxProj != nil {
                mbsa.encodeIndexPrep(enc, weights: mbsaW, ropeTable: ropeApply.tableTensor,
                                     layerIndex: fullAttnIdx, pos0: session.position, rows: activeRows)
            } else {
                let idxSlice = QWTensorValue(
                    region: mtpBatchedTrunk.attentionProjection.region,
                    offset: mtpBatchedTrunk.attentionProjection.offset + geometry.attnTotalN * 2,
                    shape: QWTensorShape([activeRows * qkvCols - geometry.attnTotalN], .f16))
                mbsa.encodeIndexPrep(enc, weights: mbsaW, ropeTable: ropeApply.tableTensor,
                                     layerIndex: fullAttnIdx, pos0: session.position, rows: activeRows,
                                     qkvSource: idxSlice, qkvRowStrideCols: qkvCols)
            }
        }
        encodePagedKVWrite(enc, kv: views, k: keys, v: values, startPos: session.position, t: activeRows)
        enc.memoryBarrier(scope: .buffers)
        if let mbsa = mbsaOperator, weights.attn?.mbsa != nil,
           session.position + activeRows > mbsa.config.denseEquivalenceTokens,
           session.position + activeRows <= mbsa.maxContext {
            mbsa.encodeSelectAndAttend(
                enc, qgate: qgate, kv: views,
                out: prefixRows(attnOut, rows: activeRows, cols: geometry.qHeads * geometry.headDim, dt: .f16),
                layerIndex: fullAttnIdx, pos0: session.position, rows: activeRows,
                partials: partials)
            enc.memoryBarrier(scope: .buffers)
        } else if layerSW == 0, let lsa = lsaOperator, isSparseVerify {
            lsa.encodeSelectBlocks(enc, fullAttnLayer: fullAttnIdx,
                                   pos0: session.position,
                                   rows: useTiledSparseVerify ? 1 : activeRows,
                                   tiled32: false)
            enc.memoryBarrier(scope: .buffers)
            let budgetCap = lsa.effectiveBudget(
                forSequenceLength: session.position + (useTiledSparseVerify ? 1 : activeRows)) + 640
            let outCols = geometry.qHeads * geometry.headDim
            let blockListTV = lsa.blockList(forFullAttnLayer: fullAttnIdx)
            let blockCountTV = lsa.blockCount(forFullAttnLayer: fullAttnIdx)
            let desiredSplits = kvCache.maxTokensPerSeq > 262_144
                ? QWAttnDecode.maxLongContextSplits : QWAttnDecode.maxSplits
            let splitUnit = max(1, activeRows * QWAttnDecode.decodePartialsBytes(geometry: geometry, maxSplits: 1))
            let maxNAXSplits = min(desiredSplits, max(1, partials.length / splitUnit))
            if attnDecode.supportsVerifyNAXSparse && useTiledSparseVerify {
                let vSplits = QWAttnDecode.verifyNAXSplits(
                    keys: min(session.position + activeRows, budgetCap),
                    kvHeads: geometry.kvHeads, gqaRatio: geometry.gqaRatio,
                    gpuCores: hal.caps.gpuCores, maxSplits: maxNAXSplits)
                try attnDecode.encodeVerifyNAXSparse(
                    enc, qgate: qgate, kv: views, partials: partials,
                    out: prefixRows(attnOut, rows: activeRows, cols: outCols, dt: .f16),
                    blockList: blockListTV, blockCount: blockCountTV,
                    pos: session.position, T: activeRows, splits: vSplits, listStride: lsa.listStride)
                enc.memoryBarrier(scope: .buffers)
            } else if useTiledSparseVerify {
                let runSplits = QWAttnDecode.splits(
                    forKeys: min(session.position + activeRows, budgetCap),
                    kvHeads: geometry.kvHeads, gpuCores: hal.caps.gpuCores)
                try attnDecode.encodeSparseBatched(
                    enc,
                    qgate: qgate, kv: views, knew: keys, vnew: values,
                    partials: partials,
                    out: prefixRows(attnOut, rows: activeRows, cols: outCols, dt: .f16),
                    blockList: QWTensorValue(
                        region: blockListTV.region,
                        offset: blockListTV.offset,
                        shape: QWTensorShape([lsa.listStride], .i32)),
                    blockCount: QWTensorValue(
                        region: blockCountTV.region,
                        offset: blockCountTV.offset,
                        shape: QWTensorShape([1], .i32)),
                    cBase: session.position, T: activeRows, splits: runSplits,
                    listStride: 0, writeKV: false)
                enc.memoryBarrier(scope: .buffers)
            } else {
                var r0 = 0
                while r0 < activeRows {
                    let runSplits = QWAttnDecode.splits(
                        forKeys: min(session.position + r0 + 1, budgetCap),
                        kvHeads: geometry.kvHeads, gpuCores: hal.caps.gpuCores)
                    var r1 = r0 + 1
                    while r1 < activeRows,
                          r1 - r0 < 8,
                          QWAttnDecode.splits(
                              forKeys: min(session.position + r1 + 1, budgetCap),
                              kvHeads: geometry.kvHeads, gpuCores: hal.caps.gpuCores) == runSplits {
                        r1 += 1
                    }
                    let chunk = r1 - r0
                    let fullWindow = (r0 == 0 && chunk == activeRows)
                    let chunkList = fullWindow ? blockListTV : QWTensorValue(
                        region: blockListTV.region,
                        offset: blockListTV.offset + r0 * lsa.listStride * 4,
                        shape: QWTensorShape([chunk * lsa.listStride], .i32))
                    let chunkCount = fullWindow ? blockCountTV : QWTensorValue(
                        region: blockCountTV.region,
                        offset: blockCountTV.offset + r0 * 4,
                        shape: QWTensorShape([chunk], .i32))
                    try attnDecode.encodeSparseBatched(
                        enc,
                        qgate: fullWindow ? qgate : qgate.slice(byteOffset: r0 * geometry.qProjOut * 2, count: chunk * geometry.qProjOut),
                        kv: views,
                        knew: fullWindow ? keys : keys.slice(byteOffset: r0 * geometry.kvChannels * 2, count: chunk * geometry.kvChannels),
                        vnew: fullWindow ? values : values.slice(byteOffset: r0 * geometry.kvChannels * 2, count: chunk * geometry.kvChannels),
                        partials: partials,
                        out: fullWindow ? attnOut : attnOut.slice(byteOffset: r0 * outCols * 2, count: chunk * outCols),
                        blockList: chunkList,
                        blockCount: chunkCount,
                        cBase: session.position + r0, T: chunk, splits: runSplits,
                        listStride: lsa.listStride, writeKV: false)
                    enc.memoryBarrier(scope: .buffers)
                    r0 = r1
                }
            }
        } else if attnDecode.supportsVerifyNAX
            && (QWAttnDecode.denseVerifyNAXMinRows(gqaRatio: geometry.gqaRatio)...16).contains(activeRows)
            && (layerSW > 0 ? min(session.position + activeRows, layerSW) : (session.position + activeRows))
                >= QWAttnDecode.denseVerifyNAXMinKeys {
            let maxKeys = layerSW > 0 ? min(session.position + activeRows, layerSW) : (session.position + activeRows)
            let desiredSplits = kvCache.maxTokensPerSeq > 262_144
                ? QWAttnDecode.maxLongContextSplits : QWAttnDecode.maxSplits
            let splitUnit = max(1, activeRows * QWAttnDecode.decodePartialsBytes(geometry: geometry, maxSplits: 1))
            let maxNAXSplits = min(desiredSplits, max(1, partials.length / splitUnit))
            let vSplits = QWAttnDecode.verifyNAXSplits(
                keys: maxKeys, kvHeads: geometry.kvHeads, gqaRatio: geometry.gqaRatio,
                gpuCores: hal.caps.gpuCores, maxSplits: maxNAXSplits)
            try attnDecode.encodeVerifyNAX(
                enc, qgate: qgate, kv: views, partials: partials,
                out: prefixRows(attnOut, rows: activeRows, cols: geometry.qHeads * geometry.headDim, dt: .f16),
                pos: session.position, T: activeRows, splits: vSplits, slidingWindow: layerSW)
            enc.memoryBarrier(scope: .buffers)
        } else {
            let outCols = geometry.qHeads * geometry.headDim
            let maxShared = max(1, attnDecode.maxSharedPrefixRows ?? 1)
            func keysForRow(_ rowOffset: Int) -> Int {
                let total = session.position + rowOffset + 1
                return layerSW > 0 ? min(total, layerSW) : total
            }
            var r0 = 0
            while r0 < activeRows {
                let runSplits = QWAttnDecode.splits(forKeys: keysForRow(r0), kvHeads: geometry.kvHeads, gpuCores: hal.caps.gpuCores)
                var r1 = r0 + 1
                while r1 < activeRows,
                      r1 - r0 < maxShared,
                      QWAttnDecode.splits(forKeys: keysForRow(r1), kvHeads: geometry.kvHeads, gpuCores: hal.caps.gpuCores) == runSplits {
                    r1 += 1
                }
                let chunk = r1 - r0
                let fullWindow = (r0 == 0 && chunk == activeRows)
                let qChunk = fullWindow ? qgate : qgate.slice(byteOffset: r0 * geometry.qProjOut * 2, count: chunk * geometry.qProjOut)
                let kChunk = fullWindow ? keys : keys.slice(byteOffset: r0 * geometry.kvChannels * 2, count: chunk * geometry.kvChannels)
                let vChunk = fullWindow ? values : values.slice(byteOffset: r0 * geometry.kvChannels * 2, count: chunk * geometry.kvChannels)
                let oChunk = fullWindow ? attnOut : attnOut.slice(byteOffset: r0 * outCols * 2, count: chunk * outCols)
                if chunk == 1 {
                    try attnDecode.encode(
                        enc, qgate: qChunk, kv: views, knew: kChunk, vnew: vChunk,
                        partials: partials, out: oChunk,
                        C: session.position + r0, splits: runSplits,
                        slidingWindow: layerSW)
                } else {
                    try attnDecode.encodeBatched(
                        enc, qgate: qChunk, kv: views, knew: kChunk, vnew: vChunk,
                        partials: partials, out: oChunk,
                        cBase: session.position + r0, T: chunk, splits: runSplits,
                        sharedPrefix: true, slidingWindow: layerSW)
                }
                enc.memoryBarrier(scope: .buffers)
                r0 = r1
            }
        }
    }

    private func encodeVerificationHCACore(
        _ enc: any MTLComputeCommandEncoder,
        session: QWEngineSession,
        layer: Int,
        weights: LayerW,
        activeNormalized: QWTensorValue,
        mtpBatchedTrunk: QWMTPBatchedTrunk,
        mtpBatchedMLP: QWMTPBatchedMLP,
        activeRows: Int
    ) throws {
        guard let hca = hcaOperator, let hcaW = weights.hca, let wQUpGate = hcaW.wQUpGate else {
            throw QWEngineDriverError.state("HCA verification layer missing operator or wQUpGate")
        }
        let p = geometry.executionPlan.indices.contains(layer) ? geometry.executionPlan[layer] : layer
        let hcaIdx = hcaIndexMap[layer]
        hca.encodeInPrepAndCompress(
            enc, hcaW: hcaW, hcaLayer: hcaIdx, pos0: session.position, rows: activeRows, physicalLayer: p)
        enc.memoryBarrier(scope: .buffers)
        let qrView = prefixRows(hca.qrScratch, rows: activeRows, cols: hca.qLoraRank, dt: .f16)
        if hca.learnedIndexerAllocated, let idxWQB = hcaW.indexerWQB, let idxQ = hca.idxQScratch {
            let idxQOut = prefixRows(idxQ, rows: activeRows, cols: idxWQB.n, dt: .f16)
            try mtpBatchedMLP.encodeProjection(enc, input: qrView, weight: idxWQB,
                                               output: idxQOut, activeRows: activeRows)
            enc.memoryBarrier(scope: .buffers)
            hca.encodeLearnedIndexerSelection(
                enc, hcaW: hcaW, ln1: activeNormalized, hcaLayer: hcaIdx,
                pos0: session.position, rows: activeRows, physicalLayer: p)
        }
        let qUpView = prefixRows(hca.qUpGateScratch, rows: activeRows, cols: hca.qUpStride, dt: .f16)
        try mtpBatchedMLP.encodeProjection(enc, input: qrView, weight: wQUpGate,
                                           output: qUpView, activeRows: activeRows)
        let zOut = prefixRows(mtpBatchedTrunk.outputInputs, rows: activeRows,
                              cols: hca.zOutStride, dt: .f16)
        hca.encodeQPrepAttendVHAAndWoA(enc, hcaW: hcaW, zGatedOut: zOut,
                                       hcaLayer: hcaIdx, pos0: session.position, rows: activeRows,
                                       physicalLayer: p)
        enc.memoryBarrier(scope: .buffers)
    }
}
