// DriverBatchDecode+PackedVerify.swift — Layer-major GPU encoding for packed speculative verify.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWHAL
import QWKV
import QWNorm
import QWRope

extension QWEngineDriver {
    func runPackedVerifyPassLocked(
        plans: [PackedSlotPlan],
        totalRows: Int,
        scratch: QWPackedSpecBatchScratch,
        needsFullLogits: Bool = false
    ) throws -> [Int] {
        let arb = gpuTurnArbitrator
        arb?.acquirePrimaryStepSync()
        defer { arb?.releasePrimaryStep() }

        try preparePackedVerifyStorageLocked(plans: plans)
        let window = scratch.verifyWindow
        try stagePackedVerifyInputs(plans: plans, window: window)

        guard let cb = hal.makeUnretainedCommandBuffer() else {
            throw QWEngineDriverError.state("packed verify command buffer")
        }
        try encodePackedGDNBackups(cb, plans: plans, scratch: scratch)
        guard var enc = cb.makeComputeCommandEncoder() else {
            throw QWEngineDriverError.state("packed verify compute encoder")
        }
        hal.touchKeepAlive(enc)
        var encoderEnded = false
        defer { if !encoderEnded { enc.endEncoding() } }
        try encodePackedVerifyLayers(
            &enc, cb: cb, plans: plans, totalRows: totalRows, scratch: scratch
        )
        try window.encodeHead(
            enc, hal: hal, head: head, storage: headStorage,
            q4Head: mtpVerifyHeadQ4 ? mtpDraftHead : nil,
            activeRows: totalRows,
            unrotateForF16Head: hal.weightBasis.rotatesActivations,
            multimaxParams: nil,
            headInput: geometry.useSandwichNorm ? window.normalized : nil,
            softcap: geometry.finalLogitSoftcapping ?? 0.0,
            logitScale: geometry.logitOutputMultiplier,
            greedyArgmaxOnly: !needsFullLogits
        )
        encoderEnded = true
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed, cb.error == nil else {
            recordCommandBufferError(for: cb)
            throw hal.annotatedCommandBufferError(cb, context: "packed speculative verify GPU failure")
        }
        return try window.completedTargets(activeRows: totalRows)
    }

    private func preparePackedVerifyStorageLocked(plans: [PackedSlotPlan]) throws {
        var maxSlotRows = 1
        for plan in plans {
            maxSlotRows = max(maxSlotRows, plan.rowCount)
            let sess = plan.session
            let end = sess.position + plan.rowCount
            try kvCache.validate(sess.kv)
            try maybePrefixPagePressure(session: sess) {
                if end > sess.kv.tokenCapacity {
                    try kvCache.grow(sess.kv, to: end)
                    sess.attnKVViews = try kvCache.layerViewsAll(sess.kv, layers: attnLayers)
                }
                try kvCache.prepareWrites(sess.kv, positions: sess.position..<end)
                if sess.attnKVViews.isEmpty {
                    sess.attnKVViews = try kvCache.layerViewsAll(sess.kv, layers: attnLayers)
                }
            }
        }
        try prepareLSASessionsForBatchStep(plans.map(\.session), extraRows: maxSlotRows)
    }

    private func stagePackedVerifyInputs(plans: [PackedSlotPlan], window: QWVerifyWindow) throws {
        if let table = mtpDeviceEmbedding {
            let dst = table.tokens.contents().assumingMemoryBound(to: Int32.self)
            withExtendedLifetime(table.tokens) {
                for plan in plans {
                    for (r, tok) in plan.inputTokens.enumerated() {
                        dst[plan.rowOffset + r] = Int32(tok)
                    }
                }
            }
        } else {
            for plan in plans {
                for (r, tok) in plan.inputTokens.enumerated() {
                    try copyEmbedRow(tok, to: window.hiddenRow(plan.rowOffset + r))
                }
            }
        }
    }

    private func encodePackedGDNBackups(
        _ cb: any MTLCommandBuffer, plans: [PackedSlotPlan], scratch: QWPackedSpecBatchScratch
    ) throws {
        if geometry.gdnLayerCount > 0 {
            guard let blit = cb.makeBlitCommandEncoder() else {
                throw QWEngineDriverError.state("packed verify GDN backup encoder")
            }
            do {
                for (b, plan) in plans.enumerated() where plan.rowCount >= 2 {
                    try scratch.checkpoints[b].encodeBackup(
                        blit, rec: plan.session.recSlab, ring: plan.session.ringSlab, skipRecCopy: true
                    )
                }
            } catch {
                blit.endEncoding()
                throw error
            }
            blit.endEncoding()
        } else {
            for (b, plan) in plans.enumerated() where plan.rowCount >= 2 {
                try scratch.checkpoints[b].markZeroLayerBackup(
                    rec: plan.session.recSlab, ring: plan.session.ringSlab
                )
            }
        }
    }

    private func encodePackedVerifyLayers(
        _ enc: inout any MTLComputeCommandEncoder,
        cb: any MTLCommandBuffer,
        plans: [PackedSlotPlan],
        totalRows: Int,
        scratch: QWPackedSpecBatchScratch
    ) throws {
        let h = geometry.hidden
        let window = scratch.verifyWindow
        guard let normalized = window.normalized, let mlpRows = window.mlpRows else {
            throw QWEngineDriverError.state("packed verify scratch missing layer-major buffers")
        }
        let trunk = scratch.batchedTrunk
        let mlp = scratch.batchedMLP
        let plan = geometry.executionPlan

        if let table = mtpDeviceEmbedding {
            enc.useResource(table.buffer, usage: .read)
            enc.useResource(table.tokens, usage: .read)
            let hiddenRows = prefixRows(window.hidden, rows: totalRows, cols: h, dt: .f16)
            try table.encodeRows(
                enc, tokensBuffer: table.tokens, tokensByteOffset: 0,
                rows: totalRows, destination: hiddenRows
            )
            if geometry.useUnitEmbedNorm {
                enc.memoryBarrier(scope: .buffers)
                try QWNorm.encodeUnitRMSNorm(
                    enc, hal: hal, x: hiddenRows, out: hiddenRows,
                    rows: totalRows, hidden: h, eps: geometry.rmsEps
                )
            }
            enc.memoryBarrier(scope: .buffers)
        }
        if let firstP = plan.first {
            if let gn = layersW[firstP].gatedNorms, geometry.useSandwichNorm {
                try QWNorm.encodeGatedRMSNorm(
                    enc, hal: hal,
                    x: prefixRows(window.hidden, rows: totalRows, cols: h, dt: .f16),
                    weights: gn.input,
                    out: prefixRows(normalized, rows: totalRows, cols: h, dt: .f16)
                )
            } else {
                try encodeRMSNormFast(enc, x: window.hidden, gamma: layersW[firstP].ln1, out: normalized, rows: totalRows)
            }
            enc.memoryBarrier(scope: .buffers)
        }

        var packedRank1Scales: [Float]? = nil
        if hasRank1Adapters {
            var scales = [Float](repeating: 0, count: totalRows)
            for plan in plans {
                let s = plan.session.rank1AdapterScale
                for r in plan.rowOffset..<(plan.rowOffset + plan.rowCount) {
                    scales[r] = s
                }
            }
            packedRank1Scales = scales
        }
        for (layer, p) in plan.enumerated() {
            let weights = layersW[p]
            let nextP = (layer + 1 < plan.count) ? plan[layer + 1] : nil
            let gamma = nextP.map { layersW[$0].ln1 } ?? finalNorm
            let activeNorm = prefixRows(normalized, rows: totalRows, cols: h, dt: .f16)
            try encodeVerificationLayerInputProjection(
                enc, weights: weights, activeNormalized: activeNorm,
                mtpBatchedTrunk: trunk, mtpBatchedMLP: mlp, activeRows: totalRows,
                rank1RowScales: packedRank1Scales
            )
            enc.memoryBarrier(scope: .buffers)
            switch weights.kind {
            case .gdn, .gdnMoe:
                try encodePackedGDNLayer(enc, plans: plans, layer: layer, weights: weights, scratch: scratch)
            case .fullAttention, .moe:
                try encodePackedAttnLayer(enc, plans: plans, layer: layer, weights: weights, scratch: scratch)
            default:
                throw QWEngineDriverError.state("unsupported layer kind in packed speculative batch")
            }
            try encodePackedLayerPostAttn(
                &enc, cb: cb, layer: layer, physLayer: p, nextP: nextP,
                weights: weights, gamma: gamma, normalized: normalized, mlpRows: mlpRows,
                totalRows: totalRows, scratch: scratch, rank1RowScales: packedRank1Scales
            )
        }
        if !hasSandwichGatedNorm {
            try QWVerifyWindow.encodeCopy(
                enc, hal: hal,
                source: prefixRows(normalized, rows: totalRows, cols: h, dt: .f16),
                destination: prefixRows(window.hidden, rows: totalRows, cols: h, dt: .f16)
            )
            enc.memoryBarrier(scope: .buffers)
        }
        encodePackedFinalDFlashTap(enc, normalized: normalized, totalRows: totalRows, planCount: plan.count)
    }

    private func encodePackedLayerPostAttn(
        _ enc: inout any MTLComputeCommandEncoder,
        cb: any MTLCommandBuffer,
        layer: Int, physLayer p: Int, nextP: Int?,
        weights: LayerW, gamma: QWTensorValue,
        normalized: QWTensorValue, mlpRows: QWTensorValue,
        totalRows: Int, scratch: QWPackedSpecBatchScratch,
        rank1RowScales: [Float]? = nil
    ) throws {
        let h = geometry.hidden
        let window = scratch.verifyWindow
        let trunk = scratch.batchedTrunk
        let mlp = scratch.batchedMLP
        let isGDN = (weights.kind == .gdn || weights.kind == .gdnMoe)
        let outWeight = isGDN ? weights.gdn!.out : weights.attn!.o
        let outCols = isGDN ? geometry.gdnZChannels : weights.attn!.o.k
        try mlp.encodeProjection(
            enc, input: prefixRows(trunk.outputInputs, rows: totalRows, cols: outCols, dt: .f16),
            weight: outWeight, output: mlp.downRows, activeRows: totalRows
        )
        if !isGDN, let attnW = weights.attn {
            try encodeAttnORank1IfNeeded(
                enc, attn: attnW,
                x: prefixRows(trunk.outputInputs, rows: totalRows, cols: outCols, dt: .f16),
                y: prefixRows(mlp.downRows, rows: totalRows, cols: h, dt: .f16),
                rows: totalRows,
                perRowScales: rank1RowScales,
                emitBarrier: true
            )
        }
        if !isGDN, let oBias = weights.attn?.oBias {
            enc.memoryBarrier(scope: .buffers)
            try QWNorm.encodeAddBiasF16(
                enc, hal: hal, x: prefixRows(mlp.downRows, rows: totalRows, cols: h, dt: .f16),
                bias: oBias, rows: totalRows, cols: h
            )
        }
        enc.memoryBarrier(scope: .buffers)
        let moeBridge = canFusePreMoENorm(weights: weights, rows: totalRows) ? window.moeScratch.map {
            (xRot32: prefixRows($0.xRot32, rows: totalRows, cols: h, dt: .f32),
             xPlain32: prefixRows($0.xPlain32, rows: totalRows, cols: h, dt: .f32),
             skipRot32: false)
        } : nil
        if let gn = weights.gatedNorms, geometry.useSandwichNorm {
            try QWNorm.encodeGatedSandwichResidual(
                enc, hal: hal,
                branchOut: prefixRows(mlp.downRows, rows: totalRows, cols: h, dt: .f16),
                residual: prefixRows(window.hidden, rows: totalRows, cols: h, dt: .f16),
                postWeights: gn.postSelfAttn, nextPreWeights: gn.postAttn,
                out: prefixRows(normalized, rows: totalRows, cols: h, dt: .f16),
                xRot32: moeBridge?.xRot32, xPlain32: moeBridge?.xPlain32,
                skipRot32: moeBridge?.skipRot32 ?? false
            )
        } else if geometry.useSandwichNorm, let postAttn = weights.postSelfAttnNorm {
            try QWNorm.encodePostRMSNormSandwichResidual(
                enc, hal: hal,
                residual: prefixRows(window.hidden, rows: totalRows, cols: h, dt: .f16),
                branch: prefixRows(mlp.downRows, rows: totalRows, cols: h, dt: .f16),
                postGamma: postAttn, nextPreGamma: weights.ln2,
                nextOut: prefixRows(normalized, rows: totalRows, cols: h, dt: .f16),
                rows: totalRows, hidden: h,
                postEps: geometry.postNormEps, preEps: geometry.rmsEps,
                postUnitOffset: true, preUnitOffset: true,
                applyFwht32: hal.weightBasis.rotatesActivations
            )
        } else {
            try encodeRMSNormResidualFast(
                enc, x: mlp.downRows, gamma: weights.ln2, out: normalized,
                residual: window.hidden, rows: totalRows, moeBridge: moeBridge
            )
        }
        enc.memoryBarrier(scope: .buffers)
        try encodePackedLayerMLPAndBoundary(
            &enc, cb: cb, layer: layer, physLayer: p, nextP: nextP,
            weights: weights, gamma: gamma, normalized: normalized, mlpRows: mlpRows,
            moeBridge: moeBridge, totalRows: totalRows, scratch: scratch
        )
    }

    private func encodePackedLayerMLPAndBoundary(
        _ enc: inout any MTLComputeCommandEncoder,
        cb: any MTLCommandBuffer,
        layer: Int, physLayer p: Int, nextP: Int?,
        weights: LayerW, gamma: QWTensorValue,
        normalized: QWTensorValue, mlpRows: QWTensorValue,
        moeBridge: (xRot32: QWTensorValue, xPlain32: QWTensorValue, skipRot32: Bool)?,
        totalRows: Int, scratch: QWPackedSpecBatchScratch
    ) throws {
        let h = geometry.hidden
        let window = scratch.verifyWindow
        let mlp = scratch.batchedMLP
        if let moe = weights.moe {
            guard let moeScratch = window.moeScratch, let moeDn32 = window.moeDn32 else {
                throw QWEngineDriverError.state("packed verify MoE scratch is absent")
            }
            try QWMoEChain.encode(
                enc: &enc, hal: hal, moe: moe, s: moeScratch,
                x16: prefixRows(normalized, rows: totalRows, cols: h, dt: .f16),
                dn32: prefixRows(moeDn32, rows: totalRows, cols: h, dt: .f32),
                dn16: prefixRows(mlp.downRows, rows: totalRows, cols: h, dt: .f16),
                rows: totalRows, geometry: geometry, driver: nil, cb: cb, skipOut32: true,
                preBridgedF32: moeBridge.map { (plain: $0.xPlain32, rotated: $0.xRot32) },
                isVerifyWindow: false
            )
            enc.memoryBarrier(scope: .buffers)
        } else {
            let activeMlp = prefixRows(mlpRows, rows: totalRows, cols: geometry.intermediate, dt: .f16)
            let fuseFwht = weights.gu.view.isRotated
                && weights.gu.view.containerKind != .incumbentHQ4G32
                && geometry.intermediate > 0 && (geometry.intermediate % 32 == 0)
            try mlp.encodeGateUp(
                enc, input: prefixRows(normalized, rows: totalRows, cols: h, dt: .f16),
                weight: weights.gu.view, output: activeMlp, activeRows: totalRows,
                fuseFwht32: fuseFwht, swigluClamp: geometry.routedSwiGLUClamp(layer: p)
            )
            if !fuseFwht && weights.down.isRotated {
                encodeFwht32Fast(enc, x: activeMlp)
                enc.memoryBarrier(scope: .buffers)
            }
            try mlp.encodeDown(enc, input: activeMlp, weight: weights.down, activeRows: totalRows)
        }
        if let gn = weights.gatedNorms, geometry.useSandwichNorm {
            let nextGated = nextP.flatMap { layersW[$0].gatedNorms?.input } ?? finalGatedNorm
            try QWNorm.encodeGatedSandwichResidual(
                enc, hal: hal,
                branchOut: prefixRows(mlp.downRows, rows: totalRows, cols: h, dt: .f16),
                residual: prefixRows(window.hidden, rows: totalRows, cols: h, dt: .f16),
                postWeights: gn.postFFN, nextPreWeights: nextGated,
                out: prefixRows(normalized, rows: totalRows, cols: h, dt: .f16)
            )
            enc.memoryBarrier(scope: .buffers)
        } else if geometry.useSandwichNorm, let postFFN = weights.postFFNNorm {
            try QWNorm.encodePostRMSNormSandwichResidual(
                enc, hal: hal,
                residual: prefixRows(window.hidden, rows: totalRows, cols: h, dt: .f16),
                branch: prefixRows(mlp.downRows, rows: totalRows, cols: h, dt: .f16),
                postGamma: postFFN, nextPreGamma: gamma,
                nextOut: prefixRows(normalized, rows: totalRows, cols: h, dt: .f16),
                rows: totalRows, hidden: h,
                postEps: geometry.postNormEps, preEps: geometry.rmsEps,
                postUnitOffset: true, preUnitOffset: true,
                applyFwht32: hal.weightBasis.rotatesActivations
            )
            enc.memoryBarrier(scope: .buffers)
        } else {
            try encodePostMLPLayerBoundary(
                enc, virtualLayer: layer, hasNextLayer: nextP != nil,
                branch: prefixRows(mlp.downRows, rows: totalRows, cols: h, dt: .f16),
                residual: prefixRows(window.hidden, rows: totalRows, cols: h, dt: .f16),
                nextGamma: gamma, outNorm: prefixRows(normalized, rows: totalRows, cols: h, dt: .f16),
                rows: totalRows, rowParallel: true, insertBarriers: true
            )
        }
        if let dflashDrafter {
            let capIdx = dflashDrafter.usesVirtualLayerCapture ? layer : p
            if capIdx < dflashDrafter.targetLayerSlotMap.count {
                let tapSlot = dflashDrafter.targetLayerSlotMap[capIdx]
                if tapSlot >= 0 {
                    dflashDrafter.encodeCaptureTargetHidden(
                        enc, source: window.hidden, srcRowOffset: 0, dstRowOffset: 0,
                        rows: totalRows, slot: tapSlot
                    )
                    enc.memoryBarrier(scope: .buffers)
                }
            }
        }
    }

    private func encodePackedFinalDFlashTap(
        _ enc: any MTLComputeCommandEncoder, normalized: QWTensorValue, totalRows: Int, planCount: Int
    ) {
        guard let dflashDrafter else { return }
        let finalSlot = dflashDrafter.tapCaptureSink.slot(
            forVirtualLayer: planCount, physicalLayer: geometry.numLayers
        )
        guard finalSlot >= 0 else { return }
        dflashDrafter.encodeCaptureTargetHidden(
            enc, source: prefixRows(normalized, rows: totalRows, cols: geometry.hidden, dt: .f16),
            srcRowOffset: 0, dstRowOffset: 0, rows: totalRows, slot: finalSlot
        )
        enc.memoryBarrier(scope: .buffers)
    }

    private func encodePackedGDNLayer(
        _ enc: any MTLComputeCommandEncoder,
        plans: [PackedSlotPlan],
        layer: Int,
        weights: LayerW,
        scratch: QWPackedSpecBatchScratch
    ) throws {
        let w = weights.gdn!
        let gi = gdnIndexMap[layer]
        let trunk = scratch.batchedTrunk
        let gdnN = geometry.gdnTotalN, qkvC = geometry.gdnQKVChannels
        let zC = geometry.gdnZChannels, gdnVH = geometry.gdnVHeads
        for (b, plan) in plans.enumerated() {
            let rCount = plan.rowCount
            let sess = plan.session
            let projSlice = QWTensorValue(
                region: trunk.gdnProjection.region,
                offset: trunk.gdnProjection.offset + plan.rowOffset * gdnN * 2,
                shape: QWTensorShape([rCount * gdnN], .f16)
            )
            let ctrlSlice = QWTensorValue(
                region: trunk.controls.region,
                offset: trunk.controls.offset + plan.rowOffset * 2 * gdnVH * 4,
                shape: QWTensorShape([rCount * 2 * gdnVH], .f32)
            )
            let outSlice = QWTensorValue(
                region: trunk.outputInputs.region,
                offset: trunk.outputInputs.offset + plan.rowOffset * zC * 2,
                shape: QWTensorShape([rCount * zC], .f16)
            )
            if rCount >= 2 {
                try scratch.checkpoints[b].encodeBatchedGDN(
                    enc, conv: gdnConv, decoder: gdnDecode, layer: gi, activeRows: rCount,
                    gdnProjection: projSlice, controls: ctrlSlice,
                    convWeight: w.conv, normWeight: w.normW,
                    ring: sess.ring[gi], state: sess.rec[gi], output: outSlice
                )
            } else {
                let convOut = prefixRows(psc.convY, rows: 1, cols: qkvC, dt: .f16)
                let qkvIn = QWTensorValue(region: projSlice.region, offset: projSlice.offset,
                                          shape: QWTensorShape([qkvC], .f16))
                let zIn = QWTensorValue(region: projSlice.region, offset: projSlice.offset + qkvC * 2,
                                        shape: QWTensorShape([zC], .f16))
                let betaIn = QWTensorValue(region: ctrlSlice.region, offset: ctrlSlice.offset,
                                           shape: QWTensorShape([gdnVH], .f32))
                let glogIn = QWTensorValue(region: ctrlSlice.region, offset: ctrlSlice.offset + gdnVH * 4,
                                           shape: QWTensorShape([gdnVH], .f32))
                try gdnConv.encodeBatchT1WithHeadnorm(
                    enc, x: qkvIn, xStride: gdnN, w: w.conv, bias: nil,
                    y: convOut, yStride: qkvC, rows: 1, stateAt: { _ in sess.ring[gi] }
                )
                enc.memoryBarrier(scope: .buffers)
                try gdnDecode.encodeBatch(
                    enc, y: convOut, yStride: qkvC, betas: betaIn, betasStride: gdnVH,
                    glog: glogIn, glogStride: gdnVH, z: zIn, zStride: gdnN,
                    w: w.normW, o: outSlice, oStride: zC, rows: 1, stateAt: { _ in sess.rec[gi] }
                )
                enc.memoryBarrier(scope: .buffers)
            }
        }
    }

    private func encodePackedAttnLayer(
        _ enc: any MTLComputeCommandEncoder,
        plans: [PackedSlotPlan],
        layer: Int,
        weights: LayerW,
        scratch: QWPackedSpecBatchScratch
    ) throws {
        guard let attnDecode, let partials = scratch.partials else {
            throw QWEngineDriverError.state("packed verify attention requires attnDecode and partials")
        }
        let w = weights.attn!
        let fullAttnIdx = attnIndexMap[layer]
        let layerSW = geometry.virtualLayerSlidingWindow(layer)
        let isNoPE = geometry.virtualLayerIsNoPE(layer)
        for (b, plan) in plans.enumerated() {
            try encodePackedAttnSlot(
                enc, batchIdx: b, plan: plan, fullAttnIdx: fullAttnIdx,
                layerSW: layerSW, isNoPE: isNoPE, weights: w,
                attnDecode: attnDecode, partials: partials, trunk: scratch.batchedTrunk
            )
        }
    }

    private func encodePackedAttnSlot(
        _ enc: any MTLComputeCommandEncoder,
        batchIdx b: Int, plan: PackedSlotPlan, fullAttnIdx: Int,
        layerSW: Int, isNoPE: Bool, weights w: AttnW,
        attnDecode: QWAttnDecode, partials: QWMRegion, trunk: QWMTPBatchedTrunk
    ) throws {
        let rCount = plan.rowCount
        let sess = plan.session
        let pos = sess.position
        let views = sess.attnKVViews[fullAttnIdx]
        let qkvCols = geometry.attnProjTotalN
        let outCols = geometry.qHeads * geometry.headDim
        let attnY = QWTensorValue(
            region: trunk.attentionProjection.region,
            offset: trunk.attentionProjection.offset + plan.rowOffset * qkvCols * 2,
            shape: QWTensorShape([rCount * qkvCols], .f16)
        )
        let attnOut = QWTensorValue(
            region: trunk.outputInputs.region,
            offset: trunk.outputInputs.offset + plan.rowOffset * outCols * 2,
            shape: QWTensorShape([rCount * outCols], .f16)
        )
        let qgate = prefixRows(psc.attQR16, rows: rCount, cols: geometry.qProjOut, dt: .f16)
        let keys = prefixRows(psc.attKR16, rows: rCount, cols: geometry.kvChannels, dt: .f16)
        let values = prefixRows(psc.attV16, rows: rCount, cols: geometry.kvChannels, dt: .f16)
        let ropePos = max(0, pos + sess.roundRecord.mropeDelta)
        try ropeApply.encodeExtractQK(
            enc, hal: hal, attnY: attnY, qOut: qgate, kOut: keys, vOut: values,
            wq: w.wq, wk: w.wkTiled, qkvBias: w.qkvBias,
            positionStart: ropePos, count: rCount, inRowCols: qkvCols,
            customTable: nil, rotaryDims: isNoPE ? 0 : nil
        )
        enc.memoryBarrier(scope: .buffers)

        var sparseSel: (list: QWTensorValue, count: QWTensorValue)? = nil
        if layerSW == 0, let lsa = lsaOperator, let lsaState = sess.lsaBatchState {
            let effSeqLen = pos + rCount / 2
            let thresh = rCount >= 2
                ? mtpVerifySparseThreshold(activeRows: rCount, kvMode: views.k.mode, sequenceLength: effSeqLen)
                : lsa.decodeSparseThreshold(kvBits: views.k.mode.bitsPerElement, sequenceLength: pos)
            let isSparse = rCount >= 2 ? effSeqLen >= thresh : pos >= thresh
            let sel = lsa.encodeBatchSlotIndexAndSelect(
                enc, qgate: qgate, kIn: keys, sessionState: lsaState,
                fullAttnLayer: fullAttnIdx, pos0: pos, slotIndex: b,
                isSparse: isSparse, rows: rCount
            )
            if isSparse { sparseSel = sel }
        }
        try dispatchPackedAttnKernel(
            enc, attnDecode: attnDecode, qgate: qgate, keys: keys, values: values,
            views: views, partials: partials, attnOut: attnOut,
            sparseSel: sparseSel, pos: pos, rCount: rCount, layerSW: layerSW
        )
    }

    private func dispatchPackedAttnKernel(
        _ enc: any MTLComputeCommandEncoder,
        attnDecode: QWAttnDecode, qgate: QWTensorValue, keys: QWTensorValue, values: QWTensorValue,
        views: (k: QWKVLayerView, v: QWKVLayerView), partials: QWMRegion, attnOut: QWTensorValue,
        sparseSel: (list: QWTensorValue, count: QWTensorValue)?,
        pos: Int, rCount: Int, layerSW: Int
    ) throws {
        let denseMinRows = QWAttnDecode.denseVerifyNAXMinRows(gqaRatio: geometry.gqaRatio)
        let denseMaxKeys = layerSW > 0 ? min(pos + rCount, layerSW) : (pos + rCount)
        let useDenseVerifyNAX = sparseSel == nil && rCount >= denseMinRows && attnDecode.supportsVerifyNAX
            && denseMaxKeys >= QWAttnDecode.denseVerifyNAXMinKeys
        let useSparseVerifyNAX = sparseSel != nil && rCount >= QWAttnDecode.verifyNAXMinRows
            && attnDecode.supportsVerifyNAXSparse
        // Shared-prefix batched, dense VerifyNAX, and sparse VerifyNAX all read pre-written KV pages.
        if rCount >= 2 {
            encodePagedKVWrite(enc, kv: views, k: keys, v: values, startPos: pos, t: rCount)
            enc.memoryBarrier(scope: .buffers)
        }
        let desiredSplits = kvCache.maxTokensPerSeq > 262_144
            ? QWAttnDecode.maxLongContextSplits : QWAttnDecode.maxSplits
        let splitUnit = max(1, rCount * QWAttnDecode.decodePartialsBytes(geometry: geometry, maxSplits: 1))
        let maxNAXSplits = min(desiredSplits, max(1, partials.length / splitUnit))
        if let sel = sparseSel, let lsa = lsaOperator {
            let budgetCap = lsa.effectiveBudget(forSequenceLength: pos + (rCount >= 2 ? rCount / 2 : 1)) + 640
            if useSparseVerifyNAX {
                let vSplits = QWAttnDecode.verifyNAXSplits(
                    keys: min(pos + rCount, budgetCap), kvHeads: geometry.kvHeads,
                    gqaRatio: geometry.gqaRatio, gpuCores: hal.caps.gpuCores, maxSplits: maxNAXSplits
                )
                try attnDecode.encodeVerifyNAXSparse(
                    enc, qgate: qgate, kv: views, partials: partials, out: attnOut,
                    blockList: sel.list, blockCount: sel.count,
                    pos: pos, T: rCount, splits: vSplits, listStride: lsa.listStride
                )
            } else if rCount >= 2 {
                let runSplits = min(
                    maxNAXSplits,
                    QWAttnDecode.splits(
                        forKeys: min(pos + rCount, budgetCap),
                        kvHeads: geometry.kvHeads, gpuCores: hal.caps.gpuCores
                    )
                )
                try attnDecode.encodeSparseBatched(
                    enc, qgate: qgate, kv: views, knew: keys, vnew: values,
                    partials: partials, out: attnOut,
                    blockList: sel.list, blockCount: sel.count,
                    cBase: pos, T: rCount, splits: runSplits,
                    listStride: 0, writeKV: false
                )
            } else {
                let runSplits = QWAttnDecode.splits(
                    forKeys: min(pos + 1, budgetCap), kvHeads: geometry.kvHeads, gpuCores: hal.caps.gpuCores
                )
                try attnDecode.encodeSparse(
                    enc, qgate: qgate, kv: views, knew: keys, vnew: values,
                    partials: partials, out: attnOut,
                    blockList: sel.list, blockCount: sel.count,
                    C: pos, splits: runSplits, listStride: lsa.listStride
                )
            }
        } else if useDenseVerifyNAX {
            let maxKeys = layerSW > 0 ? min(pos + rCount, layerSW) : (pos + rCount)
            let vSplits = QWAttnDecode.verifyNAXSplits(
                keys: maxKeys, kvHeads: geometry.kvHeads, gqaRatio: geometry.gqaRatio,
                gpuCores: hal.caps.gpuCores, maxSplits: maxNAXSplits
            )
            try attnDecode.encodeVerifyNAX(
                enc, qgate: qgate, kv: views, partials: partials, out: attnOut,
                pos: pos, T: rCount, splits: vSplits, slidingWindow: layerSW
            )
        } else if rCount >= 2 {
            try encodePackedSharedPrefixDense(
                enc, attnDecode: attnDecode, qgate: qgate, keys: keys, values: values,
                views: views, partials: partials, attnOut: attnOut,
                pos: pos, rCount: rCount, layerSW: layerSW
            )
        } else {
            let maxKeys = layerSW > 0 ? min(pos + 1, layerSW) : (pos + 1)
            let runSplits = QWAttnDecode.splits(
                forKeys: maxKeys, kvHeads: geometry.kvHeads, gpuCores: hal.caps.gpuCores
            )
            try attnDecode.encode(
                enc, qgate: qgate, kv: views, knew: keys, vnew: values,
                partials: partials, out: attnOut, C: pos, splits: runSplits, slidingWindow: layerSW
            )
        }
        enc.memoryBarrier(scope: .buffers)
    }

    private func encodePackedSharedPrefixDense(
        _ enc: any MTLComputeCommandEncoder,
        attnDecode: QWAttnDecode, qgate: QWTensorValue, keys: QWTensorValue, values: QWTensorValue,
        views: (k: QWKVLayerView, v: QWKVLayerView), partials: QWMRegion, attnOut: QWTensorValue,
        pos: Int, rCount: Int, layerSW: Int
    ) throws {
        let outCols = geometry.qHeads * geometry.headDim
        let maxShared = max(1, attnDecode.maxSharedPrefixRows ?? 1)
        func keysForRow(_ rowOffset: Int) -> Int {
            let total = pos + rowOffset + 1
            return layerSW > 0 ? min(total, layerSW) : total
        }
        var r0 = 0
        while r0 < rCount {
            let runSplits = QWAttnDecode.splits(
                forKeys: keysForRow(r0), kvHeads: geometry.kvHeads, gpuCores: hal.caps.gpuCores
            )
            var r1 = r0 + 1
            while r1 < rCount,
                  r1 - r0 < maxShared,
                  QWAttnDecode.splits(
                      forKeys: keysForRow(r1), kvHeads: geometry.kvHeads, gpuCores: hal.caps.gpuCores
                  ) == runSplits {
                r1 += 1
            }
            let chunk = r1 - r0
            let fullWindow = (r0 == 0 && chunk == rCount)
            let qChunk = fullWindow ? qgate : qgate.slice(byteOffset: r0 * geometry.qProjOut * 2, count: chunk * geometry.qProjOut)
            let kChunk = fullWindow ? keys : keys.slice(byteOffset: r0 * geometry.kvChannels * 2, count: chunk * geometry.kvChannels)
            let vChunk = fullWindow ? values : values.slice(byteOffset: r0 * geometry.kvChannels * 2, count: chunk * geometry.kvChannels)
            let oChunk = fullWindow ? attnOut : attnOut.slice(byteOffset: r0 * outCols * 2, count: chunk * outCols)
            if chunk == 1 {
                try attnDecode.encode(
                    enc, qgate: qChunk, kv: views, knew: kChunk, vnew: vChunk,
                    partials: partials, out: oChunk, C: pos + r0, splits: runSplits, slidingWindow: layerSW
                )
            } else {
                try attnDecode.encodeBatched(
                    enc, qgate: qChunk, kv: views, knew: kChunk, vnew: vChunk,
                    partials: partials, out: oChunk,
                    cBase: pos + r0, T: chunk, splits: runSplits, sharedPrefix: true, slidingWindow: layerSW
                )
            }
            if r1 < rCount { enc.memoryBarrier(scope: .buffers) }
            r0 = r1
        }
    }
}
