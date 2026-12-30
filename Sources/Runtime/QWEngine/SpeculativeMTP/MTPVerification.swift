// MTPVerification.swift — QWEngineDriver MTPVerification family (split from QWEngineDriver.swift; same-module extension).
import Foundation
import Darwin
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWNorm
import QWRope
import QWKV
import QWAttn
import QWGDN
import QWHead
import QWMTP
import QWQuant

extension QWEngineDriver {
    func canUseFusedVerifyArgmax(
        owner: QWStochasticSession?,
        isUnconstrained: Bool,
        roundUsedPLD: Bool
    ) -> Bool {
        owner == nil
            && isUnconstrained
            && (roundUsedPLD || effectiveRelaxedMargin == 0)
            && !mtpStageProfiling
            && !mtpVerificationProfiling
    }

    func verifyTokensLocked(_ session: QWEngineSession, tokens: [Int],
                            greedyArgmaxOnly: Bool = false,
                            completed: ((any MTLCommandBuffer) throws -> Void)? = nil) throws -> QWVerifyWindow {
        let (window, _) = try verifyTokensCore(
            session, explicitTokens: tokens, rowCount: tokens.count, pendingToken: nil,
            useDeviceEmbed: (coldEvents == nil && !mtpStageProfiling && !mtpVerificationProfiling)
                ? mtpDeviceEmbedding : nil,
            priorCommitCB: nil, inFlightDraftCBs: [],
            greedyArgmaxOnly: greedyArgmaxOnly,
            completed: completed)
        return window
    }

    func verifyTokensCore(
        _ session: QWEngineSession,
        explicitTokens: [Int]?,
        rowCount: Int,
        pendingToken: Int?,
        useDeviceEmbed: QWMTPEmbeddingTable?,
        priorCommitCB: (any MTLCommandBuffer)?,
        inFlightDraftCBs: [any MTLCommandBuffer],
        greedyArgmaxOnly: Bool = false,
        completed: ((any MTLCommandBuffer) throws -> Void)? = nil
    ) throws -> (window: QWVerifyWindow, resolvedTokens: [Int]) {
        func drainUpstreamCBsReturningError() -> (any Error)? {
            var firstError: (any Error)? = nil
            if let priorCommitCB {
                priorCommitCB.waitUntilCompleted()
                if syncCommitFailure(for: session, cb: priorCommitCB) {
                    firstError = commitFailureError(
                        for: session, cb: priorCommitCB, context: "prior speculative commit GPU failure"
                    )
                }
            } else {
                _ = syncCommitFailure(for: session)
            }
            for cb in inFlightDraftCBs {
                cb.waitUntilCompleted()
                if cb.status != .completed || cb.error != nil {
                    recordCommandBufferError(for: cb)
                    session.stateFailed = true
                    if firstError == nil, cb.error != nil || cb.status == .error {
                        firstError = hal.annotatedCommandBufferError(cb, context: "draft GPU failure")
                    }
                }
            }
            if firstError == nil, session.stateFailed, let commitErr = session.lastCommitError {
                firstError = commitErr
            }
            return firstError
        }
        func drainUpstreamCBsOnError() {
            _ = drainUpstreamCBsReturningError()
        }
        guard verifiedSession == nil, let verifyWindow, let gdnReplayCheckpoint,
              (2...verifyWindow.rows).contains(rowCount), !session.sessionFinished, !session.stateFailed,
              !session.verificationPending, session.trunkHiddenValid,
              session.position > 0, session.position <= ropeRows - rowCount else {
            if let gpuErr = drainUpstreamCBsReturningError() {
                throw gpuErr
            }
            throw QWEngineDriverError.state("verify requires a seeded live session, B=2/3, and available positions")
        }
        do {
            try kvCache.validate(session.kv)
            guard kvCache.written(session.kv) == session.position else {
                throw QWEngineDriverError.state("verify trunk cursor mismatch")
            }
            if let explicitTokens {
                guard explicitTokens.count == rowCount else {
                    throw QWEngineDriverError.state("verify row count mismatch")
                }
                for token in explicitTokens where token < 0 || token >= geometry.vocab {
                    throw QWEngineDriverError.badToken(token)
                }
            } else {
                guard let pendingToken, (0..<geometry.vocab).contains(pendingToken),
                      useDeviceEmbed != nil, !inFlightDraftCBs.isEmpty else {
                    throw QWEngineDriverError.state("async verify requires device embedding and in-flight drafts")
                }
            }
            try claimMLAIndexerState(session)
            let end = session.position + rowCount
            if end > session.kv.tokenCapacity {
                try kvCache.grow(session.kv, to: end)
                session.attnKVViews = try kvCache.layerViewsAll(session.kv, layers: attnLayers)
            }
            try kvCache.prepareWrites(session.kv, positions: session.position..<end)
            if let table = useDeviceEmbed {
                if let explicitTokens {
                    let ids = table.tokens.contents().assumingMemoryBound(to: Int32.self)
                    for (row, token) in explicitTokens.enumerated() {
                        ids[row] = Int32(token)
                    }
                }
            } else if let explicitTokens {
                for (row, token) in explicitTokens.enumerated() {
                    try copyEmbedRow(token, to: verifyWindow.hiddenRow(row))
                }
            }
            if let eg = engramRuntime {
                let egTokens: [Int]
                if let explicitTokens {
                    egTokens = explicitTokens
                } else {
                    for draftCB in inFlightDraftCBs {
                        draftCB.waitUntilCompleted()
                        guard draftCB.status == .completed, draftCB.error == nil else {
                            recordCommandBufferError(for: draftCB)
                            session.stateFailed = true
                            throw hal.annotatedCommandBufferError(draftCB, context: "draft GPU failure")
                        }
                    }
                    let ids = useDeviceEmbed!.tokens.contents().assumingMemoryBound(to: Int32.self)
                    var seq = [pendingToken!]
                    seq.reserveCapacity(rowCount)
                    for idx in 1..<rowCount { seq.append(Int(ids[idx])) }
                    egTokens = seq
                }
                activeEngramPrefetch = eg.beginPrefetch(
                    tokens: egTokens, startPos: session.position,
                    imageMask: nil, state: session.engramState, commit: false)
            }
            defer {
                activeEngramPrefetch?.waitAll()
                activeEngramPrefetch = nil
            }
            guard let cb = hal.makeUnretainedCommandBuffer() else {
                throw QWEngineDriverError.state("verify command buffer")
            }
            let stageProfiler = mtpVerificationProfiling
                ? try QWGPUStageProfiler<QWMTPVerificationStage>(device: hal.device,
                                                                segmentCapacity: geometry.numVirtualLayers * 7 + 3)
                : nil
            let tVerify0 = Self.decodeTraceEnabled ? Date() : nil
            self.activeCB = cb
            self.stepCBs = stageProfiler == nil ? [] : nil
            commandFrame.resetColdTelemetry()
            let finalDFlashSlot = dflashDrafter?.tapCaptureSink.slot(
                forVirtualLayer: geometry.executionPlan.count, physicalLayer: geometry.numLayers) ?? -1
            var dflashPreprojGen: UInt64 = 0
            if let df = dflashDrafter, session.dflashSlot != nil,
               df.canPreprojectContext(rows: rowCount, finalSlotTapped: finalDFlashSlot >= 0) {
                dflashPreprojGen = df.markContextPreprojected(startPosition: session.position, projectedRows: rowCount)
            }
            var finishedCleanly = false
            defer {
                if finishedCleanly {
                    commandFrame.closeActiveEncoder()
                    commandFrame.clearActiveBindings()
                } else {
                    if dflashPreprojGen != 0 {
                        dflashDrafter?.invalidatePreprojectedContext()
                    }
                    commandFrame.abortIncomplete(
                        admission: admission, session: session,
                        includeActiveCB: true, markSessionFailed: true,
                        onDrainUpstream: drainUpstreamCBsOnError)
                }
            }
            verificationGpuMsByStage = nil
            try verifyWindow.encode(cb, hal: hal, head: head,
                                    checkpoint: gdnReplayCheckpoint,
                                    rec: session.recSlab, ring: session.ringSlab,
                                    headStorage: headStorage,
                                    q4Head: mtpVerifyHeadQ4 ? mtpDraftHead : nil,
                                    activeRows: rowCount,
                                    unrotateForF16Head: hal.weightBasis.rotatesActivations,
                                    multimaxParams: multimaxParams,
                                    headInput: geometry.useSandwichNorm ? verifyWindow.normalized : nil,
                                    softcap: geometry.finalLogitSoftcapping ?? 0.0,
                                    logitScale: geometry.logitOutputMultiplier,
                                    greedyArgmaxOnly: greedyArgmaxOnly,
                                    outOfPlaceGDN: gdnReplayCheckpoint.layers > 0,
                                    windowEncoder: {
                                        try self.encodeLayerMajorVerification(
                                            cb, session: session, window: verifyWindow,
                                            checkpoint: gdnReplayCheckpoint, activeRows: rowCount,
                                            deviceEmbedding: useDeviceEmbed,
                                            stageProfiler: stageProfiler)
                                    },
                                    currentCommandBuffer: { self.activeCB ?? cb },
                                    stageProfiler: stageProfiler,
                                    postHeadEncoder: dflashPreprojGen != 0 ? { enc in
                                        guard let df = self.dflashDrafter else { return }
                                        try df.encodeContextProjectionFC(enc, rows: rowCount)
                                        if enc.dispatchType == .concurrent { enc.memoryBarrier(scope: .buffers) }
                                        df.encodeContextProjectionNorm(enc, rows: rowCount)
                                        if enc.dispatchType == .concurrent { enc.memoryBarrier(scope: .buffers) }
                                        try df.encodeContextProjectionKV(enc, rows: rowCount)
                                    } : nil) { _ in }
            let finalCB = self.activeCB ?? cb
            finalCB.commit()
            finalCB.waitUntilCompleted()
            if let priorCommitCB {
                priorCommitCB.waitUntilCompleted()
                if syncCommitFailure(for: session, cb: priorCommitCB) {
                    throw commitFailureError(for: session, cb: priorCommitCB, context: "greedy commit GPU failure")
                }
            } else if syncCommitFailure(for: session) {
                throw commitFailureError(for: session, context: "greedy commit GPU failure")
            }
            for draftCB in inFlightDraftCBs {
                draftCB.waitUntilCompleted()
                guard draftCB.status == .completed, draftCB.error == nil else {
                    recordCommandBufferError(for: draftCB)
                    session.stateFailed = true
                    throw hal.annotatedCommandBufferError(draftCB, context: "draft GPU failure")
                }
            }
            if let f = commandFrame.drainColdEvents(waitUntilIdle: false) {
                throw QWEngineDriverError.state("cold event staging: \(f)")
            }
            commandFrame.flushPendingColdUnloads()
            if let tVerify0 {
                let allCBs = (self.stepCBs ?? []) + [finalCB]
                let gpuUs = Self.gpuBusyMicros(allCBs)
                let wallUs = Date().timeIntervalSince(tVerify0) * 1e6
                FileHandle.standardError.write(Data(String(
                    format: "[verify] pos=%d rows=%d wall=%.2fms gpu_busy=%.2fms cbs=%d cold_stage=%.2fms wait=%.2fms io=%.2fms staged=%d\n",
                    session.position, rowCount, wallUs / 1000, gpuUs / 1000, allCBs.count,
                    decodeTel.coldStageUs / 1000, decodeTel.coldWaitUs / 1000, decodeTel.coldIOUs / 1000, decodeTel.coldStaged).utf8))
            }
            guard finalCB.status == .completed, finalCB.error == nil else {
                recordCommandBufferError(for: finalCB)
                session.stateFailed = true
                throw hal.annotatedCommandBufferError(finalCB, context: "verify GPU failure")
            }
            if let lsa = lsaOperator,
               let stoch = session.stochastic, !stoch.config.isGreedy, !stoch.config.hasExplicitSeed {
                let effSeqLen = session.position + rowCount / 2
                let thr = mtpVerifySparseThreshold(
                    activeRows: rowCount, kvMode: kvMode, sequenceLength: effSeqLen, useOnlineKappa: true)
                let wasSparse = QWLSARooflineCalibrator.shouldActivateSparse(
                    effectiveLength: effSeqLen, threshold: thr,
                    wasPreviouslySparse: session.lsaWasSparseVerify(rows: rowCount))
                session.setLSAWasSparseVerify(wasSparse, rows: rowCount)
                let allCBs = (self.stepCBs ?? []) + [finalCB]
                if coldEvents == nil && allCBs.count == 1 && decodeTel.coldStaged == 0 {
                    let gpuSec = Self.gpuBusyMicros(allCBs) / 1e6
                    lsa.observeRooflineStep(
                        phase: .verify, kvBits: kvMode.bitsPerElement,
                        effectiveLength: effSeqLen, threshold: thr,
                        wasSparse: wasSparse, gpuSeconds: gpuSec, rows: rowCount)
                }
            }
            finishedCleanly = true
            if dflashPreprojGen != 0 {
                dflashDrafter?.armPreprojectedContext(generation: dflashPreprojGen)
            }
            let resolvedTokens: [Int]
            if let explicitTokens {
                resolvedTokens = explicitTokens
            } else {
                let table = useDeviceEmbed!
                let ids = table.tokens.contents().assumingMemoryBound(to: Int32.self)
                var seq: [Int] = []
                seq.reserveCapacity(rowCount)
                seq.append(pendingToken!)
                for idx in 1..<rowCount {
                    let id = Int(ids[idx])
                    guard (0..<geometry.vocab).contains(id) else {
                        throw QWEngineDriverError.state("async device draft invalid token \(id) at row \(idx - 1)")
                    }
                    seq.append(id)
                }
                resolvedTokens = seq
            }
            do {
                if let splitCBs = self.stepCBs, !splitCBs.isEmpty {
                    for splitCB in splitCBs {
                        try completed?(splitCB)
                    }
                }
                try completed?(finalCB)
                if let stageProfiler {
                    let result = try stageProfiler.resolve(
                        totalGpuMicros: QWMTPStageTiming.gpuDurationMs(finalCB) * 1000)
                    let byStage = Dictionary(uniqueKeysWithValues:
                        result.gpuMicrosByStage.map { ($0.key.rawValue, $0.value / 1000) })
                    verificationGpuMsByStage = byStage
                    if Self.decodeTraceEnabled {
                        let parts = QWMTPVerificationStage.allCases.compactMap { st -> String? in
                            guard let ms = byStage[st.rawValue], ms > 0 else { return nil }
                            return String(format: "%@=%.2fms", st.rawValue, ms)
                        }.joined(separator: " ")
                        FileHandle.standardError.write(Data(String(
                            format: "[verify-stages] pos=%d rows=%d total=%.2fms attr=%.2fms %@\n",
                            session.position, rowCount,
                            result.totalGpuMicros / 1000, result.attributedGpuMicros / 1000, parts).utf8))
                    }
                }
            } catch {
                session.stateFailed = true
                throw error
            }
            if !verifyWindow.headStateBox.encodedStochasticVerify {
                do { _ = try verifyWindow.completedTargets(activeRows: rowCount) }
                catch {
                    session.stateFailed = true
                    throw error
                }
            }
            kvCache.markWritten(session.kv, upTo: end)
            session.verificationPending = true
            verifiedSession = session
            verifiedInputs = resolvedTokens
            return (verifyWindow, resolvedTokens)
        } catch {
            drainUpstreamCBsOnError()
            throw error
        }
    }

    /// Reorders independent projection rows, not each row's arithmetic.
    /// GDN executes rows in causal order. Shared attention keeps per-query
    /// causal limits after materializing the complete verification window.
    func encodeLayerMajorVerification(_ cb: any MTLCommandBuffer, session: QWEngineSession,
                                              window: QWVerifyWindow,
                                              checkpoint: QWGDNReplayCheckpoint,
                                              activeRows: Int,
                                              deviceEmbedding: QWMTPEmbeddingTable? = nil,
                                              stageProfiler: QWGPUStageProfiler<QWMTPVerificationStage>? = nil) throws {
        var currentCB = cb
        func makeEncoder(_ stage: QWMTPVerificationStage) throws -> any MTLComputeCommandEncoder {
            let activeBuf = self.activeCB ?? currentCB
            currentCB = activeBuf
            if let stageProfiler {
                let encoder = try stageProfiler.makeEncoder(commandBuffer: activeBuf, stage: stage)
                hal.touchKeepAlive(encoder)
                return encoder
            }
            guard let encoder = activeBuf.makeComputeCommandEncoder() else {
                throw QWEngineDriverError.state("layer-major verification encoder")
            }
            hal.touchKeepAlive(encoder)
            return encoder
        }
        var enc = try makeEncoder(.norm)
        var encoderOpen = true
        self.activeCB = currentCB
        self.activeEnc = enc
        defer {
            if encoderOpen { enc.endEncoding() }
            self.activeEnc = nil
        }
        func beginStage(_ stage: QWMTPVerificationStage) throws {
            guard stageProfiler != nil else { return }
            enc.endEncoding()
            encoderOpen = false
            enc = try makeEncoder(stage)
            encoderOpen = true
            self.activeEnc = enc
        }
        guard (2...window.rows).contains(activeRows) else {
            throw QWEngineDriverError.state("layer-major active row count is invalid")
        }
        let h = geometry.hidden
        guard let normalized = window.normalized,
              let mlpRows = window.mlpRows,
              let mtpBatchedTrunk,
              let mtpBatchedMLP else {
            throw QWEngineDriverError.state("batched trunk verification buffers are absent")
        }
        let partials = mtpSharedAttentionPartials
        let plan = geometry.executionPlan
        var needsEntryBarrier = false
        if let embedTable = deviceEmbedding {
            enc.useResource(embedTable.buffer, usage: .read)
            enc.useResource(embedTable.tokens, usage: .read)
            let hiddenRows = prefixRows(window.hidden, rows: activeRows, cols: h, dt: .f16)
            try embedTable.encodeRows(
                enc, tokensBuffer: embedTable.tokens, tokensByteOffset: 0, rows: activeRows,
                destination: hiddenRows)
            if geometry.useUnitEmbedNorm {
                enc.memoryBarrier(scope: .buffers)
                try QWNorm.encodeUnitRMSNorm(
                    enc, hal: hal, x: hiddenRows, out: hiddenRows,
                    rows: activeRows, hidden: h, eps: geometry.rmsEps)
            }
            needsEntryBarrier = true
        }
        if let firstP = plan.first, layersW[firstP].mhc == nil || geometry.mhcConfig == nil {
            if let gn = layersW[firstP].gatedNorms, geometry.useSandwichNorm {
                try QWNorm.encodeGatedRMSNorm(
                    enc, hal: hal,
                    x: prefixRows(window.hidden, rows: activeRows, cols: h, dt: .f16),
                    weights: gn.input,
                    out: prefixRows(normalized, rows: activeRows, cols: h, dt: .f16))
            } else {
                try encodeRMSNormFast(enc, x: window.hidden, gamma: layersW[firstP].ln1, out: normalized, rows: activeRows)
            }
            needsEntryBarrier = true
        }
        if needsEntryBarrier {
            enc.memoryBarrier(scope: .buffers)
        }
        for (layer, p) in plan.enumerated() {
            let weights = layersW[p]
            let nextP = (layer + 1 < plan.count) ? plan[layer + 1] : nil
            let gamma = nextP.map { layersW[$0].ln1 } ?? finalNorm
            if let mhc = weights.mhc, let mhcCfg = geometry.mhcConfig,
               let mhcStream = window.mhcStream, let mhcControls = window.mhcControls {
                let prevP = layer > 0 ? plan[layer - 1] : -1
                let hasDeferredPrevFFN = (p != mhcCfg.start)
                    && (prevP >= mhcCfg.start && prevP < mhcCfg.end - 1)
                    && !needsFlushBeforeLayer(p)
                if p == mhcCfg.start {
                    try encodeMHCEnter(enc, x: window.hidden, stream: mhcStream, controls: mhcControls, rows: activeRows)
                    enc.memoryBarrier(scope: .buffers)
                }
                try encodeEngramIfNeeded(enc, physicalLayer: p, mhcStream: mhcStream, imageMask: nil, rows: activeRows)
                if dsparkDrafter?.config.captureBeforeLayer == true {
                    encodeDSparkTargetTapIfNeeded(
                        enc, physicalLayer: p, nextPhysicalLayer: nextP,
                        mhcStream: window.mhcStream, mhcControls: window.mhcControls,
                        branchDn16: mtpBatchedMLP.downRows, residualX16: window.hidden,
                        srcRowOffset: 0, dstRowOffset: 0, rows: activeRows, beforeLayer: true)
                }
                let canFuseVerifyPB = mhcSplit != nil
                    && activeRows <= QWMHCSplitRouter.maxRows
                    && geometry.useSandwichNorm
                    && dsparkDrafter == nil
                let prevBranch = hasDeferredPrevFFN
                    ? prefixRows(mtpBatchedMLP.downRows, rows: activeRows, cols: h, dt: .f16)
                    : nil
                let preAttnPBGamma = (hasDeferredPrevFFN && canFuseVerifyPB && prevP >= 0)
                    ? layersW[prevP].postFFNNorm : nil
                try encodeMHCRouterNorm(enc, stream: mhcStream, w: mhc.attnW, b: mhc.attnB,
                                        gamma: weights.ln1, controls: mhcControls, out: normalized,
                                        rows: activeRows, mergeBranchOut: prevBranch,
                                        postBranchGamma: preAttnPBGamma, postBranchEps: geometry.postNormEps)
                enc.memoryBarrier(scope: .buffers)
            } else if dsparkDrafter?.config.captureBeforeLayer == true {
                encodeDSparkTargetTapIfNeeded(
                    enc, physicalLayer: p, nextPhysicalLayer: nextP,
                    mhcStream: window.mhcStream, mhcControls: window.mhcControls,
                    branchDn16: mtpBatchedMLP.downRows, residualX16: window.hidden,
                    srcRowOffset: 0, dstRowOffset: 0, rows: activeRows, beforeLayer: true)
            }
            try beginStage(.inputProjection)
            let activeNormalized = prefixRows(normalized, rows: activeRows, cols: h, dt: .f16)
            let isGDN = (weights.kind == .gdn || weights.kind == .gdnMoe)
            try encodeVerificationLayerInputProjection(
                enc, weights: weights, activeNormalized: activeNormalized,
                mtpBatchedTrunk: mtpBatchedTrunk, mtpBatchedMLP: mtpBatchedMLP,
                activeRows: activeRows,
                rank1UniformScale: session.rank1AdapterScale)
            try beginStage(isGDN ? .gdn : .attention)
            try encodeVerificationLayerCore(
                enc, session: session, layer: layer, weights: weights,
                activeNormalized: activeNormalized,
                checkpoint: checkpoint, mtpBatchedTrunk: mtpBatchedTrunk,
                mtpBatchedMLP: mtpBatchedMLP, partials: partials,
                activeRows: activeRows)
            try beginStage(.outputProjection)
            let weight: QWWeightView
            let outCols: Int
            switch weights.kind {
            case .gdn, .gdnMoe:
                weight = weights.gdn!.out
                outCols = geometry.gdnZChannels
            case .hca, .hcaMoe:
                guard let hca = hcaOperator, let woB = weights.hca?.woB else {
                    throw QWEngineDriverError.state("HCA verification layer missing operator or woB")
                }
                weight = woB
                outCols = hca.zOutStride
            case .fullAttention, .moe:
                weight = weights.attn!.o
                outCols = weights.attn!.o.k
            case .shortConv, .shortConvMoe:
                throw QWEngineDriverError.state("batched MTP verification does not support shortConv layers")
            }
            try mtpBatchedMLP.encodeProjection(enc,
                input: prefixRows(mtpBatchedTrunk.outputInputs, rows: activeRows,
                                  cols: outCols, dt: .f16),
                weight: weight, output: mtpBatchedMLP.downRows,
                activeRows: activeRows)
            if (weights.kind == .fullAttention || weights.kind == .moe), let attnW = weights.attn {
                try encodeAttnORank1IfNeeded(
                    enc, attn: attnW,
                    x: prefixRows(mtpBatchedTrunk.outputInputs, rows: activeRows, cols: outCols, dt: .f16),
                    y: prefixRows(mtpBatchedMLP.downRows, rows: activeRows, cols: h, dt: .f16),
                    rows: activeRows,
                    uniformScale: session.rank1AdapterScale,
                    emitBarrier: true
                )
            }
            if (weights.kind == .fullAttention || weights.kind == .moe),
               let oBias = weights.attn?.oBias {
                enc.memoryBarrier(scope: .buffers)
                try QWNorm.encodeAddBiasF16(enc, hal: hal,
                    x: prefixRows(mtpBatchedMLP.downRows, rows: activeRows, cols: h, dt: .f16),
                    bias: oBias, rows: activeRows, cols: h)
                enc.memoryBarrier(scope: .buffers)
            }
            try beginStage(.norm)
            let moeBridge = canFusePreMoENorm(weights: weights, rows: activeRows) ? window.moeScratch.map {
                (xRot32: prefixRows($0.xRot32, rows: activeRows, cols: h, dt: .f32),
                 xPlain32: prefixRows($0.xPlain32, rows: activeRows, cols: h, dt: .f32),
                 skipRot32: false)
            } : nil
            if let mhc = weights.mhc, geometry.mhcConfig != nil,
               let mhcStream = window.mhcStream, let mhcControls = window.mhcControls {
                let attnBranch = prefixRows(mtpBatchedMLP.downRows, rows: activeRows, cols: h, dt: .f16)
                let fusePostAttn = mhcSplit != nil && activeRows <= QWMHCSplitRouter.maxRows
                    && geometry.useSandwichNorm && dsparkDrafter == nil && weights.postSelfAttnNorm != nil
                enc.memoryBarrier(scope: .buffers)
                if !fusePostAttn, geometry.useSandwichNorm, let postAttn = weights.postSelfAttnNorm {
                    if enc.dispatchType == .concurrent { enc.memoryBarrier(scope: .buffers) }
                    try QWNorm.encodeArbitraryRMSNorm(
                        enc, hal: hal, x: attnBranch, gamma: postAttn, out: attnBranch,
                        rows: activeRows, hidden: h, eps: geometry.postNormEps, hasUnitOffset: true)
                    if enc.dispatchType == .concurrent { enc.memoryBarrier(scope: .buffers) }
                }
                try encodeMHCRouterNorm(enc, stream: mhcStream, w: mhc.ffnW, b: mhc.ffnB,
                                        gamma: weights.ln2, controls: mhcControls, out: normalized,
                                        rows: activeRows,
                                        mergeBranchOut: attnBranch,
                                        moeBridge: moeBridge,
                                        postBranchGamma: fusePostAttn ? weights.postSelfAttnNorm : nil,
                                        postBranchEps: geometry.postNormEps)
                enc.memoryBarrier(scope: .buffers)
            } else if let gn = weights.gatedNorms, geometry.useSandwichNorm {
                try QWNorm.encodeGatedSandwichResidual(
                    enc, hal: hal,
                    branchOut: prefixRows(mtpBatchedMLP.downRows, rows: activeRows, cols: h, dt: .f16),
                    residual: prefixRows(window.hidden, rows: activeRows, cols: h, dt: .f16),
                    postWeights: gn.postSelfAttn, nextPreWeights: gn.postAttn,
                    out: prefixRows(normalized, rows: activeRows, cols: h, dt: .f16),
                    xRot32: moeBridge?.xRot32, xPlain32: moeBridge?.xPlain32,
                    skipRot32: moeBridge?.skipRot32 ?? false)
                enc.memoryBarrier(scope: .buffers)
            } else if geometry.useSandwichNorm,
                      let postAttn = weights.postSelfAttnNorm {
                try QWNorm.encodePostRMSNormSandwichResidual(
                    enc, hal: hal,
                    residual: prefixRows(window.hidden, rows: activeRows, cols: h, dt: .f16),
                    branch: prefixRows(mtpBatchedMLP.downRows, rows: activeRows, cols: h, dt: .f16),
                    postGamma: postAttn, nextPreGamma: weights.ln2,
                    nextOut: prefixRows(normalized, rows: activeRows, cols: h, dt: .f16),
                    rows: activeRows, hidden: h,
                    postEps: geometry.postNormEps, preEps: geometry.rmsEps,
                    postUnitOffset: true, preUnitOffset: true,
                    applyFwht32: hal.weightBasis.rotatesActivations)
                enc.memoryBarrier(scope: .buffers)
            } else {
                try encodeRMSNormResidualFast(enc, x: mtpBatchedMLP.downRows, gamma: weights.ln2,
                    out: normalized, residual: window.hidden, rows: activeRows, moeBridge: moeBridge)
                enc.memoryBarrier(scope: .buffers)
            }
            if let moe = weights.moe {
                guard let moeScratch = window.moeScratch, let moeDn32 = window.moeDn32 else {
                    throw QWEngineDriverError.state("MTP verification MoE scratch is absent")
                }
                try beginStage(.mlpGateUp)
                try beginStage(.mlpDown)
                self.activeCB = currentCB
                self.activeEnc = enc
                try QWMoEChain.encode(
                    enc: &enc, hal: hal, moe: moe, s: moeScratch,
                    x16: prefixRows(normalized, rows: activeRows, cols: h, dt: .f16),
                    dn32: prefixRows(moeDn32, rows: activeRows, cols: h, dt: .f32),
                    dn16: prefixRows(mtpBatchedMLP.downRows, rows: activeRows, cols: h, dt: .f16),
                    rows: activeRows, geometry: geometry, driver: self, skipOut32: true,
                    preBridgedF32: moeBridge.map { (plain: $0.xPlain32, rotated: $0.xRot32) },
                    isVerifyWindow: true)
                if let active = self.activeEnc { enc = active }
                if let activeBuf = self.activeCB { currentCB = activeBuf }
                enc.memoryBarrier(scope: .buffers)
            } else {
                try beginStage(.mlpGateUp)
                let activeMlpRows = prefixRows(mlpRows, rows: activeRows,
                                               cols: geometry.intermediate, dt: .f16)
                let fuseFwht = weights.gu.view.isRotated
                    && weights.gu.view.containerKind != .incumbentHQ4G32
                    && geometry.intermediate > 0 && (geometry.intermediate % 32 == 0)
                try mtpBatchedMLP.encodeGateUp(enc,
                    input: prefixRows(normalized, rows: activeRows, cols: h, dt: .f16),
                    weight: weights.gu.view,
                    output: activeMlpRows,
                    activeRows: activeRows,
                    fuseFwht32: fuseFwht,
                    swigluClamp: geometry.routedSwiGLUClamp(layer: p))
                if !fuseFwht && weights.down.isRotated {
                    encodeFwht32Fast(enc, x: activeMlpRows)
                    enc.memoryBarrier(scope: .buffers)
                }
                try beginStage(.mlpDown)
                try mtpBatchedMLP.encodeDown(enc,
                    input: activeMlpRows,
                    weight: weights.down, activeRows: activeRows)
            }
            try beginStage(.norm)
            if let _ = weights.mhc, let mhcCfg = geometry.mhcConfig,
               let mhcStream = window.mhcStream, let mhcControls = window.mhcControls {
                let isLeave = (p == mhcCfg.end - 1)
                let nextIsMHC = nextP.map { $0 >= mhcCfg.start && $0 < mhcCfg.end } ?? false
                let deferPostFFN = !isLeave && nextIsMHC && (nextP != mhcCfg.start)
                    && !(nextP.map { needsFlushBeforeLayer($0) } ?? false)
                let fuseDeferredPostFFN = deferPostFFN && mhcSplit != nil
                    && activeRows <= QWMHCSplitRouter.maxRows
                    && geometry.useSandwichNorm && dsparkDrafter == nil && weights.postFFNNorm != nil
                if !fuseDeferredPostFFN, geometry.useSandwichNorm, let postFFN = weights.postFFNNorm {
                    let mlpBranch = prefixRows(mtpBatchedMLP.downRows, rows: activeRows, cols: h, dt: .f16)
                    if enc.dispatchType == .concurrent { enc.memoryBarrier(scope: .buffers) }
                    try QWNorm.encodeArbitraryRMSNorm(
                        enc, hal: hal, x: mlpBranch, gamma: postFFN, out: mlpBranch,
                        rows: activeRows, hidden: h, eps: geometry.postNormEps, hasUnitOffset: true)
                    if enc.dispatchType == .concurrent { enc.memoryBarrier(scope: .buffers) }
                }
                if !deferPostFFN {
                    enc.memoryBarrier(scope: .buffers)
                    if isLeave, mhcCfg.hasExitHead, let exitH = mhcExitHead {
                        try encodeMHCMerge(enc, stream: mhcStream, branchOut: mtpBatchedMLP.downRows,
                                           controls: mhcControls, xOut: window.hidden,
                                           nextGamma: gamma, nextNormOut: normalized,
                                           rows: activeRows, isLeave: false, sinkhornIters: mhcCfg.iterations,
                                           hasNextNorm: false)
                        enc.memoryBarrier(scope: .buffers)
                        try encodeMHCExitHead(enc, stream: mhcStream, headW: exitH.headW, headB: exitH.headB,
                                              normGamma: gamma, outNorm: normalized,
                                              rows: activeRows, applyNorm: true)
                    } else {
                        try encodeMHCMerge(enc, stream: mhcStream, branchOut: mtpBatchedMLP.downRows,
                                           controls: mhcControls, xOut: window.hidden,
                                           nextGamma: gamma, nextNormOut: normalized,
                                           rows: activeRows, isLeave: isLeave, sinkhornIters: mhcCfg.iterations,
                                           hasNextNorm: isLeave)
                    }
                    enc.memoryBarrier(scope: .buffers)
                }
            } else if let gn = weights.gatedNorms, geometry.useSandwichNorm {
                let nextGated = nextP.flatMap { layersW[$0].gatedNorms?.input } ?? finalGatedNorm
                try QWNorm.encodeGatedSandwichResidual(
                    enc, hal: hal,
                    branchOut: prefixRows(mtpBatchedMLP.downRows, rows: activeRows, cols: h, dt: .f16),
                    residual: prefixRows(window.hidden, rows: activeRows, cols: h, dt: .f16),
                    postWeights: gn.postFFN, nextPreWeights: nextGated,
                    out: prefixRows(normalized, rows: activeRows, cols: h, dt: .f16))
                enc.memoryBarrier(scope: .buffers)
            } else if geometry.useSandwichNorm,
                      let postFFN = weights.postFFNNorm {
                try QWNorm.encodePostRMSNormSandwichResidual(
                    enc, hal: hal,
                    residual: prefixRows(window.hidden, rows: activeRows, cols: h, dt: .f16),
                    branch: prefixRows(mtpBatchedMLP.downRows, rows: activeRows, cols: h, dt: .f16),
                    postGamma: postFFN, nextPreGamma: gamma,
                    nextOut: prefixRows(normalized, rows: activeRows, cols: h, dt: .f16),
                    rows: activeRows, hidden: h,
                    postEps: geometry.postNormEps, preEps: geometry.rmsEps,
                    postUnitOffset: true, preUnitOffset: true,
                    applyFwht32: hal.weightBasis.rotatesActivations)
                enc.memoryBarrier(scope: .buffers)
            } else {
                try encodePostMLPLayerBoundary(
                    enc,
                    virtualLayer: layer,
                    hasNextLayer: nextP != nil,
                    branch: prefixRows(mtpBatchedMLP.downRows, rows: activeRows, cols: h, dt: .f16),
                    residual: prefixRows(window.hidden, rows: activeRows, cols: h, dt: .f16),
                    nextGamma: gamma,
                    outNorm: prefixRows(normalized, rows: activeRows, cols: h, dt: .f16),
                    rows: activeRows, rowParallel: true, insertBarriers: true)
            }
            if dsparkDrafter != nil, dsparkDrafter?.config.captureBeforeLayer != true {
                encodeDSparkTargetTapIfNeeded(
                    enc, physicalLayer: p, nextPhysicalLayer: nextP,
                    mhcStream: window.mhcStream, mhcControls: window.mhcControls,
                    branchDn16: mtpBatchedMLP.downRows, residualX16: window.hidden,
                    srcRowOffset: 0, dstRowOffset: 0, rows: activeRows)
            }
            if let dflashDrafter {
                let captureIdx = dflashDrafter.usesVirtualLayerCapture ? layer : p
                if captureIdx < dflashDrafter.targetLayerSlotMap.count {
                    let slot = dflashDrafter.targetLayerSlotMap[captureIdx]
                    if slot >= 0 {
                        if let _ = weights.mhc, let mhcCfg = geometry.mhcConfig,
                           let mhcStream = window.mhcStream, let mhcControls = window.mhcControls {
                            let isLeave = (p == mhcCfg.end - 1)
                            let nextIsMHC = nextP.map { $0 >= mhcCfg.start && $0 < mhcCfg.end } ?? false
                            let deferPostFFN = !isLeave && nextIsMHC && (nextP != mhcCfg.start)
                                && !(nextP.map { needsFlushBeforeLayer($0) } ?? false)
                            if deferPostFFN { enc.memoryBarrier(scope: .buffers) }
                            dflashDrafter.encodeCaptureHCTargetHidden(
                                enc, base: mhcStream, srcRowOffset: 0, dstRowOffset: 0, rows: activeRows,
                                slot: slot, hc: mhcCfg.streams,
                                deferredInject: deferPostFFN
                                    ? (src: mtpBatchedMLP.downRows, inj: mhcControls, isMHC: true) : nil)
                        } else {
                            dflashDrafter.encodeCaptureTargetHidden(
                                enc, source: window.hidden, srcRowOffset: 0, dstRowOffset: 0, rows: activeRows, slot: slot)
                        }
                        enc.memoryBarrier(scope: .buffers)
                    }
                }
            }
        }
        if !hasSandwichGatedNorm {
            try QWVerifyWindow.encodeCopy(enc, hal: hal,
                source: prefixRows(normalized, rows: activeRows, cols: h, dt: .f16),
                destination: prefixRows(window.hidden, rows: activeRows, cols: h, dt: .f16))
            enc.memoryBarrier(scope: .buffers)
        }
        if let dflashDrafter {
            let finalSlot = dflashDrafter.tapCaptureSink.slot(
                forVirtualLayer: plan.count, physicalLayer: geometry.numLayers)
            if finalSlot >= 0 {
                dflashDrafter.encodeCaptureTargetHidden(
                    enc, source: prefixRows(normalized, rows: activeRows, cols: h, dt: .f16),
                    srcRowOffset: 0, dstRowOffset: 0, rows: activeRows, slot: finalSlot)
                enc.memoryBarrier(scope: .buffers)
            }
        }
    }

}
