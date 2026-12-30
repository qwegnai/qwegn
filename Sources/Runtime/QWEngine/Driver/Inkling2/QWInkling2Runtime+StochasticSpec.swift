// QWInkling2Runtime+StochasticSpec.swift — Variational, stochastic & weight-free PLD speculative decode.
import Foundation
import Metal
import QWCore
import QWHead
import QWMTP

extension QWInkling2Runtime {
    static func canSpeculate(constraint: (any QWTokenConstraint)?) -> Bool {
        guard let constraint else { return true }
        if constraint.isUnconstrainedNow { return true }
        return QWConstrainedSpeculationGate.isEnabled && constraint.allowsSpeculation
    }

    static func loopPenaltyHistory(
        baseRecent: [Int],
        baseActive: [Int],
        draftPrefix: ArraySlice<Int>,
        vocab: Int
    ) -> [Int] {
        guard !draftPrefix.isEmpty else { return baseActive }
        var window = baseRecent
        var active = baseActive
        for token in draftPrefix {
            recordGeneratedTokenForPenalty(token, vocab: vocab, recentGenerated: &window, activeLoopTokens: &active)
        }
        return active
    }

    func consumeResolvedRound(
        _ resolution: QWSpeculativeRoundResolver.Resolution, vocab: Int, effectiveMaxNew: Int,
        stopIDs: Set<Int>, constraint: (any QWTokenConstraint)? = nil, usePenalty: Bool,
        recentGeneratedForPenalty: inout [Int], penaltyHistory: inout [Int],
        history: inout [Int], generated: inout [Int], stopTokenID: inout Int?,
        onStopToken: ((Int) -> Void)?, onToken: ((Int) -> Bool)?
    ) throws -> (accepted: Int, emitted: Int, stopped: Bool, cancelled: Bool) {
        var accepted = 0, emitted = 0, stopped = false, cancelled = false
        func emit(_ tok: Int) throws -> EmittedTokenOutcome {
            try consumeSpeculativeToken(
                tok, vocab: vocab, stopIDs: stopIDs, constraint: constraint, usePenalty: usePenalty,
                recentGeneratedForPenalty: &recentGeneratedForPenalty, penaltyHistory: &penaltyHistory,
                history: &history, generated: &generated, stopTokenID: &stopTokenID,
                onStopToken: onStopToken, onToken: onToken)
        }
        for idx in 0..<resolution.tokens.count {
            let outcome = try emit(resolution.tokens[idx])
            if outcome == .stopped { stopped = true; break }
            emitted += 1
            if idx < resolution.acceptedDrafts { accepted += 1 }
            if outcome == .cancelled { cancelled = true; break }
            if generated.count >= effectiveMaxNew { break }
        }
        if !stopped && !cancelled && resolution.stopped, let stopTok = resolution.stoppedToken {
            if try emit(stopTok) == .stopped { stopped = true }
        }
        return (accepted, emitted, stopped, cancelled)
    }

    func activeMoESpecBudget(verifyRows: Int) -> Int {
        guard verifyRows > 1, geometry.numExperts > 0, geometry.expertsPerTok > 0 else { return 0 }
        if let raw = ProcessInfo.processInfo.environment["QW_MOE_SPEC_EXPERT_BUDGET"] {
            if raw.lowercased() == "auto" {
                return QWMTPAdaptiveDepth.moeSpecDraftExpertBudget(geometry: geometry, verifyRows: verifyRows)
            }
            if let explicit = Int(raw), explicit > 0 {
                return QWMTPAdaptiveDepth.moeSpecDraftExpertBudget(
                    geometry: geometry, verifyRows: verifyRows, explicitBudget: explicit)
            }
        }
        if configuredMoESpecBudget > 0 {
            return QWMTPAdaptiveDepth.moeSpecDraftExpertBudget(
                geometry: geometry, verifyRows: verifyRows, explicitBudget: configuredMoESpecBudget)
        }
        return 0
    }

    static func resolveSpeculativeMargin(
        request: QWGenerationRequest,
        configuredRelaxedMargin: Double,
        configuredRelaxedMinProb: Double
    ) -> (margin: Float, minLogProb: Float) {
        let reqBackend = request.speculative.mtpBackend?.lowercased()
        let margin: Float = {
            if request.sampling.hasExplicitSeed { return 0 }
            if reqBackend == "variational" || reqBackend == "relaxed" || reqBackend == "plm" {
                return Float(max(0.0, request.speculative.mtpRelaxedMargin))
            }
            if reqBackend == "standard" || reqBackend == "dflash2" || reqBackend == "dspine" || reqBackend == "dspark" { return 0 }
            return Float(max(0.0, configuredRelaxedMargin))
        }()
        let minProbRaw: Double = (reqBackend != nil)
            ? request.speculative.mtpRelaxedMinProb
            : (configuredRelaxedMinProb > 0 ? configuredRelaxedMinProb : request.speculative.mtpRelaxedMinProb)
        let minLogProb: Float = (margin > 0 && minProbRaw > 0) ? Float(log(min(1.0, minProbRaw))) : -.infinity
        return (margin, minLogProb)
    }

    func resolveSpeculativeMargin(request: QWGenerationRequest) -> (margin: Float, minLogProb: Float) {
        Self.resolveSpeculativeMargin(
            request: request,
            configuredRelaxedMargin: configuredRelaxedMargin,
            configuredRelaxedMinProb: configuredRelaxedMinProb
        )
    }

    private func makeGreedyStochasticVerifyRequest(
        drafts: [Int],
        roundMargin: Float,
        constraint: (any QWTokenConstraint)?,
        sampler: QWSampler,
        stream: QWMTPRandomStream?,
        usePenalty: Bool,
        recentGeneratedForPenalty: [Int],
        penaltyHistory: [Int]
    ) throws -> FNGPUStochasticVerifyRequest? {
        let V = ink2.unpaddedVocabSize
        let cfg = sampler.config
        guard !cfg.isGreedy, roundMargin == 0, constraint == nil,
              cfg.uniformVersion == .upper24, !drafts.isEmpty,
              drafts.count <= session.greedyProposals.maxRows,
              let sel = session.tokenSelector,
              drafts.count + 1 <= sel.maxRows,
              let stream else {
            return nil
        }
        var repByRow: [[Int]] = []
        if usePenalty {
            repByRow.reserveCapacity(1 + drafts.count)
            for row in 0...drafts.count {
                let rep = Self.loopPenaltyHistory(
                    baseRecent: recentGeneratedForPenalty,
                    baseActive: penaltyHistory,
                    draftPrefix: drafts.prefix(row),
                    vocab: V
                )
                guard rep.count <= QWTokenSelector.maxRepetitionTokens else { return nil }
                repByRow.append(rep)
            }
        }
        try session.greedyProposals.stageGreedyProposals(drafts, vocabulary: V)
        let lcWin = try stream.beginLCRound(drafts: drafts.count, maxDrafts: max(15, drafts.count))
        let effTopK = cfg.topK > 0 ? min(cfg.topK, V) : V
        return FNGPUStochasticVerifyRequest(
            draftProposals: session.greedyProposals,
            draftCount: drafts.count,
            params: QWStochasticSelectionParams(
                temperature: cfg.temperature, topK: effTopK, topP: cfg.topP,
                repetitionPenalty: cfg.repetitionPenalty,
                seed: stream.seed, philoxOffsetBase: lcWin.start
            ),
            repetitionHistoryByRow: repByRow
        )
    }

    func runFlexibleSpeculativeDecode(
        dspark: QWInkling2DSpark?,
        requestedDrafts: Int,
        allowPLD: Bool = true,
        sampler: QWSampler,
        constraint: (any QWTokenConstraint)? = nil,
        allowedScratch: inout [Int],
        effectiveMargin: Float,
        minLogProb: Float,
        promptTokens: [Int],
        pos: inout Int,
        effectiveMaxNew: Int,
        stopIDs: Set<Int>,
        generated: inout [Int],
        recentGeneratedForPenalty: inout [Int],
        penaltyHistory: inout [Int],
        stepMs: inout [Double],
        stepCounts: inout [Int],
        stopTokenID: inout Int?,
        onToken: ((Int) -> Bool)?,
        onStopToken: ((Int) -> Void)?,
        profiler: QWInkling2Profiler? = nil
    ) throws -> (stats: SpeculativeStats, finished: Bool) {
        let clock = ContinuousClock()
        let V = ink2.unpaddedVocabSize
        let logitsPtr = session.logitsF32Buf.contents().assumingMemoryBound(to: Float.self)
        let isGreedy = sampler.config.isGreedy
        let usePenalty = sampler.config.repetitionPenalty != 1.0
        var stats = SpeculativeStats(label: dspark != nil ? "dspark" : "pld")
        let minProbFloor: Float = minLogProb == -.infinity ? 0 : Float(exp(Double(minLogProb)))
        let relaxedGreedySampler = (isGreedy && effectiveMargin > 0)
            ? QWSampler(config: QWSamplerConfig(
                temperature: 1.0, topK: V, topP: 1.0,
                uniformVersion: sampler.config.uniformVersion,
                repetitionPenalty: sampler.config.repetitionPenalty))
            : nil
        let streamSeed: UInt64 = sampler.config.hasExplicitSeed
            ? (sampler.config.seed ^ 0x5354_4F43_4853_5045)
            : UInt64.random(in: 1...UInt64.max)
        let stream: QWMTPRandomStream? = isGreedy
            ? nil
            : QWMTPRandomStream(seed: streamSeed, drawIndex: sampler.drawsConsumed)

        session.tokenRecycler.reset()
        session.tokenRecycler.ingestSequence(promptTokens)
        if let lastPrompt = promptTokens.last {
            let prev = promptTokens.count >= 2 ? promptTokens[promptTokens.count - 2] : nil
            session.tokenRecycler.recordTransition(previous: prev, current: lastPrompt, next: generated[0])
        }

        var history = [Int]()
        history.reserveCapacity(promptTokens.count + effectiveMaxNew)
        history.append(contentsOf: promptTokens)
        history.append(generated[0])

        let explicitTreeEnv = ProcessInfo.processInfo.environment["QWG_DSPARK_TREE"] != nil
        let pldCap = min(15, dspark != nil ? max(7, requestedDrafts) : requestedDrafts)
        let linCap = dspark.map { min(requestedDrafts, max(1, $0.config.blockSize - 1)) } ?? 0
        var adaptivePolicy: Ink2DSparkAdaptivePolicy? = dspark.map {
            makeDSparkAdaptivePolicy(dspark: $0, requestedDrafts: requestedDrafts, disabled: explicitTreeEnv)
        }
        func maxVerifyDrafts(cap: Int) -> Int {
            let remB = effectiveMaxNew - generated.count
            let remC = (capacity - pos) - 2
            return max(0, min(cap, remB - 1, remC))
        }
        func nextDSparkCount() -> Int {
            let cap = maxVerifyDrafts(cap: linCap)
            return adaptivePolicy?.nextDraftCount(maxDrafts: cap) ?? cap
        }

        func proposeConstrainedOrPLD(maxCount: Int, allowRecycler: Bool) -> [Int] {
            guard maxCount > 0 else { return [] }
            if let constraint, !constraint.isUnconstrainedNow, QWConstrainedSpeculationGate.isEnabled {
                let canonical = constraint.proposeCanonicalDrafts(maxCount: maxCount)
                if !canonical.isEmpty { return canonical }
            }
            guard allowPLD else { return [] }
            let raw = makePLDDrafts(history: history, maxCount: maxCount, allowRecyclerFallback: allowRecycler)
            guard !raw.isEmpty else { return [] }
            guard let constraint, !constraint.isUnconstrainedNow else { return raw }
            guard let probe = constraint.makeSpeculativeProbe() else { return [] }
            var filtered: [Int] = []
            filtered.reserveCapacity(raw.count)
            for tok in raw {
                guard (try? probe.accept(tok)) != nil else { break }
                filtered.append(tok)
            }
            return filtered
        }

        func resolveRound(
            drafts: [Int],
            gpuResolution: QWGPUVerifyResolution?,
            margin: Float,
            budget: Int,
            rowStopIDs: Set<Int>,
            allowedScratch: inout [Int]
        ) throws -> QWSpeculativeRoundResolver.Resolution {
            let proposals = drafts.map { QWSpeculativeRoundResolver.DraftProposal.greedyToken($0) }
            return try QWSpeculativeRoundResolver.resolve(
                draftProposals: proposals, gpuResolution: gpuResolution, stream: stream, isGreedy: isGreedy,
                maxNew: budget, stopIDs: rowStopIDs, constraint: constraint,
                margin: margin, minProbability: minProbFloor
            ) { row, draftPrefix, probe in
                let rowPtr = UnsafeBufferPointer(start: logitsPtr.advanced(by: row * V), count: V)
                let rep = usePenalty
                    ? Self.loopPenaltyHistory(
                        baseRecent: recentGeneratedForPenalty, baseActive: penaltyHistory,
                        draftPrefix: draftPrefix, vocab: V)
                    : []
                let hasMask = try probe?.writeAllowedTokens(into: &allowedScratch) ?? false
                if isGreedy {
                    if margin > 0, row < drafts.count, let relaxedGreedySampler {
                        return hasMask
                            ? try allowedScratch.withUnsafeBufferPointer {
                                try relaxedGreedySampler.constrainedDistribution(
                                    logits: rowPtr, allowed: $0, repetitionHistory: rep)
                            }
                            : try relaxedGreedySampler.distribution(logits: rowPtr, repetitionHistory: rep)
                    }
                    let tok = hasMask
                        ? try allowedScratch.withUnsafeBufferPointer {
                            try sampler.constrainedToken(logits: rowPtr, allowed: $0, repetitionHistory: rep)
                        }
                        : try sampler.penalisedGreedyToken(logits: rowPtr, repetitionHistory: rep)
                    return try QWSamplingDistribution.sparse(vocabulary: V, ids: [tok], weights: [1.0])
                }
                return hasMask
                    ? try allowedScratch.withUnsafeBufferPointer {
                        try sampler.constrainedDistribution(logits: rowPtr, allowed: $0, repetitionHistory: rep)
                    }
                    : try sampler.distribution(logits: rowPtr, repetitionHistory: rep)
            }
        }

        var pendingDrafts: [Int]?, pendingWasPLD = false
        var pendingRoundCB: (any MTLCommandBuffer)? = nil
        func drainPendingRoundCB() throws {
            guard let cb = pendingRoundCB else { return }
            pendingRoundCB = nil
            cb.waitUntilCompleted()
            if cb.error != nil || cb.status == .error {
                throw hal.annotatedCommandBufferError(cb, context: "Inkling-2 DSpark async round CB failed")
            }
        }
        defer {
            if let cb = pendingRoundCB {
                pendingRoundCB = nil
                cb.waitUntilCompleted()
            }
        }

        let allowAsyncSidecar = (gpuTurnArbitrator == nil)
        let initPld = proposeConstrainedOrPLD(maxCount: maxVerifyDrafts(cap: pldCap), allowRecycler: dspark == nil)
        if !initPld.isEmpty {
            pendingDrafts = initPld; pendingWasPLD = true
        } else if let ds = dspark {
            let cnt = nextDSparkCount()
            if cnt > 0 {
                let d = try withGPUTurn {
                    try ds.draftBlock(anchor: generated[generated.count - 1], count: cnt, profiler: profiler)
                }
                if !d.isEmpty { pendingDrafts = d }
            }
        }

        var verifyTokens = [Int]()
        verifyTokens.reserveCapacity(16)

        while generated.count < effectiveMaxNew {
            let roundStart = clock.now
            let anchor = generated[generated.count - 1]

            if pendingDrafts == nil {
                let pldNow = proposeConstrainedOrPLD(
                    maxCount: maxVerifyDrafts(cap: pldCap), allowRecycler: dspark == nil)
                if !pldNow.isEmpty {
                    pendingDrafts = pldNow; pendingWasPLD = true
                    adaptivePolicy?.clearCooldownForPLD()
                }
            }

            guard let drafts = pendingDrafts, !drafts.isEmpty else {
                let stepPos = pos
                let stepUnconstrained = (constraint == nil || constraint?.isUnconstrainedNow == true)
                let stepGreedyHead = isGreedy && stepUnconstrained && (!usePenalty || penaltyHistory.isEmpty)
                let canGPUDraft = !isGreedy && !sampler.config.hasExplicitSeed
                    && stepUnconstrained && sampler.config.uniformVersion == .upper24
                    && session.tokenSelector != nil
                    && (!usePenalty || penaltyHistory.count <= QWTokenSelector.maxRepetitionTokens)
                let gpuDraftReq: FNGPUStochasticDraftRequest? = canGPUDraft
                    ? FNGPUStochasticDraftRequest(
                        params: QWStochasticSelectionParams(
                            config: sampler.config, vocab: V, seed: sampler.config.seed,
                            philoxOffsetBase: sampler.drawsConsumed),
                        repetitionHistoryByRow: usePenalty ? [penaltyHistory] : [])
                    : nil
                try withGPUTurn {
                    try forwardPass.forward(
                        tokens: [anchor], posOffset: stepPos, runHeadRows: 1, greedyHead: stepGreedyHead,
                        updateState: true, captureTapBuf: dspark?.tapBuf,
                        tapVisits: dspark?.config.targetLayerIds ?? [], profiler: profiler,
                        stochasticDraft: gpuDraftReq
                    )
                }
                try drainPendingRoundCB()
                pos = stepPos + 1
                let headTokPtr = session.headTokensBuf.contents().assumingMemoryBound(to: Int32.self)
                let tok: Int
                if gpuDraftReq != nil, let sel = session.tokenSelector,
                   let hdr = try? sel.proposalBuffers.readSparseProposal(row: 0, vocabulary: V).header,
                   hdr.isFinite, !hdr.overflow {
                    sampler.advanceDraws(by: 1)
                    tok = hdr.token
                } else {
                    tok = try sampleRowToken(
                        row: 0, vocab: V, useGreedyHead: stepGreedyHead, logitsPtr: logitsPtr,
                        headTokPtr: headTokPtr, sampler: sampler, penaltyHistory: penaltyHistory,
                        constraint: constraint, allowedScratch: &allowedScratch)
                }
                let outcome = try consumeSpeculativeToken(
                    tok, vocab: V, stopIDs: stopIDs, constraint: constraint, usePenalty: usePenalty,
                    recentGeneratedForPenalty: &recentGeneratedForPenalty, penaltyHistory: &penaltyHistory,
                    history: &history, generated: &generated, stopTokenID: &stopTokenID,
                    onStopToken: onStopToken, onToken: nil
                )
                if outcome == .stopped {
                    stepMs.append(elapsedSeconds(roundStart.duration(to: clock.now)) * 1000.0)
                    stepCounts.append(0)
                    return (stats, true)
                }
                adaptivePolicy?.consumeCooldownStep()
                let canContinue = generated.count < effectiveMaxNew
                let nextInit = canContinue
                    ? proposeConstrainedOrPLD(maxCount: maxVerifyDrafts(cap: pldCap), allowRecycler: dspark == nil)
                    : []
                if let ds = dspark, canContinue {
                    let cooling = adaptivePolicy?.isCoolingDown == true
                    if !nextInit.isEmpty || cooling {
                        pendingRoundCB = try withGPUTurn {
                            try ds.ingestContextTaps(
                                count: 1, posOffset: stepPos, rowStride: 1,
                                profiler: profiler, wait: !allowAsyncSidecar
                            )
                        }
                        if !nextInit.isEmpty {
                            pendingDrafts = nextInit; pendingWasPLD = true
                            adaptivePolicy?.clearCooldownForPLD()
                        }
                    } else {
                        let cnt = nextDSparkCount()
                        if cnt > 0 {
                            let d = try withGPUTurn {
                                try ds.ingestAndDraft(
                                    count: 1, posOffset: stepPos, rowStride: 1,
                                    anchor: tok, nextDraft: .linear(cnt), profiler: profiler
                                )
                            }
                            if !d.isEmpty { pendingDrafts = d; pendingWasPLD = false }
                        } else {
                            pendingRoundCB = try withGPUTurn {
                                try ds.ingestContextTaps(
                                    count: 1, posOffset: stepPos, rowStride: 1,
                                    profiler: profiler, wait: !allowAsyncSidecar
                                )
                            }
                        }
                    }
                } else if !nextInit.isEmpty {
                    pendingDrafts = nextInit; pendingWasPLD = true
                }
                stepMs.append(elapsedSeconds(roundStart.duration(to: clock.now)) * 1000.0)
                stepCounts.append(1)
                if onToken?(tok) == false {
                    try drainPendingRoundCB()
                    return (stats, true)
                }
                continue
            }
            let usedPLDThisRound = pendingWasPLD
            pendingDrafts = nil

            verifyTokens.removeAll(keepingCapacity: true)
            verifyTokens.append(anchor)
            verifyTokens.append(contentsOf: drafts)
            let B = verifyTokens.count
            let roundMargin: Float = usedPLDThisRound ? 0 : effectiveMargin
            let verifyReq = try makeGreedyStochasticVerifyRequest(
                drafts: drafts, roundMargin: roundMargin, constraint: constraint,
                sampler: sampler, stream: stream, usePenalty: usePenalty,
                recentGeneratedForPenalty: recentGeneratedForPenalty,
                penaltyHistory: penaltyHistory
            )
            do {
                try withGPUTurn {
                    try forwardPass.forward(
                        tokens: verifyTokens, posOffset: pos, runHeadRows: B, greedyHead: false,
                        updateState: true, captureTapBuf: dspark?.tapBuf,
                        tapVisits: dspark?.config.targetLayerIds ?? [], recordVerifyConv: true,
                        profiler: profiler, moeSpecBudget: activeMoESpecBudget(verifyRows: B),
                        stochasticVerify: verifyReq
                    )
                }
            } catch {
                if verifyReq != nil { stream?.cancelActiveRound() }
                throw error
            }
            try drainPendingRoundCB()

            var gpuRes: QWGPUVerifyResolution? = nil
            if verifyReq != nil, let sel = session.tokenSelector {
                gpuRes = try sel.readGPUVerifyResolution(draftCount: drafts.count)
            }
            let roundRes = try resolveRound(
                drafts: drafts, gpuResolution: gpuRes, margin: roundMargin,
                budget: effectiveMaxNew - generated.count, rowStopIDs: stopIDs,
                allowedScratch: &allowedScratch
            )
            let (accepted, emitted, stopped, cancelled) = try consumeResolvedRound(
                roundRes, vocab: V, effectiveMaxNew: effectiveMaxNew, stopIDs: stopIDs,
                constraint: constraint, usePenalty: usePenalty,
                recentGeneratedForPenalty: &recentGeneratedForPenalty, penaltyHistory: &penaltyHistory,
                history: &history, generated: &generated, stopTokenID: &stopTokenID,
                onStopToken: onStopToken, onToken: onToken
            )

            let oldPos = pos, kept = 1 + accepted
            pos += kept
            if !usedPLDThisRound && drafts.count > 0 {
                adaptivePolicy?.observeRound(verifiedDrafts: drafts.count, accepted: accepted, maxDrafts: linCap)
            }

            let continueSpec = !stopped && !cancelled && generated.count < effectiveMaxNew
            if let ds = dspark {
                let pldNext = continueSpec
                    ? proposeConstrainedOrPLD(maxCount: maxVerifyDrafts(cap: pldCap), allowRecycler: false) : []
                let inCooldown = continueSpec && pldNext.isEmpty && (adaptivePolicy?.isCoolingDown == true)
                let nextDCount = (continueSpec && pldNext.isEmpty && !inCooldown) ? nextDSparkCount() : 0
                let (gpuNext, roundCB) = try withGPUTurn {
                    try ds.finishUnifiedSpeculativeRound(
                        session: session, oldPos: oldPos, rowStride: B,
                        keptNodes: Array(0..<kept), ingestTaps: continueSpec,
                        nextAnchor: generated[generated.count - 1],
                        nextDraft: nextDCount > 0 ? .linear(nextDCount) : .none,
                        profiler: profiler, allowAsyncNoDraft: allowAsyncSidecar
                    )
                }
                pendingRoundCB = roundCB
                if !pldNext.isEmpty {
                    pendingDrafts = pldNext; pendingWasPLD = true
                    adaptivePolicy?.clearCooldownForPLD()
                } else if nextDCount > 0 && !gpuNext.isEmpty {
                    pendingDrafts = gpuNext; pendingWasPLD = false
                }
            } else {
                try withGPUTurn {
                    try session.commitVerifyConv(hal: hal, kept: kept, profiler: profiler)
                }
            }

            let elapsedMs = elapsedSeconds(roundStart.duration(to: clock.now)) * 1000.0
            stepMs.append(elapsedMs)
            stepCounts.append(emitted)
            stats.recordRound(emitted: emitted, proposals: drafts.count, accepted: accepted)
            if !usedPLDThisRound && drafts.count > 0 {
                sharedBatchModeSelector().observeSingleSpecStep(
                    isStochastic: !isGreedy || usePenalty, roundMs: elapsedMs,
                    accepted: accepted, proposed: drafts.count,
                    kvTokens: effectiveLSAKVTokens(pos: oldPos)
                )
            }
            if stopped || cancelled {
                try drainPendingRoundCB()
                return (stats, true)
            }
        }
        try drainPendingRoundCB()
        return (stats, generated.count >= effectiveMaxNew)
    }
}
