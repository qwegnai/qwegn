// QWInkling2Runtime+Speculative.swift — Pipelined PLD + DSpark linear/tree speculative decode loop.
import Foundation
import Metal
import QWCore
import QWGEMM
import QWHead
import QWMTP

extension QWInkling2Runtime {
    struct SpeculativeStats {
        var label: String = "dspark"
        var stepTokenCounts: [Int] = []
        var proposals: Int = 0
        var accepted: Int = 0

        mutating func recordRound(emitted: Int, proposals: Int, accepted: Int) {
            stepTokenCounts.append(emitted)
            self.proposals += proposals
            self.accepted += accepted
        }

        var summary: String? {
            guard !stepTokenCounts.isEmpty else { return nil }
            return QWTrunkRuntimeSupport.formatSpeculativeSummary(
                label: label,
                accepted: accepted,
                proposals: proposals,
                stepTokenCounts: stepTokenCounts
            )
        }
    }

    struct Ink2DSparkAdaptivePolicy: Sendable {
        static let cooldownStepsDefault = 16
        var costPolicy: QWMoECostDraftPolicy
        var consecutiveZeroPredictions: Int = 0
        var cooldownStepsRemaining: Int = 0
        var lastRoundWasReprobe: Bool = false

        init(costPolicy: QWMoECostDraftPolicy) {
            self.costPolicy = costPolicy
        }

        var isCoolingDown: Bool { cooldownStepsRemaining > 0 }

        func nextDraftCount(maxDrafts: Int) -> Int {
            guard maxDrafts > 0 else { return 0 }
            guard costPolicy.isApplicable else { return maxDrafts }
            if cooldownStepsRemaining > 0 { return 0 }
            let pred = costPolicy.predictedOptimalDraftCount(maxDrafts: maxDrafts, minDrafts: 0)
            if pred == 0 {
                return lastRoundWasReprobe ? min(3, maxDrafts) : min(2, maxDrafts)
            }
            return pred
        }

        mutating func observeRound(verifiedDrafts: Int, accepted: Int, maxDrafts: Int) {
            guard verifiedDrafts > 0, costPolicy.isApplicable else { return }
            costPolicy.observe(draftProbs: [], verifiedDrafts: verifiedDrafts, accepted: accepted)
            let pred = costPolicy.predictedOptimalDraftCount(maxDrafts: maxDrafts, minDrafts: 0)
            if pred == 0 {
                consecutiveZeroPredictions += 1
                if lastRoundWasReprobe || consecutiveZeroPredictions >= 2 {
                    cooldownStepsRemaining = Self.cooldownStepsDefault
                    consecutiveZeroPredictions = 0
                }
            } else {
                consecutiveZeroPredictions = 0
            }
            lastRoundWasReprobe = false
        }

        mutating func consumeCooldownStep() {
            guard cooldownStepsRemaining > 0 else { return }
            cooldownStepsRemaining -= 1
            if cooldownStepsRemaining == 0 {
                lastRoundWasReprobe = true
            }
        }

        mutating func clearCooldownForPLD() {
            cooldownStepsRemaining = 0
            lastRoundWasReprobe = false
        }
    }

    func makeDSparkAdaptivePolicy(
        dspark: QWInkling2DSpark,
        requestedDrafts: Int,
        disabled: Bool
    ) -> Ink2DSparkAdaptivePolicy {
        let V = ink2.unpaddedVocabSize
        let trunkWeight: QWWeightView? = weights.layers.first.flatMap { lw in
            if case .quant(let v) = lw.qProjW { return v }
            return nil
        }
        let denseMaxPairRows = QWGemm.denseVerifySinglePassRows(caps: hal.caps, weight: trunkWeight)
        var denseBPWSum = 0.0
        var expertBPWSum = 0.0
        for lIdx in session.executionPlan {
            let lw = weights.layers[lIdx]
            let dB: Double = switch lw.qProjW {
            case .quant(let v): 8.0 * Double(v.containerKind.rowBytes(k: max(1, v.k))) / Double(max(1, v.k))
            case .bf16: 16.0
            }
            let eB: Double = switch lw.experts {
            case .nvfp4, .mxfp4: 4.5
            case .mxfp8: 8.25
            case .bf16: 16.0
            case .qwp(let gu, _): 8.0 * Double(gu.containerKind.rowBytes(k: max(1, gu.k))) / Double(max(1, gu.k))
            }
            denseBPWSum += dB
            expertBPWSum += eB
        }
        let visitCount = Double(max(1, session.executionPlan.count))
        let denseBPW = denseBPWSum / visitCount
        let expertBPW = expertBPWSum / visitCount
        let headBPW = weights.lmHeadStorage.bitsPerWeight
        let headMaxPairRows = weights.lmHeadStorage.singlePassMaxRows(vocab: V)
        let linCap = min(requestedDrafts, max(1, dspark.config.blockSize - 1))
        let policy = QWMoECostDraftPolicy(
            geometry: geometry,
            effectiveLayerVisits: session.executionPlan.count,
            denseBits: denseBPW,
            expertBits: expertBPW,
            headBits: headBPW,
            draftOverheadBytes: dspark.streamedProposalBytes(
                headStorage: weights.lmHeadStorage, draftCount: linCap
            ),
            denseMaxPairRows: denseMaxPairRows,
            headMaxPairRows: headMaxPairRows,
            fixedWindow: disabled || QWAdaptiveDraftPolicy.fixedWindow
        )
        return Ink2DSparkAdaptivePolicy(costPolicy: policy)
    }

    private enum PendingVerify {
        case linear(drafts: [Int])
        case tree(tokens: [Int], plan: Ink2TreeVerifyPlan)
    }

    func makePLDDrafts(history: [Int], maxCount: Int, allowRecyclerFallback: Bool = false) -> [Int] {
        guard maxCount > 0, !history.isEmpty else { return [] }
        let minPld = allowRecyclerFallback ? 1 : min(4, maxCount)
        if let periodic = QWContextCopyDrafter.periodicDrafts(
            history: history, maxCount: maxCount, minRepeats: 3
        ), periodic.count >= minPld {
            return Array(periodic.prefix(maxCount))
        }
        let copyMinLen = allowRecyclerFallback ? 3 : 6
        var out: [Int] = []
        if let match = QWContextCopyDrafter.drafts(
            history: history, maxCount: maxCount, minMatchLen: copyMinLen
        ), !match.tokens.isEmpty {
            out = Array(match.tokens.prefix(maxCount))
        }
        let prev = history.count >= 2 ? history[history.count - 2] : nil
        if !out.isEmpty || allowRecyclerFallback {
            session.tokenRecycler.appendDrafts(
                into: &out, maxCount: maxCount,
                previousToken: prev, pendingToken: history[history.count - 1],
                maxUnigramFallbacks: 0
            )
            if out.count >= minPld { return out }
        }
        return []
    }

    func runDSparkSpeculativeDecode(
        dspark: QWInkling2DSpark,
        requestedDrafts: Int,
        allowPLD: Bool = true,
        promptTokens: [Int],
        pos: inout Int,
        effectiveMaxNew: Int,
        stopIDs: Set<Int>,
        generated: inout [Int],
        stepMs: inout [Double],
        stepCounts: inout [Int],
        stopTokenID: inout Int?,
        onToken: ((Int) -> Bool)?,
        onStopToken: ((Int) -> Void)?,
        profiler: QWInkling2Profiler? = nil
    ) throws -> (stats: SpeculativeStats, finished: Bool) {
        let clock = ContinuousClock()
        let headTokPtr = session.headTokensBuf.contents().assumingMemoryBound(to: Int32.self)
        var stats = SpeculativeStats()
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

        let pldCap = min(15, max(7, requestedDrafts))
        let treeCap = min(15, max(7, requestedDrafts))
        let linCap = min(requestedDrafts, max(1, dspark.config.blockSize - 1))

        func pldDrafts(maxCount: Int) -> [Int] {
            allowPLD ? makePLDDrafts(history: history, maxCount: maxCount, allowRecyclerFallback: false) : []
        }

        let explicitTreeEnv = ProcessInfo.processInfo.environment["QWG_DSPARK_TREE"] != nil
        var adaptivePolicy = makeDSparkAdaptivePolicy(
            dspark: dspark, requestedDrafts: requestedDrafts,
            disabled: explicitTreeEnv || dspark.treeMode != .linear
        )

        func maxVerifyDrafts(cap: Int) -> Int {
            let remB = effectiveMaxNew - generated.count
            let remC = (capacity - pos) - 2
            return max(0, min(cap, remB - 1, remC))
        }

        func planNextGPU(pldCount: Int) -> QWInkling2DSpark.NextDraft {
            guard pldCount == 0 else { return .none }
            if dspark.treeMode != .linear {
                let remDrafts = maxVerifyDrafts(cap: treeCap)
                guard remDrafts > 0 else { return .none }
                if let tpl = DSparkTreeTemplate.make(
                    mode: dspark.treeMode, maxNodes: 1 + remDrafts, maxDepth: max(1, dspark.config.blockSize - 1)
                ) {
                    return .tree(tpl)
                }
            }
            let budgetCap = maxVerifyDrafts(cap: linCap)
            let chosen = adaptivePolicy.nextDraftCount(maxDrafts: budgetCap)
            return chosen > 0 ? .linear(chosen) : .none
        }

        var pending: PendingVerify?
        let initPldBudget = maxVerifyDrafts(cap: pldCap)
        let initPld = pldDrafts(maxCount: initPldBudget)
        var pendingWasPLD = !initPld.isEmpty
        let allowAsyncSidecar = (gpuTurnArbitrator == nil)
        if !initPld.isEmpty {
            pending = .linear(drafts: initPld)
        } else {
            switch planNextGPU(pldCount: 0) {
            case .none:
                return (stats, false)
            case .linear(let cnt):
                let drafts = try withGPUTurn {
                    try dspark.draftBlock(
                        anchor: generated[generated.count - 1], count: cnt, profiler: profiler
                    )
                }
                if !drafts.isEmpty { pending = .linear(drafts: drafts) }
            case .tree(let tpl):
                let toks = try withGPUTurn {
                    try dspark.draftTree(
                        anchor: generated[generated.count - 1], template: tpl, profiler: profiler
                    )
                }
                pending = .tree(tokens: toks, plan: tpl.plan)
            }
        }

        var verifyTokens = [Int]()
        verifyTokens.reserveCapacity(16)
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

        while let active = pending, generated.count < effectiveMaxNew {
            let roundStart = clock.now
            let anchor = generated[generated.count - 1]
            let activePlan: Ink2TreeVerifyPlan?
            let maxDepthProposals: Int

            verifyTokens.removeAll(keepingCapacity: true)
            switch active {
            case .linear(let drafts):
                verifyTokens.append(anchor)
                verifyTokens.append(contentsOf: drafts)
                activePlan = nil
                maxDepthProposals = drafts.count
            case .tree(let toks, let plan):
                verifyTokens.append(contentsOf: toks)
                activePlan = plan
                maxDepthProposals = Int(plan.depths.max() ?? 0)
            }
            let B = verifyTokens.count

            try withGPUTurn {
                try forwardPass.forward(
                    tokens: verifyTokens,
                    posOffset: pos,
                    runHeadRows: B,
                    greedyHead: true,
                    updateState: true,
                    captureTapBuf: dspark.tapBuf,
                    tapVisits: dspark.config.targetLayerIds,
                    recordVerifyConv: true,
                    treePlan: activePlan,
                    profiler: profiler,
                    moeSpecBudget: activeMoESpecBudget(verifyRows: B)
                )
            }
            try drainPendingRoundCB()

            var accepted = 0
            var keptNodes: [Int] = []
            keptNodes.reserveCapacity(min(B, 16))
            var emitted = 0
            var stopped = false
            var cancelled = false

            var currNode = 0
            var unusedRecent: [Int] = []
            var unusedPenalty: [Int] = []
            while true {
                let tok = Int(headTokPtr[currNode])
                keptNodes.append(currNode)
                let outcome = try consumeSpeculativeToken(
                    tok, vocab: ink2.unpaddedVocabSize, stopIDs: stopIDs,
                    recentGeneratedForPenalty: &unusedRecent, penaltyHistory: &unusedPenalty,
                    history: &history, generated: &generated, stopTokenID: &stopTokenID,
                    onStopToken: onStopToken, onToken: onToken
                )
                if outcome == .stopped {
                    stopped = true
                    break
                }
                emitted += 1
                if outcome == .cancelled {
                    cancelled = true
                    break
                }
                if generated.count >= effectiveMaxNew {
                    break
                }
                switch active {
                case .linear(let drafts):
                    let nextR = currNode + 1
                    if currNode < drafts.count && tok == drafts[currNode] {
                        accepted += 1
                        currNode = nextR
                    } else {
                        currNode = -1
                    }
                case .tree(let toks, let plan):
                    if let child = plan.children[currNode].first(where: { toks[$0] == tok }) {
                        accepted += 1
                        currNode = child
                    } else {
                        currNode = -1
                    }
                }
                if currNode < 0 { break }
            }

            let oldPos = pos
            let safeKept = keptNodes.isEmpty ? [0] : keptNodes
            pos += safeKept.count
            let continueSpec = !stopped && !cancelled && generated.count < effectiveMaxNew
            let pldNext = continueSpec ? pldDrafts(maxCount: maxVerifyDrafts(cap: pldCap)) : []
            if !pendingWasPLD && maxDepthProposals > 0 {
                adaptivePolicy.observeRound(
                    verifiedDrafts: maxDepthProposals, accepted: accepted, maxDrafts: linCap
                )
            }
            let inCooldown = continueSpec && pldNext.isEmpty && adaptivePolicy.isCoolingDown
            let gpuNextReq = (continueSpec && !inCooldown) ? planNextGPU(pldCount: pldNext.count) : .none
            let nextAnchor = generated[generated.count - 1]

            let (gpuResult, roundCB) = try withGPUTurn {
                try dspark.finishUnifiedSpeculativeRound(
                    session: session,
                    oldPos: oldPos,
                    rowStride: B,
                    keptNodes: safeKept,
                    ingestTaps: continueSpec,
                    nextAnchor: nextAnchor,
                    nextDraft: gpuNextReq,
                    profiler: profiler,
                    allowAsyncNoDraft: allowAsyncSidecar
                )
            }
            pendingRoundCB = roundCB

            let elapsedMs = elapsedSeconds(roundStart.duration(to: clock.now)) * 1000.0
            stepMs.append(elapsedMs)
            stepCounts.append(emitted)
            stats.recordRound(emitted: emitted, proposals: maxDepthProposals, accepted: accepted)
            if !pendingWasPLD && maxDepthProposals > 0 {
                sharedBatchModeSelector().observeSingleSpecStep(
                    isStochastic: false, roundMs: elapsedMs,
                    accepted: accepted, proposed: maxDepthProposals,
                    kvTokens: effectiveLSAKVTokens(pos: oldPos)
                )
            }

            if stopped || cancelled {
                try drainPendingRoundCB()
                return (stats, true)
            }

            if !continueSpec {
                pending = nil
            } else if !pldNext.isEmpty {
                pending = .linear(drafts: pldNext)
                pendingWasPLD = true
                adaptivePolicy.clearCooldownForPLD()
            } else if inCooldown {
                pending = nil
                while adaptivePolicy.isCoolingDown && generated.count < effectiveMaxNew {
                    let pldTry = pldDrafts(maxCount: maxVerifyDrafts(cap: pldCap))
                    if !pldTry.isEmpty {
                        pending = .linear(drafts: pldTry)
                        pendingWasPLD = true
                        adaptivePolicy.clearCooldownForPLD()
                        break
                    }
                    let cStart = clock.now
                    let stepPos = pos
                    let anchorTok = generated[generated.count - 1]
                    try withGPUTurn {
                        try forwardPass.forward(
                            tokens: [anchorTok], posOffset: stepPos, runHeadRows: 1, greedyHead: true,
                            updateState: true, captureTapBuf: dspark.tapBuf,
                            tapVisits: dspark.config.targetLayerIds, profiler: profiler
                        )
                    }
                    try drainPendingRoundCB()
                    pos = stepPos + 1
                    let cTok = Int(headTokPtr[0])
                    let cOutcome = try consumeSpeculativeToken(
                        cTok, vocab: ink2.unpaddedVocabSize, stopIDs: stopIDs,
                        recentGeneratedForPenalty: &unusedRecent, penaltyHistory: &unusedPenalty,
                        history: &history, generated: &generated, stopTokenID: &stopTokenID,
                        onStopToken: onStopToken, onToken: nil
                    )
                    if cOutcome == .stopped {
                        stepMs.append(elapsedSeconds(cStart.duration(to: clock.now)) * 1000.0)
                        stepCounts.append(0)
                        return (stats, true)
                    }
                    let canContinue = generated.count < effectiveMaxNew
                    adaptivePolicy.consumeCooldownStep()
                    if adaptivePolicy.isCoolingDown && canContinue {
                        pendingRoundCB = try withGPUTurn {
                            try dspark.ingestContextTaps(
                                count: 1, posOffset: stepPos, rowStride: 1,
                                profiler: profiler, wait: !allowAsyncSidecar
                            )
                        }
                        stepMs.append(elapsedSeconds(cStart.duration(to: clock.now)) * 1000.0)
                        stepCounts.append(1)
                        if onToken?(cTok) == false {
                            try drainPendingRoundCB()
                            return (stats, true)
                        }
                    } else if canContinue {
                        let pldAfter = pldDrafts(maxCount: maxVerifyDrafts(cap: pldCap))
                        if !pldAfter.isEmpty {
                            pendingRoundCB = try withGPUTurn {
                                try dspark.ingestContextTaps(
                                    count: 1, posOffset: stepPos, rowStride: 1,
                                    profiler: profiler, wait: !allowAsyncSidecar
                                )
                            }
                            stepMs.append(elapsedSeconds(cStart.duration(to: clock.now)) * 1000.0)
                            stepCounts.append(1)
                            if onToken?(cTok) == false {
                                try drainPendingRoundCB()
                                return (stats, true)
                            }
                            pending = .linear(drafts: pldAfter)
                            pendingWasPLD = true
                            adaptivePolicy.clearCooldownForPLD()
                        } else {
                            stepMs.append(elapsedSeconds(cStart.duration(to: clock.now)) * 1000.0)
                            stepCounts.append(1)
                            if onToken?(cTok) == false {
                                return (stats, true)
                            }
                            let nextReq = planNextGPU(pldCount: 0)
                            switch nextReq {
                            case .none:
                                pendingRoundCB = try withGPUTurn {
                                    try dspark.ingestContextTaps(
                                        count: 1, posOffset: stepPos, rowStride: 1,
                                        profiler: profiler, wait: !allowAsyncSidecar
                                    )
                                }
                                pending = nil
                            case .linear:
                                let drafts = try withGPUTurn {
                                    try dspark.ingestAndDraft(
                                        count: 1, posOffset: stepPos, rowStride: 1,
                                        anchor: cTok, nextDraft: nextReq, profiler: profiler
                                    )
                                }
                                pending = drafts.isEmpty ? nil : .linear(drafts: drafts)
                                pendingWasPLD = false
                            case .tree(let tpl):
                                let toks = try withGPUTurn {
                                    try dspark.ingestAndDraft(
                                        count: 1, posOffset: stepPos, rowStride: 1,
                                        anchor: cTok, nextDraft: nextReq, profiler: profiler
                                    )
                                }
                                pending = toks.isEmpty ? nil : .tree(tokens: toks, plan: tpl.plan)
                                pendingWasPLD = false
                            }
                        }
                    } else {
                        stepMs.append(elapsedSeconds(cStart.duration(to: clock.now)) * 1000.0)
                        stepCounts.append(1)
                        if onToken?(cTok) == false {
                            return (stats, true)
                        }
                    }
                }
            } else {
                pendingWasPLD = false
                switch gpuNextReq {
                case .none:
                    pending = nil
                case .linear:
                    pending = gpuResult.isEmpty ? nil : .linear(drafts: gpuResult)
                case .tree(let tpl):
                    pending = gpuResult.isEmpty ? nil : .tree(tokens: gpuResult, plan: tpl.plan)
                }
            }
        }
        try drainPendingRoundCB()
        return (stats, generated.count >= effectiveMaxNew)
    }
}
