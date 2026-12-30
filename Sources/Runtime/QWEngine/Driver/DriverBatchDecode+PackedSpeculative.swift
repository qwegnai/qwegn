// DriverBatchDecode+PackedSpeculative.swift — Packed multi-session speculative batching (B=2..8, B*R<=16).
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWKV
import QWMTP
import QWNorm

extension QWEngineDriver {
    static let packedSpecMaxSlots = 8

    struct PackedSlotPlan {
        let slotIdx: Int
        let session: QWEngineSession
        let pendingToken: Int
        let drafts: [Int]
        let draftProposals: [QWSpeculativeRoundResolver.DraftProposal]
        let usedPLD: Bool
        let draftedPairs: Int
        let rowOffset: Int
        var rowCount: Int { 1 + drafts.count }
        var inputTokens: [Int] { [pendingToken] + drafts }
    }

    struct PackedCommitOutcome {
        let slotIdx: Int
        let decision: QWGreedyRoundDecision
        let proposals: Int
    }

    /// Returns true when packed speculative verification can execute for `stepIndices`.
    func canRunPackedSpeculativeBatch(
        stepIndices: [Int],
        active: [QWBatchSlotState]
    ) -> Bool {
        let B = stepIndices.count
        let rowBudget = min(16, denseVerifyMaxPairRows)
        let dflashSlotCap = dflashDrafter?.sessionSlots.count ?? Self.packedSpecMaxSlots
        let maxPackedB = min(Self.packedSpecMaxSlots, min(QWBatchHeadScratch.maxBatchRows, dflashSlotCap))
        let needsFullLogits = stepIndices.contains { active[$0].session.stochastic != nil }
        guard canRunBatchedDecode,
              !isPackedScratchInUMACooldown(needsFullLogits: needsFullLogits),
              B >= 2, B <= maxPackedB,
              rowBudget >= 2 * B,
              mtpDrafts > 0,
              verifyWindow != nil, mtpBatchedMLP != nil, mtpBatchedTrunk != nil,
              mlaOperator == nil, hcaOperator == nil, mbsaOperator == nil,
              engramRuntime == nil, multimaxParams == nil,
              dsparkDrafter == nil, dflyDrafter == nil,
              (dflashDrafter == nil || (!dflashDrafter!.config.isMLA && dflashDrafter!.config.maxCacheSize >= rowBudget)),
              geometry.mhcConfig == nil, geometry.shortConvLayerCount == 0,
              !geometry.gdnVectorDecay,
              !geometry.hasSeparateHeadWiseAttnGate, geometry.perKindRoPEConfig == nil,
              coldEvents == nil, !QWMoEChain.coldTimingProxy,
              layersW.allSatisfy({ $0.moe?.coldStreamer == nil }),
              !mtpStageProfiling, !mtpVerificationProfiling,
              verifiedSession == nil else {
            return false
        }
        let perSlotMax = min(mtpDrafts + 1, rowBudget / B)
        guard perSlotMax >= 2, psc.maxChunk >= perSlotMax else { return false }
        var anySpeculatable = false
        for idx in stepIndices {
            let slot = active[idx]
            let rem = slot.maxNew - slot.output.generated.count
            guard slot.isDecoding, slot.speculativeEnabled,
                  slot.lpSampler == nil, slot.constraint == nil,
                  isSlotPackedSpecStochasticEligible(slot),
                  slot.session.mropeTurnPositions == nil, slot.session.mropeTurnTableBuffer == nil,
                  !slot.session.batchedDecodeTouched, !slot.session.sessionFinished,
                  !slot.session.stateFailed, !slot.session.verificationPending,
                  slot.session.trunkHiddenValid, slot.session.trunkHidden != nil,
                  slot.session.position > 0, slot.session.position + 1 <= ropeRows, rem >= 1 else {
                return false
            }
            if rem >= 2 && slot.session.position + 2 <= ropeRows { anySpeculatable = true }
            if crossesPackedLSAThreshold(position: slot.session.position, perSlotMax: perSlotMax) {
                return false
            }
        }
        return anySpeculatable
    }

    func crossesPackedLSAThreshold(position: Int, perSlotMax: Int) -> Bool {
        guard let lsa = lsaOperator else { return false }
        let decT = lsa.decodeSparseThreshold(kvBits: kvMode.bitsPerElement, sequenceLength: position)
        if position < decT && position + perSlotMax > decT { return true }
        for rows in 2...perSlotMax {
            let eff0 = position + rows / 2
            let t = mtpVerifySparseThreshold(activeRows: rows, kvMode: kvMode, sequenceLength: eff0)
            if eff0 < t && eff0 + perSlotMax > t { return true }
        }
        return false
    }

    /// Executes one packed speculative verify + commit round across `B = 2...8` active slots (`totalRows <= 16`).
    func runPackedSpeculativeBatchStep(
        stepIndices: [Int],
        active: inout [QWBatchSlotState],
        permit: QWGenerationPermit
    ) throws -> Bool {
        guard canRunPackedSpeculativeBatch(stepIndices: stepIndices, active: active) else {
            return false
        }
        let B = stepIndices.count
        let rowBudget = min(16, denseVerifyMaxPairRows)
        let needsFullLogits = stepIndices.contains { active[$0].session.stochastic != nil }
        guard let scratch = try sharedPackedSpecBatchScratch(
            rowBudget: rowBudget, slotCount: B, needsFullLogits: needsFullLogits
        ) else {
            return false
        }
        let plan = plannedPackedDrafts(
            stepIndices: stepIndices, active: active, rowBudget: rowBudget,
            isStochastic: needsFullLogits, checkpoints: scratch.checkpoints
        )
        let totalPlannedDrafts = plan.drafts.reduce(0, +)
        guard totalPlannedDrafts >= 1 else { return false }

        let resolvedStrategy = (try? QWDraftStrategy.resolve(mtpDraftStrategy)) ?? .hybrid
        let tStep0 = Date()
        var preCommitKV = 0
        let outcomes: [PackedCommitOutcome]? = try withFlightPermit(permit) {
            let drafted = try draftPackedSlotsLocked(
                stepIndices: stepIndices, active: active, draftsPerSlot: plan.drafts,
                rowBudget: rowBudget, resolvedStrategy: resolvedStrategy, scratch: scratch
            )
            guard let (plans, totalRows) = drafted else { return nil }
            for p in plans {
                preCommitKV += effectiveKVTokens(for: p.session, activeRows: p.rowCount)
            }
            let targets = try runPackedVerifyPassLocked(
                plans: plans, totalRows: totalRows, scratch: scratch, needsFullLogits: needsFullLogits
            )
            return try commitPackedVerifyPassLocked(
                plans: plans, active: &active, allTargets: targets, scratch: scratch
            )
        }
        guard let outcomes else { return false }
        let stepMs = Date().timeIntervalSince(tStep0) * 1000.0
        var totalProposals = 0
        var slotObs: [QWBatchSlotSpecObservation] = []
        slotObs.reserveCapacity(outcomes.count)
        for item in outcomes {
            totalProposals += item.proposals
            let idx = item.slotIdx
            if item.proposals > 0 {
                slotObs.append(QWBatchSlotSpecObservation(
                    slotID: ObjectIdentifier(active[idx].session).hashValue,
                    accepted: item.decision.acceptedDrafts,
                    proposed: item.proposals
                ))
            }
            active[idx].output.markDecodeStartedIfNeeded()
            active[idx].output.recordSpeculativeRound(
                tokens: item.decision.tokens, stepMsValue: stepMs,
                maxNew: active[idx].maxNew,
                stopped: item.decision.stopped, stoppedToken: item.decision.stoppedToken,
                onToken: active[idx].job.onToken,
                acceptedDelta: item.decision.acceptedDrafts, proposalsDelta: item.proposals
            )
        }
        if totalProposals > 0 {
            sharedBatchModeSelector().observePackedStep(
                batchSize: B, totalDrafts: totalProposals, isStochastic: needsFullLogits,
                ms: stepMs, totalKVTokens: preCommitKV, slotObservations: slotObs
            )
        }
        return true
    }

    private func draftPackedSlotsLocked(
        stepIndices: [Int], active: [QWBatchSlotState],
        draftsPerSlot: [Int], rowBudget: Int, resolvedStrategy: QWDraftStrategy,
        scratch: QWPackedSpecBatchScratch
    ) throws -> (plans: [PackedSlotPlan], totalRows: Int)? {
        let B = stepIndices.count
        var slotDrafts: [[Int]] = Array(repeating: [], count: B)
        var slotProposals: [[QWSpeculativeRoundResolver.DraftProposal]] = Array(repeating: [], count: B)
        var slotUsedPLD: [Bool] = Array(repeating: false, count: B)
        var slotDraftedPairs: [Int] = Array(repeating: 0, count: B)
        var greedyDFlashQueue: [(b: Int, dSlot: QWDFlashSessionSlot, sess: QWEngineSession, pending: Int, count: Int)] = []

        do {
            for (b, idx) in stepIndices.enumerated() {
                let slot = active[idx]
                let sess = slot.session
                let slotKCap = draftsPerSlot[b]
                guard slotKCap >= 1 else { continue }
                let isGreedyDFlash = (dflashDrafter != nil && !isWeightFreeSpeculation && resolvedStrategy != .ngram
                    && sess.stochastic == nil && mtpDeviceEmbedding != nil
                    && scratch.draftJournalBuffer != nil
                    && sess.dflashSlot != nil && sess.dflashCacheOffset == sess.position)
                if isGreedyDFlash, let dSlot = sess.dflashSlot {
                    if resolvedStrategy != .mtp, let df = dflashDrafter {
                        let ctx = pendingHistoryContext(session: sess, pending: slot.pendingToken)
                        let dflashWin = df.config.slidingWindow > 0
                            ? min(df.config.slidingWindow, df.config.maxCacheSize) : df.config.maxCacheSize
                        let pld = QWContextCopyDrafter.selectHybridPLDDrafts(
                            history: sess.tokenHistory, extraToken: ctx.extraPending,
                            previousToken: ctx.previousToken, pendingToken: slot.pendingToken,
                            mode: resolvedStrategy, maxDrafts: slotKCap,
                            recycler: sess.tokenRecycler, dflashContextWindow: dflashWin,
                            suffixIndex: sess.suffixCopyIndex
                        )
                        if !pld.isEmpty {
                            slotDrafts[b] = pld; slotUsedPLD[b] = true
                            continue
                        }
                    }
                    greedyDFlashQueue.append((b, dSlot, sess, slot.pendingToken, slotKCap))
                    continue
                }
                let (drafts, proposals, usedPLD, draftedPairs) = try proposePackedSlotDraftsLocked(
                    session: sess, pending: slot.pendingToken, maxDrafts: slotKCap,
                    batchWidth: B, resolvedStrategy: resolvedStrategy
                )
                slotDrafts[b] = drafts; slotProposals[b] = proposals
                slotUsedPLD[b] = usedPLD; slotDraftedPairs[b] = draftedPairs
            }
            if !greedyDFlashQueue.isEmpty, let df = dflashDrafter,
               let table = mtpDeviceEmbedding, let journalBuf = scratch.draftJournalBuffer {
                try proposePipelinedGreedyDFlashLocked(
                    dflashDrafter: df, table: table, journalBuf: journalBuf,
                    items: greedyDFlashQueue, slotDrafts: &slotDrafts, slotDraftedPairs: &slotDraftedPairs
                )
            }
            var plans: [PackedSlotPlan] = []
            plans.reserveCapacity(B)
            var totalRows = 0
            var anyDraft = false
            for (b, idx) in stepIndices.enumerated() {
                if !slotDrafts[b].isEmpty { anyDraft = true }
                plans.append(PackedSlotPlan(
                    slotIdx: idx, session: active[idx].session, pendingToken: active[idx].pendingToken,
                    drafts: slotDrafts[b], draftProposals: slotProposals[b],
                    usedPLD: slotUsedPLD[b], draftedPairs: slotDraftedPairs[b],
                    rowOffset: totalRows
                ))
                totalRows += 1 + slotDrafts[b].count
            }
            guard anyDraft, totalRows >= 2, totalRows <= rowBudget else {
                rollbackDraftedMTPPairsLocked(plans)
                return nil
            }
            return (plans, totalRows)
        } catch {
            var partialPlans: [PackedSlotPlan] = []
            for (b, idx) in stepIndices.enumerated() where slotDraftedPairs[b] > 0 {
                partialPlans.append(PackedSlotPlan(
                    slotIdx: idx, session: active[idx].session, pendingToken: active[idx].pendingToken,
                    drafts: slotDrafts[b], draftProposals: [], usedPLD: false,
                    draftedPairs: slotDraftedPairs[b], rowOffset: 0
                ))
            }
            rollbackDraftedMTPPairsLocked(partialPlans)
            throw error
        }
    }

    private func proposePipelinedGreedyDFlashLocked(
        dflashDrafter: QWDFlashDrafter,
        table: QWMTPEmbeddingTable,
        journalBuf: any MTLBuffer,
        items: [(b: Int, dSlot: QWDFlashSessionSlot, sess: QWEngineSession, pending: Int, count: Int)],
        slotDrafts: inout [[Int]],
        slotDraftedPairs: inout [Int]
    ) throws {
        let arb = gpuTurnArbitrator
        arb?.acquirePrimaryStepSync()
        defer { arb?.releasePrimaryStep() }
        let resolvedDraftVocab = dflashDrafter.effectiveDraftVocab(fullVocab: geometry.vocab)
        let vocabs = QWDFlashDrafter.resolveProposalVocabs(
            codebookVocab: dflashDrafter.config.vocabSize,
            draftVocab: resolvedDraftVocab, targetVocab: geometry.vocab
        )
        let anchorEmbed = dflashAnchorEmbed(dflashDrafter, table: table)
        var cbs: [any MTLCommandBuffer] = []
        cbs.reserveCapacity(items.count)
        var awaitedAll = false
        defer {
            if !awaitedAll {
                for cb in cbs { cb.waitUntilCompleted() }
            }
        }
        for item in items {
            dflashDrafter.invalidatePreprojectedContext()
            let cb = try dflashDrafter.enqueueGreedyPropose(
                hal: hal, slot: item.dSlot, cacheOffset: item.sess.dflashCacheOffset,
                pendingToken: item.pending, draftCount: item.count,
                draftVocab: resolvedDraftVocab, targetVocab: geometry.vocab,
                headStorage: headStorage,
                encodeHeadLogits: { enc, xRot16, xNorm16, _, yLogits32, rows, vocabRows in
                    try self.encodeDFlashHeadLogits(
                        enc, xRot16: xRot16, xNorm16: xNorm16,
                        yLogits32: yLogits32, rows: rows, vocabRows: vocabRows
                    )
                },
                encodeAnchorMaskEmbed: { enc, propX32, anchorToken, maskToken, rows in
                    try anchorEmbed(enc, propX32, anchorToken, maskToken, rows)
                },
                journalBuffer: journalBuf,
                journalByteOffset: item.b * 64
            )
            cbs.append(cb)
        }
        for cb in cbs { cb.waitUntilCompleted() }
        awaitedAll = true
        for cb in cbs {
            if cb.status != .completed || cb.error != nil {
                recordCommandBufferError(for: cb)
                throw hal.annotatedCommandBufferError(cb, context: "pipelined packed DFlash propose")
            }
        }
        let ptr = journalBuf.contents().assumingMemoryBound(to: Int32.self)
        withExtendedLifetime(journalBuf) {
            for item in items {
                let base = item.b * 16
                var toks: [Int] = []
                toks.reserveCapacity(item.count)
                for j in 0..<item.count {
                    let raw = Int(ptr[base + j])
                    toks.append((0..<vocabs.scoreVocab).contains(raw) ? raw : 0)
                }
                slotDrafts[item.b] = toks
                slotDraftedPairs[item.b] = 0
            }
        }
    }

    private func rollbackDraftedMTPPairsLocked(_ plans: [PackedSlotPlan]) {
        guard let mtpCache else { return }
        for plan in plans where plan.draftedPairs > 0 {
            guard let mtpHandle = plan.session.mtpKV else { continue }
            try? mtpCache.rollback(mtpHandle, by: plan.draftedPairs)
            if let view = try? mtpCache.layerViews(mtpHandle, layer: 0) {
                plan.session.mtpKVViews = [view]
            }
        }
    }

    private func proposePackedSlotDraftsLocked(
        session: QWEngineSession, pending: Int, maxDrafts: Int,
        batchWidth: Int, resolvedStrategy: QWDraftStrategy
    ) throws -> (
        drafts: [Int], proposals: [QWSpeculativeRoundResolver.DraftProposal],
        usedPLD: Bool, draftedPairs: Int
    ) {
        guard maxDrafts >= 1 else { return ([], [], false, 0) }
        let owner = session.stochastic
        let allowPLD = owner == nil || owner!.config.isGreedy
        if isWeightFreeSpeculation {
            guard allowPLD else { return ([], [], false, 0) }
            let ctx = pendingHistoryContext(session: session, pending: pending)
            let cand = Self.selectWeightFreeDrafts(
                history: session.tokenHistory, extraPending: ctx.extraPending,
                previousToken: ctx.previousToken, pending: pending,
                count: maxDrafts, isMoE: geometry.numExperts > 0,
                strategy: resolvedStrategy, recycler: session.tokenRecycler
            ) ?? []
            let props: [QWSpeculativeRoundResolver.DraftProposal] = owner != nil
                ? cand.map { .greedyToken($0) } : []
            return (cand, props, !cand.isEmpty, 0)
        }
        if allowPLD && resolvedStrategy != .mtp {
            let ctx = pendingHistoryContext(session: session, pending: pending)
            let dflashWin: Int? = dflashDrafter.map { df in
                df.config.slidingWindow > 0 ? min(df.config.slidingWindow, df.config.maxCacheSize) : df.config.maxCacheSize
            }
            let cand = QWContextCopyDrafter.selectHybridPLDDrafts(
                history: session.tokenHistory, extraToken: ctx.extraPending,
                previousToken: ctx.previousToken, pendingToken: pending,
                mode: resolvedStrategy, maxDrafts: maxDrafts,
                recycler: session.tokenRecycler, dflashContextWindow: dflashWin,
                suffixIndex: session.suffixCopyIndex
            )
            if !cand.isEmpty {
                let props: [QWSpeculativeRoundResolver.DraftProposal] = owner != nil
                    ? cand.map { .greedyToken($0) } : []
                return (cand, props, true, 0)
            }
        }
        if resolvedStrategy == .ngram { return ([], [], false, 0) }
        if let dflashDrafter, let dSlot = session.dflashSlot,
           session.dflashCacheOffset == session.position {
            if let owner {
                return try proposePackedDFlashStochasticLocked(
                    dflashDrafter: dflashDrafter, slot: dSlot, session: session,
                    owner: owner, pending: pending, maxDrafts: maxDrafts
                )
            }
            let g = try proposePackedDFlashLocked(
                dflashDrafter: dflashDrafter, slot: dSlot, session: session,
                pending: pending, maxDrafts: maxDrafts
            )
            return (g.drafts, [], g.usedPLD, g.draftedPairs)
        }
        if dflashDrafter == nil, let draft = mtpDraftEncoder, let mtpCache,
           let mtpHandle = session.mtpKV, let hidden = session.trunkHidden {
            if let owner {
                return try proposePackedMTPStochasticLocked(
                    draft: draft, mtpCache: mtpCache, mtpHandle: mtpHandle,
                    hidden: hidden, session: session, owner: owner,
                    pending: pending, maxDrafts: maxDrafts, batchWidth: batchWidth
                )
            }
            let g = try proposePackedMTPLocked(
                draft: draft, mtpCache: mtpCache, mtpHandle: mtpHandle,
                hidden: hidden, session: session, pending: pending,
                maxDrafts: maxDrafts, batchWidth: batchWidth
            )
            return (g.drafts, [], g.usedPLD, g.draftedPairs)
        }
        return ([], [], false, 0)
    }

    func proposePackedDFlashLocked(
        dflashDrafter: QWDFlashDrafter, slot dSlot: QWDFlashSessionSlot,
        session: QWEngineSession, pending: Int, maxDrafts: Int
    ) throws -> (drafts: [Int], usedPLD: Bool, draftedPairs: Int) {
        let arb = gpuTurnArbitrator
        arb?.acquirePrimaryStepSync()
        defer { arb?.releasePrimaryStep() }
        dflashDrafter.invalidatePreprojectedContext()
        let resolvedDraftVocab = dflashDrafter.effectiveDraftVocab(fullVocab: geometry.vocab)
        let proposed = try dflashDrafter.propose(
            hal: hal, slot: dSlot, cacheOffset: session.dflashCacheOffset,
            pendingToken: pending, draftCount: maxDrafts,
            draftVocab: resolvedDraftVocab, targetVocab: geometry.vocab,
            headStorage: headStorage,
            encodeHeadLogits: { enc, xRot16, xNorm16, _, yLogits32, rows, vocabRows in
                try self.encodeDFlashHeadLogits(
                    enc, xRot16: xRot16, xNorm16: xNorm16,
                    yLogits32: yLogits32, rows: rows, vocabRows: vocabRows
                )
            },
            encodeAnchorMaskEmbed: mtpDeviceEmbedding.map { dflashAnchorEmbed(dflashDrafter, table: $0) },
            embedding: { try self.copyEmbedRowRaw($0, to: $1) }
        )
        return (proposed.drafts, false, 0)
    }

    func proposePackedMTPLocked(
        draft: QWMTPDraftEncoder, mtpCache: QWKVCache, mtpHandle: QWKVHandle,
        hidden: QWTensorValue, session: QWEngineSession, pending: Int,
        maxDrafts: Int, batchWidth: Int
    ) throws -> (drafts: [Int], usedPLD: Bool, draftedPairs: Int) {
        let neuralCap = min(maxDrafts, batchWidth <= 2 ? 3 : 2)
        let basePairs = session.roundRecord.mtpPhysicalRows
        guard neuralCap >= 1, session.position <= draft.positionCapacity - neuralCap,
              basePairs <= mtpCache.maxTokensPerSeq - (neuralCap + 1),
              mtpCache.written(mtpHandle) == basePairs else {
            return ([], false, 0)
        }
        let needPairs = basePairs + neuralCap + 1
        try maybePrefixPagePressure(session: session) {
            if needPairs > mtpHandle.tokenCapacity {
                try mtpCache.grow(mtpHandle, to: needPairs)
                session.mtpKVViews = [try mtpCache.layerViews(mtpHandle, layer: 0)]
            }
            try mtpCache.prepareWrites(mtpHandle, positions: basePairs..<needPairs)
            if session.mtpKVViews.isEmpty {
                session.mtpKVViews = [try mtpCache.layerViews(mtpHandle, layer: 0)]
            }
        }
        let arb = gpuTurnArbitrator
        arb?.acquirePrimaryStepSync()
        defer { arb?.releasePrimaryStep() }
        let tokens = try QWMTPDraftChain.run(
            hal: hal, draft: draft, headStorage: headStorage,
            draftHead: mtpDraftHead, hidden: hidden, kv: session.mtpKVViews[0],
            pendingToken: pending, drafts: neuralCap,
            position: session.position, cacheRows: basePairs,
            mropeDelta: session.roundRecord.mropeDelta,
            selection: .gpuChecked, deviceEmbedding: mtpDeviceEmbedding,
            embedding: { try self.copyEmbedRow($0, to: $1) },
            gpuFailure: { session.stateFailed = true }
        )
        mtpCache.markWritten(mtpHandle, upTo: basePairs + tokens.count)
        return (tokens, false, tokens.count)
    }

    private func commitPackedVerifyPassLocked(
        plans: [PackedSlotPlan], active: inout [QWBatchSlotState],
        allTargets: [Int], scratch: QWPackedSpecBatchScratch
    ) throws -> [PackedCommitOutcome] {
        let window = scratch.verifyWindow
        dflashDrafter?.invalidatePreprojectedContext()
        var decisions: [QWGreedyRoundDecision] = []
        var slotRetainedPairs: [Int] = []
        var dflashSyncedFlags: [Bool] = []
        decisions.reserveCapacity(plans.count)
        slotRetainedPairs.reserveCapacity(plans.count)
        dflashSyncedFlags.reserveCapacity(plans.count)

        guard let commitCB = hal.makeUnretainedCommandBuffer() else {
            throw QWEngineDriverError.state("packed verify commit command buffer")
        }
        for (b, plan) in plans.enumerated() {
            let decision: QWGreedyRoundDecision
            if let owner = plan.session.stochastic {
                decision = try resolvePackedSlotStochasticDecision(
                    plan: plan, slot: active[plan.slotIdx], owner: owner, window: window
                )
            } else {
                decision = try resolvePackedSlotDecision(
                    plan: plan, slot: active[plan.slotIdx], allTargets: allTargets
                )
            }
            decisions.append(decision)
            let synced = dflashDrafter != nil && plan.session.dflashSlot != nil
                && plan.session.dflashCacheOffset == plan.session.position
            dflashSyncedFlags.append(synced)
            let retainedPairs = try encodePackedSlotCommitGPU(
                commitCB, batchIdx: b, plan: plan, decision: decision,
                dflashSynced: synced, window: window, scratch: scratch
            )
            slotRetainedPairs.append(retainedPairs)
        }
        let arb = gpuTurnArbitrator
        arb?.acquirePrimaryStepSync()
        defer { arb?.releasePrimaryStep() }
        commitCB.commit()
        commitCB.waitUntilCompleted()
        guard commitCB.status == .completed, commitCB.error == nil else {
            recordCommandBufferError(for: commitCB)
            throw hal.annotatedCommandBufferError(commitCB, context: "packed speculative commit GPU failure")
        }
        return try finalizePackedHostStateLocked(
            plans: plans, active: &active, decisions: decisions,
            slotRetainedPairs: slotRetainedPairs, dflashSyncedFlags: dflashSyncedFlags
        )
    }

    private func resolvePackedSlotDecision(
        plan: PackedSlotPlan, slot: QWBatchSlotState, allTargets: [Int]
    ) throws -> QWGreedyRoundDecision {
        let sess = plan.session
        let remaining = slot.maxNew - slot.output.generated.count
        let slotTargets = Array(allTargets[plan.rowOffset..<(plan.rowOffset + plan.rowCount)])
        let decision: QWGreedyRoundDecision
        if plan.drafts.isEmpty {
            let tok = slotTargets[0]
            let hitStop = slot.stopIDs.contains(tok)
            decision = QWGreedyRoundDecision(
                acceptedDrafts: 0,
                tokens: (hitStop || remaining <= 0) ? [] : [tok],
                stopped: hitStop,
                stoppedToken: hitStop ? tok : nil
            )
        } else {
            decision = try QWGreedyRoundDecision.make(
                geometry: geometry, drafts: plan.drafts, targetTokens: slotTargets,
                maxNew: remaining, stopIDs: slot.stopIDs
            )
        }
        let inputs = plan.inputTokens
        let pendingInHist = sess.tokenHistory.count > sess.position && sess.tokenHistory.last == inputs[0]
        let prevBeforePending: Int? = pendingInHist
            ? (sess.tokenHistory.count >= 2 ? sess.tokenHistory[sess.tokenHistory.count - 2] : nil)
            : sess.tokenHistory.last
        for r in (0..<min(inputs.count, slotTargets.count)).reversed() {
            let prev = (r == 0) ? prevBeforePending : inputs[r - 1]
            sess.tokenRecycler.recordTransition(previous: prev, current: inputs[r], next: slotTargets[r])
        }
        return decision
    }

    private func encodePackedSlotCommitGPU(
        _ commitCB: any MTLCommandBuffer, batchIdx b: Int, plan: PackedSlotPlan,
        decision: QWGreedyRoundDecision, dflashSynced: Bool,
        window: QWVerifyWindow, scratch: QWPackedSpecBatchScratch
    ) throws -> Int {
        let sess = plan.session
        let retained = decision.retainedRows
        let trunkHidden = sess.trunkHidden!
        let basePairs = sess.roundRecord.mtpPhysicalRows
        let noNeuralDraft = plan.usedPLD || plan.drafts.isEmpty
        let usesManagedPairs = mtpDraftEncoder != nil && dflashDrafter == nil
            && (noNeuralDraft || plan.draftedPairs < plan.drafts.count || mtpQuadraticSeeding)
        let retainedPairs: Int
        if usesManagedPairs, let mtpDraftEncoder, let mtpCache, let mtpHandle = sess.mtpKV {
            retainedPairs = min(retained, max(0, mtpDraftEncoder.positionCapacity - sess.position))
            let needEnd = basePairs + max(plan.draftedPairs, retainedPairs)
            try maybePrefixPagePressure(session: sess) {
                if needEnd > mtpHandle.tokenCapacity {
                    try mtpCache.grow(mtpHandle, to: needEnd)
                    sess.mtpKVViews = [try mtpCache.layerViews(mtpHandle, layer: 0)]
                }
                if needEnd > basePairs {
                    try mtpCache.prepareWrites(mtpHandle, positions: basePairs..<needEnd)
                }
                if sess.mtpKVViews.isEmpty {
                    sess.mtpKVViews = [try mtpCache.layerViews(mtpHandle, layer: 0)]
                }
            }
            try encodeNextNCommitResolution(
                commitCB, session: sess, draft: mtpDraftEncoder,
                window: window, trunkHidden: trunkHidden,
                basePairs: basePairs, retained: retained,
                usedPLD: noNeuralDraft, rowOffset: plan.rowOffset, explicitTokens: plan.inputTokens
            )
        } else if mtpCache != nil {
            retainedPairs = plan.rowCount >= 2 ? (try decision.retainedPairRows(drafts: plan.drafts.count)) : 0
        } else {
            retainedPairs = 0
        }

        if plan.rowCount >= 2 {
            try window.encodeRetainedPrefix(
                commitCB, hal: hal, checkpoint: scratch.checkpoints[b], decoder: gdnDecode,
                rec: sess.recSlab, ring: sess.ringSlab, trunkHidden: trunkHidden,
                activeRows: plan.rowCount, retaining: retained, carryRowOffset: plan.rowOffset
            )
        } else if retained > 0 {
            guard let enc = commitCB.makeComputeCommandEncoder() else {
                throw QWEngineDriverError.state("packed verify single-row carry encoder")
            }
            hal.touchKeepAlive(enc)
            defer { enc.endEncoding() }
            try QWVerifyWindow.encodeCopy(
                enc, hal: hal, source: try window.hiddenRow(plan.rowOffset), destination: trunkHidden
            )
        }
        if dflashSynced, let dflashDrafter, let dSlot = sess.dflashSlot, retained > 0 {
            try dflashDrafter.encodeContextUpdate(
                commitCB, slot: dSlot, startPosition: sess.position,
                totalCount: retained, srcRowOffset: plan.rowOffset
            )
        }
        return retainedPairs
    }

    private func finalizePackedHostStateLocked(
        plans: [PackedSlotPlan], active: inout [QWBatchSlotState],
        decisions: [QWGreedyRoundDecision], slotRetainedPairs: [Int], dflashSyncedFlags: [Bool]
    ) throws -> [PackedCommitOutcome] {
        var outcomes: [PackedCommitOutcome] = []
        outcomes.reserveCapacity(plans.count)
        for (b, plan) in plans.enumerated() {
            let decision = decisions[b]
            let retained = decision.retainedRows
            let sess = plan.session
            kvCache.markWritten(sess.kv, upTo: sess.position + plan.rowCount)
            let rollback = plan.rowCount - retained
            if rollback > 0 {
                try kvCache.rollback(sess.kv, by: rollback)
                sess.attnKVViews = try kvCache.layerViewsAll(sess.kv, layers: attnLayers)
                if let lsa = lsaOperator, let lsaState = sess.lsaBatchState {
                    lsa.truncatePosition(sess.position + retained, in: lsaState)
                }
            }
            if geometry.hasAnySlidingWindow || kvCache.hasSlidingWindow {
                try kvCache.recycleExpiredWindowPages(
                    sess.kv, currentPosition: sess.position + retained,
                    safetyMargin: geometry.descriptor.maxSpeculativeDrafts + QWKVCache.pageTokens
                )
            }
            if let mtpCache, let mtpHandle = sess.mtpKV {
                let basePairs = sess.roundRecord.mtpPhysicalRows
                let noNeuralDraft = plan.usedPLD || plan.drafts.isEmpty
                let usesManagedPairs = mtpDraftEncoder != nil && dflashDrafter == nil
                    && (noNeuralDraft || plan.draftedPairs < plan.drafts.count || mtpQuadraticSeeding)
                if usesManagedPairs {
                    try finalizeMTPPairCursor(
                        session: sess, mtpCache: mtpCache, mtpHandle: mtpHandle,
                        basePairs: basePairs, draftedPairs: plan.draftedPairs,
                        retainedPairs: slotRetainedPairs[b]
                    )
                } else {
                    let pairRollback = max(0, plan.draftedPairs - slotRetainedPairs[b])
                    if pairRollback > 0 {
                        try mtpCache.rollback(mtpHandle, by: pairRollback)
                        sess.mtpKVViews = [try mtpCache.layerViews(mtpHandle, layer: 0)]
                    }
                }
                sess.roundRecord.mtpPhysicalRows = basePairs + slotRetainedPairs[b]
            }
            sess.position += retained
            if dflashSyncedFlags[b] { sess.dflashCacheOffset = sess.position }
            sess.generated += decision.tokens.count
            sess.roundRecord.consumedCount = sess.position
            sess.roundRecord.absolutePosition = sess.position
            sess.roundRecord.outputCount = sess.generated
            if let next = decision.pendingToken {
                sess.roundRecord.pendingToken = next
                active[plan.slotIdx].pendingToken = next
            }
            if !decision.tokens.isEmpty {
                sess.tokenHistory.append(contentsOf: decision.tokens)
                sess.suffixCopyIndex.ingestCommitted(sess.tokenHistory)
            }
            mtpDraftProposals += plan.drafts.count
            mtpDraftAccepted += decision.acceptedDrafts
            outcomes.append(PackedCommitOutcome(
                slotIdx: plan.slotIdx, decision: decision, proposals: plan.drafts.count
            ))
        }
        return outcomes
    }
}
