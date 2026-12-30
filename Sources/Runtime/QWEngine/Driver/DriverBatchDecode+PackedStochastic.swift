// DriverBatchDecode+PackedStochastic.swift — Stochastic drafting & unified resolution for B=2..8 packed spec.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
import QWHead
import QWKV
import QWMTP

extension QWEngineDriver {
    func isSlotPackedSpecStochasticEligible(_ slot: QWBatchSlotState) -> Bool {
        guard let owner = slot.session.stochastic else { return true }
        if owner.config.hasExplicitSeed && !owner.config.isGreedy { return false }
        if !owner.config.isGreedy {
            if isWeightFreeSpeculation { return false }
            if dflashDrafter == nil && (mtpDraftEncoder == nil || mtpDeviceEmbedding == nil) {
                return false
            }
        }
        return true
    }

    func proposePackedDFlashStochasticLocked(
        dflashDrafter: QWDFlashDrafter,
        slot dSlot: QWDFlashSessionSlot,
        session: QWEngineSession,
        owner: QWStochasticSession,
        pending: Int,
        maxDrafts: Int
    ) throws -> (
        drafts: [Int],
        proposals: [QWSpeculativeRoundResolver.DraftProposal],
        usedPLD: Bool,
        draftedPairs: Int
    ) {
        if owner.config.isGreedy {
            let g = try proposePackedDFlashLocked(
                dflashDrafter: dflashDrafter, slot: dSlot, session: session,
                pending: pending, maxDrafts: maxDrafts
            )
            return (g.drafts, g.drafts.map { .greedyToken($0) }, g.usedPLD, g.draftedPairs)
        }
        let arb = gpuTurnArbitrator
        arb?.acquirePrimaryStepSync()
        defer { arb?.releasePrimaryStep() }
        dflashDrafter.invalidatePreprojectedContext()
        let resolvedDraftVocab = dflashDrafter.effectiveDraftVocab(fullVocab: geometry.vocab)
        let cfg = owner.config
        if dflashDrafter.stochasticProposalBuffers != nil {
            let draftBase = try owner.stream.reserveDraws(UInt64(maxDrafts))
            let selection = QWDFlashStochasticSelection(
                temperature: Float(max(cfg.temperature, 1e-6)),
                topK: cfg.topK, topP: cfg.topP,
                seed: owner.stream.seed, philoxOffsetBase: draftBase
            )
            let drafts = try dflashDrafter.proposeStochasticGPU(
                hal: hal, slot: dSlot, cacheOffset: session.dflashCacheOffset,
                pendingToken: pending, draftCount: maxDrafts, selection: selection,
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
            // Read immediately before the next slot reuses shared `stochasticProposalBuffers`.
            let read = try dflashDrafter.readStochasticProposals(count: drafts.count, vocabulary: geometry.vocab)
            return (read.drafts, read.proposals, false, 0)
        }
        let draftBase = try owner.stream.reserveDraws(UInt64(maxDrafts + 1) * UInt64(geometry.vocab))
        let draftStream = QWMTPRandomStream(seed: owner.stream.seed, drawIndex: draftBase)
        try draftStream.beginGumbelRound(drafts: maxDrafts, vocabulary: geometry.vocab, maxDrafts: 15)
        do {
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
                embedding: { try self.copyEmbedRowRaw($0, to: $1) },
                stochastic: (Float(max(cfg.temperature, 1e-6)), draftStream)
            )
            let props: [QWSpeculativeRoundResolver.DraftProposal] = proposed.proposals.map {
                .distribution(token: $0.token, distribution: $0.distribution)
            }
            return (proposed.drafts, props, false, 0)
        } catch {
            draftStream.cancelActiveRound()
            throw error
        }
    }

    func proposePackedMTPStochasticLocked(
        draft: QWMTPDraftEncoder,
        mtpCache: QWKVCache,
        mtpHandle: QWKVHandle,
        hidden: QWTensorValue,
        session: QWEngineSession,
        owner: QWStochasticSession,
        pending: Int,
        maxDrafts: Int,
        batchWidth: Int
    ) throws -> (
        drafts: [Int],
        proposals: [QWSpeculativeRoundResolver.DraftProposal],
        usedPLD: Bool,
        draftedPairs: Int
    ) {
        if owner.config.isGreedy {
            let g = try proposePackedMTPLocked(
                draft: draft, mtpCache: mtpCache, mtpHandle: mtpHandle, hidden: hidden,
                session: session, pending: pending, maxDrafts: maxDrafts, batchWidth: batchWidth
            )
            return (g.drafts, g.drafts.map { .greedyToken($0) }, g.usedPLD, g.draftedPairs)
        }
        guard let table = mtpDeviceEmbedding else { return ([], [], false, 0) }
        let neuralCap = min(maxDrafts, batchWidth <= 2 ? 3 : 2)
        let basePairs = session.roundRecord.mtpPhysicalRows
        guard neuralCap >= 1, session.position <= draft.positionCapacity - neuralCap,
              basePairs <= mtpCache.maxTokensPerSeq - (neuralCap + 1),
              mtpCache.written(mtpHandle) == basePairs else {
            return ([], [], false, 0)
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
        let cfg = owner.config
        let effTopK = cfg.topK > 0 ? min(cfg.topK, geometry.vocab) : geometry.vocab
        let drawBase = try owner.stream.reserveDraws(UInt64(neuralCap))
        let params = QWStochasticSelectionParams(
            temperature: cfg.temperature, topK: effTopK, topP: cfg.topP,
            repetitionPenalty: 1.0, seed: owner.stream.seed, philoxOffsetBase: drawBase
        )
        let arb = gpuTurnArbitrator
        arb?.acquirePrimaryStepSync()
        defer { arb?.releasePrimaryStep() }
        // `runStochastic` reads sparse proposals before returning so the next slot can reuse `draft.scratch.selector`.
        let res = try QWMTPDraftChain.runStochastic(
            hal: hal, draft: draft, headStorage: headStorage, draftHead: mtpDraftHead,
            hidden: hidden, kv: session.mtpKVViews[0], pendingToken: pending,
            drafts: neuralCap, position: session.position, cacheRows: basePairs,
            mropeDelta: session.roundRecord.mropeDelta, deviceEmbedding: table,
            params: params, gpuFailure: { session.stateFailed = true }
        )
        mtpCache.markWritten(mtpHandle, upTo: basePairs + res.tokens.count)
        return (res.tokens, res.proposals, false, res.tokens.count)
    }

    func resolvePackedSlotStochasticDecision(
        plan: PackedSlotPlan,
        slot: QWBatchSlotState,
        owner: QWStochasticSession,
        window: QWVerifyWindow
    ) throws -> QWGreedyRoundDecision {
        let sess = plan.session
        let remaining = slot.maxNew - slot.output.generated.count
        let ctx = pendingHistoryContext(session: sess, pending: plan.pendingToken)
        let useRepPenalty = owner.config.repetitionPenalty != 1.0
        if plan.drafts.isEmpty {
            let repHistory: [Int]
            if useRepPenalty {
                let extra = ctx.extraPending.map { [$0] } ?? []
                repHistory = sess.activeRepetitionHistory(extraTokens: extra)
            } else {
                repHistory = []
            }
            let dist = try owner.distribution(logits: try window.logitRow(plan.rowOffset), repetitionHistory: repHistory)
            let tok = try owner.stream.sampleTarget(dist)
            sess.roundRecord.samplerDrawIndex = owner.stream.drawsConsumed
            let hitStop = slot.stopIDs.contains(tok)
            return QWGreedyRoundDecision(
                acceptedDrafts: 0,
                tokens: (hitStop || remaining <= 0) ? [] : [tok],
                stopped: hitStop,
                stoppedToken: hitStop ? tok : nil
            )
        }
        guard plan.draftProposals.count == plan.drafts.count else {
            throw QWEngineDriverError.state("packed stochastic verify proposal count mismatch")
        }
        var extraHistory: [Int] = []
        extraHistory.reserveCapacity(1 + plan.drafts.count)
        let res = try QWSpeculativeRoundResolver.resolve(
            draftProposals: plan.draftProposals,
            gpuResolution: nil,
            stream: owner.stream,
            isGreedy: owner.config.isGreedy,
            maxNew: remaining,
            stopIDs: slot.stopIDs,
            constraint: nil,
            margin: 0,
            minProbability: 0,
            targetDistribution: { row, draftPrefix, _ in
                let repHistory: [Int]
                if useRepPenalty {
                    extraHistory.removeAll(keepingCapacity: true)
                    if let extra = ctx.extraPending { extraHistory.append(extra) }
                    extraHistory.append(contentsOf: draftPrefix)
                    repHistory = sess.activeRepetitionHistory(extraTokens: extraHistory)
                } else {
                    repHistory = []
                }
                return try owner.distribution(
                    logits: try window.logitRow(plan.rowOffset + row),
                    repetitionHistory: repHistory
                )
            }
        )
        sess.roundRecord.samplerDrawIndex = owner.stream.drawsConsumed
        return QWGreedyRoundDecision(
            acceptedDrafts: res.acceptedDrafts,
            tokens: res.tokens,
            stopped: res.stopped,
            stoppedToken: res.stoppedToken
        )
    }
}
