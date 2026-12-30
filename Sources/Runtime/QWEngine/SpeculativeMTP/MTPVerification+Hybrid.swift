// MTPVerification+Hybrid.swift — Hybrid shared-last-layer ECHO + suffix/periodic PLD
// speculative proposal and commit-time exact stream pair resolution for QWEngineDriver.

import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWKV
import QWMTP
import QWNorm

extension QWEngineDriver {
    static let moeSpecExpertBudgetEnv: String? = ProcessInfo.processInfo.environment["QW_MOE_SPEC_EXPERT_BUDGET"]

    /// Returns the active MoE-Spec (arXiv:2602.16052) unique-expert budget across `rows` verification tokens,
    /// or `0` when all routed experts should be evaluated losslessly.
    func activeMoESpecExpertBudget(rows: Int) -> Int {
        guard rows > 1, rows <= 16, geometry.numExperts > 0, geometry.expertsPerTok > 0 else {
            return 0
        }
        if let raw = Self.moeSpecExpertBudgetEnv {
            if raw.lowercased() == "auto" {
                let acceptRate = mtpDraftProposals >= 4
                    ? Double(mtpDraftAccepted) / Double(max(1, mtpDraftProposals))
                    : 0.75
                return QWMTPAdaptiveDepth.moeSpecDraftExpertBudget(
                    geometry: geometry, verifyRows: rows, acceptRate: acceptRate)
            }
            if let explicit = Int(raw), explicit > 0 {
                return QWMTPAdaptiveDepth.moeSpecDraftExpertBudget(
                    geometry: geometry, verifyRows: rows, explicitBudget: explicit)
            }
        }
        if tuning.moeSpecBudget > 0 {
            return QWMTPAdaptiveDepth.moeSpecDraftExpertBudget(
                geometry: geometry, verifyRows: rows, explicitBudget: tuning.moeSpecBudget)
        }
        return 0
    }

    struct MTPRoundProposal {
        let drafts: [Int]
        let proposals: [QWMTPGumbelProposal]
        let draftProposals: [QWSpeculativeRoundResolver.DraftProposal]
        let gpuProposalBuffers: QWSparseProposalBuffers?
        let draftedPairs: Int

        init(
            drafts: [Int],
            proposals: [QWMTPGumbelProposal] = [],
            draftProposals: [QWSpeculativeRoundResolver.DraftProposal] = [],
            gpuProposalBuffers: QWSparseProposalBuffers? = nil,
            draftedPairs: Int
        ) {
            self.drafts = drafts
            self.proposals = proposals
            self.draftProposals = draftProposals
            self.gpuProposalBuffers = gpuProposalBuffers
            self.draftedPairs = draftedPairs
        }
    }

    func pendingHistoryContext(session: QWEngineSession, pending: Int) -> (extraPending: Int?, previousToken: Int?) {
        let inHistory = session.tokenHistory.count > session.position && session.tokenHistory.last == pending
        if inHistory {
            let prev = session.tokenHistory.count >= 2 ? session.tokenHistory[session.tokenHistory.count - 2] : nil
            return (nil, prev)
        }
        return (pending, session.tokenHistory.last)
    }

    /// Aggregate cold-expert residency, staging slots, and live miss rate across `layersW` (`nil` when all experts fit UMA).
    func activeColdResidencyStats() -> (residentExperts: Int?, stagingSlots: Int?, missRate: Double?) {
        var minResident: Int? = nil
        var minStaging: Int? = nil
        var totalHits = 0
        var totalMisses = 0
        for layer in layersW {
            guard let st = layer.moe?.coldStreamer, st.residentExperts < st.totalExperts else { continue }
            minResident = minResident.map { min($0, st.residentExperts) } ?? st.residentExperts
            minStaging = minStaging.map { min($0, st.stagingSlots) } ?? st.stagingSlots
            if st.isDynamic {
                totalHits += st.dynamicHits
                totalMisses += st.dynamicMisses
            }
        }
        let total = totalHits + totalMisses
        return (minResident, minStaging, total >= 16 ? Double(totalMisses) / Double(total) : nil)
    }

    private func adaptiveDraftCount(count: Int, defaultTrunkBits: Int) -> Int {
        guard mtpAdaptiveDepth && geometry.numExperts > 0 && mtpDraftProposals >= 8 && count > 1 else {
            return count
        }
        let trunkBits = layersW.first?.gu.view.bits ?? defaultTrunkBits
        var expertBits = layersW.compactMap({ $0.moe?.gateUp.bits }).first ?? trunkBits
        let cold = activeColdResidencyStats()
        if let res = cold.residentExperts, geometry.numExperts > 0, res < geometry.numExperts {
            let missProb = cold.missRate ?? max(0.0, 1.0 - Double(res) / Double(geometry.numExperts))
            let mult = 1.0 + missProb * max(0.0, QWMoECostDraftPolicy.defaultColdMissCostMultiplier - 1.0)
            expertBits = max(expertBits, Int((Double(expertBits) * mult).rounded()))
        }
        let acceptRate = Double(mtpDraftAccepted) / Double(max(1, mtpDraftProposals))
        return QWAdaptiveDraftPolicy.optimalDraftCount(
            geometry: geometry, trunkBits: trunkBits, expertBits: expertBits,
            headBits: headStorage.bitsPerWeight,
            acceptRate: acceptRate, maxDrafts: count)
    }

    private func selectDFlashPLDCandidates(
        session: QWEngineSession,
        pending: Int,
        count: Int,
        resolvedStrategy: QWDraftStrategy
    ) -> [Int] {
        let ctx = pendingHistoryContext(session: session, pending: pending)
        let dflashWindow: Int? = dflashDrafter.map { df in
            df.config.slidingWindow > 0 ? min(df.config.slidingWindow, df.config.maxCacheSize) : df.config.maxCacheSize
        }
        var cand = QWContextCopyDrafter.selectHybridPLDDrafts(
            history: session.tokenHistory,
            extraToken: ctx.extraPending,
            previousToken: ctx.previousToken,
            pendingToken: pending,
            mode: resolvedStrategy,
            maxDrafts: count,
            recycler: session.tokenRecycler,
            dflashContextWindow: dflashWindow,
            suffixIndex: session.suffixCopyIndex
        )
        if cand.count > 7 && cand.count < 12 {
            cand = Array(cand.prefix(7))
        }
        return cand
    }

    func encodeDFlashHeadLogits(
        _ enc: any MTLComputeCommandEncoder,
        xRot16: QWTensorValue,
        xNorm16: QWTensorValue,
        yLogits32: QWTensorValue,
        rows: Int,
        vocabRows: Int
    ) throws {
        let logitScale = dflashDrafter?.config.logitOutputMultiplier ?? geometry.logitOutputMultiplier
        if let draftHead = mtpDraftHead {
            if rows == 1 {
                try draftHead.encode(enc, hal: hal, x: xRot16, y: yLogits32, vocabRows: vocabRows)
            } else {
                try draftHead.encodeBatched(enc, hal: hal, x: xRot16, y: yLogits32, m: rows, vocabRows: vocabRows)
            }
            if logitScale != 1.0 {
                enc.memoryBarrier(scope: .buffers)
                try head.encodeSoftcapF32(enc, logits: yLogits32, count: rows * vocabRows,
                                          softcap: 0.0, logitScale: logitScale)
            }
            return
        }
        try QWDFlashDrafter.encodeSlicedHeadLogits(
            enc, hal: hal, headStorage: headStorage, geometry: geometry,
            xRot16: xRot16, xNorm16: xNorm16, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows,
            softcap: 0.0, logitScale: logitScale, w4a8Scratch: dflashDrafter?.w4a8Scratch
        )
    }

    func dflashAnchorEmbed(
        _ dflashDrafter: QWDFlashDrafter, table: QWMTPEmbeddingTable
    ) -> (any MTLComputeCommandEncoder, QWTensorValue, Int, Int, Int) throws -> Void {
        { enc, propX32, anchorToken, maskToken, rows in
            dflashDrafter.encodeStagePropBF16(
                enc, tableBuffer: table.buffer, byteOffset: table.byteOffset,
                propX: propX32, anchorToken: anchorToken, maskToken: maskToken, rows: rows)
        }
    }

    func prepareAsyncDFlashOrPLDRound(
        session: QWEngineSession, dflashDrafter: QWDFlashDrafter, dSlot: QWDFlashSessionSlot,
        pending: Int, count: Int, table: QWMTPEmbeddingTable,
        owner: QWStochasticSession? = nil
    ) throws -> AsyncNeuralDraftPlan {
        let resolvedStrategy = (try? QWDraftStrategy.resolve(mtpDraftStrategy)) ?? .hybrid
        if owner == nil,
           let cand = proposeCanonicalOrFilteredDrafts(
            constraint: activeConstraint?.constraint, maxCount: count,
            fallbackCandidates: {
                guard resolvedStrategy != .mtp else { return nil }
                let raw = selectDFlashPLDCandidates(
                    session: session, pending: pending, count: count, resolvedStrategy: resolvedStrategy)
                return raw.isEmpty ? nil : raw
            }), !cand.isEmpty {
            session.dflashRoundStartNs = nil
            session.moeDraftProbs.removeAll(keepingCapacity: true)
            return .pld(cand)
        }
        let dflashCap = min(count, max(7, dflashDrafter.config.blockSize - 1))
        let canAdapt = resolvedStrategy != .mtp
        let activeCount = canAdapt ? session.dflashPolicy.selectDraftCount(maxDrafts: dflashCap) : dflashCap
        session.dflashRoundStartNs = canAdapt ? DispatchTime.now().uptimeNanoseconds : nil
        let tokPtr = table.tokens.contents().assumingMemoryBound(to: Int32.self)
        withExtendedLifetime(table.tokens) { tokPtr[0] = Int32(pending) }
        let resolvedDraftVocab = dflashDrafter.effectiveDraftVocab(fullVocab: geometry.vocab)
        let draftCB: any MTLCommandBuffer
        do {
            if let owner, !owner.config.isGreedy {
                let draftBase = try owner.stream.reserveDraws(UInt64(activeCount))
                let selection = QWDFlashStochasticSelection(
                    temperature: Float(max(owner.config.temperature, 1e-6)),
                    topK: owner.config.topK, topP: owner.config.topP,
                    seed: owner.stream.seed, philoxOffsetBase: draftBase)
                draftCB = try dflashDrafter.enqueueStochasticPropose(
                    hal: hal, slot: dSlot, cacheOffset: session.dflashCacheOffset,
                    pendingToken: pending, draftCount: activeCount, selection: selection,
                    draftVocab: resolvedDraftVocab, targetVocab: geometry.vocab,
                    headStorage: headStorage,
                    encodeHeadLogits: { enc, xRot16, xNorm16, _, yLogits32, rows, vocabRows in
                        try self.encodeDFlashHeadLogits(
                            enc, xRot16: xRot16, xNorm16: xNorm16, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows)
                    },
                    encodeAnchorMaskEmbed: dflashAnchorEmbed(dflashDrafter, table: table),
                    journalBuffer: table.tokens, journalByteOffset: 4)
            } else {
                draftCB = try dflashDrafter.enqueueGreedyPropose(
                    hal: hal, slot: dSlot, cacheOffset: session.dflashCacheOffset,
                    pendingToken: pending, draftCount: activeCount,
                    draftVocab: resolvedDraftVocab, targetVocab: geometry.vocab,
                    headStorage: headStorage,
                    encodeHeadLogits: { enc, xRot16, xNorm16, _, yLogits32, rows, vocabRows in
                        try self.encodeDFlashHeadLogits(
                            enc, xRot16: xRot16, xNorm16: xNorm16, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows)
                    },
                    encodeAnchorMaskEmbed: dflashAnchorEmbed(dflashDrafter, table: table),
                    journalBuffer: table.tokens, journalByteOffset: 4)
            }
        } catch {
            admission.commandBufferErrors += 1; throw error
        }
        return .asyncNeural(draftCBs: [draftCB], draftedPairs: activeCount)
    }

    func proposeDFlashOrPLDRound(
        session: QWEngineSession, dflashDrafter: QWDFlashDrafter, dSlot: QWDFlashSessionSlot,
        pending: Int, count: Int, owner: QWStochasticSession?,
        draftCompleted: ((any MTLCommandBuffer) throws -> Void)?
    ) throws -> MTPRoundProposal {
        let resolvedStrategy = (try? QWDraftStrategy.resolve(mtpDraftStrategy)) ?? .hybrid
        let canUseCanonical = (owner == nil || owner?.config.isGreedy == true) && !mtpStageProfiling
        let canAdapt = !mtpStageProfiling && resolvedStrategy != .mtp
        if canUseCanonical,
           let cand = proposeCanonicalOrFilteredDrafts(
               constraint: activeConstraint?.constraint, maxCount: count,
               fallbackCandidates: {
                   (resolvedStrategy != .mtp) ? selectDFlashPLDCandidates(
                       session: session, pending: pending, count: count, resolvedStrategy: resolvedStrategy) : nil
               }), !cand.isEmpty {
            lastRoundUsedPLD = true; mtpDraftProposals += cand.count; session.dflashRoundStartNs = nil
            session.moeDraftProbs.removeAll(keepingCapacity: true)
            return MTPRoundProposal(drafts: cand, proposals: [], draftedPairs: cand.count)
        }
        let resolvedDraftVocab = dflashDrafter.effectiveDraftVocab(fullVocab: geometry.vocab)
        let proposalBytes = dflashDrafter.streamedProposalBytes(
            headStorage: headStorage,
            draftVocab: resolvedDraftVocab
        )
        let dflashCap = min(count, max(7, dflashDrafter.config.blockSize - 1))
        let isGreedyRound = (owner == nil || owner?.config.isGreedy == true)
        let coldStats = activeColdResidencyStats()
        var denseBytes = 0.0, denseElems = 0.0, expertBytes = 0.0, expertElems = 0.0
        @inline(__always) func acc(_ w: QWWeightView, bytes: inout Double, elems: inout Double) {
            guard w.n > 0, w.k > 0 else { return }
            bytes += Double(w.n) * Double(w.containerKind.rowBytes(k: w.k))
            elems += Double(w.n) * Double(w.k)
        }
        for layer in layersW {
            if let a = layer.attn { acc(a.qkvProj, bytes: &denseBytes, elems: &denseElems); acc(a.o, bytes: &denseBytes, elems: &denseElems) }
            if let g = layer.gdn { acc(g.inProj, bytes: &denseBytes, elems: &denseElems); acc(g.out, bytes: &denseBytes, elems: &denseElems) }
            if let h = layer.hca {
                if let f = h.wFusedIn { acc(f, bytes: &denseBytes, elems: &denseElems) }
                else if let q = h.wQUpGate { acc(q, bytes: &denseBytes, elems: &denseElems) }
                if let wa = h.woA { acc(wa, bytes: &denseBytes, elems: &denseElems) }
                if let wb = h.woB { acc(wb, bytes: &denseBytes, elems: &denseElems) }
            }
            if let sc = layer.shortConv { acc(sc.inProj, bytes: &denseBytes, elems: &denseElems); acc(sc.outProj, bytes: &denseBytes, elems: &denseElems) }
            if let m = layer.moe {
                if let sgu = m.sharedGateUp { acc(sgu, bytes: &denseBytes, elems: &denseElems) }
                if let sdn = m.sharedDown { acc(sdn, bytes: &denseBytes, elems: &denseElems) }
                acc(m.gateUp, bytes: &expertBytes, elems: &expertElems)
                acc(m.down, bytes: &expertBytes, elems: &expertElems)
            } else {
                acc(layer.gu.view, bytes: &denseBytes, elems: &denseElems)
                acc(layer.down, bytes: &denseBytes, elems: &denseElems)
            }
        }
        let denseBPW = denseElems > 0 ? 8.0 * denseBytes / denseElems : 4.5
        let expertBPW = expertElems > 0 ? 8.0 * expertBytes / expertElems : 3.5
        let headBPW = headStorage.bitsPerWeight
        let useMoECost = isGreedyRound && canAdapt
            && session.ensureMoECostPolicy(
                geometry: geometry,
                denseBits: denseBPW,
                expertBits: expertBPW,
                headBits: headBPW,
                drafterWeightBytes: proposalBytes,
                denseMaxPairRows: denseVerifyMaxPairRows,
                residentExpertsPerLayer: coldStats.residentExperts,
                coldStagingSlots: coldStats.stagingSlots
            )
        let activeCount = useMoECost
            ? dflashCap
            : (canAdapt ? session.dflashPolicy.selectDraftCount(maxDrafts: dflashCap) : dflashCap)
        session.dflashRoundStartNs = (!useMoECost && canAdapt) ? DispatchTime.now().uptimeNanoseconds : nil
        session.moeDraftProbs.removeAll(keepingCapacity: true)
        if let owner, !owner.config.isGreedy,
           dflashDrafter.stochasticProposalBuffers != nil {
            let draftBase = try owner.stream.reserveDraws(UInt64(activeCount))
            let selection = QWDFlashStochasticSelection(
                temperature: Float(max(owner.config.temperature, 1e-6)),
                topK: owner.config.topK, topP: owner.config.topP,
                seed: owner.stream.seed, philoxOffsetBase: draftBase)
            let drafts: [Int]
            do {
                drafts = try dflashDrafter.proposeStochasticGPU(
                    hal: hal, slot: dSlot, cacheOffset: session.dflashCacheOffset,
                    pendingToken: pending, draftCount: activeCount, selection: selection,
                    draftVocab: resolvedDraftVocab, targetVocab: geometry.vocab,
                    headStorage: headStorage,
                    encodeHeadLogits: { enc, xRot16, xNorm16, _, yLogits32, rows, vocabRows in
                        try self.encodeDFlashHeadLogits(
                            enc, xRot16: xRot16, xNorm16: xNorm16, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows)
                    },
                    encodeAnchorMaskEmbed: mtpDeviceEmbedding.map { dflashAnchorEmbed(dflashDrafter, table: $0) },
                    embedding: { try self.copyEmbedRowRaw($0, to: $1) },
                    completed: draftCompleted)
            } catch {
                admission.commandBufferErrors += 1; throw error
            }
            mtpDraftProposals += drafts.count
            return MTPRoundProposal(
                drafts: drafts, proposals: [], draftProposals: [],
                gpuProposalBuffers: dflashDrafter.stochasticProposalBuffers,
                draftedPairs: drafts.count
            )
        }
        let draftStream: QWMTPRandomStream? = try owner.map { o in
            let draftBase = try o.stream.reserveDraws(UInt64(activeCount + 1) * UInt64(geometry.vocab))
            let ds = QWMTPRandomStream(seed: o.stream.seed, drawIndex: draftBase)
            try ds.beginGumbelRound(drafts: activeCount, vocabulary: geometry.vocab, maxDrafts: 15)
            return ds
        }
        let proposed: (drafts: [Int], proposals: [QWMTPGumbelProposal])
        do {
            proposed = try dflashDrafter.propose(
                hal: hal, slot: dSlot, cacheOffset: session.dflashCacheOffset,
                pendingToken: pending, draftCount: activeCount,
                draftVocab: resolvedDraftVocab, targetVocab: geometry.vocab,
                headStorage: headStorage,
                encodeHeadLogits: { enc, xRot16, xNorm16, _, yLogits32, rows, vocabRows in
                    try self.encodeDFlashHeadLogits(
                        enc, xRot16: xRot16, xNorm16: xNorm16, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows)
                },
                encodeAnchorMaskEmbed: mtpDeviceEmbedding.map { dflashAnchorEmbed(dflashDrafter, table: $0) },
                embedding: { try self.copyEmbedRowRaw($0, to: $1) },
                stochastic: draftStream.map { ds in
                    let temp = owner?.config.isGreedy == true ? Float(1e-6) : Float(owner?.config.temperature ?? 1.0)
                    return (temp, ds)
                },
                completed: draftCompleted)
        } catch {
            draftStream?.cancelActiveRound()
            admission.commandBufferErrors += 1; throw error
        }
        var drafts = proposed.drafts
        var draftProposals: [QWSpeculativeRoundResolver.DraftProposal] = !proposed.proposals.isEmpty
            ? proposed.proposals.map { .distribution(token: $0.token, distribution: $0.distribution) }
            : []
        if useMoECost, drafts.count > 1, let policy = session.moeCostPolicy {
            dflashDrafter.readDraftTop1Probabilities(count: drafts.count, into: &session.moeDraftProbs)
            let kOpt = policy.optimalDraftCount(
                draftProbs: session.moeDraftProbs, minDrafts: 1, denseMaxPairRows: denseVerifyMaxPairRows)
            if kOpt < drafts.count {
                drafts.removeLast(drafts.count - kOpt)
                if draftProposals.count > kOpt {
                    draftProposals.removeLast(draftProposals.count - kOpt)
                }
            }
        }
        mtpDraftProposals += drafts.count
        return MTPRoundProposal(
            drafts: drafts, proposals: [], draftProposals: draftProposals, draftedPairs: drafts.count
        )
    }

    func proposeEchoOrPLDRound(
        session: QWEngineSession,
        echoDrafter: QWEchoDraftEncoder,
        hidden: QWTensorValue,
        views: (k: QWKVLayerView, v: QWKVLayerView),
        pending: Int,
        count: Int,
        basePairs: Int,
        owner: QWStochasticSession?,
        draftCompleted: ((any MTLCommandBuffer) throws -> Void)?
    ) throws -> MTPRoundProposal {
        try proposeHybridRound(
            session: session, pending: pending, count: count,
            defaultTrunkBits: 8, owner: owner, traceTag: "[echo-draft]",
            useFullNeuralDepth: { $0 == .mtp || mtpStageProfiling || owner != nil },
            proposeNeural: { neuralCount, sampledToken, stopAfterDraft in
                if let owner, !owner.config.isGreedy, !mtpStageProfiling,
                   mtpDeviceEmbedding != nil {
                    let drawBase = try owner.stream.reserveDraws(UInt64(neuralCount))
                    let params = QWStochasticSelectionParams(
                        temperature: owner.config.temperature, topK: owner.config.topK, topP: owner.config.topP,
                        repetitionPenalty: 1.0, seed: owner.config.seed, philoxOffsetBase: drawBase)
                    return try echoDrafter.proposeStochastic(
                        driver: self, initialStream: hidden, kv: views,
                        pendingToken: pending, cacheRows: basePairs, drafts: neuralCount,
                        params: params, writeLogitsOnFinalDraft: false, completed: draftCompleted)
                }
                let toks = try echoDrafter.propose(
                    driver: self, initialStream: hidden, kv: views,
                    pendingToken: pending, cacheRows: basePairs, drafts: neuralCount,
                    sampledToken: sampledToken, shouldStopAfterDraft: stopAfterDraft,
                    writeLogitsOnFinalDraft: mtpStageProfiling, completed: draftCompleted)
                return (toks, [])
            })
    }

    func proposeNextNOrPLDRound(
        session: QWEngineSession,
        draftEncoder: QWMTPDraftEncoder,
        hidden: QWTensorValue,
        views: (k: QWKVLayerView, v: QWKVLayerView),
        pending: Int,
        count: Int,
        basePairs: Int,
        owner: QWStochasticSession?,
        draftCompleted: ((any MTLCommandBuffer) throws -> Void)?
    ) throws -> MTPRoundProposal {
        let neuralCap = QWAdaptiveDraftPolicy.neuralDepthCap(
            isStochastic: owner != nil, stageProfiling: mtpStageProfiling,
            hasDeviceEmbedding: mtpDeviceEmbedding != nil, numExperts: geometry.numExperts)
        return try proposeHybridRound(
            session: session, pending: pending, count: count,
            defaultTrunkBits: 4, owner: owner, traceTag: "[draft]",
            maxHybridNeuralDepth: neuralCap,
            useFullNeuralDepth: { !($0 == .ngram && owner == nil && !mtpStageProfiling) },
            proposeNeural: { neuralCount, sampledToken, stopAfterDraft in
                if let owner, !owner.config.isGreedy, !mtpStageProfiling,
                   let table = mtpDeviceEmbedding {
                    let drawBase = try owner.stream.reserveDraws(UInt64(neuralCount))
                    let params = QWStochasticSelectionParams(
                        temperature: owner.config.temperature, topK: owner.config.topK, topP: owner.config.topP,
                        repetitionPenalty: 1.0, seed: owner.config.seed, philoxOffsetBase: drawBase)
                    let res = try QWMTPDraftChain.runStochastic(
                        hal: hal, draft: draftEncoder, headStorage: headStorage,
                        draftHead: mtpDraftHead, hidden: hidden, kv: views,
                        pendingToken: pending, drafts: neuralCount, position: session.position,
                        cacheRows: basePairs, mropeDelta: session.roundRecord.mropeDelta,
                        deviceEmbedding: table, params: params,
                        completed: draftCompleted, gpuFailure: { self.commandBufferErrors += 1 })
                    return (res.tokens, res.proposals)
                }
                let devEmb = (owner != nil && !(owner?.config.isGreedy ?? false)) ? nil : mtpDeviceEmbedding
                let toks = try QWMTPDraftChain.run(
                    hal: hal, draft: draftEncoder, headStorage: headStorage,
                    draftHead: mtpDraftHead, hidden: hidden, kv: views,
                    pendingToken: pending, drafts: neuralCount, position: session.position, cacheRows: basePairs,
                    mropeDelta: session.roundRecord.mropeDelta,
                    selection: .gpuChecked, deviceEmbedding: devEmb,
                    embedding: { try self.copyEmbedRow($0, to: $1) },
                    sampledToken: sampledToken, shouldStopAfterDraft: stopAfterDraft,
                    writeLogitsOnFinalDraft: mtpStageProfiling,
                    completed: draftCompleted, gpuFailure: { self.commandBufferErrors += 1 })
                return (toks, [])
            })
    }

    private func proposeHybridRound(
        session: QWEngineSession,
        pending: Int,
        count: Int,
        defaultTrunkBits: Int,
        owner: QWStochasticSession?,
        traceTag: String,
        maxHybridNeuralDepth: Int? = nil,
        useFullNeuralDepth: (QWDraftStrategy) -> Bool,
        proposeNeural: (
            _ neuralCount: Int,
            _ sampledToken: ((QWTensorValue) throws -> Int)?,
            _ stopAfterDraft: ((QWTensorValue, Int) throws -> Bool)?
        ) throws -> (drafts: [Int], proposals: [QWSpeculativeRoundResolver.DraftProposal])
    ) throws -> MTPRoundProposal {
        let effectiveCount = adaptiveDraftCount(count: count, defaultTrunkBits: defaultTrunkBits)
        let resolvedStrategy = (try? QWDraftStrategy.resolve(mtpDraftStrategy)) ?? .hybrid
        let (extraPending, previousToken) = pendingHistoryContext(session: session, pending: pending)
        if let chosen = zeroCostContextDrafts(
            session: session, pending: pending, count: count,
            owner: owner, constraint: activeConstraint?.constraint
        ), !chosen.isEmpty {
            lastRoundUsedPLD = true
            lastDraftedPairs = 0
            mtpDraftProposals += chosen.count
            return MTPRoundProposal(
                drafts: chosen,
                draftProposals: owner != nil ? chosen.map { .greedyToken($0) } : [],
                draftedPairs: 0)
        }
        guard !isSparseMoENeuralBackoffEligible || (session.neuralDraftBackoff?.shouldSpeculate ?? true) else {
            throw QWEngineDriverError.state("sparse MoE neural speculative drafting skipped during cooldown")
        }

        var neuralCount = useFullNeuralDepth(resolvedStrategy) ? effectiveCount : 1
        if resolvedStrategy == .hybrid, !mtpStageProfiling, let maxHybridNeuralDepth {
            neuralCount = min(neuralCount, max(1, maxHybridNeuralDepth))
        }
        var extraDrafts: [Int] = extraPending.map { [$0] } ?? []
        var fallbackProposals: [QWSpeculativeRoundResolver.DraftProposal] = []
        let sampledToken: ((QWTensorValue) throws -> Int)? = owner.flatMap { owner in
            guard !owner.config.isGreedy else { return nil }
            return { logits in
                let draftHistory = owner.config.repetitionPenalty == 1.0
                    ? [] : session.activeRepetitionHistory(extraTokens: extraDrafts)
                let dist = try owner.distribution(logits: logits, repetitionHistory: draftHistory)
                let tok = try dist.sampleToken(uniform: try owner.stream.nextUniformUpper24(), version: .upper24)
                fallbackProposals.append(.distribution(token: tok, distribution: dist))
                extraDrafts.append(tok)
                return tok
            }
        }
        let needsAdaptiveStop = mtpAdaptiveDepth && owner == nil && (neuralCount > 1 || mtpStageProfiling)
        let stopAfterDraft: ((QWTensorValue, Int) throws -> Bool)? = needsAdaptiveStop ? { logits, completedDrafts in
            if completedDrafts >= neuralCount && !self.mtpStageProfiling { return false }
            let values = logits.region.pointer.advanced(by: logits.offset).assumingMemoryBound(to: Float.self)
            let entropy = try QWMTPAdaptiveDepth.normalizedEntropy(
                UnsafeBufferPointer(start: values, count: logits.shape.elementCount))
            self.pendingMTPAdaptiveEntropy?.append(entropy)
            return try QWMTPAdaptiveDepth.shouldStop(
                normalizedEntropy: entropy, threshold: self.mtpAdaptiveEntropyThreshold,
                completedDrafts: completedDrafts, maximumDrafts: neuralCount)
        } : nil

        let tDraft0 = Self.decodeTraceEnabled ? Date() : nil
        let result = try proposeNeural(neuralCount, sampledToken, stopAfterDraft)
        var drafts = result.drafts
        var draftProposals = result.proposals.isEmpty ? fallbackProposals : result.proposals
        if owner?.config.isGreedy == true && draftProposals.isEmpty {
            draftProposals = drafts.map { .greedyToken($0) }
        }
        let draftedPairs = drafts.count
        let isMoE = geometry.numExperts > 0
        if owner == nil, !mtpStageProfiling, resolvedStrategy != .mtp, count > drafts.count {
            let contMinMatch = (isMoE && resolvedStrategy != .ngram) ? 6 : 4
            if let cont = QWContextCopyDrafter.drafts(
                history: session.tokenHistory, extraToken: extraPending, trailingTokens: drafts,
                maxCount: count - drafts.count, minMatchLen: contMinMatch),
               !cont.tokens.isEmpty {
                let extra = cont.matchLen >= 6 ? (count - drafts.count) : 1
                drafts.append(contentsOf: cont.tokens.prefix(max(1, extra)))
            }
            if !isMoE, drafts.count < count {
                session.tokenRecycler.appendDrafts(
                    into: &drafts, maxCount: count,
                    previousToken: previousToken, pendingToken: pending,
                    maxUnigramFallbacks: 2)
            }
        }
        if let tDraft0 {
            FileHandle.standardError.write(Data(String(
                format: "%@ pos=%d count=%d wall=%.2fms\n",
                traceTag, session.position, drafts.count, Date().timeIntervalSince(tDraft0) * 1000).utf8))
        }
        lastDraftedPairs = draftedPairs
        mtpDraftProposals += drafts.count
        return MTPRoundProposal(drafts: drafts, draftProposals: draftProposals, draftedPairs: draftedPairs)
    }

    private func stageCommitDeviceEmbeddings(
        _ enc: any MTLComputeCommandEncoder, tokens: ArraySlice<Int>, destination: QWTensorValue,
        tokenSlotOffset: Int = 0
    ) throws {
        guard let table = mtpDeviceEmbedding,
              tokenSlotOffset >= 0, tokenSlotOffset + tokens.count <= 32 else { return }
        let ids = table.tokens.contents().assumingMemoryBound(to: Int32.self)
        let baseSlot = 32 + tokenSlotOffset
        withExtendedLifetime(table.tokens) {
            for (i, tok) in tokens.enumerated() { ids[baseSlot + i] = Int32(tok) }
        }
        enc.useResource(table.buffer, usage: .read)
        enc.useResource(table.tokens, usage: .read)
        try table.encodeRows(enc, tokensBuffer: table.tokens, tokensByteOffset: baseSlot * 4,
                             rows: tokens.count, destination: destination)
        if geometry.useUnitEmbedNorm, tokens.count > 0 {
            enc.memoryBarrier(scope: .buffers)
            try QWNorm.encodeUnitRMSNorm(
                enc, hal: hal, x: destination, out: destination,
                rows: tokens.count, hidden: geometry.hidden, eps: geometry.rmsEps)
        }
    }

    func encodeEchoCommitResolution(
        _ cb: any MTLCommandBuffer, session: QWEngineSession, echoDrafter: QWEchoDraftEncoder,
        window: QWVerifyWindow, trunkHidden: QWTensorValue, basePairs: Int,
        retained: Int, usedPLD: Bool
    ) throws {
        guard let views = session.mtpKVViews.first, let windowStream = window.mhcStream else {
            throw QWEngineDriverError.state("ECHO commit resolution requires MTP KV views and window mHC stream")
        }
        let streamElems = echoDrafter.streams * geometry.hidden, streamBytes = streamElems * 4
        let hasDeviceEmbed = mtpDeviceEmbedding != nil
        let targetRows = usedPLD ? retained : (retained - 1)
        guard targetRows >= 1 else { return }
        let tokens = usedPLD ? verifiedInputs[0..<retained] : verifiedInputs[1..<retained]
        let embSlice = hasDeviceEmbed
            ? echoDrafter.embedBuf.slice(byteOffset: 0, count: targetRows * geometry.hidden, dtype: .f16)
            : try echoDrafter.stageEmbeddings(driver: self, tokens: tokens)
        let prevSlice: QWTensorValue
        if !usedPLD {
            prevSlice = windowStream.slice(byteOffset: 0, count: targetRows * streamElems, dtype: .f32)
        } else if retained == 1 {
            prevSlice = trunkHidden
        } else {
            guard let prepBlit = cb.makeBlitCommandEncoder() else {
                throw QWEngineDriverError.state("ECHO PLD commit stage blit encoder")
            }
            prepBlit.copy(from: trunkHidden.region.buffer,
                          sourceOffset: trunkHidden.region.base + trunkHidden.offset,
                          to: echoDrafter.prevStreamBuf.region.buffer,
                          destinationOffset: echoDrafter.prevStreamBuf.region.base + echoDrafter.prevStreamBuf.offset,
                          size: streamBytes)
            prepBlit.copy(from: windowStream.region.buffer,
                          sourceOffset: windowStream.region.base + windowStream.offset,
                          to: echoDrafter.prevStreamBuf.region.buffer,
                          destinationOffset: echoDrafter.prevStreamBuf.region.base + echoDrafter.prevStreamBuf.offset + streamBytes,
                          size: (retained - 1) * streamBytes)
            prepBlit.endEncoding()
            prevSlice = echoDrafter.prevStreamBuf.slice(byteOffset: 0, count: retained * streamElems, dtype: .f32)
        }
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw QWEngineDriverError.state("ECHO verify refresh compute encoder")
        }
        do {
            hal.touchKeepAlive(enc)
            enc.useResource(echoDrafter.region.buffer, usage: [.read, .write])
            if hasDeviceEmbed { try stageCommitDeviceEmbeddings(enc, tokens: tokens, destination: embSlice) }
            try echoDrafter.encodeSeedChunk(
                enc, driver: self, prevStream: prevSlice, embeddings: embSlice, kv: views,
                cacheRows: usedPLD ? basePairs : (basePairs + 1), rows: targetRows)
        } catch {
            enc.endEncoding()
            throw error
        }
        enc.endEncoding()
    }

    func encodeNextNCommitResolution(
        _ cb: any MTLCommandBuffer, session: QWEngineSession, draft: QWMTPDraftEncoder,
        window: QWVerifyWindow, trunkHidden: QWTensorValue, basePairs: Int,
        retained: Int, usedPLD: Bool, rowOffset: Int = 0, explicitTokens: [Int]? = nil
    ) throws {
        guard let views = session.mtpKVViews.first else {
            throw QWEngineDriverError.state("NextN commit resolution requires MTP KV views")
        }
        let h = geometry.hidden
        let seedable = min(retained, max(0, draft.positionCapacity - session.position))
        let rows = usedPLD ? seedable : (seedable - 1)
        guard seedable >= (usedPLD ? 1 : 2) else { return }
        let srcTokens = explicitTokens ?? verifiedInputs
        let tokens = usedPLD ? srcTokens[0..<seedable] : srcTokens[1..<seedable]
        let baseRow = rowOffset + (usedPLD ? 0 : 1)
        let embSlice = QWTensorValue(region: window.embeddings.region,
                                     offset: window.embeddings.offset + baseRow * h * 2,
                                     shape: QWTensorShape([rows * h], .f16))
        let trunkSlice = QWTensorValue(region: window.hidden.region,
                                       offset: window.hidden.offset + baseRow * h * 2,
                                       shape: QWTensorShape([rows * h], .f16))
        let prevHidden = usedPLD ? trunkHidden : (try window.hiddenRow(rowOffset))
        let startPos = usedPLD ? session.position : (session.position + 1)
        let startCacheRow = usedPLD ? basePairs : (basePairs + 1)
        if mtpDeviceEmbedding == nil {
            for r in (usedPLD ? 0 : 1)..<seedable {
                try copyEmbedRow(srcTokens[r], to: try window.embeddingRow(rowOffset + r))
            }
        }
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw QWEngineDriverError.state("NextN commit seed compute encoder")
        }
        do {
            hal.touchKeepAlive(enc)
            if mtpDeviceEmbedding != nil {
                try stageCommitDeviceEmbeddings(
                    enc, tokens: tokens, destination: embSlice, tokenSlotOffset: baseRow
                )
            }
            if let mw = mtpWeights, rows >= 2, rows <= psc.maxChunk, h % 256 == 0 {
                let seedMRoPE = mlaOperator.flatMap {
                    session.mropeSlice(pos: startPos, count: rows, mropeLayout: $0.mropeLayout)
                }
                try encodeBatchedMTPPairSeed(
                    enc, mtpWeights: mw, embeddings: embSlice, hidden: trunkSlice,
                    previous: prevHidden, pos: startPos, tStart: 0, pairs: rows,
                    cacheRows: startCacheRow, views: views,
                    mropePositions: seedMRoPE, mropeDelta: session.roundRecord.mropeDelta)
            } else {
                try QWMTPPromptSeeder.encode(
                    enc, draft: draft, embeddings: embSlice, trunkHidden: trunkSlice,
                    previousHidden: prevHidden, position: startPos, count: rows,
                    cacheRows: startCacheRow, kv: views, mropeDelta: session.roundRecord.mropeDelta)
            }
        } catch {
            enc.endEncoding()
            throw error
        }
        enc.endEncoding()
    }

    func finalizeMTPPairCursor(
        session: QWEngineSession,
        mtpCache: QWKVCache,
        mtpHandle: QWKVHandle,
        basePairs: Int,
        draftedPairs: Int,
        retainedPairs: Int
    ) throws {
        let currentWritten = basePairs + draftedPairs
        let targetWritten = basePairs + retainedPairs
        if targetWritten > currentWritten {
            mtpCache.markWritten(mtpHandle, upTo: targetWritten)
        } else if targetWritten < currentWritten {
            try mtpCache.rollback(mtpHandle, by: currentWritten - targetWritten)
            session.mtpKVViews = [try mtpCache.layerViews(mtpHandle, layer: 0)]
        }
    }

    func greedyRoundBoundary(_ session: QWEngineSession) throws -> QWGreedyRoundBoundary {
        let pairRewind: UInt64
        if let mtpCache, let handle = session.mtpKV {
            pairRewind = try mtpCache.rollbackGeneration(handle)
        } else if isWeightFreeSpeculation || dflashDrafter != nil || dsparkDrafter != nil || dflyDrafter != nil {
            pairRewind = 0
        } else {
            throw QWEngineDriverError.state("greedy round pair cache is absent")
        }
        return QWGreedyRoundBoundary(position: session.position, generated: session.generated,
                                     record: session.roundRecord, hiddenValid: session.trunkHiddenValid,
                                     trunkRewind: try kvCache.rollbackGeneration(session.kv),
                                     pairRewind: pairRewind)
    }

    /// A guarded round publication door, not generation integration. The draft
    /// owner must have materialized N MTP pairs from the saved round boundary.
    func commitGreedyVerification(_ session: QWEngineSession, round: QWPreparedGreedyRound,
                                  drain: Bool = true,
                                  permit: QWGenerationPermit? = nil) throws {
        try commitPreparedVerification(session, round: round, stochastic: false, drain: drain, permit: permit)
    }

    func commitStochasticVerification(_ session: QWEngineSession, round: QWPreparedStochasticRound,
                                      drain: Bool = true,
                                      permit: QWGenerationPermit? = nil) throws {
        try commitPreparedVerification(session, round: round.authorization, stochastic: true, drain: drain, permit: permit)
    }
}
