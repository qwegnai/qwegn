// FNGPUDFlash+Rounds.swift — Single-CB fused, 2-CB GPU stochastic, and token verification
// round executors for DFlash 2 / DSpine speculative decoding.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHead
import QWHAL
import QWMTP

extension FNGPUDFlash {
    static func executeFusedSingleCBRound(
        _ engine: QWHyperStreamRuntime, session: inout FNGPUSessionData, token: Int,
        vStack: FNGPUDecodeStack, dflash: QWDFlashDrafter, dSlot: QWDFlashSessionSlot,
        maxCap: Int, prevCount: Int, useMoECost: Bool, stochasticStream: QWMTPRandomStream?,
        preContextUpdate: (slot: QWDFlashSessionSlot, startPosition: Int, totalCount: Int)?
    ) throws -> (drafts: [Int], gpuVerifyRes: QWGPUVerifyResolution?, sparseProposals: [QWSpeculativeRoundResolver.DraftProposal]) {
        let draftCount: Int
        if useMoECost, let policy = session.moeCostPolicy {
            draftCount = policy.predictedOptimalDraftCount(
                maxDrafts: maxCap,
                minDrafts: 1,
                contextPosition: prevCount,
                kvBytesPerElem: kvBytesPerElement(engine.kvMode),
                qsaPairwiseShared: engine.ctx.hal.caps.isMetal4TensorCapable,
                qsaClusterActive: engine.lsaClusterRegion != nil,
                denseMaxPairRows: Self.denseMaxPairRows(for: engine)
            )
        } else {
            draftCount = session.dflashPolicy.selectDraftCount(maxDrafts: maxCap)
        }
        let draftVocab = resolveDraftVocab(dflash: dflash, fullVocab: engine.vocab)
        let scoreVocab = QWDFlashDrafter.resolveProposalVocabs(
            codebookVocab: dflash.config.vocabSize, draftVocab: draftVocab, targetVocab: engine.vocab
        ).scoreVocab
        let cfg = session.sampler.config
        var stochSel: QWDFlashStochasticSelection? = nil
        var verifyReq: FNGPUStochasticVerifyRequest? = nil
        if let stream = stochasticStream, let propBufs = dflash.stochasticProposalBuffers {
            let draftBase = try stream.reserveDraws(UInt64(draftCount))
            stochSel = QWDFlashStochasticSelection(
                temperature: Float(max(cfg.temperature, 1e-6)),
                topK: cfg.topK, topP: cfg.topP, seed: stream.seed, philoxOffsetBase: draftBase
            )
            let lcWin = try stream.beginLCRound(drafts: draftCount, maxDrafts: max(15, draftCount))
            let useDevRep = cfg.repetitionPenalty != 1.0
            let devRep: QWDeviceRepetitionSource? = useDevRep
                ? QWDeviceRepetitionSource(
                    baseHistory: session.recentGeneratedTokens,
                    draftTokens: dflash.draftTokensOut,
                    draftOffset: 0
                )
                : nil
            verifyReq = FNGPUStochasticVerifyRequest(
                draftProposals: propBufs, draftCount: draftCount,
                params: QWHyperStreamRuntime.makeMTPSelectionParams(
                    config: cfg, vocab: engine.vocab,
                    repetitionPenalty: useDevRep ? cfg.repetitionPenalty : 1.0,
                    seed: stream.seed, philoxOffsetBase: lcWin.start
                ),
                deviceRepetition: devRep
            )
        }
        do {
            try vStack.forwardRowsFusedWithDFlash(
                historyPrefix: session.history, pendingToken: token, draftCount: draftCount,
                embedTable: engine.embedTable, head: engine.head, dflash: dflash,
                stochasticVerify: verifyReq
            ) { enc in
                try encodeFusedPropose(
                    enc, engine: engine, session: session, token: token, dflash: dflash, dSlot: dSlot,
                    draftCount: draftCount, draftVocab: draftVocab, stochSel: stochSel,
                    preContextUpdate: preContextUpdate
                )
            }
        } catch {
            stochasticStream?.cancelActiveRound()
            throw error
        }
        let drafts = dflash.readGreedyDraftTokens(count: draftCount, scoreVocab: scoreVocab)
        if useMoECost {
            dflash.readDraftTop1Probabilities(count: drafts.count, into: &session.moeDraftProbs)
        }
        session.history.append(Int64(token)); drafts.forEach { session.history.append(Int64($0)) }
        if engine.residentKVHistory.count == prevCount {
            engine.residentKVHistory.append(Int64(token)); drafts.forEach { engine.residentKVHistory.append(Int64($0)) }
        }
        engine.highWaterPos = max(engine.highWaterPos, session.history.count)
        guard verifyReq != nil else { return (drafts, nil, []) }
        let gpuRes = try engine.head.selector.readGPUVerifyResolution(draftCount: draftCount)
        let sparse = gpuRes.resolved ? [] : try dflash.readStochasticProposals(count: draftCount, vocabulary: engine.vocab).proposals
        return (drafts, gpuRes, sparse)
    }

    private static func encodeFusedPropose(
        _ enc: any MTLComputeCommandEncoder,
        engine: QWHyperStreamRuntime,
        session: FNGPUSessionData,
        token: Int,
        dflash: QWDFlashDrafter,
        dSlot: QWDFlashSessionSlot,
        draftCount: Int,
        draftVocab: Int?,
        stochSel: QWDFlashStochasticSelection?,
        preContextUpdate: (slot: QWDFlashSessionSlot, startPosition: Int, totalCount: Int)?
    ) throws {
        if let stochSel {
            try dflash.encodeProposeStochastic(
                enc, slot: dSlot, cacheOffset: session.dflashCacheOffset,
                pendingToken: token, draftCount: draftCount, selection: stochSel,
                draftVocab: draftVocab, targetVocab: engine.vocab, headStorage: engine.dflashHeadStorage,
                encodeHeadLogits: { enc, xRot16, xNorm16, xRot32, yLogits32, rows, vocabRows in
                    try encodeHeadLogits(
                        enc, hal: engine.ctx.hal, headWeight: engine.head.weight, xRot16: xRot16,
                        xNorm16: xNorm16, xRot32: xRot32, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows,
                        logitScale: dflash.config.logitOutputMultiplier
                    )
                },
                encodeAnchorMaskEmbed: { enc, propX32, anchorToken, maskToken, rows in
                    try dflash.encodeStageProp(
                        enc, embedTable: engine.embedTable, propX: propX32,
                        anchorToken: anchorToken, maskToken: maskToken, rows: rows
                    )
                },
                preContextUpdate: preContextUpdate
            )
        } else {
            try dflash.encodePropose(
                enc, slot: dSlot, cacheOffset: session.dflashCacheOffset,
                pendingToken: token, draftCount: draftCount,
                draftVocab: draftVocab, targetVocab: engine.vocab, headStorage: engine.dflashHeadStorage,
                encodeHeadLogits: { enc, xRot16, xNorm16, xRot32, yLogits32, rows, vocabRows in
                    try encodeHeadLogits(
                        enc, hal: engine.ctx.hal, headWeight: engine.head.weight, xRot16: xRot16,
                        xNorm16: xNorm16, xRot32: xRot32, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows,
                        logitScale: dflash.config.logitOutputMultiplier
                    )
                },
                encodeAnchorMaskEmbed: { enc, propX32, anchorToken, maskToken, rows in
                    try dflash.encodeStageProp(
                        enc, embedTable: engine.embedTable, propX: propX32,
                        anchorToken: anchorToken, maskToken: maskToken, rows: rows
                    )
                },
                preContextUpdate: preContextUpdate
            )
        }
    }

    static func executeTwoCBGPUStochasticRound(
        _ engine: QWHyperStreamRuntime, session: inout FNGPUSessionData, token: Int,
        vStack: FNGPUDecodeStack, dflash: QWDFlashDrafter, dSlot: QWDFlashSessionSlot,
        maxCap: Int, prevCount: Int, stream: QWMTPRandomStream, trackRep: Bool,
        useGPULCVerify: Bool, useMoECost: Bool,
        preContextUpdate: (slot: QWDFlashSessionSlot, startPosition: Int, totalCount: Int)?
    ) throws -> (drafts: [Int], gpuVerifyRes: QWGPUVerifyResolution?, sparseProposals: [QWSpeculativeRoundResolver.DraftProposal], draftGPUMs: Double) {
        let draftCount = useMoECost ? maxCap : session.dflashPolicy.selectDraftCount(maxDrafts: maxCap)
        let cfg = session.sampler.config
        let draftBase = try stream.reserveDraws(UInt64(draftCount))
        let selection = QWDFlashStochasticSelection(
            temperature: Float(max(cfg.temperature, 1e-6)),
            topK: cfg.topK, topP: cfg.topP, seed: stream.seed, philoxOffsetBase: draftBase
        )
        var draftGPUMs = 0.0
        var drafts = try dflash.proposeStochasticGPU(
            hal: engine.ctx.hal, slot: dSlot, cacheOffset: session.dflashCacheOffset,
            pendingToken: token, draftCount: draftCount, selection: selection,
            draftVocab: resolveDraftVocab(dflash: dflash, fullVocab: engine.vocab), targetVocab: engine.vocab,
            headStorage: engine.dflashHeadStorage,
            encodeHeadLogits: { enc, xRot16, xNorm16, xRot32, yLogits32, rows, vocabRows in
                try encodeHeadLogits(
                    enc, hal: engine.ctx.hal, headWeight: engine.head.weight, xRot16: xRot16,
                    xNorm16: xNorm16, xRot32: xRot32, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows,
                    logitScale: dflash.config.logitOutputMultiplier
                )
            },
            encodeAnchorMaskEmbed: { enc, propX32, anchorToken, maskToken, rows in
                try dflash.encodeStageProp(
                    enc, embedTable: engine.embedTable, propX: propX32,
                    anchorToken: anchorToken, maskToken: maskToken, rows: rows
                )
            },
            preContextUpdate: preContextUpdate,
            completed: { cb in draftGPUMs = max(0, (cb.gpuEndTime - cb.gpuStartTime) * 1000.0) }
        )
        if useMoECost, drafts.count > 1, let policy = session.moeCostPolicy {
            dflash.readDraftTop1Probabilities(count: drafts.count, into: &session.moeDraftProbs)
            let caps = engine.ctx.hal.caps
            let denseMaxPairRows = Self.denseMaxPairRows(for: engine)
            let kOpt = policy.optimalDraftCount(
                draftProbs: session.moeDraftProbs, minDrafts: 1,
                contextPosition: prevCount,
                kvBytesPerElem: kvBytesPerElement(engine.kvMode),
                qsaPairwiseShared: caps.isMetal4TensorCapable,
                qsaClusterActive: engine.lsaClusterRegion != nil,
                denseMaxPairRows: denseMaxPairRows
            )
            if kOpt < drafts.count { drafts.removeLast(drafts.count - kOpt) }
        }
        let activeRows = 1 + drafts.count
        session.history.append(Int64(token)); drafts.forEach { session.history.append(Int64($0)) }
        if engine.residentKVHistory.count == prevCount {
            engine.residentKVHistory.append(Int64(token)); drafts.forEach { engine.residentKVHistory.append(Int64($0)) }
        }
        engine.highWaterPos = max(engine.highWaterPos, session.history.count)
        let repByRow = trackRep
            ? FNGPUSessionData.precomputeLoopRepetitionByRow(
                recentGenerated: session.recentGeneratedTokens,
                seenTokenList: session.seenTokenList, drafts: drafts, vocab: engine.vocab
            )
            : []
        var verifyReq: FNGPUStochasticVerifyRequest? = nil
        let repFitsGPU = repByRow.allSatisfy { $0.count <= QWTokenSelector.maxRepetitionTokens }
        if useGPULCVerify, !drafts.isEmpty, repFitsGPU, let propBufs = dflash.stochasticProposalBuffers {
            let lcWin = try stream.beginLCRound(drafts: drafts.count, maxDrafts: max(15, drafts.count))
            verifyReq = FNGPUStochasticVerifyRequest(
                draftProposals: propBufs, draftCount: drafts.count,
                params: QWHyperStreamRuntime.makeMTPSelectionParams(
                    config: cfg, vocab: engine.vocab, repetitionPenalty: cfg.repetitionPenalty,
                    seed: stream.seed, philoxOffsetBase: lcWin.start
                ),
                repetitionHistoryByRow: repByRow
            )
        }
        do {
            _ = try vStack.forwardRows(
                history: session.history, embedTable: engine.embedTable, head: engine.head,
                readStream: false, verifyAllRows: true, mtp: nil, activeRows: activeRows,
                dflash: dflash, stochasticVerify: verifyReq, skipGreedyLogits: false
            )
        } catch {
            stream.cancelActiveRound()
            throw error
        }
        let gpuRes = verifyReq != nil ? try engine.head.selector.readGPUVerifyResolution(draftCount: drafts.count) : nil
        let sparse = (gpuRes?.resolved == true)
            ? [] : try dflash.readStochasticProposals(count: drafts.count, vocabulary: engine.vocab).proposals
        return (drafts, gpuRes, sparse, draftGPUMs)
    }

    static func resolveVerifiedTokens(
        _ engine: QWHyperStreamRuntime, session: inout FNGPUSessionData,
        drafts: [Int], proposals: [QWMTPGumbelProposal],
        sparseDraftProposals: [QWSpeculativeRoundResolver.DraftProposal] = [],
        gpuResolution: QWGPUVerifyResolution? = nil, stream: QWMTPRandomStream?,
        prevCount: Int, prevBefore: Int?, trackRep: Bool, verifyMargin: Float, usedPLD: Bool,
        stopIDs: Set<Int> = [], remainingMaxNew: Int = .max
    ) throws -> (tok0: Int, accepted: Int, keptDraftRows: Int) {
        let dCount = drafts.count, vocab = engine.vocab
        let startUnconstrained = session.constraint?.isUnconstrainedNow ?? true
        let isGreedy = session.sampler.config.isGreedy
        let v = isGreedy ? engine.head.argmaxTokens(count: 1 + dCount) : []
        if verifyMargin == 0 && isGreedy && startUnconstrained {
            for row in (0..<(1 + dCount)).reversed() {
                let prev = (row == 0) ? prevBefore : Int(session.history[prevCount + row - 1])
                session.tokenRecycler.recordTransition(previous: prev, current: Int(session.history[prevCount + row]), next: v[row])
            }
        }
        let logitsPtr = engine.arena.cpuPointer(of: engine.head.logits).assumingMemoryBound(to: Float.self)
        let repByRow = (trackRep && gpuResolution?.resolved != true)
            ? FNGPUSessionData.precomputeLoopRepetitionByRow(
                recentGenerated: session.recentGeneratedTokens,
                seenTokenList: session.seenTokenList, drafts: drafts, vocab: vocab
            )
            : []
        let rowMargin: Float = (!usedPLD && !startUnconstrained && isGreedy) ? session.relaxedMargin : verifyMargin
        let needCPURelaxedSampler = isGreedy && rowMargin > 0
            && (verifyMargin == 0 || session.constraint != nil || trackRep)
        let relaxedSampler = needCPURelaxedSampler
            ? QWSampler(config: QWSamplerConfig(
                temperature: 1.0, topK: vocab, topP: 1.0,
                uniformVersion: session.sampler.config.uniformVersion,
                repetitionPenalty: session.sampler.config.repetitionPenalty
            ))
            : nil
        let roundSampler = session.sampler
        let draftProps: [QWSpeculativeRoundResolver.DraftProposal]
        if gpuResolution?.resolved == true {
            draftProps = drafts.map { .greedyToken($0) }
        } else if !sparseDraftProposals.isEmpty {
            draftProps = sparseDraftProposals
        } else if !proposals.isEmpty {
            draftProps = proposals.map { .distribution(token: $0.token, distribution: $0.distribution) }
        } else {
            draftProps = drafts.map { .greedyToken($0) }
        }
        let roundBudget = max(1, min(1 + dCount, remainingMaxNew))
        let res = try QWSpeculativeRoundResolver.resolve(
            draftProposals: draftProps, gpuResolution: gpuResolution, stream: stream, isGreedy: isGreedy,
            maxNew: roundBudget, stopIDs: stopIDs, constraint: session.constraint,
            margin: rowMargin, minProbability: session.relaxedMinProb
        ) { row, _, probe in
            let rep = trackRep ? repByRow[row] : []
            let rowPtr = UnsafeBufferPointer(start: logitsPtr.advanced(by: row * vocab), count: vocab)
            let isConstrainedRow = try probe?.writeAllowedTokens(into: &roundSampler.allowedScratch) ?? false
            if isGreedy {
                if rowMargin > 0, row < dCount, (verifyMargin == 0 || isConstrainedRow || trackRep), let relaxedSampler {
                    return isConstrainedRow
                        ? try roundSampler.allowedScratch.withUnsafeBufferPointer { allowedPtr in
                            try relaxedSampler.constrainedDistribution(
                                logits: rowPtr, allowed: allowedPtr, repetitionHistory: rep
                            )
                        }
                        : try relaxedSampler.distribution(logits: rowPtr, repetitionHistory: rep)
                }
                let tok = isConstrainedRow
                    ? try roundSampler.constrainedTokenFromScratch(logits: rowPtr, repetitionHistory: rep)
                    : (trackRep ? try roundSampler.penalisedGreedyToken(logits: rowPtr, repetitionHistory: rep) : v[row])
                return try QWSamplingDistribution.sparse(vocabulary: vocab, ids: [tok], weights: [1.0])
            }
            return isConstrainedRow
                ? try roundSampler.constrainedDistributionFromScratch(logits: rowPtr, repetitionHistory: rep)
                : try roundSampler.distribution(logits: rowPtr, repetitionHistory: rep)
        }
        if let stream { session.dflashStreamState = try stream.frozenState() }
        let totalOutcome = res.tokens.count + (res.stoppedToken != nil ? 1 : 0)
        let keptDraftRows = min(dCount, max(0, totalOutcome - 1))
        let tok0: Int
        if let first = res.firstToken {
            tok0 = first
            if session.constraint != nil {
                try session.constraint?.accept(first)
                session.pendingConstraintAcceptCount += res.trailingTokens.count
            }
            if !res.trailingTokens.isEmpty { session.pendingTokens.append(contentsOf: res.trailingTokens) }
            if let stopTok = res.stoppedToken { session.pendingTokens.append(stopTok) }
        } else {
            tok0 = res.stoppedToken ?? 0
        }
        if trackRep { for t in res.tokens { session.recordSeenToken(t, vocab: vocab) } }
        return (tok0, res.acceptedDrafts, keptDraftRows)
    }
}
