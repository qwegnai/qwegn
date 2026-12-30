// QWInkling2Runtime+DFlash.swift — DFlash 2 startup sizing, prefill tap ingest,
// and greedy/stochastic block-diffusion speculative decode on Inkling-2.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWMTP
import QWQuant

extension QWInkling2Runtime {
    struct DFlashStartupSelection {
        let path: String
        let config: QWDFlashConfig
        let weightBytes: Int
        let fixedBytes: Int
    }

    static func resolveDFlashStartup(
        descriptor: QWModelDescriptor,
        packPath: String,
        mtpBackend: QWMTPBackend,
        requestedDrafts: Int,
        dflashDraftPackPath: String?,
        dflashSelectorTopK: Int?,
        prefillChunkSize: Int
    ) throws -> DFlashStartupSelection? {
        guard mtpBackend == .dflash2, requestedDrafts > 0 else { return nil }
        let explicit = dflashDraftPackPath?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let rawPath = explicit.isEmpty
            ? QWDFlashConfig.defaultPackPath(for: descriptor, targetPackPath: packPath)
            : explicit.expandingTildePath
        let url = rawPath.canonicalFileURL
        guard FileManager.default.fileExists(atPath: url.path) else {
            if !explicit.isEmpty {
                try QWDFlashConfig.validateDrafter(
                    targetDescriptor: descriptor, packPath: url.path,
                    drafts: requestedDrafts, selectorTopK: dflashSelectorTopK
                )
            }
            return nil
        }
        guard QWDFlashConfig.isDrafterPack(at: url) else {
            if !explicit.isEmpty {
                try QWDFlashConfig.validateDrafter(
                    targetDescriptor: descriptor, packPath: url.path,
                    drafts: requestedDrafts, selectorTopK: dflashSelectorTopK
                )
            }
            return nil
        }
        let cfg = QWDFlashConfig.load(from: url, topKOverride: dflashSelectorTopK, target: descriptor)
        if cfg.isDSpine {
            if !explicit.isEmpty {
                throw QWInkling2Error.badState(
                    "DSpine drafter packs are not supported on Inkling-2 yet; use a DFlash-2 or DSpark drafter pack"
                )
            }
            return nil
        }
        let validDrafts = min(requestedDrafts, max(1, cfg.blockSize - 1))
        try QWDFlashConfig.validateDrafter(
            targetDescriptor: descriptor, packPath: url.path,
            drafts: validDrafts, selectorTopK: dflashSelectorTopK
        )
        let weightEst = QWDFlashFootprint.drafterWeightBytes(packPath: url.path, isDSpine: false)
        let maxChunkPlan = max(32, min(8192, prefillChunkSize))
        let baseScratch = QWDFlashFootprint.estimateScratchBytes(config: cfg, sessionSlotCount: 1)
            + QWTokenSelector.allocationBytes(
                vocabLimit: descriptor.vocab, vocabulary: descriptor.vocab, maxRows: 16
            )
        let extraTapBytes = max(0, maxChunkPlan - cfg.maxCacheSize) * cfg.targetLayerIds.count * descriptor.hidden * 2
        return DFlashStartupSelection(
            path: url.path, config: cfg, weightBytes: weightEst, fixedBytes: baseScratch + extraTapBytes
        )
    }

    func ingestDFlashPrefillSlice(
        df: QWDFlashDrafter,
        tapBuf: any MTLBuffer,
        chunkRows: Int,
        slice: QWDFlashConfig.PrefillCaptureSlice
    ) throws {
        guard slice.captureRows > 0 else { return }
        guard let (cb, enc) = hal.beginUnretained(.serial) else {
            throw QWInkling2Error.badState("DFlash prefill tap ingest command buffer failed")
        }
        df.encodePackBF16Taps(
            enc, source: tapBuf, srcPlaneStrideElems: chunkRows * descriptor.hidden,
            srcRowOffset: slice.localStart, dstRowOffset: 0, rows: slice.captureRows
        )
        enc.memoryBarrier(scope: .buffers)
        try df.encodeContextUpdate(
            enc, slot: df.sessionSlots[0], startPosition: slice.ctxStartPos, totalCount: slice.captureRows
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if cb.error != nil || cb.status == .error {
            throw hal.annotatedCommandBufferError(cb, context: "Inkling-2 DFlash prefill tap ingest failed")
        }
    }

    func commitVerifyAndIngestDFlash(
        df: QWDFlashDrafter,
        tapBuf: any MTLBuffer,
        rowStride: Int,
        oldPos: Int,
        keptNodes: [Int]
    ) throws {
        guard !keptNodes.isEmpty else { return }
        let isContiguous = keptNodes.enumerated().allSatisfy { $0.offset == $0.element }
        try withGPUTurn {
            guard let (cb, enc) = hal.beginUnretained(.serial) else {
                throw QWInkling2Error.badState("DFlash post-verify ingest command buffer failed")
            }
            try session.encodeCommitVerifyConvTree(enc, hal: hal, keptNodes: keptNodes)
            try session.encodeTreeKVCompact(enc, hal: hal, oldPos: oldPos, keptNodes: keptNodes)
            df.encodePackBF16Taps(
                enc, source: tapBuf, srcPlaneStrideElems: rowStride * descriptor.hidden,
                srcRowOffset: 0, dstRowOffset: 0, rows: keptNodes.count,
                rowMap: isContiguous ? nil : keptNodes
            )
            enc.memoryBarrier(scope: .buffers)
            try df.encodeContextUpdate(enc, slot: df.sessionSlots[0], startPosition: oldPos, totalCount: keptNodes.count)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if cb.error != nil || cb.status == .error {
                throw hal.annotatedCommandBufferError(cb, context: "Inkling-2 DFlash post-verify ingest failed")
            }
        }
    }

    private func encodeDFlashAnchorMaskEmbed(
        _ enc: any MTLComputeCommandEncoder,
        dflash: QWDFlashDrafter,
        propX32: QWTensorValue,
        anchorTok: Int,
        maskTok: Int,
        rows: Int
    ) {
        let H = descriptor.hidden
        let tokPtr = session.dflashEmbedTokBuf.contents().assumingMemoryBound(to: Int32.self)
        withExtendedLifetime(session.dflashEmbedTokBuf) {
            tokPtr[0] = Int32(anchorTok)
            tokPtr[1] = Int32(maskTok)
        }
        var ep = QWInkling2Forward.EmbedP(
            T: 2, H: UInt32(H), V: UInt32(descriptor.vocab), eps: descriptor.rmsEps
        )
        enc.setComputePipelineState(forwardPass.pEmbed)
        enc.setBuffer(session.dflashEmbedTokBuf, offset: 0, index: 0)
        enc.setBuffer(weights.embedTokens.buffer, offset: weights.embedTokens.offset, index: 1)
        enc.setBuffer(weights.embedNorm.buffer, offset: weights.embedNorm.offset, index: 2)
        enc.setBuffer(session.dflashEmbedOutBuf, offset: 0, index: 3)
        enc.setBytes(&ep, length: MemoryLayout<QWInkling2Forward.EmbedP>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 2, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        dflash.encodeStagePropBF16(
            enc, tableBuffer: session.dflashEmbedOutBuf, byteOffset: 0,
            propX: propX32, anchorToken: 0, maskToken: 1, rows: rows
        )
    }

    private func makeDFlashStochasticVerifyRequest(
        dflash: QWDFlashDrafter,
        drafts: [Int],
        usedGPUProposals: Bool,
        activeTreePlan: Ink2TreeVerifyPlan?,
        constraint: (any QWTokenConstraint)?,
        sampler: QWSampler,
        stream: QWMTPRandomStream?,
        usePenalty: Bool,
        recentGeneratedForPenalty: [Int],
        penaltyHistory: [Int]
    ) throws -> FNGPUStochasticVerifyRequest? {
        let V = ink2.unpaddedVocabSize
        let cfg = sampler.config
        guard !cfg.isGreedy, usedGPUProposals, activeTreePlan == nil, constraint == nil,
              !drafts.isEmpty,
              session.tokenSelector != nil,
              let propBufs = dflash.stochasticProposalBuffers,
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
        let lcWin = try stream.beginLCRound(drafts: drafts.count, maxDrafts: max(15, drafts.count))
        let effTopK = cfg.topK > 0 ? min(cfg.topK, V) : V
        return FNGPUStochasticVerifyRequest(
            draftProposals: propBufs,
            draftCount: drafts.count,
            params: QWStochasticSelectionParams(
                temperature: cfg.temperature, topK: effTopK, topP: cfg.topP,
                repetitionPenalty: cfg.repetitionPenalty,
                seed: stream.seed, philoxOffsetBase: lcWin.start
            ),
            repetitionHistoryByRow: repByRow
        )
    }

    func runDFlashSpeculativeDecode(
        dflash: QWDFlashDrafter,
        tapBuf: any MTLBuffer,
        requestedDrafts: Int,
        allowPLD: Bool,
        sampler: QWSampler,
        constraint: (any QWTokenConstraint)? = nil,
        allowedScratch: inout [Int],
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
        let H = descriptor.hidden
        let isGreedy = sampler.config.isGreedy
        let usePenalty = sampler.config.repetitionPenalty != 1.0
        let logitsPtr = session.logitsF32Buf.contents().assumingMemoryBound(to: Float.self)
        let headTokPtr = session.headTokensBuf.contents().assumingMemoryBound(to: Int32.self)
        let dSlot = dflash.sessionSlots[0]
        let dflashSeed: UInt64 = sampler.config.hasExplicitSeed
            ? (sampler.config.seed ^ 0x4446_4C53_9E37_79B9)
            : UInt64.random(in: 1...UInt64.max)
        let stream: QWMTPRandomStream? = isGreedy
            ? nil
            : QWMTPRandomStream(seed: dflashSeed, drawIndex: sampler.drawsConsumed)

        let defaultDraftVocab = dflash.effectiveDraftVocab(fullVocab: V, defaultCap: nil) ?? V
        let trunkWeight: QWWeightView? = weights.layers.first.flatMap { lw in
            if case .quant(let v) = lw.qProjW { return v }
            return nil
        }
        let denseMaxPairRows = QWGemm.denseVerifySinglePassRows(caps: hal.caps, weight: trunkWeight)
        let denseBPW: Double = trunkWeight.map { 8.0 * Double($0.containerKind.rowBytes(k: max(1, $0.k))) / Double(max(1, $0.k)) } ?? 16.0
        let expertBPW: Double = weights.layers.first.map { lw in
            switch lw.experts {
            case .nvfp4, .mxfp4: return 4.5
            case .mxfp8: return 8.25
            case .bf16: return 16.0
            case .qwp(let gu, _): return 8.0 * Double(gu.containerKind.rowBytes(k: max(1, gu.k))) / Double(max(1, gu.k))
            }
        } ?? 4.5
        let headBPW = self.weights.lmHeadStorage.bitsPerWeight
        let headMaxPairRows = self.weights.lmHeadStorage.singlePassMaxRows(vocab: V)
        var stats = SpeculativeStats(label: "dflash2")
        var moeCostPolicy = QWMoECostDraftPolicy(
            geometry: geometry,
            effectiveLayerVisits: session.executionPlan.count,
            denseBits: denseBPW,
            expertBits: expertBPW,
            headBits: headBPW,
            draftOverheadBytes: dflash.streamedProposalBytes(
                headStorage: self.weights.lmHeadStorage,
                draftVocab: defaultDraftVocab
            ),
            denseMaxPairRows: denseMaxPairRows,
            headMaxPairRows: headMaxPairRows
        )
        var moeDraftProbs: [Float] = []
        moeDraftProbs.reserveCapacity(16)
        let esTreeEnabled = ProcessInfo.processInfo.environment["QW_ES_TREE"] != "0"
        let esTreeMaxNodes = 8
        let esTreeMargin = 0.98
        var esCandScratch: [(token: Int, prob: Float)] = []
        esCandScratch.reserveCapacity(16)
        var esRankScratch: [Float] = []
        esRankScratch.reserveCapacity(max(16, dflash.config.selectorRank))
        var esScoreScratch: [(id: Int, score: Double)] = []
        esScoreScratch.reserveCapacity(16)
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
        let linCap = min(requestedDrafts, max(1, dflash.config.blockSize - 1))

        func maxVerifyDrafts(cap: Int) -> Int {
            let remB = effectiveMaxNew - generated.count
            let remC = (capacity - pos) - 2
            return max(0, min(cap, remB - 1, remC))
        }

        func proposeCanonicalOrPLD() -> [Int] {
            let maxCount = maxVerifyDrafts(cap: pldCap)
            guard maxCount > 0 else { return [] }
            if let constraint, !constraint.isUnconstrainedNow, QWConstrainedSpeculationGate.isEnabled {
                let canonical = constraint.proposeCanonicalDrafts(maxCount: maxCount)
                if !canonical.isEmpty { return canonical }
            }
            guard allowPLD && isGreedy && (constraint?.isUnconstrainedNow ?? true) else { return [] }
            return makePLDDrafts(history: history, maxCount: maxCount, allowRecyclerFallback: false)
        }

        func proposeNextDrafts(
            anchor: Int,
            stream: QWMTPRandomStream?,
            pendingIngest: (rowStride: Int, oldPos: Int, keptNodes: [Int])? = nil
        ) throws -> (drafts: [Int], proposals: [QWMTPGumbelProposal], usedGPUProposals: Bool, usedPLD: Bool) {
            if pendingIngest == nil {
                let fast = proposeCanonicalOrPLD()
                if !fast.isEmpty { return (fast, [], false, true) }
            }
            let cnt = maxVerifyDrafts(cap: linCap)
            guard cnt > 0 else {
                if let pi = pendingIngest {
                    try commitVerifyAndIngestDFlash(df: dflash, tapBuf: tapBuf, rowStride: pi.rowStride, oldPos: pi.oldPos, keptNodes: pi.keptNodes)
                }
                return ([], [], false, false)
            }
            let preEncodeHook: ((_ enc: any MTLComputeCommandEncoder) throws -> Void)? = pendingIngest.map { pi in
                let isContiguous = pi.keptNodes.enumerated().allSatisfy { $0.offset == $0.element }
                return { enc in
                    try self.session.encodeCommitVerifyConvTree(enc, hal: self.hal, keptNodes: pi.keptNodes)
                    try self.session.encodeTreeKVCompact(enc, hal: self.hal, oldPos: pi.oldPos, keptNodes: pi.keptNodes)
                    dflash.encodePackBF16Taps(
                        enc, source: tapBuf, srcPlaneStrideElems: pi.rowStride * H,
                        srcRowOffset: 0, dstRowOffset: 0, rows: pi.keptNodes.count,
                        rowMap: isContiguous ? nil : pi.keptNodes
                    )
                }
            }
            let preCtx = pendingIngest.map { (slot: dSlot, startPosition: $0.oldPos, totalCount: $0.keptNodes.count) }
            let draftVocab = dflash.effectiveDraftVocab(fullVocab: V, defaultCap: nil) ?? V
            if let s = stream, !isGreedy, dflash.stochasticProposalBuffers != nil {
                let draftBase = try s.reserveDraws(UInt64(cnt))
                let selection = QWDFlashStochasticSelection(
                    temperature: Float(max(sampler.config.temperature, 1e-6)),
                    topK: sampler.config.topK, topP: sampler.config.topP,
                    seed: s.seed, philoxOffsetBase: draftBase
                )
                let drafted = try withGPUTurn {
                    try dflash.proposeStochasticGPU(
                        hal: hal, slot: dSlot, cacheOffset: pos, pendingToken: anchor,
                        draftCount: cnt, selection: selection,
                        draftVocab: draftVocab, targetVocab: V,
                        headStorage: self.weights.lmHeadStorage,
                        encodeHeadLogits: { enc, xRot16, xNorm16, _, yLogits32, rows, vocabRows in
                            try self.forwardPass.encodeDFlashHeadLogits(
                                enc, xNorm16: xNorm16, xRot16: xRot16,
                                logitsOut: yLogits32, rows: rows, vocabRows: vocabRows,
                                logitScale: dflash.config.logitOutputMultiplier
                            )
                        },
                        encodeAnchorMaskEmbed: { enc, propX32, anchorTok, maskTok, rows in
                            self.encodeDFlashAnchorMaskEmbed(
                                enc, dflash: dflash, propX32: propX32,
                                anchorTok: anchorTok, maskTok: maskTok, rows: rows
                            )
                        },
                        preEncode: preEncodeHook,
                        preContextUpdate: preCtx
                    )
                }
                return (drafted, [], true, false)
            }
            let draftStream: QWMTPRandomStream? = try stream.map { s in
                let draftBase = try s.reserveDraws(UInt64(cnt + 1) * UInt64(V))
                let ds = QWMTPRandomStream(seed: s.seed, drawIndex: draftBase)
                try ds.beginGumbelRound(drafts: cnt, vocabulary: V, maxDrafts: max(7, dflash.config.blockSize - 1))
                return ds
            }
            do {
                let res = try withGPUTurn {
                    try dflash.propose(
                        hal: hal, slot: dSlot, cacheOffset: pos, pendingToken: anchor,
                        draftCount: cnt,
                        draftVocab: draftVocab,
                        targetVocab: V,
                        headStorage: self.weights.lmHeadStorage,
                        encodeHeadLogits: { enc, xRot16, xNorm16, _, yLogits32, rows, vocabRows in
                            try self.forwardPass.encodeDFlashHeadLogits(
                                enc, xNorm16: xNorm16, xRot16: xRot16,
                                logitsOut: yLogits32, rows: rows, vocabRows: vocabRows,
                                logitScale: dflash.config.logitOutputMultiplier
                            )
                        },
                        encodeAnchorMaskEmbed: { enc, propX32, anchorTok, maskTok, rows in
                            self.encodeDFlashAnchorMaskEmbed(
                                enc, dflash: dflash, propX32: propX32,
                                anchorTok: anchorTok, maskTok: maskTok, rows: rows
                            )
                        },
                        stochastic: draftStream.map { (Float(max(sampler.config.temperature, 1e-6)), $0) },
                        preEncode: preEncodeHook,
                        preContextUpdate: preCtx
                    )
                }
                return (res.drafts, res.proposals, false, false)
            } catch {
                draftStream?.cancelActiveRound()
                throw error
            }
        }

        guard Self.canSpeculate(constraint: constraint) else { return (stats, false) }
        var nextProposal = try proposeNextDrafts(anchor: generated[generated.count - 1], stream: stream)
        if nextProposal.drafts.isEmpty { return (stats, false) }

        var verifyTokens = [Int]()
        verifyTokens.reserveCapacity(16)
        var lowYieldStreak = 0
        var cooldownSteps = 0
        var pendingIngest: (rowStride: Int, oldPos: Int, keptNodes: [Int])? = nil
        func flushPendingIngest() throws {
            if let pi = pendingIngest {
                try commitVerifyAndIngestDFlash(df: dflash, tapBuf: tapBuf, rowStride: pi.rowStride, oldPos: pi.oldPos, keptNodes: pi.keptNodes)
                pendingIngest = nil
            }
        }

        while !nextProposal.drafts.isEmpty && generated.count < effectiveMaxNew {
            let roundStart = clock.now
            var drafts = nextProposal.drafts
            var proposals = nextProposal.proposals
            let usedPLD = nextProposal.usedPLD
            moeDraftProbs.removeAll(keepingCapacity: true)
            let anchor = generated[generated.count - 1]
            var activeTreePlan: Ink2TreeVerifyPlan? = nil
            var proposalDepths = drafts.count
            verifyTokens.removeAll(keepingCapacity: true)
            if esTreeEnabled,
               isGreedy, constraint == nil, (!usePenalty || penaltyHistory.isEmpty),
               moeCostPolicy.isApplicable, !usedPLD, !drafts.isEmpty {
                let remB = effectiveMaxNew - generated.count
                let remC = (capacity - pos) - 2
                let maxNodesBudget = min(esTreeMaxNodes, 16, remC)
                let maxDepthBudget = min(drafts.count, max(1, remB - 1))
                if maxNodesBudget >= 3 && maxDepthBudget >= 1 {
                    let cappedDrafts = (maxDepthBudget < drafts.count) ? Array(drafts.prefix(maxDepthBudget)) : drafts
                    let built = QWMoETreeDraftBuilder.build(
                        anchorToken: anchor,
                        linearDrafts: cappedDrafts,
                        policy: moeCostPolicy,
                        maxNodes: maxNodesBudget,
                        maxChildrenPerNode: 4,
                        treeOverheadMultiplier: esTreeMargin
                    ) { depthIdx, parentTok in
                        dflash.readConditionalCandidates(
                            position: depthIdx,
                            predecessorToken: parentTok,
                            maxCandidates: 4,
                            validVocab: V,
                            into: &esCandScratch,
                            rankScratch: &esRankScratch,
                            scoreScratch: &esScoreScratch
                        )
                        return esCandScratch
                    }
                    if built.isBranching {
                        let plan = Ink2TreeVerifyPlan(parents: built.parents)
                        activeTreePlan = plan
                        verifyTokens.append(contentsOf: built.tokens)
                        moeDraftProbs.append(built.rootBranchProbSum)
                        proposalDepths = Int(plan.depths.max() ?? 1)
                    } else {
                        let kOpt = max(1, min(drafts.count, built.optimalLinearCount))
                        if kOpt < drafts.count { drafts.removeLast(drafts.count - kOpt) }
                        verifyTokens.append(anchor)
                        verifyTokens.append(contentsOf: drafts)
                        dflash.readDraftTop1Probabilities(count: drafts.count, into: &moeDraftProbs)
                        proposalDepths = drafts.count
                    }
                }
            }
            if verifyTokens.isEmpty {
                if moeCostPolicy.isApplicable && !usedPLD && drafts.count > 1 {
                    dflash.readDraftTop1Probabilities(count: drafts.count, into: &moeDraftProbs)
                    let kOpt = moeCostPolicy.optimalDraftCount(
                        draftProbs: moeDraftProbs, minDrafts: 1, denseMaxPairRows: denseMaxPairRows)
                    if kOpt < drafts.count {
                        drafts.removeLast(drafts.count - kOpt)
                        if proposals.count > kOpt {
                            proposals.removeLast(proposals.count - kOpt)
                        }
                    }
                }
                verifyTokens.append(anchor)
                verifyTokens.append(contentsOf: drafts)
                proposalDepths = drafts.count
            }
            let B = verifyTokens.count

            let runGreedyHead = isGreedy && constraint == nil && (!usePenalty || penaltyHistory.isEmpty)
            let verifyReq = try makeDFlashStochasticVerifyRequest(
                dflash: dflash, drafts: drafts, usedGPUProposals: nextProposal.usedGPUProposals,
                activeTreePlan: activeTreePlan, constraint: constraint, sampler: sampler,
                stream: stream, usePenalty: usePenalty,
                recentGeneratedForPenalty: recentGeneratedForPenalty,
                penaltyHistory: penaltyHistory
            )
            let foldedIngest = pendingIngest
            pendingIngest = nil
            let verifyPreEncode: ((_ enc: any MTLComputeCommandEncoder) throws -> Void)? = foldedIngest.map { pi in
                let isContiguous = pi.keptNodes.enumerated().allSatisfy { $0.offset == $0.element }
                return { enc in
                    try self.session.encodeCommitVerifyConvTree(enc, hal: self.hal, keptNodes: pi.keptNodes)
                    try self.session.encodeTreeKVCompact(enc, hal: self.hal, oldPos: pi.oldPos, keptNodes: pi.keptNodes)
                    dflash.encodePackBF16Taps(
                        enc, source: tapBuf, srcPlaneStrideElems: pi.rowStride * H,
                        srcRowOffset: 0, dstRowOffset: 0, rows: pi.keptNodes.count,
                        rowMap: isContiguous ? nil : pi.keptNodes
                    )
                    try dflash.encodeContextUpdate(enc, slot: dSlot, startPosition: pi.oldPos, totalCount: pi.keptNodes.count)
                }
            }
            do {
                try withGPUTurn {
                    try forwardPass.forward(
                        tokens: verifyTokens, posOffset: pos, runHeadRows: B, greedyHead: runGreedyHead,
                        updateState: true, captureTapBuf: tapBuf, tapVisits: dflash.config.targetLayerIds,
                        recordVerifyConv: true, treePlan: activeTreePlan,
                        profiler: profiler, moeSpecBudget: activeMoESpecBudget(verifyRows: B),
                        stochasticVerify: verifyReq, preEncode: verifyPreEncode
                    )
                }
            } catch {
                if verifyReq != nil { stream?.cancelActiveRound() }
                throw error
            }

            let accepted: Int
            let emitted: Int
            let stopped: Bool
            let cancelled: Bool
            var keptNodes: [Int] = []
            keptNodes.reserveCapacity(B)
            if let plan = activeTreePlan {
                var acc = 0, em = 0, st = false, ca = false
                var currNode = 0
                while true {
                    let tok = Int(headTokPtr[currNode])
                    keptNodes.append(currNode)
                    let outcome = try consumeSpeculativeToken(
                        tok, vocab: V, stopIDs: stopIDs, constraint: constraint, usePenalty: usePenalty,
                        recentGeneratedForPenalty: &recentGeneratedForPenalty, penaltyHistory: &penaltyHistory,
                        history: &history, generated: &generated, stopTokenID: &stopTokenID,
                        onStopToken: onStopToken, onToken: onToken
                    )
                    if outcome == .stopped { st = true; break }
                    em += 1
                    if outcome == .cancelled { ca = true; break }
                    if generated.count >= effectiveMaxNew { break }
                    if let child = plan.children[currNode].first(where: { verifyTokens[$0] == tok }) {
                        acc += 1
                        currNode = child
                    } else {
                        break
                    }
                }
                accepted = acc; emitted = em; stopped = st; cancelled = ca
            } else {
                var gpuRes: QWGPUVerifyResolution? = nil
                if verifyReq != nil, let sel = session.tokenSelector {
                    gpuRes = try sel.readGPUVerifyResolution(draftCount: drafts.count)
                }
                let draftProposals: [QWSpeculativeRoundResolver.DraftProposal]
                if gpuRes?.resolved == true {
                    draftProposals = drafts.map { .greedyToken($0) }
                } else if nextProposal.usedGPUProposals && !drafts.isEmpty {
                    draftProposals = try dflash.readStochasticProposals(count: drafts.count, vocabulary: V).proposals
                } else if !proposals.isEmpty {
                    draftProposals = proposals.map { .distribution(token: $0.token, distribution: $0.distribution) }
                } else {
                    draftProposals = drafts.map { .greedyToken($0) }
                }
                let roundRes = try QWSpeculativeRoundResolver.resolve(
                    draftProposals: draftProposals,
                    gpuResolution: gpuRes,
                    stream: stream,
                    isGreedy: isGreedy,
                    maxNew: effectiveMaxNew - generated.count,
                    stopIDs: stopIDs,
                    constraint: constraint
                ) { row, draftPrefix, probe in
                    if runGreedyHead {
                        return try QWSamplingDistribution.sparse(vocabulary: V, ids: [Int(headTokPtr[row])], weights: [1.0])
                    }
                    let rowPtr = UnsafeBufferPointer(start: logitsPtr.advanced(by: row * V), count: V)
                    let rep = usePenalty
                        ? Self.loopPenaltyHistory(
                            baseRecent: recentGeneratedForPenalty,
                            baseActive: penaltyHistory,
                            draftPrefix: draftPrefix,
                            vocab: V
                        )
                        : []
                    let hasMask = try probe?.writeAllowedTokens(into: &allowedScratch) ?? false
                    if isGreedy {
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
                let consumed = try consumeResolvedRound(
                    roundRes, vocab: V, effectiveMaxNew: effectiveMaxNew, stopIDs: stopIDs,
                    constraint: constraint,
                    usePenalty: usePenalty,
                    recentGeneratedForPenalty: &recentGeneratedForPenalty,
                    penaltyHistory: &penaltyHistory,
                    history: &history, generated: &generated, stopTokenID: &stopTokenID,
                    onStopToken: onStopToken, onToken: onToken
                )
                accepted = consumed.accepted; emitted = consumed.emitted
                stopped = consumed.stopped; cancelled = consumed.cancelled
                for k in 0..<(1 + accepted) { keptNodes.append(k) }
            }

            let oldPos = pos
            let safeKept = keptNodes.isEmpty ? [0] : keptNodes
            pos += safeKept.count
            pendingIngest = (B, oldPos, safeKept)

            let elapsedMs = elapsedSeconds(roundStart.duration(to: clock.now)) * 1000.0
            stepMs.append(elapsedMs)
            stepCounts.append(emitted)
            stats.recordRound(emitted: emitted, proposals: proposalDepths, accepted: accepted)
            if !usedPLD && proposalDepths > 0 {
                sharedBatchModeSelector().observeSingleSpecStep(
                    isStochastic: !isGreedy || sampler.config.repetitionPenalty != 1.0,
                    roundMs: elapsedMs, accepted: accepted, proposed: proposalDepths,
                    kvTokens: effectiveLSAKVTokens(pos: oldPos)
                )
            }
            if !usedPLD && !moeDraftProbs.isEmpty {
                moeCostPolicy.observe(draftProbs: moeDraftProbs, verifiedDrafts: proposalDepths, accepted: accepted)
            }
            moeDraftProbs.removeAll(keepingCapacity: true)

            if stopped || cancelled || generated.count >= effectiveMaxNew {
                try flushPendingIngest()
                return (stats, stopped || cancelled || generated.count >= effectiveMaxNew)
            }
            guard Self.canSpeculate(constraint: constraint) else {
                try flushPendingIngest()
                return (stats, false)
            }
            if !usedPLD {
                if accepted == 0 { lowYieldStreak += 1 } else { lowYieldStreak = 0 }
                if lowYieldStreak >= 2 { cooldownSteps = 3; lowYieldStreak = 0 }
            }
            var hasCooldownPLD = false
            while cooldownSteps > 0 && generated.count < effectiveMaxNew {
                try flushPendingIngest()
                guard Self.canSpeculate(constraint: constraint) else { return (stats, false) }
                let fast = proposeCanonicalOrPLD()
                if !fast.isEmpty { cooldownSteps = 0; nextProposal = (fast, [], false, true); hasCooldownPLD = true; break }
                let cStart = clock.now
                let stepPos = pos
                let aTok = generated[generated.count - 1]
                let stepUnconstrained = (constraint == nil || constraint?.isUnconstrainedNow == true)
                let stepGreedy = isGreedy && stepUnconstrained && (!usePenalty || penaltyHistory.isEmpty)
                try withGPUTurn {
                    try forwardPass.forward(
                        tokens: [aTok], posOffset: stepPos, runHeadRows: 1, greedyHead: stepGreedy,
                        updateState: true, captureTapBuf: tapBuf, tapVisits: dflash.config.targetLayerIds,
                        profiler: profiler
                    )
                    pos = stepPos + 1
                    try ingestDFlashPrefillSlice(
                        df: dflash, tapBuf: tapBuf, chunkRows: 1,
                        slice: QWDFlashConfig.PrefillCaptureSlice(localStart: 0, captureRows: 1, ctxStartPos: stepPos)
                    )
                }
                let cTok: Int
                if stepGreedy {
                    cTok = Int(headTokPtr[0])
                } else {
                    let singleRes = try QWSpeculativeRoundResolver.resolve(
                        draftProposals: [], stream: stream, isGreedy: isGreedy,
                        maxNew: 1, stopIDs: [], constraint: constraint
                    ) { _, _, probe in
                        let rowPtr = UnsafeBufferPointer(start: logitsPtr, count: V)
                        let rep = usePenalty ? penaltyHistory : []
                        let hasMask = try probe?.writeAllowedTokens(into: &allowedScratch) ?? false
                        if isGreedy {
                            let gTok = hasMask
                                ? try allowedScratch.withUnsafeBufferPointer {
                                    try sampler.constrainedToken(logits: rowPtr, allowed: $0, repetitionHistory: rep)
                                }
                                : try sampler.penalisedGreedyToken(logits: rowPtr, repetitionHistory: rep)
                            return try QWSamplingDistribution.sparse(vocabulary: V, ids: [gTok], weights: [1.0])
                        }
                        return hasMask
                            ? try allowedScratch.withUnsafeBufferPointer {
                                try sampler.constrainedDistribution(logits: rowPtr, allowed: $0, repetitionHistory: rep)
                            }
                            : try sampler.distribution(logits: rowPtr, repetitionHistory: rep)
                    }
                    cTok = singleRes.firstToken ?? 0
                }
                stepMs.append(elapsedSeconds(cStart.duration(to: clock.now)) * 1000.0)
                let outcome = try consumeSpeculativeToken(
                    cTok, vocab: V, stopIDs: stopIDs, constraint: constraint, usePenalty: usePenalty,
                    recentGeneratedForPenalty: &recentGeneratedForPenalty, penaltyHistory: &penaltyHistory,
                    history: &history, generated: &generated, stopTokenID: &stopTokenID,
                    onStopToken: onStopToken, onToken: onToken)
                if outcome == .stopped { stepCounts.append(0); return (stats, true) }
                stepCounts.append(1)
                if outcome == .cancelled || generated.count >= effectiveMaxNew { return (stats, true) }
                cooldownSteps -= 1
            }
            if !hasCooldownPLD {
                guard Self.canSpeculate(constraint: constraint) else {
                    try flushPendingIngest()
                    return (stats, false)
                }
                let fast = proposeCanonicalOrPLD()
                if !fast.isEmpty {
                    nextProposal = (fast, [], false, true)
                } else {
                    let pi = pendingIngest; pendingIngest = nil
                    nextProposal = try proposeNextDrafts(
                        anchor: generated[generated.count - 1], stream: stream, pendingIngest: pi)
                }
            }
            if nextProposal.drafts.isEmpty { try flushPendingIngest(); break }
        }
        try flushPendingIngest()
        return (stats, false)
    }
}
