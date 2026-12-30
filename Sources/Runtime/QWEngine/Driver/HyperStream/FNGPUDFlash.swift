// FNGPUDFlash.swift — DFlash 2 / DSpine speculative decoding, hybrid PLD bypass,
// sliding-window capture, prefix-cache persistence, and residency helpers for Flash-Next.
import Darwin
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHead
import QWHAL
import QWLoad
import QWMTP
import QWQuant
import QWAttn
import QWHyperPLE

public enum FNGPUDFlash {
    public static let maxDrafts = QWFourSlotRollbackRing.maxVerifyRows - 1
    public static let defaultMTPPackSavingsBytes = QWDFlashFootprint.defaultMTPPackSavingsBytes
    public static let defaultDFlashWeightBytes = QWDFlashFootprint.defaultDFlashWeightBytes
    public static let defaultDFlashScratchBytes = QWDFlashFootprint.defaultDFlashScratchBytes

    public static func isDFlashName(_ raw: String?) -> Bool { QWDFlashFootprint.isDFlashName(raw) }

    public static func adjustedPerTokenKVBytes(
        _ perTokenBytes: Int, usesDFlash: Bool, descriptor: QWModelDescriptor? = nil
    ) -> Int {
        QWDFlashFootprint.adjustedPerTokenKVBytes(perTokenBytes, usesDFlash: usesDFlash, descriptor: descriptor)
    }

    static func resolveDrafterPackPath(
        targetDescriptor: QWModelDescriptor?,
        explicitPath: String?,
        targetPackPath: String? = nil,
        preferDSpine: Bool = false
    ) -> String {
        QWDFlashFootprint.resolveDrafterPackPath(
            targetDescriptor: targetDescriptor,
            explicitPath: explicitPath,
            targetPackPath: targetPackPath,
            preferDSpine: preferDSpine
        )
    }

    /// Draft vocab rows for DFlash proposals (`QWG_DRAFT_VOCAB`, pack `draft_vocab_size`, default 98304, 0 = full vocab).
    static func resolveDraftVocab(dflash: QWDFlashDrafter? = nil, fullVocab: Int) -> Int? {
        if let dflash {
            return dflash.effectiveDraftVocab(fullVocab: fullVocab, defaultCap: 98_304)
        }
        return QWDFlashDrafter.resolveDraftVocab(fullVocab: fullVocab, defaultCap: 98_304)
    }

    public static func drafterWeightBytes(packPath: String?, isDSpine: Bool) -> Int {
        QWDFlashFootprint.drafterWeightBytes(packPath: packPath, isDSpine: isDSpine)
    }

    static func loadedCostBPWs(for engine: QWHyperStreamRuntime) -> (dense: Double, expert: Double, head: Double) {
        var denseBytes = 0.0, denseElems = 0.0, expertBytes = 0.0, expertElems = 0.0
        @inline(__always) func acc(_ w: QWWeightView, bytes: inout Double, elems: inout Double) {
            guard w.n > 0, w.k > 0 else { return }
            bytes += Double(w.n) * Double(w.containerKind.rowBytes(k: w.k))
            elems += Double(w.n) * Double(w.k)
        }
        for rec in engine.layerRecords {
            let w = rec.weights
            switch w.mixer {
            case .gdn(let g):
                acc(g.qkv, bytes: &denseBytes, elems: &denseElems)
                acc(g.z, bytes: &denseBytes, elems: &denseElems)
                acc(g.out, bytes: &denseBytes, elems: &denseElems)
            case .attention(let a):
                acc(a.bank, bytes: &denseBytes, elems: &denseElems)
                acc(a.oProj, bytes: &denseBytes, elems: &denseElems)
            }
            acc(w.attnHC.down, bytes: &denseBytes, elems: &denseElems)
            acc(w.attnHC.up, bytes: &denseBytes, elems: &denseElems)
            acc(w.mlpHC.down, bytes: &denseBytes, elems: &denseElems)
            acc(w.mlpHC.up, bytes: &denseBytes, elems: &denseElems)
            switch w.ffn {
            case .moe(let m):
                acc(m.sharedGateUp, bytes: &denseBytes, elems: &denseElems)
                acc(m.sharedDown, bytes: &denseBytes, elems: &denseElems)
                acc(m.gateUp.n > 0 ? m.gateUp : (m.coldGateUp ?? m.gateUp), bytes: &expertBytes, elems: &expertElems)
                acc(m.down.n > 0 ? m.down : (m.coldDown ?? m.down), bytes: &expertBytes, elems: &expertElems)
            case .dense(let d):
                acc(d.gateUp, bytes: &denseBytes, elems: &denseElems)
                acc(d.down, bytes: &denseBytes, elems: &denseElems)
            }
        }
        let dense = denseElems > 0 ? 8.0 * denseBytes / denseElems : 4.5
        let expert = expertElems > 0 ? 8.0 * expertBytes / expertElems : 3.5
        let hw = engine.head.weight
        let head = 8.0 * Double(hw.containerKind.rowBytes(k: max(1, hw.k))) / Double(max(1, hw.k))
        return (dense, expert, head)
    }

    public static func estimateFootprint(
        targetDescriptor: QWModelDescriptor,
        targetPackPath: String?,
        dflashPackPath: String?,
        isDFlash: Bool,
        preferDSpine: Bool = false,
        sessionSlotCount: Int = 1
    ) -> (nativeMTPWeightBytes: Int, dflashWeightBytes: Int, dflashScratchBytes: Int) {
        QWDFlashFootprint.estimateFootprint(
            targetDescriptor: targetDescriptor, targetPackPath: targetPackPath,
            dflashPackPath: dflashPackPath, isDFlash: isDFlash,
            preferDSpine: preferDSpine, sessionSlotCount: max(1, sessionSlotCount))
    }

    static func prefillWindowEnd(historyCount: Int, targetEnd: Int?) -> Int { min(historyCount, targetEnd ?? historyCount) }

    static func prefillCaptureSlice(startPos: Int, rows: Int, historyCount: Int, maxCacheSize: Int) -> (localStart: Int, captureRows: Int, ctxStartPos: Int)? {
        QWDFlashConfig.prefillCaptureSlice(
            startPos: startPos, rows: rows, windowEnd: historyCount, maxCacheSize: maxCacheSize
        ).map { ($0.localStart, $0.captureRows, $0.ctxStartPos) }
    }

    static let hcTapModeEnvOverride: QWDFlashConfig.HCTapReduction? = {
        guard let raw = ProcessInfo.processInfo.environment["QW_FN_HC_TAP_MODE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !raw.isEmpty else { return nil }
        return QWDFlashConfig.HCTapReduction(rawValue: raw)
    }()

    static func usesNextAttnHCTap(reduction: QWDFlashConfig.HCTapReduction) -> Bool {
        (hcTapModeEnvOverride ?? reduction) == .nextAttnHC
    }

    static func usesNextAttnHCTap(config: QWDFlashConfig) -> Bool {
        usesNextAttnHCTap(reduction: config.hcTapReduction)
    }

    static func shouldCaptureViaNextAttnMixed(
        tapSink: QWTapCaptureSink, layerIndex: Int,
        nextLayerHasPLE: Bool, isLastLayer: Bool
    ) -> Bool {
        usesNextAttnHCTap(reduction: tapSink.hcTapReduction) && !isLastLayer && !nextLayerHasPLE
            && tapSink.slot(forVirtualLayer: layerIndex, physicalLayer: layerIndex) >= 0
    }

    static func shouldCaptureViaNextAttnMixed(
        config: QWDFlashConfig, tapSink: QWTapCaptureSink, layerIndex: Int,
        nextLayerHasPLE: Bool, isLastLayer: Bool
    ) -> Bool {
        usesNextAttnHCTap(config: config) && !isLastLayer && !nextLayerHasPLE
            && tapSink.slot(forVirtualLayer: layerIndex, physicalLayer: layerIndex) >= 0
    }

    static func encodeNextAttnMixedCapture(
        _ enc: any MTLComputeCommandEncoder, tapSink: QWTapCaptureSink,
        layerIndex: Int, layerHasPLE: Bool, mixedA: QWTensorValue,
        srcRowOffset: Int, dstRowOffset: Int, rows: Int
    ) {
        guard usesNextAttnHCTap(reduction: tapSink.hcTapReduction),
              layerIndex > 0, !layerHasPLE, rows > 0 else { return }
        let prevSlot = tapSink.slot(forVirtualLayer: layerIndex - 1, physicalLayer: layerIndex - 1)
        guard prevSlot >= 0 else { return }
        tapSink.encodeCaptureHCTargetHidden(
            enc, base: mixedA, srcRowOffset: srcRowOffset, dstRowOffset: dstRowOffset,
            rows: rows, slot: prevSlot, hc: 1, deferredInject: nil)
    }

    static func encodeNextAttnMixedCapture(
        _ enc: any MTLComputeCommandEncoder, config: QWDFlashConfig, tapSink: QWTapCaptureSink,
        layerIndex: Int, layerHasPLE: Bool, mixedA: QWTensorValue,
        srcRowOffset: Int, dstRowOffset: Int, rows: Int
    ) {
        guard usesNextAttnHCTap(config: config), layerIndex > 0, !layerHasPLE, rows > 0 else { return }
        let prevSlot = tapSink.slot(forVirtualLayer: layerIndex - 1, physicalLayer: layerIndex - 1)
        guard prevSlot >= 0 else { return }
        tapSink.encodeCaptureHCTargetHidden(
            enc, base: mixedA, srcRowOffset: srcRowOffset, dstRowOffset: dstRowOffset,
            rows: rows, slot: prevSlot, hc: 1, deferredInject: nil)
    }

    static func layerCapturePlan(
        tapSink: QWTapCaptureSink?, layerIndex: Int, layerHasPLE: Bool,
        nextLayerHasPLE: Bool, isLastLayer: Bool, srcRowOffset: Int, rows: Int
    ) -> (deferToNextMixed: Bool, onAttnMixed: ((any MTLComputeCommandEncoder, QWTensorValue) -> Void)?) {
        guard let sink = tapSink, rows > 0 else { return (false, nil) }
        let deferNext = shouldCaptureViaNextAttnMixed(
            tapSink: sink, layerIndex: layerIndex,
            nextLayerHasPLE: nextLayerHasPLE, isLastLayer: isLastLayer)
        let callback: ((any MTLComputeCommandEncoder, QWTensorValue) -> Void)? =
            (layerIndex > 0 && !layerHasPLE && usesNextAttnHCTap(reduction: sink.hcTapReduction))
            ? { enc, mixedA in
                encodeNextAttnMixedCapture(
                    enc, tapSink: sink, layerIndex: layerIndex, layerHasPLE: false,
                    mixedA: mixedA, srcRowOffset: srcRowOffset, dstRowOffset: 0, rows: rows)
            } : nil
        return (deferNext, callback)
    }

    static func encodeLayerCapture(
        _ enc: any MTLComputeCommandEncoder, tapSink: QWTapCaptureSink, layerIndex: Int, deferOut: Bool,
        base: QWTensorValue, src: QWTensorValue, inj: QWTensorValue, cur: QWTensorValue,
        srcRowOffset: Int, dstRowOffset: Int, rows: Int, hc: Int,
        postBarrier: Bool = false
    ) {
        let slot = tapSink.slot(forVirtualLayer: layerIndex, physicalLayer: layerIndex)
        guard rows > 0, slot >= 0 else { return }
        tapSink.encodeCaptureHCTargetHidden(
            enc, base: deferOut ? base : cur, srcRowOffset: srcRowOffset, dstRowOffset: dstRowOffset,
            rows: rows, slot: slot, hc: hc, deferredInject: deferOut ? (src: src, inj: inj, isMHC: false) : nil)
        if postBarrier { enc.memoryBarrier(scope: .buffers) }
    }

    static func encodeLayerCapture(
        _ enc: any MTLComputeCommandEncoder, dflash: QWDFlashDrafter, layerIndex: Int, deferOut: Bool,
        base: QWTensorValue, src: QWTensorValue, inj: QWTensorValue, cur: QWTensorValue,
        srcRowOffset: Int, dstRowOffset: Int, rows: Int, hc: Int,
        postBarrier: Bool = false
    ) {
        encodeLayerCapture(
            enc, tapSink: dflash.tapCaptureSink, layerIndex: layerIndex, deferOut: deferOut,
            base: base, src: src, inj: inj, cur: cur,
            srcRowOffset: srcRowOffset, dstRowOffset: dstRowOffset, rows: rows, hc: hc,
            postBarrier: postBarrier)
    }

    static func dflashGeometryMarker(config: QWDFlashConfig) -> String { QWDFlashDrafter.prefixGeometryMarker(config: config) }

    static func prefixPayloadBytes(config: QWDFlashConfig, tokenCount: Int) -> Int {
        QWDFlashDrafter.prefixPayloadBytes(config: config, tokenCount: tokenCount)
    }

    static func appendPrefixPayload(
        to dstBase: UnsafeMutableRawPointer, at writeOffset: inout Int,
        dflash: QWDFlashDrafter, marker: String, tokenCount: Int
    ) {
        appendPrefixKV(to: dstBase, at: &writeOffset, slots: dflash.sessionSlots.first, config: dflash.config,
                       marker: marker, tokenCount: tokenCount)
    }

    static func appendPrefixKV(
        to dstBase: UnsafeMutableRawPointer, at writeOffset: inout Int,
        slots: QWDFlashSessionSlot?, config cfg: QWDFlashConfig, marker: String, tokenCount: Int
    ) {
        QWDFlashDrafter.appendPrefixKV(
            to: dstBase, at: &writeOffset, slot: slots, config: cfg, marker: marker, tokenCount: tokenCount)
    }

    static func restorePrefixPayload(
        from base: UnsafeRawPointer, dataCount: Int, offset: inout Int,
        dflash: QWDFlashDrafter, expectedMarker: String, expectedTokens: Int
    ) -> Int? {
        dflash.invalidatePreprojectedContext()
        return restorePrefixKV(from: base, dataCount: dataCount, offset: &offset, slots: dflash.sessionSlots.first,
                               config: dflash.config, expectedMarker: expectedMarker, expectedTokens: expectedTokens)
    }

    static func restorePrefixKV(
        from base: UnsafeRawPointer, dataCount: Int, offset: inout Int,
        slots: QWDFlashSessionSlot?, config cfg: QWDFlashConfig, expectedMarker: String, expectedTokens: Int
    ) -> Int? {
        QWDFlashDrafter.restorePrefixKV(
            from: base, dataCount: dataCount, offset: &offset, slot: slots, config: cfg,
            expectedMarker: expectedMarker, expectedTokens: expectedTokens)
    }

    static func validatePrefixPayload(
        from base: UnsafeRawPointer, dataCount: Int, offset: Int,
        dflash: QWDFlashDrafter, expectedMarker: String, expectedTokens: Int
    ) -> Bool {
        QWDFlashDrafter.validatePrefixPayload(
            from: base, dataCount: dataCount, offset: offset, slot: dflash.sessionSlots.first,
            config: dflash.config, expectedMarker: expectedMarker, expectedTokens: expectedTokens)
    }

    static func validatePrefixBlob(data: Data, expectedMarker: String, expectedTokens: Int, config: QWDFlashConfig) -> Bool {
        QWDFlashDrafter.validatePrefixBlob(data: data, expectedMarker: expectedMarker, expectedTokens: expectedTokens, config: config)
    }

    static func denseMaxPairRows(for engine: QWHyperStreamRuntime) -> Int {
        let trunkWeight: QWWeightView? = engine.layerRecords.first.map { rec in
            switch rec.weights.mixer {
            case .gdn(let g): return g.qkvZ ?? g.qkv
            case .attention(let a): return a.bank
            }
        }
        return QWGemm.denseVerifySinglePassRows(caps: engine.ctx.hal.caps, weight: trunkWeight)
    }

    static func encodeHeadLogits(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, headWeight: QWWeightView,
        xRot16: QWTensorValue, xNorm16: QWTensorValue, xRot32: QWTensorValue?,
        yLogits32: QWTensorValue, rows: Int, vocabRows: Int,
        logitScale: Float? = nil
    ) throws {
        guard let hw = QWHeadWeight(
            blocks: headWeight.blocks, n: headWeight.n, k: headWeight.k,
            containerKind: headWeight.containerKind
        ) else { throw QWDFlashError.state("FNGPUDFlash: invalid head weight for vocabRows=\(vocabRows)") }
        try QWDFlashDrafter.encodeSlicedHeadLogits(
            enc, hal: hal, headStorage: .q4g(hw), geometry: hal.geometry,
            xRot16: xRot16, xNorm16: xNorm16, xRot32: xRot32, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows,
            softcap: 0.0, logitScale: logitScale ?? hal.geometry.logitOutputMultiplier)
    }

    static func selectHybridBypassDrafts(
        history: [Int64], pendingToken: Int, mode: QWDraftStrategy, maxDrafts: Int,
        recycler: QWTokenRecycler, dflashContextWindow: Int? = nil,
        suffixIndex: QWSuffixCopyIndex? = nil
    ) -> [Int] {
        QWContextCopyDrafter.selectHybridPLDDrafts(
            history: history, extraToken: Int64(pendingToken), previousToken: history.last.map(Int.init),
            pendingToken: pendingToken, mode: mode, maxDrafts: maxDrafts,
            recycler: recycler, dflashContextWindow: dflashContextWindow,
            suffixIndex: suffixIndex)
    }

    static func maxFittingContext(activeCapacity: Int) -> Int { QWDFlashFootprint.maxFittingContext(activeCapacity: activeCapacity) }

    static func consumePendingContextUpdate(
        pos: Int, count: inout Int, slot: QWDFlashSessionSlot?
    ) -> (slot: QWDFlashSessionSlot, startPosition: Int, totalCount: Int)? {
        let pending = count; count = 0
        guard pending > 0, let slot else { return nil }
        return (slot, pos, pending)
    }

    static func consumePendingContextUpdate(
        _ session: inout FNGPUSessionData, slot: QWDFlashSessionSlot?, dflash: QWDFlashDrafter?
    ) -> (slot: QWDFlashSessionSlot, startPosition: Int, totalCount: Int)? {
        let gen = session.dflashPreprojGen
        session.dflashPreprojGen = 0
        let res = consumePendingContextUpdate(pos: session.dflashPendingCtxPos, count: &session.dflashPendingCtxCount, slot: slot)
        if res != nil {
            dflash?.armPreprojectedContext(generation: gen)
        } else {
            dflash?.invalidatePreprojectedContext()
        }
        return res
    }

    static func kvBytesPerElement(_ mode: FNKVStorageMode) -> Double {
        switch mode {
        case .f32: return 4.0
        case .f16: return 2.0
        case .q8:  return 1.0
        case .q4:  return 0.5
        }
    }

    static func step(
        _ engine: QWHyperStreamRuntime, session: inout FNGPUSessionData, token: Int,
        vStack: FNGPUDecodeStack, dflash: QWDFlashDrafter,
        stopIDs: Set<Int> = [], remainingMaxNew: Int = .max
    ) throws -> Int {
        guard let dSlot = engine.activeDFlashSlot else {
            throw QWDFlashError.state("FNGPUDFlash: missing DFlash session slot")
        }
        let prevCount = session.history.count
        let dflashCap = min(maxDrafts, max(1, dflash.config.blockSize - 1))
        let budgetCap = remainingMaxNew == .max ? maxDrafts : max(1, remainingMaxNew - 1)
        let maxCap = max(1, min(min(session.maxDrafts, min(dflashCap, budgetCap)), engine.activeCapacity - prevCount - 2))
        let stepT0Ns = DispatchTime.now().uptimeNanoseconds, trackRep = session.sampler.config.repetitionPenalty != 1.0
        let isUnconstrained = session.constraint?.isUnconstrainedNow ?? true, isGreedy = session.sampler.config.isGreedy
        let allowPLD = isUnconstrained && isGreedy && session.seenTokens.isEmpty && !session.sampler.config.hasExplicitSeed
        var pendingPreCtx = consumePendingContextUpdate(&session, slot: dSlot, dflash: dflash)
        let canonical = (!isUnconstrained && QWConstrainedSpeculationGate.isEnabled)
            ? (session.constraint?.proposeCanonicalDrafts(maxCount: maxCap) ?? []) : []
        let dflashWindow = dflash.config.slidingWindow > 0
            ? min(dflash.config.slidingWindow, dflash.config.maxCacheSize)
            : dflash.config.maxCacheSize
        var drafts = !canonical.isEmpty ? canonical : (allowPLD
            ? selectHybridBypassDrafts(history: session.history, pendingToken: token,
                                       mode: session.draftMode, maxDrafts: maxCap,
                                       recycler: session.tokenRecycler,
                                       dflashContextWindow: dflashWindow,
                                       suffixIndex: session.suffixCopyIndex) : [])
        let usedPLD = !drafts.isEmpty
        var proposals: [QWMTPGumbelProposal] = []
        var sparseProposals: [QWSpeculativeRoundResolver.DraftProposal] = []
        var gpuVerifyRes: QWGPUVerifyResolution? = nil
        var draftGPUMs = 0.0
        let runNeuralPropose = !usedPLD && session.draftMode != .ngram
        let stream: QWMTPRandomStream? = !isGreedy
            ? QWMTPRandomStream(cloning: try session.ensureDFlashStreamState()) : nil
        let margin: Float = (usedPLD || !isGreedy || !isUnconstrained) ? 0 : session.relaxedMargin
        let skipLogits = isGreedy && session.constraint == nil && !trackRep && margin == 0
        let resolvedDraftVocab = resolveDraftVocab(dflash: dflash, fullVocab: engine.vocab)
        let proposalBytes = dflash.streamedProposalBytes(
            headWeight: engine.head.weight,
            draftVocab: resolvedDraftVocab
        )
        let caps = engine.ctx.hal.caps
        let denseMaxPairRows = Self.denseMaxPairRows(for: engine)
        let headMaxPairRows = engine.dflashHeadStorage?.singlePassMaxRows(vocab: engine.vocab)
        let bpws = Self.loadedCostBPWs(for: engine)
        session.ensureDFlashPolicyGeometry(
            geometry: engine.geometry,
            drafterWeightBytes: proposalBytes,
            denseMaxPairRows: denseMaxPairRows,
            headBits: bpws.head,
            headMaxPairRows: headMaxPairRows
        )
        let coldStats = vStack.activeColdResidencyStats()
        let useMoECost = session.ensureMoECostPolicy(
            geometry: engine.geometry,
            denseBits: bpws.dense,
            expertBits: bpws.expert,
            headBits: bpws.head,
            drafterWeightBytes: proposalBytes,
            denseMaxPairRows: denseMaxPairRows,
            headMaxPairRows: headMaxPairRows,
            residentExpertsPerLayer: coldStats.residentExperts,
            coldStagingSlots: coldStats.stagingSlots
        )
        let canFuseMoEWindow = !useMoECost || maxCap <= 1 || (session.moeCostPolicy?.shouldFuseAdaptiveSingleCB(
            maxDrafts: maxCap,
            isStochastic: !isGreedy,
            contextPosition: prevCount,
            kvBytesPerElem: kvBytesPerElement(engine.kvMode),
            qsaPairwiseShared: caps.isMetal4TensorCapable,
            qsaClusterActive: engine.lsaClusterRegion != nil,
            denseMaxPairRows: denseMaxPairRows
        ) ?? false)
        let useGPUStochastic = !isGreedy && runNeuralPropose
            && dflash.stochasticProposalBuffers != nil && stream != nil
        let useGPULCVerify = useGPUStochastic && isUnconstrained
        let canFuseGreedySingleCB = isGreedy && runNeuralPropose && skipLogits
            && vStack.supportsOnDeviceVerify && !vStack.hasColdExperts && canFuseMoEWindow
        let repFitsDeviceSingleCB = !trackRep
            || (session.seenTokenList.count + maxCap <= QWTokenSelector.maxRepetitionTokens)
        let canFuseStochasticSingleCB = useGPULCVerify && repFitsDeviceSingleCB
            && vStack.supportsOnDeviceVerify && !vStack.hasColdExperts && canFuseMoEWindow
        let prevBefore = prevCount > 0 ? Int(session.history[prevCount - 1]) : nil
        session.moeDraftProbs.removeAll(keepingCapacity: true)

        if canFuseGreedySingleCB || canFuseStochasticSingleCB {
            let fused = try executeFusedSingleCBRound(
                engine, session: &session, token: token, vStack: vStack, dflash: dflash, dSlot: dSlot,
                maxCap: maxCap, prevCount: prevCount, useMoECost: useMoECost,
                stochasticStream: canFuseStochasticSingleCB ? stream : nil,
                preContextUpdate: pendingPreCtx)
            pendingPreCtx = nil
            drafts = fused.drafts
            gpuVerifyRes = fused.gpuVerifyRes
            sparseProposals = fused.sparseProposals
        } else if useGPUStochastic, let stream {
            let gpuStoch = try executeTwoCBGPUStochasticRound(
                engine, session: &session, token: token, vStack: vStack, dflash: dflash, dSlot: dSlot,
                maxCap: maxCap, prevCount: prevCount, stream: stream, trackRep: trackRep,
                useGPULCVerify: useGPULCVerify, useMoECost: useMoECost, preContextUpdate: pendingPreCtx)
            pendingPreCtx = nil
            drafts = gpuStoch.drafts
            gpuVerifyRes = gpuStoch.gpuVerifyRes
            sparseProposals = gpuStoch.sparseProposals
            draftGPUMs = gpuStoch.draftGPUMs
        } else {
            if runNeuralPropose {
                let draftCount = useMoECost ? maxCap : session.dflashPolicy.selectDraftCount(maxDrafts: maxCap)
                let draftStream: QWMTPRandomStream? = try stream.map { s in
                    let ds = QWMTPRandomStream(seed: s.seed, drawIndex: try s.reserveDraws(UInt64(draftCount + 1) * UInt64(engine.vocab)))
                    try ds.beginGumbelRound(drafts: draftCount, vocabulary: engine.vocab, maxDrafts: dflashCap)
                    return ds
                }
                let proposePreCtx = pendingPreCtx
                pendingPreCtx = nil
                do {
                    let proposed = try dflash.propose(
                        hal: engine.ctx.hal, slot: dSlot, cacheOffset: session.dflashCacheOffset,
                        pendingToken: token, draftCount: draftCount,
                        draftVocab: resolvedDraftVocab,
                        targetVocab: engine.vocab,
                        headStorage: engine.dflashHeadStorage,
                        encodeHeadLogits: { enc, xRot16, xNorm16, xRot32, yLogits32, rows, vocabRows in
                            try encodeHeadLogits(enc, hal: engine.ctx.hal, headWeight: engine.head.weight, xRot16: xRot16,
                                                 xNorm16: xNorm16, xRot32: xRot32, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows,
                                                 logitScale: dflash.config.logitOutputMultiplier)
                        },
                        encodeAnchorMaskEmbed: { enc, propX32, anchorToken, maskToken, rows in
                            try dflash.encodeStageProp(enc, embedTable: engine.embedTable, propX: propX32,
                                                       anchorToken: anchorToken, maskToken: maskToken, rows: rows)
                        },
                        stochastic: draftStream.map { (Float(max(session.sampler.config.temperature, 1e-6)), $0) },
                        preContextUpdate: proposePreCtx,
                        completed: { cb in draftGPUMs = max(0, (cb.gpuEndTime - cb.gpuStartTime) * 1000.0) })
                    drafts = proposed.drafts; proposals = proposed.proposals
                } catch { draftStream?.cancelActiveRound(); throw error }
                if useMoECost, drafts.count > 1, let policy = session.moeCostPolicy {
                    dflash.readDraftTop1Probabilities(count: drafts.count, into: &session.moeDraftProbs)
                    let kOpt = policy.optimalDraftCount(
                        draftProbs: session.moeDraftProbs, minDrafts: 1,
                        contextPosition: prevCount,
                        kvBytesPerElem: kvBytesPerElement(engine.kvMode),
                        qsaPairwiseShared: caps.isMetal4TensorCapable,
                        qsaClusterActive: engine.lsaClusterRegion != nil,
                        denseMaxPairRows: denseMaxPairRows)
                    if kOpt < drafts.count {
                        drafts.removeLast(drafts.count - kOpt)
                        if proposals.count > kOpt {
                            proposals.removeLast(proposals.count - kOpt)
                        }
                    }
                }
            }
            let activeRows = 1 + drafts.count
            session.history.append(Int64(token)); drafts.forEach { session.history.append(Int64($0)) }
            if engine.residentKVHistory.count == prevCount {
                engine.residentKVHistory.append(Int64(token)); drafts.forEach { engine.residentKVHistory.append(Int64($0)) }
            }
            engine.highWaterPos = max(engine.highWaterPos, session.history.count)
            _ = try vStack.forwardRows(
                history: session.history, embedTable: engine.embedTable, head: engine.head,
                readStream: false, verifyAllRows: true, mtp: nil, activeRows: activeRows,
                relaxedMargin: margin, relaxedRows: margin > 0 ? activeRows : 0,
                relaxedMinProb: session.relaxedMinProb, dflash: dflash, preContextUpdate: pendingPreCtx,
                skipGreedyLogits: skipLogits)
        }
        let dCount = drafts.count, activeRows = 1 + dCount
        session.specProposals += dCount
        let (tok0, accepted, keptDraftRows) = try resolveVerifiedTokens(
            engine, session: &session, drafts: drafts, proposals: proposals,
            sparseDraftProposals: sparseProposals, gpuResolution: gpuVerifyRes, stream: stream,
            prevCount: prevCount, prevBefore: prevBefore, trackRep: trackRep,
            verifyMargin: margin, usedPLD: usedPLD, stopIDs: stopIDs, remainingMaxNew: remainingMaxNew)
        if keptDraftRows < dCount {
            let rejected = dCount - keptDraftRows
            session.history.removeLast(rejected)
            if engine.residentKVHistory.count == prevCount + activeRows { engine.residentKVHistory.removeLast(rejected) }
            vStack.rollbackVerifyRows(rejectedCount: rejected)
        }
        let stepNowNs = DispatchTime.now().uptimeNanoseconds
        let roundMs = Double(stepNowNs >= stepT0Ns ? (stepNowNs - stepT0Ns) : 0) / 1_000_000.0
        let retainedAccepted = min(accepted, keptDraftRows)
        session.specAccepted += retainedAccepted
        if !usedPLD && dCount > 0 {
            if !session.moeDraftProbs.isEmpty {
                session.moeCostPolicy?.observe(
                    draftProbs: session.moeDraftProbs,
                    verifiedDrafts: dCount,
                    accepted: retainedAccepted,
                    contextPosition: prevCount,
                    kvBytesPerElem: kvBytesPerElement(engine.kvMode),
                    qsaPairwiseShared: caps.isMetal4TensorCapable,
                    qsaClusterActive: engine.lsaClusterRegion != nil,
                    denseMaxPairRows: denseMaxPairRows,
                    observedColdMissRate: vStack.activeColdResidencyStats().missRate)
                session.moeDraftProbs.removeAll(keepingCapacity: true)
            } else {
                session.dflashPolicy.observeRound(
                    draftCount: dCount, accepted: retainedAccepted, roundMs: roundMs,
                    isGreedy: isGreedy, hasExplicitSeed: session.sampler.config.hasExplicitSeed)
            }
        } else {
            session.moeDraftProbs.removeAll(keepingCapacity: true)
        }
        session.dflashPendingCtxPos = prevCount; session.dflashPendingCtxCount = 1 + keptDraftRows
        session.dflashPreprojGen = vStack.consumeLastDFlashPreprojGen()
        session.dflashCacheOffset = prevCount + 1 + keptDraftRows; session.headToken = -1
        let divisor = Double(1 + session.pendingTokens.count)
        session.stepMs = roundMs / divisor; session.lastStepGPUMillis = (draftGPUMs + vStack.lastGPUMillis) / divisor
        session.roundTokenCounts.append(1)
        return tok0
    }
}
