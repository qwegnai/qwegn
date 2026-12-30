// QWEngineDriverConformance.swift — The dense engine, seen through the
// neutral protocol.
//
// The dispatch rule lives here, in the engine that runs it: which path a
// request takes, and what it cost. The server asks for a generation and
// reads the result; it does not decide how the engine gets there.

import Foundation
import Metal
import QWCore
import QWHAL
import QWHead
import QWVision

extension QWEngineDriver {
    func withDriverGenerateLock<T>(_ body: () throws -> T) rethrows -> T {
        try generateLock.withLock(body)
    }

    var maxBatchSlots: Int { trunkExecutor.maxBatchSlots }

    var speculativeSummaryLabel: String {
        if let df = dflashDrafter { return df.config.isDSpine ? "dspine" : "dflash2" }
        if echoDrafter != nil { return "echo" }
        if dsparkDrafter != nil { return "dspark" }
        if dflyDrafter != nil { return "dfly2" }
        return "mtp"
    }

    var activeResolvedMZFMode: QWMZFMode {
        mlaOperator?.mzfMode ?? hcaOperator?.mzfMode ?? mbsaOperator?.mzfMode ?? lsaOperator?.mzfMode ?? .off
    }

    var usesMZFPolarSidecars: Bool {
        activeResolvedMZFMode.usesPolarSidecars
    }
}

extension QWEngineDriver: QWSessionInferenceEngine {
    public var prefixCacheChargedBytes: Int { prefixStore?.chargedBytes ?? 0 }
    public var prefixCacheEntries: Int { prefixStore?.count ?? 0 }
    public var ssdCacheChargedBytes: Int { cacheDiskManager?.chargedBytes ?? 0 }
    public var ssdCacheEntries: Int { cacheDiskManager?.entryCount ?? 0 }
    public var hasPrefixCache: Bool { trunkExecutor.hasPrefixCacheTier }
    public func hasCachedPrefix(tokens: [Int], cacheSalt: String?) -> Bool {
        trunkExecutor.hasCachedPrefix(tokens: tokens, cacheSalt: cacheSalt)
    }

    func hasStandardCachedPrefix(tokens: [Int], cacheSalt: String?) -> Bool {
        guard (prefixStore != nil || cacheDiskManager != nil), !tokens.isEmpty else { return false }
        let mzfPolar = usesMZFPolarSidecars
        for mode in GDNPrefillMode.allCases {
            let key = Self.prefixPolicyKey(backend: mtpBackend, drafts: mtpDrafts, mode: mode, cacheSalt: cacheSalt, mzfPolarSidecars: mzfPolar)
            if prefixStore?.hasCachedPrefix(tokens: tokens, mode: key) == true {
                return true
            }
        }
        guard let dm = cacheDiskManager else { return false }
        coldWriteController.waitUntilIdle()
        for mode in GDNPrefillMode.allCases {
            let key = Self.prefixPolicyKey(backend: mtpBackend, drafts: mtpDrafts, mode: mode, cacheSalt: cacheSalt, mzfPolarSidecars: mzfPolar)
            if dm.containsExact(tokens: tokens, mode: key) {
                return true
            }
        }
        return false
    }

    public var arenaBytes: Int { trunkExecutor.arenaBytes }
    public var weightReservedBytes: Int { trunkExecutor.weightReservedBytes }
    public var weightUsedBytes: Int { trunkExecutor.weightUsedBytes }
    /// Derives engine capabilities from geometry, weight format, and attached vision weights.
    public var capabilities: Set<QWKnobCapability> { trunkExecutor.buildCapabilities() }

    func buildStandardCapabilities() -> Set<QWKnobCapability> {
        QWModelCapabilities.resolve(
            descriptor: geometry.descriptor,
            weightFormat: weightFormat,
            hasVisionWeights: hasVisionWeights
        )
    }
    public var supportsTokenConstraints: Bool { true }

    public func exportPrefillTaps(
        sequences: [[Int]],
        targetLayerIds: [Int],
        virtualLayerCapture: Bool,
        topK: Int,
        hcTapReduction: String = "stream_mean",
        onChunk: (_ rowIndex: Int, _ chunk: QWTapExportChunk) throws -> Void
    ) throws {
        try trunkExecutor.exportPrefillTaps(
            sequences: sequences,
            targetLayerIds: targetLayerIds,
            virtualLayerCapture: virtualLayerCapture,
            topK: topK,
            hcTapReduction: hcTapReduction,
            onChunk: onChunk
        )
    }

    /// The cache the engine holds. The bytes are what the cache says it
    /// charged; an engine with no cache reports no cache at all.
    public var prefixCache: QWPrefixCacheState { trunkExecutor.prefixCacheState }

    public func configurePrefixCache(_ config: QWCacheConfig) throws {
        try configurePrefixCache(config: config)
    }

    @discardableResult
    public func evictIdleWarmPrefixes(olderThan cutoff: Date) -> Int {
        trunkExecutor.evictIdleWarmPrefixes(olderThan: cutoff)
    }

    var standardPrefixCacheState: QWPrefixCacheState {
        guard prefixStore != nil || cacheDiskManager != nil else {
            return QWPrefixCacheState(isConfigured: false, warmLimitBytes: 0, ssdLimitBytes: 0)
        }
        if cacheDiskManager != nil { coldWriteController.waitUntilIdle() }
        return QWPrefixCacheState(
            isConfigured: true,
            warmBytes: prefixStore != nil ? prefixCacheChargedBytes : 0,
            ssdBytes: cacheDiskManager != nil ? ssdCacheChargedBytes : 0,
            warmEntries: prefixStore != nil ? prefixCacheEntries : 0,
            ssdEntries: cacheDiskManager != nil ? ssdCacheEntries : 0,
            warmLimitBytes: prefixStore?.byteLimit ?? 0,
            ssdLimitBytes: cacheDiskManager?.config.ssdByteLimit ?? 0
        )
    }

    /// The last turn's measurements, in the shape every family reports.
    public var lastTurn: QWGenerationResult? { trunkExecutor.lastResult }

    var standardLastTurn: QWGenerationResult? {
        // The cache's answer belongs to the turn: the consumer that
        // asks afterwards gets the answer this turn got.
        let cache = lastPrefixCacheStats.map { stats in
            QWCacheAnswer(hit: stats.hit, matchedTokens: stats.matchedTokens,
                          totalTokens: lastPromptTokens, tier: stats.tier)
        }
        let specSummary = speculativeCoordinator.lastTurnSpeculativeSummary
        if let stats = lastGeneration {
            return QWGenerationResult(tokens: [], stepMs: stats.stepMs, stepTokenCounts: [],
                                      prefillSeconds: stats.prefillSec,
                                      firstTokenSeconds: stats.firstTokenSec,
                                      decodeSeconds: stats.decodeSec,
                                      cache: cache,
                                      speculativeSummary: specSummary)
        }
        if let experimental = lastExperimentalGeneration {
            return QWGenerationResult(tokens: [], stepMs: experimental.roundMs,
                                      stepTokenCounts: experimental.roundTokenCounts,
                                      prefillSeconds: experimental.prefillSec,
                                      firstTokenSeconds: experimental.prefillSec,
                                      decodeSeconds: experimental.decodeSec,
                                      cache: cache,
                                      speculativeSummary: specSummary)
        }
        return nil
    }

    /// A multi-turn conversation over this engine. The dense engine
    /// drives its own steps, so it has one.
    public func makeConversation() -> QWConversation? {
        guard standardState != nil else { return nil }
        return QWConversation(engine: self)
    }

    /// What the engine says about itself. The frame belongs to the
    /// consumer; these lines are the engine's own story.
    public var report: QWEngineReport { trunkExecutor.buildReport() }

    func buildStandardReport() -> QWEngineReport {
        var lines = ""
        if lastExperimentalGeneration != nil {
            let isDSpine = dflashDrafter?.config.isDSpine == true
            let backendLabel = isDSpine ? "dspine" : mtpBackend.rawValue
            let routeLabel = isDSpine
                ? "dspine:block-causal-5L-w8192-bridge1024-r512-refine16"
                : mtpBackend.route
            let profileLabel = isDSpine ? "dspine-block-speculative" : mtpBackend.qualificationProfile
            lines += "mtp backend:             \(backendLabel) (requested: \(lastRequestedBackend ?? "default"))\n"
            lines += "effective kernel route:  \(routeLabel)\n"
            lines += "qualification profile:   \(profileLabel)\n"
            if mtpBackend == .dflash2 {
                lines += "dflash drafter pack:     \(dflashDraftPackPath ?? "none") (selector top-k: \(dflashSelectorTopK ?? 16))\n"
            }
            if mtpBackend == .dspark, let ds = standardState?.dsparkDrafter {
                lines += "dspark drafter pack:     \(ds.weights.packPath) (confidence schedule: \(ds.schedulerEnabled))\n"
            }
            if let dfly = standardState?.dflyDrafter {
                lines += "dfly2 drafter:           layers=\(dfly.config.numLayers) max_drafts=\(dfly.config.maxDrafts)\n"
            }
            if let echo = standardState?.echoDrafter {
                lines += "echo drafter:            streams=\(echo.streams) max_seed=\(echo.maxSeedRows)\n"
            }
            if mtpBackend == .variational {
                lines += "variational margin:      \(String(format: "%.2f", mtpRelaxedMargin)) (min prob: \(String(format: "%.2f", effectiveRelaxedMinProb)), quadratic seeding: \(mtpQuadraticSeeding))\n"
            }
        }
        lines += "prefill scratch policy:  \(prefillScratchEviction.rawValue) (auto <= 36 GB RAM)\n"
        let chunkTimings = prefillTimingLedger.values()
        if !chunkTimings.isEmpty {
            var encodeMicros: Double = 0
            for chunk in chunkTimings { encodeMicros += chunk.encodeMicros }
            lines += "prefill chunks:          \(chunkTimings.count) (host elapsed: \(String(format: "%.2f", Double(encodeMicros) / 1_000_000)) s)\n"
        }
        let turnSpec = speculativeCoordinator.lastTurnDraftCounts
        let reportProp = turnSpec.recorded ? turnSpec.proposals : mtpDraftProposals
        let reportAcc = turnSpec.recorded ? turnSpec.accepted : mtpDraftAccepted
        if lastExperimentalGeneration != nil, reportProp > 0 {
            let accepted = Double(reportAcc) / Double(reportProp) * 100.0
            lines += "speculative cascade:     \(speculativeSummaryLabel): \(reportAcc)/\(reportProp) accepted (\(String(format: "%.1f", accepted))%)\n"
        }
        let allocatedPages = verifiedSession.map { session in
            kvCache.allocatedPhysicalPages(session.kv)
        }
        let arbitratorWaiters = trunkExecutor.gpuTurnArbitrator?.waiterCounts
        let hasStandardDrafter = (dflashDrafter != nil || echoDrafter != nil || dsparkDrafter != nil
            || dflyDrafter != nil || mtpDraftEncoder != nil || isWeightFreeSpeculation)
        let activeSpecDrafts = (mtpDrafts > 0 && hasStandardDrafter) ? mtpDrafts : 0
        let activeSpecBackend: String? = activeSpecDrafts > 0
            ? (isWeightFreeSpeculation ? "ngram" : speculativeSummaryLabel)
            : nil
        return QWEngineReport(
            capacityLog: capacityLogMessage,
            arenaBytes: arenaBytes,
            weightUsedBytes: weightUsedBytes,
            weightReservedBytes: weightReservedBytes,
            steadyAllocations: steadyAllocs,
            pipelineSeconds: QWHalPSOStats.seconds,
            loadTiming: standardState?.loadTiming,
            detailLines: lines,
            weightFormat: weightFormat.name,
            headFormat: headStorage.formatName,
            weightFormatDeclineReason: weightFormatDeclineReason,
            freeKVPages: trunkExecutor.activeCapacity,
            allocatedKVPages: allocatedPages,
            activePrimarySteps: trunkExecutor.gpuTurnArbitrator?.activePrimarySteps,
            gpuWaiterCount: arbitratorWaiters.map { $0.sidecars + $0.primaries },
            commandBufferErrors: commandBufferErrors,
            resolvedMZFMode: activeResolvedMZFMode,
            activeSpeculativeDrafts: activeSpecDrafts,
            activeSpeculativeBackend: activeSpecBackend
        )
    }

    /// Runs one generation and reports what it cost. The rule: the
    /// prefix cache when the caller wants it, greedy when the sampler
    /// asks for greedy, the drafter when the caller asked for one.
    public func generate(
        request: QWGenerationRequest,
        onToken: ((Int) -> Bool)?
    ) throws -> QWGenerationResult {
        if request.usePrefixCache && !trunkExecutor.hasPrefixCacheTier {
            throw QWEngineDriverError.state("the request wants a prefix cache this engine does not have")
        }
        return try trunkExecutor.runGeneration(request: request, onToken: onToken, onStopToken: nil)
    }

    func runStandardGeneration(
        request: QWGenerationRequest,
        onToken: ((Int) -> Bool)?,
        onStopToken: ((Int) -> Void)? = nil
    ) throws -> QWGenerationResult {
        try withDriverGenerateLock {
            try generateLocked(request: request, onToken: onToken, onStopToken: onStopToken)
        }
    }

    private func generateLocked(
        request: QWGenerationRequest,
        onToken: ((Int) -> Bool)?,
        onStopToken: ((Int) -> Void)? = nil
    ) throws -> QWGenerationResult {
        // The records this generation reports must be its own: a record
        // left by an earlier turn is not this turn's measurement.
        lastGeneration = nil
        lastExperimentalGeneration = nil
        lastPrefixCacheStats = nil
        speculativeCoordinator.resetLastTurnSpeculative()
        lastRequestedBackend = request.speculative.mtpBackend
        let reqBackend = request.speculative.mtpBackend?.lowercased()
        // The request's floor holds for this generation only (we are under the generate lock).
        let configuredMinProb = mtpRelaxedMinProb
        if request.sampling.hasExplicitSeed {
            activeRelaxedMarginOverride = 0.0
        } else if reqBackend == "variational" || reqBackend == "relaxed" || reqBackend == "plm" {
            activeRelaxedMarginOverride = Float(max(0.0, request.speculative.mtpRelaxedMargin))
            mtpRelaxedMinProb = request.speculative.mtpRelaxedMinProb
        } else if reqBackend == "standard" || reqBackend == "dflash2" || reqBackend == "dspine" || reqBackend == "dspark" || reqBackend == "dfly2" || reqBackend == "dfly" {
            activeRelaxedMarginOverride = 0.0
        } else {
            activeRelaxedMarginOverride = nil
        }
        activeCollectLogprobs = request.collectLogprobs
        activeConstraint = request.constraint.map { ($0, QWSampler(config: request.sampling)) }
        activeVisualSpans = request.visualSpans
        let rank1Scale = resolvedRank1AdapterScale(for: request)
        activeRank1AdapterScale = rank1Scale
        activeCacheSalt = effectiveCacheSalt(base: request.cacheSalt, rank1Scale: rank1Scale)
        activePrefillProgress = request.onPrefillProgress
        activePrefillTotalTokens = nil
        activePrefillBasePosition = 0
        defer {
            activePrefillProgress = nil
            activePrefillTotalTokens = nil
            activePrefillBasePosition = 0
            activeVisualSpans = []
            activeCacheSalt = nil
            activeRank1AdapterScale = 0.0
            activeConstraint = nil
            activeCollectLogprobs = false
            activeRelaxedMarginOverride = nil
            mtpRelaxedMinProb = configuredMinProb
        }
        lastPromptTokens = request.prompt.count
        lastStopToken = nil
        if request.collectTimings { prefillTimingLedger.setEnabled(true) }
        let prefillMark = prefillTimingLedger.values().count
        let cacheActive = request.usePrefixCache
        let pureGreedy = (request.sampling.isGreedy && request.sampling.repetitionPenalty == 1.0)
            || (request.constraint != nil && !(request.constraint?.allowsSpeculation ?? false))
        // The engine's own drafts decide whether it can speculate: a
        // request that asks for a drafter this engine does not have is
        // served without one, never refused.
        let useSpeculative = request.speculative.enabled && mtpDrafts > 0
            && !request.collectLogprobs && (request.constraint?.allowsSpeculation ?? true)
            && !(request.sampling.hasExplicitSeed && !request.sampling.isGreedy)
        var collectedLogprobs: [QWTokenLogprob] = []
        let lpSampler = request.collectLogprobs ? QWSampler(config: request.sampling) : nil
        let topKCount = max(0, min(20, request.topLogprobsCount))
        let effectiveOnToken: ((Int) -> Bool)? = (onToken != nil || request.collectLogprobs) ? { [self] tok in
            if let lpSampler {
                let rawLogits = sc.logits.region.pointer.advanced(by: sc.logits.offset)
                    .assumingMemoryBound(to: Float.self)
                let rowBuf = UnsafeBufferPointer(start: rawLogits, count: geometry.vocab)
                let lp = lpSampler.computeTokenLogprob(logits: rowBuf, chosenToken: tok, topK: topKCount)
                collectedLogprobs.append(lp)
                request.onTokenLogprob?(lp)
            }
            return onToken?(tok) ?? true
        } : nil
        let tokens: [Int]
        let specAccStart = mtpDraftAccepted
        let specPropStart = mtpDraftProposals
        // The stop token the turn ended on. The dense engine reports it
        // on the speculative path, where the drafter can reach it first.
        var stoppedToken: Int?

        if cacheActive && pureGreedy {
            tokens = try generateCachedGreedy(
                prompt: request.prompt,
                maxNew: request.maxNew,
                stopIds: request.stopIDs,
                speculative: useSpeculative,
                retainPrefixLength: request.retainPrefixLength,
                onToken: effectiveOnToken
            )
        } else if cacheActive {
            tokens = try generateCachedStochastic(
                prompt: request.prompt,
                maxNew: request.maxNew,
                config: request.sampling,
                stopIds: request.stopIDs,
                speculative: useSpeculative,
                retainPrefixLength: request.retainPrefixLength,
                onToken: effectiveOnToken
            )
        } else if pureGreedy {
            let session = try makeSession(promptTokens: request.prompt.count)
            defer { finishSession(session) }
            tokens = useSpeculative
                ? try generateExperimentalGreedy(
                    session: session,
                    prompt: request.prompt,
                    maxNew: request.maxNew,
                    stopIds: request.stopIDs,
                    onToken: effectiveOnToken,
                    onStopToken: { stoppedToken = $0; onStopToken?($0) }
                )
                : try generate(
                    session: session,
                    prompt: request.prompt,
                    maxNew: request.maxNew,
                    stopIds: request.stopIDs,
                    onToken: effectiveOnToken
                )
        } else {
            var stochConfig = request.sampling
            stochConfig.uniformVersion = .upper24
            if stochConfig.temperature <= 0 {
                stochConfig.temperature = 1
                stochConfig.topK = 1
                stochConfig.topP = 1
            }
            let session = try makeStochasticSession(
                promptTokens: request.prompt.count,
                config: stochConfig
            )
            defer { finishSession(session) }
            tokens = try generateExperimentalStochastic(
                session: session,
                prompt: request.prompt,
                maxNew: request.maxNew,
                stopIds: request.stopIDs,
                speculative: useSpeculative,
                onToken: effectiveOnToken,
                onStopToken: { stoppedToken = $0; onStopToken?($0) }
            )
        }

        let stats = lastGeneration
        let experimental = lastExperimentalGeneration
        // The speculative turn measures its rounds; the plain turn
        // measures its steps. The result carries whichever ran.
        let stepMs = stats?.stepMs ?? experimental?.roundMs ?? []
        let stepTokenCounts = experimental?.roundTokenCounts ?? []
        var gpuMicros: Double = 0
        for chunk in prefillTimingLedger.values().dropFirst(prefillMark) {
            if let gpu = chunk.gpuMicros { gpuMicros += gpu }
        }
        let gpuSeconds = Double(gpuMicros) / 1_000_000
        let cache = lastPrefixCacheStats.map { stats in
            QWCacheAnswer(hit: stats.hit, matchedTokens: stats.matchedTokens,
                          totalTokens: request.prompt.count, tier: stats.tier)
        }
        let turnAcc = max(0, mtpDraftAccepted - specAccStart)
        let turnProp = max(0, mtpDraftProposals - specPropStart)
        var specSummary: String? = nil
        if useSpeculative, turnProp > 0 {
            let counts = experimental?.roundTokenCounts ?? []
            specSummary = counts.isEmpty
                ? String(format: "%@=%d/%d", speculativeSummaryLabel, turnAcc, turnProp)
                : QWTrunkRuntimeSupport.formatSpeculativeSummary(
                    label: speculativeSummaryLabel,
                    accepted: turnAcc,
                    proposals: turnProp,
                    stepTokenCounts: counts
                )
        }
        speculativeCoordinator.recordLastTurnSpeculative(
            accepted: turnAcc, proposals: turnProp, summary: specSummary
        )
        let resolvedStopToken = stoppedToken ?? lastStopToken
        if stoppedToken == nil, let resolvedStopToken {
            onStopToken?(resolvedStopToken)
        }
        return QWGenerationResult(
            tokens: tokens,
            stepMs: stepMs,
            stepTokenCounts: stepTokenCounts,
            prefillSeconds: stats?.prefillSec ?? experimental?.prefillSec,
            firstTokenSeconds: stats?.firstTokenSec ?? experimental?.prefillSec,
            decodeSeconds: stats?.decodeSec ?? experimental?.decodeSec,
            prefillGPUSeconds: gpuSeconds > 0 ? gpuSeconds : nil,
            stopTokenID: resolvedStopToken,
            cache: cache,
            speculativeSummary: specSummary,
            tokenLogprobs: collectedLogprobs
        )
    }
}

extension QWEngineDriver {
    /// Effective variational acceptance floor on `p_target(draft)` (`0` disables it).
    public var effectiveRelaxedMinProb: Float {
        Float(min(1.0, max(0.0, mtpRelaxedMinProb)))
    }
}
