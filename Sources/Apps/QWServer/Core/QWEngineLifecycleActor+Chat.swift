// QWEngineLifecycleActor+Chat.swift — Chat inference handler delegating policy
// resolution to QWChatPolicyResolver and prompt assembly to QWChatTurnPreparer.

import Foundation
import QWCli
import QWCore
import QWEngine
import QWHAL
import QWHead
import QWKV
import QWMM
import QWQuant
import QWToken
import QWVision

extension QWEngineLifecycleActor {

    /// Dynamically loads or unloads the vision tower in place without unloading the LLM or resetting the KV cache.
    public func setVisionLoaded(_ loadVision: Bool) async throws {
        config.loadVision = loadVision
        statusBox.updateConfig(config)
        if case .loaded(let loaded) = state {
            try await visionCoordinator.withLock {
                try loaded.visionBackend?.setVisionLoaded(loadVision)
            }
            logger.log(.info, "Vision tower \(loadVision ? "loaded into" : "unloaded from") memory in place (KV cache preserved).")
        }
    }

    nonisolated public func handleChatCompletion(
        request: ChatCompletionRequest,
        trace: QWRequestTraceContext? = nil,
        onStreamReady: (@Sendable () async -> Void)? = nil,
        onPromptTokensComputed: (@Sendable (Int) -> Void)? = nil,
        onToken: ((String) -> Void)? = nil,
        onTokenLogprob: ((ChatLogprobTokenEntry) -> Void)? = nil,
        shouldStop: (@Sendable () -> Bool)? = nil
    ) async throws -> ChatCompletionExecutionResult {
        try await waitForModelTransitionsAndSelectIfNeeded(
            requestedModel: request.model,
            allowSameFamilyQuantSwitch: false
        )
        let memState = await autoMountAndPrepareMemoryState(for: request)
        let admitted = try await beginAdmittedRequest(
            requestedModel: request.model,
            allowSameFamilyQuantSwitch: false
        )
        do {
            let result = try await executeChatCompletion(
                request: request,
                trace: trace,
                admitted: admitted,
                memState: memState,
                onStreamReady: onStreamReady,
                onPromptTokensComputed: onPromptTokensComputed,
                onToken: onToken,
                onTokenLogprob: onTokenLogprob,
                shouldStop: shouldStop
            )
            await endInFlightRequest()
            return result
        } catch {
            await endInFlightRequest()
            throw error
        }
    }

    nonisolated private func executeChatCompletion(
        request: ChatCompletionRequest,
        trace: QWRequestTraceContext?,
        admitted: AdmittedRequest,
        memState: (mountedTokens: [Int], deltaTokens: [Int], manifest: QWMemoryManifest?),
        onStreamReady: (@Sendable () async -> Void)?,
        onPromptTokensComputed: (@Sendable (Int) -> Void)?,
        onToken: ((String) -> Void)?,
        onTokenLogprob: ((ChatLogprobTokenEntry) -> Void)?,
        shouldStop: (@Sendable () -> Bool)?
    ) async throws -> ChatCompletionExecutionResult {
        let loaded = admitted.loaded
        let config = admitted.config
        QWBatchAdmissionCounter.beginPreparing()
        var preparingActive = true
        defer { if preparingActive { QWBatchAdmissionCounter.endPreparing() } }
        let inferStart = Date()
        let tok = loaded.tokenizer
        let imageUrls = request.extractImageUrls()
        let videoInputs = request.extractVideoInputs()

        let prepared = try QWChatTurnPreparer.preparePrompt(
            request: request,
            config: config,
            chatTemplate: loaded.chatTemplate,
            tokenizer: tok,
            descriptor: loaded.descriptor,
            supportsTokenConstraints: loaded.modelBackend.supportsTokenConstraints,
            memoryManifest: memState.manifest,
            mountedVaultSet: vaultSetBox.snapshot(refreshIncremental: true),
            effectiveMaxNewTokens: request.maxTokens ?? request.maxCompletionTokens ?? config.maxTokens
        )
        let cacheSalt = request.effectiveCacheSalt
        let usePrefixCache = request.effectiveCachePrompt
        let encodedWire = try encodeWireIncrementallyWithSystemPrefix(
            wire: prepared.wire, tokenizer: tok, packPath: config.packPath,
            cachePrompt: usePrefixCache, cacheSalt: cacheSalt
        )
        let mmTurn = try await prepareMultimodalInput(
            promptTokens: encodedWire.tokens,
            imageUrls: imageUrls,
            videoInputs: videoInputs,
            loaded: loaded,
            config: config
        )
        let visualSpans = mmTurn.visualSpans
        let budget = try QWChatPolicyResolver.resolveChatBudget(
            for: request,
            promptTokenCount: mmTurn.tokens.count,
            config: config,
            backendContextBudget: loaded.modelBackend.parametersInfo.contextBudget
        )
        let budgetGuard = QWMemoryVault.applyElasticBudgetGuard(
            mountedMemoryTokens: memState.mountedTokens,
            deltaTokens: memState.deltaTokens,
            agentPromptTokens: mmTurn.tokens.count,
            maxNewTokens: budget.requestedMaxNew,
            maxContext: budget.effectiveMaxContext
        )
        if budgetGuard.bypassedOversizedCache {
            logger.log(.info, "[MemoryPack] Elastic budget guard bypassed oversized .qwcache (\(memState.mountedTokens.count) tokens) to preserve \(mmTurn.tokens.count)-token agent prompt within maxContext=\(budget.effectiveMaxContext)")
        }
        let memoryPrefixTokens = budgetGuard.prefixTokens
        let effectivePromptTokens = (visualSpans.isEmpty && !memoryPrefixTokens.isEmpty)
            ? memoryPrefixTokens + mmTurn.tokens
            : mmTurn.tokens
        let effectiveSystemPrefixTokenCount = (visualSpans.isEmpty && !memoryPrefixTokens.isEmpty)
            ? encodedWire.systemPrefixTokenCount.map { memoryPrefixTokens.count + $0 }
            : encodedWire.systemPrefixTokenCount
        let effectivePenultimateTurnTokenCount = (visualSpans.isEmpty && !memoryPrefixTokens.isEmpty)
            ? encodedWire.penultimateTurnTokenCount.map { memoryPrefixTokens.count + $0 }
            : encodedWire.penultimateTurnTokenCount

        let reportedPromptTokenCount = effectivePromptTokens.count
        guard reportedPromptTokenCount < budget.effectiveMaxContext else {
            throw QWServerContextLengthError(promptTokens: reportedPromptTokenCount, maxContext: budget.effectiveMaxContext)
        }
        let maxNew = min(budget.requestedMaxNew, max(1, budget.effectiveMaxContext - reportedPromptTokenCount))
        var stops = prepared.stops
        let heal = Self.prepareTokenHeal(
            prepared: prepared, request: request, promptTokens: effectivePromptTokens,
            systemPrefixTokenCount: effectiveSystemPrefixTokenCount, stops: stops,
            tokenizer: tok, vocabulary: loaded.descriptor.vocab,
            supportsTokenConstraints: loaded.modelBackend.supportsTokenConstraints,
            hasImages: !visualSpans.isEmpty
        )
        let genPromptTokens = heal.promptTokens
        let activeGenConstraint = QWChatPolicyResolver.resolveActiveConstraint(
            prepared: prepared, request: request, didHealPeel: heal.didPeel,
            healConstraint: heal.constraint, requestedMaxNew: budget.requestedMaxNew,
            clampedMaxNew: maxNew, tokenizer: tok, vocabularySize: loaded.descriptor.vocab,
            supportsTokenConstraints: loaded.modelBackend.supportsTokenConstraints
        )
        let capture = ChatStreamCapture(
            tok: tok, isInkling2: loaded.chatTemplate.isInkling2Template,
            isChannelProtocol: loaded.chatTemplate.isChannelProtocol,
            hasActiveTools: prepared.hasActiveTools,
            initialPrefix: prepared.isConstrainedJson ? "{" : "",
            initialHealUTF8: heal.stripUTF8Count, startsInThinking: prepared.startsInThinking,
            openThinkTokenId: prepared.openThinkTokenId,
            openThinkTag: loaded.chatTemplate.thinkOpenTag ?? "<think>",
            customStops: prepared.customStopStrings, endThinkCloseTag: prepared.endThinkCloseTag,
            toolCallEnvelope: prepared.toolCallEnvelope,
            onToken: onToken, onTokenLogprob: onTokenLogprob, modelBackend: loaded.modelBackend
        )
        let genMaxNew = heal.didPeel ? (maxNew + 1) : maxNew
        if request.ignoreEos == true || (request.minTokens ?? 0) >= maxNew { stops.removeAll() }

        onPromptTokensComputed?(reportedPromptTokenCount)
        await onStreamReady?()
        let telemetry = QWEngineTelemetryRegistry.shared
        telemetry.beginPrefill(promptTokens: genPromptTokens.count)
        let promptTokCount = genPromptTokens.count
        let stopOnSingleTool = (request.parallelToolCalls == false) && prepared.hasActiveTools
        let cancelFlag = QWGenerationCancelFlag()

        let tokenCallback: @Sendable (Int) -> Bool = { id in
            if cancelFlag.isCancelled || shouldStop?() == true {
                capture.markStoppedByConstraint()
                return false
            }
            let step = capture.processToken(
                id, inferStart: inferStart, promptTokCount: promptTokCount, telemetry: telemetry,
                userTextContainsImEnd: prepared.userTextContainsImEnd, imEndTokenId: prepared.imEndTokenId,
                endThinkTokenId: prepared.endThinkTokenId, isConstrainedJson: prepared.isConstrainedJson,
                stopOnSingleTool: stopOnSingleTool
            )
            if let chunk = step.emitChunk { capture.onToken?(chunk) }
            if step.shouldContinue, let jsonConstraint = prepared.jsonConstraint, jsonConstraint.isComplete {
                capture.markStoppedByConstraint()
                if let tail = capture.emitRemainderAndSnapshot().finalChunk { capture.onToken?(tail) }
                return false
            }
            return step.shouldContinue
        }

        let collectLP = request.logprobs == true
        let topLPCount = min(max(0, request.topLogprobs ?? 0), 20)
        var logprobCallback: (@Sendable (QWTokenLogprob) -> Void)? = nil
        if collectLP && capture.onTokenLogprob != nil {
            logprobCallback = { (lp: QWTokenLogprob) in
                capture.onTokenLogprob?(Self.makeLogprobEntry(lp, tokenizer: capture.tok))
            }
        }

        let samplingResolution = QWChatPolicyResolver.resolveSampling(for: request, config: config)
        logSamplingSelectionIfChanged(samplingResolution.parameters.denseNaxSelectionLogMessage(
            paramsSource: samplingResolution.sourceLabel))

        let firstVisualOffset = visualSpans.map(\.tokenOffset).min() ?? genPromptTokens.count
        let cachePolicy = QWChatPolicyResolver.resolveCacheAndSpeculation(
            for: request,
            systemPrefixTokenCount: effectiveSystemPrefixTokenCount,
            penultimateTurnTokenCount: effectivePenultimateTurnTokenCount,
            totalPromptTokens: genPromptTokens.count,
            firstVisualTokenOffset: firstVisualOffset,
            isConstrainedJson: prepared.isConstrainedJson,
            hasExplicitSeed: samplingResolution.parameters.hasExplicitSeed,
            isGreedy: samplingResolution.parameters.isGreedy
        )
        let resolvedAdapterScale: Float? = {
            if let explicit = request.adapterScale { return explicit }
            if let envStr = ProcessInfo.processInfo.environment["QW_ADAPTER_SCALE"],
               let envVal = Float(envStr.trimmingCharacters(in: .whitespacesAndNewlines)) {
                return envVal
            }
            if let prov = loaded.modelBackend.rank1AdapterProvenance {
                let effortForGate = prepared.shouldThink ? prepared.effectiveReasoningEffort : "off"
                return prov.defaultScale(
                    forReasoningEffort: effortForGate,
                    systemPrompt: prepared.openingSystemPrompt
                )
            }
            return nil
        }()
        let genRequest = QWModelGenerationRequest(
            promptTokens: genPromptTokens,
            maxNewTokens: genMaxNew,
            sampling: samplingResolution.parameters,
            stopTokenIds: stops,
            retainPrefixLength: cachePolicy.retainPrefixLength,
            hasImages: !visualSpans.isEmpty,
            collectLogprobs: collectLP,
            topLogprobsCount: topLPCount,
            onTokenLogprob: logprobCallback,
            constraint: activeGenConstraint,
            exactSpeculation: cachePolicy.exactSpeculation,
            usePrefixCache: cachePolicy.usePrefixCache,
            cacheSalt: cachePolicy.cacheSalt,
            rank1AdapterScale: resolvedAdapterScale,
            visualSpans: visualSpans,
            onPrefillProgress: { completed, total in
                telemetry.updatePrefillProgress(completedTokens: completed, totalTokens: total)
            }
        )

        let resolvedRoute = trace?.route ?? "/v1/chat/completions"
        let resolvedClient = trace?.client ?? QWClientIdentity.resolve(headers: request.httpHeaders ?? [:]).client
        let resolvedReqId = trace?.requestId ?? request.effectiveRequestId
        let resolvedSessId = trace?.sessionId ?? request.effectiveSessionId
        let resolvedPeer = trace?.peerHost

        let metrics: QWModelCompletionMetrics
        preparingActive = false
        QWBatchAdmissionCounter.endPreparing()
        do {
            metrics = try await withTaskCancellationHandler(
                operation: {
                    if Task.isCancelled || shouldStop?() == true { cancelFlag.cancel() }
                    return try await withCheckedThrowingContinuation { cont in
                        DispatchQueue.global(qos: .userInitiated).async {
                            do {
                                cont.resume(returning: try capture.modelBackend.generate(
                                    request: genRequest, config: config, onToken: tokenCallback
                                ))
                            } catch {
                                cont.resume(throwing: error)
                            }
                        }
                    }
                },
                onCancel: { cancelFlag.cancel() }
            )
        } catch {
            telemetry.resetToIdle()
            let wasCancelled = (error is CancellationError) || cancelFlag.isCancelled || shouldStop?() == true || Task.isCancelled
            if wasCancelled {
                logger.logSimpleRequest(
                    method: trace?.method ?? "POST",
                    path: resolvedRoute,
                    statusCode: 499,
                    client: resolvedClient,
                    requestId: resolvedReqId,
                    sessionId: resolvedSessId,
                    peerHost: resolvedPeer,
                    detail: "cancelled",
                    totalSec: Date().timeIntervalSince(inferStart)
                )
            }
            Self.recordChatOutcome(
                request: request, config: config, hasMountedManifest: memState.manifest != nil,
                trace: trace,
                promptTokens: effectivePromptTokens.count, generatedTokens: 0,
                outcome: wasCancelled ? "cancelled" : "failed"
            )
            throw error
        }

        let finalState = capture.emitRemainderAndSnapshot()
        if let tailChunk = finalState.finalChunk { capture.onToken?(tailChunk) }
        if let loopReason = (activeGenConstraint as? QWThinkingBudgetConstraint)?.triggeredLoopBreakReason {
            logger.log(.info, "Thinking loop-breaker forced </think> (\(loopReason.rawValue)) | \(trace?.logTag ?? resolvedRoute)")
        }

        var fullText = finalState.fullText
        if let fmtType = request.responseFormatType,
           (fmtType == "json_schema" || fmtType == "json_object"),
           !prepared.shouldThink,
           (prepared.isConstrainedJson || (!fullText.contains(prepared.toolCallEnvelope.openTag)
                                           && !fullText.contains(QWToolCallEnvelope.standard.openTag))),
           let startBrace = fullText.firstIndex(of: "{"),
           let endBrace = Self.firstCompleteJsonObjectEnd(in: String(fullText[startBrace...])) {
            let sub = String(fullText[startBrace...])
            fullText = String(sub[..<endBrace])
        }

        let totalDuration = Date().timeIntervalSince(inferStart)
        let ttftMs = (finalState.ttftSec ?? metrics.firstTokenSec).map { $0 * 1000.0 }
        let decodeSec = metrics.decodeSec
        let decodedTokens = metrics.tokens.count > 1 ? metrics.tokens.count - 1 : metrics.tokens.count
        let decodeTokPerSec = decodeSec.flatMap { $0 > 0 && decodedTokens > 0 ? Double(decodedTokens) / $0 : nil }

        if metrics.cacheActive {
            telemetry.recordCacheLookup(hitTier: metrics.cacheTier, matchedTokens: metrics.cacheHitTokens)
            telemetry.updateCacheUsage(
                warmBytes: metrics.warmCacheBytes, warmLimit: metrics.warmLimitBytes ?? config.cacheConfig.warmByteLimit,
                ssdBytes: metrics.ssdCacheBytes, ssdLimit: metrics.ssdLimitBytes ?? config.cacheConfig.ssdByteLimit
            )
        }
        telemetry.endRequest(
            tokensIn: effectivePromptTokens.count,
            tokensOut: metrics.tokens.count,
            cachedTokens: metrics.cacheHitTokens,
            prefillSec: metrics.prefillSec,
            decodeSec: decodeSec,
            ttftSec: finalState.ttftSec ?? metrics.firstTokenSec
        )
        telemetry.updateContext(
            active: effectivePromptTokens.count + metrics.tokens.count,
            capacity: metrics.activeContextCapacity
        )
        let wasCancelled = cancelFlag.isCancelled || shouldStop?() == true || Task.isCancelled
        if wasCancelled {
            logger.logSimpleRequest(
                method: trace?.method ?? "POST",
                path: resolvedRoute,
                statusCode: 499,
                client: resolvedClient,
                requestId: resolvedReqId,
                sessionId: resolvedSessId,
                peerHost: resolvedPeer,
                detail: "cancelled",
                totalSec: totalDuration
            )
        } else {
            logger.logRequest(
                method: trace?.method ?? "POST", path: resolvedRoute, statusCode: 200,
                promptTokens: effectivePromptTokens.count, completionTokens: metrics.tokens.count,
                imagesCount: imageUrls.count + videoInputs.count, cacheHitTokens: metrics.cacheHitTokens,
                cacheTier: metrics.cacheTier, cacheActive: metrics.cacheActive,
                specSummary: metrics.speculativeSummary,
                ttftMs: ttftMs, decodeTokPerSec: decodeTokPerSec, totalSec: totalDuration,
                client: resolvedClient, requestId: resolvedReqId,
                sessionId: resolvedSessId, peerHost: resolvedPeer
            )
        }
        Self.recordChatOutcome(
            request: request, config: config, hasMountedManifest: memState.manifest != nil,
            trace: trace,
            promptTokens: effectivePromptTokens.count, generatedTokens: metrics.tokens.count,
            cachedTokens: metrics.cacheHitTokens, cacheHitTier: metrics.cacheTier,
            ttftMs: ttftMs, prefillMs: metrics.prefillSec.map { $0 * 1000.0 },
            decodeMs: decodeSec.map { $0 * 1000.0 }, decodeTps: decodeTokPerSec,
            stageGPU: metrics.stageGPU, outcome: wasCancelled ? "cancelled" : "ok"
        )

        let reportedCompletionTokens = max(0, metrics.tokens.count - finalState.healedConsumedTokens)
        let truncated = !finalState.stoppedByCustomRule
            && (reportedCompletionTokens >= maxNew)
            && (metrics.tokens.last.map { !stops.contains($0) } ?? true)
        let logprobEntries: [ChatLogprobTokenEntry]? = collectLP
            ? metrics.tokenLogprobs.map { Self.makeLogprobEntry($0, tokenizer: tok) }
            : nil

        return ChatCompletionExecutionResult(
            content: fullText,
            promptTokens: reportedPromptTokenCount,
            completionTokens: reportedCompletionTokens,
            reasoningTokens: prepared.shouldThink ? finalState.reasoningTokenCount : nil,
            cachedTokens: metrics.cacheHitTokens,
            cacheActive: metrics.cacheActive,
            truncated: truncated,
            startsInThinking: prepared.startsInThinking,
            matchedStopSequence: finalState.matchedStopSequence,
            logprobs: logprobEntries,
            prefillSec: metrics.prefillSec,
            decodeSec: metrics.decodeSec
        )
    }

    nonisolated func prepareMultimodalInput(
        promptTokens: [Int],
        imageUrls: [String],
        videoInputs: [QWVideoInputSpec] = [],
        loaded: LoadedState,
        config: Config
    ) async throws -> (tokens: [Int], visualSpans: [QWVisualSpan], loadedOnDemand: Bool, unloadedOnText: Bool) {
        let hasMedia = !imageUrls.isEmpty || !videoInputs.isEmpty
        if !hasMedia && (loaded.visionBackend?.isLoaded != true || config.loadVision) {
            return (promptTokens, [], false, false)
        }
        let imagePolicy = QWImageDecodePolicy(
            allowDataURLs: true,
            allowLocalImagePaths: config.allowLocalImagePaths,
            allowRemoteImageURLs: config.allowRemoteImageURLs
        )
        let runTurn: @Sendable () async throws -> (tokens: [Int], visualSpans: [QWVisualSpan], loadedOnDemand: Bool, unloadedOnText: Bool) = { [logger] in
            try await QWImageDecoder.prepareMultimodalTurn(
                promptTokens: promptTokens,
                imageUrls: imageUrls,
                videoInputs: videoInputs,
                hiddenDim: loaded.descriptor.hidden,
                visionBackend: loaded.visionBackend,
                policy: imagePolicy,
                onImageEncoded: { idx, total, h, w, ms in
                    logger.log(.info, String(format: "vision_encode_ms=%.1f media=%d/%d patches=%dx%d",
                                             ms, idx, total, h, w))
                }
            )
        }
        let mmTurn = try await visionCoordinator.withLock {
            if hasMedia && !config.loadVision {
                if let onDemand = loaded.visionBackend as? QWVisionOnDemandBackend,
                   onDemand.estimatedOnDemandBytes > 0,
                   let rawAvail = onDemand.currentAvailableMemoryBytes() {
                    let avail = UInt64(max(0, rawAvail))
                    let needed = onDemand.estimatedOnDemandBytes &+ onDemand.osReserveBytes
                    if avail < needed {
                        let evicted = loaded.modelBackend.evictIdleWarmPrefixes(olderThan: .distantFuture)
                        if evicted > 0 {
                            logger.log(.info, "vision_on_demand_evicted_warm_prefixes=\(evicted)")
                        }
                    }
                }
                return try await gpuTurnArbitrator.runHighPrioritySidecar {
                    defer { loaded.visionBackend?.unloadTransient() }
                    return try await runTurn()
                }
            }
            return try await runTurn()
        }
        if mmTurn.loadedOnDemand {
            logger.log(.info, "vision_tower_loaded_on_demand=true")
        } else if mmTurn.unloadedOnText {
            logger.log(.info, "vision_tower_unloaded_on_text_prompt=true")
        }
        return mmTurn
    }

    private static func recordChatOutcome(
        request: ChatCompletionRequest,
        config: Config,
        hasMountedManifest: Bool,
        trace: QWRequestTraceContext? = nil,
        promptTokens: Int,
        generatedTokens: Int,
        cachedTokens: Int = 0,
        cacheHitTier: String? = nil,
        ttftMs: Double? = nil,
        prefillMs: Double? = nil,
        decodeMs: Double? = nil,
        decodeTps: Double? = nil,
        stageGPU: [String: Double] = [:],
        outcome: String
    ) {
        guard request.effectiveStore else { return }
        QWRequestRecordStore.shared.append(QWRequestRecord(
            id: trace?.requestId ?? request.effectiveRequestId ?? QWRequestRecordStore.shared.nextId(),
            time: Date(),
            modelId: config.packName,
            promptTokens: promptTokens,
            generatedTokens: generatedTokens,
            cachedTokens: cachedTokens,
            cacheHitTier: cacheHitTier,
            ttftMs: ttftMs,
            prefillMs: prefillMs,
            decodeMs: decodeMs,
            decodeTps: decodeTps,
            stageGPU: stageGPU,
            config: QWChatPolicyResolver.buildLedgerConfig(
                request: request, config: config, hasMountedManifest: hasMountedManifest, trace: trace
            ),
            outcome: outcome
        ))
    }
}
