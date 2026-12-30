// QWHttpServer+Bicameral.swift — Multi-protocol Auto effort, CPU Vault overlap, 2-tier grounding audit,
// semantic tool firewall, and prefix-cache-safe tool-schema pruning.

import CryptoKit
import Foundation
import Network
import os
import QWCore
import QWDecision
import QWEngine
import QWToken

/// Bounded RAM LRU locking Turn-1 pruned tool subsets for `session_sticky` prefix-cache preservation.
final class QWSessionStickyToolStore: @unchecked Sendable {
    private struct Entry {
        let keptToolNames: [String]
        var tick: UInt64
    }

    private struct State {
        var entries: [String: Entry] = [:]
        var tick: UInt64 = 0
    }

    private static let maxEntries = 256
    private let lock = OSAllocatedUnfairLock(initialState: State())

    func lookup(sessionKey: String, toolsDigest: String) -> [String]? {
        let key = "\(sessionKey)|\(toolsDigest)"
        return lock.withLock { s in
            guard var entry = s.entries[key] else { return nil }
            s.tick &+= 1
            entry.tick = s.tick
            s.entries[key] = entry
            return entry.keptToolNames
        }
    }

    func store(sessionKey: String, toolsDigest: String, keptToolNames: [String]) {
        let key = "\(sessionKey)|\(toolsDigest)"
        lock.withLock { s in
            s.tick &+= 1
            s.entries[key] = Entry(keptToolNames: keptToolNames, tick: s.tick)
            while s.entries.count > Self.maxEntries,
                  let oldest = s.entries.min(by: { $0.value.tick < $1.value.tick })?.key {
                s.entries.removeValue(forKey: oldest)
            }
        }
    }
}

/// Bounded RAM LRU latching Turn-1 auto reasoning effort to prevent system-prompt drift and repeat sidecar calls.
final class QWSessionStickyEffortStore: @unchecked Sendable {
    struct Entry: Sendable {
        let effort: String?
        let templateEffort: String
        let budgetOnly: Bool
        let autoTemperature: Double?
        let autoTopP: Double?
        var tick: UInt64
    }

    private struct State {
        var entries: [String: Entry] = [:]
        var tick: UInt64 = 0
    }

    private static let maxEntries = 256
    private let lock = OSAllocatedUnfairLock(initialState: State())

    func lookup(key: String) -> (effort: String?, templateEffort: String, budgetOnly: Bool, autoTemperature: Double?, autoTopP: Double?)? {
        lock.withLock { s in
            guard var entry = s.entries[key] else { return nil }
            s.tick &+= 1
            entry.tick = s.tick
            s.entries[key] = entry
            return (entry.effort, entry.templateEffort, entry.budgetOnly, entry.autoTemperature, entry.autoTopP)
        }
    }

    func lockTemplateIfAbsent(key: String, templateEffort: String) {
        lock.withLock { s in
            guard s.entries[key] == nil else { return }
            s.tick &+= 1
            s.entries[key] = Entry(effort: nil, templateEffort: templateEffort, budgetOnly: true, autoTemperature: nil, autoTopP: nil, tick: s.tick)
            Self.evictIfNeeded(&s)
        }
    }

    func store(key: String, effort: String, templateEffort: String, budgetOnly: Bool, autoTemperature: Double? = nil, autoTopP: Double? = nil) {
        lock.withLock { s in
            s.tick &+= 1
            s.entries[key] = Entry(effort: effort, templateEffort: templateEffort, budgetOnly: budgetOnly, autoTemperature: autoTemperature, autoTopP: autoTopP, tick: s.tick)
            Self.evictIfNeeded(&s)
        }
    }

    private static func evictIfNeeded(_ s: inout State) {
        while s.entries.count > Self.maxEntries,
              let oldest = s.entries.min(by: { $0.value.tick < $1.value.tick })?.key {
            s.entries.removeValue(forKey: oldest)
        }
    }
}

struct QWBicameralPreFlightOutcome: Sendable {
    let request: ChatCompletionRequest
    let extraHeaders: [String]
    let traceTags: [String]
    let resolvedAutoEffort: String?
    let appliedAutoEffort: Bool
    let disabledThinkingByAuto: Bool
}

struct QWAuditClaimsHTTPRequest: Decodable {
    let answerText: String?
    let claims: [String]?
    let messages: [ChatMessage]?
    let evidence: String?
    let vaultQuery: String?
    let workspaceRoot: String?
    let workspacePath: String?
    let maxClaims: Int?

    enum CodingKeys: String, CodingKey {
        case claims, messages, evidence
        case answerText = "answer_text"
        case vaultQuery = "vault_query"
        case workspaceRoot = "workspace_root"
        case workspacePath = "workspace_path"
        case maxClaims = "max_claims"
    }
}

private final class QWAuditTimeoutGate: @unchecked Sendable {
    private let lock = OSAllocatedUnfairLock(initialState: false)
    func claim() -> Bool {
        lock.withLock { done in
            if done { return false }
            done = true
            return true
        }
    }
}

extension QWHttpServer {
    private static let postFlightAuditTimeoutNs: UInt64 = 6_000_000_000

    func prepareBicameralPreFlight(
        _ rawReq: ChatCompletionRequest,
        trace: QWRequestTraceContext,
        defaultEffort: String? = nil
    ) async -> QWBicameralPreFlightOutcome {
        var req = rawReq
        var headers: [String] = []
        var tags: [String] = []
        let auto = await resolveAutoReasoningEffortIfNeeded(req, trace: trace, defaultEffort: defaultEffort)
        req = auto.request
        if let routeHdr = auto.decisionRoute {
            headers.append("X-Qwegn-Decision-Route: \(routeHdr)")
            if let eff = auto.resolvedEffort {
                tags.append("effort:auto->\(eff)")
            }
        }
        let prune = await applyToolSchemaPruningIfOptedIn(req, trace: trace)
        req = prune.request
        if let pruneHdr = prune.headerValue {
            headers.append("X-Qwegn-Tools-Pruned: \(pruneHdr)")
        }
        if let pruneTag = prune.traceTag {
            tags.append(pruneTag)
        }
        return QWBicameralPreFlightOutcome(
            request: req,
            extraHeaders: headers,
            traceTags: tags,
            resolvedAutoEffort: auto.resolvedEffort,
            appliedAutoEffort: auto.appliedAutoEffort,
            disabledThinkingByAuto: auto.disabledThinkingByAuto
        )
    }

    func resolveAutoReasoningEffortIfNeeded(
        _ req: ChatCompletionRequest,
        trace: QWRequestTraceContext,
        defaultEffort: String? = nil
    ) async -> (
        request: ChatCompletionRequest,
        decisionRoute: String?,
        resolvedEffort: String?,
        appliedAutoEffort: Bool,
        disabledThinkingByAuto: Bool
    ) {
        let serverDefault = defaultEffort ?? actor.getConfig().reasoningEffort
        let explicitAuto = QWChatPolicyResolver.isAutoReasoningEffort(req.rawReasoningEffort)
        let defaultAuto = !req.hasExplicitThinkingSetting && QWChatPolicyResolver.isAutoReasoningEffort(serverDefault)
        guard (explicitAuto || defaultAuto),
              req.enableThinking != false,
              req.reasoning?.enabled != false,
              req.chatTemplateKwargs?.enableThinking != false,
              req.chatTemplateKwargs?.reasoning != false else {
            return (req, nil, nil, false, false)
        }
        let stickyKey = stickyAutoEffortKey(for: req, trace: trace)
        let preservedTemplate = QWChatPolicyResolver.resolvedStickyTemplateEffort(fallbackEffort: serverDefault)
        guard actor.isDecisionSidecarLoaded() else {
            if req.effectiveCachePrompt, let stickyKey {
                stickyEffortStore.lockTemplateIfAbsent(key: stickyKey, templateEffort: preservedTemplate)
            }
            logger.log(.info, "Decision auto-effort skipped (sidecar not loaded) | \(trace.logTag)")
            return (req, nil, nil, false, false)
        }
        let cached = stickyKey.flatMap { stickyEffortStore.lookup(key: $0) }
        if let cached, let cachedEffort = cached.effort {
            logger.log(
                .info,
                "Decision auto-effort | \(trace.logTag) | sticky-session -> effort=\(cachedEffort) (template=\(cached.templateEffort), budgetOnly=\(cached.budgetOnly))"
            )
            if cached.budgetOnly {
                let hdr = cached.templateEffort == cachedEffort
                    ? "sticky->\(cached.templateEffort) (session)"
                    : "sticky->\(cached.templateEffort) (session, budget=\(cachedEffort))"
                let budgetReq = req.withResolvedReasoningEffort(
                    cachedEffort, budgetOnly: true,
                    autoTemperature: cached.autoTemperature, autoTopP: cached.autoTopP
                )
                return (budgetReq, hdr, cachedEffort, false, false)
            }
            let routedReq = req.withResolvedReasoningEffort(
                cachedEffort, budgetOnly: false,
                autoTemperature: cached.autoTemperature, autoTopP: cached.autoTopP
            )
            return (routedReq, "sticky->\(cachedEffort) (session)", cachedEffort, true, cachedEffort == "off")
        }
        guard let routerPrompt = QWChatPolicyResolver.buildAutoEffortRouterPrompt(messages: req.messages) else {
            return (req, nil, nil, false, false)
        }
        let estTokens = QWChatPolicyResolver.estimateContextTokens(for: req)
        let hasTools = !(req.tools?.isEmpty ?? true)
        // Overlap < 15 ms CPU Vault incremental refresh behind the sidecar GPU auto-effort pass (0 ms net cost).
        async let vaultWarm: Void = warmMountedVaultIncrementalIfPresent()
        let routeRes = await makeCognitiveRails().routeTurn(QWRouteTurnInput(
            prompt: routerPrompt,
            contextTokens: estTokens,
            currentTier: "balanced",
            hasTools: hasTools,
            policy: QWRoutePolicy(mode: .on)
        ))
        _ = await vaultWarm
        actor.recordBicameralAutoRoute()
        let decision = QWChatPolicyResolver.resolveAutoDecisionRoute(from: routeRes, fallbackEffort: serverDefault)
        let samplingBucket = QWChatPolicyResolver.resolveAutoSamplingBucket(
            from: routeRes,
            hasTools: hasTools,
            baseTemperature: actor.getConfig().temperature
        )
        let samplingTag = samplingBucket.map { "\($0.label)(T=\($0.temperature),p=\($0.topP))" } ?? "inherit"
        logger.log(
            .info,
            "Decision auto-effort | \(trace.logTag) | diff=\(routeRes.difficulty) domain=\(routeRes.domain) conf=\(String(format: "%.2f", routeRes.confidence)) risk=\(String(format: "%.2f", routeRes.costlyRisk)) -> effort=\(decision.effort) (\(decision.reason)) sampling=\(samplingTag) | \(String(format: "%.1f", routeRes.latencyMs))ms"
        )
        let templateLocked = (cached != nil)
        if routeRes.stickyGuardApplied || templateLocked {
            let tplEff = cached?.templateEffort ?? preservedTemplate
            if let stickyKey {
                stickyEffortStore.store(
                    key: stickyKey, effort: decision.effort, templateEffort: tplEff, budgetOnly: true,
                    autoTemperature: samplingBucket?.temperature, autoTopP: samplingBucket?.topP
                )
            }
            let confStr = String(format: "%.2f", routeRes.confidence)
            let hdr = tplEff == decision.effort
                ? "sticky->\(tplEff) (\(confStr))"
                : "sticky->\(tplEff) (\(confStr), budget=\(decision.effort))"
            let budgetReq = req.withResolvedReasoningEffort(
                decision.effort, budgetOnly: true,
                autoTemperature: samplingBucket?.temperature, autoTopP: samplingBucket?.topP
            )
            return (budgetReq, hdr, decision.effort, false, false)
        }
        if decision.applyEffort, let stickyKey {
            stickyEffortStore.store(
                key: stickyKey, effort: decision.effort, templateEffort: decision.effort, budgetOnly: false,
                autoTemperature: samplingBucket?.temperature, autoTopP: samplingBucket?.topP
            )
        }
        let routedReq = (decision.applyEffort || samplingBucket != nil)
            ? req.withResolvedReasoningEffort(
                decision.effort, budgetOnly: !decision.applyEffort,
                autoTemperature: samplingBucket?.temperature, autoTopP: samplingBucket?.topP
            )
            : req
        return (routedReq, decision.headerValue, decision.effort, decision.applyEffort, decision.applyEffort && decision.effort == "off")
    }

    private func stickyAutoEffortKey(
        for req: ChatCompletionRequest,
        trace: QWRequestTraceContext
    ) -> String? {
        let modelKey = (req.model ?? actor.getConfig().modelName)
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        var systemParts: [String] = []
        for msg in req.messages {
            let role = msg.role.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard role == "system" || role == "developer" else { break }
            let text = msg.extractTextContent()
            if !text.isEmpty { systemParts.append(text) }
        }
        let systemText = systemParts.joined(separator: "\n\n")
        let systemDigest = systemText.isEmpty ? "" : Self.shortDigest(systemText)
        if let sessionKey = req.effectiveSessionId ?? trace.sessionId ?? req.effectiveCacheSalt {
            return "session:\(sessionKey)|\(modelKey)|\(systemDigest)"
        }
        if req.effectiveCachePrompt,
           let firstUser = req.messages.first(where: {
               $0.role.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "user"
           })?.extractTextContent().trimmingCharacters(in: .whitespacesAndNewlines),
           !firstUser.isEmpty {
            return "prefix:\(Self.shortDigest(systemText + "\0" + firstUser))|\(modelKey)"
        }
        return nil
    }

    private func warmMountedVaultIncrementalIfPresent() async {
        let current = actor.mountedVaultSnapshot(refreshIncremental: false)
        guard !current.packs.isEmpty else { return }
        _ = actor.mountedVaultSnapshot(refreshIncremental: true)
    }

    func applyToolSchemaPruningIfOptedIn(
        _ req: ChatCompletionRequest,
        trace: QWRequestTraceContext
    ) async -> (request: ChatCompletionRequest, headerValue: String?, traceTag: String?) {
        let mode = req.effectiveToolSchemaPruneMode
        guard mode != .off,
              let tools = req.tools, tools.count >= 8,
              !req.isToolChoiceNone, req.forcedToolChoiceName == nil,
              actor.isDecisionSidecarLoaded(),
              let userTurn = Self.latestUserText(in: req.messages) else {
            return (req, nil, nil)
        }
        let candidates = Self.extractToolCandidates(from: tools)
        guard candidates.count >= 8 else { return (req, nil, nil) }
        let nonSystemCount = req.messages.filter {
            let r = $0.role.lowercased()
            return r != "system" && r != "developer"
        }.count
        let isTurnOneOrStateless = nonSystemCount <= 2 || !req.effectiveCachePrompt
        let sessionKey = req.effectiveSessionId ?? req.effectiveCacheSalt
        if mode == .sessionSticky && sessionKey == nil && req.effectiveCachePrompt {
            // Refuse unkeyed session_sticky pruning when caching is active so Turn 2 cannot bust PrefixCache.
            return (req, nil, nil)
        }
        let digest = Self.computeToolsDigest(candidates)
        let locked: [String]? = (mode == .sessionSticky)
            ? sessionKey.flatMap { stickyToolStore.lookup(sessionKey: $0, toolsDigest: digest) }
            : nil

        let res = await makeCognitiveRails().pruneToolSchemas(QWToolSchemaPruneInput(
            mode: mode, userTurn: userTurn, tools: candidates,
            isTurnOneOrStateless: isTurnOneOrStateless, lockedToolNames: locked
        ))
        if mode == .sessionSticky, let sk = sessionKey, locked == nil, res.applied {
            stickyToolStore.store(sessionKey: sk, toolsDigest: digest, keptToolNames: res.keptToolNames)
        }
        guard res.applied else { return (req, nil, nil) }

        let keptSet = Set(res.keptToolNames)
        let keptTools = tools.filter { Self.toolName(of: $0).map { keptSet.contains($0) } ?? false }
        let extSet = Set(res.lateExtensionToolNames)
        let extTools = extSet.isEmpty ? [] : tools.filter { Self.toolName(of: $0).map { extSet.contains($0) } ?? false }
        var nextMessages = req.messages
        if !extTools.isEmpty {
            nextMessages = Self.appendingToolExtension(extTools, to: nextMessages)
        }
        let adjusted = req.withBicameralToolAdjustments(
            tools: keptTools.isEmpty ? nil : keptTools,
            messages: extTools.isEmpty ? nil : nextMessages,
            lateExtensionTools: extTools.isEmpty ? nil : extTools
        )
        actor.recordBicameralToolsPruned(res.prunedCount)
        let hdr = "pruned=\(res.prunedCount);kept=\(keptTools.count);ext=\(extTools.count);mode=\(mode.rawValue)"
        let tag = extTools.isEmpty ? "prune:-\(res.prunedCount)" : "prune:-\(res.prunedCount)/+\(extTools.count)ext"
        logger.log(.info, "Decision tool-prune | \(trace.logTag) | \(hdr) | \(String(format: "%.1f", res.latencyMs))ms")
        return (adjusted, hdr, tag)
    }

    func runToolFirewallIfOptedIn(
        request: ChatCompletionRequest,
        toolCalls: [ToolCall]?,
        trace: QWRequestTraceContext
    ) async -> (toolCalls: [ToolCall]?, result: QWToolFirewallResult?, refusalText: String?, traceTag: String?) {
        let mode = request.effectiveToolFirewallMode
        guard mode != .off, let calls = toolCalls, !calls.isEmpty else {
            return (toolCalls, nil, nil, nil)
        }
        let userIntent = Self.latestUserText(in: request.messages) ?? ""
        let recentCtx = Self.extractTurnContextEvidence(from: request.messages, maxChars: 4000).text
        let summaries = calls.map {
            QWToolCallSummary(id: $0.id, name: $0.function.name, arguments: $0.function.arguments)
        }
        let fw = await makeCognitiveRails().evaluateToolFirewall(QWToolFirewallInput(
            userIntent: userIntent, recentContext: recentCtx, toolCalls: summaries
        ))
        actor.recordBicameralToolCheck(blocked: fw.decision == .block)
        logger.log(
            .info,
            "Decision tool-firewall | \(trace.logTag) | mode=\(mode.rawValue) decision=\(fw.decision.rawValue) risk=\(String(format: "%.2f", fw.riskScore)) blocked=\(fw.blockedCount) | \(String(format: "%.1f", fw.latencyMs))ms"
        )
        let tag = "fw:\(fw.decision.rawValue)"
        guard mode == .strict, fw.blockedCount > 0 else {
            return (calls, fw, nil, tag)
        }
        var allowed: [ToolCall] = []
        var blockedReasons: [String] = []
        for (idx, call) in calls.enumerated() {
            let finding = idx < fw.findings.count ? fw.findings[idx] : nil
            if finding?.decision == .block {
                blockedReasons.append("\(call.function.name): \(finding?.reason ?? "blocked")")
            } else {
                allowed.append(call)
            }
        }
        if allowed.isEmpty {
            let refusal = "Tool call blocked by Qwegn semantic firewall (\(blockedReasons.joined(separator: "; ")))."
            return (nil, fw, refusal, "fw:blocked")
        }
        return (allowed, fw, nil, "fw:partial-block")
    }

    func runPostFlightGroundingAudit(
        request: ChatCompletionRequest,
        answerText: String?,
        trace: QWRequestTraceContext
    ) async -> (result: QWGroundingAuditResult?, traceTag: String?) {
        guard request.effectiveGroundingAuditMode == .postFlightNli,
              let answer = answerText, !answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              actor.isDecisionSidecarLoaded() else {
            return (nil, nil)
        }
        let result = await runBoundedAudit(timeoutNs: Self.postFlightAuditTimeoutNs) { [self] in
            await self.evaluateTwoTierGrounding(
                answerText: answer, explicitClaims: nil, messages: request.messages,
                explicitEvidence: nil, vaultQuery: nil, workspaceRoot: request.effectiveWorkspacePath,
                maxClaims: 8
            )
        }
        guard let result else {
            logger.log(.warn, "Decision grounding-audit timed out (>6s) | \(trace.logTag)")
            return (nil, "nli:timeout")
        }
        actor.recordBicameralAudit(flagged: result.flaggedCount > 0 || result.injectionCanaryTriggered)
        logger.log(
            .info,
            "Decision grounding-audit | \(trace.logTag) | status=\(result.status) tier=\(result.evidenceTier.rawValue) supported=\(result.supportedCount)/\(result.claims.count) | \(String(format: "%.1f", result.latencyMs))ms"
        )
        let tag = result.claims.isEmpty
            ? "nli:\(result.status)"
            : "nli:\(result.supportedCount)/\(result.claims.count)"
        return (result, tag)
    }

    func handleAuditClaimsRoute(
        connection: NWConnection,
        body: Data,
        trace: QWRequestTraceContext? = nil
    ) async {
        let startedAt = Date()
        do {
            let req = try QWServerRequestDecoder.decode(QWAuditClaimsHTTPRequest.self, from: body)
            let answer = (req.answerText ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let hasClaims = !(req.claims?.isEmpty ?? true)
            guard !answer.isEmpty || hasClaims else {
                let err = ServerErrorPayload(
                    message: "audit-claims requires non-empty 'answer_text' or 'claims'",
                    type: "invalid_request_error", code: 400
                )
                sendJsonResponse(connection, status: 400, object: err)
                return
            }
            let result = try await evaluateTwoTierGroundingThrowing(
                answerText: answer, explicitClaims: req.claims, messages: req.messages ?? [],
                explicitEvidence: req.evidence, vaultQuery: req.vaultQuery,
                workspaceRoot: req.workspaceRoot ?? req.workspacePath, maxClaims: req.maxClaims ?? 8
            )
            actor.recordBicameralAudit(flagged: result.flaggedCount > 0 || result.injectionCanaryTriggered)
            logger.logSimpleRequest(
                method: "POST", path: "/v1/cognitive/audit-claims", statusCode: 200,
                client: trace?.client, requestId: trace?.requestId, sessionId: trace?.sessionId,
                peerHost: trace?.peerHost,
                detail: "status=\(result.status) tier=\(result.evidenceTier.rawValue) claims=\(result.claims.count)",
                totalSec: Date().timeIntervalSince(startedAt)
            )
            sendJsonResponse(connection, status: 200, object: result)
        } catch let accessErr as QWMemoryWorkspaceAccessError {
            let err = ServerErrorPayload(message: accessErr.message, type: "invalid_request_error", code: 403)
            sendJsonResponse(connection, status: 403, object: err)
        } catch {
            let err = ServerErrorPayload(
                message: "Malformed audit-claims payload: \(error.localizedDescription)",
                type: "invalid_request_error", code: 400
            )
            sendJsonResponse(connection, status: 400, object: err)
        }
    }

    private func evaluateTwoTierGrounding(
        answerText: String,
        explicitClaims: [String]?,
        messages: [ChatMessage],
        explicitEvidence: String?,
        vaultQuery: String?,
        workspaceRoot: String?,
        maxClaims: Int
    ) async -> QWGroundingAuditResult {
        do {
            return try await evaluateTwoTierGroundingThrowing(
                answerText: answerText, explicitClaims: explicitClaims, messages: messages,
                explicitEvidence: explicitEvidence, vaultQuery: vaultQuery,
                workspaceRoot: workspaceRoot, maxClaims: maxClaims
            )
        } catch {
            return QWGroundingAuditResult(status: "no_evidence", evidenceTier: .none, reason: "vault_lookup_unavailable")
        }
    }

    private func evaluateTwoTierGroundingThrowing(
        answerText: String,
        explicitClaims: [String]?,
        messages: [ChatMessage],
        explicitEvidence: String?,
        vaultQuery: String?,
        workspaceRoot: String?,
        maxClaims: Int
    ) async throws -> QWGroundingAuditResult {
        let rails = makeCognitiveRails()
        let trimmedVaultQ = vaultQuery?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let trimmedExplicitEv = explicitEvidence?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if let rawWs = workspaceRoot?.trimmingCharacters(in: .whitespacesAndNewlines), !rawWs.isEmpty {
            _ = try actor.resolveValidatedMemoryRootURL(at: rawWs, overrideRoots: allowedWorkspaceRoots)
        }

        // Tier 1: Explicit vault_query OR mounted Cognitive Vault v2 (screened + workspace-contained).
        let hasMountedVault = !actor.mountedVaultSnapshot(refreshIncremental: false).packs.isEmpty
        if !trimmedVaultQ.isEmpty || (trimmedExplicitEv.isEmpty && hasMountedVault) {
            let queryStr = !trimmedVaultQ.isEmpty
                ? trimmedVaultQ
                : Self.buildVaultAuditQuery(messages: messages, answerText: answerText)
            if !queryStr.isEmpty {
                let outcome = try await actor.queryVaultV2(
                    query: queryStr, workspacePath: workspaceRoot, maxFiles: 6, maxTokens: 4096,
                    expandASTHops: 1, screen: true, includeCortexFiles: true, mode: .hybrid, rerank: true
                )
                let (vText, vSources) = Self.assembleVaultEvidence(from: outcome)
                if vText.count >= 120 {
                    return await rails.evaluateGroundingAudit(QWGroundingAuditInput(
                        answerText: answerText, explicitClaims: explicitClaims,
                        evidenceText: vText, evidenceTier: .vaultV2,
                        evidenceSources: vSources, maxClaims: maxClaims, checkInjectionCanary: true
                    ))
                }
            }
        }

        // Tier 2: Inline evidence or current turn context (tool outputs + user pasted docs <= 16K).
        if trimmedExplicitEv.count >= 120 {
            return await rails.evaluateGroundingAudit(QWGroundingAuditInput(
                answerText: answerText, explicitClaims: explicitClaims,
                evidenceText: trimmedExplicitEv, evidenceTier: .turnContext,
                evidenceSources: ["inline_evidence"], maxClaims: maxClaims, checkInjectionCanary: true
            ))
        }
        let ctx = Self.extractTurnContextEvidence(from: messages, maxChars: 16_000)
        if ctx.text.count >= 120 {
            return await rails.evaluateGroundingAudit(QWGroundingAuditInput(
                answerText: answerText, explicitClaims: explicitClaims,
                evidenceText: ctx.text, evidenceTier: .turnContext,
                evidenceSources: ctx.sources, maxClaims: maxClaims, checkInjectionCanary: true
            ))
        }

        // Tier 3: Honest skip when no verifiable evidence is available.
        return QWGroundingAuditResult(
            status: "no_evidence", evidenceTier: .none, reason: "no_vault_or_turn_evidence"
        )
    }

    private func runBoundedAudit<T: Sendable>(
        timeoutNs: UInt64,
        _ work: @escaping @Sendable () async -> T
    ) async -> T? {
        let gate = QWAuditTimeoutGate()
        return await withCheckedContinuation { cont in
            let workTask = Task {
                let value = await work()
                if gate.claim() { cont.resume(returning: value) }
            }
            Task {
                try? await Task.sleep(nanoseconds: timeoutNs)
                if gate.claim() {
                    workTask.cancel()
                    cont.resume(returning: nil)
                }
            }
        }
    }

    static func formatGroundingAuditHeader(_ audit: QWGroundingAuditResult) -> String {
        "status=\(audit.status);tier=\(audit.evidenceTier.rawValue);supported=\(audit.supportedCount);flagged=\(audit.flaggedCount)"
    }

    static func formatToolFirewallHeader(_ fw: QWToolFirewallResult) -> String {
        "decision=\(fw.decision.rawValue);risk=\(String(format: "%.2f", fw.riskScore));blocked=\(fw.blockedCount)"
    }

    static func latestUserText(in messages: [ChatMessage]) -> String? {
        guard let msg = messages.last(where: { $0.role.lowercased() == "user" }) else { return nil }
        let text = msg.extractTextContent().trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? nil : text
    }

    private static func buildVaultAuditQuery(messages: [ChatMessage], answerText: String) -> String {
        let userPart = latestUserText(in: messages).map { String($0.prefix(320)) } ?? ""
        let ansPart = String(answerText.prefix(320))
        return "\(userPart)\n\(ansPart)".trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func assembleVaultEvidence(from outcome: QWVaultV2RecallOutcome) -> (text: String, sources: [String]) {
        var chunks: [String] = []
        var sources: [String] = []
        for span in outcome.evidenceSpans {
            sources.append(span.citation)
            chunks.append("Source: \(span.citation)\n\(span.text)")
        }
        for slice in outcome.astSlices {
            let pfx = slice.packName.map { "\($0):" } ?? ""
            let cite = "\(pfx)\(slice.relativePath)#L\(slice.startLine)-L\(slice.endLine)"
            sources.append(cite)
            chunks.append("Declaration (\(slice.kind) \(slice.symbol)) \(cite):\n\(slice.signaturePreview)")
        }
        return (chunks.joined(separator: "\n\n"), Array(sources.prefix(8)))
    }

    static func extractTurnContextEvidence(from messages: [ChatMessage], maxChars: Int) -> (text: String, sources: [String]) {
        var parts: [String] = []
        var sources: [String] = []
        var total = 0
        for (idx, msg) in messages.enumerated().reversed() {
            let role = msg.role.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard role == "tool" || role == "function" || role == "user" else { continue }
            let text = msg.extractTextContent().trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            let label = (role == "tool" || role == "function")
                ? "tool:\(msg.name ?? "output")#\(idx)"
                : "user#\(idx)"
            let remaining = maxChars - total
            guard remaining > 64 else { break }
            let chunk = "[\(label)]\n\(text.prefix(remaining))"
            parts.append(chunk)
            sources.append(label)
            total += chunk.count + 2
        }
        return (parts.reversed().joined(separator: "\n\n"), Array(sources.reversed().prefix(8)))
    }

    private static func toolName(of tool: QWJson) -> String? {
        let fn = tool.get("function")
        if case .string(let n) = fn.get("name"), !n.isEmpty { return n }
        if case .string(let n) = tool.get("name"), !n.isEmpty { return n }
        return nil
    }

    private static func extractToolCandidates(from tools: [QWJson]) -> [QWToolSchemaCandidate] {
        tools.compactMap { tool in
            guard let name = toolName(of: tool) else { return nil }
            let fn = tool.get("function")
            let desc: String = if case .string(let d) = fn.get("description") {
                d
            } else if case .string(let d) = tool.get("description") {
                d
            } else { "" }
            return QWToolSchemaCandidate(name: name, description: desc)
        }
    }

    private static func shortDigest(_ text: String) -> String {
        let digest = SHA256.hash(data: Data(text.utf8))
        return digest.prefix(12).map { String(format: "%02x", $0) }.joined()
    }

    private static func computeToolsDigest(_ candidates: [QWToolSchemaCandidate]) -> String {
        var hasher = SHA256()
        for c in candidates {
            hasher.update(data: Data("\(c.name):\(c.description.prefix(120))\n".utf8))
        }
        return hasher.finalize().prefix(12).map { String(format: "%02x", $0) }.joined()
    }

    private static func appendingToolExtension(_ extTools: [QWJson], to messages: [ChatMessage]) -> [ChatMessage] {
        guard let lastUserIdx = messages.lastIndex(where: { $0.role.lowercased() == "user" }) else {
            return messages
        }
        let encoded = extTools.map(\.tojson).joined(separator: "\n")
        let block = "\n\n<tool_extension>\nAdditional tools enabled for this turn:\n\(encoded)\n</tool_extension>"
        var out = messages
        let orig = out[lastUserIdx]
        let updatedContent: ChatMessageContent = if let parts = orig.content?.parts {
            ChatMessageContent(parts: parts + [.text(block)])
        } else {
            ChatMessageContent(string: orig.extractTextContent() + block)
        }
        out[lastUserIdx] = ChatMessage(
            role: orig.role, content: updatedContent,
            toolCalls: orig.toolCalls, toolCallId: orig.toolCallId, name: orig.name,
            reasoningContent: orig.reasoningContent
        )
        return out
    }
}
