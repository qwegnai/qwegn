// QWHttpServer+ChatCompletions.swift — OpenAI POST /v1/chat/completions handler
// powered by QWSSESession and QWChatPolicyResolver.

import Foundation
import Network
import QWCore
import QWDecision
import QWEngine
import QWVision

extension QWHttpServer {

    func handleChatCompletions(
        connection: NWConnection,
        headers: [String: String] = [:],
        body: Data,
        trace: QWRequestTraceContext? = nil
    ) async throws {
        let baseTrace = trace ?? QWClientIdentity.makeTraceContext(
            method: "POST", route: "/v1/chat/completions", headers: headers, peerEndpoint: connection.endpoint
        )
        let req: ChatCompletionRequest
        do {
            var parsedReq = try QWServerRequestDecoder.decode(ChatCompletionRequest.self, from: body)
            parsedReq.httpHeaders = headers
            req = parsedReq
        } catch {
            logger.log(.warn, "HTTP POST \(baseTrace.route) malformed JSON | \(baseTrace.logTag): \(error.localizedDescription)")
            let err = ServerErrorPayload(
                message: "Malformed JSON payload: \(error.localizedDescription)",
                type: "invalid_request_error",
                code: 400
            )
            sendJsonResponse(connection, status: 400, object: err)
            return
        }

        if let n = req.n, n > 1 {
            let err = ServerErrorPayload(
                message: "n > 1 is not supported (got n=\(n))",
                type: "invalid_request_error",
                code: 400
            )
            sendJsonResponse(connection, status: 400, object: err)
            return
        }

        if req.continueFinalMessage == true && req.addGenerationPrompt == true {
            let err = ServerErrorPayload(
                message: "continue_final_message and add_generation_prompt cannot both be true",
                type: "invalid_request_error",
                code: 400
            )
            sendJsonResponse(connection, status: 400, object: err)
            return
        }

        do {
            try req.validateMetadata()
            _ = try QWStructuredOutput.grammar(for: req)
            try actor.validateRequestCapabilities(req)
        } catch {
            let err = ServerErrorPayload(message: "\(error)", type: "invalid_request_error", code: 400)
            sendJsonResponse(connection, status: 400, object: err)
            return
        }

        let rawReq = req
        let preFlight = await prepareBicameralPreFlight(rawReq, trace: baseTrace)
        let effectiveReq = preFlight.request

        let returnModelName = resolveReplyModelName(requested: effectiveReq.model, strictNotFound: false) ?? actor.getModelName()
        let reqId = effectiveReq.effectiveRequestId ?? "chatcmpl-\(UUID().uuidString.prefix(12))"
        let effectiveTrace = baseTrace.withRequestId(reqId)
        var resolvedHeaders = ["x-request-id: \(reqId)"]
        if let sid = effectiveReq.effectiveSessionId {
            resolvedHeaders.append("x-session-id: \(sid)")
        }
        resolvedHeaders.append(contentsOf: preFlight.extraHeaders)
        let extraHeaders = resolvedHeaders

        let serverConfig = actor.getConfig()
        let streamPolicy = QWChatPolicyResolver.resolveStreamPolicy(
            for: effectiveReq,
            defaultEnableThinking: serverConfig.enableThinking,
            defaultMaxTokens: serverConfig.maxTokens,
            modelMaxLength: serverConfig.modelMaxLength,
            supportsThinkingTags: actor.supportsThinkingTags()
        )
        let shouldStop = generationShouldStop(for: connection)

        if effectiveReq.isStreaming {
            let session = makeSSESession(for: connection, format: .sse, extraHeaders: extraHeaders)
            defer { session.stopAll() }
            @Sendable func sendChunk(_ chunk: ChatCompletionChunk) {
                session.sendSSEDataFrame(chunk)
            }

            let streamParser = QWChatStreamParser(
                startsInReasoning: streamPolicy.shouldThink && actor.prefillsThinkingOpenTag(),
                allowToolCalls: streamPolicy.allowToolCalls,
                allowReasoningTags: streamPolicy.allowReasoningTags,
                allowInk2Markers: actor.isInkling2Template() && (!streamPolicy.isJsonResponseFormat || streamPolicy.shouldThink),
                allowChannelProtocol: actor.isChannelProtocol() && (!streamPolicy.isJsonResponseFormat || streamPolicy.shouldThink),
                toolEnvelopes: actor.activeToolEnvelopes(),
                thinkTags: actor.activeThinkTags()
            )

            final class StreamLogprobBox: @unchecked Sendable {
                private let lock = NSLock()
                private var pending: [ChatLogprobTokenEntry] = []
                func append(_ entry: ChatLogprobTokenEntry) {
                    lock.withLock { pending.append(entry) }
                }
                func drain() -> ChoiceLogprobs? {
                    lock.withLock {
                        guard !pending.isEmpty else { return nil }
                        let out = ChoiceLogprobs(content: pending)
                        pending.removeAll(keepingCapacity: true)
                        return out
                    }
                }
            }
            let lpBox = StreamLogprobBox()

            let result: ChatCompletionExecutionResult
            do {
                result = try await actor.handleChatCompletion(
                    request: effectiveReq,
                    trace: effectiveTrace,
                    onStreamReady: { [weak self] in
                        guard let self else { return }
                        let readyPolicy = QWChatPolicyResolver.resolveStreamPolicy(
                            for: effectiveReq,
                            defaultEnableThinking: serverConfig.enableThinking,
                            defaultMaxTokens: serverConfig.maxTokens,
                            modelMaxLength: serverConfig.modelMaxLength,
                            supportsThinkingTags: self.actor.supportsThinkingTags()
                        )
                        streamParser.setStartsInReasoning(
                            readyPolicy.shouldThink && self.actor.prefillsThinkingOpenTag(),
                            allowReasoningTags: readyPolicy.allowReasoningTags,
                            allowInk2Markers: self.actor.isInkling2Template() && (!readyPolicy.isJsonResponseFormat || readyPolicy.shouldThink),
                            allowChannelProtocol: self.actor.isChannelProtocol() && (!readyPolicy.isJsonResponseFormat || readyPolicy.shouldThink),
                            toolEnvelopes: self.actor.activeToolEnvelopes(),
                            thinkTags: self.actor.activeThinkTags()
                        )
                        session.armDeferredBegin {
                            sendChunk(ChatCompletionChunk(id: reqId, model: returnModelName, role: "assistant"))
                        }
                    },
                    onToken: { tokenPiece in
                        session.ensureStartedAndStopKeepalive()
                        for delta in streamParser.feed(tokenPiece) {
                            let chunkLP = lpBox.drain()
                            switch delta {
                            case .reasoning(let text):
                                sendChunk(ChatCompletionChunk(
                                    id: reqId, model: returnModelName,
                                    reasoningContent: text, logprobs: chunkLP
                                ))
                            case .content(let text):
                                sendChunk(ChatCompletionChunk(
                                    id: reqId, model: returnModelName,
                                    content: text, logprobs: chunkLP
                                ))
                            }
                        }
                    },
                    onTokenLogprob: (effectiveReq.logprobs == true) ? { lp in
                        lpBox.append(lp)
                    } : nil,
                    shouldStop: shouldStop
                )
            } catch {
                if shouldStop() { return }
                if session.cancelPreStartIfUnstarted() {
                    sendChatError(connection, error: error, path: effectiveTrace.route, trace: effectiveTrace)
                    return
                }
                logger.log(.error, "HTTP POST \(effectiveTrace.route) (stream) failed | \(effectiveTrace.logTag): \(error)")
                session.finishWithOpenAIError(error)
                return
            }

            guard !shouldStop() else { return }
            session.ensureStartedAndStopKeepalive()
            for delta in streamParser.finish() {
                let chunkLP = lpBox.drain()
                switch delta {
                case .reasoning(let text):
                    sendChunk(ChatCompletionChunk(
                        id: reqId, model: returnModelName,
                        reasoningContent: text, logprobs: chunkLP
                    ))
                case .content(let text):
                    sendChunk(ChatCompletionChunk(
                        id: reqId, model: returnModelName,
                        content: text, logprobs: chunkLP
                    ))
                }
            }
            if let remainingLP = lpBox.drain() {
                sendChunk(ChatCompletionChunk(id: reqId, model: returnModelName, logprobs: remainingLP))
            }

            let parsed = streamParser.result(
                tools: streamPolicy.allowToolCalls ? effectiveReq.allActiveTools : nil,
                truncated: result.truncated
            )
            let cappedCalls = QWChatPolicyResolver.capToolCalls(
                parsed.toolCalls,
                parallelToolCalls: effectiveReq.parallelToolCalls
            )
            var traceTags = preFlight.traceTags
            let fwOutcome = await runToolFirewallIfOptedIn(
                request: effectiveReq, toolCalls: cappedCalls, trace: effectiveTrace
            )
            if let fwTag = fwOutcome.traceTag { traceTags.append(fwTag) }
            if let fwRes = fwOutcome.result {
                session.sendSSENamedEvent(event: "qwegn.tool_firewall", object: fwRes)
            }
            var finalFinishReason = parsed.finishReason
            if let refusal = fwOutcome.refusalText {
                sendChunk(ChatCompletionChunk(id: reqId, model: returnModelName, content: refusal))
                finalFinishReason = "stop"
            } else if let toolCalls = fwOutcome.toolCalls {
                for (idx, call) in toolCalls.enumerated() {
                    let fn = ToolCallChunk.FunctionChunk(name: call.function.name, arguments: call.function.arguments)
                    let callChunk = ToolCallChunk(index: idx, id: call.id, type: "function", function: fn)
                    sendChunk(ChatCompletionChunk(id: reqId, model: returnModelName, toolCall: callChunk))
                }
            }
            let auditOutcome = await runPostFlightGroundingAudit(
                request: effectiveReq, answerText: parsed.content, trace: effectiveTrace
            )
            if let auditTag = auditOutcome.traceTag { traceTags.append(auditTag) }
            if let auditRes = auditOutcome.result {
                session.sendSSENamedEvent(event: "qwegn.grounding_audit", object: auditRes)
            }
            if !traceTags.isEmpty {
                QWRequestRecordStore.shared.annotateBicameralTrace(id: reqId, trace: traceTags.joined(separator: " | "))
            }

            let usage = ChatCompletionResponse.Usage(
                promptTokens: result.promptTokens,
                completionTokens: result.completionTokens,
                totalTokens: result.promptTokens + result.completionTokens,
                cachedTokens: result.cachedTokens,
                reasoningTokens: result.reasoningTokens
            )
            sendChunk(ChatCompletionChunk(id: reqId, model: returnModelName, finishReason: finalFinishReason, usage: usage))
            session.finish(doneMarker: true)
        } else {
            let result: ChatCompletionExecutionResult
            do {
                result = try await actor.handleChatCompletion(
                    request: effectiveReq, trace: effectiveTrace, onToken: nil, shouldStop: shouldStop
                )
            } catch {
                if shouldStop() { return }
                sendChatError(connection, error: error, path: effectiveTrace.route, trace: effectiveTrace)
                return
            }
            guard !shouldStop() else { return }
            let parsed = QWToolCallParser.parse(
                text: result.content,
                tools: effectiveReq.allActiveTools,
                startsInThinking: result.startsInThinking,
                truncated: result.truncated,
                allowToolCalls: streamPolicy.allowToolCalls,
                allowReasoningTags: !streamPolicy.isJsonResponseFormat || result.startsInThinking,
                allowInk2Markers: actor.isInkling2Template() && (!streamPolicy.isJsonResponseFormat || result.startsInThinking),
                allowChannelProtocol: actor.isChannelProtocol() && (!streamPolicy.isJsonResponseFormat || result.startsInThinking),
                toolEnvelopes: actor.activeToolEnvelopes(),
                thinkTags: actor.activeThinkTags()
            )
            let cappedCalls = QWChatPolicyResolver.capToolCalls(
                parsed.toolCalls,
                parallelToolCalls: effectiveReq.parallelToolCalls
            )
            var traceTags = preFlight.traceTags
            var responseHeaders = extraHeaders
            let fwOutcome = await runToolFirewallIfOptedIn(
                request: effectiveReq, toolCalls: cappedCalls, trace: effectiveTrace
            )
            if let fwTag = fwOutcome.traceTag { traceTags.append(fwTag) }
            if let fwRes = fwOutcome.result {
                responseHeaders.append("X-Qwegn-Tool-Firewall: \(Self.formatToolFirewallHeader(fwRes))")
            }
            let auditOutcome = await runPostFlightGroundingAudit(
                request: effectiveReq, answerText: parsed.content, trace: effectiveTrace
            )
            if let auditTag = auditOutcome.traceTag { traceTags.append(auditTag) }
            if let auditRes = auditOutcome.result {
                responseHeaders.append("X-Qwegn-Grounding-Audit: \(Self.formatGroundingAuditHeader(auditRes))")
            }
            if !traceTags.isEmpty {
                QWRequestRecordStore.shared.annotateBicameralTrace(id: reqId, trace: traceTags.joined(separator: " | "))
            }
            let finalCalls = fwOutcome.toolCalls
            let finalContent = fwOutcome.refusalText ?? parsed.content ?? (finalCalls == nil ? "" : nil)
            let finalFinish = fwOutcome.refusalText != nil ? "stop" : parsed.finishReason
            let resp = ChatCompletionResponse(
                id: reqId,
                model: returnModelName,
                content: finalContent,
                toolCalls: finalCalls,
                reasoningContent: parsed.reasoningContent,
                logprobs: result.logprobs.map { ChoiceLogprobs(content: $0) },
                promptTokens: result.promptTokens,
                completionTokens: result.completionTokens,
                cachedTokens: result.cachedTokens,
                reasoningTokens: result.reasoningTokens,
                finishReason: finalFinish,
                xQwegnGroundingAudit: auditOutcome.result,
                xQwegnToolFirewall: fwOutcome.result
            )
            sendJsonResponse(connection, status: 200, object: resp, extraHeaders: responseHeaders)
        }
    }

    func sendChatError(
        _ connection: NWConnection,
        error: any Error,
        path: String,
        trace: QWRequestTraceContext? = nil
    ) {
        let tag = trace.map { " | \($0.logTag)" } ?? ""
        if let ctxErr = error as? QWServerContextLengthError {
            logger.log(.warn, "HTTP POST \(path) context length exceeded\(tag): \(ctxErr.description)")
            sendOpenAIError(connection, status: 400, message: ctxErr.description,
                            type: "invalid_request_error", code: "context_length_exceeded")
        } else if let visErr = error as? QWVisionError,
                  case .insufficientMemoryForOnDemandVision = visErr {
            logger.log(.warn, "HTTP POST \(path) insufficient memory for on-demand vision\(tag): \(visErr)")
            sendOpenAIError(connection, status: 507, message: "\(visErr)",
                            type: "insufficient_storage", code: "insufficient_memory_for_vision")
        } else if let mmErr = error as? QWMultimodalError {
            logger.log(.warn, "HTTP POST \(path) bad multimodal request\(tag): \(mmErr)")
            sendOpenAIError(connection, status: 400, message: "\(mmErr)", type: "invalid_request_error")
        } else if let swapErr = error as? QWModelSwapRefusedError {
            logger.log(.warn, "HTTP POST \(path) model swap refused\(tag): \(swapErr.description)")
            sendOpenAIError(connection, status: 409, message: swapErr.description,
                            type: "conflict_error", code: swapErr.errorCode)
        } else if error is QWJSONSchemaError || error is QWMetadataValidationError || error is QWChatTemplateError {
            logger.log(.warn, "HTTP POST \(path) invalid request\(tag): \(error)")
            sendOpenAIError(connection, status: 400, message: "\(error)", type: "invalid_request_error")
        } else {
            logger.log(.error, "HTTP POST \(path) failed\(tag): \(error)")
            sendOpenAIError(connection, status: 500, message: "\(error)", type: "server_error")
        }
    }
}
