// QWHttpServer+Anthropic.swift — Anthropic Messages API (/v1/messages and /v1/messages/count_tokens)
// using QWSSESession, QWChatPolicyResolver, and direct Swift request mapping.

import Foundation
import Network
import QWEngine
import QWVision

extension QWHttpServer {

    func handleMessagesCountTokens(
        connection: NWConnection,
        headers: [String: String] = [:],
        body: Data,
        trace: QWRequestTraceContext? = nil
    ) async throws {
        let effectiveTrace = trace ?? QWClientIdentity.makeTraceContext(
            method: "POST", route: "/v1/messages/count_tokens", headers: headers, peerEndpoint: connection.endpoint
        )
        guard let parsedReq = parseAnthropicRequest(
            connection: connection, headers: headers, body: body, requireMaxTokens: false, trace: effectiveTrace
        ) else {
            return
        }
        do {
            let count = try await actor.countChatPromptTokens(request: parsedReq.req)
            let payload: [String: Any] = ["input_tokens": count]
            let data = try JSONSerialization.data(withJSONObject: payload)
            sendRawData(connection, status: 200, contentType: "application/json", data: data)
        } catch {
            sendAnthropicCaughtError(connection, error: error, trace: effectiveTrace)
        }
    }

    func handleMessages(
        connection: NWConnection,
        headers: [String: String] = [:],
        body: Data,
        trace: QWRequestTraceContext? = nil
    ) async throws {
        let baseTrace = trace ?? QWClientIdentity.makeTraceContext(
            method: "POST", route: "/v1/messages", headers: headers, peerEndpoint: connection.endpoint
        )
        guard let parsedReq = parseAnthropicRequest(
            connection: connection, headers: headers, body: body, requireMaxTokens: true, trace: baseTrace
        ) else {
            return
        }
        let preFlight = await prepareBicameralPreFlight(parsedReq.req, trace: baseTrace)
        let req = preFlight.request
        let replyModel = parsedReq.replyModel
        let thinkingEnabled: Bool = if preFlight.disabledThinkingByAuto {
            false
        } else if preFlight.appliedAutoEffort {
            true
        } else {
            parsedReq.thinkingEnabled
        }

        let msgId = req.effectiveRequestId ?? ("msg_" + UUID().uuidString.replacingOccurrences(of: "-", with: ""))
        let effectiveTrace = baseTrace.withRequestId(msgId)
        var hdrs = ["x-request-id: \(msgId)"]
        if let sid = req.effectiveSessionId {
            hdrs.append("x-session-id: \(sid)")
        }
        hdrs.append(contentsOf: preFlight.extraHeaders)
        let extraHeaders = hdrs
        let serverConfig = actor.getConfig()
        let streamPolicy = QWChatPolicyResolver.resolveStreamPolicy(
            for: req,
            defaultEnableThinking: thinkingEnabled,
            defaultMaxTokens: serverConfig.maxTokens,
            modelMaxLength: serverConfig.modelMaxLength,
            supportsThinkingTags: actor.supportsThinkingTags()
        )
        let shouldStop = generationShouldStop(for: connection)

        if req.isStreaming {
            final class PromptTokenBox: @unchecked Sendable {
                private let lock = NSLock()
                private var inputTokens = 0
                var value: Int { lock.withLock { inputTokens } }
                func set(_ n: Int) { lock.withLock { inputTokens = max(0, n) } }
            }
            let promptTokenBox = PromptTokenBox()
            let session = makeSSESession(for: connection, format: .sse, extraHeaders: extraHeaders)
            defer { session.stopAll() }

            @Sendable func sendEvent(_ event: String, _ json: [String: Any]) {
                session.sendSSEJsonObject(event: event, fields: json)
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

            final class StreamBlockState: @unchecked Sendable {
                private let lock = NSLock()
                private var openBlockType: String? = nil
                private var openBlockIndex: Int = -1
                private var nextBlockIndex: Int = 0

                func takeCloseIndex() -> Int? {
                    lock.withLock {
                        guard openBlockType != nil else { return nil }
                        openBlockType = nil
                        return openBlockIndex
                    }
                }

                func ensureOpen(type: String) -> (closedPreviousIndex: Int?, openedIndex: Int?, activeIndex: Int) {
                    lock.withLock {
                        if openBlockType == type {
                            return (nil, nil, openBlockIndex)
                        }
                        let closed = openBlockType != nil ? openBlockIndex : nil
                        let idx = nextBlockIndex
                        nextBlockIndex += 1
                        openBlockIndex = idx
                        openBlockType = type
                        return (closed, idx, idx)
                    }
                }

                func allocateBlockIndex() -> Int {
                    lock.withLock {
                        let idx = nextBlockIndex
                        nextBlockIndex += 1
                        return idx
                    }
                }

                var hasOpenedAnyBlock: Bool {
                    lock.withLock { nextBlockIndex > 0 }
                }
            }
            let blockState = StreamBlockState()

            func closeCurrentBlockIfOpen() {
                if let closedIdx = blockState.takeCloseIndex() {
                    sendEvent("content_block_stop", ["type": "content_block_stop", "index": closedIdx])
                }
            }

            func emitDelta(_ delta: QWChatStreamParser.Delta) {
                switch delta {
                case .reasoning(let text):
                    guard thinkingEnabled, !text.isEmpty else { return }
                    let step = blockState.ensureOpen(type: "thinking")
                    if let closedIdx = step.closedPreviousIndex {
                        sendEvent("content_block_stop", ["type": "content_block_stop", "index": closedIdx])
                    }
                    if let newIdx = step.openedIndex {
                        sendEvent("content_block_start", [
                            "type": "content_block_start", "index": newIdx,
                            "content_block": ["type": "thinking", "thinking": "", "signature": ""] as [String: Any],
                        ])
                    }
                    sendEvent("content_block_delta", [
                        "type": "content_block_delta", "index": step.activeIndex,
                        "delta": ["type": "thinking_delta", "thinking": text] as [String: Any],
                    ])
                case .content(let text):
                    guard !text.isEmpty else { return }
                    let step = blockState.ensureOpen(type: "text")
                    if let closedIdx = step.closedPreviousIndex {
                        sendEvent("content_block_stop", ["type": "content_block_stop", "index": closedIdx])
                    }
                    if let newIdx = step.openedIndex {
                        sendEvent("content_block_start", [
                            "type": "content_block_start", "index": newIdx,
                            "content_block": ["type": "text", "text": ""] as [String: Any],
                        ])
                    }
                    sendEvent("content_block_delta", [
                        "type": "content_block_delta", "index": step.activeIndex,
                        "delta": ["type": "text_delta", "text": text] as [String: Any],
                    ])
                }
            }

            let result: ChatCompletionExecutionResult
            do {
                result = try await actor.handleChatCompletion(
                    request: req,
                    trace: effectiveTrace,
                    onStreamReady: { [weak self] in
                        guard let self else { return }
                        let readyPolicy = QWChatPolicyResolver.resolveStreamPolicy(
                            for: req,
                            defaultEnableThinking: thinkingEnabled,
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
                            sendEvent("message_start", [
                                "type": "message_start",
                                "message": [
                                    "id": msgId, "type": "message", "role": "assistant", "model": replyModel,
                                    "content": [Any](),
                                    "stop_reason": NSNull(), "stop_sequence": NSNull(),
                                    "usage": ["input_tokens": promptTokenBox.value, "output_tokens": 0],
                                ] as [String: Any],
                            ])
                            sendEvent("ping", ["type": "ping"])
                        }
                    },
                    onPromptTokensComputed: { count in
                        promptTokenBox.set(count)
                    },
                    onToken: { piece in
                        session.ensureStartedAndStopKeepalive()
                        for d in streamParser.feed(piece) { emitDelta(d) }
                    },
                    shouldStop: shouldStop
                )
            } catch {
                if shouldStop() { return }
                if session.cancelPreStartIfUnstarted() {
                    sendAnthropicCaughtError(connection, error: error, trace: effectiveTrace)
                    return
                }
                logger.log(.error, "HTTP POST \(effectiveTrace.route) (stream) failed | \(effectiveTrace.logTag): \(error)")
                session.finishWithNamedSSEError(
                    event: "error",
                    fields: ["type": "error", "error": ["type": "api_error", "message": "\(error)"]],
                    doneMarker: false
                )
                return
            }

            guard !shouldStop() else { return }
            session.ensureStartedAndStopKeepalive()
            for d in streamParser.finish() { emitDelta(d) }
            closeCurrentBlockIfOpen()

            let parsedResult = streamParser.result(
                tools: streamPolicy.allowToolCalls ? req.allActiveTools : nil,
                truncated: result.truncated
            )
            let cappedCalls = QWChatPolicyResolver.capToolCalls(
                parsedResult.toolCalls,
                parallelToolCalls: req.parallelToolCalls
            )
            var traceTags = preFlight.traceTags
            let fwOutcome = await runToolFirewallIfOptedIn(
                request: req, toolCalls: cappedCalls, trace: effectiveTrace
            )
            if let fwTag = fwOutcome.traceTag { traceTags.append(fwTag) }
            let effectiveCalls = fwOutcome.toolCalls

            if let refusal = fwOutcome.refusalText {
                let idx = blockState.allocateBlockIndex()
                sendEvent("content_block_start", [
                    "type": "content_block_start", "index": idx,
                    "content_block": ["type": "text", "text": ""] as [String: Any],
                ])
                sendEvent("content_block_delta", [
                    "type": "content_block_delta", "index": idx,
                    "delta": ["type": "text_delta", "text": refusal] as [String: Any],
                ])
                sendEvent("content_block_stop", ["type": "content_block_stop", "index": idx])
            } else if let calls = effectiveCalls {
                for call in calls {
                    let idx = blockState.allocateBlockIndex()
                    sendEvent("content_block_start", [
                        "type": "content_block_start", "index": idx,
                        "content_block": [
                            "type": "tool_use", "id": call.id, "name": call.function.name,
                            "input": [String: Any](),
                        ] as [String: Any],
                    ])
                    sendEvent("content_block_delta", [
                        "type": "content_block_delta", "index": idx,
                        "delta": ["type": "input_json_delta", "partial_json": call.function.arguments] as [String: Any],
                    ])
                    sendEvent("content_block_stop", ["type": "content_block_stop", "index": idx])
                }
            } else if !blockState.hasOpenedAnyBlock {
                sendEvent("content_block_start", [
                    "type": "content_block_start", "index": 0,
                    "content_block": ["type": "text", "text": ""] as [String: Any],
                ])
                sendEvent("content_block_stop", ["type": "content_block_stop", "index": 0])
            }
            if !traceTags.isEmpty {
                QWRequestRecordStore.shared.annotateBicameralTrace(id: msgId, trace: traceTags.joined(separator: " | "))
            }

            let (stopReason, stopSeq) = Self.resolveStopReason(
                matchedStop: result.matchedStopSequence,
                hasToolCalls: !(effectiveCalls?.isEmpty ?? true),
                truncated: result.truncated
            )
            let usageDict = Self.buildUsageDict(
                result: result, thinkingEnabled: thinkingEnabled, cachingRequested: req.effectiveCachePrompt
            )

            sendEvent("message_delta", [
                "type": "message_delta",
                "delta": ["stop_reason": stopReason, "stop_sequence": stopSeq],
                "usage": usageDict,
            ])
            sendEvent("message_stop", ["type": "message_stop"])
            session.finish(doneMarker: false)
        } else {
            let result: ChatCompletionExecutionResult
            do {
                result = try await actor.handleChatCompletion(
                    request: req, trace: effectiveTrace, onToken: nil, shouldStop: shouldStop
                )
            } catch {
                if shouldStop() { return }
                sendAnthropicCaughtError(connection, error: error, trace: effectiveTrace)
                return
            }
            guard !shouldStop() else { return }
            let parsedResult = QWToolCallParser.parse(
                text: result.content,
                tools: req.allActiveTools,
                startsInThinking: result.startsInThinking,
                truncated: result.truncated,
                allowToolCalls: streamPolicy.allowToolCalls,
                allowReasoningTags: streamPolicy.allowReasoningTags,
                allowInk2Markers: actor.isInkling2Template() && (!streamPolicy.isJsonResponseFormat || result.startsInThinking),
                allowChannelProtocol: actor.isChannelProtocol() && (!streamPolicy.isJsonResponseFormat || result.startsInThinking),
                toolEnvelopes: actor.activeToolEnvelopes(),
                thinkTags: actor.activeThinkTags()
            )
            let cappedCalls = QWChatPolicyResolver.capToolCalls(
                parsedResult.toolCalls,
                parallelToolCalls: req.parallelToolCalls
            )
            var traceTags = preFlight.traceTags
            var responseHeaders = extraHeaders
            let fwOutcome = await runToolFirewallIfOptedIn(
                request: req, toolCalls: cappedCalls, trace: effectiveTrace
            )
            if let fwTag = fwOutcome.traceTag { traceTags.append(fwTag) }
            if let fwRes = fwOutcome.result {
                responseHeaders.append("X-Qwegn-Tool-Firewall: \(Self.formatToolFirewallHeader(fwRes))")
            }
            if !traceTags.isEmpty {
                QWRequestRecordStore.shared.annotateBicameralTrace(id: msgId, trace: traceTags.joined(separator: " | "))
            }
            let effectiveCalls = fwOutcome.toolCalls

            var contentBlocks: [[String: Any]] = []
            if thinkingEnabled, let reasoning = parsedResult.reasoningContent, !reasoning.isEmpty {
                contentBlocks.append(["type": "thinking", "thinking": reasoning, "signature": ""])
            }
            if let refusal = fwOutcome.refusalText {
                contentBlocks.append(["type": "text", "text": refusal])
            } else if let text = parsedResult.content, !text.isEmpty {
                contentBlocks.append(["type": "text", "text": text])
            }
            if let calls = effectiveCalls {
                for call in calls {
                    let inputDict: [String: Any]
                    if let d = call.function.arguments.data(using: .utf8),
                       let obj = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] {
                        inputDict = obj
                    } else {
                        inputDict = [:]
                    }
                    contentBlocks.append([
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.function.name,
                        "input": inputDict,
                    ])
                }
            }
            if contentBlocks.isEmpty {
                contentBlocks.append(["type": "text", "text": ""])
            }

            let (stopReason, stopSeq) = Self.resolveStopReason(
                matchedStop: result.matchedStopSequence,
                hasToolCalls: !(effectiveCalls?.isEmpty ?? true),
                truncated: result.truncated
            )
            let usageDict = Self.buildUsageDict(
                result: result, thinkingEnabled: thinkingEnabled, cachingRequested: req.effectiveCachePrompt
            )

            let response: [String: Any] = [
                "id": msgId,
                "type": "message",
                "role": "assistant",
                "model": replyModel,
                "content": contentBlocks,
                "stop_reason": stopReason,
                "stop_sequence": stopSeq,
                "usage": usageDict,
            ]
            if let data = try? JSONSerialization.data(withJSONObject: response) {
                sendRawData(connection, status: 200, contentType: "application/json", data: data, extraHeaders: responseHeaders)
            } else {
                sendAnthropicError(connection, status: 500, type: "api_error",
                                   message: "the answer could not be encoded")
            }
        }
    }

    private static func resolveStopReason(
        matchedStop: String?,
        hasToolCalls: Bool,
        truncated: Bool
    ) -> (String, Any) {
        if let matchedStop {
            return ("stop_sequence", matchedStop)
        }
        if hasToolCalls && !truncated {
            return ("tool_use", NSNull())
        }
        if truncated {
            return ("max_tokens", NSNull())
        }
        return ("end_turn", NSNull())
    }

    private static func buildUsageDict(
        result: ChatCompletionExecutionResult,
        thinkingEnabled: Bool,
        cachingRequested: Bool = true
    ) -> [String: Any] {
        let createdTokens = (cachingRequested && result.cacheActive)
            ? max(0, result.promptTokens - result.cachedTokens)
            : 0
        var usage: [String: Any] = [
            "input_tokens": result.promptTokens,
            "output_tokens": result.completionTokens,
            "cache_read_input_tokens": result.cachedTokens,
            "cache_creation_input_tokens": createdTokens,
        ]
        if let rToks = result.reasoningTokens, (thinkingEnabled || rToks > 0) {
            usage["output_tokens_details"] = ["thinking_tokens": rToks]
        }
        return usage
    }

    /// The error shape the Messages API defines: the body says
    /// `type: error` and the reason is inside it.
    private func sendAnthropicError(_ connection: NWConnection, status: Int,
                                    type: String, message: String) {
        let payload: [String: Any] = [
            "type": "error",
            "error": ["type": type, "message": message],
        ]
        if let data = try? JSONSerialization.data(withJSONObject: payload) {
            sendRawData(connection, status: status, contentType: "application/json", data: data)
        } else {
            sendSimpleResponse(connection, status: status, body: message)
        }
    }

    private func sendAnthropicCaughtError(
        _ connection: NWConnection,
        error: any Error,
        trace: QWRequestTraceContext? = nil
    ) {
        let route = trace?.route ?? "/v1/messages"
        let tag = trace.map { " | \($0.logTag)" } ?? ""
        if let valErr = error as? AnthropicValidationError {
            logger.log(.warn, "HTTP POST \(route) invalid request\(tag): \(valErr.message)")
            sendAnthropicError(connection, status: valErr.status, type: valErr.type, message: valErr.message)
        } else if let ctxErr = error as? QWServerContextLengthError {
            logger.log(.warn, "HTTP POST \(route) context length exceeded\(tag): \(ctxErr.description)")
            sendAnthropicError(connection, status: 400, type: "invalid_request_error", message: ctxErr.description)
        } else if let swapErr = error as? QWModelSwapRefusedError {
            logger.log(.warn, "HTTP POST \(route) model swap refused\(tag): \(swapErr.description)")
            sendAnthropicError(connection, status: 409, type: swapErr.errorCode, message: swapErr.description)
        } else if let visErr = error as? QWVisionError,
                  case .insufficientMemoryForOnDemandVision = visErr {
            logger.log(.warn, "HTTP POST \(route) insufficient memory for on-demand vision\(tag): \(visErr)")
            sendAnthropicError(connection, status: 507, type: "insufficient_memory_for_vision", message: "\(visErr)")
        } else if error is QWMultimodalError || error is QWJSONSchemaError
                    || error is QWMetadataValidationError || error is QWChatTemplateError
                    || error is DecodingError {
            logger.log(.warn, "HTTP POST \(route) invalid request\(tag): \(error)")
            sendAnthropicError(connection, status: 400, type: "invalid_request_error", message: "\(error)")
        } else {
            logger.log(.error, "HTTP POST \(route) failed\(tag): \(error)")
            sendAnthropicError(connection, status: 500, type: "api_error", message: "\(error)")
        }
    }

    private func parseAnthropicRequest(
        connection: NWConnection,
        headers: [String: String],
        body: Data,
        requireMaxTokens: Bool,
        trace: QWRequestTraceContext? = nil
    ) -> (req: ChatCompletionRequest, replyModel: String, thinkingEnabled: Bool)? {
        let parsed: AnthropicMessagesRequest
        do {
            parsed = try QWServerRequestDecoder.decode(AnthropicMessagesRequest.self, from: body)
        } catch let decErr as DecodingError {
            let msg: String
            switch decErr {
            case .typeMismatch(_, let ctx) where ctx.codingPath.isEmpty,
                 .dataCorrupted(let ctx) where ctx.codingPath.isEmpty:
                msg = "request body must be a JSON object"
            case .typeMismatch(_, let ctx) where ctx.codingPath.first?.stringValue == "messages":
                msg = "messages: expected required field present"
            default:
                msg = "\(decErr)"
            }
            let tag = trace.map { " | \($0.logTag)" } ?? ""
            logger.log(.warn, "HTTP POST \(trace?.route ?? "/v1/messages") invalid JSON\(tag): \(msg)")
            sendAnthropicError(connection, status: 400, type: "invalid_request_error", message: msg)
            return nil
        } catch {
            let tag = trace.map { " | \($0.logTag)" } ?? ""
            logger.log(.warn, "HTTP POST \(trace?.route ?? "/v1/messages") invalid JSON\(tag)")
            sendAnthropicError(connection, status: 400, type: "invalid_request_error",
                               message: "request body must be a JSON object")
            return nil
        }

        let requested = (parsed.model ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let mapped: (request: ChatCompletionRequest, thinkingEnabled: Bool)
        do {
            // Check messages & max_tokens before model lookup to match Anthropic validation ordering.
            guard let msgs = parsed.messages, !msgs.isEmpty else {
                throw AnthropicValidationError(message: "messages: expected required field present")
            }
            if requireMaxTokens {
                guard let mt = QWSchemaMetadataCoercion.strictInt(parsed.maxTokens), mt > 0 else {
                    throw AnthropicValidationError(message: "max_tokens: expect integer greater than 0")
                }
            } else if let rawMT = parsed.maxTokens, rawMT != .null, rawMT != .undefined,
                      QWSchemaMetadataCoercion.strictInt(rawMT) == nil {
                throw AnthropicValidationError(message: "max_tokens: expect integer")
            }
            guard let replyModel = resolveReplyModelName(requested: requested, strictNotFound: true) else {
                throw AnthropicValidationError(
                    status: 404,
                    type: "not_found_error",
                    message: "model: model \"\(requested)\" not found"
                )
            }
            mapped = try parsed.toChatCompletionRequest(
                replyModel: replyModel,
                requireMaxTokens: requireMaxTokens,
                headers: headers,
                defaultReasoningEffort: actor.getConfig().reasoningEffort
            )
            try mapped.request.validateMetadata()
            try actor.validateRequestCapabilities(mapped.request)
            return (mapped.request, replyModel, mapped.thinkingEnabled)
        } catch {
            sendAnthropicCaughtError(connection, error: error, trace: trace)
            return nil
        }
    }
}
