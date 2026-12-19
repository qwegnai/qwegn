// QWSequenceFramingEngine+JsonEnvelope.swift — JSON-envelope framing, capability validation, and anti-bias schedules.
import Foundation
import QWCore
import QWToken

extension QWSequenceFramingEngine {
    public static func buildBatch(
        request: QWDecisionRequest,
        config: QWDecisionModelConfig,
        tokenizer: QWTokenizer,
        maxContextLength: Int,
        capabilities: QWDecisionCapabilities? = nil
    ) throws -> QWBuiltDecisionBatch {
        let caps = capabilities ?? config.capabilities(maxContextLength: maxContextLength, hasVision: true)
        try validateCapabilities(request: request, capabilities: caps)
        let budgetLimit = max(16, min(request.contextBudget ?? maxContextLength, maxContextLength))
        let stateRaw = request.state.rendered(style: request.stateStyle)
        let defaultReadout = QWScoreReadout(rawValue: config.defaultScoreReadout) ?? .mean
        switch config.framing {
        case .turnVerbalizer(let codesPerOption, _, let packSet, let maxSetSize, _, let sep, let lead, let chatML):
            let effectivePack: Bool = switch request.layout {
            case .accuracy: false
            case .coupled, .throughput: packSet
            case .auto, nil: packSet
            }
            if chatML {
                return try buildChatMLTurnVerbalizerBatch(
                    request: request, stateRaw: stateRaw, config: config, tokenizer: tokenizer,
                    budgetLimit: budgetLimit, scheme: codesPerOption, packSet: effectivePack,
                    maxSetSize: maxSetSize, assistantLead: lead, defaultReadout: defaultReadout
                )
            }
            return try buildTurnVerbalizerBatch(
                request: request, stateRaw: stateRaw, config: config, tokenizer: tokenizer,
                budgetLimit: budgetLimit, scheme: codesPerOption, packSet: effectivePack, separator: sep,
                defaultReadout: defaultReadout
            )
        case .optionMarkers(let layout, let markerTok, let bosTok, let maxLen, _, _):
            return try buildOptionMarkersBatch(
                request: request, stateRaw: stateRaw, config: config, tokenizer: tokenizer,
                budgetLimit: min(budgetLimit, maxLen), layout: layout, markerToken: markerTok,
                bosToken: bosTok, defaultReadout: defaultReadout
            )
        case .sequencePair(let maxLen):
            return try buildSequencePairBatch(
                request: request, stateRaw: stateRaw, config: config, tokenizer: tokenizer,
                budgetLimit: min(budgetLimit, maxLen), defaultReadout: defaultReadout
            )
        case .jsonEnvelope(
            let sysPrompt, let choiceLabels, let scoreLabels, let noulLabels, let noulOptions,
            let readoutId, let stateEndId, let maxIn, let maxQ, let maxCands, let defLayout
        ):
            return try buildJsonEnvelopeBatch(
                request: request, config: config, tokenizer: tokenizer, budgetLimit: budgetLimit,
                systemPrompt: sysPrompt, choiceLabels: choiceLabels, scoreLabels: scoreLabels,
                noulLabels: noulLabels, noulOptions: noulOptions, readoutTokenId: readoutId,
                stateEndTokenId: stateEndId, maxInputTokens: maxIn, maxQuestions: maxQ,
                maxCandidatesPerRead: maxCands, defaultLayout: defLayout, defaultReadout: defaultReadout
            )
        }
    }

    /// Validates request kinds, vision payloads, and option counts against model capabilities (`Law 15`).
    public static func validateCapabilities(
        request: QWDecisionRequest,
        capabilities: QWDecisionCapabilities
    ) throws {
        if !request.images.isEmpty && !capabilities.hasVision {
            throw QWDecisionError.unsupportedCapability(
                capability: "vision",
                supported: capabilities.supportedKinds
            )
        }
        for q in request.questions {
            if !capabilities.supportsKind(q.kind.rawValue) {
                throw QWDecisionError.unsupportedCapability(
                    capability: q.kind.rawValue,
                    supported: capabilities.supportedKinds
                )
            }
            if let limit = capabilities.maxOptionsByKind[q.kind.rawValue],
               !q.criteria.isEmpty, q.criteria.count > limit {
                throw QWDecisionError.invalidQuestion(
                    "\(q.name): \(q.criteria.count) options exceed model maximum (\(limit))"
                )
            }
        }
    }

    /// Deterministic cyclic/reversal option permutations neutralizing choice order bias (`AA-Symmetry`).
    public static func antiBiasPermutations(optionCount k: Int) -> [[Int]] {
        guard k >= 2 else { return [[0]] }
        let identity = Array(0..<k)
        if k == 2 {
            return [identity, [1, 0]]
        }
        if k <= 8 {
            let count = min(k, 4)
            let step = max(1, k / count)
            var perms: [[Int]] = []
            perms.reserveCapacity(count)
            for p in 0..<count {
                let shift = (p * step) % k
                perms.append((0..<k).map { ($0 + shift) % k })
            }
            return perms
        }
        return [identity, Array(identity.reversed())]
    }

    /// Python `json.dumps(..., ensure_ascii=False)` serializer matching upstream separators `(", ", ": ")`.
    internal static func renderPythonJSON(_ value: QWJson) -> String {
        switch value {
        case .undefined, .null:
            return "null"
        case .bool(let b):
            return b ? "true" : "false"
        case .int(let i):
            return String(i)
        case .double(let d):
            if d.isFinite {
                return value.tojson
            }
            return "null"
        case .string(let s):
            return QWJson.jsonQuote(s)
        case .array(let items):
            return "[" + items.map { renderPythonJSON($0) }.joined(separator: ", ") + "]"
        case .object(let pairs):
            let body = pairs.map { QWJson.jsonQuote($0.0) + ": " + renderPythonJSON($0.1) }.joined(separator: ", ")
            return "{" + body + "}"
        }
    }

    private struct JsonQuestionBlock {
        let questionIndex: Int
        let question: QWDecisionQuestion
        let suffixIds: [Int]
        let candidateGroups: [[Int]]
        let bindingKind: QWSlotBindingKind
    }

    internal static func buildJsonEnvelopeBatch(
        request: QWDecisionRequest,
        config: QWDecisionModelConfig,
        tokenizer: QWTokenizer,
        budgetLimit: Int,
        systemPrompt: String,
        choiceLabels: [String],
        scoreLabels: [String],
        noulLabels: [String],
        noulOptions: [String],
        readoutTokenId: Int,
        stateEndTokenId: Int?,
        maxInputTokens: Int,
        maxQuestions: Int,
        maxCandidatesPerRead: Int,
        defaultLayout: String,
        defaultReadout: QWScoreReadout
    ) throws -> QWBuiltDecisionBatch {
        let limit = max(16, min(budgetLimit, maxInputTokens))
        guard request.questions.count <= maxQuestions else {
            throw QWDecisionError.invalidQuestion(
                "request has \(request.questions.count) questions, exceeding max_questions=\(maxQuestions)"
            )
        }
        let effectiveSystem = request.systemPrompt ?? systemPrompt
        let prefixStr = "<|im_start|>system\n\(effectiveSystem)<|im_end|>\n<|im_start|>user\n"
        let assistantStr = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        let prefixIds = try cachedShortEncode(prefixStr, recognizeAddedTokens: true, tokenizer: tokenizer)
        let assistantIds = try cachedShortEncode(assistantStr, recognizeAddedTokens: true, tokenizer: tokenizer)

        var blocks: [JsonQuestionBlock] = []
        blocks.reserveCapacity(request.questions.count)
        for (qIdx, q) in request.questions.enumerated() {
            let expanded = try expandJsonEnvelopeQuestion(
                q: q, qIdx: qIdx, antiBias: request.antiBias,
                choiceLabels: choiceLabels, scoreLabels: scoreLabels,
                noulLabels: noulLabels, noulOptions: noulOptions,
                tokenizer: tokenizer, assistantIds: assistantIds,
                readoutTokenId: readoutTokenId, stateEndTokenId: stateEndTokenId
            )
            blocks.append(contentsOf: expanded)
        }

        let resolvedLayout = resolveJsonEnvelopeLayout(
            requested: request.layout,
            defaultLayout: defaultLayout,
            blockCount: blocks.count,
            hasStateSeparator: stateEndTokenId != nil
        )
        if resolvedLayout != .accuracy && stateEndTokenId == nil {
            throw QWDecisionError.invalidQuestion(
                "packed layout '\(resolvedLayout.rawValue)' requires state_end_token_id"
            )
        }

        let policy = request.truncation ?? .error
        let maxBlockLen = blocks.map(\.suffixIds.count).max() ?? 0
        let totalBlockLen = blocks.reduce(0) { $0 + $1.suffixIds.count }
        let reserveForQuestions = (resolvedLayout == .coupled) ? totalBlockLen : maxBlockLen
        let stateBudget = max(0, limit - prefixIds.count - (stateEndTokenId != nil ? 1 : 0) - reserveForQuestions)

        let (stateIds, truncatedTokens) = try encodeJsonState(
            state: request.state,
            prefixIds: prefixIds,
            stateEndTokenId: stateEndTokenId,
            readoutTokenId: readoutTokenId,
            stateBudget: stateBudget,
            totalLimit: limit,
            reserveForQuestions: reserveForQuestions,
            policy: policy,
            tokenizer: tokenizer
        )

        var sequences: [QWDecisionSequenceInput] = []
        var slots: [QWDecisionSlotTarget] = []
        var uniqueTokensSet = Set<Int>()
        var bindingsByQ: [[QWBoundSlot]] = Array(repeating: [], count: request.questions.count)
        var totalPromptTokens = 0

        switch resolvedLayout {
        case .accuracy:
            for blk in blocks {
                guard blk.candidateGroups.count <= maxCandidatesPerRead else {
                    throw QWDecisionError.invalidQuestion(
                        "\(blk.question.name): exceeds max_candidates_per_read=\(maxCandidatesPerRead)"
                    )
                }
                let seqIds = stateIds + blk.suffixIds
                guard seqIds.count <= limit else {
                    throw QWDecisionError.contextOverflow(tokens: seqIds.count, limit: limit)
                }
                let seqIdx = sequences.count
                sequences.append(QWDecisionSequenceInput(
                    tokenIds: seqIds,
                    topology: .bidirectionalEncoder(isolateMediaPrefix: false),
                    stateEndPosition: stateIds.count,
                    questionSpans: [stateIds.count..<seqIds.count],
                    chain: request.chain
                ))
                totalPromptTokens += seqIds.count
                let slotIdx = slots.count
                slots.append(QWDecisionSlotTarget(
                    sequenceIndex: seqIdx,
                    tokenPosition: seqIds.count - 1,
                    candidateTokenGroups: blk.candidateGroups
                ))
                for g in blk.candidateGroups { uniqueTokensSet.formUnion(g) }
                bindingsByQ[blk.questionIndex].append(
                    QWBoundSlot(slotIndex: slotIdx, questionIndex: blk.questionIndex, kind: blk.bindingKind)
                )
            }

        case .coupled:
            let totalCands = blocks.reduce(0) { $0 + $1.candidateGroups.count }
            guard blocks.count <= maxQuestions, totalCands <= maxCandidatesPerRead else {
                throw QWDecisionError.invalidQuestion(
                    "coupled state_sees_all_questions read exceeds model limits (questions=\(blocks.count)/\(maxQuestions), candidates=\(totalCands)/\(maxCandidatesPerRead))"
                )
            }
            let builtSeq = try packSharedStateWave(
                stateIds: stateIds, blocks: blocks, limit: limit,
                topology: .packedSet(maxSetSize: maxQuestions), chain: request.chain,
                seqIndex: 0, slots: &slots, uniqueTokensSet: &uniqueTokensSet, bindingsByQ: &bindingsByQ
            )
            sequences.append(builtSeq)
            totalPromptTokens += builtSeq.tokenIds.count

        case .throughput, .auto:
            var cursor = 0
            while cursor < blocks.count {
                var end = cursor
                var tokSum = stateIds.count
                var candSum = 0
                while end < blocks.count {
                    let b = blocks[end]
                    let nextToks = tokSum + b.suffixIds.count
                    let nextCands = candSum + b.candidateGroups.count
                    let nextQ = (end - cursor) + 1
                    if end > cursor && (nextToks > limit || nextCands > maxCandidatesPerRead || nextQ > maxQuestions) {
                        break
                    }
                    tokSum = nextToks
                    candSum = nextCands
                    end += 1
                }
                let wave = Array(blocks[cursor..<end])
                guard candSum <= maxCandidatesPerRead else {
                    throw QWDecisionError.invalidQuestion(
                        "\(wave[0].question.name): exceeds max_candidates_per_read=\(maxCandidatesPerRead)"
                    )
                }
                let seqIdx = sequences.count
                let builtSeq = try packSharedStateWave(
                    stateIds: stateIds, blocks: wave, limit: limit,
                    topology: .packedSharedStateIsolated(maxQuestions: maxQuestions),
                    chain: request.chain, seqIndex: seqIdx,
                    slots: &slots, uniqueTokensSet: &uniqueTokensSet, bindingsByQ: &bindingsByQ
                )
                sequences.append(builtSeq)
                totalPromptTokens += builtSeq.tokenIds.count
                cursor = end
            }
        }

        let emptyEscaped = QWPlainEscapedText(original: "", escaped: "", boundaryLo: [], boundaryHi: [])
        let boundQuestions = request.questions.enumerated().map { idx, q in
            QWBoundQuestion(
                questionIndex: idx,
                question: q,
                slotBindings: bindingsByQ[idx],
                stateTokenSpans: [],
                escapedState: emptyEscaped
            )
        }
        return QWBuiltDecisionBatch(
            request: QWDecisionBackendBatchRequest(
                sequences: sequences,
                slots: slots,
                uniqueCandidateTokenIds: uniqueTokensSet.sorted()
            ),
            questionBindings: boundQuestions,
            truncatedTokens: truncatedTokens,
            promptTokens: totalPromptTokens,
            defaultScoreReadout: defaultReadout,
            boxEdgesMode: config.boxEdgesMode,
            usesNumbersThousandthsGrid: false
        )
    }

    private static func resolveJsonEnvelopeLayout(
        requested: QWDecisionLayout?,
        defaultLayout: String,
        blockCount: Int,
        hasStateSeparator: Bool
    ) -> QWDecisionLayout {
        let eff = requested ?? .auto
        switch eff {
        case .accuracy: return .accuracy
        case .throughput: return hasStateSeparator ? .throughput : .accuracy
        case .coupled: return hasStateSeparator ? .coupled : .accuracy
        case .auto:
            guard hasStateSeparator else { return .accuracy }
            if blockCount > 1 { return .throughput }
            if defaultLayout == "state_sees_no_questions" { return .throughput }
            if defaultLayout == "state_sees_all_questions" { return .coupled }
            return .accuracy
        }
    }

    private static func expandJsonEnvelopeQuestion(
        q: QWDecisionQuestion,
        qIdx: Int,
        antiBias: Bool,
        choiceLabels: [String],
        scoreLabels: [String],
        noulLabels: [String],
        noulOptions: [String],
        tokenizer: QWTokenizer,
        assistantIds: [Int],
        readoutTokenId: Int,
        stateEndTokenId: Int?
    ) throws -> [JsonQuestionBlock] {
        switch q.kind {
        case .noul:
            let falseDesc = q.criteria.first(where: { $0.key.lowercased() == "false" || $0.key.lowercased() == "no" })?.description
                ?? "No, the condition does not hold."
            let trueDesc = q.criteria.first(where: { $0.key.lowercased() == "true" || $0.key.lowercased() == "yes" })?.description
                ?? "Yes, the condition holds."
            let labels = Array(noulLabels.prefix(2))
            let opts = Array(noulOptions.prefix(2))
            let descs = [falseDesc, trueDesc]
            let (suffixIds, groups) = try encodeQuestionSuffix(
                instructions: q.instructions, labels: labels, optionKeys: opts, descriptions: descs,
                tokenizer: tokenizer, assistantIds: assistantIds,
                readoutTokenId: readoutTokenId, stateEndTokenId: stateEndTokenId
            )
            return [JsonQuestionBlock(
                questionIndex: qIdx, question: q, suffixIds: suffixIds,
                candidateGroups: groups, bindingKind: .noul
            )]

        case .score:
            guard q.criteria.count >= 2 else {
                throw QWDecisionError.invalidQuestion("\(q.name): score criteria requires at least 2 ordered levels")
            }
            guard q.criteria.count <= scoreLabels.count else {
                throw QWDecisionError.invalidQuestion("\(q.name): at most \(scoreLabels.count) score levels supported")
            }
            let labels = Array(scoreLabels.prefix(q.criteria.count))
            let opts = (0..<q.criteria.count).map(String.init)
            let descs = q.criteria.map { $0.description ?? $0.key }
            let (suffixIds, groups) = try encodeQuestionSuffix(
                instructions: q.instructions, labels: labels, optionKeys: opts, descriptions: descs,
                tokenizer: tokenizer, assistantIds: assistantIds,
                readoutTokenId: readoutTokenId, stateEndTokenId: stateEndTokenId
            )
            return [JsonQuestionBlock(
                questionIndex: qIdx, question: q, suffixIds: suffixIds,
                candidateGroups: groups, bindingKind: .score(labels: q.criteria.map(\.key))
            )]

        case .choice:
            guard q.criteria.count >= 2 else {
                throw QWDecisionError.invalidQuestion("\(q.name): choice criteria requires at least 2 options")
            }
            guard q.criteria.count <= choiceLabels.count else {
                throw QWDecisionError.invalidQuestion("\(q.name): at most \(choiceLabels.count) choices supported")
            }
            let labels = Array(choiceLabels.prefix(q.criteria.count))
            let perms = antiBias ? antiBiasPermutations(optionCount: q.criteria.count) : [Array(0..<q.criteria.count)]
            var out: [JsonQuestionBlock] = []
            out.reserveCapacity(perms.count)
            for perm in perms {
                let opts = perm.map { q.criteria[$0].key }
                let descs = perm.map { q.criteria[$0].description ?? q.criteria[$0].key }
                let (suffixIds, groups) = try encodeQuestionSuffix(
                    instructions: q.instructions, labels: labels, optionKeys: opts, descriptions: descs,
                    tokenizer: tokenizer, assistantIds: assistantIds,
                    readoutTokenId: readoutTokenId, stateEndTokenId: stateEndTokenId
                )
                let bKind: QWSlotBindingKind = (perms.count > 1)
                    ? .permutedCategorical(labels: q.criteria.map(\.key), permutation: perm)
                    : .categorical(labels: q.criteria.map(\.key))
                out.append(JsonQuestionBlock(
                    questionIndex: qIdx, question: q, suffixIds: suffixIds,
                    candidateGroups: groups, bindingKind: bKind
                ))
            }
            return out

        default:
            throw QWDecisionError.unsupportedCapability(
                capability: q.kind.rawValue,
                supported: ["noul", "choice", "score"]
            )
        }
    }

    private static func encodeQuestionSuffix(
        instructions: String,
        labels: [String],
        optionKeys: [String],
        descriptions: [String],
        tokenizer: QWTokenizer,
        assistantIds: [Int],
        readoutTokenId: Int,
        stateEndTokenId: Int?
    ) throws -> (suffixIds: [Int], groups: [[Int]]) {
        var optValues: [QWJson] = []
        optValues.reserveCapacity(labels.count)
        for i in 0..<labels.count {
            optValues.append(.object([
                ("code", .string(labels[i])),
                ("label", .string(optionKeys[i])),
                ("meaning", .string(descriptions[i])),
            ]))
        }
        let qObj: QWJson = .object([
            ("question", .string(instructions)),
            ("options", .array(optValues)),
        ])
        let qJSON = renderPythonJSON(qObj)
        let suffixStr = ", " + String(qJSON.dropFirst())
        let bodyIds = try tokenizer.encode(suffixStr, addSpecialTokens: false, recognizeAddedTokens: false)
        if bodyIds.contains(readoutTokenId) {
            throw QWDecisionError.invalidQuestion("question text contains reserved readout token")
        }
        if let sep = stateEndTokenId, bodyIds.contains(sep) {
            throw QWDecisionError.invalidQuestion("question text contains reserved state separator token")
        }
        var groups: [[Int]] = []
        groups.reserveCapacity(labels.count)
        for code in labels {
            guard let tid = cachedSingleTokenId(forText: code, tokenizer: tokenizer) else {
                throw QWDecisionError.missingSingleTokenAlias(optionCount: labels.count)
            }
            groups.append([tid])
        }
        return (bodyIds + assistantIds + [readoutTokenId], groups)
    }

    private static func encodeJsonState(
        state: QWDecisionState,
        prefixIds: [Int],
        stateEndTokenId: Int?,
        readoutTokenId: Int,
        stateBudget: Int,
        totalLimit: Int,
        reserveForQuestions: Int,
        policy: QWTruncationPolicy,
        tokenizer: QWTokenizer
    ) throws -> (ids: [Int], truncatedTokens: Int) {
        var bodyIds: [Int]
        switch state {
        case .empty:
            bodyIds = try cachedJsonStateBodyIds(forText: "", tokenizer: tokenizer)
        case .text(let s):
            bodyIds = try cachedJsonStateBodyIds(forText: s, tokenizer: tokenizer)
        case .json(let data):
            guard let parsed = try? QWJson.parse(data) else {
                throw QWDecisionError.invalidQuestion("state payload is not valid JSON")
            }
            let fullObj = renderPythonJSON(.object([("state", parsed)]))
            let openState = String(fullObj.dropLast())
            bodyIds = try tokenizer.encode(openState, addSpecialTokens: false, recognizeAddedTokens: false)
        }
        var truncated = 0

        if bodyIds.count > stateBudget {
            let totalNeeded = prefixIds.count + bodyIds.count + (stateEndTokenId != nil ? 1 : 0) + reserveForQuestions
            if policy == .error {
                throw QWDecisionError.contextOverflow(tokens: totalNeeded, limit: totalLimit)
            }
            guard case .text(let origText) = state else {
                throw QWDecisionError.contextOverflow(tokens: totalNeeded, limit: totalLimit)
            }
            var target = max(1, stateBudget)
            var trimmedIds = bodyIds
            var dropped = 0
            for _ in 0..<4 {
                let (trimmedText, d) = try truncateTextBeforeJSON(
                    origText, policy: policy, targetTokens: target, tokenizer: tokenizer
                )
                dropped = d
                let trimmedObj = renderPythonJSON(.object([("state", .string(trimmedText))]))
                trimmedIds = try tokenizer.encode(String(trimmedObj.dropLast()), addSpecialTokens: false, recognizeAddedTokens: false)
                if trimmedIds.count <= stateBudget || target <= 1 { break }
                target = max(1, target - (trimmedIds.count - stateBudget) - 2)
            }
            truncated = dropped
            bodyIds = trimmedIds
        }
        if bodyIds.contains(readoutTokenId) || (stateEndTokenId.map { bodyIds.contains($0) } ?? false) {
            throw QWDecisionError.invalidQuestion("encoded state contains reserved readout or separator token")
        }
        var out = prefixIds + bodyIds
        if let sep = stateEndTokenId { out.append(sep) }
        return (out, truncated)
    }

    private static func truncateTextBeforeJSON(
        _ text: String,
        policy: QWTruncationPolicy,
        targetTokens: Int,
        tokenizer: QWTokenizer
    ) throws -> (String, Int) {
        let rawIds = try tokenizer.encode(text, addSpecialTokens: false, recognizeAddedTokens: false)
        let allowed = max(1, targetTokens - 8)
        guard rawIds.count > allowed else { return (text, 0) }
        let keptIds: [Int]
        switch policy {
        case .tail:
            keptIds = Array(rawIds.suffix(allowed))
        case .middle:
            let headN = allowed / 2
            let tailN = allowed - headN
            keptIds = Array(rawIds.prefix(headN)) + Array(rawIds.suffix(tailN))
        case .head, .autoState, .error:
            keptIds = Array(rawIds.prefix(allowed))
        }
        let decoded = try tokenizer.decode(keptIds)
        return (decoded, rawIds.count - keptIds.count)
    }

    private static func packSharedStateWave(
        stateIds: [Int],
        blocks: [JsonQuestionBlock],
        limit: Int,
        topology: QWDecisionModelConfig.AttentionTopology,
        chain: String,
        seqIndex: Int,
        slots: inout [QWDecisionSlotTarget],
        uniqueTokensSet: inout Set<Int>,
        bindingsByQ: inout [[QWBoundSlot]]
    ) throws -> QWDecisionSequenceInput {
        let stateLen = stateIds.count
        var allIds = stateIds
        var posIds = Array(0..<stateLen)
        var qSpans: [Range<Int>] = []
        qSpans.reserveCapacity(blocks.count)
        for blk in blocks {
            let start = allIds.count
            allIds.append(contentsOf: blk.suffixIds)
            let end = allIds.count
            posIds.append(contentsOf: stateLen..<(stateLen + blk.suffixIds.count))
            qSpans.append(start..<end)
            let slotIdx = slots.count
            slots.append(QWDecisionSlotTarget(
                sequenceIndex: seqIndex,
                tokenPosition: end - 1,
                candidateTokenGroups: blk.candidateGroups
            ))
            for g in blk.candidateGroups { uniqueTokensSet.formUnion(g) }
            bindingsByQ[blk.questionIndex].append(
                QWBoundSlot(slotIndex: slotIdx, questionIndex: blk.questionIndex, kind: blk.bindingKind)
            )
        }
        guard allIds.count <= limit else {
            throw QWDecisionError.contextOverflow(tokens: allIds.count, limit: limit)
        }
        return QWDecisionSequenceInput(
            tokenIds: allIds,
            topology: topology,
            stateEndPosition: stateLen,
            questionSpans: qSpans,
            chain: chain,
            positionIds: posIds
        )
    }
}
