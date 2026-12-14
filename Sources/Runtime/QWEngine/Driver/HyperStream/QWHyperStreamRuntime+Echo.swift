// QWHyperStreamRuntime+Echo.swift — Prompt echo logprob and decision logit evaluation for HyperStream.
import Foundation
import Metal
import QWCore
import QWDecision
import QWHead

extension QWHyperStreamRuntime {
    /// Evaluates log-probabilities for prompt tokens `[1..<count]` in a single incremental pass.
    public func computeEchoPromptLogprobs(
        promptTokens: [Int],
        sampling: QWSamplerConfig,
        topLogprobsCount: Int,
        shouldStop: (@Sendable () -> Bool)? = nil
    ) throws -> [QWTokenLogprob] {
        guard promptTokens.count >= 2 else { return [] }
        return try batchScheduler.runExclusive {
            do {
                let activeCap = activeCapacity
                guard promptTokens.count < activeCap else {
                    throw FNGPUError.contextDoesNotFit(
                        requested: promptTokens.count + 1,
                        maxFitting: FNGPUDFlash.maxFittingContext(activeCapacity: activeCap)
                    )
                }
                wipeSessionState()
                defer {
                    wipeSessionState()
                    evictPrefillScratchIfNeeded()
                }
                if let windows = QWTrunkRuntimeSupport.parseEchoLogprobWindows(promptCount: promptTokens.count) {
                    return try computeWindowedEchoLogprobs(
                        promptTokens: promptTokens,
                        windows: windows,
                        sampling: sampling,
                        topLogprobsCount: topLogprobsCount,
                        shouldStop: shouldStop
                    )
                }
                var session = FNGPUSessionData(
                    history: [Int64(promptTokens[0])],
                    sampler: QWSampler(config: sampling),
                    useSpec: false,
                    collectLogprobs: true,
                    topLogprobsCount: max(0, min(20, topLogprobsCount)),
                    usePrefixCache: false
                )
                beginSession(&session, maxNew: 0)
                _ = try encodePrefillChunk(&session, chunk: 0..<1, runsHead: true)
                var out: [QWTokenLogprob] = []
                out.reserveCapacity(promptTokens.count - 1)
                recordTokenLogprob(&session, token: promptTokens[1], row: 0)
                if let lp = session.tokenLogprobs.last { out.append(lp) }
                for i in 1..<(promptTokens.count - 1) {
                    if shouldStop?() == true { break }
                    _ = try encodeDecodeToken(&session, token: promptTokens[i], position: i)
                    recordTokenLogprob(&session, token: promptTokens[i + 1], row: 0)
                    if let lp = session.tokenLogprobs.last { out.append(lp) }
                }
                return out
            } catch {
                recoverFromCommandQueueFault(error)
                throw error
            }
        }
    }

    private func computeWindowedEchoLogprobs(
        promptTokens: [Int],
        windows: [Range<Int>],
        sampling: QWSamplerConfig,
        topLogprobsCount: Int,
        shouldStop: (@Sendable () -> Bool)?
    ) throws -> [QWTokenLogprob] {
        let prefixTokens = promptTokens.map(Int64.init)
        var session = FNGPUSessionData(
            history: [],
            sampler: QWSampler(config: sampling),
            useSpec: false,
            collectLogprobs: true,
            topLogprobsCount: max(0, min(20, topLogprobsCount)),
            usePrefixCache: false
        )
        beginSession(&session, maxNew: 0)
        try preparePrefill(forTokenCount: promptTokens.count)
        var out: [QWTokenLogprob] = []
        out.reserveCapacity(windows.reduce(0) { $0 + $1.count })
        for window in windows {
            if shouldStop?() == true { break }
            if session.history.count < window.lowerBound {
                let startPos = session.history.count
                session.history.append(contentsOf: prefixTokens[startPos..<window.lowerBound])
                session.prefillPos = startPos
                session.prefillStepChunk = 0
                session.hasFirstToken = false
                _ = try encodePrefillChunk(&session, chunk: startPos..<window.lowerBound, runsHead: false)
            }
            let bucketStartOut = out.count
            for i in window {
                if shouldStop?() == true { break }
                if i == 0 {
                    session.history.append(prefixTokens[0])
                    _ = try encodePrefillChunk(&session, chunk: 0..<1, runsHead: true)
                } else {
                    _ = try encodeDecodeToken(&session, token: promptTokens[i], position: i)
                }
                recordTokenLogprob(&session, token: promptTokens[i + 1], row: 0)
                if let lp = session.tokenLogprobs.last { out.append(lp) }
            }
            session.prefillPos = session.history.count
            QWTrunkRuntimeSupport.emitEchoPPLBucketSummary(
                start: window.lowerBound, logprobs: out[bucketStartOut..<out.count]
            )
        }
        return out
    }

    /// Validates decision evaluation inputs and returns an early output when no GPU work is needed.
    static func prepareDecisionEvaluation(
        tokens: [Int],
        positions: [Int],
        candidateTokenIds: [Int],
        vocab: Int,
        activeCapacity: Int
    ) throws -> [QWDecisionSlotOutput]? {
        guard !tokens.isEmpty else {
            throw QWDecisionError.invalidQuestion("decision sequence must contain at least one token")
        }
        if positions.isEmpty { return [] }
        let maxTokensLimit = FNGPUDFlash.maxFittingContext(activeCapacity: activeCapacity)
        guard tokens.count <= maxTokensLimit else {
            throw QWDecisionError.contextOverflow(tokens: tokens.count, limit: maxTokensLimit)
        }
        for tok in tokens where tok < 0 || tok >= vocab {
            throw QWEngineDriverError.badToken(tok)
        }
        for pos in positions where pos < 0 || pos >= tokens.count {
            throw QWDecisionError.invalidQuestion("slot position \(pos) outside sequence 0..<\(tokens.count)")
        }
        if !candidateTokenIds.isEmpty,
           !candidateTokenIds.contains(where: { (0..<vocab).contains($0) }) {
            return positions.map { _ in QWDecisionSlotOutput(tokenLogits: [:]) }
        }
        return nil
    }

    /// Evaluates single-pass decision logits at `positions` inside `tokens` using an ephemeral session.
    public func evaluateDecisionLogits(
        tokens: [Int],
        positions: [Int],
        candidateTokenIds: [Int],
        visualSpans: [QWVisualSpan] = []
    ) throws -> [QWDecisionSlotOutput] {
        try batchScheduler.runExclusive {
            if let early = try Self.prepareDecisionEvaluation(
                tokens: tokens,
                positions: positions,
                candidateTokenIds: candidateTokenIds,
                vocab: vocab,
                activeCapacity: activeCapacity
            ) {
                return early
            }
            wipeSessionState()
            defer {
                wipeSessionState()
                evictPrefillScratchIfNeeded()
            }

            let sortedPositions = Array(Set(positions)).sorted()
            let prefixTokens = tokens.map(Int64.init)
            var session = FNGPUSessionData(
                history: [],
                sampler: QWSampler(config: .greedy),
                useSpec: false,
                collectLogprobs: false,
                visualSpans: visualSpans,
                usePrefixCache: false
            )
            beginSession(&session, maxNew: 0)
            try preparePrefill(forTokenCount: tokens.count)

            var capturedByPosition: [Int: QWDecisionSlotOutput] = [:]
            capturedByPosition.reserveCapacity(sortedPositions.count)

            for targetPos in sortedPositions {
                let targetEnd = targetPos + 1
                session.history.append(contentsOf: prefixTokens[session.history.count..<targetEnd])
                session.prefillStepChunk = 0
                var cur = session.prefillPos
                let chunkCap = dynamicPrefillChunkRows(forTotalTokens: targetEnd - cur)
                while cur < targetEnd {
                    let end = min(targetEnd, cur + chunkCap)
                    do {
                        _ = try encodePrefillChunk(
                            &session,
                            chunk: cur..<end,
                            runsHead: end == targetEnd
                        )
                    } catch {
                        recoverFromCommandQueueFault(error)
                        throw error
                    }
                    cur = end
                }
                let logitsPtr = arena.cpuPointer(of: head.logits).assumingMemoryBound(to: Float.self)
                let slotOut = withExtendedLifetime(arena) {
                    QWTrunkRuntimeSupport.extractDecisionSlotOutput(
                        logitsRow: logitsPtr,
                        vocab: vocab,
                        candidateTokenIds: candidateTokenIds
                    )
                }
                capturedByPosition[targetPos] = slotOut
            }
            return positions.map { capturedByPosition[$0] ?? QWDecisionSlotOutput() }
        }
    }
}
