// QWTrunkRuntimeSupport.swift — Shared trunk penalty-window, sampling, decision-logit, GPU-turn, and spec-summary helpers.
import Foundation
import QWCore
import QWDecision
import QWHead

enum QWTrunkRuntimeSupport {
    static let repetitionPenaltyWindow = 256

    static func recordGeneratedTokenForPenalty(
        _ token: Int,
        vocab: Int,
        window: Int = repetitionPenaltyWindow,
        recentGenerated: inout [Int],
        activeLoopTokens: inout [Int]
    ) {
        guard token >= 0, token < vocab else { return }
        let effectiveWindow = max(0, window)
        guard effectiveWindow > 0 else {
            recentGenerated.removeAll(keepingCapacity: true)
            activeLoopTokens.removeAll(keepingCapacity: true)
            return
        }
        if recentGenerated.capacity < effectiveWindow + 1 {
            recentGenerated.reserveCapacity(effectiveWindow + 1)
        }
        recentGenerated.append(token)
        if recentGenerated.count > effectiveWindow {
            let drop = recentGenerated.count - effectiveWindow
            let keep = recentGenerated.count - drop
            recentGenerated.withUnsafeMutableBufferPointer { buf in
                if let base = buf.baseAddress, keep > 0 {
                    memmove(base, base.advanced(by: drop), keep * MemoryLayout<Int>.stride)
                }
            }
            recentGenerated.removeLast(drop)
        }
        QWSampler.loopRepetitionTokens(in: recentGenerated, into: &activeLoopTokens)
    }

    static func sampleToken(
        sampler: QWSampler,
        logitsRow: UnsafeBufferPointer<Float>,
        penaltyHistory: [Int],
        constraint: (any QWTokenConstraint)?,
        allowedScratch: inout [Int]
    ) throws -> Int {
        if let constraint, try constraint.writeAllowedTokens(into: &allowedScratch) {
            return try allowedScratch.withUnsafeBufferPointer { buf in
                try sampler.constrainedToken(logits: logitsRow, allowed: buf, repetitionHistory: penaltyHistory)
            }
        }
        if sampler.config.isGreedy {
            return try sampler.penalisedGreedyToken(logits: logitsRow, repetitionHistory: penaltyHistory)
        }
        return try sampler.sample(logits: logitsRow, repetitionHistory: penaltyHistory).token
    }

    static func extractDecisionSlotOutput(
        logitsRow: UnsafePointer<Float>,
        vocab: Int,
        candidateTokenIds: [Int]
    ) -> QWDecisionSlotOutput {
        if !candidateTokenIds.isEmpty {
            var sparse: [Int: Float] = [:]
            sparse.reserveCapacity(candidateTokenIds.count)
            for tid in candidateTokenIds where tid >= 0 && tid < vocab {
                sparse[tid] = logitsRow[tid]
            }
            return QWDecisionSlotOutput(tokenLogits: sparse)
        }
        let full = vocab > 0 ? Array(UnsafeBufferPointer(start: logitsRow, count: vocab)) : []
        return QWDecisionSlotOutput(fullLogits: full)
    }

    @inline(__always)
    static func withGPUTurn<T>(
        arbitrator: QWGPUTurnArbitrator?,
        _ body: () throws -> T
    ) rethrows -> T {
        guard let arbitrator else { return try body() }
        return try arbitrator.withPrimaryStepSync(body)
    }

    static func formatSpeculativeSummary(
        label: String,
        accepted: Int,
        proposals: Int,
        stepTokenCounts: [Int]
    ) -> String? {
        guard proposals > 0 else { return nil }
        let rounds = max(1, stepTokenCounts.count)
        let totalTok = stepTokenCounts.reduce(0, +)
        return String(
            format: "%@=%d/%d, rounds=%d, mean=%.2f tok/rnd",
            label, accepted, proposals, rounds, Double(totalTok) / Double(rounds)
        )
    }

    static func formatRoundsSummary(stepTokenCounts: [Int]) -> String? {
        guard !stepTokenCounts.isEmpty else { return nil }
        let rounds = stepTokenCounts.count
        let totalTok = stepTokenCounts.reduce(0, +)
        return String(format: "rounds=%d, mean=%.2f tok/rnd", rounds, Double(totalTok) / Double(rounds))
    }

    static func recordGPUBusy(gpuSeconds: Double, wallSeconds: Double) {
        if gpuSeconds.isFinite, wallSeconds.isFinite, gpuSeconds > 0, wallSeconds > 0 {
            QWTelemetryRegistry.shared.record("gpu.busy_ratio", gpuSeconds / wallSeconds, provenance: .measured)
        }
    }

    /// Parses opt-in `QW_ECHO_LOGPROBS_WINDOWS` (`"start:len,start:len,..."`) into sorted,
    /// non-overlapping prediction-position ranges inside `0..<(promptCount - 1)`.
    /// Returns `nil` when unset so default `/v1/completions` `echo: true` behavior is unchanged.
    static func parseEchoLogprobWindows(
        raw: String? = ProcessInfo.processInfo.environment["QW_ECHO_LOGPROBS_WINDOWS"],
        promptCount: Int
    ) -> [Range<Int>]? {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return nil
        }
        let maxPred = max(0, promptCount - 1)
        guard maxPred > 0 else { return [] }
        var ranges: [Range<Int>] = []
        for token in raw.split(separator: ",") {
            let parts = token.split(separator: ":")
            guard parts.count == 2,
                  let start = Int(parts[0].trimmingCharacters(in: .whitespaces)),
                  let len = Int(parts[1].trimmingCharacters(in: .whitespaces)),
                  len > 0 else { continue }
            let lo = max(0, min(start, maxPred))
            let hi = max(lo, min(start + len, maxPred))
            if hi > lo { ranges.append(lo..<hi) }
        }
        guard !ranges.isEmpty else { return [] }
        ranges.sort { $0.lowerBound < $1.lowerBound }
        var merged: [Range<Int>] = []
        for r in ranges {
            if let last = merged.last, r.lowerBound <= last.upperBound {
                merged[merged.count - 1] = last.lowerBound..<max(last.upperBound, r.upperBound)
            } else {
                merged.append(r)
            }
        }
        return merged
    }

    /// Emits a structured JSON summary line to stderr for each windowed echo-PPL bucket.
    static func emitEchoPPLBucketSummary(start: Int, logprobs: ArraySlice<QWTokenLogprob>) {
        guard !logprobs.isEmpty else { return }
        var nllSum = 0.0
        for lp in logprobs {
            nllSum -= Double(lp.logprob)
        }
        let count = logprobs.count
        let meanNLL = nllSum / Double(count)
        let ppl = Foundation.exp(min(meanNLL, 80.0))
        let line = String(
            format: "[qw-echo-ppl] {\"start\":%d,\"end\":%d,\"count\":%d,\"mean_nll\":%.6f,\"ppl\":%.4f}\n",
            start, start + count, count, meanNLL, ppl
        )
        FileHandle.standardError.write(Data(line.utf8))
    }
}
