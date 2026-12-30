// MTPVerification+WeightFree.swift — MoE-safe weight-free PLD (suffix-copy + periodic)
// draft selection without bigram recycler inflation on sparse Mixture-of-Experts trunks.

import Foundation
import QWCore
import QWMTP

extension QWEngineDriver {
    var isWeightFreeSpeculation: Bool {
        verifyWindow != nil && mtpDraftEncoder == nil && echoDrafter == nil
            && dflashDrafter == nil && dsparkDrafter == nil && dflyDrafter == nil
    }

    /// Selects zero-cost context drafts with MoE-safe match thresholds (`minMatch = 6`, zero recycler on MoE).
    internal static func selectWeightFreeDrafts(
        history: [Int],
        extraPending: Int?,
        previousToken: Int?,
        pending: Int,
        count: Int,
        isMoE: Bool,
        strategy: QWDraftStrategy,
        recycler: QWTokenRecycler
    ) -> [Int]? {
        guard count > 0 else { return nil }
        let minRepeats = isMoE ? 6 : 3
        if let pd = QWContextCopyDrafter.periodicDrafts(
            history: history, extraToken: extraPending,
            maxCount: count, minRepeats: minRepeats
        ), !pd.isEmpty {
            return Array(pd.prefix(count))
        }
        let minMatch = isMoE ? 6 : ((strategy == .ngram) ? 3 : 5)
        if let match = QWContextCopyDrafter.drafts(
            history: history, extraToken: extraPending,
            maxCount: count, minMatchLen: minMatch
        ), !match.tokens.isEmpty {
            let take = match.matchLen >= 6
                ? count
                : min(strategy == .ngram ? count : 2, match.tokens.count)
            var out = Array(match.tokens.prefix(max(1, take)))
            if !isMoE, strategy == .ngram, out.count < count {
                recycler.appendDrafts(
                    into: &out, maxCount: count,
                    previousToken: previousToken, pendingToken: pending,
                    maxUnigramFallbacks: 2
                )
            }
            return out
        }
        guard !isMoE, strategy == .ngram else { return nil }
        var recycled: [Int] = []
        recycled.reserveCapacity(count)
        recycler.appendDrafts(
            into: &recycled, maxCount: count,
            previousToken: previousToken, pendingToken: pending,
            maxUnigramFallbacks: 2
        )
        return recycled.isEmpty ? nil : Array(recycled.prefix(count))
    }

    func proposeWeightFreeDrafts(session: QWEngineSession, pending: Int, count: Int) -> [Int]? {
        let (extraPending, previousToken) = pendingHistoryContext(session: session, pending: pending)
        return Self.selectWeightFreeDrafts(
            history: session.tokenHistory,
            extraPending: extraPending,
            previousToken: previousToken,
            pending: pending,
            count: count,
            isMoE: geometry.numExperts > 0,
            strategy: .ngram,
            recycler: session.tokenRecycler
        )
    }
}
