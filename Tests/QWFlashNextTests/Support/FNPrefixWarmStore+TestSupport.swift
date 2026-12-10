// FNPrefixWarmStore+TestSupport.swift — Test-only single-hit lookup wrapper over orderedPrefixCandidates.

import Foundation
import QWAttn
import QWCore
@testable import QWEngine

extension FNPrefixWarmStore {
    func lookupWarmHit(
        exactName: String,
        history: [Int64],
        rawHistory: [Int64],
        kvMode: FNKVStorageMode,
        hasMTP: Bool,
        dflashMarker: String? = nil,
        allowExact: Bool
    ) -> QWTwoTierPrefixCache.WarmLookupHit<Data>? {
        if allowExact, !exactName.isEmpty, let exact = blob(name: exactName) {
            return QWTwoTierPrefixCache.WarmLookupHit(
                value: exact, matchedTokens: history.count, isUnsaltedSharedBase: false
            )
        }
        guard let best = orderedPrefixCandidates(
            history: history, rawHistory: rawHistory, kvMode: kvMode, hasMTP: hasMTP, dflashMarker: dflashMarker
        ).first else { return nil }
        touch(name: best.name)
        return best.hit
    }
}
