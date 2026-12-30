// DriverBatchDecode+LSA.swift — Per-session LSA MZF-KV state management across
// B = 2..8 batched decode waves and single-slot transitions (all context lengths).

import Foundation
import Metal
import QWAlloc
import QWCore
import QWAttn

extension QWEngineDriver {
    func sharedBatchAttentionPartials(rows B: Int) throws -> (region: QWMRegion, rowBytes: Int)? {
        guard B >= 2 else { return nil }
        let rowBytes = sc.partials.length
        guard rowBytes > 0 else { return nil }
        if let shared = mtpSharedAttentionPartials, shared.length >= B * rowBytes {
            return (shared, rowBytes)
        }
        let maxTotal = QWBatchHeadScratch.maxBatchRows * rowBytes
        let buf: any MTLBuffer = try slotLock.withLock {
            if let existing = standardState?.sharedBatchAttnPartials, existing.length >= maxTotal {
                return existing
            }
            guard let created = hal.device.makeBuffer(length: maxTotal, options: .storageModeShared) else {
                throw QWEngineDriverError.state("failed to allocate batched attention partials")
            }
            hal.makeResident([created])
            standardState?.sharedBatchAttnPartials = created
            return created
        }
        return (QWMRegion(buffer: buf, base: 0, length: maxTotal), rowBytes)
    }

    /// Returns true when a session can join a multi-slot batched decode step.
    func isSlotEligibleForLSABatchedDecode(position: Int, remaining: Int) -> Bool {
        guard let lsa = lsaOperator else { return true }
        return position + max(1, remaining) <= lsa.maxContext
    }

    /// Selects up to `maxRows` batch-eligible active indices.
    func eligibleBatchSlotIndices(slots: [(position: Int, remaining: Int)], maxRows: Int) -> [Int] {
        QWBatchPartitionSelection.eligibleSlotIndices(count: slots.count, maxRows: maxRows) { idx in
            isSlotEligibleForLSABatchedDecode(position: slots[idx].position, remaining: slots[idx].remaining)
        }
    }

    /// Stashes any prior solo LSA owner and prepares isolated `lsaBatchState` per batch slot.
    func prepareLSASessionsForBatchStep(_ sessions: [QWEngineSession], extraRows: Int = 1) throws {
        guard let lsa = lsaOperator else { return }
        if let prev = lsa.stateOwner as? QWEngineSession {
            let prevCB = prev.lastCommitCB
            prevCB?.waitUntilCompleted()
            prev.lastCommitCB = nil
            if !prev.sessionFinished, prev.position > 0, prev.lsaBatchState == nil {
                if !syncCommitFailure(for: prev, cb: prevCB) {
                    prev.mlaIndexerStash = (lsa.captureIndexerState(position: prev.position, forceFull: true), prev.position)
                } else {
                    prev.mlaIndexerStash = nil
                }
            }
            lsa.stateOwner = nil
        }
        let added = max(1, extraRows)
        for sess in sessions {
            let neededPos = min(lsa.maxContext, sess.position + added)
            if let existing = sess.lsaBatchState {
                if neededPos <= existing.maxContext { continue }
                let saved = lsa.captureIndexerState(from: existing, position: sess.position)
                let newCap = min(lsa.maxContext, max(neededPos + 1024, existing.maxContext * 2))
                let grown = try lsa.makeSessionState(maxContext: newCap)
                guard lsa.restoreIndexerState(saved, into: grown, position: sess.position) else {
                    sess.stateFailed = true
                    throw QWEngineDriverError.state("failed to grow LSA batch session state")
                }
                sess.lsaBatchState = grown
                continue
            }
            let initCap = min(lsa.maxContext, max(4096, sess.kv.tokenCapacity + 1024, neededPos * 2))
            let created = try lsa.makeSessionState(maxContext: initCap)
            if sess.position > 0 {
                if let stash = sess.mlaIndexerStash, stash.position == sess.position {
                    let subData = (hcaOperator != nil || engramRuntime != nil)
                        ? (Self.unpackCompositeSparseState(stash.data)?.sub ?? stash.data)
                        : stash.data
                    guard lsa.restoreIndexerState(subData, into: created, position: stash.position) else {
                        sess.stateFailed = true
                        throw QWEngineDriverError.state("failed to restore LSA indexer stash into batch state")
                    }
                    if hcaOperator == nil && engramRuntime == nil { sess.mlaIndexerStash = nil }
                } else {
                    sess.stateFailed = true
                    throw QWEngineDriverError.state("LSA session state missing before batched decode")
                }
            }
            sess.lsaBatchState = created
        }
    }
}
