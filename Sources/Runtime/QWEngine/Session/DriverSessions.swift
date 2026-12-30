// DriverSessions.swift — QWEngineDriver DriverSessions family (split from QWEngineDriver.swift; same-module extension).
import Foundation
import Darwin
import Metal
import QWCore
import QWHAL
import QWHyperPLE
import QWAlloc
import QWGEMM
import QWNorm
import QWRope
import QWKV
import QWAttn
import QWGDN
import QWHead
import QWMTP
import QWQuant

extension QWEngineDriver {
    var denseVerifyMaxPairRows: Int {
        guard let lw = layersW.first else {
            return QWGemm.denseVerifySinglePassRows(caps: hal.caps, weight: nil)
        }
        let trunkWeight: QWWeightView
        if let gdn = lw.gdn {
            trunkWeight = gdn.inProj
        } else if let attn = lw.attn {
            trunkWeight = attn.qkvProj
        } else if let hca = lw.hca, let fused = hca.wFusedIn {
            trunkWeight = fused
        } else if let shortConv = lw.shortConv {
            trunkWeight = shortConv.inProj
        } else {
            trunkWeight = lw.down
        }
        return QWGemm.denseVerifySinglePassRows(caps: hal.caps, weight: trunkWeight)
    }

    public func makeSession(promptTokens: Int) throws -> QWEngineSession {
        if standardState == nil {
            throw QWEngineDriverError.state("runtime manages sessions via generate(request:)")
        }
        guard flight.try() else { throw QWEngineDriverError.busy }
        defer { flight.unlock() }
        try requestGate.validate()
        return try admitSession(promptTokens: promptTokens)
    }

    public func makeStochasticSession(promptTokens: Int, config: QWSamplerConfig) throws -> QWEngineSession {
        if standardState == nil {
            throw QWEngineDriverError.state("runtime manages sessions via generate(request:)")
        }
        let owner = try QWStochasticSession(geometry: geometry, config: config)
        guard flight.try() else { throw QWEngineDriverError.busy }
        defer { flight.unlock() }
        try requestGate.validate()
        let session = try admitSession(promptTokens: promptTokens)
        session.stochastic = owner
        return session
    }

    func makeSession(adopting prefix: QWEngineSharedPrefix, promptTokens: Int) throws -> QWEngineSession {
        guard flight.try() else { throw QWEngineDriverError.busy }
        defer { flight.unlock() }
        try requestGate.validate()
        guard prefix.position == prefix.trunk.tokenCount, promptTokens >= prefix.position,
              (prefix.mtp != nil) == (mtpCache != nil),
              prefix.mtp?.tokenCount == (mtpCache == nil ? nil : prefix.roundRecord.mtpPhysicalRows) else {
            throw QWEngineDriverError.state("shared prefix admission boundary or cache roles invalid")
        }
        return try admitSession(promptTokens: promptTokens, prefix: prefix)
    }

    func admitSession(promptTokens: Int, prefix: QWEngineSharedPrefix? = nil) throws -> QWEngineSession {
        let slot = try admission.acquireSlot(dflashPreferred: true)
        if prefix == nil {
            memset(slot.recSlab.region.buffer.contents()
                   .advanced(by: slot.recSlab.region.base + slot.recSlab.offset),
               0, slot.recSlab.bytes)
            memset(slot.ringSlab.region.buffer.contents()
                   .advanced(by: slot.ringSlab.region.base + slot.ringSlab.offset),
               0, slot.ringSlab.bytes)
            if let scSlab = slot.shortConvRingSlab {
                memset(scSlab.region.buffer.contents()
                       .advanced(by: scSlab.region.base + scSlab.offset),
                   0, scSlab.bytes)
            }
            if let hidden = slot.trunkHidden {
                memset(hidden.region.pointer.advanced(by: hidden.offset), 0, hidden.bytes)
            }
            if let dSlot = slot.dflashSlot {
                memset(dSlot.kSlab.region.pointer.advanced(by: dSlot.kSlab.offset), 0, dSlot.kSlab.bytes)
                memset(dSlot.vSlab.region.pointer.advanced(by: dSlot.vSlab.offset), 0, dSlot.vSlab.bytes)
            }
            if let dsSlot = slot.dsparkSlot {
                memset(dsSlot.ringBuffer.contents(), 0, dsSlot.ringBytes)
            }
            slot.dflySlot?.reset()
        }
        var trunkHandle: QWKVHandle?, mtpHandle: QWKVHandle?
        do {
            let stochasticOwner = try prefix.flatMap { try $0.state.makeStochasticOwner(geometry: geometry) }
            let h = try prefix.map { try kvCache.allocate(adopting: $0.trunk, promptTokens: promptTokens) }
                ?? kvCache.allocate(promptTokens: promptTokens)
            trunkHandle = h
            let mtpH: QWKVHandle?
            if let prefix, let shared = prefix.mtp, let mtpCache {
                mtpH = try mtpCache.allocate(adopting: shared, promptTokens: promptTokens)
            } else {
                mtpH = try mtpCache?.allocate(promptTokens: promptTokens)
            }
            mtpHandle = mtpH
            let drafterBytes = dflashDrafter.map { df in
                df.streamedProposalBytes(
                    headStorage: headStorage,
                    draftVocab: df.effectiveDraftVocab(fullVocab: geometry.vocab)
                )
            }
            let headMaxRows = headStorage.singlePassMaxRows(vocab: geometry.vocab)
            let trunkSinglePass16 = denseVerifyMaxPairRows >= 16
                && layersW.first.map { !QWMTPBatchedMLP.usesQ4GMKernel($0.down) } ?? false
            let isFlatDense16 = hal.caps.isMetal4TensorCapable
                && geometry.numExperts <= 1
                && trunkSinglePass16
                && headMaxRows >= 16
                && (attnDecode == nil || attnDecode!.supportsVerifyNAX)
            let s = QWEngineSession(kv: h, mtpKV: mtpH, rec: slot.rec, ring: slot.ring,
                                    recSlab: slot.recSlab, ringSlab: slot.ringSlab,
                                    trunkHidden: slot.trunkHidden, dflashSlot: slot.dflashSlot,
                                    dsparkSlot: slot.dsparkSlot,
                                    dflySlot: slot.dflySlot,
                                    shortConvRingSlab: slot.shortConvRingSlab,
                                    shortConvRing: slot.shortConvRing,
                                    isSparseMoE: geometry.numExperts > 1,
                                    geometry: geometry,
                                    drafterWeightBytes: drafterBytes,
                                    flatNAXTile16: isFlatDense16,
                                    denseMaxPairRows: denseVerifyMaxPairRows,
                                    headBits: headStorage.bitsPerWeight,
                                    headMaxPairRows: headMaxRows)
            s.rank1AdapterScale = activeRank1AdapterScale
            s.attnKVViews = try kvCache.layerViewsAll(h, layers: attnLayers)
            if let mtpCache, let mtpH {
                s.mtpKVViews = [try mtpCache.layerViews(mtpH, layer: 0)]
            }
            if let prefix {
                try prefix.state.validateDestination(s, requiresRoundMetadata: mtpCache != nil)
                try validateMLAIndexerState(prefix.state.mlaIndexerData, position: prefix.position)
                prefix.state.publish(into: s, stochastic: stochasticOwner)
                restoreMLAIndexerState(prefix.state.mlaIndexerData, position: prefix.position, into: s)
                if isWeightFreeSpeculation {
                    s.roundRecord.consumedCount = s.position
                    s.roundRecord.absolutePosition = s.position
                    s.roundRecord.outputCount = s.generated
                    s.trunkHiddenValid = s.trunkHidden != nil && s.position > 0
                }
            } else {
                s.dflashSlot?.validStart = 0
                s.dflashCacheOffset = 0
                s.dsparkCacheOffset = 0
            }
            return s
        } catch {
            if let mtpHandle { mtpCache?.finish(mtpHandle) }
            if let trunkHandle { kvCache.finish(trunkHandle) }
            admission.releaseSlot(slot)
            throw error
        }
    }

    /// Release the session's KV pages (every page returns to its pool,
    /// seq id recycled — the soak leak law) and GDN slot. Order matters:
    /// KV finish first (frees pages while the slot is still live), then
    public func finishSession(_ session: QWEngineSession) {
        flight.lock()
        defer { flight.unlock() }
        guard !session.sessionFinished else { return }
        session.sessionFinished = true
        session.mlaIndexerStash = nil
        session.mlaLiveStash = nil
        session.mlaBatchState = nil
        session.lsaBatchState = nil
        session.engramState.reset()
        if let cb = session.lastCommitCB {
            cb.waitUntilCompleted()
            session.lastCommitCB = nil
            _ = syncCommitFailure(for: session, cb: cb)
        }
        if hcaOperator?.stateOwner === session { hcaOperator?.stateOwner = nil }
        if mlaOperator?.stateOwner === session { mlaOperator?.stateOwner = nil }
        if lsaOperator?.stateOwner === session { lsaOperator?.stateOwner = nil }
        if mbsaOperator?.stateOwner === session { mbsaOperator?.stateOwner = nil }
        dflashDrafter?.invalidatePreprojectedContext()
        session.stochastic?.stream.cancelActiveRound()
        if let owner = session.stochastic { session.roundRecord.samplerDrawIndex = owner.stream.drawsConsumed }
        if verifiedSession === session {
            verifiedSession = nil
            verifiedInputs.removeAll(keepingCapacity: true)
            preparedGreedyLease = nil
            preparedStochasticWitness = nil
            pendingMTPProfile = nil
            pendingMTPAdaptiveEntropy = nil
            lastRoundUsedPLD = false
            lastDraftedPairs = 0
            session.verificationPending = false
        }
        if let mtpCache, let mtpH = session.mtpKV {
            mtpCache.finish(mtpH)
        }
        kvCache.finish(session.kv)
        admission.releaseSlot(GdnSlot(recSlab: session.recSlab,
                                    ringSlab: session.ringSlab,
                                    rec: session.rec, ring: session.ring,
                                    trunkHidden: session.trunkHidden,
                                    shortConvRingSlab: session.shortConvRingSlab,
                                    shortConvRing: session.shortConvRing,
                                    dflashSlot: session.dflashSlot,
                                    dsparkSlot: session.dsparkSlot,
                                    dflySlot: session.dflySlot))
    }

    /// Take an exact snapshot of session state (GDN rec + ring slabs, KV cursors, position).
    public func snapshotSession(_ session: QWEngineSession) throws -> QWEngineSessionSnapshot {
        flight.lock()
        defer { flight.unlock() }
        try requestGate.validate()
        let cb = session.lastCommitCB
        cb?.waitUntilCompleted()
        session.lastCommitCB = nil
        guard !syncCommitFailure(for: session, cb: cb) else {
            throw commitFailureError(for: session, cb: cb, context: "commit GPU failure before snapshotSession")
        }
        let sparseState = captureMLAIndexerState(session)
        if session.position > 0, activeSparseIndexerStateBytes(position: session.position) > 0, sparseState == nil {
            throw QWEngineDriverError.state(
                "Cannot snapshot session: missing sparse indexer state at position \(session.position)")
        }
        return try QWEngineSessionState.snapshot(
            session, cache: kvCache, mtpCache: mtpCache,
            sparseStateData: sparseState)
    }

    /// Roll back session state to an exact snapshot (destructive rewind).
    public func rollbackSession(_ session: QWEngineSession, to snapshot: QWEngineSessionSnapshot) throws {
        flight.lock()
        defer { flight.unlock() }

        try requestGate.validate()
        if let cb = session.lastCommitCB {
            cb.waitUntilCompleted()
            session.lastCommitCB = nil
            _ = syncCommitFailure(for: session, cb: cb)
        }
        try claimMLAIndexerState(session)
        dflashDrafter?.invalidatePreprojectedContext()
        try QWEngineSessionState.restore(session, to: snapshot, cache: kvCache,
                                        mtpCache: mtpCache, attnLayers: attnLayers)
        if hcaOperator != nil || mlaOperator != nil || lsaOperator != nil || mbsaOperator != nil {
            restoreMLAIndexerState(snapshot.sparseStateData, position: snapshot.position, into: session)
            mlaOperator?.truncatePosition(snapshot.position)
            lsaOperator?.truncatePosition(snapshot.position)
            hcaOperator?.truncatePosition(snapshot.position)
        } else {
            session.engramState.truncate(to: snapshot.position)
        }
        session.lsaWasSparseDecode = false
        session.lsaWasSparseVerifyMask = 0
        session.tokenRecycler.reset()
        session.suffixCopyIndex.reset()
        if !session.tokenHistory.isEmpty {
            session.tokenRecycler.ingestSequence(session.tokenHistory)
            if dflashDrafter != nil {
                session.suffixCopyIndex.ingestCommitted(session.tokenHistory)
            }
        }
    }

    func captureSharedPrefix(_ session: QWEngineSession, maxBytes: Int,
                             permit: QWGenerationPermit? = nil) throws -> QWEngineSharedPrefix {
        guard flight.try() else { throw QWEngineDriverError.busy }
        defer { flight.unlock() }
        try requestGate.validate(permit)
        guard verifiedSession == nil else { throw QWEngineDriverError.busy }
        let cb = session.lastCommitCB
        cb?.waitUntilCompleted()
        session.lastCommitCB = nil
        guard !syncCommitFailure(for: session, cb: cb) else {
            throw commitFailureError(for: session, cb: cb, context: "commit GPU failure before captureSharedPrefix")
        }
        let sparseState = captureMLAIndexerState(session)
        if session.position > 0, activeSparseIndexerStateBytes(position: session.position) > 0, sparseState == nil {
            throw QWEngineDriverError.state(
                "Cannot capture shared prefix: missing sparse indexer state at position \(session.position)")
        }
        return try QWEngineSessionState.captureSharedPrefix(session, cache: kvCache,
                                                           mtpCache: mtpCache, maxBytes: maxBytes,
                                                           mlaIndexerData: sparseState)
    }

    private static let qhmsMagic: UInt32 = 0x534D_4851 // "QHMS"
    private static let qhmsHeaderBytes = 16
    private static let qhmsV2HeaderBytes = 20

    internal static func packCompositeSparseState(sub: Data, hca: Data, engram: Data? = nil) -> Data {
        if let engram {
            var out = Data(capacity: qhmsV2HeaderBytes + sub.count + hca.count + engram.count)
            let hdr: [UInt32] = [qhmsMagic, 2, UInt32(sub.count), UInt32(hca.count), UInt32(engram.count)]
            hdr.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in out.append(contentsOf: raw) }
            out.append(sub)
            out.append(hca)
            out.append(engram)
            return out
        }
        var out = Data(capacity: qhmsHeaderBytes + sub.count + hca.count)
        let hdr: [UInt32] = [qhmsMagic, 1, UInt32(sub.count), UInt32(hca.count)]
        hdr.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            out.append(contentsOf: raw)
        }
        out.append(sub)
        out.append(hca)
        return out
    }

    internal static func unpackCompositeSparseState(_ data: Data) -> (sub: Data, hca: Data, engram: Data?)? {
        guard data.count >= qhmsHeaderBytes else { return nil }
        var hdr = [UInt32](repeating: 0, count: 4)
        _ = hdr.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
            data.copyBytes(to: dst, from: 0..<qhmsHeaderBytes)
        }
        guard hdr[0] == qhmsMagic else { return nil }
        if hdr[1] == 1 {
            let subLen = Int(hdr[2])
            let hcaLen = Int(hdr[3])
            guard qhmsHeaderBytes + subLen + hcaLen == data.count else { return nil }
            let s0 = qhmsHeaderBytes
            let s1 = s0 + subLen
            return (Data(data[s0..<s1]), Data(data[s1..<(s1 + hcaLen)]), nil)
        }
        if hdr[1] == 2, data.count >= qhmsV2HeaderBytes {
            var egLenU: UInt32 = 0
            _ = withUnsafeMutableBytes(of: &egLenU) { dst in
                data.copyBytes(to: dst, from: qhmsHeaderBytes..<qhmsV2HeaderBytes)
            }
            let subLen = Int(hdr[2])
            let hcaLen = Int(hdr[3])
            let egLen = Int(egLenU)
            guard qhmsV2HeaderBytes + subLen + hcaLen + egLen == data.count else { return nil }
            let s0 = qhmsV2HeaderBytes
            let s1 = s0 + subLen
            let s2 = s1 + hcaLen
            return (Data(data[s0..<s1]), Data(data[s1..<s2]), Data(data[s2..<(s2 + egLen)]))
        }
        return nil
    }

    private func captureLiveCompositeState(position: Int, engramState: QWEngramSessionState? = nil) -> Data {
        let sub = mlaOperator?.captureIndexerState(position: position)
            ?? lsaOperator?.captureIndexerState(position: position)
            ?? mbsaOperator?.captureIndexerState(position: position)
            ?? Data()
        let hcaData = hcaOperator?.captureState(position: position) ?? Data()
        let egData: Data? = (engramRuntime != nil) ? (engramState?.snapshotData() ?? Data()) : nil
        return Self.packCompositeSparseState(sub: sub, hca: hcaData, engram: egData)
    }

    func activeSparseIndexerStateBytes(position: Int) -> Int {
        if hcaOperator != nil || engramRuntime != nil {
            let sub = mlaOperator?.indexerStateBytes(position: position)
                ?? lsaOperator?.indexerStateBytes(position: position)
                ?? mbsaOperator?.indexerStateBytes(position: position)
                ?? 0
            let hcaBytes = hcaOperator?.stateBytes(position: position) ?? 0
            let egBytes = (engramRuntime != nil) ? (position * MemoryLayout<Int32>.stride) : 0
            let hdrBytes = (engramRuntime != nil) ? Self.qhmsV2HeaderBytes : Self.qhmsHeaderBytes
            return hdrBytes + sub + hcaBytes + egBytes
        }
        if let mla = mlaOperator { return mla.indexerStateBytes(position: position) }
        if let lsa = lsaOperator { return lsa.indexerStateBytes(position: position) }
        if let mbsa = mbsaOperator { return mbsa.indexerStateBytes(position: position) }
        return 0
    }

    /// MLA/LSA/HCA/MBSA pools live in the operator, so prefix capture copies them
    /// out and adoption writes them back; the session's GPU work must be done.
    func captureMLAIndexerState(_ session: QWEngineSession) -> Data? {
        if hcaOperator != nil || engramRuntime != nil {
            if let mla = mlaOperator,
               session.mlaBatchState != nil || (mla.stateOwner !== session && session.mlaLiveStash != nil) {
                do { try claimMLAIndexerState(session) } catch { return nil }
            } else if lsaOperator != nil, session.lsaBatchState != nil {
                do { try claimMLAIndexerState(session) } catch { return nil }
            }
            let owner = hcaOperator?.stateOwner ?? mlaOperator?.stateOwner ?? lsaOperator?.stateOwner ?? mbsaOperator?.stateOwner
            if owner !== session {
                if let stash = session.mlaIndexerStash, stash.position == session.position {
                    return stash.data
                }
                return nil
            }
            return captureLiveCompositeState(position: session.position, engramState: session.engramState)
        }
        if let mla = mlaOperator {
            if session.mlaBatchState != nil || (mla.stateOwner !== session && session.mlaLiveStash != nil) {
                do { try claimMLAIndexerState(session) } catch { return nil }
            }
            if mla.stateOwner !== session {
                if let stash = session.mlaIndexerStash, stash.position == session.position {
                    return stash.data
                }
                return nil
            }
            return mla.captureIndexerState(position: session.position)
        }
        if let lsa = lsaOperator {
            if let batchState = session.lsaBatchState {
                return lsa.captureIndexerState(from: batchState, position: session.position)
            }
            if lsa.stateOwner !== session {
                if let stash = session.mlaIndexerStash, stash.position == session.position {
                    return stash.data
                }
                return nil
            }
            return lsa.captureIndexerState(position: session.position)
        }
        if let mbsa = mbsaOperator {
            if mbsa.stateOwner !== session {
                if let stash = session.mlaIndexerStash, stash.position == session.position {
                    return stash.data
                }
                return nil
            }
            return mbsa.captureIndexerState(position: session.position)
        }
        return nil
    }

    func validateMLAIndexerState(_ data: Data?, position: Int) throws {
        if (hcaOperator != nil || engramRuntime != nil), position > 0 {
            guard let data, let parts = Self.unpackCompositeSparseState(data) else {
                throw QWEngineDriverError.state("prefix lacks composite sparse/engram state for its position")
            }
            if let hca = hcaOperator, parts.hca.count != hca.stateBytes(position: position) {
                throw QWEngineDriverError.state("prefix lacks HCA compressed/ring state for its position")
            }
            if let mla = mlaOperator {
                guard parts.sub.count == mla.indexerStateBytes(position: position) else {
                    throw QWEngineDriverError.state("prefix lacks MLA indexer state inside composite frame")
                }
            } else if let lsa = lsaOperator {
                guard lsa.isValidIndexerState(parts.sub, position: position) else {
                    throw QWEngineDriverError.state("prefix lacks LSA indexer state inside composite frame")
                }
            } else if let mbsa = mbsaOperator {
                guard parts.sub.count == mbsa.indexerStateBytes(position: position) else {
                    throw QWEngineDriverError.state("prefix lacks MBSA indexer state inside composite frame")
                }
            }
            if engramRuntime != nil {
                guard let eg = parts.engram, eg.count == position * MemoryLayout<Int32>.stride else {
                    throw QWEngineDriverError.state("prefix lacks Engram history state inside composite frame")
                }
            }
            return
        }
        if let mla = mlaOperator, position > 0 {
            guard data?.count == mla.indexerStateBytes(position: position) else {
                throw QWEngineDriverError.state("prefix lacks MLA indexer state for its position")
            }
        } else if let lsa = lsaOperator, position > 0 {
            guard lsa.isValidIndexerState(data, position: position) else {
                throw QWEngineDriverError.state("prefix lacks LSA indexer state for its position")
            }
        } else if let mbsa = mbsaOperator, position > 0 {
            guard data?.count == mbsa.indexerStateBytes(position: position) else {
                throw QWEngineDriverError.state("prefix lacks MBSA indexer state for its position")
            }
        }
    }

    func restoreMLAIndexerState(_ data: Data?, position: Int, into session: QWEngineSession) {
        if hcaOperator != nil || engramRuntime != nil {
            do {
                try claimMLAIndexerState(session, restoring: false)
            } catch {
                session.stateFailed = true
                return
            }
            if position <= 0 {
                mlaOperator?.truncatePosition(0)
                lsaOperator?.truncatePosition(0)
                hcaOperator?.truncatePosition(0)
                session.engramState.reset()
                return
            }
            guard let data, let parts = Self.unpackCompositeSparseState(data) else {
                session.engramState.truncate(to: position)
                return
            }
            if let mla = mlaOperator { _ = mla.restoreIndexerState(parts.sub, position: position) }
            if let lsa = lsaOperator { _ = lsa.restoreIndexerState(parts.sub, position: position) }
            if let mbsa = mbsaOperator { _ = mbsa.restoreIndexerState(parts.sub, position: position) }
            if let hca = hcaOperator { _ = hca.restoreState(parts.hca, position: position) }
            if let egData = parts.engram {
                session.engramState.restoreSnapshot(egData)
            } else {
                session.engramState.truncate(to: position)
            }
            return
        }
        if let mla = mlaOperator {
            do { try claimMLAIndexerState(session, restoring: false) } catch { session.stateFailed = true; return }
            if position <= 0 { mla.truncatePosition(0); return }
            guard let data else { return }
            _ = mla.restoreIndexerState(data, position: position)
        } else if let lsa = lsaOperator {
            do { try claimMLAIndexerState(session, restoring: false) } catch { session.stateFailed = true; return }
            if position <= 0 { lsa.truncatePosition(0); return }
            guard let data else { return }
            _ = lsa.restoreIndexerState(data, position: position)
        } else if let mbsa = mbsaOperator {
            do { try claimMLAIndexerState(session, restoring: false) } catch { session.stateFailed = true; return }
            guard position > 0, let data else { return }
            _ = mbsa.restoreIndexerState(data, position: position)
        }
    }

    /// The operator holds one session's indexer/HCA pools: switching sessions
    /// stashes the owner's pools and restores the claimant's. Call under the
    /// flight lock, before encoding any of the session's MLA/LSA/HCA work.
    func claimMLAIndexerState(_ session: QWEngineSession, restoring: Bool = true) throws {
        if let hca = hcaOperator {
            let mlaNeedsBatchReclaim = mlaOperator != nil
                && (session.mlaBatchState != nil || (mlaOperator!.stateOwner !== session && session.mlaLiveStash != nil))
            let needsClaim = (hca.stateOwner !== session)
                || (mlaOperator != nil && mlaOperator!.stateOwner !== session)
                || mlaNeedsBatchReclaim
                || (lsaOperator != nil && lsaOperator!.stateOwner !== session)
                || (mbsaOperator != nil && mbsaOperator!.stateOwner !== session)
            guard needsClaim else { return }
            let mtpLayer = mlaMTPLayerIndex
            if hca.stateOwner === session, mlaNeedsBatchReclaim, let mla = mlaOperator {
                if let batchState = session.mlaBatchState {
                    let mtpPos = session.roundRecord.mtpPhysicalRows
                    let liveData = mla.captureLiveSessionStash(
                        from: batchState, trunkPosition: session.position,
                        mtpLayerIndex: mtpLayer, mtpPosition: mtpPos)
                    session.mlaBatchState = nil
                    mla.stateOwner = session
                    session.mlaLiveStash = nil
                    guard !restoring || session.position <= 0 || mla.restoreLiveSessionStash(
                        liveData, trunkPosition: session.position,
                        mtpLayerIndex: mtpLayer, mtpPosition: mtpPos) else {
                        session.stateFailed = true
                        throw QWEngineDriverError.state("failed to reclaim MLA batch session state")
                    }
                    return
                }
                if let live = session.mlaLiveStash, live.trunkPosition == session.position {
                    session.mlaLiveStash = nil
                    mla.stateOwner = session
                    guard !restoring || session.position <= 0 || mla.restoreLiveSessionStash(
                        live.data, trunkPosition: live.trunkPosition,
                        mtpLayerIndex: mtpLayer, mtpPosition: live.mtpPosition) else {
                        session.stateFailed = true
                        throw QWEngineDriverError.state("failed to restore MLA live session stash")
                    }
                    return
                }
            }
            if let prev = (hca.stateOwner ?? mlaOperator?.stateOwner ?? lsaOperator?.stateOwner ?? mbsaOperator?.stateOwner) as? QWEngineSession,
               prev !== session, !prev.sessionFinished, prev.position > 0 {
                let prevCB = prev.lastCommitCB
                prevCB?.waitUntilCompleted()
                prev.lastCommitCB = nil
                if !syncCommitFailure(for: prev, cb: prevCB) {
                    if let mla = mlaOperator, let prevBatch = prev.mlaBatchState {
                        let prevMtpPos = prev.roundRecord.mtpPhysicalRows
                        let liveData = mla.captureLiveSessionStash(
                            from: prevBatch, trunkPosition: prev.position,
                            mtpLayerIndex: mtpLayer, mtpPosition: prevMtpPos)
                        _ = mla.restoreLiveSessionStash(
                            liveData, trunkPosition: prev.position,
                            mtpLayerIndex: mtpLayer, mtpPosition: prevMtpPos)
                        prev.mlaBatchState = nil
                    }
                    prev.mlaIndexerStash = (
                        captureLiveCompositeState(position: prev.position, engramState: prev.engramState),
                        prev.position
                    )
                } else {
                    prev.mlaIndexerStash = nil
                }
            }
            hca.stateOwner = session
            mlaOperator?.stateOwner = session
            lsaOperator?.stateOwner = session
            mbsaOperator?.stateOwner = session
            defer {
                session.mlaIndexerStash = nil
                session.mlaLiveStash = nil
            }
            guard restoring, session.position > 0 else {
                session.mlaBatchState = nil
                mlaOperator?.truncatePosition(session.position)
                lsaOperator?.truncatePosition(session.position)
                hca.truncatePosition(session.position)
                return
            }
            guard let stash = session.mlaIndexerStash, stash.position == session.position,
                  let parts = Self.unpackCompositeSparseState(stash.data),
                  hca.restoreState(parts.hca, position: stash.position) else {
                session.stateFailed = true
                throw QWEngineDriverError.state("HCA state was not stashed at the session position")
            }
            if let mla = mlaOperator {
                if let batchState = session.mlaBatchState {
                    let mtpPos = session.roundRecord.mtpPhysicalRows
                    let liveData = mla.captureLiveSessionStash(
                        from: batchState, trunkPosition: session.position,
                        mtpLayerIndex: mtpLayer, mtpPosition: mtpPos)
                    session.mlaBatchState = nil
                    guard mla.restoreLiveSessionStash(
                        liveData, trunkPosition: session.position,
                        mtpLayerIndex: mtpLayer, mtpPosition: mtpPos) else {
                        session.stateFailed = true
                        throw QWEngineDriverError.state("failed to reclaim MLA batch session state")
                    }
                } else if let live = session.mlaLiveStash, live.trunkPosition == session.position,
                          mla.restoreLiveSessionStash(
                              live.data, trunkPosition: live.trunkPosition,
                              mtpLayerIndex: mtpLayer, mtpPosition: live.mtpPosition) {
                    // Restored from live session stash.
                } else if !mla.restoreIndexerState(parts.sub, position: stash.position) {
                    session.stateFailed = true
                    throw QWEngineDriverError.state("MLA indexer state was not stashed inside composite frame")
                }
            }
            if let lsa = lsaOperator, !lsa.restoreIndexerState(parts.sub, position: stash.position) {
                session.stateFailed = true
                throw QWEngineDriverError.state("LSA indexer state was not stashed inside composite frame")
            }
            if let mbsa = mbsaOperator, !mbsa.restoreIndexerState(parts.sub, position: stash.position) {
                session.stateFailed = true
                throw QWEngineDriverError.state("MBSA indexer state was not stashed inside composite frame")
            }
            return
        }
        if let mla = mlaOperator {
            guard mla.stateOwner !== session else { return }
            let mtpLayer = (mtpDraftEncoder != nil || echoDrafter != nil) && attnLayers.count < mla.layers.count
                ? attnLayers.count : nil
            if let prev = mla.stateOwner as? QWEngineSession, !prev.sessionFinished, prev.position > 0 {
                let prevCB = prev.lastCommitCB
                prevCB?.waitUntilCompleted()
                prev.lastCommitCB = nil
                if !syncCommitFailure(for: prev, cb: prevCB) {
                    let mtpPos = prev.roundRecord.mtpPhysicalRows
                    prev.mlaLiveStash = (
                        mla.captureLiveSessionStash(trunkPosition: prev.position, mtpLayerIndex: mtpLayer, mtpPosition: mtpPos),
                        prev.position, mtpPos
                    )
                } else {
                    prev.mlaLiveStash = nil
                }
            }
            mla.stateOwner = session
            defer {
                session.mlaIndexerStash = nil
                session.mlaLiveStash = nil
            }
            guard restoring, session.position > 0 else {
                session.mlaBatchState = nil
                mla.truncatePosition(session.position)
                return
            }
            if let batchState = session.mlaBatchState {
                let mtpPos = session.roundRecord.mtpPhysicalRows
                let liveData = mla.captureLiveSessionStash(
                    from: batchState, trunkPosition: session.position,
                    mtpLayerIndex: mtpLayer, mtpPosition: mtpPos)
                session.mlaBatchState = nil
                guard mla.restoreLiveSessionStash(
                    liveData, trunkPosition: session.position,
                    mtpLayerIndex: mtpLayer, mtpPosition: mtpPos) else {
                    session.stateFailed = true
                    throw QWEngineDriverError.state("failed to reclaim MLA batch session state")
                }
                return
            }
            if let live = session.mlaLiveStash,
               live.trunkPosition == session.position,
               live.mtpPosition == session.roundRecord.mtpPhysicalRows,
               mla.restoreLiveSessionStash(live.data, trunkPosition: live.trunkPosition,
                                           mtpLayerIndex: mtpLayer, mtpPosition: live.mtpPosition) {
                return
            }
            guard let stash = session.mlaIndexerStash, stash.position == session.position else {
                session.stateFailed = true
                throw QWEngineDriverError.state("MLA indexer state was not stashed at the session position")
            }
            let subData = Self.unpackCompositeSparseState(stash.data)?.sub ?? stash.data
            guard mla.restoreIndexerState(subData, position: stash.position) else {
                session.stateFailed = true
                throw QWEngineDriverError.state("MLA indexer state was not stashed at the session position")
            }
        } else if let lsa = lsaOperator {
            guard lsa.stateOwner !== session else { return }
            if let prev = lsa.stateOwner as? QWEngineSession,
               !prev.sessionFinished, prev.position > 0, prev.lsaBatchState == nil {
                let prevCB = prev.lastCommitCB
                prevCB?.waitUntilCompleted()
                prev.lastCommitCB = nil
                if !syncCommitFailure(for: prev, cb: prevCB) {
                    prev.mlaIndexerStash = (lsa.captureIndexerState(position: prev.position, forceFull: true), prev.position)
                } else {
                    prev.mlaIndexerStash = nil
                }
            }
            lsa.stateOwner = session
            defer { session.mlaIndexerStash = nil }
            guard restoring, session.position > 0 else {
                session.lsaBatchState = nil
                lsa.truncatePosition(session.position)
                return
            }
            if let batchState = session.lsaBatchState {
                let fullData = lsa.captureIndexerState(from: batchState, position: session.position)
                session.lsaBatchState = nil
                guard lsa.restoreIndexerState(fullData, position: session.position) else {
                    session.stateFailed = true
                    throw QWEngineDriverError.state("failed to reclaim LSA batch session state")
                }
                return
            }
            guard let stash = session.mlaIndexerStash, stash.position == session.position else {
                session.stateFailed = true
                throw QWEngineDriverError.state("LSA indexer state was not stashed at the session position")
            }
            let subData = Self.unpackCompositeSparseState(stash.data)?.sub ?? stash.data
            guard lsa.restoreIndexerState(subData, position: stash.position) else {
                session.stateFailed = true
                throw QWEngineDriverError.state("LSA indexer state was not stashed at the session position")
            }
        } else if let mbsa = mbsaOperator {
            guard mbsa.stateOwner !== session else { return }
            if let prev = mbsa.stateOwner as? QWEngineSession, !prev.sessionFinished, prev.position > 0 {
                let prevCB = prev.lastCommitCB
                prevCB?.waitUntilCompleted()
                prev.lastCommitCB = nil
                if !syncCommitFailure(for: prev, cb: prevCB) {
                    prev.mlaIndexerStash = (mbsa.captureIndexerState(position: prev.position), prev.position)
                } else {
                    prev.mlaIndexerStash = nil
                }
            }
            mbsa.stateOwner = session
            defer { session.mlaIndexerStash = nil }
            guard restoring, session.position > 0 else { return }
            guard let stash = session.mlaIndexerStash, stash.position == session.position,
                  mbsa.restoreIndexerState(stash.data, position: stash.position) else {
                session.stateFailed = true
                throw QWEngineDriverError.state("MBSA indexer state was not stashed at the session position")
            }
        }
    }
}
