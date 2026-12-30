import QWCore
import Foundation
import QWKV

struct QWEnginePrefixState: Sendable {
    let position: Int
    let generated: Int
    let roundRecord: QWRoundRecord
    let recData: Data
    let ringData: Data
    let shortConvRingData: Data?
    let trunkHiddenData: Data?
    let trunkHiddenValid: Bool
    let stochastic: QWStochasticState?
    let dflashKData: Data?
    let dflashVData: Data?
    let dflashCacheOffset: Int
    let dflashValidStart: Int
    let dsparkRingData: Data?
    let dsparkCacheOffset: Int
    /// MLA indexer pools and open-block ring rows (operator-owned, not in the slabs).
    let mlaIndexerData: Data?

    init(position: Int, generated: Int, roundRecord: QWRoundRecord, recData: Data, ringData: Data,
         shortConvRingData: Data? = nil,
         trunkHiddenData: Data?, trunkHiddenValid: Bool, stochastic: QWStochasticState? = nil,
         dflashKData: Data? = nil, dflashVData: Data? = nil, dflashCacheOffset: Int = 0,
         dflashValidStart: Int = 0,
         dsparkRingData: Data? = nil, dsparkCacheOffset: Int = 0,
         mlaIndexerData: Data? = nil) {
        self.position = position
        self.generated = generated
        self.roundRecord = roundRecord
        self.recData = recData
        self.ringData = ringData
        self.shortConvRingData = shortConvRingData
        self.trunkHiddenData = trunkHiddenData
        self.trunkHiddenValid = trunkHiddenValid
        self.stochastic = stochastic
        self.dflashKData = dflashKData
        self.dflashVData = dflashVData
        self.dflashCacheOffset = dflashCacheOffset
        self.dflashValidStart = dflashValidStart
        self.dsparkRingData = dsparkRingData
        self.dsparkCacheOffset = dsparkCacheOffset
        self.mlaIndexerData = mlaIndexerData
    }

    init(_ snapshot: QWEngineSessionSnapshot, mlaIndexerData: Data? = nil) {
        position = snapshot.position
        generated = snapshot.generated
        roundRecord = snapshot.roundRecord
        recData = snapshot.recData
        ringData = snapshot.ringData
        shortConvRingData = snapshot.shortConvRingData
        trunkHiddenData = snapshot.trunkHiddenData
        trunkHiddenValid = snapshot.trunkHiddenValid
        stochastic = snapshot.stochastic
        dflashKData = snapshot.dflashKData
        dflashVData = snapshot.dflashVData
        dflashCacheOffset = snapshot.dflashCacheOffset
        dflashValidStart = snapshot.dflashValidStart
        dsparkRingData = snapshot.dsparkRingData
        dsparkCacheOffset = snapshot.dsparkCacheOffset
        self.mlaIndexerData = mlaIndexerData
    }

    var memoryBytes: Int {
        var total: Int = recData.count + ringData.count
        total += shortConvRingData?.count ?? 0
        total += trunkHiddenData?.count ?? 0
        total += mlaIndexerData?.count ?? 0
        total += dflashKData?.count ?? 0
        total += dflashVData?.count ?? 0
        total += dsparkRingData?.count ?? 0
        return total
    }

    func validateDestination(_ session: QWEngineSession, requiresRoundMetadata: Bool) throws {
        let trunkHiddenCompatible: Bool = {
            guard let dstBytes = session.trunkHidden?.bytes, let srcData = trunkHiddenData else {
                return true
            }
            return srcData.count == dstBytes
        }()
        guard session.position == 0, session.generated == 0, session.stochastic == nil,
              position >= 0, generated >= 0,
              recData.count == session.recSlab.bytes, ringData.count == session.ringSlab.bytes,
              shortConvRingData?.count == session.shortConvRingSlab?.bytes,
              trunkHiddenCompatible,
              !trunkHiddenValid || trunkHiddenData != nil,
              !requiresRoundMetadata || (roundRecord.consumedCount == position &&
                  roundRecord.absolutePosition == position && roundRecord.outputCount == generated) else {
            throw QWEngineDriverError.state("prefix state or destination geometry is invalid")
        }
    }

    func makeStochasticOwner(geometry: QWModelGeometry) throws -> QWStochasticSession? {
        try stochastic.map { state in
            guard state.stream.drawsConsumed == roundRecord.samplerDrawIndex else {
                throw QWEngineDriverError.state("prefix RNG counter does not match its round record")
            }
            return try QWStochasticSession(geometry: geometry, config: state.config, cloning: state.stream)
        }
    }

    /// All geometry and cache operations must succeed before publication.
    func publish(into session: QWEngineSession, stochastic owner: QWStochasticSession? = nil) {
        if !recData.isEmpty {
            let recDst = session.recSlab.region.pointer.advanced(by: session.recSlab.offset)
            withExtendedLifetime(session.recSlab.region.buffer) {
                recData.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    if let base = raw.baseAddress {
                        recDst.copyMemory(from: base, byteCount: raw.count)
                    }
                }
            }
        }
        if !ringData.isEmpty {
            let ringDst = session.ringSlab.region.pointer.advanced(by: session.ringSlab.offset)
            withExtendedLifetime(session.ringSlab.region.buffer) {
                ringData.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    if let base = raw.baseAddress {
                        ringDst.copyMemory(from: base, byteCount: raw.count)
                    }
                }
            }
        }
        if let scSlab = session.shortConvRingSlab, let scData = shortConvRingData, !scData.isEmpty {
            let scDst = scSlab.region.pointer.advanced(by: scSlab.offset)
            withExtendedLifetime(scSlab.region.buffer) {
                scData.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    if let base = raw.baseAddress {
                        scDst.copyMemory(from: base, byteCount: raw.count)
                    }
                }
            }
        }
        var restoredTrunkHiddenValid = false
        if let hidden = session.trunkHidden {
            let hiddenDst = hidden.region.pointer.advanced(by: hidden.offset)
            withExtendedLifetime(hidden.region.buffer) {
                if let data = trunkHiddenData, !data.isEmpty, data.count == hidden.bytes {
                    data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                        if let base = raw.baseAddress {
                            hiddenDst.copyMemory(from: base, byteCount: raw.count)
                        }
                    }
                    restoredTrunkHiddenValid = trunkHiddenValid
                } else {
                    memset(hiddenDst, 0, hidden.bytes)
                }
            }
        }
        var restoredDFlashOffset = 0
        if let dSlot = session.dflashSlot {
            let kDst = dSlot.kSlab.region.pointer.advanced(by: dSlot.kSlab.offset)
            let vDst = dSlot.vSlab.region.pointer.advanced(by: dSlot.vSlab.offset)
            if let kData = dflashKData, let vData = dflashVData,
               kData.count == dSlot.kSlab.bytes, vData.count == dSlot.vSlab.bytes,
               dflashCacheOffset > 0 {
                withExtendedLifetime(dSlot) {
                    if !kData.isEmpty {
                        kData.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                            if let base = raw.baseAddress {
                                kDst.copyMemory(from: base, byteCount: raw.count)
                            }
                        }
                    }
                    if !vData.isEmpty {
                        vData.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                            if let base = raw.baseAddress {
                                vDst.copyMemory(from: base, byteCount: raw.count)
                            }
                        }
                    }
                }
                dSlot.validStart = min(dflashValidStart, dflashCacheOffset)
                restoredDFlashOffset = dflashCacheOffset
            } else {
                memset(kDst, 0, dSlot.kSlab.bytes)
                memset(vDst, 0, dSlot.vSlab.bytes)
                dSlot.validStart = position
                restoredDFlashOffset = position
            }
        }
        var restoredDSparkOffset = 0
        if let dsSlot = session.dsparkSlot {
            if let rData = dsparkRingData, dsparkCacheOffset > 0, dsSlot.restoreSnapshot(rData) {
                restoredDSparkOffset = dsparkCacheOffset
            } else {
                memset(dsSlot.ringBuffer.contents(), 0, dsSlot.ringBytes)
            }
        }
        session.position = position
        session.generated = generated
        session.roundRecord = roundRecord
        session.trunkHiddenValid = restoredTrunkHiddenValid
        session.dflashCacheOffset = restoredDFlashOffset
        session.dsparkCacheOffset = restoredDSparkOffset
        session.stochastic = owner
    }
}

/// Same-driver immutable state and shared KV pages. Byte accounting charges
/// whole referenced pages, even when another prefix also owns those pages.
struct QWEngineSharedPrefix: Sendable {
    let state: QWEnginePrefixState
    let trunk: QWKVSharedPrefix
    let mtp: QWKVSharedPrefix?
    var position: Int { state.position }
    var roundRecord: QWRoundRecord { state.roundRecord }
    var memoryBytes: Int { state.memoryBytes + trunk.memoryBytes + (mtp?.memoryBytes ?? 0) }
}

extension QWEngineSessionState {
    static func captureSharedPrefix(_ session: QWEngineSession, cache: QWKVCache,
                                    mtpCache: QWKVCache?, maxBytes: Int,
                                    mlaIndexerData: Data? = nil) throws -> QWEngineSharedPrefix {
        try validate(session, cache: cache, mtpCache: mtpCache)
        var stateBytes: Int = session.recSlab.bytes + session.ringSlab.bytes
        stateBytes += session.shortConvRingSlab?.bytes ?? 0
        stateBytes += session.trunkHidden?.bytes ?? 0
        stateBytes += mlaIndexerData?.count ?? 0
        if let dSlot = session.dflashSlot {
            stateBytes += dSlot.kSlab.bytes + dSlot.vSlab.bytes
        }
        stateBytes += session.dsparkSlot?.ringBytes ?? 0
        guard maxBytes >= stateBytes, session.position == cache.written(session.kv),
              mtpCache == nil || (session.roundRecord.consumedCount == session.position &&
                  session.roundRecord.absolutePosition == session.position &&
                  session.roundRecord.outputCount == session.generated),
              session.mtpKV.flatMap({ mtpCache?.written($0) }) ==
                  (mtpCache == nil ? nil : session.roundRecord.mtpPhysicalRows) else {
            throw QWEngineDriverError.state("shared prefix budget or consumed boundary is invalid")
        }
        let trunk = try cache.captureSharedPrefix(session.kv)
        guard trunk.memoryBytes <= maxBytes - stateBytes else {
            throw QWEngineDriverError.state("shared trunk prefix exceeds byte budget")
        }
        let mtp = try session.mtpKV.flatMap { handle in try mtpCache?.captureSharedPrefix(handle) }
        guard (mtp?.memoryBytes ?? 0) <= maxBytes - stateBytes - trunk.memoryBytes else {
            throw QWEngineDriverError.state("shared MTP prefix exceeds byte budget")
        }
        return QWEngineSharedPrefix(state: QWEnginePrefixState(
            try snapshot(session, cache: cache, mtpCache: mtpCache), mlaIndexerData: mlaIndexerData),
            trunk: trunk, mtp: mtp)
    }
}
