// MTPVerification+DFly.swift — DFly2.1 speculative round proposal and adaptive cutoff.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWHAL
import QWKV

extension QWEngineDriver {
    /// Selects adaptive draft count `1...maxDrafts` from per-slot DFly2.1 confidences.
    static func dflyAdaptiveDraftCount(
        confs: [Float],
        maxDrafts: Int,
        minConfidence: Float = 0.25
    ) -> Int {
        guard !confs.isEmpty else { return max(1, maxDrafts) }
        var cum: Float = 1.0
        var keep = 1
        let cap = min(maxDrafts, confs.count)
        for i in 0..<cap {
            cum *= max(0.0, min(1.0, confs[i]))
            if i == 0 || cum >= minConfidence {
                keep = i + 1
            } else {
                break
            }
        }
        return keep
    }

    static func makeDSparkDrafterIfEnabled(
        geometry: QWModelGeometry, hal: QWHal, overridePath: String,
        confidenceSchedule: Bool, packPath: String, chunkRows: Int, slotCount: Int
    ) throws -> QWDSparkDrafter? {
        guard let dsCfg = geometry.dsparkConfig else { return nil }
        let dsURL = overridePath.isEmpty
            ? QWModelDescriptor.DSparkConfig.resolvePackURL(near: packPath)
            : URL(fileURLWithPath: overridePath)
        guard let dsURL, FileManager.default.fileExists(atPath: dsURL.path) else {
            throw QWEngineDriverError.packMissing(overridePath.isEmpty ? "dspark.qwp" : overridePath)
        }
        let headURL = QWModelDescriptor.DSparkConfig.resolveDraftHeadURL(near: packPath)
            ?? QWModelDescriptor.DSparkConfig.resolveDraftHeadURL(near: dsURL.path)
        return try QWDSparkDrafter(
            geometry: geometry, hal: hal, config: dsCfg,
            packURL: dsURL, draftHeadURL: headURL,
            maxPrefillChunk: chunkRows, sessionSlotCount: min(4, slotCount),
            confidenceScheduleEnabled: confidenceSchedule)
    }

    /// Resolves and constructs `QWDFlyDrafter` when `--mtp-backend dfly2` is active.
    static func makeDFlyDrafterIfEnabled(
        backend: QWMTPBackend, mtpDrafts: Int, geometry: QWModelGeometry, hal: QWHal,
        packPath: String, overridePath: String, kvMode: QWKVMode, slotCount: Int
    ) throws -> QWDFlyDrafter? {
        guard backend == .dfly2, mtpDrafts > 0, let dfCfg = geometry.descriptor.dflyConfig else { return nil }
        let url: URL
        if !overridePath.isEmpty {
            url = URL(fileURLWithPath: overridePath)
        } else if let resolved = QWDFlyConfig.resolvePackURL(near: packPath) {
            url = resolved
        } else {
            throw QWEngineDriverError.packMissing("dfly.qwp")
        }
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw QWEngineDriverError.packMissing(url.path)
        }
        return try QWDFlyDrafter(
            geometry: geometry, hal: hal, config: dfCfg,
            packURL: url, kvMode: kvMode, sessionSlotCount: slotCount)
    }

    func proposeDFlyRound(
        session: QWEngineSession,
        dflyDrafter: QWDFlyDrafter,
        dflySlot: QWDFlySessionSlot,
        hidden: QWTensorValue,
        pending: Int,
        count: Int,
        draftCompleted: ((any MTLCommandBuffer) throws -> Void)? = nil
    ) throws -> (drafts: [Int], draftedPairs: Int) {
        let cap = min(count, dflyDrafter.config.maxDrafts)
        let res = try dflyDrafter.encodePropose(
            driver: self,
            session: session,
            slot: dflySlot,
            anchorToken: pending,
            targetHidden: hidden,
            pos0: session.position,
            draftCount: cap,
            completed: draftCompleted
        )
        let keep = Self.dflyAdaptiveDraftCount(confs: res.confidences, maxDrafts: res.drafts.count)
        let kept = Array(res.drafts.prefix(keep))
        lastRoundUsedPLD = false
        lastDraftedPairs = kept.count
        mtpDraftProposals += kept.count
        return (kept, kept.count)
    }

    func captureDFlyIndexIfNeeded(
        _ enc: any MTLComputeCommandEncoder, mla: QWMLAAttnOperator, session: QWEngineSession,
        virtualLayer: Int, srcRowOffset: Int, rows: Int
    ) {
        guard let dfly = dflyDrafter, let dfSlot = session.dflySlot, rows > 0 else { return }
        let p = geometry.executionPlan.indices.contains(virtualLayer) ? geometry.executionPlan[virtualLayer] : virtualLayer
        dfly.encodeCaptureIndexSnapshot(enc, mla: mla, slot: dfSlot, physicalLayer: p, srcRowOffset: srcRowOffset, dstSlotOffset: 0, rows: rows)
    }

    func commitDFlyIndexIfNeeded(_ cb: any MTLCommandBuffer, session: QWEngineSession, retained: Int) throws {
        if let dfly = dflyDrafter, let dfSlot = session.dflySlot, retained > 1 {
            try dfly.encodeCommitIndexSnapshotBlit(cb, slot: dfSlot, acceptedSlot: retained - 1)
        }
    }
}
