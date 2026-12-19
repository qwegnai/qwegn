// QWDecisionPackEngine+StateCache.swift — RAM-only two-segment (K_S, V_S) LRU cache for isolated shared-state reads.

import CryptoKit
import Foundation
import Metal
import os
import QWAlloc
import QWAttn
import QWCore
import QWDecision
import QWGEMM
import QWHAL
import QWNorm
import QWRope

final class QWDecisionStateCache: @unchecked Sendable {
    final class Entry: @unchecked Sendable {
        let key: Data
        let stateLen: Int
        let numLayers: Int
        let kvDim: Int
        let layerElems: Int
        let kSlab: any MTLBuffer
        let vSlab: any MTLBuffer
        let totalBytes: Int
        var lastUseTick: UInt64

        init(
            key: Data,
            stateLen: Int,
            numLayers: Int,
            kvDim: Int,
            kSlab: any MTLBuffer,
            vSlab: any MTLBuffer,
            totalBytes: Int,
            tick: UInt64
        ) {
            self.key = key
            self.stateLen = stateLen
            self.numLayers = numLayers
            self.kvDim = kvDim
            self.layerElems = stateLen * kvDim
            self.kSlab = kSlab
            self.vSlab = vSlab
            self.totalBytes = totalBytes
            self.lastUseTick = tick
        }

        func kSlice(layer: Int) -> QWTensorValue {
            let layerBytes = layerElems * 2
            let region = QWMRegion(buffer: kSlab, base: 0, length: kSlab.length)
            return QWTensorValue(region: region, offset: layer * layerBytes, shape: QWTensorShape([stateLen, kvDim], .f16))
        }

        func vSlice(layer: Int) -> QWTensorValue {
            let layerBytes = layerElems * 2
            let region = QWMRegion(buffer: vSlab, base: 0, length: vSlab.length)
            return QWTensorValue(region: region, offset: layer * layerBytes, shape: QWTensorShape([stateLen, kvDim], .f16))
        }
    }

    static let defaultMinStateTokens = 256
    static let maxStateTokens = 32_768
    private static let defaultMaxCacheBytes = 4_831_838_208 // 4.5 GiB ceiling
    private static let minHeadroomBytes = 2 * 1024 * 1024 * 1024 // keep >= 2 GiB GPU headroom

    private struct StatsState {
        var hits: Int = 0
        var misses: Int = 0
        var entryCount: Int = 0
        var usedBytes: Int = 0
    }

    private var entries: [Data: Entry] = [:]
    private var usedBytes: Int = 0
    private var tick: UInt64 = 0
    private let statsLock = OSAllocatedUnfairLock(initialState: StatsState())

    static func configuredBudgetBytes(workingSetBytes: Int) -> Int {
        if let rawMB = ProcessInfo.processInfo.environment["QW_DECISION_STATE_CACHE_MB"],
           let mb = Int(rawMB), mb > 0 {
            return mb * 1024 * 1024
        }
        return min(Self.defaultMaxCacheBytes, max(512 << 20, workingSetBytes / 8))
    }

    func statsSnapshot(workingSetBytes: Int) -> QWDecisionStateCacheStats {
        let s = statsLock.withLock { $0 }
        return QWDecisionStateCacheStats(
            hits: s.hits,
            misses: s.misses,
            entryCount: s.entryCount,
            usedBytes: s.usedBytes,
            budgetBytes: Self.configuredBudgetBytes(workingSetBytes: workingSetBytes)
        )
    }

    static var isEnabled: Bool {
        ProcessInfo.processInfo.environment["QW_DECISION_STATE_CACHE"] != "0"
    }

    static var minStateTokens: Int {
        if let raw = ProcessInfo.processInfo.environment["QW_DECISION_STATE_CACHE_MIN_TOKENS"],
           let parsed = Int(raw), parsed >= 1 {
            return parsed
        }
        return defaultMinStateTokens
    }

    static func computeKey(digest: String, stateTokens: ArraySlice<Int>, statePosIds: ArraySlice<Int>?) -> Data {
        var hasher = SHA256()
        hasher.update(data: Data(digest.utf8))
        var tag: UInt8 = 0x53
        withUnsafeBytes(of: &tag) { hasher.update(bufferPointer: $0) }
        var countLE = UInt64(stateTokens.count).littleEndian
        withUnsafeBytes(of: &countLE) { hasher.update(bufferPointer: $0) }
        hashInt32Slice(stateTokens, into: &hasher)
        if let pos = statePosIds {
            var one: UInt8 = 1
            withUnsafeBytes(of: &one) { hasher.update(bufferPointer: $0) }
            hashInt32Slice(pos, into: &hasher)
        } else {
            var zero: UInt8 = 0
            withUnsafeBytes(of: &zero) { hasher.update(bufferPointer: $0) }
        }
        return Data(hasher.finalize())
    }

    static func computeKey(digest: String, stateTokens: [Int], statePosIds: [Int]?) -> Data {
        computeKey(digest: digest, stateTokens: stateTokens[...], statePosIds: statePosIds.map { $0[...] })
    }

    private static func hashInt32Slice(_ slice: ArraySlice<Int>, into hasher: inout SHA256) {
        var chunk = [Int32]()
        chunk.reserveCapacity(min(256, slice.count))
        for val in slice {
            chunk.append(Int32(clamping: val).littleEndian)
            if chunk.count == 256 {
                chunk.withUnsafeBytes { hasher.update(bufferPointer: $0) }
                chunk.removeAll(keepingCapacity: true)
            }
        }
        if !chunk.isEmpty {
            chunk.withUnsafeBytes { hasher.update(bufferPointer: $0) }
        }
    }

    func lookup(key: Data) -> Entry? {
        guard let hit = entries[key] else {
            statsLock.withLock { $0.misses += 1 }
            return nil
        }
        tick &+= 1
        hit.lastUseTick = tick
        statsLock.withLock { $0.hits += 1 }
        return hit
    }

    func allocateStagingEntry(
        key: Data,
        stateLen: Int,
        numLayers: Int,
        kvDim: Int,
        hal: QWHal
    ) -> Entry? {
        guard Self.isEnabled,
              stateLen >= Self.minStateTokens,
              stateLen <= Self.maxStateTokens,
              numLayers > 0, kvDim > 0, (stateLen * kvDim) % 2 == 0 else {
            return nil
        }
        let slabBytes = qwAlignUp(numLayers * stateLen * kvDim * 2, 4096)
        let entryBytes = slabBytes * 2
        let maxBufLen = Int(hal.device.maxBufferLength)
        guard slabBytes <= maxBufLen else { return nil }

        let workingSet = Int(hal.device.recommendedMaxWorkingSetSize)
        let configuredCap = Self.configuredBudgetBytes(workingSetBytes: workingSet)
        guard entryBytes <= configuredCap else { return nil }

        evictUntil(budgetBytes: max(0, configuredCap - entryBytes))

        let allocated = Int(hal.device.currentAllocatedSize)
        let headroom = max(0, workingSet - allocated)
        // Skip headroom guard only for small < 16 MiB synthetic test entries on low-RAM CI runners.
        if entryBytes >= (16 << 20), headroom < entryBytes + Self.minHeadroomBytes {
            return nil
        }
        guard let kSlab = hal.device.makeBuffer(length: slabBytes, options: .storageModeShared),
              let vSlab = hal.device.makeBuffer(length: slabBytes, options: .storageModeShared) else {
            return nil
        }
        tick &+= 1
        return Entry(
            key: key, stateLen: stateLen, numLayers: numLayers, kvDim: kvDim,
            kSlab: kSlab, vSlab: vSlab, totalBytes: entryBytes, tick: tick
        )
    }

    func commit(_ entry: Entry) {
        if let existing = entries.removeValue(forKey: entry.key) {
            usedBytes = max(0, usedBytes - existing.totalBytes)
        }
        tick &+= 1
        entry.lastUseTick = tick
        entries[entry.key] = entry
        usedBytes += entry.totalBytes
        let count = entries.count
        let bytes = usedBytes
        statsLock.withLock {
            $0.entryCount = count
            $0.usedBytes = bytes
        }
    }

    private func evictUntil(budgetBytes: Int) {
        while usedBytes > budgetBytes,
              let oldestKey = entries.min(by: { $0.value.lastUseTick < $1.value.lastUseTick })?.key,
              let removed = entries.removeValue(forKey: oldestKey) {
            usedBytes = max(0, usedBytes - removed.totalBytes)
        }
        let count = entries.count
        let bytes = usedBytes
        statsLock.withLock {
            $0.entryCount = count
            $0.usedBytes = bytes
        }
    }
}

extension QWDecisionPackEngine {
    func isStateCacheEligible(_ item: PreparedDecisionSeq) -> Bool {
        guard QWDecisionStateCache.isEnabled else { return false }
        guard case .packedSharedStateIsolated = item.topology else { return false }
        guard item.visualSpans.isEmpty, weights.posEmbedBF16 == nil else { return false }
        let stateLen = item.stateEndPos
        let qLen = item.tokens.count - stateLen
        guard stateLen >= QWDecisionStateCache.minStateTokens,
              stateLen <= QWDecisionStateCache.maxStateTokens,
              qLen > 0, qLen <= 4096 else {
            return false
        }
        guard item.slotTargets.allSatisfy({ !$0.isPtr && $0.pos >= stateLen }) else {
            return false
        }
        let kvDim = descriptor.kvHeads * descriptor.headDim
        guard (stateLen * kvDim) % 2 == 0 else { return false }
        return weights.layers.allSatisfy { layer in
            if case .attn(let aw) = layer.op { return !aw.isSliding }
            return false
        }
    }

    func stateCacheKey(for item: PreparedDecisionSeq) -> Data {
        let stateTokens = item.tokens[0..<item.stateEndPos]
        let statePos = item.positionIds.map { $0[0..<item.stateEndPos] }
        return QWDecisionStateCache.computeKey(
            digest: descriptor.geometryDigestV3,
            stateTokens: stateTokens,
            statePosIds: statePos
        )
    }

    func encodeCopyF16Slice(
        _ enc: any MTLComputeCommandEncoder,
        src: QWTensorValue,
        dst: QWTensorValue,
        elemCount: Int
    ) throws {
        guard elemCount > 0, elemCount % 2 == 0 else { return }
        let copyPSO = try hal.pipeline("qwg_verify_copy")
        var wordsU = UInt32(elemCount / 2)
        enc.setComputePipelineState(copyPSO)
        src.bind(enc, index: 0)
        dst.bind(enc, index: 1)
        enc.setBytes(&wordsU, length: 4, index: 2)
        enc.dispatchThreads(
            MTLSize(width: Int(wordsU), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, Int(wordsU)), height: 1, depth: 1)
        )
    }

    private struct CacheHitSetup: @unchecked Sendable {
        let suffixItem: PreparedDecisionSeq
        let bufs: DecisionBackboneBuffers
        let splitKScratch: QWDecisionTopologyAttn.SplitKScratch?
        let fullGroupT: QWTensorValue
        let suffixPosT: QWTensorValue
        let ropes: [String: QWDecisionScratchArena.RopeTableEntry]
    }

    func executeStateCacheHitAsync(
        item: PreparedDecisionSeq,
        entry: QWDecisionStateCache.Entry,
        candidateIds: [Int]
    ) async throws -> [(slotIdx: Int, output: QWDecisionSlotOutput)] {
        let stateLen = item.stateEndPos
        let totalSeqLen = item.tokens.count
        let qLen = totalSeqLen - stateLen

        let suffixPosIds: [Int] = if let pids = item.positionIds, pids.count == totalSeqLen {
            Array(pids[stateLen..<totalSeqLen])
        } else {
            Array(stateLen..<totalSeqLen)
        }
        let shiftedTargets = item.slotTargets.map {
            (slotIdx: $0.slotIdx, pos: $0.pos - stateLen, endPos: $0.endPos.map { $0 - stateLen }, isPtr: $0.isPtr)
        }
        let suffixItem = PreparedDecisionSeq(
            tokens: Array(item.tokens[stateLen..<totalSeqLen]),
            positionIds: suffixPosIds,
            visualSpans: [],
            encodedImages: [],
            topology: item.topology,
            stateEndPos: 0,
            questionSpans: [],
            markerPositions: [],
            chain: item.chain,
            expandedStateLen: 0,
            origToExpandedPtr: [],
            origPtrLen: 0,
            slotTargets: shiftedTargets
        )

        let layersPerCB = estimateLayersPerCB(totalSeqLen: qLen, maxItemSeqLen: totalSeqLen)
        let totalLayers = weights.layers.count
        if layersPerCB >= totalLayers {
            return try await runOnEvalQueue {
                [self, item, suffixItem, entry, stateLen, totalSeqLen, qLen, candidateIds] in
                defer { self.scratchArena.releaseTransient() }
                return try self.executeSingleCBStateCacheHit(
                    item: item, suffixItem: suffixItem, entry: entry,
                    stateLen: stateLen, totalSeqLen: totalSeqLen, qLen: qLen,
                    candidateIds: candidateIds
                )
            }
        }

        let setup: CacheHitSetup = try await runOnEvalQueue { [self, item, suffixItem, totalSeqLen, qLen] in
            guard let (cb, enc) = self.hal.begin() else {
                throw QWDecisionError.backendFailed("failed to open Metal CB for state cache hit inputs")
            }
            let built = try self.prepareStateCacheHitInputs(
                enc: enc, item: item, suffixItem: suffixItem, totalSeqLen: totalSeqLen, qLen: qLen
            )
            try self.finishAndCheck(cb: cb, enc: enc, label: "state hit inputs")
            return built
        }
        await yieldIfSidecar()

        let useFused = supportsFusedRMSResidualStream && setup.bufs.residualF32 != nil
        var didFinalNorm = false
        var layerIdx = 0
        do {
            while layerIdx < totalLayers {
                let startL = layerIdx
                let endL = min(totalLayers, startL + max(1, layersPerCB))
                let cbDidFinal: Bool = try await runOnEvalQueue { [self, item, entry, setup, startL, endL, stateLen, totalSeqLen, qLen, useFused] in
                    guard let (cb, enc) = self.hal.begin() else {
                        throw QWDecisionError.backendFailed("failed to open Metal CB for state hit layers")
                    }
                    var preNormReady = false
                    var finalDone = false
                    for l in startL..<endL {
                        try self.encodeStateCacheHitLayer(
                            enc: enc, layer: self.weights.layers[l], layerIndex: l,
                            cbEndLayer: endL, item: item, entry: entry, setup: setup,
                            stateLen: stateLen, totalSeqLen: totalSeqLen, qLen: qLen,
                            useFusedResidual: useFused, preNormReady: &preNormReady, didFinalNorm: &finalDone
                        )
                    }
                    try self.finishAndCheck(cb: cb, enc: enc, label: "state hit layers")
                    return finalDone
                }
                if cbDidFinal { didFinalNorm = true }
                layerIdx = endL
                await yieldIfSidecar()
            }

            let results: [(slotIdx: Int, output: QWDecisionSlotOutput)] = try await runOnEvalQueue { [self, setup, qLen, candidateIds, didFinalNorm] in
                guard let (cb, enc) = self.hal.begin() else {
                    throw QWDecisionError.backendFailed("failed to open Metal CB for state hit readout")
                }
                if !didFinalNorm, let fn = self.weights.finalNorm {
                    try self.encodeInPlaceTiledNorm(
                        enc, x16: setup.bufs.x16, norm: fn, tmpTile16: setup.bufs.normedTile16,
                        totalRows: qLen, tileRows: qLen, hidden: self.descriptor.hidden
                    )
                }
                return try self.encodeAndFinishReadoutHeads(
                    enc: enc, cb: cb, items: [setup.suffixItem], seqOffsets: [0],
                    final16: setup.bufs.x16, totalSeqLen: qLen, candidateIds: candidateIds
                )
            }
            try? await runOnEvalQueue { [self] in self.scratchArena.releaseTransient() }
            return results
        } catch {
            try? await runOnEvalQueue { [self] in self.scratchArena.releaseTransient() }
            throw error
        }
    }

    private func prepareStateCacheHitInputs(
        enc: any MTLComputeCommandEncoder,
        item: PreparedDecisionSeq,
        suffixItem: PreparedDecisionSeq,
        totalSeqLen: Int,
        qLen: Int
    ) throws -> CacheHitSetup {
        let bufs = try allocateBackboneBuffers(totalSeqLen: qLen, tileRows: qLen, isTiled: false)
        let recSplits = topoAttn.recommendedSplitCount(
            qLen: qLen, kvLen: totalSeqLen,
            qHeads: descriptor.qHeads, kvHeads: descriptor.kvHeads, headDim: descriptor.headDim
        )
        let splitKScratch: QWDecisionTopologyAttn.SplitKScratch?
        if recSplits >= 2 {
            let oElems = recSplits * qLen * descriptor.qHeads * descriptor.headDim
            let mlElems = recSplits * qLen * descriptor.qHeads
            let useTransient = (oElems * 4) > (64 << 20)
            let pO = useTransient
                ? try scratchArena.transientTensor(shape: [oElems], dtype: .f32)
                : try scratchArena.tensor(key: "topoSplitO", shape: [oElems], dtype: .f32)
            let pM = try scratchArena.tensor(key: "topoSplitM", shape: [mlElems], dtype: .f32)
            let pL = try scratchArena.tensor(key: "topoSplitL", shape: [mlElems], dtype: .f32)
            splitKScratch = QWDecisionTopologyAttn.SplitKScratch(
                partialO: pO, partialM: pM, partialL: pL, maxSplits: recSplits
            )
        } else {
            splitKScratch = nil
        }
        let (_, posMeta) = try encodeBackboneInputs(
            enc: enc, items: [suffixItem], seqOffsets: [0], totalSeqLen: qLen,
            tileRows: qLen, hidden: descriptor.hidden, paddedElems: bufs.paddedElems,
            x16: bufs.x16, normedTile16: bufs.normedTile16,
            scratchTile32: bufs.scratchTile32, residualF32: bufs.residualF32
        )
        let fullGroups = buildGroupIds(
            seqLen: totalSeqLen, stateEndPos: item.stateEndPos, questionSpans: item.questionSpans
        )
        let fullGroupT = try scratchArena.tensorI32(key: "groupIds", values: fullGroups, shape: [totalSeqLen])
        let suffixPosT = try scratchArena.tensorI32(key: "posIds", values: posMeta.flatPosIds, shape: [qLen])
        let maxPosNeeded = max(totalSeqLen, posMeta.maxPosId + 1)
        let ropes = try scratchArena.ropeTables(for: descriptor, maxSeqLen: maxPosNeeded)
        return CacheHitSetup(
            suffixItem: suffixItem, bufs: bufs, splitKScratch: splitKScratch,
            fullGroupT: fullGroupT, suffixPosT: suffixPosT, ropes: ropes
        )
    }

    private func executeSingleCBStateCacheHit(
        item: PreparedDecisionSeq,
        suffixItem: PreparedDecisionSeq,
        entry: QWDecisionStateCache.Entry,
        stateLen: Int,
        totalSeqLen: Int,
        qLen: Int,
        candidateIds: [Int]
    ) throws -> [(slotIdx: Int, output: QWDecisionSlotOutput)] {
        guard let (cb, enc) = hal.begin() else {
            throw QWDecisionError.backendFailed("failed to open Metal CB for single-CB state hit")
        }
        let setup = try prepareStateCacheHitInputs(
            enc: enc, item: item, suffixItem: suffixItem, totalSeqLen: totalSeqLen, qLen: qLen
        )
        let useFused = supportsFusedRMSResidualStream && setup.bufs.residualF32 != nil
        var preNormReady = false
        var didFinalNorm = false
        let totalLayers = weights.layers.count
        for l in 0..<totalLayers {
            try encodeStateCacheHitLayer(
                enc: enc, layer: weights.layers[l], layerIndex: l,
                cbEndLayer: totalLayers, item: item, entry: entry, setup: setup,
                stateLen: stateLen, totalSeqLen: totalSeqLen, qLen: qLen,
                useFusedResidual: useFused, preNormReady: &preNormReady, didFinalNorm: &didFinalNorm
            )
        }
        if !didFinalNorm, let fn = weights.finalNorm {
            try encodeInPlaceTiledNorm(
                enc, x16: setup.bufs.x16, norm: fn, tmpTile16: setup.bufs.normedTile16,
                totalRows: qLen, tileRows: qLen, hidden: descriptor.hidden
            )
        }
        return try encodeAndFinishReadoutHeads(
            enc: enc, cb: cb, items: [setup.suffixItem], seqOffsets: [0],
            final16: setup.bufs.x16, totalSeqLen: qLen, candidateIds: candidateIds
        )
    }

    private func encodeStateCacheHitLayer(
        enc: any MTLComputeCommandEncoder,
        layer: QWDecisionLoadedLayer,
        layerIndex: Int,
        cbEndLayer: Int,
        item: PreparedDecisionSeq,
        entry: QWDecisionStateCache.Entry,
        setup: CacheHitSetup,
        stateLen: Int,
        totalSeqLen: Int,
        qLen: Int,
        useFusedResidual: Bool,
        preNormReady: inout Bool,
        didFinalNorm: inout Bool
    ) throws {
        guard case .attn(let aw) = layer.op else {
            throw QWDecisionError.backendFailed("state cache hit requires full-attention layers")
        }
        let bufs = setup.bufs
        let hidden = descriptor.hidden
        let qHeads = descriptor.qHeads
        let kvHeads = descriptor.kvHeads
        let headDim = descriptor.headDim
        let useFused = useFusedResidual && bufs.residualF32 != nil
        let normedSlice = bufs.normedTile16.slice(byteOffset: 0, count: qLen * hidden, dtype: .f16)
        let preMutates = (aw.qProj.needsRotation || aw.kProj.needsRotation || aw.vProj.needsRotation)
            && hal.weightBasis.rotatesActivations
        let blockIn16: QWTensorValue
        let preBlockAlreadyRotated: Bool

        if useFused, let res32 = bufs.residualF32, let preNorm = layer.preBlockNorm {
            let fusePreRot = preBlockFusesFwht(layer)
            if !preNormReady {
                try encodeFusedPreNormFromResidual(
                    enc, residual32: res32, norm: preNorm, out16: normedSlice,
                    rows: qLen, applyFwht32: fusePreRot
                )
            }
            preNormReady = false
            blockIn16 = normedSlice
            preBlockAlreadyRotated = fusePreRot
        } else {
            blockIn16 = try encodeOptionalNorm(
                enc, x16: bufs.x16, norm: layer.preBlockNorm, out16: bufs.normedTile16,
                rows: qLen, hidden: hidden, paddedElems: bufs.paddedElems, allowAlias: !preMutates
            )
            preBlockAlreadyRotated = false
        }
        let g16 = bufs.gateTile16?.slice(byteOffset: 0, count: qLen * qHeads, dtype: .f16)
        if let gateProj = aw.gateProj, let g16 {
            try encodeLinear(enc, w: gateProj, x16: blockIn16, y16: g16, scratch32: bufs.scratchTile32, rows: qLen)
        }
        if !preBlockAlreadyRotated && preMutates {
            try QWGemm.encodeFwht32(enc, hal: hal, x: blockIn16, count: qLen * hidden)
            enc.memoryBarrier(scope: .buffers)
        }

        let rt = setup.ropes[aw.ropeKind] ?? setup.ropes["default"]
        let (qActive, kActive) = try encodeAttentionQKVProjection(
            enc, aw: aw, blockIn16: blockIn16, bufs: bufs,
            items: [setup.suffixItem], seqOffsets: [0], posTensor: setup.suffixPosT, rt: rt, rows: qLen
        )
        let (attnTopo, mediaLen) = resolveAttentionTopology(aw: aw, item: item)
        try topoAttn.encodePrefill(
            enc, q: qActive, k: kActive, v: bufs.vBuf16, groupIds: setup.fullGroupT,
            out: bufs.attnOutTile16, seqLen: totalSeqLen, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
            topology: attnTopo, stateEndPos: stateLen, mediaPrefixLen: mediaLen, slidingWindow: 0,
            qLen: qLen, qOffset: stateLen,
            kState: entry.kSlice(layer: layerIndex), vState: entry.vSlice(layer: layerIndex),
            splitKVLen: stateLen, splitKScratch: setup.splitKScratch
        )
        if aw.gateProj != nil, let g16 {
            enc.memoryBarrier(scope: .buffers)
            try topoAttn.encodeHeadwiseSigmoidGate(
                enc, out: bufs.attnOutTile16, gate: g16, seqLen: qLen, qHeads: qHeads, headDim: headDim
            )
        }
        enc.memoryBarrier(scope: .buffers)
        if aw.oProj.needsRotation && hal.weightBasis.rotatesActivations {
            try QWGemm.encodeFwht32(enc, hal: hal, x: bufs.attnOutTile16, count: qLen * qHeads * headDim)
            enc.memoryBarrier(scope: .buffers)
        }
        if useFused, let res32 = bufs.residualF32, let preFFN = layer.preFFNNorm {
            let ffnRot = ((layer.w13?.needsRotation ?? false) || (layer.w1?.needsRotation ?? false))
                && hal.weightBasis.rotatesActivations
            try encodeFusedOutResidual(
                enc, w: aw.oProj, bias: aw.oBias, in16: bufs.attnOutTile16,
                residual32: res32, branch16: bufs.branchTile16, scratch32: bufs.scratchTile32,
                rows: qLen, nextNorm: preFFN, nextOut16: normedSlice, applyFwht32: ffnRot
            )
            let xSlice = bufs.x16.slice(byteOffset: 0, count: qLen * hidden, dtype: .f16)
            let target = fusedPostFFNTarget(
                layerIndex: layerIndex, cbEndLayer: cbEndLayer, normedSlice: normedSlice, x16Slice: xSlice
            )
            try encodeFusedFFNBlock(
                enc, layer: layer, rows: qLen, ffnSrc16: normedSlice,
                residual32: res32, branch16: bufs.branchTile16,
                ffnGu16: bufs.ffnGuTile16, ffnAct16: bufs.ffnActTile16, scratch32: bufs.scratchTile32,
                nextNorm: target.nextNorm, nextOut16: target.nextOut16,
                nextApplyFwht32: target.applyFwht32, castToX16: target.castToX16
            )
            if target.nextNorm != nil && !target.didFinalNorm { preNormReady = true }
            if target.didFinalNorm { didFinalNorm = true }
            return
        }
        try encodeOutAndResidual(
            enc: enc, w: aw.oProj, bias: aw.oBias, in16: bufs.attnOutTile16, branch16: bufs.branchTile16,
            postNorm: layer.postBlockNorm, x16: bufs.x16, residualF32: bufs.residualF32,
            scratch32: bufs.scratchTile32, seqLen: qLen, hidden: hidden
        )
        enc.memoryBarrier(scope: .buffers)
        try encodeFFNBlock(
            enc: enc, layer: layer, rows: qLen, paddedElems: bufs.paddedElems,
            x16: bufs.x16, residualF32: bufs.residualF32,
            normed16: bufs.normedTile16, branch16: bufs.branchTile16,
            ffnGu16: bufs.ffnGuTile16, ffnAct16: bufs.ffnActTile16, scratch32: bufs.scratchTile32
        )
    }
}
