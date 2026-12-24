// QWDecisionPackEngine.swift — Capability-dispatched native Metal 4 backend for System-1 decision packs.

import Dispatch
import Foundation
import ImageIO
import os
import QWAlloc
import QWAttn
import QWCore
import QWDecision
import QWGDN
import QWHAL
import QWHead
import QWMM
import QWQuant
import QWVision

/// Executes single-pass System-1 decisions and embeddings natively on Metal 4 across all head kinds.
public final class QWDecisionPackEngine: QWDecisionExecutionBackend, QWEmbeddingExecutionBackend, @unchecked Sendable {
    public let descriptor: QWModelDescriptor
    public let decisionConfig: QWDecisionModelConfig
    public let maxContextLength: Int
    public var embeddingDimension: Int { descriptor.hidden }
    public let gpuTurnArbitrator: QWGPUTurnArbitrator?
    public let isSidecar: Bool
    public let visionBackend: (any QWVisionBackend)?
    public let loadVision: Bool

    public var capabilities: QWDecisionCapabilities {
        decisionConfig.capabilities(
            maxContextLength: maxContextLength,
            hasVision: loadVision && (visionBackend?.isVisionEnabled ?? false),
            isCoreAIBundle: false
        )
    }

    public var stateCacheStats: QWDecisionStateCacheStats? {
        guard QWDecisionStateCache.isEnabled, capabilities.supportsIsolatedPacking else { return nil }
        return stateCache.statsSnapshot(workingSetBytes: Int(hal.device.recommendedMaxWorkingSetSize))
    }

    let hal: QWHal
    let weights: QWDecisionPackWeights
    let shortConv: QWShortConv
    let topoAttn: QWDecisionTopologyAttn
    let headOp: QWDecisionHeadOperator
    let scratchArena: QWDecisionScratchArena
    let stateCache = QWDecisionStateCache()
    private let executionGate = QWDecisionExecutionGate()

    static let evalQueue = DispatchQueue(label: "qwegn.decision.pack.metal", qos: .userInteractive)
    private static let maxImageSourceBytes = 20 * 1024 * 1024
    private static let maxImageDimension = 16_384
    private static let maxImageArea: Int64 = 67_108_864

    /// Returns true when `descriptor` and `root` are runnable by the generalized Metal 4 decision engine.
    public static func canLoad(descriptor: QWModelDescriptor, root: QWModelRoot) -> Bool {
        guard descriptor.decisionConfig != nil else { return false }
        guard root.kind == .qwp1 || root.kind == .safetensorsSingle || root.kind == .safetensorsSharded else { return false }
        guard descriptor.numLayers > 0, descriptor.layerTypes.count == descriptor.numLayers else { return false }
        guard (descriptor.numExperts ?? 0) == 0, (descriptor.denseIntermediate ?? 0) > 0 else {
            return false
        }
        switch descriptor.activationKind {
        case .silu, .gelu, .geluTanh:
            break
        case .situ, .clampedReLU2:
            return false
        }
        let supported: Set<String> = [
            "conv", "shortconv", "centered_conv",
            "full_attention", "sliding_attention", "attention",
            "encoder_attention", "bidirectional_attention",
        ]
        return descriptor.layerTypes.allSatisfy { supported.contains($0) }
    }

    public init(
        packPath: String,
        descriptor: QWModelDescriptor,
        gpuTurnArbitrator: QWGPUTurnArbitrator? = nil,
        isSidecar: Bool = true,
        visionBackend: (any QWVisionBackend)? = nil,
        loadVision: Bool = true
    ) throws {
        guard let dc = descriptor.decisionConfig else {
            throw QWDecisionError.backendFailed("missing decisionConfig for native Metal decision pack")
        }
        let root = QWModelRoot(url: URL(fileURLWithPath: packPath))
        let geometry = QWModelGeometry(descriptor: descriptor)
        let quantProfile = try QWDecisionWeightLoader.probeQuantProfile(root: root, descriptor: descriptor)
        let usesRotated = quantProfile.usesRotated
        let hal = try QWHal(geometry: geometry, weightBasis: usesRotated ? .rotated : .standard)
        self.hal = hal
        self.descriptor = descriptor
        self.decisionConfig = dc
        self.maxContextLength = descriptor.effectiveDecisionContextLength
        self.gpuTurnArbitrator = gpuTurnArbitrator
        self.isSidecar = isSidecar
        self.visionBackend = visionBackend
        self.loadVision = loadVision
        let layerTypeSet = Set(descriptor.layerTypes)
        let hasShortConv = !layerTypeSet.isDisjoint(with: ["conv", "shortconv", "centered_conv"])
        let hasAttn = !layerTypeSet.isDisjoint(with: [
            "full_attention", "sliding_attention", "attention",
            "encoder_attention", "bidirectional_attention",
        ])
        _ = try hal.prewarm(specs: QWRuntimeDoorPlanner.planDecision(
            halCaps: hal.caps,
            hasShortConv: hasShortConv,
            hasAttn: hasAttn,
            activationKind: descriptor.activationKind,
            isRotated: usesRotated,
            containerKinds: quantProfile.containers,
            hasVision: loadVision && (visionBackend?.isVisionEnabled ?? false)
        ))
        self.weights = try QWDecisionWeightLoader.load(
            root: root, descriptor: descriptor, hal: hal, preopenedPack: quantProfile.pack
        )
        self.shortConv = try QWShortConv(hal: hal)
        self.topoAttn = try QWDecisionTopologyAttn(hal: hal)
        self.headOp = try QWDecisionHeadOperator(hal: hal)
        self.scratchArena = QWDecisionScratchArena(hal: hal)
        if quantProfile.containers.contains(where: { $0.isInt8NAX || $0.isSWAR }) {
            var maxK = max(geometry.hidden, max(geometry.intermediate, geometry.qHeads * geometry.headDim))
            if let pack = quantProfile.pack {
                for entry in pack.tensors.values where entry.isInt8NAX || entry.isSWAR {
                    if let cols = entry.shape.last { maxK = max(maxK, cols) }
                }
            }
            _ = try hal.prepareW4A8Scratch(maxRows: 4096, maxK: maxK)
        }
        hal.freezePipelines()
    }

    public func evaluate(_ request: QWDecisionBackendBatchRequest) async throws -> QWDecisionBackendOutput {
        let t0 = ContinuousClock.now
        let grouped = request.slots.enumerated().reduce(into: [Int: [(Int, QWDecisionSlotTarget)]]()) { acc, pair in
            acc[pair.element.sequenceIndex, default: []].append((pair.offset, pair.element))
        }
        let sortedSeqs = grouped.keys.sorted()
        let batchHasAnyImages = sortedSeqs.contains { seqIdx in
            seqIdx >= 0 && seqIdx < request.sequences.count && !request.sequences[seqIdx].images.isEmpty
        }
        if let vb = visionBackend {
            if batchHasAnyImages {
                guard loadVision, vb.isVisionEnabled else {
                    throw QWDecisionError.backendFailed("Vision tower is disabled (--no-load-vision) or unavailable for this model")
                }
                try vb.prepareForPrompt(hasImages: true)
            } else if vb.isLoaded {
                try vb.prepareForPrompt(hasImages: false)
            }
        }
        var encodedCache: [Data: (grid: QWVisionGrid, features: [Float])] = [:]
        var prepared: [PreparedDecisionSeq] = []
        prepared.reserveCapacity(sortedSeqs.count)

        for seqIdx in sortedSeqs {
            guard seqIdx >= 0 && seqIdx < request.sequences.count else {
                throw QWDecisionError.invalidQuestion("sequence index \(seqIdx) out of bounds")
            }
            let seq = request.sequences[seqIdx]
            let entries = grouped[seqIdx] ?? []
            prepared.append(try await prepareSequence(seq: seq, entries: entries, cache: &encodedCache))
        }

        let candIds = request.uniqueCandidateTokenIds.isEmpty
            ? Array(Set(request.slots.flatMap { $0.candidateTokenGroups.flatMap { $0 } })).sorted()
            : request.uniqueCandidateTokenIds
        let slotCount = request.slots.count
        let evalClosure: @Sendable () async throws -> [QWDecisionSlotOutput] = { [self, prepared, candIds, slotCount] in
            var out = [QWDecisionSlotOutput](repeating: QWDecisionSlotOutput(), count: slotCount)
            let seqRes = try await self.executeBatchAsync(prepared, candidateIds: candIds)
            for (slotIdx, val) in seqRes {
                if slotIdx < out.count { out[slotIdx] = val }
            }
            return out
        }

        let slotOutputs: [QWDecisionSlotOutput] = try await executionGate.withExclusiveAccess { [self, evalClosure] in
            if self.isSidecar, let arb = self.gpuTurnArbitrator {
                return try await arb.runHighPrioritySidecar { try await evalClosure() }
            }
            return try await evalClosure()
        }

        let elapsed = t0.duration(to: ContinuousClock.now)
        let latencyMs = Double(elapsed.components.seconds) * 1000.0 + Double(elapsed.components.attoseconds) / 1e15
        let promptTokens = prepared.reduce(0) { $0 + $1.tokens.count }
        return QWDecisionBackendOutput(
            slotOutputs: slotOutputs, promptTokens: promptTokens, latencyMs: (latencyMs * 100.0).rounded() / 100.0
        )
    }

    /// Computes pooled, Matryoshka-truncated, L2-normalized embeddings in coalesced Metal 4 batches.
    public func embedBatch(
        tokenBatches: [[Int]],
        pooling: QWDecisionModelConfig.PoolingKind,
        normalize: Bool,
        truncateDimensions: Int?
    ) async throws -> (embeddings: [[Float]], promptTokens: Int, latencyMs: Double) {
        try await embedBatch(
            tokenBatches: tokenBatches,
            pooling: pooling,
            normalize: normalize,
            truncateDimensions: truncateDimensions,
            priority: .foreground
        )
    }

    /// Computes pooled embeddings with explicit GPU arbitration and execution-gate priority.
    public func embedBatch(
        tokenBatches: [[Int]],
        pooling: QWDecisionModelConfig.PoolingKind,
        normalize: Bool,
        truncateDimensions: Int?,
        priority: QWGPUTurnPriority
    ) async throws -> (embeddings: [[Float]], promptTokens: Int, latencyMs: Double) {
        guard !tokenBatches.isEmpty else { return ([], 0, 0) }
        if let vb = visionBackend, vb.isLoaded { try vb.prepareForPrompt(hasImages: false) }
        let t0 = ContinuousClock.now
        let prepared: [PreparedDecisionSeq] = tokenBatches.map { toks in
            let clamped = Array(toks.prefix(maxContextLength))
            return PreparedDecisionSeq(
                tokens: clamped, positionIds: nil, visualSpans: [], encodedImages: [],
                topology: decisionConfig.topology, stateEndPos: 0, questionSpans: [],
                markerPositions: [], chain: "default",
                expandedStateLen: 0, origToExpandedPtr: [], origPtrLen: 0, slotTargets: []
            )
        }
        let promptTokens = prepared.reduce(0) { $0 + $1.tokens.count }
        let isBg = (priority == .background)
        let maxCoalesce: Int? = isBg ? (isPreemptibleSidecar ? 1024 : 2048) : nil
        let cbOverride: Double? = (isBg && isPreemptibleSidecar) ? 25.0 : nil
        let runClosure: @Sendable () async throws -> [[Float]] = {
            [self, prepared, pooling, normalize, truncateDimensions, maxCoalesce, cbOverride] in
            try await self.executeEmbedBatchAsync(
                prepared, pooling: pooling, normalize: normalize, truncateDimensions: truncateDimensions,
                maxCoalesceTokens: maxCoalesce, cbBudgetOverrideMs: cbOverride
            )
        }
        let vectors: [[Float]]
        if isBg, self.isSidecar, let arb = self.gpuTurnArbitrator {
            var resolved: [[Float]]?
            while resolved == nil {
                try Task.checkCancellation()
                try await arb.waitForBackgroundIdle()
                resolved = try await executionGate.withExclusiveAccess(priority: .background) { [runClosure, arb] in
                    guard arb.tryAcquireBackgroundSidecarTurn() else { return nil }
                    do {
                        let res = try await runClosure()
                        arb.releaseSidecarTurn()
                        return res
                    } catch {
                        arb.releaseSidecarTurn()
                        throw error
                    }
                }
            }
            vectors = resolved ?? []
        } else {
            vectors = try await executionGate.withExclusiveAccess(priority: priority) { [self, runClosure] in
                if self.isSidecar, let arb = self.gpuTurnArbitrator {
                    return try await arb.runHighPrioritySidecar { try await runClosure() }
                }
                return try await runClosure()
            }
        }
        let elapsed = t0.duration(to: ContinuousClock.now)
        let latencyMs = Double(elapsed.components.seconds) * 1000.0 + Double(elapsed.components.attoseconds) / 1e15
        return (vectors, promptTokens, (latencyMs * 100.0).rounded() / 100.0)
    }

    private func prepareSequence(
        seq: QWDecisionSequenceInput,
        entries: [(Int, QWDecisionSlotTarget)],
        cache: inout [Data: (grid: QWVisionGrid, features: [Float])]
    ) async throws -> PreparedDecisionSeq {
        let rawPtrLen = seq.pointerValidMask.isEmpty ? max(1, seq.stateEndPosition) : seq.pointerValidMask.count
        if seq.images.isEmpty {
            let slotTargets = entries.map { (slotIdx: $0.0, pos: $0.1.tokenPosition, endPos: $0.1.pointerEndPosition, isPtr: $0.1.isPointerSlot) }
            return PreparedDecisionSeq(
                tokens: seq.tokenIds, positionIds: seq.positionIds, visualSpans: [], encodedImages: [],
                topology: seq.topology, stateEndPos: seq.stateEndPosition, questionSpans: seq.questionSpans,
                markerPositions: seq.markerPositions, chain: seq.chain,
                expandedStateLen: min(rawPtrLen, seq.tokenIds.count), origToExpandedPtr: [], origPtrLen: rawPtrLen,
                slotTargets: slotTargets
            )
        }
        guard loadVision, let vb = visionBackend, vb.isVisionEnabled else {
            throw QWDecisionError.backendFailed("Vision tower is disabled (--no-load-vision) or unavailable for this model")
        }
        let visCap = decisionConfig.visionMaxPixels ?? 1_638_400
        let spec = QWMMSpec(visionConfig: vb.visionConfig, minPixels: 65_536, maxPixels: 16_777_216)
        var encodedImages: [(grid: QWVisionGrid, features: [Float])] = []
        encodedImages.reserveCapacity(seq.images.count)
        for imgData in seq.images {
            if let cached = cache[imgData] {
                encodedImages.append(cached)
            } else {
                let encoded = try await Self.encodeImage(imgData, capPixelsBudget: visCap, spec: spec, backend: vb)
                cache[imgData] = encoded
                encodedImages.append(encoded)
            }
        }
        return try Self.expandMultimodalSequence(
            seq: seq, entries: entries, encodedImages: encodedImages, spec: spec, rawPtrLen: rawPtrLen
        )
    }

    private static func expandMultimodalSequence(
        seq: QWDecisionSequenceInput,
        entries: [(Int, QWDecisionSlotTarget)],
        encodedImages: [(grid: QWVisionGrid, features: [Float])],
        spec: QWMMSpec,
        rawPtrLen: Int
    ) throws -> PreparedDecisionSeq {
        let placeholders = seq.tokenIds.indices.filter { seq.tokenIds[$0] == spec.imageToken }
        guard placeholders.count == encodedImages.count else {
            throw QWDecisionError.invalidQuestion("expected \(encodedImages.count) image placeholders, found \(placeholders.count)")
        }
        let phSet = Dictionary(uniqueKeysWithValues: placeholders.enumerated().map { ($1, $0) })
        var expandedTokens: [Int] = []
        var visualSpans: [QWVisualSpan] = []
        var origToExp = [Int?](repeating: nil, count: seq.tokenIds.count + 1)

        for i in 0..<seq.tokenIds.count {
            origToExp[i] = expandedTokens.count
            if let imgIdx = phSet[i] {
                let startTok = expandedTokens.count
                let g = encodedImages[imgIdx].grid
                let nTok = g.tokens
                for _ in 0..<nTok { expandedTokens.append(spec.imageToken) }
                visualSpans.append(QWVisualSpan(
                    tokenOffset: startTok, tokenCount: nTok, embeddings: encodedImages[imgIdx].features,
                    gridT: g.t, gridH: g.h, gridW: g.w, spatialMergeSize: spec.merge
                ))
            } else {
                expandedTokens.append(seq.tokenIds[i])
            }
        }
        origToExp[seq.tokenIds.count] = expandedTokens.count

        func mapBoundary(_ origPos: Int) -> Int {
            let clamped = max(0, min(seq.tokenIds.count, origPos))
            return origToExp[clamped] ?? expandedTokens.count
        }
        let shiftedStateEnd = mapBoundary(seq.stateEndPosition)
        let shiftedQSpans = seq.questionSpans.map { mapBoundary($0.lowerBound)..<mapBoundary($0.upperBound) }
        let shiftedMarkers = seq.markerPositions.map { mapBoundary($0) }
        let shiftedSlots = entries.map { (idx, target) -> (Int, Int, Int?, Bool) in
            let p = mapBoundary(target.tokenPosition)
            let pe = target.pointerEndPosition.map { mapBoundary($0) }
            return (idx, p, pe, target.isPointerSlot)
        }
        let clampedPtrLen = min(rawPtrLen, seq.tokenIds.count)
        let expPtrLen = mapBoundary(clampedPtrLen)
        let ptrMap: [Int?] = (0..<clampedPtrLen).map { origIdx in
            if !seq.pointerValidMask.isEmpty && !seq.pointerValidMask[origIdx] { return nil }
            return origToExp[origIdx]
        }
        return PreparedDecisionSeq(
            tokens: expandedTokens, positionIds: nil, visualSpans: visualSpans, encodedImages: encodedImages,
            topology: seq.topology, stateEndPos: shiftedStateEnd, questionSpans: shiftedQSpans,
            markerPositions: shiftedMarkers, chain: seq.chain,
            expandedStateLen: expPtrLen, origToExpandedPtr: ptrMap, origPtrLen: clampedPtrLen,
            slotTargets: shiftedSlots
        )
    }

    private static func encodeImage(
        _ data: Data, capPixelsBudget: Int, spec: QWMMSpec, backend: any QWVisionBackend
    ) async throws -> (grid: QWVisionGrid, features: [Float]) {
        let header: QWImageHeaderInfo
        let source: CGImageSource
        do {
            (source, header) = try qwInspectImageHeader(
                data: data,
                maxSourceBytes: maxImageSourceBytes,
                maxDimension: maxImageDimension,
                maxArea: maxImageArea
            )
        } catch let err as QWOrientedImageError {
            throw QWDecisionError.invalidQuestion(err.description)
        }
        // Apply d1 `cap_pixels` before `smartResize(..., maxPixels: 16_777_216)` matching HF processor.
        var capW = header.width
        var capH = header.height
        if Double(header.width) * Double(header.height) > Double(capPixelsBudget) {
            let scale = (Double(capPixelsBudget) / (Double(header.width) * Double(header.height))).squareRoot()
            capW = max(1, Int(Double(header.width) * scale))
            capH = max(1, Int(Double(header.height) * scale))
        }
        let resized = try QWMMConfig.smartResize(height: capH, width: capW, maxPixels: spec.maxPixels, spec: spec)
        let grid = try QWVisionGrid(t: 1, h: resized.h / spec.patch, w: resized.w / spec.patch, spec: spec)
        guard let full = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw QWDecisionError.invalidQuestion("Failed to decode CGImage")
        }
        let oriented: QWOrientedRGBImage
        do {
            oriented = try qwRenderOrientedRGBSlab(
                cgImage: full, targetWidth: resized.w, targetHeight: resized.h, orientation: header.orientation
            )
        } catch let err as QWOrientedImageError {
            throw QWDecisionError.backendFailed(err.description)
        }
        let patches = try qwBuildPatchSlab(imageRGB: oriented.rgb, height: resized.h, width: resized.w, grid: grid)
        let features = try await backend.encode(
            patches: patches, grid: grid.plan, bins: grid.interpBins, posIds: grid.ropePositions
        )
        return (grid, features)
    }
}

/// Priority-aware FIFO async mutex serializing single-engine `scratchArena` ownership across GPU yields.
private final class QWDecisionExecutionGate: @unchecked Sendable {
    private struct State {
        var busy: Bool = false
        var foregroundWaiters: [CheckedContinuation<Void, Never>] = []
        var backgroundWaiters: [CheckedContinuation<Void, Never>] = []
    }

    private let state = OSAllocatedUnfairLock(initialState: State())

    func withExclusiveAccess<T: Sendable>(
        priority: QWGPUTurnPriority = .foreground,
        _ body: () async throws -> T
    ) async rethrows -> T {
        let immediate = state.withLock { s -> Bool in
            if !s.busy {
                s.busy = true
                return true
            }
            return false
        }
        if !immediate {
            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                let resumeNow = state.withLock { s -> Bool in
                    if !s.busy {
                        s.busy = true
                        return true
                    }
                    if priority == .foreground {
                        s.foregroundWaiters.append(cont)
                    } else {
                        s.backgroundWaiters.append(cont)
                    }
                    return false
                }
                if resumeNow { cont.resume() }
            }
        }
        defer {
            let next = state.withLock { s -> CheckedContinuation<Void, Never>? in
                if !s.foregroundWaiters.isEmpty {
                    return s.foregroundWaiters.removeFirst()
                }
                if !s.backgroundWaiters.isEmpty {
                    return s.backgroundWaiters.removeFirst()
                }
                s.busy = false
                return nil
            }
            next?.resume()
        }
        return try await body()
    }
}
