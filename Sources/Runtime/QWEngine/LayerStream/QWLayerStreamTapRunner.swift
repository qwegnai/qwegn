// QWLayerStreamTapRunner.swift — Layer-major activation-streaming runner for tap and top-K export.
// Bounds wired UMA via unified liveBudget admission, adaptive 2-slot async prefetch, and 2-CB framing.
import Darwin
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWHyperPLE
import QWKV
import QWLoad
import QWQuant

public enum QWLayerStreamError: Error, Sendable, CustomStringConvertible {
    case unsupportedSource(String)
    case invalidConfiguration(String)
    case insufficientMemory(String)

    public var description: String {
        switch self {
        case .unsupportedSource(let m): return "QWLayerStreamTapRunner: unsupported source — \(m)"
        case .invalidConfiguration(let m): return "QWLayerStreamTapRunner: invalid configuration — \(m)"
        case .insufficientMemory(let m): return "QWLayerStreamTapRunner: insufficient memory — \(m)"
        }
    }
}

public struct QWLayerStreamTapConfig: @unchecked Sendable {
    public let activeInputIds: [Int32]
    public let rowOffsets: [Int]
    public let rowLengths: [Int]
    public let targetLayerIds: [Int]
    public let layerTapDirLayers: [Int]
    public let topK: Int
    public let supervisedFlatPositions: [Int]?
    public let kvMode: QWKVMode
    public let kvModeRaw: String
    public let maxChunkRows: Int
    public let scratchDirectory: URL?
    public let osReserveGiB: Double?
    public let pleRows: (any FNNgramRows)?

    public var totalTokens: Int { activeInputIds.count }
    public var rowCount: Int { rowLengths.count }

    public init(
        activeInputIds: [Int32],
        rowOffsets: [Int],
        rowLengths: [Int],
        targetLayerIds: [Int],
        layerTapDirLayers: [Int] = [],
        topK: Int = 0,
        supervisedFlatPositions: [Int]? = nil,
        kvMode: QWKVMode = .f16,
        kvModeRaw: String = "f16",
        maxChunkRows: Int = 512,
        scratchDirectory: URL? = nil,
        osReserveGiB: Double? = nil,
        pleRows: (any FNNgramRows)? = nil
    ) {
        self.activeInputIds = activeInputIds
        self.rowOffsets = rowOffsets
        self.rowLengths = rowLengths
        self.targetLayerIds = targetLayerIds
        self.layerTapDirLayers = layerTapDirLayers
        self.topK = topK
        self.supervisedFlatPositions = supervisedFlatPositions
        self.kvMode = kvMode
        self.kvModeRaw = kvModeRaw
        self.maxChunkRows = max(1, maxChunkRows)
        self.scratchDirectory = scratchDirectory
        self.osReserveGiB = osReserveGiB
        self.pleRows = pleRows
    }

    public init(
        sequences: [[Int]],
        targetLayerIds: [Int],
        layerTapDirLayers: [Int] = [],
        topK: Int = 0,
        supervisedFlatPositions: [Int]? = nil,
        kvMode: QWKVMode = .f16,
        kvModeRaw: String = "f16",
        maxChunkRows: Int = 512,
        scratchDirectory: URL? = nil,
        osReserveGiB: Double? = nil,
        pleRows: (any FNNgramRows)? = nil
    ) {
        var ids: [Int32] = []
        var offs: [Int] = [0]
        var lens: [Int] = []
        ids.reserveCapacity(sequences.reduce(0) { $0 + $1.count })
        offs.reserveCapacity(sequences.count + 1)
        lens.reserveCapacity(sequences.count)
        for seq in sequences {
            for t in seq { ids.append(Int32(t)) }
            lens.append(seq.count)
            offs.append(ids.count)
        }
        self.init(
            activeInputIds: ids, rowOffsets: offs, rowLengths: lens,
            targetLayerIds: targetLayerIds, layerTapDirLayers: layerTapDirLayers,
            topK: topK, supervisedFlatPositions: supervisedFlatPositions,
            kvMode: kvMode, kvModeRaw: kvModeRaw, maxChunkRows: maxChunkRows,
            scratchDirectory: scratchDirectory, osReserveGiB: osReserveGiB, pleRows: pleRows)
    }
}

public struct QWLayerStreamTapCallbacks: @unchecked Sendable {
    public let onTargetTapSlice: ((_ slot: Int, _ tokenStart: Int, _ tokenCount: Int, _ bf16U16: UnsafeBufferPointer<UInt16>) throws -> Void)?
    public let onLayerDirBegin: ((_ layerIndex: Int) throws -> Void)?
    public let onLayerDirChunk: ((_ bf16Bytes: Data) throws -> Void)?
    public let onLayerDirEnd: (() throws -> Void)?
    public let onTopKChunk: ((_ tokenStart: Int, _ tokenCount: Int, _ indices: [Int32], _ logprobsF16Bits: [UInt16]) throws -> Void)?
    public let onBudgetPlanned: ((_ budget: QWLayerStreamBudgetPlan) throws -> Void)?
    public let onProgress: ((_ message: String) -> Void)?

    public init(
        onTargetTapSlice: ((_ slot: Int, _ tokenStart: Int, _ tokenCount: Int, _ bf16U16: UnsafeBufferPointer<UInt16>) throws -> Void)? = nil,
        onLayerDirBegin: ((_ layerIndex: Int) throws -> Void)? = nil,
        onLayerDirChunk: ((_ bf16Bytes: Data) throws -> Void)? = nil,
        onLayerDirEnd: (() throws -> Void)? = nil,
        onTopKChunk: ((_ tokenStart: Int, _ tokenCount: Int, _ indices: [Int32], _ logprobsF16Bits: [UInt16]) throws -> Void)? = nil,
        onBudgetPlanned: ((_ budget: QWLayerStreamBudgetPlan) throws -> Void)? = nil,
        onProgress: ((_ message: String) -> Void)? = nil
    ) {
        self.onTargetTapSlice = onTargetTapSlice
        self.onLayerDirBegin = onLayerDirBegin
        self.onLayerDirChunk = onLayerDirChunk
        self.onLayerDirEnd = onLayerDirEnd
        self.onTopKChunk = onTopKChunk
        self.onBudgetPlanned = onBudgetPlanned
        self.onProgress = onProgress
    }
}

public struct QWLayerStreamBudgetPlan: Sendable {
    public let liveBudgetBytes: Int
    public let useTierA: Bool
    public let useAsyncPrefetch: Bool
    public let usePinnedLoopArena: Bool
    public let tapStagingMemoryThresholdBytes: Int
    public let pingPongLayout: QWActivationPingPongStore.Layout

    public init(
        liveBudgetBytes: Int,
        useTierA: Bool,
        useAsyncPrefetch: Bool,
        usePinnedLoopArena: Bool,
        tapStagingMemoryThresholdBytes: Int,
        pingPongLayout: QWActivationPingPongStore.Layout
    ) {
        self.liveBudgetBytes = liveBudgetBytes
        self.useTierA = useTierA
        self.useAsyncPrefetch = useAsyncPrefetch
        self.usePinnedLoopArena = usePinnedLoopArena
        self.tapStagingMemoryThresholdBytes = tapStagingMemoryThresholdBytes
        self.pingPongLayout = pingPongLayout
    }
}

public struct QWLayerStreamTapSummary: Sendable {
    public let totalTokens: Int
    public let rowCount: Int
    public let virtualLayers: Int
    public let physicalLayers: Int
    public let activationTier: QWActivationStoreTier
    public let liveBudgetBytes: Int
    public let peakWiredBytes: Int
    public let tapStagingMemoryThresholdBytes: Int
    public let usedAsyncPrefetch: Bool
    public let usedPinnedLoopArena: Bool
    public let topKTokensEmitted: Int
    public let elapsedSeconds: Double
}

public enum QWLayerStreamTapRunner {
    private static let maxLiveBudgetBytes: Int = 22 << 30
    private static let reclaimableSafetyBytes: Int = 4 << 30
    private static let maxTapStagingRAMBytes: Int = 2_684_354_560
    private static let frameTargetTokens: Int = 2048

    private enum MaterializedLayer: @unchecked Sendable {
        case standard(QWEngineDriver.LayerW)
        case hyper(FNGPULayerWeights)
        case ink2(QWInkling2Weights.LayerWeights)
    }

    private final class PrefetchState: @unchecked Sendable {
        private let lock = NSLock()
        private var box: Result<MaterializedLayer, Error>?
        func store(_ result: Result<MaterializedLayer, Error>) { lock.withLock { box = result } }
        func take() -> Result<MaterializedLayer, Error>? {
            lock.withLock { let r = box; box = nil; return r }
        }
    }

    private final class RawPrefetchState: @unchecked Sendable {
        private let lock = NSLock()
        private var err: Error?
        func store(_ e: Error) { lock.withLock { err = e } }
        func take() -> Error? { lock.withLock { let e = err; err = nil; return e } }
    }

    private struct SourceBox: @unchecked Sendable {
        let source: any QWStreamingCheckpointSource
    }

    /// Opens a streaming weight source across `.qwp`, raw HF `.safetensors`, and `mlx8_dir` checkpoints.
    public static func openStreamingSource(
        packURL: URL,
        descriptor: QWModelDescriptor,
        hal: QWHal
    ) throws -> any QWStreamingCheckpointSource {
        try QWHFSafeTensorsLayerStreamer.open(url: packURL, descriptor: descriptor, hal: hal)
    }

    /// Computes unified `liveBudget = min(22 GiB, availableBytes, reclaimable - 4 GiB)`.
    public static func computeLiveBudgetBytes(hal: QWHal, osReserveGiB: Double?) -> Int {
        let snap = QWLiveDeviceMemorySnapshotSource(maxWorkingSetBytes: hal.caps.maxWorkingSetBytes).capture()
        let avail = QWResidencyAdmission.availableBytes(snapshot: snap, osReserveGiB: osReserveGiB)
        let reclaimCap = snap.reclaimableBytes.map { max(0, $0 - reclaimableSafetyBytes) } ?? avail
        return min(maxLiveBudgetBytes, min(avail, reclaimCap > 0 ? reclaimCap : avail))
    }

    /// High-level checkpoint entrypoint owning `QWHal`, streaming source, and optional PLE N-gram resolution.
    public static func runFromCheckpoint(
        packURL: URL,
        descriptor: QWModelDescriptor,
        companionNgramPath: String? = nil,
        config: QWLayerStreamTapConfig,
        callbacks: QWLayerStreamTapCallbacks
    ) throws -> QWLayerStreamTapSummary {
        let geometry = QWModelGeometry(descriptor: descriptor)
        let gdnSig = geometry.gdnGatingConfig.map { $0.outputNormAct == .sigmoid }
        let gdnScale = geometry.gdnGatingConfig?.outputGateScale ?? 1.0
        var hal = try QWHal(geometry: geometry, weightBasis: .standard, gdnNormSigmoid: gdnSig, gdnGateScale: gdnScale)
        let source = try openStreamingSource(packURL: packURL, descriptor: descriptor, hal: hal)
        if source.weightBasis != hal.weightBasis {
            hal = try QWHal(geometry: geometry, weightBasis: source.weightBasis, gdnNormSigmoid: gdnSig, gdnGateScale: gdnScale)
        }
        var resolvedConfig = config
        if resolvedConfig.pleRows == nil && !descriptor.pleModuleIndices.isEmpty {
            let resolvedPLE = try resolveStreamingPLERows(
                packURL: packURL, descriptor: descriptor, companionNgramPath: companionNgramPath)
            resolvedConfig = QWLayerStreamTapConfig(
                activeInputIds: config.activeInputIds, rowOffsets: config.rowOffsets, rowLengths: config.rowLengths,
                targetLayerIds: config.targetLayerIds, layerTapDirLayers: config.layerTapDirLayers,
                topK: config.topK, supervisedFlatPositions: config.supervisedFlatPositions,
                kvMode: config.kvMode, kvModeRaw: config.kvModeRaw, maxChunkRows: config.maxChunkRows,
                scratchDirectory: config.scratchDirectory, osReserveGiB: config.osReserveGiB,
                pleRows: resolvedPLE)
        }
        return try run(source: source, hal: hal, config: resolvedConfig, callbacks: callbacks)
    }

    private static func resolveStreamingPLERows(
        packURL: URL,
        descriptor: QWModelDescriptor,
        companionNgramPath: String?
    ) throws -> (any FNNgramRows)? {
        let dir = QWModelRoot(url: packURL).directory
        let compURL: URL? = companionNgramPath.flatMap {
            $0.isEmpty ? nil : URL(fileURLWithPath: $0).standardizedFileURL
        }
        return try QWHFPLENgramRows.resolvePLEBacking(
            modelDir: dir, descriptor: descriptor, companionNgramPath: compURL)
    }

    /// Computes live budget and checks whether streaming should auto-enable for `packURL`.
    public static func shouldAutoStream(
        packURL: URL,
        descriptor: QWModelDescriptor,
        layerTapDirRequested: Bool,
        osReserveGiB: Double?
    ) -> Bool {
        if layerTapDirRequested { return true }
        let root = QWModelRoot(url: packURL)
        if root.kind != .qwp1 { return true }
        let maxWS = Int(MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize ?? (32 << 30))
        let snap = QWLiveDeviceMemorySnapshotSource(maxWorkingSetBytes: maxWS).capture()
        let avail = QWResidencyAdmission.availableBytes(snapshot: snap, osReserveGiB: osReserveGiB)
        let reclaimCap = snap.reclaimableBytes.map { max(0, $0 - reclaimableSafetyBytes) } ?? avail
        let liveBudget = min(maxLiveBudgetBytes, min(avail, reclaimCap > 0 ? reclaimCap : avail))
        return shouldAutoStream(
            packURL: packURL, descriptor: descriptor,
            layerTapDirRequested: layerTapDirRequested, liveBudgetBytes: liveBudget)
    }

    /// Auto-enables layer streaming on non-`.qwp` directories, `--layer-tap-dir`, or budget overflow.
    public static func shouldAutoStream(
        packURL: URL,
        descriptor: QWModelDescriptor,
        layerTapDirRequested: Bool,
        liveBudgetBytes: Int
    ) -> Bool {
        if layerTapDirRequested { return true }
        let root = QWModelRoot(url: packURL)
        if root.kind != .qwp1 { return true }
        let attrs = try? FileManager.default.attributesOfItem(atPath: packURL.path)
        let fileSize = (attrs?[.size] as? NSNumber)?.intValue ?? 0
        if fileSize > 0 && fileSize > liveBudgetBytes { return true }
        _ = descriptor
        return false
    }

    /// Computes residual layout dimensions for `packURL` without requiring `QWLoad` imports at L8.0.
    public static func residualLayout(
        descriptor: QWModelDescriptor,
        packURL: URL,
        totalTokens: Int
    ) -> QWActivationPingPongStore.Layout {
        let kind: QWCheckpointSourceKind = QWModelRoot(url: packURL).kind == .qwp1 ? .qwp : .rawHF
        return residualLayout(descriptor: descriptor, sourceKind: kind, totalTokens: totalTokens)
    }

    /// Computes residual layout dimensions for the model capability family.
    public static func residualLayout(
        descriptor: QWModelDescriptor,
        sourceKind: QWCheckpointSourceKind,
        totalTokens: Int
    ) -> QWActivationPingPongStore.Layout {
        let geo = QWModelGeometry(descriptor: descriptor)
        if descriptor.inkling2Config != nil {
            return QWActivationPingPongStore.Layout(
                totalTokens: totalTokens, residualWidth: geo.hidden,
                elemDtype: .bf16, isInkling2: true, hiddenSize: geo.hidden)
        }
        let isHyper = (descriptor.hcCount ?? 1) > 1 && geo.mhcConfig == nil
        if isHyper {
            let hc = descriptor.hcCount ?? 1
            return QWActivationPingPongStore.Layout(
                totalTokens: totalTokens, residualWidth: hc * geo.hidden,
                elemDtype: .f32, isInkling2: false, hiddenSize: geo.hidden)
        }
        let mhcStreams = geo.mhcConfig?.streams ?? 1
        let useF32 = (sourceKind != .qwp) || (geo.mhcConfig != nil)
        return QWActivationPingPongStore.Layout(
            totalTokens: totalTokens, residualWidth: mhcStreams * geo.hidden,
            elemDtype: useF32 ? .f32 : .f16, isInkling2: false, hiddenSize: geo.hidden)
    }

    /// Plans unified `liveBudget` priority: 1-slot + Tier B -> Tier A -> 2-slot prefetch / pinnedLoopArena -> RAM tapStaging.
    public static func planBudget(
        hal: QWHal,
        descriptor: QWModelDescriptor,
        source: any QWStreamingCheckpointSource,
        totalTokens: Int,
        hostResidentBytes: Int,
        osReserveGiB: Double?
    ) throws -> QWLayerStreamBudgetPlan {
        let liveBudget = computeLiveBudgetBytes(hal: hal, osReserveGiB: osReserveGiB)
        let layout = residualLayout(descriptor: descriptor, sourceKind: source.sourceKind, totalTokens: totalTokens)
        let slotBytes = source.maxLayerSlabBytes + (8 << 20)
        let tierBWired = 4 * QWActivationPingPongStore.defaultStageWindowBytes
        let baseline = slotBytes + hostResidentBytes + tierBWired
        var remaining = max(0, liveBudget - baseline)

        let tierABytes = layout.totalUMABytes
        let useTierA = tierABytes <= QWActivationPingPongStore.defaultTierACapBytes
            && tierABytes <= Int(hal.device.maxBufferLength)
            && (tierABytes <= tierBWired || (tierABytes - tierBWired) <= remaining)
        if useTierA {
            remaining = max(0, remaining - max(0, tierABytes - tierBWired))
        }

        let headroom = 512 << 20
        let useAsyncPrefetch = remaining >= slotBytes + headroom
        if useAsyncPrefetch { remaining = max(0, remaining - slotBytes) }

        var visitCounts: [Int: Int] = [:]
        for p in descriptor.executionPlan { visitCounts[p, default: 0] += 1 }
        let repeatedLayers = visitCounts.filter { $0.value > 1 }.keys
        let repeatedBytes = repeatedLayers.reduce(0) { $0 + source.layerSlabBytes(for: $1) + (4 << 20) }
        let usePinnedLoopArena = !repeatedLayers.isEmpty && repeatedBytes > 0 && remaining >= repeatedBytes + headroom
        if usePinnedLoopArena { remaining = max(0, remaining - repeatedBytes) }

        let tapStagingRAM = min(maxTapStagingRAMBytes, remaining)
        return QWLayerStreamBudgetPlan(
            liveBudgetBytes: liveBudget, useTierA: useTierA,
            useAsyncPrefetch: useAsyncPrefetch, usePinnedLoopArena: usePinnedLoopArena,
            tapStagingMemoryThresholdBytes: tapStagingRAM, pingPongLayout: layout)
    }

    /// Runs full layer-major streaming: Prelude -> Layer Loop -> Pre-Epilogue release -> Epilogue.
    public static func run(
        source: any QWStreamingCheckpointSource,
        hal: QWHal,
        config: QWLayerStreamTapConfig,
        callbacks: QWLayerStreamTapCallbacks,
        budgetOverride: ((QWLayerStreamBudgetPlan) -> QWLayerStreamBudgetPlan)? = nil
    ) throws -> QWLayerStreamTapSummary {
        let t0 = ContinuousClock.now
        let descriptor = source.descriptor
        let geometry = QWModelGeometry(descriptor: descriptor)
        let plan = descriptor.executionPlan
        let numV = plan.count
        let vHead = descriptor.inkling2Config?.unpaddedVocabSize ?? geometry.vocab

        try validateConfig(config: config, geometry: geometry, numVirtualLayers: numV, vocabHead: vHead)
        let maxRowLen = config.rowLengths.max() ?? 1
        let maxContext = max(maxRowLen, 32)
        let chunkSize = min(maxContext, max(32, min(config.maxChunkRows, maxRowLen)))

        let isInk2 = descriptor.inkling2Config != nil
        let isHyper = (descriptor.hcCount ?? 1) > 1 && geometry.mhcConfig == nil
        var standardHost: QWStandardStreamingHost?
        var hyperHost: QWHyperStreamStreamingHost?
        var ink2Host: QWInkling2StreamingHost?

        if let ink = descriptor.inkling2Config {
            ink2Host = try QWInkling2StreamingHost(
                hal: hal, descriptor: descriptor, ink2: ink, source: source,
                maxContext: maxContext, chunkSize: chunkSize,
                kvModeRaw: config.kvMode == .q8 ? 1 : (config.kvMode == .q4 ? 2 : 0))
        } else if isHyper {
            hyperHost = try QWHyperStreamStreamingHost(
                hal: hal, descriptor: descriptor, geometry: geometry,
                maxContext: maxContext, chunkSize: chunkSize,
                pleRows: config.pleRows, kvModeRaw: config.kvModeRaw)
        } else {
            standardHost = try QWStandardStreamingHost(
                hal: hal, geometry: geometry, source: source,
                maxContext: maxContext, chunkSize: chunkSize, kvMode: config.kvMode)
        }

        let hostBytes = ink2Host?.residentBytes ?? hyperHost?.residentBytes ?? standardHost?.residentBytes ?? 0
        let plannedBudget = try planBudget(
            hal: hal, descriptor: descriptor, source: source,
            totalTokens: config.totalTokens, hostResidentBytes: hostBytes,
            osReserveGiB: config.osReserveGiB)
        let budget = budgetOverride?(plannedBudget) ?? plannedBudget
        try callbacks.onBudgetPlanned?(budget)

        let pingPong = try QWActivationPingPongStore(
            device: hal.device, layout: budget.pingPongLayout,
            scratchDirectory: config.scratchDirectory, forceTierB: !budget.useTierA)
        defer { pingPong.close() }

        callbacks.onProgress?("layer-stream: tier=\(pingPong.tier.rawValue) budget=\(budget.liveBudgetBytes >> 20)MiB prefetch=\(budget.useAsyncPrefetch) pinnedLoop=\(budget.usePinnedLoopArena)")

        let preludeExtraWired = try runPrelude(
            hal: hal, geometry: geometry, source: source,
            activeInputIds: config.activeInputIds, pingPong: pingPong, ink2Host: ink2Host)
        var peakWired = hostBytes + pingPong.wiredBytes + preludeExtraWired

        let targetSlotMap = Dictionary(uniqueKeysWithValues: config.targetLayerIds.enumerated().map { ($1, $0) })
        let dirLayerSet = Set(config.layerTapDirLayers)
        let (finalBlocksSlots, loopExtraWired) = try runLayerLoop(
            hal: hal, geometry: geometry, descriptor: descriptor, source: source,
            config: config, callbacks: callbacks, budget: budget, pingPong: pingPong,
            standardHost: standardHost, hyperHost: hyperHost, ink2Host: ink2Host,
            targetSlotMap: targetSlotMap, dirLayerSet: dirLayerSet)
        peakWired = max(peakWired, hostBytes + pingPong.wiredBytes + loopExtraWired)

        // Explicit pre-Epilogue release of all 1-layer trunk hosts and scratch before loading lm_head.
        standardHost = nil
        hyperHost = nil
        ink2Host = nil
        _ = (isInk2, isHyper)

        let (topKEmitted, epiExtraWired) = try runEpilogue(EpilogueInputs(
            hal: hal, geometry: geometry, source: source, pingPong: pingPong,
            totalTokens: config.totalTokens, topK: config.topK,
            finalTapSlot: targetSlotMap[numV],
            supervisedFlatPositions: config.supervisedFlatPositions,
            ink2FinalBlocksSlots: finalBlocksSlots, callbacks: callbacks))
        peakWired = max(peakWired, pingPong.wiredBytes + epiExtraWired)

        let elapsed = Double((ContinuousClock.now - t0).components.seconds)
            + Double((ContinuousClock.now - t0).components.attoseconds) * 1e-18
        return QWLayerStreamTapSummary(
            totalTokens: config.totalTokens, rowCount: config.rowCount,
            virtualLayers: numV, physicalLayers: descriptor.numLayers,
            activationTier: pingPong.tier, liveBudgetBytes: budget.liveBudgetBytes,
            peakWiredBytes: peakWired,
            tapStagingMemoryThresholdBytes: budget.tapStagingMemoryThresholdBytes,
            usedAsyncPrefetch: budget.useAsyncPrefetch, usedPinnedLoopArena: budget.usePinnedLoopArena,
            topKTokensEmitted: topKEmitted, elapsedSeconds: elapsed)
    }

    private static func validateConfig(
        config: QWLayerStreamTapConfig,
        geometry: QWModelGeometry,
        numVirtualLayers numV: Int,
        vocabHead: Int
    ) throws {
        guard config.totalTokens > 0, config.rowCount > 0 else {
            throw QWLayerStreamError.invalidConfiguration("dataset must contain at least one token")
        }
        guard config.rowOffsets.count == config.rowCount + 1, config.rowOffsets[0] == 0,
              config.rowOffsets[config.rowCount] == config.totalTokens else {
            throw QWLayerStreamError.invalidConfiguration("rowOffsets inconsistent with rowLengths/totalTokens")
        }
        guard config.topK >= 0, config.topK <= vocabHead else {
            throw QWLayerStreamError.invalidConfiguration("topK \(config.topK) out of range 0...\(vocabHead)")
        }
        guard Set(config.targetLayerIds).count == config.targetLayerIds.count else {
            throw QWLayerStreamError.invalidConfiguration("duplicate targetLayerIds")
        }
        for l in config.targetLayerIds where !(0...numV).contains(l) {
            throw QWLayerStreamError.invalidConfiguration("target layer \(l) out of range 0...\(numV)")
        }
        for l in config.layerTapDirLayers where !(0..<numV).contains(l) {
            throw QWLayerStreamError.invalidConfiguration("layer-tap-dir layer \(l) out of range 0..<\(numV)")
        }
        for tok in config.activeInputIds where tok < 0 || Int(tok) >= geometry.vocab {
            throw QWLayerStreamError.invalidConfiguration("token id \(tok) out of vocab range 0..<\(geometry.vocab)")
        }
    }

    private static func runLayerLoop(
        hal: QWHal,
        geometry: QWModelGeometry,
        descriptor: QWModelDescriptor,
        source: any QWStreamingCheckpointSource,
        config: QWLayerStreamTapConfig,
        callbacks: QWLayerStreamTapCallbacks,
        budget: QWLayerStreamBudgetPlan,
        pingPong: QWActivationPingPongStore,
        standardHost: QWStandardStreamingHost?,
        hyperHost: QWHyperStreamStreamingHost?,
        ink2Host: QWInkling2StreamingHost?,
        targetSlotMap: [Int: Int],
        dirLayerSet: Set<Int>
    ) throws -> (blocksSlots: [Int], peakExtraWiredBytes: Int) {
        let plan = descriptor.executionPlan
        let slotBytes = source.maxLayerSlabBytes + (8 << 20)
        var slotArenas: [QWSubArena] = [
            try QWStreamArenaFactory.makeSubArena(device: hal.device, bytes: slotBytes, label: "layer.slot0")
        ]
        if budget.useAsyncPrefetch {
            slotArenas.append(try QWStreamArenaFactory.makeSubArena(device: hal.device, bytes: slotBytes, label: "layer.slot1"))
        }

        var visitCounts: [Int: Int] = [:]
        for p in plan { visitCounts[p, default: 0] += 1 }
        let repeatedSet = budget.usePinnedLoopArena ? Set(visitCounts.filter { $0.value > 1 }.keys) : Set<Int>()
        var pinnedArenas: [Int: QWSubArena] = [:]
        var pinnedLayers: [Int: MaterializedLayer] = [:]
        let prefetchQueue = DispatchQueue(label: "qwegn.layerstream.prefetch", qos: .userInitiated)
        let prefetchState = PrefetchState()
        let rawPrefetchState = RawPrefetchState()
        let srcBox = SourceBox(source: source)
        let hfStreamer = source as? QWHFSafeTensorsLayerStreamer
        var pendingPrefetchGroup: DispatchGroup?
        var pendingPrefetchLayer: Int?
        var pendingPrefetchSlot: Int?
        defer {
            pendingPrefetchGroup?.wait()
            pendingPrefetchGroup = nil
            hfStreamer?.clearPrefetch()
            hfStreamer?.releaseStaging()
            pinnedLayers.removeAll()
            pinnedArenas.removeAll()
            slotArenas.removeAll()
        }

        @Sendable func loadLayer(_ physicalLayer: Int, into arena: QWSubArena) throws -> MaterializedLayer {
            let src = srcBox.source
            src.resetArena(arena)
            if let ink = ink2Host {
                return .ink2(try QWStreamMaterializer.loadInkling2Layer(
                    physicalLayer, source: src, descriptor: descriptor, ink2: ink.ink2, arena: arena, hal: hal))
            }
            if let hyp = hyperHost {
                return .hyper(try QWStreamMaterializer.loadHyperStreamLayer(
                    physicalLayer, source: src, descriptor: descriptor, arena: arena, hal: hal,
                    rope: hyp.rope, gdnStates: hyp.gdnStates, gdnConv: hyp.gdnConv, pleHistory: hyp.pleHistory))
            }
            return .standard(try QWStreamMaterializer.loadStandardLayer(
                physicalLayer, source: src, geometry: geometry, arena: arena, hal: hal))
        }

        let h = geometry.hidden
        let frameCap = min(max(frameTargetTokens, config.maxChunkRows), pingPong.windowTokenCap)
        let tapBufBytes = max(4096, frameCap * h * 2)
        let tapBufs: [any MTLBuffer] = try (0..<2).map { i in
            guard let b = hal.device.makeBuffer(length: tapBufBytes, options: .storageModeShared) else {
                throw QWAllocError.outOfSpace(region: "layer.tapBuf\(i)", asked: tapBufBytes, free: 0)
            }
            return b
        }
        let errBufs: [any MTLBuffer] = try (0..<2).map { i in
            guard let b = hal.device.makeBuffer(length: 256, options: .storageModeShared) else {
                throw QWAllocError.outOfSpace(region: "layer.errBuf\(i)", asked: 256, free: 0)
            }
            return b
        }

        var inkState = QWInkling2StreamingHost.LoopVisitState()
        var activeSlot = 0

        for (visitIdx, physicalLayer) in plan.enumerated() {
            if dirLayerSet.contains(visitIdx) {
                try emitLayerDirInput(
                    hal: hal, geometry: geometry, visitIdx: visitIdx,
                    pingPong: pingPong, errBuf: errBufs[0], callbacks: callbacks)
            }

            let mat: MaterializedLayer
            if let cached = pinnedLayers[physicalLayer] {
                mat = cached
            } else if repeatedSet.contains(physicalLayer) {
                let pArena = try QWStreamArenaFactory.makeSubArena(
                    device: hal.device, bytes: source.layerSlabBytes(for: physicalLayer) + (4 << 20),
                    label: "layer.pinned.\(physicalLayer)")
                let loaded = try loadLayer(physicalLayer, into: pArena)
                pinnedArenas[physicalLayer] = pArena
                pinnedLayers[physicalLayer] = loaded
                mat = loaded
            } else if let grp = pendingPrefetchGroup, pendingPrefetchLayer == physicalLayer, let pSlot = pendingPrefetchSlot {
                grp.wait()
                pendingPrefetchGroup = nil
                pendingPrefetchLayer = nil
                pendingPrefetchSlot = nil
                if hfStreamer != nil {
                    if let err = rawPrefetchState.take() { throw err }
                    activeSlot = 0
                    mat = try loadLayer(physicalLayer, into: slotArenas[0])
                } else {
                    activeSlot = pSlot
                    guard let res = prefetchState.take() else {
                        throw QWEngineDriverError.state("prefetch result missing")
                    }
                    mat = try res.get()
                }
            } else {
                if let grp = pendingPrefetchGroup { grp.wait(); pendingPrefetchGroup = nil }
                mat = try loadLayer(physicalLayer, into: slotArenas[activeSlot])
            }

            if budget.useAsyncPrefetch && slotArenas.count > 1 && visitIdx + 1 < plan.count {
                let nextP = plan[visitIdx + 1]
                if !repeatedSet.contains(nextP) && nextP != physicalLayer {
                    let nextSlot = hfStreamer != nil ? 1 : (1 - activeSlot)
                    let nextArena = slotArenas[nextSlot]
                    let grp = DispatchGroup()
                    pendingPrefetchGroup = grp
                    pendingPrefetchLayer = nextP
                    pendingPrefetchSlot = nextSlot
                    grp.enter()
                    if hfStreamer != nil {
                        prefetchQueue.async {
                            defer { grp.leave() }
                            guard let hf = srcBox.source as? QWHFSafeTensorsLayerStreamer else { return }
                            do { _ = try hf.prefetchLayerRawBytes(nextP, into: nextArena.region.buffer) }
                            catch { rawPrefetchState.store(error) }
                        }
                    } else {
                        prefetchQueue.async {
                            defer { grp.leave() }
                            let res = Result<MaterializedLayer, Error> { try loadLayer(nextP, into: nextArena) }
                            prefetchState.store(res)
                        }
                    }
                }
            }

            let tapSlot = targetSlotMap[visitIdx]
            switch mat {
            case .standard(let lw):
                standardHost!.installLayer(lw, at: physicalLayer)
                defer { standardHost!.clearLayer(at: physicalLayer) }
                try executePipelinedVisit(
                    hal: hal, geometry: geometry, visitIdx: visitIdx, physicalLayer: physicalLayer,
                    config: config, pingPong: pingPong, tapSlot: tapSlot, frameCap: frameCap,
                    tapBufs: tapBufs, errBufs: errBufs, callbacks: callbacks,
                    standard: (standardHost!, lw), hyper: nil)
            case .hyper(let lw):
                try executePipelinedVisit(
                    hal: hal, geometry: geometry, visitIdx: visitIdx, physicalLayer: physicalLayer,
                    config: config, pingPong: pingPong, tapSlot: tapSlot, frameCap: frameCap,
                    tapBufs: tapBufs, errBufs: errBufs, callbacks: callbacks,
                    standard: nil, hyper: (hyperHost!, lw))
            case .ink2(let lw):
                inkState = try executeInk2Visit(
                    hal: hal, visitIdx: visitIdx, physicalLayer: physicalLayer,
                    config: config, pingPong: pingPong, tapSlot: tapSlot,
                    tapBuf: tapBufs[0], callbacks: callbacks,
                    host: ink2Host!, weights: lw, preState: inkState)
            }

            try pingPong.flipAfterLayer()
            callbacks.onProgress?("layer-stream: visit \(visitIdx + 1)/\(plan.count) (layer \(physicalLayer)) done")
        }

        pendingPrefetchGroup?.wait()
        pendingPrefetchGroup = nil
        let slotWired = slotArenas.reduce(0) { $0 + $1.region.length }
        let pinnedWired = pinnedArenas.values.reduce(0) { $0 + $1.region.length }
        let tapWired = tapBufs.reduce(0) { $0 + $1.length } + errBufs.reduce(0) { $0 + $1.length }
        let stagingWired = hfStreamer?.currentStagingBytes ?? 0
        return (inkState.blocksSlots, slotWired + pinnedWired + tapWired + stagingWired)
    }
}
