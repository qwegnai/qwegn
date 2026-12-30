// QWHyperStreamRuntime.swift — High-level GPU inference engine for HyperStream architectures (MoE + GDN + QSA/attention + HC + PLE).
// Integrates FNGPUDecodeStack, FNGPUPrefillStack, and FNGPUHead for CLI (`qwg run`/`repl`) and HTTP server (`qwg serve`).

import Foundation
import QWAlloc
import QWAttn
import QWCore
import QWDecision
import QWGEMM
import QWHAL
import QWHead
import QWHyperPLE
import QWLoad
import QWMTP
import QWQuant
import QWVision

public final class QWHyperStreamRuntime: @unchecked Sendable {
    struct LayerRecord {
        let weights: FNGPULayerWeights
        let attnState: FNGPUAttnDecodeState?
        let ple: FNNgramEmbedding?
        let gdn: FNGPUGDNMixer?
        let attn: FNGPUAttnMixer?
        let lowrank: Int
    }

    public let packPath: String
    public let descriptor: QWModelDescriptor
    public let geometry: QWModelGeometry
    public let hasVisionWeights: Bool
    public let hal: QWHal
    let stateLock = NSLock()
    var _onCacheEvent: (@Sendable (QWPrefixCacheEvent) -> Void)?
    var _gpuTurnArbitrator: QWGPUTurnArbitrator?
    var _prefixCacheHit: Bool = false
    var _prefixCacheMatchedTokens: Int = 0
    var _prefixCacheTier: FNPrefixCacheTier?
    var _naxLogMessage: String = ""
    var _lastResult: QWGenerationResult?
    var _lastSpecProposals: Int = 0
    var _lastSpecAccepted: Int = 0
    var _configuredRelaxedMinProb: Double = QWSpeculativeParameters.defaultRelaxedMinProb
    public let arena: QWArena
    public let ctx: FNGPUContext
    public let capacity: Int
    /// Largest chunk `generate` accepts; sizes the prefill arena and the MTP prefill buffers.
    public let maxPrefillRows: Int
    /// Maximum number of concurrent session slots tracked by the prefix cache warm store (`1...16`).
    public let maxConcurrentSessions: Int
    public var prefixCacheDirectory: URL?
    /// The warm tier: the prefixes the RAM holds. Absent when the
    /// settings gave the engine no room for one.
    var prefixCacheWarmStore: FNPrefixWarmStore?
    /// Optional explicit OS reserve override forwarded to warm-cache re-clamping.
    let configuredOSReserveGiB: Double?
    /// The bytes the cold tier may hold. Zero means the disk tier is off.
    var prefixCacheSSDByteLimit: Int
    /// Prefix cache retention callback: (tokens, chargedBytes, storeTotalBytes, tierLimitBytes, tier).
    public var onCacheRetained: ((Int, Int, Int, Int, QWPrefixCacheTier) -> Void)?
    /// Prefix cache oversize skip callback: (tokens, charge, tierLimitBytes, tier).
    public var onCacheSkippedOversize: ((Int, Int, Int, QWPrefixCacheTier) -> Void)?
    /// Prefix cache eviction callback: (tokens, freedBytes).
    public var onCacheEvicted: ((Int, Int) -> Void)?

    /// The prefix cache as it stands on disk: how many saved prefixes
    /// it holds and how much room they take. A count that was not made
    /// is absent, never zero.
    public var prefixCacheDiskState: (entries: Int, bytes: Int)? {
        guard let dir = prefixCacheDirectory, prefixCacheSSDByteLimit > 0 else { return nil }
        return QWHyperStreamRuntime.diskState(in: dir)
    }

    /// The prefix cache as it stands in the RAM: how many prefixes the
    /// warm tier holds and how many bytes they take. Absent when there
    /// is no warm tier, never zero.
    public var prefixCacheWarmState: (entries: Int, bytes: Int)? {
        guard let warm = prefixCacheWarmStore, warm.isEnabled else { return nil }
        return warm.state
    }
    public var prefixCacheWarmLimitBytes: Int? { prefixCacheWarmStore?.byteLimit }
    var loadTiming: QWLoadTimingBreakdown?

    /// Whether a cache tier is configured at all. A directory with no
    /// room behind it is no cache.
    public var hasPrefixCacheTier: Bool {
        prefixCacheWarmStore != nil || (prefixCacheDirectory != nil && prefixCacheSSDByteLimit > 0)
    }

    let pack: QWQuant.Pack?
    let gpuPLETable: FNGPUPLETable?
    let pleResidencyNote: String?
    let embedTable: FNGPUEmbedTable
    let decodeStack: FNGPUDecodeStack
    let verifyStack: FNGPUDecodeStack?
    let coldEventsPipeline: ColdEventPipeline?
    let coldEventOverlap: Bool
    public let residentExpertsPerLayer: Int?
    let mtp: FNGPUMTP?
    public let dflash: QWDFlashDrafter?
    let dflashPrefixMarker: String?
    let dflashHeadStorage: QWHeadStorage?
    public let dflashMaxDrafts: Int
    let head: FNGPUHead
    let layerRecords: [LayerRecord]
    let maxPLEDim: Int
    let hidden: Int
    let hc: Int
    let width: Int
    let vocab: Int
    var prefillArena: QWArena?
    let extraWeightBytes: Int
    var cachedPrefill: (rows: Int, stack: FNGPUPrefillStack)?
    var lastPrefillStackRows: Int?
    var highWaterPos: Int = 0
    var residentKVWatermark = QWResidentKVWatermarkTracker<Int64>()
    var currentPartitionSlot: Int { get { residentKVWatermark.currentPartitionSlot } set { residentKVWatermark.currentPartitionSlot = newValue } }
    var currentPartitionTotalSlots: Int { get { residentKVWatermark.currentPartitionTotalSlots } set { residentKVWatermark.currentPartitionTotalSlots = newValue } }
    var residentPartitionTotalSlots: Int { get { residentKVWatermark.residentPartitionTotalSlots } set { residentKVWatermark.residentPartitionTotalSlots = newValue } }
    var residentKVHistoryBySlot: [Int: [Int64]] { get { residentKVWatermark.historyBySlot } set { residentKVWatermark.historyBySlot = newValue } }
    var residentKVHistory: [Int64] { get { residentKVWatermark.currentHistory } set { residentKVWatermark.currentHistory = newValue } }
    var residentKVHasMTP: Bool { get { residentKVWatermark.currentHasMTP } set { residentKVWatermark.currentHasMTP = newValue } }
    var isSingleStreamDFlashSlot: Bool { currentPartitionTotalSlots == 1 && currentPartitionSlot == 0 }
    var activeDFlashPrefixMarker: String? { isSingleStreamDFlashSlot ? dflashPrefixMarker : nil }
    public var activeCapacity: Int {
        layerRecords.compactMap(\.attnState).first?.capacity ?? capacity
    }

    static func validateLayerKinds(plan: QWEnginePlan) throws {
        for layer in plan.layers {
            let key = layer.kernelKey
            let attnOK = switch key.attention {
            case .gdn, .kda, .qsaSparse, .fullAttention: true
            case .mlaCompressed, .hcaCompressed, .shortConv: false
            }
            let mlpOK = switch key.mlp {
            case .dense, .moe: true
            }
            guard attnOK && mlpOK else {
                throw QWModuleError.notImplemented(
                    "QWHyperStreamRuntime does not implement \(key.attention.rawValue)/\(key.mlp.rawValue) (ple=\(key.ple))")
            }
        }
    }

    /// Resolves KV capacity, adding 1,024-token decode headroom for `alignedCap >= 4096` when RAM permits.
    public static func resolveKVCapacity(
        alignedCap: Int,
        fixedBytes: Int,
        perTokenBytes: Int,
        availableBytes: Int
    ) -> Int {
        QWCapacityBudget.resolveKVCapacity(
            alignedCap: alignedCap,
            fixedBytes: fixedBytes,
            perTokenBytes: perTokenBytes,
            availableBytes: availableBytes
        )
    }
    public lazy var batchScheduler = FNGPUBatchScheduler(engine: self)

    public var arenaBytes: Int { arena.totalBytes + extraWeightBytes }
    public var weightUsedBytes: Int { arena.weightsSub.usedBytes + extraWeightBytes }
    public var weightReservedBytes: Int { arena.regionSizes.weights + extraWeightBytes }
    /// The storage format of the trunk weights (`AQ{b}_G{g}` when native, `HQ{b}_G{g}` when rotated).
    public var trunkWeightFormatLabel: String {
        guard let rec = layerRecords.first else { return head.weight.formatName }
        switch rec.weights.mixer {
        case .gdn(let g): return (g.qkvZ ?? g.qkv).formatName
        case .attention(let a): return a.bank.formatName
        }
    }
    /// The storage format of the LM Head weight (`AQ{b}_G{g}` when native, `HQ{b}_G{g}` when rotated).
    public var headWeightFormatLabel: String {
        head.weight.formatName
    }
    /// The prefill stack is built for the shape of the prompt: a new
    /// shape builds a new one — a cold start, not a leak — in the
    /// prefill arena, which the steady-state counter does not cover.
    public var prefillStackNote: String {
        guard let rows = cachedPrefill?.rows ?? lastPrefillStackRows else { return "" }
        return "prefill stack:            \(rows) rows (built for this prompt's shape)\n"
    }

    /// The steady-state allocations this engine has made. The counters
    /// are armed when the init is done, so they count the steady state
    /// and not the loading.
    public var steadyStateAllocations: Int {
        arena.weightsRegion().steadyStateAllocs + arena.activationsRegion().steadyStateAllocs
            + arena.gdnRegion().steadyStateAllocs
    }
    public var supportsSpeculativeDecode: Bool { verifyStack != nil && (mtp != nil || dflash != nil) }
    public var dflashReportLine: String {
        guard let dflash else { return "" }
        let kind = dflash.config.isDSpine ? "dspine" : "dflash2"
        return "dflash:                   \(kind) layers=\(dflash.config.numLayers) win=\(dflash.config.slidingWindow) block<=\(dflashMaxDrafts)\n"
    }

    /// The L1 cache in front of the PLE n-gram table, in bytes.
    public static let ngramRowCacheBytes = 64 << 20
    public let kvMode: FNKVStorageMode
    public let mzfMode: QWMZFMode
    /// The frozen numeric plan of the loaded model.
    public let plan: QWEnginePlan
    public let capacityPlan: QWCapacityPlan
    public let capacityLogMessage: String
    public let evictPrefillScratch: Bool
    /// Latent Sparse Attention configuration for this engine instance.
    public let lsaConfig: QWLSAConfig
    public let lsaClusterRegion: QWMRegion?

    /// - Parameter kvMode: nil = auto (run `f16`). Supports `f32`, `f16`, `q8`, and `q4`.
    /// - Parameter prefixCacheWarmByteLimit: the bytes the RAM may hold; zero
    ///   means the warm tier is off.
    public init(packPath: String, maxTokens: Int = 4096, kvMode: String? = nil, osReserveGiB: Double? = nil,
                prefillChunkSize: Int = QWPrefillLimits.chunkRows,
                prefixCacheDirectory: URL? = nil,
                prefixCacheWarmByteLimit: Int = 0,
                prefixCacheSSDByteLimit: Int = 0,
                maxConcurrentSessions: Int = FNPrefixWarmStore.defaultMaxSlots,
                prefillScratchEviction: QWPrefillScratchEvictionPolicy = .auto,
                prewarmDoors: [String] = [],
                lsaConfig: QWLSAConfig = QWLSAConfig(),
                streamNgrams: Bool = false,
                streamNgramsExplicit: Bool = false,
                ropeYarnFactor: Double? = nil,
                mtpBackend: String? = nil,
                mtpDrafts: Int = 0,
                dflashDraftPackPath: String? = nil,
                dflashSelectorTopK: Int? = nil,
                mtpDraftStrategy: String = "hybrid",
                mtpRelaxedMinProb: Double = QWSpeculativeParameters.defaultRelaxedMinProb,
                residentExpertsPerLayer: Int? = nil,
                memoryPolicy: QWMemoryPolicy = .maxResident,
                coldEvents: Bool = true,
                coldEventOverlap: Bool = true) throws {
        let tLoad0 = ContinuousClock.now
        _ = (mtpDraftStrategy, memoryPolicy)
        self.coldEventOverlap = coldEventOverlap
        self._configuredRelaxedMinProb = mtpRelaxedMinProb
        self.configuredOSReserveGiB = osReserveGiB
        self.lsaConfig = lsaConfig
        self.prefixCacheDirectory = prefixCacheDirectory
        let resolvedMaxSessions = max(1, min(16, maxConcurrentSessions))
        let resolvedKVMode = try FNKVStorageMode.resolve(kvMode)
        self.kvMode = resolvedKVMode
        let expanded = packPath.expandingTildePath
        self.packPath = expanded
        var resolvedChunk = QWPrefillLimits.clampedRows(prefillChunkSize)
        let location = try QWModelLocation(url: URL(fileURLWithPath: expanded))
        let configURL = location.assets.appendingPathComponent("config.json")
        let desc = try QWModelDescriptor.decode(configJSON: Data(contentsOf: configURL))
        self.descriptor = desc

        let loader: FNPackLoader
        if location.kind == .qwp1 {
            let p = try QWQuant.Pack(url: location.weights, descriptor: desc)
            self.pack = p
            loader = FNPackLoader(pack: p, descriptor: desc)
        } else {
            self.pack = nil
            let st = try QWSafeTensorsContainer(url: location.weights)
            loader = FNPackLoader(st: st, descriptor: desc)
        }
        let packProbed = self.pack.map(QWRuntimeDoorPlanner.ActiveQuantProfile.probeContainers(in:))
        let useStandardBasis = loader.st.map(FNGPULoader.hasNativeAffineWeights)
            ?? (packProbed.map { !$0.usesRotated && !$0.containers.isEmpty } ?? false)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc),
                            weightBasis: useStandardBasis ? .standard : .rotated)
        self.hal = hal
        let nativeQSABudget = desc.indexerBudget ?? QWLSAConfig.defaultBudget
        let subSampledQSABudget = lsaConfig.hasExplicitBudgetOverride && lsaConfig.budget < nativeQSABudget
        let useDFlash = FNGPUDFlash.isDFlashName(mtpBackend) && mtpDrafts > 0
        let preferDSpine = QWDFlashFootprint.isDSpineName(mtpBackend)
        let dflashFootprint = FNGPUDFlash.estimateFootprint(
            targetDescriptor: desc, targetPackPath: expanded,
            dflashPackPath: dflashDraftPackPath, isDFlash: useDFlash,
            preferDSpine: preferDSpine,
            sessionSlotCount: Self.hyperStreamDFlashSlotCount(
                maxConcurrentSessions: resolvedMaxSessions, isColdStreaming: residentExpertsPerLayer != nil))
        let rawWeightsEstimate = Self.estimateWeightBytes(loader: loader, useStandardBasis: useStandardBasis)
        let rawPackDiskBytes = (location.kind == .qwp1)
            ? ((try? FileManager.default.attributesOfItem(atPath: location.weights.path)[.size] as? Int) ?? 0) : 0
        let estCap = max(64, maxTokens)
        let memSnapshot = QWLiveDeviceMemorySnapshotSource(maxWorkingSetBytes: hal.caps.maxWorkingSetBytes).capture()
        let staticAvailBytes = QWResidencyAdmission.availableBytes(snapshot: memSnapshot, osReserveGiB: osReserveGiB)
        let isTightMemoryHost = memSnapshot.physicalBytes > 0 && memSnapshot.physicalBytes <= (24 << 30)
        let liveReclaimBudget: Int? = memSnapshot.reclaimableBytes.map { rec in
            if isTightMemoryHost { return max(0, rec) }
            let slack = min(2 << 30, max(512 << 20, memSnapshot.physicalBytes / 16))
            return max(0, rec + slack - (512 << 20))
        }
        let admitAvailBytes = liveReclaimBudget.map { min(staticAvailBytes, $0) } ?? staticAvailBytes
        let startupMZF = Self.resolveStartupMZFMode(
            descriptor: desc, halCaps: hal.caps, lsaConfig: lsaConfig,
            subSampledQSABudget: subSampledQSABudget, resolvedKVMode: resolvedKVMode,
            useDFlash: useDFlash, hasNativeMTPCandidate: !useDFlash && FNGPUMTP.isAvailable(in: loader),
            dflashFootprint: dflashFootprint, estCap: estCap, prefillRows: resolvedChunk,
            resolvedMaxSessions: resolvedMaxSessions, rawWeightsEstimate: rawWeightsEstimate,
            rawPackDiskBytes: rawPackDiskBytes, isTightMemoryHost: isTightMemoryHost,
            admitAvailBytes: admitAvailBytes)
        let resolvedMZFMode = startupMZF.mode, perTokBytes = startupMZF.perTokBytes, minKVBytes = startupMZF.minKVBytes
        self.mzfMode = resolvedMZFMode

        let loadedPack = self.pack
        let fused3D = loadedPack.flatMap {
            FNGPUColdPlanning.inspectFused3DExperts(
                pack: $0, descriptor: desc, prefix: loader.prefix,
                rotatesActivations: hal.weightBasis.rotatesActivations,
                isMetal4TensorCapable: hal.caps.isMetal4TensorCapable)
        }
        try FNGPUColdPlanning.validateExplicitResidency(
            requested: residentExpertsPerLayer, numExperts: desc.numExperts, fused3D: fused3D)
        let nativeMTPWeightBytes: Int = {
            guard let p = loadedPack else { return dflashFootprint.nativeMTPWeightBytes }
            var sum = 0
            for (k, e) in p.tensors where k.hasPrefix("mtp.") {
                if let b = PlaneLayout.resolve(e)?.byteCount(e) { sum += max(0, b) }
            }
            return sum
        }()
        let prelimFullWeights = useDFlash
            ? max(512 << 20, rawWeightsEstimate - dflashFootprint.nativeMTPWeightBytes + dflashFootprint.dflashWeightBytes)
            : rawWeightsEstimate
        let prelimNeedsCold: Bool = {
            guard let info = fused3D else { return false }
            if let req = residentExpertsPerLayer, req > 0 { return req < info.totalExperts }
            let baseScratch = Self.fixedRuntimeScratchBytes(
                descriptor: desc, hasMTP: !useDFlash && FNGPUMTP.isAvailable(in: loader),
                hasDFlash: useDFlash, dflashScratchBytes: dflashFootprint.dflashScratchBytes,
                capacity: estCap, maxSlots: resolvedMaxSessions, mzfMode: resolvedMZFMode)
            return admitAvailBytes > 0 && (max(prelimFullWeights, rawPackDiskBytes) + baseScratch + minKVBytes > admitAvailBytes)
        }()
        let skipNativeMTPForCold = prelimNeedsCold && !useDFlash && mtpDrafts == 0
        let hasNativeMTP = !useDFlash && !skipNativeMTPForCold && FNGPUMTP.isAvailable(in: loader)
        let loadVerifyStack = useDFlash || hasNativeMTP

        let fullWeightsAdjusted: Int
        if useDFlash {
            fullWeightsAdjusted = max(512 << 20, rawWeightsEstimate - dflashFootprint.nativeMTPWeightBytes + dflashFootprint.dflashWeightBytes)
        } else if skipNativeMTPForCold {
            fullWeightsAdjusted = max(512 << 20, rawWeightsEstimate - nativeMTPWeightBytes)
        } else {
            fullWeightsAdjusted = rawWeightsEstimate
        }
        let batchScratchSlots = prelimNeedsCold ? 1 : min(FNGPUBatchScheduler.maxSlots, resolvedMaxSessions)
        let specRingsEst = batchScratchSlots > 1 && loadVerifyStack
            && Self.hyperStreamSupportsMultiSlotSpecRings(isColdStreaming: false)
        let fnFixedScratchEstimate = Self.fixedRuntimeScratchBytes(
            descriptor: desc, hasMTP: hasNativeMTP, hasDFlash: useDFlash,
            dflashScratchBytes: dflashFootprint.dflashScratchBytes, capacity: estCap,
            maxSlots: batchScratchSlots, hasVerifyStack: loadVerifyStack,
            mzfMode: resolvedMZFMode, speculativeRings: specRingsEst)
        let capEmeansEst = Self.shouldAllocateQSAClusters(
            descriptor: desc, lsaConfig: lsaConfig, mzfMode: resolvedMZFMode, kvCap: estCap)
        let resolvedCold = Self.resolveColdPrefillChunkAndPlan(
            descriptor: desc, fused3D: fused3D, prelimNeedsCold: prelimNeedsCold,
            requestedChunk: resolvedChunk, estCap: estCap, fullWeightsAdjusted: fullWeightsAdjusted,
            fnFixedScratchEstimate: fnFixedScratchEstimate, capEmeansEst: capEmeansEst,
            requestedResidentExperts: residentExpertsPerLayer, admitAvailBytes: admitAvailBytes,
            minKVBytes: minKVBytes, isTightMemoryHost: isTightMemoryHost)
        resolvedChunk = resolvedCold.chunk
        self.maxPrefillRows = resolvedChunk
        if packProbed?.containers.contains(where: { $0.isInt8NAX || $0.isSWAR }) == true {
            var maxK = max(
                (desc.hcCount ?? 1) * desc.hidden,
                max(desc.qHeads * desc.headDim,
                    max(desc.gdnVHeads * desc.gdnHeadDim,
                        max(desc.denseIntermediate ?? 0,
                            max(desc.moeIntermediate ?? 0, desc.sharedExpertIntermediate ?? 0))))
            )
            if let p = self.pack {
                for entry in p.tensors.values where entry.isInt8NAX || entry.isSWAR {
                    if let cols = entry.shape.last { maxK = max(maxK, cols) }
                }
            }
            let baseRows = max(16, resolvedChunk)
            let moeDownRows = (desc.expertsPerTok ?? 0) > 0 && (desc.moeIntermediate ?? 0) > 0
                ? (baseRows * (desc.expertsPerTok ?? 0) * (desc.moeIntermediate ?? 0) + max(1, maxK) - 1) / max(1, maxK)
                : 0
            _ = try hal.prepareW4A8Scratch(maxRows: max(baseRows, moeDownRows), maxK: maxK)
        }
        let maxPrefillCapBytes = resolvedCold.maxPrefillCapBytes
        let coldPlan = resolvedCold.coldPlan
        let isColdStreaming = coldPlan?.isStreaming == true
        self.residentExpertsPerLayer = isColdStreaming ? coldPlan?.residentExperts : nil

        let fnWeightsEstimate = isColdStreaming ? coldPlan!.effectiveWeightsBytes : fullWeightsAdjusted
        let packDiskBytes: Int
        if isColdStreaming {
            packDiskBytes = coldPlan!.effectiveWeightsBytes
        } else if useDFlash && rawPackDiskBytes > 0 {
            packDiskBytes = max(512 << 20, rawPackDiskBytes - dflashFootprint.nativeMTPWeightBytes + dflashFootprint.dflashWeightBytes)
        } else {
            packDiskBytes = rawPackDiskBytes
        }
        let availBytes = QWCapacityBudget.availableBytes(osReserveGiB: osReserveGiB)
        let resolvedPLE = try FNGPUPLETable.resolveBacking(
            assetsURL: location.assets, weightsURL: location.weights, packDiskBytes: packDiskBytes,
            hasPLE: !desc.pleModuleIndices.isEmpty,
            streamNgrams: streamNgrams || isColdStreaming, streamNgramsExplicit: streamNgramsExplicit || isColdStreaming, hal: hal,
            weightsEstimate: fnWeightsEstimate, fixedScratchBytes: fnFixedScratchEstimate,
            retainedPrefillBytes: { (isColdStreaming || prefillScratchEviction.shouldEvict(wiredEngineBytes: $0)) ? 0 : maxPrefillCapBytes },
            ngramRowCacheBytes: QWHyperStreamRuntime.ngramRowCacheBytes,
            requestedWarmCacheBytes: prefixCacheWarmByteLimit, requestedSessions: resolvedMaxSessions,
            minKVBytes: minKVBytes, availableBytes: availBytes, osReserveGiB: osReserveGiB)
        let gpuPLE = resolvedPLE.gpuTable
        self.gpuPLETable = gpuPLE
        self.pleResidencyNote = resolvedPLE.residencyNote
        let plannedWiredBytes = max(fnWeightsEstimate, packDiskBytes) + resolvedPLE.residentBytes
            + fnFixedScratchEstimate + minKVBytes
        let resolvedEvictPrefill = isColdStreaming || prefillScratchEviction.shouldEvict(wiredEngineBytes: plannedWiredBytes)
        self.evictPrefillScratch = resolvedEvictPrefill
        let retainedPrefillBytes = !resolvedEvictPrefill ? maxPrefillCapBytes : 0
        let ngramCacheBytes = (desc.pleModuleIndices.isEmpty || resolvedPLE.residentBytes > 0) ? 0 : QWHyperStreamRuntime.ngramRowCacheBytes
        let rows = FNNgramCachedRows(backing: resolvedPLE.rows, capacityBytes: ngramCacheBytes)
        let admission = QWResidencyAdmission.planHyperStream(
            weightsEstimate: fnWeightsEstimate, packDiskBytes: packDiskBytes, gpuPLEBytes: resolvedPLE.residentBytes,
            ngramRowCacheBytes: ngramCacheBytes, baseScratchBytes: fnFixedScratchEstimate,
            retainedPrefillBytes: retainedPrefillBytes, lsaClusterBytes: 0, minKVBytes: minKVBytes,
            requestedWarmCacheBytes: prefixCacheWarmByteLimit, requestedSessions: resolvedMaxSessions,
            osReserveGiB: osReserveGiB, snapshot: memSnapshot)
        self.maxConcurrentSessions = admission.warmCache.maxConcurrentSessions
        let tiers = FNPrefixCacheTiers(warmByteLimit: admission.warmCache.admittedWarmBytes, ssdByteLimit: prefixCacheSSDByteLimit)
        self.prefixCacheSSDByteLimit = tiers.ssdByteLimit
        self.prefixCacheWarmStore = tiers.hasWarmTier
            ? FNPrefixWarmStore(byteLimit: tiers.warmByteLimit, maxSlots: self.maxConcurrentSessions) : nil
        if tiers.hasColdTier, let dir = prefixCacheDirectory {
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        let fnFixedBytes = admission.totalFixedBytes
        let plan = try QWCapacityPlan.plan(
            nativeWindow: desc.maxPositionEmbeddings, requested: maxTokens, perTokenBytes: perTokBytes,
            fixedBytes: fnFixedBytes, availableBytes: admission.availableBytes, yarnAllowed: true)
        guard plan.fits else { throw FNGPUError.contextDoesNotFit(requested: maxTokens, maxFitting: plan.maxFittingContext) }
        let alignedCap = QWCapacityPlan.steppedCapacity(plan.context)
        let kvCap = Self.resolveKVCapacity(
            alignedCap: alignedCap,
            fixedBytes: fnFixedBytes,
            perTokenBytes: perTokBytes,
            availableBytes: admission.availableBytes
        )
        let resolvedYarn = ProcessInfo.processInfo.environment["QW_ROPE_YARN_FACTOR"].flatMap(Double.init) ?? ropeYarnFactor
        let origMaxPos = desc.yarnRopeConfig?.originalMaxPositionEmbeddings ?? desc.maxPositionEmbeddings
        let yarnFactor: Float? = resolvedYarn.map { Float($0) }
            ?? (alignedCap > desc.maxPositionEmbeddings ? Float(alignedCap) / Float(max(1, origMaxPos)) : nil)
        self.capacity = kvCap
        // The plan freezes what this engine actually runs: its geometry, its
        // KV mode and its prefill chunk. The digest binds all of it.
        let effectiveDesc = isColdStreaming ? desc.withResidentExperts(coldPlan?.residentExperts) : desc
        let modelGeometry = QWModelGeometry(descriptor: effectiveDesc)
        self.geometry = modelGeometry
        self.plan = try QWEngineBootstrap.makePlan(
            geometry: modelGeometry, packPath: expanded,
            prefillChunkRows: resolvedChunk, kvStorageMode: resolvedKVMode.rawValue)
        try Self.validateLayerKinds(plan: self.plan)
        try FNGPULayerStageGraph.validate(
            descriptor: desc,
            rotatesActivations: hal.weightBasis.rotatesActivations,
            supportsNaxPrecast: hal.caps.supportsSimdgroupMMA
        )
        self.hasVisionWeights = desc.capabilities.contains(.vision)
            && desc.visDepth > 0
            && QWVisionOnDemandBackend.hasVisionWeights(modelPath: expanded)
        self.capacityPlan = plan
        let baseCapLog = try QWEngineBootstrap.admit(
            weightsBytes: admission.weightsBytes + resolvedPLE.residentBytes,
            fixedScratchBytes: admission.fixedScratchBytes + ngramCacheBytes,
            kvMode: resolvedKVMode.rawValue, perTokenBytes: perTokBytes,
            maxTokens: alignedCap, totalPlannedBytes: fnFixedBytes + kvCap * perTokBytes,
            availableBytes: admission.availableBytes, osReserveGiB: osReserveGiB)
        if isColdStreaming, let cp = coldPlan {
            self.capacityLogMessage = baseCapLog
                + " cold_experts=\(cp.residentExperts)/\(cp.totalExperts) staging=\(cp.stagingSlots)"
        } else {
            self.capacityLogMessage = baseCapLog
        }

        let resolvedDFlashPackPath = useDFlash
            ? FNGPUDFlash.resolveDrafterPackPath(
                targetDescriptor: desc,
                explicitPath: dflashDraftPackPath,
                targetPackPath: expanded,
                preferDSpine: preferDSpine
            )
            : ""
        let preparedDFlash = QWRuntimeDoorPlanner.prepareDFlash(
            geometry: modelGeometry,
            halCaps: hal.caps,
            packPath: resolvedDFlashPackPath,
            selectorTopK: dflashSelectorTopK,
            headRotated: !useStandardBasis,
            isEnabled: useDFlash
        )
        let useQSAClusterEarly = Self.shouldAllocateQSAClusters(
            descriptor: desc, lsaConfig: lsaConfig, mzfMode: resolvedMZFMode, kvCap: kvCap)
        let plannedSpecs = QWRuntimeDoorPlanner.planHyperStream(
            geometry: modelGeometry,
            halCaps: hal.caps,
            kvModeSuffix: "_\(resolvedKVMode.rawValue)",
            pack: self.pack,
            hasDFlash: useDFlash,
            hasMTP: hasNativeMTP,
            isVariationalMTP: (mtpBackend.flatMap { try? QWMTPBackend.resolve(name: $0) } ?? .variational) == .variational,
            hasQSACluster: useQSAClusterEarly,
            dflashSpecs: preparedDFlash.specs,
            weightBasis: hal.weightBasis
        )
        _ = try hal.prewarm(specs: plannedSpecs)
        if !prewarmDoors.isEmpty && prewarmDoors != QWKernelInventory.hyper_only
            && prewarmDoors != QWKernelInventory.flash && prewarmDoors != QWKernelInventory.all {
            _ = try hal.prewarm(specs: prewarmDoors.map { QWHalPipelineSpec(name: $0) })
        }
        let tWeights0 = ContinuousClock.now

        let H = desc.hidden
        guard let C = desc.hcCount, C > 1, let lowrank = desc.hcLowrank, lowrank > 0 else {
            throw FNGPUError.notHQ4("hyper_connections geometry missing")
        }
        let W = C * H
        self.hidden = H
        self.hc = C
        self.width = W
        self.vocab = desc.vocab

        let prefix = loader.prefix
        defer { FNGPULoader.releaseRepackStageBuffer() }
        let weightsArenaBytes = Self.weightsArenaBytes(
            loader: loader, descriptor: desc, useStandardBasis: useStandardBasis,
            useDFlash: useDFlash, isColdStreaming: isColdStreaming,
            maxBufferLength: Int(hal.device.maxBufferLength))
        let baseScratchBytes = FNGPUScratch.MemoryBudget.arenaBaseScratchBytes(
            descriptor: desc, hasMTP: hasNativeMTP, hasDFlash: useDFlash,
            hasVerifyStack: loadVerifyStack, capacity: kvCap, mzfMode: resolvedMZFMode)
        let combinedActBytes = kvCap * perTokBytes + baseScratchBytes
        let maxBuf = Int(hal.device.maxBufferLength)
        let arena: QWArena
        if weightsArenaBytes + combinedActBytes <= maxBuf {
            arena = try QWArena(hal: hal, weights: weightsArenaBytes, activations: combinedActBytes, kv: 0, gdnStates: 0)
        } else {
            let sharedScratchBytes = baseScratchBytes + kvCap * max(704, desc.rotaryDims * 10 + 64)
            let kvBytes = kvCap * perTokBytes
            arena = try QWArena(hal: hal, weights: weightsArenaBytes, activations: sharedScratchBytes, kv: kvBytes, gdnStates: 0)
        }
        self.arena = arena
        self.prefillArena = nil
        self.embedTable = try FNGPUEmbedTable.load(arena: arena, loader: loader, name: prefix + "embed_tokens.weight",
                                                   vocab: desc.vocab, hidden: H, hc: C)
        let ctx = try FNGPUContext(hal: hal, doors: [],
                                  geometry: modelGeometry)
        self.ctx = ctx

        let staging = (loader.st != nil && !useStandardBasis)
            ? hal.device.makeBuffer(length: 128 * 1024 * 1024, options: .storageModeShared)
            : nil
        let coldLoadConfig: FNGPULoader.ColdLoadConfig?
        if isColdStreaming, let cp = coldPlan, let info = fused3D, let p = self.pack {
            let sharedCold = try FNGPUColdPlanning.allocateSharedColdBanks(
                hal: hal, coldE: cp.stagingSlots, inter: info.intermediate, hidden: info.hidden,
                guKind: info.guKind, downKind: info.downKind)
            var loadPol = LoadPolicy(descriptor: desc)
            loadPol.directIO = true
            let planeIO = PlaneIO(pack: p, policy: loadPol)
            coldLoadConfig = FNGPULoader.ColdLoadConfig(
                io: planeIO, residentExperts: cp.residentExperts, stagingSlots: cp.stagingSlots,
                guKind: info.guKind, downKind: info.downKind, sharedCold: sharedCold)
        } else {
            coldLoadConfig = nil
        }
        var slots: [FNGPUDecodeStack.Slot] = []
        var records: [LayerRecord] = []
        var pleDimMax = 0
        var sharedRope: (cos: QWTensorValue, sin: QWTensorValue, bcos: QWTensorValue, bsin: QWTensorValue)?
        var sharedQSAScores1: QWTensorValue?
        for i in 0..<desc.numLayers {
            try autoreleasepool {
                let gw = try FNGPULoader.loadLayer(i, loader: loader, arena: arena, staging: staging,
                                                   yarnFactor: yarnFactor, coldConfig: coldLoadConfig)
                let pleEmb = loader.pleEmbedding(i, pleRows: rows)
                var gdnM: FNGPUGDNMixer?
                var attnM: FNGPUAttnMixer?
                var state: FNGPUAttnDecodeState?
                switch gw.mixer {
                case .gdn(let g):
                    gdnM = g
                case .attention(let a):
                    attnM = a
                    let st = try FNGPUAttnDecodeState(arena: arena, mixer: a, hidden: H, capacity: kvCap,
                                                      kvMode: resolvedKVMode, mzfMode: resolvedMZFMode,
                                                      sharedRope: sharedRope, sharedQSAScores: sharedQSAScores1)
                    if sharedRope == nil {
                        sharedRope = (cos: st.cos, sin: st.sin, bcos: st.bcos, bsin: st.bsin)
                    }
                    if sharedQSAScores1 == nil {
                        sharedQSAScores1 = st.qsaScores
                    }
                    state = st
                }
                records.append(LayerRecord(weights: gw, attnState: state, ple: pleEmb,
                                           gdn: gdnM, attn: attnM, lowrank: gw.attnHC.lowrank))
                if let pl = gw.ple { pleDimMax = max(pleDimMax, pl.embedDim) }
                if (i & 3) == 3 { loader.st?.adviseDontNeed() }
            }
        }
        let sharedGDN = records.compactMap(\.gdn).first
        let sharedAttn = records.compactMap(\.attn).first
        let tScratch0 = ContinuousClock.now
        let sharedDecodeScr: FNGPUScratch? = try records.first.map { firstRec in
            try FNGPUScratch(arena: arena, T: 1, hidden: H, hc: C, lowrank: firstRec.lowrank,
                             ffn: firstRec.weights.ffn, ple: nil, gdn: sharedGDN, attn: sharedAttn,
                             extraEmbedDim: pleDimMax, maxCapacity: kvCap)
        }
        for rec in records {
            let scr: FNGPUScratch
            if rec.weights.ple != nil || sharedDecodeScr == nil {
                scr = try FNGPUScratch(arena: arena, T: 1, hidden: H, hc: C, lowrank: rec.lowrank,
                                       ffn: rec.weights.ffn, ple: rec.weights.ple, gdn: rec.gdn ?? sharedGDN,
                                       attn: rec.attn ?? sharedAttn, maxCapacity: kvCap)
            } else {
                scr = sharedDecodeScr!
            }
            slots.append(.init(weights: rec.weights, scratch: scr, attn: rec.attnState, ple: rec.ple))
        }
        let coldPipe: ColdEventPipeline?
        let promoCap = max(64, 8 * (desc.expertsPerTok ?? 8))
        if isColdStreaming && coldEvents, let pipe = ColdEventPipeline(device: hal.device, promoCapacity: promoCap) {
            hal.makeResident([pipe.promoList, pipe.bridgeTick, pipe.residentIds])
            coldPipe = pipe
        } else {
            coldPipe = nil
        }
        self.coldEventsPipeline = coldPipe
        self.layerRecords = records
        self.maxPLEDim = pleDimMax
        let decStack = try FNGPUDecodeStack(arena: arena, ctx: ctx, slots: slots, hidden: H, hc: C,
                                            gpuPLETable: gpuPLE)
        decStack.coldEvents = coldPipe
        decStack.coldEventOverlap = coldEventOverlap
        self.decodeStack = decStack
        let mixerPrefix = prefix + "hyper_connection_mixer."
        let headBank = try FNGPULoader.hq4Bank(arena, loader, "lm_head.weight", n: desc.vocab, k: H, staging: staging)
        let mixerDown = try FNGPULoader.hq4Bank(arena, loader, mixerPrefix + "input_mix_weight_down.weight", n: lowrank, k: W, staging: staging)
        let mixerUp = try FNGPULoader.hq4Bank(arena, loader, mixerPrefix + "input_mix_weight_up.weight", n: W, k: lowrank, staging: staging)
        let mixerNorm = try FNGPULoader.f32Buffer(arena, try loader.tensor(mixerPrefix + "hc_norm.weight"))
        self.head = try FNGPUHead(arena: arena, hal: hal, head: headBank, mixerDown: mixerDown, mixerUp: mixerUp,
                                  normWeight: mixerNorm, eps: desc.rmsEps, hidden: H, hc: C, lowrank: lowrank, maxRows: 8)

        var drafterElapsed: Double = 0
        if loadVerifyStack {
            var vSlots: [FNGPUDecodeStack.Slot] = []
            var sharedQSAScores2: QWTensorValue?
            let sharedVerifyScr: FNGPUScratch? = try records.first.map { firstRec in
                try FNGPUScratch(arena: arena, T: 8, hidden: H, hc: C, lowrank: firstRec.lowrank,
                                 ffn: firstRec.weights.ffn, ple: nil, gdn: sharedGDN, attn: sharedAttn,
                                 extraEmbedDim: pleDimMax, maxCapacity: kvCap)
            }
            for rec in records {
                let st2 = try rec.attnState.flatMap { st in
                    try rec.attn.map { a -> FNGPUAttnDecodeState in
                        let s2 = try FNGPUAttnDecodeState(sharingCachesOf: st, arena: arena, mixer: a, rows: 8,
                                                          sharedQSAScores: sharedQSAScores2)
                        if sharedQSAScores2 == nil { sharedQSAScores2 = s2.qsaScores }
                        return s2
                    }
                }
                let scr2: FNGPUScratch
                if rec.weights.ple != nil || sharedVerifyScr == nil {
                    scr2 = try FNGPUScratch(arena: arena, T: 8, hidden: H, hc: C, lowrank: rec.lowrank,
                                            ffn: rec.weights.ffn, ple: rec.weights.ple, gdn: rec.gdn ?? sharedGDN,
                                            attn: rec.attn ?? sharedAttn, maxCapacity: kvCap)
                } else {
                    scr2 = sharedVerifyScr!
                }
                vSlots.append(.init(weights: rec.weights, scratch: scr2, attn: st2, ple: rec.ple))
            }
            let vStack = try FNGPUDecodeStack(arena: arena, ctx: ctx, slots: vSlots, hidden: H, hc: C, rows: 8,
                                              gpuPLETable: gpuPLE)
            vStack.coldEvents = coldPipe
            vStack.coldEventOverlap = coldEventOverlap
            self.verifyStack = vStack
            let tDrafterStart = ContinuousClock.now
            if useDFlash {
                let drafter = try QWDFlashDrafter(
                    geometry: QWModelGeometry(descriptor: desc), hal: hal,
                    packPath: resolvedDFlashPackPath,
                    drafts: max(1, min(FNGPUDFlash.maxDrafts, mtpDrafts)),
                    selectorTopK: dflashSelectorTopK,
                    sessionSlotCount: Self.hyperStreamDFlashSlotCount(
                        maxConcurrentSessions: resolvedMaxSessions, isColdStreaming: coldPipe != nil),
                    preopenedPack: preparedDFlash.pack,
                    preloadedConfig: preparedDFlash.config)
                self.dflash = drafter
                self.dflashPrefixMarker = FNGPUDFlash.dflashGeometryMarker(config: drafter.config)
                self.dflashMaxDrafts = min(FNGPUDFlash.maxDrafts, max(1, drafter.config.blockSize - 1))
                self.dflashHeadStorage = (headBank.containerKind == .bf16)
                    ? .bf16(headBank.blocks)
                    : .q4g(headBank)
                self.mtp = nil
            } else {
                self.dflash = nil
                self.dflashPrefixMarker = nil
                self.dflashMaxDrafts = 0
                self.dflashHeadStorage = nil
                self.mtp = try FNGPUMTP(arena: arena, ctx: ctx, loader: loader, embedTable: embedTable,
                                        headWeight: headBank, capacity: kvCap,
                                        maxPrefillRows: max(resolvedChunk, QWPrefillLimits.maxRows),
                                        kvMode: resolvedKVMode, mzfMode: resolvedMZFMode,
                                        sharedRope: sharedRope, sharedQSAScores1: sharedQSAScores1,
                                        sharedQSAScores2: sharedQSAScores2, staging: staging,
                                        yarnFactor: yarnFactor)
            }
            drafterElapsed = QWLoadTimingBreakdown.elapsedSeconds(from: tDrafterStart, to: ContinuousClock.now)
        } else {
            self.verifyStack = nil
            self.mtp = nil
            self.dflash = nil
            self.dflashPrefixMarker = nil
            self.dflashMaxDrafts = 0
            self.dflashHeadStorage = nil
        }
        // Allocate QSA e-means CSR above 262K; flat Polar-LM4 NAX stays L2-resident and active <= 262K.
        let useQSACluster = Self.shouldAllocateQSAClusters(
            descriptor: desc, lsaConfig: lsaConfig, mzfMode: resolvedMZFMode, kvCap: kvCap)
        if useQSACluster, let attnM = sharedAttn {
            var allStates: [(FNGPUAttnDecodeState, FNGPUAttnDecodeState?)] = []
            for (slotIdx, rec) in records.enumerated() {
                if let st = rec.attnState { allStates.append((st, self.verifyStack?.slots[slotIdx].attn)) }
            }
            if let mtp = self.mtp { allStates.append((mtp.attnState1, mtp.attnState2)) }
            let fnClusterBlock = (!lsaConfig.hasExplicitClusterBlockOverride
                && lsaConfig.clusterBlock == QWLSAConfig.defaultClusterBlock)
                ? QWLSAConfig.emeansClusterBlock
                : lsaConfig.alignedClusterBlock
            self.lsaClusterRegion = try FNGPUAttnDecodeState.allocateLSAClusters(
                hal: hal, kvCap: kvCap, indexHeadDim: attnM.indexHeadDim,
                states: allStates, clusterBlock: fnClusterBlock)
        } else {
            self.lsaClusterRegion = nil
        }
        let dflashBytes = self.dflash.map { FNGPUDFlash.drafterWeightBytes(packPath: $0.packPath, isDSpine: $0.config.isDSpine) } ?? 0
        self.extraWeightBytes = Self.standaloneWeightBytes(
            arenaBuffers: arena.allBuffers,
            layers: self.layerRecords.map(\.weights),
            head: self.head,
            embedTable: self.embedTable,
            gpuPLETable: self.gpuPLETable,
            mtp: self.mtp
        ) + dflashBytes
        let tResidency0 = ContinuousClock.now
        loader.st?.adviseDontNeed()
        hal.adoptPendingResidency()
        hal.primeResidency()
        hal.freezePipelines()
        if let vStack = self.verifyStack {
            _ = try? vStack.forwardRows(history: [0, 0], embedTable: embedTable, head: head,
                                        readStream: false, verifyAllRows: true, mtp: self.mtp,
                                        activeRows: 2, dflash: self.dflash)
            highWaterPos = 2
            wipeSessionState()
        }
        if !evictPrefillScratch {
            let bytes = Self.prefillActivationBytes(
                descriptor: descriptor, maxRows: dynamicMaxPrefillRows, capacity: capacity,
                capQSAScoresForEmeans: hasEmeansQSA)
            if let pre = try? QWArena(hal: hal, weights: 0, activations: bytes, kv: 0, gdnStates: 0, keepAlive: false) {
                pre.prefault(); prefillArena = pre
            }
        }
        arena.weightsRegion().markSteadyState(); arena.activationsRegion().markSteadyState()
        arena.kvRegion().markSteadyState(); arena.kvVSub?.markSteadyState()
        arena.kvAuxSub?.markSteadyState(); arena.gdnRegion().markSteadyState()
        let psoM = hal.psoMetrics
        let tDone = ContinuousClock.now
        let assetsAndPrewarmSec = QWLoadTimingBreakdown.elapsedSeconds(from: tLoad0, to: tWeights0)
        let scratchAndHeadSec = QWLoadTimingBreakdown.elapsedSeconds(from: tScratch0, to: tResidency0)
        self.loadTiming = QWLoadTimingBreakdown(
            totalSeconds: QWLoadTimingBreakdown.elapsedSeconds(from: tLoad0, to: tDone),
            assetsAndPackSeconds: max(0, assetsAndPrewarmSec - psoM.wallSeconds),
            weightLoadSeconds: QWLoadTimingBreakdown.elapsedSeconds(from: tWeights0, to: tScratch0),
            kvAndScratchInitSeconds: max(0, scratchAndHeadSec - drafterElapsed),
            drafterInitSeconds: drafterElapsed,
            psoPrewarmSeconds: psoM.wallSeconds,
            psoCompiledCount: psoM.compiled,
            psoCachedCount: psoM.cached,
            postFreezeMissCount: hal.postFreezeMissCount,
            postFreezeMissedKeys: hal.postFreezeMissedKeys,
            residencySeconds: QWLoadTimingBreakdown.elapsedSeconds(from: tResidency0, to: tDone)
        )
        wireRuntimeCallbacks()
    }

    deinit {
        coldEventsPipeline?.shutdown()
        Self.drainSSDWriteQueue()
        if let b = gpuPLETable?.buffer { hal.evictResident([b]) }
    }
}
