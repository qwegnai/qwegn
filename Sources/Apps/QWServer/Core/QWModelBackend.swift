// QWModelBackend.swift — Multi-model backend Strategy, Adapter, and Factory Registry.
// Decouples QWEngineLifecycleActor from the concrete model family drivers
// while keeping GPU hot-path execution 100% concrete inside each family's engine.

import Foundation
import QWCore
import QWEngine
import QWHAL
import QWHead
import QWKV
import QWQuant
import QWVision

/// Input parameters for a single backend token generation pass.
public struct QWModelGenerationRequest: Sendable {
    public let promptTokens: [Int]
    public let maxNewTokens: Int
    public let sampling: QWSamplingParameters
    public let stopTokenIds: Set<Int>
    public let retainPrefixLength: Int?
    public let hasImages: Bool
    public let collectLogprobs: Bool
    public let topLogprobsCount: Int
    public let onTokenLogprob: (@Sendable (QWTokenLogprob) -> Void)?
    /// Request-local structured-output constraint; nil when unconstrained.
    public let constraint: (any QWTokenConstraint)?
    /// Forces exact target-model speculative verification (`mtpRelaxedMargin = 0`) for tool-calling turns.
    public let exactSpeculation: Bool
    /// Controls per-request prefix-cache lookup and retention (`cache_prompt: false` bypasses caches).
    public let usePrefixCache: Bool
    /// Optional per-request prefix-cache isolation namespace (`prompt_cache_key` / `cache_salt`).
    public let cacheSalt: String?
    /// Optional explicit rank-1 adapter multiplier (`nil` uses driver default).
    public let rank1AdapterScale: Float?
    /// Merged visual feature spans for multimodal prompts.
    public let visualSpans: [QWVisualSpan]
    /// Optional prefill progress callback invoked with `(completedComputedTokens, totalComputedTokens)`.
    public let onPrefillProgress: (@Sendable (Int, Int) -> Void)?

    public init(
        promptTokens: [Int],
        maxNewTokens: Int,
        sampling: QWSamplingParameters,
        stopTokenIds: Set<Int>,
        retainPrefixLength: Int? = nil,
        hasImages: Bool = false,
        collectLogprobs: Bool = false,
        topLogprobsCount: Int = 0,
        onTokenLogprob: (@Sendable (QWTokenLogprob) -> Void)? = nil,
        constraint: (any QWTokenConstraint)? = nil,
        exactSpeculation: Bool = false,
        usePrefixCache: Bool = true,
        cacheSalt: String? = nil,
        rank1AdapterScale: Float? = nil,
        visualSpans: [QWVisualSpan] = [],
        onPrefillProgress: (@Sendable (Int, Int) -> Void)? = nil
    ) {
        self.constraint = constraint
        self.exactSpeculation = exactSpeculation
        self.usePrefixCache = usePrefixCache
        self.cacheSalt = cacheSalt
        self.rank1AdapterScale = rank1AdapterScale
        self.promptTokens = promptTokens
        self.maxNewTokens = maxNewTokens
        self.sampling = sampling
        self.stopTokenIds = stopTokenIds
        self.retainPrefixLength = retainPrefixLength
        self.hasImages = hasImages || !visualSpans.isEmpty
        self.collectLogprobs = collectLogprobs
        self.topLogprobsCount = topLogprobsCount
        self.onTokenLogprob = onTokenLogprob
        self.visualSpans = visualSpans
        self.onPrefillProgress = onPrefillProgress
    }
}

/// Normalized completion telemetry returned by any `QWModelBackend` after generation.
public struct QWModelCompletionMetrics: Sendable {
    public let tokens: [Int]
    public let prefillSec: Double?
    public let decodeSec: Double?
    public let firstTokenSec: Double?
    public let activeContextCapacity: Int
    public let cacheHitTokens: Int
    public let cacheTier: String?
    public let cacheActive: Bool
    public let warmCacheBytes: Int?
    public let ssdCacheBytes: Int?
    public let warmLimitBytes: Int?
    public let ssdLimitBytes: Int?
    public let speculativeSummary: String?
    /// The GPU milliseconds each stage spent, when the engine measured
    /// them. Absent for a stage nobody timed.
    public let stageGPU: [String: Double]
    public let tokenLogprobs: [QWTokenLogprob]

    public init(
        tokens: [Int],
        prefillSec: Double?,
        decodeSec: Double?,
        firstTokenSec: Double?,
        activeContextCapacity: Int,
        cacheHitTokens: Int = 0,
        cacheTier: String? = nil,
        cacheActive: Bool = false,
        warmCacheBytes: Int? = nil,
        ssdCacheBytes: Int? = nil,
        warmLimitBytes: Int? = nil,
        ssdLimitBytes: Int? = nil,
        speculativeSummary: String? = nil,
        stageGPU: [String: Double] = [:],
        tokenLogprobs: [QWTokenLogprob] = []
    ) {
        self.tokens = tokens
        self.prefillSec = prefillSec
        self.decodeSec = decodeSec
        self.firstTokenSec = firstTokenSec
        self.activeContextCapacity = activeContextCapacity
        self.cacheHitTokens = cacheHitTokens
        self.cacheTier = cacheTier
        self.cacheActive = cacheActive
        self.warmCacheBytes = warmCacheBytes
        self.ssdCacheBytes = ssdCacheBytes
        self.warmLimitBytes = warmLimitBytes
        self.ssdLimitBytes = ssdLimitBytes
        self.speculativeSummary = speculativeSummary
        self.stageGPU = stageGPU
        self.tokenLogprobs = tokenLogprobs
    }
}

/// Strategy protocol abstracting model family loading, capabilities, and generation execution.
public protocol QWModelBackend: Sendable {
    var family: QWModelDescriptor.Family { get }
    var descriptor: QWModelDescriptor { get }
    var parametersInfo: QWEngineParametersInfo { get }
    var visionBackend: (any QWVisionBackend)? { get }
    var hardwareCapabilities: QWDeviceCaps? { get }
    /// The cache the engine holds. A byte count nobody measured is absent.
    var prefixCache: QWPrefixCacheState { get }
    /// What the engine behind this backend can do. Absence means "not
    /// available", never a zero.
    var capabilities: Set<QWKnobCapability> { get }
    /// Whether `generate` enforces `QWModelGenerationRequest.constraint`.
    var supportsTokenConstraints: Bool { get }
    var rank1AdapterProvenance: QWRank1AdapterProvenance? { get }
    var loadTiming: QWLoadTimingBreakdown? { get }
    /// Effective MZF-KV mode resolved for the loaded model and host GPU.
    var resolvedMZFMode: QWMZFMode { get }

    func generate(
        request: QWModelGenerationRequest,
        config: QWEngineLifecycleActor.Config,
        onToken: ((Int) -> Bool)?
    ) throws -> QWModelCompletionMetrics

    func buildStandalonePrefixCache(
        tokens: [Int],
        outputURL: URL,
        pinAsSharedBase: Bool,
        onPrefillProgress: (@Sendable (Int, Int) -> Void)?
    ) throws -> Int
    func mountStandalonePrefixCache(from fileURL: URL) throws -> (tokens: [Int], byteCount: Int)
    func unmountSharedBasePrefixes()
    @discardableResult
    func evictIdleWarmPrefixes(olderThan cutoff: Date) -> Int
    func hasCachedPrefix(tokens: [Int], cacheSalt: String?) -> Bool
    func computePromptLogprobs(
        promptTokens: [Int],
        topLogprobsCount: Int,
        sampling: QWSamplingParameters,
        shouldStop: (@Sendable () -> Bool)?
    ) throws -> [QWTokenLogprob]?
}

/// The builder that makes a `QWModelBackend` for a module.
extension QWModelBackend {
    public var supportsTokenConstraints: Bool { false }
    public var rank1AdapterProvenance: QWRank1AdapterProvenance? { nil }
    public var loadTiming: QWLoadTimingBreakdown? { nil }
    public var resolvedMZFMode: QWMZFMode { .off }
    public func buildStandalonePrefixCache(
        tokens: [Int],
        outputURL: URL,
        pinAsSharedBase: Bool,
        onPrefillProgress: (@Sendable (Int, Int) -> Void)?
    ) throws -> Int {
        throw QWModuleError.notImplemented("buildStandalonePrefixCache")
    }
    public func mountStandalonePrefixCache(from fileURL: URL) throws -> (tokens: [Int], byteCount: Int) {
        ([], 0)
    }
    public func unmountSharedBasePrefixes() {}
    @discardableResult
    public func evictIdleWarmPrefixes(olderThan _: Date) -> Int { 0 }
    public func hasCachedPrefix(tokens: [Int], cacheSalt: String?) -> Bool { false }
    public func computePromptLogprobs(
        promptTokens: [Int],
        topLogprobsCount: Int,
        sampling: QWSamplingParameters,
        shouldStop: (@Sendable () -> Bool)?
    ) throws -> [QWTokenLogprob]? {
        nil
    }
}

public typealias QWModelBackendBuilder = @Sendable (
    QWEngineLifecycleActor.Config,
    QWModelDescriptor,
    QWServerLogger
) throws -> any QWModelBackend

/// A module and the builder that makes a backend for it.
public struct QWModelBackendRegistration: @unchecked Sendable {
    public let module: Any.Type
    public let builder: QWModelBackendBuilder

    public init(module: Any.Type, builder: @escaping QWModelBackendBuilder) {
        self.module = module
        self.builder = builder
    }
}

/// Thread-safe registry of the backend builders, one per module. The
/// lookup asks the module registry which module serves a family: the
/// server never names a family to load one.
public final class QWModelBackendRegistry: @unchecked Sendable {
    public static let shared = QWModelBackendRegistry()

    let lock = NSLock()
    var builders: [ObjectIdentifier: QWModelBackendRegistration]

    public init(registrations: [QWModelBackendRegistration] = []) {
        var map: [ObjectIdentifier: QWModelBackendRegistration] = [:]
        for registration in registrations {
            map[ObjectIdentifier(registration.module)] = registration
        }
        self.builders = map
    }

    public func register(module: Any.Type, builder: @escaping QWModelBackendBuilder) {
        lock.withLock {
            builders[ObjectIdentifier(module)] = QWModelBackendRegistration(module: module, builder: builder)
        }
    }

    public func builder(for module: Any.Type) -> QWModelBackendBuilder? {
        let override = lock.withLock { builders[ObjectIdentifier(module)]?.builder }
        if let override { return override }
        guard let moduleType = module as? any QWInferenceModule.Type else { return nil }
        return { config, descriptor, logger in
            try QWUnifiedModelBackend.load(moduleType: moduleType, config: config,
                                           descriptor: descriptor, logger: logger)
        }
    }

    public func loadBackend(
        config: QWEngineLifecycleActor.Config,
        descriptor: QWModelDescriptor,
        logger: QWServerLogger
    ) throws -> any QWModelBackend {
        // Which module serves this family is the module registry's
        // answer, and it is the only place in the tree that knows.
        guard let moduleType = QWModuleRegistry.moduleType(for: descriptor.family) else {
            throw QWEngineError.unsupportedModel(descriptor.modelType)
        }
        guard let builder = builder(for: moduleType) else {
            throw QWEngineError.unsupportedModel(descriptor.modelType)
        }
        return try builder(config, descriptor, logger)
    }
}

// MARK: - Pack facts the banner reports

/// Facts about a loaded pack that the banner reports. Read from the
/// pack's own metadata at load time — the banner states no model fact
/// it did not observe.
enum QWBackendFacts {
    /// How the pack actually stores the LM head, as its entry says.
    /// The raw planes are BF16, so that is the label they get; a head
    /// that is not in the pack is reported as not found, not assumed.
    static func headStorageLabel(packPath: String) -> String {
        let root = QWModelRoot(url: URL(fileURLWithPath: packPath))
        if root.kind == .safetensorsSingle || root.kind == .safetensorsSharded {
            return "HQ4_G32_M5 (online GPU)"
        }
        guard let pack = try? QWQuant.Pack(url: URL(fileURLWithPath: packPath)) else {
            return "pack metadata unreadable"
        }
        let headNames = [
            "lm_head.weight",
            "model.language_model.lm_head.weight",
            "model.lm_head.weight",
        ]
        guard let head = headNames.lazy.compactMap({ try? pack.entry($0) }).first else {
            return "not found in the pack"
        }
        return entryStorageLabel(head)
    }

    private static func entryStorageLabel(_ head: QWQTensorEntry) -> String {
        if head.rawOff != nil {
            switch head.kind?.lowercased() {
            case "f32": return "F32 (verbatim)"
            case "f16": return "F16 (verbatim)"
            default: return "BF16 (verbatim)"
            }
        }
        if head.hq4Off != nil {
            if head.isSHVQ {
                return QWSHVQBlock.formatName(bits: head.hqBits, group: head.hqGroup)
            }
            if head.isSWAR {
                return QWSWARBlock.formatName(bits: head.hqBits, group: head.hqGroup)
            }
            if head.isW4A8 {
                return head.isRotatedHQ ? "HQ4A8_G\(head.hqGroup)" : "W4A8_G\(head.hqGroup)"
            }
            if head.isW8A8 {
                return head.isRotatedHQ ? "HQ8A8_G\(head.hqGroup)" : "W8A8_G\(head.hqGroup)"
            }
            if head.hq?.vq == "aq" {
                return QWAQBlock.formatName(bits: head.hqBits, group: head.hqGroup)
            }
            if head.isIncumbentHQ4 {
                return "HQ4_G32_M5"
            }
            return "HQ\(head.hqBits)_G\(head.hqGroup)"
        }
        if head.hq8Off != nil { return "HQ8_G32_M5" }
        return "unknown layout"
    }

    /// The head's container, as the LOADED ENGINE reports it. The engine
    /// decided the container and the loader filled it, so the engine's own
    /// word is the only one that can be true.
    static func headStorageLabel(engine: any QWInferenceEngine, packPath: String) -> String {
        guard let format = engine.report.headFormat ?? engine.report.weightFormat else {
            return headStorageLabel(packPath: packPath)
        }
        return format == "HQ4_G32" ? "HQ4_G32_M5 (online GPU)" : "\(format) (native, GPU)"
    }

    /// Whether this pack carries vision weights. This says what the
    /// pack holds; it is not a claim that a vision tower was loaded.
    static func visionStatus(packPath: String) -> String {
        if QWVisionOnDemandBackend.hasVisionWeights(modelPath: packPath) {
            return "weights present in the pack"
        }
        return "not present in this pack"
    }
}

// MARK: - Unified Model Backend Adapter

/// Unified backend adapter over `any QWInferenceEngine` for all model families.
public struct QWUnifiedModelBackend: QWModelBackend {
    public let engine: any QWInferenceEngine
    public let descriptor: QWModelDescriptor
    public let parametersInfo: QWEngineParametersInfo
    public let visionBackend: (any QWVisionBackend)?
    public let hardwareCapabilities: QWDeviceCaps?
    private let resolvedSpeculation: QWSpeculativeParameters?

    public var family: QWModelDescriptor.Family { descriptor.family }
    /// The cache the engine holds, as the engine reports it.
    public var prefixCache: QWPrefixCacheState { engine.prefixCache }
    /// What the engine can do, as the engine reports it: the capabilities
    /// come from the module behind it, not from the family it serves.
    public var capabilities: Set<QWKnobCapability> { engine.capabilities }
    public var supportsTokenConstraints: Bool { engine.supportsTokenConstraints }
    public var rank1AdapterProvenance: QWRank1AdapterProvenance? { engine.rank1AdapterProvenance }
    public var loadTiming: QWLoadTimingBreakdown? { engine.report.loadTiming }
    public var resolvedMZFMode: QWMZFMode { engine.report.resolvedMZFMode }
    public func hasCachedPrefix(tokens: [Int], cacheSalt: String?) -> Bool {
        engine.hasCachedPrefix(tokens: tokens, cacheSalt: cacheSalt)
    }

    public init(
        engine: any QWInferenceEngine,
        descriptor: QWModelDescriptor,
        parametersInfo: QWEngineParametersInfo,
        visionBackend: (any QWVisionBackend)? = nil,
        hardwareCapabilities: QWDeviceCaps? = nil,
        resolvedSpeculation: QWSpeculativeParameters? = nil
    ) {
        self.engine = engine
        self.descriptor = descriptor
        self.parametersInfo = parametersInfo
        self.visionBackend = visionBackend
        self.hardwareCapabilities = hardwareCapabilities
        self.resolvedSpeculation = resolvedSpeculation
    }

    public static func load(
        moduleType: any QWInferenceModule.Type,
        config: QWEngineLifecycleActor.Config,
        descriptor: QWModelDescriptor,
        logger: QWServerLogger
    ) throws -> QWUnifiedModelBackend {
        let specPinned = ["mtpDrafts", "mtpBackend", "dflashDraftPackPath"].contains { key in
            guard let src = config.sourceSummary[key] else { return false }
            return src.hasPrefix("cli") || src.hasPrefix("env")
        }
        var effectiveSpecParams = config.speculativeParameters
        if !specPinned {
            let stepDown = QWServerSettings.stepDownAutoDrafterIfUMAConstrained(
                speculation: effectiveSpecParams,
                dflashPackPath: effectiveSpecParams.dflashDraftPackPath,
                descriptor: descriptor,
                packPath: config.packPath,
                contextTokens: config.maxContext,
                kvMode: config.kvMode,
                prefillChunkSize: config.prefillChunkSize,
                osReserveGiB: config.engineTuning.osReserveGiB,
                baseTuning: config.engineTuning,
                lsaConfig: config.lsaConfig,
                mzfMode: config.lsaConfig.mzfMode,
                preferExactBackend: config.samplingParameters.isGreedy,
                log: { logger.log(.info, $0) }
            )
            effectiveSpecParams = stepDown.speculation
        }
        let speculation = try moduleType.resolveSpeculation(
            effectiveSpecParams, descriptor: descriptor,
            environment: ProcessInfo.processInfo.environment, modelSwitch: false)

        // The unified engine builds and configures the model for its descriptor.
        let engine = try QWEngine(
            options: try config.makeEngineBuildOptions(speculation: speculation),
            descriptor: descriptor,
            moduleType: moduleType
        )

        let hasVisionTower = engine.capabilities.contains(.vision)
            && (descriptor.visDepth > 0 || descriptor.visionTowerConfig != nil)
        let visionBackend = hasVisionTower
            ? try Self.loadVisionIfPresent(
                packPath: config.packPath,
                loadVision: config.loadVision,
                allowOnDemand: !config.visionDisabledExplicitly,
                logger: logger
            )
            : nil
        if visionBackend?.isLoaded == true, config.cacheConfig.warmByteLimit > 0 {
            try? engine.configurePrefixCache(config.cacheConfig)
        }
        QWCacheReporting.reportCacheConfiguration(engine: engine, config: config, logger: logger)
        let halCaps = QWDeviceCaps.current
        let reportedDrafts = engine.report.activeSpeculativeDrafts
            ?? (engine.capabilities.contains(.speculative) ? speculation.reportedDrafts : 0)
        let backendName = engine.report.activeSpeculativeBackend ?? speculation.reportedBackend
        let headLabel = QWBackendFacts.headStorageLabel(engine: engine, packPath: config.packPath)

        let params = QWEngineParametersInfo(
            modelPackPath: config.packPath,
            modelName: config.modelName,
            modelDescriptor: descriptor,
            headStorage: headLabel,
            visionStatus: (visionBackend?.isLoaded == true)
                ? "Active (vision tower loaded)"
                : ((visionBackend?.allowOnDemand == true)
                    ? "On-demand (0 B idle; loads per image turn)"
                    : (hasVisionTower
                        ? QWBackendFacts.visionStatus(packPath: config.packPath)
                        : "not present in this pack")),
            contextBudget: engine.report.contextCapacity ?? config.maxContext,
            kvMode: config.kvMode,
            mtpDrafts: reportedDrafts,
            mtpBackend: backendName,
            gdnPrefillMode: config.gdnPrefill,
            prefillScratchEviction: config.evictPrefillScratch,
            prefillChunkRows: config.prefillChunkSize,
            weightContainerNote: engine.report.weightFormatDeclineReason,
            pleResidencyNote: engine.report.pleResidencyNote
        )

        return QWUnifiedModelBackend(
            engine: engine,
            descriptor: descriptor,
            parametersInfo: params,
            visionBackend: visionBackend,
            hardwareCapabilities: halCaps,
            resolvedSpeculation: speculation.parameters
        )
    }

    private static func loadVisionIfPresent(
        packPath: String,
        loadVision: Bool,
        allowOnDemand: Bool,
        logger: QWServerLogger
    ) throws -> (any QWVisionBackend)? {
        guard QWVisionOnDemandBackend.hasVisionWeights(modelPath: packPath) else {
            return nil
        }
        let clock = ContinuousClock()
        let vt0 = clock.now
        let eager = loadVision
        do {
            let vb = try QWVisionOnDemandBackend(
                modelPath: packPath,
                keepResident: eager,
                allowOnDemand: allowOnDemand
            )
            let d = vt0.duration(to: clock.now)
            let ms = Double(d.components.attoseconds) / 1e15 + Double(d.components.seconds) * 1e3
            let modeNote = eager
                ? "resident fp32 planes"
                : (allowOnDemand
                    ? "on-demand (0 B idle; loads per image turn)"
                    : "disabled (--no-load-vision; 0 B RAM)")
            logger.log(.info, String(format: "vision_backend_make_ms=%.1f (%@, mode=ref)", ms, modeNote))
            return vb
        } catch {
            logger.log(.error, "vision_backend_make_failed: \(error) (probe key present — refusing silent no-vision boot)")
            throw error
        }
    }

    public func generate(
        request: QWModelGenerationRequest,
        config: QWEngineLifecycleActor.Config,
        onToken: ((Int) -> Bool)?
    ) throws -> QWModelCompletionMetrics {
        let cacheActive = engine.hasPrefixCache && request.usePrefixCache
        let samplerConfig = QWSamplerConfig(request.sampling, vocabulary: descriptor.vocab)
        // The server says what it wants; the engine decides whether it
        // can serve it and which path it takes.
        var speculation = resolvedSpeculation ?? config.speculativeParameters
        if request.exactSpeculation {
            speculation.mtpRelaxedMargin = 0
            let curBackend = speculation.mtpBackend?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if curBackend == nil || curBackend == "variational" || curBackend == "relaxed" || curBackend == "plm" {
                speculation.mtpBackend = "standard"
            }
        }
        let engineRequest = QWGenerationRequest(
            prompt: request.promptTokens,
            maxNew: request.maxNewTokens,
            stopIDs: request.stopTokenIds,
            sampling: samplerConfig,
            usePrefixCache: cacheActive,
            speculative: speculation,
            retainPrefixLength: cacheActive ? request.retainPrefixLength : nil,
            collectTimings: true,
            collectLogprobs: request.collectLogprobs,
            topLogprobsCount: request.topLogprobsCount,
            onTokenLogprob: request.onTokenLogprob,
            constraint: request.constraint,
            visualSpans: request.visualSpans,
            cacheSalt: request.cacheSalt,
            rank1AdapterScale: request.rank1AdapterScale,
            onPrefillProgress: request.onPrefillProgress
        )
        let result = try engine.generate(request: engineRequest, onToken: onToken)
        let cache = engine.prefixCache
        let stageGPU: [String: Double] = result.prefillGPUSeconds.map { ["prefill": $0 * 1000.0] } ?? [:]
        return QWModelCompletionMetrics(
            tokens: result.tokens,
            prefillSec: result.prefillSeconds,
            decodeSec: result.decodeSeconds,
            firstTokenSec: result.firstTokenSeconds,
            activeContextCapacity: engine.report.contextCapacity ?? config.maxContext,
            cacheHitTokens: result.cache?.matchedTokens ?? 0,
            cacheTier: result.cache?.tier,
            cacheActive: cacheActive || (result.cache?.hit == true),
            warmCacheBytes: cache.warmBytes,
            ssdCacheBytes: cache.ssdBytes,
            warmLimitBytes: cache.isConfigured ? (cache.warmLimitBytes ?? 0) : 0,
            ssdLimitBytes: cache.isConfigured ? (cache.ssdLimitBytes ?? 0) : 0,
            speculativeSummary: result.speculativeSummary,
            stageGPU: stageGPU,
            tokenLogprobs: result.tokenLogprobs
        )
    }

    public func buildStandalonePrefixCache(
        tokens: [Int],
        outputURL: URL,
        pinAsSharedBase: Bool,
        onPrefillProgress: (@Sendable (Int, Int) -> Void)?
    ) throws -> Int {
        try engine.buildStandalonePrefixCache(
            tokens: tokens,
            outputURL: outputURL,
            pinAsSharedBase: pinAsSharedBase,
            onPrefillProgress: onPrefillProgress
        )
    }

    public func mountStandalonePrefixCache(from fileURL: URL) throws -> (tokens: [Int], byteCount: Int) {
        try engine.mountStandalonePrefixCache(from: fileURL)
    }

    public func unmountSharedBasePrefixes() {
        engine.unmountSharedBasePrefixes()
    }

    @discardableResult
    public func evictIdleWarmPrefixes(olderThan cutoff: Date) -> Int {
        engine.evictIdleWarmPrefixes(olderThan: cutoff)
    }

    public func computePromptLogprobs(
        promptTokens: [Int],
        topLogprobsCount: Int,
        sampling: QWSamplingParameters,
        shouldStop: (@Sendable () -> Bool)?
    ) throws -> [QWTokenLogprob]? {
        guard let unified = engine as? QWEngine else { return nil }
        let samplerConfig = QWSamplerConfig(sampling, vocabulary: descriptor.vocab)
        return try unified.computePromptLogprobs(
            promptTokens: promptTokens,
            sampling: samplerConfig,
            topLogprobsCount: topLogprobsCount,
            shouldStop: shouldStop
        )
    }
}

/// The cache configuration the server reports, whichever family serves it.
enum QWCacheReporting {
    static func configurationSummary(
        state: QWPrefixCacheState,
        pleResidencyNote: String?,
        config: QWEngineLifecycleActor.Config
    ) -> (level: QWLogLevel, message: String) {
        let effectiveWarmLimit = state.isConfigured ? (state.warmLimitBytes ?? 0) : 0
        let effectiveSSDLimit = state.isConfigured ? (state.ssdLimitBytes ?? 0) : 0
        if effectiveWarmLimit > 0 {
            return (.info, String(
                format: "Prefix cache initialized (kvMode=%@): warmLimit=%.2f GB (requested=%.2f GB), ssdLimit=%.2f GB, entryLimit=%d, maxConcurrentSessions=%d",
                String(describing: config.kvMode),
                Double(effectiveWarmLimit) / 1_073_741_824.0,
                Double(config.cacheConfig.warmByteLimit) / 1_073_741_824.0,
                Double(effectiveSSDLimit) / 1_073_741_824.0,
                config.cacheConfig.entryLimit,
                config.maxConcurrentSessions))
        }
        if effectiveSSDLimit > 0 {
            if config.cacheConfig.warmByteLimit > 0 {
                return (.warn, String(
                    format: "Prefix cache warm RAM clamped to 0.00 GB (requested=%.2f GB) to preserve unified-memory headroom; Cold SSD tier active (ssdLimit=%.2f GB).",
                    Double(config.cacheConfig.warmByteLimit) / 1_073_741_824.0,
                    Double(effectiveSSDLimit) / 1_073_741_824.0))
            }
            return (.info, String(
                format: "Prefix cache initialized in Cold SSD-only mode (warmLimit=0.00 GB, ssdLimit=%.2f GB).",
                Double(effectiveSSDLimit) / 1_073_741_824.0))
        }
        if config.cacheConfig.warmByteLimit > 0 {
            let pleNote = pleResidencyNote ?? ""
            let hasResidentPLE = pleNote.contains("GPU") || pleNote.contains("mmap")
            let supportsSSD = state.ssdLimitBytes != nil
            let hint: String
            switch (hasResidentPLE, supportsSSD) {
            case (true, true):
                hint = " Pass --stream-ngrams or --ssd-cache-limit <GB> to keep prefix caching active."
            case (true, false):
                hint = " Pass --stream-ngrams to keep prefix caching active."
            case (false, true):
                hint = " Pass --ssd-cache-limit <GB> to keep prefix caching active."
            case (false, false):
                hint = " Lower --context-tokens or free host memory to keep warm prefix caching active."
            }
            return (.warn, String(
                format: "Prefix cache DISABLED: warm RAM clamped to 0.00 GB (requested=%.2f GB, ssdLimit=0.00 GB) to preserve unified-memory headroom.%@",
                Double(config.cacheConfig.warmByteLimit) / 1_073_741_824.0,
                hint))
        }
        if config.cacheConfig.warmByteLimit == 0 && config.cacheConfig.ssdByteLimit > 0 && state.ssdLimitBytes == nil {
            return (.info, "Prefix cache is disabled (warmByteLimit=0; Cold SSD unsupported by this runtime).")
        }
        return (.info, "Prefix cache is disabled (warmByteLimit=0, ssdByteLimit=0).")
    }

    static func formatEvent(_ event: QWPrefixCacheEvent) -> (level: QWLogLevel, message: String) {
        switch event {
        case .hit(let tier, let matched, let total):
            let pct = total > 0 ? (Double(matched) / Double(total)) * 100.0 : 0.0
            return (.info, String(
                format: "[PrefixCache] HIT (%@): %d/%d tokens matched (%.1f%%) | Suffix to prefill: %d tokens",
                tier.isEmpty ? "unknown tier" : tier, matched, total, pct, total - matched))
        case .miss(let total):
            return (.info, String(
                format: "[PrefixCache] MISS: 0/%d tokens matched | Prefilling full prompt (%d tokens)",
                total, total))
        case .retained(let tokens, let chargedBytes, let storeTotalBytes, let limitBytes, let tier):
            let tierLabel = tier == .coldSSD ? "cold SSD" : "warm RAM"
            return (.info, String(
                format: "[PrefixCache] RETAINED: %d tokens in %@ (entry: %.1f MB | store: %.1f / %.0f MB)",
                tokens, tierLabel, Double(chargedBytes) / 1_048_576.0,
                Double(storeTotalBytes) / 1_048_576.0, Double(limitBytes) / 1_048_576.0))
        case .skippedOversize(let tokens, let charge, let limitBytes, let tier):
            let tierLabel = tier == .coldSSD ? "cold SSD" : "warm RAM"
            return (.warn, String(
                format: "[PrefixCache] RETENTION SKIPPED: %d tokens (%.1f MB) exceeds %@ limit (%.0f MB)",
                tokens, Double(charge) / 1_048_576.0, tierLabel, Double(limitBytes) / 1_048_576.0))
        case .evicted(let tokens, let freedBytes):
            return (.info, String(
                format: "[PrefixCache] EVICTED: %d tokens to make room for newer prefixes (freed %.1f MB)",
                tokens, Double(freedBytes) / 1_048_576.0))
        case .ioFailure(let operation, let message):
            return (.warn, "[PrefixCache] \(operation.rawValue) failed: \(message)")
        }
    }

    static func reportCacheConfiguration(
        engine: any QWInferenceEngine,
        config: QWEngineLifecycleActor.Config,
        logger: QWServerLogger
    ) {
        let summary = configurationSummary(
            state: engine.prefixCache, pleResidencyNote: engine.report.pleResidencyNote, config: config
        )
        logger.log(summary.level, summary.message)
        engine.onCacheEvent = { [logger] event in
            let formatted = formatEvent(event)
            logger.log(formatted.level, formatted.message)
        }
    }
}
