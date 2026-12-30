// StubBackends.swift — Consolidated test stubs for QWModelBackend, QWVisionBackend, and QWDecisionExecutionBackend.
import Foundation
import QWCore
import QWDecision
import QWEngine
import QWHAL
import QWMM
import QWToken
import QWVision
@testable import QWServer

final class LockedStateBox<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Value
    init(_ value: Value) { self.value = value }
    func get() -> Value { lock.withLock { value } }
    func set(_ next: Value) { lock.withLock { value = next } }
}

final class StubModelBackend: QWModelBackend, @unchecked Sendable {
    private let lock = NSLock()
    let descriptor: QWModelDescriptor
    var family: QWModelDescriptor.Family { descriptor.family }
    let parametersInfo: QWEngineParametersInfo
    let visionBackend: (any QWVisionBackend)?
    let hardwareCapabilities: QWDeviceCaps? = nil
    let capabilities: Set<QWKnobCapability>
    let supportsTokenConstraints: Bool

    private var _prefixCache: QWPrefixCacheState
    private var _generateCount = 0
    private var _promptLogprobsCount = 0
    private var _mountCount = 0
    private var _unmountCount = 0
    private var _idleEvictCutoffs: [Date] = []
    private var _capturedRequests: [QWModelGenerationRequest] = []
    private var _mountedURLs: [URL] = []
    private var _builtTokenCounts: [Int] = []
    private var _builtOutputURLs: [URL] = []

    var prefixCache: QWPrefixCacheState {
        get { lock.withLock { _prefixCache } }
        set { lock.withLock { _prefixCache = newValue } }
    }
    var generateCount: Int { lock.withLock { _generateCount } }
    var promptLogprobsCount: Int { lock.withLock { _promptLogprobsCount } }
    var mountCount: Int { lock.withLock { _mountCount } }
    var unmountCount: Int { lock.withLock { _unmountCount } }
    var idleEvictCutoffs: [Date] { lock.withLock { _idleEvictCutoffs } }
    var capturedRequests: [QWModelGenerationRequest] { lock.withLock { _capturedRequests } }
    var mountedURLs: [URL] { lock.withLock { _mountedURLs } }
    var builtTokenCounts: [Int] { lock.withLock { _builtTokenCounts } }
    var builtOutputURLs: [URL] { lock.withLock { _builtOutputURLs } }

    typealias GenerateHandler = @Sendable (
        QWModelGenerationRequest, QWEngineLifecycleActor.Config, ((Int) -> Bool)?, QWEngineParametersInfo
    ) throws -> QWModelCompletionMetrics
    typealias BuildCacheHandler = @Sendable (
        [Int], URL, Bool, (@Sendable (Int, Int) -> Void)?
    ) throws -> Int
    typealias MountCacheHandler = @Sendable (URL) throws -> (tokens: [Int], byteCount: Int)
    typealias PromptLogprobsHandler = @Sendable (
        [Int], Int, QWSamplingParameters, (@Sendable () -> Bool)?
    ) throws -> [QWTokenLogprob]?

    private let onGenerate: GenerateHandler
    private let onBuildPrefixCache: BuildCacheHandler?
    private let onMountPrefixCache: MountCacheHandler?
    private let onUnmountPrefixCache: (@Sendable () -> QWPrefixCacheState?)?
    private let onEvictIdleWarmPrefixes: (@Sendable (Date) -> (count: Int, nextCache: QWPrefixCacheState?))?
    private let onComputePromptLogprobs: PromptLogprobsHandler?

    init(
        config: QWEngineLifecycleActor.Config? = nil,
        descriptor: QWModelDescriptor = .qwen38_27b,
        parametersInfo: QWEngineParametersInfo? = nil,
        headStorage: String = "HQ4_G32_M5",
        contextBudget: Int? = nil,
        visionBackend: (any QWVisionBackend)? = nil,
        prefixCache: QWPrefixCacheState = QWPrefixCacheState(
            isConfigured: true, warmBytes: 0, ssdBytes: 0, warmEntries: 0, ssdEntries: 0
        ),
        capabilities: Set<QWKnobCapability> = [.lsa],
        supportsTokenConstraints: Bool = true,
        onBuildPrefixCache: BuildCacheHandler? = nil,
        onMountPrefixCache: MountCacheHandler? = nil,
        onUnmountPrefixCache: (@Sendable () -> QWPrefixCacheState?)? = nil,
        onEvictIdleWarmPrefixes: (@Sendable (Date) -> (count: Int, nextCache: QWPrefixCacheState?))? = nil,
        onComputePromptLogprobs: PromptLogprobsHandler? = nil,
        onGenerate: GenerateHandler? = nil
    ) {
        self.descriptor = descriptor
        self.visionBackend = visionBackend
        self._prefixCache = prefixCache
        self.capabilities = capabilities
        self.supportsTokenConstraints = supportsTokenConstraints
        self.onBuildPrefixCache = onBuildPrefixCache
        self.onMountPrefixCache = onMountPrefixCache
        self.onUnmountPrefixCache = onUnmountPrefixCache
        self.onEvictIdleWarmPrefixes = onEvictIdleWarmPrefixes
        self.onComputePromptLogprobs = onComputePromptLogprobs
        if let parametersInfo {
            self.parametersInfo = parametersInfo
        } else {
            let c = config ?? QWEngineLifecycleActor.Config(
                packPath: "/dummy/model.qwp", modelName: "stub", host: "127.0.0.1", port: 0
            )
            self.parametersInfo = QWEngineParametersInfo(
                modelPackPath: c.packPath,
                modelName: c.modelName,
                modelDescriptor: descriptor,
                headStorage: headStorage,
                visionStatus: visionBackend == nil ? "none" : "loaded",
                contextBudget: contextBudget ?? c.maxContext,
                kvMode: c.kvMode,
                mtpDrafts: 0,
                mtpBackend: "none",
                gdnPrefillMode: "sequential",
                prefillScratchEviction: c.evictPrefillScratch,
                prefillChunkRows: c.prefillChunkSize,
                weightContainerNote: nil
            )
        }
        self.onGenerate = onGenerate ?? { _, cfg, _, info in
            QWModelCompletionMetrics(
                tokens: [], prefillSec: 0.01, decodeSec: 0.01, firstTokenSec: 0.01,
                activeContextCapacity: min(cfg.maxContext, info.contextBudget)
            )
        }
    }

    func generate(
        request: QWModelGenerationRequest,
        config: QWEngineLifecycleActor.Config,
        onToken: ((Int) -> Bool)?
    ) throws -> QWModelCompletionMetrics {
        lock.withLock {
            _generateCount += 1
            _capturedRequests.append(request)
        }
        return try onGenerate(request, config, onToken, parametersInfo)
    }

    func buildStandalonePrefixCache(
        tokens: [Int],
        outputURL: URL,
        pinAsSharedBase: Bool,
        onPrefillProgress: (@Sendable (Int, Int) -> Void)?
    ) throws -> Int {
        lock.withLock {
            _builtTokenCounts.append(tokens.count)
            _builtOutputURLs.append(outputURL)
            if pinAsSharedBase { _mountedURLs.append(outputURL) }
        }
        if let handler = onBuildPrefixCache {
            return try handler(tokens, outputURL, pinAsSharedBase, onPrefillProgress)
        }
        return 0
    }

    func mountStandalonePrefixCache(from fileURL: URL) throws -> (tokens: [Int], byteCount: Int) {
        lock.withLock {
            _mountCount += 1
            _mountedURLs.append(fileURL)
        }
        if let handler = onMountPrefixCache {
            return try handler(fileURL)
        }
        return ([], 0)
    }

    func unmountSharedBasePrefixes() {
        let next = onUnmountPrefixCache?()
        lock.withLock {
            _unmountCount += 1
            if let next { _prefixCache = next }
        }
    }

    func evictIdleWarmPrefixes(olderThan cutoff: Date) -> Int {
        let outcome = onEvictIdleWarmPrefixes?(cutoff)
        lock.withLock {
            _idleEvictCutoffs.append(cutoff)
            if let next = outcome?.nextCache { _prefixCache = next }
        }
        return outcome?.count ?? 0
    }

    func computePromptLogprobs(
        promptTokens: [Int],
        topLogprobsCount: Int,
        sampling: QWSamplingParameters,
        shouldStop: (@Sendable () -> Bool)?
    ) throws -> [QWTokenLogprob]? {
        lock.withLock { _promptLogprobsCount += 1 }
        return try onComputePromptLogprobs?(promptTokens, topLogprobsCount, sampling, shouldStop)
    }
}

final class StubVisionBackend: QWVisionBackend, @unchecked Sendable {
    private let lock = NSLock()
    let visionConfig: QWVisionConfig
    private let outDim: Int
    private var _isLoaded: Bool
    private let _keepResident: Bool
    private let _allowOnDemand: Bool
    private let _isVisionEnabledOverride: Bool?
    private let prepareSleepMicros: UInt32
    private var _loadTransitions = 0
    private var _unloadTransitions = 0
    private var _encodeCallCount = 0
    private var _activeCount = 0
    private var _maxConcurrent = 0
    private let onPrepare: (@Sendable (Bool, Bool) throws -> Bool)?
    private let onEncodeHook: (@Sendable ([Float], QWVisionGridPlan, Int, Int) async throws -> [Float])?

    var isLoaded: Bool { lock.withLock { _isLoaded } }
    var keepResident: Bool { _keepResident }
    var allowOnDemand: Bool { _allowOnDemand }
    var isVisionEnabled: Bool {
        _isVisionEnabledOverride ?? (lock.withLock { _isLoaded } || _keepResident || _allowOnDemand)
    }
    var residentBytes: Int { isLoaded ? 1024 : 0 }
    var loadTransitions: Int { lock.withLock { _loadTransitions } }
    var unloadTransitions: Int { lock.withLock { _unloadTransitions } }
    var encodeCallCount: Int { lock.withLock { _encodeCallCount } }
    var maxConcurrent: Int { lock.withLock { _maxConcurrent } }

    init(
        visionConfig: QWVisionConfig = .qwen3VLReference,
        outDim: Int = 16,
        isLoaded: Bool = false,
        keepResident: Bool = false,
        allowOnDemand: Bool = true,
        isVisionEnabled: Bool? = nil,
        prepareSleepMicros: UInt32 = 0,
        onPrepare: (@Sendable (Bool, Bool) throws -> Bool)? = nil,
        onEncode: (@Sendable ([Float], QWVisionGridPlan, Int, Int) async throws -> [Float])? = nil
    ) {
        self.visionConfig = visionConfig
        self.outDim = outDim
        self._isLoaded = isLoaded
        self._keepResident = keepResident
        self._allowOnDemand = allowOnDemand
        self._isVisionEnabledOverride = isVisionEnabled
        self.prepareSleepMicros = prepareSleepMicros
        self.onPrepare = onPrepare
        self.onEncodeHook = onEncode
    }

    func setVisionLoaded(_ loaded: Bool) throws {
        lock.withLock { _isLoaded = loaded }
    }

    func unloadTransient() {
        lock.withLock {
            guard !_keepResident, _isLoaded else { return }
            _unloadTransitions += 1
            _isLoaded = false
        }
    }

    func prepareForPrompt(hasImages: Bool) throws {
        if let onPrepare {
            let next = try onPrepare(hasImages, isLoaded)
            lock.withLock { _isLoaded = next }
            return
        }
        lock.withLock {
            _activeCount += 1
            if _activeCount > _maxConcurrent { _maxConcurrent = _activeCount }
            if hasImages {
                if !_isLoaded { _loadTransitions += 1 }
                _isLoaded = true
            } else if _isLoaded && !_keepResident {
                _unloadTransitions += 1
                _isLoaded = false
            }
        }
        // lint:allow-sleep(synthetic prepare delay in test stub)
        if prepareSleepMicros > 0 { usleep(prepareSleepMicros) }
        lock.withLock { _activeCount -= 1 }
    }

    func encode(
        patches: [Float],
        grid: QWVisionGridPlan,
        bins: QWVisionRef.InterpBins,
        posIds: [Int32]
    ) async throws -> [Float] {
        let count = lock.withLock {
            _encodeCallCount += 1
            return _encodeCallCount
        }
        if let onEncodeHook {
            return try await onEncodeHook(patches, grid, outDim, count)
        }
        try prepareForPrompt(hasImages: true)
        return [Float](repeating: 0.25, count: grid.nToken * outDim)
    }
}

final class StubDecisionBackend: QWDecisionExecutionBackend, @unchecked Sendable {
    private let lock = NSLock()
    let decisionConfig: QWDecisionModelConfig
    let maxContextLength: Int
    private var _lastSequenceCount = 0
    var lastSequenceCount: Int { lock.withLock { _lastSequenceCount } }
    private let handler: @Sendable (QWDecisionBackendBatchRequest) throws -> QWDecisionBackendOutput

    init(
        decisionConfig: QWDecisionModelConfig,
        maxContextLength: Int = 4096,
        handler: @escaping @Sendable (QWDecisionBackendBatchRequest) throws -> QWDecisionBackendOutput
    ) {
        self.decisionConfig = decisionConfig
        self.maxContextLength = maxContextLength
        self.handler = handler
    }

    func evaluate(_ request: QWDecisionBackendBatchRequest) async throws -> QWDecisionBackendOutput {
        lock.withLock { _lastSequenceCount = request.sequences.count }
        return try handler(request)
    }
}

final class StubEmbeddingDecisionBackend: QWDecisionExecutionBackend, QWEmbeddingExecutionBackend, @unchecked Sendable {
    let decisionConfig: QWDecisionModelConfig
    let maxContextLength: Int
    let embeddingDimension: Int
    private let evalHandler: @Sendable (QWDecisionBackendBatchRequest) throws -> QWDecisionBackendOutput
    private let embedHandler: @Sendable ([[Int]], QWDecisionModelConfig.PoolingKind, Bool, Int?) throws -> ([[Float]], Int, Double)

    init(
        decisionConfig: QWDecisionModelConfig,
        maxContextLength: Int = 4096,
        embeddingDimension: Int = 4,
        onEvaluate: @escaping @Sendable (QWDecisionBackendBatchRequest) throws -> QWDecisionBackendOutput,
        onEmbed: @escaping @Sendable ([[Int]], QWDecisionModelConfig.PoolingKind, Bool, Int?) throws -> ([[Float]], Int, Double)
    ) {
        self.decisionConfig = decisionConfig
        self.maxContextLength = maxContextLength
        self.embeddingDimension = embeddingDimension
        self.evalHandler = onEvaluate
        self.embedHandler = onEmbed
    }

    func evaluate(_ request: QWDecisionBackendBatchRequest) async throws -> QWDecisionBackendOutput {
        try evalHandler(request)
    }

    func embedBatch(
        tokenBatches: [[Int]],
        pooling: QWDecisionModelConfig.PoolingKind,
        normalize: Bool,
        truncateDimensions: Int?
    ) async throws -> (embeddings: [[Float]], promptTokens: Int, latencyMs: Double) {
        try embedHandler(tokenBatches, pooling, normalize, truncateDimensions)
    }
}
