// QWDecisionSidecarState.swift — Decision sidecar status DTOs, bicameral counters, and lock-safe snapshot box.

import Foundation
import QWCore
import QWDecision

/// Real session counters for M6 bicameral decision operations on the active sidecar.
public struct QWBicameralCounters: Codable, Sendable, Equatable {
    public let autoRoutes: Int
    public let audits: Int
    public let auditsFlagged: Int
    public let toolChecks: Int
    public let toolBlocks: Int
    public let toolsPruned: Int

    enum CodingKeys: String, CodingKey {
        case autoRoutes = "auto_routes"
        case audits
        case auditsFlagged = "audits_flagged"
        case toolChecks = "tool_checks"
        case toolBlocks = "tool_blocks"
        case toolsPruned = "tools_pruned"
    }

    public init(
        autoRoutes: Int = 0,
        audits: Int = 0,
        auditsFlagged: Int = 0,
        toolChecks: Int = 0,
        toolBlocks: Int = 0,
        toolsPruned: Int = 0
    ) {
        self.autoRoutes = autoRoutes
        self.audits = audits
        self.auditsFlagged = auditsFlagged
        self.toolChecks = toolChecks
        self.toolBlocks = toolBlocks
        self.toolsPruned = toolsPruned
    }
}

/// Public snapshot describing the resident or unloaded System-1 decision sidecar slot.
public struct QWDecisionSidecarStatus: Codable, Sendable, Equatable {
    public let status: String
    public let loaded: Bool
    public let modelName: String?
    public let packPath: String?
    public let backendKind: String?
    public let computeUnit: String?
    public let maxContextLength: Int?
    public let estimatedBytes: UInt64?
    public let totalRequests: Int
    public let meanLatencyMs: Double?
    public let lastLatencyMs: Double?
    public let supportedKinds: [String]
    public let allowedLabels: [String]?
    public let failureDetail: String?
    public let visionEnabled: Bool?
    public let archetype: String?
    public let totalPromptTokens: Int
    public let capabilities: QWDecisionCapabilities?
    public let stateCache: QWDecisionStateCacheStats?
    public let bicameral: QWBicameralCounters?

    enum CodingKeys: String, CodingKey {
        case status, loaded
        case modelName = "model_name"
        case packPath = "pack_path"
        case backendKind = "backend_kind"
        case computeUnit = "compute_unit"
        case maxContextLength = "max_context_length"
        case estimatedBytes = "estimated_bytes"
        case totalRequests = "total_requests"
        case meanLatencyMs = "mean_latency_ms"
        case lastLatencyMs = "last_latency_ms"
        case supportedKinds = "supported_kinds"
        case allowedLabels = "allowed_labels"
        case failureDetail = "failure_detail"
        case visionEnabled = "vision_enabled"
        case archetype
        case totalPromptTokens = "total_prompt_tokens"
        case capabilities
        case stateCache = "state_cache"
        case bicameral
    }

    public init(
        status: String = "unloaded",
        loaded: Bool = false,
        modelName: String? = nil,
        packPath: String? = nil,
        backendKind: String? = nil,
        computeUnit: String? = nil,
        maxContextLength: Int? = nil,
        estimatedBytes: UInt64? = nil,
        totalRequests: Int = 0,
        meanLatencyMs: Double? = nil,
        lastLatencyMs: Double? = nil,
        supportedKinds: [String] = [],
        allowedLabels: [String]? = nil,
        failureDetail: String? = nil,
        visionEnabled: Bool? = nil,
        archetype: String? = nil,
        totalPromptTokens: Int = 0,
        capabilities: QWDecisionCapabilities? = nil,
        stateCache: QWDecisionStateCacheStats? = nil,
        bicameral: QWBicameralCounters? = nil
    ) {
        self.status = status
        self.loaded = loaded
        self.modelName = modelName
        self.packPath = packPath
        self.backendKind = backendKind
        self.computeUnit = computeUnit
        self.maxContextLength = maxContextLength
        self.estimatedBytes = estimatedBytes
        self.totalRequests = totalRequests
        self.meanLatencyMs = meanLatencyMs
        self.lastLatencyMs = lastLatencyMs
        self.supportedKinds = supportedKinds
        self.allowedLabels = allowedLabels
        self.failureDetail = failureDetail
        self.visionEnabled = visionEnabled
        self.archetype = archetype
        self.totalPromptTokens = totalPromptTokens
        self.capabilities = capabilities
        self.stateCache = stateCache
        self.bicameral = bicameral
    }
}

/// Loaded decision runner paired with provenance metadata.
public struct QWLoadedDecisionSidecar: Sendable {
    public let runner: QWDecisionRunner
    public let modelName: String
    public let packPath: String
    public let backendKind: String
    public let computeUnit: String
    public let estimatedBytes: UInt64
    public let supportedKinds: [String]
    public let allowedLabels: [String]?
    public let visionEnabled: Bool?
    public let archetype: String?

    public init(
        runner: QWDecisionRunner,
        modelName: String,
        packPath: String,
        backendKind: String,
        computeUnit: String,
        estimatedBytes: UInt64,
        supportedKinds: [String]? = nil,
        allowedLabels: [String]? = nil,
        visionEnabled: Bool? = nil,
        archetype: String? = nil
    ) {
        self.runner = runner
        self.modelName = modelName
        self.packPath = packPath
        self.backendKind = backendKind
        self.computeUnit = computeUnit
        self.estimatedBytes = estimatedBytes
        self.supportedKinds = supportedKinds ?? runner.backend.capabilities.supportedKinds
        self.allowedLabels = allowedLabels
        self.visionEnabled = visionEnabled
        self.archetype = archetype
    }
}

/// Decision execution result plus which slot/model served it.
public struct QWDecisionExecutionEnvelope: Sendable, Equatable {
    public let response: QWDecisionResponse
    public let modelName: String
    public let backendKind: String

    public init(response: QWDecisionResponse, modelName: String, backendKind: String) {
        self.response = response
        self.modelName = modelName
        self.backendKind = backendKind
    }
}

/// Thread-safe snapshot box for nonisolated `/v1/decisions/status` and UI polling.
final class QWDecisionSidecarStatusBox: @unchecked Sendable {
    private let lock = NSLock()
    private var snapshot = QWDecisionSidecarStatus()
    private var cumulativeLatencyMs: Double = 0
    private var stateCacheProvider: (@Sendable () -> QWDecisionStateCacheStats?)?
    private var autoRoutes: Int = 0
    private var audits: Int = 0
    private var auditsFlagged: Int = 0
    private var toolChecks: Int = 0
    private var toolBlocks: Int = 0
    private var toolsPruned: Int = 0

    func get() -> QWDecisionSidecarStatus {
        let (base, provider, counters) = lock.withLock {
            (
                snapshot,
                stateCacheProvider,
                QWBicameralCounters(
                    autoRoutes: autoRoutes,
                    audits: audits,
                    auditsFlagged: auditsFlagged,
                    toolChecks: toolChecks,
                    toolBlocks: toolBlocks,
                    toolsPruned: toolsPruned
                )
            )
        }
        guard base.loaded else { return base }
        return QWDecisionSidecarStatus(
            status: base.status, loaded: true, modelName: base.modelName, packPath: base.packPath,
            backendKind: base.backendKind, computeUnit: base.computeUnit,
            maxContextLength: base.maxContextLength, estimatedBytes: base.estimatedBytes,
            totalRequests: base.totalRequests, meanLatencyMs: base.meanLatencyMs,
            lastLatencyMs: base.lastLatencyMs, supportedKinds: base.supportedKinds,
            allowedLabels: base.allowedLabels, failureDetail: base.failureDetail,
            visionEnabled: base.visionEnabled, archetype: base.archetype,
            totalPromptTokens: base.totalPromptTokens, capabilities: base.capabilities,
            stateCache: provider?(),
            bicameral: counters
        )
    }

    func isLoaded() -> Bool {
        lock.withLock { snapshot.loaded }
    }

    func setLoading(modelName: String, packPath: String, computeUnit: String) {
        lock.withLock {
            snapshot = QWDecisionSidecarStatus(
                status: "loading",
                loaded: false,
                modelName: modelName,
                packPath: packPath,
                computeUnit: computeUnit
            )
            cumulativeLatencyMs = 0
            stateCacheProvider = nil
            resetCountersLocked()
        }
    }

    func setLoaded(_ sidecar: QWLoadedDecisionSidecar) {
        let runner = sidecar.runner
        lock.withLock {
            let resolvedArchetype = sidecar.archetype
                ?? QWModelCatalog.describeDecisionArchetype(
                    runner.backend.decisionConfig,
                    isCoreAI: sidecar.backendKind.hasPrefix("coreai")
                )
            snapshot = QWDecisionSidecarStatus(
                status: "loaded",
                loaded: true,
                modelName: sidecar.modelName,
                packPath: sidecar.packPath,
                backendKind: sidecar.backendKind,
                computeUnit: sidecar.computeUnit,
                maxContextLength: runner.backend.maxContextLength,
                estimatedBytes: sidecar.estimatedBytes,
                totalRequests: 0,
                meanLatencyMs: nil,
                lastLatencyMs: nil,
                supportedKinds: sidecar.supportedKinds,
                allowedLabels: sidecar.allowedLabels,
                failureDetail: nil,
                visionEnabled: sidecar.visionEnabled,
                archetype: resolvedArchetype,
                totalPromptTokens: 0,
                capabilities: runner.backend.capabilities
            )
            cumulativeLatencyMs = 0
            stateCacheProvider = { [weak runner] in runner?.stateCacheStats }
            resetCountersLocked()
        }
    }

    func setFailed(_ message: String, modelName: String?, packPath: String?) {
        lock.withLock {
            snapshot = QWDecisionSidecarStatus(
                status: "failed",
                loaded: false,
                modelName: modelName,
                packPath: packPath,
                failureDetail: message
            )
            stateCacheProvider = nil
        }
    }

    func setUnloaded() {
        lock.withLock {
            snapshot = QWDecisionSidecarStatus()
            cumulativeLatencyMs = 0
            stateCacheProvider = nil
            resetCountersLocked()
        }
    }

    func recordBicameralAutoRoute() { lock.withLock { autoRoutes += 1 } }
    func recordBicameralAudit(flagged: Bool) {
        lock.withLock {
            audits += 1
            if flagged { auditsFlagged += 1 }
        }
    }
    func recordBicameralToolCheck(blocked: Bool) {
        lock.withLock {
            toolChecks += 1
            if blocked { toolBlocks += 1 }
        }
    }
    func recordBicameralToolsPruned(_ count: Int) {
        guard count > 0 else { return }
        lock.withLock { toolsPruned += count }
    }

    private func resetCountersLocked() {
        autoRoutes = 0
        audits = 0
        auditsFlagged = 0
        toolChecks = 0
        toolBlocks = 0
        toolsPruned = 0
    }

    func recordSuccess(latencyMs: Double, promptTokens: Int = 0) {
        lock.withLock {
            guard snapshot.loaded else { return }
            let count = snapshot.totalRequests + 1
            cumulativeLatencyMs += max(0, latencyMs)
            let mean = (cumulativeLatencyMs / Double(count) * 100.0).rounded() / 100.0
            let roundedLast = (max(0, latencyMs) * 100.0).rounded() / 100.0
            snapshot = QWDecisionSidecarStatus(
                status: snapshot.status,
                loaded: true,
                modelName: snapshot.modelName,
                packPath: snapshot.packPath,
                backendKind: snapshot.backendKind,
                computeUnit: snapshot.computeUnit,
                maxContextLength: snapshot.maxContextLength,
                estimatedBytes: snapshot.estimatedBytes,
                totalRequests: count,
                meanLatencyMs: mean,
                lastLatencyMs: roundedLast,
                supportedKinds: snapshot.supportedKinds,
                allowedLabels: snapshot.allowedLabels,
                failureDetail: nil,
                visionEnabled: snapshot.visionEnabled,
                archetype: snapshot.archetype,
                totalPromptTokens: snapshot.totalPromptTokens + max(0, promptTokens),
                capabilities: snapshot.capabilities
            )
        }
    }
}
