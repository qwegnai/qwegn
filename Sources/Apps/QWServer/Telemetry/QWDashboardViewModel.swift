// QWDashboardViewModel.swift — One card list for every renderer.
// The cards are computed here, from the telemetry the engine measured and
// the knobs the registry declares. Neither UI computes a card: two
// renderers that disagree are a bug in one of them, and the fix belongs
// here.

import Foundation
import QWCore
import QWEngine

/// A card: one value, where it came from, and how old it is.
public struct QWDashboardCard: Sendable, Codable, Identifiable, Equatable {
    /// The metric's name. It is the id a renderer binds to.
    public let id: String
    /// What the value is called.
    public let title: String
    /// The value as it is shown. Nil means unavailable: the renderer
    /// draws a dash, and the reason says why there is no number.
    public let value: String?
    /// The unit the value is in, when it has one.
    public let unit: String?
    /// The reading behind the value, in the card's unit. A renderer draws
    /// a bar from this; the value is what the reader sees.
    public let number: Double?
    /// How the reading was obtained.
    public let provenance: QWTelemetryProvenance
    /// When the reading was taken.
    public let sampledAt: Date?
    /// How old the reading is, in seconds.
    public let age: TimeInterval?
    /// Whether the reading is too old to describe the present.
    public let isStale: Bool
    /// Why there is no value, when there is none.
    public let reason: String?
    /// The readings behind the card. A nil is a gap, never a zero.
    public let series: [Double?]

    public init(id: String, title: String, value: String?, unit: String?, number: Double? = nil,
                provenance: QWTelemetryProvenance, sampledAt: Date?, age: TimeInterval?,
                isStale: Bool, reason: String?, series: [Double?]) {
        self.id = id
        self.title = title
        self.value = value
        self.unit = unit
        self.number = number
        self.provenance = provenance
        self.sampledAt = sampledAt
        self.age = age
        self.isStale = isStale
        self.reason = reason
        self.series = series
    }
}

/// The facts that describe the machine and the resident model.
/// They are configuration, not measurements: they say what the engine
/// is, not how it is doing. A fact nobody reported is absent.
public struct QWDashboardFacts: Sendable, Codable, Equatable {
    /// The head storage of the resident model. Absent when no model is
    /// resident: a quantization that describes nothing is a claim about
    /// nothing.
    public let quantization: String?
    /// The host's logical cores. The engine's own thread count is not
    /// published, so this is not called "threads".
    public let hostLogicalCores: Int?
    /// The GDN prefill mode the engine runs with.
    public let gdnPrefillMode: String?
    /// The GPU's name, as the device reports it.
    public let gpuName: String?
    /// The Metal family the device supports.
    public let metalFamily: String?
    /// Total unified memory reported by the host, in GiB.
    public let physicalMemoryGB: Double?
    /// Active Latent Sparse Attention mode reported by engine config.
    public let lsaMode: String?
    /// Mounted codebase memory pack summary, when active.
    public let mountedMemoryPack: String?
    /// Mounted codebase memory pack root directory path, when active.
    public let mountedMemoryPackRoot: String?
    /// Number of indexed files in the mounted codebase memory pack, when active.
    public let mountedMemoryPackFiles: Int?
    /// Resident Cortex token count in the mounted codebase memory pack, when active.
    public let mountedMemoryPackTokens: Int?
    /// Live modified/deleted file delta count since `.qwcache` snapshot, when active.
    public let mountedMemoryPackDelta: Int?
    /// Enforced KV mode of the mounted codebase memory pack (`q4`, `q8`, `f16`), when active.
    public let mountedMemoryPackKV: String?
    /// Configured AppleSMC cooling policy (`auto`, `proactive`, `max`).
    public let coolingPolicy: String?
    /// Active fan control status reported by `QWFanController`.
    public let fanControlStatus: String?
    /// True when the co-resident System-1 decision sidecar is loaded.
    public let decisionSidecarLoaded: Bool?
    /// Resident decision sidecar model name, when loaded.
    public let decisionSidecarModel: String?
    /// Decision sidecar execution backend (`metal4` / `coreai_ane`), when loaded.
    public let decisionSidecarBackend: String?
    /// Decision sidecar compute unit (`metal` / `ane` / `auto`), when loaded.
    public let decisionSidecarComputeUnit: String?
    /// Estimated UMA footprint in bytes for the loaded decision sidecar.
    public let decisionSidecarBytes: UInt64?
    /// Cumulative decision requests evaluated by the active sidecar.
    public let decisionSidecarTotalRequests: Int?
    /// Mean decision evaluation latency in milliseconds, when measured.
    public let decisionSidecarMeanLatencyMs: Double?
    /// Whether the loaded decision sidecar has its vision tower active.
    public let decisionSidecarVision: Bool?
    /// Decision model architecture family (`causal_verbalizer`, `pooled_classifier`, `encoder_pointer`, etc.).
    public let decisionSidecarArchetype: String?
    /// Cumulative prompt tokens evaluated by the loaded decision sidecar.
    public let decisionSidecarPromptTokens: Int?
    /// Effective input context budget of the loaded decision sidecar, in tokens.
    public let decisionSidecarMaxContext: Int?
    /// Supported decision kinds advertised by the loaded decision sidecar.
    public let decisionSidecarSupportedKinds: [String]?
    /// True when the loaded decision sidecar supports multi-question packed inference.
    public let decisionSidecarSupportsPacked: Bool?
    /// Decision sidecar lifecycle status (`unloaded`, `loading`, `loaded`, `failed`).
    public let decisionSidecarStatus: String?
    /// Decision sidecar failure detail when `decisionSidecarStatus == "failed"`.
    public let decisionSidecarFailureDetail: String?
    /// Canonical model name of the server's configured decision sidecar pack, when set.
    public let decisionSidecarConfiguredModel: String?
    /// Real decision State-KV cache hit count for packed shared-state models.
    public let decisionStateCacheHits: Int?
    /// Real decision State-KV cache lookup count (`hits + misses`) for packed shared-state models.
    public let decisionStateCacheLookups: Int?
    /// Active entries resident in the decision State-KV cache.
    public let decisionStateCacheEntries: Int?
    /// Current RAM bytes used by the decision State-KV cache.
    public let decisionStateCacheBytes: Int?
    /// Configured RAM budget ceiling for the decision State-KV cache.
    public let decisionStateCacheBudgetBytes: Int?
    /// Count of Auto reasoning-effort routing decisions served by the sidecar.
    public let decisionBicameralAutoRoutes: Int?
    /// Count of post-flight or on-demand grounding audits executed.
    public let decisionBicameralAudits: Int?
    /// Count of grounding audits that flagged unsupported/contradicted claims or canary hits.
    public let decisionBicameralAuditsFlagged: Int?
    /// Count of semantic Tool-Call Firewall evaluations executed.
    public let decisionBicameralToolChecks: Int?
    /// Count of tool calls blocked by the semantic Tool-Call Firewall.
    public let decisionBicameralToolBlocks: Int?
    /// Cumulative tool schemas pruned across Turn-1 / session-sticky requests.
    public let decisionBicameralToolsPruned: Int?

    public init(quantization: String? = nil, hostLogicalCores: Int? = nil,
                gdnPrefillMode: String? = nil, gpuName: String? = nil,
                metalFamily: String? = nil, physicalMemoryGB: Double? = nil,
                lsaMode: String? = nil, mountedMemoryPack: String? = nil,
                mountedMemoryPackRoot: String? = nil,
                mountedMemoryPackFiles: Int? = nil,
                mountedMemoryPackTokens: Int? = nil,
                mountedMemoryPackDelta: Int? = nil,
                mountedMemoryPackKV: String? = nil,
                coolingPolicy: String? = nil,
                fanControlStatus: String? = nil,
                decisionSidecarLoaded: Bool? = nil,
                decisionSidecarModel: String? = nil,
                decisionSidecarBackend: String? = nil,
                decisionSidecarComputeUnit: String? = nil,
                decisionSidecarBytes: UInt64? = nil,
                decisionSidecarTotalRequests: Int? = nil,
                decisionSidecarMeanLatencyMs: Double? = nil,
                decisionSidecarVision: Bool? = nil,
                decisionSidecarArchetype: String? = nil,
                decisionSidecarPromptTokens: Int? = nil,
                decisionSidecarMaxContext: Int? = nil,
                decisionSidecarSupportedKinds: [String]? = nil,
                decisionSidecarSupportsPacked: Bool? = nil,
                decisionSidecarStatus: String? = nil,
                decisionSidecarFailureDetail: String? = nil,
                decisionSidecarConfiguredModel: String? = nil,
                decisionStateCacheHits: Int? = nil,
                decisionStateCacheLookups: Int? = nil,
                decisionStateCacheEntries: Int? = nil,
                decisionStateCacheBytes: Int? = nil,
                decisionStateCacheBudgetBytes: Int? = nil,
                decisionBicameralAutoRoutes: Int? = nil,
                decisionBicameralAudits: Int? = nil,
                decisionBicameralAuditsFlagged: Int? = nil,
                decisionBicameralToolChecks: Int? = nil,
                decisionBicameralToolBlocks: Int? = nil,
                decisionBicameralToolsPruned: Int? = nil) {
        self.quantization = quantization
        self.hostLogicalCores = hostLogicalCores
        self.gdnPrefillMode = gdnPrefillMode
        self.gpuName = gpuName
        self.metalFamily = metalFamily
        self.physicalMemoryGB = physicalMemoryGB
        self.lsaMode = lsaMode
        self.mountedMemoryPack = mountedMemoryPack
        self.mountedMemoryPackRoot = mountedMemoryPackRoot
        self.mountedMemoryPackFiles = mountedMemoryPackFiles
        self.mountedMemoryPackTokens = mountedMemoryPackTokens
        self.mountedMemoryPackDelta = mountedMemoryPackDelta
        self.mountedMemoryPackKV = mountedMemoryPackKV
        self.coolingPolicy = coolingPolicy
        self.fanControlStatus = fanControlStatus
        self.decisionSidecarLoaded = decisionSidecarLoaded
        self.decisionSidecarModel = decisionSidecarModel
        self.decisionSidecarBackend = decisionSidecarBackend
        self.decisionSidecarComputeUnit = decisionSidecarComputeUnit
        self.decisionSidecarBytes = decisionSidecarBytes
        self.decisionSidecarTotalRequests = decisionSidecarTotalRequests
        self.decisionSidecarMeanLatencyMs = decisionSidecarMeanLatencyMs
        self.decisionSidecarVision = decisionSidecarVision
        self.decisionSidecarArchetype = decisionSidecarArchetype
        self.decisionSidecarPromptTokens = decisionSidecarPromptTokens
        self.decisionSidecarMaxContext = decisionSidecarMaxContext
        self.decisionSidecarSupportedKinds = decisionSidecarSupportedKinds
        self.decisionSidecarSupportsPacked = decisionSidecarSupportsPacked
        self.decisionSidecarStatus = decisionSidecarStatus
        self.decisionSidecarFailureDetail = decisionSidecarFailureDetail
        self.decisionSidecarConfiguredModel = decisionSidecarConfiguredModel
        self.decisionStateCacheHits = decisionStateCacheHits
        self.decisionStateCacheLookups = decisionStateCacheLookups
        self.decisionStateCacheEntries = decisionStateCacheEntries
        self.decisionStateCacheBytes = decisionStateCacheBytes
        self.decisionStateCacheBudgetBytes = decisionStateCacheBudgetBytes
        self.decisionBicameralAutoRoutes = decisionBicameralAutoRoutes
        self.decisionBicameralAudits = decisionBicameralAudits
        self.decisionBicameralAuditsFlagged = decisionBicameralAuditsFlagged
        self.decisionBicameralToolChecks = decisionBicameralToolChecks
        self.decisionBicameralToolBlocks = decisionBicameralToolBlocks
        self.decisionBicameralToolsPruned = decisionBicameralToolsPruned
    }
}

/// An action the loaded model can actually perform. A renderer that
/// cannot perform an action must not draw it.
public struct QWDashboardAction: Sendable, Codable, Identifiable, Equatable {
    /// The action's name. It is the id a renderer binds to.
    public let id: String
    /// What the action is called.
    public let title: String
    /// The knob the action sets, when it sets one.
    public let knobId: String?
    /// Whether the action can be taken right now.
    public let isEnabled: Bool
    /// Why it cannot, when it cannot.
    public let reason: String?

    public init(id: String, title: String, knobId: String?, isEnabled: Bool, reason: String?) {
        self.id = id
        self.title = title
        self.knobId = knobId
        self.isEnabled = isEnabled
        self.reason = reason
    }
}

/// The dashboard, as data. Both renderers draw this and nothing else.
public struct QWDashboardViewModel: Sendable, Codable, Equatable {
    /// The shape of this payload. A renderer that does not understand the
    /// version says so rather than drawing the wrong thing.
    public static let currentSchemaVersion = 1

    public let schemaVersion: Int
    /// When the cards were computed.
    public let sampledAt: Date
    /// What the engine is doing.
    public let lifecycle: QWEngineLifecycleInfo
    /// The model the cards describe. Nil when no model is resident: the
    /// dashboard must not name a model that is not there.
    public let modelId: String?
    /// What the loaded model can do, by name. A renderer uses it to hide
    /// what the model cannot honour.
    public let capabilities: [String]
    /// What the engine is doing right now. A renderer that shows the
    /// engine at work needs this; it is the engine's own phase, not a
    /// guess from a counter. Absent when the server did not say.
    public let generation: QWEngineTelemetryRegistry.EngineInferencePhase?
    /// What the machine and the resident model are. Absent when the
    /// server could not say.
    public let facts: QWDashboardFacts?
    /// The card list, in the order they are drawn.
    public let cards: [QWDashboardCard]
    /// The actions this model can perform.
    public let actions: [QWDashboardAction]
    /// The knob values, by knob id.
    public let knobs: [String: QWKnobValue]
    /// Where each knob's value came from, by knob id.
    public let knobSources: [String: String]
    /// The requests the server recorded, newest last. A renderer shows what
    /// the server measured; it keeps no list of its own. Nil when the server
    /// published no requests: an older dashboard still decodes.
    public let requests: [QWRequestRecord]?

    public init(schemaVersion: Int = QWDashboardViewModel.currentSchemaVersion,
                sampledAt: Date, lifecycle: QWEngineLifecycleInfo, modelId: String?,
                capabilities: [String] = [],
                generation: QWEngineTelemetryRegistry.EngineInferencePhase? = .idle,
                facts: QWDashboardFacts? = nil,
                cards: [QWDashboardCard], actions: [QWDashboardAction],
                knobs: [String: QWKnobValue], knobSources: [String: String],
                requests: [QWRequestRecord]? = nil) {
        self.schemaVersion = schemaVersion
        self.sampledAt = sampledAt
        self.lifecycle = lifecycle
        self.modelId = modelId
        self.capabilities = capabilities
        self.generation = generation
        self.facts = facts
        self.cards = cards
        self.actions = actions
        self.knobs = knobs
        self.knobSources = knobSources
        self.requests = requests
    }
}
