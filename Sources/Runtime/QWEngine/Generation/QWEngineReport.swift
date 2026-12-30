// QWEngineReport.swift — What an engine says about itself.
//
// A consumer prints these numbers without knowing which engine it got.
// The engine composes its own lines: the frame belongs to the
// consumer, the story belongs to the engine.

import Foundation
import QWCore

/// What the prefix cache did for one turn. Absent when no cache
/// answered: a cache that was never asked is not a cache of zero.
public struct QWCacheAnswer: Sendable, Equatable {
    /// Whether the cache served the prompt.
    public var hit: Bool
    /// How many tokens the cache reused.
    public var matchedTokens: Int
    /// How many tokens the prompt had.
    public var totalTokens: Int
    /// The tier that served the prompt, when it names one.
    public var tier: String?

    public init(hit: Bool, matchedTokens: Int, totalTokens: Int, tier: String? = nil) {
        self.hit = hit
        self.matchedTokens = matchedTokens
        self.totalTokens = totalTokens
        self.tier = tier
    }
}

/// Monotonic wall-clock breakdown of one engine load cycle.
public struct QWLoadTimingBreakdown: Sendable, Equatable {
    public var totalSeconds: Double
    public var assetsAndPackSeconds: Double
    public var weightLoadSeconds: Double
    public var kvAndScratchInitSeconds: Double
    public var drafterInitSeconds: Double
    public var psoPrewarmSeconds: Double
    public var psoCompiledCount: Int
    public var psoCachedCount: Int
    public var postFreezeMissCount: Int
    public var postFreezeMissedKeys: [String]
    public var residencySeconds: Double

    public init(
        totalSeconds: Double,
        assetsAndPackSeconds: Double,
        weightLoadSeconds: Double,
        kvAndScratchInitSeconds: Double,
        drafterInitSeconds: Double,
        psoPrewarmSeconds: Double,
        psoCompiledCount: Int,
        psoCachedCount: Int,
        postFreezeMissCount: Int,
        postFreezeMissedKeys: [String] = [],
        residencySeconds: Double
    ) {
        self.totalSeconds = totalSeconds
        self.assetsAndPackSeconds = assetsAndPackSeconds
        self.weightLoadSeconds = weightLoadSeconds
        self.kvAndScratchInitSeconds = kvAndScratchInitSeconds
        self.drafterInitSeconds = drafterInitSeconds
        self.psoPrewarmSeconds = psoPrewarmSeconds
        self.psoCompiledCount = psoCompiledCount
        self.psoCachedCount = psoCachedCount
        self.postFreezeMissCount = postFreezeMissCount
        self.postFreezeMissedKeys = postFreezeMissedKeys
        self.residencySeconds = residencySeconds
    }

    /// Computes elapsed wall-clock seconds between two `ContinuousClock` instants.
    public static func elapsedSeconds(from start: ContinuousClock.Instant, to end: ContinuousClock.Instant) -> Double {
        let d = start.duration(to: end)
        return Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }

    public var summaryLine: String {
        let missDetail = postFreezeMissedKeys.isEmpty
            ? ""
            : " missed=[\(postFreezeMissedKeys.joined(separator: ","))]"
        return String(
            format: "load breakdown: total=%.2fs (pack=%.2fs, weights=%.2fs, scratch=%.2fs, drafter=%.2fs, pso=%.2fs [%d compiled, %d cached, %d post-freeze%@], residency=%.2fs)",
            totalSeconds, assetsAndPackSeconds, weightLoadSeconds,
            kvAndScratchInitSeconds, drafterInitSeconds, psoPrewarmSeconds,
            psoCompiledCount, psoCachedCount, postFreezeMissCount, missDetail, residencySeconds
        )
    }
}

/// What an engine reports about itself. The numbers here are measured;
/// the lines are the engine's own story, composed by the engine.
public struct QWEngineReport: Sendable {
    /// The engine's one-line capacity statement.
    public var capacityLog: String
    /// The bytes the arena reserved.
    public var arenaBytes: Int
    /// The bytes the weights occupy.
    public var weightUsedBytes: Int
    /// The bytes reserved for the weights.
    public var weightReservedBytes: Int
    /// The steady-state allocations the engine has measured in the arena
    /// it keeps its working set in. Absent when the engine does not
    /// measure them: unknown is not zero.
    public var steadyAllocations: Int?
    /// The seconds this process spent creating pipelines. It is the
    /// process's total, not the engine's own: a report cannot claim
    /// more precision than the measurement has.
    public var pipelineSeconds: Double?
    /// Per-phase wall-clock breakdown for the load that built this engine.
    public var loadTiming: QWLoadTimingBreakdown?
    /// The engine's own lines: what only this family has to say.
    public var detailLines: String
    /// The context the engine holds. Absent when the engine does not
    /// report one: the requested context is not the held context.
    public var contextCapacity: Int?
    /// The container the engine holds its weights in, as its own name.
    /// Absent when the engine does not report one: a container that was
    /// guessed from the path is a claim about nothing.
    public var weightFormat: String?
    /// Loaded LM-head container label when distinct from or reported alongside trunk `weightFormat`.
    public var headFormat: String?
    /// Why the size-preserving family was declined, when it was. Absent when
    /// the model's own bytes are the container, and when the engine does not
    /// report one.
    public var weightFormatDeclineReason: String?
    /// Resolved PLE table backing (GPU shared zero-copy vs CPU mmap/pread stream).
    public var pleResidencyNote: String?
    /// Free KV pages reported by the active trunk when backed by a paged KV pool.
    public var freeKVPages: Int?
    /// Physical KV pages allocated for an active verified session when measured.
    public var allocatedKVPages: Int?
    /// Number of active primary Metal steps registered with the turn arbitrator.
    public var activePrimarySteps: Int?
    /// Total queued primary + sidecar waiters registered with the turn arbitrator.
    public var gpuWaiterCount: Int?
    /// Cumulative Metal command-buffer errors observed by this engine instance.
    public var commandBufferErrors: Int?
    /// Effective runtime-resolved MZF-KV mode (e.g. `.zonocone`, `.polarNAX`, `.off`).
    public var resolvedMZFMode: QWMZFMode
    /// Active speculative draft count actually wired on the loaded runtime (`0` when no drafter loaded).
    public var activeSpeculativeDrafts: Int?
    /// Active speculative backend label actually wired on the loaded runtime.
    public var activeSpeculativeBackend: String?

    /// The detail lines, ending with a newline when there are any.
    public var detailText: String {
        guard !detailLines.isEmpty else { return "" }
        return detailLines.hasSuffix("\n") ? detailLines : detailLines + "\n"
    }

    public init(capacityLog: String, arenaBytes: Int, weightUsedBytes: Int,
                weightReservedBytes: Int, steadyAllocations: Int? = nil,
                pipelineSeconds: Double? = nil, loadTiming: QWLoadTimingBreakdown? = nil,
                detailLines: String = "",
                contextCapacity: Int? = nil, weightFormat: String? = nil,
                headFormat: String? = nil,
                weightFormatDeclineReason: String? = nil,
                pleResidencyNote: String? = nil,
                freeKVPages: Int? = nil,
                allocatedKVPages: Int? = nil,
                activePrimarySteps: Int? = nil,
                gpuWaiterCount: Int? = nil,
                commandBufferErrors: Int? = nil,
                resolvedMZFMode: QWMZFMode = .off,
                activeSpeculativeDrafts: Int? = nil,
                activeSpeculativeBackend: String? = nil) {
        self.capacityLog = capacityLog
        self.arenaBytes = arenaBytes
        self.weightUsedBytes = weightUsedBytes
        self.weightReservedBytes = weightReservedBytes
        self.steadyAllocations = steadyAllocations
        self.pipelineSeconds = pipelineSeconds
        self.loadTiming = loadTiming
        self.detailLines = detailLines
        self.contextCapacity = contextCapacity
        self.weightFormat = weightFormat
        self.headFormat = headFormat
        self.weightFormatDeclineReason = weightFormatDeclineReason
        self.pleResidencyNote = pleResidencyNote
        self.freeKVPages = freeKVPages
        self.allocatedKVPages = allocatedKVPages
        self.activePrimarySteps = activePrimarySteps
        self.gpuWaiterCount = gpuWaiterCount
        self.commandBufferErrors = commandBufferErrors
        self.resolvedMZFMode = resolvedMZFMode
        self.activeSpeculativeDrafts = activeSpeculativeDrafts
        self.activeSpeculativeBackend = activeSpeculativeBackend
    }
}
