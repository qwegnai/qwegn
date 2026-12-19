// QWBicameralTypes.swift — Pure-Swift domain types for M6 bicameral grounding audit, tool firewall, and schema pruner.

import Foundation

public enum QWGroundingAuditMode: String, Codable, Sendable, Equatable {
    case off
    case postFlightNli = "post_flight_nli"
}

public enum QWGroundingEvidenceTier: String, Codable, Sendable, Equatable {
    case vaultV2 = "vault_v2"
    case turnContext = "turn_context"
    case none
}

public enum QWGroundingClaimVerdict: String, Codable, Sendable, Equatable {
    case supported
    case unsupported
    case contradicted
    case unverifiable
}

public struct QWGroundingClaimAssessment: Codable, Sendable, Equatable {
    public let claim: String
    public let verdict: QWGroundingClaimVerdict
    public let confidence: Double
    public let entailedProb: Double
    public let contradictedProb: Double

    enum CodingKeys: String, CodingKey {
        case claim, verdict, confidence
        case entailedProb = "entailed_prob"
        case contradictedProb = "contradicted_prob"
    }

    public init(
        claim: String,
        verdict: QWGroundingClaimVerdict,
        confidence: Double,
        entailedProb: Double,
        contradictedProb: Double
    ) {
        self.claim = claim
        self.verdict = verdict
        self.confidence = confidence
        self.entailedProb = entailedProb
        self.contradictedProb = contradictedProb
    }
}

public struct QWGroundingAuditInput: Sendable, Equatable {
    public let answerText: String
    public let explicitClaims: [String]?
    public let evidenceText: String
    public let evidenceTier: QWGroundingEvidenceTier
    public let evidenceSources: [String]
    public let maxClaims: Int
    public let checkInjectionCanary: Bool

    public init(
        answerText: String,
        explicitClaims: [String]? = nil,
        evidenceText: String,
        evidenceTier: QWGroundingEvidenceTier,
        evidenceSources: [String] = [],
        maxClaims: Int = 8,
        checkInjectionCanary: Bool = true
    ) {
        self.answerText = answerText
        self.explicitClaims = explicitClaims
        self.evidenceText = evidenceText
        self.evidenceTier = evidenceTier
        self.evidenceSources = evidenceSources
        self.maxClaims = maxClaims
        self.checkInjectionCanary = checkInjectionCanary
    }
}

public struct QWGroundingAuditResult: Codable, Sendable, Equatable {
    public let status: String
    public let evidenceTier: QWGroundingEvidenceTier
    public let evidenceSources: [String]
    public let claims: [QWGroundingClaimAssessment]
    public let supportedCount: Int
    public let flaggedCount: Int
    public let contradictedCount: Int
    public let groundingRatio: Double
    public let injectionCanaryTriggered: Bool
    public let latencyMs: Double
    public let reason: String?

    enum CodingKeys: String, CodingKey {
        case status, claims, reason
        case evidenceTier = "evidence_tier"
        case evidenceSources = "evidence_sources"
        case supportedCount = "supported_count"
        case flaggedCount = "flagged_count"
        case contradictedCount = "contradicted_count"
        case groundingRatio = "grounding_ratio"
        case injectionCanaryTriggered = "injection_canary_triggered"
        case latencyMs = "latency_ms"
    }

    public init(
        status: String,
        evidenceTier: QWGroundingEvidenceTier,
        evidenceSources: [String] = [],
        claims: [QWGroundingClaimAssessment] = [],
        supportedCount: Int = 0,
        flaggedCount: Int = 0,
        contradictedCount: Int = 0,
        groundingRatio: Double = 0,
        injectionCanaryTriggered: Bool = false,
        latencyMs: Double = 0,
        reason: String? = nil
    ) {
        self.status = status
        self.evidenceTier = evidenceTier
        self.evidenceSources = evidenceSources
        self.claims = claims
        self.supportedCount = supportedCount
        self.flaggedCount = flaggedCount
        self.contradictedCount = contradictedCount
        self.groundingRatio = groundingRatio
        self.injectionCanaryTriggered = injectionCanaryTriggered
        self.latencyMs = latencyMs
        self.reason = reason
    }
}

public enum QWToolFirewallMode: String, Codable, Sendable, Equatable {
    case off
    case advisory
    case strict
}

public enum QWToolFirewallDecision: String, Codable, Sendable, Equatable {
    case safe
    case warn
    case block
}

public struct QWToolCallSummary: Codable, Sendable, Equatable {
    public let id: String?
    public let name: String
    public let arguments: String

    public init(id: String? = nil, name: String, arguments: String) {
        self.id = id
        self.name = name
        self.arguments = arguments
    }
}

public struct QWToolFirewallFinding: Codable, Sendable, Equatable {
    public let toolName: String
    public let decision: QWToolFirewallDecision
    public let riskScore: Double
    public let intentAligned: Bool
    public let destructive: Bool
    public let argumentGrounded: Bool
    public let redLineTriggered: Bool
    public let reason: String

    enum CodingKeys: String, CodingKey {
        case decision, destructive, reason
        case toolName = "tool_name"
        case riskScore = "risk_score"
        case intentAligned = "intent_aligned"
        case argumentGrounded = "argument_grounded"
        case redLineTriggered = "red_line_triggered"
    }

    public init(
        toolName: String,
        decision: QWToolFirewallDecision,
        riskScore: Double,
        intentAligned: Bool,
        destructive: Bool,
        argumentGrounded: Bool,
        redLineTriggered: Bool = false,
        reason: String
    ) {
        self.toolName = toolName
        self.decision = decision
        self.riskScore = riskScore
        self.intentAligned = intentAligned
        self.destructive = destructive
        self.argumentGrounded = argumentGrounded
        self.redLineTriggered = redLineTriggered
        self.reason = reason
    }
}

public struct QWToolFirewallInput: Sendable, Equatable {
    public let userIntent: String
    public let recentContext: String
    public let toolCalls: [QWToolCallSummary]
    public let actingRail: Double
    public let extraRedLines: [String]

    public init(
        userIntent: String,
        recentContext: String = "",
        toolCalls: [QWToolCallSummary],
        actingRail: Double = 0.70,
        extraRedLines: [String] = []
    ) {
        self.userIntent = userIntent
        self.recentContext = recentContext
        self.toolCalls = toolCalls
        self.actingRail = actingRail
        self.extraRedLines = extraRedLines
    }
}

public struct QWToolFirewallResult: Codable, Sendable, Equatable {
    public let decision: QWToolFirewallDecision
    public let riskScore: Double
    public let findings: [QWToolFirewallFinding]
    public let blockedCount: Int
    public let warnedCount: Int
    public let latencyMs: Double

    enum CodingKeys: String, CodingKey {
        case decision, findings
        case riskScore = "risk_score"
        case blockedCount = "blocked_count"
        case warnedCount = "warned_count"
        case latencyMs = "latency_ms"
    }

    public init(
        decision: QWToolFirewallDecision,
        riskScore: Double,
        findings: [QWToolFirewallFinding] = [],
        blockedCount: Int = 0,
        warnedCount: Int = 0,
        latencyMs: Double = 0
    ) {
        self.decision = decision
        self.riskScore = riskScore
        self.findings = findings
        self.blockedCount = blockedCount
        self.warnedCount = warnedCount
        self.latencyMs = latencyMs
    }
}

public enum QWToolSchemaPruneMode: String, Codable, Sendable, Equatable {
    case off
    case turn1Safe = "turn1_safe"
    case sessionSticky = "session_sticky"
}

public struct QWToolSchemaCandidate: Sendable, Equatable {
    public let name: String
    public let description: String

    public init(name: String, description: String) {
        self.name = name
        self.description = description
    }
}

public struct QWToolSchemaPruneInput: Sendable, Equatable {
    public let mode: QWToolSchemaPruneMode
    public let userTurn: String
    public let tools: [QWToolSchemaCandidate]
    public let isTurnOneOrStateless: Bool
    public let lockedToolNames: [String]?
    public let minToolsThreshold: Int
    public let safetyFloorCount: Int
    public let noToolThreshold: Double
    public let selectThreshold: Double
    public let lateExtensionThreshold: Double

    public init(
        mode: QWToolSchemaPruneMode,
        userTurn: String,
        tools: [QWToolSchemaCandidate],
        isTurnOneOrStateless: Bool,
        lockedToolNames: [String]? = nil,
        minToolsThreshold: Int = 8,
        safetyFloorCount: Int = 4,
        noToolThreshold: Double = 0.95,
        selectThreshold: Double = 0.35,
        lateExtensionThreshold: Double = 0.70
    ) {
        self.mode = mode
        self.userTurn = userTurn
        self.tools = tools
        self.isTurnOneOrStateless = isTurnOneOrStateless
        self.lockedToolNames = lockedToolNames
        self.minToolsThreshold = minToolsThreshold
        self.safetyFloorCount = safetyFloorCount
        self.noToolThreshold = noToolThreshold
        self.selectThreshold = selectThreshold
        self.lateExtensionThreshold = lateExtensionThreshold
    }
}

public struct QWToolSchemaPruneResult: Codable, Sendable, Equatable {
    public let mode: QWToolSchemaPruneMode
    public let applied: Bool
    public let keptToolNames: [String]
    public let lateExtensionToolNames: [String]
    public let prunedCount: Int
    public let noToolProbability: Double
    public let reason: String
    public let latencyMs: Double

    enum CodingKeys: String, CodingKey {
        case mode, applied, reason
        case keptToolNames = "kept_tool_names"
        case lateExtensionToolNames = "late_extension_tool_names"
        case prunedCount = "pruned_count"
        case noToolProbability = "no_tool_probability"
        case latencyMs = "latency_ms"
    }

    public init(
        mode: QWToolSchemaPruneMode,
        applied: Bool,
        keptToolNames: [String],
        lateExtensionToolNames: [String] = [],
        prunedCount: Int = 0,
        noToolProbability: Double = 0,
        reason: String,
        latencyMs: Double = 0
    ) {
        self.mode = mode
        self.applied = applied
        self.keptToolNames = keptToolNames
        self.lateExtensionToolNames = lateExtensionToolNames
        self.prunedCount = prunedCount
        self.noToolProbability = noToolProbability
        self.reason = reason
        self.latencyMs = latencyMs
    }
}
