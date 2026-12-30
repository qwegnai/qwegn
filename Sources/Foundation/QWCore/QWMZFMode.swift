// QWMZFMode.swift — Engine-wide Multipole-Zonotope-Field (MZF-KV) execution mode.
// Pure: shared across QWCore, QWKV, QWAttn, QWEngine, QWServer, QWMenuBar, and qwg CLI.

import Foundation

/// Execution mode for Multipole-Zonotope-Field KV compression, NAX indexing, and FMSA-2 blending.
public enum QWMZFMode: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    /// Capability-routed production default (`zonocone` on native-budget MLA-DSA, `full` on sub-budget, `polar_nax` on QSA/Hy4.1/NoPE/sMQA/HCA).
    case auto = "auto"
    /// Disable MZF-KV completely (bit-exact legacy baseline).
    case off = "off"
    /// Exact FP16 Metal 4 NAX indexer scoring without sidecar compression.
    case exactNAX = "exact_nax"
    /// Split-SoA Polar-LM4/INT8 sidecars + NAX scorer without FMSA-2 far-field blend.
    case polarNAX = "polar_nax"
    /// Split-SoA Polar sidecars + Bipolar DC ZonoCone-8 NAX scorer without FMSA-2 blend.
    case zonocone = "zonocone"
    /// Split-SoA Polar sidecars + fast NAX/ZonoCone scorer + Page-256 FMSA-2 far-field blend.
    case full = "full"

    public var usesPolarSidecars: Bool {
        self == .polarNAX || self == .zonocone || self == .full
    }

    public var usesZonoCone: Bool {
        usesPolarSidecars
    }

    public var usesFMSA2: Bool {
        self == .full
    }

    public var isExplicitOverride: Bool {
        self != .auto
    }

    public static func parse(_ raw: String?) -> QWMZFMode? {
        guard let clean = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !clean.isEmpty else {
            return nil
        }
        switch clean {
        case "auto", "default": return .auto
        case "0", "off", "false", "none": return .off
        case "1", "exact", "exact_nax": return .exactNAX
        case "polar", "polar_nax", "zono", "zonocone": return .polarNAX
        case "full", "fmsa", "fmsa2", "mzf": return .full
        default: return nil
        }
    }

    /// Canonical environment override lookup (`QW_MZF_MODE` primary, `QWG_MZF_MODE` alias).
    public static func environmentOverride(
        from environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String? {
        environment["QW_MZF_MODE"] ?? environment["QWG_MZF_MODE"]
    }

    /// Resolves and capability-clamps a requested MZF mode against operator/hardware capabilities.
    public static func resolved(
        requested: QWMZFMode = .auto,
        capabilities: QWMZFCapabilities,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> QWMZFMode {
        let raw: QWMZFMode
        if requested != .auto {
            raw = requested
        } else if let primary = parse(environmentOverride(from: environment)), primary != .auto {
            raw = primary
        } else if let legacyKey = capabilities.legacyEnvKey,
                  let legacy = parse(environment[legacyKey]), legacy != .auto {
            raw = legacy
        } else {
            raw = capabilities.autoDefault
        }
        return clamp(raw, capabilities: capabilities)
    }

    private static func clamp(_ mode: QWMZFMode, capabilities c: QWMZFCapabilities) -> QWMZFMode {
        switch mode {
        case .off:
            return .off
        case .exactNAX:
            return c.supportsExactNAX ? .exactNAX : .off
        case .polarNAX, .zonocone:
            return c.supportsPolar ? .polarNAX : .off
        case .full:
            if c.supportsFMSA2 { return .full }
            return c.supportsPolar ? .polarNAX : .off
        case .auto:
            return clamp(c.autoDefault, capabilities: c)
        }
    }
}

/// Capability profile for resolving and clamping `QWMZFMode` across attention operators.
public struct QWMZFCapabilities: Sendable, Equatable {
    public let supportsPolar: Bool
    public let supportsZonoCone: Bool
    public let supportsFMSA2: Bool
    public let supportsExactNAX: Bool
    public let autoDefault: QWMZFMode
    public let legacyEnvKey: String?

    public static let unsupported = QWMZFCapabilities(
        supportsPolar: false, supportsZonoCone: false, supportsFMSA2: false,
        supportsExactNAX: false, autoDefault: .off, legacyEnvKey: nil
    )

    public init(
        supportsPolar: Bool,
        supportsZonoCone: Bool,
        supportsFMSA2: Bool,
        supportsExactNAX: Bool,
        autoDefault: QWMZFMode,
        legacyEnvKey: String? = nil
    ) {
        self.supportsPolar = supportsPolar
        self.supportsZonoCone = supportsZonoCone
        self.supportsFMSA2 = supportsFMSA2
        self.supportsExactNAX = supportsExactNAX
        self.autoDefault = autoDefault
        self.legacyEnvKey = legacyEnvKey
    }
}
