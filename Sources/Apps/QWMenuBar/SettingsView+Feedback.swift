// SettingsView+Feedback.swift — Support & Feedback composer and Settings -> General group.

import AppKit
import Foundation
import QWCore
import QWServer
import SwiftUI

/// Feedback route selector targeting `support@qwegn.app`.
public enum QWFeedbackKind: String, CaseIterable, Sendable, Equatable {
    case bug
    case feature

    public var subjectPrefix: String {
        switch self {
        case .bug: return "[Qwegn Bug]"
        case .feature: return "[Qwegn Feature]"
        }
    }
}

/// Sanitized local diagnostics snapshot built strictly from published dashboard and log state.
public struct QWFeedbackDiagnostics: Sendable, Equatable {
    public let version: String
    public let installOrigin: String
    public let macOSVersion: String
    public let gpuName: String?
    public let metalFamily: String?
    public let physicalMemoryGB: Double?
    public let primaryModel: String?
    public let quantization: String?
    public let kvMode: String?
    public let contextTokens: Int?
    public let decisionModel: String?
    public let displayedError: String?
    public let recentLogLines: [String]

    public init(
        version: String,
        installOrigin: String,
        macOSVersion: String,
        gpuName: String? = nil,
        metalFamily: String? = nil,
        physicalMemoryGB: Double? = nil,
        primaryModel: String? = nil,
        quantization: String? = nil,
        kvMode: String? = nil,
        contextTokens: Int? = nil,
        decisionModel: String? = nil,
        displayedError: String? = nil,
        recentLogLines: [String] = []
    ) {
        self.version = version
        self.installOrigin = installOrigin
        self.macOSVersion = macOSVersion
        self.gpuName = gpuName
        self.metalFamily = metalFamily
        self.physicalMemoryGB = physicalMemoryGB
        self.primaryModel = primaryModel
        self.quantization = quantization
        self.kvMode = kvMode
        self.contextTokens = contextTokens
        self.decisionModel = decisionModel
        self.displayedError = displayedError
        self.recentLogLines = recentLogLines
    }

    @MainActor
    public init(
        telemetry: TelemetryObservable,
        macOSVersion: String = ProcessInfo.processInfo.operatingSystemVersionString
    ) {
        let facts = telemetry.dashboard?.facts
        self.init(
            version: telemetry.engineVersion,
            installOrigin: telemetry.updater.status.installOrigin.displayTitle,
            macOSVersion: macOSVersion,
            gpuName: facts?.gpuName,
            metalFamily: facts?.metalFamily,
            physicalMemoryGB: facts?.physicalMemoryGB,
            primaryModel: telemetry.dashboard?.lifecycle.model ?? telemetry.dashboard?.modelId,
            quantization: facts?.quantization,
            kvMode: telemetry.dashboard?.knobs["kvMode"]?.stringValue,
            contextTokens: telemetry.contextBudget,
            decisionModel: facts?.decisionSidecarModel,
            displayedError: telemetry.displayedError,
            recentLogLines: Array(telemetry.logEntries.suffix(QWFeedbackComposer.maxLogLines).map(\.line))
        )
    }
}

/// Pure redaction, mailto URI builder, and clipboard bundle composer for Settings -> General.
public enum QWFeedbackComposer {
    public static let supportEmail = "support@qwegn.app"
    public static let maxMailtoLength = 1800
    public static let maxLogLines = 25

    private static let bearerRegex = try? NSRegularExpression(
        pattern: #"(?i)(authorization\s*:\s*bearer\s+)\S+"#
    )
    private static let apiKeyRegex = try? NSRegularExpression(
        pattern: #"(?i)((?:x-api-key|api[_-]?key|token)\s*[:=]\s*)\S+"#
    )
    private static let skTokenRegex = try? NSRegularExpression(
        pattern: #"\bsk-[A-Za-z0-9_-]{8,}\b"#
    )

    public static func redact(_ text: String, homeDirectory: String = NSHomeDirectory()) -> String {
        var result = text
        var trimmedHome = homeDirectory
        while trimmedHome.count > 1, trimmedHome.hasSuffix("/") {
            trimmedHome.removeLast()
        }
        if !trimmedHome.isEmpty, trimmedHome != "/" {
            result = result.replacingOccurrences(of: trimmedHome, with: "~")
        }
        result = replace(result, regex: bearerRegex, template: "$1<redacted>")
        result = replace(result, regex: apiKeyRegex, template: "$1<redacted>")
        result = replace(result, regex: skTokenRegex, template: "<redacted>")
        return result
    }

    public static func subject(for kind: QWFeedbackKind, diagnostics: QWFeedbackDiagnostics) -> String {
        switch kind {
        case .bug:
            if let gpu = diagnostics.gpuName?.trimmingCharacters(in: .whitespacesAndNewlines), !gpu.isEmpty {
                return "\(kind.subjectPrefix) v\(diagnostics.version) on \(gpu)"
            }
            return "\(kind.subjectPrefix) v\(diagnostics.version)"
        case .feature:
            return "\(kind.subjectPrefix) "
        }
    }

    public static func emailBody(
        for kind: QWFeedbackKind,
        diagnostics: QWFeedbackDiagnostics,
        homeDirectory: String = NSHomeDirectory()
    ) -> String {
        var lines: [String] = []
        switch kind {
        case .bug:
            lines.append("What happened:")
            if let err = diagnostics.displayedError?.trimmingCharacters(in: .whitespacesAndNewlines), !err.isEmpty {
                lines.append("Active error: \(err)")
            }
            lines.append("")
            lines.append("Steps to reproduce:")
            lines.append("1. ")
            lines.append("")
            lines.append("Environment (redacted):")
            appendEnvironmentLines(to: &lines, diagnostics: diagnostics, includeRuntimeDetails: true)
            lines.append("")
            lines.append("Redacted diagnostics were copied to the clipboard — paste below if helpful.")
        case .feature:
            lines.append("Problem this solves:")
            lines.append("")
            lines.append("Proposed behavior:")
            lines.append("")
            lines.append("Environment:")
            appendEnvironmentLines(to: &lines, diagnostics: diagnostics, includeRuntimeDetails: false)
        }
        return redact(lines.joined(separator: "\n"), homeDirectory: homeDirectory)
    }

    public static func mailtoURL(
        for kind: QWFeedbackKind,
        diagnostics: QWFeedbackDiagnostics,
        homeDirectory: String = NSHomeDirectory()
    ) -> URL? {
        let subj = subject(for: kind, diagnostics: diagnostics)
        let fullBody = emailBody(for: kind, diagnostics: diagnostics, homeDirectory: homeDirectory)
        if let direct = makeMailtoURL(subject: subj, body: fullBody),
           direct.absoluteString.count <= maxMailtoLength {
            return direct
        }

        let suffix = "\n… [truncated — full diagnostics on clipboard]"
        let chars = Array(fullBody)
        var lo = 0
        var hi = chars.count
        var best: URL?
        while lo <= hi {
            let mid = (lo + hi) / 2
            let candidateBody = String(chars[..<mid]) + suffix
            if let candidate = makeMailtoURL(subject: subj, body: candidateBody),
               candidate.absoluteString.count <= maxMailtoLength {
                best = candidate
                lo = mid + 1
            } else {
                hi = mid - 1
            }
        }
        return best ?? makeMailtoURL(subject: subj, body: String(suffix.dropFirst()))
    }

    public static func diagnosticBundle(
        for kind: QWFeedbackKind,
        diagnostics: QWFeedbackDiagnostics,
        homeDirectory: String = NSHomeDirectory()
    ) -> String {
        let subj = subject(for: kind, diagnostics: diagnostics)
        let body = emailBody(for: kind, diagnostics: diagnostics, homeDirectory: homeDirectory)
        var bundle = "To: \(supportEmail)\nSubject: \(subj)\n\n\(body)"
        if kind == .bug, !diagnostics.recentLogLines.isEmpty {
            let tail = diagnostics.recentLogLines.suffix(maxLogLines)
                .map { redact($0, homeDirectory: homeDirectory) }
                .joined(separator: "\n")
            bundle += "\n\n--- Recent Redacted Logs ---\n\(tail)"
        }
        return bundle
    }

    private static func makeMailtoURL(subject: String, body: String) -> URL? {
        var components = URLComponents()
        components.scheme = "mailto"
        components.path = supportEmail
        components.queryItems = [
            URLQueryItem(name: "subject", value: subject),
            URLQueryItem(name: "body", value: body),
        ]
        return components.url
    }

    private static func appendEnvironmentLines(
        to lines: inout [String],
        diagnostics: QWFeedbackDiagnostics,
        includeRuntimeDetails: Bool
    ) {
        lines.append("- Qwegn: v\(diagnostics.version) (\(diagnostics.installOrigin))")
        lines.append("- macOS: \(diagnostics.macOSVersion)")
        if let hw = hardwareSummary(diagnostics) {
            lines.append("- Hardware: \(hw)")
        }
        if let primary = diagnostics.primaryModel, !primary.isEmpty {
            lines.append("- Primary model: \(primarySummary(primary, diagnostics: diagnostics, includeRuntimeDetails: includeRuntimeDetails))")
        }
        if includeRuntimeDetails, let decision = diagnostics.decisionModel, !decision.isEmpty {
            lines.append("- Decision model: \(decision)")
        }
    }

    private static func hardwareSummary(_ d: QWFeedbackDiagnostics) -> String? {
        var parts: [String] = []
        if let gpu = d.gpuName, !gpu.isEmpty { parts.append(gpu) }
        if let mem = d.physicalMemoryGB, mem > 0 {
            parts.append(String(format: "%.0f GiB Unified", mem))
        }
        if let metal = d.metalFamily, !metal.isEmpty { parts.append(metal) }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private static func primarySummary(
        _ model: String,
        diagnostics d: QWFeedbackDiagnostics,
        includeRuntimeDetails: Bool
    ) -> String {
        guard includeRuntimeDetails else { return model }
        var traits: [String] = []
        if let quant = d.quantization, !quant.isEmpty { traits.append(quant) }
        if let kv = d.kvMode, !kv.isEmpty { traits.append("KV \(kv)") }
        if let ctx = d.contextTokens, ctx > 0 { traits.append("ctx \(ctx)") }
        return traits.isEmpty ? model : "\(model) (\(traits.joined(separator: ", ")))"
    }

    private static func replace(_ input: String, regex: NSRegularExpression?, template: String) -> String {
        guard let regex else { return input }
        let range = NSRange(input.startIndex..., in: input)
        return regex.stringByReplacingMatches(in: input, options: [], range: range, withTemplate: template)
    }
}

extension SettingsView {
    var supportFeedbackGroup: some View {
        settingsGroup(title: "Support & Feedback", icon: "envelope") {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Report a Bug")
                        .font(TelemetryTheme.ui(12, .medium))
                        .foregroundStyle(TelemetryTheme.primary(increasedContrast: increasedContrast))
                    Text("Prefills a support@qwegn.app draft and copies redacted diagnostics.")
                        .font(TelemetryTheme.ui(11))
                        .foregroundStyle(TelemetryTheme.quiet(increasedContrast: increasedContrast))
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                HStack(spacing: 6) {
                    Button("Email Bug…") {
                        openFeedbackEmail(.bug)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button("Copy Diagnostics") {
                        copyBugDiagnostics()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                .fixedSize(horizontal: true, vertical: false)
            }

            Divider()

            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Suggest a Feature")
                        .font(TelemetryTheme.ui(12, .medium))
                        .foregroundStyle(TelemetryTheme.primary(increasedContrast: increasedContrast))
                    Text("Send product or model ideas to support@qwegn.app.")
                        .font(TelemetryTheme.ui(11))
                        .foregroundStyle(TelemetryTheme.quiet(increasedContrast: increasedContrast))
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                HStack(spacing: 6) {
                    Button("Email Idea…") {
                        openFeedbackEmail(.feature)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button("Copy Email") {
                        copySupportEmail()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                .fixedSize(horizontal: true, vertical: false)
            }

            Text("100% local, zero background telemetry. Diagnostics redact home paths and secrets; prompts are never included.")
                .font(TelemetryTheme.ui(11))
                .foregroundStyle(TelemetryTheme.quiet(increasedContrast: increasedContrast))
                .fixedSize(horizontal: false, vertical: true)

            if let msg = feedbackStatusMessage, !msg.isEmpty {
                Text(msg)
                    .font(TelemetryTheme.ui(11, .medium))
                    .foregroundStyle(TelemetryTheme.active)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func openFeedbackEmail(_ kind: QWFeedbackKind) {
        let diag = QWFeedbackDiagnostics(telemetry: telemetry)
        if kind == .bug {
            copyToPasteboard(QWFeedbackComposer.diagnosticBundle(for: .bug, diagnostics: diag))
        }
        if let url = QWFeedbackComposer.mailtoURL(for: kind, diagnostics: diag),
           NSWorkspace.shared.open(url) {
            feedbackStatusMessage = kind == .bug
                ? "Opened Mail draft to support@qwegn.app and copied redacted diagnostics."
                : "Opened Mail draft to support@qwegn.app."
            return
        }
        copyToPasteboard(QWFeedbackComposer.diagnosticBundle(for: kind, diagnostics: diag))
        feedbackStatusMessage = "No default mail app found — copied template for support@qwegn.app to clipboard."
    }

    private func copyBugDiagnostics() {
        let diag = QWFeedbackDiagnostics(telemetry: telemetry)
        copyToPasteboard(QWFeedbackComposer.diagnosticBundle(for: .bug, diagnostics: diag))
        feedbackStatusMessage = "Copied redacted diagnostics to clipboard."
    }

    private func copySupportEmail() {
        copyToPasteboard(QWFeedbackComposer.supportEmail)
        feedbackStatusMessage = "Copied support@qwegn.app to clipboard."
    }

    private func copyToPasteboard(_ text: String) {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
    }
}
