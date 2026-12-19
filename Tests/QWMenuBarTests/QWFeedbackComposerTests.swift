// QWFeedbackComposerTests.swift — Tests for Settings -> General Support & Feedback composer and 2x Retina snapshots.

import AppKit
import Foundation
import QWCore
@testable import QWMenuBarUI
import QWServer
import SwiftUI
import XCTest

final class QWFeedbackComposerTests: XCTestCase {
    func testSupportEmailAndSubjectsRouteBugAndFeatureToSingleAddress() {
        XCTAssertEqual(QWFeedbackComposer.supportEmail, "support@qwegn.app")

        let diag = QWFeedbackDiagnostics(
            version: "0.54.2",
            installOrigin: "Qwegn.app",
            macOSVersion: "Version 26.7.3",
            gpuName: "Apple M5 Max"
        )
        let bugSubject = QWFeedbackComposer.subject(for: .bug, diagnostics: diag)
        XCTAssertTrue(bugSubject.hasPrefix("[Qwegn Bug]"))
        XCTAssertTrue(bugSubject.contains("v0.54.2"))
        XCTAssertTrue(bugSubject.contains("Apple M5 Max"))

        let featureSubject = QWFeedbackComposer.subject(for: .feature, diagnostics: diag)
        XCTAssertTrue(featureSubject.hasPrefix("[Qwegn Feature]"))
    }

    func testRedactStripsHomeDirectoryAndSecrets() {
        let raw = """
        pack=/var/tmp/qwg-test-home/.qwg/models/Test-QWP_4
        Authorization: Bearer secret_tok_12345
        x-api-key: my-key-999
        token=tok_abc_456
        key=sk-proj1234567890
        """
        let cleaned = QWFeedbackComposer.redact(raw, homeDirectory: "/var/tmp/qwg-test-home/")

        XCTAssertFalse(cleaned.contains("/var/tmp/qwg-test-home"))
        XCTAssertTrue(cleaned.contains("~/.qwg/models/Test-QWP_4"))
        XCTAssertFalse(cleaned.contains("secret_tok_12345"))
        XCTAssertFalse(cleaned.contains("my-key-999"))
        XCTAssertFalse(cleaned.contains("tok_abc_456"))
        XCTAssertFalse(cleaned.contains("sk-proj1234567890"))
        XCTAssertTrue(cleaned.contains("<redacted>"))
    }

    func testMailtoURLTargetsSupportAddressAndEnforcesLengthCeiling() throws {
        let diag = QWFeedbackDiagnostics(
            version: "0.54.2",
            installOrigin: "Qwegn.app",
            macOSVersion: "Version 26.7.3",
            gpuName: "Apple M5 Max",
            displayedError: "k=v & err=1\nnext line"
        )

        for kind in QWFeedbackKind.allCases {
            let url = try XCTUnwrap(QWFeedbackComposer.mailtoURL(for: kind, diagnostics: diag))
            let comps = try XCTUnwrap(URLComponents(url: url, resolvingAgainstBaseURL: false))
            XCTAssertEqual(comps.scheme, "mailto")
            XCTAssertEqual(comps.path, "support@qwegn.app")
            XCTAssertLessThanOrEqual(url.absoluteString.count, QWFeedbackComposer.maxMailtoLength)

            let items = Dictionary(uniqueKeysWithValues: (comps.queryItems ?? []).map { ($0.name, $0.value ?? "") })
            XCTAssertEqual(items["subject"], QWFeedbackComposer.subject(for: kind, diagnostics: diag))
            XCTAssertTrue((items["body"] ?? "").contains("Qwegn: v0.54.2"))
        }

        let oversized = QWFeedbackDiagnostics(
            version: "0.54.2",
            installOrigin: "Qwegn.app",
            macOSVersion: "Version 26.7.3",
            gpuName: "Apple M5 Max",
            displayedError: String(repeating: "E", count: 4000)
        )
        let boundedURL = try XCTUnwrap(QWFeedbackComposer.mailtoURL(for: .bug, diagnostics: oversized))
        XCTAssertLessThanOrEqual(boundedURL.absoluteString.count, QWFeedbackComposer.maxMailtoLength)
        let boundedComps = try XCTUnwrap(URLComponents(url: boundedURL, resolvingAgainstBaseURL: false))
        let body = boundedComps.queryItems?.first(where: { $0.name == "body" })?.value ?? ""
        XCTAssertTrue(body.contains("truncated — full diagnostics on clipboard"))
    }

    func testDiagnosticBundleCapsAndRedactsLogsForBugAndOmitsLogsForFeature() {
        let logLines = (1...40).map { idx in
            "[2026-12-18 18:00:\(String(format: "%02d", idx))] INFO /var/tmp/qwg-test-home/file_\(idx) Authorization: Bearer tok_\(idx)"
        }
        let diag = QWFeedbackDiagnostics(
            version: "0.54.2",
            installOrigin: "Qwegn.app",
            macOSVersion: "Version 26.7.3",
            gpuName: "Apple M5 Max",
            recentLogLines: logLines
        )

        let bugBundle = QWFeedbackComposer.diagnosticBundle(
            for: .bug,
            diagnostics: diag,
            homeDirectory: "/var/tmp/qwg-test-home"
        )
        XCTAssertTrue(bugBundle.hasPrefix("To: support@qwegn.app\nSubject: [Qwegn Bug]"))
        XCTAssertTrue(bugBundle.contains("--- Recent Redacted Logs ---"))
        XCTAssertFalse(bugBundle.contains("/var/tmp/qwg-test-home"))
        XCTAssertFalse(bugBundle.contains("tok_40"))
        XCTAssertFalse(bugBundle.contains("file_15"))
        XCTAssertTrue(bugBundle.contains("~/file_16"))
        XCTAssertTrue(bugBundle.contains("~/file_40"))

        let featureBundle = QWFeedbackComposer.diagnosticBundle(
            for: .feature,
            diagnostics: diag,
            homeDirectory: "/var/tmp/qwg-test-home"
        )
        XCTAssertTrue(featureBundle.hasPrefix("To: support@qwegn.app\nSubject: [Qwegn Feature]"))
        XCTAssertFalse(featureBundle.contains("--- Recent Redacted Logs ---"))
    }

    @MainActor
    func testDiagnosticsFromTelemetryUsesDashboardStateAndRendersSettingsGeneralRetinaSnapshots() throws {
        _ = NSApplication.shared
        let telemetry = TelemetryObservable(
            startServices: false,
            enableAutoLifecycle: false,
            initialSettings: QWServerSettings()
        )
        telemetry.connection = .connected
        telemetry.engineState = .serverUp(isLoaded: true)
        telemetry.logEntries = [
            QWLogLineParser.parse(id: 1, line: "[2026-12-18 18:24:01] INFO Loaded Qwen4-35B-A3B-QAT-QWP_4"),
            QWLogLineParser.parse(id: 2, line: "[2026-12-18 18:25:04] ERROR Metal pipeline check ok"),
        ]
        telemetry.dashboard = QWDashboardViewModel.build(
            lifecycle: .init(phase: .loaded, since: Date(), model: "Qwen4-35B-A3B-QAT-QWP_4", detail: nil),
            modelId: "Qwen4-35B-A3B-QAT-QWP_4",
            capabilities: [.prefixCache],
            knobs: ["kvMode": .string("q4"), "contextTokens": .int(131_072)],
            facts: QWDashboardFacts(
                quantization: "QWP_4",
                gpuName: "Apple M5 Max",
                metalFamily: "Metal 4",
                physicalMemoryGB: 128,
                decisionSidecarLoaded: true,
                decisionSidecarModel: "d1-2B-bf16"
            )
        )

        let diag = QWFeedbackDiagnostics(telemetry: telemetry, macOSVersion: "Version 26.7.3")
        XCTAssertEqual(diag.primaryModel, "Qwen4-35B-A3B-QAT-QWP_4")
        XCTAssertEqual(diag.decisionModel, "d1-2B-bf16")
        XCTAssertEqual(diag.gpuName, "Apple M5 Max")
        XCTAssertEqual(diag.kvMode, "q4")
        XCTAssertEqual(diag.contextTokens, 131_072)
        XCTAssertEqual(diag.recentLogLines.count, 2)

        try renderSettingsGeneral(telemetry: telemetry, size: NSSize(width: 740, height: 1120), appearance: .darkAqua, slug: "settings_general_feedback_740_dark_2x.png")
        try renderSettingsGeneral(telemetry: telemetry, size: NSSize(width: 740, height: 1120), appearance: .aqua, slug: "settings_general_feedback_740_light_2x.png")
        try renderSettingsGeneral(telemetry: telemetry, size: NSSize(width: 660, height: 1120), appearance: .darkAqua, slug: "settings_general_feedback_660_dark_2x.png")
    }

    @MainActor
    private func renderSettingsGeneral(
        telemetry: TelemetryObservable,
        size: NSSize,
        appearance: NSAppearance.Name,
        slug: String
    ) throws {
        let host = NSHostingView(
            rootView: SettingsView(telemetry: telemetry, initialTab: .general)
                .frame(width: size.width, height: size.height)
                .background(TelemetryTheme.surface)
        )
        host.appearance = NSAppearance(named: appearance)
        host.wantsLayer = true
        let window = NSWindow(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: [.titled],
            backing: .buffered,
            defer: false
        )
        window.appearance = NSAppearance(named: appearance)
        window.isReleasedWhenClosed = false
        window.contentView = host
        window.layoutIfNeeded()
        host.layoutSubtreeIfNeeded()
        XCTAssertEqual(host.bounds.width, size.width, accuracy: 2.0)

        guard let snapDir = ProcessInfo.processInfo.environment["QWG_SNAPSHOT_DIR"], !snapDir.isEmpty else {
            return
        }
        let dirURL = URL(fileURLWithPath: snapDir, isDirectory: true)
        try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: Int((size.width * 2).rounded()),
            pixelsHigh: Int((size.height * 2).rounded()),
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        ) else { return }
        rep.size = size
        host.cacheDisplay(in: host.bounds, to: rep)
        if let png = rep.representation(using: .png, properties: [:]) {
            try png.write(to: dirURL.appendingPathComponent(slug))
        }
    }
}
