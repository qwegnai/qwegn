// QWMenuBarDecisionTests.swift — Tests & 2x Retina snapshots for MenuBar decision sidecar & settings parity.

import AppKit
import Foundation
import QWCore
@testable import QWMenuBarUI
import QWServer
import SwiftUI
import XCTest

final class QWMenuBarDecisionTests: XCTestCase {
    @MainActor
    func testCupertinoTelemetryViewWithLoadedDecisionSidecarFits440PtWidth() throws {
        _ = NSApplication.shared
        var settings = QWServerSettings()
        settings.decisionModelPackPath = "/tmp/d1-2B-sidecar"
        settings.decisionComputeUnit = "metal"
        settings.decisionLoadVision = true

        let telemetry = TelemetryObservable(
            startServices: false,
            enableAutoLifecycle: false,
            initialSettings: settings
        )
        let modelName = "Qwen3.8-27B-Instruct-hq4g32"
        telemetry.connection = .connected
        telemetry.engineState = .serverUp(isLoaded: true)
        telemetry.isDaemonTransitioning = false
        telemetry.dashboard = QWDashboardViewModel.build(
            lifecycle: .init(phase: .loaded, since: Date(), model: modelName, detail: nil),
            modelId: modelName,
            capabilities: [.prefixCache],
            knobs: ["kvMode": .string("q4"), "contextTokens": .int(65_536)],
            facts: QWDashboardFacts(
                quantization: "HQ4_G32 (native, GPU)",
                hostLogicalCores: 18,
                gdnPrefillMode: "chunked",
                gpuName: "Apple M5 Max",
                metalFamily: "Metal 4",
                physicalMemoryGB: 128,
                lsaMode: "auto",
                decisionSidecarLoaded: true,
                decisionSidecarModel: "d1-2B-System1-Decision-hq8g32",
                decisionSidecarBackend: "metal4",
                decisionSidecarComputeUnit: "metal",
                decisionSidecarBytes: 1_920_000_000,
                decisionSidecarTotalRequests: 42,
                decisionSidecarMeanLatencyMs: 6.4,
                decisionSidecarVision: true,
                decisionSidecarArchetype: "causal_verbalizer",
                decisionSidecarPromptTokens: 2048
            )
        )

        let hosting = NSHostingView(
            rootView: CupertinoTelemetryView(telemetry: telemetry).background(TelemetryTheme.surface)
        )
        hosting.appearance = NSAppearance(named: .darkAqua)
        hosting.wantsLayer = true
        let fit = hosting.fittingSize
        hosting.frame = NSRect(origin: .zero, size: fit)
        hosting.layoutSubtreeIfNeeded()

        XCTAssertEqual(fit.width, 440, accuracy: 0.5)
        XCTAssertGreaterThan(fit.height, 360)

        if let snapDir = ProcessInfo.processInfo.environment["QWG_SNAPSHOT_DIR"], !snapDir.isEmpty {
            let dirURL = URL(fileURLWithPath: snapDir, isDirectory: true)
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            let window = NSWindow(
                contentRect: NSRect(origin: .zero, size: fit),
                styleMask: [.borderless],
                backing: .buffered,
                defer: false
            )
            window.appearance = NSAppearance(named: .darkAqua)
            window.isReleasedWhenClosed = false
            window.contentView = hosting
            window.layoutIfNeeded()
            hosting.layoutSubtreeIfNeeded()
            try write2xPNG(of: hosting, size: fit, to: dirURL.appendingPathComponent("menubar_decision_sidecar.png"))
            window.close()
        }
    }

    @MainActor
    func testSettingsViewIncludesDecisionSidecarAndAutoReasoningEffort() throws {
        _ = NSApplication.shared
        var settings = QWServerSettings()
        settings.reasoningEffort = "auto"
        settings.decisionModelPackPath = "/tmp/d1-omni-600M.aimodel"
        settings.decisionComputeUnit = "ane"
        settings.decisionLoadVision = false
        settings.decisionDefaultScoreReadout = "argmax"
        settings.decisionDefaultTruncation = "tail"
        settings.decisionAlwaysEmitBox = true

        let telemetry = TelemetryObservable(
            startServices: false,
            enableAutoLifecycle: false,
            initialSettings: settings
        )

        for (tab, slug) in [(SettingsView.SettingsTab.model, "settings_model_decision.png"),
                            (SettingsView.SettingsTab.sampling, "settings_sampling_auto.png")] {
            let size = NSSize(width: 780, height: 920)
            let host = NSHostingView(
                rootView: SettingsView(telemetry: telemetry, initialTab: tab)
                    .frame(width: size.width, height: size.height)
                    .background(TelemetryTheme.surface)
            )
            host.appearance = NSAppearance(named: .darkAqua)
            host.wantsLayer = true
            let window = NSWindow(
                contentRect: NSRect(origin: .zero, size: size),
                styleMask: [.titled],
                backing: .buffered,
                defer: false
            )
            window.appearance = NSAppearance(named: .darkAqua)
            window.isReleasedWhenClosed = false
            window.contentView = host
            window.layoutIfNeeded()
            host.layoutSubtreeIfNeeded()
            XCTAssertGreaterThan(host.fittingSize.width, 400)

            if let snapDir = ProcessInfo.processInfo.environment["QWG_SNAPSHOT_DIR"], !snapDir.isEmpty {
                let dirURL = URL(fileURLWithPath: snapDir, isDirectory: true)
                try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
                try write2xPNG(of: host, size: size, to: dirURL.appendingPathComponent(slug))
            }
            window.close()
        }

        let menuBarSource = try String(contentsOf: URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/Apps/QWMenuBar/SettingsView.swift"), encoding: .utf8)
        XCTAssertTrue(menuBarSource.contains("decisionModelPackPath"))
        XCTAssertTrue(menuBarSource.contains("decisionComputeUnit"))
        XCTAssertTrue(menuBarSource.contains("decisionLoadVision"))
        XCTAssertTrue(menuBarSource.contains("decisionDefaultScoreReadout"))
        XCTAssertTrue(menuBarSource.contains("decisionDefaultTruncation"))
        XCTAssertTrue(menuBarSource.contains("decisionAlwaysEmitBox"))
        XCTAssertTrue(menuBarSource.contains("Advanced Sidecar Options"))
    }

    @MainActor
    func testCupertinoTelemetryViewPacked128KTextOnlySidecarFits440PtWidth() throws {
        _ = NSApplication.shared
        var settings = QWServerSettings()
        settings.decisionModelPackPath = "/tmp/Nemotron-3.5-Decision-8B-QWP_8"
        settings.decisionComputeUnit = "metal"
        settings.decisionLoadVision = false

        let telemetry = TelemetryObservable(
            startServices: false,
            enableAutoLifecycle: false,
            initialSettings: settings
        )
        let modelName = "Qwen3.8-27B-Instruct-hq4g32"
        telemetry.connection = .connected
        telemetry.engineState = .serverUp(isLoaded: true)
        telemetry.isDaemonTransitioning = false
        telemetry.dashboard = QWDashboardViewModel.build(
            lifecycle: .init(phase: .loaded, since: Date(), model: modelName, detail: nil),
            modelId: modelName,
            capabilities: [.prefixCache],
            knobs: ["kvMode": .string("q4"), "contextTokens": .int(65_536)],
            facts: QWDashboardFacts(
                quantization: "HQ4_G32 (native, GPU)",
                hostLogicalCores: 18,
                gdnPrefillMode: "chunked",
                gpuName: "Apple M5 Max",
                metalFamily: "Metal 4",
                physicalMemoryGB: 128,
                lsaMode: "auto",
                decisionSidecarLoaded: true,
                decisionSidecarModel: "Nemotron-3.5-Decision-8B-QWP_8",
                decisionSidecarBackend: "metal4",
                decisionSidecarComputeUnit: "metal",
                decisionSidecarBytes: 8_700_000_000,
                decisionSidecarTotalRequests: 128,
                decisionSidecarMeanLatencyMs: 24.5,
                decisionSidecarVision: false,
                decisionSidecarArchetype: "packedIsolated",
                decisionSidecarPromptTokens: 131_072,
                decisionSidecarMaxContext: 131_072,
                decisionSidecarSupportedKinds: ["noul", "choice", "score"],
                decisionSidecarSupportsPacked: true,
                decisionStateCacheHits: 21,
                decisionStateCacheLookups: 25,
                decisionStateCacheEntries: 3,
                decisionStateCacheBytes: 64 << 20,
                decisionStateCacheBudgetBytes: 512 << 20,
                decisionBicameralAutoRoutes: 18,
                decisionBicameralAudits: 12,
                decisionBicameralAuditsFlagged: 1,
                decisionBicameralToolChecks: 9,
                decisionBicameralToolBlocks: 1,
                decisionBicameralToolsPruned: 6
            )
        )

        let hosting = NSHostingView(
            rootView: CupertinoTelemetryView(telemetry: telemetry).background(TelemetryTheme.surface)
        )
        hosting.appearance = NSAppearance(named: .darkAqua)
        hosting.wantsLayer = true
        let fit = hosting.fittingSize
        hosting.frame = NSRect(origin: .zero, size: fit)
        hosting.layoutSubtreeIfNeeded()

        XCTAssertEqual(fit.width, 440, accuracy: 0.5)
        XCTAssertGreaterThan(fit.height, 360)

        if let snapDir = ProcessInfo.processInfo.environment["QWG_SNAPSHOT_DIR"], !snapDir.isEmpty {
            let dirURL = URL(fileURLWithPath: snapDir, isDirectory: true)
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            let window = NSWindow(
                contentRect: NSRect(origin: .zero, size: fit),
                styleMask: [.borderless],
                backing: .buffered,
                defer: false
            )
            window.appearance = NSAppearance(named: .darkAqua)
            window.isReleasedWhenClosed = false
            window.contentView = hosting
            window.layoutIfNeeded()
            hosting.layoutSubtreeIfNeeded()
            try write2xPNG(of: hosting, size: fit, to: dirURL.appendingPathComponent("menubar_nemotron_128k_sidecar.png"))
            window.close()
        }
    }

    @MainActor
    func testCupertinoTelemetryViewUnloadedAndStandaloneDecisionStatesFit440PtWidth() throws {
        _ = NSApplication.shared
        let telemetry = TelemetryObservable(startServices: false, enableAutoLifecycle: false, initialSettings: QWServerSettings())
        telemetry.connection = .connected
        telemetry.engineState = .serverUp(isLoaded: false)
        telemetry.isDaemonTransitioning = false
        telemetry.discoveredModels = [
            DiscoveredModel(
                name: "Nemotron-3.5-Decision-8B-QWP_8",
                packPath: "/tmp/Nemotron-3.5-Decision-8B-QWP_8",
                nativeWindow: 131_072,
                supported: true,
                isDecisionCapable: true,
                decisionArchetype: "packedIsolated",
                hasVision: false,
                sizeBytes: 9_890_000_000
            )
        ]

        // 1. Fresh Startup (both slots unloaded, decision pack configured)
        telemetry.dashboard = QWDashboardViewModel.build(
            lifecycle: .init(phase: .unloaded, since: Date(), model: nil, detail: nil),
            modelId: nil,
            facts: QWDashboardFacts(
                physicalMemoryGB: 128,
                decisionSidecarLoaded: false,
                decisionSidecarStatus: "unloaded",
                decisionSidecarConfiguredModel: "Nemotron-3.5-Decision-8B-QWP_8"
            )
        )
        XCTAssertEqual(telemetry.serverStatusText, "Unloaded")
        XCTAssertEqual(telemetry.menuBarStatusState, .standby)
        try assertAndSnapshotPopover(telemetry: telemetry, filename: "menubar_decision_unloaded.png")

        // 2. Standalone Decision / MCP mode (Primary unloaded, Decision loaded)
        telemetry.dashboard = QWDashboardViewModel.build(
            lifecycle: .init(phase: .unloaded, since: Date(), model: nil, detail: nil),
            modelId: nil,
            facts: QWDashboardFacts(
                physicalMemoryGB: 128,
                decisionSidecarLoaded: true,
                decisionSidecarModel: "Nemotron-3.5-Decision-8B-QWP_8",
                decisionSidecarBackend: "metal4",
                decisionSidecarComputeUnit: "metal",
                decisionSidecarBytes: 9_890_000_000,
                decisionSidecarTotalRequests: 64,
                decisionSidecarMeanLatencyMs: 22.1,
                decisionSidecarVision: false,
                decisionSidecarArchetype: "packedIsolated",
                decisionSidecarPromptTokens: 65_536,
                decisionSidecarMaxContext: 131_072,
                decisionSidecarSupportsPacked: true,
                decisionSidecarStatus: "loaded",
                decisionSidecarConfiguredModel: "Nemotron-3.5-Decision-8B-QWP_8"
            )
        )
        XCTAssertEqual(telemetry.serverStatusText, "Decision Ready")
        XCTAssertEqual(telemetry.menuBarStatusState, .ready)
        try assertAndSnapshotPopover(telemetry: telemetry, filename: "menubar_decision_standalone.png")
    }

    @MainActor
    func testCupertinoTelemetryViewD1IdleAndDisconnectedStatesAndHelpers() throws {
        _ = NSApplication.shared
        XCTAssertEqual(CupertinoTelemetryView.dedupedDecisionArchetype("sequencePair+CoreAI", backendLabel: "ANE"), "CrossEncoder")
        XCTAssertEqual(CupertinoTelemetryView.dedupedDecisionArchetype("verbalizer", backendLabel: "Metal 4"), "Verbalizer")
        let tip = CupertinoTelemetryView.decisionLoadedTooltip(
            facts: QWDashboardFacts(
                decisionSidecarTotalRequests: 128,
                decisionSidecarMeanLatencyMs: 24.5,
                decisionSidecarPromptTokens: 131_072,
                decisionStateCacheHits: 21,
                decisionStateCacheLookups: 25,
                decisionBicameralAutoRoutes: 18
            ),
            backendLabel: "Metal 4",
            archLabel: "Packed",
            maxCtxText: "128k ctx",
            visionLabel: "Text-Only",
            memText: "8.10 GiB"
        )
        XCTAssertTrue(tip.contains("8.10 GiB est. UMA"))
        XCTAssertTrue(tip.contains("128 req"))
        XCTAssertTrue(tip.contains("24.5 ms avg"))
        XCTAssertTrue(tip.contains("KV 84%"))
        XCTAssertTrue(tip.contains("18 ops"))

        let telemetry = TelemetryObservable(startServices: false, enableAutoLifecycle: false, initialSettings: QWServerSettings())
        telemetry.connection = .connected
        telemetry.engineState = .serverUp(isLoaded: true)
        telemetry.isDaemonTransitioning = false
        telemetry.dashboard = QWDashboardViewModel.build(
            lifecycle: .init(phase: .loaded, since: Date(), model: "Qwen4-35B-A3B-QAT-QWP_4", detail: nil),
            modelId: "Qwen4-35B-A3B-QAT-QWP_4",
            knobs: ["kvMode": .string("q4"), "contextTokens": .int(1_048_576), "mtpDrafts": .int(7)],
            facts: QWDashboardFacts(
                quantization: "HQ8_G32 (native, GPU)",
                physicalMemoryGB: 128,
                decisionSidecarLoaded: true,
                decisionSidecarModel: "d1-2B-bf16",
                decisionSidecarBackend: "metal4",
                decisionSidecarComputeUnit: "metal",
                decisionSidecarBytes: 4_370_000_000,
                decisionSidecarVision: true,
                decisionSidecarArchetype: "verbalizer",
                decisionSidecarMaxContext: 128_000,
                decisionSidecarStatus: "loaded"
            )
        )
        try assertAndSnapshotPopover(telemetry: telemetry, filename: "menubar_decision_d1_idle.png")

        telemetry.connection = .disconnected
        telemetry.engineState = .stopped
        telemetry.dashboard = nil
        try assertAndSnapshotPopover(telemetry: telemetry, filename: "menubar_decision_disconnected.png")
    }

    @MainActor
    private func assertAndSnapshotPopover(telemetry: TelemetryObservable, filename: String) throws {
        let hosting = NSHostingView(
            rootView: CupertinoTelemetryView(telemetry: telemetry).background(TelemetryTheme.surface)
        )
        hosting.appearance = NSAppearance(named: .darkAqua)
        hosting.wantsLayer = true
        let fit = hosting.fittingSize
        hosting.frame = NSRect(origin: .zero, size: fit)
        hosting.layoutSubtreeIfNeeded()
        XCTAssertEqual(fit.width, 440, accuracy: 0.5)
        XCTAssertGreaterThan(fit.height, 360)

        if let snapDir = ProcessInfo.processInfo.environment["QWG_SNAPSHOT_DIR"], !snapDir.isEmpty {
            let dirURL = URL(fileURLWithPath: snapDir, isDirectory: true)
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            let window = NSWindow(
                contentRect: NSRect(origin: .zero, size: fit),
                styleMask: [.borderless],
                backing: .buffered,
                defer: false
            )
            window.appearance = NSAppearance(named: .darkAqua)
            window.isReleasedWhenClosed = false
            window.contentView = hosting
            window.layoutIfNeeded()
            hosting.layoutSubtreeIfNeeded()
            try write2xPNG(of: hosting, size: fit, to: dirURL.appendingPathComponent(filename))
            window.close()
        }
    }

    @MainActor
    func testLogViewerAndSoftwareUpdateWindowsFitBoundsAndCompactBudget() throws {
        XCTAssertEqual(QWMenuBarStatusFormatter.formatCompactBudget(128_000), "128k")
        XCTAssertEqual(QWMenuBarStatusFormatter.formatCompactBudget(131_072), "128k")
        _ = NSApplication.shared
        let telemetry = TelemetryObservable(startServices: false, enableAutoLifecycle: false, initialSettings: QWServerSettings())
        telemetry.logEntries = [
            QWLogLineParser.parse(id: 1, line: "[2026-12-16 20:00:01] INFO  HTTP Server listening on http://127.0.0.1:8080"),
            QWLogLineParser.parse(id: 2, line: "[2026-12-16 20:00:02] INFO  Loaded Metal 4 decision sidecar 'Nemotron-3.5-Decision-8B-QWP_8'"),
            QWLogLineParser.parse(id: 3, line: "[2026-12-16 20:00:03] HTTP  POST /v1/decisions -> 200 OK | 138.2 ms"),
            QWLogLineParser.parse(id: 4, line: "[2026-12-16 20:00:04] WARN  Warm RAM cache nearing 90% capacity"),
            QWLogLineParser.parse(id: 5, line: "[2026-12-16 20:00:05] ERROR Client closed SSE stream early")
        ]
        try renderWindowSnapshot(
            LogViewerWindow(telemetry: telemetry),
            size: NSSize(width: 720, height: 460),
            filename: "menubar_log_viewer_2x.png"
        )
        try renderWindowSnapshot(
            SoftwareUpdateView(telemetry: telemetry),
            size: NSSize(width: 500, height: 380),
            filename: "menubar_software_update_2x.png"
        )
        var narrowSettings = QWServerSettings()
        narrowSettings.decisionModelPackPath = "/tmp/d1-omni-600M.aimodel"
        let narrowTelemetry = TelemetryObservable(
            startServices: false, enableAutoLifecycle: false, initialSettings: narrowSettings
        )
        narrowTelemetry.connection = .connected
        narrowTelemetry.engineState = .serverUp(isLoaded: true)
        try renderWindowSnapshot(
            SettingsView(telemetry: narrowTelemetry, initialTab: .logging),
            size: NSSize(width: 660, height: 480),
            filename: "settings_logging_narrow_660_2x.png"
        )
        try renderWindowSnapshot(
            SettingsView(telemetry: narrowTelemetry, initialTab: .model),
            size: NSSize(width: 660, height: 740),
            filename: "settings_model_narrow_660_2x.png"
        )
    }

    @MainActor
    private func renderWindowSnapshot<V: View>(_ view: V, size: NSSize, filename: String) throws {
        let hosting = NSHostingView(rootView: view)
        hosting.appearance = NSAppearance(named: .darkAqua)
        hosting.wantsLayer = true
        hosting.frame = NSRect(origin: .zero, size: size)
        hosting.layoutSubtreeIfNeeded()
        XCTAssertEqual(hosting.bounds.width, size.width, accuracy: 0.5)
        if let snapDir = ProcessInfo.processInfo.environment["QWG_SNAPSHOT_DIR"], !snapDir.isEmpty {
            let dirURL = URL(fileURLWithPath: snapDir, isDirectory: true)
            try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
            let window = NSWindow(
                contentRect: NSRect(origin: .zero, size: size),
                styleMask: [.borderless],
                backing: .buffered,
                defer: false
            )
            window.appearance = NSAppearance(named: .darkAqua)
            window.isReleasedWhenClosed = false
            window.contentView = hosting
            window.layoutIfNeeded()
            hosting.layoutSubtreeIfNeeded()
            try write2xPNG(of: hosting, size: size, to: dirURL.appendingPathComponent(filename))
            window.close()
        }
    }

    @MainActor
    private func write2xPNG(of view: NSView, size: NSSize, to url: URL) throws {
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
        view.cacheDisplay(in: view.bounds, to: rep)
        if let png = rep.representation(using: .png, properties: [:]) {
            try png.write(to: url)
        }
    }
}
