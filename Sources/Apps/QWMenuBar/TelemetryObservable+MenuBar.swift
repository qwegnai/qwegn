// TelemetryObservable+MenuBar.swift — Customizable menu bar telemetry persistence and title

import AppKit
import Foundation
import QWServer

extension TelemetryObservable {
    private static let menuBarMetricsDefaultsKey = "qwg.ui.menuBarMetrics"
    private static let hideSpeedsWhenIdleDefaultsKey = "qwg.ui.hideMenuBarSpeedsWhenIdle"
    private static let legacyShowThroughputDefaultsKey = "qwg.ui.showMenuBarThroughput"

    static func loadEnabledMenuBarMetrics() -> Set<QWMenuBarMetric> {
        let defaults = UserDefaults.standard
        if let rawList = defaults.stringArray(forKey: menuBarMetricsDefaultsKey) {
            return Set(rawList.compactMap(QWMenuBarMetric.init(rawValue:)))
        }
        if let legacy = defaults.object(forKey: legacyShowThroughputDefaultsKey) as? Bool {
            return legacy ? [.decodeSpeed] : []
        }
        return [.decodeSpeed]
    }

    static func loadHideMenuBarSpeedsWhenIdle() -> Bool {
        UserDefaults.standard.object(forKey: hideSpeedsWhenIdleDefaultsKey) as? Bool ?? false
    }

    func persistMenuBarMetrics() {
        let ordered = QWMenuBarMetric.allCases
            .filter { enabledMenuBarMetrics.contains($0) }
            .map(\.rawValue)
        UserDefaults.standard.set(ordered, forKey: Self.menuBarMetricsDefaultsKey)
        UserDefaults.standard.set(
            enabledMenuBarMetrics.contains(.decodeSpeed) || enabledMenuBarMetrics.contains(.prefillSpeed),
            forKey: Self.legacyShowThroughputDefaultsKey
        )
    }

    func persistHideMenuBarSpeedsWhenIdle() {
        UserDefaults.standard.set(hideMenuBarSpeedsWhenIdle, forKey: Self.hideSpeedsWhenIdleDefaultsKey)
    }

    /// Full status item readout matching the user's selected menu bar metrics.
    public var menuBarStatusTitle: String? {
        QWMenuBarStatusFormatter.statusTitle(
            dashboard: dashboard,
            isConnected: isConnected,
            enabledMetrics: enabledMenuBarMetrics,
            hideSpeedsWhenIdle: hideMenuBarSpeedsWhenIdle
        )
    }

    public func isMenuBarMetricEnabled(_ metric: QWMenuBarMetric) -> Bool {
        enabledMenuBarMetrics.contains(metric)
    }

    public func setMenuBarMetric(_ metric: QWMenuBarMetric, enabled: Bool) {
        if enabled {
            enabledMenuBarMetrics.insert(metric)
        } else {
            enabledMenuBarMetrics.remove(metric)
        }
    }

    public func openWebDashboard(tab: String, filter: String? = nil) {
        var path = "/ui?tab=\(tab)"
        if let filter, !filter.isEmpty {
            path += "&filter=\(filter)"
        }
        guard let url = serverURL(path: path) else { return }
        NSWorkspace.shared.open(url)
    }

    public func switchDecisionModel(to model: DiscoveredModel) {
        let packRef = model.packPath.isEmpty ? model.name : model.packPath
        let effectiveUnit = (settings.decisionComputeUnit.lowercased() == "ane" && !model.isCoreAIBundle)
            ? "auto"
            : settings.decisionComputeUnit
        let effectiveVision = model.hasVision && settings.decisionLoadVision
        loadDecisionSidecar(
            packPath: packRef,
            computeUnit: effectiveUnit,
            loadVision: effectiveVision,
            persist: true
        )
    }

    public func loadConfiguredDecisionSidecar() {
        loadDecisionSidecar(packPath: nil, computeUnit: nil, loadVision: nil, persist: false)
    }

    public func loadDecisionSidecar(
        packPath: String?,
        computeUnit: String? = nil,
        loadVision: Bool? = nil,
        persist: Bool = false
    ) {
        guard isConnected,
              var req = authorizedRequest(path: "/v1/decisions/model/load", method: "POST", timeoutInterval: 120.0) else {
            return
        }
        var payload: [String: Any] = ["persist": persist]
        if let packPath, !packPath.isEmpty { payload["pack_path"] = packPath }
        if let computeUnit, !computeUnit.isEmpty { payload["compute_unit"] = computeUnit }
        if let loadVision { payload["load_vision"] = loadVision }
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try? JSONSerialization.data(withJSONObject: payload)
        let request = req
        isDecisionTransitioning = true
        Task {
            defer { self.isDecisionTransitioning = false }
            do {
                let (data, res) = try await URLSession.shared.data(for: request)
                guard let http = res as? HTTPURLResponse, http.statusCode == 200 else {
                    let code = (res as? HTTPURLResponse)?.statusCode ?? 0
                    self.fail("Decision model load failed (HTTP \(code)): \(Self.responseDetail(data))")
                    return
                }
                if persist, let packPath, !packPath.isEmpty {
                    self.settings.decisionModelPackPath = packPath
                }
                self.lastError = nil
                self.lastErrorPhase = nil
                self.fetchDashboard()
                self.fetchHttpEngineInfo()
                QWServerLogger.shared.log(.info, "Decision model loaded via API.")
            } catch {
                self.fail("Decision model load failed: \(error.localizedDescription)")
            }
        }
    }

    public func unloadDecisionSidecar(clearDefault: Bool = false) {
        guard var req = authorizedRequest(path: "/v1/decisions/model/unload", method: "POST", timeoutInterval: 15.0) else {
            return
        }
        if clearDefault {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: ["clear_default": true])
        }
        let request = req
        isDecisionTransitioning = true
        Task {
            defer { self.isDecisionTransitioning = false }
            do {
                let (data, res) = try await URLSession.shared.data(for: request)
                guard let http = res as? HTTPURLResponse, http.statusCode == 200 else {
                    let code = (res as? HTTPURLResponse)?.statusCode ?? 0
                    self.fail("Decision model unload failed (HTTP \(code)): \(Self.responseDetail(data))")
                    return
                }
                if clearDefault {
                    self.settings.decisionModelPackPath = ""
                }
                self.fetchDashboard()
                QWServerLogger.shared.log(.info, "Decision sidecar unloaded via API.")
            } catch {
                self.fail("Decision model unload failed: \(error.localizedDescription)")
            }
        }
    }
}
