// SettingsView+FanHelper.swift — Fan Helper LaunchDaemon status and setup actions.
// Drives one-click elevation/SMAppService setup from Settings -> Performance
// so users can unlock Pre-Spin and Max Blast without running Qwegn as root.

import AppKit
import QWSMCHelper
import ServiceManagement
import SwiftUI

public enum QWFanHelperPromptPolicy {
    public static func shouldPromptOnCoolingPolicyChange(
        newPolicy: String,
        needsEnablement: Bool,
        isUpdating: Bool,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        if environment["XCTestConfigurationFilePath"] != nil { return false }
        guard newPolicy == "proactive" || newPolicy == "max" else { return false }
        guard !isUpdating else { return false }
        return needsEnablement
    }
}

extension SettingsView {
    func promptEnableFanHelperIfNeeded(for newPolicy: String) {
        let needsEnablement = fanHelperStatus == .notInstalled || fanHelperStatus == .installedNotRunning
        guard QWFanHelperPromptPolicy.shouldPromptOnCoolingPolicyChange(
            newPolicy: newPolicy,
            needsEnablement: needsEnablement,
            isUpdating: isUpdatingFanHelper
        ) else {
            return
        }
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = "Enable Fan Control Helper?"
        alert.informativeText = "Pre-Spin and Max Blast require the opt-in Fan Helper daemon to adjust Apple Silicon fan speeds without running Qwegn as root (includes a 15 s safety watchdog).\n\nEnable Fan Helper now?"
        alert.addButton(withTitle: "Enable Fan Helper")
        alert.addButton(withTitle: "Not Now")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        enableFanHelper()
    }
    func refreshFanHelperStatus() {
        Task { @MainActor in
            let status = await Task.detached(priority: .utility) {
                QWSMCHelperManager.currentStatus()
            }.value
            fanHelperStatus = status
        }
    }

    func enableFanHelper() {
        guard !isUpdatingFanHelper else { return }
        isUpdatingFanHelper = true
        fanHelperMessage = nil
        Task { @MainActor in
            defer { isUpdatingFanHelper = false }
            do {
                let status = try await Task.detached(priority: .userInitiated) {
                    try QWSMCHelperManager.enableFromApp()
                }.value
                fanHelperStatus = status
                if status == .requiresApproval {
                    fanHelperMessage = "Approve Qwegn in System Settings -> Login Items to finish setup."
                } else {
                    telemetry.fetchDashboard()
                }
            } catch {
                fanHelperStatus = await Task.detached(priority: .utility) {
                    QWSMCHelperManager.currentStatus()
                }.value
                fanHelperMessage = error.localizedDescription
            }
        }
    }

    func disableFanHelper() {
        guard !isUpdatingFanHelper else { return }
        isUpdatingFanHelper = true
        fanHelperMessage = nil
        Task { @MainActor in
            defer { isUpdatingFanHelper = false }
            do {
                let status = try await Task.detached(priority: .userInitiated) {
                    try QWSMCHelperManager.disableFromApp()
                }.value
                fanHelperStatus = status
                telemetry.fetchDashboard()
            } catch {
                fanHelperStatus = await Task.detached(priority: .utility) {
                    QWSMCHelperManager.currentStatus()
                }.value
                fanHelperMessage = error.localizedDescription
            }
        }
    }

    func openLoginItemsSettings() {
        SMAppService.openSystemSettingsLoginItems()
    }

    var fanHelperDotColor: Color {
        switch fanHelperStatus {
        case .active: return TelemetryTheme.active
        case .requiresApproval, .installedNotRunning: return TelemetryTheme.warning
        case .notInstalled: return TelemetryTheme.unknown
        }
    }

    var fanHelperStatusLabel: String {
        switch fanHelperStatus {
        case .active: return "Fan Helper: Active (/var/run/qwg-smc.sock)"
        case .requiresApproval: return "Fan Helper: Approval needed in Login Items"
        case .installedNotRunning: return "Fan Helper: Installed (not running)"
        case .notInstalled: return "Fan Helper: Not installed"
        }
    }
}
