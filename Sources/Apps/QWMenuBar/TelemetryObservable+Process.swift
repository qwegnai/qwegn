// TelemetryObservable+Process.swift — Server process lifecycle, health attach, and model load/unload controls.

import AppKit
import Darwin
import Foundation
import QWCore
import QWServer

extension TelemetryObservable {
    var serverProcessIsAlive: Bool {
        if let proc = serverProcess, proc.isRunning { return true }
        if let lockPid = QWEngineInstanceLock.runningEnginePID(), lockPid > 0,
           Self.isVerifiedQWGProcess(pid: lockPid) {
            lastKnownServerPid = lockPid
            return true
        }
        guard let pid = lastKnownServerPid, pid > 0,
              kill(pid, 0) == 0,
              Self.isVerifiedQWGProcess(pid: pid) else {
            return false
        }
        return true
    }

    func applyUnreachableState() {
        guard !self.engineState.isTransitioning else { return }
        let liveness = QWServerLifecycleRules.liveness(
            answered: false,
            processAlive: self.serverProcessIsAlive
        )
        self.engineState = liveness == .gone ? .stopped : .error("Server not responding")
    }

    public func pendingServerRestartKeys(for candidate: QWServerSettings) -> [String] {
        guard let applied = serverAppliedSettings else { return [] }
        return QWSettingsCoherence.pendingServerRestartKeys(from: applied, to: candidate)
    }

    func applyAutoStartDecision() {
        let supervisedOrConnected = engineState.isRunningOrUp
            || engineState == .starting
            || isConnected
            || (serverProcess?.isRunning == true)
        let decision = QWSettingsCoherence.startDecision(
            autoStartServer: settings.autoStartServer,
            serverRunning: supervisedOrConnected
        )
        if decision == .start {
            startEngine()
        }
    }

    public func toggleDaemon() {
        if isAnyServerRunning {
            stopEngine()
        } else {
            startEngine()
        }
    }

    public func openWebDashboard() {
        guard let url = serverURL(path: "/ui") else { return }
        NSWorkspace.shared.open(url)
    }

    func resolveUnhealthyAttach(pid: Int32, processAlive: Bool) {
        connection = .disconnected
        isStartingProcess = false
        if processAlive {
            let msg = "Attached qwg daemon (PID \(pid)) failed health check"
            engineState = .error(msg)
            fail(msg)
        } else {
            if lastKnownServerPid == pid {
                lastKnownServerPid = nil
            }
            engineState = .stopped
        }
    }

    private func awaitAttachedDaemonHealth(pid: Int32) async -> Bool {
        for _ in 0..<50 {
            if Task.isCancelled { return false }
            if await self.checkServerHealth() {
                self.fetchHttpEngineInfo()
                self.fetchDashboard()
                self.engineState = .serverUp(isLoaded: self.engineInfo?.parameters.isLoaded ?? false)
                self.connection = .connected
                return true
            }
            if QWEngineInstanceLock.runningEnginePID() == nil || !Self.isVerifiedQWGProcess(pid: pid) {
                return false
            }
            try? await Task.sleep(nanoseconds: 200_000_000)
        }
        return false
    }

    public func startEngine() {
        if engineState.isRunningOrUp || engineState.isTransitioning || startTask != nil { return }
        engineState = .starting
        isStartingProcess = true
        isDaemonTransitioning = true

        startTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                self.startTask = nil
                self.isDaemonTransitioning = false
            }

            if !self.usesInjectedSettings {
                self.settings = QWSettingsManager.shared.loadSettings()
            }

            if await self.checkServerHealth() {
                self.fetchHttpEngineInfo()
                self.fetchDashboard()
                self.engineState = .serverUp(isLoaded: self.engineInfo?.parameters.isLoaded ?? false)
                self.connection = .connected
                self.isStartingProcess = false
                self.parentPidWatchdogArmed = false
                self.serverAppliedSettings = self.settings
                return
            }

            if let existingPid = QWEngineInstanceLock.runningEnginePID(), existingPid > 0,
               Self.isVerifiedQWGProcess(pid: existingPid) {
                self.lastKnownServerPid = existingPid
                QWServerLogger.shared.log(.info, "Attached to existing qwg daemon (PID \(existingPid)).")
                let healthy = await self.awaitAttachedDaemonHealth(pid: existingPid)
                if healthy {
                    self.isStartingProcess = false
                    self.parentPidWatchdogArmed = false
                    self.serverAppliedSettings = self.settings
                    return
                }
                let alive = QWEngineInstanceLock.runningEnginePID() != nil
                    && Self.isVerifiedQWGProcess(pid: existingPid)
                if alive {
                    self.resolveUnhealthyAttach(pid: existingPid, processAlive: true)
                    self.parentPidWatchdogArmed = false
                    self.serverAppliedSettings = self.settings
                    return
                }
                if self.lastKnownServerPid == existingPid {
                    self.lastKnownServerPid = nil
                }
                QWServerLogger.shared.log(.info, "Previous qwg process (PID \(existingPid)) exited; launching fresh engine…")
            }

            guard let binaryPath = self.findQWGBinary() else {
                QWServerLogger.shared.log(.error, "Cannot start engine: 'qwg' binary not found.")
                self.engineState = .error("Binary not found")
                self.isStartingProcess = false
                return
            }

            let fellBack = self.resolveConfiguredPackFallbackIfMissing()
            do {
                try self.settings.validateBeforeLaunch()
            } catch {
                QWServerLogger.shared.log(.warn, "Pre-launch model validation warning: \(error). Starting server in resilient mode…")
            }

            self.modelLoadedOnStart = false
            let configURL = QWSettingsManager.defaultSettingsFileURL
            if !FileManager.default.fileExists(atPath: configURL.path) || fellBack {
                try? QWSettingsManager.shared.saveSettings(self.settings)
            }
            let configPath = configURL.path
            QWServerLogger.shared.log(.info, "Starting engine via \(binaryPath) --config \(configPath)…")

            let watchdogArguments = QWServerLifecycleRules.parentPidArguments(
                keepServerRunningAfterQuit: self.settings.keepServerRunningAfterQuit,
                parentPid: ProcessInfo.processInfo.processIdentifier
            )
            self.parentPidWatchdogArmed = !watchdogArguments.isEmpty
            self.serverAppliedSettings = self.settings

            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: binaryPath)
            proc.arguments = ["serve", "--config", configPath] + watchdogArguments
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = pipe
            let buffer = ChildPipeLineBuffer()
            attachChildPipe(pipe, buffer: buffer)

            proc.terminationHandler = { [weak self] p in
                pipe.fileHandleForReading.readabilityHandler = nil
                buffer.flush { line in
                    QWServerLogger.shared.logChildOutputLine(line)
                }
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.serverProcess = nil
                    self.isStartingProcess = false
                    self.isDaemonTransitioning = false
                    self.modelLoadedOnStart = false
                    if self.lastKnownServerPid == p.processIdentifier {
                        self.lastKnownServerPid = nil
                    }
                    if self.engineState != .stopping && p.terminationStatus != 0 {
                        self.engineState = .error("Exited with code \(p.terminationStatus)")
                    } else {
                        self.engineState = .stopped
                    }
                    self.connection = .disconnected
                    self.stopStreamsOnDisconnect()
                    QWServerLogger.shared.log(.warn, "Engine process exited with code \(p.terminationStatus)")
                }
            }

            do {
                try proc.run()
                self.serverProcess = proc
                var running = false
                for _ in 0..<30 {
                    if Task.isCancelled { break }
                    try? await Task.sleep(nanoseconds: 500_000_000)
                    if await self.checkServerHealth() { running = true; break }
                    if let p = self.serverProcess, !p.isRunning { break }
                }
                if running {
                    self.fetchHttpEngineInfo()
                    self.fetchDashboard()
                    self.engineState = .serverUp(isLoaded: self.engineInfo?.parameters.isLoaded ?? false)
                    self.connection = .connected
                    self.isStartingProcess = false
                    self.modelLoadedOnStart = self.engineInfo?.parameters.isLoaded ?? false
                    self.syncStreamsToVisibility()
                    QWServerLogger.shared.log(.info, "Engine running at \(self.settings.host):\(self.settings.port)")
                } else {
                    if self.engineState == .starting {
                        self.engineState = .error("Health check timed out")
                    }
                    self.isStartingProcess = false
                }
            } catch {
                pipe.fileHandleForReading.readabilityHandler = nil
                proc.terminationHandler = nil
                try? pipe.fileHandleForWriting.close()
                try? pipe.fileHandleForReading.close()
                self.engineState = .error(error.localizedDescription)
                self.isStartingProcess = false
                QWServerLogger.shared.log(.error, "Failed to launch qwg: \(error.localizedDescription)")
            }
        }
    }

    public func stopEngine() {
        modelLoadedOnStart = false
        Task { @MainActor in await self.stopEngineAsync() }
    }

    /// Restarts the `qwg serve` daemon process so startup settings take effect.
    public func restartServerProcess() {
        guard !isRestartingProcess, !isDaemonTransitioning, restartTask == nil else { return }
        isRestartingProcess = true
        isDaemonTransitioning = true
        restartTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                self.isRestartingProcess = false
                self.isDaemonTransitioning = false
                self.restartTask = nil
            }
            _ = self.resolveConfiguredPackFallbackIfMissing()
            do {
                try self.settings.validateBeforeLaunch()
            } catch {
                QWServerLogger.shared.log(.warn, "Model / Drafter validation warning during restart: \(error). Restarting server in resilient mode…")
            }
            await self.stopEngineAsync()
            self.isDaemonTransitioning = true
            try? await Task.sleep(nanoseconds: 300_000_000)
            guard !Task.isCancelled else { return }
            self.startEngine()
            await self.startTask?.value
        }
    }

    public var isAnyServerRunning: Bool {
        engineState.isRunningOrUp || engineState == .starting || serverProcessIsAlive || isConnected
    }

    public func unloadModel() {
        guard let req = authorizedRequest(path: "/v1/models/unload", method: "POST", timeoutInterval: 30.0) else { return }
        isModelTransitioning = true
        Task {
            defer { self.isModelTransitioning = false }
            do {
                let (data, res) = try await URLSession.shared.data(for: req)
                guard let http = res as? HTTPURLResponse, http.statusCode == 200 else {
                    let code = (res as? HTTPURLResponse)?.statusCode ?? 0
                    self.fail("Unload failed (HTTP \(code)): \(Self.responseDetail(data))")
                    return
                }
                self.lastError = nil
                self.lastErrorPhase = nil
                self.fetchDashboard()
                QWServerLogger.shared.log(.info, "Model unloaded via API. Server remains active.")
            } catch {
                self.fail("Unload failed: \(error.localizedDescription)")
            }
        }
    }

    public func reloadModel() {
        guard let req = authorizedRequest(path: "/v1/models/load", method: "POST", timeoutInterval: 120.0) else { return }
        isModelTransitioning = true
        Task {
            defer { self.isModelTransitioning = false }
            do {
                let (data, res) = try await URLSession.shared.data(for: req)
                guard let http = res as? HTTPURLResponse, http.statusCode == 200 else {
                    let code = (res as? HTTPURLResponse)?.statusCode ?? 0
                    self.fail("Load failed (HTTP \(code)): \(Self.responseDetail(data))")
                    return
                }
                self.lastError = nil
                self.lastErrorPhase = nil
                self.fetchDashboard()
                QWServerLogger.shared.log(.info, "Model loaded via API.")
            } catch {
                self.fail("Load failed: \(error.localizedDescription)")
            }
        }
    }
}
