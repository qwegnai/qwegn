// TelemetryObservable.swift — Central state store and engine lifecycle coordinator

import AppKit
import Darwin
import Foundation
import Observation
import QWCore
import QWQuant
import QWServer

/// Cached LSA sidecar detection state populated off `@MainActor`.
public struct QWCachedLSASidecarStatus: Sendable, Equatable {
    public let hasSidecar: Bool
    public let statusText: String

    public init(hasSidecar: Bool, statusText: String) {
        self.hasSidecar = hasSidecar
        self.statusText = statusText
    }
}

@MainActor
@Observable
public final class TelemetryObservable {
    public var engineState: EngineState = .stopped
    public var engineInfo: QWEngineInfoResponse?
    public var dashboard: QWDashboardViewModel?
    public var connection: ConnectionState = .unknown
    public var lastError: String?
    public var engineVersion: String = QWVersion.current
    public var isStartingProcess: Bool = false
    public var isDaemonTransitioning: Bool = false
    public var isModelTransitioning: Bool = false
    public var isDecisionTransitioning: Bool = false
    public var modelLoadedOnStart: Bool = false
    public var recentLogs: [String] = []
    public var logEntries: [QWLogEntry] = []
    public var isLogStreamConnected: Bool = false
    public var settings: QWServerSettings
    public var discoveredModels: [DiscoveredModel] = []
    public var discoveredDrafterModels: [DiscoveredModel] = []
    public var cachedPrimaryDescriptors: [String: QWModelDescriptor] = [:]
    public var cachedLSASidecarStatusByKey: [String: QWCachedLSASidecarStatus] = [:]
    public var cachedDrafterMaxDrafts: [String: Int] = [:]
    public var cachedContextEstimates: [String: QWContextMemoryEstimate] = [:]
    public var parentPidWatchdogArmed: Bool = false
    public var serverAppliedSettings: QWServerSettings?
    public let updater: QWUpdateController
    public var enabledMenuBarMetrics: Set<QWMenuBarMetric> {
        didSet { persistMenuBarMetrics() }
    }
    public var hideMenuBarSpeedsWhenIdle: Bool {
        didSet { persistHideMenuBarSpeedsWhenIdle() }
    }

    public var serverPortString: String { String(settings.port) }
    public var isConnected: Bool { connection == .connected }
    public var enginePhase: QWEngineLifecyclePhase? { dashboard?.lifecycle.phase }
    public var isModelLoaded: Bool { dashboard?.lifecycle.phase == .loaded }
    public var contextBudget: Int? { dashboard?.knobs["contextTokens"]?.intValue }

    public var displayedError: String? {
        if let detail = dashboard?.lifecycle.detail { return detail }
        if let sidecarErr = dashboard?.facts?.decisionSidecarFailureDetail, !sidecarErr.isEmpty {
            return sidecarErr
        }
        return lastError
    }

    public var serverStatusText: String {
        switch connection {
        case .unknown: return "Not contacted yet"
        case .disconnected: return "No response"
        case .connected:
            let decisionLoaded = dashboard?.facts?.decisionSidecarLoaded == true
            let decisionLoading = isDecisionTransitioning || dashboard?.facts?.decisionSidecarStatus == "loading"
            switch enginePhase {
            case .some(.loaded): return decisionLoaded ? "Loaded · Dual-Slot" : "Loaded"
            case .some(.loading): return "Loading"
            case .some(.unloading): return "Unloading"
            case .some(.failed): return "Failed"
            case .some(.unloaded):
                if decisionLoading { return "Loading Decision" }
                return decisionLoaded ? "Decision Ready" : "Unloaded"
            case .none: return decisionLoaded ? "Decision Ready" : "Unknown"
            }
        }
    }

    public var menuBarStatusState: MenuBarStatusState {
        let decisionLoaded = dashboard?.facts?.decisionSidecarLoaded == true
        let decisionLoading = isDecisionTransitioning || dashboard?.facts?.decisionSidecarStatus == "loading"
        if engineState.isTransitioning || isDaemonTransitioning || isModelTransitioning {
            return .transitioning
        }
        if case .error = engineState, !isConnected { return .failed }
        guard isConnected else { return .offline }
        switch enginePhase {
        case .some(.loading), .some(.unloading): return .transitioning
        case .some(.failed): return .failed
        case .some(.unloaded), .none:
            if decisionLoading { return .transitioning }
            return decisionLoaded ? .ready : .standby
        case .some(.loaded):
            switch dashboard?.generation {
            case .some(.prefill): return .prefilling
            case .some(.decode): return .decoding
            default: return decisionLoading ? .transitioning : .ready
            }
        }
    }

    public var daemonActionTitle: String {
        isAnyServerRunning ? "Stop Server" : "Start Server"
    }

    public var daemonActionIcon: String {
        isAnyServerRunning ? "power" : "play.fill"
    }

    @ObservationIgnored var pollTimer: Timer?
    @ObservationIgnored var loggerSubscriptionId: UUID?
    @ObservationIgnored var serverProcess: Process?
    @ObservationIgnored var lastKnownServerPid: Int32?
    @ObservationIgnored var nextLogSequence: UInt64 = 1
    @ObservationIgnored var isPopoverVisible: Bool = false
    @ObservationIgnored var isLogWindowVisible: Bool = false
    @ObservationIgnored var dashboardStreamTask: Task<Void, Never>?
    @ObservationIgnored var logStreamTask: Task<Void, Never>?
    @ObservationIgnored var lastDashboardStreamAt: Date?
    @ObservationIgnored
    private var dashboardGeneration: UInt64 = 0
    @ObservationIgnored
    private var engineInfoGeneration: UInt64 = 0
    @ObservationIgnored var startTask: Task<Void, Never>?
    @ObservationIgnored var restartTask: Task<Void, Never>?
    @ObservationIgnored var isRestartingProcess: Bool = false
    @ObservationIgnored var lastErrorPhase: QWEngineLifecyclePhase?
    @ObservationIgnored private var modelDiscoveryTask: Task<Void, Never>?
    @ObservationIgnored private var hasStartedAutoLifecycle = false
    @ObservationIgnored let usesInjectedSettings: Bool
    @ObservationIgnored private var scheduledDescriptorPaths: Set<String> = []
    @ObservationIgnored private var scheduledSidecarKeys: Set<String> = []
    @ObservationIgnored private var scheduledDrafterKeys: Set<String> = []
    @ObservationIgnored private var scheduledEstimateKeys: Set<String> = []
    @ObservationIgnored private var metadataTasks: [String: Task<Void, Never>] = [:]

    public init(
        startServices: Bool = true,
        enableAutoLifecycle: Bool = true,
        initialSettings: QWServerSettings? = nil,
        updateController: QWUpdateController? = nil
    ) {
        let resolvedSettings = initialSettings ?? QWSettingsManager.shared.loadSettings()
        self.usesInjectedSettings = initialSettings != nil
        self.settings = resolvedSettings
        self.discoveredModels = []
        self.engineVersion = QWVersion.current
        self.engineState = .stopped
        self.enabledMenuBarMetrics = Self.loadEnabledMenuBarMetrics()
        self.hideMenuBarSpeedsWhenIdle = Self.loadHideMenuBarSpeedsWhenIdle()
        self.updater = updateController
            ?? QWUpdateController(schedule: QWUpdateCheckSchedule.resolve(resolvedSettings.updateCheckSchedule))
        self.updater.onBeforeAppRelaunch = { [weak self] in
            await self?.stopEngineAsync()
        }

        guard startServices else { return }
        setupLocalLoggerSubscription()
        if enableAutoLifecycle {
            startAutoLifecycle()
        }
    }

    /// Starts model discovery, polling, auto-start evaluation, and update checks once.
    public func startAutoLifecycle() {
        guard !hasStartedAutoLifecycle else { return }
        hasStartedAutoLifecycle = true
        if !usesInjectedSettings {
            self.settings = QWSettingsManager.shared.loadSettings()
        }
        refreshDiscoveredModelsAsync()
        startPolling()
        applyAutoStartDecision()
        updater.startScheduler()
    }

    isolated deinit {
        pollTimer?.invalidate()
        updater.stopScheduler()
        modelDiscoveryTask?.cancel()
        for task in metadataTasks.values {
            task.cancel()
        }
        startTask?.cancel()
        restartTask?.cancel()
        dashboardStreamTask?.cancel()
        logStreamTask?.cancel()
        if let id = loggerSubscriptionId {
            QWServerLogger.shared.unsubscribe(id)
        }
        if let proc = serverProcess, proc.isRunning {
            proc.terminate()
        }
    }

    private func setupLocalLoggerSubscription() {
        for line in QWServerLogger.shared.getRecentLogs() {
            appendLogLine(line)
        }
        self.loggerSubscriptionId = QWServerLogger.shared.subscribe { [weak self] line in
            Task { @MainActor [weak self] in
                self?.appendLogLine(line)
            }
        }
    }

    public func startPolling() {
        fetchDirectOrHttp()
        schedulePollTimer()
    }

    func schedulePollTimer() {
        pollTimer?.invalidate()

        let baseInterval = Double(max(200, settings.telemetryPollIntervalMs)) / 1000.0
        let activeGen = dashboard?.generation == .prefill || dashboard?.generation == .decode
        let needsFastPoll = isPopoverVisible || isLogWindowVisible || activeGen
            || engineState.isTransitioning || enginePhase == .loading || enginePhase == .unloading
        let interval = needsFastPoll ? min(1.0, baseInterval) : max(2.0, baseInterval * 4.0)

        let timer = Timer(timeInterval: interval, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.fetchDirectOrHttp()
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        pollTimer = timer
    }

    public func fetchDirectOrHttp() {
        fetchHttpEngineInfo()
        let streamFresh = dashboardStreamTask != nil
            && lastDashboardStreamAt.map { Date().timeIntervalSince($0) < 0.85 } == true
        if !streamFresh {
            fetchDashboard()
        }
    }

    /// Scans model and drafter directories off `@MainActor` and populates descriptor caches.
    public func refreshDiscoveredModelsAsync(
        completion: (@MainActor ([DiscoveredModel], [DiscoveredModel]) -> Void)? = nil
    ) {
        modelDiscoveryTask?.cancel()
        modelDiscoveryTask = Task { @MainActor [weak self] in
            guard let self else { return }
            let scanned = await Task.detached(priority: .utility) {
                let models = QWServerSettings.scanModelsDirectory()
                let drafters = QWServerSettings.scanDrafterModelsDirectory()
                var descriptors: [String: QWModelDescriptor] = [:]
                for model in models where model.supported && !model.packPath.isEmpty {
                    if let desc = QWServerSettings.loadPrimaryDescriptor(packPath: model.packPath) {
                        descriptors[model.packPath] = desc
                    }
                }
                return (models, drafters, descriptors)
            }.value
            guard !Task.isCancelled else { return }
            self.discoveredModels = scanned.0.filter(\.supported)
            self.discoveredDrafterModels = scanned.1
            for (path, desc) in scanned.2 {
                self.cachedPrimaryDescriptors[path] = desc
                self.scheduledDescriptorPaths.insert(path)
            }
            completion?(scanned.0, scanned.1)
        }
    }

    /// Returns a cached primary model descriptor and schedules background loading if absent.
    public func cachedPrimaryDescriptor(packPath: String) -> QWModelDescriptor? {
        let key = packPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else { return nil }
        if let hit = cachedPrimaryDescriptors[key] { return hit }
        if scheduledDescriptorPaths.insert(key).inserted {
            let taskKey = "desc|\(key)"
            metadataTasks[taskKey]?.cancel()
            metadataTasks[taskKey] = Task { @MainActor [weak self] in
                let desc = await Task.detached(priority: .utility) {
                    QWServerSettings.loadPrimaryDescriptor(packPath: key)
                }.value
                guard let self, !Task.isCancelled else { return }
                if let desc { self.cachedPrimaryDescriptors[key] = desc }
                self.metadataTasks.removeValue(forKey: taskKey)
            }
        }
        return nil
    }

    /// Returns cached `.qlsa` sidecar availability and status text, loading off `@MainActor` on miss.
    public func cachedLSASidecarStatus(packPath: String, explicitPath: String) -> QWCachedLSASidecarStatus? {
        let normPack = packPath.trimmingCharacters(in: .whitespacesAndNewlines)
        let normExplicit = explicitPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normPack.isEmpty || !normExplicit.isEmpty else { return nil }
        let key = "\(normPack)|\(normExplicit)"
        if let hit = cachedLSASidecarStatusByKey[key] { return hit }
        if scheduledSidecarKeys.insert(key).inserted {
            let taskKey = "lsa|\(key)"
            metadataTasks[taskKey]?.cancel()
            metadataTasks[taskKey] = Task { @MainActor [weak self] in
                let status: QWCachedLSASidecarStatus = await Task.detached(priority: .utility) {
                    let explicitArg = normExplicit.isEmpty ? nil : normExplicit
                    guard let url = QWLSAConfig.resolveSidecarURL(
                        packPath: normPack, explicitSidecarPath: explicitArg
                    ) else {
                        return QWCachedLSASidecarStatus(
                            hasSidecar: false,
                            statusText: "No .qlsa sidecar detected (Auto uses in-memory Weight-SVD)"
                        )
                    }
                    if let desc = QWServerSettings.loadPrimaryDescriptor(packPath: normPack),
                       let info = try? QWLSASidecar.peekInfo(url: url, descriptor: desc) {
                        let matchNote = info.geometryMatches ? "verified" : "digest mismatch"
                        return QWCachedLSASidecarStatus(
                            hasSidecar: true,
                            statusText: "Detected \(url.lastPathComponent) [\(info.method), d=\(info.indexDim), \(matchNote)]"
                        )
                    }
                    return QWCachedLSASidecarStatus(hasSidecar: true, statusText: "Detected \(url.lastPathComponent)")
                }.value
                guard let self, !Task.isCancelled else { return }
                self.cachedLSASidecarStatusByKey[key] = status
                self.metadataTasks.removeValue(forKey: taskKey)
            }
        }
        return nil
    }

    /// Returns cached drafter `maxDrafts`, inferring from disk off `@MainActor` on cache miss.
    public func cachedMaxDrafts(forDrafterPackPath path: String) -> Int? {
        let key = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else { return nil }
        if let hit = cachedDrafterMaxDrafts[key] { return hit }
        if scheduledDrafterKeys.insert(key).inserted {
            let taskKey = "draft|\(key)"
            metadataTasks[taskKey]?.cancel()
            metadataTasks[taskKey] = Task { @MainActor [weak self] in
                let maxD = await Task.detached(priority: .utility) {
                    QWServerSettings.inferDrafterBackendAndMaxDrafts(packPath: key).maxDrafts
                }.value
                guard let self, !Task.isCancelled else { return }
                self.cachedDrafterMaxDrafts[key] = maxD
                self.metadataTasks.removeValue(forKey: taskKey)
            }
        }
        return nil
    }

    /// Returns cached context memory estimate, computing off `@MainActor` on cache miss.
    public func cachedContextEstimate(
        for settings: QWServerSettings,
        descriptor: QWModelDescriptor?
    ) -> QWContextMemoryEstimate? {
        let rawPath = settings.modelPackPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !rawPath.isEmpty || !settings.modelName.isEmpty else { return nil }
        let key = [
            settings.modelName, rawPath, settings.kvMode.lowercased(),
            "\(settings.maxContext)", "\(settings.speculativeDecodingEnabled)",
            "\(settings.mtpDrafts)", settings.mtpBackend.lowercased(),
            "\(settings.prefillChunkSize)", descriptor?.geometryDigestV3Hex ?? "none"
        ].joined(separator: "|")
        if let hit = cachedContextEstimates[key] { return hit }
        if scheduledEstimateKeys.insert(key).inserted {
            let taskKey = "est|\(key)"
            metadataTasks[taskKey]?.cancel()
            metadataTasks[taskKey] = Task { @MainActor [weak self] in
                let est = await Task.detached(priority: .utility) {
                    settings.estimateContextMemory(for: descriptor)
                }.value
                guard let self, !Task.isCancelled else { return }
                if let est { self.cachedContextEstimates[key] = est }
                self.metadataTasks.removeValue(forKey: taskKey)
            }
        }
        return nil
    }

    public func invalidateLSASidecarCache() {
        cachedLSASidecarStatusByKey.removeAll()
        scheduledSidecarKeys.removeAll()
    }

    public func invalidateModelMetadataCache() {
        cachedPrimaryDescriptors.removeAll()
        cachedLSASidecarStatusByKey.removeAll()
        cachedDrafterMaxDrafts.removeAll()
        cachedContextEstimates.removeAll()
        scheduledDescriptorPaths.removeAll()
        scheduledSidecarKeys.removeAll()
        scheduledDrafterKeys.removeAll()
        scheduledEstimateKeys.removeAll()
    }

    /// Fetches the published dashboard view model directly from the server.
    public func fetchDashboard() {
        guard let req = authorizedRequest(path: "/v1/dashboard", timeoutInterval: 1.5) else {
            connection = .disconnected
            dashboard = nil
            stopDashboardStream()
            return
        }
        dashboardGeneration &+= 1
        let generation = dashboardGeneration
        Task {
            do {
                let (data, res) = try await URLSession.shared.data(for: req)
                guard let http = res as? HTTPURLResponse, http.statusCode == 200 else {
                    guard generation == dashboardGeneration else { return }
                    self.dashboard = nil
                    self.connection = .disconnected
                    self.stopStreamsOnDisconnect()
                    return
                }
                let decoder = JSONDecoder()
                decoder.dateDecodingStrategy = .iso8601
                let model = try decoder.decode(QWDashboardViewModel.self, from: data)
                guard generation == dashboardGeneration else { return }
                self.applyDashboardModel(model, fromStream: false)
            } catch {
                guard generation == dashboardGeneration else { return }
                self.dashboard = nil
                self.connection = .disconnected
                self.stopStreamsOnDisconnect()
            }
        }
    }

    func applyDashboardModel(_ model: QWDashboardViewModel, fromStream: Bool = false) {
        if !fromStream,
           self.connection == .connected,
           let currentAt = self.dashboard?.sampledAt,
           model.sampledAt < currentAt {
            return
        }
        let wasActive = self.dashboard?.generation == .prefill || self.dashboard?.generation == .decode
        if fromStream {
            self.lastDashboardStreamAt = Date()
        }
        self.dashboard = model
        self.connection = .connected
        if let failed = self.lastErrorPhase, failed != model.lifecycle.phase {
            self.lastError = nil
            self.lastErrorPhase = nil
        }
        syncStreamsToVisibility()
        let isActive = model.generation == .prefill || model.generation == .decode
        if wasActive != isActive {
            schedulePollTimer()
        }
    }

    public func fetchHttpEngineInfo() {
        guard let req = authorizedRequest(path: "/v1/engine/info", timeoutInterval: 1.0) else { return }
        engineInfoGeneration &+= 1
        let generation = engineInfoGeneration
        Task {
            do {
                let (data, res) = try await URLSession.shared.data(for: req)
                guard let http = res as? HTTPURLResponse, http.statusCode == 200 else {
                    guard generation == engineInfoGeneration else { return }
                    self.applyUnreachableState()
                    return
                }
                let info = try JSONDecoder().decode(QWEngineInfoResponse.self, from: data)
                guard generation == engineInfoGeneration else { return }
                self.engineInfo = info
                self.engineVersion = info.version
                if let pid = info.pid, let p32 = Int32(exactly: pid), p32 > 0 {
                    self.lastKnownServerPid = p32
                }
                if !self.engineState.isTransitioning {
                    self.engineState = .serverUp(isLoaded: info.parameters.isLoaded)
                }
            } catch {
                guard generation == engineInfoGeneration else { return }
                self.applyUnreachableState()
                self.engineInfo = nil
            }
        }
    }

    /// Persists settings to disk and pushes live keys to the running daemon.
    public func saveSettings(_ newSettings: QWServerSettings) throws {
        try QWSettingsManager.shared.saveSettings(newSettings)
        self.settings = QWSettingsManager.shared.loadSettings()
        self.serverAppliedSettings?.loadVision = self.settings.loadVision
        QWServerLogger.shared.configureFileSink(path: self.settings.expandedLogFilePath)
        if isConnected {
            Task { @MainActor [weak self] in
                await self?.pushLiveSettingsToServer()
            }
        }
        startPolling()
        applyAutoStartDecision()
        updater.updateSchedule(QWUpdateCheckSchedule.resolve(self.settings.updateCheckSchedule))
    }

    /// Saves settings and awaits live server validation before returning.
    public func saveSettingsAndValidateLive(_ newSettings: QWServerSettings) async throws {
        try QWSettingsManager.shared.saveSettings(newSettings)
        self.settings = QWSettingsManager.shared.loadSettings()
        self.serverAppliedSettings?.loadVision = self.settings.loadVision
        QWServerLogger.shared.configureFileSink(path: self.settings.expandedLogFilePath)
        if isConnected {
            try await pushLiveSettingsThrowing()
        }
        startPolling()
        applyAutoStartDecision()
        updater.updateSchedule(QWUpdateCheckSchedule.resolve(self.settings.updateCheckSchedule))
    }
}
