// QWHttpServer+Routes.swift — Engine info, dashboard view model, and JSON response helpers.

import Foundation
import Network
import QWCore
import QWEngine
import QWHAL
import QWVision

internal extension QWDeviceCaps {
    var metalFamilyDisplayName: String? {
        if familyApple11 { return "Metal 4 (Apple11)" }
        if familyApple10 { return "Metal 4" }
        if familyApple9 { return "Metal 3.2 (Apple9)" }
        if familyApple8 { return "Metal 3.2 (Apple8)" }
        if familyApple7 { return "Metal 3.2 (Apple7)" }
        return nil
    }
}

extension QWHttpServer {
    func handleEngineInfoRoute(connection: NWConnection) {
        let hw = QWMachineHardwareInfo.current()
        let caps = QWDeviceCaps.current
        let config = self.actor.getConfig()
        let engineState = self.actor.engineState()
        let isLoaded = engineState.isLoaded
        let params = self.actor.getLoadedParamsInfo()

        let metalDevName = caps?.name
        let isTensor = caps?.isMetal4TensorCapable ?? false
        // The Metal family the device really supports, from
        // the probes the HAL made. A device that supports
        // none of them has no version to report.
        let metalVer = caps?.metalFamilyDisplayName
        // The HAL's DRAM bandwidth is a constant from one
        // machine, not a measurement of this one. It is not
        // published as a fact about this host.
        let dramBw: Double? = nil

        let hwFacts = QWEngineInfoResponse.HardwareFacts(
            modelIdentifier: hw.modelIdentifier,
            cpuBrand: hw.cpuBrand,
            physicalCores: hw.physicalCores,
            logicalCores: hw.logicalCores,
            physicalMemoryBytes: hw.physicalMemoryBytes,
            physicalMemoryGB: hw.physicalMemoryGB,
            metalDeviceName: metalDevName,
            metalVersion: metalVer,
            isTensorCapable: isTensor,
            dramBwGBs: dramBw
        )

        let srvParams = QWEngineInfoResponse.ServerParameters(
            modelName: self.actor.getModelName(),
            modelPackPath: config.packPath,
            // The head storage of the resident model. With no
            // model resident there is no head, and a
            // quantization that describes nothing is a claim
            // about nothing.
            headStorage: params?.headStorage,
            contextBudget: config.maxContext,
            kvMode: String(describing: config.kvMode),
            mtpDrafts: config.mtpDrafts,
            mtpBackend: config.mtpBackend,
            gdnPrefillMode: config.gdnPrefill,
            prefillScratchEviction: config.evictPrefillScratch,
            lsaMode: config.lsaConfig.mode.rawValue,
            hostLogicalCores: hw.logicalCores,
            isLoaded: isLoaded
        )

        let cacheInfo = QWEngineInfoResponse.CacheConfigInfo(
            warmLimitBytes: config.cacheConfig.warmByteLimit,
            ssdLimitBytes: config.cacheConfig.ssdByteLimit,
            cacheDir: config.cacheConfig.cacheDirectory.path
        )

        let snap = QWEngineTelemetryRegistry.shared.snapshot()
        let hwUtil = snap.hardware ?? QWSystemMetricsSampler.shared.sample()
        let info = QWEngineInfoResponse(
            status: engineState.lifecycle.phase.rawValue,
            version: QWVersion.current,
            pid: Int(ProcessInfo.processInfo.processIdentifier),
            hardware: hwFacts,
            parameters: srvParams,
            cacheConfig: cacheInfo,
            hardwareUtilization: hwUtil,
            lifecycle: engineState.lifecycle,
            sources: config.sourceSummary.mapValues { QWKnobSource.normalise($0).rawValue },
            capabilities: engineState.capabilities.map(\.rawValue).sorted(),
            mountedMemoryPack: self.actor.getMountedMemoryPackInfo(),
            activeConnections: self.activeConnectionCount,
            endpoints: [
                "chat": "POST /v1/chat/completions",
                "responses": "POST /v1/responses",
                "completions": "POST /v1/completions",
                "tokenizer_info": "GET /tokenizer_info",
                "tokenize": "POST /tokenize",
                "detokenize": "POST /detokenize",
                "models": "GET /v1/models",
                "metrics": "GET /v1/metrics",
                "metrics_stream": "GET /v1/metrics/stream",
                "logs_stream": "GET /v1/logs/stream",
                "engine_info": "GET /v1/engine/info",
                "decisions": "POST /v1/decisions",
                "decisions_batch": "POST /v1/decisions/batch",
                "systemone": "POST /v1/systemone",
                "systemone_batch": "POST /v1/systemone/batch",
                "qwegn_ask": "POST /v1/qwegn",
                "embeddings": "POST /v1/embeddings",
                "rerank": "POST /v1/rerank",
                "decisions_load": "POST /v1/decisions/model/load",
                "decisions_unload": "POST /v1/decisions/model/unload",
                "decisions_status": "GET /v1/decisions/status",
                "cognitive_audit_claims": "POST /v1/cognitive/audit-claims",
                "mcp": "POST /mcp",
                "memory_packs": "GET /v1/memory/packs",
                "memory_inspect": "POST /v1/memory/inspect",
                "memory_index": "POST /v1/memory/index",
                "memory_mount": "POST /v1/memory/mount",
                "memory_unmount": "POST /v1/memory/unmount",
                "memory_query": "POST /v1/memory/query",
                "memory_artifact_delete": "POST /v1/memory/artifact/delete",
                "restart": "POST /v1/engine/restart",
                "screen_capture": "POST /v1/vision/screen-capture",
                "update": "GET /v1/update",
                "ui": "GET /ui"
            ]
        )
        self.sendJsonResponse(connection, status: 200, object: info)

    }

    /// The published model. The route and the stream publish the same
    /// thing, so a renderer cannot see two truths.
    func dashboardModel() -> QWDashboardViewModel {
        let engineState = self.actor.engineState()
        let config = self.actor.getConfig()
        // A knob the model cannot honour is not offered: the renderer
        // must not be asked to hide what it cannot show.
        let offered = Set(engineState.capabilities)
        let knobs = config.knobValues.filter { id, _ in
            guard let descriptor = QWKnobRegistry.descriptor(id) else { return true }
            guard let capability = descriptor.requiredCapability else { return true }
            return offered.contains(capability)
        }
        return QWDashboardViewModel.build(
            lifecycle: engineState.lifecycle,
            modelId: engineState.loadedModelName,
            capabilities: engineState.capabilities,
            knobs: knobs,
            knobSources: QWKnobSource.sources(from: config.sourceSummary,
                                              for: Array(knobs.keys)),
            facts: self.dashboardFacts(),
            requests: QWRequestRecordStore.shared.recent(QWRequestRecordStore.capacity))
    }

    /// The facts about the machine and the resident model, for the
    /// renderers. A fact nobody could establish is absent.
    func dashboardFacts() -> QWDashboardFacts {
        let params = self.actor.getLoadedParamsInfo()
        let config = self.actor.getConfig()
        let caps = QWDeviceCaps.current
        let hw = QWMachineHardwareInfo.current()
        let metalFamily = caps?.metalFamilyDisplayName
        let mounted = self.actor.getMountedMemoryPackInfo()
        let currentHW = QWSystemMetricsSampler.shared.current()
        let sidecar = self.actor.decisionSidecarStatus()
        let configuredSidecarPath = config.decisionModelPackPath.trimmingCharacters(in: .whitespacesAndNewlines)
        let configuredSidecarName: String? = configuredSidecarPath.isEmpty
            ? nil
            : QWEngineLifecycleActor.Config.derivePackName(from: configuredSidecarPath.expandingTildePath)
        return QWDashboardFacts(
            quantization: params?.headStorage,
            hostLogicalCores: hw.logicalCores,
            gdnPrefillMode: config.gdnPrefill,
            gpuName: caps?.name,
            metalFamily: metalFamily,
            physicalMemoryGB: hw.physicalMemoryBytes > 0 ? hw.physicalMemoryGB : nil,
            lsaMode: config.lsaConfig.mode.rawValue,
            mountedMemoryPack: mounted.map { "\($0.packName) (\($0.enforcedKVMode.uppercased()))" },
            mountedMemoryPackRoot: mounted?.rootPath,
            mountedMemoryPackFiles: mounted?.fileCount,
            mountedMemoryPackTokens: mounted?.tokenCount,
            mountedMemoryPackDelta: mounted?.modifiedFileCount,
            mountedMemoryPackKV: mounted?.enforcedKVMode,
            coolingPolicy: QWFanController.shared.currentPolicy.rawValue,
            fanControlStatus: currentHW.fanControlStatus,
            decisionSidecarLoaded: sidecar.loaded,
            decisionSidecarModel: sidecar.loaded ? sidecar.modelName : nil,
            decisionSidecarBackend: sidecar.loaded ? sidecar.backendKind : nil,
            decisionSidecarComputeUnit: sidecar.loaded ? sidecar.computeUnit : nil,
            decisionSidecarBytes: sidecar.loaded ? sidecar.estimatedBytes : nil,
            decisionSidecarTotalRequests: sidecar.loaded ? sidecar.totalRequests : nil,
            decisionSidecarMeanLatencyMs: sidecar.loaded ? sidecar.meanLatencyMs : nil,
            decisionSidecarVision: sidecar.loaded ? sidecar.visionEnabled : nil,
            decisionSidecarArchetype: sidecar.loaded ? sidecar.archetype : nil,
            decisionSidecarPromptTokens: sidecar.loaded ? sidecar.totalPromptTokens : nil,
            decisionSidecarMaxContext: sidecar.loaded ? sidecar.maxContextLength : nil,
            decisionSidecarSupportedKinds: sidecar.loaded ? sidecar.supportedKinds : nil,
            decisionSidecarSupportsPacked: sidecar.loaded
                ? sidecar.capabilities.map { $0.supportsIsolatedPacking || $0.supportsCoupledPacking }
                : nil,
            decisionSidecarStatus: sidecar.status,
            decisionSidecarFailureDetail: sidecar.status == "failed" ? sidecar.failureDetail : nil,
            decisionSidecarConfiguredModel: configuredSidecarName,
            decisionStateCacheHits: sidecar.loaded ? sidecar.stateCache?.hits : nil,
            decisionStateCacheLookups: sidecar.loaded ? sidecar.stateCache.map { $0.hits + $0.misses } : nil,
            decisionStateCacheEntries: sidecar.loaded ? sidecar.stateCache?.entryCount : nil,
            decisionStateCacheBytes: sidecar.loaded ? sidecar.stateCache?.usedBytes : nil,
            decisionStateCacheBudgetBytes: sidecar.loaded ? sidecar.stateCache?.budgetBytes : nil,
            decisionBicameralAutoRoutes: sidecar.loaded ? sidecar.bicameral?.autoRoutes : nil,
            decisionBicameralAudits: sidecar.loaded ? sidecar.bicameral?.audits : nil,
            decisionBicameralAuditsFlagged: sidecar.loaded ? sidecar.bicameral?.auditsFlagged : nil,
            decisionBicameralToolChecks: sidecar.loaded ? sidecar.bicameral?.toolChecks : nil,
            decisionBicameralToolBlocks: sidecar.loaded ? sidecar.bicameral?.toolBlocks : nil,
            decisionBicameralToolsPruned: sidecar.loaded ? sidecar.bicameral?.toolsPruned : nil)
    }

    /// A response whose dates are ISO-8601 instants, so a client in any
    /// language can read them.
    func sendIsoJsonResponse<T: Encodable>(_ connection: NWConnection, status: Int, object: T) {
        do {
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .iso8601
            let data = try encoder.encode(object)
            sendRawData(connection, status: status, contentType: "application/json", data: data)
        } catch {
            sendSimpleResponse(connection, status: 500, body: "{\"error\": \"JSON encoding error\"}\n")
        }
    }

    func sendJsonResponse<T: Encodable>(_ connection: NWConnection, status: Int, object: T, extraHeaders: [String] = []) {
        do {
            let data = try JSONEncoder().encode(object)
            sendRawData(connection, status: status, contentType: "application/json", data: data, extraHeaders: extraHeaders)
        } catch {
            sendSimpleResponse(connection, status: 500, body: "{\"error\": \"JSON encoding error\"}\n")
        }
    }

    func sendRawData(_ connection: NWConnection, status: Int, contentType: String, data: Data, extraHeaders: [String] = []) {
        let reasonPhrase: String = switch status {
        case 200: "OK"
        case 202: "Accepted"
        case 405: "Method Not Allowed"
        case 409: "Conflict"
        default: "Error"
        }
        var header = "HTTP/1.1 \(status) \(reasonPhrase)\r\n"
        header += "Content-Type: \(contentType)\r\n"
        header += "Content-Length: \(data.count)\r\n"
        for line in extraHeaders {
            header += "\(line)\r\n"
        }
        header += corsHeaderLines(for: connection)
        header += "Connection: close\r\n\r\n"

        var packet = Data(header.utf8)
        packet.append(data)
        let id = ObjectIdentifier(connection)
        connection.send(
            content: packet,
            contentContext: .finalMessage,
            isComplete: true,
            completion: .contentProcessed { [weak self] _ in
                self?.cleanupConnectionState(for: id)
                connection.cancel()
            }
        )
    }

    func sendSimpleResponse(_ connection: NWConnection, status: Int, body: String) {
        sendRawData(connection, status: status, contentType: "text/plain", data: Data(body.utf8))
    }

    func sendOpenAIError(
        _ connection: NWConnection,
        status: Int,
        message: String,
        type: String = "invalid_request_error",
        code: String? = nil
    ) {
        var detail: [String: Any] = ["message": message, "type": type]
        if let code { detail["code"] = code }
        let payload: [String: Any] = ["error": detail]
        if let data = try? JSONSerialization.data(withJSONObject: payload) {
            sendRawData(connection, status: status, contentType: "application/json", data: data)
        } else {
            sendSimpleResponse(connection, status: status, body: message)
        }
    }

    private static let jsonRequiredPostRoutes: Set<String> = [
        "/v1/chat/completions", "/chat/completions",
        "/v1/completions", "/completions",
        "/tokenize", "/v1/tokenize",
        "/detokenize", "/v1/detokenize",
        "/v1/responses", "/responses",
        "/api/chat", "/api/generate",
        "/v1/messages/count_tokens", "/messages/count_tokens",
        "/v1/messages", "/messages",
        "/v1/settings", "/api/settings",
        "/v1/memory/inspect", "/api/memory/inspect",
        "/v1/memory/index", "/api/memory/index",
        "/v1/memory/mount", "/api/memory/mount",
        "/v1/memory/query", "/api/memory/query",
        "/v1/memory/artifact/delete", "/api/memory/artifact/delete",
        "/v1/update/skip", "/api/update/skip",
        "/v1/models/pull", "/v1/models/pull/cancel",
        "/v1/decisions", "/v1/decisions/batch",
        "/v1/systemone", "/v1/systemone/batch",
        "/v1/qwegn", "/v1/decisions/model/load", "/mcp",
        "/v1/cognitive/audit-claims",
        "/v1/embeddings", "/embeddings",
        "/v1/rerank", "/rerank",
    ]

    private static let multipartAllowedPostRoutes: Set<String> = [
        "/v1/decisions", "/v1/decisions/batch",
        "/v1/systemone", "/v1/systemone/batch",
    ]

    func validateMutationRequest(
        connection: NWConnection,
        method: String,
        cleanPath: String,
        headers: [String: String],
        body: Data
    ) -> Bool {
        guard method != "GET" && method != "HEAD" && method != "OPTIONS" else {
            return true
        }
        let originHeader = headers["origin"]
        let secFetchSite = headers["sec-fetch-site"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let originAllowed: Bool = if let originHeader {
            QWHttpSecurity.resolvedAllowedOrigin(originHeader, allowlist: corsAllowedOrigins) != nil
        } else {
            secFetchSite != "cross-site"
        }
        guard originAllowed else {
            let err = ServerErrorPayload(message: "Forbidden cross-origin request", type: "invalid_request_error", code: 403)
            sendJsonResponse(connection, status: 403, object: err)
            return false
        }
        let requireJSON = Self.jsonRequiredPostRoutes.contains(cleanPath) || !body.isEmpty
        if !QWHttpSecurity.isValidMutationOrigin(
            headers: headers,
            allowlist: corsAllowedOrigins,
            requireJSONContentType: requireJSON,
            allowMultipartContentType: Self.multipartAllowedPostRoutes.contains(cleanPath)
        ) {
            let err = ServerErrorPayload(
                message: "Unsupported Media Type: Content-Type must be application/json",
                type: "invalid_request_error",
                code: 415
            )
            sendJsonResponse(connection, status: 415, object: err)
            return false
        }
        return true
    }

    func revealDirectoryInFinder(
        connection: NWConnection,
        rawDirectoryPath: String,
        createIfInQwgRoot: Bool
    ) async {
        let resolvedDir: URL
        do {
            resolvedDir = try QWHttpSecurity.validateSafeLogDirectory(
                rawDirectoryPath,
                createIfInQwgRoot: createIfInQwgRoot
            )
        } catch let err as QWHttpServerError {
            let payload = ServerErrorPayload(message: err.localizedDescription, code: 400)
            sendJsonResponse(connection, status: 400, object: payload)
            return
        } catch {
            let payload = ServerErrorPayload(
                message: "Could not prepare directory for reveal: \(error.localizedDescription)",
                code: 500
            )
            sendJsonResponse(connection, status: 500, object: payload)
            return
        }
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: resolvedDir.path, isDirectory: &isDir), isDir.boolValue else {
            let payload = ServerErrorPayload(
                message: "Directory does not exist: \(resolvedDir.path)",
                code: 404
            )
            sendJsonResponse(connection, status: 404, object: payload)
            return
        }
        do {
            let status = try await runFinderReveal(arguments: ["--", resolvedDir.path])
            if status != 0 {
                let payload = ServerErrorPayload(
                    message: "Finder rejected the request (exit status \(status)).",
                    code: 500
                )
                sendJsonResponse(connection, status: 500, object: payload)
                return
            }
            sendJsonResponse(connection, status: 200, object: ["status": "ok"])
        } catch {
            let payload = ServerErrorPayload(
                message: "Could not open the Finder window: \(error.localizedDescription)",
                code: 500
            )
            sendJsonResponse(connection, status: 500, object: payload)
        }
    }

    private func runFinderReveal(arguments: [String]) async throws -> Int32 {
        if let runner = finderRevealRunner {
            return try await runner(arguments)
        }
        return try await runProcessAsync(executablePath: "/usr/bin/open", arguments: arguments)
    }

    func runProcessAsync(executablePath: String, arguments: [String]) async throws -> Int32 {
        try await QWAsyncProcessRunner.run(executablePath: executablePath, arguments: arguments)
    }

    func handleMemoryInspectRoute(connection: NWConnection, body: Data) async throws {
        guard !body.isEmpty,
              let payload = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
              let repoPath = payload["path"] as? String,
              !repoPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            let err = ServerErrorPayload(message: "Missing 'path' in memory inspect request.", code: 400)
            sendJsonResponse(connection, status: 400, object: err)
            return
        }
        let validatedRoot = try actor.resolveValidatedMemoryRootURL(at: repoPath, overrideRoots: allowedWorkspaceRoots)
        let info = try await actor.inspectMemoryPack(at: validatedRoot.path)
        sendJsonResponse(connection, status: 200, object: info)
    }

    func handleMemoryIndexRoute(connection: NWConnection, body: Data) async throws {
        guard !body.isEmpty,
              let req = try? JSONDecoder().decode(QWMemoryIndexRequest.self, from: body),
              !req.path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            let err = ServerErrorPayload(message: "Missing or invalid JSON payload ('path' required) in memory index request.", code: 400)
            sendJsonResponse(connection, status: 400, object: err)
            return
        }
        let validatedRoot = try actor.resolveValidatedMemoryRootURL(at: req.path, overrideRoots: allowedWorkspaceRoots)
        let validatedReq = QWMemoryIndexRequest(
            path: validatedRoot.path,
            packName: req.packName,
            model: req.model,
            kvMode: req.kvMode,
            lsaMode: req.lsaMode,
            mzfMode: req.mzfMode,
            scope: req.scope,
            maxCortexTokens: req.maxCortexTokens,
            includeTests: req.includeTests,
            mountAfterIndex: req.mountAfterIndex,
            stream: req.stream,
            mtpBackend: req.mtpBackend,
            dflashDraftPackPath: req.dflashDraftPackPath
        )
        guard validatedReq.stream ?? true else {
            let result = try await actor.indexMemoryPack(request: validatedReq)
            sendJsonResponse(connection, status: 200, object: result)
            return
        }

        let session = makeSSESession(for: connection, format: .sse, enableKeepalive: true)
        session.begin()
        defer { session.stopAll() }
        let sendProgress: @Sendable (QWMemoryIndexProgressEvent) -> Void = { event in
            session.sendSSEDataFrame(event)
        }

        do {
            _ = try await actor.indexMemoryPack(request: validatedReq, onProgress: sendProgress)
        } catch {
            sendProgress(QWMemoryIndexProgressEvent(
                phase: "error",
                progressFraction: 0,
                message: error.localizedDescription,
                error: "\(error)"
            ))
        }
        session.finish(doneMarker: true)
    }

    func handleOllamaTagsOrPsRoute(connection: NWConnection, isPs: Bool) {
        if isPs {
            let modelName = actor.getModelName()
            let isLoaded = actor.isLoaded()
            let settings = QWSettingsManager.shared.loadSettings()
            let activeAlias = settings.alias(for: modelName)
            let displayModel = activeAlias.isEmpty ? modelName : activeAlias
            let models = isLoaded ? [OllamaPsResponse.RunningModel(
                name: displayModel, model: displayModel,
                size: QWModelDiskStats.sizeBytes(of: settings.modelPackPath),
                expiresAt: "never"
            )] : []
            sendJsonResponse(connection, status: 200, object: OllamaPsResponse(models: models))
            return
        }
        let tags = catalogModelEntries().map {
            OllamaModelTag(
                name: $0.id,
                model: $0.id,
                modifiedAt: QWModelDiskStats.modifiedRFC3339(of: $0.path),
                size: QWModelDiskStats.sizeBytes(of: $0.path)
            )
        }
        sendJsonResponse(connection, status: 200, object: OllamaTagsResponse(models: tags))
    }

    func handleSaveSettingsRoute(connection: NWConnection, body: Data) async {
        do {
            let oldSettings = QWSettingsManager.shared.loadSettings(from: settingsFileURL)
            var newSettings = try JSONDecoder().decode(QWServerSettings.self, from: body)
            let rawObj = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any]
            if newSettings.apiKey == "********" || rawObj?["apiKey"] == nil {
                newSettings.apiKey = oldSettings.apiKey
            }
            let trimmedModelsDir = newSettings.modelsDir.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmedModelsDir.isEmpty {
                newSettings.modelsDir = "~/.qwg/models"
            } else {
                _ = try QWHttpSecurity.validateSafeModelsDirectory(trimmedModelsDir)
                newSettings.modelsDir = trimmedModelsDir
            }
            let resolvedLogDir = try QWHttpSecurity.validateSafeLogDirectory(newSettings.logDir, createIfInQwgRoot: false)
            let oldResolvedLogDir = URL(fileURLWithPath: oldSettings.logDir.expandingTildePath, isDirectory: true)
                .resolvingSymlinksInPath().standardizedFileURL
            if resolvedLogDir.path != oldResolvedLogDir.path {
                guard Self.isLoopbackClientEndpoint(connection.endpoint) else {
                    let err = ServerErrorPayload(
                        message: "Modifying logDir is restricted to local loopback clients (127.0.0.1 / ::1).",
                        type: "permission_error",
                        code: 403
                    )
                    sendJsonResponse(connection, status: 403, object: err)
                    return
                }
            }
            try QWHttpSecurity.validateSafeLogFileName(newSettings.logFileName)
            newSettings.logDir = resolvedLogDir.path
            newSettings.logFileName = newSettings.logFileName.trimmingCharacters(in: .whitespacesAndNewlines)
            var dedupedRoots: [String] = []
            var seenRoots = Set<String>()
            for raw in newSettings.allowedWorkspaceRoots {
                let t = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                if !t.isEmpty && seenRoots.insert(t).inserted { dedupedRoots.append(t) }
            }
            newSettings.allowedWorkspaceRoots = dedupedRoots
            if newSettings.allowedWorkspaceRoots != oldSettings.allowedWorkspaceRoots {
                guard Self.isLoopbackClientEndpoint(connection.endpoint) else {
                    let err = ServerErrorPayload(
                        message: "Modifying allowedWorkspaceRoots is restricted to local loopback clients (127.0.0.1 / ::1).",
                        type: "permission_error",
                        code: 403
                    )
                    sendJsonResponse(connection, status: 403, object: err)
                    return
                }
                guard newSettings.allowedWorkspaceRoots.count <= 32 else {
                    throw QWMetadataValidationError("allowedWorkspaceRoots cannot exceed 32 entries")
                }
                for rootEntry in newSettings.allowedWorkspaceRoots {
                    _ = try QWHttpSecurity.validateSafeWorkspaceRoot(rootEntry)
                }
            }
            let modelChanged = (newSettings.modelPackPath != oldSettings.modelPackPath)
                || (newSettings.modelName != oldSettings.modelName)
            let allowUnregistered = ProcessInfo.processInfo.environment["QWG_ALLOW_UNREGISTERED_MODEL_PATHS"] == "1"
            let registeredPackRoots = [
                newSettings.resolvedModelsDirectoryURL,
                QWPaths.modelsDirectoryURL,
                QWPaths.hfHubCacheDirectoryURL,
            ]
            let resolvedPackPath: String
            if modelChanged {
                let targetRefInput = newSettings.modelPackPath.isEmpty ? newSettings.modelName : newSettings.modelPackPath
                let ref = newSettings.resolveModelReference(
                    targetRefInput,
                    allowArbitraryFilesystemPaths: allowUnregistered
                )
                let packCand = ref.packPath.isEmpty ? targetRefInput.expandingTildePath : ref.packPath
                try QWHttpSecurity.validateRegisteredPackPath(
                    packCand,
                    allowedRoots: registeredPackRoots,
                    existingAllowedPath: oldSettings.modelPackPath,
                    label: "Selected model pack"
                )
                resolvedPackPath = packCand
                let targetModelName = ref.modelName.isEmpty ? newSettings.modelName : ref.modelName
                let savedProfile = QWSettingsManager.shared.loadProfile(forModel: targetModelName, from: settingsFileURL)
                if let profile = savedProfile {
                    newSettings.applyModelConfigDefaults(packPath: resolvedPackPath)
                    newSettings.apply(knobProfile: profile)
                } else {
                    let requestedMaxContext = newSettings.maxContext
                    let maxContextChanged = requestedMaxContext != oldSettings.maxContext
                    newSettings.applyModelConfigDefaults(packPath: resolvedPackPath)
                    if maxContextChanged {
                        newSettings.maxContext = requestedMaxContext
                    }
                }
                let desc = QWModelCatalog.loadPrimaryDescriptor(at: resolvedPackPath)
                newSettings.reconcileStaleDrafterSelection(
                    for: desc,
                    preserveExplicitDrafts: savedProfile?.values["mtpDrafts"] != nil
                )
            } else {
                resolvedPackPath = newSettings.resolveModelReference(
                    newSettings.modelPackPath.isEmpty ? newSettings.modelName : newSettings.modelPackPath
                ).packPath
            }
            let backendChanged = newSettings.mtpBackend.lowercased() != oldSettings.mtpBackend.lowercased()
            let trimmedDraftPack = newSettings.dflashDraftPackPath.trimmingCharacters(in: .whitespacesAndNewlines)
            let packExplicitlyChanged = trimmedDraftPack
                != oldSettings.dflashDraftPackPath.trimmingCharacters(in: .whitespacesAndNewlines)
            if packExplicitlyChanged && !trimmedDraftPack.isEmpty {
                try QWHttpSecurity.validateRegisteredPackPath(
                    trimmedDraftPack,
                    allowedRoots: registeredPackRoots,
                    existingAllowedPath: oldSettings.dflashDraftPackPath,
                    label: "Drafter model pack"
                )
                let isExtBackend = QWServerSettings.normalizeExternalDrafterBackend(newSettings.mtpBackend) != nil
                if !modelChanged && isExtBackend {
                    let inferred = QWServerSettings.inferDrafterBackendAndMaxDrafts(packPath: trimmedDraftPack)
                    if newSettings.mtpBackend.lowercased() != inferred.backend {
                        newSettings.mtpBackend = inferred.backend
                    }
                    let oldTrimmedPack = oldSettings.dflashDraftPackPath.trimmingCharacters(in: .whitespacesAndNewlines)
                    let oldMaxDrafts = oldTrimmedPack.isEmpty
                        ? nil
                        : QWServerSettings.inferDrafterBackendAndMaxDrafts(packPath: oldTrimmedPack).maxDrafts
                    if (newSettings.mtpDrafts == oldSettings.mtpDrafts
                        && (oldMaxDrafts == nil || oldSettings.mtpDrafts == oldMaxDrafts))
                        || newSettings.mtpDrafts > inferred.maxDrafts
                        || newSettings.mtpDrafts <= 0 {
                        newSettings.mtpDrafts = inferred.maxDrafts
                    }
                }
            }
            if !modelChanged && backendChanged && !packExplicitlyChanged {
                let desc = QWModelCatalog.loadPrimaryDescriptor(at: resolvedPackPath)
                let changed = newSettings.reconcileStaleDrafterSelection(for: desc)
                let isExtBackend = QWServerSettings.normalizeExternalDrafterBackend(newSettings.mtpBackend) != nil
                let currPack = newSettings.dflashDraftPackPath.trimmingCharacters(in: .whitespacesAndNewlines)
                if !changed && isExtBackend && !currPack.isEmpty
                    && newSettings.mtpDrafts == oldSettings.mtpDrafts {
                    newSettings.mtpDrafts = QWServerSettings.inferDrafterBackendAndMaxDrafts(packPath: currPack).maxDrafts
                }
            }
            if let mounted = actor.getMountedMemoryPackInfo(), mounted.enforcesKVMode {
                newSettings.kvMode = mounted.enforcedKVMode
            }
            let sidecarPath = newSettings.decisionModelPackPath.trimmingCharacters(in: .whitespacesAndNewlines)
            let sidecarPathChanged = sidecarPath != oldSettings.decisionModelPackPath.trimmingCharacters(in: .whitespacesAndNewlines)
            if sidecarPathChanged && !sidecarPath.isEmpty {
                try QWHttpSecurity.validateRegisteredPackPath(
                    sidecarPath,
                    allowedRoots: registeredPackRoots,
                    existingAllowedPath: oldSettings.decisionModelPackPath,
                    label: "Decision model pack"
                )
            }
            try newSettings.validateBeforeLaunch()
            try QWSettingsManager.shared.saveSettings(newSettings, to: settingsFileURL)
            invalidateReplyModelCache()
            actor.configureSettingsWorkspaceRoots(newSettings.allowedWorkspaceRoots)
            QWFanController.shared.setPolicy(QWCoolingPolicy(rawValue: newSettings.coolingPolicy) ?? .auto)
            let updatedSchedule = QWUpdateCheckSchedule.resolve(newSettings.updateCheckSchedule)
            let svc = self.updateService
            Task { await svc.updateSchedule(updatedSchedule) }
            if !modelChanged {
                try await actor.setVisionLoaded(newSettings.loadVision)
            }
            let sidecarPathOrUnitChanged = newSettings.decisionModelPackPath != oldSettings.decisionModelPackPath
                || newSettings.decisionComputeUnit != oldSettings.decisionComputeUnit
            let sidecarVisionChanged = newSettings.decisionLoadVision != oldSettings.decisionLoadVision
            let sidecarHasVisionTower: Bool = {
                guard !sidecarPath.isEmpty else { return false }
                let resolvedSidecar = newSettings.resolveModelReference(sidecarPath, allowArbitraryFilesystemPaths: true)
                let lookupPath = resolvedSidecar.packPath.isEmpty ? sidecarPath.expandingTildePath : resolvedSidecar.packPath
                guard let sDesc = QWModelCatalog.loadPrimaryDescriptor(at: lookupPath) else { return true }
                return sDesc.visDepth > 0 || sDesc.visionTowerConfig != nil || sDesc.capabilities.contains(.vision)
            }()
            await actor.updateDecisionConfiguredPackPath(sidecarPath)
            if sidecarPathOrUnitChanged || (sidecarVisionChanged && sidecarHasVisionTower) {
                if sidecarPath.isEmpty {
                    _ = await actor.unloadDecisionSidecar()
                    if persistSessionModels {
                        QWLastSessionModelsStore.recordDecisionUnloaded(settingsURL: settingsFileURL)
                    }
                } else {
                    let unit = QWDecisionComputeUnit(rawValue: newSettings.decisionComputeUnit.lowercased()) ?? .auto
                    let loadedStatus = try await actor.loadDecisionSidecar(
                        packPath: sidecarPath,
                        computeUnit: unit,
                        loadVision: newSettings.decisionLoadVision
                    )
                    if persistSessionModels {
                        QWLastSessionModelsStore.recordDecisionLoaded(
                            packPath: loadedStatus.packPath ?? sidecarPath,
                            computeUnit: loadedStatus.computeUnit ?? unit.rawValue,
                            loadVision: loadedStatus.visionEnabled ?? newSettings.decisionLoadVision,
                            settingsURL: settingsFileURL
                        )
                    }
                }
            }
            await actor.updateDecisionDefaults(
                scoreReadout: newSettings.decisionDefaultScoreReadout,
                truncation: newSettings.decisionDefaultTruncation,
                alwaysEmitBox: newSettings.decisionAlwaysEmitBox
            )
            sendJsonResponse(connection, status: 200, object: ["status": "ok", "message": "Settings saved successfully"])
        } catch {
            let err = ServerErrorPayload(message: "Failed to parse or save settings: \(error.localizedDescription)", code: 400)
            sendJsonResponse(connection, status: 400, object: err)
        }
    }

    func handleMemoryMountRoute(connection: NWConnection, body: Data) async throws {
        guard !body.isEmpty,
              let payload = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
              let repoPath = payload["path"] as? String,
              !repoPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            let err = ServerErrorPayload(message: "Missing 'path' in memory mount request.", code: 400)
            sendJsonResponse(connection, status: 400, object: err)
            return
        }
        let validatedRoot = try actor.resolveValidatedMemoryRootURL(
            at: repoPath,
            overrideRoots: allowedWorkspaceRoots
        )
        let mounted = try await actor.mountMemoryPack(at: validatedRoot.path)
        sendJsonResponse(connection, status: 200, object: mounted)
    }

    func handleHealthRoute(connection: NWConnection) throws {
        let engineState = actor.engineState()
        let modelName = actor.getModelName()
        let sidecar = actor.decisionSidecarStatus()
        let standaloneDecision = !engineState.isLoaded && sidecar.loaded
        let resolvedModel = standaloneDecision ? (sidecar.modelName ?? modelName) : modelName
        let resolvedLoaded = engineState.isLoaded || sidecar.loaded
        let resolvedStatus = standaloneDecision ? QWEngineLifecyclePhase.loaded.rawValue : engineState.lifecycle.phase.rawValue
        let resolvedLifecycle = standaloneDecision
            ? QWEngineLifecycleInfo(phase: .loaded, since: Date(), model: resolvedModel, detail: "Decision engine loaded")
            : engineState.lifecycle
        let health = QWHealthResponse(
            status: resolvedStatus,
            engine: "qwegine",
            model: resolvedModel,
            loaded: resolvedLoaded,
            lifecycle: resolvedLifecycle
        )
        let data = try JSONEncoder().encode(health)
        sendRawData(connection, status: 200, contentType: "application/json", data: data)
    }
}
