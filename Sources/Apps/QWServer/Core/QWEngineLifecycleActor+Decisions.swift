// QWEngineLifecycleActor+Decisions.swift — Dual-slot decision sidecar & routing (ADR-001/002/010).

import Foundation
import Metal
import QWCore
import QWDecision
import QWEngine
import QWToken
import QWVision

extension QWEngineLifecycleActor {
    public typealias DecisionRunnerLoader = @Sendable (
        String,
        QWDecisionComputeUnit,
        Bool,
        QWGPUTurnArbitrator,
        QWServerLogger
    ) async throws -> QWLoadedDecisionSidecar

    nonisolated public func decisionSidecarStatus() -> QWDecisionSidecarStatus {
        decisionStatusBox.get()
    }

    nonisolated public func isDecisionSidecarLoaded() -> Bool {
        decisionStatusBox.isLoaded()
    }

    nonisolated public func recordBicameralAutoRoute() {
        decisionStatusBox.recordBicameralAutoRoute()
    }

    nonisolated public func recordBicameralAudit(flagged: Bool) {
        decisionStatusBox.recordBicameralAudit(flagged: flagged)
    }

    nonisolated public func recordBicameralToolCheck(blocked: Bool) {
        decisionStatusBox.recordBicameralToolCheck(blocked: blocked)
    }

    nonisolated public func recordBicameralToolsPruned(_ count: Int) {
        decisionStatusBox.recordBicameralToolsPruned(count)
    }

    nonisolated public func mountedVaultSnapshot(refreshIncremental: Bool = false) -> QWMountedVaultSet {
        vaultSetBox.snapshot(refreshIncremental: refreshIncremental)
    }

    /// Hot-loads a decision sidecar alongside the primary model after UMA admission checks.
    @discardableResult
    public func loadDecisionSidecar(
        packPath: String,
        computeUnit: QWDecisionComputeUnit = .auto,
        loadVision: Bool = true
    ) async throws -> QWDecisionSidecarStatus {
        let trimmed = packPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw QWDecisionError.invalidQuestion("decision model path must not be empty")
        }
        let expanded = (trimmed as NSString).expandingTildeInPath
        let resolvedName = Config.derivePackName(from: expanded)

        let estimatedSidecarBytes = Self.estimateDecisionSidecarBytes(at: expanded, loadVision: loadVision)
        let primaryWiredBytes = Int(Self.deviceAllocatedBytes())
        let admission = await residencyPool.admit(
            slot: .decisionSidecar,
            modelName: resolvedName,
            packPath: expanded,
            estimatedBytes: estimatedSidecarBytes,
            computeUnit: computeUnit.rawValue,
            measuredPrimaryWiredBytes: primaryWiredBytes,
            requestedWarmCacheBytes: config.cacheConfig.warmByteLimit,
            requestedSessions: config.maxConcurrentSessions
        )
        guard admission.admitted else {
            let reason = admission.reason ?? "insufficient unified memory for decision sidecar"
            decisionStatusBox.setFailed(reason, modelName: resolvedName, packPath: expanded)
            throw QWDecisionError.backendFailed(reason)
        }

        decisionStatusBox.setLoading(modelName: resolvedName, packPath: expanded, computeUnit: computeUnit.rawValue)
        let loader = self.decisionLoader
        let arbitrator = self.gpuTurnArbitrator
        let logger = self.logger
        do {
            let loadedSidecar = try await loader(expanded, computeUnit, loadVision, arbitrator, logger)
            vaultSetBox.cancelAllDenseBuildTasks()
            self.decisionSidecar = loadedSidecar
            await residencyPool.commitLease(QWResidencyLease(
                slot: .decisionSidecar,
                modelName: loadedSidecar.modelName,
                packPath: loadedSidecar.packPath,
                estimatedBytes: loadedSidecar.estimatedBytes,
                computeUnit: loadedSidecar.computeUnit,
                bypassesGPUArbitrator: loadedSidecar.backendKind.hasPrefix("coreai")
            ))
            decisionStatusBox.setLoaded(loadedSidecar)
            return decisionStatusBox.get()
        } catch {
            decisionStatusBox.setFailed(Self.detail(for: error), modelName: resolvedName, packPath: expanded)
            throw error
        }
    }

    /// Updates live decision request defaults on the actor config without restarting the engine.
    public func updateDecisionDefaults(
        scoreReadout: String,
        truncation: String,
        alwaysEmitBox: Bool
    ) {
        config.decisionDefaultScoreReadout = scoreReadout
        config.decisionDefaultTruncation = truncation
        config.decisionAlwaysEmitBox = alwaysEmitBox
    }

    /// Updates the configured default decision model pack path in actor config without triggering a reload.
    public func updateDecisionConfiguredPackPath(_ packPath: String) {
        config.decisionModelPackPath = packPath.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Unloads the decision sidecar without restarting or resetting the primary LLM.
    @discardableResult
    public func unloadDecisionSidecar() async -> QWDecisionSidecarStatus {
        vaultSetBox.cancelAllDenseBuildTasks()
        decisionSidecar = nil
        _ = await residencyPool.releaseLease(for: .decisionSidecar)
        decisionStatusBox.setUnloaded()
        return decisionStatusBox.get()
    }

    /// Routes `request` to the co-resident decision sidecar or falls back to the resident primary LLM.
    public func decide(
        _ request: QWDecisionRequest,
        preferredModel: String? = nil
    ) async throws -> QWDecisionExecutionEnvelope {
        gpuTurnArbitrator.recordForegroundActivity()
        if decisionSidecar == nil && !config.decisionModelPackPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let unit = QWDecisionComputeUnit(rawValue: config.decisionComputeUnit.lowercased()) ?? .auto
            _ = try await loadDecisionSidecar(
                packPath: config.decisionModelPackPath,
                computeUnit: unit,
                loadVision: config.decisionLoadVision
            )
        }
        let requested = preferredModel?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let sidecar = decisionSidecar, Self.matchesSidecar(requested: requested, sidecar: sidecar) {
            let resp = try await sidecar.runner.decide(request)
            decisionStatusBox.recordSuccess(latencyMs: resp.usage.latencyMs, promptTokens: resp.usage.promptTokens)
            return QWDecisionExecutionEnvelope(
                response: resp,
                modelName: sidecar.modelName,
                backendKind: sidecar.backendKind
            )
        }

        if case .loaded(let primary) = state,
           let unified = (primary.modelBackend as? QWUnifiedModelBackend)?.engine as? QWEngine {
            let adapter = QWEngineDecisionAdapter(
                engine: unified,
                decisionConfig: primary.descriptor.decisionConfig,
                gpuTurnArbitrator: nil,
                isSidecar: false
            )
            let runner = QWDecisionRunner(tokenizer: primary.tokenizer, backend: adapter)
            let resp = try await runner.decide(request)
            return QWDecisionExecutionEnvelope(
                response: resp,
                modelName: config.modelName,
                backendKind: "metal4_primary_fallback"
            )
        }

        throw QWDecisionError.backendFailed("no decision sidecar or resident primary model available")
    }

    /// Evaluates multiple decision requests in a coalesced GPU batch when sharing the active runner.
    public func decideBatch(
        _ requests: [QWDecisionRequest],
        preferredModel: String? = nil
    ) async throws -> [QWDecisionExecutionEnvelope] {
        guard !requests.isEmpty else { return [] }
        gpuTurnArbitrator.recordForegroundActivity()
        if requests.count == 1 {
            return [try await decide(requests[0], preferredModel: preferredModel)]
        }
        if decisionSidecar == nil && !config.decisionModelPackPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let unit = QWDecisionComputeUnit(rawValue: config.decisionComputeUnit.lowercased()) ?? .auto
            _ = try await loadDecisionSidecar(
                packPath: config.decisionModelPackPath,
                computeUnit: unit,
                loadVision: config.decisionLoadVision
            )
        }
        let requested = preferredModel?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let sidecar = decisionSidecar, Self.matchesSidecar(requested: requested, sidecar: sidecar) {
            let resps = try await sidecar.runner.decideBatch(requests)
            for resp in resps {
                decisionStatusBox.recordSuccess(latencyMs: resp.usage.latencyMs, promptTokens: resp.usage.promptTokens)
            }
            return resps.map { resp in
                QWDecisionExecutionEnvelope(
                    response: resp,
                    modelName: sidecar.modelName,
                    backendKind: sidecar.backendKind
                )
            }
        }
        if case .loaded(let primary) = state,
           let unified = (primary.modelBackend as? QWUnifiedModelBackend)?.engine as? QWEngine {
            let adapter = QWEngineDecisionAdapter(
                engine: unified,
                decisionConfig: primary.descriptor.decisionConfig,
                gpuTurnArbitrator: nil,
                isSidecar: false
            )
            let runner = QWDecisionRunner(tokenizer: primary.tokenizer, backend: adapter)
            let resps = try await runner.decideBatch(requests)
            return resps.map { resp in
                QWDecisionExecutionEnvelope(
                    response: resp,
                    modelName: config.modelName,
                    backendKind: "metal4_primary_fallback"
                )
            }
        }
        throw QWDecisionError.backendFailed("no decision sidecar or resident primary model available")
    }

    /// Reranks `(query, document)` pairs natively on `.sequencePair` cross-encoders or via `.noul` verbalizer batch.
    public func rerankDocuments(
        query: String,
        documents: [String],
        preferredModel: String? = nil
    ) async throws -> (scores: [QWRerankPairScore], modelName: String, backendKind: String, usage: QWDecisionUsage) {
        gpuTurnArbitrator.recordForegroundActivity()
        if decisionSidecar == nil && !config.decisionModelPackPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let unit = QWDecisionComputeUnit(rawValue: config.decisionComputeUnit.lowercased()) ?? .auto
            _ = try await loadDecisionSidecar(
                packPath: config.decisionModelPackPath,
                computeUnit: unit,
                loadVision: config.decisionLoadVision
            )
        }
        let requested = preferredModel?.trimmingCharacters(in: .whitespacesAndNewlines)
        if let sidecar = decisionSidecar, Self.matchesSidecar(requested: requested, sidecar: sidecar) {
            let res = try await sidecar.runner.rerank(query: query, documents: documents)
            decisionStatusBox.recordSuccess(latencyMs: res.usage.latencyMs, promptTokens: res.usage.promptTokens)
            return (res.scores, sidecar.modelName, sidecar.backendKind, res.usage)
        }
        if case .loaded(let primary) = state,
           let unified = (primary.modelBackend as? QWUnifiedModelBackend)?.engine as? QWEngine {
            let adapter = QWEngineDecisionAdapter(
                engine: unified,
                decisionConfig: primary.descriptor.decisionConfig,
                gpuTurnArbitrator: nil,
                isSidecar: false
            )
            let runner = QWDecisionRunner(tokenizer: primary.tokenizer, backend: adapter)
            let res = try await runner.rerank(query: query, documents: documents)
            return (res.scores, config.modelName, "metal4_primary_fallback", res.usage)
        }
        throw QWDecisionError.backendFailed("no decision sidecar or resident primary model available")
    }

    /// Computes dense embeddings over the loaded embedding-capable sidecar backend.
    public func embedTexts(
        _ inputs: [String],
        preferredModel: String? = nil,
        pooling: QWDecisionModelConfig.PoolingKind? = nil,
        normalize: Bool = true,
        dimensions: Int? = nil,
        priority: QWGPUTurnPriority = .foreground
    ) async throws -> (embeddings: [[Float]], modelName: String, promptTokens: Int) {
        if priority == .foreground {
            gpuTurnArbitrator.recordForegroundActivity()
            if decisionSidecar == nil && !config.decisionModelPackPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let unit = QWDecisionComputeUnit(rawValue: config.decisionComputeUnit.lowercased()) ?? .auto
                _ = try await loadDecisionSidecar(
                    packPath: config.decisionModelPackPath,
                    computeUnit: unit,
                    loadVision: config.decisionLoadVision
                )
            }
        } else if decisionSidecar == nil {
            throw QWDecisionError.backendFailed("no decision sidecar loaded for background embedding")
        }
        let requested = preferredModel?.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let sidecar = decisionSidecar, Self.matchesSidecar(requested: requested, sidecar: sidecar),
              let embBackend = sidecar.runner.backend as? any QWEmbeddingExecutionBackend else {
            throw QWDecisionError.backendFailed("no embedding-capable decision sidecar loaded")
        }
        let resolvedPooling: QWDecisionModelConfig.PoolingKind
        if let pooling {
            resolvedPooling = pooling
        } else if case .pooledClassifier(let p, _, _) = sidecar.runner.backend.decisionConfig.head {
            resolvedPooling = p
        } else {
            resolvedPooling = .meanNonPad
        }
        let tokenBatches = try inputs.map { text -> [Int] in
            let ids = try sidecar.runner.tokenizer.encode(text, addSpecialTokens: true)
            guard !ids.isEmpty else {
                throw QWDecisionError.invalidQuestion("embedding input must tokenize to at least 1 token")
            }
            return Array(ids.prefix(embBackend.maxContextLength))
        }
        let out = try await embBackend.embedBatch(
            tokenBatches: tokenBatches,
            pooling: resolvedPooling,
            normalize: normalize,
            truncateDimensions: dimensions,
            priority: priority
        )
        decisionStatusBox.recordSuccess(latencyMs: out.latencyMs, promptTokens: out.promptTokens)
        return (out.embeddings, sidecar.modelName, out.promptTokens)
    }

    private static func matchesSidecar(requested: String?, sidecar: QWLoadedDecisionSidecar) -> Bool {
        guard let requested, !requested.isEmpty else { return true }
        let low = requested.lowercased()
        if low == "decision" || low == "sidecar" || low == "qwegn" || low == "systemone" {
            return true
        }
        return requested.caseInsensitiveCompare(sidecar.modelName) == .orderedSame || requested == sidecar.packPath
    }

    /// Default production sidecar loader supporting CoreAI `.aimodel` bundles and QWP1/Safetensors Metal packs.
    public static let defaultDecisionLoader: DecisionRunnerLoader = { packPath, computeUnit, loadVision, arbitrator, logger in
        let url = URL(fileURLWithPath: packPath)
        let root = QWModelRoot(url: url)
        let modelName = Config.derivePackName(from: packPath)
        let calibration = loadOptionalCalibration(root: root, bundleURL: url)
        let tokenizer = try loadDecisionTokenizer(root: root, bundleURL: url)

        var desc: QWModelDescriptor? = nil
        if let cfgURL = root.configURL {
            desc = try? QWModelDescriptor.decode(configURL: cfgURL)
        }
        let allowedLabels: [String]? = {
            if case .pooledClassifier(_, _, let id2label) = desc?.decisionConfig?.head, id2label.count >= 3 {
                return id2label.sorted { $0.key < $1.key }.map(\.value)
            }
            return nil
        }()

        let archRaw = QWModelCatalog.describeDecisionArchetype(desc?.decisionConfig, isCoreAI: root.kind == .coreAIModel || computeUnit == .ane)

        if root.kind == .coreAIModel || computeUnit == .ane {
            let adapter = try await QWCoreAIDecisionAdapter.load(
                bundleURL: url,
                decisionConfig: desc?.decisionConfig,
                computeUnit: computeUnit == .auto ? .ane : computeUnit
            )
            let runner = QWDecisionRunner(tokenizer: tokenizer, backend: adapter, calibration: calibration)
            let estBytes = UInt64(max(0, estimateDecisionSidecarBytes(at: packPath, loadVision: loadVision)))
            logger.log(.info, "Loaded CoreAI decision sidecar '\(modelName)' (unit=\(adapter.activeComputeUnit), L_max=\(adapter.maxContextLength))")
            return QWLoadedDecisionSidecar(
                runner: runner,
                modelName: modelName,
                packPath: packPath,
                backendKind: "coreai_\(adapter.activeComputeUnit)",
                computeUnit: adapter.activeComputeUnit,
                estimatedBytes: estBytes,
                allowedLabels: allowedLabels,
                visionEnabled: desc != nil ? ((desc?.visDepth ?? 0) > 0 || desc?.visionTowerConfig != nil ? loadVision : false) : loadVision,
                archetype: archRaw ?? "coreai"
            )
        }

        let hasVision = (desc?.visDepth ?? 0) > 0 || desc?.visionTowerConfig != nil
        var visionBackend: (any QWVisionBackend)? = nil
        if hasVision {
            visionBackend = try QWVisionOnDemandBackend(
                modelPath: packPath,
                keepResident: loadVision,
                allowOnDemand: loadVision
            )
        }
        if let desc, QWDecisionPackEngine.canLoad(descriptor: desc, root: root) {
            let backend = try QWDecisionPackEngine(
                packPath: packPath,
                descriptor: desc,
                gpuTurnArbitrator: arbitrator,
                isSidecar: true,
                visionBackend: visionBackend,
                loadVision: loadVision
            )
            let runner = QWDecisionRunner(tokenizer: tokenizer, backend: backend, calibration: calibration)
            let estBytes = UInt64(max(0, estimateDecisionSidecarBytes(at: packPath, loadVision: loadVision)))
            logger.log(.info, "Loaded Metal 4 native decision sidecar '\(modelName)' (L_max=\(backend.maxContextLength), layers=\(desc.numLayers))")
            return QWLoadedDecisionSidecar(
                runner: runner,
                modelName: modelName,
                packPath: packPath,
                backendKind: "metal4",
                computeUnit: "metal",
                estimatedBytes: estBytes,
                allowedLabels: allowedLabels,
                visionEnabled: hasVision ? loadVision : false,
                archetype: archRaw
            )
        }

        let maxPos = desc?.maxPositionEmbeddings ?? 4096
        let buildOpts = QWEngineBuildOptions(
            packPath: packPath,
            maxTokens: maxPos,
            kvMode: "f16",
            prefillChunkSize: QWPrefillLimits.chunkRows
        )
        let engine = try QWEngine(options: buildOpts, descriptor: desc)
        let adapter = QWEngineDecisionAdapter(
            engine: engine,
            decisionConfig: desc?.decisionConfig,
            gpuTurnArbitrator: arbitrator,
            isSidecar: true,
            visionBackend: visionBackend,
            loadVision: loadVision
        )
        let runner = QWDecisionRunner(tokenizer: tokenizer, backend: adapter, calibration: calibration)
        let estBytes = UInt64(max(0, estimateDecisionSidecarBytes(at: packPath, loadVision: loadVision)))
        logger.log(.info, "Loaded Metal 4 decision sidecar '\(modelName)' (L_max=\(adapter.maxContextLength))")
        return QWLoadedDecisionSidecar(
            runner: runner,
            modelName: modelName,
            packPath: packPath,
            backendKind: "metal4",
            computeUnit: "metal",
            estimatedBytes: estBytes,
            allowedLabels: allowedLabels,
            visionEnabled: hasVision ? loadVision : false,
            archetype: archRaw
        )
    }

    private static func loadDecisionTokenizer(root: QWModelRoot, bundleURL: URL) throws -> QWTokenizer {
        let fm = FileManager.default
        let candidateDirs = [
            root.assets,
            root.directory,
            root.directory.appendingPathComponent("tokenizer", isDirectory: true),
            bundleURL.deletingLastPathComponent().appendingPathComponent("tokenizer", isDirectory: true),
            bundleURL.deletingLastPathComponent(),
        ]
        guard let tokURL = candidateDirs.compactMap({ QWTokenizer.resolveTokenizerFile(in: $0, fileManager: fm) }).first,
              let tokJSON = fm.contents(atPath: tokURL.path) else {
            throw QWDecisionError.backendFailed("tokenizer.json/tekken.json not found for decision pack at \(bundleURL.path)")
        }
        let dir = tokURL.deletingLastPathComponent()
        return try QWTokenizer(
            json: tokJSON,
            tokenizerConfigJSON: fm.contents(atPath: dir.appendingPathComponent("tokenizer_config.json").path),
            specialTokensMapJSON: fm.contents(atPath: dir.appendingPathComponent("special_tokens_map.json").path),
            generationConfigJSON: fm.contents(atPath: dir.appendingPathComponent("generation_config.json").path)
        )
    }

    private static func loadOptionalCalibration(root: QWModelRoot, bundleURL: URL) -> QWCalibrationProfile {
        let fm = FileManager.default
        let candidates = [
            root.directory.appendingPathComponent("calibration.json"),
            root.assets.appendingPathComponent("calibration.json"),
            bundleURL.deletingLastPathComponent().appendingPathComponent("calibration.json"),
        ]
        for cand in candidates where fm.fileExists(atPath: cand.path) {
            if let data = fm.contents(atPath: cand.path),
               let profile = try? QWCalibrationProfile.load(fromData: data) {
                return profile
            }
        }
        return QWCalibrationProfile()
    }

    static func estimateDecisionSidecarBytes(at packPath: String, loadVision: Bool = true) -> Int {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: packPath, isDirectory: &isDir) else {
            return 256 << 20
        }
        if isDir.boolValue,
           let exact = QWDecisionPackEngine.estimateResidentBytes(at: packPath, loadVision: loadVision),
           exact > 0 {
            return exact
        }
        let url = URL(fileURLWithPath: packPath)
        let root = QWModelRoot(url: url)
        if (isDir.boolValue || root.kind != nil),
           let cfgURL = root.configURL,
           let desc = try? QWModelDescriptor.decode(configURL: cfgURL) {
            let est = QWEngine.estimateContextMemory(
                descriptor: desc,
                packPath: packPath,
                contextTokens: min(desc.maxPositionEmbeddings, 4096),
                kvMode: .f16
            )
            if est.requiredBytes > 0 { return est.requiredBytes }
        }
        if isDir.boolValue,
           let enumerator = fm.enumerator(at: root.directory, includingPropertiesForKeys: [.fileSizeKey]) {
            var total = 0
            for case let fileURL as URL in enumerator {
                if !loadVision && fileURL.lastPathComponent.lowercased().contains("vision") { continue }
                if let size = (try? fileURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize {
                    total += size
                }
            }
            if total > 0 { return total }
        } else if !isDir.boolValue,
                  let size = (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize,
                  size > 0 {
            return size
        }
        return 256 << 20
    }
}
