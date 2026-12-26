// QwgServeRestore.swift — Startup model restoration and resilient pre-bind validation for `qwg serve`.

import ArgumentParser
import Foundation
import QWCore
import QWEngine
import QWServer

enum QwgServeRestore {
    struct RestorePlan: Equatable {
        let primaryPackPath: String?
        let decisionPackPath: String?
        let decisionComputeUnit: String
        let decisionLoadVision: Bool

        var hasAnyModel: Bool {
            primaryPackPath != nil || decisionPackPath != nil
        }
    }

    static func shouldBlockBeforeBind(resolved: QWResolvedServerConfig) -> Bool {
        let s = resolved.sourceSummary
        return s["lazyLoad"] == "cli"
            || s["pack"] == "cli"
            || s["decisionModelPackPath"] == "cli"
    }

    static func shouldRestorePrimaryInBackground(resolved: QWResolvedServerConfig) -> Bool {
        let src = resolved.sourceSummary["pack"]
        return !resolved.modelPackPath.isEmpty && (src == "config-file" || src == "env")
    }

    static func shouldRestoreDecisionInBackground(resolved: QWResolvedServerConfig) -> Bool {
        let src = resolved.sourceSummary["decisionModelPackPath"]
        return !resolved.decisionModelPackPath.isEmpty && (src == "config-file" || src == "env")
    }

    static func resolveBackgroundPlan(
        resolved: QWResolvedServerConfig,
        lastSession: QWLastSessionModels?
    ) -> RestorePlan {
        guard let lastSession else {
            let primary = shouldRestorePrimaryInBackground(resolved: resolved) ? resolved.modelPackPath : nil
            let decision = shouldRestoreDecisionInBackground(resolved: resolved) ? resolved.decisionModelPackPath : nil
            return RestorePlan(
                primaryPackPath: primary,
                decisionPackPath: decision,
                decisionComputeUnit: resolved.decisionComputeUnit,
                decisionLoadVision: resolved.decisionLoadVision
            )
        }
        let primarySrc = resolved.sourceSummary["pack"]
        let primary: String? = {
            if primarySrc == "env" && !resolved.modelPackPath.isEmpty {
                return resolved.modelPackPath
            }
            let p = lastSession.primaryPackPath?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return p.isEmpty ? nil : p
        }()
        let decisionSrc = resolved.sourceSummary["decisionModelPackPath"]
        let decision: String? = {
            if decisionSrc == "env" && !resolved.decisionModelPackPath.isEmpty {
                return resolved.decisionModelPackPath
            }
            let p = lastSession.decisionPackPath?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return p.isEmpty ? nil : p
        }()
        return RestorePlan(
            primaryPackPath: primary,
            decisionPackPath: decision,
            decisionComputeUnit: lastSession.decisionComputeUnit ?? resolved.decisionComputeUnit,
            decisionLoadVision: lastSession.decisionLoadVision ?? resolved.decisionLoadVision
        )
    }

    static func validatePreBindOrWarn(
        resolved: QWResolvedServerConfig,
        logger: QWServerLogger
    ) throws {
        let isDFlash2 = ["dflash2", "dflash", "dspine"].contains(resolved.mtpBackend?.lowercased() ?? "")
        let isDSpark = resolved.mtpBackend?.lowercased() == "dspark"
        let isDFly = ["dfly2", "dfly"].contains(resolved.mtpBackend?.lowercased() ?? "")
        let packSource = resolved.sourceSummary["pack"] ?? ""
        let isExplicit = (packSource == "cli" || packSource == "env")
        let shouldValidate = !resolved.modelPackPath.isEmpty && (
            FileManager.default.fileExists(atPath: resolved.modelPackPath) || isExplicit
        )
        guard shouldValidate else { return }
        do {
            let runtimeAssets = try QWModelRuntimeAssets.loadDescriptorAndDefaults(packPath: resolved.modelPackPath)
            if resolved.speculativeDecodingEnabled && isDFlash2 && resolved.mtpDrafts > 0 {
                try QWDFlashConfig.validateDrafter(
                    targetDescriptor: runtimeAssets.descriptor,
                    packPath: resolved.dflashDraftPackPath,
                    drafts: resolved.mtpDrafts,
                    selectorTopK: resolved.dflashSelectorTopK
                )
            } else if resolved.speculativeDecodingEnabled && isDSpark && resolved.mtpDrafts > 0 {
                guard runtimeAssets.descriptor.dsparkConfig != nil else {
                    throw QWEngineError.unsupportedModel("DSpark requires dspark_* capabilities in config.json")
                }
                guard QWModelDescriptor.DSparkConfig.resolvePackURL(near: resolved.modelPackPath) != nil else {
                    throw QWEngineError.packMissing("dspark.qwp")
                }
            } else if resolved.speculativeDecodingEnabled && isDFly && resolved.mtpDrafts > 0 {
                guard runtimeAssets.descriptor.dflyConfig != nil else {
                    throw QWEngineError.unsupportedModel("DFly2.1 requires dfly_* capabilities in config.json")
                }
                guard QWDFlyConfig.resolvePackURL(near: resolved.modelPackPath) != nil else {
                    throw QWEngineError.packMissing("dfly.qwp")
                }
            }
        } catch {
            if isExplicit {
                FileHandle.standardError.write("qwg serve: error: \(error)\n".data(using: .utf8)!)
                throw ExitCode(2)
            }
            logger.log(.warn, "Configured model pack validation failed pre-bind (\(error)); continuing to start HTTP server.")
        }
    }

    static func prepareStartupRestore(
        resolved: QWResolvedServerConfig,
        actor: QWEngineLifecycleActor,
        logger: QWServerLogger,
        cleanReposEmpty: Bool,
        lastSession: QWLastSessionModels? = nil
    ) async throws -> Bool {
        if cleanReposEmpty && resolved.modelPackPath.isEmpty && resolved.decisionModelPackPath.isEmpty && lastSession == nil {
            logger.log(.warn, "No model pack specified. Starting server in idle lifecycle mode (select model via settings or API).")
            return false
        }
        guard !resolved.lazy else {
            if cleanReposEmpty {
                let label = resolved.modelPackPath.isEmpty ? resolved.decisionModelPackPath : resolved.modelName
                logger.log(.info, "Lazy loading active: model '\(label)' will load on first request.")
            }
            return false
        }
        guard shouldBlockBeforeBind(resolved: resolved) else {
            return resolveBackgroundPlan(resolved: resolved, lastSession: lastSession).hasAnyModel
        }
        do {
            try await restoreModelsSequentially(
                resolved: resolved, actor: actor, logger: logger,
                throwOnFailure: true, lastSession: nil,
                settingsFileURL: nil, persistSessionModels: false
            )
        } catch {
            QWEngineInstanceLock.releaseEngineLock()
            FileHandle.standardError.write("qwg serve: failed to eager load model: \(error)\n".data(using: .utf8)!)
            throw ExitCode(1)
        }
        return false
    }

    static func scheduleBackgroundRestore(
        resolved: QWResolvedServerConfig,
        actor: QWEngineLifecycleActor,
        logger: QWServerLogger,
        lastSession: QWLastSessionModels? = nil,
        settingsFileURL: URL? = nil,
        persistSessionModels: Bool = true
    ) {
        Task.detached(priority: .utility) {
            try? await restoreModelsSequentially(
                resolved: resolved, actor: actor, logger: logger,
                throwOnFailure: false, lastSession: lastSession,
                settingsFileURL: settingsFileURL, persistSessionModels: persistSessionModels
            )
        }
    }

    private static func restoreModelsSequentially(
        resolved: QWResolvedServerConfig,
        actor: QWEngineLifecycleActor,
        logger: QWServerLogger,
        throwOnFailure: Bool,
        lastSession: QWLastSessionModels?,
        settingsFileURL: URL?,
        persistSessionModels: Bool
    ) async throws {
        let plan = throwOnFailure
            ? RestorePlan(
                primaryPackPath: resolved.modelPackPath.isEmpty ? nil : resolved.modelPackPath,
                decisionPackPath: resolved.decisionModelPackPath.isEmpty ? nil : resolved.decisionModelPackPath,
                decisionComputeUnit: resolved.decisionComputeUnit,
                decisionLoadVision: resolved.decisionLoadVision
            )
            : resolveBackgroundPlan(resolved: resolved, lastSession: lastSession)

        if let primaryPath = plan.primaryPackPath, !actor.isLoaded() {
            let expanded = primaryPath.expandingTildePath
            let targetName = (expanded == resolved.modelPackPath.expandingTildePath)
                ? resolved.modelName
                : QWModelRoot.canonicalModelName(for: URL(fileURLWithPath: expanded))
            logger.log(.info, "Startup restore: preloading primary model '\(targetName)'...")
            do {
                let currentPath = actor.getConfig().packPath.expandingTildePath
                if !currentPath.isEmpty && currentPath != expanded {
                    try await actor.selectModelIfNeeded(expanded, isExplicitLoadRoute: true)
                }
                _ = try await actor.loadExplicit()
                if persistSessionModels, let settingsFileURL {
                    let cfg = actor.getConfig()
                    QWLastSessionModelsStore.recordPrimaryLoaded(
                        packPath: cfg.packPath, modelName: cfg.modelName, settingsURL: settingsFileURL
                    )
                }
            } catch {
                if throwOnFailure { throw error }
                logger.log(.warn, "Startup restore: skipping unavailable primary model '\(primaryPath)': \(error)")
            }
        }

        if let decisionPath = plan.decisionPackPath, !actor.isDecisionSidecarLoaded() {
            let expanded = decisionPath.expandingTildePath
            let isCoreAI = QWModelRoot(url: URL(fileURLWithPath: expanded)).kind == .coreAIModel
            let requestedUnit = QWDecisionComputeUnit(rawValue: plan.decisionComputeUnit.lowercased()) ?? .auto
            let effectiveUnit: QWDecisionComputeUnit = (requestedUnit == .ane && !isCoreAI) ? .auto : requestedUnit
            let packHasVision: Bool = {
                guard let desc = QWModelCatalog.loadPrimaryDescriptor(at: expanded) else { return true }
                return desc.visDepth > 0 || desc.visionTowerConfig != nil || desc.capabilities.contains(.vision)
            }()
            let effectiveVision = packHasVision && plan.decisionLoadVision
            logger.log(.info, "Startup restore: preloading decision model '\(expanded)'...")
            do {
                let status = try await actor.loadDecisionSidecar(
                    packPath: expanded, computeUnit: effectiveUnit, loadVision: effectiveVision
                )
                if persistSessionModels, let settingsFileURL {
                    QWLastSessionModelsStore.recordDecisionLoaded(
                        packPath: status.packPath ?? expanded,
                        computeUnit: status.computeUnit ?? effectiveUnit.rawValue,
                        loadVision: status.visionEnabled ?? effectiveVision,
                        settingsURL: settingsFileURL
                    )
                }
            } catch {
                if throwOnFailure { throw error }
                logger.log(.warn, "Startup restore: skipping unavailable decision model '\(decisionPath)': \(error)")
            }
        }
    }
}
