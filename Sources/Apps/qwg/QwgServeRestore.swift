// QwgServeRestore.swift — Startup model restoration for `qwg serve`.

import ArgumentParser
import Foundation
import QWCore
import QWEngine
import QWServer

enum QwgServeRestore {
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

    static func prepareStartupRestore(
        resolved: QWResolvedServerConfig,
        actor: QWEngineLifecycleActor,
        logger: QWServerLogger,
        cleanReposEmpty: Bool
    ) async throws -> Bool {
        if cleanReposEmpty && resolved.modelPackPath.isEmpty && resolved.decisionModelPackPath.isEmpty {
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
            return shouldRestorePrimaryInBackground(resolved: resolved)
                || shouldRestoreDecisionInBackground(resolved: resolved)
        }
        do {
            try await restoreModelsSequentially(
                resolved: resolved, actor: actor, logger: logger, throwOnFailure: true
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
        logger: QWServerLogger
    ) {
        Task.detached(priority: .utility) {
            try? await restoreModelsSequentially(
                resolved: resolved, actor: actor, logger: logger, throwOnFailure: false
            )
        }
    }

    private static func restoreModelsSequentially(
        resolved: QWResolvedServerConfig,
        actor: QWEngineLifecycleActor,
        logger: QWServerLogger,
        throwOnFailure: Bool
    ) async throws {
        let loadPrimary = throwOnFailure
            ? !resolved.modelPackPath.isEmpty
            : shouldRestorePrimaryInBackground(resolved: resolved)
        if loadPrimary && !actor.isLoaded() {
            logger.log(.info, "Startup restore: preloading primary model '\(resolved.modelName)'...")
            do {
                _ = try await actor.loadExplicit()
            } catch {
                if throwOnFailure { throw error }
                logger.log(.warn, "Startup restore: skipping unavailable primary model '\(resolved.modelPackPath)': \(error)")
            }
        }
        let loadDecision = throwOnFailure
            ? !resolved.decisionModelPackPath.isEmpty
            : shouldRestoreDecisionInBackground(resolved: resolved)
        if loadDecision && !actor.isDecisionSidecarLoaded() {
            logger.log(.info, "Startup restore: preloading decision model '\(resolved.decisionModelPackPath)'...")
            let unit = QWDecisionComputeUnit(rawValue: resolved.decisionComputeUnit.lowercased()) ?? .auto
            do {
                _ = try await actor.loadDecisionSidecar(
                    packPath: resolved.decisionModelPackPath,
                    computeUnit: unit,
                    loadVision: resolved.decisionLoadVision
                )
            } catch {
                if throwOnFailure { throw error }
                logger.log(.warn, "Startup restore: skipping unavailable decision model '\(resolved.decisionModelPackPath)': \(error)")
            }
        }
    }
}
