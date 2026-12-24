// QWHttpServer+ModelHub.swift — Unified local + Hugging Face (`qwegnai`) model catalog
// and loopback-guarded download/cancel/reveal routes for `/ui`.

import Foundation
import Network
import QWCli
import QWCore

public struct QWModelHubItem: Codable, Sendable, Equatable {
    public let id: String
    public let name: String
    public let repoId: String?
    public let role: String
    public let installed: Bool
    public let supported: Bool
    public let active: Bool
    public let packPath: String?
    public let sizeBytes: Int64?
    public let remoteSizeBytes: Int64?
    public let cardURL: String?
    public let umaFit: String?
    public let capabilities: [String]
    public let hasVision: Bool
    public let isDecisionCapable: Bool
    public let isCoreAIBundle: Bool
    public let isNew: Bool
    public let isRecentlyUpdated: Bool
    public let updateAvailable: Bool
    public let updateBytes: Int64?
    public let updateFileCount: Int
    public let createdAt: String?
    public let lastModified: String?
    public let pullProgress: QWPullProgressSnapshot?
}

public struct QWModelHubResponse: Codable, Sendable, Equatable {
    public let modelsDir: String
    public let resolvedModelsDir: String
    public let freeDiskBytes: Int64?
    public let physicalMemoryBytes: Int64
    public let loopbackActionsAllowed: Bool
    public let hubSyncState: String
    public let lastSyncedAt: Date?
    public let hubError: String?
    public let items: [QWModelHubItem]
}

private struct QWModelPullRequest: Decodable {
    let repo: String
}

extension QWHttpServer {
    func handleModelHubRoute(connection: NWConnection, path: String) async {
        let forceRefresh = URLComponents(string: path)?.queryItems?
            .first(where: { $0.name == "refresh" })?.value == "1"
        if forceRefresh {
            invalidateReplyModelCache()
        }
        let settings = QWSettingsManager.shared.loadSettings(from: settingsFileURL)
        let resolvedDir = settings.resolvedModelsDirectoryURL
        let freeDisk = QWModelPullService.availableDiskBytes(at: resolvedDir)
        let physMem = Int64(QWMachineHardwareInfo.current().physicalMemoryBytes)
        let activeName = actor.getModelName()

        let localPrimary = modelCatalogScanner()
        let localDrafters = QWServerSettings.scanDrafterModelsDirectory(in: resolvedDir.path)
        let catalog = await modelPullService.catalog(forceRefresh: forceRefresh)
        let pulls = await modelPullService.allPullSnapshots()
        if pulls.values.contains(where: { $0.phase == "completed" || $0.phase == "done" }) {
            invalidateReplyModelCache()
        }

        let items = Self.mergeHubCatalog(
            localPrimary: localPrimary,
            localDrafters: localDrafters,
            remoteEntries: catalog.entries,
            pulls: pulls,
            activeModelName: activeName,
            physicalMemoryBytes: physMem
        )
        let resp = QWModelHubResponse(
            modelsDir: settings.modelsDir,
            resolvedModelsDir: resolvedDir.path,
            freeDiskBytes: freeDisk,
            physicalMemoryBytes: physMem,
            loopbackActionsAllowed: loopbackDesktopActionsAllowed,
            hubSyncState: catalog.syncState,
            lastSyncedAt: catalog.lastSyncedAt,
            hubError: catalog.errorMessage,
            items: items
        )
        sendIsoJsonResponse(connection, status: 200, object: resp)
    }

    func handleModelPullRoute(connection: NWConnection, body: Data) async {
        guard loopbackDesktopActionsAllowed else {
            let err = ServerErrorPayload(
                message: "Model downloads are restricted to loopback hosts.",
                code: 403
            )
            sendJsonResponse(connection, status: 403, object: err)
            return
        }
        guard !body.isEmpty,
              let req = try? JSONDecoder().decode(QWModelPullRequest.self, from: body) else {
            let err = ServerErrorPayload(message: "Missing JSON 'repo' field (expected 'qwegnai/<model>').", code: 400)
            sendJsonResponse(connection, status: 400, object: err)
            return
        }
        let settings = QWSettingsManager.shared.loadSettings(from: settingsFileURL)
        let destRoot = settings.resolvedModelsDirectoryURL
        do {
            _ = try QWHttpSecurity.validateSafeModelsDirectory(destRoot.path)
            let snap = try await modelPullService.enqueuePull(repo: req.repo, destinationRoot: destRoot)
            invalidateReplyModelCache()
            sendJsonResponse(connection, status: 202, object: snap)
        } catch let pullErr as QWModelPullError {
            let status: Int = switch pullErr {
            case .insufficientDiskSpace: 409
            case .invalidRepo, .forbiddenHost: 400
            case .httpStatus: 502
            }
            let err = ServerErrorPayload(message: pullErr.localizedDescription, code: status)
            sendJsonResponse(connection, status: status, object: err)
        } catch let valErr as QWMetadataValidationError {
            let err = ServerErrorPayload(message: valErr.description, code: 400)
            sendJsonResponse(connection, status: 400, object: err)
        } catch {
            let err = ServerErrorPayload(message: error.localizedDescription, code: 500)
            sendJsonResponse(connection, status: 500, object: err)
        }
    }

    func handleModelPullCancelRoute(connection: NWConnection, body: Data) async {
        guard loopbackDesktopActionsAllowed else {
            let err = ServerErrorPayload(
                message: "Download cancellation is restricted to loopback hosts.",
                code: 403
            )
            sendJsonResponse(connection, status: 403, object: err)
            return
        }
        guard !body.isEmpty,
              let req = try? JSONDecoder().decode(QWModelPullRequest.self, from: body) else {
            let err = ServerErrorPayload(message: "Missing JSON 'repo' field.", code: 400)
            sendJsonResponse(connection, status: 400, object: err)
            return
        }
        guard let validated = try? QWModelPullService.validateRepoId(req.repo) else {
            let err = ServerErrorPayload(message: "Invalid repository '\(req.repo)'.", code: 400)
            sendJsonResponse(connection, status: 400, object: err)
            return
        }
        let snap = await modelPullService.cancelPull(repo: validated)
        let fallback = snap ?? QWPullProgressSnapshot(
            repoId: validated, phase: "cancelled", downloadedBytes: 0, totalBytes: 0,
            bytesPerSecond: 0, completedFiles: 0, totalFiles: 0
        )
        sendJsonResponse(connection, status: 200, object: fallback)
    }

    func handleModelsRevealRoute(connection: NWConnection) async {
        guard loopbackDesktopActionsAllowed else {
            let err = ServerErrorPayload(
                message: "Revealing the models folder in Finder is restricted to loopback hosts.",
                code: 403
            )
            sendJsonResponse(connection, status: 403, object: err)
            return
        }
        let settings = QWSettingsManager.shared.loadSettings(from: settingsFileURL)
        let resolvedURL = settings.resolvedModelsDirectoryURL
        do {
            _ = try QWHttpSecurity.validateSafeModelsDirectory(resolvedURL.path)
            try FileManager.default.createDirectory(at: resolvedURL, withIntermediateDirectories: true)
            await revealDirectoryInFinder(
                connection: connection,
                rawDirectoryPath: resolvedURL.path,
                createIfInQwgRoot: false
            )
        } catch {
            let err = ServerErrorPayload(message: error.localizedDescription, code: 400)
            sendJsonResponse(connection, status: 400, object: err)
        }
    }

    static func mergeHubCatalog(
        localPrimary: [QWServerSettings.DiscoveredModel],
        localDrafters: [QWServerSettings.DiscoveredModel],
        remoteEntries: [QWHubRepoEntry],
        pulls: [String: QWPullProgressSnapshot],
        activeModelName: String,
        physicalMemoryBytes: Int64,
        now: Date = Date()
    ) -> [QWModelHubItem] {
        var remoteByName: [String: QWHubRepoEntry] = [:]
        for entry in remoteEntries {
            remoteByName[entry.name.lowercased()] = entry
        }

        var matchedRemoteKeys = Set<String>()
        var items: [QWModelHubItem] = []

        func makeFitBadge(bytes: Int64?, role: String, caps: [String], name: String) -> String? {
            guard let bytes, bytes > 0, physicalMemoryBytes > 0, role != "drafter" else { return nil }
            let ramBudget = Int64(Double(physicalMemoryBytes) * 0.82)
            if bytes <= ramBudget { return "fits" }
            let lowerName = name.lowercased()
            let lowerCaps = Set(caps.map { $0.lowercased() })
            if lowerCaps.contains("moe")
                || lowerCaps.contains("expertstreaming")
                || lowerCaps.contains("ple")
                || lowerName.contains("moe")
                || lowerName.contains("flash")
                || lowerName.contains("edge0") {
                return "streamed"
            }
            return "exceeds"
        }

        for m in localPrimary where m.supported {
            let key = m.name.lowercased()
            let remote = remoteByName[key]
            if remote != nil { matchedRemoteKeys.insert(key) }
            let role = m.isDecisionCapable ? "decision" : (remote?.role ?? "primary")
            let localBytes = m.sizeBytes ?? QWModelDiskStats.sizeBytes(of: m.packPath)
            let remoteBytes = remote?.sizeBytes
            var badges = m.capabilities
            if m.isDecisionCapable && !badges.contains(where: { $0.caseInsensitiveCompare("Decision") == .orderedSame }) {
                badges.append("Decision")
            }
            if m.hasVision && !badges.contains(where: { $0.caseInsensitiveCompare("Vision") == .orderedSame }) {
                badges.append("Vision")
            }
            if m.isCoreAIBundle && !badges.contains(where: { $0.caseInsensitiveCompare("CoreAI") == .orderedSame }) {
                badges.append("CoreAI")
            }
            let effectiveBytes = localBytes ?? remoteBytes
            let freshness = QWModelHubDiff.evaluate(
                installed: true,
                packPath: m.packPath,
                remote: remote,
                now: now
            )
            items.append(QWModelHubItem(
                id: remote?.repoId ?? m.name,
                name: m.name,
                repoId: remote?.repoId,
                role: role,
                installed: true,
                supported: true,
                active: !activeModelName.isEmpty && m.name == activeModelName,
                packPath: m.packPath,
                sizeBytes: effectiveBytes,
                remoteSizeBytes: remoteBytes,
                cardURL: remote?.cardURL,
                umaFit: makeFitBadge(bytes: effectiveBytes, role: role, caps: badges, name: m.name),
                capabilities: badges,
                hasVision: m.hasVision || (remote?.hasVision ?? false),
                isDecisionCapable: m.isDecisionCapable,
                isCoreAIBundle: m.isCoreAIBundle,
                isNew: freshness.isNew,
                isRecentlyUpdated: freshness.isRecentlyUpdated,
                updateAvailable: freshness.updateAvailable,
                updateBytes: freshness.updateBytes,
                updateFileCount: freshness.updateFileCount,
                createdAt: remote?.createdAt,
                lastModified: remote?.lastModified,
                pullProgress: remote.flatMap { pulls[$0.repoId] }
            ))
        }

        for d in localDrafters {
            let key = d.name.lowercased()
            let remote = remoteByName[key]
            if remote != nil { matchedRemoteKeys.insert(key) }
            let localBytes = d.sizeBytes ?? QWModelDiskStats.sizeBytes(of: d.packPath)
            let remoteBytes = remote?.sizeBytes
            let backend = QWServerSettings.inferDrafterBackendAndMaxDrafts(packPath: d.packPath).backend
            let badge = backend == "dspine" ? "DSpine" : "DFlash 2"
            let freshness = QWModelHubDiff.evaluate(
                installed: true,
                packPath: d.packPath,
                remote: remote,
                now: now
            )
            items.append(QWModelHubItem(
                id: remote?.repoId ?? d.name,
                name: d.name,
                repoId: remote?.repoId,
                role: "drafter",
                installed: true,
                supported: true,
                active: false,
                packPath: d.packPath,
                sizeBytes: localBytes ?? remoteBytes,
                remoteSizeBytes: remoteBytes,
                cardURL: remote?.cardURL,
                umaFit: nil,
                capabilities: [badge],
                hasVision: false,
                isDecisionCapable: false,
                isCoreAIBundle: false,
                isNew: freshness.isNew,
                isRecentlyUpdated: freshness.isRecentlyUpdated,
                updateAvailable: freshness.updateAvailable,
                updateBytes: freshness.updateBytes,
                updateFileCount: freshness.updateFileCount,
                createdAt: remote?.createdAt,
                lastModified: remote?.lastModified,
                pullProgress: remote.flatMap { pulls[$0.repoId] }
            ))
        }

        for remote in remoteEntries {
            let key = remote.name.lowercased()
            guard !matchedRemoteKeys.contains(key) else { continue }
            let freshness = QWModelHubDiff.evaluate(
                installed: false,
                packPath: nil,
                remote: remote,
                now: now
            )
            items.append(QWModelHubItem(
                id: remote.repoId,
                name: remote.name,
                repoId: remote.repoId,
                role: remote.role,
                installed: false,
                supported: true,
                active: false,
                packPath: nil,
                sizeBytes: remote.sizeBytes,
                remoteSizeBytes: remote.sizeBytes,
                cardURL: remote.cardURL,
                umaFit: makeFitBadge(bytes: remote.sizeBytes, role: remote.role, caps: remote.capabilities, name: remote.name),
                capabilities: remote.capabilities,
                hasVision: remote.hasVision,
                isDecisionCapable: remote.isDecisionCapable,
                isCoreAIBundle: false,
                isNew: freshness.isNew,
                isRecentlyUpdated: freshness.isRecentlyUpdated,
                updateAvailable: freshness.updateAvailable,
                updateBytes: freshness.updateBytes,
                updateFileCount: freshness.updateFileCount,
                createdAt: remote.createdAt,
                lastModified: remote.lastModified,
                pullProgress: pulls[remote.repoId]
            ))
        }

        return items
    }
}
