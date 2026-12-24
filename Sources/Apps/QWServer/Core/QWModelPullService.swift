// QWModelPullService.swift — Hugging Face `qwegnai` catalog discovery, 0o600 cache,
// pre-flight disk checks, and single-flight cancellable model download coordinator.

import Foundation
import QWCli
import QWCore

/// Transport abstraction allowing deterministic offline mocking of Hugging Face API fetches.
public protocol QWHubHTTPTransport: Sendable {
    func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse)
}

/// Default ephemeral `URLSession` transport for Hugging Face Hub JSON API calls.
public final class QWURLSessionHubTransport: QWHubHTTPTransport, @unchecked Sendable {
    public static let shared = QWURLSessionHubTransport()
    private let session: URLSession
    private let redirectDelegate: HubRedirectDelegate

    private final class HubRedirectDelegate: NSObject, URLSessionTaskDelegate {
        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping (URLRequest?) -> Void
        ) {
            guard let targetURL = request.url,
                  Self.isAllowedRedirectURL(targetURL, originalURL: task.originalRequest?.url) else {
                completionHandler(nil)
                return
            }
            var sanitized = request
            if let origHost = task.originalRequest?.url?.host?.lowercased(),
               let nextHost = targetURL.host?.lowercased(),
               origHost != nextHost {
                sanitized.setValue(nil, forHTTPHeaderField: "Authorization")
            }
            completionHandler(sanitized)
        }

        static func isAllowedRedirectURL(_ targetURL: URL, originalURL: URL?) -> Bool {
            guard let scheme = targetURL.scheme?.lowercased(),
                  let host = targetURL.host?.lowercased() else {
                return false
            }
            if QWHttpSecurity.isLoopbackHost(host) {
                let origIsLoopback = originalURL?.host.map { QWHttpSecurity.isLoopbackHost($0) } ?? false
                return origIsLoopback && (scheme == "http" || scheme == "https")
            }
            guard scheme == "https" else { return false }
            return host == "huggingface.co" || host == "hf.co"
                || host.hasSuffix(".huggingface.co") || host.hasSuffix(".hf.co")
        }
    }

    public init() {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        cfg.timeoutIntervalForRequest = 15
        cfg.timeoutIntervalForResource = 60
        let delegate = HubRedirectDelegate()
        self.redirectDelegate = delegate
        self.session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
    }

    public func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        let (data, resp) = try await session.data(for: request)
        guard let http = resp as? HTTPURLResponse else {
            throw NSError(domain: "QWModelPullService", code: -1,
                          userInfo: [NSLocalizedDescriptionKey: "Non-HTTP response from Hugging Face"])
        }
        return (data, http)
    }
}

/// Remote `qwegnai` repository metadata enriched with exact downloadable pack size and file fingerprints.
public struct QWHubRepoEntry: Codable, Sendable, Equatable {
    public let repoId: String
    public let name: String
    public let role: String
    public let sizeBytes: Int64?
    public let cardURL: String
    public let tags: [String]
    public let capabilities: [String]
    public let createdAt: String?
    public let lastModified: String?
    public let commitSha: String?
    public let files: [QWPullFileFingerprint]?
    public let hasVision: Bool
    public let isDecisionCapable: Bool

    public init(
        repoId: String,
        name: String,
        role: String,
        sizeBytes: Int64?,
        cardURL: String,
        tags: [String] = [],
        capabilities: [String] = [],
        createdAt: String? = nil,
        lastModified: String? = nil,
        commitSha: String? = nil,
        files: [QWPullFileFingerprint]? = nil,
        hasVision: Bool = false,
        isDecisionCapable: Bool = false
    ) {
        self.repoId = repoId
        self.name = name
        self.role = role
        self.sizeBytes = sizeBytes
        self.cardURL = cardURL
        self.tags = tags
        self.capabilities = capabilities
        self.createdAt = createdAt
        self.lastModified = lastModified
        self.commitSha = commitSha
        self.files = files
        self.hasVision = hasVision
        self.isDecisionCapable = isDecisionCapable
    }
}

/// Cached or live `qwegnai` organization catalog snapshot.
public struct QWHubCatalogSnapshot: Codable, Sendable, Equatable {
    public let entries: [QWHubRepoEntry]
    public let syncState: String
    public let lastSyncedAt: Date?
    public let errorMessage: String?
    public let schemaVersion: Int

    public init(
        entries: [QWHubRepoEntry],
        syncState: String,
        lastSyncedAt: Date?,
        errorMessage: String? = nil,
        schemaVersion: Int = 2
    ) {
        self.entries = entries
        self.syncState = syncState
        self.lastSyncedAt = lastSyncedAt
        self.errorMessage = errorMessage
        self.schemaVersion = schemaVersion
    }
}

/// Errors surfaced by `QWModelPullService` pre-flight validation and Hub requests.
public enum QWModelPullError: Error, LocalizedError, Equatable, Sendable {
    case invalidRepo(String)
    case forbiddenHost(String)
    case insufficientDiskSpace(requiredBytes: Int64, availableBytes: Int64)
    case httpStatus(Int, String)

    public var errorDescription: String? {
        switch self {
        case .invalidRepo(let repo):
            return "Invalid Hugging Face repository '\(repo)'; only 'qwegnai/<model>' packs are supported."
        case .forbiddenHost(let host):
            return "Refusing Hugging Face request to untrusted host '\(host)'."
        case .insufficientDiskSpace(let req, let avail):
            let reqGiB = Double(req) / 1_073_741_824.0
            let availGiB = Double(avail) / 1_073_741_824.0
            return String(format: "Insufficient free disk space: need %.2f GiB (including 2 GiB reserve), %.2f GiB available.", reqGiB, availGiB)
        case .httpStatus(let code, let detail):
            return "Hugging Face Hub returned HTTP \(code): \(detail)"
        }
    }
}

private struct QWHubCacheDiskEnvelope: Codable {
    let schemaVersion: Int?
    let lastSyncedAt: Date
    let entries: [QWHubRepoEntry]
}

/// Coordinates `qwegnai` Hub catalog caching and single-flight cancellable checkpoint downloads.
public actor QWModelPullService {
    public typealias PullRunner = @Sendable (
        _ repo: String,
        _ folder: URL,
        _ hfBaseOverride: String?,
        _ cancelToken: QWPullCancelToken,
        _ onProgress: @escaping @Sendable (QWPullProgressSnapshot) -> Void
    ) throws -> URL

    private static let orgName = "qwegnai"
    private static let cacheTTLSeconds: TimeInterval = 900
    private static let currentCacheSchemaVersion = 2
    private static let allowedSuffixes = [".huggingface.co", ".hf.co"]
    private static let allowedExactHosts: Set<String> = ["huggingface.co", "hf.co"]
    private static let pullQueue = DispatchQueue(label: "qwg.model.pull.worker", qos: .utility, attributes: .concurrent)

    private let transport: QWHubHTTPTransport
    private let cacheFileURL: URL
    private let hfBaseOverride: String?
    private let pullRunner: PullRunner
    private let diskReserveBytes: Int64
    private let availableDiskBytesProvider: @Sendable (URL) -> Int64?

    private var cachedSnapshot: QWHubCatalogSnapshot?
    private var inFlightCatalogTask: Task<QWHubCatalogSnapshot, Never>?
    private var pullStates: [String: QWPullProgressSnapshot] = [:]
    private var pendingJobs: [(repoId: String, destinationRoot: URL)] = []
    private var activeRepoId: String?
    private var activeCancelToken: QWPullCancelToken?
    private var workerTask: Task<Void, Never>?

    public init(
        transport: QWHubHTTPTransport = QWURLSessionHubTransport.shared,
        cacheFileURL: URL = QWPaths.hubCatalogCacheFileURL,
        hfBaseOverride: String? = nil,
        diskReserveBytes: Int64 = 2 * 1_073_741_824,
        availableDiskBytesProvider: (@Sendable (URL) -> Int64?)? = nil,
        pullRunner: PullRunner? = nil
    ) {
        self.transport = transport
        self.cacheFileURL = cacheFileURL
        self.hfBaseOverride = hfBaseOverride
        self.diskReserveBytes = max(0, diskReserveBytes)
        self.availableDiskBytesProvider = availableDiskBytesProvider ?? Self.availableDiskBytes(at:)
        self.pullRunner = pullRunner ?? { repo, folder, baseOverride, cancelToken, onProgress in
            try QWCli.pullCheckpoint(
                repo: repo,
                folder: folder,
                parts: 4,
                hfBaseOverride: baseOverride,
                emitTerminalProgress: false,
                cancelToken: cancelToken,
                onProgress: onProgress
            )
        }
        self.cachedSnapshot = Self.loadDiskCache(from: cacheFileURL)
    }

    public static func validateRepoId(_ raw: String) throws -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let parts = trimmed.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2,
              parts[0].lowercased() == orgName,
              !parts[1].isEmpty,
              !trimmed.contains("..") else {
            throw QWModelPullError.invalidRepo(raw)
        }
        let leaf = String(parts[1])
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        guard leaf.unicodeScalars.allSatisfy({ allowed.contains($0) }) else {
            throw QWModelPullError.invalidRepo(raw)
        }
        return "\(orgName)/\(leaf)"
    }

    public static func resolvedHFBaseURL(override: String? = nil) throws -> String {
        let env = ProcessInfo.processInfo.environment
        let raw = (override ?? env["QWEGN_HF_API_URL"] ?? env["HF_ENDPOINT"] ?? "https://huggingface.co")
            .trimmingCharacters(in: CharacterSet(charactersIn: " /\t\n\r"))
        guard let comps = URLComponents(string: raw),
              let scheme = comps.scheme?.lowercased(),
              let host = comps.host?.lowercased() else {
            throw QWModelPullError.forbiddenHost(raw)
        }
        let isLoopback = QWHttpSecurity.isLoopbackHost(host)
        if isLoopback && (scheme == "http" || scheme == "https") {
            return raw
        }
        guard scheme == "https",
              allowedExactHosts.contains(host) || allowedSuffixes.contains(where: { host.hasSuffix($0) }) else {
            throw QWModelPullError.forbiddenHost(host)
        }
        return raw
    }

    public static func availableDiskBytes(at url: URL) -> Int64? {
        let fm = FileManager.default
        var probe = url.standardizedFileURL
        while !fm.fileExists(atPath: probe.path) {
            let parent = probe.deletingLastPathComponent()
            if parent.path == probe.path { break }
            probe = parent
        }
        let keys: Set<URLResourceKey> = [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey]
        guard let values = try? probe.resourceValues(forKeys: keys) else { return nil }
        if let important = values.volumeAvailableCapacityForImportantUsage, important > 0 {
            return important
        }
        if let basic = values.volumeAvailableCapacity {
            return Int64(basic)
        }
        return nil
    }

    public func catalog(forceRefresh: Bool = false) async -> QWHubCatalogSnapshot {
        if !forceRefresh,
           let cached = cachedSnapshot ?? Self.loadDiskCache(from: cacheFileURL),
           let syncedAt = cached.lastSyncedAt,
           cached.schemaVersion >= Self.currentCacheSchemaVersion,
           Date().timeIntervalSince(syncedAt) < Self.cacheTTLSeconds {
            cachedSnapshot = cached
            return QWHubCatalogSnapshot(
                entries: cached.entries,
                syncState: "cached",
                lastSyncedAt: syncedAt,
                schemaVersion: cached.schemaVersion
            )
        }
        if let existing = inFlightCatalogTask {
            return await existing.value
        }
        let task = Task { [weak self] () -> QWHubCatalogSnapshot in
            guard let self else {
                return QWHubCatalogSnapshot(entries: [], syncState: "offline", lastSyncedAt: nil)
            }
            return await self.fetchRemoteCatalog()
        }
        inFlightCatalogTask = task
        let result = await task.value
        inFlightCatalogTask = nil
        return result
    }

    public func allPullSnapshots() -> [String: QWPullProgressSnapshot] {
        pullStates
    }

    public func enqueuePull(repo rawRepo: String, destinationRoot: URL) async throws -> QWPullProgressSnapshot {
        let repoId = try Self.validateRepoId(rawRepo)
        if let current = pullStates[repoId],
           current.phase == "queueing" || current.phase == "fetching_tree" || current.phase == "downloading" {
            return current
        }
        let leaf = String(repoId.split(separator: "/").last ?? "")
        let destDir = destinationRoot.appendingPathComponent(leaf, isDirectory: true)
        let entry = cachedSnapshot?.entries.first(where: { $0.repoId == repoId })
        let knownBytes = entry?.sizeBytes ?? 0
        let requiredDownloadBytes: Int64
        if FileManager.default.fileExists(atPath: destDir.path),
           let remoteFiles = entry?.files, !remoteFiles.isEmpty {
            requiredDownloadBytes = QWPullDiff.diff(remoteFiles: remoteFiles, localPackPath: destDir.path).updateBytes
        } else {
            requiredDownloadBytes = knownBytes
        }
        if requiredDownloadBytes > 0, let freeBytes = availableDiskBytesProvider(destinationRoot) {
            let needed = requiredDownloadBytes + diskReserveBytes
            if freeBytes < needed {
                throw QWModelPullError.insufficientDiskSpace(requiredBytes: needed, availableBytes: freeBytes)
            }
        }
        try FileManager.default.createDirectory(at: destinationRoot, withIntermediateDirectories: true)
        let queued = QWPullProgressSnapshot(
            repoId: repoId,
            phase: "queueing",
            downloadedBytes: 0,
            totalBytes: knownBytes,
            bytesPerSecond: 0,
            completedFiles: 0,
            totalFiles: 0,
            currentFile: nil,
            destinationPath: destDir.path
        )
        pullStates[repoId] = queued
        if !pendingJobs.contains(where: { $0.repoId == repoId }) {
            pendingJobs.append((repoId, destinationRoot))
        }
        startWorkerIfNeeded()
        return queued
    }

    public func cancelPull(repo rawRepo: String) -> QWPullProgressSnapshot? {
        guard let repoId = try? Self.validateRepoId(rawRepo) else { return nil }
        pendingJobs.removeAll { $0.repoId == repoId }
        if activeRepoId == repoId {
            activeCancelToken?.cancel()
        }
        if let prev = pullStates[repoId],
           prev.phase == "queueing" || prev.phase == "fetching_tree" || prev.phase == "downloading" {
            let cancelled = QWPullProgressSnapshot(
                repoId: repoId,
                phase: "cancelled",
                downloadedBytes: prev.downloadedBytes,
                totalBytes: prev.totalBytes,
                bytesPerSecond: 0,
                completedFiles: prev.completedFiles,
                totalFiles: prev.totalFiles,
                currentFile: prev.currentFile,
                destinationPath: prev.destinationPath
            )
            pullStates[repoId] = cancelled
            return cancelled
        }
        return pullStates[repoId]
    }

    public func cancelAll() {
        pendingJobs.removeAll()
        activeCancelToken?.cancel()
        workerTask?.cancel()
        workerTask = nil
    }

    private func startWorkerIfNeeded() {
        guard workerTask == nil else { return }
        workerTask = Task { [weak self] in
            await self?.drainQueue()
        }
    }

    private func drainQueue() async {
        defer {
            activeRepoId = nil
            activeCancelToken = nil
            workerTask = nil
        }
        while !pendingJobs.isEmpty {
            let job = pendingJobs.removeFirst()
            let repoId = job.repoId
            let token = QWPullCancelToken()
            activeRepoId = repoId
            activeCancelToken = token

            let baseURL = try? Self.resolvedHFBaseURL(override: hfBaseOverride)
            let runner = self.pullRunner
            let progressHandler: @Sendable (QWPullProgressSnapshot) -> Void = { [weak self] snap in
                Task { [weak self] in
                    await self?.applyProgress(snap)
                }
            }
            do {
                let destURL = try await withCheckedThrowingContinuation { (cont: CheckedContinuation<URL, Error>) in
                    Self.pullQueue.async {
                        do {
                            let url = try runner(repoId, job.destinationRoot, baseURL, token, progressHandler)
                            cont.resume(returning: url)
                        } catch {
                            cont.resume(throwing: error)
                        }
                    }
                }
                if let expectedSha = cachedSnapshot?.entries.first(where: { $0.repoId == repoId })?.commitSha,
                   !expectedSha.isEmpty, let rec = QWPullReceipt.load(from: destURL), rec.commitSha == nil {
                    QWPullReceipt.save(QWPullReceipt(repoId: rec.repoId, commitSha: expectedSha, pulledAt: rec.pulledAt, files: rec.files), to: destURL)
                }
                syncCachedEntryFromReceipt(repoId: repoId, destURL: destURL)
                let prev = pullStates[repoId]
                let finalTotal = prev?.totalBytes ?? 0
                pullStates[repoId] = QWPullProgressSnapshot(
                    repoId: repoId,
                    phase: "completed",
                    downloadedBytes: finalTotal > 0 ? finalTotal : (prev?.downloadedBytes ?? 0),
                    totalBytes: finalTotal,
                    bytesPerSecond: 0,
                    completedFiles: prev?.totalFiles ?? 0,
                    totalFiles: prev?.totalFiles ?? 0,
                    currentFile: nil,
                    destinationPath: destURL.path
                )
            } catch is CancellationError {
                let prev = pullStates[repoId]
                pullStates[repoId] = QWPullProgressSnapshot(
                    repoId: repoId,
                    phase: "cancelled",
                    downloadedBytes: prev?.downloadedBytes ?? 0,
                    totalBytes: prev?.totalBytes ?? 0,
                    bytesPerSecond: 0,
                    completedFiles: prev?.completedFiles ?? 0,
                    totalFiles: prev?.totalFiles ?? 0,
                    currentFile: prev?.currentFile,
                    destinationPath: prev?.destinationPath
                )
            } catch {
                if token.isCancelled {
                    let prev = pullStates[repoId]
                    pullStates[repoId] = QWPullProgressSnapshot(
                        repoId: repoId,
                        phase: "cancelled",
                        downloadedBytes: prev?.downloadedBytes ?? 0,
                        totalBytes: prev?.totalBytes ?? 0,
                        bytesPerSecond: 0,
                        completedFiles: prev?.completedFiles ?? 0,
                        totalFiles: prev?.totalFiles ?? 0,
                        currentFile: prev?.currentFile,
                        destinationPath: prev?.destinationPath
                    )
                } else {
                    let prev = pullStates[repoId]
                    pullStates[repoId] = QWPullProgressSnapshot(
                        repoId: repoId,
                        phase: "error",
                        downloadedBytes: prev?.downloadedBytes ?? 0,
                        totalBytes: prev?.totalBytes ?? 0,
                        bytesPerSecond: 0,
                        completedFiles: prev?.completedFiles ?? 0,
                        totalFiles: prev?.totalFiles ?? 0,
                        currentFile: prev?.currentFile,
                        destinationPath: prev?.destinationPath,
                        errorMessage: error.localizedDescription
                    )
                }
            }
            activeRepoId = nil
            activeCancelToken = nil
        }
    }

    private func syncCachedEntryFromReceipt(repoId: String, destURL: URL) {
        guard let receipt = QWPullReceipt.load(from: destURL),
              let snap = cachedSnapshot,
              let idx = snap.entries.firstIndex(where: { $0.repoId == repoId }) else {
            return
        }
        let sortedFiles = receipt.files.values.sorted { $0.path < $1.path }
        let total = sortedFiles.reduce(Int64(0)) { $0 + $1.size }
        let old = snap.entries[idx]
        var updated = snap.entries
        updated[idx] = QWHubRepoEntry(
            repoId: old.repoId,
            name: old.name,
            role: old.role,
            sizeBytes: total > 0 ? total : old.sizeBytes,
            cardURL: old.cardURL,
            tags: old.tags,
            capabilities: old.capabilities,
            createdAt: old.createdAt,
            lastModified: old.lastModified,
            commitSha: receipt.commitSha ?? old.commitSha,
            files: sortedFiles,
            hasVision: old.hasVision,
            isDecisionCapable: old.isDecisionCapable
        )
        cachedSnapshot = QWHubCatalogSnapshot(
            entries: updated,
            syncState: snap.syncState,
            lastSyncedAt: snap.lastSyncedAt,
            errorMessage: snap.errorMessage
        )
        if let syncedAt = snap.lastSyncedAt {
            Self.saveDiskCache(entries: updated, syncedAt: syncedAt, to: cacheFileURL)
        }
    }

    private func applyProgress(_ snap: QWPullProgressSnapshot) {
        guard let existing = pullStates[snap.repoId],
              existing.phase == "cancelled" || existing.phase == "completed" else {
            pullStates[snap.repoId] = snap
            return
        }
    }

    private func fetchRemoteCatalog() async -> QWHubCatalogSnapshot {
        do {
            let base = try Self.resolvedHFBaseURL(override: hfBaseOverride)
            guard let listURL = URL(string: "\(base)/api/models?author=\(Self.orgName)&limit=100&full=true") else {
                throw QWModelPullError.invalidRepo(Self.orgName)
            }
            let (listData, listResp) = try await transport.data(for: makeHFRequest(url: listURL))
            guard (200...299).contains(listResp.statusCode) else {
                throw QWModelPullError.httpStatus(listResp.statusCode, "models list")
            }
            guard let rawArray = try JSONSerialization.jsonObject(with: listData) as? [[String: Any]] else {
                throw QWModelPullError.httpStatus(listResp.statusCode, "unexpected JSON format")
            }

            let candidates = rawArray.compactMap { obj -> HubCandidate? in
                guard let rawId = obj["id"] as? String ?? obj["modelId"] as? String,
                      (obj["private"] as? Bool) != true,
                      (obj["gated"] as? Bool) != true,
                      let validated = try? Self.validateRepoId(rawId) else {
                    return nil
                }
                let tags = (obj["tags"] as? [String]) ?? []
                let createdAt = obj["createdAt"] as? String
                let lastMod = obj["lastModified"] as? String
                let sha = obj["sha"] as? String
                return HubCandidate(
                    repoId: validated,
                    tags: tags,
                    createdAt: createdAt,
                    lastModified: lastMod,
                    commitSha: sha
                )
            }

            let prevEntries = (cachedSnapshot ?? Self.loadDiskCache(from: cacheFileURL))?.entries ?? []
            let previousByRepo = Dictionary(prevEntries.map { ($0.repoId, $0) }, uniquingKeysWith: { _, last in last })
            let resolved = await resolveEntriesWithBoundedTreeFetch(candidates: candidates, baseURL: base, previousByRepo: previousByRepo)
            let sorted = resolved.sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
            let now = Date()
            let snap = QWHubCatalogSnapshot(entries: sorted, syncState: "live", lastSyncedAt: now)
            cachedSnapshot = snap
            Self.saveDiskCache(entries: sorted, syncedAt: now, to: cacheFileURL)
            return snap
        } catch {
            if let fallback = cachedSnapshot ?? Self.loadDiskCache(from: cacheFileURL) {
                cachedSnapshot = fallback
                return QWHubCatalogSnapshot(
                    entries: fallback.entries,
                    syncState: "offline",
                    lastSyncedAt: fallback.lastSyncedAt,
                    errorMessage: error.localizedDescription
                )
            }
            return QWHubCatalogSnapshot(
                entries: [],
                syncState: "offline",
                lastSyncedAt: nil,
                errorMessage: error.localizedDescription
            )
        }
    }

    private struct HubCandidate: Sendable {
        let repoId: String
        let tags: [String]
        let createdAt: String?
        let lastModified: String?
        let commitSha: String?
    }

    private func resolveEntriesWithBoundedTreeFetch(
        candidates: [HubCandidate],
        baseURL: String,
        previousByRepo: [String: QWHubRepoEntry]
    ) async -> [QWHubRepoEntry] {
        var results: [QWHubRepoEntry] = []
        let chunkSize = 6
        for start in stride(from: 0, to: candidates.count, by: chunkSize) {
            let slice = candidates[start..<min(candidates.count, start + chunkSize)]
            let batch = await withTaskGroup(of: QWHubRepoEntry.self) { group in
                for item in slice {
                    let prev = previousByRepo[item.repoId]
                    group.addTask { await self.buildRepoEntry(item: item, baseURL: baseURL, previous: prev) }
                }
                var out: [QWHubRepoEntry] = []
                for await entry in group { out.append(entry) }
                return out
            }
            results.append(contentsOf: batch)
        }
        return results
    }

    private func fetchRepoTreeEntries(repoId: String, baseURL: String) async -> [[String: Any]]? {
        guard let treeURL = URL(string: "\(baseURL)/api/models/\(repoId)/tree/main?recursive=true") else { return nil }
        for attempt in 0..<2 {
            guard let (treeData, resp) = try? await transport.data(for: makeHFRequest(url: treeURL)) else {
                return nil
            }
            if (200...299).contains(resp.statusCode) {
                return try? JSONSerialization.jsonObject(with: treeData) as? [[String: Any]]
            }
            if attempt == 0 && (resp.statusCode == 429 || (500...599).contains(resp.statusCode)) {
                let rawDelay = resp.value(forHTTPHeaderField: "Retry-After").flatMap(Double.init) ?? 0.5
                let clamped = min(2.0, max(0.25, rawDelay))
                try? await Task.sleep(nanoseconds: UInt64(clamped * 1_000_000_000))
                continue
            }
            return nil
        }
        return nil
    }

    private func buildRepoEntry(
        item: HubCandidate,
        baseURL: String,
        previous: QWHubRepoEntry?
    ) async -> QWHubRepoEntry {
        let name = String(item.repoId.split(separator: "/").last ?? "")
        let lowerName = name.lowercased()
        let lowerTags = Set(item.tags.map { $0.lowercased() })
        var totalSize: Int64? = nil
        var paths: [String] = []
        var parsedFiles: [QWPullFileFingerprint]? = nil
        let prevFiles = (previous?.files?.isEmpty == false) ? previous?.files : nil
        let shaMatches = previous?.commitSha != nil && !(item.commitSha ?? "").isEmpty && previous?.commitSha == item.commitSha
        if shaMatches, let cachedFiles = prevFiles {
            parsedFiles = cachedFiles
        } else if let entries = await fetchRepoTreeEntries(repoId: item.repoId, baseURL: baseURL) {
            parsedFiles = QWPullDiff.parseHFFileTreeEntries(entries)
        } else if let cachedFiles = prevFiles, item.commitSha == nil || previous?.commitSha == item.commitSha {
            parsedFiles = cachedFiles
        }
        if let files = parsedFiles {
            paths = files.map { $0.path.lowercased() }
            if !files.isEmpty { totalSize = files.reduce(Int64(0)) { $0 + $1.size } }
        }

        let isDrafter = lowerName.contains("dflash") || lowerName.contains("dspine")
            || lowerTags.contains("drafter")
        let isDecision = lowerTags.contains("decision")
            || lowerName.hasPrefix("d1-")
            || lowerName.contains("-decision")
            || lowerName.contains("_decision")
            || paths.contains(where: { $0 == "decision.json" || $0.hasSuffix("/decision.json") })
        let role = isDrafter ? "drafter" : (isDecision ? "decision" : "primary")
        let hasVision = lowerTags.contains("vision")
            || lowerTags.contains("image-text-to-text")
            || lowerTags.contains("multimodal")
            || lowerName.contains("-vl")
            || lowerName.contains("inkling-2")
            || paths.contains(where: { $0.contains("vision") })

        var caps: [String] = []
        if isDrafter {
            caps.append(lowerName.contains("dspine") ? "DSpine" : "DFlash 2")
        } else {
            if let qLabel = Self.extractQuantLabel(from: name) { caps.append(qLabel) }
            if hasVision { caps.append("Vision") }
            if isDecision { caps.append("Decision") }
            if paths.contains(where: { $0.hasSuffix("ngram.bin") }) { caps.append("PLE") }
            if paths.contains(where: { $0.hasSuffix(".qlsa") }) { caps.append("LSA") }
            if paths.contains(where: { $0.contains("dflash") || $0.contains("dspark") }) { caps.append("Speculative") }
        }

        return QWHubRepoEntry(
            repoId: item.repoId,
            name: name,
            role: role,
            sizeBytes: totalSize,
            cardURL: "\(baseURL)/\(item.repoId)",
            tags: item.tags,
            capabilities: caps,
            createdAt: item.createdAt,
            lastModified: item.lastModified,
            commitSha: item.commitSha,
            files: parsedFiles,
            hasVision: hasVision,
            isDecisionCapable: isDecision
        )
    }

    private static func extractQuantLabel(from name: String) -> String? {
        if let range = name.range(of: #"QWP[-_][A-Za-z0-9_-]+"#, options: .regularExpression) {
            return String(name[range])
        }
        return nil
    }

    private func makeHFRequest(url: URL) -> URLRequest {
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 15)
        if let token = ProcessInfo.processInfo.environment["HF_TOKEN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        req.setValue("qwegine/\(QWVersion.current)", forHTTPHeaderField: "User-Agent")
        return req
    }

    private static func loadDiskCache(from url: URL) -> QWHubCatalogSnapshot? {
        guard FileManager.default.fileExists(atPath: url.path),
              let data = try? Data(contentsOf: url) else { return nil }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        guard let env = try? dec.decode(QWHubCacheDiskEnvelope.self, from: data) else { return nil }
        return QWHubCatalogSnapshot(
            entries: env.entries,
            syncState: "cached",
            lastSyncedAt: env.lastSyncedAt,
            schemaVersion: env.schemaVersion ?? 1
        )
    }

    private static func saveDiskCache(entries: [QWHubRepoEntry], syncedAt: Date, to url: URL) {
        do {
            try QWPaths.ensurePrivateDirectory(url.deletingLastPathComponent())
            let enc = JSONEncoder()
            enc.outputFormatting = [.sortedKeys]
            enc.dateEncodingStrategy = .iso8601
            let envelope = QWHubCacheDiskEnvelope(
                schemaVersion: currentCacheSchemaVersion,
                lastSyncedAt: syncedAt,
                entries: entries
            )
            let data = try enc.encode(envelope)
            try data.write(to: url, options: .atomic)
            QWPaths.setPrivateFilePermissions(atPath: url.path)
        } catch {
            // Cache persistence is best-effort; never fail live catalog listing.
        }
    }
}
