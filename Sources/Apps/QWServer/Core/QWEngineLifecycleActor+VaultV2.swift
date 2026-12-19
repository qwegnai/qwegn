// QWEngineLifecycleActor+VaultV2.swift — Multi-pack Cognitive Vault v2 state,
// auxiliary `--repo`/`--docs` mounting, symbol-graph/dense indexing, and recall.

import Foundation
import QWCore
import QWDecision
import QWEngine

public struct QWMountedVaultPackSummary: Codable, Sendable, Equatable {
    public let packName: String
    public let rootPath: String
    public let isPrimaryCortex: Bool
    public let fileCount: Int
    public let pdfFileCount: Int
    public let markdownFileCount: Int
    public let astDeclarationCount: Int
    public let hasDenseVectors: Bool
    public let enforcedKVMode: String?
    public let tokenCount: Int?

    enum CodingKeys: String, CodingKey {
        case packName = "pack_name"
        case rootPath = "root_path"
        case isPrimaryCortex = "is_primary_cortex"
        case fileCount = "file_count"
        case pdfFileCount = "pdf_file_count"
        case markdownFileCount = "markdown_file_count"
        case astDeclarationCount = "ast_declaration_count"
        case hasDenseVectors = "has_dense_vectors"
        case enforcedKVMode = "enforced_kv_mode"
        case tokenCount = "token_count"
    }
}

public struct QWDenseChunkInput: Sendable {
    public let path: String
    public let anchor: String?
    public let snippet: String

    public init(path: String, anchor: String?, snippet: String) {
        self.path = path
        self.anchor = anchor
        self.snippet = snippet
    }
}

public struct QWDeferredDenseVectorJob: Sendable {
    public let rootURL: URL
    public let packName: String
    public let gitHeadSHA: String?
    public let embedModelId: String
    public let reusedPaths: [String]
    public let reusedAnchors: [String?]
    public let reusedVectorsF16: [UInt16]
    public let dirtyChunks: [QWDenseChunkInput]
}

public struct QWVaultV2BuildOutput: Sendable {
    public let symbolGraph: QWMemorySymbolGraph?
    public let spanIndex: QWMemoryInvertedIndex?
    public let denseVectors: QWMemoryDenseVectorStore?
    public let deferredDenseJob: QWDeferredDenseVectorJob?
}

final class QWMountedVaultSetBox: @unchecked Sendable {
    private let lock = NSLock()
    private var vaultSet = QWMountedVaultSet()
    private var trackersByRootPath: [String: QWMemoryIncrementalTracker] = [:]
    private var refreshInFlightPaths: Set<String> = []
    private var nextMountGeneration: UInt64 = 0
    private var mountGenerationByRootPath: [String: UInt64] = [:]
    private var denseBuildTasks: [String: Task<Void, Never>] = [:]

    func snapshot(refreshIncremental: Bool = false) -> QWMountedVaultSet {
        guard refreshIncremental else {
            return lock.withLock { vaultSet }
        }
        let captured: [(key: String, gen: UInt64, mount: QWMountedVaultSet.PackMount, tracker: QWMemoryIncrementalTracker)] = lock.withLock {
            vaultSet.packs.compactMap { current in
                let key = current.rootURL.standardizedFileURL.path
                guard refreshInFlightPaths.insert(key).inserted else { return nil }
                let tracker = trackersByRootPath[key] ?? QWMemoryIncrementalTracker(rootURL: current.rootURL, manifest: current.manifest)
                return (key, mountGenerationByRootPath[key] ?? 0, current, tracker)
            }
        }
        guard !captured.isEmpty else { return lock.withLock { vaultSet } }
        let nowNs = DispatchTime.now().uptimeNanoseconds
        let updates = captured.map { item -> (key: String, gen: UInt64, mount: QWMountedVaultSet.PackMount?, tracker: QWMemoryIncrementalTracker) in
            var tracker = item.tracker
            return (item.key, item.gen, tracker.refreshIfNeeded(mount: item.mount, nowUptimeNs: nowNs), tracker)
        }
        return lock.withLock {
            for upd in updates {
                refreshInFlightPaths.remove(upd.key)
                guard (mountGenerationByRootPath[upd.key] ?? 0) == upd.gen,
                      let liveIdx = vaultSet.packs.firstIndex(where: { $0.rootURL.standardizedFileURL.path == upd.key }) else { continue }
                trackersByRootPath[upd.key] = upd.tracker
                guard let refreshed = upd.mount else { continue }
                let live = vaultSet.packs[liveIdx]
                var merged = refreshed.manifest
                let hasLiveDense = live.manifest.denseVectorFile != nil
                if hasLiveDense {
                    merged.denseVectorFile = live.manifest.denseVectorFile
                    merged.denseVectorDim = live.manifest.denseVectorDim
                    merged.denseVectorModel = live.manifest.denseVectorModel
                }
                nextMountGeneration &+= 1
                mountGenerationByRootPath[upd.key] = nextMountGeneration
                vaultSet.upsert(QWMountedVaultSet.PackMount(
                    packName: live.packName, rootURL: live.rootURL, manifest: merged,
                    isPrimaryCortex: live.isPrimaryCortex, symbolGraph: refreshed.symbolGraph,
                    denseVectors: hasLiveDense ? live.denseVectors : refreshed.denseVectors,
                    spanIndex: refreshed.spanIndex,
                    cacheIdentityStamp: live.cacheIdentityStamp
                ))
            }
            return vaultSet
        }
    }

    func upsert(_ mount: QWMountedVaultSet.PackMount) {
        let key = mount.rootURL.standardizedFileURL.path
        let tracker = QWMemoryIncrementalTracker(rootURL: mount.rootURL, manifest: mount.manifest)
        lock.withLock {
            vaultSet.upsert(mount)
            trackersByRootPath[key] = tracker
            nextMountGeneration &+= 1
            mountGenerationByRootPath[key] = nextMountGeneration
        }
    }

    func replaceDenseBuildTask(forRootPath key: String, task: Task<Void, Never>) {
        lock.withLock {
            denseBuildTasks[key]?.cancel()
            denseBuildTasks[key] = task
        }
    }

    func cancelDenseBuildTask(forRootPath key: String) {
        lock.withLock {
            denseBuildTasks.removeValue(forKey: key)?.cancel()
        }
    }

    func cancelAllDenseBuildTasks() {
        lock.withLock {
            for task in denseBuildTasks.values {
                task.cancel()
            }
            denseBuildTasks.removeAll()
        }
    }

    func updateDenseVectors(
        forRootPath key: String,
        denseVectors: QWMemoryDenseVectorStore,
        manifestUpdate: (inout QWMemoryManifest) -> Void
    ) {
        lock.withLock {
            guard let cur = vaultSet.packs.first(where: { $0.rootURL.standardizedFileURL.path == key }) else {
                return
            }
            var updatedManifest = cur.manifest
            manifestUpdate(&updatedManifest)
            let updatedMount = QWMountedVaultSet.PackMount(
                packName: cur.packName,
                rootURL: cur.rootURL,
                manifest: updatedManifest,
                isPrimaryCortex: cur.isPrimaryCortex,
                symbolGraph: cur.symbolGraph,
                denseVectors: denseVectors,
                spanIndex: cur.spanIndex
            )
            vaultSet.upsert(updatedMount)
        }
    }

    @discardableResult
    func unmount(matching identifier: String) -> Bool {
        lock.withLock {
            let removed = vaultSet.unmount(matching: identifier)
            let activePaths = Set(vaultSet.packs.map { $0.rootURL.standardizedFileURL.path })
            trackersByRootPath = trackersByRootPath.filter { activePaths.contains($0.key) }
            mountGenerationByRootPath = mountGenerationByRootPath.filter { activePaths.contains($0.key) }
            for (k, task) in denseBuildTasks where !activePaths.contains(k) {
                task.cancel()
                denseBuildTasks.removeValue(forKey: k)
            }
            return removed
        }
    }

    func unmountPrimaryOnly() {
        lock.withLock {
            let aux = vaultSet.packs.filter { !$0.isPrimaryCortex }
            vaultSet = QWMountedVaultSet(packs: aux)
            let activePaths = Set(aux.map { $0.rootURL.standardizedFileURL.path })
            trackersByRootPath = trackersByRootPath.filter { activePaths.contains($0.key) }
            mountGenerationByRootPath = mountGenerationByRootPath.filter { activePaths.contains($0.key) }
            for (k, task) in denseBuildTasks where !activePaths.contains(k) {
                task.cancel()
                denseBuildTasks.removeValue(forKey: k)
            }
        }
    }

    func unmountAll() {
        lock.withLock {
            vaultSet.unmountAll()
            trackersByRootPath.removeAll()
            mountGenerationByRootPath.removeAll()
            for task in denseBuildTasks.values {
                task.cancel()
            }
            denseBuildTasks.removeAll()
        }
    }

    func summaries(primaryInfo: QWEngineInfoResponse.MountedMemoryPackInfo?) -> [QWMountedVaultPackSummary] {
        let packs = lock.withLock { vaultSet.packs }
        return packs.map { p in
            let pdfs = p.manifest.files.filter { $0.sourceKind == .pdfPageSpan }.count
            let mds = p.manifest.files.filter { $0.sourceKind == .markdown }.count
            return QWMountedVaultPackSummary(
                packName: p.packName,
                rootPath: p.rootURL.path,
                isPrimaryCortex: p.isPrimaryCortex,
                fileCount: p.manifest.files.count,
                pdfFileCount: pdfs,
                markdownFileCount: mds,
                astDeclarationCount: p.symbolGraph?.declarations.count ?? 0,
                hasDenseVectors: p.denseVectors != nil,
                enforcedKVMode: p.isPrimaryCortex ? primaryInfo?.enforcedKVMode : nil,
                tokenCount: p.isPrimaryCortex ? primaryInfo?.tokenCount : nil
            )
        }
    }
}

extension QWEngineLifecycleActor {
    /// Builds and saves Vault v2 sidecar artifacts incrementally (`symbol_graph.json`, `span_index.qidx`, and optional `256d` `dense_vectors.qvec`).
    @discardableResult
    nonisolated public static func buildAndSaveVaultV2Artifacts(
        rootURL: URL,
        discoveredFiles: [QWMemoryPack.DiscoveredFile],
        manifest: inout QWMemoryManifest,
        embedBatchFn: (@Sendable ([String]) async throws -> [[Float]])? = nil,
        enableDenseVectors: Bool = true,
        existingManifest: QWMemoryManifest? = nil,
        embedModelId: String? = nil,
        inlineDenseChunkThreshold: Int = 128,
        onDenseProgress: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> QWVaultV2BuildOutput {
        let prevByPath: [String: QWMemoryManifest.FileEntry] = Dictionary(
            (existingManifest?.files ?? []).map { ($0.relativePath, $0) },
            uniquingKeysWith: { first, _ in first }
        )
        var unchangedPaths: Set<String> = []
        unchangedPaths.reserveCapacity(discoveredFiles.count)
        for file in discoveredFiles where !file.sha256.isEmpty {
            if let prev = prevByPath[file.relativePath], prev.sha256 == file.sha256 {
                unchangedPaths.insert(file.relativePath)
            }
        }

        let graphInputs = discoveredFiles.map { ($0.relativePath, $0.content) }
        let existingGraph: QWMemorySymbolGraph? = unchangedPaths.isEmpty
            ? nil
            : QWMemorySymbolGraph.load(from: rootURL, fileName: existingManifest?.symbolGraphFile ?? "symbol_graph.json")
        let symbolGraph = QWMemorySymbolGraph.updateIncremental(
            existing: existingGraph,
            files: graphInputs,
            unchangedPaths: unchangedPaths
        )
        if !symbolGraph.declarations.isEmpty {
            try symbolGraph.save(to: rootURL)
            manifest.symbolGraphFile = "symbol_graph.json"
        } else {
            manifest.symbolGraphFile = nil
        }

        let contentsByPath = Dictionary(uniqueKeysWithValues: discoveredFiles.map { ($0.relativePath, $0.content) })
        let existingSpanIdx: QWMemoryInvertedIndex? = unchangedPaths.isEmpty
            ? nil
            : QWMemoryInvertedIndex.load(
                from: QWMemoryManifest.spanIndexURL(in: rootURL, fileName: existingManifest?.spanIndexFile ?? "span_index.qidx")
            )
        let spanIdx = QWMemoryInvertedIndex.updateIncremental(
            existing: existingSpanIdx,
            entries: manifest.files,
            rootURL: rootURL,
            contentsByPath: contentsByPath,
            unchangedPaths: unchangedPaths
        )
        if !spanIdx.units.isEmpty {
            try spanIdx.save(to: QWMemoryManifest.spanIndexURL(in: rootURL))
            manifest.spanIndexFile = "span_index.qidx"
        } else {
            manifest.spanIndexFile = nil
        }

        let outGraph: QWMemorySymbolGraph? = symbolGraph.declarations.isEmpty ? nil : symbolGraph
        let outSpanIdx: QWMemoryInvertedIndex? = spanIdx.units.isEmpty ? nil : spanIdx

        guard enableDenseVectors, let embedBatchFn, !discoveredFiles.isEmpty else {
            return QWVaultV2BuildOutput(
                symbolGraph: outGraph,
                spanIndex: outSpanIdx,
                denseVectors: nil,
                deferredDenseJob: nil
            )
        }
        let denseResult = try await buildIncrementalDenseVectors(
            rootURL: rootURL,
            discoveredFiles: discoveredFiles,
            unchangedPaths: unchangedPaths,
            manifest: &manifest,
            existingManifest: existingManifest,
            embedModelId: embedModelId,
            inlineDenseChunkThreshold: inlineDenseChunkThreshold,
            embedBatchFn: embedBatchFn,
            onDenseProgress: onDenseProgress
        )
        return QWVaultV2BuildOutput(
            symbolGraph: outGraph,
            spanIndex: outSpanIdx,
            denseVectors: denseResult.store,
            deferredDenseJob: denseResult.deferredJob
        )
    }

    private nonisolated static func buildIncrementalDenseVectors(
        rootURL: URL,
        discoveredFiles: [QWMemoryPack.DiscoveredFile],
        unchangedPaths: Set<String>,
        manifest: inout QWMemoryManifest,
        existingManifest: QWMemoryManifest?,
        embedModelId: String?,
        inlineDenseChunkThreshold: Int,
        embedBatchFn: @Sendable ([String]) async throws -> [[Float]],
        onDenseProgress: (@Sendable (Int, Int) -> Void)?
    ) async throws -> (store: QWMemoryDenseVectorStore?, deferredJob: QWDeferredDenseVectorJob?) {
        let dim = QWMemoryDenseVectorStore.defaultDimension
        let resolvedEmbedId = (embedModelId?.trimmingCharacters(in: .whitespacesAndNewlines))
            .flatMap { $0.isEmpty ? nil : $0 } ?? "default"
        let prevModelId = existingManifest?.denseVectorModel?.trimmingCharacters(in: .whitespacesAndNewlines)
        let modelMatches = prevModelId != nil && prevModelId!.caseInsensitiveCompare(resolvedEmbedId) == .orderedSame
        let existingStore: QWMemoryDenseVectorStore? = modelMatches
            ? (existingManifest?.denseVectorFile).flatMap {
                QWMemoryDenseVectorStore.load(from: QWMemoryManifest.denseVectorsURL(in: rootURL, fileName: $0))
            }
            : nil

        var reusedPaths: [String] = []
        var reusedAnchors: [String?] = []
        var reusedVectorsF16: [UInt16] = []
        var dirtyFiles: [QWMemoryPack.DiscoveredFile] = []

        if let existingStore, existingStore.dimension == dim {
            let rowsByPath = existingStore.rowRangesByPath()
            for file in discoveredFiles {
                if unchangedPaths.contains(file.relativePath),
                   let rowIndices = rowsByPath[file.relativePath], !rowIndices.isEmpty {
                    for rowIdx in rowIndices {
                        let start = rowIdx * dim
                        let end = start + dim
                        guard end <= existingStore.vectorsF16.count else { continue }
                        reusedPaths.append(file.relativePath)
                        reusedAnchors.append(existingStore.anchors[rowIdx])
                        reusedVectorsF16.append(contentsOf: existingStore.vectorsF16[start..<end])
                    }
                } else {
                    dirtyFiles.append(file)
                }
            }
        } else {
            dirtyFiles = discoveredFiles
        }

        let dirtyChunks = QWMountedVaultSet.buildDenseChunkInputs(discoveredFiles: dirtyFiles).map {
            QWDenseChunkInput(path: $0.path, anchor: $0.anchor, snippet: $0.snippet)
        }

        if dirtyChunks.isEmpty {
            guard !reusedPaths.isEmpty else { return (nil, nil) }
            let merged = QWMemoryDenseVectorStore(
                dimension: dim,
                relativePaths: reusedPaths,
                anchors: reusedAnchors,
                rawVectorsF16: reusedVectorsF16
            )
            try merged.save(to: QWMemoryManifest.denseVectorsURL(in: rootURL))
            manifest.denseVectorFile = "dense_vectors.qvec"
            manifest.denseVectorDim = dim
            manifest.denseVectorModel = resolvedEmbedId
            return (merged, nil)
        }

        if dirtyChunks.count > inlineDenseChunkThreshold {
            if !modelMatches {
                manifest.denseVectorFile = nil
                manifest.denseVectorDim = nil
                manifest.denseVectorModel = nil
            }
            let job = QWDeferredDenseVectorJob(
                rootURL: rootURL.standardizedFileURL,
                packName: manifest.packName,
                gitHeadSHA: manifest.gitHeadSHA,
                embedModelId: resolvedEmbedId,
                reusedPaths: reusedPaths,
                reusedAnchors: reusedAnchors,
                reusedVectorsF16: reusedVectorsF16,
                dirtyChunks: dirtyChunks
            )
            return (modelMatches ? existingStore : nil, job)
        }

        do {
            guard let merged = try await computeAndSaveMergedDenseStore(
                rootURL: rootURL, dim: dim, reusedPaths: reusedPaths, reusedAnchors: reusedAnchors,
                reusedVectorsF16: reusedVectorsF16, dirtyChunks: dirtyChunks,
                embedBatchFn: embedBatchFn, onProgress: onDenseProgress
            ) else { return (nil, nil) }
            manifest.denseVectorFile = "dense_vectors.qvec"
            manifest.denseVectorDim = dim
            manifest.denseVectorModel = resolvedEmbedId
            return (merged, nil)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return (modelMatches ? existingStore : nil, nil)
        }
    }

    nonisolated static func computeAndSaveMergedDenseStore(
        rootURL: URL,
        dim: Int,
        reusedPaths: [String],
        reusedAnchors: [String?],
        reusedVectorsF16: [UInt16],
        dirtyChunks: [QWDenseChunkInput],
        embedBatchFn: @Sendable ([String]) async throws -> [[Float]],
        batchSize: Int = 64,
        saveToDisk: Bool = true,
        onProgress: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> QWMemoryDenseVectorStore? {
        var dirtyVectors: [[Float]] = []
        dirtyVectors.reserveCapacity(dirtyChunks.count)
        let effBatch = max(1, batchSize)
        var cursor = 0
        while cursor < dirtyChunks.count {
            try Task.checkCancellation()
            let end = min(dirtyChunks.count, cursor + effBatch)
            let texts = dirtyChunks[cursor..<end].map(\.snippet)
            let vecs = try await embedBatchFn(texts)
            guard vecs.count == texts.count else {
                throw QWDecisionError.backendFailed("embedding count mismatch (\(vecs.count) != \(texts.count))")
            }
            dirtyVectors.append(contentsOf: vecs)
            cursor = end
            onProgress?(cursor, dirtyChunks.count)
        }
        try Task.checkCancellation()
        let dirtyStore = QWMemoryDenseVectorStore(
            dimension: dim,
            relativePaths: dirtyChunks.map(\.path),
            anchors: dirtyChunks.map(\.anchor),
            vectors: dirtyVectors
        )
        let merged = QWMemoryDenseVectorStore(
            dimension: dim,
            relativePaths: reusedPaths + dirtyStore.relativePaths,
            anchors: reusedAnchors + dirtyStore.anchors,
            rawVectorsF16: reusedVectorsF16 + dirtyStore.vectorsF16
        )
        if saveToDisk {
            try merged.save(to: QWMemoryManifest.denseVectorsURL(in: rootURL))
        }
        return merged
    }

    /// Runs a large `.qvec` embedding job off the exclusive transition lock and hot-swaps into `vaultSetBox`.
    public func launchBackgroundDenseVectorBuild(_ job: QWDeferredDenseVectorJob) {
        guard let embedBatchFn = makeOptionalEmbedBatchClosure(
            expectedModelId: job.embedModelId,
            priority: .background
        ) else { return }
        let rootKey = job.rootURL.standardizedFileURL.path
        let box = self.vaultSetBox
        let log = self.logger
        log.log(.info, "[VaultV2] Queued background dense vectors for '\(job.packName)' (\(job.dirtyChunks.count) dirty + \(job.reusedPaths.count) reused chunks, model=\(job.embedModelId), idle-gated)")
        let task = Task.detached(priority: .utility) { [weak self] in
            let t0 = Date()
            do {
                guard let store = try await Self.computeAndSaveMergedDenseStore(
                    rootURL: job.rootURL,
                    dim: QWMemoryDenseVectorStore.defaultDimension,
                    reusedPaths: job.reusedPaths,
                    reusedAnchors: job.reusedAnchors,
                    reusedVectorsF16: job.reusedVectorsF16,
                    dirtyChunks: job.dirtyChunks,
                    embedBatchFn: embedBatchFn,
                    batchSize: 4,
                    saveToDisk: false
                ) else {
                    return
                }
                guard !Task.isCancelled,
                      let self,
                      let activeModel = self.decisionSidecarStatus().modelName,
                      !activeModel.isEmpty,
                      QWMountedVaultSet.PackMount.isDenseModelCompatible(
                          packModel: job.embedModelId, activeModel: activeModel
                      ) else {
                    log.log(.info, "[VaultV2] Discarded stale background dense vector build for '\(job.packName)' (sidecar changed or cancelled)")
                    return
                }
                try store.save(to: QWMemoryManifest.denseVectorsURL(in: job.rootURL))
                let dim = QWMemoryDenseVectorStore.defaultDimension
                if var diskManifest = try? QWMemoryManifest.load(from: job.rootURL),
                   diskManifest.packName == job.packName,
                   diskManifest.gitHeadSHA == job.gitHeadSHA {
                    diskManifest.denseVectorFile = "dense_vectors.qvec"
                    diskManifest.denseVectorDim = dim
                    diskManifest.denseVectorModel = job.embedModelId
                    try? diskManifest.save(to: job.rootURL)
                }
                box.updateDenseVectors(forRootPath: rootKey, denseVectors: store) { m in
                    m.denseVectorFile = "dense_vectors.qvec"
                    m.denseVectorDim = dim
                    m.denseVectorModel = job.embedModelId
                }
                let elapsed = Date().timeIntervalSince(t0)
                log.log(.info, String(
                    format: "[VaultV2] Background dense vectors ready for '%@' (%d new + %d reused chunks in %.1fs)",
                    job.packName, job.dirtyChunks.count, job.reusedPaths.count, elapsed
                ))
            } catch is CancellationError {
                log.log(.info, "[VaultV2] Cancelled background dense vector build for '\(job.packName)'")
            } catch {
                log.log(.warn, "[VaultV2] Background dense vector build failed for '\(job.packName)': \(error.localizedDescription)")
            }
        }
        box.replaceDenseBuildTask(forRootPath: rootKey, task: task)
    }

    nonisolated public func listMountedVaultPacks() -> [QWMountedVaultPackSummary] {
        vaultSetBox.summaries(primaryInfo: statusBox.getMountedMemoryPackInfo())
    }

    /// Mounts an auxiliary `--repo` or `--docs` Vault pack (building a manifest on demand when missing if `autoIndex == true`).
    @discardableResult
    public func mountAuxiliaryVaultPack(
        at rawPath: String,
        packName: String? = nil,
        autoIndexIfMissing: Bool = true,
        enableDenseVectors: Bool = true,
        overrideRoots: [String] = []
    ) async throws -> QWMountedVaultPackSummary {
        let rootURL = try resolveValidatedMemoryRootURL(at: rawPath, overrideRoots: overrideRoots)
        let manifestURL = QWMemoryManifest.manifestURL(in: rootURL)
        var manifest: QWMemoryManifest
        var vaultOut: QWVaultV2BuildOutput? = nil
        let activeEmbedModel = decisionSidecarStatus().modelName
        if FileManager.default.fileExists(atPath: manifestURL.path),
           let loaded = try? QWMemoryManifest.load(from: rootURL) {
            manifest = loaded
            if QWMemorySymbolGraph.load(from: rootURL) == nil,
               let files = try? QWMemoryPack.discoverFiles(
                   in: rootURL, includeTests: manifest.includeTests, previousManifest: manifest
               ) {
                vaultOut = try? await Self.buildAndSaveVaultV2Artifacts(
                    rootURL: rootURL,
                    discoveredFiles: files,
                    manifest: &manifest,
                    embedBatchFn: makeOptionalEmbedBatchClosure(),
                    enableDenseVectors: enableDenseVectors,
                    existingManifest: loaded,
                    embedModelId: activeEmbedModel
                )
                try? manifest.save(to: rootURL)
            }
        } else {
            guard autoIndexIfMissing else {
                throw QWMemoryPackError.cacheFileMissing(manifestURL.path)
            }
            let files = try QWMemoryPack.discoverFiles(in: rootURL, includeTests: false, includePDFs: true)
            let resolvedName = packName?.trimmingCharacters(in: .whitespacesAndNewlines)
            let effName = (resolvedName?.isEmpty == false ? resolvedName! : rootURL.lastPathComponent)
            let built = QWMemoryPack.buildEnvelope(
                packName: effName,
                rootPath: rootURL.path,
                files: files,
                maxTokens: QWMemoryVault.defaultCortexTokenBudget
            )
            let allVaultEntries = built.fileEntries.map { entry in
                QWMemoryManifest.FileEntry(
                    relativePath: entry.relativePath,
                    tier: entry.tier,
                    sha256: entry.sha256,
                    mtimeEpochSec: entry.mtimeEpochSec,
                    byteCount: entry.byteCount,
                    tokenOffset: -1,
                    tokenCount: entry.tokenCount,
                    inCortex: false,
                    symbols: entry.symbols,
                    sourceKind: entry.sourceKind,
                    spanAnchors: entry.spanAnchors
                )
            }
            let contentsByPath = Dictionary(uniqueKeysWithValues: files.map { ($0.relativePath, $0.content) })
            let semIdx = allVaultEntries.isEmpty ? nil : QWMemorySemanticIndex.build(
                entries: allVaultEntries,
                rootPath: rootURL.path,
                contentsByPath: contentsByPath
            )
            QWMemoryPack.ensureGitExclude(in: rootURL)
            manifest = QWMemoryManifest(
                packName: effName,
                rootPath: rootURL.path,
                gitHeadSHA: QWMemoryPack.currentGitHeadSHA(in: rootURL),
                files: allVaultEntries,
                caches: [],
                semanticIndex: semIdx
            )
            vaultOut = try await Self.buildAndSaveVaultV2Artifacts(
                rootURL: rootURL,
                discoveredFiles: files,
                manifest: &manifest,
                embedBatchFn: makeOptionalEmbedBatchClosure(),
                enableDenseVectors: enableDenseVectors,
                embedModelId: activeEmbedModel
            )
            try manifest.save(to: rootURL)
        }

        let isPrimary = activeMemoryPack?.rootURL.standardizedFileURL.path == rootURL.standardizedFileURL.path
        let mount = QWMountedVaultSet.PackMount(
            packName: packName ?? manifest.packName,
            rootURL: rootURL,
            manifest: manifest,
            isPrimaryCortex: isPrimary,
            symbolGraph: vaultOut?.symbolGraph,
            denseVectors: vaultOut?.denseVectors,
            spanIndex: vaultOut?.spanIndex
        )
        vaultSetBox.upsert(mount)
        if let deferred = vaultOut?.deferredDenseJob {
            launchBackgroundDenseVectorBuild(deferred)
        }
        let summaries = vaultSetBox.summaries(primaryInfo: statusBox.getMountedMemoryPackInfo())
        return summaries.first(where: { $0.rootPath == rootURL.standardizedFileURL.path }) ?? QWMountedVaultPackSummary(
            packName: mount.packName,
            rootPath: rootURL.path,
            isPrimaryCortex: isPrimary,
            fileCount: manifest.files.count,
            pdfFileCount: manifest.files.filter { $0.sourceKind == .pdfPageSpan }.count,
            markdownFileCount: manifest.files.filter { $0.sourceKind == .markdown }.count,
            astDeclarationCount: mount.symbolGraph?.declarations.count ?? 0,
            hasDenseVectors: mount.denseVectors != nil,
            enforcedKVMode: nil,
            tokenCount: nil
        )
    }

    /// Queries mounted Vault packs (and/or an explicit `workspacePath`) using Hybrid RRF, AST 1-hop slices, and screening.
    nonisolated public func queryVaultV2(
        query: String,
        workspacePath: String? = nil,
        packNames: [String]? = nil,
        maxFiles: Int = 4,
        maxTokens: Int = QWMemoryVault.defaultVaultRecallTokenBudget,
        expandASTHops: Int = 1,
        screen: Bool = true,
        includeCortexFiles: Bool = true,
        pathPrefixes: [String]? = nil,
        excludePathPrefixes: [String]? = nil,
        mode: QWMountedVaultSet.RecallMode = .hybrid,
        rerank: Bool? = nil,
        overrideRoots: [String] = []
    ) async throws -> QWVaultV2RecallOutcome {
        var set = vaultSetBox.snapshot(refreshIncremental: true)
        if let ws = workspacePath?.trimmingCharacters(in: .whitespacesAndNewlines), !ws.isEmpty {
            let rootURL = try resolveValidatedMemoryRootURL(at: ws, overrideRoots: overrideRoots)
            if !set.packs.contains(where: { $0.rootURL.standardizedFileURL.path == rootURL.standardizedFileURL.path }) {
                let manifest = try QWMemoryManifest.load(from: rootURL)
                var graph = QWMemorySymbolGraph.load(from: rootURL)
                if graph == nil, let files = try? QWMemoryPack.discoverFiles(in: rootURL, includeTests: manifest.includeTests) {
                    graph = QWMemorySymbolGraph.build(files: files.map { ($0.relativePath, $0.content) })
                }
                set.upsert(QWMountedVaultSet.PackMount(
                    rootURL: rootURL,
                    manifest: manifest,
                    isPrimaryCortex: false,
                    symbolGraph: graph
                ))
            }
        }
        let filterSet: Set<String>? = if let packNames, !packNames.isEmpty {
            Set(packNames)
        } else {
            nil
        }
        let activeModelId = decisionSidecarStatus().modelName
        let opts = QWMountedVaultSet.RecallOptions(
            maxFiles: max(1, maxFiles),
            maxTokens: max(256, maxTokens),
            includeCortexFiles: includeCortexFiles,
            expandASTHops: max(0, expandASTHops),
            screenPassages: screen,
            packFilter: filterSet,
            pathPrefixes: pathPrefixes,
            excludePathPrefixes: excludePathPrefixes,
            mode: mode,
            rerank: rerank,
            activeDenseModelId: activeModelId
        )
        let hasCompatibleDense = set.packs.contains { p in
            p.denseVectors != nil && QWMountedVaultSet.PackMount.isDenseModelCompatible(
                packModel: p.manifest.denseVectorModel, activeModel: activeModelId
            )
        }
        let embedFn: QWMountedVaultSet.EmbedQueryFn?
        if isDecisionSidecarLoaded() && hasCompatibleDense {
            embedFn = { [weak self] (q: String) -> [Float]? in
                guard let self else { return nil }
                let res = try? await self.embedTexts(
                    [q], preferredModel: activeModelId, dimensions: QWMemoryDenseVectorStore.defaultDimension
                )
                return res?.embeddings.first
            }
        } else {
            embedFn = nil
        }
        let screenFn: QWMountedVaultSet.ScreenEvalFn = { [weak self] (
            q: String,
            passages: [QWRerankPassageInput]
        ) -> (evaluated: [QWRerankScreenItem], mode: String, latencyMs: Double) in
            guard let self, self.isDecisionSidecarLoaded(), rerank != false else {
                return await QWCognitiveRails(runner: nil).evaluatePassageScreen(
                    query: q, passages: passages, relevanceThreshold: 0.15
                )
            }
            let hasCrossEncoder = await self.isSequencePairCrossEncoderSidecarLoaded()
            if rerank == nil && !hasCrossEncoder {
                return await QWCognitiveRails(runner: nil).evaluatePassageScreen(
                    query: q, passages: passages, relevanceThreshold: 0.15
                )
            }
            let rerankFn: QWCognitiveRails.RerankFn?
            if hasCrossEncoder {
                rerankFn = { (queryStr: String, docs: [String]) -> [QWRerankPairScore] in
                    try await self.rerankDocuments(query: queryStr, documents: docs).scores
                }
            } else {
                rerankFn = nil
            }
            let rails = QWCognitiveRails(
                decideFn: { req in try await self.decide(req).response },
                decideBatchFn: { reqs in try await self.decideBatch(reqs).map(\.response) },
                rerankFn: rerankFn,
                capabilities: self.decisionSidecarStatus().capabilities
            )
            return await rails.evaluatePassageScreen(
                query: q, passages: passages, relevanceThreshold: 0.15
            )
        }
        return await set.recall(query: query, options: opts, embedFn: embedFn, screenFn: screenFn)
    }

    func isSequencePairCrossEncoderSidecarLoaded() -> Bool {
        guard let cfg = decisionSidecar?.runner.backend.decisionConfig else { return false }
        if case .sequencePair = cfg.framing, case .pooledClassifier = cfg.head {
            return true
        }
        return false
    }

    func makeOptionalEmbedBatchClosure(
        expectedModelId: String? = nil,
        priority: QWGPUTurnPriority = .foreground
    ) -> (@Sendable ([String]) async throws -> [[Float]])? {
        guard decisionSidecar?.runner.backend is any QWEmbeddingExecutionBackend else {
            return nil
        }
        return { [weak self] (texts: [String]) -> [[Float]] in
            guard let self else { return [] }
            let out = try await self.embedTexts(
                texts,
                preferredModel: expectedModelId,
                normalize: true,
                dimensions: QWMemoryDenseVectorStore.defaultDimension,
                priority: priority
            )
            return out.embeddings
        }
    }
}
