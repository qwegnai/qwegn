// QWServerMemoryIndexPerfTests.swift — Regression tests for zero-reload mount/index,
// incremental dense vector reuse, background dense builds, and zero-copy index->mount handoff.

import Foundation
import QWCore
import QWDecision
import QWEngine
import QWKV
import QWToken
import XCTest
@testable import QWServer

final class QWServerMemoryIndexPerfTests: XCTestCase {
    private func makeMinimalTokenizerAndTemplate() throws -> (QWTokenizer, QWChatTemplate) {
        var vocab: [String: Int] = ["<|im_start|>": 0, "<|im_end|>": 1]
        for b in 0..<256 {
            vocab[String(format: "<0x%02X>", b)] = 2 + b
        }
        let root: [String: Any] = [
            "version": "1.0",
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": false]
                ]
            ],
            "model": ["type": "BPE", "byte_fallback": true, "vocab": vocab, "merges": [] as [String]],
            "added_tokens": [
                ["id": 0, "content": "<|im_start|>", "special": true],
                ["id": 1, "content": "<|im_end|>", "special": true],
            ]
        ]
        let tok = try QWTokenizer(json: try JSONSerialization.data(withJSONObject: root))
        let tpl = try QWChatTemplate(source: "{% for m in messages %}{{ m.content }}{% endfor %}")
        return (tok, tpl)
    }

    private static func makeZeroCopyStubBackend(
        config: QWEngineLifecycleActor.Config,
        tokens: [Int],
        cacheBytes: Int
    ) -> StubModelBackend {
        let box = LockedStateBox<StubModelBackend?>(nil)
        let backend = StubModelBackend(
            config: config,
            onBuildPrefixCache: { _, outputURL, pinAsSharedBase, _ in
                try FileManager.default.createDirectory(
                    at: outputURL.deletingLastPathComponent(), withIntermediateDirectories: true
                )
                try Data(repeating: 0x5A, count: cacheBytes).write(to: outputURL)
                if pinAsSharedBase {
                    box.get()?.prefixCache = QWPrefixCacheState(
                        isConfigured: true, warmBytes: cacheBytes, ssdBytes: 0, warmEntries: 1, ssdEntries: 0
                    )
                }
                return cacheBytes
            },
            onMountPrefixCache: { _ in
                box.get()?.prefixCache = QWPrefixCacheState(
                    isConfigured: true, warmBytes: cacheBytes, ssdBytes: 0, warmEntries: 1, ssdEntries: 0
                )
                return (tokens, cacheBytes)
            },
            onUnmountPrefixCache: {
                QWPrefixCacheState(isConfigured: true, warmBytes: 0, ssdBytes: 0, warmEntries: 0, ssdEntries: 0)
            }
        )
        box.set(backend)
        return backend
    }

    func testMountAndIndexAvoidSpuriousModelReloadAndUseZeroCopyHandoff() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_noreload_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        try "public struct AlphaPerf { public let v = 1 }\n".write(
            to: root.appendingPathComponent("Alpha.swift"), atomically: true, encoding: .utf8
        )
        try "public struct BetaPerf { public let v = 2 }\n".write(
            to: root.appendingPathComponent("Beta.swift"), atomically: true, encoding: .utf8
        )

        let loadCount = LockedStateBox(0)
        let backendBox = LockedStateBox<StubModelBackend?>(nil)
        let (tok, tpl) = try makeMinimalTokenizerAndTemplate()
        let cfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/test.qwp", modelName: "test-model",
            maxContext: 65536, kvMode: .q4,
            lsaConfig: QWLSAConfig(mode: .auto, clusterBlock: QWLSAConfig.defaultClusterBlock),
            host: "127.0.0.1", port: 0
        )
        let actor = QWEngineLifecycleActor(
            config: cfg,
            logger: QWServerLogger(level: .none),
            load: { loadedCfg, _, _ in
                loadCount.set(loadCount.get() + 1)
                let b = Self.makeZeroCopyStubBackend(
                    config: loadedCfg, tokens: Array(repeating: 4, count: 64), cacheBytes: 2048
                )
                backendBox.set(b)
                return QWEngineLifecycleActor.LoadedState(modelBackend: b, tokenizer: tok, chatTemplate: tpl)
            }
        )
        actor.configureAllowedWorkspaceRoots([root.path])
        _ = try await actor.ensureLoaded()
        XCTAssertEqual(loadCount.get(), 1)

        // Indexing + mounting with matching kv=q4, lsa=auto, cluster=512 must NOT unload/reload the model,
        // and must reuse the pinned prefix without calling mountStandalonePrefixCache().
        let idxRes = try await actor.indexMemoryPack(request: QWMemoryIndexRequest(
            path: root.path, kvMode: "q4", lsaMode: "auto", mountAfterIndex: true, stream: false
        ))
        XCTAssertEqual(loadCount.get(), 1, "indexMemoryPack must not spuriously reload when LSA/KV/ctx match")
        XCTAssertEqual(idxRes.mounted?.modifiedFileCount, 0)
        XCTAssertEqual(backendBox.get()?.mountCount, 0, "Zero-copy handoff must skip SSD reload when pinned")

        // Re-mounting via mountMemoryPack must also keep loadCount == 1.
        _ = try await actor.mountMemoryPack(at: root.path, waitForInFlight: false, skipIfAlreadyMounted: false)
        XCTAssertEqual(loadCount.get(), 1, "mountMemoryPack must not spuriously reload when LSA/KV/ctx match")
    }

    func testIncrementalDenseVectorsReuseUnchangedFilesAndInvalidateOnModelChange() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_inc_qvec_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        for name in ["One.swift", "Two.swift", "Three.swift", "Four.swift"] {
            try "public struct \(name.dropLast(6)) { public let x = 1 }\n".write(
                to: root.appendingPathComponent(name), atomically: true, encoding: .utf8
            )
        }

        let embeddedSnippets = LockedStateBox<[String]>([])
        let embedFn: @Sendable ([String]) async throws -> [[Float]] = { texts in
            var cur = embeddedSnippets.get()
            cur.append(contentsOf: texts)
            embeddedSnippets.set(cur)
            return texts.map { t in
                let v = Float(max(1, t.utf8.count % 97))
                var vec = [Float](repeating: 0, count: QWMemoryDenseVectorStore.defaultDimension)
                vec[0] = v
                vec[1] = 1.0
                return vec
            }
        }

        let files1 = try QWMemoryPack.discoverFiles(in: root)
        var manifest1 = QWMemoryManifest(
            packName: "qvec-inc",
            rootPath: root.path,
            files: files1.map {
                QWMemoryManifest.FileEntry(
                    relativePath: $0.relativePath, tier: $0.tier, sha256: $0.sha256,
                    mtimeEpochSec: $0.mtimeEpochSec, byteCount: $0.byteCount,
                    tokenOffset: -1, tokenCount: 8, inCortex: false,
                    sourceKind: $0.sourceKind, spanAnchors: $0.spanAnchors
                )
            }
        )
        let out1 = try await QWEngineLifecycleActor.buildAndSaveVaultV2Artifacts(
            rootURL: root, discoveredFiles: files1, manifest: &manifest1,
            embedBatchFn: embedFn, enableDenseVectors: true, embedModelId: "embed-v1"
        )
        XCTAssertEqual(embeddedSnippets.get().count, 4)
        XCTAssertEqual(manifest1.denseVectorModel, "embed-v1")
        let store1 = try XCTUnwrap(out1.denseVectors)
        let oneRowIdx = try XCTUnwrap(store1.rowRangesByPath()["One.swift"]?.first)
        let dim = QWMemoryDenseVectorStore.defaultDimension
        let oneVec1 = Array(store1.vectorsF16[(oneRowIdx * dim)..<((oneRowIdx + 1) * dim)])

        // Edit Two.swift (different size + content), re-run with same embedModelId: only Two.swift embeds!
        embeddedSnippets.set([])
        try "public struct TwoUpdated { public let x = 999; public func extra() -> Int { 2 } }\n".write(
            to: root.appendingPathComponent("Two.swift"), atomically: true, encoding: .utf8
        )
        let files2 = try QWMemoryPack.discoverFiles(in: root, previousManifest: manifest1)
        var manifest2 = manifest1
        manifest2.files = files2.map {
            QWMemoryManifest.FileEntry(
                relativePath: $0.relativePath, tier: $0.tier, sha256: $0.sha256,
                mtimeEpochSec: $0.mtimeEpochSec, byteCount: $0.byteCount,
                tokenOffset: -1, tokenCount: 8, inCortex: false,
                sourceKind: $0.sourceKind, spanAnchors: $0.spanAnchors
            )
        }
        let out2 = try await QWEngineLifecycleActor.buildAndSaveVaultV2Artifacts(
            rootURL: root, discoveredFiles: files2, manifest: &manifest2,
            embedBatchFn: embedFn, enableDenseVectors: true,
            existingManifest: manifest1, embedModelId: "embed-v1"
        )
        XCTAssertEqual(embeddedSnippets.get().count, 1)
        XCTAssertTrue(embeddedSnippets.get()[0].hasPrefix("Two.swift"))
        let store2 = try XCTUnwrap(out2.denseVectors)
        let oneRowIdx2 = try XCTUnwrap(store2.rowRangesByPath()["One.swift"]?.first)
        let oneVec2 = Array(store2.vectorsF16[(oneRowIdx2 * dim)..<((oneRowIdx2 + 1) * dim)])
        XCTAssertEqual(oneVec1, oneVec2, "Unchanged file dense vector must be preserved bit-identically")

        // Change embedModelId -> must recompute all 4 files.
        embeddedSnippets.set([])
        var manifest3 = manifest2
        _ = try await QWEngineLifecycleActor.buildAndSaveVaultV2Artifacts(
            rootURL: root, discoveredFiles: files2, manifest: &manifest3,
            embedBatchFn: embedFn, enableDenseVectors: true,
            existingManifest: manifest2, embedModelId: "embed-v2"
        )
        XCTAssertEqual(embeddedSnippets.get().count, 4)
        XCTAssertEqual(manifest3.denseVectorModel, "embed-v2")
    }

    func testDeferredBackgroundDenseBuildHotSwapsMountedVaultSet() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_bg_qvec_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        for i in 1...4 {
            try "public struct BgNode\(i) { public let id = \(i) }\n".write(
                to: root.appendingPathComponent("BgNode\(i).swift"), atomically: true, encoding: .utf8
            )
        }

        let embedCalled = LockedStateBox(false)
        let decCfg = QWDecisionModelConfig(
            framing: .sequencePair(maxLength: 512),
            topology: .bidirectionalEncoder(isolateMediaPrefix: false),
            head: .pooledClassifier(pooling: .meanNonPad, numLabels: 2, id2label: [:])
        )
        let stubEmbed = StubEmbeddingDecisionBackend(
            decisionConfig: decCfg,
            embeddingDimension: QWMemoryDenseVectorStore.defaultDimension,
            onEvaluate: { _ in QWDecisionBackendOutput(slotOutputs: [], promptTokens: 0, latencyMs: 0.1) },
            onEmbed: { batches, _, _, _ in
                let vecs = batches.map { _ in
                    var v = [Float](repeating: 0, count: QWMemoryDenseVectorStore.defaultDimension)
                    v[0] = 1.0
                    return v
                }
                embedCalled.set(true)
                return (vecs, batches.count, 0.2)
            }
        )
        let (tok, _) = try makeMinimalTokenizerAndTemplate()
        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(packPath: "/dummy/m.qwp", modelName: "m", host: "127.0.0.1", port: 0),
            logger: QWServerLogger(level: .none),
            decisionLoader: { _, _, _, _, _ in
                QWLoadedDecisionSidecar(
                    runner: QWDecisionRunner(tokenizer: tok, backend: stubEmbed),
                    modelName: "test-embedder",
                    packPath: "/dummy/emb.qwp",
                    backendKind: "stub",
                    computeUnit: "cpu",
                    estimatedBytes: 1024
                )
            }
        )
        actor.configureAllowedWorkspaceRoots([root.path])
        _ = try await actor.loadDecisionSidecar(packPath: "/dummy/emb.qwp")

        let files = try QWMemoryPack.discoverFiles(in: root)
        let entries = files.map {
            QWMemoryManifest.FileEntry(
                relativePath: $0.relativePath, tier: $0.tier, sha256: $0.sha256,
                mtimeEpochSec: $0.mtimeEpochSec, byteCount: $0.byteCount,
                tokenOffset: -1, tokenCount: 8, inCortex: false,
                sourceKind: $0.sourceKind, spanAnchors: $0.spanAnchors
            )
        }
        var manifest = QWMemoryManifest(packName: "bg-pack", rootPath: root.path, gitHeadSHA: "abc123", files: entries)
        let out = try await QWEngineLifecycleActor.buildAndSaveVaultV2Artifacts(
            rootURL: root, discoveredFiles: files, manifest: &manifest,
            embedBatchFn: { _ in [] }, enableDenseVectors: true,
            embedModelId: "test-embedder", inlineDenseChunkThreshold: 1
        )
        try manifest.save(to: root)
        let job = try XCTUnwrap(out.deferredDenseJob)
        XCTAssertEqual(job.dirtyChunks.count, 4)

        await actor.vaultSetBox.upsert(QWMountedVaultSet.PackMount(
            packName: "bg-pack", rootURL: root, manifest: manifest,
            isPrimaryCortex: false, symbolGraph: out.symbolGraph, spanIndex: out.spanIndex
        ))
        XCTAssertEqual(actor.listMountedVaultPacks().first?.hasDenseVectors, false)

        await actor.launchBackgroundDenseVectorBuild(job)

        let deadline = Date().addingTimeInterval(5.0)
        while Date() < deadline {
            if embedCalled.get(),
               actor.listMountedVaultPacks().first?.hasDenseVectors == true,
               (try? QWMemoryManifest.load(from: root).denseVectorModel) == "test-embedder" {
                break
            }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        XCTAssertTrue(embedCalled.get())
        let reloadedManifest = try QWMemoryManifest.load(from: root)
        XCTAssertEqual(reloadedManifest.denseVectorFile, "dense_vectors.qvec")
        XCTAssertEqual(reloadedManifest.denseVectorModel, "test-embedder")
        XCTAssertEqual(actor.listMountedVaultPacks().first?.hasDenseVectors, true)
    }

    func testBackgroundDenseBuildUsesBackgroundPriorityAndDoesNotStarveForegroundDecide() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_bg_prio_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        for i in 1...6 {
            try "public struct PrioNode\(i) { public let id = \(i) }\n".write(
                to: root.appendingPathComponent("PrioNode\(i).swift"), atomically: true, encoding: .utf8
            )
        }

        let seenPriorities = LockedStateBox<[QWGPUTurnPriority]>([])
        let seenBatchSizes = LockedStateBox<[Int]>([])
        let decCfg = QWDecisionModelConfig(
            framing: .sequencePair(maxLength: 512),
            topology: .bidirectionalEncoder(isolateMediaPrefix: false),
            head: .pooledClassifier(pooling: .meanNonPad, numLabels: 2, id2label: [:])
        )
        let stubEmbed = PriorityStubEmbeddingBackend(
            decisionConfig: decCfg,
            embeddingDimension: QWMemoryDenseVectorStore.defaultDimension,
            onEvaluate: { _ in
                QWDecisionBackendOutput(slotOutputs: [QWDecisionSlotOutput()], promptTokens: 4, latencyMs: 0.1)
            },
            onEmbedPriority: { batches, _, _, _, priority in
                var p = seenPriorities.get()
                p.append(priority)
                seenPriorities.set(p)
                var s = seenBatchSizes.get()
                s.append(batches.count)
                seenBatchSizes.set(s)
                let vecs = batches.map { _ -> [Float] in
                    var v = [Float](repeating: 0, count: QWMemoryDenseVectorStore.defaultDimension)
                    v[0] = 1.0
                    return v
                }
                return (vecs, batches.count, 0.1)
            }
        )
        let (tok, _) = try makeMinimalTokenizerAndTemplate()
        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(packPath: "/dummy/m.qwp", modelName: "m", host: "127.0.0.1", port: 0),
            logger: QWServerLogger(level: .none),
            decisionLoader: { _, _, _, _, _ in
                QWLoadedDecisionSidecar(
                    runner: QWDecisionRunner(tokenizer: tok, backend: stubEmbed),
                    modelName: "prio-embedder",
                    packPath: "/dummy/emb.qwp",
                    backendKind: "stub",
                    computeUnit: "cpu",
                    estimatedBytes: 1024
                )
            }
        )
        actor.configureAllowedWorkspaceRoots([root.path])
        _ = try await actor.loadDecisionSidecar(packPath: "/dummy/emb.qwp")

        let files = try QWMemoryPack.discoverFiles(in: root)
        let entries = files.map {
            QWMemoryManifest.FileEntry(
                relativePath: $0.relativePath, tier: $0.tier, sha256: $0.sha256,
                mtimeEpochSec: $0.mtimeEpochSec, byteCount: $0.byteCount,
                tokenOffset: -1, tokenCount: 8, inCortex: false,
                sourceKind: $0.sourceKind, spanAnchors: $0.spanAnchors
            )
        }
        var manifest = QWMemoryManifest(packName: "prio-pack", rootPath: root.path, gitHeadSHA: "abc123", files: entries)
        let out = try await QWEngineLifecycleActor.buildAndSaveVaultV2Artifacts(
            rootURL: root, discoveredFiles: files, manifest: &manifest,
            embedBatchFn: { _ in [] }, enableDenseVectors: true,
            embedModelId: "prio-embedder", inlineDenseChunkThreshold: 1
        )
        try manifest.save(to: root)
        let job = try XCTUnwrap(out.deferredDenseJob)
        await actor.vaultSetBox.upsert(QWMountedVaultSet.PackMount(
            packName: "prio-pack", rootURL: root, manifest: manifest,
            isPrimaryCortex: false, symbolGraph: out.symbolGraph, spanIndex: out.spanIndex
        ))

        await actor.launchBackgroundDenseVectorBuild(job)
        let deadline = Date().addingTimeInterval(5.0)
        while Date() < deadline {
            if actor.listMountedVaultPacks().first?.hasDenseVectors == true { break }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        XCTAssertEqual(actor.listMountedVaultPacks().first?.hasDenseVectors, true)
        XCTAssertEqual(seenPriorities.get(), [.background, .background])
        XCTAssertEqual(seenBatchSizes.get(), [4, 2])
    }

    func testDecisionSidecarSwitchCancelsBackgroundDenseBuildWithoutCorruptingManifest() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_bg_cancel_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        for i in 1...6 {
            try "public struct CancelNode\(i) { public let id = \(i) }\n".write(
                to: root.appendingPathComponent("CancelNode\(i).swift"), atomically: true, encoding: .utf8
            )
        }

        let firstBatchEntered = DispatchSemaphore(value: 0)
        let releaseFirstBatch = DispatchSemaphore(value: 0)
        let bgFinished = DispatchSemaphore(value: 0)
        let embedCalls = LockedStateBox(0)
        let decCfg = QWDecisionModelConfig(
            framing: .sequencePair(maxLength: 512),
            topology: .bidirectionalEncoder(isolateMediaPrefix: false),
            head: .pooledClassifier(pooling: .meanNonPad, numLabels: 2, id2label: [:])
        )
        let (tok, _) = try makeMinimalTokenizerAndTemplate()
        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(packPath: "/dummy/m.qwp", modelName: "m", host: "127.0.0.1", port: 0),
            logger: QWServerLogger(level: .none),
            decisionLoader: { packPath, _, _, _, _ in
                let name = URL(fileURLWithPath: packPath).deletingPathExtension().lastPathComponent
                let stub = PriorityStubEmbeddingBackend(
                    decisionConfig: decCfg,
                    embeddingDimension: QWMemoryDenseVectorStore.defaultDimension,
                    onEvaluate: { _ in QWDecisionBackendOutput(slotOutputs: [], promptTokens: 0, latencyMs: 0.1) },
                    onEmbedPriority: { batches, _, _, _, _ in
                        let callIdx = embedCalls.get() + 1
                        embedCalls.set(callIdx)
                        if callIdx == 1 {
                            firstBatchEntered.signal()
                            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                                DispatchQueue.global().async {
                                    releaseFirstBatch.wait()
                                    cont.resume()
                                }
                            }
                            bgFinished.signal()
                        }
                        let vecs = batches.map { _ -> [Float] in
                            var v = [Float](repeating: 0, count: QWMemoryDenseVectorStore.defaultDimension)
                            v[0] = 1.0
                            return v
                        }
                        return (vecs, batches.count, 0.1)
                    }
                )
                return QWLoadedDecisionSidecar(
                    runner: QWDecisionRunner(tokenizer: tok, backend: stub),
                    modelName: name, packPath: packPath, backendKind: "stub", computeUnit: "cpu", estimatedBytes: 1024
                )
            }
        )
        actor.configureAllowedWorkspaceRoots([root.path])
        _ = try await actor.loadDecisionSidecar(packPath: "/dummy/model-a.qwp")

        let files = try QWMemoryPack.discoverFiles(in: root)
        let entries = files.map {
            QWMemoryManifest.FileEntry(
                relativePath: $0.relativePath, tier: $0.tier, sha256: $0.sha256,
                mtimeEpochSec: $0.mtimeEpochSec, byteCount: $0.byteCount,
                tokenOffset: -1, tokenCount: 8, inCortex: false,
                sourceKind: $0.sourceKind, spanAnchors: $0.spanAnchors
            )
        }
        var manifest = QWMemoryManifest(packName: "cancel-pack", rootPath: root.path, gitHeadSHA: "def456", files: entries)
        let out = try await QWEngineLifecycleActor.buildAndSaveVaultV2Artifacts(
            rootURL: root, discoveredFiles: files, manifest: &manifest,
            embedBatchFn: { _ in [] }, enableDenseVectors: true,
            embedModelId: "model-a", inlineDenseChunkThreshold: 1
        )
        try manifest.save(to: root)
        let job = try XCTUnwrap(out.deferredDenseJob)
        await actor.vaultSetBox.upsert(QWMountedVaultSet.PackMount(
            packName: "cancel-pack", rootURL: root, manifest: manifest,
            isPrimaryCortex: false, symbolGraph: out.symbolGraph, spanIndex: out.spanIndex
        ))

        await actor.launchBackgroundDenseVectorBuild(job)
        let entered = await withCheckedContinuation { (cont: CheckedContinuation<DispatchTimeoutResult, Never>) in
            DispatchQueue.global().async {
                cont.resume(returning: firstBatchEntered.wait(timeout: .now() + 5.0))
            }
        }
        XCTAssertEqual(entered, .success)

        // Switch decision sidecar mid-build -> must cancel background job before it writes manifest.
        _ = try await actor.loadDecisionSidecar(packPath: "/dummy/model-b.qwp")
        releaseFirstBatch.signal()
        let finished = await withCheckedContinuation { (cont: CheckedContinuation<DispatchTimeoutResult, Never>) in
            DispatchQueue.global().async {
                cont.resume(returning: bgFinished.wait(timeout: .now() + 5.0))
            }
        }
        XCTAssertEqual(finished, .success)
        for _ in 0..<20 {
            await Task.yield()
        }

        let reloaded = try QWMemoryManifest.load(from: root)
        XCTAssertNil(reloaded.denseVectorModel)
        XCTAssertNil(reloaded.denseVectorFile)
        XCTAssertFalse(FileManager.default.fileExists(atPath: QWMemoryManifest.denseVectorsURL(in: root).path))
        XCTAssertEqual(actor.listMountedVaultPacks().first?.hasDenseVectors, false)
        XCTAssertEqual(embedCalls.get(), 1)
    }

    func testIncrementalOverlayReusesUnchangedSpanAndSemanticIndexes() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_inc_ovl_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        for i in 1...20 {
            try "public struct StableSymbol\(i) { public let tag = \"stable_token_\(i)\" }\n".write(
                to: root.appendingPathComponent("File\(i).swift"), atomically: true, encoding: .utf8
            )
        }
        let files = try QWMemoryPack.discoverFiles(in: root)
        let entries = files.map {
            QWMemoryManifest.FileEntry(
                relativePath: $0.relativePath, tier: $0.tier, sha256: $0.sha256,
                mtimeEpochSec: $0.mtimeEpochSec, byteCount: $0.byteCount,
                tokenOffset: -1, tokenCount: 16, inCortex: false,
                symbols: QWMemoryVault.extractSymbols(from: $0.content, relativePath: $0.relativePath),
                sourceKind: $0.sourceKind, spanAnchors: $0.spanAnchors
            )
        }
        let contents = Dictionary(uniqueKeysWithValues: files.map { ($0.relativePath, $0.content) })
        let sem = QWMemorySemanticIndex.build(entries: entries, rootPath: root.path, contentsByPath: contents)
        let spanIdx = QWMemoryInvertedIndex.build(entries: entries, rootURL: root, contentsByPath: contents)
        let manifest = QWMemoryManifest(packName: "ovl", rootPath: root.path, files: entries, semanticIndex: sem)
        let mount = QWMountedVaultSet.PackMount(
            packName: "ovl", rootURL: root, manifest: manifest, isPrimaryCortex: false, spanIndex: spanIdx
        )
        var tracker = QWMemoryIncrementalTracker(rootURL: root, manifest: manifest)

        // Modify exactly 1 file with distinct size so lstat detects it deterministically.
        try "public struct UpdatedNeedle { public let marker = \"brand_new_needle_token_999\" }\n".write(
            to: root.appendingPathComponent("File3.swift"), atomically: true, encoding: .utf8
        )
        let futureNs = tracker.lastCheckedUptimeNs + QWMemoryIncrementalTracker.debounceNanoseconds + 1
        let updated = try XCTUnwrap(tracker.refreshIfNeeded(mount: mount, nowUptimeNs: futureNs))
        let newHits = updated.spanIndex?.searchBM25(query: "brand_new_needle_token_999") ?? []
        XCTAssertTrue(newHits.contains { $0.unit.relativePath == "File3.swift" })
        let oldStableHits = updated.spanIndex?.searchBM25(query: "stable_token_17") ?? []
        XCTAssertTrue(oldStableHits.contains { $0.unit.relativePath == "File17.swift" })
        let semUpdated = try XCTUnwrap(updated.manifest.semanticIndex)
        XCTAssertEqual(semUpdated.filePaths.count, 20)
        XCTAssertTrue(semUpdated.filePaths.contains("File3.swift"))
        XCTAssertTrue(semUpdated.filePaths.contains("File17.swift"))
    }
}

private final class PriorityStubEmbeddingBackend: QWDecisionExecutionBackend, QWEmbeddingExecutionBackend, @unchecked Sendable {
    let decisionConfig: QWDecisionModelConfig
    let maxContextLength: Int = 512
    let embeddingDimension: Int
    let onEvaluate: @Sendable (QWDecisionBackendBatchRequest) async throws -> QWDecisionBackendOutput
    let onEmbedPriority: @Sendable ([[Int]], QWDecisionModelConfig.PoolingKind, Bool, Int?, QWGPUTurnPriority) async throws -> ([[Float]], Int, Double)

    init(
        decisionConfig: QWDecisionModelConfig,
        embeddingDimension: Int,
        onEvaluate: @escaping @Sendable (QWDecisionBackendBatchRequest) async throws -> QWDecisionBackendOutput,
        onEmbedPriority: @escaping @Sendable ([[Int]], QWDecisionModelConfig.PoolingKind, Bool, Int?, QWGPUTurnPriority) async throws -> ([[Float]], Int, Double)
    ) {
        self.decisionConfig = decisionConfig
        self.embeddingDimension = embeddingDimension
        self.onEvaluate = onEvaluate
        self.onEmbedPriority = onEmbedPriority
    }

    func evaluate(_ request: QWDecisionBackendBatchRequest) async throws -> QWDecisionBackendOutput {
        try await onEvaluate(request)
    }

    func embedBatch(
        tokenBatches: [[Int]],
        pooling: QWDecisionModelConfig.PoolingKind,
        normalize: Bool,
        truncateDimensions: Int?
    ) async throws -> (embeddings: [[Float]], promptTokens: Int, latencyMs: Double) {
        try await onEmbedPriority(tokenBatches, pooling, normalize, truncateDimensions, .foreground)
    }

    func embedBatch(
        tokenBatches: [[Int]],
        pooling: QWDecisionModelConfig.PoolingKind,
        normalize: Bool,
        truncateDimensions: Int?,
        priority: QWGPUTurnPriority
    ) async throws -> (embeddings: [[Float]], promptTokens: Int, latencyMs: Double) {
        try await onEmbedPriority(tokenBatches, pooling, normalize, truncateDimensions, priority)
    }
}
