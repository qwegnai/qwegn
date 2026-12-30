// QWAutoPullAndStatsFormatTests.swift — Tests for HF auto-pull resolution
// and structured JSON/Markdown run benchmark formatting.

import Foundation
@testable import QWCli
import Testing

@Suite("qwg run auto-pull and stats formatting")
struct QWAutoPullAndStatsFormatTests {
    @Test("isHuggingFaceRepoID accepts org/repo and rejects paths, URLs, and weight files")
    func repoIDClassification() {
        #expect(QWCli.isHuggingFaceRepoID("qwegnai/SenseNova-Loop-9B-QWP_4"))
        #expect(QWCli.isHuggingFaceRepoID("mlx-community/Qwen3-8B-4bit"))
        #expect(!QWCli.isHuggingFaceRepoID(""))
        #expect(!QWCli.isHuggingFaceRepoID("local-model"))
        #expect(!QWCli.isHuggingFaceRepoID("/abs/path/model"))
        #expect(!QWCli.isHuggingFaceRepoID("~/models/foo"))
        #expect(!QWCli.isHuggingFaceRepoID("./rel/foo"))
        #expect(!QWCli.isHuggingFaceRepoID("org/sub/repo"))
        #expect(!QWCli.isHuggingFaceRepoID("org/../repo"))
        #expect(!QWCli.isHuggingFaceRepoID("org/model.qwp"))
        #expect(!QWCli.isHuggingFaceRepoID("org/weights.safetensors"))
        #expect(!QWCli.isHuggingFaceRepoID("org/model.gguf"))
        #expect(!QWCli.isHuggingFaceRepoID("https://huggingface.co/a/b"))
    }

    @Test("resolveOrAutoPullModelRef reuses existing path or local leaf and pulls only when missing")
    func resolveAndPullBehavior() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg-autopull-\(UUID().uuidString)", isDirectory: true)
        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        try fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        var pullCalls: [(String, URL)] = []
        var logs: [String] = []

        // 1. Existing resolved path is returned immediately without pulling.
        let existingPack = root.appendingPathComponent("existing-pack", isDirectory: true)
        try fm.createDirectory(at: existingPack, withIntermediateDirectories: true)
        let reusedExisting = try QWCli.resolveOrAutoPullModelRef(
            rawRef: "qwegnai/existing-pack",
            resolvedPath: existingPack.path,
            modelsDirectory: modelsDir,
            verb: "qwg run",
            log: { logs.append($0) },
            pull: { repo, dest in
                pullCalls.append((repo, dest))
                return dest.appendingPathComponent("pulled")
            }
        )
        #expect(reusedExisting == existingPack.path)
        #expect(pullCalls.isEmpty)

        // 2. Existing modelsDir/<leaf> with complete model.qwp is reused without pulling.
        let localLeaf = modelsDir.appendingPathComponent("SenseNova-Loop-9B-QWP_4", isDirectory: true)
        try fm.createDirectory(at: localLeaf, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: localLeaf.appendingPathComponent("config.json"))
        try Data("QWP1".utf8).write(to: localLeaf.appendingPathComponent("model.qwp"))
        let reusedLeaf = try QWCli.resolveOrAutoPullModelRef(
            rawRef: "qwegnai/SenseNova-Loop-9B-QWP_4",
            resolvedPath: "/nonexistent/resolved",
            modelsDirectory: modelsDir,
            verb: "qwg run",
            log: { logs.append($0) },
            pull: { repo, dest in
                pullCalls.append((repo, dest))
                return dest.appendingPathComponent("pulled")
            }
        )
        #expect(reusedLeaf == localLeaf.path)
        #expect(pullCalls.isEmpty)

        // 2b. Existing directory with config.json + .part (no model.qwp) auto-resumes pull.
        let partialLeaf = modelsDir.appendingPathComponent("Qwen3.8-27B-QWP_4", isDirectory: true)
        try fm.createDirectory(at: partialLeaf, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: partialLeaf.appendingPathComponent("config.json"))
        try Data("part".utf8).write(to: partialLeaf.appendingPathComponent(".model.qwp.99.tok.part"))
        let resumed = try QWCli.resolveOrAutoPullModelRef(
            rawRef: "qwegnai/Qwen3.8-27B-QWP_4",
            resolvedPath: partialLeaf.path,
            modelsDirectory: modelsDir,
            verb: "qwg run",
            log: { logs.append($0) },
            pull: { repo, dest in
                pullCalls.append((repo, dest))
                return partialLeaf
            }
        )
        #expect(resumed == partialLeaf.path)
        #expect(pullCalls.count == 1)
        #expect(pullCalls[0].0 == "qwegnai/Qwen3.8-27B-QWP_4")
        pullCalls.removeAll()

        // 3. Absent HF repo ID triggers pull once and returns saved path.
        let pulledPath = modelsDir.appendingPathComponent("New-Model-QWP_4", isDirectory: true)
        let resolvedPulled = try QWCli.resolveOrAutoPullModelRef(
            rawRef: "qwegnai/New-Model-QWP_4",
            resolvedPath: "/nonexistent/new",
            modelsDirectory: modelsDir,
            verb: "qwg run",
            log: { logs.append($0) },
            pull: { repo, dest in
                pullCalls.append((repo, dest))
                return pulledPath
            }
        )
        #expect(resolvedPulled == pulledPath.path)
        #expect(pullCalls.count == 1)
        #expect(pullCalls[0].0 == "qwegnai/New-Model-QWP_4")
        #expect(!logs.isEmpty)

        // 4. Non-HF missing path does not trigger pull.
        let missingLocal = try QWCli.resolveOrAutoPullModelRef(
            rawRef: "not-a-repo-id",
            resolvedPath: "/nonexistent/local",
            modelsDirectory: modelsDir,
            verb: "qwg run",
            log: { logs.append($0) },
            pull: { repo, dest in
                pullCalls.append((repo, dest))
                return pulledPath
            }
        )
        #expect(missingLocal == "/nonexistent/local")
        #expect(pullCalls.count == 1)
    }

    @Test("QWRunStatsFormatter renders valid JSON and pasteable Markdown table")
    func statsFormatting() throws {
        let snap = QWRunStatsSnapshot(
            qwegnVersion: "0.58.0",
            chip: "Apple M4 Max",
            modelIdentifier: "Mac16,5",
            ramGiB: 64.0,
            macOSVersion: "26.2",
            model: "SenseNova-Loop-9B-QWP_4",
            kvMode: "q4",
            mtpDrafts: 1,
            promptTokens: 32,
            generatedTokens: 160,
            loadSeconds: 1.4,
            prefillSeconds: 0.05,
            prefillTokPerSec: 640.0,
            prefillGPUSeconds: 0.04,
            prefillGPUTokPerSec: 800.0,
            ttftSeconds: 0.082,
            decodeSeconds: 2.0,
            decodeTokPerSec: 79.5,
            p50StepMs: 12.1,
            p95StepMs: 13.4,
            residentMemoryGiB: 8.2,
            arenaGiB: 1.1,
            weightsUsedGiB: 7.4,
            weightsReservedGiB: 7.4,
            steadyAllocations: 0,
            speculativeSummary: nil,
            prefixCacheHit: false
        )

        let jsonStr = try QWRunStatsFormatter.formatJSON(snap)
        let decoded = try JSONSerialization.jsonObject(with: Data(jsonStr.utf8)) as? [String: Any]
        #expect(decoded?["qwegnVersion"] as? String == "0.58.0")
        #expect(decoded?["chip"] as? String == "Apple M4 Max")
        #expect(decoded?["ramGiB"] as? Double == 64.0)
        #expect(decoded?["prefillTokPerSec"] as? Double == 640.0)
        #expect(decoded?["decodeTokPerSec"] as? Double == 79.5)
        #expect(decoded?["steadyAllocations"] as? Int == 0)

        let md = QWRunStatsFormatter.formatMarkdown(snap)
        #expect(md.contains("| Chip | RAM | macOS | Qwegn | Model | KV | Load | Prefill | Decode | TTFT | Steady Allocs |"))
        #expect(md.contains("Apple M4 Max"))
        #expect(md.contains("64 GB"))
        #expect(md.contains("26.2"))
        #expect(md.contains("0.58.0"))
        #expect(md.contains("`SenseNova-Loop-9B-QWP_4`"))
        #expect(md.contains("640.0 tok/s"))
        #expect(md.contains("79.50 tok/s"))
        #expect(md.contains("https://github.com/qwegnai/qwegn/discussions/6"))
    }

    @Test("autoPullCompanionDrafterIfAvailable enforces blobs size cap, offline/RAM guards, and -v2 stems")
    func companionBlobsSizeAndGuards() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg-blobs-\(UUID().uuidString)", isDirectory: true)
        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        let primaryDir = modelsDir.appendingPathComponent("Qwen4-35B-A3B-QAT-v2-QWP_4", isDirectory: true)
        try fm.createDirectory(at: primaryDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let smallJSON = Data("{\"siblings\":[{\"rfilename\":\"model.qwp\",\"size\":524288000}]}".utf8)
        let hugeJSON = Data("{\"siblings\":[{\"rfilename\":\"model.qwp\",\"size\":3221225472}]}".utf8)

        var pulled: [String] = []
        let okURL = QWCli.autoPullCompanionDrafterIfAvailable(
            primaryRepo: "qwegnai/Qwen4-35B-A3B-QAT-v2-QWP_4",
            primaryLocalPath: primaryDir.path,
            modelsDirectory: modelsDir,
            skipDrafterPull: false,
            offline: false,
            physicalMemoryBytes: 64 * 1_073_741_824,
            environment: [:],
            log: { _ in },
            probeMetadata: { url in
                if url.absoluteString.contains("Qwen4-35B-A3B-QAT-v2-DFlash2-QWP_4") {
                    return (404, Data())
                }
                if url.absoluteString.contains("Qwen4-35B-A3B-QAT-DFlash2-QWP_4") {
                    return (200, smallJSON)
                }
                return (404, Data())
            },
            pull: { repo, dest in
                pulled.append(repo)
                return dest.appendingPathComponent(String(repo.split(separator: "/")[1]), isDirectory: true)
            }
        )
        #expect(okURL != nil)
        #expect(pulled == ["qwegnai/Qwen4-35B-A3B-QAT-DFlash2-QWP_4"])

        // Reject >2 GiB drafter, offline mode, low-RAM host, and timeout errors cleanly.
        let skippedHuge = QWCli.autoPullCompanionDrafterIfAvailable(
            primaryRepo: "qwegnai/Demo-30B-QWP_4", primaryLocalPath: primaryDir.path,
            modelsDirectory: modelsDir, skipDrafterPull: false,
            physicalMemoryBytes: 64 * 1_073_741_824, environment: [:], log: { _ in },
            probeMetadata: { _ in (200, hugeJSON) },
            pull: { _, dest in dest }
        )
        #expect(skippedHuge == nil)

        let skippedOffline = QWCli.autoPullCompanionDrafterIfAvailable(
            primaryRepo: "qwegnai/Demo-30B-QWP_4", primaryLocalPath: primaryDir.path,
            modelsDirectory: modelsDir, skipDrafterPull: false, offline: true,
            physicalMemoryBytes: 64 * 1_073_741_824, environment: [:], log: { _ in },
            probeMetadata: { _ in (200, smallJSON) },
            pull: { _, dest in dest }
        )
        #expect(skippedOffline == nil)

        let skippedLowRAM = QWCli.autoPullCompanionDrafterIfAvailable(
            primaryRepo: "qwegnai/Demo-30B-QWP_4", primaryLocalPath: primaryDir.path,
            modelsDirectory: modelsDir, skipDrafterPull: false,
            physicalMemoryBytes: 16 * 1_073_741_824, environment: [:], log: { _ in },
            probeMetadata: { _ in (200, smallJSON) },
            pull: { _, dest in dest }
        )
        #expect(skippedLowRAM == nil)

        let skippedTimeout = QWCli.autoPullCompanionDrafterIfAvailable(
            primaryRepo: "qwegnai/Demo-30B-QWP_4", primaryLocalPath: primaryDir.path,
            modelsDirectory: modelsDir, skipDrafterPull: false,
            physicalMemoryBytes: 64 * 1_073_741_824, environment: [:], log: { _ in },
            probeMetadata: { _ in throw URLError(.timedOut) },
            pull: { _, dest in dest }
        )
        #expect(skippedTimeout == nil)
    }
}
