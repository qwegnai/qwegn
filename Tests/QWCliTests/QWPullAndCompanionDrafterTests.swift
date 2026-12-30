// QWPullAndCompanionDrafterTests.swift — Tests for pull staging/SHA-256 verification,
// companion drafter auto-pull candidates, and CLI auto-select with --mtp-drafts 0 guard.
import ArgumentParser
import CryptoKit
import Foundation
import Testing
@testable import QWCli
@testable import qwg
import QWCore
@testable import QWEngine
import QWServer

@Suite("Pull integrity and companion drafter auto-select")
struct QWPullAndCompanionDrafterTests {
    @Test("uniqueStagingURL produces distinct per-download .part paths in destination folder")
    func uniqueStagingPaths() {
        let dst = URL(fileURLWithPath: "/tmp/models/Muse-Glimmer/model.qwp")
        let a = QWCli.uniqueStagingURL(for: dst)
        let b = QWCli.uniqueStagingURL(for: dst)
        #expect(a != b)
        #expect(a.deletingLastPathComponent() == dst.deletingLastPathComponent())
        #expect(a.lastPathComponent.hasSuffix(".part"))
        #expect(b.lastPathComponent.hasSuffix(".part"))
    }

    @Test("streamingFileSHA256Hex and verifyOptionalSHA256 catch corrupted downloads")
    func sha256Verification() throws {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("pull-sha-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }

        let file = dir.appendingPathComponent("payload.bin")
        let payload = Data((0..<131_072).map { UInt8(($0 * 31 + 7) & 0xFF) })
        try payload.write(to: file)

        let expected = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let actual = try QWCli.streamingFileSHA256Hex(at: file)
        #expect(actual == expected)
        try QWCli.verifyOptionalSHA256(at: file, expectedSHA256: expected, displayName: "payload.bin")
        try QWCli.verifyOptionalSHA256(at: file, expectedSHA256: nil, displayName: "payload.bin")

        let badHex = String(repeating: "0", count: 64)
        #expect(throws: Error.self) {
            try QWCli.verifyOptionalSHA256(at: file, expectedSHA256: badHex, displayName: "payload.bin")
        }
    }

    @Test("companionDrafterRepoCandidates builds DFlash2/DSpine candidates and skips drafter repos")
    func companionCandidates() {
        let cands = QWCli.companionDrafterRepoCandidates(for: "qwegnai/Muse-Glimmer-1.5-30B-QAT-QWP_4")
        #expect(cands == [
            "qwegnai/Muse-Glimmer-1.5-30B-QAT-DFlash2-QWP_4",
            "qwegnai/Muse-Glimmer-1.5-30B-QAT-DFlash2-QWP_8",
            "qwegnai/Muse-Glimmer-1.5-30B-QAT-DSpine-QWP_4",
        ])
        let revCands = QWCli.companionDrafterRepoCandidates(for: "qwegnai/Qwen4-35B-A3B-QAT-v2-QWP_4")
        #expect(revCands.contains("qwegnai/Qwen4-35B-A3B-QAT-v2-DFlash2-QWP_4"))
        #expect(revCands.contains("qwegnai/Qwen4-35B-A3B-QAT-DFlash2-QWP_4"))
        #expect(QWCli.companionDrafterRepoCandidates(for: "qwegnai/Muse-Glimmer-1.5-30B-QAT-DFlash2-QWP_4").isEmpty)
    }

    @Test("resolveOrAutoPullModelRef best-effort pulls available companion drafter")
    func companionAutoPull() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("companion-pull-\(UUID().uuidString)", isDirectory: true)
        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        try fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        var pulled: [String] = []
        let targetPath = try QWCli.resolveOrAutoPullModelRef(
            rawRef: "qwegnai/Demo-30B-QWP_4",
            resolvedPath: "/nonexistent/demo",
            modelsDirectory: modelsDir,
            verb: "qwg run",
            log: { _ in },
            probeRemoteRepo: { $0 == "qwegnai/Demo-30B-DFlash2-QWP_4" },
            pull: { repo, dest in
                pulled.append(repo)
                let leaf = String(repo.split(separator: "/")[1])
                return dest.appendingPathComponent(leaf, isDirectory: true)
            }
        )
        #expect(targetPath == modelsDir.appendingPathComponent("Demo-30B-QWP_4").path)
        #expect(pulled == ["qwegnai/Demo-30B-QWP_4", "qwegnai/Demo-30B-DFlash2-QWP_4"])
    }

    private static func makeSyntheticTokenizerData() throws -> Data {
        var vocab: [String: Int] = ["<|endoftext|>": 0]
        var nextId = 1
        var n = 0
        for b in 0..<256 {
            let idc = Unicode.Scalar(UInt8(b))
            let printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
            let sc: Unicode.Scalar = printable ? idc : Unicode.Scalar(0x100 + n)!
            if !printable { n += 1 }
            vocab[String(sc)] = nextId
            nextId += 1
        }
        let root: [String: Any] = [
            "added_tokens": [["id": 0, "content": "<|endoftext|>", "special": true]],
            "model": ["type": "BPE", "vocab": vocab, "merges": [String]()],
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Split", "pattern": ["Regex": "\\s+"], "behavior": "Isolated", "invert": false],
                    ["type": "ByteLevel", "use_regex": false]
                ]
            ]
        ]
        return try JSONSerialization.data(withJSONObject: root)
    }

    @Test("CLI auto-selects prefix-matched sibling DFlash-2 drafter and respects --mtp-drafts 0")
    func cliAutoSelectCompanionDFlash2() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("companion-cli-\(UUID().uuidString)", isDirectory: true)
        let targetDir = root.appendingPathComponent("SynthModel-7B-QWP_4", isDirectory: true)
        let draftDir = root.appendingPathComponent("SynthModel-7B-DFlash2-QWP_4", isDirectory: true)
        try fm.createDirectory(at: targetDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: draftDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let targetCfg: [String: Any] = [
            "model_type": "qwen2",
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_hidden_layers": 16,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "vocab_size": 512,
            "eos_token_id": 0,
            "max_position_embeddings": 32768,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        ]
        let draftCfg: [String: Any] = [
            "architectures": ["DFlashDraftModel"],
            "model_type": "dflash",
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 512,
            "block_size": 16,
            "dflash_config": [
                "target_layer_ids": [2, 6, 10, 14]
            ]
        ]
        try JSONSerialization.data(withJSONObject: targetCfg).write(to: targetDir.appendingPathComponent("config.json"))
        try Self.makeSyntheticTokenizerData().write(to: targetDir.appendingPathComponent("tokenizer.json"))
        try Data("{% for m in messages %}{{ m.content }}{% endfor %}".utf8)
            .write(to: targetDir.appendingPathComponent("chat_template.jinja"))
        try Data().write(to: targetDir.appendingPathComponent("model.qwp"))
        try JSONSerialization.data(withJSONObject: draftCfg).write(to: draftDir.appendingPathComponent("config.json"))
        try Data().write(to: draftDir.appendingPathComponent("model.qwp"))

        func resolve(args: [String]) throws -> QWResolvedCliEngineConfig {
            let cmd = try Run.parse(args + [targetDir.path])
            let settings = QWServerSettings()
            let mtp = try QWResolvedCliEngineConfig.resolvePackAndMTP(
                verb: "qwg run", modelOption: cmd.modelOption, pack: cmd.pack,
                knobs: cmd.knobs, dflashWindow: nil, settings: settings
            )
            return try QWResolvedCliEngineConfig.resolveAssetsAndKnobs(
                verb: "qwg run", resolvedPack: mtp.resolvedPack, knobs: cmd.knobs, dflashWindow: nil,
                initialMtpDrafts: mtp.effectiveMtpDrafts, effectiveMtpBackend: mtp.effectiveMtpBackend,
                resolvedBackend: mtp.resolvedBackend, image: nil, video: nil, settings: settings,
                validateDefaultContextImmediately: false, ignoreProfile: true
            )
        }

        let autoCfg = try resolve(args: [])
        #expect(autoCfg.resolvedBackend == .dflash2)
        #expect(autoCfg.effectiveMtpBackend == "dflash2")
        #expect(autoCfg.effectiveMtpDrafts == 15)

        let zeroCfg = try resolve(args: ["--mtp-drafts", "0"])
        #expect(zeroCfg.resolvedBackend == nil)
        #expect(zeroCfg.effectiveMtpDrafts == 0)
    }
}
