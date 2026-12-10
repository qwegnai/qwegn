// QWNanbeigeOracleTests.swift — 2-layer PyTorch-to-Metal parity + CI synthetic loop tests for Nanbeige.
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
import QWHAL
import QWKV
@testable import QWEngine

final class QWNanbeigeOracleTests: XCTestCase {
    private struct DecodeStepGolden: Decodable {
        let step: Int
        let token_in: Int
        let greedy_token: Int
        let logits: [Float]
    }

    private struct BatchDecodeStepGolden: Decodable {
        let step: Int
        let tokens_in: [Int]
        let greedy_tokens: [Int]
        let logits: [[Float]]
    }

    private struct OracleCase: Decodable {
        let pack_dir: String
        let skip_loop_final_norm: Bool
        let vocab_size: Int
        let hidden_size: Int
        let prompt_tokens: [Int]
        let prefill_greedy_token: Int
        let prefill_last_logits: [Float]
        let decode_steps: [DecodeStepGolden]
        let batch_prompts: [[Int]]
        let batch_prefill_tokens: [Int]
        let batch_decode_steps: [BatchDecodeStepGolden]
    }

    private struct OracleBundle: Decodable {
        let fn_on: OracleCase
        let fn_off: OracleCase
    }

    private static let defaultHFSnapshot =
        NSHomeDirectory() + "/.cache/huggingface/hub/models--Nanbeige--Nanbeige4.3-3B/"
        + "snapshots/e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de"

    private func resolveOraclePython() -> (exe: String, pythonPath: String)? {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let parentCheckout = repoRoot.deletingLastPathComponent().deletingLastPathComponent()
        let exeCandidates = [
            ProcessInfo.processInfo.environment["QW_ORACLE_PYTHON"],
            repoRoot.appendingPathComponent(".venv-oracle/bin/python3").path,
            parentCheckout.appendingPathComponent(".venv-oracle/bin/python3").path,
            NSHomeDirectory() + "/.local/share/uv/python/cpython-3.13-macos-aarch64-none/bin/python3.13",
            "/opt/homebrew/bin/python3.13",
        ].compactMap { $0 }
        guard let exe = exeCandidates.first(where: { FileManager.default.isExecutableFile(atPath: $0) }) else {
            return nil
        }
        let siteCandidates = [
            repoRoot.appendingPathComponent(".venv-oracle/lib/python3.13/site-packages").path,
            parentCheckout.appendingPathComponent(".venv-oracle/lib/python3.13/site-packages").path,
        ]
        let site = siteCandidates.first(where: { FileManager.default.fileExists(atPath: $0) })
        let quantizePath: String = repoRoot.appendingPathComponent("Scripts/quantize").path
        let scriptsPath: String = repoRoot.appendingPathComponent("Scripts").path
        let paths: [String] = [site, quantizePath, scriptsPath].compactMap { $0 }
        return (exe, paths.joined(separator: ":"))
    }

    private func readLogits(_ tv: QWTensorValue, count: Int) -> [Float] {
        let ptr = tv.region.pointer.advanced(by: tv.offset).assumingMemoryBound(to: Float.self)
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }

    private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var worst: Float = 0
        for i in 0..<a.count { worst = max(worst, abs(a[i] - b[i])) }
        return worst
    }

    private func argmax(_ v: [Float]) -> Int {
        var bestIdx = 0
        var bestVal = -Float.infinity
        for (i, x) in v.enumerated() where x > bestVal {
            bestVal = x
            bestIdx = i
        }
        return bestIdx
    }

    private func verifyOracleCase(_ c: OracleCase, label: String) throws {
        let driver = try QWEngineDriver(
            packPath: c.pack_dir,
            maxTokens: 512,
            ropeRows: 1024,
            kvMode: .f16,
            mtpDrafts: 0,
            prefillChunkSize: 32
        )
        XCTAssertEqual(driver.geometry.executionPlan, [0, 1, 0, 1], label)
        XCTAssertEqual(driver.geometry.loopSettings?.applyFinalNormBetweenLoops, !c.skip_loop_final_norm, label)

        driver.activeCollectLogprobs = true
        let s0 = try driver.makeSession(promptTokens: c.prompt_tokens.count)
        let preTok = try driver.prefill(s0, tokens: c.prompt_tokens)
        let preLogits = readLogits(driver.sc.logits, count: c.vocab_size)
        let preDiff = maxAbsDiff(preLogits, c.prefill_last_logits)
        XCTAssertEqual(preTok, c.prefill_greedy_token, "\(label) prefill token mismatch")
        XCTAssertEqual(argmax(preLogits), c.prefill_greedy_token, "\(label) prefill argmax mismatch")
        XCTAssertLessThan(preDiff, 5e-3, "\(label) prefill max_abs_diff=\(preDiff)")

        var curTok = preTok
        var serialTokens = [preTok]
        for step in c.decode_steps {
            XCTAssertEqual(curTok, step.token_in, "\(label) step \(step.step) input mismatch")
            let nxt = try driver.decodeStep(s0, token: curTok)
            let logits = readLogits(driver.sc.logits, count: c.vocab_size)
            let diff = maxAbsDiff(logits, step.logits)
            XCTAssertEqual(nxt, step.greedy_token, "\(label) step \(step.step) token mismatch")
            XCTAssertEqual(argmax(logits), step.greedy_token, "\(label) step \(step.step) argmax mismatch")
            XCTAssertLessThan(diff, 5e-3, "\(label) step \(step.step) max_abs_diff=\(diff)")
            serialTokens.append(nxt)
            curTok = nxt
        }

        // Batched decode (B=2) parity vs PyTorch.
        driver.finishSession(s0)
        driver.activeCollectLogprobs = false
        var bSessions: [QWEngineSession] = []
        defer { for s in bSessions where !s.sessionFinished { driver.finishSession(s) } }
        var bCur: [Int] = []
        for p in c.batch_prompts {
            let bs = try driver.makeSession(promptTokens: p.count)
            bSessions.append(bs)
            bCur.append(try driver.prefill(bs, tokens: p))
        }
        XCTAssertEqual(bCur, c.batch_prefill_tokens, "\(label) batch prefill mismatch")
        for bStep in c.batch_decode_steps {
            XCTAssertEqual(bCur, bStep.tokens_in)
            let (nextIds, _, bScratch) = try driver.forwardBatchStep(bSessions, tokens: bCur)
            XCTAssertEqual(nextIds, bStep.greedy_tokens, "\(label) batch step \(bStep.step) mismatch")
            for b in 0..<bSessions.count {
                let slice = Array(bScratch.logitBuffer(b))
                XCTAssertLessThan(maxAbsDiff(slice, bStep.logits[b]), 5e-3, "\(label) batch row \(b) diff")
            }
            bCur = nextIds
        }

        // KV mode parity: q8 matches f16 greedy sequence, and each KV mode (f16/q8/q4)
        // has bit-exact d=0 vs d=5 ngram PLD parity.
        let q8Driver = try QWEngineDriver(
            packPath: c.pack_dir,
            maxTokens: 512,
            ropeRows: 1024,
            kvMode: .q8,
            mtpDrafts: 0,
            prefillChunkSize: 32
        )
        let sq8 = try q8Driver.makeSession(promptTokens: c.prompt_tokens.count)
        var tokQ8 = try q8Driver.prefill(sq8, tokens: c.prompt_tokens)
        var q8Seq = [tokQ8]
        for _ in 0..<c.decode_steps.count {
            tokQ8 = try q8Driver.decodeStep(sq8, token: tokQ8)
            q8Seq.append(tokQ8)
        }
        q8Driver.finishSession(sq8)
        XCTAssertEqual(q8Seq, serialTokens, "\(label) KV mode q8 greedy mismatch")

        for kvMode in [QWKVMode.f16, QWKVMode.q8, QWKVMode.q4] {
            let serialDriver = try QWEngineDriver(
                packPath: c.pack_dir,
                maxTokens: 512,
                ropeRows: 1024,
                kvMode: kvMode,
                mtpDrafts: 0,
                prefillChunkSize: 32
            )
            let ss = try serialDriver.makeSession(promptTokens: c.prompt_tokens.count)
            var tokS = try serialDriver.prefill(ss, tokens: c.prompt_tokens)
            var baseSeq = [tokS]
            for _ in 0..<c.decode_steps.count {
                tokS = try serialDriver.decodeStep(ss, token: tokS)
                baseSeq.append(tokS)
            }
            serialDriver.finishSession(ss)

            let pldDriver = try QWEngineDriver(
                packPath: c.pack_dir,
                maxTokens: 512,
                ropeRows: 1024,
                kvMode: kvMode,
                mtpDrafts: 5,
                mtpBackend: .standard,
                mtpRelaxedMargin: 0.0,
                mtpDraftStrategy: "ngram",
                mtpQuadraticSeeding: false,
                prefillChunkSize: 32
            )
            let req = QWGenerationRequest(
                prompt: c.prompt_tokens,
                maxNew: baseSeq.count,
                sampling: .greedy,
                speculative: QWSpeculativeParameters(
                    enabled: true,
                    mtpDrafts: 5,
                    mtpBackend: "standard",
                    mtpRelaxedMargin: 0.0,
                    mtpDraftStrategy: "ngram",
                    mtpQuadraticSeeding: false
                )
            )
            let res = try pldDriver.generate(request: req, onToken: nil)
            XCTAssertEqual(res.tokens, baseSeq, "\(label) PLD d=5 parity mismatch for kv=\(kvMode)")
        }
    }

    func testNanbeigeTwoLayerPyTorchToMetalParity() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Nanbeige GPU oracle requires bare-metal Apple Silicon Metal GPU"
        )
        guard let py = resolveOraclePython() else {
            throw XCTSkip("Oracle Python (.venv-oracle / python3.13) not installed on this host")
        }
        let snapshot = ProcessInfo.processInfo.environment["QW_NANBEIGE_HF_SNAPSHOT"] ?? Self.defaultHFSnapshot
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: snapshot + "/modeling_nanbeige.py"),
            "Nanbeige HF snapshot modeling_nanbeige.py not present on this host"
        )

        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let scriptURL = repoRoot.appendingPathComponent("Scripts/oracle/nanbeige_2layer_oracle.py")
        let workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-nanbeige-oracle-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: workDir) }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: py.exe)
        var env = ProcessInfo.processInfo.environment
        env["PYTHONPATH"] = py.pythonPath
        proc.environment = env
        proc.arguments = [scriptURL.path, "--out-dir", workDir.path, "--hf-snapshot", snapshot]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        try proc.run()
        let procOut = pipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            let msg = String(data: procOut, encoding: .utf8) ?? "<binary>"
            XCTFail("nanbeige_2layer_oracle.py failed (\(proc.terminationStatus)): \(msg)")
            return
        }

        let bundle = try JSONDecoder().decode(
            OracleBundle.self,
            from: Data(contentsOf: workDir.appendingPathComponent("oracle_goldens.json"))
        )
        try verifyOracleCase(bundle.fn_on, label: "skip_loop_final_norm=false")
        try verifyOracleCase(bundle.fn_off, label: "skip_loop_final_norm=true")
    }
}
