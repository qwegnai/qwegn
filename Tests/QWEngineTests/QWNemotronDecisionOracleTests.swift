// QWNemotronDecisionOracleTests.swift — 2-layer PyTorch-to-Metal parity, pre-RMSNorm regression, isolation & tiled parity.
import Foundation
import Metal
import QWCore
import QWDecision
@testable import QWEngine
import XCTest

final class QWNemotronDecisionOracleTests: XCTestCase {
    private struct OracleCase: Decodable {
        let input_ids: [Int]
        let position_ids: [Int]
        let state_end_pos: Int
        let question_spans: [[Int]]
        let marks: [Int]
        let candidate_ids: [Int]
        let layout: String
        let exact_gemv: Bool
        let logits: [[Float]]
        let probs: [[Float]]
    }

    private func locateOraclePython() -> (python: String, pythonPath: String?)? {
        let fm = FileManager.default
        let uvPy = NSHomeDirectory() + "/.local/share/uv/python/cpython-3.13-macos-aarch64-none/bin/python3.13"
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let venvSites = [
            repoRoot.appendingPathComponent(".venv-oracle/lib/python3.13/site-packages").path,
            repoRoot.deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent(".venv-oracle/lib/python3.13/site-packages").path,
        ]
        if fm.isExecutableFile(atPath: uvPy), let site = venvSites.first(where: { fm.fileExists(atPath: $0) }) {
            return (uvPy, site)
        }
        let directVenv = repoRoot.appendingPathComponent(".venv-oracle/bin/python3").path
        if fm.isExecutableFile(atPath: directVenv) {
            return (directVenv, nil)
        }
        return nil
    }

    func testTwoLayerPyTorchOracleParityAllLayoutsAndHighPosYaRN() async throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Metal oracle runs on Apple Silicon")
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        guard let pyEnv = locateOraclePython() else { throw XCTSkip("PyTorch oracle venv unavailable") }

        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let script = repoRoot.appendingPathComponent("Scripts/oracle/nemotron_decision_2layer_oracle.py")
        guard FileManager.default.fileExists(atPath: script.path) else {
            throw XCTSkip("oracle script missing")
        }

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg_nemotron_2l_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: pyEnv.python)
        proc.arguments = [script.path, tmpDir.path]
        var env = ProcessInfo.processInfo.environment
        if let pp = pyEnv.pythonPath { env["PYTHONPATH"] = pp }
        proc.environment = env
        let errPipe = Pipe()
        proc.standardOutput = Pipe()
        proc.standardError = errPipe
        try proc.run()
        proc.waitUntilExit()
        let errText = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        XCTAssertEqual(proc.terminationStatus, 0, "oracle stderr: \(errText)")

        let cfgURL = tmpDir.appendingPathComponent("config.json")
        let desc = try QWModelDescriptor.decode(configURL: cfgURL)
        XCTAssertEqual(desc.family, .ministral3)
        XCTAssertTrue(QWDecisionPackEngine.canLoad(descriptor: desc, root: QWModelRoot(url: tmpDir)))

        let engine = try QWDecisionPackEngine(packPath: tmpDir.path, descriptor: desc, isSidecar: false)
        let expectedData = try Data(contentsOf: tmpDir.appendingPathComponent("expected.json"))
        let cases = try JSONDecoder().decode([String: OracleCase].self, from: expectedData)

        for (caseName, c) in cases.sorted(by: { $0.key < $1.key }) {
            let topo: QWDecisionModelConfig.AttentionTopology = switch c.layout {
            case "state_sees_no_questions": .packedSharedStateIsolated(maxQuestions: 512)
            case "state_sees_all_questions": .packedSet(maxSetSize: 512)
            default: .bidirectionalEncoder(isolateMediaPrefix: false)
            }
            let spans = c.question_spans.map { $0[0]..<$0[1] }
            let seq = QWDecisionSequenceInput(
                tokenIds: c.input_ids,
                topology: topo,
                stateEndPosition: c.state_end_pos,
                questionSpans: spans,
                positionIds: c.position_ids
            )
            let slots = c.marks.map { mark in
                QWDecisionSlotTarget(
                    sequenceIndex: 0,
                    tokenPosition: mark,
                    candidateTokenGroups: c.candidate_ids.map { [$0] }
                )
            }
            let out = try await engine.evaluate(QWDecisionBackendBatchRequest(
                sequences: [seq],
                slots: slots,
                uniqueCandidateTokenIds: c.candidate_ids
            ))
            XCTAssertEqual(out.slotOutputs.count, c.marks.count)
            for (sIdx, slotOut) in out.slotOutputs.enumerated() {
                let gotLogits = c.candidate_ids.map { slotOut.tokenLogits[$0] ?? Float.nan }
                let expLogits = c.logits[sIdx]
                let expProbs = c.probs[sIdx]
                let maxL = gotLogits.max() ?? 0
                let exps = gotLogits.map { expf($0 - maxL) }
                let sumE = exps.reduce(0, +)
                let gotProbs = exps.map { $0 / sumE }

                let gotTop = gotProbs.indices.max(by: { gotProbs[$0] < gotProbs[$1] })
                let expTop = expProbs.indices.max(by: { expProbs[$0] < expProbs[$1] })
                XCTAssertEqual(gotTop, expTop, "\(caseName) slot \(sIdx) Top-1 mismatch")

                let logitTol: Float = c.exact_gemv ? 6e-3 : 8e-2
                let probTol: Float = c.exact_gemv ? 1.5e-3 : 2e-2
                for j in 0..<c.candidate_ids.count {
                    XCTAssertEqual(gotLogits[j], expLogits[j], accuracy: logitTol, "\(caseName) slot \(sIdx) logit[\(j)]")
                    XCTAssertEqual(gotProbs[j], expProbs[j], accuracy: probTol, "\(caseName) slot \(sIdx) prob[\(j)]")
                }
            }
        }
        XCTAssertEqual(engine.hal.postFreezeMissCount, 0, "missed PSOs: \(engine.hal.postFreezeMissedKeys)")
    }

    func testPreRMSNormAttentionNonWipeoutIsolationAndTiledParity() async throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Metal test runs on Apple Silicon")
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }

        let dirA = FileManager.default.temporaryDirectory.appendingPathComponent("qwg_nem_isoA_\(UUID().uuidString)")
        let dirB = FileManager.default.temporaryDirectory.appendingPathComponent("qwg_nem_isoB_\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: dirA)
            try? FileManager.default.removeItem(at: dirB)
        }

        let (desc, tensorsA) = try buildSyntheticMinistralDecisionTensors(zeroVProj: false)
        let (_, tensorsB) = try buildSyntheticMinistralDecisionTensors(zeroVProj: true)
        try writeSafeTensors(at: dirA, tensors: tensorsA)
        try writeSafeTensors(at: dirB, tensors: tensorsB)

        let engA = try QWDecisionPackEngine(packPath: dirA.path, descriptor: desc, isSidecar: false)
        let engB = try QWDecisionPackEngine(packPath: dirB.path, descriptor: desc, isSidecar: false)
        let cands = [10, 11, 12, 13]

        // 1. Pre-RMSNorm attention wipeout regression: zeroing v_proj MUST change logits significantly.
        let probeSeq = QWDecisionSequenceInput(
            tokenIds: [1, 2, 3, 4, 5, 6, 7, 100],
            topology: .bidirectionalEncoder(isolateMediaPrefix: false),
            stateEndPosition: 5,
            questionSpans: [5..<8],
            positionIds: [0, 1, 2, 3, 4, 5, 6, 7]
        )
        let probeReq = QWDecisionBackendBatchRequest(
            sequences: [probeSeq],
            slots: [QWDecisionSlotTarget(sequenceIndex: 0, tokenPosition: 7, candidateTokenGroups: cands.map { [$0] })],
            uniqueCandidateTokenIds: cands
        )
        let outA = try await engA.evaluate(probeReq)
        let outB = try await engB.evaluate(probeReq)
        let diffV = cands.map { abs((outA.slotOutputs[0].tokenLogits[$0] ?? 0) - (outB.slotOutputs[0].tokenLogits[$0] ?? 0)) }.max() ?? 0
        XCTAssertGreaterThan(diffV, 1e-2, "post_attention_layernorm must not wipe out attention residual")

        // 2. state_sees_no_questions isolation vs state_sees_all_questions coupling.
        let state = [1, 2, 3, 4, 5, 6, 7, 8, 9, 101]
        let q1 = [20, 21, 22, 100]
        let q2a = [30, 31, 32, 33, 100]
        let q2b = [50, 51, 52, 53, 100]
        let pos = Array(0..<state.count) + Array(state.count..<(state.count + q1.count))
            + Array(state.count..<(state.count + q2a.count))
        let spans = [state.count..<(state.count + q1.count), (state.count + q1.count)..<(state.count + q1.count + q2a.count)]
        let q1Mark = state.count + q1.count - 1

        func evalPacked(q2: [Int], topo: QWDecisionModelConfig.AttentionTopology) async throws -> [Float] {
            let seq = QWDecisionSequenceInput(
                tokenIds: state + q1 + q2, topology: topo, stateEndPosition: state.count,
                questionSpans: spans, positionIds: pos
            )
            let res = try await engA.evaluate(QWDecisionBackendBatchRequest(
                sequences: [seq],
                slots: [QWDecisionSlotTarget(sequenceIndex: 0, tokenPosition: q1Mark, candidateTokenGroups: cands.map { [$0] })],
                uniqueCandidateTokenIds: cands
            ))
            return cands.map { res.slotOutputs[0].tokenLogits[$0] ?? 0 }
        }

        let iso1 = try await evalPacked(q2: q2a, topo: .packedSharedStateIsolated(maxQuestions: 16))
        let iso2 = try await evalPacked(q2: q2b, topo: .packedSharedStateIsolated(maxQuestions: 16))
        for j in 0..<cands.count {
            XCTAssertEqual(iso1[j], iso2[j], accuracy: 1e-4, "Q2 tokens must not leak into Q1 under state_sees_no_questions")
        }

        let coup1 = try await evalPacked(q2: q2a, topo: .packedSet(maxSetSize: 16))
        let coup2 = try await evalPacked(q2: q2b, topo: .packedSet(maxSetSize: 16))
        let coupDelta = zip(coup1, coup2).map { abs($0 - $1) }.max() ?? 0
        XCTAssertGreaterThan(coupDelta, 1e-3, "Q2 tokens should affect state+Q1 under state_sees_all_questions")

        // 3. Tiled (tileRows=256, S=300) vs Untiled parity.
        let longState = (0..<280).map { ($0 % 50) + 1 } + [101]
        let longQ = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 100]
        let longIds = longState + longQ
        let longSeq = QWDecisionSequenceInput(
            tokenIds: longIds,
            topology: .packedSharedStateIsolated(maxQuestions: 16),
            stateEndPosition: longState.count,
            questionSpans: [longState.count..<longIds.count],
            positionIds: Array(0..<longIds.count)
        )
        let longReq = QWDecisionBackendBatchRequest(
            sequences: [longSeq],
            slots: [QWDecisionSlotTarget(sequenceIndex: 0, tokenPosition: longIds.count - 1, candidateTokenGroups: cands.map { [$0] })],
            uniqueCandidateTokenIds: cands
        )
        unsetenv("QW_DECISION_TILE_ROWS")
        setenv("QW_DECISION_STATE_CACHE", "0", 1)
        defer {
            unsetenv("QW_DECISION_TILE_ROWS")
            unsetenv("QW_DECISION_STATE_CACHE")
        }
        let untiledOut = try await engA.evaluate(longReq)
        setenv("QW_DECISION_TILE_ROWS", "256", 1)
        let tiledOut = try await engA.evaluate(longReq)
        for tid in cands {
            let a = untiledOut.slotOutputs[0].tokenLogits[tid] ?? 0
            let b = tiledOut.slotOutputs[0].tokenLogits[tid] ?? 0
            XCTAssertEqual(a, b, accuracy: 2e-3, "tiled vs untiled logit mismatch for tid=\(tid)")
        }
    }

    func testSharedStateKVCacheHitMatchesUncachedAndEvictsLRU() async throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true",
            "Metal GPU state-cache parity runs on Apple Silicon hardware"
        )
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qw-nem-scache-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let (desc, tensors) = try buildSyntheticMinistralDecisionTensors(zeroVProj: false)
        try writeSafeTensors(at: dir, tensors: tensors)
        let eng = try QWDecisionPackEngine(packPath: dir.path, descriptor: desc, isSidecar: false)
        let cands = [10, 11, 12, 13]

        let state = (0..<279).map { ($0 % 50) + 1 } + [101]
        let q1 = (0..<23).map { 20 + ($0 % 10) } + [100]
        let q2 = (0..<31).map { 35 + ($0 % 15) } + [100]
        let seq1 = QWDecisionSequenceInput(
            tokenIds: state + q1,
            topology: .packedSharedStateIsolated(maxQuestions: 16),
            stateEndPosition: state.count,
            questionSpans: [state.count..<(state.count + q1.count)],
            positionIds: Array(0..<(state.count + q1.count))
        )
        let seq2 = QWDecisionSequenceInput(
            tokenIds: state + q2,
            topology: .packedSharedStateIsolated(maxQuestions: 16),
            stateEndPosition: state.count,
            questionSpans: [state.count..<(state.count + q2.count)],
            positionIds: Array(0..<(state.count + q2.count))
        )
        let req1 = QWDecisionBackendBatchRequest(
            sequences: [seq1],
            slots: [QWDecisionSlotTarget(sequenceIndex: 0, tokenPosition: seq1.tokenIds.count - 1, candidateTokenGroups: cands.map { [$0] })],
            uniqueCandidateTokenIds: cands
        )
        let req2 = QWDecisionBackendBatchRequest(
            sequences: [seq2],
            slots: [QWDecisionSlotTarget(sequenceIndex: 0, tokenPosition: seq2.tokenIds.count - 1, candidateTokenGroups: cands.map { [$0] })],
            uniqueCandidateTokenIds: cands
        )

        func softmaxProbs(_ logits: [Float]) -> [Double] {
            let mx = logits.max() ?? 0
            let exps = logits.map { exp(Double($0 - mx)) }
            let sum = exps.reduce(0, +)
            return exps.map { $0 / max(1e-12, sum) }
        }

        defer {
            unsetenv("QW_DECISION_STATE_CACHE")
            unsetenv("QW_DECISION_TILE_ROWS")
        }
        // Baseline uncached Wave 2
        setenv("QW_DECISION_STATE_CACHE", "0", 1)
        let uncached2 = try await eng.evaluate(req2)
        let uLogits = cands.map { uncached2.slotOutputs[0].tokenLogits[$0] ?? 0 }
        let uProbs = softmaxProbs(uLogits)

        // Cached Wave 1 (populate) + Wave 2 (hit)
        setenv("QW_DECISION_STATE_CACHE", "1", 1)
        _ = try await eng.evaluate(req1)
        let cached2 = try await eng.evaluate(req2)
        let cLogits = cands.map { cached2.slotOutputs[0].tokenLogits[$0] ?? 0 }
        let cProbs = softmaxProbs(cLogits)
        for i in 0..<cands.count {
            XCTAssertEqual(uProbs[i], cProbs[i], accuracy: 1e-3, "cached vs uncached Wave 2 prob mismatch at idx=\(i)")
        }

        // Tiled cold populate (tileRows=256) + Wave 2 hit matches untiled-populated hit tightly
        let engTiled = try QWDecisionPackEngine(packPath: dir.path, descriptor: desc, isSidecar: false)
        setenv("QW_DECISION_TILE_ROWS", "256", 1)
        _ = try await engTiled.evaluate(req1)
        unsetenv("QW_DECISION_TILE_ROWS")
        let cachedTiled2 = try await engTiled.evaluate(req2)
        let ctLogits = cands.map { cachedTiled2.slotOutputs[0].tokenLogits[$0] ?? 0 }
        let ctProbs = softmaxProbs(ctLogits)
        for i in 0..<cands.count {
            XCTAssertEqual(uProbs[i], ctProbs[i], accuracy: 1e-3, "tiled-populated cache hit prob mismatch at idx=\(i)")
            XCTAssertEqual(cLogits[i], ctLogits[i], accuracy: 2e-3, "untiled vs tiled cache populate logit drift at idx=\(i)")
        }

        // Concurrent multi-CB evaluation must serialize shared scratchArena without corruption.
        setenv("QW_DECISION_TILE_ROWS", "256", 1)
        setenv("QW_DECISION_STATE_CACHE", "0", 1)
        let concurrentLogits = try await withThrowingTaskGroup(of: [Float].self) { group in
            for _ in 0..<4 {
                group.addTask {
                    let r = try await engTiled.evaluate(req2)
                    return cands.map { r.slotOutputs[0].tokenLogits[$0] ?? 0 }
                }
            }
            var all: [[Float]] = []
            for try await item in group { all.append(item) }
            return all
        }
        XCTAssertEqual(concurrentLogits.count, 4)
        for sample in concurrentLogits {
            for i in 0..<cands.count {
                XCTAssertEqual(sample[i], concurrentLogits[0][i], accuracy: 1e-4, "concurrent scratchArena corruption at idx=\(i)")
            }
        }

        // Cache key sensitivity across digest, tokens, and position IDs
        let kA = QWDecisionStateCache.computeKey(digest: "d1", stateTokens: [1, 2, 3], statePosIds: nil)
        let kB = QWDecisionStateCache.computeKey(digest: "d2", stateTokens: [1, 2, 3], statePosIds: nil)
        let kC = QWDecisionStateCache.computeKey(digest: "d1", stateTokens: [1, 2, 4], statePosIds: nil)
        let kD = QWDecisionStateCache.computeKey(digest: "d1", stateTokens: [1, 2, 3], statePosIds: [0, 1, 2])
        XCTAssertNotEqual(kA, kB)
        XCTAssertNotEqual(kA, kC)
        XCTAssertNotEqual(kA, kD)
    }

    private func buildSyntheticMinistralDecisionTensors(
        zeroVProj: Bool
    ) throws -> (QWModelDescriptor, [String: (shape: [Int], values: [Float])]) {
        let h = 128, ffn = 256, qh = 2, kvh = 1, d = 64, vocab = 128
        let cfgJSON = """
        {
          "architectures": ["NemotronForDecision"],
          "model_type": "ministral3",
          "hidden_size": \(h),
          "intermediate_size": \(ffn),
          "num_hidden_layers": 2,
          "num_attention_heads": \(qh),
          "num_key_value_heads": \(kvh),
          "head_dim": \(d),
          "vocab_size": \(vocab),
          "rms_norm_eps": 1e-5,
          "max_position_embeddings": 32768,
          "is_causal": false,
          "mask_token_id": 100,
          "state_end_token_id": 101,
          "tie_word_embeddings": false,
          "eos_token_id": 2,
          "rope_parameters": {
            "factor": 4.0,
            "llama_4_scaling_beta": 0.1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096,
            "rope_theta": 5000000.0,
            "rope_type": "yarn",
            "type": "yarn"
          }
        }
        """
        let desc = try QWModelDescriptor.decode(configJSON: Data(cfgJSON.utf8))
        func w(_ count: Int, seed: Int, scale: Float = 0.08) -> [Float] {
            let gen: (Int) -> Float = { i in
                let num = Float(((i * 7 + seed * 31) % 29) - 14)
                return (num / Float(14)) * scale
            }
            return (0..<count).map(gen)
        }
        let ones = [Float](repeating: 1.0, count: h)
        var tensors: [String: (shape: [Int], values: [Float])] = [
            "model.embed_tokens.weight": ([vocab, h], w(vocab * h, seed: 1, scale: 0.3)),
            "model.norm.weight": ([h], ones),
            "lm_head.weight": ([vocab, h], w(vocab * h, seed: 2, scale: 0.2)),
        ]
        for l in 0..<2 {
            let lp = "model.layers.\(l)."
            tensors[lp + "input_layernorm.weight"] = ([h], ones)
            tensors[lp + "post_attention_layernorm.weight"] = ([h], ones)
            tensors[lp + "self_attn.q_proj.weight"] = ([qh * d, h], w(qh * d * h, seed: 3 + l * 11))
            tensors[lp + "self_attn.k_proj.weight"] = ([kvh * d, h], w(kvh * d * h, seed: 4 + l * 11))
            tensors[lp + "self_attn.v_proj.weight"] = ([kvh * d, h], zeroVProj ? [Float](repeating: 0, count: kvh * d * h) : w(kvh * d * h, seed: 5 + l * 11, scale: 0.2))
            tensors[lp + "self_attn.o_proj.weight"] = ([h, qh * d], w(h * qh * d, seed: 6 + l * 11, scale: 0.2))
            tensors[lp + "mlp.gate_proj.weight"] = ([ffn, h], w(ffn * h, seed: 7 + l * 11))
            tensors[lp + "mlp.up_proj.weight"] = ([ffn, h], w(ffn * h, seed: 8 + l * 11))
            tensors[lp + "mlp.down_proj.weight"] = ([h, ffn], w(h * ffn, seed: 9 + l * 11))
        }
        return (desc, tensors)
    }

    private func writeSafeTensors(at dir: URL, tensors: [String: (shape: [Int], values: [Float])]) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var header: [String: Any] = [:]
        var blob = Data()
        for name in tensors.keys.sorted() {
            let entry = tensors[name]!
            let start = blob.count
            for f in entry.values {
                var bits = f.bitPattern
                if (bits & 0x7F80_0000) != 0x7F80_0000 { bits = bits &+ 0x7FFF &+ ((bits >> 16) & 1) }
                var bf = UInt16(truncatingIfNeeded: bits >> 16).littleEndian
                withUnsafeBytes(of: &bf) { blob.append(contentsOf: $0) }
            }
            header[name] = ["dtype": "BF16", "shape": entry.shape, "data_offsets": [start, blob.count]]
        }
        var hdr = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while hdr.count % 8 != 0 { hdr.append(0x20) }
        var out = Data()
        var len = UInt64(hdr.count).littleEndian
        withUnsafeBytes(of: &len) { out.append(contentsOf: $0) }
        out.append(hdr)
        out.append(blob)
        try out.write(to: dir.appendingPathComponent("model.safetensors"))
    }
}
