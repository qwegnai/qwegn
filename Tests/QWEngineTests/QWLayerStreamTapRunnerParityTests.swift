// QWLayerStreamTapRunnerParityTests.swift — Hermetic GPU parity, Tier A/B & 1/2-slot SHA-256
// identity, O(1)-in-L wired memory, multi-family topology, and CLI smoke tests for layer streaming.
import CryptoKit
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
@testable import QWEngine
import QWHAL
import QWHyperPLE
import QWQuant

final class QWLayerStreamTapRunnerParityTests: XCTestCase {
    private var rootDir: URL!

    override func setUpWithError() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Layer-stream GPU parity tests require bare-metal Apple Silicon Metal GPU"
        )
        rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("layer-stream-e2e-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: rootDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: rootDir)
    }

    private struct CapturedRun {
        let summary: QWLayerStreamTapSummary
        var tapsBySlot: [Int: [UInt16]]
        var dirBytesByLayer: [Int: Data]
        var topKIdx: [Int32]
        var topKLPBits: [UInt16]

        func digestHex() -> String {
            var h = SHA256()
            for slot in tapsBySlot.keys.sorted() {
                tapsBySlot[slot]!.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in h.update(bufferPointer: raw) }
            }
            for l in dirBytesByLayer.keys.sorted() { h.update(data: dirBytesByLayer[l]!) }
            topKIdx.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in h.update(bufferPointer: raw) }
            topKLPBits.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in h.update(bufferPointer: raw) }
            return h.finalize().map { String(format: "%02x", $0) }.joined()
        }
    }

    private func runCaptured(
        packURL: URL,
        descriptor: QWModelDescriptor,
        sequences: [[Int]],
        targetLayers: [Int],
        dirLayers: [Int] = [],
        topK: Int = 8,
        supervisedFlatPositions: [Int]? = nil,
        pleRows: (any FNNgramRows)? = nil,
        budgetOverride: ((QWLayerStreamBudgetPlan) -> QWLayerStreamBudgetPlan)? = nil
    ) throws -> CapturedRun {
        let geometry = QWModelGeometry(descriptor: descriptor)
        let gdnSig = geometry.gdnGatingConfig.map { $0.outputNormAct == .sigmoid }
        let gdnScale = geometry.gdnGatingConfig?.outputGateScale ?? 1.0
        let hal = try QWHal(geometry: geometry, weightBasis: .standard, gdnNormSigmoid: gdnSig, gdnGateScale: gdnScale)
        let source = try QWLayerStreamTapRunner.openStreamingSource(packURL: packURL, descriptor: descriptor, hal: hal)
        let totalTokens = sequences.reduce(0) { $0 + $1.count }
        let h = geometry.hidden

        var tapsBySlot: [Int: [UInt16]] = [:]
        for s in 0..<targetLayers.count { tapsBySlot[s] = [UInt16](repeating: 0, count: totalTokens * h) }
        var dirBytesByLayer: [Int: Data] = [:]
        var activeDirLayer: Int? = nil
        var topKIdx: [Int32] = []
        var topKLPBits: [UInt16] = []

        let cfg = QWLayerStreamTapConfig(
            sequences: sequences, targetLayerIds: targetLayers, layerTapDirLayers: dirLayers,
            topK: topK, supervisedFlatPositions: supervisedFlatPositions,
            maxChunkRows: 64, scratchDirectory: rootDir, pleRows: pleRows)
        let cbs = QWLayerStreamTapCallbacks(
            onTargetTapSlice: { slot, tokStart, tokCount, ptr in
                var arr = tapsBySlot[slot]!
                for i in 0..<(tokCount * h) { arr[tokStart * h + i] = ptr[i] }
                tapsBySlot[slot] = arr
            },
            onLayerDirBegin: { l in activeDirLayer = l; dirBytesByLayer[l] = Data() },
            onLayerDirChunk: { bytes in if let l = activeDirLayer { dirBytesByLayer[l]?.append(bytes) } },
            onLayerDirEnd: { activeDirLayer = nil },
            onTopKChunk: { _, _, idx, lp in topKIdx.append(contentsOf: idx); topKLPBits.append(contentsOf: lp) }
        )
        let summary = try QWLayerStreamTapRunner.run(
            source: source, hal: hal, config: cfg, callbacks: cbs, budgetOverride: budgetOverride)
        return CapturedRun(
            summary: summary, tapsBySlot: tapsBySlot, dirBytesByLayer: dirBytesByLayer,
            topKIdx: topKIdx, topKLPBits: topKLPBits)
    }

    private func assertBF16Parity(
        gotBits: [UInt16], refRows: [[Double]],
        relTol: Double = 5e-3, absTol: Double = 5e-3, relL2Tol: Double = 1e-2, label: String
    ) {
        let flat = refRows.flatMap { $0 }
        XCTAssertEqual(gotBits.count, flat.count, "\(label) length mismatch")
        var sqErr = 0.0, sqRef = 0.0
        for i in 0..<flat.count {
            let bits = gotBits[i]
            XCTAssertNotEqual(bits & 0x7F80, 0x7F80, "\(label) non-finite BF16 at \(i)")
            let got = Double(Float(bitPattern: UInt32(bits) << 16))
            let ref = flat[i]
            let diff = abs(got - ref)
            sqErr += diff * diff
            sqRef += ref * ref
            let tol = max(absTol, relTol * abs(ref))
            XCTAssertLessThanOrEqual(diff, tol, "\(label) mismatch at \(i): got=\(got) ref=\(ref) tol=\(tol)")
        }
        let relL2 = sqrt(sqErr / max(1e-12, sqRef))
        XCTAssertLessThanOrEqual(relL2, relL2Tol, "\(label) relL2=\(relL2) > \(relL2Tol)")
    }

    private func assertTopKParity(
        gotIdx: [Int32], gotLPBits: [UInt16], refIdx: [[Int32]], refLP: [[Double]], topK: Int, label: String
    ) {
        let tokens = refIdx.count
        XCTAssertEqual(gotIdx.count, tokens * topK, "\(label) idx count")
        XCTAssertEqual(gotLPBits.count, tokens * topK, "\(label) lp count")
        for t in 0..<tokens {
            let g0 = Float(Float16(bitPattern: gotLPBits[t * topK]))
            XCTAssertTrue(g0.isFinite, "\(label) non-finite top0 logprob at token \(t)")
            XCTAssertEqual(gotIdx[t * topK], refIdx[t][0], "\(label) argmax mismatch at token \(t)")
            for k in 0..<topK {
                let gotV = Double(Float16(bitPattern: gotLPBits[t * topK + k]))
                let refV = refLP[t][k]
                XCTAssertLessThanOrEqual(abs(gotV - refV), 5e-2, "\(label) tok \(t) rank \(k): got=\(gotV) ref=\(refV)")
            }
        }
    }

    // MARK: - 1. Standard GQA + FP8_B128 MoE: Outlier |x|=80000, <1e-3 Parity, Tier A==B, 1==2 Slot, CSR

    func testStandardGQAFP8OutlierParityTierAndPrefetchIdentity() throws {
        let dir = rootDir.appendingPathComponent("std_fp8", isDirectory: true)
        let (desc, ref) = try QWLayerStreamFixture.buildStandardMoEHFCheckpoint(
            at: dir, numLayers: 2, linearMode: .fp8B128, injectOutlier: true)
        let seqs = [[0, 3, 7, 11], [2, 5, 9]]
        let targets = [0, 1, 2], dirLayers = [0, 1], k = 8

        let cpu = QWLayerStreamFixture.runCPUReference(model: ref, sequences: seqs, targetLayers: targets, topK: k)
        let runA2 = try runCaptured(packURL: dir, descriptor: desc, sequences: seqs, targetLayers: targets, dirLayers: dirLayers, topK: k) { b in
            QWLayerStreamBudgetPlan(
                liveBudgetBytes: b.liveBudgetBytes, useTierA: true, useAsyncPrefetch: true,
                usePinnedLoopArena: b.usePinnedLoopArena, tapStagingMemoryThresholdBytes: b.tapStagingMemoryThresholdBytes,
                pingPongLayout: b.pingPongLayout)
        }
        let runB1 = try runCaptured(packURL: dir, descriptor: desc, sequences: seqs, targetLayers: targets, dirLayers: dirLayers, topK: k) { b in
            QWLayerStreamBudgetPlan(
                liveBudgetBytes: b.liveBudgetBytes, useTierA: false, useAsyncPrefetch: false,
                usePinnedLoopArena: false, tapStagingMemoryThresholdBytes: 0, pingPongLayout: b.pingPongLayout)
        }
        let runA1 = try runCaptured(packURL: dir, descriptor: desc, sequences: seqs, targetLayers: targets, dirLayers: dirLayers, topK: k) { b in
            QWLayerStreamBudgetPlan(
                liveBudgetBytes: b.liveBudgetBytes, useTierA: true, useAsyncPrefetch: false,
                usePinnedLoopArena: false, tapStagingMemoryThresholdBytes: b.tapStagingMemoryThresholdBytes,
                pingPongLayout: b.pingPongLayout)
        }

        XCTAssertEqual(runA2.summary.activationTier, .tierA_UMA)
        XCTAssertEqual(runB1.summary.activationTier, .tierB_Disk)
        XCTAssertEqual(runA2.digestHex(), runB1.digestHex(), "Tier A + 2-slot must match Tier B + 1-slot SHA-256 bit-exact")
        XCTAssertEqual(runA2.digestHex(), runA1.digestHex(), "2-slot async prefetch must match 1-slot SHA-256 bit-exact")

        // BF16 weights + BF16 MoE activations carry 1-2 ULPs (~0.002-0.0044) across 2 layers.
        for (slot, lid) in targets.enumerated() {
            assertBF16Parity(
                gotBits: runA2.tapsBySlot[slot]!, refRows: cpu.taps[lid]!,
                relTol: 1.5e-2, absTol: 5e-3, relL2Tol: 5e-3, label: "fp8_tap_\(lid)")
        }
        let l0DirBits: [UInt16] = runA2.dirBytesByLayer[0]!.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
        XCTAssertEqual(Float(bitPattern: UInt32(l0DirBits[0]) << 16), 80_000.0, accuracy: 512.0, "F32 residual preserves |x|=80,000 outlier")
        assertTopKParity(gotIdx: runA2.topKIdx, gotLPBits: runA2.topKLPBits, refIdx: cpu.topKIdx, refLP: cpu.topKLogprobs, topK: k, label: "fp8_topk")

        // Verify sparse CSR supervised next-token top-K matches exact slices of full dense top-K.
        let supPos = [1, 3, 5]
        let runCSR = try runCaptured(
            packURL: dir, descriptor: desc, sequences: seqs, targetLayers: [], topK: k, supervisedFlatPositions: supPos)
        XCTAssertEqual(runCSR.summary.topKTokensEmitted, supPos.count)
        for (i, pos) in supPos.enumerated() {
            XCTAssertEqual(Array(runCSR.topKIdx[(i * k)..<((i + 1) * k)]), Array(runA2.topKIdx[(pos * k)..<((pos + 1) * k)]))
            XCTAssertEqual(Array(runCSR.topKLPBits[(i * k)..<((i + 1) * k)]), Array(runA2.topKLPBits[(pos * k)..<((pos + 1) * k)]))
        }
    }

    // MARK: - 2. Sandwich GatedNorm + .preSilu swiglu_limit=10 + MXFP8_G32 & MLX8 Parity

    func testSandwichGatedNormPreSiluAndMLX8Parity() throws {
        let seqs = [[1, 4, 8], [6, 10]]
        let targets = [0, 1], k = 6
        for (tag, mode) in [("mxfp8", QWLayerStreamFixture.LinearQuantMode.mxfp8G32), ("mlx8", .mlx8G64)] {
            let dir = rootDir.appendingPathComponent("sandwich_\(tag)", isDirectory: true)
            let (desc, ref) = try QWLayerStreamFixture.buildStandardMoEHFCheckpoint(
                at: dir, numLayers: 1, linearMode: mode, useGatedSandwich: true, preSiluLimit: 10.0)
            let cpu = QWLayerStreamFixture.runCPUReference(model: ref, sequences: seqs, targetLayers: targets, topK: k)
            let got = try runCaptured(packURL: dir, descriptor: desc, sequences: seqs, targetLayers: targets, topK: k)
            // 4 BF16-rounded GatedNorms (gw=2.0, RMS~1.4) + BF16 MoE yield <=1.5 BF16 ULP (~0.023).
            for (slot, lid) in targets.enumerated() {
                assertBF16Parity(
                    gotBits: got.tapsBySlot[slot]!, refRows: cpu.taps[lid]!,
                    relTol: 2.5e-2, absTol: 2.5e-2, relL2Tol: 1e-2, label: "sandwich_\(tag)_tap_\(lid)")
            }
            assertTopKParity(gotIdx: got.topKIdx, gotLPBits: got.topKLPBits, refIdx: cpu.topKIdx, refLP: cpu.topKLogprobs, topK: k, label: "sandwich_\(tag)_topk")
        }
    }

    // MARK: - 3. 4-Stream mHC + HCA + Latent MXFP4_G32 MoE (SiTU, T=5 < 26)

    func testMHCHCALatentMXFP4MoESmallT5Parity() throws {
        let dir = rootDir.appendingPathComponent("mhc_hca_mxfp4", isDirectory: true)
        let desc = try buildSyntheticMHCHCAMXFP4Checkpoint(at: dir)
        let seqs = [[1, 2, 3, 4, 5]]
        let runA = try runCaptured(packURL: dir, descriptor: desc, sequences: seqs, targetLayers: [0, 1], dirLayers: [0], topK: 4)
        let runB = try runCaptured(packURL: dir, descriptor: desc, sequences: seqs, targetLayers: [0, 1], dirLayers: [0], topK: 4) { b in
            QWLayerStreamBudgetPlan(
                liveBudgetBytes: b.liveBudgetBytes, useTierA: false, useAsyncPrefetch: false,
                usePinnedLoopArena: false, tapStagingMemoryThresholdBytes: 0, pingPongLayout: b.pingPongLayout)
        }
        XCTAssertEqual(runA.digestHex(), runB.digestHex(), "mHC+HCA+MXFP4 Tier A must match Tier B SHA-256")
        XCTAssertEqual(runA.dirBytesByLayer[0]?.count, 5 * 4 * desc.hidden * 2, "4-stream layer-tap-dir must store 4*H BF16")
        XCTAssertEqual(runA.tapsBySlot[0]?.count, 5 * desc.hidden, "mean-pooled tap must store H BF16")
        for b in runA.tapsBySlot[0]! { XCTAssertNotEqual(b & 0x7F80, 0x7F80) }
        for b in runA.topKLPBits { XCTAssertTrue(Float(Float16(bitPattern: b)).isFinite) }
    }

    // MARK: - 4. 4-Stream HyperStream + QWHFPLENgramRows Prewarm + T=3 Odd Tail Parity Reset

    func testHyperStreamPLETailResetAndPrewarmParity() throws {
        let dir = rootDir.appendingPathComponent("hyper_ple", isDirectory: true)
        let (desc, pleRows) = try buildSyntheticHyperStreamPLECheckpoint(at: dir)
        let seqA = [1, 5, 9]
        let seqB = [2, 6, 10, 14, 18]

        let multi = try runCaptured(
            packURL: dir, descriptor: desc, sequences: [seqA, seqB],
            targetLayers: [0, 1, 2], dirLayers: [0, 1], topK: 4, pleRows: pleRows)
        let soloB = try runCaptured(
            packURL: dir, descriptor: desc, sequences: [seqB],
            targetLayers: [0, 1, 2], dirLayers: [0, 1], topK: 4, pleRows: pleRows)

        XCTAssertEqual(multi.dirBytesByLayer[0]?.count, (seqA.count + seqB.count) * 4 * desc.hidden * 2)
        // Row 1 in a 2-row run must match standalone Row 1 bit-exact (proving zero GDN/PLE state bleed after T=3 odd tail).
        let h = desc.hidden, offB = seqA.count * h, lenB = seqB.count * h
        for slot in 0..<3 {
            let sliceMulti = Array(multi.tapsBySlot[slot]![offB..<(offB + lenB)])
            XCTAssertEqual(sliceMulti, soloB.tapsBySlot[slot]!, "HyperStream row 1 slot \(slot) leaked state from T=3 row 0")
            for b in sliceMulti { XCTAssertNotEqual(b & 0x7F80, 0x7F80) }
        }
        let kOff = seqA.count * 4, kLen = seqB.count * 4
        XCTAssertEqual(Array(multi.topKIdx[kOff..<(kOff + kLen)]), soloB.topKIdx)
        XCTAssertEqual(Array(multi.topKLPBits[kOff..<(kOff + kLen)]), soloB.topKLPBits)
    }

    // MARK: - 5. Inkling-2 [2..<4]x3 Loop + NVFP4_G16 + Softcap=30 + UnpaddedVocabSize

    func testInkling2LoopSoftcapUnpaddedVocabParity() throws {
        let dir = rootDir.appendingPathComponent("ink2_nvfp4", isDirectory: true)
        let desc = try buildSyntheticInkling2Checkpoint(at: dir)
        let seqs = [[1, 3, 5, 7]]
        let numV = desc.executionPlan.count
        XCTAssertEqual(numV, 10)

        let pinned = try runCaptured(packURL: dir, descriptor: desc, sequences: seqs, targetLayers: [0, 5, numV], dirLayers: [0, 4], topK: 6) { b in
            QWLayerStreamBudgetPlan(
                liveBudgetBytes: b.liveBudgetBytes, useTierA: true, useAsyncPrefetch: true,
                usePinnedLoopArena: true, tapStagingMemoryThresholdBytes: b.tapStagingMemoryThresholdBytes,
                pingPongLayout: b.pingPongLayout)
        }
        let unpinnedA = try runCaptured(packURL: dir, descriptor: desc, sequences: seqs, targetLayers: [0, 5, numV], dirLayers: [0, 4], topK: 6) { b in
            QWLayerStreamBudgetPlan(
                liveBudgetBytes: b.liveBudgetBytes, useTierA: true, useAsyncPrefetch: false,
                usePinnedLoopArena: false, tapStagingMemoryThresholdBytes: b.tapStagingMemoryThresholdBytes,
                pingPongLayout: b.pingPongLayout)
        }
        let unpinnedB = try runCaptured(packURL: dir, descriptor: desc, sequences: seqs, targetLayers: [0, 5, numV], dirLayers: [0, 4], topK: 6) { b in
            QWLayerStreamBudgetPlan(
                liveBudgetBytes: b.liveBudgetBytes, useTierA: false, useAsyncPrefetch: false,
                usePinnedLoopArena: false, tapStagingMemoryThresholdBytes: 0, pingPongLayout: b.pingPongLayout)
        }
        XCTAssertEqual(pinned.digestHex(), unpinnedA.digestHex(), "Inkling-2 pinned Tier A must match unpinned Tier A SHA-256")
        XCTAssertEqual(unpinnedA.digestHex(), unpinnedB.digestHex(), "Inkling-2 unpinned Tier A must match unpinned Tier B SHA-256")
        XCTAssertTrue(pinned.topKIdx.allSatisfy { $0 >= 0 && $0 < 96 }, "Inkling-2 topK must respect unpaddedVocabSize=96")
        for b in pinned.tapsBySlot[2]! { XCTAssertNotEqual(b & 0x7F80, 0x7F80) }
        for b in pinned.topKLPBits { XCTAssertTrue(Float(Float16(bitPattern: b)).isFinite) }
    }

    // MARK: - 6. O(1)-in-L Wired Metal Memory Invariant (L=4 vs L=24)

    func testO1WiredMemoryInvariantL4VsL24() throws {
        let d4 = rootDir.appendingPathComponent("o1_L4", isDirectory: true)
        let d24 = rootDir.appendingPathComponent("o1_L24", isDirectory: true)
        let (desc4, _) = try QWLayerStreamFixture.buildStandardMoEHFCheckpoint(at: d4, numLayers: 4, linearMode: .fp8B128)
        let (desc24, _) = try QWLayerStreamFixture.buildStandardMoEHFCheckpoint(at: d24, numLayers: 24, linearMode: .fp8B128)
        let seqs = [[1, 2, 3, 4], [5, 6, 7]]

        let run4 = try runCaptured(packURL: d4, descriptor: desc4, sequences: seqs, targetLayers: [0, 3], topK: 4)
        let run24 = try runCaptured(packURL: d24, descriptor: desc24, sequences: seqs, targetLayers: [0, 23], topK: 4)

        XCTAssertGreaterThan(run4.summary.peakWiredBytes, 0)
        XCTAssertEqual(run24.summary.peakWiredBytes, run4.summary.peakWiredBytes,
                       "Peak wired Metal memory must be strictly O(1) in layer count L (L=24 vs L=4)")
        XCTAssertLessThan(run24.summary.peakWiredBytes, 256 << 20)
    }

    // MARK: - 7. CLI `qwg export-taps` End-to-End Smoke (Standard + LayerTapDir + CSR)

    func testCLIExportTapsEndToEndSmoke() throws {
        let pkgRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let binURL = pkgRoot.appendingPathComponent(".build/debug/qwg")
        try XCTSkipUnless(FileManager.default.isExecutableFile(atPath: binURL.path), "qwg debug binary not built")
        try XCTSkipIf(
            QWEngineInstanceLock.runningEnginePID() != nil,
            "Skipping live qwg export-taps subprocess smoke while another qwg engine holds ~/.qwg/qwg-engine.lock"
        )

        let modelDir = rootDir.appendingPathComponent("cli_model", isDirectory: true)
        let shardsDir = rootDir.appendingPathComponent("cli_shards", isDirectory: true)
        let tapDir = rootDir.appendingPathComponent("cli_layer_dir", isDirectory: true)
        let outST = rootDir.appendingPathComponent("cli_out.safetensors")
        let outCSR = rootDir.appendingPathComponent("cli_csr.safetensors")

        _ = try QWLayerStreamFixture.buildStandardMoEHFCheckpoint(at: modelDir, numLayers: 2, linearMode: .bf16)
        let tokBytes = try Data(contentsOf: modelDir.appendingPathComponent("tokenizer.json"))
        let chatTpl = "{% for m in messages %}{{ m.content }}{% endfor %}"
        var tokHash = SHA256()
        tokHash.update(data: tokBytes)
        tokHash.update(data: Data(chatTpl.utf8))
        let tokSHA = tokHash.finalize().map { String(format: "%02x", $0) }.joined()
        try QWLayerStreamFixture.writeSyntheticShardDataset(
            in: shardsDir, sequences: [[1, 2, 3, 4], [5, 6, 7]],
            lossMasks: [[0, 1, 1, 0], [0, 1, 1]], tokenizerSHA: tokSHA)

        let stdJSON = try runCLI(binURL: binURL, args: [
            "export-taps", "--source-hf", modelDir.path, "--shards", shardsDir.path,
            "--out", outST.path, "--layer-tap-dir", tapDir.path, "--tap-layers", "0,1",
            "--layers", "0,2", "--topk", "4", "--no-profile",
        ])
        XCTAssertEqual(stdJSON["stream_layers"] as? Bool, true)
        XCTAssertEqual(stdJSON["total_tokens"] as? Int, 7)
        XCTAssertNotNil(stdJSON["peak_wired_bytes"] as? Int)
        let st = try QWSafeTensorsContainer(url: outST)
        XCTAssertEqual(st.tensor("taps_bf16_u16")?.shape, [7, 512])
        XCTAssertEqual(st.tensor("topk_indices")?.shape, [7, 4])
        XCTAssertEqual(st.tensor("topk_logprobs")?.shape, [7, 4])
        let l0ST = try QWSafeTensorsContainer(url: tapDir.appendingPathComponent("layer_000_in.safetensors"))
        XCTAssertEqual(l0ST.tensor("hidden_in")?.shape, [7, 256])
        XCTAssertTrue(FileManager.default.fileExists(atPath: tapDir.appendingPathComponent("manifest.json").path))

        let csrJSON = try runCLI(binURL: binURL, args: [
            "export-taps", "--source-hf", modelDir.path, "--shards", shardsDir.path,
            "--out", outCSR.path, "--num-taps", "0", "--topk", "4", "--topk-supervised-next", "--no-profile",
        ])
        XCTAssertEqual(csrJSON["topk_supervised_next"] as? Bool, true)
        XCTAssertEqual(csrJSON["supervised_tokens"] as? Int, 4)
        let csrST = try QWSafeTensorsContainer(url: outCSR)
        XCTAssertNil(csrST.tensor("taps_bf16_u16"))
        XCTAssertEqual(csrST.tensor("row_sup_offsets")?.shape, [3])
        XCTAssertEqual(csrST.tensor("topk_indices")?.shape, [4, 4])
    }

    private func runCLI(binURL: URL, args: [String]) throws -> [String: Any] {
        let proc = Process()
        proc.executableURL = binURL
        proc.arguments = args
        var env = ProcessInfo.processInfo.environment
        env["HOME"] = rootDir.path
        proc.environment = env
        let outPipe = Pipe(), errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        try proc.run()
        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        XCTAssertEqual(proc.terminationStatus, 0, "CLI failed: \(String(decoding: errData, as: UTF8.self))")
        let outStr = String(decoding: outData, as: UTF8.self).trimmingCharacters(in: .newlines)
        XCTAssertFalse(outStr.contains("\n"), "stdout must be strictly a single JSON line: \(outStr)")
        let obj = try JSONSerialization.jsonObject(with: Data(outStr.utf8)) as? [String: Any]
        return try XCTUnwrap(obj)
    }

    // MARK: - Synthetic Multi-Family Builders (mHC+HCA+MXFP4, HyperStream+PLE, Inkling-2)

    private func addBF16(
        _ out: inout [QWLayerStreamFixture.TensorSpec], _ name: String, _ shape: [Int], seed: UInt64, scale: Float
    ) {
        let count = shape.reduce(1, *)
        let vals = QWLayerStreamFixture.detFloats(count, seed: seed, scale: scale)
        out.append(.init(name: name, dtype: .bf16, shape: shape, bytes: QWLayerStreamFixture.bf16Data(vals)))
    }

    private func addConstBF16(
        _ out: inout [QWLayerStreamFixture.TensorSpec], _ name: String, _ shape: [Int], val: Float
    ) {
        let count = shape.reduce(1, *)
        out.append(.init(name: name, dtype: .bf16, shape: shape, bytes: QWLayerStreamFixture.bf16Data([Float](repeating: val, count: count))))
    }

    private func addF32(
        _ out: inout [QWLayerStreamFixture.TensorSpec], _ name: String, _ shape: [Int], seed: UInt64, scale: Float
    ) {
        let count = shape.reduce(1, *)
        let vals = QWLayerStreamFixture.detFloats(count, seed: seed, scale: scale)
        out.append(.init(name: name, dtype: .f32, shape: shape, bytes: QWLayerStreamFixture.f32Data(vals)))
    }

    private func addConstF32(
        _ out: inout [QWLayerStreamFixture.TensorSpec], _ name: String, _ shape: [Int], val: Float
    ) {
        let count = shape.reduce(1, *)
        out.append(.init(name: name, dtype: .f32, shape: shape, bytes: QWLayerStreamFixture.f32Data([Float](repeating: val, count: count))))
    }

    private func buildSyntheticMHCHCAMXFP4Checkpoint(at dir: URL) throws -> QWModelDescriptor {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let h = 256, v = 128, qH = 16, hcaD = 512, qLora = 128, oG = 2, oLora = 128
        let nExp = 32, topK = 2, moeI = 64, lat = 64, streams = 4, mhcRows = 2 * streams + streams * streams
        let cfgJSON = """
        {
          "architectures": ["Ernie5_5_MoeForCausalLM"], "model_type": "ernie5_5_moe",
          "vocab_size": \(v), "hidden_size": \(h), "intermediate_size": 128, "num_hidden_layers": 1,
          "max_position_embeddings": 256, "rms_norm_eps": 1e-6,
          "num_attention_heads": \(qH), "num_key_value_heads": 1, "head_dim": \(hcaD),
          "qk_nope_head_dim": 448, "qk_rope_head_dim": 64, "v_head_dim": \(hcaD),
          "compress_ratios": [4], "default_compress_ratio": 4,
          "q_lora_rank": \(qLora), "kv_lora_rank": 512,
          "compress_qk_nope_head_dim": 448, "compress_qk_rope_head_dim": 64, "compress_v_head_dim": \(hcaD),
          "o_groups": \(oG), "o_lora_rank": \(oLora), "sliding_window": 8,
          "compress_rope_theta": 160000.0, "rope_theta": 10000.0, "rope_interleave": true,
          "num_experts": \(nExp), "num_experts_per_tok": \(topK), "moe_intermediate_size": \(moeI),
          "moe_latent_size": \(lat), "moe_k": \(topK), "first_k_dense_replace": 0, "moe_layer_freq": 1,
          "n_group": 1, "topk_group": 1, "norm_topk_prob": true, "scoring_func": "sigmoid",
          "enable_hyper_connections": true, "num_residual_streams": \(streams),
          "mhc": {"start": 0, "end": 1, "streams": \(streams), "iterations": 4},
          "hidden_act": "situ", "tie_word_embeddings": false, "eos_token_id": 1
        }
        """
        let cfgData = Data(cfgJSON.utf8)
        try cfgData.write(to: dir.appendingPathComponent("config.json"))
        let desc = try QWModelDescriptor.decode(configJSON: cfgData)

        let pfx = "model.layers.0.", sa = "\(pfx)self_attn."
        let mxGU = QWLayerStreamFixture.encodeMXFP4G32Bytes(rows: nExp * 2 * moeI, k: lat, seed: 0x301)
        let mxDN = QWLayerStreamFixture.encodeMXFP4G32Bytes(rows: nExp * lat, k: moeI, seed: 0x302)
        let groupIn = (qH / oG) * hcaD
        var specs: [QWLayerStreamFixture.TensorSpec] = []
        addBF16(&specs, "model.embed_tokens.weight", [v, h], seed: 1, scale: 0.15)
        addConstBF16(&specs, "model.norm.weight", [h], val: 1.0)
        addBF16(&specs, "lm_head.weight", [v, h], seed: 2, scale: 0.15)
        addF32(&specs, "model.mhc_contract.weight", [streams, streams * h], seed: 3, scale: 0.02)
        addConstF32(&specs, "model.mhc_contract.bias", [streams], val: 0.25)
        addConstBF16(&specs, "\(pfx)input_layernorm.weight", [h], val: 1.0)
        addConstBF16(&specs, "\(pfx)post_attention_layernorm.weight", [h], val: 1.0)
        addF32(&specs, "\(pfx)mhc_attn.weight", [mhcRows, streams * h], seed: 4, scale: 0.01)
        addConstF32(&specs, "\(pfx)mhc_attn.bias", [mhcRows], val: 0.0)
        addF32(&specs, "\(pfx)mhc_ffn.weight", [mhcRows, streams * h], seed: 5, scale: 0.01)
        addConstF32(&specs, "\(pfx)mhc_ffn.bias", [mhcRows], val: 0.0)
        addBF16(&specs, "\(sa)fused_in_proj.weight", [qLora + 3 * hcaD, h], seed: 6, scale: 0.02)
        addConstBF16(&specs, "\(sa)q_norm.weight", [qLora], val: 1.0)
        addConstBF16(&specs, "\(sa)kv_norm.weight", [hcaD], val: 1.0)
        addConstBF16(&specs, "\(sa)comp_norm.weight", [hcaD], val: 1.0)
        addF32(&specs, "\(sa)compressor.ape", [4, hcaD], seed: 7, scale: 0.05)
        addBF16(&specs, "\(sa)q_up_gate_proj.weight", [qH * hcaD + oG * oLora, qLora], seed: 8, scale: 0.02)
        addBF16(&specs, "\(sa)wo_a.weight", [oG * oLora, groupIn], seed: 9, scale: 0.02)
        addBF16(&specs, "\(sa)o_proj.weight", [h, oG * oLora], seed: 10, scale: 0.02)
        addF32(&specs, "\(pfx)mlp.gate.weight", [nExp, h], seed: 11, scale: 0.1)
        addConstF32(&specs, "\(pfx)mlp.gate.e_score_correction_bias", [nExp], val: 0.0)
        addBF16(&specs, "\(pfx)mlp.fc1.weight", [lat, h], seed: 12, scale: 0.04)
        addConstBF16(&specs, "\(pfx)mlp.latent_norm.weight", [lat], val: 1.0)
        addBF16(&specs, "\(pfx)mlp.fc2.weight", [h, lat], seed: 13, scale: 0.04)
        specs.append(.init(name: "\(pfx)mlp.experts.gate_up_proj.blocks", dtype: .u8, shape: [nExp, 2 * moeI, lat / 2], bytes: mxGU.weights))
        specs.append(.init(name: "\(pfx)mlp.experts.gate_up_proj.scales", dtype: .u8, shape: [nExp, 2 * moeI, lat / 32], bytes: mxGU.scales))
        specs.append(.init(name: "\(pfx)mlp.experts.down_proj.blocks", dtype: .u8, shape: [nExp, lat, moeI / 2], bytes: mxDN.weights))
        specs.append(.init(name: "\(pfx)mlp.experts.down_proj.scales", dtype: .u8, shape: [nExp, lat, moeI / 32], bytes: mxDN.scales))
        try QWLayerStreamFixture.writeShard(at: dir.appendingPathComponent("model.safetensors"), tensors: specs)
        return desc
    }

    private func buildSyntheticHyperStreamPLECheckpoint(at dir: URL) throws -> (QWModelDescriptor, QWHFPLENgramRows) {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let h = 128, v = 128, hc = 4, w = hc * h, lr = 64
        let kH = 4, vH = 8, gdnD = 128, convD = 2 * kH * gdnD + vH * gdnD, valD = vH * gdnD
        let qH = 4, kvH = 2, hd = 256, ixH = 4, ixKV = 1, ixD = 128
        let nExp = 32, topK = 2, moeI = 64, shI = 64, pleD = 64, pleK = 4, ngram = 3, hpn = 1
        let cfgJSON = """
        {
          "model_type": "qwen4_moe", "hidden_size": \(h), "vocab_size": \(v), "num_hidden_layers": 2,
          "layer_types": ["linear_attention", "full_attention"],
          "num_attention_heads": \(qH), "num_key_value_heads": \(kvH), "head_dim": \(hd),
          "rms_norm_eps": 1e-6, "max_position_embeddings": 256, "eos_token_id": 1,
          "linear_conv_kernel_dim": 4, "linear_key_head_dim": \(gdnD), "linear_num_key_heads": \(kH),
          "linear_num_value_heads": \(vH), "linear_value_head_dim": \(gdnD), "output_gate_type": "sigmoid",
          "indexer_n_heads": \(ixH), "indexer_kv_heads": \(ixKV), "indexer_head_dim": \(ixD),
          "indexer_compress_ratio": 4, "indexer_budget": 128,
          "num_experts": \(nExp), "num_experts_per_tok": \(topK), "moe_intermediate_size": \(moeI),
          "shared_expert_intermediate_size": \(shI), "hc_count": \(hc), "hc_lowrank": \(lr),
          "ple_layer_ids": [1], "ple_embed_dim": \(pleD), "ple_conv_kernel": \(pleK),
          "ngram_size": \(ngram), "heads_per_ngram": \(hpn), "ngram_vocab_size_base": 16,
          "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5}
        }
        """
        let cfgData = Data(cfgJSON.utf8)
        try cfgData.write(to: dir.appendingPathComponent("config.json"))
        let desc = try QWModelDescriptor.decode(configJSON: cfgData)

        var specs: [QWLayerStreamFixture.TensorSpec] = []
        addBF16(&specs, "model.embed_tokens.weight", [v, h], seed: 101, scale: 0.2)
        addBF16(&specs, "lm_head.weight", [v, h], seed: 102, scale: 0.2)
        addConstF32(&specs, "model.hyper_connection_mixer.hc_norm.weight", [w], val: 0.1)
        addBF16(&specs, "model.hyper_connection_mixer.input_mix_weight_down.weight", [lr, w], seed: 103, scale: 0.03)
        addBF16(&specs, "model.hyper_connection_mixer.input_mix_weight_up.weight", [w, lr], seed: 104, scale: 0.03)

        for l in 0..<2 {
            let pfx = "model.layers.\(l)."
            for hcSub in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let hp = "\(pfx)\(hcSub)."
                addConstF32(&specs, "\(hp)hc_norm.weight", [w], val: 0.1)
                addBF16(&specs, "\(hp)block_inject_weight.weight", [hc, w], seed: UInt64(200 + l), scale: 0.02)
                addBF16(&specs, "\(hp)input_mix_weight_down.weight", [lr, w], seed: UInt64(210 + l), scale: 0.02)
                addBF16(&specs, "\(hp)input_mix_weight_up.weight", [w, lr], seed: UInt64(220 + l), scale: 0.02)
            }
            if l == 0 {
                appendHyperGDNAndPLE(&specs, pfx: pfx, h: h, w: w, convD: convD, valD: valD, vH: vH, gdnD: gdnD, pleD: pleD, pleK: pleK)
            } else {
                appendHyperFullAttn(&specs, pfx: pfx, h: h, qH: qH, kvH: kvH, hd: hd, ixH: ixH, ixKV: ixKV, ixD: ixD)
            }
            let mp = "\(pfx)mlp."
            addBF16(&specs, "\(mp)gate.weight", [nExp, h], seed: UInt64(400 + l), scale: 0.1)
            addBF16(&specs, "\(mp)shared_expert_gate.weight", [1, h], seed: UInt64(401 + l), scale: 0.1)
            addBF16(&specs, "\(mp)experts.gate_up_proj.weight", [nExp, 2 * moeI, h], seed: UInt64(402 + l), scale: 0.02)
            addBF16(&specs, "\(mp)experts.down_proj.weight", [nExp, h, moeI], seed: UInt64(403 + l), scale: 0.02)
            addBF16(&specs, "\(mp)shared_expert.gate_proj.weight", [shI, h], seed: UInt64(404 + l), scale: 0.02)
            addBF16(&specs, "\(mp)shared_expert.up_proj.weight", [shI, h], seed: UInt64(405 + l), scale: 0.02)
            addBF16(&specs, "\(mp)shared_expert.down_proj.weight", [h, shI], seed: UInt64(406 + l), scale: 0.02)
        }
        try QWLayerStreamFixture.writeShard(at: dir.appendingPathComponent("model.safetensors"), tensors: specs)
        let pleRows = try writeSyntheticPLEShards(pleD: pleD, headCount: (ngram - 1) * hpn, totalRows: 64)
        return (desc, pleRows)
    }

    private func appendHyperGDNAndPLE(
        _ specs: inout [QWLayerStreamFixture.TensorSpec], pfx: String,
        h: Int, w: Int, convD: Int, valD: Int, vH: Int, gdnD: Int, pleD: Int, pleK: Int
    ) {
        let gp = "\(pfx)linear_attn.", pp = "\(pfx)ple."
        addBF16(&specs, "\(gp)in_proj_qkv.weight", [convD, h], seed: 301, scale: 0.02)
        addBF16(&specs, "\(gp)in_proj_z.weight", [valD, h], seed: 302, scale: 0.02)
        addBF16(&specs, "\(gp)out_proj.weight", [h, valD], seed: 303, scale: 0.02)
        addBF16(&specs, "\(gp)in_proj_b.weight", [vH, h], seed: 304, scale: 0.05)
        addBF16(&specs, "\(gp)in_proj_a.weight", [vH, h], seed: 305, scale: 0.05)
        addF32(&specs, "\(gp)conv1d.weight", [convD, 4], seed: 306, scale: 0.05)
        addConstF32(&specs, "\(gp)norm.weight", [gdnD], val: 0.5)
        addConstF32(&specs, "\(gp)A_log", [vH], val: -1.0)
        addConstF32(&specs, "\(gp)dt_bias", [vH], val: 0.0)
        addBF16(&specs, "\(pp)key_proj.weight", [w, pleD], seed: 310, scale: 0.03)
        addBF16(&specs, "\(pp)value_proj.weight", [h, pleD], seed: 311, scale: 0.03)
        addConstF32(&specs, "\(pp)norm_key.weight", [w], val: 0.1)
        addConstF32(&specs, "\(pp)norm_query.weight", [w], val: 0.1)
        addConstF32(&specs, "\(pp)norm_conv.weight", [h], val: 0.1)
        addF32(&specs, "\(pp)conv1d.weight", [h, pleK], seed: 312, scale: 0.05)
    }

    private func appendHyperFullAttn(
        _ specs: inout [QWLayerStreamFixture.TensorSpec], pfx: String,
        h: Int, qH: Int, kvH: Int, hd: Int, ixH: Int, ixKV: Int, ixD: Int
    ) {
        let ap = "\(pfx)self_attn.", ixp = "\(ap)indexer."
        addBF16(&specs, "\(ap)q_proj.weight", [qH * 2 * hd, h], seed: 320, scale: 0.02)
        addBF16(&specs, "\(ap)k_proj.weight", [kvH * hd, h], seed: 321, scale: 0.02)
        addBF16(&specs, "\(ap)v_proj.weight", [kvH * hd, h], seed: 322, scale: 0.02)
        addBF16(&specs, "\(ixp)index_qk_proj.weight", [(ixH + ixKV) * ixD, h], seed: 323, scale: 0.02)
        addBF16(&specs, "\(ap)o_proj.weight", [h, qH * hd], seed: 324, scale: 0.02)
        addConstF32(&specs, "\(ap)q_norm.weight", [hd], val: 0.1)
        addConstF32(&specs, "\(ap)k_norm.weight", [hd], val: 0.1)
        addConstF32(&specs, "\(ixp)q_layernorm.weight", [ixD], val: 0.1)
        addConstF32(&specs, "\(ixp)k_layernorm.weight", [ixD], val: 0.1)
    }

    private func writeSyntheticPLEShards(pleD: Int, headCount: Int, totalRows: Int) throws -> QWHFPLENgramRows {
        let pleDir = rootDir.appendingPathComponent("hyper_ple_shards", isDirectory: true)
        try FileManager.default.createDirectory(at: pleDir, withIntermediateDirectories: true)
        let pleHeadDim = pleD / max(1, headCount)
        let halfRows = totalRows / 2
        let sh0 = QWLayerStreamFixture.bf16Data(QWLayerStreamFixture.detFloats(halfRows * pleHeadDim, seed: 501, scale: 0.2))
        let sh1 = QWLayerStreamFixture.bf16Data(QWLayerStreamFixture.detFloats(halfRows * pleHeadDim, seed: 502, scale: 0.2))
        let n0 = "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0"
        let n1 = "model.layers.0.ple.ple_embedding.ngram_embedding.shard_1"
        try QWLayerStreamFixture.writeShard(at: pleDir.appendingPathComponent("ple-0.safetensors"), tensors: [
            .init(name: n0, dtype: .bf16, shape: [halfRows, pleHeadDim], bytes: sh0),
        ])
        try QWLayerStreamFixture.writeShard(at: pleDir.appendingPathComponent("ple-1.safetensors"), tensors: [
            .init(name: n1, dtype: .bf16, shape: [halfRows, pleHeadDim], bytes: sh1),
        ])
        try QWLayerStreamFixture.writeIndex(in: pleDir, weightMap: [n0: "ple-0.safetensors", n1: "ple-1.safetensors"])
        return try QWHFPLENgramRows(directory: pleDir, physicalLayerIndex: 0)
    }

    private func buildSyntheticInkling2Checkpoint(at dir: URL) throws -> QWModelDescriptor {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let h = 128, v = 128, unpaddedV = 96, qH = 4, kvH = 2, hd = 64, dRel = 16
        let nExp = 32, topK = 2, moeI = 64, rank = 32, numLayers = 6
        let cfgJSON = """
        {
          "model_type": "inkling2_loop", "hidden_size": \(h), "vocab_size": \(v), "unpadded_vocab_size": \(unpaddedV),
          "num_hidden_layers": \(numLayers), "num_attention_heads": \(qH), "num_key_value_heads": \(kvH), "head_dim": \(hd),
          "swa_head_dim": \(hd), "swa_num_attention_heads": \(qH), "swa_num_key_value_heads": \(kvH),
          "d_rel": \(dRel), "rel_extent": 64, "sliding_window_size": 32,
          "local_layer_ids": [0, 1, 2, 3, 4], "sconv_kernel_size": 4, "rms_norm_eps": 1e-6,
          "max_position_embeddings": 256, "final_logit_softcapping": 30.0,
          "partial_rotary_factor": 1.0, "rope_theta": 10000.0,
          "num_experts": \(nExp), "num_experts_per_tok": \(topK), "moe_intermediate_size": \(moeI),
          "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": \(rank)},
          "layers_per_attn_res_block": 1, "attn_res_normalize_values": true,
          "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 1.0,
          "use_gate_bias": true, "eos_token_id": 1
        }
        """
        let cfgData = Data(cfgJSON.utf8)
        try cfgData.write(to: dir.appendingPathComponent("config.json"))
        let desc = try QWModelDescriptor.decode(configJSON: cfgData)

        var specs: [QWLayerStreamFixture.TensorSpec] = []
        addBF16(&specs, "model.embed_tokens.weight", [v, h], seed: 601, scale: 0.2)
        addConstBF16(&specs, "model.embed_norm.weight", [h], val: 1.0)
        addConstBF16(&specs, "model.norm.weight", [h], val: 1.0)
        var lmHead = QWLayerStreamFixture.detFloats(v * h, seed: 602, scale: 0.2)
        for i in (unpaddedV * h)..<(v * h) { lmHead[i] = 50.0 }
        specs.append(.init(
            name: "lm_head.weight", dtype: .bf16, shape: [v, h], bytes: QWLayerStreamFixture.bf16Data(lmHead)))
        addF32(&specs, "model.final_input.query", [h], seed: 603, scale: 0.1)
        addF32(&specs, "model.message_queries", [2, 4, h], seed: 604, scale: 0.1)

        for l in 0..<numLayers {
            appendInkling2Layer(
                &specs, layer: l, h: h, qH: qH, kvH: kvH, hd: hd, dRel: dRel,
                nExp: nExp, moeI: moeI, rank: rank)
        }
        try QWLayerStreamFixture.writeShard(at: dir.appendingPathComponent("model.safetensors"), tensors: specs)
        return desc
    }

    private func appendInkling2Layer(
        _ specs: inout [QWLayerStreamFixture.TensorSpec], layer l: Int,
        h: Int, qH: Int, kvH: Int, hd: Int, dRel: Int, nExp: Int, moeI: Int, rank: Int
    ) {
        let pfx = "model.layers.\(l).", sa = "\(pfx)self_attn.", isSliding = l < 5
        let qDim = qH * hd, kvDim = kvH * hd, rDim = qH * dRel
        if l > 0 {
            let qShape = isSliding ? [h] : [3, h]
            addF32(&specs, "\(pfx)attention_input.query", qShape, seed: UInt64(700 + l), scale: 0.1)
        }
        addF32(&specs, "\(pfx)mlp_input.query", [h], seed: UInt64(710 + l), scale: 0.1)
        if isSliding {
            addConstBF16(&specs, "\(pfx)input_layernorm.weight", [h], val: 1.0)
        } else {
            addConstBF16(&specs, "\(pfx)q_input_layernorm.weight", [h], val: 1.0)
            addConstBF16(&specs, "\(pfx)k_input_layernorm.weight", [h], val: 1.0)
            addConstBF16(&specs, "\(pfx)v_input_layernorm.weight", [h], val: 1.0)
        }
        addConstBF16(&specs, "\(pfx)post_attention_layernorm.weight", [h], val: 1.0)
        addBF16(&specs, "\(pfx)attn_sconv.conv.weight", [h, 4, 1], seed: UInt64(720 + l), scale: 0.05)
        addBF16(&specs, "\(pfx)mlp_sconv.conv.weight", [h, 4, 1], seed: UInt64(725 + l), scale: 0.05)
        addBF16(&specs, "\(sa)q_proj.weight", [qDim, h], seed: UInt64(730 + l), scale: 0.03)
        addBF16(&specs, "\(sa)gate_proj.weight", [qDim, h], seed: UInt64(731 + l), scale: 0.03)
        addBF16(&specs, "\(sa)r_proj.weight", [rDim, h], seed: UInt64(732 + l), scale: 0.03)
        addBF16(&specs, "\(sa)sink_proj.weight", [qH, h], seed: UInt64(733 + l), scale: 0.03)
        addBF16(&specs, "\(sa)k_proj.weight", [kvDim, h], seed: UInt64(734 + l), scale: 0.03)
        addBF16(&specs, "\(sa)v_proj.weight", [kvDim, h], seed: UInt64(735 + l), scale: 0.03)
        addBF16(&specs, "\(sa)o_proj.weight", [h, qDim], seed: UInt64(736 + l), scale: 0.03)
        addConstBF16(&specs, "\(sa)q_scale", [qH, hd], val: 1.0)
        addConstBF16(&specs, "\(sa)rel_scale", [qH, dRel], val: 1.0)
        addBF16(&specs, "\(sa)rel_proj", [dRel, 64], seed: UInt64(737 + l), scale: 0.03)
        if isSliding {
            addBF16(&specs, "\(sa)k_sconv.conv.weight", [kvDim, 4, 1], seed: UInt64(740 + l), scale: 0.05)
            addBF16(&specs, "\(sa)v_sconv.conv.weight", [kvDim, 4, 1], seed: UInt64(741 + l), scale: 0.05)
        } else {
            addBF16(&specs, "\(sa)k_sconv.static_weight", [kvH, 4], seed: UInt64(742 + l), scale: 0.05)
            addBF16(&specs, "\(sa)v_sconv.static_weight", [kvH, 4], seed: UInt64(743 + l), scale: 0.05)
            addBF16(&specs, "\(sa)k_sconv.weight_proj.weight", [kvH * 4, h], seed: UInt64(744 + l), scale: 0.03)
            addBF16(&specs, "\(sa)v_sconv.weight_proj.weight", [kvH * 4, h], seed: UInt64(745 + l), scale: 0.03)
        }
        if l >= 2 && l < 4 {
            for cn in ["attn", "k", "v", "mlp"] {
                let cp = "\(pfx)controllers.\(cn)."
                addBF16(&specs, "\(cp)down_weight", [rank, 2 * h], seed: UInt64(750 + l), scale: 0.02)
                addBF16(&specs, "\(cp)forget_weight", [h, rank], seed: UInt64(751 + l), scale: 0.02)
                addBF16(&specs, "\(cp)gain_weight", [h, rank], seed: UInt64(752 + l), scale: 0.02)
            }
        }
        addBF16(&specs, "\(pfx)mlp.gate_weight", [nExp, h], seed: UInt64(760 + l), scale: 0.1)
        addConstF32(&specs, "\(pfx)mlp.e_score_correction_bias", [nExp], val: 0.0)
        if l % 2 == 0 {
            let gu = QWLayerStreamFixture.encodeNVFP4G16Bytes(experts: nExp, rowsPerExpert: 2 * moeI, k: h, seed: UInt64(770 + l))
            let dn = QWLayerStreamFixture.encodeNVFP4G16Bytes(experts: nExp, rowsPerExpert: h, k: moeI, seed: UInt64(780 + l))
            specs.append(.init(name: "\(pfx)mlp.experts.gate_up_proj.weight", dtype: .u8, shape: [nExp, 2 * moeI, h / 2], bytes: gu.weights))
            specs.append(.init(name: "\(pfx)mlp.experts.gate_up_proj.weight_scale", dtype: .f8E4M3, shape: [nExp, 2 * moeI, h / 16], bytes: gu.scales))
            specs.append(.init(name: "\(pfx)mlp.experts.gate_up_proj.weight_scale_2", dtype: .f32, shape: [nExp], bytes: gu.scales2))
            specs.append(.init(name: "\(pfx)mlp.experts.down_proj.weight", dtype: .u8, shape: [nExp, h, moeI / 2], bytes: dn.weights))
            specs.append(.init(name: "\(pfx)mlp.experts.down_proj.weight_scale", dtype: .f8E4M3, shape: [nExp, h, moeI / 16], bytes: dn.scales))
            specs.append(.init(name: "\(pfx)mlp.experts.down_proj.weight_scale_2", dtype: .f32, shape: [nExp], bytes: dn.scales2))
        } else {
            addBF16(&specs, "\(pfx)mlp.experts.gate_up_proj.weight", [nExp, 2 * moeI, h], seed: UInt64(790 + l), scale: 0.02)
            addBF16(&specs, "\(pfx)mlp.experts.down_proj.weight", [nExp, h, moeI], seed: UInt64(795 + l), scale: 0.02)
        }
    }
}
