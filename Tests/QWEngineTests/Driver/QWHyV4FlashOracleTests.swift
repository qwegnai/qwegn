// QWHyV4FlashOracleTests.swift — Env-gated 2-layer PyTorch-to-Metal E2E oracle parity test.
// Verifies Hy4.1-flash (iHC + heterogeneous 4h/8h MLA + KeyCompressor + Engram + LatentMoE Tile16)
// logits against exact dequantized QWP1 FP32 reference, plus M=1 vs M=8 parity.
import Foundation
import Metal
import QWAlloc
import XCTest
@testable import QWEngine

final class QWHyV4FlashOracleTests: XCTestCase {
    func testHyV4FlashPyTorchOracleAndM1VsM8ParityIfConfigured() throws {
        guard let dirPath = ProcessInfo.processInfo.environment["QW_HYV4_ORACLE_DIR"], !dirPath.isEmpty else {
            return
        }
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal GPU")
        struct OracleRef: Decodable {
            let pack_dir: String
            let tokens: [Int]
            let expected_last_logits: [Float]
            let expected_argmax: Int
        }
        let refURL = URL(fileURLWithPath: dirPath).appendingPathComponent("oracle_ref.json")
        let ref = try JSONDecoder().decode(OracleRef.self, from: Data(contentsOf: refURL))
        let driver = try QWEngineDriver(
            packPath: ref.pack_dir, maxTokens: 256, ropeRows: 256, kvMode: .f16,
            mtpDrafts: 0, prefillChunkSize: 32)

        func readLogits() -> [Float] {
            let ptr = driver.sc.logits.region.buffer.contents()
                .advanced(by: driver.sc.logits.region.base + driver.sc.logits.offset)
                .assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: ptr, count: driver.geometry.vocab))
        }
        func argmax(_ xs: [Float]) -> Int {
            xs.enumerated().max(by: { $0.element < $1.element })?.offset ?? -1
        }
        func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
            zip(a, b).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        }

        // 1. M=8 batched prefill (A8 dynamic activation quant in Tile16 W8A8/W4A8) vs PyTorch FP32 A16 ref.
        // Law 11 ruling: A8 quantization amplified ~22x by post_proj_norm produces ~0.037 max diff;
        // exact argmax and < 5e-2 gate prefill, while M=1 (A16) remains strictly gated at < 5e-3.
        let sPrefill = try driver.makeSession(promptTokens: ref.tokens.count)
        defer { driver.finishSession(sPrefill) }
        _ = try driver.prefill(sPrefill, tokens: ref.tokens, mode: nil)
        let gotPrefill = readLogits()
        let diffPrefill = maxAbsDiff(gotPrefill, ref.expected_last_logits)
        XCTAssertEqual(argmax(gotPrefill), ref.expected_argmax,
                       "prefill argmax mismatch (maxDiff=\(diffPrefill))")
        XCTAssertLessThan(diffPrefill, 5e-2, "prefill M=8 max_abs_diff=\(diffPrefill) >= 5e-2")

        // 2. M=1 serial decode (A16 activations) vs PyTorch FP32 ref (< 5e-3) and vs M=8 prefill (< 5e-2).
        let sSerial = try driver.makeSession(promptTokens: ref.tokens.count)
        defer { driver.finishSession(sSerial) }
        driver.activeCollectLogprobs = true
        defer { driver.activeCollectLogprobs = false }
        _ = try driver.prefill(sSerial, tokens: Array(ref.tokens.prefix(1)), mode: nil)
        var lastTok = -1
        for tok in ref.tokens.dropFirst() {
            lastTok = try driver.decodeStep(sSerial, token: tok)
        }
        let gotSerial = readLogits()
        let diffSerial = maxAbsDiff(gotSerial, ref.expected_last_logits)
        let diffM1M8 = maxAbsDiff(gotSerial, gotPrefill)
        XCTAssertEqual(lastTok, ref.expected_argmax, "serial M=1 returned token mismatch")
        XCTAssertEqual(argmax(gotSerial), ref.expected_argmax,
                       "serial M=1 argmax mismatch (maxDiff=\(diffSerial))")
        XCTAssertLessThan(diffSerial, 5e-3, "serial M=1 max_abs_diff=\(diffSerial) >= 5e-3")
        XCTAssertLessThan(diffM1M8, 5e-2, "M=1 vs M=8 max_abs_diff=\(diffM1M8) >= 5e-2")
    }
}
