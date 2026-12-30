// QWLSALowKVMultiHeadTests.swift — Tests for 32-aligned KV=1..4 Polar-LM4 MH-LSA,
// non-32 SVD + 8K e-means promotion, low-KV thresholds, and QLSADLT2/3 mismatch rejection.
import XCTest
import Metal
@testable import QWAttn
import QWCore
import QWHAL

final class QWLSALowKVMultiHeadTests: XCTestCase {
    private func makeTestGeometry(qHeads: Int, kvHeads: Int, headDim: Int, partialRotary: Double) throws -> QWModelGeometry {
        let json = """
        {
          "model_type": "qwen3",
          "vocab_size": 1024,
          "hidden_size": 512,
          "num_hidden_layers": 2,
          "num_attention_heads": \(qHeads),
          "num_key_value_heads": \(kvHeads),
          "head_dim": \(headDim),
          "intermediate_size": 1024,
          "max_position_embeddings": 65536,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "partial_rotary_factor": \(partialRotary),
          "eos_token_id": 2
        }
        """
        let desc = try QWModelDescriptor.decode(configJSON: Data(json.utf8))
        return QWModelGeometry(descriptor: desc)
    }

    func testLowKV32AlignedPolarMHAndNon32SVDEmeansRouting() throws {
        // KV=1,2,4 with 32-aligned sliceDim (128, 192) route to Polar-LM4 MH-LSA.
        for (qH, kvH, hd, prf, expectSlice) in [
            (8, 1, 128, 1.0, 128),
            (32, 2, 128, 1.0, 128),
            (24, 4, 256, 0.25, 192),
        ] {
            let geom = try makeTestGeometry(qHeads: qH, kvHeads: kvH, headDim: hd, partialRotary: prf)
            XCTAssertEqual(geom.lsaHeadSliceDim, expectSlice)
            let strat = QWLSAConfig(mode: .auto).resolvingRuntimeStrategy(
                qHeads: geom.qHeads, kvHeads: geom.kvHeads, sliceDim: geom.lsaHeadSliceDim,
                hasSinkRel: false, maxContext: 32_768, env: [:]
            )
            XCTAssertTrue(strat.prefersMultiHeadDirect, "Expected MH-LSA for KV=\(kvH) slice=\(expectSlice)")
            let capsM5 = QWMZFPolicy.lsaCapabilities(
                isMultiHeadDirect: true, indexDim: 64, sliceDim: expectSlice,
                isMetal4TensorCapable: true, supportsSimdgroupMMA: true
            )
            XCTAssertTrue(capsM5.supportsPolar)
            XCTAssertEqual(capsM5.autoDefault, .polarNAX)
            let capsM3 = QWMZFPolicy.lsaCapabilities(
                isMultiHeadDirect: true, indexDim: 64, sliceDim: expectSlice,
                isMetal4TensorCapable: false, supportsSimdgroupMMA: true
            )
            XCTAssertTrue(capsM3.supportsPolar)
            XCTAssertEqual(capsM3.autoDefault, .off)
        }

        // Non-32-aligned sliceDim=48 stays on Rank-64 SVD + 8K e-means-4096.
        let strat48 = QWLSAConfig(mode: .auto).resolvingRuntimeStrategy(
            qHeads: 16, kvHeads: 2, sliceDim: 48, hasSinkRel: false, maxContext: 8_192, env: [:]
        )
        XCTAssertFalse(strat48.prefersMultiHeadDirect)
        XCTAssertEqual(strat48.config.alignedClusterBlock, QWLSAConfig.emeansClusterBlock)

        // Explicit --lsa-mode svd without explicit clusterBlock promotes to e-means-4096 at 8,192.
        let explicitSVD8K = QWLSAConfig(mode: .svd).resolvingRuntimeStrategy(
            qHeads: 32, kvHeads: 2, sliceDim: 128, hasSinkRel: false, maxContext: 8_192, env: [:]
        )
        XCTAssertFalse(explicitSVD8K.prefersMultiHeadDirect)
        XCTAssertEqual(explicitSVD8K.config.alignedClusterBlock, QWLSAConfig.emeansClusterBlock)
    }

    func testLowKVOperatorThresholdsAndDeltaMagicRejection() throws {
        guard let dev = MTLCreateSystemDefaultDevice(),
              !dev.name.localizedCaseInsensitiveContains("paravirtual") else {
            throw XCTSkip("Requires Apple Silicon Metal device")
        }
        let geom = try makeTestGeometry(qHeads: 32, kvHeads: 2, headDim: 128, partialRotary: 1.0)
        let hal = try QWHal(geometry: geom)
        let weights = [
            QWLSAOperator.LayerWeights(physicalLayer: 0, wqIdxF16: [], wkIdxF16: [], isHeadFactorized: true),
            QWLSAOperator.LayerWeights(physicalLayer: 1, wqIdxF16: [], wkIdxF16: [], isHeadFactorized: true),
        ]
        let op = try QWLSAOperator(
            hal: hal, geometry: geom, config: QWLSAConfig(mode: .auto),
            layerWeights: weights, maxContext: 16_384, maxPrefillChunk: 64
        )
        XCTAssertTrue(op.isMultiHeadDirect)
        let d16 = op.decodeSparseThreshold(kvBits: 16, sequenceLength: 16_384)
        let d8 = op.decodeSparseThreshold(kvBits: 8, sequenceLength: 16_384)
        let d4 = op.decodeSparseThreshold(kvBits: 4, sequenceLength: 16_384)
        XCTAssertGreaterThan(d16, op.config.denseBypassThreshold(forSequenceLength: 16_384))
        XCTAssertGreaterThan(d8, d16)
        XCTAssertGreaterThan(d4, d8)

        // QLSADLT2 (SVD Polar) header must be rejected cleanly by MH-LSA operator (QLSADLT3).
        if op.usesPolarMHKeys {
            var fakeDelta = Data(count: 32)
            var oldMagic = QWLSAOperator.polarDeltaMagic
            fakeDelta.replaceSubrange(0..<8, with: Data(bytes: &oldMagic, count: 8))
            XCTAssertFalse(op.isValidIndexerState(fakeDelta, position: 64))
            XCTAssertFalse(op.restoreIndexerState(fakeDelta, position: 64))
        }

        // Cross-loop reuse (2 visits of same physical layer -> L_reuse = 2.0) lowers roofline crossover.
        let weightsLoop = [
            QWLSAOperator.LayerWeights(physicalLayer: 0, wqIdxF16: [], wkIdxF16: [], isHeadFactorized: true),
            QWLSAOperator.LayerWeights(physicalLayer: 0, wqIdxF16: [], wkIdxF16: [], isHeadFactorized: true),
        ]
        let opNoReuse = try QWLSAOperator(
            hal: hal, geometry: geom,
            config: QWLSAConfig(mode: .auto, crossLoopReuse: false),
            layerWeights: weightsLoop, maxContext: 65_536, maxPrefillChunk: 64
        )
        let opReuse = try QWLSAOperator(
            hal: hal, geometry: geom,
            config: QWLSAConfig(mode: .auto, crossLoopReuse: true),
            layerWeights: weightsLoop, maxContext: 65_536, maxPrefillChunk: 64
        )
        XCTAssertEqual(opNoReuse.rooflineSpec(kvBits: 4).loopReuseCount, 1.0, accuracy: 1e-9)
        XCTAssertEqual(opReuse.rooflineSpec(kvBits: 4).loopReuseCount, 2.0, accuracy: 1e-9)
        XCTAssertLessThan(
            opReuse.decodeSparseThreshold(kvBits: 4, sequenceLength: 16_384),
            opNoReuse.decodeSparseThreshold(kvBits: 4, sequenceLength: 16_384)
        )
    }
}
