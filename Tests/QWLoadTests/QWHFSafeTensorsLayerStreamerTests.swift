// QWHFSafeTensorsLayerStreamerTests.swift — Synthetic multi-shard HF/MLX8 streaming & quant tests.
import Foundation
import Metal
import XCTest
@testable import QWLoad
import QWAlloc
import QWCore
import QWHAL
import QWQuant

final class QWHFSafeTensorsLayerStreamerTests: XCTestCase {
    private var rootDir: URL!

    override func setUpWithError() throws {
        rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("hf-stream-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: rootDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: rootDir)
    }

    // MARK: - Helpers

    private struct TensorInput { let name: String; let dtype: QWSafeTensorsDType; let shape: [Int]; let bytes: Data }

    private func writeShard(at url: URL, tensors: [TensorInput]) throws {
        let w = try QWSafeTensorsWriter(url: url, tensors: tensors.map { .init(name: $0.name, dtype: $0.dtype, shape: $0.shape) })
        for t in tensors {
            try t.bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in try w.append(tensor: t.name, bytes: raw) }
        }
        try w.finish()
    }

    private func writeIndex(in dir: URL, weightMap: [String: String]) throws {
        let obj: [String: Any] = ["metadata": ["total_size": 0], "weight_map": weightMap]
        try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
            .write(to: dir.appendingPathComponent("model.safetensors.index.json"))
    }

    private func writeConfig(in dir: URL, json: [String: Any]) throws {
        try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
            .write(to: dir.appendingPathComponent("config.json"))
    }

    private func bf16Data(_ floats: [Float]) -> Data {
        floats.map(QWBF16.fromFloatRNE).withUnsafeBytes { (raw: UnsafeRawBufferPointer) in Data(raw) }
    }
    private func f32Data(_ floats: [Float]) -> Data {
        floats.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in Data(raw) }
    }
    private func readBF16(_ buf: any MTLBuffer, byteOffset: Int, count: Int) -> [Float] {
        let p = buf.contents().advanced(by: byteOffset).assumingMemoryBound(to: UInt16.self)
        return (0..<count).map { Float(bitPattern: UInt32(p[$0].littleEndian) << 16) }
    }
    private func readF32(_ buf: any MTLBuffer, byteOffset: Int, count: Int) -> [Float] {
        let p = buf.contents().advanced(by: byteOffset).assumingMemoryBound(to: Float.self)
        return (0..<count).map { p[$0] }
    }

    private func makeDesc(
        hidden: Int = 64, numLayers: Int = 2,
        layerTypes: [String] = ["full_attention", "full_attention"],
        numExperts: Int? = 2, moeInter: Int? = 8,
        gdnQKHeads: Int = 0, gdnVHeads: Int = 0, gdnHeadDim: Int = 0,
        gdnQKV: Int = 0, gdnZ: Int = 0,
        topkMethod: String? = nil
    ) -> QWModelDescriptor {
        QWModelDescriptor(
            family: .qwen3Dense, modelType: "qwen3", capabilities: [.moe],
            hidden: hidden, vocab: 64, denseIntermediate: 64, numLayers: numLayers,
            layerTypes: layerTypes, fullAttentionInterval: 1,
            rmsEps: 1e-6, maxPositionEmbeddings: 256,
            qHeads: 2, kvHeads: 2, headDim: 32, attnOutputGate: false,
            partialRotaryFactor: 1.0, ropeTheta: 10000.0,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil,
            numExperts: numExperts, expertsPerTok: 1, moeIntermediate: moeInter,
            sharedExpertIntermediate: nil, expertGateType: "softmax",
            hcCount: nil, hcLowrank: nil,
            gdnQKHeads: gdnQKHeads, gdnVHeads: gdnVHeads, gdnHeadDim: gdnHeadDim,
            gdnQKVChannels: gdnQKV, gdnZChannels: gdnZ, gdnConvKernel: gdnQKHeads > 0 ? 4 : 0,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2,
            topkMethod: topkMethod
        )
    }

    private func makeArena(_ hal: QWHal, bytes: Int = 8 << 20) throws -> (any MTLBuffer, QWSubArena) {
        guard let buf = hal.device.makeBuffer(length: bytes, options: .storageModeShared) else { throw XCTSkip("Cannot allocate Metal slab") }
        return (buf, QWSubArena(region: QWMRegion(buffer: buf, base: 0, length: buf.length)))
    }

    // MARK: - 1. Index: blobs/ symlinks, traversal guard, flashindexer/, skipped aux, O(1) arena reuse

    func testIndexSymlinksFlashIndexerPrefetchAndO1ArenaReuse() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let blobs = rootDir.appendingPathComponent("blobs", isDirectory: true)
        let snap = rootDir.appendingPathComponent("snapshots/rev1", isDirectory: true)
        let fiDir = snap.appendingPathComponent("flashindexer", isDirectory: true)
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: fiDir, withIntermediateDirectories: true)

        let l0Floats: [Float] = (0..<(4 * 64)).map { Float($0 % 17) * 0.25 - 2.0 }
        let l1Floats: [Float] = (0..<(4 * 64)).map { Float(($0 + 3) % 13) * 0.5 - 3.0 }
        let fiFloats: [Float] = (0..<(2 * 64)).map { Float($0 % 9) * 0.125 }
        let blobURL = blobs.appendingPathComponent("sha256_deadbeef")
        try writeShard(at: blobURL, tensors: [
            TensorInput(name: "model.layers.0.self_attn.q_proj.weight", dtype: .bf16, shape: [4, 64], bytes: bf16Data(l0Floats)),
            TensorInput(name: "model.layers.1.self_attn.q_proj.weight", dtype: .bf16, shape: [4, 64], bytes: bf16Data(l1Floats)),
            TensorInput(name: "visual.patch_embed.weight", dtype: .bf16, shape: [2, 2], bytes: bf16Data([1, 2, 3, 4])),
            TensorInput(name: "mtp.fc.weight", dtype: .bf16, shape: [2, 2], bytes: bf16Data([1, 2, 3, 4])),
            TensorInput(name: "model.layers.99.self_attn.q_proj.weight", dtype: .bf16, shape: [2, 2], bytes: bf16Data([1, 2, 3, 4])),
        ])
        let linkURL = snap.appendingPathComponent("model-00001-of-00002.safetensors")
        try FileManager.default.createSymbolicLink(atPath: linkURL.path, withDestinationPath: "../../blobs/sha256_deadbeef")
        try writeShard(at: fiDir.appendingPathComponent("flashindexer.safetensors"), tensors: [
            TensorInput(name: "model.layers.0.self_attn.indexer.wq_b.weight", dtype: .bf16, shape: [2, 64], bytes: bf16Data(fiFloats)),
        ])
        try writeIndex(in: snap, weightMap: [
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.1.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "visual.patch_embed.weight": "model-00001-of-00002.safetensors",
            "mtp.fc.weight": "model-00001-of-00002.safetensors",
            "model.layers.99.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0": "missing-ple-shard.safetensors",
        ])

        XCTAssertThrowsError(try QWHFSafeTensorsIndex.validatedShardURL(base: snap, fileName: "../escape.safetensors"))
        let desc = makeDesc(hidden: 64, numLayers: 2)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .standard)
        guard let src = try QWHFSafeTensorsLayerStreamer.open(url: snap, descriptor: desc, hal: hal) as? QWHFSafeTensorsLayerStreamer else {
            return XCTFail("Expected HF streamer")
        }
        XCTAssertEqual(src.sourceKind, .rawHF); XCTAssertEqual(src.weightBasis, .standard)
        XCTAssertTrue(src.index.hasVisionWeights); XCTAssertTrue(src.index.hasFlashIndexerSidecar)
        XCTAssertEqual(src.index.missingPLEShardCount, 1)
        XCTAssertFalse(src.index.has("visual.patch_embed.weight"))
        XCTAssertFalse(src.index.has("mtp.fc.weight"))
        XCTAssertFalse(src.index.has("model.layers.99.self_attn.q_proj.weight"))
        XCTAssertTrue(src.hasTensor("model.layers.0.self_attn.indexer.wq_b.weight"))

        let (slabBuf, arena) = try makeArena(hal)
        guard let prefetchBuf = hal.device.makeBuffer(length: 1 << 20, options: .storageModeShared) else { return XCTFail("prefetch buffer") }
        XCTAssertGreaterThan(try src.prefetchLayerRawBytes(0, into: prefetchBuf), 0)

        let v0 = try src.loadLinearView(
            names: ["model.layers.0.self_attn.q_proj.weight"], n: 4, k: 64, dtype: .bf16, transform: .none, into: arena, hal: hal)
        XCTAssertTrue(v0.blocks.region.buffer === slabBuf)
        XCTAssertEqual(readBF16(slabBuf, byteOffset: v0.blocks.offset, count: l0Floats.count), l0Floats)
        let usedLayer0 = arena.usedBytes
        XCTAssertGreaterThan(usedLayer0, 0)
        src.resetArena(arena); XCTAssertEqual(arena.usedBytes, 0)
        let v1 = try src.loadLinearView(
            names: ["model.layers.1.self_attn.q_proj.weight"], n: 4, k: 64, dtype: .bf16, transform: .none, into: arena, hal: hal)
        XCTAssertTrue(v1.blocks.region.buffer === slabBuf); XCTAssertEqual(arena.usedBytes, usedLayer0)
        XCTAssertEqual(readBF16(slabBuf, byteOffset: v1.blocks.offset, count: l1Floats.count), l1Floats)
    }

    // MARK: - 2. FP8_B128 non-128 tail (130x132) & 0x7F NaN rejection

    func testFP8B128Non128TailAndNaNRejection() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let dir = rootDir.appendingPathComponent("fp8", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try writeConfig(in: dir, json: ["quantization_config": ["weight_block_size": [128, 128]]])

        let n = 130, k = 132
        var fp8Bytes = [UInt8](repeating: 0x38, count: n * k) // 0x38 = +1.0
        for r in 0..<n {
            for c in 0..<k {
                let code: UInt8 = (r >= 128 && c >= 128) ? 0xBC : ((r >= 128) ? 0x40 : ((c >= 128) ? 0x3C : 0x38))
                fp8Bytes[r * k + c] = code // +1.0, +1.5, +2.0, -1.5 by quadrant
            }
        }
        let scales: [Float] = [0.5, 2.0, 4.0, 8.0] // [2, 2]
        var badBytes = fp8Bytes
        badBytes[(n - 1) * k + (k - 1)] = 0x7F // E4M3FN NaN in tail corner

        try writeShard(at: dir.appendingPathComponent("model.safetensors"), tensors: [
            TensorInput(name: "model.layers.0.self_attn.q_proj.weight", dtype: .f8E4M3, shape: [n, k], bytes: Data(fp8Bytes)),
            TensorInput(name: "model.layers.0.self_attn.q_proj.weight_scale_inv", dtype: .f32, shape: [2, 2], bytes: f32Data(scales)),
            TensorInput(name: "model.layers.0.self_attn.k_proj.weight", dtype: .f8E4M3, shape: [n, k], bytes: Data(badBytes)),
            TensorInput(name: "model.layers.0.self_attn.k_proj.weight_scale_inv", dtype: .f32, shape: [2, 2], bytes: f32Data(scales)),
        ])

        let desc = makeDesc(hidden: k, numLayers: 1)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .standard)
        let src = try QWHFSafeTensorsLayerStreamer(url: dir, descriptor: desc, hal: hal)
        let (slabBuf, arena) = try makeArena(hal)

        let view = try src.loadLinearView(
            names: ["model.layers.0.self_attn.q_proj.weight"], n: n, k: k, dtype: .bf16, transform: .none, into: arena, hal: hal)
        XCTAssertEqual(view.containerKind, .bf16)
        let got = readBF16(slabBuf, byteOffset: view.blocks.offset, count: n * k)
        XCTAssertEqual(got[0 * k + 0], 1.0 * 0.5, accuracy: 1e-4); XCTAssertEqual(got[0 * k + 128], 1.5 * 2.0, accuracy: 1e-4)
        XCTAssertEqual(got[128 * k + 0], 2.0 * 4.0, accuracy: 1e-4); XCTAssertEqual(got[129 * k + 131], -1.5 * 8.0, accuracy: 1e-4)
        XCTAssertThrowsError(try src.loadLinearView(
            names: ["model.layers.0.self_attn.k_proj.weight"], n: n, k: k, dtype: .bf16, transform: .none, into: arena, hal: hal)
        ) { XCTAssertTrue(String(describing: $0).contains("k_proj.weight")) }
    }

    // MARK: - 3. MXFP4_G32 (0xFF NaN rejection) & MXFP8_G32 dense + native MoE banks

    func testMXFP4AndMXFP8DenseDequantNativeMoEAndUE8M0NaNRejection() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let dir = rootDir.appendingPathComponent("mx", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        // MXFP4 dense: 4x64 packed [4, 32] lo=0x2 (+1.0), hi=0xC (-2.0); UE8M0 scales [4, 2] = 127 (1.0), 128 (2.0).
        let mx4Packed = Data(repeating: 0xC2, count: 4 * 32)
        let mx4Sc = Data([127, 128, 127, 128, 127, 128, 127, 128])
        let mx4BadSc = Data([127, 128, 127, 128, 127, 128, 127, 0xFF]) // 0xFF UE8M0 NaN
        // MXFP8 dense: 4x64 E4M3FN 0x3C (+1.5) with UE8M0 [4, 2] = 128 (2.0) -> +3.0.
        let mx8Data = Data(repeating: 0x3C, count: 4 * 64)
        let mx8Sc = Data(repeating: 128, count: 4 * 2)
        // Native 3D MoE MXFP4 (layer 0) and MXFP8 (layer 1): experts=2, inter=32, inDim=64, outDim=64.
        let gu4W = Data(repeating: 0x22, count: 2 * 64 * 32), gu4Sc = Data(repeating: 127, count: 2 * 64 * 2)
        let dn4W = Data(repeating: 0x22, count: 2 * 64 * 16), dn4Sc = Data(repeating: 127, count: 2 * 64 * 1)
        let gu8W = Data(repeating: 0x38, count: 2 * 64 * 64), gu8Sc = Data(repeating: 127, count: 2 * 64 * 2)
        let dn8W = Data(repeating: 0x38, count: 2 * 64 * 32), dn8Sc = Data(repeating: 127, count: 2 * 64 * 1)
        var dn4BadSc = dn4Sc
        dn4BadSc[dn4BadSc.count - 1] = 0xFF

        try writeShard(at: dir.appendingPathComponent("model.safetensors"), tensors: [
            TensorInput(name: "model.layers.0.self_attn.q_proj.weight", dtype: .u8, shape: [4, 32], bytes: mx4Packed),
            TensorInput(name: "model.layers.0.self_attn.q_proj.weight_scale_inv", dtype: .f8E8M0, shape: [4, 2], bytes: mx4Sc),
            TensorInput(name: "model.layers.0.self_attn.k_proj.weight", dtype: .u8, shape: [4, 32], bytes: mx4Packed),
            TensorInput(name: "model.layers.0.self_attn.k_proj.weight_scale_inv", dtype: .f8E8M0, shape: [4, 2], bytes: mx4BadSc),
            TensorInput(name: "model.layers.0.self_attn.v_proj.weight", dtype: .f8E4M3, shape: [4, 64], bytes: mx8Data),
            TensorInput(name: "model.layers.0.self_attn.v_proj.weight_scale_inv", dtype: .f8E8M0, shape: [4, 2], bytes: mx8Sc),
            TensorInput(name: "model.layers.0.mlp.experts.gate_up_proj", dtype: .u8, shape: [2, 64, 32], bytes: gu4W),
            TensorInput(name: "model.layers.0.mlp.experts.gate_up_proj_scale_inv", dtype: .f8E8M0, shape: [2, 64, 2], bytes: gu4Sc),
            TensorInput(name: "model.layers.0.mlp.experts.down_proj", dtype: .u8, shape: [2, 64, 16], bytes: dn4W),
            TensorInput(name: "model.layers.0.mlp.experts.down_proj_scale_inv", dtype: .f8E8M0, shape: [2, 64, 1], bytes: dn4Sc),
            TensorInput(name: "model.layers.1.mlp.experts.gate_up_proj", dtype: .f8E4M3, shape: [2, 64, 64], bytes: gu8W),
            TensorInput(name: "model.layers.1.mlp.experts.gate_up_proj_scale_inv", dtype: .f8E8M0, shape: [2, 64, 2], bytes: gu8Sc),
            TensorInput(name: "model.layers.1.mlp.experts.down_proj", dtype: .f8E4M3, shape: [2, 64, 32], bytes: dn8W),
            TensorInput(name: "model.layers.1.mlp.experts.down_proj_scale_inv", dtype: .f8E8M0, shape: [2, 64, 1], bytes: dn8Sc),
            TensorInput(name: "model.layers.2.mlp.experts.gate_up_proj", dtype: .u8, shape: [2, 64, 32], bytes: gu4W),
            TensorInput(name: "model.layers.2.mlp.experts.gate_up_proj_scale_inv", dtype: .f8E8M0, shape: [2, 64, 2], bytes: gu4Sc),
            TensorInput(name: "model.layers.2.mlp.experts.down_proj", dtype: .u8, shape: [2, 64, 16], bytes: dn4W),
            TensorInput(name: "model.layers.2.mlp.experts.down_proj_scale_inv", dtype: .f8E8M0, shape: [2, 64, 1], bytes: dn4BadSc),
        ])

        let desc = makeDesc(hidden: 64, numLayers: 3, layerTypes: ["full_attention", "full_attention", "full_attention"], numExperts: 2, moeInter: 32)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .standard)
        let src = try QWHFSafeTensorsLayerStreamer(url: dir, descriptor: desc, hal: hal)
        let (slabBuf, arena) = try makeArena(hal)

        let qv = try src.loadLinearView(names: ["model.layers.0.self_attn.q_proj.weight"], n: 4, k: 64, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let qGot = readBF16(slabBuf, byteOffset: qv.blocks.offset, count: 4 * 64)
        XCTAssertEqual(qGot[0], 1.0, accuracy: 1e-4); XCTAssertEqual(qGot[1], -2.0, accuracy: 1e-4)
        XCTAssertEqual(qGot[32], 2.0, accuracy: 1e-4); XCTAssertEqual(qGot[33], -4.0, accuracy: 1e-4)
        XCTAssertThrowsError(try src.loadLinearView(
            names: ["model.layers.0.self_attn.k_proj.weight"], n: 4, k: 64, dtype: .bf16, transform: .none, into: arena, hal: hal)
        ) { XCTAssertTrue(String(describing: $0).contains("k_proj.weight")) }
        let vv = try src.loadLinearView(names: ["model.layers.0.self_attn.v_proj.weight"], n: 4, k: 64, dtype: .bf16, transform: .none, into: arena, hal: hal)
        XCTAssertEqual(readBF16(slabBuf, byteOffset: vv.blocks.offset, count: 4 * 64)[0], 3.0, accuracy: 1e-4)

        let moe0 = try src.loadMoEExpertBanks(
            layer: 0, gateUpNames: ["model.layers.0.mlp.experts.gate_up_proj"], upNames: nil,
            downNames: ["model.layers.0.mlp.experts.down_proj"],
            experts: 2, intermediate: 32, inDim: 64, outDim: 64, into: arena, hal: hal)
        guard case .mxfp4(let gu4) = moe0.gateUp, case .mxfp4 = moe0.down else { return XCTFail("Expected .mxfp4") }
        XCTAssertEqual(gu4.rowsPerExpert, 64)

        let moe1 = try src.loadMoEExpertBanks(
            layer: 1, gateUpNames: ["model.layers.1.mlp.experts.gate_up_proj"], upNames: nil,
            downNames: ["model.layers.1.mlp.experts.down_proj"],
            experts: 2, intermediate: 32, inDim: 64, outDim: 64, into: arena, hal: hal)
        guard case .mxfp8(let gu8) = moe1.gateUp, case .mxfp8 = moe1.down else { return XCTFail("Expected .mxfp8") }
        XCTAssertEqual(gu8.rowsPerExpert, 64)

        XCTAssertThrowsError(try src.loadMoEExpertBanks(
            layer: 2, gateUpNames: ["model.layers.2.mlp.experts.gate_up_proj"], upNames: nil,
            downNames: ["model.layers.2.mlp.experts.down_proj"],
            experts: 2, intermediate: 32, inDim: 64, outDim: 64, into: arena, hal: hal))
    }

    // MARK: - 4. NVFP4_G16 (Ink2 w13 0::2/1::2 split + amax / denom -> s2)

    func testNVFP4W13SplitAndAmaxScale2() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let dir = rootDir.appendingPathComponent("nvfp4", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let experts = 2, inter = 16, inDim = 64, outDim = 64
        let wRowB = inDim / 2, scRowB = inDim / 16
        var w13 = Data(count: experts * 2 * inter * wRowB)
        var w13Sc = Data(count: experts * 2 * inter * scRowB)
        for e in 0..<experts {
            for r in 0..<(2 * inter) {
                let tag: UInt8 = (r % 2 == 0) ? UInt8(0x10 + e * 16 + (r / 2)) : UInt8(0x50 + e * 16 + (r / 2))
                let wBase = (e * 2 * inter + r) * wRowB, sBase = (e * 2 * inter + r) * scRowB
                w13.replaceSubrange(wBase..<(wBase + wRowB), with: repeatElement(tag, count: wRowB))
                w13Sc.replaceSubrange(sBase..<(sBase + scRowB), with: repeatElement((r % 2 == 0) ? 0x38 : 0x40, count: scRowB))
            }
        }
        try writeShard(at: dir.appendingPathComponent("model.safetensors"), tensors: [
            TensorInput(name: "model.llm.layers.0.mlp.experts.w13_weight", dtype: .u8, shape: [experts, 2 * inter, wRowB], bytes: w13),
            TensorInput(name: "model.llm.layers.0.mlp.experts.w13_weight_scale", dtype: .f8E4M3, shape: [experts, 2 * inter, scRowB], bytes: w13Sc),
            TensorInput(name: "model.llm.layers.0.mlp.experts.w13_weight_amax", dtype: .f32, shape: [experts], bytes: f32Data([12.0, 24.0])),
            TensorInput(name: "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator", dtype: .f32, shape: [1], bytes: f32Data([6.0])),
            TensorInput(name: "model.llm.layers.0.mlp.experts.w2_weight", dtype: .u8, shape: [experts, outDim, inter / 2], bytes: Data(repeating: 0x22, count: experts * outDim * (inter / 2))),
            TensorInput(name: "model.llm.layers.0.mlp.experts.w2_weight_scale", dtype: .f8E4M3, shape: [experts, outDim, 1], bytes: Data(repeating: 0x38, count: experts * outDim)),
            TensorInput(name: "model.llm.layers.0.mlp.experts.w2_weight_amax", dtype: .f32, shape: [experts], bytes: f32Data([18.0, 36.0])),
            TensorInput(name: "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator", dtype: .f32, shape: [1], bytes: f32Data([6.0])),
        ])

        let desc = makeDesc(hidden: inDim, numLayers: 1, numExperts: experts, moeInter: inter)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .standard)
        let src = try QWHFSafeTensorsLayerStreamer(url: dir, descriptor: desc, hal: hal)
        let (slabBuf, arena) = try makeArena(hal)

        let moe = try src.loadMoEExpertBanks(
            layer: 0, gateUpNames: ["model.layers.0.mlp.experts.gate_up_proj"], upNames: nil,
            downNames: ["model.layers.0.mlp.experts.down_proj"],
            experts: experts, intermediate: inter, inDim: inDim, outDim: outDim, into: arena, hal: hal)
        guard case .nvfp4(let gu) = moe.gateUp, case .nvfp4(let dn) = moe.down,
              let guS2 = gu.scales2, let dnS2 = dn.scales2 else { return XCTFail("Expected .nvfp4") }
        XCTAssertFalse(gu.splitGateUpScales2)
        XCTAssertEqual(readF32(slabBuf, byteOffset: guS2.offset, count: experts), [2.0, 4.0])
        XCTAssertEqual(readF32(slabBuf, byteOffset: dnS2.offset, count: experts), [3.0, 6.0])
        let wPtr = slabBuf.contents().advanced(by: gu.weights.offset).assumingMemoryBound(to: UInt8.self)
        let sPtr = slabBuf.contents().advanced(by: gu.scales.offset).assumingMemoryBound(to: UInt8.self)
        for e in 0..<experts {
            for i in 0..<inter {
                XCTAssertEqual(wPtr[(e * 2 * inter + i) * wRowB], UInt8(0x10 + e * 16 + i))
                XCTAssertEqual(wPtr[(e * 2 * inter + inter + i) * wRowB], UInt8(0x50 + e * 16 + i))
                XCTAssertEqual(sPtr[(e * 2 * inter + i) * scRowB], 0x38)
                XCTAssertEqual(sPtr[(e * 2 * inter + inter + i) * scRowB], 0x40)
            }
        }
    }

    // MARK: - 5. mlx8_dir (`language_model.model.*` + `.scales` + `.biases` -> `.nativeAffine`)

    func testMLX8DirNativeAffineLinearAndSwitchMoE() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let dir = rootDir.appendingPathComponent("mlx8", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try writeConfig(in: dir, json: ["quantization": ["bits": 8, "group_size": 64]])

        let n = 4, k = 64, packedCols = 16 // 8-bit: 64 * 8 / 32 = 16 u32s
        let u32Data = [UInt32](repeating: 0x0403_0201, count: n * packedCols).withUnsafeBytes { (r: UnsafeRawBufferPointer) in Data(r) }
        let scData = bf16Data([Float](repeating: 0.25, count: n))
        let biData = bf16Data([Float](repeating: -1.0, count: n))
        let exp = 2, inter = 64
        let eU32 = [UInt32](repeating: 0x0101_0101, count: exp * inter * packedCols).withUnsafeBytes { (r: UnsafeRawBufferPointer) in Data(r) }
        let eSc = bf16Data([Float](repeating: 0.5, count: exp * inter))
        let eBi = bf16Data([Float](repeating: 0.0, count: exp * inter))

        try writeShard(at: dir.appendingPathComponent("model.safetensors"), tensors: [
            TensorInput(name: "language_model.model.layers.0.self_attn.q_proj.weight", dtype: .u32, shape: [n, packedCols], bytes: u32Data),
            TensorInput(name: "language_model.model.layers.0.self_attn.q_proj.scales", dtype: .bf16, shape: [n, 1], bytes: scData),
            TensorInput(name: "language_model.model.layers.0.self_attn.q_proj.biases", dtype: .bf16, shape: [n, 1], bytes: biData),
            TensorInput(name: "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight", dtype: .u32, shape: [exp, inter, packedCols], bytes: eU32),
            TensorInput(name: "language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales", dtype: .bf16, shape: [exp, inter, 1], bytes: eSc),
            TensorInput(name: "language_model.model.layers.0.mlp.switch_mlp.gate_proj.biases", dtype: .bf16, shape: [exp, inter, 1], bytes: eBi),
            TensorInput(name: "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight", dtype: .u32, shape: [exp, inter, packedCols], bytes: eU32),
            TensorInput(name: "language_model.model.layers.0.mlp.switch_mlp.up_proj.scales", dtype: .bf16, shape: [exp, inter, 1], bytes: eSc),
            TensorInput(name: "language_model.model.layers.0.mlp.switch_mlp.up_proj.biases", dtype: .bf16, shape: [exp, inter, 1], bytes: eBi),
            TensorInput(name: "language_model.model.layers.0.mlp.switch_mlp.down_proj.weight", dtype: .u32, shape: [exp, k, packedCols], bytes: eU32),
            TensorInput(name: "language_model.model.layers.0.mlp.switch_mlp.down_proj.scales", dtype: .bf16, shape: [exp, k, 1], bytes: eSc),
            TensorInput(name: "language_model.model.layers.0.mlp.switch_mlp.down_proj.biases", dtype: .bf16, shape: [exp, k, 1], bytes: eBi),
        ])

        let desc = makeDesc(hidden: k, numLayers: 1, numExperts: exp, moeInter: inter)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .standard)
        guard let src = try QWHFSafeTensorsLayerStreamer.open(url: dir, descriptor: desc, hal: hal) as? QWHFSafeTensorsLayerStreamer else {
            return XCTFail("Expected HF streamer")
        }
        XCTAssertEqual(src.sourceKind, .mlxAffine); XCTAssertTrue(src.isMLXCheckpoint)
        let (slabBuf, arena) = try makeArena(hal)
        let qv = try src.loadLinearView(names: ["model.layers.0.self_attn.q_proj.weight"], n: n, k: k, dtype: .bf16, transform: .none, into: arena, hal: hal)
        XCTAssertEqual(qv.containerKind, .nativeAffine(bits: 8, group: 64)); XCTAssertTrue(qv.blocks.region.buffer === slabBuf)
        let moe = try src.loadMoEExpertBanks(
            layer: 0, gateUpNames: ["model.layers.0.mlp.experts.gate_up_proj"], upNames: nil,
            downNames: ["model.layers.0.mlp.experts.down_proj"],
            experts: exp, intermediate: inter, inDim: k, outDim: k, into: arena, hal: hal)
        XCTAssertEqual(moe.gateUp.weightView?.containerKind, .nativeAffine(bits: 8, group: 64))
        XCTAssertEqual(moe.down.weightView?.containerKind, .nativeAffine(bits: 8, group: 64))
    }

    // MARK: - 6. 2D Per-Expert 0..<8 Stacking + Coalescing Span Verification

    func test2DPerExpert0To8StackingAndCoalescedSpanCount() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let dir = rootDir.appendingPathComponent("exp2d", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let experts = 8, inter = 8, k = 64
        var inputs: [TensorInput] = []
        for e in 0..<experts {
            let gScale = Float(e + 1), uScale = Float(e + 10), dScale = Float(e + 20)
            inputs.append(TensorInput(name: "model.layers.0.mlp.experts.\(e).gate_proj.weight", dtype: .f8E4M3, shape: [inter, k], bytes: Data(repeating: 0x38, count: inter * k)))
            inputs.append(TensorInput(name: "model.layers.0.mlp.experts.\(e).gate_proj.weight_scale_inv", dtype: .f32, shape: [1, 1], bytes: f32Data([gScale])))
            inputs.append(TensorInput(name: "model.layers.0.mlp.experts.\(e).up_proj.weight", dtype: .f8E4M3, shape: [inter, k], bytes: Data(repeating: 0x38, count: inter * k)))
            inputs.append(TensorInput(name: "model.layers.0.mlp.experts.\(e).up_proj.weight_scale_inv", dtype: .f32, shape: [1, 1], bytes: f32Data([uScale])))
            inputs.append(TensorInput(name: "model.layers.0.mlp.experts.\(e).down_proj.weight", dtype: .f8E4M3, shape: [k, inter], bytes: Data(repeating: 0x38, count: k * inter)))
            inputs.append(TensorInput(name: "model.layers.0.mlp.experts.\(e).down_proj.weight_scale_inv", dtype: .f32, shape: [1, 1], bytes: f32Data([dScale])))
        }
        try writeShard(at: dir.appendingPathComponent("model.safetensors"), tensors: inputs)

        let desc = makeDesc(hidden: k, numLayers: 1, numExperts: experts, moeInter: inter)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .standard)
        let src = try QWHFSafeTensorsLayerStreamer(url: dir, descriptor: desc, hal: hal)

        let dummyPtr = UnsafeMutableRawPointer.allocate(byteCount: 16, alignment: 16)
        defer { dummyPtr.deallocate() }
        let allReqs = src.index.layerSlices(for: 0).map { QWCoalescedShardReader.ReadRequest(slice: $0, dstPtr: dummyPtr) }
        XCTAssertEqual(allReqs.count, 48)
        XCTAssertEqual(QWCoalescedShardReader().coalesceSpans(allReqs).count, 1)

        let (slabBuf, arena) = try makeArena(hal)
        let moe = try src.loadMoEExpertBanks(
            layer: 0, gateUpNames: ["model.layers.0.mlp.experts.gate_up_proj"], upNames: nil,
            downNames: ["model.layers.0.mlp.experts.down_proj"],
            experts: experts, intermediate: inter, inDim: k, outDim: k, into: arena, hal: hal)
        guard case .bf16(let gu) = moe.gateUp, case .bf16(let dn) = moe.down else { return XCTFail("Expected .bf16") }
        let guVals = readBF16(slabBuf, byteOffset: gu.weights.offset, count: experts * 2 * inter * k)
        let dnVals = readBF16(slabBuf, byteOffset: dn.weights.offset, count: experts * k * inter)
        for e in 0..<experts {
            XCTAssertEqual(guVals[(e * 2 * inter) * k], Float(e + 1), accuracy: 1e-3)
            XCTAssertEqual(guVals[(e * 2 * inter + inter) * k], Float(e + 10), accuracy: 1e-3)
            XCTAssertEqual(dnVals[(e * k) * inter], Float(e + 20), accuracy: 1e-3)
        }
    }

    // MARK: - 7. GDN per-qk_head [Q,K,V,Z]/[b,a] De-interleave + MLA q_b_proj + e_score_correction_bias

    func testGDNPerHeadDeinterleaveMLAQDeinterleaveAndZeroExpertBias() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let dir = rootDir.appendingPathComponent("gdn", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let qkH = 2, vH = 4, hd = 4, hidden = 16, vRatio = vH / qkH // q=8, k=8, v=16, z=16 => qkvz=48, ba=8
        let qkvzRows = qkH * (2 * hd + 2 * vRatio * hd), baRows = qkH * 2 * vRatio
        let qkvzSrc: [Float] = (0..<(qkvzRows * hidden)).map { Float($0 % 251) * 0.25 }
        let baSrc: [Float] = (0..<(baRows * hidden)).map { Float($0 % 127) * 0.5 }
        // MLA q_b_proj: qHeads=2, nopeDim=4, ropeDim=4 -> 16 rows x 16 cols
        let mlaSrc: [Float] = (0..<(16 * hidden)).map { Float($0 % 199) * 0.25 }

        try writeShard(at: dir.appendingPathComponent("model.safetensors"), tensors: [
            TensorInput(name: "model.layers.0.self_attn.in_proj_qkvz.weight", dtype: .bf16, shape: [qkvzRows, hidden], bytes: bf16Data(qkvzSrc)),
            TensorInput(name: "model.layers.0.self_attn.in_proj_ba.weight", dtype: .bf16, shape: [baRows, hidden], bytes: bf16Data(baSrc)),
            TensorInput(name: "model.layers.1.self_attn.q_b_proj.weight", dtype: .bf16, shape: [16, hidden], bytes: bf16Data(mlaSrc)),
        ])

        let desc = makeDesc(
            hidden: hidden, numLayers: 2, layerTypes: ["linear_attention", "full_attention"],
            numExperts: 4, moeInter: 8, gdnQKHeads: qkH, gdnVHeads: vH, gdnHeadDim: hd,
            gdnQKV: qkH * 2 * hd + vH * hd, gdnZ: vH * hd, topkMethod: "noaux_tc")
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .standard)
        let src = try QWHFSafeTensorsLayerStreamer(url: dir, descriptor: desc, hal: hal)
        let (slabBuf, arena) = try makeArena(hal)

        let qkvzView = try src.loadLinearView(
            names: ["model.layers.0.linear_attn.in_proj_qkv.weight", "model.layers.0.linear_attn.in_proj_z.weight"],
            n: qkvzRows, k: hidden, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let gotQKVZ = readBF16(slabBuf, byteOffset: qkvzView.blocks.offset, count: qkvzRows * hidden)

        // CPU reference (hf_fp8_utils.py:69-106): per qkHead [Q(hd), K(hd), V(vRatio*hd), Z(vRatio*hd)] -> [Q, K, V, Z]
        let vSpan = vRatio * hd
        let perHead = 2 * hd + 2 * vSpan
        var refQ: [Float] = [], refK: [Float] = [], refV: [Float] = [], refZ: [Float] = []
        for h in 0..<qkH {
            let base = h * perHead
            let q0 = base * hidden
            let k0 = (base + hd) * hidden
            let v0 = (base + 2 * hd) * hidden
            let z0 = (base + 2 * hd + vSpan) * hidden
            let end0 = (base + perHead) * hidden
            refQ.append(contentsOf: qkvzSrc[q0..<k0])
            refK.append(contentsOf: qkvzSrc[k0..<v0])
            refV.append(contentsOf: qkvzSrc[v0..<z0])
            refZ.append(contentsOf: qkvzSrc[z0..<end0])
        }
        var refQKV: [Float] = []
        refQKV.reserveCapacity(qkvzRows * hidden)
        refQKV.append(contentsOf: refQ)
        refQKV.append(contentsOf: refK)
        refQKV.append(contentsOf: refV)
        refQKV.append(contentsOf: refZ)
        XCTAssertEqual(gotQKVZ, refQKV)
        let abView = try src.loadLinearView(
            names: ["model.layers.0.linear_attn.in_proj_a.weight", "model.layers.0.linear_attn.in_proj_b.weight"],
            n: baRows, k: hidden, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let gotAB = readBF16(slabBuf, byteOffset: abView.blocks.offset, count: baRows * hidden)
        var refA: [Float] = [], refB: [Float] = []
        for h in 0..<qkH {
            let base = h * 2 * vRatio
            let b0 = base * hidden
            let a0 = (base + vRatio) * hidden
            let end0 = (base + 2 * vRatio) * hidden
            refB.append(contentsOf: baSrc[b0..<a0])
            refA.append(contentsOf: baSrc[a0..<end0])
        }
        var refAB: [Float] = []
        refAB.append(contentsOf: refA)
        refAB.append(contentsOf: refB)
        XCTAssertEqual(gotAB, refAB)

        let mlaV = try src.loadLinearView(
            names: ["model.layers.1.self_attn.q_b_proj.weight"], n: 16, k: hidden, dtype: .bf16,
            transform: .deinterleaveMLAQ(qHeads: 2, nopeDim: 4, ropeDim: 4), into: arena, hal: hal)
        let gotMLA = readBF16(slabBuf, byteOffset: mlaV.blocks.offset, count: 16 * hidden)
        var refMLA: [Float] = []
        refMLA.append(contentsOf: mlaSrc[0..<(4 * hidden)])
        refMLA.append(contentsOf: mlaSrc[(8 * hidden)..<(12 * hidden)])
        refMLA.append(contentsOf: mlaSrc[(4 * hidden)..<(8 * hidden)])
        refMLA.append(contentsOf: mlaSrc[(12 * hidden)..<(16 * hidden)])
        XCTAssertEqual(gotMLA, refMLA)

        let biasT = try src.loadTensor(
            names: ["model.layers.0.mlp.gate.e_score_correction_bias"], dtype: .f32, transform: .none, into: arena, hal: hal)
        XCTAssertEqual(readF32(slabBuf, byteOffset: biasT.offset, count: 4), [0, 0, 0, 0])
    }
}
