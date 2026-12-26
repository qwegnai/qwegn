// QWHyV4VisionTests.swift — Descriptor decode, CPU FP32 vs Metal FP16 parity,
// 3D M-RoPE grid construction, and --no-load-vision zero-UMA check for Hy4.1-flash ViT.
import Foundation
import Metal
import QWCore
import QWMM
import QWQuant
import QWVision
import XCTest

final class QWHyV4VisionTests: XCTestCase {
    private static func writeSafeTensors(
        url: URL,
        tensors: [(String, [Int], [Float])]
    ) throws {
        var header: [String: Any] = [:]
        var blob = Data()
        for (name, shape, values) in tensors {
            let start = blob.count
            var f16 = [UInt16](repeating: 0, count: values.count)
            for i in 0..<values.count { f16[i] = QWQuant.f32tof16Bits(values[i]) }
            f16.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, !raw.isEmpty {
                    blob.append(base.assumingMemoryBound(to: UInt8.self), count: raw.count)
                }
            }
            header[name] = ["dtype": "F16", "shape": shape, "data_offsets": [start, blob.count]]
        }
        var hData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while hData.count % 8 != 0 { hData.append(0x20) }
        var out = Data()
        var hLen = UInt64(hData.count).littleEndian
        withUnsafeBytes(of: &hLen) { out.append(contentsOf: $0) }
        out.append(hData)
        out.append(blob)
        try out.write(to: url)
    }

    func testHyV4VisionParityAndZeroUMAWhenUnloaded() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("no Metal GPU")
        }
        let d = 64, heads = 2, mlp = 128, patch = 4, merge = 2, outD = 96, mid = 96, depth = 2
        let cfgObj: [String: Any] = [
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "text_config": [
                "model_type": "hy_v4_flash",
                "hidden_size": outD, "vocab_size": 256, "num_hidden_layers": 2,
                "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 4,
                "q_lora_rank": 64, "kv_lora_rank": 64,
                "qk_nope_head_dim": 32, "qk_rope_head_dim": 32, "v_head_dim": 32,
                "sliding_window": 512,
                "rms_norm_eps": 1e-5, "max_position_embeddings": 1024,
                "eos_token_id": 2, "bos_token_id": 1,
                "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
            ],
            "vision_config": [
                "model_type": "hy_v4_flash",
                "hidden_size": d, "intermediate_size": mlp, "num_hidden_layers": depth,
                "num_attention_heads": heads, "num_key_value_heads": heads,
                "patch_size": patch, "spatial_merge_size": merge,
                "temporal_patch_size": 1, "out_hidden_size": outD,
                "rms_norm_eps": 1e-5, "rope_2d_theta": 10000.0,
            ],
        ]
        let cfgData = try JSONSerialization.data(withJSONObject: cfgObj)
        let desc = try QWModelDescriptor.decode(configJSON: cfgData)
        XCTAssertEqual(desc.visionTowerConfig?.patchEmbedKind, .hyV4SigLIP2)
        let vCfg = QWVisionConfig(descriptor: desc)
        XCTAssertEqual(vCfg.architecture, .hyV4)

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qwg-hyv4-vis-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try cfgData.write(to: dir.appendingPathComponent("config.json"))

        var state: UInt64 = 0x1234_5678
        func rand(_ n: Int, scale: Float = 0.08) -> [Float] {
            (0..<n).map { _ in
                state = state &* 6364136223846793005 &+ 1442695040888963407
                let u = Float(state >> 40) / Float(1 << 24)
                return (u * 2.0 - 1.0) * scale
            }
        }
        let pc = 3 * patch * patch
        var tensors: [(String, [Int], [Float])] = [
            ("vit.embeddings.patch_embedding.weight", [d, 3, patch, patch], rand(d * pc)),
            ("vit.embeddings.patch_embedding.bias", [d], rand(d, scale: 0.02)),
            ("vit.embeddings.position_embedding.weight", [17, d], rand(17 * d, scale: 0.05)),
            ("vit.perceive.norm.weight", [d], [Float](repeating: 1.0, count: d)),
            ("vit.perceive.proj.0.weight", [mid, d, merge, merge], rand(mid * merge * merge * d)),
            ("vit.perceive.proj.0.bias", [mid], rand(mid, scale: 0.02)),
            ("vit.perceive.proj.2.weight", [outD, mid, 1, 1], rand(outD * mid)),
            ("vit.perceive.proj.2.bias", [outD], rand(outD, scale: 0.02)),
            ("vit.perceive.image_newline", [outD], rand(outD, scale: 0.02)),
        ]
        for l in 0..<depth {
            let p = "vit.layers.\(l)."
            tensors.append((p + "input_layernorm.weight", [d], [Float](repeating: 1.0, count: d)))
            tensors.append((p + "input_layernorm.bias", [d], [Float](repeating: 0.0, count: d)))
            tensors.append((p + "post_attention_layernorm.weight", [d], [Float](repeating: 1.0, count: d)))
            tensors.append((p + "post_attention_layernorm.bias", [d], [Float](repeating: 0.0, count: d)))
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                tensors.append((p + "self_attn.\(proj).weight", [d, d], rand(d * d)))
                tensors.append((p + "self_attn.\(proj).bias", [d], rand(d, scale: 0.02)))
            }
            tensors.append((p + "mlp.dense_h_to_4h.weight", [mlp, d], rand(mlp * d)))
            tensors.append((p + "mlp.dense_h_to_4h.bias", [mlp], rand(mlp, scale: 0.02)))
            tensors.append((p + "mlp.dense_4h_to_h.weight", [d, mlp], rand(d * mlp)))
            tensors.append((p + "mlp.dense_4h_to_h.bias", [d], rand(d, scale: 0.02)))
        }
        try Self.writeSafeTensors(url: dir.appendingPathComponent("model.safetensors"), tensors: tensors)

        let ck = try QWVisionCheckpoint(dir: dir.path)
        XCTAssertEqual(ck.config.architecture, .hyV4)
        let refW = try QWHyV4VisionWeights(checkpoint: ck)
        let ref = QWHyV4VisionRef(weights: refW)
        let metal = try QWVisionMetalBackend(checkpoint: try QWVisionCheckpoint(dir: dir.path))

        let grid = QWVisionGridPlan(t: 1, h: 4, w: 4, merge: merge)
        var posIds: [Int32] = []
        var bIdx: [Int32] = []
        var bWgt: [Float] = []
        for y in 0..<4 {
            for x in 0..<4 {
                posIds.append(contentsOf: [Int32(y), Int32(x)])
                bIdx.append(contentsOf: [Int32(y * 4 + x), 0, 0, 0])
                bWgt.append(contentsOf: [1.0, 0.0, 0.0, 0.0])
            }
        }
        let bins = QWVisionRef.InterpBins(idx: bIdx, wgt: bWgt)
        let patches = rand(grid.nPatch * pc, scale: 0.4)
        let expected = ref.encode(patches: patches, plan: grid, posIds: posIds, bins: bins)
        let actual = try metal.encodeSync(
            patches: patches, grid: grid, bins: bins, posIds: posIds)
        XCTAssertEqual(actual.count, 4 * outD)
        var maxAbs: Float = 0
        for i in 0..<actual.count { maxAbs = max(maxAbs, abs(actual[i] - expected[i])) }
        XCTAssertLessThan(maxAbs, 5e-3, "QWHyV4Vision Metal vs CPU maxAbs=\(maxAbs)")

        try metal.setVisionLoaded(false)
        XCTAssertEqual(metal.residentBytes, 0)
    }
}
