// QWVisionMetalAllTowersTests.swift — Synthetic Metal vs CPU parity and
// on-demand residency tests across Qwen3-VL, SigLIP2, Inkling-2, and LFM3-VL.
import Foundation
import Metal
import QWCore
import QWHAL
import XCTest
@testable import QWMM
@testable import QWVision

final class QWVisionMetalAllTowersTests: XCTestCase {
    private struct LCG {
        var state: UInt64
        mutating func nextUniform() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u = Double((state >> 11) & 0x1FFFFF) / Double(1 << 21)
            return Float(u * 2.0 - 1.0)
        }
        mutating func nextF16Values(_ count: Int, scale: Float = 0.05) -> [Float] {
            (0..<count).map { _ in Float(Float16(scale * nextUniform())) }
        }
    }

    private static let repoRoot = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

    private static func skipUnlessMetalAvailable() throws -> (device: any MTLDevice, library: any MTLLibrary) {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true",
            "Metal ViT tests run on bare-metal Apple Silicon"
        )
        guard let dev = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device available") }
        try XCTSkipIf(dev.name.localizedCaseInsensitiveContains("paravirtual"), "Skip on Paravirtual GPU")
        let libURL = repoRoot.appendingPathComponent("Sources/QWMetal/kernel.metallib")
        guard FileManager.default.fileExists(atPath: libURL.path) else {
            throw XCTSkip("Missing kernel.metallib")
        }
        return (dev, try dev.makeLibrary(URL: libURL))
    }

    private static func errorStats(_ a: [Float], _ b: [Float]) -> (maxAbs: Float, cosSim: Double) {
        precondition(a.count == b.count && !a.isEmpty)
        var maxAbs: Float = 0, dot = 0.0, na = 0.0, nb = 0.0
        for i in 0..<a.count {
            let da = Double(a[i]), db = Double(b[i])
            maxAbs = max(maxAbs, abs(a[i] - b[i]))
            dot += da * db; na += da * da; nb += db * db
        }
        let denom = (na * nb).squareRoot()
        return (maxAbs, denom > 0 ? dot / denom : (na == 0 && nb == 0 ? 1.0 : 0.0))
    }

    private static func writeSafetensors(dir: URL, tensors: [(String, [Int], [Float])]) throws {
        var headerObj: [String: Any] = [:]
        var payload = Data()
        for (name, shape, vals) in tensors {
            let start = payload.count
            var f16 = [UInt16](repeating: 0, count: vals.count)
            for i in 0..<vals.count { f16[i] = Float16(vals[i]).bitPattern }
            f16.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                payload.append(raw.bindMemory(to: UInt8.self))
            }
            headerObj[name] = ["dtype": "F16", "shape": shape, "data_offsets": [start, payload.count]]
        }
        let hdrData = try JSONSerialization.data(withJSONObject: headerObj)
        var fileData = Data(count: 8 + hdrData.count + payload.count)
        var hdrLen = UInt64(hdrData.count).littleEndian
        withUnsafeBytes(of: &hdrLen) { (raw: UnsafeRawBufferPointer) in fileData.replaceSubrange(0..<8, with: raw) }
        fileData.replaceSubrange(8..<(8 + hdrData.count), with: hdrData)
        fileData.replaceSubrange((8 + hdrData.count)..<fileData.count, with: payload)
        try fileData.write(to: dir.appendingPathComponent("model.safetensors"))
    }

    private static func makeTempDir(prefix: String, cfgObj: [String: Any], tensors: [(String, [Int], [Float])]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfgData = try JSONSerialization.data(withJSONObject: cfgObj)
        try cfgData.write(to: dir.appendingPathComponent("config.json"))
        try writeSafetensors(dir: dir, tensors: tensors)
        return dir
    }

    private static func siglip2Dir(d: Int, heads: Int, mlp: Int, outD: Int, seed: UInt64) throws -> (URL, QWVisionConfig) {
        let patch = 4, merge = 2, numPos = 16, depth = 2
        let cfgObj: [String: Any] = [
            "model_type": "gemma4",
            "text_config": ["hidden_size": outD, "num_hidden_layers": 1, "num_attention_heads": 2, "vocab_size": 256],
            "vision_config": [
                "model_type": "siglip2_vision_model",
                "hidden_size": d, "num_attention_heads": heads, "num_hidden_layers": depth,
                "intermediate_size": mlp, "patch_size": patch, "spatial_merge_size": merge,
                "num_position_embeddings": numPos, "out_hidden_size": outD
            ],
            "image_token_id": 255999
        ]
        var rng = LCG(state: seed)
        let pc = 3 * patch * patch, merged = merge * merge * d
        var t: [(String, [Int], [Float])] = [
            ("vision_tower.embeddings.patch_embedding.weight", [d, pc], rng.nextF16Values(d * pc)),
            ("vision_tower.embeddings.patch_embedding.bias", [d], rng.nextF16Values(d, scale: 0.1)),
            ("vision_tower.embeddings.position_embedding.weight", [numPos, d], rng.nextF16Values(numPos * d)),
            ("vision_tower.post_layernorm.weight", [d], (0..<d).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
            ("vision_tower.post_layernorm.bias", [d], rng.nextF16Values(d, scale: 0.05)),
            ("vision_tower.merger.norm.weight", [merged], (0..<merged).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
            ("vision_tower.merger.norm.bias", [merged], rng.nextF16Values(merged, scale: 0.05)),
            ("vision_tower.merger.linear_fc1.weight", [d, merged], rng.nextF16Values(d * merged)),
            ("vision_tower.merger.linear_fc1.bias", [d], rng.nextF16Values(d, scale: 0.05)),
            ("vision_tower.merger.linear_fc2.weight", [outD, d], rng.nextF16Values(outD * d)),
            ("vision_tower.merger.linear_fc2.bias", [outD], rng.nextF16Values(outD, scale: 0.05)),
        ]
        for b in 0..<depth {
            let p = "vision_tower.encoder.layers.\(b)"
            t.append(contentsOf: [
                ("\(p).layer_norm1.weight", [d], (0..<d).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
                ("\(p).layer_norm1.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).self_attn.q_proj.weight", [d, d], rng.nextF16Values(d * d)),
                ("\(p).self_attn.q_proj.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).self_attn.k_proj.weight", [d, d], rng.nextF16Values(d * d)),
                ("\(p).self_attn.k_proj.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).self_attn.v_proj.weight", [d, d], rng.nextF16Values(d * d)),
                ("\(p).self_attn.v_proj.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).self_attn.out_proj.weight", [d, d], rng.nextF16Values(d * d)),
                ("\(p).self_attn.out_proj.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).layer_norm2.weight", [d], (0..<d).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
                ("\(p).layer_norm2.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).mlp.fc1.weight", [mlp, d], rng.nextF16Values(mlp * d)),
                ("\(p).mlp.fc1.bias", [mlp], rng.nextF16Values(mlp, scale: 0.05)),
                ("\(p).mlp.fc2.weight", [d, mlp], rng.nextF16Values(d * mlp)),
                ("\(p).mlp.fc2.bias", [d], rng.nextF16Values(d, scale: 0.05)),
            ])
        }
        let dir = try makeTempDir(prefix: "qwg-siglip2", cfgObj: cfgObj, tensors: t)
        return (dir, try QWVisionCheckpoint(dir: dir.path).config)
    }

    private static func inkling2Dir(d: Int, heads: Int, mlp: Int, outD: Int, seed: UInt64) throws -> (URL, QWVisionConfig) {
        let patch = 4, merge = 2, numPos = 16, depth = 2
        let merged = merge * merge * d, projH = d * 2
        let cfgObj: [String: Any] = [
            "model_type": "inkling2",
            "text_config": ["hidden_size": outD, "num_hidden_layers": 1, "num_attention_heads": 2, "vocab_size": 256],
            "vision_config": [
                "hidden_size": d, "num_attention_heads": heads, "num_hidden_layers": depth,
                "intermediate_size": mlp, "native_patch_size": patch, "spatial_merge_size": merge,
                "num_patches": numPos, "projector_hidden_dim": projH
            ],
            "image_token_id": 250001
        ]
        var rng = LCG(state: seed)
        let pc = 3 * patch * patch
        var t: [(String, [Int], [Float])] = [
            ("vision_tower.vision_model.embeddings.patch_embedding.weight", [d, pc], rng.nextF16Values(d * pc)),
            ("vision_tower.vision_model.embeddings.position_embedding", [numPos, d], rng.nextF16Values(numPos * d)),
            ("vision_tower.vision_model.embeddings.class_embedding", [d], rng.nextF16Values(d)),
            ("vision_tower.vision_model.embeddings.cls_position_embedding", [d], rng.nextF16Values(d)),
            ("vision_tower.vision_model.pre_layernorm.weight", [d], (0..<d).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
            ("vision_tower.vision_model.pre_layernorm.bias", [d], rng.nextF16Values(d, scale: 0.05)),
            ("vision_tower.vision_model.proj_in.weight", [projH, merged], rng.nextF16Values(projH * merged)),
            ("vision_tower.vision_model.proj_in.bias", [projH], rng.nextF16Values(projH, scale: 0.05)),
            ("vision_tower.vision_model.proj_out.weight", [outD, projH], rng.nextF16Values(outD * projH)),
            ("vision_tower.vision_model.proj_out.bias", [outD], rng.nextF16Values(outD, scale: 0.05)),
        ]
        for b in 0..<depth {
            let p = "vision_tower.vision_model.layers.\(b)"
            t.append(contentsOf: [
                ("\(p).layernorm_before.weight", [d], (0..<d).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
                ("\(p).layernorm_before.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).layernorm_after.weight", [d], (0..<d).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
                ("\(p).layernorm_after.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).lambda_1", [d], (0..<d).map { _ in Float(Float16(0.5 + 0.1 * rng.nextUniform())) }),
                ("\(p).lambda_2", [d], (0..<d).map { _ in Float(Float16(0.5 + 0.1 * rng.nextUniform())) }),
                ("\(p).self_attn.q_proj.weight", [d, d], rng.nextF16Values(d * d)),
                ("\(p).self_attn.q_proj.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).self_attn.k_proj.weight", [d, d], rng.nextF16Values(d * d)),
                ("\(p).self_attn.k_proj.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).self_attn.v_proj.weight", [d, d], rng.nextF16Values(d * d)),
                ("\(p).self_attn.v_proj.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).self_attn.out_proj.weight", [d, d], rng.nextF16Values(d * d)),
                ("\(p).self_attn.out_proj.bias", [d], rng.nextF16Values(d, scale: 0.05)),
                ("\(p).mlp.fc1.weight", [mlp, d], rng.nextF16Values(mlp * d)),
                ("\(p).mlp.fc1.bias", [mlp], rng.nextF16Values(mlp, scale: 0.05)),
                ("\(p).mlp.fc2.weight", [d, mlp], rng.nextF16Values(d * mlp)),
                ("\(p).mlp.fc2.bias", [d], rng.nextF16Values(d, scale: 0.05)),
            ])
        }
        let dir = try makeTempDir(prefix: "qwg-ink2", cfgObj: cfgObj, tensors: t)
        return (dir, try QWVisionCheckpoint(dir: dir.path).config)
    }

    private static func lfm3Dir(d: Int, heads: Int, kvHeads: Int, mlp: Int, outD: Int, seed: UInt64) throws -> (URL, QWVisionConfig) {
        let patch = 4, merge = 2, hd = d / heads, kvDim = kvHeads * hd, kSize = 3
        let merged = merge * merge * d, projMid = d
        let cfgObj: [String: Any] = [
            "model_type": "lfm3_vl",
            "text_config": [
                "hidden_size": outD,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "intermediate_size": max(64, mlp),
                "layer_types": ["full_attention"],
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 2048,
                "vocab_size": 256,
                "eos_token_id": 0
            ],
            "vision_config": [
                "model_type": "lfm3_vl_vision",
                "hidden_size": d,
                "num_attention_heads": heads,
                "num_key_value_heads": kvHeads,
                "num_hidden_layers": 2,
                "intermediate_size": mlp,
                "patch_size": patch,
                "spatial_merge_size": merge,
                "out_hidden_size": outD,
                "layer_types": ["conv", "full_attention"],
                "conv_kernel_size": kSize
            ],
            "image_token_id": 250002
        ]
        var rng = LCG(state: seed)
        let pc = 3 * patch * patch
        let t: [(String, [Int], [Float])] = [
            ("vision_tower.patchifier.weight", [d, pc], rng.nextF16Values(d * pc)),
            ("vision_tower.patchifier.bias", [d], rng.nextF16Values(d, scale: 0.05)),
            ("vision_tower.embedding_norm.weight", [d], (0..<d).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
            ("vision_tower.blocks.0.operator_norm.weight", [d], (0..<d).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
            ("vision_tower.blocks.0.conv.in_proj.weight", [3 * d, d], rng.nextF16Values(3 * d * d)),
            ("vision_tower.blocks.0.conv.in_proj.bias", [3 * d], rng.nextF16Values(3 * d, scale: 0.05)),
            ("vision_tower.blocks.0.conv.spatial_conv.weight", [d, kSize, kSize], rng.nextF16Values(d * kSize * kSize)),
            ("vision_tower.blocks.0.conv.spatial_conv.bias", [d], rng.nextF16Values(d, scale: 0.05)),
            ("vision_tower.blocks.0.conv.out_proj.weight", [d, d], rng.nextF16Values(d * d)),
            ("vision_tower.blocks.0.ffn_norm.weight", [d], (0..<d).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
            ("vision_tower.blocks.0.feed_forward.w1.weight", [mlp, d], rng.nextF16Values(mlp * d)),
            ("vision_tower.blocks.0.feed_forward.w2.weight", [d, mlp], rng.nextF16Values(d * mlp)),
            ("vision_tower.blocks.0.feed_forward.w3.weight", [mlp, d], rng.nextF16Values(mlp * d)),
            ("vision_tower.blocks.1.norm1.weight", [d], (0..<d).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
            ("vision_tower.blocks.1.norm1.bias", [d], rng.nextF16Values(d, scale: 0.05)),
            ("vision_tower.blocks.1.self_attn.q_proj.weight", [d, d], rng.nextF16Values(d * d)),
            ("vision_tower.blocks.1.self_attn.k_proj.weight", [kvDim, d], rng.nextF16Values(kvDim * d)),
            ("vision_tower.blocks.1.self_attn.v_proj.weight", [kvDim, d], rng.nextF16Values(kvDim * d)),
            ("vision_tower.blocks.1.self_attn.out_proj.weight", [d, d], rng.nextF16Values(d * d)),
            ("vision_tower.blocks.1.self_attn.q_layernorm.weight", [hd], (0..<hd).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
            ("vision_tower.blocks.1.self_attn.k_layernorm.weight", [hd], (0..<hd).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
            ("vision_tower.blocks.1.norm2.weight", [d], (0..<d).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
            ("vision_tower.blocks.1.mlp.fc1.weight", [mlp, d], rng.nextF16Values(mlp * d)),
            ("vision_tower.blocks.1.mlp.fc1.bias", [mlp], rng.nextF16Values(mlp, scale: 0.05)),
            ("vision_tower.blocks.1.mlp.fc2.weight", [d, mlp], rng.nextF16Values(d * mlp)),
            ("vision_tower.blocks.1.mlp.fc2.bias", [d], rng.nextF16Values(d, scale: 0.05)),
            ("vision_tower.merger.norm.weight", [merged], (0..<merged).map { _ in Float(Float16(1.0 + 0.1 * rng.nextUniform())) }),
            ("vision_tower.merger.norm.bias", [merged], rng.nextF16Values(merged, scale: 0.05)),
            ("vision_tower.merger.linear_fc1.weight", [projMid, merged], rng.nextF16Values(projMid * merged)),
            ("vision_tower.merger.linear_fc1.bias", [projMid], rng.nextF16Values(projMid, scale: 0.05)),
            ("vision_tower.merger.linear_fc2.weight", [outD, projMid], rng.nextF16Values(outD * projMid)),
            ("vision_tower.merger.linear_fc2.bias", [outD], rng.nextF16Values(outD, scale: 0.05)),
        ]
        let dir = try makeTempDir(prefix: "qwg-lfm3", cfgObj: cfgObj, tensors: t)
        return (dir, try QWVisionCheckpoint(dir: dir.path).config)
    }

    private func assertParity(dir: URL, cfg: QWVisionConfig, t: Int, h: Int, w: Int, seed: UInt64) throws {
        let spec = QWMMSpec(visionConfig: cfg)
        let grid = try QWVisionGrid(t: t, h: h, w: w, spec: spec)
        var rng = LCG(state: seed)
        let patches = rng.nextF16Values(grid.patches * cfg.patchChannels, scale: 0.4)
        let metal = try QWVisionMetalBackend(checkpoint: try QWVisionCheckpoint(dir: dir.path))
        let expected: [Float]
        switch cfg.architecture {
        case .siglip2:
            expected = QWSigLIP2VisionRef(weights: try QWSigLIP2VisionWeights(checkpoint: try QWVisionCheckpoint(dir: dir.path)))
                .encode(patches: patches, plan: grid.plan, bins: grid.interpBins)
        case .inkling2:
            expected = QWInkling2VisionRef(weights: try QWInkling2VisionWeights(checkpoint: try QWVisionCheckpoint(dir: dir.path)))
                .encode(patches: patches, plan: grid.plan, bins: grid.interpBins, posIds: grid.ropePositions)
        case .lfm3VL:
            expected = QWLFM3VisionRef(weights: try QWLFM3VisionWeights(checkpoint: try QWVisionCheckpoint(dir: dir.path)))
                .encode(patches: patches, plan: grid.plan, posIds: grid.ropePositions)
        case .qwen3VL:
            expected = QWVisionRef(weights: try QWVisionWeights(checkpoint: try QWVisionCheckpoint(dir: dir.path)))
                .encode(patches: patches, plan: grid.plan, bins: grid.interpBins, posIds: grid.ropePositions)
        case .pixtral:
            expected = QWPixtralVisionRef(weights: try QWPixtralVisionWeights(checkpoint: try QWVisionCheckpoint(dir: dir.path)))
                .encode(patches: patches, plan: grid.plan, posIds: grid.ropePositions)
        }
        let actual = try metal.encodeSync(patches: patches, grid: grid.plan, bins: grid.interpBins, posIds: grid.ropePositions)
        XCTAssertEqual(actual.count, expected.count)
        let stats = Self.errorStats(actual, expected)
        XCTAssertLessThan(stats.maxAbs, 5e-3, "\(cfg.architecture) maxAbs=\(stats.maxAbs)")
        XCTAssertGreaterThan(stats.cosSim, 0.9999, "\(cfg.architecture) cosSim=\(stats.cosSim)")
    }

    func testAllVisionTowersMetalVsCPUParity() throws {
        _ = try Self.skipUnlessMetalAvailable()
        let prev = ProcessInfo.processInfo.environment["QWG_VISION_CPU"]
        defer { if let prev { setenv("QWG_VISION_CPU", prev, 1) } else { unsetenv("QWG_VISION_CPU") } }
        unsetenv("QWG_VISION_CPU")

        let (sDir, sCfg) = try Self.siglip2Dir(d: 128, heads: 2, mlp: 256, outD: 96, seed: 101)
        defer { try? FileManager.default.removeItem(at: sDir) }
        try assertParity(dir: sDir, cfg: sCfg, t: 1, h: 6, w: 6, seed: 201)

        let (iDir, iCfg) = try Self.inkling2Dir(d: 144, heads: 2, mlp: 288, outD: 96, seed: 102)
        defer { try? FileManager.default.removeItem(at: iDir) }
        try assertParity(dir: iDir, cfg: iCfg, t: 1, h: 6, w: 6, seed: 202)

        let (lDir, lCfg) = try Self.lfm3Dir(d: 128, heads: 4, kvHeads: 2, mlp: 256, outD: 128, seed: 103)
        defer { try? FileManager.default.removeItem(at: lDir) }
        try assertParity(dir: lDir, cfg: lCfg, t: 2, h: 4, w: 6, seed: 203)
    }

    func testVisionFlashAttnGQAAndNAXParity() throws {
        let (dev, lib) = try Self.skipUnlessMetalAvailable()
        let queue = try XCTUnwrap(dev.makeCommandQueue())
        let cuSeqlens: [Int32] = [0, 17, 73]
        let nPatch = Int(cuSeqlens.last!)
        let heads = 4
        let isNax = QWDeviceCaps.current?.isMetal4TensorCapable == true
        var variants: [(String, Bool?)] = [("qwg_vis_flash_attn_gqa_f16", false), ("qwg_vis_flash_attn_gqa_f16", true)]
        if isNax { variants.append(("qwg_vis_flash_attn_nax_f16", nil)) }

        for (kName, lowGpr) in variants {
            let fn: any MTLFunction
            if let lowGpr {
                let fc = MTLFunctionConstantValues()
                var flag = lowGpr
                fc.setConstantValue(&flag, type: .bool, index: 241)
                fn = try lib.makeFunction(name: kName, constantValues: fc)
            } else {
                fn = try XCTUnwrap(lib.makeFunction(name: kName))
            }
            let pso = try dev.makeComputePipelineState(function: fn)
            for (kvHeads, headDim) in [(1, 64), (2, 72), (4, 128)] {
                let qDim = heads * headDim, kvDim = kvHeads * headDim, qkvStride = qDim + 2 * kvDim
                var rng = LCG(state: UInt64(kvHeads * 31 + headDim))
                let qkv = rng.nextF16Values(nPatch * qkvStride, scale: 0.4)
                let scale = Float(1.0 / Double(headDim).squareRoot())
                var cpuOut = [Float](repeating: 0, count: nPatch * qDim)
                let ratio = heads / kvHeads
                for seg in 0..<(cuSeqlens.count - 1) {
                    let lo = Int(cuSeqlens[seg]), hi = Int(cuSeqlens[seg + 1])
                    for h in 0..<heads {
                        let kvh = h / ratio
                        for qi in lo..<hi {
                            var sc = (lo..<hi).map { ki -> Float in
                                var d: Float = 0
                                for i in 0..<headDim { d += qkv[qi * qkvStride + h * headDim + i] * qkv[ki * qkvStride + qDim + kvh * headDim + i] }
                                return d * scale
                            }
                            let mx = sc.max() ?? 0
                            sc = sc.map { exp($0 - mx) }
                            let inv = 1.0 / max(1e-12, sc.reduce(0, +))
                            for i in 0..<headDim {
                                var acc: Float = 0
                                for (idx, ki) in (lo..<hi).enumerated() {
                                    acc += sc[idx] * inv * qkv[ki * qkvStride + qDim + kvDim + kvh * headDim + i]
                                }
                                cpuOut[qi * qDim + h * headDim + i] = acc
                            }
                        }
                    }
                }
                let qkvBuf = try XCTUnwrap(dev.makeBuffer(length: qkv.count * 2, options: .storageModeShared))
                let qPtr = qkvBuf.contents().assumingMemoryBound(to: Float16.self)
                for i in 0..<qkv.count { qPtr[i] = Float16(qkv[i]) }
                let outBuf = try XCTUnwrap(dev.makeBuffer(length: nPatch * qDim * 2, options: .storageModeShared))
                let cuBuf = try XCTUnwrap(dev.makeBuffer(length: cuSeqlens.count * 4, options: .storageModeShared))
                cuBuf.contents().copyMemory(from: cuSeqlens, byteCount: cuSeqlens.count * 4)

                let cb = try XCTUnwrap(queue.makeCommandBuffer())
                let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
                enc.setComputePipelineState(pso)
                enc.setBuffer(qkvBuf, offset: 0, index: 0)
                enc.setBuffer(outBuf, offset: 0, index: 1)
                enc.setBuffer(cuBuf, offset: 0, index: 2)
                var u3 = UInt32(cuSeqlens.count - 1), u4 = UInt32(heads), u5 = UInt32(kvHeads), u6 = UInt32(headDim), f7 = scale
                enc.setBytes(&u3, length: 4, index: 3); enc.setBytes(&u4, length: 4, index: 4)
                enc.setBytes(&u5, length: 4, index: 5); enc.setBytes(&u6, length: 4, index: 6)
                enc.setBytes(&f7, length: 4, index: 7)
                let bm = kName.contains("nax") ? 64 : 32
                enc.dispatchThreadgroups(MTLSize(width: (56 + bm - 1) / bm, height: heads, depth: cuSeqlens.count - 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let oPtr = outBuf.contents().assumingMemoryBound(to: Float16.self)
                let gpuOut = (0..<(nPatch * qDim)).map { Float(oPtr[$0]) }
                let stats = Self.errorStats(gpuOut, cpuOut)
                XCTAssertLessThan(stats.maxAbs, 5e-3, "\(kName) kv=\(kvHeads) hd=\(headDim)")
                XCTAssertGreaterThan(stats.cosSim, 0.9999, "\(kName) kv=\(kvHeads) hd=\(headDim)")
            }
        }
    }

    func testOnDemandBackendMetalDefaultAndResidencyAcrossTowers() throws {
        _ = try Self.skipUnlessMetalAvailable()
        let prev = ProcessInfo.processInfo.environment["QWG_VISION_CPU"]
        defer { if let prev { setenv("QWG_VISION_CPU", prev, 1) } else { unsetenv("QWG_VISION_CPU") } }

        let (lDir, lCfg) = try Self.lfm3Dir(d: 128, heads: 4, kvHeads: 2, mlp: 256, outD: 64, seed: 303)
        defer { try? FileManager.default.removeItem(at: lDir) }
        let grid = try QWVisionGrid(t: 1, h: 4, w: 4, spec: QWMMSpec(visionConfig: lCfg))
        var rng = LCG(state: 404)
        let patches = rng.nextF16Values(grid.patches * lCfg.patchChannels, scale: 0.3)

        unsetenv("QWG_VISION_CPU")
        let metalBackend = try QWVisionOnDemandBackend(modelPath: lDir.path, keepResident: false, allowOnDemand: true)
        XCTAssertEqual(metalBackend.residentBytes, 0)
        try metalBackend.prepareForPrompt(hasImages: true)
        XCTAssertGreaterThan(metalBackend.residentBytes, 0)
        let metalOut = try metalBackend.encodeSync(patches: patches, grid: grid.plan, bins: grid.interpBins, posIds: grid.ropePositions)
        try metalBackend.prepareForPrompt(hasImages: false)
        XCTAssertEqual(metalBackend.residentBytes, 0)

        setenv("QWG_VISION_CPU", "1", 1)
        let cpuBackend = try QWVisionOnDemandBackend(modelPath: lDir.path, keepResident: true, allowOnDemand: true)
        let cpuOut = try cpuBackend.encodeSync(patches: patches, grid: grid.plan, bins: grid.interpBins, posIds: grid.ropePositions)
        let stats = Self.errorStats(metalOut, cpuOut)
        XCTAssertLessThan(stats.maxAbs, 5e-3)
        XCTAssertGreaterThan(stats.cosSim, 0.9999)
    }
}
