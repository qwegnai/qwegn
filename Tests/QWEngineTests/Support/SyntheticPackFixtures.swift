// SyntheticPackFixtures.swift — Shared QWP1/HQ4/NextN synthetic pack builders for QWEngineTests.
import CryptoKit
import Foundation
import QWCore

enum SyntheticPackFixtures {
    enum PlaneSpec {
        case bf16(shape: [Int], values: [Float])
        case f32(shape: [Int], values: [Float])
        case hq4(shape: [Int]? = nil, n: Int, k: Int, seed: UInt32, scale: Float,
                 isAQ4: Bool = false, experts: Int? = nil, eHq4: Int? = nil)
    }

    static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func detVec(_ count: Int, seedInit: UInt32, amp: Float, offset: Float = 0) -> [Float] {
        var s = seedInit
        return (0..<count).map { _ in
            s = s &* 1664525 &+ 1013904223
            let u = Float(Int32(bitPattern: s)) / Float(Int32.max)
            return offset + u * amp
        }
    }

    static func padTo(_ data: inout Data, align: Int) {
        let rem = data.count % align
        if rem != 0 { data.append(Data(repeating: 0, count: align - rem)) }
    }

    static func bf16Bits(_ v: Float) -> UInt16 {
        var bits = v.bitPattern
        if (bits & 0x7F80_0000) == 0x7F80_0000 { return UInt16(truncatingIfNeeded: bits >> 16) }
        bits = bits &+ 0x7FFF &+ ((bits >> 16) & 1)
        return UInt16(truncatingIfNeeded: bits >> 16)
    }

    static func makeIncumbentHQ4Data(
        n: Int, k: Int, seedInit: UInt32, scale: Float,
        isAQ4: Bool = false, scaleStep: Float = 0.125, byteShift: UInt32 = 16
    ) -> Data {
        let groups = k / 32
        let gBytes = 20
        var seed = seedInit
        var out = Data(count: n * groups * gBytes)
        out.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for r in 0..<n {
                for g in 0..<groups {
                    let base = (r * groups + g) * gBytes
                    let scVal = Float(Float16(scale * (1.0 + scaleStep * Float((r + g) % 5))))
                    let sc = Float16(scVal).bitPattern
                    let bi = Float16((isAQ4 ? -7.5 : -1031.5) * scVal).bitPattern
                    ptr[base] = UInt8(sc & 0xFF)
                    ptr[base + 1] = UInt8(sc >> 8)
                    ptr[base + 2] = UInt8(bi & 0xFF)
                    ptr[base + 3] = UInt8(bi >> 8)
                    for b in 0..<16 {
                        seed = seed &* 1664525 &+ 1013904223
                        ptr[base + 4 + b] = UInt8((seed >> byteShift) & 0xFF)
                    }
                }
            }
        }
        return out
    }

    static func writeAssets(at rootDir: URL, configJSON: Data) throws -> Data {
        let assetsDir = rootDir.appendingPathComponent("assets")
        try FileManager.default.createDirectory(at: assetsDir, withIntermediateDirectories: true)
        let cfgURL = assetsDir.appendingPathComponent("config.json")
        let tokURL = assetsDir.appendingPathComponent("tokenizer.json")
        let tplURL = assetsDir.appendingPathComponent("chat_template.jinja")
        try configJSON.write(to: cfgURL)
        try Data("{\"version\":\"1.0\"}".utf8).write(to: tokURL)
        try Data("bos".utf8).write(to: tplURL)
        var manifest: [String: [String: Any]] = [:]
        for u in [cfgURL, tokURL, tplURL] {
            let d = try Data(contentsOf: u)
            manifest[u.lastPathComponent] = ["sha256": sha256Hex(d), "bytes": d.count]
        }
        let mfData = try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
        try mfData.write(to: assetsDir.appendingPathComponent("manifest.json"))
        return mfData
    }

    static func writeQWP1(
        at rootDir: URL,
        fileName: String = "model.qwp",
        version: Int? = nil,
        provenance: [String: Any],
        planes: [(String, PlaneSpec)],
        scaleStep: Float = 0.125,
        byteShift: UInt32 = 16,
        padAfterPlane: Bool = true
    ) throws {
        var file = Data("QWP1".utf8) + Data(repeating: 0, count: 8)
        var entries: [String: [String: Any]] = [:]
        padTo(&file, align: 256)
        for (name, spec) in planes {
            switch spec {
            case .bf16(let shape, let vals):
                padTo(&file, align: 256)
                let off = file.count
                var raw = Data(capacity: vals.count * 2)
                for val in vals {
                    var le = bf16Bits(val).littleEndian
                    withUnsafeBytes(of: &le) { (buf: UnsafeRawBufferPointer) in raw.append(contentsOf: buf) }
                }
                file.append(raw)
                if padAfterPlane { padTo(&file, align: 256) }
                entries[name] = ["shape": shape, "kind": "bf16", "raw_off": off]
            case .f32(let shape, let vals):
                padTo(&file, align: 256)
                let off = file.count
                var raw = Data(capacity: vals.count * 4)
                for val in vals {
                    var le = val.bitPattern.littleEndian
                    withUnsafeBytes(of: &le) { (buf: UnsafeRawBufferPointer) in raw.append(contentsOf: buf) }
                }
                file.append(raw)
                if padAfterPlane { padTo(&file, align: 256) }
                entries[name] = ["shape": shape, "kind": "f32", "raw_off": off]
            case .hq4(let shape, let n, let k, let seed, let scale, let isAQ4, let experts, let eHq4):
                padTo(&file, align: 16_384)
                let off = file.count
                file.append(makeIncumbentHQ4Data(
                    n: n, k: k, seedInit: seed, scale: scale,
                    isAQ4: isAQ4, scaleStep: scaleStep, byteShift: byteShift
                ))
                if padAfterPlane { padTo(&file, align: 16_384) }
                var meta: [String: Any] = ["shape": shape ?? [n, k], "hq4_off": off]
                if isAQ4 { meta["hq"] = ["bits": 4, "group": 32] }
                if let experts { meta["experts"] = experts }
                if let eHq4 { meta["e_hq4"] = eHq4 }
                entries[name] = meta
            }
        }
        var headerObj: [String: Any] = ["provenance": provenance, "tensors": entries]
        if let version { headerObj["version"] = version }
        let hdrData = try JSONSerialization.data(withJSONObject: headerObj, options: [.sortedKeys])
        var hdrLen = UInt64(hdrData.count).littleEndian
        withUnsafeBytes(of: &hdrLen) { (buf: UnsafeRawBufferPointer) in file.replaceSubrange(4..<12, with: buf) }
        file.append(hdrData)
        try file.write(to: rootDir.appendingPathComponent(fileName))
    }

    static func buildSyntheticNextNPack(
        at rootDir: URL,
        maxPos: Int = 2048,
        includeMTP: Bool = true,
        sourceTag: String = "synthetic-nextn"
    ) throws {
        let h = 256, v = 256, inter = 256, qHeads = 4, kvHeads = 2, headDim = 64
        let cfgJSON = """
        {
          "architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5",
          "vocab_size": \(v), "hidden_size": \(h), "intermediate_size": \(inter),
          "num_hidden_layers": 1, "mtp_num_hidden_layers": \(includeMTP ? 1 : 0),
          "num_attention_heads": \(qHeads), "num_key_value_heads": \(kvHeads), "head_dim": \(headDim),
          "max_position_embeddings": \(maxPos), "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
          "partial_rotary_factor": 1.0, "layer_types": ["full_attention"],
          "tie_word_embeddings": false, "bos_token_id": 1, "eos_token_id": 2
        }
        """.data(using: .utf8)!
        let descriptor = try QWModelDescriptor.decode(configJSON: cfgJSON)
        let g = QWModelGeometry(descriptor: descriptor)
        let mfData = try writeAssets(at: rootDir, configJSON: cfgJSON)
        var planes: [(String, PlaneSpec)] = [
            ("model.embed_tokens.weight", .bf16(shape: [v, h], values: detVec(v * h, seedInit: 11, amp: 0.25))),
            ("model.norm.weight", .bf16(shape: [h], values: detVec(h, seedInit: 12, amp: 0.05, offset: 1.0))),
            ("lm_head.weight", .hq4(n: v, k: h, seed: 13, scale: 0.02)),
        ]
        func appendBlk(_ blk: String, seedBase: UInt32) {
            planes.append((blk + "input_layernorm.weight", .bf16(shape: [h], values: detVec(h, seedInit: seedBase, amp: 0.05, offset: 1.0))))
            planes.append((blk + "post_attention_layernorm.weight", .bf16(shape: [h], values: detVec(h, seedInit: seedBase + 1, amp: 0.05, offset: 1.0))))
            planes.append((blk + "self_attn.q_proj.weight", .hq4(n: g.qProjOut, k: h, seed: seedBase + 2, scale: 0.008)))
            planes.append((blk + "self_attn.k_proj.weight", .hq4(n: g.kvHeads * g.headDim, k: h, seed: seedBase + 3, scale: 0.008)))
            planes.append((blk + "self_attn.v_proj.weight", .hq4(n: g.kvHeads * g.headDim, k: h, seed: seedBase + 4, scale: 0.008)))
            planes.append((blk + "self_attn.o_proj.weight", .hq4(n: h, k: g.qHeads * g.headDim, seed: seedBase + 5, scale: 0.008)))
            planes.append((blk + "self_attn.q_norm.weight", .bf16(shape: [headDim], values: [Float](repeating: 1.0, count: headDim))))
            planes.append((blk + "self_attn.k_norm.weight", .bf16(shape: [headDim], values: [Float](repeating: 1.0, count: headDim))))
            planes.append((blk + "mlp.gate_proj.weight", .hq4(n: inter, k: h, seed: seedBase + 6, scale: 0.008)))
            planes.append((blk + "mlp.up_proj.weight", .hq4(n: inter, k: h, seed: seedBase + 7, scale: 0.008)))
            planes.append((blk + "mlp.down_proj.weight", .hq4(n: h, k: inter, seed: seedBase + 8, scale: 0.008)))
        }
        appendBlk("model.layers.0.", seedBase: 100)
        if includeMTP {
            planes.append(("mtp.pre_fc_norm_embedding.weight", .bf16(shape: [h], values: [Float](repeating: 1.0, count: h))))
            planes.append(("mtp.pre_fc_norm_hidden.weight", .bf16(shape: [h], values: [Float](repeating: 1.0, count: h))))
            planes.append(("mtp.fc.weight", .hq4(n: h, k: 2 * h, seed: 200, scale: 0.006)))
            planes.append(("mtp.norm.weight", .bf16(shape: [h], values: [Float](repeating: 1.0, count: h))))
            appendBlk("mtp.layers.0.", seedBase: 300)
        }
        let provenance: [String: Any] = [
            "model_id": "qwen3_5",
            "geometry_digest": descriptor.geometryDigestV2Hex,
            "source": sourceTag,
            "sha256_source": "synthetic",
            "quant_recorded": "q4g",
            "assets_dir": "assets",
            "assets_manifest_sha256": sha256Hex(mfData),
        ]
        try writeQWP1(at: rootDir, provenance: provenance, planes: planes)
    }
}
