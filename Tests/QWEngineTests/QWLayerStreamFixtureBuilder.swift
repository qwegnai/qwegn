// QWLayerStreamFixtureBuilder.swift — Synthetic multi-shard HF/MLX8 checkpoint & shard builders
// plus an exact Float64 CPU reference transformer for layer-major tap & top-K parity tests.
import Foundation
import QWCore
import QWQuant

enum QWLayerStreamFixture {
    struct TensorSpec {
        let name: String
        let dtype: QWSafeTensorsDType
        let shape: [Int]
        let bytes: Data
    }

    struct StandardLayerWeights {
        let ln1: [Float], ln2: [Float]
        let gatedInUp: [Float]?, gatedInDown: [Float]?
        let gatedPostSelfW: [Float]?, gatedPostSelfUp: [Float]?, gatedPostSelfDown: [Float]?
        let gatedPostAttnUp: [Float]?, gatedPostAttnDown: [Float]?
        let gatedPostFFNW: [Float]?, gatedPostFFNUp: [Float]?, gatedPostFFNDown: [Float]?
        let qW: [Float], kW: [Float], vW: [Float], oW: [Float]
        let routerW: [Float]
        let gateW: [[Float]], upW: [[Float]], downW: [[Float]]
    }

    struct StandardRefModel {
        let hidden: Int, vocab: Int, qHeads: Int, kvHeads: Int, headDim: Int
        let numLayers: Int, numExperts: Int, topK: Int, moeInter: Int
        let rmsEps: Double, ropeTheta: Double
        let useGatedSandwich: Bool, gatingWeight: Double, gatedRank: Int
        let preSiluLimit: Double?
        let embed: [Float]
        let layers: [StandardLayerWeights]
        let finalNormW: [Float], finalGateUp: [Float]?, finalGateDown: [Float]?
        let lmHead: [Float]
    }

    enum LinearQuantMode {
        case bf16
        case fp8B128
        case mxfp8G32
        case mlx8G64
    }

    static func detFloats(_ count: Int, seed: UInt64, scale: Float, bias: Float = 0) -> [Float] {
        var s = seed == 0 ? 1 : seed
        return (0..<count).map { _ in
            s = s &* 6364136223846793005 &+ 1442695040888963407
            let u = Float(Int64(bitPattern: s >> 33) % 2001 - 1000) / 1000.0
            return bias + u * scale
        }
    }

    static func bf16Round(_ v: Float) -> Float {
        Float(bitPattern: UInt32(QWBF16.fromFloatRNE(v)) << 16)
    }

    static func bf16Data(_ floats: [Float]) -> Data {
        floats.map(QWBF16.fromFloatRNE).withUnsafeBytes { (raw: UnsafeRawBufferPointer) in Data(raw) }
    }

    static func f32Data(_ floats: [Float]) -> Data {
        floats.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in Data(raw) }
    }

    static func writeShard(at url: URL, tensors: [TensorSpec]) throws {
        let w = try QWSafeTensorsWriter(
            url: url,
            tensors: tensors.map { .init(name: $0.name, dtype: $0.dtype, shape: $0.shape) }
        )
        for t in tensors {
            try t.bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                try w.append(tensor: t.name, bytes: raw)
            }
        }
        try w.finish()
    }

    static func writeIndex(in dir: URL, weightMap: [String: String]) throws {
        let obj: [String: Any] = ["metadata": ["total_size": 0], "weight_map": weightMap]
        try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
            .write(to: dir.appendingPathComponent("model.safetensors.index.json"))
    }

    static func writeJSON(_ obj: [String: Any], to url: URL) throws {
        try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys, .prettyPrinted])
            .write(to: url)
    }

    static func writeTokenizer(in dir: URL, vocab: Int) throws {
        let tok: [String: Any] = ["version": "1.0", "model": ["type": "BPE", "vocab": ["<pad>": 0, "<eos>": 1]]]
        try writeJSON(tok, to: dir.appendingPathComponent("tokenizer.json"))
        let tcfg: [String: Any] = [
            "bos_token": "<s>", "eos_token": "</s>", "vocab_size": vocab,
            "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
        ]
        try writeJSON(tcfg, to: dir.appendingPathComponent("tokenizer_config.json"))
    }

    static func encodeFP8B128(
        name: String, n: Int, k: Int, seed: UInt64, scaleAmp: Float
    ) -> (specs: [TensorSpec], exactFloats: [Float]) {
        let codes: [UInt8] = [0x30, 0x38, 0x3C, 0x40, 0xB0, 0xB8, 0xBC, 0xC0]
        let vals: [Float] = [0.5, 1.0, 1.5, 2.0, -0.5, -1.0, -1.5, -2.0]
        let bN = 128, bK = 128
        let sRows = (n + bN - 1) / bN, sCols = (k + bK - 1) / bK
        let scales = (0..<(sRows * sCols)).map { i -> Float in
            scaleAmp * (0.75 + 0.25 * Float((i + Int(seed & 3)) % 4))
        }
        var raw = [UInt8](repeating: 0, count: n * k)
        var exact = [Float](repeating: 0, count: n * k)
        var s = seed == 0 ? 7 : seed
        for r in 0..<n {
            for c in 0..<k {
                s = s &* 6364136223846793005 &+ 1442695040888963407
                let idx = Int((s >> 33) & 7)
                raw[r * k + c] = codes[idx]
                let sc = scales[(r / bN) * sCols + (c / bK)]
                exact[r * k + c] = bf16Round(vals[idx] * sc)
            }
        }
        let specs = [
            TensorSpec(name: name, dtype: .f8E4M3, shape: [n, k], bytes: Data(raw)),
            TensorSpec(name: "\(name)_scale_inv", dtype: .f32, shape: [sRows, sCols], bytes: f32Data(scales)),
        ]
        return (specs, exact)
    }

    static func encodeMXFP8G32(
        name: String, n: Int, k: Int, seed: UInt64, expByte: UInt8 = 122
    ) -> (specs: [TensorSpec], exactFloats: [Float]) {
        precondition(k % 32 == 0)
        let codes: [UInt8] = [0x30, 0x38, 0x3C, 0x40, 0xB0, 0xB8, 0xBC, 0xC0]
        let vals: [Float] = [0.5, 1.0, 1.5, 2.0, -0.5, -1.0, -1.5, -2.0]
        let groups = k / 32
        var raw = [UInt8](repeating: 0, count: n * k)
        var scBytes = [UInt8](repeating: expByte, count: n * groups)
        var exact = [Float](repeating: 0, count: n * k)
        var s = seed == 0 ? 11 : seed
        for r in 0..<n {
            for g in 0..<groups {
                let eb = UInt8(Int(expByte) + ((r + g) % 2))
                scBytes[r * groups + g] = eb
                let sc = Float(pow(2.0, Double(Int(eb) - 127)))
                for j in 0..<32 {
                    s = s &* 6364136223846793005 &+ 1442695040888963407
                    let idx = Int((s >> 33) & 7)
                    raw[r * k + g * 32 + j] = codes[idx]
                    exact[r * k + g * 32 + j] = bf16Round(vals[idx] * sc)
                }
            }
        }
        let stem = name.hasSuffix(".weight") ? String(name.dropLast(".weight".count)) : name
        let specs = [
            TensorSpec(name: name, dtype: .f8E4M3, shape: [n, k], bytes: Data(raw)),
            TensorSpec(name: "\(stem).weight_scale", dtype: .u8, shape: [n, groups], bytes: Data(scBytes)),
        ]
        return (specs, exact)
    }

    static func encodeMXFP4G32Bytes(
        rows: Int, k: Int, seed: UInt64, expByte: UInt8 = 123
    ) -> (weights: Data, scales: Data) {
        precondition(k % 32 == 0)
        var w = [UInt8](repeating: 0, count: rows * (k / 2))
        var sc = [UInt8](repeating: expByte, count: rows * (k / 32))
        var s = seed == 0 ? 19 : seed
        for i in 0..<w.count {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            let lo = UInt8((s >> 33) & 0xF)
            let hi = UInt8((s >> 37) & 0xF)
            w[i] = lo | (hi << 4)
        }
        for i in 0..<sc.count { sc[i] = UInt8(Int(expByte) + (i % 2)) }
        return (Data(w), Data(sc))
    }

    static func encodeNVFP4G16Bytes(
        experts: Int, rowsPerExpert: Int, k: Int, seed: UInt64
    ) -> (weights: Data, scales: Data, scales2: Data) {
        precondition(k % 16 == 0)
        let totalRows = experts * rowsPerExpert
        var w = [UInt8](repeating: 0, count: totalRows * (k / 2))
        var s = seed == 0 ? 29 : seed
        for i in 0..<w.count {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            w[i] = UInt8((s >> 33) & 0xFF)
        }
        let sc = [UInt8](repeating: 0x38, count: totalRows * (k / 16))
        let s2 = [Float](repeating: 0.0625, count: experts)
        return (Data(w), Data(sc), f32Data(s2))
    }

    static func encodeMLX8G64(
        name: String, n: Int, k: Int, seed: UInt64, scaleAmp: Float
    ) -> (specs: [TensorSpec], exactFloats: [Float]) {
        precondition(k % 64 == 0)
        let groups = k / 64
        var packed = [UInt32](repeating: 0, count: n * (k / 4))
        var scales = [UInt16](repeating: 0, count: n * groups)
        var biases = [UInt16](repeating: 0, count: n * groups)
        var exact = [Float](repeating: 0, count: n * k)
        var s = seed == 0 ? 31 : seed
        for r in 0..<n {
            for g in 0..<groups {
                let scF = bf16Round(scaleAmp * (0.75 + 0.125 * Float((r + g) % 4)))
                let biF = bf16Round(-127.0 * scF)
                scales[r * groups + g] = QWBF16.fromFloatRNE(scF)
                biases[r * groups + g] = QWBF16.fromFloatRNE(biF)
                for q4 in 0..<16 {
                    var word: UInt32 = 0
                    for b in 0..<4 {
                        s = s &* 6364136223846793005 &+ 1442695040888963407
                        let q = UInt32(96 + Int((s >> 33) & 63))
                        word |= (q << (b * 8))
                        exact[r * k + g * 64 + q4 * 4 + b] = Float(q) * Float(Float16(scF)) + Float(Float16(biF))
                    }
                    packed[r * (k / 4) + g * 16 + q4] = word.littleEndian
                }
            }
        }
        let stem = name.hasSuffix(".weight") ? String(name.dropLast(".weight".count)) : name
        let pBytes = packed.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in Data(raw) }
        let sBytes = scales.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in Data(raw) }
        let bBytes = biases.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in Data(raw) }
        let specs = [
            TensorSpec(name: name, dtype: .u32, shape: [n, k / 4], bytes: pBytes),
            TensorSpec(name: "\(stem).scales", dtype: .bf16, shape: [n, groups], bytes: sBytes),
            TensorSpec(name: "\(stem).biases", dtype: .bf16, shape: [n, groups], bytes: bBytes),
        ]
        return (specs, exact)
    }

    static func encodeLinear(
        name: String, n: Int, k: Int, mode: LinearQuantMode, seed: UInt64, scale: Float
    ) -> (specs: [TensorSpec], exactFloats: [Float]) {
        switch mode {
        case .bf16:
            let raw = detFloats(n * k, seed: seed, scale: scale).map(bf16Round)
            return ([TensorSpec(name: name, dtype: .bf16, shape: [n, k], bytes: bf16Data(raw))], raw)
        case .fp8B128:
            return encodeFP8B128(name: name, n: n, k: k, seed: seed, scaleAmp: scale)
        case .mxfp8G32:
            return encodeMXFP8G32(name: name, n: n, k: k, seed: seed, expByte: scale >= 0.25 ? 126 : 122)
        case .mlx8G64:
            return encodeMLX8G64(name: name, n: n, k: k, seed: seed, scaleAmp: scale / 32.0)
        }
    }

    static func buildStandardMoEHFCheckpoint(
        at dir: URL,
        numLayers: Int,
        hidden: Int = 256,
        vocab: Int = 128,
        qHeads: Int = 4,
        kvHeads: Int = 2,
        headDim: Int = 64,
        numExperts: Int = 32,
        topK: Int = 2,
        moeInter: Int = 64,
        linearMode: LinearQuantMode = .fp8B128,
        injectOutlier: Bool = false,
        useGatedSandwich: Bool = false,
        preSiluLimit: Float? = nil
    ) throws -> (descriptor: QWModelDescriptor, ref: StandardRefModel) {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try writeTokenizer(in: dir, vocab: vocab)

        var cfg: [String: Any] = [
            "model_type": "qwen3_moe",
            "architectures": ["Qwen3MoeForCausalLM"],
            "hidden_size": hidden,
            "vocab_size": vocab,
            "intermediate_size": moeInter,
            "moe_intermediate_size": moeInter,
            "num_hidden_layers": numLayers,
            "num_attention_heads": qHeads,
            "num_key_value_heads": kvHeads,
            "head_dim": headDim,
            "num_experts": numExperts,
            "num_experts_per_tok": topK,
            "norm_topk_prob": true,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 256,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "eos_token_id": 1,
        ]
        if linearMode == .fp8B128 {
            cfg["quantization_config"] = ["quant_method": "fp8", "weight_block_size": [128, 128]]
        } else if linearMode == .mlx8G64 {
            cfg["quantization"] = ["bits": 8, "group_size": 64]
        }
        if useGatedSandwich {
            cfg["norm_type"] = "GatedNorm"
            cfg["layernorm_type"] = "pre_post"
            cfg["layernorm_gating_weight"] = 2.0
        }
        if let lim = preSiluLimit { cfg["swiglu_limit"] = lim }
        try writeJSON(cfg, to: dir.appendingPathComponent("config.json"))
        let desc = try QWModelDescriptor.decode(configJSON: Data(contentsOf: dir.appendingPathComponent("config.json")))

        var embed = detFloats(vocab * hidden, seed: 0x1001, scale: 0.25).map(bf16Round)
        if injectOutlier { embed[0] = bf16Round(80_000.0) }
        let finalNormW = detFloats(hidden, seed: 0x1002, scale: 0.1, bias: 1.0).map(bf16Round)
        let lmHead = detFloats(vocab * hidden, seed: 0x1003, scale: 0.2).map(bf16Round)

        var globalSpecs: [TensorSpec] = [
            TensorSpec(name: "model.embed_tokens.weight", dtype: .bf16, shape: [vocab, hidden], bytes: bf16Data(embed)),
            TensorSpec(name: "model.norm.weight", dtype: .bf16, shape: [hidden], bytes: bf16Data(finalNormW)),
            TensorSpec(name: "lm_head.weight", dtype: .bf16, shape: [vocab, hidden], bytes: bf16Data(lmHead)),
        ]
        var finalGateUp: [Float]? = nil, finalGateDown: [Float]? = nil
        if useGatedSandwich {
            let gu = detFloats(16 * hidden, seed: 0x1004, scale: 0.1).map(bf16Round)
            let gd = detFloats(hidden * 16, seed: 0x1005, scale: 0.1).map(bf16Round)
            finalGateUp = gu; finalGateDown = gd
            globalSpecs.append(TensorSpec(name: "model.norm.gate_up_projection.weight", dtype: .bf16, shape: [16, hidden], bytes: bf16Data(gu)))
            globalSpecs.append(TensorSpec(name: "model.norm.gate_down_projection.weight", dtype: .bf16, shape: [hidden, 16], bytes: bf16Data(gd)))
        }

        var weightMap: [String: String] = [:]
        let gFile = "model-00001-of-00002.safetensors"
        let lFile = "model-00002-of-00002.safetensors"
        try writeShard(at: dir.appendingPathComponent(gFile), tensors: globalSpecs)
        for s in globalSpecs { weightMap[s.name] = gFile }

        var layerSpecs: [TensorSpec] = []
        var refLayers: [StandardLayerWeights] = []
        for l in 0..<numLayers {
            let pfx = "model.layers.\(l)."
            let sb = UInt64(0x2000 + l * 97)
            let ln1 = detFloats(hidden, seed: sb + 1, scale: 0.08, bias: 1.0).map(bf16Round)
            let ln2 = detFloats(hidden, seed: sb + 2, scale: 0.08, bias: 1.0).map(bf16Round)
            layerSpecs.append(TensorSpec(name: "\(pfx)input_layernorm.weight", dtype: .bf16, shape: [hidden], bytes: bf16Data(ln1)))
            layerSpecs.append(TensorSpec(name: "\(pfx)post_attention_layernorm.weight", dtype: .bf16, shape: [hidden], bytes: bf16Data(ln2)))

            var gInU: [Float]? = nil, gInD: [Float]? = nil
            var gPSW: [Float]? = nil, gPSU: [Float]? = nil, gPSD: [Float]? = nil
            var gPAU: [Float]? = nil, gPAD: [Float]? = nil
            var gPFW: [Float]? = nil, gPFU: [Float]? = nil, gPFD: [Float]? = nil
            if useGatedSandwich {
                gInU = detFloats(16 * hidden, seed: sb + 3, scale: 0.08).map(bf16Round)
                gInD = detFloats(hidden * 16, seed: sb + 4, scale: 0.08).map(bf16Round)
                gPSW = detFloats(hidden, seed: sb + 5, scale: 0.08, bias: 1.0).map(bf16Round)
                gPSU = detFloats(16 * hidden, seed: sb + 6, scale: 0.08).map(bf16Round)
                gPSD = detFloats(hidden * 16, seed: sb + 7, scale: 0.08).map(bf16Round)
                gPAU = detFloats(16 * hidden, seed: sb + 8, scale: 0.08).map(bf16Round)
                gPAD = detFloats(hidden * 16, seed: sb + 9, scale: 0.08).map(bf16Round)
                gPFW = detFloats(hidden, seed: sb + 10, scale: 0.08, bias: 1.0).map(bf16Round)
                gPFU = detFloats(16 * hidden, seed: sb + 11, scale: 0.08).map(bf16Round)
                gPFD = detFloats(hidden * 16, seed: sb + 12, scale: 0.08).map(bf16Round)
                layerSpecs.append(contentsOf: [
                    TensorSpec(name: "\(pfx)input_layernorm.gate_up_projection.weight", dtype: .bf16, shape: [16, hidden], bytes: bf16Data(gInU!)),
                    TensorSpec(name: "\(pfx)input_layernorm.gate_down_projection.weight", dtype: .bf16, shape: [hidden, 16], bytes: bf16Data(gInD!)),
                    TensorSpec(name: "\(pfx)post_self_attn_layernorm.weight", dtype: .bf16, shape: [hidden], bytes: bf16Data(gPSW!)),
                    TensorSpec(name: "\(pfx)post_self_attn_layernorm.gate_up_projection.weight", dtype: .bf16, shape: [16, hidden], bytes: bf16Data(gPSU!)),
                    TensorSpec(name: "\(pfx)post_self_attn_layernorm.gate_down_projection.weight", dtype: .bf16, shape: [hidden, 16], bytes: bf16Data(gPSD!)),
                    TensorSpec(name: "\(pfx)post_attention_layernorm.gate_up_projection.weight", dtype: .bf16, shape: [16, hidden], bytes: bf16Data(gPAU!)),
                    TensorSpec(name: "\(pfx)post_attention_layernorm.gate_down_projection.weight", dtype: .bf16, shape: [hidden, 16], bytes: bf16Data(gPAD!)),
                    TensorSpec(name: "\(pfx)post_feedforward_layernorm.weight", dtype: .bf16, shape: [hidden], bytes: bf16Data(gPFW!)),
                    TensorSpec(name: "\(pfx)post_feedforward_layernorm.gate_up_projection.weight", dtype: .bf16, shape: [16, hidden], bytes: bf16Data(gPFU!)),
                    TensorSpec(name: "\(pfx)post_feedforward_layernorm.gate_down_projection.weight", dtype: .bf16, shape: [hidden, 16], bytes: bf16Data(gPFD!)),
                ])
            }

            let q = encodeLinear(name: "\(pfx)self_attn.q_proj.weight", n: qHeads * headDim, k: hidden, mode: linearMode, seed: sb + 20, scale: 0.04)
            let k = encodeLinear(name: "\(pfx)self_attn.k_proj.weight", n: kvHeads * headDim, k: hidden, mode: linearMode, seed: sb + 21, scale: 0.04)
            let v = encodeLinear(name: "\(pfx)self_attn.v_proj.weight", n: kvHeads * headDim, k: hidden, mode: linearMode, seed: sb + 22, scale: 0.04)
            let o = encodeLinear(name: "\(pfx)self_attn.o_proj.weight", n: hidden, k: qHeads * headDim, mode: linearMode, seed: sb + 23, scale: 0.04)
            layerSpecs.append(contentsOf: q.specs)
            layerSpecs.append(contentsOf: k.specs)
            layerSpecs.append(contentsOf: v.specs)
            layerSpecs.append(contentsOf: o.specs)

            let router = detFloats(numExperts * hidden, seed: sb + 30, scale: 0.15).map(bf16Round)
            layerSpecs.append(TensorSpec(name: "\(pfx)mlp.gate.weight", dtype: .bf16, shape: [numExperts, hidden], bytes: bf16Data(router)))

            let expertScale: Float = preSiluLimit != nil ? 0.5 : 0.04
            var gW: [[Float]] = [], uW: [[Float]] = [], dW: [[Float]] = []
            for e in 0..<numExperts {
                let eg = encodeLinear(name: "\(pfx)mlp.experts.\(e).gate_proj.weight", n: moeInter, k: hidden, mode: linearMode, seed: sb + UInt64(40 + e * 3), scale: expertScale)
                let eu = encodeLinear(name: "\(pfx)mlp.experts.\(e).up_proj.weight", n: moeInter, k: hidden, mode: linearMode, seed: sb + UInt64(41 + e * 3), scale: expertScale)
                let ed = encodeLinear(name: "\(pfx)mlp.experts.\(e).down_proj.weight", n: hidden, k: moeInter, mode: linearMode, seed: sb + UInt64(42 + e * 3), scale: 0.04)
                layerSpecs.append(contentsOf: eg.specs)
                layerSpecs.append(contentsOf: eu.specs)
                layerSpecs.append(contentsOf: ed.specs)
                gW.append(eg.exactFloats); uW.append(eu.exactFloats); dW.append(ed.exactFloats)
            }
            refLayers.append(StandardLayerWeights(
                ln1: ln1, ln2: ln2, gatedInUp: gInU, gatedInDown: gInD,
                gatedPostSelfW: gPSW, gatedPostSelfUp: gPSU, gatedPostSelfDown: gPSD,
                gatedPostAttnUp: gPAU, gatedPostAttnDown: gPAD,
                gatedPostFFNW: gPFW, gatedPostFFNUp: gPFU, gatedPostFFNDown: gPFD,
                qW: q.exactFloats, kW: k.exactFloats, vW: v.exactFloats, oW: o.exactFloats,
                routerW: router, gateW: gW, upW: uW, downW: dW))
        }
        try writeShard(at: dir.appendingPathComponent(lFile), tensors: layerSpecs)
        for s in layerSpecs { weightMap[s.name] = lFile }
        try writeIndex(in: dir, weightMap: weightMap)

        let ref = StandardRefModel(
            hidden: hidden, vocab: vocab, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
            numLayers: numLayers, numExperts: numExperts, topK: topK, moeInter: moeInter,
            rmsEps: 1e-6, ropeTheta: 10000.0,
            useGatedSandwich: useGatedSandwich, gatingWeight: 2.0, gatedRank: 16,
            preSiluLimit: preSiluLimit.map(Double.init),
            embed: embed, layers: refLayers,
            finalNormW: finalNormW, finalGateUp: finalGateUp, finalGateDown: finalGateDown,
            lmHead: lmHead)
        return (desc, ref)
    }

    static func writeSyntheticShardDataset(
        in dir: URL, sequences: [[Int32]], lossMasks: [[UInt8]], tokenizerSHA: String
    ) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let rows = sequences.count
        let maxLen = sequences.map(\.count).max() ?? 1
        var ids = [Int32](repeating: 0, count: rows * maxLen)
        var mask = [UInt8](repeating: 0, count: rows * maxLen)
        var docIds = [Int32](repeating: -1, count: rows * maxLen)
        for r in 0..<rows {
            for t in 0..<sequences[r].count {
                ids[r * maxLen + t] = sequences[r][t]
                mask[r * maxLen + t] = lossMasks[r][t]
                docIds[r * maxLen + t] = Int32(r)
            }
        }
        let sURL = dir.appendingPathComponent("shard_00000.safetensors")
        let w = try QWSafeTensorsWriter(url: sURL, tensors: [
            .init(name: "input_ids", dtype: .i32, shape: [rows, maxLen]),
            .init(name: "loss_mask", dtype: .u8, shape: [rows, maxLen]),
            .init(name: "doc_id", dtype: .i32, shape: [rows, maxLen]),
        ])
        try w.append(tensor: "input_ids", elements: ids)
        try w.append(tensor: "loss_mask", elements: mask)
        try w.append(tensor: "doc_id", elements: docIds)
        try w.finish()
        let manifest: [String: Any] = [
            "tokenizer_sha256": tokenizerSHA,
            "hygiene_passed": true,
            "contaminated_rows_kept": 0,
            "shards": [["file": "shard_00000.safetensors", "num_rows": rows, "seq_len": maxLen]],
        ]
        try writeJSON(manifest, to: dir.appendingPathComponent("manifest.json"))
    }

    // MARK: - Exact Float64 CPU Reference for Standard GQA + MoE (+ Optional Gated Sandwich)

    static func runCPUReference(
        model: StandardRefModel, sequences: [[Int]], targetLayers: [Int], topK: Int
    ) -> (layerInputs: [[[Double]]], taps: [Int: [[Double]]], topKIdx: [[Int32]], topKLogprobs: [[Double]]) {
        let h = model.hidden
        var rowStates: [[[Double]]] = sequences.map { seq in
            seq.map { tok in (0..<h).map { Double(model.embed[tok * h + $0]) } }
        }
        var layerInputs: [[[Double]]] = []
        var taps: [Int: [[Double]]] = [:]

        for l in 0..<model.numLayers {
            layerInputs.append(rowStates.flatMap { $0 })
            let lw = model.layers[l]
            for r in 0..<rowStates.count {
                rowStates[r] = runCPULayer(model: model, lw: lw, seq: rowStates[r])
            }
            if targetLayers.contains(l) { taps[l] = rowStates.flatMap { $0 } }
        }

        let flatFinal = rowStates.flatMap { $0 }
        let normedFinal: [[Double]] = flatFinal.map { x in
            if model.useGatedSandwich, let gu = model.finalGateUp, let gd = model.finalGateDown {
                return cpuGatedNorm(x, w: model.finalNormW, up: gu, down: gd, rank: model.gatedRank, gw: model.gatingWeight, eps: model.rmsEps)
            }
            return cpuRMSNorm(x, w: model.finalNormW, eps: model.rmsEps)
        }
        if targetLayers.contains(model.numLayers) { taps[model.numLayers] = normedFinal }

        var outIdx: [[Int32]] = [], outLP: [[Double]] = []
        if topK > 0 {
            for x in normedFinal {
                let logits = matvec(model.lmHead, x, n: model.vocab, k: h)
                let maxL = logits.max() ?? 0
                let lse = maxL + log(logits.reduce(0.0) { $0 + exp($1 - maxL) })
                let lps = logits.map { $0 - lse }
                let ranked = (0..<model.vocab).sorted { lps[$0] > lps[$1] }.prefix(topK)
                outIdx.append(ranked.map(Int32.init))
                outLP.append(ranked.map { lps[$0] })
            }
        }
        return (layerInputs, taps, outIdx, outLP)
    }

    private static func runCPULayer(model: StandardRefModel, lw: StandardLayerWeights, seq: [[Double]]) -> [[Double]] {
        let T = seq.count, h = model.hidden, qH = model.qHeads, kvH = model.kvHeads, hd = model.headDim
        let xn: [[Double]] = seq.map { x in
            if model.useGatedSandwich, let u = lw.gatedInUp, let d = lw.gatedInDown {
                return cpuGatedNorm(x, w: lw.ln1, up: u, down: d, rank: model.gatedRank, gw: model.gatingWeight, eps: model.rmsEps)
            }
            return cpuRMSNorm(x, w: lw.ln1, eps: model.rmsEps)
        }
        var qs = xn.map { matvec(lw.qW, $0, n: qH * hd, k: h) }
        var ks = xn.map { matvec(lw.kW, $0, n: kvH * hd, k: h) }
        let vs = xn.map { matvec(lw.vW, $0, n: kvH * hd, k: h) }
        for t in 0..<T {
            applyRoPE(&qs[t], heads: qH, hd: hd, pos: t, theta: model.ropeTheta)
            applyRoPE(&ks[t], heads: kvH, hd: hd, pos: t, theta: model.ropeTheta)
        }
        let scale = 1.0 / sqrt(Double(hd)), gqa = qH / kvH
        var afterAttn: [[Double]] = []
        for t in 0..<T {
            var ctx = [Double](repeating: 0, count: qH * hd)
            for qh in 0..<qH {
                let kvh = qh / gqa
                var scores = [Double](repeating: 0, count: t + 1)
                for s in 0...t {
                    var dot = 0.0
                    for d in 0..<hd { dot += qs[t][qh * hd + d] * ks[s][kvh * hd + d] }
                    scores[s] = dot * scale
                }
                let mx = scores.max() ?? 0
                let exps = scores.map { exp($0 - mx) }
                let sumE = exps.reduce(0, +)
                for s in 0...t {
                    let p = exps[s] / sumE
                    for d in 0..<hd { ctx[qh * hd + d] += p * vs[s][kvh * hd + d] }
                }
            }
            var o = matvec(lw.oW, ctx, n: h, k: qH * hd)
            if model.useGatedSandwich, let w = lw.gatedPostSelfW, let u = lw.gatedPostSelfUp, let d = lw.gatedPostSelfDown {
                o = cpuGatedNorm(o, w: w, up: u, down: d, rank: model.gatedRank, gw: model.gatingWeight, eps: model.rmsEps)
            }
            afterAttn.append(zip(seq[t], o).map(+))
        }

        var out: [[Double]] = []
        for t in 0..<T {
            let x2 = model.useGatedSandwich && lw.gatedPostAttnUp != nil
                ? cpuGatedNorm(afterAttn[t], w: lw.ln2, up: lw.gatedPostAttnUp!, down: lw.gatedPostAttnDown!, rank: model.gatedRank, gw: model.gatingWeight, eps: model.rmsEps)
                : cpuRMSNorm(afterAttn[t], w: lw.ln2, eps: model.rmsEps)
            let logits = matvec(lw.routerW, x2, n: model.numExperts, k: h)
            let mx = logits.max() ?? 0
            let exps = logits.map { exp($0 - mx) }
            let sumE = exps.reduce(0, +)
            let probs = exps.map { $0 / sumE }
            let chosen = (0..<model.numExperts).sorted { probs[$0] > probs[$1] }.prefix(model.topK)
            let topSum = chosen.reduce(0.0) { $0 + probs[$1] }
            var moeOut = [Double](repeating: 0, count: h)
            for e in chosen {
                let wProb = probs[e] / topSum
                let g = matvec(lw.gateW[e], x2, n: model.moeInter, k: h)
                let u = matvec(lw.upW[e], x2, n: model.moeInter, k: h)
                var inter = [Double](repeating: 0, count: model.moeInter)
                for i in 0..<model.moeInter {
                    var gv = g[i], uv = u[i]
                    if let lim = model.preSiluLimit {
                        gv = min(lim, gv)
                        uv = max(-lim, min(lim, uv))
                    }
                    inter[i] = (gv / (1.0 + exp(-gv))) * uv
                }
                let dn = matvec(lw.downW[e], inter, n: h, k: model.moeInter)
                for j in 0..<h { moeOut[j] += wProb * dn[j] }
            }
            if model.useGatedSandwich, let w = lw.gatedPostFFNW, let u = lw.gatedPostFFNUp, let d = lw.gatedPostFFNDown {
                moeOut = cpuGatedNorm(moeOut, w: w, up: u, down: d, rank: model.gatedRank, gw: model.gatingWeight, eps: model.rmsEps)
            }
            out.append(zip(afterAttn[t], moeOut).map(+))
        }
        return out
    }

    private static func cpuRMSNorm(_ x: [Double], w: [Float], eps: Double) -> [Double] {
        let meanSq = x.reduce(0.0) { $0 + $1 * $1 } / Double(x.count)
        let rstd = 1.0 / sqrt(meanSq + eps)
        return (0..<x.count).map { x[$0] * rstd * Double(w[$0]) }
    }

    private static func cpuGatedNorm(
        _ x: [Double], w: [Float], up: [Float], down: [Float], rank: Int, gw: Double, eps: Double
    ) -> [Double] {
        // Matches qwnorm_gated.metal (modeling_gigachat4.py:161-173) BF16 rounding boundaries.
        let h = cpuRMSNorm(x, w: w, eps: eps).map { Double(bf16Round(Float($0))) }
        let uOut = matvec(up, h, n: rank, k: x.count).map { Double(bf16Round(Float($0 / (1.0 + exp(-$0))))) }
        let dOut = matvec(down, uOut, n: x.count, k: rank).map { Double(bf16Round(Float(1.0 / (1.0 + exp(-$0))))) }
        return (0..<x.count).map { Double(bf16Round(Float(h[$0] * gw * dOut[$0]))) }
    }

    private static func matvec(_ w: [Float], _ x: [Double], n: Int, k: Int) -> [Double] {
        var out = [Double](repeating: 0, count: n)
        for r in 0..<n {
            var acc = 0.0, base = r * k
            for c in 0..<k { acc += Double(w[base + c]) * x[c] }
            out[r] = acc
        }
        return out
    }

    private static func applyRoPE(_ vec: inout [Double], heads: Int, hd: Int, pos: Int, theta: Double) {
        let half = hd / 2
        for hi in 0..<heads {
            let base = hi * hd
            for i in 0..<half {
                let angle = Double(pos) / pow(theta, Double(2 * i) / Double(hd))
                let c = cos(angle), s = sin(angle)
                let a = vec[base + i], b = vec[base + half + i]
                vec[base + i] = a * c - b * s
                vec[base + half + i] = a * s + b * c
            }
        }
    }
}
