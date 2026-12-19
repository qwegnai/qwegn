// QWDecisionPackEngine+HeadWeights.swift — Head-specific tensor loaders for all 4 QWDecisionModelConfig.HeadKind variants.

import Foundation
import Metal
import QWAlloc
import QWCore
import QWDecision
import QWGEMM
import QWHAL
import QWHead
import QWLoad
import QWQuant

struct QWDecisionMarkerChainWeights: @unchecked Sendable {
    let w1: QWTensorValue
    let b1: QWTensorValue?
    let w2: QWTensorValue?
    let b2: QWTensorValue?
    let midDim: Int
    let outDim: Int
    let activation: QWDecisionHeadActivation
}

struct QWDecisionMarkerScorerHeadWeights: @unchecked Sendable {
    let typeEmb: QWTensorValue?
    let headNormW: QWTensorValue?
    let headNormB: QWTensorValue?
    let chains: [String: QWDecisionMarkerChainWeights]
}

struct QWDecisionPooledHeadWeights: @unchecked Sendable {
    let pooling: QWDecisionModelConfig.PoolingKind
    let numLabels: Int
    let poolDenseW: QWTensorValue?
    let poolDenseB: QWTensorValue?
    let poolDenseAct: QWDecisionHeadActivation
    let classifierW: QWTensorValue
    let classifierB: QWTensorValue?
}

struct QWDecisionJointHeadWeights: @unchecked Sendable {
    let projDim: Int
    let queryW: QWTensorValue
    let queryB: QWTensorValue?
    let optionW: QWTensorValue
    let optionB: QWTensorValue?
}

enum QWDecisionPackHeadWeights: @unchecked Sendable {
    case vocabVerbalizer(lmHeadBF16: QWTensorValue?)
    case markerScorer(QWDecisionMarkerScorerHeadWeights)
    case pooledClassifier(QWDecisionPooledHeadWeights)
    case jointOptionProjector(QWDecisionJointHeadWeights)
}

extension QWDecisionWeightLoader {
    static func loadHeadWeights(
        head: QWDecisionModelConfig.HeadKind,
        activationKind: QWModelDescriptor.ActivationKind,
        prefix: String,
        vocab: Int,
        hidden: Int,
        source: QWDecisionWeightSource,
        hal: QWHal,
        buffers: inout [any MTLBuffer],
        embedTokens: QWTensorValue?
    ) throws -> QWDecisionPackHeadWeights {
        let headAct: QWDecisionHeadActivation = switch activationKind {
        case .silu, .situ, .clampedReLU2: .silu
        case .gelu, .geluTanh: .gelu
        }
        switch head {
        case .vocabVerbalizer(_, let tie, _):
            let lmHeadBF16: QWTensorValue?
            if tie {
                lmHeadBF16 = embedTokens
            } else if let lmName = resolveName(source, ["lm_head.weight", prefix + "lm_head.weight"]) {
                lmHeadBF16 = try loadBF16Tensor(
                    name: lmName, rows: vocab, cols: hidden,
                    source: source, hal: hal, buffers: &buffers
                )
            } else {
                lmHeadBF16 = embedTokens
            }
            return .vocabVerbalizer(lmHeadBF16: lmHeadBF16)

        case .markerScorer(let headH, _, let chainNames):
            let h = headH > 0 ? headH : hidden
            let typeEmb = try resolveName(source, [
                "type_emb.weight", "type_embedding.weight", prefix + "type_emb.weight", "head.type_emb",
            ]).map { try loadF16Vector(name: $0, count: h, source: source, hal: hal, buffers: &buffers) }
            let normW = try resolveName(source, [
                "head_norm.weight", "scorer_norm.weight", "head.norm.weight",
            ]).map { try loadF16Vector(name: $0, count: h, source: source, hal: hal, buffers: &buffers) }
            let normB = try resolveName(source, [
                "head_norm.bias", "scorer_norm.bias", "head.norm.bias",
            ]).map { try loadF16Vector(name: $0, count: h, source: source, hal: hal, buffers: &buffers) }

            var loadedChains: [String: QWDecisionMarkerChainWeights] = [:]
            for chain in Set(["default"] + chainNames) {
                if let cw = try tryLoadMarkerChain(
                    chain: chain, hidden: h, activation: headAct,
                    source: source, hal: hal, buffers: &buffers
                ) {
                    loadedChains[chain] = cw
                }
            }
            guard !loadedChains.isEmpty else {
                throw QWDecisionError.backendFailed("missing markerScorer head weights in decision pack")
            }
            return .markerScorer(QWDecisionMarkerScorerHeadWeights(
                typeEmb: typeEmb, headNormW: normW, headNormB: normB, chains: loadedChains
            ))

        case .pooledClassifier(let pooling, let numLabels, _):
            let densePair = try tryLoadLinearF16(
                weightCandidates: ["head.dense.weight", "pooler.dense.weight", "classifier.dense.weight"],
                biasCandidates: ["head.dense.bias", "pooler.dense.bias", "classifier.dense.bias"],
                expectedCols: hidden,
                source: source, hal: hal, buffers: &buffers
            )
            let clsPair = try tryLoadLinearF16(
                weightCandidates: [
                    "classifier.weight", "classifier.out_proj.weight", "head.out_proj.weight",
                    "score.weight", "score.out_proj.weight", "linear.weight",
                ],
                biasCandidates: [
                    "classifier.bias", "classifier.out_proj.bias", "head.out_proj.bias",
                    "score.bias", "score.out_proj.bias", "linear.bias",
                ],
                expectedCols: densePair?.rows ?? hidden,
                source: source, hal: hal, buffers: &buffers
            )
            guard let clsPair else {
                throw QWDecisionError.backendFailed("missing pooledClassifier head weights in decision pack")
            }
            return .pooledClassifier(QWDecisionPooledHeadWeights(
                pooling: pooling,
                numLabels: max(1, min(numLabels, clsPair.rows)),
                poolDenseW: densePair?.weight,
                poolDenseB: densePair?.bias,
                poolDenseAct: headAct,
                classifierW: clsPair.weight,
                classifierB: clsPair.bias
            ))

        case .jointOptionProjector(let projDim):
            let qPair = try tryLoadLinearF16(
                weightCandidates: ["query_proj.weight", "head.query_proj.weight", "joint_proj.weight"],
                biasCandidates: ["query_proj.bias", "head.query_proj.bias", "joint_proj.bias"],
                expectedCols: hidden,
                source: source, hal: hal, buffers: &buffers
            )
            let oPair = try tryLoadLinearF16(
                weightCandidates: ["option_proj.weight", "head.option_proj.weight", "joint_proj.weight"],
                biasCandidates: ["option_proj.bias", "head.option_proj.bias", "joint_proj.bias"],
                expectedCols: hidden,
                source: source, hal: hal, buffers: &buffers
            )
            guard let q = qPair ?? oPair, let o = oPair ?? qPair else {
                throw QWDecisionError.backendFailed("missing jointOptionProjector weights in decision pack")
            }
            let resolvedDim = projDim > 0 ? min(projDim, q.rows) : q.rows
            return .jointOptionProjector(QWDecisionJointHeadWeights(
                projDim: resolvedDim, queryW: q.weight, queryB: q.bias, optionW: o.weight, optionB: o.bias
            ))
        }
    }

    private static func tryLoadMarkerChain(
        chain: String,
        hidden: Int,
        activation: QWDecisionHeadActivation,
        source: QWDecisionWeightSource,
        hal: QWHal,
        buffers: inout [any MTLBuffer]
    ) throws -> QWDecisionMarkerChainWeights? {
        let prefixes = chain == "default"
            ? ["head.", "scorer.", "classifier.", "score_head.", ""]
            : ["scorers.\(chain).", "heads.\(chain).", "head.\(chain).", "\(chain)."]
        var w1Cands: [String] = []
        var b1Cands: [String] = []
        var w2Cands: [String] = []
        var b2Cands: [String] = []
        for p in prefixes {
            w1Cands.append(contentsOf: [p + "0.weight", p + "fc1.weight", p + "proj.weight", p + "weight"])
            b1Cands.append(contentsOf: [p + "0.bias", p + "fc1.bias", p + "proj.bias", p + "bias"])
            w2Cands.append(contentsOf: [p + "2.weight", p + "3.weight", p + "fc2.weight", p + "out_proj.weight"])
            b2Cands.append(contentsOf: [p + "2.bias", p + "3.bias", p + "fc2.bias", p + "out_proj.bias"])
        }
        guard let first = try tryLoadLinearF16(
            weightCandidates: w1Cands, biasCandidates: b1Cands,
            expectedCols: hidden, source: source, hal: hal, buffers: &buffers
        ) else {
            return nil
        }
        let second = try tryLoadLinearF16(
            weightCandidates: w2Cands, biasCandidates: b2Cands,
            expectedCols: first.rows, source: source, hal: hal, buffers: &buffers
        )
        return QWDecisionMarkerChainWeights(
            w1: first.weight, b1: first.bias,
            w2: second?.weight, b2: second?.bias,
            midDim: first.rows,
            outDim: second?.rows ?? first.rows,
            activation: activation
        )
    }

    private static func tryLoadLinearF16(
        weightCandidates: [String],
        biasCandidates: [String],
        expectedCols: Int,
        source: QWDecisionWeightSource,
        hal: QWHal,
        buffers: inout [any MTLBuffer]
    ) throws -> (weight: QWTensorValue, bias: QWTensorValue?, rows: Int)? {
        guard let wName = resolveName(source, weightCandidates),
              let dims = tensorShape(name: wName, source: source),
              dims.count == 2 else {
            return nil
        }
        let rows = dims[0]
        let cols = dims[1]
        guard rows > 0, cols == expectedCols else { return nil }
        let wTensor = try loadF16Matrix(name: wName, rows: rows, cols: cols, source: source, hal: hal, buffers: &buffers)
        let bTensor = try resolveName(source, biasCandidates).flatMap { bName -> QWTensorValue? in
            guard let bDims = tensorShape(name: bName, source: source),
                  bDims.reduce(1, *) == rows else { return nil }
            return try loadF16Vector(name: bName, count: rows, source: source, hal: hal, buffers: &buffers)
        }
        return (wTensor, bTensor, rows)
    }

    static func tensorShape(name: String, source: QWDecisionWeightSource) -> [Int]? {
        switch source {
        case .safetensors(let st):
            return st.tensor(name)?.shape
        case .qwp(let pack):
            return pack.tensors[name]?.shape
        }
    }

    static func loadF16Matrix(
        name: String,
        rows: Int,
        cols: Int,
        source: QWDecisionWeightSource,
        hal: QWHal,
        buffers: inout [any MTLBuffer]
    ) throws -> QWTensorValue {
        let count = rows * cols
        let buf = try allocSharedBuffer(bytes: count * 2, hal: hal, buffers: &buffers)
        let dst = buf.contents().assumingMemoryBound(to: Float16.self)
        switch source {
        case .safetensors(let st):
            guard let t = st.tensor(name) else { throw QWDecisionError.backendFailed("missing SafeTensors tensor: \(name)") }
            try withExtendedLifetime(buf) {
                try st.withBytes(of: name) { (raw: UnsafeRawBufferPointer) in
                    guard let src = raw.baseAddress else { return }
                    convertToF16(src: src, srcDtype: t.dtype.rawValue, count: count, expectedSrcBytes: t.byteLength, dst: dst)
                }
            }
        case .qwp(let pack):
            let e = try pack.entry(name)
            if let off = e.rawOff, let layout = PlaneLayout.resolve(e), let bytes = layout.byteCount(e) {
                try withExtendedLifetime(buf) {
                    try pack.withRawPointer(at: off, byteCount: bytes) { (src: UnsafeRawPointer) in
                        convertToF16(src: src, srcDtype: e.kind ?? "bf16", count: count, expectedSrcBytes: bytes, dst: dst)
                    }
                }
            } else {
                let f32 = try pack.dequantQ4g(name)
                for i in 0..<min(count, f32.count) { dst[i] = Float16(f32[i]) }
            }
        }
        return QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: buf.length), offset: 0, shape: QWTensorShape([rows, cols], .f16))
    }

    static func loadAttentionQKV(
        qName: String, kName: String, vName: String,
        qDim: Int, kvDim: Int, k: Int,
        source: QWDecisionWeightSource, hal: QWHal, buffers: inout [any MTLBuffer]
    ) throws -> (q: QWLinearWeight, k: QWLinearWeight, v: QWLinearWeight, qkv: QWLinearWeight?, kv: QWLinearWeight?) {
        if let packed = try tryLoadPackedAttentionQKV(
            qName: qName, kName: kName, vName: vName, qDim: qDim, kvDim: kvDim, k: k,
            source: source, hal: hal, buffers: &buffers
        ) {
            return packed
        }
        let qW = try loadLinear(name: qName, n: qDim, k: k, source: source, hal: hal, buffers: &buffers)
        let kW = try loadLinear(name: kName, n: kvDim, k: k, source: source, hal: hal, buffers: &buffers)
        let vW = try loadLinear(name: vName, n: kvDim, k: k, source: source, hal: hal, buffers: &buffers)
        return (qW, kW, vW, nil, nil)
    }

    private static func tryLoadPackedAttentionQKV(
        qName: String, kName: String, vName: String,
        qDim: Int, kvDim: Int, k: Int,
        source: QWDecisionWeightSource, hal: QWHal, buffers: inout [any MTLBuffer]
    ) throws -> (q: QWLinearWeight, k: QWLinearWeight, v: QWLinearWeight, qkv: QWLinearWeight?, kv: QWLinearWeight?)? {
        switch source {
        case .safetensors(let st):
            guard let tq = st.tensor(qName), let tk = st.tensor(kName), let tv = st.tensor(vName),
                  tq.dtype == .bf16, tk.dtype == .bf16, tv.dtype == .bf16 else { return nil }
            let bQ = qDim * k * 2, bK = kvDim * k * 2, bV = kvDim * k * 2
            guard tq.byteLength == bQ, tk.byteLength == bK, tv.byteLength == bV,
                  bQ % 16 == 0, bK % 16 == 0 else { return nil }
            let total = bQ + bK + bV
            let buf = try allocSharedBuffer(bytes: total, hal: hal, buffers: &buffers)
            let dst = buf.contents()
            try withExtendedLifetime(buf) {
                try st.withBytes(of: qName) { (r: UnsafeRawBufferPointer) in
                    if let p = r.baseAddress { dst.copyMemory(from: p, byteCount: bQ) }
                }
                try st.withBytes(of: kName) { (r: UnsafeRawBufferPointer) in
                    if let p = r.baseAddress { dst.advanced(by: bQ).copyMemory(from: p, byteCount: bK) }
                }
                try st.withBytes(of: vName) { (r: UnsafeRawBufferPointer) in
                    if let p = r.baseAddress { dst.advanced(by: bQ + bK).copyMemory(from: p, byteCount: bV) }
                }
            }
            return makeBF16QKVTuple(buf: buf, bQ: bQ, bK: bK, bV: bV, qDim: qDim, kvDim: kvDim, k: k)
        case .qwp(let pack):
            let eq = try pack.entry(qName), ek = try pack.entry(kName), ev = try pack.entry(vName)
            guard let lq = PlaneLayout.resolve(eq), let oq = lq.offset(eq), let bQ = lq.byteCount(eq),
                  let lk = PlaneLayout.resolve(ek), let ok = lk.offset(ek), let bK = lk.byteCount(ek),
                  let lv = PlaneLayout.resolve(ev), let ov = lv.offset(ev), let bV = lv.byteCount(ev),
                  bQ % 16 == 0, bK % 16 == 0, bK == bV else { return nil }
            let total = bQ + bK + bV
            if eq.rawOff != nil && ek.rawOff != nil && ev.rawOff != nil {
                guard eq.kind != "f32", ek.kind != "f32", ev.kind != "f32",
                      eq.kind != "f16", ek.kind != "f16", ev.kind != "f16",
                      bQ == qDim * k * 2, bK == kvDim * k * 2 else { return nil }
                let buf = try allocSharedBuffer(bytes: total, hal: hal, buffers: &buffers)
                let dst = buf.contents()
                try withExtendedLifetime(buf) {
                    try pack.withRawPointer(at: oq, byteCount: bQ) { (p: UnsafeRawPointer) in dst.copyMemory(from: p, byteCount: bQ) }
                    try pack.withRawPointer(at: ok, byteCount: bK) { (p: UnsafeRawPointer) in dst.advanced(by: bQ).copyMemory(from: p, byteCount: bK) }
                    try pack.withRawPointer(at: ov, byteCount: bV) { (p: UnsafeRawPointer) in dst.advanced(by: bQ + bK).copyMemory(from: p, byteCount: bV) }
                }
                return makeBF16QKVTuple(buf: buf, bQ: bQ, bK: bK, bV: bV, qDim: qDim, kvDim: kvDim, k: k)
            }
            guard lq == .hq4, lk == .hq4, lv == .hq4,
                  let kq = QWCheckpointTensorLoader.containerKind(from: eq),
                  let kk = QWCheckpointTensorLoader.containerKind(from: ek),
                  let kv = QWCheckpointTensorLoader.containerKind(from: ev),
                  kq == kk, kk == kv else { return nil }
            let buf = try allocSharedBuffer(bytes: total, hal: hal, buffers: &buffers)
            let dst = buf.contents()
            try withExtendedLifetime(buf) {
                try pack.withRawPointer(at: oq, byteCount: bQ) { (p: UnsafeRawPointer) in dst.copyMemory(from: p, byteCount: bQ) }
                try pack.withRawPointer(at: ok, byteCount: bK) { (p: UnsafeRawPointer) in dst.advanced(by: bQ).copyMemory(from: p, byteCount: bK) }
                try pack.withRawPointer(at: ov, byteCount: bV) { (p: UnsafeRawPointer) in dst.advanced(by: bQ + bK).copyMemory(from: p, byteCount: bV) }
            }
            let reg = QWMRegion(buffer: buf, base: 0, length: buf.length)
            guard let qV = QWWeightView(blocks: QWTensorValue(region: reg, offset: 0, shape: QWTensorShape([bQ / 2], .f16)), n: qDim, k: k, containerKind: kq),
                  let kV = QWWeightView(blocks: QWTensorValue(region: reg, offset: bQ, shape: QWTensorShape([bK / 2], .f16)), n: kvDim, k: k, containerKind: kk),
                  let vV = QWWeightView(blocks: QWTensorValue(region: reg, offset: bQ + bK, shape: QWTensorShape([bV / 2], .f16)), n: kvDim, k: k, containerKind: kv),
                  let qkvV = QWWeightView(blocks: QWTensorValue(region: reg, offset: 0, shape: QWTensorShape([total / 2], .f16)), n: qDim + 2 * kvDim, k: k, containerKind: kq),
                  let kvV = QWWeightView(blocks: QWTensorValue(region: reg, offset: bQ, shape: QWTensorShape([(bK + bV) / 2], .f16)), n: 2 * kvDim, k: k, containerKind: kk) else {
                return nil
            }
            return (.quant(qV), .quant(kV), .quant(vV), .quant(qkvV), .quant(kvV))
        }
    }

    private static func makeBF16QKVTuple(
        buf: any MTLBuffer, bQ: Int, bK: Int, bV: Int, qDim: Int, kvDim: Int, k: Int
    ) -> (q: QWLinearWeight, k: QWLinearWeight, v: QWLinearWeight, qkv: QWLinearWeight?, kv: QWLinearWeight?) {
        let qW = QWLinearWeight.bf16(QWGemmFP.BF16Bank(weights: QWFPBufferSlice(buffer: buf, offset: 0, bytes: bQ), n: qDim, k: k))
        let kW = QWLinearWeight.bf16(QWGemmFP.BF16Bank(weights: QWFPBufferSlice(buffer: buf, offset: bQ, bytes: bK), n: kvDim, k: k))
        let vW = QWLinearWeight.bf16(QWGemmFP.BF16Bank(weights: QWFPBufferSlice(buffer: buf, offset: bQ + bK, bytes: bV), n: kvDim, k: k))
        let qkvW = QWLinearWeight.bf16(QWGemmFP.BF16Bank(weights: QWFPBufferSlice(buffer: buf, offset: 0, bytes: bQ + bK + bV), n: qDim + 2 * kvDim, k: k))
        let kvW = QWLinearWeight.bf16(QWGemmFP.BF16Bank(weights: QWFPBufferSlice(buffer: buf, offset: bQ, bytes: bK + bV), n: 2 * kvDim, k: k))
        return (qW, kW, vW, qkvW, kvW)
    }

    static func packOptionalQKVBias(
        qBias: QWTensorValue?, kBias: QWTensorValue?, vBias: QWTensorValue?,
        qDim: Int, kvDim: Int, hal: QWHal, buffers: inout [any MTLBuffer]
    ) throws -> QWTensorValue? {
        guard qBias != nil || kBias != nil || vBias != nil else { return nil }
        let total = qDim + 2 * kvDim
        let buf = try allocSharedBuffer(bytes: total * 2, hal: hal, buffers: &buffers)
        let dst = buf.contents()
        memset(dst, 0, total * 2)
        withExtendedLifetime(buf) {
            if let qBias {
                withExtendedLifetime(qBias.region.buffer) {
                    dst.copyMemory(from: qBias.region.pointer.advanced(by: qBias.offset), byteCount: qDim * 2)
                }
            }
            if let kBias {
                withExtendedLifetime(kBias.region.buffer) {
                    dst.advanced(by: qDim * 2).copyMemory(from: kBias.region.pointer.advanced(by: kBias.offset), byteCount: kvDim * 2)
                }
            }
            if let vBias {
                withExtendedLifetime(vBias.region.buffer) {
                    dst.advanced(by: (qDim + kvDim) * 2).copyMemory(from: vBias.region.pointer.advanced(by: vBias.offset), byteCount: kvDim * 2)
                }
            }
        }
        return QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: buf.length), offset: 0, shape: QWTensorShape([total], .f16))
    }
}
