// DriverWeightLoading+GatedNorm.swift — Raw BF16/F16 low-rank GatedNorm loaders
// for trunk sandwich norms, MLA latent norms, and NextN MTP norms.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWHAL
import QWLoad
import QWNorm
import QWQuant

extension QWEngineDriver.WeightLoader {
    mutating func rawGatedNormTensor(_ name: String, _ elems: Int) throws -> QWTensorValue {
        let resolved = resolveName(name)
        if let pk, let io {
            let e = try pk.entry(resolved)
            guard PlaneLayout.resolve(e) == .raw, e.shape.reduce(1, *) == elems else {
                throw QWEngineDriverError.weightMissing(name, "expected raw norm plane [\(elems)]")
            }
            if e.kind == nil || e.kind == "bf16" {
                let t = try allocateWeight(QWTensorShape([elems], .bf16))
                let dstBuf = t.region.buffer
                let dstPtr = dstBuf.contents().advanced(by: t.region.base + t.offset)
                try withExtendedLifetime(dstBuf) {
                    try io.load(resolved, layout: .raw, into: dstPtr)
                }
                return t
            }
            let floats = try pk.rawBf16(resolved)
            guard floats.count == elems else {
                throw QWEngineDriverError.weightMissing(name, "shape \(floats.count) ≠ \(elems)")
            }
            let t = try allocateWeight(QWTensorShape([elems], .bf16))
            let dstPtr = t.region.buffer.contents()
                .advanced(by: t.region.base + t.offset)
                .assumingMemoryBound(to: UInt16.self)
            for idx in 0..<elems {
                dstPtr[idx] = QWQuant.f32ToBF16Bits(floats[idx])
            }
            return t
        }
        guard let st, let info = st.tensor(resolved) else {
            throw QWEngineDriverError.weightMissing(name, "missing gated norm tensor")
        }
        let total = info.elementCount ?? info.shape.reduce(1, *)
        guard total == elems else {
            throw QWEngineDriverError.weightMissing(name, "shape \(total) ≠ \(elems)")
        }
        if info.dtype == .bf16 || info.dtype == .f16 {
            let outDtype: QWDType = info.dtype == .f16 ? .f16 : .bf16
            if outDtype == .bf16 {
                let t = try allocateWeight(QWTensorShape([elems], .bf16))
                let reader = try st.reader(of: resolved)
                let dstBuf = t.region.buffer
                let dstPtr = dstBuf.contents().advanced(by: t.region.base + t.offset)
                try withExtendedLifetime(dstBuf) {
                    try reader.withBytes { raw in
                        guard raw.count >= elems * 2, let base = raw.baseAddress else {
                            throw QWEngineDriverError.weightMissing(name, "bf16 norm byte length mismatch")
                        }
                        dstPtr.copyMemory(from: base, byteCount: elems * 2)
                    }
                }
                return t
            }
        }
        let floats = try st.readFloats(resolved, expectedElementCount: elems)
        let t = try allocateWeight(QWTensorShape([elems], .bf16))
        let dstPtr = t.region.buffer.contents()
            .advanced(by: t.region.base + t.offset)
            .assumingMemoryBound(to: UInt16.self)
        for idx in 0..<elems {
            dstPtr[idx] = QWQuant.f32ToBF16Bits(floats[idx])
        }
        return t
    }

    mutating func loadGatedNorm(
        _ prefix: String,
        dim: Int,
        config: QWModelDescriptor.GatedNormConfig
    ) throws -> QWGatedNormWeights {
        let pfx = prefix.hasSuffix(".") ? prefix : (prefix + ".")
        let w = try rawGatedNormTensor(pfx + "weight", dim)
        let gu = try rawGatedNormTensor(pfx + "gate_up_projection.weight", config.rank * dim)
        let gd = try rawGatedNormTensor(pfx + "gate_down_projection.weight", dim * config.rank)
        return QWGatedNormWeights(
            weight: w,
            gateUp: gu,
            gateDown: gd,
            rank: config.rank,
            gatingWeight: config.gatingWeight,
            zeroCentered: geometry.normGammaIsPlusOne && !isMLXCheckpoint
        )
    }

    mutating func loadGatedLatentNorm(
        _ prefix: String,
        dim: Int,
        config: QWModelDescriptor.GatedNormConfig
    ) throws -> QWMLAAttnOperator.GatedLatentNorm {
        let gn = try loadGatedNorm(prefix, dim: dim, config: config)
        return QWMLAAttnOperator.GatedLatentNorm(
            weight: gn.weight,
            gateUp: gn.gateUp,
            gateDown: gn.gateDown,
            rank: gn.rank,
            gatingWeight: gn.gatingWeight,
            zeroCentered: gn.zeroCentered
        )
    }

    mutating func loadLayerNorms(
        _ blk: String,
        geometry: QWModelGeometry
    ) throws -> (
        ln1: QWTensorValue,
        ln2: QWTensorValue,
        gated: QWEngineDriver.GatedLayerNorms?,
        postSelfAttn: QWTensorValue?,
        postFFN: QWTensorValue?
    ) {
        let h = geometry.hidden
        guard let gn = geometry.gatedNormConfig else {
            let ln1Candidates = [
                blk + "operator_norm.weight",
                blk + "input_layernorm.weight",
                blk + "attn_norm.weight"
            ]
            let ln2Candidates = [
                blk + "pre_feedforward_layernorm.weight",
                blk + "ffn_norm.weight",
                blk + "mlp_norm.weight",
                blk + "post_attention_layernorm.weight"
            ]
            let ln1Name = ln1Candidates.first(where: { hasTensor($0) }) ?? (blk + "input_layernorm.weight")
            let ln2Name = ln2Candidates.first(where: { hasTensor($0) }) ?? (blk + "post_attention_layernorm.weight")
            let ln1 = try f16wNorm(ln1Name, h)
            let ln2 = try f16wNorm(ln2Name, h)
            guard geometry.useSandwichNorm else {
                return (ln1, ln2, nil, nil, nil)
            }
            let postAttnCandidates = [
                blk + "post_operator_norm.weight",
                blk + "post_self_attn_layernorm.weight",
                blk + "self_attn.post_proj_norm.weight",
                blk + "post_attention_layernorm.weight"
            ]
            let postFFNCandidates = [
                blk + "post_ffn_norm.weight",
                blk + "post_feedforward_layernorm.weight",
                blk + "mlp.combine_output_norm.weight",
                blk + "mlp.post_fc2_norm.weight"
            ]
            let postAttnName = postAttnCandidates.first(where: { hasTensor($0) }) ?? postAttnCandidates[0]
            let postFFNName = postFFNCandidates.first(where: { hasTensor($0) }) ?? postFFNCandidates[0]
            let postSelfAttn = try f16wNorm(postAttnName, h)
            let postFFN = try f16wNorm(postFFNName, h)
            return (ln1, ln2, nil, postSelfAttn, postFFN)
        }
        let input = try loadGatedNorm(blk + "input_layernorm.", dim: h, config: gn)
        let postSelfAttn = geometry.useSandwichNorm
            ? try loadGatedNorm(blk + "post_self_attn_layernorm.", dim: h, config: gn)
            : input
        let postAttn = try loadGatedNorm(blk + "post_attention_layernorm.", dim: h, config: gn)
        let postFFN = geometry.useSandwichNorm
            ? try loadGatedNorm(blk + "post_feedforward_layernorm.", dim: h, config: gn)
            : postAttn
        let bundle = QWEngineDriver.GatedLayerNorms(
            input: input,
            postSelfAttn: postSelfAttn,
            postAttn: postAttn,
            postFFN: postFFN
        )
        return (input.weight, postAttn.weight, bundle, nil, nil)
    }

    mutating func loadFinalNormBundle(
        geometry: QWModelGeometry
    ) throws -> (norm: QWTensorValue, gated: QWGatedNormWeights?) {
        let h = geometry.hidden
        guard let gn = geometry.gatedNormConfig else {
            return (try finalNorm(h), nil)
        }
        let fg = try loadGatedNorm(QWEngineDriver.P + "norm.", dim: h, config: gn)
        return (fg.weight, fg)
    }
}
