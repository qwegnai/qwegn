// QWWeightBasis.swift — the basis a model's weights are quantised in.
//
// The engine's own weights are quantised ROTATED; an MLX affine
// checkpoint's planes are not. The activations must be in the same basis as
// the weights they meet, so the basis is a MODEL property, never a
// per-tensor one. The design, and why the basis is a build-time switch, are
// in specs/02-qwhal.md.

public enum QWWeightBasis: String, Sendable, Hashable, Codable {
    /// `Block_HQ4_G32`: the weights carry the rotation, and the activations
    /// are rotated to match.
    case rotated
    /// The size-preserving affine formats (`Block_AQ{b}_G{G}`): the weights
    /// are quantised as they are, and the activations stay in the standard
    /// basis.
    case standard

    /// Whether this basis rotates the activations. The Metal side reads the
    /// same fact from the metallib it was built with, and the two must never
    /// disagree: one says what the weights are, the other what the kernels do.
    public var rotatesActivations: Bool { self == .rotated }

    /// The metallib that carries this basis: the basis is a build-time
    /// property of the library, not a runtime switch (specs/02-qwhal.md).
    public func metallibFileName(metal4: Bool) -> String {
        switch (self, metal4) {
        case (.rotated, true): return "kernel.metallib"
        case (.standard, true): return "kernel_std.metallib"
        case (.rotated, false): return "kernel_m3.metallib"
        case (.standard, false): return "kernel_m3_std.metallib"
        }
    }

    public var metallibFileName: String { metallibFileName(metal4: true) }
}

/// Per-plane container spec used when dense MLP projections differ from attention.
public struct QWPlaneQuantSpec: Sendable, Hashable {
    public let bits: Int
    public let groupSize: Int
    public let isIncumbent: Bool
    public let isSHVQ: Bool

    public init(bits: Int, groupSize: Int, isIncumbent: Bool = false, isSHVQ: Bool = false) {
        self.bits = bits
        self.groupSize = groupSize
        self.isIncumbent = isIncumbent
        self.isSHVQ = isSHVQ
    }
}

/// The container the engine holds a model's weights in. The two differ in
/// more than their size: they hold their weights in different BASES, and
/// the activations have to be in the same basis as the weights they meet.
public enum QWWeightFormat: Sendable, Hashable {
    /// The engine's own container: `Block_HQ4_G32`, twenty bytes per group
    /// of thirty-two — five bytes per weight — with the weights in the
    /// ROTATED basis. A checkpoint the engine inflates lands here: the
    /// inflation re-quantises the dequantised weights, and the quantiser
    /// rotates them.
    case hq4G32
    /// Rotated `Block_AQ{b}_G{G}` or `SHVQ{b}_G{G}` container in a `.qwp` pack when the dense or
    /// expert `(bits, group)` pair or container layout differs from the incumbent `(4, 32)`.
    case hqBlock(bits: Int, groupSize: Int, expertBits: Int? = nil, expertGroupSize: Int? = nil,
                 denseIncumbent: Bool = false, expertIncumbent: Bool = false,
                 expertDownBits: Int? = nil, expertDownGroupSize: Int? = nil,
                 expertDownIncumbent: Bool? = nil,
                 denseSHVQ: Bool = false, expertSHVQ: Bool = false,
                 expertDownSHVQ: Bool? = nil,
                 denseMLP: QWPlaneQuantSpec? = nil,
                 denseMLPDown: QWPlaneQuantSpec? = nil)
    /// The size-preserving affine container: `Block_AQ{b}_G{G}`, the
    /// checkpoint's own bytes, with the weights in the STANDARD basis. An
    /// MLX affine checkpoint's planes carry no rotation, so a checkpoint
    /// kept in its own bytes is a model whose activations must NOT be
    /// rotated to match.
    case nativeAffine(bits: Int, groupSize: Int)
    /// Inkling-2 mixed native FP container: BF16 dense trunk/controllers with
    /// native NVFP4 (4-bit g16 E4M3FN) and MXFP8 (8-bit g32 E8M0) routed experts
    /// in the STANDARD basis.
    case nativeMixedFP(denseBits: Int, nvfp4Layers: Int, mxfp8Layers: Int)

    /// The basis the weights in this container are quantised in, and so the
    /// basis the activations must be in.
    public var basis: QWWeightBasis {
        switch self {
        case .hq4G32, .hqBlock: return .rotated
        case .nativeAffine, .nativeMixedFP: return .standard
        }
    }

    /// The bits one weight takes, header included.
    public var bits: Int {
        switch self {
        case .hq4G32: return 4
        case .hqBlock(let bits, _, _, _, _, _, _, _, _, _, _, _, _, _): return bits
        case .nativeAffine(let bits, _): return bits
        case .nativeMixedFP(let denseBits, _, _): return denseBits
        }
    }

    /// The group one scale and one bias cover.
    public var groupSize: Int {
        switch self {
        case .hq4G32: return 32
        case .hqBlock(_, let groupSize, _, _, _, _, _, _, _, _, _, _, _, _): return groupSize
        case .nativeAffine(_, let groupSize): return groupSize
        case .nativeMixedFP(_, let nvfp4Layers, _): return nvfp4Layers > 0 ? 16 : 32
        }
    }

    /// The bits one routed expert gate/up weight takes.
    public var expertBits: Int {
        switch self {
        case .hqBlock(let bits, _, let eb, _, _, _, _, _, _, _, _, _, _, _): return eb ?? bits
        case .nativeMixedFP(_, let nvfp4Layers, _): return nvfp4Layers > 0 ? 4 : 8
        default: return bits
        }
    }

    /// The group one scale and one bias cover in routed expert gate/up weights.
    public var expertGroupSize: Int {
        switch self {
        case .hqBlock(_, let groupSize, _, let eg, _, _, _, _, _, _, _, _, _, _): return eg ?? groupSize
        default: return groupSize
        }
    }

    /// The bits one routed expert down_proj weight takes.
    public var expertDownBits: Int {
        switch self {
        case .hqBlock(let bits, _, let eb, _, _, _, let edb, _, _, _, _, _, _, _): return edb ?? eb ?? bits
        default: return expertBits
        }
    }

    /// The group one scale and one bias cover in routed expert down_proj weights.
    public var expertDownGroupSize: Int {
        switch self {
        case .hqBlock(_, let groupSize, _, let eg, _, _, _, let edg, _, _, _, _, _, _): return edg ?? eg ?? groupSize
        default: return expertGroupSize
        }
    }

    /// Whether dense 2D weights use the incumbent `Block_HQ4_G32` container.
    public var denseIsIncumbentContainer: Bool {
        switch self {
        case .hq4G32: return true
        case .hqBlock(_, _, _, _, let denseIncumbent, _, _, _, _, _, _, _, _, _): return denseIncumbent
        case .nativeAffine, .nativeMixedFP: return false
        }
    }

    /// Whether routed expert gate/up weights use the incumbent `Block_HQ4_G32` container.
    public var expertIsIncumbentContainer: Bool {
        switch self {
        case .hq4G32: return true
        case .hqBlock(_, _, _, _, _, let expertIncumbent, _, _, _, _, _, _, _, _): return expertIncumbent
        case .nativeAffine, .nativeMixedFP: return false
        }
    }

    /// Whether routed expert down_proj weights use the incumbent `Block_HQ4_G32` container.
    public var expertDownIsIncumbentContainer: Bool {
        switch self {
        case .hq4G32: return true
        case .hqBlock(_, _, _, _, _, let expertIncumbent, _, _, let edInc, _, _, _, _, _): return edInc ?? expertIncumbent
        case .nativeAffine, .nativeMixedFP: return false
        }
    }

    /// Whether dense 2D weights use `SHVQ{2,3,4}_G{32,64,128,256}` blocks.
    public var denseIsSHVQ: Bool {
        if case .hqBlock(_, _, _, _, _, _, _, _, _, let ds, _, _, _, _) = self { return ds }
        return false
    }

    /// Whether routed expert gate/up weights use `SHVQ{2,3,4}_G{32,64,128,256}` blocks.
    public var expertIsSHVQ: Bool {
        if case .hqBlock(_, _, _, _, _, _, _, _, _, _, let es, _, _, _) = self { return es }
        return false
    }

    /// Whether routed expert down_proj weights use `SHVQ{2,3,4}_G{32,64,128,256}` blocks.
    public var expertDownIsSHVQ: Bool {
        if case .hqBlock(_, _, _, _, _, _, _, _, _, _, let es, let eds, _, _) = self { return eds ?? es }
        return false
    }

    /// Container spec for dense MLP gate/up projections (defaults to dense attention spec).
    public var denseMLPSpec: QWPlaneQuantSpec {
        if case .hqBlock(_, _, _, _, _, _, _, _, _, _, _, _, let m, _) = self, let m { return m }
        return QWPlaneQuantSpec(bits: bits, groupSize: groupSize,
                                isIncumbent: denseIsIncumbentContainer, isSHVQ: denseIsSHVQ)
    }

    /// Container spec for dense MLP down projections (defaults to `denseMLPSpec`).
    public var denseMLPDownSpec: QWPlaneQuantSpec {
        if case .hqBlock(_, _, _, _, _, _, _, _, _, _, _, _, _, let md) = self, let md { return md }
        return denseMLPSpec
    }

    /// Whether this container is the size-preserving family.
    public var isNativeAffine: Bool {
        if case .nativeAffine = self { return true }
        return false
    }

    /// Whether dense 2D weights use `qwg_*_aq*` / `qwg_*_shvq*` kernels instead of `qwg_*_q4g_*`.
    public var usesDenseAQKernels: Bool {
        !denseIsIncumbentContainer
    }

    private static func formatTag(bits: Int, group: Int, isSHVQ: Bool) -> String {
        isSHVQ ? "SHVQ\(bits)_G\(group)" : "HQ\(bits)_G\(group)"
    }

    /// The container's name: the incumbent's `HQ4_G32`, or the family's.
    public var name: String {
        switch self {
        case .hq4G32: return "HQ4_G32"
        case .hqBlock(let bits, let groupSize, let eb, let eg, _, _, let edb, let edg, _,
                      let ds, let es, let eds, let dMlp, let dMlpDn):
            let expB = eb ?? bits, expG = eg ?? groupSize
            let downB = edb ?? expB, downG = edg ?? expG
            let downS = eds ?? es
            let dTag = Self.formatTag(bits: bits, group: groupSize, isSHVQ: ds)
            let eTag = Self.formatTag(bits: expB, group: expG, isSHVQ: es)
            let dnTag = Self.formatTag(bits: downB, group: downG, isSHVQ: downS)
            var out = dTag
            if let m = dMlp {
                let mTag = Self.formatTag(bits: m.bits, group: m.groupSize, isSHVQ: m.isSHVQ)
                let md = dMlpDn ?? m
                let mdTag = Self.formatTag(bits: md.bits, group: md.groupSize, isSHVQ: md.isSHVQ)
                if mdTag != mTag {
                    out += "+MLP\(mTag)/\(mdTag)"
                } else if mTag != dTag {
                    out += "+MLP\(mTag)"
                }
            } else if let md = dMlpDn {
                let mdTag = Self.formatTag(bits: md.bits, group: md.groupSize, isSHVQ: md.isSHVQ)
                if mdTag != dTag {
                    out += "+MLP\(dTag)/\(mdTag)"
                }
            }
            if dnTag != eTag {
                out += "+Exp\(eTag)/\(dnTag)"
            } else if eTag != dTag {
                out += "+Exp\(eTag)"
            }
            return out
        case .nativeAffine(let bits, let groupSize): return "AQ\(bits)_G\(groupSize)"
        case .nativeMixedFP(let denseBits, let nvfp4Layers, let mxfp8Layers):
            if nvfp4Layers > 0 && mxfp8Layers > 0 { return "BF\(denseBits)+NVFP4/MXFP8" }
            if nvfp4Layers > 0 { return "BF\(denseBits)+NVFP4" }
            if mxfp8Layers > 0 { return "BF\(denseBits)+MXFP8" }
            return "BF\(denseBits)"
        }
    }

    private static func shvqPayloadBytes(bits: Int, group: Int) -> Int {
        bits == 15 ? (group * 3) / 16 : (group * bits) / 8
    }

    private static func blockRowBytes(k: Int, bits: Int, group: Int, isSHVQ: Bool) -> Int {
        let pay = isSHVQ ? shvqPayloadBytes(bits: bits, group: group) : (group * bits / 8)
        return (k / group) * (pay + (isSHVQ ? 2 : 4))
    }

    /// The bytes one row of `k` weights takes in this container.
    public func rowBytes(k: Int) -> Int {
        switch self {
        case .hq4G32:
            return (k / 32) * 20
        case .hqBlock(let bits, let groupSize, _, _, _, _, _, _, _, let ds, _, _, _, _):
            return Self.blockRowBytes(k: k, bits: bits, group: groupSize, isSHVQ: ds)
        case .nativeAffine(let bits, let groupSize):
            return (k / groupSize) * (groupSize * bits / 8 + 4)
        case .nativeMixedFP(let denseBits, _, _):
            return k * (denseBits / 8)
        }
    }

    /// The bytes one row of `k` dense MLP gate/up weights takes in this container.
    public func denseMLPRowBytes(k: Int) -> Int {
        guard case .hqBlock(_, _, _, _, _, _, _, _, _, _, _, _, let m, let md) = self,
              (m != nil || md != nil) else {
            return rowBytes(k: k)
        }
        let s = denseMLPSpec
        return Self.blockRowBytes(k: k, bits: s.bits, group: s.groupSize, isSHVQ: s.isSHVQ)
    }

    /// The bytes one row of `k` dense MLP down_proj weights takes in this container.
    public func denseMLPDownRowBytes(k: Int) -> Int {
        guard case .hqBlock(_, _, _, _, _, _, _, _, _, _, _, _, let m, let md) = self,
              (m != nil || md != nil) else {
            return rowBytes(k: k)
        }
        let s = denseMLPDownSpec
        return Self.blockRowBytes(k: k, bits: s.bits, group: s.groupSize, isSHVQ: s.isSHVQ)
    }

    /// The bytes one row of `k` routed expert gate/up weights takes in this container.
    public func expertRowBytes(k: Int) -> Int {
        if case .nativeMixedFP(_, let nvfp4Layers, _) = self {
            return nvfp4Layers > 0 ? (k / 2 + k / 16) : (k + k / 32)
        }
        let b = expertBits
        let g = expertGroupSize
        let pay = expertIsSHVQ ? Self.shvqPayloadBytes(bits: b, group: g) : (g * b / 8)
        return (k / g) * (pay + (expertIsSHVQ ? 2 : 4))
    }

    /// The bytes one row of `k` routed expert down_proj weights takes in this container.
    public func expertDownRowBytes(k: Int) -> Int {
        if case .nativeMixedFP(_, let nvfp4Layers, _) = self {
            return nvfp4Layers > 0 ? (k / 2 + k / 16) : (k + k / 32)
        }
        let b = expertDownBits
        let g = expertDownGroupSize
        let pay = expertDownIsSHVQ ? Self.shvqPayloadBytes(bits: b, group: g) : (g * b / 8)
        return (k / g) * (pay + (expertDownIsSHVQ ? 2 : 4))
    }

    private static func containerBpw(bits: Int, group: Int, isSHVQ: Bool) -> Double {
        let payBits = isSHVQ ? (bits == 15 ? (group * 3) / 2 : group * bits) : (group * bits)
        let hdrBits = isSHVQ ? 16 : 32
        return Double(payBits + hdrBits) / Double(max(1, group))
    }

    /// Effective bits per weight across dense and routed expert planes.
    public func effectiveBitsPerWeight(geometry: QWModelGeometry? = nil) -> Double {
        if case .nativeMixedFP(let denseBits, let nvfp4Layers, let mxfp8Layers) = self {
            let denseBpw = Double(denseBits)
            guard let g = geometry, g.numExperts > 0 else {
                let totalL = max(1, nvfp4Layers + mxfp8Layers)
                return (Double(nvfp4Layers) * 4.5 + Double(mxfp8Layers) * 8.25) / Double(totalL)
            }
            let numLayers = max(1, g.numLayers)
            let moeW = Double(g.numExperts) * 3.0 * Double(g.moeIntermediate) * Double(g.hidden)
            let nvWeights = Double(nvfp4Layers) * moeW
            let mxWeights = Double(mxfp8Layers) * moeW
            let denseLayers = max(0, numLayers - nvfp4Layers - mxfp8Layers)
            let denseExpWeights = Double(denseLayers) * moeW
            let qDim = g.qHeads * g.headDim
            let kvDim = g.kvHeads * g.headDim
            let attnWeightsPerLayer = Double(2 * qDim + 2 * kvDim + qDim) * Double(g.hidden)
            let denseWeights = Double(2 * g.vocab * g.hidden) + Double(numLayers) * attnWeightsPerLayer + denseExpWeights
            let total = max(1.0, denseWeights + nvWeights + mxWeights)
            return (denseWeights * denseBpw + nvWeights * 4.5 + mxWeights * 8.25) / total
        }
        let denseBpw = Self.containerBpw(bits: bits, group: groupSize, isSHVQ: denseIsSHVQ)
        let mGuSpec = denseMLPSpec
        let mDnSpec = denseMLPDownSpec
        let mlpGuBpw = Self.containerBpw(bits: mGuSpec.bits, group: mGuSpec.groupSize, isSHVQ: mGuSpec.isSHVQ)
        let mlpDnBpw = Self.containerBpw(bits: mDnSpec.bits, group: mDnSpec.groupSize, isSHVQ: mDnSpec.isSHVQ)
        let hasMixedDenseMLP = (mlpGuBpw != denseBpw || mlpDnBpw != denseBpw)
        let expGuBpw = Self.containerBpw(bits: expertBits, group: expertGroupSize, isSHVQ: expertIsSHVQ)
        let expDnBpw = Self.containerBpw(bits: expertDownBits, group: expertDownGroupSize, isSHVQ: expertDownIsSHVQ)
        let hasMixedExp = (expGuBpw != denseBpw || expDnBpw != denseBpw)
        guard let g = geometry else { return denseBpw }
        if g.numExperts > 0 && hasMixedExp && !hasMixedDenseMLP {
            let nMoe = max(1, (0..<g.numLayers).filter { g.isMoELayer($0) }.count)
            let routedDim = (g.moeLatentSize.flatMap { $0 > 0 ? $0 : nil }) ?? g.hidden
            let guWeights = Double(nMoe) * Double(g.numExperts) * 2.0 * Double(g.moeIntermediate) * Double(routedDim)
            let dnWeights = Double(nMoe) * Double(g.numExperts) * Double(routedDim) * Double(g.moeIntermediate)
            let densePerLayer = Double(4 * g.hidden * g.hidden + 3 * g.hidden * max(g.intermediate, g.sharedExpertIntermediate))
            let denseWeights = Double(g.vocab * g.hidden) + Double(g.numLayers) * densePerLayer
            let totalWeights = max(1.0, denseWeights + guWeights + dnWeights)
            return (denseWeights * denseBpw + guWeights * expGuBpw + dnWeights * expDnBpw) / totalWeights
        }
        guard hasMixedDenseMLP || (g.numExperts > 0 && hasMixedExp) else {
            return denseBpw
        }
        let nDense = Double((0..<g.numLayers).filter { !g.isMoELayer($0) }.count)
        let nMoe = Double((0..<g.numLayers).filter { g.isMoELayer($0) }.count)
        let qOut = Double(g.qProjOut)
        let kvOut = Double(2 * g.kvHeads * g.headDim)
        let oIn = Double(g.qHeads * g.headDim)
        let attnPerLayer = (qOut + kvOut + oIn) * Double(g.hidden)
        let sharedPerMoe = Double(3 * g.hidden * g.sharedExpertIntermediate)
        let denseAttnWeights = Double(g.vocab * g.hidden) + Double(g.numLayers) * attnPerLayer + nMoe * sharedPerMoe
        let denseMlpGuWeights = nDense * 2.0 * Double(g.intermediate) * Double(g.hidden)
        let denseMlpDnWeights = nDense * Double(g.hidden) * Double(g.intermediate)
        let routedDim = (g.moeLatentSize.flatMap { $0 > 0 ? $0 : nil }) ?? g.hidden
        let expGuWeights = nMoe * Double(g.numExperts) * 2.0 * Double(g.moeIntermediate) * Double(routedDim)
        let expDnWeights = nMoe * Double(g.numExperts) * Double(routedDim) * Double(g.moeIntermediate)
        let total = max(1.0, denseAttnWeights + denseMlpGuWeights + denseMlpDnWeights + expGuWeights + expDnWeights)
        return (denseAttnWeights * denseBpw
                + denseMlpGuWeights * mlpGuBpw
                + denseMlpDnWeights * mlpDnBpw
                + expGuWeights * expGuBpw
                + expDnWeights * expDnBpw) / total
    }
}
