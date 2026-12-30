// QWAdmission.swift — Dense working-set admission planner (Qwen3.8-27B, qwen3_5).
// Computes explicit working-set budgets from QWModelDescriptor fields
// (model resident bytes, KV, GDN state, and scratch) with deterministic safe failure.

import Foundation
#if canImport(Darwin)
import Darwin
#endif

/// HQ4_G32_M5 plane geometry shared by admission and the pack reader (QWQuant aliases it).
public enum QWHQ4Layout {
    public static let group = 32
    public static let blockBytes = 20
}

/// KV storage dtype widths (`f16` = 2 B, `q8` = 1 B, `q4` = 0.5 B).
public enum QWAdmissionDtype: Sendable {
    case f16, q8, q4
    public var bytesPerParam: Int { switch self { case .f16: 2; case .q8, .q4: 1 } }
    public func kvBytes(elements: Int) -> Int {
        switch self { case .f16: elements * 2; case .q8: elements; case .q4: elements / 2 }
    }
}

public enum QWAdmissionError: Error, CustomStringConvertible, Equatable {
    case bad(String)
    public var description: String {
        switch self { case .bad(let s): return "QWAdmission: \(s)" }
    }
}

/// Deterministic working-set admission plan for one or more sequences.
public struct QWAdmissionPlan: Sendable, Equatable {
    public struct Components: Sendable, Equatable, CustomStringConvertible {
        public let modelResidentBytes: Int
        public let kvBytes: Int
        public let gdnStateBytes: Int
        public let scratchBytes: Int
        public var total: Int { modelResidentBytes + kvBytes + gdnStateBytes + scratchBytes }
        public var description: String {
            "model \(modelResidentBytes) kv \(kvBytes) gdn \(gdnStateBytes) scratch \(scratchBytes) → TOTAL \(total)"
        }
    }

    public let descriptor: QWModelDescriptor
    public let components: Components
    public let workingSetCapBytes: Int
    public let contextTokens: Int
    public let kvDtype: QWAdmissionDtype
    public let scratchPerSeq: Int
    public let mzfMode: QWMZFMode
    public let isMetal4TensorCapable: Bool
    public let supportsSimdgroupMMA: Bool
    public let m1m4UMAPromoted: Bool

    public var headroomBytes: Int { workingSetCapBytes - components.total }

    /// Binary admission for the current configuration: fit iff headroom >= 0.
    public func admit() -> QWAdmissionVerdict {
        headroomBytes >= 0 ? .admitted(headroomBytes: headroomBytes)
                           : .refused(shortByBytes: -headroomBytes)
    }

    /// Marginal admission: checks whether one additional sequence fits in headroom.
    public func admitAnotherSequence() -> QWAdmissionVerdict {
        let s = Self.perSequenceStateBytes(descriptor: descriptor,
                                           kvDtype: kvDtype,
                                           contextTokens: contextTokens,
                                           scratchPerSeq: scratchPerSeq,
                                           mzfMode: resolvedMZFMode,
                                           isMetal4TensorCapable: isMetal4TensorCapable,
                                           supportsSimdgroupMMA: supportsSimdgroupMMA,
                                           m1m4UMAPromote: m1m4UMAPromoted)
        let per = s.kv + s.gdn + s.scratch
        return per <= headroomBytes ? .admitted(headroomBytes: headroomBytes - per)
                                    : .refused(shortByBytes: per - headroomBytes)
    }

    /// Build the admission plan from descriptor-derived component formulas.
    public init(descriptor: QWModelDescriptor,
                contextTokens: Int,
                kvDtype: QWAdmissionDtype = .q4,
                scratchPerSeq: Int,
                workingSetCapBytes: Int,
                loadVision: Bool = false,
                streamNgrams: Bool = true,
                mzfMode: QWMZFMode = .auto,
                isMetal4TensorCapable: Bool = false,
                supportsSimdgroupMMA: Bool = false) throws {
        guard contextTokens > 0, scratchPerSeq >= 0, workingSetCapBytes > 0 else {
            throw QWAdmissionError.bad("admission: contextTokens/scratch/cap must be positive (scratch ≥ 0)")
        }
        let model = try Self.modelResidentBytes(
            descriptor: descriptor, loadVision: loadVision, streamNgrams: streamNgrams)
        let basePerSeq = Self.perSequenceStateBytes(descriptor: descriptor,
                                                    kvDtype: kvDtype,
                                                    contextTokens: contextTokens,
                                                    scratchPerSeq: scratchPerSeq,
                                                    mzfMode: mzfMode,
                                                    isMetal4TensorCapable: isMetal4TensorCapable,
                                                    supportsSimdgroupMMA: supportsSimdgroupMMA,
                                                    m1m4UMAPromote: false)
        let baseTotal = model + basePerSeq.kv + basePerSeq.gdn + basePerSeq.scratch
        let canPromoteM1M4 = !isMetal4TensorCapable && supportsSimdgroupMMA && mzfMode == .auto
            && baseTotal > workingSetCapBytes
        let promotedPerSeq = canPromoteM1M4
            ? Self.perSequenceStateBytes(descriptor: descriptor,
                                         kvDtype: kvDtype,
                                         contextTokens: contextTokens,
                                         scratchPerSeq: scratchPerSeq,
                                         mzfMode: .auto,
                                         isMetal4TensorCapable: false,
                                         supportsSimdgroupMMA: true,
                                         m1m4UMAPromote: true)
            : basePerSeq
        let promoted = canPromoteM1M4 && promotedPerSeq.kv < basePerSeq.kv
        let perSeq = promoted ? promotedPerSeq : basePerSeq
        self.descriptor = descriptor
        self.contextTokens = contextTokens
        self.kvDtype = kvDtype
        self.scratchPerSeq = scratchPerSeq
        self.workingSetCapBytes = workingSetCapBytes
        self.mzfMode = mzfMode
        self.isMetal4TensorCapable = isMetal4TensorCapable
        self.supportsSimdgroupMMA = supportsSimdgroupMMA
        self.m1m4UMAPromoted = promoted
        self.components = Components(
            modelResidentBytes: model,
            kvBytes: perSeq.kv, gdnStateBytes: perSeq.gdn, scratchBytes: perSeq.scratch)
    }

    /// Effective MZF-KV mode resolved for the descriptor's primary sparse-attention operator.
    public var resolvedMZFMode: QWMZFMode {
        Self.resolvedMZFMode(
            descriptor: descriptor, requested: mzfMode,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            m1m4UMAPromote: m1m4UMAPromoted,
            maxContext: contextTokens
        )
    }

    /// Stable report dictionary for CLI and ledger comparison.
    public func report() -> [String: Any] {
        [
            "model": descriptor.family.rawValue,
            "resolved_mzf_mode": resolvedMZFMode.rawValue,
            "components": [
                "model_resident_bytes": components.modelResidentBytes,
                "kv_bytes": components.kvBytes,
                "gdn_state_bytes": components.gdnStateBytes,
                "scratch_bytes": components.scratchBytes,
                "total_bytes": components.total,
            ],
            "working_set_cap_bytes": workingSetCapBytes,
            "headroom_bytes": headroomBytes,
            "admit": admit() == .admitted(headroomBytes: headroomBytes),
        ]
    }

    /// Resolves the effective MZF-KV mode matching `perSequenceStateBytes` for a given chip tier.
    public static func resolvedMZFMode(
        descriptor d: QWModelDescriptor,
        requested mzfMode: QWMZFMode,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        m1m4UMAPromote: Bool = false,
        maxContext: Int? = nil
    ) -> QWMZFMode {
        QWMZFPolicy.resolvedMode(
            descriptor: d,
            requested: mzfMode,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            m1m4UMAPromote: m1m4UMAPromote,
            maxContext: maxContext
        )
    }

    // MARK: - Component Formulas

    /// Resident weights of the model: HQ4_G32_M5 for standard dense/MoE models, and
    /// config-derived mixed-precision (`HQ8_G32` trunk + `SHVQ` routed experts) for hybrid HCA / Latent-MoE models.
    public static func modelResidentBytes(
        descriptor d: QWModelDescriptor,
        loadVision: Bool = false,
        streamNgrams: Bool = true
    ) throws -> Int {
        var extra = 0
        if loadVision, let vis = d.visionTowerConfig {
            let vh = vis.hidden
            let vi = vis.intermediate
            let patchElems = 3 * vis.patch * vis.patch * max(1, vis.temporal) * vh
            let posElems = vis.numPosEmbeds * vh
            let layerElems = vis.depth * (4 * vh * vh + 2 * vh * vi + 4 * vh)
            let mergeH = vis.mergerIntermediateDim ?? (vh * vis.merge * vis.merge)
            let projElems = vh * vis.merge * vis.merge * mergeH + mergeH * vis.outDim
            extra += (patchElems + posElems + layerElems + projElems) * 2
        }
        if !streamNgrams, let eng = d.engramConfig {
            let rowBytes = max(1, (eng.headDim / 32) * 10)
            extra += eng.numEmbeddings.reduce(0, +) * rowBytes
        }
        if case .recurrentLoop(_, let ink) = d.executionTopology, ink != nil {
            return inkling2ModelResidentBytes(descriptor: d)
        }
        if let wr = d.wideResidualConfig {
            return wideResidualModelResidentBytes(descriptor: d, wr: wr) + extra
        }
        let hcaLayers = d.compressedAttentionLayers.count
        if hcaLayers > 0 || d.moeLatentSize != nil || d.hybridMLAConfig != nil
            || (d.mlaConfig != nil && !d.mlaUseNoPE) {
            return try hybridModelResidentBytes(descriptor: d) + extra
        }
        let hq4 = { (elems: Int) in elems / QWHQ4Layout.group * QWHQ4Layout.blockBytes }
        var t = 0
        t += hq4(d.vocab * d.hidden) * 2
        let attnLayers = (0..<d.numLayers).filter { d.isFullAttention($0) }
        let gdnLayers = d.linearAttentionLayers.count
        t += hq4(attnLayers.count * (d.qProjOut * d.hidden
                                     + 2 * d.kvHeads * d.headDim * d.hidden
                                     + d.qHeads * d.headDim * d.hidden))
        t += hq4(gdnLayers * gdnLayerWeightElems(d))
        let mlpPerLayerElems: Int
        if let numE = d.numExperts, let moeI = d.moeIntermediate {
            let denseLayers = min(d.numLayers, max(0, d.firstKDenseReplace))
            let moeLayers = d.numLayers - denseLayers
            let denseI = d.denseIntermediate ?? moeI
            let sharedI = d.sharedExpertIntermediate ?? 0
            t += hq4(denseLayers * 3 * (denseI * d.hidden))
            t += hq4(moeLayers * 3 * ((numE * moeI + sharedI) * d.hidden))
            mlpPerLayerElems = 3 * ((numE * moeI + sharedI) * d.hidden)
        } else if let mlpI = d.denseIntermediate {
            t += hq4(d.numLayers * 3 * (mlpI * d.hidden))
            mlpPerLayerElems = 3 * (mlpI * d.hidden)
        } else {
            throw QWAdmissionError.bad("admission: descriptor has neither dense nor MoE MLP intermediate size")
        }
        let mtpBlock = d.qProjOut * d.hidden + 2 * d.kvHeads * d.headDim * d.hidden
            + d.qHeads * d.headDim * d.hidden + mlpPerLayerElems + 2 * d.hidden * d.hidden
        t += hq4(d.mtpLayers * mtpBlock)
        if let hc = d.hcCount, hc > 1 {
            let lowrank = d.hcLowrank ?? 320
            t += hq4(2 * d.numLayers * 2 * hc * d.hidden * lowrank)
            if let ixH = d.indexerHeads, let ixD = d.indexerHeadDim {
                t += hq4(attnLayers.count * (ixH * ixD + ixD) * d.hidden)
            }
            if !d.pleModuleIndices.isEmpty,
               let ngramBase = d.ngramVocabSizeBase, ngramBase > 0,
               let pleDim = d.pleEmbedDim, pleDim > 0 {
                let tableCount = max(1, (d.ngramSize ?? 3) - 1) * max(1, d.headsPerNgram ?? 8)
                let subDim = max(32, pleDim / tableCount)
                let rowBytes = max(1, (subDim / 32) * 18)
                t += ngramBase * tableCount * rowBytes
            }
        }
        return t + extra
    }

    private static func gdnLayerWeightElems(_ d: QWModelDescriptor) -> Int {
        let base = d.gdnQKVChannels * d.hidden
            + d.gdnConvKernel * d.gdnQKVChannels
            + d.hidden * d.gdnVHeads * d.gdnHeadDim
        if d.gdnVectorDecay {
            if let kda = d.kdaConfig, kda.isFullRank {
                return base + (2 * d.gdnZChannels + d.gdnVHeads) * d.hidden
            }
            let lr = d.gdnLowRankDim ?? d.gdnHeadDim
            return base + (2 * lr + d.gdnVHeads) * d.hidden + 2 * d.gdnZChannels * lr
        }
        return base + (d.gdnZChannels + 2 * d.gdnVHeads) * d.hidden
    }

    private static func hybridModelResidentBytes(descriptor d: QWModelDescriptor) throws -> Int {
        let hq8 = { (elems: Int) in (elems / 32) * 36 }
        let parseExpertBlock = { (tag: String?, fallbackBits: Int) -> (group: Int, blockBytes: Int) in
            if let raw = tag?.lowercased() {
                if raw.hasPrefix("w4a8") || raw.hasPrefix("w8a8") {
                    let bits = raw.hasPrefix("w4a8") ? 4 : 8
                    let rest = raw.replacingOccurrences(of: "_", with: "")
                    let parts = rest.split(separator: "g")
                    let group = (parts.count == 2 ? Int(parts[1]) : nil) ?? 128
                    return (group, 4 + (group * bits) / 8)
                }
                if raw.hasPrefix("aq4") || raw.hasPrefix("aq8") {
                    let bits = raw.hasPrefix("aq4") ? 4 : 8
                    let rest = raw.replacingOccurrences(of: "_", with: "")
                    let parts = rest.split(separator: "g")
                    let group = (parts.count == 2 ? Int(parts[1]) : nil) ?? 128
                    return (group, 4 + (group * bits) / 8)
                }
                if raw.hasPrefix("shvq") {
                    let suffix = raw.dropFirst(4).replacingOccurrences(of: "_", with: "")
                    let parts = suffix.split(separator: "g")
                    if parts.count == 2, let bits = Int(parts[0]), let group = Int(parts[1]),
                       group > 0, group % 32 == 0,
                       bits == 1 || bits == 15 || (2...4).contains(bits) {
                        let payload = bits == 15 ? (group * 3) / 16 : (group * bits) / 8
                        return (group, 2 + payload)
                    }
                }
            }
            if d.quantization?.method?.lowercased() == "compressed-tensors"
                || (d.quantization?.bits == 4 && d.quantization?.groupSize == 128) {
                return (128, 68)
            }
            let fallbackPayload = fallbackBits == 15 ? (64 * 3) / 16 : (64 * fallbackBits) / 8
            return (64, 2 + fallbackPayload)
        }
        let guSpec = parseExpertBlock(d.quantization?.expertGateUp, 15)
        let dnSpec = parseExpertBlock(d.quantization?.expertDown, 3)

        var bytes = d.vocab * d.hidden * 2 + hq8(d.vocab * d.hidden)
        var trunkElems = 0
        var rawBytes = 0

        if let hca = d.hcaConfig {
            let hcaLayers = d.compressedAttentionLayers
            for l in hcaLayers {
                let ratio = hca.compressRatio(forLayer: l)
                let gateElems = hca.hasOutputGate
                    ? (hca.gatedAttnUseQLora ? hca.qLoraRank : d.hidden) * (hca.oGroups * hca.oLoraRank) : 0
                let compElems = (hca.isKVSource(layer: l) && ratio > 0)
                    ? ((ratio > 1 ? 2 : 1) * d.hidden * hca.headDim) : 0
                let idxElems: Int = hca.isIndexSource(layer: l)
                    ? (hca.qLoraRank * hca.indexHeads * hca.indexHeadDim
                       + d.hidden * hca.indexHeads
                       + (hca.isKVSource(layer: l) ? hca.headDim * hca.indexHeadDim : 0)) : 0
                let perHCA = d.hidden * hca.qLoraRank
                    + hca.qLoraRank * hca.qHeads * hca.headDim
                    + gateElems + d.hidden * (hca.kvHeads * hca.headDim) + compElems + idxElems
                    + hca.oGroups * hca.oLoraRank * ((hca.qHeads / max(1, hca.oGroups)) * hca.vHeadDim)
                    + d.hidden * (hca.oGroups * hca.oLoraRank)
                trunkElems += perHCA
                if hca.hasCompressorAPE { rawBytes += hca.slidingWindow * hca.headDim * 4 }
                if hca.useVHA { rawBytes += hca.qHeads * hca.qHeads * 4 }
            }
        }
        if let eng = d.engramConfig {
            let mhcMult = d.mhcConfig?.streams ?? 1
            trunkElems += eng.layerIds.count * eng.projInputDim * d.hidden * (mhcMult + 1)
            rawBytes += eng.layerIds.count * mhcMult * d.hidden * 4
        }

        let mlaCount = d.fullAttentionLayers.count
        if let mla = d.mlaConfig, mlaCount > 0 {
            let idxH = d.indexerHeads ?? 0
            let idxD = d.indexerHeadDim ?? 0
            let swaLayers = mla.swaQHeads != nil
                ? d.fullAttentionLayers.filter { d.layerSlidingWindow($0) > 0 }.count
                : 0
            let dsaLayers = mlaCount - swaLayers
            func mlaLayerElems(qHeads qH: Int, includeIndexer: Bool) -> Int {
                let qElems = mla.qLoraRank > 0
                    ? (d.hidden * mla.qLoraRank + mla.qLoraRank * qH * (mla.qkNopeHeadDim + mla.qkRopeHeadDim))
                    : (d.hidden * qH * (mla.qkNopeHeadDim + mla.qkRopeHeadDim))
                let gateElems: Int = {
                    switch mla.outputGateMode {
                    case .none: return 0
                    case .elementWiseFromQLora: return max(0, mla.qLoraRank) * qH * mla.vHeadDim
                    case .elementWiseFromHidden: return d.hidden * qH * mla.vHeadDim
                    case .headWiseFromHidden: return d.hidden * qH
                    }
                }()
                let idxElems = (includeIndexer && idxH > 0 && idxD > 0)
                    ? (max(d.hidden, mla.qLoraRank) * idxH * idxD + d.hidden * idxD + d.hidden * idxH) : 0
                let compElems = (includeIndexer && mla.keyCompressorKind == .gatedSoftmaxFP32 && idxD > 0)
                    ? (2 * idxD * idxD + idxD) : 0
                return qElems + gateElems
                    + d.hidden * (mla.kvLoraRank + mla.qkRopeHeadDim)
                    + mla.kvLoraRank * qH * (mla.qkNopeHeadDim + mla.vHeadDim)
                    + d.hidden * (qH * mla.vHeadDim)
                    + idxElems + compElems
            }
            if swaLayers > 0, let swaQH = mla.swaQHeads {
                trunkElems += swaLayers * mlaLayerElems(qHeads: swaQH, includeIndexer: false)
                rawBytes += swaLayers * (swaQH * swaQH * 4)
            }
            if dsaLayers > 0 {
                trunkElems += dsaLayers * mlaLayerElems(qHeads: mla.qHeads, includeIndexer: true)
                rawBytes += dsaLayers * (mla.qHeads * mla.qHeads * 4)
            }
        }

        let gdnCount = d.linearAttentionLayers.count
        if gdnCount > 0 {
            trunkElems += gdnCount * gdnLayerWeightElems(d)
        }

        if let numE = d.numExperts, let moeI = d.moeIntermediate {
            let denseCount = min(d.numLayers, max(0, d.firstKDenseReplace))
            let moeCount = d.numLayers - denseCount
            let denseI = d.denseIntermediate ?? moeI
            let sharedI = d.sharedExpertIntermediate ?? 0
            let routedDim = d.moeLatentSize ?? d.hidden
            trunkElems += denseCount * 3 * denseI * d.hidden
            if routedDim != d.hidden {
                trunkElems += moeCount * 2 * d.hidden * routedDim
            }
            trunkElems += moeCount * 3 * sharedI * d.hidden
            let gateUpElems = moeCount * numE * 2 * moeI * routedDim
            let downElems = moeCount * numE * moeI * routedDim
            bytes += (gateUpElems / guSpec.group) * guSpec.blockBytes + (downElems / dnSpec.group) * dnSpec.blockBytes
            let routerSplits = d.moeSplitFeatureRouting ? 2 : 1
            rawBytes += moeCount * routerSplits * numE * d.hidden * 4
        } else if let mlpI = d.denseIntermediate {
            trunkElems += d.numLayers * 3 * mlpI * d.hidden
        } else {
            throw QWAdmissionError.bad("admission: descriptor has neither dense nor MoE MLP intermediate size")
        }

        if let mhc = d.mhcConfig {
            let mixRows = (2 + mhc.streams) * mhc.streams
            rawBytes += (mhc.end - mhc.start) * 2 * mixRows * (mhc.streams * d.hidden) * 4
        }
        if d.mtpLayers > 0 {
            trunkElems += d.mtpLayers * 2 * d.hidden * d.hidden
        }
        bytes += hq8(trunkElems) + rawBytes
        return bytes
    }

    private static func inkling2ModelResidentBytes(descriptor d: QWModelDescriptor) -> Int {
        let ink = d.inkling2Config
        let qDim = d.qHeads * d.headDim
        let kvDim = d.kvHeads * d.headDim
        let dRel = ink?.dRel ?? 16
        let relExt = ink?.relExtent ?? 1024
        let convK = ink?.sconvKernelSize ?? 4
        let nExp = d.numExperts ?? 0
        let moeI = d.moeIntermediate ?? 0
        var total = 2 * d.vocab * d.hidden * 2 // BF16 embed + lm_head
        let perLayerDenseElems = (2 * qDim + 2 * kvDim + qDim) * d.hidden
            + dRel * d.qHeads * d.hidden + d.qHeads * d.hidden
            + (2 * d.hidden + 2 * kvDim) * convK + dRel * relExt + d.hidden * 4 + nExp * d.hidden
        total += d.numLayers * perLayerDenseElems * 2
        if let ink {
            let loopLayers = max(0, ink.loopCoreEnd - ink.loopCoreStart)
            total += loopLayers * 4 * (ink.loopGateRank * 2 * d.hidden + 2 * d.hidden * ink.loopGateRank) * 2
        }
        let expPerLayerElems = 3 * nExp * moeI * d.hidden
        for layer in 0..<d.numLayers {
            let mode = ink?.expertProjSpec(layer: layer, projection: "gate_proj").mode ?? .bf16
            switch mode {
            case .nvfp4: total += (expPerLayerElems / 16) * 9 + 3 * nExp * 4
            case .mxfp8: total += (expPerLayerElems / 32) * 33
            case .bf16: total += expPerLayerElems * 2
            }
        }
        if let vis = ink?.vision {
            let vh = vis.hiddenSize
            let mlpH = Int(Double(vh) * vis.mlpRatio)
            let visElems = vis.numHiddenLayers * (4 * vh * vh + 2 * vh * mlpH)
                + vis.projectionHiddenDim * (vis.projectionHiddenDim + vis.textHiddenSize)
            total += visElems * 2
        }
        if let ds = ink?.dspark {
            let dsKV = ds.kvHeads * ds.headDim
            let dsQ = ds.qHeads * ds.headDim
            let perL = (dsQ + 4 * dsKV + dsQ) * ds.hiddenSize + 3 * ds.hiddenSize * ds.intermediateSize
            total += (ds.numLayers * perL + ds.hiddenSize * d.vocab) * 2
        }
        return total
    }

    private static func wideResidualModelResidentBytes(descriptor d: QWModelDescriptor, wr: QWModelDescriptor.WideResidualConfig) -> Int {
        let h = d.hidden
        let hq8 = { (elems: Int) in (elems / 32) * 36 }
        var total = d.vocab * h * 2 + hq8(d.vocab * h)
        let gdpCount = (0..<d.numLayers).filter { d.isLinearAttention($0) }.count
        let smqaCount = d.numLayers - gdpCount
        if let gdp = d.gdpConfig {
            let perGDP = (gdp.qkvChannels + gdp.zChannels) * h + gdp.zChannels * h
            let dbRows = gdp.nVHeads + gdp.nVHeads * gdp.numHouseholder
            total += gdpCount * (hq8(perGDP) + (dbRows * h + gdp.qkvChannels * gdp.convKernelSize + gdp.zChannels) * 2)
        }
        if let smqa = d.sparseMQAConfig {
            let qDim = d.qHeads * d.headDim, kvDim = d.kvHeads * d.headDim
            let perSMQA = (qDim + 2 * kvDim) * h + h * qDim + smqa.indexNHeads * smqa.indexHeadDim * h
            let bf16SMQA = (smqa.indexHeadDim + smqa.indexNHeads) * h
            total += smqaCount * (hq8(perSMQA) + bf16SMQA * 2)
        }
        let denseCount = wr.ffnLayerTypes.filter { $0 == "dense" }.count
        let moeCount = wr.ffnLayerTypes.filter { $0 == "moe" }.count
        let denseI = d.denseIntermediate ?? h * 4
        total += denseCount * hq8(2 * denseI * h)
        let nExp = d.numExperts ?? 0, moeI = d.moeIntermediate ?? 0
        let latent = d.moeLatentSize ?? h, sharedI = d.sharedExpertIntermediate ?? moeI
        let perMoETrunk = hq8(2 * latent * h + 2 * sharedI * h) + (nExp * h) * 2
        let mxfp4Exp = (nExp * 2 * moeI * latent / 32) * 17
        total += moeCount * (perMoETrunk + mxfp4Exp)
        if d.mtpLayers > 0 {
            let idxElems = d.sparseMQAConfig.map { $0.indexNHeads * $0.indexHeadDim * h } ?? 0
            total += hq8(2 * h * h + (d.qHeads + 2 * d.kvHeads) * d.headDim * h + h * d.qHeads * d.headDim + idxElems)
                + perMoETrunk + mxfp4Exp
        }
        return total
    }

    private static func effectiveGQAKeyTokens(descriptor d: QWModelDescriptor,
                                              contextTokens: Int,
                                              prefillChunk: Int) -> Int {
        d.executionPlan.reduce(0) { acc, l in
            guard d.isFullAttention(l) else { return acc }
            let w = d.layerSlidingWindow(l)
            return acc + (w > 0 ? min(contextTokens, w + prefillChunk + 256) : contextTokens)
        }
    }

    /// Per-sequence state bytes: KV cache, GDN recurrent + conv state, and scratch.
    public static func perSequenceStateBytes(descriptor d: QWModelDescriptor,
                                             kvDtype: QWAdmissionDtype,
                                             contextTokens: Int,
                                             scratchPerSeq: Int,
                                             prefillChunk: Int = 4096,
                                             mzfMode: QWMZFMode = .auto,
                                             isMetal4TensorCapable: Bool = false,
                                             supportsSimdgroupMMA: Bool = false,
                                             m1m4UMAPromote: Bool = false)
        -> (kv: Int, gdn: Int, scratch: Int) {
        if d.wideResidualConfig != nil {
            let gdpLayers = (0..<d.numLayers).filter { d.isLinearAttention($0) }.count
            let smqaLayers = (d.numLayers - gdpLayers) + (d.mtpLayers > 0 ? 1 : 0)
            let kvElems = 2 * smqaLayers * contextTokens * d.kvHeads * d.headDim
            let idxDim = d.sparseMQAConfig?.indexHeadDim ?? 128
            let smqaCaps = QWMZFPolicy.smqaCapabilities(
                smqa: d.sparseMQAConfig,
                isMetal4TensorCapable: isMetal4TensorCapable,
                supportsSimdgroupMMA: supportsSimdgroupMMA,
                m1m4UMAPromote: m1m4UMAPromote
            )
            let smqaMZF = QWMZFMode.resolved(requested: mzfMode, capabilities: smqaCaps)
            let idxPerTok = smqaMZF.usesPolarSidecars ? QWPolarSlabLayout.rowBytes(dim: idxDim) : (idxDim * 2)
            let kv = kvDtype.kvBytes(elements: kvElems) + smqaLayers * contextTokens * idxPerTok
            let gdpBytes = d.gdpConfig.map {
                gdpLayers * ($0.nVHeads * $0.vHeadDim * $0.qkHeadDim * 4 + max(1, $0.convKernelSize - 1) * $0.qkvChannels * 2)
            } ?? 0
            return (kv, gdpBytes, scratchPerSeq)
        }
        let execPlan = d.executionPlan
        let attnLayers = execPlan.filter { d.isFullAttention($0) }.count
        let hcaLayers = execPlan.filter { d.isCompressedAttention($0) }.count
        let kv: Int
        if hcaLayers > 0 || d.hybridMLAConfig != nil || (d.mlaConfig != nil && !d.mlaUseNoPE) {
            var totalKV = 0
            if let hca = d.hcaConfig, hcaLayers > 0 {
                let ringTokens = min(contextTokens, hca.slidingWindow)
                if hca.hasSharedKV {
                    let hcaCaps = QWMZFPolicy.hcaCapabilities(
                        hca: hca,
                        isMetal4TensorCapable: isMetal4TensorCapable,
                        supportsSimdgroupMMA: supportsSimdgroupMMA,
                        m1m4UMAPromote: m1m4UMAPromote
                    )
                    let hcaMZF = QWMZFMode.resolved(requested: mzfMode, capabilities: hcaCaps)
                    let idxPerBlock = hcaMZF.usesPolarSidecars
                        ? QWPolarSlabLayout.rowBytes(dim: hca.indexHeadDim)
                        : (hca.indexHeadDim * 2)
                    let minRatio = hca.compressRatios.filter { $0 > 0 }.min() ?? hca.defaultCompressRatio
                    let compKVDtype: QWAdmissionDtype = (minRatio <= 2) ? kvDtype : .f16
                    for src in hca.kvSourceLayerIds {
                        let ratio = max(1, hca.compressRatio(forLayer: src))
                        let compTokens = (contextTokens + ratio - 1) / ratio
                        totalKV += compKVDtype.kvBytes(elements: compTokens * hca.kvHeads * hca.headDim)
                        if hca.hasLearnedIndexer {
                            totalKV += compTokens * idxPerBlock
                        }
                    }
                    totalKV += hcaLayers * ringTokens * hca.kvHeads * hca.headDim * 2
                } else {
                    let ratio = max(1, hca.defaultCompressRatio)
                    let compTokens = (contextTokens + ratio - 1) / ratio
                    totalKV += hcaLayers * (compTokens + ringTokens) * hca.kvHeads * hca.headDim * 2
                }
            }
            if let mla = d.mlaConfig ?? d.hybridMLAConfig.map({
                QWModelDescriptor.MLAConfig(qHeads: $0.qHeads, qProjection: $0.qLoraRank > 0 ? .factored(rank: $0.qLoraRank) : .direct, kvLoraRank: $0.kvLoraRank, qkNopeHeadDim: $0.qkNopeHeadDim, qkRopeHeadDim: $0.qkRopeHeadDim, vHeadDim: $0.vHeadDim)
            }), attnLayers > 0 {
                let swaWinLayers = d.fullAttentionLayers.filter { d.layerSlidingWindow($0) > 0 }
                let swaLayers = swaWinLayers.count
                let dsaLayers = max(0, attnLayers - swaLayers)
                let swaEffTokSum = swaWinLayers.reduce(0) { acc, l in
                    var swaRing = 1024
                    let minSwaRing = prefillChunk + d.layerSlidingWindow(l)
                    while swaRing < minSwaRing { swaRing <<= 1 }
                    return acc + min(contextTokens, swaRing)
                }
                let idxComp = max(1, d.indexerCompressRatio ?? 1)
                let idxDim = d.indexerHeadDim ?? 0
                let pShift = mla.keyCompressorKind == .gatedSoftmaxFP32
                    ? max(0, idxComp.trailingZeroBitCount)
                    : 0
                let mlaCaps = QWMZFPolicy.mlaCapabilities(
                    isDecoupledDSA: true,
                    hasIndexer: mla.hasIndexer,
                    poolShift: pShift,
                    idxDim: idxDim,
                    ropeDim: mla.qkRopeHeadDim,
                    idxHeads: d.indexerHeads ?? 0,
                    kvLoraRank: mla.kvLoraRank,
                    keyCompressorKind: mla.keyCompressorKind,
                    isMetal4TensorCapable: isMetal4TensorCapable,
                    supportsSimdgroupMMA: supportsSimdgroupMMA,
                    m1m4UMAPromote: m1m4UMAPromote
                )
                let mlaMZF = QWMZFMode.resolved(requested: mzfMode, capabilities: mlaCaps)
                let ckvBytes = kvDtype.kvBytes(elements: (dsaLayers * contextTokens + swaEffTokSum) * mla.kvLoraRank)
                let dsaRopePerTok = mlaMZF.usesPolarSidecars
                    ? QWPolarSlabLayout.rowBytes(dim: mla.qkRopeHeadDim, isInt8: true)
                    : (mla.qkRopeHeadDim * 2)
                let ropeBytes = dsaLayers * contextTokens * dsaRopePerTok + swaEffTokSum * mla.qkRopeHeadDim * 2
                let idxPerPool = mlaMZF.usesPolarSidecars ? QWPolarSlabLayout.rowBytes(dim: idxDim) : (idxDim * 2)
                let idxBytes = (idxDim > 0 && dsaLayers > 0)
                    ? dsaLayers * ((contextTokens + idxComp - 1) / idxComp) * idxPerPool
                    : 0
                let fmsaBytes = (mlaMZF.usesFMSA2 && dsaLayers > 0) ? (dsaLayers * contextTokens * 5) : 0
                totalKV += ckvBytes + ropeBytes + idxBytes + fmsaBytes
            }
            kv = totalKV
        } else {
            let kvElems = d.mlaUseNoPE
                ? attnLayers * contextTokens * (d.kvLoraRank ?? 512)
                : 2 * effectiveGQAKeyTokens(descriptor: d, contextTokens: contextTokens, prefillChunk: prefillChunk)
                    * d.kvHeads * d.headDim
            var totalKV = kvDtype.kvBytes(elements: kvElems)
            if d.mlaUseNoPE {
                let idxDim = d.indexerHeadDim ?? 128
                let nopeCaps = QWMZFPolicy.mlaCapabilities(
                    isDecoupledDSA: false,
                    hasIndexer: true,
                    poolShift: 2,
                    idxDim: idxDim,
                    ropeDim: 0,
                    idxHeads: d.indexerHeads ?? 0,
                    kvLoraRank: d.kvLoraRank ?? 512,
                    keyCompressorKind: .none,
                    isMetal4TensorCapable: isMetal4TensorCapable,
                    supportsSimdgroupMMA: supportsSimdgroupMMA,
                    m1m4UMAPromote: m1m4UMAPromote
                )
                let nopeMZF = QWMZFMode.resolved(requested: mzfMode, capabilities: nopeCaps)
                totalKV += attnLayers * ((contextTokens + 3) / 4) * (nopeMZF.usesPolarSidecars ? QWPolarSlabLayout.rowBytes(dim: idxDim) : (idxDim * 2))
            }
            if let bsa = d.blockSparseGQAConfig {
                let mbsaCaps = QWMZFPolicy.mbsaCapabilities(
                    idxDim: bsa.indexerHeadDim,
                    isMetal4TensorCapable: isMetal4TensorCapable,
                    supportsSimdgroupMMA: supportsSimdgroupMMA,
                    m1m4UMAPromote: m1m4UMAPromote
                )
                let mbsaMZF = QWMZFMode.resolved(requested: mzfMode, capabilities: mbsaCaps)
                totalKV += attnLayers * contextTokens * (mbsaMZF.usesPolarSidecars ? QWPolarSlabLayout.rowBytes(dim: bsa.indexerHeadDim) : (bsa.indexerHeadDim * 2))
            }
            if d.mlaConfig == nil && d.hybridMLAConfig == nil && !d.mlaUseNoPE && d.blockSparseGQAConfig == nil,
               let ixDim = d.indexerHeadDim, ixDim > 0 {
                let comp = max(1, d.indexerCompressRatio ?? 4)
                let pooledTokens = (contextTokens + comp - 1) / comp
                let qsaAttnLayers = attnLayers + ((d.hcCount ?? 1) > 1 ? d.mtpLayers : 0)
                let qsaCaps = QWMZFPolicy.qsaCapabilities(
                    descriptor: d,
                    isMetal4TensorCapable: isMetal4TensorCapable,
                    supportsSimdgroupMMA: supportsSimdgroupMMA,
                    m1m4UMAPromote: m1m4UMAPromote
                )
                let qsaMZF = QWMZFMode.resolved(requested: mzfMode, capabilities: qsaCaps)
                if qsaMZF.usesPolarSidecars {
                    let ringRows = min(contextTokens, 16_384)
                    let fmsaBytes = qsaMZF.usesFMSA2 ? (((contextTokens + 255) / 256) * d.kvHeads * 1_568) : 0
                    totalKV += qsaAttnLayers * (ringRows * ixDim * 2 + pooledTokens * QWPolarSlabLayout.rowBytes(dim: ixDim) + fmsaBytes)
                } else {
                    totalKV += qsaAttnLayers * (contextTokens + pooledTokens) * ixDim * 2
                }
                if (d.hcCount ?? 1) > 1 && d.mtpLayers > 0 {
                    let mtpElems = 2 * d.mtpLayers * contextTokens * d.kvHeads * d.headDim
                    totalKV += kvDtype.kvBytes(elements: mtpElems)
                }
            } else if d.mlaConfig == nil && d.hybridMLAConfig == nil && !d.mlaUseNoPE && d.blockSparseGQAConfig == nil,
                      (d.hcCount ?? 1) <= 1,
                      (isMetal4TensorCapable || supportsSimdgroupMMA),
                      d.role != .speculativeDrafter && d.role != .decisionEncoder,
                      d.kvHeads > 0, d.headDim > 0 {
                let nonSWAVisits = execPlan.filter { d.isFullAttention($0) && d.layerSlidingWindow($0) == 0 }
                let lsaCfg = QWLSAConfig(mode: .auto)
                let lsaLayers = lsaCfg.crossLoopReuse ? Set(nonSWAVisits).count : nonSWAVisits.count
                if lsaLayers > 0 && lsaCfg.isEnabled {
                    let sliceDim = d.lsaHeadSliceDim
                    let strat = lsaCfg.resolvingRuntimeStrategy(
                        qHeads: d.qHeads, kvHeads: d.kvHeads, sliceDim: sliceDim,
                        hasSinkRel: d.attentionSinkRelConfig != nil, maxContext: contextTokens
                    )
                    let mh = strat.prefersMultiHeadDirect
                        && (strat.config.alignedClusterBlock != QWLSAConfig.emeansClusterBlock)
                        && QWLSAConfig.supportsFullSliceQ4Direct(qHeads: d.qHeads, kvHeads: d.kvHeads, sliceDim: sliceDim)
                    let pooledBlocks = max(1, (contextTokens + 3) / 4)
                    if mh {
                        let lsaCaps = QWMZFPolicy.lsaCapabilities(
                            isMultiHeadDirect: true,
                            indexDim: QWLSAConfig.defaultIndexDim,
                            sliceDim: sliceDim,
                            isMetal4TensorCapable: isMetal4TensorCapable,
                            supportsSimdgroupMMA: supportsSimdgroupMMA,
                            m1m4UMAPromote: m1m4UMAPromote
                        )
                        let lsaMZF = QWMZFMode.resolved(requested: mzfMode, capabilities: lsaCaps)
                        let metaPerHead = lsaMZF.usesPolarSidecars ? 2 : 4
                        let metaB = (d.kvHeads * metaPerHead + 15) & ~15
                        let rowB = (metaB + ((d.kvHeads * sliceDim) >> 1) + 15) & ~15
                        let mhCoarseCap = min(4096, max(2048, strat.config.budgetBlocks * 2))
                        let mhOneStageCap = max(mhCoarseCap * 4, 16_384)
                        let hasCoarse = !lsaMZF.usesPolarSidecars || (pooledBlocks > mhOneStageCap)
                        let totalBlocks = pooledBlocks + (hasCoarse ? max(1, pooledBlocks / 4) : 0)
                        totalKV += lsaLayers * totalBlocks * rowB
                    } else {
                        let idxDim = QWLSAConfig.defaultIndexDim
                        let lsaCaps = QWMZFPolicy.lsaCapabilities(
                            isMultiHeadDirect: false, indexDim: idxDim,
                            isMetal4TensorCapable: isMetal4TensorCapable,
                            supportsSimdgroupMMA: supportsSimdgroupMMA,
                            m1m4UMAPromote: m1m4UMAPromote
                        )
                        let lsaMZF = QWMZFMode.resolved(requested: mzfMode, capabilities: lsaCaps)
                        let poolRowB = lsaMZF.usesPolarSidecars ? QWPolarSlabLayout.rowBytes(dim: idxDim) : (idxDim * 2)
                        let emeans = strat.config.alignedClusterBlock == QWLSAConfig.emeansClusterBlock
                        let clusterB = emeans
                            ? (((contextTokens + 4095) / 4096) * (64 * idxDim * 2 + 2048 + 256))
                            : (((contextTokens + 511) / 512) * 64 * (idxDim * 2 + 5))
                        totalKV += lsaLayers * (pooledBlocks * poolRowB + clusterB)
                    }
                }
            }
            kv = totalKV
        }
        let gdnLayers = execPlan.filter { d.isLinearAttention($0) }.count
        let rec = d.gdnVHeads * d.gdnHeadDim * d.gdnHeadDim
        let ring = max(0, d.gdnConvKernel - 1) * d.gdnQKVChannels
        var gdn = gdnLayers * (rec * 4 + ring * 2)
        if case .recurrentLoop(_, let ink) = d.executionTopology, let ink {
            let sconvSlots = max(0, ink.sconvKernelSize - 1)
            let convElems = 2 * d.hidden + 2 * d.kvHeads * d.headDim
            gdn += execPlan.count * sconvSlots * convElems * 4
        }
        return (kv, gdn, scratchPerSeq)
    }
}

public enum QWAdmissionVerdict: Equatable, Sendable {
    case admitted(headroomBytes: Int)
    case refused(shortByBytes: Int)
}

/// Physical RAM query via `sysctlbyname("hw.memsize")` and live reclaimable RAM via `host_statistics64`.
public enum QWAdmission {
    public static func physicalMemoryBytes() -> Int? {
        #if canImport(Darwin)
        var size: Int64 = 0
        var len = MemoryLayout<Int64>.size
        guard sysctlbyname("hw.memsize", &size, &len, nil, 0) == 0 else { return nil }
        return Int(size)
        #else
        return nil
        #endif
    }

    /// Returns currently free + file-cache reclaimable + purgeable physical memory in bytes.
    /// Excludes wired memory, VM compressor pages, and active anonymous allocations held by running processes.
    public static func reclaimableMemoryBytes() -> Int? {
        #if canImport(Darwin)
        var vmStat = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &vmStat) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }
        let pageSize = UInt64(sysconf(_SC_PAGESIZE))
        let reclaimablePages = UInt64(vmStat.free_count)
            + UInt64(vmStat.external_page_count)
            + UInt64(vmStat.purgeable_count)
        return Int(reclaimablePages * pageSize)
        #else
        return nil
        #endif
    }
}
