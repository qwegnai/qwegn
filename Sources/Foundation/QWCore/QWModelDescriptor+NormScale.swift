// QWModelDescriptor+NormScale.swift — Per-layer NoPE, centered-sandwich/final norm, and logit-scale config.
import Foundation

extension QWModelDescriptor {
    /// Generalized normalization, QK-scale, per-layer NoPE, and logit pre-scale traits.
    public struct NormScaleConfig: Sendable, Hashable, Codable, Equatable {
        public let useUnitEmbedNorm: Bool
        public let postNormEps: Float?
        public let finalNormIsPlusOne: Bool?
        public let qkScaleFactor: Float?
        public let scalelessQKNorm: Bool
        public let layerRopeThetas: [Float]?
        public let logitOutputMultiplier: Float?

        public init(
            useUnitEmbedNorm: Bool = false,
            postNormEps: Float? = nil,
            finalNormIsPlusOne: Bool? = nil,
            qkScaleFactor: Float? = nil,
            scalelessQKNorm: Bool = false,
            layerRopeThetas: [Float]? = nil,
            logitOutputMultiplier: Float? = nil
        ) {
            self.useUnitEmbedNorm = useUnitEmbedNorm
            self.postNormEps = postNormEps
            self.finalNormIsPlusOne = finalNormIsPlusOne
            self.qkScaleFactor = qkScaleFactor
            self.scalelessQKNorm = scalelessQKNorm
            self.layerRopeThetas = layerRopeThetas
            self.logitOutputMultiplier = logitOutputMultiplier
        }

        public func layerIsNoPE(_ layer: Int) -> Bool {
            guard let thetas = layerRopeThetas, (0..<thetas.count).contains(layer) else { return false }
            return thetas[layer] == 0
        }
    }

    internal static func decodeNormScaleConfig(
        text t: ConfigEnvelope.Text,
        env: ConfigEnvelope,
        family: Family,
        inv: (Bool, String) throws -> Void
    ) throws -> NormScaleConfig? {
        if let qk = t.qk_scale_factor {
            try inv(qk > 0 && qk.isFinite, "qk_scale_factor \(qk) invalid")
        }
        if let om = t.output_multiplier {
            try inv(om > 0 && om.isFinite, "output_multiplier \(om) invalid")
        }
        if let pe = t.post_norm_eps {
            try inv(pe > 0 && pe.isFinite, "post_norm_eps \(pe) invalid")
        }
        let layerThetas = t.layer_rope_theta?.map { Float($0) }
        if let lt = layerThetas {
            try inv(lt.count == t.num_hidden_layers,
                    "layer_rope_theta count \(lt.count) != num_hidden_layers \(t.num_hidden_layers)")
        }
        let isMG = (family == .museGlimmer)
        let hasAny = isMG || t.qk_scale_factor != nil || t.output_multiplier != nil
            || t.post_norm_eps != nil || layerThetas != nil
        guard hasAny else { return nil }
        return NormScaleConfig(
            useUnitEmbedNorm: isMG,
            postNormEps: t.post_norm_eps.map { Float($0) } ?? (isMG ? 1e-8 : nil),
            finalNormIsPlusOne: isMG ? false : nil,
            qkScaleFactor: t.qk_scale_factor.map { Float($0) } ?? (isMG ? 3.87 : nil),
            scalelessQKNorm: isMG,
            layerRopeThetas: layerThetas,
            logitOutputMultiplier: t.output_multiplier.map { Float($0) } ?? (isMG ? 0.19611613513818404 : nil)
        )
    }

    internal static func appendNormScaleDigestFields(_ d: QWModelDescriptor, into f: inout [String]) {
        guard let ns = d.normScaleConfig else { return }
        if ns.useUnitEmbedNorm { f.append("uemb=1") }
        if let pe = ns.postNormEps {
            f.append("pnorm_eps=0x\(String(pe.bitPattern, radix: 16, uppercase: false))")
        }
        if let fp = ns.finalNormIsPlusOne { f.append("fnorm_p1=\(fp ? 1 : 0)") }
        if let qk = ns.qkScaleFactor {
            f.append("qk_scale=0x\(String(qk.bitPattern, radix: 16, uppercase: false)),\(ns.scalelessQKNorm ? 1 : 0)")
        }
        if let lt = ns.layerRopeThetas, lt.contains(where: { $0 == 0 }) {
            let mask = lt.map { $0 == 0 ? "0" : "1" }.joined()
            f.append("lrope=\(mask)")
        }
        if let om = ns.logitOutputMultiplier {
            f.append("omult=0x\(String(om.bitPattern, radix: 16, uppercase: false))")
        }
    }
}
