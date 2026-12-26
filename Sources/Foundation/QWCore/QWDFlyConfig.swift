// QWDFlyConfig.swift — Built-in DFly2.1 speculative drafter configuration (`dfly_*` keys).
import Foundation

/// Built-in DFly2.1 block-parallel speculative drafter config sharing target KV and sparse indices.
public struct QWDFlyConfig: Sendable, Hashable, Codable, Equatable {
    public let numLayers: Int
    public let intermediateSize: Int
    public let blockSize: Int
    public let maskTokenId: Int
    public let targetKVLayers: [Int]
    public let targetIndexLayers: [Int]
    public let targetIndexTopK: Int
    public let mtpFusion: String
    public let useMTPFuse012: Bool
    public let hasOwnLMHead: Bool
    public let sampleFromAnchor: Bool
    public let attnCausal: Bool
    public let attnPostProjNorm: Bool
    public let enableLogitCorrection: Bool
    public let logitCorrectionRank: Int
    public let logitCorrectionIntermediateSize: Int
    public let logitCorrectionNumSlots: Int
    public let enableConfidenceHead: Bool
    public let confidenceHeadWithLC: Bool
    public let rmsNormEps: Float
    public let contextLocalWindow: Int?

    public var maxDrafts: Int { max(0, blockSize - 1) }

    /// Resolves `<pack_dir>/dfly.qwp` or `<pack_dir>/assets/dfly.qwp` if present.
    public static func resolvePackURL(near packPath: String) -> URL? {
        let trimmed = packPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let url = URL(fileURLWithPath: trimmed.expandingTildePath)
        var isDir: ObjCBool = false
        let fm = FileManager.default
        let baseDir = (fm.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue)
            ? url : url.deletingLastPathComponent()
        for cand in [baseDir.appendingPathComponent("dfly.qwp"),
                     baseDir.appendingPathComponent("assets/dfly.qwp")] {
            if fm.fileExists(atPath: cand.path) { return cand }
        }
        return nil
    }

    public init(
        numLayers: Int,
        intermediateSize: Int,
        blockSize: Int,
        maskTokenId: Int,
        targetKVLayers: [Int],
        targetIndexLayers: [Int],
        targetIndexTopK: Int,
        mtpFusion: String = "slot0",
        useMTPFuse012: Bool = false,
        hasOwnLMHead: Bool = false,
        sampleFromAnchor: Bool = false,
        attnCausal: Bool = true,
        attnPostProjNorm: Bool = false,
        enableLogitCorrection: Bool = false,
        logitCorrectionRank: Int = 128,
        logitCorrectionIntermediateSize: Int = 0,
        logitCorrectionNumSlots: Int = 7,
        enableConfidenceHead: Bool = false,
        confidenceHeadWithLC: Bool = false,
        rmsNormEps: Float = 1e-5,
        contextLocalWindow: Int? = nil
    ) {
        self.numLayers = numLayers
        self.intermediateSize = intermediateSize
        self.blockSize = blockSize
        self.maskTokenId = maskTokenId
        self.targetKVLayers = targetKVLayers
        self.targetIndexLayers = targetIndexLayers
        self.targetIndexTopK = targetIndexTopK
        self.mtpFusion = mtpFusion
        self.useMTPFuse012 = useMTPFuse012
        self.hasOwnLMHead = hasOwnLMHead
        self.sampleFromAnchor = sampleFromAnchor
        self.attnCausal = attnCausal
        self.attnPostProjNorm = attnPostProjNorm
        self.enableLogitCorrection = enableLogitCorrection
        self.logitCorrectionRank = logitCorrectionRank
        self.logitCorrectionIntermediateSize = logitCorrectionIntermediateSize
        self.logitCorrectionNumSlots = logitCorrectionNumSlots
        self.enableConfidenceHead = enableConfidenceHead
        self.confidenceHeadWithLC = confidenceHeadWithLC
        self.rmsNormEps = rmsNormEps
        self.contextLocalWindow = contextLocalWindow
    }
}

extension QWModelDescriptor {
    /// Decodes top-level `dfly_*` keys into `QWDFlyConfig` when present.
    internal static func decodeDFlyConfig(
        rawRoot: [String: Any]?,
        numLayers: Int,
        defaultIntermediate: Int,
        defaultEps: Double,
        inv: (Bool, String) throws -> Void
    ) throws -> QWDFlyConfig? {
        guard let root = rawRoot, let dLayers = root["dfly_num_hidden_layers"] as? Int, dLayers > 0 else {
            return nil
        }
        let blockSize = (root["dfly_block_size"] as? Int) ?? 8
        try inv(blockSize >= 2 && blockSize <= 16, "dfly_block_size \(blockSize) must be in 2...16")
        let kvLayers = (root["dfly_target_kv_layers"] as? [Int]) ?? []
        let idxLayers = (root["dfly_target_index_layer"] as? [Int]) ?? kvLayers
        try inv(kvLayers.count == dLayers, "dfly_target_kv_layers count \(kvLayers.count) != dfly_num_hidden_layers \(dLayers)")
        try inv(idxLayers.count == dLayers, "dfly_target_index_layer count \(idxLayers.count) != dfly_num_hidden_layers \(dLayers)")
        try inv(kvLayers.allSatisfy { (0..<numLayers).contains($0) }, "dfly_target_kv_layers \(kvLayers) out of range 0..<\(numLayers)")
        try inv(idxLayers.allSatisfy { (0..<numLayers).contains($0) }, "dfly_target_index_layer \(idxLayers) out of range 0..<\(numLayers)")
        let eps = Float((root["dfly_rms_norm_eps"] as? Double) ?? defaultEps)
        let lcSlots = (root["dfly_logit_correction_num_slots"] as? Int) ?? (blockSize - 1)
        return QWDFlyConfig(
            numLayers: dLayers,
            intermediateSize: (root["dfly_intermediate_size"] as? Int) ?? defaultIntermediate,
            blockSize: blockSize,
            maskTokenId: (root["dfly_mask_token_id"] as? Int) ?? 0,
            targetKVLayers: kvLayers,
            targetIndexLayers: idxLayers,
            targetIndexTopK: (root["dfly_target_index_topk"] as? Int) ?? 2048,
            mtpFusion: (root["dfly_mtp_fusion"] as? String) ?? "slot0",
            useMTPFuse012: (root["dfly_use_mtp_fuse012"] as? Bool) ?? false,
            hasOwnLMHead: (root["dfly_has_own_lm_head"] as? Bool) ?? false,
            sampleFromAnchor: (root["dfly_sample_from_anchor"] as? Bool) ?? false,
            attnCausal: (root["dfly_attn_causal"] as? Bool) ?? true,
            attnPostProjNorm: (root["dfly_attn_post_proj_norm"] as? Bool) ?? false,
            enableLogitCorrection: (root["dfly_enable_logit_correction"] as? Bool) ?? false,
            logitCorrectionRank: (root["dfly_logit_correction_rank"] as? Int) ?? 128,
            logitCorrectionIntermediateSize: (root["dfly_logit_correction_intermediate_size"] as? Int) ?? 0,
            logitCorrectionNumSlots: lcSlots,
            enableConfidenceHead: (root["dfly_enable_confidence_head"] as? Bool) ?? false,
            confidenceHeadWithLC: (root["dfly_confidence_head_with_lc"] as? Bool) ?? false,
            rmsNormEps: eps,
            contextLocalWindow: root["dfly_context_local_window"] as? Int
        )
    }
}
