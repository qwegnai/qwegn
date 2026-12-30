// QWDSparkConfig.swift — Capability config, sibling pack discovery, and budget scheduler for DSpark.

import Foundation

extension QWModelDescriptor {
    /// Target-coupled DSpark draft-model capability configuration decoded from `config.json`.
    public struct DSparkConfig: Sendable, Codable, Equatable, Hashable {
        public let blockSize: Int
        public let markovRank: Int
        public let noiseTokenId: Int
        public let targetLayerIds: [Int]
        public let numHiddenLayers: Int
        public let slidingWindow: Int
        public let ropeTheta: Double
        public let sampleFromAnchor: Bool
        public let enableConfidenceHead: Bool?
        public let captureBeforeLayer: Bool
        public let numRoutedExperts: Int?
        public let expertsPerTok: Int?

        /// Maximum draft tokens per speculative block (`B` when `sampleFromAnchor`, else `B - 1`).
        public var maxDrafts: Int { sampleFromAnchor ? blockSize : max(1, blockSize - 1) }

        /// Starting token index inside the `[B]` draft block for sampling.
        public var sampleOffset: Int { sampleFromAnchor ? 0 : 1 }

        /// 0-based target physical layer indices (`dspark_target_layer_ids` are 0-based capture-after indices).
        public var targetZeroBasedLayers: [Int] { targetLayerIds }

        public init(
            blockSize: Int,
            markovRank: Int,
            noiseTokenId: Int,
            targetLayerIds: [Int],
            numHiddenLayers: Int? = nil,
            slidingWindow: Int = 128,
            ropeTheta: Double = 8_000_000.0,
            sampleFromAnchor: Bool = true,
            enableConfidenceHead: Bool? = nil,
            captureBeforeLayer: Bool = false,
            numRoutedExperts: Int? = nil,
            expertsPerTok: Int? = nil
        ) {
            self.blockSize = blockSize
            self.markovRank = markovRank
            self.noiseTokenId = noiseTokenId
            self.targetLayerIds = targetLayerIds
            self.numHiddenLayers = max(1, numHiddenLayers ?? targetLayerIds.count)
            self.slidingWindow = max(1, slidingWindow)
            self.ropeTheta = ropeTheta
            self.sampleFromAnchor = sampleFromAnchor
            self.enableConfidenceHead = enableConfidenceHead
            self.captureBeforeLayer = captureBeforeLayer
            self.numRoutedExperts = numRoutedExperts
            self.expertsPerTok = expertsPerTok
        }

        /// Resolves `<pack_dir>/dspark.qwp` or `<pack_dir>/assets/dspark.qwp` if present.
        public static func resolvePackURL(near modelPath: String) -> URL? {
            let trimmed = modelPath.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return nil }
            let url = URL(fileURLWithPath: trimmed.expandingTildePath)
            return resolveSiblingFile("dspark.qwp", near: url)
        }

        /// Resolves optional `<pack_dir>/draft_head.qwp` or `<pack_dir>/assets/draft_head.qwp` if present.
        public static func resolveDraftHeadURL(near modelPath: String) -> URL? {
            let trimmed = modelPath.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return nil }
            let url = URL(fileURLWithPath: trimmed.expandingTildePath)
            return resolveSiblingFile("draft_head.qwp", near: url)
        }

        private static func resolveSiblingFile(_ filename: String, near url: URL) -> URL? {
            var isDir: ObjCBool = false
            let fm = FileManager.default
            let baseDir: URL = (fm.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue)
                ? url
                : url.deletingLastPathComponent()
            let candidates = [
                baseDir.appendingPathComponent(filename),
                baseDir.appendingPathComponent("assets").appendingPathComponent(filename),
            ]
            return candidates.first { fm.fileExists(atPath: $0.path) }
        }
    }

    internal static func decodeDSparkConfig(
        text t: ConfigEnvelope.Text,
        rawRoot: [String: Any]?,
        rawText: [String: Any],
        ropeTheta: Double,
        vocab: Int,
        numLayers: Int,
        defaultCaptureBeforeLayer: Bool = false,
        inv: (Bool, String) throws -> Void
    ) throws -> DSparkConfig? {
        let nested = (rawText["dspark_config"] as? [String: Any])
            ?? (rawRoot?["dspark_config"] as? [String: Any])
        let targetIds = t.dspark_target_layer_ids
            ?? (rawRoot?["dspark_target_layer_ids"] as? [Int])
            ?? (nested?["target_layer_ids"] as? [Int])
        let blockSize = t.dspark_block_size
            ?? (rawRoot?["dspark_block_size"] as? Int)
            ?? (nested?["block_size"] as? Int)
        let markovRank = t.dspark_markov_rank
            ?? (rawRoot?["dspark_markov_rank"] as? Int)
            ?? (nested?["markov_rank"] as? Int)
        let noiseTok = t.dspark_noise_token_id
            ?? (rawRoot?["dspark_noise_token_id"] as? Int)
            ?? (nested?["noise_token_id"] as? Int)
        let draftLayers = t.dspark_num_hidden_layers
            ?? (rawRoot?["dspark_num_hidden_layers"] as? Int)
            ?? (nested?["num_hidden_layers"] as? Int)
            ?? t.num_nextn_predict_layers.flatMap { $0 > 0 ? $0 : nil }
        let draftWindow = t.dspark_sliding_window
            ?? (rawRoot?["dspark_sliding_window"] as? Int)
            ?? (nested?["sliding_window"] as? Int)
        let draftTheta = t.dspark_rope_theta
            ?? (rawRoot?["dspark_rope_theta"] as? Double)
            ?? (nested?["rope_theta"] as? Double)
        let enableConf = t.enable_confidence_head
            ?? (rawRoot?["enable_confidence_head"] as? Bool)
            ?? (nested?["enable_confidence_head"] as? Bool)
        let sampleFromAnchor = (rawText["dspark_sample_from_anchor"] as? Bool)
            ?? (rawRoot?["dspark_sample_from_anchor"] as? Bool)
            ?? (nested?["sample_from_anchor"] as? Bool)
            ?? true
        let captureBefore = t.dspark_capture_before_layer
            ?? (rawRoot?["dspark_capture_before_layer"] as? Bool)
            ?? (nested?["capture_before_layer"] as? Bool)
            ?? defaultCaptureBeforeLayer
        let draftExperts = t.dspark_n_routed_experts
            ?? (rawRoot?["dspark_n_routed_experts"] as? Int)
            ?? (nested?["n_routed_experts"] as? Int)
        let draftExpertsPerTok = t.dspark_num_experts_per_tok
            ?? (rawRoot?["dspark_num_experts_per_tok"] as? Int)
            ?? (nested?["num_experts_per_tok"] as? Int)

        let hasAny = targetIds != nil || blockSize != nil || markovRank != nil
            || noiseTok != nil || nested != nil
        guard hasAny else { return nil }
        guard let ids = targetIds, !ids.isEmpty else {
            throw DescriptorError.invariant("DSpark config requires non-empty dspark_target_layer_ids")
        }
        let resolvedBlock = blockSize ?? 7
        let resolvedRank = markovRank ?? 256
        let resolvedNoise = noiseTok ?? 1024
        try inv((2...16).contains(resolvedBlock), "dspark_block_size \(resolvedBlock) must be in 2...16")
        try inv(resolvedRank > 0 && resolvedRank % 32 == 0, "dspark_markov_rank \(resolvedRank) must be a positive multiple of 32")
        try inv((0..<vocab).contains(resolvedNoise), "dspark_noise_token_id \(resolvedNoise) out of vocab range 0..<\(vocab)")
        try inv(ids.allSatisfy { (0..<numLayers).contains($0) },
                "dspark_target_layer_ids \(ids) must contain 0-based layer indices in 0..<\(numLayers)")
        try inv(Set(ids).count == ids.count, "dspark_target_layer_ids \(ids) must not contain duplicates")

        let resolvedDraftLayers = draftLayers ?? ids.count
        let resolvedWindow = draftWindow ?? t.sliding_window ?? 128
        let resolvedTheta = draftTheta ?? ropeTheta
        try inv(resolvedDraftLayers > 0, "dspark_num_hidden_layers must be positive")
        try inv(resolvedWindow > 0, "dspark_sliding_window must be positive")
        try inv(resolvedTheta > 0 && resolvedTheta.isFinite, "dspark_rope_theta must be positive and finite")

        return DSparkConfig(
            blockSize: resolvedBlock,
            markovRank: resolvedRank,
            noiseTokenId: resolvedNoise,
            targetLayerIds: ids,
            numHiddenLayers: resolvedDraftLayers,
            slidingWindow: resolvedWindow,
            ropeTheta: resolvedTheta,
            sampleFromAnchor: sampleFromAnchor,
            enableConfidenceHead: enableConf,
            captureBeforeLayer: captureBefore,
            numRoutedExperts: draftExperts,
            expertsPerTok: draftExpertsPerTok
        )
    }
}

/// Online confidence-head adaptive verification budget scheduler for DSpark.
public struct QWDSparkConfidenceScheduler: Sendable {
    public static var defaultColdMissCostMultiplier: Double {
        if let raw = ProcessInfo.processInfo.environment["QW_MOE_COLD_MISS_MULTIPLIER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           let v = Double(raw), v.isFinite, v >= 1.0 {
            return min(v, 256.0)
        }
        return 24.0
    }

    public private(set) var draftSecondsEMA: Double = 0
    private var verifySecondsEMA: [Double]
    private var hasDraftSample = false
    private var hasVerifySample: [Bool]
    public let maxDrafts: Int
    public let emaAlpha: Double
    public let numExperts: Int
    public let expertsPerTok: Int
    public var residentExpertsPerLayer: Int?
    public var coldStagingSlots: Int?
    public var coldMissCostMultiplier: Double
    public private(set) var emaColdMissRate: Double?

    public var isColdStreaming: Bool {
        guard numExperts > 0, let res = residentExpertsPerLayer else { return false }
        return res < numExperts
    }

    public init(
        maxDrafts: Int,
        emaAlpha: Double = 0.25,
        numExperts: Int = 0,
        expertsPerTok: Int = 0,
        residentExpertsPerLayer: Int? = nil,
        coldStagingSlots: Int? = nil,
        coldMissCostMultiplier: Double = QWDSparkConfidenceScheduler.defaultColdMissCostMultiplier
    ) {
        let cap = max(1, maxDrafts)
        self.maxDrafts = cap
        self.emaAlpha = emaAlpha
        self.numExperts = max(0, numExperts)
        self.expertsPerTok = max(0, expertsPerTok)
        self.residentExpertsPerLayer = residentExpertsPerLayer.map { max(0, $0) }
        self.coldStagingSlots = coldStagingSlots.map { max(0, $0) }
        self.coldMissCostMultiplier = (coldMissCostMultiplier.isFinite && coldMissCostMultiplier >= 1.0)
            ? coldMissCostMultiplier : Self.defaultColdMissCostMultiplier
        self.verifySecondsEMA = Array(repeating: 0, count: cap + 2)
        self.hasVerifySample = Array(repeating: false, count: cap + 2)
    }

    /// Updates cold-expert residency metadata for NVMe streaming verification cost scaling.
    public mutating func configureColdResidency(
        residentExpertsPerLayer: Int?,
        coldStagingSlots: Int?,
        coldMissCostMultiplier: Double? = nil
    ) {
        self.residentExpertsPerLayer = residentExpertsPerLayer.map { max(0, $0) }
        self.coldStagingSlots = coldStagingSlots.map { max(0, $0) }
        if let mult = coldMissCostMultiplier, mult.isFinite, mult >= 1.0 {
            self.coldMissCostMultiplier = mult
        }
    }

    /// Updates online EMA of cold-expert cache miss rate for streaming models.
    public mutating func observeColdMissRate(_ rate: Double?) {
        guard let rate, rate.isFinite else { return }
        let clamped = min(1.0, max(0.0, rate))
        if let cur = emaColdMissRate {
            emaColdMissRate = 0.85 * cur + 0.15 * clamped
        } else {
            emaColdMissRate = clamped
        }
    }

    /// Relative verify cost prior at batch size `r = 1 + k` using unique active MoE experts and cold NVMe residency.
    public static func verifyCostFactor(
        verifyRows r: Int,
        numExperts: Int,
        expertsPerTok: Int,
        residentExpertsPerLayer: Int? = nil,
        coldStagingSlots: Int? = nil,
        coldMissCostMultiplier: Double = QWDSparkConfidenceScheduler.defaultColdMissCostMultiplier,
        observedColdMissRate: Double? = nil
    ) -> Double {
        let rr = Double(max(1, r))
        guard numExperts > 0, expertsPerTok > 0 else {
            return 1.0 + 0.03 * (rr - 1.0)
        }
        let e = Double(numExperts)
        let k = min(e, max(1.0, Double(expertsPerTok)))
        let unique = e * (1.0 - pow(1.0 - k / e, rr))
        guard let res = residentExpertsPerLayer, res < numExperts else {
            return 1.0 + 0.28 * (unique / k - 1.0)
        }
        let staticMiss = max(0.0, min(1.0, 1.0 - Double(max(0, res)) / e))
        let missProb = observedColdMissRate.map { max(0.0, min(1.0, $0)) } ?? staticMiss
        let coldMult = 1.0 + missProb * max(0.0, coldMissCostMultiplier - 1.0)
        let slots = coldStagingSlots ?? 0
        let baseCliff = (slots > 0 && expertsPerTok > slots) ? 1.5 : 1.0
        let rowCliff = (slots > 0 && max(1, r) * expertsPerTok > slots) ? 1.5 : 1.0
        let baseTotal = 0.72 + 0.28 * coldMult * baseCliff
        let rowTotal = 0.72 + 0.28 * (unique / k) * coldMult * rowCliff
        return rowTotal / max(1e-9, baseTotal)
    }

    /// Updates online EMA of per-step draft latency.
    public mutating func recordDraft(seconds: Double) {
        guard seconds > 0, seconds.isFinite else { return }
        if !hasDraftSample {
            draftSecondsEMA = seconds
            hasDraftSample = true
        } else {
            draftSecondsEMA = emaAlpha * seconds + (1.0 - emaAlpha) * draftSecondsEMA
        }
    }

    /// Updates online EMA of verifier latency for batch size `verifyRows = 1 + k`.
    public mutating func recordVerify(verifyRows m: Int, seconds: Double) {
        guard m >= 1, m < verifySecondsEMA.count, seconds > 0, seconds.isFinite else { return }
        if !hasVerifySample[m] {
            verifySecondsEMA[m] = seconds
            hasVerifySample[m] = true
        } else {
            verifySecondsEMA[m] = emaAlpha * seconds + (1.0 - emaAlpha) * verifySecondsEMA[m]
        }
    }

    /// Computes optimal draft budget `k* in 1...probs.count` maximizing expected tokens/sec:
    /// `E[accepted(k)] / (t_draft + t_verify(1 + k))` where `E[accepted(k)] = 1 + sum_{m=1..k} prod_{i<m} p_i`.
    public func optimalDraftCount(confidences probs: [Float], fallbackMax: Int? = nil) -> Int {
        let maxK = min(maxDrafts, min(probs.count, fallbackMax ?? probs.count))
        guard maxK >= 1 else { return 0 }
        let tDraft = hasDraftSample ? draftSecondsEMA : 1.0
        var bestK = maxK
        var bestScore = -Double.infinity
        var survival = 1.0
        var expectedTokens = 1.0
        for k in 1...maxK {
            let pPrev = Double(min(1.0, max(0.0, probs[k - 1])))
            survival *= pPrev
            expectedTokens += survival
            let m = 1 + k
            let tVer = hasVerifySample[m] ? verifySecondsEMA[m] : interpolatedVerifyTime(m: m, tDraft: tDraft)
            let denom = max(1e-9, tDraft + tVer)
            let score = expectedTokens / denom
            if score > bestScore {
                bestScore = score
                bestK = k
            }
        }
        return bestK
    }

    private func interpolatedVerifyTime(m: Int, tDraft: Double) -> Double {
        let emAs = verifySecondsEMA
        let valid = hasVerifySample
        func factor(_ rows: Int) -> Double {
            Self.verifyCostFactor(
                verifyRows: rows, numExperts: numExperts, expertsPerTok: expertsPerTok,
                residentExpertsPerLayer: residentExpertsPerLayer, coldStagingSlots: coldStagingSlots,
                coldMissCostMultiplier: coldMissCostMultiplier, observedColdMissRate: emaColdMissRate)
        }
        var lo = -1
        for i in stride(from: m - 1, through: 1, by: -1) where valid[i] { lo = i; break }
        var hi = -1
        for i in (m + 1)..<valid.count where valid[i] { hi = i; break }
        let fM = factor(m)
        if lo >= 1 && hi > lo {
            let fLo = factor(lo)
            let fHi = factor(hi)
            let span = fHi - fLo
            let frac = span > 1e-9 ? (fM - fLo) / span : Double(m - lo) / Double(hi - lo)
            return emAs[lo] + frac * (emAs[hi] - emAs[lo])
        }
        if lo >= 1 {
            return emAs[lo] * (fM / max(1e-9, factor(lo)))
        }
        if hi >= 1 {
            return emAs[hi] * (fM / max(1e-9, factor(hi)))
        }
        let baseRatio = (numExperts > 0 && expertsPerTok > 0) ? 2.5 : 2.0
        return max(tDraft * baseRatio, 1e-6) * fM
    }
}
