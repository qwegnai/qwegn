// QwgExportTaps.swift — Offline DFlash-2 tap & teacher top-K logprob exporter subcommand.

import ArgumentParser
import Foundation
import QWCli
import QWCore
import QWEngine
import QWKV
import QWQuant
import QWServer
import QWToken

struct ExportTaps: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "export-taps",
        abstract: "Export target-trunk hidden taps (BF16 raw bits) and optional top-K logprobs to .safetensors."
    )

    @Argument(help: "Model directory, name in ~/.qwg/models, alias, or .qwp pack.")
    var pack: String? = nil

    @Option(name: [.customLong("model"), .customShort("m")],
            help: "Model directory, name in ~/.qwg/models, or alias.")
    var modelOption: String? = nil

    @Option(name: .customLong("shards"),
            help: "Directory containing manifest.json and shard_*.safetensors.")
    var shardsDir: String

    @Option(name: .customLong("out"),
            help: "Output .safetensors path for cached target taps.")
    var outPath: String

    @Option(name: .customLong("layers"),
            help: "Comma-separated target layer IDs (default: auto-selected via selectDefaultTargetLayerIds).")
    var layersCSV: String? = nil

    @Option(name: .customLong("num-taps"),
            help: "Number of auto-selected target layers when --layers is omitted (default: 5).")
    var numTaps: Int = 5

    @Option(name: .customLong("topk"),
            help: "Top-K teacher logprobs to export per token (0 disables logprobs; default: 0).")
    var topK: Int = 0

    @Option(name: .customLong("max-rows"),
            help: "Maximum number of rows to export from --shards.")
    var maxRows: Int? = nil

    @Option(name: .customLong("kv-mode"),
            help: "KV cache precision for prefill (f16, q8, or q4; default: f16).")
    var kvMode: String? = nil

    @Option(name: .customLong("context-tokens"),
            help: "Explicit KV context capacity override.")
    var contextTokens: Int? = nil

    @Option(name: .customLong("prefill-chunk"),
            help: "Explicit prefill chunk row count override.")
    var prefillChunkSize: Int? = nil

    @Option(name: .customLong("os-reserve"),
            help: "Override OS RAM reserve in GiB.")
    var osReserveGiB: Double? = nil

    @Flag(name: .customLong("no-profile"),
          help: "Bypass ~/.qwg/settings.json and per-model knob profiles.")
    var noProfile: Bool = false

    @Flag(name: .customLong("load-vision"),
          inversion: .prefixedNo,
          help: "Honor vision-tower residency toggle (text tap export skips vision towers).")
    var loadVision: Bool? = nil

    @Flag(name: .customLong("stream-ngrams"),
          inversion: .prefixedNo,
          help: "Stream PLE N-gram tables from NVMe instead of GPU residency.")
    var streamNgrams: Bool? = nil

    @Flag(name: .customLong("allow-tokenizer-mismatch"),
          help: "Allow exporting even if shard manifest tokenizer_sha256 differs from model assets.")
    var allowTokenizerMismatch: Bool = false

    func run() throws {
        _ = loadVision
        let ignoreProfile = noProfile || ProcessInfo.processInfo.environment["QWG_NO_PROFILE"] == "1"
        let loadedSettings = QWSettingsManager.shared.loadSettings()
        var baseSettings = ignoreProfile ? QWServerSettings() : loadedSettings
        if ignoreProfile { baseSettings.modelAliases = loadedSettings.modelAliases }

        let rawModel = modelOption ?? pack ?? baseSettings.modelPackPath
        let resolvedPack = baseSettings.resolveModelReference(rawModel).packPath
        guard !resolvedPack.isEmpty else {
            throw ValidationError("missing model (specify <pack> or --model <name|alias|path>)")
        }

        let location = try QWModelLocation(url: URL(fileURLWithPath: resolvedPack), assetsOverride: nil)
        let runtimeAssets = try QWModelRuntimeAssets.load(packPath: resolvedPack, assetsOverride: location.assets)
        let desc = runtimeAssets.descriptor
        let geometry = QWModelGeometry(descriptor: desc)

        let shardsURL = URL(fileURLWithPath: shardsDir.expandingTildePath, isDirectory: true)
        let dataset = try QWTapExportShardDataset.load(shardsDir: shardsURL, maxRows: maxRows)

        let modelTokSHA: String?
        if allowTokenizerMismatch {
            modelTokSHA = try? QWCli.computeModelTokenizerSHA256(modelDir: location.assets)
        } else {
            modelTokSHA = try QWCli.computeModelTokenizerSHA256(modelDir: location.assets)
        }
        if !allowTokenizerMismatch,
           let mSHA = modelTokSHA,
           !dataset.tokenizerSHA256.isEmpty,
           dataset.tokenizerSHA256 != mSHA {
            throw QWTapExportIOError.tokenizerMismatch(model: mSHA, shard: dataset.tokenizerSHA256)
        }
        let headerTokSHA = dataset.tokenizerSHA256.isEmpty ? (modelTokSHA ?? "") : dataset.tokenizerSHA256

        let numLayers = desc.numLayers
        let planCount = geometry.executionPlan.isEmpty ? numLayers : geometry.executionPlan.count
        let numVirtualLayers = max(numLayers, max(geometry.numVirtualLayers, planCount))
        let isInkling2 = desc.inkling2Config != nil
        let targetLayerIds: [Int]
        if let rawCSV = layersCSV {
            let parsed = try rawCSV.split(separator: ",").map { part -> Int in
                let trimmed = part.trimmingCharacters(in: .whitespacesAndNewlines)
                guard let v = Int(trimmed) else {
                    throw ValidationError("invalid layer ID '\(trimmed)' in --layers")
                }
                return v
            }
            guard !parsed.isEmpty, Set(parsed).count == parsed.count else {
                throw ValidationError("--layers must contain non-empty unique integer IDs")
            }
            for lid in parsed where !(0...numVirtualLayers).contains(lid) {
                throw ValidationError("--layers ID \(lid) out of range 0...\(numVirtualLayers)")
            }
            targetLayerIds = parsed
        } else {
            targetLayerIds = try QWCli.selectDefaultTargetLayerIds(
                numVirtualLayers: numVirtualLayers, numTaps: numTaps
            )
        }
        let virtualLayerCapture = isInkling2 || (numVirtualLayers > numLayers)

        let headVocab = desc.inkling2Config?.unpaddedVocabSize ?? desc.vocab
        guard topK >= 0, topK <= headVocab else {
            throw ValidationError("--topk \(topK) out of range 0...\(headVocab)")
        }

        let effectiveKV = try QWCli.resolveKVMode((kvMode ?? "f16").lowercased())
        let maxRowLen = dataset.sequences.map(\.count).max() ?? 1
        let requiredContext = maxRowLen + 64
        let alignedReq = max(4096, ((requiredContext + 255) / 256) * 256)
        let defaultContext = min(desc.maxPositionEmbeddings, alignedReq)
        let effectiveContext = max(contextTokens ?? defaultContext, requiredContext)
        try QWCli.validateContextBudget(tokens: effectiveContext)

        let modelName = QWModelRoot.canonicalModelName(for: URL(fileURLWithPath: resolvedPack))
        let effectivePair = QWSettingsManager.shared.effectiveSettings(
            forModel: modelName.isEmpty ? baseSettings.modelName : modelName,
            packPath: resolvedPack,
            base: baseSettings,
            ignoreProfile: ignoreProfile
        )
        var tuning = effectivePair.settings.resolvedEngineTuning
        tuning.moeSpecBudget = 0
        if let osReserveGiB { tuning.osReserveGiB = osReserveGiB }
        if let streamNgrams { tuning.streamNgrams = streamNgrams }

        let chunkSize = QWPrefillLimits.clampedRows(
            prefillChunkSize ?? QWServerSettings.recommendedPrefillChunkSize(for: desc)
        )
        let options = QWEngineBuildOptions(
            packPath: resolvedPack,
            maxTokens: effectiveContext,
            kvMode: String(describing: effectiveKV),
            osReserveGiB: osReserveGiB ?? tuning.osReserveGiB,
            prefillChunkSize: chunkSize,
            prefixCacheDirectory: nil,
            cacheConfig: nil,
            mtpDrafts: 0,
            mtpBackend: nil,
            lsaConfig: QWLSAConfig(mode: .off),
            maxConcurrentSessions: 1,
            tuning: tuning
        )

        try QWEngineInstanceLock.acquireEngineLock()
        defer { QWEngineInstanceLock.releaseEngineLock() }

        let engine = try QWEngine(options: options, descriptor: desc)
        let outURL = URL(fileURLWithPath: outPath.expandingTildePath, isDirectory: false).standardizedFileURL
        let writer = try QWTapExportStreamWriter(
            outputURL: outURL,
            dataset: dataset,
            targetLayerIds: targetLayerIds,
            virtualLayerCapture: virtualLayerCapture,
            numVirtualLayers: numVirtualLayers,
            hiddenSize: desc.hidden,
            vocabSize: headVocab,
            topK: topK,
            tokenizerSHA256: headerTokSHA
        )

        let t0 = DispatchTime.now().uptimeNanoseconds
        try engine.exportPrefillTaps(
            sequences: dataset.sequences,
            targetLayerIds: targetLayerIds,
            virtualLayerCapture: virtualLayerCapture,
            topK: topK
        ) { _, chunk in
            try writer.appendChunk(
                tokenCount: chunk.tokenCount,
                tapsBF16U16: chunk.tapsBF16U16,
                topKIndices: chunk.topKIndices,
                topKLogprobsF16Bits: chunk.topKLogprobsF16Bits
            )
        }
        try writer.finish()

        let elapsed = Double(DispatchTime.now().uptimeNanoseconds &- t0) * 1e-9
        let tokPerSec = QWStatFormat.tokensPerSecond(tokens: dataset.totalTokens, seconds: elapsed) ?? 0.0
        let summary: [String: Any] = [
            "out_path": outURL.path,
            "num_rows": dataset.numRows,
            "total_tokens": dataset.totalTokens,
            "target_layer_ids": targetLayerIds,
            "num_virtual_layers": numVirtualLayers,
            "topk": topK,
            "tokenizer_sha256": headerTokSHA,
            "elapsed_sec": elapsed,
            "tokens_per_sec": tokPerSec,
        ]
        let summaryData = try JSONSerialization.data(
            withJSONObject: summary, options: [.sortedKeys, .withoutEscapingSlashes]
        )
        FileHandle.standardOutput.write(summaryData)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}
