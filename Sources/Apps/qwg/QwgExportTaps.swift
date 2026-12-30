// QwgExportTaps.swift — Offline DFlash-2 tap, layer-input dir, and teacher top-K logprob exporter.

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
        abstract: "Export target-trunk hidden taps (BF16 raw bits), layer-input dirs, and optional top-K logprobs."
    )

    @Argument(help: "Model directory, name in ~/.qwg/models, alias, or .qwp pack.")
    var pack: String? = nil

    @Option(name: [.customLong("model"), .customShort("m")],
            help: "Model directory, name in ~/.qwg/models, or alias.")
    var modelOption: String? = nil

    @Option(name: .customLong("source-hf"),
            help: "HuggingFace or MLX8 safetensors model directory (auto-enables layer streaming).")
    var sourceHF: String? = nil

    @Option(name: .customLong("shards"),
            help: "Directory containing manifest.json and shard_*.safetensors.")
    var shardsDir: String

    @Option(name: .customLong("out"),
            help: "Output .safetensors path (required unless --layer-tap-dir is specified).")
    var outPath: String? = nil

    @Option(name: .customLong("layer-tap-dir"),
            help: "Output directory for per-layer pre-input layer_XXX_in.safetensors + manifest.json.")
    var layerTapDir: String? = nil

    @Option(name: .customLong("tap-layers"),
            help: "Comma-separated virtual layer IDs or 'all' for --layer-tap-dir (default: all).")
    var tapLayersSpec: String? = nil

    @Option(name: .customLong("layers"),
            help: "Comma-separated target layer IDs or 'none' (default: auto-selected via --num-taps).")
    var layersCSV: String? = nil

    @Option(name: .customLong("num-taps"),
            help: "Number of auto-selected target layers when --layers is omitted (0 disables taps; default: 5).")
    var numTaps: Int = 5

    @Option(name: .customLong("topk"),
            help: "Top-K teacher logprobs to export per token (0 disables logprobs; default: 0).")
    var topK: Int = 0

    @Flag(name: .customLong("topk-supervised-next"),
          help: "Export sparse CSR teacher top-K only at supervised next-token positions (loss_mask[t+1] > 0).")
    var topKSupervisedNext: Bool = false

    @Flag(name: .customLong("stream-layers"),
          inversion: .prefixedNo,
          help: "Stream model weights layer-by-layer (auto-enabled for HF/MLX dirs, --layer-tap-dir, or budget overflow).")
    var streamLayers: Bool? = nil

    @Option(name: .customLong("companion-ngram"),
            help: "Explicit path to a HyperStream PLE companion .ngram file or shard directory.")
    var companionNgram: String? = nil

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

    @Flag(name: .customLong("force-tier-b"),
          help: "Force disk-backed Tier B activation paging during layer-stream export.")
    var forceTierB: Bool = false

    @Option(name: .customLong("hc-tap-reduction"),
            help: "HyperConnections tap reduction mode: stream_mean or next_attn_hc (default: stream_mean).")
    var hcTapReductionRaw: String = "stream_mean"

    func run() throws {
        final class RunBox: @unchecked Sendable {
            let cmd: ExportTaps
            var error: Error?
            init(_ cmd: ExportTaps) { self.cmd = cmd }
        }
        let box = RunBox(self)
        let sem = DispatchSemaphore(value: 0)
        let worker = Thread {
            defer { sem.signal() }
            do { try box.cmd.runBody() }
            catch { box.error = error }
        }
        worker.stackSize = 8 * 1024 * 1024
        worker.start()
        sem.wait()
        if let err = box.error { throw err }
    }

    private func runBody() throws {
        _ = loadVision
        guard outPath != nil || layerTapDir != nil else {
            throw ValidationError("missing output: specify --out <path.safetensors> and/or --layer-tap-dir <dir>")
        }
        if topKSupervisedNext {
            guard outPath != nil else {
                throw ValidationError("--topk-supervised-next requires --out <path.safetensors>")
            }
            guard topK > 0 else {
                throw ValidationError("--topk-supervised-next requires --topk > 0")
            }
        }

        let ignoreProfile = noProfile || ProcessInfo.processInfo.environment["QWG_NO_PROFILE"] == "1"
        let loadedSettings = QWSettingsManager.shared.loadSettings()
        var baseSettings = ignoreProfile ? QWServerSettings() : loadedSettings
        if ignoreProfile { baseSettings.modelAliases = loadedSettings.modelAliases }

        let rawModel = sourceHF ?? modelOption ?? pack ?? baseSettings.modelPackPath
        let resolvedPack = sourceHF.map { $0.expandingTildePath } ?? baseSettings.resolveModelReference(rawModel).packPath
        guard !resolvedPack.isEmpty else {
            throw ValidationError("missing model (specify <pack>, --model, or --source-hf <dir>)")
        }

        let packURL = URL(fileURLWithPath: resolvedPack).standardizedFileURL
        let location = try QWModelLocation(url: packURL, assetsOverride: nil)
        let light = try QWModelRuntimeAssets.loadDescriptorAndDefaults(
            packPath: resolvedPack, assetsOverride: location.assets, validateChatTemplate: false)
        let desc = try light.descriptor.withInkling2HFQuantConfig(in: light.assetsURL)
        let geometry = QWModelGeometry(descriptor: desc)

        let shardsURL = URL(fileURLWithPath: shardsDir.expandingTildePath, isDirectory: true)
        var dataset = try QWTapExportShardDataset.load(shardsDir: shardsURL, maxRows: maxRows)

        let companionURL = Self.resolveCompanionQWP(descriptor: desc, baseDir: location.assets, settings: baseSettings)
        let headerTokSHA = try resolveTokenizerSHA(assetsURL: location.assets, companionURL: companionURL, dataset: dataset)

        let numLayers = desc.numLayers
        let plan = geometry.executionPlan.isEmpty ? Array(0..<numLayers) : geometry.executionPlan
        let numVirtualLayers = max(numLayers, max(geometry.numVirtualLayers, plan.count))
        let isInkling2 = desc.inkling2Config != nil
        let targetLayerIds = try resolveTargetLayers(numVirtualLayers: numVirtualLayers)
        if topKSupervisedNext && !targetLayerIds.isEmpty {
            throw ValidationError("--topk-supervised-next writes CSR teacher top-K only; pass --num-taps 0 or --layers none")
        }
        let tapDirLayers = try resolveLayerTapDirLayers(numVirtualLayers: numVirtualLayers)
        let virtualLayerCapture = isInkling2 || (numVirtualLayers > numLayers)

        let headVocab = desc.inkling2Config?.unpaddedVocabSize ?? desc.vocab
        guard topK >= 0, topK <= headVocab else {
            throw ValidationError("--topk \(topK) out of range 0...\(headVocab)")
        }

        let effectiveKV = try QWCli.resolveKVMode((kvMode ?? "f16").lowercased())
        let kvRaw = (kvMode ?? "f16").lowercased()
        let maxRowLen = Int(dataset.rowLengths.max() ?? 1)
        let requiredContext = maxRowLen + 64
        let alignedReq = max(4096, ((requiredContext + 255) / 256) * 256)
        let defaultContext = min(desc.maxPositionEmbeddings, alignedReq)
        let effectiveContext = max(contextTokens ?? defaultContext, requiredContext)
        try QWCli.validateContextBudget(tokens: effectiveContext)

        let modelName = QWModelRoot.canonicalModelName(for: packURL)
        let effectivePair = QWSettingsManager.shared.effectiveSettings(
            forModel: modelName.isEmpty ? baseSettings.modelName : modelName,
            packPath: resolvedPack, base: baseSettings, ignoreProfile: ignoreProfile)
        var tuning = effectivePair.settings.resolvedEngineTuning
        tuning.moeSpecBudget = 0
        if let osReserveGiB { tuning.osReserveGiB = osReserveGiB }
        if let streamNgrams { tuning.streamNgrams = streamNgrams }
        let chunkSize = QWPrefillLimits.clampedRows(
            prefillChunkSize ?? QWServerSettings.recommendedPrefillChunkSize(for: desc))

        let hcTapReduction = hcTapReductionRaw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard hcTapReduction == "stream_mean" || hcTapReduction == "next_attn_hc" else {
            throw ValidationError("invalid --hc-tap-reduction '\(hcTapReductionRaw)' (expected stream_mean or next_attn_hc)")
        }

        let autoStream = topKSupervisedNext || QWLayerStreamTapRunner.shouldAutoStream(
            packURL: packURL,
            layerTapDirRequested: layerTapDir != nil, osReserveGiB: osReserveGiB ?? tuning.osReserveGiB)
        let useStreamLayers = streamLayers ?? autoStream
        if !useStreamLayers && (layerTapDir != nil || sourceHF != nil || topKSupervisedNext) {
            throw ValidationError("--no-stream-layers is incompatible with --layer-tap-dir, --source-hf, or --topk-supervised-next")
        }
        if useStreamLayers && hcTapReduction == "next_attn_hc" {
            throw ValidationError("--hc-tap-reduction next_attn_hc requires resident export (--no-stream-layers)")
        }

        try QWEngineInstanceLock.acquireEngineLock()
        defer { QWEngineInstanceLock.releaseEngineLock() }

        let t0 = DispatchTime.now().uptimeNanoseconds
        if useStreamLayers {
            try runStreamingExport(
                packURL: packURL, descriptor: desc, plan: plan,
                numVirtualLayers: numVirtualLayers, headVocab: headVocab,
                virtualLayerCapture: virtualLayerCapture, targetLayerIds: targetLayerIds,
                tapDirLayers: tapDirLayers, dataset: &dataset, headerTokSHA: headerTokSHA,
                effectiveKV: effectiveKV, kvRaw: kvRaw, chunkSize: chunkSize,
                osReserve: osReserveGiB ?? tuning.osReserveGiB, modelName: modelName, t0: t0)
        } else {
            try runResidentExport(
                resolvedPack: resolvedPack, descriptor: desc,
                numVirtualLayers: numVirtualLayers, headVocab: headVocab,
                virtualLayerCapture: virtualLayerCapture, targetLayerIds: targetLayerIds,
                dataset: &dataset, headerTokSHA: headerTokSHA,
                effectiveKV: effectiveKV, effectiveContext: effectiveContext,
                chunkSize: chunkSize, tuning: tuning, hcTapReduction: hcTapReduction, t0: t0)
        }
    }

    private func runStreamingExport(
        packURL: URL,
        descriptor: QWModelDescriptor,
        plan: [Int],
        numVirtualLayers: Int,
        headVocab: Int,
        virtualLayerCapture: Bool,
        targetLayerIds: [Int],
        tapDirLayers: [Int],
        dataset: inout QWTapExportShardDataset,
        headerTokSHA: String,
        effectiveKV: QWKVMode,
        kvRaw: String,
        chunkSize: Int,
        osReserve: Double?,
        modelName: String,
        t0: UInt64
    ) throws {
        let outURL = outPath.map { URL(fileURLWithPath: $0.expandingTildePath, isDirectory: false).standardizedFileURL }
        let scratchDir = outURL?.deletingLastPathComponent()
            ?? layerTapDir.map { URL(fileURLWithPath: $0.expandingTildePath, isDirectory: true).standardizedFileURL }
            ?? FileManager.default.temporaryDirectory

        let supData: (flatPositions: [Int], rowSupOffsets: [Int64])? = topKSupervisedNext
            ? dataset.supervisedNextTokenIndices() : nil

        var standardWriter: QWTapExportStreamWriter?
        var csrWriter: QWCSRTeacherStreamWriter?
        if let outURL {
            if let sup = supData {
                csrWriter = try QWCSRTeacherStreamWriter(
                    outputURL: outURL, rowSupOffsets: sup.rowSupOffsets,
                    topK: topK, vocabSize: headVocab, tokenizerSHA256: headerTokSHA, noCache: true)
            } else {
                standardWriter = try QWTapExportStreamWriter(
                    outputURL: outURL, dataset: dataset, targetLayerIds: targetLayerIds,
                    virtualLayerCapture: virtualLayerCapture, numVirtualLayers: numVirtualLayers,
                    hiddenSize: descriptor.hidden, vocabSize: headVocab, topK: topK,
                    tokenizerSHA256: headerTokSHA, noCache: true)
            }
        }
        dataset.releasePaddedTensors()

        var dirWriter: QWLayerTapDirWriter?
        if let dirRaw = layerTapDir {
            let dirURL = URL(fileURLWithPath: dirRaw.expandingTildePath, isDirectory: true).standardizedFileURL
            let layout = QWLayerStreamTapRunner.residualLayout(
                descriptor: descriptor, packURL: packURL, totalTokens: dataset.totalTokens)
            let streams = max(1, layout.residualWidth / max(1, descriptor.hidden))
            let manifest = QWLayerTapDirWriter.Manifest(
                modelId: modelName.isEmpty ? packURL.lastPathComponent : modelName,
                sourceRevision: packURL.lastPathComponent,
                tokenizerSHA256: headerTokSHA,
                numRows: dataset.numRows, numLayers: numVirtualLayers, executionPlan: plan,
                hiddenSize: descriptor.hidden, streamCount: streams, residualWidth: layout.residualWidth,
                dtype: "BF16", tapLayers: tapDirLayers,
                rowOffsets: dataset.rowOffsets, rowLengths: dataset.rowLengths)
            dirWriter = try QWLayerTapDirWriter(
                directoryURL: dirURL, manifest: manifest,
                positionIds: dataset.activePositionIds(), docIds: dataset.activeDocIds())
        }

        let totalTokens = dataset.totalTokens
        var tapStaging: QWLayerMajorTapStaging?
        defer { tapStaging?.finish() }
        var readScratch: [UInt16] = []

        let runnerConfig = QWLayerStreamTapConfig(
            activeInputIds: dataset.activeInputIds,
            rowOffsets: dataset.rowOffsets.map(Int.init),
            rowLengths: dataset.rowLengths.map(Int.init),
            targetLayerIds: targetLayerIds,
            layerTapDirLayers: tapDirLayers,
            topK: topK,
            supervisedFlatPositions: supData?.flatPositions,
            kvMode: effectiveKV,
            kvModeRaw: kvRaw,
            maxChunkRows: chunkSize,
            scratchDirectory: scratchDir,
            osReserveGiB: osReserve,
            forceTierB: forceTierB
        )

        let callbacks = QWLayerStreamTapCallbacks(
            onTargetTapSlice: { slot, tokStart, tokCount, bf16 in
                try tapStaging?.appendSlotSlice(slot: slot, tokenStart: tokStart, tokenCount: tokCount, bf16U16: bf16)
            },
            onLayerDirBegin: { layerIdx in dirWriter?.beginLayerWrite(layerIndex: layerIdx) },
            onLayerDirChunk: { bytes in dirWriter?.enqueueLayerChunk(bf16Bytes: bytes) },
            onLayerDirEnd: { dirWriter?.endLayerWrite() },
            onTopKChunk: { tokStart, tokCount, ids, lps in
                if let csr = csrWriter {
                    try ids.withUnsafeBufferPointer { iBuf in
                        try lps.withUnsafeBufferPointer { lBuf in
                            try csr.appendChunk(supervisedTokenCount: tokCount, topKIndices: iBuf, topKLogprobsF16Bits: lBuf)
                        }
                    }
                    return
                }
                guard let stdW = standardWriter else { return }
                let tapElems = tokCount * targetLayerIds.count * descriptor.hidden
                if readScratch.count < tapElems { readScratch = [UInt16](repeating: 0, count: tapElems) }
                try readScratch.withUnsafeMutableBufferPointer { rBuf in
                    let sub = UnsafeMutableBufferPointer(start: rBuf.baseAddress, count: tapElems)
                    if let st = tapStaging, tapElems > 0 {
                        try st.readTokenSlice(tokenStart: tokStart, tokenCount: tokCount, into: sub)
                    }
                    try ids.withUnsafeBufferPointer { iBuf in
                        try lps.withUnsafeBufferPointer { lBuf in
                            try stdW.appendChunk(
                                tokenCount: tokCount,
                                tapsBF16U16: UnsafeBufferPointer(sub),
                                topKIndices: iBuf,
                                topKLogprobsF16Bits: lBuf)
                        }
                    }
                }
            },
            onBudgetPlanned: { budget in
                guard standardWriter != nil, !targetLayerIds.isEmpty else { return }
                tapStaging = try QWLayerMajorTapStaging(
                    totalTokens: totalTokens, kTaps: targetLayerIds.count,
                    hiddenSize: descriptor.hidden, scratchDir: scratchDir,
                    memoryThresholdBytes: budget.tapStagingMemoryThresholdBytes)
            },
            onProgress: { msg in
                FileHandle.standardError.write(Data((msg + "\n").utf8))
            }
        )

        let runSummary = try QWLayerStreamTapRunner.runFromCheckpoint(
            packURL: packURL, descriptor: descriptor,
            companionNgramPath: companionNgram?.expandingTildePath,
            config: runnerConfig, callbacks: callbacks)

        if let stdW = standardWriter, topK == 0 {
            let drainChunk = 2048
            let kElems = targetLayerIds.count * descriptor.hidden
            var buf = [UInt16](repeating: 0, count: min(drainChunk, max(1, dataset.totalTokens)) * kElems)
            let emptyI = UnsafeBufferPointer<Int32>(start: nil, count: 0)
            let emptyL = UnsafeBufferPointer<UInt16>(start: nil, count: 0)
            var tok0 = 0
            while tok0 < dataset.totalTokens {
                let n = min(drainChunk, dataset.totalTokens - tok0)
                let elems = n * kElems
                try buf.withUnsafeMutableBufferPointer { rBuf in
                    let sub = UnsafeMutableBufferPointer(start: rBuf.baseAddress, count: elems)
                    if let st = tapStaging, elems > 0 {
                        try st.readTokenSlice(tokenStart: tok0, tokenCount: n, into: sub)
                    }
                    try stdW.appendChunk(
                        tokenCount: n, tapsBF16U16: UnsafeBufferPointer(sub),
                        topKIndices: emptyI, topKLogprobsF16Bits: emptyL)
                }
                tok0 += n
            }
        }
        tapStaging?.finish()
        try standardWriter?.finish()
        try csrWriter?.finish()
        try dirWriter?.finish()

        try emitSummaryJSON(
            outPath: outURL?.path, layerTapDir: layerTapDir.map { URL(fileURLWithPath: $0.expandingTildePath).standardizedFileURL.path },
            dataset: dataset, targetLayerIds: targetLayerIds, tapDirLayers: tapDirLayers,
            numVirtualLayers: numVirtualLayers, headerTokSHA: headerTokSHA,
            streamLayers: true, hcTapReduction: "stream_mean", activationTier: runSummary.activationTier.rawValue,
            peakWiredBytes: runSummary.peakWiredBytes,
            supervisedTokens: supData?.flatPositions.count, t0: t0)
    }

    private func runResidentExport(
        resolvedPack: String,
        descriptor: QWModelDescriptor,
        numVirtualLayers: Int,
        headVocab: Int,
        virtualLayerCapture: Bool,
        targetLayerIds: [Int],
        dataset: inout QWTapExportShardDataset,
        headerTokSHA: String,
        effectiveKV: QWKVMode,
        effectiveContext: Int,
        chunkSize: Int,
        tuning: QWEngineTuning,
        hcTapReduction: String,
        t0: UInt64
    ) throws {
        guard let outPath else {
            throw ValidationError("resident mode requires --out <path.safetensors>")
        }
        let options = QWEngineBuildOptions(
            packPath: resolvedPack, maxTokens: effectiveContext,
            kvMode: String(describing: effectiveKV),
            osReserveGiB: osReserveGiB ?? tuning.osReserveGiB,
            prefillChunkSize: chunkSize, prefixCacheDirectory: nil, cacheConfig: nil,
            mtpDrafts: 0, mtpBackend: nil, lsaConfig: QWLSAConfig(mode: .off, mzfMode: .off),
            maxConcurrentSessions: 1, tuning: tuning)
        let engine = try QWEngine(options: options, descriptor: descriptor)
        let outURL = URL(fileURLWithPath: outPath.expandingTildePath, isDirectory: false).standardizedFileURL
        let writer = try QWTapExportStreamWriter(
            outputURL: outURL, dataset: dataset, targetLayerIds: targetLayerIds,
            virtualLayerCapture: virtualLayerCapture, numVirtualLayers: numVirtualLayers,
            hiddenSize: descriptor.hidden, vocabSize: headVocab, topK: topK,
            tokenizerSHA256: headerTokSHA, hcTapReduction: hcTapReduction, noCache: true)
        dataset.releasePaddedTensors()

        try engine.exportPrefillTaps(
            sequences: dataset.sequences, targetLayerIds: targetLayerIds,
            virtualLayerCapture: virtualLayerCapture, topK: topK,
            hcTapReduction: hcTapReduction
        ) { _, chunk in
            try writer.appendChunk(
                tokenCount: chunk.tokenCount, tapsBF16U16: chunk.tapsBF16U16,
                topKIndices: chunk.topKIndices, topKLogprobsF16Bits: chunk.topKLogprobsF16Bits)
        }
        try writer.finish()

        try emitSummaryJSON(
            outPath: outURL.path, layerTapDir: nil,
            dataset: dataset, targetLayerIds: targetLayerIds, tapDirLayers: [],
            numVirtualLayers: numVirtualLayers, headerTokSHA: headerTokSHA,
            streamLayers: false, hcTapReduction: hcTapReduction,
            activationTier: nil, peakWiredBytes: nil, supervisedTokens: nil, t0: t0)
    }

    private func resolveTokenizerSHA(
        assetsURL: URL,
        companionURL: URL?,
        dataset: QWTapExportShardDataset
    ) throws -> String {
        let modelTokSHA: String?
        if allowTokenizerMismatch {
            modelTokSHA = try? QWCli.computeModelTokenizerSHA256(modelDir: assetsURL, companionQWP: companionURL)
        } else {
            modelTokSHA = try QWCli.computeModelTokenizerSHA256(modelDir: assetsURL, companionQWP: companionURL)
        }
        if !allowTokenizerMismatch, let mSHA = modelTokSHA, !dataset.tokenizerSHA256.isEmpty, dataset.tokenizerSHA256 != mSHA {
            throw QWTapExportIOError.tokenizerMismatch(model: mSHA, shard: dataset.tokenizerSHA256)
        }
        return dataset.tokenizerSHA256.isEmpty ? (modelTokSHA ?? "") : dataset.tokenizerSHA256
    }

    private func resolveTargetLayers(numVirtualLayers: Int) throws -> [Int] {
        if let rawCSV = layersCSV {
            let trimmedAll = rawCSV.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if trimmedAll == "none" || trimmedAll.isEmpty { return [] }
            let parsed = try rawCSV.split(separator: ",").map { part -> Int in
                let trimmed = part.trimmingCharacters(in: .whitespacesAndNewlines)
                guard let v = Int(trimmed) else { throw ValidationError("invalid layer ID '\(trimmed)' in --layers") }
                return v
            }
            guard !parsed.isEmpty, Set(parsed).count == parsed.count else {
                throw ValidationError("--layers must contain unique integer IDs or 'none'")
            }
            for lid in parsed where !(0...numVirtualLayers).contains(lid) {
                throw ValidationError("--layers ID \(lid) out of range 0...\(numVirtualLayers)")
            }
            return parsed
        }
        if outPath == nil || topKSupervisedNext || numTaps == 0 { return [] }
        return try QWCli.selectDefaultTargetLayerIds(numVirtualLayers: numVirtualLayers, numTaps: numTaps)
    }

    private func resolveLayerTapDirLayers(numVirtualLayers: Int) throws -> [Int] {
        guard layerTapDir != nil else { return [] }
        let spec = (tapLayersSpec ?? "all").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if spec == "all" || spec.isEmpty { return Array(0..<numVirtualLayers) }
        let parsed = try spec.split(separator: ",").map { part -> Int in
            let trimmed = part.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let v = Int(trimmed) else { throw ValidationError("invalid layer ID '\(trimmed)' in --tap-layers") }
            return v
        }
        guard !parsed.isEmpty, Set(parsed).count == parsed.count else {
            throw ValidationError("--tap-layers must be 'all' or unique integer IDs")
        }
        for lid in parsed where !(0..<numVirtualLayers).contains(lid) {
            throw ValidationError("--tap-layers ID \(lid) out of range 0..<\(numVirtualLayers)")
        }
        return parsed
    }

    private static func resolveCompanionQWP(
        descriptor: QWModelDescriptor,
        baseDir: URL,
        settings: QWServerSettings
    ) -> URL? {
        guard let raw = descriptor.qwegnCompanionQWP, !raw.isEmpty else { return nil }
        let expanded = raw.expandingTildePath
        if expanded.hasPrefix("/") { return URL(fileURLWithPath: expanded).standardizedFileURL }
        let rel = baseDir.appendingPathComponent(expanded).standardizedFileURL
        if FileManager.default.fileExists(atPath: rel.path) { return rel }
        let resolved = settings.resolveModelReference(raw).packPath
        return resolved.isEmpty ? nil : URL(fileURLWithPath: resolved).standardizedFileURL
    }

    private func emitSummaryJSON(
        outPath: String?,
        layerTapDir: String?,
        dataset: QWTapExportShardDataset,
        targetLayerIds: [Int],
        tapDirLayers: [Int],
        numVirtualLayers: Int,
        headerTokSHA: String,
        streamLayers: Bool,
        hcTapReduction: String,
        activationTier: String?,
        peakWiredBytes: Int?,
        supervisedTokens: Int?,
        t0: UInt64
    ) throws {
        let elapsed = Double(DispatchTime.now().uptimeNanoseconds &- t0) * 1e-9
        let tokPerSec = QWStatFormat.tokensPerSecond(tokens: dataset.totalTokens, seconds: elapsed) ?? 0.0
        var summary: [String: Any] = [
            "num_rows": dataset.numRows,
            "total_tokens": dataset.totalTokens,
            "target_layer_ids": targetLayerIds,
            "num_virtual_layers": numVirtualLayers,
            "topk": topK,
            "topk_supervised_next": topKSupervisedNext,
            "stream_layers": streamLayers,
            "hc_tap_reduction": hcTapReduction,
            "tokenizer_sha256": headerTokSHA,
            "elapsed_sec": elapsed,
            "tokens_per_sec": tokPerSec,
        ]
        if let outPath { summary["out_path"] = outPath }
        if let layerTapDir {
            summary["layer_tap_dir"] = layerTapDir
            summary["tap_layers"] = tapDirLayers
        }
        if let activationTier { summary["activation_tier"] = activationTier }
        if let peakWiredBytes { summary["peak_wired_bytes"] = peakWiredBytes }
        if let supervisedTokens { summary["supervised_tokens"] = supervisedTokens }
        let summaryData = try JSONSerialization.data(
            withJSONObject: summary, options: [.sortedKeys, .withoutEscapingSlashes])
        FileHandle.standardOutput.write(summaryData)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}
