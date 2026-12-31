// QWCliEngineConfigResolver.swift — Deep module resolving CLI flags, settings,
// and model assets into validated QWEngineBuildOptions for `qwg run` and `qwg repl`.

import ArgumentParser
import Foundation
import QWCli
import QWCore
import QWEngine
import QWHead
import QWKV
import QWQuant
import QWServer
import QWToken

struct QWResolvedCliMemoryPack {
    let rootURL: URL
    let manifest: QWMemoryManifest
    let artifact: QWMemoryManifest.CacheArtifact
    let cacheFileURL: URL

    static func resolve(
        explicitRepoPath: String?,
        disableMemoryPack: Bool,
        modelName: String,
        geometryDigest: String,
        preferredKVMode: String?
    ) -> QWResolvedCliMemoryPack? {
        guard !disableMemoryPack else { return nil }
        let startURL: URL
        if let explicitRepoPath, !explicitRepoPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            startURL = URL(fileURLWithPath: explicitRepoPath.expandingTildePath).standardizedFileURL
        } else {
            startURL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).standardizedFileURL
        }
        guard let rootURL = QWMemoryPack.discoverManifestRoot(walkingUpFrom: startURL),
              let manifest = try? QWMemoryManifest.load(from: rootURL),
              let artifact = manifest.matchingCache(
                  modelName: modelName,
                  geometryDigest: geometryDigest,
                  kvMode: preferredKVMode
              ) else {
            return nil
        }
        let cacheURL = manifest.cacheFileURL(for: artifact, rootURL: rootURL)
        guard FileManager.default.fileExists(atPath: cacheURL.path) else {
            return nil
        }
        return QWResolvedCliMemoryPack(
            rootURL: rootURL,
            manifest: manifest,
            artifact: artifact,
            cacheFileURL: cacheURL
        )
    }

    static func resolveVaultPackMount(at rawPath: String, isPrimaryCortex: Bool = false) -> QWMountedVaultSet.PackMount? {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let rootURL = URL(fileURLWithPath: trimmed.expandingTildePath, isDirectory: true).standardizedFileURL
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: rootURL.path, isDirectory: &isDir), isDir.boolValue else {
            return nil
        }
        let manifestURL = QWMemoryManifest.manifestURL(in: rootURL)
        if FileManager.default.fileExists(atPath: manifestURL.path),
           let manifest = try? QWMemoryManifest.load(from: rootURL) {
            var graph = QWMemorySymbolGraph.load(from: rootURL)
            if graph == nil,
               let files = try? QWMemoryPack.discoverFiles(in: rootURL, includeTests: manifest.includeTests) {
                let builtGraph = QWMemorySymbolGraph.build(files: files.map { ($0.relativePath, $0.content) })
                if !builtGraph.declarations.isEmpty { graph = builtGraph }
            }
            return QWMountedVaultSet.PackMount(
                rootURL: rootURL,
                manifest: manifest,
                isPrimaryCortex: isPrimaryCortex,
                symbolGraph: graph
            )
        }
        guard let files = try? QWMemoryPack.discoverFiles(in: rootURL, includeTests: false, includePDFs: true) else {
            return nil
        }
        let packName = rootURL.lastPathComponent
        let built = QWMemoryPack.buildEnvelope(
            packName: packName,
            rootPath: rootURL.path,
            files: files,
            maxTokens: QWMemoryVault.defaultCortexTokenBudget
        )
        let vaultEntries = built.fileEntries.map { entry in
            QWMemoryManifest.FileEntry(
                relativePath: entry.relativePath,
                tier: entry.tier,
                sha256: entry.sha256,
                mtimeEpochSec: entry.mtimeEpochSec,
                byteCount: entry.byteCount,
                tokenOffset: -1,
                tokenCount: entry.tokenCount,
                inCortex: false,
                symbols: entry.symbols,
                sourceKind: entry.sourceKind,
                spanAnchors: entry.spanAnchors
            )
        }
        let contentsByPath = Dictionary(uniqueKeysWithValues: files.map { ($0.relativePath, $0.content) })
        let semIdx = vaultEntries.isEmpty ? nil : QWMemorySemanticIndex.build(
            entries: vaultEntries,
            rootPath: rootURL.path,
            contentsByPath: contentsByPath
        )
        let manifest = QWMemoryManifest(
            packName: packName,
            rootPath: rootURL.path,
            gitHeadSHA: QWMemoryPack.currentGitHeadSHA(in: rootURL),
            files: vaultEntries,
            caches: [],
            semanticIndex: semIdx
        )
        let builtGraph = QWMemorySymbolGraph.build(files: files.map { ($0.relativePath, $0.content) })
        let graph = builtGraph.declarations.isEmpty ? nil : builtGraph
        return QWMountedVaultSet.PackMount(
            rootURL: rootURL,
            manifest: manifest,
            isPrimaryCortex: isPrimaryCortex,
            symbolGraph: graph
        )
    }

    func encodeDeltaTokens(
        chatTemplate: QWChatTemplate,
        tokenizer: QWTokenizer
    ) -> (tokens: [Int], delta: QWMemoryPack.DeltaOverlay) {
        let delta = QWMemoryPack.computeDelta(for: manifest)
        guard delta.hasChanges, !delta.deltaBlock.isEmpty else {
            return ([], delta)
        }
        var opts = QWChatTemplateOptions()
        opts.addGenerationPrompt = false
        opts.enableThinking = .bool(false)
        let sentinel = "__QWG_MEMORY_USER_SENTINEL__"
        let sysMsg: QWJson = .object([
            ("role", .string("system")),
            ("content", .string(delta.deltaBlock))
        ])
        let userMsg: QWJson = .object([
            ("role", .string("user")),
            ("content", .string(sentinel))
        ])
        guard let fullWire = try? chatTemplate.render(messages: [sysMsg, userMsg], options: opts) else {
            return ([], delta)
        }
        let wire = QWMemoryPack.sliceBeforeSentinelUserTurn(fullWire: fullWire, sentinel: sentinel)
        guard let ids = try? tokenizer.encode(wire) else {
            return ([], delta)
        }
        return (ids, delta)
    }
}

struct QWResolvedCliEngineConfig {
    let resolvedPack: String
    public let canonicalModelName: String
    let location: QWModelLocation
    let runtimeAssets: QWModelRuntimeAssets
    let effectiveSettings: QWServerSettings
    let profileApplied: Bool
    let defaultContext: Int
    let effectiveMtpDrafts: Int
    let effectiveMtpBackend: String?
    let resolvedBackend: QWMTPBackend?
    let resolvedSpeculation: QWSpeculativeParameters
    let autoDFlashDraftPackPath: String?
    let resolvedKVMode: QWKVMode
    let tokenizer: QWTokenizer
    let specialTokens: QWModelSpecialTokens
    let lsaConfig: QWLSAConfig
    let resolvedCacheDirURL: URL
    let memoryPack: QWResolvedCliMemoryPack?

    static func resolvePackAndMTP(
        verb: String,
        modelOption: String?,
        pack: String?,
        knobs: QWGKnobOptions,
        dflashWindow: Int?,
        settings: QWServerSettings
    ) throws -> (resolvedPack: String, effectiveMtpDrafts: Int, effectiveMtpBackend: String?, resolvedBackend: QWMTPBackend?) {
        let rawModel = modelOption ?? pack ?? settings.modelPackPath
        let initialPack = settings.resolveModelReference(rawModel).packPath
        guard !initialPack.isEmpty else {
            FileHandle.standardError.write("\(verb): error: missing model (specify <pack> or --model <name|alias|path>)\n".data(using: .utf8)!)
            throw ExitCode(2)
        }
        let resolvedPack = try QWCli.resolveOrAutoPullModelRef(
            rawRef: rawModel,
            resolvedPath: initialPack,
            modelsDirectory: settings.resolvedModelsDirectoryURL,
            verb: verb,
            autoPullCompanion: knobs.mtpDrafts != 0
        )
        var effectiveMtpDrafts = knobs.mtpDrafts ?? 1
        var effectiveMtpBackend = knobs.mtpBackend
        if let bs = dflashWindow {
            guard (2...16).contains(bs) else {
                FileHandle.standardError.write("\(verb): error: --dflash-window must be 2...16 (got \(bs))\n".data(using: .utf8)!)
                throw ExitCode(2)
            }
            effectiveMtpDrafts = bs - 1
            if effectiveMtpBackend == nil {
                effectiveMtpBackend = QWDFlashConfig.inferBackendAndMaxDrafts(packPath: knobs.dflashDraftPack).backend
            }
        }
        if let tk = knobs.dflashTopK {
            guard (1...16).contains(tk) else {
                FileHandle.standardError.write("\(verb): error: --dflash-top-k must be 1...16 (got \(tk))\n".data(using: .utf8)!)
                throw ExitCode(2)
            }
        }
        let resolvedBackend: QWMTPBackend?
        do {
            resolvedBackend = try effectiveMtpBackend.map { try QWMTPBackend.resolve(name: $0) }
        } catch {
            FileHandle.standardError.write("\(verb): error: \(error)\n".data(using: .utf8)!)
            throw ExitCode(2)
        }
        let maxDrafts = 15
        if resolvedBackend == .dflash2, knobs.mtpDrafts == nil, dflashWindow == nil {
            let preferDSpine = QWDFlashFootprint.isDSpineName(effectiveMtpBackend)
            let autoPack = knobs.dflashDraftPack ?? QWDFlashConfig.defaultPackPath(
                for: QWServerSettings.loadPrimaryDescriptor(packPath: resolvedPack),
                targetPackPath: resolvedPack,
                preferDSpine: preferDSpine
            )
            let inferred = QWDFlashConfig.inferBackendAndMaxDrafts(
                packPath: autoPack.isEmpty ? nil : autoPack
            )
            effectiveMtpDrafts = inferred.maxDrafts
        }
        guard effectiveMtpDrafts >= 0 && effectiveMtpDrafts <= maxDrafts else {
            FileHandle.standardError.write("\(verb): error: --mtp-drafts must be 0...\(maxDrafts) (got \(effectiveMtpDrafts))\n".data(using: .utf8)!)
            throw ExitCode(2)
        }
        do {
            _ = try QWMTPBackend.resolveSelection(resolvedBackend, drafts: effectiveMtpDrafts)
        } catch {
            FileHandle.standardError.write("\(verb): error: \(error)\n".data(using: .utf8)!)
            throw ExitCode(2)
        }
        return (resolvedPack, effectiveMtpDrafts, effectiveMtpBackend, resolvedBackend)
    }

    static func resolveAssetsAndKnobs(
        verb: String,
        resolvedPack: String,
        knobs: QWGKnobOptions,
        dflashWindow: Int?,
        initialMtpDrafts: Int,
        effectiveMtpBackend: String?,
        resolvedBackend: QWMTPBackend?,
        image: String?,
        video: String?,
        settings: QWServerSettings,
        validateDefaultContextImmediately: Bool,
        repoPath: String? = nil,
        disableMemoryPack: Bool = false,
        ignoreProfile: Bool = false
    ) throws -> QWResolvedCliEngineConfig {
        let location = try QWModelLocation(url: URL(fileURLWithPath: resolvedPack), assetsOverride: nil)
        let runtimeAssets = try QWModelRuntimeAssets.load(packPath: resolvedPack, assetsOverride: location.assets)
        let modelName = QWModelRoot.canonicalModelName(for: URL(fileURLWithPath: resolvedPack))
        let canonicalModelName = modelName.isEmpty ? settings.modelName : modelName
        var baseSettings = ignoreProfile ? QWServerSettings() : settings
        if ignoreProfile { baseSettings.modelAliases = settings.modelAliases }
        let effectivePair = QWSettingsManager.shared.effectiveSettings(
            forModel: canonicalModelName.isEmpty ? baseSettings.modelName : canonicalModelName,
            packPath: resolvedPack,
            base: baseSettings,
            ignoreProfile: ignoreProfile
        )
        let memoryPack = QWResolvedCliMemoryPack.resolve(
            explicitRepoPath: repoPath,
            disableMemoryPack: disableMemoryPack,
            modelName: canonicalModelName,
            geometryDigest: runtimeAssets.descriptor.geometryDigestV3Hex,
            preferredKVMode: knobs.kvMode
        )
        let minMemoryContext = memoryPack.map { max(4096, (($0.artifact.tokenCount + 16384 + 255) / 256) * 256) } ?? 0
        let defaultContext = max(runtimeAssets.descriptor.maxPositionEmbeddings, minMemoryContext)
        let profileKV = effectivePair.profile?.values["kvMode"]?.stringValue
            ?? effectivePair.profile?.values["kv_mode"]?.stringValue
        let effectiveKVString = memoryPack?.artifact.kvMode ?? knobs.kvMode ?? profileKV ?? "q4"
        let resolvedKVMode: QWKVMode
        do {
            resolvedKVMode = try QWCli.resolveKVMode(effectiveKVString)
            if validateDefaultContextImmediately {
                try QWCli.validateContextBudget(tokens: knobs.contextTokens ?? defaultContext)
            } else if let explicitContext = knobs.contextTokens {
                try QWCli.validateContextBudget(tokens: explicitContext)
            }
            let mmOpts = QWCli.MultimodalInputOptions(imagePath: image, videoPath: video)
            try mmOpts.validate()
        } catch {
            FileHandle.standardError.write("\(verb): error: \(error)\n".data(using: .utf8)!)
            throw ExitCode(2)
        }
        let rawLSAMode = knobs.lsaMode ?? memoryPack?.artifact.lsaMode ?? effectivePair.settings.lsaMode
        guard let resolvedLSAMode = QWLSAMode.resolve(rawLSAMode) else {
            FileHandle.standardError.write("\(verb): error: invalid --lsa-mode '\(rawLSAMode)' (must be off, auto, sidecar, svd, or qsa-cluster)\n".data(using: .utf8)!)
            throw ExitCode(2)
        }
        let envMZF = QWMZFMode.environmentOverride()
        let rawMZFMode = knobs.mzfMode ?? envMZF ?? effectivePair.settings.mzfMode
        guard var resolvedMZFMode = QWMZFMode.parse(rawMZFMode) else {
            FileHandle.standardError.write("\(verb): error: invalid --mzf-mode '\(rawMZFMode)' (must be auto, polar_nax, full, or off)\n".data(using: .utf8)!)
            throw ExitCode(2)
        }
        if knobs.mzfMode == nil, let artifactPolar = memoryPack?.artifact.mzfPolar {
            if !artifactPolar {
                resolvedMZFMode = .off
            } else if resolvedMZFMode == .off
                || (resolvedMZFMode == .auto && !QWEngine.currentHostMZFHardwareCaps.isMetal4TensorCapable) {
                resolvedMZFMode = .polarNAX
            }
        }
        let envLoopShare = QWLSAConfig.parseLoopShareEnv(ProcessInfo.processInfo.environment[QWLSAConfig.loopShareEnvKey])
        let resolvedCrossLoopReuse = knobs.lsaCrossLoopReuse
            ?? envLoopShare?.enabled
            ?? effectivePair.settings.lsaCrossLoopReuse
        let resolvedLoopShareStride = resolvedCrossLoopReuse ? (envLoopShare?.stride ?? 0) : 0
        let explicitBudget = (knobs.lsaBudget != nil) || (effectivePair.settings.lsaBudget != QWLSAConfig.defaultBudget)
        let explicitClusterBlock = (knobs.lsaClusterBlock != nil)
            || (memoryPack?.manifest.clusterBlockTokens != nil)
            || (effectivePair.settings.lsaClusterBlock != QWLSAConfig.defaultClusterBlock)
        let lsaConfig = QWLSAConfig(
            mode: resolvedLSAMode,
            budget: knobs.lsaBudget ?? effectivePair.settings.lsaBudget,
            clusterBlock: knobs.lsaClusterBlock ?? memoryPack?.manifest.clusterBlockTokens ?? effectivePair.settings.lsaClusterBlock,
            sidecarPath: knobs.lsaSidecarPath ?? effectivePair.settings.lsaSidecarPath,
            crossLoopReuse: resolvedCrossLoopReuse,
            loopShareStride: resolvedLoopShareStride,
            explicitBudget: explicitBudget,
            explicitClusterBlock: explicitClusterBlock,
            mzfMode: resolvedMZFMode
        )
        let cliSpec = try Self.resolveCliSpeculation(
            verb: verb,
            descriptor: runtimeAssets.descriptor,
            resolvedPack: resolvedPack,
            canonicalModelName: canonicalModelName,
            knobs: knobs,
            dflashWindow: dflashWindow,
            initialMtpDrafts: initialMtpDrafts,
            effectiveMtpBackend: effectiveMtpBackend,
            resolvedBackend: resolvedBackend,
            effectiveSettings: effectivePair.settings,
            profile: effectivePair.profile,
            contextTokens: knobs.contextTokens ?? defaultContext,
            kvMode: resolvedKVMode,
            lsaConfig: lsaConfig
        )
        let tok = try runtimeAssets.makeTokenizer()
        let specialTokens = tok.resolveSpecialTokens(fallback: runtimeAssets.descriptor.specialTokens)
        let resolvedCacheDirURL = knobs.cacheDir.map(\.canonicalFileURL) ?? QWCacheConfig.defaultCacheDirectory
        return QWResolvedCliEngineConfig(
            resolvedPack: resolvedPack,
            canonicalModelName: canonicalModelName,
            location: location,
            runtimeAssets: runtimeAssets,
            effectiveSettings: effectivePair.settings,
            profileApplied: effectivePair.profile != nil,
            defaultContext: defaultContext,
            effectiveMtpDrafts: cliSpec.drafts,
            effectiveMtpBackend: cliSpec.backendName,
            resolvedBackend: cliSpec.backend,
            resolvedSpeculation: cliSpec.speculation,
            autoDFlashDraftPackPath: cliSpec.dflashPackPath,
            resolvedKVMode: resolvedKVMode,
            tokenizer: tok,
            specialTokens: specialTokens,
            lsaConfig: lsaConfig,
            resolvedCacheDirURL: resolvedCacheDirURL,
            memoryPack: memoryPack
        )
    }

    @inline(never)
    private static func resolveCliSpeculation(
        verb: String,
        descriptor: QWModelDescriptor,
        resolvedPack: String,
        canonicalModelName: String,
        knobs: QWGKnobOptions,
        dflashWindow: Int?,
        initialMtpDrafts: Int,
        effectiveMtpBackend: String?,
        resolvedBackend: QWMTPBackend?,
        effectiveSettings: QWServerSettings,
        profile: QWKnobProfile?,
        contextTokens: Int,
        kvMode: QWKVMode,
        lsaConfig: QWLSAConfig
    ) throws -> (drafts: Int, backendName: String?, backend: QWMTPBackend?, speculation: QWSpeculativeParameters, dflashPackPath: String?) {
        let preferExact = (knobs.temperature ?? 0.0) <= 0.0 || knobs.topK == 1
        let explicitSpecFlag = knobs.mtpDrafts != nil || knobs.mtpBackend != nil
            || dflashWindow != nil || knobs.dflashDraftPack != nil
        let profilePinnedSpec = profile?.values["mtpDrafts"] != nil
            || profile?.values["mtpBackend"] != nil
            || profile?.values["speculativeEnabled"] != nil
            || profile?.values["dflashDraftPackPath"] != nil

        var spec: QWSpeculativeParameters
        var autoDraftPath: String?
        if explicitSpecFlag {
            let resolved = try Self.resolveExplicitCliSpeculation(
                descriptor: descriptor, resolvedPack: resolvedPack, knobs: knobs,
                dflashWindow: dflashWindow, initialMtpDrafts: initialMtpDrafts,
                effectiveMtpBackend: effectiveMtpBackend, resolvedBackend: resolvedBackend,
                effectiveSettings: effectiveSettings, preferExact: preferExact
            )
            spec = resolved.spec
            autoDraftPath = resolved.autoDraftPath
        } else if profilePinnedSpec {
            spec = effectiveSettings.speculativeParameters
            autoDraftPath = effectiveSettings.dflashDraftPackPath.isEmpty ? nil : effectiveSettings.dflashDraftPackPath
        } else {
            let resolved = Self.resolveAutoCliSpeculation(
                descriptor: descriptor, resolvedPack: resolvedPack, canonicalModelName: canonicalModelName,
                knobs: knobs, effectiveSettings: effectiveSettings, contextTokens: contextTokens,
                kvMode: kvMode, lsaConfig: lsaConfig, preferExact: preferExact
            )
            spec = resolved.spec
            autoDraftPath = resolved.autoDraftPath
        }
        if let margin = knobs.mtpRelaxedMargin { spec.mtpRelaxedMargin = margin }
        if let minProb = knobs.mtpRelaxedMinProb { spec.mtpRelaxedMinProb = minProb }
        if let strat = knobs.mtpDraftStrategy { spec.mtpDraftStrategy = strat }
        if let quad = knobs.mtpQuadraticSeeding { spec.mtpQuadraticSeeding = quad }
        if let adapt = knobs.mtpAdaptiveDepth { spec.adaptiveDepth = adapt }
        if let ent = knobs.mtpEntropyThreshold { spec.entropyThreshold = ent }
        if let topK = knobs.dflashTopK { spec.dflashSelectorTopK = topK }
        if preferExact && knobs.mtpRelaxedMargin == nil {
            spec.mtpRelaxedMargin = 0.0
            let bLower = spec.mtpBackend?.lowercased()
            if bLower == "variational" || bLower == "relaxed" || bLower == "plm" {
                spec.mtpBackend = "standard"
            }
        }
        let finalDrafts = spec.enabled ? spec.mtpDrafts : 0
        let finalBackendName: String? = finalDrafts > 0 ? spec.mtpBackend : nil
        let finalBackend: QWMTPBackend?
        do {
            finalBackend = try finalBackendName.map { try QWMTPBackend.resolve(name: $0) }
            _ = try QWMTPBackend.resolveSelection(finalBackend, drafts: finalDrafts)
        } catch {
            FileHandle.standardError.write("\(verb): error: \(error)\n".data(using: .utf8)!)
            throw ExitCode(2)
        }
        return (finalDrafts, finalBackendName, finalBackend, spec, finalDrafts > 0 ? autoDraftPath : nil)
    }

    @inline(never)
    private static func resolveExplicitCliSpeculation(
        descriptor: QWModelDescriptor,
        resolvedPack: String,
        knobs: QWGKnobOptions,
        dflashWindow: Int?,
        initialMtpDrafts: Int,
        effectiveMtpBackend: String?,
        resolvedBackend: QWMTPBackend?,
        effectiveSettings: QWServerSettings,
        preferExact: Bool
    ) throws -> (spec: QWSpeculativeParameters, autoDraftPath: String?) {
        var drafts = initialMtpDrafts
        var backendName = effectiveMtpBackend
        var backend = resolvedBackend
        var inheritedRec: (speculation: QWSpeculativeParameters, dflashPackPath: String?)? = nil
        if knobs.mtpDrafts != 0,
           knobs.mtpBackend == nil, knobs.dflashDraftPack == nil, dflashWindow == nil {
            let rec = QWServerSettings.resolveRecommendedSpeculation(
                for: descriptor,
                packPath: resolvedPack,
                targetModelName: QWModelRoot.canonicalModelName(for: URL(fileURLWithPath: resolvedPack)),
                preferExactBackend: preferExact
            )
            inheritedRec = rec
            if backendName == nil, let recBackend = rec.speculation.mtpBackend {
                backendName = recBackend
                backend = try QWMTPBackend.resolve(name: recBackend)
            }
        }
        if let explicitPack = knobs.dflashDraftPack, knobs.mtpBackend == nil, knobs.mtpDrafts != 0 {
            let inferred = QWDFlashConfig.inferBackendAndMaxDrafts(packPath: explicitPack)
            backendName = inferred.backend
            backend = .dflash2
            if knobs.mtpDrafts == nil && dflashWindow == nil { drafts = inferred.maxDrafts }
        } else if backend == .dflash2, knobs.mtpDrafts == nil, dflashWindow == nil {
            let autoPack = QWDFlashFootprint.resolveDrafterPackPath(
                targetDescriptor: descriptor, explicitPath: knobs.dflashDraftPack,
                targetPackPath: resolvedPack, preferDSpine: QWDFlashFootprint.isDSpineName(backendName)
            )
            drafts = QWDFlashConfig.inferBackendAndMaxDrafts(packPath: autoPack).maxDrafts
        } else if knobs.mtpDrafts == nil && dflashWindow == nil && backend == .dspark,
                  let dsCfg = descriptor.dsparkConfig {
            drafts = min(7, dsCfg.maxDrafts)
        } else if knobs.mtpDrafts == nil && dflashWindow == nil && backend == .dfly2,
                  let dfCfg = descriptor.dflyConfig {
            let cap = (descriptor.numExperts ?? 0) >= 256 ? 3 : 7
            drafts = min(cap, dfCfg.maxDrafts)
        }
        if knobs.mtpDrafts == 0 {
            drafts = 0
            backend = nil
            backendName = nil
        }
        let autoDraftPath = knobs.dflashDraftPack ?? inheritedRec?.dflashPackPath ?? (backend == .dflash2
            ? QWDFlashFootprint.resolveDrafterPackPath(
                targetDescriptor: descriptor, explicitPath: nil,
                targetPackPath: resolvedPack, preferDSpine: QWDFlashFootprint.isDSpineName(backendName)
            ) : nil)
        let recSpec = inheritedRec?.speculation
        let spec = QWSpeculativeParameters(
            enabled: drafts > 0,
            mtpDrafts: drafts,
            mtpBackend: backendName,
            mtpRelaxedMargin: knobs.mtpRelaxedMargin ?? (preferExact ? 0.0 : (recSpec?.mtpRelaxedMargin ?? effectiveSettings.mtpRelaxedMargin)),
            mtpRelaxedMinProb: knobs.mtpRelaxedMinProb ?? QWSpeculativeParameters.defaultRelaxedMinProb,
            mtpDraftStrategy: knobs.mtpDraftStrategy ?? recSpec?.mtpDraftStrategy ?? effectiveSettings.mtpDraftStrategy,
            mtpQuadraticSeeding: knobs.mtpQuadraticSeeding ?? recSpec?.mtpQuadraticSeeding ?? effectiveSettings.mtpQuadraticSeeding,
            adaptiveDepth: knobs.mtpAdaptiveDepth ?? effectiveSettings.mtpAdaptiveDepth,
            entropyThreshold: knobs.mtpEntropyThreshold ?? effectiveSettings.mtpEntropyThreshold,
            dflashDraftPackPath: autoDraftPath,
            dflashSelectorTopK: knobs.dflashTopK ?? effectiveSettings.dflashSelectorTopK,
            dsparkConfidenceSchedule: recSpec?.dsparkConfidenceSchedule ?? (effectiveSettings.dsparkConfidenceSchedule ? true : nil)
        )
        return (spec, autoDraftPath)
    }

    @inline(never)
    private static func resolveAutoCliSpeculation(
        descriptor: QWModelDescriptor,
        resolvedPack: String,
        canonicalModelName: String,
        knobs: QWGKnobOptions,
        effectiveSettings: QWServerSettings,
        contextTokens: Int,
        kvMode: QWKVMode,
        lsaConfig: QWLSAConfig,
        preferExact: Bool
    ) -> (spec: QWSpeculativeParameters, autoDraftPath: String?) {
        let rec = QWServerSettings.resolveRecommendedSpeculation(
            for: descriptor,
            packPath: resolvedPack,
            drafters: nil,
            targetModelName: canonicalModelName,
            preferExactBackend: preferExact
        )
        let chunk = QWPrefillLimits.clampedRows(
            knobs.prefillChunkSize ?? QWServerSettings.recommendedPrefillChunkSize(for: descriptor)
        )
        let stepped = QWServerSettings.stepDownAutoDrafterIfUMAConstrained(
            speculation: rec.speculation,
            dflashPackPath: rec.dflashPackPath,
            descriptor: descriptor,
            packPath: resolvedPack,
            contextTokens: contextTokens,
            kvMode: kvMode,
            prefillChunkSize: chunk,
            osReserveGiB: knobs.osReserve ?? effectiveSettings.resolvedEngineTuning.osReserveGiB,
            baseTuning: effectiveSettings.resolvedEngineTuning,
            lsaConfig: lsaConfig,
            mzfMode: lsaConfig.mzfMode,
            preferExactBackend: preferExact
        )
        return (stepped.speculation, stepped.dflashPackPath)
    }

    func defaultPrefillChunkSize(explicitChunkSize: Int?) -> Int {
        if let explicitChunkSize {
            return explicitChunkSize
        }
        if !profileApplied && effectiveSettings.prefillChunkSize == QWPrefillLimits.chunkRows {
            return QWServerSettings.recommendedPrefillChunkSize(for: runtimeAssets.descriptor)
        }
        return effectiveSettings.prefillChunkSize
    }

    func makeBuildOptions(
        knobs: QWGKnobOptions,
        maxTokens: Int,
        prefillChunkSize: Int,
        prefixCacheDirectory: URL?,
        cacheConfig: QWCacheConfig?,
        prefillScratchEviction: QWPrefillScratchEvictionPolicy = .auto,
        gdnPrefill: String = "chunked",
        dsparkConfidenceSchedule: Bool? = nil
    ) -> QWEngineBuildOptions {
        var tuning = effectiveSettings.resolvedEngineTuning
        if let rawPolicy = knobs.memoryPolicy, let parsed = QWMemoryPolicy(rawValue: rawPolicy) {
            tuning.memoryPolicy = parsed
        }
        if let osReserve = knobs.osReserve {
            tuning.osReserveGiB = osReserve
        }
        let resolvedResidentExperts = knobs.residentExpertsPerLayer ?? tuning.residentExpertsPerLayer
        if let resE = knobs.residentExpertsPerLayer {
            tuning.residentExpertsPerLayer = resE > 0 ? resE : nil
        }
        if let moeSpec = knobs.moeSpecBudget {
            tuning.moeSpecBudget = moeSpec
        }
        if let streamNgrams = knobs.streamNgrams {
            tuning.streamNgrams = streamNgrams
            tuning.streamNgramsExplicit = true
        }
        return QWEngineBuildOptions(
            packPath: resolvedPack,
            maxTokens: maxTokens,
            kvMode: String(describing: resolvedKVMode),
            osReserveGiB: knobs.osReserve ?? tuning.osReserveGiB,
            prefillChunkSize: prefillChunkSize,
            prefixCacheDirectory: prefixCacheDirectory,
            cacheConfig: cacheConfig,
            mtpDrafts: effectiveMtpDrafts,
            mtpBackend: resolvedBackend,
            prefillScratchEviction: prefillScratchEviction,
            mtpAdaptiveDepth: knobs.mtpAdaptiveDepth ?? resolvedSpeculation.adaptiveDepth,
            mtpAdaptiveEntropyThreshold: knobs.mtpEntropyThreshold ?? resolvedSpeculation.entropyThreshold,
            mtpRelaxedMargin: knobs.mtpRelaxedMargin ?? resolvedSpeculation.mtpRelaxedMargin,
            mtpRelaxedMinProb: knobs.mtpRelaxedMinProb ?? resolvedSpeculation.mtpRelaxedMinProb,
            mtpDraftStrategy: knobs.mtpDraftStrategy ?? resolvedSpeculation.mtpDraftStrategy,
            mtpQuadraticSeeding: knobs.mtpQuadraticSeeding ?? resolvedSpeculation.mtpQuadraticSeeding,
            dflashDraftPackPath: knobs.dflashDraftPack
                ?? autoDFlashDraftPackPath
                ?? (resolvedBackend == .dflash2
                    ? QWDFlashFootprint.resolveDrafterPackPath(
                        targetDescriptor: runtimeAssets.descriptor,
                        explicitPath: nil,
                        targetPackPath: resolvedPack,
                        preferDSpine: QWDFlashFootprint.isDSpineName(effectiveMtpBackend))
                    : nil),
            dflashSelectorTopK: knobs.dflashTopK ?? resolvedSpeculation.dflashSelectorTopK,
            dsparkConfidenceSchedule: dsparkConfidenceSchedule ?? resolvedSpeculation.dsparkConfidenceSchedule,
            gdnPrefill: gdnPrefill,
            lsaConfig: lsaConfig,
            residentExpertsPerLayer: resolvedResidentExperts,
            tuning: tuning
        )
    }

    func makeSamplingParameters(knobs: QWGKnobOptions, maxTokens: Int) -> QWSamplingParameters {
        let effectiveTemperature = knobs.temperature ?? 0.0
        return QWSamplingParameters(
            temperature: effectiveTemperature,
            topP: knobs.topP ?? 1.0,
            topK: knobs.topK ?? (effectiveTemperature > 0 ? 20 : 1),
            maxTokens: maxTokens,
            repetitionPenalty: knobs.repetitionPenalty ?? 1.0,
            seed: knobs.seed ?? -1
        )
    }

    func makeSpeculativeParameters(
        knobs: QWGKnobOptions,
        dsparkConfidenceSchedule: Bool? = nil
    ) -> QWSpeculativeParameters {
        var out = resolvedSpeculation
        out.enabled = effectiveMtpDrafts > 0
        out.mtpDrafts = effectiveMtpDrafts
        out.mtpBackend = effectiveMtpBackend
        if let m = knobs.mtpRelaxedMargin { out.mtpRelaxedMargin = m }
        if let p = knobs.mtpRelaxedMinProb { out.mtpRelaxedMinProb = p }
        if let s = knobs.mtpDraftStrategy { out.mtpDraftStrategy = s }
        if let q = knobs.mtpQuadraticSeeding { out.mtpQuadraticSeeding = q }
        if let a = knobs.mtpAdaptiveDepth { out.adaptiveDepth = a }
        if let e = knobs.mtpEntropyThreshold { out.entropyThreshold = e }
        if let k = knobs.dflashTopK { out.dflashSelectorTopK = k }
        if let ds = dsparkConfidenceSchedule { out.dsparkConfidenceSchedule = ds }
        out.dflashDraftPackPath = knobs.dflashDraftPack ?? autoDFlashDraftPackPath ?? out.dflashDraftPackPath
        return out
    }
}
