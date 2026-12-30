// DriverResidency.swift — How many experts per MoE layer stay resident.
// The planner sizes the resident bank to the memory budget the tuning's
// memory policy names; the rest of each layer's experts stream from SSD.
import Foundation
import Metal
import os
import QWCore
import QWHAL
import QWAttn
import QWHead
import QWGDN
import QWKV
import QWMTP
import QWLoad
import QWQuant

extension QWEngineDriver {
    private static let cachedPackFormats = OSAllocatedUnfairLock<
        [String: (format: QWWeightFormat, headQ4g: Bool, headFormat: QWWeightFormat?, moeRouterBF16: Bool)]
    >(initialState: [:])

    /// Default OS RAM reserve (GiB) per memory policy when `osReserveGiB` is not explicitly set:
    /// 16/24 GiB on >= 64 GiB Macs, scaled proportionally on 16-32 GiB Macs so cold-streaming MoE
    /// auto-sizing utilizes available unified memory instead of collapsing to 0 GiB.
    static func effectiveOSReserveGiB(
        policy: QWMemoryPolicy,
        explicitReserveGiB: Double?,
        physicalMemoryBytes: Int? = QWAdmission.physicalMemoryBytes()
    ) -> Double {
        if let explicitReserveGiB { return explicitReserveGiB }
        guard let phys = physicalMemoryBytes, phys > 0 else {
            return policy == .maxResident ? 16.0 : 24.0
        }
        if phys >= (64 << 30) { return policy == .maxResident ? 16.0 : 24.0 }
        if phys >= (32 << 30) { return policy == .maxResident ? 8.0 : 12.0 }
        if phys >= (24 << 30) { return policy == .maxResident ? 6.0 : 8.0 }
        return policy == .maxResident ? 6.25 : 7.5
    }

    static func liveHeadroomBytes(
        policy: QWMemoryPolicy,
        physicalMemoryBytes: Int? = QWAdmission.physicalMemoryBytes()
    ) -> Int {
        guard let phys = physicalMemoryBytes, phys > 0, phys < (64 << 30) else {
            return policy == .safe ? QWEngineTuning.safeHeadroomBytes : (4 << 30)
        }
        if phys >= (32 << 30) { return policy == .safe ? (4 << 30) : (3 << 30) }
        if phys >= (24 << 30) { return policy == .safe ? (3 << 30) : (2560 << 20) }
        return policy == .safe ? (3 << 30) : (2 << 30)
    }

    /// The bytes the resident plan may use: physical RAM less the policy's OS reserve, and
    /// never more than currently free/reclaimable host RAM less safety headroom so wired
    /// Metal arenas cannot starve macOS.
    static func residencyBudgetBytes(
        policy: QWMemoryPolicy,
        osReserveGiB: Double?,
        arenaCap: Int,
        liveReclaimableBytes: Int? = QWAdmission.reclaimableMemoryBytes(),
        physicalMemoryBytes: Int? = QWAdmission.physicalMemoryBytes()
    ) -> Int {
        let reserveGiB = effectiveOSReserveGiB(
            policy: policy, explicitReserveGiB: osReserveGiB, physicalMemoryBytes: physicalMemoryBytes
        )
        let physical = min(
            QWCapacityBudget.availableBytes(osReserveGiB: reserveGiB, physicalMemoryBytes: physicalMemoryBytes),
            arenaCap
        )
        guard let live = liveReclaimableBytes else { return physical }
        let headroom = liveHeadroomBytes(policy: policy, physicalMemoryBytes: physicalMemoryBytes)
        return min(physical, max(0, live - headroom))
    }

    static func prefillTransientBreakdown(
        geometry: QWModelGeometry,
        maxPrefillChunk: Int = 4096,
        useGroupedNAX: Bool = true
    ) -> (persistent: Int, attnTransient: Int, mlpTransient: Int) {
        QWScratchArenaBuilder.prefillTransientBreakdown(
            geometry: geometry, maxPrefillChunk: maxPrefillChunk, useGroupedNAX: useGroupedNAX)
    }

    static func prefillBytesPerToken(
        geometry: QWModelGeometry,
        maxPrefillChunk: Int = 4096,
        useGroupedNAX: Bool = true,
        aliasBranches: Bool
    ) -> Int {
        QWScratchArenaBuilder.prefillBytesPerToken(
            geometry: geometry, maxPrefillChunk: maxPrefillChunk,
            useGroupedNAX: useGroupedNAX, aliasBranches: aliasBranches)
    }

    static func mhcSplitBufferBytes(geometry: QWModelGeometry) -> Int {
        guard let cfg = geometry.mhcConfig,
              ProcessInfo.processInfo.environment["QW_MHC_SPLIT"] != "0" else { return 0 }
        let parts = (geometry.hidden + 63) / 64
        let outs = 2 * cfg.streams + cfg.streams * cfg.streams + 1 + cfg.streams * (cfg.streams + 1) / 2
        return QWMHCSplitRouter.maxRows * parts * outs * 4
    }

    static func externalMoEDecodeBufferBytes(
        geometry: QWModelGeometry,
        tuning: QWEngineTuning,
        prefillChunkSize: Int
    ) -> Int {
        guard geometry.numExperts > 0, geometry.effectiveResidentExperts < geometry.numExperts else { return 0 }
        var total = 0
        if tuning.coldEvents { total += 4096 }
        if tuning.expertCache {
            total += geometry.numVirtualLayers * 4 * geometry.numExperts
            total += 2 * 4 * geometry.numExperts
            total += max(4 * prefillChunkSize * geometry.expertsPerTok, 4096)
        }
        return total
    }

    static func sharedBatchMLPFixedBytes(geometry: QWModelGeometry, mtpDrafts: Int) -> Int {
        guard mtpDrafts == 0,
              geometry.hcaConfig == nil,
              geometry.blockSparseGQAConfig == nil else {
            return 0
        }
        return QWMTPBatchedMLP.allocationBytes(geometry: geometry, rows: QWBatchHeadScratch.maxBatchRows) + 1024
    }

    static func dflashFootprintBytes(
        draftPackPath: String?,
        targetPackPath: String? = nil,
        descriptor: QWModelDescriptor,
        mtpDrafts: Int,
        isDFlash: Bool,
        isDSpineBackend: Bool,
        isDSparkBackend: Bool = false,
        isDFlyBackend: Bool = false,
        selectorTopK: Int? = nil,
        physicalMemoryBytes: Int?,
        requestedSessions: Int? = nil
    ) -> (weights: Int, scratch: Int) {
        guard isDFlash, mtpDrafts > 0 else { return (0, 0) }
        let slots = dflashSlotCount(physicalMemoryBytes: physicalMemoryBytes, requestedSessions: requestedSessions)
        if isDFlyBackend {
            let resolvedURL: URL? = {
                if let p = draftPackPath, !p.isEmpty { return URL(fileURLWithPath: p) }
                if let tp = targetPackPath, !tp.isEmpty { return QWDFlyConfig.resolvePackURL(near: tp) }
                return nil
            }()
            let mainBytes = resolvedURL.flatMap {
                (try? FileManager.default.attributesOfItem(atPath: $0.path)[.size] as? Int)
            } ?? 1_050_000_000
            let dfSlots = max(1, gdnSlotCount(physicalMemoryBytes: physicalMemoryBytes, requestedSessions: requestedSessions))
            let snapBytes = descriptor.dflyConfig.map {
                QWDFlySessionSlot.snapshotByteCount(config: $0) * dfSlots + (32 << 20)
            } ?? (64 << 20)
            return (mainBytes, snapBytes)
        }
        if isDSparkBackend {
            let resolvedURL: URL? = {
                if let p = draftPackPath, !p.isEmpty { return URL(fileURLWithPath: p) }
                if let tp = targetPackPath, !tp.isEmpty {
                    return QWModelDescriptor.DSparkConfig.resolvePackURL(near: tp)
                }
                return nil
            }()
            let headURL = targetPackPath.flatMap { QWModelDescriptor.DSparkConfig.resolveDraftHeadURL(near: $0) }
                ?? resolvedURL.flatMap { QWModelDescriptor.DSparkConfig.resolveDraftHeadURL(near: $0.path) }
            let mainBytes = resolvedURL.flatMap {
                (try? FileManager.default.attributesOfItem(atPath: $0.path)[.size] as? Int)
            } ?? 640_000_000
            let headBytes = headURL.flatMap {
                (try? FileManager.default.attributesOfItem(atPath: $0.path)[.size] as? Int)
            } ?? 0
            return (max(256 << 20, mainBytes + headBytes), (1024 << 20) + slots * (4 << 20))
        }
        let rawPath = QWDFlashFootprint.resolveDrafterPackPath(
            targetDescriptor: descriptor,
            explicitPath: draftPackPath,
            targetPackPath: targetPackPath,
            preferDSpine: isDSpineBackend
        )
        let url = URL(fileURLWithPath: rawPath)
        if !rawPath.isEmpty, FileManager.default.fileExists(atPath: url.path) {
            let dCfg = QWDFlashConfig.load(from: url, topKOverride: selectorTopK, target: descriptor)
            let weights = QWDFlashFootprint.drafterWeightBytes(packPath: url.path, isDSpine: dCfg.isDSpine)
            return (weights, QWDFlashFootprint.estimateScratchBytes(config: dCfg, sessionSlotCount: slots))
        }
        let defaultWeights = isDSpineBackend ? 1_920_000_000 : 1_480_000_000
        return (defaultWeights, 256 << 20)
    }

    static func displayFormatAndBpw(
        pack: QWQuant.Pack?,
        weightFormat: QWWeightFormat,
        geometry: QWModelGeometry
    ) -> (name: String, bpw: Double) {
        if let pack,
           let domExp = pack.tensors.first(where: { $0.key.contains(".experts.") && $0.value.isInt8NAX })?.value {
            let bpw = Double(domExp.hqGroup * domExp.hqBits + 32) / Double(max(1, domExp.hqGroup))
            var totalElems: Double = 0
            var totalBytes: Double = 0
            for entry in pack.tensors.values {
                var count = 1
                for dim in entry.shape { count *= dim }
                totalElems += Double(count)
                totalBytes += Double(PlaneLayout.resolve(entry)?.byteCount(entry) ?? 0)
            }
            return ("W\(domExp.hqBits)A8_G\(domExp.hqGroup)", totalElems > 0 ? (totalBytes * 8.0 / totalElems) : bpw)
        }
        return (weightFormat.name, weightFormat.effectiveBitsPerWeight(geometry: geometry))
    }

    /// The geometry and prefill chunk size fitting resident weights inside the UMA budget.
    static func planResidencyAndChunk(
        raw: QWModelGeometry, cfg: StartupConfig, hal: QWHal, format: QWWeightFormat, tuning: QWEngineTuning,
        osReserveGiB: Double?, prefillChunkSize: Int, maxTokens: Int, ropeRows: Int,
        mtpDrafts: Int, mtpWeightDrafts: Int, kvMode: QWKVMode,
        allowExpertReduction: Bool = true,
        requestedSessions: Int? = nil,
        pack: QWQuant.Pack? = nil,
        lsaConfig: QWLSAConfig = QWLSAConfig(),
        mzfMode: QWMZFMode = .auto,
        subSampledBudget: Bool = false
    ) throws -> (geometry: QWModelGeometry, prefillChunkSize: Int) {
        try QWScratchArenaBuilder.planResidencyAndChunk(
            raw: raw, cfg: cfg, hal: hal, format: format, tuning: tuning,
            osReserveGiB: osReserveGiB, prefillChunkSize: prefillChunkSize, maxTokens: maxTokens,
            ropeRows: ropeRows, mtpDrafts: mtpDrafts, mtpWeightDrafts: mtpWeightDrafts,
            kvMode: kvMode, allowExpertReduction: allowExpertReduction,
            requestedSessions: requestedSessions, pack: pack,
            lsaConfig: lsaConfig, mzfMode: mzfMode, subSampledBudget: subSampledBudget)
    }

    /// Predicts the GPU memory footprint (weights, KV cache, activations/GDN scratch) and
    /// checks whether `contextTokens` fits within the physical memory budget after OS reserve.
    public static func estimateContextMemory(
        descriptor: QWModelDescriptor,
        packPath: String? = nil,
        contextTokens: Int,
        kvMode: QWKVMode = .f16,
        mtpDrafts: Int = 0,
        mtpBackend: String = "variational",
        prefillChunkSize: Int = QWPrefillLimits.chunkRows,
        tuning: QWEngineTuning = .default,
        physicalMemoryBytes: Int? = QWAdmission.physicalMemoryBytes(),
        lsaConfig: QWLSAConfig = QWLSAConfig(),
        mzfMode: QWMZFMode = .auto,
        dflashPackPath: String? = nil
    ) -> QWContextMemoryEstimate {
        QWModuleRegistry.estimateContextMemory(
            descriptor: descriptor, packPath: packPath, contextTokens: contextTokens,
            kvMode: kvMode, mtpDrafts: mtpDrafts, mtpBackend: mtpBackend,
            prefillChunkSize: prefillChunkSize, tuning: tuning,
            physicalMemoryBytes: physicalMemoryBytes, lsaConfig: lsaConfig, mzfMode: mzfMode,
            dflashPackPath: dflashPackPath
        )
    }

    /// Concurrent GDN/KV session slots sized to host physical RAM (8 on >=64 GiB, 4 on >=32 GiB, 2 on 16 GiB CI VMs).
    static func gdnSlotCount(
        physicalMemoryBytes: Int? = QWAdmission.physicalMemoryBytes(),
        requestedSessions: Int? = nil
    ) -> Int {
        let phys = physicalMemoryBytes ?? 0
        let defaultSlots: Int = if phys >= (64 << 30) {
            8
        } else if phys >= (32 << 30) {
            4
        } else {
            2
        }
        guard let req = requestedSessions, req > 0 else { return defaultSlots }
        let cap: Int = if phys >= (64 << 30) {
            16
        } else if phys >= (32 << 30) {
            8
        } else {
            2
        }
        return max(1, min(cap, req))
    }

    /// Concurrent DFlash/DSpine drafter slots sized to host RAM (up to 8 on >=32 GiB, 4 on tighter hosts).
    static func dflashSlotCount(
        physicalMemoryBytes: Int? = QWAdmission.physicalMemoryBytes(),
        requestedSessions: Int? = nil
    ) -> Int {
        let gdnSlots = gdnSlotCount(physicalMemoryBytes: physicalMemoryBytes, requestedSessions: requestedSessions)
        let phys = physicalMemoryBytes ?? 0
        let cap = (phys == 0 || phys >= (32 << 30)) ? 8 : 4
        return max(1, min(cap, gdnSlots))
    }

    /// Live Metal host MZF hardware capability flags for admission planners (`qwg plan`).
    public static var currentHostMZFHardwareCaps: (isMetal4TensorCapable: Bool, supportsSimdgroupMMA: Bool) {
        let caps = QWDeviceCaps.current
        return (caps?.isMetal4TensorCapable == true, caps?.supportsSimdgroupMMA == true)
    }

    static func resolveStartupResidencyWithM1M4Promotion(
        packPath: String, rawGeometry: QWModelGeometry, cfg: StartupConfig, hal: QWHal,
        format: QWWeightFormat, tuning: QWEngineTuning, osReserveGiB: Double?,
        prefillChunkSize: Int, maxTokens: Int, ropeRows: Int, mtpDrafts: Int, mtpWeightDrafts: Int,
        kvMode: QWKVMode, allowExpertReduction: Bool, requestedSessions: Int?, pack: QWQuant.Pack?,
        lsaConfig: QWLSAConfig, mzfMode: QWMZFMode, subSampledBudget: Bool
    ) throws -> (geometry: QWModelGeometry, prefillChunkSize: Int, effectiveLSAConfig: QWLSAConfig) {
        let (geometry, plannedChunk) = try planResidencyAndChunk(
            raw: rawGeometry, cfg: cfg, hal: hal, format: format, tuning: tuning,
            osReserveGiB: osReserveGiB, prefillChunkSize: prefillChunkSize, maxTokens: maxTokens,
            ropeRows: ropeRows, mtpDrafts: mtpDrafts, mtpWeightDrafts: mtpWeightDrafts, kvMode: kvMode,
            allowExpertReduction: allowExpertReduction, requestedSessions: requestedSessions, pack: pack,
            lsaConfig: lsaConfig, mzfMode: mzfMode, subSampledBudget: subSampledBudget)
        guard !hal.caps.isMetal4TensorCapable, hal.caps.supportsSimdgroupMMA,
              !mzfMode.isExplicitOverride,
              QWMZFPolicy.capabilities(
                  descriptor: rawGeometry.descriptor, isMetal4TensorCapable: false,
                  supportsSimdgroupMMA: true, m1m4UMAPromote: true,
                  lsaConfig: lsaConfig, maxContext: maxTokens
              ).supportsPolar else {
            return (geometry, plannedChunk, lsaConfig)
        }
        let steppedDown = geometry.effectiveResidentExperts < rawGeometry.effectiveResidentExperts
        let requestedChunk = max(32, min(QWPrefillLimits.maxRows, (prefillChunkSize / 32) * 32))
        let shrunkChunk = plannedChunk < requestedChunk
        var effectiveTuning = tuning
        if let osReserveGiB { effectiveTuning.osReserveGiB = osReserveGiB }
        let estOff = estimateDriverContextMemory(
            descriptor: rawGeometry.descriptor, packPath: packPath, contextTokens: maxTokens,
            kvMode: kvMode, mtpDrafts: mtpDrafts, mtpBackend: cfg.mtpBackend.rawValue,
            prefillChunkSize: plannedChunk, tuning: effectiveTuning,
            physicalMemoryBytes: QWAdmission.physicalMemoryBytes(),
            lsaConfig: lsaConfig, mzfMode: .off, halCaps: hal.caps)
        let arenaCap = max(0, hal.caps.maxWorkingSetBytes - (64 << 20))
        let isMoE = rawGeometry.numExperts > 0
        let defaultNonMoEReserveGiB = Double(QWCapacityBudget.defaultOSReserveBytes(
            physicalBytes: QWAdmission.physicalMemoryBytes()
        )) / Double(1 << 30)
        let effectiveReserveGiB = isMoE
            ? effectiveOSReserveGiB(policy: tuning.memoryPolicy, explicitReserveGiB: osReserveGiB)
            : (osReserveGiB ?? defaultNonMoEReserveGiB)
        let liveAvailBytes = residencyBudgetBytes(
            policy: tuning.memoryPolicy, osReserveGiB: effectiveReserveGiB, arenaCap: arenaCap)
        let exceedsLiveBudget = liveAvailBytes > 0 && estOff.requiredBytes > liveAvailBytes
        let offConstrained = steppedDown || shrunkChunk || !estOff.fits || exceedsLiveBudget
        guard offConstrained else { return (geometry, plannedChunk, lsaConfig) }
        var polarLSA = lsaConfig
        polarLSA.mzfMode = .polarNAX
        let (polarGeo, polarChunk) = try planResidencyAndChunk(
            raw: rawGeometry, cfg: cfg, hal: hal, format: format, tuning: tuning,
            osReserveGiB: osReserveGiB, prefillChunkSize: prefillChunkSize, maxTokens: maxTokens,
            ropeRows: ropeRows, mtpDrafts: mtpDrafts, mtpWeightDrafts: mtpWeightDrafts, kvMode: kvMode,
            allowExpertReduction: allowExpertReduction, requestedSessions: requestedSessions, pack: pack,
            lsaConfig: polarLSA, mzfMode: .polarNAX, subSampledBudget: subSampledBudget)
        if polarGeo.effectiveResidentExperts > geometry.effectiveResidentExperts
            || polarChunk > plannedChunk || !estOff.fits || exceedsLiveBudget {
            return (polarGeo, polarChunk, polarLSA)
        }
        return (geometry, plannedChunk, lsaConfig)
    }

    static func estimateDriverContextMemory(
        descriptor: QWModelDescriptor,
        packPath: String? = nil,
        contextTokens: Int,
        kvMode: QWKVMode = .f16,
        mtpDrafts: Int = 0,
        mtpBackend: String = "variational",
        prefillChunkSize: Int = QWPrefillLimits.chunkRows,
        tuning: QWEngineTuning = .default,
        physicalMemoryBytes: Int? = QWAdmission.physicalMemoryBytes(),
        lsaConfig: QWLSAConfig = QWLSAConfig(),
        mzfMode: QWMZFMode = .auto,
        dflashPackPath: String? = nil,
        halCaps: QWDeviceCaps? = nil
    ) -> QWContextMemoryEstimate {
        let caps = halCaps ?? QWDeviceCaps.current
        let baseEst: QWContextMemoryEstimate
        if descriptor.wideResidualConfig != nil {
            baseEst = estimateWideResidualContextMemory(
                descriptor: descriptor, packPath: packPath, contextTokens: contextTokens,
                kvMode: kvMode, mtpDrafts: mtpDrafts, prefillChunkSize: prefillChunkSize,
                tuning: tuning, physicalMemoryBytes: physicalMemoryBytes, mzfMode: mzfMode, halCaps: halCaps)
        } else if case .recurrentLoop(_, let ink) = descriptor.executionTopology, ink != nil {
            baseEst = QWInkling2Runtime.estimateContextMemory(
                descriptor: descriptor, packPath: packPath, contextTokens: contextTokens,
                kvMode: kvMode, mtpDrafts: mtpDrafts, prefillChunkSize: prefillChunkSize,
                lsaConfig: lsaConfig, mzfMode: mzfMode, halCaps: halCaps,
                tuning: tuning, physicalMemoryBytes: physicalMemoryBytes)
        } else if (descriptor.hcCount ?? 0) > 1 {
            baseEst = estimateHyperStreamContextMemory(
                descriptor: descriptor, packPath: packPath, contextTokens: contextTokens,
                kvMode: kvMode, mtpDrafts: mtpDrafts, mtpBackend: mtpBackend,
                prefillChunkSize: prefillChunkSize, tuning: tuning,
                physicalMemoryBytes: physicalMemoryBytes, mzfMode: mzfMode,
                dflashPackPath: dflashPackPath, halCaps: halCaps)
        } else {
            baseEst = QWScratchArenaBuilder.estimateDriverContextMemory(
                descriptor: descriptor, packPath: packPath, contextTokens: contextTokens,
                kvMode: kvMode, mtpDrafts: mtpDrafts, mtpBackend: mtpBackend,
                prefillChunkSize: prefillChunkSize, tuning: tuning,
                physicalMemoryBytes: physicalMemoryBytes, lsaConfig: lsaConfig, mzfMode: mzfMode,
                dflashPackPath: dflashPackPath, halCaps: halCaps,
                resolveFormat: { path, desc, rawGeo, weightDrafts in
                    resolvePackFormatForEstimate(
                        packPath: path, descriptor: desc, rawGeometry: rawGeo, mtpWeightDrafts: weightDrafts)
                })
        }
        if !baseEst.fits,
           caps?.isMetal4TensorCapable != true,
           caps?.supportsSimdgroupMMA == true,
           !mzfMode.isExplicitOverride,
           !lsaConfig.mzfMode.isExplicitOverride,
           QWMZFPolicy.capabilities(
               descriptor: descriptor, isMetal4TensorCapable: false,
               supportsSimdgroupMMA: true, m1m4UMAPromote: true,
               lsaConfig: lsaConfig, maxContext: contextTokens
           ).supportsPolar {
            var polarLSA = lsaConfig
            polarLSA.mzfMode = .polarNAX
            let polarEst = estimateDriverContextMemory(
                descriptor: descriptor, packPath: packPath, contextTokens: contextTokens,
                kvMode: kvMode, mtpDrafts: mtpDrafts, mtpBackend: mtpBackend,
                prefillChunkSize: prefillChunkSize, tuning: tuning,
                physicalMemoryBytes: physicalMemoryBytes, lsaConfig: polarLSA,
                mzfMode: .polarNAX, dflashPackPath: dflashPackPath, halCaps: halCaps)
            if polarEst.requiredBytes < baseEst.requiredBytes {
                return polarEst
            }
        }
        return baseEst
    }

    private static func estimateWideResidualContextMemory(
        descriptor: QWModelDescriptor, packPath: String?, contextTokens: Int,
        kvMode: QWKVMode, mtpDrafts: Int, prefillChunkSize: Int,
        tuning: QWEngineTuning, physicalMemoryBytes: Int?, mzfMode: QWMZFMode,
        halCaps: QWDeviceCaps? = nil
    ) -> QWContextMemoryEstimate {
        let clampedContext = max(64, min(QWKVCache.hardMaxTokensPerSeq, contextTokens))
        let baseWeights: Int = {
            if let packPath {
                let loc = try? QWModelLocation(url: URL(fileURLWithPath: packPath.expandingTildePath))
                if let url = loc?.weights,
                   let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
                   let sz = attrs[.size] as? Int, sz > 0 {
                    return sz
                }
            }
            return (try? QWAdmissionPlan.modelResidentBytes(descriptor: descriptor)) ?? 0
        }()
        let reserveGiB = tuning.osReserveGiB ?? (Double(QWCapacityBudget.defaultOSReserveBytes(
            physicalBytes: physicalMemoryBytes
        )) / Double(1 << 30))
        let availBytes = max(0, (physicalMemoryBytes ?? 0) - max(0, Int((reserveGiB * Double(1 << 30)).rounded())))
        let hasMTP = descriptor.mtpLayers > 0 && mtpDrafts > 0
        let rawKV = switch kvMode { case .f16: "f16"; case .q8: "q8"; case .q4: "q4" }
        let caps = halCaps ?? QWDeviceCaps.current
        guard let sizing = try? QWWideResidualRuntime.computeAdmissionSizing(
            descriptor: descriptor, baseModelBytes: baseWeights, rawKVMode: rawKV,
            requestedTokens: clampedContext, prefillChunkSize: prefillChunkSize,
            hasMTP: hasMTP, mtpDrafts: mtpDrafts,
            availableBytes: availBytes > 0 ? availBytes : Int.max / 4, mzfMode: mzfMode,
            isMetal4TensorCapable: caps?.isMetal4TensorCapable == true,
            supportsSimdgroupMMA: caps?.supportsSimdgroupMMA == true
        ) else {
            return QWContextMemoryEstimate(
                contextTokens: clampedContext, weightsBytes: baseWeights, kvBytes: 0,
                scratchAndStateBytes: 0, requiredBytes: baseWeights,
                availableBytes: availBytes, maxFittingContext: 0, fits: false)
        }
        let kvBytes = clampedContext * sizing.perTokBytes
        let fixedBytes = sizing.weightsEst + sizing.fixedScratchEst
        let requiredBytes = fixedBytes + kvBytes
        let maxFitting = availBytes > fixedBytes
            ? min(QWKVCache.hardMaxTokensPerSeq, (availBytes - fixedBytes) / max(1, sizing.perTokBytes)) : 0
        return QWContextMemoryEstimate(
            contextTokens: clampedContext, weightsBytes: sizing.weightsEst, kvBytes: kvBytes,
            scratchAndStateBytes: sizing.fixedScratchEst, requiredBytes: requiredBytes,
            availableBytes: availBytes, maxFittingContext: maxFitting,
            fits: availBytes == 0 || requiredBytes <= availBytes)
    }

    private static func estimateHyperStreamContextMemory(
        descriptor: QWModelDescriptor,
        packPath: String?,
        contextTokens: Int,
        kvMode: QWKVMode,
        mtpDrafts: Int,
        mtpBackend: String,
        prefillChunkSize: Int,
        tuning: QWEngineTuning,
        physicalMemoryBytes: Int?,
        mzfMode: QWMZFMode = .auto,
        dflashPackPath: String? = nil,
        halCaps: QWDeviceCaps? = QWDeviceCaps.current
    ) -> QWContextMemoryEstimate {
        let clampedContext = max(64, min(QWKVCache.hardMaxTokensPerSeq, contextTokens))
        let isDFlash = mtpDrafts > 0 && QWDFlashFootprint.isDFlashName(mtpBackend)
        let qsaBaseLayers = max(1, descriptor.numLayers - descriptor.linearAttentionLayers.count)
        let qsaLayers = qsaBaseLayers + max(1, descriptor.mtpLayers)
        let kvPerLayer: Int = switch kvMode {
        case .f16: 2 * descriptor.kvHeads * descriptor.headDim * 2
        case .q8:  2 * descriptor.kvHeads * descriptor.headDim + 2 * descriptor.kvHeads * 2
        case .q4:  descriptor.kvHeads * descriptor.headDim + 2 * descriptor.kvHeads * 8
        }
        let idxDim = descriptor.indexerHeadDim ?? 0
        let compress = max(1, descriptor.indexerCompressRatio ?? 4)
        let caps = halCaps ?? QWDeviceCaps.current
        let effMZF = QWQSACacheState.effectiveRuntimeMZFMode(
            descriptor: descriptor,
            isMetal4TensorCapable: caps?.isMetal4TensorCapable == true,
            supportsSimdgroupMMA: caps?.supportsSimdgroupMMA == true,
            explicit: mzfMode.isExplicitOverride ? mzfMode : nil
        )
        let idxPerLayer: Int
        if idxDim <= 0 {
            idxPerLayer = 0
        } else if effMZF.usesPolarSidecars {
            let polarPoolBytes = idxDim / 2 + 2
            let fmsaPerTok = effMZF.usesFMSA2
                ? ((descriptor.kvHeads * QWQSACacheState.mzfHeadMultipoleBytes + 255) / 256)
                : 0
            idxPerLayer = (polarPoolBytes + compress - 1) / compress + fmsaPerTok
        } else {
            idxPerLayer = idxDim * 2 + (idxDim * 2) / compress
        }
        let rawPerTokBytes = qsaLayers * (kvPerLayer + idxPerLayer) + descriptor.rotaryDims * 8
        let perTokBytes = QWDFlashFootprint.adjustedPerTokenKVBytes(rawPerTokBytes, usesDFlash: isDFlash)

        let bits = max(2, descriptor.quantization?.bits ?? 4)
        let groupSize = max(16, descriptor.quantization?.groupSize ?? 32)
        let bytesPerParam = Double(bits) / 8.0 + 4.0 / Double(groupSize)
        let embedBytes = descriptor.vocab * descriptor.hidden * 2
        let headBytes = Int(Double(descriptor.vocab * descriptor.hidden) * bytesPerParam)
        let moeCount = descriptor.numExperts ?? 0
        let denseInter = descriptor.denseIntermediate ?? 0
        let moeInter = descriptor.moeIntermediate ?? denseInter
        let sharedInter = descriptor.sharedExpertIntermediate ?? 0
        let mlpParams = (moeCount > 0 ? moeCount * 3 * descriptor.hidden * moeInter : 3 * descriptor.hidden * denseInter)
            + (sharedInter > 0 ? 3 * descriptor.hidden * sharedInter : 0)
        let gdnCount = descriptor.linearAttentionLayers.count
        let attnCount = max(0, descriptor.numLayers - gdnCount)
        let gdnProjParams = (descriptor.gdnQKVChannels + 2 * descriptor.gdnZChannels
            + descriptor.gdnVHeads * descriptor.gdnHeadDim) * descriptor.hidden
        let qsaProjParams = (descriptor.qHeads * descriptor.headDim + 2 * descriptor.kvHeads * descriptor.headDim
            + descriptor.qHeads * descriptor.headDim
            + (descriptor.indexerHeads ?? 0) * idxDim) * descriptor.hidden
        let hcCount = max(1, descriptor.hcCount ?? 1)
        let hcLowrank = descriptor.hcLowrank ?? 0
        let hcParams = 2 * descriptor.numLayers * (2 * hcCount * hcLowrank * hcCount * descriptor.hidden)
        let trunkWeightBytes = Int(Double(gdnCount * (mlpParams + gdnProjParams)
            + attnCount * (mlpParams + qsaProjParams) + hcParams) * bytesPerParam)
        let minWeights = max(512 << 20, embedBytes + headBytes + trunkWeightBytes)

        let onDisk = QWResidencyAdmission.hyperStreamOnDiskFootprint(
            packPath: packPath, minWeightsBytes: minWeights, streamNgrams: tuning.streamNgrams
        )
        let dflashSlots = QWHyperStreamRuntime.hyperStreamDFlashSlotCount(
            isColdStreaming: tuning.residentExpertsPerLayer != nil,
            physicalMemoryBytes: physicalMemoryBytes)
        let dflashDelta = QWDFlashFootprint.estimateFootprint(
            targetDescriptor: descriptor, targetPackPath: packPath, dflashPackPath: dflashPackPath,
            isDFlash: isDFlash, sessionSlotCount: dflashSlots)
        let rawWeightsBytes = max(512 << 20, onDisk.weightsBytes - dflashDelta.nativeMTPWeightBytes + dflashDelta.dflashWeightBytes)

        let alignedCap = QWCapacityPlan.steppedCapacity(clampedContext)
        let reserveGiB = tuning.osReserveGiB ?? (Double(QWCapacityBudget.defaultOSReserveBytes(
            physicalBytes: physicalMemoryBytes
        )) / Double(1 << 30))
        let reserveBytes = max(0, Int((reserveGiB * Double(1 << 30)).rounded()))
        let availBytes = max(0, (physicalMemoryBytes ?? 0) - reserveBytes)

        let perExpertEst = moeCount > 0 ? Int(Double(3 * descriptor.hidden * moeInter) * bytesPerParam) : 0
        let totalExpertEst = moeCount > 0 ? min(rawWeightsBytes - (64 << 20), descriptor.numLayers * moeCount * perExpertEst) : 0
        let topK = max(1, descriptor.expertsPerTok ?? 1)
        let canStream = moeCount > 1 && totalExpertEst > 0 && perExpertEst > 0
        let willStream = canStream && (
            (tuning.residentExpertsPerLayer.map { $0 > 0 && $0 < moeCount } ?? false)
                || (availBytes > 0 && rawWeightsBytes + onDisk.pleBytes > availBytes)
        )
        let hasNativeMTP = !isDFlash && descriptor.mtpLayers > 0 && !(willStream && mtpDrafts == 0)
        let fixedScratch = QWHyperStreamRuntime.fixedRuntimeScratchBytes(
            descriptor: descriptor, hasMTP: hasNativeMTP, hasDFlash: isDFlash,
            dflashScratchBytes: dflashDelta.dflashScratchBytes, capacity: alignedCap,
            maxSlots: willStream ? 1 : 4, hasVerifyStack: isDFlash || hasNativeMTP,
            mzfMode: effMZF)
        let prefillRows = willStream ? min(max(256, prefillChunkSize), 512) : min(max(256, prefillChunkSize), 1024)
        let prefillScratch = QWHyperStreamRuntime.prefillActivationBytes(
            descriptor: descriptor, maxRows: prefillRows, capacity: alignedCap)
        let lsaClusterBytes = idxDim > 0 ? (qsaLayers * max(1, (alignedCap + 2047) / 2048) * 64 * idxDim * 2) : 0
        let scratchBytes = fixedScratch + (willStream ? 0 : prefillScratch) + lsaClusterBytes
        let weightsBytes: Int
        let effResidentExperts: Int?
        if willStream {
            let pleOverhead = descriptor.pleModuleIndices.isEmpty ? 0 : QWHyperStreamRuntime.ngramRowCacheBytes
            let isTightHost = (physicalMemoryBytes ?? 0) > 0 && (physicalMemoryBytes ?? 0) <= (24 << 30)
            let plan = FNGPUColdPlanning.plan(
                totalWeightsBytes: rawWeightsBytes,
                totalExpertBytes: totalExpertEst,
                perExpertBytes: perExpertEst,
                moeLayers: descriptor.numLayers,
                totalExperts: moeCount,
                topK: topK,
                requestedResidentExperts: tuning.residentExpertsPerLayer,
                availableBytes: availBytes,
                fixedOverheadBytes: fixedScratch + pleOverhead + prefillScratch,
                minKVBytes: alignedCap * perTokBytes,
                safetyMarginBytes: isTightHost ? (1536 << 20) : (256 << 20))
            weightsBytes = plan.effectiveWeightsBytes + pleOverhead
            effResidentExperts = plan.residentExperts
        } else {
            weightsBytes = rawWeightsBytes + onDisk.pleBytes
            effResidentExperts = moeCount > 0 ? moeCount : nil
        }

        let fixedBytes = weightsBytes + scratchBytes
        let kvCap = availBytes > 0
            ? QWCapacityBudget.resolveKVCapacity(
                alignedCap: alignedCap,
                fixedBytes: fixedBytes,
                perTokenBytes: perTokBytes,
                availableBytes: availBytes
            )
            : (alignedCap >= 4096 ? (alignedCap + 1024) : alignedCap)
        let kvBytes = kvCap * perTokBytes
        let requiredBytes = fixedBytes + kvBytes
        let maxFitting = availBytes > fixedBytes ? min(QWKVCache.hardMaxTokensPerSeq, (availBytes - fixedBytes) / perTokBytes) : 0
        return QWContextMemoryEstimate(
            contextTokens: clampedContext, weightsBytes: weightsBytes, kvBytes: kvBytes,
            scratchAndStateBytes: scratchBytes, requiredBytes: requiredBytes,
            availableBytes: availBytes, maxFittingContext: maxFitting,
            fits: availBytes == 0 || requiredBytes <= availBytes,
            residentExpertsPerLayer: effResidentExperts)
    }

    private static func resolvePackFormatForEstimate(
        packPath: String?,
        descriptor: QWModelDescriptor,
        rawGeometry: QWModelGeometry,
        mtpWeightDrafts: Int
    ) -> (QWWeightFormat, Bool, QWWeightFormat?, Bool) {
        if let path = packPath, !path.isEmpty {
            let cacheKey = "\(path)|\(mtpWeightDrafts > 0)|\(descriptor.geometryDigestV2)"
            if let hit = cachedPackFormats.withLock({ $0[cacheKey] }) { return hit }
            let root = QWModelRoot(url: URL(fileURLWithPath: path))
            let isSafetensors = (root.kind == .safetensorsSingle || root.kind == .safetensorsSharded)
            let pk = (root.kind == .qwp1 || root.kind == nil)
                ? (try? QWQuant.Pack(url: URL(fileURLWithPath: path), descriptor: descriptor))
                : nil
            let st = isSafetensors ? (try? QWSafeTensorsContainer(url: root.weights)) : nil
            if let choice = try? Self.weightFormatChoice(
                for: root, quantization: descriptor.quantization, geometry: rawGeometry,
                mtpDrafts: mtpWeightDrafts, pack: pk) {
                let headSpec = Self.resolveHeadSpec(st: st, pack: pk, trunkFormat: choice.format,
                                                    geometry: rawGeometry)
                let routerBF16 = Self.resolveMoERouterIsBF16(
                    pack: pk, geometry: rawGeometry, mtpWeightDrafts: mtpWeightDrafts)
                let res = (choice.format, headSpec.isQ4g, headSpec.format, routerBF16)
                cachedPackFormats.withLock { $0[cacheKey] = res }
                return res
            }
            if isSafetensors {
                if let q = descriptor.quantization, let b = q.bits, let g = q.groupSize,
                   QWAQBlock.isSupported(bits: b, group: g) {
                    let trunkFmt = QWWeightFormat.nativeAffine(bits: b, groupSize: g)
                    let headSpec = Self.resolveHeadSpec(st: st, pack: nil, trunkFormat: trunkFmt,
                                                        geometry: rawGeometry)
                    return (trunkFmt, headSpec.isQ4g, headSpec.format, false)
                }
                return (.hq4G32, true, .hq4G32, false)
            }
        }
        if let q = descriptor.quantization, let b = q.bits, let g = q.groupSize,
           QWAQBlock.isSupported(bits: b, group: g) {
            return (.nativeAffine(bits: b, groupSize: g), false, nil, false)
        }
        return (.hq4G32, false, nil, false)
    }
}
