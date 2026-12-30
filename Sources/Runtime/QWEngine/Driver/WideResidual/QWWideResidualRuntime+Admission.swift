// QWWideResidualRuntime+Admission.swift — Memory sizing and 1M admission planner for WideResidual trunks.
import Foundation
import QWCore
import QWHAL
import QWKV

extension QWWideResidualRuntime {
    static let defaultAutoPromoteSourceChunk = 4096
    static let minAutoPromoteAvailableBytes = 72 << 30

    struct AdmissionSizing {
        let weightsEst: Int
        let fixedScratchEst: Int
        let perTokBytes: Int
        let availableBytes: Int
        let capacityPlan: QWCapacityPlan
        let finalCap: Int
        let totalPlannedBytes: Int
    }

    static func resolveEffectivePrefillChunk(
        requested: Int,
        descriptor desc: QWModelDescriptor,
        baseModelBytes: Int,
        rawKVMode: String,
        requestedTokens: Int?,
        hasMTP: Bool,
        mtpDrafts: Int,
        availableBytes: Int,
        mzfMode: QWMZFMode = .auto,
        isMetal4TensorCapable: Bool = QWDeviceCaps.current?.isMetal4TensorCapable == true,
        supportsSimdgroupMMA: Bool = QWDeviceCaps.current?.supportsSimdgroupMMA == true
    ) throws -> (chunk: Int, sizing: AdmissionSizing) {
        let sizingBase = try computeAdmissionSizing(
            descriptor: desc, baseModelBytes: baseModelBytes, rawKVMode: rawKVMode,
            requestedTokens: requestedTokens, prefillChunkSize: requested,
            hasMTP: hasMTP, mtpDrafts: mtpDrafts, availableBytes: availableBytes, mzfMode: mzfMode,
            isMetal4TensorCapable: isMetal4TensorCapable, supportsSimdgroupMMA: supportsSimdgroupMMA
        )
        guard requested == defaultAutoPromoteSourceChunk,
              availableBytes >= minAutoPromoteAvailableBytes else {
            return (requested, sizingBase)
        }
        let sizing8192 = try computeAdmissionSizing(
            descriptor: desc, baseModelBytes: baseModelBytes, rawKVMode: rawKVMode,
            requestedTokens: requestedTokens, prefillChunkSize: QWPrefillLimits.maxRows,
            hasMTP: hasMTP, mtpDrafts: mtpDrafts, availableBytes: availableBytes, mzfMode: mzfMode,
            isMetal4TensorCapable: isMetal4TensorCapable, supportsSimdgroupMMA: supportsSimdgroupMMA
        )
        if sizing8192.capacityPlan.fits && sizing8192.finalCap >= sizingBase.finalCap {
            return (QWPrefillLimits.maxRows, sizing8192)
        }
        return (requested, sizingBase)
    }

    static func computeAdmissionSizing(
        descriptor desc: QWModelDescriptor,
        baseModelBytes: Int,
        rawKVMode: String,
        requestedTokens: Int?,
        prefillChunkSize: Int,
        hasMTP: Bool,
        mtpDrafts: Int,
        availableBytes: Int,
        mzfMode: QWMZFMode = .auto,
        isMetal4TensorCapable: Bool = QWDeviceCaps.current?.isMetal4TensorCapable == true,
        supportsSimdgroupMMA: Bool = QWDeviceCaps.current?.supportsSimdgroupMMA == true
    ) throws -> AdmissionSizing {
        let kvDim = desc.kvHeads * desc.headDim
        let kvPageB = QWWideResidualSession.kvPageBytes(
            kvModeRaw: rawKVMode == "f16" ? 0 : (rawKVMode == "q8" ? 1 : 2),
            kvDim: kvDim, kvHeads: desc.kvHeads
        )
        let kvRowTotal = (kvPageB * 2) / WRKVPool.pageSize
        let idxDim = desc.sparseMQAConfig?.indexHeadDim ?? 128
        let effMZF = QWWideResidualSession.resolveMZFMode(
            smqaConfig: desc.sparseMQAConfig,
            explicit: mzfMode.isExplicitOverride ? mzfMode : nil,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA
        )
        let idxRowBytes = effMZF.usesPolarSidecars
            ? (WRKVPool.polarIdxPageBytes / WRKVPool.pageSize)
            : (idxDim * 2)
        let smqaCount = (0..<desc.numLayers).filter { !desc.isLinearAttention($0) }.count
            + (hasMTP ? 1 : 0)
        let perTokBytes = max(1, smqaCount * (kvRowTotal + idxRowBytes))

        let gdpCount = (0..<desc.numLayers).filter { desc.isLinearAttention($0) }.count
        var gdpBytes: Int = 0
        if let gdp = desc.gdpConfig {
            let statePerLayer: Int = gdp.nVHeads * gdp.vHeadDim * gdp.qkHeadDim * 4
            let convRows: Int = max(1, gdp.convKernelSize - 1)
            let convPerLayer: Int = convRows * gdp.qkvChannels * 2
            gdpBytes = gdpCount * (statePerLayer + convPerLayer)
        }
        let snapMultiplier = (hasMTP && mtpDrafts > 0) ? QWWideResidualSession.maxVerifySteps : 0
        let snapBytes = snapMultiplier * gdpBytes
        let maxChunk = min(max(32, min(8192, prefillChunkSize)), QWKVCache.hardMaxTokensPerSeq)
        let fixedScratchEst = gdpBytes + snapBytes + maxChunk * desc.hidden * 24 + (96 << 20)

        let hardCap = QWKVCache.hardMaxTokensPerSeq
        let capPlan = try QWCapacityPlan.plan(
            nativeWindow: desc.maxPositionEmbeddings,
            requested: requestedTokens,
            perTokenBytes: perTokBytes,
            fixedBytes: baseModelBytes + fixedScratchEst,
            availableBytes: availableBytes,
            yarnAllowed: true
        )
        let alignedCap = QWCapacityPlan.steppedCapacity(capPlan.context)
        let resolvedCap = QWCapacityBudget.resolveKVCapacity(
            alignedCap: alignedCap,
            fixedBytes: baseModelBytes + fixedScratchEst,
            perTokenBytes: perTokBytes,
            availableBytes: availableBytes
        )
        let capCeiling = capPlan.context <= desc.maxPositionEmbeddings ? desc.maxPositionEmbeddings : hardCap
        let finalCap = max(256, (min(capCeiling, max(capPlan.context, resolvedCap)) + 255) & ~255)
        return AdmissionSizing(
            weightsEst: baseModelBytes,
            fixedScratchEst: fixedScratchEst,
            perTokBytes: perTokBytes,
            availableBytes: availableBytes,
            capacityPlan: capPlan,
            finalCap: finalCap,
            totalPlannedBytes: baseModelBytes + fixedScratchEst + finalCap * perTokBytes
        )
    }
}
