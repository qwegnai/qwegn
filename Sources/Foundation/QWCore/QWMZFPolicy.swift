// QWMZFPolicy.swift — Canonical capability, Polar-LM4 layout, and M1-M4 UMA policy for MZF-KV.
// Pure: shared across QWCore, QWAttn, QWEngine, QWServer, QWMenuBar, and qwg CLI.

import Foundation

/// Canonical Split-SoA `[packed codes | 2 B FP16 RMS/scale]` byte layout across MZF-KV sidecars.
public enum QWPolarSlabLayout {
    public static func codeBytesPerRow(dim: Int, isInt8: Bool = false) -> Int {
        let d = max(32, dim)
        return isInt8 ? d : (d / 2)
    }

    public static func rowBytes(dim: Int, isInt8: Bool = false) -> Int {
        codeBytesPerRow(dim: dim, isInt8: isInt8) + 2
    }

    public static func alignedSlab(
        rows: Int,
        dim: Int,
        rowAlignment: Int = 8,
        byteAlignment: Int = 256,
        isInt8: Bool = false
    ) -> (scaleByteOff: Int, totalBytes: Int) {
        let rAlign = max(1, rowAlignment)
        let bAlign = max(16, byteAlignment)
        let alignedRows = max(rAlign, ((max(1, rows) + rAlign - 1) / rAlign) * rAlign)
        let codeB = codeBytesPerRow(dim: dim, isInt8: isInt8)
        let scaleOff = ((alignedRows * codeB) + (bAlign - 1)) & ~(bAlign - 1)
        let scaleBytes = ((alignedRows * 2) + (bAlign - 1)) & ~(bAlign - 1)
        return (scaleOff, scaleOff + scaleBytes)
    }
}

/// Single source of truth for resolving `QWMZFCapabilities` and `QWMZFMode` across all 6 substrates.
public enum QWMZFPolicy {
    /// Returns whether `descriptor` exposes default MZF-KV capabilities (`0` family/model_type switches).
    public static func supportsAnyMZF(descriptor d: QWModelDescriptor) -> Bool {
        guard d.role != .speculativeDrafter && d.role != .decisionEncoder else { return false }
        let caps = capabilities(
            descriptor: d,
            isMetal4TensorCapable: true,
            supportsSimdgroupMMA: true,
            maxContext: max(d.maxPositionEmbeddings, QWLSAConfig.autoEmeansContextThresholdTokens)
        )
        return caps.supportsPolar
    }

    public static func smqaCapabilities(
        smqa: QWModelDescriptor.SparseMQAConfig?,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        m1m4UMAPromote: Bool = false
    ) -> QWMZFCapabilities {
        guard let smqa,
              smqa.indexHeadDim == 128,
              smqa.indexNHeads >= 1,
              smqa.indexNHeads <= 4,
              (isMetal4TensorCapable || supportsSimdgroupMMA) else {
            return .unsupported
        }
        let autoMode: QWMZFMode = (isMetal4TensorCapable || m1m4UMAPromote) ? .polarNAX : .off
        return QWMZFCapabilities(
            supportsPolar: true,
            supportsZonoCone: false,
            supportsFMSA2: false,
            supportsExactNAX: false,
            autoDefault: autoMode,
            legacyEnvKey: "QW_SMQA_MZF"
        )
    }

    public static func hcaCapabilities(
        hca: QWModelDescriptor.HCAConfig?,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        m1m4UMAPromote: Bool = false
    ) -> QWMZFCapabilities {
        guard let hca,
              hca.hasLearnedIndexer,
              hca.indexHeadDim == 128,
              hca.indexHeads > 0,
              hca.indexHeads <= 64,
              (isMetal4TensorCapable || supportsSimdgroupMMA) else {
            return .unsupported
        }
        let autoMode: QWMZFMode = (isMetal4TensorCapable || m1m4UMAPromote) ? .polarNAX : .off
        return QWMZFCapabilities(
            supportsPolar: true,
            supportsZonoCone: false,
            supportsFMSA2: false,
            supportsExactNAX: false,
            autoDefault: autoMode,
            legacyEnvKey: "QW_HCA_MZF"
        )
    }

    public static func mlaCapabilities(
        isDecoupledDSA: Bool,
        hasIndexer: Bool,
        poolShift: Int,
        idxDim: Int,
        ropeDim: Int,
        idxHeads: Int,
        kvLoraRank: Int,
        keyCompressorKind: QWModelDescriptor.MLAConfig.KeyCompressorKind,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        subSampledBudget: Bool = false,
        m1m4UMAPromote: Bool = false,
        defaultAutoOverride: QWMZFMode? = nil,
        allowSplitIndexer: Bool = true
    ) -> QWMZFCapabilities {
        let plainDSA = (isDecoupledDSA && hasIndexer && poolShift == 0 && ropeDim == 64 && keyCompressorKind == .none)
        let compressedDSA = (isDecoupledDSA && hasIndexer && poolShift == 2 && ropeDim == 64 && keyCompressorKind == .gatedSoftmaxFP32)
        let nopeMLA = (!isDecoupledDSA && hasIndexer && poolShift == 2 && ropeDim == 0 && keyCompressorKind == .none)
        let denseDecoupledMLA = (isDecoupledDSA && !hasIndexer && ropeDim == 64 && keyCompressorKind == .none)
        let idxOK: Bool
        if !hasIndexer {
            idxOK = true
        } else if nopeMLA {
            idxOK = idxDim == 128 && (idxHeads == 16 || idxHeads == 32 || idxHeads == 64)
        } else {
            idxOK = idxDim == 128 && (idxHeads == 8 || idxHeads == 16 || idxHeads == 32 || idxHeads == 64)
        }
        guard allowSplitIndexer,
              (plainDSA || compressedDSA || nopeMLA || denseDecoupledMLA),
              idxOK, kvLoraRank == 512,
              (isMetal4TensorCapable || supportsSimdgroupMMA) else {
            return .unsupported
        }
        let autoMode: QWMZFMode
        if !isMetal4TensorCapable {
            autoMode = m1m4UMAPromote ? .polarNAX : .off
        } else if !hasIndexer {
            autoMode = .polarNAX
        } else if let defaultAutoOverride {
            autoMode = defaultAutoOverride == .zonocone ? .polarNAX : defaultAutoOverride
        } else if plainDSA && subSampledBudget {
            autoMode = .full
        } else {
            autoMode = .polarNAX
        }
        return QWMZFCapabilities(
            supportsPolar: true,
            supportsZonoCone: isMetal4TensorCapable && plainDSA,
            supportsFMSA2: isMetal4TensorCapable && plainDSA,
            supportsExactNAX: isMetal4TensorCapable && hasIndexer,
            autoDefault: autoMode,
            legacyEnvKey: "QW_MLA_MZF"
        )
    }

    public static func mbsaCapabilities(
        idxDim: Int,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        m1m4UMAPromote: Bool = false
    ) -> QWMZFCapabilities {
        guard idxDim == 128 && (isMetal4TensorCapable || supportsSimdgroupMMA) else {
            return .unsupported
        }
        let autoMode: QWMZFMode = (isMetal4TensorCapable || m1m4UMAPromote) ? .polarNAX : .off
        return QWMZFCapabilities(
            supportsPolar: true,
            supportsZonoCone: false,
            supportsFMSA2: false,
            supportsExactNAX: false,
            autoDefault: autoMode,
            legacyEnvKey: "QW_MBSA_MZF"
        )
    }

    public static func qsaCapabilities(
        hasIndexCache: Bool,
        indexHeadDim: Int,
        compress: Int,
        headDim: Int,
        bankRows: Int,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        subSampledBudget: Bool = false,
        m1m4UMAPromote: Bool = false
    ) -> QWMZFCapabilities {
        let supported = hasIndexCache
            && (indexHeadDim == 128 || indexHeadDim == 256)
            && compress == 4
            && headDim == 256
            && bankRows <= 262_136
            && (bankRows % 8 == 0)
            && (isMetal4TensorCapable || supportsSimdgroupMMA)
        guard supported else { return .unsupported }
        let supportsFMSA = isMetal4TensorCapable
        let autoMode: QWMZFMode
        if isMetal4TensorCapable {
            autoMode = subSampledBudget ? .full : .polarNAX
        } else {
            autoMode = m1m4UMAPromote ? .polarNAX : .off
        }
        return QWMZFCapabilities(
            supportsPolar: true,
            supportsZonoCone: false,
            supportsFMSA2: supportsFMSA,
            supportsExactNAX: false,
            autoDefault: autoMode,
            legacyEnvKey: "QW_QSA_MZF"
        )
    }

    public static func qsaCapabilities(
        descriptor d: QWModelDescriptor,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        subSampledBudget: Bool = false,
        m1m4UMAPromote: Bool = false
    ) -> QWMZFCapabilities {
        let idxH = d.indexerHeads ?? 0
        let idxD = d.indexerHeadDim ?? 0
        let comp = max(1, d.indexerCompressRatio ?? 4)
        let bankRows = 2 * d.qHeads * d.headDim + 2 * d.kvHeads * d.headDim + (idxH + (d.indexerKvHeads ?? 1)) * idxD
        return qsaCapabilities(
            hasIndexCache: idxH > 0 && idxD > 0,
            indexHeadDim: idxD,
            compress: comp,
            headDim: d.headDim,
            bankRows: bankRows,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            subSampledBudget: subSampledBudget,
            m1m4UMAPromote: m1m4UMAPromote
        )
    }

    public static func lsaCapabilities(
        isMultiHeadDirect: Bool,
        indexDim: Int,
        sliceDim: Int = 128,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        m1m4UMAPromote: Bool = false
    ) -> QWMZFCapabilities {
        let dimOK = isMultiHeadDirect
            ? (sliceDim >= 32 && sliceDim <= 256 && (sliceDim % 32) == 0)
            : (indexDim == 64 || indexDim == 128)
        guard dimOK, (isMetal4TensorCapable || supportsSimdgroupMMA) else {
            return .unsupported
        }
        let autoMode: QWMZFMode = (isMetal4TensorCapable || m1m4UMAPromote) ? .polarNAX : .off
        return QWMZFCapabilities(
            supportsPolar: true,
            supportsZonoCone: false,
            supportsFMSA2: false,
            supportsExactNAX: false,
            autoDefault: autoMode,
            legacyEnvKey: "QW_LSA_MZF"
        )
    }

    /// Resolves primary-substrate `QWMZFCapabilities` directly from `QWModelDescriptor`.
    public static func capabilities(
        descriptor d: QWModelDescriptor,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        subSampledBudget: Bool = false,
        m1m4UMAPromote: Bool = false,
        lsaConfig: QWLSAConfig = QWLSAConfig(mode: .auto),
        maxContext: Int? = nil
    ) -> QWMZFCapabilities {
        guard d.role != .speculativeDrafter && d.role != .decisionEncoder else {
            return .unsupported
        }
        if d.wideResidualConfig != nil {
            return smqaCapabilities(
                smqa: d.sparseMQAConfig,
                isMetal4TensorCapable: isMetal4TensorCapable,
                supportsSimdgroupMMA: supportsSimdgroupMMA,
                m1m4UMAPromote: m1m4UMAPromote
            )
        }
        let execPlan = d.executionPlan
        let attnLayers = execPlan.filter { d.isFullAttention($0) }.count
        let hcaLayers = execPlan.filter { d.isCompressedAttention($0) }.count
        if let mla = d.mlaConfig ?? d.hybridMLAConfig.map({
            QWModelDescriptor.MLAConfig(
                qHeads: $0.qHeads,
                qProjection: $0.qLoraRank > 0 ? .factored(rank: $0.qLoraRank) : .direct,
                kvLoraRank: $0.kvLoraRank,
                qkNopeHeadDim: $0.qkNopeHeadDim,
                qkRopeHeadDim: $0.qkRopeHeadDim,
                vHeadDim: $0.vHeadDim
            )
        }), attnLayers > 0, !d.mlaUseNoPE {
            let pShift = mla.keyCompressorKind == .gatedSoftmaxFP32
                ? max(0, (d.indexerCompressRatio ?? 4).trailingZeroBitCount)
                : 0
            return mlaCapabilities(
                isDecoupledDSA: true,
                hasIndexer: mla.hasIndexer,
                poolShift: pShift,
                idxDim: d.indexerHeadDim ?? 0,
                ropeDim: mla.qkRopeHeadDim,
                idxHeads: d.indexerHeads ?? 0,
                kvLoraRank: mla.kvLoraRank,
                keyCompressorKind: mla.keyCompressorKind,
                isMetal4TensorCapable: isMetal4TensorCapable,
                supportsSimdgroupMMA: supportsSimdgroupMMA,
                subSampledBudget: subSampledBudget,
                m1m4UMAPromote: m1m4UMAPromote
            )
        }
        if let hca = d.hcaConfig, hcaLayers > 0, hca.hasSharedKV {
            return hcaCapabilities(
                hca: hca,
                isMetal4TensorCapable: isMetal4TensorCapable,
                supportsSimdgroupMMA: supportsSimdgroupMMA,
                m1m4UMAPromote: m1m4UMAPromote
            )
        }
        if d.mlaUseNoPE, attnLayers > 0 {
            return mlaCapabilities(
                isDecoupledDSA: false,
                hasIndexer: true,
                poolShift: 2,
                idxDim: d.indexerHeadDim ?? 128,
                ropeDim: 0,
                idxHeads: d.indexerHeads ?? 0,
                kvLoraRank: d.kvLoraRank ?? 512,
                keyCompressorKind: .none,
                isMetal4TensorCapable: isMetal4TensorCapable,
                supportsSimdgroupMMA: supportsSimdgroupMMA,
                subSampledBudget: subSampledBudget,
                m1m4UMAPromote: m1m4UMAPromote
            )
        }
        if let bsa = d.blockSparseGQAConfig, attnLayers > 0 {
            return mbsaCapabilities(
                idxDim: bsa.indexerHeadDim,
                isMetal4TensorCapable: isMetal4TensorCapable,
                supportsSimdgroupMMA: supportsSimdgroupMMA,
                m1m4UMAPromote: m1m4UMAPromote
            )
        }
        if (d.hcCount ?? 1) > 1 {
            guard attnLayers > 0 else { return .unsupported }
            return qsaCapabilities(
                descriptor: d,
                isMetal4TensorCapable: isMetal4TensorCapable,
                supportsSimdgroupMMA: supportsSimdgroupMMA,
                subSampledBudget: subSampledBudget,
                m1m4UMAPromote: m1m4UMAPromote
            )
        }
        if let ixDim = d.indexerHeadDim, ixDim > 0, attnLayers > 0 {
            return qsaCapabilities(
                descriptor: d,
                isMetal4TensorCapable: isMetal4TensorCapable,
                supportsSimdgroupMMA: supportsSimdgroupMMA,
                subSampledBudget: subSampledBudget,
                m1m4UMAPromote: m1m4UMAPromote
            )
        }
        return fallbackLSACapabilities(
            descriptor: d,
            execPlan: execPlan,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            m1m4UMAPromote: m1m4UMAPromote,
            lsaConfig: lsaConfig,
            maxContext: maxContext
        )
    }

    private static func fallbackLSACapabilities(
        descriptor d: QWModelDescriptor,
        execPlan: [Int],
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        m1m4UMAPromote: Bool,
        lsaConfig: QWLSAConfig,
        maxContext: Int?
    ) -> QWMZFCapabilities {
        let nonSWA = execPlan.contains { d.isFullAttention($0) && d.layerSlidingWindow($0) == 0 }
        guard nonSWA, d.kvHeads > 0, d.headDim > 0, lsaConfig.isEnabled else { return .unsupported }
        let sliceDim = d.lsaHeadSliceDim
        let ctx = maxContext ?? d.maxPositionEmbeddings
        let strat = lsaConfig.resolvingRuntimeStrategy(
            qHeads: d.qHeads, kvHeads: d.kvHeads, sliceDim: sliceDim,
            hasSinkRel: d.attentionSinkRelConfig != nil, maxContext: ctx
        )
        let mh = strat.prefersMultiHeadDirect
            && (strat.config.alignedClusterBlock != QWLSAConfig.emeansClusterBlock)
            && QWLSAConfig.supportsFullSliceQ4Direct(qHeads: d.qHeads, kvHeads: d.kvHeads, sliceDim: sliceDim)
        return lsaCapabilities(
            isMultiHeadDirect: mh,
            indexDim: QWLSAConfig.defaultIndexDim,
            sliceDim: sliceDim,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            m1m4UMAPromote: m1m4UMAPromote
        )
    }

    public static func resolvedMode(
        descriptor d: QWModelDescriptor,
        requested: QWMZFMode,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool,
        subSampledBudget: Bool = false,
        m1m4UMAPromote: Bool = false,
        lsaConfig: QWLSAConfig = QWLSAConfig(mode: .auto),
        maxContext: Int? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> QWMZFMode {
        let caps = capabilities(
            descriptor: d,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            subSampledBudget: subSampledBudget,
            m1m4UMAPromote: m1m4UMAPromote,
            lsaConfig: lsaConfig,
            maxContext: maxContext
        )
        return QWMZFMode.resolved(requested: requested, capabilities: caps, environment: environment)
    }
}
