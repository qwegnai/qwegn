// QWMLAAttnOperator+MZF.swift — Multipole-Zonotope-Field (MZF-KV) execution modes,
// Split-SoA Spherical Gaussian Polar sidecar helpers, Bipolar DC ZonoCone-8 NAX scoring,
// and Zero-Subtraction Page-256 Fast Multipole Softmax Attention (FMSA-2).

import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWKV

extension QWMLAAttnOperator {
    public final class MultipoleState: @unchecked Sendable {
        public let buffer: QWTensorValue
        public let maxPages: Int
        public var builtPages: Int = 0

        public init(buffer: QWTensorValue, maxPages: Int) {
            self.buffer = buffer
            self.maxPages = maxPages
        }
    }

    internal static let mzfMultipoleBytesPerPage = 1168
    internal static let mzfZonoVecs = 8

    internal struct MZFPackParams {
        var T: UInt32
        var pos0: UInt32
        var hasIdx: UInt32
        var hasKPe: UInt32
        var idxRmsByteOff: UInt32
        var kPeScaleByteOff: UInt32
        var kPeRingMask: UInt32
        var reserved: UInt32 = 0
    }

    internal struct MZFZonoPrepParams {
        var T: UInt32
        var idxHeads: UInt32
        var idxDim: UInt32
        var qChannels: UInt32
        var qFullStride: UInt32
        var reserved: UInt32 = 0
    }

    internal struct MZFMultipoleBuildParams {
        var startPage: UInt32
        var numPages: UInt32
        var kvMode: UInt32
        var ropeDim: UInt32
        var kPePolarScaleOff: UInt32
        var kPeRingMask: UInt32
    }

    internal struct MZFFMSABlendParams {
        var T: UInt32
        var pos0: UInt32
        var qHeads: UInt32
        var headDim: UInt32
        var topK: UInt32
        var windowTokens: UInt32
        var listStride: UInt32
        var ropeDim: UInt32
        var qRopeOffset: UInt32
        var qFullStride: UInt32
        var softmaxScale: Float
        var nearMLStride: UInt32
    }

    internal struct MZFPipelines {
        let packSidecars: (any MTLComputePipelineState)?
        let zonoPrep: (any MTLComputePipelineState)?
        let buildMultipoles: (any MTLComputePipelineState)?
        let fmsaBlend: (any MTLComputePipelineState)?
        let scoreExactF16: (any MTLComputePipelineState)?
        let scoreExactLM4: (any MTLComputePipelineState)?
        let scoreZono8LM4: (any MTLComputePipelineState)?

        static let empty = MZFPipelines(
            packSidecars: nil, zonoPrep: nil, buildMultipoles: nil, fmsaBlend: nil,
            scoreExactF16: nil, scoreExactLM4: nil, scoreZono8LM4: nil
        )

        static func load(hal: QWHal, mode: QWMZFMode, hasIndexer: Bool = true, useNAX: Bool? = nil) throws -> MZFPipelines {
            let isNAX = useNAX ?? hal.caps.isMetal4TensorCapable
            guard mode != .off, (isNAX || hal.caps.supportsSimdgroupMMA) else { return .empty }
            let lm4ScoreName = isNAX ? "qwg_mla_mzf_score_exact_nax_lm4" : "qwg_mla_indexer_score_mma_lm4"
            return MZFPipelines(
                packSidecars: mode.usesPolarSidecars ? try hal.pipeline("qwg_mla_mzf_pack_sidecars") : nil,
                zonoPrep: (isNAX && hasIndexer && mode.usesZonoCone) ? try hal.pipeline("qwg_mla_mzf_zonocone_prep") : nil,
                buildMultipoles: (isNAX && hasIndexer && mode.usesFMSA2) ? try hal.pipeline("qwg_mla_mzf_build_page_multipoles") : nil,
                fmsaBlend: (isNAX && hasIndexer && mode.usesFMSA2) ? try hal.pipeline("qwg_mla_mzf_fmsa2_blend") : nil,
                scoreExactF16: (isNAX && hasIndexer && mode == .exactNAX) ? try hal.pipeline("qwg_mla_mzf_score_exact_nax_f16") : nil,
                scoreExactLM4: (hasIndexer && mode.usesPolarSidecars) ? try hal.pipeline(lm4ScoreName) : nil,
                scoreZono8LM4: (isNAX && hasIndexer && mode.usesPolarSidecars) ? try hal.pipeline("qwg_mla_mzf_score_zonocone8_nax_lm4") : nil
            )
        }
    }

    internal struct MZFScratchOffsets {
        let stageKIdxOff, stageKPeOff, zonoQOff, zonoWOff, nearMLOff, stageRows, nearMLCount: Int

        static func reserve(
            mode: QWMZFMode, hasIndexer: Bool = true, useNAX: Bool = true, stageRows: Int, maxQHeads: Int, reserve: (Int) -> Int
        ) -> MZFScratchOffsets {
            let polar = mode.usesPolarSidecars
            let zono = useNAX && hasIndexer && mode.usesZonoCone
            let fmsa = useNAX && hasIndexer && mode.usesFMSA2
            let slotNearCount = max(64, (max(1, maxQHeads) + 31) & ~31)
            let nearCount = max(stageRows * max(1, maxQHeads), QWMLAAttnOperator.maxDecodeBatchRows * slotNearCount)
            return MZFScratchOffsets(
                stageKIdxOff: reserve((polar && hasIndexer) ? stageRows * 128 * 2 : 0),
                stageKPeOff: reserve(polar ? stageRows * 64 * 2 : 0),
                zonoQOff: reserve(zono ? stageRows * QWMLAAttnOperator.mzfZonoVecs * 128 * 2 : 0),
                zonoWOff: reserve(zono ? stageRows * QWMLAAttnOperator.mzfZonoVecs * 4 : 0),
                nearMLOff: reserve(fmsa ? nearCount * 8 : 0),
                stageRows: stageRows, nearMLCount: nearCount
            )
        }

        func makeScratch(region: QWMRegion, mode: QWMZFMode, useNAX: Bool = true) -> MZFScratch {
            let pRows = mode.usesPolarSidecars ? stageRows : 1
            let zRows = (useNAX && mode.usesZonoCone) ? stageRows : 1
            let nCount = (useNAX && mode.usesFMSA2) ? nearMLCount : 1
            return MZFScratch(
                stageKIdx: QWTensorValue(region: region, offset: stageKIdxOff, shape: QWTensorShape([pRows, 128], .f16)),
                stageKPe: QWTensorValue(region: region, offset: stageKPeOff, shape: QWTensorShape([pRows, 64], .f16)),
                zonoQ: QWTensorValue(region: region, offset: zonoQOff, shape: QWTensorShape([zRows, QWMLAAttnOperator.mzfZonoVecs * 128], .f16)),
                zonoW: QWTensorValue(region: region, offset: zonoWOff, shape: QWTensorShape([zRows, QWMLAAttnOperator.mzfZonoVecs], .f32)),
                nearML: QWTensorValue(region: region, offset: nearMLOff, shape: QWTensorShape([nCount, 2], .f32))
            )
        }
    }

    internal struct MZFScratch {
        let stageKIdx: QWTensorValue
        let stageKPe: QWTensorValue
        let zonoQ: QWTensorValue
        let zonoW: QWTensorValue
        let nearML: QWTensorValue
    }

    public static func supportsMZF(
        isDecoupledDSA: Bool, hasIndexer: Bool, poolShift: Int, idxDim: Int, ropeDim: Int,
        idxHeads: Int, kvLoraRank: Int, keyCompressorKind: QWModelDescriptor.MLAConfig.KeyCompressorKind,
        isMetal4TensorCapable: Bool, supportsSimdgroupMMA: Bool = false
    ) -> Bool {
        QWMZFPolicy.mlaCapabilities(
            isDecoupledDSA: isDecoupledDSA, hasIndexer: hasIndexer, poolShift: poolShift,
            idxDim: idxDim, ropeDim: ropeDim, idxHeads: idxHeads, kvLoraRank: kvLoraRank,
            keyCompressorKind: keyCompressorKind, isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            allowSplitIndexer: ProcessInfo.processInfo.environment["QW_MLA_IDX_SPLIT"] != "0"
        ).supportsPolar
    }

    public static func mzfCapabilities(
        supported: Bool, isDecoupledDSA: Bool, hasIndexer: Bool = true,
        keyCompressorKind: QWModelDescriptor.MLAConfig.KeyCompressorKind,
        isMetal4TensorCapable: Bool = true, subSampledBudget: Bool = false,
        m1m4UMAPromote: Bool = false, defaultAutoOverride: QWMZFMode? = nil
    ) -> QWMZFCapabilities {
        guard supported else { return .unsupported }
        let plainDSA = isDecoupledDSA && hasIndexer && keyCompressorKind == .none
        let autoMode: QWMZFMode
        if !isMetal4TensorCapable {
            autoMode = m1m4UMAPromote ? .polarNAX : .off
        } else if !hasIndexer {
            autoMode = .polarNAX
        } else if let defaultAutoOverride {
            autoMode = defaultAutoOverride == .zonocone ? .polarNAX : defaultAutoOverride
        } else {
            autoMode = (plainDSA && subSampledBudget) ? .full : .polarNAX
        }
        return QWMZFCapabilities(
            supportsPolar: true, supportsZonoCone: isMetal4TensorCapable && plainDSA,
            supportsFMSA2: isMetal4TensorCapable && plainDSA,
            supportsExactNAX: isMetal4TensorCapable && hasIndexer,
            autoDefault: autoMode, legacyEnvKey: "QW_MLA_MZF"
        )
    }

    public static func resolveMZFMode(
        supported: Bool, defaultAuto: QWMZFMode = .full, explicit: QWMZFMode? = nil,
        isDecoupledDSA: Bool = true,
        keyCompressorKind: QWModelDescriptor.MLAConfig.KeyCompressorKind = .none,
        isMetal4TensorCapable: Bool = true
    ) -> QWMZFMode {
        let caps = mzfCapabilities(
            supported: supported, isDecoupledDSA: isDecoupledDSA,
            keyCompressorKind: keyCompressorKind, isMetal4TensorCapable: isMetal4TensorCapable,
            defaultAutoOverride: defaultAuto
        )
        return QWMZFMode.resolved(requested: explicit ?? .auto, capabilities: caps)
    }

    public static func effectiveMZFMode(
        geometry: QWModelGeometry,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool = false,
        explicit: QWMZFMode? = nil,
        subSampledBudget: Bool = false
    ) -> QWMZFMode {
        let dsa = geometry.usesDecoupledRopeMLA
        let mla = geometry.mlaConfig
        let hmla = geometry.hybridMLAConfig
        let ropeDim = dsa ? (mla?.qkRopeHeadDim ?? hmla?.qkRopeHeadDim ?? geometry.qkRopeHeadDim) : 0
        let kvRank = mla?.kvLoraRank ?? hmla?.kvLoraRank ?? geometry.kvLoraRank
        let hasIdx = geometry.mlaHasIndexer || geometry.usesNoPEMLA
        let idxHeads = hasIdx ? max(1, geometry.indexerHeads) : 0
        let idxDim = hasIdx ? max(32, geometry.indexerHeadDim) : 0
        let compKind = mla?.keyCompressorKind ?? .none
        let pShift = dsa ? geometry.indexerPoolShift : 2
        let ok = supportsMZF(
            isDecoupledDSA: dsa, hasIndexer: hasIdx, poolShift: pShift,
            idxDim: idxDim, ropeDim: ropeDim, idxHeads: idxHeads, kvLoraRank: kvRank,
            keyCompressorKind: compKind, isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA
        )
        let caps = mzfCapabilities(
            supported: ok, isDecoupledDSA: dsa, hasIndexer: hasIdx,
            keyCompressorKind: compKind, isMetal4TensorCapable: isMetal4TensorCapable,
            subSampledBudget: subSampledBudget
        )
        return QWMZFMode.resolved(requested: explicit ?? .auto, capabilities: caps)
    }

    public static func perTokenSidecarBytes(
        geometry: QWModelGeometry,
        activeAttnLayers: Int,
        isMetal4TensorCapable: Bool = QWDeviceCaps.current?.isMetal4TensorCapable == true,
        supportsSimdgroupMMA: Bool = QWDeviceCaps.current?.supportsSimdgroupMMA == true,
        explicitMZFMode: QWMZFMode? = nil,
        subSampledBudget: Bool = false
    ) -> Int {
        if geometry.usesNoPEMLA {
            let mode = effectiveMZFMode(
                geometry: geometry, isMetal4TensorCapable: isMetal4TensorCapable,
                supportsSimdgroupMMA: supportsSimdgroupMMA,
                explicit: explicitMZFMode, subSampledBudget: subSampledBudget)
            if mode.usesPolarSidecars {
                return activeAttnLayers * ((66 + 3) / 4)
            }
            return activeAttnLayers * ((geometry.indexerHeadDim * 2) / 4)
        }
        guard geometry.usesDecoupledRopeMLA else { return 0 }
        let swaCount = geometry.descriptor.fullAttentionLayers.filter {
            geometry.descriptor.layerSlidingWindow($0) > 0
        }.count
        let globalLayers = max(0, activeAttnLayers - swaCount)
        let hasKeyComp = geometry.mlaConfig?.keyCompressorKind == .gatedSoftmaxFP32
        let poolDiv = hasKeyComp ? (1 << max(0, geometry.indexerPoolShift)) : 1
        let mode = effectiveMZFMode(
            geometry: geometry, isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            explicit: explicitMZFMode, subSampledBudget: subSampledBudget)
        if mode.usesPolarSidecars {
            let idxBytes = geometry.mlaHasIndexer ? ((66 + poolDiv - 1) / poolDiv) : 0
            let perLayer = idxBytes + 66 + (mode.usesFMSA2 ? 5 : 0)
            return globalLayers * perLayer
        }
        let ropeDim = geometry.mlaConfig?.qkRopeHeadDim ?? geometry.hybridMLAConfig?.qkRopeHeadDim ?? 64
        let idxDim = geometry.mlaHasIndexer ? max(32, geometry.indexerHeadDim) : 0
        let idxBytes = (idxDim * 2 + poolDiv - 1) / poolDiv
        return globalLayers * (idxBytes + ropeDim * 2)
    }

    internal static func reserveSidecarStorage(
        rows: Int,
        fullElemCols: Int,
        isPolar: Bool,
        reserve: (Int) -> Int
    ) -> (offset: Int, polarScaleRelByteOff: Int) {
        guard rows > 0 else { return (reserve(0), 0) }
        guard isPolar else { return (reserve(rows * fullElemCols * 2), 0) }
        let plane0 = reserve(rows * QWPolarSlabLayout.codeBytesPerRow(dim: 128))
        let plane1 = reserve(rows * 2)
        return (plane0, plane1 - plane0)
    }

    internal static func sidecarSnapshotBytes(
        rows: Int,
        fullRowBytes: Int,
        polarScaleRelByteOff: Int
    ) -> Int {
        guard rows > 0 else { return 0 }
        return polarScaleRelByteOff > 0 ? (rows * QWPolarSlabLayout.rowBytes(dim: 128)) : (rows * fullRowBytes)
    }

    internal static func appendSidecarSnapshot(
        into out: inout Data,
        basePtr: UnsafeMutableRawPointer,
        offset: Int,
        polarScaleRelByteOff: Int,
        rows: Int,
        fullRowBytes: Int
    ) {
        guard rows > 0 else { return }
        if polarScaleRelByteOff > 0 {
            out.append(basePtr.advanced(by: offset).assumingMemoryBound(to: UInt8.self), count: rows * 64)
            out.append(
                basePtr.advanced(by: offset + polarScaleRelByteOff).assumingMemoryBound(to: UInt8.self),
                count: rows * 2
            )
        } else {
            out.append(basePtr.advanced(by: offset).assumingMemoryBound(to: UInt8.self), count: rows * fullRowBytes)
        }
    }

    internal static func restoreSidecarSnapshot(
        from srcBase: UnsafeRawPointer,
        cursor: inout Int,
        basePtr: UnsafeMutableRawPointer,
        offset: Int,
        polarScaleRelByteOff: Int,
        rows: Int,
        fullRowBytes: Int
    ) {
        guard rows > 0 else { return }
        if polarScaleRelByteOff > 0 {
            basePtr.advanced(by: offset).copyMemory(from: srcBase.advanced(by: cursor), byteCount: rows * 64)
            cursor += rows * 64
            basePtr.advanced(by: offset + polarScaleRelByteOff)
                .copyMemory(from: srcBase.advanced(by: cursor), byteCount: rows * 2)
            cursor += rows * 2
        } else {
            basePtr.advanced(by: offset).copyMemory(from: srcBase.advanced(by: cursor), byteCount: rows * fullRowBytes)
            cursor += rows * fullRowBytes
        }
    }

    internal func encodeMZFPackSidecars(
        _ enc: any MTLComputeCommandEncoder,
        ls: LayerState,
        stageRowOffset: Int,
        pos0: Int,
        rows: Int
    ) {
        guard mzfMode.usesPolarSidecars, rows > 0, let pso = mzfPipelines.packSidecars else { return }
        let hasIdx = ls.hasIndexer && ls.pooledPolarRmsByteOff > 0 && !ls.hasKeyCompressor
        let hasKPe = ls.kPeCache != nil && ls.kPePolarScaleByteOff > 0
        guard hasIdx || hasKPe else { return }
        let stIdx = mzfScratch.stageKIdx.slice(byteOffset: stageRowOffset * 128 * 2, count: rows * 128, dtype: .f16)
        let stPe = mzfScratch.stageKPe.slice(byteOffset: stageRowOffset * 64 * 2, count: rows * 64, dtype: .f16)
        var prm = MZFPackParams(
            T: UInt32(rows),
            pos0: UInt32(pos0),
            hasIdx: hasIdx ? 1 : 0,
            hasKPe: hasKPe ? 1 : 0,
            idxRmsByteOff: UInt32(ls.pooledPolarRmsByteOff),
            kPeScaleByteOff: UInt32(ls.kPePolarScaleByteOff),
            kPeRingMask: UInt32(ls.kPeRingCap > 0 ? (ls.kPeRingCap - 1) : 0)
        )
        enc.setComputePipelineState(pso)
        stIdx.bind(enc, index: 0)
        stPe.bind(enc, index: 1)
        ls.pooledKeys.bind(enc, index: 2)
        (ls.kPeCache ?? ls.pooledKeys).bind(enc, index: 3)
        enc.setBytes(&prm, length: MemoryLayout<MZFPackParams>.stride, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    internal func encodeMZFUpdateMultipoles(
        _ enc: any MTLComputeCommandEncoder,
        ls: LayerState,
        kv: (k: QWKVLayerView, v: QWKVLayerView),
        completedTokens: Int
    ) {
        guard mzfMode.usesFMSA2,
              let mpState = ls.multipoleState,
              let pso = mzfPipelines.buildMultipoles else {
            return
        }
        let targetPages = min(mpState.maxPages, max(0, completedTokens >> 8))
        if targetPages < mpState.builtPages { mpState.builtPages = 0 }
        let startPage = mpState.builtPages
        guard targetPages > startPage else { return }
        var prm = MZFMultipoleBuildParams(
            startPage: UInt32(startPage),
            numPages: UInt32(targetPages - startPage),
            kvMode: Self.kvModeCode(kv.k.mode),
            ropeDim: UInt32(ropeDim),
            kPePolarScaleOff: UInt32(ls.kPePolarScaleByteOff),
            kPeRingMask: UInt32(ls.kPeRingCap > 0 ? (ls.kPeRingCap - 1) : 0)
        )
        enc.setComputePipelineState(pso)
        kv.k.pool.bindTo(enc, index: 0)
        kv.v.pool.bindTo(enc, index: 1)
        kv.k.table.bind(enc, index: 2)
        kv.v.table.bind(enc, index: 3)
        (ls.kPeCache ?? mlaLatentScratch).bind(enc, index: 4)
        mpState.buffer.bind(enc, index: 5)
        enc.setBytes(&prm, length: MemoryLayout<MZFMultipoleBuildParams>.stride, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: targetPages - startPage, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        mpState.builtPages = targetPages
    }

    internal func coarseRooflineSpec(
        effIdxHeads: Int, expandGroups: Bool, usesZonoCone: Bool, probeClusters: Int, candCap: Int
    ) -> QWIndexerCoarseSpec {
        let numIndexed = max(1, layers.reduce(0) { $0 + ($1.hasIndexer ? 1 : 0) })
        return QWIndexerCoarseSpec(
            numIndexedLayers: numIndexed, indexHeads: max(1, effIdxHeads), indexDim: idxDim,
            usesPolarSidecars: mzfMode.usesPolarSidecars,
            usesNAXFlat: mzfUseNAX && (mzfMode.usesPolarSidecars || mzfMode == .exactNAX),
            usesZonoCone: usesZonoCone && !expandGroups && effIdxHeads > 16,
            probeClusters: probeClusters, candCap: candCap, slcMaxPoolsCap: 131_072,
            hardware: QWLSARooflineHardware(caps: hal.caps)
        )
    }

    internal var slcFlatScanMaxPools: Int {
        QWIndexerCoarseRoofline.slcFlatScanMaxPools(
            spec: coarseRooflineSpec(
                effIdxHeads: max(1, idxHeads), expandGroups: false, usesZonoCone: false,
                probeClusters: isDecoupledDSA ? Self.dsaEmeansProbeClusters : Self.emeansProbeClusters,
                candCap: isDecoupledDSA ? Self.dsaEmeansCandCap : Self.emeansCandCap
            )
        )
    }

    internal func encodeMZFCoarsePruneIfEligible(
        _ enc: any MTLComputeCommandEncoder, ls: LayerState, fullAttnLayer: Int,
        qFullSub: QWTensorValue, idxWSub: QWTensorValue, listSub: QWTensorValue, countSub: QWTensorValue,
        pos0: Int, batchRows: Int, totalRows: Int, windowBlocks: Int, effIdxHeads: Int, effQChannels: Int
    ) -> Bool {
        guard emeansCoarseEnabled, let coarsePipeline, let csr = ls.coarseCSR else { return false }
        let expandGroups = ls.hasKeyCompressor
        let budgetPools = expandGroups ? max(0, (topKPools >> poolShift) - 1) : topKPools
        let probe = expandGroups
            ? max(Self.dsaEmeansProbeClusters, budgetPools + 32)
            : (isDecoupledDSA ? Self.dsaEmeansProbeClusters : Self.emeansProbeClusters)
        let bg = QWCoarsePoolIndex.batchGeometry(
            pos0: pos0, units: batchRows, budgetBlocks: budgetPools,
            windowBlocks: windowBlocks, hasSink: false, writeCount: true,
            probeClusters: probe, poolShift: poolShift, expandGroups: expandGroups
        )
        guard bg.shouldPrune else { return false }
        let coarseSpec = coarseRooflineSpec(
            effIdxHeads: effIdxHeads, expandGroups: expandGroups,
            usesZonoCone: mzfUseNAX && mzfMode.usesZonoCone && !expandGroups,
            probeClusters: probe, candCap: coarsePipeline.scratch.candCap
        )
        guard QWIndexerCoarseRoofline.shouldUseCoarseEmeans(
            activePools: bg.middleEnd, spec: coarseSpec, rows: totalRows
        ) else { return false }
        coarsePipeline.ensureClustersUpToDate(
            enc, pooledKeys: ls.pooledKeys, csr: csr,
            layerIndex: fullAttnLayer, targetMacros: bg.numMacros,
            indexDim: idxDim, polarRmsByteOff: ls.pooledPolarRmsByteOff, postBarrier: true
        )
        var zonoQOpt: QWTensorValue? = nil
        var zonoWOpt: QWTensorValue? = nil
        if mzfUseNAX, mzfMode.usesZonoCone, !expandGroups, effIdxHeads > 16,
           (batchRows >= 4 || (effIdxHeads >= 64 && bg.numClusters >= 2048)),
           let prepPSO = mzfPipelines.zonoPrep {
            var zp = MZFZonoPrepParams(
                T: UInt32(batchRows), idxHeads: UInt32(effIdxHeads),
                idxDim: UInt32(idxDim), qChannels: UInt32(effQChannels),
                qFullStride: UInt32(effQChannels + effIdxHeads * idxDim)
            )
            enc.setComputePipelineState(prepPSO)
            qFullSub.bind(enc, index: 0)
            idxWSub.bind(enc, index: 1)
            mzfScratch.zonoQ.bind(enc, index: 2)
            mzfScratch.zonoW.bind(enc, index: 3)
            enc.setBytes(&zp, length: MemoryLayout<MZFZonoPrepParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: batchRows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
            zonoQOpt = mzfScratch.zonoQ
            zonoWOpt = mzfScratch.zonoW
        }
        var ePrm = QWCoarsePoolIndex.SelectParams(
            T: batchRows, pos0: pos0, indexDim: idxDim,
            budgetBlocks: budgetPools, windowBlocks: windowBlocks, hasSink: false,
            writeCount: true, listStride: listStride, rowStep: 1, maxRow: batchRows,
            clusterStride: coarsePipeline.scratch.clusterStride,
            probeClusters: probe,
            candCap: coarsePipeline.scratch.candCap, qChannels: effQChannels,
            idxHeads: effIdxHeads, poolShift: poolShift,
            polarRmsByteOff: ls.pooledPolarRmsByteOff,
            flags: expandGroups ? 0x20 : 0
        )
        coarsePipeline.encodeSelection(
            enc, query: qFullSub, idxWeights: idxWSub, pooledKeys: ls.pooledKeys,
            csr: csr, blockList: listSub, blockCount: countSub, params: &ePrm,
            batchUnits: batchRows, numClusters: bg.numClusters,
            middleEnd: bg.middleEnd, shouldPrune: true, postBarrier: true,
            zonoQ: zonoQOpt, zonoW: zonoWOpt
        )
        return true
    }

    internal func encodeMZFIndexerSelection(
        _ enc: any MTLComputeCommandEncoder,
        ls: LayerState,
        fullAttnLayer: Int,
        pos0: Int,
        rows: Int,
        windowBlocks: Int,
        effIdxHeads: Int,
        effQChannels: Int,
        qFullOverride: QWTensorValue? = nil,
        idxWeightsOverride: QWTensorValue? = nil
    ) -> Bool {
        guard mzfMode != .off,
              (effIdxHeads == 8 || effIdxHeads == 16 || effIdxHeads == 32 || effIdxHeads == 64),
              let selectPSO = psoIndexerSplit?.select else {
            return false
        }
        let tg128 = MTLSize(width: 128, height: 1, depth: 1)
        let tg256 = MTLSize(width: 256, height: 1, depth: 1)
        let selQFull = qFullOverride ?? mlaQFullScratch
        let selIdxW = idxWeightsOverride ?? idxWeightsScratch
        let effQFullStride = effQChannels + effIdxHeads * idxDim
        let expandFlag: UInt32 = ls.hasKeyCompressor ? 0x2000 : 0
        let packedIdxHeads = UInt32(effIdxHeads & 0xFF) | 0x1000 | expandFlag
            | (UInt32(poolShift & 0xF) << 8) | (UInt32(windowBlocks) << 16)
        var rmsOffU = UInt32(ls.pooledPolarRmsByteOff)
        var rowStart = isDecoupledDSA ? max(0, (topKPools + windowBlocks) - pos0) : 0

        while rowStart < rows {
            let batchRows = min(selectBatchRows, rows - rowStart)
            let qFullSub = selQFull.slice(
                byteOffset: rowStart * effQFullStride * 2,
                count: batchRows * effQFullStride, dtype: .f16
            )
            let idxWSub = selIdxW.slice(
                byteOffset: rowStart * effIdxHeads * 4,
                count: batchRows * effIdxHeads, dtype: .f32
            )
            let listSub = blockListScratch.slice(
                byteOffset: rowStart * listStride * 4,
                count: batchRows * listStride, dtype: .i32
            )
            let countSub = blockCountScratch.slice(byteOffset: rowStart * 4, count: batchRows, dtype: .i32)
            if encodeMZFCoarsePruneIfEligible(
                enc, ls: ls, fullAttnLayer: fullAttnLayer,
                qFullSub: qFullSub, idxWSub: idxWSub, listSub: listSub, countSub: countSub,
                pos0: pos0 + rowStart, batchRows: batchRows, totalRows: rows, windowBlocks: windowBlocks,
                effIdxHeads: effIdxHeads, effQChannels: effQChannels
            ) {
                rowStart += batchRows
                continue
            }
            let maxPools = (pos0 + rowStart + batchRows) >> poolShift
            let budgetPools = ls.hasKeyCompressor ? max(0, (topKPools >> poolShift) - 1) : topKPools
            let midPools = ls.hasKeyCompressor
                ? ((pos0 + rowStart + batchRows - 1) >> poolShift)
                : (maxPools - windowBlocks)
            if midPools > budgetPools {
                var idxP = IndexerParams(
                    T: UInt32(batchRows), pos0: UInt32(pos0 + rowStart),
                    qChannels: UInt32(effQChannels), idxHeads: packedIdxHeads,
                    idxDim: UInt32(idxDim), topKPools: UInt32(topKPools),
                    listStride: UInt32(listStride), scoreStride: UInt32(maxBlocks)
                )
                if mzfUseNAX,
                   mzfMode.usesZonoCone,
                   !ls.hasKeyCompressor,
                   effIdxHeads > 16,
                   rows >= 8,
                   midPools >= Self.mzfZonoPrefillMinMiddle,
                   let prepPSO = mzfPipelines.zonoPrep,
                   let zonoPSO = mzfPipelines.scoreZono8LM4 {
                    var zp = MZFZonoPrepParams(
                        T: UInt32(batchRows), idxHeads: UInt32(effIdxHeads),
                        idxDim: UInt32(idxDim), qChannels: UInt32(effQChannels),
                        qFullStride: UInt32(effQFullStride)
                    )
                    enc.setComputePipelineState(prepPSO)
                    qFullSub.bind(enc, index: 0)
                    idxWSub.bind(enc, index: 1)
                    mzfScratch.zonoQ.bind(enc, index: 2)
                    mzfScratch.zonoW.bind(enc, index: 3)
                    enc.setBytes(&zp, length: MemoryLayout<MZFZonoPrepParams>.stride, index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: batchRows, height: 1, depth: 1), threadsPerThreadgroup: tg128)
                    QWCoarsePoolIndex.barrierIfConcurrent(enc)

                    enc.setComputePipelineState(zonoPSO)
                    mzfScratch.zonoQ.bind(enc, index: 0)
                    mzfScratch.zonoW.bind(enc, index: 1)
                    ls.pooledKeys.bind(enc, index: 2)
                    scoreScratch.bind(enc, index: 3)
                    enc.setBytes(&rmsOffU, length: 4, index: 5)
                    enc.setBytes(&idxP, length: MemoryLayout<IndexerParams>.stride, index: 6)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (midPools + 63) / 64, height: (batchRows + 7) / 8, depth: 1),
                        threadsPerThreadgroup: tg128
                    )
                } else if effIdxHeads == 8, mzfMode.usesPolarSidecars, let zono8PSO = mzfPipelines.scoreZono8LM4 {
                    var idxP8 = idxP; idxP8.idxHeads |= 0x4000
                    enc.setComputePipelineState(zono8PSO)
                    qFullSub.bind(enc, index: 0); idxWSub.bind(enc, index: 1)
                    ls.pooledKeys.bind(enc, index: 2); scoreScratch.bind(enc, index: 3)
                    enc.setBytes(&rmsOffU, length: 4, index: 5)
                    enc.setBytes(&idxP8, length: MemoryLayout<IndexerParams>.stride, index: 6)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (midPools + 63) / 64, height: (batchRows + 7) / 8, depth: 1),
                        threadsPerThreadgroup: tg128
                    )
                } else if mzfMode.usesPolarSidecars, let lm4PSO = mzfPipelines.scoreExactLM4 {
                    enc.setComputePipelineState(lm4PSO)
                    qFullSub.bind(enc, index: 0)
                    idxWSub.bind(enc, index: 1)
                    ls.pooledKeys.bind(enc, index: 2)
                    scoreScratch.bind(enc, index: 3)
                    enc.setBytes(&rmsOffU, length: 4, index: 5)
                    enc.setBytes(&idxP, length: MemoryLayout<IndexerParams>.stride, index: 6)
                    if mzfUseNAX {
                        enc.dispatchThreadgroups(
                            MTLSize(width: (midPools + 63) / 64, height: (batchRows + 7) / 8, depth: 1),
                            threadsPerThreadgroup: tg128
                        )
                    } else {
                        enc.dispatchCheckedThreadgroups(
                            MTLSize(width: (midPools + 63) / 64, height: batchRows, depth: 1),
                            threadsPerThreadgroup: tg256,
                            pipeline: lm4PSO
                        )
                    }
                } else if let f16PSO = mzfPipelines.scoreExactF16 {
                    enc.setComputePipelineState(f16PSO)
                    qFullSub.bind(enc, index: 0)
                    idxWSub.bind(enc, index: 1)
                    ls.pooledKeys.bind(enc, index: 2)
                    scoreScratch.bind(enc, index: 3)
                    enc.setBytes(&idxP, length: MemoryLayout<IndexerParams>.stride, index: 6)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (midPools + 63) / 64, height: (batchRows + 7) / 8, depth: 1),
                        threadsPerThreadgroup: tg128
                    )
                } else {
                    return false
                }
                QWCoarsePoolIndex.barrierIfConcurrent(enc)
                let minRowMid = ls.hasKeyCompressor ? ((pos0 + rowStart) >> poolShift) : (((pos0 + rowStart + 1) >> poolShift) - windowBlocks)
                encodeFlatTopKSelect(enc, selectPSO: selectPSO, idxP: &idxP, listSub: listSub, countSub: countSub,
                                     batchRows: batchRows, minMidPools: minRowMid, budgetPools: budgetPools, alwaysBarrier: false)
                QWCoarsePoolIndex.barrierIfConcurrent(enc)
            } else if !isDecoupledDSA {
                var idxP = IndexerParams(
                    T: UInt32(batchRows), pos0: UInt32(pos0 + rowStart),
                    qChannels: UInt32(effQChannels), idxHeads: packedIdxHeads,
                    idxDim: UInt32(idxDim), topKPools: UInt32(topKPools),
                    listStride: UInt32(listStride), scoreStride: UInt32(maxBlocks)
                )
                enc.setComputePipelineState(selectPSO)
                scoreScratch.bind(enc, index: 3)
                listSub.bind(enc, index: 4)
                countSub.bind(enc, index: 5)
                enc.setBytes(&idxP, length: MemoryLayout<IndexerParams>.stride, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: batchRows, height: 1, depth: 1), threadsPerThreadgroup: tg256)
                QWCoarsePoolIndex.barrierIfConcurrent(enc)
            }
            rowStart += batchRows
        }
        return true
    }

    internal func encodeMZFBatchSlotIndexerSelect(
        _ enc: any MTLComputeCommandEncoder,
        qFullRow: QWTensorValue,
        idxWRow: QWTensorValue,
        ls: LayerState,
        listRow: QWTensorValue,
        countRow: QWTensorValue,
        midPools: Int,
        effIdxHeads: Int,
        idxP: inout IndexerParams
    ) -> Bool {
        guard mzfMode != .off,
              (effIdxHeads == 8 || effIdxHeads == 16 || effIdxHeads == 32 || effIdxHeads == 64),
              let selectPSO = psoIndexerSplit?.select else {
            return false
        }
        let tg128 = MTLSize(width: 128, height: 1, depth: 1)
        let tg256 = MTLSize(width: 256, height: 1, depth: 1)
        var rmsOffU = UInt32(ls.pooledPolarRmsByteOff)
        if effIdxHeads == 8, mzfMode.usesPolarSidecars, let zono8PSO = mzfPipelines.scoreZono8LM4 {
            var idxP8 = idxP; idxP8.idxHeads |= 0x4000
            enc.setComputePipelineState(zono8PSO)
            qFullRow.bind(enc, index: 0); idxWRow.bind(enc, index: 1)
            ls.pooledKeys.bind(enc, index: 2); scoreScratch.bind(enc, index: 3)
            enc.setBytes(&rmsOffU, length: 4, index: 5)
            enc.setBytes(&idxP8, length: MemoryLayout<IndexerParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: max(1, (midPools + 63) / 64), height: 1, depth: 1), threadsPerThreadgroup: tg128)
        } else if mzfMode.usesPolarSidecars, let lm4PSO = mzfPipelines.scoreExactLM4 {
            enc.setComputePipelineState(lm4PSO)
            qFullRow.bind(enc, index: 0)
            idxWRow.bind(enc, index: 1)
            ls.pooledKeys.bind(enc, index: 2)
            scoreScratch.bind(enc, index: 3)
            enc.setBytes(&rmsOffU, length: 4, index: 5)
            enc.setBytes(&idxP, length: MemoryLayout<IndexerParams>.stride, index: 6)
            if mzfUseNAX {
                enc.dispatchThreadgroups(
                    MTLSize(width: max(1, (midPools + 63) / 64), height: 1, depth: 1),
                    threadsPerThreadgroup: tg128
                )
            } else {
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: max(1, (midPools + 63) / 64), height: 1, depth: 1),
                    threadsPerThreadgroup: tg256,
                    pipeline: lm4PSO
                )
            }
        } else if let f16PSO = mzfPipelines.scoreExactF16 {
            enc.setComputePipelineState(f16PSO)
            qFullRow.bind(enc, index: 0)
            idxWRow.bind(enc, index: 1)
            ls.pooledKeys.bind(enc, index: 2)
            scoreScratch.bind(enc, index: 3)
            enc.setBytes(&idxP, length: MemoryLayout<IndexerParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: max(1, (midPools + 63) / 64), height: 1, depth: 1), threadsPerThreadgroup: tg128)
        } else {
            return false
        }
        enc.memoryBarrier(scope: .buffers)
        let budgetPools = ls.hasKeyCompressor ? max(0, (topKPools >> poolShift) - 1) : topKPools
        encodeFlatTopKSelect(enc, selectPSO: selectPSO, idxP: &idxP, listSub: listRow, countSub: countRow,
                             batchRows: 1, minMidPools: midPools, budgetPools: budgetPools, alwaysBarrier: true)
        enc.memoryBarrier(scope: .buffers)
        return true
    }

    internal func encodeMZFFMSA2Blend(
        _ enc: any MTLComputeCommandEncoder,
        ls: LayerState,
        mlaW: LayerWeights,
        activeBlockList: QWTensorValue,
        qAbs: QWTensorValue,
        qFull: QWTensorValue,
        nearML: QWTensorValue,
        uLat: QWTensorValue,
        pos0: Int,
        rows: Int,
        lsQHeads: Int,
        effTopK: Int,
        lsWin: Int,
        callQFullStride: Int
    ) {
        guard mzfMode.usesFMSA2,
              effTopK > 0,
              let mpState = ls.multipoleState,
              let pso = mzfPipelines.fmsaBlend else {
            return
        }
        let maxSeqLen = pos0 + rows
        guard maxSeqLen > effTopK + lsWin, (maxSeqLen >> 8) > 0, maxSeqLen > lsWin else { return }
        var prm = MZFFMSABlendParams(
            T: UInt32(rows),
            pos0: UInt32(pos0),
            qHeads: UInt32(lsQHeads),
            headDim: UInt32(nopeDim + ropeDim),
            topK: UInt32(effTopK),
            windowTokens: UInt32(lsWin),
            listStride: UInt32(listStride),
            ropeDim: UInt32(ropeDim),
            qRopeOffset: UInt32(lsQHeads * nopeDim),
            qFullStride: UInt32(callQFullStride),
            softmaxScale: effectiveSoftmaxScale(for: mlaW),
            nearMLStride: UInt32(lsQHeads)
        )
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        enc.setComputePipelineState(pso)
        qAbs.bind(enc, index: 0)
        qFull.bind(enc, index: 1)
        activeBlockList.bind(enc, index: 2)
        mpState.buffer.bind(enc, index: 3)
        nearML.bind(enc, index: 4)
        uLat.bind(enc, index: 5)
        enc.setBytes(&prm, length: MemoryLayout<MZFFMSABlendParams>.stride, index: 6)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: lsQHeads, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
            pipeline: pso
        )
    }
}
