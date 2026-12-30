// QWQSACacheState.swift — Layer-4 QSA attention K/V and index cache state with coarse LSA clusters.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWRope

/// Errors raised during QSA cache configuration and block selection.
public enum QWQSAError: Error, Equatable, CustomStringConvertible {
    case selectionLimitExceeded(positions: Int, limit: Int)
    case kvModeNotImplemented(String)
    case unsupportedGeometry(String)

    public var description: String {
        switch self {
        case .selectionLimitExceeded(let positions, let limit):
            return "QWQSAError selectionLimitExceeded: positions=\(positions) limit=\(limit)"
        case .kvModeNotImplemented(let mode):
            return "QWQSAError kvModeNotImplemented: \(mode)"
        case .unsupportedGeometry(let detail):
            return "QWQSAError unsupportedGeometry: \(detail)"
        }
    }
}

/// Geometry & RoPE contract required to allocate and partition a `QWQSACacheState`.
public protocol QWQSAMixerSpec: Sendable {
    var heads: Int { get }
    var kvHeads: Int { get }
    var headDim: Int { get }
    var indexHeads: Int { get }
    var indexHeadDim: Int { get }
    var rotaryDim: Int { get }
    var compress: Int { get }
    var blockTopK: Int { get }
    var bankRows: Int { get }
    var rope: QWRopeCPU { get }
}

/// KV storage mode for QSA full-attention layers (`f32`, `f16` default, `q8`, `q4`).
/// `indexK` and `pooled` always store `f16` (2 bytes/element).
public enum QWQSAKVStorageMode: String, Sendable {
    case f32
    case f16
    case q8
    case q4

    public static func resolve(_ requested: String?) throws -> QWQSAKVStorageMode {
        guard let raw = requested?.lowercased(), !raw.isEmpty, raw != "auto" else {
            return .f16
        }
        guard let mode = QWQSAKVStorageMode(rawValue: raw) else {
            throw QWQSAError.kvModeNotImplemented(requested ?? raw)
        }
        return mode
    }

    public var prepKernelName: String {
        switch self {
        case .f32: return "qwg_attn_prep_f32"
        case .f16: return "qwg_attn_prep_f16"
        case .q8:  return "qwg_attn_prep_q8"
        case .q4:  return "qwg_attn_prep_q4"
        }
    }

    public var sparseGatedKernelName: String {
        switch self {
        case .f32: return "qwg_attn_sparse_gated_f32"
        case .f16: return "qwg_attn_sparse_gated_f16"
        case .q8:  return "qwg_attn_sparse_gated_q8"
        case .q4:  return "qwg_attn_sparse_gated_q4"
        }
    }

    public var sparseGatedGQA3KernelName: String {
        switch self {
        case .f32: return "qwg_attn_sparse_gated_gqa3_f32"
        case .f16: return "qwg_attn_sparse_gated_gqa3_f16"
        case .q8:  return "qwg_attn_sparse_gated_gqa3_q8"
        case .q4:  return "qwg_attn_sparse_gated_gqa3_q4"
        }
    }

    public var sparseGatedNAXKernelName: String {
        switch self {
        case .f32: return "qwg_attn_sparse_gated_nax_f32"
        case .f16: return "qwg_attn_sparse_gated_nax_f16"
        case .q8:  return "qwg_attn_sparse_gated_nax_q8"
        case .q4:  return "qwg_attn_sparse_gated_nax_q4"
        }
    }

    public var sparseGatedNAXSplitKernelName: String {
        switch self {
        case .f32: return "qwg_attn_sparse_gated_nax_split_f32"
        case .f16: return "qwg_attn_sparse_gated_nax_split_f16"
        case .q8:  return "qwg_attn_sparse_gated_nax_split_q8"
        case .q4:  return "qwg_attn_sparse_gated_nax_split_q4"
        }
    }

    public var sparseGatedNAXUnionG2SplitKernelName: String {
        switch self {
        case .f32: return "qwg_attn_sparse_gated_nax_union_g2_split_f32"
        case .f16: return "qwg_attn_sparse_gated_nax_union_g2_split_f16"
        case .q8:  return "qwg_attn_sparse_gated_nax_union_g2_split_q8"
        case .q4:  return "qwg_attn_sparse_gated_nax_union_g2_split_q4"
        }
    }

    public static let qsaUnionMergeG2KernelName = "qwg_qsa_union_merge_g2"

    public var sparseGatedSplitKernelName: String {
        switch self {
        case .f32: return "qwg_attn_sparse_gated_split_f32"
        case .f16: return "qwg_attn_sparse_gated_split_f16"
        case .q8:  return "qwg_attn_sparse_gated_split_q8"
        case .q4:  return "qwg_attn_sparse_gated_split_q4"
        }
    }

    public var sparseGatedMMAKernelName: String {
        switch self {
        case .f32: return "qwg_attn_sparse_gated_mma_f32"
        case .f16: return "qwg_attn_sparse_gated_mma_f16"
        case .q8:  return "qwg_attn_sparse_gated_mma_q8"
        case .q4:  return "qwg_attn_sparse_gated_mma_q4"
        }
    }

    public var sparseGatedMMASplitKernelName: String {
        switch self {
        case .f32: return "qwg_attn_sparse_gated_mma_split_f32"
        case .f16: return "qwg_attn_sparse_gated_mma_split_f16"
        case .q8:  return "qwg_attn_sparse_gated_mma_split_q8"
        case .q4:  return "qwg_attn_sparse_gated_mma_split_q4"
        }
    }

    public static let sparseGatedNAXCombineKernelName = "qwg_attn_sparse_gated_nax_combine"

    /// Bytes per token across 12 trunk + 1 MTP QSA layers (K + V + meta + indexK + pooled/4) plus shared RoPE.
    public var perTokenBytes: Int {
        switch self {
        case .f32: return 65_536
        case .f16: return 31_296
        case .q8:  return 18_096
        case .q4:  return 11_752
        }
    }

    /// Config-sourced bytes per token for QSA + KV caches across all full-attention & MTP layers.
    public func perTokenBytes(descriptor d: QWModelDescriptor, mzfMode: QWMZFMode = .off) -> Int {
        let qsaBase = max(1, d.numLayers - d.linearAttentionLayers.count)
        let qsaLayers = qsaBase + max(1, d.mtpLayers)
        let kvPerLayer: Int = switch self {
        case .f32: 2 * d.kvHeads * d.headDim * 4
        case .f16: 2 * d.kvHeads * d.headDim * 2
        case .q8:  2 * d.kvHeads * d.headDim + 2 * d.kvHeads * 2
        case .q4:  d.kvHeads * d.headDim + 2 * d.kvHeads * max(1, (d.headDim + 127) / 128) * 4
        }
        let idxDim = d.indexerHeadDim ?? 0
        let compress = max(1, d.indexerCompressRatio ?? 4)
        let idxPerLayer: Int
        if idxDim > 0 && mzfMode.usesPolarSidecars && (idxDim == 128 || idxDim == 256) && compress == 4 {
            let polarPoolPerTok = ((idxDim / 2 + 2) + compress - 1) / compress
            let fmsaPerTok = mzfMode.usesFMSA2 ? ((d.kvHeads * QWQSACacheState.mzfHeadMultipoleBytes + 255) / 256) : 0
            idxPerLayer = polarPoolPerTok + fmsaPerTok
        } else {
            idxPerLayer = idxDim > 0 ? (idxDim * 2 + (idxDim * 2) / compress) : 0
        }
        return qsaLayers * (kvPerLayer + idxPerLayer) + d.rotaryDims * 8
    }
}

public typealias FNKVStorageMode = QWQSAKVStorageMode

/// Per-layer decode state of one QSA full-attention layer: K/V cache (`f32`/`f16`/`q8`/`q4`)
/// and QSA index caches (`f16` raw index keys per token, `f16` pooled block keys per block).
public final class QWQSACacheState: @unchecked Sendable {
    public struct QSAEmeansPipelines: @unchecked Sendable {
        public let coarse: QWCoarsePoolIndex.Pipelines
        public let scoreCoarse: any MTLComputePipelineState
        public let scoreCoarseTiled: any MTLComputePipelineState
        public let scoreCoarseFP32Tiled: any MTLComputePipelineState
        public let scoreCands: any MTLComputePipelineState
        public let flatFallback: any MTLComputePipelineState
        public let scoreCoarseNAX: (any MTLComputePipelineState)?
        public let scoreCandsNAX: (any MTLComputePipelineState)?

        public init(hal: QWHal, indexHeadDim: Int) throws {
            let idxH = hal.geometry.indexerHeads > 0 ? hal.geometry.indexerHeads : 4
            let useNAX = hal.caps.isMetal4TensorCapable
                && (indexHeadDim == 128 || indexHeadDim == 256)
                && (idxH == 4 || idxH % 16 == 0)
                && ProcessInfo.processInfo.environment["QW_FN_QSA_NAX"] != "0"
            self.coarse = try QWCoarsePoolIndex.Pipelines(hal: hal)
            self.scoreCoarse = try hal.pipeline("qwg_emeans_qsa_score_coarse")
            self.scoreCoarseTiled = try hal.pipeline("qwg_emeans_qsa_score_coarse_tiled")
            self.scoreCoarseFP32Tiled = try hal.pipeline("qwg_emeans_qsa_score_coarse_fp32_tiled")
            self.scoreCands = try hal.pipeline("qwg_emeans_qsa_score_cands")
            self.flatFallback = try hal.pipeline("qwg_emeans_qsa_flat_fallback")
            self.scoreCoarseNAX = useNAX ? try hal.pipeline("qwg_emeans_qsa_score_coarse_nax") : nil
            self.scoreCandsNAX = useNAX ? try hal.pipeline("qwg_emeans_qsa_score_cands_nax") : nil
        }
    }

    public struct LSAClusterState: Sendable {
        public final class WatermarkBox: @unchecked Sendable {
            public var clusteredUnits: Int
            public init(_ clusteredUnits: Int = 0) { self.clusteredUnits = clusteredUnits }
        }

        public let centroids: QWTensorValue
        public let bucketMembers: QWTensorValue
        public let bucketSizes: QWTensorValue
        public let emeansScratch: QWCoarsePoolIndex.Scratch?
        public let emeansPipelines: QSAEmeansPipelines?
        public let maxUnits: Int
        public let watermarkBox: WatermarkBox
        public var isEmeans: Bool { emeansScratch != nil }

        public var clusteredUnits: Int {
            get { watermarkBox.clusteredUnits }
            nonmutating set { watermarkBox.clusteredUnits = max(0, newValue) }
        }

        public func clampWatermark(pos0: Int) {
            let unitTok = isEmeans ? QWCoarsePoolIndex.macroChunkTokens : 512
            let curUnit = max(0, pos0) / unitTok
            if curUnit < watermarkBox.clusteredUnits {
                watermarkBox.clusteredUnits = curUnit
            }
        }

        public func resetWatermark() {
            watermarkBox.clusteredUnits = 0
        }

        public init(centroids: QWTensorValue,
                    bucketMembers: QWTensorValue,
                    bucketSizes: QWTensorValue,
                    emeansScratch: QWCoarsePoolIndex.Scratch? = nil,
                    emeansPipelines: QSAEmeansPipelines? = nil,
                    maxUnits: Int = 0,
                    watermarkBox: WatermarkBox = WatermarkBox()) {
            self.centroids = centroids
            self.bucketMembers = bucketMembers
            self.bucketSizes = bucketSizes
            self.emeansScratch = emeansScratch
            self.emeansPipelines = emeansPipelines
            self.maxUnits = maxUnits
            self.watermarkBox = watermarkBox
        }
    }

    public static let defaultMaxSplits = 32
    public let fullCapacity: Int, hidden: Int, rows: Int
    public let maxSplits: Int
    public let hasIndexCache: Bool
    public let indexHeadDim: Int
    public let mzfMode: QWMZFMode
    public private(set) var capacity: Int
    public private(set) var indexKRingCap: Int
    public private(set) var indexKRingMask: UInt32
    public private(set) var pooledPolarRmsByteOff: Int
    public let multipoleState: MultipoleState?
    public let kvMode: QWQSAKVStorageMode
    public var lsaClusters: LSAClusterState? {
        didSet {
            if !isPartitioned { fullLSAClusters = lsaClusters }
        }
    }
    internal var fullLSAClusters: LSAClusterState?
    internal var isPartitioned: Bool = false
    public private(set) var k: QWTensorValue, v: QWTensorValue
    public private(set) var kMeta: QWTensorValue, vMeta: QWTensorValue
    public private(set) var indexK: QWTensorValue
    public private(set) var pooled: QWTensorValue
    internal let fullK: QWTensorValue, fullV: QWTensorValue
    internal let fullKMeta: QWTensorValue, fullVMeta: QWTensorValue
    internal let fullIndexK: QWTensorValue, fullPooled: QWTensorValue
    public let cos: QWTensorValue, sin: QWTensorValue
    public let bcos: QWTensorValue, bsin: QWTensorValue
    public let rot32: QWTensorValue
    public let src: QWTensorValue
    public let q: QWTensorValue, gateF: QWTensorValue
    public let idxQ: QWTensorValue
    public let list: QWTensorValue
    public let qsaScores: QWTensorValue
    public let qsaTopKPartScores: QWTensorValue
    public let qsaTopKPartIdx: QWTensorValue
    public let attnOut: QWTensorValue
    public let splitPartO: QWTensorValue
    public let splitPartML: QWTensorValue
    public let qsaUnionPacked: QWTensorValue?
    public let qsaUnionCnt: QWTensorValue?

    public init(arena: QWArena, mixer a: any QWQSAMixerSpec, hidden: Int, capacity: Int,
                kvMode: QWQSAKVStorageMode = .f16,
                mzfMode requestedMZF: QWMZFMode = .off,
                sharedRope: (cos: QWTensorValue, sin: QWTensorValue, bcos: QWTensorValue, bsin: QWTensorValue)? = nil,
                sharedQSAScores: QWTensorValue? = nil) throws {
        precondition(capacity % a.compress == 0, "capacity must be a multiple of the compress block")
        self.fullCapacity = capacity
        self.capacity = capacity
        self.hidden = hidden
        self.rows = 1
        self.maxSplits = Self.defaultMaxSplits
        let hasIdx = a.indexHeads > 0 && a.indexHeadDim > 0
        self.hasIndexCache = hasIdx
        self.indexHeadDim = hasIdx ? a.indexHeadDim : 0
        let mzfOK = Self.supportsMZF(
            hasIndexCache: hasIdx, indexHeadDim: a.indexHeadDim, compress: a.compress,
            headDim: a.headDim, bankRows: a.bankRows,
            isMetal4TensorCapable: arena.hal.caps.isMetal4TensorCapable,
            supportsSimdgroupMMA: arena.hal.caps.supportsSimdgroupMMA
        )
        let resolvedMZF = Self.resolveMZFMode(
            supported: mzfOK, explicit: requestedMZF,
            isMetal4TensorCapable: arena.hal.caps.isMetal4TensorCapable
        )
        self.mzfMode = resolvedMZF
        self.kvMode = kvMode
        let act = arena.activationsRegion()
        let kvAlloc = arena.regionSizes.kv > 0 ? arena.kvRegion() : act
        let kvVAlloc = arena.regionSizes.kv > 0 ? (arena.kvVSub ?? kvAlloc) : act
        let blocks = capacity / a.compress
        func f32(_ n: Int) throws -> QWTensorValue { try act.allocate(QWTensorShape([max(1, n)], .f32)) }
        func f16(_ n: Int) throws -> QWTensorValue { try act.allocate(QWTensorShape([max(1, n)], .f16)) }
        func kvF32(_ sub: QWSubAllocator, _ n: Int) throws -> QWTensorValue {
            try sub.allocate(QWTensorShape([max(1, n)], .f32))
        }
        func kvF16(_ sub: QWSubAllocator, _ n: Int) throws -> QWTensorValue {
            try sub.allocate(QWTensorShape([max(1, n)], .f16))
        }
        let kvElems = capacity * a.kvHeads * a.headDim
        switch kvMode {
        case .f32:
            k = try kvF32(kvAlloc, kvElems)
            v = try kvF32(kvVAlloc, kvElems)
            kMeta = try kvF16(kvAlloc, 1)
            vMeta = kMeta
        case .f16:
            k = try kvF16(kvAlloc, kvElems)
            v = try kvF16(kvVAlloc, kvElems)
            kMeta = try kvF16(kvAlloc, 1)
            vMeta = kMeta
        case .q8:
            k = try kvF16(kvAlloc, kvElems / 2)
            v = try kvF16(kvVAlloc, kvElems / 2)
            kMeta = try kvF16(kvAlloc, capacity * a.kvHeads)
            vMeta = try kvF16(kvVAlloc, capacity * a.kvHeads)
        case .q4:
            k = try kvF16(kvAlloc, kvElems / 4)
            v = try kvF16(kvVAlloc, kvElems / 4)
            kMeta = try kvF16(kvAlloc, capacity * a.kvHeads * 4)
            vMeta = try kvF16(kvVAlloc, capacity * a.kvHeads * 4)
        }
        let usePolar = hasIdx && resolvedMZF.usesPolarSidecars
        if usePolar && capacity > Self.mzfMaxRingRows {
            self.indexKRingCap = Self.mzfMaxRingRows
            self.indexKRingMask = UInt32(Self.mzfMaxRingRows - 1)
        } else {
            self.indexKRingCap = capacity
            self.indexKRingMask = 0xFFFF_FFFF
        }
        let idxRowsToAlloc = hasIdx ? (usePolar ? min(capacity, Self.mzfMaxRingRows) : capacity) : 0
        let idxCacheElems = hasIdx ? idxRowsToAlloc * a.indexHeadDim : 1
        let poolCacheElems: Int
        if usePolar {
            let singleLayout = Self.polarPooledLayout(blocks: blocks, indexHeadDim: a.indexHeadDim)
            self.pooledPolarRmsByteOff = singleLayout.rmsByteOff
            poolCacheElems = Self.polarFullPooledAllocationBytes(fullBlocks: blocks, indexHeadDim: a.indexHeadDim) / 2
        } else {
            self.pooledPolarRmsByteOff = 0
            poolCacheElems = hasIdx ? blocks * a.indexHeadDim : 1
        }
        indexK = try (usePolar && capacity > Self.mzfMaxRingRows ? act : kvAlloc).allocate(
            QWTensorShape([max(1, idxCacheElems)], .f16))
        pooled = try kvF16(kvVAlloc, poolCacheElems)
        if usePolar && resolvedMZF.usesFMSA2 {
            let maxPages = max(1, (capacity + 255) / 256)
            let mpBytes = maxPages * max(1, a.kvHeads) * Self.mzfHeadMultipoleBytes
            let mpBuf = try kvF16(kvAlloc, mpBytes / 2)
            self.multipoleState = MultipoleState(fullBuffer: mpBuf, fullMaxPages: maxPages, kvHeads: a.kvHeads)
        } else {
            self.multipoleState = nil
        }
        fullK = k; fullV = v; fullKMeta = kMeta; fullVMeta = vMeta
        fullIndexK = indexK; fullPooled = pooled
        if let sr = sharedRope {
            cos = sr.cos; sin = sr.sin; bcos = sr.bcos; bsin = sr.bsin
        } else {
            let cosT = try f32(capacity * a.rotaryDim)
            let sinT = try f32(capacity * a.rotaryDim)
            let needBlockRope = hasIdx && !usePolar
            let bcosT = try f32(needBlockRope ? blocks * a.rotaryDim : 1)
            let bsinT = try f32(needBlockRope ? blocks * a.rotaryDim : 1)
            withExtendedLifetime(arena) {
                a.rope.writeTables(
                    count: capacity, stride: 1,
                    cosDst: arena.cpuPointer(of: cosT).assumingMemoryBound(to: Float.self),
                    sinDst: arena.cpuPointer(of: sinT).assumingMemoryBound(to: Float.self)
                )
                if needBlockRope {
                    a.rope.writeTables(
                        count: blocks, stride: a.compress,
                        cosDst: arena.cpuPointer(of: bcosT).assumingMemoryBound(to: Float.self),
                        sinDst: arena.cpuPointer(of: bsinT).assumingMemoryBound(to: Float.self)
                    )
                }
            }
            cos = cosT; sin = sinT; bcos = bcosT; bsin = bsinT
        }
        rot32 = try f32(hidden)
        src = try f32(a.bankRows)
        q = try f32(a.heads * a.headDim)
        gateF = try f32(a.heads * a.headDim)
        idxQ = try f32(hasIdx ? a.indexHeads * a.indexHeadDim : 1)
        let listCount = hasIdx ? max(1, a.blockTopK) : 1
        list = try act.allocate(QWTensorShape([listCount], .i32))
        if hasIdx && a.blockTopK > 0 {
            arena.write(list, from: (0..<a.blockTopK).map(Int32.init))
        }
        if let sq = sharedQSAScores {
            qsaScores = sq
        } else {
            qsaScores = try act.allocate(QWTensorShape([hasIdx ? max(1, blocks) : 1], .i32))
        }
        qsaTopKPartScores = try act.allocate(QWTensorShape([hasIdx ? 4096 : 1], .i32))
        qsaTopKPartIdx = try act.allocate(QWTensorShape([hasIdx ? 4096 : 1], .i32))
        attnOut = try f32(a.heads * a.headDim)
        splitPartO = try act.allocate(QWTensorShape([1, a.heads, maxSplits, a.headDim], .f32))
        splitPartML = try act.allocate(QWTensorShape([1, a.heads, maxSplits, 2], .f32))
        qsaUnionPacked = nil
        qsaUnionCnt = nil
    }

    /// Row-tiled state for a verify pass of `rows` tokens sharing `base`'s K/V and index caches.
    public init(sharingCachesOf base: QWQSACacheState, arena: QWArena, mixer a: any QWQSAMixerSpec, rows: Int,
                sharedQSAScores: QWTensorValue? = nil) throws {
        precondition(rows >= 1, "rows must be >= 1")
        self.fullCapacity = base.fullCapacity
        self.capacity = base.capacity
        self.hidden = base.hidden
        self.rows = rows
        self.maxSplits = Self.defaultMaxSplits
        self.hasIndexCache = base.hasIndexCache
        self.indexHeadDim = base.indexHeadDim
        self.mzfMode = base.mzfMode
        self.indexKRingCap = base.indexKRingCap
        self.indexKRingMask = base.indexKRingMask
        self.pooledPolarRmsByteOff = base.pooledPolarRmsByteOff
        self.multipoleState = base.multipoleState
        self.kvMode = base.kvMode
        self.fullLSAClusters = base.fullLSAClusters ?? base.lsaClusters
        self.lsaClusters = base.lsaClusters
        k = base.k; v = base.v; kMeta = base.kMeta; vMeta = base.vMeta
        indexK = base.indexK; pooled = base.pooled
        fullK = base.fullK; fullV = base.fullV; fullKMeta = base.fullKMeta; fullVMeta = base.fullVMeta
        fullIndexK = base.fullIndexK; fullPooled = base.fullPooled
        cos = base.cos; sin = base.sin; bcos = base.bcos; bsin = base.bsin
        let act = arena.activationsRegion()
        let blocks = base.fullCapacity / a.compress
        func f32(_ n: Int) throws -> QWTensorValue { try act.allocate(QWTensorShape([max(1, n)], .f32)) }
        rot32 = try f32(rows * base.hidden)
        src = try f32(rows * a.bankRows)
        q = try f32(rows * a.heads * a.headDim)
        gateF = try f32(rows * a.heads * a.headDim)
        idxQ = try f32(hasIndexCache ? rows * a.indexHeads * a.indexHeadDim : 1)
        let listCount = hasIndexCache ? max(1, rows * a.blockTopK) : 1
        list = try act.allocate(QWTensorShape([listCount], .i32))
        if hasIndexCache && a.blockTopK > 0 {
            arena.write(list, from: (0..<rows).flatMap { _ in (0..<a.blockTopK).map(Int32.init) })
        }
        if let sq = sharedQSAScores {
            qsaScores = sq
        } else {
            qsaScores = try act.allocate(QWTensorShape([hasIndexCache ? max(1, rows * blocks) : 1], .i32))
        }
        let splitRows = min(rows, 8)
        qsaTopKPartScores = try act.allocate(QWTensorShape([hasIndexCache ? splitRows * 4096 : 1], .i32))
        qsaTopKPartIdx = try act.allocate(QWTensorShape([hasIndexCache ? splitRows * 4096 : 1], .i32))
        attnOut = try f32(rows * a.heads * a.headDim)
        splitPartO = try act.allocate(QWTensorShape([splitRows, a.heads, maxSplits, a.headDim], .f32))
        splitPartML = try act.allocate(QWTensorShape([splitRows, a.heads, maxSplits, 2], .f32))
        if hasIndexCache && rows >= 2 {
            let maxPairs = (splitRows + 1) / 2
            qsaUnionPacked = try act.allocate(QWTensorShape([maxPairs, 1026], .i32))
            qsaUnionCnt = try act.allocate(QWTensorShape([maxPairs], .i32))
        } else {
            qsaUnionPacked = nil
            qsaUnionCnt = nil
        }
    }

    /// Selects a contiguous KV/indexK/pooled partition `slot` out of `totalSlots`, or restores full capacity when `totalSlots <= 1`.
    public func selectPartition(
        slot: Int,
        totalSlots: Int,
        mixer a: any QWQSAMixerSpec,
        preservePolarBuffers: Bool = false
    ) {
        let usePolar = hasIndexCache && mzfMode.usesPolarSidecars
        if totalSlots <= 1 {
            let wasPartitioned = isPartitioned
            isPartitioned = false
            capacity = fullCapacity
            k = fullK; v = fullV; kMeta = fullKMeta; vMeta = fullVMeta
            indexK = fullIndexK; pooled = fullPooled
            if usePolar && fullCapacity > Self.mzfMaxRingRows {
                indexKRingCap = Self.mzfMaxRingRows
                indexKRingMask = UInt32(Self.mzfMaxRingRows - 1)
            } else {
                indexKRingCap = fullCapacity
                indexKRingMask = 0xFFFF_FFFF
            }
            pooledPolarRmsByteOff = usePolar ? Self.polarPooledLayout(blocks: fullCapacity / a.compress, indexHeadDim: a.indexHeadDim).rmsByteOff : 0
            if wasPartitioned && usePolar && !preservePolarBuffers {
                multipoleState?.resetAllSlots()
                let idxPtr = fullIndexK.region.pointer.advanced(by: fullIndexK.offset)
                let poolPtr = fullPooled.region.pointer.advanced(by: fullPooled.offset)
                withExtendedLifetime((fullIndexK.region.buffer, fullPooled.region.buffer)) {
                    memset(idxPtr, 0, fullIndexK.bytes)
                    memset(poolPtr, 0, fullPooled.bytes)
                }
            }
            multipoleState?.selectFull()
            lsaClusters = fullLSAClusters
            if wasPartitioned, let cs = fullLSAClusters {
                cs.resetWatermark()
                memset(cs.bucketSizes.region.pointer.advanced(by: cs.bucketSizes.offset), 0, cs.bucketSizes.bytes)
                memset(cs.bucketMembers.region.pointer.advanced(by: cs.bucketMembers.offset), 0, cs.bucketMembers.bytes)
            }
            return
        }
        if !isPartitioned {
            fullLSAClusters = lsaClusters
        }
        isPartitioned = true
        lsaClusters = nil
        let slotCap = max(a.compress, ((fullCapacity / totalSlots) / a.compress) * a.compress)
        let pos0 = slot * slotCap
        capacity = fullCapacity
        k = fullK; v = fullV; kMeta = fullKMeta; vMeta = fullVMeta
        let kvSlice = kvViews(pos: pos0, count: slotCap, kvHeads: a.kvHeads, headDim: a.headDim)
        capacity = slotCap
        k = kvSlice.k; v = kvSlice.v; kMeta = kvSlice.kMeta; vMeta = kvSlice.vMeta
        if hasIndexCache {
            if usePolar && fullCapacity > Self.mzfMaxRingRows {
                let slotRing = Self.mzfMaxRingRows / Self.mzfMaxPartitionSlots // 4096 power-of-two
                let safeSlot = max(0, min(Self.mzfMaxPartitionSlots - 1, slot))
                indexKRingCap = slotRing
                indexKRingMask = UInt32(slotRing - 1)
                indexK = fullIndexK.slice(
                    byteOffset: safeSlot * slotRing * a.indexHeadDim * 2,
                    count: slotRing * a.indexHeadDim,
                    dtype: .f16
                )
            } else {
                indexKRingCap = slotCap
                indexKRingMask = 0xFFFF_FFFF
                indexK = fullIndexK.slice(byteOffset: pos0 * a.indexHeadDim * 2, count: slotCap * a.indexHeadDim, dtype: .f16)
            }
            let block0 = pos0 / a.compress
            let blocks = slotCap / a.compress
            if usePolar {
                let slotLayout = Self.polarPooledLayout(blocks: blocks, indexHeadDim: a.indexHeadDim)
                let safeSlot = max(0, min(Self.mzfMaxPartitionSlots - 1, slot))
                pooledPolarRmsByteOff = slotLayout.rmsByteOff
                pooled = fullPooled.slice(
                    byteOffset: safeSlot * slotLayout.totalBytes,
                    count: slotLayout.totalBytes / 2,
                    dtype: .f16
                )
            } else {
                pooledPolarRmsByteOff = 0
                pooled = fullPooled.slice(byteOffset: block0 * a.indexHeadDim * 2, count: blocks * a.indexHeadDim, dtype: .f16)
            }
        }
        if let mp = multipoleState {
            let slotPages = max(1, slotCap / 256)
            mp.selectSlot(slot: slot, page0: slot * slotPages, pages: slotPages)
        }
    }

    /// Mirrors partition view slices and ring masks from `other` onto a companion verify state without mutating buffer bytes.
    public func syncPartitionViews(from other: QWQSACacheState) {
        isPartitioned = other.isPartitioned
        capacity = other.capacity
        k = other.k; v = other.v; kMeta = other.kMeta; vMeta = other.vMeta
        indexK = other.indexK; pooled = other.pooled
        indexKRingCap = other.indexKRingCap
        indexKRingMask = other.indexKRingMask
        pooledPolarRmsByteOff = other.pooledPolarRmsByteOff
        lsaClusters = other.lsaClusters
    }

    /// Slices K, V, kMeta, and vMeta at `pos` for `count` rows.
    public func kvViews(pos: Int, count: Int, kvHeads: Int, headDim: Int)
        -> (k: QWTensorValue, v: QWTensorValue, kMeta: QWTensorValue, vMeta: QWTensorValue) {
        let segs = count * kvHeads
        let seg0 = pos * kvHeads
        switch kvMode {
        case .f32:
            return (k.slice(byteOffset: seg0 * headDim * 4, count: segs * headDim, dtype: .f32),
                    v.slice(byteOffset: seg0 * headDim * 4, count: segs * headDim, dtype: .f32),
                    kMeta, vMeta)
        case .f16:
            return (k.slice(byteOffset: seg0 * headDim * 2, count: segs * headDim, dtype: .f16),
                    v.slice(byteOffset: seg0 * headDim * 2, count: segs * headDim, dtype: .f16),
                    kMeta, vMeta)
        case .q8:
            return (k.slice(byteOffset: seg0 * headDim, count: segs * (headDim / 2), dtype: .f16),
                    v.slice(byteOffset: seg0 * headDim, count: segs * (headDim / 2), dtype: .f16),
                    kMeta.slice(byteOffset: seg0 * 2, count: segs, dtype: .f16),
                    vMeta.slice(byteOffset: seg0 * 2, count: segs, dtype: .f16))
        case .q4:
            return (k.slice(byteOffset: seg0 * (headDim / 2), count: segs * (headDim / 4), dtype: .f16),
                    v.slice(byteOffset: seg0 * (headDim / 2), count: segs * (headDim / 4), dtype: .f16),
                    kMeta.slice(byteOffset: seg0 * 8, count: segs * 4, dtype: .f16),
                    vMeta.slice(byteOffset: seg0 * 8, count: segs * 4, dtype: .f16))
        }
    }

    public static func allocateLSAClusters(
        hal: QWHal,
        kvCap: Int,
        indexHeadDim: Int,
        states: [(QWQSACacheState, QWQSACacheState?)],
        clusterBlock: Int = QWLSAConfig.emeansClusterBlock,
        maxBatchRows: Int = 32
    ) throws -> QWMRegion {
        let useEmeans = (clusterBlock >= QWLSAConfig.emeansClusterBlock)
        let maxUnits = useEmeans
            ? QWCoarsePoolIndex.maxMacros(forMaxContext: kvCap)
            : max(1, (kvCap + 511) / 512)
        let maxBuckets = maxUnits * 64
        var cursor = 0
        func align256(_ x: Int) -> Int { (x + 255) & ~255 }
        func reserve(_ bytes: Int) -> Int {
            let off = cursor
            cursor = align256(cursor + max(256, bytes))
            return off
        }
        var offsets: [(Int, Int, Int)] = []
        for _ in 0..<states.count {
            let cOff = reserve(maxBuckets * indexHeadDim * 2)
            let mOff = reserve(useEmeans ? maxUnits * 2048 : maxBuckets * 4)
            let sOff = reserve(useEmeans ? maxBuckets * 4 : maxBuckets)
            offsets.append((cOff, mOff, sOff))
        }
        let blockTopK = max(1, hal.geometry.indexerBudget / max(1, hal.geometry.indexerCompressRatio))
        let qsaProbe = max(544, blockTopK + 32)
        let candCap = max(
            QWCoarsePoolIndex.defaultCandidateCap,
            qsaProbe * QWCoarsePoolIndex.maxClusterCapacity + QWCoarsePoolIndex.macroChunkPools
        )
        let scSizes = QWCoarsePoolIndex.scratchByteSizes(
            maxBatchRows: maxBatchRows, maxClusters: maxBuckets, candCap: candCap)
        let scOff = useEmeans ? reserve(scSizes.cScore) : 0
        let shOff = useEmeans ? reserve(scSizes.uHist) : 0
        let ssOff = useEmeans ? reserve(scSizes.candState) : 0
        let spOff = useEmeans ? reserve(scSizes.candPools) : 0
        let suOff = useEmeans ? reserve(scSizes.candU) : 0
        let totalBytes = max(4096, cursor)
        guard let buf = hal.device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "fn-lsa-clusters", asked: totalBytes, free: 0)
        }
        buf.label = "fn-lsa-clusters"
        memset(buf.contents(), 0, totalBytes)
        let reg = QWMRegion(buffer: buf, base: 0, length: totalBytes)
        let sharedScratch: QWCoarsePoolIndex.Scratch? = useEmeans ? QWCoarsePoolIndex.Scratch(
            cScore: QWTensorValue(region: reg, offset: scOff, shape: QWTensorShape([maxBatchRows, maxBuckets], .i32)),
            uHist: QWTensorValue(region: reg, offset: shOff, shape: QWTensorShape([maxBatchRows, 512], .i32)),
            candState: QWTensorValue(region: reg, offset: ssOff, shape: QWTensorShape([maxBatchRows * 2], .i32)),
            candPools: QWTensorValue(region: reg, offset: spOff, shape: QWTensorShape([maxBatchRows, candCap], .i32)),
            candU: QWTensorValue(region: reg, offset: suOff, shape: QWTensorShape([maxBatchRows, candCap], .i32)),
            maxBatchRows: maxBatchRows,
            clusterStride: maxBuckets,
            candCap: candCap
        ) : nil
        let sharedPipelines = useEmeans ? try QSAEmeansPipelines(hal: hal, indexHeadDim: indexHeadDim) : nil
        for (i, (st, vSt)) in states.enumerated() {
            let (cOff, mOff, sOff) = offsets[i]
            let cs = LSAClusterState(
                centroids: QWTensorValue(region: reg, offset: cOff, shape: QWTensorShape([maxBuckets * indexHeadDim], .f16)),
                bucketMembers: QWTensorValue(region: reg, offset: mOff,
                                             shape: QWTensorShape([useEmeans ? maxUnits * 512 : maxBuckets], .i32)),
                bucketSizes: QWTensorValue(region: reg, offset: sOff,
                                           shape: QWTensorShape([useEmeans ? maxBuckets : max(1, maxBuckets / 4)], .i32)),
                emeansScratch: sharedScratch,
                emeansPipelines: sharedPipelines,
                maxUnits: maxUnits
            )
            st.lsaClusters = cs
            vSt?.lsaClusters = cs
        }
        return reg
    }
}

/// Transitional Wave 3A alias while `QWFlashNext` migrates to `QWAttn`.
public typealias FNGPUAttnDecodeState = QWQSACacheState
