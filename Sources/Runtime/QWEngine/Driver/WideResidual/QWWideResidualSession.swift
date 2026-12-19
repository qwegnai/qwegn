// QWWideResidualSession.swift — Preallocated KV/GDP/indexer state and zero-alloc workspace for WideResidual.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWKV
import QWMTP

struct WRKVPool: @unchecked Sendable {
    static let pageSize = 256
    let kPool: any MTLBuffer
    let vPool: any MTLBuffer
    let idxKPool: any MTLBuffer
    let kvPageBytes: Int
    let idxPageBytes: Int
}

struct WRSlotState: @unchecked Sendable {
    let slotIndex: Int
    let capacity: Int
    let pageCount: Int
    let pageTableBuf: any MTLBuffer
    let gdpStates: [any MTLBuffer]
    let convStates: [any MTLBuffer]
    let smqaPools: [WRKVPool]
    let mtpPool: WRKVPool?
    let stepGdpSnapBuf: (any MTLBuffer)?
    let stepConvSnapBuf: (any MTLBuffer)?
    let gdpStateBytesPerLayer: Int
    let convStateBytesPerLayer: Int
    let maxVerifySnapSteps: Int
    let residentStateBytes: Int
    let allBuffers: [any MTLBuffer]

    func resetRecurrentStates() {
        for buf in gdpStates { memset(buf.contents(), 0, buf.length) }
        for buf in convStates { memset(buf.contents(), 0, buf.length) }
    }
}

final class QWWideResidualSession: @unchecked Sendable {
    static let maxPrefillChunk = 512
    static let maxVerifySteps = 8
    static let maxSplitAttnRows = 16
    let idxScoreChunkT: Int
    let smqaMaxSplits: Int

    static func kvPageBytes(kvModeRaw: UInt32, kvDim: Int, kvHeads: Int) -> Int {
        switch kvModeRaw {
        case 0: return 256 * kvDim * 2
        case 1: return 256 * kvDim + 512
        default:
            let groups = max(1, kvDim >> 7)
            return 128 * kvDim + 256 * groups * 4
        }
    }

    let capacity: Int
    let maxChunk: Int
    let kvModeRaw: UInt32
    let kvMode: QWKVMode
    let descriptor: QWModelDescriptor
    let wrConfig: QWModelDescriptor.WideResidualConfig
    let gdpConfig: QWModelDescriptor.GDPConfig?
    let smqaConfig: QWModelDescriptor.SparseMQAConfig?
    let primarySlot: WRSlotState
    let gdpLayerMap: [Int: Int]
    let smqaLayerMap: [Int: Int]

    let tokIdsBuf: any MTLBuffer
    let embedOutBuf: any MTLBuffer
    let streamsF32Buf: any MTLBuffer
    let normRotABuf: any MTLBuffer
    let normRawABuf: any MTLBuffer
    let normRotBBuf: any MTLBuffer
    let normRawBBuf: any MTLBuffer
    let updABuf: any MTLBuffer
    let updBBuf: any MTLBuffer
    let gdpProjBuf: any MTLBuffer
    let gdpConvOutBuf: any MTLBuffer
    let gdpDecayBetaBuf: any MTLBuffer
    let gdpAttnOutBuf: any MTLBuffer
    let gdpOutBuf: any MTLBuffer
    let gdpRawOF32Buf: any MTLBuffer
    let gdpWyUBuf: (any MTLBuffer)?
    let gdpWyWBuf: (any MTLBuffer)?
    let gdpWyKCarryBuf: (any MTLBuffer)?
    let gdpWyABuf: (any MTLBuffer)?
    let gdpWyBBuf: (any MTLBuffer)?
    let gdpWyDecayLBuf: (any MTLBuffer)?
    let smqaQkvBuf: any MTLBuffer
    let smqaIdxQBuf: any MTLBuffer
    let smqaIdxKBuf: any MTLBuffer
    let smqaIdxWRawBuf: any MTLBuffer
    let smqaIdxWBuf: any MTLBuffer
    let smqaIdxScoreBuf: any MTLBuffer
    let smqaIdxTopKBuf: any MTLBuffer
    let smqaIdxCountsBuf: any MTLBuffer
    let smqaPartOBuf: any MTLBuffer
    let smqaPartMLBuf: any MTLBuffer
    let smqaAttnOutBuf: any MTLBuffer
    let denseInterBuf: any MTLBuffer
    let routerLogitsBuf: any MTLBuffer
    let moeTopIdsBuf: any MTLBuffer
    let moeTopWBuf: any MTLBuffer
    let moeLatentBuf: any MTLBuffer
    let moeSortedLatentBuf: any MTLBuffer
    let moeOffsetsBuf: any MTLBuffer
    let moeSortedBuf: any MTLBuffer
    let moeSortedTokBuf: any MTLBuffer
    let moeInvPermBuf: any MTLBuffer
    let moeActiveExpertsBuf: any MTLBuffer
    let moeActiveArgsBuf: any MTLBuffer
    let moeTileEBuf: any MTLBuffer
    let moeTileRBuf: any MTLBuffer
    let moeTileCountBuf: any MTLBuffer
    let moeZeroTokBuf: any MTLBuffer
    let moeActBuf: any MTLBuffer
    let moeSlotOutBuf: any MTLBuffer
    let moeCombRotBuf: any MTLBuffer
    let moeCombRawBuf: any MTLBuffer
    let headInRotBuf: any MTLBuffer
    let headLogitsF32Buf: any MTLBuffer
    let headKeysHiBuf: any MTLBuffer
    let headKeysLoBuf: any MTLBuffer
    let headTokensBuf: any MTLBuffer
    let gemvTmpF32Buf: any MTLBuffer
    let errFlagBuf: any MTLBuffer
    let mtpResidBuf: any MTLBuffer
    let mtpFuseBuf: any MTLBuffer
    let scratchBuffers: [any MTLBuffer]
    let scratchBytes: Int

    init(
        device: any MTLDevice,
        descriptor: QWModelDescriptor,
        wrConfig: QWModelDescriptor.WideResidualConfig,
        gdpConfig: QWModelDescriptor.GDPConfig?,
        smqaConfig: QWModelDescriptor.SparseMQAConfig?,
        hasMTP: Bool,
        mtpDrafts: Int,
        capacity: Int,
        kvModeRaw: UInt32,
        prefillChunkSize: Int
    ) throws {
        self.descriptor = descriptor
        self.wrConfig = wrConfig
        self.gdpConfig = gdpConfig
        self.smqaConfig = smqaConfig
        self.capacity = capacity
        self.maxChunk = min(max(32, min(8192, prefillChunkSize)), max(32, capacity))
        self.kvModeRaw = kvModeRaw
        self.kvMode = switch kvModeRaw { case 0: .f16; case 1: .q8; default: .q4 }

        var gMap: [Int: Int] = [:], sMap: [Int: Int] = [:]
        var ng = 0, ns = 0
        for i in 0..<descriptor.numLayers {
            if descriptor.isLinearAttention(i) { gMap[i] = ng; ng += 1 }
            else { sMap[i] = ns; ns += 1 }
        }
        self.gdpLayerMap = gMap
        self.smqaLayerMap = sMap

        self.primarySlot = try Self.allocateSlot(
            device: device, slotIndex: 0, capacity: capacity, descriptor: descriptor,
            gdpCount: ng, smqaCount: ns, gdpConfig: gdpConfig, smqaConfig: smqaConfig,
            kvModeRaw: kvModeRaw, hasMTP: hasMTP, includeVerifySnaps: hasMTP && mtpDrafts > 0
        )

        var bufs: [any MTLBuffer] = []
        func alloc(_ bytes: Int, label: String) throws -> any MTLBuffer {
            let aligned = max(256, ((bytes + 255) / 256) * 256)
            guard let b = device.makeBuffer(length: aligned, options: .storageModeShared) else {
                throw QWWideResidualError.allocationFailed("\(label) \(aligned) bytes")
            }
            bufs.append(b)
            return b
        }

        let tMax = self.maxChunk
        let h = descriptor.hidden
        let streams = wrConfig.numStreams
        let qDim = descriptor.qHeads * descriptor.headDim
        let kvDim = descriptor.kvHeads * descriptor.headDim
        let qkvGateC = gdpConfig.map { $0.qkvChannels + $0.zChannels } ?? h
        let qkvC = gdpConfig?.qkvChannels ?? h
        let dbC = gdpConfig.map { $0.nVHeads + $0.nVHeads * $0.numHouseholder } ?? 64
        let gdpOutC = gdpConfig?.zChannels ?? h
        let idxH = smqaConfig?.indexNHeads ?? 4
        let idxD = smqaConfig?.indexHeadDim ?? 128
        let idxTopK = min(capacity, max(1, smqaConfig?.indexTopK ?? 2048))
        let maxSplits = QWAttnDecode.maxLongContextSplits
        let nExp = max(1, descriptor.numExperts ?? 1)
        let topK = max(1, descriptor.expertsPerTok ?? 1)
        let moeI = max(descriptor.denseIntermediate ?? h, descriptor.moeIntermediate ?? h)
        let maxInter = max(moeI, descriptor.sharedExpertIntermediate ?? moeI)
        let latent = descriptor.moeLatentSize ?? h
        let maxPairs = tMax * topK
        let maxTiles = QWGemm.moeMaxTiles(experts: nExp, pairs: maxPairs)
        let headRows = max(16, min(tMax, 16))
        let maxLinearProjN = max(qkvGateC, max(qDim + 2 * kvDim, max(h, max(idxH * idxD, maxInter))))

        self.tokIdsBuf = try alloc(tMax * 4, label: "tokIds")
        self.embedOutBuf = try alloc(tMax * h * 2, label: "embedOut")
        self.streamsF32Buf = try alloc(tMax * streams * h * 4, label: "streamsF32")
        self.normRotABuf = try alloc(tMax * h * 2, label: "normRotA")
        self.normRawABuf = try alloc(tMax * h * 2, label: "normRawA")
        self.normRotBBuf = try alloc(tMax * h * 2, label: "normRotB")
        self.normRawBBuf = try alloc(tMax * h * 2, label: "normRawB")
        self.updABuf = try alloc(tMax * h * 2, label: "updA")
        self.updBBuf = try alloc(tMax * h * 2, label: "updB")
        self.gdpProjBuf = try alloc(tMax * qkvGateC * 2, label: "gdpProj")
        self.gdpConvOutBuf = try alloc(tMax * qkvC * 2, label: "gdpConvOut")
        self.gdpDecayBetaBuf = try alloc(tMax * dbC * 2, label: "gdpDecayBeta")
        self.gdpAttnOutBuf = try alloc(tMax * gdpOutC * 2, label: "gdpAttnOut")
        self.gdpOutBuf = try alloc(tMax * gdpOutC * 2, label: "gdpOut")
        self.gdpRawOF32Buf = try alloc(tMax * gdpOutC * 4, label: "gdpRawOF32")
        if let gdp = gdpConfig,
           tMax >= 32,
           gdp.numHouseholder == 3,
           gdp.qkHeadDim == 128,
           gdp.vHeadDim == 64,
           gdp.nQKHeads == gdp.nVHeads {
            let numChunks = (tMax + 7) / 8
            let slots = gdp.nVHeads * numChunks
            self.gdpWyUBuf = try alloc(slots * 24 * 64 * 4, label: "gdpWyU")
            self.gdpWyWBuf = try alloc(slots * 24 * 128 * 4, label: "gdpWyW")
            self.gdpWyKCarryBuf = try alloc(slots * 24 * 128 * 4, label: "gdpWyKCarry")
            self.gdpWyABuf = try alloc(slots * 8 * 64 * 4, label: "gdpWyA")
            self.gdpWyBBuf = try alloc(slots * 8 * 128 * 4, label: "gdpWyB")
            self.gdpWyDecayLBuf = try alloc(slots * 4, label: "gdpWyDecayL")
        } else {
            self.gdpWyUBuf = nil
            self.gdpWyWBuf = nil
            self.gdpWyKCarryBuf = nil
            self.gdpWyABuf = nil
            self.gdpWyBBuf = nil
            self.gdpWyDecayLBuf = nil
        }
        self.smqaQkvBuf = try alloc(tMax * (qDim + 2 * kvDim) * 2, label: "smqaQkv")
        self.smqaIdxQBuf = try alloc(tMax * idxH * idxD * 2, label: "smqaIdxQ")
        self.smqaIdxKBuf = try alloc(tMax * idxD * 2, label: "smqaIdxK")
        self.smqaIdxWRawBuf = try alloc(tMax * idxH * 2, label: "smqaIdxWRaw")
        self.smqaIdxWBuf = try alloc(tMax * idxH * 4, label: "smqaIdxW")
        let idxChunk = min(64, max(8, 8_388_608 / max(1, capacity)))
        self.idxScoreChunkT = idxChunk
        self.smqaIdxScoreBuf = try alloc(idxChunk * capacity * 4, label: "smqaIdxScore")
        self.smqaIdxTopKBuf = try alloc(tMax * max(idxTopK, 256) * 4, label: "smqaIdxTopK")
        self.smqaIdxCountsBuf = try alloc(tMax * 4, label: "smqaIdxCounts")
        let splitRows = min(tMax, Self.maxSplitAttnRows)
        let smqaSplitCap = min(maxSplits, max(1, (max(idxTopK, 64) + 63) / 64))
        self.smqaMaxSplits = smqaSplitCap
        self.smqaPartOBuf = try alloc(splitRows * smqaSplitCap * descriptor.qHeads * descriptor.headDim * 4, label: "smqaPartO")
        self.smqaPartMLBuf = try alloc(splitRows * smqaSplitCap * descriptor.qHeads * 8, label: "smqaPartML")
        self.smqaAttnOutBuf = try alloc(tMax * qDim * 2, label: "smqaAttnOut")
        self.denseInterBuf = try alloc(tMax * maxInter * 2, label: "denseInter")
        self.routerLogitsBuf = try alloc(tMax * nExp * 4, label: "routerLogits")
        self.moeTopIdsBuf = try alloc(maxPairs * 4, label: "moeTopIds")
        self.moeTopWBuf = try alloc(maxPairs * 4, label: "moeTopW")
        self.moeLatentBuf = try alloc(tMax * latent * 2, label: "moeLatent")
        self.moeSortedLatentBuf = try alloc(maxPairs * latent * 2, label: "moeSortedLatent")
        self.moeOffsetsBuf = try alloc((nExp + 1) * 4, label: "moeOffsets")
        self.moeSortedBuf = try alloc(maxPairs * 4, label: "moeSorted")
        self.moeSortedTokBuf = try alloc(maxPairs * 4, label: "moeSortedTok")
        self.moeInvPermBuf = try alloc(maxPairs * 4, label: "moeInvPerm")
        self.moeActiveExpertsBuf = try alloc(nExp * 4, label: "moeActiveExperts")
        self.moeActiveArgsBuf = try alloc(QWGemmFP.MoEActiveBucketPlan.indirectBufferBytes, label: "moeActiveArgs")
        self.moeTileEBuf = try alloc(maxTiles * 4, label: "moeTileE")
        self.moeTileRBuf = try alloc(maxTiles * 4, label: "moeTileR")
        let tilePlanMax = QWGemm.MoETilePlan(experts: nExp, pairs: maxPairs, gateUpRows: moeI, downRows: latent)
        self.moeTileCountBuf = try alloc(max(16, tilePlanMax.scratchInts) * 4, label: "moeTileCount")
        let zeroBuf = try alloc(max(topK, 64) * 4, label: "moeZeroTok")
        memset(zeroBuf.contents(), 0, zeroBuf.length)
        self.moeZeroTokBuf = zeroBuf
        self.moeActBuf = try alloc(maxPairs * moeI * 2, label: "moeAct")
        self.moeSlotOutBuf = try alloc(maxPairs * latent * 2, label: "moeSlotOut")
        self.moeCombRotBuf = try alloc(tMax * latent * 2, label: "moeCombRot")
        self.moeCombRawBuf = try alloc(tMax * latent * 2, label: "moeCombRaw")
        self.headInRotBuf = try alloc(tMax * h * 2, label: "headInRot")
        self.headLogitsF32Buf = try alloc(headRows * descriptor.vocab * 4, label: "headLogitsF32")
        let argmaxSlotsPerRow = max(QWHead.argmaxSlots(descriptor.vocab), (descriptor.vocab + 31) / 32)
        self.headKeysHiBuf = try alloc(headRows * argmaxSlotsPerRow * 4, label: "headKeysHi")
        self.headKeysLoBuf = try alloc(headRows * argmaxSlotsPerRow * 4, label: "headKeysLo")
        self.headTokensBuf = try alloc(headRows * 4, label: "headTokens")
        self.gemvTmpF32Buf = try alloc(8 * maxLinearProjN * 4, label: "gemvTmpF32")
        self.errFlagBuf = try alloc(256, label: "errFlag")
        memset(self.errFlagBuf.contents(), 0, 256)
        self.mtpResidBuf = try alloc(tMax * h * 2, label: "mtpResid")
        self.mtpFuseBuf = try alloc(tMax * 2 * h * 2, label: "mtpFuse")
        self.scratchBuffers = bufs
        self.scratchBytes = bufs.reduce(0) { $0 + $1.length }
    }

    static func allocateSlot(
        device: any MTLDevice, slotIndex: Int, capacity: Int, descriptor: QWModelDescriptor,
        gdpCount: Int, smqaCount: Int, gdpConfig: QWModelDescriptor.GDPConfig?,
        smqaConfig: QWModelDescriptor.SparseMQAConfig?, kvModeRaw: UInt32,
        hasMTP: Bool, includeVerifySnaps: Bool
    ) throws -> WRSlotState {
        var bufs: [any MTLBuffer] = []
        func alloc(_ bytes: Int, label: String) throws -> any MTLBuffer {
            let aligned = max(256, ((bytes + 255) / 256) * 256)
            guard let b = device.makeBuffer(length: aligned, options: .storageModeShared) else {
                throw QWWideResidualError.allocationFailed("\(label) \(aligned) B")
            }
            bufs.append(b)
            return b
        }
        let pageCount = max(1, (capacity + WRKVPool.pageSize - 1) / WRKVPool.pageSize)
        let pageTableBuf = try alloc(pageCount * 4, label: "pageTable")
        let pPtr = pageTableBuf.contents().assumingMemoryBound(to: Int32.self)
        for p in 0..<pageCount { pPtr[p] = Int32(p) }

        let gdpStateBytes = gdpConfig.map { $0.nVHeads * $0.vHeadDim * $0.qkHeadDim * 4 } ?? 0
        let convStateBytes = gdpConfig.map { max(1, $0.convKernelSize - 1) * $0.qkvChannels * 2 } ?? 0
        var gdpStates: [any MTLBuffer] = []
        var convStates: [any MTLBuffer] = []
        if gdpCount > 0 && gdpStateBytes > 0 {
            for i in 0..<gdpCount {
                gdpStates.append(try alloc(gdpStateBytes, label: "gdpState\(i)"))
                convStates.append(try alloc(convStateBytes, label: "convState\(i)"))
            }
        }
        let kvDim = descriptor.kvHeads * descriptor.headDim
        let kvPgBytes = Self.kvPageBytes(kvModeRaw: kvModeRaw, kvDim: kvDim, kvHeads: descriptor.kvHeads)
        let idxPgBytes = WRKVPool.pageSize * (smqaConfig?.indexHeadDim ?? 128) * 2
        var smqaPools: [WRKVPool] = []
        for i in 0..<smqaCount {
            smqaPools.append(WRKVPool(
                kPool: try alloc(pageCount * kvPgBytes, label: "smqaK\(i)"),
                vPool: try alloc(pageCount * kvPgBytes, label: "smqaV\(i)"),
                idxKPool: try alloc(pageCount * idxPgBytes, label: "smqaIdxK\(i)"),
                kvPageBytes: kvPgBytes, idxPageBytes: idxPgBytes
            ))
        }
        let mtpPool: WRKVPool? = hasMTP ? WRKVPool(
            kPool: try alloc(pageCount * kvPgBytes, label: "mtpK"),
            vPool: try alloc(pageCount * kvPgBytes, label: "mtpV"),
            idxKPool: try alloc(pageCount * idxPgBytes, label: "mtpIdxK"),
            kvPageBytes: kvPgBytes, idxPageBytes: idxPgBytes
        ) : nil
        let stepGdpSnap = (includeVerifySnaps && gdpCount > 0 && gdpStateBytes > 0)
            ? try alloc(gdpCount * maxVerifySteps * gdpStateBytes, label: "gdpVerifySnap") : nil
        let stepConvSnap = (includeVerifySnaps && gdpCount > 0 && convStateBytes > 0)
            ? try alloc(gdpCount * maxVerifySteps * convStateBytes, label: "convVerifySnap") : nil
        let state = WRSlotState(
            slotIndex: slotIndex, capacity: capacity, pageCount: pageCount,
            pageTableBuf: pageTableBuf, gdpStates: gdpStates, convStates: convStates,
            smqaPools: smqaPools, mtpPool: mtpPool,
            stepGdpSnapBuf: stepGdpSnap, stepConvSnapBuf: stepConvSnap,
            gdpStateBytesPerLayer: gdpStateBytes, convStateBytesPerLayer: convStateBytes,
            maxVerifySnapSteps: maxVerifySteps,
            residentStateBytes: bufs.reduce(0) { $0 + $1.length }, allBuffers: bufs
        )
        state.resetRecurrentStates()
        return state
    }
}
