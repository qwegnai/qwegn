// QWDFlyDrafter.swift — DFly2.1 KV+Index-Share speculative drafter runtime and scratch arena.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWGEMM
import QWHAL
import QWKV
import QWNorm

/// DFly2.1 block-parallel speculative drafter reusing target paged KV pools and index snapshots.
final class QWDFlyDrafter: @unchecked Sendable {
    struct Fuse012Params {
        var B: UInt32
        var H: UInt32
        var flags: UInt32
    }

    struct KVRopePrepParams {
        var B: UInt32
        var qHeads: UInt32
        var nopeDim: UInt32
        var kvLoraRank: UInt32
        var ropeDim: UInt32
        var pos0: UInt32
        var rmsEps: Float
        var mscale: Float
    }

    struct GateMulParams {
        var count: UInt32
        var mode: UInt32
    }

    struct BlockAttnParams {
        var B, qHeads, kvLoraRank, ropeDim, indexTopK, kPeRingMask, hasSink, denseCtxLen: UInt32
        var scale: Float
        var kPePolarScaleByteOff: UInt32 = 0
    }

    struct SplitAttnParams {
        var B, qHeads, kvLoraRank, ropeDim, indexTopK, kPeRingMask, hasSink, denseCtxLen: UInt32
        var scale: Float
        var kPePolarScaleByteOff: UInt32 = 0
        var splits: UInt32
        var reserved: UInt32 = 0
    }

    struct MLAAbsorbParams {
        var T, qHeads, nopeDim, vHeadDim, kvLoraRank, qFullStride, bits, group, isIncumbent: UInt32
    }

    struct HeadTopKChunkParams {
        var B, V, K, topK, startSlot, numChunks, chunkTopK: UInt32
    }

    struct LCPrepZParams {
        var slot, H, embedIsBF16: UInt32
        var rmsEps: Float
    }

    struct LCScoreSlotParams {
        var slot, H, rank, topK, outMode, hasConf: UInt32
    }

    struct CaptureIndexParams {
        var srcRowOffset, dstSlotOffset, rows, listStride, topK: UInt32
    }

    let weights: QWDFlyWeights
    let config: QWDFlyConfig
    let hal: QWHal
    let geometry: QWModelGeometry
    let kvMode: QWKVMode
    let sessionSlots: [QWDFlySessionSlot]
    let targetLayerToDFlyIndex: [Int: Int]
    let topKShortlist: Int
    let topKChunks: Int
    let topKChunkK: Int
    let ropeMscale: Float
    let softmaxScale: Float

    let psoFuse012: any MTLComputePipelineState
    let psoKVRopePrep: any MTLComputePipelineState
    let psoGateMul: any MTLComputePipelineState
    let psoAbsorbQ: any MTLComputePipelineState
    let psoProjUV: any MTLComputePipelineState
    let psoBlockAttn: any MTLComputePipelineState
    let psoBlockAttnSplit: any MTLComputePipelineState
    let psoBlockAttnCombine: any MTLComputePipelineState
    let psoHeadTopKChunks: any MTLComputePipelineState
    let psoHeadTopKMerge: any MTLComputePipelineState
    let psoLCPrepZ: any MTLComputePipelineState
    let psoLCScoreSlot: any MTLComputePipelineState
    let psoCaptureIndex: any MTLComputePipelineState

    let scratchBuffer: any MTLBuffer
    let xBuf: QWTensorValue
    let hBuf: QWTensorValue
    let fBuf: QWTensorValue
    let ehInBuf: QWTensorValue
    let qALat: QWTensorValue
    let qNorm: QWTensorValue
    let qBOut: QWTensorValue
    let kvAOut: QWTensorValue
    let draftCKV: QWTensorValue
    let draftKPe: QWTensorValue
    let qAbsBuf: QWTensorValue
    let qRopeBuf: QWTensorValue
    let attLatBuf: QWTensorValue
    let attPartOBuf: QWTensorValue
    let attPartMLBuf: QWTensorValue
    let attOutBuf: QWTensorValue
    let gateBuf: QWTensorValue
    let projOutBuf: QWTensorValue
    let mlpInBuf: QWTensorValue
    let mlpGateBuf: QWTensorValue
    let mlpUpBuf: QWTensorValue
    let mlpDownBuf: QWTensorValue
    let candIdsBuf: QWTensorValue
    let candValsBuf: QWTensorValue
    let chunkIdsBuf: QWTensorValue
    let chunkValsBuf: QWTensorValue
    let lcZBuf: QWTensorValue
    let lcGateBuf: QWTensorValue
    let lcUpBuf: QWTensorValue
    let lcUBuf: QWTensorValue
    let anchorBuf: QWTensorValue
    let draftOutBuf: QWTensorValue
    let confOutBuf: QWTensorValue
    let invFreqBuf: QWTensorValue
    let zeroF32Buf: QWTensorValue

    static let maxAttnSplits = 8

    static func attnKernelName(kvMode: QWKVMode) -> String {
        switch kvMode {
        case .f16: return "qwg_dfly_mla_block_attn_f16"
        case .q8: return "qwg_dfly_mla_block_attn_q8"
        case .q4: return "qwg_dfly_mla_block_attn_q4"
        }
    }

    static func attnSplitKernelName(kvMode: QWKVMode) -> String {
        switch kvMode {
        case .f16: return "qwg_dfly_mla_block_attn_split_f16"
        case .q8: return "qwg_dfly_mla_block_attn_split_q8"
        case .q4: return "qwg_dfly_mla_block_attn_split_q4"
        }
    }

    static func requiredPipelineSpecs(kvMode: QWKVMode) -> [QWHalPipelineSpec] {
        [
            QWHalPipelineSpec(name: "qwg_dfly_mtp_fuse012"),
            QWHalPipelineSpec(name: "qwg_dfly_kv_rope_prep"),
            QWHalPipelineSpec(name: "qwg_dfly_gate_mul_f16"),
            QWHalPipelineSpec(name: "qwg_mla_absorb_q"),
            QWHalPipelineSpec(name: "qwg_mla_proj_uv"),
            QWHalPipelineSpec(name: attnKernelName(kvMode: kvMode)),
            QWHalPipelineSpec(name: attnSplitKernelName(kvMode: kvMode)),
            QWHalPipelineSpec(name: "qwg_dfly_mla_block_attn_combine"),
            QWHalPipelineSpec(name: "qwg_head_w4a8_g128_topk_chunks"),
            QWHalPipelineSpec(name: "qwg_head_w4a8_g128_topk_merge"),
            QWHalPipelineSpec(name: "qwg_dfly_lc_prep_z"),
            QWHalPipelineSpec(name: "qwg_dfly_lc_score_slot"),
            QWHalPipelineSpec(name: "qwg_dfly_capture_index_snapshot"),
        ]
    }

    var activeBuffers: [any MTLBuffer] {
        [scratchBuffer] + sessionSlots.flatMap { [$0.indexSnapshots.region.buffer, $0.indexCounts.region.buffer] }
    }

    init(
        geometry: QWModelGeometry,
        hal: QWHal,
        config: QWDFlyConfig,
        packURL: URL,
        kvMode: QWKVMode,
        sessionSlotCount: Int
    ) throws {
        self.geometry = geometry
        self.hal = hal
        self.config = config
        self.kvMode = kvMode
        self.weights = try QWDFlyWeights(geometry: geometry, hal: hal, config: config, packURL: packURL)
        guard let mla = geometry.mlaConfig else {
            throw QWEngineDriverError.state("DFly2.1 requires geometry.mlaConfig")
        }
        guard let lmHead = weights.lmHead, case .w4a8Swiz = lmHead.containerKind else {
            throw QWEngineDriverError.state("DFly2.1 requires Tile16_W4A8_G128 dfly.lm_head.weight")
        }
        guard let lc = weights.logitCorrection else {
            throw QWEngineDriverError.state("DFly2.1 requires dfly.logit_correction.* weights")
        }
        guard lc.rank > 0, lc.rank <= 256 else {
            throw QWEngineDriverError.state("DFly2.1 logit_correction rank \(lc.rank) must be in 1...256")
        }
        switch lc.outProj.containerKind {
        case .bf16, .nativeAffine, .w4a8Swiz: break
        default:
            throw QWEngineDriverError.state("DFly2.1 unsupported logit_correction.out_proj container \(lc.outProj.containerKind)")
        }
        for (li, lw) in weights.layers.enumerated() {
            guard lw.kvAProj != nil, lw.kvANorm != nil, let kvB = lw.kvBProj else {
                throw QWEngineDriverError.state("DFly2.1 layer \(li) missing kv_a/kv_a_norm/kv_b weights")
            }
            switch kvB.containerKind {
            case .nativeAffine, .incumbentHQ4G32, .shvq, .f16: break
            default:
                throw QWEngineDriverError.state("DFly2.1 layer \(li) unsupported kv_b_proj container \(kvB.containerKind)")
            }
        }
        self.topKShortlist = min(128, geometry.vocab)
        self.topKChunks = min(64, max(1, (geometry.vocab + 127) / 128))
        self.topKChunkK = min(32, geometry.vocab)

        self.psoFuse012 = try hal.pipeline("qwg_dfly_mtp_fuse012")
        self.psoKVRopePrep = try hal.pipeline("qwg_dfly_kv_rope_prep")
        self.psoGateMul = try hal.pipeline("qwg_dfly_gate_mul_f16")
        self.psoAbsorbQ = try hal.pipeline("qwg_mla_absorb_q")
        self.psoProjUV = try hal.pipeline("qwg_mla_proj_uv")
        self.psoBlockAttn = try hal.pipeline(Self.attnKernelName(kvMode: kvMode))
        self.psoBlockAttnSplit = try hal.pipeline(Self.attnSplitKernelName(kvMode: kvMode))
        self.psoBlockAttnCombine = try hal.pipeline("qwg_dfly_mla_block_attn_combine")
        self.psoHeadTopKChunks = try hal.pipeline("qwg_head_w4a8_g128_topk_chunks")
        self.psoHeadTopKMerge = try hal.pipeline("qwg_head_w4a8_g128_topk_merge")
        self.psoLCPrepZ = try hal.pipeline("qwg_dfly_lc_prep_z")
        self.psoLCScoreSlot = try hal.pipeline("qwg_dfly_lc_score_slot")
        self.psoCaptureIndex = try hal.pipeline("qwg_dfly_capture_index_snapshot")

        var idxMap: [Int: Int] = [:]
        for li in 0..<config.numLayers {
            let tLayer = li < config.targetIndexLayers.count ? config.targetIndexLayers[li] : config.targetKVLayers[li]
            idxMap[tLayer] = li
        }
        self.targetLayerToDFlyIndex = idxMap

        var slots: [QWDFlySessionSlot] = []
        for _ in 0..<max(1, sessionSlotCount) {
            slots.append(try QWDFlySessionSlot(device: hal.device, config: config))
        }
        self.sessionSlots = slots

        let B = config.blockSize
        let H = geometry.hidden
        let qLora = mla.qLoraRank
        let kvLora = mla.kvLoraRank
        let nope = mla.qkNopeHeadDim
        let rope = mla.qkRopeHeadDim
        let vd = mla.vHeadDim
        let qH = geometry.qHeads
        let I = config.intermediateSize

        func align256(_ n: Int) -> Int { (n + 255) & ~255 }
        var off = 0
        func carve(_ bytes: Int) -> Int {
            let cur = off
            off += align256(max(256, bytes))
            return cur
        }
        let oX = carve(B * H * 2), oH = carve(B * H * 2), oF = carve(H * 2), oEH = carve(2 * H * 2)
        let oQA = carve(B * qLora * 2), oQN = carve(B * qLora * 2), oQB = carve(B * qH * (nope + rope) * 2)
        let oKVA = carve(B * (kvLora + rope) * 2), oDCKV = carve(B * kvLora * 2), oDKPe = carve(B * rope * 2)
        let oQAbs = carve(B * qH * kvLora * 2), oQRope = carve(B * qH * rope * 2)
        let oAttLat = carve(B * qH * kvLora * 2), oAttOut = carve(B * qH * vd * 2)
        let splitElems = kvLora == 512 ? (Self.maxAttnSplits * B * qH) : 1
        let oPartO = carve(splitElems * (kvLora == 512 ? 512 * 4 : 4))
        let oPartML = carve(splitElems * 8)
        let oGate = carve(B * qH * vd * 2), oProj = carve(B * H * 2)
        let oMlpIn = carve(B * H * 2), oMlpG = carve(B * I * 2), oMlpU = carve(B * I * 2), oMlpD = carve(B * H * 2)
        let oCIds = carve(B * topKShortlist * 4), oCVals = carve(B * topKShortlist * 4)
        let oChIds = carve(B * topKChunks * topKChunkK * 4)
        let oChVals = carve(B * topKChunks * topKChunkK * 4)
        let lcInter = max(128, weights.logitCorrection?.intermediate ?? config.logitCorrectionIntermediateSize)
        let lcRank = max(128, weights.logitCorrection?.rank ?? config.logitCorrectionRank)
        let oLCZ = carve(2 * H * 2), oLCG = carve(lcInter * 2), oLCUp = carve(lcInter * 2), oLCU = carve(lcRank * 2)
        let oAnc = carve(4), oDraft = carve(B * 4), oConf = carve(B * 4)
        let oInvF = carve(max(1, rope / 2) * 4), oZero = carve(max(H, qH) * 4)

        guard let buf = hal.device.makeBuffer(length: off, options: .storageModeShared) else {
            throw QWEngineDriverError.state("DFly2.1 scratch allocation failed (\(off) B)")
        }
        memset(buf.contents(), 0, off)
        let resolvedTheta = mla.rope?.theta ?? geometry.descriptor.ropeTheta
        let (invFreqArr, mscale) = QWModelDescriptor.computeRopeInvFreq(
            rotaryDim: rope, base: resolvedTheta, yarn: mla.rope?.yarn)
        self.ropeMscale = mscale
        self.softmaxScale = QWModelDescriptor.MLAConfig.defaultSoftmaxScale(
            qkNopeHeadDim: nope, qkRopeHeadDim: rope, yarn: mla.rope?.yarn)
        let invPtr = buf.contents().advanced(by: oInvF).assumingMemoryBound(to: Float.self)
        for j in 0..<min(rope / 2, invFreqArr.count) { invPtr[j] = invFreqArr[j] }
        self.scratchBuffer = buf
        let r = QWMRegion(buffer: buf, base: 0, length: off)
        self.xBuf = QWTensorValue(region: r, offset: oX, shape: QWTensorShape([B, H], .f16))
        self.hBuf = QWTensorValue(region: r, offset: oH, shape: QWTensorShape([B, H], .f16))
        self.fBuf = QWTensorValue(region: r, offset: oF, shape: QWTensorShape([H], .f16))
        self.ehInBuf = QWTensorValue(region: r, offset: oEH, shape: QWTensorShape([2 * H], .f16))
        self.qALat = QWTensorValue(region: r, offset: oQA, shape: QWTensorShape([B, qLora], .f16))
        self.qNorm = QWTensorValue(region: r, offset: oQN, shape: QWTensorShape([B, qLora], .f16))
        self.qBOut = QWTensorValue(region: r, offset: oQB, shape: QWTensorShape([B, qH * (nope + rope)], .f16))
        self.kvAOut = QWTensorValue(region: r, offset: oKVA, shape: QWTensorShape([B, kvLora + rope], .f16))
        self.draftCKV = QWTensorValue(region: r, offset: oDCKV, shape: QWTensorShape([B, kvLora], .f16))
        self.draftKPe = QWTensorValue(region: r, offset: oDKPe, shape: QWTensorShape([B, rope], .f16))
        self.qAbsBuf = QWTensorValue(region: r, offset: oQAbs, shape: QWTensorShape([B, qH * kvLora], .f16))
        self.qRopeBuf = QWTensorValue(region: r, offset: oQRope, shape: QWTensorShape([B, qH * rope], .f16))
        self.attLatBuf = QWTensorValue(region: r, offset: oAttLat, shape: QWTensorShape([B, qH * kvLora], .f16))
        self.attPartOBuf = QWTensorValue(region: r, offset: oPartO, shape: QWTensorShape([splitElems, kvLora == 512 ? 512 : 1], .f32))
        self.attPartMLBuf = QWTensorValue(region: r, offset: oPartML, shape: QWTensorShape([splitElems, 2], .f32))
        self.attOutBuf = QWTensorValue(region: r, offset: oAttOut, shape: QWTensorShape([B, qH * vd], .f16))
        self.gateBuf = QWTensorValue(region: r, offset: oGate, shape: QWTensorShape([B, qH * vd], .f16))
        self.projOutBuf = QWTensorValue(region: r, offset: oProj, shape: QWTensorShape([B, H], .f16))
        self.mlpInBuf = QWTensorValue(region: r, offset: oMlpIn, shape: QWTensorShape([B, H], .f16))
        self.mlpGateBuf = QWTensorValue(region: r, offset: oMlpG, shape: QWTensorShape([B, I], .f16))
        self.mlpUpBuf = QWTensorValue(region: r, offset: oMlpU, shape: QWTensorShape([B, I], .f16))
        self.mlpDownBuf = QWTensorValue(region: r, offset: oMlpD, shape: QWTensorShape([B, H], .f16))
        self.candIdsBuf = QWTensorValue(region: r, offset: oCIds, shape: QWTensorShape([B, topKShortlist], .i32))
        self.candValsBuf = QWTensorValue(region: r, offset: oCVals, shape: QWTensorShape([B, topKShortlist], .f32))
        self.chunkIdsBuf = QWTensorValue(region: r, offset: oChIds, shape: QWTensorShape([B, topKChunks * topKChunkK], .i32))
        self.chunkValsBuf = QWTensorValue(region: r, offset: oChVals, shape: QWTensorShape([B, topKChunks * topKChunkK], .f32))
        self.lcZBuf = QWTensorValue(region: r, offset: oLCZ, shape: QWTensorShape([2 * H], .f16))
        self.lcGateBuf = QWTensorValue(region: r, offset: oLCG, shape: QWTensorShape([lcInter], .f16))
        self.lcUpBuf = QWTensorValue(region: r, offset: oLCUp, shape: QWTensorShape([lcInter], .f16))
        self.lcUBuf = QWTensorValue(region: r, offset: oLCU, shape: QWTensorShape([lcRank], .f16))
        self.anchorBuf = QWTensorValue(region: r, offset: oAnc, shape: QWTensorShape([1], .i32))
        self.draftOutBuf = QWTensorValue(region: r, offset: oDraft, shape: QWTensorShape([B], .i32))
        self.confOutBuf = QWTensorValue(region: r, offset: oConf, shape: QWTensorShape([B], .f32))
        self.invFreqBuf = QWTensorValue(region: r, offset: oInvF, shape: QWTensorShape([max(1, rope / 2)], .f32))
        self.zeroF32Buf = QWTensorValue(region: r, offset: oZero, shape: QWTensorShape([max(H, qH)], .f32))
        hal.makeResident(self.activeBuffers)
    }

    func useResources(on enc: any MTLComputeCommandEncoder) {
        for buf in weights.allBuffers { enc.useResource(buf, usage: .read) }
        enc.useResource(scratchBuffer, usage: [.read, .write])
        for s in sessionSlots {
            enc.useResource(s.indexSnapshots.region.buffer, usage: [.read, .write])
            enc.useResource(s.indexCounts.region.buffer, usage: [.read, .write])
        }
    }

    private func encodeGateMul(_ enc: any MTLComputeCommandEncoder, a: QWTensorValue, b: QWTensorValue, count: Int, mode: UInt32) {
        var gp = GateMulParams(count: UInt32(count), mode: mode)
        enc.setComputePipelineState(psoGateMul)
        a.bind(enc, index: 0)
        b.bind(enc, index: 1)
        enc.setBytes(&gp, length: MemoryLayout<GateMulParams>.stride, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (count + 63) / 64, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }

    private static func kvBIncumbentCode(_ kind: QWWeightView.ContainerKind) -> UInt32 {
        switch kind {
        case .incumbentHQ4G32: return 1
        case .shvq: return 2
        case .f16: return 3
        default: return 0
        }
    }

    /// Captures sparse target DSA index rows into `slot` for DFly2.1 Index-Share reuse.
    func encodeCaptureIndexSnapshot(
        _ enc: any MTLComputeCommandEncoder,
        mla: QWMLAAttnOperator,
        slot: QWDFlySessionSlot,
        physicalLayer: Int,
        srcRowOffset: Int,
        dstSlotOffset: Int,
        rows: Int
    ) {
        guard let li = targetLayerToDFlyIndex[physicalLayer],
              mla.hasIndexedSelection,
              rows > 0,
              dstSlotOffset >= 0,
              dstSlotOffset + rows <= config.blockSize else { return }
        let snapSlice = slot.layerSnapshotSlice(layer: li, slot: 0)
        let cntSlice = slot.layerCountSlice(layer: li, slot: 0)
        var p = CaptureIndexParams(
            srcRowOffset: UInt32(srcRowOffset),
            dstSlotOffset: UInt32(dstSlotOffset),
            rows: UInt32(rows),
            listStride: UInt32(mla.listStride),
            topK: UInt32(config.targetIndexTopK)
        )
        if enc.dispatchType == .concurrent { enc.memoryBarrier(scope: .buffers) }
        enc.useResource(slot.indexSnapshots.region.buffer, usage: [.read, .write])
        enc.useResource(slot.indexCounts.region.buffer, usage: [.read, .write])
        enc.setComputePipelineState(psoCaptureIndex)
        mla.blockListScratch.bind(enc, index: 0)
        mla.blockCountScratch.bind(enc, index: 1)
        snapSlice.bind(enc, index: 2)
        cntSlice.bind(enc, index: 3)
        enc.setBytes(&p, length: MemoryLayout<CaptureIndexParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Promotes the accepted anchor row's index snapshot into slot 0 for the next round.
    func encodeCommitIndexSnapshotBlit(
        _ cb: any MTLCommandBuffer,
        slot: QWDFlySessionSlot,
        acceptedSlot: Int
    ) throws {
        guard acceptedSlot > 0, acceptedSlot < config.blockSize else { return }
        guard let blit = cb.makeBlitCommandEncoder() else {
            throw QWEngineDriverError.state("DFly2.1 index snapshot commit blit encoder")
        }
        let rowBytes = config.targetIndexTopK * MemoryLayout<Int32>.stride
        let snapBuf = slot.indexSnapshots.region.buffer
        let snapBase = slot.indexSnapshots.region.base + slot.indexSnapshots.offset
        let cntBuf = slot.indexCounts.region.buffer
        let cntBase = slot.indexCounts.region.base + slot.indexCounts.offset
        for li in 0..<config.numLayers {
            let slotBase = li * config.blockSize
            blit.copy(from: snapBuf, sourceOffset: snapBase + (slotBase + acceptedSlot) * rowBytes,
                      to: snapBuf, destinationOffset: snapBase + slotBase * rowBytes,
                      size: rowBytes)
            blit.copy(from: cntBuf, sourceOffset: cntBase + (slotBase + acceptedSlot) * 4,
                      to: cntBuf, destinationOffset: cntBase + slotBase * 4,
                      size: 4)
        }
        blit.endEncoding()
    }

    /// Runs DFly2.1 proposing up to `draftCount` tokens with per-slot confidence scores.
    func encodePropose(
        driver: QWEngineDriver,
        session: QWEngineSession,
        slot: QWDFlySessionSlot,
        anchorToken: Int,
        targetHidden: QWTensorValue,
        pos0: Int,
        draftCount: Int,
        completed: ((any MTLCommandBuffer) throws -> Void)? = nil
    ) throws -> (drafts: [Int], confidences: [Float]) {
        let B = min(config.blockSize, draftCount + 1)
        let H = geometry.hidden
        guard B >= 2, let mlaOp = driver.mlaOperator,
              let lmHead = weights.lmHead, let lc = weights.logitCorrection else {
            throw QWEngineDriverError.state("DFly2.1 requires mlaOperator, lmHead, and logitCorrection")
        }
        guard let embedTable = driver.mtpDeviceEmbedding else {
            throw QWEngineDriverError.state("DFly2.1 requires device embedding table (mtpDeviceEmbedding)")
        }

        var inputIds = [Int](repeating: config.maskTokenId, count: B)
        inputIds[0] = anchorToken
        try driver.copyEmbedRows(inputIds, start: 0, count: B, to: xBuf)
        anchorBuf.region.pointer.advanced(by: anchorBuf.offset)
            .assumingMemoryBound(to: Int32.self).pointee = Int32(anchorToken)

        guard let cb = hal.queue.makeCommandBuffer() else {
            throw QWEngineDriverError.state("DFly2.1 failed to create command buffer")
        }
        let eh0 = ehInBuf.slice(byteOffset: 0, count: H, dtype: .f16)
        let eh1 = ehInBuf.slice(byteOffset: H * 2, count: H, dtype: .f16)
        if weights.enorm == nil || weights.hnorm == nil {
            guard let blit = cb.makeBlitCommandEncoder() else {
                throw QWEngineDriverError.state("DFly2.1 failed to create eh blit encoder")
            }
            if weights.enorm == nil {
                blit.copy(from: xBuf.region.buffer, sourceOffset: xBuf.region.base + xBuf.offset,
                          to: eh0.region.buffer, destinationOffset: eh0.region.base + eh0.offset, size: H * 2)
            }
            if weights.hnorm == nil {
                blit.copy(from: targetHidden.region.buffer, sourceOffset: targetHidden.region.base + targetHidden.offset,
                          to: eh1.region.buffer, destinationOffset: eh1.region.base + eh1.offset, size: H * 2)
            }
            blit.endEncoding()
        }
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw QWEngineDriverError.state("DFly2.1 failed to create compute encoder")
        }
        useResources(on: enc)
        enc.useResource(embedTable.buffer, usage: .read)
        let xActive = xBuf.slice(byteOffset: 0, count: B * H, dtype: .f16)
        let hActive = hBuf.slice(byteOffset: 0, count: B * H, dtype: .f16)

        if let en = weights.enorm {
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal, x: xBuf.slice(byteOffset: 0, count: H, dtype: .f16),
                gamma: en, out: eh0, rows: 1, hidden: H, eps: config.rmsNormEps, hasUnitOffset: false)
        }
        if let hn = weights.hnorm {
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal, x: targetHidden.slice(byteOffset: 0, count: H, dtype: .f16),
                gamma: hn, out: eh1, rows: 1, hidden: H, eps: config.rmsNormEps, hasUnitOffset: false)
        }
        try driver.gemvH16T4(enc, n: H, k: 2 * H, x: ehInBuf, gs: driver.sc.gs, wQ4: weights.ehProj, y16: fBuf)

        var fFlags: UInt32 = 0
        if config.useMTPFuse012 && weights.gate1 != nil { fFlags |= 1 }
        if config.useMTPFuse012 && weights.gate2 != nil { fFlags |= 2 }
        var fp = Fuse012Params(B: UInt32(B), H: UInt32(H), flags: fFlags)
        enc.setComputePipelineState(psoFuse012)
        xActive.bind(enc, index: 0)
        fBuf.bind(enc, index: 1)
        (weights.gate ?? zeroF32Buf).bind(enc, index: 2)
        (weights.gate1 ?? zeroF32Buf).bind(enc, index: 3)
        (weights.gate2 ?? zeroF32Buf).bind(enc, index: 4)
        enc.setBytes(&fp, length: MemoryLayout<Fuse012Params>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (H + 63) / 64, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        guard let mla = geometry.mlaConfig else {
            throw QWEngineDriverError.state("DFly2.1 requires geometry.mlaConfig")
        }
        let qLora = mla.qLoraRank
        let kvLora = mla.kvLoraRank
        let nope = mla.qkNopeHeadDim
        let rope = mla.qkRopeHeadDim
        let vd = mla.vHeadDim
        let qH = geometry.qHeads
        let invScale = self.softmaxScale
        let denseCtx = pos0 <= config.targetIndexTopK ? UInt32(pos0) : 0

        for (li, lw) in weights.layers.enumerated() {
            let tLayer = config.targetKVLayers[li]
            let attnSlot = driver.attnIndexMap.indices.contains(tLayer) ? driver.attnIndexMap[tLayer] : -1
            guard attnSlot >= 0, attnSlot < session.attnKVViews.count,
                  attnSlot < mlaOp.layers.count, let kvB = lw.kvBProj, let kvA = lw.kvAProj,
                  let kvANorm = lw.kvANorm, let kPe = mlaOp.layers[attnSlot].kPeCache else {
                throw QWEngineDriverError.state("DFly2.1 layer \(li) target KV/index slot \(tLayer) unavailable")
            }
            let kv = session.attnKVViews[attnSlot]
            let ls = mlaOp.layers[attnSlot]

            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal, x: xActive, gamma: lw.ln1, out: hActive,
                rows: B, hidden: H, eps: config.rmsNormEps, hasUnitOffset: false)
            try driver.gemmBatchedH16(
                enc, m: B, n: qLora, k: H, x: hActive, wQ4: lw.qAProj,
                y16: qALat.slice(byteOffset: 0, count: B * qLora, dtype: .f16))
            try driver.gemmBatchedH16(
                enc, m: B, n: kvLora + rope, k: H, x: hActive, wQ4: kvA,
                y16: kvAOut.slice(byteOffset: 0, count: B * (kvLora + rope), dtype: .f16))
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal, x: qALat.slice(byteOffset: 0, count: B * qLora, dtype: .f16),
                gamma: lw.qANorm, out: qNorm.slice(byteOffset: 0, count: B * qLora, dtype: .f16),
                rows: B, hidden: qLora, eps: config.rmsNormEps, hasUnitOffset: false)
            try driver.gemmBatchedH16(
                enc, m: B, n: qH * (nope + rope), k: qLora,
                x: qNorm.slice(byteOffset: 0, count: B * qLora, dtype: .f16),
                wQ4: lw.qBProj, y16: qBOut.slice(byteOffset: 0, count: B * qH * (nope + rope), dtype: .f16))

            var rp = KVRopePrepParams(
                B: UInt32(B), qHeads: UInt32(qH), nopeDim: UInt32(nope),
                kvLoraRank: UInt32(kvLora), ropeDim: UInt32(rope),
                pos0: UInt32(pos0), rmsEps: config.rmsNormEps, mscale: self.ropeMscale)
            enc.setComputePipelineState(psoKVRopePrep)
            qBOut.bind(enc, index: 0)
            kvAOut.bind(enc, index: 1)
            kvANorm.bind(enc, index: 2)
            invFreqBuf.bind(enc, index: 3)
            qRopeBuf.bind(enc, index: 4)
            draftCKV.bind(enc, index: 5)
            draftKPe.bind(enc, index: 6)
            enc.setBytes(&rp, length: MemoryLayout<KVRopePrepParams>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: B, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            var absP = MLAAbsorbParams(
                T: UInt32(B), qHeads: UInt32(qH), nopeDim: UInt32(nope), vHeadDim: UInt32(vd),
                kvLoraRank: UInt32(kvLora), qFullStride: UInt32(qH * (nope + rope)),
                bits: UInt32(kvB.bits), group: UInt32(kvB.groupSize),
                isIncumbent: Self.kvBIncumbentCode(kvB.containerKind) | 0x10000)
            let mTiles = (B + 7) / 8
            enc.setComputePipelineState(psoAbsorbQ)
            qBOut.bind(enc, index: 0)
            kvB.blocks.bind(enc, index: 1)
            qAbsBuf.bind(enc, index: 2)
            enc.setBytes(&absP, length: MemoryLayout<MLAAbsorbParams>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: qH, height: mTiles, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: psoAbsorbQ.clampedPowerOfTwoThreads(512, unit: 128), height: 1, depth: 1))

            let snapSlice = slot.layerSnapshotSlice(layer: li)
            let cntSlice = slot.layerCountSlice(layer: li)
            if kvLora == 512 && rope <= 64 {
                let effCtx = denseCtx > 0 ? Int(denseCtx) : config.targetIndexTopK
                let splits = min(Self.maxAttnSplits, max(1, (effCtx + 127) / 128))
                var sp = SplitAttnParams(
                    B: UInt32(B), qHeads: UInt32(qH), kvLoraRank: UInt32(kvLora), ropeDim: UInt32(rope),
                    indexTopK: UInt32(config.targetIndexTopK),
                    kPeRingMask: UInt32(max(0, ls.kPeRingCap - 1)),
                    hasSink: lw.sinkParam != nil ? 1 : 0, denseCtxLen: denseCtx, scale: invScale,
                    kPePolarScaleByteOff: UInt32(ls.kPePolarScaleByteOff), splits: UInt32(splits))
                enc.setComputePipelineState(psoBlockAttnSplit)
                qAbsBuf.bind(enc, index: 0); qRopeBuf.bind(enc, index: 1)
                enc.setBuffer(kv.k.pool.buffer, offset: kv.k.pool.base, index: 2)
                enc.setBuffer(kv.v.pool.buffer, offset: kv.v.pool.base, index: 3)
                kv.k.table.bind(enc, index: 4); kv.v.table.bind(enc, index: 5); kPe.bind(enc, index: 6)
                snapSlice.bind(enc, index: 7); cntSlice.bind(enc, index: 8)
                attPartOBuf.bind(enc, index: 9); attPartMLBuf.bind(enc, index: 10)
                enc.setBytes(&sp, length: MemoryLayout<SplitAttnParams>.stride, index: 11)
                enc.dispatchThreadgroups(MTLSize(width: qH, height: splits, depth: (B + 4) / 5),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.setComputePipelineState(psoBlockAttnCombine)
                qAbsBuf.bind(enc, index: 0); qRopeBuf.bind(enc, index: 1)
                (lw.sinkParam ?? zeroF32Buf).bind(enc, index: 2)
                draftCKV.bind(enc, index: 3); draftKPe.bind(enc, index: 4)
                attPartOBuf.bind(enc, index: 5); attPartMLBuf.bind(enc, index: 6); attLatBuf.bind(enc, index: 7)
                enc.setBytes(&sp, length: MemoryLayout<SplitAttnParams>.stride, index: 8)
                enc.dispatchThreadgroups(MTLSize(width: qH, height: B, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                var ap = BlockAttnParams(
                    B: UInt32(B), qHeads: UInt32(qH), kvLoraRank: UInt32(kvLora), ropeDim: UInt32(rope),
                    indexTopK: UInt32(config.targetIndexTopK),
                    kPeRingMask: UInt32(max(0, ls.kPeRingCap - 1)),
                    hasSink: lw.sinkParam != nil ? 1 : 0, denseCtxLen: denseCtx, scale: invScale,
                    kPePolarScaleByteOff: UInt32(ls.kPePolarScaleByteOff))
                enc.setComputePipelineState(psoBlockAttn)
                qAbsBuf.bind(enc, index: 0); qRopeBuf.bind(enc, index: 1)
                enc.setBuffer(kv.k.pool.buffer, offset: kv.k.pool.base, index: 2)
                enc.setBuffer(kv.v.pool.buffer, offset: kv.v.pool.base, index: 3)
                kv.k.table.bind(enc, index: 4); kv.v.table.bind(enc, index: 5); kPe.bind(enc, index: 6)
                snapSlice.bind(enc, index: 7); cntSlice.bind(enc, index: 8)
                (lw.sinkParam ?? zeroF32Buf).bind(enc, index: 9)
                draftCKV.bind(enc, index: 10); draftKPe.bind(enc, index: 11); attLatBuf.bind(enc, index: 12)
                enc.setBytes(&ap, length: MemoryLayout<BlockAttnParams>.stride, index: 13)
                enc.dispatchThreadgroups(MTLSize(width: qH, height: B, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }

            enc.setComputePipelineState(psoProjUV)
            attLatBuf.bind(enc, index: 0)
            kvB.blocks.bind(enc, index: 1)
            attOutBuf.bind(enc, index: 2)
            enc.setBytes(&absP, length: MemoryLayout<MLAAbsorbParams>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: qH, height: mTiles, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            if let lg = lw.linearGate {
                try driver.gemmBatchedH16(
                    enc, m: B, n: qH * vd, k: H, x: hActive, wQ4: lg,
                    y16: gateBuf.slice(byteOffset: 0, count: B * qH * vd, dtype: .f16))
                encodeGateMul(enc, a: attOutBuf, b: gateBuf, count: B * qH * vd, mode: 0)
            }
            try driver.gemmBatchedH16(
                enc, m: B, n: H, k: qH * vd,
                x: attOutBuf.slice(byteOffset: 0, count: B * qH * vd, dtype: .f16),
                wQ4: lw.oProj, y16: projOutBuf.slice(byteOffset: 0, count: B * H, dtype: .f16))
            if let pn = lw.postProjNorm {
                try QWNorm.encodeArbitraryRMSNorm(
                    enc, hal: hal, x: projOutBuf.slice(byteOffset: 0, count: B * H, dtype: .f16),
                    gamma: pn, out: projOutBuf.slice(byteOffset: 0, count: B * H, dtype: .f16),
                    rows: B, hidden: H, eps: config.rmsNormEps, hasUnitOffset: false)
            }
            try QWNorm.encodeAddResidualF16(
                enc, hal: hal, residual: xActive,
                branch: projOutBuf.slice(byteOffset: 0, count: B * H, dtype: .f16), count: B * H)

            if let ln2 = lw.ln2, let mg = lw.mlpGate, let mu = lw.mlpUp, let md = lw.mlpDown {
                let I = mg.n
                try QWNorm.encodeArbitraryRMSNorm(
                    enc, hal: hal, x: xActive, gamma: ln2,
                    out: mlpInBuf.slice(byteOffset: 0, count: B * H, dtype: .f16),
                    rows: B, hidden: H, eps: config.rmsNormEps, hasUnitOffset: false)
                try driver.gemmBatchedH16(
                    enc, m: B, n: I, k: H,
                    x: mlpInBuf.slice(byteOffset: 0, count: B * H, dtype: .f16),
                    wQ4: mg, y16: mlpGateBuf.slice(byteOffset: 0, count: B * I, dtype: .f16))
                try driver.gemmBatchedH16(
                    enc, m: B, n: I, k: H,
                    x: mlpInBuf.slice(byteOffset: 0, count: B * H, dtype: .f16),
                    wQ4: mu, y16: mlpUpBuf.slice(byteOffset: 0, count: B * I, dtype: .f16))
                encodeGateMul(enc, a: mlpGateBuf, b: mlpUpBuf, count: B * I, mode: 1)
                try driver.gemmBatchedH16(
                    enc, m: B, n: H, k: I,
                    x: mlpGateBuf.slice(byteOffset: 0, count: B * I, dtype: .f16),
                    wQ4: md, y16: mlpDownBuf.slice(byteOffset: 0, count: B * H, dtype: .f16))
                if let pf2 = lw.mlpPostFC2Norm {
                    try QWNorm.encodeArbitraryRMSNorm(
                        enc, hal: hal, x: mlpDownBuf.slice(byteOffset: 0, count: B * H, dtype: .f16),
                        gamma: pf2, out: mlpDownBuf.slice(byteOffset: 0, count: B * H, dtype: .f16),
                        rows: B, hidden: H, eps: config.rmsNormEps, hasUnitOffset: false)
                }
                try QWNorm.encodeAddResidualF16(
                    enc, hal: hal, residual: xActive,
                    branch: mlpDownBuf.slice(byteOffset: 0, count: B * H, dtype: .f16), count: B * H)
            }
        }

        let headInput: QWTensorValue
        if let fn = weights.finalNorm {
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal, x: xActive, gamma: fn, out: hActive,
                rows: B, hidden: H, eps: config.rmsNormEps, hasUnitOffset: false)
            headInput = hActive
        } else {
            headInput = xActive
        }

        var hp = HeadTopKChunkParams(
            B: UInt32(B), V: UInt32(geometry.vocab), K: UInt32(H),
            topK: UInt32(topKShortlist), startSlot: 1,
            numChunks: UInt32(topKChunks), chunkTopK: UInt32(topKChunkK))
        enc.setComputePipelineState(psoHeadTopKChunks)
        headInput.bind(enc, index: 0)
        lmHead.blocks.bind(enc, index: 1)
        chunkIdsBuf.bind(enc, index: 2)
        chunkValsBuf.bind(enc, index: 3)
        enc.setBytes(&hp, length: MemoryLayout<HeadTopKChunkParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: topKChunks, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoHeadTopKMerge)
        chunkIdsBuf.bind(enc, index: 0)
        chunkValsBuf.bind(enc, index: 1)
        candIdsBuf.bind(enc, index: 2)
        candValsBuf.bind(enc, index: 3)
        enc.setBytes(&hp, length: MemoryLayout<HeadTopKChunkParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: B - 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let outMode: UInt32
        switch lc.outProj.containerKind {
        case .w4a8Swiz: outMode = 2
        case .nativeAffine: outMode = 1
        default: outMode = 0
        }
        for s in 1..<B {
            var prepP = LCPrepZParams(
                slot: UInt32(s), H: UInt32(H), embedIsBF16: embedTable.isBF16 ? 1 : 0, rmsEps: config.rmsNormEps)
            enc.setComputePipelineState(psoLCPrepZ)
            headInput.bind(enc, index: 0)
            enc.setBuffer(embedTable.buffer, offset: embedTable.byteOffset, index: 1)
            anchorBuf.bind(enc, index: 2)
            lc.hiddenNorm.bind(enc, index: 3)
            lc.embedNorm.bind(enc, index: 4)
            lcZBuf.bind(enc, index: 5)
            enc.setBytes(&prepP, length: MemoryLayout<LCPrepZParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            try driver.gemvH16T4(enc, n: lc.intermediate, k: 2 * H, x: lcZBuf, gs: driver.sc.gs,
                                 wQ4: lc.gateProj, y16: lcGateBuf)
            try driver.gemvH16T4(enc, n: lc.intermediate, k: 2 * H, x: lcZBuf, gs: driver.sc.gs,
                                 wQ4: lc.upProj, y16: lcUpBuf)
            encodeGateMul(enc, a: lcGateBuf, b: lcUpBuf, count: lc.intermediate, mode: 1)
            try driver.gemvH16T4(enc, n: lc.rank, k: lc.intermediate, x: lcGateBuf, gs: driver.sc.gs,
                                 wQ4: lc.downProj, y16: lcUBuf)

            var scoreP = LCScoreSlotParams(
                slot: UInt32(s), H: UInt32(H), rank: UInt32(lc.rank),
                topK: UInt32(topKShortlist), outMode: outMode,
                hasConf: weights.confidenceW != nil ? 1 : 0)
            enc.setComputePipelineState(psoLCScoreSlot)
            headInput.bind(enc, index: 0)
            lcUBuf.bind(enc, index: 1)
            lc.slotScale.bind(enc, index: 2)
            lc.outProj.blocks.bind(enc, index: 3)
            candIdsBuf.bind(enc, index: 4)
            candValsBuf.bind(enc, index: 5)
            (weights.confidenceW ?? zeroF32Buf).bind(enc, index: 6)
            (weights.confidenceB ?? zeroF32Buf).bind(enc, index: 7)
            anchorBuf.bind(enc, index: 8)
            draftOutBuf.bind(enc, index: 9)
            confOutBuf.bind(enc, index: 10)
            enc.setBytes(&scoreP, length: MemoryLayout<LCScoreSlotParams>.stride, index: 11)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if cb.error != nil || cb.status != .completed {
            throw hal.annotatedCommandBufferError(cb, context: "DFly2.1 propose")
        }
        try completed?(cb)

        let dPtr = draftOutBuf.region.pointer.advanced(by: draftOutBuf.offset).assumingMemoryBound(to: Int32.self)
        let cPtr = confOutBuf.region.pointer.advanced(by: confOutBuf.offset).assumingMemoryBound(to: Float.self)
        let drafts = (0..<(B - 1)).map { Int(dPtr[$0]) }
        let confs = weights.confidenceW != nil ? (0..<(B - 1)).map { cPtr[$0] } : []
        return (drafts, confs)
    }
}
