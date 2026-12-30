// QWDFlashDrafter+DSpine.swift — DSpine adjacent causal code bridge and
// exact-sender last-write refinement tail extension for QWDFlashDrafter.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWLoad
import QWQuant

struct DSpineBridgeWeights {
    let readWeights: [QWTensorValue]
    let writeWeights: [QWTensorValue]
    let packedGatePrev: QWTensorValue
    let gateBias: QWTensorValue
    let codebook: QWTensorValue
}

struct DSpineBridgeScratch {
    let bridgeRms: QWTensorValue
    let bridgeProj: QWTensorValue
    let bridgeCodes: QWTensorValue
    let bridgePacked: QWTensorValue
    let bridgeMsg: QWTensorValue
    let propXPost4: QWTensorValue
    let refineMsg: QWTensorValue
    let refineStates: QWTensorValue
    let refineNorm: QWTensorValue
    let refineRot: QWTensorValue
    let refineTable: QWTensorValue
}

struct DSpinePipelines {
    let psoBridgeState: any MTLComputePipelineState
    let psoBridgeWriteAdd: any MTLComputePipelineState
    let psoRefineCodeToMsg: any MTLComputePipelineState
    let psoRefineWrite: any MTLComputePipelineState
    let psoRefineScores: any MTLComputePipelineState
    let psoRefineScoresSub2: any MTLComputePipelineState
    let psoRefineChain: any MTLComputePipelineState
    let psoRefineChainStochastic: any MTLComputePipelineState

    init(hal: QWHal) throws {
        self.psoBridgeState = try hal.pipeline("qwg_dspine_bridge_state")
        self.psoBridgeWriteAdd = try hal.pipeline("qwg_dspine_bridge_write_add")
        self.psoRefineCodeToMsg = try hal.pipeline("qwg_dspine_refine_code_to_msg")
        self.psoRefineWrite = try hal.pipeline("qwg_dspine_refine_write")
        self.psoRefineScores = try hal.pipeline("qwg_dspine_refine_scores")
        self.psoRefineScoresSub2 = try hal.pipeline("qwg_dspine_refine_scores_sub2")
        self.psoRefineChain = try hal.pipeline("qwg_dspine_refine_chain")
        self.psoRefineChainStochastic = try hal.pipeline("qwg_dspine_refine_chain_stochastic")
    }
}

extension QWDFlashDrafter {
    static func loadDSpineBridgeWeights(
        config: QWDFlashConfig,
        wSub: QWSubAllocator,
        loadF16: (String, Int) throws -> QWTensorValue,
        loadRawBF16: (String, Int) throws -> QWTensorValue
    ) throws -> DSpineBridgeWeights {
        let H = config.hiddenSize
        let V = config.vocabSize
        let C = config.bridgeCodeSize
        let R = config.bridgeRank
        let L = config.numLayers

        let earlyAll = try loadF16("selected_prefix_bridge.early_read_weights", (L - 1) * C * H)
        let lastRead = try loadF16("selected_prefix_bridge.read_weight", C * H)
        var readViews: [QWTensorValue] = []
        let readLayerBytes = C * H * 2
        for l in 0..<(L - 1) {
            readViews.append(QWTensorValue(
                region: earlyAll.region,
                offset: earlyAll.offset + l * readLayerBytes,
                shape: QWTensorShape([C * H], .f16)
            ))
        }
        readViews.append(lastRead)

        let writeAll = try loadF16("selected_prefix_bridge.feature_write_weights", L * H * R)
        var writeViews: [QWTensorValue] = []
        let writeLayerBytes = H * R * 2
        for l in 0..<L {
            writeViews.append(QWTensorValue(
                region: writeAll.region,
                offset: writeAll.offset + l * writeLayerBytes,
                shape: QWTensorShape([H * R], .f16)
            ))
        }

        let packedGatePrev = try wSub.allocate(QWTensorShape([3 * R * C], .f16))
        let gateW = try loadF16("selected_prefix_bridge.gate.weight", R * C)
        let predGateW = try loadF16("selected_prefix_bridge.predecessor_gate.weight", R * C)
        let prevW = try loadF16("selected_prefix_bridge.prev.weight", R * C)
        let partBytes = R * C * 2
        let dstBase = packedGatePrev.region.buffer.contents()
            .advanced(by: packedGatePrev.region.base + packedGatePrev.offset)
        let bridgeParts = [gateW, predGateW, prevW]
        let srcPtrs = bridgeParts.map { $0.region.buffer.contents().advanced(by: $0.region.base + $0.offset) }
        withExtendedLifetime((packedGatePrev.region.buffer, gateW.region.buffer, predGateW.region.buffer, prevW.region.buffer)) {
            for idx in 0..<srcPtrs.count {
                dstBase.advanced(by: idx * partBytes).copyMemory(from: srcPtrs[idx], byteCount: partBytes)
            }
        }

        let gateBias = try loadF16("selected_prefix_bridge.gate.bias", R)
        let codebook = try loadRawBF16("selected_prefix_bridge.codebook", V * C)

        return DSpineBridgeWeights(
            readWeights: readViews,
            writeWeights: writeViews,
            packedGatePrev: packedGatePrev,
            gateBias: gateBias,
            codebook: codebook
        )
    }

    static func allocateDSpineScratch(
        config: QWDFlashConfig,
        sSub: QWSubAllocator,
        maxB: Int,
        maxD: Int
    ) throws -> DSpineBridgeScratch {
        let H = config.hiddenSize
        let C = config.bridgeCodeSize
        let R = config.bridgeRank
        return DSpineBridgeScratch(
            bridgeRms: try sSub.allocate(QWTensorShape([maxB], .f32)),
            bridgeProj: try sSub.allocate(QWTensorShape([maxD * C], .f32)),
            bridgeCodes: try sSub.allocate(QWTensorShape([maxB * C], .f16)),
            bridgePacked: try sSub.allocate(QWTensorShape([maxB * 3 * R], .f32)),
            bridgeMsg: try sSub.allocate(QWTensorShape([maxD * R], .f16)),
            propXPost4: try sSub.allocate(QWTensorShape([maxD * H], .f32)),
            refineMsg: try sSub.allocate(QWTensorShape([maxD * 16 * R], .f16)),
            refineStates: try sSub.allocate(QWTensorShape([maxD * 16 * H], .f32)),
            refineNorm: try sSub.allocate(QWTensorShape([maxD * 16 * H], .f16)),
            refineRot: try sSub.allocate(QWTensorShape([maxD * 16 * H], .f16)),
            refineTable: try sSub.allocate(QWTensorShape([maxD * 16 * 16], .f32))
        )
    }

    func encodeDSpineBridgeLayer(
        _ enc: any MTLComputeCommandEncoder,
        layer: Int,
        anchorToken: Int,
        rows M: Int,
        bw: DSpineBridgeWeights,
        bs: DSpineBridgeScratch,
        useConv: Bool = false
    ) {
        guard let dspinePSO = self.dspinePSO else { return }
        let needsBarriers = enc.dispatchType == .concurrent
        @inline(__always) func bar() { if needsBarriers { enc.memoryBarrier(scope: .buffers) } }
        let D = M - 1
        let H = config.hiddenSize
        let C = config.bridgeCodeSize
        let R = config.bridgeRank

        encodeRMSNorm(
            enc, x: propX, gamma: propDown, y: propNorm, yRot: bs.bridgeRms,
            rows: M, mode: useConv ? 7 : 4, epsOverride: config.bridgeEps
        )
        bar()

        let propNormDraft = QWTensorValue(
            region: propNorm.region, offset: propNorm.offset + H * 2,
            shape: QWTensorShape([D * H], .f16)
        )
        encodeF16GemvBatched(enc, w: bw.readWeights[layer], x: propNormDraft, y: bs.bridgeProj, n: C, k: H, m: D)
        bar()

        var anchorI = Int32(anchorToken), dimC = UInt32(C), bEps = config.bridgeEps, mode0: UInt32 = 0
        enc.setComputePipelineState(dspinePSO.psoBridgeState)
        bs.bridgeProj.bind(enc, index: 0)
        bw.codebook.bind(enc, index: 1)
        bs.bridgeCodes.bind(enc, index: 2)
        enc.setBytes(&anchorI, length: 4, index: 3)
        enc.setBytes(&dimC, length: 4, index: 4)
        enc.setBytes(&bEps, length: 4, index: 5)
        enc.setBytes(&mode0, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        bar()

        encodeF16GemvBatched(enc, w: bw.packedGatePrev, x: bs.bridgeCodes, y: bs.bridgePacked, n: 3 * R, k: C, m: M)
        bar()

        var dimR = UInt32(R), mode1: UInt32 = 1
        enc.setComputePipelineState(dspinePSO.psoBridgeState)
        bs.bridgePacked.bind(enc, index: 0)
        bw.gateBias.bind(enc, index: 1)
        bs.bridgeMsg.bind(enc, index: 2)
        enc.setBytes(&anchorI, length: 4, index: 3)
        enc.setBytes(&dimR, length: 4, index: 4)
        enc.setBytes(&bEps, length: 4, index: 5)
        enc.setBytes(&mode1, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: D, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        bar()

        let propXDraft = QWTensorValue(
            region: propX.region, offset: propX.offset + H * 4,
            shape: QWTensorShape([D * H], .f32)
        )
        let rmsDraft = QWTensorValue(
            region: bs.bridgeRms.region, offset: bs.bridgeRms.offset + 4,
            shape: QWTensorShape([D], .f32)
        )
        let isLast = (layer == config.numLayers - 1)
        let rawOut = isLast ? bs.propXPost4 : propXDraft

        var hU = UInt32(H), rU = UInt32(R), dU = UInt32(D)
        enc.setComputePipelineState(dspinePSO.psoBridgeWriteAdd)
        bw.writeWeights[layer].bind(enc, index: 0)
        bs.bridgeMsg.bind(enc, index: 1)
        propXDraft.bind(enc, index: 2)
        rmsDraft.bind(enc, index: 3)
        rawOut.bind(enc, index: 4)
        enc.setBytes(&hU, length: 4, index: 5)
        enc.setBytes(&rU, length: 4, index: 6)
        enc.setBytes(&dU, length: 4, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (H + 3) / 4, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        if !isLast && !useConv {
            bar()
            encodeRMSNorm(enc, x: propX, gamma: layers[layer + 1].ln1, y: propNorm, yRot: propRot, rows: M, mode: 2)
        }
    }

    func encodeGateUpMatmul(
        _ enc: any MTLComputeCommandEncoder,
        weight: QWWeightView,
        input: QWTensorValue,
        output: QWTensorValue,
        rows: Int
    ) throws {
        if !Self.usesQ4GMKernel(weight) {
            try encodeAQGateUpMatmul(enc, weight: weight, input: input, output: output, rows: rows)
            return
        }
        let H = config.hiddenSize
        let I = config.intermediateSize
        if (config.swigluLimit > 0 && draftLogits.bytes >= rows * 2 * I * 2)
            || (supportsSimdgroupGemm && rows >= (hal.caps.isMetal4TensorCapable ? 4 : 9)
                && canUseNAXGateUpScratch(rows: rows, h: H, i: I)) {
            let guScratch = QWTensorValue(region: draftLogits.region, offset: draftLogits.offset,
                                          shape: QWTensorShape([rows * 2 * I], .f16))
            try encodeQ4Matmul(enc, weight: weight, input: input, output: guScratch, rows: rows)
            enc.memoryBarrier(scope: .buffers)
            encodeSiluMulF16(enc, gu: guScratch, out: output, rows: rows, i: I)
            return
        }
        if let guPSO = weight.isIncumbentContainer
            ? psoGateUpFwht32Batched[rows]
            : (psoGateUpFwht32BatchedAQ4[rows] ?? psoGateUpFwht32Batched[rows]) {
            enc.setComputePipelineState(guPSO)
            weight.blocks.bind(enc, index: 0)
            input.bind(enc, index: 1)
            output.bind(enc, index: 3)
            var guN = UInt32(2 * I) | (weight.isIncumbentContainer ? 0 : 0x8000_0000)
            var guK = UInt32(H)
            enc.setBytes(&guN, length: 4, index: 4)
            enc.setBytes(&guK, length: 4, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (I + 31) / 32, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else if rows > 8 {
            let c0 = min(8, rows / 2), c1 = rows - c0
            try encodeGateUpMatmul(enc, weight: weight, input: input.slice(byteOffset: 0, count: c0 * H),
                                   output: output.slice(byteOffset: 0, count: c0 * I), rows: c0)
            try encodeGateUpMatmul(enc, weight: weight, input: input.slice(byteOffset: c0 * H * 2, count: c1 * H),
                                   output: output.slice(byteOffset: c0 * I * 2, count: c1 * I), rows: c1)
        } else {
            throw QWDFlashError.state("QWDFlashDrafter: missing gate_up pipeline for rows=\(rows)")
        }
    }

    private struct DSpineStochasticChainP {
        var draftCount: UInt32
        var topK: UInt32
        var vocab: UInt32
        var temperature: Float
        var filterTopK: UInt32
        var filterTopP: Float
        var seedHi: UInt32
        var seedLo: UInt32
        var philoxBaseLo: UInt32
        var philoxBaseHi: UInt32
        var logitScale: Float
        var softcap: Float
    }

    var effectiveRefineSoftcap: Float {
        config.selectorSoftcapMode == .none ? 0.0 : config.finalLogitSoftcapping
    }

    func encodeDSpineRefinementTail(
        _ enc: any MTLComputeCommandEncoder,
        draftCount D: Int,
        topK: Int,
        vocabRows: Int,
        headStorage: QWHeadStorage,
        bw: DSpineBridgeWeights,
        bs: DSpineBridgeScratch,
        stochastic: Bool,
        stochasticGPU: QWDFlashStochasticSelection? = nil
    ) throws {
        guard let dspinePSO else { throw QWDFlashError.state("DSpine pipelines unavailable") }
        let needsBarriers = enc.dispatchType == .concurrent
        @inline(__always) func bar() { if needsBarriers { enc.memoryBarrier(scope: .buffers) } }
        let H = config.hiddenSize
        let C = config.bridgeCodeSize
        let R = config.bridgeRank
        var hU = UInt32(H), rU = UInt32(R), cU = UInt32(C), topKU = UInt32(topK)

        enc.setComputePipelineState(dspinePSO.psoRefineCodeToMsg)
        bw.packedGatePrev.bind(enc, index: 0)
        bw.codebook.bind(enc, index: 1)
        candidatesOut.bind(enc, index: 2)
        bs.bridgePacked.bind(enc, index: 3)
        bw.gateBias.bind(enc, index: 4)
        bs.refineMsg.bind(enc, index: 5)
        enc.setBytes(&rU, length: 4, index: 6)
        enc.setBytes(&cU, length: 4, index: 7)
        enc.setBytes(&topKU, length: 4, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: (R + 3) / 4, height: D, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        bar()

        let propXDraft = QWTensorValue(
            region: propX.region, offset: propX.offset + H * 4,
            shape: QWTensorShape([D * H], .f32)
        )
        let rmsDraft = QWTensorValue(
            region: bs.bridgeRms.region, offset: bs.bridgeRms.offset + 4,
            shape: QWTensorShape([D], .f32)
        )
        enc.setComputePipelineState(dspinePSO.psoRefineWrite)
        bw.writeWeights[config.numLayers - 1].bind(enc, index: 0)
        bs.refineMsg.bind(enc, index: 1)
        propXDraft.bind(enc, index: 2)
        rmsDraft.bind(enc, index: 3)
        bs.refineStates.bind(enc, index: 4)
        enc.setBytes(&hU, length: 4, index: 5)
        enc.setBytes(&rU, length: 4, index: 6)
        enc.setBytes(&topKU, length: 4, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (H + 3) / 4, height: D, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        bar()

        encodeRMSNorm(
            enc, x: bs.refineStates, gamma: finalNorm,
            y: bs.refineNorm, yRot: bs.refineRot, rows: D * 16, mode: 6
        )
        bar()

        var headMode: UInt32
        var useSub2Refine = false
        switch headStorage {
        case .f16(let hTensor):
            headMode = 0
            enc.setComputePipelineState(dspinePSO.psoRefineScores)
            hTensor.bind(enc, index: 0)
            bs.refineNorm.bind(enc, index: 1)
        case .bf16(let hTensor):
            headMode = 3
            enc.setComputePipelineState(dspinePSO.psoRefineScores)
            hTensor.bind(enc, index: 0)
            bs.refineNorm.bind(enc, index: 1)
        case .q4g(let hw):
            if hw.isSWAR {
                throw QWDFlashError.state("DSpine refinement does not support SWAR LM head")
            }
            if hw.isInt8NAX {
                headMode = 0x2000_0000 | UInt32(hw.bits) | (UInt32(hw.groupSize) << 8)
                let directBias: Bool? = (hw.isRotated != hal.weightBasis.rotatesActivations) ? hw.isRotated : nil
                let pso = (directBias == nil)
                    ? dspinePSO.psoRefineScores
                    : try hal.pipeline("qwg_dspine_refine_scores", tile16DirectBias: directBias)
                enc.setComputePipelineState(pso)
                hw.blocks.bind(enc, index: 0)
                (hw.isRotated ? bs.refineRot : bs.refineNorm).bind(enc, index: 1)
            } else {
                if hw.isSHVQ {
                    headMode = 0x8000_0000 | UInt32(hw.bits) | (UInt32(hw.groupSize) << 8)
                    useSub2Refine = hw.bits == 1 || hw.bits == 15
                } else if hw.bits == 4 && hw.groupSize == 32 {
                    headMode = hw.isIncumbentContainer ? 1 : 2
                } else {
                    headMode = 0x4000_0000 | UInt32(hw.bits) | (UInt32(hw.groupSize) << 8)
                }
                enc.setComputePipelineState(useSub2Refine ? dspinePSO.psoRefineScoresSub2 : dspinePSO.psoRefineScores)
                hw.blocks.bind(enc, index: 0)
                (hw.isRotated ? bs.refineRot : bs.refineNorm).bind(enc, index: 1)
            }
        }
        candidatesOut.bind(enc, index: 2)
        bs.refineTable.bind(enc, index: 3)
        enc.setBytes(&hU, length: 4, index: 4)
        enc.setBytes(&topKU, length: 4, index: 5)
        enc.setBytes(&headMode, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: max(1, min(16, topK)), height: D, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        encodeDSpineRefineChainDispatch(
            enc, dspinePSO: dspinePSO, bs: bs, draftCount: D, topK: topK,
            vocabRows: vocabRows, stochastic: stochastic, stochasticGPU: stochasticGPU
        )
    }

    private func encodeDSpineRefineChainDispatch(
        _ enc: any MTLComputeCommandEncoder,
        dspinePSO: DSpinePipelines,
        bs: DSpineBridgeScratch,
        draftCount D: Int,
        topK: Int,
        vocabRows: Int,
        stochastic: Bool,
        stochasticGPU: QWDFlashStochasticSelection?
    ) {
        let needsBarriers = enc.dispatchType == .concurrent
        if let sel = stochasticGPU, let propBufs = stochasticProposalBuffers {
            if needsBarriers { enc.memoryBarrier(scope: .buffers) }
            var sp = DSpineStochasticChainP(
                draftCount: UInt32(D),
                topK: UInt32(topK),
                vocab: UInt32(vocabRows),
                temperature: max(sel.temperature, 1e-6),
                filterTopK: UInt32(sel.topK > 0 ? min(sel.topK, topK) : 0),
                filterTopP: sel.topP,
                seedHi: UInt32(truncatingIfNeeded: sel.seed >> 32),
                seedLo: UInt32(truncatingIfNeeded: sel.seed),
                philoxBaseLo: UInt32(truncatingIfNeeded: sel.philoxOffsetBase),
                philoxBaseHi: UInt32(truncatingIfNeeded: sel.philoxOffsetBase >> 32),
                logitScale: config.logitOutputMultiplier,
                softcap: effectiveRefineSoftcap
            )
            enc.setComputePipelineState(dspinePSO.psoRefineChainStochastic)
            bs.refineTable.bind(enc, index: 0)
            candidatesOut.bind(enc, index: 1)
            draftTokensOut.bind(enc, index: 2)
            propBufs.proposalHeaders.bind(enc, index: 3)
            propBufs.proposalIds.bind(enc, index: 4)
            propBufs.proposalProbs.bind(enc, index: 5)
            enc.setBytes(&sp, length: MemoryLayout<DSpineStochasticChainP>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        } else if !stochastic {
            if needsBarriers { enc.memoryBarrier(scope: .buffers) }
            var dU = UInt32(D), topKU = UInt32(topK)
            enc.setComputePipelineState(dspinePSO.psoRefineChain)
            bs.refineTable.bind(enc, index: 0)
            candidatesOut.bind(enc, index: 1)
            draftTokensOut.bind(enc, index: 2)
            enc.setBytes(&dU, length: 4, index: 3)
            enc.setBytes(&topKU, length: 4, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
    }

    func selectDSpineStochastic(
        temperature: Float,
        stream: QWMTPRandomStream,
        draftCount D: Int,
        topK: Int,
        bs: DSpineBridgeScratch,
        validVocab: Int? = nil,
        distributionVocab: Int? = nil
    ) throws -> (drafts: [Int], proposals: [QWMTPGumbelProposal]) {
        let vocabs = Self.resolveProposalVocabs(
            codebookVocab: config.vocabSize, draftVocab: validVocab, targetVocab: distributionVocab
        )
        let distVocab = vocabs.distributionVocab
        let scoreVocab = vocabs.scoreVocab
        let tBuf = bs.refineTable.region.buffer
        let cBuf = candidatesOut.region.buffer
        let dBuf = draftTokensOut.region.buffer
        let tablePtr = tBuf.contents()
            .advanced(by: bs.refineTable.region.base + bs.refineTable.offset)
            .assumingMemoryBound(to: Float.self)
        let cPtr = cBuf.contents()
            .advanced(by: candidatesOut.region.base + candidatesOut.offset)
            .assumingMemoryBound(to: Int32.self)
        let dPtr = dBuf.contents()
            .advanced(by: draftTokensOut.region.base + draftTokensOut.offset)
            .assumingMemoryBound(to: Int32.self)

        var senderIdx = 0
        var drafts: [Int] = []
        var proposals: [QWMTPGumbelProposal] = []
        let effScale = Double(config.logitOutputMultiplier)
        let effCap = Double(effectiveRefineSoftcap)
        for pos in 0..<D {
            let scored: [(id: Int, score: Double)] = withExtendedLifetime((tBuf, cBuf)) {
                var out: [(id: Int, score: Double)] = []
                out.reserveCapacity(topK)
                let rowBase = (pos * 16 + senderIdx) * 16
                for k in 0..<topK {
                    let cand = Int(cPtr[pos * 16 + k])
                    guard (0..<scoreVocab).contains(cand), cand != 0x7fff_ffff else { continue }
                    var score = Double(tablePtr[rowBase + k])
                    guard score.isFinite else { continue }
                    if effScale != 1.0 { score *= effScale }
                    if effCap > 0 { score = effCap * tanh(max(-15.0, min(15.0, score / effCap))) }
                    guard score.isFinite else { continue }
                    out.append((cand, score))
                }
                return out
            }
            let dist = try Self.buildSparseDistribution(vocab: distVocab, candidates: scored, temperature: temperature)
            let proposal = try stream.sampleGumbelProposal(dist)
            let tok = Self.clampToken(proposal.token, vocab: scoreVocab)
            let chosenK: Int? = withExtendedLifetime(cBuf) {
                (0..<topK).first(where: { Int(cPtr[pos * 16 + $0]) == tok })
            }
            if let chosenK {
                senderIdx = chosenK
            }
            withExtendedLifetime(dBuf) {
                if pos < draftTokensOut.shape.elementCount {
                    dPtr[pos] = Int32(tok)
                }
            }
            drafts.append(tok)
            proposals.append(proposal)
        }
        return (drafts, proposals)
    }

    private static func linearStreamedBytes(_ weight: DFlashLinearWeight) -> Int {
        switch weight {
        case .quant(let view): return view.n * view.rowBytes
        case .bf16(let bank): return bank.n * bank.k * 2
        }
    }

    /// True per-round UMA weight bytes streamed during one context update + draft proposal round
    /// (excluding row-gathered selector/bridge codebooks and honoring sliced `draftVocab`).
    public func streamedProposalBytes(headWeight: QWWeightView?, draftVocab: Int? = nil) -> Double {
        streamedProposalBytes(headStorage: headWeight.map(QWHeadStorage.q4g), draftVocab: draftVocab)
    }

    /// True per-round UMA weight bytes streamed during one context update + draft proposal round.
    public func streamedProposalBytes(headStorage: QWHeadStorage?, draftVocab: Int? = nil) -> Double {
        var bytes = Self.linearStreamedBytes(fc) + hiddenNorm.bytes + finalNorm.bytes
        if let mla = mlaState {
            for lw in mla.layers {
                bytes += Self.linearStreamedBytes(lw.qkvGateProj) + Self.linearStreamedBytes(lw.kvAProj)
                bytes += Self.linearStreamedBytes(lw.qbProj) + Self.linearStreamedBytes(lw.kvBProj)
                bytes += Self.linearStreamedBytes(lw.oProj) + Self.linearStreamedBytes(lw.gateUpProj)
                bytes += Self.linearStreamedBytes(lw.downProj)
                bytes += (lw.attnConvBase?.bytes ?? 0) + (lw.attnConvProj?.bytes ?? 0)
                bytes += (lw.mlpConvBase?.bytes ?? 0) + (lw.mlpConvProj?.bytes ?? 0)
            }
        } else {
            for lw in layers {
                bytes += Self.linearStreamedBytes(lw.qkvProj) + Self.linearStreamedBytes(lw.kvProj)
                bytes += Self.linearStreamedBytes(lw.oProj) + Self.linearStreamedBytes(lw.gateUpProj)
                bytes += Self.linearStreamedBytes(lw.downProj)
                bytes += lw.ln1.bytes + lw.ln2.bytes + lw.qNorm.bytes + lw.kNorm.bytes
                bytes += (lw.attnConvBase?.bytes ?? 0) + (lw.attnConvProj?.weights.bytes ?? 0)
                bytes += (lw.mlpConvBase?.bytes ?? 0) + (lw.mlpConvProj?.weights.bytes ?? 0)
            }
        }
        if let bw = dspineBridge {
            bytes += bw.readWeights.reduce(0) { $0 + $1.bytes }
            bytes += bw.writeWeights.reduce(0) { $0 + $1.bytes } + (bw.writeWeights.last?.bytes ?? 0)
            bytes += bw.packedGatePrev.bytes + bw.gateBias.bytes
        } else if let selProj = selectorHiddenProj {
            bytes += selProj.bytes
        }
        let effVocab = Self.resolveProposalVocabs(
            codebookVocab: config.vocabSize,
            draftVocab: draftVocab ?? effectiveDraftVocab(fullVocab: geometry.vocab),
            targetVocab: geometry.vocab
        ).scoreVocab
        let pass1Storage = (ownDraftHeadStorage != nil && effVocab <= ownDraftHeadRows)
            ? ownDraftHeadStorage
            : headStorage
        let pass1RowBytes: Int = switch pass1Storage {
        case .q4g(let hw): hw.rowBytes
        case .f16, .bf16: geometry.hidden * 2
        case nil: 0
        }
        if pass1RowBytes > 0 {
            bytes += effVocab * pass1RowBytes
        }
        if config.isDSpine {
            let pass2RowBytes: Int = switch headStorage ?? ownDraftHeadStorage {
            case .q4g(let hw): hw.rowBytes
            case .f16, .bf16: geometry.hidden * 2
            case nil: 0
            }
            if pass2RowBytes > 0 {
                let maxD = max(1, config.blockSize - 1)
                let topK = min(16, max(1, config.selectorTopK))
                bytes += maxD * topK * pass2RowBytes
            }
        }
        return Double(bytes)
    }

    func encodeGreedyPairwiseSelector(
        _ enc: any MTLComputeCommandEncoder,
        hProjOut: QWTensorValue,
        pBook: QWTensorValue,
        sBook: QWTensorValue,
        safeAnchor: Int,
        draftCount D: Int,
        topK: Int,
        vocabRows: Int,
        codebookVocab V: Int,
        rank R: Int
    ) {
        var anchorI = Int32(safeAnchor), draftCountU = UInt32(D), selectorVocabU = UInt32(vocabRows)
        var topKU = UInt32(topK)
        var softcapF = config.finalLogitSoftcapping
        var softcapModeU = config.selectorSoftcapMode.rawValue
        var rankU = UInt32(R), codebookVocabU = UInt32(V)
        enc.setComputePipelineState(psoSelectorGreedy)
        hProjOut.bind(enc, index: 0)
        unaryOut.bind(enc, index: 1)
        candidatesOut.bind(enc, index: 2)
        pBook.bind(enc, index: 3)
        sBook.bind(enc, index: 4)
        draftTokensOut.bind(enc, index: 5)
        enc.setBytes(&anchorI, length: 4, index: 6)
        enc.setBytes(&draftCountU, length: 4, index: 7)
        enc.setBytes(&topKU, length: 4, index: 8)
        enc.setBytes(&selectorVocabU, length: 4, index: 9)
        enc.setBytes(&softcapF, length: 4, index: 10)
        enc.setBytes(&softcapModeU, length: 4, index: 11)
        enc.setBytes(&rankU, length: 4, index: 12)
        enc.setBytes(&codebookVocabU, length: 4, index: 13)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
}
