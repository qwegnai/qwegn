import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWHead
import QWMTP

public struct FNGPUStochasticVerifyRequest: Sendable {
    public let draftProposals: QWSparseProposalBuffers
    public let draftCount: Int
    public let params: QWStochasticSelectionParams
    public let draftProposalSlotBase: Int
    public let repetitionHistoryByRow: [[Int]]
    public let deviceRepetition: QWDeviceRepetitionSource?

    public init(
        draftProposals: QWSparseProposalBuffers,
        draftCount: Int,
        params: QWStochasticSelectionParams,
        draftProposalSlotBase: Int = 0,
        repetitionHistoryByRow: [[Int]] = [],
        deviceRepetition: QWDeviceRepetitionSource? = nil
    ) {
        self.draftProposals = draftProposals
        self.draftCount = draftCount
        self.params = params
        self.draftProposalSlotBase = draftProposalSlotBase
        self.repetitionHistoryByRow = repetitionHistoryByRow
        self.deviceRepetition = deviceRepetition
    }

    public init(
        draftProposals: QWTokenSelector,
        draftCount: Int,
        params: QWStochasticSelectionParams,
        draftProposalSlotBase: Int = 0,
        repetitionHistoryByRow: [[Int]] = [],
        deviceRepetition: QWDeviceRepetitionSource? = nil
    ) {
        self.init(
            draftProposals: draftProposals.proposalBuffers,
            draftCount: draftCount,
            params: params,
            draftProposalSlotBase: draftProposalSlotBase,
            repetitionHistoryByRow: repetitionHistoryByRow,
            deviceRepetition: deviceRepetition
        )
    }
}

public struct FNGPUStochasticDraftRequest: Sendable {
    public let params: QWStochasticSelectionParams
    public let proposalSlotBase: Int
    public let journal: QWTensorValue?
    public let journalOffset: Int
    public let repetitionHistoryByRow: [[Int]]

    public init(
        params: QWStochasticSelectionParams,
        proposalSlotBase: Int = 0,
        journal: QWTensorValue? = nil,
        journalOffset: Int = 0,
        repetitionHistoryByRow: [[Int]] = []
    ) {
        self.params = params
        self.proposalSlotBase = proposalSlotBase
        self.journal = journal
        self.journalOffset = journalOffset
        self.repetitionHistoryByRow = repetitionHistoryByRow
    }
}

/// FlashNext tail on the GPU: the final hyper-connection mixer and the LM head.
/// The mixer's down/up and the head stay HQ4 on the GPU (as the pack stores them); the activations are
/// rotated into the Walsh-Hadamard domain instead, so no weight is ever expanded to dense f32.
public final class FNGPUHead {
    public let weight: QWWeightView
    public let vocab: Int, hidden: Int, maxRows: Int
    let mixerDown: QWWeightView, mixerUp: QWWeightView
    let normWeight: QWTensorValue
    let eps: Float
    let width: Int, lowrank: Int, hc: Int

    let xn: QWTensorValue        // f32 [maxRows * width]  normed stream (natural)
    let rotW: QWTensorValue      // f32 [maxRows * width]  rotated stream
    let low: QWTensorValue       // f32 [maxRows * lowrank] silu'd down output (natural)
    let mixed: QWTensorValue     // f32 [maxRows * hidden] mixed hidden
    public var mixedHidden: QWTensorValue { mixed }
    let rotM: QWTensorValue      // f32 [maxRows * hidden] rotated hidden (head input)
    let rotM16: QWTensorValue    // f16 [maxRows * hidden] NAX head verify input
    let logits: QWTensorValue    // f32 [maxRows * vocab]
    let keysHi: QWTensorValue, keysLo: QWTensorValue
    public let token: QWTensorValue     // i32 [maxRows]
    public let selector: QWTokenSelector
    let arena: QWArena
    private var lastRows: Int = 1

    public init(arena: QWArena, hal: QWHal, head: QWWeightView, mixerDown: QWWeightView, mixerUp: QWWeightView,
                normWeight: QWTensorValue, eps: Float, hidden: Int, hc: Int, lowrank: Int,
                maxRows: Int = 2) throws {
        _ = hal
        self.arena = arena
        self.weight = head
        self.mixerDown = mixerDown
        self.mixerUp = mixerUp
        self.normWeight = normWeight
        self.eps = eps
        self.hidden = hidden
        self.hc = hc
        self.lowrank = lowrank
        self.width = hc * hidden
        self.vocab = head.n
        self.maxRows = max(1, maxRows)
        let R = self.maxRows
        let act = arena.activationsRegion()
        xn = try act.allocate(QWTensorShape([R * width], .f32))
        rotW = try act.allocate(QWTensorShape([R * width], .f32))
        low = try act.allocate(QWTensorShape([R * lowrank], .f32))
        mixed = try act.allocate(QWTensorShape([R * hidden], .f32))
        rotM = try act.allocate(QWTensorShape([R * hidden], .f32))
        rotM16 = try act.allocate(QWTensorShape([R * hidden], .f16))
        logits = try act.allocate(QWTensorShape([R * head.n], .f32))
        let slots = QWGemm.blockArgmaxSlots(head.n)
        keysHi = try act.allocate(QWTensorShape([R * slots], .i32))
        keysLo = try act.allocate(QWTensorShape([R * slots], .i32))
        token = try act.allocate(QWTensorShape([R], .i32))
        selector = try QWTokenSelector(
            vocabLimit: head.n,
            allocator: act,
            vocabulary: head.n,
            maxRows: R
        )
    }

    /// Runs only the final HC mixer (`norm + down + upMix`) into `mixed` and `rotM` without touching `logits`/`token`.
    public func encodeMixerOnly(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        stream: QWTensorValue,
        inInject: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? = nil,
        rows: Int = 1,
        selectRowFrom: (verified: QWTensorValue, draft: QWTensorValue, totalRows: Int)? = nil,
        onDownComplete: ((any MTLComputeCommandEncoder) throws -> Void)? = nil
    ) throws {
        precondition(rows >= 1 && rows <= maxRows)
        let scale = Float(hc)
        if mixerDown.containerKind == .bf16 || mixerUp.containerKind == .bf16 {
            if let inj = inInject {
                try QWGemm.encodeFnHCInjectNorm(enc, hal: hal, base: inj.base, src: inj.src, inj: inj.scale,
                                                xOut: stream, weight: normWeight, xn: xn,
                                                rows: rows, width: width, hidden: hidden, eps: eps)
            } else {
                try QWGemm.encodeFnHCNorm(enc, hal: hal, x: stream, weight: normWeight, xn: xn,
                                          rows: rows, width: width, hidden: hidden, eps: eps)
            }
            enc.memoryBarrier(scope: .buffers)
            try QWGemmFP.encodeBF16(
                enc, hal: hal,
                weight: QWGemmFP.BF16Bank(weights: mixerDown.blocks, n: mixerDown.n, k: mixerDown.k),
                x: QWFPBufferSlice(xn), y: QWFPBufferSlice(low),
                m: rows, inDtype: .f32, outDtype: .f32)
            enc.memoryBarrier(scope: .buffers)
            try QWGemm.encodeFnHCLowEpilogue(enc, hal: hal, yLow: low, rows: rows,
                                             lowrank: mixerDown.n, scale: scale, out16: nil)
            enc.memoryBarrier(scope: .buffers)
            try QWGemmFP.encodeBF16(
                enc, hal: hal,
                weight: QWGemmFP.BF16Bank(weights: mixerUp.blocks, n: mixerUp.n, k: mixerUp.k),
                x: QWFPBufferSlice(low), y: QWFPBufferSlice(rotW),
                m: rows, inDtype: .f32, outDtype: .f32)
            enc.memoryBarrier(scope: .buffers)
            try onDownComplete?(enc)
            try QWGemm.encodeFnHCMixRot(enc, hal: hal, gate: rotW, xn: xn, mixed: mixed, rotMixed: rotM,
                                        rows: rows, hidden: hidden, hc: hc,
                                        applySigmoid: true, skipRot32: false)
            enc.memoryBarrier(scope: .buffers)
            return
        }
        let fusedDown = (selectRowFrom == nil && rows <= 8)
            ? try QWGemm.encodeFnHCNormDownInjectDecode(
                enc, hal: hal, downWeight: mixerDown,
                x: inInject?.base ?? stream, src: inInject?.src, inj: inInject?.scale,
                xOut: inInject != nil ? stream : nil, normWeight: normWeight, xn: xn, yLow: low,
                injWeight: normWeight, yInj: low, width: width, hidden: hidden, eps: eps,
                hc: 0, scale: scale, rows: rows
            )
            : false
        if !fusedDown {
            if let sel = selectRowFrom, let inj = inInject, rows == 1 {
                try QWGemm.encodeFnHCInjectNormRotSel(enc, hal: hal, base: inj.base, src: inj.src, inj: inj.scale,
                                                      xOut: stream, weight: normWeight, xn: xn, rot: rotW,
                                                      verifiedTok: sel.verified, draftTok: sel.draft,
                                                      width: width, hidden: hidden, eps: eps,
                                                      totalRows: sel.totalRows)
            } else if let inj = inInject {
                try QWGemm.encodeFnHCInjectNormRot(enc, hal: hal, base: inj.base, src: inj.src, inj: inj.scale,
                                                   xOut: stream, weight: normWeight, xn: xn, rot: rotW,
                                                   rows: rows, width: width, hidden: hidden, eps: eps)
            } else {
                try QWGemm.encodeFnHCNormRot(enc, hal: hal, x: stream, weight: normWeight, xn: xn, rot: rotW,
                                             rows: rows, width: width, hidden: hidden, eps: eps)
            }
            enc.memoryBarrier(scope: .buffers)
            try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: mixerDown, x: rotW, y: low, rows: rows, epi: 1, scale: scale)
        }
        enc.memoryBarrier(scope: .buffers)
        try onDownComplete?(enc)
        try QWGemm.encodeFnHCUpMixRot(enc, hal: hal, upWeight: mixerUp, hcLow: low, xn: xn,
                                      mixed: mixed, rotMixed: rotM, rows: rows, hidden: hidden, hc: hc)
        enc.memoryBarrier(scope: .buffers)
    }

    /// Captures canonical `tap == numLayers` (`head.mixed`) over arbitrary row counts in `maxRows` chunks.
    public func encodeCaptureMixedTaps(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        tapSink: QWTapCaptureSink,
        slot: Int,
        stream: QWTensorValue,
        deferredInject: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)?,
        srcRowOffset: Int,
        dstRowOffset: Int,
        rows: Int
    ) throws {
        guard rows > 0, slot >= 0 else { return }
        var r0 = 0
        while r0 < rows {
            let m = min(maxRows, rows - r0)
            let sRow = srcRowOffset + r0
            let streamSlice = stream.slice(byteOffset: sRow * width * 4, count: m * width, dtype: .f32)
            let chunkInj: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? = deferredInject.map { inj in
                (inj.base.slice(byteOffset: sRow * width * 4, count: m * width, dtype: .f32),
                 inj.src.slice(byteOffset: sRow * hidden * 4, count: m * hidden, dtype: .f32),
                 inj.scale.slice(byteOffset: sRow * hc * 4, count: m * hc, dtype: .f32))
            }
            try encodeMixerOnly(enc, hal: hal, stream: streamSlice, inInject: chunkInj, rows: m)
            tapSink.encodeCaptureHCTargetHidden(
                enc, base: mixed, srcRowOffset: 0, dstRowOffset: dstRowOffset + r0,
                rows: m, slot: slot, hc: 1, deferredInject: nil
            )
            r0 += m
            if r0 < rows { enc.memoryBarrier(scope: .buffers) }
        }
    }

    internal static func canUseNaxHead(hal: QWHal, weight: QWWeightView, rows: Int) -> Bool {
        let minRows = (hal.caps.isMetal4TensorCapable && !weight.isSHVQ) ? 2 : 5
        guard rows >= minRows, weight.k >= 512, weight.k % 64 == 0, weight.containerKind != .bf16 else {
            return false
        }
        let useNAX = hal.caps.isMetal4TensorCapable
        guard useNAX || (hal.caps.supportsSimdgroupMMA && !weight.isSHVQ && weight.n >= 32768) else {
            return false
        }
        return weight.isIncumbentContainer
            || QWGemmAQ.naxF32KernelName(bits: weight.bits, group: weight.groupSize,
                                         isSHVQ: weight.isSHVQ, useNAX: useNAX) != nil
    }

    internal static func prefersSinglePassStochasticArgmax(
        hal: QWHal, weight: QWWeightView, rows: Int, allowSinglePassArgmax: Bool
    ) -> Bool {
        let maxPair = QWGemm.f32V4MaxPairRows(hal: hal, weight: weight)
        let minRows = hal.caps.isMetal4TensorCapable ? 2 : 5
        return allowSinglePassArgmax && !weight.isSHVQ && !weight.isInt8NAX && !weight.isSWAR && rows <= 8
            && (rows >= minRows || (rows > maxPair && weight.bits >= 8))
    }

    private func encodeHeadLogitsNax(_ enc: any MTLComputeCommandEncoder, hal: QWHal, rows: Int) throws {
        let x16 = rotM16.slice(byteOffset: 0, count: rows * hidden, dtype: .f16)
        try QWGemm.encodeCast(enc, hal: hal, x32: rotM, y16: x16, count: rows * hidden)
        enc.memoryBarrier(scope: .buffers)
        try QWGemm.encodeNaxF32(enc, hal: hal, weight: weight, x16: x16, y16: x16, y32: logits, rows: rows)
    }

    private func encodeStochasticLogits(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        activeLogits: QWTensorValue, rows: Int, allowSinglePassArgmax: Bool
    ) throws {
        let softcap = hal.geometry.finalLogitSoftcapping ?? 0.0
        let logitScale = hal.geometry.logitOutputMultiplier
        if weight.containerKind == .bf16 {
            try QWGemmFP.encodeBF16(
                enc, hal: hal,
                weight: QWGemmFP.BF16Bank(weights: weight.blocks, n: weight.n, k: weight.k),
                x: QWFPBufferSlice(mixed), y: QWFPBufferSlice(activeLogits),
                m: rows, inDtype: .f32, outDtype: .f32
            )
            if softcap > 0 || logitScale != 1.0 {
                enc.memoryBarrier(scope: .buffers)
                try QWHead.encodeSoftcapF32(enc, hal: hal, logits: activeLogits,
                                            count: rows * vocab, softcap: softcap, logitScale: logitScale)
            }
        } else if weight.isSWAR {
            try QWGemmSWAR.encodeProjection(
                enc, hal: hal, weight: weight, x: rotM, y: activeLogits, rows: rows,
                logitScale: logitScale, softcap: softcap
            )
        } else if weight.isInt8NAX {
            try QWGemmW4A8.encodeProjection(
                enc, hal: hal, weight: weight, x: weight.isRotated ? rotM : mixed, y: activeLogits, rows: rows,
                logitScale: logitScale, softcap: softcap
            )
        } else if Self.canUseNaxHead(hal: hal, weight: weight, rows: rows) {
            try encodeHeadLogitsNax(enc, hal: hal, rows: rows)
            if softcap > 0 || logitScale != 1.0 {
                enc.memoryBarrier(scope: .buffers)
                try QWHead.encodeSoftcapF32(enc, hal: hal, logits: activeLogits,
                                            count: rows * vocab, softcap: softcap, logitScale: logitScale)
            }
        } else if Self.prefersSinglePassStochasticArgmax(
            hal: hal, weight: weight, rows: rows, allowSinglePassArgmax: allowSinglePassArgmax
        ) {
            try QWGemm.encodeHQ4F32V4Argmax(
                enc, hal: hal, weight: weight, x: rotM, y: logits,
                keysHi: keysHi, keysLo: keysLo, rows: rows, writeLogits: true)
            if softcap > 0 || logitScale != 1.0 {
                enc.memoryBarrier(scope: .buffers)
                try QWHead.encodeSoftcapF32(enc, hal: hal, logits: activeLogits,
                                            count: rows * vocab, softcap: softcap, logitScale: logitScale)
            }
        } else {
            try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: weight, x: rotM, y: logits, rows: rows)
            if softcap > 0 || logitScale != 1.0 {
                enc.memoryBarrier(scope: .buffers)
                try QWHead.encodeSoftcapF32(enc, hal: hal, logits: activeLogits,
                                            count: rows * vocab, softcap: softcap, logitScale: logitScale)
            }
        }
    }

    /// The final mixer + LM head + argmax (or stochastic LC verify / draft selection) for `rows` streams.
    public func encode(_ enc: any MTLComputeCommandEncoder, hal: QWHal, stream: QWTensorValue,
                       inInject: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? = nil,
                       rows: Int = 1,
                       selectRowFrom: (verified: QWTensorValue, draft: QWTensorValue, totalRows: Int)? = nil,
                       variational: QWVariationalAcceptance? = nil,
                       stochasticVerify: FNGPUStochasticVerifyRequest? = nil,
                       stochasticDraft: FNGPUStochasticDraftRequest? = nil,
                       writeLogits: Bool = true,
                       onDownComplete: ((any MTLComputeCommandEncoder) throws -> Void)? = nil,
                       onMixerComplete: ((any MTLComputeCommandEncoder) throws -> Void)? = nil) throws {
        precondition(rows >= 1 && rows <= maxRows)
        lastRows = rows
        try encodeMixerOnly(
            enc, hal: hal, stream: stream, inInject: inInject, rows: rows,
            selectRowFrom: selectRowFrom, onDownComplete: onDownComplete
        )
        try onMixerComplete?(enc)
        let activeLogits = logits.slice(byteOffset: 0, count: rows * vocab, dtype: .f32)
        if let sv = stochasticVerify {
            try encodeStochasticLogits(enc, hal: hal, activeLogits: activeLogits, rows: rows, allowSinglePassArgmax: true)
            enc.memoryBarrier(scope: .buffers)
            try selector.encodeStochasticVerifyLC(
                enc, hal: hal, logits: activeLogits,
                draftProposals: sv.draftProposals,
                draftCount: sv.draftCount,
                params: sv.params,
                draftProposalSlotBase: sv.draftProposalSlotBase,
                repetitionHistoryByRow: sv.repetitionHistoryByRow,
                deviceRepetition: sv.deviceRepetition
            )
            enc.memoryBarrier(scope: .buffers)
            let copy = try hal.pipeline("qwg_verify_copy")
            enc.setComputePipelineState(copy)
            selector.verifyResolvedTokens.slice(byteOffset: 0, count: rows, dtype: .i32).bind(enc, index: 0)
            token.slice(byteOffset: 0, count: rows, dtype: .i32).bind(enc, index: 1)
            var countU = UInt32(rows)
            enc.setBytes(&countU, length: 4, index: 2)
            enc.dispatchThreads(MTLSize(width: rows, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(32, rows), height: 1, depth: 1))
        } else if let sd = stochasticDraft {
            try encodeStochasticLogits(enc, hal: hal, activeLogits: activeLogits, rows: rows, allowSinglePassArgmax: false)
            enc.memoryBarrier(scope: .buffers)
            try selector.encodeStochasticDraft(
                enc, hal: hal, logits: activeLogits,
                params: sd.params,
                rows: rows,
                proposalSlotBase: sd.proposalSlotBase,
                destination: token,
                journal: sd.journal,
                journalOffset: sd.journalOffset,
                repetitionHistoryByRow: sd.repetitionHistoryByRow
            )
        } else {
            try encodeGreedyOrVariational(
                enc, hal: hal, activeLogits: activeLogits, rows: rows,
                writeLogits: writeLogits, variational: variational
            )
        }
    }

    private func encodeGreedyOrVariational(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        activeLogits: QWTensorValue, rows: Int,
        writeLogits: Bool, variational: QWVariationalAcceptance?
    ) throws {
        let softcap = hal.geometry.finalLogitSoftcapping ?? 0.0
        let logitScale = hal.geometry.logitOutputMultiplier
        if weight.containerKind == .bf16 {
            try QWGemmFP.encodeBF16(
                enc, hal: hal,
                weight: QWGemmFP.BF16Bank(weights: weight.blocks, n: weight.n, k: weight.k),
                x: QWFPBufferSlice(mixed), y: QWFPBufferSlice(activeLogits),
                m: rows, inDtype: .f32, outDtype: .f32
            )
            enc.memoryBarrier(scope: .buffers)
            if softcap > 0 || logitScale != 1.0 {
                try QWHead.encodeSoftcapF32(enc, hal: hal, logits: activeLogits,
                                            count: rows * vocab, softcap: softcap, logitScale: logitScale)
                enc.memoryBarrier(scope: .buffers)
            }
            if let v = variational, v.margin > 0, rows > 1 {
                let slots = QWHead.argmaxSlots(vocab)
                let psoAmax = try hal.pipeline("qwg_mtp_argmax_target_checked")
                enc.setComputePipelineState(psoAmax)
                enc.bindTensors(activeLogits, keysHi, keysLo, startIndex: 0)
                enc.setUInt32s(vocab, startIndex: 3)
                enc.dispatchThreadgroups(MTLSize(width: slots, height: rows, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: keysHi, keysLo: keysLo,
                                           token: token, slots: slots, rows: rows, variational: v)
            } else {
                try selector.encodeGreedyBatched(
                    enc, hal: hal, logits: activeLogits, rows: rows,
                    ordering: .shippingTarget, destination: token
                )
            }
        } else if weight.isSWAR {
            let slots = try QWGemmSWAR.encodeHeadStage1Argmax(
                enc, hal: hal, weight: weight, x: rotM,
                y: writeLogits ? activeLogits : nil,
                keysHi: keysHi, keysLo: keysLo, dummyY: token,
                rows: rows, vocabN: vocab, logitScale: logitScale, softcap: softcap
            )
            enc.memoryBarrier(scope: .buffers)
            try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: keysHi, keysLo: keysLo,
                                       token: token, slots: slots, rows: rows,
                                       variational: variational)
        } else if weight.isInt8NAX {
            let slots = try QWGemmW4A8.encodeHeadStage1Argmax(
                enc, hal: hal, weight: weight, x: weight.isRotated ? rotM : mixed,
                y: writeLogits ? activeLogits : nil,
                keysHi: keysHi, keysLo: keysLo, dummyY: token,
                rows: rows, vocabN: vocab, logitScale: logitScale, softcap: softcap
            )
            enc.memoryBarrier(scope: .buffers)
            try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: keysHi, keysLo: keysLo,
                                       token: token, slots: slots, rows: rows,
                                       variational: variational)
        } else {
            let needsPostTransform = (softcap > 0 || logitScale != 1.0)
                && (writeLogits || (variational?.margin ?? 0) > 0)
            if needsPostTransform {
                try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: weight, x: rotM, y: logits, rows: rows)
                enc.memoryBarrier(scope: .buffers)
                try QWHead.encodeSoftcapF32(enc, hal: hal, logits: activeLogits,
                                            count: rows * vocab, softcap: softcap, logitScale: logitScale)
                enc.memoryBarrier(scope: .buffers)
                let slots = QWHead.argmaxSlots(vocab)
                let psoAmax = try hal.pipeline("qwg_mtp_argmax_target_checked")
                enc.setComputePipelineState(psoAmax)
                enc.bindTensors(activeLogits, keysHi, keysLo, startIndex: 0)
                enc.setUInt32s(vocab, startIndex: 3)
                enc.dispatchThreadgroups(MTLSize(width: slots, height: rows, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: keysHi, keysLo: keysLo,
                                           token: token, slots: slots, rows: rows,
                                           variational: variational)
            } else {
                try QWGemm.encodeHQ4F32V4Argmax(enc, hal: hal, weight: weight, x: rotM, y: logits,
                                                keysHi: keysHi, keysLo: keysLo, rows: rows,
                                                writeLogits: writeLogits)
                enc.memoryBarrier(scope: .buffers)
                try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: keysHi, keysLo: keysLo,
                                           token: token, slots: QWGemm.blockArgmaxSlots(vocab), rows: rows,
                                           variational: variational)
            }
        }
    }

    /// The argmax token id of the last encoded row (read after the command buffer completes).
    public func argmaxToken() -> Int {
        Int(arena.read(token, as: Int32.self, count: lastRows)[lastRows - 1])
    }

    /// All `count` argmax token ids (row 0 ..< count) from the last multi-row encode.
    public func argmaxTokens(count: Int) -> [Int] {
        arena.read(token, as: Int32.self, count: count).map(Int.init)
    }

    /// The f32 logits for `row` (host read of the GPU buffer).
    public func readLogits(row: Int = 0) -> [Float] {
        let slice = row == 0
            ? logits
            : logits.slice(byteOffset: row * vocab * 4, count: vocab, dtype: .f32)
        return arena.read(slice, as: Float.self, count: vocab)
    }
}
