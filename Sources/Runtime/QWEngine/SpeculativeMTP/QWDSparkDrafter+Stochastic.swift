// QWDSparkDrafter+Stochastic.swift — Stochastic proposal and QWSpeculativeRoundResolver adapters for DSpark.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHead
import QWHAL
import QWMTP

extension QWDSparkDrafter {
    /// Single-CB GPU stochastic DSpark proposal chaining all `draftLimit` Markov steps on device.
    /// Populates `tokenSelector.proposalBuffers` directly for GPU LC verification.
    /// Returns `(drafts, usedGPU: true)` on success, or `([], false)` when CPU fallback is required.
    func proposeStochasticGPU(
        driver: QWEngineDriver,
        session: QWEngineSession,
        slot: SessionSlot,
        pos0: Int,
        anchorToken: Int,
        requestedDrafts: Int,
        owner: QWStochasticSession,
        copyEmbedRow: ((Int, QWTensorValue) throws -> Void)? = nil,
        completed: ((any MTLCommandBuffer) throws -> Void)? = nil
    ) throws -> (drafts: [Int], usedGPU: Bool) {
        let draftLimit = min(requestedDrafts, config.maxDrafts)
        let effTopK = owner.config.topK > 0 ? min(owner.config.topK, weights.vocab) : weights.vocab
        let isPureTemp = owner.config.topP >= 1.0 && effTopK >= weights.vocab
        guard draftLimit >= 1, !owner.config.isGreedy, !owner.config.hasExplicitSeed,
              owner.config.uniformVersion == .upper24, !isPureTemp else {
            return ([], false)
        }
        let repPen = owner.config.repetitionPenalty
        let baseRecent = repPen != 1.0 ? session.recentGeneratedHistory() : []
        let trunkRows = activeTrunkRows(forDraftLimit: draftLimit)
        try stagePromptTokens(anchorToken: anchorToken, trunkRows: trunkRows, driver: driver, copyEmbedRow: copyEmbedRow)
        guard let cb = hal.makeUnretainedCommandBuffer() else {
            throw QWEngineDriverError.state("DSpark GPU stochastic CB failed")
        }
        try encodeStochasticGPUSteps(
            cb: cb, driver: driver, slot: slot, pos0: pos0, draftLimit: draftLimit,
            effTopK: effTopK, repPen: repPen, baseRecent: baseRecent, owner: owner
        )
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed, cb.error == nil else {
            throw hal.annotatedCommandBufferError(cb, context: "QWDSparkDrafter.proposeStochasticGPU")
        }
        try completed?(cb)

        let confProbs = readConfidenceProbs(count: draftLimit)
        let kStar = (schedulerEnabled && confProbs.count == draftLimit)
            ? confidenceScheduler.optimalDraftCount(confidences: confProbs, fallbackMax: draftLimit)
            : draftLimit
        lastTailConfidence = (schedulerEnabled && kStar > 0 && kStar <= confProbs.count)
            ? confProbs[kStar - 1]
            : nil
        var drafts: [Int] = []
        drafts.reserveCapacity(kStar)
        for j in 0..<kStar {
            let hdr = try tokenSelector.proposalBuffers.readSparseProposal(row: j, vocabulary: weights.vocab).header
            if !hdr.isFinite || hdr.overflow || !hdr.isSparse { return ([], false) }
            drafts.append(hdr.token)
        }
        _ = try owner.stream.reserveDraws(UInt64(kStar))
        return (drafts, true)
    }

    private func stagePromptTokens(
        anchorToken: Int,
        trunkRows: Int,
        driver: QWEngineDriver,
        copyEmbedRow: ((Int, QWTensorValue) throws -> Void)?
    ) throws {
        let B = config.blockSize
        let pPtr = promptToksBuf.contents().assumingMemoryBound(to: Int32.self)
        let seqPtr = tokSeqBuf.contents().assumingMemoryBound(to: Int32.self)
        withExtendedLifetime(promptToksBuf) {
            withExtendedLifetime(tokSeqBuf) {
                pPtr[0] = Int32(anchorToken)
                seqPtr[0] = Int32(anchorToken)
                for i in 1..<B { pPtr[i] = Int32(config.noiseTokenId) }
            }
        }
        if driver.mtpDeviceEmbedding == nil, let copyEmbedRow {
            for r in 0..<min(B, max(1, trunkRows)) {
                let tok = (r == 0) ? anchorToken : config.noiseTokenId
                let rowVal = blkX.slice(byteOffset: r * weights.hidden * 2, count: weights.hidden, dtype: .f16)
                try copyEmbedRow(tok, rowVal)
            }
        }
    }

    private func encodeStochasticGPUSteps(
        cb: any MTLCommandBuffer,
        driver: QWEngineDriver,
        slot: SessionSlot,
        pos0: Int,
        draftLimit: Int,
        effTopK: Int,
        repPen: Float,
        baseRecent: [Int],
        owner: QWStochasticSession
    ) throws {
        let B = config.blockSize
        let trunkRows = activeTrunkRows(forDraftLimit: draftLimit)
        let headRows = trunkRows
        let sampleOff = config.sampleOffset
        let baseSlice = baseLogits.slice(
            byteOffset: sampleOff * weights.vocab * 4,
            count: draftLimit * weights.vocab,
            dtype: .f32
        )
        let tokSeqTV = QWTensorValue(
            region: QWMRegion(buffer: tokSeqBuf, base: 0, length: tokSeqBuf.length),
            offset: 0, shape: QWTensorShape([B + 1], .i32)
        )
        let drawBase = owner.stream.drawsConsumed
        var enc = try makeProposeEncoder(cb)
        do {
            try encodeBlockAndBaseLogits(&enc, cb: cb, driver: driver, slot: slot, pos0: pos0,
                                         trunkRows: trunkRows, headRows: headRows)
            for j in 0..<draftLimit {
                encodeMarkovLogitsStep(enc, baseLogitsSlice: baseSlice, stepIdx: j)
                enc.memoryBarrier(scope: .buffers)
                if let cap = targetGeometry.finalLogitSoftcapping, cap > 0 {
                    try driver.head.encodeSoftcapF32(enc, logits: stepLogits, count: weights.vocab, softcap: cap)
                    enc.memoryBarrier(scope: .buffers)
                }
                if let mm = driver.multimaxParams {
                    try driver.head.encodeMultiMax(enc, logits: stepLogits, params: mm, count: weights.vocab)
                    enc.memoryBarrier(scope: .buffers)
                }
                if schedulerEnabled, weights.confidenceHead != nil {
                    encodeConfidenceDot(enc, stepIdx: j, hiddenRowIdx: sampleOff + j)
                }
                let stepParams = QWStochasticSelectionParams(
                    temperature: owner.config.temperature, topK: effTopK, topP: owner.config.topP,
                    repetitionPenalty: repPen, seed: owner.stream.seed,
                    philoxOffsetBase: drawBase &+ UInt64(j)
                )
                let dstTok = QWTensorValue(
                    region: tokSeqTV.region, offset: (j + 1) * 4, shape: QWTensorShape([1], .i32)
                )
                let devRepStep: (baseHistory: [Int], draftTokens: QWTensorValue, draftOffset: Int, draftCount: Int)? =
                    repPen != 1.0 ? (baseHistory: baseRecent, draftTokens: tokSeqTV, draftOffset: 1, draftCount: j) : nil
                try tokenSelector.encodeStochasticDraft(
                    enc, hal: hal, logits: stepLogits, params: stepParams, rows: 1,
                    proposalSlotBase: j, destination: dstTok, deviceRepetitionStep: devRepStep
                )
                if j + 1 < draftLimit { enc.memoryBarrier(scope: .buffers) }
            }
        } catch {
            enc.endEncoding()
            throw error
        }
        enc.endEncoding()
    }

    private func readConfidenceProbs(count: Int) -> [Float] {
        guard schedulerEnabled, weights.confidenceHead != nil else { return [] }
        let confPtr = confOut.region.buffer.contents().advanced(by: confOut.region.base + confOut.offset)
            .assumingMemoryBound(to: Float.self)
        return withExtendedLifetime(confOut.region.buffer) {
            (0..<count).map { confPtr[$0] }
        }
    }

    func proposeStochastic(
        driver: QWEngineDriver,
        session: QWEngineSession,
        slot: SessionSlot,
        pos0: Int,
        anchorToken: Int,
        requestedDrafts: Int,
        owner: QWStochasticSession,
        copyEmbedRow: ((Int, QWTensorValue) throws -> Void)? = nil,
        completed: ((any MTLCommandBuffer) throws -> Void)? = nil
    ) throws -> (drafts: [Int], proposals: [QWMTPGumbelProposal]) {
        let draftLimit = min(requestedDrafts, config.maxDrafts)
        guard draftLimit >= 1 else { return ([], []) }

        let (dists, drafts, confProbs) = try encodeAndSampleStochasticSteps(
            driver: driver, session: session, slot: slot, pos0: pos0,
            anchorToken: anchorToken, draftLimit: draftLimit,
            owner: owner, copyEmbedRow: copyEmbedRow, completed: completed
        )
        let kStar = (schedulerEnabled && confProbs.count == drafts.count)
            ? confidenceScheduler.optimalDraftCount(confidences: confProbs, fallbackMax: drafts.count)
            : drafts.count
        lastTailConfidence = (schedulerEnabled && kStar > 0 && kStar <= confProbs.count)
            ? confProbs[kStar - 1]
            : nil
        try owner.stream.beginGumbelRound(drafts: kStar, vocabulary: weights.vocab, maxDrafts: 15)
        var proposals: [QWMTPGumbelProposal] = []
        proposals.reserveCapacity(kStar)
        for dist in dists.prefix(kStar) {
            proposals.append(try owner.stream.sampleGumbelProposal(dist))
        }
        return (Array(drafts.prefix(kStar)), proposals)
    }

    private func encodeAndSampleStochasticSteps(
        driver: QWEngineDriver,
        session: QWEngineSession,
        slot: SessionSlot,
        pos0: Int,
        anchorToken: Int,
        draftLimit: Int,
        owner: QWStochasticSession,
        copyEmbedRow: ((Int, QWTensorValue) throws -> Void)?,
        completed: ((any MTLCommandBuffer) throws -> Void)?
    ) throws -> (dists: [QWSamplingDistribution], drafts: [Int], confProbs: [Float]) {
        let trunkRows = activeTrunkRows(forDraftLimit: draftLimit)
        try stagePromptTokens(anchorToken: anchorToken, trunkRows: trunkRows, driver: driver, copyEmbedRow: copyEmbedRow)
        let seqPtr = tokSeqBuf.contents().assumingMemoryBound(to: Int32.self)

        let headRows = trunkRows
        guard let blockCB = hal.makeUnretainedCommandBuffer() else {
            throw QWEngineDriverError.state("DSpark stochastic block CB failed")
        }
        var enc = try makeProposeEncoder(blockCB)
        do {
            try encodeBlockAndBaseLogits(&enc, cb: blockCB, driver: driver, slot: slot, pos0: pos0,
                                         trunkRows: trunkRows, headRows: headRows)
        } catch {
            enc.endEncoding()
            throw error
        }
        enc.endEncoding()
        blockCB.commit()
        blockCB.waitUntilCompleted()
        guard blockCB.status == .completed, blockCB.error == nil else {
            throw hal.annotatedCommandBufferError(blockCB, context: "QWDSparkDrafter.blockForward")
        }
        try completed?(blockCB)

        let previewStream = QWMTPRandomStream(cloning: try owner.stream.frozenState())
        try previewStream.beginGumbelRound(drafts: draftLimit, vocabulary: weights.vocab, maxDrafts: 15)
        var drafts: [Int] = []
        var dists: [QWSamplingDistribution] = []
        var confProbs: [Float] = []
        drafts.reserveCapacity(draftLimit)
        dists.reserveCapacity(draftLimit)
        confProbs.reserveCapacity(draftLimit)

        let sampleOff = config.sampleOffset
        let baseSlice = baseLogits.slice(
            byteOffset: sampleOff * weights.vocab * 4,
            count: draftLimit * weights.vocab,
            dtype: .f32
        )
        let confPtr = confOut.region.buffer.contents().advanced(by: confOut.region.base + confOut.offset)
            .assumingMemoryBound(to: Float.self)

        for j in 0..<draftLimit {
            guard let stepCB = hal.makeUnretainedCommandBuffer(),
                  let stepEnc = stepCB.makeComputeCommandEncoder() else {
                throw QWEngineDriverError.state("DSpark Markov stochastic step encoder failed")
            }
            hal.touchKeepAlive(stepEnc)
            do {
                useResources(on: stepEnc)
                encodeMarkovLogitsStep(stepEnc, baseLogitsSlice: baseSlice, stepIdx: j)
                stepEnc.memoryBarrier(scope: .buffers)
                if let cap = targetGeometry.finalLogitSoftcapping, cap > 0 {
                    try driver.head.encodeSoftcapF32(stepEnc, logits: stepLogits, count: weights.vocab, softcap: cap)
                    stepEnc.memoryBarrier(scope: .buffers)
                }
                if let mm = driver.multimaxParams {
                    try driver.head.encodeMultiMax(stepEnc, logits: stepLogits, params: mm, count: weights.vocab)
                }
                if schedulerEnabled, weights.confidenceHead != nil {
                    encodeConfidenceDot(stepEnc, stepIdx: j, hiddenRowIdx: sampleOff + j)
                }
            } catch {
                stepEnc.endEncoding()
                throw error
            }
            stepEnc.endEncoding()
            stepCB.commit()
            stepCB.waitUntilCompleted()
            guard stepCB.status == .completed, stepCB.error == nil else {
                throw hal.annotatedCommandBufferError(stepCB, context: "QWDSparkDrafter.markovStep")
            }
            try completed?(stepCB)

            let draftHistory = session.activeRepetitionHistory(extraTokens: drafts)
            let dist = try owner.distribution(logits: stepLogits, repetitionHistory: draftHistory)
            let sampled = try previewStream.sampleGumbelProposal(dist)
            drafts.append(sampled.token)
            dists.append(dist)
            withExtendedLifetime(tokSeqBuf) { seqPtr[j + 1] = Int32(sampled.token) }
            if schedulerEnabled, weights.confidenceHead != nil {
                withExtendedLifetime(confOut.region.buffer) { confProbs.append(confPtr[j]) }
            }
        }
        return (dists, drafts, confProbs)
    }
}
