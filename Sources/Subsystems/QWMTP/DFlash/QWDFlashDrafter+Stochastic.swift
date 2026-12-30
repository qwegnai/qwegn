// QWDFlashDrafter+Stochastic.swift — Stochastic Gumbel proposal selection for DFlash 2.

import Foundation
import Metal
import QWAlloc
import QWCore
import QWHead
import QWHAL

public struct QWDFlashStochasticSelection: Sendable, Equatable {
    public let temperature: Float
    public let topK: Int
    public let topP: Float
    public let seed: UInt64
    public let philoxOffsetBase: UInt64

    public init(temperature: Float, topK: Int, topP: Float, seed: UInt64, philoxOffsetBase: UInt64) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.seed = seed
        self.philoxOffsetBase = philoxOffsetBase
    }
}

extension QWDFlashDrafter {
    struct DFlashStochasticSelectorP {
        var anchorToken: Int32
        var draftCount: UInt32
        var topK: UInt32
        var vocab: UInt32
        var softcap: Float
        var softcapMode: UInt32
        var rank: UInt32
        var codebookVocab: UInt32
        var temperature: Float
        var filterTopK: UInt32
        var filterTopP: Float
        var seedHi: UInt32
        var seedLo: UInt32
        var philoxBaseLo: UInt32
        var philoxBaseHi: UInt32
        var reserved: UInt32
    }

    func encodeStochasticSelector(
        _ enc: any MTLComputeCommandEncoder,
        hiddenProj: QWTensorValue,
        predBook: QWTensorValue,
        succBook: QWTensorValue,
        proposalBuffers: QWSparseProposalBuffers,
        anchorToken: Int,
        draftCount: Int,
        topK: Int,
        vocabRows: Int,
        codebookVocab: Int,
        rank: Int,
        selection: QWDFlashStochasticSelection
    ) {
        var params = DFlashStochasticSelectorP(
            anchorToken: Int32(anchorToken),
            draftCount: UInt32(draftCount),
            topK: UInt32(topK),
            vocab: UInt32(vocabRows),
            softcap: config.finalLogitSoftcapping,
            softcapMode: config.selectorSoftcapMode.rawValue,
            rank: UInt32(rank),
            codebookVocab: UInt32(codebookVocab),
            temperature: max(selection.temperature, 1e-6),
            filterTopK: UInt32(selection.topK > 0 ? min(selection.topK, topK) : 0),
            filterTopP: selection.topP,
            seedHi: UInt32(truncatingIfNeeded: selection.seed >> 32),
            seedLo: UInt32(truncatingIfNeeded: selection.seed),
            philoxBaseLo: UInt32(truncatingIfNeeded: selection.philoxOffsetBase),
            philoxBaseHi: UInt32(truncatingIfNeeded: selection.philoxOffsetBase >> 32),
            reserved: 0
        )
        enc.setComputePipelineState(psoSelectorStochastic)
        hiddenProj.bind(enc, index: 0)
        unaryOut.bind(enc, index: 1)
        candidatesOut.bind(enc, index: 2)
        predBook.bind(enc, index: 3)
        succBook.bind(enc, index: 4)
        draftTokensOut.bind(enc, index: 5)
        proposalBuffers.proposalHeaders.bind(enc, index: 6)
        proposalBuffers.proposalIds.bind(enc, index: 7)
        proposalBuffers.proposalProbs.bind(enc, index: 8)
        enc.setBytes(&params, length: MemoryLayout<DFlashStochasticSelectorP>.stride, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Encodes a complete GPU stochastic DFlash proposal into a caller-owned compute encoder.
    public func encodeProposeStochastic(
        _ enc: any MTLComputeCommandEncoder,
        slot: QWDFlashSessionSlot,
        cacheOffset: Int,
        pendingToken: Int,
        draftCount: Int,
        selection: QWDFlashStochasticSelection,
        draftVocab: Int? = nil,
        targetVocab: Int? = nil,
        headStorage: QWHeadStorage? = nil,
        encodeHeadLogits: (_ enc: any MTLComputeCommandEncoder, _ xRot16: QWTensorValue, _ xNorm16: QWTensorValue,
                           _ xRot32: QWTensorValue?, _ yLogits32: QWTensorValue, _ rows: Int, _ vocabRows: Int) throws -> Void,
        encodeAnchorMaskEmbed: (_ enc: any MTLComputeCommandEncoder, _ propX32: QWTensorValue,
                                _ anchorToken: Int, _ maskToken: Int, _ rows: Int) throws -> Void,
        preContextUpdate: (slot: QWDFlashSessionSlot, startPosition: Int, totalCount: Int)? = nil
    ) throws {
        guard stochasticProposalBuffers != nil else {
            throw QWDFlashError.state("QWDFlashDrafter: GPU stochastic selector requires proposal buffers")
        }
        try withoutActuallyEscaping(encodeAnchorMaskEmbed) { anchorEmbed in
            try encodeProposeBody(
                enc, slot: slot, cacheOffset: cacheOffset, pendingToken: pendingToken,
                draftCount: draftCount, draftVocab: draftVocab, targetVocab: targetVocab,
                headStorage: headStorage, encodeHeadLogits: encodeHeadLogits,
                encodeAnchorMaskEmbed: anchorEmbed, stochastic: nil,
                stochasticGPU: selection, preEncode: nil, preContextUpdate: preContextUpdate
            )
        }
    }

    /// Enqueues a GPU stochastic DFlash proposal CB and blits `draftTokensOut` into `journalBuffer`.
    public func enqueueStochasticPropose(
        hal: QWHal,
        slot: QWDFlashSessionSlot,
        cacheOffset: Int,
        pendingToken: Int,
        draftCount: Int,
        selection: QWDFlashStochasticSelection,
        draftVocab: Int? = nil,
        targetVocab: Int? = nil,
        headStorage: QWHeadStorage? = nil,
        encodeHeadLogits: (_ enc: any MTLComputeCommandEncoder, _ xRot16: QWTensorValue, _ xNorm16: QWTensorValue,
                           _ xRot32: QWTensorValue?, _ yLogits32: QWTensorValue, _ rows: Int, _ vocabRows: Int) throws -> Void,
        encodeAnchorMaskEmbed: (_ enc: any MTLComputeCommandEncoder, _ propX32: QWTensorValue,
                                _ anchorToken: Int, _ maskToken: Int, _ rows: Int) throws -> Void,
        journalBuffer: any MTLBuffer,
        journalByteOffset: Int
    ) throws -> any MTLCommandBuffer {
        guard stochasticProposalBuffers != nil else {
            throw QWDFlashError.state("QWDFlashDrafter: GPU stochastic selector requires proposal buffers")
        }
        guard journalByteOffset >= 0, journalByteOffset % 4 == 0,
              journalByteOffset + draftCount * 4 <= journalBuffer.length,
              journalBuffer !== draftTokensOut.region.buffer else {
            throw QWDFlashError.state("QWDFlashDrafter: invalid async journal destination")
        }
        return try withoutActuallyEscaping(encodeAnchorMaskEmbed) { anchorEmbed in
            try encodeAndCommitPropose(
                hal: hal, slot: slot, cacheOffset: cacheOffset, pendingToken: pendingToken,
                draftCount: draftCount, draftVocab: draftVocab, targetVocab: targetVocab,
                headStorage: headStorage, encodeHeadLogits: encodeHeadLogits,
                encodeAnchorMaskEmbed: anchorEmbed, embedding: nil, stochastic: nil,
                stochasticGPU: selection, preEncode: nil, preContextUpdate: nil,
                journalCopy: (journalBuffer, journalByteOffset)
            )
        }
    }

    /// Runs a synchronous GPU stochastic DFlash proposal and returns drafted token IDs.
    public func proposeStochasticGPU(
        hal: QWHal,
        slot: QWDFlashSessionSlot,
        cacheOffset: Int,
        pendingToken: Int,
        draftCount: Int,
        selection: QWDFlashStochasticSelection,
        draftVocab: Int? = nil,
        targetVocab: Int? = nil,
        headStorage: QWHeadStorage? = nil,
        encodeHeadLogits: (_ enc: any MTLComputeCommandEncoder, _ xRot16: QWTensorValue, _ xNorm16: QWTensorValue,
                           _ xRot32: QWTensorValue?, _ yLogits32: QWTensorValue, _ rows: Int, _ vocabRows: Int) throws -> Void,
        encodeAnchorMaskEmbed: ((_ enc: any MTLComputeCommandEncoder, _ propX32: QWTensorValue,
                                 _ anchorToken: Int, _ maskToken: Int, _ rows: Int) throws -> Void)? = nil,
        embedding: ((Int, QWTensorValue) throws -> Void)? = nil,
        preEncode: ((_ enc: any MTLComputeCommandEncoder) throws -> Void)? = nil,
        preContextUpdate: (slot: QWDFlashSessionSlot, startPosition: Int, totalCount: Int)? = nil,
        completed: ((any MTLCommandBuffer) throws -> Void)? = nil
    ) throws -> [Int] {
        guard stochasticProposalBuffers != nil else {
            throw QWDFlashError.state("QWDFlashDrafter: GPU stochastic selector requires proposal buffers")
        }
        let cb = try encodeAndCommitPropose(
            hal: hal, slot: slot, cacheOffset: cacheOffset, pendingToken: pendingToken,
            draftCount: draftCount, draftVocab: draftVocab, targetVocab: targetVocab,
            headStorage: headStorage, encodeHeadLogits: encodeHeadLogits,
            encodeAnchorMaskEmbed: encodeAnchorMaskEmbed, embedding: embedding, stochastic: nil,
            stochasticGPU: selection, preEncode: preEncode, preContextUpdate: preContextUpdate,
            journalCopy: nil
        )
        cb.waitUntilCompleted()
        guard cb.status == .completed, cb.error == nil else {
            throw hal.annotatedCommandBufferError(cb, context: "QWDFlashDrafter.proposeStochasticGPU")
        }
        try completed?(cb)
        let vocabs = Self.resolveProposalVocabs(
            codebookVocab: config.vocabSize, draftVocab: draftVocab, targetVocab: targetVocab
        )
        return readGreedyDraftTokens(count: draftCount, scoreVocab: vocabs.scoreVocab)
    }

    /// Reads GPU-generated sparse proposals from `stochasticProposalBuffers` for CPU fallback resolution.
    public func readStochasticProposals(
        count: Int, vocabulary: Int
    ) throws -> (drafts: [Int], proposals: [QWSpeculativeRoundResolver.DraftProposal]) {
        guard let bufs = stochasticProposalBuffers else {
            throw QWDFlashError.state("QWDFlashDrafter: stochastic proposal buffers unavailable")
        }
        var drafts: [Int] = []
        var props: [QWSpeculativeRoundResolver.DraftProposal] = []
        drafts.reserveCapacity(count)
        props.reserveCapacity(count)
        for row in 0..<count {
            let sp = try bufs.readSparseProposal(row: row, vocabulary: vocabulary)
            drafts.append(sp.token)
            props.append(.sparse(token: sp.token, ids: sp.ids, probs: sp.probs))
        }
        return (drafts, props)
    }

    static func buildSparseDistribution(
        vocab: Int,
        candidates: [(id: Int, score: Double)],
        temperature: Float
    ) throws -> QWSamplingDistribution {
        let temp = max(Double(temperature), 1e-6)
        let valid = candidates.compactMap { entry -> (id: Int, score: Double)? in
            guard (0..<vocab).contains(entry.id), entry.id != 0x7fff_ffff else { return nil }
            let score = entry.score.isFinite ? max(entry.score, -1e30) : -1e30
            return (entry.id, score)
        }
        guard let maxScore = valid.map(\.score).max() else {
            return try QWSamplingDistribution.sparse(vocabulary: vocab, ids: [0], weights: [1.0])
        }
        var ids: [Int] = []
        var weights: [Double] = []
        for entry in valid {
            let w = exp((entry.score - maxScore) / temp)
            if w.isFinite && w > 0 {
                ids.append(entry.id)
                weights.append(w)
            }
        }
        if ids.isEmpty {
            ids = [valid[0].id]
            weights = [1.0]
        }
        return try QWSamplingDistribution.sparse(vocabulary: vocab, ids: ids, weights: weights)
    }

    private static func scoreSelectorRow(
        pos: Int,
        pred: Int,
        rank: Int,
        topK: Int,
        scoreVocab: Int,
        cap: Float,
        softcapMode: QWDFlashConfig.SelectorSoftcapMode,
        hPtr: UnsafePointer<Float>?,
        pBook: UnsafePointer<UInt16>?,
        sBook: UnsafePointer<UInt16>?,
        uPtr: UnsafePointer<Float>,
        cPtr: UnsafePointer<Int32>,
        rankScratch: inout [Float],
        out: inout [(id: Int, score: Double)]
    ) {
        out.removeAll(keepingCapacity: true)
        @inline(__always) func applySoftcap(_ x: Float) -> Float {
            guard cap > 0 else { return x }
            return cap * tanhf(min(15.0, max(-15.0, x / cap)))
        }
        @inline(__always) func bf16(_ bits: UInt16) -> Float {
            Float(bitPattern: UInt32(bits) << 16)
        }
        let useEdge = rank > 0 && hPtr != nil && pBook != nil && sBook != nil
        if useEdge, let hPtr, let pBook {
            if rankScratch.count < rank { rankScratch = [Float](repeating: 0, count: rank) }
            let hBase = pos * rank
            let pBase = pred * rank
            for r in 0..<rank {
                rankScratch[r] = bf16(pBook[pBase + r]) * hPtr[hBase + r]
            }
        }
        let uBase = pos * 16
        for k in 0..<topK {
            let rawCand = Int(cPtr[uBase + k])
            guard (0..<scoreVocab).contains(rawCand), rawCand != 0x7fff_ffff else { continue }
            var edge: Float = 0
            if useEdge, let sBook {
                let sBase = rawCand * rank
                for r in 0..<rank {
                    edge += rankScratch[r] * bf16(sBook[sBase + r])
                }
            }
            var u = uPtr[uBase + k]
            if softcapMode == .beforeCorrection && cap > 0 { u = applySoftcap(u) }
            var scoreF = u + edge
            if softcapMode == .afterCorrection && cap > 0 { scoreF = applySoftcap(scoreF) }
            out.append((rawCand, Double(scoreF)))
        }
    }

    /// Reads top conditional `(token, prob)` candidates at draft `pos` conditioned on `predecessorToken`.
    @discardableResult
    public func readConditionalCandidates(
        position pos: Int,
        predecessorToken: Int,
        maxCandidates: Int,
        validVocab: Int? = nil,
        into out: inout [(token: Int, prob: Float)],
        rankScratch: inout [Float],
        scoreScratch: inout [(id: Int, score: Double)]
    ) -> Bool {
        out.removeAll(keepingCapacity: true)
        let maxPos = unaryOut.shape.elementCount / 16
        guard pos >= 0, pos < maxPos, maxCandidates > 0 else { return false }
        let topK = max(1, min(16, config.selectorTopK))
        let R = config.selectorRank
        let vocabs = Self.resolveProposalVocabs(
            codebookVocab: config.vocabSize, draftVocab: validVocab, targetVocab: nil
        )
        let pred = Self.clampToken(predecessorToken, vocab: vocabs.codebookVocab)
        let cBuf = candidatesOut.region.buffer
        let cPtr = cBuf.contents().advanced(by: candidatesOut.region.base + candidatesOut.offset)
            .assumingMemoryBound(to: Int32.self)
        let probDiscount: Double
        if let bs = dspineScratch {
            let maxDSpinePos = min(bs.refineTable.shape.elementCount / 256, candidatesOut.shape.elementCount / 16)
            guard pos < maxDSpinePos else { return false }
            probDiscount = 1.0
            let softcap = Double(effectiveRefineSoftcap)
            let logitScale = Double(config.logitOutputMultiplier)
            let tBuf = bs.refineTable.region.buffer
            let tPtr = tBuf.contents().advanced(by: bs.refineTable.region.base + bs.refineTable.offset)
                .assumingMemoryBound(to: Float.self)
            scoreScratch.removeAll(keepingCapacity: true)
            let foundSender: Bool = withExtendedLifetime((tBuf, cBuf)) {
                let senderIdx: Int
                if pos == 0 {
                    senderIdx = 0
                } else {
                    let prevBase = (pos - 1) * 16
                    guard let hit = (0..<topK).first(where: { Int(cPtr[prevBase + $0]) == pred }) else {
                        return false
                    }
                    senderIdx = hit
                }
                let rowBase = (pos * 16 + senderIdx) * 16
                for k in 0..<topK {
                    let cand = Int(cPtr[pos * 16 + k])
                    guard (0..<vocabs.scoreVocab).contains(cand), cand != 0x7fff_ffff else { continue }
                    var s = Double(tPtr[rowBase + k])
                    guard s.isFinite else { continue }
                    if logitScale != 1.0 { s *= logitScale }
                    if softcap > 0 { s = softcap * tanh(max(-15.0, min(15.0, s / softcap))) }
                    guard s.isFinite else { continue }
                    scoreScratch.append((cand, s))
                }
                return !scoreScratch.isEmpty
            }
            guard foundSender else { return false }
        } else {
            probDiscount = 0.92
            let uBuf = unaryOut.region.buffer
            let uPtr = uBuf.contents().advanced(by: unaryOut.region.base + unaryOut.offset)
                .assumingMemoryBound(to: Float.self)
            let hPtr = hiddenProjOut.map {
                $0.region.buffer.contents().advanced(by: $0.region.base + $0.offset).assumingMemoryBound(to: Float.self)
            }
            let pBook = predecessorCodebook.map {
                $0.region.buffer.contents().advanced(by: $0.region.base + $0.offset).assumingMemoryBound(to: UInt16.self)
            }
            let sBook = successorCodebook.map {
                $0.region.buffer.contents().advanced(by: $0.region.base + $0.offset).assumingMemoryBound(to: UInt16.self)
            }
            withExtendedLifetime((uBuf, cBuf, hiddenProjOut?.region.buffer, predecessorCodebook?.region.buffer, successorCodebook?.region.buffer)) {
                Self.scoreSelectorRow(
                    pos: pos, pred: pred, rank: R, topK: topK, scoreVocab: vocabs.scoreVocab,
                    cap: config.finalLogitSoftcapping, softcapMode: config.selectorSoftcapMode,
                    hPtr: hPtr, pBook: pBook, sBook: sBook, uPtr: uPtr, cPtr: cPtr,
                    rankScratch: &rankScratch, out: &scoreScratch
                )
            }
        }
        guard !scoreScratch.isEmpty else { return false }
        var maxScore = -Double.greatestFiniteMagnitude
        for entry in scoreScratch where entry.score.isFinite {
            if entry.score > maxScore { maxScore = entry.score }
        }
        guard maxScore.isFinite else { return false }
        var sumExp = 0.0
        for entry in scoreScratch where entry.score.isFinite {
            sumExp += exp(entry.score - maxScore)
        }
        guard sumExp > 0 else { return false }
        scoreScratch.sort { $0.score > $1.score }
        for entry in scoreScratch {
            guard out.count < maxCandidates else { break }
            if out.contains(where: { $0.token == entry.id }) { continue }
            let rawP = entry.score.isFinite ? (exp(entry.score - maxScore) / sumExp) : 0.0
            let p = Float(min(0.99, max(0.005, rawP * probDiscount)))
            out.append((entry.id, p))
        }
        return !out.isEmpty
    }

    func selectStochastic(
        temperature: Float,
        stream: QWMTPRandomStream,
        anchorToken: Int,
        draftCount: Int,
        topK: Int,
        validVocab: Int? = nil,
        distributionVocab: Int? = nil
    ) throws -> (drafts: [Int], proposals: [QWMTPGumbelProposal]) {
        guard let hiddenProjOut, let predecessorCodebook, let successorCodebook else {
            throw QWDFlashError.state("QWDFlashDrafter: missing CandidateSelector buffers")
        }
        let R = config.selectorRank
        let vocabs = Self.resolveProposalVocabs(
            codebookVocab: config.vocabSize, draftVocab: validVocab, targetVocab: distributionVocab
        )
        let codebookVocab = vocabs.codebookVocab
        let distVocab = vocabs.distributionVocab
        let scoreVocab = vocabs.scoreVocab
        let hBuf = hiddenProjOut.region.buffer
        let uBuf = unaryOut.region.buffer
        let cBuf = candidatesOut.region.buffer
        let pBuf = predecessorCodebook.region.buffer
        let sBuf = successorCodebook.region.buffer
        let hPtr = hBuf.contents()
            .advanced(by: hiddenProjOut.region.base + hiddenProjOut.offset)
            .assumingMemoryBound(to: Float.self)
        let uPtr = uBuf.contents()
            .advanced(by: unaryOut.region.base + unaryOut.offset)
            .assumingMemoryBound(to: Float.self)
        let cPtr = cBuf.contents()
            .advanced(by: candidatesOut.region.base + candidatesOut.offset)
            .assumingMemoryBound(to: Int32.self)
        let pBook = pBuf.contents()
            .advanced(by: predecessorCodebook.region.base + predecessorCodebook.offset)
            .assumingMemoryBound(to: UInt16.self)
        let sBook = sBuf.contents()
            .advanced(by: successorCodebook.region.base + successorCodebook.offset)
            .assumingMemoryBound(to: UInt16.self)

        var pred = Self.clampToken(anchorToken, vocab: codebookVocab)
        var drafts: [Int] = []
        var proposals: [QWMTPGumbelProposal] = []
        var rankScratch = [Float](repeating: 0, count: R)
        var scored: [(id: Int, score: Double)] = []
        scored.reserveCapacity(topK)
        for pos in 0..<draftCount {
            withExtendedLifetime((hBuf, uBuf, cBuf, pBuf, sBuf)) {
                Self.scoreSelectorRow(
                    pos: pos, pred: pred, rank: R, topK: topK, scoreVocab: scoreVocab,
                    cap: config.finalLogitSoftcapping, softcapMode: config.selectorSoftcapMode,
                    hPtr: hPtr, pBook: pBook, sBook: sBook, uPtr: uPtr, cPtr: cPtr,
                    rankScratch: &rankScratch, out: &scored
                )
            }
            let dist = try Self.buildSparseDistribution(vocab: distVocab, candidates: scored, temperature: temperature)
            let proposal = try stream.sampleGumbelProposal(dist)
            let tok = Self.clampToken(proposal.token, vocab: scoreVocab)
            pred = tok
            drafts.append(tok)
            proposals.append(proposal)
        }
        return (drafts, proposals)
    }
}
