// QWDFlashDrafter+Stochastic.swift — Stochastic Gumbel proposal selection for DFlash 2.

import Foundation
import Metal
import QWAlloc
import QWCore
import QWHead

extension QWDFlashDrafter {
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
        let uBuf = unaryOut.region.buffer
        let cBuf = candidatesOut.region.buffer
        let uPtr = uBuf.contents().advanced(by: unaryOut.region.base + unaryOut.offset)
            .assumingMemoryBound(to: Float.self)
        let cPtr = cBuf.contents().advanced(by: candidatesOut.region.base + candidatesOut.offset)
            .assumingMemoryBound(to: Int32.self)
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
            let p = Float(min(0.99, max(0.005, rawP * 0.92)))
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
