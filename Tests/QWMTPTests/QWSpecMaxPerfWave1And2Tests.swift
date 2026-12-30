// QWSpecMaxPerfWave1And2Tests.swift — Unit & GPU parity tests for Wave 1 (MoE 1-CB
// fusion gate, head-overlapped pre-projected context stride & generation ticket,
// DSpine .concurrent + topK=8 mode 6) and Wave 2 (SHVQ4_G32 draft_lm_head.weight).
import Foundation
import Metal
import XCTest
@testable import QWMTP
import QWAlloc
import QWCore
import QWHAL
import QWHead
import QWQuant

final class QWSpecMaxPerfWave1And2Tests: XCTestCase {
    private static func bf16Bits(_ value: Float) -> UInt16 {
        UInt16(truncatingIfNeeded: (value.bitPattern &+ 0x8000) >> 16)
    }

    private static func makeMoETarget(vocab: Int = 64, hidden: Int = 128) -> QWModelDescriptor {
        QWModelDescriptor(
            family: .qwen38FlashNext, modelType: "qwen4_test",
            capabilities: [.moe],
            hidden: hidden, vocab: vocab,
            denseIntermediate: nil, numLayers: 40,
            layerTypes: (0..<40).map { ($0 + 1) % 4 == 0 ? "full_attention" : "linear_attention" },
            fullAttentionInterval: 4, rmsEps: 1e-6,
            maxPositionEmbeddings: 262_144,
            qHeads: 16, kvHeads: 2, headDim: 128,
            attnOutputGate: false, partialRotaryFactor: 0.25, ropeTheta: 1e7,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil,
            numExperts: 256, expertsPerTok: 8, moeIntermediate: 512,
            sharedExpertIntermediate: 512, expertGateType: nil,
            hcCount: 4, hcLowrank: 128,
            gdnQKHeads: 16, gdnVHeads: 32, gdnHeadDim: 128,
            gdnQKVChannels: 6144, gdnZChannels: 4096, gdnConvKernel: 4,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 1, mtpUseDedicatedEmbeddings: false, eosTokenId: 248_044
        )
    }

    func testMoECostPolicyAdaptiveWindowPredictionRespondsToHighAndLowSurvival() {
        let geom = QWModelGeometry(descriptor: Self.makeMoETarget(vocab: 248_320, hidden: 2048))
        var policy = QWMoECostDraftPolicy(geometry: geom, draftOverheadBytes: 180_000_000.0)
        XCTAssertTrue(policy.isApplicable)
        let kInit = policy.predictedOptimalDraftCount(maxDrafts: 7, minDrafts: 1, contextPosition: 512)
        XCTAssertEqual(policy.shouldFuseAdaptiveSingleCB(maxDrafts: 7, contextPosition: 512), kInit <= 5)
        XCTAssertEqual(policy.shouldFuseAdaptiveSingleCB(maxDrafts: 7, isStochastic: true, contextPosition: 512), kInit <= 5)

        let highProbs = [Float](repeating: 0.95, count: 7)
        for _ in 0..<6 {
            policy.observe(draftProbs: highProbs, verifiedDrafts: 7, accepted: 7)
        }
        XCTAssertGreaterThan(policy.emaStepSurvival, 0.90)
        XCTAssertGreaterThanOrEqual(policy.emaFullWindowRate, 0.72)
        XCTAssertTrue(policy.shouldFuseAdaptiveSingleCB(maxDrafts: 7, contextPosition: 512, qsaPairwiseShared: true))
        XCTAssertTrue(policy.shouldFuseAdaptiveSingleCB(maxDrafts: 7, isStochastic: true, contextPosition: 512, qsaPairwiseShared: true))
        let kHigh = policy.predictedOptimalDraftCount(maxDrafts: 7, minDrafts: 2, contextPosition: 512, qsaPairwiseShared: true)
        XCTAssertEqual(kHigh, 7, "High right-censored survival must predict full window 7")

        let lowProbs = [Float](repeating: 0.30, count: 7)
        policy.observe(draftProbs: lowProbs, verifiedDrafts: kHigh, accepted: 0)
        XCTAssertLessThan(policy.emaFullWindowRate, 0.72)
        let kAfterFork = policy.predictedOptimalDraftCount(maxDrafts: 7, minDrafts: 1, contextPosition: 512, qsaPairwiseShared: true)
        XCTAssertEqual(
            policy.shouldFuseAdaptiveSingleCB(maxDrafts: 7, contextPosition: 512, qsaPairwiseShared: true),
            kAfterFork <= 5,
            "Wide 1-CB fusion (kPred >= 6) must exit immediately when full-window rate drops below 0.72"
        )
        for _ in 0..<7 {
            policy.observe(draftProbs: lowProbs, verifiedDrafts: kHigh, accepted: 0)
        }
        XCTAssertLessThan(policy.emaStepSurvival, 0.35)
        let kLow = policy.predictedOptimalDraftCount(maxDrafts: 7, minDrafts: 2, contextPosition: 512, qsaPairwiseShared: true)
        XCTAssertLessThan(kLow, 7, "Low survival rounds must shrink predicted 1-CB verify window below 7")
        XCTAssertGreaterThanOrEqual(kLow, 2)

        // Verify censorship invariance: all-accept on kLow recovers full window 7 without lock-in!
        for _ in 0..<8 {
            policy.observe(draftProbs: [Float](repeating: 0.95, count: kLow), verifiedDrafts: kLow, accepted: kLow)
        }
        let kRecovered = policy.predictedOptimalDraftCount(maxDrafts: 7, minDrafts: 2, contextPosition: 512, qsaPairwiseShared: true)
        XCTAssertEqual(kRecovered, 7, "Unbiased right-censored survival must recover k=7 from kLow without lock-in")
    }

    func testPreprojectedContextPartialRejectionLayerStrideAndTicketParity() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Requires bare-metal Apple Silicon GPU"
        )
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("spec-wave1-preproj-\(UUID().uuidString)", isDirectory: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        try Self.writeSyntheticTwoLayerDrafter(at: root, isDSpine: true, selectorTopK: 8)

        let H = 128, V = 64
        let geom = QWModelGeometry(descriptor: Self.makeMoETarget(vocab: V, hidden: H))
        let hal = try QWHal(geometry: geom, weightBasis: .rotated)
        let ref = try QWDFlashDrafter(geometry: geom, hal: hal, packPath: root.path, drafts: 7, sessionSlotCount: 1)
        let cand = try QWDFlashDrafter(geometry: geom, hal: hal, packPath: root.path, drafts: 7, sessionSlotCount: 1)

        Self.fillTargetHidden(ref, rows: 8, taps: 2, hidden: H, scale: 0.03)
        Self.fillTargetHidden(cand, rows: 8, taps: 2, hidden: H, scale: 0.03)

        // Reference: full 8-row context update into slot 0.
        let cbRef = try XCTUnwrap(hal.queue.makeCommandBuffer())
        try ref.encodeContextUpdate(cbRef, slot: ref.sessionSlots[0], startPosition: 4, totalCount: 8)
        cbRef.commit()
        cbRef.waitUntilCompleted()
        XCTAssertNil(cbRef.error)

        // Candidate: pre-project 8 rows, then partially reject 3 drafts (commit only 5 accepted rows).
        let (cbPre, encPre) = try XCTUnwrap(hal.beginUnretained(.concurrent))
        try cand.encodeContextProjectionFC(encPre, rows: 8)
        encPre.memoryBarrier(scope: .buffers)
        cand.encodeContextProjectionNorm(encPre, rows: 8)
        encPre.memoryBarrier(scope: .buffers)
        try cand.encodeContextProjectionKV(encPre, rows: 8)
        encPre.endEncoding()
        cbPre.commit()
        cbPre.waitUntilCompleted()
        XCTAssertNil(cbPre.error)

        let gen = cand.markContextPreprojected(startPosition: 4, projectedRows: 8)
        // Corrupt targetHidden before commit to prove commit reads pre-projected kvCtx, not targetHidden!
        Self.fillTargetHidden(cand, rows: 8, taps: 2, hidden: H, scale: -9.0)
        cand.armPreprojectedContext(generation: gen)
        let cbCommit = try XCTUnwrap(hal.queue.makeCommandBuffer())
        try cand.encodeContextUpdate(cbCommit, slot: cand.sessionSlots[0], startPosition: 4, totalCount: 5)
        cbCommit.commit()
        cbCommit.waitUntilCompleted()
        XCTAssertNil(cbCommit.error)

        // Rows 0..<5 (positions 4..<9) across BOTH layers must match 0-ULP bit-for-bit!
        for l in 0..<2 {
            let refK = Self.readU16(ref.sessionSlots[0].kLayers[l], offsetElems: 4 * 128, count: 5 * 128)
            let candK = Self.readU16(cand.sessionSlots[0].kLayers[l], offsetElems: 4 * 128, count: 5 * 128)
            let refV = Self.readU16(ref.sessionSlots[0].vLayers[l], offsetElems: 4 * 128, count: 5 * 128)
            let candV = Self.readU16(cand.sessionSlots[0].vLayers[l], offsetElems: 4 * 128, count: 5 * 128)
            XCTAssertEqual(candK, refK, "Pre-projected partial-rejection K layer \(l) stride mismatch")
            XCTAssertEqual(candV, refV, "Pre-projected partial-rejection V layer \(l) stride mismatch")
        }

        // Un-armed ticket must NOT consume stale kvCtx on a subsequent prefill at the same position.
        _ = cand.markContextPreprojected(startPosition: 9, projectedRows: 8)
        Self.fillTargetHidden(cand, rows: 2, taps: 2, hidden: H, scale: 0.05)
        Self.fillTargetHidden(ref, rows: 2, taps: 2, hidden: H, scale: 0.05)
        let cbTurn2Cand = try XCTUnwrap(hal.queue.makeCommandBuffer())
        try cand.encodeContextUpdate(cbTurn2Cand, slot: cand.sessionSlots[0], startPosition: 9, totalCount: 2)
        cbTurn2Cand.commit()
        cbTurn2Cand.waitUntilCompleted()
        let cbTurn2Ref = try XCTUnwrap(hal.queue.makeCommandBuffer())
        try ref.encodeContextUpdate(cbTurn2Ref, slot: ref.sessionSlots[0], startPosition: 9, totalCount: 2)
        cbTurn2Ref.commit()
        cbTurn2Ref.waitUntilCompleted()
        for l in 0..<2 {
            let rK = Self.readU16(ref.sessionSlots[0].kLayers[l], offsetElems: 9 * 128, count: 2 * 128)
            let cK = Self.readU16(cand.sessionSlots[0].kLayers[l], offsetElems: 9 * 128, count: 2 * 128)
            XCTAssertEqual(cK, rK, "Unarmed preprojection must fall back to fresh targetHidden on layer \(l)")
        }
    }

    func testDSpineConcurrentTopK8Mode6MatchesSerial() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Requires bare-metal Apple Silicon GPU"
        )
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("spec-wave1-dspine8-\(UUID().uuidString)", isDirectory: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        try Self.writeSyntheticTwoLayerDrafter(at: root, isDSpine: true, selectorTopK: 8)

        let H = 128, V = 64, drafts = 4
        let geom = QWModelGeometry(descriptor: Self.makeMoETarget(vocab: V, hidden: H))
        let hal = try QWHal(geometry: geom, weightBasis: .rotated)
        let dA = try QWDFlashDrafter(geometry: geom, hal: hal, packPath: root.path, drafts: drafts, sessionSlotCount: 1)
        let dB = try QWDFlashDrafter(geometry: geom, hal: hal, packPath: root.path, drafts: drafts, sessionSlotCount: 1)
        XCTAssertEqual(dA.config.selectorTopK, 8)
        XCTAssertTrue(dA.usesConcurrentProposeEncoder)

        Self.fillTargetHidden(dA, rows: 3, taps: 2, hidden: H, scale: 0.04)
        Self.fillTargetHidden(dB, rows: 3, taps: 2, hidden: H, scale: 0.04)
        let headBuf = try Self.makeBF16HeadTensor(hal: hal, vocab: V, hidden: H)
        let headStorage = QWHeadStorage.bf16(headBuf)
        let embedBuf = try Self.makeBF16EmbedBuffer(hal: hal, vocab: V, hidden: H)

        let (cbConc, encConc) = try XCTUnwrap(hal.beginUnretained(.concurrent))
        try dA.encodePropose(
            encConc, slot: dA.sessionSlots[0], cacheOffset: 0, pendingToken: 5, draftCount: drafts,
            draftVocab: V, targetVocab: V, headStorage: headStorage,
            encodeHeadLogits: { enc, xRot16, xNorm16, xRot32, yLogits32, rows, vocabRows in
                try QWDFlashDrafter.encodeSlicedHeadLogits(
                    enc, hal: hal, headStorage: headStorage, geometry: geom,
                    xRot16: xRot16, xNorm16: xNorm16, xRot32: xRot32, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows
                )
            },
            encodeAnchorMaskEmbed: { enc, propX32, a, m, rows in
                dA.encodeStagePropBF16(enc, tableBuffer: embedBuf, byteOffset: 0, propX: propX32, anchorToken: a, maskToken: m, rows: rows)
            },
            preContextUpdate: (dA.sessionSlots[0], 0, 3)
        )
        encConc.endEncoding()
        cbConc.commit()
        cbConc.waitUntilCompleted()
        XCTAssertNil(cbConc.error)

        let (cbSer, encSer) = try XCTUnwrap(hal.beginUnretained(.serial))
        try dB.encodePropose(
            encSer, slot: dB.sessionSlots[0], cacheOffset: 0, pendingToken: 5, draftCount: drafts,
            draftVocab: V, targetVocab: V, headStorage: headStorage,
            encodeHeadLogits: { enc, xRot16, xNorm16, xRot32, yLogits32, rows, vocabRows in
                try QWDFlashDrafter.encodeSlicedHeadLogits(
                    enc, hal: hal, headStorage: headStorage, geometry: geom,
                    xRot16: xRot16, xNorm16: xNorm16, xRot32: xRot32, yLogits32: yLogits32, rows: rows, vocabRows: vocabRows
                )
            },
            encodeAnchorMaskEmbed: { enc, propX32, a, m, rows in
                dB.encodeStagePropBF16(enc, tableBuffer: embedBuf, byteOffset: 0, propX: propX32, anchorToken: a, maskToken: m, rows: rows)
            },
            preContextUpdate: (dB.sessionSlots[0], 0, 3)
        )
        encSer.endEncoding()
        cbSer.commit()
        cbSer.waitUntilCompleted()
        XCTAssertNil(cbSer.error)

        XCTAssertEqual(dA.readGreedyDraftTokens(count: drafts, scoreVocab: V),
                       dB.readGreedyDraftTokens(count: drafts, scoreVocab: V))
        XCTAssertEqual(dA.readDraftTop1Probabilities(count: drafts),
                       dB.readDraftTop1Probabilities(count: drafts))
    }

    func testDrafterOwnSHVQ4DraftHeadPass1WithUnrotatedTargetHeadPass2() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Requires bare-metal Apple Silicon GPU"
        )
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("spec-wave2-shvq4head-\(UUID().uuidString)", isDirectory: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let H = 128, V = 64, draftV = 32, drafts = 3
        try Self.writeSyntheticSHVQ4DraftHeadQWPPack(at: root, hidden: H, vocab: V, draftVocab: draftV)

        let geom = QWModelGeometry(descriptor: Self.makeMoETarget(vocab: V, hidden: H))
        let hal = try QWHal(geometry: geom, weightBasis: .rotated)
        let drafter = try QWDFlashDrafter(
            geometry: geom, hal: hal, packPath: root.path, drafts: drafts,
            sessionSlotCount: 1, headRotated: false
        )
        XCTAssertEqual(drafter.ownDraftHeadRows, draftV)
        XCTAssertEqual(drafter.config.draftVocabSize, draftV)
        XCTAssertEqual(drafter.effectiveDraftVocab(fullVocab: V), draftV)
        XCTAssertTrue(drafter.isRotatedHead, "Rotated SHVQ4 draft_lm_head must set effective isRotatedHead=true")

        let targetBF16 = try Self.makeBF16HeadTensor(hal: hal, vocab: V, hidden: H)
        let targetStorage = QWHeadStorage.bf16(targetBF16)
        let embedBuf = try Self.makeBF16EmbedBuffer(hal: hal, vocab: V, hidden: H)
        Self.fillTargetHidden(drafter, rows: 2, taps: 2, hidden: H, scale: 0.03)

        let ownRowBytes = try XCTUnwrap(drafter.ownDraftHeadWeight?.rowBytes)
        let streamedOwn = drafter.streamedProposalBytes(headStorage: targetStorage)
        let streamedFull = drafter.streamedProposalBytes(headStorage: targetStorage, draftVocab: V)
        XCTAssertLessThan(ownRowBytes, H * 2)
        XCTAssertLessThan(streamedOwn, streamedFull)

        var fallbackCalled = false
        let res = try drafter.propose(
            hal: hal, slot: drafter.sessionSlots[0], cacheOffset: 0, pendingToken: 3,
            draftCount: drafts, draftVocab: drafter.effectiveDraftVocab(fullVocab: V),
            targetVocab: V, headStorage: targetStorage,
            encodeHeadLogits: { _, _, _, _, _, _, _ in fallbackCalled = true },
            encodeAnchorMaskEmbed: { enc, propX32, a, m, rows in
                drafter.encodeStagePropBF16(enc, tableBuffer: embedBuf, byteOffset: 0, propX: propX32, anchorToken: a, maskToken: m, rows: rows)
            },
            preContextUpdate: (drafter.sessionSlots[0], 0, 2)
        )
        XCTAssertFalse(fallbackCalled, "Pass-1 must route through ownDraftHeadStorage when vocabRows <= ownDraftHeadRows")
        XCTAssertEqual(res.drafts.count, drafts)
        XCTAssertTrue(res.drafts.allSatisfy { (0..<draftV).contains($0) })
    }

    func testDSpineReadConditionalCandidatesAndTreeBuilderParity() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Requires bare-metal Apple Silicon GPU"
        )
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("spec-wave5-dspine-cands-\(UUID().uuidString)", isDirectory: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        try Self.writeSyntheticTwoLayerDrafter(at: root, isDSpine: true, selectorTopK: 8)

        let H = 128, V = 64, drafts = 4
        let geom = QWModelGeometry(descriptor: Self.makeMoETarget(vocab: V, hidden: H))
        let hal = try QWHal(geometry: geom, weightBasis: .rotated)
        let drafter = try QWDFlashDrafter(geometry: geom, hal: hal, packPath: root.path, drafts: drafts, sessionSlotCount: 1)
        Self.fillTargetHidden(drafter, rows: 3, taps: 2, hidden: H, scale: 0.04)
        let headBuf = try Self.makeBF16HeadTensor(hal: hal, vocab: V, hidden: H)
        let headStorage = QWHeadStorage.bf16(headBuf)
        let embedBuf = try Self.makeBF16EmbedBuffer(hal: hal, vocab: V, hidden: H)

        let proposed = try drafter.propose(
            hal: hal, slot: drafter.sessionSlots[0], cacheOffset: 0, pendingToken: 5,
            draftCount: drafts, draftVocab: V, targetVocab: V, headStorage: headStorage,
            encodeHeadLogits: { enc, xR16, xN16, xR32, y32, rows, vRows in
                try QWDFlashDrafter.encodeSlicedHeadLogits(
                    enc, hal: hal, headStorage: headStorage, geometry: geom,
                    xRot16: xR16, xNorm16: xN16, xRot32: xR32, yLogits32: y32, rows: rows, vocabRows: vRows
                )
            },
            encodeAnchorMaskEmbed: { enc, propX32, a, m, rows in
                drafter.encodeStagePropBF16(enc, tableBuffer: embedBuf, byteOffset: 0, propX: propX32, anchorToken: a, maskToken: m, rows: rows)
            },
            preContextUpdate: (drafter.sessionSlots[0], 0, 3)
        )
        var cands0: [(token: Int, prob: Float)] = []
        var cands1: [(token: Int, prob: Float)] = []
        var rankScratch: [Float] = []
        var scoreScratch: [(id: Int, score: Double)] = []
        XCTAssertTrue(drafter.readConditionalCandidates(
            position: 0, predecessorToken: 5, maxCandidates: 4, validVocab: V,
            into: &cands0, rankScratch: &rankScratch, scoreScratch: &scoreScratch
        ))
        XCTAssertEqual(cands0.first?.token, proposed.drafts[0])
        XCTAssertTrue(drafter.readConditionalCandidates(
            position: 1, predecessorToken: proposed.drafts[0], maxCandidates: 4, validVocab: V,
            into: &cands1, rankScratch: &rankScratch, scoreScratch: &scoreScratch
        ))
        XCTAssertEqual(cands1.first?.token, proposed.drafts[1])
        XCTAssertFalse(drafter.readConditionalCandidates(
            position: 1, predecessorToken: V - 1, maxCandidates: 4, validVocab: 1,
            into: &cands1, rankScratch: &rankScratch, scoreScratch: &scoreScratch
        ))
        let policy = QWMoECostDraftPolicy(geometry: geom, draftOverheadBytes: 1_000_000.0)
        let plan = QWMoETreeDraftBuilder.build(
            anchorToken: 5, linearDrafts: proposed.drafts, policy: policy, maxNodes: 8
        ) { d, pTok in
            var out: [(token: Int, prob: Float)] = []
            drafter.readConditionalCandidates(
                position: d, predecessorToken: pTok, maxCandidates: 4, validVocab: V,
                into: &out, rankScratch: &rankScratch, scoreScratch: &scoreScratch
            )
            return out
        }
        XCTAssertEqual(plan.tokens.first, 5)
        XCTAssertGreaterThanOrEqual(plan.tokens.count, 2)
    }
}

extension QWSpecMaxPerfWave1And2Tests {
    fileprivate static func fillTargetHidden(
        _ drafter: QWDFlashDrafter, rows: Int, taps: Int, hidden: Int, scale: Float
    ) {
        let count = rows * taps * hidden
        let buf = drafter.targetHidden.region.buffer
        let ptr = buf.contents()
            .advanced(by: drafter.targetHidden.region.base + drafter.targetHidden.offset)
            .assumingMemoryBound(to: UInt16.self)
        withExtendedLifetime(buf) {
            for i in 0..<count {
                let v = Float(((i * 13 + 5) % 29) - 14) * scale
                ptr[i] = Float16(v).bitPattern
            }
        }
    }

    fileprivate static func readU16(_ tensor: QWTensorValue, offsetElems: Int, count: Int) -> [UInt16] {
        let buf = tensor.region.buffer
        let ptr = buf.contents()
            .advanced(by: tensor.region.base + tensor.offset + offsetElems * 2)
            .assumingMemoryBound(to: UInt16.self)
        return withExtendedLifetime(buf) {
            Array(UnsafeBufferPointer(start: ptr, count: count))
        }
    }

    fileprivate static func makeBF16HeadTensor(hal: QWHal, vocab: Int, hidden: Int) throws -> QWTensorValue {
        let count = vocab * hidden
        let buf = try XCTUnwrap(hal.device.makeBuffer(length: count * 2, options: .storageModeShared))
        let ptr = buf.contents().assumingMemoryBound(to: UInt16.self)
        withExtendedLifetime(buf) {
            for i in 0..<count {
                ptr[i] = bf16Bits(Float(((i * 11 + 3) % 23) - 11) * 0.04)
            }
        }
        return QWTensorValue(
            region: QWMRegion(buffer: buf, base: 0, length: count * 2),
            offset: 0,
            shape: QWTensorShape([count], .bf16)
        )
    }

    fileprivate static func makeBF16EmbedBuffer(hal: QWHal, vocab: Int, hidden: Int) throws -> any MTLBuffer {
        let count = vocab * hidden
        let buf = try XCTUnwrap(hal.device.makeBuffer(length: count * 2, options: .storageModeShared))
        let ptr = buf.contents().assumingMemoryBound(to: UInt16.self)
        withExtendedLifetime(buf) {
            for i in 0..<count {
                ptr[i] = bf16Bits(Float(((i * 7 + 1) % 19) - 9) * 0.05)
            }
        }
        return buf
    }

    fileprivate static func writeSyntheticTwoLayerDrafter(
        at dir: URL, isDSpine: Bool, selectorTopK: Int
    ) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let H = 128, I = 256, V = 64, C = 32, R = 32
        let convProj = 2 * 2 * (H / 16)
        var dcfg: [String: Any] = [
            "block_size": 8,
            "mask_token_id": 1,
            "target_layer_ids": [19, 35],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": R,
            "selector_top_k": selectorTopK,
        ]
        if isDSpine {
            dcfg["selected_prefix_code_bridge"] = ["code_size": C, "rank": R, "eps": 1e-6]
        }
        let cfg: [String: Any] = [
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": H,
            "intermediate_size": I,
            "num_hidden_layers": 2,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": V,
            "sliding_window": 33,
            "rms_norm_eps": 1e-6,
            "rope_parameters": ["rope_theta": 10_000],
            "dflash_config": dcfg,
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appendingPathComponent("config.json"))
        let fill: (Int, Int) -> [UInt16] = { n, salt in
            (0..<n).map { idx in bf16Bits(Float(((idx * 7 + salt) % 21) - 10) * 0.02) }
        }
        let ones = [UInt16](repeating: bf16Bits(1.0), count: H)
        var tensors: [(name: String, shape: [Int], data: [UInt16])] = [
            ("fc.weight", [H, 2 * H], fill(2 * H * H, 1)),
            ("hidden_norm.weight", [H], ones),
            ("norm.weight", [H], ones),
        ]
        if isDSpine {
            tensors.append(contentsOf: [
                ("selected_prefix_bridge.early_read_weights", [1, C, H], fill(C * H, 2)),
                ("selected_prefix_bridge.read_weight", [C, H], fill(C * H, 3)),
                ("selected_prefix_bridge.feature_write_weights", [2, H, R], fill(2 * H * R, 4)),
                ("selected_prefix_bridge.gate.weight", [R, C], fill(R * C, 5)),
                ("selected_prefix_bridge.gate.bias", [R], fill(R, 6)),
                ("selected_prefix_bridge.predecessor_gate.weight", [R, C], fill(R * C, 7)),
                ("selected_prefix_bridge.prev.weight", [R, C], fill(R * C, 8)),
                ("selected_prefix_bridge.codebook", [V, C], fill(V * C, 9)),
            ])
        }
        for l in 0..<2 {
            let p = "layers.\(l)."
            tensors.append(contentsOf: [
                (p + "input_layernorm.weight", [H], ones),
                (p + "post_attention_layernorm.weight", [H], ones),
                (p + "self_attn.q_norm.weight", [128], ones),
                (p + "self_attn.k_norm.weight", [128], ones),
                (p + "attention_conv.base_kernel", [2, 2, H], fill(4 * H, 10 + l)),
                (p + "attention_conv.kernel_projection.weight", [convProj, H], fill(convProj * H, 12 + l)),
                (p + "mlp_conv.base_kernel", [2, 2, H], fill(4 * H, 14 + l)),
                (p + "mlp_conv.kernel_projection.weight", [convProj, H], fill(convProj * H, 16 + l)),
                (p + "self_attn.q_proj.weight", [128, H], fill(128 * H, 18 + l)),
                (p + "self_attn.k_proj.weight", [128, H], fill(128 * H, 20 + l)),
                (p + "self_attn.v_proj.weight", [128, H], fill(128 * H, 22 + l)),
                (p + "self_attn.o_proj.weight", [H, 128], fill(H * 128, 24 + l)),
                (p + "mlp.gate_proj.weight", [I, H], fill(I * H, 26 + l)),
                (p + "mlp.up_proj.weight", [I, H], fill(I * H, 28 + l)),
                (p + "mlp.down_proj.weight", [H, I], fill(H * I, 30 + l)),
            ])
        }
        var header: [String: Any] = [:]
        var body = Data()
        for t in tensors {
            let start = body.count
            t.data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in body.append(contentsOf: raw) }
            header[t.name] = ["dtype": "BF16", "shape": t.shape, "data_offsets": [start, body.count]]
        }
        var hdrBytes = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while (8 + hdrBytes.count) % 8 != 0 { hdrBytes.append(0x20) }
        var out = Data()
        var lenLE = UInt64(hdrBytes.count).littleEndian
        withUnsafeBytes(of: &lenLE) { (raw: UnsafeRawBufferPointer) in out.append(contentsOf: raw) }
        out.append(hdrBytes)
        out.append(body)
        try out.write(to: dir.appendingPathComponent("model.safetensors"))
    }

    fileprivate static func align64(_ data: inout Data) {
        let pad = (64 - (data.count % 64)) % 64
        if pad > 0 { data.append(Data(repeating: 0, count: pad)) }
    }

    fileprivate static func appendSyntheticSHVQ4Tensor(
        _ name: String, rows: Int, cols: Int, salt: Int,
        to fileBytes: inout Data, meta tensorMeta: inout [String: Any]
    ) {
        align64(&fileBytes)
        let off = fileBytes.count
        let gBytes = QWSHVQBlock.bytes(bits: 4, group: 32)
        let groups = cols / 32
        for r in 0..<rows {
            for g in 0..<groups {
                var blk = [UInt8](repeating: 0, count: gBytes)
                let sc = Float16(0.02 + 0.001 * Float((r + g + salt) % 7)).bitPattern
                blk[0] = UInt8(sc & 0xFF)
                blk[1] = UInt8(sc >> 8)
                for b in 2..<gBytes { blk[b] = UInt8((r * 13 + g * 5 + b + salt) & 0xFF) }
                fileBytes.append(contentsOf: blk)
            }
        }
        tensorMeta[name] = [
            "shape": [rows, cols],
            "hq4_off": off,
            "hq": ["bits": 4, "group": 32, "vq": "shvq1"],
        ]
    }

    fileprivate static func appendSyntheticBF16Tensor(
        _ name: String, shape: [Int], value: Float,
        to fileBytes: inout Data, meta tensorMeta: inout [String: Any]
    ) {
        align64(&fileBytes)
        let off = fileBytes.count
        let raw = [UInt16](repeating: bf16Bits(value), count: shape.reduce(1, *))
        raw.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in fileBytes.append(contentsOf: buf) }
        tensorMeta[name] = ["shape": shape, "raw_off": off]
    }

    fileprivate static func writeSyntheticSHVQ4DraftHeadQWPPack(
        at dir: URL, hidden H: Int, vocab V: Int, draftVocab: Int
    ) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let I = 256, C = 32, R = 32
        let cfg: [String: Any] = [
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": H,
            "intermediate_size": I,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": V,
            "sliding_window": 33,
            "rms_norm_eps": 1e-6,
            "rope_parameters": ["rope_theta": 10_000],
            "dflash_config": [
                "block_size": 8,
                "mask_token_id": 1,
                "target_layer_ids": [19, 35],
                "conv_kernel_size": 0,
                "selector_top_k": 8,
                "draft_vocab_size": draftVocab,
                "selected_prefix_code_bridge": ["code_size": C, "rank": R, "eps": 1e-6],
            ],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appendingPathComponent("config.json"))

        var fileBytes = Data("QWP1".utf8)
        fileBytes.append(Data(repeating: 0, count: 60))
        var tensorMeta: [String: Any] = [:]

        appendSyntheticSHVQ4Tensor("fc.weight", rows: H, cols: 2 * H, salt: 1, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticSHVQ4Tensor("draft_lm_head.weight", rows: draftVocab, cols: H, salt: 2, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("hidden_norm.weight", shape: [H], value: 1.0, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("norm.weight", shape: [H], value: 1.0, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("selected_prefix_bridge.early_read_weights", shape: [0, C, H], value: 0.0, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("selected_prefix_bridge.read_weight", shape: [C, H], value: 0.02, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("selected_prefix_bridge.feature_write_weights", shape: [1, H, R], value: 0.02, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("selected_prefix_bridge.gate.weight", shape: [R, C], value: 0.02, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("selected_prefix_bridge.gate.bias", shape: [R], value: 0.0, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("selected_prefix_bridge.predecessor_gate.weight", shape: [R, C], value: 0.02, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("selected_prefix_bridge.prev.weight", shape: [R, C], value: 0.02, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("selected_prefix_bridge.codebook", shape: [V, C], value: 0.03, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("layers.0.input_layernorm.weight", shape: [H], value: 1.0, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("layers.0.post_attention_layernorm.weight", shape: [H], value: 1.0, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("layers.0.self_attn.q_norm.weight", shape: [128], value: 1.0, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticBF16Tensor("layers.0.self_attn.k_norm.weight", shape: [128], value: 1.0, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticSHVQ4Tensor("layers.0.self_attn.q_proj.weight", rows: 128, cols: H, salt: 3, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticSHVQ4Tensor("layers.0.self_attn.k_proj.weight", rows: 128, cols: H, salt: 4, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticSHVQ4Tensor("layers.0.self_attn.v_proj.weight", rows: 128, cols: H, salt: 5, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticSHVQ4Tensor("layers.0.self_attn.o_proj.weight", rows: H, cols: 128, salt: 6, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticSHVQ4Tensor("layers.0.mlp.gate_proj.weight", rows: I, cols: H, salt: 7, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticSHVQ4Tensor("layers.0.mlp.up_proj.weight", rows: I, cols: H, salt: 8, to: &fileBytes, meta: &tensorMeta)
        appendSyntheticSHVQ4Tensor("layers.0.mlp.down_proj.weight", rows: H, cols: I, salt: 9, to: &fileBytes, meta: &tensorMeta)

        let hdrData = try JSONSerialization.data(
            withJSONObject: ["provenance": ["source": "unit-test"], "tensors": tensorMeta],
            options: [.sortedKeys]
        )
        var hdrLenLE = UInt64(hdrData.count).littleEndian
        withUnsafeBytes(of: &hdrLenLE) { (raw: UnsafeRawBufferPointer) in
            fileBytes.replaceSubrange(4..<12, with: raw)
        }
        fileBytes.append(hdrData)
        try fileBytes.write(to: dir.appendingPathComponent("model.qwp"))
    }
}
