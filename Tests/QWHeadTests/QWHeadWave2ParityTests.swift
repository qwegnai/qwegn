// QWHeadWave2ParityTests.swift — Parity tests for single-pass M=2..8 AQ8/HQ4 heads,
// pure-temperature GPU LC verification, loop repetition masks, and QWSampler O(V) bypass.
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
@testable import QWHead

final class QWHeadWave2ParityTests: XCTestCase {
    private func makeHal() throws -> QWHal {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal device") }
        return try QWHal(geometry: .qwen38_27b)
    }

    private func submit(_ hal: QWHal, _ encode: (any MTLComputeCommandEncoder) throws -> Void) throws {
        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        do { try encode(enc) } catch { enc.endEncoding(); throw error }
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
    }

    private func readFloats(_ t: QWTensorValue, count: Int) -> [Float] {
        let ptr = t.region.buffer.contents().advanced(by: t.region.base + t.offset).assumingMemoryBound(to: Float.self)
        return withExtendedLifetime(t.region.buffer) { Array(UnsafeBufferPointer(start: ptr, count: count)) }
    }

    func testQWSamplerPureTempOVBypassMatchesReference() throws {
        let vocab = 2048
        var logits = [Float](repeating: 0, count: vocab)
        for i in 0..<vocab { logits[i] = sin(Float(i) * 0.13) * 3.5 + cos(Float(i) * 0.037) * 1.2 }
        let rep = [3, 17, 512, 1023, 2000]
        let cfg = QWSamplerConfig(
            temperature: 0.85, topK: vocab, topP: 1.0, seed: 42,
            uniformVersion: .upper24, repetitionPenalty: 1.15
        )
        let sampler = QWSampler(config: cfg)
        let dist = try sampler.distribution(logits: logits, repetitionHistory: rep)
        XCTAssertEqual(dist.survivorIds.count, vocab)
        for i in 0..<vocab { XCTAssertEqual(dist.survivorIds[i], i) }
        let sumP = dist.survivorProbs.reduce(0.0, +)
        XCTAssertEqual(sumP, 1.0, accuracy: 1e-6)
        let refCfg = QWSamplerConfig(
            temperature: 0.85, topK: vocab - 1, topP: 1.0, seed: 42,
            uniformVersion: .upper24, repetitionPenalty: 1.15
        )
        let refSampler = QWSampler(config: refCfg)
        let refDist = try refSampler.distribution(logits: logits, repetitionHistory: rep)
        let tokA = try dist.sampleToken(uniform: 0.314159, version: .upper24)
        let tokB = try refDist.sampleToken(uniform: 0.314159, version: .upper24)
        XCTAssertEqual(tokA, tokB)
    }

    func testSinglePassM8AQ8HeadZeroULPParityAgainstM1() throws {
        let hal = try makeHal()
        let h = QWModelGeometry.qwen38_27b.hidden, g32 = h / 32, n = 128, maxM = 8
        let arena = try QWArena(hal: hal, weights: n * g32 * 36 + 4096,
                                activations: maxM * h * 2 + 2 * maxM * n * 4 + 4096,
                                kv: 256, gdnStates: 256)
        let blk = try arena.weightsRegion().allocate(QWTensorShape([n * g32 * 18], .f16))
        var state: UInt64 = 0x1234_5678_9ABC_DEF1
        func nextByte() -> UInt8 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return UInt8(truncatingIfNeeded: state >> 33)
        }
        let u16Ptr = blk.region.buffer.contents().advanced(by: blk.region.base + blk.offset).assumingMemoryBound(to: UInt16.self)
        withExtendedLifetime(blk.region.buffer) {
            for b in 0..<(n * g32) {
                let base = b * 18
                let sc = Float16(bitPattern: UInt16(0x2600 | (UInt16(nextByte()) & 0x3F)))
                let mn = Float16(Float(Int(nextByte()) - 128) * 0.002)
                u16Ptr[base + 0] = sc.bitPattern
                u16Ptr[base + 1] = mn.bitPattern
                for w in 2..<18 { u16Ptr[base + w] = UInt16(nextByte()) | (UInt16(nextByte()) << 8) }
            }
        }
        guard let view = QWWeightView(blocks: blk, n: n, k: h, bits: 8, groupSize: 32,
                                      isRotated: false, isIncumbentContainer: false) else {
            return XCTFail("invalid AQ8_G32 QWWeightView")
        }
        let act = arena.activationsRegion()
        let x = try act.allocate(QWTensorShape([maxM * h], .f16))
        let yBatched = try act.allocate(QWTensorShape([maxM * n], .f32))
        let yRef = try act.allocate(QWTensorShape([maxM * n], .f32))
        let xPtr = x.region.buffer.contents().advanced(by: x.region.base + x.offset).assumingMemoryBound(to: Float16.self)
        withExtendedLifetime(x.region.buffer) {
            for i in 0..<(maxM * h) { xPtr[i] = Float16(sin(Float(i) * 0.017) * 0.75) }
        }
        for m in [2, 3, 5, 7, 8] {
            try submit(hal) { enc in
                try QWHead.encodeBatched(
                    enc, hal: hal, view: view,
                    x: x.slice(byteOffset: 0, count: m * h, dtype: .f16),
                    y: yBatched.slice(byteOffset: 0, count: m * n, dtype: .f32), m: m
                )
                for row in 0..<m {
                    try QWGemmAQ.encode(
                        enc, hal: hal, blocks: view.blocks,
                        x: x.slice(byteOffset: row * h * 2, count: h, dtype: .f16),
                        y: yRef.slice(byteOffset: row * n * 4, count: n, dtype: .f32),
                        n: n, k: h, bits: 8, group: 32, rows: 1, isSHVQ: false
                    )
                }
            }
            let got = readFloats(yBatched, count: m * n)
            let ref = readFloats(yRef, count: m * n)
            for idx in 0..<(m * n) {
                XCTAssertEqual(got[idx].bitPattern, ref[idx].bitPattern, "AQ8_G32 m=\(m) idx=\(idx) mismatch")
            }
        }
    }

    private func cpuPureTempVerifyLC(
        draftProps: [QWSparseProposalBuffer],
        targetArr: [Float],
        vocab: Int,
        baseHist: [Int],
        params: QWStochasticSelectionParams
    ) throws -> (accepted: Int, tokens: [Int]) {
        let draftCount = draftProps.count
        let draftedIds = draftProps.map(\.token)
        let sampler = QWSampler(config: QWSamplerConfig(
            temperature: params.temperature, topK: vocab, topP: 1.0,
            seed: params.seed, uniformVersion: .upper24, repetitionPenalty: params.repetitionPenalty
        ))
        var tokens: [Int] = []
        for r in 0..<draftCount {
            let win = Array((baseHist + Array(draftedIds.prefix(r))).suffix(QWTokenSelector.maxRepetitionTokens))
            let rep = QWSampler.loopRepetitionTokens(in: win)
            let rowSlice = Array(targetArr[(r * vocab)..<((r + 1) * vocab)])
            let pDist = try sampler.distribution(logits: rowSlice, repetitionHistory: rep)
            let d = draftProps[r].token
            let pD = zip(pDist.survivorIds, pDist.survivorProbs).first(where: { $0.0 == d })?.1 ?? 0.0
            let qD = zip(draftProps[r].ids, draftProps[r].probs).first(where: { $0.0 == d })?.1 ?? 0.0
            let uAcc = Double(QWPhilox.u(params.philoxOffsetBase + UInt64(2 * r), seed: params.seed, version: .upper24))
            if pD > 0.0 && (qD <= 0.0 || pD >= qD || uAcc < (pD / qD)) {
                tokens.append(d)
            } else {
                var qMap: [Int: Double] = [:]
                for (id, pr) in zip(draftProps[r].ids, draftProps[r].probs) { qMap[id] = pr }
                let pairs = zip(pDist.survivorIds, pDist.survivorProbs).compactMap { (id, pv) -> (Int, Double)? in
                    let diff = max(0.0, pv - (qMap[id] ?? 0.0))
                    return diff > 0.0 ? (id, diff) : nil
                }
                let uRes = Double(QWPhilox.u(params.philoxOffsetBase + UInt64(2 * r + 1), seed: params.seed, version: .upper24))
                let resDist = try pairs.isEmpty ? pDist : QWSamplingDistribution.sparse(
                    vocabulary: vocab, ids: pairs.map(\.0), weights: pairs.map(\.1)
                )
                tokens.append(try resDist.sampleToken(uniform: uRes, version: .upper24))
                return (r, tokens)
            }
        }
        let bonusWin = Array((baseHist + draftedIds).suffix(QWTokenSelector.maxRepetitionTokens))
        let rep = QWSampler.loopRepetitionTokens(in: bonusWin)
        let bonusSlice = Array(targetArr[(draftCount * vocab)..<((draftCount + 1) * vocab)])
        let bonusDist = try sampler.distribution(logits: bonusSlice, repetitionHistory: rep)
        let uBonus = Double(QWPhilox.u(params.philoxOffsetBase + UInt64(2 * draftCount), seed: params.seed, version: .upper24))
        tokens.append(try bonusDist.sampleToken(uniform: uBonus, version: .upper24))
        return (draftCount, tokens)
    }

    func testPureTempGPULCVerifyAndDeviceRepetitionRows() throws {
        let hal = try makeHal()
        let vocab = 1024, draftCount = 3, rows = draftCount + 1
        let arena = try QWArena(hal: hal, weights: 256, activations: 4 << 20, kv: 256, gdnStates: 256)
        let act = arena.activationsRegion()
        let draftSel = try QWTokenSelector(vocabLimit: vocab, allocator: act, vocabulary: vocab, maxRows: rows)
        let targetSel = try QWTokenSelector(vocabLimit: vocab, allocator: act, vocabulary: vocab, maxRows: rows)
        let draftLogits = try act.allocate(QWTensorShape([draftCount * vocab], .f32))
        let targetLogits = try act.allocate(QWTensorShape([rows * vocab], .f32))
        let draftTokBuf = try act.allocate(QWTensorShape([rows], .i32))
        let dlPtr = draftLogits.region.buffer.contents().advanced(by: draftLogits.region.base + draftLogits.offset).assumingMemoryBound(to: Float.self)
        let tlPtr = targetLogits.region.buffer.contents().advanced(by: targetLogits.region.base + targetLogits.offset).assumingMemoryBound(to: Float.self)
        withExtendedLifetime(draftLogits.region.buffer) {
            for r in 0..<draftCount {
                for v in 0..<vocab { dlPtr[r * vocab + v] = cos(Float((r + 1) * v) * 0.031) * 2.0 }
            }
            for r in 0..<rows {
                for v in 0..<vocab { tlPtr[r * vocab + v] = cos(Float((r + 1) * v) * 0.031) * 2.0 + (r == 2 && v == 7 ? 3.5 : 0.0) }
            }
        }
        // Active period-2 loop [7, 19, 7, 19, 7, 19] exercises GPU loop-targeted detection parity.
        let baseHist = [5, 19, 42, 7, 19, 7, 19, 7, 19]
        let draftParams = QWStochasticSelectionParams(
            temperature: 0.9, topK: 16, topP: 0.95, repetitionPenalty: 1.2,
            seed: 0xABCD_1234, philoxOffsetBase: 100
        )
        let verifyParams = QWStochasticSelectionParams(
            temperature: 0.9, topK: vocab, topP: 1.0, repetitionPenalty: 1.2,
            seed: 0xABCD_1234, philoxOffsetBase: 200
        )
        try submit(hal) { enc in
            for j in 0..<draftCount {
                let rowLogits = draftLogits.slice(byteOffset: j * vocab * 4, count: vocab, dtype: .f32)
                let dstTok = draftTokBuf.slice(byteOffset: (j + 1) * 4, count: 1, dtype: .i32)
                try draftSel.encodeStochasticDraft(
                    enc, hal: hal, logits: rowLogits,
                    params: QWStochasticSelectionParams(
                        temperature: draftParams.temperature, topK: draftParams.topK, topP: draftParams.topP,
                        repetitionPenalty: draftParams.repetitionPenalty, seed: draftParams.seed,
                        philoxOffsetBase: draftParams.philoxOffsetBase + UInt64(j)
                    ),
                    rows: 1, proposalSlotBase: j, destination: dstTok,
                    deviceRepetitionStep: (baseHistory: baseHist, draftTokens: draftTokBuf, draftOffset: 1, draftCount: j)
                )
                enc.memoryBarrier(scope: .buffers)
            }
            let devRep = QWDeviceRepetitionSource(baseHistory: baseHist, draftTokens: draftTokBuf, draftOffset: 1)
            try targetSel.encodeStochasticVerifyLC(
                enc, hal: hal, logits: targetLogits, draftProposals: draftSel,
                draftCount: draftCount, params: verifyParams, deviceRepetition: devRep
            )
        }
        let gpuRes = try targetSel.readGPUVerifyResolution(draftCount: draftCount)
        XCTAssertTrue(gpuRes.resolved)
        XCTAssertEqual(gpuRes.tokens.count, gpuRes.acceptedCount + 1)
        let draftProps = try (0..<draftCount).map { try draftSel.readSparseProposal(row: $0) }
        let targetArr = readFloats(targetLogits, count: rows * vocab)
        let cpu = try cpuPureTempVerifyLC(
            draftProps: draftProps, targetArr: targetArr, vocab: vocab, baseHist: baseHist, params: verifyParams
        )
        XCTAssertEqual(gpuRes.acceptedCount, cpu.accepted)
        XCTAssertEqual(gpuRes.tokens, cpu.tokens)
    }

    func testApple9F32V4MaxPairRowsPolicy() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "requires Apple Silicon GPU")
        guard let dev = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let prior = getenv("QW_SIMULATE_GPU_FAMILY").map { String(cString: $0) }
        setenv("QW_SIMULATE_GPU_FAMILY", "apple9", 1)
        defer {
            if let prior { setenv("QW_SIMULATE_GPU_FAMILY", prior, 1) } else { unsetenv("QW_SIMULATE_GPU_FAMILY") }
        }
        let a9Hal = try QWHal(geometry: .qwen38_27b)
        XCTAssertEqual(a9Hal.caps.registerBudgetTier, .gpr96Pro)
        XCTAssertFalse(a9Hal.caps.isMetal4TensorCapable)

        let k = 512, nLarge = 32768
        let bufBytes = nLarge * (k / 32) * 36
        let dummy = try XCTUnwrap(dev.makeBuffer(length: bufBytes, options: .storageModeShared))
        let tv = QWTensorValue(region: QWMRegion(buffer: dummy, base: 0, length: bufBytes),
                               offset: 0, shape: QWTensorShape([bufBytes / 2], .f16))
        let aq4Large = try XCTUnwrap(QWWeightView(blocks: tv, n: nLarge, k: k, bits: 4, groupSize: 64,
                                                  isRotated: true, isIncumbentContainer: false))
        let aq8Large = try XCTUnwrap(QWWeightView(blocks: tv, n: nLarge, k: k, bits: 8, groupSize: 32,
                                                  isRotated: true, isIncumbentContainer: false))
        let incLarge = try XCTUnwrap(QWWeightView(blocks: tv, n: nLarge, k: k, bits: 4, groupSize: 32,
                                                  isRotated: true, isIncumbentContainer: true))
        let shvqLarge = try XCTUnwrap(QWWeightView(blocks: tv, n: nLarge, k: k, bits: 4, groupSize: 32,
                                                   isRotated: true, isIncumbentContainer: false, isSHVQ: true))

        XCTAssertEqual(QWGemm.f32V4MaxPairRows(hal: a9Hal, weight: aq4Large), 2)
        XCTAssertEqual(QWGemm.f32V4MaxPairRows(hal: a9Hal, weight: aq8Large), 2)
        XCTAssertEqual(QWGemm.f32V4MaxPairRows(hal: a9Hal, weight: incLarge), 4)
        XCTAssertEqual(QWGemm.f32V4MaxPairRows(hal: a9Hal, weight: shvqLarge), 4)
    }

    func testInlineMultiMaxGreedyArgmaxZeroULPParityAcrossContainers() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "requires Apple Silicon GPU")
        let geo = QWModelGeometry.qwen38_27b
        let hal = try makeHal()
        let head = try QWHead(hal: hal, geometry: geo)
        let h = geo.hidden, g32 = h / 32, n = 192, maxM = 12
        let arena = try QWArena(
            hal: hal,
            weights: n * g32 * 36 + n * h * 4 + 16_384,
            activations: maxM * h * 2 + 2 * maxM * n * 4 + maxM * QWHead.batchedArgmaxSlots(n) * 16 + 16_384,
            kv: 256, gdnStates: 256
        )
        let wReg = arena.weightsRegion()
        let aq8Blk = try wReg.allocate(QWTensorShape([n * g32 * 18], .f16))
        let f16Blk = try wReg.allocate(QWTensorShape([n * h], .f16))
        let mmBuf = try wReg.allocate(QWTensorShape([8], .f32))

        // Non-monotonic MultiMax curve that strongly penalizes logits > 0.05 so post-MultiMax argmax differs from raw argmax.
        let mmVals: [Float] = [-0.25, 0.05, -0.10, 0.02, 0.35, -3.75, 0.15, -4.50]
        let mmPtr = mmBuf.region.buffer.contents().advanced(by: mmBuf.region.base + mmBuf.offset).assumingMemoryBound(to: Float.self)
        withExtendedLifetime(mmBuf.region.buffer) {
            for i in 0..<8 { mmPtr[i] = mmVals[i] }
        }

        var state: UInt64 = 0x9988_7766_5544_3321
        func nextByte() -> UInt8 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return UInt8(truncatingIfNeeded: state >> 33)
        }
        let u16Ptr = aq8Blk.region.buffer.contents().advanced(by: aq8Blk.region.base + aq8Blk.offset).assumingMemoryBound(to: UInt16.self)
        let f16Ptr = f16Blk.region.buffer.contents().advanced(by: f16Blk.region.base + f16Blk.offset).assumingMemoryBound(to: Float16.self)
        withExtendedLifetime(aq8Blk.region.buffer) {
            for b in 0..<(n * g32) {
                let base = b * 18
                let sc = Float16(0.004 + Float(nextByte() & 0x0F) * 0.0005)
                let mn = Float16(Float(Int(nextByte()) - 128) * 0.003)
                u16Ptr[base + 0] = sc.bitPattern
                u16Ptr[base + 1] = mn.bitPattern
                for w in 2..<18 { u16Ptr[base + w] = UInt16(nextByte()) | (UInt16(nextByte()) << 8) }
            }
            for i in 0..<(n * h) {
                f16Ptr[i] = Float16(Float(Int(nextByte()) - 128) * 0.002)
            }
        }
        let aq8View = try XCTUnwrap(QWWeightView(
            blocks: aq8Blk, n: n, k: h, bits: 8, groupSize: 32, isRotated: false, isIncumbentContainer: false
        ))

        let act = arena.activationsRegion()
        let x = try act.allocate(QWTensorShape([maxM * h], .f16))
        let yRef = try act.allocate(QWTensorShape([maxM * n], .f32))
        let yGot = try act.allocate(QWTensorShape([maxM * n], .f32))
        let slots = QWHead.batchedArgmaxSlots(n)
        let keysHi = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let keysLo = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let tokGot = try act.allocate(QWTensorShape([maxM], .i32))
        let tokRef = try act.allocate(QWTensorShape([maxM], .i32))

        let xPtr = x.region.buffer.contents().advanced(by: x.region.base + x.offset).assumingMemoryBound(to: Float16.self)
        withExtendedLifetime(x.region.buffer) {
            for i in 0..<(maxM * h) { xPtr[i] = Float16(sin(Float(i) * 0.029) * 0.85) }
        }
        func readI32(_ t: QWTensorValue, count: Int) -> [Int32] {
            let p = t.region.buffer.contents().advanced(by: t.region.base + t.offset).assumingMemoryBound(to: Int32.self)
            return withExtendedLifetime(t.region.buffer) { Array(UnsafeBufferPointer(start: p, count: count)) }
        }

        // 1. T=1 encodeGreedyQ4g inline MultiMax parity (token + written calibrated logits).
        try submit(hal) { enc in
            let x1 = x.slice(byteOffset: 0, count: h, dtype: .f16)
            try head.encodeGreedyQ4g(
                enc, x: x1, w: aq8View, y: yGot.slice(byteOffset: 0, count: n, dtype: .f32),
                keysHi: keysHi, keysLo: keysLo, token: tokGot.slice(byteOffset: 0, count: 1, dtype: .i32),
                writeLogits: true, multimaxParams: mmBuf
            )
            try QWHead.encodeQ4g(enc, hal: hal, weight: aq8View, x: x1, y: yRef.slice(byteOffset: 0, count: n, dtype: .f32))
            enc.memoryBarrier(scope: .buffers)
            try head.encodeMultiMax(enc, logits: yRef, params: mmBuf, count: n)
            enc.memoryBarrier(scope: .buffers)
            try head.encodeArgmax(enc, y: yRef, keysHi: keysHi, keysLo: keysLo,
                                  token: tokRef.slice(byteOffset: 0, count: 1, dtype: .i32), N: n, rejectNonFinite: true)
        }
        XCTAssertEqual(readI32(tokGot, count: 1), readI32(tokRef, count: 1))
        let calGot = readFloats(yGot, count: n)
        let calRef = readFloats(yRef, count: n)
        for i in 0..<n { XCTAssertEqual(calGot[i].bitPattern, calRef[i].bitPattern, "T=1 MultiMax logit \(i)") }

        // 2. Batched M=1,3,4,7,8,12 inline MultiMax parity across AQ8_G32 and F16 heads.
        for storage in [QWHeadStorage.q4g(aq8View), QWHeadStorage.f16(f16Blk)] {
            for m in [1, 3, 4, 7, 8, 12] {
                let xm = x.slice(byteOffset: 0, count: m * h, dtype: .f16)
                let ym = yRef.slice(byteOffset: 0, count: m * n, dtype: .f32)
                try submit(hal) { enc in
                    try QWHead.encodeBatchedGreedyArgmax(
                        enc, hal: hal, storage: storage, x: xm,
                        keysHi: keysHi, keysLo: keysLo, tokens: tokGot.slice(byteOffset: 0, count: m, dtype: .i32),
                        geometry: geo, M: m, N: n, allowSinglePassM16: true, multimaxParams: mmBuf
                    )
                    switch storage {
                    case .q4g(let vw):
                        for r in 0..<m {
                            try QWHead.encodeQ4g(
                                enc, hal: hal, weight: vw,
                                x: x.slice(byteOffset: r * h * 2, count: h, dtype: .f16),
                                y: yRef.slice(byteOffset: r * n * 4, count: n, dtype: .f32)
                            )
                        }
                    case .f16(let fw):
                        try QWHead.encodeF16(enc, hal: hal, w: fw, x: xm, y: ym, geometry: geo, M: m, N: n)
                    case .bf16:
                        break
                    }
                    enc.memoryBarrier(scope: .buffers)
                    try head.encodeMultiMax(enc, logits: ym, params: mmBuf, count: m * n)
                    enc.memoryBarrier(scope: .buffers)
                    for r in 0..<m {
                        try head.encodeArgmax(
                            enc, y: yRef.slice(byteOffset: r * n * 4, count: n, dtype: .f32),
                            keysHi: keysHi, keysLo: keysLo,
                            token: tokRef.slice(byteOffset: r * 4, count: 1, dtype: .i32),
                            N: n, rejectNonFinite: true
                        )
                    }
                }
                XCTAssertEqual(readI32(tokGot, count: m), readI32(tokRef, count: m), "MultiMax batched mismatch m=\(m)")
            }
        }
    }
}
