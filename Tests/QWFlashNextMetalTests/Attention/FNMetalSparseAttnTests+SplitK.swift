import XCTest
import Foundation
import QWCore
import QWHAL
import QWAlloc
import QWAttn
import QWGEMM
import QWRope
@testable import QWEngine

extension FNMetalSparseAttnTests {
    private struct SplitKFixture {
        let arena: QWArena
        let q: QWTensorValue
        let gate: QWTensorValue
        let list: QWTensorValue
        let k: QWTensorValue
        let v: QWTensorValue
        let kMeta: QWTensorValue
        let vMeta: QWTensorValue
        let partO: QWTensorValue
        let partML: QWTensorValue
        let outScalar: QWTensorValue
        let outSplit: QWTensorValue
        let outSplit16: QWTensorValue
    }

    func testRecommendedNAXSplitsAndCacheStateSplitBuffers() throws {
        XCTAssertEqual(QWQSAEncoders.recommendedNAXSplits(rows: 1, kvHeads: 2, pos0: 2048), 20)
        XCTAssertEqual(QWQSAEncoders.recommendedNAXSplits(rows: 1, kvHeads: 4, pos0: 2048), 20)
        XCTAssertEqual(QWQSAEncoders.recommendedNAXSplits(rows: 4, kvHeads: 2, pos0: 2048), 10)
        XCTAssertEqual(QWQSAEncoders.recommendedNAXSplits(rows: 8, kvHeads: 2, pos0: 2048), 5)
        XCTAssertEqual(QWQSAEncoders.recommendedNAXSplits(rows: 1, kvHeads: 2, pos0: 256), 3)
        XCTAssertEqual(FNKVStorageMode.f32.sparseGatedNAXSplitKernelName, "qwg_attn_sparse_gated_nax_split_f32")
        XCTAssertEqual(FNKVStorageMode.f16.sparseGatedNAXSplitKernelName, "qwg_attn_sparse_gated_nax_split_f16")
        XCTAssertEqual(FNKVStorageMode.q8.sparseGatedNAXSplitKernelName, "qwg_attn_sparse_gated_nax_split_q8")
        XCTAssertEqual(FNKVStorageMode.q4.sparseGatedNAXSplitKernelName, "qwg_attn_sparse_gated_nax_split_q4")
        XCTAssertEqual(FNKVStorageMode.sparseGatedNAXCombineKernelName, "qwg_attn_sparse_gated_nax_combine")

        let nh = 24, nkv = 2, D = 256, rot = 64
        let arena = try QWArena(hal: Self.hal, weights: 2 << 20, activations: 64 << 20, kv: 64 << 20, gdnStates: 0)
        let dummyW = try arena.weightsRegion().allocate(QWTensorShape([256], .f16))
        let dummyView = try XCTUnwrap(QWWeightView(blocks: dummyW, n: 16, k: 32, isRotated: true))
        let dummyNorm = try arena.activationsRegion().allocate(QWTensorShape([D], .f32))
        let mixer = FNGPUAttnMixer(
            bank: dummyView, oProj: dummyView, qNorm: dummyNorm, kNorm: dummyNorm, iqNorm: dummyNorm, ikNorm: dummyNorm,
            heads: nh, kvHeads: nkv, headDim: D, indexHeads: 4, indexKVHeads: 1, indexHeadDim: 128,
            rotaryDim: rot, compress: 4, blockTopK: 512, bankRows: nh * 2 * D + 2 * nkv * D + 5 * 128,
            rope: QWRopeCPU(rotaryDim: rot, theta: 10000.0))
        let st1 = try QWQSACacheState(arena: arena, mixer: mixer, hidden: 2560, capacity: 1024, kvMode: .q4)
        XCTAssertEqual(st1.maxSplits, 32)
        XCTAssertEqual(st1.splitPartO.shape.dims, [1, nh, 32, D])
        XCTAssertEqual(st1.splitPartML.shape.dims, [1, nh, 32, 2])
        let st4 = try QWQSACacheState(sharingCachesOf: st1, arena: arena, mixer: mixer, rows: 4)
        XCTAssertEqual(st4.splitPartO.shape.dims, [4, nh, 32, D])
        XCTAssertEqual(st4.splitPartML.shape.dims, [4, nh, 32, 2])
        let st12 = try QWQSACacheState(sharingCachesOf: st1, arena: arena, mixer: mixer, rows: 12)
        XCTAssertEqual(st12.splitPartO.shape.dims, [8, nh, 32, D])
        XCTAssertEqual(st12.splitPartML.shape.dims, [8, nh, 32, 2])
    }

    private func makeSplitKFixture(rows T: Int, heads nh: Int, kvHeads nkv: Int, pos0: Int,
                                  mode: FNKVStorageMode, maxSplits: Int = 32) throws -> SplitKFixture {
        let D = 256, cache = pos0 + T
        let arena = try QWArena(hal: Self.hal, weights: 1 << 20, activations: 64 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        var seed: UInt32 = 13579 &+ UInt32(T * 31 + nh * 7 + pos0)
        func rnd() -> Float {
            seed = seed &* 1664525 &+ 1013904223
            return Float(Int32(truncatingIfNeeded: seed)) * 1e-9 * 0.25
        }
        let qVals = (0..<(T * nh * D)).map { _ in rnd() }
        let gVals = (0..<(T * nh * D)).map { _ in rnd() }
        var listV = [Int32](repeating: 0, count: T * 512)
        for t in 0..<T {
            let complete = (pos0 + t + 1) / 4
            let baseBlk = max(0, complete - 512) / 2
            for i in 0..<min(512, complete) { listV[t * 512 + i] = Int32(baseBlk + i) }
        }
        let q = try act.allocate(QWTensorShape([T * nh * D], .f32))
        let gate = try act.allocate(QWTensorShape([T * nh * D], .f32))
        let list = try act.allocate(QWTensorShape([T * 512], .i32))
        let partO = try act.allocate(QWTensorShape([T, nh, maxSplits, D], .f32))
        let partML = try act.allocate(QWTensorShape([T, nh, maxSplits, 2], .f32))
        let outScalar = try act.allocate(QWTensorShape([T * nh * D], .f32))
        let outSplit = try act.allocate(QWTensorShape([T * nh * D], .f32))
        let outSplit16 = try act.allocate(QWTensorShape([T * nh * D], .f16))
        arena.write(q, from: qVals); arena.write(gate, from: gVals); arena.write(list, from: listV)

        let segs = cache * nkv
        let k: QWTensorValue, v: QWTensorValue, kMeta: QWTensorValue, vMeta: QWTensorValue
        switch mode {
        case .f32:
            k = try act.allocate(QWTensorShape([segs * D], .f32))
            v = try act.allocate(QWTensorShape([segs * D], .f32))
            kMeta = try act.allocate(QWTensorShape([1], .f16)); vMeta = kMeta
            arena.write(k, from: (0..<(segs * D)).map { _ in rnd() })
            arena.write(v, from: (0..<(segs * D)).map { _ in rnd() })
        case .f16:
            k = try act.allocate(QWTensorShape([segs * D], .f16))
            v = try act.allocate(QWTensorShape([segs * D], .f16))
            kMeta = try act.allocate(QWTensorShape([1], .f16)); vMeta = kMeta
            arena.write(k, from: (0..<(segs * D)).map { _ in Float16(rnd()).bitPattern })
            arena.write(v, from: (0..<(segs * D)).map { _ in Float16(rnd()).bitPattern })
        case .q8:
            k = try act.allocate(QWTensorShape([segs * (D / 2)], .f16))
            v = try act.allocate(QWTensorShape([segs * (D / 2)], .f16))
            kMeta = try act.allocate(QWTensorShape([segs], .f16))
            vMeta = try act.allocate(QWTensorShape([segs], .f16))
            let kQ = (0..<(segs * D)).map { _ in Int8(max(-127, min(127, Int((rnd() * 200.0).rounded())))) }
            let vQ = (0..<(segs * D)).map { _ in Int8(max(-127, min(127, Int((rnd() * 200.0).rounded())))) }
            arena.copyIn(k, from: kQ.withUnsafeBufferPointer { Data(buffer: $0) })
            arena.copyIn(v, from: vQ.withUnsafeBufferPointer { Data(buffer: $0) })
            arena.write(kMeta, from: (0..<segs).map { _ in Float16(0.005).bitPattern })
            arena.write(vMeta, from: (0..<segs).map { _ in Float16(0.005).bitPattern })
        case .q4:
            k = try act.allocate(QWTensorShape([segs * (D / 4)], .f16))
            v = try act.allocate(QWTensorShape([segs * (D / 4)], .f16))
            kMeta = try act.allocate(QWTensorShape([segs * 4], .f16))
            vMeta = try act.allocate(QWTensorShape([segs * 4], .f16))
            arena.copyIn(k, from: Data((0..<(segs * (D / 2))).map { _ -> UInt8 in
                seed = seed &* 1664525 &+ 1013904223
                return UInt8(truncatingIfNeeded: seed >> 24)
            }))
            arena.copyIn(v, from: Data((0..<(segs * (D / 2))).map { _ -> UInt8 in
                seed = seed &* 1664525 &+ 1013904223
                return UInt8(truncatingIfNeeded: seed >> 24)
            }))
            let mPat = (0..<segs).flatMap { _ -> [UInt16] in
                [Float16(0.04).bitPattern, Float16(-0.3).bitPattern, Float16(0.04).bitPattern, Float16(-0.3).bitPattern]
            }
            arena.write(kMeta, from: mPat); arena.write(vMeta, from: mPat)
        }
        return SplitKFixture(
            arena: arena, q: q, gate: gate, list: list, k: k, v: v, kMeta: kMeta, vMeta: vMeta,
            partO: partO, partML: partML, outScalar: outScalar, outSplit: outSplit, outSplit16: outSplit16)
    }

    private static func splitRelErr(_ a: [Float], _ b: [Float]) -> Double {
        var s = 0.0, r = 0.0
        for i in 0..<a.count { let e = Double(a[i]) - Double(b[i]); s += e * e; r += Double(b[i]) * Double(b[i]) }
        return (s / max(r, 1e-30)).squareRoot()
    }

    func testSplitKNAXParityAcrossKVModesAndSplits() throws {
        try XCTSkipUnless(Self.hal.caps.isMetal4TensorCapable, "Sparse NAX attention requires Metal 4 tensor hardware")
        for mode: FNKVStorageMode in [.f32, .f16, .q8, .q4] {
            try checkSplitKNAX(rows: 1, heads: 16, kvHeads: 4, pos0: 300, mode: mode, splitsList: [1, 4, 20])
            try checkSplitKNAX(rows: 4, heads: 24, kvHeads: 2, pos0: 2500, mode: mode, splitsList: [1, 4, 20])
        }
    }

    func testSplitKM3ParityAcrossKVModesAndSplits() throws {
        XCTAssertEqual(FNKVStorageMode.f32.sparseGatedSplitKernelName, "qwg_attn_sparse_gated_split_f32")
        XCTAssertEqual(FNKVStorageMode.f16.sparseGatedSplitKernelName, "qwg_attn_sparse_gated_split_f16")
        XCTAssertEqual(FNKVStorageMode.q8.sparseGatedSplitKernelName, "qwg_attn_sparse_gated_split_q8")
        XCTAssertEqual(FNKVStorageMode.q4.sparseGatedSplitKernelName, "qwg_attn_sparse_gated_split_q4")
        for mode: FNKVStorageMode in [.f32, .f16, .q8, .q4] {
            try checkSplitKM3(rows: 1, heads: 16, kvHeads: 4, pos0: 300, mode: mode, splitsList: [1, 4, 20], maxSplits: 32)
            try checkSplitKM3(rows: 4, heads: 24, kvHeads: 2, pos0: 2500, mode: mode, splitsList: [1, 4, 20], maxSplits: 32)
        }
        try checkSplitKM3(rows: 1, heads: 24, kvHeads: 2, pos0: 2500, mode: .q4, splitsList: [20], maxSplits: 32, forcedThreads: 256)
    }

    private func checkSplitKNAX(rows T: Int, heads nh: Int, kvHeads nkv: Int, pos0: Int,
                                mode: FNKVStorageMode, splitsList: [Int]) throws {
        let D = 256, maxSplits = 32
        let fx = try makeSplitKFixture(rows: T, heads: nh, kvHeads: nkv, pos0: pos0, mode: mode, maxSplits: maxSplits)
        let arena = fx.arena
        let outNAX = try arena.activationsRegion().allocate(QWTensorShape([T * nh * D], .f32))

        guard let (cbRef, encRef) = Self.hal.begin() else { throw XCTSkip("no command buffer") }
        try QWQSAEncoders.encodeAttnSparseGatedF32(encRef, hal: Self.hal, q: fx.q, k: fx.k, v: fx.v, gate: fx.gate, list: fx.list,
                                              out: fx.outScalar, rows: T, heads: nh, kvHeads: nkv, pos0: pos0,
                                              kvMode: mode, kMeta: fx.kMeta, vMeta: fx.vMeta)
        encRef.setComputePipelineState(try Self.hal.pipeline(mode.sparseGatedNAXKernelName))
        encRef.bindTensors(fx.q, fx.k, fx.v, fx.gate, fx.list, outNAX, startIndex: 0)
        encRef.setUInt32s(T, nh, nkv, pos0, startIndex: 6)
        fx.kMeta.bind(encRef, index: 10); fx.vMeta.bind(encRef, index: 11); outNAX.bind(encRef, index: 12)
        encRef.setUInt32s(0, startIndex: 13)
        encRef.dispatchThreadgroups(MTLSize(width: T, height: nkv, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        Self.hal.end(cbRef, encRef)
        cbRef.waitUntilCompleted()
        XCTAssertNil(cbRef.error)

        let refScalar = arena.read(fx.outScalar, as: Float.self, count: T * nh * D)
        let refNAX = arena.read(outNAX, as: Float.self, count: T * nh * D)
        for sp in splitsList {
            arena.write(fx.partO, from: [Float](repeating: .nan, count: T * nh * maxSplits * D))
            guard let (cb, enc) = Self.hal.begin() else { throw XCTSkip("no command buffer") }
            try QWQSAEncoders.encodeAttnSparseGatedF32(enc, hal: Self.hal, q: fx.q, k: fx.k, v: fx.v, gate: fx.gate, list: fx.list,
                                                  out: fx.outSplit, rows: T, heads: nh, kvHeads: nkv, pos0: pos0,
                                                  kvMode: mode, kMeta: fx.kMeta, vMeta: fx.vMeta,
                                                  splitPartO: fx.partO, splitPartML: fx.partML, maxSplits: maxSplits, splits: sp)
            Self.hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let got = arena.read(fx.outSplit, as: Float.self, count: T * nh * D)
            XCTAssertLessThan(Self.splitRelErr(got, refNAX), sp == 1 ? 1e-6 : 5e-4,
                              "Split-K vs unsplit NAX mismatch (mode=\(mode), T=\(T), splits=\(sp))")
            XCTAssertLessThan(Self.splitRelErr(got, refScalar), 3e-3,
                              "Split-K vs scalar mismatch (mode=\(mode), T=\(T), splits=\(sp))")
        }
        if mode == .q4 && T == 1 {
            guard let (cb16, enc16) = Self.hal.begin() else { throw XCTSkip("no command buffer") }
            try QWQSAEncoders.encodeAttnSparseGatedF32(enc16, hal: Self.hal, q: fx.q, k: fx.k, v: fx.v, gate: fx.gate, list: fx.list,
                                                  out: fx.outSplit, rows: T, heads: nh, kvHeads: nkv, pos0: pos0,
                                                  kvMode: mode, kMeta: fx.kMeta, vMeta: fx.vMeta, out16: fx.outSplit16,
                                                  splitPartO: fx.partO, splitPartML: fx.partML, maxSplits: maxSplits, splits: 20)
            Self.hal.end(cb16, enc16)
            cb16.waitUntilCompleted()
            XCTAssertNil(cb16.error)
            let got16 = arena.read(fx.outSplit16, as: UInt16.self, count: T * nh * D).map { Float(Float16(bitPattern: $0)) }
            XCTAssertLessThan(Self.splitRelErr(got16, refNAX), 2e-3, "Split-K out16 mismatch")
        }
    }

    private func checkSplitKM3(rows T: Int, heads nh: Int, kvHeads nkv: Int, pos0: Int,
                               mode: FNKVStorageMode, splitsList: [Int], maxSplits: Int,
                               forcedThreads: Int? = nil) throws {
        let D = 256
        let fx = try makeSplitKFixture(rows: T, heads: nh, kvHeads: nkv, pos0: pos0, mode: mode, maxSplits: maxSplits)
        let arena = fx.arena
        let gqa = nh / max(1, nkv)
        let scalarName = (T >= 2 || pos0 >= 64) && nh % 3 == 0 && gqa % 3 == 0
            ? mode.sparseGatedGQA3KernelName : mode.sparseGatedKernelName
        guard let (cbRef, encRef) = Self.hal.begin() else { throw XCTSkip("no command buffer") }
        encRef.setComputePipelineState(try Self.hal.pipeline(scalarName))
        encRef.bindTensors(fx.q, fx.k, fx.v, fx.gate, fx.list, fx.outScalar, startIndex: 0)
        encRef.setUInt32s(T, nh, nkv, pos0, startIndex: 6)
        fx.kMeta.bind(encRef, index: 10); fx.vMeta.bind(encRef, index: 11); fx.outScalar.bind(encRef, index: 12)
        encRef.setUInt32s(0, startIndex: 13)
        let refTG = scalarName == mode.sparseGatedGQA3KernelName ? T * (nh / 3) : T * nh
        encRef.dispatchThreadgroups(MTLSize(width: refTG, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        Self.hal.end(cbRef, encRef)
        cbRef.waitUntilCompleted()
        XCTAssertNil(cbRef.error)
        let refScalar = arena.read(fx.outScalar, as: Float.self, count: T * nh * D)

        let splitPSO = try Self.hal.pipeline(mode.sparseGatedSplitKernelName)
        let combinePSO = try Self.hal.pipeline(FNKVStorageMode.sparseGatedNAXCombineKernelName)
        let maxSGs = max(1, splitPSO.effectiveMaxThreadsPerThreadgroup / 32)
        let splitThreads = forcedThreads ?? (min(gqa, maxSGs) * 32)

        for sp in splitsList {
            arena.write(fx.partO, from: [Float](repeating: .nan, count: T * nh * maxSplits * D))
            guard let (cb, enc) = Self.hal.begin() else { throw XCTSkip("no command buffer") }
            enc.setComputePipelineState(splitPSO)
            enc.bindTensors(fx.q, fx.k, fx.v, fx.list, fx.partO, fx.partML, startIndex: 0)
            enc.setUInt32s(T, nh, nkv, pos0, sp, startIndex: 6)
            fx.kMeta.bind(enc, index: 11); fx.vMeta.bind(enc, index: 12)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: T, height: nkv, depth: sp),
                threadsPerThreadgroup: MTLSize(width: splitThreads, height: 1, depth: 1),
                pipeline: splitPSO)
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(combinePSO)
            enc.bindTensors(fx.partO, fx.partML, fx.gate, fx.outSplit, startIndex: 0)
            enc.setUInt32s(T, nh, sp, startIndex: 4)
            fx.outSplit.bind(enc, index: 7)
            enc.setUInt32s(0, startIndex: 8)
            enc.dispatchThreadgroups(MTLSize(width: T * nh, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            Self.hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let got = arena.read(fx.outSplit, as: Float.self, count: T * nh * D)
            XCTAssertLessThan(Self.splitRelErr(got, refScalar), 3e-3,
                              "M3 Split-K vs scalar mismatch (mode=\(mode), T=\(T), splits=\(sp), t=\(splitThreads))")
        }
    }

    func testMMAParityAcrossKVModesAndSplits() throws {
        try XCTSkipUnless(Self.hal.caps.supportsSimdgroupMMA, "QSA MMA test requires Apple Silicon GPU")
        for mode: FNKVStorageMode in [.f32, .f16, .q8, .q4] {
            try checkMMAParity(rows: 2, heads: 12, kvHeads: 4, pos0: 37, mode: mode, splitsList: [])
            try checkMMAParity(rows: 1, heads: 16, kvHeads: 4, pos0: 300, mode: mode, splitsList: [1, 4, 20])
            try checkMMAParity(rows: 4, heads: 24, kvHeads: 2, pos0: 2500, mode: mode, splitsList: [1, 4, 20])
        }
    }

    private func checkMMAParity(rows T: Int, heads nh: Int, kvHeads nkv: Int, pos0: Int,
                                mode: FNKVStorageMode, splitsList: [Int]) throws {
        let D = 256, maxSplits = 32
        let fx = try makeSplitKFixture(rows: T, heads: nh, kvHeads: nkv, pos0: pos0, mode: mode, maxSplits: maxSplits)
        let arena = fx.arena
        let outMMA = try arena.activationsRegion().allocate(QWTensorShape([T * nh * D], .f32))
        let outMMA16 = try arena.activationsRegion().allocate(QWTensorShape([T * nh * D], .f16))

        let gqa = nh / max(1, nkv)
        let scalarName = (T >= 2 || pos0 >= 64) && nh % 3 == 0 && gqa % 3 == 0
            ? mode.sparseGatedGQA3KernelName : mode.sparseGatedKernelName
        guard let (cbRef, encRef) = Self.hal.begin() else { throw XCTSkip("no command buffer") }
        encRef.setComputePipelineState(try Self.hal.pipeline(scalarName))
        encRef.bindTensors(fx.q, fx.k, fx.v, fx.gate, fx.list, fx.outScalar, startIndex: 0)
        encRef.setUInt32s(T, nh, nkv, pos0, startIndex: 6)
        fx.kMeta.bind(encRef, index: 10); fx.vMeta.bind(encRef, index: 11); fx.outScalar.bind(encRef, index: 12)
        encRef.setUInt32s(0, startIndex: 13)
        let refTG = scalarName == mode.sparseGatedGQA3KernelName ? T * (nh / 3) : T * nh
        encRef.dispatchThreadgroups(MTLSize(width: refTG, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let mmaPSO = try Self.hal.pipeline(mode.sparseGatedMMAKernelName)
        encRef.setComputePipelineState(mmaPSO)
        encRef.bindTensors(fx.q, fx.k, fx.v, fx.gate, fx.list, outMMA, startIndex: 0)
        encRef.setUInt32s(T, nh, nkv, pos0, startIndex: 6)
        fx.kMeta.bind(encRef, index: 10); fx.vMeta.bind(encRef, index: 11); outMMA.bind(encRef, index: 12)
        encRef.setUInt32s(0, startIndex: 13)
        encRef.dispatchCheckedThreadgroups(MTLSize(width: T, height: nkv, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                                           pipeline: mmaPSO)
        Self.hal.end(cbRef, encRef)
        cbRef.waitUntilCompleted()
        XCTAssertNil(cbRef.error)

        let refScalar = arena.read(fx.outScalar, as: Float.self, count: T * nh * D)
        let gotMMA = arena.read(outMMA, as: Float.self, count: T * nh * D)
        XCTAssertLessThan(Self.splitRelErr(gotMMA, refScalar), 3e-3,
                          "MMA vs scalar mismatch (mode=\(mode), T=\(T), gqa=\(gqa), pos0=\(pos0))")

        if mode == .q4 && T == 2 {
            guard let (cb16, enc16) = Self.hal.begin() else { throw XCTSkip("no command buffer") }
            enc16.setComputePipelineState(mmaPSO)
            enc16.bindTensors(fx.q, fx.k, fx.v, fx.gate, fx.list, outMMA, startIndex: 0)
            enc16.setUInt32s(T, nh, nkv, pos0, startIndex: 6)
            fx.kMeta.bind(enc16, index: 10); fx.vMeta.bind(enc16, index: 11); outMMA16.bind(enc16, index: 12)
            enc16.setUInt32s(1, startIndex: 13)
            enc16.dispatchCheckedThreadgroups(MTLSize(width: T, height: nkv, depth: 1),
                                              threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                                              pipeline: mmaPSO)
            Self.hal.end(cb16, enc16)
            cb16.waitUntilCompleted()
            XCTAssertNil(cb16.error)
            let got16 = arena.read(outMMA16, as: UInt16.self, count: T * nh * D).map { Float(Float16(bitPattern: $0)) }
            XCTAssertLessThan(Self.splitRelErr(got16, refScalar), 3e-3, "MMA out16 mismatch")
        }

        let splitPSO = try Self.hal.pipeline(mode.sparseGatedMMASplitKernelName)
        let combinePSO = try Self.hal.pipeline(FNKVStorageMode.sparseGatedNAXCombineKernelName)
        for sp in splitsList {
            arena.write(fx.partO, from: [Float](repeating: .nan, count: T * nh * maxSplits * D))
            guard let (cb, enc) = Self.hal.begin() else { throw XCTSkip("no command buffer") }
            enc.setComputePipelineState(splitPSO)
            enc.bindTensors(fx.q, fx.k, fx.v, fx.list, fx.partO, fx.partML, startIndex: 0)
            enc.setUInt32s(T, nh, nkv, pos0, sp, startIndex: 6)
            fx.kMeta.bind(enc, index: 11); fx.vMeta.bind(enc, index: 12)
            enc.dispatchCheckedThreadgroups(MTLSize(width: T, height: nkv, depth: sp),
                                              threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                                              pipeline: splitPSO)
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(combinePSO)
            enc.bindTensors(fx.partO, fx.partML, fx.gate, fx.outSplit, startIndex: 0)
            enc.setUInt32s(T, nh, sp, startIndex: 4)
            fx.outSplit.bind(enc, index: 7)
            enc.setUInt32s(0, startIndex: 8)
            enc.dispatchThreadgroups(MTLSize(width: T * nh, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            Self.hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let got = arena.read(fx.outSplit, as: Float.self, count: T * nh * D)
            XCTAssertLessThan(Self.splitRelErr(got, gotMMA), sp == 1 ? 1e-6 : 5e-4,
                              "MMA Split-K vs unsplit MMA mismatch (mode=\(mode), T=\(T), splits=\(sp))")
            XCTAssertLessThan(Self.splitRelErr(got, refScalar), 3e-3,
                              "MMA Split-K vs scalar mismatch (mode=\(mode), T=\(T), splits=\(sp))")
        }
    }
}
