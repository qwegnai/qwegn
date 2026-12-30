// QWQSACacheStateTests.swift — Layer-4 QSA cache state, partition isolation, and storage mode unit tests.
import XCTest
import Foundation
@testable import QWAttn
import QWCore
import QWHAL
import QWAlloc
import QWRope

private struct QWQSAMixerConfig: QWQSAMixerSpec, Sendable {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let indexHeads: Int
    let indexHeadDim: Int
    let rotaryDim: Int
    let compress: Int
    let blockTopK: Int
    let bankRows: Int
    let rope: QWRopeCPU
}

final class QWQSACacheStateTests: XCTestCase {
    private static func makeHAL() throws -> QWHal {
        try QWHal(geometry: .qwen38_27b)
    }

    private static func makeMixer(
        heads: Int = 16,
        kvHeads: Int = 4,
        headDim: Int = 256,
        indexHeads: Int = 4,
        indexHeadDim: Int = 128,
        rotaryDim: Int = 64,
        compress: Int = 4,
        blockTopK: Int = 512
    ) -> QWQSAMixerConfig {
        let bankRows = heads * 2 * headDim + 2 * kvHeads * headDim + indexHeads * indexHeadDim + indexHeadDim
        return QWQSAMixerConfig(
            heads: heads,
            kvHeads: kvHeads,
            headDim: headDim,
            indexHeads: indexHeads,
            indexHeadDim: indexHeadDim,
            rotaryDim: rotaryDim,
            compress: compress,
            blockTopK: blockTopK,
            bankRows: bankRows,
            rope: QWRopeCPU(rotaryDim: rotaryDim, theta: 10000.0)
        )
    }

    func testKVStorageModeResolveAndRejectInvalid() throws {
        XCTAssertEqual(try FNKVStorageMode.resolve(nil), .f16)
        XCTAssertEqual(try FNKVStorageMode.resolve(""), .f16)
        XCTAssertEqual(try FNKVStorageMode.resolve("auto"), .f16)
        XCTAssertEqual(try FNKVStorageMode.resolve("Q4"), .q4)
        XCTAssertEqual(try FNKVStorageMode.resolve("q8"), .q8)
        XCTAssertEqual(try FNKVStorageMode.resolve("f32"), .f32)
        XCTAssertEqual(QWQSAKVStorageMode.f16.perTokenBytes, 31_296)
        XCTAssertEqual(FNKVStorageMode.q4.prepKernelName, "qwg_attn_prep_q4")
        XCTAssertEqual(FNKVStorageMode.q8.sparseGatedNAXKernelName, "qwg_attn_sparse_gated_nax_q8")
        XCTAssertThrowsError(try FNKVStorageMode.resolve("int2")) { error in
            XCTAssertEqual(error as? QWQSAError, .kvModeNotImplemented("int2"))
        }
    }

    func testCachePartitionIsolationAndSharedVerifyState() throws {
        let hal = try Self.makeHAL()
        let cap = 1024
        let mixer = Self.makeMixer()
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 128 << 20, gdnStates: 0)
        let state: FNGPUAttnDecodeState = try QWQSACacheState(
            arena: arena, mixer: mixer, hidden: 2560, capacity: cap, kvMode: .q8
        )
        XCTAssertEqual(state.fullCapacity, cap)
        XCTAssertEqual(state.capacity, cap)

        var kOffsets: [Int] = []
        var idxOffsets: [Int] = []
        var poolOffsets: [Int] = []
        for slot in 0..<4 {
            state.selectPartition(slot: slot, totalSlots: 4, mixer: mixer)
            XCTAssertEqual(state.capacity, cap / 4)
            kOffsets.append(state.k.offset)
            idxOffsets.append(state.indexK.offset)
            poolOffsets.append(state.pooled.offset)
        }
        for slot in 1..<4 {
            XCTAssertGreaterThan(kOffsets[slot], kOffsets[slot - 1])
            XCTAssertGreaterThan(idxOffsets[slot], idxOffsets[slot - 1])
            XCTAssertGreaterThan(poolOffsets[slot], poolOffsets[slot - 1])
        }
        state.selectPartition(slot: 0, totalSlots: 1, mixer: mixer)
        XCTAssertEqual(state.capacity, cap)
        XCTAssertEqual(state.k.offset, kOffsets[0])

        let verifyState = try QWQSACacheState(sharingCachesOf: state, arena: arena, mixer: mixer, rows: 4)
        XCTAssertEqual(verifyState.rows, 4)
        XCTAssertEqual(verifyState.k.offset, state.k.offset)
        XCTAssertEqual(verifyState.pooled.offset, state.pooled.offset)

        let views = state.kvViews(pos: 8, count: 4, kvHeads: mixer.kvHeads, headDim: mixer.headDim)
        XCTAssertEqual(views.k.shape.elementCount, 4 * mixer.kvHeads * (mixer.headDim / 2))
        XCTAssertEqual(views.kMeta.shape.elementCount, 4 * mixer.kvHeads)
    }

    func testAllocateLSAClustersAndSelectionLimitError() throws {
        let hal = try Self.makeHAL()
        let mixer = Self.makeMixer()
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 32 << 20, gdnStates: 0)
        let state = try QWQSACacheState(arena: arena, mixer: mixer, hidden: 2560, capacity: 1024, kvMode: .q4)
        let emReg = try QWQSACacheState.allocateLSAClusters(
            hal: hal, kvCap: 8192, indexHeadDim: mixer.indexHeadDim, states: [(state, nil)]
        )
        XCTAssertGreaterThan(emReg.length, 0)
        XCTAssertEqual(state.lsaClusters?.isEmeans, true)

        let tinyScores = try arena.activationsRegion().allocate(QWTensorShape([1], .i32))
        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        XCTAssertThrowsError(try QWQSAEncoders.encodeQSASelect(
            enc, hal: hal, idxQ: state.idxQ, pooled: state.pooled, list: state.list,
            rows: 1, blockTopK: 512, pos0: 16, scores: tinyScores
        )) { error in
            XCTAssertEqual(error as? QWQSAError, .selectionLimitExceeded(positions: 17, limit: 4))
        }
        hal.end(cb, enc)
        cb.waitUntilCompleted()
    }

    func testPolarSlot0RelocationAndExtraSlotMigrationPreserveExactSidecarsWithoutBleed() throws {
        let hal = try Self.makeHAL()
        guard hal.caps.isMetal4TensorCapable else {
            throw XCTSkip("Polar MZF sidecar layout requires Metal 4 tensor capability")
        }
        for dim in [128, 256] {
            try verifyPolarRelocationAndMigration(hal: hal, indexHeadDim: dim)
        }
    }

    private func verifyPolarRelocationAndMigration(hal: QWHal, indexHeadDim: Int) throws {
        let cap = 32_768
        let nibBytes = max(64, indexHeadDim / 2)
        let mixer = Self.makeMixer(indexHeadDim: indexHeadDim)
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 256 << 20, gdnStates: 0)
        let state = try QWQSACacheState(
            arena: arena, mixer: mixer, hidden: 2560, capacity: cap, kvMode: .q8, mzfMode: .full
        )
        let verify = try QWQSACacheState(sharingCachesOf: state, arena: arena, mixer: mixer, rows: 8)
        XCTAssertTrue(state.mzfMode.usesPolarSidecars)
        XCTAssertEqual(state.indexKRingCap, QWQSACacheState.mzfMaxRingRows)

        let usedTokens = 515
        let usedBlocks = (usedTokens + 3) / 4
        let rowBytes = mixer.indexHeadDim * 2
        let poolPtr = arena.cpuPointer(of: state.fullPooled).assumingMemoryBound(to: UInt8.self)
        let singleRmsOff = QWQSACacheState.polarPooledLayout(blocks: cap / 4, indexHeadDim: indexHeadDim).rmsByteOff
        for b in 0..<(usedBlocks * nibBytes) { poolPtr[b] = UInt8((b * 17 + 5) & 0xFF) }
        for b in 0..<(usedBlocks * 2) { poolPtr[singleRmsOff + b] = UInt8((b * 31 + 9) & 0xFF) }
        var expectedTrailing = Data(count: 4 * rowBytes)
        for i in 0..<expectedTrailing.count { expectedTrailing[i] = UInt8((i * 13 + 3) & 0xFF) }
        expectedTrailing.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            if let src = raw.baseAddress {
                _ = state.restoreTrailingIndexKRows(arena: arena, from: src, tokenCount: usedTokens)
            }
        }
        state.multipoleState?.builtPages = 2

        let expectedNibbles = Data(bytes: poolPtr, count: usedBlocks * nibBytes)
        let expectedRms = Data(bytes: poolPtr.advanced(by: singleRmsOff), count: usedBlocks * 2)

        state.relocateSlot0PolarToPartition(totalSlots: 4, usedTokens: usedTokens, mixer: mixer, arena: arena)
        verify.syncPartitionViews(from: state)
        XCTAssertEqual(state.capacity, cap / 4)
        XCTAssertEqual(verify.pooledPolarRmsByteOff, state.pooledPolarRmsByteOff)
        XCTAssertEqual(state.captureTrailingIndexKRows(arena: arena, tokenCount: usedTokens), expectedTrailing)
        XCTAssertEqual(Data(bytes: poolPtr, count: usedBlocks * nibBytes), expectedNibbles)
        XCTAssertEqual(Data(bytes: poolPtr.advanced(by: state.pooledPolarRmsByteOff), count: usedBlocks * 2), expectedRms)
        for b in 0..<(usedBlocks * 2) {
            XCTAssertEqual(poolPtr[singleRmsOff + b], 0, "Vacated single-slot RMS bytes must be zeroed (dim=\(indexHeadDim))")
        }

        state.migratePartitionToFullSlot0(fromSlot: 0, totalSlots: 4, usedTokens: usedTokens, mixer: mixer, arena: arena)
        verify.syncPartitionViews(from: state)
        XCTAssertEqual(state.capacity, cap)
        XCTAssertEqual(state.captureTrailingIndexKRows(arena: arena, tokenCount: usedTokens), expectedTrailing)
        XCTAssertEqual(Data(bytes: poolPtr, count: usedBlocks * nibBytes), expectedNibbles)
        XCTAssertEqual(Data(bytes: poolPtr.advanced(by: singleRmsOff), count: usedBlocks * 2), expectedRms)
        XCTAssertEqual(state.multipoleState?.builtPages, 2)

        state.selectPartition(slot: 2, totalSlots: 4, mixer: mixer)
        let s2Tokens = 261
        let s2Blocks = (s2Tokens + 3) / 4
        let kvRowBytes = state.fullK.bytes / cap
        let s2KPtr = arena.cpuPointer(of: state.k).assumingMemoryBound(to: UInt8.self)
        for i in 0..<(s2Tokens * kvRowBytes) { s2KPtr[i] = UInt8((i * 7 + 1) & 0xFF) }
        let expectedS2K = Data(bytes: s2KPtr, count: s2Tokens * kvRowBytes)
        let s2PoolPtr = arena.cpuPointer(of: state.pooled).assumingMemoryBound(to: UInt8.self)
        for i in 0..<(s2Blocks * nibBytes) { s2PoolPtr[i] = UInt8((i * 19 + 11) & 0xFF) }
        for i in 0..<(s2Blocks * 2) { s2PoolPtr[state.pooledPolarRmsByteOff + i] = UInt8((i * 23 + 7) & 0xFF) }
        let expectedS2Nib = Data(bytes: s2PoolPtr, count: s2Blocks * nibBytes)
        let expectedS2Rms = Data(bytes: s2PoolPtr.advanced(by: state.pooledPolarRmsByteOff), count: s2Blocks * 2)
        expectedTrailing.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            if let src = raw.baseAddress {
                _ = state.restoreTrailingIndexKRows(arena: arena, from: src, tokenCount: s2Tokens)
            }
        }
        state.multipoleState?.builtPages = 1

        state.migratePartitionToFullSlot0(fromSlot: 2, totalSlots: 4, usedTokens: s2Tokens, mixer: mixer, arena: arena)
        XCTAssertEqual(state.capacity, cap)
        XCTAssertEqual(Data(bytes: arena.cpuPointer(of: state.fullK), count: s2Tokens * kvRowBytes), expectedS2K)
        XCTAssertEqual(Data(bytes: poolPtr, count: s2Blocks * nibBytes), expectedS2Nib)
        XCTAssertEqual(Data(bytes: poolPtr.advanced(by: singleRmsOff), count: s2Blocks * 2), expectedS2Rms)
        XCTAssertEqual(state.captureTrailingIndexKRows(arena: arena, tokenCount: s2Tokens), expectedTrailing)
        XCTAssertEqual(state.multipoleState?.builtPages, 1)
    }
}
