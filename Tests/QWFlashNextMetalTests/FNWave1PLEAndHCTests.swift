// FNWave1PLEAndHCTests.swift — Bit-exact parity tests for Wave 1 PLE history ring roll
// and fused VQ2/VQ4 gather + H_32 rotation.
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
@testable import QWHyperPLE
@testable import QWQuant

final class FNWave1PLEAndHCTests: XCTestCase {
    private func makeHal() throws -> QWHal {
        do { return try QWHal(geometry: .qwen38_27b) }
        catch { throw XCTSkip("QWHal unavailable: \(error)") }
    }

    func testPLEHistoryRingMatchesSerialRollBitExact() throws {
        let hal = try makeHal()
        let width = 512, hl = 6, rows = 7, parity = 5
        let slotCount = hl * width
        let arena = try QWArena(hal: hal, weights: 64 << 10, activations: 8 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()

        let ringSerial = try act.allocate(QWTensorShape([8 * slotCount], .f32))
        let ringFused = try act.allocate(QWTensorShape([8 * slotCount], .f32))
        let gvNorm = try act.allocate(QWTensorShape([rows * width], .f32))

        let initRing = (0..<(8 * slotCount)).map { Float(sin(Double($0) * 0.017)) }
        let gvVals = (0..<(rows * width)).map { Float(cos(Double($0) * 0.029)) }
        arena.write(ringSerial, from: initRing)
        arena.write(ringFused, from: initRing)
        arena.write(gvNorm, from: gvVals)

        let serSlots = (0..<8).map { ringSerial.slice(byteOffset: $0 * slotCount * 4, count: slotCount, dtype: .f32) }
        let fusedBase = ringFused.slice(byteOffset: 0, count: 8 * slotCount, dtype: .f32)
        let fusedOld = ringFused.slice(byteOffset: parity * slotCount * 4, count: slotCount, dtype: .f32)

        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        var curP = parity
        for t in 0..<rows {
            let nxtP = (curP + 1) & 7
            let rowGV = gvNorm.slice(byteOffset: t * width * 4, count: width, dtype: .f32)
            try QWGemm.encodeFnPLEHistory(enc, hal: hal, oldHist: serSlots[curP], gvNorm: rowGV,
                                          newHist: serSlots[nxtP], width: width, historyRows: hl, rows: 1)
            curP = nxtP
        }
        try QWGemm.encodeFnPLEHistoryRing(enc, hal: hal, oldHist: fusedOld, gvNorm: gvNorm,
                                          ringBase: fusedBase, width: width, historyRows: hl,
                                          rows: rows, parity: parity)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let serSrc = ringSerial.region.buffer.contents().advanced(by: ringSerial.region.base + ringSerial.offset)
        let serData = withExtendedLifetime(ringSerial.region.buffer) {
            Data(bytes: serSrc, count: ringSerial.bytes)
        }
        let fusedSrc = ringFused.region.buffer.contents().advanced(by: ringFused.region.base + ringFused.offset)
        let fusedData = withExtendedLifetime(ringFused.region.buffer) {
            Data(bytes: fusedSrc, count: ringFused.bytes)
        }
        XCTAssertEqual(fusedData, serData)
    }

    func testPLEVQ2AndVQ4GatherFusedH32MatchesSeparateH32BitExact() throws {
        let hal = try makeHal()
        for dtype in [QWNgramDType.vq2g32, QWNgramDType.vq4g32] {
            let isVQ4 = dtype == .vq4g32
            let headDim = 128, groups = headDim / 32, entryCount = 48
            let cbElems = isVQ4 ? 1024 : 512
            var cbBits = [UInt16](repeating: 0, count: cbElems)
            let zeroElems = isVQ4 ? 4 : 2
            for i in zeroElems..<cbElems { cbBits[i] = Float16(sin(Float(i + 1) * 0.13) * 0.7).bitPattern }
            let groupBytes = isVQ4 ? 10 : 18
            let rowBytes = groups * groupBytes
            let rps = 4096 / rowBytes
            let header = try QWNgramFormat.makeHeader(version: 3, dtype: dtype,
                                                      entryCount: UInt64(entryCount),
                                                      headDim: UInt16(headDim), rowBytes: UInt16(rowBytes),
                                                      l1Hot: 0, codebook: cbBits)
            let sectors = (entryCount + rps - 1) / rps
            var fileBytes = [UInt8](repeating: 0, count: 4096 + sectors * 4096)
            fileBytes.replaceSubrange(0..<4096, with: header)
            for r in 0..<entryCount {
                let off = 4096 + (r / rps) * 4096 + (r % rps) * rowBytes
                for g in 0..<groups {
                    let gOff = off + g * groupBytes
                    let codeCount = isVQ4 ? 8 : 16
                    for b in 0..<codeCount { fileBytes[gOff + b] = UInt8((r * 13 + g * 7 + b * 5) & 0xFF) }
                    let sBits = Float16(0.25 + 0.1 * Float((r + g) % 5)).bitPattern
                    fileBytes[gOff + codeCount] = UInt8(sBits & 0xFF)
                    fileBytes[gOff + codeCount + 1] = UInt8(sBits >> 8)
                }
            }
            guard let tableBuf = hal.device.makeBuffer(bytes: fileBytes, length: fileBytes.count, options: .storageModeShared) else {
                throw XCTSkip("table buffer alloc failed")
            }
            let table = FNGPUPLETable(buffer: tableBuf, headDim: headDim, entryCount: entryCount,
                                      dataOffset: 4096, rowsPerSector: rps, rowBytes: rowBytes, dtype: dtype)
            let arena = try QWArena(hal: hal, weights: 64 << 10, activations: 2 << 20, kv: 0, gdnStates: 0)
            let act = arena.activationsRegion()
            let numTargets = 2, rowsPerTarget = 4, totalRows = numTargets * rowsPerTarget
            let rowIds = try act.allocate(QWTensorShape([totalRows], .i32))
            let dstOffRef = try act.allocate(QWTensorShape([numTargets * 2], .i32))
            let dstOffFused = try act.allocate(QWTensorShape([numTargets * 2], .i32))
            let rawOut = try act.allocate(QWTensorShape([totalRows * headDim], .f32))
            let rotRef = try act.allocate(QWTensorShape([totalRows * headDim], .f32))
            let rotFused = try act.allocate(QWTensorShape([totalRows * headDim], .f32))

            arena.write(rowIds, from: (0..<totalRows).map { Int32(($0 * 7 + 3) % entryCount) })
            let refBase = UInt64(rawOut.offset / 4), fusedBase = UInt64(rotFused.offset / 4)
            arena.write(dstOffRef, from: (0..<numTargets).map { Int64(refBase + UInt64($0 * rowsPerTarget * headDim)) })
            arena.write(dstOffFused, from: (0..<numTargets).map { Int64(fusedBase + UInt64($0 * rowsPerTarget * headDim)) })

            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try QWGemm.encodeFnPLEVQ2Gather(enc, hal: hal, table: table, rowIds: rowIds,
                                            targetFloatOffsets: dstOffRef, outRegion: act.region,
                                            rowsPerTarget: rowsPerTarget, numTargets: numTargets, applyH32: false)
            try QWGemm.encodeH32F32(enc, hal: hal, x: rawOut, out: rotRef, rows: totalRows, hidden: headDim)
            try QWGemm.encodeFnPLEVQ2Gather(enc, hal: hal, table: table, rowIds: rowIds,
                                            targetFloatOffsets: dstOffFused, outRegion: act.region,
                                            rowsPerTarget: rowsPerTarget, numTargets: numTargets, applyH32: true)
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let a = arena.read(rotRef, as: Float.self, count: totalRows * headDim)
            let b = arena.read(rotFused, as: Float.self, count: totalRows * headDim)
            XCTAssertEqual(b, a, "fused H32 mismatch for \(dtype)")
        }
    }
}
