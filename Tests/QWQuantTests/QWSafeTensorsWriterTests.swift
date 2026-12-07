// QWSafeTensorsWriterTests.swift — Tests for streaming QWSafeTensorsWriter and QWBF16 F16->BF16 helpers.

import Foundation
import XCTest
@testable import QWQuant
import QWCore

final class QWSafeTensorsWriterTests: XCTestCase {
    func testStreamingWriterRoundTripAndMetadata() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwst-writer-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let outURL = dir.appendingPathComponent("out.safetensors")

        let specs: [QWSafeTensorsWriter.TensorSpec] = [
            .init(name: "input_ids", dtype: .i32, shape: [2, 3]),
            .init(name: "loss_mask", dtype: .u8, shape: [2, 3]),
            .init(name: "row_offsets", dtype: .i64, shape: [3]),
            .init(name: "taps_bf16_u16", dtype: .u16, shape: [5, 4]),
            .init(name: "topk_logprobs", dtype: .f16, shape: [5, 2]),
            .init(name: "empty_tail", dtype: .u8, shape: [0, 4]),
        ]
        let writer = try QWSafeTensorsWriter(
            url: outURL,
            tensors: specs,
            metadata: ["tokenizer_sha256": "abc123", "topk": "2"]
        )
        let ids: [Int32] = [10, 11, 12, 20, 21, 0]
        let mask: [UInt8] = [0, 1, 1, 0, 1, 0]
        let offs: [Int64] = [0, 3, 5]
        let tapsA: [UInt16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        let tapsB: [UInt16] = [13, 14, 15, 16, 17, 18, 19, 20]
        let lps: [UInt16] = (0..<10).map { Float16(-Float($0) * 0.25).bitPattern }

        try writer.append(tensor: "input_ids", elements: ids)
        try writer.append(tensor: "loss_mask", elements: mask)
        try writer.append(tensor: "row_offsets", elements: offs)
        try writer.append(tensor: "taps_bf16_u16", elements: tapsA)
        try writer.append(tensor: "taps_bf16_u16", elements: tapsB)
        try writer.append(tensor: "topk_logprobs", elements: lps)
        try writer.finish()

        let container = try QWSafeTensorsContainer(url: outURL)
        XCTAssertEqual(container.tensor("input_ids")?.dtype, .i32)
        XCTAssertEqual(container.tensor("taps_bf16_u16")?.dtype, .u16)
        XCTAssertEqual(container.tensor("empty_tail")?.byteLength, 0)
        let readIds: [Int32] = try container.withBytes(of: "input_ids") { raw in
            let ptr = raw.bindMemory(to: Int32.self)
            return Array(ptr)
        }
        XCTAssertEqual(readIds, ids)

        let readTaps: [UInt16] = try container.withBytes(of: "taps_bf16_u16") { raw in
            let ptr = raw.bindMemory(to: UInt16.self)
            return Array(ptr)
        }
        XCTAssertEqual(readTaps, tapsA + tapsB)
    }

    func testIncompleteOverflowAndDeinitCleanup() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwst-cleanup-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let outURL = dir.appendingPathComponent("aborted.safetensors")

        do {
            let writer = try QWSafeTensorsWriter(
                url: outURL,
                tensors: [.init(name: "x", dtype: .i32, shape: [2])]
            )
            let one: [Int32] = [42]
            try writer.append(tensor: "x", elements: one)
            XCTAssertThrowsError(try writer.finish()) { err in
                guard case QWSafeTensorsWriter.WriterError.incompleteTensor("x", 4, 8) = err else {
                    return XCTFail("unexpected error: \(err)")
                }
            }
            let two: [Int32] = [1, 2]
            XCTAssertThrowsError(try writer.append(tensor: "x", elements: two))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: outURL.path))
        let leftovers = try FileManager.default.contentsOfDirectory(atPath: dir.path)
        XCTAssertTrue(leftovers.isEmpty, "temp files must be unlinked on deinit: \(leftovers)")
    }

    func testBF16FromF16BitsRNEAndFiniteCheck() {
        XCTAssertEqual(QWBF16.fromF16BitsRNE(Float16(0.0).bitPattern), 0x0000)
        XCTAssertEqual(QWBF16.fromF16BitsRNE(Float16(-0.0).bitPattern), 0x8000)
        XCTAssertEqual(QWBF16.fromF16BitsRNE(Float16(1.5).bitPattern), 0x3FC0)
        XCTAssertEqual(QWBF16.fromF16BitsRNE(Float16.greatestFiniteMagnitude.bitPattern), 0x4780)
        XCTAssertEqual(QWBF16.fromF16BitsRNE(Float16.infinity.bitPattern), 0x7F80)
        XCTAssertEqual(QWBF16.fromF16BitsRNE(Float16.nan.bitPattern) & 0x7FC0, 0x7FC0)

        let srcOk: [UInt16] = [Float16(1.0).bitPattern, Float16(-2.5).bitPattern]
        var dst = [UInt16](repeating: 0, count: 2)
        let badOk = srcOk.withUnsafeBufferPointer { sb in
            dst.withUnsafeMutableBufferPointer { db in
                QWBF16.convertF16BufferToBF16CheckingFinite(src: sb.baseAddress!, dst: db.baseAddress!, count: 2)
            }
        }
        XCTAssertNil(badOk)
        XCTAssertEqual(dst, [0x3F80, 0xC020])

        let srcInf: [UInt16] = [Float16(1.0).bitPattern, Float16.infinity.bitPattern]
        let badInf = srcInf.withUnsafeBufferPointer { sb in
            dst.withUnsafeMutableBufferPointer { db in
                QWBF16.convertF16BufferToBF16CheckingFinite(src: sb.baseAddress!, dst: db.baseAddress!, count: 2)
            }
        }
        XCTAssertEqual(badInf, 1)
    }

    func testNoCacheOptionProducesByteIdenticalSafeTensors() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwst-nocache-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let cachedURL = dir.appendingPathComponent("cached.safetensors")
        let directURL = dir.appendingPathComponent("direct.safetensors")

        let specs: [QWSafeTensorsWriter.TensorSpec] = [
            .init(name: "hidden_in", dtype: .bf16, shape: [4, 3]),
            .init(name: "position_ids", dtype: .i32, shape: [4]),
        ]
        let meta = ["dtype": "BF16", "layer_index": "0"]
        let hidden: [UInt16] = (0..<12).map { UInt16(0x3F80 + $0) }
        let pos: [Int32] = [0, 1, 2, 3]

        for (url, noCache) in [(cachedURL, false), (directURL, true)] {
            let w = try QWSafeTensorsWriter(url: url, tensors: specs, metadata: meta, noCache: noCache)
            try w.append(tensor: "hidden_in", elements: hidden)
            try w.append(tensor: "position_ids", elements: pos)
            try w.finish()
        }
        XCTAssertEqual(try Data(contentsOf: cachedURL), try Data(contentsOf: directURL))
    }
}
