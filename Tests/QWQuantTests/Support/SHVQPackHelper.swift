// SHVQPackHelper.swift — Shared synthetic QWP1 SHVQ pack builder and dequant verifier for QWQuantTests.
import Foundation
import XCTest
@testable import QWCore
@testable import QWQuant

enum SHVQPackHelper {
    static func verifyQWP1RoundTrip(
        bits: Int,
        group: Int,
        rows: Int = 4,
        cols: Int = 64,
        denseName: String,
        expertName: String,
        tempPrefix: String,
        fillGroup: (_ row: Int, _ gBytes: Int, _ group: Int, _ block: inout [UInt8]) -> Void
    ) throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(tempPrefix)\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let gBytes = QWSHVQBlock.bytes(bits: bits, group: group)
        var denseSlab = Data()
        var expectedRotRows = [[Float]]()
        for r in 0..<rows {
            var block = [UInt8](repeating: 0, count: gBytes)
            let sc = Float16(0.03125 * Float(r + 1)).bitPattern
            block[0] = UInt8(sc & 0xFF)
            block[1] = UInt8(sc >> 8)
            fillGroup(r, gBytes, group, &block)
            var unpacked = [Float]()
            block.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                QWSHVQBlock.unpack(group: raw, bits: bits, group: group, into: &unpacked)
            }
            unpacked.withUnsafeMutableBufferPointer { buf in
                for off in stride(from: 0, to: cols, by: 32) {
                    QWQuant.fwht32OrthoBlock(buf.baseAddress! + off)
                }
            }
            expectedRotRows.append(unpacked)
            denseSlab.append(contentsOf: block)
        }

        var fileBytes = Data("QWP1".utf8)
        fileBytes.append(Data(repeating: 0, count: 60))
        let denseOff = fileBytes.count
        fileBytes.append(denseSlab)
        let pad = (64 - (fileBytes.count % 64)) % 64
        if pad > 0 { fileBytes.append(Data(repeating: 0, count: pad)) }
        let expOff = fileBytes.count
        fileBytes.append(denseSlab)
        fileBytes.append(denseSlab)

        let hdrObj: [String: Any] = [
            "provenance": [
                "geometry_hash": QWQuant.geometryHash,
                "model_id": "qwen3.8-27b",
                "geometry_digest": QWModelDescriptor.qwen38_27b.geometryDigestV2Hex,
            ],
            "tensors": [
                denseName: [
                    "shape": [rows, cols],
                    "hq4_off": denseOff,
                    "hq": ["bits": bits, "group": group, "vq": "shvq1"],
                ],
                expertName: [
                    "shape": [2, rows, cols],
                    "hq4_off": expOff,
                    "experts": 2,
                    "e_hq4": denseSlab.count,
                    "hq": ["bits": bits, "group": group, "vq": "shvq1"],
                ],
            ],
        ]
        let hdrData = try JSONSerialization.data(withJSONObject: hdrObj, options: [.sortedKeys])
        var hdrLenLE = UInt64(hdrData.count).littleEndian
        withUnsafeBytes(of: &hdrLenLE) { (raw: UnsafeRawBufferPointer) in
            fileBytes.replaceSubrange(4..<12, with: raw)
        }
        fileBytes.append(hdrData)

        let qwpURL = tmpDir.appendingPathComponent("model.qwp")
        try fileBytes.write(to: qwpURL)
        let pack = try QWQuant.Pack(url: qwpURL, descriptor: .qwen38_27b, skipIdentityCheck: true)
        let entry = try pack.entry(denseName)
        XCTAssertTrue(entry.isSHVQ)
        XCTAssertEqual(entry.hqBlockBytes, gBytes)

        let deq = try pack.dequantQ4g(denseName)
        let expectedFlat = expectedRotRows.flatMap { $0 }
        XCTAssertEqual(deq.count, expectedFlat.count)
        for i in 0..<deq.count {
            XCTAssertEqual(deq[i], expectedFlat[i], accuracy: 1e-6)
        }
        let deqExp1 = try pack.dequantExpertQ4g(expertName, expert: 1)
        for i in 0..<deqExp1.count {
            XCTAssertEqual(deqExp1[i], expectedFlat[i], accuracy: 1e-6)
        }
    }
}
