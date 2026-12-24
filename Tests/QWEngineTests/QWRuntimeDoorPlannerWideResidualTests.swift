import Foundation
import XCTest
import QWCore
import QWHAL
import QWKV
import QWQuant
@testable import QWEngine

final class QWRuntimeDoorPlannerWideResidualTests: XCTestCase {
    private static let naxCaps = QWDeviceCaps(
        name: "Apple M5 Max",
        familyApple7: true,
        familyApple8: true,
        familyApple9: true,
        familyApple10: true,
        familyApple11: false,
        unifiedMemory: true,
        maxWorkingSetBytes: 96 << 30,
        maxBufferLength: 64 << 30,
        gpuCores: 40,
        threadsPerTG: 1024,
        measuredReadBWBps: nil,
        measuredL2BWBps: nil,
        isSimulated: true
    )

    private static func makeMinimalSWARPack(at url: URL) throws {
        let stripBytes = 64 + 384 // N=16, K=64 -> 1 strip, 1 tile
        var blob = Data("QWP1".utf8)
        blob.append(Data(repeating: 0, count: 8))
        let pad0 = 16_384 - blob.count
        blob.append(Data(repeating: 0, count: pad0))
        let off = blob.count
        blob.append(Data(repeating: 0, count: stripBytes))
        let hdrObj: [String: Any] = [
            "provenance": ["source": "unit-test", "quant_recorded": "swar3_g64"],
            "tensors": [
                "lm_head.weight": [
                    "shape": [16, 64],
                    "hq4_off": off,
                    "hq": ["bits": 3, "group": 64, "vq": "swar1"],
                ]
            ],
        ]
        let hdr = try JSONSerialization.data(withJSONObject: hdrObj, options: [.sortedKeys])
        var hdrLen = UInt64(hdr.count).littleEndian
        withUnsafeBytes(of: &hdrLen) { (buf: UnsafeRawBufferPointer) in
            blob.replaceSubrange(4..<12, with: buf)
        }
        blob.append(hdr)
        try blob.write(to: url)
    }

    func testPlanWideResidualPrewarmsSWARKernels() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("wr-swar-door-\(UUID().uuidString).qwp")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try Self.makeMinimalSWARPack(at: tmp)

        let desc = QWModelDescriptor.qwen38_27b
        let pack = try QWQuant.Pack(url: tmp, descriptor: desc, skipIdentityCheck: true)
        let specs = QWRuntimeDoorPlanner.planWideResidual(
            geometry: QWModelGeometry(descriptor: desc),
            halCaps: Self.naxCaps,
            kvMode: .q4,
            pack: pack,
            hasMTP: true
        )
        let names = Set(specs.map(\.name))
        XCTAssertTrue(names.contains("qwg_quant_a8_perrow"))
        XCTAssertTrue(names.contains("qwg_gemv_swar3_a16"))
        XCTAssertTrue(names.contains("qwg_head_swar3_a16_argmax"))
        XCTAssertTrue(names.contains("qwg_gemm_swar3_nax"))
    }
}
