// QWDSparkWave2Tests.swift — Tests for DSpark .swar and .w4a8Swiz loading, prewarm, and scratch sizing.

import Foundation
import Metal
import XCTest
import QWCore
import QWHAL
import QWQuant
@testable import QWEngine

final class QWDSparkWave2Tests: XCTestCase {
    private static func makeTile16HQ4A8Data(n: Int, k: Int, group: Int) -> Data {
        let tileBytes = (group / 32) * 256 + 64
        let tiles = (n / 16) * (k / group)
        var data = Data(count: tiles * tileBytes)
        data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            let scBits = Float16(0.01).bitPattern
            let qsBytes = (group / 32) * 256
            for t in 0..<tiles {
                let base = t * tileBytes
                for r in 0..<16 {
                    let off = base + qsBytes + r * 4
                    ptr[off] = UInt8(scBits & 0xFF)
                    ptr[off + 1] = UInt8(scBits >> 8)
                }
            }
        }
        return data
    }

    private static func makeSWAR3Data(n: Int, k: Int) -> Data {
        let stripBytes = 64 + (k / 64) * 384
        let strips = n / 16
        var data = Data(count: strips * stripBytes)
        data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            var sc: Float = 0.01
            let scBytes = withUnsafeBytes(of: &sc) { Array($0) }
            for s in 0..<strips {
                let base = s * stripBytes
                for r in 0..<16 {
                    for b in 0..<4 { ptr[base + r * 4 + b] = scBytes[b] }
                }
            }
        }
        return data
    }

    private static func rewriteDSparkPack(
        url: URL,
        updates: [(name: String, bytes: Data, shape: [Int], hq: [String: Any], experts: Int?, eHq4: Int?)]
    ) throws {
        let baseData = try Data(contentsOf: url)
        let hdrLen = baseData.subdata(in: 4..<12).withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            Int(UInt64(littleEndian: raw.load(as: UInt64.self)))
        }
        var payload = Data(baseData.prefix(baseData.count - hdrLen))
        var hdrObj = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: baseData.suffix(hdrLen)) as? [String: Any]
        )
        var tensors = try XCTUnwrap(hdrObj["tensors"] as? [String: Any])
        for item in updates {
            let rem = payload.count % 16_384
            if rem != 0 { payload.append(Data(repeating: 0, count: 16_384 - rem)) }
            let off = payload.count
            payload.append(item.bytes)
            let tailRem = payload.count % 16_384
            if tailRem != 0 { payload.append(Data(repeating: 0, count: 16_384 - tailRem)) }
            var entry: [String: Any] = [
                "shape": item.shape,
                "hq4_off": off,
                "hq": item.hq,
            ]
            if let exp = item.experts, let per = item.eHq4 {
                entry["experts"] = exp
                entry["e_hq4"] = per
            }
            tensors[item.name] = entry
        }
        hdrObj["tensors"] = tensors
        let newHdr = try JSONSerialization.data(withJSONObject: hdrObj, options: [.sortedKeys])
        var newHdrLen = UInt64(newHdr.count).littleEndian
        withUnsafeBytes(of: &newHdrLen) { (buf: UnsafeRawBufferPointer) in
            payload.replaceSubrange(4..<12, with: buf)
        }
        payload.append(newHdr)
        try payload.write(to: url)
    }

    func testDSparkLoadsSWARAndHQ4A8AndPrewarmsWithoutFreezeMisses() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && MTLCreateSystemDefaultDevice() != nil,
            "Requires Apple Silicon Metal device"
        )
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-dspark-wave2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: rootDir) }
        try QWDSparkTests.buildSyntheticTargetAndDSparkPack(at: rootDir)

        let dsURL = rootDir.appendingPathComponent("dspark.qwp")
        let h = 256, moeInter = 64, moeLat = 64, nExp = 32, qLora = 128, hd = 512
        let qHeads = 16, oGroups = 2, oLora = 128
        let hq4a8Meta: [String: Any] = ["bits": 4, "group": 256, "vq": "hq4a8"]
        let hq4a8G64Meta: [String: Any] = ["bits": 4, "group": 64, "vq": "hq4a8"]
        let swarMeta: [String: Any] = ["bits": 3, "group": 64, "vq": "swar1"]
        let shvq4Meta: [String: Any] = ["bits": 4, "group": 32, "vq": "shvq1"]
        let shvq2Meta: [String: Any] = ["bits": 2, "group": 64, "vq": "shvq1"]

        let db = "dspark.layers.0."
        let expGUBytes = (0..<nExp).reduce(into: Data()) { acc, _ in
            acc.append(Self.makeSWAR3Data(n: 2 * moeInter, k: moeLat))
        }
        let expDnBytes = (0..<nExp).reduce(into: Data()) { acc, _ in
            acc.append(Self.makeSWAR3Data(n: moeLat, k: moeInter))
        }
        let expGUShvq2 = (0..<nExp).reduce(into: Data()) { acc, _ in
            acc.append(QWDSparkTests.makeSHVQData(bits: 2, group: 64, n: 2 * moeInter, k: moeLat, seedInit: 17, scale: 0.02))
        }

        // Candidate B layout: dense hq4a8 (wo_a shvq4_g32), experts swar3_g64 + swar3_g64.
        try Self.rewriteDSparkPack(url: dsURL, updates: [
            ("dspark.main_proj.weight", Self.makeTile16HQ4A8Data(n: h, k: 2 * h, group: 256), [h, 2 * h], hq4a8Meta, nil, nil),
            (db + "self_attn.linear_q_down_proj.weight", Self.makeTile16HQ4A8Data(n: qLora, k: h, group: 256), [qLora, h], hq4a8Meta, nil, nil),
            (db + "self_attn.linear_kv_proj.weight", Self.makeTile16HQ4A8Data(n: hd, k: h, group: 256), [hd, h], hq4a8Meta, nil, nil),
            (db + "self_attn.q_up_gate_proj.weight", Self.makeTile16HQ4A8Data(n: qHeads * hd + oGroups * oLora, k: qLora, group: 64), [qHeads * hd + oGroups * oLora, qLora], hq4a8G64Meta, nil, nil),
            (db + "self_attn.wo_a.weight", QWDSparkTests.makeSHVQData(bits: 4, group: 32, n: oGroups * oLora, k: (qHeads / oGroups) * hd, seedInit: 29, scale: 0.02), [oGroups * oLora, (qHeads / oGroups) * hd], shvq4Meta, nil, nil),
            (db + "self_attn.o_proj.weight", Self.makeTile16HQ4A8Data(n: h, k: oGroups * oLora, group: 256), [h, oGroups * oLora], hq4a8Meta, nil, nil),
            (db + "mlp.shared_experts.gate_proj.weight", Self.makeTile16HQ4A8Data(n: moeInter, k: h, group: 256), [moeInter, h], hq4a8Meta, nil, nil),
            (db + "mlp.shared_experts.up_proj.weight", Self.makeTile16HQ4A8Data(n: moeInter, k: h, group: 256), [moeInter, h], hq4a8Meta, nil, nil),
            (db + "mlp.shared_experts.down_proj.weight", Self.makeTile16HQ4A8Data(n: h, k: moeInter, group: 64), [h, moeInter], hq4a8G64Meta, nil, nil),
            (db + "mlp.experts.gate_up_proj", expGUBytes, [nExp, 2 * moeInter, moeLat], swarMeta, nExp, expGUBytes.count / nExp),
            (db + "mlp.experts.down_proj", expDnBytes, [nExp, moeLat, moeInter], swarMeta, nExp, expDnBytes.count / nExp),
        ])

        let cfgData = try Data(contentsOf: rootDir.appendingPathComponent("assets/config.json"))
        let descriptor = try QWModelDescriptor.decode(configJSON: cfgData)
        let geometry = QWModelGeometry(descriptor: descriptor)
        let dsConfig = try XCTUnwrap(descriptor.dsparkConfig)
        let hal = try QWHal(geometry: geometry)
        let drafter = try QWDSparkDrafter(
            geometry: geometry, hal: hal, config: dsConfig,
            packURL: dsURL, draftHeadURL: nil,
            maxPrefillChunk: 64, sessionSlotCount: 1,
            confidenceScheduleEnabled: true
        )
        XCTAssertEqual(drafter.weights.mainProj.containerKind, .w4a8Swiz(group: 256, rotated: true))
        XCTAssertEqual(drafter.weights.layers[0].woA.containerKind, .shvq(bits: 4, group: 32))
        XCTAssertEqual(drafter.weights.layers[0].moe?.sharedGateUp?.containerKind, .w4a8Swiz(group: 256, rotated: true))
        XCTAssertEqual(drafter.weights.layers[0].moe?.gateUp.containerKind, .swar(bits: 3, group: 64))
        XCTAssertEqual(drafter.weights.layers[0].moe?.down.containerKind, .swar(bits: 3, group: 64))
        XCTAssertNotNil(hal.w4a8Scratch)
        XCTAssertGreaterThanOrEqual(hal.w4a8Scratch?.maxK ?? 0, 2 * h)

        // Candidate A mixed-expert loading: gate_up shvq2_g64 + down swar3_g64.
        try Self.rewriteDSparkPack(url: dsURL, updates: [
            (db + "mlp.experts.gate_up_proj", expGUShvq2, [nExp, 2 * moeInter, moeLat], shvq2Meta, nExp, expGUShvq2.count / nExp),
        ])
        let weightsA = try QWDSparkWeights(geometry: geometry, hal: hal, config: dsConfig, packURL: dsURL, draftHeadURL: nil)
        XCTAssertEqual(weightsA.layers[0].moe?.gateUp.containerKind, .shvq(bits: 2, group: 64))
        XCTAssertEqual(weightsA.layers[0].moe?.down.containerKind, .swar(bits: 3, group: 64))
    }
}
