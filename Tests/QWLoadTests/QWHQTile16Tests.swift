// QWHQTile16Tests.swift — Schema, PlaneLayout, and 0-ULP Pack.dequantQ4g tests for Tile16_HQ{4,8}A8.
import Foundation
import QWAlloc
import QWCore
import QWLoad
import QWQuant
import XCTest

final class QWHQTile16Tests: XCTestCase {
    private static func writeQWP1Pack(at url: URL, tensors: [(String, [Int], QWHQFormat?, Data)]) throws {
        var bytes = Data("QWP1".utf8)
        bytes.append(Data(count: 8))
        var index: [String: Any] = [:]
        for (name, shape, hq, payload) in tensors {
            let pad = (256 - (bytes.count % 256)) % 256
            if pad > 0 { bytes.append(Data(count: pad)) }
            let off = bytes.count
            bytes.append(payload)
            var entry: [String: Any] = ["shape": shape, "hq4_off": off]
            if let hq {
                var hqObj: [String: Any] = ["bits": hq.bits, "group": hq.group]
                if let vq = hq.vq { hqObj["vq"] = vq }
                entry["hq"] = hqObj
            }
            index[name] = entry
        }
        let headerObj: [String: Any] = [
            "provenance": ["model_id": QWModelDescriptor.qwen38_27b.family.rawValue,
                           "geometry_digest": QWModelDescriptor.qwen38_27b.geometryDigestV3Hex],
            "tensors": index,
        ]
        let hdrData = try JSONSerialization.data(withJSONObject: headerObj, options: [.sortedKeys])
        var hdrLen = UInt64(hdrData.count).littleEndian
        withUnsafeBytes(of: &hdrLen) { bytes.replaceSubrange(4..<12, with: $0) }
        bytes.append(hdrData)
        try bytes.write(to: url)
    }

    private static func packHQ4AndTile16(
        q: [UInt8], sc: [Float16], bi: [Float16], n: Int, k: Int, group: Int
    ) -> (hq: Data, tile16: Data) {
        let kg = k / group, subs = group / 32
        var hq = Data()
        for r in 0..<n {
            for g in 0..<kg {
                var s = sc[r * kg + g].bitPattern.littleEndian
                var b = bi[r * kg + g].bitPattern.littleEndian
                withUnsafeBytes(of: &s) { hq.append(contentsOf: $0) }
                withUnsafeBytes(of: &b) { hq.append(contentsOf: $0) }
                let base = r * k + g * group
                for j in stride(from: 0, to: group, by: 2) {
                    hq.append((q[base + j] & 0xF) | ((q[base + j + 1] & 0xF) << 4))
                }
            }
        }
        let tBytes = subs * 32 * 8 + 64
        var t16 = [UInt8](repeating: 0, count: (n / 16) * kg * tBytes)
        t16.withUnsafeMutableBytes { raw in
            let dst = raw.baseAddress!
            for tn in 0..<(n / 16) {
                for g in 0..<kg {
                    let tilePtr = dst.advanced(by: (tn * kg + g) * tBytes)
                    let qsPtr = tilePtr.assumingMemoryBound(to: SIMD2<UInt32>.self)
                    let sbPtr = tilePtr.advanced(by: subs * 32 * 8).assumingMemoryBound(to: UInt16.self)
                    for r in 0..<16 {
                        sbPtr[r * 2 + 0] = sc[(tn * 16 + r) * kg + g].bitPattern
                        sbPtr[r * 2 + 1] = bi[(tn * 16 + r) * kg + g].bitPattern
                    }
                    for sub in 0..<subs {
                        for lane in 0..<32 {
                            let qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4
                            let r0 = tn * 16 + fm, r1 = r0 + 8, kBase = g * group + sub * 32 + fn
                            var wx: UInt32 = 0, wy: UInt32 = 0
                            for j in 0..<4 {
                                wx |= (UInt32(q[r0 * k + kBase + j] & 0xF) | (UInt32(q[r0 * k + kBase + 16 + j] & 0xF) << 4)) << (j * 8)
                                wy |= (UInt32(q[r1 * k + kBase + j] & 0xF) | (UInt32(q[r1 * k + kBase + 16 + j] & 0xF) << 4)) << (j * 8)
                            }
                            qsPtr[sub * 32 + lane] = SIMD2<UInt32>(wx, wy)
                        }
                    }
                }
            }
        }
        return (hq, Data(t16))
    }

    private static func packHQ8AndTile16(
        qU8: [UInt8], sc: [Float16], bi: [Float16], n: Int, k: Int, group: Int
    ) -> (hq: Data, tile16: Data) {
        let kg = k / group, subs = group / 32
        var hq = Data()
        for r in 0..<n {
            for g in 0..<kg {
                var s = sc[r * kg + g].bitPattern.littleEndian
                var b = bi[r * kg + g].bitPattern.littleEndian
                withUnsafeBytes(of: &s) { hq.append(contentsOf: $0) }
                withUnsafeBytes(of: &b) { hq.append(contentsOf: $0) }
                let base = r * k + g * group
                hq.append(contentsOf: qU8[base..<(base + group)])
            }
        }
        let tBytes = subs * 32 * 16 + 64
        var t16 = [UInt8](repeating: 0, count: (n / 16) * kg * tBytes)
        t16.withUnsafeMutableBytes { raw in
            let dst = raw.baseAddress!
            for tn in 0..<(n / 16) {
                for g in 0..<kg {
                    let tilePtr = dst.advanced(by: (tn * kg + g) * tBytes)
                    let qsPtr = tilePtr.assumingMemoryBound(to: SIMD4<UInt32>.self)
                    let sbPtr = tilePtr.advanced(by: subs * 32 * 16).assumingMemoryBound(to: UInt16.self)
                    for r in 0..<16 {
                        let sF = sc[(tn * 16 + r) * kg + g]
                        let bp = Float16(Float(bi[(tn * 16 + r) * kg + g]) + 128.0 * Float(sF))
                        sbPtr[r * 2 + 0] = sF.bitPattern
                        sbPtr[r * 2 + 1] = bp.bitPattern
                    }
                    for sub in 0..<subs {
                        for lane in 0..<32 {
                            let qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4
                            let r0 = tn * 16 + fm, r1 = r0 + 8, kBase = g * group + sub * 32 + fn
                            var wx: UInt32 = 0, wy: UInt32 = 0, wz: UInt32 = 0, ww: UInt32 = 0
                            for j in 0..<4 {
                                let sh = j * 8
                                wx |= UInt32(UInt8(bitPattern: Int8(Int(qU8[r0 * k + kBase + j]) - 128))) << sh
                                wy |= UInt32(UInt8(bitPattern: Int8(Int(qU8[r1 * k + kBase + j]) - 128))) << sh
                                wz |= UInt32(UInt8(bitPattern: Int8(Int(qU8[r0 * k + kBase + 16 + j]) - 128))) << sh
                                ww |= UInt32(UInt8(bitPattern: Int8(Int(qU8[r1 * k + kBase + 16 + j]) - 128))) << sh
                            }
                            qsPtr[sub * 32 + lane] = SIMD4<UInt32>(wx, wy, wz, ww)
                        }
                    }
                }
            }
        }
        return (hq, Data(t16))
    }

    func testSchemaAndContainerKindMetadata() {
        let rawEntry = QWQTensorEntry(shape: [32, 32], rawOff: 256, kind: "bf16")
        XCTAssertFalse(rawEntry.isRotatedHQ)
        for (grp, bytes) in [(64, 36), (128, 68), (256, 132)] {
            let e = QWQTensorEntry(shape: [32, 512], hq4Off: 256, hq: QWHQFormat(bits: 4, group: grp, vq: "hq4a8"))
            XCTAssertTrue(e.isW4A8)
            XCTAssertTrue(e.isInt8NAX)
            XCTAssertTrue(e.isRotatedHQ)
            XCTAssertEqual(PlaneLayout.hq4.byteCount(e), 32 * (512 / grp) * bytes)
            let kind = QWCheckpointTensorLoader.containerKind(from: e)
            XCTAssertEqual(kind, .w4a8Swiz(group: grp, rotated: true))
            XCTAssertEqual(kind?.isRotated, true)
            XCTAssertEqual(kind?.formatName, "HQ4A8_G\(grp)")
            XCTAssertNotEqual(kind, .w4a8Swiz(group: grp, rotated: false))
        }
        for (grp, bytes) in [(64, 68), (128, 132)] {
            let e = QWQTensorEntry(shape: [32, 512], hq4Off: 256, hq: QWHQFormat(bits: 8, group: grp, vq: "hq8a8"))
            XCTAssertTrue(e.isW8A8)
            XCTAssertTrue(e.isInt8NAX)
            XCTAssertTrue(e.isRotatedHQ)
            XCTAssertEqual(PlaneLayout.hq4.byteCount(e), 32 * (512 / grp) * bytes)
            let kind = QWCheckpointTensorLoader.containerKind(from: e)
            XCTAssertEqual(kind, .w8a8Swiz(group: grp, rotated: true))
            XCTAssertEqual(kind?.isRotated, true)
            XCTAssertEqual(kind?.formatName, "HQ8A8_G\(grp)")
        }
    }

    func testDequantQ4gZeroULPHQ4A8AndRotatedHQ8A8() throws {
        let n = 16, k = 256
        var st: UInt64 = 0x1234_5678_ABCD_EF01
        func next() -> UInt64 { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st }
        var entries: [(String, [Int], QWHQFormat?, Data)] = []
        for grp in [64, 128, 256] {
            let kg = k / grp
            let q = (0..<(n * k)).map { _ in UInt8(next() & 0xF) }
            var sc = (0..<(n * kg)).map { _ in Float16(Float(Int(next() % 200) + 1) * 0.001) }
            var bi = (0..<(n * kg)).map { _ in Float16(Float(Int(next() % 40) - 20) * 0.05) }
            sc[0] = Float16(0.0)
            bi[0] = Float16(-0.75)
            let packed = Self.packHQ4AndTile16(q: q, sc: sc, bi: bi, n: n, k: k, group: grp)
            entries.append(("hq4_g\(grp)", [n, k], QWHQFormat(bits: 4, group: grp), packed.hq))
            entries.append(("hq4a8_g\(grp)", [n, k], QWHQFormat(bits: 4, group: grp, vq: "hq4a8"), packed.tile16))
        }
        for grp in [64, 128] {
            let kg = k / grp
            let qU8 = (0..<(n * k)).map { _ in UInt8(next() & 0xFF) }
            let sc = (0..<(n * kg)).map { _ in Float16(Float(Int(next() % 100) + 1) * 0.0005) }
            let bi = (0..<(n * kg)).map { _ in Float16(Float(Int(next() % 20) - 10) * 0.02) }
            let packed = Self.packHQ8AndTile16(qU8: qU8, sc: sc, bi: bi, n: n, k: k, group: grp)
            entries.append(("hq8_g\(grp)", [n, k], QWHQFormat(bits: 8, group: grp), packed.hq))
            entries.append(("hq8a8_g\(grp)", [n, k], QWHQFormat(bits: 8, group: grp, vq: "hq8a8"), packed.tile16))
        }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qwhq-tile16-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let qwp = dir.appendingPathComponent("model.qwp")
        try Self.writeQWP1Pack(at: qwp, tensors: entries)
        let pack = try QWQuant.Pack(url: qwp, descriptor: .qwen38_27b)
        for grp in [64, 128, 256] {
            let a = try pack.dequantQ4g("hq4_g\(grp)")
            let b = try pack.dequantQ4g("hq4a8_g\(grp)")
            XCTAssertEqual(a, b, "HQ4_G\(grp) vs HQ4A8_G\(grp) must be exact 0-ULP identical")
        }
        for grp in [64, 128] {
            let a = try pack.dequantQ4g("hq8_g\(grp)")
            let b = try pack.dequantQ4g("hq8a8_g\(grp)")
            let num = zip(a, b).reduce(0.0) { $0 + Double(($1.0 - $1.1) * ($1.0 - $1.1)) }
            let den = a.reduce(0.0) { $0 + Double($1 * $1) }
            XCTAssertLessThan(sqrt(num / max(den, 1e-12)), 1e-3, "HQ8_G\(grp) vs HQ8A8_G\(grp)")
        }
    }
}
