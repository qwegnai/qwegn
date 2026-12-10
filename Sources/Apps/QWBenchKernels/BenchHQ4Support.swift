import Foundation
import QWQuant

/// Bench-only `Block_HQ4_G32` layout helpers relocated from `QWAQProducer`.
enum BenchHQ4Support {
    static func hq4NibbleBitOffset(_ j: Int) -> Int {
        4 * (j >> 1) + 16 * (j & 1)
    }

    static func hq4G32Block(codes: [UInt32], scale: Float) -> Data {
        precondition(codes.count == 32, "a HQ4_G32 block holds 32 codes")
        let storedScale = Float16(scale)
        let folded = Float16(-1032.0 * Float(storedScale))
        var body = [UInt8](repeating: 0, count: 16)
        for i in 0..<32 {
            let word = i / 8
            let shift = UInt32(hq4NibbleBitOffset(i % 8))
            var current = UInt32(body[word * 4]) | (UInt32(body[word * 4 + 1]) << 8)
                | (UInt32(body[word * 4 + 2]) << 16) | (UInt32(body[word * 4 + 3]) << 24)
            current |= (codes[i] & 0xF) << shift
            body[word * 4] = UInt8(current & 0xFF)
            body[word * 4 + 1] = UInt8((current >> 8) & 0xFF)
            body[word * 4 + 2] = UInt8((current >> 16) & 0xFF)
            body[word * 4 + 3] = UInt8((current >> 24) & 0xFF)
        }
        var out = Data()
        out.append(contentsOf: withUnsafeBytes(of: storedScale.bitPattern.littleEndian) { (raw: UnsafeRawBufferPointer) in Array(raw) })
        out.append(contentsOf: withUnsafeBytes(of: folded.bitPattern.littleEndian) { (raw: UnsafeRawBufferPointer) in Array(raw) })
        out.append(contentsOf: body)
        return out
    }
}
