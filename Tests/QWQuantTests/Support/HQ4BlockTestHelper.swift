import Foundation
import QWQuant

/// Test-only `Block_HQ4_G32` encoders relocated from `QWAQProducer`.
enum HQ4BlockTestHelper {
    static func hq4NibbleBitOffset(_ j: Int) -> Int {
        4 * (j >> 1) + 16 * (j & 1)
    }

    static func hq4G32Block(_ values: [Float]) -> Data {
        precondition(values.count == 32, "a HQ4_G32 block holds 32 weights")
        var v = values
        v.withUnsafeMutableBufferPointer { QWQuant.fwht32OrthoBlock($0.baseAddress!) }
        var amax: Float = 0
        for x in v { amax = max(amax, abs(x)) }
        let scale = Float16(min(amax / Float(7.5), Float(63.46875)))
        let bias = Float16(Float(-1032.0) * Float(scale))
        let exactScale = Float(scale)
        let exactBias = Float(bias)
        let safeScale = exactScale > 0 ? exactScale : 1
        var codes = [UInt32](repeating: 0, count: 32)
        for i in 0..<32 {
            if exactScale > 0 {
                let f = ((v[i] - exactBias) / safeScale) - Float(1023.5)
                codes[i] = UInt32(min(max(floor(f), 0), 15))
            } else {
                codes[i] = 8
            }
        }
        return hq4G32Block(codes: codes, scale: Float(scale))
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
