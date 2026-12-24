// QWSWARBlock.swift — RowStrip16_SWAR (SWAR_W3_G64) sizing and CPU reference unpacker.
import Foundation

public enum QWSWARBlock {
    public static let k0: (UInt32, UInt32, UInt32, UInt32) = (
        0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423
    )
    public static let stripHeaderBytes = 64
    public static let tileBytesW3K64 = 384

    public static func isSupported(bits: Int, group: Int) -> Bool {
        bits == 3 && group == 64
    }

    public static func tileBytes(bits: Int) -> Int {
        bits == 3 ? tileBytesW3K64 : 0
    }

    public static func stripBytes(bits: Int, k: Int) -> Int {
        guard bits == 3, k > 0, k % 64 == 0 else { return 0 }
        return stripHeaderBytes + (k / 64) * tileBytesW3K64
    }

    public static func rowBytes(bits: Int, k: Int) -> Int {
        guard bits == 3, k > 0, k % 64 == 0 else { return 0 }
        return 4 + (k / 64) * 24
    }

    public static func slabBytes(bits: Int, n: Int, k: Int) -> Int {
        guard bits == 3, n > 0, n % 16 == 0, k > 0, k % 64 == 0 else { return 0 }
        return (n / 16) * stripBytes(bits: bits, k: k)
    }

    public static func formatName(bits: Int, group: Int) -> String {
        "SWAR_W\(bits)_G\(group)"
    }

    @inline(__always)
    private static func k0Value(at phase: Int) -> UInt32 {
        switch phase {
        case 0: return k0.0
        case 1: return k0.1
        case 2: return k0.2
        default: return k0.3
        }
    }

    @inline(__always)
    public static func unpackQ2F1Signed(_ st: UInt32, phase: Int, fmask: UInt32) -> UInt32 {
        let a = st &* k0Value(at: phase)
        let c = (a & 0x0F0F_0F0F) &+ ((a >> 4) & 0x0F0F_0F0F)
        let u = c &+ ((fmask & 0x0101_0101) << 3)
        return (u &+ 0x6D6D_6D6D) ^ 0x8080_8080
    }

    public static func dequantSlab(
        base: UnsafeRawPointer, nRows: Int, kCols: Int, bits: Int, rotated: Bool = true
    ) -> [Float] {
        precondition(bits == 3 && nRows > 0 && nRows % 16 == 0 && kCols > 0 && kCols % 64 == 0,
                     "QWSWARBlock.dequantSlab requires SWAR_W3_G64 with N%16==0, K%64==0")
        var out = [Float](repeating: 0, count: nRows * kCols)
        let nStrips = nRows / 16
        let kg = kCols / 64
        let sBytes = stripBytes(bits: bits, k: kCols)
        for bt in 0..<nStrips {
            let stripPtr = base.advanced(by: bt * sBytes)
            var sRow = [Float](repeating: 0, count: 16)
            for r in 0..<16 {
                let rawBits = UInt32(littleEndian: stripPtr.loadUnaligned(fromByteOffset: r * 4, as: UInt32.self))
                sRow[r] = Float(bitPattern: rawBits)
            }
            let tilesPtr = stripPtr.advanced(by: stripHeaderBytes)
            for lane in 0..<32 {
                let fm = ((lane >> 2) & 4) | ((lane >> 1) & 3)
                let fn = (((lane >> 2) & 2) | (lane & 1)) * 4
                let r0 = bt * 16 + fm
                let r1 = r0 + 8
                let sc0 = sRow[fm]
                let sc1 = sRow[fm + 8]
                var st: UInt32 = 0
                for g in 0..<kg {
                    let tOff = g * tileBytesW3K64
                    let c0 = UInt32(littleEndian: tilesPtr.loadUnaligned(fromByteOffset: tOff + lane * 4, as: UInt32.self))
                    let c1 = UInt32(littleEndian: tilesPtr.loadUnaligned(fromByteOffset: tOff + 128 + lane * 4, as: UInt32.self))
                    let fine = UInt32(littleEndian: tilesPtr.loadUnaligned(fromByteOffset: tOff + 256 + lane * 4, as: UInt32.self))
                    for sub in 0..<2 {
                        let pk = (sub == 0) ? c0 : c1
                        let kBase = g * 64 + sub * 32 + fn
                        for s in 0..<4 {
                            let cbyte = (pk >> (s * 8)) & 0xFF
                            st = (st << 8) | cbyte
                            let fmask = (fine >> (4 * sub + s)) & 0x0101_0101
                            let qWord = unpackQ2F1Signed(st, phase: s, fmask: fmask)
                            let row = ((s & 1) == 0) ? r0 : r1
                            let sc = ((s & 1) == 0) ? sc0 : sc1
                            let colBase = kBase + ((s >= 2) ? 16 : 0)
                            let rowBase = row * kCols + colBase
                            for b in 0..<4 {
                                let q = Int8(bitPattern: UInt8((qWord >> (b * 8)) & 0xFF))
                                out[rowBase + b] = Float(q) * sc
                            }
                        }
                    }
                }
            }
        }
        if rotated {
            out.withUnsafeMutableBufferPointer { buf in
                guard let ptr = buf.baseAddress else { return }
                var off = 0
                while off + 32 <= buf.count {
                    QWQuant.fwht32OrthoBlock(ptr.advanced(by: off))
                    off += 32
                }
            }
        }
        return out
    }
}
