// AttnTestFixtures.swift — Shared SplitMix64 PRNG, f16 helpers, KV env builders, and SinkRel KV fixtures for QWAttnTests.
import Foundation
import Metal
@testable import QWAttn
import QWAlloc
import QWCore
import QWHAL
import QWKV
import QWQuant

enum AttnTestFixtures {
    struct SplitMix64 {
        var state: UInt64
        init(seed: UInt64) { state = seed }
        init(state: UInt64) { self.state = state }

        mutating func next() -> UInt64 {
            state = state &+ 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }

        mutating func nextUnit() -> Float {
            Float(next() >> 11) * (1.0 / 9007199254740992.0) * 0.999998 + 0.000001
        }

        mutating func nextNormalish() -> Float {
            var s: Float = 0
            for _ in 0..<4 { s += nextUnit() }
            return (s - 2.0) * 0.9
        }

        mutating func nextSigned(_ scale: Double = 1.0) -> Float {
            let unit = Double(next() >> 11) / Double(1 << 53)
            return Float((unit * 2.0 - 1.0) * scale)
        }

        mutating func nextSignedF32(_ scale: Float = 0.75) -> Float {
            let u = Float(next() >> 11) * (1.0 / 9007199254740992.0)
            return (u * 2.0 - 1.0) * scale
        }
    }

    @inline(__always)
    static func f16(_ bits: UInt16) -> Float { QWQuant.f16tof32Bits(bits) }

    @inline(__always)
    static func f16Bits(_ v: Float) -> UInt16 { QWQuant.f32tof16Bits(v) }

    static func makeDecodeEnv(
        hal: QWHal,
        geometry: QWModelGeometry = .qwen38_27b,
        layers: [Int],
        mode: QWKVMode = .f16,
        tokensCeiling: Int,
        batchRows: Int? = nil,
        maxSplits: Int = QWAttnDecode.maxSplits,
        extraGDNBytes: Int = 0
    ) throws -> (QWKVCache, QWArena, QWMRegion) {
        let pageBytes = QWKVCache.pageBytes(mode: mode, geometry: geometry)
        let needPages = (tokensCeiling + 255) / 256
        let poolBytes = pageBytes * needPages * 2
        let tables = QWKVCache.tableSlotBytes * 2 * layers.count * QWKVCache.maxSeqs
        let pBytes = batchRows.map {
            QWAttnDecode.decodePartialsBytesBatched(T: max(1, $0), geometry: geometry, maxSplits: maxSplits)
        } ?? QWAttnDecode.decodePartialsBytes(geometry: geometry)
        let arena = try QWArena(hal: hal, weights: 0, activations: 0,
                                kv: poolBytes * layers.count + tables, gdnStates: pBytes + extraGDNBytes)
        let cache = try QWKVCache(hal: hal, arena: arena, layers: layers, mode: mode, geometry: geometry)
        let g = arena.gdnRegion()
        let off = try g.allocate(bytes: pBytes)
        let region = QWMRegion(buffer: g.region.buffer, base: g.region.base + off, length: pBytes)
        return (cache, arena, region)
    }

    static func buildSinkRelKVCache(
        hal: QWHal,
        mode: QWKVMode,
        kRaw: [Float],
        vRaw: [Float],
        totalTokens: Int,
        ringCap: Int,
        slidingWindow: Int,
        nKV: Int,
        headDim: Int
    ) -> (kv: QWSinkRelKVCache, kDeq: [Float], vDeq: [Float]) {
        let rowBytes = QWAttnSinkRel.kvRowBytes(mode: mode, nKV: nKV, headDim: headDim)
        let payBytes = max(16, ringCap * rowBytes.payload)
        let metaBytes = max(16, ringCap * max(4, rowBytes.meta))
        let kBuf = hal.device.makeBuffer(length: payBytes, options: .storageModeShared)!
        let vBuf = hal.device.makeBuffer(length: payBytes, options: .storageModeShared)!
        let kmBuf = hal.device.makeBuffer(length: metaBytes, options: .storageModeShared)!
        let vmBuf = hal.device.makeBuffer(length: metaBytes, options: .storageModeShared)!
        memset(kBuf.contents(), 0, payBytes)
        memset(vBuf.contents(), 0, payBytes)
        memset(kmBuf.contents(), 0, metaBytes)
        memset(vmBuf.contents(), 0, metaBytes)

        var kDeq = [Float](repeating: 0, count: totalTokens * nKV * headDim)
        var vDeq = [Float](repeating: 0, count: totalTokens * nKV * headDim)

        func writeStream(src: [Float], deq: inout [Float], payBuf: any MTLBuffer, metaBuf: any MTLBuffer) {
            for pos in 0..<totalTokens {
                let slot = slidingWindow > 0 ? (pos % ringCap) : pos
                for kvh in 0..<nKV {
                    let srcOff = (pos * nKV + kvh) * headDim
                    let rowHead = slot * nKV + kvh
                    let vals = (0..<headDim).map { Float(Float16(src[srcOff + $0])) }
                    switch mode {
                    case .f16:
                        let dst = payBuf.contents().assumingMemoryBound(to: UInt16.self)
                        for d in 0..<headDim {
                            dst[rowHead * headDim + d] = Float16(vals[d]).bitPattern
                            deq[srcOff + d] = vals[d]
                        }
                    case .q8:
                        let headMax = vals.map(abs).max() ?? 0
                        let sc16 = Float16(max(headMax / 127.0, 6.103515625e-5))
                        let invSc = Float(sc16) > 0 ? (1.0 / Float(sc16)) : 0.0
                        let dst = payBuf.contents().assumingMemoryBound(to: Int8.self)
                        metaBuf.contents().assumingMemoryBound(to: UInt16.self)[rowHead] = sc16.bitPattern
                        for d in 0..<headDim {
                            let q = Int((vals[d] * invSc).rounded(.toNearestOrEven))
                            let c = Int8(max(-127, min(127, q)))
                            dst[rowHead * headDim + d] = c
                            deq[srcOff + d] = Float(Float16(Float(c)) * sc16)
                        }
                    case .q4:
                        let headMin = vals.min() ?? 0
                        let headMax = vals.max() ?? 0
                        let mn16 = Float16(headMin)
                        let sc16 = Float16(max((headMax - Float(mn16)) / 15.0, 6.103515625e-5))
                        let invSc = 1.0 / max(Float(sc16), 1e-7)
                        let dst = payBuf.contents().assumingMemoryBound(to: UInt8.self)
                        let meta = metaBuf.contents().assumingMemoryBound(to: UInt16.self)
                        meta[rowHead * 2] = sc16.bitPattern
                        meta[rowHead * 2 + 1] = mn16.bitPattern
                        for p in 0..<(headDim / 2) {
                            let d0 = p * 2, d1 = p * 2 + 1
                            let q0 = max(0, min(15, Int(((vals[d0] - Float(mn16)) * invSc).rounded(.toNearestOrEven))))
                            let q1 = max(0, min(15, Int(((vals[d1] - Float(mn16)) * invSc).rounded(.toNearestOrEven))))
                            dst[rowHead * (headDim / 2) + p] = UInt8(q0 | (q1 << 4))
                            deq[srcOff + d0] = Float(Float16(Float(q0)) * sc16 + mn16)
                            deq[srcOff + d1] = Float(Float16(Float(q1)) * sc16 + mn16)
                        }
                    }
                }
            }
        }

        writeStream(src: kRaw, deq: &kDeq, payBuf: kBuf, metaBuf: kmBuf)
        writeStream(src: vRaw, deq: &vDeq, payBuf: vBuf, metaBuf: vmBuf)
        let kv = QWSinkRelKVCache(
            kCache: QWMRegion(buffer: kBuf, base: 0, length: payBytes),
            vCache: QWMRegion(buffer: vBuf, base: 0, length: payBytes),
            kMeta: mode == .f16 ? nil : QWMRegion(buffer: kmBuf, base: 0, length: metaBytes),
            vMeta: mode == .f16 ? nil : QWMRegion(buffer: vmBuf, base: 0, length: metaBytes),
            ringCap: ringCap,
            mode: mode
        )
        return (kv, kDeq, vDeq)
    }
}
