// QWDFlashAttnParityTests.swift — Multi-warp GQA-shared KV parity tests for qwg_dflash_attn.
import Foundation
import Metal
import XCTest
@testable import QWMTP
import QWCore
import QWHAL

final class QWDFlashAttnParityTests: XCTestCase {
    private func sharedBuffer<T>(_ dev: any MTLDevice, _ values: [T]) throws -> any MTLBuffer {
        let len = max(16, values.count * MemoryLayout<T>.stride)
        let buf = try XCTUnwrap(dev.makeBuffer(length: len, options: .storageModeShared))
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            values.withUnsafeBytes { raw in
                if let base = raw.baseAddress, !raw.isEmpty { dst.copyMemory(from: base, byteCount: raw.count) }
            }
        }
        return buf
    }

    private func zeroBuffer(_ dev: any MTLDevice, byteCount: Int) throws -> any MTLBuffer {
        let len = max(16, byteCount)
        let buf = try XCTUnwrap(dev.makeBuffer(length: len, options: .storageModeShared))
        memset(buf.contents(), 0, len)
        return buf
    }

    private static func fwht32(_ vec: [Double]) -> [Double] {
        var out = [Double](repeating: 0, count: vec.count)
        let invSqrt32 = 1.0 / sqrt(32.0)
        var b = 0
        while b < vec.count {
            var block = Array(vec[b..<(b + 32)])
            var stride = 1
            while stride < 32 {
                var i = 0
                while i < 32 {
                    for j in 0..<stride {
                        let u = block[i + j], v = block[i + j + stride]
                        block[i + j] = u + v; block[i + j + stride] = u - v
                    }
                    i += stride * 2
                }
                stride *= 2
            }
            for j in 0..<32 { out[b + j] = block[j] * invSqrt32 }
            b += 32
        }
        return out
    }

    private func assertAttnParity(
        hal: QWHal, pso: any MTLComputePipelineState,
        qHeads: Int, kvHeads: Int, headDim: Int = 128,
        maxCache: Int, newOffset: Int, M: Int, causal: Int,
        rotated: Bool = false, validStart: Int = 0
    ) throws {
        let qDim = qHeads * headDim, kvDim = kvHeads * headDim, qkvStride = qDim + 2 * kvDim
        var rng = UInt64(qHeads * 100 + headDim * 7 + newOffset * 17 + M)
        func nextF16() -> UInt16 {
            rng = rng &* 6_364_136_223_846_793_005 &+ 1
            return Float16(Float(Int((rng >> 56) & 0xF) - 8) * 0.125).bitPattern
        }
        let kCache = (0..<(maxCache * kvDim)).map { _ in nextF16() }
        let vCache = (0..<(maxCache * kvDim)).map { _ in nextF16() }
        let qkv = (0..<(M * qkvStride)).map { _ in nextF16() }
        let qkvBuf = try sharedBuffer(hal.device, qkv)
        let kBuf = try sharedBuffer(hal.device, kCache)
        let vBuf = try sharedBuffer(hal.device, vCache)
        let outBuf = try zeroBuffer(hal.device, byteCount: M * qDim * 2)

        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        var nOff = UInt32(newOffset), mU = UInt32(M), mcU = UInt32(maxCache)
        var causU = UInt32(causal), qhU = UInt32(qHeads), kvhU = UInt32(kvHeads)
        var validStartU = UInt32(validStart)
        enc.setComputePipelineState(pso)
        enc.setBuffer(qkvBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(outBuf, offset: 0, index: 3)
        enc.setBytes(&nOff, length: 4, index: 4); enc.setBytes(&mU, length: 4, index: 5)
        enc.setBytes(&mcU, length: 4, index: 6); enc.setBytes(&causU, length: 4, index: 7)
        enc.setBytes(&qhU, length: 4, index: 8); enc.setBytes(&kvhU, length: 4, index: 9)
        enc.setBytes(&validStartU, length: 4, index: 10)
        let gqaRatio = max(1, qHeads / kvHeads)
        enc.dispatchThreadgroups(MTLSize(width: kvHeads, height: (gqaRatio * M + 3) / 4, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let outPtr = outBuf.contents().assumingMemoryBound(to: UInt16.self)
        let invScale = 1.0 / sqrt(Double(headDim))
        for m in 0..<M {
            let startK = max(validStart, max(0, newOffset + m - maxCache))
            let pLimit = (causal != 0) ? (m + 1) : M
            for qh in 0..<qHeads {
                let kvh = qh / gqaRatio
                var logits: [(vBase: Int, isProp: Bool, score: Double)] = []
                if startK < newOffset {
                    for absK in startK..<newOffset {
                        let slot = absK % maxCache
                        let dot = (0..<headDim).reduce(0.0) { s, d in
                            s + Double(Float16(bitPattern: qkv[m * qkvStride + qh * headDim + d]))
                                * Double(Float16(bitPattern: kCache[slot * kvDim + kvh * headDim + d]))
                        }
                        logits.append((slot * kvDim + kvh * headDim, false, dot * invScale))
                    }
                }
                for pIdx in 0..<pLimit {
                    let dot = (0..<headDim).reduce(0.0) { s, d in
                        s + Double(Float16(bitPattern: qkv[m * qkvStride + qh * headDim + d]))
                            * Double(Float16(bitPattern: qkv[pIdx * qkvStride + qDim + kvh * headDim + d]))
                    }
                    logits.append((pIdx * qkvStride + qDim + kvDim + kvh * headDim, true, dot * invScale))
                }
                let maxS = logits.map(\.score).max() ?? 0
                let exps = logits.map { exp($0.score - maxS) }
                let invL = 1.0 / exps.reduce(0, +)
                var headOut = (0..<headDim).map { d in
                    zip(logits, exps).reduce(0.0) { partial, pair in
                        let vArr = pair.0.isProp ? qkv : vCache
                        return partial + (pair.1 * invL) * Double(Float16(bitPattern: vArr[pair.0.vBase + d]))
                    }
                }
                if rotated { headOut = Self.fwht32(headOut) }
                for d in 0..<headDim {
                    let got = Double(Float16(bitPattern: outPtr[m * qDim + qh * headDim + d]))
                    XCTAssertEqual(got, headOut[d], accuracy: rotated ? 4e-3 : 2e-3,
                                   "d=\(headDim) q=\(qHeads) kv=\(kvHeads) m=\(m) qh=\(qh) d=\(d)")
                }
            }
        }
    }

    private func assertSplitAttnParity(
        hal: QWHal, splitPSO: any MTLComputePipelineState, combinePSO: any MTLComputePipelineState,
        qHeads: Int, kvHeads: Int, headDim: Int, maxCache: Int, newOffset: Int,
        M: Int, causal: Int, splits: Int, useNax: Bool, rotated: Bool, validStart: Int = 0
    ) throws {
        let qDim = qHeads * headDim, kvDim = kvHeads * headDim, qkvStride = qDim + 2 * kvDim
        var rng = UInt64(qHeads * 131 + headDim * 11 + newOffset * 19 + M * 7 + splits * 3 + (rotated ? 5 : 0))
        func nextF16() -> UInt16 {
            rng = rng &* 6_364_136_223_846_793_005 &+ 1
            return Float16(Float(Int((rng >> 56) & 0xF) - 8) * 0.125).bitPattern
        }
        let kCache = (0..<(maxCache * kvDim)).map { _ in nextF16() }
        let vCache = (0..<(maxCache * kvDim)).map { _ in nextF16() }
        let qkv = (0..<(M * qkvStride)).map { _ in nextF16() }
        let qkvBuf = try sharedBuffer(hal.device, qkv)
        let kBuf = try sharedBuffer(hal.device, kCache)
        let vBuf = try sharedBuffer(hal.device, vCache)
        let partOBuf = try zeroBuffer(hal.device, byteCount: M * qHeads * splits * headDim * 4)
        let partMLBuf = try zeroBuffer(hal.device, byteCount: M * qHeads * splits * 8)
        let outBuf = try zeroBuffer(hal.device, byteCount: M * qDim * 2)

        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        var nOff = UInt32(newOffset), mU = UInt32(M), mcU = UInt32(maxCache)
        var causU = UInt32(causal), qhU = UInt32(qHeads), kvhU = UInt32(kvHeads)
        var splitsU = UInt32(splits), headDimU = UInt32(headDim), validStartU = UInt32(validStart)
        enc.setComputePipelineState(splitPSO)
        enc.setBuffer(qkvBuf, offset: 0, index: 0); enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(partOBuf, offset: 0, index: 3)
        enc.setBuffer(partMLBuf, offset: 0, index: 4); enc.setBytes(&nOff, length: 4, index: 5)
        enc.setBytes(&mU, length: 4, index: 6); enc.setBytes(&mcU, length: 4, index: 7)
        enc.setBytes(&causU, length: 4, index: 8); enc.setBytes(&qhU, length: 4, index: 9)
        enc.setBytes(&kvhU, length: 4, index: 10); enc.setBytes(&splitsU, length: 4, index: 11)
        enc.setBytes(&validStartU, length: 4, index: 12)
        let gqaRatio = max(1, qHeads / kvHeads)
        let qTiles = useNax ? ((gqaRatio * M + 15) / 16) : ((gqaRatio * M + 3) / 4)
        enc.dispatchThreadgroups(MTLSize(width: kvHeads, height: qTiles, depth: splits),
                                 threadsPerThreadgroup: MTLSize(width: useNax ? 32 : 128, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        enc.setComputePipelineState(combinePSO)
        enc.setBuffer(partOBuf, offset: 0, index: 0); enc.setBuffer(partMLBuf, offset: 0, index: 1)
        enc.setBuffer(outBuf, offset: 0, index: 2); enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&qhU, length: 4, index: 4); enc.setBytes(&splitsU, length: 4, index: 5)
        enc.setBytes(&headDimU, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: M * qHeads, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let outPtr = outBuf.contents().assumingMemoryBound(to: UInt16.self)
        let invScale = 1.0 / sqrt(Double(headDim))
        let tol = useNax ? (rotated ? 8e-3 : 4e-3) : (rotated ? 4e-3 : 2e-3)
        for m in 0..<M {
            let startK = max(validStart, max(0, newOffset + m - maxCache))
            let pLimit = (causal != 0) ? (m + 1) : M
            for qh in 0..<qHeads {
                let kvh = qh / gqaRatio
                var logits: [(vBase: Int, isProp: Bool, score: Double)] = []
                if startK < newOffset {
                    for absK in startK..<newOffset {
                        let slot = absK % maxCache
                        let dot = (0..<headDim).reduce(0.0) { s, d in
                            s + Double(Float16(bitPattern: qkv[m * qkvStride + qh * headDim + d]))
                                * Double(Float16(bitPattern: kCache[slot * kvDim + kvh * headDim + d]))
                        }
                        logits.append((slot * kvDim + kvh * headDim, false, dot * invScale))
                    }
                }
                for pIdx in 0..<pLimit {
                    let dot = (0..<headDim).reduce(0.0) { s, d in
                        s + Double(Float16(bitPattern: qkv[m * qkvStride + qh * headDim + d]))
                            * Double(Float16(bitPattern: qkv[pIdx * qkvStride + qDim + kvh * headDim + d]))
                    }
                    logits.append((pIdx * qkvStride + qDim + kvDim + kvh * headDim, true, dot * invScale))
                }
                let maxS = logits.map(\.score).max() ?? 0
                let exps = logits.map { exp($0.score - maxS) }
                let invL = 1.0 / exps.reduce(0, +)
                var headOut = (0..<headDim).map { d in
                    zip(logits, exps).reduce(0.0) { partial, pair in
                        let vArr = pair.0.isProp ? qkv : vCache
                        return partial + (pair.1 * invL) * Double(Float16(bitPattern: vArr[pair.0.vBase + d]))
                    }
                }
                if rotated { headOut = Self.fwht32(headOut) }
                for d in 0..<headDim {
                    let got = Double(Float16(bitPattern: outPtr[m * qDim + qh * headDim + d]))
                    XCTAssertEqual(got, headOut[d], accuracy: tol,
                                   "split=\(splits) nax=\(useNax) rot=\(rotated) d=\(headDim) q=\(qHeads) kv=\(kvHeads) m=\(m) qh=\(qh) dim=\(d)")
                }
            }
        }
    }

    func testDFlashAttnSplitAndNAXParityAcrossWrapCausalAndRotation() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let cases: [(q: Int, kv: Int, mc: Int, off: Int, m: Int, caus: Int, sp: Int)] = [
            (4, 4, 16, 5, 5, 1, 2),
            (8, 2, 17, 45, 5, 1, 3),
            (16, 2, 300, 317, 8, 0, 5),
            (12, 2, 12, 9, 8, 0, 4),
        ]
        let psoSplit128 = try hal.pipeline("qwg_dflash_attn_split")
        let psoSplit256 = try hal.pipeline("qwg_dflash_attn_split_d256")
        let psoNax128 = hal.caps.isMetal4TensorCapable ? try hal.pipeline("qwg_dflash_attn_nax_split_d128") : nil
        for rotated in [false, true] {
            let psoCombine = try hal.pipeline("qwg_dflash_attn_combine", fcDrafterRotated: rotated, fcHeadRotated: false)
            for c in cases {
                try assertSplitAttnParity(hal: hal, splitPSO: psoSplit128, combinePSO: psoCombine,
                                          qHeads: c.q, kvHeads: c.kv, headDim: 128,
                                          maxCache: c.mc, newOffset: c.off, M: c.m, causal: c.caus,
                                          splits: c.sp, useNax: false, rotated: rotated)
                if let psoNax128 {
                    try assertSplitAttnParity(hal: hal, splitPSO: psoNax128, combinePSO: psoCombine,
                                              qHeads: c.q, kvHeads: c.kv, headDim: 128,
                                              maxCache: c.mc, newOffset: c.off, M: c.m, causal: c.caus,
                                              splits: c.sp, useNax: true, rotated: rotated)
                }
            }
            for c in [(8, 2, 17, 45, 5, 1, 3), (12, 2, 12, 9, 8, 0, 4)] {
                try assertSplitAttnParity(hal: hal, splitPSO: psoSplit256, combinePSO: psoCombine,
                                          qHeads: c.0, kvHeads: c.1, headDim: 256,
                                          maxCache: c.2, newOffset: c.3, M: c.4, causal: c.5,
                                          splits: c.6, useNax: false, rotated: rotated)
            }
        }
    }

    func testDFlashAttnGQASharedKVCausalAndWrapParity() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let pso = try hal.pipeline("qwg_dflash_attn", fcDrafterRotated: false, fcHeadRotated: false)
        for c in [(4, 4, 16, 5, 1, 0), (8, 2, 10, 13, 5, 1), (12, 2, 12, 9, 8, 0)] {
            try assertAttnParity(hal: hal, pso: pso, qHeads: c.0, kvHeads: c.1,
                                 maxCache: c.2, newOffset: c.3, M: c.4, causal: c.5)
        }
    }

    func testDFlashAttnValidStartMaskingParity() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let pso128 = try hal.pipeline("qwg_dflash_attn", fcDrafterRotated: false, fcHeadRotated: false)
        let pso256 = try hal.pipeline("qwg_dflash_attn_d256", fcDrafterRotated: false, fcHeadRotated: false)
        let psoSplit128 = try hal.pipeline("qwg_dflash_attn_split")
        let psoSplit256 = try hal.pipeline("qwg_dflash_attn_split_d256")
        let psoNax128 = hal.caps.isMetal4TensorCapable ? try hal.pipeline("qwg_dflash_attn_nax_split_d128") : nil
        let psoCombine = try hal.pipeline("qwg_dflash_attn_combine", fcDrafterRotated: false, fcHeadRotated: false)

        for validStart in [100, 120] {
            try assertAttnParity(hal: hal, pso: pso128, qHeads: 8, kvHeads: 2, headDim: 128,
                                 maxCache: 64, newOffset: 120, M: 5, causal: 0, validStart: validStart)
            try assertAttnParity(hal: hal, pso: pso256, qHeads: 8, kvHeads: 2, headDim: 256,
                                 maxCache: 64, newOffset: 120, M: 5, causal: 1, validStart: validStart)
            try assertSplitAttnParity(hal: hal, splitPSO: psoSplit128, combinePSO: psoCombine,
                                      qHeads: 8, kvHeads: 2, headDim: 128, maxCache: 64, newOffset: 120,
                                      M: 5, causal: 0, splits: 3, useNax: false, rotated: false, validStart: validStart)
            try assertSplitAttnParity(hal: hal, splitPSO: psoSplit256, combinePSO: psoCombine,
                                      qHeads: 8, kvHeads: 2, headDim: 256, maxCache: 64, newOffset: 120,
                                      M: 5, causal: 1, splits: 3, useNax: false, rotated: false, validStart: validStart)
            if let psoNax128 {
                try assertSplitAttnParity(hal: hal, splitPSO: psoNax128, combinePSO: psoCombine,
                                          qHeads: 8, kvHeads: 2, headDim: 128, maxCache: 64, newOffset: 120,
                                          M: 5, causal: 0, splits: 3, useNax: true, rotated: false, validStart: validStart)
            }
        }
    }

    func testDFlashAttnAndRopeD256Parity() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        for rotated in [false, true] {
            let pso = try hal.pipeline("qwg_dflash_attn_d256", fcDrafterRotated: rotated, fcHeadRotated: false)
            for c in [(8, 2, 10, 13, 5, 1), (12, 2, 12, 9, 8, 0)] {
                try assertAttnParity(hal: hal, pso: pso, qHeads: c.0, kvHeads: c.1, headDim: 256,
                                     maxCache: c.2, newOffset: c.3, M: c.4, causal: c.5, rotated: rotated)
            }
        }
        let psoCtx = try hal.pipeline("qwg_dflash_rope_kv_ctx_d256")
        let psoProp = try hal.pipeline("qwg_dflash_rope_qk_prop_d256")
        let qHeads = 4, kvHeads = 2, headDim = 256, S = 3, M = 2, maxCache = 4, off = 3
        let qDim = qHeads * headDim, kvDim = kvHeads * headDim, qkvStride = qDim + 2 * kvDim
        let eps: Float = 1e-6
        let invFreq = (0..<(headDim / 2)).map { i in 1.0 / powf(1e6, Float(2 * i) / Float(headDim)) }
        let wq = (0..<headDim).map { Float16(0.8 + 0.01 * Float($0 % 17)).bitPattern }
        let wk = (0..<headDim).map { Float16(0.9 + 0.01 * Float($0 % 13)).bitPattern }
        let kvCtx = (0..<(S * 2 * kvDim)).map { Float16(sin(Float($0) * 0.13) * 0.5).bitPattern }
        let qkvProp = (0..<(M * qkvStride)).map { Float16(cos(Float($0) * 0.11) * 0.5).bitPattern }

        let wqBuf = try sharedBuffer(hal.device, wq), wkBuf = try sharedBuffer(hal.device, wk)
        let freqBuf = try sharedBuffer(hal.device, invFreq)
        let kvCtxBuf = try sharedBuffer(hal.device, kvCtx), qkvBuf = try sharedBuffer(hal.device, qkvProp)
        let kCacheBuf = try zeroBuffer(hal.device, byteCount: maxCache * kvDim * 2)
        let vCacheBuf = try zeroBuffer(hal.device, byteCount: maxCache * kvDim * 2)

        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        var cOff = UInt32(off), epsU = eps, mcU = UInt32(maxCache), kvhU = UInt32(kvHeads), qhU = UInt32(qHeads)
        enc.setComputePipelineState(psoCtx)
        enc.setBuffer(kvCtxBuf, offset: 0, index: 0); enc.setBuffer(wkBuf, offset: 0, index: 1)
        enc.setBuffer(freqBuf, offset: 0, index: 2); enc.setBuffer(kCacheBuf, offset: 0, index: 3)
        enc.setBuffer(vCacheBuf, offset: 0, index: 4); enc.setBytes(&cOff, length: 4, index: 5)
        enc.setBytes(&epsU, length: 4, index: 6); enc.setBytes(&mcU, length: 4, index: 7)
        enc.setBytes(&kvhU, length: 4, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: S, height: kvHeads, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        var pOff = UInt32(off + S)
        enc.setComputePipelineState(psoProp)
        enc.setBuffer(qkvBuf, offset: 0, index: 0); enc.setBuffer(wqBuf, offset: 0, index: 1)
        enc.setBuffer(wkBuf, offset: 0, index: 2); enc.setBuffer(freqBuf, offset: 0, index: 3)
        enc.setBytes(&pOff, length: 4, index: 4); enc.setBytes(&epsU, length: 4, index: 5)
        enc.setBytes(&qhU, length: 4, index: 6); enc.setBytes(&kvhU, length: 4, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: M, height: qHeads + kvHeads, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        func refNormRope(_ v: [UInt16], base: Int, w: [UInt16], pos: Int) -> [Double] {
            let x = (0..<headDim).map { Double(Float16(bitPattern: v[base + $0])) }
            let meanSq = x.reduce(0.0) { $0 + $1 * $1 } / Double(headDim)
            let rstd = 1.0 / sqrt(meanSq + Double(eps))
            let n = (0..<headDim).map { x[$0] * rstd * Double(Float16(bitPattern: w[$0])) }
            var out = [Double](repeating: 0, count: headDim)
            for i in 0..<(headDim / 2) {
                let a = Double(pos) * Double(invFreq[i])
                let c = cos(a), s = sin(a)
                out[i] = n[i] * c - n[i + headDim / 2] * s
                out[i + headDim / 2] = n[i + headDim / 2] * c + n[i] * s
            }
            return out
        }
        let kOutPtr = kCacheBuf.contents().assumingMemoryBound(to: UInt16.self)
        let vOutPtr = vCacheBuf.contents().assumingMemoryBound(to: UInt16.self)
        for s in 0..<S {
            let slot = (off + s) % maxCache
            for h in 0..<kvHeads {
                let expected = refNormRope(kvCtx, base: s * 2 * kvDim + h * headDim, w: wk, pos: off + s)
                for d in 0..<headDim {
                    let gotK = Double(Float16(bitPattern: kOutPtr[slot * kvDim + h * headDim + d]))
                    let gotV = Float16(bitPattern: vOutPtr[slot * kvDim + h * headDim + d]).bitPattern
                    XCTAssertEqual(gotK, expected[d], accuracy: 2e-3)
                    XCTAssertEqual(gotV, kvCtx[s * 2 * kvDim + kvDim + h * headDim + d])
                }
            }
        }
        let qkvOutPtr = qkvBuf.contents().assumingMemoryBound(to: UInt16.self)
        for m in 0..<M {
            let pos = off + S + m
            for h in 0..<(qHeads + kvHeads) {
                let isQ = h < qHeads
                let offInRow = isQ ? (h * headDim) : (qDim + (h - qHeads) * headDim)
                let expected = refNormRope(qkvProp, base: m * qkvStride + offInRow, w: isQ ? wq : wk, pos: pos)
                for d in 0..<headDim {
                    let got = Double(Float16(bitPattern: qkvOutPtr[m * qkvStride + offInRow + d]))
                    XCTAssertEqual(got, expected[d], accuracy: 2e-3)
                }
            }
        }
        _ = qkvProp.count
    }
}
