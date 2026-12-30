// QWShortConv2DTiledTests.swift — CPU-reference parity tests for 2D time-tiled ShortConv causal and gated kernels.
import Foundation
import Metal
import XCTest
@testable import QWGDN
import QWAlloc
import QWCore
import QWHAL

final class QWShortConv2DTiledTests: XCTestCase {
    private func verifyCausal(
        hal: QWHal, conv: QWShortConv, seqLen: Int, channels: Int, kernelSize: Int,
        withState: Bool, aliasState: Bool = false
    ) throws {
        let stateRows = max(0, kernelSize - 1)
        let bytes = (seqLen * channels * 2 + channels * kernelSize + channels + stateRows * channels * 2) * 2 + 8192
        let arena = try QWArena(hal: hal, weights: 0, activations: bytes, kv: 0, gdnStates: 0)
        let a = arena.activationsRegion()
        let xT = try a.allocate(QWTensorShape([seqLen, channels], .f16))
        let wT = try a.allocate(QWTensorShape([channels, kernelSize], .f16))
        let bT = try a.allocate(QWTensorShape([channels], .f16))
        let oT = try a.allocate(QWTensorShape([seqLen, channels], .f16))
        let stInT = withState ? (try a.allocate(QWTensorShape([stateRows, channels], .f16))) : nil
        let stOutT = withState ? (aliasState ? stInT : (try a.allocate(QWTensorShape([stateRows, channels], .f16)))) : nil

        let xP = arena.cpuPointer(of: xT).assumingMemoryBound(to: Float16.self)
        let wP = arena.cpuPointer(of: wT).assumingMemoryBound(to: Float16.self)
        let bP = arena.cpuPointer(of: bT).assumingMemoryBound(to: Float16.self)
        var xH = [Float](repeating: 0, count: seqLen * channels)
        var wH = [Float](repeating: 0, count: channels * kernelSize)
        var bH = [Float](repeating: 0, count: channels)
        var sInH = [Float](repeating: 0, count: stateRows * channels)
        for i in 0..<xH.count { let v = Float16(sinf(Float(i) * 0.03) * 0.7); xP[i] = v; xH[i] = Float(v) }
        for i in 0..<wH.count { let v = Float16(cosf(Float(i) * 0.07) * 0.5); wP[i] = v; wH[i] = Float(v) }
        for i in 0..<bH.count { let v = Float16(sinf(Float(i) * 0.11) * 0.2); bP[i] = v; bH[i] = Float(v) }
        if let stInT {
            let sp = arena.cpuPointer(of: stInT).assumingMemoryBound(to: Float16.self)
            for i in 0..<sInH.count { let v = Float16(cosf(Float(i) * 0.05) * 0.4); sp[i] = v; sInH[i] = Float(v) }
        }

        let (cb, enc) = try XCTUnwrap(hal.begin())
        try conv.encodeCausal(
            enc, x: xT, weight: wT, bias: bT, stateIn: stInT, out: oT, stateOut: stOutT,
            seqLen: seqLen, channels: channels, kernelSize: kernelSize
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let oP = arena.cpuPointer(of: oT).assumingMemoryBound(to: Float16.self)
        var maxErr: Float = 0
        for c in 0..<channels {
            for t in 0..<seqLen {
                var acc = bH[c]
                for k in 0..<kernelSize {
                    let srcT = t - (kernelSize - 1 - k)
                    let xv: Float = if srcT >= 0 {
                        xH[srcT * channels + c]
                    } else if withState {
                        sInH[(stateRows + srcT) * channels + c]
                    } else {
                        0
                    }
                    acc += xv * wH[c * kernelSize + k]
                }
                maxErr = max(maxErr, abs(Float(oP[t * channels + c]) - acc))
            }
        }
        XCTAssertLessThan(maxErr, 2e-3, "causal mismatch seq=\(seqLen) K=\(kernelSize) state=\(withState)")
        if let stOutT {
            let soP = arena.cpuPointer(of: stOutT).assumingMemoryBound(to: Float16.self)
            for s in 0..<stateRows {
                let srcT = seqLen - stateRows + s
                for c in 0..<channels {
                    let expected: Float = if srcT >= 0 { xH[srcT * channels + c] } else { sInH[(stateRows + srcT) * channels + c] }
                    XCTAssertEqual(Float(soP[s * channels + c]), expected, accuracy: 1e-4)
                }
            }
        }
    }

    private func verifyGatedCausal(hal: QWHal, conv: QWShortConv, seqLen: Int, channels: Int, kernelSize: Int) throws {
        let bytes = (seqLen * 3 * channels + seqLen * channels + channels * kernelSize + channels) * 2 + 8192
        let arena = try QWArena(hal: hal, weights: 0, activations: bytes, kv: 0, gdnStates: 0)
        let a = arena.activationsRegion()
        let bcxT = try a.allocate(QWTensorShape([seqLen, 3 * channels], .f16))
        let wT = try a.allocate(QWTensorShape([channels, kernelSize], .f16))
        let bT = try a.allocate(QWTensorShape([channels], .f16))
        let oT = try a.allocate(QWTensorShape([seqLen, channels], .f16))

        let bcxP = arena.cpuPointer(of: bcxT).assumingMemoryBound(to: Float16.self)
        let wP = arena.cpuPointer(of: wT).assumingMemoryBound(to: Float16.self)
        let bP = arena.cpuPointer(of: bT).assumingMemoryBound(to: Float16.self)
        var bcxH = [Float](repeating: 0, count: seqLen * 3 * channels)
        var wH = [Float](repeating: 0, count: channels * kernelSize)
        var bH = [Float](repeating: 0, count: channels)
        for i in 0..<bcxH.count { let v = Float16(sinf(Float(i) * 0.023) * 0.8); bcxP[i] = v; bcxH[i] = Float(v) }
        for i in 0..<wH.count { let v = Float16(cosf(Float(i) * 0.09) * 0.5); wP[i] = v; wH[i] = Float(v) }
        for i in 0..<bH.count { let v = Float16(sinf(Float(i) * 0.13) * 0.15); bP[i] = v; bH[i] = Float(v) }

        let (cb, enc) = try XCTUnwrap(hal.begin())
        try conv.encodeGatedCausal(enc, bcx: bcxT, weight: wT, bias: bT, out: oT, seqLen: seqLen, channels: channels, kernelSize: kernelSize)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let oP = arena.cpuPointer(of: oT).assumingMemoryBound(to: Float16.self)
        var maxErr: Float = 0
        for c in 0..<channels {
            for t in 0..<seqLen {
                var acc = bH[c]
                for k in 0..<kernelSize {
                    let srcT = t - (kernelSize - 1 - k)
                    if srcT >= 0 {
                        let base = srcT * 3 * channels
                        let bx = bcxH[base + c] * bcxH[base + 2 * channels + c]
                        acc += bx * wH[c * kernelSize + k]
                    }
                }
                let cGate = bcxH[t * 3 * channels + channels + c]
                maxErr = max(maxErr, abs(Float(oP[t * channels + c]) - (cGate * acc)))
            }
        }
        XCTAssertLessThan(maxErr, 2e-3, "gated causal mismatch seq=\(seqLen) K=\(kernelSize)")
    }

    private func verifyGatedCausalAliased(hal: QWHal, conv: QWShortConv, seqLen: Int, channels: Int, kernelSize: Int) throws {
        let stateRows = max(0, kernelSize - 1)
        let bytes = (seqLen * 4 * channels + channels * (kernelSize + 1 + stateRows)) * 2 + 8192
        let arena = try QWArena(hal: hal, weights: 0, activations: bytes, kv: 0, gdnStates: 0)
        let a = arena.activationsRegion()
        let bcxT = try a.allocate(QWTensorShape([seqLen, 3 * channels], .f16))
        let wT = try a.allocate(QWTensorShape([channels, kernelSize], .f16))
        let bT = try a.allocate(QWTensorShape([channels], .f16))
        let oT = try a.allocate(QWTensorShape([seqLen, channels], .f16))
        let ringT = try a.allocate(QWTensorShape([stateRows, channels], .f16))

        let bcxP = arena.cpuPointer(of: bcxT).assumingMemoryBound(to: Float16.self)
        let wP = arena.cpuPointer(of: wT).assumingMemoryBound(to: Float16.self)
        let bP = arena.cpuPointer(of: bT).assumingMemoryBound(to: Float16.self)
        let rP = arena.cpuPointer(of: ringT).assumingMemoryBound(to: Float16.self)
        var bcxH = [Float](repeating: 0, count: seqLen * 3 * channels)
        var wH = [Float](repeating: 0, count: channels * kernelSize)
        var bH = [Float](repeating: 0, count: channels)
        var sInH = [Float](repeating: 0, count: stateRows * channels)
        for i in 0..<bcxH.count { let v = Float16(sinf(Float(i) * 0.023) * 0.8); bcxP[i] = v; bcxH[i] = Float(v) }
        for i in 0..<wH.count { let v = Float16(cosf(Float(i) * 0.09) * 0.5); wP[i] = v; wH[i] = Float(v) }
        for i in 0..<bH.count { let v = Float16(sinf(Float(i) * 0.13) * 0.15); bP[i] = v; bH[i] = Float(v) }
        for i in 0..<sInH.count { let v = Float16(cosf(Float(i) * 0.06) * 0.45); rP[i] = v; sInH[i] = Float(v) }

        let (cb, enc) = try XCTUnwrap(hal.begin())
        try conv.encodeGatedCausal(
            enc, bcx: bcxT, weight: wT, bias: bT, stateIn: ringT, out: oT, stateOut: ringT,
            seqLen: seqLen, channels: channels, kernelSize: kernelSize
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let oP = arena.cpuPointer(of: oT).assumingMemoryBound(to: Float16.self)
        var maxErr: Float = 0
        for c in 0..<channels {
            for t in 0..<seqLen {
                var acc = bH[c]
                for k in 0..<kernelSize {
                    let srcT = t - (kernelSize - 1 - k)
                    let xv: Float = if srcT >= 0 {
                        bcxH[srcT * 3 * channels + c] * bcxH[srcT * 3 * channels + 2 * channels + c]
                    } else {
                        sInH[(stateRows + srcT) * channels + c]
                    }
                    acc += xv * wH[c * kernelSize + k]
                }
                let cGate = bcxH[t * 3 * channels + channels + c]
                maxErr = max(maxErr, abs(Float(oP[t * channels + c]) - (cGate * acc)))
            }
        }
        XCTAssertLessThan(maxErr, 2e-3, "aliased gated causal mismatch seq=\(seqLen) K=\(kernelSize)")
    }

    func test2DTimeTiledCausalAndGatedShortConvParity() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal HAL")
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let conv = try QWShortConv(hal: hal)
        for seqLen in [1, 3, 64, 65, 195] {
            try verifyCausal(hal: hal, conv: conv, seqLen: seqLen, channels: 32, kernelSize: 3, withState: true)
            try verifyCausal(hal: hal, conv: conv, seqLen: seqLen, channels: 32, kernelSize: 7, withState: false)
            try verifyGatedCausal(hal: hal, conv: conv, seqLen: seqLen, channels: 32, kernelSize: 3)
            try verifyGatedCausal(hal: hal, conv: conv, seqLen: seqLen, channels: 32, kernelSize: 4)
        }
        for seqLen in [65, 195] {
            for k in [3, 4, 5] {
                try verifyCausal(hal: hal, conv: conv, seqLen: seqLen, channels: 64, kernelSize: k, withState: true, aliasState: true)
                try verifyGatedCausalAliased(hal: hal, conv: conv, seqLen: seqLen, channels: 64, kernelSize: k)
            }
        }
    }

    func testStatesOverlapAccountsForRegionBaseOffset() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || MTLCreateSystemDefaultDevice() == nil,
            "Requires Metal device"
        )
        let dev = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let sharedBuf = try XCTUnwrap(dev.makeBuffer(length: 4096, options: .storageModeShared))
        let shape = QWTensorShape([2, 64], .f16)
        let stIn = QWTensorValue(region: QWMRegion(buffer: sharedBuf, base: 0, length: 512), offset: 0, shape: shape)
        let stOutDisjoint = QWTensorValue(region: QWMRegion(buffer: sharedBuf, base: 1024, length: 512), offset: 0, shape: shape)
        let stOutOverlap = QWTensorValue(region: QWMRegion(buffer: sharedBuf, base: 128, length: 512), offset: 0, shape: shape)
        XCTAssertFalse(QWShortConv.statesOverlap(stIn, stOutDisjoint))
        XCTAssertTrue(QWShortConv.statesOverlap(stIn, stOutOverlap))
    }
}
