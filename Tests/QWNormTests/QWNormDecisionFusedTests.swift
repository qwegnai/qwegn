// QWNormDecisionFusedTests.swift — CPU-reference parity tests for decision fused residual RMSNorm and vectorized arbitrary RMSNorm.
import Foundation
import Metal
import XCTest
@testable import QWNorm
import QWAlloc
import QWCore
import QWHAL

final class QWNormDecisionFusedTests: XCTestCase {
    private static func fwht32CPU(_ block: inout [Float]) {
        var step = 1
        while step < 32 {
            var i = 0
            while i < 32 {
                for j in 0..<step {
                    let a = block[i + j]
                    let b = block[i + j + step]
                    block[i + j] = a + b
                    block[i + j + step] = a - b
                }
                i += step * 2
            }
            step <<= 1
        }
        let invSqrt32: Float = 1.0 / sqrtf(32.0)
        for i in 0..<32 { block[i] *= invSqrt32 }
    }

    private static func refDecisionNormRow(
        residual: [Float],
        branch: [Float]?,
        gamma: [Float],
        eps: Float,
        unitOffset: Float,
        applyFwht32: Bool
    ) -> (res: [Float], out: [Float]) {
        let h = residual.count
        var res = residual
        var sumSq: Float = 0
        for i in 0..<h {
            if let b = branch { res[i] += b[i] }
            sumSq += res[i] * res[i]
        }
        let rstd = 1.0 / sqrtf(sumSq / Float(h) + eps)
        var out = [Float](repeating: 0, count: h)
        for i in 0..<h {
            out[i] = res[i] * rstd * (gamma[i] + unitOffset)
        }
        if applyFwht32 {
            var blk = [Float](repeating: 0, count: 32)
            for base in stride(from: 0, to: h, by: 32) {
                for j in 0..<32 { blk[j] = out[base + j] }
                fwht32CPU(&blk)
                for j in 0..<32 { out[base + j] = blk[j] }
            }
        }
        return (res, out)
    }

    private func verifyFusedCase(
        hal: QWHal,
        rows: Int,
        hidden: Int,
        branchMode: Int,
        hasUnitOffset: Bool,
        applyFwht32: Bool
    ) throws {
        let eps: Float = 1e-5
        let unitOff: Float = hasUnitOffset ? 1.0 : 0.0
        let n = rows * hidden
        let arena = try QWArena(hal: hal, weights: 0, activations: n * 16 + hidden * 8 + 4096, kv: 0, gdnStates: 0)
        let a = arena.activationsRegion()
        let resT = try a.allocate(QWTensorShape([n], .f32))
        let gammaT = try a.allocate(QWTensorShape([hidden], .f16))
        let outT = try a.allocate(QWTensorShape([n], .f16))
        let brF32 = try a.allocate(QWTensorShape([n], .f32))
        let brF16 = try a.allocate(QWTensorShape([n], .f16))

        let resPtr = arena.cpuPointer(of: resT).assumingMemoryBound(to: Float.self)
        let gamPtr = arena.cpuPointer(of: gammaT).assumingMemoryBound(to: Float16.self)
        let b32Ptr = arena.cpuPointer(of: brF32).assumingMemoryBound(to: Float.self)
        let b16Ptr = arena.cpuPointer(of: brF16).assumingMemoryBound(to: Float16.self)

        var resHost = [Float](repeating: 0, count: n)
        var gamHost = [Float](repeating: 0, count: hidden)
        var brHost = [Float](repeating: 0, count: n)
        for i in 0..<hidden {
            let v = Float16(sinf(Float(i) * 0.17) * 0.5 + 0.8)
            gamPtr[i] = v
            gamHost[i] = Float(v)
        }
        for i in 0..<n {
            resHost[i] = cosf(Float(i) * 0.07) * 1.3
            resPtr[i] = resHost[i]
            let bv = sinf(Float(i) * 0.13) * 0.6
            if branchMode == 2 {
                let h16 = Float16(bv)
                b16Ptr[i] = h16
                brHost[i] = Float(h16)
            } else {
                b32Ptr[i] = bv
                brHost[i] = bv
            }
        }

        let branchTensor: QWTensorValue? = branchMode == 0 ? nil : (branchMode == 1 ? brF32 : brF16)
        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWNorm.encodeDecisionRMSNormResidualF32(
            enc, hal: hal, branch: branchTensor, gamma: gammaT, out: outT, residual32: resT,
            rows: rows, hidden: hidden, eps: eps, hasUnitOffset: hasUnitOffset, applyFwht32: applyFwht32
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let outPtr = arena.cpuPointer(of: outT).assumingMemoryBound(to: Float16.self)
        var maxOutErr: Float = 0
        var maxResErr: Float = 0
        for r in 0..<rows {
            let lo = r * hidden
            let hi = lo + hidden
            let brSlice = branchMode == 0 ? nil : Array(brHost[lo..<hi])
            let ref = Self.refDecisionNormRow(
                residual: Array(resHost[lo..<hi]), branch: brSlice, gamma: gamHost,
                eps: eps, unitOffset: unitOff, applyFwht32: applyFwht32 && hal.weightBasis.rotatesActivations
            )
            for c in 0..<hidden {
                maxResErr = max(maxResErr, abs(resPtr[lo + c] - ref.res[c]))
                let refF16 = Float(Float16(ref.out[c]))
                let denom = max(Float(1.0), abs(refF16))
                maxOutErr = max(maxOutErr, abs(Float(outPtr[lo + c]) - refF16) / denom)
            }
        }
        XCTAssertLessThan(maxResErr, 1e-5, "residual mismatch rows=\(rows) h=\(hidden) mode=\(branchMode)")
        XCTAssertLessThan(maxOutErr, 1e-3, "norm out rel mismatch rows=\(rows) h=\(hidden) mode=\(branchMode) rot=\(applyFwht32)")
    }

    func testDecisionFusedResidualNormAndVectorizedArbitraryRMSNorm() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal HAL")
        let halRot = try QWHal(geometry: .qwen38_27b, weightBasis: .rotated)
        for hidden in [64, 256] {
            for mode in [0, 1, 2] {
                try verifyFusedCase(hal: halRot, rows: 5, hidden: hidden, branchMode: mode, hasUnitOffset: false, applyFwht32: false)
                try verifyFusedCase(hal: halRot, rows: 5, hidden: hidden, branchMode: mode, hasUnitOffset: true, applyFwht32: true)
            }
        }
        let halStd = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        try verifyFusedCase(hal: halStd, rows: 4, hidden: 128, branchMode: 1, hasUnitOffset: false, applyFwht32: true)

        let arena = try QWArena(hal: halStd, weights: 0, activations: 64 * 1024, kv: 0, gdnStates: 0)
        let a = arena.activationsRegion()
        for hidden in [64, 70] {
            let rows = 3
            let xT = try a.allocate(QWTensorShape([rows * hidden], .f16))
            let gT = try a.allocate(QWTensorShape([hidden], .f16))
            let oT = try a.allocate(QWTensorShape([rows * hidden], .f16))
            let xPtr = arena.cpuPointer(of: xT).assumingMemoryBound(to: Float16.self)
            let gPtr = arena.cpuPointer(of: gT).assumingMemoryBound(to: Float16.self)
            var xH = [Float](repeating: 0, count: rows * hidden)
            var gH = [Float](repeating: 0, count: hidden)
            for i in 0..<hidden { let v = Float16(0.5 + 0.1 * sinf(Float(i))); gPtr[i] = v; gH[i] = Float(v) }
            for i in 0..<(rows * hidden) { let v = Float16(cosf(Float(i) * 0.11)); xPtr[i] = v; xH[i] = Float(v) }
            let (cb, enc) = try XCTUnwrap(halStd.begin())
            try QWNorm.encodeArbitraryRMSNorm(enc, hal: halStd, x: xT, gamma: gT, out: oT, rows: rows, hidden: hidden, eps: 1e-5, hasUnitOffset: false)
            halStd.end(cb, enc)
            cb.waitUntilCompleted()
            let oPtr = arena.cpuPointer(of: oT).assumingMemoryBound(to: Float16.self)
            for r in 0..<rows {
                let ref = Self.refDecisionNormRow(
                    residual: Array(xH[(r * hidden)..<((r + 1) * hidden)]), branch: nil, gamma: gH,
                    eps: 1e-5, unitOffset: 0, applyFwht32: false
                )
                for c in 0..<hidden {
                    XCTAssertLessThan(abs(Float(oPtr[r * hidden + c]) - ref.out[c]), 2e-3)
                }
            }
        }
    }

    func testUnitRMSNormAndFusedPlainSandwichParity() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal HAL")
        let halStd: QWHal
        do { halStd = try QWHal(geometry: .qwen38_27b, weightBasis: .standard) } catch { throw XCTSkip("QWHal unavailable: \(error)") }
        let rows = 3, hidden = 256, n = rows * hidden
        let arena = try QWArena(hal: halStd, weights: 0, activations: n * 32 + hidden * 16 + 4096, kv: 0, gdnStates: 0)
        let a = arena.activationsRegion()
        let xUnit = try a.allocate(QWTensorShape([n], .f16))
        let yUnit = try a.allocate(QWTensorShape([n], .f16))
        let xuPtr = arena.cpuPointer(of: xUnit).assumingMemoryBound(to: Float16.self)
        var xH = [Float](repeating: 0, count: n)
        for i in 0..<n { let v = Float16(sinf(Float(i) * 0.09) * 1.2); xuPtr[i] = v; xH[i] = Float(v) }
        let (cbU, encU) = try XCTUnwrap(halStd.begin())
        try QWNorm.encodeUnitRMSNorm(encU, hal: halStd, x: xUnit, out: yUnit, rows: rows, hidden: hidden, eps: 1e-5)
        halStd.end(cbU, encU)
        cbU.waitUntilCompleted()
        XCTAssertEqual(cbU.status, .completed)
        let yuPtr = arena.cpuPointer(of: yUnit).assumingMemoryBound(to: Float16.self)
        for r in 0..<rows {
            let zeroGam = [Float](repeating: 0, count: hidden)
            let ref = Self.refDecisionNormRow(
                residual: Array(xH[(r * hidden)..<((r + 1) * hidden)]), branch: nil, gamma: zeroGam,
                eps: 1e-5, unitOffset: 1.0, applyFwht32: false)
            for c in 0..<hidden {
                XCTAssertLessThan(abs(Float(yuPtr[r * hidden + c]) - ref.out[c]), 2e-3)
            }
        }

        let halRot = try QWHal(geometry: .qwen38_27b, weightBasis: .rotated)
        for doFwht in [false, true] {
            let activeHal = doFwht ? halRot : halStd
            let resT = try a.allocate(QWTensorShape([n], .f16))
            let brT = try a.allocate(QWTensorShape([n], .f16))
            let postG = try a.allocate(QWTensorShape([hidden], .f16))
            let preG = try a.allocate(QWTensorShape([hidden], .f16))
            let outT = try a.allocate(QWTensorShape([n], .f16))
            let resP = arena.cpuPointer(of: resT).assumingMemoryBound(to: Float16.self)
            let brP = arena.cpuPointer(of: brT).assumingMemoryBound(to: Float16.self)
            let pgP = arena.cpuPointer(of: postG).assumingMemoryBound(to: Float16.self)
            let ngP = arena.cpuPointer(of: preG).assumingMemoryBound(to: Float16.self)
            var resH = [Float](repeating: 0, count: n), brH = [Float](repeating: 0, count: n)
            var pgH = [Float](repeating: 0, count: hidden), ngH = [Float](repeating: 0, count: hidden)
            for i in 0..<hidden {
                let pv = Float16(0.2 * sinf(Float(i) * 0.13)); pgP[i] = pv; pgH[i] = Float(pv)
                let nv = Float16(0.3 * cosf(Float(i) * 0.17)); ngP[i] = nv; ngH[i] = Float(nv)
            }
            for i in 0..<n {
                let rv = Float16(cosf(Float(i) * 0.05) * 0.8); resP[i] = rv; resH[i] = Float(rv)
                let bv = Float16(sinf(Float(i) * 0.11) * 0.7); brP[i] = bv; brH[i] = Float(bv)
            }
            let (cb, enc) = try XCTUnwrap(activeHal.begin())
            try QWNorm.encodePostRMSNormSandwichResidual(
                enc, hal: activeHal, residual: resT, branch: brT,
                postGamma: postG, nextPreGamma: preG, nextOut: outT,
                rows: rows, hidden: hidden, postEps: 1e-8, preEps: 1e-5,
                postUnitOffset: true, preUnitOffset: true, applyFwht32: doFwht)
            activeHal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
            let outP = arena.cpuPointer(of: outT).assumingMemoryBound(to: Float16.self)
            for r in 0..<rows {
                let post = Self.refDecisionNormRow(
                    residual: Array(brH[(r * hidden)..<((r + 1) * hidden)]), branch: nil, gamma: pgH,
                    eps: 1e-8, unitOffset: 1.0, applyFwht32: false)
                var merged = [Float](repeating: 0, count: hidden)
                for c in 0..<hidden { merged[c] = Float(Float16(resH[r * hidden + c] + post.out[c])) }
                let pre = Self.refDecisionNormRow(
                    residual: merged, branch: nil, gamma: ngH,
                    eps: 1e-5, unitOffset: 1.0, applyFwht32: doFwht)
                for c in 0..<hidden {
                    XCTAssertLessThan(abs(Float(resP[r * hidden + c]) - merged[c]), 3e-3)
                    XCTAssertLessThan(abs(Float(outP[r * hidden + c]) - pre.out[c]), 4e-3)
                }
            }
        }
    }
}
