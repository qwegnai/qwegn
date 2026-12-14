// QWWave2KernelParityTests.swift — Parity tests for inverted-loop AQ rows4_m and SHVQ GDN rows4_m_body (M=2,4,5,8 vs M=1).
import Foundation
import Metal
import XCTest
@testable import QWGEMM
import QWAlloc
import QWCore
import QWHAL
import QWQuant

final class QWWave2KernelParityTests: XCTestCase {
    private static func makeHal() throws -> QWHal {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && MTLCreateSystemDefaultDevice() != nil,
            "Wave 2 Metal kernel parity requires bare-metal Apple Silicon GPU"
        )
        return try QWHal(geometry: try makeHybridGeometry())
    }

    private static func makeHybridGeometry() throws -> QWModelGeometry {
        let text: [String: Any] = [
            "model_type": "qwen3_5_text",
            "hidden_size": 256,
            "vocab_size": 64,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "full_attention_interval": 2,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "intermediate_size": 512,
            "partial_rotary_factor": 1.0,
            "rope_theta": 1e7,
            "eos_token_id": 2,
            "linear_key_head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
        ]
        let data = try JSONSerialization.data(withJSONObject: ["text_config": text])
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: data))
    }

    private func makeAQBank(bits: Int, group: Int, n: Int, k: Int, seedInit: UInt32 = 0x1234_5678) throws -> Data {
        var seed = seedInit ^ UInt32(bits * 97 + group)
        var bank = Data()
        let mask = UInt32((1 << bits) - 1)
        for r in 0..<n {
            for g in 0..<(k / group) {
                let vals = (0..<group).map { idx -> UInt32 in
                    seed = seed &* 1664525 &+ 1013904223
                    return ((seed >> 12) ^ UInt32(r * 7 + g * 11 + idx)) & mask
                }
                let sc = Float(Float16(0.025 * (1.0 + 0.1 * Float((r + g) % 5))))
                let bi = Float(Float16(-0.35 + 0.05 * Float((r + g) % 4)))
                bank.append(try QWAQBlock.pack(bits: bits, group: group, values: vals, scale: sc, bias: bi))
            }
        }
        return bank
    }

    private func makeSHVQBank(bits: Int, group: Int, n: Int, k: Int, seedInit: UInt32 = 0x9E37_79B9) -> Data {
        let groups = k / group
        let gBytes = QWSHVQBlock.bytes(bits: bits, group: group)
        var seed = seedInit ^ UInt32(bits * 131 + group)
        var bank = Data(count: n * groups * gBytes)
        bank.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let ptr = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            for r in 0..<n {
                for g in 0..<groups {
                    let base = (r * groups + g) * gBytes
                    let sc = Float16(0.05 * (1.0 + 0.15 * Float((r + g) % 7))).bitPattern
                    ptr[base] = UInt8(sc & 0xFF)
                    ptr[base + 1] = UInt8(sc >> 8)
                    for b in 2..<gBytes {
                        seed = seed &* 1664525 &+ 1013904223
                        ptr[base + b] = UInt8((seed >> 16) & 0xFF)
                    }
                }
            }
        }
        return bank
    }

    private func makeActivations(count: Int, seedInit: UInt32) -> [Float16] {
        var seed = seedInit
        return (0..<count).map { _ in
            seed = seed &* 1664525 &+ 1013904223
            return Float16(Float(Int32(truncatingIfNeeded: seed >> 8) % 512) / 512.0 - 0.5)
        }
    }

    private func step(_ hal: QWHal, _ f: (any MTLComputeCommandEncoder) throws -> Void) throws {
        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        try f(enc)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error, "GPU step failed: \(String(describing: cb.error))")
    }

    func testAQRows4MParityVsM1AcrossBitWidths() throws {
        let hal = try Self.makeHal()
        let n = 19, k = 256, maxM = 8
        let specs: [(bits: Int, group: Int)] = [(2, 32), (3, 64), (4, 32), (6, 64), (8, 32)]

        for (bits, group) in specs {
            let bank = try makeAQBank(bits: bits, group: group, n: n, k: k)
            let arena = try QWArena(hal: hal, weights: bank.count + (1 << 20),
                                    activations: (4 << 20), kv: 0, gdnStates: 0)
            let wBuf = try arena.weightsRegion().allocate(QWTensorShape([(bank.count + 1) / 2], .f16))
            arena.copyIn(wBuf, from: bank)
            let act = arena.activationsRegion()
            let xVals = makeActivations(count: maxM * k, seedInit: UInt32(0x3100 + bits * 19 + group))
            let xBuf = try act.allocate(QWTensorShape([maxM * k], .f16))
            arena.write(xBuf, from: xVals)

            let yRef16 = try act.allocate(QWTensorShape([maxM * n], .f16))
            let yRef32 = try act.allocate(QWTensorShape([maxM * n], .f32))
            try step(hal) { enc in
                for r in 0..<maxM {
                    let xr = xBuf.slice(byteOffset: r * k * 2, count: k, dtype: .f16)
                    let yr16 = yRef16.slice(byteOffset: r * n * 2, count: n, dtype: .f16)
                    let yr32 = yRef32.slice(byteOffset: r * n * 4, count: n, dtype: .f32)
                    try QWGemmAQ.encodeDecodeT4(enc, hal: hal, blocks: wBuf, x: xr, y16: yr16,
                                                n: n, k: k, bits: bits, group: group, rows: 1, isSHVQ: false)
                    try QWGemmAQ.encode(enc, hal: hal, blocks: wBuf, x: xr, y: yr32,
                                        n: n, k: k, bits: bits, group: group, rows: 1, isSHVQ: false)
                }
            }
            let ref16 = arena.read(yRef16, as: UInt16.self, count: maxM * n).map { Float(Float16(bitPattern: $0)) }
            let ref32 = arena.read(yRef32, as: Float.self, count: maxM * n)

            for m in [2, 4, 5, 8] {
                let xm = xBuf.slice(byteOffset: 0, count: m * k, dtype: .f16)
                let ym16 = try act.allocate(QWTensorShape([m * n], .f16))
                let ym32 = try act.allocate(QWTensorShape([m * n], .f32))
                try step(hal) { enc in
                    try QWGemmAQ.encodeDecodeT4(enc, hal: hal, blocks: wBuf, x: xm, y16: ym16,
                                                n: n, k: k, bits: bits, group: group, rows: m, isSHVQ: false)
                    try QWGemmAQ.encode(enc, hal: hal, blocks: wBuf, x: xm, y: ym32,
                                        n: n, k: k, bits: bits, group: group, rows: m, isSHVQ: false)
                }
                let got16 = arena.read(ym16, as: UInt16.self, count: m * n).map { Float(Float16(bitPattern: $0)) }
                let got32 = arena.read(ym32, as: Float.self, count: m * n)
                let tol16: Float = 0.0
                let tol32: Float = 0.0
                for i in 0..<(m * n) {
                    XCTAssertEqual(got16[i], ref16[i], accuracy: tol16,
                                   "AQ\(bits)_G\(group) dx_h16_t4 m=\(m) idx=\(i)")
                    XCTAssertEqual(got32[i], ref32[i], accuracy: tol32,
                                   "AQ\(bits)_G\(group) v4_f32 m=\(m) idx=\(i)")
                }
            }
        }
    }

    func testSHVQGDNRows4MParityVsM1AcrossFormats() throws {
        let hal = try Self.makeHal()
        let geom = hal.geometry
        let k = geom.hidden
        let vHeads = geom.gdnVHeads
        let totalN = geom.gdnQKVChannels + geom.gdnZChannels + 2 * vHeads
        let ctrlStride = 2 * vHeads
        let maxM = 8
        let specs: [(bits: Int, group: Int)] = [(1, 64), (15, 32), (15, 64), (2, 32), (3, 64), (4, 32)]

        for (bits, group) in specs {
            let bank = makeSHVQBank(bits: bits, group: group, n: totalN, k: k)
            let kernelName = try XCTUnwrap(QWGemmAQ.gdnInProjDecodeKernelName(bits: bits, group: group, isSHVQ: true))
            let pso = try hal.pipeline(kernelName)

            let arena = try QWArena(hal: hal, weights: bank.count + (1 << 20),
                                    activations: (4 << 20), kv: 0, gdnStates: 0)
            let wBuf = try arena.weightsRegion().allocate(QWTensorShape([(bank.count + 1) / 2], .f16))
            arena.copyIn(wBuf, from: bank)
            let act = arena.activationsRegion()
            let xVals = makeActivations(count: maxM * k, seedInit: UInt32(0x6200 + bits * 23 + group))
            let xBuf = try act.allocate(QWTensorShape([maxM * k], .f16))
            arena.write(xBuf, from: xVals)
            let aLogBuf = try act.allocate(QWTensorShape([vHeads], .f32))
            arena.write(aLogBuf, from: (0..<vHeads).map { -1.5 + 0.25 * Float($0) })
            let dtBiasBuf = try act.allocate(QWTensorShape([vHeads], .f32))
            arena.write(dtBiasBuf, from: (0..<vHeads).map { 0.2 - 0.1 * Float($0) })

            let yRef16 = try act.allocate(QWTensorShape([maxM * totalN], .f16))
            let yRef32 = try act.allocate(QWTensorShape([totalN], .f32))
            let ctrlRef = try act.allocate(QWTensorShape([maxM * ctrlStride], .f32))
            try step(hal) { enc in
                enc.setComputePipelineState(pso)
                wBuf.bind(enc, index: 0)
                yRef32.bind(enc, index: 3)
                aLogBuf.bind(enc, index: 9)
                dtBiasBuf.bind(enc, index: 10)
                var kU = UInt32(k)
                var nFlag = UInt32(totalN) | 0x4000_0000
                enc.setBytes(&nFlag, length: 4, index: 4)
                enc.setBytes(&kU, length: 4, index: 5)
                for r in 0..<maxM {
                    let xr = xBuf.slice(byteOffset: r * k * 2, count: k, dtype: .f16)
                    let yr16 = yRef16.slice(byteOffset: r * totalN * 2, count: totalN, dtype: .f16)
                    let br = ctrlRef.slice(byteOffset: r * ctrlStride * 4, count: vHeads, dtype: .f32)
                    let gr = ctrlRef.slice(byteOffset: (r * ctrlStride + vHeads) * 4, count: vHeads, dtype: .f32)
                    xr.bind(enc, index: 1)
                    yr16.bind(enc, index: 8)
                    br.bind(enc, index: 11)
                    gr.bind(enc, index: 12)
                    enc.dispatchThreadgroups(MTLSize(width: (totalN + 15) / 16, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
            }
            let ref16 = arena.read(yRef16, as: UInt16.self, count: maxM * totalN).map { Float(Float16(bitPattern: $0)) }
            let refCtrl = arena.read(ctrlRef, as: Float.self, count: maxM * ctrlStride)

            for m in [2, 4, 5, 8] {
                let xm = xBuf.slice(byteOffset: 0, count: m * k, dtype: .f16)
                let ym16 = try act.allocate(QWTensorShape([m * totalN], .f16))
                let ctrlM = try act.allocate(QWTensorShape([m * ctrlStride], .f32))
                try step(hal) { enc in
                    enc.setComputePipelineState(pso)
                    wBuf.bind(enc, index: 0)
                    xm.bind(enc, index: 1)
                    yRef32.bind(enc, index: 3)
                    var nFlag = UInt32(totalN) | 0x4000_0000 | (UInt32(m) << 24)
                    var kU = UInt32(k)
                    enc.setBytes(&nFlag, length: 4, index: 4)
                    enc.setBytes(&kU, length: 4, index: 5)
                    ym16.bind(enc, index: 8)
                    aLogBuf.bind(enc, index: 9)
                    dtBiasBuf.bind(enc, index: 10)
                    ctrlM.bind(enc, index: 11)
                    ctrlM.bind(enc, index: 12)
                    enc.dispatchThreadgroups(MTLSize(width: (totalN + 15) / 16, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                let got16 = arena.read(ym16, as: UInt16.self, count: m * totalN).map { Float(Float16(bitPattern: $0)) }
                let gotCtrl = arena.read(ctrlM, as: Float.self, count: m * ctrlStride)
                for i in 0..<(m * totalN) {
                    XCTAssertEqual(got16[i], ref16[i], accuracy: 1e-3,
                                   "SHVQ\(bits)_G\(group) GDN y16 m=\(m) idx=\(i)")
                }
                for i in 0..<(m * ctrlStride) {
                    XCTAssertEqual(gotCtrl[i], refCtrl[i], accuracy: 1e-4,
                                   "SHVQ\(bits)_G\(group) GDN ctrl m=\(m) idx=\(i)")
                }
            }
        }
    }

    private func verifyLowGPRDecodeAndHead(hal: QWHal, bits: Int, group: Int) throws {
        let n = 35, k = 256, maxM = 8, slots = (n + 31) / 32
        let bank = try makeAQBank(bits: bits, group: group, n: n, k: k, seedInit: 0x4100)
        let arena = try QWArena(hal: hal, weights: bank.count + (1 << 20), activations: (4 << 20), kv: 0, gdnStates: 0)
        let wBuf = try arena.weightsRegion().allocate(QWTensorShape([(bank.count + 1) / 2], .f16))
        arena.copyIn(wBuf, from: bank)
        let act = arena.activationsRegion()
        let xBuf = try act.allocate(QWTensorShape([maxM * k], .f16))
        arena.write(xBuf, from: makeActivations(count: maxM * k, seedInit: UInt32(0x7700 + bits * 13 + group)))

        let yRef16 = try act.allocate(QWTensorShape([maxM * n], .f16))
        let yRef32 = try act.allocate(QWTensorShape([maxM * n], .f32))
        let hiRef = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let loRef = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let headName = try XCTUnwrap(QWGemmAQ.headArgmaxKernelName(bits: bits, group: group, isSHVQ: false))
        let headPSO = try hal.pipeline(headName)
        try step(hal) { enc in
            for r in 0..<maxM {
                let xr = xBuf.slice(byteOffset: r * k * 2, count: k, dtype: .f16)
                try QWGemmAQ.encodeDecodeT4(enc, hal: hal, blocks: wBuf, x: xr,
                                            y16: yRef16.slice(byteOffset: r * n * 2, count: n, dtype: .f16),
                                            n: n, k: k, bits: bits, group: group, rows: 1, isSHVQ: false)
                enc.setComputePipelineState(headPSO)
                wBuf.bind(enc, index: 0); xr.bind(enc, index: 1)
                yRef32.slice(byteOffset: r * n * 4, count: n, dtype: .f32).bind(enc, index: 3)
                var nU = UInt32(n) | 0x8000_0000, kU = UInt32(k)
                enc.setBytes(&nU, length: 4, index: 4); enc.setBytes(&kU, length: 4, index: 5)
                hiRef.slice(byteOffset: r * slots * 4, count: slots, dtype: .i32).bind(enc, index: 6)
                loRef.slice(byteOffset: r * slots * 4, count: slots, dtype: .i32).bind(enc, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: slots, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        }
        let ref16 = arena.read(yRef16, as: UInt16.self, count: maxM * n)
        let ref32 = arena.read(yRef32, as: Float.self, count: maxM * n)
        let refHi = arena.read(hiRef, as: UInt32.self, count: maxM * slots)
        let refLo = arena.read(loRef, as: UInt32.self, count: maxM * slots)

        for m in [2, 3, 4, 5, 6, 8] {
            let xm = xBuf.slice(byteOffset: 0, count: m * k, dtype: .f16)
            let ym16 = try act.allocate(QWTensorShape([m * n], .f16))
            try step(hal) { enc in
                try QWGemmAQ.encodeDecodeT4(enc, hal: hal, blocks: wBuf, x: xm, y16: ym16,
                                            n: n, k: k, bits: bits, group: group, rows: m, isSHVQ: false)
            }
            XCTAssertEqual(arena.read(ym16, as: UInt16.self, count: m * n), Array(ref16.prefix(m * n)),
                           "AQ\(bits)_G\(group) dx_h16_t4 m=\(m)")
        }
        for m in [2, 3, 4, 5, 8] {
            for skipY in [false, true] {
                let xm = xBuf.slice(byteOffset: 0, count: m * k, dtype: .f16)
                let ym32 = try act.allocate(QWTensorShape([skipY ? n : m * n], .f32))
                let hiM = try act.allocate(QWTensorShape([m * slots], .i32))
                let loM = try act.allocate(QWTensorShape([m * slots], .i32))
                try step(hal) { enc in
                    enc.setComputePipelineState(headPSO)
                    wBuf.bind(enc, index: 0); xm.bind(enc, index: 1); ym32.bind(enc, index: 3)
                    var nU = UInt32(n) | 0x8000_0000 | (UInt32(m) << 24) | (skipY ? 0x4000_0000 : 0)
                    var kU = UInt32(k)
                    enc.setBytes(&nU, length: 4, index: 4); enc.setBytes(&kU, length: 4, index: 5)
                    hiM.bind(enc, index: 6); loM.bind(enc, index: 7)
                    enc.dispatchThreadgroups(MTLSize(width: slots, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                XCTAssertEqual(arena.read(hiM, as: UInt32.self, count: m * slots), Array(refHi.prefix(m * slots)),
                               "AQ\(bits)_G\(group) head hi m=\(m) skipY=\(skipY)")
                XCTAssertEqual(arena.read(loM, as: UInt32.self, count: m * slots), Array(refLo.prefix(m * slots)),
                               "AQ\(bits)_G\(group) head lo m=\(m) skipY=\(skipY)")
                if !skipY {
                    XCTAssertEqual(arena.read(ym32, as: UInt32.self, count: m * n),
                                   ref32.prefix(m * n).map(\.bitPattern),
                                   "AQ\(bits)_G\(group) head logits bitPattern m=\(m)")
                }
            }
        }
    }

    private func verifyLowGPRGDNAndSiLUPair(hal: QWHal, bits: Int, group: Int) throws {
        let geom = hal.geometry
        let k = geom.hidden, vHeads = geom.gdnVHeads, ctrlStride = 2 * vHeads, maxM = 8
        let totalN = geom.gdnQKVChannels + geom.gdnZChannels + 2 * vHeads
        let gdnBank = try makeAQBank(bits: bits, group: group, n: totalN, k: k, seedInit: 0x5200)
        let inter = 37
        let mlpBank = try makeAQBank(bits: bits, group: group, n: 2 * inter, k: k, seedInit: 0x6300)
        let arena = try QWArena(hal: hal, weights: gdnBank.count + mlpBank.count + (2 << 20),
                                activations: (4 << 20), kv: 0, gdnStates: 0)
        let wGdn = try arena.weightsRegion().allocate(QWTensorShape([(gdnBank.count + 1) / 2], .f16))
        let wMlp = try arena.weightsRegion().allocate(QWTensorShape([(mlpBank.count + 1) / 2], .f16))
        arena.copyIn(wGdn, from: gdnBank); arena.copyIn(wMlp, from: mlpBank)
        let act = arena.activationsRegion()
        let xBuf = try act.allocate(QWTensorShape([maxM * k], .f16))
        arena.write(xBuf, from: makeActivations(count: maxM * k, seedInit: UInt32(0x8800 + bits * 17 + group)))
        let aLog = try act.allocate(QWTensorShape([vHeads], .f32))
        let dtBias = try act.allocate(QWTensorShape([vHeads], .f32))
        arena.write(aLog, from: (0..<vHeads).map { -1.5 + 0.25 * Float($0) })
        arena.write(dtBias, from: (0..<vHeads).map { 0.2 - 0.1 * Float($0) })

        let gdnPSO = try hal.pipeline(try XCTUnwrap(QWGemmAQ.gdnInProjDecodeKernelName(bits: bits, group: group, isSHVQ: false)))
        let yRef16 = try act.allocate(QWTensorShape([maxM * totalN], .f16))
        let yRef32 = try act.allocate(QWTensorShape([totalN], .f32))
        let ctrlRef = try act.allocate(QWTensorShape([maxM * ctrlStride], .f32))
        try step(hal) { enc in
            enc.setComputePipelineState(gdnPSO)
            wGdn.bind(enc, index: 0); yRef32.bind(enc, index: 3); aLog.bind(enc, index: 9); dtBias.bind(enc, index: 10)
            var nU = UInt32(totalN) | 0x4000_0000, kU = UInt32(k)
            enc.setBytes(&nU, length: 4, index: 4); enc.setBytes(&kU, length: 4, index: 5)
            for r in 0..<maxM {
                xBuf.slice(byteOffset: r * k * 2, count: k, dtype: .f16).bind(enc, index: 1)
                yRef16.slice(byteOffset: r * totalN * 2, count: totalN, dtype: .f16).bind(enc, index: 8)
                ctrlRef.slice(byteOffset: r * ctrlStride * 4, count: vHeads, dtype: .f32).bind(enc, index: 11)
                ctrlRef.slice(byteOffset: (r * ctrlStride + vHeads) * 4, count: vHeads, dtype: .f32).bind(enc, index: 12)
                enc.dispatchThreadgroups(MTLSize(width: (totalN + 15) / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }
        let gdnRef16 = arena.read(yRef16, as: UInt16.self, count: maxM * totalN)
        let gdnRefCtrl = arena.read(ctrlRef, as: Float.self, count: maxM * ctrlStride)
        for m in [2, 3, 4, 5, 6, 8] {
            let ym16 = try act.allocate(QWTensorShape([m * totalN], .f16))
            let ctrlM = try act.allocate(QWTensorShape([m * ctrlStride], .f32))
            try step(hal) { enc in
                enc.setComputePipelineState(gdnPSO)
                wGdn.bind(enc, index: 0); xBuf.slice(byteOffset: 0, count: m * k, dtype: .f16).bind(enc, index: 1)
                yRef32.bind(enc, index: 3); ym16.bind(enc, index: 8)
                aLog.bind(enc, index: 9); dtBias.bind(enc, index: 10); ctrlM.bind(enc, index: 11); ctrlM.bind(enc, index: 12)
                var nU = UInt32(totalN) | 0x4000_0000 | (UInt32(m) << 24), kU = UInt32(k)
                enc.setBytes(&nU, length: 4, index: 4); enc.setBytes(&kU, length: 4, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (totalN + 15) / 16, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            XCTAssertEqual(arena.read(ym16, as: UInt16.self, count: m * totalN), Array(gdnRef16.prefix(m * totalN)),
                           "AQ\(bits)_G\(group) GDN y16 m=\(m)")
            XCTAssertEqual(arena.read(ctrlM, as: Float.self, count: m * ctrlStride), Array(gdnRefCtrl.prefix(m * ctrlStride)),
                           "AQ\(bits)_G\(group) GDN ctrl m=\(m)")
        }

        let mlpPSO = try hal.pipeline(try XCTUnwrap(QWGemmAQ.siluPairKernelName(bits: bits, group: group, isSHVQ: false)))
        for fuseFwht in [false, true] {
            let hRef = try act.allocate(QWTensorShape([maxM * inter], .f16))
            let baseFlag: UInt32 = 0x4000_0000 | (fuseFwht ? 0x8000_0000 : 0)
            try step(hal) { enc in
                enc.setComputePipelineState(mlpPSO)
                wMlp.bind(enc, index: 0)
                var nU = UInt32(2 * inter) | baseFlag, kU = UInt32(k)
                enc.setBytes(&nU, length: 4, index: 4); enc.setBytes(&kU, length: 4, index: 5)
                for r in 0..<maxM {
                    xBuf.slice(byteOffset: r * k * 2, count: k, dtype: .f16).bind(enc, index: 1)
                    hRef.slice(byteOffset: r * inter * 2, count: inter, dtype: .f16).bind(enc, index: 8)
                    enc.dispatchThreadgroups(MTLSize(width: (inter + 31) / 32, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
            }
            let mlpRef = arena.read(hRef, as: UInt16.self, count: maxM * inter)
            for m in [2, 3, 4, 5, 6, 8] {
                let hm = try act.allocate(QWTensorShape([m * inter], .f16))
                try step(hal) { enc in
                    enc.setComputePipelineState(mlpPSO)
                    wMlp.bind(enc, index: 0); xBuf.slice(byteOffset: 0, count: m * k, dtype: .f16).bind(enc, index: 1)
                    hm.bind(enc, index: 8)
                    var nU = UInt32(2 * inter) | baseFlag | (UInt32(m) << 24), kU = UInt32(k)
                    enc.setBytes(&nU, length: 4, index: 4); enc.setBytes(&kU, length: 4, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (inter + 31) / 32, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                XCTAssertEqual(arena.read(hm, as: UInt16.self, count: m * inter), Array(mlpRef.prefix(m * inter)),
                               "AQ\(bits)_G\(group) silu_pair m=\(m) fwht=\(fuseFwht)")
            }
        }
    }

    private func verifyF32V4ArgmaxM8Parity(hal: QWHal, bits: Int, group: Int) throws {
        let n = 35, k = 256, maxM = 8, slots = QWGemm.blockArgmaxSlots(n)
        let bank = try makeAQBank(bits: bits, group: group, n: n, k: k, seedInit: 0x5500)
        let arena = try QWArena(hal: hal, weights: bank.count + (1 << 20), activations: (4 << 20), kv: 0, gdnStates: 0)
        let wBuf = try arena.weightsRegion().allocate(QWTensorShape([(bank.count + 1) / 2], .f16))
        arena.copyIn(wBuf, from: bank)
        guard let view = QWWeightView(blocks: wBuf, n: n, k: k, bits: bits, groupSize: group,
                                      isRotated: false, isIncumbentContainer: false) else {
            return XCTFail("invalid AQ\(bits)_G\(group) view")
        }
        let act = arena.activationsRegion()
        let xBuf = try act.allocate(QWTensorShape([maxM * k], .f32))
        let xVals = makeActivations(count: maxM * k, seedInit: UInt32(0x9900 + bits * 29 + group)).map(Float.init)
        arena.write(xBuf, from: xVals)
        let yRef = try act.allocate(QWTensorShape([maxM * n], .f32))
        let hiRef = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let loRef = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let tokRef = try act.allocate(QWTensorShape([maxM], .i32))
        try step(hal) { enc in
            for r in 0..<maxM {
                let hiR = hiRef.slice(byteOffset: r * slots * 4, count: slots, dtype: .i32)
                let loR = loRef.slice(byteOffset: r * slots * 4, count: slots, dtype: .i32)
                try QWGemm.encodeHQ4F32V4Argmax(
                    enc, hal: hal, weight: view,
                    x: xBuf.slice(byteOffset: r * k * 4, count: k, dtype: .f32),
                    y: yRef.slice(byteOffset: r * n * 4, count: n, dtype: .f32),
                    keysHi: hiR, keysLo: loR, rows: 1, writeLogits: true
                )
                enc.memoryBarrier(scope: .buffers)
                try QWGemm.encodeArgmaxFin(
                    enc, hal: hal, keysHi: hiR, keysLo: loR,
                    token: tokRef.slice(byteOffset: r * 4, count: 1, dtype: .i32), slots: slots, rows: 1
                )
            }
        }
        let refY = arena.read(yRef, as: Float.self, count: maxM * n)
        let refTok = arena.read(tokRef, as: UInt32.self, count: maxM)
        for m in [3, 4, 5, 7, 8] {
            for writeLogits in [true, false] {
                let ym = try act.allocate(QWTensorShape([writeLogits ? m * n : n], .f32))
                let hiM = try act.allocate(QWTensorShape([m * slots], .i32))
                let loM = try act.allocate(QWTensorShape([m * slots], .i32))
                let tokM = try act.allocate(QWTensorShape([m], .i32))
                try step(hal) { enc in
                    try QWGemm.encodeHQ4F32V4Argmax(
                        enc, hal: hal, weight: view,
                        x: xBuf.slice(byteOffset: 0, count: m * k, dtype: .f32),
                        y: ym, keysHi: hiM, keysLo: loM, rows: m, writeLogits: writeLogits
                    )
                    enc.memoryBarrier(scope: .buffers)
                    try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: hiM, keysLo: loM, token: tokM, slots: slots, rows: m)
                }
                XCTAssertEqual(arena.read(tokM, as: UInt32.self, count: m), Array(refTok.prefix(m)),
                               "AQ\(bits)_G\(group) f32_v4_am tok m=\(m) writeLogits=\(writeLogits)")
                if writeLogits {
                    let gotY = arena.read(ym, as: Float.self, count: m * n)
                    for i in 0..<(m * n) {
                        XCTAssertEqual(gotY[i], refY[i], accuracy: 1e-4,
                                       "AQ\(bits)_G\(group) f32_v4_am y m=\(m) idx=\(i)")
                    }
                }
            }
        }
        try verifyF32V4Bucket4Parity(hal: hal, bits: bits, group: group)
    }

    private func verifyF32V4Bucket4Parity(hal: QWHal, bits: Int, group: Int) throws {
        let name = try XCTUnwrap(QWGemmAQ.f32V4KernelName(bits: bits, group: group, isSHVQ: false))
        let pso1 = try hal.pipeline(name, aqSingleRow: true, aqRowBucket: 0)
        let pso4 = try hal.pipeline(name, aqSingleRow: false, aqRowBucket: 4)
        for (k, epi) in [(256, UInt32(0)), (512, UInt32(0)), (256, UInt32(3))] {
            let n = 51, maxM = 4
            let bank = try makeAQBank(bits: bits, group: group, n: n, k: k, seedInit: UInt32(0x6100 + k + Int(epi)))
            let arena = try QWArena(hal: hal, weights: bank.count + (1 << 20), activations: (4 << 20), kv: 0, gdnStates: 0)
            let wBuf = try arena.weightsRegion().allocate(QWTensorShape([(bank.count + 1) / 2], .f16))
            arena.copyIn(wBuf, from: bank)
            let act = arena.activationsRegion()
            let xBuf = try act.allocate(QWTensorShape([maxM * k], .f32))
            arena.write(xBuf, from: makeActivations(count: maxM * k, seedInit: UInt32(0x7100 + bits * 19 + k)).map(Float.init))
            let yRef = try act.allocate(QWTensorShape([maxM * n], .f32))
            let rowsPerTG = (epi == 3 || (k / 32) % 32 == 16) ? 32 : 16
            let tgW = (n + rowsPerTG - 1) / rowsPerTG
            try step(hal) { enc in
                enc.setComputePipelineState(pso1)
                for r in 0..<maxM {
                    wBuf.bind(enc, index: 0)
                    xBuf.slice(byteOffset: r * k * 4, count: k, dtype: .f32).bind(enc, index: 1)
                    yRef.slice(byteOffset: r * n * 4, count: n, dtype: .f32).bind(enc, index: 2)
                    enc.setUInt32s(n, k, Int(epi), startIndex: 3)
                    enc.setPod(Float(1.0), index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: tgW, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
            }
            let refY = arena.read(yRef, as: Float.self, count: maxM * n)
            for m in [3, 4] {
                let ym = try act.allocate(QWTensorShape([m * n], .f32))
                try step(hal) { enc in
                    enc.setComputePipelineState(pso4)
                    wBuf.bind(enc, index: 0)
                    xBuf.slice(byteOffset: 0, count: m * k, dtype: .f32).bind(enc, index: 1)
                    ym.bind(enc, index: 2)
                    enc.setUInt32s(n, k, Int(epi) | (m << 8), startIndex: 3)
                    enc.setPod(Float(1.0), index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: tgW, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                let gotY = arena.read(ym, as: Float.self, count: m * n)
                for i in 0..<(m * n) {
                    XCTAssertEqual(gotY[i], refY[i], accuracy: 1e-4,
                                   "AQ\(bits)_G\(group) f32_v4#b4 k=\(k) epi=\(epi) m=\(m) idx=\(i)")
                }
            }
        }
    }

    func testAQH16NativeHiGPRParityAcrossBitWidthsAndKernels() throws {
        let hal = try Self.makeHal()
        let specs: [(bits: Int, group: Int)] = [(2, 32), (3, 64), (4, 64), (6, 64), (8, 32), (8, 64)]
        for (bits, group) in specs {
            try verifyLowGPRDecodeAndHead(hal: hal, bits: bits, group: group)
            try verifyLowGPRGDNAndSiLUPair(hal: hal, bits: bits, group: group)
            try verifyF32V4ArgmaxM8Parity(hal: hal, bits: bits, group: group)
        }
    }

    func testAQH16LowGPRParityAcrossBitWidthsAndKernels() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                          && MTLCreateSystemDefaultDevice() != nil,
                          "Requires bare-metal Apple Silicon GPU")
        let prior = getenv("QW_SIMULATE_GPU_FAMILY").map { String(cString: $0) }
        setenv("QW_SIMULATE_GPU_FAMILY", "apple9", 1)
        defer {
            if let prior { setenv("QW_SIMULATE_GPU_FAMILY", prior, 1) } else { unsetenv("QW_SIMULATE_GPU_FAMILY") }
        }
        let hal = try QWHal(geometry: try Self.makeHybridGeometry())
        XCTAssertEqual(hal.caps.registerBudgetTier, .gpr96Pro)
        let specs: [(bits: Int, group: Int)] = [(2, 32), (3, 64), (4, 64), (6, 64), (8, 32), (8, 64)]
        for (bits, group) in specs {
            try verifyLowGPRDecodeAndHead(hal: hal, bits: bits, group: group)
            try verifyLowGPRGDNAndSiLUPair(hal: hal, bits: bits, group: group)
            try verifyF32V4ArgmaxM8Parity(hal: hal, bits: bits, group: group)
        }
    }
}
