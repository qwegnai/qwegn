// QWIHCTests.swift — Metal-vs-FP32 parity tests for 8-row Sinkhorn-free iHC and hc_head.
import Metal
import XCTest
@testable import QWAlloc
@testable import QWCore
@testable import QWHAL
@testable import QWEngine

final class QWIHCTests: XCTestCase {
    private static func ihcGeometry(hidden: Int = 128) throws -> QWModelGeometry {
        let cfg: [String: Any] = [
            "model_type": "hy_v4_flash",
            "bos_token_id": 120000, "eos_token_id": 120025, "pad_token_id": 120002,
            "vocab_size": 512, "hidden_size": hidden, "intermediate_size": hidden * 2,
            "num_hidden_layers": 2,
            "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "num_attention_heads": 4, "num_key_value_heads": 4, "swa_num_attention_heads": 4,
            "head_dim": 64, "qk_nope_head_dim": 48, "qk_rope_head_dim": 16, "v_head_dim": 64,
            "kv_lora_rank": 64, "q_lora_rank": 64, "sliding_window": 128,
            "rms_norm_eps": 1e-5, "max_position_embeddings": 1024,
            "gated_mla": true, "learnable_sink": true, "sandwich_norm": true,
            "use_mla": true, "use_dsa": true,
            "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2,
            "moe_intermediate_size": 64, "routed_expert_hidden_size": 64,
            "enable_ihc": true, "hc_mult": 4, "hc_eps": 1e-6, "hc_magnitude": 2.0,
            "rope_parameters": [
                "deepseek_sparse_attention": ["rope_theta": 10000000, "rope_type": "default"],
                "sliding_attention": ["rope_theta": 10000, "rope_type": "default"],
            ],
        ]
        let desc = try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: cfg))
        return QWModelGeometry(descriptor: desc)
    }

    private func makeBuf(_ device: any MTLDevice, _ vals: [Float], f16: Bool = false) throws -> any MTLBuffer {
        let len = max(16, vals.count * (f16 ? 2 : 4))
        let buf = try XCTUnwrap(device.makeBuffer(length: len, options: .storageModeShared))
        if f16 {
            let p = buf.contents().bindMemory(to: Float16.self, capacity: vals.count)
            for i in 0..<vals.count { p[i] = Float16(vals[i]) }
        } else {
            let p = buf.contents().bindMemory(to: Float.self, capacity: vals.count)
            for i in 0..<vals.count { p[i] = vals[i] }
        }
        return buf
    }

    private func refIHC(
        streams: [Float], w: [Float], b: [Float], gamma: [Float],
        rows: Int, hidden: Int, c: Int, eps: Float, hcEps: Float, postScale: Float
    ) -> (ctrl: [Float], outNorm: [Float]) {
        let width = c * hidden
        var ctrl = [Float](repeating: 0, count: rows * (c + c * c))
        var outNorm = [Float](repeating: 0, count: rows * hidden)
        for t in 0..<rows {
            var ss: Float = 0
            for k in 0..<width { let v = streams[t * width + k]; ss += v * v }
            let rstd = 1.0 / (ss / Float(width) + eps).squareRoot()
            var pre = [Float](repeating: 0, count: c)
            for i in 0..<c {
                var dPre: Float = 0, dPost: Float = 0
                for k in 0..<width {
                    let v = streams[t * width + k]
                    dPre += v * w[i * width + k]
                    dPost += v * w[(c + i) * width + k]
                }
                pre[i] = 1.0 / (1.0 + exp(-(dPre * rstd + b[i]))) + hcEps
                ctrl[t * (c + c * c) + i] = postScale / (1.0 + exp(-(dPost * rstd + b[c + i]))) + hcEps
            }
            for i in 0..<c { ctrl[t * (c + c * c) + c + i * c + i] = 1.0 }
            var bss: Float = 0
            var br = [Float](repeating: 0, count: hidden)
            for h in 0..<hidden {
                var s: Float = 0
                for i in 0..<c { s += pre[i] * streams[t * width + i * hidden + h] }
                br[h] = s; bss += s * s
            }
            let rstdB = 1.0 / (bss / Float(hidden) + eps).squareRoot()
            for h in 0..<hidden { outNorm[t * hidden + h] = br[h] * rstdB * (1.0 + gamma[h]) }
        }
        return (ctrl, outNorm)
    }

    private func assertClose(_ got: [Float], _ ref: [Float], tol: Float, _ msg: String) {
        XCTAssertEqual(got.count, ref.count, msg)
        var maxErr: Float = 0
        for i in 0..<got.count { maxErr = max(maxErr, abs(got[i] - ref[i])) }
        XCTAssertLessThan(maxErr, tol, "\(msg): maxErr=\(maxErr) >= \(tol)")
    }

    func testIHC8RowFusedSplitMultiRowAndExitHeadParity() throws {
        let hidden = 128, c = 4, width = c * hidden, rows = 16
        let geo = try Self.ihcGeometry(hidden: hidden)
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        XCTAssertEqual(geo.mhcConfig?.fixedIdentity, true)
        XCTAssertEqual(geo.mhcConfig?.iterations, 0)
        XCTAssertEqual(geo.mhcConfig?.additiveEps, false)

        let eps: Float = 1e-5, hcEps: Float = 1e-6, preScale: Float = 1.0, postScale: Float = 2.0
        var sVals = [Float](repeating: 0, count: rows * width)
        var wVals = [Float](repeating: 0, count: 2 * c * width)
        var bVals = [Float](repeating: 0, count: 2 * c)
        var gVals = [Float](repeating: 0, count: hidden)
        for i in 0..<sVals.count { sVals[i] = sin(Float(i + 1) * 0.031) * 0.7 }
        for i in 0..<wVals.count { wVals[i] = cos(Float(i + 3) * 0.017) * 0.08 }
        for i in 0..<bVals.count { bVals[i] = sin(Float(i + 1) * 0.4) * 0.25 }
        for i in 0..<gVals.count { gVals[i] = cos(Float(i) * 0.11) * 0.1 }

        let ref = refIHC(streams: sVals, w: wVals, b: bVals, gamma: gVals,
                         rows: rows, hidden: hidden, c: c, eps: eps, hcEps: hcEps, postScale: postScale)

        let sBuf = try makeBuf(hal.device, sVals)
        let wBuf = try makeBuf(hal.device, wVals) // strictly 8 rows — catches any OOB read!
        let bBuf = try makeBuf(hal.device, bVals) // strictly 8 elements
        let gBuf = try makeBuf(hal.device, gVals, f16: true)
        let outBuf = try makeBuf(hal.device, [Float](repeating: 0, count: rows * hidden), f16: true)
        let ctrlBuf = try makeBuf(hal.device, [Float](repeating: -9, count: rows * 20))
        var uH = UInt32(hidden), uE = eps, uP = preScale, uI: UInt32 = 0, uR = UInt32(rows)

        // 1. Fused single-row kernel (rows = 16).
        let pFused = try hal.pipeline("qwg_mhc_router_norm_f16")
        do {
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pFused)
            enc.setBuffer(sBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: 0, index: 1)
            enc.setBuffer(bBuf, offset: 0, index: 2); enc.setBuffer(gBuf, offset: 0, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBuffer(ctrlBuf, offset: 0, index: 5)
            enc.setBytes(&uH, length: 4, index: 6); enc.setBytes(&uE, length: 4, index: 7)
            enc.setBytes(&uP, length: 4, index: 8); enc.setBytes(&uI, length: 4, index: 9)
            enc.setBuffer(outBuf, offset: 0, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed, "\(cb.error?.localizedDescription ?? "")")
        }
        let gotCtrlFused = Array(UnsafeBufferPointer(start: ctrlBuf.contents().bindMemory(to: Float.self, capacity: rows * 20), count: rows * 20))
        let outPtr = outBuf.contents().bindMemory(to: Float16.self, capacity: rows * hidden)
        let gotOutFused = (0..<(rows * hidden)).map { Float(outPtr[$0]) }
        assertClose(gotCtrlFused, ref.ctrl, tol: 1e-4, "fused ctrl")
        assertClose(gotOutFused, ref.outNorm, tol: 2e-3, "fused outNorm(f16)")

        // 2. Split router partial + finalize (rows = 16).
        let split = try XCTUnwrap(QWMHCSplitRouter(hal: hal, geometry: geo))
        let parts = (hidden + 63) / 64
        memset(ctrlBuf.contents(), 0xAA, rows * 20 * 4)
        do {
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(split.partial)
            enc.setBuffer(sBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: 0, index: 1)
            enc.setBuffer(ctrlBuf, offset: 0, index: 2); enc.setBuffer(outBuf, offset: 0, index: 3)
            enc.setBuffer(split.partials, offset: 0, index: 4)
            enc.setBytes(&uH, length: 4, index: 5); enc.setBytes(&uI, length: 4, index: 6)
            enc.setBuffer(gBuf, offset: 0, index: 7); enc.setBytes(&uE, length: 4, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: parts, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(split.finalize)
            enc.setBuffer(sBuf, offset: 0, index: 0); enc.setBuffer(split.partials, offset: 0, index: 1)
            enc.setBuffer(bBuf, offset: 0, index: 2); enc.setBuffer(gBuf, offset: 0, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBuffer(ctrlBuf, offset: 0, index: 5)
            enc.setBytes(&uH, length: 4, index: 6); enc.setBytes(&uE, length: 4, index: 7)
            enc.setBytes(&uP, length: 4, index: 8); enc.setBytes(&uI, length: 4, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: (hidden + 255) / 256, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed, "\(cb.error?.localizedDescription ?? "")")
        }
        let gotCtrlSplit = Array(UnsafeBufferPointer(start: ctrlBuf.contents().bindMemory(to: Float.self, capacity: rows * 20), count: rows * 20))
        let gotOutSplit = (0..<(rows * hidden)).map { Float(outPtr[$0]) }
        assertClose(gotCtrlSplit, ref.ctrl, tol: 1e-4, "split ctrl")
        assertClose(gotOutSplit, ref.outNorm, tol: 2e-3, "split outNorm(f16)")

        // 3. Multi-row prefill kernel (qwg_mhc_rows4_vec4, rows = 16).
        let pRows = try hal.pipeline("qwg_mhc_router_norm_rows_f16")
        memset(ctrlBuf.contents(), 0xAA, rows * 20 * 4)
        do {
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pRows)
            enc.setBuffer(sBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: 0, index: 1)
            enc.setBuffer(bBuf, offset: 0, index: 2); enc.setBuffer(gBuf, offset: 0, index: 3)
            enc.setBuffer(outBuf, offset: 0, index: 4); enc.setBuffer(ctrlBuf, offset: 0, index: 5)
            enc.setBytes(&uH, length: 4, index: 6); enc.setBytes(&uE, length: 4, index: 7)
            enc.setBytes(&uP, length: 4, index: 8); enc.setBytes(&uI, length: 4, index: 9)
            enc.setBuffer(outBuf, offset: 0, index: 10); enc.setBytes(&uR, length: 4, index: 11)
            enc.setBuffer(gBuf, offset: 0, index: 12); enc.setBytes(&uE, length: 4, index: 13)
            enc.dispatchThreadgroups(MTLSize(width: (rows + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed, "\(cb.error?.localizedDescription ?? "")")
        }
        let gotCtrlRows = Array(UnsafeBufferPointer(start: ctrlBuf.contents().bindMemory(to: Float.self, capacity: rows * 20), count: rows * 20))
        let gotOutRows = (0..<(rows * hidden)).map { Float(outPtr[$0]) }
        assertClose(gotCtrlRows, ref.ctrl, tol: 1e-4, "rows4 ctrl")
        assertClose(gotOutRows, ref.outNorm, tol: 2e-3, "rows4 outNorm(f16)")

        // 4. Exit head (hc_head) with additiveEps == false.
        let pExit = try hal.pipeline("qwg_mhc_exit_head_f16")
        let hw = Array(wVals.prefix(c * width))
        let hb = Array(bVals.prefix(c))
        let hwBuf = try makeBuf(hal.device, hw), hbBuf = try makeBuf(hal.device, hb)
        let exitOut = try makeBuf(hal.device, [Float](repeating: 0, count: rows * hidden), f16: true)
        let exitOut32 = try makeBuf(hal.device, [Float](repeating: 0, count: rows * hidden))
        var flags: UInt32 = 3 // applyNorm + writeRot32
        do {
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pExit)
            enc.setBuffer(sBuf, offset: 0, index: 0); enc.setBuffer(hwBuf, offset: 0, index: 1)
            enc.setBuffer(hbBuf, offset: 0, index: 2); enc.setBuffer(gBuf, offset: 0, index: 3)
            enc.setBuffer(exitOut, offset: 0, index: 4); enc.setBuffer(exitOut32, offset: 0, index: 5)
            enc.setBytes(&uH, length: 4, index: 6); enc.setBytes(&uE, length: 4, index: 7)
            enc.setBytes(&uP, length: 4, index: 8); enc.setBytes(&flags, length: 4, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed, "\(cb.error?.localizedDescription ?? "")")
        }
        let gotExit32 = Array(UnsafeBufferPointer(start: exitOut32.contents().bindMemory(to: Float.self, capacity: rows * hidden), count: rows * hidden))
        assertClose(gotExit32, ref.outNorm, tol: 1e-4, "exit head f32")
    }
}
