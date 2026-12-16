// QWDSpinePhaseE1Tests.swift — Synthetic GPU & config parity tests for DSpine
// Phase E1 (FC_HEAD_ROTATED mode 6, HQ8/AQ8/AQ4/BF16 head scoring, k=2 dynamic
// conv Step-0 homotopy, streamedProposalBytes, and backend-aware discovery).
import Foundation
import Metal
import XCTest
@testable import QWMTP
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWQuant

final class QWDSpinePhaseE1Tests: XCTestCase {
    private static func bf16Bits(_ value: Float) -> UInt16 {
        UInt16(truncatingIfNeeded: (value.bitPattern &+ 0x8000) >> 16)
    }

    private static func bf16ToF32(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    private static func cpuFWHT32(_ block: [Float]) -> [Float] {
        precondition(block.count == 32)
        var s = block
        var h = 1
        while h < 32 {
            var next = s
            for base in stride(from: 0, to: 32, by: 2 * h) {
                for j in 0..<h {
                    let u = s[base + j]
                    let v = s[base + h + j]
                    next[base + j] = u + v
                    next[base + h + j] = u - v
                }
            }
            s = next
            h <<= 1
        }
        let invSqrt32: Float = 0.17677669529663689
        var out = [Float](repeating: 0, count: 32)
        for i in 0..<32 { out[i] = s[i] * invSqrt32 }
        return out
    }

    private static func rotateRowsFWHT32(_ src: [Float], hidden: Int) -> [Float] {
        let rows = src.count / hidden
        var out = [Float](repeating: 0, count: src.count)
        for r in 0..<rows {
            for blk in 0..<(hidden / 32) {
                let off = r * hidden + blk * 32
                let rot = cpuFWHT32(Array(src[off..<(off + 32)]))
                for i in 0..<32 { out[off + i] = rot[i] }
            }
        }
        return out
    }

    private func sharedBuffer<T>(_ dev: any MTLDevice, _ values: [T]) throws -> any MTLBuffer {
        let bytes = max(16, values.count * MemoryLayout<T>.stride)
        let buf = try XCTUnwrap(dev.makeBuffer(length: bytes, options: .storageModeShared))
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, raw.count > 0 {
                    dst.copyMemory(from: base, byteCount: raw.count)
                }
            }
        }
        return buf
    }

    private func sharedDataBuffer(_ dev: any MTLDevice, _ data: Data) throws -> any MTLBuffer {
        let buf = try XCTUnwrap(dev.makeBuffer(length: max(16, data.count), options: .storageModeShared))
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, raw.count > 0 {
                    dst.copyMemory(from: base, byteCount: raw.count)
                }
            }
        }
        return buf
    }

    private func zeroBuffer(_ dev: any MTLDevice, byteCount: Int) throws -> any MTLBuffer {
        let buf = try XCTUnwrap(dev.makeBuffer(length: max(16, byteCount), options: .storageModeShared))
        memset(buf.contents(), 0, buf.length)
        return buf
    }

    private static func packAQMatrix(
        rows: Int,
        cols: Int,
        bits: Int,
        group: Int,
        rotated: Bool,
        src: [Float]
    ) -> (packed: Data, dequantDomain: [Float], dequantOrig: [Float]) {
        let targetDomain = rotated ? rotateRowsFWHT32(src, hidden: cols) : src
        let qMax = Float((1 << bits) - 1)
        var packed = Data()
        var deqDomain = [Float](repeating: 0, count: rows * cols)
        for r in 0..<rows {
            for g in 0..<(cols / group) {
                let off = r * cols + g * group
                let slice = Array(targetDomain[off..<(off + group)])
                let mn = slice.min() ?? 0
                let mx = slice.max() ?? 0
                let scaleF16 = Float16((mx - mn) / max(1.0, qMax))
                let biasF16 = Float16(mn)
                let sc = Float(scaleF16)
                let bi = Float(biasF16)
                var codes = [UInt32](repeating: 0, count: group)
                for i in 0..<group {
                    let q: Float = sc > 0 ? ((slice[i] - bi) / sc).rounded() : 0
                    let clamped = UInt32(max(0, min(qMax, q)))
                    codes[i] = clamped
                    deqDomain[off + i] = Float(clamped) * sc + bi
                }
                packed.append(QWAQBlock.packRoundedHeader(
                    bits: bits, group: group, values: codes, scale: sc, bias: bi
                ))
            }
        }
        let deqOrig = rotated ? rotateRowsFWHT32(deqDomain, hidden: cols) : deqDomain
        return (packed, deqDomain, deqOrig)
    }

    private static func writeSafeTensorsFile(
        to url: URL,
        tensors: [(name: String, shape: [Int], data: [UInt16])]
    ) throws {
        var header: [String: Any] = [:]
        var body = Data()
        for t in tensors {
            let start = body.count
            let byteCount = t.data.count * 2
            t.data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                body.append(contentsOf: raw)
            }
            header[t.name] = [
                "dtype": "BF16",
                "shape": t.shape,
                "data_offsets": [start, start + byteCount],
            ]
        }
        var headerBytes = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while (8 + headerBytes.count) % 8 != 0 { headerBytes.append(0x20) }
        var out = Data()
        var hdrLen = UInt64(headerBytes.count).littleEndian
        withUnsafeBytes(of: &hdrLen) { (raw: UnsafeRawBufferPointer) in
            out.append(contentsOf: raw)
        }
        out.append(headerBytes)
        out.append(body)
        try out.write(to: url)
    }

    private static func makeSyntheticTarget(vocab: Int, hidden: Int, numLayers: Int = 4) throws -> QWModelDescriptor {
        let cfg: [String: Any] = [
            "model_type": "qwen3",
            "hidden_size": hidden,
            "vocab_size": vocab,
            "intermediate_size": hidden * 2,
            "num_hidden_layers": numLayers,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "eos_token_id": 2,
        ]
        return try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfg))
    }

    private static func computeReferenceRMSNorm(
        states: [Float],
        gammaF32: [Float],
        rows: Int,
        hidden: Int,
        eps: Float
    ) -> (normF32: [Float], normF16: [Float], rotF16: [Float]) {
        var normF32 = [Float](repeating: 0, count: rows * hidden)
        var normF16 = [Float](repeating: 0, count: rows * hidden)
        for row in 0..<rows {
            var ms: Float = 0
            for h in 0..<hidden {
                let v = states[row * hidden + h]
                ms += v * v
            }
            let rstd = 1.0 / sqrt(ms / Float(hidden) + eps)
            for h in 0..<hidden {
                let f = states[row * hidden + h] * rstd * gammaF32[h]
                normF32[row * hidden + h] = f
                normF16[row * hidden + h] = Float(Float16(f))
            }
        }
        let rotF32 = rotateRowsFWHT32(normF32, hidden: hidden)
        var rotF16 = [Float](repeating: 0, count: rows * hidden)
        for i in 0..<rotF32.count { rotF16[i] = Float(Float16(rotF32[i])) }
        return (normF32, normF16, rotF16)
    }

    func testDSpineRefineScoresHQ8AndAQ8MatchesF32Reference() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Metal DSpine refine test requires bare-metal Apple Silicon GPU"
        )
        let target = try Self.makeSyntheticTarget(vocab: 48, hidden: 128)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: target), weightBasis: .rotated)
        let dev = hal.device
        let psoNorm = try hal.pipeline("qwg_dflash_rmsnorm", fcDrafterRotated: false, fcHeadRotated: true)
        let psoScores = try hal.pipeline("qwg_dspine_refine_scores")

        let H = 128, V = 48, D = 2, topK = 16, eps: Float = 1e-6
        var states = [Float](repeating: 0, count: D * 16 * H)
        for i in 0..<states.count { states[i] = Float(((i * 17 + 5) % 31) - 15) * 0.08 }
        var gammaF32 = [Float](repeating: 0, count: H)
        var gammaF16 = [UInt16](repeating: 0, count: H)
        for i in 0..<H {
            let g = Float(0.75) + Float(i % 9) * Float(0.05)
            gammaF16[i] = Float16(g).bitPattern
            gammaF32[i] = Float(Float16(bitPattern: gammaF16[i]))
        }
        var cands = [Int32](repeating: 0, count: D * 16)
        for d in 0..<D {
            for k in 0..<topK { cands[d * 16 + k] = Int32((d * 19 + k * 3 + 1) % V) }
        }
        var rawW = [Float](repeating: 0, count: V * H)
        for i in 0..<rawW.count { rawW[i] = Float(((i * 13 + 7) % 29) - 14) * 0.04 }
        let refNorm = Self.computeReferenceRMSNorm(
            states: states, gammaF32: gammaF32, rows: D * 16, hidden: H, eps: eps
        )

        let xBuf = try sharedBuffer(dev, states)
        let gBuf = try sharedBuffer(dev, gammaF16)
        let yNormBuf = try zeroBuffer(dev, byteCount: D * 16 * H * 2)
        let yRotBuf = try zeroBuffer(dev, byteCount: D * 16 * H * 2)
        let tinyY32Buf = try zeroBuffer(dev, byteCount: H * 4)
        let candsBuf = try sharedBuffer(dev, cands)

        let hq8 = Self.packAQMatrix(rows: V, cols: H, bits: 8, group: 32, rotated: true, src: rawW)
        let aq8 = Self.packAQMatrix(rows: V, cols: H, bits: 8, group: 32, rotated: false, src: rawW)
        let aq4g64 = Self.packAQMatrix(rows: V, cols: H, bits: 4, group: 64, rotated: false, src: rawW)
        var bf16BitsArr = [UInt16](repeating: 0, count: V * H)
        var bf16Deq = [Float](repeating: 0, count: V * H)
        for i in 0..<rawW.count {
            let b = Self.bf16Bits(rawW[i])
            bf16BitsArr[i] = b
            bf16Deq[i] = Self.bf16ToF32(b)
        }
        let cases: [(label: String, wBuf: any MTLBuffer, useRotAct: Bool, mode: UInt32, domW: [Float], origW: [Float])] = [
            ("HQ8_G32", try sharedDataBuffer(dev, hq8.packed), true, 0x4000_0000 | 8 | (32 << 8), hq8.dequantDomain, hq8.dequantOrig),
            ("AQ8_G32", try sharedDataBuffer(dev, aq8.packed), false, 0x4000_0000 | 8 | (32 << 8), aq8.dequantDomain, aq8.dequantOrig),
            ("AQ4_G64", try sharedDataBuffer(dev, aq4g64.packed), false, 0x4000_0000 | 4 | (64 << 8), aq4g64.dequantDomain, aq4g64.dequantOrig),
            ("BF16", try sharedBuffer(dev, bf16BitsArr), false, 3, bf16Deq, bf16Deq),
        ]
        for tc in cases {
            try assertRefineScoresCase(
                hal: hal, psoNorm: psoNorm, psoScores: psoScores,
                xBuf: xBuf, gBuf: gBuf, yNormBuf: yNormBuf, yRotBuf: yRotBuf,
                tinyY32Buf: tinyY32Buf, candsBuf: candsBuf, cands: cands,
                refNorm: refNorm, tc: tc, H: H, D: D, topK: topK, eps: eps
            )
        }
    }

    private func assertRefineScoresCase(
        hal: QWHal,
        psoNorm: any MTLComputePipelineState,
        psoScores: any MTLComputePipelineState,
        xBuf: any MTLBuffer,
        gBuf: any MTLBuffer,
        yNormBuf: any MTLBuffer,
        yRotBuf: any MTLBuffer,
        tinyY32Buf: any MTLBuffer,
        candsBuf: any MTLBuffer,
        cands: [Int32],
        refNorm: (normF32: [Float], normF16: [Float], rotF16: [Float]),
        tc: (label: String, wBuf: any MTLBuffer, useRotAct: Bool, mode: UInt32, domW: [Float], origW: [Float]),
        H: Int,
        D: Int,
        topK: Int,
        eps: Float
    ) throws {
        let tableBuf = try zeroBuffer(hal.device, byteCount: D * 16 * 16 * 4)
        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        var epsV = eps, normMode: UInt32 = 6, hU = UInt32(H), topKU = UInt32(topK), headMode = tc.mode
        enc.setComputePipelineState(psoNorm)
        enc.setBuffer(xBuf, offset: 0, index: 0)
        enc.setBuffer(gBuf, offset: 0, index: 1)
        enc.setBuffer(yNormBuf, offset: 0, index: 2)
        enc.setBuffer(yRotBuf, offset: 0, index: 3)
        enc.setBytes(&epsV, length: 4, index: 4)
        enc.setBytes(&normMode, length: 4, index: 5)
        enc.setBytes(&hU, length: 4, index: 6)
        enc.setBuffer(tinyY32Buf, offset: 0, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: D * 16, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(psoScores)
        enc.setBuffer(tc.wBuf, offset: 0, index: 0)
        enc.setBuffer(tc.useRotAct ? yRotBuf : yNormBuf, offset: 0, index: 1)
        enc.setBuffer(candsBuf, offset: 0, index: 2)
        enc.setBuffer(tableBuf, offset: 0, index: 3)
        enc.setBytes(&hU, length: 4, index: 4)
        enc.setBytes(&topKU, length: 4, index: 5)
        enc.setBytes(&headMode, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: 16, height: D, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error, "\(tc.label) command buffer failed")

        let got = tableBuf.contents().assumingMemoryBound(to: Float.self)
        let actDom = tc.useRotAct ? refNorm.rotF16 : refNorm.normF16
        withExtendedLifetime(tableBuf) {
            for d in 0..<D {
                let kLimit = (d == 0) ? 1 : topK
                for kp in 0..<kLimit {
                    for kCurr in 0..<topK {
                        let cand = Int(cands[d * 16 + kCurr])
                        var exactDomDot: Float = 0
                        var origF32Dot: Float = 0
                        for h in 0..<H {
                            exactDomDot += actDom[(d * 16 + kp) * H + h] * tc.domW[cand * H + h]
                            origF32Dot += refNorm.normF32[(d * 16 + kp) * H + h] * tc.origW[cand * H + h]
                        }
                        let gpuVal = got[(d * 16 + kp) * 16 + kCurr]
                        XCTAssertEqual(gpuVal, exactDomDot, accuracy: 1e-4,
                                       "\(tc.label) exact domain mismatch at d=\(d) kp=\(kp) kCurr=\(kCurr)")
                        XCTAssertEqual(gpuVal, origF32Dot, accuracy: 6e-3,
                                       "\(tc.label) unrotated F32 orthogonality mismatch at d=\(d) kp=\(kp) kCurr=\(kCurr)")
                    }
                }
            }
        }
    }

    private static func writeSyntheticConvDrafterPack(
        at dir: URL,
        isDSpine: Bool,
        zeroWriteWeights: Bool
    ) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let H = 128, I = 256, L = 2, V = 64, C = 32, R = 32, convGroup = 16, convK = 2
        let qDim = 2 * 128, kvDim = 1 * 128, convProj = 2 * convK * (H / convGroup)
        var dcfg: [String: Any] = [
            "block_size": 4,
            "conv_group_size": convGroup,
            "conv_kernel_size": convK,
            "draft_block_causal": true,
            "mask_token_id": 3,
            "selector_rank": R,
            "selector_top_k": 16,
            "target_layer_ids": [1, 3],
        ]
        if isDSpine {
            dcfg["selected_prefix_code_bridge"] = ["code_size": C, "eps": 1e-6, "rank": R]
            dcfg["selected_prefix_last_write_refine"] = [
                "head_topk": 16, "kind": "exact_sender", "version": 1, "weight": 1.0,
            ]
        }
        let cfg: [String: Any] = [
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": H,
            "intermediate_size": I,
            "num_hidden_layers": L,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": V,
            "block_size": 4,
            "sliding_window": 256,
            "rms_norm_eps": 1e-6,
            "rope_parameters": ["rope_theta": 10000.0, "rope_type": "default"],
            "dflash_config": dcfg,
        ]
        try JSONSerialization.data(withJSONObject: cfg, options: [.sortedKeys])
            .write(to: dir.appendingPathComponent("config.json"))

        func detBF16(_ count: Int, seed: Int, scale: Float) -> [UInt16] {
            var arr = [UInt16](repeating: 0, count: count)
            for i in 0..<count {
                let v = Float(((i * 19 + seed * 7 + 3) % 23) - 11) * scale
                arr[i] = Self.bf16Bits(v)
            }
            return arr
        }
        var tensors: [(name: String, shape: [Int], data: [UInt16])] = [
            ("fc.weight", [H, 2 * H], detBF16(H * 2 * H, seed: 1, scale: 0.03)),
            ("hidden_norm.weight", [H], detBF16(H, seed: 2, scale: 0.05 + 0.01)),
            ("norm.weight", [H], detBF16(H, seed: 3, scale: 0.06)),
        ]
        for l in 0..<L {
            let p = "layers.\(l)."
            let s = 10 + l * 20
            tensors += [
                (p + "input_layernorm.weight", [H], detBF16(H, seed: s + 1, scale: 0.08)),
                (p + "post_attention_layernorm.weight", [H], detBF16(H, seed: s + 2, scale: 0.08)),
                (p + "self_attn.q_norm.weight", [128], detBF16(128, seed: s + 3, scale: 0.08)),
                (p + "self_attn.k_norm.weight", [128], detBF16(128, seed: s + 4, scale: 0.08)),
                (p + "attention_conv.base_kernel", [2 * convK, H], detBF16(2 * convK * H, seed: s + 5, scale: 0.07)),
                (p + "attention_conv.kernel_projection.weight", [convProj, H], detBF16(convProj * H, seed: s + 6, scale: 0.04)),
                (p + "mlp_conv.base_kernel", [2 * convK, H], detBF16(2 * convK * H, seed: s + 7, scale: 0.07)),
                (p + "mlp_conv.kernel_projection.weight", [convProj, H], detBF16(convProj * H, seed: s + 8, scale: 0.04)),
                (p + "self_attn.q_proj.weight", [qDim, H], detBF16(qDim * H, seed: s + 9, scale: 0.03)),
                (p + "self_attn.k_proj.weight", [kvDim, H], detBF16(kvDim * H, seed: s + 10, scale: 0.03)),
                (p + "self_attn.v_proj.weight", [kvDim, H], detBF16(kvDim * H, seed: s + 11, scale: 0.03)),
                (p + "self_attn.o_proj.weight", [H, qDim], detBF16(H * qDim, seed: s + 12, scale: 0.03)),
                (p + "mlp.gate_proj.weight", [I, H], detBF16(I * H, seed: s + 13, scale: 0.03)),
                (p + "mlp.up_proj.weight", [I, H], detBF16(I * H, seed: s + 14, scale: 0.03)),
                (p + "mlp.down_proj.weight", [H, I], detBF16(H * I, seed: s + 15, scale: 0.03)),
            ]
        }
        if isDSpine {
            let writeVals = zeroWriteWeights
                ? [UInt16](repeating: 0, count: L * H * R)
                : detBF16(L * H * R, seed: 91, scale: 0.06)
            tensors += [
                ("selected_prefix_bridge.early_read_weights", [L - 1, C, H], detBF16((L - 1) * C * H, seed: 80, scale: 0.04)),
                ("selected_prefix_bridge.read_weight", [C, H], detBF16(C * H, seed: 81, scale: 0.04)),
                ("selected_prefix_bridge.feature_write_weights", [L, H, R], writeVals),
                ("selected_prefix_bridge.gate.weight", [R, C], detBF16(R * C, seed: 82, scale: 0.05)),
                ("selected_prefix_bridge.gate.bias", [R], detBF16(R, seed: 83, scale: 0.05)),
                ("selected_prefix_bridge.predecessor_gate.weight", [R, C], detBF16(R * C, seed: 84, scale: 0.05)),
                ("selected_prefix_bridge.prev.weight", [R, C], detBF16(R * C, seed: 85, scale: 0.05)),
                ("selected_prefix_bridge.codebook", [V, C], detBF16(V * C, seed: 86, scale: 0.06)),
            ]
        } else {
            tensors += [
                ("candidate_selector.hidden_projection.weight", [R, H], detBF16(R * H, seed: 70, scale: 0.04)),
                ("candidate_selector.predecessor_codebook", [V, R], detBF16(V * R, seed: 71, scale: 0.04)),
                ("candidate_selector.successor_codebook", [V, R], detBF16(V * R, seed: 72, scale: 0.04)),
            ]
        }
        try writeSafeTensorsFile(to: dir.appendingPathComponent("model.safetensors"), tensors: tensors)
    }

    private func makeRotatedHQ8HeadWeight(hal: QWHal, vocab V: Int, hidden H: Int) throws -> QWWeightView {
        var rawHead = [Float](repeating: 0, count: V * H)
        for i in 0..<rawHead.count { rawHead[i] = Float(((i * 11 + 3) % 29) - 14) * 0.05 }
        let packedHQ8 = Self.packAQMatrix(rows: V, cols: H, bits: 8, group: 32, rotated: true, src: rawHead)
        let headBuf = try sharedDataBuffer(hal.device, packedHQ8.packed)
        let headRegion = QWMRegion(buffer: headBuf, base: 0, length: headBuf.length)
        let headTV = QWTensorValue(region: headRegion, offset: 0, shape: QWTensorShape([packedHQ8.packed.count / 2], .f16))
        return try XCTUnwrap(QWWeightView(
            blocks: headTV, n: V, k: H, bits: 8, groupSize: 32,
            isRotated: true, isIncumbentContainer: false, isSHVQ: false
        ))
    }

    private func seedContextAndPropose(
        drafter: QWDFlashDrafter,
        hal: QWHal,
        geom: QWModelGeometry,
        headStorage: QWHeadStorage,
        tapBits: [UInt16],
        ctxRows: Int,
        drafts: Int,
        draftVocab: Int,
        vocab V: Int,
        hidden H: Int,
        pendingToken: Int
    ) throws -> (drafts: [Int], proposals: [QWMTPGumbelProposal]) {
        let dst = drafter.targetHidden.region.buffer.contents()
            .advanced(by: drafter.targetHidden.region.base + drafter.targetHidden.offset)
        withExtendedLifetime(drafter.targetHidden.region.buffer) {
            tapBits.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                dst.copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            }
        }
        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        try drafter.encodeContextUpdate(cb, slot: drafter.sessionSlots[0], startPosition: 0, totalCount: ctxRows)
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let embedFn: (Int, QWTensorValue) throws -> Void = { tok, rowDst in
            let ptr = rowDst.region.buffer.contents()
                .advanced(by: rowDst.region.base + rowDst.offset)
                .assumingMemoryBound(to: UInt16.self)
            withExtendedLifetime(rowDst.region.buffer) {
                for h in 0..<H {
                    ptr[h] = Float16(Float(((tok * 13 + h * 5 + 2) % 23) - 11) * 0.04).bitPattern
                }
            }
        }
        return try drafter.propose(
            hal: hal, slot: drafter.sessionSlots[0], cacheOffset: ctxRows, pendingToken: pendingToken,
            draftCount: drafts, draftVocab: draftVocab, targetVocab: V, headStorage: headStorage,
            encodeHeadLogits: { enc, xRot16, xNorm16, xRot32, yLogits32, rows, vocabRows in
                try QWDFlashDrafter.encodeSlicedHeadLogits(
                    enc, hal: hal, headStorage: headStorage, geometry: geom,
                    xRot16: xRot16, xNorm16: xNorm16, xRot32: xRot32,
                    yLogits32: yLogits32, rows: rows, vocabRows: vocabRows
                )
            },
            embedding: embedFn
        )
    }

    func testDSpineWithDynamicConvZeroWriteMatchesDFlash2Unary() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Metal DSpine conv homotopy test requires bare-metal Apple Silicon GPU"
        )
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("dspine-e1-conv-\(UUID().uuidString)", isDirectory: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let dflashDir = root.appendingPathComponent("dflash2")
        let dspineDir = root.appendingPathComponent("dspine0")
        try Self.writeSyntheticConvDrafterPack(at: dflashDir, isDSpine: false, zeroWriteWeights: true)
        try Self.writeSyntheticConvDrafterPack(at: dspineDir, isDSpine: true, zeroWriteWeights: true)

        let H = 128, V = 64, ctxRows = 3, drafts = 3
        let target = try Self.makeSyntheticTarget(vocab: V, hidden: H)
        let geom = QWModelGeometry(descriptor: target)
        let hal = try QWHal(geometry: geom, weightBasis: .rotated)
        let dflash = try QWDFlashDrafter(geometry: geom, hal: hal, packPath: dflashDir.path, drafts: drafts, sessionSlotCount: 1)
        let dspine = try QWDFlashDrafter(geometry: geom, hal: hal, packPath: dspineDir.path, drafts: drafts, sessionSlotCount: 1)
        let headWeight = try makeRotatedHQ8HeadWeight(hal: hal, vocab: V, hidden: H)
        let headStorage = QWHeadStorage.q4g(headWeight)

        var tapBits = [UInt16](repeating: 0, count: ctxRows * 2 * H)
        for i in 0..<tapBits.count { tapBits[i] = Float16(Float(((i * 7 + 1) % 19) - 9) * 0.05).bitPattern }
        _ = try seedContextAndPropose(
            drafter: dflash, hal: hal, geom: geom, headStorage: headStorage, tapBits: tapBits,
            ctxRows: ctxRows, drafts: drafts, draftVocab: 48, vocab: V, hidden: H, pendingToken: 5
        )
        let dspineRes = try seedContextAndPropose(
            drafter: dspine, hal: hal, geom: geom, headStorage: headStorage, tapBits: tapBits,
            ctxRows: ctxRows, drafts: drafts, draftVocab: 48, vocab: V, hidden: H, pendingToken: 5
        )

        let uA = dflash.unaryOut.region.buffer.contents()
            .advanced(by: dflash.unaryOut.region.base + dflash.unaryOut.offset)
            .assumingMemoryBound(to: Float.self)
        let uB = dspine.unaryOut.region.buffer.contents()
            .advanced(by: dspine.unaryOut.region.base + dspine.unaryOut.offset)
            .assumingMemoryBound(to: Float.self)
        let cA = dflash.candidatesOut.region.buffer.contents()
            .advanced(by: dflash.candidatesOut.region.base + dflash.candidatesOut.offset)
            .assumingMemoryBound(to: Int32.self)
        let cB = dspine.candidatesOut.region.buffer.contents()
            .advanced(by: dspine.candidatesOut.region.base + dspine.candidatesOut.offset)
            .assumingMemoryBound(to: Int32.self)
        withExtendedLifetime((dflash, dspine)) {
            for d in 0..<drafts {
                for k in 0..<16 {
                    XCTAssertEqual(cB[d * 16 + k], cA[d * 16 + k], "candidate mismatch at d=\(d) k=\(k)")
                    XCTAssertEqual(uB[d * 16 + k], uA[d * 16 + k], accuracy: 1e-3, "unary mismatch at d=\(d) k=\(k)")
                }
                XCTAssertEqual(dspineRes.drafts[d], Int(cA[d * 16]), "Step-0 DSpine draft must match unary top-1 at d=\(d)")
            }
        }

        let probs = dspine.readDraftTop1Probabilities(count: drafts)
        let dflashProbs = dflash.readDraftTop1Probabilities(count: drafts)
        XCTAssertEqual(probs.count, drafts)
        for d in 0..<drafts {
            XCTAssertEqual(probs[d], dflashProbs[d], accuracy: 1e-3, "Step-0 top1 prob mismatch at d=\(d)")
        }
        let streamedSliced = dspine.streamedProposalBytes(headWeight: headWeight, draftVocab: 32)
        let streamedFull = dspine.streamedProposalBytes(headWeight: headWeight, draftVocab: V)
        XCTAssertGreaterThan(streamedSliced, 0)
        XCTAssertEqual(streamedFull - streamedSliced, Double((V - 32) * headWeight.rowBytes), accuracy: 1.0)
    }

    func testDSpineNonZeroWriteAndReadDraftTop1ProbabilitiesTracksSenderIdx() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Metal DSpine non-zero bridge test requires bare-metal Apple Silicon GPU"
        )
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("dspine-e1-nz-\(UUID().uuidString)", isDirectory: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let dspineDir = root.appendingPathComponent("dspine_nz")
        try Self.writeSyntheticConvDrafterPack(at: dspineDir, isDSpine: true, zeroWriteWeights: false)

        let H = 128, V = 64, ctxRows = 2, drafts = 3
        let target = try Self.makeSyntheticTarget(vocab: V, hidden: H)
        let geom = QWModelGeometry(descriptor: target)
        let hal = try QWHal(geometry: geom, weightBasis: .rotated)
        let dspine = try QWDFlashDrafter(geometry: geom, hal: hal, packPath: dspineDir.path, drafts: drafts, sessionSlotCount: 1)
        let headWeight = try makeRotatedHQ8HeadWeight(hal: hal, vocab: V, hidden: H)
        let headStorage = QWHeadStorage.q4g(headWeight)

        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        try dspine.encodeContextUpdate(cb, slot: dspine.sessionSlots[0], startPosition: 0, totalCount: ctxRows)
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let embedFn: (Int, QWTensorValue) throws -> Void = { tok, dst in
            let ptr = dst.region.buffer.contents()
                .advanced(by: dst.region.base + dst.offset)
                .assumingMemoryBound(to: UInt16.self)
            withExtendedLifetime(dst.region.buffer) {
                for h in 0..<H { ptr[h] = Float16(Float(((tok * 17 + h * 3) % 19) - 9) * 0.05).bitPattern }
            }
        }
        let greedy = try dspine.propose(
            hal: hal, slot: dspine.sessionSlots[0], cacheOffset: ctxRows, pendingToken: 9,
            draftCount: drafts, draftVocab: V, targetVocab: V, headStorage: headStorage,
            encodeHeadLogits: { enc, xRot16, xNorm16, xRot32, yLogits32, rows, vocabRows in
                try QWDFlashDrafter.encodeSlicedHeadLogits(
                    enc, hal: hal, headStorage: headStorage, geometry: geom,
                    xRot16: xRot16, xNorm16: xNorm16, xRot32: xRot32,
                    yLogits32: yLogits32, rows: rows, vocabRows: vocabRows
                )
            },
            embedding: embedFn
        )
        let bs = try XCTUnwrap(dspine.dspineScratch)
        let tPtr = bs.refineTable.region.buffer.contents()
            .advanced(by: bs.refineTable.region.base + bs.refineTable.offset)
            .assumingMemoryBound(to: Float.self)
        let cPtr = dspine.candidatesOut.region.buffer.contents()
            .advanced(by: dspine.candidatesOut.region.base + dspine.candidatesOut.offset)
            .assumingMemoryBound(to: Int32.self)
        let gotProbs = dspine.readDraftTop1Probabilities(count: drafts)
        withExtendedLifetime((dspine, bs.refineTable.region.buffer)) {
            var sender = 0
            for r in 0..<drafts {
                let expectedP = QWMoECostDraftPolicy.top1ProbabilityFromTopKLogits(
                    tPtr.advanced(by: (r * 16 + sender) * 16), count: 16
                )
                XCTAssertEqual(gotProbs[r].bitPattern, expectedP.bitPattern, "top1 prob bitPattern mismatch at r=\(r)")
                sender = (0..<16).first(where: { Int(cPtr[r * 16 + $0]) == greedy.drafts[r] }) ?? 0
            }
        }

        // Verify CPU stochastic path also writes draftTokensOut so readDraftTop1Probabilities tracks sampled senderIdx.
        let stream = QWMTPRandomStream(seed: 0xABCD_1234, drawIndex: 0)
        try stream.beginGumbelRound(drafts: drafts, vocabulary: V, maxDrafts: 7)
        let stoch = try dspine.propose(
            hal: hal, slot: dspine.sessionSlots[0], cacheOffset: ctxRows, pendingToken: 9,
            draftCount: drafts, draftVocab: V, targetVocab: V, headStorage: headStorage,
            encodeHeadLogits: { enc, xRot16, xNorm16, xRot32, yLogits32, rows, vocabRows in
                try QWDFlashDrafter.encodeSlicedHeadLogits(
                    enc, hal: hal, headStorage: headStorage, geometry: geom,
                    xRot16: xRot16, xNorm16: xNorm16, xRot32: xRot32,
                    yLogits32: yLogits32, rows: rows, vocabRows: vocabRows
                )
            },
            embedding: embedFn,
            stochastic: (temperature: 0.9, stream: stream)
        )
        let dBuf = dspine.draftTokensOut.region.buffer
        let dPtr = dBuf.contents()
            .advanced(by: dspine.draftTokensOut.region.base + dspine.draftTokensOut.offset)
            .assumingMemoryBound(to: Int32.self)
        withExtendedLifetime((dspine, dBuf)) {
            for r in 0..<drafts {
                XCTAssertEqual(Int(dPtr[r]), stoch.drafts[r], "selectDSpineStochastic must sync draftTokensOut[\(r)]")
            }
        }
    }

    func testResolveAutoDrafterPathPrefersDSpineWhenBackendIsDSpine() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("dspine-e1-disc-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: tmp) }

        let target = try Self.makeSyntheticTarget(vocab: 248_320, hidden: 2048, numLayers: 40)
        let targetDir = tmp.appendingPathComponent("Qwen4-35B-A3B-QAT-QWP_4", isDirectory: true)
        try FileManager.default.createDirectory(at: targetDir, withIntermediateDirectories: true)

        func writeDrafterStub(at dir: URL, hidden: Int, isDSpine: Bool) throws {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: dir.appendingPathComponent("model.qwp").path, contents: Data())
            var dcfg: [String: Any] = [
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "conv_kernel_size": 2,
            ]
            if isDSpine {
                dcfg["selected_prefix_code_bridge"] = ["code_size": 256, "rank": 256, "eps": 1e-6]
            }
            let obj: [String: Any] = [
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": hidden,
                "vocab_size": 248_320,
                "num_hidden_layers": 5,
                "head_dim": 128,
                "dflash_config": dcfg,
            ]
            try JSONSerialization.data(withJSONObject: obj).write(to: dir.appendingPathComponent("config.json"))
        }

        let dflashSibling = tmp.appendingPathComponent("Qwen4-35B-A3B-QAT-DFlash2-QWP_4", isDirectory: true)
        let dspineSibling = tmp.appendingPathComponent("Qwen4-35B-A3B-QAT-DSpine-QWP_4", isDirectory: true)
        let wrongHiddenDSpine = tmp.appendingPathComponent("Qwen3.8-27B-DSpine-b16-QWP_4", isDirectory: true)
        let nestedDFlash = targetDir.appendingPathComponent("dflash_draft", isDirectory: true)
        try writeDrafterStub(at: dflashSibling, hidden: 2048, isDSpine: false)
        try writeDrafterStub(at: dspineSibling, hidden: 2048, isDSpine: true)
        try writeDrafterStub(at: wrongHiddenDSpine, hidden: 5120, isDSpine: true)

        let gotDefault = QWDFlashConfig.resolveAutoDrafterPath(
            for: target, targetPackPath: targetDir.path, modelsDirectory: tmp, preferDSpine: false
        )
        let gotDSpine = QWDFlashConfig.resolveAutoDrafterPath(
            for: target, targetPackPath: targetDir.path, modelsDirectory: tmp, preferDSpine: true
        )
        XCTAssertEqual(URL(fileURLWithPath: gotDefault).standardizedFileURL.path, dflashSibling.standardizedFileURL.path)
        XCTAssertEqual(URL(fileURLWithPath: gotDSpine).standardizedFileURL.path, dspineSibling.standardizedFileURL.path)

        // Even when a nested non-DSpine dflash_draft exists inside targetDir, preferDSpine=true must pick dspineSibling.
        try writeDrafterStub(at: nestedDFlash, hidden: 2048, isDSpine: false)
        let gotDSpineWithNestedDFlash = QWDFlashConfig.resolveAutoDrafterPath(
            for: target, targetPackPath: targetDir.path, modelsDirectory: tmp, preferDSpine: true
        )
        let gotDFlashWithNestedDFlash = QWDFlashConfig.resolveAutoDrafterPath(
            for: target, targetPackPath: targetDir.path, modelsDirectory: tmp, preferDSpine: false
        )
        XCTAssertEqual(
            URL(fileURLWithPath: gotDSpineWithNestedDFlash).standardizedFileURL.path,
            dspineSibling.standardizedFileURL.path
        )
        XCTAssertEqual(
            URL(fileURLWithPath: gotDFlashWithNestedDFlash).standardizedFileURL.path,
            nestedDFlash.standardizedFileURL.path
        )
    }

    func testMoECostDraftPolicyWithDraftOverheadBytesPreservesCalibration() throws {
        let moeCfg: [String: Any] = [
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "vocab_size": 248_320,
            "intermediate_size": 6144,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 32_768,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000_000.0,
            "eos_token_id": 2,
        ]
        let desc = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: moeCfg))
        var base = QWMoECostDraftPolicy(
            geometry: QWModelGeometry(descriptor: desc),
            draftOverheadBytes: 320_000_000.0,
            envDisabled: false,
            fixedWindow: false
        )
        XCTAssertTrue(base.isApplicable)
        base.observe(draftProbs: [0.9], verifiedDrafts: 3, accepted: 0)
        let calibrated = base.confidenceCalibration
        XCTAssertLessThan(calibrated, 1.0)

        let updated = base.withDraftOverheadBytes(391_700_000.0)
        XCTAssertEqual(updated.draftOverheadBytes, 391_700_000.0, accuracy: 1.0)
        XCTAssertEqual(updated.confidenceCalibration, calibrated, accuracy: 1e-12)
        XCTAssertEqual(updated.denseBytesPerStep, base.denseBytesPerStep, accuracy: 1e-6)
        XCTAssertEqual(updated.expertBytesPerUnique, base.expertBytesPerUnique, accuracy: 1e-6)
    }
}
