// QWWave5RuntimeBatchHALTests.swift — Wave 5 unit & GPU parity tests for DoorPlanner, HAL, and F32 GDN batching.
import Foundation
import Metal
import XCTest
@testable import QWAlloc
@testable import QWCore
@testable import QWEngine
@testable import QWGDN
@testable import QWHAL
@testable import QWQuant

final class QWWave5RuntimeBatchHALTests: XCTestCase {
    private static func makeCaps(metal4: Bool, apple9: Bool, gpuCores: Int) -> QWDeviceCaps {
        QWDeviceCaps(
            name: "Synthetic-M",
            familyApple7: true,
            familyApple8: true,
            familyApple9: apple9,
            familyApple10: metal4,
            familyApple11: false,
            unifiedMemory: true,
            maxWorkingSetBytes: 64 << 30,
            maxBufferLength: 32 << 30,
            gpuCores: gpuCores,
            threadsPerTG: 1024,
            measuredReadBWBps: nil,
            measuredL2BWBps: nil,
            isSimulated: true,
            supportsMetal4OSFloor: metal4
        )
    }

    func testDoorPlannerIncludesWave5PrewarmDoors() {
        let capsM5 = Self.makeCaps(metal4: true, apple9: true, gpuCores: 40)
        let capsM3 = Self.makeCaps(metal4: false, apple9: true, gpuCores: 20)
        XCTAssertEqual(capsM5.registerBudgetTier, .gpr128Max)
        XCTAssertEqual(capsM3.registerBudgetTier, .gpr96Pro)
        let decSpecs = Set(QWRuntimeDoorPlanner.planDecision(
            halCaps: capsM5, hasShortConv: true, hasAttn: true,
            activationKind: .gelu, isRotated: false, hasVision: true
        ).map(\.name))
        XCTAssertTrue(decSpecs.contains("qwg_mtp_embed_bf16"))
        XCTAssertTrue(decSpecs.contains("qwg_verify_copy"))
        XCTAssertTrue(decSpecs.contains("qwg_vis_flash_attn_f16"))
        XCTAssertTrue(decSpecs.contains("qwg_vis_gemm_nax_f16"))

        let decM3 = Set(QWRuntimeDoorPlanner.planDecision(
            halCaps: capsM3, hasShortConv: true, hasAttn: true,
            activationKind: .gelu, isRotated: false, hasVision: true
        ).map(\.name))
        XCTAssertTrue(decM3.contains("qwg_vis_flash_attn_f16"))
        XCTAssertFalse(decM3.contains("qwg_vis_gemm_nax_f16"))
    }

    private static func makeQwen4MoEGeometry() throws -> QWModelGeometry {
        let cfg = """
        {
          "model_type": "qwen4_moe",
          "text_config": {
            "model_type": "qwen4_moe_text", "hidden_size": 2048, "vocab_size": 248320,
            "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 32768, "eos_token_id": 248044,
            "rope_parameters": {"rope_theta": 10000000}
          }
        }
        """.data(using: .utf8)!
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: cfg))
    }

    private static func makeQwen35MoEGeometry() throws -> QWModelGeometry {
        let cfg = """
        {
          "model_type": "qwen3_5_moe",
          "text_config": {
            "model_type": "qwen3_5_moe_text", "hidden_size": 2048, "vocab_size": 248320,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "full_attention_interval": 4, "rms_norm_eps": 1e-6, "max_position_embeddings": 262144,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "attn_output_gate": true, "partial_rotary_factor": 0.25, "rope_theta": 10000000,
            "linear_key_head_dim": 128, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "eos_token_id": 248044,
            "rope_parameters": {"mrope_section": [11, 11, 10], "rope_theta": 10000000, "partial_rotary_factor": 0.25}
          }
        }
        """.data(using: .utf8)!
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: cfg))
    }

    func testHyperStreamAndInkling2PrewarmRowBucketsAndBatchGDN() throws {
        let geom = try Self.makeQwen4MoEGeometry()
        let capsM5 = Self.makeCaps(metal4: true, apple9: true, gpuCores: 40)
        let capsM3 = Self.makeCaps(metal4: false, apple9: true, gpuCores: 20)
        let hyperM5 = QWRuntimeDoorPlanner.planHyperStream(
            geometry: geom, halCaps: capsM5, kvModeSuffix: "_f16", pack: nil,
            containerKinds: [.rotatedHQ(bits: 4, group: 32)],
            hasDFlash: false, hasMTP: false, hasQSACluster: false, dflashSpecs: []
        )
        let hyperM5Names = Set(hyperM5.map(\.name))
        XCTAssertTrue(hyperM5Names.contains("qwg_gdn_conv_prep_batch_f32"))
        XCTAssertTrue(hyperM5Names.contains("qwg_gdn_recurrent_batch_f32"))
        XCTAssertTrue(hyperM5Names.contains("qwg_gdn_recurrent_batch_f32_k4"))
        XCTAssertTrue(hyperM5.contains(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4", aqRowBucket: 8)))
        XCTAssertTrue(hyperM5.contains(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4_am", aqRowBucket: 2)))

        let hyperM3 = QWRuntimeDoorPlanner.planHyperStream(
            geometry: geom, halCaps: capsM3, kvModeSuffix: "_f16", pack: nil,
            containerKinds: [.rotatedHQ(bits: 4, group: 32)],
            hasDFlash: false, hasMTP: false, hasQSACluster: false, dflashSpecs: []
        )
        XCTAssertFalse(hyperM3.contains(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4", aqRowBucket: 8)))
        XCTAssertTrue(hyperM3.contains(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4_am", aqRowBucket: 2)))
    }

    private static func fillDet(_ tv: QWTensorValue, seed: UInt32, scale: Float = 0.05) {
        let p = tv.region.pointer.advanced(by: tv.offset).assumingMemoryBound(to: Float.self)
        var s = seed
        for i in 0..<tv.shape.elementCount {
            s = s &* 1664525 &+ 1013904223
            p[i] = (Float(Int32(bitPattern: s) >> 16) / 32768.0) * scale
        }
    }

    func testGDNBatchF32MatchesSerialParity() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || MTLCreateSystemDefaultDevice() == nil,
            "Requires Apple Silicon Metal device"
        )
        let geom = try Self.makeQwen35MoEGeometry()
        let hal = try QWHal(geometry: geom)
        let B = 3, kh = geom.gdnQKHeads, vh = geom.gdnVHeads, dk = geom.gdnHeadDim
        let conv = (2 * kh + vh) * dk, valDim = vh * dk, baStride = 2 * vh
        guard let buf = hal.device.makeBuffer(length: 64 << 20, options: .storageModeShared) else {
            XCTFail("failed to allocate test buffer"); return
        }
        let alloc = QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: 64 << 20))
        let x = try alloc.allocate(QWTensorShape([B * conv], .f32))
        let w = try alloc.allocate(QWTensorShape([conv * 4], .f32))
        let ba = try alloc.allocate(QWTensorShape([B * baStride], .f32))
        let aLog = try alloc.allocate(QWTensorShape([vh], .f32))
        let dtBias = try alloc.allocate(QWTensorShape([vh], .f32))
        let z = try alloc.allocate(QWTensorShape([B * valDim], .f32))
        let nw = try alloc.allocate(QWTensorShape([dk], .f32))
        let ySer = try alloc.allocate(QWTensorShape([B * conv], .f32)), yBat = try alloc.allocate(QWTensorShape([B * conv], .f32))
        let gSer = try alloc.allocate(QWTensorShape([B * vh], .f32)), gBat = try alloc.allocate(QWTensorShape([B * vh], .f32))
        let bSer = try alloc.allocate(QWTensorShape([B * vh], .f32)), bBat = try alloc.allocate(QWTensorShape([B * vh], .f32))
        let oSer = try alloc.allocate(QWTensorShape([B * valDim], .f32)), oBat = try alloc.allocate(QWTensorShape([B * valDim], .f32))
        let stInSer = try (0..<B).map { _ in try alloc.allocate(QWTensorShape([3 * conv], .f32)) }
        let stOutSer = try (0..<B).map { _ in try alloc.allocate(QWTensorShape([3 * conv], .f32)) }
        let stInBat = try (0..<B).map { _ in try alloc.allocate(QWTensorShape([3 * conv], .f32)) }
        let stOutBat = try (0..<B).map { _ in try alloc.allocate(QWTensorShape([3 * conv], .f32)) }
        let recSer = try (0..<B).map { _ in try alloc.allocate(QWTensorShape([vh * dk * dk], .f32)) }
        let recBat = try (0..<B).map { _ in try alloc.allocate(QWTensorShape([vh * dk * dk], .f32)) }

        Self.fillDet(x, seed: 11); Self.fillDet(w, seed: 13); Self.fillDet(ba, seed: 17, scale: 0.2)
        Self.fillDet(aLog, seed: 19, scale: 0.1); Self.fillDet(dtBias, seed: 23, scale: 0.1)
        Self.fillDet(z, seed: 29); Self.fillDet(nw, seed: 31, scale: 0.5)
        for i in 0..<B {
            Self.fillDet(stInSer[i], seed: UInt32(41 + i * 7))
            stInBat[i].region.pointer.advanced(by: stInBat[i].offset)
                .copyMemory(from: stInSer[i].region.pointer.advanced(by: stInSer[i].offset), byteCount: stInSer[i].bytes)
            Self.fillDet(recSer[i], seed: UInt32(71 + i * 11), scale: 0.02)
            recBat[i].region.pointer.advanced(by: recBat[i].offset)
                .copyMemory(from: recSer[i].region.pointer.advanced(by: recSer[i].offset), byteCount: recSer[i].bytes)
        }

        guard let pair = hal.begin() else { XCTFail("no command buffer"); return }
        let (cb, enc) = pair
        for i in 0..<B {
            try QWGDNF32.encodeConvPrepF32(
                enc, hal: hal, x: x.slice(byteOffset: i * conv * 4, count: conv, dtype: .f32), w: w,
                stIn: stInSer[i], stOut: stOutSer[i],
                b: ba.slice(byteOffset: i * baStride * 4, count: baStride, dtype: .f32),
                a: ba.slice(byteOffset: (i * baStride + vh) * 4, count: vh, dtype: .f32),
                aLog: aLog, dtBias: dtBias, y: ySer.slice(byteOffset: i * conv * 4, count: conv, dtype: .f32),
                glog: gSer.slice(byteOffset: i * vh * 4, count: vh, dtype: .f32),
                beta: bSer.slice(byteOffset: i * vh * 4, count: vh, dtype: .f32),
                rows: 1, xStride: conv, baStride: baStride
            )
        }
        try QWGDNF32.encodeConvPrepBatchF32(
            enc, hal: hal, x: x, w: w, stIns: stInBat, stOuts: stOutBat,
            b: ba, a: ba.slice(byteOffset: vh * 4, count: B * baStride - vh, dtype: .f32),
            aLog: aLog, dtBias: dtBias, y: yBat, glog: gBat, beta: bBat, xStride: conv, baStride: baStride
        )
        enc.memoryBarrier(scope: .buffers)
        for i in 0..<B {
            try QWGDNF32.encodeRecurrentF32(
                enc, hal: hal, y: ySer.slice(byteOffset: i * conv * 4, count: conv, dtype: .f32),
                betas: bSer.slice(byteOffset: i * vh * 4, count: vh, dtype: .f32),
                glog: gSer.slice(byteOffset: i * vh * 4, count: vh, dtype: .f32), state: recSer[i],
                z: z.slice(byteOffset: i * valDim * 4, count: valDim, dtype: .f32), normWeight: nw,
                out: oSer.slice(byteOffset: i * valDim * 4, count: valDim, dtype: .f32)
            )
        }
        try QWGDNF32.encodeRecurrentBatchF32(
            enc, hal: hal, y: ySer, betas: bSer, glog: gSer,
            states: recBat, z: z, zStride: valDim, normWeight: nw, out: oBat
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        let exactChecks: [(String, QWTensorValue, QWTensorValue, Int)] = [
            ("glog", gSer, gBat, B * vh), ("beta", bSer, bBat, B * vh), ("out", oSer, oBat, B * valDim),
        ] + (0..<B).flatMap { i -> [(String, QWTensorValue, QWTensorValue, Int)] in
            [("stOut[\(i)]", stOutSer[i], stOutBat[i], 3 * conv), ("rec[\(i)]", recSer[i], recBat[i], vh * dk * dk)]
        }
        for (label, a, b, n) in exactChecks {
            let pa = a.region.pointer.advanced(by: a.offset).assumingMemoryBound(to: UInt32.self)
            let pb = b.region.pointer.advanced(by: b.offset).assumingMemoryBound(to: UInt32.self)
            for idx in 0..<n where pa[idx] != pb[idx] {
                XCTFail("GDN batch F32 \(label) mismatch at \(idx): ser=\(pa[idx]) bat=\(pb[idx])"); break
            }
        }
        let pySer = ySer.region.pointer.advanced(by: ySer.offset).assumingMemoryBound(to: Float.self)
        let pyBat = yBat.region.pointer.advanced(by: yBat.offset).assumingMemoryBound(to: Float.self)
        var maxYDiff: Float = 0
        for idx in 0..<(B * conv) { maxYDiff = max(maxYDiff, abs(pySer[idx] - pyBat[idx])) }
        XCTAssertLessThanOrEqual(maxYDiff, 1e-7, "GDN conv_prep batch F32 y max diff \(maxYDiff)")
    }
}
