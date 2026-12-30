// QWColdPrefillPrefetchTests.swift — Tests for double-buffered cold prefill prefetch and chunk promotion.
import XCTest
import Foundation
@testable import QWEngine
@testable import QWCore
@testable import QWQuant
@testable import QWLoad
@testable import QWAlloc

final class QWColdPrefillPrefetchTests: XCTestCase {
    private func moeGeometry(
        layers: Int = 4,
        numExperts: Int = 256,
        topK: Int = 8,
        residentExperts: Int? = nil
    ) throws -> QWModelGeometry {
        let json = """
        {
          "model_type": "qwen3_moe",
          "vocab_size": 1024,
          "hidden_size": 256,
          "intermediate_size": 512,
          "moe_intermediate_size": 128,
          "num_hidden_layers": \(layers),
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 64,
          "num_experts": \(numExperts),
          "num_experts_per_tok": \(topK),
          "max_position_embeddings": 4096,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "eos_token_id": 2
        }
        """.data(using: .utf8)!
        let desc = try QWModelDescriptor.decode(configJSON: json)
        let geo = QWModelGeometry(descriptor: desc)
        if let resE = residentExperts {
            return geo.withResidentExperts(resE)
        }
        return geo
    }

    func testDoubleBufferColdStagingAddsExactlyOneColdBankWhenColdAndZeroWhenResident() throws {
        let residentGeo = try moeGeometry(layers: 4, numExperts: 64, residentExperts: 64)
        let resSingle = try QWWeightAllocationPlan(
            geometry: residentGeo, ropeRows: 4096, format: .hq4G32, doubleBufferColdStaging: false)
        let resDouble = try QWWeightAllocationPlan(
            geometry: residentGeo, ropeRows: 4096, format: .hq4G32, doubleBufferColdStaging: true)
        XCTAssertEqual(resDouble.bytes, resSingle.bytes)
        XCTAssertEqual(resDouble.shapes, resSingle.shapes)

        let coldGeo = try moeGeometry(layers: 4, numExperts: 64, residentExperts: 24)
        let coldSingle = try QWWeightAllocationPlan(
            geometry: coldGeo, ropeRows: 4096, format: .hq4G32, doubleBufferColdStaging: false)
        let coldDouble = try QWWeightAllocationPlan(
            geometry: coldGeo, ropeRows: 4096, format: .hq4G32, doubleBufferColdStaging: true)
        let coldE = 64 - 24
        let guBytes = coldE * 2 * coldGeo.moeIntermediate * QWWeightFormat.hq4G32.expertRowBytes(k: coldGeo.hidden)
        let dnBytes = coldE * coldGeo.hidden * QWWeightFormat.hq4G32.expertDownRowBytes(k: coldGeo.moeIntermediate)
        let expectedDelta = ((guBytes + 255) & ~255) + ((dnBytes + 255) & ~255)
        XCTAssertTrue(coldDouble.doubleBufferColdStaging)
        XCTAssertFalse(coldSingle.doubleBufferColdStaging)
        XCTAssertEqual(coldDouble.shapes.count, coldSingle.shapes.count + 2)
        XCTAssertEqual(coldDouble.bytes - coldSingle.bytes, expectedDelta)

        let oneLayerCold = try moeGeometry(layers: 1, numExperts: 64, residentExperts: 24)
        let oneLayerDouble = try QWWeightAllocationPlan(
            geometry: oneLayerCold, ropeRows: 4096, format: .hq4G32, doubleBufferColdStaging: true)
        XCTAssertFalse(oneLayerDouble.doubleBufferColdStaging)
    }

    func testPromotedResidentMoEPrefillChunkRequires16GiBHeadroom() {
        let w = 80 << 30
        XCTAssertEqual(
            QWEngineDriver.promotedResidentMoEPrefillChunk(
                baseChunk: 512, maxTokens: 65_536, fullWeightsBytes: w,
                safeCapForChunk: { $0 == 2048 ? (w + (24 << 30)) : (w + (28 << 30)) },
                allowPromotion: true),
            2048
        )
        XCTAssertEqual(
            QWEngineDriver.promotedResidentMoEPrefillChunk(
                baseChunk: 512, maxTokens: 65_536, fullWeightsBytes: w,
                safeCapForChunk: { $0 == 2048 ? (w + (12 << 30)) : (w + (18 << 30)) },
                allowPromotion: true),
            1024
        )
        XCTAssertNil(
            QWEngineDriver.promotedResidentMoEPrefillChunk(
                baseChunk: 512, maxTokens: 65_536, fullWeightsBytes: w,
                safeCapForChunk: { _ in w + (8 << 30) },
                allowPromotion: true)
        )
        XCTAssertNil(
            QWEngineDriver.promotedResidentMoEPrefillChunk(
                baseChunk: 1024, maxTokens: 65_536, fullWeightsBytes: w,
                safeCapForChunk: { _ in w + (40 << 30) },
                allowPromotion: true)
        )
        XCTAssertNil(
            QWEngineDriver.promotedResidentMoEPrefillChunk(
                baseChunk: 512, maxTokens: 65_536, fullWeightsBytes: w,
                safeCapForChunk: { _ in w + (40 << 30) },
                allowPromotion: false)
        )
    }

    func testOptimalColdMoEPrefillChunkMinimizesNVMeTrafficWithinStepDownCap() {
        let promoted = QWEngineDriver.optimalColdMoEPrefillChunk(
            requestedChunk: 4096, maxTokens: 65_536,
            totalExperts: 512, topK: 10, minResidentExperts: 10,
            residentExpertsForChunk: { chunk in
                switch chunk {
                case 512: return 256
                case 1024: return 248
                case 2048: return 240
                case 4096: return 228
                default: return nil
                }
            },
            allowPromotion: true
        )
        XCTAssertEqual(promoted?.chunk, 4096)
        XCTAssertEqual(promoted?.residentExperts, 228)

        let defaultCLI = QWEngineDriver.optimalColdMoEPrefillChunk(
            requestedChunk: 512, maxTokens: 16_384,
            totalExperts: 384, topK: 6, minResidentExperts: 8,
            residentExpertsForChunk: { chunk in
                switch chunk {
                case 512: return 192
                case 1024: return 188
                case 2048: return 182
                case 4096: return 182
                default: return nil
                }
            },
            allowPromotion: true
        )
        XCTAssertEqual(defaultCLI?.chunk, 2048)
        XCTAssertEqual(defaultCLI?.residentExperts, 182)

        let userCapped = QWEngineDriver.optimalColdMoEPrefillChunk(
            requestedChunk: 1024, maxTokens: 32_768,
            totalExperts: 512, topK: 10, minResidentExperts: 10,
            residentExpertsForChunk: { _ in 256 },
            allowPromotion: true
        )
        XCTAssertEqual(userCapped?.chunk, 1024)

        let disabledExplicit = QWEngineDriver.optimalColdMoEPrefillChunk(
            requestedChunk: 4096, maxTokens: 32_768,
            totalExperts: 512, topK: 10, minResidentExperts: 10,
            residentExpertsForChunk: { $0 == 512 ? 256 : nil },
            allowPromotion: false
        )
        XCTAssertEqual(disabledExplicit?.chunk, 512)
        XCTAssertEqual(disabledExplicit?.residentExperts, 256)

        let disabledExplicitFits = QWEngineDriver.optimalColdMoEPrefillChunk(
            requestedChunk: 2048, maxTokens: 32_768,
            totalExperts: 512, topK: 10, minResidentExperts: 10,
            residentExpertsForChunk: { _ in 256 },
            allowPromotion: false
        )
        XCTAssertEqual(disabledExplicitFits?.chunk, 2048)
        XCTAssertEqual(disabledExplicitFits?.residentExperts, 256)

        let smallChunk = QWEngineDriver.optimalColdMoEPrefillChunk(
            requestedChunk: 256, maxTokens: 4096,
            totalExperts: 512, topK: 10, minResidentExperts: 10,
            residentExpertsForChunk: { _ in 256 },
            allowPromotion: true
        )
        XCTAssertEqual(smallChunk?.chunk, 256)

        let shortCtx = QWEngineDriver.optimalColdMoEPrefillChunk(
            requestedChunk: 4096, maxTokens: 512,
            totalExperts: 512, topK: 10, minResidentExperts: 10,
            residentExpertsForChunk: { _ in 256 },
            allowPromotion: true
        )
        XCTAssertEqual(shortCtx?.chunk, 512)
    }

    func testStepDownResidentExpertsIfFitsRejectsOverflowingPromotedChunk() throws {
        let geo = try moeGeometry(layers: 4, numExperts: 64, topK: 8)
        let minE = 8
        let minPlan = try QWWeightAllocationPlan(
            geometry: geo.withResidentExperts(minE), ropeRows: 4096,
            mtpDrafts: 0, headQ4g: true, maxMTPDrafts: 15, format: .hq4G32
        )
        let fitAt512 = QWScratchArenaBuilder.stepDownResidentExpertsIfFits(
            raw: geo, ropeRows: 4096, mtpWeightDrafts: 0,
            headQ4g: true, maxMTP: 15, format: .hq4G32,
            dflashWeights: 0, safeWeightCap: minPlan.bytes
        )
        XCTAssertEqual(fitAt512, minE)

        let unfitAt4096 = QWScratchArenaBuilder.stepDownResidentExpertsIfFits(
            raw: geo, ropeRows: 4096, mtpWeightDrafts: 0,
            headQ4g: true, maxMTP: 15, format: .hq4G32,
            dflashWeights: 0, safeWeightCap: max(0, minPlan.bytes - 256)
        )
        XCTAssertNil(unfitAt4096)

        let floorFallback = QWScratchArenaBuilder.stepDownResidentExperts(
            raw: geo, ropeRows: 4096, mtpWeightDrafts: 0,
            headQ4g: true, maxMTP: 15, format: .hq4G32,
            dflashWeights: 0, safeWeightCap: 0
        )
        XCTAssertEqual(floorFallback, minE)

        let opt = QWEngineDriver.optimalColdMoEPrefillChunk(
            requestedChunk: 4096, maxTokens: 16_384,
            totalExperts: 64, topK: 8, minResidentExperts: minE,
            residentExpertsForChunk: { chunk in
                let cap = (chunk == 512) ? minPlan.bytes : max(0, minPlan.bytes - 256)
                return QWScratchArenaBuilder.stepDownResidentExpertsIfFits(
                    raw: geo, ropeRows: 4096, mtpWeightDrafts: 0,
                    headQ4g: true, maxMTP: 15, format: .hq4G32,
                    dflashWeights: 0, safeWeightCap: cap
                )
            },
            allowPromotion: true
        )
        XCTAssertEqual(opt?.chunk, 512)
        XCTAssertEqual(opt?.residentExperts, minE)
    }

    func testColdPrefetchMinRowsScalesWithExpertGeometry() throws {
        XCTAssertEqual(QWEngineDriver.coldPrefetchMinRows(geometry: try moeGeometry(numExperts: 256, topK: 8)), 64)
        XCTAssertEqual(QWEngineDriver.coldPrefetchMinRows(geometry: try moeGeometry(numExperts: 192, topK: 8)), 64)
        XCTAssertEqual(QWEngineDriver.coldPrefetchMinRows(geometry: try moeGeometry(numExperts: 512, topK: 8)), 128)
        XCTAssertEqual(QWEngineDriver.coldPrefetchMinRows(geometry: .qwen38_27b), Int.max)
    }

    func testBuildPrefetchPlanMapsAllExpertsAndTargetsPingPongBanks() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-cold-pf-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let totalE = 6, resE = 2, coldE = 4
        let hidden = 64, inter = 32
        let guRowBytes = (hidden / 32) * 20
        let dnRowBytes = (inter / 32) * 20
        let guExpertBytes = 2 * inter * guRowBytes
        let dnExpertBytes = hidden * dnRowBytes

        var guPayload = Data()
        var dnPayload = Data()
        for e in 0..<totalE {
            guPayload.append(Data(repeating: UInt8(0x20 + e), count: guExpertBytes))
            dnPayload.append(Data(repeating: UInt8(0x70 + e), count: dnExpertBytes))
        }
        let packURL = dir.appendingPathComponent("pf.qwp")
        try writeFusedQWP1(
            at: packURL,
            guPayload: guPayload, dnPayload: dnPayload,
            totalE: totalE, inter: inter, hidden: hidden,
            guExpertBytes: guExpertBytes, dnExpertBytes: dnExpertBytes
        )
        let pack = try QWQuant.Pack(url: packURL, descriptor: .qwen38_27b, skipIdentityCheck: true)
        var policy = LoadPolicy(descriptor: .qwen38_27b, env: ["QW_PLANE_BUFFERED": "1"])
        policy.directIO = false
        let io = PlaneIO(pack: pack, policy: policy)

        let guA = UnsafeMutableRawPointer.allocate(byteCount: coldE * guExpertBytes, alignment: 64)
        let dnA = UnsafeMutableRawPointer.allocate(byteCount: coldE * dnExpertBytes, alignment: 64)
        let guB = UnsafeMutableRawPointer.allocate(byteCount: coldE * guExpertBytes, alignment: 64)
        let dnB = UnsafeMutableRawPointer.allocate(byteCount: coldE * dnExpertBytes, alignment: 64)
        defer {
            guA.deallocate(); dnA.deallocate()
            guB.deallocate(); dnB.deallocate()
        }
        guA.initializeMemory(as: UInt8.self, repeating: 0, count: coldE * guExpertBytes)
        dnA.initializeMemory(as: UInt8.self, repeating: 0, count: coldE * dnExpertBytes)
        guB.initializeMemory(as: UInt8.self, repeating: 0, count: coldE * guExpertBytes)
        dnB.initializeMemory(as: UInt8.self, repeating: 0, count: coldE * dnExpertBytes)

        let streamer = QWEngineDriver.ColdExpertStreamer(
            io: io, layerPrefix: "model.layers.0.",
            residentExperts: resE, totalExperts: totalE, stagingSlots: coldE,
            intermediate: inter, hidden: hidden,
            guRowBytes: guRowBytes, downRowBytes: dnRowBytes,
            guBasePtr: guA, downBasePtr: dnA,
            guBasePtrB: guB, downBasePtrB: dnB
        )
        streamer.enableDynamicResidency()

        let plan0 = try streamer.buildPrefetchPlan(bankIndex: 0)
        XCTAssertEqual(plan0.stagedCount, coldE)
        XCTAssertEqual(plan0.slotMap, [0, 1, 2, 3, 4, 5])
        try streamer.executeBatch(guBatch: plan0.guBatch, downBatch: plan0.downBatch)
        for slot in 0..<coldE {
            let e = resE + slot
            XCTAssertEqual(guA.load(fromByteOffset: slot * guExpertBytes, as: UInt8.self), UInt8(0x20 + e))
            XCTAssertEqual(dnA.load(fromByteOffset: slot * dnExpertBytes, as: UInt8.self), UInt8(0x70 + e))
            XCTAssertEqual(guB.load(fromByteOffset: slot * guExpertBytes, as: UInt8.self), 0)
            XCTAssertEqual(dnB.load(fromByteOffset: slot * dnExpertBytes, as: UInt8.self), 0)
        }

        let plan1 = try streamer.buildPrefetchPlan(bankIndex: 1)
        XCTAssertEqual(plan1.stagedCount, coldE)
        XCTAssertEqual(plan1.slotMap, [0, 1, 2, 3, 4, 5])
        try streamer.executeBatch(guBatch: plan1.guBatch, downBatch: plan1.downBatch)
        for slot in 0..<coldE {
            let e = resE + slot
            XCTAssertEqual(guB.load(fromByteOffset: slot * guExpertBytes, as: UInt8.self), UInt8(0x20 + e))
            XCTAssertEqual(dnB.load(fromByteOffset: slot * dnExpertBytes, as: UInt8.self), UInt8(0x70 + e))
        }
    }

    private func writeFusedQWP1(
        at url: URL, guPayload: Data, dnPayload: Data,
        totalE: Int, inter: Int, hidden: Int,
        guExpertBytes: Int, dnExpertBytes: Int
    ) throws {
        var fileBytes = Data("QWP1".utf8)
        fileBytes.append(Data(repeating: 0, count: 60))
        var entries: [String: [String: Any]] = [:]
        for (name, shape, payload, eBytes) in [
            ("model.layers.0.mlp.experts.gate_up_proj", [totalE, 2 * inter, hidden], guPayload, guExpertBytes),
            ("model.layers.0.mlp.experts.down_proj", [totalE, hidden, inter], dnPayload, dnExpertBytes),
        ] {
            let pad = (64 - (fileBytes.count % 64)) % 64
            if pad > 0 { fileBytes.append(Data(repeating: 0, count: pad)) }
            let off = fileBytes.count
            fileBytes.append(payload)
            entries[name] = ["shape": shape, "hq4_off": off, "experts": totalE, "e_hq4": eBytes]
        }
        let hdr = try JSONSerialization.data(
            withJSONObject: ["version": 2, "provenance": [:], "tensors": entries],
            options: [.sortedKeys]
        )
        var hdrLenLE = UInt64(hdr.count).littleEndian
        withUnsafeBytes(of: &hdrLenLE) { (raw: UnsafeRawBufferPointer) in
            fileBytes.replaceSubrange(4..<12, with: raw)
        }
        fileBytes.append(hdr)
        try fileBytes.write(to: url)
    }
}
