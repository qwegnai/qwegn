// QWVisionOnDemandTests.swift — Tests for Wave 4.1 arbitrated turn-scoped on-demand vision:
// 0 B post-turn unload before generate, single load across multi-image turns, warm prefix
// eviction, injectable availableMemoryProvider -> HTTP 507, and --no-load-vision refusal.
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
import QWCore
import QWEngine
import QWMM
import QWToken
import QWVision
@testable import QWServer

final class QWVisionOnDemandTests: XCTestCase {
    private static func makeMinimalTokenizer() throws -> QWTokenizer {
        var vocab: [String: Int] = [:]
        var nextId = 0
        var n = 0
        for b in 0..<256 {
            let printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
            let sc = printable ? Unicode.Scalar(UInt8(b)) : Unicode.Scalar(0x100 + n)!
            if !printable { n += 1 }
            if b == 0xC0 || b == 0xC1 || b >= 0xF5 { continue }
            vocab[String(sc)] = nextId
            nextId += 1
        }
        let added: [[String: Any]] = [
            ["id": 248044, "content": "<|endoftext|>", "special": true],
            ["id": 248045, "content": "<|im_start|>", "special": true],
            ["id": 248046, "content": "<|im_end|>", "special": true],
            ["id": 248053, "content": "<|vision_start|>", "special": true],
            ["id": 248054, "content": "<|vision_end|>", "special": true],
            ["id": 248056, "content": "<|image_pad|>", "special": true],
        ]
        let preRegex = "[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|\\s+"
        let root: [String: Any] = [
            "added_tokens": added,
            "model": ["type": "BPE", "vocab": vocab, "merges": []],
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Split", "pattern": ["Regex": preRegex], "behavior": "Isolated", "invert": false],
                    ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false],
                ],
            ],
        ]
        return try QWTokenizer(json: try JSONSerialization.data(withJSONObject: root))
    }

    private static func makeVLMDescriptor(hidden: Int = 16) -> QWModelDescriptor {
        QWModelDescriptor(
            family: .qwen38Dense, modelType: "qwen3_5", capabilities: [.vision],
            hidden: hidden, vocab: 248320, denseIntermediate: 64, numLayers: 1,
            layerTypes: ["full_attention"], fullAttentionInterval: 1, rmsEps: 1e-6,
            maxPositionEmbeddings: 4096, qHeads: 4, kvHeads: 2, headDim: 4,
            attnOutputGate: false, partialRotaryFactor: 1.0, ropeTheta: 1e6,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil, numExperts: 0,
            expertsPerTok: 0, moeIntermediate: 0, sharedExpertIntermediate: 0,
            expertGateType: nil, hcCount: 1, hcLowrank: 0, gdnQKHeads: 0,
            gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0,
            gdnConvKernel: 0, pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil, mtpLayers: 0,
            mtpUseDedicatedEmbeddings: false, eosTokenId: 248044, visDepth: 1
        )
    }

    private static func makeTinyVisionWeights(outHidden: Int = 16) throws -> QWVisionWeights {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-tiny-vis-od-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let d = 1152, mlp = 4304
        var tensors: [(String, [Int])] = [
            ("model.visual.pos_embed.weight", [2304, d]),
            ("model.visual.patch_embed.proj.weight", [d, 3, 2, 16, 16]),
            ("model.visual.patch_embed.proj.bias", [d]),
            ("model.visual.merger.norm.weight", [d]),
            ("model.visual.merger.norm.bias", [d]),
            ("model.visual.merger.linear_fc1.weight", [4608, 4608]),
            ("model.visual.merger.linear_fc1.bias", [4608]),
            ("model.visual.merger.linear_fc2.weight", [outHidden, 4608]),
            ("model.visual.merger.linear_fc2.bias", [outHidden]),
            ("model.visual.blocks.0.norm1.weight", [d]),
            ("model.visual.blocks.0.norm1.bias", [d]),
            ("model.visual.blocks.0.norm2.weight", [d]),
            ("model.visual.blocks.0.norm2.bias", [d]),
            ("model.visual.blocks.0.attn.qkv.weight", [3 * d, d]),
            ("model.visual.blocks.0.attn.qkv.bias", [3 * d]),
            ("model.visual.blocks.0.attn.proj.weight", [d, d]),
            ("model.visual.blocks.0.attn.proj.bias", [d]),
            ("model.visual.blocks.0.mlp.linear_fc1.weight", [mlp, d]),
            ("model.visual.blocks.0.mlp.linear_fc1.bias", [mlp]),
            ("model.visual.blocks.0.mlp.linear_fc2.weight", [d, mlp]),
            ("model.visual.blocks.0.mlp.linear_fc2.bias", [d]),
        ]
        tensors.sort { $0.0 < $1.0 }
        var headerObj: [String: Any] = [:]
        var offset = 0
        for (name, shape) in tensors {
            let bytes = shape.reduce(1, *) * 2
            headerObj[name] = ["dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + bytes]]
            offset += bytes
        }
        let hdrData = try JSONSerialization.data(withJSONObject: headerObj)
        var fileData = Data(count: 8 + hdrData.count + offset)
        var hdrLen = UInt64(hdrData.count).littleEndian
        withUnsafeBytes(of: &hdrLen) { (raw: UnsafeRawBufferPointer) in fileData.replaceSubrange(0..<8, with: raw) }
        fileData.replaceSubrange(8..<(8 + hdrData.count), with: hdrData)
        try fileData.write(to: tmp.appendingPathComponent("model.safetensors"))
        return try QWVisionWeights(dir: tmp.path)
    }

    private static func makeSolidPngDataUri(r: UInt8, g: UInt8, b: UInt8, width: Int = 32, height: Int = 32) throws -> String {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        for i in 0..<(width * height) {
            bytes[i * 4 + 0] = r
            bytes[i * 4 + 1] = g
            bytes[i * 4 + 2] = b
            bytes[i * 4 + 3] = 255
        }
        // Stamp a unique 4-byte nonce into pixel 0 so repeated test runs never hit the LRU cache.
        var nonce = UUID().uuid
        withUnsafeBytes(of: &nonce) { raw in
            bytes[0] = raw[0]
            bytes[1] = raw[1]
            bytes[2] = raw[2]
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        let cg = try XCTUnwrap(CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let out = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, cg, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return "data:image/png;base64," + (out as Data).base64EncodedString()
    }

    private static func makeSyntheticPackDir(name: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-vis-od-pack-\(UUID().uuidString)", isDirectory: true)
            .appendingPathComponent(name, isDirectory: true)
        let assets = dir.appendingPathComponent("assets", isDirectory: true)
        try FileManager.default.createDirectory(at: assets, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "qwen3_5",
            "hidden_size": 256,
            "intermediate_size": 512,
            "vocab_size": 248320,
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "full_attention_interval": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 1.0,
            "rope_parameters": [
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [11, 11, 10]
            ],
            "eos_token_id": 248044,
            "vision_config": [
                "depth": 1,
                "hidden_size": 1152,
                "num_heads": 16,
                "intermediate_size": 4304,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "num_position_embeddings": 2304,
                "out_hidden_size": 256
            ]
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: assets.appendingPathComponent("config.json"))
        try Data("{% for m in messages %}{{ m.content }}{% endfor %}".utf8)
            .write(to: assets.appendingPathComponent("chat_template.jinja"))
        try Data("{}".utf8).write(to: assets.appendingPathComponent("tokenizer.json"))
        try Data("QWP1".utf8).write(to: dir.appendingPathComponent("model.qwp"))
        return dir
    }

    func testOnDemandTurnLoadsOnceForThreeImagesUnloadsToZeroBeforeGenerateAndReportsModelMetadata() async throws {
        let packDir = try Self.makeSyntheticPackDir(name: "VLM-OnDemand")
        defer { try? FileManager.default.removeItem(at: packDir.deletingLastPathComponent()) }
        let settingsURL = packDir.deletingLastPathComponent().appendingPathComponent("settings.json")
        try QWSettingsManager.shared.saveSettings(
            QWServerSettings(modelPackPath: packDir.path, modelName: "VLM-OnDemand", loadVision: false),
            to: settingsURL
        )

        let loadCountBox = LockedStateBox(0)
        let visionBackend = try QWVisionOnDemandBackend(
            source: .custom {
                loadCountBox.set(loadCountBox.get() + 1)
                return try Self.makeTinyVisionWeights(outHidden: 16)
            },
            keepResident: false,
            allowOnDemand: true
        )
        XCTAssertFalse(visionBackend.isLoaded)
        XCTAssertEqual(visionBackend.residentBytes, 0)

        let desc = Self.makeVLMDescriptor(hidden: 16)
        let tok = try Self.makeMinimalTokenizer()
        let tpl = try QWChatTemplate(
            source: "{% for m in messages %}{{ m.content }}{% endfor %}"
        )
        let loadedDuringGenerateBox = LockedStateBox(true)
        let bytesDuringGenerateBox = LockedStateBox(-1)
        let spansDuringGenerateBox = LockedStateBox(0)
        let modelBackend = StubModelBackend(
            descriptor: desc,
            visionBackend: visionBackend,
            capabilities: [.vision],
            supportsTokenConstraints: false,
            onGenerate: { req, _, onToken, _ in
                loadedDuringGenerateBox.set(visionBackend.isLoaded)
                bytesDuringGenerateBox.set(visionBackend.residentBytes)
                spansDuringGenerateBox.set(req.visualSpans.count)
                _ = onToken?(2)
                return QWModelCompletionMetrics(
                    tokens: [2, desc.eosTokenId], prefillSec: 0.005, decodeSec: 0.005,
                    firstTokenSec: 0.005, activeContextCapacity: 4096
                )
            }
        )
        let port = 19141
        let cfg = QWEngineLifecycleActor.Config(
            packPath: packDir.path, modelName: "VLM-OnDemand", host: "127.0.0.1", port: port, loadVision: false
        )
        let actor = QWEngineLifecycleActor(
            config: cfg,
            logger: QWServerLogger(level: .none),
            configPath: settingsURL.path,
            load: { _, _, _ in QWEngineLifecycleActor.LoadedState(modelBackend: modelBackend, tokenizer: tok, chatTemplate: tpl) }
        )
        _ = try await actor.loadExplicit()

        let discovered = [QWServerSettings.DiscoveredModel(
            name: "VLM-OnDemand", packPath: packDir.path, family: "qwen3.8-dense",
            nativeWindow: 4096, supported: true, capabilities: ["vision"], hasVision: true
        )]
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: port, logger: QWServerLogger(level: .none),
            finderRevealRunner: nil, modelCatalogScanner: { discovered }, settingsFileURL: settingsURL
        )
        try server.start()
        defer { server.stop() }
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!

        // Idle VLM must advertise vision_available=true, vision_resident=false on /v1/models and "vision" on /api/show.
        let (modelsData, modelsResp) = try await URLSession.shared.data(from: baseURL.appendingPathComponent("v1/models"))
        XCTAssertEqual((modelsResp as? HTTPURLResponse)?.statusCode, 200)
        let modelsJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: modelsData) as? [String: Any])
        let firstModel = try XCTUnwrap((modelsJSON["data"] as? [[String: Any]])?.first)
        XCTAssertEqual(firstModel["vision_available"] as? Bool, true)
        XCTAssertEqual(firstModel["vision_resident"] as? Bool, false)
        XCTAssertEqual(firstModel["input_modalities"] as? [String], ["text", "image"])

        var showReq = URLRequest(url: baseURL.appendingPathComponent("api/show"))
        showReq.httpMethod = "POST"
        showReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        showReq.httpBody = Data("{\"model\":\"VLM-OnDemand\"}".utf8)
        let (showData, showResp) = try await URLSession.shared.data(for: showReq)
        XCTAssertEqual((showResp as? HTTPURLResponse)?.statusCode, 200)
        let showJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: showData) as? [String: Any])
        XCTAssertTrue((showJSON["capabilities"] as? [String])?.contains("vision") == true)

        // 3-image turn: ViT loads once across all 3 images and unloads to 0 B BEFORE generate runs.
        let img1 = try Self.makeSolidPngDataUri(r: 220, g: 20, b: 20)
        let img2 = try Self.makeSolidPngDataUri(r: 20, g: 220, b: 20)
        let img3 = try Self.makeSolidPngDataUri(r: 20, g: 20, b: 220)
        let chatPayload: [String: Any] = [
            "model": "VLM-OnDemand",
            "max_tokens": 4,
            "messages": [[
                "role": "user",
                "content": [
                    ["type": "image_url", "image_url": ["url": img1]],
                    ["type": "image_url", "image_url": ["url": img2]],
                    ["type": "image_url", "image_url": ["url": img3]],
                    ["type": "text", "text": "hi"]
                ]
            ]]
        ]
        var chatReq = URLRequest(url: baseURL.appendingPathComponent("v1/chat/completions"))
        chatReq.httpMethod = "POST"
        chatReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        chatReq.httpBody = try JSONSerialization.data(withJSONObject: chatPayload)
        let (chatData, chatResp) = try await URLSession.shared.data(for: chatReq)
        XCTAssertEqual((chatResp as? HTTPURLResponse)?.statusCode, 200, String(decoding: chatData, as: UTF8.self))
        XCTAssertEqual(loadCountBox.get(), 1, "3-image turn must load ViT exactly once")
        XCTAssertEqual(spansDuringGenerateBox.get(), 3)
        XCTAssertFalse(loadedDuringGenerateBox.get(), "transient ViT must unload before generate")
        XCTAssertEqual(bytesDuringGenerateBox.get(), 0)
        XCTAssertFalse(visionBackend.isLoaded)
        XCTAssertEqual(visionBackend.residentBytes, 0)

        // Starting resident (keepResident: true) with allowOnDemand: true and toggling off retains on-demand availability.
        let toggleBackend = try QWVisionOnDemandBackend(
            source: .custom { try Self.makeTinyVisionWeights(outHidden: 16) },
            keepResident: true,
            allowOnDemand: true
        )
        XCTAssertTrue(toggleBackend.isLoaded)
        try toggleBackend.setVisionLoaded(false)
        XCTAssertFalse(toggleBackend.isLoaded)
        XCTAssertTrue(toggleBackend.isVisionEnabled, "disabling resident pinning must preserve on-demand vision")
    }

    func testOnDemandVisionEvictsWarmPrefixesAndReturnsHTTP507WhenBelowBudget() async throws {
        let packDir = try Self.makeSyntheticPackDir(name: "VLM-MemGuard")
        defer { try? FileManager.default.removeItem(at: packDir.deletingLastPathComponent()) }
        let settingsURL = packDir.deletingLastPathComponent().appendingPathComponent("settings.json")
        try QWSettingsManager.shared.saveSettings(
            QWServerSettings(modelPackPath: packDir.path, modelName: "VLM-MemGuard", loadVision: false),
            to: settingsURL
        )

        let availBytesBox = LockedStateBox<Int>(4 * 1_073_741_824) // 4 GiB (< 512 MiB + 8 GiB reserve)
        let evictFreesMemoryBox = LockedStateBox(true)
        let visionBackend = try QWVisionOnDemandBackend(
            source: .custom { try Self.makeTinyVisionWeights(outHidden: 16) },
            keepResident: false,
            allowOnDemand: true,
            estimatedOnDemandBytes: 512 * 1_048_576,
            availableMemoryProvider: { availBytesBox.get() },
            osReserveBytes: 8 * 1_073_741_824
        )
        let desc = Self.makeVLMDescriptor(hidden: 16)
        let tok = try Self.makeMinimalTokenizer()
        let tpl = try QWChatTemplate(
            source: "{% for m in messages %}{{ m.content }}{% endfor %}"
        )
        let modelBackend = StubModelBackend(
            descriptor: desc,
            visionBackend: visionBackend,
            capabilities: [.vision],
            supportsTokenConstraints: false,
            onEvictIdleWarmPrefixes: { _ in
                if evictFreesMemoryBox.get() {
                    availBytesBox.set(12 * 1_073_741_824)
                    return (2, QWPrefixCacheState(isConfigured: true, warmBytes: 0, ssdBytes: 0, warmEntries: 0, ssdEntries: 0))
                }
                return (0, nil)
            },
            onGenerate: { _, _, onToken, _ in
                _ = onToken?(2)
                return QWModelCompletionMetrics(
                    tokens: [2, desc.eosTokenId], prefillSec: 0.005, decodeSec: 0.005,
                    firstTokenSec: 0.005, activeContextCapacity: 4096
                )
            }
        )
        let port = 19142
        let cfg = QWEngineLifecycleActor.Config(
            packPath: packDir.path, modelName: "VLM-MemGuard", host: "127.0.0.1", port: port, loadVision: false
        )
        let actor = QWEngineLifecycleActor(
            config: cfg,
            logger: QWServerLogger(level: .none),
            configPath: settingsURL.path,
            load: { _, _, _ in QWEngineLifecycleActor.LoadedState(modelBackend: modelBackend, tokenizer: tok, chatTemplate: tpl) }
        )
        _ = try await actor.loadExplicit()
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: port, logger: QWServerLogger(level: .none),
            finderRevealRunner: nil, modelCatalogScanner: { [] }, settingsFileURL: settingsURL
        )
        try server.start()
        defer { server.stop() }
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!

        // Case A: Warm prefix eviction reclaims enough UMA -> 200 OK & unloaded back to 0 B.
        let imgA = try Self.makeSolidPngDataUri(r: 100, g: 150, b: 200)
        var reqA = URLRequest(url: baseURL.appendingPathComponent("v1/chat/completions"))
        reqA.httpMethod = "POST"
        reqA.setValue("application/json", forHTTPHeaderField: "Content-Type")
        reqA.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": "VLM-MemGuard", "max_tokens": 4,
            "messages": [["role": "user", "content": [
                ["type": "image_url", "image_url": ["url": imgA]],
                ["type": "text", "text": "hi"]
            ]]]
        ])
        let (dataA, respA) = try await URLSession.shared.data(for: reqA)
        XCTAssertEqual((respA as? HTTPURLResponse)?.statusCode, 200, String(decoding: dataA, as: UTF8.self))
        XCTAssertEqual(modelBackend.idleEvictCutoffs.count, 1)
        XCTAssertFalse(visionBackend.isLoaded)

        // Case B: Still below budget after eviction -> HTTP 507 Insufficient Storage (OpenAI & Ollama).
        evictFreesMemoryBox.set(false)
        availBytesBox.set(2 * 1_073_741_824)
        let imgB = try Self.makeSolidPngDataUri(r: 50, g: 60, b: 70)
        var reqB = URLRequest(url: baseURL.appendingPathComponent("v1/chat/completions"))
        reqB.httpMethod = "POST"
        reqB.setValue("application/json", forHTTPHeaderField: "Content-Type")
        reqB.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": "VLM-MemGuard", "max_tokens": 4,
            "messages": [["role": "user", "content": [
                ["type": "image_url", "image_url": ["url": imgB]],
                ["type": "text", "text": "hi"]
            ]]]
        ])
        let (dataB, respB) = try await URLSession.shared.data(for: reqB)
        XCTAssertEqual((respB as? HTTPURLResponse)?.statusCode, 507)
        let bodyB = String(decoding: dataB, as: UTF8.self)
        XCTAssertTrue(bodyB.contains("insufficient_memory_for_vision"))
        XCTAssertEqual(
            QWHttpServer.ollamaErrorStatus(
                for: QWVisionError.insufficientMemoryForOnDemandVision(requiredBytes: 9 << 30, availableBytes: 2 << 30)
            ),
            507
        )
    }

    func testExplicitNoLoadVisionRefusesMultimodalAndHidesVisionCapability() async throws {
        let packDir = try Self.makeSyntheticPackDir(name: "VLM-Disabled")
        defer { try? FileManager.default.removeItem(at: packDir.deletingLastPathComponent()) }
        let settingsURL = packDir.deletingLastPathComponent().appendingPathComponent("settings.json")
        try QWSettingsManager.shared.saveSettings(
            QWServerSettings(modelPackPath: packDir.path, modelName: "VLM-Disabled", loadVision: false),
            to: settingsURL
        )

        let resolved = try QWServerConfigurationResolver.resolve(
            cliPack: packDir.path, cliLoadVision: false, cliIgnoreProfile: true, environment: [:]
        )
        let port = 19143
        let cfg = QWEngineLifecycleActor.Config(
            packPath: packDir.path, modelName: "VLM-Disabled", host: "127.0.0.1", port: port,
            loadVision: resolved.loadVision, sourceSummary: resolved.sourceSummary
        )
        XCTAssertTrue(cfg.visionDisabledExplicitly)

        let desc = Self.makeVLMDescriptor(hidden: 16)
        let tok = try Self.makeMinimalTokenizer()
        let tpl = try QWChatTemplate(source: "{% for m in messages %}{{ m.content }}{% endfor %}")
        let disabledVision = try QWVisionOnDemandBackend(
            source: .custom { try Self.makeTinyVisionWeights(outHidden: 16) },
            keepResident: false,
            allowOnDemand: false
        )
        let modelBackend = StubModelBackend(descriptor: desc, visionBackend: disabledVision, capabilities: [.vision])
        let actor = QWEngineLifecycleActor(
            config: cfg,
            logger: QWServerLogger(level: .none),
            configPath: settingsURL.path,
            load: { _, _, _ in QWEngineLifecycleActor.LoadedState(modelBackend: modelBackend, tokenizer: tok, chatTemplate: tpl) }
        )
        _ = try await actor.loadExplicit()

        let discovered = [QWServerSettings.DiscoveredModel(
            name: "VLM-Disabled", packPath: packDir.path, family: "qwen3.8-dense",
            nativeWindow: 4096, supported: true, capabilities: ["vision"], hasVision: true
        )]
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: port, logger: QWServerLogger(level: .none),
            finderRevealRunner: nil, modelCatalogScanner: { discovered }, settingsFileURL: settingsURL
        )
        try server.start()
        defer { server.stop() }
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!

        // /v1/models and /api/show must hide vision when --no-load-vision was passed.
        let (modelsData, _) = try await URLSession.shared.data(from: baseURL.appendingPathComponent("v1/models"))
        let modelsJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: modelsData) as? [String: Any])
        let firstModel = try XCTUnwrap((modelsJSON["data"] as? [[String: Any]])?.first)
        XCTAssertEqual(firstModel["vision_available"] as? Bool, false)
        XCTAssertEqual(firstModel["vision_resident"] as? Bool, false)
        XCTAssertEqual(firstModel["input_modalities"] as? [String], ["text"])

        var showReq = URLRequest(url: baseURL.appendingPathComponent("api/show"))
        showReq.httpMethod = "POST"
        showReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        showReq.httpBody = Data("{\"model\":\"VLM-Disabled\"}".utf8)
        let (showData, _) = try await URLSession.shared.data(for: showReq)
        let showJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: showData) as? [String: Any])
        XCTAssertFalse((showJSON["capabilities"] as? [String])?.contains("vision") == true)

        // Image turn must be refused with 400 mentioning --no-load-vision.
        let img = try Self.makeSolidPngDataUri(r: 10, g: 10, b: 10)
        var chatReq = URLRequest(url: baseURL.appendingPathComponent("v1/chat/completions"))
        chatReq.httpMethod = "POST"
        chatReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        chatReq.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": "VLM-Disabled", "max_tokens": 4,
            "messages": [["role": "user", "content": [
                ["type": "image_url", "image_url": ["url": img]],
                ["type": "text", "text": "hi"]
            ]]]
        ])
        let (chatData, chatResp) = try await URLSession.shared.data(for: chatReq)
        XCTAssertEqual((chatResp as? HTTPURLResponse)?.statusCode, 400)
        XCTAssertTrue(String(decoding: chatData, as: UTF8.self).contains("--no-load-vision"))
    }
}
