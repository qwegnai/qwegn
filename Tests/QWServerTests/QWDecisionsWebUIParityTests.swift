// QWDecisionsWebUIParityTests.swift — WebUI /ui?tab=decisions workbench, XSS, JSContext & HTTP parity tests.

import Foundation
import JavaScriptCore
import XCTest
import QWCore
import QWDecision
import QWToken
@testable import QWServer

final class QWDecisionsWebUIParityTests: XCTestCase {
    private static func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static func readResource(_ rel: String) throws -> String {
        try String(contentsOf: repoRoot().appendingPathComponent("Sources/Apps/QWServer/Resources/\(rel)"), encoding: .utf8)
    }

    func testWebUIResourcesContainDecisionsTabAndStayWithinLimits() throws {
        let html = try Self.readResource("controlbar.html")
        for token in [
            "id=\"nav-tab-decisions\"",
            "id=\"view-decisions\"",
            "id=\"decisions-workbench-host\"",
            "id=\"decision-telemetry-card\"",
            "id=\"chat-sidecar-badge\"",
            "/ui/css/decisions.css",
            "/ui/js/decisions-views.js",
            "/ui/js/decisions.js",
        ] {
            XCTAssertTrue(html.contains(token), "controlbar.html missing \(token)")
        }

        let files = [
            "controlbar.html",
            "css/decisions.css",
            "js/decisions-views.js",
            "js/decisions.js",
            "js/state.js",
            "js/settings.js",
            "js/dashboard.js",
            "js/chat.js",
            "js/actions.js",
        ]
        for f in files {
            let text = try Self.readResource(f)
            let lines = text.split(separator: "\n", omittingEmptySubsequences: false).count
            XCTAssertLessThanOrEqual(lines, 800, "\(f) exceeds 800-line ceiling (\(lines))")
            XCTAssertFalse(text.contains("https" + "://"), "\(f) must remain 100% offline (no external CDN URLs)")
        }

        let chatJS = try Self.readResource("js/chat.js")
        XCTAssertTrue(chatJS.contains("x-qwegn-decision-route"), "chat.js must read X-Qwegn-Decision-Route header")

        let settingsJS = try Self.readResource("js/settings.js")
        for settingKey in [
            "value=\"auto\"",
            "data-setting=\"decisionModelPackPath\"",
            "data-setting=\"decisionComputeUnit\"",
            "data-setting-bool=\"decisionLoadVision\"",
            "data-setting=\"decisionDefaultScoreReadout\"",
            "data-setting=\"decisionDefaultTruncation\"",
            "data-setting-bool=\"decisionAlwaysEmitBox\"",
        ] {
            XCTAssertTrue(settingsJS.contains(settingKey), "settings.js missing \(settingKey)")
        }
    }

    func testDecisionsJSContextSwitchTabXSSBarsSpansAndBoxes() throws {
        let ctx = try XCTUnwrap(JSContext())
        var jsError: String?
        ctx.exceptionHandler = { _, exc in jsError = exc?.toString() ?? "JS error" }

        ctx.evaluateScript("""
        var elems = {};
        function mkEl(id) {
          var cls = new Set(id === "view-decisions" ? ["hidden"] : []);
          return {
            id: id,
            innerHTML: "",
            textContent: "",
            classList: {
              add: function(c){ cls.add(c); },
              remove: function(c){ cls.delete(c); },
              toggle: function(c, f){ if (f) cls.add(c); else cls.delete(c); },
              contains: function(c){ return cls.has(c); }
            },
            _cls: cls
          };
        }
        elems["nav-tab-monitor"] = mkEl("nav-tab-monitor");
        elems["nav-tab-decisions"] = mkEl("nav-tab-decisions");
        elems["view-monitor"] = mkEl("view-monitor");
        elems["view-decisions"] = mkEl("view-decisions");
        var replacedUrl = "";
        var window = {
          location: { origin: "http://127.0.0.1:8080", href: "http://127.0.0.1:8080/ui" },
          history: { replaceState: function(_a, _b, u){ replacedUrl = u; } }
        };
        function URL(u) {
          this.searchParams = { set: function(k, v){ replacedUrl = u.split("?")[0] + "?" + k + "=" + v; } };
          this.toString = function(){ return replacedUrl || u; };
        }
        var document = {
          getElementById: function(id){ return elems[id] || null; },
          querySelectorAll: function(){ return [elems["view-monitor"], elems["view-decisions"]]; },
          addEventListener: function(){}
        };
        function loadDiscoveredModels(){}
        function initLogStream(){}
        function closeLogStream(){}
        function loadLiveSettings(){}
        function fetch(){ return Promise.resolve({ ok: false }); }
        function escapeHtml(raw) {
          return String(raw === undefined || raw === null ? "" : raw)
            .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
            .replace(/\\"/g, "&quot;").replace(/'/g, "&#39;");
        }
        """)
        XCTAssertNil(jsError, "JS stub setup error: \(jsError ?? "")")

        let stateJS = try Self.readResource("js/state.js")
        let decViewsJS = try Self.readResource("js/decisions-views.js")
        let decJS = try Self.readResource("js/decisions.js")
        ctx.evaluateScript(stateJS)
        ctx.evaluateScript(decViewsJS)
        ctx.evaluateScript(decJS)
        XCTAssertNil(jsError, "JS load error: \(jsError ?? "")")

        let check = ctx.evaluateScript("""
        (() => {
          switchTab("decisions");
          const tabActive = elems["nav-tab-decisions"].classList.contains("is-active");
          const paneVisible = !elems["view-decisions"].classList.contains("hidden");
          const stateText = "Patient has <script>bad()</script> fever now.";
          const resp = {
            model: "d1-2B<img onerror=alert(1)>",
            backend: "metal4",
            usage: { latencyMs: 5.25, promptTokens: 42 },
            answers: [
              {
                name: "tier<xss>",
                kind: "choice",
                choice: "urgent",
                confidence: 0.88,
                probs: [{ key: "urgent", value: 0.88 }, { key: "routine", value: 0.12 }]
              },
              {
                name: "symptom",
                kind: "read",
                text: "fever",
                confidence: 0.55,
                span: { lowerBound: 35, upperBound: 40 }
              },
              {
                name: "bbox",
                kind: "boxes",
                confidence: 0.91,
                boxes: [{ left: 0.1, top: 0.2, right: 0.5, bottom: 0.8, confidence: 0.91, found: 0.95 }]
              }
            ]
          };
          const imgUri = "data:image/png;base64,iVBORw0KGgo=";
          const html = renderDecisionResultsHTML(resp, stateText, [imgUri]);
          const payload = buildDecisionRequestPayload(decisionWorkbenchState);
          const sn = buildDecisionSnippets(payload, "http://127.0.0.1:8080");
          return { tabActive, paneVisible, replacedUrl, html, curlDecisions: sn.curlDecisions, hermesMcp: sn.hermesMcp };
        })()
        """)?.toDictionary()
        XCTAssertNil(jsError, "JS eval error: \(jsError ?? "")")

        XCTAssertEqual(check?["tabActive"] as? Bool, true)
        XCTAssertEqual(check?["paneVisible"] as? Bool, true)
        XCTAssertEqual(check?["replacedUrl"] as? String, "http://127.0.0.1:8080/ui?tab=decisions")

        let rendered = try XCTUnwrap(check?["html"] as? String)
        XCTAssertFalse(rendered.contains("<script>"), "raw <script> must be escaped")
        XCTAssertTrue(rendered.contains("&lt;script&gt;bad()&lt;/script&gt;"))
        XCTAssertTrue(rendered.contains("Acting"))
        XCTAssertTrue(rendered.contains("Fail-Open"))
        XCTAssertTrue(rendered.contains("dec-prob-row"))
        XCTAssertTrue(rendered.contains("<mark class=\"dec-span-mark\">fever</mark>"))
        XCTAssertTrue(rendered.contains("<svg class=\"dec-box-svg\""))
        XCTAssertTrue(rendered.contains("<rect x=\"100.0\" y=\"200.0\""))

        let curl = try XCTUnwrap(check?["curlDecisions"] as? String)
        let mcp = try XCTUnwrap(check?["hermesMcp"] as? String)
        XCTAssertTrue(curl.contains("/v1/decisions"))
        XCTAssertTrue(mcp.contains("hermes mcp add"))
        XCTAssertFalse(curl.contains("https" + "://"))
        XCTAssertFalse(mcp.contains("https" + "://"))

        let capCheck = ctx.evaluateScript("""
        (() => {
          elems["decisions-workbench-host"] = mkEl("decisions-workbench-host");
          elems["dec-sidecar-banner"] = mkEl("dec-sidecar-banner");
          elems["dec-snippets-host"] = mkEl("dec-snippets-host");
          elems["decision-telemetry-card"] = mkEl("decision-telemetry-card");
          decisionWorkbenchState.sidecarStatus = {
            loaded: true,
            model_name: "Nemotron-3.5-Decision-8B-QWP_8",
            backend_kind: "metal4",
            max_context_length: 131072,
            vision_enabled: false,
            capabilities: {
              supportedKinds: ["noul", "choice", "score"],
              supportsIsolatedPacking: true,
              supportsCoupledPacking: true,
              hasVision: false,
              hasStatePointer: false,
              hasGridReadout: false,
              isCoreAIBundle: false,
              maxInputTokens: 131072,
              maxQuestionsPerRead: 32,
              maxCandidatesPerRead: 64,
              maxOptionsByKind: { choice: 32, score: 16 },
              defaultLayout: "auto",
              defaultTruncation: "error",
              archetypeLabel: "packedIsolated"
            }
          };
          applyDecisionPreset("paper_audit");
          const wbHtml = elems["decisions-workbench-host"].innerHTML;
          const payload = buildDecisionRequestPayload(decisionWorkbenchState);
          const sn = buildDecisionSnippets(payload, "http://127.0.0.1:8080");
          renderDecisionTelemetryCard({
            facts: {
              decisionSidecarLoaded: true,
              decisionSidecarModel: "Nemotron-3.5-Decision-8B-QWP_8",
              decisionSidecarBackend: "metal4",
              decisionSidecarArchetype: "packedIsolated",
              decisionSidecarMaxContext: 131072,
              decisionSidecarPromptTokens: 131072,
              decisionSidecarVision: false
            }
          });
          return {
            wbHtml,
            telHtml: elems["decision-telemetry-card"].innerHTML,
            layout: payload.layout,
            antiBias: payload.anti_bias,
            truncation: payload.truncation,
            cliDecide: sn.cliDecide
          };
        })()
        """)?.toDictionary()
        XCTAssertNil(jsError, "Capability JS eval error: \(jsError ?? "")")
        let wbHtml = try XCTUnwrap(capCheck?["wbHtml"] as? String)
        XCTAssertTrue(wbHtml.contains("Layout: Throughput"))
        XCTAssertTrue(wbHtml.contains("anti_bias"))
        XCTAssertTrue(wbHtml.contains("box (unsupported)"))
        XCTAssertTrue(wbHtml.contains("Active sidecar is text-only"))
        XCTAssertEqual(capCheck?["layout"] as? String, "throughput")
        XCTAssertEqual(capCheck?["antiBias"] as? Bool, true)
        XCTAssertEqual(capCheck?["truncation"] as? String, "error")
        XCTAssertTrue((capCheck?["cliDecide"] as? String)?.contains("qwg decide --server") == true)
        let telHtml = try XCTUnwrap(capCheck?["telHtml"] as? String)
        XCTAssertTrue(telHtml.contains("128K ctx"))
        XCTAssertTrue(telHtml.contains("128K tok"))
        XCTAssertTrue(telHtml.contains("Packed"))
    }

    func testLiveHTTPServerServesDecisionsAssetsAndDashboardFacts() async throws {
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
        for w in ["yes", "no"] where vocab[w] == nil {
            vocab[w] = nextId
            nextId += 1
        }
        let backendVocabSize = max(nextId, 4)
        let preRegex = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|\\p{N}{1,3}| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
        let root: [String: Any] = [
            "model": [
                "type": "BPE",
                "vocab": vocab,
                "merges": [] as [[String]],
            ],
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Split", "pattern": ["Regex": preRegex], "behavior": "Isolated", "invert": false],
                    ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false],
                ],
            ],
            "normalizer": ["type": "NFC"],
        ]
        let tok = try QWTokenizer(json: JSONSerialization.data(withJSONObject: root))
        let loader: QWEngineLifecycleActor.DecisionRunnerLoader = { packPath, computeUnit, _, _, _ in
            let backend = StubDecisionBackend(
                decisionConfig: QWDecisionModelConfig.synthesizedVerbalizer(vocabSize: backendVocabSize),
                maxContextLength: 2048
            ) { request in
                let outs = request.slots.map { slot in
                    var map: [Int: Float] = [:]
                    for grp in slot.candidateTokenGroups {
                        if let tid = grp.first { map[tid] = Float(tid % 5) }
                    }
                    return QWDecisionSlotOutput(tokenLogits: map)
                }
                return QWDecisionBackendOutput(slotOutputs: outs, promptTokens: 16, latencyMs: 4.2)
            }
            return QWLoadedDecisionSidecar(
                runner: QWDecisionRunner(tokenizer: tok, backend: backend),
                modelName: "d1-mock-sidecar",
                packPath: packPath,
                backendKind: "metal4",
                computeUnit: computeUnit.rawValue,
                estimatedBytes: 256 << 20
            )
        }

        let port = 19148
        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(packPath: "/dummy/primary.qwp", modelName: "primary", host: "127.0.0.1", port: port),
            logger: QWServerLogger(level: .none),
            decisionLoader: loader
        )
        let settingsDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-dec-webui-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: settingsDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: settingsDir) }
        let settingsURL = settingsDir.appendingPathComponent("settings.json")
        let server = QWHttpServer(
            actor: actor,
            host: "127.0.0.1",
            port: port,
            logger: QWServerLogger(level: .none),
            settingsFileURL: settingsURL
        )
        try server.start()
        defer { server.stop() }

        let base = URL(string: "http://127.0.0.1:\(port)")!
        for (path, expectedSubstr) in [
            ("/ui", "nav-tab-decisions"),
            ("/ui/css/decisions.css", ".dec-box-stage"),
            ("/ui/js/decisions-views.js", "DECISION_WORKBENCH_PRESETS"),
            ("/ui/js/decisions.js", "renderDecisionResultsHTML"),
        ] {
            let (data, resp) = try await URLSession.shared.data(from: base.appendingPathComponent(path))
            XCTAssertEqual(try XCTUnwrap(resp as? HTTPURLResponse).statusCode, 200)
            let body = String(decoding: data, as: UTF8.self)
            XCTAssertTrue(body.contains(expectedSubstr), "\(path) missing \(expectedSubstr)")
        }

        setenv("QWG_ALLOW_UNREGISTERED_MODEL_PATHS", "1", 1)
        defer { unsetenv("QWG_ALLOW_UNREGISTERED_MODEL_PATHS") }
        var loadReq = URLRequest(url: base.appendingPathComponent("/v1/decisions/model/load"))
        loadReq.httpMethod = "POST"
        loadReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        loadReq.httpBody = try JSONSerialization.data(withJSONObject: ["pack_path": "/tmp/mock-sidecar", "compute_unit": "metal"])
        let (_, loadResp) = try await URLSession.shared.data(for: loadReq)
        XCTAssertEqual(try XCTUnwrap(loadResp as? HTTPURLResponse).statusCode, 200)

        let (dashData, dashResp) = try await URLSession.shared.data(from: base.appendingPathComponent("/v1/dashboard"))
        XCTAssertEqual(try XCTUnwrap(dashResp as? HTTPURLResponse).statusCode, 200)
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let vm = try decoder.decode(QWDashboardViewModel.self, from: dashData)
        XCTAssertEqual(vm.facts?.decisionSidecarLoaded, true)
        XCTAssertEqual(vm.facts?.decisionSidecarModel, "d1-mock-sidecar")
        XCTAssertEqual(vm.facts?.decisionSidecarBackend, "metal4")
        XCTAssertEqual(vm.facts?.decisionSidecarBytes, 256 << 20)
        XCTAssertEqual(vm.facts?.decisionSidecarStatus, "loaded")
    }

    func testBicameralSpineAndRoleAwareSwitchModalInJSContext() throws {
        let html = try Self.readResource("controlbar.html")
        for tok in ["hero-dual-grid", "monitor-strip-grid", "context-strip-card", "trace-panel", "hw-panel", "openSwitchModelModal('primary')"] {
            XCTAssertTrue(html.contains(tok), "controlbar.html missing bicameral spine token '\(tok)'")
        }

        let ctx = try XCTUnwrap(JSContext())
        var jsError: String?
        ctx.exceptionHandler = { _, exc in jsError = exc?.toString() ?? "JS error" }
        ctx.evaluateScript("""
        var elems = {};
        function mkEl(id) { return { id: id, innerHTML: "", textContent: "", hidden: false, dataset: {} }; }
        elems["decision-telemetry-card"] = mkEl("decision-telemetry-card");
        var document = { getElementById: function(id){ return elems[id] || null; }, addEventListener: function(){} };
        var discoveredModelsList = [
          { name: "Qwen3.8-27B-QWP_4", packPath: "/m/qwen", supported: true, isDecisionCapable: false, nativeWindow: 1048576, sizeBytes: 18 * 1073741824, hasVision: false },
          { name: "Nemotron-3.5-Decision-8B-QWP_8", packPath: "/m/nemotron", supported: true, isDecisionCapable: true, decisionArchetype: "packedIsolated", nativeWindow: 131072, sizeBytes: 10 * 1073741824, hasVision: false }
        ];
        var publishedModel = {
          lifecycle: { phase: "unloaded" },
          facts: {
            physicalMemoryGB: 128,
            decisionSidecarLoaded: false,
            decisionSidecarStatus: "unloaded",
            decisionSidecarConfiguredModel: "Nemotron-3.5-Decision-8B-QWP_8"
          },
          cards: []
        };
        function escapeHtml(raw) {
          return String(raw ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
        }
        function groupCards(m, g) { return (m.cards || []).filter(function(c){ return String(c.id || "").split(".")[0] === g; }); }
        """)
        ctx.evaluateScript(try Self.readResource("js/decisions-views.js"))
        ctx.evaluateScript(try Self.readResource("js/decisions.js"))
        ctx.evaluateScript(try Self.readResource("js/actions.js"))
        XCTAssertNil(jsError, "JS load error: \(jsError ?? "")")

        let modalCheck = ctx.evaluateScript("""
        (() => {
          renderDecisionTelemetryCard(publishedModel);
          const unloadedHtml = elems["decision-telemetry-card"].innerHTML;
          const decView = buildSwitchModelModalContent("decision");
          const priView = buildSwitchModelModalContent("primary");
          return {
            unloadedHidden: elems["decision-telemetry-card"].hidden,
            unloadedHtml,
            decList: decView.listHtml,
            priList: priView.listHtml
          };
        })()
        """)?.toDictionary()
        XCTAssertNil(jsError, "JS eval error: \(jsError ?? "")")
        XCTAssertEqual(modalCheck?["unloadedHidden"] as? Bool, false)
        let unloadedHtml = try XCTUnwrap(modalCheck?["unloadedHtml"] as? String)
        XCTAssertTrue(unloadedHtml.contains("Nemotron-3.5-Decision-8B-QWP_8"))
        XCTAssertTrue(unloadedHtml.contains("Switch…"))
        XCTAssertTrue(unloadedHtml.contains("Load"))
        let decList = try XCTUnwrap(modalCheck?["decList"] as? String)
        XCTAssertTrue(decList.contains("Nemotron-3.5-Decision-8B-QWP_8"))
        XCTAssertFalse(decList.contains("Qwen3.8-27B-QWP_4"))
        XCTAssertTrue(decList.contains("data-persist-decision=\"true\""))
        XCTAssertTrue(decList.contains("Fits"))
        let priList = try XCTUnwrap(modalCheck?["priList"] as? String)
        XCTAssertTrue(priList.contains("Qwen3.8-27B-QWP_4"))
        XCTAssertFalse(priList.contains("Nemotron-3.5-Decision-8B-QWP_8"))
    }

    func testQAPolishModelsHubFallbackAndContextFormatting() throws {
        let ctx = try XCTUnwrap(JSContext())
        var jsError: String?
        ctx.exceptionHandler = { _, exc in jsError = exc?.toString() ?? "JS error" }
        ctx.evaluateScript("""
        var elems = {};
        function mkEl(id) { return { id: id, innerHTML: "", textContent: "", hidden: false, dataset: {}, value: "" }; }
        elems["decision-telemetry-card"] = mkEl("decision-telemetry-card");
        elems["models-cards-grid"] = mkEl("models-cards-grid");
        elems["models-search"] = mkEl("models-search");
        var document = {
          getElementById: function(id){ return elems[id] || null; },
          querySelector: function(){ return null; },
          querySelectorAll: function(){ return []; },
          addEventListener: function(){}
        };
        var discoveredModelsList = [
          { name: "Qwen3.8-27B-QWP_4", packPath: "/m/qwen", supported: true, isDecisionCapable: false, nativeWindow: 1048576, sizeBytes: 18 * 1073741824, hasVision: false },
          { name: "Nemotron-3.5-Decision-8B-QWP_8", packPath: "/m/nemotron", supported: true, isDecisionCapable: true, decisionArchetype: "packedIsolated", nativeWindow: 131072, sizeBytes: 10 * 1073741824, hasVision: false }
        ];
        var discoveredDraftersList = [];
        var publishedModel = null;
        function escapeHtml(raw) {
          return String(raw ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
        }
        function middleTruncate(s, n) { return String(s || "").slice(0, n); }
        function groupCards(m, g) { return (m.cards || []).filter(function(c){ return String(c.id || "").split(".")[0] === g; }); }
        """)
        ctx.evaluateScript(try Self.readResource("js/decisions-views.js"))
        ctx.evaluateScript(try Self.readResource("js/decisions.js"))
        ctx.evaluateScript(try Self.readResource("js/models-hub.js"))
        XCTAssertNil(jsError, "JS load error: \(jsError ?? "")")

        let qaCheck = ctx.evaluateScript("""
        (() => {
          const dec128k = formatCompactDecisionTokens(128000);
          const bin128k = formatCompactDecisionTokens(131072);
          const uncfgModel = { lifecycle: { phase: "unloaded" }, facts: { decisionSidecarLoaded: false, decisionSidecarStatus: "unloaded", physicalMemoryGB: 128 }, cards: [] };
          renderDecisionTelemetryCard(uncfgModel);
          const uncfgHtml = elems["decision-telemetry-card"].innerHTML;
          const zeroReqLoaded = { lifecycle: { phase: "unloaded" }, facts: { decisionSidecarLoaded: true, decisionSidecarModel: "Nemotron-3.5-Decision-8B-QWP_8", decisionSidecarBytes: 10587000000, decisionSidecarTotalRequests: 0, decisionSidecarMeanLatencyMs: null }, cards: [] };
          publishedModel = zeroReqLoaded;
          renderDecisionTelemetryCard(zeroReqLoaded);
          const zeroReqHtml = elems["decision-telemetry-card"].innerHTML;
          modelsHubPayload = null;
          activeModelsFilter = "decision";
          renderModelsHubView();
          const hubHtml = elems["models-cards-grid"].innerHTML;
          return { dec128k, bin128k, uncfgHtml, zeroReqHtml, hubHtml };
        })();
        """)?.toDictionary()
        XCTAssertNil(jsError, "JS eval error: \(jsError ?? "")")
        XCTAssertEqual(qaCheck?["dec128k"] as? String, "128K")
        XCTAssertEqual(qaCheck?["bin128k"] as? String, "128K")
        let uncfgHtml = try XCTUnwrap(qaCheck?["uncfgHtml"] as? String)
        XCTAssertTrue(uncfgHtml.contains("Select…"))
        XCTAssertFalse(uncfgHtml.contains("loadConfiguredDecisionSidecarFromWeb"))
        let zeroReqHtml = try XCTUnwrap(qaCheck?["zeroReqHtml"] as? String)
        XCTAssertFalse(zeroReqHtml.contains("— ms"))
        let hubHtml = try XCTUnwrap(qaCheck?["hubHtml"] as? String)
        XCTAssertTrue(hubHtml.contains("Nemotron-3.5-Decision-8B-QWP_8"))
        XCTAssertTrue(hubHtml.contains("Active Sidecar"))
        XCTAssertTrue(hubHtml.contains("Unload Sidecar"))
        XCTAssertFalse(hubHtml.contains("Qwen3.8-27B-QWP_4"))
    }

    func testDecisionLoadAtomicPersistAndUnloadAPI() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("qwg_dec_persist_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let settingsURL = tmpDir.appendingPathComponent("settings.json")

        let tok = try Self.makeSyntheticTokenizer()
        let loader: QWEngineLifecycleActor.DecisionRunnerLoader = { packPath, computeUnit, _, _, _ in
            let backend = StubDecisionBackend(
                decisionConfig: QWDecisionModelConfig.synthesizedVerbalizer(vocabSize: 260),
                maxContextLength: 2048
            ) { _ in QWDecisionBackendOutput(slotOutputs: [], promptTokens: 4, latencyMs: 2.0) }
            return QWLoadedDecisionSidecar(
                runner: QWDecisionRunner(tokenizer: tok, backend: backend),
                modelName: URL(fileURLWithPath: packPath).lastPathComponent,
                packPath: packPath,
                backendKind: "metal4",
                computeUnit: computeUnit.rawValue,
                estimatedBytes: 128 << 20
            )
        }
        let port = 19149
        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(packPath: "/dummy/primary.qwp", modelName: "primary", host: "127.0.0.1", port: port),
            logger: QWServerLogger(level: .none),
            decisionLoader: loader
        )
        let server = QWHttpServer(
            actor: actor,
            host: "127.0.0.1",
            port: port,
            logger: QWServerLogger(level: .none),
            finderRevealRunner: nil,
            settingsFileURL: settingsURL
        )
        try server.start()
        defer { server.stop() }
        setenv("QWG_ALLOW_UNREGISTERED_MODEL_PATHS", "1", 1)
        defer { unsetenv("QWG_ALLOW_UNREGISTERED_MODEL_PATHS") }

        let base = URL(string: "http://127.0.0.1:\(port)")!
        var req = URLRequest(url: base.appendingPathComponent("/v1/decisions/model/load"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: ["pack_path": "/tmp/mock-nemotron", "persist": true])
        let (_, loadResp) = try await URLSession.shared.data(for: req)
        XCTAssertEqual((loadResp as? HTTPURLResponse)?.statusCode, 200)
        XCTAssertEqual(QWSettingsManager.shared.loadSettings(from: settingsURL).decisionModelPackPath, "/tmp/mock-nemotron")

        var unloadReq = URLRequest(url: base.appendingPathComponent("/v1/decisions/model/unload"))
        unloadReq.httpMethod = "POST"
        let (_, unloadResp) = try await URLSession.shared.data(for: unloadReq)
        XCTAssertEqual((unloadResp as? HTTPURLResponse)?.statusCode, 200)
        XCTAssertEqual(QWSettingsManager.shared.loadSettings(from: settingsURL).decisionModelPackPath, "/tmp/mock-nemotron")

        var reloadReq = URLRequest(url: base.appendingPathComponent("/v1/decisions/model/load"))
        reloadReq.httpMethod = "POST"
        reloadReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        reloadReq.httpBody = Data("{}".utf8)
        let (_, reloadResp) = try await URLSession.shared.data(for: reloadReq)
        XCTAssertEqual((reloadResp as? HTTPURLResponse)?.statusCode, 200)
        XCTAssertTrue(actor.isDecisionSidecarLoaded())

        var clearReq = URLRequest(url: base.appendingPathComponent("/v1/decisions/model/unload"))
        clearReq.httpMethod = "POST"
        clearReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        clearReq.httpBody = Data("{\"clear_default\":true}".utf8)
        let (_, clearResp) = try await URLSession.shared.data(for: clearReq)
        XCTAssertEqual((clearResp as? HTTPURLResponse)?.statusCode, 200)
        XCTAssertEqual(QWSettingsManager.shared.loadSettings(from: settingsURL).decisionModelPackPath, "")
    }

    private static func makeSyntheticTokenizer() throws -> QWTokenizer {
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
        for w in ["yes", "no"] where vocab[w] == nil {
            vocab[w] = nextId
            nextId += 1
        }
        let preRegex = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|\\p{N}{1,3}| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
        let root: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocab, "merges": [] as [[String]]],
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Split", "pattern": ["Regex": preRegex], "behavior": "Isolated", "invert": false],
                    ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false],
                ],
            ],
            "normalizer": ["type": "NFC"],
        ]
        return try QWTokenizer(json: JSONSerialization.data(withJSONObject: root))
    }
}
