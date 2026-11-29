// QWMermaidRendererTests.swift — Verify offline QWGMermaid WebUI package, 12 diagram families, XSS & HTTP parity.

import Foundation
import JavaScriptCore
import XCTest
@testable import QWServer

private extension QWHttpServer {
    var mermaidTestBoundPort: UInt16? {
        listener?.port?.rawValue
    }
}

final class QWMermaidRendererTests: XCTestCase {
    private static let mermaidAssets: [(route: String, mime: String, path: String)] = [
        ("/ui/css/mermaid.css", "text/css", "Sources/Apps/QWServer/Resources/css/mermaid.css"),
        ("/ui/js/mermaid/core.js", "application/javascript", "Sources/Apps/QWServer/Resources/js/mermaid/core.js"),
        ("/ui/js/mermaid/layout-graph.js", "application/javascript", "Sources/Apps/QWServer/Resources/js/mermaid/layout-graph.js"),
        ("/ui/js/mermaid/parse-graph.js", "application/javascript", "Sources/Apps/QWServer/Resources/js/mermaid/parse-graph.js"),
        ("/ui/js/mermaid/parse-sequence.js", "application/javascript", "Sources/Apps/QWServer/Resources/js/mermaid/parse-sequence.js"),
        ("/ui/js/mermaid/parse-timeline-git.js", "application/javascript", "Sources/Apps/QWServer/Resources/js/mermaid/parse-timeline-git.js"),
        ("/ui/js/mermaid/parse-charts-tree.js", "application/javascript", "Sources/Apps/QWServer/Resources/js/mermaid/parse-charts-tree.js"),
    ]

    private static func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static func read(_ rel: String) throws -> String {
        try String(contentsOf: repoRoot().appendingPathComponent(rel), encoding: .utf8)
    }

    private static func makeMermaidJSContext() throws -> JSContext {
        let ctx = try XCTUnwrap(JSContext())
        var jsError: String?
        ctx.exceptionHandler = { _, exc in
            jsError = exc?.toString() ?? "unknown JS error"
        }
        ctx.evaluateScript("""
        var globalThis = this;
        function escapeHtml(s) {
          return String(s == null ? "" : s)
            .replace(/&/g, "&amp;").replace(/</g, "&lt;")
            .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
        }
        """)
        XCTAssertNil(jsError)
        let loadPaths = Self.mermaidAssets.dropFirst().map(\.path) + [
            "Sources/Apps/QWServer/Resources/js/markdown.js",
        ]
        for rel in loadPaths {
            ctx.evaluateScript(try Self.read(rel))
            XCTAssertNil(jsError, "JS error evaluating \(rel): \(jsError ?? "")")
        }
        return ctx
    }

    func testMermaidAssetsStayUnderLineCapOfflineAndServedViaHttp() async throws {
        let html = try Self.read("Sources/Apps/QWServer/Resources/controlbar.html")
        let htmlLines = html.components(separatedBy: "\n").count
        XCTAssertLessThanOrEqual(htmlLines, 800, "controlbar.html exceeded 800 lines (\(htmlLines))")

        let forbidden = ["https" + "://", "tok" + "/s", "TTFT" + ":", "Apple " + "Silicon", "CACHE " + "MISS"]
        for asset in Self.mermaidAssets {
            let text = try Self.read(asset.path)
            let lineCount = text.components(separatedBy: "\n").count
            XCTAssertLessThanOrEqual(lineCount, 800, "\(asset.path) exceeded 800 lines (\(lineCount))")
            for tok in forbidden {
                XCTAssertFalse(text.contains(tok), "\(asset.path) must not contain '\(tok)'")
            }
            XCTAssertTrue(html.contains(asset.route), "controlbar.html missing route \(asset.route)")
        }

        let cfg = QWEngineLifecycleActor.Config(packPath: "/dummy/model.qwp", modelName: "test-model")
        let logger = QWServerLogger(level: .none)
        let actor = QWEngineLifecycleActor(config: cfg, logger: logger)
        let server = QWHttpServer(actor: actor, host: "127.0.0.1", port: 0, logger: logger)
        try server.start()
        defer { server.stop() }
        try await Task.sleep(nanoseconds: 50_000_000)

        let port = try XCTUnwrap(server.mermaidTestBoundPort)
        for asset in Self.mermaidAssets {
            let url = try XCTUnwrap(URL(string: "http://127.0.0.1:\(port)\(asset.route)"))
            let (data, resp) = try await URLSession.shared.data(from: url)
            let http = try XCTUnwrap(resp as? HTTPURLResponse)
            XCTAssertEqual(http.statusCode, 200, "Expected 200 for \(asset.route)")
            let ct = http.value(forHTTPHeaderField: "Content-Type") ?? ""
            XCTAssertTrue(ct.contains(asset.mime), "Expected \(asset.mime) for \(asset.route), got \(ct)")
            XCTAssertFalse(data.isEmpty, "Empty payload for \(asset.route)")
        }
    }

    func testMermaidRendersUserCyclicKvCacheDiagramAndAll12SupportedTypes() throws {
        let ctx = try Self.makeMermaidJSContext()

        let kvDiagram = """
        graph TD
            A[Start Inference] --> B{Cache State?}
            B -->|Cold| C[Initialize Empty KV Cache]
            B -->|Warm| D[Load Pre-computed KV Cache from Memory]
            C --> E[Process First Token]
            E --> F[Compute KV Pairs for New Token]
            F --> G[Update KV Cache]
            G --> H[Quantize Cache if Enabled]
            H --> I{Cache Full?}
            I -->|Yes| J[Evict Oldest / Lowest-Attention Tokens]
            J --> G
            I -->|No| K[Continue Processing]
            K --> E
            D --> E
        """
        ctx.setObject(kvDiagram, forKeyedSubscript: "kvDiagram" as NSString)
        let kvRes = try XCTUnwrap(ctx.evaluateScript("QWGMermaid.render(kvDiagram)")?.toDictionary())
        XCTAssertEqual(kvRes["ok"] as? Bool, true)
        XCTAssertEqual(kvRes["kind"] as? String, "flowchart")
        let kvSvg = try XCTUnwrap(kvRes["svg"] as? String)
        XCTAssertTrue(kvSvg.contains("<svg"))
        XCTAssertTrue(kvSvg.contains("viewBox="))
        XCTAssertTrue(kvSvg.contains("Start Inference"))
        XCTAssertTrue(kvSvg.contains("Cache State?"))
        XCTAssertTrue(kvSvg.contains("Cold"))
        XCTAssertTrue(kvSvg.contains("Warm"))
        XCTAssertFalse(kvSvg.contains("NaN"))
        XCTAssertFalse(kvSvg.contains("undefined"))

        let samples: [(expectedKind: String, src: String, expectedText: String)] = [
            ("flowchart", "flowchart LR\n  subgraph Engine\n    A([Input]) --> B[(KV Store)]\n  end\n  B -.-> C{Ready?}", "KV Store"),
            ("sequenceDiagram", "sequenceDiagram\n  participant U as User\n  participant E as Engine\n  U->>+E: Prompt\n  Note over E: Prefill\n  E-->>-U: Stream", "Prefill"),
            ("stateDiagram", "stateDiagram-v2\n  [*] --> Idle\n  Idle --> Active : start\n  Active --> [*] : stop", "Active"),
            ("classDiagram", "classDiagram\n  class Engine {\n    +Int ctx\n    +run()\n  }\n  Engine <|-- MetalEngine : extends", "MetalEngine"),
            ("erDiagram", "erDiagram\n  SESSION ||--o{ TURN : contains\n  TURN {\n    string id PK\n    int tokens\n  }", "SESSION"),
            ("gantt", "gantt\n  title Release Plan\n  dateFormat YYYY-MM-DD\n  section Core\n  Parser :done, p1, 2026-11-01, 2d\n  Layout :active, l1, after p1, 3d", "Release Plan"),
            ("gitGraph", "gitGraph\n  commit id:\"c1\"\n  branch feat\n  commit id:\"c2\" tag:\"v1\"\n  checkout main\n  merge feat", "feat"),
            ("pie", "pie showData\n  title KV Share\n  \"Warm\" : 70\n  \"Cold\" : 30", "KV Share"),
            ("mindmap", "mindmap\n  root((Qwegn))\n    Metal4\n      GEMM\n    WebUI\n      Mermaid", "Metal4"),
            ("timeline", "timeline\n  title Roadmap\n  Q1 : Core\n  Q2 : Charts", "Roadmap"),
            ("xychart-beta", "xychart-beta\n  title Latency\n  x-axis [a, b, c]\n  y-axis \"ms\" 0 --> 100\n  bar [20, 45, 30]\n  line [25, 40, 35]", "Latency"),
            ("quadrantChart", "quadrantChart\n  title Tradeoffs\n  x-axis Low --> High\n  y-axis Slow --> Fast\n  quadrant-1 Ideal\n  OptionA: [0.8, 0.85]", "OptionA"),
        ]

        for sample in samples {
            ctx.setObject(sample.src, forKeyedSubscript: "sampleSrc" as NSString)
            let res = try XCTUnwrap(ctx.evaluateScript("QWGMermaid.render(sampleSrc)")?.toDictionary())
            XCTAssertEqual(res["ok"] as? Bool, true, "Expected ok=true for \(sample.expectedKind)")
            XCTAssertEqual(res["kind"] as? String, sample.expectedKind)
            let svg = try XCTUnwrap(res["svg"] as? String)
            XCTAssertTrue(svg.contains("<svg"), "\(sample.expectedKind) missing <svg")
            XCTAssertTrue(svg.contains("viewBox="), "\(sample.expectedKind) missing viewBox")
            XCTAssertTrue(svg.contains(sample.expectedText), "\(sample.expectedKind) missing '\(sample.expectedText)'")
            XCTAssertFalse(svg.contains("NaN"), "\(sample.expectedKind) SVG contained NaN")
            XCTAssertFalse(svg.contains("undefined"), "\(sample.expectedKind) SVG contained undefined")
            if sample.expectedKind == "sequenceDiagram" {
                XCTAssertFalse(svg.contains(">E-</tspan>"), "sequenceDiagram must not split -->>- into ghost participant E-")
            }
        }
    }

    func testMermaidStreamingFenceGateHonestFallbackAndXssHardening() throws {
        let ctx = try Self.makeMermaidJSContext()

        let unclosedMd = "```mermaid\ngraph TD\n  A[Start] --> B[End]"
        ctx.setObject(unclosedMd, forKeyedSubscript: "unclosedMd" as NSString)
        let streamingHtml = try XCTUnwrap(
            ctx.evaluateScript("renderSmokeProbeMarkdown(unclosedMd, { streaming: true })")?.toString()
        )
        XCTAssertTrue(streamingHtml.contains("md-mermaid-streaming"))
        XCTAssertFalse(streamingHtml.contains("<svg"))

        let closedMd = unclosedMd + "\n```"
        ctx.setObject(closedMd, forKeyedSubscript: "closedMd" as NSString)
        let completedHtml = try XCTUnwrap(
            ctx.evaluateScript("renderSmokeProbeMarkdown(closedMd, { streaming: false })")?.toString()
        )
        XCTAssertTrue(completedHtml.contains("md-mermaid-card"))
        XCTAssertTrue(completedHtml.contains("<svg"))
        XCTAssertTrue(completedHtml.contains("data-mermaid-action=\"toggle-source\""))

        let unsupportedMd = "```mermaid\nzenuml\n  A->B.call()\n```"
        ctx.setObject(unsupportedMd, forKeyedSubscript: "unsupportedMd" as NSString)
        let fallbackHtml = try XCTUnwrap(
            ctx.evaluateScript("renderSmokeProbeMarkdown(unsupportedMd)")?.toString()
        )
        XCTAssertTrue(fallbackHtml.contains("md-mermaid-fallback"))
        XCTAssertTrue(fallbackHtml.contains("zenuml"))
        XCTAssertFalse(fallbackHtml.contains("<svg"))

        let evilSrc = """
        graph TD
          A["<img src=x onerror=alert(1)>"] --> B["<script>evil()</script>"]
          style A fill:url(javascript:alert(1))
          style B fill:#e1f5fe
          click A "javascript:alert(1)"
        """
        ctx.setObject(evilSrc, forKeyedSubscript: "evilSrc" as NSString)
        let evilRes = try XCTUnwrap(ctx.evaluateScript("QWGMermaid.render(evilSrc)")?.toDictionary())
        let evilSvg = try XCTUnwrap(evilRes["svg"] as? String)
        XCTAssertFalse(evilSvg.lowercased().contains("<foreignobject"))
        XCTAssertFalse(evilSvg.lowercased().contains("<script"))
        XCTAssertFalse(evilSvg.lowercased().contains("<img"))
        XCTAssertTrue(evilSvg.contains("&lt;img src=x onerror=alert(1)&gt;"))
        XCTAssertNil(evilSvg.range(of: #"<[^>]*\bon(error|click)\s*="#, options: [.regularExpression, .caseInsensitive]))
        XCTAssertFalse(evilSvg.lowercased().contains("javascript:"))
        // Light pastel fill on B (#e1f5fe) triggers dark contrast ink (#0d1117).
        XCTAssertTrue(evilSvg.contains("fill=\"#0d1117\""))

        let evilMermaid = "```mermaid\n" + evilSrc + "\n```"
        ctx.setObject(evilMermaid, forKeyedSubscript: "evilMermaid" as NSString)
        let safeHtml = try XCTUnwrap(ctx.evaluateScript("renderSmokeProbeMarkdown(evilMermaid)")?.toString())
        XCTAssertTrue(safeHtml.contains("<svg"))
        XCTAssertFalse(safeHtml.lowercased().contains("<foreignobject"))
        XCTAssertFalse(safeHtml.lowercased().contains("<script"))
        XCTAssertFalse(safeHtml.lowercased().contains("<img"))
        XCTAssertNil(safeHtml.range(of: #"<[^>]*\bon(error|click)\s*="#, options: [.regularExpression, .caseInsensitive]))
        XCTAssertNil(safeHtml.range(of: #"<a\b[^>]*href\s*=\s*["']?\s*javascript:"#, options: [.regularExpression, .caseInsensitive]))
    }
}
