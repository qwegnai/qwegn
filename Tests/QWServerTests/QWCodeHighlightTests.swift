// QWCodeHighlightTests.swift — Verify offline QWGHighlight lexer families, XSS safety & HTTP serving.

import Foundation
import JavaScriptCore
import XCTest
@testable import QWServer

private extension QWHttpServer {
    var highlightTestBoundPort: UInt16? {
        listener?.port?.rawValue
    }
}

final class QWCodeHighlightTests: XCTestCase {
    private static func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static func read(_ rel: String) throws -> String {
        try String(contentsOf: repoRoot().appendingPathComponent(rel), encoding: .utf8)
    }

    private static func makeHighlightJSContext() throws -> JSContext {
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
        for rel in [
            "Sources/Apps/QWServer/Resources/js/highlight.js",
            "Sources/Apps/QWServer/Resources/js/markdown.js",
        ] {
            ctx.evaluateScript(try Self.read(rel))
            XCTAssertNil(jsError, "JS error evaluating \(rel): \(jsError ?? "")")
        }
        return ctx
    }

    func testHighlightAssetsAreOfflineUnderCapAndServedViaHttp() async throws {
        let html = try Self.read("Sources/Apps/QWServer/Resources/controlbar.html")
        let css = try Self.read("Sources/Apps/QWServer/Resources/css/panels.css")
        let js = try Self.read("Sources/Apps/QWServer/Resources/js/highlight.js")

        XCTAssertTrue(html.contains("/ui/js/highlight.js"))
        XCTAssertTrue(css.contains(".hl-kw"))
        XCTAssertTrue(css.contains(".hl-add"))

        let forbidden = ["https" + "://", "tok" + "/s", "TTFT" + ":", "Apple " + "Silicon", "CACHE " + "MISS"]
        for (name, text) in [("controlbar.html", html), ("css/panels.css", css), ("js/highlight.js", js)] {
            let lineCount = text.components(separatedBy: "\n").count
            XCTAssertLessThanOrEqual(lineCount, 800, "\(name) exceeded 800 lines (\(lineCount))")
            for tok in forbidden {
                XCTAssertFalse(text.contains(tok), "\(name) must not contain '\(tok)'")
            }
        }

        let cfg = QWEngineLifecycleActor.Config(packPath: "/dummy/model.qwp", modelName: "test-model")
        let logger = QWServerLogger(level: .none)
        let actor = QWEngineLifecycleActor(config: cfg, logger: logger)
        let server = QWHttpServer(actor: actor, host: "127.0.0.1", port: 0, logger: logger)
        try server.start()
        defer { server.stop() }
        try await Task.sleep(nanoseconds: 50_000_000)

        let port = try XCTUnwrap(server.highlightTestBoundPort)
        let url = try XCTUnwrap(URL(string: "http://127.0.0.1:\(port)/ui/js/highlight.js"))
        let (data, resp) = try await URLSession.shared.data(from: url)
        let http = try XCTUnwrap(resp as? HTTPURLResponse)
        XCTAssertEqual(http.statusCode, 200)
        let ct = http.value(forHTTPHeaderField: "Content-Type") ?? ""
        XCTAssertTrue(ct.contains("application/javascript"))
        XCTAssertFalse(data.isEmpty)
    }

    func testHighlightCoversFiveLexerFamiliesPreservesTextAndEscapesXss() throws {
        let ctx = try Self.makeHighlightJSContext()

        let cppCode = """
        #include <atomic>
        template <typename T, std::size_t N>
        class spsc_ring_buffer {
          // comment
          bool try_push(const T& item) noexcept { return false; }
        };
        """
        let samples: [(lang: String, code: String, expectedClasses: [String])] = [
            ("cpp", cppCode, ["hl-prep", "hl-str", "hl-kw", "hl-ty", "hl-com", "hl-fn"]),
            ("swift", "@MainActor func run(x: Int) -> String { return \"ok\" }", ["hl-prep", "hl-kw", "hl-fn", "hl-ty", "hl-str"]),
            ("python", "# note\n@cache\ndef solve(n: int) -> str:\n    return f\"v={n}\" # 1\n", ["hl-com", "hl-prep", "hl-kw", "hl-fn", "hl-ty", "hl-str"]),
            ("json", "{\"enabled\": true, \"count\": 42, \"name\": \"qwg\"}", ["hl-key", "hl-kw", "hl-num", "hl-str"]),
            ("sql", "-- query\nSELECT id, name FROM turns WHERE tokens > 10;", ["hl-com", "hl-kw", "hl-num"]),
            ("html", "<!-- hi --><div class=\"card\"><img src=x onerror=alert(1)></div>", ["hl-com", "hl-kw", "hl-ty", "hl-str"]),
            ("css", "/* style */ .card { color: #388bfd; padding: 12px; }", ["hl-com", "hl-key", "hl-num"]),
            ("diff", "--- a/f.swift\n+++ b/f.swift\n@@ -1,2 +1,2 @@\n-old\n+new", ["hl-com", "hl-prep", "hl-del", "hl-add"]),
        ]

        ctx.evaluateScript("""
        function stripHighlightTags(html) {
          return html
            .replace(/<span class="hl-[a-z]+">/g, "")
            .replace(/<\\/span>/g, "")
            .replace(/&#39;/g, "'")
            .replace(/&quot;/g, '"')
            .replace(/&gt;/g, ">")
            .replace(/&lt;/g, "<")
            .replace(/&amp;/g, "&");
        }
        """)

        for sample in samples {
            ctx.setObject(sample.code, forKeyedSubscript: "sampleCode" as NSString)
            ctx.setObject(sample.lang, forKeyedSubscript: "sampleLang" as NSString)
            let out = try XCTUnwrap(ctx.evaluateScript("QWGHighlight.highlight(sampleCode, sampleLang)")?.toString())
            for cls in sample.expectedClasses {
                XCTAssertTrue(out.contains("class=\"\(cls)\""), "\(sample.lang) missing \(cls) in \(out)")
            }
            let roundTrip = try XCTUnwrap(ctx.evaluateScript("stripHighlightTags(QWGHighlight.highlight(sampleCode, sampleLang))")?.toString())
            XCTAssertEqual(roundTrip, sample.code, "Lossy highlight round-trip for \(sample.lang)")
        }

        // Unlabeled, plaintext, and unknown languages must stay plain text (no <span).
        for plain in ["", "text", "plaintext", "unknownlang"] {
            ctx.setObject(plain, forKeyedSubscript: "plainLang" as NSString)
            let isNull = ctx.evaluateScript("QWGHighlight.highlight('let x = 1', plainLang) === null")?.toBool()
            XCTAssertEqual(isNull, true, "Expected null for '\(plain)'")
        }

        // XSS inside HTML and C++ fenced blocks must stay escaped with zero unescaped tags/handlers.
        let evilMd = "```html\n<img src=x onerror=alert(1)><script>evil()</script>\n```"
        ctx.setObject(evilMd, forKeyedSubscript: "evilMd" as NSString)
        let rendered = try XCTUnwrap(ctx.evaluateScript("renderSmokeProbeMarkdown(evilMd)")?.toString())
        XCTAssertTrue(rendered.contains("hl-kw"))
        XCTAssertFalse(rendered.lowercased().contains("<img"))
        XCTAssertFalse(rendered.lowercased().contains("<script"))
        XCTAssertNil(rendered.range(of: #"<[^>]*\bonerror\s*="#, options: [.regularExpression, .caseInsensitive]))
    }
}
