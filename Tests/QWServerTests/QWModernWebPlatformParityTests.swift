// QWModernWebPlatformParityTests.swift — Verify ADR-014 offline /ui Web Platform standards (G6).

import Foundation
import XCTest

final class QWModernWebPlatformParityTests: XCTestCase {
    private static func readResource(_ rel: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        return try String(
            contentsOf: root.appendingPathComponent("Sources/Apps/QWServer/Resources/\(rel)"),
            encoding: .utf8
        )
    }

    func testOfflineWebPlatformStandardsDialogsTabsContainerQueriesAndA11y() throws {
        let html = try Self.readResource("controlbar.html")
        let baseCSS = try Self.readResource("css/base.css")
        let panelsCSS = try Self.readResource("css/panels.css")
        let modelsCSS = try Self.readResource("css/models.css")
        let stateJS = try Self.readResource("js/state.js")
        let modelsHubJS = try Self.readResource("js/models-hub.js")
        let actionsJS = try Self.readResource("js/actions.js")

        // Offline guarantee & 800-line ceiling across updated WebUI resources.
        for (name, content) in [
            ("controlbar.html", html),
            ("css/base.css", baseCSS),
            ("css/panels.css", panelsCSS),
            ("css/models.css", modelsCSS),
            ("js/state.js", stateJS),
            ("js/models-hub.js", modelsHubJS),
            ("js/actions.js", actionsJS),
        ] {
            let lineCount = content.split(separator: "\n", omittingEmptySubsequences: false).count
            XCTAssertLessThanOrEqual(lineCount, 800, "\(name) exceeded 800 lines (\(lineCount))")
            XCTAssertFalse(content.contains("https" + "://"), "\(name) must not reference external HTTPS URLs")
        }

        // ARIA tabs & modal closedby / commandfor invokers.
        for token in [
            "role=\"tablist\"",
            "role=\"tab\"",
            "aria-controls=\"view-monitor\"",
            "role=\"tabpanel\"",
            "aria-labelledby=\"nav-tab-monitor\"",
            "<dialog id=\"modal-switch-model\" closedby=\"any\"",
            "<dialog id=\"modal-memory-pack\" closedby=\"closerequest\"",
            "<dialog id=\"modal-update\" closedby=\"closerequest\"",
            "command=\"close\" commandfor=\"modal-switch-model\"",
            "command=\"close\" commandfor=\"modal-memory-pack\"",
            "command=\"close\" commandfor=\"modal-update\"",
        ] {
            XCTAssertTrue(html.contains(token), "controlbar.html missing '\(token)'")
        }

        // Shared dialog:modal scroll containment, Forced-Colors underline, and @container queries.
        for cssTok in [
            "html:has(dialog:modal)",
            "dialog:modal",
            "dialog::backdrop",
            "overscroll-behavior: contain",
            "container-type: inline-size",
            "@container",
            "forced-colors",
            "border-block-end",
        ] {
            XCTAssertTrue(baseCSS.contains(cssTok), "css/base.css missing '\(cssTok)'")
        }
        XCTAssertTrue(baseCSS.contains(".tab-pane { container-type: inline-size; }"))
        XCTAssertFalse(
            baseCSS.contains(".card-panel { container-type: inline-size; }"),
            "card-panel must not be a container-query root or narrow monitor grid-2 cards collapse to 1 column on desktop"
        )
        XCTAssertFalse(
            baseCSS.contains("border-block-end: 2px solid currentColor"),
            "active tab pills must only draw an underline under forced-colors"
        )

        // Roving keyboard nav, busy cancel guards, Safari pointerdown/up dismiss, commandfor fallback.
        XCTAssertTrue(stateJS.contains("aria-selected"))
        for jsTok in ["ArrowRight", "ArrowLeft", "Home", "End", "pointerdown", "pointerup", "cancel", "commandfor"] {
            XCTAssertTrue(actionsJS.contains(jsTok), "js/actions.js missing '\(jsTok)'")
        }
    }

    func testComposerEffortControlAndInterestTooltipStandards() throws {
        let html = try Self.readResource("controlbar.html")
        let panelsCSS = try Self.readResource("css/panels.css")
        let actionsJS = try Self.readResource("js/actions.js")

        XCTAssertEqual(html.components(separatedBy: "id=\"chat-param-effort\"").count - 1, 1)
        let composerRange = try XCTUnwrap(html.range(of: "<div class=\"chat-composer-right\">"))
        let composerTail = String(html[composerRange.lowerBound...])
        for tok in [
            "id=\"chat-param-effort\"",
            "id=\"chat-effort-warn\"",
            "interestfor=\"chat-effort-warn-tip\"",
            "popovertarget=\"chat-effort-warn-tip\"",
            "popovertargetaction=\"show\"",
            "id=\"chat-effort-warn-tip\"",
            "popover=\"hint\"",
            "Decision model must be loaded",
        ] {
            XCTAssertTrue(composerTail.contains(tok), ".chat-composer-right missing '\(tok)'")
        }

        XCTAssertTrue(panelsCSS.contains("@supports (position-area: block-start)"))
        XCTAssertTrue(panelsCSS.contains("position-try-fallbacks"))
        XCTAssertTrue(actionsJS.contains("beforetoggle"))
        XCTAssertTrue(actionsJS.contains("interestForElement"))
    }
}
