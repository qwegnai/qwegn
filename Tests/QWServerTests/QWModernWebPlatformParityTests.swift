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

    func testWebUIDesignSystemEnforcementTokensAndA11yHygiene() throws {
        let html = try Self.readResource("controlbar.html")
        let baseCSS = try Self.readResource("css/base.css")
        let panelsCSS = try Self.readResource("css/panels.css")
        let decisionsCSS = try Self.readResource("css/decisions.css")
        let modelsCSS = try Self.readResource("css/models.css")
        let settingsCSS = try Self.readResource("css/settings.css")
        let chatCSS = try Self.readResource("css/chat.css")
        let settingsJS = try Self.readResource("js/settings.js")

        for tok in [
            "--control-h: 28px",
            "--chip-h: 24px",
            "--gap-card: 16px",
            "--gap-cell: 8px",
            "touch-action: manipulation",
            "animation-play-state: paused",
        ] {
            XCTAssertTrue(baseCSS.contains(tok), "css/base.css missing '\(tok)'")
        }
        XCTAssertTrue(Self.ruleBlock(in: baseCSS, selector: ".btn")?.contains("min-height: var(--control-h)") == true)
        XCTAssertTrue(Self.ruleBlock(in: baseCSS, selector: ".panel-head")?.contains("min-height: var(--control-h)") == true)

        let settingsCSSLines = settingsCSS.split(separator: "\n", omittingEmptySubsequences: false).count
        XCTAssertLessThanOrEqual(settingsCSSLines, 800, "css/settings.css exceeded 800 lines (\(settingsCSSLines))")
        XCTAssertFalse(settingsCSS.contains("https" + "://"), "css/settings.css must not reference external HTTPS URLs")
        for tok in [
            "var(--text-section)",
            "font-weight: 650",
            "letter-spacing: -0.01em",
            ".qwg-switch",
            ".restart-tag",
            ".settings-subnav",
            ".settings-sticky-bar",
            "max-width: 420px",
            "max-width: 220px",
        ] {
            XCTAssertTrue(settingsCSS.contains(tok), "css/settings.css missing '\(tok)'")
        }

        XCTAssertFalse(settingsJS.contains("font-size:13px"), "js/settings.js must not render bare 13px headings")
        XCTAssertFalse(settingsJS.contains("[restart]"), "js/settings.js must not emit raw [restart] bracket text")

        XCTAssertEqual(html.components(separatedBy: ">Save Settings<").count - 1, 1)
        let wrapIdx = try XCTUnwrap(html.range(of: "id=\"logs-wrap-btn\""))
        let followIdx = try XCTUnwrap(html.range(of: "id=\"logs-follow-btn\""))
        XCTAssertTrue(String(html[wrapIdx.lowerBound...].prefix(120)).contains("aria-pressed"))
        XCTAssertTrue(String(html[followIdx.lowerBound...].prefix(120)).contains("aria-pressed"))
        XCTAssertTrue(html.contains("data-log-count="))

        for pill in [".model-status-pill.is-resident", ".model-status-pill.is-installed", ".model-status-pill.is-available"] {
            XCTAssertTrue(modelsCSS.contains(pill), "css/models.css missing semantic pill '\(pill)'")
        }

        for (name, css) in [
            ("css/panels.css", panelsCSS),
            ("css/decisions.css", decisionsCSS),
            ("css/settings.css", settingsCSS),
            ("css/models.css", modelsCSS),
        ] {
            XCTAssertFalse(css.contains("gap: 14px;"), "\(name) must not use off-grid gap: 14px;")
        }
        for (name, css) in [
            ("css/base.css", baseCSS),
            ("css/panels.css", panelsCSS),
            ("css/decisions.css", decisionsCSS),
            ("css/settings.css", settingsCSS),
            ("css/chat.css", chatCSS),
            ("css/models.css", modelsCSS),
        ] {
            for block in css.components(separatedBy: "}") where block.contains("display: grid") {
                XCTAssertFalse(block.contains("gap: 14px"), "\(name) grid rule must not use gap: 14px")
            }
        }
    }

    func testSwitchModelModalPreventsFlexRowCrushAndGuardsReentrancy() throws {
        let html = try Self.readResource("controlbar.html")
        let decisionsCSS = try Self.readResource("css/decisions.css")
        let actionsJS = try Self.readResource("js/actions.js")

        XCTAssertTrue(html.contains(#"id="modal-model-options" class="switch-modal-list""#))
        let listRule = try XCTUnwrap(Self.ruleBlock(in: decisionsCSS, selector: ".switch-modal-list"))
        XCTAssertTrue(listRule.contains("overflow-y: auto"))
        let rowRule = try XCTUnwrap(Self.ruleBlock(in: decisionsCSS, selector: ".switch-modal-row"))
        XCTAssertTrue(rowRule.contains("flex: 0 0 auto"))
        XCTAssertTrue(rowRule.contains("height: auto"))
        XCTAssertTrue(actionsJS.contains("list.scrollTop = 0;"))
        XCTAssertTrue(actionsJS.contains("modelSwitchInFlight"))
    }

    private static func ruleBlock(in css: String, selector: String) -> String? {
        guard let start = css.range(of: "\n\(selector) {"),
              let end = css[start.upperBound...].range(of: "}") else {
            return nil
        }
        return String(css[start.upperBound..<end.lowerBound])
    }
}
