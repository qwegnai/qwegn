// TelemetryCards+DecisionSlot.swift — Always-mounted Decision Model slot & native NSMenu switcher

import AppKit
import QWCore
import QWServer
import SwiftUI

extension CupertinoTelemetryView {
    var decisionModelSlotSection: some View {
        let facts = telemetry.dashboard?.facts
        let isLoaded = facts?.decisionSidecarLoaded == true
        let statusRaw = (facts?.decisionSidecarStatus ?? "").lowercased()
        let isBusy = telemetry.isDecisionTransitioning || statusRaw == "loading"
        let isFailed = !isLoaded && statusRaw == "failed"
        let decisionModels = telemetry.discoveredModels.filter { $0.isDecisionCapable && $0.supported }
        let configuredName = facts?.decisionSidecarConfiguredModel
        let matchedConfigured = configuredName.flatMap { name in
            decisionModels.first { $0.name == name }
        }
        let hasAnyPack = !decisionModels.isEmpty || configuredName != nil
        let dotColor: Color = if isBusy {
            TelemetryTheme.warning
        } else if isLoaded {
            TelemetryTheme.active
        } else if isFailed {
            TelemetryTheme.failure
        } else {
            TelemetryTheme.unknown
        }
        let stateTag: String? = if !telemetry.isConnected {
            nil
        } else if isBusy {
            "Loading…"
        } else if isLoaded {
            "Ready"
        } else if isFailed {
            "Failed"
        } else if hasAnyPack {
            "Unloaded"
        } else {
            "None installed"
        }
        let titleText: String = if !telemetry.isConnected {
            "—"
        } else if isLoaded {
            facts?.decisionSidecarModel ?? "—"
        } else if let configuredName, !configuredName.isEmpty {
            configuredName
        } else if !decisionModels.isEmpty {
            "Select a decision model"
        } else {
            "No decision packs installed"
        }

        return VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .center, spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 5) {
                        Circle()
                            .fill(dotColor)
                            .frame(width: 6, height: 6)
                        Text("DECISION MODEL")
                            .font(TelemetryTheme.ui(10, .semibold))
                            .tracking(0.4)
                            .foregroundStyle(TelemetryTheme.quiet(increasedContrast: contrast == .increased))
                        if let stateTag {
                            Text(stateTag)
                                .font(TelemetryTheme.numeric(9.5, .medium))
                                .foregroundStyle(isFailed ? TelemetryTheme.failure : TelemetryTheme.quiet(increasedContrast: contrast == .increased))
                        }
                    }
                    MarqueeText(
                        text: titleText,
                        fontSize: 13,
                        weight: .semibold,
                        nsWeight: .semibold,
                        color: isLoaded
                            ? TelemetryTheme.primary(increasedContrast: contrast == .increased)
                            : TelemetryTheme.secondary(increasedContrast: contrast == .increased)
                    )
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .help(isFailed ? (facts?.decisionSidecarFailureDetail ?? "Decision model load failed") : "")

                decisionSlotControls(
                    isLoaded: isLoaded,
                    isBusy: isBusy,
                    hasConfigured: configuredName != nil && !(configuredName?.isEmpty ?? true),
                    hasInstalledPacks: !decisionModels.isEmpty
                )
            }

            if isLoaded, let facts {
                loadedDecisionMetricRow(facts: facts)
            } else if let matched = matchedConfigured {
                unloadedDecisionPreviewRow(model: matched)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
    }

    @ViewBuilder
    private func decisionSlotControls(
        isLoaded: Bool,
        isBusy: Bool,
        hasConfigured: Bool,
        hasInstalledPacks: Bool
    ) -> some View {
        HStack(spacing: 6) {
            if hasInstalledPacks || isLoaded || hasConfigured {
                decisionSwitcherControl(
                    label: (isLoaded || hasConfigured) ? "Switch" : "Select",
                    disabled: isBusy || !telemetry.isConnected
                )
                if isLoaded {
                    lifecycleButton(
                        title: isBusy ? "Working…" : "Unload",
                        icon: "eject.fill",
                        tint: TelemetryTheme.warning,
                        busy: isBusy,
                        disabled: isBusy || !telemetry.isConnected
                    ) {
                        telemetry.unloadDecisionSidecar()
                    }
                    .help("Unload System-1 decision model from unified memory")
                } else if hasConfigured {
                    lifecycleButton(
                        title: isBusy ? "Loading…" : "Load",
                        icon: "arrow.down.circle.fill",
                        tint: TelemetryTheme.active,
                        busy: isBusy,
                        disabled: isBusy || !telemetry.isConnected
                    ) {
                        telemetry.loadConfiguredDecisionSidecar()
                    }
                    .help("Load configured decision model into Slot 2")
                }
            } else {
                lifecycleButton(
                    title: "Models Hub",
                    icon: "arrow.up.right.square",
                    tint: TelemetryTheme.accent,
                    busy: false,
                    disabled: !telemetry.isConnected
                ) {
                    telemetry.openWebDashboard(tab: "models", filter: "decision")
                }
                .help("Browse downloadable decision models in Models Hub")
            }
        }
        .fixedSize(horizontal: true, vertical: false)
        .layoutPriority(1)
    }

    @ViewBuilder
    private func loadedDecisionMetricRow(facts: QWDashboardFacts) -> some View {
        let backendLabel = Self.shortBackendLabel(facts.decisionSidecarBackend ?? facts.decisionSidecarComputeUnit)
        let archLabel = Self.dedupedDecisionArchetype(
            facts.decisionSidecarArchetype,
            backendLabel: backendLabel
        )
        let maxCtxText = facts.decisionSidecarMaxContext.flatMap {
            $0 > 0 ? "\(QWMenuBarStatusFormatter.formatCompactBudget($0)) ctx" : nil
        }
        let visionLabel = facts.decisionSidecarVision.map { $0 ? "Vision" : "Text-Only" }
        let memText = facts.decisionSidecarBytes.flatMap { $0 > 0 ? Self.compactGiB($0) : nil }
        let reqs = facts.decisionSidecarTotalRequests ?? 0
        let trailingLatency: String? = {
            guard reqs > 0, let lat = facts.decisionSidecarMeanLatencyMs, lat > 0 else { return nil }
            return String(format: "%.1f ms", lat)
        }()
        let rowTooltip = Self.decisionLoadedTooltip(
            facts: facts,
            backendLabel: backendLabel,
            archLabel: archLabel,
            maxCtxText: maxCtxText,
            visionLabel: visionLabel,
            memText: memText
        )

        decisionTraitStrip(
            backendLabel: backendLabel,
            archLabel: archLabel,
            ctxText: maxCtxText,
            visionLabel: visionLabel,
            hasVision: facts.decisionSidecarVision == true,
            memoryText: memText,
            memoryHelp: "Estimated resident UMA footprint (weights + runtime buffers)",
            trailingMetric: trailingLatency,
            trailingHelp: rowTooltip
        )
    }

    private func unloadedDecisionPreviewRow(model: DiscoveredModel) -> some View {
        let archLabel = Self.shortDecisionArchetype(model.decisionArchetype)
        let ctxText = model.nativeWindow.flatMap {
            $0 > 0 ? "\(QWMenuBarStatusFormatter.formatCompactBudget($0)) ctx" : nil
        }
        let sizeText = model.sizeBytes.flatMap { $0 > 0 ? Self.compactGiB($0) : nil }
        return decisionTraitStrip(
            backendLabel: nil,
            archLabel: archLabel,
            ctxText: ctxText,
            visionLabel: model.hasVision ? "Vision" : "Text-Only",
            hasVision: model.hasVision,
            memoryText: sizeText,
            memoryHelp: "Pack size on disk",
            trailingMetric: nil,
            trailingHelp: nil
        )
    }

    private func decisionTraitStrip(
        backendLabel: String?,
        archLabel: String?,
        ctxText: String?,
        visionLabel: String?,
        hasVision: Bool,
        memoryText: String?,
        memoryHelp: String,
        trailingMetric: String?,
        trailingHelp: String?
    ) -> some View {
        HStack(alignment: .center, spacing: 5) {
            if let backendLabel, !backendLabel.isEmpty {
                factPill(backendLabel, tint: backendLabel == "ANE" ? TelemetryTheme.active : TelemetryTheme.accent)
                    .fixedSize(horizontal: true, vertical: false)
                    .layoutPriority(2)
                    .help(backendLabel == "ANE" ? "Apple Neural Engine (CoreAI)" : "Metal 4 GPU runtime")
            }
            if let archLabel, !archLabel.isEmpty {
                factPill(archLabel, tint: TelemetryTheme.neutral)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .layoutPriority(-1)
                    .help(trailingHelp ?? archLabel)
            }
            if let ctxText {
                factPill(ctxText, tint: TelemetryTheme.neutral)
                    .fixedSize(horizontal: true, vertical: false)
                    .layoutPriority(2)
                    .help("Maximum context length")
            }
            if let visionLabel {
                factPill(visionLabel, tint: hasVision ? TelemetryTheme.cool : TelemetryTheme.neutral)
                    .fixedSize(horizontal: true, vertical: false)
                    .layoutPriority(2)
                    .help(hasVision ? "Multimodal vision enabled" : "Text-only mode")
            }
            if let memoryText {
                factPill(memoryText, tint: TelemetryTheme.neutral)
                    .fixedSize(horizontal: true, vertical: false)
                    .layoutPriority(2)
                    .help(memoryHelp)
            }
            Spacer(minLength: trailingMetric == nil ? 0 : 8)
            if let trailingMetric {
                Text(trailingMetric)
                    .font(TelemetryTheme.numeric(10, .medium))
                    .foregroundStyle(TelemetryTheme.quiet(increasedContrast: contrast == .increased))
                    .lineLimit(1)
                    .fixedSize(horizontal: true, vertical: false)
                    .layoutPriority(2)
                    .help(trailingHelp ?? "Mean decision latency")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .help(trailingHelp ?? "")
    }

    static func dedupedDecisionArchetype(_ raw: String?, backendLabel: String?) -> String? {
        guard let label = shortDecisionArchetype(raw) else { return nil }
        if backendLabel == "ANE", label.hasSuffix(" ANE") {
            return String(label.dropLast(4))
        }
        return label
    }

    static func decisionLoadedTooltip(
        facts: QWDashboardFacts,
        backendLabel: String?,
        archLabel: String?,
        maxCtxText: String?,
        visionLabel: String?,
        memText: String?
    ) -> String {
        var parts = [backendLabel, archLabel, maxCtxText, visionLabel].compactMap { $0 }.filter { !$0.isEmpty }
        if let memText { parts.append("\(memText) est. UMA") }
        if let reqs = facts.decisionSidecarTotalRequests, reqs > 0 {
            parts.append("\(reqs) req")
        }
        if let lat = facts.decisionSidecarMeanLatencyMs, lat > 0 {
            parts.append(String(format: "%.1f ms avg", lat))
        }
        if let toks = facts.decisionSidecarPromptTokens, toks > 0 {
            parts.append("\(QWMenuBarStatusFormatter.formatCompactBudget(toks)) tok")
        }
        let kvLookups = facts.decisionStateCacheLookups ?? 0
        if kvLookups > 0 {
            let kvHits = facts.decisionStateCacheHits ?? 0
            let pct = Int((Double(kvHits) / Double(kvLookups) * 100.0).rounded())
            parts.append("KV \(pct)%")
        }
        let biOps = (facts.decisionBicameralAutoRoutes ?? 0)
            + (facts.decisionBicameralAudits ?? 0)
            + (facts.decisionBicameralToolChecks ?? 0)
            + ((facts.decisionBicameralToolsPruned ?? 0) > 0 ? 1 : 0)
        if biOps > 0 {
            parts.append("\(biOps) \(biOps == 1 ? "op" : "ops")")
        }
        return parts.joined(separator: " · ")
    }

    private func decisionSwitcherControl(label: String, disabled: Bool) -> some View {
        Button(action: presentDecisionSwitcherMenu) {
            HStack(spacing: 4) {
                Text(label)
                    .font(TelemetryTheme.ui(11, .medium))
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: 9.5, weight: .medium))
            }
            .foregroundStyle(TelemetryTheme.secondary(increasedContrast: contrast == .increased))
            .padding(.horizontal, 8)
            .frame(height: 25)
            .background(TelemetryTheme.rowSubstrate)
            .clipShape(.rect(cornerRadius: TelemetryTheme.Radius.small))
            .overlay(
                RoundedRectangle(cornerRadius: TelemetryTheme.Radius.small)
                    .stroke(TelemetryTheme.hairline(increasedContrast: contrast == .increased), lineWidth: 0.5)
            )
            .background(MenuAnchorBridge { decisionSwitcherAnchor = $0 })
        }
        .buttonStyle(.plain)
        .disabled(disabled)
        .opacity(disabled ? 0.45 : 1.0)
        .help("Select and hot-load a System-1 decision model")
    }

    private func presentDecisionSwitcherMenu() {
        telemetry.refreshDiscoveredModels()
        let menu = NSMenu()
        let targets = NSMutableArray()
        let facts = telemetry.dashboard?.facts
        let loadedName = facts?.decisionSidecarLoaded == true ? facts?.decisionSidecarModel : nil
        let configuredName = facts?.decisionSidecarConfiguredModel
        let decisionModels = telemetry.discoveredModels.filter { $0.isDecisionCapable && $0.supported }

        let header = NSMenuItem(title: "Decision Models (System-1)", action: nil, keyEquivalent: "")
        header.isEnabled = false
        menu.addItem(header)

        if decisionModels.isEmpty {
            let empty = NSMenuItem(title: "No decision packs in ~/.qwg/models", action: nil, keyEquivalent: "")
            empty.isEnabled = false
            menu.addItem(empty)
        } else {
            for model in decisionModels {
                let target = MenuClosureTarget { telemetry.switchDecisionModel(to: model) }
                targets.add(target)
                var metaParts: [String] = []
                if let bytes = model.sizeBytes, bytes > 0 { metaParts.append(Self.compactGiB(bytes)) }
                if let win = model.nativeWindow, win > 0 {
                    metaParts.append(QWMenuBarStatusFormatter.formatCompactBudget(win))
                }
                if let arch = Self.shortDecisionArchetype(model.decisionArchetype) { metaParts.append(arch) }
                metaParts.append(model.hasVision ? "Vision" : "Text")
                let suffix = metaParts.isEmpty ? "" : "  (\(metaParts.joined(separator: " · ")))"
                let item = NSMenuItem(
                    title: "\(model.name)\(suffix)",
                    action: #selector(MenuClosureTarget.invoke),
                    keyEquivalent: ""
                )
                item.target = target
                if model.name == loadedName { item.state = .on }
                menu.addItem(item)
            }
        }

        menu.addItem(.separator())
        let workbenchTarget = MenuClosureTarget { telemetry.openWebDashboard(tab: "decisions") }
        targets.add(workbenchTarget)
        let workbenchItem = NSMenuItem(title: "Open Decisions Workbench…", action: #selector(MenuClosureTarget.invoke), keyEquivalent: "")
        workbenchItem.target = workbenchTarget
        menu.addItem(workbenchItem)

        let hubTarget = MenuClosureTarget { telemetry.openWebDashboard(tab: "models", filter: "decision") }
        targets.add(hubTarget)
        let hubItem = NSMenuItem(title: "Browse Decision Models in Hub…", action: #selector(MenuClosureTarget.invoke), keyEquivalent: "")
        hubItem.target = hubTarget
        menu.addItem(hubItem)

        if loadedName != nil || (configuredName != nil && !(configuredName?.isEmpty ?? true)) {
            let clearTarget = MenuClosureTarget { telemetry.unloadDecisionSidecar(clearDefault: true) }
            targets.add(clearTarget)
            let clearItem = NSMenuItem(title: "Clear Default Selection", action: #selector(MenuClosureTarget.invoke), keyEquivalent: "")
            clearItem.target = clearTarget
            menu.addItem(clearItem)
        }

        objc_setAssociatedObject(menu, &menuTargetsAssocKey, targets, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
        guard let anchor = decisionSwitcherAnchor ?? switcherAnchor ?? NSApp.keyWindow?.contentView else { return }
        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: anchor.bounds.height + 4), in: anchor)
    }

    static func compactGiB<T: BinaryInteger>(_ bytes: T) -> String {
        let value = Double(bytes)
        if value >= 1_073_741_824 {
            return String(format: "%.2f GiB", value / 1_073_741_824.0)
        }
        if value >= 1_048_576 {
            return String(format: "%.1f MiB", value / 1_048_576.0)
        }
        return String(format: "%.0f KiB", max(1.0, value / 1024.0))
    }

    static func shortBackendLabel(_ raw: String?) -> String? {
        guard let raw, !raw.isEmpty else { return nil }
        let lower = raw.lowercased()
        if lower.contains("ane") { return "ANE" }
        if lower.contains("metal") { return "Metal 4" }
        return raw
    }

    static func shortDecisionArchetype(_ raw: String?) -> String? {
        guard let raw, !raw.isEmpty else { return nil }
        switch raw {
        case "verbalizer", "causal_verbalizer": return "Verbalizer"
        case "packedIsolated": return "Packed"
        case "jsonEnvelope": return "Bidirectional"
        case "optionMarkers": return "Markers"
        case "optionMarkers+CoreAI": return "Markers ANE"
        case "verbalizer+CoreAI": return "Verbalizer ANE"
        case "sequencePair+CoreAI": return "CrossEncoder ANE"
        case "coreai": return "CoreAI ANE"
        case "sequencePair", "pooled_classifier", "encoder_pointer": return "CrossEncoder"
        default: return raw
        }
    }
}
