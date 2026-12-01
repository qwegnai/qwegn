// QwgReplHelpers.swift — Interactive slash-command handlers and session state for qwg repl.

import ArgumentParser
import Foundation
import QWCli
import QWCore
import QWEngine
import QWHead
import QWKV
import QWQuant
import QWServer
import QWToken

struct ReplSlashContext {
    let cliColor: QWCli.Color
    let engine: QWEngine
    let runtimeAssets: QWModelRuntimeAssets
    let cliCfg: QWResolvedCliEngineConfig
    let showThinking: Bool
    let hideThinking: Bool
    let conversation: QWConversation?
    let visionController: QWCLIVisionController?
}

struct ReplSlashSession {
    private static let validEfforts = ["off", "low", "medium", "high", "xhigh", "auto"]

    var history: [QWJson] = []
    var activeImageHistory: [String] = []
    var activeVideoHistory: [QWVideoInputSpec] = []
    var recalledVaultPaths: Set<String> = []
    var pendingTurnImage: String?
    var pendingTurnVideo: String?
    var replTempFiles: [URL] = []
    var activeMemoryPack: QWResolvedCliMemoryPack?
    var mountedMemoryTokens: [Int] = []
    var vaultSet = QWMountedVaultSet()
    var currentSystem: String?
    var isThinking: Bool
    var displayThinking: Bool
    var currentReasoningEffort: String
    var currentMaxTokens: Int?
    var showStats: Bool

    static func normalizeEffort(_ raw: String?) -> String? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !trimmed.isEmpty else {
            return nil
        }
        if trimmed == "med" { return "medium" }
        return validEfforts.contains(trimmed) ? trimmed : nil
    }

    static func recallVaultSync(
        vaultSet: QWMountedVaultSet,
        query: String,
        excludedPaths: Set<String>
    ) -> QWVaultV2RecallOutcome? {
        guard !vaultSet.packs.isEmpty else { return nil }
        final class OutcomeBox: @unchecked Sendable {
            private let lock = NSLock()
            private var value: QWVaultV2RecallOutcome?
            func set(_ v: QWVaultV2RecallOutcome) { lock.withLock { value = v } }
            func get() -> QWVaultV2RecallOutcome? { lock.withLock { value } }
        }
        let box = OutcomeBox()
        let sem = DispatchSemaphore(value: 0)
        Task.detached(priority: .userInitiated) {
            let outcome = await vaultSet.recall(
                query: query,
                options: QWMountedVaultSet.RecallOptions(excludedPaths: excludedPaths)
            )
            box.set(outcome)
            sem.signal()
        }
        sem.wait()
        return box.get()
    }

    mutating func handleSlashCommand(rawLine: String, context: ReplSlashContext) -> Repl.SlashAction {
        let cmdParts = rawLine.split(separator: " ", maxSplits: 1).map(String.init)
        let cmd = cmdParts[0].lowercased()
        let arg = cmdParts.count > 1 ? cmdParts[1].trimmingCharacters(in: .whitespaces) : ""
        let c = context.cliColor

        switch cmd {
        case "/exit", "/quit", "/q":
            print("Goodbye!")
            return .exit
        case "/clear", "/reset":
            clearConversation(context: context)
            print("\(c.systemNotice)[Conversation history cleared.]\(c.reset)\n")
            return .continueLoop
        case "/image":
            let outcome = Repl.resolveSlashImageCommand(
                arg: arg, hasVisionController: context.visionController != nil, currentPending: pendingTurnImage
            )
            pendingTurnImage = outcome.nextPending
            print("\(c.systemNotice)\(outcome.notice)\(c.reset)\n")
            return .continueLoop
        case "/video":
            let outcome = Repl.resolveSlashVideoCommand(
                arg: arg, hasVisionController: context.visionController != nil, currentPending: pendingTurnVideo
            )
            pendingTurnVideo = outcome.nextPending
            print("\(c.systemNotice)\(outcome.notice)\(c.reset)\n")
            return .continueLoop
        case "/screen":
            captureScreen(context: context)
            return .continueLoop
        case "/help", "/h", "/?":
            printHelp(color: c)
            return .continueLoop
        case "/memory", "/repo":
            handleMemoryCommand(arg: arg, context: context)
            return .continueLoop
        case "/cache":
            printCacheStatus(context: context)
            return .continueLoop
        case "/system":
            applySystemPrompt(arg: arg, context: context)
            return .continueLoop
        case "/thinking":
            applyThinking(arg: arg, context: context)
            return .continueLoop
        case "/effort":
            applyEffort(arg: arg, context: context)
            return .continueLoop
        case "/tokens":
            if let n = Int(arg), n > 0 {
                currentMaxTokens = n
                print("\(c.systemNotice)[Max generated tokens set to \(n).]\(c.reset)\n")
            } else {
                let turnThinking = isThinking && currentReasoningEffort != "off"
                let cur = currentMaxTokens.map(String.init) ?? (turnThinking ? "512 (default)" : "128 (default)")
                print("\(c.systemNotice)[Usage: /tokens <positive integer> (current: \(cur))]\(c.reset)\n")
            }
            return .continueLoop
        case "/stats":
            showStats.toggle()
            print("\(c.systemNotice)[Performance statistics \(showStats ? "enabled" : "disabled").]\(c.reset)\n")
            return .continueLoop
        case "/history":
            let turns = history.filter { $0.get("role").isString("user") }.count
            print("\(c.systemNotice)[History contains \(turns) user turn(s), total \(history.count) message(s).]\(c.reset)\n")
            return .continueLoop
        default:
            print("\(c.systemNotice)Unknown command '\(cmd)'. Type '/help' for available commands.\(c.reset)\n")
            return .continueLoop
        }
    }

    private mutating func clearConversation(context: ReplSlashContext) {
        context.conversation?.reset()
        history.removeAll()
        activeImageHistory.removeAll()
        activeVideoHistory.removeAll()
        recalledVaultPaths.removeAll()
        pendingTurnImage = nil
        pendingTurnVideo = nil
        context.visionController?.unload()
        if let s = currentSystem, !s.isEmpty {
            history.append(.object([("role", .string("system")), ("content", .string(s))]))
        }
    }

    private mutating func captureScreen(context: ReplSlashContext) {
        let c = context.cliColor
        guard context.visionController != nil else {
            print("\(c.systemNotice)[Cannot capture screen: vision is disabled (--no-load-vision) or unsupported by this model.]\(c.reset)\n")
            return
        }
        do {
            let captured = try QWScreenCaptureHelper.captureActiveDisplayToTempFileSync(
                promptForPermissionIfNeeded: true
            )
            replTempFiles.append(captured.fileURL)
            pendingTurnImage = captured.fileURL.path
            print("\(c.systemNotice)[Captured display \(captured.snapshot.width)x\(captured.snapshot.height) for next turn.]\(c.reset)\n")
        } catch {
            print("\(c.systemNotice)[\(error)]\(c.reset)\n")
        }
    }

    private func printHelp(color c: QWCli.Color) {
        print("""
        \(c.bold)Commands:\(c.reset)
          /help, /h, /?                          Show this help message
          /clear, /reset                         Clear conversation history
          /image [path]                          Attach an image to the next turn
          /video [path]                          Attach a video (.mp4/.mov/.m4v) to the next turn
          /screen                                Capture active macOS display for the next turn
          /system [prompt|clear]                 View, set, or clear system prompt
          /thinking [on|off]                     Toggle or set thinking mode
          /effort [off|low|medium|high|xhigh|auto]
                                                 Set reasoning effort (alias: med)
          /tokens [N]                            Set max generated tokens per turn
          /stats                                 Toggle performance statistics display
          /cache                                 Show prefix cache memory and SSD usage
          /memory, /repo [mount <path>|unmount]  Inspect, mount, or unmount LSA memory pack
          /history                               Show conversation turn count
          /exit, /quit, /q                       Exit REPL

        """)
    }

    private mutating func handleMemoryCommand(arg: String, context: ReplSlashContext) {
        let c = context.cliColor
        let lower = arg.lowercased()
        if lower == "unmount" {
            context.engine.unmountSharedBasePrefixes()
            activeMemoryPack = nil
            mountedMemoryTokens = []
            vaultSet.unmountAll()
            recalledVaultPaths.removeAll()
            print("\(c.systemNotice)[Memory pack unmounted.]\(c.reset)\n")
        } else if lower == "mount" {
            print("\(c.systemNotice)[Usage: /memory mount <path>]\(c.reset)\n")
        } else if lower.hasPrefix("mount ") {
            let targetPath = String(arg.dropFirst("mount ".count)).trimmingCharacters(in: .whitespaces)
            if let resolvedMem = QWResolvedCliMemoryPack.resolve(
                explicitRepoPath: targetPath, disableMemoryPack: false,
                modelName: context.cliCfg.canonicalModelName,
                geometryDigest: context.runtimeAssets.descriptor.geometryDigestV3Hex,
                preferredKVMode: String(describing: context.cliCfg.resolvedKVMode)
            ), resolvedMem.artifact.kvMode.lowercased() == String(describing: context.cliCfg.resolvedKVMode).lowercased(),
               let mounted = try? context.engine.mountStandalonePrefixCache(from: resolvedMem.cacheFileURL) {
                activeMemoryPack = resolvedMem
                mountedMemoryTokens = mounted.tokens
                vaultSet.upsert(QWMountedVaultSet.PackMount(
                    rootURL: resolvedMem.rootURL, manifest: resolvedMem.manifest, isPrimaryCortex: true
                ))
                recalledVaultPaths.removeAll()
                print("\(c.systemNotice)[Mounted '\(resolvedMem.manifest.packName)' (\(mounted.tokens.count) tokens, kv=\(resolvedMem.artifact.kvMode.uppercased())).]\(c.reset)\n")
            } else {
                print("\(c.systemNotice)[Could not mount memory pack at '\(targetPath)' (check .qwg/manifest.json and matching KV mode '\(context.cliCfg.resolvedKVMode)').]\(c.reset)\n")
            }
        } else if let mem = activeMemoryPack {
            let delta = QWMemoryPack.computeDelta(for: mem.manifest)
            let cortexCount = mem.manifest.files.filter(\.inCortex).count
            let vaultCount = mem.manifest.files.count - cortexCount
            print("\(c.bold)Active LSA Memory Pack:\(c.reset) \(mem.manifest.packName) (\(mem.manifest.rootPath))")
            print("  Files / Tokens : \(mem.manifest.files.count) files (\(cortexCount) cortex + \(vaultCount) vault), \(mountedMemoryTokens.count) cortex tokens (enforced KV: \(mem.artifact.kvMode.uppercased()))")
            if vaultSet.packs.count > 1 {
                let auxNames = vaultSet.packs.filter { !$0.isPrimaryCortex }.map(\.packName).joined(separator: ", ")
                print("  Aux Vaults     : \(auxNames)")
            }
            print("  Vault Recalled : \(recalledVaultPaths.count) file(s) paged into session")
            print("  Live Delta     : \(delta.modifiedFiles.count) modified, \(delta.deletedFiles.count) deleted\n")
        } else if !vaultSet.packs.isEmpty {
            print("\(c.bold)Mounted Vault Packs (\(vaultSet.packs.count)):\(c.reset)")
            for p in vaultSet.packs {
                print("  - \(p.packName) (\(p.manifest.files.count) files, \(p.rootURL.path))")
            }
            print("")
        } else {
            print("\(c.dim)No LSA memory pack mounted. Use '/memory mount <path>' or run 'qwg index'.\(c.reset)\n")
        }
    }

    private func printCacheStatus(context: ReplSlashContext) {
        let c = context.cliColor
        let cacheState = context.engine.prefixCache
        if cacheState.isConfigured {
            print("\(c.bold)Prefix Cache Status:\(c.reset)")
            print("  Warm RAM : \(QWStatFormat.mebibytes(cacheState.warmBytes)) (\(cacheState.warmEntries.map(String.init) ?? "unavailable") entries)")
            print("  Cold SSD : \(QWStatFormat.mebibytes(cacheState.ssdBytes)) (\(cacheState.ssdEntries.map(String.init) ?? "unavailable") entries)")
        } else {
            print("\(c.dim)Prefix cache is not enabled.\(c.reset)")
        }
        print("")
    }

    private mutating func applySystemPrompt(arg: String, context: ReplSlashContext) {
        let c = context.cliColor
        if arg.isEmpty {
            if let s = currentSystem, !s.isEmpty {
                print("\(c.systemNotice)[Current system prompt: \(s)]\(c.reset)\n")
            } else {
                print("\(c.systemNotice)[No system prompt set. Use '/system <prompt>' to set or '/system clear' to clear.]\(c.reset)\n")
            }
            return
        }
        let lower = arg.lowercased()
        if lower == "clear" || arg == "-" {
            if currentSystem != nil {
                context.conversation?.reset()
                currentSystem = nil
                if let first = history.first, first.get("role").isString("system") { history.removeFirst() }
            }
            print("\(c.systemNotice)[System prompt cleared.]\(c.reset)\n")
            return
        }
        if currentSystem != arg {
            context.conversation?.reset()
            currentSystem = arg
            if let first = history.first, first.get("role").isString("system") {
                history[0] = .object([("role", .string("system")), ("content", .string(arg))])
            } else {
                history.insert(.object([("role", .string("system")), ("content", .string(arg))]), at: 0)
            }
        }
        print("\(c.systemNotice)[System prompt updated.]\(c.reset)\n")
    }

    private mutating func applyThinking(arg: String, context: ReplSlashContext) {
        let c = context.cliColor
        let lower = arg.lowercased()
        let nextThinking: Bool
        if arg.isEmpty {
            nextThinking = !isThinking
        } else if lower == "on" || lower == "true" {
            nextThinking = true
        } else if lower == "off" || lower == "false" {
            nextThinking = false
        } else {
            print("\(c.systemNotice)[Usage: /thinking [on|off] (current: \(isThinking ? "on" : "off"))]\(c.reset)\n")
            return
        }
        if nextThinking != isThinking {
            context.conversation?.reset()
            isThinking = nextThinking
        }
        if isThinking && currentReasoningEffort == "off" {
            currentReasoningEffort = "medium"
        }
        displayThinking = isThinking && context.showThinking && !context.hideThinking
        print("\(c.systemNotice)[Thinking \(isThinking ? "enabled" : "disabled").]\(c.reset)\n")
        if isThinking && (context.hideThinking || !context.showThinking) {
            print("\(c.systemNotice)[Note: thinking output is hidden (--hide-thinking or --no-show-thinking).]\(c.reset)\n")
        }
    }

    private mutating func applyEffort(arg: String, context: ReplSlashContext) {
        let c = context.cliColor
        guard !arg.isEmpty else {
            print("\(c.systemNotice)[Usage: /effort off|low|medium|high|xhigh|auto (current: \(currentReasoningEffort))]\(c.reset)\n")
            return
        }
        guard let normalized = Self.normalizeEffort(arg) else {
            print("\(c.systemNotice)[Usage: /effort off|low|medium|high|xhigh|auto (current: \(currentReasoningEffort))]\(c.reset)\n")
            return
        }
        if normalized != currentReasoningEffort {
            context.conversation?.reset()
            currentReasoningEffort = normalized
        }
        if normalized == "off" && isThinking {
            isThinking = false
            displayThinking = false
        }
        print("\(c.systemNotice)[Reasoning effort set to '\(currentReasoningEffort)'.]\(c.reset)\n")
    }
}

extension Repl {
    enum SlashAction { case continueLoop, exit }

    static func resolveSlashImageCommand(
        arg: String,
        hasVisionController: Bool,
        currentPending: String?
    ) -> (accepted: Bool, nextPending: String?, notice: String) {
        guard hasVisionController else {
            return (
                false,
                nil,
                "[Cannot attach image: vision is disabled (--no-load-vision) or unsupported by this model.]"
            )
        }
        let next = arg.isEmpty ? nil : arg
        return (true, next, "[Next turn image: \(next ?? "none")]")
    }

    static func resolveSlashVideoCommand(
        arg: String,
        hasVisionController: Bool,
        currentPending: String?
    ) -> (accepted: Bool, nextPending: String?, notice: String) {
        guard hasVisionController else {
            return (
                false,
                nil,
                "[Cannot attach video: vision is disabled (--no-load-vision) or unsupported by this model.]"
            )
        }
        let next = arg.isEmpty ? nil : arg
        return (true, next, "[Next turn video: \(next ?? "none")]")
    }
}
