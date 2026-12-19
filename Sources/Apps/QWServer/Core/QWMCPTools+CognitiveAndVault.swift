// QWMCPTools+CognitiveAndVault.swift — MCP tool definitions and handlers for Cognitive Rails & Vault Recall (G3).

import Foundation
import QWCore
import QWDecision
import QWEngine
import QWToken

extension QWMCPDispatcher {
    static let defaultMCPVaultRecallTokenBudget: Int = 3_000

    private static func objProp(_ type: String) -> QWJson {
        .object([("type", .string(type))])
    }

    static func cognitiveAndVaultToolDefinitions() -> [QWJson] {
        [
            toolSchema(
                "qwg_rerank_screen",
                "Rerank candidate passages against a query while filtering prompt injections via System-1 + local screen.",
                properties: [
                    ("query", objProp("string")),
                    ("passages", objProp("array")),
                    ("relevance_threshold", objProp("number")),
                    ("injection_threshold", objProp("number")),
                    ("top_k", objProp("integer")),
                ],
                required: ["query", "passages"]
            ),
            toolSchema(
                "qwg_compact_select",
                "Select keep/summarize/drop actions for conversation turns while pinning system, pinned, and tail turns.",
                properties: [
                    ("turns", objProp("array")),
                    ("keep_tail_count", objProp("integer")),
                    ("drop_confidence_rail", objProp("number")),
                    ("archive_session_id", objProp("string")),
                ],
                required: ["turns"],
                readOnly: false
            ),
            toolSchema(
                "qwg_episodic_recover",
                "Recover compacted historical turns from the encrypted-perm episodic store using BM25 + substring match.",
                properties: [
                    ("session_id", objProp("string")),
                    ("query", objProp("string")),
                    ("limit", objProp("integer")),
                ],
                required: ["session_id", "query"]
            ),
            toolSchema(
                "qwg_skill_select",
                "Run two-stage skill catalog shortlisting and verification, filtering missing-on-disk skills.",
                properties: [
                    ("user_turn", objProp("string")),
                    ("catalog", objProp("array")),
                    ("max_selected", objProp("integer")),
                ],
                required: ["user_turn", "catalog"]
            ),
            toolSchema(
                "qwg_search_enough",
                "Evaluate whether retrieved evidence suffices to answer a query (confidence = P(sufficient), gated by confidence_rail), detecting conflicts and deduping candidate_queries into proposed_queries.",
                properties: [
                    ("query", objProp("string")),
                    ("passages", objProp("array")),
                    ("candidate_queries", objProp("array")),
                    ("prior_queries", objProp("array")),
                    ("confidence_rail", objProp("number")),
                ],
                required: ["query", "passages"]
            ),
            toolSchema(
                "qwg_supervise",
                "Supervise a delegated background task with exit-code and silence fact overrides plus alert streak filtering.",
                properties: [
                    ("task_id", objProp("string")),
                    ("exit_code", objProp("integer")),
                    ("seconds_since_output", objProp("number")),
                    ("tail_output", objProp("string")),
                    ("consecutive_alerts", objProp("integer")),
                ],
                required: ["task_id"]
            ),
            toolSchema(
                "qwg_route_turn",
                "Classify per-turn difficulty, domain, and costly risk with sticky 32K context guard and shadow mode support.",
                properties: [
                    ("prompt", objProp("string")),
                    ("context_tokens", objProp("integer")),
                    ("current_tier", objProp("string")),
                    ("has_tools", objProp("boolean")),
                    ("policy", objProp("object")),
                ],
                required: ["prompt"]
            ),
            toolSchema(
                "qwg_vault_mount",
                "Mount one or more workspace or documentation/PDF roots into the Cognitive Vault v2 (auto-indexing manifests when needed).",
                properties: [
                    ("workspace_path", objProp("string")),
                    ("paths", objProp("array")),
                    ("docs", objProp("array")),
                    ("pack_name", objProp("string")),
                ],
                required: [],
                readOnly: false
            ),
            toolSchema(
                "qwg_vault_query",
                "Query Cognitive Vault v2 via span-windowed Hybrid RRF + 1-hop AST slices or exact 'occurrences' mode with path_prefixes/exclude_paths filters and prompt-injection screening (defaults to max_tokens=3000 for inline MCP responses; pass format='markdown' to avoid JSON escaping and duplicate AST slices).",
                properties: [
                    ("workspace_path", objProp("string")),
                    ("query", objProp("string")),
                    ("pack_names", objProp("array")),
                    ("path_prefixes", objProp("array")),
                    ("exclude_paths", objProp("array")),
                    ("max_files", objProp("integer")),
                    ("max_tokens", objProp("integer")),
                    ("expand_ast_hops", objProp("integer")),
                    ("screen", objProp("boolean")),
                    ("rerank", objProp("boolean")),
                    ("mode", .object([
                        ("type", .string("string")),
                        ("enum", .array([.string("hybrid"), .string("occurrences")])),
                    ])),
                    ("format", .object([
                        ("type", .string("string")),
                        ("enum", .array([.string("json"), .string("markdown")])),
                    ])),
                ],
                required: ["query"]
            ),
            toolSchema(
                "qwg_vault_status",
                "Report mounted Memory Pack and Cognitive Vault v2 multi-pack status, AST declaration counts, and PDF/vector health.",
                properties: [
                    ("workspace_path", objProp("string")),
                ],
                required: []
            ),
            toolSchema(
                "qwg_verify_claims",
                "Batch-verify explicit claims or auto-extracted prose claims (answer_text) against inline evidence or screened Cognitive Vault v2 spans in a packed pass with vault_citations and prompt-injection canary rail.",
                properties: [
                    ("claims", .object([("type", .string("array")), ("items", objProp("string"))])),
                    ("answer_text", objProp("string")),
                    ("max_claims", objProp("integer")),
                    ("evidence", .object([("type", .array([.string("string"), .string("object")]))])),
                    ("vault_query", objProp("string")),
                    ("workspace_root", objProp("string")),
                    ("vault_max_tokens", objProp("integer")),
                    ("rubric", .object([
                        ("type", .string("string")),
                        ("enum", .array([.string("entailment"), .string("compliance"), .string("binary")])),
                    ])),
                    ("anti_bias", objProp("boolean")),
                    ("abstain_below", objProp("number")),
                    ("flagged_only", objProp("boolean")),
                    ("model", objProp("string")),
                ],
                required: []
            ),
        ]
    }

    func makeCognitiveRails() -> QWCognitiveRails {
        guard actor.isDecisionSidecarLoaded() else {
            return QWCognitiveRails(runner: nil)
        }
        let act = self.actor
        let caps = act.decisionSidecarStatus().capabilities
        let rerankFn: QWCognitiveRails.RerankFn?
        if caps?.supportsSequencePairRerank == true {
            rerankFn = { (queryStr: String, docs: [String]) -> [QWRerankPairScore] in
                try await act.rerankDocuments(query: queryStr, documents: docs).scores
            }
        } else {
            rerankFn = nil
        }
        return QWCognitiveRails(
            decideFn: { req in try await act.decide(req).response },
            decideBatchFn: { reqs in try await act.decideBatch(reqs).map(\.response) },
            rerankFn: rerankFn,
            capabilities: caps
        )
    }

    func executeCognitiveOrVaultTool(name: String, arguments: QWJson) async throws -> String? {
        let rawData = Data(arguments.tojson.utf8)
        let decoder = JSONDecoder()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]

        func encode(_ val: some Encodable) throws -> String {
            String(decoding: try encoder.encode(val), as: UTF8.self)
        }

        switch name {
        case "qwg_rerank_screen":
            struct Args: Decodable {
                let query: String
                let passages: [QWRerankPassageInput]
                let relevance_threshold: Double?
                let injection_threshold: Double?
                let top_k: Int?
            }
            let a = try decoder.decode(Args.self, from: rawData)
            let res = await makeCognitiveRails().screenAndRerankPassages(
                query: a.query, passages: a.passages,
                relevanceThreshold: a.relevance_threshold ?? 0.50,
                injectionThreshold: a.injection_threshold ?? 0.50,
                topK: a.top_k ?? 8
            )
            return try encode(res)

        case "qwg_compact_select":
            struct Args: Decodable {
                let turns: [QWCompactionTurnInput]
                let keep_tail_count: Int?
                let drop_confidence_rail: Double?
                let archive_session_id: String?
            }
            let a = try decoder.decode(Args.self, from: rawData)
            let res = await makeCognitiveRails().selectCompaction(
                turns: a.turns,
                keepTailCount: a.keep_tail_count ?? 6,
                dropConfidenceRail: a.drop_confidence_rail ?? 0.70
            )
            if let sid = a.archive_session_id, !sid.isEmpty {
                let idxs = Set(res.decisions.filter { $0.action == .drop || $0.action == .summarize }.map(\.index))
                let turns = a.turns.filter { idxs.contains($0.index) }.map { QWEpisodicTurn(index: $0.index, role: $0.role, text: $0.text) }
                _ = try episodicStore.archive(sessionId: sid, turns: turns)
            }
            return try encode(res)

        case "qwg_episodic_recover":
            struct Args: Decodable { let session_id: String; let query: String; let limit: Int? }
            let a = try decoder.decode(Args.self, from: rawData)
            let report = try episodicStore.recoverWithDiagnostics(sessionId: a.session_id, query: a.query, limit: a.limit ?? 5)
            if report.corruptLineCount > 0 {
                actor.logger.log(.warn, "[Episodic] session=\(a.session_id) skipped \(report.corruptLineCount) corrupt JSONL line(s)")
            }
            return try encode(report.turns)

        case "qwg_skill_select":
            struct Args: Decodable { let user_turn: String; let catalog: [QWSkillDescriptor]; let max_selected: Int? }
            let a = try decoder.decode(Args.self, from: rawData)
            let res = await makeCognitiveRails().selectSkills(userTurn: a.user_turn, catalog: a.catalog, maxSelected: a.max_selected ?? 3)
            return try encode(res)

        case "qwg_search_enough":
            struct Args: Decodable {
                let query: String
                let passages: [String]
                let candidate_queries: [String]?
                let prior_queries: [String]?
                let confidence_rail: Double?
            }
            let a = try decoder.decode(Args.self, from: rawData)
            let res = await makeCognitiveRails().evaluateSearchSufficiency(
                query: a.query, passages: a.passages,
                candidateQueries: a.candidate_queries ?? [], priorQueries: a.prior_queries ?? [],
                confidenceRail: a.confidence_rail ?? 0.70
            )
            return try encode(res)

        case "qwg_supervise":
            let a = try decoder.decode(QWSuperviseInput.self, from: rawData)
            return try encode(await makeCognitiveRails().superviseDelegatedRun(a))

        case "qwg_route_turn":
            let a = try decoder.decode(QWRouteTurnInput.self, from: rawData)
            return try encode(await makeCognitiveRails().routeTurn(a))

        case "qwg_vault_mount":
            struct Args: Decodable {
                let workspace_path: String?
                let paths: [String]?
                let docs: [String]?
                let pack_name: String?
            }
            let a = try decoder.decode(Args.self, from: rawData)
            var mounted: [QWMountedVaultPackSummary] = []
            if let ws = a.workspace_path, !ws.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                mounted.append(try await actor.mountAuxiliaryVaultPack(at: ws, packName: a.pack_name, autoIndexIfMissing: true))
            }
            for p in a.paths ?? [] where !p.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                mounted.append(try await actor.mountAuxiliaryVaultPack(at: p, autoIndexIfMissing: true))
            }
            for d in a.docs ?? [] where !d.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                mounted.append(try await actor.mountAuxiliaryVaultPack(at: d, autoIndexIfMissing: true))
            }
            guard !mounted.isEmpty else {
                throw QWDecisionError.invalidQuestion("qwg_vault_mount requires workspace_path, paths, or docs")
            }
            struct MountOut: Encodable {
                let mounted_count: Int
                let packs: [QWMountedVaultPackSummary]
            }
            return try encode(MountOut(mounted_count: mounted.count, packs: mounted))

        case "qwg_vault_query":
            struct Args: Decodable {
                let workspace_path: String?
                let query: String
                let pack_names: [String]?
                let path_prefixes: [String]?
                let exclude_paths: [String]?
                let max_files: Int?
                let max_tokens: Int?
                let expand_ast_hops: Int?
                let screen: Bool?
                let rerank: Bool?
                let mode: String?
                let format: String?
            }
            let a = try decoder.decode(Args.self, from: rawData)
            let screenOn = a.screen ?? true
            let resolvedMode = QWMountedVaultSet.RecallMode(rawValue: (a.mode ?? "").lowercased()) ?? .hybrid
            let outcome = try await actor.queryVaultV2(
                query: a.query,
                workspacePath: a.workspace_path,
                packNames: a.pack_names,
                maxFiles: a.max_files ?? 4,
                maxTokens: a.max_tokens ?? Self.defaultMCPVaultRecallTokenBudget,
                expandASTHops: a.expand_ast_hops ?? 1,
                screen: screenOn,
                includeCortexFiles: true,
                pathPrefixes: a.path_prefixes,
                excludePathPrefixes: a.exclude_paths,
                mode: resolvedMode,
                rerank: a.rerank
            )
            if a.format?.lowercased() == "markdown" {
                let metaLine = "[QWG VAULT META: recalled=\(outcome.recalledItems.count) ast_slices=\(outcome.astSlices.count) quarantined=\(outcome.quarantinedCount) screen_mode=\(outcome.screenMode) tokens=\(outcome.estimatedTokens)]"
                if outcome.recallBlock.isEmpty {
                    return "<|memory_vault_recall|>\n\(metaLine)\n[QWG VAULT RECALL: 0 matching spans]\n</|memory_vault_recall|>"
                }
                let marker = "<|memory_vault_recall|>\n"
                if let range = outcome.recallBlock.range(of: marker) {
                    var copy = outcome.recallBlock
                    copy.replaceSubrange(range, with: "\(marker)\(metaLine)\n")
                    return copy
                }
                return "\(marker)\(metaLine)\n\(outcome.recallBlock)"
            }
            let resolvedWs: String
            if let ws = a.workspace_path, !ws.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
               let root = try? actor.resolveValidatedMemoryRootURL(at: ws) {
                resolvedWs = root.path
            } else {
                resolvedWs = outcome.recalledItems.first?.workspace ?? actor.listMountedVaultPacks().first?.rootPath ?? ""
            }
            struct VaultQueryOut: Encodable {
                let workspace: String
                let mounted_packs: [String]
                let recalled_files: [String]
                let recalled_items: [QWVaultV2RecalledItem]
                let ast_slices: [QWMemorySymbolGraph.DeclarationSlice]
                let quarantined_count: Int
                let quarantined_items: [QWVaultV2QuarantinedItem]
                let screen_mode: String
                let estimated_tokens: Int
                let recall_block: String
            }
            return try encode(VaultQueryOut(
                workspace: resolvedWs,
                mounted_packs: outcome.mountedPacks,
                recalled_files: outcome.recalledFiles,
                recalled_items: outcome.recalledItems,
                ast_slices: outcome.astSlices,
                quarantined_count: outcome.quarantinedCount,
                quarantined_items: outcome.quarantinedItems,
                screen_mode: outcome.screenMode,
                estimated_tokens: outcome.estimatedTokens,
                recall_block: outcome.recallBlock
            ))

        case "qwg_vault_status":
            struct Args: Decodable { let workspace_path: String? }
            let a = try decoder.decode(Args.self, from: rawData)
            let mounted = actor.statusBox.getMountedMemoryPackInfo()
            let vaultPacks = actor.listMountedVaultPacks()
            var manifestFiles: Int? = nil
            var resolvedWorkspace: String? = nil
            if let ws = a.workspace_path, !ws.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let rootURL = try actor.resolveValidatedMemoryRootURL(at: ws)
                resolvedWorkspace = rootURL.path
                if let manifest = try? QWMemoryManifest.load(from: rootURL) {
                    manifestFiles = manifest.files.count
                }
            }
            struct VaultStatusOut: Encodable {
                let mounted: Bool
                let pack_name: String?
                let token_count: Int?
                let mounted_packs: [QWMountedVaultPackSummary]
                let workspace: String?
                let manifest_file_count: Int?
            }
            return try encode(VaultStatusOut(
                mounted: mounted != nil || !vaultPacks.isEmpty,
                pack_name: mounted?.packName ?? vaultPacks.first?.packName,
                token_count: mounted?.tokenCount,
                mounted_packs: vaultPacks,
                workspace: resolvedWorkspace,
                manifest_file_count: manifestFiles
            ))

        case "qwg_verify_claims":
            return try await executeVerifyClaimsMCP(arguments: arguments)

        default:
            return nil
        }
    }
}
