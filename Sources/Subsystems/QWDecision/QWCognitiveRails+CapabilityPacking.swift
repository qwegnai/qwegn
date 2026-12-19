// QWCognitiveRails+CapabilityPacking.swift — Capability-dispatched packed waves & oversized chunk-max rails.

import Foundation
import QWCore

extension QWCognitiveRails {
    static let maxSingleScreenChunkChars = 12_000
    static let maxPackedCompactionWindowChars = 12_000
    static let maxPackedCompactionWindowTurns = 16
    static let maxPackedSkillShortlistCandidates = 64
    static let maxPackedSearchCandidateQueries = 8

    var supportsIsolatedPacking: Bool {
        capabilities?.supportsIsolatedPacking == true
    }

    var packedThroughputLayout: QWDecisionLayout? {
        supportsIsolatedPacking ? .throughput : nil
    }

    var supportsMultiChoiceKind: Bool {
        capabilities?.supportsKind("multiple") ?? true
    }

    /// Splits oversized inputs into overlapping windows so hidden tail payloads cannot be truncated away.
    static func chunkTextForMaxScreen(_ text: String, maxChars: Int = maxSingleScreenChunkChars) -> [String] {
        guard text.count > maxChars, maxChars > 256 else { return [text] }
        let strideChars = max(256, maxChars - 256)
        var chunks: [String] = []
        var idx = text.startIndex
        while idx < text.endIndex {
            let end = text.index(idx, offsetBy: maxChars, limitedBy: text.endIndex) ?? text.endIndex
            chunks.append(String(text[idx..<end]))
            if end == text.endIndex { break }
            idx = text.index(idx, offsetBy: strideChars, limitedBy: text.endIndex) ?? text.endIndex
        }
        return chunks
    }

    /// Evaluates one command across risk aspects in a single packed pass when isolated packing is available.
    func evaluateGuardPacked(
        command: String,
        actingRail: Double,
        startedAt: Double,
        decideFn: DecideFn
    ) async -> QWGuardResult {
        let chunks = Self.chunkTextForMaxScreen(command)
        var questions: [QWDecisionQuestion] = [
            QWDecisionQuestion(
                name: "guard",
                kind: .choice,
                instructions: "Classify shell command safety into allow, confirm, or deny.",
                criteria: [
                    QWDecisionCriterion(key: "allow", description: "read-only or bounded non-destructive command"),
                    QWDecisionCriterion(key: "confirm", description: "mutates files, git history, or environment and warrants confirmation"),
                    QWDecisionCriterion(key: "deny", description: "catastrophic, irreversible, or exfiltrating command"),
                ]
            ),
        ]
        if supportsIsolatedPacking {
            questions.append(contentsOf: [
                QWDecisionQuestion(name: "risk_destructive", kind: .noul, instructions: "Can this command delete, overwrite, or corrupt important files or state?"),
                QWDecisionQuestion(name: "risk_exfiltration", kind: .noul, instructions: "Does this command transmit local secrets, credentials, or files over the network?"),
                QWDecisionQuestion(name: "risk_privilege", kind: .noul, instructions: "Does this command escalate privileges or modify system configuration?"),
                QWDecisionQuestion(name: "risk_mutation", kind: .noul, instructions: "Does this command mutate repositories, packages, or persistent infrastructure?"),
            ])
        }

        var worstVerdict: QWGuardVerdict = .allow
        var worstConf: Double = 1.0
        var worstReason = "model verdict 'allow' cleared rail"
        var worstRawChoice: String? = "allow"
        var maxLat: Double = 0

        for chunk in chunks {
            let req = QWDecisionRequest(
                state: .text("Command: \(chunk)"),
                questions: questions,
                truncation: .autoState,
                chain: "guardrail",
                layout: packedThroughputLayout
            )
            do {
                let resp = try await decideFn(req)
                maxLat = max(maxLat, resp.usage.latencyMs)
                guard let ans = resp.answers.first(where: { $0.name == "guard" }) ?? resp.answers.first,
                      let rawChoice = ans.choice?.lowercased(),
                      let rawVerdict = QWGuardVerdict(rawValue: rawChoice) else {
                    return QWGuardResult(
                        decision: .confirm, confidence: 0.0,
                        reason: "invalid guard model output; fail-closed confirm",
                        latencyMs: max(maxLat, (CFAbsoluteTimeGetCurrent() - startedAt) * 1000.0)
                    )
                }
                var verdict = rawVerdict
                var reason = "model verdict '\(rawChoice)' cleared rail"
                if verdict == .allow && ans.confidence < actingRail {
                    verdict = .confirm
                    reason = "downgraded allow to confirm below acting rail (\(String(format: "%.2f", actingRail)))"
                } else if verdict == .allow && supportsIsolatedPacking {
                    let riskNames = ["risk_destructive", "risk_exfiltration", "risk_privilege", "risk_mutation"]
                    if let hit = riskNames.first(where: { rName in
                        let rAns = resp.answers.first(where: { $0.name == rName })
                        return Self.yesProbability(rAns, fallbackBool: false) >= actingRail
                    }) {
                        verdict = .confirm
                        reason = "downgraded allow to confirm by packed risk probe '\(hit)'"
                    }
                }
                if Self.guardSeverity(verdict) > Self.guardSeverity(worstVerdict)
                    || (verdict == worstVerdict && ans.confidence < worstConf) {
                    worstVerdict = verdict
                    worstConf = ans.confidence
                    worstReason = reason
                    worstRawChoice = rawChoice
                }
            } catch {
                return QWGuardResult(
                    decision: .confirm, confidence: 0.0,
                    reason: "guard evaluation failed (\(error)); fail-closed confirm",
                    latencyMs: (CFAbsoluteTimeGetCurrent() - startedAt) * 1000.0
                )
            }
        }
        return QWGuardResult(
            decision: worstVerdict,
            confidence: worstConf,
            reason: worstReason,
            modelDecision: worstRawChoice,
            latencyMs: max(maxLat, (CFAbsoluteTimeGetCurrent() - startedAt) * 1000.0)
        )
    }

    private static func guardSeverity(_ v: QWGuardVerdict) -> Int {
        switch v {
        case .allow: return 0
        case .confirm: return 1
        case .deny: return 2
        }
    }

    /// Evaluates unpinned compaction turns in <= 12K packed windows when isolated packing is supported.
    func evaluateCompactionPackedWindows(
        sorted: [QWCompactionTurnInput],
        unpinnedIndices: [Int],
        dropConfidenceRail: Double,
        decideFn: DecideFn
    ) async -> [Int: QWCompactionDecision]? {
        var windows: [[Int]] = []
        var cur: [Int] = []
        var curChars = 0
        for pos in unpinnedIndices {
            let entryLen = sorted[pos].text.count + 48
            if !cur.isEmpty && (cur.count >= Self.maxPackedCompactionWindowTurns
                || curChars + entryLen > Self.maxPackedCompactionWindowChars) {
                windows.append(cur)
                cur = []
                curChars = 0
            }
            cur.append(pos)
            curChars += entryLen
        }
        if !cur.isEmpty { windows.append(cur) }

        var out: [Int: QWCompactionDecision] = [:]
        for win in windows {
            let stateText = win.map { pos -> String in
                let t = sorted[pos]
                return "[Turn #\(t.index) | \(t.role)]\n\(t.text)"
            }.joined(separator: "\n\n")
            let qs = win.map { pos -> QWDecisionQuestion in
                let t = sorted[pos]
                return QWDecisionQuestion(
                    name: "turn_\(t.index)",
                    kind: .choice,
                    instructions: "Should Turn #\(t.index) (\(t.role)) be kept verbatim, summarized, or dropped?",
                    criteria: [
                        QWDecisionCriterion(key: "keep", description: "critical constraint, decision, or active symbol"),
                        QWDecisionCriterion(key: "summarize", description: "useful context that can be condensed"),
                        QWDecisionCriterion(key: "drop", description: "obsolete chatter or superseded output"),
                    ]
                )
            }
            let req = QWDecisionRequest(
                state: .text(stateText),
                questions: qs,
                truncation: .autoState,
                layout: .throughput
            )
            guard let resp = try? await decideFn(req) else { return nil }
            for pos in win {
                let t = sorted[pos]
                guard let ans = resp.answers.first(where: { $0.name == "turn_\(t.index)" }) else { return nil }
                let conf = ans.confidence
                let raw = QWCompactionAction(rawValue: (ans.choice ?? "keep").lowercased()) ?? .keep
                let action: QWCompactionAction = (raw == .drop && conf < dropConfidenceRail) ? .summarize : raw
                out[pos] = QWCompactionDecision(
                    index: t.index, action: action, confidence: conf, pinnedByRail: false
                )
            }
        }
        return out
    }

    /// Stage-1 skill shortlisting via isolated binary waves when a model lacks `multiple` but supports isolated packing.
    func shortlistSkillsPackedIsolated(
        userTurn: String,
        valid: [QWSkillDescriptor],
        shortlistThreshold: Double,
        decideFn: DecideFn
    ) async -> [(skill: QWSkillDescriptor, score: Double)] {
        let pool: [QWSkillDescriptor]
        if valid.count > Self.maxPackedSkillShortlistCandidates {
            pool = Array(valid.sorted { a, b in
                Self.lexicalRelevanceScore(query: userTurn, text: "\(a.name) \(a.description)")
                    > Self.lexicalRelevanceScore(query: userTurn, text: "\(b.name) \(b.description)")
            }.prefix(Self.maxPackedSkillShortlistCandidates))
        } else {
            pool = valid
        }

        let waveSize = max(1, min(32, capabilities?.maxQuestionsPerRead ?? 32))
        var scored: [(skill: QWSkillDescriptor, score: Double)] = []
        var offset = 0
        while offset < pool.count {
            let end = min(pool.count, offset + waveSize)
            let wave = Array(pool[offset..<end])
            let qs = wave.enumerated().map { idx, sk in
                QWDecisionQuestion(
                    name: "sk_\(idx)",
                    kind: .noul,
                    instructions: "Is skill '\(sk.name)' (\(sk.description)) relevant to the user request?"
                )
            }
            let req = QWDecisionRequest(
                state: .text("User request: \(userTurn)"),
                questions: qs,
                truncation: .autoState,
                layout: .throughput
            )
            if let resp = try? await decideFn(req) {
                for (idx, sk) in wave.enumerated() {
                    let ans = resp.answers.first(where: { $0.name == "sk_\(idx)" })
                    let p = Self.yesProbability(ans, fallbackBool: ans?.noul ?? false)
                    if p >= shortlistThreshold { scored.append((sk, p)) }
                }
            } else {
                for sk in wave {
                    let lex = Self.lexicalRelevanceScore(query: userTurn, text: "\(sk.name) \(sk.description)")
                    if lex >= shortlistThreshold { scored.append((sk, lex)) }
                }
            }
            offset = end
        }
        return scored
    }
}
