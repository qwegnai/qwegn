// QWRunStatsFormatter.swift — Structured JSON and Markdown benchmark output
// for `qwg run --stats-format json|markdown`.

import Foundation

public enum QWRunStatsFormat: String, Sendable, CaseIterable {
    case text
    case json
    case markdown
}

public struct QWRunStatsSnapshot: Sendable, Encodable {
    public static let defaultBenchmarkSubmitURL = "https://github.com/qwegnai/qwegn/discussions/6"

    public let qwegnVersion: String
    public let chip: String
    public let modelIdentifier: String
    public let ramGiB: Double
    public let macOSVersion: String
    public let model: String
    public let kvMode: String
    public let mtpDrafts: Int
    public let promptTokens: Int
    public let generatedTokens: Int
    public let loadSeconds: Double
    public let prefillSeconds: Double?
    public let prefillTokPerSec: Double?
    public let prefillGPUSeconds: Double?
    public let prefillGPUTokPerSec: Double?
    public let ttftSeconds: Double?
    public let decodeSeconds: Double?
    public let decodeTokPerSec: Double?
    public let p50StepMs: Double?
    public let p95StepMs: Double?
    public let residentMemoryGiB: Double
    public let arenaGiB: Double
    public let weightsUsedGiB: Double
    public let weightsReservedGiB: Double
    public let steadyAllocations: Int?
    public let speculativeSummary: String?
    public let prefixCacheHit: Bool?
    public let benchmarkSubmitURL: String

    public init(
        qwegnVersion: String,
        chip: String,
        modelIdentifier: String,
        ramGiB: Double,
        macOSVersion: String,
        model: String,
        kvMode: String,
        mtpDrafts: Int,
        promptTokens: Int,
        generatedTokens: Int,
        loadSeconds: Double,
        prefillSeconds: Double?,
        prefillTokPerSec: Double?,
        prefillGPUSeconds: Double?,
        prefillGPUTokPerSec: Double?,
        ttftSeconds: Double?,
        decodeSeconds: Double?,
        decodeTokPerSec: Double?,
        p50StepMs: Double?,
        p95StepMs: Double?,
        residentMemoryGiB: Double,
        arenaGiB: Double,
        weightsUsedGiB: Double,
        weightsReservedGiB: Double,
        steadyAllocations: Int?,
        speculativeSummary: String?,
        prefixCacheHit: Bool?,
        benchmarkSubmitURL: String = Self.defaultBenchmarkSubmitURL
    ) {
        self.qwegnVersion = qwegnVersion
        self.chip = chip
        self.modelIdentifier = modelIdentifier
        self.ramGiB = ramGiB.isFinite ? ramGiB : 0
        self.macOSVersion = macOSVersion
        self.model = model
        self.kvMode = kvMode
        self.mtpDrafts = mtpDrafts
        self.promptTokens = promptTokens
        self.generatedTokens = generatedTokens
        self.loadSeconds = loadSeconds.isFinite ? loadSeconds : 0
        self.prefillSeconds = prefillSeconds.flatMap { $0.isFinite ? $0 : nil }
        self.prefillTokPerSec = prefillTokPerSec.flatMap { $0.isFinite ? $0 : nil }
        self.prefillGPUSeconds = prefillGPUSeconds.flatMap { $0.isFinite ? $0 : nil }
        self.prefillGPUTokPerSec = prefillGPUTokPerSec.flatMap { $0.isFinite ? $0 : nil }
        self.ttftSeconds = ttftSeconds.flatMap { $0.isFinite ? $0 : nil }
        self.decodeSeconds = decodeSeconds.flatMap { $0.isFinite ? $0 : nil }
        self.decodeTokPerSec = decodeTokPerSec.flatMap { $0.isFinite ? $0 : nil }
        self.p50StepMs = p50StepMs.flatMap { $0.isFinite ? $0 : nil }
        self.p95StepMs = p95StepMs.flatMap { $0.isFinite ? $0 : nil }
        self.residentMemoryGiB = residentMemoryGiB.isFinite ? residentMemoryGiB : 0
        self.arenaGiB = arenaGiB.isFinite ? arenaGiB : 0
        self.weightsUsedGiB = weightsUsedGiB.isFinite ? weightsUsedGiB : 0
        self.weightsReservedGiB = weightsReservedGiB.isFinite ? weightsReservedGiB : 0
        self.steadyAllocations = steadyAllocations
        self.speculativeSummary = speculativeSummary
        self.prefixCacheHit = prefixCacheHit
        self.benchmarkSubmitURL = benchmarkSubmitURL
    }
}

public enum QWRunStatsFormatter {
    public static func formatJSON(_ snapshot: QWRunStatsSnapshot) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(snapshot)
        return String(decoding: data, as: UTF8.self) + "\n"
    }

    public static func formatMarkdown(_ snapshot: QWRunStatsSnapshot) -> String {
        let ramText = String(format: "%.0f GB", snapshot.ramGiB)
        let loadText = String(format: "%.1fs", snapshot.loadSeconds)
        let prefillText = snapshot.prefillTokPerSec.map { String(format: "%.1f tok/s", $0) } ?? "—"
        let decodeText = snapshot.decodeTokPerSec.map { String(format: "%.2f tok/s", $0) } ?? "—"
        let ttftText = snapshot.ttftSeconds.map { String(format: "%.0f ms", $0 * 1000.0) } ?? "—"
        let allocText = snapshot.steadyAllocations.map(String.init) ?? "—"
        let header = "| Chip | RAM | macOS | Qwegn | Model | KV | Load | Prefill | Decode | TTFT | Steady Allocs |"
        let sep = "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |"
        let row = "| \(escapeCell(snapshot.chip)) | \(ramText) | \(escapeCell(snapshot.macOSVersion)) | \(escapeCell(snapshot.qwegnVersion)) | `\(escapeCell(snapshot.model))` | `\(escapeCell(snapshot.kvMode))` | \(loadText) | \(prefillText) | \(decodeText) | \(ttftText) | \(allocText) |"
        return [
            header,
            sep,
            row,
            "",
            "Submit to: \(snapshot.benchmarkSubmitURL)",
            "",
        ].joined(separator: "\n")
    }

    private static func escapeCell(_ value: String) -> String {
        value.replacingOccurrences(of: "|", with: "\\|")
    }
}
