// QWDecisionCliTests.swift — ArgumentParser & offline calibration unit tests for decide, calibrate, and mcp.

import ArgumentParser
import Foundation
import Testing
import QWDecision
@testable import qwg

@Test("qwg decide parses repeatable questions, rubric, layout, anti-bias, and stream-jsonl flags")
func decideParsesFlags() throws {
    let cmd = try Decide.parse([
        "--model", "/tmp/d1-2b",
        "--state", "Server returned 503 under load.",
        "-q", "Should we alert on-call?",
        "-q", "Is this customer-facing?",
        "--kind", "choice",
        "--options", "ignore",
        "--options", "page",
        "--layout", "throughput",
        "--anti-bias",
        "--abstain-below", "0.75",
        "--stream-jsonl",
        "--emit-logits",
        "--compute-unit", "metal",
    ])
    #expect(cmd.model == "/tmp/d1-2b")
    #expect(cmd.questions == ["Should we alert on-call?", "Is this customer-facing?"])
    #expect(cmd.kind == "choice")
    #expect(cmd.options == ["ignore", "page"])
    #expect(cmd.scoreReadout == nil)
    #expect(cmd.computeUnit == "metal")
    #expect(cmd.layout == "throughput")
    #expect(cmd.antiBias == true)
    #expect(cmd.abstainBelow == 0.75)
    #expect(cmd.streamJsonl == true)
    #expect(cmd.emitLogits == true)

    let rubricCmd = try Decide.parse([
        "--server", "http://127.0.0.1:8080",
        "--rubric", "/tmp/pr_rubric.json",
        "--state-file", "-",
    ])
    #expect(rubricCmd.rubricPath == "/tmp/pr_rubric.json")
    #expect(rubricCmd.stateFile == "-")
}

@Test("qwg mcp parses model, compute-unit, and server proxy flags")
func mcpParsesFlags() throws {
    let cmd = try Mcp.parse([
        "--model", "d1-omni",
        "--compute-unit", "ane",
        "--server", "http://127.0.0.1:8080",
    ])
    #expect(cmd.model == "d1-omni")
    #expect(cmd.computeUnit == "ane")
    #expect(cmd.serverURL == "http://127.0.0.1:8080")
}

@Test("qwg calibrate fits temperature + PAV isotonic tables and writes valid calibration.json")
func calibrateFitsJsonlAndRoundTrips() throws {
    let tmpDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("qwg-cal-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let inputURL = tmpDir.appendingPathComponent("samples.jsonl")
    let outputURL = tmpDir.appendingPathComponent("calibration.json")

    // Overconfident logits (scale ~4x) where optimal T > 1.0 strictly lowers NLL & ECE.
    var lines: [String] = []
    for _ in 0..<24 {
        lines.append(#"{"logits":[-3.0,3.0],"label":1,"bucket":"noul"}"#)
        lines.append(#"{"logits":[-3.0,3.0],"label":0,"bucket":"noul"}"#)
        lines.append(#"{"logits":[3.0,-3.0],"label":0,"bucket":"noul"}"#)
    }
    try (lines.joined(separator: "\n") + "\n").write(to: inputURL, atomically: true, encoding: .utf8)

    let report = try Calibrate.fitCalibrationFile(
        inputURL: inputURL,
        outputURL: outputURL,
        chain: "guardrail",
        includeIsotonic: true
    )
    #expect(report.sampleCount == 72)
    #expect(report.profile.defaultTemperature > 1.2)
    #expect(report.metrics.nllAfter < report.metrics.nllBefore)
    #expect(report.metrics.eceAfter <= report.metrics.eceBefore)
    #expect(report.profile.tables["noul"] != nil)

    let savedData = try Data(contentsOf: outputURL)
    let reloaded = try QWCalibrationProfile.load(fromData: savedData)
    #expect(abs(reloaded.defaultTemperature - report.profile.defaultTemperature) < 1e-6)
    #expect(reloaded.chainTemperatures["guardrail"]?["noul"] != nil)
}
