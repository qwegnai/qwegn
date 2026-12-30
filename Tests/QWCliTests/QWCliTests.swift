import Testing
import Foundation
@testable import QWCli
import QWCore
import QWQuant

private extension QWCli.MultimodalInputOptions {
    var hasInputs: Bool {
        !(imagePath ?? "").isEmpty || !(videoPath ?? "").isEmpty
    }
}

// C22 — the CLI logic library. The rules this suite binds:
//  1. npy bytes: writeNpy ≡ numpy.save BYTE-IDENTICAL (goldens in fixtures/,
//     produced by the live oracle venv — rule 2; the alignment law: header
//     padded with \n to a 64-byte multiple).
//  2. downloadPlan: total coverage, disjoint, ascending, ≤1 chunk / 4 MiB.
//  3. inspectReport: the geometry-guard verdict + provenance round-trip on
//     the shipped selfpack.qwp fixture (the packer's own header bytes).
//  4. quantizePlan: thin-wrapper law — argv names Scripts/quantize/pack.py,
//     the oracle python, and NEVER a Swift reimplementation.

private func fixtures() -> URL {
    var d = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    for _ in 0..<6 {
        let c = d.appendingPathComponent("Tests/QWCliTests/fixtures")
        if FileManager.default.fileExists(atPath: c.path) { return c }
        d = d.deletingLastPathComponent()
    }
    fatalError("Tests/QWCliTests/fixtures missing")
}

@Test("npy writer is byte-identical to numpy.save (all shape classes)")
func npyWriterByteParity() throws {
    let fx = fixtures()
    // the Swift side writes the SAME logical tensors numpy wrote for goldens
    // (values recomputed here must match numpy's inputs EXACTLY — they are
    //  trivially reproducible integer/scalar data, no RNG stream involved).
    struct Case { let golden: String; let values: [Float]; let shape: [Int] }
    let cases: [Case] = [
        Case(golden: "npy_ref_2x4.npy",
             values: (0..<8).map { Float($0) * 0.5 }, shape: [2, 4]),
        Case(golden: "npy_ref_1d.npy",
             values: [1.5, -2.25, 3, 4, 5, 6, 7, 8], shape: [8]),
        Case(golden: "npy_ref_2x3x4.npy",
             values: (0..<24).map { Float($0) }, shape: [2, 3, 4]),
    ]
    let tmpDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("qwg_npy_\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }
    for c in cases {
        let out = tmpDir.appendingPathComponent("swift_\(c.golden)")
        try QWCli.writeNpy(c.values, shape: c.shape, to: out)
        let got = try Data(contentsOf: out)
        let want = try Data(contentsOf: fx.appendingPathComponent(c.golden))
        #expect(got == want, "npy bytes differ for \(c.golden) (len \(got.count) vs \(want.count))")
    }
}

@Test("downloadPlan covers the file exactly, disjoint ascending, part cap")
func downloadPlanAlgebra() {
    // exact cover law over a spread of sizes/parts
    for size in [1, 127, 4 << 20, 40 << 20, 1_073_741_824] {
        for parts in [1, 2, 3, 8, 16] {
            let plan = QWCli.downloadPlan(size: size, parts: parts)
            #expect(!plan.isEmpty, "size \(size) parts \(parts)")
            var expect = 0
            for r in plan {
                #expect(r.end >= r.start)
                #expect(r.start == expect, "gap/overlap at \(r.start)")
                expect = r.end + 1
            }
            #expect(expect == size, "tail not covered for \(size)/\(parts)")
            #expect(plan.count <= max(1, size / (4 << 20)), "part cap \(size)/\(parts)")
        }
    }
    // degenerate inputs produce an empty plan, never a crash or a bogus range
    #expect(QWCli.downloadPlan(size: 0, parts: 4).isEmpty)
    #expect(QWCli.downloadPlan(size: 100, parts: 0).isEmpty)
    // concrete spot-check: 10 MiB / 2 parts → two exact 5-MiB ranges
    // (labelled tuples carry no synthesized ==; compare elementwise)
    let two = QWCli.downloadPlan(size: 10 << 20, parts: 2)
    #expect(two.count == 2)
    #expect(two[0].start == 0 && two[0].end == 5_242_879)
    #expect(two[1].start == 5_242_880 && two[1].end == 10_485_759)
    #expect(QWCli.shouldDownloadRepoFile("config.json"))
    #expect(QWCli.shouldDownloadRepoFile("model.safetensors"))
    #expect(QWCli.shouldDownloadRepoFile("weights.00.safetensors"))
    #expect(!QWCli.shouldDownloadRepoFile(".gitattributes"))
    #expect(!QWCli.shouldDownloadRepoFile("README.md"))
    // Native Qwegn pack layout: weights, LSA sidecar, checksum and the assets/ tree.
    #expect(QWCli.shouldDownloadRepoFile("model.qwp"))
    #expect(QWCli.shouldDownloadRepoFile("model.qlsa"))
    #expect(QWCli.shouldDownloadRepoFile("model.qwp.sha256"))
    #expect(QWCli.shouldDownloadRepoFile("assets/tokenizer.json"))
    #expect(QWCli.shouldDownloadRepoFile("assets/README.md"))
    #expect(QWCli.shouldDownloadRepoFile("assets/LICENSE"))
    #expect(!QWCli.shouldDownloadRepoFile("LICENSE"))
    #expect(!QWCli.shouldDownloadRepoFile("media/qwegn_lsa_scaling.png"))
}

@Test("inspect report: provenance + geometry guard on the shipped fixture")
func inspectReportOnFixture() throws {
    var d = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    var packURL: URL?
    for _ in 0..<6 {
        let c = d.appendingPathComponent("Tests/QWQuantTests/fixtures/selfpack.qwp")
        if FileManager.default.fileExists(atPath: c.path) { packURL = c; break }
        d = d.deletingLastPathComponent()
    }
    guard let packURL else { Issue.record("selfpack.qwp missing"); return }
    let json = try QWCli.inspectReport(packURL: packURL)
    let obj = try #require(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
    #expect(obj["tensors"] as? Int == 2)   // w_test (q4g only) + norm_test (verbatim bf16)
    #expect(obj["sourceModel"] as? String == "selfpack")
    // the fixture was packed with THIS tree's geometry → guard must be ok
    // (DIGEST LAW: the pack stores sha256(geometry-string); compare with
    //  QWQuant.geometryHash, the hashed form — never the raw string).
    #expect(obj["geometryGuard"] as? String == "ok")
    #expect(obj["geometryHash"] as? String == QWQuant.geometryHash)
    let table = try #require(obj["table"] as? [[String: Any]])
    // THE CLASSIFICATION LAW in the report: quantized rows carry rows/
    // cols/groups, raw rows carry kind=bf16 and NO group fields.
    let byName = Dictionary(uniqueKeysWithValues: table.map { ($0["name"] as? String ?? "?", $0) })
    let w = try #require(byName["w_test"])
    #expect(w["shape"] as? [Int] == [256, 1024])
    #expect(w["groups"] as? Int == 32)     // 1024 / 32 (HQ4_G32_M5)
    #expect(w["kind"] as? String == "q4g")   // q8-removal law: q4_g is the only quant plane
    let n = try #require(byName["norm_test"])
    #expect(n["kind"] as? String == "bf16")
    #expect(n["shape"] as? [Int] == [256])
    #expect(n["groups"] == nil)            // raw planes carry no group algebra
}

@Test("quantizePlan is the thin wrapper: python packer argv, no reimplementation")
func quantizePlanLaw() {
    let repo = URL(fileURLWithPath: #filePath)   // any file inside the repo
    var root = repo.deletingLastPathComponent()
    for _ in 0..<6 {
        if FileManager.default.fileExists(atPath: root.appendingPathComponent("Scripts/quantize/pack.py").path) { break }
        root = root.deletingLastPathComponent()
    }
    let scripts = root.appendingPathComponent("Scripts")
    let out = URL(fileURLWithPath: "/tmp/qw-model")
    let p = QWCli.quantizePlan(repo: "some/model", outPack: out, quant: "q4g", scriptsDir: scripts)
    // the python is the oracle venv python INSIDE the Scripts dir's parent
    #expect(p.command[0].hasSuffix(".venv-oracle/bin/python"))
    #expect(p.command[1].hasSuffix("Scripts/quantize/pack.py"))
    #expect(p.command.contains("--model") && p.command.contains("some/model"))
    #expect(p.command.elementsEqual([p.command[0], p.command[1], "--model", "some/model",
                                     "--out", "/tmp/qw-model", "--quant", "q4g"]))
    #expect(p.provenanceLine.contains("source=some/model"))
    // THE DRIVER LAW: the referenced pack.py accepts this exact argv —
    // verified against its argparse contract (--model/--out/--quant exist,
    // quant = q4g, --out is a directory); the packer owns the quantizer.
}

@Test("dequantToNpy: pack tensor → .npy readable and numerically identical to the packer sidecar")
func dequantRoundTrip() throws {
    var d = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    var packURL: URL?
    for _ in 0..<6 {
        let c = d.appendingPathComponent("Tests/QWQuantTests/fixtures/selfpack.qwp")
        if FileManager.default.fileExists(atPath: c.path) { packURL = c; break }
        d = d.deletingLastPathComponent()
    }
    guard let packURL else { Issue.record("selfpack.qwp missing"); return }
    let out = FileManager.default.temporaryDirectory
        .appendingPathComponent("dq_roundtrip_\(UUID().uuidString).npy")
    defer { try? FileManager.default.removeItem(at: out) }
    try QWCli.dequantToNpy(packURL: packURL, tensor: "w_test", out: out)
    let raw = try Data(contentsOf: out)
    // header ≡ 0 mod 64 (alignment law), body = 256×1024 f32
    #expect(raw.count % 64 == 0)
    #expect(raw.count == 128 + 256 * 1024 * 4)
    // numerically: identical to the packer's dq4 numpy sidecar — q4_g is the
    // only quant plane a new pack carries (q8-removal law 2026-10-04), so
    // dequantToNpy dispatches there. Scale/min f16→f32 widening is exact and
    let sidecar = URL(fileURLWithPath: #filePath)
    var sd = sidecar.deletingLastPathComponent()
    for _ in 0..<6 {
        let c = sd.appendingPathComponent("Tests/QWQuantTests/fixtures/selfpack.qwp.dq4.npy")
        if FileManager.default.fileExists(atPath: c.path) { break }
        sd = sd.deletingLastPathComponent()
    }
    let golden = try Data(contentsOf: sd.appendingPathComponent("Tests/QWQuantTests/fixtures/selfpack.qwp.dq4.npy"))
    #expect(Data(raw.suffix(256 * 1024 * 4)) == Data(golden.suffix(256 * 1024 * 4)),
            "dequant bytes diverged from the numpy q4g sidecar")
}

@Test("QWCli.Color terminal styling: ANSI codes emitted when enabled, empty strings when disabled")
func colorStylingParity() {
    let disabled = QWCli.Color(enabled: false)
    #expect(disabled.thinking.isEmpty)
    #expect(disabled.reset.isEmpty)
    #expect(disabled.prompt.isEmpty)
    #expect(disabled.systemNotice.isEmpty)
    #expect(disabled.dim.isEmpty)
    #expect(disabled.bold.isEmpty)

    let enabled = QWCli.Color(enabled: true)
    #expect(enabled.thinking == "\u{001B}[2;90m")
    #expect(enabled.reset == "\u{001B}[0m")
    #expect(enabled.prompt == "\u{001B}[1;36m")
    #expect(enabled.systemNotice == "\u{001B}[33m")
    #expect(enabled.dim == "\u{001B}[2m")
    #expect(enabled.bold == "\u{001B}[1m")

    let forcedOn = QWCli.Color.auto(force: true)
    #expect(forcedOn.enabled == true)
    let forcedOff = QWCli.Color.auto(force: false)
    #expect(forcedOff.enabled == false)
}

@Test("QWCli.resolveKVMode: f16, q8, q4 case-insensitive parsing and error on invalid")
func resolveKVModeValidation() throws {
    #expect(try QWCli.resolveKVMode("f16") == .f16)
    #expect(try QWCli.resolveKVMode("F16") == .f16)
    #expect(try QWCli.resolveKVMode("  q8  ") == .q8)
    #expect(try QWCli.resolveKVMode("Q8") == .q8)
    #expect(try QWCli.resolveKVMode("q4") == .q4)
    #expect(try QWCli.resolveKVMode("Q4") == .q4)

    #expect(throws: QWCli.CLIError.invalidKVMode("fp32")) {
        try QWCli.resolveKVMode("fp32")
    }
    #expect(throws: QWCli.CLIError.invalidKVMode("q2")) {
        try QWCli.resolveKVMode("q2")
    }
}

@Test("QWCli.validateContextBudget: accepts up to 16M tokens, rejects <=0 or >cap")
func validateContextBudgetBounds() throws {
    // Valid context budgets (powers of two through 1M and beyond-1M extrapolation up to 16M)
    try QWCli.validateContextBudget(tokens: 1)
    try QWCli.validateContextBudget(tokens: 4096)
    try QWCli.validateContextBudget(tokens: 32768)
    try QWCli.validateContextBudget(tokens: 262144)
    try QWCli.validateContextBudget(tokens: 1_048_576)
    try QWCli.validateContextBudget(tokens: 4_194_304)
    try QWCli.validateContextBudget(tokens: 16_777_216)

    // Invalid budgets: zero, negative, and over ceiling (default 16M and explicit 1M)
    #expect(throws: QWCli.CLIError.invalidContextBudget(0, max: 16_777_216)) {
        try QWCli.validateContextBudget(tokens: 0)
    }
    #expect(throws: QWCli.CLIError.invalidContextBudget(-100, max: 16_777_216)) {
        try QWCli.validateContextBudget(tokens: -100)
    }
    #expect(throws: QWCli.CLIError.invalidContextBudget(16_777_217, max: 16_777_216)) {
        try QWCli.validateContextBudget(tokens: 16_777_217)
    }
    #expect(throws: QWCli.CLIError.invalidContextBudget(1_048_577, max: 1_048_576)) {
        try QWCli.validateContextBudget(tokens: 1_048_577, maxTokens: 1_048_576)
    }
}

@Test("QWCli.MultimodalInputOptions: validates existing and missing input paths")
func multimodalInputOptionsValidation() throws {
    let empty = QWCli.MultimodalInputOptions()
    #expect(!empty.hasInputs)
    try empty.validate()

    let nonExistent = QWCli.MultimodalInputOptions(imagePath: "/nonexistent/test_image.jpg")
    #expect(nonExistent.hasInputs)
    #expect(throws: QWCli.CLIError.inputFileNotFound("/nonexistent/test_image.jpg")) {
        try nonExistent.validate()
    }

    // Existing temp file passes validation
    let tmpFile = FileManager.default.temporaryDirectory
        .appendingPathComponent("test_qwg_media_\(UUID().uuidString).png").path
    FileManager.default.createFile(atPath: tmpFile, contents: Data([0x00, 0x01]))
    defer { try? FileManager.default.removeItem(atPath: tmpFile) }

    let validImg = QWCli.MultimodalInputOptions(imagePath: tmpFile)
    #expect(validImg.hasInputs)
    try validImg.validate()
}

@Test("lazy Python venv: created once with one status line, reused silently, rebuilt on demand")
func lazyPythonVenvLifecycle() throws {
    let fm = FileManager.default
    let tmp = fm.temporaryDirectory.appendingPathComponent("qwg_venv_test_\(UUID().uuidString)", isDirectory: true)
    defer { try? fm.removeItem(at: tmp) }
    let venvDir = tmp.appendingPathComponent("Application Support/Qwegn/venv", isDirectory: true)
    let supportRoot = tmp.appendingPathComponent("share/qwegn", isDirectory: true)
    try fm.createDirectory(at: supportRoot, withIntermediateDirectories: true)

    var lines: [String] = []
    let py1 = try QWCli.ensurePythonEnvironment(
        venvDir: venvDir, supportRoot: supportRoot, rebuild: false, skipPipInstall: true,
        onProgress: { lines.append($0) }
    )
    #expect(lines == ["Creating Python environment…"])
    #expect(fm.isExecutableFile(atPath: py1.path))
    #expect(fm.fileExists(atPath: venvDir.appendingPathComponent(".requirements.stamp").path))

    // Second call reuses the existing venv silently.
    let py2 = try QWCli.ensurePythonEnvironment(
        venvDir: venvDir, supportRoot: supportRoot, rebuild: false, skipPipInstall: true,
        onProgress: { lines.append($0) }
    )
    #expect(py2 == py1)
    #expect(lines.count == 1)

    // quantizePlan threads the resolved venv python into argv[0].
    let plan = QWCli.quantizePlan(
        repo: "org/model",
        outPack: tmp.appendingPathComponent("out-pack"),
        quant: "q4g",
        scriptsDir: supportRoot.appendingPathComponent("Scripts"),
        pythonURL: py1
    )
    #expect(plan.command.first == py1.path)

    // Rebuild (qwg init --python) recreates the venv and emits the status line once.
    let sentinel = venvDir.appendingPathComponent("stale_marker")
    try Data("x".utf8).write(to: sentinel)
    _ = try QWCli.ensurePythonEnvironment(
        venvDir: venvDir, supportRoot: supportRoot, rebuild: true, skipPipInstall: true,
        onProgress: { lines.append($0) }
    )
    #expect(lines == ["Creating Python environment…", "Creating Python environment…"])
    #expect(!fm.fileExists(atPath: sentinel.path))
}

@Test("uninstall.sh removes staged pkg files and preserves ~/.qwg")
func uninstallScriptRemovesPkgFilesAndKeepsUserDotQwg() throws {
    let fm = FileManager.default
    var root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    for _ in 0..<6 {
        if fm.fileExists(atPath: root.appendingPathComponent("Scripts/uninstall.sh").path) { break }
        root = root.deletingLastPathComponent()
    }
    let uninstall = root.appendingPathComponent("Scripts/uninstall.sh")
    #expect(fm.isExecutableFile(atPath: uninstall.path))

    let tmp = fm.temporaryDirectory.appendingPathComponent("qwg_uninstall_test_\(UUID().uuidString)", isDirectory: true)
    defer { try? fm.removeItem(at: tmp) }
    let fakeRoot = tmp.appendingPathComponent("sysroot", isDirectory: true)
    let fakeHome = tmp.appendingPathComponent("home", isDirectory: true)
    let cli = fakeRoot.appendingPathComponent("usr/local/bin/qwg")
    let app = fakeRoot.appendingPathComponent("Applications/Qwegn.app/Contents/MacOS")
    let share = fakeRoot.appendingPathComponent("usr/local/share/qwegn")
    let userModels = fakeHome.appendingPathComponent(".qwg/models")
    for d in [cli.deletingLastPathComponent(), app, share, userModels] {
        try fm.createDirectory(at: d, withIntermediateDirectories: true)
    }
    try Data("#!/bin/sh\nexit 0\n".utf8).write(to: cli)
    let sentinel = userModels.appendingPathComponent("keep.qwp")
    try Data("weights".utf8).write(to: sentinel)
    try fm.copyItem(at: uninstall, to: share.appendingPathComponent("uninstall.sh"))

    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/bin/bash")
    p.arguments = [share.appendingPathComponent("uninstall.sh").path, "--root", fakeRoot.path, "--skip-pkgutil"]
    var env = ProcessInfo.processInfo.environment
    env["HOME"] = fakeHome.path
    p.environment = env
    p.standardOutput = Pipe()
    p.standardError = Pipe()
    try p.run()
    p.waitUntilExit()
    #expect(p.terminationStatus == 0)
    #expect(!fm.fileExists(atPath: cli.path))
    #expect(!fm.fileExists(atPath: fakeRoot.appendingPathComponent("Applications/Qwegn.app").path))
    #expect(!fm.fileExists(atPath: share.path))
    #expect(fm.fileExists(atPath: sentinel.path))
}

@Test("build_pkg.sh installer HTML resources are strict 7-bit ASCII with UTF-8 meta")
func buildPkgScriptIsStrictASCII() throws {
    let fm = FileManager.default
    var root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    for _ in 0..<6 {
        if fm.fileExists(atPath: root.appendingPathComponent("Scripts/build_pkg.sh").path) { break }
        root = root.deletingLastPathComponent()
    }
    let scriptURL = root.appendingPathComponent("Scripts/build_pkg.sh")
    let data = try Data(contentsOf: scriptURL)
    let nonASCII = data.filter { $0 >= 0x80 }
    #expect(nonASCII.isEmpty, "build_pkg.sh must remain pure 7-bit ASCII so Installer.app never renders mojibake")
    let text = String(decoding: data, as: UTF8.self)
    #expect(text.contains("<meta charset=\"utf-8\">"))
}

@Test("release.yml grants contents:write, installs MetalToolchain, and uploads .pkg + .tar.gz")
func releaseWorkflowHasWritePermissionsAndMetalToolchain() throws {
    let fm = FileManager.default
    var root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    for _ in 0..<6 {
        if fm.fileExists(atPath: root.appendingPathComponent(".github/workflows/release.yml").path) { break }
        root = root.deletingLastPathComponent()
    }
    let yml = try String(contentsOf: root.appendingPathComponent(".github/workflows/release.yml"), encoding: .utf8)
    #expect(yml.contains("contents: write"))
    #expect(yml.contains("MetalToolchain"))
    #expect(!yml.contains("--product qwg --product qwg-menu"))
    #expect(yml.contains("Qwegn-${VERSION}-macos-arm64.pkg"))
    #expect(yml.contains("qwegn-${GITHUB_REF_NAME}-macos-arm64.tar.gz"))
    let stepsRange = try #require(yml.range(of: "    steps:"))
    let preSteps = String(yml[..<stepsRange.lowerBound])
    #expect(!preSteps.contains("HOMEBREW_TAP_TOKEN"))
    #expect(!preSteps.contains("QWEGN_SITE_TOKEN"))
    #expect(!yml.contains("x-access-token:${HOMEBREW_TAP_TOKEN}@"))
    #expect(yml.contains("http.https://github.com/.extraheader"))
    #expect(yml.contains("trap 'rm -rf \"$TAP_DIR\"' EXIT"))
}

@Test("admissionPlanReport prices q4 (default), q8, and f16 on dense and MoE configs")
func admissionPlanReportPricesQ4Q8F16() throws {
    let fm = FileManager.default
    var root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    for _ in 0..<6 {
        if fm.fileExists(atPath: root.appendingPathComponent("Tests/QWCoreTests/Fixtures/qwen3_published_configs.json").path) { break }
        root = root.deletingLastPathComponent()
    }
    let catalogData = try Data(contentsOf: root.appendingPathComponent("Tests/QWCoreTests/Fixtures/qwen3_published_configs.json"))
    let catalog = try #require(JSONSerialization.jsonObject(with: catalogData) as? [String: Any])
    let tmp = fm.temporaryDirectory.appendingPathComponent("qwg_plan_test_\(UUID().uuidString)", isDirectory: true)
    try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: tmp) }

    for key in ["Qwen/Qwen3-8B", "Qwen/Qwen3-30B-A3B"] {
        let entry = try #require(catalog[key])
        let cfg = tmp.appendingPathComponent("\(key.replacingOccurrences(of: "/", with: "_")).json")
        try JSONSerialization.data(withJSONObject: entry).write(to: cfg)
        func kvBytes(_ mode: String) throws -> Int {
            let json = try QWCli.admissionPlanReport(configURL: cfg, contextTokens: 65_536, kvMode: mode, scratchMB: 256, capGB: 128)
            let obj = try #require(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
            let comps = try #require(obj["components"] as? [String: Any])
            return try #require(comps["kv_bytes"] as? Int)
        }
        let f16 = try kvBytes("f16")
        let q8 = try kvBytes("q8")
        let q4 = try kvBytes("q4")
        #expect(f16 == q8 * 2)
        #expect(q8 == q4 * 2)
        #expect(q4 > 0)
    }
}

@Test("admissionPlanReport admits ERNIE-5.5 hybrid HCA+MLA+LatentMoE on 128 GiB with 0 GDN state")
func admissionPlanReportErnie55() throws {
    let fm = FileManager.default
    let tmp = fm.temporaryDirectory.appendingPathComponent("qwg_ernie_plan_\(UUID().uuidString)", isDirectory: true)
    try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: tmp) }
    let cfgURL = tmp.appendingPathComponent("config.json")
    let cfg = """
    {
      "model_type": "ernie5_5_moe",
      "hidden_size": 4096,
      "intermediate_size": 14336,
      "vocab_size": 201216,
      "num_hidden_layers": 43,
      "num_nextn_predict_layers": 1,
      "mtp_shared_last_layer": true,
      "compress_ratios": [128,128,128,128,128,128,128,-2,128,128,128,128,128,128,-2,128,128,128,128,128,128,-2,128,128,128,128,128,128,-2,128,128,128,128,128,128,-2,128,128,128,128,128,128,-2,-2],
      "rms_norm_eps": 1e-6,
      "max_position_embeddings": 1048576,
      "num_attention_heads": 64,
      "num_key_value_heads": 1,
      "head_dim": 512,
      "qk_nope_head_dim": 448,
      "qk_rope_head_dim": 64,
      "v_head_dim": 512,
      "q_lora_rank": 1024,
      "kv_lora_rank": 512,
      "o_groups": 8,
      "o_lora_rank": 1024,
      "sliding_window": 128,
      "compress_rope_theta": 160000.0,
      "rope_theta": 8000000,
      "hybrid_mla_attention": "mqa_dsa",
      "hybrid_mla_num_attention_heads": 64,
      "hybrid_mla_q_lora_rank": 1024,
      "hybrid_mla_kv_lora_rank": 512,
      "hybrid_mla_qk_nope_head_dim": 192,
      "hybrid_mla_qk_rope_head_dim": 64,
      "hybrid_mla_v_head_dim": 256,
      "index_n_heads": 64,
      "index_head_dim": 128,
      "index_topk": 2048,
      "enable_hyper_connections": true,
      "hc_mult": 4,
      "hc_sinkhorn_iters": 20,
      "hc_eps": 1e-6,
      "hidden_act": "situ",
      "first_k_dense_replace": 1,
      "n_routed_experts": 512,
      "num_experts_per_tok": 10,
      "moe_intermediate_size": 2048,
      "moe_latent_size": 2048,
      "moe_split_feature_routing": true,
      "routed_scaling_factor_learnable": true,
      "n_shared_experts": 1,
      "scoring_func": "sigmoid",
      "multimax": "lm_head",
      "eos_token_id": 2
    }
    """
    try Data(cfg.utf8).write(to: cfgURL)
    let reportJSON = try QWCli.admissionPlanReport(configURL: cfgURL, contextTokens: 131_072, kvMode: "q4", scratchMB: 512, capGB: 128)
    let obj = try #require(JSONSerialization.jsonObject(with: Data(reportJSON.utf8)) as? [String: Any])
    #expect(obj["admit"] as? Bool == true)
    #expect(obj["mzf_mode"] as? String == "auto")
    #expect(obj["resolved_mzf_mode"] as? String == "off")
    let comps = try #require(obj["components"] as? [String: Any])
    #expect(comps["gdn_state_bytes"] as? Int == 0)
    #expect((comps["kv_bytes"] as? Int ?? 0) < (600 << 20))

    func kvBytes(mzf: QWMZFMode, m5: Bool, mma: Bool, expectedResolved: String) throws -> Int {
        let j = try QWCli.admissionPlanReport(
            configURL: cfgURL, contextTokens: 131_072, kvMode: "q4", scratchMB: 512, capGB: 128,
            mzfMode: mzf, isMetal4TensorCapable: m5, supportsSimdgroupMMA: mma
        )
        let d = try #require(JSONSerialization.jsonObject(with: Data(j.utf8)) as? [String: Any])
        #expect(d["mzf_mode"] as? String == mzf.rawValue)
        #expect(d["resolved_mzf_mode"] as? String == expectedResolved)
        let c = try #require(d["components"] as? [String: Any])
        return try #require(c["kv_bytes"] as? Int)
    }
    let kvM5Auto = try kvBytes(mzf: .auto, m5: true, mma: true, expectedResolved: "polar_nax")
    let kvM5Off = try kvBytes(mzf: .off, m5: true, mma: true, expectedResolved: "off")
    #expect(kvM5Auto < kvM5Off)
    let kvM1Auto = try kvBytes(mzf: .auto, m5: false, mma: true, expectedResolved: "off")
    let kvM1Polar = try kvBytes(mzf: .polarNAX, m5: false, mma: true, expectedResolved: "polar_nax")
    #expect(kvM1Polar < kvM1Auto)
    #expect(kvM1Auto == kvM5Off)
    #expect(kvM1Polar == kvM5Auto)
}

@Test("pull checkpoint relative path guard blocks traversal and allows nested checkpoint assets")
func validatedRelativeDestinationGuard() throws {
    let root = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        .appendingPathComponent("qwg_pull_guard_\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }

    let ok = try QWCli.validatedRelativeDestination(baseDir: root, relativePath: "weights/model.safetensors")
    #expect(ok.lastPathComponent == "model.safetensors")
    #expect(ok.path.hasPrefix(root.resolvingSymlinksInPath().standardizedFileURL.path + "/"))

    for bad in ["../escape.bin", "weights/../../escape.bin", "/etc/passwd", "~/secret", ""] {
        #expect(throws: Error.self) {
            _ = try QWCli.validatedRelativeDestination(baseDir: root, relativePath: bad)
        }
    }
}

@Test("inspect report distinguishes hq, aq, shvq, and q4g tensor kinds")
func inspectReportDistinguishesHQAndAQKinds() throws {
    let dir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        .appendingPathComponent("qwg_inspect_kinds_\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }

    let packURL = dir.appendingPathComponent("model.qwp")
    let headerObj: [String: Any] = [
        "provenance": [
            "geometry_hash": QWQuant.geometryHash,
            "source": "synth",
            "sha256_source": "deadbeef",
        ],
        "tensors": [
            "w_q4g": ["shape": [32, 64], "hq4_off": 12],
            "w_hq4": ["shape": [32, 64], "hq4_off": 12, "hq": ["bits": 4, "group": 32]],
            "w_hq8": ["shape": [32, 64], "hq4_off": 12, "hq": ["bits": 8, "group": 32]],
            "w_aq4": ["shape": [32, 64], "hq4_off": 12, "hq": ["bits": 4, "group": 32, "vq": "aq"]],
            "w_shvq": ["shape": [32, 64], "hq4_off": 12, "hq": ["bits": 4, "group": 32, "vq": "shvq1"]],
            "w_hq4a8": ["shape": [32, 64], "hq4_off": 12, "hq": ["bits": 4, "group": 64, "vq": "hq4a8"]],
            "w_hq8a8": ["shape": [32, 64], "hq4_off": 12, "hq": ["bits": 8, "group": 64, "vq": "hq8a8"]],
            "w_w4a8": ["shape": [32, 64], "hq4_off": 12, "hq": ["bits": 4, "group": 64, "vq": "w4a8"]],
            "w_swar3": ["shape": [32, 64], "hq4_off": 12, "hq": ["bits": 3, "group": 64, "vq": "swar1"]],
        ],
    ]
    let hdrData = try JSONSerialization.data(withJSONObject: headerObj, options: [.sortedKeys])
    var fileData = Data("QWP1".utf8)
    var hdrLen = UInt64(hdrData.count).littleEndian
    withUnsafeBytes(of: &hdrLen) { fileData.append(contentsOf: $0) }
    fileData.append(hdrData)
    try fileData.write(to: packURL)

    let reportJSON = try QWCli.inspectReport(packURL: packURL)
    let obj = try #require(JSONSerialization.jsonObject(with: Data(reportJSON.utf8)) as? [String: Any])
    let table = try #require(obj["table"] as? [[String: Any]])
    let kinds = Dictionary(uniqueKeysWithValues: table.compactMap { row -> (String, String)? in
        guard let n = row["name"] as? String, let k = row["kind"] as? String else { return nil }
        return (n, k)
    })
    #expect(kinds["w_q4g"] == "q4g")
    #expect(kinds["w_hq4"] == "hq4_g32")
    #expect(kinds["w_hq8"] == "hq8_g32")
    #expect(kinds["w_aq4"] == "aq4_g32")
    #expect(kinds["w_shvq"] == "shvq4_g32")
    #expect(kinds["w_hq4a8"] == "hq4a8_g64")
    #expect(kinds["w_hq8a8"] == "hq8a8_g64")
    #expect(kinds["w_w4a8"] == "w4a8_g64")
    #expect(kinds["w_swar3"] == "swar3_g64")
}

@Test("isSupportedQuantSpec accepts HQ/SHVQ/Tile16 and rejects Q8/AQ/invalid specs")
func supportedQuantSpecGrammar() {
    let accepted = [
        "q4g", "hq4_g32_m5", "hq8_g32", "shvq4_g64", "shvq15_g64",
        "w4a8", "w4a8_g64", "w4a8_g128", "w4a8_g256",
        "w8a8", "w8a8_g64", "w8a8_g128",
        "W4A8_G64", "W8A8_G128",
    ]
    for spec in accepted {
        #expect(QWCli.isSupportedQuantSpec(spec), "expected accepted: \(spec)")
    }
    let rejected = [
        "q8", "q8_0", "aq4_g32", "w4a8_g32", "w8a8_g32", "w8a8_g256",
        "hq5_g32", "hq8_g32_m5", "shvq5_g64", "",
    ]
    for spec in rejected {
        #expect(!QWCli.isSupportedQuantSpec(spec), "expected rejected: \(spec)")
    }
}

@Test("validateQuantSpecs enforces basis consistency across overrides")
func quantSpecBasisConsistency() {
    #expect(QWCli.validateQuantSpecs(quant: "w4a8_g64", headQuant: "w8a8_g64") == nil)
    #expect(QWCli.validateQuantSpecs(quant: "hq4_g64", denseQuant: "hq8_g32", headQuant: "hq8_g32") == nil)
    #expect(QWCli.validateQuantSpecs(quant: "w4a8_g64", headQuant: "hq8_g32") != nil)
    #expect(QWCli.validateQuantSpecs(quant: "hq4_g32_m5", headQuant: "w8a8_g64") != nil)
    #expect(QWCli.validateQuantSpecs(quant: "w4a8_g64", expertQuant: "shvq4_g64") != nil)
}

@Test("quantizePlan forwards Tile16 overrides, --head-quant, and --ngram-quant")
func quantizePlanTile16Overrides() {
    let scripts = URL(fileURLWithPath: "/tmp/repo/Scripts")
    let out = URL(fileURLWithPath: "/tmp/out-pack")
    let plan = QWCli.quantizePlan(
        repo: "org/model",
        outPack: out,
        quant: "w4a8_g64",
        scriptsDir: scripts,
        denseQuant: "w4a8_g64",
        expertQuant: "w4a8_g64",
        expertDownQuant: "w4a8_g64",
        headQuant: "w8a8_g64",
        ngramQuant: "vq4_g32"
    )
    let tail = Array(plan.command.dropFirst(2))
    let expected = [
        "--model", "org/model",
        "--out", "/tmp/out-pack",
        "--quant", "w4a8_g64",
        "--dense-quant", "w4a8_g64",
        "--expert-quant", "w4a8_g64",
        "--expert-down-quant", "w4a8_g64",
        "--head-quant", "w8a8_g64",
        "--ngram-quant", "vq4_g32",
    ]
    #expect(tail.elementsEqual(expected))
}
