// swift-tools-version: 6.2
// qwegine — native Swift+Metal inference engine for Qwen3.8-27B (M5 Max).
// Strict layered DAG: a target may depend only on targets in lower layers.
//   L0 QWCore | L1 QWHAL QWQuant QWRope QWToken | L2 QWAlloc | L3 QWGEMM QWKV
//   L4 QWNorm QWAttn QWGDN QWMLP | L5 QWHead QWState | L6 QWMTP QWMM
//   L7 QWEngine | L8 qwg
import PackageDescription

let targetPaths: [String: String] = [
    // Foundation (L0–L2)
    "QWCore": "Sources/Foundation/QWCore",
    "QWHAL": "Sources/Foundation/QWHAL",
    "QWMetalCounterSupport": "Sources/Foundation/QWMetalCounterSupport",
    "QWAlloc": "Sources/Foundation/QWAlloc",
    "QWQuant": "Sources/Foundation/QWQuant",
    "QWLoad": "Sources/Foundation/QWLoad",
    // Operators (L1, L3–L5)
    "QWGEMM": "Sources/Operators/QWGEMM",
    "QWNorm": "Sources/Operators/QWNorm",
    "QWRope": "Sources/Operators/QWRope",
    "QWKV": "Sources/Operators/QWKV",
    "QWAttn": "Sources/Operators/QWAttn",
    "QWGDN": "Sources/Operators/QWGDN",
    "QWMLP": "Sources/Operators/QWMLP",
    "QWHyperPLE": "Sources/Operators/QWHyperPLE",
    "QWHead": "Sources/Operators/QWHead",
    // Subsystems (L1.5, L4–L6)
    "QWDecision": "Sources/Subsystems/QWDecision",
    "QWMTP": "Sources/Subsystems/QWMTP",
    "QWToken": "Sources/Subsystems/QWToken",
    "QWVision": "Sources/Subsystems/QWVision",
    "QWMM": "Sources/Subsystems/QWMM",
    // Runtime (L7)
    "QWEngine": "Sources/Runtime/QWEngine",
    // Apps (L7.5–L8.5)
    "QWSMCHelper": "Sources/Apps/QWSMCHelper",
    "qwg-smc-helper": "Sources/Apps/QWSMCHelperEntry",
    "QWCli": "Sources/Apps/QWCli",
    "QWServer": "Sources/Apps/QWServer",
    "qwg": "Sources/Apps/qwg",
    "QWMenuBarUI": "Sources/Apps/QWMenuBar",
    "qwg-menu": "Sources/Apps/QWMenuBarEntry",
    "QWBenchKernels": "Sources/Apps/QWBenchKernels",
]

let swiftWarningsAsErrors: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .unsafeFlags(["-warnings-as-errors"]),
]

func T(_ name: String, _ deps: [String] = []) -> Target {
    .target(name: name, dependencies: deps.map { Target.Dependency.byName(name: $0) },
            path: targetPaths[name],
            swiftSettings: swiftWarningsAsErrors)
}

// (module, test-target-name)
let components: [(String, String)] = [
    ("QWCore", "QWCoreTests"), ("QWHAL", "QWHALTests"), ("QWAlloc", "QWAllocTests"),
    ("QWQuant", "QWQuantTests"), ("QWGEMM", "QWGEMMTests"), ("QWNorm", "QWNormTests"),
    ("QWRope", "QWRopeTests"), ("QWKV", "QWKVTests"), ("QWGDN", "QWGDNTests"),
    ("QWAttn", "QWAttnTests"),
    ("QWMLP", "QWMLPTests"), ("QWHead", "QWHeadTests"), ("QWMTP", "QWMTPTests"),
    ("QWLoad", "QWLoadTests"),
    ("QWEngine", "QWEngineTests"),
    ("QWToken", "QWTokenTests"), ("QWDecision", "QWDecisionTests"), ("QWMM", "QWMMTests"),
    // C22: CLI logic as a library (the executable is a thin parser shell).
    ("QWCli", "QWCliTests"),
    ("QWServer", "QWServerTests"),
    ("QWMenuBarUI", "QWMenuBarTests"),
]

var targets: [Target] = [
    // Layer 0 — host-only, zero Metal.
    T("QWCore"),
    // Layer 1 (QWRope: L1→L2 via QWHAL/QWAlloc for its encoder; still acyclic)
    T("QWHAL", ["QWCore", "QWMetalCounterSupport"]),
    T("QWQuant", ["QWCore"]),
    // QWRope tables are pure host math, but the apply-encoder needs Metal →
    // it sits above HAL/Alloc (spec 07: tables + ONE apply kernel for C08/C09/C16).
    T("QWRope", ["QWCore", "QWHAL", "QWAlloc"]),
    T("QWToken", ["QWCore"]),
    // Layer 1.5 — pure-host decision framing, calibration, and typed decoding (zero Metal).
    T("QWDecision", ["QWCore", "QWToken"]),
    // Layer 2
    T("QWAlloc", ["QWCore", "QWHAL", "QWQuant"]),
    // LOAD-PATH DRY (2026-10-17): the one pack→memory mover both engines use.
    T("QWLoad", ["QWCore", "QWHAL", "QWQuant", "QWAlloc"]),
    // Layer 3
    T("QWGEMM", ["QWCore", "QWHAL", "QWAlloc", "QWQuant", "QWLoad"]),
    T("QWKV", ["QWCore", "QWHAL", "QWAlloc"]),
    // Layer 4
    T("QWNorm", ["QWCore", "QWHAL", "QWAlloc", "QWGEMM"]),
    T("QWAttn", ["QWCore", "QWHAL", "QWAlloc", "QWQuant", "QWGEMM", "QWKV", "QWRope"]),
    T("QWGDN", ["QWCore", "QWHAL", "QWAlloc", "QWGEMM"]),
    T("QWMLP", ["QWCore", "QWAlloc", "QWGEMM"]),
    T("QWHyperPLE", ["QWCore", "QWQuant", "QWHAL", "QWAlloc", "QWLoad", "QWGEMM"]),
    T("QWVision", ["QWCore", "QWHAL", "QWAlloc", "QWGEMM", "QWQuant"]),
    // Layer 5
    T("QWHead", ["QWCore", "QWHAL", "QWAlloc", "QWGEMM"]),
    // Layer 6
    // C16 draft chain: norms (enorm/hnorm/lns), the QWGEMM fc+seam, rope,
    // attn decode on its OWN kv slice, MLP, and the shared head. Grows with
    // the chain legs — each rung REUSES a shipped door (never a private copy).
    T("QWMTP", ["QWCore", "QWQuant", "QWHAL", "QWAlloc", "QWGEMM", "QWNorm", "QWRope", "QWKV", "QWAttn", "QWMLP", "QWHead", "QWLoad"]),
    T("QWMM", ["QWCore", "QWHAL", "QWAlloc", "QWToken", "QWVision"]),
    // Layer 7
    T("QWEngine", ["QWCore", "QWHAL", "QWAlloc", "QWGEMM", "QWNorm", "QWRope",
                   "QWKV", "QWAttn", "QWGDN", "QWMLP", "QWHyperPLE", "QWHead", "QWMTP",
                   "QWQuant", "QWVision", "QWMM", "QWMetalCounterSupport",
                   "QWLoad", "QWDecision"]),
    // Layer 0.5 — Shared AppleSMC IOKit client & LaunchDaemon helper protocol (zero engine deps).
    T("QWSMCHelper"),
    // Layer 7.5 — C22 CLI logic (library; needs pack format, KV types, geometry).
    T("QWCli", ["QWCore", "QWQuant", "QWKV", "QWDecision"]),
    // Layer 7.8 — Server logic (library; HTTP 1.1 + SSE + OpenAI/Ollama schemas + lifecycle actor).
    .target(name: "QWServer",
            dependencies: ["QWCore", "QWHAL", "QWQuant", "QWKV", "QWToken", "QWDecision", "QWVision", "QWMM",
                           "QWMTP", "QWEngine", "QWCli", "QWHead", "QWSMCHelper",
                           .product(name: "Jinja", package: "swift-jinja")],
            path: targetPaths["QWServer"],
            resources: [
                .copy("Resources/controlbar.html"),
                .copy("Resources/logo.svg"),
                .copy("Resources/css"),
                .copy("Resources/js"),
            ],
            swiftSettings: swiftWarningsAsErrors),
    // Layer 8 — CLI & minimal privileged SMC fan helper daemon.
    .executableTarget(name: "qwg",
                      dependencies: ["QWCore", "QWMTP", "QWEngine", "QWToken", "QWDecision", "QWCli", "QWKV", "QWServer", "QWSMCHelper",
                                     .product(name: "ArgumentParser", package: "swift-argument-parser")],
                      path: targetPaths["qwg"],
                      swiftSettings: swiftWarningsAsErrors),
    .executableTarget(name: "qwg-smc-helper",
                      dependencies: ["QWSMCHelper"],
                      path: targetPaths["qwg-smc-helper"],
                      swiftSettings: swiftWarningsAsErrors),
    // Layer 8.5 — Native macOS Menu Bar Controller library + thin entrypoint.
    T("QWMenuBarUI", ["QWCore", "QWHAL", "QWQuant", "QWKV", "QWToken", "QWServer", "QWSMCHelper"]),
    .executableTarget(name: "qwg-menu",
                      dependencies: ["QWMenuBarUI"],
                      path: targetPaths["qwg-menu"],
                      swiftSettings: swiftWarningsAsErrors),
    // The standalone kernel shootout: the families' decode GEMVs against the
    // incumbent's, and MLX's tile GEMM as the reference point. It writes the
    // winner map the engine plan reads.
    .executableTarget(name: "qwg-bench-kernels",
                      dependencies: ["QWCore", "QWHAL", "QWQuant"],
                      path: targetPaths["QWBenchKernels"],
                      swiftSettings: swiftWarningsAsErrors),
    .target(name: "QWMetalCounterSupport", path: targetPaths["QWMetalCounterSupport"],
            publicHeadersPath: "include"),
]
for (mod, test) in components {
    var deps: [Target.Dependency] = [.byName(name: mod)]
    // QWRopeTests reads f16 via the C04 converter; QWRope's own closure has no
    // QWQuant (rope math is quant-free by design) → test-only edge.
    if mod == "QWRope" || mod == "QWAttn" || mod == "QWGDN" { deps.append(.byName(name: "QWQuant")) }
    if mod == "QWDecision" { deps.append(contentsOf: [.byName(name: "QWCore"), .byName(name: "QWToken")]) }
    // QWKVTests drives arenas/HAL directly (page accounting, table mirrors).
    // QWMMTests parses golden JSON via the C17 value model.
    if mod == "QWMM" { deps.append(contentsOf: [.byName(name: "QWToken"), .byName(name: "QWVision")]) }
    // QWEngineTests binds planning laws and C19 plans without upward app edges.
    if mod == "QWEngine" {
        deps.append(contentsOf: [
            .byName(name: "QWCore"), .byName(name: "QWHAL"), .byName(name: "QWAlloc"),
            .byName(name: "QWQuant"), .byName(name: "QWKV"), .byName(name: "QWRope"),
            .byName(name: "QWAttn"), .byName(name: "QWGDN"),
            .byName(name: "QWMM"), .byName(name: "QWToken"), .byName(name: "QWDecision"),
            .byName(name: "QWGEMM"), .byName(name: "QWHyperPLE"), .byName(name: "QWVision"),
        ])
    }
    if mod == "QWKV" { deps.append(contentsOf: [.byName(name: "QWCore"), .byName(name: "QWHAL"), .byName(name: "QWAlloc")]) }
    // QWLoadTests race the mover against legacy bytes using lower-layer helpers only.
    if mod == "QWLoad" { deps.append(contentsOf: [.byName(name: "QWQuant"), .byName(name: "QWHAL")]) }
    // QWMLPTests cross-checks the batched FFN against the C05 ADR-001 GEMV
    // pipelines (the raced winners) and reads f16 via the C04 converter.
    if mod == "QWMLP" { deps.append(contentsOf: [.byName(name: "QWHAL"), .byName(name: "QWAlloc"), .byName(name: "QWGEMM"), .byName(name: "QWQuant")]) }
    // The CLI bindings live in the `qwg` executable target, and the
    // suite that holds them against the registry imports them from there.
    // The soak suite also runs the `m1` harness — the soak's producer —
    // in its own process, because the allocation law is only
    // attributable in a process that does nothing else.
    if mod == "QWCli" {
        deps.append(.byName(name: "qwg"))
        deps.append(.byName(name: "QWEngine"))
        deps.append(.byName(name: "QWDecision"))
        deps.append(.byName(name: "QWServer"))
        deps.append(.product(name: "ArgumentParser", package: "swift-argument-parser"))
    }
    if mod == "QWServer" { deps.append(contentsOf: [.byName(name: "QWEngine"), .byName(name: "QWToken"), .byName(name: "QWDecision"), .byName(name: "QWMM"), .byName(name: "QWVision"), .byName(name: "QWCli"), .byName(name: "QWSMCHelper")]) }
    if mod == "QWMenuBarUI" { deps.append(.byName(name: "QWServer")) }
    // Fixture dirs are read from the SOURCE tree via #filePath — declaring
    // them as resources would copy (and duplicate) big golden blobs, so
    // exclude them explicitly (silences the unhandled-file warnings).
    let excl: [String] = (mod == "QWQuant" || mod == "QWCli") ? ["fixtures"]
        : (mod == "QWEngine" || mod == "QWCore" ? ["Fixtures"] : [])
    targets.append(.testTarget(name: test, dependencies: deps, exclude: excl, swiftSettings: swiftWarningsAsErrors))
}

// Standalone C20 state reference harness tests (test-only harness in Tests/QWStateTests).
targets.append(.testTarget(
    name: "QWStateTests",
    dependencies: ["QWCore", "QWHAL", "QWAlloc", "QWKV", "QWToken"],
    path: "Tests/QWStateTests",
    swiftSettings: swiftWarningsAsErrors))

// FlashNext CPU reference + goldens; reads fixtures from source tree via #filePath.
targets.append(.testTarget(
    name: "QWFlashNextTests",
    dependencies: ["QWHyperPLE", "QWAttn", "QWEngine", "QWMTP", "QWCore", "QWQuant",
                   "QWHAL", "QWAlloc", "QWGEMM", "QWGDN", "QWRope"],
    path: "Tests/QWFlashNextTests",
    exclude: ["fixtures"],
    swiftSettings: swiftWarningsAsErrors))

// FlashNext Metal (GPU) goldens: the dense HQ4 kernels driven on FlashNext expert weights.
targets.append(.testTarget(
    name: "QWFlashNextMetalTests",
    dependencies: ["QWHyperPLE", "QWAttn", "QWEngine", "QWMTP", "QWCore", "QWQuant",
                   "QWHAL", "QWAlloc", "QWGEMM", "QWGDN", "QWRope"],
    path: "Tests/QWFlashNextMetalTests",
    swiftSettings: swiftWarningsAsErrors))

let package = Package(
    name: "qwegine",
    platforms: [.macOS(.v26)],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-jinja.git", from: "2.5.1"),
        // C22: Apple's argument parser — audited 2026-10-02 in a throwaway
        // clone: the ArgumentParser target SwiftPM links is pure string /
        // reflection code; the network + Process hits live only in
        // TestHelpers/Tools, which qwg never links.
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.8.2"),
    ],
    targets: targets
)
