// QwgBenchRecord.swift — Live `qwg bench m1 --record` soak producer (CPU harness + neutral engine pack soak).

import ArgumentParser
import Darwin
import Foundation
import QWCli
import QWCore
import QWEngine
import QWQuant
import QWToken

enum QwgBenchRecorder {
    private static let corpusLine =
        "The capital of France is Paris. The largest ocean on Earth is the Pacific Ocean. "
        + "Water boils at 100 degrees Celsius at sea level. The planet known as the red planet is Mars. "
        + "The chemical symbol for gold is Au. "

    static func run(
        harness: Bool,
        pack: String?,
        assetsOverride: String?,
        steps: Int,
        window: Int,
        rows: Int,
        maxTokens: Int,
        prefillModeRaw: String?,
        exportPath: String?,
        baselinesPath: String?,
        ratchetUpdate: Bool,
        force: Bool
    ) throws {
        let fm = FileManager.default
        let repoRoot = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
        let buildDir = repoRoot.appendingPathComponent(".build", isDirectory: true)
        try? fm.createDirectory(at: buildDir, withIntermediateDirectories: true)
        let resolvedExport = exportPath.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
            ?? QWCli.SoakRecorder.exportURL(in: buildDir)
        try? fm.removeItem(at: resolvedExport)
        var recorder = QWCli.SoakRecorder(url: resolvedExport)

        if harness {
            if ratchetUpdate {
                FileHandle.standardError.write(Data("[m1] REFUSING baseline write from CPU-only harness\n".utf8))
                throw ExitCode(2)
            }
            let started = Date()
            let samples = QWCli.LocalSoak.run(.init(steps: steps, window: window, rows: rows))
            try recorder.record(samples)
            let wall = Date().timeIntervalSince(started)
            print("[m1] local reference soak: \(steps) steps in \(String(format: "%.1f", wall)) s (\(samples.count) windows) — no model, no GPU, no arena")
            print("[m1] export: \(resolvedExport.path)")
            let verdict = QWCli.verifySoak(samples: samples)
            for line in verdict.lines { print(line) }
            print(verdict.allPass ? "[m1] VERDICT: PASS" : "[m1] VERDICT: FAIL")
            if !verdict.allPass { throw ExitCode(1) }
            return
        }

        guard let packPath = pack, !packPath.isEmpty else {
            FileHandle.standardError.write(Data("[m1] a --pack PATH or --harness is required with --record\n".utf8))
            throw ExitCode(2)
        }
        try runEngineSoak(
            packPath: packPath,
            assetsOverride: assetsOverride,
            steps: steps,
            window: window,
            maxTokens: maxTokens,
            prefillModeRaw: prefillModeRaw,
            exportURL: resolvedExport,
            recorder: &recorder,
            repoRoot: repoRoot,
            baselinesPath: baselinesPath,
            ratchetUpdate: ratchetUpdate,
            force: force
        )
    }

    private static func runEngineSoak(
        packPath: String,
        assetsOverride: String?,
        steps: Int,
        window: Int,
        maxTokens: Int,
        prefillModeRaw: String?,
        exportURL: URL,
        recorder: inout QWCli.SoakRecorder,
        repoRoot: URL,
        baselinesPath: String?,
        ratchetUpdate: Bool,
        force: Bool
    ) throws {
        let modelLocation = try QWModelLocation(
            url: URL(fileURLWithPath: (packPath as NSString).expandingTildeInPath),
            assetsOverride: assetsOverride.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        )
        if !force {
            let coMemGiB = coRunnerMemGiB()
            print(String(format: "[m1] co-runner memory census: %.1f GiB resident", coMemGiB))
            if coMemGiB >= 4.0 {
                FileHandle.standardError.write(Data("[m1] ABORT: co-tenant holds \(String(format: "%.1f", coMemGiB)) GiB; pass --force for smoke\n".utf8))
                throw ExitCode(4)
            }
        }
        let prefillMode = prefillModeRaw == "naive" ? "naive" : "chunked"
        let tLoad = Date()
        let options = QWEngineBuildOptions(
            packPath: (packPath as NSString).expandingTildeInPath,
            maxTokens: maxTokens,
            mtpDrafts: 0,
            gdnPrefill: prefillMode
        )
        let engine = try QWEngine(options: options)
        let initRep = engine.report
        print(String(format: "[m1] engine ready in %.1f s (arena %.2f GiB, weights %.2f/%.2f GiB)",
                     Date().timeIntervalSince(tLoad), Double(initRep.arenaBytes) / 1_073_741_824,
                     Double(initRep.weightUsedBytes) / 1_073_741_824,
                     Double(initRep.weightReservedBytes) / 1_073_741_824))

        guard let tokURL = QWTokenizer.resolveTokenizerFile(in: modelLocation.assets) else {
            throw NSError(domain: "QwgBenchRecord", code: 2, userInfo: [NSLocalizedDescriptionKey: "Missing tokenizer.json/tekken.json"])
        }
        let tokJSON = try Data(contentsOf: tokURL)
        let tokenizer = try QWTokenizer(json: tokJSON)
        let paragraph = try tokenizer.encode(corpusLine)
        var promptIds: [Int] = []
        while promptIds.count < 64 { promptIds += paragraph }
        let seed = Array(promptIds.prefix(64))

        _ = try engine.generate(
            request: QWGenerationRequest(
                prompt: seed,
                maxNew: 40,
                sampling: .greedy,
                speculative: QWSpeculativeParameters(enabled: false, mtpDrafts: 0)
            ),
            onToken: nil
        )
        print("[m1] warmup: 1 session cycle (64-token prefill + 40 steps) discarded")

        var samples: [QWCli.SoakSample] = []
        var done = 0
        let soakStart = Date()
        while done < steps {
            let n = min(window, steps - done)
            var times: [Double] = []
            times.reserveCapacity(n)
            var lastTick = QWCli.ProcessTelemetry.clockGetNanos()
            _ = try engine.generate(
                request: QWGenerationRequest(
                    prompt: seed,
                    maxNew: n,
                    sampling: .greedy,
                    speculative: QWSpeculativeParameters(enabled: false, mtpDrafts: 0)
                )
            ) { _ in
                let now = QWCli.ProcessTelemetry.clockGetNanos()
                times.append(Double(now - lastTick) / 1_000_000)
                lastTick = now
                return true
            }
            done += n
            let ordered = times.sorted()
            let wallMs = ordered.reduce(0, +)
            let rep = engine.report
            let sample = QWCli.SoakSample(
                steps: done,
                windowTps: wallMs > 0 ? Double(n) / (wallMs / 1000.0) : 0,
                windowP50Ms: percentile(ordered, 0.50),
                windowP95Ms: percentile(ordered, 0.95),
                steadyAllocs: rep.steadyAllocations ?? 0,
                rssKb: QWCli.ProcessTelemetry.rssKb(),
                fds: QWCli.ProcessTelemetry.fdCount(),
                cbErrors: rep.commandBufferErrors,
                kvFreePages: rep.freeKVPages,
                source: QWCli.SoakSample.engineSource,
                sampledAt: Date(),
                label: "engine decode soak — \(modelLocation.weights.lastPathComponent)",
                kind: QWCli.SoakSample.windowKind
            )
            samples.append(sample)
            try recorder.record(sample)
            print(String(format: "[m1] soak %5d/%d  %.1f t/s  p50 %.1f ms  p95 %.1f ms  allocs %d  RSS %lld MiB  fd %d",
                         done, steps, sample.windowTps, sample.windowP50Ms, sample.windowP95Ms,
                         sample.steadyAllocs, sample.rssKb / 1024, sample.fds))
        }
        print("[m1] export: \(exportURL.path)")
        print(String(format: "[m1] soak wall %.0f s · %d steps", Date().timeIntervalSince(soakStart), done))
        let verdict = QWCli.verifySoak(samples: samples)
        for line in verdict.lines { print(line) }
        let pass = verdict.allPass
        if ratchetUpdate {
            let baselineURL = URL(fileURLWithPath: baselinesPath ?? (repoRoot.path + "/Scripts/bench/baselines.json"))
            guard pass, !force else {
                FileHandle.standardError.write(Data("[m1] REFUSING baseline write: run did not certify\n".utf8))
                throw ExitCode(1)
            }
            var metrics = (try? QWCli.Baselines.load(baselineURL))?.metrics ?? [:]
            for (key, value) in verdict.metrics {
                metrics[key] = QWCli.Metric(value, QWCli.ratchetDirections[key] ?? .lower, "")
            }
            let baselines = QWCli.Baselines(date: ISO8601DateFormatter().string(from: Date()), machine: "Apple Silicon", metrics: metrics)
            try baselines.save(baselineURL)
            print("[m1] baseline written: \(baselineURL.path) (\(metrics.count) metrics)")
        }
        print(pass ? "[m1] VERDICT: PASS" : "[m1] VERDICT: FAIL")
        if !pass { throw ExitCode(1) }
    }

    private static func percentile(_ sorted: [Double], _ q: Double) -> Double {
        guard !sorted.isEmpty else { return 0 }
        let idx = min(sorted.count - 1, max(0, Int((q * Double(sorted.count)).rounded(.up)) - 1))
        return sorted[idx]
    }

    private static func coRunnerMemGiB() -> Double {
        let watched: Set<String> = ["MLXCore", "mlx-serve", "python3.13"]
        var pids = [Int32](repeating: 0, count: 8192)
        let bytes = pids.withUnsafeMutableBytes { proc_listallpids($0.baseAddress, Int32($0.count)) }
        var totalBytes: UInt64 = 0
        for i in 0..<max(0, Int(bytes) / MemoryLayout<Int32>.size) {
            let pid = pids[i]
            if pid <= 0 { continue }
            var pathBuf = [CChar](repeating: 0, count: 4096)
            let n = proc_pidpath(pid, &pathBuf, UInt32(pathBuf.count))
            if n <= 0 { continue }
            let path = pathBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            guard let base = path.split(separator: "/").last, watched.contains(String(base)) else { continue }
            let ps = Process()
            ps.executableURL = URL(fileURLWithPath: "/bin/ps")
            ps.arguments = ["-o", "rss=", "-p", String(pid)]
            let pipe = Pipe(); ps.standardOutput = pipe
            try? ps.run(); ps.waitUntilExit()
            let rss = (String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            totalBytes += UInt64((Double(rss) ?? 0) * 1024)
        }
        return Double(totalBytes) / 1_073_741_824
    }
}
