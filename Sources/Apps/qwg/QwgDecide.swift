// QwgDecide.swift — `qwg decide` CLI for single-pass, multi-question, rubric, and JSONL stream decisions.

import ArgumentParser
import Darwin
import Foundation
import QWCli
import QWCore
import QWDecision
import QWEngine
import QWServer

struct Decide: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "decide",
        abstract: "Evaluate structured System-1/1.5 decision queries, rubrics, or JSONL streams locally or via qwg serve."
    )

    @Option(name: [.customLong("model"), .customShort("m")], help: "Model directory, ~/.qwg/models name, alias, or .aimodel bundle.")
    var model: String?

    @Option(name: .customLong("state"), help: "Inline text or JSON state to evaluate.")
    var state: String?

    @Option(name: .customLong("state-file"), help: "Path to a UTF-8 state file (or '-' to read stdin; JSONL path with --stream-jsonl).")
    var stateFile: String?

    @Flag(name: .customLong("json-state"), help: "Parse state or --state-file as structured JSON.")
    var jsonState: Bool = false

    @Option(name: [.customLong("question"), .customShort("q")], help: "Repeatable decision question instructions.")
    var questions: [String] = []

    @Option(name: .customLong("rubric"), help: "Path to a JSON rubric file ({questions, state?, layout?, anti_bias?, abstain_below?}).")
    var rubricPath: String?

    @Option(name: .customLong("kind"), help: "Decision kind (binary|choice|multiple|score|read|estimate|box|boxes).")
    var kind: String?

    @Option(name: .customLong("options"), help: "Repeatable option/level keys for choice, multiple, or score.")
    var options: [String] = []

    @Option(name: .customLong("labels"), help: "Comma-separated option/label list.")
    var labels: String?

    @Option(name: .customLong("layout"), help: "Packing layout: auto, accuracy, throughput, or coupled.")
    var layout: String?

    @Flag(name: .customLong("anti-bias"), help: "Average option probabilities across cyclic/reversed option orders.")
    var antiBias: Bool = false

    @Option(name: .customLong("abstain-below"), help: "Confidence threshold below which answers abstain.")
    var abstainBelow: Double?

    @Flag(name: .customLong("stream-jsonl"), help: "Stream JSONL records from --state-file or stdin, emitting one JSON verdict line per record.")
    var streamJsonl: Bool = false

    @Flag(name: .customLong("emit-logits"), help: "Include per-option probability distributions in --stream-jsonl output.")
    var emitLogits: Bool = false

    @Option(name: .customLong("min"), help: "Minimum value for estimate questions.")
    var minValue: Double?

    @Option(name: .customLong("max"), help: "Maximum value for estimate questions.")
    var maxValue: Double?

    @Option(name: .customLong("step"), help: "Step size for estimate questions.")
    var stepValue: Double?

    @Option(name: .customLong("unit"), help: "Optional unit label for read/estimate questions.")
    var unit: String?

    @Option(name: .customLong("read-kind"), help: "Read kind override (text|number|date|path).")
    var readKind: String?

    @Option(name: .customLong("max-boxes"), help: "Maximum instances for boxes questions (default 16).")
    var maxBoxes: Int?

    @Option(name: .customLong("score-readout"), help: "Score readout mode: mean, median, or argmax.")
    var scoreReadout: String?

    @Option(name: .customLong("truncation"), help: "Truncation policy: error, head, tail, middle, or auto_state.")
    var truncation: String?

    @Option(name: .customLong("chain"), help: "Decision head chain name (default: 'default').")
    var chain: String?

    @Option(name: .customLong("calibration"), help: "Optional calibration.json path overriding pack calibration.")
    var calibrationPath: String?

    @Option(name: .customLong("compute-unit"), help: "Compute unit preference: auto, metal, or ane.")
    var computeUnit: String?

    @Option(name: .customLong("server"), help: "Optional running QWServer base URL (e.g. http://127.0.0.1:8080).")
    var serverURL: String?

    @Option(name: .customLong("image"), help: "Repeatable path to an image file for multimodal vision decisions.")
    var images: [String] = []

    @Flag(name: .customLong("load-vision"), inversion: .prefixedNo, help: "Load or disable vision tower for multimodal decisions.")
    var loadVision: Bool?

    @Flag(name: .customLong("no-profile"), help: "Bypass ~/.qwg/settings.json defaults (hermetic mode).")
    var noProfile: Bool = false

    @Flag(name: .customLong("pretty"), help: "Pretty-print JSON output.")
    var pretty: Bool = false

    private struct ResolvedPlan {
        let questions: [QWDecisionQuestion]
        let wireQuestions: [Any]
        let defaultState: QWDecisionState
        let defaultRawState: Any?
        let scoreReadout: QWScoreReadout
        let truncation: QWTruncationPolicy?
        let truncationRaw: String?
        let layout: QWDecisionLayout?
        let antiBias: Bool
        let abstainBelow: Double?
        let chain: String
    }

    func run() async throws {
        let settings = noProfile ? nil : QWSettingsManager.shared.loadSettings()
        let plan = try buildPlan(settings: settings)
        let loadedImages = try loadImages()
        let encodedImages = loadedImages.map { "data:\($0.mimeType);base64,\($0.data.base64EncodedString())" }

        if let serverURL, !serverURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            if streamJsonl {
                try await runRemoteStream(baseURL: serverURL, plan: plan, encodedImages: encodedImages)
            } else {
                let rawState = try readSingleRawState(plan: plan)
                let data = try await postRemoteDecision(
                    baseURL: serverURL, plan: plan, rawState: rawState, encodedImages: encodedImages
                )
                printJSONBytes(data)
            }
            return
        }

        let runner = try await loadLocalRunner(settings: settings, hasImages: !loadedImages.isEmpty)
        if !loadedImages.isEmpty && !runner.backend.capabilities.hasVision {
            throw ValidationError(
                "Loaded decision pack does not support vision inputs (--image); text-only capabilities: \(runner.backend.capabilities.supportedKinds.joined(separator: ", "))."
            )
        }

        if streamJsonl {
            try await runLocalStream(runner: runner, plan: plan, imageData: loadedImages.map(\.data))
            return
        }

        let singleState = try readSingleDomainState(plan: plan)
        let req = QWDecisionRequest(
            state: singleState,
            questions: plan.questions,
            truncation: plan.truncation,
            chain: plan.chain,
            images: loadedImages.map(\.data),
            layout: plan.layout,
            antiBias: plan.antiBias
        )
        let response = try await runner.decide(req)
        let enc = JSONEncoder()
        enc.outputFormatting = pretty ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        print(String(decoding: try enc.encode(response), as: UTF8.self))
    }

    private func buildPlan(settings: QWServerSettings?) throws -> ResolvedPlan {
        var rubricObj: [String: Any]? = nil
        if let rp = rubricPath {
            let data = try Data(contentsOf: URL(fileURLWithPath: rp.expandingTildePath))
            guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw ValidationError("Rubric file '\(rp)' must be a JSON object.")
            }
            rubricObj = obj
        }

        let rawReadout = (scoreReadout ?? (rubricObj?["score_readout"] as? String)
            ?? settings?.decisionDefaultScoreReadout ?? "mean")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let resolvedReadout = QWScoreReadout(rawValue: rawReadout) else {
            throw ValidationError("Unsupported --score-readout '\(rawReadout)' (supported: mean, median, argmax).")
        }

        let rawTrunc = (truncation ?? (rubricObj?["truncation"] as? String) ?? settings?.decisionDefaultTruncation)?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let resolvedTrunc: QWTruncationPolicy?
        if let rawTrunc, !rawTrunc.isEmpty {
            guard let p = QWTruncationPolicy(rawValue: rawTrunc) else {
                throw ValidationError("Unsupported --truncation '\(rawTrunc)' (supported: error, head, tail, middle, auto_state).")
            }
            resolvedTrunc = p
        } else {
            resolvedTrunc = nil
        }

        let rawLayout = (layout ?? (rubricObj?["layout"] as? String))?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let resolvedLayout: QWDecisionLayout?
        if let rawLayout, !rawLayout.isEmpty {
            guard let l = QWDecisionLayout(rawValue: rawLayout) else {
                throw ValidationError("Unsupported --layout '\(rawLayout)' (supported: auto, accuracy, throughput, coupled).")
            }
            resolvedLayout = l
        } else {
            resolvedLayout = nil
        }

        let resolvedAntiBias = antiBias || ((rubricObj?["anti_bias"] as? Bool) == true)
        let resolvedAbstain = abstainBelow ?? (rubricObj?["abstain_below"] as? Double)
        let resolvedChain = chain ?? (rubricObj?["chain"] as? String) ?? "default"
        let defaultBox = settings?.decisionAlwaysEmitBox ?? false

        let (domainQs, wireQs) = try buildQuestions(
            rubricObj: rubricObj,
            readout: resolvedReadout,
            abstain: resolvedAbstain,
            chain: resolvedChain,
            alwaysEmitBox: defaultBox
        )

        var rubricState: QWDecisionState = .empty
        var rubricRawState: Any? = nil
        if let rState = rubricObj?["state"] {
            rubricRawState = rState
            if let s = rState as? String {
                rubricState = s.isEmpty ? .empty : .text(s)
            } else if !(rState is NSNull) {
                rubricState = .json(try JSONSerialization.data(withJSONObject: rState))
            }
        }

        return ResolvedPlan(
            questions: domainQs,
            wireQuestions: wireQs,
            defaultState: rubricState,
            defaultRawState: rubricRawState,
            scoreReadout: resolvedReadout,
            truncation: resolvedTrunc,
            truncationRaw: rawTrunc,
            layout: resolvedLayout,
            antiBias: resolvedAntiBias,
            abstainBelow: resolvedAbstain,
            chain: resolvedChain
        )
    }

    private func buildQuestions(
        rubricObj: [String: Any]?,
        readout: QWScoreReadout,
        abstain: Double?,
        chain: String,
        alwaysEmitBox: Bool
    ) throws -> ([QWDecisionQuestion], [Any]) {
        var domainQs: [QWDecisionQuestion] = []
        var wireQs: [Any] = []

        if let rawRubricQs = rubricObj?["questions"] {
            let qData = try JSONSerialization.data(withJSONObject: rawRubricQs)
            let parsed = try QWDecisionHTTPRequest.decodeQuestions(
                from: qData,
                defaultScoreReadout: readout,
                defaultAlwaysEmitBox: alwaysEmitBox,
                defaultAbstainBelow: abstain
            )
            domainQs.append(contentsOf: parsed)
            if let arr = rawRubricQs as? [Any] {
                wireQs.append(contentsOf: arr)
            } else if let dict = rawRubricQs as? [String: Any] {
                for (k, v) in dict.sorted(by: { $0.key < $1.key }) {
                    if var obj = v as? [String: Any] {
                        if obj["name"] == nil { obj["name"] = k }
                        wireQs.append(obj)
                    }
                }
            }
        }

        var collectedOptions = options
        if let labels, !labels.isEmpty {
            let split = labels.split(separator: ",").map {
                String($0).trimmingCharacters(in: .whitespacesAndNewlines)
            }.filter { !$0.isEmpty }
            collectedOptions.append(contentsOf: split)
        }
        let resolvedKindStr = (kind ?? (collectedOptions.isEmpty ? "binary" : "choice"))
            .trimmingCharacters(in: .whitespacesAndNewlines)

        for (offset, prompt) in questions.enumerated() {
            let qName = "q\(domainQs.count + offset)"
            let httpQ = QWDecisionHTTPQuestion(
                name: qName,
                kind: resolvedKindStr,
                instructions: prompt,
                options: collectedOptions.isEmpty ? nil : collectedOptions,
                abstainBelow: abstain,
                scoreReadout: readout.rawValue,
                readKind: readKind,
                unit: unit,
                minValue: minValue,
                maxValue: maxValue,
                stepValue: stepValue,
                maxBoxes: maxBoxes,
                chain: chain,
                alwaysEmitBox: alwaysEmitBox
            )
            domainQs.append(try httpQ.toDecisionQuestion(
                fallbackName: qName,
                defaultScoreReadout: readout,
                defaultAlwaysEmitBox: alwaysEmitBox
            ))
            var qObj: [String: Any] = [
                "name": qName, "kind": resolvedKindStr, "instructions": prompt,
                "score_readout": readout.rawValue, "chain": chain,
            ]
            if !collectedOptions.isEmpty { qObj["options"] = collectedOptions }
            if let abstain { qObj["abstain_below"] = abstain }
            if let minValue { qObj["min"] = minValue }
            if let maxValue { qObj["max"] = maxValue }
            if let stepValue { qObj["step"] = stepValue }
            if let unit { qObj["unit"] = unit }
            if let readKind { qObj["read_kind"] = readKind }
            if let maxBoxes { qObj["max_boxes"] = maxBoxes }
            wireQs.append(qObj)
        }

        guard !domainQs.isEmpty else {
            throw ValidationError("Pass at least one --question/-q or --rubric <path>.")
        }
        return (domainQs, wireQs)
    }

    private func loadImages() throws -> [(data: Data, mimeType: String)] {
        try images.map { path in
            let expanded = path.expandingTildePath
            let url = URL(fileURLWithPath: expanded)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw ValidationError("Image file not found: '\(path)'")
            }
            let data = try Data(contentsOf: url)
            guard !data.isEmpty else { throw ValidationError("Image file is empty: '\(path)'") }
            return (data, Self.mimeType(forPath: expanded))
        }
    }

    private func readSingleTextInput() throws -> String? {
        if let sf = stateFile {
            if sf == "-" {
                let data = FileHandle.standardInput.readDataToEndOfFile()
                return String(decoding: data, as: UTF8.self)
            }
            return try String(contentsOfFile: sf.expandingTildePath, encoding: .utf8)
        }
        return state
    }

    private func readSingleDomainState(plan: ResolvedPlan) throws -> QWDecisionState {
        guard let raw = try readSingleTextInput() else { return plan.defaultState }
        if raw.isEmpty { return .empty }
        return jsonState ? .json(Data(raw.utf8)) : .text(raw)
    }

    private func readSingleRawState(plan: ResolvedPlan) throws -> Any? {
        guard let raw = try readSingleTextInput() else { return plan.defaultRawState }
        if raw.isEmpty { return nil }
        if jsonState, let parsed = try? JSONSerialization.jsonObject(with: Data(raw.utf8)) { return parsed }
        return raw
    }

    private func loadLocalRunner(settings: QWServerSettings?, hasImages: Bool) async throws -> QWDecisionRunner {
        let rawRef: String = if let model {
            model
        } else if let settings {
            settings.decisionModelPackPath.isEmpty ? settings.modelName : settings.decisionModelPackPath
        } else {
            ""
        }
        let resolvedPath: String
        if let settings, !rawRef.isEmpty {
            let ref = settings.resolveModelReference(rawRef, allowArbitraryFilesystemPaths: true)
            resolvedPath = ref.packPath.isEmpty ? rawRef.expandingTildePath : ref.packPath
        } else {
            resolvedPath = rawRef.expandingTildePath
        }
        guard !resolvedPath.isEmpty else {
            throw ValidationError("Pass --model <path-or-name> or --server <url>.")
        }

        let effectiveLoadVision = loadVision ?? (settings?.decisionLoadVision ?? true)
        if hasImages && !effectiveLoadVision {
            throw ValidationError("Image input provided via --image while vision is disabled (--no-load-vision).")
        }
        let unitStr = (computeUnit ?? settings?.decisionComputeUnit ?? "auto").lowercased()
        let resolvedUnit = QWDecisionComputeUnit(rawValue: unitStr) ?? .auto
        let sidecar = try await QWEngineLifecycleActor.defaultDecisionLoader(
            resolvedPath,
            resolvedUnit,
            effectiveLoadVision,
            QWGPUTurnArbitrator(),
            QWServerLogger(level: .none)
        )
        var activeCal = sidecar.runner.calibration
        if let calPath = calibrationPath {
            let data = try Data(contentsOf: URL(fileURLWithPath: calPath.expandingTildePath))
            activeCal = try QWCalibrationProfile.load(fromData: data)
        }
        return QWDecisionRunner(tokenizer: sidecar.runner.tokenizer, backend: sidecar.runner.backend, calibration: activeCal)
    }

    private func streamInputLines() throws -> [String] {
        let raw: String
        if let sf = stateFile, sf != "-" {
            raw = try String(contentsOfFile: sf.expandingTildePath, encoding: .utf8)
        } else {
            raw = String(decoding: FileHandle.standardInput.readDataToEndOfFile(), as: UTF8.self)
        }
        return raw.split(whereSeparator: \.isNewline).map {
            String($0).trimmingCharacters(in: .whitespacesAndNewlines)
        }.filter { !$0.isEmpty }
    }

    private func parseStreamRecord(_ line: String) -> (id: Any?, domainState: QWDecisionState, wireState: Any) {
        let lineData = Data(line.utf8)
        if let obj = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any] {
            let recId = obj["id"]
            if let s = obj["state"] as? String {
                return (recId, .text(s), s)
            }
            if let s = obj["state"], !(s is NSNull),
               let encoded = try? JSONSerialization.data(withJSONObject: s) {
                return (recId, .json(encoded), s)
            }
            if let t = obj["text"] as? String {
                return (recId, .text(t), t)
            }
            return (recId, .json(lineData), obj)
        }
        return (nil, .text(line), line)
    }

    private func runLocalStream(runner: QWDecisionRunner, plan: ResolvedPlan, imageData: [Data]) async throws {
        for line in try streamInputLines() {
            let rec = parseStreamRecord(line)
            let req = QWDecisionRequest(
                state: rec.domainState,
                questions: plan.questions,
                truncation: plan.truncation,
                chain: plan.chain,
                images: imageData,
                layout: plan.layout,
                antiBias: plan.antiBias
            )
            let resp = try await runner.decide(req)
            try emitStreamVerdict(id: rec.id, response: resp)
        }
    }

    private func runRemoteStream(baseURL: String, plan: ResolvedPlan, encodedImages: [String]) async throws {
        for line in try streamInputLines() {
            let rec = parseStreamRecord(line)
            let data = try await postRemoteDecision(
                baseURL: baseURL, plan: plan, rawState: rec.wireState, encodedImages: encodedImages
            )
            if var obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let recId = rec.id { obj["id"] = recId }
                if !emitLogits, let ansArr = obj["answers"] as? [[String: Any]] {
                    obj["answers"] = ansArr.map { compactAnswerDict($0) }
                }
                let out = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
                writeLine(out)
            } else {
                writeLine(data)
            }
        }
    }

    private func emitStreamVerdict(id: Any?, response: QWDecisionResponse) throws {
        var out: [String: Any] = ["latency_ms": response.usage.latencyMs, "prompt_tokens": response.usage.promptTokens]
        if let id { out["id"] = id }
        var ansMap: [String: Any] = [:]
        for ans in response.answers {
            var entry: [String: Any] = ["kind": ans.kind.rawValue, "confidence": ans.confidence, "abstained": ans.abstained]
            if let b = ans.noul { entry["value"] = b }
            else if let c = ans.choice { entry["value"] = c }
            else if !ans.selectedChoices.isEmpty { entry["value"] = ans.selectedChoices }
            else if let sc = ans.score { entry["value"] = sc }
            else if let est = ans.estimate { entry["value"] = est }
            else if let t = ans.text { entry["value"] = t }
            if emitLogits {
                entry["probs"] = ans.probs.map { ["key": $0.key, "value": $0.value] }
            }
            ansMap[ans.name] = entry
        }
        out["answers"] = ansMap
        writeLine(try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys]))
    }

    private func compactAnswerDict(_ raw: [String: Any]) -> [String: Any] {
        var copy = raw
        copy.removeValue(forKey: "probs")
        return copy
    }

    private func postRemoteDecision(
        baseURL: String,
        plan: ResolvedPlan,
        rawState: Any?,
        encodedImages: [String]
    ) async throws -> Data {
        guard let url = URL(string: baseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/")) + "/v1/decisions") else {
            throw ValidationError("Invalid --server URL: '\(baseURL)'")
        }
        var payload: [String: Any] = [
            "questions": plan.wireQuestions,
            "chain": plan.chain,
            "score_readout": plan.scoreReadout.rawValue,
        ]
        if let model { payload["model"] = model }
        if let t = plan.truncationRaw, !t.isEmpty { payload["truncation"] = t }
        if let l = plan.layout { payload["layout"] = l.rawValue }
        if plan.antiBias { payload["anti_bias"] = true }
        if let ab = plan.abstainBelow { payload["abstain_below"] = ab }
        if !encodedImages.isEmpty { payload["images"] = encodedImages }
        if let rawState { payload["state"] = rawState }

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)
        let (data, resp) = try await URLSession.shared.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            FileHandle.standardError.write(Data("HTTP \(http.statusCode): \(String(decoding: data, as: UTF8.self))\n".utf8))
            throw ExitCode(1)
        }
        return data
    }

    private func printJSONBytes(_ data: Data) {
        if pretty,
           let obj = try? JSONSerialization.jsonObject(with: data),
           let formatted = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]) {
            print(String(decoding: formatted, as: UTF8.self))
        } else {
            print(String(decoding: data, as: UTF8.self))
        }
    }

    private func writeLine(_ data: Data) {
        var line = data
        if line.last != 0x0A { line.append(0x0A) }
        FileHandle.standardOutput.write(line)
        fflush(stdout)
    }

    private static func mimeType(forPath path: String) -> String {
        switch URL(fileURLWithPath: path).pathExtension.lowercased() {
        case "jpg", "jpeg": return "image/jpeg"
        case "webp": return "image/webp"
        case "gif": return "image/gif"
        case "tiff", "tif": return "image/tiff"
        default: return "image/png"
        }
    }
}
