// QWActivationTracer.swift — Opt-in per-layer/per-stage activation & top-5 logit
// fingerprinting (`QW_TRACE_ACTIVATIONS=1`) for deterministic cross-Mac bisection.
import CryptoKit
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWHAL
import QWKV
import QWQuant

/// Parsed configuration for `QW_TRACE_ACTIVATIONS` (+ optional step/layer filters).
public struct QWActivationTraceConfig: Sendable, Equatable {
    public let enabled: Bool
    /// Number of steps traced (`0..<maxSteps`), or `nil` for all steps.
    public let maxSteps: Int?
    /// Allowed virtual layer indices, or `nil` for all layers.
    public let layerFilter: Set<Int>?

    public init(enabled: Bool, maxSteps: Int?, layerFilter: Set<Int>?) {
        self.enabled = enabled
        self.maxSteps = maxSteps
        self.layerFilter = layerFilter
    }

    public static func parse(environment: [String: String]) -> QWActivationTraceConfig {
        guard let raw = environment["QW_TRACE_ACTIVATIONS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
              !raw.isEmpty, raw != "0", raw != "false", raw != "off" else {
            return QWActivationTraceConfig(enabled: false, maxSteps: 0, layerFilter: nil)
        }
        var steps: Int?
        if raw == "all" {
            steps = nil
        } else if let n = Int(raw), n > 1 {
            steps = n
        } else {
            steps = 2
        }
        if let rawSteps = environment["QW_TRACE_ACTIVATIONS_STEPS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(), !rawSteps.isEmpty {
            if rawSteps == "all" {
                steps = nil
            } else if let n = Int(rawSteps), n > 0 {
                steps = n
            }
        }
        let layers = parseLayerFilter(environment["QW_TRACE_ACTIVATIONS_LAYERS"])
        return QWActivationTraceConfig(enabled: true, maxSteps: steps, layerFilter: layers)
    }

    public static func parseLayerFilter(_ raw: String?) -> Set<Int>? {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return nil
        }
        var out = Set<Int>()
        for part in raw.split(separator: ",") {
            let tok = part.trimmingCharacters(in: .whitespaces)
            if let dash = tok.firstIndex(of: "-") {
                let loStr = tok[..<dash].trimmingCharacters(in: .whitespaces)
                let hiStr = tok[tok.index(after: dash)...].trimmingCharacters(in: .whitespaces)
                if let lo = Int(loStr), let hi = Int(hiStr), lo >= 0, hi >= lo {
                    for l in lo...hi { out.insert(l) }
                }
            } else if let idx = Int(tok), idx >= 0 {
                out.insert(idx)
            }
        }
        return out.isEmpty ? nil : out
    }

    public func isStepActive(_ step: Int) -> Bool {
        guard enabled, step >= 0 else { return false }
        if let maxSteps { return step < maxSteps }
        return true
    }

    public func isActive(step: Int, layer: Int) -> Bool {
        guard isStepActive(step) else { return false }
        if let layerFilter { return layerFilter.contains(layer) }
        return true
    }
}

/// Summary statistics and exact byte hash of one activation tensor slice.
public struct QWActivationStats: Sendable, Equatable {
    public let count: Int
    public let dtype: String
    public let l2: Double
    public let min: Double
    public let max: Double
    public let nanCount: Int
    public let infCount: Int
    public let sha256Prefix: String
    public let first4: [Double]

    public init(
        count: Int, dtype: String, l2: Double, min: Double, max: Double,
        nanCount: Int, infCount: Int, sha256Prefix: String, first4: [Double]
    ) {
        self.count = count
        self.dtype = dtype
        self.l2 = l2
        self.min = min
        self.max = max
        self.nanCount = nanCount
        self.infCount = infCount
        self.sha256Prefix = sha256Prefix
        self.first4 = first4
    }
}

/// One `(tokenId, logit)` entry in a top-K head logits summary.
public struct QWLogitTopEntry: Sendable, Equatable {
    public let id: Int
    public let logit: Float

    public init(id: Int, logit: Float) {
        self.id = id
        self.logit = logit
    }
}

/// Shared activation and logit tracer with zero hot-path overhead when disabled.
public final class QWActivationTracer: @unchecked Sendable {
    public static let shared = QWActivationTracer(
        config: QWActivationTraceConfig.parse(environment: ProcessInfo.processInfo.environment)
    )

    public let config: QWActivationTraceConfig
    private let sink: @Sendable (String) -> Void

    public init(
        config: QWActivationTraceConfig,
        sink: @escaping @Sendable (String) -> Void = { line in
            FileHandle.standardError.write(Data((line + "\n").utf8))
        }
    ) {
        self.config = config
        self.sink = sink
    }

    public func emit(_ line: String) {
        sink(line)
    }

    /// Converts IEEE-754 binary16 bits to Float without arch-specific dependencies.
    public static func f16BitsToFloat(_ bits: UInt16) -> Float {
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let frac = UInt32(bits & 0x03FF)
        if exp == 0 {
            if frac == 0 { return Float(bitPattern: sign) }
            var f = frac
            var e = -14
            while (f & 0x0400) == 0 {
                f <<= 1
                e -= 1
            }
            f &= 0x03FF
            let fExp = UInt32(e + 127) << 23
            return Float(bitPattern: sign | fExp | (f << 13))
        }
        if exp == 31 {
            let fFrac: UInt32 = (frac == 0) ? 0 : (0x0040_0000 | (frac << 13))
            return Float(bitPattern: sign | 0x7F80_0000 | fFrac)
        }
        let fExp = UInt32(exp - 15 + 127) << 23
        return Float(bitPattern: sign | fExp | (frac << 13))
    }

    @inline(__always)
    public static func bf16BitsToFloat(_ bits: UInt16) -> Float {
        QWQuant.bf16BitsToF32(bits)
    }

    public static func computeStats(
        basePointer: UnsafeRawPointer,
        count: Int,
        dtype: QWDType
    ) -> QWActivationStats {
        let elemBytes: Int
        let dtypeTag: String
        switch dtype {
        case .f16:  elemBytes = 2; dtypeTag = "f16"
        case .bf16: elemBytes = 2; dtypeTag = "bf16"
        default:    elemBytes = 4; dtypeTag = "f32"
        }
        let byteCount = max(0, count * elemBytes)
        let digest = SHA256.hash(data: Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: basePointer),
                                            count: byteCount, deallocator: .none))
        let shaPrefix = digest.prefix(8).map { String(format: "%02x", $0) }.joined()
        var sumSq = 0.0
        var lo = Double.infinity
        var hi = -Double.infinity
        var nans = 0
        var infs = 0
        var first4: [Double] = []
        first4.reserveCapacity(min(4, count))
        for i in 0..<count {
            let v: Double
            switch dtype {
            case .f16:
                let bits = basePointer.load(fromByteOffset: i * 2, as: UInt16.self)
                v = Double(f16BitsToFloat(bits))
            case .bf16:
                let bits = basePointer.load(fromByteOffset: i * 2, as: UInt16.self)
                v = Double(bf16BitsToFloat(bits))
            default:
                v = Double(basePointer.load(fromByteOffset: i * 4, as: Float.self))
            }
            if i < 4 { first4.append(v) }
            if v.isNaN {
                nans += 1
            } else if v.isInfinite {
                infs += 1
            } else {
                sumSq += v * v
                if v < lo { lo = v }
                if v > hi { hi = v }
            }
        }
        if !lo.isFinite { lo = 0 }
        if !hi.isFinite { hi = 0 }
        return QWActivationStats(
            count: count, dtype: dtypeTag, l2: sumSq.squareRoot(),
            min: lo, max: hi, nanCount: nans, infCount: infs,
            sha256Prefix: shaPrefix, first4: first4
        )
    }

    /// Top-K logits sorted descending by value, breaking ties by lowest token ID.
    public static func topKLogits(
        from pointer: UnsafePointer<Float>,
        count: Int,
        k: Int = 5
    ) -> [QWLogitTopEntry] {
        guard count > 0, k > 0 else { return [] }
        let limit = min(k, count)
        var best: [QWLogitTopEntry] = []
        best.reserveCapacity(limit + 1)
        for i in 0..<count {
            let v = pointer[i]
            guard !v.isNaN else { continue }
            if best.count == limit {
                let tail = best[limit - 1]
                if v < tail.logit || (v == tail.logit && i >= tail.id) { continue }
            }
            var idx = best.count
            while idx > 0 {
                let prev = best[idx - 1]
                if v > prev.logit || (v == prev.logit && i < prev.id) {
                    idx -= 1
                } else {
                    break
                }
            }
            if idx < limit {
                best.insert(QWLogitTopEntry(id: i, logit: v), at: idx)
                if best.count > limit { best.removeLast() }
            }
        }
        return best
    }

    public static func formatEnvHeader(
        modelType: String, layers: Int, hidden: Int, vocab: Int,
        kvMode: String, gdnPrefill: String, weightFormat: String,
        caps: QWDeviceCaps
    ) -> String {
        let capStr = QWHalSimulation.maxThreadsPerThreadgroup.map(String.init)
            ?? QWHalSimulation.envMaxThreadsPerThreadgroup.map(String.init)
            ?? "none"
        return "[qwg-act] env model_type=\(modelType) layers=\(layers) hidden=\(hidden) "
            + "vocab=\(vocab) kv=\(kvMode) gdn_prefill=\(gdnPrefill) format=\(weightFormat) "
            + "gpu=\"\(caps.name)\" family=\(caps.gpuFamilyLabel) "
            + "metal4=\(caps.supportsMetal4Library ? 1 : 0) "
            + "nax=\(caps.isMetal4TensorCapable ? 1 : 0) maxTPTGCap=\(capStr)"
    }

    public static func formatStageLine(
        step: Int, phase: String, pos: Int, layer: Int?, physicalLayer: Int?,
        stage: String, stats: QWActivationStats
    ) -> String {
        let layerTok = layer.map { v in
            if let p = physicalLayer, p != v { return "layer=\(v)(p=\(p)) " }
            return "layer=\(v) "
        } ?? ""
        let first4Str = stats.first4.map { formatScalar($0) }.joined(separator: ",")
        return "[qwg-act] step=\(step) phase=\(phase) pos=\(pos) \(layerTok)stage=\(stage) "
            + "dtype=\(stats.dtype) n=\(stats.count) "
            + "l2=\(formatScalar(stats.l2)) min=\(formatScalar(stats.min)) max=\(formatScalar(stats.max)) "
            + "nan=\(stats.nanCount) inf=\(stats.infCount) sha256=\(stats.sha256Prefix) "
            + "first4=[\(first4Str)]"
    }

    public static func formatTopLogitsLine(
        step: Int, phase: String, pos: Int, vocab: Int,
        selected: Int, top: [QWLogitTopEntry]
    ) -> String {
        let items = top.map { "\($0.id):\(String(format: "%.4f", $0.logit))" }.joined(separator: ",")
        return "[qwg-act] step=\(step) phase=\(phase) pos=\(pos) stage=logits_top5 "
            + "vocab=\(vocab) selected=\(selected) top5=[\(items)]"
    }

    private static func formatScalar(_ value: Double) -> String {
        if value.isNaN { return "nan" }
        if value.isInfinite { return value > 0 ? "inf" : "-inf" }
        return String(format: "%.6g", value)
    }
}

extension QWEngineDriver {
    func emitActivationTraceEnvIfNeeded(step: Int, gdnMode: String) {
        let tracer = QWActivationTracer.shared
        guard tracer.config.isStepActive(step), step == 0 else { return }
        tracer.emit(QWActivationTracer.formatEnvHeader(
            modelType: geometry.descriptor.modelType,
            layers: geometry.executionPlan.count,
            hidden: geometry.hidden,
            vocab: geometry.vocab,
            kvMode: String(describing: kvMode),
            gdnPrefill: gdnMode,
            weightFormat: String(describing: weightFormat),
            caps: hal.caps
        ))
    }

    /// Flushes the active GPU encoder, waits for completion, prints one `[qwg-act]` line,
    /// and reopens a fresh encoder on `commandFrame`. No-op unless tracing is enabled.
    func traceActivationStage(
        _ tv: QWTensorValue,
        step: Int?,
        phase: String,
        pos: Int,
        layer: Int?,
        physicalLayer: Int?,
        stage: String,
        row: Int = 0,
        cols: Int? = nil,
        flushGPU: Bool = true
    ) throws {
        let tracer = QWActivationTracer.shared
        guard let step else { return }
        let allowed = layer.map { tracer.config.isActive(step: step, layer: $0) }
            ?? tracer.config.isStepActive(step)
        guard allowed else { return }

        if flushGPU, let cb = activeCB, let enc = activeEnc {
            activeEnc = nil
            activeCB = nil
            hal.end(cb, enc)
            stepCBs?.append(cb)
            cb.waitUntilCompleted()
            if cb.status != .completed || cb.error != nil {
                tracer.emit(
                    "[qwg-act] gpu_error step=\(step) phase=\(phase) pos=\(pos) "
                    + "stage=\(stage) status=\(cb.status.rawValue) err=\(String(describing: cb.error))"
                )
                throw hal.annotatedCommandBufferError(cb, context: "trace flush GPU failure at \(stage)")
            }
            guard let nextPair = hal.beginUnretained() else {
                throw QWEngineDriverError.state("trace cmdbuffer reopen failed at \(stage)")
            }
            activeCB = nextPair.0
            activeEnc = nextPair.1
        }

        let elemBytes = (tv.shape.dtype == .f16 || tv.shape.dtype == .bf16) ? 2 : 4
        let count = cols ?? tv.shape.elementCount
        let byteOffset = tv.region.base + tv.offset + row * count * elemBytes
        let stats: QWActivationStats = withExtendedLifetime(tv.region.buffer) {
            let ptr = tv.region.buffer.contents().advanced(by: byteOffset)
            return QWActivationTracer.computeStats(basePointer: ptr, count: count, dtype: tv.shape.dtype)
        }
        tracer.emit(QWActivationTracer.formatStageLine(
            step: step, phase: phase, pos: pos, layer: layer, physicalLayer: physicalLayer,
            stage: stage, stats: stats
        ))
    }

    func traceTop5LogitsIfNeeded(step: Int, phase: String, pos: Int, selected: Int) {
        let tracer = QWActivationTracer.shared
        guard tracer.config.isStepActive(step) else { return }
        let top: [QWLogitTopEntry] = withExtendedLifetime(sc.logits.region.buffer) {
            let ptr = sc.logits.region.buffer.contents()
                .advanced(by: sc.logits.region.base + sc.logits.offset)
                .assumingMemoryBound(to: Float.self)
            return QWActivationTracer.topKLogits(from: ptr, count: geometry.vocab, k: 5)
        }
        tracer.emit(QWActivationTracer.formatTopLogitsLine(
            step: step, phase: phase, pos: pos, vocab: geometry.vocab,
            selected: selected, top: top
        ))
    }

    @discardableResult
    func flushActiveCommandBufferForDiagnostic(context: String) throws -> any MTLComputeCommandEncoder {
        if let cb = activeCB, let enc = activeEnc {
            activeEnc = nil
            activeCB = nil
            hal.end(cb, enc)
            stepCBs?.append(cb)
            cb.waitUntilCompleted()
            if cb.status != .completed || cb.error != nil {
                throw hal.annotatedCommandBufferError(cb, context: "diagnostic flush failure at \(context)")
            }
            guard let nextPair = hal.beginUnretained() else {
                throw QWEngineDriverError.state("diagnostic cmdbuffer reopen failed at \(context)")
            }
            activeCB = nextPair.0
            activeEnc = nextPair.1
            return nextPair.1
        }
        guard let existing = activeEnc else {
            throw QWEngineDriverError.state("no active compute encoder at \(context)")
        }
        return existing
    }

    func probeGQAMassIfNeeded(
        enc: inout any MTLComputeCommandEncoder,
        fullAttnIdx: Int,
        pos: Int,
        views: (k: QWKVLayerView, v: QWKVLayerView),
        lsa: QWLSAOperator
    ) throws {
        guard QWLSAExactMassProbe.shouldProbe(
            arch: "gqa", layerIndex: fullAttnIdx, totalLayers: attnLayers.count, pos: pos
        ) else { return }
        enc = try flushActiveCommandBufferForDiagnostic(context: "lsa_mass_gqa_L\(fullAttnIdx)")
        QWLSAExactMassProbe.probeGQA(
            layerIndex: fullAttnIdx,
            pos: pos,
            qHeads: geometry.qHeads,
            kvHeads: geometry.kvHeads,
            headDim: geometry.headDim,
            qStrideUnits: geometry.attnOutputGate ? 2 : 1,
            qgate: sc.qR,
            kView: views.k,
            knew: sc.kR,
            blockList: lsa.blockList(forFullAttnLayer: fullAttnIdx),
            blockCount: lsa.blockCount(forFullAttnLayer: fullAttnIdx)
        )
    }

    func probeMLADSAMassIfNeeded(
        enc: inout any MTLComputeCommandEncoder,
        fullAttnIdx: Int,
        pos: Int,
        views: (k: QWKVLayerView, v: QWKVLayerView),
        mla: QWMLAAttnOperator
    ) throws {
        let denseLim = mla.topKPools + mla.windowTokens
        guard mla.isDecoupledDSA, mla.topKPools > 0, pos + 1 > denseLim,
              fullAttnIdx < mla.layers.count,
              let kPe = mla.layers[fullAttnIdx].kPeCache,
              QWLSAExactMassProbe.shouldProbe(
                  arch: "mla-dsa", layerIndex: fullAttnIdx, totalLayers: attnLayers.count, pos: pos
              ) else { return }
        enc = try flushActiveCommandBufferForDiagnostic(context: "lsa_mass_mladsa_L\(fullAttnIdx)")
        let scale = mla.softmaxScaleOverride ?? (1.0 / Float(mla.nopeDim + mla.ropeDim).squareRoot())
        QWLSAExactMassProbe.probeMLADSA(
            layerIndex: fullAttnIdx,
            pos: pos,
            qHeads: mla.qHeads,
            kvLoraRank: mla.kvLoraRank,
            ropeDim: mla.ropeDim,
            softmaxScale: scale,
            qRopeOffset: mla.qRopeOffset,
            qAbs: mla.qAbsScratch,
            mlaQFull: mla.mlaQFullScratch,
            kView: views.k,
            vView: views.v,
            kPeCache: kPe,
            blockList: mla.blockListScratch,
            slots: min(pos + 1, min(denseLim, 2560))
        )
    }
}
