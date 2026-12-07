// QWStreamingCheckpointSource.swift — Layer-streaming checkpoint seam and F_NOCACHE QWP1 source.
// Guarantees O(1) wired memory by pread-streaming directly into caller-owned QWSubArena slabs.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
import QWQuant

/// Backing checkpoint container format streamed by a `QWStreamingCheckpointSource`.
public enum QWCheckpointSourceKind: Sendable, Hashable { case qwp, rawHF, mlxAffine }

/// Optional canonicalization transform applied while staging a tensor from a checkpoint.
public struct QWTensorTransform: Sendable, Hashable {
    public enum Kind: Sendable, Hashable {
        case none, addScalar(Float), scale(Float), splitW13Interleaved
        case fwht32Ortho, scaleThenFWHT32Ortho(Float)
        case deinterleaveMLAQ(qHeads: Int, nopeDim: Int, ropeDim: Int)
        case transposeConv1D(channels: Int, kernel: Int)
    }
    public let kind: Kind
    public init(_ kind: Kind = .none) { self.kind = kind }
    public static let none = QWTensorTransform(.none)
    public static let splitW13Interleaved = QWTensorTransform(.splitW13Interleaved)
    public static let fwht32Ortho = QWTensorTransform(.fwht32Ortho)
    public static func addScalar(_ d: Float) -> QWTensorTransform { QWTensorTransform(.addScalar(d)) }
    public static func scale(_ f: Float) -> QWTensorTransform { QWTensorTransform(.scale(f)) }
    public static func scaleThenFWHT32Ortho(_ f: Float) -> QWTensorTransform {
        QWTensorTransform(.scaleThenFWHT32Ortho(f))
    }
    public static func deinterleaveMLAQ(qHeads: Int, nopeDim: Int, ropeDim: Int) -> QWTensorTransform {
        QWTensorTransform(.deinterleaveMLAQ(qHeads: qHeads, nopeDim: nopeDim, ropeDim: ropeDim))
    }
    public static func transposeConv1D(channels: Int, kernel: Int) -> QWTensorTransform {
        QWTensorTransform(.transposeConv1D(channels: channels, kernel: kernel))
    }

    public static func applyFWHT32OrthoInPlace(_ values: inout [Float]) {
        let scale: Float = 1.0 / sqrt(32.0)
        var base = 0
        while base + 32 <= values.count {
            var h = 1
            while h < 32 {
                var i = 0
                while i < 32 {
                    for j in i..<(i + h) {
                        let a = values[base + j], b = values[base + j + h]
                        values[base + j] = a + b
                        values[base + j + h] = a - b
                    }
                    i += h * 2
                }
                h <<= 1
            }
            for j in 0..<32 { values[base + j] *= scale }
            base += 32
        }
    }
}

/// Staged MoE routed expert banks for one decoder layer inside a caller-owned `QWSubArena`.
public struct QWStagedMoEBanks: @unchecked Sendable {
    public let gateUp: QWMoEExpertBank
    public let up: QWMoEExpertBank?
    public let down: QWMoEExpertBank
    public init(gateUp: QWMoEExpertBank, up: QWMoEExpertBank? = nil, down: QWMoEExpertBank) {
        self.gateUp = gateUp; self.up = up; self.down = down
    }
}

/// Errors emitted by `QWStreamingCheckpointSource` implementations.
public enum QWStreamingSourceError: Error, Sendable, CustomStringConvertible {
    case missingTensor(String), invalidShape(name: String, expected: String, actual: String)
    case invalidLayout(name: String, reason: String), unsupportedTransform(name: String, transform: String)
    case unsupportedDtype(name: String, dtype: QWDType)

    public var description: String {
        switch self {
        case .missingTensor(let n): return "QWStreamingCheckpointSource: missing tensor '\(n)'"
        case .invalidShape(let n, let e, let a): return "QWStreamingCheckpointSource: '\(n)' shape \(a) != \(e)"
        case .invalidLayout(let n, let r): return "QWStreamingCheckpointSource: '\(n)' invalid layout: \(r)"
        case .unsupportedTransform(let n, let t): return "QWStreamingCheckpointSource: '\(n)' unsupported transform \(t)"
        case .unsupportedDtype(let n, let dt): return "QWStreamingCheckpointSource: '\(n)' unsupported dtype \(dt)"
        }
    }
}

/// Narrow layer-by-layer checkpoint weight source shared across `.qwp`, raw HF, and MLX affine inputs.
public protocol QWStreamingCheckpointSource: AnyObject {
    var descriptor: QWModelDescriptor { get }
    var weightBasis: QWWeightBasis { get }
    var sourceKind: QWCheckpointSourceKind { get }
    var maxLayerSlabBytes: Int { get }
    var epilogueSlabBytes: Int { get }
    func layerSlabBytes(for layer: Int) -> Int
    func hasTensor(_ name: String) -> Bool
    func tensorShape(_ name: String) -> [Int]?
    func loadLinearView(names: [String], n: Int, k: Int, dtype: QWDType,
                        transform: QWTensorTransform, into arena: QWSubArena, hal: QWHal) throws -> QWWeightView
    func loadMoEExpertBanks(layer: Int, gateUpNames: [String], upNames: [String]?, downNames: [String],
                            experts: Int, intermediate: Int, inDim: Int, outDim: Int,
                            into arena: QWSubArena, hal: QWHal) throws -> QWStagedMoEBanks
    func loadTensor(names: [String], dtype: QWDType, transform: QWTensorTransform,
                    into arena: QWSubArena, hal: QWHal) throws -> QWTensorValue
    func resetArena(_ arena: QWSubArena)
}

/// Unbuffered `F_NOCACHE` `QWP1` streaming source that preads planes directly into caller `QWSubArena` slabs.
public final class QWP1LayerWeightSource: QWStreamingCheckpointSource {
    public let pack: QWQuant.Pack
    public let descriptor: QWModelDescriptor
    public let weightBasis: QWWeightBasis
    public let sourceKind: QWCheckpointSourceKind = .qwp
    public let maxLayerSlabBytes: Int
    public let epilogueSlabBytes: Int
    private let planeIO: PlaneIO
    private let perLayerSlabBytes: [Int]

    public convenience init(url: URL) throws { try self.init(pack: QWQuant.Pack(url: url)) }

    public init(pack: QWQuant.Pack) {
        self.pack = pack
        self.descriptor = pack.descriptor
        var policy = LoadPolicy(descriptor: pack.descriptor)
        policy.directIO = true; policy.zeroCopyMaps = false
        self.planeIO = PlaneIO(pack: pack, policy: policy)
        pack.adviseDontNeed()
        var usesRotated = false
        var layerBytes = [Int](repeating: 0, count: max(1, pack.descriptor.numLayers))
        var epiBytes = 0
        for (name, entry) in pack.tensors {
            if PlaneLayout.resolve(entry) == .hq4, entry.hq?.vq != "aq" { usesRotated = true }
            let est = Self.estimatedEntryBytes(entry)
            if let lIdx = Self.layerIndex(of: name, numLayers: pack.descriptor.numLayers) { layerBytes[lIdx] += est }
            else if !Self.isNonEpilogueAuxiliary(name) { epiBytes += est }
        }
        let headroom = 8 << 20
        let paddedLayers = layerBytes.map { qwAlignUp($0 + headroom, 256) }
        self.weightBasis = usesRotated ? .rotated : .standard
        self.perLayerSlabBytes = paddedLayers
        self.maxLayerSlabBytes = paddedLayers.max() ?? headroom
        self.epilogueSlabBytes = qwAlignUp(epiBytes + headroom, 256)
    }

    public func layerSlabBytes(for layer: Int) -> Int {
        (0..<perLayerSlabBytes.count).contains(layer) ? perLayerSlabBytes[layer] : maxLayerSlabBytes
    }
    public func hasTensor(_ name: String) -> Bool { resolveName(name) != nil }
    public func tensorShape(_ name: String) -> [Int]? { resolveName(name).flatMap { pack.tensors[$0]?.shape } }
    public func resetArena(_ arena: QWSubArena) { arena.reset() }

    public func loadLinearView(names: [String], n: Int, k: Int, dtype: QWDType,
                               transform: QWTensorTransform, into arena: QWSubArena, hal: QWHal) throws -> QWWeightView {
        let resolved = try resolveEntries(names)
        guard let layout = PlaneLayout.resolve(resolved[0].entry) else {
            throw QWStreamingSourceError.invalidLayout(name: resolved[0].name, reason: "no verbatim plane")
        }
        if layout == .hq4 {
            guard transform == .none else {
                throw QWStreamingSourceError.unsupportedTransform(name: resolved[0].name, transform: "\(transform.kind)")
            }
            return try loadQuantizedView(resolved: resolved, expectedRows: n, k: k, into: arena)
        }
        let targetDtype: QWDType = (dtype == .f16) ? .f16 : .bf16
        let tensor = try loadRawEntries(resolved: resolved, expectedElems: n * k, dtype: targetDtype,
                                        transform: transform, k: k, into: arena)
        guard let view = QWWeightView(blocks: tensor, n: n, k: k, containerKind: targetDtype == .f16 ? .f16 : .bf16) else {
            throw QWStreamingSourceError.invalidLayout(name: resolved[0].name, reason: "QWWeightView validation failed")
        }
        return view
    }

    public func loadMoEExpertBanks(layer: Int, gateUpNames: [String], upNames: [String]?, downNames: [String],
                                   experts: Int, intermediate: Int, inDim: Int, outDim: Int,
                                   into arena: QWSubArena, hal: QWHal) throws -> QWStagedMoEBanks {
        let guRows = (upNames?.isEmpty == false) ? intermediate : (2 * intermediate)
        let guBank = try loadExpertBank(names: gateUpNames, experts: experts, rowsPerExpert: guRows, k: inDim, into: arena)
        let upBank: QWMoEExpertBank? = try upNames.flatMap { ns in
            ns.isEmpty ? nil : try loadExpertBank(names: ns, experts: experts, rowsPerExpert: intermediate, k: inDim, into: arena)
        }
        let dnBank = try loadExpertBank(names: downNames, experts: experts, rowsPerExpert: outDim, k: intermediate, into: arena)
        return QWStagedMoEBanks(gateUp: guBank, up: upBank, down: dnBank)
    }

    public func loadTensor(names: [String], dtype: QWDType, transform: QWTensorTransform,
                           into arena: QWSubArena, hal: QWHal) throws -> QWTensorValue {
        let resolved = try resolveEntries(names)
        var totalElems = 0
        for item in resolved {
            guard PlaneLayout.resolve(item.entry) != nil else {
                throw QWStreamingSourceError.invalidLayout(name: item.name, reason: "missing raw or quant plane")
            }
            let elems = item.entry.shape.reduce(1, *)
            guard elems >= 0 else { throw QWStreamingSourceError.invalidShape(name: item.name, expected: ">=0", actual: "\(item.entry.shape)") }
            totalElems += elems
        }
        return try loadRawEntries(resolved: resolved, expectedElems: totalElems, dtype: dtype,
                                  transform: transform, k: nil, into: arena)
    }

    private func resolveName(_ name: String) -> String? {
        let cand = QWCheckpointTensorLoader.resolveName(
            name, tieWordEmbeddings: descriptor.tieWordEmbeddings, rawExists: { pack.tensors[$0] != nil })
        return pack.tensors[cand] != nil ? cand : nil
    }

    private func resolveEntries(_ names: [String]) throws -> [(name: String, entry: QWQTensorEntry)] {
        guard !names.isEmpty else { throw QWStreamingSourceError.missingTensor("<empty>") }
        return try names.map { raw in
            guard let name = resolveName(raw), let entry = pack.tensors[name] else {
                throw QWStreamingSourceError.missingTensor(raw)
            }
            return (name, entry)
        }
    }

    private func loadExpertBank(names: [String], experts: Int, rowsPerExpert: Int, k: Int, into arena: QWSubArena) throws -> QWMoEExpertBank {
        let resolved = try resolveEntries(names)
        guard let layout = PlaneLayout.resolve(resolved[0].entry) else {
            throw QWStreamingSourceError.invalidLayout(name: resolved[0].name, reason: "no verbatim plane")
        }
        let totalRows = experts * rowsPerExpert
        if layout == .hq4 { return .weightView(try loadQuantizedView(resolved: resolved, expectedRows: totalRows, k: k, into: arena)) }
        let tensor = try loadRawEntries(resolved: resolved, expectedElems: totalRows * k, dtype: .bf16, transform: .none, k: k, into: arena)
        return .bf16(QWBF16MoEBank(weights: tensor, experts: experts, rowsPerExpert: rowsPerExpert, k: k))
    }

    private func loadQuantizedView(resolved: [(name: String, entry: QWQTensorEntry)],
                                   expectedRows: Int, k: Int, into arena: QWSubArena) throws -> QWWeightView {
        guard let kind = QWCheckpointTensorLoader.containerKind(from: resolved[0].entry) else {
            throw QWStreamingSourceError.invalidLayout(name: resolved[0].name, reason: "unsupported HQ container")
        }
        var totalBytes = 0, totalRows = 0, sizes: [Int] = []
        for item in resolved {
            guard QWCheckpointTensorLoader.containerKind(from: item.entry) == kind,
                  let bytes = PlaneLayout.hq4.byteCount(item.entry), bytes > 0 else {
                throw QWStreamingSourceError.invalidLayout(name: item.name, reason: "mismatched HQ container or size")
            }
            let shape = item.entry.shape
            guard shape.last == k else { throw QWStreamingSourceError.invalidShape(name: item.name, expected: "k=\(k)", actual: "\(shape)") }
            totalRows += (shape.count == 3) ? (shape[0] * shape[1]) : (shape.first ?? 0)
            totalBytes += bytes; sizes.append(bytes)
        }
        guard totalRows == expectedRows, totalBytes % 2 == 0 else {
            throw QWStreamingSourceError.invalidShape(name: resolved[0].name, expected: "[\(expectedRows), \(k)]",
                                                      actual: "rows=\(totalRows), bytes=\(totalBytes)")
        }
        let tensor = try arena.allocate(QWTensorShape([totalBytes / 2], .f16))
        let basePtr = tensor.region.pointer.advanced(by: tensor.offset)
        var off = 0
        let items: [(name: String, dst: UnsafeMutableRawPointer)] = zip(resolved, sizes).map { item, bytes in
            let dst = basePtr.advanced(by: off); off += bytes; return (item.name, dst)
        }
        try withExtendedLifetime(tensor.region.buffer) { try planeIO.loadBatch(items, layout: .hq4) }
        guard let view = QWWeightView(blocks: tensor, n: expectedRows, k: k, containerKind: kind) else {
            throw QWStreamingSourceError.invalidLayout(name: resolved[0].name, reason: "QWWeightView validation failed")
        }
        return view
    }

    private func loadRawEntries(resolved: [(name: String, entry: QWQTensorEntry)], expectedElems: Int,
                                dtype: QWDType, transform: QWTensorTransform, k: Int?, into arena: QWSubArena) throws -> QWTensorValue {
        guard dtype == .bf16 || dtype == .f16 || dtype == .f32 || dtype == .i32 else {
            throw QWStreamingSourceError.unsupportedDtype(name: resolved[0].name, dtype: dtype)
        }
        let tensor = try arena.allocate(QWTensorShape([expectedElems], dtype))
        let dstPtr = tensor.region.pointer.advanced(by: tensor.offset)
        if transform == .none && resolved.allSatisfy({ PlaneLayout.resolve($0.entry) == .raw && Self.rawDtype(of: $0.entry) == dtype }) {
            var off = 0
            let items: [(name: String, dst: UnsafeMutableRawPointer)] = try resolved.map { item in
                guard let bytes = PlaneLayout.raw.byteCount(item.entry) else {
                    throw QWStreamingSourceError.invalidLayout(name: item.name, reason: "missing raw byte count")
                }
                let dst = dstPtr.advanced(by: off); off += bytes; return (item.name, dst)
            }
            guard off == tensor.bytes else {
                throw QWStreamingSourceError.invalidShape(name: resolved[0].name, expected: "\(tensor.bytes) B", actual: "\(off) B")
            }
            try withExtendedLifetime(tensor.region.buffer) { try planeIO.loadBatch(items, layout: .raw) }
            return tensor
        }
        var floats: [Float] = []
        floats.reserveCapacity(expectedElems)
        for item in resolved {
            if PlaneLayout.resolve(item.entry) == .hq4 {
                floats.append(contentsOf: try pack.dequantQ4g(item.name))
            } else {
                Self.appendFloats(from: try planeIO.load(item.name, layout: .raw), dtype: Self.rawDtype(of: item.entry), into: &floats)
            }
        }
        guard floats.count == expectedElems else {
            throw QWStreamingSourceError.invalidShape(name: resolved[0].name, expected: "\(expectedElems)", actual: "\(floats.count)")
        }
        try Self.applyTransform(transform, to: &floats, k: k, name: resolved[0].name)
        withExtendedLifetime(tensor.region.buffer) { Self.writeFloats(floats, as: dtype, into: dstPtr) }
        return tensor
    }

    private static func rawDtype(of entry: QWQTensorEntry) -> QWDType {
        switch entry.kind?.lowercased() {
        case "f32": return .f32; case "f16": return .f16; case "i32": return .i32; default: return .bf16
        }
    }

    private static func appendFloats(from data: Data, dtype: QWDType, into out: inout [Float]) {
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else { return }
            switch dtype {
            case .f32: for i in 0..<(raw.count / 4) { out.append(base.loadUnaligned(fromByteOffset: i * 4, as: Float.self)) }
            case .f16: for i in 0..<(raw.count / 2) { out.append(Float(Float16(bitPattern: UInt16(littleEndian: base.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self))))) }
            case .i32: for i in 0..<(raw.count / 4) { out.append(Float(Int32(littleEndian: base.loadUnaligned(fromByteOffset: i * 4, as: Int32.self)))) }
            default: for i in 0..<(raw.count / 2) { out.append(Float(bitPattern: UInt32(UInt16(littleEndian: base.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self))) << 16)) }
            }
        }
    }

    private static func applyTransform(_ transform: QWTensorTransform, to values: inout [Float], k: Int?, name: String) throws {
        switch transform.kind {
        case .none: return
        case .addScalar(let d): for i in values.indices { values[i] += d }
        case .scale(let f): for i in values.indices { values[i] *= f }
        case .fwht32Ortho: QWTensorTransform.applyFWHT32OrthoInPlace(&values)
        case .scaleThenFWHT32Ortho(let f):
            for i in values.indices { values[i] *= f }
            QWTensorTransform.applyFWHT32OrthoInPlace(&values)
        case .transposeConv1D(let ch, let kern):
            guard values.count == ch * kern else {
                throw QWStreamingSourceError.invalidShape(name: name, expected: "\(ch)x\(kern)", actual: "\(values.count)")
            }
            var dst = [Float](repeating: 0, count: values.count)
            for c in 0..<ch { for j in 0..<kern { dst[j * ch + c] = values[c * kern + j] } }
            values = dst
        case .deinterleaveMLAQ(let qHeads, let nopeDim, let ropeDim):
            let headTotal = nopeDim + ropeDim
            let inDim = k ?? (headTotal > 0 && qHeads > 0 ? values.count / (qHeads * headTotal) : 0)
            guard qHeads > 0, inDim > 0, values.count == qHeads * headTotal * inDim else {
                throw QWStreamingSourceError.invalidShape(name: name, expected: "\(qHeads)*\(headTotal)*\(inDim)", actual: "\(values.count)")
            }
            var dst = [Float](repeating: 0, count: values.count)
            let ropeBase = qHeads * nopeDim * inDim, nopeCnt = nopeDim * inDim, ropeCnt = ropeDim * inDim
            for h in 0..<qHeads {
                let s = h * headTotal * inDim
                dst.replaceSubrange((h * nopeCnt)..<((h + 1) * nopeCnt), with: values[s..<(s + nopeCnt)])
                dst.replaceSubrange((ropeBase + h * ropeCnt)..<(ropeBase + (h + 1) * ropeCnt), with: values[(s + nopeCnt)..<(s + nopeCnt + ropeCnt)])
            }
            values = dst
        case .splitW13Interleaved: throw QWStreamingSourceError.unsupportedTransform(name: name, transform: "splitW13Interleaved")
        }
    }

    private static func writeFloats(_ values: [Float], as dtype: QWDType, into dst: UnsafeMutableRawPointer) {
        switch dtype {
        case .f32:
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, raw.count > 0 { dst.copyMemory(from: base, byteCount: raw.count) }
            }
        case .bf16: let p = dst.assumingMemoryBound(to: UInt16.self); for i in values.indices { p[i] = QWBF16.fromFloatRNE(values[i]) }
        case .f16: let p = dst.assumingMemoryBound(to: UInt16.self); for i in values.indices { p[i] = Float16(values[i]).bitPattern }
        case .i32: let p = dst.assumingMemoryBound(to: Int32.self); for i in values.indices { p[i] = Int32(values[i].rounded()) }
        default: break
        }
    }

    private static func estimatedEntryBytes(_ e: QWQTensorEntry) -> Int {
        guard let layout = PlaneLayout.resolve(e), let bytes = layout.byteCount(e) else { return 0 }
        return qwAlignUp((layout == .raw && e.rawElemBytes == 2) ? bytes * 2 : bytes, 256)
    }

    private static func isNonEpilogueAuxiliary(_ name: String) -> Bool {
        name.hasPrefix("visual.") || name.hasPrefix("vision_tower.") || name.hasPrefix("vision_model.")
            || name.contains(".visual.") || name.hasPrefix("mtp.") || name.contains(".mtp.")
    }

    private static func layerIndex(of name: String, numLayers: Int) -> Int? {
        guard !isNonEpilogueAuxiliary(name), let r = name.range(of: "layers.") else { return nil }
        let tail = name[r.upperBound...]
        guard let dot = tail.firstIndex(of: "."), let idx = Int(tail[..<dot]), (0..<numLayers).contains(idx) else { return nil }
        return idx
    }
}
