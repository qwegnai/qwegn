// QWHal+Diagnostics.swift — Opt-in PSO capability & metallib summary (`QW_DUMP_PSOS=1`).
import Foundation
import Metal

/// Snapshot of one compiled compute pipeline's hardware capability ceilings.
public struct QWPSODiagnosticRow: Sendable, Equatable {
    public let name: String
    public let metallib: String
    public let maxTotalThreadsPerThreadgroup: Int
    public let effectiveMaxThreadsPerThreadgroup: Int
    public let threadExecutionWidth: Int
    public let staticThreadgroupMemoryLength: Int

    public init(
        name: String,
        metallib: String,
        maxTotalThreadsPerThreadgroup: Int,
        effectiveMaxThreadsPerThreadgroup: Int,
        threadExecutionWidth: Int,
        staticThreadgroupMemoryLength: Int
    ) {
        self.name = name
        self.metallib = metallib
        self.maxTotalThreadsPerThreadgroup = maxTotalThreadsPerThreadgroup
        self.effectiveMaxThreadsPerThreadgroup = effectiveMaxThreadsPerThreadgroup
        self.threadExecutionWidth = threadExecutionWidth
        self.staticThreadgroupMemoryLength = staticThreadgroupMemoryLength
    }
}

public extension QWHal {
    /// Enabled when `QW_DUMP_PSOS=1` is set in the process environment.
    static let dumpPSOsEnabled: Bool = ProcessInfo.processInfo.environment["QW_DUMP_PSOS"] == "1"

    /// Basename of the loaded `.metallib` file for compact diagnostic output.
    var metallibName: String {
        URL(fileURLWithPath: metallibPath).lastPathComponent
    }

    /// Snapshot of all compiled PSOs in this HAL, sorted deterministically by key.
    func compiledPSODiagnostics() -> [QWPSODiagnosticRow] {
        let libName = metallibName
        let entries: [(String, any MTLComputePipelineState)] = psoState.withLock { state in
            state.map.map { ($0.key, $0.value) }
        }
        return entries
            .sorted { $0.0 < $1.0 }
            .map { Self.makePSODiagnosticRow(name: $0.0, metallib: libName, pso: $0.1) }
    }

    /// Formats the startup device/metallib banner emitted when `QW_DUMP_PSOS=1`.
    func formatPSODiagnosticHeader() -> String {
        let capStr = QWHalSimulation.maxThreadsPerThreadgroup.map(String.init)
            ?? QWHalSimulation.envMaxThreadsPerThreadgroup.map(String.init)
            ?? "none"
        return "[qwg-pso] device=\"\(caps.name)\" family=\(caps.gpuFamilyLabel) "
            + "metal4=\(caps.supportsMetal4Library ? 1 : 0) "
            + "nax=\(caps.isMetal4TensorCapable ? 1 : 0) "
            + "dynCache=\(caps.hasDynamicCaching ? 1 : 0) "
            + "simulated=\(caps.isSimulated ? 1 : 0) "
            + "maxTPTGCap=\(capStr) "
            + "basis=\(weightBasis) "
            + "metallib=\"\(metallibName)\" path=\"\(metallibPath)\""
    }

    /// Formats one compiled PSO row as a single diff-friendly line.
    static func formatPSODiagnosticLine(_ row: QWPSODiagnosticRow) -> String {
        "[qwg-pso] name=\(row.name) metallib=\(row.metallib) "
            + "maxTPTG=\(row.maxTotalThreadsPerThreadgroup) "
            + "effMaxTPTG=\(row.effectiveMaxThreadsPerThreadgroup) "
            + "simdWidth=\(row.threadExecutionWidth) "
            + "staticTGMem=\(row.staticThreadgroupMemoryLength)"
    }

    static func makePSODiagnosticRow(
        name: String,
        metallib: String,
        pso: any MTLComputePipelineState
    ) -> QWPSODiagnosticRow {
        QWPSODiagnosticRow(
            name: name,
            metallib: metallib,
            maxTotalThreadsPerThreadgroup: pso.maxTotalThreadsPerThreadgroup,
            effectiveMaxThreadsPerThreadgroup: pso.effectiveMaxThreadsPerThreadgroup,
            threadExecutionWidth: pso.threadExecutionWidth,
            staticThreadgroupMemoryLength: pso.staticThreadgroupMemoryLength
        )
    }

    internal func emitPSODiagnosticHeaderIfEnabled() {
        guard Self.dumpPSOsEnabled else { return }
        FileHandle.standardError.write(Data((formatPSODiagnosticHeader() + "\n").utf8))
    }

    internal func emitPSODiagnosticIfEnabled(key: String, pso: any MTLComputePipelineState) {
        guard Self.dumpPSOsEnabled else { return }
        let row = Self.makePSODiagnosticRow(name: key, metallib: metallibName, pso: pso)
        FileHandle.standardError.write(Data((Self.formatPSODiagnosticLine(row) + "\n").utf8))
    }

    internal func emitPSODiagnosticsIfEnabled(_ entries: [(String, any MTLComputePipelineState)]) {
        guard Self.dumpPSOsEnabled, !entries.isEmpty else { return }
        let libName = metallibName
        let sorted = entries.sorted { $0.0 < $1.0 }
        var out = ""
        out.reserveCapacity(sorted.count * 128)
        for (key, pso) in sorted {
            let row = Self.makePSODiagnosticRow(name: key, metallib: libName, pso: pso)
            out += Self.formatPSODiagnosticLine(row)
            out += "\n"
        }
        FileHandle.standardError.write(Data(out.utf8))
    }
}
