// QWAttnApply.swift — engine-side encoder for the C08 prefill attention.
//
// Contract mirrors qwattn.metal exactly: grid = ⌈S/32⌉·24 WORKGROUPS of 128
// threads (dispatchThreadgroups — dispatchThreads would dispatch 24 THREADS
// and leave 3.5 simdgroups inactive, the zero-strip bug of C08). Inputs must
// carry the +32 zero PAD ROWS the collective loads cannot clamp (fragment
// loads run unmasked over tile tails; padded rows produce S̃ = 0, are masked
import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc

public enum QWAttnError: Error, CustomStringConvertible {
    case badShape(String)
    public var description: String { switch self { case .badShape(let s): return "QWAttnError badShape: \(s)" } }
}

/// Encoder for `qwg_attn_prefill`. Stateless after init (no host tables).
public final class QWAttnPrefill {
    public enum Backend: Sendable {
        case naxX64
    }

    /// Extra f16 rows every attention input tensor must carry past S.
    public static let padRows = 32
    public let geometry: QWModelGeometry
    private let hal: QWHal
    private let pso: (any MTLComputePipelineState)?
    public let kernelName: String
    public let threadsPerThreadgroup: Int
    public let tileRows: Int
    public var padRows: Int { tileRows }

    public init(hal: QWHal, backend _: Backend = .naxX64, geometry: QWModelGeometry, enabled: Bool = true) throws {
        self.geometry = geometry
        self.hal = hal
        self.kernelName = "qwg_attn_prefill_nax_x64"
        self.threadsPerThreadgroup = 128
        self.tileRows = 32
        self.pso = (enabled && hal.caps.isMetal4TensorCapable) ? try hal.pipeline(self.kernelName) : nil
    }

    /// Encode one causal GQA prefill. q [S+32][12288] (Q‖gate interleaved),
    /// k/v [S+32][1024] (zero pad rows required — see header), out
    /// [S][6144] = o_proj input. Rows S..<S+32 of inputs are never read for
    public func encode(_ enc: any MTLComputeCommandEncoder,
                       qgate: QWTensorValue, k: QWTensorValue, v: QWTensorValue,
                       out: QWTensorValue, S: Int) throws {
        let sp = (S + tileRows - 1) / tileRows * tileRows
        let wantQGate = sp * geometry.qProjOut
        let wantKV = sp * geometry.kvHeads * geometry.headDim
        let wantOut = S * geometry.qHeads * geometry.headDim
        guard S > 0, qgate.shape.dtype == .f16, k.shape.dtype == .f16, v.shape.dtype == .f16,
              out.shape.dtype == .f16,
              qgate.shape.elementCount == wantQGate,
              k.shape.elementCount == wantKV, v.shape.elementCount == wantKV,
              out.shape.elementCount == wantOut
        else { throw QWAttnError.badShape("S=\(S): inputs need \(wantQGate)/\(wantKV) f16 (+\(tileRows) pad rows), out \(wantOut)") }
        guard let pso else {
            throw QWAttnError.badShape("QWAttnPrefill disabled")
        }
        enc.setComputePipelineState(pso)
        qgate.bind(enc, index: 0)
        k.bind(enc, index: 1)
        v.bind(enc, index: 2)
        out.bind(enc, index: 3)
        var sU = UInt32(S)
        enc.setBytes(&sU, length: 4, index: 4)
        let tiles = (S + tileRows - 1) / tileRows   // pad rows guard tail loads; they add no work
        enc.dispatchThreadgroups(MTLSize(width: tiles * geometry.qHeads, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threadsPerThreadgroup, height: 1, depth: 1))
    }
}
