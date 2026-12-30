// QWFPWeightBanks.swift — Generalized FP element dtypes, Metal buffer slices, and MoE expert bank descriptors.
import Foundation
import Metal
import QWCore

/// Bump-allocated sub-arena alias shared by layer-streaming checkpoint sources and runtime slabs.
public typealias QWSubArena = QWSubAllocator

/// Element scalar representations supported by generalized FP GEMM/MoE kernels.
public enum QWFPElemDtype: UInt32, Sendable, Hashable {
    case f16 = 0
    case bf16 = 1
    case f32 = 2

    public var byteSize: Int {
        switch self {
        case .f16, .bf16: return 2
        case .f32: return 4
        }
    }

    public var bf16KernelCode: UInt32 {
        switch self {
        case .bf16: return 0
        case .f32: return 1
        case .f16: return 2
        }
    }

    public init?(qwdType: QWDType) {
        switch qwdType {
        case .f16: self = .f16
        case .bf16: self = .bf16
        case .f32: self = .f32
        default: return nil
        }
    }
}

/// Zero-copy Metal buffer + byte offset descriptor shared by tensor-arena and standalone callers.
public struct QWFPBufferSlice: @unchecked Sendable {
    public let buffer: any MTLBuffer
    public let offset: Int
    public let bytes: Int

    public init(buffer: any MTLBuffer, offset: Int = 0, bytes: Int = 0) {
        self.buffer = buffer
        self.offset = offset
        self.bytes = bytes
    }

    public init(_ tensor: QWTensorValue) {
        self.buffer = tensor.region.buffer
        self.offset = tensor.region.base + tensor.offset
        self.bytes = tensor.bytes
    }

    @inline(__always)
    public func slice(byteOffset: Int, bytes: Int? = nil) -> QWFPBufferSlice {
        let rem = self.bytes > 0 ? max(0, self.bytes - byteOffset) : 0
        return QWFPBufferSlice(buffer: buffer, offset: offset + byteOffset, bytes: bytes ?? rem)
    }

    @inline(__always)
    public func bind(_ enc: any MTLComputeCommandEncoder, index: Int) {
        enc.setBuffer(buffer, offset: offset, index: index)
    }
}

/// Row-major `bfloat16 [n, k]` dense weight matrix.
public struct QWBF16Bank: Sendable {
    public let weights: QWFPBufferSlice
    public let n: Int
    public let k: Int

    public init(weights: QWFPBufferSlice, n: Int, k: Int) {
        self.weights = weights
        self.n = n
        self.k = k
    }

    public init(weights: QWTensorValue, n: Int, k: Int) {
        self.init(weights: QWFPBufferSlice(weights), n: n, k: k)
    }
}

/// Block-16 FP4 (`NVFP4_G16`) weights with E4M3FN group scales and optional per-expert `s2`.
public struct QWNVFP4Bank: Sendable {
    public let weights: QWFPBufferSlice
    public let scales: QWFPBufferSlice
    public let scales2: QWFPBufferSlice?
    public let experts: Int
    public let rowsPerExpert: Int
    public let k: Int
    public let splitGateUpScales2: Bool

    public init(weights: QWFPBufferSlice, scales: QWFPBufferSlice,
                scales2: QWFPBufferSlice? = nil,
                experts: Int, rowsPerExpert: Int, k: Int,
                splitGateUpScales2: Bool = false) {
        self.weights = weights
        self.scales = scales
        self.scales2 = scales2
        self.experts = experts
        self.rowsPerExpert = rowsPerExpert
        self.k = k
        self.splitGateUpScales2 = splitGateUpScales2
    }
}

/// Block-32 FP8 E4M3FN (`MXFP8_G32`) weights with OCP UE8M0 group scales.
public struct QWMXFP8Bank: Sendable {
    public let weights: QWFPBufferSlice
    public let scales: QWFPBufferSlice
    public let experts: Int
    public let rowsPerExpert: Int
    public let k: Int

    public init(weights: QWFPBufferSlice, scales: QWFPBufferSlice,
                experts: Int, rowsPerExpert: Int, k: Int) {
        self.weights = weights
        self.scales = scales
        self.experts = experts
        self.rowsPerExpert = rowsPerExpert
        self.k = k
    }
}

/// Block-32 FP4 E2M1 (`MXFP4_G32`) weights with OCP UE8M0 group scales.
public struct QWMXFP4Bank: Sendable {
    public let weights: QWFPBufferSlice
    public let scales: QWFPBufferSlice
    public let experts: Int
    public let rowsPerExpert: Int
    public let k: Int

    public init(weights: QWFPBufferSlice, scales: QWFPBufferSlice,
                experts: Int, rowsPerExpert: Int, k: Int) {
        self.weights = weights
        self.scales = scales
        self.experts = experts
        self.rowsPerExpert = rowsPerExpert
        self.k = k
    }
}

/// Contiguous `bfloat16 [experts, rowsPerExpert, k]` MoE expert bank.
public struct QWBF16MoEBank: Sendable {
    public let weights: QWFPBufferSlice
    public let experts: Int
    public let rowsPerExpert: Int
    public let k: Int

    public init(weights: QWFPBufferSlice, experts: Int, rowsPerExpert: Int, k: Int) {
        self.weights = weights
        self.experts = experts
        self.rowsPerExpert = rowsPerExpert
        self.k = k
    }

    public init(weights: QWTensorValue, experts: Int, rowsPerExpert: Int, k: Int) {
        self.init(weights: QWFPBufferSlice(weights), experts: experts, rowsPerExpert: rowsPerExpert, k: k)
    }
}

/// Expert weight storage container spanning legacy quantized banks and native FP/BF16 containers.
public enum QWMoEExpertBank: Sendable {
    case weightView(QWWeightView)
    case nvfp4(QWNVFP4Bank)
    case mxfp8(QWMXFP8Bank)
    case mxfp4(QWMXFP4Bank)
    case bf16(QWBF16MoEBank)

    public var k: Int {
        switch self {
        case .weightView(let v): return v.k
        case .nvfp4(let b): return b.k
        case .mxfp8(let b): return b.k
        case .mxfp4(let b): return b.k
        case .bf16(let b): return b.k
        }
    }

    public var isFPContainer: Bool {
        switch self {
        case .weightView: return false
        case .nvfp4, .mxfp8, .mxfp4, .bf16: return true
        }
    }

    public var weightView: QWWeightView? {
        if case .weightView(let v) = self { return v }
        return nil
    }

    public var residentBytes: Int {
        switch self {
        case .weightView(let v):
            return v.blocks.bytes
        case .nvfp4(let b):
            return max(0, b.experts) * max(0, b.rowsPerExpert) * (max(0, b.k) / 2 + max(0, b.k) / 16)
        case .mxfp8(let b):
            return max(0, b.experts) * max(0, b.rowsPerExpert) * (max(0, b.k) + max(0, b.k) / 32)
        case .mxfp4(let b):
            return max(0, b.experts) * max(0, b.rowsPerExpert) * (max(0, b.k) / 2 + max(0, b.k) / 32)
        case .bf16(let b):
            return max(0, b.experts) * max(0, b.rowsPerExpert) * max(0, b.k) * 2
        }
    }
}
