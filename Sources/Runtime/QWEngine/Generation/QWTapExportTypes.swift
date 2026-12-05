// QWTapExportTypes.swift — Chunk view and error contract for offline DFlash-2 tap export.

import Foundation

/// Contiguous prefill chunk of unrotated BF16 target hidden taps and optional teacher top-K logprobs.
public struct QWTapExportChunk {
    public let tokenStart: Int
    public let tokenCount: Int
    public let tapsBF16U16: UnsafeBufferPointer<UInt16>
    public let topKIndices: UnsafeBufferPointer<Int32>
    public let topKLogprobsF16Bits: UnsafeBufferPointer<UInt16>

    public init(
        tokenStart: Int,
        tokenCount: Int,
        tapsBF16U16: UnsafeBufferPointer<UInt16>,
        topKIndices: UnsafeBufferPointer<Int32>,
        topKLogprobsF16Bits: UnsafeBufferPointer<UInt16>
    ) {
        self.tokenStart = tokenStart
        self.tokenCount = tokenCount
        self.tapsBF16U16 = tapsBF16U16
        self.topKIndices = topKIndices
        self.topKLogprobsF16Bits = topKLogprobsF16Bits
    }
}

public enum QWTapExportError: Error, CustomStringConvertible, Sendable {
    case emptySequence(rowIndex: Int)
    case invalidLayers(String)
    case nonFiniteTap(rowIndex: Int, tokenOffset: Int, elementIndex: Int)
    case nonFiniteLogits(rowIndex: Int, tokenOffset: Int)
    case unsupportedFinalNorm(String)

    public var description: String {
        switch self {
        case .emptySequence(let row):
            return "QWTapExport: sequence at row \(row) is empty"
        case .invalidLayers(let msg):
            return "QWTapExport: invalid target layers (\(msg))"
        case .nonFiniteTap(let row, let tok, let idx):
            return "QWTapExport: non-finite tap at row \(row) token \(tok) elem \(idx)"
        case .nonFiniteLogits(let row, let tok):
            return "QWTapExport: non-finite logits at row \(row) token \(tok)"
        case .unsupportedFinalNorm(let msg):
            return "QWTapExport: unsupported final norm configuration (\(msg))"
        }
    }
}
