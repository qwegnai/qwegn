// MMTestInterleaveHelper.swift — Test-only X0 slab interleaving helper for QWMMTests.
import Foundation
@testable import QWMM

func qwInterleaveX0(
    textEmbeddings: [Float],
    visualTokens: [Float],
    plan: QWX0Plan,
    hiddenDim: Int
) throws -> [Float] {
    var x0 = [Float](repeating: 0, count: plan.rows * hiddenDim)
    try qwInterleaveX0(
        into: &x0,
        textEmbeddings: textEmbeddings,
        visualTokens: visualTokens,
        plan: plan,
        hiddenDim: hiddenDim
    )
    return x0
}

func qwInterleaveX0(
    into x0: inout [Float],
    textEmbeddings: [Float],
    visualTokens: [Float],
    plan: QWX0Plan,
    hiddenDim: Int
) throws {
    guard hiddenDim >= 0 else {
        throw QWGridError.bufferLength(expected: 0, actual: x0.count)
    }
    let (expectedTotal, totalOverflow) = plan.rows.multipliedReportingOverflow(by: hiddenDim)
    guard !totalOverflow, x0.count == expectedTotal else {
        throw QWGridError.bufferLength(expected: totalOverflow ? Int.max : expectedTotal, actual: x0.count)
    }
    try x0.withUnsafeMutableBufferPointer { x0Buf in
        try textEmbeddings.withUnsafeBufferPointer { textBuf in
            try visualTokens.withUnsafeBufferPointer { visBuf in
                var textOffset = 0
                var visOffset = 0
                for span in plan.spans {
                    let dstOffset = span.rowStart * hiddenDim
                    let count = span.rowCount * hiddenDim
                    switch span.content {
                    case .text:
                        guard textOffset + count <= textBuf.count else {
                            throw QWGridError.bufferLength(expected: textOffset + count, actual: textBuf.count)
                        }
                        for i in 0..<count {
                            x0Buf[dstOffset + i] = textBuf[textOffset + i]
                        }
                        textOffset += count
                    case .vision:
                        guard visOffset + count <= visBuf.count else {
                            throw QWGridError.bufferLength(expected: visOffset + count, actual: visBuf.count)
                        }
                        for i in 0..<count {
                            x0Buf[dstOffset + i] = visBuf[visOffset + i]
                        }
                        visOffset += count
                    }
                }
            }
        }
    }
}
