// DriverBatchHeadScratch.swift — Preallocated 8-row batched head scratch and GPU token selector.
import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWHead

/// Preallocated 8-row head output, argmax, and stochastic selector scratch shared across batched steps.
final class QWBatchHeadScratch {
    static let maxBatchRows = 8
    let buffer: any MTLBuffer
    let vocab: Int
    let argmaxSlots: Int
    private let region: QWMRegion
    private let logitsOffset: Int
    private let keysHiOffset: Int
    private let keysLoOffset: Int
    private let tokensOffset: Int
    let tokenSelector: QWTokenSelector?
    private let selectorBuf: (any MTLBuffer)?

    init(hal: QWHal, vocab: Int) throws {
        func align256(_ bytes: Int) -> Int { (bytes + 255) / 256 * 256 }
        let slots = max(1, max(QWHead.argmaxSlots(vocab), QWHead.batchedArgmaxSlots(vocab)))
        let rows = Self.maxBatchRows
        let logitsBytes = align256(rows * max(1, vocab) * 4)
        let keysBytes = align256(rows * slots * 4)
        let tokensBytes = align256(rows * 4)
        let total = logitsBytes + 2 * keysBytes + tokensBytes
        guard let buf = hal.device.makeBuffer(length: total, options: .storageModeShared) else {
            throw QWEngineDriverError.state("failed to allocate batched head scratch")
        }
        self.buffer = buf; self.vocab = vocab; self.argmaxSlots = slots
        self.region = QWMRegion(buffer: buf, base: 0, length: total)
        self.logitsOffset = 0; self.keysHiOffset = logitsBytes
        self.keysLoOffset = logitsBytes + keysBytes; self.tokensOffset = logitsBytes + 2 * keysBytes
        if vocab > 0 {
            let selBytes = QWTokenSelector.allocationBytes(vocabLimit: vocab, vocabulary: vocab, maxRows: rows)
            if let sBuf = hal.device.makeBuffer(length: max(256, selBytes), options: .storageModeShared) {
                let sAlloc = QWSubAllocator(region: QWMRegion(buffer: sBuf, base: 0, length: sBuf.length))
                self.selectorBuf = sBuf
                self.tokenSelector = try? QWTokenSelector(
                    vocabLimit: vocab, allocator: sAlloc, vocabulary: vocab, maxRows: rows
                )
            } else {
                self.selectorBuf = nil; self.tokenSelector = nil
            }
        } else {
            self.selectorBuf = nil; self.tokenSelector = nil
        }
    }

    private func rowTensor(_ base: Int, stride: Int, _ row: Int, _ count: Int, _ dt: QWDType) -> QWTensorValue {
        QWTensorValue(region: region, offset: base + row * stride, shape: QWTensorShape([count], dt))
    }

    func logitsView(rows: Int) -> QWTensorValue { rowTensor(logitsOffset, stride: 0, 0, rows * vocab, .f32) }
    func logitRow(_ row: Int) -> QWTensorValue { rowTensor(logitsOffset, stride: vocab * 4, row, vocab, .f32) }
    func keysHiView(rows: Int) -> QWTensorValue { rowTensor(keysHiOffset, stride: 0, 0, rows * argmaxSlots, .i32) }
    func keysHiRow(_ row: Int) -> QWTensorValue { rowTensor(keysHiOffset, stride: argmaxSlots * 4, row, argmaxSlots, .i32) }
    func keysLoView(rows: Int) -> QWTensorValue { rowTensor(keysLoOffset, stride: 0, 0, rows * argmaxSlots, .i32) }
    func keysLoRow(_ row: Int) -> QWTensorValue { rowTensor(keysLoOffset, stride: argmaxSlots * 4, row, argmaxSlots, .i32) }
    func tokensView(rows: Int) -> QWTensorValue { rowTensor(tokensOffset, stride: 0, 0, rows, .i32) }
    func tokenRow(_ row: Int) -> QWTensorValue { rowTensor(tokensOffset, stride: 4, row, 1, .i32) }

    func readToken(_ row: Int) -> Int {
        Int(buffer.contents().advanced(by: tokensOffset + row * 4).assumingMemoryBound(to: Int32.self).pointee)
    }

    func logitBuffer(_ row: Int) -> UnsafeBufferPointer<Float> {
        let ptr = buffer.contents().advanced(by: logitsOffset + row * vocab * 4).assumingMemoryBound(to: Float.self)
        return UnsafeBufferPointer(start: ptr, count: vocab)
    }
}
