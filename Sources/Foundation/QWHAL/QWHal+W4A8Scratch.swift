// QWHal+W4A8Scratch.swift — Pre-allocated dynamic INT8 activation scratch for W4A8 (G64/G128/G256) kernels.
import Foundation
import Metal
import os

public enum QWA8Granularity: Sendable, Equatable {
    case group(Int)
    case perRow
}

public struct QWA8QuantTag: Sendable, Equatable {
    public let xBuffer: ObjectIdentifier
    public let xOffset: Int
    public let rows: Int
    public let k: Int
    public let granularity: QWA8Granularity
    public let flags: UInt32
}

private final class QWA8QuantTagBox: @unchecked Sendable {
    private let lock = OSAllocatedUnfairLock<QWA8QuantTag?>(initialState: nil)

    func record(_ tag: QWA8QuantTag) {
        lock.withLock { $0 = tag }
    }

    func invalidate() {
        lock.withLock { $0 = nil }
    }

    func matches(_ candidate: QWA8QuantTag) -> Bool {
        lock.withLock { $0 == candidate }
    }
}

public struct QWW4A8Scratch: @unchecked Sendable {
    public static let maxGdnAbCols = 256

    public let buffer: any MTLBuffer
    public let maxRows: Int
    public let maxK: Int
    public let xqOffset: Int
    public let xscOffset: Int
    public let xsumOffset: Int
    public let ab32Offset: Int
    public let byteLength: Int
    private let tagBox = QWA8QuantTagBox()

    public func recordQuantTag(
        xBuffer: any MTLBuffer, xOffset: Int, rows: Int, k: Int,
        granularity: QWA8Granularity, flags: UInt32 = 0
    ) {
        tagBox.record(QWA8QuantTag(
            xBuffer: ObjectIdentifier(xBuffer), xOffset: xOffset,
            rows: rows, k: k, granularity: granularity, flags: flags
        ))
    }

    public func matchesQuantTag(
        xBuffer: any MTLBuffer, xOffset: Int, rows: Int, k: Int,
        granularity: QWA8Granularity, flags: UInt32 = 0
    ) -> Bool {
        tagBox.matches(QWA8QuantTag(
            xBuffer: ObjectIdentifier(xBuffer), xOffset: xOffset,
            rows: rows, k: k, granularity: granularity, flags: flags
        ))
    }

    public func invalidateQuantTag() {
        tagBox.invalidate()
    }

    private static func align256(_ bytes: Int) -> Int {
        ((max(1, bytes) + 255) / 256) * 256
    }

    public static func normalizedBounds(maxRows: Int, maxK: Int) -> (rows: Int, k: Int) {
        let rows = ((max(16, maxRows) + 63) / 64) * 64
        let k = ((max(64, maxK) + 63) / 64) * 64
        return (rows, k)
    }

    public static func requiredBytes(maxRows: Int, maxK: Int) -> Int {
        let (rows, k) = normalizedBounds(maxRows: maxRows, maxK: maxK)
        let maxGroups = k / 64
        let xqBytes = align256(rows * k)
        let xscBytes = align256(maxGroups * rows * 4)
        let xsumBytes = align256(maxGroups * rows * 4)
        let ab32Bytes = align256(rows * maxGdnAbCols * 4)
        return xqBytes + xscBytes + xsumBytes + ab32Bytes
    }

    public init?(buffer: any MTLBuffer, baseOffset: Int = 0, maxRows: Int, maxK: Int) {
        let (rows, k) = Self.normalizedBounds(maxRows: maxRows, maxK: maxK)
        let maxGroups = k / 64
        let xqBytes = Self.align256(rows * k)
        let xscBytes = Self.align256(maxGroups * rows * 4)
        let xsumBytes = Self.align256(maxGroups * rows * 4)
        let ab32Bytes = Self.align256(rows * Self.maxGdnAbCols * 4)
        let total = xqBytes + xscBytes + xsumBytes + ab32Bytes
        guard baseOffset >= 0, baseOffset % 256 == 0, baseOffset + total <= buffer.length else {
            return nil
        }
        self.buffer = buffer
        self.maxRows = rows
        self.maxK = k
        self.xqOffset = baseOffset
        self.xscOffset = baseOffset + xqBytes
        self.xsumOffset = baseOffset + xqBytes + xscBytes
        self.ab32Offset = baseOffset + xqBytes + xscBytes + xsumBytes
        self.byteLength = total
    }

    public init?(device: any MTLDevice, maxRows: Int, maxK: Int) {
        let total = Self.requiredBytes(maxRows: maxRows, maxK: maxK)
        guard let buf = device.makeBuffer(length: total, options: .storageModeShared) else {
            return nil
        }
        buf.label = "qwg.w4a8.scratch"
        self.init(buffer: buf, baseOffset: 0, maxRows: maxRows, maxK: maxK)
    }
}

extension QWHal {
    public var w4a8Scratch: QWW4A8Scratch? {
        w4a8ScratchState.withLock { $0 }
    }

    @discardableResult
    public func prepareW4A8Scratch(maxRows: Int, maxK: Int) throws -> QWW4A8Scratch {
        let (reqRows, reqK) = QWW4A8Scratch.normalizedBounds(maxRows: maxRows, maxK: maxK)
        if let existing = w4a8ScratchState.withLock({ $0 }),
           existing.maxRows >= reqRows, existing.maxK >= reqK {
            return existing
        }
        if psoState.withLock({ $0.frozen }) {
            throw QWHalError.kernelMissing(
                "QWW4A8Scratch(\(reqRows)x\(reqK)) not preallocated before freezePipelines()"
            )
        }
        let prev = w4a8ScratchState.withLock { $0 }
        let allocRows = max(reqRows, prev?.maxRows ?? 0)
        let allocK = max(reqK, prev?.maxK ?? 0)
        guard let allocated = QWW4A8Scratch(device: device, maxRows: allocRows, maxK: allocK) else {
            throw QWHalError.kernelMissing("QWW4A8Scratch buffer allocation failed")
        }
        return w4a8ScratchState.withLock { state in
            if let cur = state, cur.maxRows >= allocRows, cur.maxK >= allocK {
                return cur
            }
            state = allocated
            return allocated
        }
    }
}
