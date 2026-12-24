// QWWeightView.swift — Quantized weight view (format + shape + rotation basis).
import Foundation
import Metal
import QWCore
import QWQuant

/// Read-side view of one quantized weight tensor: it names the FORMAT as well
/// as the shape, so the arena can be sized at the pair's NATIVE bytes.
public struct QWWeightView: Sendable {
    /// Canonical quantized container + rotation-basis discriminant.
    public enum ContainerKind: Sendable, Equatable, Hashable {
        case incumbentHQ4G32
        case shvq(bits: Int, group: Int)
        case rotatedHQ(bits: Int, group: Int)
        case nativeAffine(bits: Int, group: Int)
        case w4a8Swiz(group: Int, rotated: Bool)
        case w8a8Swiz(group: Int, rotated: Bool)
        case swar(bits: Int, group: Int)
        case bf16
        case f16

        public var bits: Int {
            switch self {
            case .incumbentHQ4G32, .w4a8Swiz: return 4
            case .w8a8Swiz: return 8
            case .shvq(let bits, _), .rotatedHQ(let bits, _), .nativeAffine(let bits, _), .swar(let bits, _):
                return bits
            case .bf16, .f16: return 16
            }
        }

        public var groupSize: Int {
            switch self {
            case .incumbentHQ4G32: return 32
            case .w4a8Swiz(let group, _), .w8a8Swiz(let group, _): return group
            case .shvq(_, let group), .rotatedHQ(_, let group), .nativeAffine(_, let group), .swar(_, let group):
                return group
            case .bf16, .f16: return 1
            }
        }

        public var isRotated: Bool {
            switch self {
            case .incumbentHQ4G32, .shvq, .rotatedHQ, .swar: return true
            case .w4a8Swiz(_, let rotated), .w8a8Swiz(_, let rotated): return rotated
            case .nativeAffine, .bf16, .f16: return false
            }
        }

        public var isIncumbentContainer: Bool { self == .incumbentHQ4G32 }

        public var isSHVQ: Bool {
            if case .shvq = self { return true }
            return false
        }

        public var isW4A8: Bool {
            if case .w4a8Swiz = self { return true }
            return false
        }

        public var isW8A8: Bool {
            if case .w8a8Swiz = self { return true }
            return false
        }

        public var isSWAR: Bool {
            if case .swar = self { return true }
            return false
        }

        public var isInt8NAX: Bool { isW4A8 || isW8A8 }

        public var formatName: String {
            switch self {
            case .incumbentHQ4G32:
                return "HQ4_G32"
            case .shvq(let bits, let group):
                return QWSHVQBlock.formatName(bits: bits, group: group)
            case .rotatedHQ(let bits, let group):
                return "HQ\(bits)_G\(group)"
            case .nativeAffine(let bits, let group):
                return QWAQBlock.formatName(bits: bits, group: group)
            case .w4a8Swiz(let group, let rotated):
                return rotated ? "HQ4A8_G\(group)" : "W4A8_G\(group)"
            case .w8a8Swiz(let group, let rotated):
                return rotated ? "HQ8A8_G\(group)" : "W8A8_G\(group)"
            case .swar(let bits, let group):
                return QWSWARBlock.formatName(bits: bits, group: group)
            case .bf16:
                return "BF16"
            case .f16:
                return "F16"
            }
        }

        public func rowBytes(k: Int) -> Int {
            switch self {
            case .shvq(let bits, let group):
                return QWSHVQBlock.rowBytes(bits: bits, group: group, k: k)
            case .swar(let bits, _):
                return QWSWARBlock.rowBytes(bits: bits, k: k)
            case .incumbentHQ4G32, .rotatedHQ, .nativeAffine, .w4a8Swiz, .w8a8Swiz:
                return QWAQBlock.rowBytes(bits: bits, group: groupSize, k: k)
            case .bf16, .f16:
                return k * 2
            }
        }

        internal var validatedGroupBytes: Int? {
            switch self {
            case .incumbentHQ4G32:
                return QWAQBlock.bytesIfBlockSupported(bits: 4, group: 32)
            case .shvq(let bits, let group):
                guard QWSHVQBlock.isSupported(bits: bits, group: group) else { return nil }
                return QWSHVQBlock.bytesIfSupported(bits: bits, group: group)
            case .rotatedHQ(let bits, let group):
                guard QWAQBlock.isHQSupported(bits: bits, group: group) else { return nil }
                return QWAQBlock.bytesIfBlockSupported(bits: bits, group: group)
            case .nativeAffine(let bits, let group):
                guard QWAQBlock.isSupported(bits: bits, group: group) else { return nil }
                return QWAQBlock.bytesIfBlockSupported(bits: bits, group: group)
            case .w4a8Swiz(let group, _):
                guard group == 64 || group == 128 || group == 256 else { return nil }
                return QWAQBlock.bytesIfBlockSupported(bits: 4, group: group)
            case .w8a8Swiz(let group, _):
                guard group == 64 || group == 128 else { return nil }
                return QWAQBlock.bytesIfBlockSupported(bits: 8, group: group)
            case .swar(let bits, let group):
                guard QWSWARBlock.isSupported(bits: bits, group: group) else { return nil }
                return QWSWARBlock.tileBytes(bits: bits)
            case .bf16, .f16:
                return 2
            }
        }
    }

    public let blocks: QWTensorValue
    public var scales: QWTensorValue { blocks }
    public let n: Int          // output rows
    public let k: Int          // inner dim (must be % groupSize)
    public let containerKind: ContainerKind

    public var bits: Int { containerKind.bits }
    public var groupSize: Int { containerKind.groupSize }
    public var isRotated: Bool { containerKind.isRotated }
    public var isIncumbentContainer: Bool { containerKind.isIncumbentContainer }
    public var isSHVQ: Bool { containerKind.isSHVQ }
    public var isW4A8: Bool { containerKind.isW4A8 }
    public var isW8A8: Bool { containerKind.isW8A8 }
    public var isSWAR: Bool { containerKind.isSWAR }
    public var isInt8NAX: Bool { containerKind.isInt8NAX }

    /// The bytes this bank's rows take at the pair's native size.
    public var rowBytes: Int { containerKind.rowBytes(k: k) }
    /// The bytes the whole bank takes at the pair's native size.
    public var requiredBytes: Int {
        let backingRows = (containerKind.isInt8NAX || containerKind.isSWAR) ? (((n + 15) / 16) * 16) : n
        return rowBytes * backingRows
    }
    /// Canonical container format name for logging and kernel routing.
    public var formatName: String { containerKind.formatName }

    /// Designated container-typed initializer validating shape, group alignment, and backing bytes.
    public init?(blocks: QWTensorValue, n: Int, k: Int, containerKind: ContainerKind) {
        let backingRows = (containerKind.isInt8NAX || containerKind.isSWAR) ? (((n + 15) / 16) * 16) : n
        guard n > 0, k > 0, k % containerKind.groupSize == 0,
              containerKind.validatedGroupBytes != nil,
              (!containerKind.isSWAR || n % 16 == 0),
              blocks.bytes >= backingRows * containerKind.rowBytes(k: k)
        else { return nil }
        self.blocks = blocks
        self.n = n
        self.k = k
        self.containerKind = containerKind
    }

    /// `isRotated` has no default so every construction explicitly states the basis.
    public init?(blocks: QWTensorValue, n: Int, k: Int,
                 bits: Int = 4, groupSize: Int = 32, isRotated: Bool,
                 isIncumbentContainer: Bool? = nil, isSHVQ: Bool = false) {
        let incumbent = isIncumbentContainer ?? (!isSHVQ && isRotated && bits == 4 && groupSize == 32)
        let kind: ContainerKind
        if isSHVQ {
            guard isRotated && !incumbent else { return nil }
            kind = .shvq(bits: bits, group: groupSize)
        } else if incumbent {
            guard isRotated && bits == 4 && groupSize == 32 else { return nil }
            kind = .incumbentHQ4G32
        } else if isRotated {
            kind = .rotatedHQ(bits: bits, group: groupSize)
        } else {
            kind = .nativeAffine(bits: bits, group: groupSize)
        }
        self.init(blocks: blocks, n: n, k: k, containerKind: kind)
    }

    /// A sub-view over other bytes of the same bank inheriting format and basis.
    public func subview(blocks: QWTensorValue, n: Int, k: Int) -> QWWeightView? {
        QWWeightView(blocks: blocks, n: n, k: k, containerKind: containerKind)
    }
}

extension QWWeightView: Equatable {
    /// Two views are equal when format, shape, and underlying buffer slice match.
    public static func == (a: QWWeightView, b: QWWeightView) -> Bool {
        a.n == b.n && a.k == b.k
            && a.containerKind == b.containerKind
            && a.blocks.bytes == b.blocks.bytes
            && a.blocks.offset == b.blocks.offset
            && a.blocks.region.base == b.blocks.region.base
            && a.blocks.region.buffer === b.blocks.region.buffer
    }
}
