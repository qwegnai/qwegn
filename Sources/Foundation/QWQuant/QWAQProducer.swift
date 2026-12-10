// QWAQProducer.swift — the two producers: the BF16 quantiser and the MLX
// repacker.
//
// They are the host side of the contract the Metal writers implement, and
// the bytes they produce are the incumbent Python packer's, exactly.

import Foundation

/// The load-time producers for the size-preserving affine-quantised family.
public enum QWAQProducer {
    /// Can the header hold this scale and this bias exactly? A value f16
    /// cannot hold is refused, not rounded: a rounded bias is a different
    /// weight. f16 SUBNORMALS are exact and are accepted.
    public static func headerHolds(scale: Float, bias: Float) -> Bool {
        Float(Float16(scale)) == scale && Float(Float16(bias)) == bias
    }
}

/// What the family's producers refuse, by name.
public enum QWAQProducerError: Error, CustomStringConvertible {
    /// The block's f16 header cannot hold this scale or this bias exactly.
    /// Rounding it would decode to a different weight, so the group is
    /// refused instead.
    case headerNotRepresentable(scale: Float, bias: Float)

    public var description: String {
        switch self {
        case let .headerNotRepresentable(scale, bias):
            return "the f16 header cannot hold scale \(scale) and bias \(bias) exactly"
        }
    }
}
