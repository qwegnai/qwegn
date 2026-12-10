import Foundation

/// HF `quantization` / `quantization_config` block.
public struct QWQuantizationSpec: Sendable, Hashable, Codable {
    public let method: String?
    public let bits: Int?
    public let groupSize: Int?
    public let mode: String?
    public let trunk: String?
    public let expertGateUp: String?
    public let expertDown: String?

    public init(method: String? = nil, bits: Int? = nil, groupSize: Int? = nil, mode: String? = nil,
                trunk: String? = nil, expertGateUp: String? = nil, expertDown: String? = nil) {
        self.method = method; self.bits = bits; self.groupSize = groupSize
        self.mode = mode; self.trunk = trunk; self.expertGateUp = expertGateUp; self.expertDown = expertDown
    }

    private enum CodingKeys: String, CodingKey {
        case method = "quant_method", bits, groupSize = "group_size", mode, trunk
        case expertGateUp = "expert_gate_up", expertDown = "expert_down"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(method: try c.decodeIfPresent(String.self, forKey: .method),
                  bits: try c.decodeIfPresent(Int.self, forKey: .bits),
                  groupSize: try c.decodeIfPresent(Int.self, forKey: .groupSize),
                  mode: try c.decodeIfPresent(String.self, forKey: .mode),
                  trunk: try c.decodeIfPresent(String.self, forKey: .trunk),
                  expertGateUp: try c.decodeIfPresent(String.self, forKey: .expertGateUp),
                  expertDown: try c.decodeIfPresent(String.self, forKey: .expertDown))
    }
}
