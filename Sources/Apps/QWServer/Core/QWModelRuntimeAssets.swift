import Foundation
import CoreFoundation
import QWCore
import QWQuant
import QWToken

public struct QWModelGenerationDefaults: Sendable, Equatable {
    public let temperature: Double?
    public let doSample: Bool?
    public let topP: Double?
    public let topK: Int?
    public let repetitionPenalty: Double?
    public let maxNewTokens: Int?
    public let maxLength: Int?

    public var effectiveTemperature: Double? {
        if doSample == false { return 0 }
        return temperature
    }
}

public struct QWModelRuntimeAssets: Sendable {
    public let assetsURL: URL
    public let descriptor: QWModelDescriptor
    public let tokenizerJSON: Data
    public let tokenizerConfigJSON: Data?
    public let specialTokensMapJSON: Data?
    public let generationConfigJSON: Data?
    public let chatTemplate: QWChatTemplate
    public let generationDefaults: QWModelGenerationDefaults

    public func makeTokenizer() throws -> QWTokenizer {
        try QWTokenizer(
            json: tokenizerJSON,
            tokenizerConfigJSON: tokenizerConfigJSON,
            specialTokensMapJSON: specialTokensMapJSON,
            generationConfigJSON: generationConfigJSON
        )
    }

    public enum Error: Swift.Error, CustomStringConvertible {
        case badJSON(String)
        case badGenerationValue(String)
        case unsupportedConfig(String)
        case templateMissing(String)
        case ambiguousTemplate(String)
        case tokenizerMissing(String)
        case configMissing(String)

        public var description: String {
            switch self {
            case .badJSON(let path): return "model assets: invalid JSON at '\(path)'"
            case .badGenerationValue(let field):
                return "model assets: unsupported generation_config.json value for '\(field)'"
            case .unsupportedConfig(let reason): return "model assets: \(reason)"
            case .templateMissing(let path):
                return "model assets: no chat template found in '\(path)' or chat_template.jinja"
            case .ambiguousTemplate(let path):
                return "model assets: multiple named chat templates in '\(path)' have no 'default' template"
            case .tokenizerMissing(let path): return "model assets: tokenizer.json missing at '\(path)'"
            case .configMissing(let path): return "model assets: config.json missing at '\(path)'"
            }
        }
    }

    /// Lightweight asset load reading only `config.json`, `preprocessor_config.json`,
    /// and `generation_config.json`, avoiding redundant `tokenizer.json` and Jinja parsing.
    public static func loadDescriptorAndDefaults(
        packPath: String,
        assetsOverride: URL? = nil,
        validateChatTemplate: Bool = false
    ) throws -> (assetsURL: URL, descriptor: QWModelDescriptor, generationDefaults: QWModelGenerationDefaults) {
        let location = try QWModelLocation(url: URL(fileURLWithPath: packPath),
                                           assetsOverride: assetsOverride)
        let assets = location.assets
        var descriptor = try validateModelConfig(at: assets.appendingPathComponent("config.json"))
        let preprocURL = assets.appendingPathComponent("preprocessor_config.json")
        if let preprocData = FileManager.default.contents(atPath: preprocURL.path),
           let preprocObj = (try? JSONSerialization.jsonObject(with: preprocData)) as? [String: Any] {
            let mean = (preprocObj["image_mean"] as? [NSNumber])?.map(\.floatValue)
            let std = (preprocObj["image_std"] as? [NSNumber])?.map(\.floatValue)
            descriptor = descriptor.withVisionNormalization(mean: mean, std: std)
        }
        let generationURL = assets.appendingPathComponent("generation_config.json")
        let generationDefaults: QWModelGenerationDefaults
        if FileManager.default.fileExists(atPath: generationURL.path) {
            let object = try jsonObject(at: generationURL)
            generationDefaults = try parseGenerationDefaults(object, path: generationURL.path)
        } else {
            generationDefaults = QWModelGenerationDefaults(
                temperature: nil, doSample: nil, topP: nil, topK: nil,
                repetitionPenalty: nil, maxNewTokens: nil, maxLength: nil)
        }
        if validateChatTemplate {
            let (templateSource, tokenizerContext) = try loadChatTemplate(assets: assets)
            _ = try QWChatTemplate(source: templateSource, tokenizerContext: tokenizerContext)
        }
        return (assets, descriptor, generationDefaults)
    }

    public static func load(packPath: String,
                            assetsOverride: URL? = nil) throws -> QWModelRuntimeAssets {
        let light = try loadDescriptorAndDefaults(packPath: packPath, assetsOverride: assetsOverride)
        let assets = light.assetsURL
        guard let tokenizerURL = QWTokenizer.resolveTokenizerFile(in: assets),
              let tokenizerJSON = FileManager.default.contents(atPath: tokenizerURL.path) else {
            throw Error.tokenizerMissing(assets.appendingPathComponent("tokenizer.json").path)
        }
        let tokenizerConfigJSON = FileManager.default.contents(
            atPath: assets.appendingPathComponent("tokenizer_config.json").path
        )
        let specialTokensMapJSON = FileManager.default.contents(
            atPath: assets.appendingPathComponent("special_tokens_map.json").path
        )
        let generationConfigJSON = FileManager.default.contents(
            atPath: assets.appendingPathComponent("generation_config.json").path
        )
        let (templateSource, tokenizerContext) = try loadChatTemplate(assets: assets)
        let chatTemplate = try QWChatTemplate(source: templateSource, tokenizerContext: tokenizerContext)

        return QWModelRuntimeAssets(assetsURL: assets, descriptor: light.descriptor,
                                   tokenizerJSON: tokenizerJSON,
                                   tokenizerConfigJSON: tokenizerConfigJSON,
                                   specialTokensMapJSON: specialTokensMapJSON,
                                   generationConfigJSON: generationConfigJSON,
                                   chatTemplate: chatTemplate,
                                   generationDefaults: light.generationDefaults)
    }

    private static func validateModelConfig(at url: URL) throws -> QWModelDescriptor {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw Error.configMissing(url.path)
        }
        let descriptor = try QWModelDescriptor.decode(configURL: url)
        // Model-type admission only. Geometry identity stays bound by the
        // pack trailer guard (QWPack); digesting an HF envelope config against
        // frozen constants breaks on text_config.model_type aliasing.
        guard QWModelFamilyRegistry.shared.isSupported(modelType: descriptor.modelType) else {
            throw Error.unsupportedConfig("config.json model_type '\(descriptor.modelType)' is not supported")
        }
        return descriptor
    }

    private static func loadChatTemplate(assets: URL) throws -> (String, [String: QWJson]) {
        let tokenizerConfigURL = assets.appendingPathComponent("tokenizer_config.json")
        let templateURL = assets.appendingPathComponent("chat_template.jinja")
        let tokenizerTemplate: String?
        var tokenizerContext: [String: QWJson] = [:]
        let specialMapURL = assets.appendingPathComponent("special_tokens_map.json")
        if FileManager.default.fileExists(atPath: specialMapURL.path),
           let mapObj = try? jsonObject(at: specialMapURL) {
            for (k, v) in mapObj where k.hasSuffix("_token") {
                if let token = tokenizerToken(from: v) {
                    tokenizerContext[k] = .string(token)
                }
            }
        }
        if FileManager.default.fileExists(atPath: tokenizerConfigURL.path) {
            let object = try jsonObject(at: tokenizerConfigURL)
            tokenizerTemplate = try chatTemplate(from: object["chat_template"],
                                                 path: tokenizerConfigURL.path)
            for (k, v) in object where k.hasSuffix("_token") {
                if let token = tokenizerToken(from: v) {
                    tokenizerContext[k] = .string(token)
                }
            }
        } else {
            tokenizerTemplate = nil
        }

        let bundledTemplate: String?
        if FileManager.default.fileExists(atPath: templateURL.path) {
            do {
                bundledTemplate = try String(contentsOf: templateURL, encoding: .utf8)
            } catch {
                throw Error.unsupportedConfig("chat template at '\(templateURL.path)' is not valid UTF-8")
            }
        } else {
            bundledTemplate = nil
        }

        if let tokenizerTemplate, let bundledTemplate, tokenizerTemplate != bundledTemplate {
            throw Error.unsupportedConfig(
                "chat_template in '\(tokenizerConfigURL.path)' disagrees with '\(templateURL.path)'")
        }
        guard let source = tokenizerTemplate ?? bundledTemplate else {
            throw Error.templateMissing(tokenizerConfigURL.path)
        }
        return (source, tokenizerContext)
    }

    private static func tokenizerToken(from raw: Any?) -> String? {
        if let token = raw as? String { return token }
        if let token = raw as? [String: Any] { return token["content"] as? String }
        return nil
    }

    private static func chatTemplate(from raw: Any?, path: String) throws -> String? {
        guard let raw, !(raw is NSNull) else { return nil }
        if let value = raw as? String { return value }
        guard let entries = raw as? [[String: Any]], !entries.isEmpty else {
            throw Error.badJSON(path)
        }
        let selected: [String: Any]
        if let defaultEntry = entries.first(where: { ($0["name"] as? String) == "default" }) {
            selected = defaultEntry
        } else if entries.count == 1 {
            selected = entries[0]
        } else {
            throw Error.ambiguousTemplate(path)
        }
        guard let value = selected["template"] as? String else {
            throw Error.badJSON(path)
        }
        return value
    }

    private static func jsonObject(at url: URL) throws -> [String: Any] {
        do {
            guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
                    as? [String: Any] else {
                throw Error.badJSON(url.path)
            }
            return object
        } catch let error as Error {
            throw error
        } catch {
            throw Error.badJSON(url.path)
        }
    }

    private static func parseGenerationDefaults(_ object: [String: Any],
                                                path: String) throws -> QWModelGenerationDefaults {
        func number<T: LosslessStringConvertible>(_ key: String, as: T.Type) throws -> T? {
            guard let raw = object[key], !(raw is NSNull) else { return nil }
            guard let number = raw as? NSNumber,
                  CFGetTypeID(number) != CFBooleanGetTypeID(),
                  let value = T(String(describing: number)) else {
                throw Error.badGenerationValue("\(path):\(key)")
            }
            return value
        }
        func bool(_ key: String) throws -> Bool? {
            guard let raw = object[key], !(raw is NSNull) else { return nil }
            guard let value = raw as? NSNumber,
                  CFGetTypeID(value) == CFBooleanGetTypeID() else {
                throw Error.badGenerationValue("\(path):\(key)")
            }
            return value.boolValue
        }

        let temperature = try number("temperature", as: Double.self)
        let topP = try number("top_p", as: Double.self)
        let topK = try number("top_k", as: Int.self)
        let repetitionPenalty = try number("repetition_penalty", as: Double.self)
        let maxNewTokens = try number("max_new_tokens", as: Int.self)
        let maxLength = try number("max_length", as: Int.self)
        let doSample = try bool("do_sample")

        if let temperature, !temperature.isFinite || temperature < 0 {
            throw Error.badGenerationValue("\(path):temperature")
        }
        if let topP, !topP.isFinite || topP <= 0 || topP > 1 {
            throw Error.badGenerationValue("\(path):top_p")
        }
        let normalizedTopK: Int?
        if let topK {
            if topK == -1 {
                normalizedTopK = 0
            } else if topK < 0 {
                throw Error.badGenerationValue("\(path):top_k")
            } else {
                normalizedTopK = topK
            }
        } else {
            normalizedTopK = nil
        }
        if let repetitionPenalty,
           !repetitionPenalty.isFinite || repetitionPenalty <= 0 {
            throw Error.badGenerationValue("\(path):repetition_penalty")
        }
        if let maxNewTokens, maxNewTokens < 0 {
            throw Error.badGenerationValue("\(path):max_new_tokens")
        }
        if let maxLength, maxLength <= 0 {
            throw Error.badGenerationValue("\(path):max_length")
        }
        return QWModelGenerationDefaults(
            temperature: temperature, doSample: doSample, topP: topP, topK: normalizedTopK,
            repetitionPenalty: repetitionPenalty, maxNewTokens: maxNewTokens,
            maxLength: maxLength)
    }
}
