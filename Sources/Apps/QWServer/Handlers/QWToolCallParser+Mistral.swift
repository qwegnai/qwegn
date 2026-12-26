// QWToolCallParser+Mistral.swift — Mistral v11+/v15 [TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...} parser.
import Foundation
import QWToken

extension QWToolCallParser {
    private static let mistralOpenTag = "[TOOL_CALLS]"
    private static let mistralArgsMarker = "[ARGS]"
    private static let mistralCallIdMarker = "[CALL_ID]"

    /// Parses Mistral `[TOOL_CALLS]` segments starting right after the first `[TOOL_CALLS]` tag.
    static func parseMistralSegments(
        afterFirstOpen: Substring,
        schemas: ToolSchemas,
        dropIncomplete: Bool
    ) -> (calls: [ToolCall], trailing: Substring, incomplete: Bool) {
        var calls: [ToolCall] = []
        var incomplete = false
        var cursor = afterFirstOpen.startIndex
        let end = afterFirstOpen.endIndex

        while cursor < end {
            while cursor < end, afterFirstOpen[cursor].isWhitespace {
                cursor = afterFirstOpen.index(after: cursor)
            }
            guard cursor < end else { break }

            if afterFirstOpen[cursor...].hasPrefix(mistralOpenTag) {
                cursor = afterFirstOpen.index(cursor, offsetBy: mistralOpenTag.count)
                continue
            }

            if afterFirstOpen[cursor] == "[" {
                if let (arrEnd, balanced) = balancedContainerEnd(in: afterFirstOpen, from: cursor, openChar: "[", closeChar: "]") {
                    if !balanced {
                        incomplete = true
                        if dropIncomplete { return (calls, afterFirstOpen[end...], true) }
                    }
                    let slice = String(afterFirstOpen[cursor..<arrEnd])
                    if let data = slice.data(using: .utf8),
                       let arr = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] {
                        for item in arr {
                            if let call = makeJSONArrayCall(item, schemas: schemas) {
                                calls.append(call)
                            }
                        }
                    }
                    cursor = arrEnd
                    continue
                }
            }

            if afterFirstOpen[cursor] == "{" {
                if let (objEnd, balanced) = balancedContainerEnd(in: afterFirstOpen, from: cursor, openChar: "{", closeChar: "}") {
                    if !balanced {
                        incomplete = true
                        if dropIncomplete { return (calls, afterFirstOpen[end...], true) }
                    }
                    let slice = String(afterFirstOpen[cursor..<objEnd])
                    if let data = slice.data(using: .utf8),
                       let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                       let call = makeJSONArrayCall(obj, schemas: schemas) {
                        calls.append(call)
                    }
                    cursor = objEnd
                    continue
                }
            }

            let nextOpenAfterCursor = afterFirstOpen[cursor...].range(of: mistralOpenTag)
            guard let argsRange = afterFirstOpen[cursor...].range(of: mistralArgsMarker) else {
                let tailSlice = nextOpenAfterCursor.map { afterFirstOpen[cursor..<$0.lowerBound] } ?? afterFirstOpen[cursor...]
                if nextOpenAfterCursor != nil || !dropIncomplete {
                    let (fnName, explicitId) = parseMistralHeader(tailSlice)
                    if !fnName.isEmpty && !fnName.contains(" ") {
                        calls.append(makeMistralCall(name: fnName, callId: explicitId, rawJSON: "{}", schemas: schemas))
                        cursor = nextOpenAfterCursor?.upperBound ?? end
                        if nextOpenAfterCursor != nil { continue }
                        break
                    }
                }
                incomplete = true
                break
            }

            let header = afterFirstOpen[cursor..<argsRange.lowerBound]
            if let nextOpen = header.range(of: mistralOpenTag) {
                let (zeroName, zeroId) = parseMistralHeader(header[..<nextOpen.lowerBound])
                if !zeroName.isEmpty && !zeroName.contains(" ") {
                    calls.append(makeMistralCall(name: zeroName, callId: zeroId, rawJSON: "{}", schemas: schemas))
                } else {
                    incomplete = true
                }
                cursor = nextOpen.upperBound
                continue
            }

            let (fnName, explicitId) = parseMistralHeader(header)
            var jsonStart = argsRange.upperBound
            while jsonStart < end, afterFirstOpen[jsonStart].isWhitespace {
                jsonStart = afterFirstOpen.index(after: jsonStart)
            }

            guard jsonStart < end else {
                incomplete = true
                if !dropIncomplete, !fnName.isEmpty {
                    calls.append(makeMistralCall(name: fnName, callId: explicitId, rawJSON: "{}", schemas: schemas))
                }
                break
            }

            if afterFirstOpen[jsonStart] != "{" {
                incomplete = true
                if let nextOpen = afterFirstOpen[jsonStart...].range(of: mistralOpenTag) {
                    cursor = nextOpen.upperBound
                    continue
                }
                break
            }

            if let (objEnd, balanced) = balancedContainerEnd(in: afterFirstOpen, from: jsonStart, openChar: "{", closeChar: "}") {
                if !balanced {
                    incomplete = true
                    if dropIncomplete { break }
                }
                let rawJSON = String(afterFirstOpen[jsonStart..<objEnd])
                if !fnName.isEmpty {
                    calls.append(makeMistralCall(name: fnName, callId: explicitId, rawJSON: rawJSON, schemas: schemas))
                }
                cursor = objEnd
            } else {
                incomplete = true
                break
            }
        }
        return (calls, afterFirstOpen[cursor...], incomplete)
    }

    private static func parseMistralHeader(_ header: Substring) -> (name: String, callId: String?) {
        if let cidRange = header.range(of: mistralCallIdMarker) {
            let name = header[..<cidRange.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
            let cid = header[cidRange.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
            return (name, cid.isEmpty ? nil : cid)
        }
        return (header.trimmingCharacters(in: .whitespacesAndNewlines), nil)
    }

    private static func makeMistralCall(
        name: String,
        callId: String?,
        rawJSON: String,
        schemas: ToolSchemas
    ) -> ToolCall {
        let normalizedArgs: String
        if let data = rawJSON.data(using: .utf8),
           let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            let coerced = schemas.coerceDictionary(dict, function: name)
            if let encoded = try? JSONSerialization.data(
                withJSONObject: coerced,
                options: [.sortedKeys, .withoutEscapingSlashes]
            ), let s = String(data: encoded, encoding: .utf8) {
                normalizedArgs = s
            } else {
                normalizedArgs = rawJSON
            }
        } else {
            normalizedArgs = rawJSON
        }
        return ToolCall(
            id: callId ?? generateCallId(),
            type: "function",
            function: ToolCallFunction(name: name, arguments: normalizedArgs)
        )
    }

    private static func makeJSONArrayCall(_ item: [String: Any], schemas: ToolSchemas) -> ToolCall? {
        guard let name = (item["name"] as? String) ?? (item["function"] as? String), !name.isEmpty else {
            return nil
        }
        let callId = item["id"] as? String
        if let rawArgs = item["arguments"] ?? item["parameters"] {
            if let dict = rawArgs as? [String: Any] {
                let coerced = schemas.coerceDictionary(dict, function: name)
                if let d = try? JSONSerialization.data(
                    withJSONObject: coerced,
                    options: [.sortedKeys, .withoutEscapingSlashes]
                ), let s = String(data: d, encoding: .utf8) {
                    return ToolCall(
                        id: callId ?? generateCallId(),
                        type: "function",
                        function: ToolCallFunction(name: name, arguments: s)
                    )
                }
            } else if let str = rawArgs as? String {
                return makeMistralCall(name: name, callId: callId, rawJSON: str, schemas: schemas)
            }
        }
        return ToolCall(
            id: callId ?? generateCallId(),
            type: "function",
            function: ToolCallFunction(name: name, arguments: "{}")
        )
    }

    private static func balancedContainerEnd(
        in text: Substring,
        from start: String.Index,
        openChar: Character,
        closeChar: Character
    ) -> (end: String.Index, balanced: Bool)? {
        guard start < text.endIndex, text[start] == openChar else { return nil }
        var depth = 0
        var inString = false
        var escaped = false
        var idx = start
        while idx < text.endIndex {
            let ch = text[idx]
            if inString {
                if escaped {
                    escaped = false
                } else if ch == "\\" {
                    escaped = true
                } else if ch == "\"" {
                    inString = false
                }
            } else if ch == "\"" {
                inString = true
            } else if ch == openChar {
                depth += 1
            } else if ch == closeChar {
                depth -= 1
                if depth == 0 {
                    return (text.index(after: idx), true)
                }
            }
            idx = text.index(after: idx)
        }
        return (text.endIndex, false)
    }
}
