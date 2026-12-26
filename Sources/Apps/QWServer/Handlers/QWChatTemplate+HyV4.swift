// QWChatTemplate+HyV4.swift — Native Swift renderer for Hy4.1-flash (`<｜hy_start:opensource｜>`) chat wire protocol:
// preserves exact HF `apply_chat_template` bytes for reasoning_mode, `<think:opensource>`, and XML tool calls.
import Foundation
import QWToken

extension QWChatTemplate {
    func renderHyV4(messages: [QWJson], options: QWChatTemplateOptions) throws -> String {
        guard !messages.isEmpty else { throw QWChatTemplateError.emptyConversation }
        let suffix = ":opensource"
        let start = "<｜hy_start\(suffix)｜>"
        let middle = "<｜hy_middle\(suffix)｜>"
        let end = "<｜hy_end\(suffix)｜>"
        let reasonMode = "<｜reasoning_mode\(suffix)｜>"
        let thinkOpen = "<think\(suffix)>"
        let thinkClose = "</think\(suffix)>"
        let toolsOpen = "<tool_calls\(suffix)>"
        let toolsClose = "</tool_calls\(suffix)>"
        let callOpen = "<tool_call\(suffix)>"
        let callClose = "</tool_call\(suffix)>"
        let argKeyOpen = "<arg_key\(suffix)>"
        let argKeyClose = "</arg_key\(suffix)>"
        let argValOpen = "<arg_value\(suffix)>"
        let argValClose = "</arg_value\(suffix)>"
        let respOpen = "<tool_response\(suffix)>"
        let respClose = "</tool_response\(suffix)>"

        let effort = Self.resolveHyV4Effort(options)
        let toolList: [QWJson]
        if case .array(let arr) = options.tools, !arr.isEmpty {
            toolList = arr
        } else {
            toolList = []
        }

        var sysBody = ""
        var startIdx = 0
        if messages[0].get("role").hyString == "system" {
            sysBody = Self.hyV4TextContent(messages[0].get("content"))
            startIdx = 1
        }
        if !toolList.isEmpty {
            if !sysBody.isEmpty { sysBody += "\n\n" }
            sysBody += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            sysBody += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            for tool in toolList {
                let fnVal = tool.get("function")
                let payload = fnVal.isUndefined ? tool : fnVal
                sysBody += Self.encodeHyV4JSONValue(payload) + "\n"
            }
            sysBody += "</tools>\n\n"
            sysBody += "For function call returns, you should first print \(toolsOpen)\n"
            sysBody += "For each function call, you should return object like:\n"
            sysBody += "\(callOpen){function-name}\(argKeyOpen){arg-key-1}\(argKeyClose)\(argValOpen){arg-value-1}\(argValClose)"
            sysBody += "\(argKeyOpen){arg-key-2}\(argKeyClose)\(argValOpen){arg-value-2}\(argValClose)...\(callClose)\n"
            sysBody += "At the end of function call returns, you should print \(toolsClose)"
        }

        var out = "\(start)system\(middle)\(sysBody)\(reasonMode)reasoning_effort:\(effort)\(end)"
        for idx in startIdx..<messages.count {
            let msg = messages[idx]
            guard let role = msg.get("role").hyString else {
                throw QWChatTemplateRenderError.invalid("Unknown message role")
            }
            if role == "user" || role == "system" {
                out += "\(start)\(role)\(middle)\(Self.hyV4TextContent(msg.get("content")))\(end)"
            } else if role == "assistant" {
                let content = Self.hyV4TextContent(msg.get("content"))
                let reasoning = msg.get("reasoning_content").hyString ?? msg.get("reasoning").hyString ?? ""
                out += "\(start)assistant\(middle)\(thinkOpen)\(reasoning)\(thinkClose)\(content)"
                if case .array(let calls) = msg.get("tool_calls"), !calls.isEmpty {
                    out += toolsOpen
                    for tc in calls {
                        let fnVal = tc.get("function")
                        let fn = fnVal.isUndefined ? tc : fnVal
                        guard let fnName = fn.get("name").hyString, !fnName.isEmpty else {
                            throw QWChatTemplateRenderError.invalid("tool call function name must be a string")
                        }
                        let argsObj = try Self.resolveCallArgsDict(fn.get("arguments"))
                        out += "\(callOpen)\(fnName)"
                        for (k, v) in argsObj.sorted(by: { $0.key < $1.key }) {
                            let valText = v.hyString ?? Self.encodeHyV4JSONValue(v)
                            out += "\(argKeyOpen)\(k)\(argKeyClose)\(argValOpen)\(valText)\(argValClose)"
                        }
                        out += callClose
                    }
                    out += toolsClose
                }
                out += end
            } else if role == "tool" {
                out += "\(start)tool\(middle)\(respOpen)\(Self.hyV4TextContent(msg.get("content")))\(respClose)\(end)"
            } else {
                throw QWChatTemplateRenderError.invalid("Unsupported role: \(role)")
            }
        }
        if options.addGenerationPrompt {
            out += "\(start)assistant\(middle)\(thinkOpen)"
            if effort == "no_think" {
                out += thinkClose
            }
        }
        return out
    }

    private static func resolveHyV4Effort(_ options: QWChatTemplateOptions) -> String {
        switch options.enableThinking {
        case .bool(false), .int(0): return "no_think"
        case .string(let s) where s.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "false": return "no_think"
        default: break
        }
        switch options.reasoning {
        case .bool(false), .int(0): return "no_think"
        default: break
        }
        if case .string(let s) = options.reasoningEffort {
            switch s.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            case "no_think", "none", "off", "false", "disabled", "disable":
                return "no_think"
            default:
                return "high"
            }
        }
        return "high"
    }

    private static func hyV4TextContent(_ val: QWJson) -> String {
        if case .string(let s) = val { return s }
        if case .array(let arr) = val {
            var parts: [String] = []
            for item in arr {
                let kind = item.get("type").hyString
                if kind == "text" || kind == "input_text" || kind == nil,
                   let txt = item.get("text").hyString {
                    parts.append(txt)
                } else if kind == "image" || kind == "image_url" {
                    parts.append("<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>")
                } else if kind == "video" || kind == "video_url" {
                    parts.append("<｜hy_video▁start:opensource｜><｜hy_video▁pad:opensource｜><｜hy_video▁end:opensource｜>")
                }
            }
            return parts.joined()
        }
        return ""
    }

    private static func encodeHyV4JSONValue(_ json: QWJson) -> String {
        switch json {
        case .string(let s):
            return encodeJSONStringLiteral(s)
        case .int(let i):
            return String(i)
        case .double(let d):
            return String(d)
        case .bool(let b):
            return b ? "true" : "false"
        case .null, .undefined:
            return "null"
        case .array(let arr):
            return "[" + arr.map { encodeHyV4JSONValue($0) }.joined(separator: ", ") + "]"
        case .object(let pairs):
            let body = pairs
                .filter { !$0.1.isUndefined }
                .map { "\(encodeJSONStringLiteral($0.0)): \(encodeHyV4JSONValue($0.1))" }
                .joined(separator: ", ")
            return "{" + body + "}"
        }
    }
}

private extension QWJson {
    var hyString: String? {
        if case .string(let s) = self { return s }
        return nil
    }
}
