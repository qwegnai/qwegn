// QWToolCallParser+Channel.swift — Channel-header stream parser for <|start|>/<|message|>/<|eom|>/<|eot|>.
import Foundation
import QWToken

extension QWToolCallParser {
    static let channelStart = "<|start|>"
    static let channelMessage = "<|message|>"
    static let channelEom = "<|eom|>"
    static let channelEot = "<|eot|>"

    static let channelAllMarkers: [String] = [
        channelStart,
        channelMessage,
        channelEom,
        channelEot,
    ]
}

extension QWChatStreamParser {
    enum ChannelProtocolState {
        case awaitingHeader
        case thinking
        case suppressed
        case text
        case tool
        case toolBody(envelope: QWToolCallEnvelope)
    }

    static func shouldHoldLeadingChannelPrefix(_ text: String) -> Bool {
        let trimmed = text.drop(while: { $0 == " " || $0 == "\t" })
        guard !trimmed.isEmpty else { return false }
        let targets = ["to=", QWToolCallParser.channelStart]
        return targets.contains { $0.count > trimmed.count && $0.hasPrefix(trimmed) }
    }

    static func matchesLeadingChannelHeader(_ text: String) -> Bool {
        let trimmed = text.drop(while: { $0 == " " || $0 == "\t" })
        return trimmed.hasPrefix("to=") || trimmed.hasPrefix(QWToolCallParser.channelStart)
    }

    private func routeChannelHeader(_ header: Substring) -> ChannelProtocolState {
        let recipient: String
        if let toRange = header.range(of: "to=") {
            recipient = String(header[toRange.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            recipient = ""
        }
        switch recipient {
        case "self":
            return allowReasoningTags ? .thinking : .suppressed
        case "user", "commentary", "":
            return .text
        default:
            return .tool
        }
    }

    private func stripLeadingChannelDelimiters() {
        let prefixes = [QWToolCallParser.channelEom, QWToolCallParser.channelEot, QWToolCallParser.channelStart]
        while true {
            let trimmed = buffer.drop(while: { $0.isWhitespace })
            if trimmed.count != buffer.count {
                buffer = String(trimmed)
            }
            if let p = prefixes.first(where: { buffer.hasPrefix($0) }) {
                buffer.removeFirst(p.count)
                continue
            }
            break
        }
    }

    func drainChannel(final: Bool, out: inout [Delta]) -> Bool {
        let stopMarkers = [
            QWToolCallParser.channelEom,
            QWToolCallParser.channelEot,
            QWToolCallParser.channelStart,
        ]
        while true {
            switch channelState {
            case .awaitingHeader:
                stripLeadingChannelDelimiters()
                if let msgRange = buffer.range(of: QWToolCallParser.channelMessage) {
                    let header = buffer[..<msgRange.lowerBound]
                    channelState = routeChannelHeader(header)
                    buffer.removeSubrange(..<msgRange.upperBound)
                    continue
                }
                if final {
                    var rem = buffer
                    for tag in QWToolCallParser.channelAllMarkers {
                        rem = rem.replacingOccurrences(of: tag, with: "")
                    }
                    let trimmed = rem.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !trimmed.isEmpty && !trimmed.hasPrefix("to=") && !trimmed.hasPrefix("assistant") {
                        emitSubstring(rem[...], as: .content, into: &out)
                    }
                    buffer = ""
                } else if buffer.count > 128
                            && !buffer.contains("to=")
                            && !buffer.contains(QWToolCallParser.channelStart) {
                    channelState = .text
                    continue
                }
                return true

            case .thinking, .suppressed:
                let shouldEmit: Bool = if case .thinking = channelState { true } else { false }
                if let match = Self.earliestTagMatch(in: buffer, tags: stopMarkers) {
                    if shouldEmit && match.range.lowerBound > buffer.startIndex {
                        emitSubstring(buffer[..<match.range.lowerBound], as: .reasoning, into: &out)
                    }
                    buffer.removeSubrange(..<match.range.upperBound)
                    channelState = .awaitingHeader
                    continue
                }
                let hold = final ? 0 : heldMarkerSuffixCount(buffer, tags: stopMarkers)
                let cut = buffer.index(buffer.endIndex, offsetBy: -hold)
                if shouldEmit {
                    emitSubstring(buffer[..<cut], as: .reasoning, into: &out)
                }
                buffer = String(buffer[cut...])
                return true

            case .text:
                let chMatch = Self.earliestTagMatch(in: buffer, tags: stopMarkers)
                let toolMatch = allowToolCalls ? Self.earliestTagMatch(in: buffer, tags: toolOpenTags) : nil
                if let toolMatch, chMatch.map({ toolMatch.range.lowerBound < $0.range.lowerBound }) ?? true {
                    if toolMatch.range.lowerBound > buffer.startIndex {
                        emitSubstring(buffer[..<toolMatch.range.lowerBound], as: .content, into: &out)
                    }
                    buffer.removeSubrange(..<toolMatch.range.lowerBound)
                    if let env = toolEnvelopes.first(where: { $0.openTag == toolMatch.tag }) {
                        channelState = .toolBody(envelope: env)
                    } else {
                        channelState = .tool
                    }
                    continue
                }
                if let chMatch {
                    if chMatch.range.lowerBound > buffer.startIndex {
                        emitSubstring(buffer[..<chMatch.range.lowerBound], as: .content, into: &out)
                    }
                    buffer.removeSubrange(..<chMatch.range.upperBound)
                    channelState = .awaitingHeader
                    continue
                }
                let activeTags = allowToolCalls ? (stopMarkers + toolOpenTags) : stopMarkers
                let hold = final ? 0 : heldMarkerSuffixCount(buffer, tags: activeTags)
                let cut = buffer.index(buffer.endIndex, offsetBy: -hold)
                emitSubstring(buffer[..<cut], as: .content, into: &out)
                buffer = String(buffer[cut...])
                return true

            case .tool:
                if let match = Self.earliestTagMatch(in: buffer, tags: stopMarkers) {
                    if allowToolCalls {
                        appendToolText(String(buffer[..<match.range.lowerBound]))
                    }
                    buffer.removeSubrange(..<match.range.upperBound)
                    channelState = .awaitingHeader
                    continue
                }
                if final {
                    if allowToolCalls && !buffer.isEmpty {
                        appendToolText(buffer)
                    }
                    buffer = ""
                }
                return true

            case .toolBody(let env):
                if !env.closeTag.isEmpty, buffer.hasPrefix(env.openTag) {
                    let afterOpen = buffer.dropFirst(env.openTag.count)
                    if let close = QWToolCallParser.matchingToolCallClose(in: afterOpen, envelope: env) {
                        let inner = afterOpen[..<close.lowerBound]
                        let balanced = QWToolCallParser.isBalancedToolPayload(inner)
                        let unclosed = QWToolCallParser.hasUnclosedLiteralContainer(inner)
                        if balanced || (!unclosed && final) {
                            if allowToolCalls {
                                appendToolText(String(buffer[..<close.upperBound]))
                            }
                            buffer = String(afterOpen[close.upperBound...])
                            channelState = .text
                            continue
                        }
                    }
                }
                if let match = Self.earliestTagMatch(in: buffer, tags: stopMarkers) {
                    if allowToolCalls {
                        appendToolText(String(buffer[..<match.range.lowerBound]))
                    }
                    buffer.removeSubrange(..<match.range.upperBound)
                    channelState = .awaitingHeader
                    continue
                }
                if final {
                    if allowToolCalls && !buffer.isEmpty {
                        appendToolText(buffer)
                    }
                    buffer = ""
                }
                return true
            }
        }
    }
}
