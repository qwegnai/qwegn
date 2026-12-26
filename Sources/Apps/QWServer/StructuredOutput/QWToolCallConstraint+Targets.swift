// QWToolCallConstraint+Targets.swift — Envelope-scoped header and parameter target builders
// for QWToolCallConstraint.
import Foundation
import QWCore

extension QWToolCallConstraint {
    struct TargetBundle {
        let isStrictXMLOrHyV4: Bool
        let headerTargets: [[UInt8]]
        let toolTargets: [[UInt8]]
        let xmlInvokeTargets: [[UInt8]]
        let jsonToolTargets: [[UInt8]]
        let parameterTargetsByTool: [String: [[UInt8]]]
        let gcmlParameterTargetsByTool: [String: [[UInt8]]]
        let argKeyTargetsByTool: [String: [[UInt8]]]
        let zeroArgTools: Set<String>
    }

    static func buildTargets(
        names: [String],
        paramsByTool: [String: [[UInt8]]],
        gcmlParamsByTool: [String: [[UInt8]]],
        argKeysByTool: [String: [[UInt8]]],
        zeroArg: Set<String>,
        closeTags: [String]
    ) -> TargetBundle {
        let isHyV4Envelope = closeTags.contains("</tool_calls:opensource>")
        let isGCMLEnvelope = closeTags.contains("</｜GCML｜tool_calls>")
        let isDSMLEnvelope = closeTags.contains("</｜DSML｜function_calls>") || closeTags.contains("</｜DSML｜ calls>")
        let isATEMEnvelope = closeTags.contains("</atem:function_calls>")
        let isStrictXMLOrHyV4 = isHyV4Envelope || isGCMLEnvelope || isDSMLEnvelope || isATEMEnvelope

        var scopedArgKeys: [String: [[UInt8]]] = [:]
        for (tool, list) in argKeysByTool {
            if isHyV4Envelope {
                scopedArgKeys[tool] = list.filter { String(bytes: $0, encoding: .utf8)?.hasSuffix("</arg_key:opensource>") == true }
            } else {
                scopedArgKeys[tool] = list.filter { String(bytes: $0, encoding: .utf8)?.hasSuffix("</arg_key>") == true }
            }
        }

        var hdr: [[UInt8]] = []
        if isHyV4Envelope {
            hdr.append(Array("<tool_call:opensource>".utf8))
        }
        for name in names {
            if isHyV4Envelope {
                if !zeroArg.contains(name) {
                    hdr.append(Array((name + "<arg_key:opensource>").utf8))
                    hdr.append(Array((name + "\n<arg_key:opensource>").utf8))
                }
                hdr.append(Array((name + "</tool_call:opensource>").utf8))
                hdr.append(Array((name + "\n</tool_call:opensource>").utf8))
            } else if isGCMLEnvelope {
                hdr.append(Array((gcmlInvokePrefix + name + "\">").utf8))
            } else if isDSMLEnvelope {
                hdr.append(Array((dsmlInvokePrefix + name + "\">").utf8))
            } else if isATEMEnvelope {
                hdr.append(Array((atemInvokePrefix + name + "\">").utf8))
                if zeroArg.contains(name) {
                    hdr.append(Array((atemInvokePrefix + name + "\"/>").utf8))
                }
            } else {
                hdr.append(Array(("<function=" + name + ">").utf8))
                hdr.append(Array(("<invoke name=\"" + name + "\">").utf8))
                hdr.append(Array((gcmlInvokePrefix + name + "\">").utf8))
                hdr.append(Array((dsmlInvokePrefix + name + "\">").utf8))
                hdr.append(Array((atemInvokePrefix + name + "\">").utf8))
                if !zeroArg.contains(name) {
                    hdr.append(Array((name + "<arg_key>").utf8))
                    hdr.append(Array((name + "\n<arg_key>").utf8))
                }
                for closeTag in closeTags {
                    hdr.append(Array((name + closeTag).utf8))
                    hdr.append(Array((name + "\n" + closeTag).utf8))
                }
            }
        }
        return TargetBundle(
            isStrictXMLOrHyV4: isStrictXMLOrHyV4,
            headerTargets: hdr,
            toolTargets: names.map { Array(("=" + $0 + ">").utf8) },
            xmlInvokeTargets: names.map { Array((" name=\"" + $0 + "\">").utf8) },
            jsonToolTargets: names.map { Array(($0 + "\"").utf8) },
            parameterTargetsByTool: paramsByTool,
            gcmlParameterTargetsByTool: gcmlParamsByTool,
            argKeyTargetsByTool: scopedArgKeys,
            zeroArgTools: zeroArg
        )
    }
}
