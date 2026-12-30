// dump_nax_archive.swift — Serialize NAX compute pipelines into an MTLBinaryArchive.
// Standalone dev helper (Foundation + Metal only; zero Package.swift dependencies).
import Foundation
import Metal

func die(_ msg: String) -> Never {
    FileHandle.standardError.write(Data("dump_nax_archive: \(msg)\n".utf8))
    exit(2)
}

let args = CommandLine.arguments
guard args.count >= 4 else {
    die("usage: dump_nax_archive.swift <kernel.metallib> <nax_kernels.json> <out.mtlarc> [filter]")
}
let libURL = URL(fileURLWithPath: args[1])
let jsonURL = URL(fileURLWithPath: args[2])
let outURL = URL(fileURLWithPath: args[3])
let filter = args.count >= 5 ? args[4] : ""

guard let device = MTLCreateSystemDefaultDevice() else { die("no Metal device") }
guard device.supportsFamily(.apple10) else { die("requires Apple10+ bare-metal NAX GPU") }

let rawNames: [String]
do {
    let data = try Data(contentsOf: jsonURL)
    rawNames = try JSONDecoder().decode([String].self, from: data)
} catch {
    die("failed reading kernel list: \(error)")
}
let names = filter.isEmpty ? rawNames : rawNames.filter { $0.contains(filter) }

let library: any MTLLibrary
do {
    library = try device.makeLibrary(URL: libURL)
} catch {
    die("failed loading metallib: \(error)")
}

func makeDefaultConstants(for fn: any MTLFunction, kvModeOverride: UInt32? = nil) -> MTLFunctionConstantValues {
    let vals = MTLFunctionConstantValues()
    for (name, fc) in fn.functionConstantsDictionary {
        switch fc.type {
        case .bool:
            var v = false
            vals.setConstantValue(&v, type: .bool, index: fc.index)
        case .float:
            var v: Float = 0.0
            vals.setConstantValue(&v, type: .float, index: fc.index)
        case .uint:
            var v: UInt32 = name.contains("ROW_BUCKET") ? 0
                : (name.contains("KV_MODE") ? (kvModeOverride ?? 2)
                    : ((name.contains("HEAD_DIM") || name.contains("KV_ROW")) ? 128 : (name.contains("BITS") ? 4 : 1)))
            vals.setConstantValue(&v, type: .uint, index: fc.index)
        case .int:
            var v: Int32 = 0
            vals.setConstantValue(&v, type: .int, index: fc.index)
        default:
            break
        }
    }
    return vals
}

let archDesc = MTLBinaryArchiveDescriptor()
let archive: any MTLBinaryArchive
do {
    archive = try device.makeBinaryArchive(descriptor: archDesc)
} catch {
    die("failed creating binary archive: \(error)")
}

var added = 0
var skipped = 0
for name in names {
    guard let baseFn = library.makeFunction(name: name) else { skipped += 1; continue }
    let hasKVMode = baseFn.functionConstantsDictionary.keys.contains { $0.contains("KV_MODE") }
    let kvModes: [UInt32?] = hasKVMode ? [0, 1, 2] : [nil]
    for kv in kvModes {
        let fn: any MTLFunction
        if baseFn.functionConstantsDictionary.isEmpty {
            fn = baseFn
        } else {
            do {
                let fnDesc = MTLFunctionDescriptor()
                fnDesc.name = name
                fnDesc.constantValues = makeDefaultConstants(for: baseFn, kvModeOverride: kv)
                if let kv { fnDesc.specializedName = "\(name)__kv\(kv)" }
                fn = try library.makeFunction(descriptor: fnDesc)
            } catch {
                skipped += 1
                continue
            }
        }
        let desc = MTLComputePipelineDescriptor()
        desc.computeFunction = fn
        do {
            try archive.addComputePipelineFunctions(descriptor: desc)
            added += 1
        } catch {
            skipped += 1
        }
    }
}

do {
    try archive.serialize(to: outURL)
} catch {
    die("failed serializing archive: \(error)")
}
print("serialized \(added) NAX pipelines (\(skipped) skipped) -> \(outURL.path)")
