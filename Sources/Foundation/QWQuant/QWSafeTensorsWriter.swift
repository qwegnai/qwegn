// QWSafeTensorsWriter.swift — Streaming zero-gap safetensors writer with atomic commit.

import Darwin
import Foundation
import QWCore

public final class QWSafeTensorsWriter {
    public struct TensorSpec: Sendable, Equatable {
        public let name: String
        public let dtype: QWSafeTensorsDType
        public let shape: [Int]

        public init(name: String, dtype: QWSafeTensorsDType, shape: [Int]) {
            self.name = name
            self.dtype = dtype
            self.shape = shape
        }
    }

    public enum WriterError: Error, CustomStringConvertible, Sendable, Equatable {
        case invalidSpec(String)
        case unknownTensor(String)
        case appendOverflow(tensor: String, written: Int64, incoming: Int, expected: Int64)
        case incompleteTensor(tensor: String, written: Int64, expected: Int64)
        case alreadyFinished
        case posixFailed(op: String, path: String, errno: Int32)

        public var description: String {
            switch self {
            case .invalidSpec(let msg):
                return "QWSafeTensorsWriter: invalid spec (\(msg))"
            case .unknownTensor(let name):
                return "QWSafeTensorsWriter: unknown tensor '\(name)'"
            case .appendOverflow(let name, let written, let incoming, let expected):
                return "QWSafeTensorsWriter: append overflow on '\(name)' (\(written)+\(incoming) > \(expected))"
            case .incompleteTensor(let name, let written, let expected):
                return "QWSafeTensorsWriter: incomplete tensor '\(name)' (\(written)/\(expected) bytes)"
            case .alreadyFinished:
                return "QWSafeTensorsWriter: writer already finished"
            case .posixFailed(let op, let path, let err):
                return "QWSafeTensorsWriter: \(op) failed for '\(path)': \(String(cString: strerror(err)))"
            }
        }
    }

    private struct LayoutEntry {
        let spec: TensorSpec
        let dataStart: Int64
        let byteLength: Int64
        var writtenBytes: Int64 = 0
    }

    public let finalURL: URL
    private let tempURL: URL
    private let dataBaseOffset: Int64
    private let orderedNames: [String]
    private var entries: [String: LayoutEntry]
    private var fd: Int32
    private var finished: Bool = false

    public init(
        url: URL,
        tensors: [TensorSpec],
        metadata: [String: String] = [:],
        noCache: Bool = false
    ) throws {
        self.finalURL = url.standardizedFileURL
        let dirURL = self.finalURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)

        var layout: [String: LayoutEntry] = [:]
        var names: [String] = []
        names.reserveCapacity(tensors.count)
        var cursor: Int64 = 0

        for spec in tensors {
            guard !spec.name.isEmpty, spec.name != "__metadata__" else {
                throw WriterError.invalidSpec("illegal tensor name '\(spec.name)'")
            }
            guard layout[spec.name] == nil else {
                throw WriterError.invalidSpec("duplicate tensor '\(spec.name)'")
            }
            guard spec.dtype.bitSize % 8 == 0 else {
                throw WriterError.invalidSpec("sub-byte dtype \(spec.dtype.rawValue) unsupported")
            }
            var elemCount: Int64 = 1
            for dim in spec.shape {
                guard dim >= 0 else {
                    throw WriterError.invalidSpec("negative dim \(dim) in '\(spec.name)'")
                }
                let (next, ov) = elemCount.multipliedReportingOverflow(by: Int64(dim))
                guard !ov else {
                    throw WriterError.invalidSpec("element count overflow in '\(spec.name)'")
                }
                elemCount = next
            }
            let bytesPerElem = Int64(spec.dtype.bitSize / 8)
            let (byteLen, ovBytes) = elemCount.multipliedReportingOverflow(by: bytesPerElem)
            guard !ovBytes else {
                throw WriterError.invalidSpec("byte size overflow in '\(spec.name)'")
            }
            let (nextCursor, ovCursor) = cursor.addingReportingOverflow(byteLen)
            guard !ovCursor else {
                throw WriterError.invalidSpec("total byte offset overflow at '\(spec.name)'")
            }
            layout[spec.name] = LayoutEntry(spec: spec, dataStart: cursor, byteLength: byteLen)
            names.append(spec.name)
            cursor = nextCursor
        }

        var headerObj: [String: Any] = [:]
        if !metadata.isEmpty {
            headerObj["__metadata__"] = metadata
        }
        for name in names {
            guard let e = layout[name] else { continue }
            headerObj[name] = [
                "dtype": e.spec.dtype.rawValue,
                "shape": e.spec.shape,
                "data_offsets": [e.dataStart, e.dataStart + e.byteLength],
            ] as [String: Any]
        }
        let headerJSON = try JSONSerialization.data(
            withJSONObject: headerObj,
            options: [.sortedKeys, .withoutEscapingSlashes]
        )
        var prefix = Data(capacity: 8 + headerJSON.count)
        var hdrLenLE = UInt64(headerJSON.count).littleEndian
        withUnsafeBytes(of: &hdrLenLE) { (raw: UnsafeRawBufferPointer) in
            prefix.append(contentsOf: raw)
        }
        prefix.append(headerJSON)

        let tmpName = ".\(self.finalURL.lastPathComponent).tmp.\(getpid()).\(UUID().uuidString)"
        let tmp = dirURL.appendingPathComponent(tmpName, isDirectory: false)
        let opened = Darwin.open(
            tmp.path,
            O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
            0o644
        )
        guard opened >= 0 else {
            throw WriterError.posixFailed(op: "open", path: tmp.path, errno: errno)
        }
        if noCache {
            _ = Darwin.fcntl(opened, F_NOCACHE, 1)
        }

        self.tempURL = tmp
        self.dataBaseOffset = Int64(prefix.count)
        self.orderedNames = names
        self.entries = layout
        self.fd = opened

        do {
            try prefix.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                guard let base = raw.baseAddress else { return }
                try QWPOSIX.pwriteExact(fd: opened, from: base, count: raw.count, offset: 0)
            }
        } catch {
            Darwin.close(opened)
            Darwin.unlink(tmp.path)
            self.fd = -1
            throw error
        }
    }

    deinit {
        if !finished {
            if fd >= 0 {
                Darwin.close(fd)
                fd = -1
            }
            Darwin.unlink(tempURL.path)
        }
    }

    public func append(tensor name: String, bytes: UnsafeRawBufferPointer) throws {
        guard !finished, fd >= 0 else { throw WriterError.alreadyFinished }
        guard var entry = entries[name] else { throw WriterError.unknownTensor(name) }
        if bytes.isEmpty { return }
        guard let base = bytes.baseAddress else { return }
        let (nextWritten, ov) = entry.writtenBytes.addingReportingOverflow(Int64(bytes.count))
        guard !ov, nextWritten <= entry.byteLength else {
            throw WriterError.appendOverflow(
                tensor: name,
                written: entry.writtenBytes,
                incoming: bytes.count,
                expected: entry.byteLength
            )
        }
        let fileOffset = dataBaseOffset + entry.dataStart + entry.writtenBytes
        try QWPOSIX.pwriteExact(fd: fd, from: base, count: bytes.count, offset: fileOffset)
        entry.writtenBytes = nextWritten
        entries[name] = entry
    }

    public func append<T>(tensor name: String, elements: [T]) throws {
        try elements.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            try append(tensor: name, bytes: raw)
        }
    }

    public func finish() throws {
        guard !finished, fd >= 0 else { throw WriterError.alreadyFinished }
        for name in orderedNames {
            if let entry = entries[name], entry.writtenBytes != entry.byteLength {
                throw WriterError.incompleteTensor(
                    tensor: name,
                    written: entry.writtenBytes,
                    expected: entry.byteLength
                )
            }
        }
        if Darwin.fsync(fd) != 0 {
            throw WriterError.posixFailed(op: "fsync", path: tempURL.path, errno: errno)
        }
        if Darwin.close(fd) != 0 {
            fd = -1
            throw WriterError.posixFailed(op: "close", path: tempURL.path, errno: errno)
        }
        fd = -1
        if Darwin.rename(tempURL.path, finalURL.path) != 0 {
            throw WriterError.posixFailed(op: "rename", path: finalURL.path, errno: errno)
        }
        finished = true
    }
}
