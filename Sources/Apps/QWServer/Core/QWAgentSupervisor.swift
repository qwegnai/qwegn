// QWAgentSupervisor.swift — Single-flight lifecycle manager and UDS IPC for qwg-agent.

import Darwin
import Foundation
import QWCore
import Security

enum QWAgentSupervisorError: Error, Sendable, Equatable {
    case disabled, binaryUnavailable(String), startingTimeout, handshakeFailed(String)
}

final class QWAgentSupervisor: @unchecked Sendable {
    static let maxAgentSSEStreams = 8
    private let lock = NSLock(), enabled: Bool, dataDir: URL, socketPath: String
    private let binaryPathOverride: String?, apiKey: String?, logger: QWServerLogger
    private var process: Process?, stdinWriteHandle: FileHandle?, activeToken: String?
    private var bootTask: Task<(socketPath: String, authToken: String), Error>?, activeSSEStreams = 0

    static func makeDefault(enabled: Bool, apiKey: String?, logger: QWServerLogger) -> QWAgentSupervisor? {
        guard enabled, ProcessInfo.processInfo.environment["QWG_DISABLE_AGENT"] != "1" else { return nil }
        return QWAgentSupervisor(enabled: true, apiKey: apiKey, logger: logger)
    }

    init(
        enabled: Bool = true, dataDir: URL? = nil, socketPath: String? = nil,
        binaryPathOverride: String? = nil, apiKey: String? = nil, logger: QWServerLogger = .shared
    ) {
        self.enabled = enabled
        let dir = dataDir ?? QWPaths.rootDirectoryURL.appendingPathComponent("agent", isDirectory: true)
        self.dataDir = dir
        self.socketPath = socketPath ?? dir.appendingPathComponent("agent.sock", isDirectory: false).path
        self.binaryPathOverride = binaryPathOverride; self.apiKey = apiKey; self.logger = logger
    }

    func tryAcquireSSESlot() -> Bool {
        lock.withLock { guard activeSSEStreams < Self.maxAgentSSEStreams else { return false }; activeSSEStreams += 1; return true }
    }

    func releaseSSESlot() { lock.withLock { if activeSSEStreams > 0 { activeSSEStreams -= 1 } } }

    func ensureRunning(enginePort: UInt16) async throws -> (socketPath: String, authToken: String) {
        guard enabled else { throw QWAgentSupervisorError.disabled }
        enum Action { case ready(String, String), join(Task<(socketPath: String, authToken: String), Error>) }
        let action: Action = lock.withLock {
            if let p = process, p.isRunning, let t = activeToken { return .ready(socketPath, t) }
            if let existing = bootTask { return .join(existing) }
            let task = Task { [weak self] () -> (socketPath: String, authToken: String) in
                guard let self else { throw QWAgentSupervisorError.disabled }
                return try await self.startAndAwaitReady(enginePort: enginePort)
            }
            bootTask = task; return .join(task)
        }
        switch action {
        case .ready(let p, let t): return (p, t)
        case .join(let task):
            do { let res = try await task.value; lock.withLock { bootTask = nil }; return res }
            catch { lock.withLock { bootTask = nil }; throw error }
        }
    }

    func hasActiveRun() -> Bool {
        let target = lock.withLock { () -> (String, String)? in
            guard let p = process, p.isRunning, let t = activeToken else { return nil }; return (socketPath, t)
        }
        guard let (sock, tok) = target,
              let body = Self.probeHealthBody(socketPath: sock, authToken: tok, timeoutSeconds: 1.0),
              let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
              let n = obj["active_runs"] as? Int else { return false }
        return n > 0
    }

    func stopSynchronously(timeoutSeconds: Double = 3.0) {
        let (proc, handle) = lock.withLock { () -> (Process?, FileHandle?) in
            let p = process, h = stdinWriteHandle
            process = nil; stdinWriteHandle = nil; activeToken = nil; bootTask?.cancel(); bootTask = nil; return (p, h)
        }
        if let handle { try? handle.close() }
        guard let proc else { return }
        if proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(max(0.1, timeoutSeconds))
            while proc.isRunning && Date() < deadline { usleep(20_000) }
            if proc.isRunning { Darwin.kill(proc.processIdentifier, SIGKILL) }
        }
        proc.waitUntilExit()
    }

    private func startAndAwaitReady(enginePort: UInt16) async throws -> (socketPath: String, authToken: String) {
        guard let binPath = resolveAgentBinaryPath() else { throw QWAgentSupervisorError.binaryUnavailable("qwg-agent binary not found") }
        if !FileManager.default.fileExists(atPath: dataDir.path) {
            try FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        } else { _ = Darwin.chmod(dataDir.path, 0o700) }
        var rawTok = [UInt8](repeating: 0, count: 32)
        guard SecRandomCopyBytes(kSecRandomDefault, 32, &rawTok) == errSecSuccess else { throw QWAgentSupervisorError.handshakeFailed("SecRandomCopyBytes failed") }
        let token = rawTok.map { String(format: "%02x", $0) }.joined()
        let bootstrap: [String: Any] = ["protocol_version": 1, "agent_token": token, "engine_url": "http://127.0.0.1:\(enginePort)", "engine_port": Int(enginePort), "engine_api_key": apiKey ?? ""]
        let jsonBytes = try JSONSerialization.data(withJSONObject: bootstrap) + Data([0x0A])
        let stdinPipe = Pipe(), stderrPipe = Pipe(), proc = Process()
        proc.executableURL = URL(fileURLWithPath: binPath)
        proc.arguments = ["serve", "--socket", socketPath, "--parent-pid", "\(getpid())", "--handshake-stdin", "--data-dir", dataDir.path]
        proc.standardInput = stdinPipe; proc.standardOutput = FileHandle.nullDevice; proc.standardError = stderrPipe
        startStderrReader(stderrPipe.fileHandleForReading)
        try proc.run()
        let writeHandle = stdinPipe.fileHandleForWriting
        try writeHandle.write(contentsOf: jsonBytes)

        let deadline = Date().addingTimeInterval(5.0)
        while Date() < deadline {
            try Task.checkCancellation()
            if !proc.isRunning { try? writeHandle.close(); throw QWAgentSupervisorError.handshakeFailed("qwg-agent exited (\(proc.terminationStatus))") }
            if Self.probeHealthBody(socketPath: socketPath, authToken: token, timeoutSeconds: 0.25) != nil {
                lock.withLock { process = proc; stdinWriteHandle = writeHandle; activeToken = token }
                return (socketPath, token)
            }
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        try? writeHandle.close(); if proc.isRunning { proc.terminate() }
        throw QWAgentSupervisorError.startingTimeout
    }

    private func startStderrReader(_ handle: FileHandle) {
        let log = logger
        DispatchQueue.global(qos: .utility).async {
            var buf = Data()
            while true {
                let chunk = handle.availableData; if chunk.isEmpty { break }; buf.append(chunk)
                while let nl = buf.firstIndex(of: 0x0A) {
                    let line = String(decoding: buf[..<nl].prefix(8192), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                    buf.removeSubrange(...nl); if !line.isEmpty { log.log(.info, "[qwg-agent] \(line)") }
                }
                if buf.count > 8192 { log.log(.info, "[qwg-agent] \(String(decoding: buf.prefix(8192), as: UTF8.self))"); buf.removeAll(keepingCapacity: true) }
            }
            try? handle.close()
        }
    }

    private func resolveAgentBinaryPath() -> String? {
        let fm = FileManager.default
        if let ov = binaryPathOverride?.trimmingCharacters(in: .whitespacesAndNewlines), !ov.isEmpty { return fm.isExecutableFile(atPath: ov) ? ov : nil }
        let arg0 = CommandLine.arguments.first ?? "", resolved0 = Self.canonicalPath(arg0) ?? arg0, argDir = URL(fileURLWithPath: resolved0).deletingLastPathComponent()
        if resolved0.contains(".app/Contents/MacOS/") {
            let bundled = argDir.appendingPathComponent("qwg-agent").path; if fm.isExecutableFile(atPath: bundled) { return bundled }
        }
        if let envBin = ProcessInfo.processInfo.environment["QWG_AGENT_BIN"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !envBin.isEmpty, let canon = Self.canonicalPath(envBin), !canon.hasPrefix("/tmp/"), !canon.hasPrefix("/private/tmp/") {
            var st = stat()
            if stat(canon, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG, st.st_uid == getuid(), (st.st_mode & 0o022) == 0, fm.isExecutableFile(atPath: canon) { return canon }
        }
        let sibling = argDir.appendingPathComponent("qwg-agent").path; return fm.isExecutableFile(atPath: sibling) ? sibling : nil
    }

    private static func canonicalPath(_ raw: String) -> String? {
        guard !raw.isEmpty, let p = Darwin.realpath(raw, nil) else { return nil }; defer { free(p) }; return String(cString: p)
    }

    static func probeHealthBody(socketPath: String, authToken: String, timeoutSeconds: Double) -> Data? {
        guard let fd = connectUnixSocket(socketPath: socketPath, timeoutSeconds: timeoutSeconds) else { return nil }
        defer { Darwin.close(fd) }
        let req = "GET /v1/agent/health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer \(authToken)\r\nConnection: close\r\n\r\n"
        guard writeAll(fd: fd, data: Data(req.utf8)) else { return nil }
        var raw = Data(); while raw.count < 1_048_576, let c = readFromFD(fd: fd, maxBytes: 16_384), !c.isEmpty { raw.append(c) }
        guard let sep = raw.range(of: Data("\r\n\r\n".utf8)) else { return nil }
        let head = String(decoding: raw[..<sep.lowerBound], as: UTF8.self)
        return (head.hasPrefix("HTTP/1.1 200") || head.hasPrefix("HTTP/1.0 200")) ? Data(raw[sep.upperBound...]) : nil
    }

    static func readFromFD(fd: Int32, maxBytes: Int) -> Data? {
        var buf = [UInt8](repeating: 0, count: maxBytes)
        while true {
            let n = Darwin.read(fd, &buf, buf.count)
            if n > 0 { return Data(buf[0..<n]) }; if n == 0 { return Data() }; if errno == EINTR { continue }; return nil
        }
    }

    static func connectUnixSocket(socketPath: String, timeoutSeconds: Double) -> Int32? {
        var addr = sockaddr_un(); addr.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = Array(socketPath.utf8), maxLen = MemoryLayout.size(ofValue: addr.sun_path)
        guard !pathBytes.isEmpty, pathBytes.count < maxLen else { return nil }
        withUnsafeMutablePointer(to: &addr.sun_path) {
            $0.withMemoryRebound(to: UInt8.self, capacity: maxLen) { dst in for i in 0..<pathBytes.count { dst[i] = pathBytes[i] }; dst[pathBytes.count] = 0 }
        }
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0); guard fd >= 0 else { return nil }; _ = Darwin.fcntl(fd, F_SETFD, FD_CLOEXEC)
        var one: Int32 = 1; _ = Darwin.setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
        let flags = Darwin.fcntl(fd, F_GETFL, 0); _ = Darwin.fcntl(fd, F_SETFL, flags | O_NONBLOCK)
        let rc = withUnsafePointer(to: &addr) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) } }
        if rc != 0 {
            var pfd = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0), soErr: Int32 = 0, soLen = socklen_t(MemoryLayout<Int32>.size)
            if errno != EINPROGRESS || Darwin.poll(&pfd, 1, Int32(max(50, timeoutSeconds * 1000))) <= 0 || Darwin.getsockopt(fd, SOL_SOCKET, SO_ERROR, &soErr, &soLen) != 0 || soErr != 0 { Darwin.close(fd); return nil }
        }
        _ = Darwin.fcntl(fd, F_SETFL, flags)
        var tv = timeval(tv_sec: Int(timeoutSeconds), tv_usec: Int32((timeoutSeconds - Double(Int(timeoutSeconds))) * 1_000_000))
        _ = Darwin.setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        _ = Darwin.setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        return fd
    }

    static func writeAll(fd: Int32, data: Data) -> Bool {
        if data.isEmpty { return true }; var sent = 0; let bytes = [UInt8](data)
        while sent < bytes.count {
            let n = bytes.withUnsafeBytes { Darwin.write(fd, $0.baseAddress!.advanced(by: sent), bytes.count - sent) }
            if n <= 0 { if n < 0 && errno == EINTR { continue }; return false }; sent += n
        }
        return true
    }
}
