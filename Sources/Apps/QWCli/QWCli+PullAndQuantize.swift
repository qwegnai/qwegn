// QWCli+PullAndQuantize.swift — Python bootstrap and HuggingFace ranged downloader.

import CryptoKit
import Darwin
import Foundation
import QWCore
import QWKV
import QWQuant

/// Structured snapshot emitted while downloading a model repository from Hugging Face.
public struct QWPullProgressSnapshot: Codable, Sendable, Equatable {
    public let repoId: String
    public let phase: String
    public let downloadedBytes: Int64
    public let totalBytes: Int64
    public let bytesPerSecond: Double
    public let completedFiles: Int
    public let totalFiles: Int
    public let currentFile: String?
    public let destinationPath: String?
    public let errorMessage: String?

    public init(
        repoId: String,
        phase: String,
        downloadedBytes: Int64,
        totalBytes: Int64,
        bytesPerSecond: Double,
        completedFiles: Int,
        totalFiles: Int,
        currentFile: String? = nil,
        destinationPath: String? = nil,
        errorMessage: String? = nil
    ) {
        self.repoId = repoId
        self.phase = phase
        self.downloadedBytes = downloadedBytes
        self.totalBytes = totalBytes
        self.bytesPerSecond = bytesPerSecond
        self.completedFiles = completedFiles
        self.totalFiles = totalFiles
        self.currentFile = currentFile
        self.destinationPath = destinationPath
        self.errorMessage = errorMessage
    }
}

/// Thread-safe cancellation token aborting in-flight HTTP tasks during `pullCheckpoint`.
public final class QWPullCancelToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var cancelHandlers: [@Sendable () -> Void] = []

    public init() {}

    public var isCancelled: Bool {
        lock.withLock { cancelled }
    }

    public func cancel() {
        let handlers: [@Sendable () -> Void] = lock.withLock {
            if cancelled { return [] }
            cancelled = true
            let copy = cancelHandlers
            cancelHandlers.removeAll()
            return copy
        }
        for handler in handlers {
            handler()
        }
    }

    func register(_ handler: @escaping @Sendable () -> Void) {
        let alreadyCancelled = lock.withLock { () -> Bool in
            if cancelled { return true }
            cancelHandlers.append(handler)
            return false
        }
        if alreadyCancelled {
            handler()
        }
    }
}

extension QWCli {
    /// Creates or rebuilds the lazy Python venv in `~/Library/Application Support/Qwegn/venv/`.
    @discardableResult
    public static func ensurePythonEnvironment(
        venvDir: URL = QWPaths.pythonVenvDirectoryURL,
        supportRoot: URL = QWPaths.supportDirectoryURL,
        rebuild: Bool = false,
        skipPipInstall: Bool? = nil,
        onProgress: (String) -> Void = { print($0) }
    ) throws -> URL {
        let fm = FileManager.default
        let py = venvDir.appendingPathComponent("bin/python")
        let pip = venvDir.appendingPathComponent("bin/pip")
        let stamp = venvDir.appendingPathComponent(".requirements.stamp")
        if !rebuild, fm.isExecutableFile(atPath: py.path), fm.fileExists(atPath: stamp.path) {
            return py
        }
        onProgress("Creating Python environment…")
        if rebuild, fm.fileExists(atPath: venvDir.path) {
            try fm.removeItem(at: venvDir)
        }
        try fm.createDirectory(at: venvDir.deletingLastPathComponent(), withIntermediateDirectories: true)
        let bootstrap = try findBootstrapPython(fm: fm)
        try runProcess(executable: bootstrap, arguments: ["-m", "venv", venvDir.path])
        let shouldSkipPip = skipPipInstall ?? (ProcessInfo.processInfo.environment["QWEGN_SKIP_PIP_INSTALL"] == "1")
        if !shouldSkipPip {
            try runProcess(executable: pip.path, arguments: ["install", "-q", "--upgrade", "pip"])
            let reqFile = supportRoot.appendingPathComponent("requirements.txt")
            var installedFromReqs = false
            if fm.fileExists(atPath: reqFile.path),
               let reqText = try? String(contentsOf: reqFile, encoding: .utf8) {
                let torchVer = reqText.split(separator: "\n")
                    .first(where: { $0.hasPrefix("torch==") })
                    .map { String($0.dropFirst("torch==".count)).trimmingCharacters(in: .whitespacesAndNewlines) }
                let torchIdx = ProcessInfo.processInfo.environment["TORCH_INDEX"] ?? "https://download.pytorch.org/whl/cpu"
                do {
                    if let tv = torchVer, !tv.isEmpty {
                        try runProcess(executable: pip.path,
                                       arguments: ["install", "-q", "--index-url", torchIdx, "torch==\(tv)"])
                    }
                    try runProcess(executable: pip.path, arguments: ["install", "-q", "-r", reqFile.path])
                    installedFromReqs = true
                } catch {
                    installedFromReqs = false
                }
            }
            if !installedFromReqs {
                try runProcess(executable: pip.path, arguments: ["install", "-q", "numpy", "safetensors", "torch"])
            }
        }
        try Data("ok\n".utf8).write(to: stamp, options: .atomic)
        return py
    }

    private static func findBootstrapPython(fm: FileManager) throws -> String {
        if let env = ProcessInfo.processInfo.environment["QWEGN_BOOTSTRAP_PYTHON"],
           !env.isEmpty, fm.isExecutableFile(atPath: env) {
            return env
        }
        let names = ["python3.13", "python3.12", "python3.11", "python3"]
        let dirs = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"]
            + (ProcessInfo.processInfo.environment["PATH"] ?? "").split(separator: ":").map(String.init)
        for name in names {
            for dir in dirs where !dir.isEmpty {
                let cand = (dir as NSString).appendingPathComponent(name)
                if fm.isExecutableFile(atPath: cand) { return cand }
            }
        }
        throw NSError(domain: "QWCli.python", code: 1,
                      userInfo: [NSLocalizedDescriptionKey: "Python 3.11+ not found (install python3 or set QWEGN_BOOTSTRAP_PYTHON)"])
    }

    private static func runProcess(executable: String, arguments: [String]) throws {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: executable)
        p.arguments = arguments
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        try p.run()
        let out = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else {
            let msg = String(data: out, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            throw NSError(domain: "QWCli.python", code: Int(p.terminationStatus),
                          userInfo: [NSLocalizedDescriptionKey: "Command failed (\(executable) \(arguments.joined(separator: " "))): \(msg)"])
        }
    }

    /// Splits a file byte range into `parts` chunks (at most 1 chunk per 4 MiB).
    public static func downloadPlan(size: Int, parts: Int) -> [(start: Int, end: Int)] {
        guard size > 0, parts > 0 else { return [] }
        let p = min(parts, max(1, size / (4 << 20)))
        var out: [(Int, Int)] = []
        let step = (size + p - 1) / p
        var s = 0
        while s < size {
            out.append((s, min(size, s + step) - 1))
            s += step
        }
        return out
    }

    /// Returns whether a HuggingFace repository file path is required for local model inference.
    public static func shouldDownloadRepoFile(_ path: String) -> Bool {
        let name = (path as NSString).lastPathComponent
        if name.hasPrefix(".") { return false }
        // The root README is the hub's model card; a native pack's assets/ keeps the upstream
        // README and LICENSE next to the weights, so those are pulled.
        let upper = name.uppercased()
        if upper.hasPrefix("README") || upper.hasPrefix("LICENSE") {
            return path.contains("/")
        }
        let ext = (name as NSString).pathExtension.lowercased()
        let allowedExts: Set<String> = ["json", "safetensors", "qwp", "qlsa", "sha256", "txt", "jinja",
                                        "model", "tiktoken", "bin"]
        return allowedExts.contains(ext)
    }

    /// Resolves `relativePath` strictly inside `baseDir`, rejecting traversal (`..`) or absolute escapes.
    public static func validatedRelativeDestination(baseDir: URL, relativePath: String) throws -> URL {
        let trimmed = relativePath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              !trimmed.hasPrefix("/"),
              !trimmed.hasPrefix("~"),
              !trimmed.contains("\0") else {
            throw NSError(domain: "QWCli.pull", code: 6,
                          userInfo: [NSLocalizedDescriptionKey: "Unsafe checkpoint relative path '\(relativePath)'"])
        }
        let parts = trimmed.split(separator: "/", omittingEmptySubsequences: false)
        guard !parts.isEmpty,
              !parts.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }) else {
            throw NSError(domain: "QWCli.pull", code: 6,
                          userInfo: [NSLocalizedDescriptionKey: "Path traversal component in '\(relativePath)'"])
        }
        let canonicalBase = baseDir.resolvingSymlinksInPath().standardizedFileURL
        let candidate = canonicalBase.appendingPathComponent(trimmed).standardizedFileURL
        let basePrefix = canonicalBase.path.hasSuffix("/") ? canonicalBase.path : canonicalBase.path + "/"
        guard candidate.path.hasPrefix(basePrefix) else {
            throw NSError(domain: "QWCli.pull", code: 6,
                          userInfo: [NSLocalizedDescriptionKey: "Destination escapes target directory: '\(relativePath)'"])
        }
        return candidate
    }

    /// Downloads a checkpoint from the HuggingFace Hub using parallel HTTP Range requests.
    /// Every file gets its own progress row (bar, bytes, rate) that updates while it downloads.
    @discardableResult
    public static func pullCheckpoint(repo: String, folder: URL, parts: Int = 4) throws -> URL {
        try pullCheckpoint(
            repo: repo,
            folder: folder,
            parts: parts,
            hfBaseOverride: nil,
            emitTerminalProgress: true,
            cancelToken: nil,
            onProgress: nil
        )
    }

    /// Downloads a checkpoint with optional Hub endpoint override, silent server mode,
    /// in-flight task cancellation, and throttled structured progress callbacks.
    @discardableResult
    public static func pullCheckpoint(
        repo: String,
        folder: URL,
        parts: Int = 4,
        hfBaseOverride: String? = nil,
        emitTerminalProgress: Bool = true,
        commitSha: String? = nil,
        cancelToken: QWPullCancelToken? = nil,
        onProgress: (@Sendable (QWPullProgressSnapshot) -> Void)? = nil
    ) throws -> URL {
        let trimmed = repo.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.contains("/"), !trimmed.contains("..") else {
            throw NSError(domain: "QWCli.pull", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Invalid HF repo id '\(repo)' (expected org/model)"])
        }
        if cancelToken?.isCancelled == true { throw CancellationError() }

        let repoLeaf = trimmed.split(separator: "/").last.map(String.init) ?? trimmed
        let targetDir = folder.lastPathComponent == repoLeaf
            ? folder
            : folder.appendingPathComponent(repoLeaf, isDirectory: true)
        let fm = FileManager.default
        try fm.createDirectory(at: targetDir, withIntermediateDirectories: true)

        let rawBase = hfBaseOverride
            ?? ProcessInfo.processInfo.environment["HF_ENDPOINT"]
            ?? "https://huggingface.co"
        let hfBase = rawBase.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let token = ProcessInfo.processInfo.environment["HF_TOKEN"]
        guard let treeURL = URL(string: "\(hfBase)/api/models/\(trimmed)/tree/main?recursive=true") else {
            throw NSError(domain: "QWCli.pull", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Invalid tree URL for '\(trimmed)'"])
        }

        onProgress?(QWPullProgressSnapshot(
            repoId: trimmed, phase: "fetching_tree", downloadedBytes: 0, totalBytes: 0,
            bytesPerSecond: 0, completedFiles: 0, totalFiles: 0, currentFile: nil,
            destinationPath: targetDir.path
        ))
        let treeData = try fetchSyncData(url: treeURL, token: token, range: nil, cancelToken: cancelToken)
        if cancelToken?.isCancelled == true { throw CancellationError() }
        var files = try QWPullDiff.parseHFFileTree(treeData)
        guard !files.isEmpty else {
            throw NSError(domain: "QWCli.pull", code: 4,
                          userInfo: [NSLocalizedDescriptionKey: "No model files found in '\(trimmed)'"])
        }

        let diffSummary = QWPullDiff.diff(
            remoteFiles: files,
            localPackPath: targetDir.path,
            maxInlineHashBytes: 8 * 1024 * 1024
        )
        let pathsToDownload = Set(diffSummary.changedFiles.map(\.path))
        let totalBytes = files.reduce(Int64(0)) { $0 + $1.size }
        let totalFileCount = files.count
        if emitTerminalProgress {
            print(String(format: "pulling %@ -> %@ (%d files, %.2f GiB)",
                         trimmed, targetDir.path, totalFileCount, Double(totalBytes) / 1_073_741_824.0))
        }

        let progress = emitTerminalProgress
            ? PullProgress(files: files.map { PullProgress.Row(path: $0.path, total: Int($0.size)) }, color: .auto())
            : nil
        progress?.start()
        defer { progress?.finish() }

        var completedBytes: Int64 = 0
        let startedAt = Date()
        let throttleLock = NSLock()
        nonisolated(unsafe) var lastEmitAt = Date.distantPast
        let emitSnapshot: @Sendable (String, Int64, Int, String?, Bool) -> Void = { phase, downloaded, completedCount, file, force in
            guard let onProgress else { return }
            let now = Date()
            let shouldEmit = throttleLock.withLock { () -> Bool in
                if force || now.timeIntervalSince(lastEmitAt) >= 0.1 {
                    lastEmitAt = now
                    return true
                }
                return false
            }
            guard shouldEmit else { return }
            let elapsed = max(0.05, now.timeIntervalSince(startedAt))
            onProgress(QWPullProgressSnapshot(
                repoId: trimmed,
                phase: phase,
                downloadedBytes: min(totalBytes > 0 ? totalBytes : downloaded, downloaded),
                totalBytes: totalBytes,
                bytesPerSecond: Double(downloaded) / elapsed,
                completedFiles: completedCount,
                totalFiles: totalFileCount,
                currentFile: file,
                destinationPath: targetDir.path
            ))
        }

        emitSnapshot("downloading", 0, 0, files.first?.path, true)

        for (index, file) in files.enumerated() {
            if cancelToken?.isCancelled == true { throw CancellationError() }
            let dstURL = try validatedRelativeDestination(baseDir: targetDir, relativePath: file.path)
            try fm.createDirectory(at: dstURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            if !pathsToDownload.contains(file.path) {
                progress?.markCached(index)
                completedBytes += file.size
                emitSnapshot("downloading", completedBytes, index + 1, file.path, true)
                continue
            }
            let encodedPath = file.path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? file.path
            guard let fileURL = URL(string: "\(hfBase)/\(trimmed)/resolve/main/\(encodedPath)") else {
                throw NSError(domain: "QWCli.pull", code: 5,
                              userInfo: [NSLocalizedDescriptionKey: "Invalid file URL for '\(file.path)'"])
            }
            let baseBytes = completedBytes
            try downloadFileRanged(
                url: fileURL,
                dstURL: dstURL,
                size: Int(file.size),
                parts: max(1, parts),
                token: token,
                expectedSHA256: file.lfsOid,
                cancelToken: cancelToken
            ) { received in
                progress?.update(index, received: received)
                emitSnapshot("downloading", baseBytes + Int64(received), index, file.path, false)
            }
            if cancelToken?.isCancelled == true { throw CancellationError() }
            progress?.markDone(index)
            let actualSize: Int64
            if file.size > 0 {
                actualSize = file.size
            } else if let attrs = try? fm.attributesOfItem(atPath: dstURL.path),
                      let n = attrs[.size] as? NSNumber {
                actualSize = n.int64Value
            } else {
                actualSize = 0
            }
            if file.size == 0 && actualSize > 0 {
                files[index] = QWPullFileFingerprint(
                    path: file.path,
                    size: actualSize,
                    gitOid: file.gitOid,
                    lfsOid: file.lfsOid
                )
            }
            completedBytes += actualSize
            emitSnapshot("downloading", completedBytes, index + 1, file.path, true)
        }

        let stFiles = files.map(\.path).filter { $0.hasSuffix(".safetensors") }
        let modelST = targetDir.appendingPathComponent("model.safetensors")
        let indexST = targetDir.appendingPathComponent("model.safetensors.index.json")
        if stFiles.count == 1, stFiles[0] != "model.safetensors",
           !fm.fileExists(atPath: modelST.path), !fm.fileExists(atPath: indexST.path) {
            try? fm.createSymbolicLink(atPath: modelST.path, withDestinationPath: stFiles[0])
        }
        writePullReceipt(repoId: trimmed, commitSha: commitSha, files: files, to: targetDir)
        emitSnapshot("completed", totalBytes > 0 ? totalBytes : completedBytes, files.count, nil, true)
        return targetDir
    }

    private static func writePullReceipt(repoId: String, commitSha: String? = nil, files: [QWPullFileFingerprint], to targetDir: URL) {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime]
        let fileMap = Dictionary(files.map { ($0.path, $0) }, uniquingKeysWith: { _, latest in latest })
        let receipt = QWPullReceipt(
            repoId: repoId,
            commitSha: commitSha,
            pulledAt: formatter.string(from: Date()),
            files: fileMap
        )
        QWPullReceipt.save(receipt, to: targetDir)
    }

    private final class PullBox<T>: @unchecked Sendable {
        let lock = NSLock()
        var value: T
        init(_ value: T) { self.value = value }
    }

    private static func isLoopbackHost(_ host: String) -> Bool {
        let h = host.lowercased()
        return h == "127.0.0.1" || h == "localhost" || h == "::1" || h == "[::1]"
    }

    private static func sanitizeRedirectRequest(
        _ request: URLRequest,
        originalURL: URL?
    ) -> URLRequest? {
        guard let targetURL = request.url,
              let scheme = targetURL.scheme?.lowercased(),
              let host = targetURL.host?.lowercased() else {
            return nil
        }
        let origHost = originalURL?.host?.lowercased()
        let allowed: Bool
        if isLoopbackHost(host) {
            allowed = (origHost.map(isLoopbackHost) ?? false) && (scheme == "http" || scheme == "https")
        } else {
            let isHFHost = host == "huggingface.co" || host == "hf.co"
                || host.hasSuffix(".huggingface.co") || host.hasSuffix(".hf.co")
            allowed = scheme == "https" && (isHFHost || (origHost != nil && host == origHost))
        }
        guard allowed else { return nil }
        var sanitized = request
        if origHost != host {
            sanitized.setValue(nil, forHTTPHeaderField: "Authorization")
        }
        return sanitized
    }

    private final class SyncRedirectDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping (URLRequest?) -> Void
        ) {
            completionHandler(sanitizeRedirectRequest(request, originalURL: task.originalRequest?.url))
        }
    }

    private static func fetchSyncData(
        url: URL,
        token: String?,
        range: (start: Int, end: Int)?,
        cancelToken: QWPullCancelToken? = nil
    ) throws -> Data {
        if cancelToken?.isCancelled == true { throw CancellationError() }
        var req = URLRequest(url: url)
        if let token, !token.isEmpty {
            req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        }
        if let range {
            req.setValue("bytes=\(range.start)-\(range.end)", forHTTPHeaderField: "Range")
        }
        let sem = DispatchSemaphore(value: 0)
        let box = PullBox<Result<Data, Error>>(.failure(NSError(domain: "QWCli.pull", code: -1)))
        let delegate = SyncRedirectDelegate()
        let cfg = URLSessionConfiguration.ephemeral
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        let task = session.dataTask(with: req) { data, resp, err in
            defer { sem.signal() }
            if let err {
                let finalErr: Error = (err as NSError).code == NSURLErrorCancelled ? CancellationError() : err
                box.lock.withLock { box.value = .failure(finalErr) }
                return
            }
            if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                let msg = "HTTP \(http.statusCode) for \(url.absoluteString)"
                box.lock.withLock {
                    box.value = .failure(NSError(domain: "QWCli.pull", code: http.statusCode,
                                                 userInfo: [NSLocalizedDescriptionKey: msg]))
                }
                return
            }
            box.lock.withLock { box.value = .success(data ?? Data()) }
        }
        cancelToken?.register { task.cancel() }
        task.resume()
        sem.wait()
        if cancelToken?.isCancelled == true { throw CancellationError() }
        return try box.lock.withLock { box.value }.get()
    }

    /// Streams one ranged chunk per request into a shared `.part` file, reporting every received
    /// block, so a file's progress moves while its bytes arrive rather than when a chunk completes.
    private final class RangedFileDownload: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        private struct Task { let start: Int; let expected: Int; var received: Int; let sessionTask: URLSessionDataTask }
        private let lock = NSLock()
        private let fd: Int32
        private let requirePartialContent: Bool
        private var tasks: [Int: Task] = [:]
        private var totalReceived = 0
        private var firstError: Error?
        private var cancelled = false
        private let group = DispatchGroup()
        private let progress: (Int) -> Void

        init(fd: Int32, requirePartialContent: Bool, progress: @escaping (Int) -> Void) {
            self.fd = fd
            self.requirePartialContent = requirePartialContent
            self.progress = progress
        }

        func add(_ task: URLSessionDataTask, start: Int, expected: Int) {
            lock.withLock {
                tasks[task.taskIdentifier] = Task(start: start, expected: expected, received: 0, sessionTask: task)
            }
            group.enter()
        }

        func cancelAll() {
            let activeTasks: [URLSessionDataTask] = lock.withLock {
                cancelled = true
                if firstError == nil { firstError = CancellationError() }
                return tasks.values.map(\.sessionTask)
            }
            for t in activeTasks { t.cancel() }
        }

        /// Blocks until every chunk finished, then reports the first failure, if any.
        func wait() throws {
            group.wait()
            if let err = lock.withLock({ firstError }) { throw err }
        }

        private func fail(_ error: Error) {
            if firstError == nil { firstError = error }
        }

        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping (URLRequest?) -> Void
        ) {
            completionHandler(sanitizeRedirectRequest(request, originalURL: task.originalRequest?.url))
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask,
                        didReceive response: URLResponse, completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
            if lock.withLock({ cancelled }) {
                completionHandler(.cancel)
                return
            }
            if let http = response as? HTTPURLResponse {
                let statusOK = requirePartialContent
                    ? (http.statusCode == 206)
                    : (200...299).contains(http.statusCode)
                if !statusOK {
                    lock.withLock {
                        fail(NSError(
                            domain: "QWCli.pull",
                            code: http.statusCode,
                            userInfo: [NSLocalizedDescriptionKey:
                                "HTTP \(http.statusCode) for \(response.url?.path ?? "file")"
                                    + (requirePartialContent ? " (expected 206 Partial Content)" : "")]
                        ))
                    }
                    completionHandler(.cancel)
                    return
                }
            }
            completionHandler(.allow)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
            lock.withLock {
                guard !cancelled, var t = tasks[dataTask.taskIdentifier] else { return }
                let room = t.expected - t.received
                let n = min(room, data.count)
                guard n > 0 else { return }
                do {
                    let slice = (n == data.count) ? data : data.prefix(n)
                    let baseOffset = t.start + t.received
                    try slice.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                        guard let base = raw.baseAddress else { return }
                        var written = 0
                        while written < n {
                            let rc = Darwin.pwrite(fd, base.advanced(by: written), n - written, off_t(baseOffset + written))
                            if rc > 0 {
                                written += rc
                            } else if rc < 0 && errno == EINTR {
                                continue
                            } else {
                                throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
                            }
                        }
                    }
                } catch {
                    fail(error)
                    dataTask.cancel()
                    return
                }
                t.received += n
                tasks[dataTask.taskIdentifier] = t
                totalReceived += n
                progress(totalReceived)
            }
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            lock.withLock {
                if cancelled {
                    fail(CancellationError())
                } else if let error {
                    fail((error as NSError).code == NSURLErrorCancelled ? CancellationError() : error)
                } else if let t = tasks[task.taskIdentifier], t.received != t.expected {
                    fail(NSError(domain: "QWCli.pull", code: 6,
                                 userInfo: [NSLocalizedDescriptionKey:
                                    "short read at offset \(t.start): \(t.received) of \(t.expected) bytes"]))
                }
            }
            group.leave()
        }
    }

    /// Computes lowercase hex SHA-256 of a local file using streaming POSIX reads.
    public static func streamingFileSHA256Hex(at url: URL) throws -> String {
        let fd = Darwin.open(url.path, O_RDONLY)
        if fd < 0 {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        defer { _ = Darwin.close(fd) }
        var hasher = SHA256()
        let chunkSize = 4 * 1024 * 1024
        var buf = [UInt8](repeating: 0, count: chunkSize)
        while true {
            let n = buf.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) -> Int in
                guard let base = raw.baseAddress else { return 0 }
                return Darwin.read(fd, base, chunkSize)
            }
            if n > 0 {
                buf.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    if let base = raw.baseAddress {
                        hasher.update(bufferPointer: UnsafeRawBufferPointer(start: base, count: n))
                    }
                }
            } else if n == 0 {
                break
            } else if errno == EINTR {
                continue
            } else {
                throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
            }
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    static func uniqueStagingURL(for dstURL: URL) -> URL {
        let pid = ProcessInfo.processInfo.processIdentifier
        let token = UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(8)
        return dstURL.deletingLastPathComponent()
            .appendingPathComponent(".\(dstURL.lastPathComponent).\(pid).\(token).part")
    }

    static func verifyOptionalSHA256(at fileURL: URL, expectedSHA256: String?, displayName: String) throws {
        guard let raw = expectedSHA256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              raw.count == 64,
              raw.allSatisfy({ $0.isHexDigit }) else {
            return
        }
        let actual = try streamingFileSHA256Hex(at: fileURL)
        guard actual == raw else {
            throw NSError(
                domain: "QWCli.pull",
                code: 7,
                userInfo: [NSLocalizedDescriptionKey:
                    "SHA-256 mismatch for \(displayName): expected \(raw), got \(actual)"]
            )
        }
    }

    /// Downloads one file as parallel ranges into `dstURL`. `progress` receives the running
    /// byte total of this file as data arrives.
    private static func downloadFileRanged(
        url: URL,
        dstURL: URL,
        size: Int,
        parts: Int,
        token: String?,
        expectedSHA256: String? = nil,
        cancelToken: QWPullCancelToken? = nil,
        progress: @escaping (Int) -> Void
    ) throws {
        if cancelToken?.isCancelled == true { throw CancellationError() }
        let plan = downloadPlan(size: size, parts: parts)
        let fm = FileManager.default
        let tmpURL = uniqueStagingURL(for: dstURL)
        if plan.count <= 1 {
            let data = try fetchSyncData(url: url, token: token, range: nil, cancelToken: cancelToken)
            try data.write(to: tmpURL, options: .atomic)
            do {
                try verifyOptionalSHA256(at: tmpURL, expectedSHA256: expectedSHA256, displayName: dstURL.lastPathComponent)
            } catch {
                try? fm.removeItem(at: tmpURL)
                throw error
            }
            if fm.fileExists(atPath: dstURL.path) {
                try fm.removeItem(at: dstURL)
            }
            try fm.moveItem(at: tmpURL, to: dstURL)
            progress(data.count)
            return
        }
        var fd = Darwin.open(tmpURL.path, O_RDWR | O_CREAT | O_TRUNC, 0o644)
        if fd < 0 {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        defer {
            if fd >= 0 {
                _ = Darwin.close(fd)
            }
        }
        if Darwin.ftruncate(fd, off_t(size)) != 0 {
            try? fm.removeItem(at: tmpURL)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        let job = RangedFileDownload(fd: fd, requirePartialContent: true, progress: progress)
        let cfg = URLSessionConfiguration.ephemeral
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        let session = URLSession(configuration: cfg, delegate: job, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        cancelToken?.register { job.cancelAll() }
        for chunk in plan {
            var req = URLRequest(url: url)
            if let token, !token.isEmpty {
                req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            }
            req.setValue("bytes=\(chunk.start)-\(chunk.end)", forHTTPHeaderField: "Range")
            let task = session.dataTask(with: req)
            job.add(task, start: chunk.start, expected: chunk.end - chunk.start + 1)
            task.resume()
        }
        do {
            try job.wait()
        } catch {
            try? fm.removeItem(at: tmpURL)
            throw error
        }
        _ = Darwin.close(fd)
        fd = -1
        if cancelToken?.isCancelled == true {
            try? fm.removeItem(at: tmpURL)
            throw CancellationError()
        }
        do {
            try verifyOptionalSHA256(at: tmpURL, expectedSHA256: expectedSHA256, displayName: dstURL.lastPathComponent)
        } catch {
            try? fm.removeItem(at: tmpURL)
            throw error
        }
        if fm.fileExists(atPath: dstURL.path) {
            try fm.removeItem(at: dstURL)
        }
        try fm.moveItem(at: tmpURL, to: dstURL)
    }

}
