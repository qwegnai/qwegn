// QWSSESession.swift — Unified SSE and NDJSON streaming session managing
// deferred 200 headers, keepalive timers, passive EOF cancellation, and framing.

import Foundation
import Network
import QWCore

/// Thread-safe gate that stops SSE keepalive comments once the first token arrives.
public final class QWStreamKeepaliveGate: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false

    public init() {}

    public func stop() {
        lock.withLock { stopped = true }
    }

    @discardableResult
    public func stopIfRunning() -> Bool {
        lock.withLock {
            if stopped { return false }
            stopped = true
            return true
        }
    }

    public func isStopped() -> Bool {
        lock.withLock { stopped }
    }

    @discardableResult
    public func runIfActive(_ body: () -> Bool) -> Bool {
        lock.withLock {
            guard !stopped else { return false }
            return body()
        }
    }
}

protocol QWSSEFrameTransport: Sendable {
    var isClosed: Bool { get }
    func sendSSEDataFrame<T: Encodable>(_ object: T)
    func sendSSENamedEvent<T: Encodable>(event: String, object: T)
    func sendSSEJsonObject(event: String?, fields: [String: Any])
    func sendNDJSONLine<T: Encodable>(_ object: T)
    func sendRaw(_ data: Data)
    func finish(with finalData: Data?)
}

extension QWSSEWriter: QWSSEFrameTransport {}

/// Cohesive SSE/NDJSON session owning deferred headers, keepalive lifecycle,
/// cancellation checks, backpressured frame emission, and terminal error/done framing.
final class QWSSESession: @unchecked Sendable {
    enum WireFormat: Sendable {
        case sse
        case ndjson

        var contentType: String {
            switch self {
            case .sse: return "text/event-stream"
            case .ndjson: return "application/x-ndjson"
            }
        }
    }

    private static let sseDoneMarker = Data("data: [DONE]\n\n".utf8)
    private static let keepaliveComment = Data(": keepalive\n\n".utf8)
    static let defaultKeepaliveIntervalNs: UInt64 = 5_000_000_000

    private let lock = NSLock()
    private let startLock = NSLock()
    private let format: WireFormat
    private let headersPacket: Data
    private let keepaliveIntervalNs: UInt64?
    private let keepaliveSleep: @Sendable (UInt64) async throws -> Void
    private let transport: any QWSSEFrameTransport
    private let stopChecker: @Sendable () -> Bool
    private let keepaliveGate = QWStreamKeepaliveGate()
    private var keepaliveTask: Task<Void, Never>?
    private var pendingOnBegin: (@Sendable () -> Void)?
    private var started = false
    private var finished = false

    init(
        format: WireFormat = .sse,
        extraHeaders: [String] = [],
        corsHeaders: String = "",
        keepaliveIntervalNs: UInt64? = nil,
        keepaliveSleep: @escaping @Sendable (UInt64) async throws -> Void = {
            try await Task.sleep(nanoseconds: $0)
        },
        transport: any QWSSEFrameTransport,
        stopChecker: @escaping @Sendable () -> Bool
    ) {
        self.format = format
        self.headersPacket = Self.buildResponseHeadersData(
            format: format,
            extraHeaders: extraHeaders,
            corsHeaders: corsHeaders
        )
        self.keepaliveIntervalNs = keepaliveIntervalNs
        self.keepaliveSleep = keepaliveSleep
        self.transport = transport
        self.stopChecker = stopChecker
    }

    var isClosed: Bool {
        transport.isClosed || stopChecker()
    }

    var shouldStop: Bool {
        stopChecker()
    }

    static func buildResponseHeadersData(
        format: WireFormat,
        extraHeaders: [String],
        corsHeaders: String
    ) -> Data {
        var raw = "HTTP/1.1 200 OK\r\nContent-Type: \(format.contentType)\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n"
        for line in extraHeaders {
            raw += "\(line)\r\n"
        }
        raw += "\(corsHeaders)\r\n"
        return Data(raw.utf8)
    }

    /// Commits HTTP 200 headers immediately and optionally launches the keepalive timer loop.
    func begin(startKeepalive: Bool? = nil) {
        ensureStarted()
        startKeepaliveLoopIfNeeded(startKeepalive: startKeepalive)
    }

    /// Arms deferred HTTP 200 headers and keepalives without flushing headers until first token or keepalive tick.
    func armDeferredBegin(startKeepalive: Bool? = nil, onBegin: (@Sendable () -> Void)? = nil) {
        let shouldArm = lock.withLock { () -> Bool in
            guard !started, !finished else { return false }
            pendingOnBegin = onBegin
            return true
        }
        guard shouldArm else { return }
        startKeepaliveLoopIfNeeded(startKeepalive: startKeepalive)
    }

    /// Flushes deferred headers/preamble if not yet started, and cancels the keepalive timer loop.
    func ensureStartedAndStopKeepalive() {
        ensureStarted()
        if keepaliveGate.stopIfRunning() {
            let taskToCancel = lock.withLock { () -> Task<Void, Never>? in
                let t = keepaliveTask
                keepaliveTask = nil
                return t
            }
            taskToCancel?.cancel()
        }
    }

    /// Atomically cancels a deferred stream before HTTP 200 headers are flushed.
    /// Returns `true` iff headers were not started (caller owns the connection for an HTTP JSON error);
    /// returns `false` if headers were already flushed (caller must emit an in-stream error event).
    func cancelPreStartIfUnstarted() -> Bool {
        startLock.withLock {
            let (wasUnstarted, taskToCancel) = lock.withLock { () -> (Bool, Task<Void, Never>?) in
                let t = keepaliveTask
                keepaliveTask = nil
                pendingOnBegin = nil
                if started {
                    return (false, t)
                }
                finished = true
                return (true, t)
            }
            keepaliveGate.stop()
            taskToCancel?.cancel()
            return wasUnstarted
        }
    }

    private func ensureStarted() {
        startLock.withLock {
            let (shouldFlush, onBegin) = lock.withLock { () -> (Bool, (@Sendable () -> Void)?) in
                guard !started, !finished else { return (false, nil) }
                started = true
                let cb = pendingOnBegin
                pendingOnBegin = nil
                return (true, cb)
            }
            guard shouldFlush else { return }
            transport.sendRaw(headersPacket)
            onBegin?()
        }
    }

    private func startKeepaliveLoopIfNeeded(startKeepalive: Bool?) {
        let wantKeepalive = startKeepalive ?? (format == .sse && keepaliveIntervalNs != nil)
        guard wantKeepalive, let interval = keepaliveIntervalNs, interval > 0 else {
            return
        }
        let sleep = self.keepaliveSleep
        let task = Task { [weak self] in
            while !Task.isCancelled {
                try? await sleep(interval)
                guard let self, !Task.isCancelled else { break }
                guard !self.keepaliveGate.isStopped(),
                      !self.stopChecker(), !self.transport.isClosed else { break }
                self.ensureStarted()
                let keepRunning = self.keepaliveGate.runIfActive {
                    guard !self.stopChecker(), !self.transport.isClosed else { return false }
                    self.transport.sendRaw(Self.keepaliveComment)
                    return true
                }
                if !keepRunning { break }
            }
        }
        let shouldCancelImmediately = lock.withLock { () -> Bool in
            if finished || keepaliveGate.isStopped() || keepaliveTask != nil {
                return true
            }
            keepaliveTask = task
            return false
        }
        if shouldCancelImmediately {
            task.cancel()
        }
    }

    func stopAll() {
        keepaliveGate.stop()
        let taskToCancel = lock.withLock { () -> Task<Void, Never>? in
            let t = keepaliveTask
            keepaliveTask = nil
            return t
        }
        taskToCancel?.cancel()
    }

    func sendSSEDataFrame<T: Encodable>(_ object: T) {
        guard !isClosed else { return }
        transport.sendSSEDataFrame(object)
    }

    func sendSSENamedEvent<T: Encodable>(event: String, object: T) {
        guard !isClosed else { return }
        transport.sendSSENamedEvent(event: event, object: object)
    }

    func sendSSEJsonObject(event: String? = nil, fields: [String: Any]) {
        guard !isClosed else { return }
        transport.sendSSEJsonObject(event: event, fields: fields)
    }

    func sendNDJSONLine<T: Encodable>(_ object: T) {
        guard !isClosed else { return }
        transport.sendNDJSONLine(object)
    }

    func sendRaw(_ data: Data) {
        guard !isClosed else { return }
        transport.sendRaw(data)
    }

    func finish(doneMarker: Bool = false) {
        guard markFinishedAndStopKeepalive() else { return }
        transport.finish(with: doneMarker ? Self.sseDoneMarker : nil)
    }

    func finishWithOpenAIError(_ error: any Error) {
        guard markFinishedAndStopKeepalive() else { return }
        let payload = ServerErrorPayload(message: "\(error)", type: "server_error", code: 500)
        transport.sendSSENamedEvent(event: "error", object: payload)
        transport.finish(with: nil)
    }

    func finishWithNamedSSEError(
        event: String = "error",
        fields: [String: Any],
        doneMarker: Bool = false
    ) {
        guard markFinishedAndStopKeepalive() else { return }
        transport.sendSSEJsonObject(event: event, fields: fields)
        transport.finish(with: doneMarker ? Self.sseDoneMarker : nil)
    }

    func finishWithNamedSSEErrorObject<T: Encodable>(
        event: String,
        object: T,
        doneMarker: Bool = false
    ) {
        guard markFinishedAndStopKeepalive() else { return }
        transport.sendSSENamedEvent(event: event, object: object)
        transport.finish(with: doneMarker ? Self.sseDoneMarker : nil)
    }

    func finishWithNDJSONError(_ error: any Error) {
        guard markFinishedAndStopKeepalive() else { return }
        transport.sendNDJSONLine(["error": "\(error)"])
        transport.finish(with: nil)
    }

    private func markFinishedAndStopKeepalive() -> Bool {
        keepaliveGate.stop()
        let (shouldFinish, taskToCancel) = lock.withLock { () -> (Bool, Task<Void, Never>?) in
            pendingOnBegin = nil
            let t = keepaliveTask
            keepaliveTask = nil
            guard !finished else { return (false, t) }
            finished = true
            return (true, t)
        }
        taskToCancel?.cancel()
        return shouldFinish
    }
}

extension QWHttpServer {
    func makeSSESession(
        for connection: NWConnection,
        format: QWSSESession.WireFormat = .sse,
        extraHeaders: [String] = [],
        enableKeepalive: Bool? = nil,
        keepaliveIntervalNs: UInt64 = QWSSESession.defaultKeepaliveIntervalNs,
        dateEncodingStrategy: JSONEncoder.DateEncodingStrategy? = nil,
        onError: (@Sendable () -> Void)? = nil
    ) -> QWSSESession {
        let writer = makeSSEWriter(
            for: connection,
            dateEncodingStrategy: dateEncodingStrategy,
            onError: onError
        )
        let shouldKeepalive = enableKeepalive ?? (format == .sse)
        return QWSSESession(
            format: format,
            extraHeaders: extraHeaders,
            corsHeaders: corsHeaderLines(for: connection),
            keepaliveIntervalNs: shouldKeepalive ? keepaliveIntervalNs : nil,
            transport: writer,
            stopChecker: generationShouldStop(for: connection)
        )
    }
}
