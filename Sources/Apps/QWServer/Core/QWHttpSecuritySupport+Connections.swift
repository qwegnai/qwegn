// QWHttpSecuritySupport+Connections.swift — Connection cancellation hub, bounded SSE writer, and read timeout.

import Foundation
import Network
import Synchronization

/// Multiplexes `NWConnection.stateUpdateHandler` notifications onto per-connection teardown callbacks.
final class QWConnectionCancellationHub: @unchecked Sendable {
    private let lock = NSLock()
    private var terminated = false
    private var handlers: [@Sendable () -> Void] = []
    let cancelFlag = QWGenerationCancelFlag()

    var isTerminated: Bool {
        cancelFlag.isCancelled
    }

    func attach(to connection: NWConnection) {
        connection.stateUpdateHandler = { [weak self] state in
            switch state {
            case .cancelled, .failed:
                self?.fire()
            default:
                break
            }
        }
    }

    func register(_ handler: @escaping @Sendable () -> Void) {
        let alreadyTerminated = lock.withLock { () -> Bool in
            if terminated { return true }
            handlers.append(handler)
            return false
        }
        if alreadyTerminated {
            handler()
        }
    }

    func fire() {
        cancelFlag.cancel()
        let pending = lock.withLock { () -> [@Sendable () -> Void]? in
            guard !terminated else { return nil }
            terminated = true
            let list = handlers
            handlers.removeAll()
            return list
        }
        guard let pending else { return }
        for handler in pending {
            handler()
        }
    }
}

/// Bounded-backpressure `.contentProcessed` SSE/NDJSON frame writer reusing a single encoder and scratch buffer.
final class QWSSEWriter: @unchecked Sendable {
    private static let ssePrefix = Data("data: ".utf8)
    private static let sseSuffix = Data("\n\n".utf8)
    private let lock = NSLock()
    private let connection: NWConnection
    private let cancelFlag: QWGenerationCancelFlag?
    private let encoder: JSONEncoder
    private let onError: (@Sendable () -> Void)?
    private let maxInFlightFrames: Int
    private let maxInFlightBytes: Int
    private let maxPendingBytes: Int
    private var scratch = Data()
    private var inFlightFrames = 0
    private var inFlightBytes = 0
    private var pendingBytes = 0
    private var pendingQueue: [(data: Data, isTerminal: Bool)] = []
    private var closed = false
    private var finishQueued = false

    init(
        connection: NWConnection,
        cancelFlag: QWGenerationCancelFlag? = nil,
        dateEncodingStrategy: JSONEncoder.DateEncodingStrategy? = nil,
        maxInFlightFrames: Int = 32,
        maxInFlightBytes: Int = 512 * 1024,
        maxPendingBytes: Int = 8 * 1024 * 1024,
        onError: (@Sendable () -> Void)? = nil
    ) {
        self.connection = connection
        self.cancelFlag = cancelFlag
        let enc = JSONEncoder()
        if let dateEncodingStrategy {
            enc.dateEncodingStrategy = dateEncodingStrategy
        }
        self.encoder = enc
        self.maxInFlightFrames = max(1, maxInFlightFrames)
        self.maxInFlightBytes = max(4096, maxInFlightBytes)
        self.maxPendingBytes = max(self.maxInFlightBytes, maxPendingBytes)
        self.onError = onError
        self.scratch.reserveCapacity(2048)
    }

    var isClosed: Bool {
        lock.withLock { closed }
    }

    func sendSSEDataFrame<T: Encodable>(_ object: T) {
        let payload: Data? = lock.withLock {
            guard !closed, !finishQueued, !(cancelFlag?.isCancelled ?? false) else { return nil }
            guard let json = try? encoder.encode(object) else { return nil }
            scratch.removeAll(keepingCapacity: true)
            scratch.append(Self.ssePrefix)
            scratch.append(json)
            scratch.append(Self.sseSuffix)
            return Data(scratch)
        }
        if let payload { enqueueFrame(payload, isTerminal: false) }
    }

    func sendSSENamedEvent<T: Encodable>(event: String, object: T) {
        let payload: Data? = lock.withLock {
            guard !closed, !finishQueued, !(cancelFlag?.isCancelled ?? false) else { return nil }
            guard let json = try? encoder.encode(object) else { return nil }
            scratch.removeAll(keepingCapacity: true)
            scratch.append(contentsOf: "event: ".utf8)
            scratch.append(contentsOf: event.utf8)
            scratch.append(contentsOf: "\ndata: ".utf8)
            scratch.append(json)
            scratch.append(Self.sseSuffix)
            return Data(scratch)
        }
        if let payload { enqueueFrame(payload, isTerminal: false) }
    }

    func sendSSEJsonObject(event: String? = nil, fields: [String: Any]) {
        guard let json = try? JSONSerialization.data(withJSONObject: fields) else { return }
        let payload: Data? = lock.withLock {
            guard !closed, !finishQueued, !(cancelFlag?.isCancelled ?? false) else { return nil }
            scratch.removeAll(keepingCapacity: true)
            if let event {
                scratch.append(contentsOf: "event: ".utf8)
                scratch.append(contentsOf: event.utf8)
                scratch.append(contentsOf: "\n".utf8)
            }
            scratch.append(Self.ssePrefix)
            scratch.append(json)
            scratch.append(Self.sseSuffix)
            return Data(scratch)
        }
        if let payload { enqueueFrame(payload, isTerminal: false) }
    }

    func sendNDJSONLine<T: Encodable>(_ object: T) {
        let payload: Data? = lock.withLock {
            guard !closed, !finishQueued, !(cancelFlag?.isCancelled ?? false) else { return nil }
            guard let json = try? encoder.encode(object) else { return nil }
            scratch.removeAll(keepingCapacity: true)
            scratch.append(json)
            scratch.append(0x0A)
            return Data(scratch)
        }
        if let payload { enqueueFrame(payload, isTerminal: false) }
    }

    func sendRaw(_ data: Data) {
        enqueueFrame(data, isTerminal: false)
    }

    func finish(with finalData: Data? = nil) {
        let body = finalData ?? Data()
        enqueueFrame(body, isTerminal: true)
    }

    private func enqueueFrame(_ data: Data, isTerminal: Bool) {
        enum Action {
            case skip
            case sendNow(Data, Bool)
            case abort
        }
        let action = lock.withLock { () -> Action in
            if closed || finishQueued { return .skip }
            if !isTerminal && (cancelFlag?.isCancelled ?? false) {
                closed = true
                pendingQueue.removeAll(keepingCapacity: false)
                pendingBytes = 0
                return .abort
            }
            if isTerminal { finishQueued = true }
            if !isTerminal && pendingQueue.isEmpty
                && inFlightFrames < maxInFlightFrames
                && (inFlightBytes + data.count) <= maxInFlightBytes {
                inFlightFrames += 1
                inFlightBytes += data.count
                return .sendNow(data, false)
            }
            if !isTerminal && pendingBytes + data.count > maxPendingBytes {
                closed = true
                pendingQueue.removeAll(keepingCapacity: false)
                pendingBytes = 0
                return .abort
            }
            if pendingQueue.isEmpty && inFlightFrames == 0 && isTerminal {
                closed = true
                inFlightFrames += 1
                inFlightBytes += data.count
                return .sendNow(data, true)
            }
            pendingQueue.append((data, isTerminal))
            pendingBytes += data.count
            return .skip
        }
        switch action {
        case .skip:
            break
        case .sendNow(let frame, let terminal):
            dispatchSend(frame, isTerminal: terminal)
        case .abort:
            cancelFlag?.cancel()
            connection.cancel()
            onError?()
        }
    }

    private func dispatchSend(_ data: Data, isTerminal: Bool) {
        let byteLen = data.count
        connection.send(content: data, isComplete: isTerminal, completion: .contentProcessed { error in
            if error != nil {
                self.handleCompletedSend(bytes: byteLen, isTerminal: isTerminal, failed: true)
            } else {
                self.handleCompletedSend(bytes: byteLen, isTerminal: isTerminal, failed: false)
            }
        })
    }

    private func handleCompletedSend(bytes: Int, isTerminal: Bool, failed: Bool) {
        enum Next {
            case abort
            case drain([(data: Data, isTerminal: Bool)], closeAfter: Bool)
        }
        let next = lock.withLock { () -> Next in
            inFlightFrames = max(0, inFlightFrames - 1)
            inFlightBytes = max(0, inFlightBytes - bytes)
            if failed {
                closed = true
                pendingQueue.removeAll(keepingCapacity: false)
                pendingBytes = 0
                return .abort
            }
            if isTerminal {
                closed = true
                pendingQueue.removeAll(keepingCapacity: false)
                pendingBytes = 0
                return .drain([], closeAfter: true)
            }
            var toSend: [(data: Data, isTerminal: Bool)] = []
            while let head = pendingQueue.first {
                let fitsWindow = inFlightFrames < maxInFlightFrames && (inFlightFrames == 0 || inFlightBytes + head.data.count <= maxInFlightBytes)
                guard fitsWindow else { break }
                pendingQueue.removeFirst()
                pendingBytes = max(0, pendingBytes - head.data.count)
                inFlightFrames += 1
                inFlightBytes += head.data.count
                if head.isTerminal { closed = true }
                toSend.append(head)
                if head.isTerminal { break }
            }
            return .drain(toSend, closeAfter: false)
        }
        switch next {
        case .abort:
            cancelFlag?.cancel()
            connection.cancel()
            onError?()
        case .drain(let frames, let closeAfter):
            for frame in frames {
                dispatchSend(frame.data, isTerminal: frame.isTerminal)
            }
            if closeAfter {
                connection.cancel()
            }
        }
    }
}

/// Lock-free atomic cancellation flag checked on every generated token.
public final class QWGenerationCancelFlag: @unchecked Sendable {
    private let flag = Atomic<Bool>(false)
    public init() {}
    public var isCancelled: Bool { flag.load(ordering: .acquiring) }
    public func cancel() { flag.store(true, ordering: .releasing) }
}

final class QWRequestReadTimeout: @unchecked Sendable {
    private let lock = NSLock()
    private var timer: DispatchSourceTimer?
    private var cancelled = false

    init(seconds: TimeInterval, queue: DispatchQueue, onTimeout: @escaping @Sendable () -> Void) {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + seconds)
        timer.setEventHandler { [weak self] in
            let shouldFire = self?.lock.withLock { () -> Bool in
                guard let self, !self.cancelled else { return false }
                self.cancelled = true
                self.timer = nil
                return true
            } ?? false
            timer.cancel()
            if shouldFire {
                onTimeout()
            }
        }
        self.timer = timer
        timer.resume()
    }

    func cancel() {
        let pending = lock.withLock { () -> DispatchSourceTimer? in
            guard !cancelled else { return nil }
            cancelled = true
            let current = timer
            timer = nil
            return current
        }
        pending?.cancel()
    }
}
