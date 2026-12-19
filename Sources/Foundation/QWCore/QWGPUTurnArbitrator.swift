// QWGPUTurnArbitrator.swift — Lock-safe step-boundary Metal arbitration (ADR-002).
import Foundation
import os

/// Scheduling priority for Metal sidecar work sharing the GPU with primary decode.
public enum QWGPUTurnPriority: Sendable, Equatable {
    case foreground
    case background
}

/// Coordinates exclusive GPU ownership between multi-step primary decode and high-priority
/// Metal decision sidecar evaluations at clean step boundaries (`waitUntilCompleted()`).
public final class QWGPUTurnArbitrator: @unchecked Sendable {
    private struct State {
        var activePrimaryCount: Int = 0
        var activePrimaryRequests: Int = 0
        var primaryResident: Bool = false
        var sidecarActive: Bool = false
        var activeSidecarIsBackground: Bool = false
        var yieldingToPrimary: Bool = false
        var lastForegroundActivityNs: UInt64 = 0
        var waitingSidecars: [CheckedContinuation<Void, Never>] = []
        var waitingBgPostYield: [CheckedContinuation<Void, Never>] = []
        var nextBgWaiterId: UInt64 = 0
        var waitingBackgroundIdle: [(id: UInt64, cont: CheckedContinuation<Void, Never>)] = []
        var graceTimerScheduled: Bool = false
        var syncWaitingPrimaries: Int = 0
        var totalPreemptionsServed: Int = 0
    }

    public let backgroundIdleGraceNs: UInt64
    private let lock = OSAllocatedUnfairLock(initialState: State())
    private let syncCondition = NSCondition()

    public init(backgroundIdleGraceNs: UInt64 = 2_000_000_000) {
        self.backgroundIdleGraceNs = backgroundIdleGraceNs
    }

    private static func nowNs() -> UInt64 {
        DispatchTime.now().uptimeNanoseconds
    }

    private func hasForegroundWorkLocked(_ s: State) -> Bool {
        s.activePrimaryRequests > 0
            || s.activePrimaryCount > 0
            || s.syncWaitingPrimaries > 0
            || !s.waitingSidecars.isEmpty
            || (s.sidecarActive && !s.activeSidecarIsBackground)
    }

    private func remainingGraceNsLocked(_ s: State, now: UInt64) -> UInt64 {
        guard backgroundIdleGraceNs > 0, s.lastForegroundActivityNs > 0 else { return 0 }
        let elapsed = now >= s.lastForegroundActivityNs ? (now - s.lastForegroundActivityNs) : 0
        return elapsed >= backgroundIdleGraceNs ? 0 : (backgroundIdleGraceNs - elapsed)
    }

    public var activePrimarySteps: Int {
        lock.withLock { $0.activePrimaryCount }
    }

    public var isPrimaryResident: Bool {
        lock.withLock { $0.primaryResident || $0.activePrimaryCount > 0 || $0.syncWaitingPrimaries > 0 }
    }

    public func setPrimaryResident(_ resident: Bool) {
        lock.withLock { $0.primaryResident = resident }
    }

    /// Marks the start of an active foreground primary inference request.
    public func beginPrimaryRequest() {
        lock.withLock { s in
            s.activePrimaryRequests += 1
            s.lastForegroundActivityNs = Self.nowNs()
        }
    }

    /// Marks the end of a foreground primary inference request and schedules idle wakeups.
    public func endPrimaryRequest() {
        let now = Self.nowNs()
        let action = lock.withLock { s -> (wake: [CheckedContinuation<Void, Never>], timerDelayNs: UInt64?) in
            s.activePrimaryRequests = max(0, s.activePrimaryRequests - 1)
            s.lastForegroundActivityNs = now
            return computeBackgroundWakeLocked(&s, now: now)
        }
        resumeBackgroundWake(action)
    }

    /// Marks foreground activity and wakes waiting background idle callers once grace elapses.
    public func recordForegroundActivity() {
        let now = Self.nowNs()
        let action = lock.withLock { s -> (wake: [CheckedContinuation<Void, Never>], timerDelayNs: UInt64?) in
            s.lastForegroundActivityNs = now
            return computeBackgroundWakeLocked(&s, now: now)
        }
        resumeBackgroundWake(action)
    }

    public var totalPreemptionsServed: Int {
        lock.withLock { $0.totalPreemptionsServed }
    }

    public var waiterCounts: (sidecars: Int, primaries: Int) {
        lock.withLock { ($0.waitingSidecars.count, $0.syncWaitingPrimaries) }
    }

    /// Acquires permission to submit one primary prefill/decode chunk synchronously on a worker thread.
    /// Fast-paths immediately when no decision sidecar holds or awaits the GPU.
    public func acquirePrimaryStepSync() {
        let now = Self.nowNs()
        let fastAcquired = lock.withLock { s -> Bool in
            s.lastForegroundActivityNs = now
            guard !s.sidecarActive && s.waitingSidecars.isEmpty else { return false }
            s.activePrimaryCount += 1
            return true
        }
        if fastAcquired { return }
        syncCondition.lock()
        var registered = false
        while true {
            let wasRegistered = registered
            let acquired = lock.withLock { s -> Bool in
                if !s.sidecarActive && (s.waitingSidecars.isEmpty || s.yieldingToPrimary) {
                    if wasRegistered {
                        s.syncWaitingPrimaries = max(0, s.syncWaitingPrimaries - 1)
                    }
                    s.yieldingToPrimary = false
                    s.activePrimaryCount += 1
                    s.lastForegroundActivityNs = Self.nowNs()
                    return true
                }
                if !wasRegistered {
                    s.syncWaitingPrimaries += 1
                }
                return false
            }
            if acquired { break }
            registered = true
            syncCondition.wait()
        }
        syncCondition.unlock()
    }

    /// Runs one synchronous primary GPU step under the arbitrator, guaranteeing release on throw.
    public func withPrimaryStepSync<T>(_ body: () throws -> T) rethrows -> T {
        acquirePrimaryStepSync()
        do {
            let result = try body()
            releasePrimaryStep()
            return result
        } catch {
            releasePrimaryStep()
            throw error
        }
    }

    /// Releases a primary step turn, immediately waking the next queued sidecar if all
    /// primary GPU steps have completed.
    public func releasePrimaryStep() {
        let now = Self.nowNs()
        let result = lock.withLock { s -> (
            nextSidecar: CheckedContinuation<Void, Never>?,
            broadcastSync: Bool,
            bgWake: (wake: [CheckedContinuation<Void, Never>], timerDelayNs: UInt64?)
        ) in
            s.activePrimaryCount = max(0, s.activePrimaryCount - 1)
            s.lastForegroundActivityNs = now
            if s.activePrimaryCount == 0 && !s.sidecarActive {
                if !s.waitingSidecars.isEmpty {
                    s.sidecarActive = true
                    s.activeSidecarIsBackground = false
                    s.totalPreemptionsServed += 1
                    return (s.waitingSidecars.removeFirst(), false, ([], nil))
                }
                if !s.waitingBgPostYield.isEmpty {
                    s.sidecarActive = true
                    s.activeSidecarIsBackground = true
                    return (s.waitingBgPostYield.removeFirst(), false, ([], nil))
                }
                if s.syncWaitingPrimaries > 0 {
                    return (nil, true, ([], nil))
                }
                return (nil, false, computeBackgroundWakeLocked(&s, now: now))
            }
            return (nil, false, ([], nil))
        }
        if let nextSidecar = result.nextSidecar {
            nextSidecar.resume()
        }
        if result.broadcastSync {
            syncCondition.lock()
            syncCondition.broadcast()
            syncCondition.unlock()
        }
        resumeBackgroundWake(result.bgWake)
    }

    /// Acquires high-priority sidecar GPU access as soon as in-flight primary step finishes.
    public func acquireSidecarTurn() async {
        let now = Self.nowNs()
        let immediate = lock.withLock { s -> Bool in
            s.lastForegroundActivityNs = now
            if !s.sidecarActive && !s.yieldingToPrimary && s.activePrimaryCount == 0 {
                s.sidecarActive = true
                s.activeSidecarIsBackground = false
                return true
            }
            return false
        }
        if immediate { return }
        await withCheckedContinuation { cont in
            let resumeNow = lock.withLock { s -> Bool in
                if !s.sidecarActive && !s.yieldingToPrimary && s.activePrimaryCount == 0 {
                    s.sidecarActive = true
                    s.activeSidecarIsBackground = false
                    s.totalPreemptionsServed += 1
                    return true
                }
                s.waitingSidecars.append(cont)
                return false
            }
            if resumeNow { cont.resume() }
        }
    }

    /// Parks until no foreground primary/sidecar work is active and the idle grace window has elapsed.
    public func waitForBackgroundIdle() async throws {
        try Task.checkCancellation()
        let now = Self.nowNs()
        let ready = lock.withLock { s -> Bool in
            !s.sidecarActive && !s.yieldingToPrimary
                && !hasForegroundWorkLocked(s)
                && remainingGraceNsLocked(s, now: now) == 0
        }
        if ready { return }
        let waiterId = lock.withLock { s -> UInt64 in
            s.nextBgWaiterId &+= 1
            return s.nextBgWaiterId
        }
        let cancelledBeforePark = OSAllocatedUnfairLock(initialState: false)
        await withTaskCancellationHandler {
            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                let wake = lock.withLock { s -> (immediate: Bool, timerDelayNs: UInt64?) in
                    let checkNow = Self.nowNs()
                    if cancelledBeforePark.withLock({ $0 }) || Task.isCancelled {
                        return (true, nil)
                    }
                    if !s.sidecarActive && !s.yieldingToPrimary
                        && !hasForegroundWorkLocked(s)
                        && remainingGraceNsLocked(s, now: checkNow) == 0 {
                        return (true, nil)
                    }
                    s.waitingBackgroundIdle.append((id: waiterId, cont: cont))
                    let delay = computeGraceTimerDelayLocked(&s, now: checkNow)
                    return (false, delay)
                }
                if wake.immediate {
                    cont.resume()
                } else if let delay = wake.timerDelayNs {
                    scheduleGraceTimer(delayNs: delay)
                }
            }
        } onCancel: {
            cancelledBeforePark.withLock { $0 = true }
            let cancelled = lock.withLock { s -> CheckedContinuation<Void, Never>? in
                guard let idx = s.waitingBackgroundIdle.firstIndex(where: { $0.id == waiterId }) else {
                    return nil
                }
                return s.waitingBackgroundIdle.remove(at: idx).cont
            }
            cancelled?.resume()
        }
        try Task.checkCancellation()
    }

    /// Non-blocking acquire for low-priority background sidecar GPU work; returns false if foreground arrived.
    public func tryAcquireBackgroundSidecarTurn() -> Bool {
        let now = Self.nowNs()
        return lock.withLock { s -> Bool in
            guard !s.sidecarActive && !s.yieldingToPrimary
                    && !hasForegroundWorkLocked(s)
                    && remainingGraceNsLocked(s, now: now) == 0 else {
                return false
            }
            s.sidecarActive = true
            s.activeSidecarIsBackground = true
            return true
        }
    }

    /// Releases sidecar ownership, handing FIFO to the next sidecar or waking paused primary steps.
    public func releaseSidecarTurn() {
        let now = Self.nowNs()
        let result = lock.withLock { s -> (
            nextSidecar: CheckedContinuation<Void, Never>?,
            broadcastSync: Bool,
            bgWake: (wake: [CheckedContinuation<Void, Never>], timerDelayNs: UInt64?)
        ) in
            let wasForeground = !s.activeSidecarIsBackground
            if wasForeground {
                s.lastForegroundActivityNs = now
            }
            if !s.waitingSidecars.isEmpty {
                s.activeSidecarIsBackground = false
                s.totalPreemptionsServed += 1
                return (s.waitingSidecars.removeFirst(), false, ([], nil))
            }
            if !s.waitingBgPostYield.isEmpty {
                s.activeSidecarIsBackground = true
                return (s.waitingBgPostYield.removeFirst(), false, ([], nil))
            }
            s.sidecarActive = false
            s.activeSidecarIsBackground = false
            if s.syncWaitingPrimaries > 0 {
                return (nil, true, ([], nil))
            }
            return (nil, false, computeBackgroundWakeLocked(&s, now: now))
        }
        if let nextSidecar = result.nextSidecar {
            nextSidecar.resume()
        }
        if result.broadcastSync {
            syncCondition.lock()
            syncCondition.broadcast()
            syncCondition.unlock()
        }
        resumeBackgroundWake(result.bgWake)
    }

    /// Yields sidecar GPU ownership at a clean CB boundary when primary decode steps are waiting.
    public func yieldSidecarToWaitingPrimary() async {
        let yieldInfo = lock.withLock { s -> (shouldYield: Bool, wasBackground: Bool) in
            guard s.sidecarActive && s.syncWaitingPrimaries > 0 else { return (false, false) }
            let wasBg = s.activeSidecarIsBackground
            s.sidecarActive = false
            s.activeSidecarIsBackground = false
            s.yieldingToPrimary = true
            return (true, wasBg)
        }
        guard yieldInfo.shouldYield else { return }
        broadcastSyncWaiters()
        if yieldInfo.wasBackground {
            await reacquireBackgroundPostYieldTurn()
        } else {
            await acquireSidecarTurn()
        }
    }

    private func reacquireBackgroundPostYieldTurn() async {
        let immediate = lock.withLock { s -> Bool in
            if !s.sidecarActive && !s.yieldingToPrimary && s.activePrimaryCount == 0 {
                s.sidecarActive = true
                s.activeSidecarIsBackground = true
                return true
            }
            return false
        }
        if immediate { return }
        await withCheckedContinuation { cont in
            let resumeNow = lock.withLock { s -> Bool in
                if !s.sidecarActive && !s.yieldingToPrimary && s.activePrimaryCount == 0 {
                    s.sidecarActive = true
                    s.activeSidecarIsBackground = true
                    return true
                }
                s.waitingBgPostYield.append(cont)
                return false
            }
            if resumeNow { cont.resume() }
        }
    }

    private func computeBackgroundWakeLocked(
        _ s: inout State,
        now: UInt64
    ) -> (wake: [CheckedContinuation<Void, Never>], timerDelayNs: UInt64?) {
        guard !s.waitingBackgroundIdle.isEmpty,
              !s.sidecarActive,
              !s.yieldingToPrimary,
              !hasForegroundWorkLocked(s) else {
            return ([], nil)
        }
        let rem = remainingGraceNsLocked(s, now: now)
        if rem == 0 {
            let waiters = s.waitingBackgroundIdle.map(\.cont)
            s.waitingBackgroundIdle.removeAll(keepingCapacity: true)
            return (waiters, nil)
        }
        return ([], computeGraceTimerDelayLocked(&s, now: now))
    }

    private func computeGraceTimerDelayLocked(_ s: inout State, now: UInt64) -> UInt64? {
        guard !s.graceTimerScheduled,
              !s.waitingBackgroundIdle.isEmpty,
              !s.sidecarActive,
              !s.yieldingToPrimary,
              !hasForegroundWorkLocked(s) else {
            return nil
        }
        let rem = remainingGraceNsLocked(s, now: now)
        guard rem > 0 else { return nil }
        s.graceTimerScheduled = true
        return rem
    }

    private func scheduleGraceTimer(delayNs: UInt64) {
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + .nanoseconds(Int(min(delayNs, UInt64(Int.max))))) { [weak self] in
            guard let self else { return }
            let now = Self.nowNs()
            let action = self.lock.withLock { s -> (wake: [CheckedContinuation<Void, Never>], timerDelayNs: UInt64?) in
                s.graceTimerScheduled = false
                return self.computeBackgroundWakeLocked(&s, now: now)
            }
            self.resumeBackgroundWake(action)
        }
    }

    private func resumeBackgroundWake(_ action: (wake: [CheckedContinuation<Void, Never>], timerDelayNs: UInt64?)) {
        for cont in action.wake {
            cont.resume()
        }
        if let delay = action.timerDelayNs {
            scheduleGraceTimer(delayNs: delay)
        }
    }

    private func broadcastSyncWaiters() {
        syncCondition.withLock {
            syncCondition.broadcast()
        }
    }

    /// Executes a high-priority Metal decision sidecar pass at the next clean step boundary.
    public func runHighPrioritySidecar<T>(
        isolation: isolated (any Actor)? = #isolation,
        _ body: () async throws -> T
    ) async rethrows -> T {
        await acquireSidecarTurn()
        do {
            let result = try await body()
            releaseSidecarTurn()
            return result
        } catch {
            releaseSidecarTurn()
            throw error
        }
    }
}
