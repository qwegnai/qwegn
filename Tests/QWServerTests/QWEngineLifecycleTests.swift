// QWEngineLifecycleTests.swift — The engine's phase is the truth.
// No test here reaches for a real model: the load is a seam, so the
// lifecycle is observed without a pack behind it.

import XCTest
@testable import QWServer
import Foundation

private enum LoadStop: Error {
    case stopped
}

private final class LoadGate: @unchecked Sendable {
    private let lock = NSLock()
    private var entered = false
    private var waiter: CheckedContinuation<Void, Never>?
    private let releaseSem = DispatchSemaphore(value: 0)

    func parkUntilReleased() {
        let cont: CheckedContinuation<Void, Never>? = lock.withLock {
            entered = true
            let w = waiter
            waiter = nil
            return w
        }
        cont?.resume()
        _ = releaseSem.wait(timeout: .now() + 5.0)
    }

    func waitUntilLoading(_ actor: QWEngineLifecycleActor) async {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            let alreadyEntered: Bool = lock.withLock {
                if entered { return true }
                waiter = cont
                return false
            }
            if alreadyEntered { cont.resume() }
        }
        for _ in 0..<400 {
            if actor.engineState().lifecycle.phase == .loading { return }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
    }

    func releaseLoad() {
        releaseSem.signal()
    }
}

final class QWEngineLifecycleTests: XCTestCase {
    private func makeConfig() -> QWEngineLifecycleActor.Config {
        // The user calls the model "test-model"; the pack is something
        // else. The engine must always report the pack.
        QWEngineLifecycleActor.Config(packPath: "/dummy/Qwen3.8-27B-hq4g32.qwp",
                                      modelName: "test-model",
                                      host: "127.0.0.1", port: 0)
    }

    func testLifecyclePhaseStartsUnloaded() async throws {
        let actor = QWEngineLifecycleActor(config: makeConfig(), logger: QWServerLogger(level: .none))
        let state = actor.engineState()
        let info = state.lifecycle
        XCTAssertEqual(info.phase, .unloaded)
        XCTAssertNil(state.loadedModelName)
        XCTAssertNil(info.model)
        XCTAssertNil(info.detail)
        XCTAssertNotNil(info.since)
    }

    func testTheActorAnswersWhileTheLoadIsRunning() async throws {
        // The load parks deterministically on `gate` so the actor
        // stays observable in `.loading` regardless of VM scheduler jitter.
        let gate = LoadGate()
        defer { gate.releaseLoad() }
        let actor = QWEngineLifecycleActor(
            config: makeConfig(),
            logger: QWServerLogger(level: .none),
            load: { _, _, _ in
                gate.parkUntilReleased()
                throw LoadStop.stopped
            })

        let load = Task { try await actor.loadExplicit() }
        await gate.waitUntilLoading(actor)
        XCTAssertEqual(actor.engineState().lifecycle.phase, .loading, "the loading phase must be externally observable")

        gate.releaseLoad()
        _ = try? await load.value
        XCTAssertEqual(actor.engineState().lifecycle.phase, .failed)
    }

    func testAFailedLoadReportsTheReason() async throws {
        struct LoadRefused: LocalizedError {
            var errorDescription: String? { "the pack was refused" }
        }
        let actor = QWEngineLifecycleActor(
            config: makeConfig(),
            logger: QWServerLogger(level: .none),
            load: { _, _, _ in throw LoadRefused() })

        do {
            _ = try await actor.loadExplicit()
            XCTFail("the load should have failed")
        } catch {
            // The failure is the load's to report.
        }

        let info = actor.engineState().lifecycle
        XCTAssertEqual(info.phase, .failed)
        XCTAssertEqual(info.detail, "the pack was refused")
        // The pack that failed, not the name the user gave it.
        XCTAssertEqual(info.model, "Qwen3.8-27B-hq4g32")
    }

    func testThePhaseIsPublishedInTheLifecycleInfo() async throws {
        let actor = QWEngineLifecycleActor(config: makeConfig(), logger: QWServerLogger(level: .none))
        let info = actor.engineState().lifecycle
        let encoded = try JSONEncoder().encode(info)
        let decoded = try JSONDecoder().decode(QWEngineLifecycleInfo.self, from: encoded)
        XCTAssertEqual(decoded.phase, .unloaded)
        XCTAssertEqual(decoded.model, info.model)
        XCTAssertEqual(decoded.detail, info.detail)
    }

    func testTheMomentIsPublishedAsAnInstant() throws {
        let info = QWEngineLifecycleInfo(phase: .loading, since: Date(timeIntervalSince1970: 0),
                                          model: "m", detail: nil)
        let data = try JSONEncoder().encode(info)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(json["since"] as? String, "1970-01-01T00:00:00.000Z")
        let decoded = try JSONDecoder().decode(QWEngineLifecycleInfo.self, from: data)
        XCTAssertEqual(decoded.since, Date(timeIntervalSince1970: 0))
    }

    func testThePhaseKnowsWhenItBegan() async throws {
        let created = Date()
        let actor = QWEngineLifecycleActor(config: makeConfig(), logger: QWServerLogger(level: .none))
        let asked = Date()
        let since = actor.engineState().lifecycle.since
        XCTAssertNotNil(since)
        guard let since else { return }
        // The phase began when the engine did, and it had begun by the
        // time the question was asked.
        XCTAssertGreaterThanOrEqual(since, created)
        XCTAssertLessThanOrEqual(since, asked)
    }

    func testAnUnloadWithNothingLoadedReportsNoReclaimedMemory() async throws {
        let actor = QWEngineLifecycleActor(config: makeConfig(), logger: QWServerLogger(level: .none))
        let reclaimed = try await actor.unloadExplicit()
        // Nothing was resident, so there is no number to report. A zero
        // would be a measurement of something that never happened.
        XCTAssertNil(reclaimed)
        XCTAssertEqual(actor.engineState().lifecycle.phase, .unloaded)
    }

    func testAnUnloadDuringALoadLeavesTheEngineSettled() async throws {
        let gate = LoadGate()
        defer { gate.releaseLoad() }
        let actor = QWEngineLifecycleActor(
            config: makeConfig(),
            logger: QWServerLogger(level: .none),
            load: { _, _, _ in
                gate.parkUntilReleased()
                throw LoadStop.stopped
            })

        let load = Task { try await actor.loadExplicit() }
        await gate.waitUntilLoading(actor)

        let unload = Task { try await actor.unloadExplicit() }
        try await Task.sleep(nanoseconds: 20_000_000)
        gate.releaseLoad()
        let reclaimed = try await unload.value
        XCTAssertNil(reclaimed, "a failed load reclaimed nothing")
        XCTAssertNotEqual(actor.engineState().lifecycle.phase, .loading, "the engine cannot stay in the loading phase")

        _ = try? await load.value
    }

    func testTheModelIsThePackAndNotTheNameItWasGiven() async throws {
        // The user may call the model anything. The engine must report
        // the pack that is really there.
        let gate = LoadGate()
        defer { gate.releaseLoad() }
        let actor = QWEngineLifecycleActor(
            config: makeConfig(),
            logger: QWServerLogger(level: .none),
            load: { _, _, _ in
                gate.parkUntilReleased()
                throw LoadStop.stopped
            })
        let load = Task { try await actor.loadExplicit() }
        await gate.waitUntilLoading(actor)

        let state = actor.engineState()
        XCTAssertEqual(state.lifecycle.phase, .loading)
        XCTAssertEqual(state.lifecycle.model, "Qwen3.8-27B-hq4g32")
        // The weights are on their way, but nothing is resident yet.
        XCTAssertNil(state.loadedModelName)

        gate.releaseLoad()
        _ = try? await load.value
    }

    func testTheEngineStateIsOneSnapshot() async throws {
        let actor = QWEngineLifecycleActor(config: makeConfig(), logger: QWServerLogger(level: .none))
        let state = actor.engineState()
        XCTAssertEqual(state.lifecycle.phase, .unloaded)
        XCTAssertFalse(state.isLoaded)
        XCTAssertNil(state.loadedModelName)
        XCTAssertEqual(state.lifecycle.phase.rawValue, "unloaded")
    }
}
