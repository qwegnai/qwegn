// QWEngineLifecycleTests.swift — The engine's phase is the truth.
// No test here reaches for a real model: the load is a seam, so the
// lifecycle is observed without a pack behind it.

import XCTest
@testable import QWServer
import Foundation
import QWEngine
import QWToken
import Synchronization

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
        for _ in 0..<20 { await Task.yield() }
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

    private func makeStubLoadedState(config: QWEngineLifecycleActor.Config) throws -> QWEngineLifecycleActor.LoadedState {
        var vocab: [String: Int] = [:]
        for b in 0..<256 { vocab[String(format: "<0x%02X>", b)] = b }
        let tokObj: [String: Any] = [
            "model": ["type": "BPE", "byte_fallback": true, "vocab": vocab, "merges": [String]()],
            "pre_tokenizer": ["type": "Metaspace", "replacement": " ", "prepend_scheme": "never", "split": false],
            "added_tokens": [
                ["id": 256, "content": "<|im_start|>", "special": true],
                ["id": 257, "content": "<|im_end|>", "special": true]
            ]
        ]
        let tok = try QWTokenizer(json: try JSONSerialization.data(withJSONObject: tokObj))
        let tpl = try QWChatTemplate(source: "{% for m in messages %}{{ m.content }}{% endfor %}")
        return QWEngineLifecycleActor.LoadedState(
            modelBackend: StubModelBackend(config: config),
            tokenizer: tok,
            chatTemplate: tpl
        )
    }

    func testConcurrentRequestDuringLoadDoesNotLivelock() async throws {
        for _ in 0..<4 {
            let gate = LoadGate()
            defer { gate.releaseLoad() }
            let cfg = makeConfig()
            let stubState = try makeStubLoadedState(config: cfg)
            let actor = QWEngineLifecycleActor(
                config: cfg,
                logger: QWServerLogger(level: .none),
                load: { _, _, _ in
                    gate.parkUntilReleased()
                    return stubState
                }
            )

            let leader = Task { try await actor.loadExplicit() }
            await gate.waitUntilLoading(actor)

            let waiterA = Task { try await actor.beginAdmittedRequest(requestedModel: nil) }
            let waiterB = Task { try await actor.beginAdmittedRequest(requestedModel: nil) }
            for _ in 0..<10 { await Task.yield() }

            gate.releaseLoad()
            _ = try await leader.value
            let admittedA = try await waiterA.value
            let admittedB = try await waiterB.value
            XCTAssertEqual(admittedA.loadGeneration, admittedB.loadGeneration)
            XCTAssertEqual(actor.engineState().lifecycle.phase, .loaded)
            await actor.endInFlightRequest()
            await actor.endInFlightRequest()
        }
    }

    func testConcurrentWaitersReceiveLoadFailureWithoutRetrying() async throws {
        struct LoadBoom: LocalizedError {
            var errorDescription: String? { "boom" }
        }
        let gate = LoadGate()
        defer { gate.releaseLoad() }
        let attempts = Atomic<Int>(0)
        let actor = QWEngineLifecycleActor(
            config: makeConfig(),
            logger: QWServerLogger(level: .none),
            load: { _, _, _ in
                attempts.add(1, ordering: .relaxed)
                gate.parkUntilReleased()
                throw LoadBoom()
            }
        )

        let leader = Task { try await actor.loadExplicit() }
        await gate.waitUntilLoading(actor)
        let waiter = Task { try await actor.ensureLoaded() }
        for _ in 0..<10 { await Task.yield() }

        gate.releaseLoad()
        do { _ = try await leader.value; XCTFail("leader should fail") } catch {}
        do { _ = try await waiter.value; XCTFail("waiter should fail") } catch {}
        XCTAssertEqual(attempts.load(ordering: .relaxed), 1)
        XCTAssertEqual(actor.engineState().lifecycle.phase, .failed)
    }

    func testUnloadDuringLoadResolvesConcurrentWaiter() async throws {
        let gate = LoadGate()
        defer { gate.releaseLoad() }
        let cfg = makeConfig()
        let stubState = try makeStubLoadedState(config: cfg)
        let actor = QWEngineLifecycleActor(
            config: cfg,
            logger: QWServerLogger(level: .none),
            load: { _, _, _ in
                gate.parkUntilReleased()
                return stubState
            }
        )

        let leader = Task { try await actor.loadExplicit() }
        await gate.waitUntilLoading(actor)
        let waiter = Task { try await actor.ensureLoaded() }
        let unload = Task { try await actor.unloadExplicit() }
        for _ in 0..<10 { await Task.yield() }

        gate.releaseLoad()
        _ = try? await leader.value
        _ = try? await waiter.value
        _ = try? await unload.value
        XCTAssertNotEqual(actor.engineState().lifecycle.phase, .loading)
    }

    func testSweepIdleWarmPrefixesHonorsColdTierGateInFlightGuardAndTelemetryUpdate() async throws {
        let cfg = makeConfig()
        let warmOnlyCache = QWPrefixCacheState(
            isConfigured: true,
            warmBytes: 512 << 20,
            ssdBytes: 0,
            warmEntries: 2,
            ssdEntries: 0,
            warmLimitBytes: 2 << 30,
            ssdLimitBytes: 0
        )
        let dualTierBefore = QWPrefixCacheState(
            isConfigured: true,
            warmBytes: 512 << 20,
            ssdBytes: 0,
            warmEntries: 2,
            ssdEntries: 0,
            warmLimitBytes: 2 << 30,
            ssdLimitBytes: 8 << 30
        )
        let dualTierAfter = QWPrefixCacheState(
            isConfigured: true,
            warmBytes: 64 << 20,
            ssdBytes: 448 << 20,
            warmEntries: 1,
            ssdEntries: 1,
            warmLimitBytes: 2 << 30,
            ssdLimitBytes: 8 << 30
        )
        let stubBackend = StubModelBackend(
            config: cfg,
            prefixCache: warmOnlyCache,
            onEvictIdleWarmPrefixes: { _ in (count: 1, nextCache: dualTierAfter) }
        )
        var vocab: [String: Int] = [:]
        for b in 0..<256 { vocab[String(format: "<0x%02X>", b)] = b }
        let tokObj: [String: Any] = [
            "model": ["type": "BPE", "byte_fallback": true, "vocab": vocab, "merges": [String]()],
            "pre_tokenizer": ["type": "Metaspace", "replacement": " ", "prepend_scheme": "never", "split": false],
            "added_tokens": [
                ["id": 256, "content": "<|im_start|>", "special": true],
                ["id": 257, "content": "<|im_end|>", "special": true]
            ]
        ]
        let tok = try QWTokenizer(json: try JSONSerialization.data(withJSONObject: tokObj))
        let tpl = try QWChatTemplate(source: "{% for m in messages %}{{ m.content }}{% endfor %}")
        let loaded = QWEngineLifecycleActor.LoadedState(
            modelBackend: stubBackend,
            tokenizer: tok,
            chatTemplate: tpl
        )
        let actor = QWEngineLifecycleActor(
            config: cfg,
            logger: QWServerLogger(level: .none),
            load: { _, _, _ in loaded }
        )

        let t0 = Date(timeIntervalSince1970: 10_000)
        // 1. Unloaded actor is a no-op.
        let unloadedSwept = await actor.sweepIdleWarmPrefixes(now: t0, idleTTL: 600)
        XCTAssertEqual(unloadedSwept, 0)
        XCTAssertTrue(stubBackend.idleEvictCutoffs.isEmpty)

        _ = try await actor.loadExplicit()

        // 2. When Cold SSD tier is disabled (ssdLimitBytes == 0), requireColdTier: true skips warm eviction.
        let coldDisabledSwept = await actor.sweepIdleWarmPrefixes(now: t0, idleTTL: 600, requireColdTier: true)
        XCTAssertEqual(coldDisabledSwept, 0)
        XCTAssertTrue(stubBackend.idleEvictCutoffs.isEmpty)

        // 3. Enable Cold SSD tier, hold an in-flight request lease, and verify sweep skips while active.
        stubBackend.prefixCache = dualTierBefore
        _ = try await actor.beginAdmittedRequest(requestedModel: nil)
        let inFlightSwept = await actor.sweepIdleWarmPrefixes(now: t0, idleTTL: 600, requireColdTier: true)
        XCTAssertEqual(inFlightSwept, 0)
        XCTAssertTrue(stubBackend.idleEvictCutoffs.isEmpty)
        await actor.endInFlightRequest()

        // 4. Once idle with Cold SSD active, sweep evicts entries older than t0 - 600 and updates cache state.
        let idleSwept = await actor.sweepIdleWarmPrefixes(now: t0, idleTTL: 600, requireColdTier: true)
        XCTAssertEqual(idleSwept, 1)
        XCTAssertEqual(stubBackend.idleEvictCutoffs, [t0.addingTimeInterval(-600)])
        XCTAssertEqual(stubBackend.prefixCache.warmBytes, 64 << 20)
        XCTAssertEqual(stubBackend.prefixCache.ssdBytes, 448 << 20)
        _ = try await actor.unloadExplicit()
    }
}
