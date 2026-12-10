import XCTest
import Metal
@testable import QWHAL

/// C02 bench/gate (specs/02-qwhal.md): device facts must match
/// docs/HARDWARE_FACTS.md; pipeline cache must be O(1) after first use;
/// measured-BW constants must equal the frozen S3 numbers.
final class QWHALTests: XCTestCase {

    static let hal: QWHal = {
        // Tests run without a metallib; HAL init requires one, so point at
        // any metallib the test bundle can reach, else skip gracefully.
        try! QWHal(metallibPath: QWHALTests.anyMetallib(), geometry: .qwen38_27b)
    }()

    static func anyMetallib() -> String {
        // Build a trivial metallib on the fly into the temp dir.
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void qw_probe(device float* out [[buffer(0)]]) { out[0] = 1; }
        """
        let tmp = FileManager.default.temporaryDirectory
        let msl = tmp.appendingPathComponent("qw_probe.metal")
        let lib = tmp.appendingPathComponent("qw_probe.metallib")
        try! src.write(to: msl, atomically: true, encoding: .utf8)
        try? FileManager.default.removeItem(at: lib)   // rebuild always (cheap)
        if true {
            // Two-step: metal -c → .air, metallib → .metallib (a single
            // `metal -o lib` also works; two steps give clear errors).
            let air = tmp.appendingPathComponent("qw_probe.air")
            let c = Process()
            c.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
            c.arguments = ["-sdk", "macosx", "metal", "-c", msl.path, "-o", air.path]
            try! c.run(); c.waitUntilExit()
            precondition(c.terminationStatus == 0, "metal compile failed")
            let l = Process()
            l.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
            l.arguments = ["-sdk", "macosx", "metallib", air.path, "-o", lib.path]
            try! l.run(); l.waitUntilExit()
            precondition(l.terminationStatus == 0, "metallib link failed")
        }
        return lib.path
    }

    func testDeviceFactsMatchHardwareDoc() throws {
        let caps = Self.hal.caps
        try XCTSkipUnless(caps.isMetal4TensorCapable && !caps.isSimulated,
                          "Hardware doc facts apply to native bare-metal Apple Silicon")
        XCTAssertEqual(caps.name, "Apple M5 Max",
                       "HAL must run on the budgeted chip (HARDWARE_FACTS.md)")
        XCTAssertTrue(caps.unifiedMemory)
        XCTAssertTrue(caps.familyApple7)
        XCTAssertTrue(caps.familyApple8)
        XCTAssertTrue(caps.familyApple9)
        XCTAssertTrue(caps.familyApple10)
        XCTAssertFalse(caps.familyApple11, "apple11 must be absent per probe")
        XCTAssertGreaterThan(caps.maxWorkingSetBytes, 60_000_000_000,
                             "55.56 GB checkpoint must be GPU-resident per HARDWARE_FACTS")
        XCTAssertGreaterThan(caps.gpuCores, 0)
        XCTAssertGreaterThan(caps.maxBufferLength, 0)
        XCTAssertEqual(try XCTUnwrap(caps.measuredReadBWBps), 585e9, accuracy: 1e9)
        XCTAssertEqual(try XCTUnwrap(caps.measuredL2BWBps), 950e9, accuracy: 50e9)
    }

    func testDeviceCapsCapabilitiesAcrossFamilies() throws {
        func makeCaps(a7: Bool, a8: Bool, a9: Bool, a10: Bool, a11: Bool) -> QWDeviceCaps {
            QWDeviceCaps(
                name: "Test GPU", familyApple7: a7, familyApple8: a8, familyApple9: a9,
                familyApple10: a10, familyApple11: a11, unifiedMemory: true,
                maxWorkingSetBytes: 1 << 30, maxBufferLength: 1 << 30, gpuCores: 16,
                threadsPerTG: 1024, measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true
            )
        }
        let m1 = makeCaps(a7: true, a8: false, a9: false, a10: false, a11: false)
        XCTAssertFalse(m1.isMetal4TensorCapable)
        XCTAssertFalse(m1.supportsMetal4Library)
        XCTAssertTrue(m1.supportsSimdgroupMMA)
        XCTAssertFalse(m1.hasDynamicCaching)
        XCTAssertEqual(m1.gpuFamilyLabel, "Apple7")

        let m2 = makeCaps(a7: true, a8: true, a9: false, a10: false, a11: false)
        XCTAssertFalse(m2.supportsMetal4Library)
        XCTAssertTrue(m2.supportsSimdgroupMMA)
        XCTAssertFalse(m2.hasDynamicCaching)
        XCTAssertEqual(m2.gpuFamilyLabel, "Apple8")

        let m4 = makeCaps(a7: true, a8: true, a9: true, a10: false, a11: false)
        XCTAssertFalse(m4.supportsMetal4Library)
        XCTAssertFalse(m4.isMetal4TensorCapable)
        XCTAssertTrue(m4.supportsSimdgroupMMA)
        XCTAssertTrue(m4.hasDynamicCaching)
        XCTAssertEqual(m4.gpuFamilyLabel, "Apple9")

        let m5 = makeCaps(a7: true, a8: true, a9: true, a10: true, a11: false)
        XCTAssertTrue(m5.isMetal4TensorCapable)
        XCTAssertTrue(m5.supportsMetal4Library)
        XCTAssertEqual(m5.gpuFamilyLabel, "Apple10")

        let m6 = makeCaps(a7: true, a8: true, a9: true, a10: true, a11: true)
        XCTAssertTrue(m6.isMetal4TensorCapable)
        XCTAssertTrue(m6.supportsMetal4Library)
        XCTAssertEqual(m6.gpuFamilyLabel, "Apple11")

        let m5Pre262 = QWDeviceCaps(
            name: "Test GPU", familyApple7: true, familyApple8: true, familyApple9: true,
            familyApple10: true, familyApple11: false, unifiedMemory: true,
            maxWorkingSetBytes: 1 << 30, maxBufferLength: 1 << 30, gpuCores: 16,
            threadsPerTG: 1024, measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true,
            supportsMetal4OSFloor: false
        )
        XCTAssertFalse(m5Pre262.supportsMetal4Library)
        XCTAssertFalse(m5Pre262.isMetal4TensorCapable)

        let m6Pre262 = QWDeviceCaps(
            name: "Test GPU", familyApple7: true, familyApple8: true, familyApple9: true,
            familyApple10: true, familyApple11: true, unifiedMemory: true,
            maxWorkingSetBytes: 1 << 30, maxBufferLength: 1 << 30, gpuCores: 16,
            threadsPerTG: 1024, measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true,
            supportsMetal4OSFloor: false
        )
        XCTAssertFalse(m6Pre262.supportsMetal4Library)
        XCTAssertFalse(m6Pre262.isMetal4TensorCapable)

        func makeArchCaps(a9: Bool, a10: Bool, a11: Bool, arch: String) -> QWDeviceCaps {
            QWDeviceCaps(
                name: "Test GPU", familyApple7: true, familyApple8: true, familyApple9: a9,
                familyApple10: a10, familyApple11: a11, unifiedMemory: true,
                maxWorkingSetBytes: 1 << 30, maxBufferLength: 1 << 30, gpuCores: 20,
                threadsPerTG: 1024, measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true,
                supportsMetal4OSFloor: true, architectureName: arch
            )
        }
        XCTAssertEqual(m1.registerBudgetTier, .staticM1M2)
        XCTAssertEqual(m2.registerBudgetTier, .staticM1M2)
        XCTAssertEqual(m4.registerBudgetTier, .gpr96Pro)
        XCTAssertEqual(makeArchCaps(a9: true, a10: false, a11: false, arch: "applegpu_g15g").registerBudgetTier, .gpr96Pro)
        XCTAssertEqual(makeArchCaps(a9: true, a10: true, a11: false, arch: "applegpu_g17g").registerBudgetTier, .gpr128Max)
        XCTAssertEqual(makeArchCaps(a9: true, a10: true, a11: false, arch: "applegpu_g17p").registerBudgetTier, .gpr96Pro)
        XCTAssertEqual(makeArchCaps(a9: true, a10: true, a11: false, arch: "applegpu_g17s").registerBudgetTier, .gpr128Max)
        XCTAssertEqual(makeArchCaps(a9: true, a10: true, a11: true, arch: "applegpu_g18s").registerBudgetTier, .gpr128Max)

        XCTAssertEqual(QWDeviceCaps.slcBudgetBytes(forGPUCores: 10), 6 << 20)
        XCTAssertEqual(QWDeviceCaps.slcBudgetBytes(forGPUCores: 20), 12 << 20)
        XCTAssertEqual(QWDeviceCaps.slcBudgetBytes(forGPUCores: 40), 24 << 20)
        XCTAssertEqual(QWDeviceCaps.slcBudgetBytes(forGPUCores: 60), 48 << 20)
        XCTAssertEqual(QWDeviceCaps.slcBudgetBytes(forGPUCores: 80), 48 << 20)
    }

    func testReferenceBandwidthDistinguishesM5ProAndM5MaxOnG17s() throws {
        let max40 = QWDeviceCaps.referenceBandwidth(
            architectureName: "applegpu_g17s", deviceName: "Apple M5 Max", gpuCores: 40,
            apple10: true, apple11: false, simulated: false
        )
        XCTAssertEqual(try XCTUnwrap(max40).readBps, 585e9, accuracy: 1e9)
        XCTAssertEqual(try XCTUnwrap(max40).l2Bps, 950e9, accuracy: 1e9)

        XCTAssertNil(QWDeviceCaps.referenceBandwidth(
            architectureName: "applegpu_g17s", deviceName: "Apple M5 Pro", gpuCores: 20,
            apple10: true, apple11: false, simulated: false
        ), "M5 Pro shares applegpu_g17s but must not inherit M5 Max bandwidth")
        XCTAssertNil(QWDeviceCaps.referenceBandwidth(
            architectureName: "applegpu_g17s", deviceName: "Apple M5 Max", gpuCores: 20,
            apple10: true, apple11: false, simulated: false
        ))
        XCTAssertNil(QWDeviceCaps.referenceBandwidth(
            architectureName: "applegpu_g17s", deviceName: "Apple M5 Max", gpuCores: 40,
            apple10: true, apple11: false, simulated: true
        ))
        XCTAssertNil(QWDeviceCaps.referenceBandwidth(
            architectureName: "applegpu_g17p", deviceName: "Apple A19 Pro", gpuCores: 6,
            apple10: true, apple11: false, simulated: false
        ))
    }

    func testNaxKernelRegistryAndPoisonGuard() throws {
        XCTAssertTrue(QWNaxKernelRegistry.names.contains("qwg_gemm_q4g_h16"))
        XCTAssertTrue(QWNaxKernelRegistry.names.contains("qwg_gemm_q4g_h16_swiglu"))
        XCTAssertTrue(QWNaxKernelRegistry.names.contains("qwg_gemm_aq4_g32_h16"))
        XCTAssertTrue(QWNaxKernelRegistry.names.contains("qwg_gemm_shvq4_g32_h16"))
        XCTAssertFalse(QWNaxKernelRegistry.names.contains("qwg_add_f32"))
        if !Self.hal.caps.isMetal4TensorCapable {
            XCTAssertThrowsError(try Self.hal.pipeline("qwg_gemm_q4g_h16")) { err in
                guard case QWHalError.naxKernelDisallowed(let n) = err else {
                    return XCTFail("expected naxKernelDisallowed, got \(err)")
                }
                XCTAssertEqual(n, "qwg_gemm_q4g_h16")
            }
        }
    }

    func testPipelineCacheIsCached() throws {
        let hal = Self.hal
        let p1 = try hal.pipeline("qw_probe")
        let p2 = try hal.pipeline("qw_probe")
        XCTAssertTrue(p1 === p2, "pipeline(name) must return the cached PSO")
        XCTAssertThrowsError(try hal.pipeline("no_such_kernel_xyz")) { err in
            guard case QWHalError.kernelMissing(let n) = err else {
                return XCTFail("wrong error: \(err)")
            }
            XCTAssertEqual(n, "no_such_kernel_xyz")
        }
    }

    func testBeginEndRoundtrip() throws {
        guard let (cb, enc) = Self.hal.begin() else { return XCTFail("begin nil") }
        let p = try Self.hal.pipeline("qw_probe")
        var out: Float = 0
        enc.setComputePipelineState(p)
        let buf = Self.hal.device.makeBuffer(length: 4, options: .storageModeShared)!
        enc.setBuffer(buf, offset: 0, index: 0)
        enc.dispatchCheckedThreads(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1),
            pipeline: p
        )
        Self.hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        out = buf.contents().load(as: Float.self)
        XCTAssertEqual(out, 1.0)
    }

    func testDispatchGuardEffectiveCeilingAndClamping() throws {
        let p = try Self.hal.pipeline("qw_probe")
        let nativeMax = p.maxTotalThreadsPerThreadgroup
        let envSim = QWHalSimulation.maxThreadsPerThreadgroup ?? QWHalSimulation.parsePositiveInt(
            ProcessInfo.processInfo.environment["QW_SIMULATE_MAX_TPTG"]
        )
        let expectedBaseline = envSim.map { min(nativeMax, $0) } ?? nativeMax
        XCTAssertEqual(p.effectiveMaxThreadsPerThreadgroup(simulatedMax: nil), expectedBaseline)
        XCTAssertEqual(p.effectiveMaxThreadsPerThreadgroup(simulatedMax: 384), min(nativeMax, 384))
        XCTAssertEqual(p.effectiveMaxThreadsPerThreadgroup(simulatedMax: 24), min(nativeMax, 24))
        QWHalSimulation.$maxThreadsPerThreadgroup.withValue(512) {
            XCTAssertEqual(p.effectiveMaxThreadsPerThreadgroup, min(nativeMax, 512))
        }

        // Under-SIMD ceiling (24 < 32) must never clamp up to 32.
        XCTAssertEqual(p.clampedSimdThreads(1024, simulatedMax: 24), 24)
        XCTAssertEqual(p.clampedSimdThreads(16, simulatedMax: 24), 16)
        XCTAssertEqual(p.clampedSimdThreads(1024, simulatedMax: 384), min(nativeMax, 384))
        XCTAssertEqual(p.clampedSimdThreads(1024, simulatedMax: 390), min(nativeMax, 384))
        XCTAssertEqual(p.clampedSimdThreads(1024, simulatedMax: 640), min(nativeMax, 640))
        XCTAssertEqual(p.clampedSimdThreads(1024, simulatedMax: 896), min(nativeMax, 896))

        // Power-of-two clamping must never overshoot unit on non-pow2 desired.
        XCTAssertEqual(p.clampedPowerOfTwoThreads(640, unit: 128, simulatedMax: 256), 256)
        XCTAssertEqual(p.clampedPowerOfTwoThreads(640, unit: 128, simulatedMax: 512), 512)
        XCTAssertEqual(p.clampedPowerOfTwoThreads(1024, unit: 128, simulatedMax: 384), 256)
        XCTAssertEqual(p.clampedPowerOfTwoThreads(1024, unit: 128, simulatedMax: 896), 512)
        XCTAssertEqual(p.clampedPowerOfTwoThreads(64, unit: 128, simulatedMax: 512), 128)

        XCTAssertEqual(QWHalSimulation.parsePositiveInt("512"), 512)
        XCTAssertNil(QWHalSimulation.parsePositiveInt("0"))
        XCTAssertNil(QWHalSimulation.parsePositiveInt("-8"))
        XCTAssertNil(QWHalSimulation.parsePositiveInt("invalid"))
        XCTAssertNil(QWHalSimulation.parsePositiveInt(nil))

        guard let (cb, enc) = Self.hal.begin() else { return XCTFail("begin nil") }
        let buf = Self.hal.device.makeBuffer(length: 4, options: .storageModeShared)!
        enc.setComputePipelineState(p)
        enc.setBuffer(buf, offset: 0, index: 0)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: p.clampedSimdThreads(32), height: 1, depth: 1),
            pipeline: p
        )
        Self.hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        XCTAssertEqual(buf.contents().load(as: Float.self), 1.0)
    }

    func testDefaultMetallibPathResolvesInsideAppBundle() throws {
        if ProcessInfo.processInfo.environment["QW_METALLIB"] != nil { return }
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("qwhal_bundle_\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tmp) }
        let emptyBin = tmp.appendingPathComponent("usr/local/bin", isDirectory: true)
        let appBundle = tmp.appendingPathComponent("Applications/Qwegn.app", isDirectory: true)
        let appRes = appBundle.appendingPathComponent("Contents/Resources", isDirectory: true)
        try fm.createDirectory(at: emptyBin, withIntermediateDirectories: true)
        try fm.createDirectory(at: appRes, withIntermediateDirectories: true)
        let rotLib = appRes.appendingPathComponent("kernel.metallib")
        let stdLib = appRes.appendingPathComponent("kernel_std.metallib")
        let m3RotLib = appRes.appendingPathComponent("kernel_m3.metallib")
        let m3StdLib = appRes.appendingPathComponent("kernel_m3_std.metallib")
        try Data([0x4D, 0x54, 0x4C, 0x42]).write(to: rotLib)
        try Data([0x4D, 0x54, 0x4C, 0x42]).write(to: stdLib)
        try Data([0x4D, 0x54, 0x4C, 0x42]).write(to: m3RotLib)
        try Data([0x4D, 0x54, 0x4C, 0x42]).write(to: m3StdLib)

        let resolvedRot = QWHal.defaultMetallibPath(basis: .rotated, appBundleURL: appBundle, searchDirs: [emptyBin])
        let resolvedStd = QWHal.defaultMetallibPath(basis: .standard, appBundleURL: appBundle, searchDirs: [emptyBin])
        let resolvedM3Rot = QWHal.defaultMetallibPath(basis: .rotated, metal4: false, appBundleURL: appBundle, searchDirs: [emptyBin])
        let resolvedM3Std = QWHal.defaultMetallibPath(basis: .standard, metal4: false, appBundleURL: appBundle, searchDirs: [emptyBin])
        XCTAssertEqual(resolvedRot, rotLib.path)
        XCTAssertEqual(resolvedStd, stdLib.path)
        XCTAssertEqual(resolvedM3Rot, m3RotLib.path)
        XCTAssertEqual(resolvedM3Std, m3StdLib.path)
    }

    func testPSODiagnosticFormattingAndSnapshot() throws {
        let p = try Self.hal.pipeline("qw_probe")
        XCTAssertFalse(Self.hal.metallibPath.isEmpty)
        XCTAssertFalse(Self.hal.metallibName.isEmpty)

        let header = Self.hal.formatPSODiagnosticHeader()
        XCTAssertTrue(header.hasPrefix("[qwg-pso] device=\""))
        XCTAssertTrue(header.contains("family=\(Self.hal.caps.gpuFamilyLabel)"))
        XCTAssertTrue(header.contains("metallib=\"\(Self.hal.metallibName)\""))

        let rows = Self.hal.compiledPSODiagnostics()
        guard let probeRow = rows.first(where: { $0.name == "qw_probe" }) else {
            return XCTFail("expected qw_probe in compiledPSODiagnostics()")
        }
        XCTAssertEqual(probeRow.metallib, Self.hal.metallibName)
        XCTAssertEqual(probeRow.maxTotalThreadsPerThreadgroup, p.maxTotalThreadsPerThreadgroup)
        XCTAssertEqual(probeRow.threadExecutionWidth, p.threadExecutionWidth)
        XCTAssertEqual(probeRow.staticThreadgroupMemoryLength, p.staticThreadgroupMemoryLength)

        let line = QWHal.formatPSODiagnosticLine(probeRow)
        XCTAssertTrue(line.contains("name=qw_probe"))
        XCTAssertTrue(line.contains("maxTPTG=\(p.maxTotalThreadsPerThreadgroup)"))
        XCTAssertTrue(line.contains("simdWidth=\(p.threadExecutionWidth)"))
        XCTAssertTrue(line.contains("staticTGMem=\(p.staticThreadgroupMemoryLength)"))

        QWHalSimulation.$maxThreadsPerThreadgroup.withValue(384) {
            let simRow = QWHal.makePSODiagnosticRow(name: "qw_probe", metallib: Self.hal.metallibName, pso: p)
            XCTAssertEqual(simRow.effectiveMaxThreadsPerThreadgroup, min(p.maxTotalThreadsPerThreadgroup, 384))
            XCTAssertTrue(QWHal.formatPSODiagnosticLine(simRow).contains("effMaxTPTG=\(simRow.effectiveMaxThreadsPerThreadgroup)"))
            XCTAssertTrue(Self.hal.formatPSODiagnosticHeader().contains("maxTPTGCap=384"))
        }
    }

    func testCommandQueuePoisonDetectionAndRecovery() throws {
        let unrelatedErr = NSError(domain: NSCocoaErrorDomain, code: 42)
        let cmdErr = NSError(domain: MTLCommandBufferErrorDomain, code: Int(MTLCommandBufferError.internal.rawValue))
        let ioGpuErr = NSError(domain: "IOGPUCommandQueueErrorDomain", code: 1)
        let wrappedErr = NSError(domain: "QWTestWrapper", code: 9, userInfo: [NSUnderlyingErrorKey: ioGpuErr])
        XCTAssertFalse(QWHal.isCommandQueuePoisonError(unrelatedErr))
        XCTAssertTrue(QWHal.isCommandQueuePoisonError(cmdErr))
        XCTAssertTrue(QWHal.isCommandQueuePoisonError(ioGpuErr))
        XCTAssertTrue(QWHal.isCommandQueuePoisonError(wrappedErr))

        let localHal = try QWHal(metallibPath: Self.hal.metallibPath, geometry: .qwen38_27b)
        let initialQueue = localHal.queue
        XCTAssertFalse(localHal.recoverCommandQueue(after: unrelatedErr))
        XCTAssertTrue(localHal.queue === initialQueue)

        let probeBuf = try XCTUnwrap(localHal.device.makeBuffer(length: 4, options: .storageModeShared))
        localHal.makeResident([probeBuf])
        XCTAssertNotNil(localHal.makeCommandBuffer(retained: false))
        XCTAssertNotNil(localHal.makeCommandBuffer(retained: true))
        XCTAssertFalse(localHal.commandBufferDiagnosticsEnabled)
        XCTAssertTrue(localHal.recoverCommandQueue(after: wrappedErr))
        XCTAssertFalse(localHal.queue === initialQueue)
        XCTAssertTrue(localHal.commandBufferDiagnosticsEnabled)
        XCTAssertNotNil(localHal.makeCommandBuffer(retained: false))
        XCTAssertNotNil(localHal.makeCommandBuffer(retained: true))

        let pso = try localHal.pipeline("qw_probe")
        guard let (cb, enc) = localHal.beginUnretained(.serial) else { return XCTFail("beginUnretained nil") }
        enc.setComputePipelineState(pso)
        enc.setBuffer(probeBuf, offset: 0, index: 0)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1),
            pipeline: pso
        )
        localHal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        XCTAssertNil(cb.error)
        XCTAssertEqual(probeBuf.contents().load(as: Float.self), 1.0)
        localHal.evictResident([probeBuf])
    }

    func testLowGPRRegisterBudgetTierMapsHalCompilation() throws {
        for (a7, a8, a9, a10, a11, arch, expectedTier, expectLowGPR) in [
            (true, false, false, false, false, "applegpu_g13g", QWRegisterBudgetTier.staticM1M2, false),
            (true, true, false, false, false, "applegpu_g14s", QWRegisterBudgetTier.staticM1M2, false),
            (true, true, true, true, false, "applegpu_g17p", QWRegisterBudgetTier.gpr96Pro, true),
            (true, true, true, true, false, "applegpu_g17s", QWRegisterBudgetTier.gpr128Max, false),
            (true, true, true, true, true, "applegpu_g18p", QWRegisterBudgetTier.gpr96Pro, true),
            (true, true, true, true, true, "applegpu_g18s", QWRegisterBudgetTier.gpr128Max, false),
            (true, true, true, false, false, "applegpu_g16s", QWRegisterBudgetTier.gpr96Pro, true),
            (true, true, true, false, false, "applegpu_g15g", QWRegisterBudgetTier.gpr96Pro, true),
        ] {
            let caps = QWDeviceCaps(
                name: "Test GPU", familyApple7: a7, familyApple8: a8, familyApple9: a9,
                familyApple10: a10, familyApple11: a11, unifiedMemory: true,
                maxWorkingSetBytes: 1 << 30, maxBufferLength: 1 << 30, gpuCores: 20,
                threadsPerTG: 1024, measuredReadBWBps: nil, measuredL2BWBps: nil,
                isSimulated: true, architectureName: arch
            )
            XCTAssertEqual(caps.registerBudgetTier, expectedTier)
            XCTAssertEqual(caps.registerBudgetTier == .gpr96Pro, expectLowGPR)
        }
        let halPro = try QWHal(metallibPath: Self.hal.metallibPath, geometry: .qwen38_27b)
        let fcFalse = QWHal.makeFunctionConstants(geometry: .qwen38_27b, lowGPR: false)
        let fcTrue = QWHal.makeFunctionConstants(geometry: .qwen38_27b, lowGPR: true)
        XCTAssertNotNil(try halPro.metallib.makeFunction(name: "qw_probe", constantValues: fcFalse))
        XCTAssertNotNil(try halPro.metallib.makeFunction(name: "qw_probe", constantValues: fcTrue))
    }
}

private extension QWHal {
    func compiledPSODiagnostics() -> [QWPSODiagnosticRow] {
        let libName = metallibName
        let entries: [(String, any MTLComputePipelineState)] = psoState.withLock { state in
            state.map.map { ($0.key, $0.value) }
        }
        return entries
            .sorted { $0.0 < $1.0 }
            .map { Self.makePSODiagnosticRow(name: $0.0, metallib: libName, pso: $0.1) }
    }
}
