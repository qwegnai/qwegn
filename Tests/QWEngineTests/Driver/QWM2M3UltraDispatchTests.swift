// QWM2M3UltraDispatchTests.swift — Tests for M2 Max / M3 / M3 Max / M3 Ultra rows2/rows4 decode GEMV dispatch.
import XCTest
@testable import QWEngine

final class QWM2M3UltraDispatchTests: XCTestCase {
    func testIncumbentGemvRowsModeCoversM2MaxM3MaxM3UltraWithoutTouchingM5() {
        // M5 Max (Apple10+, isMetal4TensorCapable=true) stays strictly on rows1.
        for n in [4096, 5120, 8192, 16384] {
            let m5 = QWEngineDriver.selectIncumbentGemvRowsMode(n: n, isMetal4TensorCapable: true, gpuCores: 40)
            XCTAssertEqual(m5.nArg, n)
            XCTAssertEqual(m5.tgCount, (n + 3) / 4)
        }

        // M2 Max (38 cores): N=4096 hits rows2 (512 TGs = 13.5 TGs/core), N=5120 hits rows4.
        let m2_4096 = QWEngineDriver.selectIncumbentGemvRowsMode(n: 4096, isMetal4TensorCapable: false, gpuCores: 38)
        XCTAssertEqual(m2_4096.nArg, 4096 | 0x8000_0000)
        XCTAssertEqual(m2_4096.tgCount, 512)
        let m2_5120 = QWEngineDriver.selectIncumbentGemvRowsMode(n: 5120, isMetal4TensorCapable: false, gpuCores: 38)
        XCTAssertEqual(m2_5120.nArg, 5120 | 0x4000_0000)
        XCTAssertEqual(m2_5120.tgCount, 320)

        // M3 Max (40 cores): N=4096 hits rows2 (512 TGs), N=5120 hits rows4.
        let m3_4096 = QWEngineDriver.selectIncumbentGemvRowsMode(n: 4096, isMetal4TensorCapable: false, gpuCores: 40)
        XCTAssertEqual(m3_4096.nArg, 4096 | 0x8000_0000)
        XCTAssertEqual(m3_4096.tgCount, 512)
        let m3_5120 = QWEngineDriver.selectIncumbentGemvRowsMode(n: 5120, isMetal4TensorCapable: false, gpuCores: 40)
        XCTAssertEqual(m3_5120.nArg, 5120 | 0x4000_0000)
        XCTAssertEqual(m3_5120.tgCount, 320)

        // M3 Ultra (60 & 80 cores): N=2048..8192 hit rows2; N>=10240 hit rows4.
        for n in [2048, 4096, 5120, 6144, 8192] {
            let u80 = QWEngineDriver.selectIncumbentGemvRowsMode(n: n, isMetal4TensorCapable: false, gpuCores: 80)
            XCTAssertEqual(u80.nArg, n | 0x8000_0000)
            XCTAssertEqual(u80.tgCount, (n + 7) / 8)
        }
        let u80_10240 = QWEngineDriver.selectIncumbentGemvRowsMode(n: 10240, isMetal4TensorCapable: false, gpuCores: 80)
        XCTAssertEqual(u80_10240.nArg, 10240 | 0x4000_0000)
        XCTAssertEqual(u80_10240.tgCount, 640)

        // M1 Pro (16 cores): N=128 stays rows1, N=512..1024 hit rows2, N=2048 hits rows4.
        XCTAssertEqual(QWEngineDriver.selectIncumbentGemvRowsMode(n: 128, isMetal4TensorCapable: false, gpuCores: 16).nArg, 128)
        XCTAssertEqual(QWEngineDriver.selectIncumbentGemvRowsMode(n: 512, isMetal4TensorCapable: false, gpuCores: 16).nArg, 512 | 0x8000_0000)
        XCTAssertEqual(QWEngineDriver.selectIncumbentGemvRowsMode(n: 1024, isMetal4TensorCapable: false, gpuCores: 16).nArg, 1024 | 0x8000_0000)
        XCTAssertEqual(QWEngineDriver.selectIncumbentGemvRowsMode(n: 2048, isMetal4TensorCapable: false, gpuCores: 16).nArg, 2048 | 0x4000_0000)
    }
}
