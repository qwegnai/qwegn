// QWAgentProxyTests.swift — Tests ADR-026 same-origin proxy gates, UDS forwarding, chunked SSE decoding, and WebUI mount script.

import Darwin
import Foundation
import JavaScriptCore
import Network
import XCTest
@testable import QWCore
@testable import QWEngine
@testable import QWServer

private extension QWHttpServer {
    var agentTestBoundPort: UInt16? {
        listener?.port?.rawValue
    }
}

final class QWAgentProxyTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-agent-proxy-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    private func makeStubAgentScript(dir: URL, sockPath: String, activeRuns: Int = 0) throws -> URL {
        let script = dir.appendingPathComponent("stub-agent.py")
        let py = """
        #!/usr/bin/env python3
        import http.server, json, os, socket, socketserver, sys
        args = sys.argv[1:]
        sock_path = args[args.index("--socket") + 1]
        line = sys.stdin.readline()
        cfg = json.loads(line)
        token = cfg["agent_token"]
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *a): pass
            def do_GET(self):
                if self.headers.get("Authorization") != f"Bearer {token}":
                    b = b'{"error":{"code":"UNAUTHORIZED"}}'
                    self.send_response(401); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
                if self.path == "/v1/agent/health":
                    b = json.dumps({"status": "ok", "active_runs": \(activeRuns)}).encode()
                    self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
                if self.path.startswith("/v1/agent/sessions/") and self.path.endswith("/events"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for chunk in [b"id: 1\\nevent: ping\\n", b"data: {\\"ok\\":true}\\n\\n"]:
                        self.wfile.write(f"{len(chunk):x}\\r\\n".encode() + chunk + b"\\r\\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\\r\\n\\r\\n")
                    self.wfile.flush()
                    return
                b = b'{"ok":true}'
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n > 0 else b"{}"
                b = json.dumps({"echo": json.loads(raw)}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True
        srv = UnixServer(sock_path, Handler)
        srv.serve_forever()
        """
        try Data(py.utf8).write(to: script)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)
        _ = sockPath
        return script
    }

    private func rawHTTP(port: UInt16, request: String) throws -> String {
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(fd, 0)
        defer { Darwin.close(fd) }
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        let rc = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        XCTAssertEqual(rc, 0)
        _ = QWAgentSupervisor.writeAll(fd: fd, data: Data(request.utf8))
        var out = Data()
        var buf = [UInt8](repeating: 0, count: 8192)
        while true {
            let n = Darwin.read(fd, &buf, buf.count)
            if n > 0 { out.append(contentsOf: buf[0..<n]) }
            else if n < 0 && errno == EINTR { continue }
            else { break }
        }
        return String(decoding: out, as: UTF8.self)
    }

    func testSecurityGatesAndDisabledMode() throws {
        let cfg = QWEngineLifecycleActor.Config(packPath: "/dummy/model.qwp", modelName: "test-model")
        let logger = QWServerLogger(level: .none)
        let actor = QWEngineLifecycleActor(config: cfg, logger: logger)
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: 0, logger: logger,
            apiKey: "secret-key", enableAutoUpdateChecks: false, enableAgent: false
        )
        try server.start()
        defer { server.stop() }
        let port = try XCTUnwrap(server.agentTestBoundPort)

        let unauth = try rawHTTP(port: port, request: "GET /v1/agent/health HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nConnection: close\r\n\r\n")
        XCTAssertTrue(unauth.contains("401 Unauthorized"))
        XCTAssertFalse(unauth.contains("Access-Control-Allow-"))

        let badOrigin = try rawHTTP(port: port, request: "GET /v1/agent/health HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nAuthorization: Bearer secret-key\r\nOrigin: http://localhost:3000\r\nSec-Fetch-Site: same-site\r\nConnection: close\r\n\r\n")
        XCTAssertTrue(badOrigin.contains("403 Forbidden"))
        XCTAssertTrue(badOrigin.contains("ORIGIN_FORBIDDEN"))
        XCTAssertFalse(badOrigin.contains("Access-Control-Allow-"))

        let badHost = try rawHTTP(port: port, request: "GET /v1/agent/health HTTP/1.1\r\nHost: 127.0.0.1:9999\r\nAuthorization: Bearer secret-key\r\nConnection: close\r\n\r\n")
        XCTAssertTrue(badHost.contains("403 Forbidden"))
        XCTAssertTrue(badHost.contains("ORIGIN_FORBIDDEN"))

        let opts = try rawHTTP(port: port, request: "OPTIONS /v1/agent/settings HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nAuthorization: Bearer secret-key\r\nOrigin: http://127.0.0.1:\(port)\r\nSec-Fetch-Site: same-origin\r\nConnection: close\r\n\r\n")
        XCTAssertTrue(opts.contains("204 No Content"))
        XCTAssertTrue(opts.contains("Allow: GET, POST, PATCH, DELETE, OPTIONS"))
        XCTAssertFalse(opts.contains("Access-Control-Allow-"))

        let badMedia = try rawHTTP(port: port, request: "PATCH /v1/agent/settings HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nAuthorization: Bearer secret-key\r\nOrigin: http://127.0.0.1:\(port)\r\nSec-Fetch-Site: same-origin\r\nContent-Type: text/plain\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
        XCTAssertTrue(badMedia.contains("415 Unsupported Media Type"))

        let disabled = try rawHTTP(port: port, request: "GET /v1/agent/health HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nAuthorization: Bearer secret-key\r\nOrigin: http://127.0.0.1:\(port)\r\nSec-Fetch-Site: same-origin\r\nConnection: close\r\n\r\n")
        XCTAssertTrue(disabled.contains("503 Service Unavailable"))
        XCTAssertTrue(disabled.contains("AGENT_DISABLED"))
    }

    func testUDSSupervisorProxyChunkedSSEAndQuota() throws {
        let dir = try makeTempDir()
        let sockPath = "/tmp/qwg-ap-\(UUID().uuidString.prefix(8)).sock"
        addTeardownBlock { try? FileManager.default.removeItem(atPath: sockPath) }
        let script = try makeStubAgentScript(dir: dir, sockPath: sockPath, activeRuns: 0)
        let logger = QWServerLogger(level: .none)
        let supervisor = QWAgentSupervisor(
            enabled: true, dataDir: dir, socketPath: sockPath,
            binaryPathOverride: script.path, logger: logger
        )
        let actor = QWEngineLifecycleActor(config: .init(packPath: "/dummy/model.qwp", modelName: "test-model"), logger: logger)
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: 0, logger: logger,
            enableAutoUpdateChecks: false, enableAgent: true, agentSupervisor: supervisor
        )
        try server.start()
        defer { server.stop() }
        let port = try XCTUnwrap(server.agentTestBoundPort)

        let health = try rawHTTP(port: port, request: "GET /v1/agent/health HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nConnection: close\r\n\r\n")
        XCTAssertTrue(health.contains("200 OK"))
        XCTAssertTrue(health.contains("\"status\": \"ok\"") || health.contains("\"status\":\"ok\""))
        XCTAssertFalse(health.contains("Access-Control-Allow-"))

        let post = try rawHTTP(port: port, request: "POST /v1/agent/sessions HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nOrigin: http://127.0.0.1:\(port)\r\nSec-Fetch-Site: same-origin\r\nContent-Type: application/json\r\nContent-Length: 10\r\nConnection: close\r\n\r\n{\"a\":\"ok\"}")
        XCTAssertTrue(post.contains("200 OK"))
        XCTAssertTrue(post.contains("\"echo\""))

        let sse = try rawHTTP(port: port, request: "GET /v1/agent/sessions/s1/events HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nConnection: close\r\n\r\n")
        XCTAssertTrue(sse.contains("200 OK"))
        XCTAssertTrue(sse.contains("event: ping\ndata: {\"ok\":true}"))
        XCTAssertFalse(sse.contains("\r\n12\r\n"))

        for _ in 0..<8 { XCTAssertTrue(supervisor.tryAcquireSSESlot()) }
        let quota = try rawHTTP(port: port, request: "GET /v1/agent/sessions/s1/events HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nConnection: close\r\n\r\n")
        XCTAssertTrue(quota.contains("429 Too Many Requests"))
        XCTAssertTrue(quota.contains("SSE_QUOTA_EXCEEDED"))
        for _ in 0..<8 { supervisor.releaseSSESlot() }
    }

    func testUpdateInstallBlocksActiveAgentRunAndAgentMountJSLoads() async throws {
        let dir = try makeTempDir()
        let sockPath = "/tmp/qwg-upd-\(UUID().uuidString.prefix(8)).sock"
        addTeardownBlock { try? FileManager.default.removeItem(atPath: sockPath) }
        let script = try makeStubAgentScript(dir: dir, sockPath: sockPath, activeRuns: 2)
        let logger = QWServerLogger(level: .none)
        let supervisor = QWAgentSupervisor(
            enabled: true, dataDir: dir, socketPath: sockPath,
            binaryPathOverride: script.path, logger: logger
        )
        let service = QWServerUpdateService(
            stateURL: dir.appendingPathComponent("u-state.json"),
            cacheDirectory: dir.appendingPathComponent("u-cache", isDirectory: true)
        )
        let actor = QWEngineLifecycleActor(config: .init(packPath: "/dummy/model.qwp", modelName: "test-model"), logger: logger)
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: 0, logger: logger,
            enableAutoUpdateChecks: false, updateService: service,
            enableAgent: true, agentSupervisor: supervisor
        )
        try server.start()
        defer { server.stop() }
        let port = try XCTUnwrap(server.agentTestBoundPort)

        _ = try await supervisor.ensureRunning(enginePort: port)
        let resp = try rawHTTP(port: port, request: "POST /v1/update/install HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\nOrigin: http://127.0.0.1:\(port)\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
        XCTAssertTrue(resp.contains("409 Conflict"))
        XCTAssertTrue(resp.contains("ACTIVE_RUN_CONFLICT"))

        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let js = try String(contentsOf: root.appendingPathComponent("Sources/Apps/QWServer/Resources/js/agent-mount.js"), encoding: .utf8)
        let ctx = try XCTUnwrap(JSContext())
        var jsErr: String?
        ctx.exceptionHandler = { _, exc in jsErr = exc?.toString() }
        _ = ctx.evaluateScript(js)
        XCTAssertNil(jsErr)
    }

    func testAgentProxyPickerReadTimeout() {
        XCTAssertEqual(
            QWHttpServer.agentProxyReadTimeoutSeconds(
                method: "POST",
                cleanPath: "/v1/agent/workspaces/pick",
                isSSE: false
            ),
            185
        )
        XCTAssertEqual(
            QWHttpServer.agentProxyReadTimeoutSeconds(
                method: "GET",
                cleanPath: "/v1/agent/sessions/s1/events",
                isSSE: true
            ),
            45
        )
        XCTAssertEqual(
            QWHttpServer.agentProxyReadTimeoutSeconds(
                method: "POST",
                cleanPath: "/v1/agent/workspaces/create",
                isSSE: false
            ),
            30
        )
        XCTAssertEqual(
            QWHttpServer.agentProxyReadTimeoutSeconds(
                method: "POST",
                cleanPath: "/v1/agent/sessions/s1/compact",
                isSSE: false
            ),
            190
        )
        XCTAssertEqual(
            QWHttpServer.agentProxyReadTimeoutSeconds(
                method: "POST",
                cleanPath: "/v1/agent/mcp/reload",
                isSSE: false
            ),
            55
        )
        XCTAssertEqual(
            QWHttpServer.agentProxyReadTimeoutSeconds(
                method: "POST",
                cleanPath: "/v1/agent/mcp/presets/browser/enable",
                isSSE: false
            ),
            55
        )
        XCTAssertEqual(
            QWHttpServer.agentProxyReadTimeoutSeconds(
                method: "PATCH",
                cleanPath: "/v1/agent/mcp/servers/github",
                isSSE: false
            ),
            55
        )
        XCTAssertEqual(
            QWHttpServer.agentProxyReadTimeoutSeconds(
                method: "DELETE",
                cleanPath: "/v1/agent/mcp/servers/github",
                isSSE: false
            ),
            55
        )
        XCTAssertEqual(
            QWHttpServer.agentProxyReadTimeoutSeconds(
                method: "GET",
                cleanPath: "/v1/agent/mcp/servers",
                isSSE: false
            ),
            30
        )
    }
}
