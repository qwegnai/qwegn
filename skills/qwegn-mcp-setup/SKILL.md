---
name: qwegn-mcp-setup
description: "Wire Qwegn MCP and System-One endpoints into Claude Code, Codex, OpenCode, hermes, or omp, index Vault v2 code/PDF packs, and verify sidecar health."
disable-model-invocation: true
---

# Qwegn MCP & Harness Setup (`/qwegn-mcp-setup`)

Run this checklist when connecting an external coding agent to a local Qwegn MCP endpoint (`qwg serve` HTTP/proxy or standalone `qwg mcp` stdio) and mounting multi-repo/PDF Vault v2 packs.

## Procedure

1. **Choose Your Serving Mode & Index Vault v2 Packs:**
   - **Co-resident HTTP + Primary LLM mode (`qwg serve` or `Qwegn.app`):** Index your workspace and docs, then launch the server with the System-1 sidecar and mounted packs:
     ```bash
     qwg index . --docs ./docs
     qwg serve <model-pack> --pin-model --decision-model d1-2B-bf16 --repo . --docs ./docs
     ```
   - **Standalone lightweight stdio mode (sidecar only, no full chat LLM):** Launch `qwg mcp -m d1-2B-bf16` directly from your MCP client when you only need Cognitive Vault, safety rails, compaction, and `< 15 ms` decisions.
   - Confirm `primary_loaded` / `sidecar_loaded` via `qwg_status` over MCP or `curl -sf http://127.0.0.1:8080/v1/models`.
2. **Register Qwegn MCP in Your Target Harness:**
   - **Claude Code / Codex / Zed (stdio):** Configure command `qwg` with args `["mcp", "--server", "http://127.0.0.1:8080"]` (for co-resident `qwg serve`) or `["mcp", "-m", "d1-2B-bf16"]` (for standalone stdio):
     ```bash
     claude mcp add qwegn -- qwg mcp --server http://127.0.0.1:8080
     ```
   - **OMP (`oh-my-pi`):** Add `{"mcpServers": {"qwegn": {"type": "http", "url": "http://127.0.0.1:8080/mcp", "headers": {"X-Qwegn-Client": "omp"}}}}` to `.mcp.json` (or `.omp/mcp.json`); `--pin-model` scopes `GET /v1/models` so `omp` binds all roles to the active pack.
   - **Hermes:** Add `qwegn` under `mcp_servers:` in `~/.hermes/config.yaml` via Streamable HTTP (`url: "http://127.0.0.1:8080/mcp"`, `headers: {"X-Qwegn-Client": "hermes"}`) or stdio (`command: qwg`, `args: ["mcp", "--server", "http://127.0.0.1:8080"]`).
3. **Smoke-Check Tools End-to-End:**
   - Verify `qwg_status` (`sidecar_loaded: true`), `qwg_guard` (`"echo ok"` -> `"allow"`), and `qwg_vault_status` (`mounted_packs` non-empty).

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| `sidecar_loaded: false` in `qwg_status` | Restart `qwg serve` with `--decision-model d1-2B-bf16` (or pass `-m d1-2B-bf16` to `qwg mcp`). |
| Connection refused on `127.0.0.1:8080` | Launch `qwg serve <model-pack>`, switch to standalone `qwg mcp -m d1-2B-bf16`, or inspect ports via `lsof -nP -iTCP -sTCP:LISTEN \| rg qwg`. |
| `qwg_vault_status` reports empty `mounted_packs` | Call `qwg_vault_mount` with absolute `paths` / `docs` or pass `--repo <abs-path>` to `qwg serve`. |
| `omp models refresh` classifies Qwegn on `:8080` as `llama.cpp` | Add `"llama.cpp"` to `disabledProviders` in `~/.omp/agent/models.yml` and configure an explicit `qwegn` provider with `discovery:`. |
