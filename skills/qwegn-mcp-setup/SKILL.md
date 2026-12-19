---
name: qwegn-mcp-setup
description: "Wire Qwegn MCP and decision endpoints into Claude Code, Codex, OpenCode, hermes, or omp, choose a capability-matched sidecar, index Vault v2 packs, and verify health."
disable-model-invocation: true
---

# Qwegn MCP & Harness Setup (`/qwegn-mcp-setup`)

Run this checklist when connecting an external coding agent to a local Qwegn MCP endpoint (`qwg serve` HTTP/proxy or standalone `qwg mcp` stdio) and mounting multi-repo/PDF Vault v2 packs.

## Procedure

1. **Choose Your Decision Sidecar & Index Vault v2 Packs:**
   - Pick the sidecar matching your Mac RAM budget and task capabilities (inspect live capabilities anytime via `qwg_status` `sidecar.capabilities`):
     - **Compact / Multimodal (`d1-2B-bf16`):** ~4 GiB UMA, `< 15 ms` latency, supports vision (`box`/`boxes`), span extraction (`read`), `multiple`, and `estimate`.
     - **Long-Context Packed Verification (`Nemotron-3.5-Decision-8B-QWP_8`):** ~9 GiB UMA, `128K` bidirectional context, single-pass packed isolated rubrics (`noul`, `choice`, `score`), ideal for `qwg_verify_claims` and multi-invariant audits.
   - **Co-resident HTTP + Primary LLM mode (`qwg serve` or `Qwegn.app`):**
     ```bash
     qwg index . --docs ./docs
     qwg serve <model-pack> --pin-model --decision-model <decision-pack> --repo . --docs ./docs
     ```
   - **Standalone lightweight stdio mode (sidecar only, no full chat LLM):** Launch `qwg mcp -m <decision-pack>` directly from your MCP client when you only need Cognitive Vault, safety rails, compaction, and calibrated decisions.
   - Confirm `primary_loaded`, `sidecar_loaded`, and `sidecar.capabilities` via `qwg_status` over MCP or `curl -sf http://127.0.0.1:8080/v1/decisions/status`.
2. **Register Qwegn MCP in Your Target Harness:**
   - **Claude Code / Codex / Zed (stdio):** Configure command `qwg` with args `["mcp", "--server", "http://127.0.0.1:8080"]` (for co-resident `qwg serve`) or `["mcp", "-m", "<decision-pack>"]` (for standalone stdio):
     ```bash
     claude mcp add qwegn -- qwg mcp --server http://127.0.0.1:8080
     ```
   - **OMP (`oh-my-pi`):** Add `{"mcpServers": {"qwegn": {"type": "http", "url": "http://127.0.0.1:8080/mcp", "headers": {"X-Qwegn-Client": "omp"}}}}` to `.mcp.json` (or `.omp/mcp.json`); `--pin-model` scopes `GET /v1/models` so `omp` binds all roles to the active pack.
   - **Hermes:** Add `qwegn` under `mcp_servers:` in `~/.hermes/config.yaml` via Streamable HTTP (`url: "http://127.0.0.1:8080/mcp"`, `headers: {"X-Qwegn-Client": "hermes"}`) or stdio (`command: qwg`, `args: ["mcp", "--server", "http://127.0.0.1:8080"]`).
3. **Smoke-Check Tools End-to-End:**
   - Verify `qwg_status` (`sidecar_loaded: true`, `sidecar.capabilities` populated), `qwg_guard` (`"echo ok"` -> `"allow"`), `qwg_verify_claims` (`1` inline claim), and `qwg_vault_status` (`mounted_packs` non-empty).

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| `sidecar_loaded: false` in `qwg_status` | Restart `qwg serve` with `--decision-model <decision-pack>` (or pass `-m <decision-pack>` to `qwg mcp`). |
| Connection refused on `127.0.0.1:8080` | Launch `qwg serve <model-pack>`, switch to standalone `qwg mcp -m <decision-pack>`, or inspect ports via `lsof -nP -iTCP -sTCP:LISTEN \| rg qwg`. |
| `qwg_vault_status` reports empty `mounted_packs` | Call `qwg_vault_mount` with absolute `paths` / `docs` or pass `--repo <abs-path>` to `qwg serve`. |
| `omp models refresh` classifies Qwegn on `:8080` as `llama.cpp` | Add `"llama.cpp"` to `disabledProviders` in `~/.omp/agent/models.yml` and configure an explicit `qwegn` provider with `discovery:`. |
