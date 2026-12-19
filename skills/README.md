# Qwegn MCP Developer Skills

Git-tracked agent skills enabling local coding and research harnesses (**Claude Code**, **Codex**, **OpenCode**, **Cursor**, **Zed**, **Hermes**, **OMP**) to invoke Qwegn's `POST /mcp` / `qwg mcp`, System-1/1.5 endpoints (`15` cohesive MCP tools `<= 16` ceiling), and one-round-trip bug reporting (`5` model-invoked skills + `1` user-invoked setup checklist).

## 1. Install via `npx skills` (Recommended)

```bash
# Install all 6 Qwegn skills globally across your coding agents
npx skills add qwegnai/qwegn -g

# Browse available skills or install specific skills to selected agents
npx skills add qwegnai/qwegn --list
npx skills add qwegnai/qwegn -g --skill qwegn-vault --skill qwegn-guard -a claude-code -a codex
```

**Claude Code Plugin Marketplace (Alternative):**

```bash
/plugin marketplace add qwegnai/qwegn
/plugin install qwegn-mcp@qwegn
```

<details>
<summary>Manual Copy Fallbacks (Hermes, OMP, or repo-local <code>.agents/skills/</code>)</summary>

```bash
# Hermes (~/.hermes/skills/)
cp -R skills/qwegn-* ~/.hermes/skills/

# OMP / oh-my-pi (~/.omp/agent/skills/)
mkdir -p ~/.omp/agent/skills && cp -R skills/qwegn-* ~/.omp/agent/skills/

# Portable repo-local (.agents/skills/)
cp -R skills/qwegn-* ./.agents/skills/
```

</details>

## 2. Skill Inventory & Use Cases

| Skill | Invocation | Description & Developer Use Case | Qwegn MCP Tools |
| :--- | :---: | :--- | :--- |
| [`qwegn-mcp-setup`](./qwegn-mcp-setup/SKILL.md) | **User-only** (`/qwegn-mcp-setup`) | **Setup & Health Check:** Wire `qwg serve` (`POST /mcp`) or standalone `qwg mcp -m d1-2B-bf16` into your coding harness, index Vault v2 packs, and smoke-test sidecar health (`0` idle context tokens). | `qwg_status`, `qwg_vault_status`, `qwg_vault_mount` |
| [`qwegn-vault`](./qwegn-vault/SKILL.md) | Model | **Multi-Repo & PDF Recon + Zero-Copy Verification:** Query mounted codebases, `1-hop` AST declaration slices, exact identifier occurrences (`mode: "occurrences"`), and `#pN` PDF/Markdown specs with prompt-injection screening, or batch-verify claims against screened Vault spans without copying source into context. | `qwg_vault_mount`, `qwg_vault_query`, `qwg_vault_status`, `qwg_search_enough`, `qwg_verify_claims` |
| [`qwegn-guard`](./qwegn-guard/SKILL.md) | Model | **Safety, Tool Firewall & Injection Rails:** Classify mutating shell commands (`allow`/`confirm`/`deny`), semantically firewall proposed tool calls (`safe`/`warn`/`block` via `tool_name` + `tool_arguments` + `user_intent`), and filter untrusted web/RAG chunks before context injection. | `qwg_guard`, `qwg_rerank_screen` |
| [`qwegn-compaction-and-episodic`](./qwegn-compaction-and-episodic/SKILL.md) | Model | **Zero-Amnesia Compaction:** Shrink long transcripts via calibrated `keep`/`summarize`/`drop` turn selection while recovering exact commit SHAs, paths, and errors from a `0o600` local BM25 store. | `qwg_compact_select`, `qwg_episodic_recover` |
| [`qwegn-orchestrate`](./qwegn-orchestrate/SKILL.md) | Model | **Calibrated Orchestration & Claim Audits:** Supervise async workers without blind polling, shortlist 30+ skill catalogs, route model tiers with a sticky `>= 32K` KV guard, evaluate packed rubrics, inspect State-KV/bicameral counters, and verify explicit claims or prose `answer_text`. | `qwg_supervise`, `qwg_skill_select`, `qwg_route_turn`, `qwg_decide`, `qwg_ask`, `qwg_verify_claims`, `qwg_status` |
| [`qwegn-bug-report`](./qwegn-bug-report/SKILL.md) | Model | **Diagnostics & GitHub Bug Reporting:** Capture `QW_DUMP_PSOS=1` + `QW_TRACE_ACTIVATIONS=1` + `QW_CMD_BUFFER_DIAG=1` + `MTL_DEBUG_LAYER=1` bundles, run the isolation matrix, sanitize logs, and draft confirmed `qwegnai/qwegn` bug reports. | *(CLI `qwg` + `gh`)* |

## 3. Minimal `AGENTS.md` / `CLAUDE.md` Pointer Snippet

```markdown
## Local Qwegn MCP Substrate (`qwegn`)
- **Recon first (`qwegn-vault`):** Start unfamiliar repo, PDF/spec, or exhaustive caller lookups with `qwg_vault_query` (`mode: "hybrid"` with `expand_ast_hops: 1` or `mode: "occurrences"`, plus `path_prefixes`/`exclude_paths`); mount secondary repos/docs via `qwg_vault_mount`.
- **Gate mutations & untrusted text (`qwegn-guard`):** Pass exact mutating/network shell strings to `qwg_guard`; screen external chunks via `qwg_rerank_screen`.
- **Zero-amnesia context (`qwegn-compaction-and-episodic`):** Compact via `qwg_compact_select` (`archive_session_id` set); recover dropped SHAs/errors via `qwg_episodic_recover`.
- **Supervise, verify & route (`qwegn-orchestrate`):** Poll workers via `qwg_supervise`, shortlist skills via `qwg_skill_select`, route tiers via `qwg_route_turn`, batch-verify claims via `qwg_verify_claims`, score rubrics via `qwg_decide`.
```
