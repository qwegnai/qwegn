# HTTP, Helper & Persistence Security Invariants (`QWServer` / `QWSMCHelper`)

Supplemental security and concurrency checklist for `qwegine-sdlc-and-architecture` (`SKILL.md`).

- **Loopback DNS-Rebinding & Path Validation:** Unauthenticated loopback HTTP binds validate `Host` (`isLoopbackHostHeader`, bracketed IPv6-safe); `POST /v1/settings` enforces `validateRegisteredPackPath` and loopback-only `logDir`.
- **Restricted Logs & Episodic Stores:** Open server logs and episodic JSONL stores (`QWEpisodicTranscriptStore`) with `O_CLOEXEC | O_NOFOLLOW`, `0o600` mode, `16 MiB` cap, and `1...100` entry limits.
- **Ephemeral Downloaders & Redirect Allowlists:** Use `.ephemeral` `URLSessionConfiguration` and `willPerformHTTPRedirection` host allowlists across all outbound downloaders (Model Hub, CLI pull, `QWUpdate*`).
- **Privileged `QWSMCHelper` Boundaries:** Validate binaries with `Darwin.lstat` (`S_ISREG`, `(st_mode & 0o022) == 0`, `SecStaticCodeCheckValidity`), set `umask(0o117)` around `bind`, and restrict `LOCAL_PEERCRED` to `uid 0` / `geteuid()` / `consoleUserUID`.
- **Scoped Pointer & Lock Guards:** Keep `st.withBytes` scoped strictly outside GPU waits and guard mutable streaming parsers (`QWChatStreamParser`, `StreamBlockState`) with `lock.withLock`.
