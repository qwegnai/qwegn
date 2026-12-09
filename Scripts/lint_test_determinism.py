#!/usr/bin/env python3
"""Test determinism gate for Tests/**/*.swift (D1-D3)."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lint_dead_code import strip_swift_preserve_lines  # noqa: E402

SLEEP_RE = re.compile(
    r"(?:Task\.sleep|Thread\.sleep|usleep|nanosleep|(?<![A-Za-z0-9_.])sleep)\s*\("
)
LOOP_KW_RE = re.compile(r"(?:^|[;{}])\s*(?:while|for|repeat)\b")
START_CALL_RE = re.compile(r"\bstart\s*\(\s*\)")
ALLOW_MARKER_RE = re.compile(r"//\s*lint:allow-sleep\b(.*)$")
ALLOW_VALID_RE = re.compile(r"//\s*lint:allow-sleep\(\s*([^)\s][^)]*)\s*\)")
SKIP_DIRS = {".build", ".venv-oracle", "__pycache__", ".git", ".worktrees"}


def check_file(path: Path, display_path: str) -> list[str]:
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    raw_lines = raw_text.splitlines()
    code_lines = strip_swift_preserve_lines(raw_text).splitlines()
    errs: list[str] = []
    depth = 0
    loop_depths: list[int] = []
    pending_loop = False
    last_start_line: int | None = None
    prev_allow_valid = False

    for idx, (raw, code) in enumerate(zip(raw_lines, code_lines), 1):
        m_allow = ALLOW_MARKER_RE.search(raw)
        has_valid_allow = bool(ALLOW_VALID_RE.search(raw))
        if m_allow and not has_valid_allow:
            errs.append(
                f"{display_path}:{idx}: D2 malformed lint:allow-sleep (require '// lint:allow-sleep(<reason>)')"
            )

        opens, closes = code.count("{"), code.count("}")
        has_loop_kw = bool(LOOP_KW_RE.search(code))
        in_loop = bool(loop_depths) or has_loop_kw
        if has_loop_kw:
            if opens > closes:
                loop_depths.append(depth + 1)
                pending_loop = False
            elif opens == 0:
                pending_loop = True
        elif pending_loop and opens > 0:
            if opens > closes:
                loop_depths.append(depth + 1)
            pending_loop = False

        if START_CALL_RE.search(code):
            last_start_line = idx

        call_code = re.sub(r"\bfunc\s+sleep\b", "func _decl", code)
        if SLEEP_RE.search(call_code):
            if last_start_line is not None and 0 <= (idx - last_start_line) <= 3:
                errs.append(
                    f"{display_path}:{idx}: D3 sleep right after .start() is forbidden; start() already blocks until ready"
                )
            elif not in_loop and not (has_valid_allow or prev_allow_valid):
                errs.append(
                    f"{display_path}:{idx}: D1 bare sleep outside loop; use continuation/gate/poll or '// lint:allow-sleep(<reason>)'"
                )

        depth = max(0, depth + opens - closes)
        while loop_depths and depth < loop_depths[-1]:
            loop_depths.pop()
        prev_allow_valid = has_valid_allow
    return errs


def discover_swift_files(roots: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if root.is_file() and root.suffix == ".swift":
            files.append(root)
        elif root.is_dir():
            for p in sorted(root.rglob("*.swift")):
                rel_parts = p.relative_to(root).parts
                if any(part in SKIP_DIRS for part in rel_parts):
                    continue
                files.append(p)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lint Tests/**/*.swift for non-deterministic sleeps (D1-D3).")
    parser.add_argument("paths", nargs="*", help="Directories or Swift files to check (default: Tests)")
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root")
    args = parser.parse_args(argv)
    repo_root = (args.repo_root or Path(__file__).resolve().parent.parent).resolve()
    roots = [Path(p) if Path(p).is_absolute() else (repo_root / p) for p in (args.paths or ["Tests"])]
    files = discover_swift_files(roots)
    if not files:
        print("test_determinism: 0 checked, 1 violation(s)")
        return 1
    errs: list[str] = []
    for f in files:
        try:
            disp = str(f.resolve().relative_to(repo_root))
        except ValueError:
            disp = str(f)
        errs.extend(check_file(f, disp))
    for err in errs:
        print(err)
    print(f"test_determinism: {len(files)} files checked, {len(errs)} violation(s)")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
