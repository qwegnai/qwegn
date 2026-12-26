#!/usr/bin/env python3
"""Enforce L0 capability-seam isolation across Operators, Subsystems, Runtime, and Apps."""
from pathlib import Path
import re
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from lint_dead_code import strip_swift_preserve_lines  # noqa: E402

ROOT = SCRIPT_DIR.parent
SCAN_DIRS = [
    ROOT / "Sources/Foundation/QWHAL",
    ROOT / "Sources/Foundation/QWAlloc",
    ROOT / "Sources/Foundation/QWQuant",
    ROOT / "Sources/Foundation/QWLoad",
    ROOT / "Sources/Operators",
    ROOT / "Sources/Subsystems",
    ROOT / "Sources/Runtime",
    ROOT / "Sources/Apps",
]
ALLOWLIST = {
    (ROOT / "Sources/Foundation/QWQuant/QWPack.swift").resolve(),
    (ROOT / "Sources/Foundation/QWLoad/QWCheckpointTensorLoader.swift").resolve(),
    (ROOT / "Sources/Foundation/QWLoad/QWHFTensorCanonicalizer.swift").resolve(),
    (ROOT / "Sources/Runtime/QWEngine/Module/QWModuleRegistry.swift").resolve(),
}

GEMM_BUCKET_FAMILY = re.compile(r"\b(?:plan|shape)\s*\.\s*family\b")
PATTERNS = [
    ("model family comparison", re.compile(r"(?:\b\w+\s*\.\s*)?\.?family\s*(?:==|!=)\s*\.(?!f[1-9]\w*)")),
    (
        "family case equality",
        re.compile(
            r"\.(?:qwen38Dense|qwen38MoE|qwen38FlashNext|qwen4Dense|qwen4MoE|"
            r"senseNovaLoop|glm5Next|ernie55MoE|maxwellMoE|qwen3Dense|qwen3MoE|"
            r"qwen2Dense|llamaDense|mistralDense|inkling2Loop|bailingMoeV3|"
            r"lfm2|lfm3|lfm2Encoder|modernBert|gigachat4|nanbeige|ministral3|mistralLarge5|museGlimmer|deepseekV41|hyV4Flash)\s*(?:==|!=)"
        ),
    ),
    ("switch on model family", re.compile(r"\bswitch\s+[^\{\n]*\.family\b")),
    ("contains model family", re.compile(r"\.contains\s*\(\s*[^)]*\.family\b")),
    ("modelType comparison", re.compile(r"\.modelType\s*(?:==|!=)")),
    ("descriptor.family.rawValue", re.compile(r"\bdescriptor\s*\.\s*family\s*\.\s*rawValue\b")),
    ("modelType string check", re.compile(r"\bmodelType\s*\.\s*(?:contains|hasPrefix)\s*\(")),
    ("isInkling2 check", re.compile(r"\b(?:spec|mmSpec|visionSpec|descriptor)\s*\.\s*isInkling2\b")),
]
COMMENT_STRIPPED_PATTERNS = [
    ('json["model_type"]', re.compile(r"""\bjson\s*\[\s*"model_type"\s*\]""")),
]


def _strip(src: str, strip_strings: bool) -> list[str]:
    out = []
    i, n = 0, len(src)
    in_block = False
    while i < n:
        if in_block:
            if src[i:i + 2] == "*/":
                out.append("  ")
                i += 2
                in_block = False
            else:
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        elif src[i:i + 2] == "/*":
            out.append("  ")
            i += 2
            in_block = True
        elif src[i:i + 2] == "//":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif src[i] == '"':
            out.append('"')
            i += 1
            while i < n and src[i] != '"':
                if src[i] == "\\" and i + 1 < n:
                    out.append("  " if strip_strings else src[i:i + 2])
                    i += 2
                elif src[i] == "\n":
                    break
                else:
                    out.append(" " if strip_strings else src[i])
                    i += 1
            if i < n and src[i] == '"':
                out.append('"')
                i += 1
        else:
            out.append(src[i])
            i += 1
    return "".join(out).splitlines()


def strip_comments_and_strings(src: str) -> list[str]:
    return _strip(src, strip_strings=True)


def scan(repo_root: Path = ROOT) -> list[str]:
    violations: list[str] = []
    scan_dirs = [repo_root / p.relative_to(ROOT) for p in SCAN_DIRS]
    allowlist = {(repo_root / p.relative_to(ROOT)).resolve() for p in ALLOWLIST}
    for scan_dir in scan_dirs:
        if not scan_dir.exists():
            continue
        for path in sorted(scan_dir.rglob("*.swift")):
            if path.resolve() in allowlist:
                continue
            src = path.read_text(encoding="utf-8")
            lines = strip_swift_preserve_lines(src).splitlines()
            comment_lines = _strip(src, strip_strings=False)
            rel = str(path.relative_to(repo_root))
            for lineno, line in enumerate(lines, start=1):
                sanitized = GEMM_BUCKET_FAMILY.sub("gemm_bucket", line)
                matched = False
                for label, pat in PATTERNS:
                    if pat.search(sanitized):
                        violations.append(f"{rel}:{lineno}: banned {label}: {line.strip()}")
                        matched = True
                        break
                if matched:
                    continue
                if lineno <= len(comment_lines):
                    cline = comment_lines[lineno - 1]
                    for label, pat in COMMENT_STRIPPED_PATTERNS:
                        if pat.search(cline):
                            violations.append(f"{rel}:{lineno}: banned {label}: {cline.strip()}")
                            break
    return violations


def main() -> int:
    violations = scan()
    if violations:
        for v in violations:
            print(v, file=sys.stderr)
        print(f"capability_seams: {len(violations)} violation(s)", file=sys.stderr)
        return 1
    print("capability_seams: 0 violation(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
