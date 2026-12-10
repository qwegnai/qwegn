#!/usr/bin/env python3
"""Single-pass dead-code, test-only symbol, and WebUI asset linter for Qwegn.
Strips comments/strings (preserving interpolations), tracks brace scopes to
exclude recursive self-calls and self-extensions, detects transitive orphans
and DUP-GROUP clusters, and audits WebUI JS/CSS in QWServer/Resources/.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".build", ".venv-oracle", "__pycache__", "results", "node_modules", ".git", ".worktrees"}

WITNESS_ALLOWLIST: Set[Tuple[str, str]] = {
    ("Sources/Apps/qwg/qwg.swift", "Qwg"),
    ("Sources/Apps/QWMenuBarEntry/QWMenuBarMain.swift", "QWMenuBarMain"),
    ("Sources/Apps/QWMenuBar/MarqueeText.swift", "sizeThatFits"),
    ("Sources/Apps/QWMenuBar/MarqueeText.swift", "placeSubviews"),
    ("Sources/Apps/QWMenuBar/TelemetryCardPrimitives.swift", "makeNSView"),
    ("Sources/Apps/QWMenuBar/TelemetryCardPrimitives.swift", "updateNSView"),
    ("Sources/Apps/QWMenuBar/QWMenuBarApp.swift", "applicationDidFinishLaunching"),
    ("Sources/Apps/QWMenuBar/QWMenuBarApp.swift", "applicationShouldTerminate"),
    ("Sources/Apps/QWMenuBar/QWMenuBarApp.swift", "applicationShouldTerminateAfterLastWindowClosed"),
    ("Sources/Apps/QWMenuBar/QWMenuBarApp.swift", "applicationWillTerminate"),
    ("Sources/Apps/QWMenuBar/QWMenuBarApp.swift", "validateMenuItem"),
    ("Sources/Apps/QWMenuBar/QWMenuBarApp.swift", "popoverDidShow"),
    ("Sources/Apps/QWMenuBar/QWMenuBarApp.swift", "popoverDidClose"),
    ("Sources/Apps/QWMenuBar/QWMenuBarApp.swift", "windowWillClose"),
    ("Sources/Apps/QWCli/QWCli+PullAndQuantize.swift", "urlSession"),
    ("Sources/Foundation/QWCore/QWUpdateChecker.swift", "urlSession"),
}

AUDITED_TEST_SEAM_ALLOWLIST: Set[Tuple[str, str]] = set()

TYPE_DECL_RE = re.compile(
    r"^\s*(?:@\w+(?:\([^)]*\))?\s+)*"
    r"(?:(?:public|internal|private|fileprivate|open|final|indirect|nonisolated)\s+)*"
    r"(struct|class|enum|actor|protocol)\s+([A-Za-z_]\w*)\b(.*)$"
)
EXT_DECL_RE = re.compile(
    r"^\s*(?:@\w+(?:\([^)]*\))?\s+)*"
    r"(?:(?:public|internal|private|fileprivate|nonisolated)\s+)*"
    r"extension\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\b(.*)$"
)
FUNC_DECL_RE = re.compile(
    r"^\s*(?:@\w+(?:\([^)]*\))?\s+)*"
    r"(?:(?:public|internal|private|fileprivate|open|final|static|class|override|mutating|nonmutating|consuming|borrowing|nonisolated|distributed)\s+)*"
    r"func\s+(`?[A-Za-z_]\w*`?)\s*(?:<|\()"
)
VAR_DECL_RE = re.compile(
    r"^\s*(?:@\w+(?:\([^)]*\))?\s+)*"
    r"(?:(?:public|internal|private|fileprivate|open|final|static|class|override|nonisolated|lazy)\s+)*"
    r"var\s+(`?[A-Za-z_]\w*`?)\s*:(.*)$"
)
STATIC_DECL_RE = re.compile(
    r"^\s*(?:@\w+(?:\([^)]*\))?\s+)*"
    r"(?:(?:public|internal|private|fileprivate|open|final|nonisolated|lazy)\s+)*"
    r"(?:static|class)\s+(let|var)\s+(`?[A-Za-z_]\w*`?)\s*(?::|=)"
)
CASE_ITERABLE_NAMES = {"allCases", "rawValue"}
IDENT_RE = re.compile(r"\b([A-Za-z_]\w*)\b")
DECL_STOP_PREFIXES = (
    "func ", "var ", "let ", "init", "deinit", "subscript", "struct ", "class ",
    "enum ", "actor ", "protocol ", "extension ", "public ", "internal ",
    "private ", "fileprivate ", "static ", "override ", "@",
)


@dataclasses.dataclass
class Decl:
    id: int
    kind: str
    name: str
    file: str
    line: int
    body_start: int
    body_end: int
    enclosing_type: Optional[str]
    is_protocol_req: bool
    is_override: bool


def strip_swift_preserve_lines(src: str) -> str:
    """Strip Swift comments and string literals while preserving line numbers and \\(...) interpolations."""
    out: List[str] = []
    n, i = len(src), 0
    stack: List[tuple] = []

    def blank(ch: str) -> None:
        out.append("\n" if ch == "\n" else " ")

    while i < n:
        top = stack[-1] if stack else None
        if top is not None and top[0] == "str":
            _, hashes, multiline = top
            if src[i] == "\\":
                interp_tok = "(" if hashes == 0 else ("#" * hashes + "(")
                if src.startswith(interp_tok, i + 1):
                    for k in range(1 + len(interp_tok)):
                        blank(src[i + k])
                    i += 1 + len(interp_tok)
                    stack.append(("interp", 0))
                    continue
                if i + 1 < n:
                    blank(src[i])
                    blank(src[i + 1])
                    i += 2
                    continue
            end_tok = ('"""' if multiline else '"') + ("#" * hashes)
            if src.startswith(end_tok, i):
                for k in range(len(end_tok)):
                    blank(src[i + k])
                i += len(end_tok)
                stack.pop()
                continue
            if not multiline and src[i] == "\n":
                out.append("\n")
                i += 1
                stack.pop()
                continue
            blank(src[i])
            i += 1
            continue

        if src[i:i + 2] == "//":
            while i < n and src[i] != "\n":
                blank(src[i])
                i += 1
            continue
        if src[i:i + 2] == "/*":
            depth = 1
            out.append("  ")
            i += 2
            while i < n and depth > 0:
                if src[i:i + 2] == "/*":
                    depth += 1
                    out.append("  ")
                    i += 2
                elif src[i:i + 2] == "*/":
                    depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    blank(src[i])
                    i += 1
            continue
        if src[i] == "#":
            j = i
            while j < n and src[j] == "#":
                j += 1
            hashes = j - i
            if src.startswith('"""', j):
                out.append(" " * (hashes + 3))
                i += hashes + 3
                stack.append(("str", hashes, True))
                continue
            if j < n and src[j] == '"':
                out.append(" " * (hashes + 1))
                i += hashes + 1
                stack.append(("str", hashes, False))
                continue
        if src.startswith('"""', i):
            out.append("   ")
            i += 3
            stack.append(("str", 0, True))
            continue
        if src[i] == '"':
            out.append(" ")
            i += 1
            stack.append(("str", 0, False))
            continue
        if top is not None and top[0] == "interp":
            if src[i] == "(":
                stack[-1] = ("interp", top[1] + 1)
                out.append("(")
                i += 1
                continue
            if src[i] == ")":
                if top[1] == 0:
                    out.append(" ")
                    i += 1
                    stack.pop()
                else:
                    stack[-1] = ("interp", top[1] - 1)
                    out.append(")")
                    i += 1
                continue
        out.append(src[i])
        i += 1
    return "".join(out)


def is_computed_var_header(line_idx: int, lines: List[str]) -> Optional[int]:
    depth_paren = 0
    for j in range(line_idx, min(len(lines), line_idx + 8)):
        s = lines[j]
        if j > line_idx and depth_paren == 0:
            st = s.strip()
            if not st or st.startswith(DECL_STOP_PREFIXES):
                return None
        start_col = s.find(":") + 1 if j == line_idx else 0
        if j == line_idx and start_col == 0:
            return None
        for ch in s[start_col:]:
            if ch in "([":
                depth_paren += 1
            elif ch in ")]":
                depth_paren = max(0, depth_paren - 1)
            elif depth_paren == 0:
                if ch == "=":
                    return None
                if ch == "{":
                    rest = s[s.find("{") + 1:].strip()
                    next_line = lines[j + 1].strip() if j + 1 < len(lines) else ""
                    peek = rest or next_line
                    return None if peek.startswith(("willSet", "didSet")) else j
    return None


def find_matching_brace_line(lines: List[str], open_line: int) -> int:
    depth, started = 0, False
    for i in range(open_line, len(lines)):
        for ch in lines[i]:
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}":
                depth -= 1
                if started and depth == 0:
                    return i
    return len(lines) - 1


def parse_swift_file(rel_path: str, stripped_src: str) -> List[Decl]:
    lines = stripped_src.splitlines()
    decls: List[Decl] = []
    scope_stack: List[tuple] = []
    brace_depth = 0
    pending_open: Optional[tuple] = None

    def current_container() -> Tuple[str, Optional[str]]:
        for _, skind, sname in reversed(scope_stack):
            if skind in ("func", "var", "closure"):
                return ("code", sname)
            if skind in ("struct", "class", "enum", "actor", "protocol", "extension"):
                return (skind, sname)
        return ("file", None)

    for i, line in enumerate(lines):
        lineno = i + 1
        s = line.strip()
        container_kind, container_name = current_container()
        in_decl_scope = container_kind in ("file", "struct", "class", "enum", "actor", "protocol", "extension")
        matched_decl = False
        if in_decl_scope and s and pending_open is None:
            m_type = TYPE_DECL_RE.match(line)
            m_ext = EXT_DECL_RE.match(line) if not m_type else None
            m_func = FUNC_DECL_RE.match(line) if (not m_type and not m_ext) else None
            m_var = VAR_DECL_RE.match(line) if (not m_type and not m_ext and not m_func) else None
            if m_type:
                kind, name = m_type.group(1), m_type.group(2)
                open_idx = next((k for k in range(i, min(len(lines), i + 6)) if "{" in lines[k]), None)
                end_line = (find_matching_brace_line(lines, open_idx) + 1) if open_idx is not None else lineno
                if not (kind == "enum" and name == "CodingKeys"):
                    d = Decl(-1, kind, name, rel_path, lineno, lineno, end_line, container_name,
                             container_kind == "protocol", bool(re.search(r"\boverride\b", line.split(kind, 1)[0])))
                    decls.append(d)
                pending_open = (kind, name, lineno)
                matched_decl = True
            elif m_ext:
                pending_open = ("extension", m_ext.group(1), lineno)
                matched_decl = True
            elif m_func:
                raw_name = m_func.group(1).strip("`")
                is_override = bool(re.search(r"\boverride\b", line.split("func", 1)[0]))
                open_idx = None
                if container_kind != "protocol":
                    pdepth = 0
                    has_silgen = "@_silgen_name" in line or (i > 0 and "@_silgen_name" in lines[i - 1])
                    if not has_silgen:
                        for k in range(i, min(len(lines), i + 30)):
                            if k > i and pdepth == 0:
                                st = lines[k].strip()
                                if (FUNC_DECL_RE.match(lines[k]) or TYPE_DECL_RE.match(lines[k])
                                        or VAR_DECL_RE.match(lines[k]) or EXT_DECL_RE.match(lines[k])
                                        or st.startswith(("@_", "init", "deinit", "subscript", "let ", "typealias "))):
                                    break
                            for ch in lines[k]:
                                if ch == "(":
                                    pdepth += 1
                                elif ch == ")":
                                    pdepth = max(0, pdepth - 1)
                                elif ch == "{" and pdepth == 0:
                                    open_idx = k
                                    break
                            if open_idx is not None:
                                break
                end_line = (find_matching_brace_line(lines, open_idx) + 1) if open_idx is not None else lineno
                d = Decl(-1, "func", raw_name, rel_path, lineno, (open_idx + 1) if open_idx is not None else lineno,
                         end_line, container_name, container_kind == "protocol", is_override)
                decls.append(d)
                if open_idx is not None:
                    pending_open = ("func", raw_name, lineno)
                matched_decl = True
            elif m_var and container_kind != "protocol":
                raw_name = m_var.group(1).strip("`")
                is_override = bool(re.search(r"\boverride\b", line.split("var", 1)[0]))
                open_idx = is_computed_var_header(i, lines)
                if open_idx is not None:
                    end_line = find_matching_brace_line(lines, open_idx) + 1
                    d = Decl(-1, "var", raw_name, rel_path, lineno, open_idx + 1, end_line,
                             container_name, False, is_override)
                    decls.append(d)
                    pending_open = ("var", raw_name, lineno)
                    matched_decl = True
                elif container_name != "CodingKeys" and raw_name not in CASE_ITERABLE_NAMES:
                    m_static = STATIC_DECL_RE.match(line)
                    if m_static:
                        open_brace = i if "{" in line.split("=", 1)[-1] else None
                        end_line = (find_matching_brace_line(lines, open_brace) + 1) if open_brace is not None else lineno
                        d = Decl(-1, "static var", raw_name, rel_path, lineno,
                                 (open_brace + 1) if open_brace is not None else lineno,
                                 end_line, container_name, False, is_override)
                        decls.append(d)
                        if open_brace is not None:
                            pending_open = ("var", raw_name, lineno)
                        matched_decl = True
            elif container_kind not in ("protocol", "file") and container_name != "CodingKeys":
                m_static = STATIC_DECL_RE.match(line)
                if m_static:
                    raw_name = m_static.group(2).strip("`")
                    if raw_name not in CASE_ITERABLE_NAMES:
                        open_brace = i if "{" in line.split("=", 1)[-1] else None
                        end_line = (find_matching_brace_line(lines, open_brace) + 1) if open_brace is not None else lineno
                        d = Decl(-1, f"static {m_static.group(1)}", raw_name, rel_path, lineno,
                                 (open_brace + 1) if open_brace is not None else lineno,
                                 end_line, container_name, False, False)
                        decls.append(d)
                        if open_brace is not None:
                            pending_open = ("var", raw_name, lineno)
                        matched_decl = True

        for ch in line:
            if ch == "{":
                brace_depth += 1
                if pending_open is not None:
                    scope_stack.append((brace_depth, pending_open[0], pending_open[1]))
                    pending_open = None
                elif container_kind in ("struct", "class", "enum", "actor", "protocol", "extension"):
                    scope_stack.append((brace_depth, "closure", None))
            elif ch == "}":
                while scope_stack and scope_stack[-1][0] >= brace_depth:
                    scope_stack.pop()
                brace_depth = max(0, brace_depth - 1)
        if pending_open is not None and not matched_decl and lineno - pending_open[2] > 6:
            pending_open = None
    return decls


def gather_files(root: Path, base_dirs: List[str], exts: Tuple[str, ...]) -> List[Path]:
    out: List[Path] = []
    for d in base_dirs:
        p = root / d
        if p.is_file():
            out.append(p)
        elif p.exists():
            for walk_root, dirs, fs in os.walk(p):
                dirs[:] = sorted(dn for dn in dirs if dn not in SKIP_DIRS)
                for f in sorted(fs):
                    if f.endswith(exts):
                        out.append(Path(walk_root) / f)
    return out


def scan_swift(root: Path, check_test_only: bool) -> Dict[str, list]:
    swift_sources = gather_files(root, ["Sources"], (".swift",))
    swift_tests = gather_files(root, ["Tests"], (".swift",))
    extra_refs = gather_files(root, ["Package.swift"], (".swift",))
    stripped: Dict[str, str] = {}
    for p in swift_sources + swift_tests:
        rel = str(p.relative_to(root))
        stripped[rel] = strip_swift_preserve_lines(p.read_text(encoding="utf-8", errors="replace"))

    decls: List[Decl] = []
    ext_ranges_by_type: Dict[str, List[Tuple[str, int, int]]] = collections.defaultdict(list)
    for p in swift_sources:
        rel = str(p.relative_to(root))
        for d in parse_swift_file(rel, stripped[rel]):
            d.id = len(decls)
            decls.append(d)
        lines = stripped[rel].splitlines()
        for idx, line in enumerate(lines):
            m = EXT_DECL_RE.match(line)
            if m:
                tname = m.group(1).split(".")[-1]
                open_idx = next((k for k in range(idx, min(len(lines), idx + 4)) if "{" in lines[k]), None)
                if open_idx is not None:
                    ext_ranges_by_type[tname].append((rel, idx + 1, find_matching_brace_line(lines, open_idx) + 1))

    decls_by_file: Dict[str, List[Decl]] = collections.defaultdict(list)
    decls_by_name: Dict[str, List[Decl]] = collections.defaultdict(list)
    for d in decls:
        decls_by_file[d.file].append(d)
        decls_by_name[d.name].append(d)

    src_occ: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
    test_occ: Dict[str, Set[str]] = collections.defaultdict(set)
    script_occ: Set[str] = set()
    for p in swift_sources:
        rel = str(p.relative_to(root))
        for lineno, line in enumerate(stripped[rel].splitlines(), 1):
            for m in IDENT_RE.finditer(line):
                src_occ[m.group(1)].append((rel, lineno))
    for p in swift_tests:
        rel = str(p.relative_to(root))
        for m in IDENT_RE.finditer(stripped[rel]):
            test_occ[m.group(1)].add(rel)
    for p in extra_refs:
        rel = str(p.relative_to(root))
        text = strip_swift_preserve_lines(p.read_text(encoding="utf-8", errors="replace")) if rel.endswith(".swift") else p.read_text(encoding="utf-8", errors="replace")
        for m in IDENT_RE.finditer(text):
            script_occ.add(m.group(1))

    def is_self(d: Decl, occ_file: str, occ_line: int) -> bool:
        if occ_file == d.file and (occ_line == d.line or d.body_start <= occ_line <= d.body_end):
            return True
        if d.kind in ("struct", "class", "enum", "actor", "protocol"):
            for ef, es, ee in ext_ranges_by_type.get(d.name, []):
                if occ_file == ef and es <= occ_line <= ee:
                    return True
        return False

    def count_refs(d: Decl, ignored_ids: Set[int]) -> Tuple[int, int, bool]:
        s_cnt = 0
        is_bench_decl = d.file.startswith("Sources/Apps/QWBenchKernels/")
        for f, l in src_occ.get(d.name, []):
            if not is_bench_decl and f.startswith("Sources/Apps/QWBenchKernels/"):
                continue
            if is_self(d, f, l):
                continue
            if ignored_ids and any(x.id in ignored_ids for x in decls_by_file[f] if x.line <= l <= x.body_end):
                continue
            s_cnt += 1
        return s_cnt, len(test_occ.get(d.name, set())), d.name in script_occ

    def is_witness(d: Decl) -> bool:
        return (d.file, d.name) in WITNESS_ALLOWLIST

    def is_test_seam(d: Decl) -> bool:
        return (d.file, d.name) in AUDITED_TEST_SEAM_ALLOWLIST

    dead_ids: Set[int] = set()
    test_only_ids: Set[int] = set()
    dead_hits: List[dict] = []
    test_only_hits: List[dict] = []

    for d in decls:
        if d.is_protocol_req or d.is_override or is_witness(d):
            continue
        s_cnt, t_cnt, in_sc = count_refs(d, set())
        if s_cnt == 0 and t_cnt == 0 and not in_sc:
            dead_hits.append({"kind": d.kind, "name": d.name, "file": d.file, "line": d.line, "reason": "direct"})
            if len(decls_by_name[d.name]) == 1:
                dead_ids.add(d.id)
        elif check_test_only and s_cnt == 0 and t_cnt > 0 and not in_sc and not is_test_seam(d):
            test_only_hits.append({"kind": d.kind, "name": d.name, "file": d.file, "line": d.line, "reason": "direct"})
            if len(decls_by_name[d.name]) == 1:
                test_only_ids.add(d.id)

    for rnd in range(2, 6):
        added = [
            d for d in decls
            if d.id not in dead_ids and not d.is_protocol_req and not d.is_override
            and not is_witness(d) and len(decls_by_name[d.name]) == 1
            and count_refs(d, dead_ids) == (0, 0, False)
        ]
        if not added:
            break
        for d in added:
            dead_ids.add(d.id)
            dead_hits.append({"kind": d.kind, "name": d.name, "file": d.file, "line": d.line, "reason": f"transitive-r{rnd}"})

    dead_or_test = dead_ids | test_only_ids
    if check_test_only:
        for rnd in range(2, 6):
            added = []
            for d in decls:
                if (d.id in dead_or_test or d.is_protocol_req or d.is_override
                        or is_witness(d) or is_test_seam(d) or len(decls_by_name[d.name]) != 1):
                    continue
                s_cnt, _, in_sc = count_refs(d, dead_or_test)
                if s_cnt == 0 and not in_sc:
                    added.append(d)
            if not added:
                break
            for d in added:
                dead_or_test.add(d.id)
                test_only_ids.add(d.id)
                test_only_hits.append({"kind": d.kind, "name": d.name, "file": d.file, "line": d.line, "reason": f"transitive-r{rnd}"})

    for name, dlist in sorted(decls_by_name.items()):
        if len(dlist) <= 1 or any(d.is_protocol_req or d.is_override or is_witness(d) for d in dlist):
            continue
        if name in script_occ:
            continue
        any_bench_decl = any(d.file.startswith("Sources/Apps/QWBenchKernels/") for d in dlist)
        ext_src = [
            (f, l) for f, l in src_occ.get(name, [])
            if (any_bench_decl or not f.startswith("Sources/Apps/QWBenchKernels/"))
            and not any(is_self(d, f, l) for d in dlist)
            and not any(x.id in dead_or_test for x in decls_by_file[f] if x.line <= l <= x.body_end)
        ]
        if not ext_src:
            t_cnt = len(test_occ.get(name, set()))
            if t_cnt == 0:
                for d in dlist:
                    dead_hits.append({"kind": d.kind, "name": name, "file": d.file, "line": d.line, "reason": "dup-group"})
            elif check_test_only and not any(is_test_seam(d) for d in dlist):
                for d in dlist:
                    test_only_hits.append({"kind": d.kind, "name": name, "file": d.file, "line": d.line, "reason": "dup-group"})

    return {"dead_swift": dead_hits, "test_only_swift": test_only_hits}


def strip_js(src: str, strip_strings: bool) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        if src[i:i + 2] == "//":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif src[i:i + 2] == "/*":
            out.append("  ")
            i += 2
            while i < n and src[i:i + 2] != "*/":
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append("  ")
                i += 2
        elif src[i] in ("'", '"', "`"):
            q = src[i]
            out.append(" " if strip_strings else q)
            i += 1
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    out.append("  " if strip_strings else src[i:i + 2])
                    i += 2
                elif strip_strings and q == "`" and src[i:i + 2] == "${":
                    out.append("  ")
                    i += 2
                    depth = 1
                    while i < n and depth > 0:
                        if src[i] == "{":
                            depth += 1
                        elif src[i] == "}":
                            depth -= 1
                            if depth == 0:
                                out.append(" ")
                                i += 1
                                break
                        out.append(src[i])
                        i += 1
                else:
                    out.append(("\n" if src[i] == "\n" else " ") if strip_strings else src[i])
                    i += 1
            if i < n:
                out.append(" " if strip_strings else src[i])
                i += 1
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def scan_webui(root: Path, check_test_only: bool) -> Dict[str, list]:
    res_dir = root / "Sources/Apps/QWServer/Resources"
    if not res_dir.exists():
        return {"dead_js": [], "test_only_js": [], "dead_css": []}
    js_files = gather_files(root, ["Sources/Apps/QWServer/Resources/js"], (".js",))
    css_files = gather_files(root, ["Sources/Apps/QWServer/Resources/css"], (".css",))
    html_files = gather_files(root, ["Sources/Apps/QWServer/Resources"], (".html",))
    swift_srv = gather_files(root, ["Sources/Apps/QWServer"], (".swift",))
    swift_tests = gather_files(root, ["Tests"], (".swift",))

    js_raw = {str(p.relative_to(root)): p.read_text(encoding="utf-8", errors="replace") for p in js_files}
    js_nocomment = {k: strip_js(v, strip_strings=False) for k, v in js_raw.items()}
    js_stripped = {k: strip_js(v, strip_strings=True) for k, v in js_raw.items()}
    html_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in html_files)
    swift_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in swift_srv)
    tests_text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in swift_tests)

    js_fn_re = re.compile(
        r"(?:^|\s)(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\("
        r"|(?:^|\s)(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>)"
        r"|(?:window|globalThis)\.([A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*=>)"
    )
    js_occ: Dict[str, List[Tuple[str, int]]] = collections.defaultdict(list)
    for rel, code in js_nocomment.items():
        for lineno, line in enumerate(code.splitlines(), 1):
            for m in IDENT_RE.finditer(line):
                js_occ[m.group(1)].append((rel, lineno))

    dead_js, test_only_js = [], []
    for rel, code in sorted(js_stripped.items()):
        for idx, line in enumerate(code.splitlines(), 1):
            for m in js_fn_re.finditer(line):
                name = m.group(1) or m.group(2) or m.group(3)
                if not name:
                    continue
                ext_js = [(f, l) for f, l in js_occ.get(name, []) if not (f == rel and l == idx)]
                pat = re.compile(r"\b" + re.escape(name) + r"\b")
                if not ext_js and not pat.search(html_text) and not pat.search(swift_text):
                    entry = {"name": name, "file": rel, "line": idx}
                    if pat.search(tests_text):
                        if check_test_only:
                            test_only_js.append(entry)
                    else:
                        dead_js.append(entry)

    css_classes: Dict[str, Tuple[str, int]] = {}
    css_ids: Dict[str, Tuple[str, int]] = {}
    for p in css_files:
        rel = str(p.relative_to(root))
        clean = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"),
                       p.read_text(encoding="utf-8", errors="replace"), flags=re.S)
        no_bodies, depth = [], 0
        for ch in clean:
            if ch == "{":
                depth += 1
                no_bodies.append(" ")
            elif ch == "}":
                depth = max(0, depth - 1)
                no_bodies.append(" ")
            else:
                no_bodies.append(("\n" if ch == "\n" else " ") if depth > 0 else ch)
        for lineno, line in enumerate("".join(no_bodies).splitlines(), 1):
            if line.strip().startswith("@"):
                continue
            for m in re.finditer(r"\.([A-Za-z_-][A-Za-z0-9_-]*)", line):
                css_classes.setdefault(m.group(1), (rel, lineno))
            for m in re.finditer(r"#([A-Za-z_-][A-Za-z0-9_-]*)", line):
                css_ids.setdefault(m.group(1), (rel, lineno))

    searchable = html_text + "\n" + "\n".join(js_nocomment.values()) + "\n" + swift_text
    dyn_prefixes = [re.escape(m.group(1)) for m in re.finditer(r"([A-Za-z_-][A-Za-z0-9_-]*)\$\{", searchable)]
    dyn_re = re.compile(r"^(?:" + "|".join(set(dyn_prefixes)) + r").+") if dyn_prefixes else None
    dead_css = []
    for prefix, mapping in ((".", css_classes), ("#", css_ids)):
        for sel, (rel, lineno) in sorted(mapping.items()):
            if not re.search(r"(?<![A-Za-z0-9_-])" + re.escape(sel) + r"(?![A-Za-z0-9_-])", searchable):
                if not (dyn_re and dyn_re.match(sel)):
                    dead_css.append({"selector": prefix + sel, "file": rel, "line": lineno})

    return {"dead_js": dead_js, "test_only_js": test_only_js, "dead_css": dead_css}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Qwegn Swift & WebUI dead-code gate.")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--check-test-only", action="store_true")
    parser.add_argument("--check-webui", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    root = args.repo_root.resolve()
    result = scan_swift(root, check_test_only=args.check_test_only)
    if args.check_webui:
        result.update(scan_webui(root, check_test_only=args.check_test_only))

    total = sum(len(v) for v in result.values())
    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        for h in result["dead_swift"]:
            print(f"DEAD [{h['kind']}] {h['name']} ({h['reason']}) @ {h['file']}:{h['line']}")
        for h in result["test_only_swift"]:
            print(f"TEST-ONLY [{h['kind']}] {h['name']} ({h['reason']}) @ {h['file']}:{h['line']}")
        for h in result.get("dead_js", []):
            print(f"DEAD-JS {h['name']} @ {h['file']}:{h['line']}")
        for h in result.get("test_only_js", []):
            print(f"TEST-ONLY-JS {h['name']} @ {h['file']}:{h['line']}")
        for h in result.get("dead_css", []):
            print(f"DEAD-CSS {h['selector']} @ {h['file']}:{h['line']}")
        print(f"dead_code: {total} violation(s)")

    return 1 if (args.strict and total > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
