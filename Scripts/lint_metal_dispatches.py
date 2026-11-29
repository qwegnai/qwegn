#!/usr/bin/env python3
"""Static linter for Metal threadgroup dispatch widths across Sources/**/*.swift."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DISPATCH_CALL_RE = re.compile(
    r"\b(dispatch(?:Checked)?(?:Threadgroups|Threads))\s*\("
)
GUARD_TOKENS = (
    "clampedSimdThreads",
    "clampedPowerOfTwoThreads",
    "effectiveMaxThreadsPerThreadgroup",
    "maxTotalThreadsPerThreadgroup",
    "supportsGQA",
    "supportsPrefill",
    "supportsPrefillSparse",
)
MAX_SAFE_UNCLAMPED_TPTG = 256


def strip_swift_comments_and_strings(text: str) -> str:
    """Replace Swift comments and string literals with spaces while keeping newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    while i < n:
        ch = text[i]
        nxt = text[i : i + 2]
        if block_depth > 0:
            if nxt == "/*":
                block_depth += 1
                out.append("  ")
                i += 2
            elif nxt == "*/":
                block_depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if nxt == "//":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if nxt == "/*":
            block_depth = 1
            out.append("  ")
            i += 2
            continue
        if text[i : i + 3] == '"""':
            out.append("   ")
            i += 3
            while i < n:
                if text[i : i + 3] == '"""':
                    out.append("   ")
                    i += 3
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            continue
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                elif text[i] == '"':
                    out.append(" ")
                    i += 1
                    break
                else:
                    out.append("\n" if text[i] == "\n" else " ")
                    i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def extract_balanced_parens(text: str, open_idx: int) -> tuple[str, int]:
    """Return substring inside `(...)` starting at `open_idx` and closing index."""
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i
    return text[open_idx + 1 :], len(text)


def split_top_level_args(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, c in enumerate(text):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    parts.append(text[start:].strip())
    return parts


def split_top_level_ternary(expr: str) -> tuple[str, str, str] | None:
    """Split `cond ? a : b` at top level into `(cond, a, b)` if present."""
    depth = 0
    q_idx = -1
    for i, c in enumerate(expr):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif depth == 0:
            if c == "?" and q_idx < 0:
                q_idx = i
            elif c == ":" and q_idx >= 0:
                return expr[:q_idx].strip(), expr[q_idx + 1 : i].strip(), expr[i + 1 :].strip()
    return None


def extract_tptg_arg(call_args: str) -> str | None:
    """Extract the `threadsPerThreadgroup:` argument expression from a call."""
    m = re.search(r"\bthreadsPerThreadgroup\s*:\s*", call_args)
    if not m:
        return None
    i = m.end()
    depth = 0
    while i < len(call_args):
        c = call_args[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                break
            depth -= 1
        elif c == "," and depth == 0:
            break
        i += 1
    return call_args[m.end() : i].strip()


def parse_mtlsize_dims(expr: str) -> list[str] | None:
    m = re.match(r"^MTLSize\s*\(", expr.strip())
    if not m:
        return None
    inner, _ = extract_balanced_parens(expr.strip(), m.end() - 1)
    args = split_top_level_args(inner)
    dims: dict[str, str] = {}
    for arg in args:
        kv = arg.split(":", 1)
        if len(kv) == 2:
            dims[kv[0].strip()] = kv[1].strip()
    if all(k in dims for k in ("width", "height", "depth")):
        return [dims["width"], dims["height"], dims["depth"]]
    return None


def parse_int_literal(expr: str) -> int | None:
    s = expr.strip().replace("_", "")
    if re.fullmatch(r"\d+", s):
        return int(s)
    return None


def eval_safe_bounded_expr(expr: str) -> int | None:
    """Return a proven constant upper bound for literals, `min(...)`, and ternaries."""
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        inner, end_idx = extract_balanced_parens(s, 0)
        if end_idx == len(s) - 1:
            s = inner.strip()
        else:
            break
    lit = parse_int_literal(s)
    if lit is not None:
        return lit
    tern = split_top_level_ternary(s)
    if tern:
        b_true = eval_safe_bounded_expr(tern[1])
        b_false = eval_safe_bounded_expr(tern[2])
        if b_true is not None and b_false is not None:
            return max(b_true, b_false)
    m = re.fullmatch(r"min\s*\((.+)\)", s, flags=re.S)
    if m:
        parts = split_top_level_args(m.group(1))
        finite = [b for b in (eval_safe_bounded_expr(p) for p in parts) if b is not None]
        if finite:
            return min(finite)
    return None


def enclosing_context(clean: str, pos: int) -> str:
    """Return text from the nearest enclosing func/init header down to `pos`."""
    prefix = clean[:pos]
    matches = list(re.finditer(
        r"(?m)^\s*(?:public |internal |private |fileprivate |override |static |final )*(?:func |init\s*\()",
        prefix,
    ))
    start = matches[-1].start() if matches else max(0, pos - 4000)
    return clean[start:pos]


def extract_var_defs(ctx: str) -> dict[str, str]:
    """Collect single- or multi-line `let`/`var` bindings in `ctx`."""
    defs: dict[str, str] = {}
    lines = ctx.splitlines()
    i = 0
    while i < len(lines):
        m = re.search(r"\b(?:let|var)\s+([A-Za-z_]\w*)\b[^=\n]*=\s*(.+)$", lines[i])
        if not m:
            i += 1
            continue
        name = m.group(1)
        parts = [m.group(2).strip()]
        paren_bal = parts[0].count("(") - parts[0].count(")")
        j = i + 1
        while j < len(lines):
            nxt = lines[j].strip()
            if not nxt:
                break
            if paren_bal > 0 or nxt.startswith(("&&", "||", "?", ":", ".")):
                parts.append(nxt)
                paren_bal += nxt.count("(") - nxt.count(")")
                j += 1
            else:
                break
        defs[name] = " ".join(parts)
        i = j
    return defs


def find_pso_limit_aliases(ctx: str) -> set[str]:
    aliases: set[str] = set()
    for name, rhs in extract_var_defs(ctx).items():
        if "effectiveMaxThreadsPerThreadgroup" in rhs or "maxTotalThreadsPerThreadgroup" in rhs:
            aliases.add(name)
    return aliases


def active_conditions(ctx: str) -> list[tuple[str, str]]:
    """Return enclosing active `(if|guard|precondition, cond)` entries at end of `ctx`."""
    conds_by_depth: dict[int, list[tuple[str, str]]] = {0: []}
    depth = 0
    paren_depth = 0
    block_start = 0
    stmt_start = 0
    for i, c in enumerate(ctx):
        if c in "([":
            paren_depth += 1
        elif c in ")]":
            paren_depth = max(0, paren_depth - 1)
        elif c == "{":
            chunk = ctx[block_start:i]
            m_guard = re.search(r"\bguard\b([\s\S]*?)\belse\s*$", chunk)
            m_if = re.search(r"(?:^|\s)(?:else\s+)?if\b([\s\S]*)$", chunk)
            depth += 1
            conds_by_depth[depth] = []
            if m_guard:
                conds_by_depth.setdefault(depth - 1, []).append(("guard", " ".join(m_guard.group(1).split())))
            elif m_if:
                conds_by_depth[depth].append(("if", " ".join(m_if.group(1).split())))
            block_start = i + 1
            stmt_start = i + 1
        elif c == "}":
            conds_by_depth.pop(depth, None)
            depth = max(0, depth - 1)
            block_start = i + 1
            stmt_start = i + 1
        elif c in ";\n" and paren_depth == 0:
            stmt = " ".join(ctx[stmt_start:i].split())
            m_pre = re.match(r"^(?:precondition|assert)\s*\((.+)\)$", stmt)
            if m_pre:
                conds_by_depth.setdefault(depth, []).append(("precondition", m_pre.group(1).strip()))
            if c == ";" or (stmt and not stmt.endswith((",", "=", "&&", "||", "?", ":"))):
                stmt_start = i + 1
    active: list[tuple[str, str]] = []
    for d in sorted(conds_by_depth):
        active.extend(conds_by_depth[d])
    return active


def expand_cond_flags(cond: str, var_defs: dict[str, str]) -> str:
    """Inline positive Bool variable definitions from `ctx` into `cond`."""
    expanded = cond
    for _ in range(2):
        additions: list[str] = []
        for name, rhs in var_defs.items():
            if name in expanded and re.search(rf"(?<!\!)\b{re.escape(name)}\b", expanded):
                if rhs not in expanded:
                    additions.append(rhs)
        if not additions:
            break
        expanded = expanded + " && " + " && ".join(additions)
    return expanded


def split_top_level_clauses(cond: str) -> list[str]:
    """Split a condition string on top-level `,`, `&&`, and `||` (outside parens/brackets)."""
    clauses: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(cond)
    while i < n:
        c = cond[i]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth = max(0, depth - 1)
        elif depth == 0:
            if c == ",":
                clauses.append(cond[start:i].strip())
                start = i + 1
            elif cond[i : i + 2] in ("&&", "||"):
                clauses.append(cond[start:i].strip())
                start = i + 2
                i += 1
        i += 1
    clauses.append(cond[start:].strip())
    return [cl for cl in clauses if cl]


def condition_protects_expr(expr: str, ctx: str, active_conds: list[tuple[str, str]]) -> bool:
    """True iff an active condition in `ctx` explicitly bounds `expr` with a PSO ceiling."""
    var_defs = extract_var_defs(ctx)
    aliases = find_pso_limit_aliases(ctx)
    guard_terms = list(GUARD_TOKENS) + sorted(aliases)
    guard_pat = "|".join(re.escape(t) for t in guard_terms)
    norm_expr = " ".join(expr.split())
    lit = parse_int_literal(norm_expr)

    for _, raw_cond in active_conds:
        cond = expand_cond_flags(raw_cond, var_defs)
        for clause in split_top_level_clauses(cond):
            if not re.search(guard_pat, clause):
                continue
            if lit is not None:
                for m in re.finditer(rf"(?:{guard_pat})[^>]*?>=\s*(\d+)", clause):
                    if int(m.group(1)) >= lit:
                        return True
                for m in re.finditer(rf"(\d+)\s*<=[^<]*?(?:{guard_pat})", clause):
                    if int(m.group(1)) >= lit:
                        return True
                continue
            expr_vars = sorted(set(re.findall(r"\b[A-Za-z_]\w*\b", norm_expr)) - {"min", "max"})
            if re.search(rf"{re.escape(norm_expr)}\s*<=?\s*.*(?:{guard_pat})", clause):
                return True
            if re.search(rf"(?:{guard_pat}).*>=?\s*{re.escape(norm_expr)}", clause):
                return True
            if expr_vars and all(
                re.search(rf"\b{re.escape(v)}\b\s*<=?\s*.*(?:{guard_pat})", clause)
                or re.search(rf"(?:{guard_pat}).*>=?\s*\b{re.escape(v)}\b", clause)
                for v in expr_vars
            ):
                return True
    return False


def rhs_is_safe(rhs: str, ctx: str, full_clean: str) -> bool:
    if any(tok in rhs for tok in GUARD_TOKENS):
        return True
    dims = parse_mtlsize_dims(rhs)
    if dims is not None:
        bounds = [eval_safe_bounded_expr(d) for d in dims]
        if all(b is not None for b in bounds):
            return (bounds[0] * bounds[1] * bounds[2]) <= MAX_SAFE_UNCLAMPED_TPTG  # type: ignore[operator]
    bound = eval_safe_bounded_expr(rhs)
    if bound is not None and bound <= MAX_SAFE_UNCLAMPED_TPTG:
        return True
    tern = split_top_level_ternary(rhs)
    if tern:
        cond, b1, b2 = tern
        aliases = find_pso_limit_aliases(ctx)
        if any(tok in cond for tok in GUARD_TOKENS) or any(
            re.search(rf"\b{re.escape(a)}\b", cond) for a in aliases
        ):
            if parse_int_literal(b1) is not None and parse_int_literal(b2) is not None:
                return True
    call_m = re.match(r"^([A-Za-z_]\w*)\s*\(", rhs)
    if call_m:
        fn_name = call_m.group(1)
        fn_pat = re.compile(rf"\bfunc\s+{re.escape(fn_name)}\b[^{{]*\{{([\s\S]{{0,600}})\}}")
        fn_m = fn_pat.search(full_clean)
        if fn_m and any(tok in fn_m.group(1) for tok in GUARD_TOKENS):
            return True
    return False


def var_has_safe_binding(var_name: str, context: str, full_clean: str) -> bool:
    """Check whether `var_name` is bounded <= 256 or guarded in enclosing `context`."""
    decl_pat = re.compile(
        rf"\b(?:let|var)\s+{re.escape(var_name)}\b[^=\n]*=\s*([^\n]+(?:\n\s*\?[^\n]+)?)"
    )
    assign_pat = re.compile(
        rf"(?m)^\s*(?:self\.)?{re.escape(var_name)}\s*=\s*([^\n]+)"
    )
    found_local = False
    for pat in (decl_pat, assign_pat):
        matches = list(pat.finditer(context))
        if matches:
            found_local = True
            if not all(rhs_is_safe(" ".join(m.group(1).split()), context, full_clean) for m in matches):
                return False
    if found_local:
        return True
    if condition_protects_expr(var_name, context, active_conditions(context)):
        return True
    # Only immutable constant properties (`static let` / `self.<name> = <const <= 256>`)
    # may resolve across type scope; never scan `full_clean` for `guard` or local vars.
    const_pats = (
        re.compile(rf"\bstatic\s+let\s+{re.escape(var_name)}\b[^=\n]*=\s*([^\n]+)"),
        re.compile(rf"(?m)^\s*self\.{re.escape(var_name)}\s*=\s*([^\n]+)"),
    )
    prop_matches = [m for pat in const_pats for m in pat.finditer(full_clean)]
    if prop_matches and all(
        (b := eval_safe_bounded_expr(" ".join(m.group(1).split()))) is not None
        and b <= MAX_SAFE_UNCLAMPED_TPTG
        for m in prop_matches
    ):
        return True
    return False


def expr_is_safe(expr: str, ctx: str, full_clean: str) -> bool:
    if any(tok in expr for tok in GUARD_TOKENS):
        return True
    b = eval_safe_bounded_expr(expr)
    if b is not None and b <= MAX_SAFE_UNCLAMPED_TPTG:
        return True
    ident = expr.strip()
    if re.fullmatch(r"[A-Za-z_]\w*", ident):
        if var_has_safe_binding(ident, ctx, full_clean):
            return True
    call_m = re.match(r"^([A-Za-z_]\w*)\s*\(", ident)
    if call_m and rhs_is_safe(ident, ctx, full_clean):
        return True
    return condition_protects_expr(expr, ctx, active_conditions(ctx))


def check_swift_source(path: Path, text: str) -> list[str]:
    if path.as_posix() == "Sources/Foundation/QWHAL/QWHal+DispatchGuard.swift":
        return []
    clean = strip_swift_comments_and_strings(text)
    errs: list[str] = []
    for m in DISPATCH_CALL_RE.finditer(clean):
        open_idx = m.end() - 1
        call_args, _ = extract_balanced_parens(clean, open_idx)
        tptg = extract_tptg_arg(call_args)
        if not tptg:
            continue
        line = clean[: m.start()].count("\n") + 1
        if any(tok in tptg for tok in GUARD_TOKENS):
            continue
        ctx = enclosing_context(clean, m.start())
        dims = parse_mtlsize_dims(tptg)
        if dims is not None:
            bounds = [eval_safe_bounded_expr(d) for d in dims]
            if all(b is not None for b in bounds):
                prod = bounds[0] * bounds[1] * bounds[2]  # type: ignore[operator]
                if prod <= MAX_SAFE_UNCLAMPED_TPTG or expr_is_safe(str(prod), ctx, clean):
                    continue
                errs.append(
                    f"{path}:{line}: threadgroup {prod} > {MAX_SAFE_UNCLAMPED_TPTG} without PSO clamp/guard: {tptg}"
                )
                continue
            if all(expr_is_safe(d, ctx, clean) for d in dims):
                continue
            errs.append(f"{path}:{line}: dynamic threadgroup width without PSO ceiling guard: {tptg}")
            continue
        if expr_is_safe(tptg, ctx, clean):
            continue
        errs.append(f"{path}:{line}: unguarded threadgroup expression: {tptg}")
    return errs


def lint_directory(root: Path) -> list[str]:
    errs: list[str] = []
    sources_dir = root / "Sources"
    if not sources_dir.is_dir():
        return errs
    for path in sorted(sources_dir.rglob("*.swift")):
        rel = path.relative_to(root)
        if rel.parts[:2] == ("Sources", "QWMetal"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        errs.extend(check_swift_source(rel, text))
    return errs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lint Metal dispatch threadgroup sizes.")
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    errs = lint_directory(args.repo_root.resolve())
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        print(f"metal dispatches: {len(errs)} violation(s)", file=sys.stderr)
        return 1
    print("metal dispatches: PASS (0 violations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
