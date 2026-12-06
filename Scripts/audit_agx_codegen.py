#!/usr/bin/env python3
"""Offline AGX codegen auditor: 56 KiB TG cliffs, 16 KiB I-cache, spills, and NAX archives."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Scripts"))
import check_metallib_target as cmt  # noqa: E402

# Hardware per-core TG SRAM = 57,344 B (56 KiB); cliffs at floor(57344 / K).
TG_SRAM_CLIFFS: tuple[tuple[int, str], ...] = (
    (28672, "2->1 TG/core (-50%)"),
    (19114, "3->2 TG/core (-33%)"),
    (14336, "4->3 TG/core (-25%)"),
    (11468, "5->4 TG/core (-20%)"),
    (9557, "6->5 TG/core (-17%)"),
)
G17_ICACHE_LOOP_BYTES = 15971


def find_near_tg_cliffs(
    stats: list[cmt.KernelCodegenStats], window_bytes: int = 2048
) -> list[tuple[cmt.KernelCodegenStats, int, int, str]]:
    """Return kernels sitting within `window_bytes` above a 56 KiB/K TG SRAM cliff."""
    hits: list[tuple[cmt.KernelCodegenStats, int, int, str]] = []
    for ks in stats:
        for limit, impact in TG_SRAM_CLIFFS:
            if limit < ks.tgmem_bytes <= limit + window_bytes:
                hits.append((ks, limit, ks.tgmem_bytes - limit, impact))
                break
    hits.sort(key=lambda item: (item[2], item[0].name))
    return hits


def audit_m3_metallib(m3_lib: Path, archs: tuple[tuple[str, str, dict | None], ...], filter_sub: str) -> dict:
    readobj = cmt.find_metal_tool("metal-readobj", check_version=False)
    metal_cc = cmt.find_metal_tool("metal")
    metallib_tool = cmt.find_metal_tool("metallib", check_version=False)
    tt = cmt.find_metal_tool("metal-tt", check_version=False)
    if not (readobj and metal_cc and tt):
        raise RuntimeError("metal-readobj, metal, and metal-tt are required")
    sec_out = subprocess.run([*readobj, "--sections", str(m3_lib)], capture_output=True, text=True, check=True).stdout
    mod_off, priv_sz, funcs = cmt.parse_metallib_sections(sec_out)
    if filter_sub:
        funcs = [f for f in funcs if filter_sub in f.name]
    if not funcs:
        raise RuntimeError(f"no functions matching '{filter_sub}' in {m3_lib.name}")
    hi_fc = [f for f in funcs if f.constants and f.priv_off >= (priv_sz // 2)]
    hi_names = {f.name for f in hi_fc}

    with tempfile.TemporaryDirectory(prefix="qwg-agx-audit-") as td:
        tmp = Path(td)
        libs = [{"label": "lib0", "path": str(m3_lib.resolve())}]
        if hi_fc:
            if not metallib_tool:
                raise RuntimeError("metallib tool required for hi-offset FC slicing")
            hi_lib = cmt.build_hi_fc_metallib(m3_lib.read_bytes(), mod_off, hi_fc, metal_cc, metallib_tool, tmp)
            libs.append({"label": "lib1", "path": str(hi_lib.resolve())})

        def run_one(spec: tuple[str, str, dict | None]) -> tuple[str, list[cmt.KernelCodegenStats]]:
            arch, min_os, fcs = spec
            res = cmt._run_metal_tt_pass(tt, m3_lib, libs, hi_names, funcs, tmp, f"audit_{arch}.mtlp-json",
                                         fcs, archs=((arch, min_os),))
            return res[0]

        with ThreadPoolExecutor(max_workers=len(archs)) as pool:
            return dict(pool.map(run_one, archs))


def audit_nax_archive(nax_lib: Path, nax_json: Path, filter_sub: str) -> list[cmt.KernelCodegenStats]:
    helper = ROOT / "Scripts" / "dump_nax_archive.swift"
    with tempfile.TemporaryDirectory(prefix="qwg-nax-arc-") as td:
        out_arc = Path(td) / "nax.mtlarc"
        cmd = ["xcrun", "swift", str(helper), str(nax_lib), str(nax_json), str(out_arc)]
        if filter_sub:
            cmd.append(filter_sub)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"dump_nax_archive.swift failed:\n{r.stderr.strip()}")
        if r.stdout.strip():
            print(r.stdout.strip())
        return cmt.parse_metal_tt_binary(out_arc.read_bytes())


def print_report(label: str, stats: list[cmt.KernelCodegenStats], top: int) -> None:
    spills = sorted([k for k in stats if k.spill_bytes > 0], key=lambda k: k.spill_bytes, reverse=True)
    cliffs = find_near_tg_cliffs(stats)
    big = sorted([k for k in stats if k.text_bytes > G17_ICACHE_LOOP_BYTES], key=lambda k: k.text_bytes, reverse=True)
    print(f"=== {label}: {len(stats)} kernels | spills={len(spills)} | near_56KiB_tg={len(cliffs)} | >16KiB_text={len(big)} ===")
    for k in spills[:top]:
        print(f"  SPILL  {k.name:48s} {k.spill_bytes:5d}B  {k.temp_regs:3d}r  tg={k.tgmem_bytes:5d}B  text={k.text_bytes:6d}B")
    for k, limit, over, impact in cliffs[:top]:
        print(f"  CLIFF  {k.name:48s} tg={k.tgmem_bytes:5d}B (+{over:4d}B > {limit}B) {impact}  {k.temp_regs:3d}r")
    for k in big[:top]:
        print(f"  ICACHE {k.name:48s} text={k.text_bytes:6d}B  {k.temp_regs:3d}r  spill={k.spill_bytes:4d}B")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit AGX spills, 56 KiB TG cliffs, 16 KiB text size, and NAX archives.")
    parser.add_argument("--m3", action="store_true", help="Audit kernel_m3.metallib via metal-tt (g13g/g15g/g17s).")
    parser.add_argument("--nax", action="store_true", help="Audit NAX kernels via MTLBinaryArchive on bare-metal Apple10+.")
    parser.add_argument("--filter", default="", help="Substring filter on kernel names.")
    parser.add_argument("--top", type=int, default=15, help="Rows per section (default: 15).")
    parser.add_argument("--json-out", type=Path, help="Optional JSON dump path.")
    args = parser.parse_args(argv)
    if not args.m3 and not args.nax:
        args.m3 = True

    out_payload: dict[str, list[dict]] = {}
    if args.m3:
        m3_archs = (
            ("applegpu_g13g", "15.0", None),
            ("applegpu_g15g", "15.0", {cmt.QW_FC_LOW_GPR_INDEX: True}),
            ("applegpu_g17s", "26.2", None),
        )
        by_arch = audit_m3_metallib(cmt.M3_METALLIBS[0], m3_archs, args.filter)
        for arch, stats in by_arch.items():
            print_report(f"m3/{arch}", stats, args.top)
            out_payload[f"m3/{arch}"] = [vars(s) for s in stats]
    if args.nax:
        nax_stats = audit_nax_archive(cmt.METALLIBS[0], ROOT / "Scripts" / "nax_kernels.json", args.filter)
        print_report("nax/host_apple10+", nax_stats, args.top)
        out_payload["nax/host"] = [vars(s) for s in nax_stats]
    if args.json_out:
        args.json_out.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
