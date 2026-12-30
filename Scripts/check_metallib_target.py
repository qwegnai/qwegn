#!/usr/bin/env python3
"""Verify compiled metallibs target macOS >= 26.2, NAX guards, and AGX M1-M5 codegen."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METALLIBS = (
    ROOT / "Sources" / "QWMetal" / "kernel.metallib",
    ROOT / "Sources" / "QWMetal" / "kernel_std.metallib",
)
M3_METALLIBS = (
    ROOT / "Sources" / "QWMetal" / "kernel_m3.metallib",
    ROOT / "Sources" / "QWMetal" / "kernel_m3_std.metallib",
)
MIN_TARGET = (26, 2)
M3_MIN_TARGET = (15, 0)
M3_MAX_TARGET_EXCL = (26, 0)
MAX_TGMEM_BYTES = 32_768
STRICT_CODEGEN_XCODE_MAJOR = 27
NAX_SYMBOL_RE = re.compile(r"__tensorops|BaseNAXFrag|cooperative_tensor")
BARRIER_CALL_RE = re.compile(r"\b(?:threadgroup_barrier|simdgroup_barrier)\s*\(([^)]*)\)")
CONST_BARRIER_ARG_RE = re.compile(
    r"^\s*(?:metal::)?mem_flags::(mem_threadgroup|mem_device|mem_none|mem_texture)"
    r"(?:\s*\|\s*(?:metal::)?mem_flags::(mem_threadgroup|mem_device|mem_none|mem_texture))*\s*$"
)
M3_AGX_ARCHS = ("applegpu_g13g", "applegpu_g14s", "applegpu_g15g", "applegpu_g16s")
M3_LOW_GPR_ARCHS = ("applegpu_g15g", "applegpu_g16s")
CEILINGS_PATH = ROOT / "Scripts" / "agx_codegen_ceilings.json"
_CEILINGS = json.loads(CEILINGS_PATH.read_text(encoding="utf-8"))
CRITICAL_KERNELS: tuple[str, ...] = tuple(_CEILINGS["CRITICAL_KERNELS"])
CRITICAL_CODEGEN_CEILINGS: dict[str, tuple[int, int, int]] = {
    k: (int(v[0]), int(v[1]), int(v[2])) for k, v in _CEILINGS["CRITICAL_CODEGEN_CEILINGS"].items()
}
M1_CODEGEN_CEILINGS: dict[str, tuple[int, int, int, int, int]] = {
    k: (int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4])) for k, v in _CEILINGS["M1_CODEGEN_CEILINGS"].items()
}
M2_CODEGEN_CEILINGS: dict[str, tuple[int, int, int, int, int]] = {
    k: (int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4])) for k, v in _CEILINGS["M2_CODEGEN_CEILINGS"].items()
}
M4_CODEGEN_CEILINGS: dict[str, tuple[int, int, int, int, int]] = {
    k: (int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4])) for k, v in _CEILINGS["M4_CODEGEN_CEILINGS"].items()
}
M5_AGX_ARCHS: tuple[tuple[str, str, bool], ...] = (
    ("applegpu_g17g", "26.2", False),
    ("applegpu_g17p", "26.2", False),
    ("applegpu_g17s", "26.2", False),
    ("applegpu_g17d", "27.0", True),
)
M6_AGX_ARCHS: tuple[tuple[str, str, bool], ...] = (
    ("applegpu_g18g", "27.0", True),
    ("applegpu_g18p", "27.0", True),
    ("applegpu_g18s", "27.0", True),
    ("applegpu_g18d", "27.0", True),
)
M5_CODEGEN_CEILINGS: dict[str, tuple[int, int, int, int]] = {
    k: (int(v[0]), int(v[1]), int(v[2]), int(v[3])) for k, v in _CEILINGS["M5_CODEGEN_CEILINGS"].items()
}
M5_SINGLE_ROW_KERNELS: tuple[str, ...] = tuple(_CEILINGS["M5_SINGLE_ROW_KERNELS"])
QW_FC_SINGLE_ROW_INDEX = 238
QW_FC_LOW_GPR_INDEX = 241
QW_FC_ROW_BUCKET_INDEX = 243


@dataclass(frozen=True)
class MetallibFunc:
    name: str
    priv_off: int
    mod_off: int
    mod_size: int
    constants: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class KernelCodegenStats:
    name: str
    temp_regs: int
    shared_regs: int
    spill_bytes: int
    tgmem_bytes: int
    text_bytes: int = 0


def find_metal_tool(name: str, check_version: bool = True) -> list[str]:
    if check_version:
        probe = subprocess.run(["xcrun", "-sdk", "macosx", name, "--version"],
                               capture_output=True, text=True)
        if probe.returncode == 0:
            return ["xcrun", "-sdk", "macosx", name]
    else:
        probe = subprocess.run(["xcrun", "-sdk", "macosx", "--find", name],
                               capture_output=True, text=True)
        if probe.returncode == 0 and probe.stdout.strip() and Path(probe.stdout.strip()).is_file():
            return [probe.stdout.strip()]
    cryptex = sorted(Path("/private/var/run/com.apple.security.cryptexd/mnt").glob(
        f"com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/usr/bin/{name}"))
    if cryptex:
        if name == "metal":
            sdk = subprocess.run(["xcrun", "--sdk", "macosx", "--show-sdk-path"],
                                 capture_output=True, text=True, check=True).stdout.strip()
            return [str(cryptex[-1]), "-isysroot", sdk]
        return [str(cryptex[-1])]
    if not check_version:
        return []
    return ["xcrun", "-sdk", "macosx", name]


def check_metallib_platform(readobj: list[str], path: Path,
                            min_target: tuple[int, int] = MIN_TARGET,
                            max_excl: tuple[int, int] | None = None) -> str:
    if not path.is_file():
        raise RuntimeError(f"missing metallib: {path}")
    r = subprocess.run([*readobj, "--headers", str(path)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"metal-readobj failed for {path}:\n{r.stderr[:1000]}")
    maj_m = re.search(r"PlatformMajor:\s*(\d+)", r.stdout)
    min_m = re.search(r"PlatformMinor:\s*(\d+)", r.stdout)
    if not maj_m or not min_m:
        raise RuntimeError(f"could not parse PlatformMajor/Minor from {path}")
    target = (int(maj_m.group(1)), int(min_m.group(1)))
    if target < min_target:
        raise RuntimeError(
            f"{path} targets macOS {target[0]}.{target[1]}, must be >= {min_target[0]}.{min_target[1]}")
    if max_excl is not None and target >= max_excl:
        raise RuntimeError(
            f"{path} targets macOS {target[0]}.{target[1]}, Metal 3.2 library must be < {max_excl[0]}.{max_excl[1]}")
    return f"{path.name}: macOS {target[0]}.{target[1]}"


def check_m3_nax_free(path: Path) -> None:
    r = subprocess.run(["strings", "-a", str(path)], capture_output=True, text=True, check=True)
    hits = [line for line in r.stdout.splitlines() if NAX_SYMBOL_RE.search(line)]
    if hits:
        raise RuntimeError(f"{path.name} contains NAX tensor-op symbols: {hits[:3]}")


def check_negative_compile_guard(metal_cc: list[str]) -> None:
    src = '#include "mlx/backend/metal/kernels/steel/gemm/nax.h"\nkernel void k() {}\n'
    with tempfile.TemporaryDirectory(prefix="qwg-nax-guard-") as td:
        tmp = Path(td)
        m_path = tmp / "guard.metal"
        a_path = tmp / "guard.air"
        m_path.write_text(src, encoding="utf-8")
        r = subprocess.run(
            [*metal_cc, "-std=metal4.0", "-mmacosx-version-min=26.0",
             "-ISources/QWMetal", "-ISources/QWMetal/include", "-c", str(m_path), "-o", str(a_path)],
            cwd=ROOT, capture_output=True, text=True,
        )
        if r.returncode == 0:
            raise RuntimeError("NAX header compiled under -mmacosx-version-min=26.0 without failing")
        if "require -mmacosx-version-min=26.2" not in r.stderr:
            raise RuntimeError(f"unexpected NAX guard error under 26.0:\n{r.stderr[:1000]}")


def check_mpp_source_guards(metal_dir: Path | None = None) -> int:
    metal_dir = metal_dir or (ROOT / "Sources" / "QWMetal")
    checked = 0
    missing: list[str] = []
    plural_scope: list[str] = []
    for ext in ("*.metal", "*.metalh", "*.h"):
        for path in sorted(metal_dir.rglob(ext)):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "execution_simdgroups<" in strip_metal_comments(text):
                plural_scope.append(str(path))
            if "MetalPerformancePrimitives.h" not in text:
                continue
            checked += 1
            if "__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__" not in text or "260200" not in text:
                missing.append(str(path))
    if missing:
        raise RuntimeError(
            "NAX/MPP files missing macOS 26.2 (#error < 260200) guard: " + ", ".join(missing))
    if plural_scope:
        raise RuntimeError(
            "NAX/MPP files using execution_simdgroups<N> (silent-zero underlaunch hazard): "
            + ", ".join(plural_scope))
    return checked


def strip_metal_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def check_constant_barrier_flags() -> int:
    metal_dir = ROOT / "Sources" / "QWMetal"
    checked = 0
    bad: list[str] = []
    for ext in ("*.metal", "*.metalh", "*.h"):
        for path in sorted(metal_dir.rglob(ext)):
            clean = strip_metal_comments(path.read_text(encoding="utf-8", errors="ignore"))
            for m in BARRIER_CALL_RE.finditer(clean):
                checked += 1
                if not CONST_BARRIER_ARG_RE.match(m.group(1)):
                    line = clean[:m.start()].count("\n") + 1
                    bad.append(f"{path.relative_to(ROOT)}:{line} -> {m.group(0).strip()}")
    if bad:
        raise RuntimeError(
            "Apple7-Apple9 AGX backends crash MTLCompilerService on non-constant barrier flags:\n  "
            + "\n  ".join(bad[:10])
        )
    return checked


def parse_metallib_sections(text: str) -> tuple[int, int, list[MetallibFunc]]:
    """Parse MODULE_LIST offset, PRIVATE_METADATA size, and functions + FCs."""
    priv_m = re.search(r"Name:\s*PRIVATE_METADATA\s*\n(?:[^\n]*\n){0,2}\s*Size:\s*(0x[0-9a-fA-F]+|\d+)", text)
    mod_m = re.search(r"Name:\s*MODULE_LIST\s*\n(?:[^\n]*\n){0,3}\s*Offset:\s*(0x[0-9a-fA-F]+|\d+)", text)
    if not priv_m or not mod_m:
        raise RuntimeError("could not locate PRIVATE_METADATA or MODULE_LIST in metal-readobj output")
    priv_size = int(priv_m.group(1), 0)
    mod_list_off = int(mod_m.group(1), 0)

    fn_re = re.compile(
        r"Function\s*\{\s*"
        r"(?:[^\n]*\n)*?\s*Name:\s*(\S+)\s*\n"
        r"(?:[^\n]*\n)*?\s*PrivateMetadataOffset:\s*(0x[0-9a-fA-F]+|\d+)\s*\n"
        r"(?:[^\n]*\n)*?\s*ModuleOffset:\s*(0x[0-9a-fA-F]+|\d+)\s*\n"
        r"(?:[^\n]*\n)*?\s*ModuleSize:\s*(0x[0-9a-fA-F]+|\d+)",
    )
    raw_funcs = [
        (m.group(1), int(m.group(2), 0), int(m.group(3), 0), int(m.group(4), 0))
        for m in fn_re.finditer(text)
    ]

    pub_sec = text.split("Name: PUBLIC_METADATA", 1)
    fcs_per_func: list[tuple[tuple[str, str, int], ...]] = []
    if len(pub_sec) > 1:
        pub_body = pub_sec[1].split("Name: PRIVATE_METADATA", 1)[0]
        fc_re = re.compile(
            r"FunctionConstant\s*\{\s*"
            r"Name:\s*(\S+)\s*\n\s*"
            r"Type:\s*(\S+)[^\n]*\n\s*"
            r"Index:\s*(\d+)"
        )
        for blk in pub_body.split("PublicMetadata {")[1:]:
            consts = tuple(
                (cm.group(1), cm.group(2), int(cm.group(3)))
                for cm in fc_re.finditer(blk)
            )
            fcs_per_func.append(consts)

    funcs: list[MetallibFunc] = []
    for idx, (name, priv_off, mod_off, mod_size) in enumerate(raw_funcs):
        consts = fcs_per_func[idx] if idx < len(fcs_per_func) else ()
        funcs.append(MetallibFunc(name=name, priv_off=priv_off, mod_off=mod_off,
                                  mod_size=mod_size, constants=consts))
    return mod_list_off, priv_size, funcs


def fc_specialization_entry(name: str, dtype: str, index: int,
                            overrides: dict[int, object] | None = None) -> dict[str, object]:
    up = dtype.upper()
    if "BOOL" in up:
        vtype, val = "ConstantBool", False
    elif "FLOAT" in up:
        vtype, val = "ConstantFloat", 0.0
    elif "UINT" in up:
        vtype = "ConstantUInt"
        val = 0 if "ROW_BUCKET" in name else (2 if "KV_MODE" in name else (128 if ("HEAD_DIM" in name or "KV_ROW" in name) else (4 if "BITS" in name else 1)))
    else:
        vtype, val = "ConstantInt", 0
    if overrides and index in overrides:
        val = overrides[index]
    return {
        "id_type": "FunctionConstantIndex",
        "id": {"data": index},
        "value_type": vtype,
        "value": {"data": val},
    }


def _fb_u32(buf: bytes, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0]


def _fb_i32(buf: bytes, off: int) -> int:
    return struct.unpack_from("<i", buf, off)[0]


def _fb_u16(buf: bytes, off: int) -> int:
    return struct.unpack_from("<H", buf, off)[0]


def _fb_slots(buf: bytes, table_off: int) -> tuple[int, list[int]]:
    vt_off = table_off - _fb_i32(buf, table_off)
    vt_len = _fb_u16(buf, vt_off)
    slots = [_fb_u16(buf, vt_off + 4 + 2 * k) for k in range((vt_len - 4) // 2)]
    return table_off, slots


def _fb_subtable(buf: bytes, table_off: int, slot_off: int) -> tuple[int, list[int]] | None:
    if slot_off == 0:
        return None
    field_off = table_off + slot_off
    sub_off = field_off + _fb_u32(buf, field_off)
    return _fb_slots(buf, sub_off)


def parse_metal_tt_binary(blob: bytes) -> list[KernelCodegenStats]:
    """Extract per-kernel GPR, spill, and threadgroup memory metrics from metal-tt output."""
    stats: list[KernelCodegenStats] = []
    pos = 0
    while True:
        idx = blob.find(b"\xcf\xfa\xed\xfe", pos)
        if idx < 0:
            break
        pos = idx + 4
        if idx + 32 > len(blob):
            continue
        ncmds = _fb_u32(blob, idx + 16)
        p = idx + 32
        gpu_md = b""
        ld_md = b""
        text_bytes = 0
        for _ in range(ncmds):
            if p + 8 > len(blob):
                break
            cmd, cmdsize = struct.unpack_from("<II", blob, p)
            if cmdsize < 8 or p + cmdsize > len(blob):
                break
            if cmd == 0x19 and cmdsize >= 72:
                nsects = _fb_u32(blob, p + 64)
                sp = p + 72
                for _ in range(nsects):
                    if sp + 80 > p + cmdsize:
                        break
                    sect = blob[sp : sp + 16].split(b"\0", 1)[0]
                    sseg = blob[sp + 16 : sp + 32].split(b"\0", 1)[0]
                    _, ssize, soff = struct.unpack_from("<QQI", blob, sp + 32)
                    if sseg == b"__GPU_METADATA" and ssize > 0 and idx + soff + ssize <= len(blob):
                        gpu_md = blob[idx + soff : idx + soff + ssize]
                    elif sseg == b"__GPU_LD_MD" and ssize > 0 and idx + soff + ssize <= len(blob):
                        ld_md = blob[idx + soff : idx + soff + ssize]
                    elif sseg == b"__TEXT" and sect == b"__text":
                        text_bytes += int(ssize)
                    sp += 80
            p += cmdsize
        if not gpu_md or not ld_md:
            continue

        ro, rslots = _fb_slots(gpu_md, _fb_u32(gpu_md, 0))
        sub = _fb_subtable(gpu_md, ro, rslots[0]) if rslots else None
        if not sub:
            continue
        so, sslots = sub
        def read_u32(slot_idx: int) -> int:
            return _fb_u32(gpu_md, so + sslots[slot_idx]) if slot_idx < len(sslots) and sslots[slot_idx] else 0

        lro, lrslots = _fb_slots(ld_md, _fb_u32(ld_md, 0))
        lsub = _fb_subtable(ld_md, lro, lrslots[0]) if lrslots else None
        name = "<unknown>"
        if lsub and len(lsub[1]) > 7 and lsub[1][7]:
            str_field = lsub[0] + lsub[1][7]
            str_off = str_field + _fb_u32(ld_md, str_field)
            slen = _fb_u32(ld_md, str_off)
            name = ld_md[str_off + 4 : str_off + 4 + slen].decode("utf-8", errors="replace")

        stats.append(KernelCodegenStats(
            name=name,
            temp_regs=read_u32(0),
            shared_regs=read_u32(1),
            spill_bytes=read_u32(14),
            tgmem_bytes=read_u32(28),
            text_bytes=text_bytes,
        ))
    return stats


def build_hi_fc_metallib(m3_bytes: bytes, mod_list_off: int, funcs: list[MetallibFunc],
                         metal_cc: list[str], metallib_tool: list[str], tmp: Path) -> Path:
    """Slice hi-offset FC AIR modules and pad tail with dummy kernels to avoid applegpu-nt offset bug."""
    airs: list[Path] = []
    for i, fn in enumerate(funcs):
        air = tmp / f"hi_{i}.air"
        air.write_bytes(m3_bytes[mod_list_off + fn.mod_off : mod_list_off + fn.mod_off + fn.mod_size])
        airs.append(air)
    n_pad = len(funcs) + 6
    pad_src = "#include <metal_stdlib>\n" + "".join(f"kernel void _qwg_pad_{i}() {{}}\n" for i in range(n_pad))
    pad_metal = tmp / "_qwg_pad.metal"
    pad_air = tmp / "_qwg_pad.air"
    pad_metal.write_text(pad_src, encoding="utf-8")
    subprocess.run([*metal_cc, "-std=metal3.2", "-mmacosx-version-min=15.0",
                    "-c", str(pad_metal), "-o", str(pad_air)], check=True, capture_output=True)
    out_lib = tmp / "hi_padded.metallib"
    subprocess.run([*metallib_tool, *[str(a) for a in airs], str(pad_air), "-o", str(out_lib)],
                   check=True, capture_output=True)
    return out_lib


def compute_agx_cache_key(m3_lib: Path, full: bool, script_path: Path = Path(__file__),
                          toolchain_id: str = "") -> str:
    h = hashlib.sha256()
    h.update(b"full" if full else b"critical")
    if toolchain_id:
        h.update(toolchain_id.encode("utf-8"))
    h.update(m3_lib.read_bytes())
    h.update(script_path.read_bytes())
    if CEILINGS_PATH.is_file():
        h.update(CEILINGS_PATH.read_bytes())
    return h.hexdigest()[:16]


def detect_toolchain_id() -> str:
    xb = subprocess.run(["xcodebuild", "-version"], capture_output=True, text=True)
    sdk = subprocess.run(["xcrun", "--sdk", "macosx", "--show-sdk-build-version"],
                         capture_output=True, text=True)
    return f"{xb.stdout.strip()}|{sdk.stdout.strip()}"


def compute_target_check_cache_key(full: bool, toolchain_id: str,
                                   script_path: Path = Path(__file__)) -> str | None:
    libs = [*METALLIBS, *M3_METALLIBS]
    if any(not p.is_file() for p in libs):
        return None
    h = hashlib.sha256()
    h.update(b"full" if full else b"critical")
    h.update(toolchain_id.encode("utf-8"))
    h.update(script_path.read_bytes())
    if CEILINGS_PATH.is_file():
        h.update(CEILINGS_PATH.read_bytes())
    for p in libs:
        h.update(p.name.encode("utf-8"))
        h.update(hashlib.sha256(p.read_bytes()).digest())
    metal_dir = ROOT / "Sources" / "QWMetal"
    for ext in ("*.metal", "*.metalh", "*.h"):
        for p in sorted(metal_dir.rglob(ext)):
            h.update(p.relative_to(ROOT).as_posix().encode("utf-8"))
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def detect_xcode_major() -> int | None:
    r = subprocess.run(["xcodebuild", "-version"], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    m = re.search(r"Xcode\s+(\d+)", r.stdout)
    return int(m.group(1)) if m else None


def effective_ceiling(max_r: int, max_spill: int, max_tg: int, strict_regs: bool) -> tuple[int, int, int]:
    """Keep exact Xcode 27+ bounds; allow bounded reg/spill headroom on Xcode <27."""
    if strict_regs:
        return max_r, max_spill, max_tg
    return min(128, max_r + 16), max(max_spill * 2, 1024), max_tg


def _supports_tt_arch(tt: list[str], metal_cc: list[str], arch: str, min_os: str, tmp: Path) -> bool:
    """Return True if host metal-tt supports compiling a minimal kernel for (arch, min_os)."""
    metallib_tool = find_metal_tool("metallib", check_version=False)
    if not metallib_tool:
        return False
    src, air, lib, cfg, out = (tmp / f"_probe_{arch}.{e}" for e in ("metal", "air", "metallib", "mtlp-json", "bin"))
    src.write_text("#include <metal_stdlib>\nkernel void _p() {}\n", encoding="utf-8")
    if subprocess.run([*metal_cc, "-std=metal3.2", "-mmacosx-version-min=15.0", "-c", str(src), "-o", str(air)],
                      capture_output=True).returncode != 0:
        return False
    if subprocess.run([*metallib_tool, str(air), "-o", str(lib)], capture_output=True).returncode != 0:
        return False
    cfg.write_text(json.dumps({
        "libraries": {"paths": [{"label": "p0", "path": str(lib)}]},
        "pipelines": {"compute_pipelines": [{"compute_function": "alias:p0#_p"}]},
    }), encoding="utf-8")
    return subprocess.run([*tt, "-disable-disk-cache", "-arch", arch, "-macos-version-min", min_os, str(cfg), "-o", str(out)],
                          capture_output=True).returncode == 0


def _write_mtlp_cfg(libs: list[dict[str, object]], hi_names: set[str],
                    fn_list: list[MetallibFunc], cfg: Path,
                    fc_overrides: dict[int, object] | None = None) -> None:
    pipelines, spec_libs, spec_idx = [], [], 0
    for fn in fn_list:
        lib_lbl = "lib1" if fn.name in hi_names else "lib0"
        if fn.constants:
            spec_lbl = f"spec_{spec_idx}"
            spec_idx += 1
            spec_libs.append({
                "label": spec_lbl,
                "function": f"alias:{lib_lbl}#{fn.name}",
                "constant_values": [fc_specialization_entry(cn, ct, ci, fc_overrides) for cn, ct, ci in fn.constants],
            })
            pipelines.append({"compute_function": f"alias:{spec_lbl}#{fn.name}"})
        else:
            pipelines.append({"compute_function": f"alias:{lib_lbl}#{fn.name}"})
    libs_obj: dict[str, object] = {"paths": libs}
    if spec_libs:
        libs_obj["specialized_functions"] = spec_libs
    cfg.write_text(json.dumps({"libraries": libs_obj, "pipelines": {"compute_pipelines": pipelines}}), encoding="utf-8")


def _compile_mtlp_arch(tt: list[str], lib_name: str, cfg: Path, out: Path,
                       arch: str, min_os: str) -> list[KernelCodegenStats]:
    r = subprocess.run([*tt, "-disable-disk-cache", "-arch", arch, "-macos-version-min", min_os,
                        str(cfg), "-o", str(out)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"AGX backend codegen failed for {lib_name} on {arch} ({min_os}):\n{r.stderr[:1200]}")
    return parse_metal_tt_binary(out.read_bytes())


def _run_metal_tt_pass(tt: list[str], m3_lib: Path, libs: list[dict[str, object]],
                       hi_names: set[str], fn_list: list[MetallibFunc], tmp: Path,
                       cfg_name: str, fc_overrides: dict[int, object] | None = None,
                       archs: tuple[tuple[str, str], ...] | None = None) -> list[tuple[str, list[KernelCodegenStats]]]:
    cfg = tmp / cfg_name
    _write_mtlp_cfg(libs, hi_names, fn_list, cfg, fc_overrides)
    target_archs = archs or tuple((a, "15.0") for a in M3_AGX_ARCHS)
    with ThreadPoolExecutor(max_workers=len(target_archs)) as pool:
        return list(pool.map(lambda s: (s[0], _compile_mtlp_arch(tt, m3_lib.name, cfg, tmp / f"{cfg_name}_{s[0]}.bin", s[0], s[1])), target_archs))


def compute_fn_air_hashes(m3_bytes: bytes, mod_list_off: int, funcs: list[MetallibFunc]) -> dict[str, str]:
    mod_hashes: dict[tuple[int, int], str] = {}
    out: dict[str, str] = {}
    for fn in funcs:
        span = (fn.mod_off, fn.mod_size)
        mh = mod_hashes.get(span)
        if mh is None:
            mh = hashlib.sha256(m3_bytes[mod_list_off + fn.mod_off : mod_list_off + fn.mod_off + fn.mod_size]).hexdigest()[:24]
            mod_hashes[span] = mh
        if fn.constants:
            ch = hashlib.sha256(repr(fn.constants).encode("utf-8")).hexdigest()[:8]
            out[fn.name] = f"{mh}_{ch}"
        else:
            out[fn.name] = mh
    return out


def fn_tt_cache_key(arch: str, min_os: str, fc_overrides: dict[int, object] | None,
                    fn_name: str, air_hash: str) -> str:
    fc_str = "-" if not fc_overrides else ",".join(f"{k}={fc_overrides[k]!r}" for k in sorted(fc_overrides))
    return f"{arch}|{min_os}|{fc_str}|{fn_name}|{air_hash}"


def load_tt_fn_cache(cache_path: Path) -> dict[str, KernelCodegenStats]:
    if not cache_path.is_file():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return {k: KernelCodegenStats(k.split("|", 4)[3], int(v[0]), int(v[1]), int(v[2]), int(v[3]), int(v[4]))
                for k, v in raw.items() if isinstance(v, list) and len(v) == 5}
    except (OSError, ValueError, TypeError):
        return {}


def save_tt_fn_cache(cache_path: Path, entries: dict[str, KernelCodegenStats]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = cache_path.with_suffix(f".{os.getpid()}.tmp")
    payload = {k: [s.temp_regs, s.shared_regs, s.spill_bytes, s.tgmem_bytes, s.text_bytes] for k, s in entries.items()}
    tmp_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp_p.replace(cache_path)


def check_m3_agx_backend_codegen(m3_lib: Path, readobj: list[str], metal_cc: list[str],
                                  full: bool = False, force: bool = False) -> str:
    tt = find_metal_tool("metal-tt", check_version=False)
    if not tt:
        return "metal-tt unavailable (skipped)"
    metallib_tool = find_metal_tool("metallib", check_version=False)
    cache_dir = ROOT / ".build" / "metallib_cache"
    toolchain_id = detect_toolchain_id()
    cache_key = compute_agx_cache_key(m3_lib, full=full, toolchain_id=toolchain_id)
    stamp = cache_dir / f"agx_tt_{cache_key}.ok"
    if not force and stamp.is_file():
        return f"AGX M1-M5 {'full' if full else 'critical'} cache hit ({cache_key})"

    sec_out = subprocess.run([*readobj, "--sections", str(m3_lib)],
                             capture_output=True, text=True, check=True).stdout
    mod_list_off, priv_size, all_funcs = parse_metallib_sections(sec_out)
    by_name = {f.name: f for f in all_funcs}
    targets = all_funcs if full else [by_name[n] for n in CRITICAL_KERNELS if n in by_name]
    m1_targets = [by_name[n] for n in M1_CODEGEN_CEILINGS if n in by_name]
    m2_targets = [by_name[n] for n in M2_CODEGEN_CEILINGS if n in by_name]
    m4_targets = [by_name[n] for n in M4_CODEGEN_CEILINGS if n in by_name]
    m5_targets = all_funcs if full else [by_name[n] for n in M5_CODEGEN_CEILINGS if n in by_name]
    m5_srow = [by_name[n] for n in M5_SINGLE_ROW_KERNELS if n in by_name]
    if not targets:
        raise RuntimeError(f"no target kernels found in {m3_lib.name}")

    all_needed = list({f.name: f for f in [*targets, *m1_targets, *m2_targets, *m4_targets, *m5_targets, *m5_srow]}.values())
    m3_bytes = m3_lib.read_bytes()
    air_hashes = compute_fn_air_hashes(m3_bytes, mod_list_off, all_needed)
    thash = hashlib.sha256(toolchain_id.encode("utf-8")).hexdigest()[:12]
    fn_cache_path = cache_dir / f"tt_fn_v1_{thash}.json"
    fn_cache = {} if force else load_tt_fn_cache(fn_cache_path)

    xcode_major = detect_xcode_major()
    strict_regs = xcode_major is None or xcode_major >= STRICT_CODEGEN_XCODE_MAJOR
    violations: list[str] = []

    with tempfile.TemporaryDirectory(prefix="qwg-agx-tt-") as td:
        tmp = Path(td)
        m5_archs = tuple((a, v) for a, v, opt in M5_AGX_ARCHS if not opt or _supports_tt_arch(tt, metal_cc, a, v, tmp))
        m6_archs = tuple((a, v) for a, v, opt in M6_AGX_ARCHS if not opt or _supports_tt_arch(tt, metal_cc, a, v, tmp))
        all_m56 = m5_archs + m6_archs
        is_96_gpr = lambda name: re.search(r"g\d+p$", name) is not None
        m12_archs = tuple((a, "15.0") for a in M3_AGX_ARCHS if a not in M3_LOW_GPR_ARCHS)
        m34_archs = tuple((a, "15.0") for a in M3_LOW_GPR_ARCHS)
        m56_128 = tuple(a for a in all_m56 if not is_96_gpr(a[0]))
        m56_96 = tuple(a for a in all_m56 if is_96_gpr(a[0]))

        passes: list[tuple[str, list[MetallibFunc], dict[int, object] | None, tuple[tuple[str, str], ...]]] = [
            ("crit_128", targets, None, m12_archs),
            ("crit_96", targets, {QW_FC_LOW_GPR_INDEX: True}, m34_archs),
            ("m1_128", m1_targets, {QW_FC_SINGLE_ROW_INDEX: True}, m12_archs),
            ("m1_96", m1_targets, {QW_FC_SINGLE_ROW_INDEX: True, QW_FC_LOW_GPR_INDEX: True}, m34_archs),
            ("m2_128", m2_targets, {QW_FC_ROW_BUCKET_INDEX: 2}, m12_archs),
            ("m2_96", m2_targets, {QW_FC_ROW_BUCKET_INDEX: 2, QW_FC_LOW_GPR_INDEX: True}, m34_archs),
            ("m4_128", m4_targets, {QW_FC_ROW_BUCKET_INDEX: 4}, m12_archs),
            ("m4_96", m4_targets, {QW_FC_ROW_BUCKET_INDEX: 4, QW_FC_LOW_GPR_INDEX: True}, m34_archs),
            ("m5_128", m5_targets, None, m56_128),
            ("m5_96", m5_targets, {QW_FC_LOW_GPR_INDEX: True}, m56_96),
            ("m5_m2", m2_targets, {QW_FC_ROW_BUCKET_INDEX: 2}, m56_128),
            ("m5_m4", m4_targets, {QW_FC_ROW_BUCKET_INDEX: 4}, m56_128),
            ("m5_srow", m5_srow, {QW_FC_SINGLE_ROW_INDEX: True}, all_m56),
        ]

        missing_by_ctx: dict[tuple[str, str, str], tuple[dict[int, object] | None, dict[str, MetallibFunc]]] = {}
        for _, fn_list, fcs, p_archs in passes:
            if not fn_list or not p_archs:
                continue
            fc_id = "-" if not fcs else ",".join(f"{k}={fcs[k]!r}" for k in sorted(fcs))
            for arch, min_os in p_archs:
                for fn in fn_list:
                    ck = fn_tt_cache_key(arch, min_os, fcs, fn.name, air_hashes[fn.name])
                    if ck not in fn_cache:
                        ctx = (arch, min_os, fc_id)
                        if ctx not in missing_by_ctx:
                            missing_by_ctx[ctx] = (fcs, {})
                        missing_by_ctx[ctx][1][fn.name] = fn

        if missing_by_ctx:
            uncached_all = {fn.name: fn for _, (_, fmap) in missing_by_ctx.items() for fn in fmap.values()}
            hi_fc_funcs = [f for f in uncached_all.values() if f.constants and f.priv_off >= (priv_size // 2)]
            hi_names = {f.name for f in hi_fc_funcs}
            libs: list[dict[str, object]] = [{"label": "lib0", "path": str(m3_lib.resolve())}]
            if hi_fc_funcs:
                if not metallib_tool:
                    raise RuntimeError("metallib tool required for hi-offset FC slicing")
                hi_lib = build_hi_fc_metallib(m3_bytes, mod_list_off, hi_fc_funcs, metal_cc, metallib_tool, tmp)
                libs.append({"label": "lib1", "path": str(hi_lib.resolve())})

            jobs: list[tuple[int, str, str, dict[int, object] | None, list[MetallibFunc]]] = [
                (idx, arch, min_os, fcs, list(fmap.values()))
                for idx, ((arch, min_os, _), (fcs, fmap)) in enumerate(missing_by_ctx.items())
            ]

            def run_job(job: tuple[int, str, str, dict[int, object] | None, list[MetallibFunc]]) -> tuple[str, str, dict[int, object] | None, list[KernelCodegenStats]]:
                j_idx, arch, min_os, fcs, j_fns = job
                cfg_p = tmp / f"job_{j_idx}.mtlp-json"
                out_p = tmp / f"job_{j_idx}.bin"
                _write_mtlp_cfg(libs, hi_names, j_fns, cfg_p, fcs)
                return arch, min_os, fcs, _compile_mtlp_arch(tt, m3_lib.name, cfg_p, out_p, arch, min_os)

            workers = min(len(jobs), max(1, os.cpu_count() or 8))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for arch, min_os, fcs, compiled in pool.map(run_job, jobs):
                    for ks in compiled:
                        if ks.name in air_hashes:
                            fn_cache[fn_tt_cache_key(arch, min_os, fcs, ks.name, air_hashes[ks.name])] = ks
            save_tt_fn_cache(fn_cache_path, fn_cache)

        def gather(fn_list: list[MetallibFunc], fcs: dict[int, object] | None,
                   p_archs: tuple[tuple[str, str], ...]) -> list[tuple[str, list[KernelCodegenStats]]]:
            res: list[tuple[str, list[KernelCodegenStats]]] = []
            for arch, min_os in p_archs:
                stats = [fn_cache[ck] for fn in fn_list
                         if (ck := fn_tt_cache_key(arch, min_os, fcs, fn.name, air_hashes[fn.name])) in fn_cache]
                res.append((arch, stats))
            return res

        for arch, kstats in [*gather(targets, None, m12_archs), *gather(targets, {QW_FC_LOW_GPR_INDEX: True}, m34_archs)]:
            for ks in kstats:
                if ks.tgmem_bytes > MAX_TGMEM_BYTES:
                    violations.append(f"{arch} {ks.name}: threadgroup memory {ks.tgmem_bytes} B > {MAX_TGMEM_BYTES} B")
                if ks.name in CRITICAL_CODEGEN_CEILINGS:
                    max_r, max_spill, max_tg = effective_ceiling(*CRITICAL_CODEGEN_CEILINGS[ks.name], strict_regs)
                    if ks.temp_regs > max_r or ks.spill_bytes > max_spill or ks.tgmem_bytes > max_tg:
                        violations.append(f"{arch} {ks.name}: codegen regression ({ks.temp_regs}r/{ks.spill_bytes}spill/{ks.tgmem_bytes}tg > {max_r}r/{max_spill}spill/{max_tg}tg)")

        for ceilings, tag, base_fcs, fn_list in (
            (M1_CODEGEN_CEILINGS, "m1", {QW_FC_SINGLE_ROW_INDEX: True}, m1_targets),
            (M2_CODEGEN_CEILINGS, "m2", {QW_FC_ROW_BUCKET_INDEX: 2}, m2_targets),
            (M4_CODEGEN_CEILINGS, "m4", {QW_FC_ROW_BUCKET_INDEX: 4}, m4_targets),
        ):
            for arch, kstats in [*gather(fn_list, base_fcs, m12_archs), *gather(fn_list, {**base_fcs, QW_FC_LOW_GPR_INDEX: True}, m34_archs)]:
                is_m12 = arch in ("applegpu_g13g", "applegpu_g14s")
                for ks in kstats:
                    r12, s12, r34, s34, tg = ceilings[ks.name]
                    max_r, max_spill, max_tg = effective_ceiling(*((r12, s12) if is_m12 else (r34, s34)), tg, strict_regs)
                    if ks.temp_regs > max_r or ks.spill_bytes > max_spill or ks.tgmem_bytes > max_tg:
                        violations.append(f"{arch} {ks.name}#{tag}: codegen regression ({ks.temp_regs}r/{ks.spill_bytes}spill/{ks.tgmem_bytes}tg > {max_r}r/{max_spill}spill/{max_tg}tg)")

        for arch, kstats in [*gather(m5_targets, None, m56_128), *gather(m5_targets, {QW_FC_LOW_GPR_INDEX: True}, m56_96)]:
            for ks in kstats:
                if ks.tgmem_bytes > MAX_TGMEM_BYTES:
                    violations.append(f"{arch} {ks.name}: threadgroup memory {ks.tgmem_bytes} B > {MAX_TGMEM_BYTES} B")
                if ks.name in M5_CODEGEN_CEILINGS:
                    base_r, sp128, sp96, tg = M5_CODEGEN_CEILINGS[ks.name]
                    max_r, max_sp, max_tg = effective_ceiling(base_r, sp96 if is_96_gpr(arch) else sp128, tg, strict_regs)
                    if ks.temp_regs > max_r or ks.spill_bytes > max_sp or ks.tgmem_bytes > max_tg:
                        violations.append(f"{arch} {ks.name}: M5 codegen regression ({ks.temp_regs}r/{ks.spill_bytes}spill/{ks.tgmem_bytes}tg > {max_r}r/{max_sp}spill/{max_tg}tg)")

        for tag, fcs, b_ceilings, b_targets in (
            ("m2", {QW_FC_ROW_BUCKET_INDEX: 2}, M2_CODEGEN_CEILINGS, m2_targets),
            ("m4", {QW_FC_ROW_BUCKET_INDEX: 4}, M4_CODEGEN_CEILINGS, m4_targets),
        ):
            for arch, kstats in gather(b_targets, fcs, m56_128):
                for ks in kstats:
                    _, _, r128, s128, tg = b_ceilings[ks.name]
                    max_r, max_sp, max_tg = effective_ceiling(min(126, r128 + 30), s128, tg, strict_regs)
                    if ks.spill_bytes > max_sp or ks.tgmem_bytes > max_tg:
                        violations.append(f"{arch} {ks.name}#{tag}: M5 bucket regression ({ks.temp_regs}r/{ks.spill_bytes}spill/{ks.tgmem_bytes}tg > {max_r}r/{max_sp}spill/{max_tg}tg)")

        for arch, kstats in gather(m5_srow, {QW_FC_SINGLE_ROW_INDEX: True}, all_m56):
            max_r = 96 if is_96_gpr(arch) else (126 if strict_regs else 128)
            max_sp = 0 if strict_regs else 1024
            for ks in kstats:
                if ks.spill_bytes > max_sp or ks.temp_regs > max_r:
                    violations.append(f"{arch} {ks.name}#srow: M5 decode codegen regression ({ks.temp_regs}r/{ks.spill_bytes}spill > {max_r}r/{max_sp}spill)")

    if violations:
        raise RuntimeError("\n".join(violations))

    cache_dir.mkdir(parents=True, exist_ok=True)
    stamp.write_text(f"{len(targets)}+{len(m1_targets)}m1+{len(m5_targets)}m5 ok\n", encoding="utf-8")
    return (
        f"AGX M1-M4 + {len(m5_archs)}x M5 + {len(m6_archs)}x M6 {'full' if full else 'critical'} verified "
        f"({len(targets)}+{len(m1_targets)}m1 kernels)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify metallib platform targets and AGX codegen.")
    parser.add_argument("--full", action="store_true", help="Compile all kernel_m3 kernels across M1-M4.")
    parser.add_argument("--force", action="store_true", help="Bypass cached target-check stamp.")
    args = parser.parse_args(argv)
    full = args.full or (os.environ.get("QW_METALLIB_TT_FULL") == "1")
    force = args.force or (os.environ.get("QW_FORCE_METALLIB") == "1")

    cache_dir = ROOT / ".build" / "metallib_cache"
    top_key = compute_target_check_cache_key(full=full, toolchain_id=detect_toolchain_id())
    top_stamp = cache_dir / f"target_check_{top_key}.ok" if top_key else None
    if not force and top_stamp is not None and top_stamp.is_file():
        print(top_stamp.read_text(encoding="utf-8").strip())
        return 0

    readobj = find_metal_tool("metal-readobj")
    metal_cc = find_metal_tool("metal")
    summaries = [check_metallib_platform(readobj, lib) for lib in METALLIBS]
    for lib in M3_METALLIBS:
        summaries.append(check_metallib_platform(readobj, lib, M3_MIN_TARGET, M3_MAX_TARGET_EXCL))
        check_m3_nax_free(lib)
    check_negative_compile_guard(metal_cc)
    guarded = check_mpp_source_guards()
    barriers = check_constant_barrier_flags()
    agx_summary = check_m3_agx_backend_codegen(M3_METALLIBS[0], readobj, metal_cc, full=full, force=force)
    msg = (
        f"metallib target: PASS ({', '.join(summaries)}; 26.0 guard + {guarded} MPP files + "
        f"{barriers} constant barriers; {agx_summary})"
    )
    if top_stamp is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        top_stamp.write_text(msg + "\n", encoding="utf-8")
    print(msg)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
