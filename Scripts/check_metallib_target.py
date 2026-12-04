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
CRITICAL_KERNELS = (
    "qwg_lsa_select_blocks",
    "qwg_lsa_select_finalize",
    "qwg_gdn_prefill_regres",
    "qwg_gdn_recurrent",
    "qwg_gdn_recurrent_k4",
    "qwg_gdn_recurrent_batch_k4",
    "qwg_gdn_recurrent_rows",
    "qwg_gdn_recurrent_rows_k4",
    "qwg_gdn_recurrent_f32",
    "qwg_gdn_recurrent_rows_f32",
    "qwg_head_argmax_fin",
    "qwg_head_argmax_fin_variational",
    "qwg_head_argmax_batched_fin",
    "qwg_moe_route",
    "qwg_moe_route_decode",
    "qwg_moe_span_ids",
    "qwg_mla_absorb_q",
    "qwg_mla_proj_uv_mma",
    "qwg_mla_proj_uv_mma_sub2",
    "qwg_mla_sparse_attn",
    "qwg_mla_sparse_attn_mma",
    "qwg_mla_sparse_attn_mma_split",
    "qwg_mla_dsa_sparse_attn_mma",
    "qwg_mla_dsa_sparse_attn_mma_split",
    "qwg_hca_attn_mma",
    "qwg_hca_vha_invrope",
    "qwg_hca_grouped_wo_a_mma",
    "qwg_hca_grouped_wo_a_mma_sub2",
    "qwg_hca_grouped_wo_a_gemv",
    "qwg_hca_grouped_wo_a_gemv_sub2",
    "qwg_hca_grouped_wo_a_gemv_mr",
    "qwg_hca_grouped_wo_a_gemv_mr_sub2",
    "qwg_gated_rmsnorm_f16",
    "qwg_gated_rmsnorm_sandwich_residual_f16",
    "qwg_gated_stage_h_g1_f16",
    "qwg_dflash_gated_rmsnorm",
    "qwg_dflash_gated_rmsnorm_sandwich",
    "qwg_attn_prefill_paged_mma_pair",
    "qwg_attn_prefill_paged_mma_sparse_pair_hd128",
    "qwg_attn_prefill_sink_rel_mma_f16",
    "qwg_attn_decode_general",
    "qwg_attn_sparse_gated_split_f32",
    "qwg_attn_sparse_gated_split_f16",
    "qwg_attn_sparse_gated_split_q8",
    "qwg_attn_sparse_gated_split_q4",
    "qwg_attn_sparse_gated_nax_combine",
    "qwg_mbsa_select_blocks_tiled32_mma",
    "qwg_mbsa_prefill_paged_mma_f16",
    "qwg_mbsa_prefill_paged_mma_q8",
    "qwg_mbsa_prefill_paged_mma_q4",
    "qwg_vis_flash_attn_f16",
    "qwg_gemv_shvq4_g32_dx_h16_t4",
    "qwg_qsa_scores",
    "qwg_qsa_scores_tiled",
    "qwg_qsa_scores_mat",
    "qwg_qsa_topk_radix",
    "qwg_ple_vq2_gather",
    "qwg_ple_fused_gate_norm",
    "qwg_hc_norm_down_inject_aq8_g32_f32",
    "qwg_hc_up_mix_h32_aq8_g32_f32",
)
# Per-kernel AGX M1-M4 ceilings: (max_temp_regs, max_spill_bytes, max_tgmem_bytes).
CRITICAL_CODEGEN_CEILINGS: dict[str, tuple[int, int, int]] = {
    "qwg_lsa_select_blocks": (33, 48, 10796),
    "qwg_lsa_select_finalize": (40, 48, 17968),
    "qwg_gdn_prefill_regres": (76, 0, 0),
    "qwg_gdn_recurrent": (59, 0, 8196),
    "qwg_gdn_recurrent_k4": (71, 0, 8196),
    "qwg_gdn_recurrent_batch_k4": (71, 0, 8196),
    "qwg_gdn_recurrent_rows": (71, 0, 8192),
    "qwg_gdn_recurrent_rows_k4": (71, 0, 8192),
    "qwg_gdn_recurrent_f32": (69, 0, 8212),
    "qwg_gdn_recurrent_rows_f32": (93, 0, 8212),
    "qwg_head_argmax_fin": (13, 0, 256),
    "qwg_head_argmax_fin_variational": (16, 0, 404),
    "qwg_head_argmax_batched_fin": (16, 0, 256),
    "qwg_moe_route": (20, 0, 8576),
    "qwg_moe_route_decode": (26, 48, 6164),
    "qwg_moe_span_ids": (8, 0, 8192),
    "qwg_mla_absorb_q": (65, 0, 12288),
    "qwg_mla_proj_uv_mma": (80, 0, 15360),
    "qwg_mla_proj_uv_mma_sub2": (80, 0, 15360),
    "qwg_mla_sparse_attn": (96, 0, 20528),
    "qwg_mla_sparse_attn_mma": (87, 0, 19392),
    "qwg_mla_sparse_attn_mma_split": (92, 0, 19392),
    "qwg_mla_dsa_sparse_attn_mma": (90, 0, 21696),
    "qwg_mla_dsa_sparse_attn_mma_split": (94, 0, 21696),
    "qwg_hca_attn_mma": (73, 0, 19392),
    "qwg_hca_vha_invrope": (28, 0, 9216),
    "qwg_hca_grouped_wo_a_mma": (80, 0, 15360),
    "qwg_hca_grouped_wo_a_mma_sub2": (80, 0, 15360),
    "qwg_hca_grouped_wo_a_gemv": (80, 0, 5120),
    "qwg_hca_grouped_wo_a_gemv_sub2": (76, 0, 5120),
    "qwg_hca_grouped_wo_a_gemv_mr": (92, 0, 12288),
    "qwg_hca_grouped_wo_a_gemv_mr_sub2": (88, 0, 12288),
    "qwg_gated_rmsnorm_f16": (56, 0, 640),
    "qwg_gated_rmsnorm_sandwich_residual_f16": (60, 0, 640),
    "qwg_gated_stage_h_g1_f16": (20, 0, 16384),
    "qwg_dflash_gated_rmsnorm": (41, 0, 20672),
    "qwg_dflash_gated_rmsnorm_sandwich": (40, 0, 20672),
    "qwg_attn_prefill_paged_mma_pair": (76, 0, 16384),
    "qwg_attn_prefill_paged_mma_sparse_pair_hd128": (89, 0, 8704),
    "qwg_attn_prefill_sink_rel_mma_f16": (96, 16, 10880),
    "qwg_attn_decode_general": (41, 0, 8256),
    "qwg_attn_sparse_gated_split_f32": (67, 0, 8192),
    "qwg_attn_sparse_gated_split_f16": (67, 0, 8192),
    "qwg_attn_sparse_gated_split_q8": (67, 0, 8192),
    "qwg_attn_sparse_gated_split_q4": (67, 0, 8192),
    "qwg_attn_sparse_gated_nax_combine": (32, 0, 0),
    "qwg_mbsa_select_blocks_tiled32_mma": (56, 0, 13252),
    "qwg_mbsa_prefill_paged_mma_f16": (89, 0, 8192),
    "qwg_mbsa_prefill_paged_mma_q8": (89, 0, 8192),
    "qwg_mbsa_prefill_paged_mma_q4": (89, 0, 8192),
    "qwg_vis_flash_attn_f16": (94, 0, 14976),
    "qwg_gemv_shvq4_g32_dx_h16_t4": (95, 0, 0),
}
# Per-kernel #m1 (FC238=True) AGX ceilings: (max_r_m12, max_spill_m12, max_r_m34, max_spill_m34, max_tg).
M1_CODEGEN_CEILINGS: dict[str, tuple[int, int, int, int, int]] = {
    "qwg_gemv_shvq4_g32_dx_h16_t4": (92, 0, 86, 0, 0),
    "qwg_gemv_q4g_f32_v4": (104, 0, 90, 0, 1024),
    "qwg_gemv_q4g_f32_v4_am": (104, 0, 87, 0, 256),
    "qwg_gemv_aq4_g32_f32_v4": (84, 0, 83, 0, 1024),
    "qwg_gemv_shvq4_g32_f32_v4": (108, 0, 96, 16, 1024),
    "qwg_moe_compact_q4g_gateup_f32": (108, 0, 89, 0, 512),
    "qwg_moe_compact_q4g_down_f32": (124, 0, 96, 48, 0),
    "qwg_moe_compact_shvq4_g32_gateup_f32": (64, 0, 64, 0, 512),
    "qwg_moe_compact_shvq3_g64_down_f32": (108, 0, 96, 144, 2048),
}
M5_AGX_ARCHS: tuple[tuple[str, str, bool], ...] = (
    ("applegpu_g17g", "26.2", False),
    ("applegpu_g17p", "26.2", False),
    ("applegpu_g17s", "26.2", False),
    ("applegpu_g17d", "27.0", True),
)
# Per-kernel AGX M5 ceilings: (max_temp_regs, max_spill_128gpr, max_spill_g17p, max_tgmem).
M5_CODEGEN_CEILINGS: dict[str, tuple[int, int, int, int]] = {
    "qwg_attn_decode_general": (48, 0, 0, 8256),
    "qwg_attn_decode_general_q8": (50, 0, 0, 8256),
    "qwg_attn_decode_general_q4": (48, 0, 0, 8256),
    "qwg_attn_decode_general_hd128": (48, 0, 0, 4160),
    "qwg_attn_decode_general_hd128_q8": (50, 0, 0, 4160),
    "qwg_attn_decode_general_hd128_q4": (48, 0, 0, 4160),
    "qwg_attn_decode_general_shared_hd128_m2": (60, 0, 0, 4096),
    "qwg_attn_decode_combine_general": (32, 0, 0, 0),
    "qwg_attn_decode_combine_batched_general": (32, 0, 0, 0),
    "qwg_dflash_mla_attn": (104, 0, 32, 14400),
    "qwg_gdn_prefill_solve": (40, 528, 528, 9344),
    "qwg_gemv_aq3_g64_dx_h16_gdn_inproj_t4": (108, 0, 48, 0),
    "qwg_gemv_aq4_g32_dx_h16_t4": (104, 0, 32, 0),
    "qwg_gemv_aq2_g32_dx_h16_t4": (125, 0, 0, 0),
    "qwg_gemv_aq4_g64_silu_pair_dx_h16": (114, 0, 80, 640),
    "qwg_gemv_shvq4_g64_silu_pair_dx_h16": (108, 0, 48, 640),
    "qwg_gemv_shvq15_g64_silu_pair_dx_h16": (105, 0, 48, 640),
    "qwg_moe_gateup_shvq15_g64_f32_r1": (126, 48, 144, 512),
    "qwg_moe_compact_shvq15_g64_gateup_f32": (126, 96, 224, 512),
    "qwg_moe_compact_shvq4_g32_gateup_f32": (126, 48, 144, 512),
    "qwg_dspine_refine_scores": (96, 0, 0, 0),
    "qwg_dspine_refine_scores_sub2": (96, 0, 0, 0),
}
M5_SINGLE_ROW_KERNELS: tuple[str, ...] = (
    "qwg_gemv_aq4_g32_dx_h16_t4",
    "qwg_gemv_aq2_g32_dx_h16_t4",
    "qwg_gemv_aq4_g64_silu_pair_dx_h16",
    "qwg_gemv_shvq4_g64_silu_pair_dx_h16",
    "qwg_gemv_shvq15_g64_silu_pair_dx_h16",
    "qwg_moe_gateup_shvq15_g64_f32_r1",
    "qwg_moe_compact_shvq15_g64_gateup_f32",
    "qwg_moe_compact_shvq4_g32_gateup_f32",
)
QW_FC_SINGLE_ROW_INDEX = 238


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


def check_mpp_source_guards() -> int:
    metal_dir = ROOT / "Sources" / "QWMetal"
    checked = 0
    missing: list[str] = []
    for ext in ("*.metal", "*.metalh"):
        for path in sorted(metal_dir.rglob(ext)):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "MetalPerformancePrimitives.h" not in text:
                continue
            checked += 1
            if "__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__" not in text or "260200" not in text:
                missing.append(str(path.relative_to(ROOT)))
    if missing:
        raise RuntimeError(
            "NAX/MPP files missing macOS 26.2 (#error < 260200) guard: " + ", ".join(missing))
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
        val = 128 if ("HEAD_DIM" in name or "KV_ROW" in name) else (4 if "BITS" in name else 1)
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
                    sseg = blob[sp + 16 : sp + 32].split(b"\0", 1)[0]
                    _, ssize, soff = struct.unpack_from("<QQI", blob, sp + 32)
                    if sseg == b"__GPU_METADATA" and ssize > 0 and idx + soff + ssize <= len(blob):
                        gpu_md = blob[idx + soff : idx + soff + ssize]
                    elif sseg == b"__GPU_LD_MD" and ssize > 0 and idx + soff + ssize <= len(blob):
                        ld_md = blob[idx + soff : idx + soff + ssize]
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


def compute_agx_cache_key(m3_lib: Path, full: bool, script_path: Path = Path(__file__)) -> str:
    h = hashlib.sha256()
    h.update(b"full" if full else b"critical")
    h.update(m3_lib.read_bytes())
    h.update(script_path.read_bytes())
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


def _run_metal_tt_pass(tt: list[str], m3_lib: Path, libs: list[dict[str, object]],
                       hi_names: set[str], fn_list: list[MetallibFunc], tmp: Path,
                       cfg_name: str, fc_overrides: dict[int, object] | None = None,
                       archs: tuple[tuple[str, str], ...] | None = None) -> list[tuple[str, list[KernelCodegenStats]]]:
    pipelines = []
    spec_libs = []
    spec_idx = 0
    for fn in fn_list:
        lib_lbl = "lib1" if fn.name in hi_names else "lib0"
        if fn.constants:
            spec_lbl = f"spec_{spec_idx}"
            spec_idx += 1
            spec_libs.append({
                "label": spec_lbl,
                "function": f"alias:{lib_lbl}#{fn.name}",
                "constant_values": [
                    fc_specialization_entry(cname, ctype, cidx, fc_overrides)
                    for cname, ctype, cidx in fn.constants
                ],
            })
            pipelines.append({"compute_function": f"alias:{spec_lbl}#{fn.name}"})
        else:
            pipelines.append({"compute_function": f"alias:{lib_lbl}#{fn.name}"})

    libs_obj: dict[str, object] = {"paths": libs}
    if spec_libs:
        libs_obj["specialized_functions"] = spec_libs
    cfg = tmp / cfg_name
    cfg.write_text(json.dumps({
        "libraries": libs_obj,
        "pipelines": {"compute_pipelines": pipelines},
    }), encoding="utf-8")

    target_archs = archs or tuple((a, "15.0") for a in M3_AGX_ARCHS)

    def compile_arch(spec: tuple[str, str]) -> tuple[str, list[KernelCodegenStats]]:
        arch, min_os = spec
        out = tmp / f"{cfg_name}_{arch}.bin"
        r = subprocess.run(
            [*tt, "-disable-disk-cache", "-arch", arch, "-macos-version-min", min_os,
             str(cfg), "-o", str(out)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"AGX backend codegen failed for {m3_lib.name} on {arch} ({min_os}):\n{r.stderr[:1200]}")
        return arch, parse_metal_tt_binary(out.read_bytes())

    with ThreadPoolExecutor(max_workers=len(target_archs)) as pool:
        return list(pool.map(compile_arch, target_archs))


def check_m3_agx_backend_codegen(m3_lib: Path, readobj: list[str], metal_cc: list[str],
                                  full: bool = False) -> str:
    tt = find_metal_tool("metal-tt", check_version=False)
    if not tt:
        return "metal-tt unavailable (skipped)"
    metallib_tool = find_metal_tool("metallib", check_version=False)
    cache_dir = ROOT / ".build" / "metallib_cache"
    cache_key = compute_agx_cache_key(m3_lib, full=full)
    stamp = cache_dir / f"agx_tt_{cache_key}.ok"
    if stamp.is_file():
        return f"AGX M1-M5 {'full' if full else 'critical'} cache hit ({cache_key})"

    sec_out = subprocess.run([*readobj, "--sections", str(m3_lib)],
                             capture_output=True, text=True, check=True).stdout
    mod_list_off, priv_size, all_funcs = parse_metallib_sections(sec_out)
    by_name = {f.name: f for f in all_funcs}
    targets = all_funcs if full else [by_name[n] for n in CRITICAL_KERNELS if n in by_name]
    m1_targets = [by_name[n] for n in M1_CODEGEN_CEILINGS if n in by_name]
    m5_targets = all_funcs if full else [by_name[n] for n in M5_CODEGEN_CEILINGS if n in by_name]
    m5_srow = [by_name[n] for n in M5_SINGLE_ROW_KERNELS if n in by_name]
    if not targets:
        raise RuntimeError(f"no target kernels found in {m3_lib.name}")

    all_needed = list({f.name: f for f in [*targets, *m1_targets, *m5_targets, *m5_srow]}.values())
    hi_fc_funcs = [f for f in all_needed if f.constants and f.priv_off >= (priv_size // 2)]
    hi_names = {f.name for f in hi_fc_funcs}

    xcode_major = detect_xcode_major()
    strict_regs = xcode_major is None or xcode_major >= STRICT_CODEGEN_XCODE_MAJOR
    violations: list[str] = []

    with tempfile.TemporaryDirectory(prefix="qwg-agx-tt-") as td:
        tmp = Path(td)
        libs = [{"label": "lib0", "path": str(m3_lib.resolve())}]
        if hi_fc_funcs:
            if not metallib_tool:
                raise RuntimeError("metallib tool required for hi-offset FC slicing")
            hi_lib = build_hi_fc_metallib(m3_lib.read_bytes(), mod_list_off, hi_fc_funcs,
                                          metal_cc, metallib_tool, tmp)
            libs.append({"label": "lib1", "path": str(hi_lib.resolve())})

        for arch, kstats in _run_metal_tt_pass(tt, m3_lib, libs, hi_names, targets, tmp, "agx_m3.mtlp-json"):
            for ks in kstats:
                if ks.tgmem_bytes > MAX_TGMEM_BYTES:
                    violations.append(
                        f"{arch} {ks.name}: threadgroup memory {ks.tgmem_bytes} B > {MAX_TGMEM_BYTES} B"
                    )
                if ks.name in CRITICAL_CODEGEN_CEILINGS:
                    max_r, max_spill, max_tg = effective_ceiling(*CRITICAL_CODEGEN_CEILINGS[ks.name], strict_regs)
                    if ks.temp_regs > max_r or ks.spill_bytes > max_spill or ks.tgmem_bytes > max_tg:
                        violations.append(
                            f"{arch} {ks.name}: codegen regression ({ks.temp_regs}r/{ks.spill_bytes}spill/{ks.tgmem_bytes}tg"
                            f" > {max_r}r/{max_spill}spill/{max_tg}tg)"
                        )

        if m1_targets:
            for arch, kstats in _run_metal_tt_pass(tt, m3_lib, libs, hi_names, m1_targets, tmp,
                                                   "agx_m3_m1.mtlp-json", {238: True}):
                is_m12 = arch in ("applegpu_g13g", "applegpu_g14s")
                for ks in kstats:
                    r12, s12, r34, s34, tg = M1_CODEGEN_CEILINGS[ks.name]
                    base_r, base_s = (r12, s12) if is_m12 else (r34, s34)
                    max_r, max_spill, max_tg = effective_ceiling(base_r, base_s, tg, strict_regs)
                    if ks.temp_regs > max_r or ks.spill_bytes > max_spill or ks.tgmem_bytes > max_tg:
                        violations.append(
                            f"{arch} {ks.name}#m1: codegen regression ({ks.temp_regs}r/{ks.spill_bytes}spill/{ks.tgmem_bytes}tg"
                            f" > {max_r}r/{max_spill}spill/{max_tg}tg)"
                        )

        m5_archs = tuple((a, v) for a, v, opt in M5_AGX_ARCHS if not opt or _supports_tt_arch(tt, metal_cc, a, v, tmp))
        m5_cfg = "agx_m3.mtlp-json" if len(m5_targets) == len(targets) and m5_targets == targets else "agx_m5.mtlp-json"
        for arch, kstats in _run_metal_tt_pass(tt, m3_lib, libs, hi_names, m5_targets, tmp, m5_cfg, archs=m5_archs):
            for ks in kstats:
                if ks.tgmem_bytes > MAX_TGMEM_BYTES:
                    violations.append(f"{arch} {ks.name}: threadgroup memory {ks.tgmem_bytes} B > {MAX_TGMEM_BYTES} B")
                if ks.name in M5_CODEGEN_CEILINGS:
                    base_r, sp128, sp96, tg = M5_CODEGEN_CEILINGS[ks.name]
                    base_s = sp96 if arch == "applegpu_g17p" else sp128
                    max_r, max_sp, max_tg = effective_ceiling(base_r, base_s, tg, strict_regs)
                    if ks.temp_regs > max_r or ks.spill_bytes > max_sp or ks.tgmem_bytes > max_tg:
                        violations.append(
                            f"{arch} {ks.name}: M5 codegen regression ({ks.temp_regs}r/{ks.spill_bytes}spill/{ks.tgmem_bytes}tg"
                            f" > {max_r}r/{max_sp}spill/{max_tg}tg)"
                        )

        if m5_srow:
            for arch, kstats in _run_metal_tt_pass(tt, m3_lib, libs, hi_names, m5_srow, tmp,
                                                   "agx_m5_srow.mtlp-json", {QW_FC_SINGLE_ROW_INDEX: True}, archs=m5_archs):
                max_r = 96 if arch == "applegpu_g17p" else (126 if strict_regs else 128)
                max_sp = 0 if strict_regs else 1024
                for ks in kstats:
                    if ks.spill_bytes > max_sp or ks.temp_regs > max_r:
                        violations.append(
                            f"{arch} {ks.name}#srow: M5 decode codegen regression ({ks.temp_regs}r/{ks.spill_bytes}spill > {max_r}r/{max_sp}spill)"
                        )

    if violations:
        raise RuntimeError("\n".join(violations))

    cache_dir.mkdir(parents=True, exist_ok=True)
    stamp.write_text(f"{len(targets)}+{len(m1_targets)}m1+{len(m5_targets)}m5 ok\n", encoding="utf-8")
    return (
        f"AGX M1-M4 + {len(m5_archs)}x M5 {'full' if full else 'critical'} verified "
        f"({len(targets)}+{len(m1_targets)}m1 kernels)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify metallib platform targets and AGX codegen.")
    parser.add_argument("--full", action="store_true", help="Compile all kernel_m3 kernels across M1-M4.")
    args = parser.parse_args(argv)
    full = args.full or (os.environ.get("QW_METALLIB_TT_FULL") == "1")

    readobj = find_metal_tool("metal-readobj")
    metal_cc = find_metal_tool("metal")
    summaries = [check_metallib_platform(readobj, lib) for lib in METALLIBS]
    for lib in M3_METALLIBS:
        summaries.append(check_metallib_platform(readobj, lib, M3_MIN_TARGET, M3_MAX_TARGET_EXCL))
        check_m3_nax_free(lib)
    check_negative_compile_guard(metal_cc)
    guarded = check_mpp_source_guards()
    barriers = check_constant_barrier_flags()
    agx_summary = check_m3_agx_backend_codegen(M3_METALLIBS[0], readobj, metal_cc, full=full)
    print(
        f"metallib target: PASS ({', '.join(summaries)}; 26.0 guard + {guarded} MPP files + "
        f"{barriers} constant barriers; {agx_summary})"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
