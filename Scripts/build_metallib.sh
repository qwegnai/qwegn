#!/usr/bin/env bash
# Build engine metallibs (Sources/QWMetal/*.metal -> kernel*.metallib).
# Uses per-file .air caching under .build/metallib_cache/air/ and LPT-sorted
# xargs -P parallelism across all uncached (variant, .metal) pairs.
# Set QW_METALLIB_PRIMARY_ONLY=1 in inner-loop dev runs to build kernel.metallib only.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--_compile-air" ]; then
  IFS='|' read -r air err std_flag min_macos src extra <<< "$2"
  cc_cmd=("$QW_METAL_BIN")
  if [ -n "${QW_METAL_ISYSROOT:-}" ]; then
    cc_cmd+=(-isysroot "$QW_METAL_ISYSROOT")
  fi
  for f in $extra; do
    cc_cmd+=("$f")
  done
  tmp_air="${air}.tmp.$$.$RANDOM"
  mkdir -p "$(dirname "$air")" "$(dirname "$err")"
  if "${cc_cmd[@]}" "-std=${std_flag}" "-mmacosx-version-min=${min_macos}" -O2 \
    -ISources/QWMetal -ISources/QWMetal/include -ISources/QWMetal/gdn \
    -c "$src" -o "$tmp_air" 2>"$err"; then
    mv -f "$tmp_air" "$air"
    rm -f "$err"
    exit 0
  else
    rm -f "$tmp_air"
    exit 1
  fi
fi

FORCE="${QW_FORCE_METALLIB:-0}"
PRIMARY_ONLY="${QW_METALLIB_PRIMARY_ONLY:-0}"
STRIP_NAX=0
OUT=""
STD_OUT=""
for arg in "$@"; do
  if [ "$arg" = "--force" ]; then
    FORCE=1
  elif [ "$arg" = "--strip-nax" ]; then
    STRIP_NAX=1
  elif [ -z "$OUT" ]; then
    OUT="$arg"
  elif [ -z "$STD_OUT" ]; then
    STD_OUT="$arg"
  fi
done

if [ "$STRIP_NAX" -eq 1 ]; then
  if [ -z "$OUT" ] || [ -z "$STD_OUT" ]; then
    echo "usage: Scripts/build_metallib.sh [--force] [--strip-nax <out_rot> <out_std>]" >&2
    exit 2
  fi
else
  OUT="${OUT:-Sources/QWMetal/kernel.metallib}"
  STD_OUT="${STD_OUT:-Sources/QWMetal/kernel_std.metallib}"
  M3_OUT="${QW_METALLIB_M3_OUT:-Sources/QWMetal/kernel_m3.metallib}"
  M3_STD_OUT="${QW_METALLIB_M3_STD_OUT:-Sources/QWMetal/kernel_m3_std.metallib}"
fi

METAL_MIN_MACOS="${QW_METAL_MIN_MACOS:-26.2}"
METAL3_MIN_MACOS="${QW_METAL3_MIN_MACOS:-15.0}"
CACHE_DIR="${QW_METALLIB_CACHE_DIR:-.build/metallib_cache}"
AIR_CACHE_DIR="$CACHE_DIR/air"

if xcrun -sdk macosx metal --version >/dev/null 2>&1; then
  METAL_BIN="$(xcrun -sdk macosx --find metal)"
  METAL_ISYSROOT="$(xcrun --sdk macosx --show-sdk-path)"
  METALLIB_LD=(xcrun -sdk macosx metallib)
  METAL_READOBJ=(xcrun -sdk macosx metal-readobj)
else
  CRYPTEX_BIN="$(ls -d /private/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-*/Metal.xctoolchain/usr/bin 2>/dev/null | tail -n 1)"
  METAL_ISYSROOT="$(xcrun --sdk macosx --show-sdk-path)"
  METAL_BIN="$CRYPTEX_BIN/metal"
  METALLIB_LD=("$CRYPTEX_BIN/metallib")
  METAL_READOBJ=("$CRYPTEX_BIN/metal-readobj")
fi
export QW_METAL_BIN="$METAL_BIN"
export QW_METAL_ISYSROOT="$METAL_ISYSROOT"

JOBS="${QW_METAL_JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 8)}"
METAL_TOOLCHAIN_ID="$("$METAL_BIN" --version 2>&1 || true)|$("${METALLIB_LD[@]}" --version 2>&1 || true)|$(xcrun --sdk macosx --show-sdk-build-version 2>/dev/null || true)|min=${METAL_MIN_MACOS}|min3=${METAL3_MIN_MACOS}"

verify_metallib_target() {
  local lib="$1" mode="${2:-metal4}" maj="" min=""
  read -r maj min < <("${METAL_READOBJ[@]}" --headers "$lib" | awk '/PlatformMajor:/ {maj=$2} /PlatformMinor:/ {min=$2} END {print maj, min}')
  if [ -z "$maj" ] || [ -z "$min" ] || ! [[ "$maj" =~ ^[0-9]+$ ]] || ! [[ "$min" =~ ^[0-9]+$ ]]; then
    echo "FAIL: could not parse macOS platform target from $lib" >&2
    return 1
  fi
  if [ "$mode" = "metal3" ]; then
    if [ "$maj" -lt 15 ] || [ "$maj" -ge 26 ]; then
      echo "FAIL: $lib targets macOS ${maj}.${min}, expected [15.0, 26.0) for Metal 3.2" >&2
      return 1
    fi
  elif [ "$maj" -lt 26 ] || { [ "$maj" -eq 26 ] && [ "$min" -lt 2 ]; }; then
    echo "FAIL: $lib targets macOS ${maj}.${min}, but Apple MPP NAX matmul2d requires >= 26.2" >&2
    return 1
  fi
  echo "verified $lib target: macOS ${maj}.${min} ($mode)"
}

verify_strip_nax_clean() {
  local lib="$1" hits=""
  hits="$(strings -a "$lib" | grep -E '__tensorops|BaseNAXFrag|cooperative_tensor' || true)"
  if [ -n "$hits" ]; then
    echo "FAIL: stripped metallib $lib still contains tensor-op symbols:" >&2
    printf '%s\n' "$hits" | head -n 10 >&2
    return 1
  fi
  echo "verified $lib has 0 NAX tensor-op symbols"
}

VARIANT_SPECS=()
if [ "$STRIP_NAX" -eq 1 ]; then
  VARIANT_SPECS+=("${OUT}|metal4.0|${METAL_MIN_MACOS}|metal4|-DQW_DISABLE_NAX=1")
  VARIANT_SPECS+=("${STD_OUT}|metal4.0|${METAL_MIN_MACOS}|metal4|-DQW_BASIS_STANDARD=1 -DQW_DISABLE_NAX=1")
elif [ "$PRIMARY_ONLY" = "1" ]; then
  VARIANT_SPECS+=("${OUT}|metal4.0|${METAL_MIN_MACOS}|metal4|")
else
  VARIANT_SPECS+=("${OUT}|metal4.0|${METAL_MIN_MACOS}|metal4|")
  VARIANT_SPECS+=("${STD_OUT}|metal4.0|${METAL_MIN_MACOS}|metal4|-DQW_BASIS_STANDARD=1")
  VARIANT_SPECS+=("${M3_OUT}|metal3.2|${METAL3_MIN_MACOS}|metal3|-DQW_DISABLE_NAX=1")
  VARIANT_SPECS+=("${M3_STD_OUT}|metal3.2|${METAL3_MIN_MACOS}|metal3|-DQW_BASIS_STANDARD=1 -DQW_DISABLE_NAX=1")
fi

PLAN_DIR="$(mktemp -d)"
trap 'rm -rf "$PLAN_DIR"' EXIT
mkdir -p "$CACHE_DIR" "$AIR_CACHE_DIR"

QW_MTL_TC="$METAL_TOOLCHAIN_ID" \
QW_MTL_CACHE_DIR="$CACHE_DIR" \
QW_MTL_AIR_DIR="$AIR_CACHE_DIR" \
QW_MTL_PLAN_DIR="$PLAN_DIR" \
QW_MTL_FORCE="$FORCE" \
python3 - "${VARIANT_SPECS[@]}" <<'PY'
import hashlib, os, sys
from pathlib import Path

tc_id = os.environ["QW_MTL_TC"]
cache_dir = Path(os.environ["QW_MTL_CACHE_DIR"])
air_dir = Path(os.environ["QW_MTL_AIR_DIR"])
plan_dir = Path(os.environ["QW_MTL_PLAN_DIR"])
force = os.environ.get("QW_MTL_FORCE") == "1"

root = Path("Sources/QWMetal")
script_bytes = Path("Scripts/build_metallib.sh").read_bytes()

base_h = hashlib.sha256()
base_h.update(tc_id.encode("utf-8"))
base_h.update(b"\0script\0")
base_h.update(script_bytes)

hdr_h = hashlib.sha256()
hdr_h.update(tc_id.encode("utf-8"))
hdr_h.update(b"\0script\0")
hdr_h.update(script_bytes)

metal_files: list[tuple[str, int, bytes]] = []
for p in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix != ".metallib" and p.name != ".DS_Store"):
    data = p.read_bytes()
    digest = hashlib.sha256(data).digest()
    rel = p.as_posix()
    base_h.update(b"\0file\0" + rel.encode("utf-8") + b"\0" + digest)
    if p.suffix == ".metal":
        metal_files.append((rel, len(data), digest))
    else:
        hdr_h.update(b"\0hdr\0" + rel.encode("utf-8") + b"\0" + digest)

base_hash = base_h.hexdigest()
hdr_hash = hdr_h.hexdigest()

compile_jobs: list[tuple[int, bytes]] = []
seen_air: set[str] = set()
manifest_lines: list[str] = []

for v_idx, spec in enumerate(sys.argv[1:]):
    out, std_flag, min_macos, mode, extra = spec.split("|", 4)
    vkey = hashlib.sha256(f"{base_hash}|{std_flag}|{min_macos}|{extra}".encode("utf-8")).hexdigest()
    cached_blob = cache_dir / f"{vkey}.metallib"
    if not force and cached_blob.is_file() and cached_blob.stat().st_size > 0:
        manifest_lines.append(f"HIT|{out}|{mode}|{vkey}|{cached_blob}|")
        continue

    link_paths: list[str] = []
    for rel, size, fdigest in metal_files:
        ah = hashlib.sha256()
        ah.update(f"{hdr_hash}|{std_flag}|{min_macos}|{extra}|{rel}|".encode("utf-8"))
        ah.update(fdigest)
        air_key = ah.hexdigest()[:32]
        air_path = air_dir / f"{air_key}.air"
        link_paths.append(str(air_path))
        if not force and air_path.is_file() and air_path.stat().st_size > 0:
            os.utime(air_path, None)
            continue
        if air_key in seen_air:
            continue
        seen_air.add(air_key)
        err_path = plan_dir / f"{len(compile_jobs)}.err"
        rec = f"{air_path}|{err_path}|{std_flag}|{min_macos}|{rel}|{extra}".encode("utf-8")
        compile_jobs.append((size, rec))

    link_file = plan_dir / f"link_{v_idx}.txt"
    link_file.write_text("\n".join(link_paths) + "\n", encoding="utf-8")
    manifest_lines.append(f"MISS|{out}|{mode}|{vkey}|{cached_blob}|{link_file}")

compile_jobs.sort(key=lambda item: item[0], reverse=True)
(plan_dir / "jobs.nul").write_bytes(b"".join(rec + b"\0" for _, rec in compile_jobs))
(plan_dir / "manifest.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
PY

if [ -s "$PLAN_DIR/jobs.nul" ]; then
  if ! xargs -0 -P "$JOBS" -n 1 Scripts/build_metallib.sh --_compile-air < "$PLAN_DIR/jobs.nul"; then
    for err in "$PLAN_DIR"/*.err; do
      [ -s "$err" ] && cat "$err" >&2
    done
    exit 1
  fi
fi

while IFS='|' read -r status out mode vkey cached_blob link_file; do
  [ -z "$status" ] && continue
  if [ "$status" = "HIT" ]; then
    mkdir -p "$(dirname "$out")"
    if [ ! -f "$out" ] || ! cmp -s "$cached_blob" "$out"; then
      cp "$cached_blob" "${out}.tmp.$$"
      mv "${out}.tmp.$$" "$out"
    fi
    touch "$cached_blob" 2>/dev/null || true
    verify_metallib_target "$out" "$mode"
  else
    airs=()
    while IFS= read -r a; do
      [ -n "$a" ] && airs+=("$a")
    done < "$link_file"
    mkdir -p "$(dirname "$out")"
    "${METALLIB_LD[@]}" "${airs[@]}" -o "${out}.tmp.$$"
    mv "${out}.tmp.$$" "$out"
    verify_metallib_target "$out" "$mode"
    cp "$out" "${cached_blob}.tmp.$$"
    mv "${cached_blob}.tmp.$$" "$cached_blob"
  fi
done < "$PLAN_DIR/manifest.txt"

ls -1t "$CACHE_DIR"/*.metallib 2>/dev/null | tail -n +13 | xargs rm -f -- 2>/dev/null || true
ls -1t "$AIR_CACHE_DIR"/*.air 2>/dev/null | tail -n +2501 | xargs rm -f -- 2>/dev/null || true

if [ "$STRIP_NAX" -eq 1 ]; then
  verify_strip_nax_clean "$OUT"
  verify_strip_nax_clean "$STD_OUT"
  echo "built $OUT (strip-nax)"
  echo "built $STD_OUT (strip-nax)"
  exit 0
fi

if [ "$PRIMARY_ONLY" = "1" ]; then
  for d in .build/release .build/debug; do
    if [ -d "$d" ]; then
      cp "$OUT" "$d/kernel.metallib"
    fi
  done
  echo "built $OUT (primary-only)"
  exit 0
fi

verify_strip_nax_clean "$M3_OUT"
verify_strip_nax_clean "$M3_STD_OUT"

for d in .build/release .build/debug; do
  if [ -d "$d" ]; then
    cp "$OUT" "$d/kernel.metallib"
    cp "$STD_OUT" "$d/kernel_std.metallib"
    cp "$M3_OUT" "$d/kernel_m3.metallib"
    cp "$M3_STD_OUT" "$d/kernel_m3_std.metallib"
  fi
done
echo "built $OUT"
echo "built $STD_OUT"
echo "built $M3_OUT"
echo "built $M3_STD_OUT"
