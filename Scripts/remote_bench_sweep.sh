#!/usr/bin/env bash
# Qwegn-only Apple Silicon baseline/profiling sweep for remote macOS hosts.
# Collects hardware specs, AGX codegen, kernel shootouts, MTL_DEBUG_LAYER
# parity checks, and per-model profile + JSON/Markdown stats into --out.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=""
MODELS=""
KV_MODES="f16 q8 q4"
SAMPLES=6
REPEATS=8
MAX_TOKENS=128
SKIP_BUILD=0
SKIP_TESTS=0
SKIP_MODELS=0

usage() {
  cat <<'EOF'
usage: remote_bench_sweep.sh [options]
  --out DIR          Artifact output directory (default: $HOME/bench_artifacts/<chip>-<ts>)
  --models "A B..."  Space-separated Hugging Face org/repo IDs (auto-selected by RAM if omitted)
  --kv-modes "M..."  Space-separated KV modes (default: "f16 q8 q4")
  --samples N        Samples per kernel benchmark (default: 6)
  --repeats N        Repeats per kernel command buffer (default: 8)
  --max-tokens N     Generated tokens per model run (default: 128)
  --skip-build       Reuse existing release qwg and qwg-bench-kernels binaries
  --skip-tests       Skip MTL_DEBUG_LAYER=1 Metal parity suites
  --skip-models      Skip Hugging Face model pull and live inference runs
  -h, --help         Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --models) MODELS="$2"; shift 2 ;;
    --kv-modes) KV_MODES="$2"; shift 2 ;;
    --samples) SAMPLES="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "remote_bench_sweep.sh: unknown option: $1" >&2; usage >&2; exit 64 ;;
  esac
done

CHIP_RAW="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
CHIP_SLUG="$(printf '%s' "$CHIP_RAW" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9]/-/g; s/--*/-/g; s/^-//; s/-$//')"
TS="$(date -u +%Y%m%d-%H%M%S)"
if [ -z "$OUT" ]; then
  OUT="$HOME/bench_artifacts/${CHIP_SLUG}-${TS}"
fi
mkdir -p "$OUT/04_bench_kernels" "$OUT/06_models"

MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_GIB="$(awk -v b="$MEM_BYTES" 'BEGIN { printf "%.1f", b / 1073741824 }')"
if [ -z "$MODELS" ]; then
  if awk -v g="$MEM_GIB" 'BEGIN { exit !(g < 20.0) }'; then
    MODELS="qwegnai/SenseNova-Loop-9B-QWP_4"
  elif awk -v g="$MEM_GIB" 'BEGIN { exit !(g < 44.0) }'; then
    MODELS="qwegnai/SenseNova-Loop-9B-QWP_4 qwegnai/Qwen3.8-27B-QWP_4 qwegnai/Qwen4-35B-A3B-QAT-QWP_4"
  else
    MODELS="qwegnai/Qwen3.8-27B-QWP_4 qwegnai/Qwen4-35B-A3B-QAT-QWP_4 qwegnai/GigaChat4-37B-A4B-QWP_4"
  fi
fi

# Stage 1: hardware, toolchain, and quiet-GPU snapshot.
{
  echo "timestamp_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_head: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "git_branch: $(git branch --show-current 2>/dev/null || echo unknown)"
  echo "chip: $CHIP_RAW"
  echo "ram_gib: $MEM_GIB"
  echo "ncpu: $(sysctl -n hw.ncpu 2>/dev/null || echo unknown)"
  echo "arch: $(uname -m)"
  sw_vers || true
  ioreg -r -d 1 -c IOAccelerator 2>/dev/null | grep -E "gpu-core-count|\"model\"" | head -n 6 || true
  xcodebuild -version 2>&1 || true
  swift --version 2>&1 || true
  xcrun -sdk macosx metal --version 2>&1 || echo "NO_METAL_TOOLCHAIN"
  df -h /
  ./Scripts/preflight.sh --require-quiet-gpu
} > "$OUT/01_hardware.txt" 2>&1
echo "[1/6] hardware & quiet-GPU recorded: $OUT/01_hardware.txt"

# Stage 2: release metallibs + qwg + qwg-bench-kernels.
if [ "$SKIP_BUILD" -eq 0 ]; then
  {
    ./Scripts/build_metallib.sh
    python3 Scripts/check_metallib_target.py
    swift build -c release --product qwg --product qwg-bench-kernels
  } > "$OUT/02_build.log" 2>&1
  echo "[2/6] release build complete: $OUT/02_build.log"
else
  echo "[2/6] skipped build (--skip-build)"
fi

# Stage 3: offline AGX spill, 56 KiB TG cliff, and I-cache audit.
if python3 Scripts/audit_agx_codegen.py --m3 --json-out "$OUT/03_agx_codegen.json" > "$OUT/03_agx_codegen.txt" 2>&1; then
  echo "[3/6] AGX codegen audit complete: $OUT/03_agx_codegen.txt"
else
  echo "[3/6] WARN: AGX codegen audit exited nonzero (see $OUT/03_agx_codegen.txt)"
fi

# Stage 4: kernel shootout, core scaling, and Apple9 prefill suites.
if [ -x .build/release/qwg-bench-kernels ]; then
  .build/release/qwg-bench-kernels \
    --out "$OUT/04_bench_kernels" --samples "$SAMPLES" --repeats "$REPEATS" \
    > "$OUT/04_bench_kernels/full.log" 2>&1 || echo "WARN: full bench exited nonzero"
  .build/release/qwg-bench-kernels \
    --only-core-scaling --out "$OUT/04_bench_kernels" --samples "$SAMPLES" --repeats "$REPEATS" \
    > "$OUT/04_bench_kernels/core_scaling.log" 2>&1 || echo "WARN: core_scaling exited nonzero"
  .build/release/qwg-bench-kernels \
    --only-apple9-prefill --out "$OUT/04_bench_kernels" --samples "$SAMPLES" --repeats "$REPEATS" \
    > "$OUT/04_bench_kernels/apple9_prefill.log" 2>&1 || echo "WARN: apple9_prefill exited nonzero"
  echo "[4/6] kernel suites complete: $OUT/04_bench_kernels/"
else
  echo "[4/6] WARN: .build/release/qwg-bench-kernels missing"
fi

# Stage 5: real-silicon Metal debug-layer parity checks.
if [ "$SKIP_TESTS" -eq 0 ]; then
  {
    swift build --build-tests
    MTL_DEBUG_LAYER=1 swift test --skip-build --parallel --num-workers 2 \
      --filter "QWGEMMTests|QWAttnTests|QWMLPTests|QWGDNTests|QWHeadTests|QWMTPTests|QWKVTests|QWNormTests|QWRopeTests|QWFlashNextMetalTests"
    MTL_DEBUG_LAYER=1 swift test --skip-build --no-parallel \
      --filter "QWHALTests|QWAllocTests|QWStateTests"
  } > "$OUT/05_mtl_debug_tests.log" 2>&1 && echo "[5/6] MTL_DEBUG_LAYER tests PASS" \
    || echo "[5/6] WARN: MTL_DEBUG_LAYER tests had failures (see $OUT/05_mtl_debug_tests.log)"
else
  echo "[5/6] skipped tests (--skip-tests)"
fi

# Stage 6: Qwegn model profiles + deterministic JSON/Markdown runs.
PROMPT="Explain Apple Silicon unified memory and Metal threadgroup memory in 120 words."
if [ "$SKIP_MODELS" -eq 0 ]; then
  for REPO in $MODELS; do
    NAME="${REPO##*/}"
    TAG="$(printf '%s' "$NAME" | sed 's/[^A-Za-z0-9._-]/_/g')"
    MODEL_DIR="$HOME/.qwg/models/$NAME"
    if [ ! -f "$MODEL_DIR/model.qwp" ]; then
      .build/release/qwg pull "$REPO" > "$OUT/06_models/${TAG}_pull.log" 2>&1
    fi
    QW_PREFILL_PROFILE=1 QW_DECODE_PROFILE=1 QW_DUMP_PSOS=1 \
      .build/release/qwg run "$MODEL_DIR" \
        --prompt "$PROMPT" --no-profile --no-prefix-cache \
        --temperature 0 --seed 42 --max-tokens 64 --verbose \
      > "$OUT/06_models/${TAG}_profile.log" 2>&1 \
      || echo "WARN: profile run failed for $NAME"
    for KV in $KV_MODES; do
      .build/release/qwg run "$MODEL_DIR" \
        --prompt "$PROMPT" --kv-mode "$KV" --no-profile --no-prefix-cache \
        --temperature 0 --seed 42 --max-tokens "$MAX_TOKENS" --stats-format json \
        > "$OUT/06_models/${TAG}_${KV}.json" 2> "$OUT/06_models/${TAG}_${KV}.stderr.log" \
        || echo "WARN: json run failed for $NAME ($KV)"
      .build/release/qwg run "$MODEL_DIR" \
        --prompt "$PROMPT" --kv-mode "$KV" --no-profile --no-prefix-cache \
        --temperature 0 --seed 42 --max-tokens "$MAX_TOKENS" --stats-format markdown \
        > "$OUT/06_models/${TAG}_${KV}.md" 2> "$OUT/06_models/${TAG}_${KV}.md.stderr.log" \
        || echo "WARN: markdown run failed for $NAME ($KV)"
    done
    echo "[6/6] finished model: $NAME"
  done
else
  echo "[6/6] skipped models (--skip-models)"
fi

cat > "$OUT/SUMMARY.md" <<EOF
# Remote Bench Sweep — $CHIP_RAW

- **Timestamp (UTC):** $(date -u +%Y-%m-%dT%H:%M:%SZ)
- **Git HEAD:** $(git rev-parse --short HEAD 2>/dev/null || echo unknown)
- **RAM:** ${MEM_GIB} GiB
- **Models:** $MODELS
- **KV Modes:** $KV_MODES
- **Samples / Repeats:** $SAMPLES / $REPEATS

## Artifacts
- \`01_hardware.txt\` — chip, GPU core count, OS, Metal/Swift versions, quiet-GPU check
- \`02_build.log\` — metallib + release build log
- \`03_agx_codegen.txt\`, \`03_agx_codegen.json\` — spills, 56 KiB TG cliffs, I-cache audit
- \`04_bench_kernels/\` — \`full.log\`, \`bench_kernels_report.json\`, \`core_scaling.log\`, \`bench_core_scaling_report.md\`, \`apple9_prefill.log\`
- \`05_mtl_debug_tests.log\` — real-silicon \`MTL_DEBUG_LAYER=1\` parity suite output
- \`06_models/\` — \`*_profile.log\`, \`*_{kv}.json\`, \`*_{kv}.md\`

## Sync Back
\`\`\`bash
rsync -az <REMOTE_HOST>:$OUT/ out/remote_bench/${CHIP_SLUG}/
\`\`\`
EOF

echo "DONE: $OUT/SUMMARY.md"
