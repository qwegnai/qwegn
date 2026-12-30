#!/usr/bin/env bash
# CI: build + lint + test + CLI smoke. Perf benches run separately
# (BENCH_PROTOCOL.md: one authoritative bench at a time, no co-runners).
set -euo pipefail
cd "$(dirname "$0")/.."
CI_TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/qwegine_ci.XXXXXX")"
trap 'rm -rf "$CI_TMP_DIR"' EXIT

run_gate() {
  local name="$1"
  shift
  local log="$CI_TMP_DIR/${name}.log"
  if ! "$@" > "$log" 2>&1; then
    echo "FAIL: $name"
    cat "$log"
    return 1
  fi
}

echo "== build (swift + tests + metallib)"
QW_METALLIB_PRIMARY_ONLY=0 ./Scripts/build_metallib.sh > "$CI_TMP_DIR/metallib.log" 2>&1 &
METALLIB_PID=$!

set +e
swift build --build-tests > "$CI_TMP_DIR/build.log" 2>&1
bstatus=$?
set -e
if [ "$bstatus" -ne 0 ]; then
  echo "FAIL: swift build exit $bstatus"
  cat "$CI_TMP_DIR/build.log"
  wait "$METALLIB_PID" || true
  exit "$bstatus"
fi
tail -3 "$CI_TMP_DIR/build.log"

if ! wait "$METALLIB_PID"; then
  echo "FAIL: metallib build"
  cat "$CI_TMP_DIR/metallib.log"
  exit 1
fi

echo "== lint & static gates (parallel)"
lint_pids=()
lint_names=()
launch_lint() {
  local name="$1"
  shift
  run_gate "$name" "$@" &
  lint_pids+=($!)
  lint_names+=("$name")
}

launch_lint style python3 Scripts/lint_style.py Sources Tests Scripts
launch_lint skills python3 Scripts/lint_skills.py
launch_lint test_determinism python3 Scripts/lint_test_determinism.py
launch_lint sdlc python3 Scripts/test_sdlc_scripts.py
launch_lint kernel_inv python3 Scripts/test_kernel_inventory.py
launch_lint metallib_target python3 Scripts/check_metallib_target.py
launch_lint metal_dispatches python3 Scripts/lint_metal_dispatches.py
launch_lint kernel_reach python3 Scripts/lint_kernels.py
launch_lint basis python3 Scripts/check_basis.py
launch_lint constant_luts python3 Scripts/lint_metal_constant_luts.py
launch_lint geometry_defaults python3 Scripts/lint_geometry_defaults.py Sources
launch_lint capability_seams python3 Scripts/lint_capability_seams.py
launch_lint package_dag python3 Scripts/lint_package_dag.py
launch_lint dead_code python3 Scripts/lint_dead_code.py --check-test-only --check-webui --strict
if [ "${GITHUB_ACTIONS:-}" != "true" ]; then
  launch_lint paired_perf python3 -m unittest discover -s Scripts -p 'test_paired*perf.py'
fi

lint_failed=0
for i in "${!lint_pids[@]}"; do
  if ! wait "${lint_pids[$i]}"; then
    lint_failed=1
  fi
done
if [ "$lint_failed" -ne 0 ]; then
  exit 1
fi

echo "== test (parallel host/CPU/UI suites)"
set +e
swift test --skip-build --parallel \
  --filter QWCoreTests \
  --filter QWQuantTests \
  --filter QWTokenTests \
  --filter QWDecisionTests \
  --filter QWCliTests \
  --filter QWServerTests \
  --filter QWMenuBarTests \
  > "$CI_TMP_DIR/test_parallel.log" 2>&1
tstatus=$?
set -e
if [ "$tstatus" -ne 0 ]; then
  echo "FAIL: swift test (parallel) exit $tstatus"
  cat "$CI_TMP_DIR/test_parallel.log"
  exit "$tstatus"
fi
tail -5 "$CI_TMP_DIR/test_parallel.log"

if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
  echo "skipping bare-metal Metal & golden suites on GitHub Actions CI"
else
  GPU_WORKERS="${QW_GPU_TEST_WORKERS:-4}"
  echo "== test (bounded-parallel GPU/Metal parity suites, workers=${GPU_WORKERS})"
  set +e
  swift test --skip-build --parallel --num-workers "$GPU_WORKERS" \
    --skip QWMemorySemanticVaultTests \
    --skip testVaultV2RecallLazyDiskLoadingPerformance \
    --filter QWAttnTests \
    --filter QWEngineTests \
    --filter QWFlashNextMetalTests \
    --filter QWFlashNextTests \
    --filter QWGDNTests \
    --filter QWGEMMTests \
    --filter QWHeadTests \
    --filter QWKVTests \
    --filter QWLoadTests \
    --filter QWMLPTests \
    --filter QWMMTests \
    --filter QWMTPTests \
    --filter QWNormTests \
    --filter QWRopeTests \
    > "$CI_TMP_DIR/test_gpu_parallel.log" 2>&1
  tstatus=$?
  set -e
  if [ "$tstatus" -ne 0 ]; then
    echo "FAIL: swift test (bounded-parallel GPU) exit $tstatus"
    cat "$CI_TMP_DIR/test_gpu_parallel.log"
    exit "$tstatus"
  fi
  tail -5 "$CI_TMP_DIR/test_gpu_parallel.log"

  echo "== test (serial GPU fault/arena/latency isolation tail)"
  set +e
  swift test --skip-build --no-parallel \
    --filter "QWHALTests|QWAllocTests|QWStateTests|QWMemorySemanticVaultTests|testVaultV2RecallLazyDiskLoadingPerformance" \
    > "$CI_TMP_DIR/test_serial.log" 2>&1
  tstatus=$?
  set -e
  if [ "$tstatus" -ne 0 ]; then
    echo "FAIL: swift test (serial GPU tail) exit $tstatus"
    cat "$CI_TMP_DIR/test_serial.log"
    exit "$tstatus"
  fi
  tail -5 "$CI_TMP_DIR/test_serial.log"
fi

echo "== cli smoke"
./.build/debug/qwg inspect Tests/QWQuantTests/fixtures/selfpack.qwp | grep -q '"geometryGuard" : "ok"' || { echo "FAIL: inspect smoke"; exit 1; }
./.build/debug/qwg inspect Tests/QWQuantTests/fixtures/selfpack.qwp --dequant w_test --out "$CI_TMP_DIR/ci_dq.npy" | grep -q wrote || { echo "FAIL: dequant smoke"; exit 1; }

echo "== phase 2: release builds & ABI gates"
set +e
swift build -c release > "$CI_TMP_DIR/all_release.log" 2>&1
bstatus=$?
set -e
if [ "$bstatus" -ne 0 ]; then
  echo "FAIL: swift build -c release exit $bstatus"
  cat "$CI_TMP_DIR/all_release.log"
  exit "$bstatus"
fi
tail -1 "$CI_TMP_DIR/all_release.log"
for prod in qwg-bench-kernels qwg qwg-menu qwg-smc-helper; do
  python3 Scripts/check_swifterror_abi.py "./.build/release/$prod" || { echo "FAIL: swifterror ABI gate ($prod)"; exit 1; }
done

if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
  echo "skipping qwg-bench-kernels execution on GitHub Actions paravirtual GPU"
else
  BENCH_OUT_DIR="$CI_TMP_DIR/bench_out"
  mkdir -p "$BENCH_OUT_DIR"
  ./.build/release/qwg-bench-kernels --samples 2 --out "$BENCH_OUT_DIR" >/dev/null
  python3 Scripts/check_bench_report.py "$BENCH_OUT_DIR/bench_kernels_report.json" \
    || { echo "FAIL: the winner map"; exit 1; }
fi
echo "ci ok"
