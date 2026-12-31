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

dump_test_failure() {
  local label="$1"
  local status="$2"
  local log="$3"
  local since_epoch="$4"
  echo "FAIL: $label exit $status"
  echo "=== failure summary (non-progress tail) ==="
  grep -vE '^\[[0-9]+/[0-9]+\] Testing ' "$log" | tail -n 150 || true
  sleep 2
  python3 - "$since_epoch" <<'PY' || true
import glob, json, os, subprocess, sys
since = float(sys.argv[1]) - 5.0
dirs = [
    os.path.expanduser("~/Library/Logs/DiagnosticReports"),
    os.path.expanduser("~/Library/Logs/DiagnosticReports/Retired"),
    "/Library/Logs/DiagnosticReports",
]
hits = []
for d in dirs:
    for p in glob.glob(os.path.join(d, "*.ips")):
        try:
            st = os.stat(p)
            if st.st_mtime >= since:
                hits.append((st.st_mtime, p))
        except OSError:
            pass
if not hits:
    print("=== macOS crash reports: none found ===")
    sys.exit(0)
hits.sort()
for _, path in hits[-3:]:
    print(f"=== macOS crash report: {os.path.basename(path)} ===")
    try:
        raw = open(path, "r", encoding="utf-8", errors="replace").read()
        nl = raw.find("\n")
        body = json.loads(raw[nl + 1:] if nl >= 0 else raw)
    except Exception as e:
        print(f"parse error: {e}")
        continue
    print("procName:", body.get("procName"), "pid:", body.get("pid"))
    print("exception:", json.dumps(body.get("exception")))
    print("termination:", json.dumps(body.get("termination")))
    if "vmRegionInfo" in body:
        print("vmRegionInfo:", body.get("vmRegionInfo"))
    ft = body.get("faultingThread", 0)
    imgs = body.get("usedImages", [])
    threads = body.get("threads", [])
    print(f"faultingThread: {ft} (total threads: {len(threads)})")
    if 0 <= ft < len(threads):
        frames = threads[ft].get("frames", [])
        for idx, fr in enumerate(frames[:35]):
            ii = fr.get("imageIndex", -1)
            img = imgs[ii] if 0 <= ii < len(imgs) else {}
            iname = img.get("name", "?")
            sym = fr.get("symbol")
            loc = fr.get("symbolLocation")
            off = fr.get("imageOffset", 0)
            if not sym and img.get("path") and img.get("base"):
                try:
                    addr = hex(int(img["base"]) + int(off))
                    out = subprocess.check_output(
                        ["atos", "-o", img["path"], "-l", hex(int(img["base"])), addr],
                        stderr=subprocess.DEVNULL, timeout=3, text=True
                    ).strip()
                    if out:
                        sym = out
                except Exception:
                    pass
            print(f"  #{idx:02d} {iname} +0x{off:x} {sym or '?'} +{loc if loc is not None else '?'}")
PY
  if grep -q "exited with unexpected signal code" "$log"; then
    echo "=== signal bisection (swift-testing per target, --no-parallel) ==="
    local crashed_target=""
    for t in QWCoreTests QWQuantTests QWTokenTests QWDecisionTests QWCliTests QWServerTests QWMenuBarTests; do
      local tlog="$CI_TMP_DIR/bisect_${t}.log"
      set +e
      swift test --skip-build --no-parallel --filter "$t" > "$tlog" 2>&1
      local trc=$?
      set -e
      if [ "$trc" -eq 0 ]; then
        echo "  PASS --no-parallel $t"
      else
        echo "  FAIL --no-parallel $t (rc=$trc)"
        grep -vE '^\[[0-9]+/[0-9]+\] Testing ' "$tlog" | tail -n 40 || true
        crashed_target="$t"
      fi
    done
    local helper_cmd
    helper_cmd="$(grep -oE "Process '[^']*swiftpm-testing-helper[^']*'" "$log" | head -n 1 | sed "s/^Process '//;s/'\$//" || true)"
    if [ -n "$helper_cmd" ]; then
      local dev_dir
      dev_dir="$(xcode-select -p 2>/dev/null || echo /Applications/Xcode.app/Contents/Developer)"
      echo "=== lldb backtrace on swiftpm-testing-helper ==="
      # shellcheck disable=SC2086
      lldb --batch \
        -o "settings set target.env-vars DYLD_FRAMEWORK_PATH=${dev_dir}/Platforms/MacOSX.platform/Developer/Library/Frameworks" \
        -o "run" -o "bt 40" -o "register read pc lr fp sp x0 x1 x2 x21" -o "disassemble --pc -c 16" -o "quit" \
        -- $helper_cmd 2>&1 | tail -n 160 || true
    fi
    if [ -n "$crashed_target" ]; then
      echo "=== crashed target under --no-parallel: $crashed_target ==="
    fi
  fi
  echo "=== full test log ==="
  cat "$log"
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
host_test_start="$(date +%s)"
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
  dump_test_failure "swift test (parallel)" "$tstatus" "$CI_TMP_DIR/test_parallel.log" "$host_test_start"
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
