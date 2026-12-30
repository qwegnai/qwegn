#!/usr/bin/env bash
# Pre-release Apple Silicon M1-M4 family verification gate.
# Sweeps full kernel_m3 AGX compilation and runs simulated Apple7/Apple8 ceilings.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
  echo "verify_m_family: skipping bare-metal AGX and Metal tests on GitHub Actions"
  exit 0
fi

./Scripts/build_metallib.sh >/dev/null
python3 Scripts/check_metallib_target.py --full
swift build --build-tests >/dev/null
M_FAMILY_WORKERS="${QW_M_FAMILY_WORKERS:-2}"

echo "== verify_m_family: Apple8 simulated (maxTPTG=512, MTL_DEBUG_LAYER=1, workers=${M_FAMILY_WORKERS})"
QW_SIMULATE_GPU_FAMILY=apple8 \
QW_SIMULATE_MAX_TPTG=512 \
MTL_DEBUG_LAYER=1 \
swift test --skip-build --parallel --num-workers "$M_FAMILY_WORKERS" \
  --filter QWKVTests \
  --filter QWNormTests \
  --filter QWRopeTests \
  --filter QWAttnTests \
  --filter QWGDNTests \
  --filter QWGEMMTests \
  --filter QWMLPTests \
  --filter QWHeadTests \
  --filter QWMTPTests \
  --filter QWFlashNextMetalTests
QW_SIMULATE_GPU_FAMILY=apple8 \
QW_SIMULATE_MAX_TPTG=512 \
MTL_DEBUG_LAYER=1 \
swift test --skip-build --no-parallel \
  --filter "QWHALTests|QWStateTests"

echo "== verify_m_family: Apple7 non-pow2 simulated (maxTPTG=384, workers=${M_FAMILY_WORKERS})"
QW_SIMULATE_GPU_FAMILY=apple7 \
QW_SIMULATE_MAX_TPTG=384 \
swift test --skip-build --parallel --num-workers "$M_FAMILY_WORKERS" \
  --skip Qwen4Day0GapsOracleTests \
  --filter QWGDNTests \
  --filter QWHeadTests \
  --filter QWFlashNextMetalTests
QW_SIMULATE_GPU_FAMILY=apple7 \
QW_SIMULATE_MAX_TPTG=384 \
swift test --skip-build --no-parallel \
  --filter QWHALTests

echo "== verify_m_family: Apple9 96-GPR/DynamicCaching simulated (MTL_DEBUG_LAYER=1, workers=${M_FAMILY_WORKERS})"
QW_SIMULATE_GPU_FAMILY=apple9 \
MTL_DEBUG_LAYER=1 \
swift test --skip-build --parallel --num-workers "$M_FAMILY_WORKERS" \
  --skip Qwen4Day0GapsOracleTests \
  --skip QWMemorySemanticVaultTests \
  --skip testVaultV2RecallLazyDiskLoadingPerformance \
  --filter QWNormTests \
  --filter QWMLAGigaChat4Tests \
  --filter QWGEMMTests \
  --filter QWMLPTests \
  --filter QWHeadTests \
  --filter QWMTPTests \
  --filter QWEngineTests \
  --filter QWFlashNextMetalTests
QW_SIMULATE_GPU_FAMILY=apple9 \
MTL_DEBUG_LAYER=1 \
swift test --skip-build --no-parallel \
  --filter QWHALTests

for cores in 10 20 80; do
  echo "== verify_m_family: simulated gpuCores=${cores}"
  QW_SIMULATE_GPU_CORES="${cores}" \
  swift test --skip-build --no-parallel \
    --filter "QWHALTests|QWAttnSplitPolicyTests|QWAttnDecodeTests|QWDecisionTopologyAttnTests|testRotatedBasisSingleSplitMatchesSplitK"
done

echo "verify_m_family: PASS"
