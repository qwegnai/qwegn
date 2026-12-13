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

echo "== verify_m_family: Apple8 simulated (maxTPTG=512, MTL_DEBUG_LAYER=1)"
QW_SIMULATE_GPU_FAMILY=apple8 \
QW_SIMULATE_MAX_TPTG=512 \
MTL_DEBUG_LAYER=1 \
swift test --no-parallel \
  --filter QWHALTests \
  --filter QWKVTests \
  --filter QWNormTests \
  --filter QWRopeTests \
  --filter QWAttnTests \
  --filter QWGDNTests \
  --filter QWGEMMTests \
  --filter QWMLPTests \
  --filter QWHeadTests \
  --filter QWMTPTests \
  --filter QWStateTests \
  --filter QWFlashNextMetalTests

echo "== verify_m_family: Apple7 non-pow2 simulated (maxTPTG=384)"
QW_SIMULATE_GPU_FAMILY=apple7 \
QW_SIMULATE_MAX_TPTG=384 \
swift test --no-parallel \
  --filter QWHALTests \
  --filter QWGDNTests \
  --filter QWHeadTests \
  --filter QWFlashNextMetalTests

echo "== verify_m_family: Apple9 simulated (MTL_DEBUG_LAYER=1)"
QW_SIMULATE_GPU_FAMILY=apple9 \
MTL_DEBUG_LAYER=1 \
swift test --no-parallel \
  --filter QWHALTests \
  --filter QWNormTests \
  --filter QWAttnTests \
  --filter QWGDNTests \
  --filter QWGEMMTests \
  --filter QWMLPTests \
  --filter QWHeadTests \
  --filter QWMTPTests \
  --filter QWEngineTests \
  --filter QWFlashNextMetalTests

for cores in 10 20 80; do
  echo "== verify_m_family: simulated gpuCores=${cores}"
  QW_SIMULATE_GPU_CORES="${cores}" \
  swift test --no-parallel \
    --filter QWHALTests \
    --filter QWAttnTests
done

echo "verify_m_family: PASS"
