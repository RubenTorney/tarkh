#!/usr/bin/env bash
# Tarkh Apple Universal Build Script (iOS arm64 + iOS Simulator arm64 + macOS Universal arm64/x86_64 + Legacy Intel x86_64).
# Must be run on macOS with Xcode Command Line Tools installed (or GitHub Actions macos-latest).
# Produces:
#   - build/apple/QuantaCore.xcframework (iphoneos arm64 + iphonesimulator arm64 + macosx universal arm64/x86_64)
#   - build/apple/macosx/libquanta_core.dylib (Universal arm64 + x86_64 AVX2, macOS 11.0+ for Dart FFI)
#   - build/apple/macosx/quanta_core (Universal arm64 + x86_64 AVX2 CLI/HTTP server, macOS 11.0+)
#   - build/apple/macosx/quanta_core-macos-arm64 (Apple Silicon M1-M4, macOS 11.0+)
#   - build/apple/macosx/quanta_core-macos-x86_64 (Intel Macs 2013-2020 AVX2+FMA+F16C, macOS 11.0+)
#   - build/apple/macosx/quanta_core-macos-x86_64-legacy (Older pre-2013 Intel Macs SSE4.2, macOS 10.15+)
#   - build/apple/macosx/quanta_core-macos-universal (Universal arm64 + x86_64 AVX2, macOS 11.0+)
#   - build/apple/macosx/test_kernels, test_tarkh_fmt, test_tarkh_hbcq, test_sam_drafter (arm64 + x86_64)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/build/apple"
HDR_DIR="${OUT_DIR}/include"

MACOS_MIN_UNIVERSAL="${TARKH_MACOS_MIN_VERSION:-11.0}"
MACOS_MIN_LEGACY="${TARKH_MACOS_MIN_LEGACY:-10.15}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "ERROR: Apple builds require macOS + Xcode SDK (xcrun --sdk iphoneos/iphonesimulator/macosx)."
  echo "Run this on macOS or trigger .github/workflows/apple-build.yml on GitHub Actions macos-latest."
  exit 1
fi

rm -rf "${OUT_DIR}"
mkdir -p \
  "${OUT_DIR}/iphoneos" \
  "${OUT_DIR}/iphonesimulator" \
  "${OUT_DIR}/macosx" \
  "${OUT_DIR}/macosx-arm64" \
  "${OUT_DIR}/macosx-x86_64" \
  "${OUT_DIR}/macosx-x86_64-legacy" \
  "${HDR_DIR}"
cp "${ROOT_DIR}/quanta_core/quanta_c_api.hpp" "${HDR_DIR}/quanta_c_api.h"

COMMON_FLAGS=(
  -std=c++20 -O3 -ffast-math -fno-finite-math-only
  -Wall -Wextra
  -fvisibility=hidden
  -DQUANTA_APPLE_EMBEDDED=1
)

compile_slice() {
  local sdk="$1"
  local arch="$2"
  local min_flag="$3"
  local isa_flags="$4"
  local out_sub="$5"
  local sdk_path clangxx
  sdk_path="$(xcrun --sdk "${sdk}" --show-sdk-path)"
  clangxx="$(xcrun --sdk "${sdk}" --find clang++)"

  echo "[quanta_core/${sdk}/${arch}] Compiling C-ABI static library (${min_flag} ${isa_flags})..."
  # shellcheck disable=SC2086
  "${clangxx}" "${COMMON_FLAGS[@]}" \
    -arch "${arch}" -isysroot "${sdk_path}" "${min_flag}" \
    ${isa_flags} \
    -c "${ROOT_DIR}/quanta_core/quanta_c_api.cpp" \
    -o "${OUT_DIR}/${out_sub}/quanta_c_api.o"

  ar rcs "${OUT_DIR}/${out_sub}/libquanta_core.a" "${OUT_DIR}/${out_sub}/quanta_c_api.o"
  rm -f "${OUT_DIR}/${out_sub}/quanta_c_api.o"
  echo "[quanta_core/${sdk}/${arch}] Built ${OUT_DIR}/${out_sub}/libquanta_core.a ($(du -h "${OUT_DIR}/${out_sub}/libquanta_core.a" | awk '{print $1}'))"
}

NJOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
if [[ "${NJOBS}" -lt 1 ]]; then NJOBS=1; fi
echo "[quanta_core/apple] Parallel compile jobs: ${NJOBS} (host $(uname -m))"

# Strict parallel job launcher (macOS Bash 3.2 + set -u safe; propagates any non-zero exit)
PIDS=()
run_bg() {
  while [[ "${#PIDS[@]}" -ge "${NJOBS}" ]]; do
    local next_pids=()
    local reaped=0
    for pid in ${PIDS[@]+"${PIDS[@]}"}; do
      if kill -0 "${pid}" 2>/dev/null; then
        next_pids+=("${pid}")
      else
        wait "${pid}"
        reaped=1
      fi
    done
    PIDS=(${next_pids[@]+"${next_pids[@]}"})
    if [[ "${reaped}" -eq 0 ]]; then
      sleep 0.2
    fi
  done
  "$@" &
  PIDS+=("$!")
}

wait_all_bg() {
  local rc=0
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do
    if ! wait "${pid}"; then
      rc=1
    fi
  done
  PIDS=()
  if [[ "${rc}" -ne 0 ]]; then
    echo "ERROR: One or more parallel Apple build tasks failed." >&2
    exit "${rc}"
  fi
}

# 1 & 2. Compile iOS arm64, iOS Simulator arm64, and macOS Universal static slices in parallel
run_bg compile_slice "iphoneos"        "arm64"  "-miphoneos-version-min=16.0"               "-march=armv8.2-a+dotprod+fp16" "iphoneos"
run_bg compile_slice "iphonesimulator" "arm64"  "-mios-simulator-version-min=16.0"          "-march=armv8.2-a+dotprod+fp16" "iphonesimulator"
run_bg compile_slice "macosx"          "arm64"  "-mmacosx-version-min=${MACOS_MIN_UNIVERSAL}" "-march=armv8.2-a+dotprod+fp16" "macosx-arm64"
run_bg compile_slice "macosx"          "x86_64" "-mmacosx-version-min=${MACOS_MIN_UNIVERSAL}" "-mavx2 -mfma -mf16c"           "macosx-x86_64"
wait_all_bg

echo "[quanta_core/macosx] Creating Universal static library (arm64 + x86_64 AVX2)..."
lipo -create \
  "${OUT_DIR}/macosx-arm64/libquanta_core.a" \
  "${OUT_DIR}/macosx-x86_64/libquanta_core.a" \
  -output "${OUT_DIR}/macosx/libquanta_core.a"
lipo -info "${OUT_DIR}/macosx/libquanta_core.a"

MAC_SDK="$(xcrun --sdk macosx --show-sdk-path)"
MAC_CXX="$(xcrun --sdk macosx --find clang++)"
MAC_CC="$(xcrun --sdk macosx --find clang)"

# 3 & 4. macOS dylibs + native CLI binaries in parallel (arm64, x86_64 AVX2, x86_64-legacy SSE4.2)
echo "[quanta_core/macosx] Building dylibs and CLI slices in parallel (NJOBS=${NJOBS})..."
run_bg "${MAC_CXX}" "${COMMON_FLAGS[@]}" \
  -arch arm64 -isysroot "${MAC_SDK}" "-mmacosx-version-min=${MACOS_MIN_UNIVERSAL}" \
  -march=armv8.2-a+dotprod+fp16 \
  -dynamiclib -install_name "@rpath/libquanta_core.dylib" \
  "${ROOT_DIR}/quanta_core/quanta_c_api.cpp" \
  -o "${OUT_DIR}/macosx-arm64/libquanta_core.dylib"

run_bg "${MAC_CXX}" "${COMMON_FLAGS[@]}" \
  -arch x86_64 -isysroot "${MAC_SDK}" "-mmacosx-version-min=${MACOS_MIN_UNIVERSAL}" \
  -mavx2 -mfma -mf16c \
  -dynamiclib -install_name "@rpath/libquanta_core.dylib" \
  "${ROOT_DIR}/quanta_core/quanta_c_api.cpp" \
  -o "${OUT_DIR}/macosx-x86_64/libquanta_core.dylib"

run_bg "${MAC_CXX}" "${COMMON_FLAGS[@]}" \
  -arch x86_64 -isysroot "${MAC_SDK}" "-mmacosx-version-min=${MACOS_MIN_LEGACY}" \
  -mno-avx2 -mno-avx -mno-fma -msse4.2 \
  -dynamiclib -install_name "@rpath/libquanta_core.dylib" \
  "${ROOT_DIR}/quanta_core/quanta_c_api.cpp" \
  -o "${OUT_DIR}/macosx-x86_64-legacy/libquanta_core.dylib"

run_bg "${MAC_CXX}" -std=c++20 -O3 -ffast-math -fno-finite-math-only -Wall -Wextra \
  -arch arm64 -isysroot "${MAC_SDK}" "-mmacosx-version-min=${MACOS_MIN_UNIVERSAL}" \
  -march=armv8.2-a+dotprod+fp16 \
  "${ROOT_DIR}/quanta_core/main.cpp" \
  -o "${OUT_DIR}/macosx/quanta_core-macos-arm64"

run_bg "${MAC_CXX}" -std=c++20 -O3 -ffast-math -fno-finite-math-only -Wall -Wextra \
  -arch x86_64 -isysroot "${MAC_SDK}" "-mmacosx-version-min=${MACOS_MIN_UNIVERSAL}" \
  -mavx2 -mfma -mf16c \
  "${ROOT_DIR}/quanta_core/main.cpp" \
  -o "${OUT_DIR}/macosx/quanta_core-macos-x86_64"

run_bg "${MAC_CXX}" -std=c++20 -O3 -ffast-math -fno-finite-math-only -Wall -Wextra \
  -arch x86_64 -isysroot "${MAC_SDK}" "-mmacosx-version-min=${MACOS_MIN_LEGACY}" \
  -mno-avx2 -mno-avx -mno-fma -msse4.2 \
  "${ROOT_DIR}/quanta_core/main.cpp" \
  -o "${OUT_DIR}/macosx/quanta_core-macos-x86_64-legacy"
wait_all_bg

lipo -create \
  "${OUT_DIR}/macosx-arm64/libquanta_core.dylib" \
  "${OUT_DIR}/macosx-x86_64/libquanta_core.dylib" \
  -output "${OUT_DIR}/macosx/libquanta_core.dylib"
lipo -info "${OUT_DIR}/macosx/libquanta_core.dylib"

lipo -create \
  "${OUT_DIR}/macosx/quanta_core-macos-arm64" \
  "${OUT_DIR}/macosx/quanta_core-macos-x86_64" \
  -output "${OUT_DIR}/macosx/quanta_core-macos-universal"
cp "${OUT_DIR}/macosx/quanta_core-macos-universal" "${OUT_DIR}/macosx/quanta_core"
lipo -info "${OUT_DIR}/macosx/quanta_core-macos-universal"

# 5. Build unit tests for BOTH arm64 and x86_64 (AVX2 + Legacy SSE4.2) in parallel
build_mac_tests() {
  local arch="$1"
  local min_ver="$2"
  local isa_flags="$3"
  local sub="$4"
  echo "[quanta_core/macosx/${sub}] Queuing unit test suite (${arch}, min ${min_ver}, ${isa_flags})..."
  for t in test_kernels test_tarkh_fmt test_tarkh_hbcq test_sam_drafter; do
    # shellcheck disable=SC2086
    run_bg "${MAC_CXX}" -std=c++20 -O3 -fno-fast-math -Wall -Wextra \
      -arch "${arch}" -isysroot "${MAC_SDK}" "-mmacosx-version-min=${min_ver}" \
      ${isa_flags} \
      "${ROOT_DIR}/quanta_core/${t}.cpp" \
      -o "${OUT_DIR}/${sub}/${t}"
  done
}

build_mac_tests "arm64"  "${MACOS_MIN_UNIVERSAL}" "-march=armv8.2-a+dotprod+fp16" "macosx-arm64"
build_mac_tests "x86_64" "${MACOS_MIN_UNIVERSAL}" "-mavx2 -mfma -mf16c"           "macosx-x86_64"
build_mac_tests "x86_64" "${MACOS_MIN_LEGACY}"    "-mno-avx2 -mno-avx -mno-fma -msse4.2" "macosx-x86_64-legacy"
wait_all_bg

HOST_ARCH="$(uname -m)"
if [[ "${HOST_ARCH}" == "arm64" ]]; then
  echo "[quanta_core/macosx] Running native Apple Silicon (arm64) unit tests..."
  "${OUT_DIR}/macosx-arm64/test_kernels"
  "${OUT_DIR}/macosx-arm64/test_tarkh_fmt"
  "${OUT_DIR}/macosx-arm64/test_tarkh_hbcq"
  "${OUT_DIR}/macosx-arm64/test_sam_drafter"

  if arch -x86_64 /usr/bin/true 2>/dev/null; then
    echo "[quanta_core/macosx] Running Intel x86_64 (AVX2 + SSE4.2 legacy) unit tests under Rosetta 2..."
    arch -x86_64 "${OUT_DIR}/macosx-x86_64/test_kernels"
    arch -x86_64 "${OUT_DIR}/macosx-x86_64/test_tarkh_fmt"
    arch -x86_64 "${OUT_DIR}/macosx-x86_64/test_tarkh_hbcq"
    arch -x86_64 "${OUT_DIR}/macosx-x86_64/test_sam_drafter"
    arch -x86_64 "${OUT_DIR}/macosx-x86_64-legacy/test_kernels"
    arch -x86_64 "${OUT_DIR}/macosx-x86_64-legacy/test_tarkh_fmt"
    arch -x86_64 "${OUT_DIR}/macosx-x86_64-legacy/test_tarkh_hbcq"
    arch -x86_64 "${OUT_DIR}/macosx-x86_64-legacy/test_sam_drafter"
  else
    echo "[quanta_core/macosx] Rosetta 2 not installed on runner; x86_64 AVX2 & legacy SSE4.2 slices verified by cross-compilation."
  fi
else
  echo "[quanta_core/macosx] Running native Intel (x86_64) unit tests..."
  if sysctl -n hw.optional.avx2_0 2>/dev/null | grep -q '^1$'; then
    "${OUT_DIR}/macosx-x86_64/test_kernels"
    "${OUT_DIR}/macosx-x86_64/test_tarkh_fmt"
    "${OUT_DIR}/macosx-x86_64/test_tarkh_hbcq"
    "${OUT_DIR}/macosx-x86_64/test_sam_drafter"
  fi
  "${OUT_DIR}/macosx-x86_64-legacy/test_kernels"
  "${OUT_DIR}/macosx-x86_64-legacy/test_tarkh_fmt"
  "${OUT_DIR}/macosx-x86_64-legacy/test_tarkh_hbcq"
  "${OUT_DIR}/macosx-x86_64-legacy/test_sam_drafter"
fi

echo "[quanta_core/macosx] Verifying C-ABI static link & struct smoke test (arm64 + x86_64)..."
cat > "${OUT_DIR}/macosx/c_api_smoke.c" <<'EOF'
#include "quanta_c_api.h"
#include <stdio.h>
#include <string.h>
int main(void) {
    QuantaEmbeddedConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.ple_path = NULL;
    cfg.hot_head_path = NULL;
    cfg.df2_vocab = 8192;
    cfg.moe_spec_budget = 14;
    cfg.draft_conf = 0.35f;
    cfg.kv_sparse_k = 64;
    const char * ver = quanta_engine_version();
    printf("version=%s sizeof_cfg=%zu running=%d port=%d\n",
           ver, sizeof(cfg), quanta_server_is_running(), quanta_server_port());
    if (strcmp(ver, "quanta_core/tarkh-v2-ios-17.4") != 0) return 2;
    if (sizeof(cfg) != 112u) return 3;
    return quanta_server_is_running() == 0 ? 0 : 1;
}
EOF
"${MAC_CC}" -std=c11 -Wall -Wextra \
  -arch arm64 -isysroot "${MAC_SDK}" "-mmacosx-version-min=${MACOS_MIN_UNIVERSAL}" \
  -I"${HDR_DIR}" \
  "${OUT_DIR}/macosx/c_api_smoke.c" \
  "${OUT_DIR}/macosx/libquanta_core.a" -lc++ \
  -o "${OUT_DIR}/macosx/c_api_smoke_arm64"
"${MAC_CC}" -std=c11 -Wall -Wextra \
  -arch x86_64 -isysroot "${MAC_SDK}" "-mmacosx-version-min=${MACOS_MIN_UNIVERSAL}" \
  -I"${HDR_DIR}" \
  "${OUT_DIR}/macosx/c_api_smoke.c" \
  "${OUT_DIR}/macosx/libquanta_core.a" -lc++ \
  -o "${OUT_DIR}/macosx/c_api_smoke_x86_64"
if [[ "${HOST_ARCH}" == "arm64" ]]; then
  "${OUT_DIR}/macosx/c_api_smoke_arm64"
  if arch -x86_64 /usr/bin/true 2>/dev/null; then
    arch -x86_64 "${OUT_DIR}/macosx/c_api_smoke_x86_64"
  fi
else
  "${OUT_DIR}/macosx/c_api_smoke_x86_64"
fi
rm -f "${OUT_DIR}/macosx/c_api_smoke.c" "${OUT_DIR}/macosx/c_api_smoke_arm64" "${OUT_DIR}/macosx/c_api_smoke_x86_64"

echo "[quanta_core/xcframework] Packaging QuantaCore.xcframework (iOS arm64 + Sim arm64 + macOS Universal)..."
xcodebuild -create-xcframework \
  -library "${OUT_DIR}/iphoneos/libquanta_core.a"        -headers "${HDR_DIR}" \
  -library "${OUT_DIR}/iphonesimulator/libquanta_core.a" -headers "${HDR_DIR}" \
  -library "${OUT_DIR}/macosx/libquanta_core.a"          -headers "${HDR_DIR}" \
  -output "${OUT_DIR}/QuantaCore.xcframework"

echo "=== APPLE UNIVERSAL BUILD COMPLETE ==="
ls -lh \
  "${OUT_DIR}/QuantaCore.xcframework" \
  "${OUT_DIR}/macosx/quanta_core-macos-arm64" \
  "${OUT_DIR}/macosx/quanta_core-macos-x86_64" \
  "${OUT_DIR}/macosx/quanta_core-macos-x86_64-legacy" \
  "${OUT_DIR}/macosx/quanta_core-macos-universal" \
  "${OUT_DIR}/macosx/libquanta_core.dylib"
