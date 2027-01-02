#!/usr/bin/env bash
# Tarkh-Turbo v17.4 Apple Silicon (iOS arm64 + iOS Simulator arm64 + macOS arm64) build script for quanta_core.
# Must be run on macOS with Xcode Command Line Tools installed (or GitHub Actions macos-15).
# Produces:
#   - build/apple/QuantaCore.xcframework (iphoneos + iphonesimulator + macosx static C-ABI libs)
#   - build/apple/macosx/libquanta_core.dylib (for macOS Dart FFI dynamic loading)
#   - build/apple/macosx/quanta_core (native macOS Apple Silicon CLI/HTTP server)
#   - build/apple/macosx/test_kernels (native Apple Silicon kernel + TARKH-VQ 0-ULP unit test suite)
#   - build/apple/macosx/test_tarkh_fmt (full TARKH-VQ v1 Gates 1-4 conformance & 0-ULP suite)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/build/apple"
HDR_DIR="${OUT_DIR}/include"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "ERROR: Apple arm64 builds require macOS + Xcode SDK (xcrun --sdk iphoneos/iphonesimulator/macosx)."
  echo "Run this on macOS or trigger .github/workflows/apple-build.yml on GitHub Actions macos-15."
  exit 1
fi

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/iphoneos" "${OUT_DIR}/iphonesimulator" "${OUT_DIR}/macosx" "${HDR_DIR}"
cp "${ROOT_DIR}/quanta_core/quanta_c_api.hpp" "${HDR_DIR}/quanta_c_api.h"

COMMON_FLAGS=(
  -std=c++20 -O3 -ffast-math -fno-finite-math-only
  -Wall -Wextra
  -fvisibility=hidden
  -DQUANTA_APPLE_EMBEDDED=1
)

compile_slice() {
  local sdk="$1"
  local min_flag="$2"
  local out_sub="$3"
  local sdk_path clangxx
  sdk_path="$(xcrun --sdk "${sdk}" --show-sdk-path)"
  clangxx="$(xcrun --sdk "${sdk}" --find clang++)"

  echo "[quanta_core/${sdk}] Compiling C-ABI static library (C++20 -O3 arm64 NEON+DotProd+FP16 TARKH-VQ v1)..."
  "${clangxx}" "${COMMON_FLAGS[@]}" \
    -arch arm64 -isysroot "${sdk_path}" "${min_flag}" \
    -march=armv8.2-a+dotprod+fp16 \
    -c "${ROOT_DIR}/quanta_core/quanta_c_api.cpp" \
    -o "${OUT_DIR}/${out_sub}/quanta_c_api.o"

  ar rcs "${OUT_DIR}/${out_sub}/libquanta_core.a" "${OUT_DIR}/${out_sub}/quanta_c_api.o"
  rm -f "${OUT_DIR}/${out_sub}/quanta_c_api.o"
  echo "[quanta_core/${sdk}] Built ${OUT_DIR}/${out_sub}/libquanta_core.a ($(du -h "${OUT_DIR}/${out_sub}/libquanta_core.a" | awk '{print $1}'))"
}

compile_slice "iphoneos"        "-miphoneos-version-min=16.0"       "iphoneos"
compile_slice "iphonesimulator" "-mios-simulator-version-min=16.0"  "iphonesimulator"
compile_slice "macosx"          "-mmacosx-version-min=14.0"         "macosx"

# Build macOS dylib (for Dart FFI DynamicLibrary.open on macOS), native CLI, and kernel + TARKH-VQ 0-ULP tests
MAC_SDK="$(xcrun --sdk macosx --show-sdk-path)"
MAC_CXX="$(xcrun --sdk macosx --find clang++)"

echo "[quanta_core/macosx] Linking libquanta_core.dylib..."
"${MAC_CXX}" "${COMMON_FLAGS[@]}" \
  -arch arm64 -isysroot "${MAC_SDK}" -mmacosx-version-min=14.0 \
  -march=armv8.2-a+dotprod+fp16 \
  -dynamiclib -install_name "@rpath/libquanta_core.dylib" \
  "${ROOT_DIR}/quanta_core/quanta_c_api.cpp" \
  -o "${OUT_DIR}/macosx/libquanta_core.dylib"

echo "[quanta_core/macosx] Building native Apple Silicon CLI, test_kernels & test_tarkh_fmt..."
"${MAC_CXX}" -std=c++20 -O3 -ffast-math -fno-finite-math-only -Wall -Wextra \
  -arch arm64 -isysroot "${MAC_SDK}" -mmacosx-version-min=14.0 \
  -march=armv8.2-a+dotprod+fp16 \
  "${ROOT_DIR}/quanta_core/main.cpp" \
  -o "${OUT_DIR}/macosx/quanta_core"

"${MAC_CXX}" -std=c++20 -O3 -fno-fast-math -Wall -Wextra \
  -arch arm64 -isysroot "${MAC_SDK}" -mmacosx-version-min=14.0 \
  -march=armv8.2-a+dotprod+fp16 \
  "${ROOT_DIR}/quanta_core/test_kernels.cpp" \
  -o "${OUT_DIR}/macosx/test_kernels"

"${MAC_CXX}" -std=c++20 -O3 -fno-fast-math -Wall -Wextra \
  -arch arm64 -isysroot "${MAC_SDK}" -mmacosx-version-min=14.0 \
  -march=armv8.2-a+dotprod+fp16 \
  "${ROOT_DIR}/quanta_core/test_tarkh_fmt.cpp" \
  -o "${OUT_DIR}/macosx/test_tarkh_fmt"

"${MAC_CXX}" -std=c++20 -O3 -fno-fast-math -Wall -Wextra \
  -arch arm64 -isysroot "${MAC_SDK}" -mmacosx-version-min=14.0 \
  -march=armv8.2-a+dotprod+fp16 \
  "${ROOT_DIR}/quanta_core/test_tarkh_hbcq.cpp" \
  -o "${OUT_DIR}/macosx/test_tarkh_hbcq"

"${MAC_CXX}" -std=c++20 -O3 -fno-fast-math -Wall -Wextra \
  -arch arm64 -isysroot "${MAC_SDK}" -mmacosx-version-min=14.0 \
  -march=armv8.2-a+dotprod+fp16 \
  "${ROOT_DIR}/quanta_core/test_sam_drafter.cpp" \
  -o "${OUT_DIR}/macosx/test_sam_drafter"

echo "[quanta_core/macosx] Running native Apple Silicon test_kernels (incl. TARKH-VQ 0-ULP parity)..."
"${OUT_DIR}/macosx/test_kernels"

echo "[quanta_core/macosx] Running native Apple Silicon test_tarkh_fmt (TARKH-VQ v1 Gates 1-4 0-ULP)..."
"${OUT_DIR}/macosx/test_tarkh_fmt"

echo "[quanta_core/macosx] Running native Apple Silicon test_tarkh_hbcq (TARKH002 Pure-Binary 0-ULP)..."
"${OUT_DIR}/macosx/test_tarkh_hbcq"

echo "[quanta_core/macosx] Running native Apple Silicon test_sam_drafter (Suffix Automaton exact parity)..."
"${OUT_DIR}/macosx/test_sam_drafter"

echo "[quanta_core/macosx] Verifying C-ABI static link & Tarkh-Turbo v17.4 struct smoke test..."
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
    if (strcmp(ver, "quanta_core/tarkh-v2.5.5-apple") != 0) return 2;
    if (sizeof(cfg) != 112u) return 3;
    return quanta_server_is_running() == 0 ? 0 : 1;
}
EOF
"$(xcrun --sdk macosx --find clang)" -std=c11 -Wall -Wextra \
  -arch arm64 -isysroot "${MAC_SDK}" -mmacosx-version-min=14.0 \
  -I"${HDR_DIR}" \
  "${OUT_DIR}/macosx/c_api_smoke.c" \
  "${OUT_DIR}/macosx/libquanta_core.a" -lc++ \
  -o "${OUT_DIR}/macosx/c_api_smoke"
"${OUT_DIR}/macosx/c_api_smoke"
rm -f "${OUT_DIR}/macosx/c_api_smoke.c" "${OUT_DIR}/macosx/c_api_smoke"

echo "[quanta_core/xcframework] Packaging QuantaCore.xcframework..."
xcodebuild -create-xcframework \
  -library "${OUT_DIR}/iphoneos/libquanta_core.a"        -headers "${HDR_DIR}" \
  -library "${OUT_DIR}/iphonesimulator/libquanta_core.a" -headers "${HDR_DIR}" \
  -library "${OUT_DIR}/macosx/libquanta_core.a"          -headers "${HDR_DIR}" \
  -output "${OUT_DIR}/QuantaCore.xcframework"

echo "=== APPLE BUILD COMPLETE ==="
ls -lh "${OUT_DIR}/QuantaCore.xcframework" "${OUT_DIR}/macosx/quanta_core" "${OUT_DIR}/macosx/libquanta_core.dylib"
