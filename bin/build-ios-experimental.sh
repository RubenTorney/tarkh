#!/usr/bin/env bash
# Experimental iOS (arm64) build script for quanta_core.
# Must be run on macOS with Xcode Command Line Tools installed.
# Produces a static library (libquanta_core.a) and an XCFramework for Flutter/Swift iOS integration.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/build/ios-experimental"
mkdir -p "${OUT_DIR}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "ERROR: iOS arm64 builds require macOS + Xcode SDK (xcrun --sdk iphoneos)."
  echo "This script is provided as an experimental portable build recipe for iOS developers."
  exit 1
fi

SDK_PATH="$(xcrun --sdk iphoneos --show-sdk-path)"
CLANGXX="$(xcrun --sdk iphoneos --find clang++)"

echo "[quanta_core iOS experimental] Compiling static C++17 ARM64 NEON+DotProd engine..."
"${CLANGXX}" -std=c++17 -O3 -ffast-math -fno-finite-math-only \
  -arch arm64 -isysroot "${SDK_PATH}" -miphoneos-version-min=16.0 \
  -mcpu=apple-a16 -DQUANTA_IOS_EXPERIMENTAL=1 \
  -c "${ROOT_DIR}/quanta_core/main.cpp" \
  -o "${OUT_DIR}/quanta_core_ios.o"

ar rcs "${OUT_DIR}/libquanta_core.a" "${OUT_DIR}/quanta_core_ios.o"

echo "[quanta_core iOS experimental] Built ${OUT_DIR}/libquanta_core.a"
echo "Note: On iOS, embed quanta_core as an in-process static library (C FFI / Flutter FFI)"
echo "rather than spawning a subprocess (iOS sandbox prohibits fork/exec)."
