#!/usr/bin/env bash
# Native Linux ARM64 build script for quanta_core (Raspberry Pi 5 Cortex-A76, Pi 4, Orange Pi, ARM servers).
# Run directly on the Raspberry Pi / ARM64 SBC!
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-${ROOT_DIR}/quanta_core_arm64}"

ARCH_FLAGS="-march=native"
if grep -qi "Cortex-A76" /proc/cpuinfo 2>/dev/null || grep -qi "Raspberry Pi 5" /proc/device-tree/model 2>/dev/null; then
  # Raspberry Pi 5 (BCM2712 Cortex-A76): supports ARMv8.2-A + DotProd (vdotq_s32) + FP16!
  ARCH_FLAGS="-mcpu=cortex-a76 -march=armv8.2-a+dotprod+fp16"
fi

echo "[quanta_core Linux ARM64] Compiling with ${ARCH_FLAGS} -> ${OUT}"
g++ -std=c++20 -O3 ${ARCH_FLAGS} -ffast-math -fno-math-errno \
  -Wall -Wextra -pthread \
  "${ROOT_DIR}/quanta_core/main.cpp" \
  -ldl -o "${OUT}"

echo "[quanta_core Linux ARM64] Done! Run:"
echo "  ${OUT} --calibrate"
echo "  # Raspberry Pi 5 (16 GB RAM): lock 100% of weights in RAM + Two-Stage Hot-16k lm_head + EAGLE-3!"
echo "  ${OUT} --server --host 127.0.0.1 --port 8080 --model Inkling-2-Mini-REAP-80E-Distilled-K4.gguf --draft-model quanta-eagle3-inkling2.q4_0.bin --hot-head-tau 1.5 --mlock -t 4 --ctx 131072 --kv-ram-hot 131072"
