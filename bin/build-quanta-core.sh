#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
app="$repo/quanta_app"
work="$app/.quanta-engine"
sdk=${ANDROID_SDK_ROOT:-${ANDROID_HOME:-}}
if [[ -z "$sdk" && -f "$app/android/local.properties" ]]; then
  sdk=$(sed -n 's/^sdk.dir=//p' "$app/android/local.properties")
fi
ndk=${ANDROID_NDK_HOME:-"$sdk/ndk/28.2.13676358"}
cxx=$(find "$ndk/toolchains/llvm/prebuilt" -path '*/bin/aarch64-linux-android26-clang++' -print -quit)
strip=$(find "$ndk/toolchains/llvm/prebuilt" -path '*/bin/llvm-strip' -print -quit)
if [[ -z "$cxx" || ! -x "$cxx" ]]; then
  echo 'Android NDK 28.2.13676358 clang++ introuvable. Définissez ANDROID_NDK_HOME.' >&2
  exit 1
fi

out="$work/jniLibs/arm64-v8a"
mkdir -p "$out"

build_variant() {
  local name="$1"
  local arch="$2"
  "$cxx" -std=c++20 -O3 -flto=thin -march="$arch" -DQC_HAS_VULKAN=1 -fno-math-errno -fno-trapping-math \
    -ffunction-sections -fdata-sections -fvisibility=hidden \
    -Wl,--gc-sections -Wl,--icf=all -Wl,-z,max-page-size=16384 \
    -Wall -Wextra -static-libstdc++ -pthread \
    "$repo/quanta_core/main.cpp" \
    -llog -ldl -o "$out/${name}.unstripped"
  "$strip" --strip-all -R .comment -R .note.gnu.build-id -o "$out/${name}.tmp" "$out/${name}.unstripped"
  rm -f "$out/${name}.unstripped"
  chmod 755 "$out/${name}.tmp"
  mv -f -- "$out/${name}.tmp" "$out/${name}"
}

# Dual-ISA Android ARM64 build:
# 1) libquanta_core.so      -> armv8.2-a+dotprod+fp16 (SD865 / S20 FE / SD888 / SD8Gen1 / universal 2019+)
# 2) libquanta_core_i8mm.so -> armv8.2-a+dotprod+i8mm+fp16 (SD8Gen2 / SD8Gen3 / S24 Ultra / SD8Elite)
build_variant "libquanta_core.so" "armv8.2-a+dotprod+fp16"
build_variant "libquanta_core_i8mm.so" "armv8.2-a+dotprod+i8mm+fp16"
