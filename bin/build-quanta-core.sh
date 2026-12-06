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
"$cxx" -std=c++20 -O3 -march=armv8.2-a+dotprod+i8mm+fp16 -ffast-math -fno-finite-math-only -fno-math-errno \
  -Wall -Wextra -static-libstdc++ -pthread \
  "$repo/quanta_core/main.cpp" \
  -ldl -o "$out/libquanta_core.so.unstripped"
"$strip" --strip-unneeded -o "$out/libquanta_core.so.tmp" "$out/libquanta_core.so.unstripped"
rm -f "$out/libquanta_core.so.unstripped"
chmod 755 "$out/libquanta_core.so.tmp"
mv -f -- "$out/libquanta_core.so.tmp" "$out/libquanta_core.so"
