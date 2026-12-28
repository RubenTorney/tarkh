#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
app="$repo/quanta_app"
work="$app/.quanta-engine"
revision=7b7da9f352070b988133f70d9be5d89518839ea5
source_dir=${QUANTA_LLAMA_SOURCE:-"$work/source-$revision"}
sdk=${ANDROID_SDK_ROOT:-${ANDROID_HOME:-}}
if [[ -z "$sdk" && -f "$app/android/local.properties" ]]; then
  sdk=$(sed -n 's/^sdk.dir=//p' "$app/android/local.properties")
fi
ndk=${ANDROID_NDK_HOME:-"$sdk/ndk/28.2.13676358"}
toolchain="$ndk/build/cmake/android.toolchain.cmake"
if [[ ! -f "$toolchain" ]]; then
  echo 'Android NDK 28.2.13676358 introuvable. Définissez ANDROID_NDK_HOME.' >&2
  exit 1
fi

mkdir -p "$work"
if [[ -z "${QUANTA_LLAMA_SOURCE:-}" && ! -f "$source_dir/.quanta-$revision" ]]; then
  "$repo/bin/prepare-inkling-engine.sh" "$source_dir" "$repo/bin/inkling-engine-pins.txt"
fi

source_key=$(cd "$source_dir" && pwd -P | cksum | awk '{print $1}')
patches=("$repo/bin/quanta-engine-cpu.patch" "$repo/bin/quanta-inkling-cache.patch")
patch_key=$(sha256sum "${patches[@]}" | sha256sum | cut -c1-12)
patched_source="$work/source-$revision-$source_key-quanta-$patch_key"
if [[ ! -d "$patched_source" ]]; then
  staging=$(mktemp -d "$work/.quanta-engine-src.XXXXXX")
  trap 'rm -rf -- "$staging"' EXIT
  tar -C "$source_dir" --exclude='./.git' --exclude='./build' -cf - . |
    tar -xf - -C "$staging"
  for engine_patch in "${patches[@]}"; do
    patch --batch --forward --fuzz=0 -p1 -d "$staging" < "$engine_patch"
  done
  mv -T -- "$staging" "$patched_source"
  trap - EXIT
fi
source_dir="$patched_source"
source_key="$source_key-quanta-$patch_key"
abis=("${@}")
if (( ${#abis[@]} == 0 )); then
  abis=(arm64-v8a)
fi
build_engine() {
  local abi=$1 binary=$2 build=$3
  shift 3
  local output="$work/jniLibs/$abi"
  cmake -S "$source_dir" -B "$build" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$toolchain" -DANDROID_ABI="$abi" \
    -DANDROID_PLATFORM=android-26 -DANDROID_STL=c++_static \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_C_FLAGS_RELEASE="-O3 -ffunction-sections -fdata-sections -DNDEBUG" \
    -DCMAKE_CXX_FLAGS_RELEASE="-Os -ffunction-sections -fdata-sections -DNDEBUG" \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--gc-sections -Wl,--icf=all -Wl,-z,max-page-size=16384" \
    -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_NUMBER=12572 -DLLAMA_BUILD_COMMIT="${revision}-quanta" "$@"
  cmake --build "$build" --target llama-server --parallel "${QUANTA_BUILD_JOBS:-12}"
  mkdir -p "$output"
  "$strip" --strip-all -R .comment -R .note.gnu.build-id -o "$output/$binary.tmp" "$build/bin/llama-server"
  chmod 755 "$output/$binary.tmp"
  mv -f -- "$output/$binary.tmp" "$output/$binary"
}

strip=$(find "$ndk/toolchains/llvm/prebuilt" -path '*/bin/llvm-strip' -print -quit)
for abi in "${abis[@]}"; do
  case "$abi" in arm64-v8a|x86_64) ;; *) echo "Invalid Android ABI: $abi" >&2; exit 1 ;; esac
  build="$work/build/$revision-$source_key/$abi"
  build_engine "$abi" libquanta_engine.so "$build"
  if [[ "$abi" = arm64-v8a ]]; then
    build_engine "$abi" libquanta_engine_armv82.so "$build-armv82" \
      -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16
  fi
done

licenses="$work/assets/quanta-engine-licenses"
mkdir -p "$licenses"
install -m 644 "$source_dir/LICENSE" "$licenses/llama.cpp.txt"
for notice in "$source_dir"/licenses/LICENSE-*; do
  if [[ -f "$notice" ]]; then
    install -m 644 "$notice" "$licenses/"
  fi
done
if [[ -f "$source_dir/vendor/cpp-httplib/LICENSE" ]]; then
  install -m 644 "$source_dir/vendor/cpp-httplib/LICENSE" "$licenses/cpp-httplib.txt"
fi
