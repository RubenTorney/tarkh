#!/usr/bin/env bash
# Standalone Vulkan bench build. Gradle and the app do not use these binaries.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
engine="$repo/quanta_app/.quanta-engine"
revision=7b7da9f352070b988133f70d9be5d89518839ea5
work=${QUANTA_GPU_WORK:-"$engine/gpu-bench"}
platform=${1:-android}
case "$platform" in
  android|linux) ;;
  *) echo "Usage: $0 [android|linux]" >&2; exit 2 ;;
esac

sdk=${ANDROID_SDK_ROOT:-${ANDROID_HOME:-}}
if [[ -z "$sdk" && -f "$repo/quanta_app/android/local.properties" ]]; then
  sdk=$(sed -n 's/^sdk.dir=//p' "$repo/quanta_app/android/local.properties")
fi
ndk=${ANDROID_NDK_HOME:-"$sdk/ndk/28.2.13676358"}
glslc=${QUANTA_GLSLC:-"$ndk/shader-tools/linux-x86_64/glslc"}
vulkan_headers=${QUANTA_VULKAN_HEADERS:?Path to a Khronos Vulkan-Headers checkout}
spirv_headers=${QUANTA_SPIRV_HEADERS:?Path to a Khronos SPIRV-Headers checkout}
source_dir=${QUANTA_LLAMA_SOURCE:-"$engine/source-$revision"}
cpu_patch="$repo/bin/quanta-engine-cpu.patch"
scale_patch="$repo/bin/quanta-vulkan-strided-scale.patch"
case "${QUANTA_VULKAN_STRIDED_SCALE:-0}" in
  0) variant= ;;
  1) variant=-strided-scale ;;
  *) echo "QUANTA_VULKAN_STRIDED_SCALE must be 0 or 1" >&2; exit 2 ;;
esac

test -x "$glslc"
test -f "$vulkan_headers/include/vulkan/vulkan.hpp"
test -f "$spirv_headers/include/spirv/unified1/spirv.hpp"
if [[ ! -d "$source_dir" && -z "${QUANTA_LLAMA_SOURCE:-}" ]]; then
  mkdir -p "$engine"
  "$repo/bin/prepare-inkling-engine.sh" "$source_dir" "$repo/bin/inkling-engine-pins.txt"
fi
test -f "$source_dir/CMakeLists.txt"
mkdir -p "$work"
work=$(cd "$work" && pwd -P)
source_dir=$(cd "$source_dir" && pwd -P)
vulkan_headers=$(cd "$vulkan_headers" && pwd -P)
spirv_headers=$(cd "$spirv_headers" && pwd -P)
source_key=$(printf '%s\n' "$source_dir" | sha256sum | cut -c1-12)
patch_key=$(sha256sum "$cpu_patch" | cut -c1-12)
if [[ -n "$variant" ]]; then
  patch_key="$patch_key-$(sha256sum "$scale_patch" | cut -c1-12)"
fi
patched="$work/source-$revision-$source_key-$patch_key"
if [[ ! -d "$patched" ]]; then
  staged=$(mktemp -d "$work/.source.XXXXXX")
  trap 'rm -rf -- "$staged"' EXIT
  tar -C "$source_dir" --exclude='./.git' --exclude='./build' -cf - . |
    tar -xf - -C "$staged"
  patch --batch --forward --fuzz=0 -p1 -d "$staged" < "$cpu_patch"
  if [[ -n "$variant" ]]; then
    patch --batch --forward --fuzz=0 -p1 -d "$staged" < "$scale_patch"
  fi
  mv -T -- "$staged" "$patched"
  trap - EXIT
fi

spirv_install="$work/spirv-install"
cmake -S "$spirv_headers" -B "$work/spirv-build" -G Ninja \
  -DCMAKE_INSTALL_PREFIX="$spirv_install" -DSPIRV_HEADERS_SKIP_EXAMPLES=ON
cmake --install "$work/spirv-build"

args=()
build_platform="$platform"
if [[ "$platform" == android ]]; then
  android_api=28
  build_platform="$platform-api$android_api"
  test -f "$ndk/build/cmake/android.toolchain.cmake"
  vulkan_library="$ndk/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/$android_api/libvulkan.so"
  args+=("-DCMAKE_TOOLCHAIN_FILE=$ndk/build/cmake/android.toolchain.cmake"
    -DANDROID_ABI=arm64-v8a "-DANDROID_PLATFORM=android-$android_api" -DANDROID_STL=c++_static
    -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16)
else
  vulkan_library=${QUANTA_VULKAN_LIBRARY:-$(ldconfig -p | awk '/libvulkan\.so\.1/ && !found {print $NF; found=1}')}
fi
test -f "$vulkan_library"

build="$work/$build_platform-$source_key-$patch_key"
cmake -S "$patched" -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF \
  -DGGML_VULKAN=ON -DGGML_OPENCL=OFF \
  "-DVulkan_INCLUDE_DIR=$vulkan_headers/include" "-DVulkan_LIBRARY=$vulkan_library" \
  "-DVulkan_GLSLC_EXECUTABLE=$glslc" "-DCMAKE_PREFIX_PATH=$spirv_install" \
  "-DSPIRV-Headers_DIR=$spirv_install/share/cmake/SPIRV-Headers" \
  "-DGGML_VULKAN_SPIRV_INCLUDE_DIR=$spirv_install/include" \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_NUMBER=12572 "-DLLAMA_BUILD_COMMIT=${revision}-quanta-vulkan" "${args[@]}"
cmake --build "$build" --target llama-server --parallel "${QUANTA_BUILD_JOBS:-4}"

output="$work/$platform/quanta-vulkan-server$variant"
mkdir -p "$(dirname "$output")"
if [[ "$platform" == android ]]; then
  "$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" --strip-unneeded \
    -o "$output.tmp" "$build/bin/llama-server"
else
  install -m 755 "$build/bin/llama-server" "$output.tmp"
fi
chmod 755 "$output.tmp"
mv -f -- "$output.tmp" "$output"
printf 'Vulkan bench binary %s\n' "$output"
