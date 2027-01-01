#!/usr/bin/env bash
# Build stripped Tarkh Desktop & Raspberry Pi client binaries (Linux x86_64, ARM64 musl, ARMv7 musl).
# Usage:
#   ./bin/build-desktop-release.sh [OUTPUT_DIR]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR_RAW="${1:-${ROOT_DIR}/dist/desktop-v2.5.1}"
mkdir -p "$OUT_DIR_RAW"
OUT_DIR="$(cd "$OUT_DIR_RAW" && pwd)"

HOST_TRIPLE="$(rustc -vV | awk '/^host:/ {print $2}')"
RUST_SYSROOT="$(rustc --print sysroot)"
RUST_LLD="${RUST_SYSROOT}/lib/rustlib/${HOST_TRIPLE}/bin/rust-lld"

if [[ ! -x "$RUST_LLD" ]]; then
  echo "Error: rust-lld not found at ${RUST_LLD}" >&2
  exit 1
fi

echo "==> Building tarkh-desktop release artifacts into ${OUT_DIR}"
rustup target add aarch64-unknown-linux-musl armv7-unknown-linux-musleabihf >/dev/null

(
  cd "${ROOT_DIR}/tarkh_desktop"

  echo "  [1/3] Linux x86_64 (native host)"
  cargo build --release
  cp target/release/tarkh-desktop "${OUT_DIR}/tarkh-desktop-linux-x86_64"

  echo "  [2/3] Raspberry Pi 64-bit (aarch64-unknown-linux-musl, 100% static)"
  RUSTFLAGS="-C linker=${RUST_LLD} -C linker-flavor=ld.lld" \
    cargo build --release --target aarch64-unknown-linux-musl
  cp target/aarch64-unknown-linux-musl/release/tarkh-desktop "${OUT_DIR}/tarkh-desktop-linux-aarch64"

  echo "  [3/3] Raspberry Pi 32-bit (armv7-unknown-linux-musleabihf, 100% static)"
  RUSTFLAGS="-C linker=${RUST_LLD} -C linker-flavor=ld.lld" \
    cargo build --release --target armv7-unknown-linux-musleabihf
  cp target/armv7-unknown-linux-musleabihf/release/tarkh-desktop "${OUT_DIR}/tarkh-desktop-linux-armv7"
)

if command -v g++ >/dev/null 2>&1 && [[ "$(uname -m)" == "x86_64" ]]; then
  echo "  [4/4] quanta_core Linux x86_64 (portable AVX2+FMA+F16C -march=x86-64-v3)"
  g++ -std=c++20 -O3 -march=x86-64-v3 -fno-math-errno -pthread \
    -I"${ROOT_DIR}/quanta_core" \
    "${ROOT_DIR}/quanta_core/main.cpp" \
    -ldl -o "${OUT_DIR}/quanta_core-linux-x86_64"
  strip --strip-all "${OUT_DIR}/quanta_core-linux-x86_64" || true
  chmod +x "${OUT_DIR}/quanta_core-linux-x86_64"
fi

cp "${ROOT_DIR}/bin/tarkh-bridge.py" "${OUT_DIR}/tarkh-bridge.py"
cp "${ROOT_DIR}/bin/install-linux.sh" "${OUT_DIR}/install-linux.sh"
cp "${ROOT_DIR}/bin/install-raspberry-pi.sh" "${OUT_DIR}/install-raspberry-pi.sh"
chmod +x "${OUT_DIR}/tarkh-desktop-linux-"* "${OUT_DIR}/tarkh-bridge.py" "${OUT_DIR}/install-linux.sh" "${OUT_DIR}/install-raspberry-pi.sh"

(
  cd "${OUT_DIR}"
  sha256sum tarkh-desktop-linux-* quanta_core-linux-* tarkh-bridge.py install-linux.sh install-raspberry-pi.sh 2>/dev/null | tee SHA256SUMS.txt
)

echo ""
echo "==> Built Tarkh Desktop & Raspberry Pi client artifacts:"
ls -lh "${OUT_DIR}"
echo ""
file "${OUT_DIR}"/tarkh-desktop-linux-*
