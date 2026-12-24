#!/usr/bin/env bash
# Tarkh Local AI Installer for macOS (Apple Silicon M1-M4, Intel Macs 2013-2020 AVX2, & Older Pre-2013 Intel Macs)
# Zero Python · Zero Docker · Zero dGPU required · 100% Native C++20 + Pure Rust
#
# 1-Line Install (macOS Beta Testing):
#   curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
#
# Usage:
#   ./install-macos.sh [--check|--dry-run] [--from-source] [--version v2.4.1-macos-beta.1] [--prefix ~/.local/bin] [--no-models-dir]
set -euo pipefail

REPO="${TARKH_REPO:-RubenTorney/tarkh}"
RELEASE_TAG="${TARKH_VERSION:-v2.4.1-macos-beta.1}"
INSTALL_DIR="${TARKH_INSTALL_DIR:-${HOME}/.local/bin}"
MODELS_DIR="${TARKH_MODELS_DIR:-${HOME}/models}"
CHECK_ONLY=0
FROM_SOURCE=0
CREATE_MODELS_DIR=1

usage() {
  cat <<'EOF'
Tarkh macOS Installer - Local AI Workspace & Native MoE Engine (Apple Silicon + Older Intel Macs)

USAGE:
  install-macos.sh [OPTIONS]

OPTIONS:
  --check, --dry-run   Inspect Mac (macOS version, CPU arch, AVX2, physical cores, RAM) without modifying disk
  --from-source        Build quanta_core (clang++) and tarkh-desktop (cargo) natively instead of downloading binaries
  --version <TAG>      Release tag to install (default: v2.4.1; override via TARKH_VERSION)
  --prefix <DIR>       Install directory for binaries & launcher (default: ~/.local/bin)
  --no-models-dir      Do not create ~/models directory
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check|--dry-run) CHECK_ONLY=1; shift ;;
    --from-source) FROM_SOURCE=1; shift ;;
    --version)
      [[ $# -ge 2 ]] || { echo "Error: --version requires a tag argument" >&2; exit 2; }
      RELEASE_TAG="$2"; shift 2 ;;
    --prefix)
      [[ $# -ge 2 ]] || { echo "Error: --prefix requires a directory argument" >&2; exit 2; }
      INSTALL_DIR="$2"; shift 2 ;;
    --no-models-dir) CREATE_MODELS_DIR=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "Error: Unknown option '$1' (try --help)" >&2
      exit 2 ;;
  esac
done

# 1. Verify macOS
OS_NAME="$(uname -s)"
if [[ "$OS_NAME" != "Darwin" ]]; then
  echo "Error: install-macos.sh targets macOS (detected: ${OS_NAME}). Use install-linux.sh on Linux." >&2
  exit 1
fi

MACOS_VER="$(sw_vers -productVersion 2>/dev/null || echo unknown)"
RAW_ARCH="$(uname -m)"
MAC_MODEL="$(sysctl -n hw.model 2>/dev/null || echo Mac)"
CPU_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "${RAW_ARCH} CPU")"
PHYS_CORES="$(sysctl -n hw.physicalcpu 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
RAM_GB=$(( RAM_BYTES / 1073741824 ))

# Detect if running under Rosetta 2 on Apple Silicon
IS_ROSETTA="$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)"
if [[ "$IS_ROSETTA" == "1" ]]; then
  ARCH="arm64"
  ISA_NOTE="Apple Silicon (detected via Rosetta 2, installing native arm64)"
else
  case "$RAW_ARCH" in
    arm64|aarch64)
      ARCH="arm64"
      ISA_NOTE="Apple Silicon NEON + DotProd + FP16"
      ;;
    x86_64)
      ARCH="x86_64"
      HAS_AVX2="$(sysctl -n hw.optional.avx2_0 2>/dev/null || echo 0)"
      HAS_FMA="$(sysctl -n hw.optional.fma 2>/dev/null || echo 0)"
      if [[ "$HAS_AVX2" == "1" && "$HAS_FMA" == "1" ]]; then
        ISA_NOTE="Intel x86_64 AVX2 + FMA + F16C (2013-2020 Mac)"
      else
        ARCH="x86_64-legacy"
        ISA_NOTE="Older Intel x86_64 SSE4.2 (pre-2013 Mac, non-AVX2)"
      fi
      ;;
    *)
      echo "Error: Unsupported macOS architecture '${RAW_ARCH}'. Supported: arm64, x86_64." >&2
      exit 1 ;;
  esac
fi

case "$ARCH" in
  arm64)
    ENGINE_ASSET="quanta_core-macos-arm64"
    DESKTOP_ASSET="tarkh-desktop-macos-arm64"
    ;;
  x86_64)
    ENGINE_ASSET="quanta_core-macos-x86_64"
    DESKTOP_ASSET="tarkh-desktop-macos-x86_64"
    ;;
  x86_64-legacy)
    ENGINE_ASSET="quanta_core-macos-x86_64-legacy"
    DESKTOP_ASSET="tarkh-desktop-macos-x86_64"
    ;;
esac

if (( RAM_GB >= 24 )); then
  RECOMMENDED_MODEL="Qwen4-35B-A3B-Tarkh-v2 (L/XL) + MiniCPM5-15B + Inkling-2-Mini (Full-RAM)"
elif (( RAM_GB >= 14 )); then
  RECOMMENDED_MODEL="MiniCPM5-15B-A2.5B (4.04 GiB, full-RAM) & Qwen4-35B-A3B (8.79 GiB, auto Hot-Expert Pool)"
elif (( RAM_GB >= 8 )); then
  RECOMMENDED_MODEL="MiniCPM5-15B-A2.5B-Tarkh-v2.1-S (3.66 GiB) or Inkling-2-Mini"
else
  RECOMMENDED_MODEL="Nanbeige4.3-3B-Tarkh-v2 (1.65 GiB)"
fi

BASE_URL="https://github.com/${REPO}/releases/download/${RELEASE_TAG}"
ENGINE_URL="${BASE_URL}/${ENGINE_ASSET}"
DESKTOP_URL="${BASE_URL}/${DESKTOP_ASSET}"
SHA_URL="${BASE_URL}/SHA256SUMS.txt"

CXX_BIN="$(command -v clang++ 2>/dev/null || true)"
CARGO_BIN="$(command -v cargo 2>/dev/null || true)"
CURL_BIN="$(command -v curl 2>/dev/null || true)"

IN_PATH=0
case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) IN_PATH=1 ;;
esac

echo "============================================================"
echo " Tarkh macOS Installer (${RELEASE_TAG})"
echo "============================================================"
echo " Mac Model     : ${MAC_MODEL} (macOS ${MACOS_VER})"
echo " CPU           : ${CPU_BRAND}"
echo " Target ISA    : ${ARCH} (${ISA_NOTE})"
echo " Cores / RAM   : ${PHYS_CORES} physical cores / ${RAM_GB} GB RAM"
echo " Install Dir   : ${INSTALL_DIR}"
echo " Models Dir    : ${MODELS_DIR}"
echo " Engine Asset  : ${ENGINE_ASSET}"
echo " Desktop Asset : ${DESKTOP_ASSET}"
echo " Recommended   : ${RECOMMENDED_MODEL}"
echo "============================================================"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "[check] Dry-run complete. Re-run without --check to install."
  exit 0
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tarkh-macos-install.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

SCRIPT_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
REPO_ROOT=""
if [[ -n "$SCRIPT_DIR" && -f "${SCRIPT_DIR}/../quanta_core/main.cpp" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

download_file() {
  local url="$1"
  local dst="$2"
  [[ -n "$CURL_BIN" ]] || return 1
  "$CURL_BIN" -fsSL --retry 3 --connect-timeout 15 -o "$dst" "$url"
}

SHA_FILE="${WORK_DIR}/SHA256SUMS.txt"
HAS_SHA=0
if [[ "$FROM_SOURCE" -eq 0 && -n "$CURL_BIN" ]]; then
  if download_file "$SHA_URL" "$SHA_FILE" 2>/dev/null; then
    HAS_SHA=1
  fi
fi

verify_asset_sha256() {
  local asset="$1"
  local file="$2"
  if [[ "$HAS_SHA" -ne 1 ]]; then
    return 0
  fi
  local expected
  expected="$(awk -v f="$asset" '$2 == f || $2 == ("*" f) { print $1; exit }' "$SHA_FILE" || true)"
  if [[ -z "$expected" ]]; then
    return 0
  fi
  local actual
  actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  if [[ "$actual" != "$expected" ]]; then
    echo "Error: SHA-256 mismatch for ${asset}!" >&2
    echo "  expected: ${expected}" >&2
    echo "  actual  : ${actual}" >&2
    exit 1
  fi
  echo "  SHA-256 verified (${asset})"
}

ensure_source_tree() {
  if [[ -n "$REPO_ROOT" ]]; then
    printf "%s" "$REPO_ROOT"
    return 0
  fi
  local src_dir="${WORK_DIR}/tarkh-src"
  if [[ ! -d "$src_dir" ]]; then
    echo "  Fetching Tarkh source (${RELEASE_TAG})..." >&2
    if command -v git >/dev/null 2>&1; then
      git clone --depth 1 --branch "$RELEASE_TAG" "https://github.com/${REPO}.git" "$src_dir" >&2 \
        || git clone --depth 1 "https://github.com/${REPO}.git" "$src_dir" >&2
    elif [[ -n "$CURL_BIN" ]]; then
      mkdir -p "$src_dir"
      "$CURL_BIN" -fsSL "https://github.com/${REPO}/archive/refs/tags/${RELEASE_TAG}.tar.gz" \
        | tar -xz -C "$src_dir" --strip-components=1
    else
      echo "Error: Neither git nor curl is available to fetch Tarkh source." >&2
      exit 1
    fi
  fi
  printf "%s" "$src_dir"
}

compile_quanta_core_native() {
  local dst="$1"
  if [[ -z "$CXX_BIN" ]]; then
    echo "Error: Xcode Command Line Tools (clang++) not found." >&2
    echo "  Install once with: xcode-select --install" >&2
    exit 1
  fi
  local src_root
  src_root="$(ensure_source_tree)"
  local arch_flags
  case "$ARCH" in
    arm64)
      arch_flags="-arch arm64 -mcpu=native -mmacosx-version-min=11.0"
      ;;
    x86_64)
      arch_flags="-arch x86_64 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0"
      ;;
    x86_64-legacy)
      arch_flags="-arch x86_64 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15"
      ;;
  esac
  echo "  Compiling quanta_core natively (${CXX_BIN} ${arch_flags})..."
  # shellcheck disable=SC2086
  "$CXX_BIN" -std=c++20 -O3 -ffast-math -fno-finite-math-only ${arch_flags} -pthread \
    -I"${src_root}/quanta_core" "${src_root}/quanta_core/main.cpp" -o "$dst"
}

clear_quarantine() {
  local target="$1"
  if command -v xattr >/dev/null 2>&1; then
    xattr -d com.apple.quarantine "$target" 2>/dev/null || true
  fi
}

mkdir -p "$INSTALL_DIR"
if [[ "$CREATE_MODELS_DIR" -eq 1 ]]; then
  mkdir -p "$MODELS_DIR"
fi

# 2. Install tarkh-desktop
echo "==> [1/3] Installing tarkh-desktop -> ${INSTALL_DIR}/tarkh-desktop"
TMP_DESKTOP="${WORK_DIR}/tarkh-desktop"
DESKTOP_READY=0

if [[ "$FROM_SOURCE" -eq 0 ]]; then
  if [[ -n "$REPO_ROOT" && -x "${REPO_ROOT}/tarkh_desktop/target/release/tarkh-desktop" ]]; then
    cp "${REPO_ROOT}/tarkh_desktop/target/release/tarkh-desktop" "$TMP_DESKTOP"
    DESKTOP_READY=1
  elif [[ -n "$CURL_BIN" ]]; then
    echo "  Downloading ${DESKTOP_URL}..."
    if download_file "$DESKTOP_URL" "$TMP_DESKTOP" 2>/dev/null; then
      verify_asset_sha256 "$DESKTOP_ASSET" "$TMP_DESKTOP"
      DESKTOP_READY=1
    else
      echo "  [info] Prebuilt ${DESKTOP_ASSET} unavailable; falling back to local cargo build..."
    fi
  fi
fi

if [[ "$DESKTOP_READY" -eq 0 ]]; then
  if [[ -z "$CARGO_BIN" ]]; then
    echo "Error: Prebuilt tarkh-desktop unavailable and 'cargo' is not installed." >&2
    echo "  Install Rust (https://rustup.rs) or retry with a published release --version." >&2
    exit 1
  fi
  SRC_ROOT="$(ensure_source_tree)"
  echo "  Building tarkh-desktop from source (pure Rust std, zero crates)..."
  (cd "${SRC_ROOT}/tarkh_desktop" && MACOSX_DEPLOYMENT_TARGET=11.0 "$CARGO_BIN" build --release)
  cp "${SRC_ROOT}/tarkh_desktop/target/release/tarkh-desktop" "$TMP_DESKTOP"
fi
install -m 0755 "$TMP_DESKTOP" "${INSTALL_DIR}/tarkh-desktop"
clear_quarantine "${INSTALL_DIR}/tarkh-desktop"

# 3. Install quanta_core
echo "==> [2/3] Installing quanta_core -> ${INSTALL_DIR}/quanta_core"
TMP_ENGINE="${WORK_DIR}/quanta_core"
ENGINE_READY=0

if [[ "$FROM_SOURCE" -eq 0 ]]; then
  if [[ -n "$REPO_ROOT" && -x "${REPO_ROOT}/build/apple/macosx/${ENGINE_ASSET}" ]]; then
    cp "${REPO_ROOT}/build/apple/macosx/${ENGINE_ASSET}" "$TMP_ENGINE"
    ENGINE_READY=1
  elif [[ -n "$CURL_BIN" ]]; then
    echo "  Downloading ${ENGINE_URL}..."
    if download_file "$ENGINE_URL" "$TMP_ENGINE" 2>/dev/null; then
      verify_asset_sha256 "$ENGINE_ASSET" "$TMP_ENGINE"
      ENGINE_READY=1
    else
      echo "  [info] Prebuilt ${ENGINE_ASSET} unavailable; compiling natively with clang++..."
    fi
  fi
fi

if [[ "$ENGINE_READY" -eq 0 ]]; then
  compile_quanta_core_native "$TMP_ENGINE"
fi
install -m 0755 "$TMP_ENGINE" "${INSTALL_DIR}/quanta_core"
clear_quarantine "${INSTALL_DIR}/quanta_core"

# 4. Create ~/.local/bin/tarkh launcher wrapper (--mode quanta)
echo "==> [3/3] Creating launcher -> ${INSTALL_DIR}/tarkh"
TMP_WRAPPER="${WORK_DIR}/tarkh"
cat > "$TMP_WRAPPER" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
BIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${BIN_DIR}/tarkh-desktop" --mode quanta "$@"
WRAPPER
install -m 0755 "$TMP_WRAPPER" "${INSTALL_DIR}/tarkh"

echo ""
echo "============================================================"
echo " Tarkh installed cleanly into ${INSTALL_DIR}"
echo "   - ${INSTALL_DIR}/tarkh          (1-command launcher: --mode quanta)"
echo "   - ${INSTALL_DIR}/tarkh-desktop  (UI + OpenAI gateway + LAN sharing)"
echo "   - ${INSTALL_DIR}/quanta_core    (native C++20 engine: ${ARCH})"
echo "============================================================"
echo ""
if [[ "$IN_PATH" -eq 0 ]]; then
  echo "Add ${INSTALL_DIR} to your PATH (once, e.g. in ~/.zshrc):"
  echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
  echo ""
fi
echo "Next steps:"
echo "  1. Run local workspace:  tarkh"
echo "  2. Share over home Wi-Fi (headless Mac server):  tarkh --lan --no-open"
echo "  3. Recommended on ${RAM_GB} GB Mac: ${RECOMMENDED_MODEL}"
echo "  4. OpenAI-compatible local API: http://127.0.0.1:4173/v1"
