#!/usr/bin/env bash
# Tarkh Local AI Installer for Linux (Omarchy / Arch, Ubuntu / Debian, Fedora, Chromebook Crostini)
# Zero Python · Zero Docker · Zero dGPU required · 100% Native C++20 + Pure Rust
#
# 1-Line Install:
#   curl -fsSL https://raw.githubusercontent.com/RubenTorney/tarkh/main/bin/install-linux.sh | bash
#
# Usage:
#   ./install-linux.sh [--check|--dry-run] [--from-source] [--version v2.1.0] [--prefix ~/.local/bin] [--no-models-dir]
set -euo pipefail

REPO="${TARKH_REPO:-RubenTorney/tarkh}"
RELEASE_TAG="${TARKH_VERSION:-v2.1.0}"
INSTALL_DIR="${TARKH_INSTALL_DIR:-${HOME}/.local/bin}"
MODELS_DIR="${TARKH_MODELS_DIR:-${HOME}/models}"
CHECK_ONLY=0
FROM_SOURCE=0
CREATE_MODELS_DIR=1

usage() {
  cat <<'EOF'
Tarkh Linux Installer — Local AI Workspace & Native MoE Engine (Zero dGPU / Zero Python)

USAGE:
  install-linux.sh [OPTIONS]

OPTIONS:
  --check, --dry-run   Inspect host (OS, arch, physical cores, RAM, tools) and print install plan without modifying disk
  --from-source        Build quanta_core (g++/clang++) and tarkh-desktop (cargo) natively instead of downloading release binaries
  --version <TAG>      Release tag to install (default: v2.1.0; override via TARKH_VERSION)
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

# 1. Verify Linux OS & supported CPU architecture
OS_NAME="$(uname -s)"
if [[ "$OS_NAME" != "Linux" ]]; then
  echo "Error: install-linux.sh targets Linux (detected: ${OS_NAME})." >&2
  exit 1
fi

RAW_ARCH="$(uname -m)"
case "$RAW_ARCH" in
  x86_64|amd64) ARCH="x86_64" ;;
  aarch64|arm64) ARCH="aarch64" ;;
  *)
    echo "Error: Unsupported architecture '${RAW_ARCH}'. Supported: x86_64, aarch64." >&2
    exit 1 ;;
esac

# 2. Detect Linux distribution (Omarchy / Arch, Chromebook Crostini, Ubuntu / Debian, Fedora)
DISTRO_ID="linux"
DISTRO_PRETTY="Linux"
PKG_HINT=""

if [[ -r /etc/os-release ]]; then
  DISTRO_ID="$(bash -c '. /etc/os-release 2>/dev/null; printf "%s" "${ID:-linux}"')"
  DISTRO_PRETTY="$(bash -c '. /etc/os-release 2>/dev/null; printf "%s" "${PRETTY_NAME:-${NAME:-Linux}}"')"
  DISTRO_LIKE="$(bash -c '. /etc/os-release 2>/dev/null; printf "%s" "${ID_LIKE:-}"')"
else
  DISTRO_LIKE=""
fi

if [[ -f /dev/.cros_milestone || -f /etc/apt/sources.list.d/cros.list ]]; then
  DISTRO_FAMILY="crostini"
  DISTRO_PRETTY="${DISTRO_PRETTY} (Chromebook Crostini)"
  PKG_HINT="sudo apt-get update && sudo apt-get install -y g++ curl git"
elif [[ -d /etc/omarchy || -d "${HOME}/.local/share/omarchy" || "${DISTRO_ID}" == "arch" || "${DISTRO_ID}" == "cachyos" || "${DISTRO_ID}" == "endeavouros" || "${DISTRO_ID}" == "manjaro" ]]; then
  DISTRO_FAMILY="arch"
  if [[ -d /etc/omarchy || -d "${HOME}/.local/share/omarchy" ]]; then
    DISTRO_PRETTY="Omarchy (${DISTRO_PRETTY})"
  fi
  PKG_HINT="sudo pacman -S --needed base-devel curl git"
elif [[ "${DISTRO_ID}" == "ubuntu" || "${DISTRO_ID}" == "debian" || "${DISTRO_ID}" == "pop" || "${DISTRO_ID}" == "linuxmint" || "${DISTRO_LIKE}" == *debian* ]]; then
  DISTRO_FAMILY="debian"
  PKG_HINT="sudo apt-get update && sudo apt-get install -y build-essential curl git"
elif [[ "${DISTRO_ID}" == "fedora" || "${DISTRO_ID}" == "rhel" || "${DISTRO_ID}" == "centos" || "${DISTRO_ID}" == "rocky" || "${DISTRO_ID}" == "almalinux" || "${DISTRO_LIKE}" == *fedora* ]]; then
  DISTRO_FAMILY="fedora"
  PKG_HINT="sudo dnf install -y gcc-c++ curl git"
else
  DISTRO_FAMILY="other"
  PKG_HINT="Install g++ (or clang++), curl, and git using your distribution package manager"
fi

# 3. Detect physical CPU cores (SMT-deduplicated) & host RAM GiB
detect_physical_cores() {
  local pairs=""
  local cpu_dir pkg core
  for cpu_dir in /sys/devices/system/cpu/cpu[0-9]*; do
    [[ -d "${cpu_dir}/topology" ]] || continue
    if [[ -r "${cpu_dir}/online" ]] && [[ "$(cat "${cpu_dir}/online" 2>/dev/null)" == "0" ]]; then
      continue
    fi
    if [[ -r "${cpu_dir}/topology/core_id" ]]; then
      core="$(cat "${cpu_dir}/topology/core_id" 2>/dev/null || echo "")"
      pkg="$(cat "${cpu_dir}/topology/physical_package_id" 2>/dev/null || echo "0")"
      [[ -n "$core" ]] && pairs="${pairs}${pkg}:${core}"$'\n'
    fi
  done
  if [[ -n "$pairs" ]]; then
    printf '%s' "$pairs" | sort -u | wc -l | tr -d ' '
  elif command -v nproc >/dev/null 2>&1; then
    nproc
  else
    echo "4"
  fi
}

detect_ram_gib() {
  if [[ -r /proc/meminfo ]]; then
    LC_ALL=C awk '/^MemTotal:/ { printf "%.1f", $2 / 1048576.0 }' /proc/meminfo
  else
    echo "0.0"
  fi
}

PHYS_CORES="$(detect_physical_cores)"
RAM_GIB="$(detect_ram_gib)"
RECOMMENDED_MODEL="MiniCPM5-15B-A2.5B · Tarkh v2.0 (4.04 GiB)"
if LC_ALL=C awk -v r="$RAM_GIB" 'BEGIN { exit !(r + 0 >= 11.0) }' 2>/dev/null; then
  RECOMMENDED_MODEL="Qwen4-35B-A3B · Tarkh v2.0 (8.79 GiB) or MiniCPM5-15B (4.04 GiB)"
elif LC_ALL=C awk -v r="$RAM_GIB" 'BEGIN { exit !(r + 0 < 7.0) }' 2>/dev/null; then
  RECOMMENDED_MODEL="Nanbeige4.3-3B · Tarkh v2.0 (1.65 GiB)"
fi

# 4. Detect available toolchain & downloaders
DL_TOOL=""
if command -v curl >/dev/null 2>&1; then
  DL_TOOL="curl"
elif command -v wget >/dev/null 2>&1; then
  DL_TOOL="wget"
fi

CXX_BIN=""
if command -v g++ >/dev/null 2>&1; then
  CXX_BIN="$(command -v g++)"
elif command -v clang++ >/dev/null 2>&1; then
  CXX_BIN="$(command -v clang++)"
fi

CARGO_BIN=""
if command -v cargo >/dev/null 2>&1; then
  CARGO_BIN="$(command -v cargo)"
fi

GIT_BIN=""
if command -v git >/dev/null 2>&1; then
  GIT_BIN="$(command -v git)"
fi

# Locate optional local checkout if running from inside repo
SCRIPT_PATH="${BASH_SOURCE[0]:-}"
SCRIPT_DIR=""
REPO_ROOT=""
if [[ -n "$SCRIPT_PATH" && -e "$SCRIPT_PATH" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
  if [[ -f "${SCRIPT_DIR}/quanta_core/main.cpp" ]]; then
    REPO_ROOT="${SCRIPT_DIR}"
  elif [[ -f "${SCRIPT_DIR}/../quanta_core/main.cpp" ]]; then
    REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
  fi
fi

DESKTOP_ASSET="tarkh-desktop-linux-${ARCH}"
ENGINE_ASSET="quanta_core-linux-${ARCH}"
RELEASE_BASE="https://github.com/${REPO}/releases/download/${RELEASE_TAG}"
DESKTOP_URL="${RELEASE_BASE}/${DESKTOP_ASSET}"
ENGINE_URL="${RELEASE_BASE}/${ENGINE_ASSET}"
SHA256_URL="${RELEASE_BASE}/SHA256SUMS.txt"

IN_PATH=0
case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) IN_PATH=1 ;;
esac

echo "============================================================"
echo " Tarkh Local AI — Linux Installer (${RELEASE_TAG})"
echo "   Distro      : ${DISTRO_PRETTY} [${DISTRO_FAMILY}]"
echo "   Arch / CPU  : ${ARCH} · ${PHYS_CORES} physical cores (SMT-deduped)"
echo "   Host RAM    : ${RAM_GIB} GiB"
echo "   Install Dir : ${INSTALL_DIR}"
echo "   Models Dir  : ${MODELS_DIR}"
echo "   Mode        : $([[ $FROM_SOURCE -eq 1 ]] && echo "from-source" || echo "prebuilt + native fallback")"
echo "   Tools       : dl=${DL_TOOL:-missing} · cxx=${CXX_BIN:-missing} · cargo=${CARGO_BIN:-missing} · git=${GIT_BIN:-missing}"
echo "============================================================"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo ""
  echo "[check] System & install plan verified (dry-run — no files modified):"
  echo "  1. tarkh-desktop : ${DESKTOP_URL} -> ${INSTALL_DIR}/tarkh-desktop"
  echo "  2. quanta_core   : ${ENGINE_URL} -> ${INSTALL_DIR}/quanta_core"
  echo "     checksums     : ${SHA256_URL} (SHA-256 verified before install)"
  if [[ -n "$CXX_BIN" ]]; then
    echo "     (native C++20 fallback ready via ${CXX_BIN})"
  else
    echo "     (native fallback unavailable until C++20 compiler installed: ${PKG_HINT})"
  fi
  echo "  3. launcher      : ${INSTALL_DIR}/tarkh -> exec tarkh-desktop --mode quanta \"\$@\""
  echo "  4. recommended   : ${RECOMMENDED_MODEL}"
  if [[ -z "$DL_TOOL" && "$FROM_SOURCE" -eq 0 ]]; then
    echo "  [warn] Neither curl nor wget found. Install with: ${PKG_HINT}" >&2
    exit 1
  fi
  if [[ "$IN_PATH" -eq 0 ]]; then
    echo "  [note] ${INSTALL_DIR} is not currently in PATH; add: export PATH=\"${INSTALL_DIR}:\$PATH\""
  fi
  echo "[check] PASS"
  exit 0
fi

# 5. Live install helpers & guaranteed temp cleanup
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tarkh-install.XXXXXX")"
CLONED_SRC=""
cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

download_file() {
  local url="$1"
  local dst="$2"
  if [[ "$DL_TOOL" == "curl" ]]; then
    curl -fsSL --proto '=https' --proto-redir '=https' --connect-timeout 15 --retry 2 "$url" -o "$dst"
  elif [[ "$DL_TOOL" == "wget" ]]; then
    wget -q --https-only --tries=2 -O "$dst" "$url"
  else
    return 1
  fi
}

SHA256_FILE="${WORK_DIR}/SHA256SUMS.txt"
HAS_SHA256_FILE=0
if [[ "$FROM_SOURCE" -eq 0 && -n "$DL_TOOL" ]]; then
  if download_file "$SHA256_URL" "$SHA256_FILE" 2>/dev/null && [[ -s "$SHA256_FILE" ]]; then
    HAS_SHA256_FILE=1
  fi
fi

verify_asset_sha256() {
  local asset_name="$1"
  local file_path="$2"
  [[ "$HAS_SHA256_FILE" -eq 1 ]] || return 0
  local expected
  expected="$(awk -v name="$asset_name" '$2 == name || $2 == ("*" name) { print tolower($1); exit }' "$SHA256_FILE")"
  if [[ -z "$expected" ]]; then
    echo "  [warn] No SHA256SUMS.txt entry for ${asset_name}; skipping checksum verification." >&2
    return 0
  fi
  local actual=""
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file_path" | awk '{ print tolower($1) }')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file_path" | awk '{ print tolower($1) }')"
  else
    echo "  [warn] sha256sum/shasum not installed; skipping checksum verification for ${asset_name}." >&2
    return 0
  fi
  if [[ "$actual" != "$expected" ]]; then
    echo "Error: SHA-256 mismatch for ${asset_name}!" >&2
    echo "  expected: ${expected}" >&2
    echo "  actual  : ${actual}" >&2
    exit 1
  fi
  echo "  [ok] SHA-256 verified (${asset_name}: ${actual:0:12}...)"
}

ensure_source_tree() {
  if [[ -n "$REPO_ROOT" && -f "${REPO_ROOT}/quanta_core/main.cpp" ]]; then
    echo "$REPO_ROOT"
    return 0
  fi
  if [[ -n "$CLONED_SRC" && -f "${CLONED_SRC}/quanta_core/main.cpp" ]]; then
    echo "$CLONED_SRC"
    return 0
  fi
  if [[ -z "$GIT_BIN" ]]; then
    echo "Error: git is required for source fallback build. Install with: ${PKG_HINT}" >&2
    return 1
  fi
  CLONED_SRC="${WORK_DIR}/tarkh-src"
  echo "  Cloning https://github.com/${REPO}.git (shallow)..." >&2
  if ! "$GIT_BIN" clone --depth 1 --branch "$RELEASE_TAG" "https://github.com/${REPO}.git" "$CLONED_SRC" >/dev/null 2>&1; then
    rm -rf "$CLONED_SRC"
    "$GIT_BIN" clone --depth 1 "https://github.com/${REPO}.git" "$CLONED_SRC" >/dev/null
  fi
  echo "$CLONED_SRC"
}

compile_quanta_core_native() {
  local dst="$1"
  if [[ -z "$CXX_BIN" ]]; then
    echo "Error: No C++20 compiler (g++ or clang++) found to compile quanta_core." >&2
    echo "  Install toolchain: ${PKG_HINT}" >&2
    exit 1
  fi
  local src_root
  src_root="$(ensure_source_tree)"
  local arch_flags="-march=native"
  if [[ "$ARCH" == "aarch64" ]]; then
    if grep -qi "Cortex-A76" /proc/cpuinfo 2>/dev/null || grep -qi "Raspberry Pi 5" /proc/device-tree/model 2>/dev/null; then
      arch_flags="-mcpu=cortex-a76 -march=armv8.2-a+dotprod+fp16"
    fi
  fi
  echo "  Compiling quanta_core natively (${CXX_BIN} ${arch_flags})..."
  # shellcheck disable=SC2086
  "$CXX_BIN" -std=c++20 -O3 ${arch_flags} -fno-math-errno -fno-trapping-math -pthread \
    -I"${src_root}/quanta_core" "${src_root}/quanta_core/main.cpp" -lm -ldl -o "$dst"
}

mkdir -p "$INSTALL_DIR"
if [[ "$CREATE_MODELS_DIR" -eq 1 ]]; then
  mkdir -p "$MODELS_DIR"
fi

# 6. Install tarkh-desktop
echo "==> [1/3] Installing tarkh-desktop -> ${INSTALL_DIR}/tarkh-desktop"
TMP_DESKTOP="${WORK_DIR}/tarkh-desktop"
DESKTOP_READY=0

if [[ "$FROM_SOURCE" -eq 0 ]]; then
  if [[ -n "$REPO_ROOT" && -x "${REPO_ROOT}/tarkh_desktop/target/release/tarkh-desktop" ]]; then
    cp "${REPO_ROOT}/tarkh_desktop/target/release/tarkh-desktop" "$TMP_DESKTOP"
    DESKTOP_READY=1
  elif [[ -n "$DL_TOOL" ]]; then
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
    echo "  Install Rust toolchain (https://rustup.rs) or retry with a published release --version." >&2
    exit 1
  fi
  SRC_ROOT="$(ensure_source_tree)"
  echo "  Building tarkh-desktop from source (pure Rust std, zero crates)..."
  (cd "${SRC_ROOT}/tarkh_desktop" && "$CARGO_BIN" build --release)
  cp "${SRC_ROOT}/tarkh_desktop/target/release/tarkh-desktop" "$TMP_DESKTOP"
fi
install -m 0755 "$TMP_DESKTOP" "${INSTALL_DIR}/tarkh-desktop"

# 7. Install quanta_core (prebuilt release asset with automatic native g++/clang++ fallback)
echo "==> [2/3] Installing quanta_core -> ${INSTALL_DIR}/quanta_core"
TMP_ENGINE="${WORK_DIR}/quanta_core"
ENGINE_READY=0

if [[ "$FROM_SOURCE" -eq 0 ]]; then
  if [[ -n "$REPO_ROOT" && -x "${REPO_ROOT}/quanta_core/quanta_core" ]]; then
    cp "${REPO_ROOT}/quanta_core/quanta_core" "$TMP_ENGINE"
    ENGINE_READY=1
  elif [[ -n "$DL_TOOL" ]]; then
    echo "  Downloading ${ENGINE_URL}..."
    if download_file "$ENGINE_URL" "$TMP_ENGINE" 2>/dev/null; then
      verify_asset_sha256 "$ENGINE_ASSET" "$TMP_ENGINE"
      ENGINE_READY=1
    else
      echo "  [info] Prebuilt ${ENGINE_ASSET} unavailable; compiling natively with ${CXX_BIN:-g++/clang++}..."
    fi
  fi
fi

if [[ "$ENGINE_READY" -eq 0 ]]; then
  compile_quanta_core_native "$TMP_ENGINE"
fi
install -m 0755 "$TMP_ENGINE" "${INSTALL_DIR}/quanta_core"

# 8. Create ~/.local/bin/tarkh launcher wrapper (--mode quanta)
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
echo "   - ${INSTALL_DIR}/tarkh-desktop  (UI + OpenAI gateway)"
echo "   - ${INSTALL_DIR}/quanta_core    (native C++20 engine, auto-discovered)"
echo "============================================================"
echo ""
if [[ "$IN_PATH" -eq 0 ]]; then
  echo "Add ${INSTALL_DIR} to your PATH (once):"
  echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
  echo ""
fi
echo "Next step:"
echo "  Run:  tarkh"
echo "  Then click Install on ${RECOMMENDED_MODEL} in the Model Gallery."
echo "  OpenAI-compatible local API: http://127.0.0.1:4173/v1"
