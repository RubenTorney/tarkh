#!/usr/bin/env bash
# Tarkh Raspberry Pi Client Installer (Pi 5 / Pi 4 / Pi 3 / Pi 2 / Zero 2 W — 64-bit & 32-bit OS)
#
# Installs:
#   - /usr/local/bin/tarkh-bridge   (Bluetooth Classic SPP + USB-C + Wi-Fi LAN mDNS bridge)
#   - /usr/local/bin/tarkh-desktop  (Ultra-light <700 KB static Web UI & OpenAI LAN gateway)
#   - udev rule for rootless Android USB-C ADB debugging
#   - Optional systemd services (`tarkh-bridge.service` & `tarkh-desktop.service`)
#
# Usage:
#   ./bin/install-raspberry-pi.sh [--mode bt|usb] [--host 127.0.0.1|0.0.0.0] [--port 8080] [--ui-port 4173] [--enable-systemd] [--no-apt] [--dry-run]
set -euo pipefail

MODE="bt"
BIND_HOST="0.0.0.0"
BRIDGE_PORT="8080"
UI_PORT="4173"
ENABLE_SYSTEMD=0
RUN_APT=1
DRY_RUN=0
RELEASE_TAG="${TARKH_RELEASE_TAG:-v1.3.0}"
REPO_SLUG="${TARKH_REPO:-RubenTorney/tarkh}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --host) BIND_HOST="$2"; shift 2 ;;
    --port) BRIDGE_PORT="$2"; shift 2 ;;
    --ui-port) UI_PORT="$2"; shift 2 ;;
    --enable-systemd) ENABLE_SYSTEMD=1; shift ;;
    --no-apt) RUN_APT=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

ARCH="$(uname -m)"
case "$ARCH" in
  aarch64|arm64) BIN_ASSET="tarkh-desktop-linux-aarch64" ;;
  armv7l|armv7hf|armhf) BIN_ASSET="tarkh-desktop-linux-armv7" ;;
  x86_64|amd64) BIN_ASSET="tarkh-desktop-linux-x86_64" ;;
  *)
    echo "Unsupported architecture: ${ARCH} (tarkh-bridge.py still works with Python 3!)" >&2
    BIN_ASSET=""
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." 2>/dev/null && pwd || echo "")"
TARGET_USER="${SUDO_USER:-$USER}"
TARGET_HOME="$(getent passwd "$TARGET_USER" 2>/dev/null | cut -d: -f6 || echo "$HOME")"

echo "============================================================"
echo " Tarkh Raspberry Pi Client Installer (${RELEASE_TAG})"
echo "   Arch        : ${ARCH} (${BIN_ASSET:-python-only})"
echo "   Mode        : ${MODE} (--host ${BIND_HOST} --port ${BRIDGE_PORT})"
echo "   Desktop UI  : http://<pi-ip>:${UI_PORT}/"
echo "   OpenAI API  : http://<pi-ip>:${BRIDGE_PORT}/v1"
echo "   Systemd     : $([[ $ENABLE_SYSTEMD -eq 1 ]] && echo enabled || echo manual)"
echo "============================================================"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

SUDO=""
if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
fi

# 1. OS dependencies (ADB + Avahi mDNS; BlueZ only enabled when --mode bt)
if [[ "$RUN_APT" -eq 1 ]] && command -v apt-get >/dev/null 2>&1; then
  echo "==> [1/4] Installing Raspberry Pi / Debian dependencies..."
  run_cmd $SUDO apt-get update -qq
  APT_PKGS=(python3 android-tools-adb avahi-utils curl ca-certificates)
  if [[ "$MODE" == "bt" ]]; then
    APT_PKGS+=(bluez python3-gi python3-dbus)
  fi
  run_cmd $SUDO apt-get install -y --no-install-recommends "${APT_PKGS[@]}"
  if [[ "$MODE" == "bt" ]]; then
    if command -v rfkill >/dev/null 2>&1; then
      run_cmd $SUDO rfkill unblock bluetooth || true
    fi
    if command -v systemctl >/dev/null 2>&1; then
      run_cmd $SUDO systemctl enable --now bluetooth >/dev/null 2>&1 || true
    fi
  fi
else
  echo "==> [1/4] Skipping apt-get (--no-apt or non-Debian OS)"
fi

# 2. Rootless USB-C ADB udev rules + group membership
echo "==> [2/4] Configuring bluetooth & plugdev groups + Android USB udev rules..."
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] add ${TARGET_USER} to bluetooth,plugdev + install /etc/udev/rules.d/51-tarkh-android.rules"
else
  $SUDO usermod -aG bluetooth,plugdev "$TARGET_USER" 2>/dev/null || true
  $SUDO tee /etc/udev/rules.d/51-tarkh-android.rules >/dev/null <<'UDEV'
# Tarkh Android USB-C ADB devices (Google, Samsung, Xiaomi, OnePlus, Oppo, Vivo, Nothing, Sony, Motorola)
SUBSYSTEM=="usb", ATTR{idVendor}=="18d1", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="04e8", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="2717", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="2a70", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="22d9", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="2d95", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="1004", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="0fce", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="22b8", MODE="0666", GROUP="plugdev"
SUBSYSTEM=="usb", ATTR{idVendor}=="2b4c", MODE="0666", GROUP="plugdev"
UDEV
  $SUDO udevadm control --reload-rules 2>/dev/null || true
  $SUDO udevadm trigger 2>/dev/null || true
fi

# 3. Install tarkh-bridge & tarkh-desktop binaries
echo "==> [3/4] Installing /usr/local/bin/tarkh-bridge & /usr/local/bin/tarkh-desktop..."
BRIDGE_SRC=""
for cand in \
  "${SCRIPT_DIR}/tarkh-bridge.py" \
  "${REPO_ROOT}/bin/tarkh-bridge.py"; do
  if [[ -f "$cand" ]]; then
    BRIDGE_SRC="$cand"
    break
  fi
done

if [[ -n "$BRIDGE_SRC" ]]; then
  run_cmd $SUDO install -m 0755 "$BRIDGE_SRC" /usr/local/bin/tarkh-bridge
  run_cmd $SUDO ln -sf /usr/local/bin/tarkh-bridge /usr/local/bin/tarkh-bridge.py
else
  RAW_URL="https://raw.githubusercontent.com/${REPO_SLUG}/${RELEASE_TAG}/bin/tarkh-bridge.py"
  echo "  Downloading tarkh-bridge.py from ${RAW_URL}..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] curl -fsSL ${RAW_URL} -> /usr/local/bin/tarkh-bridge"
  else
    TMP_B="$(mktemp)"
    curl -fsSL "$RAW_URL" -o "$TMP_B"
    $SUDO install -m 0755 "$TMP_B" /usr/local/bin/tarkh-bridge
    $SUDO ln -sf /usr/local/bin/tarkh-bridge /usr/local/bin/tarkh-bridge.py
    rm -f "$TMP_B"
  fi
fi

DESKTOP_INSTALLED=0
if [[ -n "$BIN_ASSET" ]]; then
  LOCAL_BIN=""
  for cand in \
    "${SCRIPT_DIR}/${BIN_ASSET}" \
    "${REPO_ROOT}/dist/desktop-${RELEASE_TAG}/${BIN_ASSET}" \
    "${REPO_ROOT}/tarkh_desktop/target/release/tarkh-desktop"; do
    if [[ -f "$cand" ]]; then
      LOCAL_BIN="$cand"
      break
    fi
  done

  if [[ -n "$LOCAL_BIN" ]]; then
    run_cmd $SUDO install -m 0755 "$LOCAL_BIN" /usr/local/bin/tarkh-desktop
    DESKTOP_INSTALLED=1
  else
    DL_URL="https://github.com/${REPO_SLUG}/releases/download/${RELEASE_TAG}/${BIN_ASSET}"
    echo "  Fetching static binary ${DL_URL}..."
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[dry-run] curl -fsSL ${DL_URL} -> /usr/local/bin/tarkh-desktop"
      DESKTOP_INSTALLED=1
    else
      TMP_D="$(mktemp)"
      if curl -fsSL "$DL_URL" -o "$TMP_D" 2>/dev/null; then
        $SUDO install -m 0755 "$TMP_D" /usr/local/bin/tarkh-desktop
        DESKTOP_INSTALLED=1
      elif [[ -f "${REPO_ROOT}/tarkh_desktop/Cargo.toml" ]] && command -v cargo >/dev/null 2>&1; then
        echo "  Release asset unavailable; building tarkh-desktop locally with cargo..."
        (cd "${REPO_ROOT}/tarkh_desktop" && cargo build --release)
        $SUDO install -m 0755 "${REPO_ROOT}/tarkh_desktop/target/release/tarkh-desktop" /usr/local/bin/tarkh-desktop
        DESKTOP_INSTALLED=1
      else
        echo "  [warn] Prebuilt binary not found yet; tarkh-bridge (Python) is installed and ready!"
      fi
      rm -f "$TMP_D"
    fi
  fi
fi

# 4. Optional systemd services for headless auto-start on boot
if [[ "$ENABLE_SYSTEMD" -eq 1 ]] && command -v systemctl >/dev/null 2>&1; then
  echo "==> [4/4] Installing systemd services (tarkh-bridge + tarkh-desktop)..."
  BRIDGE_EXEC="/usr/local/bin/tarkh-bridge --bt auto --host ${BIND_HOST} --port ${BRIDGE_PORT}"
  if [[ "$MODE" == "usb" ]]; then
    BRIDGE_EXEC="/usr/local/bin/tarkh-bridge --usb --host ${BIND_HOST} --port ${BRIDGE_PORT}"
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] write /etc/systemd/system/tarkh-bridge.service (${BRIDGE_EXEC})"
    echo "[dry-run] write /etc/systemd/system/tarkh-desktop.service"
  else
    $SUDO tee /etc/systemd/system/tarkh-bridge.service >/dev/null <<SVC1
[Unit]
Description=Tarkh Compute Bridge (${MODE}) — Phone to Raspberry Pi OpenAI API
After=network-online.target bluetooth.target
Wants=network-online.target bluetooth.target

[Service]
Type=simple
User=${TARGET_USER}
ExecStart=${BRIDGE_EXEC}
Restart=always
RestartSec=3
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
SVC1

    if [[ "$DESKTOP_INSTALLED" -eq 1 ]]; then
      $SUDO tee /etc/systemd/system/tarkh-desktop.service >/dev/null <<SVC2
[Unit]
Description=Tarkh Desktop UI & OpenAI Gateway (Raspberry Pi)
After=tarkh-bridge.service
Wants=tarkh-bridge.service

[Service]
Type=simple
User=${TARGET_USER}
WorkingDirectory=${TARGET_HOME}
ExecStart=/usr/local/bin/tarkh-desktop --host ${BIND_HOST} --port ${UI_PORT} --backend http://127.0.0.1:${BRIDGE_PORT} --no-open
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
SVC2
    fi

    $SUDO systemctl daemon-reload
    $SUDO systemctl enable --now tarkh-bridge.service
    if [[ "$DESKTOP_INSTALLED" -eq 1 ]]; then
      $SUDO systemctl enable --now tarkh-desktop.service
    fi
  fi
else
  echo "==> [4/4] Systemd autostart not requested (pass --enable-systemd to auto-start on boot)."
fi

echo ""
echo "============================================================"
echo " Tarkh Raspberry Pi Client Ready!"
echo "   Verify bridge  : tarkh-bridge --self-test"
if [[ "$DESKTOP_INSTALLED" -eq 1 ]]; then
  echo "   Verify desktop : tarkh-desktop --self-test"
fi
echo ""
echo " Quick Start (Bluetooth Classic SPP — zero battery drain):"
echo "   1. On phone: Tarkh -> Models -> Share -> Bluetooth -> 'Make visible (Pair PC)'"
echo "   2. On Pi   : bluetoothctl -> scan on -> pair <MAC> -> trust <MAC>"
echo "   3. Run     : tarkh-bridge --bt auto --host ${BIND_HOST} --port ${BRIDGE_PORT}"
echo ""
echo " Quick Start (USB-C Plug & Play):"
echo "   tarkh-bridge --usb --host ${BIND_HOST} --port ${BRIDGE_PORT}"
echo ""
if [[ "$DESKTOP_INSTALLED" -eq 1 ]]; then
  echo " Swiss-Monochrome Web Workspace + OpenAI Gateway:"
  echo "   tarkh-desktop --host ${BIND_HOST} --port ${UI_PORT} --backend http://127.0.0.1:${BRIDGE_PORT}"
fi
echo "============================================================"
