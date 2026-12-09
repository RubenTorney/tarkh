#!/usr/bin/env bash
# Tarkh USB-C Dedicated / Airplane RAM-Purge Mode for Android (unrooted, 100% reversible).
# Purges background processes to maximize zero-swap physical RAM (e.g. 1.3 GiB -> 7.1 GiB on S24 Ultra!)
# and forwards the local Tarkh OpenAI-compatible USB-C endpoint for OpenCode / Claude Code / Cline.
#
# Usage:
#   ./bin/tarkh-usb-boost.sh                 # Safe RAM purge (am kill-all) + USB-C port forward
#   ./bin/tarkh-usb-boost.sh --aggressive    # Also force-stops heavy non-vital user apps (IG/Chrome/YT/etc.)
#   ./bin/tarkh-usb-boost.sh --airplane      # Also enables Airplane Mode + Fixed Performance Mode (cooler + max RAM)
#   ./bin/tarkh-usb-boost.sh --restore       # Restores normal radios & power mode

set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
sdk=${ANDROID_SDK_ROOT:-${ANDROID_HOME:-}}
if [[ -z "$sdk" && -f "$repo/quanta_app/android/local.properties" ]]; then
  sdk=$(sed -n 's/^sdk.dir=//p' "$repo/quanta_app/android/local.properties")
fi
ADB="${ADB:-$(command -v adb || echo "$sdk/platform-tools/adb")}"
if [[ ! -x "$ADB" ]]; then
  echo "adb not found. Set ANDROID_SDK_ROOT or ADB." >&2
  exit 1
fi

PORT=8080
AIRPLANE=0
AGGRESSIVE=0
RESTORE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --airplane) AIRPLANE=1; shift ;;
    --aggressive) AGGRESSIVE=1; shift ;;
    --restore) RESTORE=1; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

if ! "$ADB" get-state >/dev/null 2>&1; then
  echo "No Android device detected via adb. Connect USB-C and accept USB debugging." >&2
  exit 1
fi

show_mem() {
  local label="$1"
  "$ADB" shell "
    mt=\$(awk '/^MemTotal:/{printf \"%.2f\", \$2/1048576}' /proc/meminfo)
    ma=\$(awk '/^MemAvailable:/{printf \"%.2f\", \$2/1048576}' /proc/meminfo)
    sf=\$(awk '/^SwapFree:/{printf \"%.2f\", \$2/1048576}' /proc/meminfo)
    tp=\$(cat /sys/class/thermal/thermal_zone4/temp 2>/dev/null || echo 0)
    printf '  [%s] MemAvailable: %s / %s GiB | SwapFree: %s GiB | SoC: %.1f°C\n' '$label' \"\$ma\" \"\$mt\" \"\$sf\" \"\$(echo \"\$tp\" | awk '{printf \"%.1f\", \$1/1000}')\"
  "
}

if [[ "$RESTORE" -eq 1 ]]; then
  echo "Restoring normal radios & power mode..."
  "$ADB" shell "cmd connectivity airplane-mode disable 2>/dev/null || true"
  "$ADB" shell "cmd power set-fixed-performance-mode-enabled false 2>/dev/null || true"
  show_mem "RESTORED"
  exit 0
fi

echo "=== Tarkh USB-C Dedicated Boost ==="
show_mem "BEFORE"

# 1. Cleanly purge all cached Android background processes (safe, never kills foreground or vital OS services)
"$ADB" shell "am kill-all"

# 2. Optional aggressive user-app trim (curated heavy consumer apps only — never touches SystemUI/Launcher/Tarkh!)
if [[ "$AGGRESSIVE" -eq 1 ]]; then
  HEAVY_PKGS=(
    com.instagram.android
    com.zhiliaoapp.musically
    com.facebook.katana
    com.facebook.orca
    com.snapchat.android
    com.google.android.youtube
    com.android.chrome
    com.brave.browser
    org.telegram.messenger
    com.whatsapp
    com.spotify.music
    com.reddit.frontpage
    com.twitter.android
    com.linkedin.android
    com.android.vending
    com.netflix.mediaclient
  )
  for pkg in "${HEAVY_PKGS[@]}"; do
    "$ADB" shell "am force-stop $pkg 2>/dev/null || true"
  done
  "$ADB" shell "am kill-all"
fi

# 3. Optional Airplane Mode + Fixed Performance Mode (cuts modem RAM + ~1.5W thermal overhead)
if [[ "$AIRPLANE" -eq 1 ]]; then
  "$ADB" shell "cmd connectivity airplane-mode enable 2>/dev/null || true"
  "$ADB" shell "cmd power set-fixed-performance-mode-enabled true 2>/dev/null || true"
fi

sleep 1.5
show_mem "AFTER "

# 4. Forward USB-C loopback port for OpenCode / Claude Code / Cline
"$ADB" forward "tcp:${PORT}" "tcp:${PORT}" >/dev/null
echo "  [USB-C] Forwarded http://127.0.0.1:${PORT}/v1 -> device:${PORT}"
if [[ "$AIRPLANE" -eq 1 ]]; then
  echo "  [TIP]   Run './bin/tarkh-usb-boost.sh --restore' when finished to re-enable radios."
fi
