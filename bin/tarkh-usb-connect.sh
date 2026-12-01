#!/usr/bin/env bash
# Connect your laptop/workstation to Tarkh running on an Android phone over USB-C.
# Usage:
#   ./bin/tarkh-usb-connect.sh [PHONE_PORT] [LOCAL_PORT]
# Example:
#   ./bin/tarkh-usb-connect.sh 8080 8080
set -euo pipefail

PHONE_PORT="${1:-8080}"
LOCAL_PORT="${2:-8080}"

if ! command -v adb >/dev/null 2>&1; then
  echo "Error: 'adb' not found in PATH."
  echo "Install Android Platform Tools: https://developer.android.com/tools/releases/platform-tools"
  exit 1
fi

DEVICE_LINE="$(adb devices -l | awk 'NR>1 && $2=="device" {print; exit}')"
if [[ -z "$DEVICE_LINE" ]]; then
  echo "No authorized Android device detected over USB."
  echo "1. Plug your phone in via USB-C"
  echo "2. Enable Settings -> Developer Options -> USB Debugging"
  echo "3. Accept the RSA debugging prompt on the phone screen"
  exit 1
fi

echo "Found USB device: ${DEVICE_LINE}"
adb -d forward "tcp:${LOCAL_PORT}" "tcp:${PHONE_PORT}" >/dev/null
echo "USB tunnel active: http://127.0.0.1:${LOCAL_PORT}/v1  -->  Phone:127.0.0.1:${PHONE_PORT}"

AUTH_ARGS=()
if [[ -n "${TARKH_API_KEY:-}" ]]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${TARKH_API_KEY}")
fi

echo ""
echo "Checking /v1/models..."
if RESP="$(curl -fsS --max-time 5 "${AUTH_ARGS[@]}" "http://127.0.0.1:${LOCAL_PORT}/v1/models" 2>/dev/null)"; then
  echo "Server ready: ${RESP}"
  echo ""
  echo "Next step (OpenCode in VS Code / terminal):"
  echo "  opencode --agent phone"
  echo ""
  echo "Teardown when finished:"
  echo "  adb -d forward --remove tcp:${LOCAL_PORT}"
else
  echo "Tunnel is forwarded, but no server answered on phone port ${PHONE_PORT} yet."
  echo "In the Tarkh app on your phone: tap Models -> USB Server and check the port number."
  echo "If the app shows a session API key, run:"
  echo "  TARKH_API_KEY=<key> ./bin/tarkh-usb-connect.sh <phone_port> ${LOCAL_PORT}"
fi
