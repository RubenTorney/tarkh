#!/usr/bin/env bash
# Connect your laptop/workstation to Tarkh running on an Android phone over USB-C.
# Usage:
#   ./bin/tarkh-usb-connect.sh [PHONE_PORT] [LOCAL_PORT]
#   TARKH_API_KEY=<key> ./bin/tarkh-usb-connect.sh 8080 8080
set -euo pipefail

PHONE_PORT="${1:-8080}"
LOCAL_PORT="${2:-8080}"

if ! command -v adb >/dev/null 2>&1; then
  echo "Error: 'adb' not found in PATH."
  echo "Install Android Platform Tools: https://developer.android.com/tools/releases/platform-tools"
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
HEALTH_FILE="${TMP_DIR}/health.json"
MODELS_FILE="${TMP_DIR}/models.json"

DEVICE_LINE="$(adb devices -l | awk 'NR>1 && $2=="device" && $1 !~ /^emulator-/ {print; exit}')"
if [[ -z "$DEVICE_LINE" ]]; then
  echo "No authorized physical Android device detected over USB."
  echo "1. Plug your phone in via USB-C"
  echo "2. Enable Settings -> Developer Options -> USB Debugging"
  echo "3. Accept the RSA debugging prompt on the phone screen"
  exit 1
fi

echo "Found USB device: ${DEVICE_LINE}"
adb -d forward --remove "tcp:${LOCAL_PORT}" >/dev/null 2>&1 || true
adb -d forward "tcp:${LOCAL_PORT}" "tcp:${PHONE_PORT}" >/dev/null
echo "USB tunnel active: http://127.0.0.1:${LOCAL_PORT}/  -->  Phone:127.0.0.1:${PHONE_PORT}"

echo ""
echo "Checking /health..."
HEALTH_CODE="$(curl -sS --max-time 4 -o "$HEALTH_FILE" -w '%{http_code}' "http://127.0.0.1:${LOCAL_PORT}/health" 2>/dev/null || echo "000")"
if [[ "$HEALTH_CODE" == "200" ]]; then
  echo "Engine health OK: $(cat "$HEALTH_FILE")"
elif [[ "$HEALTH_CODE" == "401" ]]; then
  echo "Engine is reachable on port ${LOCAL_PORT} (Bearer API key required)."
else
  echo "Tunnel is forwarded, but no server answered on phone port ${PHONE_PORT} yet (HTTP ${HEALTH_CODE})."
  echo "In the Tarkh app: load a local GGUF model, then open Models -> Share -> USB-C and check the port."
  exit 1
fi

AUTH_ARGS=()
if [[ -n "${TARKH_API_KEY:-}" ]]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${TARKH_API_KEY}")
fi

MODELS_CODE="$(curl -sS --max-time 4 "${AUTH_ARGS[@]}" -o "$MODELS_FILE" -w '%{http_code}' "http://127.0.0.1:${LOCAL_PORT}/v1/models" 2>/dev/null || echo "000")"
if [[ "$MODELS_CODE" == "200" ]]; then
  echo "Authenticated /v1/models OK: $(cat "$MODELS_FILE")"
elif [[ "$MODELS_CODE" == "401" ]]; then
  echo "Server is LIVE, protected by your Tarkh Bearer API key (HTTP 401 without key)."
  echo "Pass TARKH_API_KEY=<key> (copied from Models -> Share -> Developer options) to verify auth."
fi

echo ""
echo "Ready!"
echo "  Zero-install Web UI : http://127.0.0.1:${LOCAL_PORT}/"
echo "  OpenAI Base URL     : http://127.0.0.1:${LOCAL_PORT}/v1"
echo "Auto-reconnect watchdog alternative:"
echo "  python3 bin/tarkh-bridge.py --usb --phone-port ${PHONE_PORT} --port ${LOCAL_PORT}"
echo "Teardown when finished:"
echo "  adb -d forward --remove tcp:${LOCAL_PORT}"
