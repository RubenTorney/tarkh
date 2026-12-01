#!/bin/sh
# llama-server pour une recette GGUF.
# Sur Android / Termux (ARM) : cœurs les plus rapides, KV q8, flash attention, mmap.
# Ailleurs : jinja, flash attention, boucle locale.
# Hors loopback, API_KEY est obligatoire. La clé n'est pas écrite dans la page.
set -eu
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
MODEL=${1:-${MODEL:-}}
LLAMA=${LLAMA:-llama-server}
CTX=${CTX:-}
KV=${KV:-}
PLATFORM=${PLATFORM:-}

if [ -z "$PLATFORM" ]; then
  if [ -n "${ANDROID_ROOT:-}" ] || [ -d /data/data/com.termux ] || uname -m | grep -Eq 'aarch64|armv7'; then
    PLATFORM=android-arm
  else
    PLATFORM=desktop
  fi
fi

if [ "$PLATFORM" = "android-arm" ]; then
  THREADS=${THREADS:-6}
  CTX=${CTX:-4096}
  KV=${KV:-q8_0}
else
  THREADS=${THREADS:-8}
  CTX=${CTX:-8192}
  KV=${KV:-f16}
fi

if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
  echo "modèle GGUF introuvable: ${MODEL:-<vide>}" >&2
  exit 1
fi

case "$HOST" in
  127.0.0.1|localhost|::1)
    BIND=127.0.0.1
    KEY=""
    ;;
  *)
    if [ -z "${API_KEY:-}" ]; then
      echo "Une clé API est obligatoire hors de la boucle locale." >&2
      exit 2
    fi
    BIND=0.0.0.0
    KEY="--api-key $API_KEY"
    ;;
esac

AFF=""
if [ "$PLATFORM" = "android-arm" ] && [ "${AFFINITY:-auto}" != 0 ]; then
  mask=$(for c in /sys/devices/system/cpu/cpu[0-9]*; do
           f=$c/cpufreq/cpuinfo_max_freq
           [ -r "$f" ] && echo "$(cat "$f") ${c##*cpu}"
         done | sort -k1,1nr -k2,2nr | head -n "$THREADS" | awk '{m += 2^$2} END {if (NR) printf "%x", m}')
  if [ -n "$mask" ]; then
    AFF="-C 0x$mask --cpu-strict 1"
    echo "threads: $THREADS masque 0x$mask"
  fi
fi

MMPROJ=""
if [ "${NO_MMPROJ:-0}" != 1 ]; then
  dir=$(dirname "$MODEL")
  proj=$(find "$dir" -maxdepth 1 -name 'mmproj*.gguf' -type f 2>/dev/null | sort | head -n 1)
  if [ -n "$proj" ]; then
    MMPROJ="--mmproj $proj"
    echo "vision: $proj"
  fi
fi

ARM=""
if [ "$PLATFORM" = "android-arm" ]; then
  ARM="-lm mmap -ctk $KV -ctv $KV -b 512 -ub 512"
fi

echo "profil: $PLATFORM"
echo "OpenAI base: http://${HOST}:${PORT}/v1"
if [ "$BIND" = "127.0.0.1" ]; then
  echo "Clé requise: non"
else
  echo "Clé requise: oui"
fi

# shellcheck disable=SC2086
exec "$LLAMA" -m "$MODEL" --host "$BIND" --port "$PORT" --jinja \
  -np 1 -c "$CTX" -t "$THREADS" -tb "$THREADS" -fa on \
  $AFF $ARM $MMPROJ $KEY
