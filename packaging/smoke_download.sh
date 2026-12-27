#!/usr/bin/env bash
# Check that a built Sayso.app can fetch its speech model with nothing but what is in the app.
#
# Usage: packaging/smoke_download.sh dist/Sayso.app
#
# It stops after the first megabyte. The app runs with an empty home folder and sees nothing of the
# developer's tools on this machine (plain_mac.sb): the Python inside the app once looked for the
# list of certificate authorities in a folder of the Python that built it, so the download worked
# on the machine of whoever built Sayso and on no other.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$1/Contents/MacOS/Sayso"
WORK="$(mktemp -d)"
pid=""
finish() {
  if [ -n "$pid" ]; then
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true   # it may still be writing into the folder that goes away now
  fi
  rm -rf "$WORK"
}
trap finish EXIT

python3 - "$WORK/quiet.wav" <<'PY'
import sys, wave
with wave.open(sys.argv[1], "wb") as out:
    out.setnchannels(1), out.setsampwidth(2), out.setframerate(16000)
    out.writeframes(bytes(32000))
PY

mkdir "$WORK/empty"
models="$WORK/empty/Library/Application Support/Sayso/models"
# `once` handles one recording, and fetches the model first when there is none.
env -u SSL_CERT_FILE -u SSL_CERT_DIR HOME="$WORK/empty" \
  sandbox-exec -f "$HERE/plain_mac.sb" "$BIN" once --file "$WORK/quiet.wav" > "$WORK/said.txt" 2>&1 &
pid=$!
for _ in $(seq 60); do
  if [ -n "$(find "$models" -name '*.part' -size +1000k 2>/dev/null)" ]; then
    echo "the app fetches its speech model"
    exit 0
  fi
  kill -0 "$pid" 2>/dev/null || break
  sleep 1
done
echo "the app could not fetch its speech model:"
cat "$WORK/said.txt"
exit 1
