#!/usr/bin/env bash
# Build the PortAudio that goes into the app: release 19.7.0 with its makers' cure for a stop that
# can hang for good. Why, and how to drop this folder one day: "PortAudio is built here" in
# packaging/README.md. Nothing of the download is kept.
#
# Usage: packaging/portaudio/build.sh <folder for libportaudio.dylib>
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:?usage: build.sh <folder for libportaudio.dylib>}"

URL="https://files.portaudio.com/archives/pa_stable_v190700_20210406.tgz"
SHA256="47efbf42c77c19a05d22e627d42873e991ec0c1357219c0d74ce6a2948cb2def"
# The library says this in its version text: the commit of 19.7.0, then the pull request of the
# cure. check_bundle.py refuses an app whose PortAudio does not say it.
REVISION="147dd72+sayso.1175"

work="$(mktemp -d "${TMPDIR:-/tmp}/sayso-portaudio.XXXXXX")"
trap 'rm -rf "$work"' EXIT
work="$(cd "$work" && pwd -P)"

curl --fail --silent --show-error --location --proto '=https' --retry 3 --max-time 300 \
  --output "$work/source.tgz" "$URL"
echo "$SHA256  $work/source.tgz" | shasum -a 256 -c -
mkdir "$work/source"
tar -xzf "$work/source.tgz" -C "$work/source" --strip-components 1

patch --force --fuzz=0 -p1 -d "$work/source" -i "$HERE/stop-hang.patch"
# patch also takes a place some lines further on. These are the two files with the cure where it
# belongs, and nothing else in them changed.
(cd "$work/source" && shasum -a 256 -c -) <<'END'
93700ed203d160bf5ab4f98ed860cd4b568e3a3ec38009ddafabcb07ad770adb  src/hostapi/coreaudio/pa_mac_core.c
ef4422266b5f7a2a4989bd73365bb457832fa0fe19d9bc1359868002c5f7b776  src/hostapi/coreaudio/pa_mac_core_internal.h
END

# As the makers of sounddevice build it, but only for the Macs that the app runs on. The last flag
# keeps the name of the temporary folder out of the library.
cmake -S "$work/source" -B "$work/build" \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -D CMAKE_OSX_ARCHITECTURES=arm64 \
  -D CMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
  -D CMAKE_C_FLAGS="-DPA_GIT_REVISION=$REVISION \"-ffile-prefix-map=$work/=\""
cmake --build "$work/build" --target portaudio

mkdir -p "$OUT"
cp "$work/build/libportaudio.dylib" "$OUT/"
