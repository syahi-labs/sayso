#!/usr/bin/env bash
# Build Sayso.app and Sayso.dmg. Run from anywhere; output goes to <repo>/dist.
#
# Set OFFLINE_MODEL_DIR to a folder (it is filled in if the model is missing) to also build
# Sayso-offline.dmg: the same app with the pinned ggml speech model inside it, hashed against its
# SHA256 right before it is copied in.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DIST="$ROOT/dist"
BUILD="$ROOT/build"
APP="$DIST/Sayso.app"
DMG="$DIST/Sayso.dmg"
OFFLINE_APP="$DIST/offline/Sayso.app"
OFFLINE_DMG="$DIST/Sayso-offline.dmg"
ICON="$ROOT/packaging/Sayso.icns"
# The Finder flag "has a custom icon" (kHasCustomIcon, 0x0400) in a 32-byte FinderInfo record.
CUSTOM_ICON_FINDER_INFO="0000000000000000040000000000000000000000000000000000000000000000"

make_dmg() {  # make_dmg <app> <dmg>
  # The volume shows Sayso's icon: the icon goes in as .VolumeIcon.icns, and the volume's own
  # custom-icon flag is set. hdiutil does not copy that flag from the source folder, so the image
  # is made writable, mounted (hidden from Finder) to set it, then compressed.
  local stage scratch mnt
  stage="$(mktemp -d)"
  scratch="$(mktemp -d)"
  mnt="$scratch/mnt"
  cp -R "$1" "$stage/Sayso.app"
  ln -s /Applications "$stage/Applications"
  cp "$ICON" "$stage/.VolumeIcon.icns"
  hdiutil create -volname "Sayso" -srcfolder "$stage" -ov -format UDRW "$scratch/rw.dmg"
  mkdir "$mnt"
  hdiutil attach -nobrowse -noverify -noautoopen -mountpoint "$mnt" "$scratch/rw.dmg"
  if ! xattr -wx com.apple.FinderInfo "$CUSTOM_ICON_FINDER_INFO" "$mnt"; then
    hdiutil detach "$mnt"
    exit 1
  fi
  hdiutil detach "$mnt"
  hdiutil convert "$scratch/rw.dmg" -format UDZO -ov -o "$2"
  rm -rf "$stage" "$scratch"
}

sign() {  # sign <app>
  # --deep is deprecated by Apple for signing but is the simplest way to sign every nested
  # Mach-O in a PyInstaller bundle ad hoc. Revisit when we sign with a Developer ID.
  codesign --force --deep --sign - "$1"
  codesign --verify --deep --strict "$1"
}

rm -rf "$DIST" "$BUILD"
mkdir -p "$DIST"

echo "==> PyInstaller"
uv run --group build --extra whispercpp --extra smart pyinstaller packaging/sayso.spec --noconfirm \
  --distpath "$DIST" --workpath "$BUILD"

# CI sets SKIP_BUNDLE_CHECK=1 and runs the check as its own visible step.
if [ -z "${SKIP_BUNDLE_CHECK:-}" ]; then
  echo "==> Bundle check (no PyAV, no codecs, whisper.cpp and llama.cpp present)"
  uv run --group build python packaging/check_bundle.py "$APP" --require-whispercpp --require-llama
fi

echo "==> Ad-hoc signature and DMG (downloads the model on first run)"
sign "$APP"
make_dmg "$APP" "$DMG"

if [ -n "${OFFLINE_MODEL_DIR:-}" ]; then
  echo "==> Offline app: fetch and hash the model"
  uv run python packaging/fetch_model.py "$OFFLINE_MODEL_DIR"
  # Hashed again on its own, right before the copy, so what goes in is what was checked.
  uv run python packaging/fetch_model.py "$OFFLINE_MODEL_DIR" --verify
  mkdir -p "$DIST/offline"
  cp -R "$APP" "$OFFLINE_APP"
  mkdir -p "$OFFLINE_APP/Contents/Resources/models"
  cp "$OFFLINE_MODEL_DIR/ggml-large-v3-turbo-q5_0.bin" "$OFFLINE_APP/Contents/Resources/models/"
  echo "==> Ad-hoc signature and DMG (model inside the app)"
  sign "$OFFLINE_APP"
  make_dmg "$OFFLINE_APP" "$OFFLINE_DMG"
fi

echo "==> Sizes"
du -sh "$APP" "$DMG"
if [ -n "${OFFLINE_MODEL_DIR:-}" ]; then
  du -sh "$OFFLINE_APP" "$OFFLINE_DMG"
fi
