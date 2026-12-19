#!/usr/bin/env bash
# Build Sayso.app and Sayso.dmg. Run from anywhere; output goes to <repo>/dist.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DIST="$ROOT/dist"
BUILD="$ROOT/build"
APP="$DIST/Sayso.app"
DMG="$DIST/Sayso.dmg"

rm -rf "$DIST" "$BUILD"
mkdir -p "$DIST"

echo "==> PyInstaller"
uv run --group build pyinstaller packaging/sayso.spec --noconfirm --distpath "$DIST" --workpath "$BUILD"

echo "==> Bundle check (no PyAV, no codecs)"
uv run python packaging/check_bundle.py "$APP"

echo "==> Ad-hoc signature"
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

echo "==> DMG"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp -R "$APP" "$STAGE/Sayso.app"
ln -s /Applications "$STAGE/Applications"
hdiutil create -volname "Sayso" -srcfolder "$STAGE" -ov -format UDZO "$DMG"

echo "==> Sizes"
du -sh "$APP" "$DMG"
