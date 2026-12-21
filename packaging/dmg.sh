# Sourced by build_dmg.sh (and by the slow DMG tests): make_dmg <app> <dmg>.
#
# Makes the installer disk image: the app, an Applications shortcut, and Sayso's icon as the
# volume icon. The icon goes in as .VolumeIcon.icns and the volume's own custom-icon Finder flag
# is set. hdiutil does not copy that flag from the source folder, so the image is made writable,
# mounted (hidden from Finder) to set it, then compressed. Whatever happens, the volume is detached
# (retried, then forced) and both temp folders are removed; on a failure no output is left.

DMG_ICON="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/Sayso.icns"
# The Finder flag "has a custom icon" (kHasCustomIcon, 0x0400) in a 32-byte FinderInfo record.
CUSTOM_ICON_FINDER_INFO="0000000000000000040000000000000000000000000000000000000000000000"

make_dmg() (  # a subshell, so its EXIT trap and variables stay its own
  set -euo pipefail
  app="$1"
  out="$2"
  # Empty until made, and the trap set before the first mktemp, so a failure at any point
  # (even creating the second folder) still removes what exists. Cleanup skips empty paths.
  stage=""
  scratch=""
  mnt=""
  mounted=""

  detach() {
    hdiutil detach "$mnt" && return 0
    sleep 2
    hdiutil detach "$mnt" && return 0
    hdiutil detach -force "$mnt"
  }
  cleanup() {
    local status=$?
    if [ -n "$mounted" ]; then
      detach || echo "make_dmg: could not detach $mnt" >&2
    fi
    for dir in "$stage" "$scratch"; do
      if [ -n "$dir" ]; then rm -rf -- "$dir"; fi
    done
    if [ "$status" -ne 0 ]; then
      rm -f "$out"
    fi
  }
  trap cleanup EXIT

  stage="$(mktemp -d "${TMPDIR:-/tmp}/sayso-dmg-stage.XXXXXX")"
  scratch="$(mktemp -d "${TMPDIR:-/tmp}/sayso-dmg-scratch.XXXXXX")"
  mnt="$scratch/mnt"
  cp -R "$app" "$stage/Sayso.app"
  ln -s /Applications "$stage/Applications"
  cp "$DMG_ICON" "$stage/.VolumeIcon.icns"
  hdiutil create -volname "Sayso" -srcfolder "$stage" -ov -format UDRW "$scratch/rw.dmg"
  mkdir "$mnt"
  hdiutil attach -nobrowse -noverify -noautoopen -mountpoint "$mnt" "$scratch/rw.dmg"
  mounted=1
  xattr -wx com.apple.FinderInfo "$CUSTOM_ICON_FINDER_INFO" "$mnt"
  detach
  mounted=""
  hdiutil convert "$scratch/rw.dmg" -format UDZO -ov -o "$out"
)
