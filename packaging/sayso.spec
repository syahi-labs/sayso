# PyInstaller spec for Sayso.app. Build with packaging/build_dmg.sh (or see README.md).
# One-folder, windowed, menu-bar style app (no Dock icon). No PyAV: see stubs/av.
import sys
import tomllib
from pathlib import Path

from PyInstaller.utils.hooks import copy_metadata, collect_data_files, collect_dynamic_libs, collect_submodules

HERE = Path(SPECPATH).resolve()
ROOT = HERE.parent
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


sys.path.insert(0, str(HERE))
from plist_version import plist_version  # noqa: E402

PLIST_VERSION = plist_version(VERSION)
BUNDLE_ID = "sh.syahi.sayso"

# The real PyAV is excluded by name, so neither it nor its FFmpeg dylibs (libx264, libx265,
# libav*) can be collected. faster-whisper still imports `av` at module level, so a tiny
# stand-in package is shipped as plain data next to the app code; the frozen app has the
# bundle folder on sys.path, so `import av` finds it. See stubs/av/__init__.py.
STUB_AV = HERE / "stubs" / "av" / "__init__.py"

datas, binaries, hiddenimports = [(str(STUB_AV), "av")], [], []
for pkg in ("faster_whisper", "ctranslate2", "tokenizers", "onnxruntime", "sounddevice", "_sounddevice_data"):
    try:
        datas += collect_data_files(pkg)
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass
# the app reads its own version from installed metadata (sayso.__version__)
datas += copy_metadata("syahi-sayso")
hiddenimports += collect_submodules("sayso")
hiddenimports += ["pynput.keyboard._darwin", "pynput.mouse._darwin"]

a = Analysis(
    [str(HERE / "entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    excludes=["av", "tkinter", "matplotlib", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Sayso",
    console=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="Sayso")
app = BUNDLE(
    coll,
    name="Sayso.app",
    icon=None,  # TODO: app icon arrives with the menu-bar PR
    bundle_identifier=BUNDLE_ID,
    version=PLIST_VERSION,
    info_plist={
        "CFBundleName": "Sayso",
        "CFBundleDisplayName": "Sayso",
        "CFBundleShortVersionString": PLIST_VERSION,
        "CFBundleVersion": PLIST_VERSION,
        "LSMinimumSystemVersion": "13.0",
        "LSUIElement": True,
        "NSHighResolutionCapable": True,
        "NSMicrophoneUsageDescription": (
            "Sayso listens to your microphone only while you hold the dictation key, "
            "so it can turn what you say into text. Audio is processed on this Mac."
        ),
    },
)
