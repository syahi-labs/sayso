# PyInstaller spec for Sayso.app. Build with packaging/build_dmg.sh (or see README.md).
# One-folder, windowed, menu bar app (LSUIElement, no Dock icon). No PyAV: see stubs/av.
# The menu bar icons are drawn in code at run time. The app icon (Finder, the About box, the DMG,
# the Gatekeeper and Privacy panes) is packaging/Sayso.icns, drawn in code by make_icon.py and
# committed; check_bundle.py fails if the app does not carry it.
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
# whisper.cpp, the default speech backend on Apple Silicon. The pywhispercpp macOS wheel puts the
# compiled module and its libraries (libwhisper, libggml, libggml-base/-cpu/-blas/-metal) at the
# top of site-packages, not inside the package folder, so collect_dynamic_libs("pywhispercpp")
# finds none of them. They are listed from the wheel's own file list and shipped beside each
# other (the module finds them through @loader_path). libggml-metal is listed explicitly because
# PyInstaller's analysis does not see it (otool shows the ggml libraries link it directly, but the
# analysis starts from Python imports and the module's own links). Absent on a build that did
# not install the extra: the build script and CI both pass `--extra whispercpp` and run
# `check_bundle.py --require-whispercpp`, which fails if they are missing.
from importlib import metadata  # noqa: E402

try:
    for _f in metadata.files("pywhispercpp") or []:
        if len(_f.parts) == 1 and (_f.name.startswith("_pywhispercpp") or _f.name.endswith(".dylib")):
            binaries.append((str(_f.locate()), "."))
    datas += copy_metadata("pywhispercpp")
    datas += copy_metadata("requests")   # it brings a NOTICE file (Apache-2.0, section 4)
    hiddenimports += ["pywhispercpp", "pywhispercpp.model", "pywhispercpp.constants", "_pywhispercpp"]
    datas += collect_data_files("pywhispercpp")
except metadata.PackageNotFoundError:
    pass
# llama.cpp, the Polished clean-up (llama-cpp-python, MIT). Its wheel carries its own copy of
# ggml (a different version from whisper.cpp's, so no file name is shared) in llama_cpp/lib, and the
# Python wrapper loads libllama.dylib from that folder next to its own module, so the libraries
# keep that folder inside the app. Three copies of each library are in the wheel (plain, .1 and
# .1.0.0, hard copies not links); the dynamic linker needs the plain name (loaded by the wrapper)
# and the .1 name (what the other libraries link), so the long name is left out. Absent on a build
# without the `smart` extra: the build script and CI pass `--extra smart` and run
# `check_bundle.py --require-llama`, which fails if llama.cpp is missing.
try:
    for _f in metadata.files("llama-cpp-python") or []:
        if (_f.parts[:2] == ("llama_cpp", "lib") and _f.name.endswith(".dylib")
                and _f.name.count(".") <= 2):
            binaries.append((str(_f.locate()), "llama_cpp/lib"))
    datas += copy_metadata("llama-cpp-python")
    datas += copy_metadata("jinja2") + copy_metadata("markupsafe")   # BSD licences, see below
    hiddenimports += ["llama_cpp", "llama_cpp.llama", "llama_cpp._ctypes_extensions"]
except metadata.PackageNotFoundError:
    pass
# the app reads its own version from installed metadata (sayso.__version__)
datas += copy_metadata("syahi-sayso")

# BSD licences ask that their text goes along with a packed copy too. It is in the metadata of each
# package. (Those of the two extras are copied above: without the extra they are not in the app.)
for _pkg in ("click", "fsspec", "httpcore", "httpx", "idna", "numpy", "packaging", "protobuf",
             "psutil", "pycparser"):
    datas += copy_metadata(_pkg)
# The licence texts a binary-only download must carry: Sayso's own LICENSE and NOTICE, the
# third-party notices, and the standard texts they point to (licenses/), for the packages and the
# whisper.cpp, llama.cpp and ggml libraries that ship no text of their own. They land in
# Contents/Resources. check_bundle.py fails the build if any of them is missing.
NOTICE_FILES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")
datas += [(str(ROOT / name), ".") for name in NOTICE_FILES]
datas += [(str(ROOT / "licenses"), "licenses")]
hiddenimports += collect_submodules("sayso")
hiddenimports += ["pynput.keyboard._darwin", "pynput.mouse._darwin"]
# The menu bar app (src/sayso/app/ui.py) imports these frameworks, some of them only inside a
# function, so the import scan alone would not see them. `Sayso selftest --ui` proves they are in.
hiddenimports += ["objc", "AppKit", "Foundation", "PyObjCTools.AppHelper", "AVFoundation",
                  "ServiceManagement", "ApplicationServices", "Quartz", "CoreAudio", "CoreMedia",
                  "CoreFoundation", "huggingface_hub.utils"]

a = Analysis(
    [str(HERE / "entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    # readline: with some Pythons (Anaconda's) it brings GNU readline, which is GPL-3.0. The app
    # needs no line editing, and its terminal commands ask with input(), which works without.
    # From "_pytest" on: tools for tests, colours and installing, which other packages name but
    # the app never uses.
    excludes=["av", "tkinter", "matplotlib", "pytest", "readline",
              "_pytest", "pygments", "setuptools", "_distutils_hack", "distutils"],
    noarchive=False,
)
# direct_url.json records where a package was installed from. For Sayso itself (an editable
# install of this checkout) that is `file://<build folder>`, a path in the builder's home, which
# must not ship in a public download. Nothing reads it at run time. check_bundle.py fails if one
# is left, or if any file holds the builder's home path.
a.datas = [d for d in a.datas if Path(d[0]).name != "direct_url.json"]
# The recording goes through PortAudio, and the end of one can hang for good in the copy that the
# sounddevice wheel holds. The app gets ours in its place, which has its makers' cure
# (packaging/portaudio). What the wheel says about its copy goes too. entry.py sees to it that
# sounddevice takes this one, and check_bundle.py fails if a copy without the cure is left.
PORTAUDIO = ROOT / "build" / "portaudio" / "libportaudio.dylib"
if not PORTAUDIO.is_file():
    raise SystemExit(f"{PORTAUDIO} is missing: packaging/portaudio/build.sh makes it")
PLACE = "_sounddevice_data/portaudio-binaries"
a.binaries = [b for b in a.binaries if Path(b[0]).name != "libportaudio.dylib"]
a.binaries.append((f"{PLACE}/libportaudio.dylib", str(PORTAUDIO), "BINARY"))
a.datas = [d for d in a.datas if not d[0].startswith(f"{PLACE}/")]
# The sounddevice wheel holds PortAudio for macOS and for Windows, and PyInstaller's hook for it
# collects both. The Windows files are of no use on a Mac, and three of them contain Steinberg's
# ASIO SDK (GPL-3.0, or a licence that Steinberg has to sign), so none of them ships.
# check_bundle.py fails if one is left.
WINDOWS = (".dll", ".exe", ".pyd")
a.datas = [d for d in a.datas if not d[0].lower().endswith(WINDOWS)]
a.binaries = [b for b in a.binaries if not b[0].lower().endswith(WINDOWS)]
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
    icon=str(HERE / "Sayso.icns"),  # Contents/Resources/Sayso.icns and CFBundleIconFile
    bundle_identifier=BUNDLE_ID,
    version=PLIST_VERSION,
    info_plist={
        "CFBundleName": "Sayso",
        "CFBundleDisplayName": "Sayso",
        "CFBundleShortVersionString": PLIST_VERSION,
        "CFBundleVersion": PLIST_VERSION,
        # The bundled numpy and onnxruntime are built for macOS 14. check_bundle.py fails when a
        # file needs a newer macOS than this says. The same version is on the front pages, in
        # docs/install.md, docs/developers.md and AGENTS.md.
        "LSMinimumSystemVersion": "14.0",
        "LSUIElement": True,
        "LSApplicationCategoryType": "public.app-category.productivity",
        "NSHighResolutionCapable": True,
        # A menu bar app has no window most of the time. Without these macOS may quit it while
        # idle, and the dictation key would silently stop working.
        "NSSupportsAutomaticTermination": False,
        "NSSupportsSuddenTermination": False,
        "NSHumanReadableCopyright": "Copyright 2026 Syahi Technologies LLP. Apache License 2.0.",
        # The macOS microphone prompt. Kept in step with PRIVACY.md's Microphone section by
        # tests/test_app_guide.py. "By default", because a speech server the person names gets
        # the audio instead.
        "NSMicrophoneUsageDescription": (
            "Sayso uses the microphone only while you dictate or test it. By default, your speech "
            "is turned into text on this Mac."
        ),
    },
)
