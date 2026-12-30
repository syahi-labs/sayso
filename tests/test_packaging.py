"""The PyAV stand-in and the bundle check. No bundle is built here."""
from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.metadata
import importlib.util
import os
import plistlib
import re
import shutil
import struct
import subprocess
import sys
import textwrap
import types
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

PACKAGING = Path(__file__).resolve().parent.parent / "packaging"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def stub():
    return _load("sayso_av_stub", PACKAGING / "stubs" / "av" / "__init__.py")


@pytest.fixture(scope="module")
def check():
    return _load("sayso_check_bundle", PACKAGING / "check_bundle.py")


def test_stub_names_the_missing_feature(stub):
    with pytest.raises(RuntimeError, match="audio file decoding is not available in the Sayso app"):
        stub.open
    with pytest.raises(RuntimeError, match="audio file decoding is not available"):
        stub.audio.resampler.AudioResampler


def test_stub_error_is_both_kinds(stub):
    # hasattr and getattr-with-default treat it as a missing attribute; real use gets a RuntimeError.
    assert not hasattr(stub, "open")
    assert getattr(stub, "open", "fallback") == "fallback"
    with pytest.raises(AttributeError):
        stub.open
    with pytest.raises(RuntimeError):
        stub.open


def test_faster_whisper_imports_against_the_stub(stub):
    saved = dict(sys.modules)
    try:
        for name in [n for n in sys.modules if n == "av" or n.startswith(("av.", "faster_whisper"))]:
            del sys.modules[name]
        sys.modules["av"] = stub
        for name in ("faster_whisper.audio", "faster_whisper.transcribe", "faster_whisper.vad"):
            importlib.import_module(name)
        import faster_whisper.audio as audio
        assert audio.av is stub
        with pytest.raises(RuntimeError, match="not available in the Sayso app"):
            audio.decode_audio("nope.wav")
    finally:
        sys.modules.clear()
        sys.modules.update(saved)


def test_stub_keeps_dunder_lookups_ordinary(stub):
    with pytest.raises(AttributeError):
        stub.__wrapped__
    assert not hasattr(stub, "__not_a_real_dunder__")


ROOT = PACKAGING.parent


def _add_notices(app: Path) -> None:
    resources = app / "Contents" / "Resources"
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
        shutil.copyfile(ROOT / name, resources / name)
    shutil.copytree(ROOT / "licenses", resources / "licenses")


def _add_icon(app: Path) -> None:
    shutil.copyfile(PACKAGING / "Sayso.icns", app / "Contents" / "Resources" / "Sayso.icns")
    (app / "Contents" / "Info.plist").write_bytes(
        plistlib.dumps({"CFBundleIdentifier": "sh.syahi.sayso", "CFBundleIconFile": "Sayso.icns",
                        "LSMinimumSystemVersion": "14.0"}))


# As much of the app's PortAudio as the check looks at (tests/test_portaudio.py).
CURED = b"PortAudio V19.7.0-devel, revision 147dd72+sayso.1175\0PortAudio.CoreAudio.startStop\0"


def _make_app(tmp_path: Path, with_stub: bool = True) -> Path:
    app = tmp_path / "Sayso.app"
    (app / "Contents" / "Resources").mkdir(parents=True)
    (app / "Contents" / "Resources" / "libportaudio.dylib").write_bytes(CURED)
    _add_notices(app)
    _add_icon(app)
    if with_stub:
        av = app / "Contents" / "Resources" / "av"
        av.mkdir()
        (av / "__init__.py").write_text(
            (PACKAGING / "stubs" / "av" / "__init__.py").read_text(encoding="utf-8"), encoding="utf-8")
    return app


def test_clean_bundle_passes(check, tmp_path):
    assert check.problems(_make_app(tmp_path)) == []


@pytest.mark.parametrize("bad", [
    "Contents/Frameworks/libx264.164.dylib",
    "Contents/Frameworks/libx265.215.dylib",
    "Contents/Frameworks/libavcodec.61.dylib",
    "Contents/Resources/av.libs/libavutil.dylib",
    "Contents/Resources/av-14.0.1.dist-info/METADATA",
])
def test_codec_or_pyav_files_fail(check, tmp_path, bad):
    app = _make_app(tmp_path)
    target = app / bad
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("x")
    assert check.problems(app)


def test_real_av_package_fails(check, tmp_path):
    app = _make_app(tmp_path, with_stub=False)
    av = app / "Contents" / "Resources" / "av"
    av.mkdir()
    (av / "__init__.py").write_text("# the real thing\n")
    (av / "container.cpython-311-darwin.so").write_text("x")
    assert check.problems(app)


def test_missing_stub_fails(check, tmp_path):
    assert check.problems(_make_app(tmp_path, with_stub=False))


def test_unknown_dylib_name_fails(check, tmp_path):
    app = _make_app(tmp_path)
    (app / "Contents" / "Frameworks").mkdir()
    (app / "Contents" / "Frameworks" / "libfoo.9.dylib").write_bytes(b"x")
    assert any("unexpected dylib" in p for p in check.problems(app))


def test_renamed_codec_in_hidden_dylibs_folder_fails(check, tmp_path):
    app = _make_app(tmp_path)
    for hidden in (".dylibs", "__dot__dylibs"):
        d = app / "Contents" / "Frameworks" / "numpy" / hidden
        d.mkdir(parents=True)
        (d / "libtotallyfine.1.dylib").write_bytes(b"x")
    found = check.problems(app)
    assert sum("unexpected dylib" in p for p in found) == 2


def test_expected_dylib_name_in_hidden_folder_passes(check, tmp_path):
    app = _make_app(tmp_path)
    d = app / "Contents" / "Frameworks" / "ctranslate2" / "__dot__dylibs"
    d.mkdir(parents=True)
    (d / "libctranslate2.4.8.2.dylib").write_bytes(b"not macho")
    assert check.problems(app) == []


MACHO = b"\xcf\xfa\xed\xfe" + b"\0" * 12


def no_minimum(path):
    """In place of `otool_minimum_macos` for the stand-in files, which `otool` cannot read."""
    return []


def test_codec_link_in_a_macho_fails(check, tmp_path):
    app = _make_app(tmp_path)
    (app / "Contents" / "Frameworks").mkdir()
    (app / "Contents" / "Frameworks" / "thing.so").write_bytes(MACHO)
    found = check.problems(app, linked=lambda p: ["/usr/lib/libSystem.B.dylib", "@rpath/libdav1d.7.dylib"],
                          rpaths_of=lambda p: [], minimum_of=no_minimum)
    assert any("libdav1d" in p for p in found)
    assert check.problems(app, linked=lambda p: ["/usr/lib/libSystem.B.dylib"],
                          rpaths_of=lambda p: [], minimum_of=no_minimum) == []


@pytest.mark.parametrize("needle", [b"x264", b"x265", b"avcodec_open2"])
def test_codec_bytes_in_a_macho_fail(check, tmp_path, needle):
    app = _make_app(tmp_path)
    (app / "Contents" / "Frameworks").mkdir()
    (app / "Contents" / "Frameworks" / "thing.so").write_bytes(MACHO + b"..." + needle)
    assert check.problems(app, linked=lambda p: [], rpaths_of=lambda p: [], minimum_of=no_minimum)


@pytest.mark.parametrize("version,expected", [
    ("0.1.0.dev0", "0.1.0"), ("1.2.3", "1.2.3"), ("1.2.3rc1", "1.2.3"), ("2.0b3", "2.0"),
    ("1.0.0+local", "1.0.0"), ("junk", "0.0.0"),
])
def test_plist_version_strips_prerelease(version, expected):
    mod = _load("sayso_plist_version", PACKAGING / "plist_version.py")
    assert mod.plist_version(version) == expected


# ---- whisper.cpp in the bundle and the offline installer -----------------------------------------

WHISPERCPP_FILES = ["_pywhispercpp.cpython-311-darwin.so", "libwhisper.1.dylib", "libwhisper.1.8.5.dylib",
                    "libggml.0.dylib", "libggml-base.0.13.1.dylib", "libggml-cpu.0.dylib",
                    "libggml-blas.0.dylib", "libggml-metal.0.13.1.dylib"]


def _with_whispercpp(app: Path, names=WHISPERCPP_FILES) -> Path:
    frameworks = app / "Contents" / "Frameworks"
    frameworks.mkdir(parents=True, exist_ok=True)
    for name in names:
        (frameworks / name).write_bytes(b"not macho")
    return app


def test_the_whispercpp_libraries_are_allowed(check, tmp_path):
    app = _with_whispercpp(_make_app(tmp_path))
    assert check.problems(app) == []
    assert check.problems(app, require_whispercpp=True) == []


@pytest.mark.parametrize("lookalike", ["libwhisperx.1.dylib", "libggml-cuda.0.dylib", "libggmlx.dylib"])
def test_a_lookalike_of_a_whispercpp_library_is_not_allowed(check, tmp_path, lookalike):
    app = _with_whispercpp(_make_app(tmp_path), [lookalike])
    assert any("unexpected dylib" in p for p in check.problems(app))


def test_a_bundle_without_the_metal_library_fails_when_whispercpp_is_required(check, tmp_path):
    names = [n for n in WHISPERCPP_FILES if "metal" not in n]
    app = _with_whispercpp(_make_app(tmp_path), names)
    assert check.problems(app) == []                       # allowed, just not required
    found = check.problems(app, require_whispercpp=True)
    assert any("libggml-metal" in p for p in found)


def test_a_bundle_without_whispercpp_fails_when_it_is_required(check, tmp_path):
    assert len(check.problems(_make_app(tmp_path), require_whispercpp=True)) == len(check.REQUIRED_WHISPERCPP)


def test_a_codec_inside_the_whispercpp_folder_still_fails(check, tmp_path):
    app = _with_whispercpp(_make_app(tmp_path))
    (app / "Contents" / "Frameworks" / "libx264.165.dylib").write_bytes(b"x")
    assert check.problems(app, require_whispercpp=True)


# ---- no Windows files, no GNU readline, and a notice for every library ---------------------------

PORTAUDIO = "_sounddevice_data/portaudio-binaries/"


@pytest.mark.parametrize("name, start", [
    ("libportaudio64bit-asio.dll", b"MZ\x90"), ("libportaudioarm64.DLL", b""), ("cli-64.exe", b""),
    ("module.pyd", b""), ("renamed.bin", b"MZ\x90\x00"),
])
def test_a_windows_file_fails(check, tmp_path, name, start):
    app = _make_app(tmp_path)
    folder = app / "Contents" / "Resources" / PORTAUDIO
    folder.mkdir(parents=True)
    (folder / "README.md").write_text("M", encoding="utf-8")   # shorter than what is looked for
    assert check.problems(app) == []
    (folder / name).write_bytes(start)
    assert check.problems(app) == [f"Windows file in bundle: Contents/Resources/{PORTAUDIO}{name}"]


@pytest.mark.parametrize("name, data", [("cli-64.exe", b""), ("SETUP.EXE", b""), ("tool.bin", b"MZ\x90")])
def test_a_windows_file_inside_a_zip_fails(check, tmp_path, name, data):
    app = _make_app(tmp_path)
    file = app / "Contents" / "Resources" / "tools.zip"
    file.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(file, "w") as z:
        z.writestr("readme.txt", "M")
    assert check.problems(app) == []
    with zipfile.ZipFile(file, "a") as z:
        z.writestr(name, data)
    assert check.problems(app) == [
        f"Windows file in bundle: Contents/Resources/tools.zip (packed tools.zip:{name})"]


def test_the_spec_leaves_the_windows_files_out():
    """Its own lines, run on lists as PyInstaller makes them: name in the app, source, kind."""
    spec = (PACKAGING / "sayso.spec").read_text(encoding="utf-8")
    code = spec[spec.index("WINDOWS = ("):spec.index("pyz = PYZ")]
    readme = (PORTAUDIO + "README.md", "/wheel/README.md", "DATA")
    mac = (PORTAUDIO + "libportaudio.dylib", "/wheel/libportaudio.dylib", "BINARY")
    windows = [(PORTAUDIO + name, "/wheel/" + name, "BINARY") for name in (
        "libportaudio64bit-asio.dll", "libportaudio64bit.dll", "LIBPORTAUDIO.DLL", "cli.exe", "m.pyd")]
    a = types.SimpleNamespace(datas=[readme, *windows], binaries=[*windows, mac])
    exec(compile(code, "sayso.spec", "exec"), {"a": a})
    assert a.datas == [readme] and a.binaries == [mac]


@pytest.mark.parametrize("name", ["libreadline.8.dylib", "libncursesw.6.dylib", "libtinfow.6.dylib"])
def test_gnu_readline_and_what_comes_with_it_stay_out_of_the_app(check, tmp_path, name):
    """GPL-3.0. Some Pythons for the Mac bring it, with the libraries it needs."""
    app = _make_app(tmp_path)
    lib = app / "Contents" / "Frameworks" / name
    lib.parent.mkdir()
    lib.write_text("x")
    assert check.problems(app) == [f"unexpected dylib: Contents/Frameworks/{name}"]


def test_the_spec_leaves_out_what_no_notice_names():
    spec = (PACKAGING / "sayso.spec").read_text(encoding="utf-8")
    excludes, = re.findall(r"^    excludes=(\[.*?\]),$", spec, re.M | re.S)
    # Behind readline: tools that no notice names, because the app has no use for them.
    assert {"readline", "av", "pytest", "_pytest", "pygments", "setuptools", "_distutils_hack",
            "distutils"} <= set(ast.literal_eval(excludes))


def test_the_notices_name_every_library_the_app_may_carry(check):
    """`LIBRARIES` holds a few words of each notice: a bare name also stands in other sections."""
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for name, words in check.LIBRARIES.items():
        assert notices.count(words) == 1, (name, words)
        plain = name.split("(")[0].replace(r"\.\d+", ".11")
        assert check.ALLOWED_DYLIB.match(f"lib{plain}.1.dylib"), name


def test_the_app_carries_the_licence_text_of_every_bsd_package():
    """The text is in the package's metadata, which PyInstaller leaves out unless it is told.
    requests is Apache-2.0, but it brings a NOTICE file that has to go along as well."""
    spec = (PACKAGING / "sayso.spec").read_text(encoding="utf-8")
    listed, = re.findall(r"^for _pkg in (\(.*?\)):\n    datas \+= copy_metadata\(_pkg\)$", spec,
                         re.M | re.S)
    copied = set(ast.literal_eval(listed)) | set(re.findall(r'copy_metadata\("([\w-]+)"\)', spec))
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    needed = set(re.findall(r"^\| ([\w.-]+)[^|]*\| [^|]*\| (?:all|macOS) \| [^|]*BSD-[23]-Clause",
                            notices, re.M))
    needed = needed - {"av"} | {"requests"}   # the app holds a small stand-in instead of PyAV
    assert {"jinja2", "numpy", "psutil"} <= needed <= copied, needed - copied
    # what comes with an extra is copied where that extra is, so a build without it still works
    extras = set(re.findall(r"^\| ([\w.-]+) \(extra", notices, re.M))
    assert "jinja2" in extras and not extras & set(ast.literal_eval(listed))
    for name in needed:
        try:
            files = [str(file).upper() for file in importlib.metadata.files(name)]
        except importlib.metadata.PackageNotFoundError:
            continue                          # it comes with an extra that is not installed here
        assert any("DIST-INFO" in file and "LICENSE" in file for file in files), name


def test_a_release_is_built_with_the_python_that_the_notices_describe():
    flow = (ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    sync, = re.findall(r"^        run: uv sync .*$", flow.split("\n  first-run:\n")[0], re.M)
    assert " --python /Library/Frameworks/Python.framework/Versions/3.11/bin/python3.11 " in sync


def test_the_notices_lead_to_the_way_to_swap_pynput():
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert ("https://github.com/syahi-labs/sayso/blob/main/packaging/README.md"
            "#your-own-version-of-pynput") in notices
    page = (PACKAGING / "README.md").read_text(encoding="utf-8")
    section = page.split("## Your own version of pynput\n")[1].split("\n## ")[0]
    # Without these, `uv run` puts the locked pynput back.
    assert "uv run --no-sync sayso app" in section
    assert "UV_NO_SYNC=1 ./packaging/build_dmg.sh" in section
    assert "uv pip install /path/to/your/pynput" in section


def test_the_licence_of_python_is_the_original_text_and_travels_with_the_app():
    originals = {   # CPython v3.11.9: LICENSE and Doc/license.rst
        "Python-3.11.txt": "3b2f81fe21d181c499c59a256c8e1968455d6689d269aa85373bfb6af41da3bf",
        "Python-3.11-included-software.rst":
            "2b734ec5975b21b29ae8b9756a00fc3dfe701abe51687cec4c98a21c51005bca"}
    for file, digest in originals.items():
        assert hashlib.sha256((ROOT / "licenses" / file).read_bytes()).hexdigest() == digest
        for name in ("THIRD_PARTY_NOTICES.md", "licenses/README.md"):
            assert f"{file}`" in (ROOT / name).read_text(encoding="utf-8"), (name, file)


def test_the_log_of_a_build_names_the_shared_libraries(check, tmp_path, capsys):
    app = _make_app(tmp_path)
    assert check.main(["check_bundle.py", str(app)]) == 0
    assert "shared libraries in the app: \n" in capsys.readouterr().out
    lib = app / "Contents" / "Frameworks"
    lib.mkdir()
    for name in ("libz.1.dylib", "Python", "_ssl.so"):
        (lib / name).write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 8)
    (lib / "again").mkdir()
    (lib / "again" / "libz.1.dylib").write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 8)
    (lib / "libssl.dylib").symlink_to("libz.1.dylib")
    (lib / "notes.txt").write_text("not a library", encoding="utf-8")
    program = app / "Contents" / "MacOS"
    program.mkdir(exist_ok=True)
    (program / "Sayso").write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 8)   # no library: the app itself
    assert check.shared_libraries(app) == ["Python", "libz.1.dylib"]


def test_the_model_inside_the_offline_app_is_not_a_problem(check, tmp_path):
    app = _with_whispercpp(_make_app(tmp_path))
    models = app / "Contents" / "Resources" / "models"
    models.mkdir()
    (models / "ggml-large-v3-turbo-q5_0.bin").write_bytes(b"\x00" * 64)
    assert check.problems(app, require_whispercpp=True) == []


def test_the_build_script_bundles_the_pinned_default_model():
    from sayso.stt.models import DEFAULT_MODEL, get_model
    script = (PACKAGING / "build_dmg.sh").read_text(encoding="utf-8")
    assert get_model(DEFAULT_MODEL).filename in script
    assert "Sayso-offline.dmg" in script and "fetch_model.py" in script


def test_fetch_model_checks_the_pinned_hash(monkeypatch, tmp_path, capsys):
    fetch = _load("sayso_fetch_model", PACKAGING / "fetch_model.py")
    calls = []
    monkeypatch.setattr(fetch, "ensure_model", lambda name, folder: calls.append("ensure"))
    monkeypatch.setattr(fetch, "verify_model", lambda name, folder: False)
    assert fetch.main(["fetch_model.py", str(tmp_path)]) == 1 and calls == ["ensure"]
    assert "SHA256" in capsys.readouterr().err
    monkeypatch.setattr(fetch, "verify_model", lambda name, folder: True)
    calls.clear()
    assert fetch.main(["fetch_model.py", str(tmp_path), "--verify"]) == 0 and calls == []
    assert fetch.main(["fetch_model.py"]) == 2


# ---- every link resolves inside the bundle -------------------------------------------------------

def _linked_layout(tmp_path: Path, links: dict, rpaths: dict, drop: str = ""):
    """An app whose Mach-O files are named in `links` ({file name: its links}); `rpaths` is
    {file name: its LC_RPATHs}. Files are fake Mach-Os in Contents/Frameworks, the executable is
    Contents/MacOS/Sayso."""
    app = _make_app(tmp_path)
    frameworks, macos = app / "Contents" / "Frameworks", app / "Contents" / "MacOS"
    frameworks.mkdir()
    macos.mkdir()
    for name in [*links, "libggml-base.0.13.1.dylib", "libz.1.dylib"]:
        if name != drop:
            (frameworks / name).write_bytes(MACHO)
    (macos / "Sayso").write_bytes(MACHO)

    def linked(path):
        return links.get(path.name, [])

    def rpaths_of(path):
        return rpaths.get(path.name, [])
    return app, linked, rpaths_of


GOOD = {"libwhisper.1.dylib": ["@rpath/libggml-base.0.13.1.dylib", "/usr/lib/libc++.1.dylib",
                               "/System/Library/Frameworks/Accelerate.framework/Accelerate"],
        "_pywhispercpp.so": ["@loader_path/libz.1.dylib"],
        "Sayso": ["@executable_path/../Frameworks/libz.1.dylib"]}


def test_the_current_layout_resolves(check, tmp_path):
    app, linked, rpaths_of = _linked_layout(tmp_path, GOOD, {"libwhisper.1.dylib": ["@loader_path"]})
    assert check.problems(app, linked=linked, rpaths_of=rpaths_of, expect_archive=False,
                          minimum_of=no_minimum) == []


def test_a_broken_rpath_link_fails(check, tmp_path):
    app, linked, rpaths_of = _linked_layout(tmp_path, GOOD, {"libwhisper.1.dylib": ["@loader_path"]},
                                            drop="libggml-base.0.13.1.dylib")
    found = check.problems(app, linked=linked, rpaths_of=rpaths_of, minimum_of=no_minimum)
    assert any("libggml-base.0.13.1.dylib" in p and "does not resolve" in p for p in found)


def test_an_rpath_link_with_no_rpath_fails(check, tmp_path):
    app, linked, rpaths_of = _linked_layout(tmp_path, GOOD, {})
    assert any("libggml-base" in p for p in check.problems(app, linked=linked, rpaths_of=rpaths_of,
                                                           minimum_of=no_minimum))


def test_the_executables_rpath_counts(check, tmp_path):
    app, linked, rpaths_of = _linked_layout(
        tmp_path, GOOD, {"Sayso": ["@executable_path/../Frameworks"]})
    assert check.problems(app, linked=linked, rpaths_of=rpaths_of, expect_archive=False,
                          minimum_of=no_minimum) == []


def test_a_link_to_a_file_outside_the_bundle_fails(check, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "libz.1.dylib").write_bytes(MACHO)
    app, linked, rpaths_of = _linked_layout(
        tmp_path, {"libwhisper.1.dylib": ["@rpath/libz.1.dylib"]},
        {"libwhisper.1.dylib": [str(outside)]})
    assert any("libz.1.dylib" in p for p in check.problems(app, linked=linked, rpaths_of=rpaths_of,
                                                           minimum_of=no_minimum))


def test_an_absolute_link_outside_the_system_fails(check, tmp_path):
    app, linked, rpaths_of = _linked_layout(
        tmp_path, {"libwhisper.1.dylib": ["/opt/homebrew/lib/libomp.dylib"]}, {})
    assert any("/opt/homebrew/lib/libomp.dylib" in p
               for p in check.problems(app, linked=linked, rpaths_of=rpaths_of, minimum_of=no_minimum))


def test_a_broken_loader_path_link_fails(check, tmp_path):
    app, linked, rpaths_of = _linked_layout(
        tmp_path, {"_pywhispercpp.so": ["@loader_path/libgone.dylib"]}, {})
    assert any("libgone.dylib" in p for p in check.problems(app, linked=linked, rpaths_of=rpaths_of,
                                                            minimum_of=no_minimum))


def test_otool_links_ignores_the_files_own_install_name(check, monkeypatch):
    def fake(*args):
        if args[0] == "-D":
            return "x.dylib:\n@rpath/libx.dylib\n"
        return ("x.dylib:\n\t@rpath/libx.dylib (compatibility version 0.0.0)\n"
                "\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0)\n")
    monkeypatch.setattr(check, "_otool", fake)
    assert check.otool_links(Path("x.dylib")) == ["/usr/lib/libSystem.B.dylib"]


def test_otool_rpaths_reads_lc_rpath(check, monkeypatch):
    monkeypatch.setattr(check, "_otool", lambda *a: (
        "Load command 9\n          cmd LC_RPATH\n      cmdsize 32\n"
        "         path @loader_path (offset 12)\nLoad command 10\n          cmd LC_UUID\n"))
    assert check.otool_rpaths(Path("x")) == ["@loader_path"]


# ---- the oldest macOS the app opens on -------------------------------------------------------------

def test_otool_minimum_macos_reads_both_load_commands(check, monkeypatch):
    monkeypatch.setattr(check, "_otool", lambda *a: (
        "Load command 8\n      cmd LC_BUILD_VERSION\n  cmdsize 32\n platform 1\n    minos 14.0\n"
        "      sdk 15.2\n   ntools 1\n     tool 3\n  version 1115.7.3\n"
        "Load command 9\n      cmd LC_VERSION_MIN_MACOSX\n  cmdsize 16\n  version 10.9\n"
        "      sdk 10.15\nLoad command 10\n          cmd LC_SOURCE_VERSION\n  version 0.0\n"))
    assert check.otool_minimum_macos(Path("x")) == ["14.0", "10.9"]


@pytest.mark.parametrize("built_for, declared, fits", [
    (["14.0"], "14.0", True), (["14"], "14.0", True), (["14.0"], "14", True),
    (["11.0"], "14.0", True),
    (["10.9", "11.0"], "14.0", True), ([], "14.0", True), (["9.0"], "10.13", True),
    (["14.0"], "13.0", False), (["14.2"], "14.0", False), (["15"], "14.7.1", False),
    (["11.0", "14.0"], "13.0", False), (["10.13"], "10.9", False),
])
def test_a_file_built_for_a_newer_macos_than_the_app_says_fails(check, tmp_path, built_for, declared,
                                                                fits):
    app, lib = _macho_app(tmp_path)
    plist = app / "Contents" / "Info.plist"
    plist.write_bytes(plistlib.dumps({**plistlib.loads(plist.read_bytes()),
                                      "LSMinimumSystemVersion": declared}))
    (lib / "libllama.dylib").write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 8)
    found = check.problems(app, linked=lambda p: [], rpaths_of=lambda p: [],
                           minimum_of=lambda p: built_for)
    assert (found == []) is fits
    if not fits:
        assert len(found) == 1 and "libllama.dylib is built for macOS" in found[0]
        assert f"the app says {declared}" in found[0]


@pytest.mark.parametrize("value", [None, "", "fourteen", "14.", 14.0])
def test_an_app_that_names_no_oldest_macos_fails(check, tmp_path, value):
    app, lib = _macho_app(tmp_path)
    (lib / "libllama.dylib").write_bytes(MACHO)
    plist = app / "Contents" / "Info.plist"
    info = plistlib.loads(plist.read_bytes())
    del info["LSMinimumSystemVersion"]
    if value is not None:
        info["LSMinimumSystemVersion"] = value
    plist.write_bytes(plistlib.dumps(info))
    found = check.problems(app, linked=lambda p: [], rpaths_of=lambda p: [],
                           minimum_of=lambda p: ["14.0"])
    assert found == ["Info.plist names no LSMinimumSystemVersion"]


@pytest.mark.skipif(sys.platform != "darwin", reason="reads a real library with the Mac's otool")
def test_the_oldest_macos_is_read_from_a_real_library(check, tmp_path):
    app, lib = _macho_app(tmp_path)
    core = importlib.util.find_spec("numpy._core._multiarray_umath").origin
    shutil.copy(core, lib / "libllama.dylib")
    built_for = check.otool_minimum_macos(lib / "libllama.dylib")
    assert len(built_for) == 1 and check.version_key(built_for[0]) > (10, 9)
    plist = app / "Contents" / "Info.plist"
    for declared, wrong in ((built_for[0], 0), ("10.9", 1)):
        plist.write_bytes(plistlib.dumps({**plistlib.loads(plist.read_bytes()),
                                          "LSMinimumSystemVersion": declared}))
        found = check.problems(app, linked=lambda p: [], rpaths_of=lambda p: [])
        assert len(found) == wrong, found
        assert all("libllama.dylib is built for macOS" in p for p in found)


def test_the_pages_name_the_macos_the_app_asks_for():
    spec = (PACKAGING / "sayso.spec").read_text(encoding="utf-8")
    named = re.search(r'"LSMinimumSystemVersion": "(\d+)\.0"', spec)
    assert named, "sayso.spec names no LSMinimumSystemVersion such as \"14.0\""
    major = named.group(1)
    for page, line, times in (("README.md", "macOS {} or later", 2),
                              ("README.hi.md", "macOS {} या उसके बाद", 2),
                              ("docs/install.md", "macOS {} or later", 1),
                              ("docs/developers.md", "macOS {} or later", 1),
                              ("AGENTS.md", "macOS {} or later", 1)):
        text = (ROOT / page).read_text(encoding="utf-8")
        assert text.count(line.format(major)) == times, page
        assert re.findall(line.format(r"(\d+)"), text) == [major] * times, page


# ---- llama.cpp (Smart clean-up) in the bundle -------------------------------------------------------

LLAMA_FILES = ["libllama.dylib", "libllama.1.dylib", "libmtmd.dylib", "libmtmd.1.dylib",
               "libggml.dylib", "libggml.1.dylib", "libggml-base.1.dylib", "libggml-cpu.1.dylib",
               "libggml-blas.1.dylib", "libggml-metal.1.dylib"]


def _with_llama(app: Path, names=LLAMA_FILES) -> Path:
    lib = app / "Contents" / "Frameworks" / "llama_cpp" / "lib"
    lib.mkdir(parents=True, exist_ok=True)
    for name in names:
        (lib / name).write_bytes(b"not macho")
    return app


def test_the_llama_libraries_are_allowed_and_found(check, tmp_path):
    app = _with_llama(_make_app(tmp_path))
    assert check.problems(app) == []
    assert check.problems(app, require_llama=True) == []


@pytest.mark.parametrize("lookalike", ["libllama-common.1.dylib", "libllamax.dylib", "libggml-cuda.1.dylib"])
def test_a_lookalike_of_a_llama_library_is_not_allowed(check, tmp_path, lookalike):
    app = _with_llama(_make_app(tmp_path), [lookalike])
    assert any("unexpected dylib" in p for p in check.problems(app))


def test_a_bundle_without_llama_fails_when_it_is_required(check, tmp_path):
    assert len(check.problems(_make_app(tmp_path), require_llama=True)) == len(check.REQUIRED_LLAMA)


def test_llama_libraries_outside_a_llama_cpp_folder_do_not_count(check, tmp_path):
    app = _make_app(tmp_path)
    frameworks = app / "Contents" / "Frameworks"
    frameworks.mkdir(parents=True)
    for name in LLAMA_FILES:
        (frameworks / name).write_bytes(b"x")
    assert check.problems(app, require_llama=True)


def _macho_app(tmp_path):
    app = _with_llama(_make_app(tmp_path))
    return app, app / "Contents" / "Frameworks" / "llama_cpp" / "lib"


def test_a_link_that_resolves_inside_the_bundle_passes(check, tmp_path):
    app, lib = _macho_app(tmp_path)
    for f in lib.iterdir():
        f.write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 8)
    links = {"libllama.dylib": ["@rpath/libggml.1.dylib", "/usr/lib/libc++.1.dylib"]}
    found = check.problems(app, linked=lambda p: links.get(p.name, []), rpaths_of=lambda p: ["@loader_path"],
                           minimum_of=no_minimum)
    assert found == []


def test_a_link_to_a_library_that_is_not_in_the_bundle_fails(check, tmp_path):
    app, lib = _macho_app(tmp_path)
    (lib / "libllama.dylib").write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 8)
    found = check.problems(app, linked=lambda p: ["@rpath/libggml-cuda.1.dylib"],
                           rpaths_of=lambda p: ["@loader_path"], minimum_of=no_minimum)
    assert any("libggml-cuda.1.dylib" in p and "does not resolve" in p for p in found)


def test_a_link_to_an_absolute_path_outside_the_system_fails(check, tmp_path):
    app, lib = _macho_app(tmp_path)
    (lib / "libllama.dylib").write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 8)
    found = check.problems(app, linked=lambda p: ["/opt/homebrew/lib/libggml.dylib"],
                           rpaths_of=lambda p: [], minimum_of=no_minimum)
    assert any("/opt/homebrew/lib/libggml.dylib" in p for p in found)


def test_the_spec_ships_the_llama_libraries_into_their_own_folder():
    spec = (PACKAGING / "sayso.spec").read_text(encoding="utf-8")
    assert '"llama_cpp/lib"' in spec and "llama-cpp-python" in spec


def test_the_build_script_and_ci_require_llama():
    root = PACKAGING.parent
    build = (PACKAGING / "build_dmg.sh").read_text(encoding="utf-8")
    ci = (root / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    assert "--extra smart" in build and "--require-llama" in build
    assert "--extra smart" in ci and "--require-llama" in ci and "--expect-llama" in ci


def _model_check_of_build_yml() -> str:
    """The Python that build.yml runs on a tag build to see both model files on their host."""
    ci = (PACKAGING.parent / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    step = ci.split("- name: Both model files are on their host at the pinned size")[1]
    assert "if: startsWith(github.ref, 'refs/tags/')" in step.split("run: |")[0]
    return textwrap.dedent(step.split("<<'PY'\n")[1].split("\n          PY\n")[0])


@pytest.mark.parametrize("wrong", [None, "speech", "smart", "speech 404"])
def test_a_tag_build_asks_for_the_size_of_both_model_files(monkeypatch, wrong):
    from sayso.refine import smart_model
    from sayso.stt import models

    speech = models.get_model(models.DEFAULT_MODEL)
    sizes = {speech.url: speech.size, smart_model.url(): smart_model.SIZE}
    asked = []

    class Reply:
        status = 200

        def __init__(self, length):
            self.headers = {"Content-Length": str(length)}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(request, timeout=None):
        url = request.full_url
        asked.append((request.get_method(), url))
        if wrong == "speech 404" and url == speech.url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        off = url == {"speech": speech.url, "smart": smart_model.url()}.get(wrong)
        return Reply(sizes[url] + off)

    # The opener that refuses a redirect to another host, not the plain urlopen.
    monkeypatch.setattr(models, "_https_urlopen", urlopen)
    with pytest.raises(SystemExit) as done:
        exec(compile(_model_check_of_build_yml(), "build.yml", "exec"), {})
    assert asked == [("HEAD", speech.url), ("HEAD", smart_model.url())]
    if wrong:
        named = {"speech": speech.url, "smart": smart_model.url(), "speech 404": speech.url}[wrong]
        assert named in str(done.value.code)
        assert wrong != "speech 404" or "404" in str(done.value.code)
    else:
        assert done.value.code == 0


# ---- licence texts and build paths in the bundle -------------------------------------------------

@pytest.mark.parametrize("missing", ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md",
                                     "licenses/MIT.txt", "licenses/LGPL-3.0.txt"])
def test_a_bundle_without_a_licence_text_fails(check, tmp_path, missing):
    app = _make_app(tmp_path)
    (app / "Contents" / "Resources" / missing).unlink()
    found = check.problems(app)
    assert found == [f"licence text missing from the bundle: Contents/Resources/{missing}"]


def test_a_changed_licence_text_fails(check, tmp_path):
    app = _make_app(tmp_path)
    (app / "Contents" / "Resources" / "licenses" / "Apache-2.0.txt").write_text("shortened")
    assert check.problems(app) == [
        "licence text differs from the repository: Contents/Resources/licenses/Apache-2.0.txt"]


def test_the_licence_check_needs_the_repository_texts(check, tmp_path):
    app = _make_app(tmp_path)
    found = check.problems(app, repo=tmp_path / "no-repo")
    assert any("has no licence texts" in p for p in found)


REPO_X = "/opt/ci/checkout/sayso"      # a made-up checkout and home for these tests
HOME_X = "/opt/builds/kavya"


def _needles(check, ci=False, homes=(HOME_X,)):
    env = {"GITHUB_ACTIONS": "true"} if ci else {}
    return check.build_paths(Path(REPO_X), env=env, homes=list(homes))


def test_a_direct_url_record_fails(check, tmp_path):
    app = _make_app(tmp_path)
    info = app / "Contents" / "Resources" / "syahi_sayso-0.1.0.dist-info"
    info.mkdir()
    (info / "direct_url.json").write_text('{"url": "file:///build", "dir_info": {"editable": true}}')
    assert any("direct_url.json" in p for p in check.problems(app, needles={}))


@pytest.mark.parametrize("name", ["thing.pyc", "base_library.zip", "libfoo.so"])
def test_the_builders_home_path_in_any_file_fails(check, tmp_path, name):
    app = _make_app(tmp_path)
    (app / "Contents" / "Resources" / name).write_bytes(b"..x /opt/builds/kavya/.cache/y..")
    found = check.problems(app, needles=_needles(check))
    assert found == [f"Contents/Resources/{name} contains the builder's home folder path"]


@pytest.mark.parametrize("text", [b"file:///opt/ci/checkout/sayso", b"/opt/ci/checkout/sayso\0"])
def test_the_checkout_path_fails_even_on_ci(check, tmp_path, text):
    app = _make_app(tmp_path)
    (app / "Contents" / "Resources" / "x.json").write_bytes(text)
    found = check.problems(app, needles=_needles(check, ci=True))
    assert found == ["Contents/Resources/x.json contains the checkout path"]


def test_a_percent_encoded_checkout_path_fails(check, tmp_path):
    app = _make_app(tmp_path)
    (app / "Contents" / "Resources" / "x.json").write_bytes(b'"file:///opt/my%20builds/sayso"')
    found = check.problems(app, needles=check.build_paths(Path("/opt/my builds/sayso"), env={}, homes=[]))
    assert found == ["Contents/Resources/x.json contains the checkout path"]


def test_on_ci_the_runners_home_in_third_party_files_passes(check, tmp_path):
    # GitHub's macOS runner home is /Users/runner, and wheels built on such runners carry it.
    app = _make_app(tmp_path)
    runner = "/Users/" + "runner"
    (app / "Contents" / "Resources" / "tokenizers.abi3.so").write_bytes(
        (runner + "/.cargo/registry/src/x.rs").encode())
    (app / "Contents" / "Resources" / "x.json").write_bytes((runner + "/work/sayso/sayso").encode())
    needles = check.build_paths(Path(runner + "/work/sayso/sayso"),
                                env={"GITHUB_ACTIONS": "true"}, homes=[runner])
    assert check.problems(app, needles=needles) == [
        "Contents/Resources/x.json contains the checkout path"]


def test_a_home_matches_only_with_its_slash(check, tmp_path):
    app = _make_app(tmp_path)
    (app / "Contents" / "Resources" / "thing.so").write_bytes(b"/opt/builds/kavyalabs/x")
    assert check.problems(app, needles=_needles(check)) == []


def test_other_peoples_build_paths_pass(check, tmp_path):
    app = _make_app(tmp_path)
    (app / "Contents" / "Resources" / "thing.so").write_bytes(b"/Users/" + b"runner/work/ggml.c")
    assert check.problems(app, needles=_needles(check)) == []


def test_a_temp_home_does_not_hide_the_account_home(check, tmp_path, monkeypatch):
    monkeypatch.setattr(check.Path, "home", classmethod(lambda cls: tmp_path / "temp-home"))
    monkeypatch.setattr(check, "account_home", lambda: HOME_X)
    needles = check.build_paths(Path(REPO_X), env={})
    labels = {n.decode(): label for n, label in needles.items()}
    assert labels[HOME_X + "/"] == "the builder's home folder path"
    assert labels[str(tmp_path / "temp-home") + "/"] == "the builder's home folder path"


def test_a_home_too_short_to_search_for_is_skipped(check):
    needles = check.build_paths(Path(REPO_X), env={}, homes=["/", ""])
    assert set(needles.values()) == {"the checkout path"}


def test_an_empty_file_passes_the_path_scan(check, tmp_path):
    app = _make_app(tmp_path)
    (app / "Contents" / "Resources" / "empty.typed").write_bytes(b"")
    assert check.problems(app, needles=_needles(check)) == []


def test_a_path_inside_a_zip_is_found(check, tmp_path):

    app = _make_app(tmp_path)
    with zipfile.ZipFile(app / "Contents" / "Resources" / "base_library.zip", "w",
                         compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("os.pyc", b"\0" * 64 + REPO_X.encode() + b"/os.py")
    found = check.problems(app, needles=_needles(check))
    assert found == ["Contents/Resources/base_library.zip (packed base_library.zip:os.pyc) "
                     "contains the checkout path"]


def _pyinstaller_archive(tmp_path: Path, exe: Path, constant: str, data_text: bytes) -> None:
    """A real CArchive at `exe`: a PYZ holding one compiled module with `constant` among its
    constants, and one compressed data entry."""
    from PyInstaller.archive import writers
    src = tmp_path / "leak.py"
    src.write_text("X = 1\n")
    pyz = tmp_path / "PYZ-00.pyz"
    writers.ZlibArchiveWriter(str(pyz), [("leak", str(src), "PYMODULE")],
                              {"leak": compile(f"X = {constant!r}\n", "leak.py", "exec")})
    data = tmp_path / "data.txt"
    data.write_bytes(data_text)
    writers.CArchiveWriter(str(exe), [("PYZ-00.pyz", str(pyz), False, "z"),
                                      ("data.txt", str(data), True, "x")], "libpython3.11.dylib")


def test_paths_inside_the_executables_pyinstaller_archive_are_found(check, tmp_path):
    app = _make_app(tmp_path)
    exe = app / "Contents" / "MacOS" / "Sayso"
    exe.parent.mkdir()
    _pyinstaller_archive(tmp_path, exe, REPO_X + "/src/sayso/data.txt",
                         b"cache at " + HOME_X.encode() + b"/.cache/x" + b" " * 200)
    assert REPO_X.encode() not in exe.read_bytes()  # only a decompressing scan can find these
    found = check.problems(app, needles=_needles(check), linked=lambda p: [], rpaths_of=lambda p: [],
                           minimum_of=no_minimum)
    assert sorted(found) == [
        "Contents/MacOS/Sayso (packed Sayso:PYZ-00.pyz:leak) contains the checkout path",
        "Contents/MacOS/Sayso (packed Sayso:data.txt) contains the builder's home folder path"]


def test_a_clean_pyinstaller_archive_passes(check, tmp_path):
    app = _make_app(tmp_path)
    exe = app / "Contents" / "MacOS" / "Sayso"
    exe.parent.mkdir()
    _pyinstaller_archive(tmp_path, exe, "sayso/data.txt", b"nothing personal")
    assert check.problems(app, needles=_needles(check), linked=lambda p: [], rpaths_of=lambda p: [],
                          minimum_of=no_minimum) == []


def test_a_missing_notice_in_the_repository_is_a_problem(check, tmp_path):
    repo = tmp_path / "repo"
    (repo / "licenses" / "extra").mkdir(parents=True)
    (repo / "LICENSE").write_text("licence")
    (repo / "licenses" / "MIT.txt").write_text("mit")
    (repo / "licenses" / "extra" / "BSD.txt").write_text("bsd")
    app = tmp_path / "Sayso.app"
    res = app / "Contents" / "Resources"
    (res / "licenses").mkdir(parents=True)
    (res / "LICENSE").write_text("licence")
    (res / "licenses" / "MIT.txt").write_text("mit")
    assert check.notice_problems(app, repo) == [
        "licence text missing from the repository: NOTICE",
        "licence text missing from the repository: THIRD_PARTY_NOTICES.md",
        "licence text missing from the bundle: Contents/Resources/licenses/extra/BSD.txt"]


def test_the_spec_ships_the_licence_texts_and_drops_direct_url():
    spec = (PACKAGING / "sayso.spec").read_text(encoding="utf-8")
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
        assert f'"{name}"' in spec
    assert '(str(ROOT / "licenses"), "licenses")' in spec
    assert '!= "direct_url.json"' in spec


# ---- the app icon --------------------------------------------------------------------------------

ICNS = PACKAGING / "Sayso.icns"
README_PNG = ROOT / "docs" / "images" / "icon-1024.png"
# What iconutil writes for each slot of a full iconset, and that slot's size in pixels. The 16
# and 32 px slots are ARGB run-length data; every other slot is a PNG.
ICNS_SLOTS = {"ic04": 16, "ic11": 32, "ic05": 32, "ic12": 64, "ic07": 128, "ic13": 256,
              "ic08": 256, "ic14": 512, "ic09": 512, "ic10": 1024}
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def icon():
    return _load("sayso_make_icon", PACKAGING / "make_icon.py")


def _icns_chunks(data: bytes) -> dict[str, bytes]:
    assert data[:4] == b"icns" and struct.unpack(">I", data[4:8])[0] == len(data)
    chunks, at = {}, 8
    while at < len(data):
        kind, size = struct.unpack(">4sI", data[at:at + 8])
        chunks[kind.decode("ascii")] = data[at + 8:at + size]
        at += size
    return chunks


def _png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == PNG_MAGIC and data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


def test_the_committed_icns_has_every_slot_at_its_size():
    chunks = _icns_chunks(ICNS.read_bytes())
    assert set(ICNS_SLOTS) <= set(chunks)
    for kind, size in ICNS_SLOTS.items():
        if chunks[kind][:4] == b"ARGB":
            assert size <= 32, kind
        else:
            assert _png_size(chunks[kind]) == (size, size), kind


def test_the_readme_png_is_the_1024_slot():
    assert _png_size(README_PNG.read_bytes()) == (1024, 1024)
    assert README_PNG.read_bytes() == _icns_chunks(ICNS.read_bytes())["ic10"]
    assert "docs/images/icon-1024.png" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_spec_and_the_dmg_use_the_icon():
    import subprocess

    spec = (PACKAGING / "sayso.spec").read_text(encoding="utf-8")
    assert 'icon=str(HERE / "Sayso.icns")' in spec and "icon=None" not in spec
    build = (PACKAGING / "build_dmg.sh").read_text(encoding="utf-8")
    assert 'source "$ROOT/packaging/dmg.sh"' in build
    dmg = (PACKAGING / "dmg.sh").read_text(encoding="utf-8")
    assert '"$stage/.VolumeIcon.icns"' in dmg and "com.apple.FinderInfo" in dmg
    assert "trap cleanup EXIT" in dmg and "hdiutil detach -force" in dmg
    for script in ("dmg.sh", "build_dmg.sh"):
        subprocess.run(["bash", "-n", str(PACKAGING / script)], check=True)


def _run_make_dmg(tmp_path: Path, path_dir: Path | None = None):
    """make_dmg on a stand-in app folder, with its temp folders in tmp_path/tmp."""
    import subprocess

    app = tmp_path / "Stand-in.app" / "Contents"
    app.mkdir(parents=True)
    (app / "Info.plist").write_bytes(plistlib.dumps({"CFBundleName": "Stand-in"}))
    temp = tmp_path / "tmp"
    temp.mkdir()
    env = {**os.environ, "TMPDIR": str(temp)}
    if path_dir is not None:
        env["PATH"] = f"{path_dir}:{env['PATH']}"
    out = tmp_path / "out.dmg"
    script = f'set -euo pipefail; source "{PACKAGING / "dmg.sh"}"; make_dmg "{app.parent}" "{out}"'
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True,
                          timeout=120, check=False)
    return done, out, temp


def _mounted(path: Path) -> bool:
    import subprocess

    info = subprocess.run(["hdiutil", "info"], capture_output=True, text=True, check=True).stdout
    return str(path) in info


dmg_test = pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("hdiutil"),
                              reason="makes and mounts a disk image (macOS)")


@pytest.mark.slow
@dmg_test
def test_the_dmg_has_the_volume_icon(tmp_path):
    import subprocess

    done, out, temp = _run_make_dmg(tmp_path)
    assert done.returncode == 0, done.stderr
    assert out.is_file() and list(temp.iterdir()) == []
    mnt = tmp_path / "mnt"
    mnt.mkdir()
    subprocess.run(["hdiutil", "attach", "-quiet", "-nobrowse", "-readonly", "-noautoopen",
                    "-mountpoint", str(mnt), str(out)], check=True)
    try:
        assert (mnt / ".VolumeIcon.icns").read_bytes() == ICNS.read_bytes()
        assert (mnt / "Applications").is_symlink() and (mnt / "Sayso.app").is_dir()
        info = subprocess.run(["xattr", "-px", "com.apple.FinderInfo", str(mnt)],
                              capture_output=True, text=True, check=True).stdout
        assert bytes.fromhex(info)[8] == 0x04  # kHasCustomIcon
    finally:
        subprocess.run(["hdiutil", "detach", "-quiet", str(mnt)], check=True)


@pytest.mark.slow
@dmg_test
def test_a_failed_dmg_step_leaves_nothing_behind(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "xattr").write_text("#!/bin/sh\necho 'xattr: refused' >&2\nexit 1\n")
    (bin_dir / "xattr").chmod(0o755)
    done, out, temp = _run_make_dmg(tmp_path, bin_dir)
    assert done.returncode != 0 and "xattr: refused" in done.stderr
    assert not out.exists()
    assert list(temp.iterdir()) == []  # both temp folders, the writable image with them
    assert not _mounted(temp)


@pytest.mark.slow
@dmg_test
def test_a_failed_second_dmg_temp_folder_leaves_nothing_behind(tmp_path):
    """The trap is set before the first mktemp, so the first folder goes even if the second fails."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    count = tmp_path / "mktemp-calls"
    (bin_dir / "mktemp").write_text(
        "#!/bin/sh\n"
        f'echo x >> "{count}"\n'
        f'if [ "$(wc -l < "{count}")" -ge 2 ]; then echo "mktemp: refused" >&2; exit 1; fi\n'
        'exec /usr/bin/mktemp "$@"\n')
    (bin_dir / "mktemp").chmod(0o755)
    done, out, temp = _run_make_dmg(tmp_path, bin_dir)
    assert done.returncode != 0 and "mktemp: refused" in done.stderr
    assert count.read_text().count("x") == 2  # the first folder was made, the second refused
    assert not out.exists()
    assert list(temp.iterdir()) == []


def test_a_bundle_without_the_icon_fails(check, tmp_path):
    app = _make_app(tmp_path)
    (app / "Contents" / "Resources" / "Sayso.icns").unlink()
    assert check.problems(app) == ["app icon missing from the bundle: Contents/Resources/Sayso.icns"]


def test_a_changed_icon_fails(check, tmp_path):
    app = _make_app(tmp_path)
    (app / "Contents" / "Resources" / "Sayso.icns").write_bytes(b"icns")
    assert check.problems(app) == ["app icon differs from the repository: Contents/Resources/Sayso.icns"]


@pytest.mark.parametrize("plist,message", [
    ({"CFBundleIconFile": "icon-windowed.icns"}, "CFBundleIconFile is 'icon-windowed.icns'"),
    ({}, "CFBundleIconFile is None"),
    (None, "cannot read Contents/Info.plist"),
    (b'<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleIconFile</key>',
     "cannot read Contents/Info.plist"),
    (b"not a plist at all", "cannot read Contents/Info.plist"),
    (["Sayso.icns"], "Contents/Info.plist is a list, not a dictionary"),
    ((b'<?xml version="1.0"?><plist version="1.0"><dict><key>Built</key><date>yesterday</date>'
      b"</dict></plist>"), "cannot read Contents/Info.plist"),
])
def test_an_info_plist_that_does_not_name_the_icon_fails(check, tmp_path, plist, message):
    app = _make_app(tmp_path)
    info = app / "Contents" / "Info.plist"
    if plist is None:
        info.unlink()
    elif isinstance(plist, bytes):
        info.write_bytes(plist)
    else:
        if isinstance(plist, dict):
            plist = {"LSMinimumSystemVersion": "14.0", **plist}
        info.write_bytes(plistlib.dumps(plist))
    found = check.problems(app)
    assert len(found) == 1 and message in found[0]


def test_the_bubble_path_parses_to_the_drawn_outline(icon):
    segments = icon.parse_path(icon.BUBBLE)
    assert segments[0] == ("M", (29.0, 25.0)) and segments[-1] == ("Z",)
    left, top, right, bottom = icon.path_bounds(segments)
    assert (round(left, 3), round(top, 3), round(right, 3)) == (16.0, 25.0, 84.0)
    assert 81 < bottom < 82  # the tip of the tail
    # every arc ends where the path says it does
    ends = [seg[-1] for seg in segments if seg[0] == "C"]
    for point in [(84.0, 38.0), (71.0, 69.0), (16.0, 56.0), (29.0, 25.0)]:
        assert any(abs(x - point[0]) < 1e-9 and abs(y - point[1]) < 1e-9 for x, y in ends), point


def test_compact_arc_flags_parse_like_spaced_ones(icon):
    assert icon.parse_path("M0 0a5 5 0 0110 0") == icon.parse_path("M0 0 a 5,5 0 0 1 10,0")
    assert icon.parse_path("M0 0a5 5 0 0110 0")[-1][-1] == pytest.approx((10, 0))


@pytest.mark.parametrize("path,message", [
    ("M0 0S1 1 2 2", "unsupported command 'S'"),
    ("M0 0q1 1 2 2", "unsupported command 'q'"),
    ("M0 0T2 2", "unsupported command 'T'"),
    ("L1 1", "must start with M, not 'L'"),
    ("10 10", "must start with M, not a number"),
    ("M0 0L1", "expected a number"),
    ("M0 0a5 5 0 2 1 10 0", "expected an arc flag"),
    ("M0 0L1 1z 3", "a number follows Z"),
    ("M0 0L1 #", "expected a number"),
])
def test_a_path_the_parser_cannot_read_raises(icon, path, message):
    with pytest.raises(ValueError, match=message):
        icon.parse_path(path)


def test_an_arc_is_a_quarter_circle_of_curves(icon):
    (c1, c2, end), = icon._arc_to_cubics(0, 0, 10, 10, 0, 0, 1, 10, 10)
    assert end == pytest.approx((10, 10))
    k = 4 / 3 * (2 ** 0.5 - 1) * 10  # the standard control distance for a quarter circle
    assert c1 == pytest.approx((k, 0)) and c2 == pytest.approx((10, 10 - k))


def test_the_bars_hang_flat_from_the_header_line_with_round_bottoms(icon):
    line_y = icon.HEADER[0][1]
    for x, end in icon.BARS:
        segments = icon.parse_path(icon.bar_path(x, end))
        left, top, right, bottom = icon.path_bounds(segments)
        assert (left, right) == pytest.approx((x - 2, x + 2))
        assert top == pytest.approx(line_y)       # flat top, inside the line: nothing above it
        assert bottom == pytest.approx(end + 2)   # a semicircle below the end, as a round cap
        flat = [seg[1] for seg in segments if seg[0] in ("M", "L") and seg[1][1] == pytest.approx(line_y)]
        assert len(flat) == 2


@pytest.mark.parametrize("size", [16, 32])
def test_the_small_bars_hang_from_the_header_line(icon, size):
    (colour, (hx, hy, hw, hh)), *rest = icon.SMALL[size]
    assert colour == icon.INK and hh == 1
    bars = [rect for colour, rect in rest if colour == icon.INK]
    assert len(bars) == (4 if size == 32 else 3)
    for x, y, w, h in bars:
        assert y == hy + hh and hx <= x and x + w <= hx + hw  # hangs right under it, no pixel above


@pytest.mark.parametrize("size", [16, 32])
def test_the_small_sizes_stay_inside_the_bubble(icon, size):
    left, top, right, _ = icon.path_bounds(icon.parse_path(icon.BUBBLE))

    def to_px(u):
        return (icon.BODY_ORIGIN + (u - 6) * icon.ART_SCALE) * size / icon.CANVAS

    for colour, (x, y, w, h) in icon.SMALL[size]:
        assert colour in (icon.INK, icon.SAFFRON)
        assert to_px(left) < x and x + w < to_px(right)
        assert to_px(top) < y and y + h < to_px(69)  # 69: the bottom of the bubble's body


# How the committed icns is compared with what make_icon.py draws now. Anti-aliasing may differ
# between macOS versions, so single pixels are not compared: the images are averaged over 8 x 8
# pixel blocks and no block may differ by BLOCK_LIMIT levels or more. Measured on this design with
# a 4x supersampled drawing shrunk back as the stand-in for another rasteriser: its worst block is
# 9.0 levels (at 128 px; 4.4 at 1024). Moving the cursor or lengthening a bar by one art unit
# gives 242.9 and 179.3 at 1024, and widening the header line from 3.2 to 3.6 units 53.5. Every
# shape is drawn by the same code at every size, so a moved, resized or reshaped part fails at
# 1024 even where a smaller slot is too coarse to show it. The hand-laid 16 and 32 px line, bars
# and cursor are drawn without anti-aliasing, so those pixels are checked exactly, against the
# script's own SMALL table, and masked out of the block comparison. What this does not catch: a
# colour change of under about 16 levels (a lighter bubble shadow, a slightly different gradient
# stop), and leaving out or putting back the two shadows at 16 and 32 px, which is too faint for
# the blocks. So regenerate the icon after any edit to make_icon.py, whatever the test says.
BLOCK = 8
BLOCK_LIMIT = 16.0
REGENERATE = ("run `uv run python packaging/make_icon.py` and commit packaging/Sayso.icns and "
              "docs/images/icon-1024.png")


def _rgba(icon, image):
    import numpy as np
    quartz = pytest.importorskip("Quartz")
    size = quartz.CGImageGetWidth(image)
    return np.frombuffer(icon.pixels(image), np.uint8).reshape(size, size, 4).astype(float)


def _drawn(icon, size: int, supersample: int = 1):
    """What the script draws for a slot; with `supersample`, drawn finer and box-filtered back."""
    a = _rgba(icon, icon.render(size, supersample))
    if supersample == 1:
        return a
    return a.reshape(size, supersample, size, supersample, 4).mean(axis=(1, 3))


def _glyph_problems(icon, image, size: int, mask) -> list[str]:
    """Every hand-laid pixel has its exact colour, and no other pixel near them is ink or saffron."""
    import numpy as np
    rects = icon.SMALL[size]
    want = np.zeros((size, size, 4))
    for colour, (x, y, w, h) in rects:
        mask[y:y + h, x:x + w] = True
        want[y:y + h, x:x + w] = [round(c * 255) for c in icon._rgb(colour)] + [255]
    x0 = max(0, min(x for _, (x, _, _, _) in rects) - 1)
    y0 = max(0, min(y for _, (_, y, _, _) in rects) - 1)
    x1 = min(size, max(x + w for _, (x, _, w, _) in rects) + 1)
    y1 = min(size, max(y + h for _, (_, y, _, h) in rects) + 1)
    found = []
    for row in range(y0, y1):
        for col in range(x0, x1):
            pixel = image[row, col]
            glyph_colour = any(np.array_equal(pixel, [round(c * 255) for c in icon._rgb(colour)] + [255])
                               for colour in (icon.INK, icon.SAFFRON))
            if mask[row, col] and not np.array_equal(pixel, want[row, col]):
                found.append(f"{size} px: hand-laid pixel ({col}, {row}) is {pixel.tolist()}")
            elif not mask[row, col] and glyph_colour:
                found.append(f"{size} px: pixel ({col}, {row}) is ink or saffron but not in SMALL")
    return found


def _icon_problems(icon, committed, drawn, size: int) -> list[str]:
    """Why the committed image of a slot does not match the drawing, or [] if it does."""
    import numpy as np
    mask = np.zeros((size, size), bool)
    found = _glyph_problems(icon, committed, size, mask) if size in icon.SMALL else []
    a, b = committed.copy(), drawn.copy()
    a[mask] = b[mask] = 0
    k = size // BLOCK

    def blocks(img):
        return img.reshape(k, BLOCK, k, BLOCK, 4).mean(axis=(1, 3))

    worst = float(np.abs(blocks(a) - blocks(b)).max())
    if worst >= BLOCK_LIMIT:
        found.append(f"{size} px: an 8 x 8 block differs by {worst:.1f} levels")
    return found


# Each icns slot, by its chunk type: the iconset slot it comes from, as (points, scale).
ICNS_SLOT_KEYS = {"ic04": (16, 1), "ic11": (16, 2), "ic05": (32, 1), "ic12": (32, 2),
                  "ic07": (128, 1), "ic13": (128, 2), "ic08": (256, 1), "ic14": (256, 2),
                  "ic09": (512, 1), "ic10": (512, 2)}


def _slot_file(icon, kind: str) -> str:
    """The iconset file name of a slot (built by the script: a literal retina name would trip
    check_private.py's email pattern)."""
    return icon._slot(*ICNS_SLOT_KEYS[kind])[0]


def _icns_bytes(chunks: dict[str, bytes]) -> bytes:
    body = b"".join(kind.encode("ascii") + struct.pack(">I", 8 + len(data)) + data
                    for kind, data in chunks.items())
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def _committed_slots(icon, data: bytes | None = None) -> dict[str, object]:
    """Every slot of the icns, by chunk type, as RGBA. Each chunk is read on its own, the way
    macOS reads an icns (ImageIO), so the two slots of a size (16@2x and 32, 128@2x and 256,
    256@2x and 512) are both compared, not one hiding the other."""
    quartz = pytest.importorskip("Quartz")
    chunks = _icns_chunks(ICNS.read_bytes() if data is None else data)
    slots = {}
    for kind, size in ICNS_SLOTS.items():
        source = quartz.CGImageSourceCreateWithData(_icns_bytes({kind: chunks[kind]}), None)
        assert quartz.CGImageSourceGetCount(source) == 1, kind
        image = quartz.CGImageSourceCreateImageAtIndex(source, 0, None)
        assert quartz.CGImageGetWidth(image) == quartz.CGImageGetHeight(image) == size
        slots[kind] = _rgba(icon, image)
    return slots


def _slot_problems(icon, slots) -> list[str]:
    found = []
    for kind, image in slots.items():
        size = ICNS_SLOTS[kind]
        found += [f"{_slot_file(icon, kind)} ({kind}): {p}"
                  for p in _icon_problems(icon, image, _drawn(icon, size), size)]
    return found


def _committed_at(icon, size: int):
    return next(image for kind, image in _committed_slots(icon).items() if ICNS_SLOTS[kind] == size)


mac_only = pytest.mark.skipif(sys.platform != "darwin", reason="drawing needs CoreGraphics")


def test_the_slot_table_is_the_iconset(icon):
    assert sorted((_slot_file(icon, k), n) for k, n in ICNS_SLOTS.items()) == sorted(icon.ICONSET)


@mac_only
def test_the_committed_icon_is_what_the_script_draws(icon):
    """A change to make_icon.py must come with a regenerated Sayso.icns (and README PNG). All ten
    slots of the icns, each read the way macOS reads it, are compared with a fresh drawing."""
    slots = _committed_slots(icon)
    assert len(slots) == 10
    problems = _slot_problems(icon, slots)
    assert not problems, f"{problems}: the icon no longer matches make_icon.py; {REGENERATE}"


@mac_only
@pytest.mark.parametrize("kind", sorted(ICNS_SLOTS))
def test_a_wrong_image_in_any_one_slot_fails(icon, tmp_path, kind):
    """One slot swapped for a wrong image (the right drawing, mirrored) is found, whichever slot."""
    quartz = pytest.importorskip("Quartz")
    size = ICNS_SLOTS[kind]
    space = quartz.CGColorSpaceCreateWithName(quartz.kCGColorSpaceSRGB)
    ctx = quartz.CGBitmapContextCreate(None, size, size, 8, 0, space,
                                       quartz.kCGImageAlphaPremultipliedLast)
    quartz.CGContextTranslateCTM(ctx, size, 0)
    quartz.CGContextScaleCTM(ctx, -1, 1)
    quartz.CGContextDrawImage(ctx, quartz.CGRectMake(0, 0, size, size), icon.render(size))
    icon.write_png(quartz.CGBitmapContextCreateImage(ctx), tmp_path / "other.png")
    chunks = _icns_chunks(ICNS.read_bytes())
    chunks[kind] = (tmp_path / "other.png").read_bytes()
    problems = _slot_problems(icon, _committed_slots(icon, _icns_bytes(chunks)))
    assert problems and all(p.startswith(f"{_slot_file(icon, kind)} ({kind}):") for p in problems)


@mac_only
@pytest.mark.parametrize("size", [16, 32, 64, 128, 256, 512, 1024])
def test_other_anti_aliasing_still_matches(icon, size):
    """The stand-in for another macOS version: the same design drawn 4x finer and shrunk back."""
    assert _icon_problems(icon, _committed_at(icon, size), _drawn(icon, size, supersample=4),
                          size) == []


def _grow(rects, index, pixels=1):
    colour, (x, y, w, h) = rects[index]
    return [*rects[:index], (colour, (x, y, w, h + pixels)), *rects[index + 1:]]


@mac_only
@pytest.mark.parametrize("change,size", [
    ("cursor one art unit right", 1024),
    ("first bar one art unit longer", 1024),
    ("header line 3.6 units wide", 1024),
    ("16 px long bar one pixel longer", 16),
    ("16 px cursor one pixel longer", 16),
    ("16 px first bar one pixel longer", 16),
    ("32 px long bar one pixel longer", 32),
    ("32 px cursor one pixel longer", 32),
])
def test_a_changed_design_does_not_match(icon, monkeypatch, change, size):
    edits = {
        "cursor one art unit right": lambda: monkeypatch.setattr(
            icon, "CURSOR", ((64.5, 32.0), (64.5, 58.0), 3.6)),
        "first bar one art unit longer": lambda: monkeypatch.setattr(
            icon, "BARS", ((29.0, 48.5), *icon.BARS[1:])),
        "header line 3.6 units wide": lambda: monkeypatch.setattr(
            icon, "HEADER", (*icon.HEADER[:2], 3.6)),
        "16 px long bar one pixel longer": lambda: monkeypatch.setitem(
            icon.SMALL, 16, _grow(icon.SMALL[16], 2)),
        "16 px cursor one pixel longer": lambda: monkeypatch.setitem(
            icon.SMALL, 16, _grow(icon.SMALL[16], 4)),
        "16 px first bar one pixel longer": lambda: monkeypatch.setitem(
            icon.SMALL, 16, _grow(icon.SMALL[16], 1)),
        "32 px long bar one pixel longer": lambda: monkeypatch.setitem(
            icon.SMALL, 32, _grow(icon.SMALL[32], 2)),
        "32 px cursor one pixel longer": lambda: monkeypatch.setitem(
            icon.SMALL, 32, _grow(icon.SMALL[32], 5)),
    }
    committed = _committed_at(icon, size)
    edits[change]()
    assert _icon_problems(icon, committed, _drawn(icon, size), size), change


# ---- onnxruntime telemetry ------------------------------------------------------------------------

def test_importing_sayso_switches_onnxruntime_telemetry_off():
    import subprocess

    env = {**os.environ, "ORT_DISABLE_TELEMETRY": "0"}
    out = subprocess.run(
        [sys.executable, "-c", "import os, sayso; print(os.environ['ORT_DISABLE_TELEMETRY'])"],
        capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "1"


def test_the_app_entry_sets_the_variable_before_importing_sayso():
    import ast

    tree = ast.parse((PACKAGING / "entry.py").read_text(encoding="utf-8"))
    order = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and "ORT_DISABLE_TELEMETRY" in ast.unparse(node):
            order.append("set")
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sayso"):
            order.append("import")
    assert order == ["set", "import"]


def test_the_app_entry_defaults_huggingface_hub_settings_before_importing_sayso():
    import ast

    tree = ast.parse((PACKAGING / "entry.py").read_text(encoding="utf-8"))
    order = []
    for node in tree.body:
        text = ast.unparse(node)
        for name in ("HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
            if isinstance(node, ast.Expr) and f"setdefault('{name}', '1')" in text:
                order.append(name)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sayso"):
            order.append("import")
    assert order == ["HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "import"]


# ---- certificates: who vouches for a server ---------------------------------------------------------

def _after_the_app_entry(**env):
    """What the app's own first lines leave for its connections: the list of certificate authorities
    they name, and how many of them a connection then trusts."""
    import subprocess

    code = ("import os, runpy, ssl, sys; runpy.run_path(sys.argv[1], run_name='entry'); "
            "print(os.environ.get('SSL_CERT_FILE')); "
            "print(ssl.create_default_context().cert_store_stats()['x509_ca'])")
    clean = {k: v for k, v in os.environ.items() if k not in ("SSL_CERT_FILE", "SSL_CERT_DIR")}
    out = subprocess.run([sys.executable, "-c", code, str(PACKAGING / "entry.py")],
                         capture_output=True, text=True, env={**clean, **env})
    assert out.returncode == 0, out.stderr[-600:]
    named, trusted = out.stdout.splitlines()
    return named, int(trusted)


def test_the_app_brings_its_own_list_of_certificate_authorities():
    """Without it Python looks in a folder that only python.org's installer makes, and every download
    fails on a Mac that never had one."""
    import certifi

    named, trusted = _after_the_app_entry()
    assert named == certifi.where() and trusted > 100
    # An empty variable names no list, and Python would then find none.
    assert _after_the_app_entry(SSL_CERT_FILE="", SSL_CERT_DIR="") == (named, trusted)


def test_a_list_that_the_person_has_named_stays(tmp_path):
    import certifi

    end = "-----END CERTIFICATE-----"
    one = tmp_path / "office.pem"
    one.write_text(Path(certifi.where()).read_text(encoding="utf-8").split(end)[0] + end + "\n",
                   encoding="utf-8")
    assert _after_the_app_entry(SSL_CERT_FILE=str(one)) == (str(one), 1)
    assert _after_the_app_entry(SSL_CERT_DIR=str(tmp_path))[0] == "None"


# ---- PortAudio: the app's, whatever else is on the Mac ----------------------------------------------

# sounddevice itself is asked, up to where it opens the library. With a second argument the app's own
# first lines run before it.
WHAT_SOUNDDEVICE_OPENS = """
import ctypes.util, runpy, sys, types

def dlopen(name):
    print(name)
    raise SystemExit

sys.modules["_sounddevice"] = types.SimpleNamespace(ffi=types.SimpleNamespace(dlopen=dlopen))
if sys.argv[2:]:
    before = ctypes.util.find_library("c")
    sys._MEIPASS = sys.argv[1]
    runpy.run_path(sys.argv[2], run_name="entry")
    assert ctypes.util.find_library("c") == before, "it is only about PortAudio"
import sounddevice
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="other systems look elsewhere")
@pytest.mark.parametrize("folder, setting", [("home/lib", None), ("old", "DYLD_FALLBACK_LIBRARY_PATH")])
def test_the_app_takes_its_own_portaudio_and_no_other_on_the_mac(tmp_path, folder, setting):
    """PyInstaller's start code means to have the app looked at first, but in a packed app that part
    of it does nothing. So nothing of PyInstaller runs here either."""
    app, old = tmp_path / "app", tmp_path / folder / "libportaudio.dylib"
    own = app / PORTAUDIO / "libportaudio.dylib"
    for file in (own, old):
        file.parent.mkdir(parents=True)
        file.write_text("a library")
    env = {name: value for name, value in os.environ.items() if not name.startswith("DYLD_")}
    env |= {"HOME": str(tmp_path / "home")} | ({setting: str(old.parent)} if setting else {})

    def opened(*first: str) -> str:
        said = subprocess.run([sys.executable, "-c", WHAT_SOUNDDEVICE_OPENS, str(app), *first],
                              cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
        assert said.returncode == 0, said.stderr[-600:]
        return said.stdout.strip()

    assert opened() == str(old)     # one that sounddevice would take
    assert opened(str(PACKAGING / "entry.py")) == str(own)


mac_only = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is part of macOS")


def _on_a_plain_mac(*command):
    """What a command says that may read what the smoke tests let the app read."""
    import subprocess

    ran = subprocess.run(["sandbox-exec", "-f", str(PACKAGING / "plain_mac.sb"), *map(str, command)],
                         capture_output=True, text=True)
    return ran.returncode, ran.stdout, ran.stderr


@mac_only
def test_the_smoke_tests_do_not_see_the_python_that_built_the_app(tmp_path):
    for place in (".venv", ".local/share/uv/python", "uv-python-dir/cpython-3.11", "home"):
        (tmp_path / place).mkdir(parents=True)
        (tmp_path / place / "tool").write_text("made here", encoding="utf-8")
        code, read, why = _on_a_plain_mac("/bin/cat", tmp_path / place / "tool")
        if place == "home":
            assert (code, read) == (0, "made here")
        else:
            assert (code, read) == (1, "") and "Operation not permitted" in why


@mac_only
@pytest.mark.parametrize("folder", ["/Library/Frameworks/Python.framework", "/opt", "/usr/local"])
def test_the_smoke_tests_do_not_see_where_developers_tools_are_installed(folder):
    if not os.path.isdir(folder):
        pytest.skip(f"no {folder} on this Mac")
    code, seen, why = _on_a_plain_mac("/bin/ls", folder)
    assert (code, seen) == (1, "") and "Operation not permitted" in why


def _smoke_download(tmp_path, app: str):
    """Run packaging/smoke_download.sh on a stand-in for the app: a shell script."""
    import subprocess

    binary = tmp_path / "Sayso.app" / "Contents" / "MacOS" / "Sayso"
    binary.parent.mkdir(parents=True)
    binary.write_text('#!/bin/sh\nhere="$(dirname "$0")"\n' + app, encoding="utf-8")
    binary.chmod(0o755)
    ran = subprocess.run([str(PACKAGING / "smoke_download.sh"), str(tmp_path / "Sayso.app")],
                         capture_output=True, text=True, timeout=50,
                         env={**os.environ, "SSL_CERT_FILE": "/nowhere.pem"})
    return ran.returncode, ran.stdout, binary.parent


FETCHES = """
echo $$ > "$here/pid"; env > "$here/env"; ls -A "$HOME" > "$here/home"; echo "$@" > "$here/asked"
models="$HOME/Library/Application Support/Sayso/models"; mkdir -p "$models"
head -c 2000000 /dev/zero > "$models/model.bin.part"
exec sleep 40
"""


@mac_only
def test_the_download_check_is_content_with_the_first_megabyte_and_ends_the_app(tmp_path):
    code, said, here = _smoke_download(tmp_path, FETCHES)
    assert (code, said) == (0, "the app fetches its speech model\n")
    with pytest.raises(ProcessLookupError):
        os.kill(int((here / "pid").read_text()), 0)
    # The app got a recording, an empty home folder, and nobody else's list of authorities.
    assert (here / "asked").read_text().startswith("once --file ")
    assert (here / "home").read_text() == "" and "SSL_CERT" not in (here / "env").read_text()


@mac_only
@pytest.mark.parametrize("app", [
    'echo "error: could not download it (URLError)" >&2; exit 1',
    'echo "error: could not download it (URLError)"; exit 0',
])
def test_the_download_check_shows_what_an_app_that_cannot_fetch_says(tmp_path, app):
    code, said, _here = _smoke_download(tmp_path, app)
    assert code == 1 and "could not fetch its speech model" in said and "(URLError)" in said


@mac_only
def test_the_download_check_hides_the_developers_tools_from_the_app(tmp_path):
    """Else it would pass on the machine of whoever builds Sayso and fail on every other."""
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "authorities.pem").write_text("made here", encoding="utf-8")
    code, said, _here = _smoke_download(tmp_path, f'exec /bin/cat "{tmp_path}/.venv/authorities.pem"')
    assert code == 1 and "Operation not permitted" in said and "made here" not in said


def test_the_build_tries_the_app_as_on_a_mac_without_developer_tools():
    ci = (PACKAGING.parent / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    assert "./packaging/smoke_download.sh dist/Sayso.app" in ci
    started = [line.strip() for line in ci.splitlines() if "/Contents/MacOS/Sayso" in line]
    assert len(started) == 2 and all("sandbox-exec -f packaging/plain_mac.sb" in line
                                     for line in started)


# ---- the first run of every build ------------------------------------------------------------------

def test_a_release_waits_for_the_first_run_and_a_person_looks_at_macos_27():
    """GitHub has few Macs with macOS 27, so a draft doesn't wait for one. Its steps are the same."""
    flow = (ROOT / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    both, rest = flow.split("\n  first-run:\n")[1].split("\n  first-run-27:\n")
    newest, release = rest.split("\n  release:\n")
    assert "    needs: build\n" in both and "os: [macos-15, macos-26]\n" in both
    assert "    runs-on: ${{ matrix.os }}\n    timeout-minutes: 15\n    steps: &first-run\n" in both
    assert "packaging/first_run.py /Applications/Sayso.app" in both
    assert [line for line in newest.splitlines() if line.strip() and "#" not in line] == [
        "    needs: build", "    runs-on: xcode-27", "    timeout-minutes: 15", "    steps: *first-run"]
    assert "    needs: [build, first-run]\n" in release and "continue-on-error" not in flow
    page = (ROOT / "docs" / "maintainers.md").read_text(encoding="utf-8")
    assert "`first-run-27`" in page.split("### 6. Publish\n")[1].split("\n3. With the founder's OK")[0]


def test_the_first_run_looks_for_words_that_the_app_says():
    """Else a new word in the app would show in a build, after half an hour, and not here."""
    from sayso.config import SEED_CONFIG
    check = (PACKAGING / "first_run.py").read_text(encoding="utf-8")
    app = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "src/sayso/app").glob("*.py"))
    for words in ("Set Up Sayso", "Try it box", "Download", "Skip", "Continue", "Settings…",
                  "Paste Last Transcript", "Try Again", "Quit Sayso"):
        assert f'"{words}"' in check and f'"{words}"' in app, words
    assert '"Listening" not in' in check and 'LINE_LISTENING = "Listening…"' in app
    assert '"Hold " in page' in check and "message = (f'Hold {keys} and say something" in app
    assert '"\\nhistory_days = 90\\n"' in check and "\nhistory_days = 90\n" in SEED_CONFIG
    for words in ("connection dropped", "could not send"):
        assert f'"{words}" not in whole' in check and words in app, words


def test_the_first_run_knows_an_end_by_force_and_the_one_line_that_does_no_harm(monkeypatch, capsys):
    from sayso import hotkey
    from sayso.app import engine
    check = (PACKAGING / "first_run.py").read_text(encoding="utf-8")
    assert f"\nQUIT_BY_FORCE_S = {engine.QUIT_FORCE_EXIT_S}   # QUIT_FORCE_EXIT_S in " in check
    harmless = {}
    exec(re.search(r"\nHARMLESS = re\.compile\(.*?\n(?=STARTED)", check, re.S).group(), {"re": re}, harmless)
    fine = harmless["HARMLESS"].fullmatch

    listener = hotkey.TapRecovery.__new__(hotkey.TapRecovery)
    listener._tap = object()
    monkeypatch.setattr(hotkey, "enable_tap", lambda tap: None)
    for reason in (*hotkey.TAP_DISABLED_REASON, 0):
        listener._tap_disabled(reason)
    said = capsys.readouterr().err.splitlines()
    assert len(said) == len(hotkey.TAP_DISABLED_REASON) + 1 and all(fine(line) for line in said)
    listener._tap = None
    listener._tap_disabled(0)
    for line in (capsys.readouterr().err.strip(), "recording bar: AttributeError", "Traceback (most recent call last):",
                 "sayso window: ValueError", "macOS disabled the hotkey tap (x); re-enabled it, or not"):
        assert line and not fine(line), line
    assert fine("2026-12-27 18:40:22.123 Sayso[1234:5678] +[IMKClient subclass]: chose IMKClient_Modern")


def test_the_first_run_reads_macos_log_about_this_sayso_alone():
    """An error in a function that macOS calls is printed nowhere. macOS's log is the only place."""
    check = (PACKAGING / "first_run.py").read_text(encoding="utf-8")
    ours = ["2026-12-27 23:53:14.397 E  Sayso[77:42d7f1a] [com.apple.AppKit:General] OC_PythonException <redacted reason>",
            "2026-12-27 23:53:14.873 E  Sayso[77:42d7f1a] [com.apple.AppKit:Menu] NSMenu: Exception raised in menu delegate menuNeedsUpdate: <NSMenu: 0x1>\n"
            "    Title:\nException: <class 'ValueError'>: the reason stands in the last line",   # one entry
            "2026-12-27 23:53:15.012 Df Sayso[77:42d7f1b] [com.apple.AppKit:Window] order window front"]
    asked, noted = [], []

    def run(command, **_):
        asked.append(command)
        return types.SimpleNamespace(stderr="log: something about itself\n", stdout="\n".join([
            'Filtering the log data using "processID == 77"', "Timestamp  Ty Process[PID:TID]", ours[0],
            "2026-12-27 23:53:14.500 E  Sayso[770:42d7f1a] OC_PythonException\nabout Sayso[77:1] in its second line", *ours[1:]]))

    part = {"app": types.SimpleNamespace(pid=77), "subprocess": types.SimpleNamespace(run=run), "re": re, "note": noted.append}
    exec(re.search(r"\ndef in_macos_log\(.*?\n(?=\n\ndef )", check, re.S).group(), part)
    assert part["in_macos_log"]() == ours
    assert asked == [["/usr/bin/log", "show", "--last", "30m", "--style", "compact", "--predicate", "processID == 77"]]
    assert noted == ["macOS's log: log: something about itself"]   # when it can't be asked, that is why
    end = check.split("\ndef main() -> None:\n")[1]   # both questions come after Quit and before the good word, and both end the check
    places = [end.index(words) for words in (
        '    note(f"Quit Sayso ended it in',
        "    if any(WINDOW_ERROR.search(line) or not HARMLESS.fullmatch(line) for line in what_sayso_printed()):\n        stop(",
        '        note(f"printed, and harmless: {line}")\n', "    log = in_macos_log()\n    if not log:\n        stop(",
        "    if any(WINDOW_ERROR.search(entry) for entry in log):\n        stop(", '    note("first run ok")')]
    assert places == sorted(places)


def test_a_first_run_that_stops_ends_sayso_first_and_shows_the_errors_in_macos_log(capsys):
    check = (PACKAGING / "first_run.py").read_text(encoding="utf-8")
    done = []
    sayso = types.SimpleNamespace(poll=lambda: None, kill=lambda: done.append("ended"))

    def in_macos_log():
        done.append("asked")
        return ["09:00 Sayso[77:1] an entry about OC_PythonException", "09:01 Sayso[77:1] a harmless entry"]

    part = {"re": re, "sys": sys, "app": sayso, "note": done.append, "what_sayso_printed": lambda: ["a printed line"], "in_macos_log": in_macos_log}
    for piece in (r"\nWINDOW_ERROR = re\.compile\(.*?\)\n(?=[A-Z])", r"\ndef stop\(.*?\n(?=\n\ndef )"):
        exec(re.search(piece, check, re.S).group(), part)
    with pytest.raises(SystemExit) as end:
        part["stop"]("why it stops")
    assert end.value.code == 1 and done == ["why it stops", "ended", "asked"]   # were the log the first, a fault there would leave Sayso open
    shown = capsys.readouterr().out
    assert "a printed line" in shown and "OC_PythonException" in shown and "harmless" not in shown


def test_the_first_run_knows_an_error_of_the_window_code_in_every_form_macos_gives_it():
    """Seen on macOS 15, 26 and 27: a timer, a function for later, and on 26 and 27 the menu."""
    check = (PACKAGING / "first_run.py").read_text(encoding="utf-8")
    part = {"re": re}
    exec(re.search(r"\nWINDOW_ERROR = re\.compile\(.*?\)\n(?=[A-Z])", check, re.S).group(), part)
    start = "2026-12-27 20:07:07.892 E  Sayso[1370:1ba5] "
    for error in ("[com.apple.AppKit:General] <class 'ValueError'>: planted in a timer",   # macOS 15 and 26
                  "[com.apple.AppKit:General] OC_PythonException <redacted reason>",   # macOS 27
                  "[com.apple.AppKit:General] NSRangeException <redacted reason>",   # begun in macOS's own code, macOS 27
                  "[com.apple.AppKit:General] *** -[__NSArray0 objectAtIndex:]: index 5 beyond bounds for empty array",   # the same with its reason
                  "(Foundation) <class 'ValueError'>: in a function that answers a notice",   # macOS prints this one, too
                  "[com.apple.hiservices:HIExceptions] FAULT: OC_PythonException: <private>; <private>",   # the first one only
                  "[com.apple.hiservices:HIExceptions] FAULT: NSInvalidArgumentException: <private>; <private>",
                  "[com.apple.AppKit:Menu] NSMenu: Exception raised in menu delegate menuNeedsUpdate: <NSMenu: 0x60000035a3c0>"):
        assert part["WINDOW_ERROR"].search(start + error), error
    for good in ("[com.apple.launchservices:default] Unable to load Info.plist exceptions (gameModeOverrides)",
                 "[com.apple.launchservices:default] LSExceptions shared instance invalidated for timeout.",
                 "[com.apple.CFBundle:loading] dlsym cannot find symbol NSMakeRect in CFBundle 0x6000029882a0 (framework, loaded): <private>",
                 "[com.apple.AppKit:Window] order window front"):
        assert not part["WINDOW_ERROR"].search(start + good), good


def test_the_first_run_starts_nothing_on_a_persons_own_mac(tmp_path):
    """It would press keys there and open the microphone. It leaves nothing behind either."""
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    env = {**os.environ, "HOME": str(tmp_path), "TMPDIR": str(temporary)}
    env.pop("GITHUB_ACTIONS", None)
    app = tmp_path / "Sayso.app/Contents/MacOS/Sayso"
    app.parent.mkdir(parents=True)
    app.write_text(f"#!/bin/sh\ntouch '{tmp_path}/started'\n", encoding="utf-8")
    app.chmod(0o755)
    done = subprocess.run([sys.executable, str(PACKAGING / "first_run.py"), str(tmp_path / "Sayso.app")],
                          env=env, capture_output=True, text=True, timeout=30)
    assert done.returncode == 1 and "--on-this-mac" in done.stderr
    assert not (tmp_path / "started").exists() and not list(temporary.iterdir())


# ---- huggingface_hub: telemetry and a saved token --------------------------------------------------

# A fresh Python that imports sayso first, as the app and the sayso command do, with the real
# huggingface_hub. Every request is kept and refused, except the list of AI coding tools, which
# gets a made-up answer naming one tool. One of the steps below follows, then the requests are
# printed. `sys.argv[1]` is a temporary folder.
_HUB_PREAMBLE = r"""
import json, pathlib, socket, sys, time
import sayso
import httpx

def no_socket(*args, **kwargs):
    raise OSError("no network in tests")

socket.socket.connect = no_socket
socket.create_connection = no_socket
sent = []

def answer(self, request, *args, **kwargs):
    sent.append({"url": str(request.url), "user_agent": request.headers.get("user-agent", ""),
                 "token": "authorization" in request.headers})
    if request.url.path == "/api/agent-harnesses":
        return httpx.Response(200, request=request, json={
            "standardEnvVars": ["AI_AGENT"],
            "harnesses": {"kavya-coder": {"envVars": {"KAVYA_CODER": "1"}}}})
    raise httpx.ConnectError("no network in tests", request=request)

httpx.Client.send = answer
time.sleep = lambda seconds: None   # huggingface_hub retries a refused request after 1 to 8 s
tmp = pathlib.Path(sys.argv[1])
"""

# A first-run download of faster-whisper's model by the app.
_APP_DOWNLOAD = r"""
from sayso.app.download import HubSource
try:
    HubSource("medium", hub_dir=tmp / "hub").fetch(lambda phase, done, total: None)
except Exception:
    pass   # no model on disk and no network: the download fails, which is fine here
"""

# Loading `stt.whisper_weights` from a folder without tokenizer.json. faster-whisper then fetches
# the tokenizer of openai/whisper-tiny through the tokenizers library, which takes no token
# argument from Sayso. The speech model is never loaded: a stand-in takes its place.
_WEIGHTS_WITHOUT_TOKENIZER = r"""
import ctranslate2.models
from sayso.stt import whisper_local

class SpeechModel:
    is_multilingual = True

    def __init__(self, *args, **kwargs):
        pass

ctranslate2.models.Whisper = SpeechModel
weights = tmp / "my-weights"
weights.mkdir()
(weights / "model.bin").write_bytes(b"made up")
try:
    whisper_local.make_weights_model_factory(str(weights))("large-v3", "int8")
except Exception:
    pass   # no tokenizer on disk and no network: the load fails, which is fine here
"""


def _hub_requests(tmp_path, step: str, **env) -> list[dict]:
    """The requests of `step`, started from the made-up tool (KAVYA_CODER=1), with a made-up
    saved token (HF_TOKEN, what `hf auth login` would give). No Hugging Face variable of this
    environment is passed on, the test session's own included: importing sayso sets them."""
    import json
    import subprocess

    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(("HF_", "HUGGINGFACE_"))
             and k not in ("DISABLE_TELEMETRY", "DO_NOT_TRACK", "TRANSFORMERS_OFFLINE")}
    clean.update(HOME=str(tmp_path), HF_HOME=str(tmp_path / "hf"), KAVYA_CODER="1",
                 HF_TOKEN="hf_madeUpTestToken0000", **env)
    out = subprocess.run([sys.executable, "-c", _HUB_PREAMBLE + step + "print(json.dumps(sent))\n",
                          str(tmp_path)], capture_output=True, text=True, env=clean, check=True,
                         timeout=60)
    return json.loads(out.stdout.splitlines()[-1])


def test_importing_sayso_switches_huggingface_hub_telemetry_off(tmp_path):
    sent = _hub_requests(tmp_path, _APP_DOWNLOAD)
    assert any("/api/models/Systran/faster-whisper-medium/" in r["url"] for r in sent)
    assert [r["url"] for r in sent if r["url"].endswith("/api/agent-harnesses")] == []
    assert [r["user_agent"] for r in sent if "agent/" in r["user_agent"]] == []


def test_a_huggingface_hub_telemetry_setting_of_the_person_is_left_alone(tmp_path):
    """HF_HUB_DISABLE_TELEMETRY=0 set by the person stays, so the list is fetched and the tool is
    named. It also shows that the test above would see both."""
    sent = _hub_requests(tmp_path, _APP_DOWNLOAD, HF_HUB_DISABLE_TELEMETRY="0")
    assert any(r["url"].endswith("/api/agent-harnesses") for r in sent)
    assert any("agent/kavya-coder" in r["user_agent"] for r in sent)


def test_weights_without_a_tokenizer_send_no_saved_token(tmp_path):
    """The tokenizer fetch for a weights folder without tokenizer.json takes no token argument,
    so only HF_HUB_DISABLE_IMPLICIT_TOKEN=1, set by importing sayso, keeps the token back."""
    sent = _hub_requests(tmp_path, _WEIGHTS_WITHOUT_TOKENIZER)
    asked = [r for r in sent if "openai/whisper-tiny" in r["url"]]
    assert any("tokenizer.json" in r["url"] for r in asked)   # the fetch did start
    assert [r["url"] for r in sent if r["token"]] == []


def test_an_implicit_token_setting_of_the_person_is_left_alone(tmp_path):
    """HF_HUB_DISABLE_IMPLICIT_TOKEN=0 set by the person stays, so the saved token goes along with
    that tokenizer fetch. It also shows that the test above would see it."""
    sent = _hub_requests(tmp_path, _WEIGHTS_WITHOUT_TOKENIZER, HF_HUB_DISABLE_IMPLICIT_TOKEN="0")
    assert any("openai/whisper-tiny" in r["url"] and r["token"] for r in sent)


def test_an_executable_without_a_pyinstaller_archive_fails(check, tmp_path):
    # Fail closed: if the archive cannot be found, its packed files were not scanned.
    app = _make_app(tmp_path)
    exe = app / "Contents" / "MacOS" / "Sayso"
    exe.parent.mkdir()
    exe.write_bytes(MACHO + b"no archive here")
    found = check.problems(app, needles=_needles(check), linked=lambda p: [], rpaths_of=lambda p: [],
                           minimum_of=no_minimum)
    assert found == ["found no PyInstaller archive in Contents/MacOS/Sayso: packed files not scanned"]
    assert check.problems(app, needles=_needles(check), linked=lambda p: [], rpaths_of=lambda p: [],
                          expect_archive=False, minimum_of=no_minimum) == []


@pytest.mark.parametrize("name", ["base_library.zip", "thing.pyz", "x.pkg"])
def test_a_file_without_archive_markers_needs_no_pyinstaller(check, tmp_path, monkeypatch, name):
    # Only a file carrying a CArchive cookie or a PYZ header is handed to PyInstaller's readers.
    import builtins

    real_import = builtins.__import__

    def no_pyinstaller(module, *args, **kwargs):
        if module.startswith("PyInstaller"):
            raise ImportError("not installed")
        return real_import(module, *args, **kwargs)

    path = tmp_path / name
    path.write_bytes(b"plain bytes")
    monkeypatch.setattr(builtins, "__import__", no_pyinstaller)
    assert check.archive_kind(path) == ""
    assert list(check.archive_members(path)) == []


def test_archive_markers_are_read_from_the_bytes(check, tmp_path):
    cookie, pyz = tmp_path / "Sayso", tmp_path / "x.pyz"
    cookie.write_bytes(MACHO + b"..." + check.CARCHIVE_COOKIE + b"\0" * 80)
    pyz.write_bytes(check.PYZ_MAGIC + b"rest")
    assert check.archive_kind(cookie) == "carchive"
    assert check.archive_kind(pyz) == "pyz"
