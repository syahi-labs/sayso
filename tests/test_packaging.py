"""The PyAV stand-in and the bundle check. No bundle is built here."""
from __future__ import annotations

import importlib
import importlib.util
import sys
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


def _make_app(tmp_path: Path, with_stub: bool = True) -> Path:
    app = tmp_path / "Sayso.app"
    (app / "Contents" / "Resources").mkdir(parents=True)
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


def test_codec_link_in_a_macho_fails(check, tmp_path):
    app = _make_app(tmp_path)
    (app / "Contents" / "Frameworks").mkdir()
    (app / "Contents" / "Frameworks" / "thing.so").write_bytes(MACHO)
    found = check.problems(app, linked=lambda p: ["/usr/lib/libSystem.B.dylib", "@rpath/libdav1d.7.dylib"])
    assert any("libdav1d" in p for p in found)
    assert check.problems(app, linked=lambda p: ["/usr/lib/libSystem.B.dylib"]) == []


@pytest.mark.parametrize("needle", [b"x264", b"x265", b"avcodec_open2"])
def test_codec_bytes_in_a_macho_fail(check, tmp_path, needle):
    app = _make_app(tmp_path)
    (app / "Contents" / "Frameworks").mkdir()
    (app / "Contents" / "Frameworks" / "thing.so").write_bytes(MACHO + b"..." + needle)
    assert check.problems(app, linked=lambda p: [])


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
