"""The PyAV stand-in and the bundle check. No bundle is built here."""
from __future__ import annotations

import importlib.util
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
