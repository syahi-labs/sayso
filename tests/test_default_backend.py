"""The default speech backend (`stt.backend = "auto"`): whisper.cpp on Apple Silicon, faster-whisper
otherwise, and the model inside the offline installer. Fakes only: no model, no GPU, no network."""
import dataclasses
import sys
from pathlib import Path

import pytest

from sayso import cli, doctor
from sayso.config import load_config
from sayso.factories import make_transcriber, resolve_backend
from sayso.stt import models, whispercpp
from sayso.stt.whisper_local import WhisperLocalTranscriber
from sayso.stt.whispercpp import WhisperCppTranscriber
from sayso.stt.whispercpp import default_backend_choice as real_choice   # before the fixture patches it


def auto_cfg(**over):
    return load_config(None, {"stt.backend": "auto", **over})


# ---- the choice ------------------------------------------------------------------------------

def test_apple_silicon_with_a_working_import_picks_whispercpp(monkeypatch):
    monkeypatch.setattr(whispercpp, "apple_silicon", lambda: True)
    monkeypatch.setattr(whispercpp, "pywhispercpp_import_problem", lambda: "")
    assert real_choice() == ("whispercpp", "")


def test_an_intel_mac_falls_back_without_importing_pywhispercpp(monkeypatch):
    monkeypatch.setattr(whispercpp, "apple_silicon", lambda: False)
    monkeypatch.setattr(whispercpp, "pywhispercpp_import_problem",
                        lambda: pytest.fail("must not import on Intel"))
    backend, why = real_choice()
    assert backend == "whisper" and "not Apple Silicon" in why


def test_a_failed_import_falls_back_and_names_the_error(monkeypatch):
    monkeypatch.setattr(whispercpp, "apple_silicon", lambda: True)
    monkeypatch.setattr(whispercpp, "pywhispercpp_import_problem", lambda: "ImportError")
    backend, why = real_choice()
    assert backend == "whisper" and "ImportError" in why


def test_the_import_problem_is_one_short_word(monkeypatch):
    monkeypatch.setitem(sys.modules, "pywhispercpp.model", None)    # makes the import raise
    assert whispercpp.pywhispercpp_import_problem() in {"ImportError", "ModuleNotFoundError"}


def test_an_explicit_backend_is_never_second_guessed(monkeypatch):
    monkeypatch.setattr(whispercpp, "default_backend_choice", lambda: pytest.fail("not asked"))
    for name in ("whisper", "whispercpp", "remote"):
        assert resolve_backend(load_config(None, {"stt.backend": name})) == (name, "")


# ---- the transcriber -------------------------------------------------------------------------

def test_auto_builds_a_whispercpp_transcriber_where_it_can_run(monkeypatch):
    monkeypatch.setattr(whispercpp, "default_backend_choice", lambda: ("whispercpp", ""))
    t = make_transcriber(auto_cfg())
    assert isinstance(t, WhisperCppTranscriber) and t._model is None     # built, not loaded


def test_auto_falls_back_to_faster_whisper_and_logs_once(monkeypatch, capsys):
    monkeypatch.setattr(whispercpp, "default_backend_choice",
                        lambda: ("whisper", "pywhispercpp did not import (ImportError)"))
    assert isinstance(make_transcriber(auto_cfg()), WhisperLocalTranscriber)
    assert isinstance(make_transcriber(auto_cfg()), WhisperLocalTranscriber)
    err = capsys.readouterr().err
    assert err.count("faster-whisper") == 1 and "ImportError" in err


def test_a_plain_fallback_to_the_default_says_nothing(monkeypatch, capsys):
    make_transcriber(auto_cfg())          # the suite's fixed answer is ("whisper", "")
    assert capsys.readouterr().err == ""


def test_the_remote_fallback_is_still_faster_whisper(monkeypatch):
    monkeypatch.setattr(whispercpp, "default_backend_choice", lambda: ("whispercpp", ""))
    t = make_transcriber(load_config(None, {"stt.backend": "remote",
                                            "stt.remote_url": "https://api.example.com"}))
    assert isinstance(t.fallback, WhisperLocalTranscriber)


def test_the_grace_budget_for_auto_is_the_local_one():
    assert cli.max_grace_s(auto_cfg()) == cli.max_grace_s(load_config(None, {"stt.backend": "whisper"}))


# ---- the model inside the app ----------------------------------------------------------------

@pytest.fixture
def tiny_model(monkeypatch):
    """The default model, shrunk to 10 bytes so a test can write a real file."""
    small = dataclasses.replace(models.MODELS[models.DEFAULT_MODEL], size=10)
    monkeypatch.setitem(models.MODELS, models.DEFAULT_MODEL, small)
    return small


def test_a_source_install_has_no_bundled_models(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert models.bundled_models_dir() is None
    assert models.bundled_model_path(models.DEFAULT_MODEL) is None


def test_the_frozen_app_looks_in_contents_resources_models(monkeypatch, tmp_path):
    exe = tmp_path / "Sayso.app" / "Contents" / "MacOS" / "Sayso"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    assert models.bundled_models_dir() == (tmp_path / "Sayso.app").resolve() / "Contents" / "Resources" / "models"


def test_a_bundled_model_must_be_there_at_its_full_size(tiny_model, tmp_path):
    assert models.bundled_model_path(models.DEFAULT_MODEL, tmp_path) is None
    target = models.model_path(models.DEFAULT_MODEL, tmp_path)
    target.write_bytes(b"x" * 9)
    assert models.bundled_model_path(models.DEFAULT_MODEL, tmp_path) is None
    target.write_bytes(b"x" * 10)
    assert models.bundled_model_path(models.DEFAULT_MODEL, tmp_path) == target


def test_the_engine_factory_uses_the_bundled_model_before_any_download(monkeypatch, tmp_path):
    bundled = tmp_path / "in-app" / "ggml-large-v3-turbo-q5_0.bin"
    loaded = []

    class FakeEngine:
        gpu = True

        def __init__(self, path, **kw):
            loaded.append(Path(path))

    monkeypatch.setattr(whispercpp, "bundled_model_path", lambda name: bundled)
    monkeypatch.setattr(whispercpp, "ensure_model", lambda *a, **k: pytest.fail("downloaded"))
    monkeypatch.setattr(whispercpp, "PyWhisperCppEngine", FakeEngine)
    folder = tmp_path / "support"
    whispercpp.make_engine_factory(directory=folder)("large-v3-turbo-q5_0", "ggml")
    assert loaded == [bundled] and folder.is_dir()      # the folder holds the load note


def test_the_engine_factory_downloads_when_nothing_is_bundled(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(whispercpp, "bundled_model_path", lambda name: None)
    monkeypatch.setattr(whispercpp, "ensure_model", lambda name, folder, progress: asked.append(name)
                        or tmp_path / "m.bin")
    monkeypatch.setattr(whispercpp, "PyWhisperCppEngine", lambda path, **kw: type("E", (), {"gpu": True})())
    whispercpp.make_engine_factory(directory=tmp_path)("large-v3-turbo-q5_0", "ggml")
    assert asked == ["large-v3-turbo-q5_0"]


# ---- doctor ----------------------------------------------------------------------------------

def test_doctor_reports_auto_and_what_it_runs():
    from test_doctor import by_name, probes
    c = by_name(doctor.run_checks(auto_cfg(), probes(backend_choice=lambda cfg: ("whispercpp", ""),
                                                      whispercpp_runtime=lambda: {"installed": True,
                                                                                  "version": "1.5.1",
                                                                                  "metal_built": True},
                                                      whispercpp_model=lambda n, d: True,
                                                      whispercpp_last_load=lambda d: None)))
    assert c["stt_backend"].detail == "auto, running whispercpp (large-v3-turbo-q5_0)"
    assert "stt_fallback" not in c and "whispercpp_model" in c


def test_doctor_explains_the_fallback_as_a_warning_not_a_failure():
    from test_doctor import by_name, probes
    why = "this Mac is not Apple Silicon, so whisper.cpp with Metal is not available"
    c = by_name(doctor.run_checks(auto_cfg(), probes(backend_choice=lambda cfg: ("whisper", why))))
    assert c["stt_backend"].detail.startswith("auto, running whisper (medium")
    assert not c["stt_fallback"].ok and why in c["stt_fallback"].detail and c["stt_fallback"].fix == ""
    assert "whispercpp_model" not in c


def test_doctor_says_when_the_model_is_bundled(monkeypatch):
    from test_doctor import by_name, probes
    monkeypatch.setattr(doctor, "bundled_model_path", lambda name: Path("/app/m.bin"))
    c = by_name(doctor.run_checks(load_config(None, {"stt.backend": "whispercpp"}), probes(
        whispercpp_runtime=lambda: {"installed": True, "version": "1.5.1", "metal_built": True},
        whispercpp_last_load=lambda d: None, whispercpp_model=lambda n, d: True)))
    assert c["whispercpp_model"].ok and "bundled in the app" in c["whispercpp_model"].detail


def test_the_default_model_probe_counts_a_bundled_model(monkeypatch, tmp_path):
    monkeypatch.setattr(doctor, "bundled_model_path", lambda name: Path("/app/m.bin"))
    assert doctor._whispercpp_model_present("large-v3-turbo-q5_0", str(tmp_path))


# ---- selftest --------------------------------------------------------------------------------

def run_selftest(monkeypatch, capsys, args, problem="", metal=True, bundled=None):
    monkeypatch.setattr(whispercpp, "pywhispercpp_import_problem", lambda: problem)
    monkeypatch.setattr(whispercpp, "metal_library_present", lambda: metal)
    monkeypatch.setattr(models, "bundled_model_path", lambda name, directory=None: bundled)
    code = cli.main(["selftest", *args])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_selftest_reports_pywhispercpp_and_metal_without_a_model(monkeypatch, capsys):
    code, out, _ = run_selftest(monkeypatch, capsys, [])
    assert code == 0 and "pywhispercpp" in out and "Metal library present" in out


def test_selftest_expecting_whispercpp_fails_on_an_import_error(monkeypatch, capsys):
    code, out, err = run_selftest(monkeypatch, capsys, ["--expect-whispercpp"], problem="ImportError")
    assert code == 1 and "did not import" in out and "not usable" in err


def test_selftest_expecting_whispercpp_fails_without_the_metal_library(monkeypatch, capsys):
    code, out, err = run_selftest(monkeypatch, capsys, ["--expect-whispercpp"], metal=False)
    assert code == 1 and "MISSING" in out


def test_selftest_without_the_flag_only_reports_a_missing_pywhispercpp(monkeypatch, capsys):
    code, out, _ = run_selftest(monkeypatch, capsys, [], problem="ModuleNotFoundError")
    assert code == 0 and "did not import" in out


def test_selftest_expecting_the_bundled_model(monkeypatch, capsys):
    code, _, err = run_selftest(monkeypatch, capsys, ["--expect-bundled-model"])
    assert code == 1 and "not inside the app" in err
    code, out, _ = run_selftest(monkeypatch, capsys, ["--expect-bundled-model"], bundled=Path("/m"))
    assert code == 0 and "bundled in the app" in out
