"""The transcriber and refiner factories live outside cli.py so the server can import them
on a box with no display (cli imports pynput through hotkey)."""
import sys

from sayso.config import Config, load_config


def test_factories_import_without_cli_or_hotkey(monkeypatch):
    # Through monkeypatch, so both modules are back in sys.modules after the test. A plain del
    # let a later test import a second sayso.cli, one the conftest's force-exit stub does not
    # cover, and its real os._exit then ended the whole run with code 0 partway through.
    for name in ("sayso.cli", "sayso.hotkey"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import sayso.factories  # noqa: F401
    assert "sayso.cli" not in sys.modules
    assert "sayso.hotkey" not in sys.modules


def test_local_transcriber_carries_device_and_prompt(tmp_path):
    from sayso.factories import make_local_transcriber
    cfg = load_config(None, {"stt.device": "cuda", "stt.vocabulary_path": str(tmp_path / "v.txt")})
    t = make_local_transcriber(cfg, prompt="p")
    assert t.device == "cuda" and t.initial_prompt == "p" and t.model_size == cfg.stt.whisper_model
    assert t.chunk_language == "auto"


def test_local_transcriber_carries_the_configured_chunk_language(tmp_path):
    from sayso.factories import make_local_transcriber
    cfg = load_config(None, {"stt.chunk_language": "configured",
                             "stt.vocabulary_path": str(tmp_path / "v.txt")})
    t = make_local_transcriber(cfg, prompt="p")
    assert t.chunk_language == "configured"


def test_remote_transcriber_gets_the_model_name(tmp_path):
    from sayso.factories import make_transcriber
    cfg = load_config(None, {"stt.backend": "remote", "stt.remote_url": "https://api.example.com", "stt.remote_model": "whisper-large-v3",
                             "stt.vocabulary_path": str(tmp_path / "v.txt")})
    t = make_transcriber(cfg)
    assert t.url == "https://api.example.com" and t.model == "whisper-large-v3"


def test_remote_transcriber_gets_the_macs_refine_mode_and_flag(tmp_path):
    """The Mac's own [refine] settings must travel to the server (I3), or `--set
    refine.mode=english` and `refine.backend=none` silently stop doing anything on the
    remote path."""
    from sayso.factories import make_transcriber
    cfg = load_config(None, {"stt.backend": "remote", "stt.remote_url": "https://api.example.com", "refine.mode": "hindi",
                             "refine.backend": "none",
                             "stt.vocabulary_path": str(tmp_path / "v.txt")})
    t = make_transcriber(cfg)
    assert t.mode == "hindi" and t.refine is False


def test_remote_transcriber_refine_flag_is_true_for_an_ollama_backend(tmp_path):
    from sayso.factories import make_transcriber
    cfg = load_config(None, {"stt.backend": "remote", "stt.remote_url": "https://api.example.com",
                             "refine.backend": "ollama",
                             "stt.vocabulary_path": str(tmp_path / "v.txt")})
    assert make_transcriber(cfg).refine is True


def test_remote_transcriber_carries_the_configured_timeout_scaling(tmp_path):
    """A long dictation must never time out and fall back to the local model just because
    the factory forgot to pass the scaling knobs through from config."""
    from sayso.factories import make_transcriber
    cfg = load_config(None, {"stt.backend": "remote", "stt.remote_url": "https://api.example.com",
                             "stt.remote_timeout_per_audio_s": 0.5,
                             "stt.remote_timeout_max_s": 30.0,
                             "stt.vocabulary_path": str(tmp_path / "v.txt")})
    t = make_transcriber(cfg)
    assert t.timeout_per_audio_s == 0.5 and t.timeout_max_s == 30.0


def test_none_refiner():
    from sayso.factories import make_refiner
    assert make_refiner(load_config(None, {"refine.backend": "none"})).name == "none"


def test_ollama_refiner_carries_the_configured_yield_settings():
    """A yield gate the factory forgot to configure would either never yield (fighting a
    daytime job every time) or always compare against the wrong VRAM budget."""
    from sayso.factories import make_refiner
    cfg = load_config(None, {"refine.backend": "ollama", "refine.yield_to_gpu_work": False,
                             "refine.yield_min_free_margin_gb": 5.0,
                             "refine.refiner_vram_gb_default": 12.0})
    r = make_refiner(cfg)
    assert r.yield_to_gpu_work is False
    assert r._yield_gate.min_free_margin_gb == 5.0
    assert r._yield_gate.default_vram_gb == 12.0


def test_ollama_refiner_carries_the_configured_num_parallel():
    """A yield gate that forgot num_parallel would default to 1 always, which is only right for
    the server's actual live setup; a box configured for real parallel serving needs this threaded
    through or the resident match would reject its own genuinely resident refiner."""
    from sayso.factories import make_refiner
    r = make_refiner(load_config(None, {"refine.backend": "ollama", "refine.ollama_num_parallel": 4}))
    assert r._yield_gate.num_parallel == 4


def test_ollama_refiner_carries_the_configured_num_ctx():
    """Both the requests and the yield gate's resident match read it, so a factory that
    dropped it would send 24576 and look for a runner at 4096, or the other way round."""
    from sayso.factories import make_refiner
    r = make_refiner(load_config(None, {"refine.backend": "ollama", "refine.num_ctx": 24576}))
    assert r.num_ctx == 24576
    assert r._yield_gate.num_ctx == 24576
    d = make_refiner(load_config(None, {"refine.backend": "ollama"}))
    assert d.num_ctx == 4096
    assert d._yield_gate.num_ctx == 4096


def test_cli_reexports_the_factories():
    from sayso import cli, factories
    assert cli.make_transcriber is factories.make_transcriber
    assert cli.make_refiner is factories.make_refiner
    assert cli.make_local_transcriber is factories.make_local_transcriber


def test_ollama_refiner_carries_the_configured_strict_word_guard():
    from sayso.factories import make_refiner
    assert make_refiner(load_config(None, {"refine.backend": "ollama"})).strict_word_guard is True
    assert make_refiner(load_config(None, {"refine.backend": "ollama", "refine.strict_word_guard": False})).strict_word_guard is False


def test_whispercpp_backend_builds_the_whispercpp_transcriber_without_loading_anything(tmp_path, monkeypatch):
    from sayso.factories import make_transcriber
    from sayso.stt import whispercpp
    from sayso.stt.whispercpp import WhisperCppTranscriber

    monkeypatch.setattr(whispercpp, "ensure_model",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")))
    cfg = load_config(None, {"stt.backend": "whispercpp", "stt.whispercpp_model": "medium-q5_0",
                             "stt.whispercpp_models_dir": str(tmp_path / "m"),
                             "stt.whispercpp_threads": 3, "stt.beam_size": 2,
                             "stt.chunk_language": "configured",
                             "stt.vocabulary_path": str(tmp_path / "v.txt")})
    t = make_transcriber(cfg)
    assert isinstance(t, WhisperCppTranscriber) and t.name == "whispercpp"
    assert t.model_size == "medium-q5_0" and t.beam_size == 2 and t.chunk_language == "configured"
    assert t.use_gpu is True and t.initial_prompt


def test_whispercpp_gpu_off_is_carried(tmp_path):
    from sayso.factories import make_transcriber
    cfg = load_config(None, {"stt.backend": "whispercpp", "stt.whispercpp_gpu": False,
                             "stt.vocabulary_path": str(tmp_path / "v.txt")})
    assert make_transcriber(cfg).use_gpu is False


def test_unknown_backend_names_all_three(tmp_path):
    import pytest
    from sayso.factories import make_transcriber
    cfg = load_config(None, {"stt.backend": "nope", "stt.vocabulary_path": str(tmp_path / "v.txt")})
    with pytest.raises(ValueError, match="whispercpp"):
        make_transcriber(cfg)


def test_the_progress_callback_can_be_replaced(tmp_path):
    from sayso.factories import make_whispercpp_transcriber
    seen = []
    cfg = load_config(None, {"stt.backend": "whispercpp",
                             "stt.vocabulary_path": str(tmp_path / "v.txt")})
    t = make_whispercpp_transcriber(cfg, prompt="p", progress=seen.append)
    assert t.initial_prompt == "p"


def test_smart_refiner_reads_the_models_folder_and_the_guard_settings(tmp_path):
    from sayso.factories import make_refiner
    from sayso.refine import smart_model
    cfg = load_config(None, {"refine.backend": "smart", "refine.timeout_s": 3.0,
                             "refine.strict_word_guard": False,
                             "stt.whispercpp_models_dir": str(tmp_path)})
    r = make_refiner(cfg)
    assert r.name == "smart" and r.timeout_s == 3.0 and r.strict_word_guard is False
    assert r._path_fn() is None                      # nothing in the folder: no model, no load
    (tmp_path / smart_model.FILENAME).write_bytes(b"x" * 10)
    assert r._path_fn() is None                      # wrong size is not the model
