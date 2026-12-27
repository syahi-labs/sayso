import dataclasses
from pathlib import Path

import pytest

from sayso.config import RefineCfg, load_config, parse_overrides
from sayso.doctor import remote_hosts


def test_defaults_when_no_file(tmp_path):
    cfg = load_config(tmp_path / "missing.toml")
    assert cfg.hotkey.chord == "<fn>|<alt_r>"
    assert cfg.hotkey.mode == "auto"
    assert cfg.hotkey.hold_threshold_ms == 300
    assert cfg.hotkey.release_grace_ms == 50
    assert cfg.hotkey.double_tap_ms == 500
    assert cfg.hotkey.combo_window_ms == 150
    assert cfg.audio.post_release_ms == 150
    assert cfg.audio.sample_rate == 16000
    assert cfg.audio.max_seconds == 120.0
    assert cfg.audio.stall_seconds == 3.0
    assert cfg.audio.cap_warning_s == 10.0
    assert cfg.history.keep_audio_days == 3
    assert cfg.stt.backend == "auto"
    assert cfg.stt.whisper_model == "medium"
    assert cfg.stt.language == "hi"
    assert cfg.stt.chunk_language == "auto"
    assert cfg.stt.initial_prompt == (
        "हाँ, तो आज का plan यह है: पहले meeting, फिर client call. "
        "Let's get started. Okay, done. ठीक है।"
    )
    assert cfg.refine.backend == "basic"
    assert cfg.refine.fallback == "basic"
    assert cfg.refine.basic_fillers_extra == () and cfg.refine.basic_keep == ()
    assert cfg.refine.model == ""
    assert cfg.refine.mode == "clean"
    assert cfg.refine.timeout_s == 10.0
    assert cfg.refine.skip_short_words == 8
    assert cfg.inject.restore_clipboard is True
    assert cfg.inject.paste_delay_ms == 750
    assert cfg.inject.detect_text_field is True
    assert cfg.history.enabled is True
    assert cfg.history.path == Path("~/.local/share/sayso/history.jsonl").expanduser()
    assert cfg.safety.min_free_ram_gb == 1.0


def test_file_values_override_defaults(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('[refine]\nbackend = "none"\n[stt]\nlanguage = "en"\n', encoding="utf-8")
    cfg = load_config(p)
    assert cfg.refine.backend == "none"
    assert cfg.stt.language == "en"
    assert cfg.stt.whisper_model == "medium"


def test_dotted_overrides_win(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('[refine]\nbackend = "none"\n', encoding="utf-8")
    cfg = load_config(p, overrides={"refine.backend": "smart", "audio.max_seconds": 30})
    assert cfg.refine.backend == "smart"
    assert cfg.audio.max_seconds == 30.0


# ---- clean-up with Ollama, which Sayso no longer has ----------------------------------------

OLD_FILE = """\
[refine]
backend = "ollama"
host = "http://192.0.2.7:11434"
model = "qwen2.5-coder:7b"
"""
ONLY_FOR_OLLAMA = ["host", "keep_alive", "num_ctx", "ollama_num_parallel",
                   "refiner_vram_gb_default", "yield_min_free_margin_gb", "yield_to_gpu_work"]


@pytest.mark.parametrize("ask", ["file", "override"])
def test_ollama_in_the_settings_is_read_as_basic(tmp_path, ask):
    """Nobody's dictation stops, and Basic runs on this Mac, so the text goes nowhere new."""
    p = tmp_path / "config.toml"
    p.write_text(OLD_FILE if ask == "file" else "", encoding="utf-8")
    cfg = load_config(p, overrides={"refine.backend": "ollama"} if ask == "override" else None)
    assert cfg.refine.backend == "basic" and cfg.ollama_removed
    assert remote_hosts(cfg) == []
    assert p.read_text(encoding="utf-8") == (OLD_FILE if ask == "file" else "")


def test_the_rest_of_an_old_file_counts_as_before(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(OLD_FILE + 'strength = "off"\n[stt]\nlanguage = "hi"\n', encoding="utf-8")
    cfg = load_config(p)
    assert (cfg.refine.strength, cfg.stt.language) == ("off", "hi")
    with pytest.raises(ValueError, match="refine.bogus"):
        load_config(p, overrides={"refine.bogus": "1"})


@pytest.mark.parametrize("backend", ["basic", "smart", "none"])
def test_another_backend_in_the_same_old_file_is_enough(tmp_path, backend):
    p = tmp_path / "config.toml"
    p.write_text(OLD_FILE, encoding="utf-8")
    cfg = load_config(p, overrides={"refine.backend": backend})
    assert cfg.refine.backend == backend and not cfg.ollama_removed


@pytest.mark.parametrize("text", ["ollama_removed = true\n", "[ollama_removed]\nx = 1\n"])
def test_that_ollama_was_removed_is_not_a_setting(tmp_path, text):
    p = tmp_path / "config.toml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="ollama_removed"):
        load_config(p)


@pytest.mark.parametrize("value", ["1", '"x"', "true", "-1"])
@pytest.mark.parametrize("key", ONLY_FOR_OLLAMA)
def test_what_only_ollama_read_does_nothing_in_an_old_file(tmp_path, key, value):
    p = tmp_path / "config.toml"
    p.write_text(f"[refine]\n{key} = {value}\ntimeout_s = 6\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.refine == dataclasses.replace(RefineCfg(), timeout_s=6.0)
    assert not hasattr(cfg.refine, key)


@pytest.mark.parametrize("key", ONLY_FOR_OLLAMA)
def test_what_only_ollama_read_is_unknown_everywhere_else(tmp_path, key):
    with pytest.raises(ValueError, match=f"unknown config key: refine.{key}"):
        load_config(None, overrides={f"refine.{key}": "1"})
    p = tmp_path / "config.toml"
    p.write_text(f"[stt]\n{key} = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"stt.{key}"):
        load_config(p)


def test_unknown_key_raises(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('[stt]\nbogus = 1\n', encoding="utf-8")
    with pytest.raises(ValueError, match="stt.bogus"):
        load_config(p)


def test_removed_audio_device_key_is_unknown(tmp_path):
    with pytest.raises(ValueError, match="audio.device"):
        load_config(tmp_path / "missing.toml", overrides={"audio.device": "Built-in"})


def test_values_are_coerced_by_field_type(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('[audio]\nsample_rate = "16000"\nmax_seconds = 45\n[history]\npath = "~/x/h.jsonl"\n',
                 encoding="utf-8")
    cfg = load_config(p, overrides={"refine.timeout_s": "6", "stt.beam_size": "3",
                                    "refine.skip_short_words": "5"})
    assert cfg.audio.sample_rate == 16000 and isinstance(cfg.audio.sample_rate, int)
    assert cfg.audio.max_seconds == 45.0 and isinstance(cfg.audio.max_seconds, float)
    assert cfg.history.path == Path("~/x/h.jsonl").expanduser()
    assert cfg.refine.timeout_s == 6.0
    assert cfg.stt.beam_size == 3
    assert cfg.refine.skip_short_words == 5 and isinstance(cfg.refine.skip_short_words, int)


def test_uncoercible_value_raises_naming_key(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('[audio]\nmax_seconds = "abc"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="audio.max_seconds"):
        load_config(p)


def test_bool_field_requires_a_real_bool(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('[history]\nenabled = "yes"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="history.enabled"):
        load_config(p)


def test_bool_rejected_for_int_and_float_fields(tmp_path):
    # Bool given to float field
    with pytest.raises(ValueError, match="audio.max_seconds"):
        load_config(tmp_path / "missing.toml", overrides={"audio.max_seconds": True})
    # Bool given to int field
    with pytest.raises(ValueError, match="stt.beam_size"):
        load_config(tmp_path / "missing.toml", overrides={"stt.beam_size": False})


def test_the_post_release_buffer_defaults_to_150_ms(tmp_path):
    """A release lands a little before the last word ends. 150 ms on top of the 50 ms release
    grace keeps about 200 ms after the key comes up."""
    cfg = load_config(tmp_path / "missing.toml")
    assert cfg.audio.post_release_ms == 150 and isinstance(cfg.audio.post_release_ms, int)
    assert load_config(tmp_path / "missing.toml",
                       overrides={"audio.post_release_ms": 0}).audio.post_release_ms == 0
    assert load_config(tmp_path / "missing.toml",
                       overrides={"audio.post_release_ms": "250"}).audio.post_release_ms == 250


def test_only_the_vocabulary_default_is_redirected_under_test(tmp_path):
    """The autouse fixture in conftest keeps tests off the real vocabulary.txt, which `run`
    writes a seed into. It must move that one default and nothing else: `isolate_home` moves HOME
    itself, and huggingface_hub's cache folder is pointed at the real cache on purpose so the slow
    tests' model lookup is not moved."""
    from pathlib import Path

    from sayso.stt.whisper_local import hub_cache_dir
    from conftest import REAL_HOME

    cfg = load_config(tmp_path / "missing.toml")
    assert cfg.stt.vocabulary_path != Path("~/.config/sayso/vocabulary.txt").expanduser()
    assert cfg.history.path == Path("~/.local/share/sayso/history.jsonl").expanduser()
    assert hub_cache_dir() == (REAL_HOME / ".cache/huggingface/hub").resolve()


def test_the_vocabulary_default_follows_the_module_constant(monkeypatch, tmp_path):
    from pathlib import Path

    from sayso import config as config_module

    monkeypatch.setattr(config_module, "DEFAULT_VOCABULARY_PATH", Path(tmp_path / "vocab.txt"))
    assert load_config(tmp_path / "missing.toml").stt.vocabulary_path == tmp_path / "vocab.txt"


# ---- new stt fields ------------------------------------------------------------------


def test_stt_device_and_remote_model_defaults():
    from sayso.config import Config
    assert Config().stt.device == "cpu"
    assert Config().stt.remote_model == "syahi-hinglish"
    assert Config().stt.remote_url == ""
    assert Config().stt.backend == "auto"


def test_stt_device_override_by_dotted_key():
    from sayso.config import load_config
    assert load_config(None, {"stt.device": "cuda"}).stt.device == "cuda"


def test_stt_chunk_language_override_by_dotted_key():
    from sayso.config import load_config
    assert load_config(None, {"stt.chunk_language": "configured"}).stt.chunk_language == "configured"




def test_whispercpp_defaults():
    cfg = load_config(None)
    assert cfg.stt.whispercpp_model == "large-v3-turbo-q5_0"
    assert cfg.stt.whispercpp_models_dir == "" and cfg.stt.whispercpp_gpu is True
    assert cfg.stt.whispercpp_threads == 0 and cfg.stt.backend == "auto"


def test_whispercpp_model_must_be_one_that_is_offered():
    for name in ("large-v3-turbo-q5_0", "large-v3-turbo", "medium-q5_0"):
        assert load_config(None, {"stt.whispercpp_model": name}).stt.whispercpp_model == name
    with pytest.raises(ValueError, match="stt.whispercpp_model must be one of"):
        load_config(None, {"stt.whispercpp_model": "huge"})


def test_hindi_script_defaults_to_devanagari_and_takes_only_the_two_choices():
    assert load_config(None).refine.hindi_script == "devanagari"
    assert load_config(None, {"refine.hindi_script": "roman"}).refine.hindi_script == "roman"
    with pytest.raises(ValueError, match="refine.hindi_script must be one of devanagari, roman"):
        load_config(None, {"refine.hindi_script": "latin"})


def test_set_overrides_are_parsed_here_without_the_cli():
    """`sayso --set` and scripts/live_parity.py share this parser; it lives here so a script can
    use it without importing cli.py and its key listener."""
    assert parse_overrides(["stt.beam_size=1", "stt.whispercpp_gpu=False", "x.ratio=0.5",
                            "stt.language=hi", "a.b=c=d"]) == {
        "stt.beam_size": 1, "stt.whispercpp_gpu": False, "x.ratio": 0.5, "stt.language": "hi",
        "a.b": "c=d"}
    with pytest.raises(SystemExit, match="key=value"):
        parse_overrides(["stt.beam_size"])


@pytest.mark.parametrize("line", ["[history]\nkeep_audio_days = inf", "[hotkey]\nhold_threshold_ms = inf",
                                  '[history]\npath = "~Documents/history.jsonl"',
                                  '[stt]\nvocabulary_path = "~Documents/words.txt"',
                                  '[stt]\nwhispercpp_models_dir = " ~Documents/models"',
                                  '[stt]\nwhisper_weights = "~Documents/w"'])
def test_a_number_without_end_and_a_folder_of_nobody_are_mistakes_like_any_other(line, tmp_path):
    """They were an OverflowError and a RuntimeError ("~Documents" without the slash is the home
    folder of a user of that name), which only ValueErrors are caught for."""
    path = tmp_path / "config.toml"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad value for " + line[1:].split("]")[0]):
        load_config(path)
