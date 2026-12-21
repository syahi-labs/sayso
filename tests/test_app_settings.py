"""Where the app keeps things, the clean-up tier switch, and the Smart stub."""
import tomllib

from sayso import config
from sayso.app import settings
from sayso.app.settings import (TIER_BASIC, TIER_POWER, TIER_SMART, StubSmartHook, set_config_value,
                                tier_choices, tier_of)


def read(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def test_a_missing_file_is_created_with_the_section(tmp_path):
    path = tmp_path / "sub" / "config.toml"
    set_config_value(path, "refine", "backend", "ollama")
    assert read(path) == {"refine": {"backend": "ollama"}}


def test_an_existing_key_is_replaced_in_place_and_comments_survive(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("# mine\n[history]\nhistory_days = 90\n\n[refine]\n# tier\nbackend = \"basic\"  \n"
                    "fallback = \"raw\"\n", encoding="utf-8")
    set_config_value(path, "refine", "backend", "ollama")
    text = path.read_text(encoding="utf-8")
    assert "# mine" in text and "# tier" in text
    assert read(path) == {"history": {"history_days": 90},
                          "refine": {"backend": "ollama", "fallback": "raw"}}


def test_a_new_key_lands_inside_its_section_not_the_next_one(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[refine]\nfallback = \"raw\"\n\n[history]\nhistory_days = 5\n", encoding="utf-8")
    set_config_value(path, "refine", "backend", "basic")
    assert read(path) == {"refine": {"fallback": "raw", "backend": "basic"},
                          "history": {"history_days": 5}}


def test_a_new_section_is_appended(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[history]\nhistory_days = 5\n", encoding="utf-8")
    set_config_value(path, "refine", "backend", "ollama")
    assert read(path) == {"history": {"history_days": 5}, "refine": {"backend": "ollama"}}


def test_the_same_key_in_another_section_is_left_alone(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[stt]\nbackend = \"whisper\"\n", encoding="utf-8")
    set_config_value(path, "refine", "backend", "ollama")
    assert read(path) == {"stt": {"backend": "whisper"}, "refine": {"backend": "ollama"}}


def test_a_bool_is_written_as_a_toml_bool_and_flips_in_place(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[audio]\nmax_seconds = 60.0\n", encoding="utf-8")
    set_config_value(path, "audio", "sound_effects", False)
    assert read(path) == {"audio": {"max_seconds": 60.0, "sound_effects": False}}
    assert config.load_config(path).audio.sound_effects is False
    set_config_value(path, "audio", "sound_effects", True)
    assert read(path) == {"audio": {"max_seconds": 60.0, "sound_effects": True}}


def test_the_smart_size_is_one_figure_from_the_pinned_file():
    from sayso.app.download import format_bytes
    from sayso.refine import smart_model
    assert settings.smart_size() == format_bytes(smart_model.SIZE) == "397 MB"


def test_the_written_file_loads_as_a_real_config(tmp_path):
    path = tmp_path / "config.toml"
    set_config_value(path, "refine", "backend", "ollama")
    assert config.load_config(path).refine.backend == "ollama"


def test_tiers_map_to_backends():
    assert tier_of("basic") == TIER_BASIC and tier_of("ollama") == TIER_POWER
    assert tier_of("smart") == TIER_SMART
    assert tier_of("none") is None
    assert tier_of("openai") == TIER_POWER      # an OpenAI-compatible server is Power too


def test_smart_offers_a_download_when_absent_and_nothing_is_checked_for_off():
    choices = {c.tier: c for c in tier_choices("basic", smart_present=False)}
    assert choices[TIER_SMART].title == "Smart (397 MB Download)…"
    assert choices[TIER_POWER].title == "Custom Server…"
    assert choices[TIER_BASIC].checked and not choices[TIER_POWER].checked
    assert not any(c.checked for c in tier_choices("none", smart_present=True))
    assert {c.tier: c.title for c in tier_choices("basic", True)}[TIER_SMART] == "Smart"


def test_the_smart_stub_is_absent_and_says_so():
    hook, said = StubSmartHook(), []
    assert hook.present() is False and hook.view() is None
    hook.select(lambda: said.append("ready"), said.append)
    assert len(said) == 1 and "not available" in said[0]


def test_guide_marker_round_trip():
    assert not settings.guide_seen()
    settings.mark_guide_seen()
    assert settings.guide_seen()
    assert settings.guide_marker().parent.name == "Sayso" or "sayso" in str(settings.guide_marker())
