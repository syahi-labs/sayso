"""Where the app keeps things, changing one setting in config.toml, the clean-up tier switch, and
the Smart stub."""
import os
import tomllib

import pytest

from sayso import config
from sayso.app import errors, settings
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


# ---- a file typed by hand -------------------------------------------------------------------------

# Every setting the window and the menu write, with a value that is not its default.
WRITTEN = [("hotkey", "chord", "<fn>"), ("hotkey", "mode", "hold"), ("hotkey", "use_original", ""),
           ("stt", "backend", "remote"), ("stt", "remote_url", "https://speech.kavyalabs.example"),
           ("refine", "backend", "smart"), ("refine", "strength", "off"),
           ("refine", "hindi_script", "roman"), ("audio", "sound_effects", False),
           ("recording_bar", "show", "off"), ("recording_bar", "position", "left"),
           ("history", "enabled", False), ("history", "history_days", 30)]
# Another setting of each of those sections, for a file that does not have the written one yet.
ANOTHER = {"hotkey": "double_tap_ms = 400", "stt": 'language = "auto"', "refine": 'fallback = "raw"',
           "audio": "max_seconds = 60.0", "recording_bar": "hide_from_screen_sharing = true",
           "history": "recordings_days = 3"}
# The ways TOML lets a person type a setting: s is the section, k the setting, v its value.
FORMS = {"under its section": "[{s}]\n{k} = {v}  # mine\n",
         "under a section in quotes": '[ "{s}" ]  # mine\n{k} = {v}\n',
         "with its name in quotes": "[{s}]\n'{k}' = {v}\n",
         "section.key": "{s}.{k} = {v}  # mine\n",
         "section . key": "{s} . {k} = {v}\n",
         "section.key in quotes": "\"{s}\".'{k}' = {v}\n",
         "inline": "{s} = {{ {k} = {v} }}  # mine, {{ }}\n"}


def typed(form, section, line):
    """A settings file with `line` ("key = value") of `section` typed in `form`, among settings that
    must not change. One is a multi-line string whose lines look like the section and the line."""
    key, _, value = line.partition(" = ")
    longer = "refine.model" if section == "stt" else "stt.initial_prompt"
    return (f'# Meera Iyer\'s settings\n{longer} = """\n[{section}]\n{section}.{line}\n{line}\n"""\n'
            f"safety.min_free_ram_gb = 1.5\n{FORMS[form].format(s=section, k=key, v=value)}"
            "\n# Paste\n[inject]\npaste_delay_ms = 900   # a slow app\n")


def change(path, text, nl, section, key, value):
    """Set one setting in `text` with line endings `nl`. Checks that the file still loads and that
    only this setting is different; returns the lines before and after."""
    path.write_bytes(text.replace("\n", nl).encode("utf-8"))
    wanted = read(path)
    wanted.setdefault(section, {})[key] = value
    set_config_value(path, section, key, value)
    assert read(path) == wanted
    assert getattr(getattr(config.load_config(path), section), key) == value
    after = path.read_bytes().decode("utf-8")
    assert after.count("\n") == after.count(nl)   # the line endings are still the person's own
    return text.split("\n"), after.replace(nl, "\n").split("\n")


@pytest.mark.parametrize("nl", ["\n", "\r\n"], ids=["mac", "windows"])
@pytest.mark.parametrize("form", FORMS)
def test_a_click_changes_one_value_in_the_form_it_was_typed_in(tmp_path, form, nl):
    """README names settings as `history.enabled`. Typed like that, a click added a second [history]
    and the file could not be read at the next start."""
    for section, key, value in WRITTEN:
        old = getattr(getattr(config.Config(), section), key)
        old = str(old).lower() if isinstance(old, (bool, int)) else f'"{old}"'
        before, after = change(tmp_path / "config.toml", typed(form, section, f"{key} = {old}"), nl,
                               section, key, value)
        (line, new), = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
        head, _, tail = line.rpartition(old)
        assert new.startswith(head) and new.endswith(tail), (section, key)   # comment and all


@pytest.mark.parametrize("nl", ["\n", "\r\n"], ids=["mac", "windows"])
@pytest.mark.parametrize("form", FORMS)
def test_a_missing_setting_is_added_in_the_form_of_its_section(tmp_path, form, nl):
    for section, key, value in WRITTEN:
        before, after = change(tmp_path / "config.toml", typed(form, section, ANOTHER[section]), nl,
                               section, key, value)
        new = [line for line in after if line not in before]
        assert len(new) == 1 and key in new[0], (section, key)
        assert len(after) == len(before) + (form != "inline")
        assert new[0].startswith(f"{section}.") == form.startswith("section")


@pytest.mark.parametrize("quotes", ['"', "'", '"""', "'''", '"""\n'])
def test_a_string_is_replaced_whole_whatever_its_quotes(tmp_path, quotes):
    old = f"{quotes}light, or # {{ not }}{quotes.strip()}"
    _, after = change(tmp_path / "config.toml", f"refine.strength = {old}  # mine\n", "\n",
                      "refine", "strength", "off")
    assert after == ['refine.strength = "off"  # mine', ""]


@pytest.mark.parametrize("text", [
    "history = {}\n", "history = { }", 'history = { path = "/{a}" }  # {b}\n', "[history]", "\n\n",
    "history.recordings_days = 3", "[audio]\nsound_effects = false",
    "# one line\u2028and more\x85\n[history]\n",
    'history.recordings_days = 3\nstt.initial_prompt = """\nhistory.x = 1\n"""\n',
    'refine.basic_fillers_extra = [\n  "haan",\n]\nhistory.recordings_days = 3  # days\n[audio]\n'])
def test_odd_but_good_files_take_a_new_setting(tmp_path, text):
    change(tmp_path / "config.toml", text, "\n", "history", "enabled", False)


@pytest.mark.parametrize("text", [
    '[stt]\ninitial_prompt = """\n[audio]\n"""\n',      # one of its lines looks like a section,
    '[stt]\ninitial_prompt = """\nMeera\n# Iyer"""\n',   # or like a comment,
    'stt.initial_prompt = """\nstt.backend\n"""\n'])     # or it is all there is of the section
def test_a_new_setting_does_not_go_into_a_multi_line_string(tmp_path, text):
    before, after = change(tmp_path / "config.toml", text, "\n", "stt", "backend", "remote")
    new, = [line for line in after if line not in before]
    assert new.endswith('backend = "remote"') and after.index(new) <= 1


def test_a_new_setting_comes_after_the_others_of_its_section(tmp_path):
    _, after = change(tmp_path / "config.toml",
                      "history.enabled = true\nhistory.recordings_days = 3  # days\n\n[audio]\n", "\n",
                      "history", "history_days", 30)
    assert after == ["history.enabled = true", "history.recordings_days = 3  # days",
                     "history.history_days = 30", "", "[audio]", ""]


def test_a_new_setting_does_not_come_between_a_comment_and_its_section(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[history]\nrecordings_days = 3\n\n# It is in the way\n# when I share\n"
                    '[recording_bar]\nshow = "off"\n', encoding="utf-8")
    set_config_value(path, "history", "enabled", False)
    assert path.read_text(encoding="utf-8") == (
        "[history]\nrecordings_days = 3\nenabled = false\n\n# It is in the way\n# when I share\n"
        '[recording_bar]\nshow = "off"\n')


@pytest.mark.parametrize("end", ["", "\n", "\n\n"])
def test_a_new_section_comes_after_one_blank_line(tmp_path, end):
    path = tmp_path / "config.toml"
    path.write_text("[audio]\nmax_seconds = 60.0" + end, encoding="utf-8")
    set_config_value(path, "history", "enabled", False)
    assert path.read_text(encoding="utf-8") == \
        "[audio]\nmax_seconds = 60.0\n\n[history]\nenabled = false\n"


def test_a_value_that_starts_inside_a_string_does_not_hide_the_real_one(tmp_path):
    change(tmp_path / "config.toml", 'stt.initial_prompt = """\nenabled = """\nhistory.enabled = true\n'
           'refine.model = """\nqwen"""\n', "\n", "history", "enabled", False)


def test_a_setting_that_is_already_so_leaves_the_file_alone(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("history = {enabled=false}", encoding="utf-8")
    before = path.stat().st_ino
    set_config_value(path, "history", "enabled", False)
    assert path.read_text(encoding="utf-8") == "history = {enabled=false}"
    assert path.stat().st_ino == before   # not even written again


UNSAFE = {"a mistake": b"[history\nenabled = true\n",
          "a section declared twice": b"history.history_days = 3\n[history]\nenabled = true\n",
          "a value for a section": b"history = 3\n",
          "a list of sections": b"[[history]]\nenabled = true\n",
          "a section for a value": b"history.enabled.now = true\n",
          "not UTF-8": b"[history]\nenabled = true  # caf\xe9\n"}


@pytest.mark.parametrize("name", UNSAFE)
def test_a_file_it_cannot_change_safely_is_left_as_it_is(tmp_path, name):
    path = tmp_path / "config.toml"
    path.write_bytes(UNSAFE[name])
    with pytest.raises(errors.UnsafeSettingsChange):
        set_config_value(path, "history", "enabled", False)
    assert path.read_bytes() == UNSAFE[name] and os.listdir(tmp_path) == ["config.toml"]


@pytest.mark.parametrize("new", [
    "[history]\nenabled = false\n[history]\n",                          # cannot be read
    "[history]\nenabled = false\n[audio]\nmax_seconds = 61.0\n",       # something else changed
    "[history]\nenabled = false\n",                                     # something else is gone
    "[history]\nenabled = 0\n[audio]\nmax_seconds = 60.0\n",           # 0 is not false
    "[history]\nenabled = true\n[audio]\nmax_seconds = 60.0\n"])       # not what was chosen
def test_a_new_text_is_read_back_before_it_replaces_the_file(tmp_path, monkeypatch, new):
    path = tmp_path / "config.toml"
    path.write_text("[history]\nenabled = true\n[audio]\nmax_seconds = 60.0\n", encoding="utf-8")
    before = path.read_bytes()
    monkeypatch.setattr(settings, "_edits", lambda *a: iter([new]))
    with pytest.raises(errors.UnsafeSettingsChange):
        set_config_value(path, "history", "enabled", False)
    assert path.read_bytes() == before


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
