"""Where the app keeps things, changing one setting in config.toml, the clean-up tier switch, and
the Smart stub."""
import ast
import errno
import os
import stat
import tomllib
from pathlib import Path

import pytest

from sayso import cli, config
from sayso.app import errors, settings
from sayso.app.engine import prepare_config
from sayso.app.settings import (TIER_BASIC, TIER_POWER, TIER_SMART, StubSmartHook, set_config_value,
                                tier_choices, tier_of)


def read(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def test_a_missing_file_is_created_with_the_section(tmp_path):
    path = tmp_path / "sub" / "config.toml"
    set_config_value(path, "refine", "backend", "smart")
    assert read(path) == {"refine": {"backend": "smart"}}


def test_an_existing_key_is_replaced_in_place_and_comments_survive(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("# mine\n[history]\nhistory_days = 90\n\n[refine]\n# tier\nbackend = \"basic\"  \n"
                    "fallback = \"raw\"\n", encoding="utf-8")
    set_config_value(path, "refine", "backend", "smart")
    text = path.read_text(encoding="utf-8")
    assert "# mine" in text and "# tier" in text
    assert read(path) == {"history": {"history_days": 90},
                          "refine": {"backend": "smart", "fallback": "raw"}}


def test_a_new_key_lands_inside_its_section_not_the_next_one(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[refine]\nfallback = \"raw\"\n\n[history]\nhistory_days = 5\n", encoding="utf-8")
    set_config_value(path, "refine", "backend", "basic")
    assert read(path) == {"refine": {"fallback": "raw", "backend": "basic"},
                          "history": {"history_days": 5}}


def test_a_new_section_is_appended(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[history]\nhistory_days = 5\n", encoding="utf-8")
    set_config_value(path, "refine", "backend", "smart")
    assert read(path) == {"history": {"history_days": 5}, "refine": {"backend": "smart"}}


def test_the_same_key_in_another_section_is_left_alone(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[stt]\nbackend = \"whisper\"\n", encoding="utf-8")
    set_config_value(path, "refine", "backend", "smart")
    assert read(path) == {"stt": {"backend": "whisper"}, "refine": {"backend": "smart"}}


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
    set_config_value(path, "refine", "backend", "smart")
    assert config.load_config(path).refine.backend == "smart"


# ---- a file typed by hand -------------------------------------------------------------------------

# Every setting the window and the menu write, with a value that is not its default.
WRITTEN = [("hotkey", "chord", "<fn>"), ("hotkey", "mode", "hold"), ("hotkey", "use_original", ""),
           ("stt", "backend", "remote"), ("stt", "remote_url", "https://speech.kavyalabs.example"),
           ("stt", "transcribe_while_talking", True),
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


def test_written_is_every_setting_the_window_and_the_menu_write():
    """A new switch must be tried in every form too, so its setting cannot be missing up there."""
    named, unnamed = set(), []
    for path in Path(settings.__file__).parent.rglob("*.py"):
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(call, ast.Call) and ast.unparse(call.func).endswith(
                    ("set_config_value", "self._write")):
                section, key = call.args[-3:-1]
                if isinstance(section, ast.Constant) and isinstance(key, ast.Constant):
                    named.add((section.value, key.value))
                else:
                    unnamed.append(f"{ast.unparse(section)}.{ast.unparse(key)}")
    assert unnamed == ["section.key"]   # the window's own `_write`, whose callers are counted here
    assert named == {(section, key) for section, key, _ in WRITTEN}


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
    """docs/settings.md names settings as `history.enabled`. Typed like that, a click added a second [history]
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
    end = quotes.strip()
    old = "light, or # { not }" + (' \\"' if '"' in quotes else "")
    rest = f"  # {end}mine{end}\nrefine.model = {quotes}qwen{end}\n"
    text = f"refine.strength = {quotes}{old}{end}{rest}"
    _, after = change(tmp_path / "config.toml", text, "\n", "refine", "strength", "off")
    assert "\n".join(after) == f'refine.strength = "off"{rest}'


@pytest.mark.parametrize("text", [
    "history = {}\n", "history = { }", 'history = { path = "/{a}" }  # {b}\n', "[history]", "\n\n",
    "history.recordings_days = 3", "[audio]\nsound_effects = false",
    # A string can end with one or two of its own quotes. More quotes come after it.
    *(f"history = {{path = {q}/Meera {end}{q}}}\nrefine.model = {q[0]}qwen{q[0]}\n"
      for q in ('"""', "'''") for end in (q[0], q[:2])),
    "# one line\u2028and more\x85\n[history]\n",
    'history.recordings_days = 3\nstt.initial_prompt = """\nhistory.x = 1\n"""\n',
    'refine.basic_fillers_extra = [\n  "haan",\n]\nhistory.recordings_days = 3  # days\n[audio]\n',
    'stt.initial_prompt = """\nhistory = {\n"""\n'])
def test_odd_but_good_files_take_a_new_setting(tmp_path, text):
    change(tmp_path / "config.toml", text, "\n", "history", "enabled", False)


@pytest.mark.parametrize("text, want", [
    ("history = { enabled = true, recordings_days = 3 }  # mine\n",
     "history = { enabled = false, recordings_days = 3 }  # mine\n"),
    ("history={recordings_days=3,enabled=true}\n", "history={recordings_days=3,enabled=false}\n"),
    ("  history={recordings_days=3 }\n", "  history={recordings_days=3, enabled = false }\n"),
    ("  [history]\n  enabled = true# mine\n", "  [history]\n  enabled = false# mine\n"),
    ("  [history]\n  recordings_days = 3\n\n  [audio]\n  max_seconds = 60.0\n",
     "  [history]\n  recordings_days = 3\nenabled = false\n\n  [audio]\n  max_seconds = 60.0\n"),
    ("  history.recordings_days = 3\n  audio.max_seconds = 60.0\n",
     "  history.recordings_days = 3\nhistory.enabled = false\n  audio.max_seconds = 60.0\n")])
def test_two_settings_in_one_table_and_indented_lines(tmp_path, text, want):
    _, after = change(tmp_path / "config.toml", text, "\n", "history", "enabled", False)
    assert "\n".join(after) == want


@pytest.mark.parametrize("nl", ["\n", "\r\n"], ids=["mac", "windows"])
@pytest.mark.parametrize("text, want", [
    # The comment stays with the setting it is about.
    ('# My own filler words\n# and a few more\nrefine.basic_fillers_extra = [\n  "haan",\n]\n',
     'refine.strength = "off"\n# My own filler words\n# and a few more\n'
     'refine.basic_fillers_extra = [\n  "haan",\n]\n'),
    ('stt.initial_prompt = """\nMeera\n# Iyer"""\nrefine.basic_fillers_extra = [\n  "haan",\n]\n',
     'stt.initial_prompt = """\nMeera\n# Iyer"""\nrefine.strength = "off"\n'
     'refine.basic_fillers_extra = [\n  "haan",\n]\n'),
    # A section in { } can go on over several lines too, in a list.
    ('refine = { fallback = "raw", basic_fillers_extra = [\n  "haan",\n] }  # mine\n',
     'refine = { fallback = "raw", basic_fillers_extra = [\n  "haan",\n], strength = "off" }'
     '  # mine\n'),
    ('refine = {basic_fillers_extra = [\n  "}",  # } or "haan\n]}\n',
     'refine = {basic_fillers_extra = [\n  "}",  # } or "haan\n], strength = "off" }\n'),
    ('refine = { apps = { "com.apple.Notes" = "formal" }, fallback = "raw" }\n',
     'refine = { apps = { "com.apple.Notes" = "formal" }, fallback = "raw", strength = "off" }\n')])
def test_a_setting_is_added_beside_one_that_goes_on_over_several_lines(tmp_path, text, want, nl):
    _, after = change(tmp_path / "config.toml", text, nl, "refine", "strength", "off")
    assert "\n".join(after) == want


def test_a_comment_right_after_the_value_stays(tmp_path):
    _, after = change(tmp_path / "config.toml", "[history]\nenabled = false#work\n", "\n",
                      "history", "enabled", True)
    assert after == ["[history]", "enabled = true#work", ""]


@pytest.mark.parametrize("text, want", [
    # The comment under the last setting can be about it, or about the section that comes next.
    ("[history]\nhistory_days = 30\nrecordings_days = 3\n# or 7 in March\n[audio]\n",
     "[history]\nhistory_days = 30\nenabled = false\nrecordings_days = 3\n# or 7 in March\n"
     "[audio]\n"),
    ("[history]\n# For the invoices\nrecordings_days = 3\n  # or 7 in March\n\n[audio]\n",
     "[history]\nenabled = false\n# For the invoices\nrecordings_days = 3\n  # or 7 in March\n\n"
     "[audio]\n"),
    ("history.history_days = 30\nhistory.recordings_days = 3\n# or 7 in March\n",
     "history.history_days = 30\nhistory.enabled = false\nhistory.recordings_days = 3\n"
     "# or 7 in March\n"),
    ("  # For the invoices\nhistory.history_days = 30\n# and\nhistory.recordings_days = 3\n# or 7\n",
     "history.enabled = false\n  # For the invoices\nhistory.history_days = 30\n# and\n"
     "history.recordings_days = 3\n# or 7\n")])
def test_a_new_setting_does_not_come_between_a_setting_and_its_comments(tmp_path, text, want):
    _, after = change(tmp_path / "config.toml", text, "\n", "history", "enabled", False)
    assert "\n".join(after) == want


@pytest.mark.parametrize("text, want", [
    (b"[audio]\r\nmax_seconds = 60.0\r\n[history]\nrecordings_days = 3\n",
     b"[audio]\r\nmax_seconds = 60.0\r\n[history]\nrecordings_days = 3\nenabled = false\n"),
    (b"history.recordings_days = 3\n[audio]\r\nmax_seconds = 60.0\r\n",
     b"history.recordings_days = 3\nhistory.enabled = false\n[audio]\r\nmax_seconds = 60.0\r\n")])
def test_every_line_keeps_its_own_ending_in_a_file_that_mixes_them(tmp_path, text, want):
    path = tmp_path / "config.toml"
    path.write_bytes(text)
    set_config_value(path, "history", "enabled", False)
    assert path.read_bytes() == want


@pytest.mark.parametrize("text", [b"[history]\renabled = true\r[audio]\rmax_seconds = 60.0\r",
                                  b"[history]\r\r\nenabled = true\r\r\n"])
def test_the_line_endings_of_an_old_mac_do_not_stop_a_change(tmp_path, text):
    """Sayso reads such a file, so a click must be able to change it."""
    path = tmp_path / "config.toml"
    path.write_bytes(text)
    before = config.load_config(path)
    assert before.history.enabled
    set_config_value(path, "history", "enabled", False)
    after = config.load_config(path)
    assert not after.history.enabled and after.audio == before.audio


def test_a_file_that_others_cannot_read_stays_that_way(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[audio]\nmax_seconds = 60.0\n", encoding="utf-8")
    path.chmod(0o600)
    set_config_value(path, "history", "enabled", False)
    assert path.stat().st_mode & 0o777 == 0o600


def test_a_new_text_left_from_an_earlier_try_does_not_stop_a_change(tmp_path):
    path, left = tmp_path / "own.toml", tmp_path / "own.toml.tmp"
    left.write_text("[history]\nena", encoding="utf-8")
    left.chmod(0o400)
    set_config_value(path, "history", "enabled", False)
    assert read(path) == {"history": {"enabled": False}} and os.listdir(tmp_path) == ["own.toml"]


# ---- the first choice on a new Mac ---------------------------------------------------------------

CHOICES = pytest.mark.parametrize("choice", [("refine", "hindi_script", "roman"),
                                             ("audio", "sound_effects", False),
                                             ("history", "enabled", False)], ids=lambda c: c[1])


@CHOICES
def test_a_choice_that_makes_the_settings_file_keeps_the_starter_settings(choice):
    """The first launch writes the starter settings. When it could not (a full disk, say), the first
    choice made a file with nothing else in it, and the history was kept forever."""
    path = config.DEFAULT_CONFIG_PATH
    section, key, value = choice
    set_config_value(path, *choice)
    starter = tomllib.loads(config.SEED_CONFIG)
    assert read(path) == {**starter, section: {**starter.get(section, {}), key: value}}
    cfg = config.load_config(path)
    assert (cfg.history.history_days, cfg.history.recordings_days) == (90, 3)
    assert mode(path) == 0o600


@pytest.mark.parametrize("there", ["the history", "its folder", "a disk that is not connected"])
def test_a_choice_brings_no_starter_settings_to_somebody_who_used_sayso_before(there):
    """They had no settings file, so their history is kept forever. That is not changed behind
    their back: it would delete what is older than 90 days."""
    history = config.HistoryCfg().path
    if there == "a disk that is not connected":
        history.parent.parent.mkdir(parents=True)
        history.parent.symlink_to("/Volumes/not connected/sayso")
    else:
        history.parent.mkdir(parents=True)
    if there == "the history":
        history.write_text("", encoding="utf-8")
    set_config_value(config.DEFAULT_CONFIG_PATH, "audio", "sound_effects", False)
    assert read(config.DEFAULT_CONFIG_PATH) == {"audio": {"sound_effects": False}}


@pytest.mark.parametrize("why, said", [(errno.ENOSPC, errors.SettingsDiskFull),
                                       (errno.EACCES, errors.SettingsNotWritten)])
def test_a_choice_is_not_saved_without_the_starter_settings(monkeypatch, why, said):
    """Another program can make room between the two. The file then held nothing but the choice, and
    the history was kept forever."""
    def full(path):
        raise OSError(why, os.strerror(why))

    monkeypatch.setattr(config, "seed_if_new", full)
    with pytest.raises(said):
        set_config_value(config.DEFAULT_CONFIG_PATH, "audio", "sound_effects", False)
    assert not config.DEFAULT_CONFIG_PATH.exists()


def test_a_choice_that_is_only_checked_makes_no_file():
    set_config_value(config.DEFAULT_CONFIG_PATH, "refine", "backend", "smart", only_check=True)
    assert not config.DEFAULT_CONFIG_PATH.exists()


@pytest.mark.parametrize("text", ["[hotkey]\nmode = " + "[" * 5000 + "\n",
                                  "[stt]\nlanguage" + ".a" * 5000 + " = 1\n"],
                         ids=["brackets", "dots"])
def test_a_choice_next_to_brackets_or_dots_without_end_is_about_a_mistake_in_the_file(text):
    """It asked to check whether Sayso may write there."""
    path = config.DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(errors.UnsafeSettingsChange):
        set_config_value(path, "audio", "sound_effects", False)
    assert path.read_text(encoding="utf-8") == text


def test_a_file_that_somebody_emptied_stays_theirs():
    config.DEFAULT_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.DEFAULT_CONFIG_PATH.write_text("", encoding="utf-8")
    set_config_value(config.DEFAULT_CONFIG_PATH, "audio", "sound_effects", False)
    assert read(config.DEFAULT_CONFIG_PATH) == {"audio": {"sound_effects": False}}


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_a_choice_on_a_new_mac_that_cannot_be_saved_says_so_and_leaves_nothing(monkeypatch, tmp_path):
    path = tmp_path / "shut" / "config.toml"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", path)
    path.parent.mkdir()
    path.parent.chmod(0o500)
    try:
        with pytest.raises(errors.SettingsNotWritten):
            set_config_value(path, "audio", "sound_effects", False)
    finally:
        path.parent.chmod(0o700)
    assert os.listdir(path.parent) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize("name", ["config.toml", "sayso/config.toml"], ids=["there", "to be made"])
def test_a_folder_that_cannot_be_written_to_is_the_reason_given(tmp_path, name):
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(errors.SettingsNotWritten):
            set_config_value(tmp_path / name, "history", "enabled", False)
    finally:
        tmp_path.chmod(0o700)
    assert os.listdir(tmp_path) == []


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="only macOS can lock a file")
def test_a_file_that_is_locked_in_finder_can_be_changed_once_it_is_unlocked(tmp_path):
    """It was read-only too, and so was the new text that a refused click left next to it. That one
    stopped every later click."""
    path = tmp_path / "config.toml"
    path.write_text("[history]\nenabled = true\n", encoding="utf-8")
    path.chmod(0o400)
    os.chflags(path, stat.UF_IMMUTABLE)
    try:
        with pytest.raises(errors.SettingsNotWritten):
            set_config_value(path, "history", "enabled", False)
        assert read(path)["history"]["enabled"] and os.listdir(tmp_path) == ["config.toml"]
    finally:
        os.chflags(path, 0)
    set_config_value(path, "history", "enabled", False)
    assert not read(path)["history"]["enabled"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_a_new_text_left_in_a_folder_that_is_read_only_now_is_no_other_reason(tmp_path):
    left = tmp_path / "config.toml.tmp"
    left.write_text("[history]\nena", encoding="utf-8")
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(errors.SettingsNotWritten):
            set_config_value(tmp_path / "config.toml", "history", "enabled", False)
    finally:
        tmp_path.chmod(0o700)


@pytest.mark.parametrize("code, kind", [
    (errno.EROFS, errors.SETTINGS_NOT_WRITTEN), (errno.EIO, errors.SETTINGS_NOT_WRITTEN),
    (errno.ENOSPC, errors.SETTINGS_DISK_FULL)], ids=["read-only disk", "broken disk", "full disk"])
def test_a_disk_that_does_not_take_the_new_text_is_the_reason_given(tmp_path, monkeypatch, code, kind):
    path = tmp_path / "config.toml"
    path.write_text("[history]\nenabled = true\n", encoding="utf-8")
    real = settings._write_new

    def write(target, data):
        real(target, data[:5])   # a full disk can take the start of a file
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(settings, "_write_new", write)
    with pytest.raises(errors.SettingsNotWritten) as failed:
        set_config_value(path, "history", "enabled", False)
    assert errors.friendly_error(failed.value).kind == kind
    assert read(path)["history"]["enabled"] and os.listdir(tmp_path) == ["config.toml"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
@pytest.mark.parametrize("what", ["the file", "its folder"])
def test_a_file_that_sayso_may_not_read_is_the_reason_given(tmp_path, what):
    path = tmp_path / "sayso" / "config.toml"
    path.parent.mkdir()
    path.write_text("[history]\nenabled = true\n", encoding="utf-8")
    locked = path if what == "the file" else path.parent
    locked.chmod(0)
    try:
        with pytest.raises(errors.SettingsNotRead) as failed:
            set_config_value(path, "history", "enabled", False)
    finally:
        locked.chmod(0o700)
    assert errors.friendly_error(failed.value).kind == errors.SETTINGS_NOT_READ
    assert read(path)["history"]["enabled"] and os.listdir(path.parent) == ["config.toml"]


# ---- checking a change without making it -----------------------------------------------------------

def folder_state(folder):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ino) for p in folder.iterdir()}


@pytest.mark.parametrize("text", [None, "", "# mine\n[refine]\nbackend = \"basic\"\n"])
def test_a_check_changes_nothing(tmp_path, text):
    path = tmp_path / "config.toml"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    before = folder_state(tmp_path)
    set_config_value(path, "refine", "backend", "smart", only_check=True)
    assert folder_state(tmp_path) == before


def test_a_check_finds_a_mistake_in_the_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[refine\n", encoding="utf-8")
    with pytest.raises(errors.UnsafeSettingsChange):
        set_config_value(path, "refine", "backend", "smart", only_check=True)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_a_check_finds_a_folder_that_cannot_be_written_to(tmp_path):
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(errors.SettingsNotWritten):
            set_config_value(tmp_path / "config.toml", "refine", "backend", "smart", only_check=True)
    finally:
        tmp_path.chmod(0o700)


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="only macOS can lock a file")
def test_a_check_finds_a_file_that_is_locked_in_finder(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[refine]\nbackend = \"basic\"\n", encoding="utf-8")
    os.chflags(path, stat.UF_IMMUTABLE)
    try:
        with pytest.raises(errors.SettingsNotWritten):
            set_config_value(path, "refine", "backend", "smart", only_check=True)
        assert os.listdir(tmp_path) == ["config.toml"]
    finally:
        os.chflags(path, 0)


# ---- who can read the file -------------------------------------------------------------------------

@pytest.fixture
def usual_umask():
    """What macOS gives every account: a new file can be read by everyone."""
    before = os.umask(0o022)
    yield
    os.umask(before)


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def start_the_app(*_):
    prepare_config()


def start_in_the_terminal(monkeypatch):
    """`sayso run`, up to the point where it has read its settings."""
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 0.0)
    assert cli.main(["run"]) == 2


STARTS = pytest.mark.parametrize("start", [start_the_app, start_in_the_terminal],
                                 ids=["the app", "sayso run"])


@pytest.mark.parametrize("make_one", [
    config.seed_config, lambda path: set_config_value(path, "history", "enabled", False)],
    ids=["the starter file", "a choice"])
def test_a_new_settings_file_can_be_read_by_its_owner_only(tmp_path, usual_umask, make_one):
    path = tmp_path / "new" / "config.toml"
    make_one(path)
    assert mode(path) == 0o600


@STARTS
def test_the_settings_file_of_a_first_start_can_be_read_by_its_owner_only(
        monkeypatch, usual_umask, start):
    start(monkeypatch)
    assert mode(config.DEFAULT_CONFIG_PATH) == 0o600


@STARTS
@pytest.mark.parametrize("chosen, after", [
    (0o644, 0o600), (0o640, 0o640), (0o664, 0o664), (0o604, 0o604), (0o400, 0o400)])
def test_a_start_makes_the_file_of_an_earlier_version_private_and_no_other(
        monkeypatch, usual_umask, start, chosen, after):
    path = config.DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[history]\nenabled = true\n", encoding="utf-8")
    path.chmod(chosen)
    before = path.stat().st_mtime_ns
    start(monkeypatch)
    assert mode(path) == after and path.stat().st_mtime_ns == before
    set_config_value(path, "history", "enabled", False)
    assert mode(path) == after


def test_a_file_with_a_mistake_becomes_private_too(usual_umask):
    path = config.DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[history\n", encoding="utf-8")
    with pytest.raises(errors.ConfigError):
        prepare_config()
    assert mode(path) == 0o600


@STARTS
def test_a_settings_file_behind_a_link_keeps_its_mode(tmp_path, monkeypatch, usual_umask, start):
    own, path = tmp_path / "dotfiles" / "sayso.toml", config.DEFAULT_CONFIG_PATH
    own.parent.mkdir()
    own.write_text("[history]\nenabled = true\n", encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(own)
    start(monkeypatch)
    set_config_value(path, "history", "enabled", False)
    assert mode(own) == 0o644 and path.is_symlink() and not read(own)["history"]["enabled"]


def test_a_settings_file_named_with_config_keeps_its_mode(tmp_path, usual_umask):
    own = tmp_path / "mine.toml"
    own.write_text("[history]\nenabled = true\n", encoding="utf-8")
    prepare_config(own)
    assert mode(own) == 0o644


def test_a_settings_file_that_is_a_link_stays_a_link(tmp_path):
    real, link = tmp_path / "dotfiles" / "sayso.toml", tmp_path / "sayso" / "config.toml"
    real.parent.mkdir()
    link.parent.mkdir()
    real.write_text("[audio]\nmax_seconds = 60.0\n", encoding="utf-8")
    link.symlink_to(real)
    set_config_value(link, "history", "enabled", False)
    assert link.is_symlink() and not real.is_symlink()
    assert read(real) == {"audio": {"max_seconds": 60.0}, "history": {"enabled": False}}
    assert os.listdir(link.parent) == ["config.toml"] and os.listdir(real.parent) == ["sayso.toml"]


@pytest.mark.parametrize("where", ["the file", "its folder", "a folder further up", "to itself"])
def test_a_link_that_leads_nowhere_is_not_a_mac_without_settings(tmp_path, monkeypatch, where):
    """The file behind it can say that nothing is to be kept. Sayso went on with its own settings
    then, and kept every dictation. A choice in Settings made a new file at the far end."""
    path = tmp_path / "home" / ".config" / "sayso" / "config.toml"
    link = {"its folder": path.parent, "a folder further up": path.parent.parent}.get(where, path)
    link.parent.mkdir(parents=True)
    link.symlink_to(link if where == "to itself" else tmp_path / "disk" / "gone")
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", path)
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    with pytest.raises(OSError):          # also where Sayso ran before and writes no first settings
        config.load_config(path)
    with pytest.raises(errors.SettingsUnreadable):
        prepare_config()
    for only_check in (False, True):      # also before a download that would end in this choice
        with pytest.raises(errors.SettingsNotRead):
            set_config_value(path, "history", "enabled", True, only_check=only_check)
    said = errors.friendly_error(errors.SettingsUnreadable("x"))
    assert said.title == "Sayso cannot open your settings file"
    assert "If you keep config.toml in another place, check that it is still there" in said.help
    # Who gives up on it and deletes the link would keep the text for good.
    # Settings takes no choice before Try Again has worked, so that comes first.
    assert said.help.endswith(" Then choose Try Again. If you delete config.toml, choose again in "
                              "Settings how long Sayso keeps your history.")
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before and link.is_symlink()
    link.unlink()
    assert prepare_config().history.enabled      # no link and no file: a Mac without settings


def test_a_linked_folder_without_a_settings_file_is_a_mac_without_settings(tmp_path, monkeypatch):
    """Somebody who keeps ~/.config with their dotfiles starts Sayso for the first time."""
    path = tmp_path / "home" / ".config" / "sayso" / "config.toml"
    (tmp_path / "dotfiles").mkdir()
    path.parents[2].mkdir()
    path.parents[1].symlink_to(tmp_path / "dotfiles")
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", path)
    assert prepare_config().history.enabled and path.is_file()


@pytest.mark.parametrize("text", [
    '[stt]\ninitial_prompt = """\n[audio]\n"""\n',      # one of its lines looks like a section,
    '[stt]\ninitial_prompt = """\nMeera\n# Iyer"""\n',   # or like a comment,
    'stt.initial_prompt = """\nstt.backend\n"""\n'])     # or it is all there is of the section
def test_a_new_setting_does_not_go_into_a_multi_line_string(tmp_path, text):
    before, after = change(tmp_path / "config.toml", text, "\n", "stt", "backend", "remote")
    new, = [line for line in after if line not in before]
    assert new.endswith('backend = "remote"') and after.index(new) <= 1


@pytest.mark.parametrize("text, name", [
    ("history.enabled = true\nhistory.recordings_days = 3  # days\n", "history.history_days"),
    ("[history]\nenabled = true\nrecordings_days = 3  # days\n", "history_days")])
def test_a_new_setting_comes_after_the_others_of_its_section(tmp_path, text, name):
    _, after = change(tmp_path / "config.toml", text + "\n[audio]\n", "\n",
                      "history", "history_days", 30)
    assert "\n".join(after) == f"{text}{name} = 30\n\n[audio]\n"


def test_a_new_setting_does_not_come_between_a_comment_and_its_section(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[history]\nrecordings_days = 3\n\n# It is in the way\n# when I share\n"
                    '[recording_bar]\nshow = "off"\n', encoding="utf-8")
    set_config_value(path, "history", "enabled", False)
    assert path.read_text(encoding="utf-8") == (
        "[history]\nrecordings_days = 3\nenabled = false\n\n# It is in the way\n# when I share\n"
        '[recording_bar]\nshow = "off"\n')


@pytest.mark.parametrize("nl", ["\n", "\r\n"], ids=["mac", "windows"])
@pytest.mark.parametrize("end", ["", "\n", "\n\n"])
def test_a_new_section_comes_after_one_blank_line(tmp_path, end, nl):
    _, after = change(tmp_path / "config.toml", "[audio]\nmax_seconds = 60.0" + end, nl,
                      "history", "enabled", False)
    assert "\n".join(after) == "[audio]\nmax_seconds = 60.0\n\n[history]\nenabled = false\n"


def test_a_setting_that_sayso_does_not_know_does_not_stop_a_change(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[history]\nenabled = true\nsince = 2026-12-01\n", encoding="utf-8")
    set_config_value(path, "history", "enabled", False)
    assert path.read_text(encoding="utf-8") == "[history]\nenabled = false\nsince = 2026-12-01\n"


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
    assert tier_of("basic") == TIER_BASIC
    assert tier_of("smart") == TIER_SMART
    assert tier_of("none") is None
    assert tier_of("openai") == TIER_POWER


def test_smart_offers_a_download_when_absent_and_nothing_is_checked_for_off():
    choices = {c.tier: c for c in tier_choices("basic", smart_present=False)}
    assert choices[TIER_SMART].title == "Polished (397 MB Download)…"
    assert choices[TIER_BASIC].checked and list(choices) == [TIER_BASIC, TIER_SMART]
    for backend in ("none", "openai"):
        assert not any(c.checked for c in tier_choices(backend, smart_present=True))
    assert {c.tier: c.title for c in tier_choices("basic", True)}[TIER_SMART] == "Polished"
    assert [c.title for c in tier_choices("openai", True)] == ["Light", "Polished on This Mac"]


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


def test_a_folder_sayso_may_not_open_neither_stops_the_app_nor_keeps_the_guide_open(
        locked_folder, monkeypatch):
    """The start asks for the marker, and so does the red button of the guide."""
    monkeypatch.setattr(settings, "app_support_dir", lambda: locked_folder / "Sayso")
    assert settings.guide_seen() is False
    settings.mark_guide_seen()
    assert settings.guide_seen() is False
