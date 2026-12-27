"""The Styles and Settings pages and the sidebar, as data: what each row shows and when it says a
restart is needed."""
import dataclasses

import pytest

from sayso import config, live
from sayso.app import menu_model as mm
from sayso.app.download import DownloadView
from sayso.app.home import model as m, text as t
from sayso.config import Config
from sayso.stt.chunking import CHUNK_THRESHOLD_S


def cfg_with(**sections):
    base = Config()
    return dataclasses.replace(base, **{name: dataclasses.replace(getattr(base, name), **values)
                                        for name, values in sections.items()})


def rows(cfg, **kw):
    kw.setdefault("running", None)
    kw.setdefault("login_status", mm.LOGIN_OFF)
    kw.setdefault("smart_present", False)
    return {r.id: r for r in m.settings_rows(cfg, **kw)}


def test_the_privacy_line_is_the_exact_local_sentence_until_a_server_is_chosen():
    assert m.privacy_line(Config()) == ("Runs on this Mac. No account needed. Your audio and text "
                                        "stay on this Mac unless you set up a server.")
    server = cfg_with(stt={"backend": "remote", "remote_url": "https://speech.example.com"})
    line = m.privacy_line(server)
    assert "speech.example.com" in line and line != t.PRIVACY_LOCAL


def test_strength_comes_from_the_tier_that_runs_unless_clean_up_is_off():
    def of(**refine):
        return m.strength_of(cfg_with(refine=refine))

    assert of(backend="none") == config.CLEANUP_OFF
    assert of(backend="basic") == config.CLEANUP_LIGHT
    assert of(backend="smart") == of(backend="openai") == config.CLEANUP_POLISHED
    assert of(backend="smart", strength="off") == config.CLEANUP_OFF


def test_privacy_line_covers_the_running_session_and_the_saved_settings():
    server = cfg_with(stt={"backend": "remote", "remote_url": "https://speech.example.com"})
    assert "speech.example.com" in m.privacy_line(Config(), server)   # still running
    assert "speech.example.com" in m.privacy_line(server, Config())   # from the next start
    assert m.privacy_line(Config(), Config()) == t.PRIVACY_LOCAL


def test_off_strength_notes_say_what_happens():
    off = m.styles_page(cfg_with(refine={"strength": "off"}))
    assert off.strength == "off" and off.strength_note == t.STRENGTH_NOTES["off"]


def test_the_light_note_says_what_light_does():
    """Each thing the note names is what the clean-up really does, and it leaves the rest alone."""
    import numpy as np
    from fakes import FakeTranscriber, build

    from sayso.factories import make_refiner

    assert t.STRENGTH_NOTES["light"] == (
        "Removes umm and uh, fixes spacing and punctuation, and starts sentences with a "
        "capital. Never changes your words.")
    cfg = Config()
    assert m.strength_of(cfg) == config.CLEANUP_LIGHT
    for heard, pasted in (
            ("umm we can uh meet", "We can meet."),
            ("we should we should go", "We should we should go."),   # said twice, it stays twice
            ("matlab matlab kal chalein", "Matlab matlab kal chalein."),
            ("yes  , we can meet", "Yes, we can meet."),
            ("take twenty five at five thirty", "Take twenty five at five thirty."),
            ("take 25 at 5 30", "Take 25 at 5 30.")):
        session, parts = build(cfg=cfg, transcriber=FakeTranscriber(text=heard),
                               refiner=make_refiner(cfg))
        session.process_audio(np.zeros(16000, dtype=np.float32), save_audio=False)
        assert parts["injector"].texts == [pasted]


def test_the_hindi_script_row_follows_the_setup_guides_language_display_step(monkeypatch):
    from sayso.app import guide

    assert guide.HINDI_SCRIPT_STEP is True   # on as shipped
    page = m.styles_page(cfg_with(refine={"hindi_script": "roman"}))
    assert page.script_supported and page.script == "roman"
    monkeypatch.setattr(guide, "HINDI_SCRIPT_STEP", False)
    assert m.script_supported(Config()) is False and not m.styles_page(Config()).script_supported


def test_the_styles_page_offers_off_light_polished_with_the_current_one():
    page = m.styles_page(Config())
    assert [c.title for c in page.strengths] == ["Off", "Light", "Polished"]
    assert page.strength == config.CLEANUP_LIGHT and page.strength_note == t.STRENGTH_NOTES["light"]
    assert page.apps == () and page.apps_note == t.BY_APP_NONE


def test_by_app_lists_what_the_engine_has_and_says_where_it_applies():
    cfg = cfg_with(refine={"apps": (("com.tinyspeck.slackmacgap", "clean"),)})
    page = m.styles_page(cfg)
    assert page.apps == (m.AppStyle("com.tinyspeck.slackmacgap", "Default",
                                     "com.tinyspeck.slackmacgap"),)
    named = m.styles_page(cfg, app_name=lambda bundle: "Slack")
    assert named.apps[0].app == "Slack" and named.apps[0].bundle == "com.tinyspeck.slackmacgap"
    assert page.apps_note == t.BY_APP_ONLY_SERVER
    on_server = cfg_with(refine={"apps": (("x", "formal"),), "backend": "openai"})
    assert m.styles_page(on_server).apps_note == ""


def test_a_smart_download_in_progress_shows_on_the_styles_page():
    page = m.styles_page(Config(), smart_progress="Downloading… 40%")
    assert "40%" in page.strength_note


def test_the_shortcut_row_offers_the_three_keys_and_two_modes():
    shortcut = rows(Config())["shortcut"]
    keys, modes = shortcut.popups
    assert [c.id for c in keys.choices] == list(m.KEY_CHORDS) and keys.selected == "fn_or_right_option"
    assert [c.id for c in modes.choices] == ["auto", "hold"] and modes.selected == "auto"
    assert shortcut.note == ""


def test_a_hand_set_chord_or_toggle_mode_is_shown_but_cannot_be_picked():
    shortcut = rows(cfg_with(hotkey={"chord": "<ctrl>+<alt>", "mode": "toggle"}))["shortcut"]
    keys, modes = shortcut.popups
    assert keys.selected == "custom" and not keys.choices[-1].enabled
    assert modes.selected == "toggle" and not modes.choices[-1].enabled


def test_a_setting_read_at_start_says_quit_and_reopen_until_it_runs():
    saved = cfg_with(hotkey={"mode": "hold"}, history={"enabled": False})
    got = rows(saved, running=Config())
    assert got["shortcut"].note == t.RESTART_NOTE
    assert got["history"].note == ""        # history applies at once
    assert got["speech"].note == ""
    assert rows(saved, running=saved)["shortcut"].note == ""


def test_the_speech_note_ignores_a_server_address_while_neither_side_uses_one():
    local_with_url = cfg_with(stt={"backend": "auto", "remote_url": "https://old.example.com"})
    assert rows(local_with_url, running=Config())["speech"].note == ""
    remote = cfg_with(stt={"backend": "remote", "remote_url": "https://a.example.com"})
    moved = cfg_with(stt={"backend": "remote", "remote_url": "https://b.example.com"})
    assert rows(moved, running=remote)["speech"].note == t.RESTART_NOTE
    assert rows(Config(), running=remote)["speech"].note == t.RESTART_NOTE


def test_the_speech_row_names_the_server_when_one_is_set():
    got = rows(cfg_with(stt={"backend": "remote", "remote_url": "https://speech.example.com"}))
    (popup,) = got["speech"].popups
    assert popup.selected == m.SPEECH_SERVER and "speech.example.com" in got["speech"].desc
    (local,) = rows(Config())["speech"].popups
    assert local.selected == m.SPEECH_LOCAL and local.choices[1].title == t.SPEECH_SERVER_ASK


def test_the_smart_row_says_it_is_not_needed_with_a_server_of_ones_own():
    row = rows(cfg_with(refine={"backend": "openai"}))["smart"]
    assert row.buttons == () and row.value == t.SMART_SERVER


def test_the_smart_row_follows_the_download():
    assert rows(Config())["smart"].buttons[0].action == m.A_SMART
    assert rows(Config(), smart_present=True)["smart"].value == t.SMART_DOWNLOADED
    view = DownloadView(state="downloading", fraction=0.25, caption="", can_cancel=True,
                        can_retry=False)
    row = rows(Config(), smart_view=view)["smart"]
    assert row.value == "Downloading… 25%" and row.buttons[0].action == m.A_SMART_CANCEL
    verifying = dataclasses.replace(view, state="verifying")
    assert rows(Config(), smart_view=verifying)["smart"].value == t.SMART_VERIFYING


def test_login_row_notes():
    assert rows(Config(), login_status=mm.LOGIN_ON)["login"].switch.on
    unavailable = rows(Config(), login_status=mm.LOGIN_UNAVAILABLE)["login"]
    assert not unavailable.switch.enabled and unavailable.note == t.LOGIN_UNAVAILABLE
    assert rows(Config(), login_status=mm.LOGIN_NEEDS_APPROVAL)["login"].note == t.LOGIN_NEEDS_APPROVAL


def test_history_row_choices():
    (popup,) = rows(Config())["history"].popups
    assert [c.id for c in popup.choices] == list(m.RETENTION)
    assert m.retention_id(cfg_with(history={"enabled": False})) == "off"
    assert m.retention_id(cfg_with(history={"history_days": 0})) == "forever"
    (odd,) = rows(cfg_with(history={"history_days": 14}))["history"].popups
    assert odd.selected == "14" and not [c for c in odd.choices if c.id == "14"][0].enabled


def test_the_recording_bar_and_sounds_share_a_row():
    row = rows(cfg_with(recording_bar={"show": "off"}, audio={"sound_effects": False}))["bar_sounds"]
    (bar,) = row.popups
    assert bar.action == m.A_BAR and bar.selected == "off" and bar.label == t.BAR_LABEL
    assert [c.title for c in bar.choices] == ["Always", "Only While Dictating", "Off"]
    assert row.switch.action == m.A_SOUNDS and row.switch.on is False


def test_the_sidebar_counts_and_hides_the_history_count_when_history_is_off():
    side = m.sidebar(Config(), status="Ready", history_count=1234, word_count=3)
    counts = {tab.id: tab.count for tab in side.tabs}
    assert counts == {t.TAB_HISTORY: "1,234", t.TAB_DICTIONARY: "3", t.TAB_STYLES: "",
                      t.TAB_SETTINGS: ""}
    off = m.sidebar(cfg_with(history={"enabled": False}), status="", history_count=5, word_count=0)
    assert off.tabs[0].count == "" and off.tabs[1].count == ""


def test_the_strength_key_is_a_known_choice_in_the_settings_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[refine]\nstrength = "polished"\n', encoding="utf-8")
    assert config.load_config(path).refine.strength == "polished"
    path.write_text('[refine]\nstrength = "loud"\n', encoding="utf-8")
    try:
        config.load_config(path)
    except Exception as exc:  # noqa: BLE001
        assert "strength" in str(exc)
    else:
        raise AssertionError("an unknown strength must be refused")


def test_the_use_original_row_offers_two_shortcuts_and_off_right_after_the_dictation_key():
    got = rows(Config())
    assert list(got).index("use_original") == list(got).index("shortcut") + 1
    row = got["use_original"]
    (popup,) = row.popups
    assert popup.action == m.A_ORIGINAL_KEY and popup.selected == "ctrl_cmd_z"
    assert [c.title for c in popup.choices] == ["Control-Command-Z", "Control-Shift-Command-Z",
                                                "Off"]
    assert row.title == "Use Original shortcut" and "Control-Command-Z" in row.desc
    assert row.note == ""


def test_a_shortcut_set_by_hand_is_shown_but_cannot_be_picked():
    row = rows(cfg_with(hotkey={"use_original": "<cmd>+<alt>+7"}))["use_original"]
    (popup,) = row.popups
    assert popup.selected == "custom"
    custom = [c for c in popup.choices if c.id == "custom"][0]
    assert custom.title == "Option-Command-7" and not custom.enabled
    assert popup.choices[-1].id == "off"
    # The same keys in another order are still the offered shortcut.
    (same,) = rows(cfg_with(hotkey={"use_original": "<cmd>+<ctrl>+Z"}))["use_original"].popups
    assert same.selected == "ctrl_cmd_z"


def test_off_says_the_button_and_history_still_work():
    row = rows(cfg_with(hotkey={"use_original": ""}),
               use_original_status="taken")["use_original"]
    assert row.popups[0].selected == "off" and row.desc == t.USE_ORIGINAL_OFF_DESC
    assert row.note == ""   # nothing registered, nothing to explain


def test_the_row_says_why_the_shortcut_is_not_working():
    for problem, note in t.USE_ORIGINAL_PROBLEMS.items():
        assert rows(Config(), use_original_status=problem)["use_original"].note == note
    for fine in ("", "off"):
        assert rows(Config(), use_original_status=fine)["use_original"].note == ""


@pytest.mark.parametrize("hotkey, note", [
    ({"use_original": "<alt>+z"}, t.USE_ORIGINAL_UNUSABLE),           # macOS would refuse it
    ({"use_original": "ctrl+cmd+z"}, t.USE_ORIGINAL_UNUSABLE),        # cannot be read
    ({"chord": "<ctrl>+<cmd>+z"}, t.USE_ORIGINAL_CANNOT),              # also the dictation keys
    ({"chord": "<fn>|<ctrl_l>+<cmd>+z"}, t.USE_ORIGINAL_CANNOT),
])
def test_a_setting_that_cannot_work_shows_as_off_with_the_reason(hotkey, note):
    """Only this shortcut is off; the reason wins over a registration status, which is about a
    shortcut that was never asked for."""
    row = rows(cfg_with(hotkey=hotkey), use_original_status="off")["use_original"]
    assert row.desc == t.USE_ORIGINAL_OFF_DESC and row.note == note


def test_the_dictation_shortcut_sayso_still_listens_for_counts_until_it_is_reopened():
    running = cfg_with(hotkey={"chord": "<fn>|<ctrl>+<cmd>+z"})
    row = rows(Config(), running=running, use_original_status="off")["use_original"]
    assert row.desc == t.USE_ORIGINAL_OFF_DESC and row.note == t.USE_ORIGINAL_CANNOT
    row = rows(Config(), running=Config())["use_original"]
    assert "Control-Command-Z" in row.desc and row.note == ""


def test_the_use_original_words_follow_the_wording_standard():
    words = [t.USE_ORIGINAL, t.ORIGINAL_COPIED, t.ORIGINAL_IN_PLACE, t.USE_ORIGINAL_SHORTCUT,
             t.USE_ORIGINAL_DESC, t.USE_ORIGINAL_OFF_DESC, t.USE_ORIGINAL_CANNOT,
             t.USE_ORIGINAL_UNUSABLE, *t.USE_ORIGINAL_TITLES.values(),
             *t.USE_ORIGINAL_PROBLEMS.values()]
    for w in words:
        assert chr(0x2014) not in w and chr(0x2013) not in w and "..." not in w
        for banned in ("Ctrl", "Cmd", "hotkey", "Hotkey", "hot key"):
            assert banned not in w, (banned, w)
    assert t.USE_ORIGINAL == "Use Original"
    assert t.ORIGINAL_COPIED == "Copied. Press Command-V to paste."


def test_transcribe_while_talking_sits_right_under_speech_and_is_off_by_default():
    got = rows(Config())
    assert list(got).index("talking") == list(got).index("speech") + 1
    row = got["talking"]
    assert (row.title, row.desc, row.note) == (t.TALKING, t.TALKING_DESC, "")
    assert row.switch == m.Switch(m.A_TALKING, "Transcribe while talking", on=False)
    on = rows(cfg_with(stt={"transcribe_while_talking": True}))["talking"]
    assert on.switch.on and on.switch.enabled and on.note == ""


@pytest.mark.parametrize("reason, words", [
    (live.SERVER, "Works only when speech runs on this Mac."),
    (live.GRAPHICS, "Works only when speech uses this Mac's graphics chip."),
    (live.LANGUAGE, "Does not work with the language settings in your settings file. "
                    "After a change there, quit and reopen Sayso."),
    (live.AUDIO, "Does not work with the audio settings in your settings file. "
                 "After a change there, quit and reopen Sayso."),
    (live.LENGTH, "Does not work when your settings file limits a dictation to 20 seconds or "
                  "less. After a change there, quit and reopen Sayso."),
])
@pytest.mark.parametrize("on", [False, True])
def test_where_it_can_do_nothing_the_switch_is_dimmed_and_the_row_says_why(reason, words, on):
    """The switch keeps showing the saved choice, which applies again once the reason is gone."""
    cfg = cfg_with(stt={"transcribe_while_talking": on})
    row = rows(cfg, talking_ruled_out=reason)["talking"]
    assert row.note == words
    assert row.switch.on is on and not row.switch.enabled


def test_transcribe_while_talking_asks_for_a_restart_only_after_a_change_of_where_speech_runs():
    on = cfg_with(stt={"transcribe_while_talking": True})
    server = cfg_with(stt={"transcribe_while_talking": True, "backend": "remote",
                           "remote_url": "https://speech.example.com"})
    assert rows(on, running=on)["talking"].note == ""
    assert rows(on, running=Config())["talking"].note == ""   # the next dictation follows it
    # Back on this Mac, but Sayso still runs on the server until it is reopened.
    back = rows(on, running=server)["talking"]
    assert back.note == t.RESTART_NOTE and back.switch.enabled
    # What rules it out comes first: reopening Sayso would not help.
    assert rows(server, running=on, talking_ruled_out=live.SERVER)["talking"].note == (
        t.TALKING_RULED_OUT[live.SERVER])


def test_the_transcribe_while_talking_words_say_when_it_helps_and_that_it_is_new():
    assert f"{CHUNK_THRESHOLD_S:.0f} seconds or more" in t.TALKING_DESC
    assert "new and still being tested" in t.TALKING_DESC
    assert set(t.TALKING_RULED_OUT) == {live.SERVER, live.GRAPHICS, live.LANGUAGE, live.AUDIO,
                                        live.LENGTH}
    assert f"{CHUNK_THRESHOLD_S:.0f} seconds or less" in t.TALKING_RULED_OUT[live.LENGTH]
    for w in (t.TALKING, t.TALKING_DESC, *t.TALKING_RULED_OUT.values()):
        assert chr(0x2014) not in w and chr(0x2013) not in w and "..." not in w
        for banned in ("GPU", "Metal", "backend", "chunk", "decode", "model", "stt", "toml"):
            assert banned not in w, (banned, w)


def test_every_offered_shortcut_can_work_and_none_is_a_dictation_key():
    from sayso import original

    assert m.USE_ORIGINAL_CHORDS["off"] == ""
    for uid, chord in m.USE_ORIGINAL_CHORDS.items():
        assert original.shortcut_issue(chord, Config().hotkey.chord) == "", uid
        assert uid == "off" or original.describe_shortcut(chord) == t.USE_ORIGINAL_TITLES[uid]
    assert m.USE_ORIGINAL_CHORDS["ctrl_cmd_z"] == original.DEFAULT_SHORTCUT
