"""The Styles and Settings pages and the sidebar, as data: what each row shows and when it says a
restart is needed."""
import dataclasses

from sayso import config
from sayso.app import menu_model as mm
from sayso.app.download import DownloadView
from sayso.app.home import model as m, text as t
from sayso.config import Config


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
                                        "stay on this Mac unless you choose a server on another "
                                        "computer.")
    server = cfg_with(stt={"backend": "remote", "remote_url": "https://speech.example.com"})
    line = m.privacy_line(server)
    assert "speech.example.com" in line and line != t.PRIVACY_LOCAL


def test_strength_comes_from_the_tier_that_runs():
    assert m.strength_of("none") == config.CLEANUP_OFF
    assert m.strength_of("basic") == config.CLEANUP_LIGHT
    assert m.strength_of("smart") == m.strength_of("ollama") == config.CLEANUP_POLISHED


def test_the_styles_page_offers_off_light_polished_with_the_current_one():
    page = m.styles_page(Config())
    assert [c.title for c in page.strengths] == ["Off", "Light", "Polished"]
    assert page.strength == config.CLEANUP_LIGHT and page.strength_note == t.STRENGTH_NOTES["light"]
    assert page.apps == () and page.apps_note == t.BY_APP_NONE


def test_by_app_lists_what_the_engine_has_and_says_where_it_applies():
    cfg = cfg_with(refine={"apps": (("com.tinyspeck.slackmacgap", "clean"),)})
    page = m.styles_page(cfg)
    assert page.apps == (m.AppStyle("com.tinyspeck.slackmacgap", "Default"),)
    assert page.apps_note == t.BY_APP_ONLY_SERVER
    on_server = cfg_with(refine={"apps": (("x", "formal"),), "backend": "ollama"})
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
    assert got["history"].note == t.RESTART_NOTE
    assert got["speech"].note == ""
    assert rows(saved, running=saved)["shortcut"].note == ""


def test_the_speech_row_names_the_server_when_one_is_set():
    got = rows(cfg_with(stt={"backend": "remote", "remote_url": "https://speech.example.com"}))
    (popup,) = got["speech"].popups
    assert popup.selected == m.SPEECH_SERVER and "speech.example.com" in got["speech"].desc
    (local,) = rows(Config())["speech"].popups
    assert local.selected == m.SPEECH_LOCAL and local.choices[1].title == t.SPEECH_SERVER_ASK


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


def test_sounds_are_their_own_row_until_this_build_has_a_recording_bar(monkeypatch):
    monkeypatch.setattr(m, "bar_choices", lambda: None)
    row = rows(Config())["bar_sounds"]
    assert row.title == t.SOUNDS_ONLY and row.switch.action == m.A_SOUNDS and row.popups == ()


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
