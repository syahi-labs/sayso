"""The menu model: what is in the menu for each state, and what each item hands back."""
from sayso import __version__
from sayso.app import menu_model as mm
from sayso.app.errors import ACTION_OPEN_GUIDE, ACTION_RETRY, make_error, MIC_MISSING, MODEL_MISSING
from sayso.app.state import AppState
from sayso.config import Config
import dataclasses

import pytest


def cfg_with(**refine):
    cfg = Config()
    return dataclasses.replace(cfg, refine=dataclasses.replace(cfg.refine, **refine))


def menu(state=None, cfg=None, *, smart=False, login=mm.LOGIN_OFF, complete=True):
    state = state or AppState("Fn")
    return mm.build_menu(state.snapshot(), cfg or Config(), smart_present=smart, login_status=login,
                         setup_complete=complete)


def ticks(state=None, cfg=None):
    return {i.action: i.checked for i in menu(state, cfg) if i.action.startswith(mm.ACT_TIER)}


def titles(items):
    return [i.title for i in items if i.kind != mm.KIND_SEPARATOR]


def test_the_menu_has_every_entry_the_brief_asks_for():
    st = AppState("Fn")
    st.ready()
    t = titles(menu(st))
    assert t[0] == "Ready. Hold Fn to talk."
    for needed in ("Paste Last Transcript", "Copy Last Transcript", "Clean-up", "Light",
                   "Speech runs on this Mac", "Open at Login", "Sound Effects",
                   "Check Setup…", "Setup Guide…", "Settings…", "About Sayso",
                   "Open Download Page", "Quit Sayso"):
        assert needed in t
    assert any(x.startswith("Polished") for x in t)
    assert [i.action for i in menu(st) if i.action.startswith(mm.ACT_TIER)] == [
        "tier:basic", "tier:smart"]


def test_the_menu_follows_the_wording_standard():
    st = AppState("Fn")
    st.fail("boom")
    for item in menu(st):
        assert "..." not in item.title                       # the one-character ellipsis only
        assert "Power" not in item.title and "whisper" not in item.title.lower()
        assert "Said again" not in item.title and "Reset" not in item.title
    [about] = [i for i in menu(st) if i.action == mm.ACT_ABOUT]
    assert __version__ not in about.title


def test_quit_and_settings_have_their_mac_keys():
    by = {i.action: i for i in menu()}
    assert by[mm.ACT_QUIT].key == "q" and by[mm.ACT_QUIT].title == "Quit Sayso"
    assert by[mm.ACT_HOME].key == "," and by[mm.ACT_HOME].title == "Settings…"
    assert mm.ACT_OPEN_SETTINGS not in by   # the folder is a button on the Settings page now
    assert by[mm.ACT_ABOUT].title == "About Sayso" and by[mm.ACT_ABOUT].key == ""
    assert all(i.key == "" for i in menu() if i.action not in (mm.ACT_QUIT, mm.ACT_HOME))


def test_the_download_page_is_under_about_in_every_state_and_promises_no_check():
    """Sayso never looks for a newer version, so the item says what it does: it opens a page."""
    stopped, failed, needed, ready = (AppState("Fn") for _ in range(4))
    failed.fail("boom", engine_stopped=True)
    needed.needs_setup()
    ready.ready()
    for st, complete in ((stopped, True), (failed, True), (needed, False), (ready, True)):
        items = menu(st, complete=complete)
        assert titles(items)[-3:] == ["About Sayso", "Open Download Page", "Quit Sayso"]
        page = items[-2]
        assert page.action == mm.ACT_DOWNLOAD_PAGE and page.enabled and page.key == ""
        assert not any("update" in t.lower() for t in titles(items))


def test_the_fix_counts_are_not_in_the_menu():
    assert not any(i.action.startswith("reset") for i in menu())
    assert not hasattr(mm, "ACT_RESET_FIX_COUNTS")


def test_sound_effects_is_a_checkmark_that_follows_the_config():
    on = next(i for i in menu() if i.action == mm.ACT_SOUNDS)
    assert on.title == "Sound Effects" and on.checked
    cfg = Config()
    quiet = dataclasses.replace(cfg, audio=dataclasses.replace(cfg.audio, sound_effects=False))
    assert not next(i for i in menu(cfg=quiet) if i.action == mm.ACT_SOUNDS).checked


def test_the_last_transcript_items_are_off_with_a_reason_until_there_is_one():
    by = {i.action: i for i in menu()}
    for action in (mm.ACT_COPY_LAST, mm.ACT_PASTE_LAST):
        assert not by[action].enabled and by[action].tip == mm.NO_TRANSCRIPT_TIP
    items = mm.build_menu(AppState("Fn").snapshot(), Config(), smart_present=False,
                          login_status=mm.LOGIN_OFF, setup_complete=True,
                          last=mm.LastTranscript(copy_why_not="", paste_why_not=mm.PASTE_BUSY_TIP))
    by = {i.action: i for i in items}
    assert by[mm.ACT_COPY_LAST].enabled and by[mm.ACT_COPY_LAST].tip == ""
    assert not by[mm.ACT_PASTE_LAST].enabled and by[mm.ACT_PASTE_LAST].tip == mm.PASTE_BUSY_TIP


def test_the_status_line_is_a_header_you_cannot_click():
    first = menu()[0]
    assert first.kind == mm.KIND_HEADER and not first.action


def test_the_current_tier_is_checked():
    assert ticks() == {"tier:basic": True, "tier:smart": False}
    assert ticks(cfg=cfg_with(backend="smart")) == {"tier:basic": False, "tier:smart": True}
    assert ticks(cfg=cfg_with(backend="smart", strength="off")) == {"tier:basic": False,
                                                                    "tier:smart": False}


def test_off_checks_no_tier():
    assert not any(i.checked for i in menu(cfg=cfg_with(backend="none")) if i.action.startswith("tier:"))


def test_smart_says_download_when_absent_and_plain_when_present():
    smart = lambda items: next(i for i in items if i.action == "tier:smart")
    assert smart(menu(smart=False)).title == "Polished (397 MB Download)…"
    assert smart(menu(smart=True)).title == "Polished"


def test_a_smart_download_shows_its_progress_in_a_few_words():
    from sayso.app.download import DownloadView
    view = DownloadView("downloading", 0.53, "Downloading… 212 MB of 397 MB (53%).", True, False)
    items = mm.build_menu(AppState("Fn").snapshot(), Config(), smart_present=False,
                          login_status=mm.LOGIN_OFF, setup_complete=True, smart_view=view)
    assert "Downloading Polished… 53%" in titles(items) and "Cancel Polished Download" in titles(items)
    view = DownloadView("verifying", 1.0, "", False, False)
    items = mm.build_menu(AppState("Fn").snapshot(), Config(), smart_present=False,
                          login_status=mm.LOGIN_OFF, setup_complete=True, smart_view=view)
    assert "Verifying Polished Download…" in titles(items)


def test_the_speech_line_follows_the_backend_in_plain_words():
    cfg = Config()
    assert mm.speech_line(cfg) == "Speech runs on this Mac"
    stt = lambda **kw: dataclasses.replace(cfg, stt=dataclasses.replace(cfg.stt, **kw))
    assert mm.speech_line(stt(backend="whispercpp")) == "Speech runs on this Mac"
    assert mm.speech_line(stt(backend="remote")) == "Speech runs on your server"


def test_it_is_a_read_only_line():
    line = next(i for i in menu() if i.title.startswith("Speech runs"))
    assert line.kind == mm.KIND_HEADER and not line.action


def test_open_at_login_follows_the_state():
    on = next(i for i in menu(login=mm.LOGIN_ON) if i.action == mm.ACT_LOGIN)
    assert on.checked and on.enabled
    off = next(i for i in menu(login=mm.LOGIN_OFF) if i.action == mm.ACT_LOGIN)
    assert not off.checked
    approve = next(i for i in menu(login=mm.LOGIN_NEEDS_APPROVAL) if i.action == mm.ACT_LOGIN)
    assert approve.title == "Open at Login (Needs Approval)"
    gone = next(i for i in menu(login=mm.LOGIN_UNAVAILABLE) if i.action == mm.ACT_LOGIN)
    assert not gone.enabled and gone.title == "Open at Login (Not Available)"


def test_an_error_replaces_the_status_and_offers_its_fix():
    st = AppState("Fn")
    st.fail(make_error(MODEL_MISSING), engine_stopped=True)
    items = menu(st)
    assert items[0].title == "Speech model not downloaded"
    assert items[1].title == "Open Setup Guide"
    assert items[1].action == mm.ACT_FIX_PREFIX + ACTION_OPEN_GUIDE
    assert any(i.action == mm.ACT_RETRY and i.title == "Try Again" for i in items)


def test_a_retry_fix_is_not_listed_twice():
    st = AppState("Fn")
    st.fail(make_error(MIC_MISSING), engine_stopped=True)
    items = menu(st)
    assert [i.action for i in items].count(mm.ACT_RETRY) == 0
    assert items[1].action == mm.ACT_FIX_PREFIX + ACTION_RETRY


def first_part(items):
    """What the menu says and offers above the first line."""
    kinds = [i.kind for i in items]
    return [(i.kind, i.title, i.action) for i in items[:kinds.index(mm.KIND_SEPARATOR)]]


def test_a_stuck_microphone_says_what_is_safe_and_has_one_button():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "ok", "refined": "Kal tak bhej dena.", "injected": True})
    st.observe_microphone(True)
    assert first_part(menu(st)) == [
        (mm.KIND_HEADER, "macOS did not let go of the microphone", ""),
        (mm.KIND_HEADER, "Sayso can't hear you. Your last dictation is safe.", ""),
        (mm.KIND_ITEM, "Restart Sayso", "fix:restart")]
    assert all(i.enabled for i in menu(st) if i.title == "Restart Sayso")


@pytest.mark.parametrize("kind", ["dictionary_unreadable", "no_full_access"])
@pytest.mark.parametrize("session", ["IDLE", "PROCESSING"])
def test_a_problem_that_the_person_can_mend_is_said_beside_a_stuck_microphone_too(kind, session):
    """The two that come without a dictation while Sayso is ready."""
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "ok", "refined": "Kal tak bhej dena.", "injected": True})
    st.observe_session(session)
    st.fail(make_error(kind))
    alone = [part for part in first_part(menu(st)) if part[1] != "Try Again"]
    assert len(alone) >= 2 and alone[-1][0] == mm.KIND_ITEM
    st.observe_microphone(True)
    assert first_part(menu(st))[3:] == alone
    st.clear_error(kind)
    assert len(first_part(menu(st))) == 3


@pytest.mark.parametrize("record, title, buttons", [
    ({"status": "error", "error": "boom"}, "Something went wrong", ["Check Setup…"]),
    # Its button is Try Again, and Restart Sayso does that too.
    ({"status": "error", "error": "MemoryError: out of memory"}, "Your Mac is low on memory", []),
    ({"status": "ok", "refined": "Kal.", "code": "copied_limited"},
     "Copied, not pasted: Sayso has limited access", ["Open Setup Guide"])])
def test_what_the_last_dictation_failed_with_is_said_beside_a_stuck_microphone(record, title,
                                                                               buttons):
    """No later dictation can say it, and Restart Sayso does not bring the words back."""
    alone = AppState("Fn")
    alone.ready()
    alone.observe_record(record)
    why = [part for part in first_part(menu(alone)) if part[1] != "Try Again"]
    assert [part[1] for part in why] == [title, *buttons]
    st = AppState("Fn")
    st.ready()
    st.observe_microphone(True)
    st.observe_record(record)
    parts = first_part(menu(st))
    assert parts[0][1] == "macOS did not let go of the microphone"
    assert parts[2] == (mm.KIND_ITEM, "Restart Sayso", "fix:restart") and parts[3:] == why
    st.observe_session("RECORDING")                         # the person tries again, in vain
    assert first_part(menu(st))[3:] == why
    st.observe_session("PROCESSING")                        # there is a newer one
    assert len(first_part(menu(st))) == 3


@pytest.mark.parametrize("record, line", [
    ({"status": "ok", "refined": "Kal.", "injected": True, "code": "copied_no_field"},
     "Copied. Press Command-V to paste."),
    ({"status": "empty"}, "No speech detected. Nothing was pasted."),
    ({"status": "low_confidence", "raw": "kal"},
     "Sayso was not sure what you said. Nothing was pasted."),
    ({"status": "ok", "refined": "Kal.", "injected": True}, None),
    ({"status": "ok", "refined": "", "injected": False}, None), ({"status": "cancelled"}, None)])
def test_the_line_about_the_last_dictation_is_said_beside_a_stuck_microphone(record, line):
    """Without that message it would be the first line of the menu."""
    st = AppState("Fn")
    st.ready()
    st.observe_record(record)
    st.observe_microphone(True)
    parts = first_part(menu(st))
    assert parts[0][1] == "macOS did not let go of the microphone"
    assert parts[2] == (mm.KIND_ITEM, "Restart Sayso", "fix:restart")
    assert parts[3:] == ([(mm.KIND_HEADER, line, "")] if line else [])
    st.observe_session("RECORDING")                         # the person tries again, in vain
    assert first_part(menu(st))[3:] == parts[3:]
    st.observe_use_original("no_original", notice="No original to use.")
    assert first_part(menu(st))[3:] == [(mm.KIND_HEADER, "No original to use.", "")]
    st.observe_session("PROCESSING")                        # there is a newer one
    st.observe_record({"status": "busy", "code": "busy"})   # "Try again in a moment" helps nobody
    assert len(first_part(menu(st))) == 3


def test_after_a_restart_waited_in_vain_the_menu_says_what_the_next_click_does():
    st = AppState("Fn")
    st.ready()
    st.observe_session("PROCESSING")
    st.waited_in_vain()
    st.observe_microphone(True)
    assert first_part(menu(st)) == [
        (mm.KIND_HEADER, "macOS did not let go of the microphone", ""),
        (mm.KIND_HEADER, "Sayso can't hear you. Your last dictation is still being transcribed.",
         ""),
        (mm.KIND_HEADER, "Click Restart Sayso again to restart without it.", ""),
        (mm.KIND_ITEM, "Restart Sayso", "fix:restart")]


def test_an_interrupted_microphone_has_a_line_of_its_own_when_something_else_comes_first():
    said = (mm.KIND_HEADER,
            "The microphone was interrupted. Some of the text may be missing or wrong.", "")
    st = AppState("Fn")
    st.ready()
    record = {"status": "ok", "refined": "Kal tak bhej dena.", "injected": True,
              "interrupted": "ended"}
    st.observe_record(record)
    assert first_part(menu(st)) == [said]
    st.observe_record({**record, "code": "copied_no_field"})
    assert first_part(menu(st)) == [(mm.KIND_HEADER, "Copied. Press Command-V to paste.", ""), said]
    st.observe_record({**record, "code": "copied_limited", "injected": False})
    assert first_part(menu(st)) == [
        (mm.KIND_HEADER, "Copied, not pasted: Sayso has limited access", ""),
        (mm.KIND_ITEM, "Open Setup Guide", "fix:guide"), (mm.KIND_ITEM, "Try Again", "retry"), said]
    st.restarting(True)
    assert first_part(menu(st)) == [(mm.KIND_HEADER, "Restarting…", "")]


def test_while_sayso_restarts_the_menu_offers_nothing_about_it():
    st = AppState("Fn")
    st.ready()
    st.observe_microphone(True)
    st.restarting(True)
    for complete in (True, False):
        assert first_part(menu(st, complete=complete)) == [(mm.KIND_HEADER, "Restarting…", "")]
    assert menu(st)[-1].title == "Quit Sayso" and menu(st)[-1].enabled


def test_setup_needed_points_at_the_guide():
    st = AppState("Fn")
    st.needs_setup()
    items = menu(st, complete=False)
    assert items[0].title == "Finish setting up Sayso"
    assert items[1].action == mm.ACT_GUIDE and items[1].title == "Finish Setup…"


def test_the_about_credits_have_the_licence_and_the_privacy_line():
    body = mm.about_credits()
    assert mm.about_version() == __version__ and __version__ not in body
    assert "Apache License 2.0" in body
    assert "Speak English, Hindi or both, and Sayso types it in any app." in body
    assert ("Runs on this Mac. Your audio and text stay on this Mac unless you set up a "
            "server.") in body
    assert "API key" not in body


def test_no_menu_text_has_a_dash_or_a_path():
    st = AppState("Fn")
    st.fail("boom")
    for item in menu(st):
        assert "\N{EM DASH}" not in item.title and "/Users/" not in item.title


def test_the_default_auto_backend_names_what_will_really_run(monkeypatch):
    from sayso import factories
    cfg = Config()
    assert cfg.stt.backend == "auto"
    monkeypatch.setattr(factories, "resolve_backend", lambda c: ("whispercpp", ""))
    assert mm.speech_line(cfg) == "Speech runs on this Mac"
    monkeypatch.setattr(factories, "resolve_backend", lambda c: ("whisper", "Intel"))
    assert mm.speech_line(cfg) == "Speech runs on this Mac"
    monkeypatch.setattr(factories, "resolve_backend", lambda c: ("remote", ""))
    assert mm.speech_line(cfg) == "Speech runs on your server"


ON_YOUR_SERVER = "Clean-up goes through your server"


def test_a_server_of_ones_own_ticks_no_tier_and_has_a_line():
    items = menu(cfg=cfg_with(backend="openai"))
    line = next(i for i in items if i.title == ON_YOUR_SERVER)
    assert line.kind == mm.KIND_HEADER and not line.action
    assert titles(items).index(ON_YOUR_SERVER) < titles(items).index("Speech runs on this Mac")
    assert ticks(cfg=cfg_with(backend="openai")) == {"tier:basic": False, "tier:smart": False}


@pytest.mark.parametrize("refine, present, title", [
    ({"backend": "openai"}, True, "Polished on This Mac"),
    ({"backend": "openai"}, False, "Polished on This Mac (397 MB Download)…"),
    # Off: Polished on the Styles page brings the server back, and this row does not.
    ({"backend": "openai", "strength": "off"}, True, "Polished on This Mac"),
    ({"backend": "smart"}, True, "Polished"), ({"backend": "none"}, True, "Polished"),
    # The address stays in the file when a level takes the server's place.
    ({"backend": "basic", "base_url": "http://localhost:1234/v1"}, True, "Polished"),
    ({"backend": "basic"}, False, "Polished (397 MB Download)…"),
])
def test_polished_says_where_it_runs_while_the_settings_name_a_server(refine, present, title):
    """On the Styles page Polished then means the server, so the same word would do two things."""
    rows = {i.action: i for i in menu(cfg=cfg_with(**refine), smart=present)}
    assert rows["tier:smart"].title == title and rows["tier:smart"].enabled
    assert rows["tier:basic"].title == "Light"


def test_no_line_about_a_server_while_none_does_the_clean_up():
    for refine in ({"backend": "basic"}, {"backend": "smart"}, {"backend": "none"},
                   {"backend": "openai", "strength": "off"}):
        assert ON_YOUR_SERVER not in titles(menu(cfg=cfg_with(**refine)))


OLLAMA_REMOVED = "Ollama was removed. Sayso uses Light now."


def test_one_line_says_that_basic_runs_in_place_of_ollama():
    old = dataclasses.replace(Config(), ollama_removed=True)
    items = menu(cfg=old)
    line = next(i for i in items if i.title == OLLAMA_REMOVED)
    assert line.kind == mm.KIND_HEADER and not line.action
    names = titles(items)
    assert names.index("Clean-up") < names.index(OLLAMA_REMOVED) < names.index("Speech runs on this Mac")
    assert ticks(cfg=old) == {"tier:basic": True, "tier:smart": False}
    off = dataclasses.replace(old, refine=dataclasses.replace(old.refine, strength="off"))
    assert OLLAMA_REMOVED not in titles(menu(cfg=off))   # nothing runs in its place then
    assert OLLAMA_REMOVED not in titles(menu(cfg=Config()))


def test_not_running_with_nothing_wrong_offers_try_again_and_ready_does_not():
    """The alert for a start refused while the last run stops says "choose Try Again", so the
    item must be there."""
    st = AppState("Fn")
    assert st.snapshot().phase == "stopped"
    items = menu(st)
    assert items[0].title == "Not running" and items[1].action == mm.ACT_RETRY
    assert items[1].title == "Try Again"
    st.ready()
    assert mm.ACT_RETRY not in [i.action for i in menu(st)]


def test_the_tooltips_say_why_in_plain_words():
    assert mm.PASTE_NOT_RUNNING_TIP == "Sayso is not running."
    assert mm.PASTE_BUSY_TIP == "A dictation is in progress."
