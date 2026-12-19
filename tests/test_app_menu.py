"""The menu model: what is in the menu for each state, and what each item hands back."""
from sayso import __version__
from sayso.app import menu_model as mm
from sayso.app.errors import ACTION_OPEN_GUIDE, ACTION_RETRY, make_error, MIC_MISSING, MODEL_MISSING
from sayso.app.state import AppState
from sayso.config import Config
import dataclasses


def cfg_with(**refine):
    cfg = Config()
    return dataclasses.replace(cfg, refine=dataclasses.replace(cfg.refine, **refine))


def menu(state=None, cfg=None, *, smart=False, login=mm.LOGIN_OFF, complete=True):
    state = state or AppState("Fn")
    return mm.build_menu(state.snapshot(), cfg or Config(), smart_present=smart, login_status=login,
                         setup_complete=complete)


def titles(items):
    return [i.title for i in items if i.kind != mm.KIND_SEPARATOR]


def test_the_menu_has_every_entry_the_brief_asks_for():
    st = AppState("Fn")
    st.ready()
    t = titles(menu(st))
    assert t[0] == "Ready. Hold Fn to talk."
    for needed in ("Clean-up", "Basic", "Power", "Start at login", "Check setup...",
                   "Open settings folder", "Quit Sayso", f"About Sayso {__version__}"):
        assert needed in t
    assert any(x.startswith("Smart") for x in t)
    assert any(x.startswith("Speech model:") for x in t)


def test_the_status_line_is_a_header_you_cannot_click():
    first = menu()[0]
    assert first.kind == mm.KIND_HEADER and not first.action


def test_the_current_tier_is_checked():
    assert [i.checked for i in menu() if i.action.startswith(mm.ACT_TIER)] == [True, False, False]
    items = menu(cfg=cfg_with(backend="ollama"))
    assert {i.action: i.checked for i in items if i.action.startswith(mm.ACT_TIER)} == {
        "tier:basic": False, "tier:smart": False, "tier:power": True}


def test_off_checks_no_tier():
    assert not any(i.checked for i in menu(cfg=cfg_with(backend="none")) if i.action.startswith("tier:"))


def test_smart_says_download_when_absent_and_plain_when_present():
    smart = lambda items: next(i for i in items if i.action == "tier:smart")
    assert smart(menu(smart=False)).title == "Smart: Download (about 400 MB)"
    assert smart(menu(smart=True)).title == "Smart"


def test_the_speech_model_line_follows_the_backend():
    cfg = Config()
    assert mm.speech_model_line(cfg) == "Speech model: Whisper medium, on this Mac"
    stt = lambda **kw: dataclasses.replace(cfg, stt=dataclasses.replace(cfg.stt, **kw))
    assert "whisper.cpp large-v3-turbo-q5_0" in mm.speech_model_line(stt(backend="whispercpp"))
    assert mm.speech_model_line(stt(backend="remote")) == "Speech model: on your own server"


def test_it_is_a_read_only_line():
    line = next(i for i in menu() if i.title.startswith("Speech model"))
    assert line.kind == mm.KIND_HEADER and not line.action


def test_start_at_login_follows_the_state():
    on = next(i for i in menu(login=mm.LOGIN_ON) if i.action == mm.ACT_LOGIN)
    assert on.checked and on.enabled
    off = next(i for i in menu(login=mm.LOGIN_OFF) if i.action == mm.ACT_LOGIN)
    assert not off.checked
    approve = next(i for i in menu(login=mm.LOGIN_NEEDS_APPROVAL) if i.action == mm.ACT_LOGIN)
    assert "approve" in approve.title
    gone = next(i for i in menu(login=mm.LOGIN_UNAVAILABLE) if i.action == mm.ACT_LOGIN)
    assert not gone.enabled


def test_an_error_replaces_the_status_and_offers_its_fix():
    st = AppState("Fn")
    st.fail(make_error(MODEL_MISSING), engine_stopped=True)
    items = menu(st)
    assert items[0].title == "The speech model is not downloaded yet"
    assert items[1].action == mm.ACT_FIX_PREFIX + ACTION_OPEN_GUIDE
    assert any(i.action == mm.ACT_RETRY for i in items)


def test_a_retry_fix_is_not_listed_twice():
    st = AppState("Fn")
    st.fail(make_error(MIC_MISSING), engine_stopped=True)
    items = menu(st)
    assert [i.action for i in items].count(mm.ACT_RETRY) == 0
    assert items[1].action == mm.ACT_FIX_PREFIX + ACTION_RETRY


def test_setup_needed_points_at_the_guide():
    st = AppState("Fn")
    st.needs_setup()
    items = menu(st, complete=False)
    assert items[0].title == "Setup needed"
    assert items[1].action == mm.ACT_GUIDE


def test_the_about_text_has_the_version_licence_and_the_privacy_line():
    title, body = mm.about_text()
    assert __version__ in title
    assert "Apache License 2.0" in body
    assert ("Runs on your Mac. Your audio and text stay here unless you choose a speech or clean-up "
            "server on another machine.") in body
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
    assert mm.speech_model_line(cfg) == "Speech model: whisper.cpp large-v3-turbo-q5_0"
    monkeypatch.setattr(factories, "resolve_backend", lambda c: ("whisper", "Intel"))
    assert mm.speech_model_line(cfg) == "Speech model: Whisper medium, on this Mac"


def test_an_openai_backend_ticks_power_and_nothing_else():
    ticked = {i.action: i.checked for i in menu(cfg=cfg_with(backend="openai"))
              if i.action.startswith("tier:")}
    assert ticked == {"tier:basic": False, "tier:smart": False, "tier:power": True}
