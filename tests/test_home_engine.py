"""The Sayso window against the real Engine (with a fake session): the restart notes and the privacy
line follow what the running session was started with, and a clean-up change, which reaches the
running session at once, does not wipe that out."""
import dataclasses
import threading
import time

import numpy as np
import pytest

from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource, run_now
from fakes import FakeInjector, FakeRefiner, FakeSounds
from live_fakes import SR, PieceTranscriber, install_vad
from test_app_engine import FakeHistory, FakeSession
from test_home_actions import FakeSmart, saved
from test_live import LiveRecorder
from test_smart_refiner import FakeLlama
from sayso import factories
from sayso.app import controller as ctl, engine as eng
from sayso.app.home import model as m, text as t
from sayso.app.home.home import Home
from sayso.app.state import AppState
from sayso.config import Config
from sayso.pipeline import finalize
from sayso.refine import smart as smart_mod, smart_model
from sayso.session import Session

SERVER = "https://speech.kavyalabs.example"


@pytest.fixture
def running(tmp_path):
    """A started Engine whose hotkey loop waits until the test ends, in an AppController."""
    started = []

    def start(cfg, build=FakeSession):
        cfg = dataclasses.replace(cfg, history=dataclasses.replace(
            cfg.history, path=tmp_path / "history.jsonl"),
            stt=dataclasses.replace(cfg.stt, vocabulary_path=tmp_path / "vocabulary.txt"))
        stop = threading.Event()
        state = AppState()
        engine = eng.Engine(state, load_cfg=lambda: cfg,
                            build_session=lambda c, on_record=None: build(c, on_record),
                            run_hotkey_loop=lambda chord, mode, session: stop.wait(10),
                            free_ram_gb=lambda: 99.0,
                            run_async=lambda fn: threading.Thread(target=fn, daemon=True).start())
        perms = FakePermissions()
        perms.grant_all()
        app = ctl.AppController(FakeShell(), state=state, engine=engine, permissions=perms,
                                login=FakeLogin(), smart=FakeSmart(), load_cfg=lambda: cfg,
                                run_async=run_now, guide_seen=lambda: True,
                                mark_guide_seen=lambda: None,
                                model_source=lambda c: FakeSource(present=True))
        if engine.session is None and not getattr(engine, "running", False):
            engine.start()
        deadline = time.monotonic() + 5
        while engine.session is None or state.snapshot().phase != "ready":
            assert time.monotonic() < deadline, "the engine did not start"
            time.sleep(0.01)
        started.append((engine, stop))
        return Home(app), app, engine

    yield start
    for engine, stop in started:
        stop.set()


def rows(home):
    return {r.id: r for r in home.settings_rows()}


def test_a_clean_up_change_keeps_the_speech_restart_note(running):
    home, app, engine = running(Config())
    home.act(m.A_SERVER, SERVER)
    assert rows(home)["speech"].note == t.RESTART_NOTE
    assert engine.cfg.stt.backend != "remote"            # what runs is still on this Mac
    home.act(m.A_STRENGTH, "off")                        # reaches the session at once...
    assert engine.session.cfg.refine.strength == "off"
    assert engine.cfg.refine.strength == "off"
    assert engine.cfg.stt.backend != "remote"            # ...and carries nothing else with it
    assert rows(home)["speech"].note == t.RESTART_NOTE
    home.act(m.A_STRENGTH, "light")
    assert rows(home)["speech"].note == t.RESTART_NOTE
    assert SERVER.split("//")[1] in home.sidebar().privacy   # the next start sends audio there


def test_the_privacy_line_keeps_naming_the_server_until_the_session_that_uses_it_ends(running):
    remote = dataclasses.replace(Config(), stt=dataclasses.replace(
        Config().stt, backend="remote", remote_url=SERVER))
    home, app, engine = running(remote)
    home.act(m.A_SPEECH, m.SPEECH_LOCAL)
    assert saved()["stt"]["backend"] == "auto"
    assert SERVER.split("//")[1] in home.sidebar().privacy
    assert rows(home)["speech"].note == t.RESTART_NOTE
    home.act(m.A_STRENGTH, "off")
    assert SERVER.split("//")[1] in home.sidebar().privacy


def test_a_shortcut_change_keeps_its_note_through_a_clean_up_change(running):
    home, app, engine = running(Config())
    home.act(m.A_MODE, "hold")
    home.act(m.A_STRENGTH, "off")
    assert engine.cfg.hotkey.mode == "auto"
    assert rows(home)["shortcut"].note == t.RESTART_NOTE
    home.act(m.A_MODE, "auto")
    assert rows(home)["shortcut"].note == ""


def real_session(cfg, on_record):
    """The real Session, with no microphone and a made-up model that decodes in pieces."""
    transcriber = PieceTranscriber(chunk_language=cfg.stt.chunk_language)
    transcriber.warmup = lambda: 0.0
    return Session(cfg, LiveRecorder(np.zeros(SR, dtype=np.float32)), transcriber, FakeRefiner(),
                   FakeInjector(), FakeHistory(), FakeSounds(), run_async=lambda fn: fn(),
                   on_record=on_record)


def test_the_talking_switch_reaches_the_next_dictation_and_never_the_one_under_way(running,
                                                                                   monkeypatch):
    install_vad(monkeypatch)
    home, app, engine = running(Config(), build=real_session)
    session = engine.session
    session.start_recording()
    assert home.act(m.A_TALKING, True)
    assert saved()["stt"] == {"transcribe_while_talking": True}
    assert session.state == "RECORDING" and session._live_take is None
    session.cancel()
    session.start_recording()                        # the next one, with no restart
    take, thread = session._live_take, session.live._thread
    assert take is not None and rows(home)["talking"].note == ""
    home.act(m.A_TALKING, False)
    assert saved()["stt"] == {"transcribe_while_talking": False}
    assert session._live_take is take and not take.cancelled
    session.cancel()
    thread.join(5.0)
    assert not thread.is_alive()                     # nothing is left running
    session.start_recording()
    assert session._live_take is None and rows(home)["talking"].note == ""
    session.cancel()


def test_the_talking_switch_carries_no_other_speech_setting_with_it(running, monkeypatch):
    install_vad(monkeypatch)
    home, app, engine = running(Config(), build=real_session)
    home.act(m.A_SERVER, SERVER)                     # waits for the next start
    home.act(m.A_SPEECH, m.SPEECH_LOCAL)
    home.act(m.A_TALKING, True)
    assert engine.cfg.stt.transcribe_while_talking and engine.cfg.stt.remote_url == ""
    assert engine.session.cfg.stt == engine.cfg.stt


def test_history_off_in_the_window_stops_the_running_session_saving(running):
    home, app, engine = running(Config())
    home.act(m.A_HISTORY, "off")
    assert engine.session.history is not None
    assert getattr(engine.session.history, "enabled", None) is False
    assert rows(home)["history"].note == ""


def test_a_styles_hindi_choice_reaches_the_running_session(running, monkeypatch):
    from sayso.app import guide

    monkeypatch.setattr(guide, "HINDI_SCRIPT_STEP", True)
    home, app, engine = running(Config())
    assert home.styles_page().script_supported
    home.act(m.A_SCRIPT, "roman")
    assert engine.session.cfg.refine.hindi_script == "roman"
    assert engine.cfg.refine.hindi_script == "roman"
    assert rows(home)["speech"].note == ""   # nothing else moved with it


class WarmRefiner:
    """Stands in for a loaded Smart model: counts what would unload or reload it."""
    name = "smart"

    def __init__(self):
        self.closed = self.warmed = 0

    def close(self):
        self.closed += 1

    def warmup(self):
        self.warmed += 1


def test_a_hindi_script_change_keeps_the_warm_refiner_and_a_tier_change_rebuilds_it(running):
    home, app, engine = running(Config())
    warm = engine.session.refiner = WarmRefiner()
    queued = []
    engine._run_async = queued.append   # anything the engine would close or warm up
    app.save_hindi_script("roman")
    assert engine.session.refiner is warm and queued == []
    assert engine.session.cfg.refine.hindi_script == "roman"
    assert engine.cfg.refine.hindi_script == "roman"
    home.act(m.A_STRENGTH, "off")             # what the refiner is built from changes
    assert engine.session.refiner is not warm
    assert engine.session.refiner.name == "none"
    assert queued == [warm.close]
    assert engine.session.cfg.refine.hindi_script == "roman"   # kept through the rebuild


def test_a_smart_download_when_the_settings_already_say_smart_warms_up_a_new_refiner(
        running, monkeypatch, tmp_path):
    """The settings say Smart but the model file was missing at the start, and the running Smart
    refiner remembers that for a minute. Download (nothing in the settings changes) still brings
    in a new Smart refiner and warms it up, so the next dictation uses Smart."""
    on_disk = []   # the model file, once the download has put it there
    monkeypatch.setattr(smart_model, "ready_path",
                        lambda folder=None: on_disk[0] if on_disk else None)
    monkeypatch.setattr(smart_mod, "_default_loader", lambda *a: FakeLlama("Hello there."))
    cfg = dataclasses.replace(Config(), refine=dataclasses.replace(
        Config().refine, backend="smart", strength="polished"))
    home, app, engine = running(cfg)
    stale = engine.session.refiner = factories.make_refiner(engine.session.cfg)   # as at the start
    first = finalize("um hello there", engine.session.cfg.refine, engine.session.refiner)
    assert first.used_fallback and first.reason == smart_mod.REASON_NO_MODEL
    on_disk.append(tmp_path / smart_model.FILENAME)   # the download lands
    queued = []
    engine._run_async = queued.append
    home.act(m.A_SMART, None)                          # Settings, Smart, Download
    fresh = engine.session.refiner
    assert fresh is not stale and fresh.name == "smart"
    assert queued == [stale.close, fresh.warmup]
    for job in queued:
        job()
    assert fresh.last_warmup_error == ""               # the model is loaded
    after = finalize("um hello there", engine.session.cfg.refine, engine.session.refiner)
    assert not after.used_fallback and after.reason == "" and after.refine_backend == "smart"
