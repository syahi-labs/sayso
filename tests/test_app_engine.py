"""The engine thread: start-up order, failures as friendly errors, live tier switch, quit."""
import dataclasses
import os
import threading
import types

import numpy as np
import pytest

from app_fakes import run_now
from fakes import FakeRecorder, FakeRefiner, FakeTranscriber, build as real_session
from sayso import again, cli, config
from sayso.app import engine as eng, errors
from sayso.app.state import AppState
from sayso.cli import force_exit_after as real_force_exit_after  # bound before conftest
from sayso.config import Config
from sayso.history import History
from sayso.hotkey import HotkeyPermissionError
from sayso.recorder import MicStalled
from sayso.session import PROCESSING


class FakeHistory:
    def __init__(self):
        self.pruned = 0

    def prune(self):
        self.pruned += 1

    def mark(self):
        return None


class FakeStyles:
    def __init__(self):
        self.warmed = 0

    def warmup(self):
        self.warmed += 1


class FakeSession:
    def __init__(self, cfg, on_record=None):
        self.cfg, self.on_record = cfg, on_record
        self.recorder, self.transcriber, self.refiner = FakeRecorder([]), FakeTranscriber(), FakeRefiner()
        self.history = FakeHistory()
        self.styles = FakeStyles()
        self.state = "IDLE"
        self.cancelled = self.closed = 0

    def cancel(self):
        self.cancelled += 1

    def close(self):
        self.closed += 1

    def set_transcribe_while_talking(self, on):
        self.talking = on

    def wait_idle(self, timeout=None):
        return True


def make(*, hotkey=None, build=None, free=8.0, cfg=None):
    state = AppState()
    sessions = []

    def build_session(c, on_record=None):
        s = FakeSession(c, on_record)
        sessions.append(s)
        return s

    engine = eng.Engine(state, load_cfg=lambda: cfg or Config(),
                        build_session=build or build_session,
                        run_hotkey_loop=hotkey or (lambda chord, mode, session: None),
                        free_ram_gb=lambda: free, run_async=run_now)
    return engine, state, sessions


def test_a_good_start_goes_through_the_steps_and_ends_stopped_when_the_loop_returns():
    seen = []
    engine, state, sessions = make(hotkey=lambda c, m, s: seen.append(
        (state.snapshot().phase, s.recorder.prepared, s.recorder.started, c, m)))
    assert engine.start() is True
    # while the hotkey loop runs the app is READY, the audio library is loaded, and the
    # microphone is not open: it opens only while a dictation records
    assert seen == [("ready", 1, 0, Config().hotkey.chord, "auto")]
    assert state.snapshot().error is None
    assert sessions[0].closed == 1 and sessions[0].recorder.prepared == 1
    assert engine.running is False and engine.session is None


def test_records_from_the_session_reach_the_state():
    holder = {}

    def loop(chord, mode, session):
        session.on_record({"status": "error", "error": "no audio from the microphone in 5s"})
        holder["snap"] = state.snapshot()

    engine, state, _ = make(hotkey=loop)
    engine.start()
    assert holder["snap"].error.kind == errors.MIC_PERMISSION


def test_the_hotkey_words_come_from_the_config():
    engine, state, _ = make()
    engine.start()
    assert state.snapshot().hotkey_words == "Fn or right Option"


def test_low_memory_refuses_to_start_with_the_memory_message_and_loads_nothing():
    engine, state, sessions = make(free=0.8)
    engine.start()
    snap = state.snapshot()
    assert snap.error.kind == errors.OUT_OF_MEMORY and snap.phase == "stopped"
    assert sessions == []
    assert engine.running is False   # Try again can start it


def test_a_missing_microphone_grant_becomes_the_microphone_message():
    def loop(c, m, s):
        raise MicStalled("no audio from the microphone in 5s")

    engine, state, sessions = make(hotkey=loop)
    engine.start()
    assert state.snapshot().error.kind == errors.MIC_PERMISSION
    assert sessions[0].closed == 1   # the microphone is handed back


def test_a_hotkey_permission_error_is_reported():
    def loop(c, m, s):
        raise HotkeyPermissionError("hotkey never armed")

    engine, state, _ = make(hotkey=loop)
    engine.start()
    assert state.snapshot().error.kind == errors.HOTKEY_PERMISSION
    assert state.snapshot().phase == "stopped"   # even though it had reached READY


def test_a_bad_config_is_named_not_traceback():
    def bad():
        raise errors.ConfigError("hotkey.mode is 'x', expected one of auto")

    state = AppState()
    engine = eng.Engine(state, load_cfg=bad, run_async=run_now)
    engine.start()
    assert state.snapshot().error.kind == errors.BAD_CONFIG


def test_a_mistake_saved_while_sayso_starts_ends_that_start_with_the_message():
    """The settings file is read again once the session is there."""
    listened, answers = [], [Config(), errors.ConfigError("hotkey.mode is 'x'"), Config(), Config()]
    engine, state, sessions = make(hotkey=lambda chord, mode, session: listened.append(chord))

    def load():
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    engine._load_cfg = load
    engine.start()
    snap = state.snapshot()
    assert snap.error.kind == errors.BAD_CONFIG and snap.phase == "stopped"
    assert listened == [] and sessions[0].closed == 1 and engine.session is None
    engine.start()   # and once it is corrected, the next start works
    assert len(listened) == 1 and state.snapshot().error is None


def test_a_run_that_ends_by_itself_is_stopped_also_while_a_message_is_up():
    """The menu said Ready and had no Try Again, and nothing listened for the shortcut."""
    engine, state, _ = make(hotkey=lambda chord, mode, session: state.fail("no microphone"))
    engine.start()
    snap = state.snapshot()
    assert snap.phase == "stopped" and snap.error is not None and not engine.running


def test_a_model_that_cannot_load_is_the_model_message():
    def build(cfg, on_record=None):
        s = FakeSession(cfg)
        s.transcriber.warmup = lambda: (_ for _ in ()).throw(
            RuntimeError("Unable to open file 'model.bin' in model, no such file"))
        return s

    engine, state, _ = make(build=build)
    engine.start()
    assert state.snapshot().error.kind == errors.MODEL_MISSING


def test_a_warm_up_whisper_cpp_fails_on_is_something_went_wrong_and_try_again_starts(
        monkeypatch, tmp_path):
    """The real whisper.cpp engine and transcriber over the stand-in for its C calls: the
    warm-up's decode fails once. The start ends with "Something went wrong", the menu offers Try
    Again, and Try Again starts Sayso."""
    from cpp_fakes import CppStandIn

    from sayso.app import menu_model
    from sayso.stt.whispercpp import WhisperCppTranscriber

    c = CppStandIn(monkeypatch, tmp_path, script=[(0, -7)])
    monkeypatch.setattr(cli, "warm_voice_detection", lambda transcriber: 0.0)
    listened = []

    def build(cfg, on_record=None):
        s = FakeSession(cfg, on_record)
        s.transcriber = WhisperCppTranscriber("medium-q5_0", "", 5,
                                              model_factory=lambda *a: c.engine)
        return s

    engine, state, _ = make(build=build, hotkey=lambda chord, mode, s: listened.append(chord))
    engine.start()
    snap = state.snapshot()
    assert snap.phase == "stopped" and snap.error.kind == errors.OTHER
    assert snap.error.title == "Something went wrong" and snap.error.detail == "WhisperCppFailed"
    titles = [item.title for item in menu_model.build_menu(
        snap, Config(), smart_present=False, login_status="", setup_complete=True)]
    assert "Try Again" in titles and listened == []
    engine.start()   # Try Again
    assert state.snapshot().error is None and len(listened) == 1 and c.decodes == [-7, 0]


def test_start_twice_runs_once():
    started = []
    engine = eng.Engine(AppState(), load_cfg=Config, run_async=started.append,
                        free_ram_gb=lambda: 8.0)
    assert engine.start() is True and engine.start() is False
    assert len(started) == 1


def test_try_again_after_a_failure_starts_a_new_run():
    engine, state, sessions = make(free=0.8)
    engine.start()
    engine._free_ram_gb = lambda: 8.0
    engine.start()
    assert state.snapshot().error is None and len(sessions) == 1


def test_the_session_state_is_idle_before_a_session_exists():
    engine, _, _ = make()
    assert engine.session_state() == "IDLE"


def test_switching_the_tier_swaps_the_refiner_on_the_live_session():
    captured = {}

    def loop(c, m, s):
        captured["session"] = s
        new = dataclasses.replace(Config(), refine=dataclasses.replace(Config().refine, backend="none"))
        engine.session = s
        engine.apply_refine_backend(new)

    engine, _, _ = make(hotkey=loop)
    engine.start()
    s = captured["session"]
    assert s.cfg.refine.backend == "none" and s.refiner.name == "none"


def test_stop_gives_the_mic_back_and_waits_for_a_dictation_in_flight(monkeypatch):
    armed = []
    monkeypatch.setattr(cli, "force_exit_after", lambda seconds, code, **kw: armed.append((seconds, kw)))
    engine, _, _ = make()
    session = FakeSession(Config())
    session.state = PROCESSING
    waited = []
    session.wait_idle = lambda t=None: waited.append(t) or True
    engine.session = session
    engine.stop()
    assert session.closed == 1 and waited == [eng.QUIT_GRACE_S]
    assert armed and armed[0][0] == eng.QUIT_FORCE_EXIT_S
    assert armed[0][1]["still_working"]() is True


@pytest.mark.parametrize("at_work, ends_after", [
    ("no session yet", 3), ("nothing", 3), ("a dictation", 11), ("a reading", 11)])
def test_the_process_ends_also_when_something_never_does(monkeypatch, at_work, ends_after):
    """Three seconds after Quit. What is at work with a model gets up to eight more."""
    clock, exits, waited = [0.0], [], []

    def sleep(seconds):
        clock[0] += seconds

    def arm(*args, **kw):
        real_force_exit_after(*args, **kw, sleep=sleep, now=lambda: clock[0]).join(20)

    monkeypatch.setattr(cli, "force_exit_after", arm)
    monkeypatch.setattr(cli, "exit_now", lambda code: exits.append((code, round(clock[0]))))
    engine, _, _ = make()
    engine.session = None if at_work == "no session yet" else FakeSession(Config())
    if at_work == "a dictation":
        engine.session.state = PROCESSING
        engine.session.wait_idle = waited.append
    elif at_work == "a reading":
        engine._turn = again.Turn("a line", lambda: None)
        engine._turn.finished = types.SimpleNamespace(is_set=lambda: False, wait=waited.append)
    engine.stop()
    assert exits == [(0, ends_after)] and waited == ([8.0] if ends_after == 11 else [])


def test_stop_with_no_session_does_nothing():
    engine, _, _ = make()
    engine.stop()


# ---- loading the config ----------------------------------------------------------------------

def test_prepare_config_never_seeds_an_explicit_path(tmp_path):
    path = tmp_path / "cfg" / "config.toml"
    cfg = eng.prepare_config(path)
    assert not path.exists() and cfg.refine.backend == "basic"


def test_prepare_config_on_a_fresh_default_writes_the_starter_file():
    assert not config.DEFAULT_CONFIG_PATH.exists()
    cfg = eng.prepare_config()
    assert config.DEFAULT_CONFIG_PATH.exists()
    assert (cfg.history.history_days, cfg.history.recordings_days) == (90, 3)   # in this run too
    assert "recordings_days = 3" in config.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")


def test_prepare_config_turns_a_typo_into_a_config_error(tmp_path):
    bad = tmp_path / "c.toml"
    bad.write_text("[hotkey]\nmode = \"wiggle\"\n", encoding="utf-8")
    with pytest.raises(errors.ConfigError, match="hotkey.mode"):
        eng.prepare_config(bad)
    broken = tmp_path / "d.toml"
    broken.write_text("[hotkey\n", encoding="utf-8")
    with pytest.raises(errors.ConfigError):
        eng.prepare_config(broken)
    deep = tmp_path / "e.toml"
    deep.write_text("[hotkey]\nmode = " + "[" * 5000, encoding="utf-8")   # a RecursionError
    with pytest.raises(errors.ConfigError, match="too many brackets or dots"):
        eng.prepare_config(deep)
    dots = tmp_path / "f.toml"
    dots.write_text("[stt]\nlanguage" + ".a" * 5000 + " = 1\n", encoding="utf-8")   # another one
    with pytest.raises(errors.ConfigError, match="too many brackets or dots"):
        eng.prepare_config(dots)


@pytest.mark.skipif(os.geteuid() == 0, reason="root may open every file")
@pytest.mark.parametrize("closed", ["the file", "its folder"])
def test_prepare_config_turns_a_file_it_cannot_open_into_a_config_error(tmp_path, closed):
    """It was a PermissionError, which stopped the app at launch without a word."""
    folder = tmp_path / "sayso"
    folder.mkdir()
    path = folder / "config.toml"
    path.write_text('[hotkey]\nmode = "hold"\n', encoding="utf-8")
    shut = path if closed == "the file" else folder
    shut.chmod(0)
    try:
        with pytest.raises(errors.ConfigError) as raised:
            eng.prepare_config(path)
    finally:
        shut.chmod(0o700)
    said = errors.friendly_error(raised.value)
    assert said.title == "Sayso cannot open your settings file" and "config.toml" in said.help
    assert said.detail == "PermissionError" and str(tmp_path) not in said.help
    assert eng.prepare_config(path).hotkey.mode == "hold"


def test_prepare_config_turns_a_full_disk_at_the_first_launch_into_a_config_error(monkeypatch):
    def full(path):
        raise OSError(28, "No space left on device", str(path))

    monkeypatch.setattr(config, "seed_config", full)
    with pytest.raises(errors.ConfigError) as raised:
        eng.prepare_config()
    said = errors.friendly_error(raised.value).help
    assert "the settings folder, and check that it can be written to" in said   # there is no file yet
    assert "config.toml if it is there" in said and "the disk is not full" in said


def test_prepare_config_takes_an_old_file_that_asks_for_ollama(tmp_path):
    old = tmp_path / "c.toml"
    old.write_text('[refine]\nbackend = "ollama"\n', encoding="utf-8")
    cfg = eng.prepare_config(old)
    assert cfg.refine.backend == "basic" and cfg.ollama_removed


def test_stop_arms_the_hard_exit_even_before_a_session_exists(monkeypatch):
    armed = []
    monkeypatch.setattr(cli, "force_exit_after", lambda seconds, code, **kw: armed.append(seconds))
    engine, _, _ = make()
    engine.stop()
    assert armed == [eng.QUIT_FORCE_EXIT_S]


def test_the_run_is_marked_finished_before_the_slow_shutdown():
    seen = []
    engine, state, sessions = make()
    orig = cli.shutdown
    cli.shutdown = lambda s: seen.append(engine.running)
    try:
        engine.start()
    finally:
        cli.shutdown = orig
    assert seen == [False]


def test_start_warms_the_per_app_styles_only_when_some_are_set():
    engine, _, sessions = make(cfg=Config())
    engine.start()
    assert sessions[0].styles.warmed == 0
    base = Config()
    with_apps = dataclasses.replace(base, refine=dataclasses.replace(
        base.refine, apps={"com.example.Notes": "clean"}))
    engine, _, sessions = make(cfg=with_apps)
    engine.start()
    assert sessions[0].styles.warmed == 1


def test_switching_to_smart_loads_its_model_off_the_main_thread_and_frees_the_old_refiner(monkeypatch):
    started, closed = [], []

    class Old(FakeRefiner):
        def close(self):
            closed.append(1)

    class SmartLike:
        name = "smart"
        warmed = 0

        def warmup(self, timeout_s=None):
            SmartLike.warmed += 1
            return 0.0

    import sayso.factories as factories
    monkeypatch.setattr(factories, "make_refiner", lambda cfg: SmartLike())
    engine = eng.Engine(AppState(), load_cfg=Config, run_async=started.append)
    engine.session = FakeSession(Config())
    engine.session.refiner = Old()
    smart = dataclasses.replace(Config(), refine=dataclasses.replace(Config().refine, backend="smart"))
    engine.apply_refine_backend(smart)   # Basic, the session's tier, to Smart
    assert engine.session.refiner.name == "smart"
    # the close and the warm-up are both queued for a worker, neither ran on this thread
    assert closed == [] and SmartLike.warmed == 0 and len(started) == 2
    for job in started:
        job()
    assert closed == [1] and SmartLike.warmed == 1


def test_a_refine_setting_the_refiner_is_not_built_from_keeps_the_running_refiner():
    started = []
    engine = eng.Engine(AppState(), load_cfg=Config, run_async=started.append)
    engine.session = FakeSession(Config())
    running = engine.session.refiner
    for change in ({"hindi_script": "roman"}, {"mode": "formal"},
                   {"apps": (("com.kavyalabs.notes", "formal"),)}):
        cfg = dataclasses.replace(Config(), refine=dataclasses.replace(Config().refine, **change))
        engine.apply_refine_backend(cfg)
        assert engine.session.refiner is running and started == []
        assert engine.session.cfg.refine == cfg.refine
    model = dataclasses.replace(Config(), refine=dataclasses.replace(Config().refine,
                                                                      basic_keep=("matlab",)))
    engine.apply_refine_backend(model)   # something the refiner is built from
    assert engine.session.refiner is not running


def test_only_transcribe_while_talking_reaches_the_running_session_from_the_speech_settings():
    engine = eng.Engine(AppState(), load_cfg=Config, run_async=lambda fn: None)
    saved = dataclasses.replace(Config(), stt=dataclasses.replace(
        Config().stt, transcribe_while_talking=True, backend="remote",
        remote_url="https://speech.kavyalabs.example", language="en"))
    engine.apply_transcribe_while_talking(saved)     # nothing runs: the next start reads the file
    assert engine.cfg is None
    engine.cfg = Config()
    engine.session, _ = real_session(cfg=Config())
    engine.apply_transcribe_while_talking(saved)
    want = dataclasses.replace(Config(), stt=dataclasses.replace(
        Config().stt, transcribe_while_talking=True))
    assert engine.cfg == want and engine.session.cfg == want
    engine.apply_transcribe_while_talking(Config())
    assert engine.cfg == engine.session.cfg == Config()


def test_the_app_gives_its_session_use_original_with_the_text_field():
    """Only the menu bar app can ask for the original, so only its session keeps the last paste
    and notes the field it went to (a Session on its own, as `sayso run` builds, keeps nothing).
    Building the field asks macOS nothing."""
    from sayso.axfield import AXField
    from sayso.original import UseOriginal

    built = []

    def build(c, on_record=None):
        s = FakeSession(c, on_record)
        s.originals = None   # as Session leaves it
        built.append(s)
        return s

    engine, _, _ = make(build=build)
    engine.start()
    assert isinstance(built[0].originals, UseOriginal)
    assert isinstance(built[0].originals.field, AXField)
    # A terminal in front only copies: the front app comes from the injector's own reader.
    from sayso import inject, original

    assert built[0].originals._front_app is inject.front_app_bundle_id
    assert built[0].originals._clock is original.clock_with_sleep
    assert built[0].originals._mark == built[0].history.mark   # so that a wipe ends it


def test_a_use_original_already_given_is_kept():
    from sayso.original import UseOriginal

    mine, built = UseOriginal(), []

    def build(c, on_record=None):
        s = FakeSession(c, on_record)
        s.originals = mine
        built.append(s)
        return s

    engine, _, _ = make(build=build)
    engine.start()
    assert built[0].originals is mine and mine.field is None


# ---- where a paste went ------------------------------------------------------------------------

def test_the_app_hears_where_a_paste_went_beside_the_paste(monkeypatch):
    """The session tells the app which process the field belongs to. Which app that is means asking
    the app once more, so neither the paste nor its record waits for it. A Session on its own, as
    `sayso run` builds, tells nobody and so asks nothing."""
    from types import SimpleNamespace

    from sayso import pasted_in

    asked, waiting = [], []
    monkeypatch.setattr(pasted_in, "app_of", lambda pid: asked.append(pid) or 77)

    injector = SimpleNamespace(on_paste=None)

    def build(c, on_record=None):
        s = FakeSession(c, on_record)
        s.injector = injector
        return s

    engine, state, _ = make(build=build)
    engine.start()
    engine._run_async = waiting.append
    shows = [True]
    engine.bar_shows = lambda: shows[0]
    pasted = {"status": "ok", "refined": "Meera ko call karo.", "injected": True}
    injector.on_paste(4321)
    assert asked == [] and len(waiting) == 1
    state.observe_record(pasted)
    before = state.outcome()
    assert before.app == 0 and before.asking
    waiting.pop()()
    assert asked == [4321] and state.outcome() == dataclasses.replace(before, app=77, asking=False)
    injector.on_paste(None)               # the field did not say: nothing to ask
    state.observe_record(pasted)
    assert waiting == [] and state.outcome().app == 0 and not state.outcome().asking
    shows[0] = False                      # the bar is off: nobody would see the name
    injector.on_paste(4321)
    state.observe_record(pasted)
    assert waiting == [] and asked == [4321]
    assert state.outcome().app == 0 and not state.outcome().asking


def test_an_engine_that_no_bar_belongs_to_asks_nothing():
    assert make()[0].bar_shows() is False


def test_the_app_a_paste_went_to_is_on_the_bar_and_nowhere_else(monkeypatch, tmp_path, capfd):
    """One whole dictation through the real injector, history and counts. The name is asked for
    when the bar shows the result, and is in no file, no output and nothing the menu reads."""
    import json

    from sayso import fixcounts, pasted_in
    from sayso.app import bar_model as bm
    from sayso.history import History
    from sayso.inject import Focus, Injector
    from test_inject import FakeClipboard, FakePaster

    name, number = "Kavya Mail", 987654
    monkeypatch.setattr(pasted_in, "app_of", lambda pid: number if pid == 4321 else 0)
    history = History(tmp_path / "history.jsonl")
    clipboard = FakeClipboard()
    injector = Injector(clipboard, FakePaster(clipboard), restore_clipboard=False,
                        paste_delay_ms=0, focus=lambda: Focus(True, 9, 4321))

    def build(cfg, on_record=None):
        return real_session(cfg=cfg, history=history, injector=injector, on_record=on_record)[0]

    def dictate(chord, mode, session):
        session.start_recording()
        session.stop_recording()

    cfg = Config()
    cfg = dataclasses.replace(cfg, history=dataclasses.replace(
        cfg.history, path=tmp_path / "history.jsonl"))
    engine, state, _ = make(build=build, hotkey=dictate, cfg=cfg)
    engine.bar_shows = lambda: True
    model = bm.BarModel(app_name={number: name}.get)
    model.update(bm.BarInput(ready=True, outcome=state.outcome()), 0.0)
    engine.start()
    assert injector.paster.pasted and state.outcome().app == number
    view = model.update(bm.BarInput(ready=True, outcome=state.outcome()), 1.0)
    assert view.label == "Pasted in Kavya Mail"

    [record] = [json.loads(x) for x in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert record["status"] == "ok" and record["injected"] is True
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert fixcounts.path_for(cfg) in files
    for text in [p.read_text(encoding="utf-8", errors="replace") for p in files] + [
            repr(state.snapshot()), *capfd.readouterr()]:
        assert "Kavya" not in text and str(number) not in text and "4321" not in text


# ---- history turned off after Sayso stopped by itself -------------------------------------------

def test_off_reaches_a_dictation_that_was_in_hand_when_sayso_stopped(tmp_path):
    """The shortcut listener fails while a dictation is being turned into text, and only then the
    person turns history off. That dictation leaves no line and no recording."""
    history = History(tmp_path / "history.jsonl", keep_audio_days=3)
    working, go_on = threading.Event(), threading.Event()

    class Slow(FakeTranscriber):
        def transcribe(self, *args, **kw):
            working.set()
            assert go_on.wait(10)
            return super().transcribe(*args, **kw)

    def build_session(cfg, on_record=None):
        session, _ = real_session(cfg=cfg, on_record=on_record, transcriber=Slow(), history=history)
        session.refiner.warmup = session.transcriber.warmup = lambda: 0.0
        session.recorder.prepare = lambda: None
        return session

    workers = []

    def listen(chord, mode, session):
        workers.append(threading.Thread(
            target=session.process_audio, args=(np.zeros(16000, dtype=np.float32),)))
        workers[0].start()
        assert working.wait(10)
        raise RuntimeError("the listener ended")

    engine, state, _ = make(hotkey=listen, build=build_session)
    engine.start()
    assert engine.session is None and state.snapshot().error is not None
    assert len(list(history.audio_dir.iterdir())) == 1
    off = dataclasses.replace(Config().history, enabled=False)
    engine.apply_history(dataclasses.replace(Config(), history=off))
    go_on.set()
    workers[0].join(10)
    assert not history.path.exists() and list(history.audio_dir.iterdir()) == []


def test_a_new_start_after_that_still_leaves_the_choice_to_both():
    engine, _, sessions = make()
    engine.start()
    engine.start()
    first, second = (s.history for s in sessions)
    engine.session = sessions[1]   # as while it runs
    engine._ended_history = first
    off = dataclasses.replace(Config().history, enabled=False)
    engine.apply_history(dataclasses.replace(Config(), history=off))
    assert first.enabled is False and second.enabled is False
