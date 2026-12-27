"""The Sayso window against the real Engine: the restart notes and the privacy line follow what the
running session was started with, a clean-up change, which reaches the running session at once, does
not wipe that out, and a choice made while Sayso starts is the one that runs."""
import dataclasses
import threading
import time

import numpy as np
import pytest

import fakes
from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource, run_now
from fakes import FakeInjector, FakeRefiner, FakeSounds
from live_fakes import SR, PieceTranscriber, install_vad
from test_app_engine import FakeHistory, FakeSession
from test_home_actions import FakeSmart, saved
from test_live import LiveRecorder
from test_smart_refiner import FakeLlama
from sayso import cli, config, factories, fixcounts, vocabulary
from sayso.app import controller as ctl, engine as eng, errors, menu_model as mm, settings
from sayso.app.home import dictionary, model as m, text as t
from sayso.app.home.home import Home
from sayso.app.state import AppState
from sayso.config import Config
from sayso.names import load_name_corrector
from sayso.pipeline import finalize
from sayso.refine import smart as smart_mod, smart_model
from sayso.session import Session

SERVER = "https://speech.kavyalabs.example"


def window(engine, load_cfg):
    """The Sayso window and the controller around `engine`, with every permission given."""
    perms = FakePermissions()
    perms.grant_all()
    app = ctl.AppController(FakeShell(), state=engine.state, engine=engine, permissions=perms,
                            login=FakeLogin(), smart=FakeSmart(), load_cfg=load_cfg,
                            run_async=run_now, guide_seen=lambda: True,
                            mark_guide_seen=lambda: None,
                            model_source=lambda c: FakeSource(present=True))
    return Home(app), app


def wait_until_ready(engine):
    deadline = time.monotonic() + 5
    while engine.session is None or engine.state.snapshot().phase != "ready":
        assert engine.state.snapshot().error is None
        assert time.monotonic() < deadline, "the engine did not start"
        time.sleep(0.01)


@pytest.fixture
def running(tmp_path):
    """A started Engine whose hotkey loop waits until the test ends, in an AppController."""
    started = []

    def start(cfg, build=FakeSession):
        cfg = dataclasses.replace(cfg, history=dataclasses.replace(
            cfg.history, path=tmp_path / "history.jsonl"),
            stt=dataclasses.replace(cfg.stt, vocabulary_path=tmp_path / "vocabulary.txt"))
        stop = threading.Event()
        engine = eng.Engine(AppState(), load_cfg=lambda: cfg,
                            build_session=lambda c, on_record=None: build(c, on_record),
                            run_hotkey_loop=lambda chord, mode, session: stop.wait(10),
                            free_ram_gb=lambda: 99.0,
                            run_async=lambda fn: threading.Thread(target=fn, daemon=True).start())
        home, app = window(engine, lambda: cfg)
        started.append((engine, stop))
        engine.start()
        wait_until_ready(engine)
        return home, app, engine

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


# ---- a choice made while Sayso starts --------------------------------------------------------------

# The session is built from the settings as they were, then the engine looks at the files again.
# When the click comes:
STARTER_WORDS = "while the very first start writes the starter words"
BEFORE = "before the session is there"
WRITTEN_LATE = "before the session is there, and saved only after the engine looked again"
SETTINGS_READ = "while the engine looks at the settings again"
LOCK_BACK = "as soon as the engine gives its lock back"
WORDS_READ = "while it looks at the words again"
AFTER = "after that"


@pytest.fixture
def starting(monkeypatch):
    """Sayso from its start: the real window, controller, engine, session and files, with no
    microphone and a made-up speech model. `choose(home, app)` is one click, made on a thread of
    its own at the moment `when`. Returns the window, the controller and the session once Sayso is
    ready."""
    install_vad(monkeypatch)
    stop, looked_again, threads = threading.Event(), threading.Event(), []

    def thread(fn):
        one = threading.Thread(target=fn, daemon=True)
        threads.append(one)
        one.start()
        return one

    def start(choose=None, when=None, typed=""):
        config.DEFAULT_CONFIG_PATH.write_text(typed, encoding="utf-8")
        clicks = []

        def moment(name):
            if name == AFTER:
                looked_again.set()
            if choose is not None and not clicks and \
                    name == (BEFORE if when == WRITTEN_LATE else when):
                clicks.append(None)   # now, not after the start: the click itself comes by here
                clicks[0] = thread(lambda: choose(home, app))
                # At these three, nothing holds the click up. At the other moments it waits for the
                # engine, which has to go on.
                clicks[0].join(5 if when in (BEFORE, LOCK_BACK, AFTER) else 0.1)

        def save(*args, only_check=False, _real=settings.set_config_value):
            assert only_check or when != WRITTEN_LATE or looked_again.wait(5)
            _real(*args, only_check=only_check)

        def read_settings():
            cfg = eng.prepare_config()
            if engine.session is not None:
                moment(SETTINGS_READ)
            return cfg

        def read_words(path, _real=dictionary.parse_vocabulary):
            words = _real(path)
            if engine.session is not None:
                moment(WORDS_READ)
            return words

        class StarterWords(tuple):
            """Read after the look for the file, and before it is written."""

            def __iter__(self):
                moment(STARTER_WORDS)
                return super().__iter__()

        class Lock:
            """The engine's. A click can come in as soon as the engine gives it back, so it has to
            keep it until the session has everything that was read."""

            def __init__(self):
                self.real, self.held = threading.RLock(), 0

            def __enter__(self):
                self.real.acquire()
                self.held += 1

            def __exit__(self, *exc):
                self.held -= 1
                free = not self.held
                self.real.release()
                if free and engine.session is not None:
                    moment(LOCK_BACK)

        class Transcriber(PieceTranscriber):
            def warmup(self):
                moment(AFTER)
                return 0.0

        def build(cfg, on_record=None):
            sounds = cli.Sounds(lambda name: None, enabled=cfg.audio.sound_effects)
            session, _ = fakes.build(cfg=cfg, on_record=on_record,
                                     transcriber=Transcriber(odd=False),
                                     refiner=factories.make_refiner(cfg), sounds=sounds,
                                     history=cli.make_history(cfg),
                                     names=load_name_corrector(cfg.stt.vocabulary_path))
            moment(BEFORE)
            return session

        monkeypatch.setattr(settings, "set_config_value", save)
        monkeypatch.setattr(dictionary, "parse_vocabulary", read_words)
        monkeypatch.setattr(vocabulary, "SEED_ENTRIES", StarterWords(vocabulary.SEED_ENTRIES))
        engine = eng.Engine(AppState(), load_cfg=read_settings, build_session=build,
                            run_hotkey_loop=lambda chord, mode, session: stop.wait(10),
                            free_ram_gb=lambda: 99.0, run_async=thread)
        engine._choices_lock = Lock()
        home, app = window(engine, eng.prepare_config)
        engine.start()
        wait_until_ready(engine)
        if choose is not None:
            assert clicks, f"Sayso never came to: {when}"
            clicks[0].join(5)
        return home, app, engine.session

    yield start
    stop.set()
    looked_again.set()
    for one in threads:
        one.join(5)


# Each click, what runs then, and the settings file before it (when it is not empty).
CHOICES = {
    "history off": (lambda home, app: home.act(m.A_HISTORY, "off"),
                    lambda app, s: s.history.enabled, False),
    "history back on for 30 days": (lambda home, app: home.act(m.A_HISTORY, "30"),
                                    lambda app, s: (s.history.enabled, s.history.history_days),
                                    (True, 30), "[history]\nenabled = false\n"),
    "clean-up off": (lambda home, app: home.act(m.A_STRENGTH, "off"),
                     lambda app, s: (s.cfg.refine.strength, s.refiner.name), ("off", "none")),
    "clean-up back on": (lambda home, app: home.act(m.A_STRENGTH, "light"),
                         lambda app, s: (s.cfg.refine.strength, s.refiner.name),
                         ("light", "basic"), "[refine]\nstrength = \"off\"\n"),
    "Smart in the menu": (lambda home, app: app.handle(mm.ACT_TIER + "smart"),
                          lambda app, s: s.refiner.name, "smart"),
    "Language display": (lambda home, app: home.act(m.A_SCRIPT, "roman"),
                         lambda app, s: s.cfg.refine.hindi_script, "roman"),
    "sound effects off": (lambda home, app: home.act(m.A_SOUNDS, False),
                          lambda app, s: s.sounds.enabled, False),
    "transcribe while talking on": (lambda home, app: home.act(m.A_TALKING, True),
                                    lambda app, s: (s.live is not None,
                                                    app.engine.cfg.stt.transcribe_while_talking),
                                    (True, True)),
    "transcribe while talking off": (lambda home, app: home.act(m.A_TALKING, False),
                                     lambda app, s: (s.live is not None,
                                                     app.engine.cfg.stt.transcribe_while_talking),
                                     (False, False),
                                     "[stt]\ntranscribe_while_talking = true\n"),
    "a new word": (lambda home, app: home.act(m.A_ADD, "Koramangala"),
                   lambda app, s: "Koramangala" in s.transcriber.initial_prompt, True),
    "no Use Original shortcut": (lambda home, app: home.act(m.A_ORIGINAL_KEY, "off"),
                                 lambda app, s: app.shortcut_wanted(), ""),
}


@pytest.mark.parametrize("when", [BEFORE, WRITTEN_LATE, SETTINGS_READ, LOCK_BACK, WORDS_READ,
                                  AFTER])
@pytest.mark.parametrize("name", CHOICES)
def test_a_choice_made_while_sayso_starts_is_the_one_that_runs(starting, name, when):
    """It was saved and the window showed it, but there was no session yet to give it to, and the
    session was built from the settings before it: it waited for the next start, and nothing said
    so."""
    choose, runs, wanted, *typed = CHOICES[name]
    home, app, session = starting(choose, when, *typed)
    assert runs(app, session) == wanted
    assert app.shell.events == []


@pytest.mark.parametrize("name", CHOICES)
def test_without_the_click_something_else_runs(starting, name):
    """So the test above cannot pass by itself."""
    _, runs, wanted, *typed = CHOICES[name]
    home, app, session = starting(None, None, *typed)
    assert runs(app, session) != wanted


def test_a_word_added_while_the_starter_words_are_written_stays(starting):
    """The very first start writes them. It wrote them over a word that was added meanwhile."""
    home, app, session = starting(CHOICES["a new word"][0], STARTER_WORDS)
    assert vocabulary.load_vocabulary(session.cfg.stt.vocabulary_path) == \
        [*vocabulary.SEED_ENTRIES, "Koramangala"]
    assert "Koramangala" in session.transcriber.initial_prompt


def dictate(session):
    """One dictation of two seconds. Returns how many lines and recordings are saved after it, and
    how many pastes the said-again count has."""
    session.toggle()
    session.toggle()
    path = session.cfg.history.path
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return len(lines), len(list(path.parent.glob("**/*.wav"))), \
        fixcounts.for_config(session.cfg).this_week()["pasted"]


def test_history_off_while_sayso_starts_saves_nothing_and_counts_nothing(starting):
    home, app, session = starting(lambda home, app: home.act(m.A_HISTORY, "off"), BEFORE)
    assert saved()["history"]["enabled"] is False and not app.cfg.history.enabled
    assert dictate(session) == (0, 0, 0)


def test_with_history_on_the_same_dictation_is_saved_and_counted(starting):
    home, app, session = starting()
    assert dictate(session) == (1, 1, 1)


def test_keep_forever_chosen_while_sayso_starts_deletes_no_old_line(starting):
    """A start deletes the lines that are older than the days in the settings. It did that by the
    days from before the click."""
    path = Config().history.path
    path.parent.mkdir(parents=True, exist_ok=True)
    line = '{"ts": "2020-01-01T00:00:00+00:00", "status": "ok"}\n'
    path.write_text(line, encoding="utf-8")
    starting(lambda home, app: home.act(m.A_HISTORY, "forever"), BEFORE,
             "[history]\nhistory_days = 30\n")
    assert path.read_text(encoding="utf-8") == line


# ---- Try Again -------------------------------------------------------------------------------------

def test_try_again_after_a_failed_dictation_only_clears_the_message(starting):
    """Sayso still runs, and it said that it was stopping. It also read the settings file, which
    the running session does not follow: the window then showed settings that did not run."""
    home, app, session = starting()
    before = app.cfg
    config.DEFAULT_CONFIG_PATH.write_text("[history]\nhistory_days = 30\n", encoding="utf-8")
    session.on_record({"status": "error", "error": "Error querying device -1"})
    assert app.state.snapshot().error.kind == errors.MIC_MISSING
    app.handle(mm.ACT_FIX_PREFIX + errors.ACTION_RETRY)
    snap = app.state.snapshot()
    assert snap.error is None and snap.phase == "ready"
    assert app.shell.events == [] and app.cfg is before and app.engine.session is session


def test_try_again_after_an_edit_by_hand_leaves_the_talking_switch_as_sayso_runs(starting):
    """Sayso runs in English, where the switch can do nothing. The file says Hindi now, but only
    the next start reads it."""
    home, app, session = starting(typed='[stt]\nlanguage = "en"\n')
    config.DEFAULT_CONFIG_PATH.write_text('[stt]\nlanguage = "hi"\n', encoding="utf-8")
    session.on_record({"status": "error", "error": "Error querying device -1"})
    app.handle(mm.ACT_RETRY)
    row = rows(home)["talking"]
    assert row.note == t.TALKING_RULED_OUT["language"] and not row.switch.enabled
