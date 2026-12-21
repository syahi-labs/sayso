import threading

import numpy as np
import pytest

from sayso import sounds as sounds_mod
from sayso.sounds import _SOUNDS, NullSounds, Sounds, SystemSoundPlayer
from sayso.sounds import default_player as real_default_player   # before conftest patches it


def test_two_soft_cues_per_dictation_and_no_done_cue():
    played = []
    s = Sounds(player=played.append)
    s.start(); s.stop(); s.done()
    assert played == [_SOUNDS["start"], _SOUNDS["stop"]]
    assert "done" not in _SOUNDS
    assert all(p.startswith("/System/Library/Sounds/") and p.endswith(".aiff")
               for p in _SOUNDS.values())


def test_the_error_cue_plays_at_once():
    played = []
    Sounds(player=played.append).error()
    assert played == [_SOUNDS["error"]]


def test_the_sounds_are_loaded_once_up_front():
    class Player(list):
        loaded = []

        def load(self, path):
            self.loaded.append(path)
            return True

    p = Player()
    Sounds(player=p)
    assert sorted(p.loaded) == sorted(_SOUNDS.values())


def test_the_switch_silences_every_cue_and_can_be_flipped_live():
    played = []
    s = Sounds(player=played.append, enabled=False)
    s.start(); s.stop(); s.error(); s.warn()
    assert played == [] and not s.enabled
    s.set_enabled(True)
    s.start()
    assert played == [_SOUNDS["start"]] and s.enabled


def test_a_player_that_raises_oserror_is_swallowed():
    """A cue is cosmetic. If a failure reached the session it would take the state machine down
    with it."""
    calls = []

    def broken(path):
        calls.append(path)
        raise OSError(24, "Too many open files")

    s = Sounds(player=broken)
    s.start(); s.stop(); s.error(); s.warn()
    assert len(calls) == 4


def test_a_player_that_raises_something_else_is_not_swallowed_here():
    """Only OSError is a cue-layer concern. Anything else is a bug worth surfacing, and the
    session guards its own calls."""
    def broken(path):
        raise RuntimeError("unexpected")

    with pytest.raises(RuntimeError):
        Sounds(player=broken).start()


def test_null_sounds_is_silent_and_total():
    n = NullSounds()
    for cue in (n.start, n.stop, n.done, n.error, n.warn, n.busy):
        assert cue() is None


def test_the_cap_warning_cue_is_its_own_sound():
    played = []
    Sounds(player=played.append).warn()
    assert played == [_SOUNDS["warn"]]
    assert _SOUNDS["warn"] not in [v for k, v in _SOUNDS.items() if k != "warn"]


def test_the_busy_cue_is_its_own_sound_and_obeys_the_switch():
    """Review N5: a dropped press used to borrow the cap warning."""
    played = []
    s = Sounds(player=played.append)
    s.busy()
    assert played == [_SOUNDS["busy"]]
    assert _SOUNDS["busy"] not in [v for k, v in _SOUNDS.items() if k != "busy"]
    s.set_enabled(False)
    s.busy()
    assert played == [_SOUNDS["busy"]]


def test_a_busy_press_in_a_real_session_plays_the_busy_cue():
    from fakes import build

    played = []
    session, _ = build(sounds=Sounds(player=played.append))
    session.busy_press()
    assert played == [_SOUNDS["busy"]]


# ---- no speech, no error cue ------------------------------------------------------------------

def real_session(audio_seconds, transcriber=None, history=None, enabled=True):
    from fakes import FakeHistory, FakeInjector, FakeRecorder, FakeRefiner, FakeTranscriber
    from sayso.config import Config
    from sayso.session import Session

    played = []
    s = Sounds(player=played.append, enabled=enabled)
    audio = np.zeros(int(16000 * audio_seconds), dtype=np.float32)
    sess = Session(Config(), FakeRecorder(audio), transcriber or FakeTranscriber(),
                   FakeRefiner(), FakeInjector(), history or FakeHistory(), s,
                   run_async=lambda fn: fn())
    return sess, played


def test_a_real_session_stays_silent_on_a_too_short_press_and_cues_a_failure():
    """End to end through the real Session: the cue is decided from the dictation's result."""
    from fakes import FakeTranscriber

    sess, played = real_session(0.1)             # an accidental tap: shorter than min_seconds
    assert sess.process_audio(np.zeros(1600, dtype=np.float32))["status"] == "empty"
    assert played == []

    sess, played = real_session(2.0, FakeTranscriber(text="   "))   # heard, but no words
    assert sess.process_audio(np.zeros(32000, dtype=np.float32))["status"] == "empty"
    assert played == []

    class Broken(FakeTranscriber):
        def transcribe(self, *a, **kw):
            raise RuntimeError("decoder fell over")

    sess, played = real_session(2.0, Broken())
    sess.process_audio(np.zeros(32000, dtype=np.float32))
    assert played == [_SOUNDS["error"]]


def test_no_speech_stays_silent_however_slow_the_history_write_is():
    """The cue no longer waits on the history write (which can wait 2 s for its lock): the
    session decides it from the result before it records anything."""
    import time

    from fakes import FakeHistory

    class SlowHistory(FakeHistory):
        def append(self, r):
            time.sleep(0.3)
            super().append(r)

    history = SlowHistory()
    sess, played = real_session(0.1, history=history)
    sess.process_audio(np.zeros(1600, dtype=np.float32), save_audio=False)
    time.sleep(0.1)
    assert played == [] and history.records[0]["status"] == "empty"


def test_with_sound_effects_off_a_failure_starts_no_thread_and_plays_nothing():
    played = []
    s = Sounds(player=played.append, enabled=False)
    before = threading.active_count()
    s.error()
    assert played == [] and threading.active_count() == before


def test_build_session_wires_the_switch_and_no_speech_stays_silent(tmp_path, monkeypatch):
    """What a merge of cli.build_session must keep: the Sound Effects setting reaches the
    session's cues, and a dictation that heard no speech makes no sound."""
    import dataclasses

    from conftest import SilentPlayer
    from sayso import cli
    from sayso.config import Config

    players = []
    monkeypatch.setattr(sounds_mod, "default_player",
                        lambda: players.append(SilentPlayer()) or players[-1])
    cfg = Config()
    cfg = dataclasses.replace(cfg, history=dataclasses.replace(
        cfg.history, path=tmp_path / "history.jsonl"))
    off = dataclasses.replace(cfg, audio=dataclasses.replace(cfg.audio, sound_effects=False))
    seen = []
    session = cli.build_session(off, injector=cli.PrintInjector(), on_record=seen.append)
    assert isinstance(session.sounds, Sounds) and not session.sounds.enabled

    session = cli.build_session(cfg, injector=cli.PrintInjector(), on_record=seen.append)
    assert session.sounds.enabled
    rec = session.process_audio(np.zeros(1600, dtype=np.float32), save_audio=False)
    assert rec["status"] == "empty" and players[-1].played == []
    assert seen[-1]["status"] == "empty"        # the caller's on_record still gets every record
    session.sounds.error()
    assert players[-1].played == [_SOUNDS["error"]]   # and the cues are live


def test_one_player_per_process_freed_at_exit(monkeypatch):
    """Every Try Again builds a new Sounds; the system sounds must be registered only once."""
    made, at_exit = [], []

    class Player:
        def __init__(self):
            made.append(self)

        def close(self):
            pass

    monkeypatch.setattr(sounds_mod, "SystemSoundPlayer", Player)
    monkeypatch.setattr(sounds_mod.atexit, "register", at_exit.append)
    real_default_player.cache_clear()
    try:
        first, second = real_default_player(), real_default_player()
    finally:
        real_default_player.cache_clear()
    assert first is second and len(made) == 1
    assert at_exit == [first.close]


# ---- the System Sound Services player ---------------------------------------------------------

class FakeCF:
    def __init__(self):
        self.released = []

    def CFURLCreateFromFileSystemRepresentation(self, alloc, raw, length, is_dir):
        assert alloc is None and length == len(raw) and is_dir is False
        return 1234

    def CFRelease(self, ref):
        self.released.append(ref)


class FakeAT:
    def __init__(self, status=0):
        self.status, self.created, self.played = status, 0, []

    def AudioServicesCreateSystemSoundID(self, url, out):
        self.created += 1
        out._obj.value = 40 + self.created
        return self.status

    def AudioServicesPlaySystemSound(self, sound_id):
        self.played.append(sound_id)

    def AudioServicesDisposeSystemSoundID(self, sound_id):
        self.disposed = getattr(self, "disposed", []) + [sound_id]
        return 0


def test_the_player_loads_each_file_once_and_plays_by_id():
    at, cf = FakeAT(), FakeCF()
    p = SystemSoundPlayer(lambda: (at, cf))
    assert p.available and p.load("/System/Library/Sounds/Tink.aiff")
    assert p.load("/System/Library/Sounds/Tink.aiff") and at.created == 1
    assert cf.released == [1234]                 # the URL is not leaked
    p("/System/Library/Sounds/Tink.aiff")
    p("/System/Library/Sounds/Tink.aiff")
    assert at.played == [41, 41]


def test_a_file_that_will_not_load_is_silence():
    at = FakeAT(status=-1)
    p = SystemSoundPlayer(lambda: (at, FakeCF()))
    assert not p.load("/nowhere.aiff")
    p("/nowhere.aiff")
    assert at.played == []


def test_a_missing_framework_is_silence_not_a_crash():
    def no_framework():
        raise OSError("image not found")

    p = SystemSoundPlayer(no_framework)
    assert not p.available and not p.load("/System/Library/Sounds/Tink.aiff")
    p("/System/Library/Sounds/Tink.aiff")       # must not raise


def test_no_cue_starts_a_process(monkeypatch):
    import subprocess

    def no_process(*a, **kw):
        raise AssertionError("a cue started a process")

    monkeypatch.setattr(subprocess, "Popen", no_process)
    at = FakeAT()
    s = Sounds(player=SystemSoundPlayer(lambda: (at, FakeCF())))
    s.start(); s.stop(); s.error(); s.warn()
    assert len(at.played) == 4


def test_close_frees_every_sound_and_a_later_cue_registers_again():
    at = FakeAT()
    p = SystemSoundPlayer(lambda: (at, FakeCF()))
    p.load("/System/Library/Sounds/Tink.aiff")
    p.load("/System/Library/Sounds/Pop.aiff")
    p.close()
    assert sorted(at.disposed) == [41, 42]
    p.close()                                    # twice is fine
    assert sorted(at.disposed) == [41, 42]
    p("/System/Library/Sounds/Tink.aiff")
    assert at.played == [43]


def test_a_cue_racing_close_never_raises():
    """close() runs at exit while a pipeline thread may still cue: silence, never a KeyError
    into the session."""
    at = FakeAT()
    p = SystemSoundPlayer(lambda: (at, FakeCF()))
    s = Sounds(player=p)
    errors, stop = [], threading.Event()

    def cue():
        while not stop.is_set():
            try:
                s.start(); s.error()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

    def close():
        while not stop.is_set():
            p.close()

    threads = [threading.Thread(target=cue) for _ in range(4)] + \
              [threading.Thread(target=close) for _ in range(2)]
    import sys

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)   # switch threads as often as possible, to open the window
    try:
        for t in threads:
            t.start()
        threading.Event().wait(1.0)
        stop.set()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)
    assert errors == []
