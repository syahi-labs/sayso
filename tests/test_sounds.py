import threading

import numpy as np
import pytest

from sayso import sounds as sounds_mod
from sayso.sounds import _SOUNDS, NullSounds, Sounds, SystemSoundPlayer


def test_two_soft_cues_per_dictation_and_no_done_cue():
    played = []
    s = Sounds(player=played.append)
    s.start(); s.stop(); s.done()
    assert played == [_SOUNDS["start"], _SOUNDS["stop"]]
    assert "done" not in _SOUNDS
    assert all(p.startswith("/System/Library/Sounds/") and p.endswith(".aiff")
               for p in _SOUNDS.values())


def test_without_watching_records_the_error_cue_plays_at_once():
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
    for cue in (n.start, n.stop, n.done, n.error, n.warn):
        assert cue() is None


def test_the_cap_warning_cue_is_its_own_sound():
    played = []
    Sounds(player=played.append).warn()
    assert played == [_SOUNDS["warn"]]
    assert _SOUNDS["warn"] not in [v for k, v in _SOUNDS.items() if k != "warn"]


# ---- no speech, no error cue ------------------------------------------------------------------

def watched():
    played, seen = [], []
    s = Sounds(player=played.append)
    return s, s.watching(seen.append), played, seen


def test_no_speech_detected_makes_no_sound():
    s, on_record, played, seen = watched()
    s.error()                                    # the session cues, then records
    on_record({"status": "empty"})
    assert played == [] and seen == [{"status": "empty"}]


@pytest.mark.parametrize("status", ["error", "cancelled", "low_confidence"])
def test_a_real_failure_still_plays_the_error_cue_when_its_record_lands(status):
    s, on_record, played, seen = watched()
    s.error()
    on_record({"status": status})
    assert played == [_SOUNDS["error"]] and seen == [{"status": status}]


def test_a_record_with_no_cue_before_it_plays_nothing():
    s, on_record, played, _ = watched()
    on_record({"status": "error"})
    on_record({"status": "ok"})
    assert played == []


def test_an_error_cue_no_record_follows_still_plays(monkeypatch):
    monkeypatch.setattr(sounds_mod, "ERROR_SETTLE_S", 0.01)
    s, _on_record, played, _ = watched()
    s.error()
    for _ in range(200):
        if played:
            break
        threading.Event().wait(0.01)
    assert played == [_SOUNDS["error"]]


def test_a_record_on_another_thread_does_not_settle_this_threads_cue(monkeypatch):
    monkeypatch.setattr(sounds_mod, "ERROR_SETTLE_S", 0.01)
    s, on_record, played, _ = watched()
    s.error()
    t = threading.Thread(target=on_record, args=({"status": "empty"},))
    t.start(); t.join()
    for _ in range(200):
        if played:
            break
        threading.Event().wait(0.01)
    assert played == [_SOUNDS["error"]]   # the other thread's silence did not swallow it


def test_two_unexplained_cues_on_one_thread_both_play(monkeypatch):
    monkeypatch.setattr(sounds_mod, "ERROR_SETTLE_S", 5.0)
    s, on_record, played, _ = watched()
    s.error()
    s.error()                                    # the first is played as the second arrives
    on_record({"status": "error"})
    assert played == [_SOUNDS["error"], _SOUNDS["error"]]


def test_the_record_is_handed_on_even_if_the_cue_fails():
    def broken(path):
        raise RuntimeError("no audio")

    seen = []
    s = Sounds(player=broken)
    on_record = s.watching(seen.append)
    s.error()
    on_record({"status": "error"})
    assert seen == [{"status": "error"}]


def test_a_real_session_stays_silent_on_a_too_short_press_and_cues_a_failure():
    """End to end through the real Session: the cue, the record and the order they come in."""
    from fakes import FakeHistory, FakeInjector, FakeRecorder, FakeRefiner, FakeTranscriber
    from sayso.config import Config
    from sayso.session import Session

    def session(audio_seconds, transcriber=None):
        played = []
        s = Sounds(player=played.append)
        audio = np.zeros(int(16000 * audio_seconds), dtype=np.float32)
        sess = Session(Config(), FakeRecorder(audio), transcriber or FakeTranscriber(),
                       FakeRefiner(), FakeInjector(), FakeHistory(), s,
                       on_record=s.watching(None), run_async=lambda fn: fn())
        return sess, played

    sess, played = session(0.1)                  # an accidental tap: shorter than min_seconds
    sess.process_audio(np.zeros(1600, dtype=np.float32))
    assert played == []

    class Broken(FakeTranscriber):
        def transcribe(self, *a, **kw):
            raise RuntimeError("decoder fell over")

    sess, played = session(2.0, Broken())
    sess.process_audio(np.zeros(32000, dtype=np.float32))
    assert played == [_SOUNDS["error"]]


def test_build_session_wires_the_switch_and_the_record_watch():
    from sayso import cli
    from sayso.config import Config
    import dataclasses

    cfg = Config()
    off = dataclasses.replace(cfg, audio=dataclasses.replace(cfg.audio, sound_effects=False))
    seen = []
    session = cli.build_session(off, injector=cli.PrintInjector(), on_record=seen.append)
    assert isinstance(session.sounds, Sounds) and not session.sounds.enabled
    session.on_record({"status": "ok"})
    assert seen == [{"status": "ok"}]           # the caller's on_record still gets every record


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
