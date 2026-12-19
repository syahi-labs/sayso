import subprocess

import pytest

from sayso.sounds import _SOUNDS, NullSounds, Sounds, _afplay


def test_each_cue_plays_its_own_system_sound():
    played = []
    s = Sounds(player=played.append)
    s.start(); s.stop(); s.done(); s.error()
    assert played == [_SOUNDS["start"], _SOUNDS["stop"], _SOUNDS["done"], _SOUNDS["error"]]
    assert all(p.endswith(".aiff") for p in played)


def test_a_player_that_raises_oserror_is_swallowed():
    """A missing afplay or an exhausted file-descriptor table is cosmetic. If it reached the
    session it would take the state machine down with it."""
    calls = []

    def broken(path):
        calls.append(path)
        raise OSError(24, "Too many open files")

    s = Sounds(player=broken)
    s.start(); s.stop(); s.done(); s.error()
    assert len(calls) == 4


def test_afplay_swallows_a_missing_binary(monkeypatch):
    def no_afplay(*a, **kw):
        raise FileNotFoundError(2, "No such file or directory: 'afplay'")

    monkeypatch.setattr(subprocess, "Popen", no_afplay)
    _afplay(_SOUNDS["done"])  # must not raise


def test_afplay_runs_afplay_detached(monkeypatch):
    seen = {}

    def fake_popen(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    _afplay("/System/Library/Sounds/Tink.aiff")
    assert seen["argv"] == ["afplay", "/System/Library/Sounds/Tink.aiff"]
    assert seen["kw"]["stdout"] == subprocess.DEVNULL and seen["kw"]["stderr"] == subprocess.DEVNULL


def test_null_sounds_is_silent_and_total():
    n = NullSounds()
    for cue in (n.start, n.stop, n.done, n.error):
        assert cue() is None


def test_a_player_that_raises_something_else_is_not_swallowed_here():
    """Only OSError is a cue-layer concern. Anything else is a bug worth surfacing, and the
    session guards its own calls."""
    def broken(path):
        raise RuntimeError("unexpected")

    with pytest.raises(RuntimeError):
        Sounds(player=broken).start()


def test_the_cap_warning_cue_is_its_own_sound():
    played = []
    Sounds(player=played.append).warn()
    assert played == [_SOUNDS["warn"]]
    assert _SOUNDS["warn"] not in [v for k, v in _SOUNDS.items() if k != "warn"]
    NullSounds().warn()
