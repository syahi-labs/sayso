import json
import os
import stat
import time
import wave

import numpy as np
import pytest
from fakes import FakeRefiner, FakeTranscriber, build

from sayso import history as history_module
from sayso.history import History
from sayso.original import COPIED, NO_ORIGINAL, UseOriginal


def test_append_writes_one_utf8_line_with_timestamp(tmp_path):
    p = tmp_path / "deep" / "history.jsonl"
    h = History(p)
    h.append({"raw": "नमस्ते", "refined": "नमस्ते।"})
    h.append({"raw": "two"})
    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["raw"] == "नमस्ते"
    assert "ts" in first
    assert "नमस्ते" in lines[0]  # not escaped as \uXXXX


def test_file_is_created_private_0600(tmp_path):
    p = tmp_path / "history.jsonl"
    History(p).append({"raw": "secret"})
    assert stat.S_IMODE(p.stat().st_mode) == 0o600


def test_disabled_writes_nothing(tmp_path):
    p = tmp_path / "history.jsonl"
    History(p, enabled=False).append({"raw": "x"})
    assert not p.exists()


def test_last_ok_returns_most_recent_ok_record(tmp_path):
    p = tmp_path / "history.jsonl"
    h = History(p)
    h.append({"status": "ok", "refined": "पहला"})
    h.append({"status": "ok", "refined": "दूसरा"})
    h.append({"status": "empty"})
    h.append({"status": "error", "error": "boom"})
    assert h.last_ok()["refined"] == "दूसरा"


def test_last_ok_is_none_when_missing_or_no_ok(tmp_path):
    p = tmp_path / "history.jsonl"
    assert History(p).last_ok() is None
    h = History(p)
    h.append({"status": "empty"})
    assert h.last_ok() is None


def test_last_ok_skips_corrupt_lines_and_reads_when_disabled(tmp_path):
    p = tmp_path / "history.jsonl"
    History(p).append({"status": "ok", "refined": "good"})
    with p.open("a", encoding="utf-8") as f:
        f.write("{not json\n")
    assert History(p, enabled=False).last_ok()["refined"] == "good"


# ---- the audio beside the receipt ---------------------------------------------------------------

def tone(seconds=1.0, sr=16000):
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_save_audio_writes_a_16k_mono_16bit_wav_at_0600_in_a_0700_directory(tmp_path):
    audio = tone(0.75)
    h = History(tmp_path / "deep" / "history.jsonl", keep_audio_days=3)
    rel = h.save_audio(audio, 16000)
    assert rel.startswith("recordings/") and rel.endswith(".wav")
    f = h.path.parent / rel
    assert f.exists()
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert stat.S_IMODE(h.audio_dir.stat().st_mode) == 0o700
    with wave.open(str(f), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert w.getnframes() == len(audio)
        back = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32767
    assert np.max(np.abs(back - audio)) < 1e-3   # it really is the take, not silence


def test_save_audio_names_are_unique_within_the_same_second(tmp_path):
    h = History(tmp_path / "history.jsonl", keep_audio_days=3)
    names = {h.save_audio(tone(0.05), 16000) for _ in range(20)}
    assert len(names) == 20
    assert len(list(h.audio_dir.glob("*.wav"))) == 20


def test_save_audio_handles_an_empty_take(tmp_path):
    h = History(tmp_path / "history.jsonl", keep_audio_days=3)
    rel = h.save_audio(np.zeros((0,), dtype=np.float32), 16000)
    with wave.open(str(h.path.parent / rel), "rb") as w:
        assert w.getnframes() == 0


def test_keep_audio_days_zero_writes_nothing(tmp_path):
    h = History(tmp_path / "history.jsonl")   # the default is off; only the config turns it on
    assert h.keep_audio_days == 0
    assert h.save_audio(tone(), 16000) is None
    assert not h.audio_dir.exists()


def test_disabled_history_saves_no_audio_either(tmp_path):
    h = History(tmp_path / "history.jsonl", enabled=False, keep_audio_days=3)
    assert h.save_audio(tone(), 16000) is None
    assert not h.audio_dir.exists()


def test_purge_removes_only_files_older_than_the_window(tmp_path):
    h = History(tmp_path / "history.jsonl", keep_audio_days=3)
    fresh = h.path.parent / h.save_audio(tone(0.05), 16000)
    stale = h.path.parent / h.save_audio(tone(0.05), 16000)
    edge = h.path.parent / h.save_audio(tone(0.05), 16000)
    now = time.time()
    os.utime(stale, (now - 4 * 86400, now - 4 * 86400))
    os.utime(edge, (now - 2.9 * 86400, now - 2.9 * 86400))
    assert h.purge_audio() == 1
    assert fresh.exists() and edge.exists() and not stale.exists()


def test_purge_leaves_everything_alone_when_retention_is_off(tmp_path):
    h = History(tmp_path / "history.jsonl", keep_audio_days=3)
    old = h.path.parent / h.save_audio(tone(0.05), 16000)
    os.utime(old, (time.time() - 90 * 86400,) * 2)
    off = History(h.path, keep_audio_days=0)
    assert off.purge_audio() == 0
    assert old.exists()   # turning retention off is not an instruction to delete the archive


def test_purge_is_quiet_when_there_is_nothing_to_purge(tmp_path):
    h = History(tmp_path / "nope" / "history.jsonl", keep_audio_days=3)
    assert h.purge_audio() == 0   # no directory at all


def test_purge_ignores_anything_that_is_not_a_wav(tmp_path):
    h = History(tmp_path / "history.jsonl", keep_audio_days=1)
    h.save_audio(tone(0.05), 16000)
    note = h.audio_dir / "notes.txt"
    note.write_text("keep me", encoding="utf-8")
    os.utime(note, (time.time() - 90 * 86400,) * 2)
    assert h.purge_audio() == 0
    assert note.exists()


def test_purge_never_follows_a_symlink(tmp_path):
    """An old target behind a link in here must not be unlinked by age, and the link itself is
    not something we wrote, so it is not something we delete."""
    h = History(tmp_path / "history.jsonl", keep_audio_days=1)
    fresh = h.path.parent / h.save_audio(tone(0.05), 16000)
    target = tmp_path / "elsewhere.wav"
    target.write_bytes(b"someone else's file")
    old = time.time() - 90 * 86400
    os.utime(target, (old, old))
    link = h.audio_dir / "20200101T000000-abcdef.wav"
    link.symlink_to(target)
    os.utime(link, (old, old), follow_symlinks=False)
    assert h.purge_audio() == 0
    assert link.is_symlink() and target.exists() and fresh.exists()


def test_purge_still_removes_the_real_files_beside_a_symlink(tmp_path):
    h = History(tmp_path / "history.jsonl", keep_audio_days=1)
    stale = h.path.parent / h.save_audio(tone(0.05), 16000)
    old = time.time() - 90 * 86400
    os.utime(stale, (old, old))
    link = h.audio_dir / "00000000T000000-aaaaaa.wav"
    link.symlink_to(tmp_path / "does-not-exist.wav")   # a broken link must not abort the sweep
    os.utime(link, (old, old), follow_symlinks=False)
    assert h.purge_audio() == 1
    assert not stale.exists() and link.is_symlink()


# ---- retention rewrite edge cases ---------------------------------

def test_a_short_os_write_never_truncates_the_history_or_a_new_line(monkeypatch, tmp_path):
    """A full disk makes os.write return a short count instead of raising. The rewrite and the
    append must keep writing until every byte is out, or the replace would truncate the history."""
    import json
    from datetime import datetime

    real = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: real(fd, bytes(data)[:7]))
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=90)

    def line(ts, n):
        return json.dumps({"ts": datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds"),
                           "n": n})

    h.path.write_text("\n".join([line(now - 200 * 86400, 0), line(now, 1), line(now, 2)]) + "\n",
                      encoding="utf-8")
    assert h.purge_history(now) == 1
    h.append({"status": "ok", "n": 3, "text": "a line much longer than seven bytes"})
    rows = [json.loads(ln) for ln in h.path.read_text(encoding="utf-8").splitlines()]
    assert [r["n"] for r in rows] == [1, 2, 3]
    assert rows[-1]["text"] == "a line much longer than seven bytes"


def test_a_stale_temp_file_is_only_removed_while_holding_the_cross_process_lock(tmp_path):
    import fcntl
    import threading

    h = History(tmp_path / "history.jsonl", history_days=90)
    h.append({"status": "ok"})
    stale = tmp_path / "history.jsonl.prune-tmpabcd"
    stale.write_bytes(b"another process's live rewrite")
    fd = os.open(tmp_path / "history.jsonl.lock", os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    done = threading.Event()
    thread = threading.Thread(target=lambda: (h.purge_history(), done.set()), daemon=True)
    thread.start()
    try:
        assert not done.wait(0.4)
        assert stale.exists()          # the other process still owns it
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert done.wait(5)
    assert not stale.exists()


def test_append_says_whether_the_line_was_written(tmp_path):
    h = History(tmp_path / "history.jsonl")
    assert h.append({"raw": "one"}) is True
    h.enabled = False
    assert h.append({"raw": "two"}) is False
    assert len(h.path.read_text(encoding="utf-8").splitlines()) == 1


# ---- history turned off while a dictation is being turned into text ----------------------------

class SwitchingTranscriber(FakeTranscriber):
    """While it works, the person changes their mind about history, once or more."""

    def __init__(self, history, *choices, fails=False, **kw):
        super().__init__(**kw)
        self.history, self.choices, self.fails = history, choices, fails

    def transcribe(self, *args, **kw):
        assert len(list(self.history.audio_dir.iterdir())) == 1   # saved before the pipeline runs
        for on in self.choices:
            self.history.enabled = on
        if self.fails:
            raise RuntimeError("boom")
        return super().transcribe(*args, **kw)


def dictate(history, transcriber, **parts):
    records = []
    session, _ = build(history=history, transcriber=transcriber, on_record=records.append, **parts)
    session.toggle()
    session.toggle()
    return records[-1], [p.name for p in history.audio_dir.iterdir()]


@pytest.mark.parametrize("ends", ["ok", "empty", "error"])
def test_off_while_a_dictation_is_in_hand_leaves_no_line_and_no_recording(tmp_path, ends):
    history = History(tmp_path / "history.jsonl", keep_audio_days=3)
    kw = {"ok": {}, "empty": {"text": ""}, "error": {"fails": True}}[ends]
    rec, recordings = dictate(history, SwitchingTranscriber(history, False, **kw))
    assert rec["status"] == ends and rec["history_saved"] is False and "audio_path" not in rec
    assert recordings == [] and not history.path.exists()


class SwitchingRefiner(FakeRefiner):
    """The same while the clean-up works."""

    def __init__(self, history):
        super().__init__()
        self.history = history

    def refine(self, text, mode):
        assert len(list(self.history.audio_dir.iterdir())) == 1
        self.history.enabled = False
        return super().refine(text, mode)


def test_off_while_the_clean_up_works_leaves_no_line_and_no_recording(tmp_path):
    history = History(tmp_path / "history.jsonl", keep_audio_days=3)
    refiner = SwitchingRefiner(history)
    rec, recordings = dictate(history, FakeTranscriber(), refiner=refiner)
    assert refiner.modes and rec["status"] == "ok" and rec["history_saved"] is False
    assert "history_failed" not in rec and "audio_path" not in rec
    assert recordings == [] and not history.path.exists()


def test_the_mark_moves_only_when_the_history_starts_anew(tmp_path):
    h = History(tmp_path / "history.jsonl")
    assert h.mark() is None
    h.append({"status": "ok", "refined": "one"})
    first = h.mark()
    h.append({"status": "ok", "refined": "two"})
    h.last_ok()
    h.prune()
    assert first is not None and h.mark() == first
    History(h.path).wipe()
    wiped = h.mark()
    assert wiped != first
    h.append({"status": "ok", "refined": "three"})
    assert h.mark() not in (first, wiped)


def test_off_and_on_again_keeps_both(tmp_path):
    history = History(tmp_path / "history.jsonl", keep_audio_days=3)
    rec, recordings = dictate(history, SwitchingTranscriber(history, False, True))
    assert "history_saved" not in rec and rec["audio_path"] == f"recordings/{recordings[0]}"
    assert json.loads(history.path.read_text(encoding="utf-8"))["audio_path"] == rec["audio_path"]


def test_a_recording_whose_line_the_disk_did_not_take_stays(tmp_path, monkeypatch):
    """History is on: the recording is all that is left of that dictation."""
    history = History(tmp_path / "history.jsonl", keep_audio_days=3)

    def full(fd, data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(history_module, "_write_all", full)
    rec, recordings = dictate(history, SwitchingTranscriber(history))
    assert rec["history_saved"] is False and rec["audio_path"] == f"recordings/{recordings[0]}"


# ---- a wipe from the terminal and Use Original ---------------------------------------------------

SAID, PASTED = "um call Meera at five", "Call Meera at five."


@pytest.fixture
def keeping(tmp_path):
    """A session with a real history file that keeps its last paste, as the app's does."""
    history = History(tmp_path / "history.jsonl")
    heard = FakeTranscriber(text=SAID)
    originals = UseOriginal(None, later=lambda *a: None, mark=history.mark)
    session, parts = build(history=history, transcriber=heard, refiner=FakeRefiner(PASTED),
                           originals=originals)

    def say(text=SAID):
        heard.text = text
        session.toggle()
        session.toggle()

    return session, say, history, originals, parts["injector"].copied


def test_use_original_works_after_the_dictation_that_makes_the_history_file(keeping):
    session, say, history, _, copied = keeping
    say()
    assert history.path.exists() and session.use_original().outcome == COPIED
    say("")   # no speech, with a line of its own
    assert session.use_original().outcome == COPIED and copied == [SAID, SAID]


@pytest.mark.parametrize("enabled", [True, False])
def test_a_wipe_ends_the_last_paste_held_for_use_original(keeping, enabled):
    session, say, history, originals, copied = keeping
    say()
    history.enabled = enabled
    say()
    History(history.path).wipe()   # as `sayso wipe` does it, beside the app
    say("")
    assert not originals.can_try(PASTED, SAID) and originals.original_of(PASTED) is None
    assert session.use_original().outcome == NO_ORIGINAL and copied == []
    assert originals._last is None
    say()   # a new dictation has its own
    assert session.use_original().outcome == COPIED and copied == [SAID]


def test_a_wipe_that_finds_nothing_on_disk_ends_it_too(keeping, wipe_with_no_history_left, capsys):
    session, say, history, originals, copied = keeping
    wipe_with_no_history_left(history, say, lambda on: setattr(history, "enabled", on))
    assert capsys.readouterr().out.endswith("nothing to wipe\n")
    assert session.use_original().outcome == NO_ORIGINAL and copied == []


def test_the_window_does_not_step_back_for_a_paste_from_before_the_wipe(tmp_path):
    """`can_try` asks for itself: the window calls it before anything else."""
    history = History(tmp_path / "history.jsonl")
    history.append({"status": "ok", "refined": PASTED, "raw": SAID})
    originals = UseOriginal(object(), later=lambda *a: None, mark=history.mark)
    originals.remember(PASTED, SAID, in_field=True, start=0)
    assert originals.can_try(PASTED, SAID)
    History(history.path).wipe()
    assert not originals.can_try(PASTED, SAID)


def test_asking_right_after_the_wipe_finds_nothing(keeping):
    session, say, history, originals, copied = keeping
    say()
    History(history.path).wipe()
    assert session.use_original().outcome == NO_ORIGINAL and copied == []
    assert originals._last is None
