"""Retention, wipe, and the doctor privacy line.

It must stay free of the em dash (U+2014) and of literal Devanagari: every Devanagari string below is
an explicit \\u escape, per the repo's nukta warning (see CONTRIBUTING.md).

Every test works in a temp dir; none touches the real ~/.config or ~/.local/share of whoever
runs it.

Sections:
  A. config keys, the seeded config, `sayso init`, first-run seeding, the existing-config rule
  B. pruning recordings and history (windows, 0 = forever, never outside the data dir, in flight)
  C. the hourly loop and its wiring into `sayso run`
  D. `sayso wipe`
  E. the `privacy` line of `sayso doctor`
"""
from __future__ import annotations

import inspect
import json
import os
import re
import stat
import threading
import time
import tomllib
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from sayso import cli, config
from sayso.config import Config, load_config, seed_config
from sayso.doctor import run_checks
from sayso.history import History, start_prune_loop
from sayso.keylayout import KeycodeResolution

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400
SECRET = "the quarterly figures are confidential \u0917\u094b\u092a\u0928\u0940\u092f"

# The shape of an existing install this must never hurt: only [refine], [stt] and [safety].
EXISTING_CONFIG = """\
[refine]
backend = "openai"
base_url = "https://192.0.2.7:8443/v1"
model = "qwen2.5:7b-instruct"

[stt]
backend = "remote"
remote_url = "https://api.example.com"

[safety]
min_free_ram_gb = 1.5
"""


# ---- helpers --------------------------------------------------------------------------------

def tone(seconds=0.05, sr=16000):
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def stamp(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")


def hline(epoch: float, text: str = "hello") -> str:
    return json.dumps({"ts": stamp(epoch), "status": "ok", "raw": text, "refined": text},
                      ensure_ascii=False)


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("".join(line + "\n" for line in lines))


def age(path: Path, days: float, now: float) -> None:
    when = now - days * DAY
    os.utime(path, (when, when), follow_symlinks=False)


def wav(h: History, days: float, now: float) -> Path:
    path = h.path.parent / h.save_audio(tone(), 16000)
    age(path, days, now)
    return path


def lines_of(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def write_config(tmp_path, body: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(body, encoding="utf-8")
    return path


# ---- stubs for `sayso run` (the same shape tests/test_cli.py uses) -------------------------

class _Warm:
    last_warmup_error = ""

    def warmup(self):
        return 0.0


class _Recorder:
    def prepare(self):
        pass


class _History:
    def __init__(self, events):
        self.events = events
        self.prunes = 0

    def prune(self, now=None):
        self.prunes += 1
        self.events.append("prune")
        return (0, 0)


class _Session:
    def __init__(self):
        self.events: list[str] = []
        self.transcriber, self.refiner, self.recorder = _Warm(), _Warm(), _Recorder()
        self.history = _History(self.events)
        self.closed = 0

    def close(self):
        self.closed += 1


@pytest.fixture
def run_env(monkeypatch):
    """`sayso run` with everything heavy replaced; yields (session, configs seen by build_session)."""
    session, seen = _Session(), []
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: (seen.append(cfg), session)[1])
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, s: session.events.append("loop"))
    return session, seen


# ===========================================================================================
# A. config keys, the seeded config, init, first run, and the existing-config rule
# ===========================================================================================

def test_the_new_keys_default_to_keeping_everything(tmp_path):
    cfg = load_config(tmp_path / "none.toml")
    assert cfg.history.recordings_days is None      # unset: keep_audio_days still decides
    assert cfg.history.history_days == 0            # 0 = keep forever
    assert cfg.history.keep_audio_days == 3         # unchanged


def test_the_keys_load_from_a_config_file(tmp_path):
    cfg = load_config(write_config(tmp_path, "[history]\nrecordings_days = 14\nhistory_days = 90\n"))
    assert (cfg.history.recordings_days, cfg.history.history_days) == (14, 90)
    cfg = load_config(write_config(tmp_path, "[history]\nrecordings_days = 0\n"))
    assert cfg.history.recordings_days == 0         # 0 is a real value, not "unset"
    cfg = load_config(tmp_path / "none.toml", overrides={"history.recordings_days": 7})
    assert cfg.history.recordings_days == 7


def test_seed_config_writes_the_privacy_defaults_only_when_absent(tmp_path):
    path = tmp_path / "deep" / "config.toml"
    assert seed_config(path) is True
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert data == {"history": {"recordings_days": 3, "history_days": 90}}
    before = path.read_bytes()
    assert seed_config(path) is False
    assert path.read_bytes() == before


def test_seed_config_never_touches_an_existing_file(tmp_path):
    path = write_config(tmp_path, EXISTING_CONFIG)
    assert seed_config(path) is False
    assert path.read_text(encoding="utf-8") == EXISTING_CONFIG


def test_a_seeded_config_loads_with_3_and_90_and_nothing_else_changed(tmp_path):
    path = tmp_path / "config.toml"
    seed_config(path)
    cfg = load_config(path)
    assert (cfg.history.recordings_days, cfg.history.history_days) == (3, 90)
    assert cfg.stt == load_config(tmp_path / "none.toml").stt
    assert cfg.refine == load_config(tmp_path / "none.toml").refine


def test_init_writes_a_new_config_and_leaves_an_existing_one_alone(tmp_path, capsys):
    path = tmp_path / "config.toml"
    assert cli.main(["init", "--config", str(path)]) == 0
    assert tomllib.loads(path.read_text(encoding="utf-8"))["history"] == {
        "recordings_days": 3, "history_days": 90}
    capsys.readouterr()
    before = path.read_bytes()
    assert cli.main(["init", "--config", str(path)]) == 0
    assert path.read_bytes() == before
    assert "untouched" in capsys.readouterr().out


def test_a_first_run_with_no_config_writes_one_and_applies_it(monkeypatch, tmp_path, run_env):
    """Pin history path so the test is independent of any real history on the machine."""
    session, seen = run_env
    default = tmp_path / "fresh" / "config.toml"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", default)
    assert cli.main(["run", "--set", f"history.path={tmp_path / 'fresh' / 'history.jsonl'}"]) == 0
    assert tomllib.loads(default.read_text(encoding="utf-8"))["history"]["history_days"] == 90
    assert (seen[0].history.recordings_days, seen[0].history.history_days) == (3, 90)


def test_a_run_with_an_existing_config_never_rewrites_it_and_keeps_everything(monkeypatch, tmp_path,
                                                                              run_env):
    session, seen = run_env
    default = write_config(tmp_path, EXISTING_CONFIG)
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", default)
    assert cli.main(["run"]) == 0
    assert default.read_text(encoding="utf-8") == EXISTING_CONFIG
    assert (seen[0].history.recordings_days, seen[0].history.history_days) == (None, 0)


def test_an_explicit_config_path_is_never_seeded(monkeypatch, tmp_path, run_env):
    default = tmp_path / "default" / "config.toml"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", default)
    missing = tmp_path / "nope.toml"
    assert cli.main(["run", "--config", str(missing)]) == 0
    assert not missing.exists() and not default.exists()


def test_the_existing_install_loses_nothing_it_did_not_already_lose(tmp_path):
    """A typical config has no [history] section. History stays forever; recordings stay on the
    old 3 day window (keep_audio_days) exactly as before; nothing new is pruned."""
    now = time.time()
    cfg = load_config(write_config(tmp_path, EXISTING_CONFIG),
                      overrides={"history.path": str(tmp_path / "data" / "history.jsonl")})
    h = cli.make_history(cfg)
    stale, kept = wav(h, 4, now), wav(h, 2, now)
    write_lines(h.path, [hline(now - 900 * DAY), hline(now - 1 * DAY)])
    assert h.prune(now) == (1, 0)
    assert kept.exists() and not stale.exists()
    assert len(lines_of(h.path)) == 2


def test_keep_forever_is_expressible_for_recordings_in_an_existing_config(tmp_path):
    now = time.time()
    path = write_config(tmp_path, EXISTING_CONFIG + "\n[history]\nrecordings_days = 0\n")
    cfg = load_config(path, overrides={"history.path": str(tmp_path / "data" / "history.jsonl")})
    h = cli.make_history(cfg)
    ancient = wav(h, 400, now)
    assert h.prune(now) == (0, 0)
    assert ancient.exists()


def test_a_new_install_prunes_at_3_and_90(tmp_path):
    now = time.time()
    path = tmp_path / "config.toml"
    seed_config(path)
    cfg = load_config(path, overrides={"history.path": str(tmp_path / "data" / "history.jsonl")})
    h = cli.make_history(cfg)
    old, fresh = wav(h, 4, now), wav(h, 2, now)
    write_lines(h.path, [hline(now - 91 * DAY), hline(now - 89 * DAY)])
    assert h.prune(now) == (1, 1)
    assert fresh.exists() and not old.exists()
    assert len(lines_of(h.path)) == 1


@pytest.mark.parametrize("flag", ["history.history_days=-1", "history.recordings_days=-3"])
def test_run_refuses_a_negative_retention_and_names_the_key(tmp_path, run_env, capsys, flag):
    assert cli.main(["run", "--config", str(tmp_path / "none.toml"), "--set", flag]) == 2
    assert flag.split("=")[0] in capsys.readouterr().err


def test_run_accepts_zero_retention(tmp_path, run_env):
    assert cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", "history.recordings_days=0", "--set", "history.history_days=0"]) == 0


# ===========================================================================================
# B. pruning
# ===========================================================================================

def test_recordings_days_sets_the_recording_window(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", keep_audio_days=3, recordings_days=14)
    old, ok = wav(h, 15, now), wav(h, 13, now)
    assert h.purge_audio(now) == 1
    assert ok.exists() and not old.exists()


def test_recordings_days_zero_keeps_recordings_forever(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", keep_audio_days=3, recordings_days=0)
    ancient = wav(h, 400, now)
    assert h.purge_audio(now) == 0 and h.prune(now) == (0, 0)
    assert ancient.exists()


def test_without_recordings_days_keep_audio_days_still_sets_the_window(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", keep_audio_days=3)
    stale, ok = wav(h, 4, now), wav(h, 2, now)
    assert h.purge_audio(now) == 1
    assert ok.exists() and not stale.exists()


def test_keep_audio_days_zero_saves_and_prunes_no_audio_whatever_recordings_days_says(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", keep_audio_days=0, recordings_days=14)
    assert h.save_audio(tone(), 16000) is None
    leftover = tmp_path / "recordings" / "20200101T000000-aaaaaa.wav"
    leftover.parent.mkdir()
    leftover.write_bytes(b"RIFF")
    age(leftover, 900, now)
    assert h.purge_audio(now) == 0
    assert leftover.exists()


def test_prune_never_deletes_outside_the_recordings_of_the_data_dir(tmp_path):
    now = time.time()
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "old.wav"
    target.write_bytes(b"RIFF")
    age(target, 900, now)
    data = tmp_path / "data"
    h = History(data / "history.jsonl", keep_audio_days=3, recordings_days=14)
    real = wav(h, 30, now)
    link = h.audio_dir / "link.wav"
    link.symlink_to(target)
    age(link, 900, now)
    folder = h.audio_dir / "folder.wav"
    folder.mkdir()
    note = h.audio_dir / "notes.txt"
    note.write_text("keep me")
    age(note, 900, now)
    beside = data / "stray.wav"                 # in the data dir, not in recordings/
    beside.write_bytes(b"RIFF")
    age(beside, 900, now)
    assert h.prune(now) == (1, 0)
    assert not real.exists()
    assert link.is_symlink() and target.exists() and folder.is_dir() and note.exists()
    assert beside.exists()


def test_a_recording_written_moments_ago_is_never_pruned_even_when_the_clock_says_otherwise(tmp_path):
    """Its dictation may still be running; the history line that names it is written last."""
    now = time.time()
    h = History(tmp_path / "history.jsonl", keep_audio_days=3, recordings_days=14)
    in_flight = h.path.parent / h.save_audio(tone(), 16000)
    old = wav(h, 5, now)
    assert h.purge_audio(now + 1000 * DAY) == 1
    assert in_flight.exists() and not old.exists()


def test_history_lines_older_than_history_days_are_dropped_and_the_rest_kept_verbatim(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=90)
    kept = [hline(now - 89 * DAY, "inside"), '{"status": "ok", "no_ts": true}', "this is not json",
            '{"ts": "not a date", "status": "ok"}', hline(now - 1 * DAY, SECRET)]
    write_lines(h.path, [hline(now - 91 * DAY, SECRET)] + kept)
    assert h.purge_history(now) == 1
    assert lines_of(h.path) == kept
    assert stat.S_IMODE(h.path.stat().st_mode) == 0o600
    assert sorted(os.listdir(tmp_path)) == ["history.jsonl", "history.jsonl.lock"]


def test_history_days_zero_keeps_every_line_forever(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=0)
    write_lines(h.path, [hline(now - 1000 * DAY)])
    before = h.path.read_bytes()
    assert h.purge_history(now) == 0
    assert h.path.read_bytes() == before


def test_a_history_with_nothing_to_drop_is_not_rewritten(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=90)
    write_lines(h.path, [hline(now - 5 * DAY)])
    before = h.path.stat()
    assert h.purge_history(now) == 0
    after = h.path.stat()
    assert (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)


def test_the_history_can_still_be_appended_to_after_a_prune(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=90)
    write_lines(h.path, [hline(now - 200 * DAY), hline(now - 2 * DAY)])
    assert h.purge_history(now) == 1
    h.append({"status": "ok", "refined": "after"})
    assert len(lines_of(h.path)) == 2 and json.loads(lines_of(h.path)[-1])["refined"] == "after"
    assert stat.S_IMODE(h.path.stat().st_mode) == 0o600


def test_pruning_while_dictations_are_being_appended_loses_none_of_them(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=1)
    write_lines(h.path, [hline(now - 30 * DAY, f"old{i}") for i in range(60)])
    total = 250

    def writer():
        for i in range(total):
            h.append({"status": "ok", "n": i})

    thread = threading.Thread(target=writer)
    thread.start()
    while thread.is_alive():
        h.purge_history()
    thread.join()
    h.purge_history()
    records = [json.loads(line) for line in lines_of(h.path)]
    assert sorted(r["n"] for r in records if "n" in r) == list(range(total))
    assert not any("old0" in json.dumps(r) for r in records)


def test_a_history_path_that_is_a_symlink_is_left_alone(tmp_path):
    now = time.time()
    real = tmp_path / "elsewhere" / "history.jsonl"
    write_lines(real, [hline(now - 400 * DAY)])
    before = real.read_bytes()
    link = tmp_path / "data" / "history.jsonl"
    link.parent.mkdir()
    link.symlink_to(real)
    h = History(link, history_days=90)
    assert h.purge_history(now) == 0
    assert link.is_symlink() and real.read_bytes() == before


def test_prune_runs_even_when_history_is_disabled_for_the_session(tmp_path):
    """`run --no-history` writes nothing new, but expired data is still removed."""
    now = time.time()
    h = History(tmp_path / "history.jsonl", enabled=False, keep_audio_days=3,
                recordings_days=14, history_days=90)
    write_lines(h.path, [hline(now - 200 * DAY)])
    old = wav_direct = h.audio_dir / "20200101T000000-bbbbbb.wav"
    wav_direct.parent.mkdir()
    wav_direct.write_bytes(b"RIFF")
    age(old, 30, now)
    assert h.prune(now) == (1, 1)


def test_prune_never_raises(tmp_path):
    assert History(tmp_path / "no" / "such" / "history.jsonl", history_days=90,
                   keep_audio_days=3).prune() == (0, 0)
    folder = tmp_path / "history.jsonl"
    folder.mkdir()
    assert History(folder, history_days=90, keep_audio_days=3).prune() == (0, 0)


# ===========================================================================================
# C. the daily loop, and its wiring into `sayso run`
# ===========================================================================================

def test_the_prune_loop_calls_again_every_interval_survives_errors_and_stops():
    calls = []

    def prune():
        calls.append(time.monotonic())
        if len(calls) == 1:
            raise RuntimeError("a bad pass must not end the loop")

    stop = start_prune_loop(prune, interval_s=0.02)
    deadline = time.monotonic() + 3
    while len(calls) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    assert len(calls) >= 3
    time.sleep(0.1)
    settled = len(calls)
    time.sleep(0.15)
    assert len(calls) == settled


def test_the_prune_loop_does_not_fire_at_once_and_defaults_to_an_hour():
    assert inspect.signature(start_prune_loop).parameters["interval_s"].default == 3600
    calls = []
    stop = start_prune_loop(lambda: calls.append(1), interval_s=30)
    time.sleep(0.1)
    stop.set()
    assert calls == []


def test_run_prunes_once_before_listening_and_starts_the_daily_loop(monkeypatch, tmp_path, run_env):
    session, seen = run_env
    started, stop = [], threading.Event()
    monkeypatch.setattr(cli, "start_prune_loop",
                        lambda fn, *a, **kw: (started.append(fn), stop)[1])
    assert cli.main(["run", "--config", str(tmp_path / "none.toml")]) == 0
    assert session.events == ["prune", "loop"]          # pruned first, then listened
    assert started == [session.history.prune]
    assert stop.is_set()                                 # and the loop is told to stop on the way out


# ===========================================================================================
# D. sayso wipe
# ===========================================================================================

def wipe_setup(tmp_path):
    """A data dir that ALSO holds the config and the vocabulary, the worst case for a careless wipe."""
    now = time.time()
    data = tmp_path / "data"
    data.mkdir()
    cfg = data / "config.toml"
    cfg.write_text(f'[history]\npath = "{data / "history.jsonl"}"\n', encoding="utf-8")
    vocab = data / "vocabulary.txt"
    vocab.write_text("Rinki\n", encoding="utf-8")
    h = History(data / "history.jsonl", keep_audio_days=3)
    write_lines(h.path, [hline(now, SECRET), hline(now, SECRET), hline(now, SECRET)])
    recordings = [wav(h, 0, now), wav(h, 0, now)]
    return h, cfg, vocab, recordings


def test_wipe_yes_deletes_history_and_recordings_prints_only_counts_and_spares_config(
        tmp_path, capsys):
    h, cfg, vocab, recordings = wipe_setup(tmp_path)
    cfg_before, vocab_before = cfg.read_bytes(), vocab.read_bytes()
    assert cli.main(["wipe", "--yes", "--config", str(cfg)]) == 0
    out = capsys.readouterr()
    assert "wiped: 3 history entries, 2 recordings" in out.out
    for text in (out.out, out.err):
        assert "confidential" not in text and "wav" not in text
    assert not h.path.exists() and not any(p.exists() for p in recordings)
    assert cfg.read_bytes() == cfg_before and vocab.read_bytes() == vocab_before


def test_wipe_asks_first_and_only_a_yes_deletes(monkeypatch, tmp_path, capsys):
    h, cfg, vocab, recordings = wipe_setup(tmp_path)
    prompts = []
    for answer in ("no", "", "y", "yes please"):
        monkeypatch.setattr("builtins.input", lambda prompt="", a=answer: (prompts.append(prompt), a)[1])
        assert cli.main(["wipe", "--config", str(cfg)]) != 0
        assert h.path.exists() and all(p.exists() for p in recordings)
    assert all("3 history entries" in p and "2 recordings" in p and "yes" in p for p in prompts)
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    assert cli.main(["wipe", "--config", str(cfg)]) == 0
    assert not h.path.exists() and not any(p.exists() for p in recordings)


def test_wipe_with_no_terminal_deletes_nothing(monkeypatch, tmp_path):
    h, cfg, vocab, recordings = wipe_setup(tmp_path)

    def no_tty(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", no_tty)
    assert cli.main(["wipe", "--config", str(cfg)]) != 0
    assert h.path.exists() and all(p.exists() for p in recordings)


def test_wipe_with_nothing_there_does_not_ask(monkeypatch, tmp_path, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[history]\npath = "{tmp_path / "data" / "history.jsonl"}"\n', encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("must not ask"))
    assert cli.main(["wipe", "--config", str(cfg)]) == 0
    assert "nothing to wipe" in capsys.readouterr().out


def test_wipe_leaves_links_folders_and_foreign_files_and_says_so(tmp_path, capsys):
    h, cfg, vocab, recordings = wipe_setup(tmp_path)
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"RIFF")
    link = h.audio_dir / "link.wav"
    link.symlink_to(outside)
    folder = h.audio_dir / "folder.wav"
    folder.mkdir()
    note = h.audio_dir / "notes.txt"
    note.write_text("mine")
    assert cli.main(["wipe", "--yes", "--config", str(cfg)]) == 1
    out = capsys.readouterr().out
    assert "wiped: 3 history entries, 2 recordings" in out and "left alone: 2" in out
    assert link.is_symlink() and outside.exists() and folder.is_dir() and note.exists()
    assert not any(p.exists() for p in recordings)


def test_wipe_does_not_follow_a_history_symlink(tmp_path, capsys):
    h, cfg, vocab, recordings = wipe_setup(tmp_path)
    real = tmp_path / "elsewhere.jsonl"
    real.write_text(hline(time.time(), SECRET) + "\n", encoding="utf-8")
    h.path.unlink()
    h.path.symlink_to(real)
    assert cli.main(["wipe", "--yes", "--config", str(cfg)]) == 1
    assert "left alone: 1" in capsys.readouterr().out
    assert h.path.is_symlink() and real.exists() and "confidential" in real.read_text(encoding="utf-8")
    assert not any(p.exists() for p in recordings)


LEFTOVER = "history.jsonl.prune-tmpAB12"   # as a prune that was killed half way leaves it


@pytest.fixture
def only_a_leftover(tmp_path, monkeypatch):
    """A data folder with nothing to wipe but a leftover of a prune, and `wipe(*args)`."""
    data = tmp_path / "data"
    data.mkdir()
    leftover = data / LEFTOVER
    leftover.write_text(hline(time.time(), SECRET) + "\n", encoding="utf-8")
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[history]\npath = "{data / "history.jsonl"}"\n', encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("must not ask"))
    return leftover, lambda *args: cli.main(["wipe", *args, "--config", str(cfg)])


def test_wipe_removes_a_leftover_file_when_nothing_else_is_there(only_a_leftover, capsys):
    leftover, wipe = only_a_leftover
    assert wipe("--yes") == 0
    assert capsys.readouterr().out == "wiped: 0 history entries, 0 recordings, 1 leftover file\n"
    assert not leftover.exists()
    assert wipe("--yes") == 0
    assert capsys.readouterr().out == "nothing to wipe\n"


def test_wipe_asks_before_it_removes_a_leftover_file(only_a_leftover, monkeypatch, capsys):
    leftover, wipe = only_a_leftover
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt="": (prompts.append(prompt), "no")[1])
    assert wipe() == 1 and leftover.exists()
    assert "cancelled, nothing deleted" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda prompt="": (prompts.append(prompt), "yes")[1])
    assert wipe() == 0 and not leftover.exists()
    for prompt in prompts:
        assert prompt.startswith("This deletes 0 history entries, 0 recordings and 1 leftover file "
                                 f"of the history from {leftover.parent}. ")


def test_wipe_counts_leftover_files_beside_a_history(tmp_path, monkeypatch, capsys):
    h, cfg, vocab, recordings = wipe_setup(tmp_path)
    leftovers = [h.path.with_name(LEFTOVER), h.path.with_name("history.jsonl.prune-tmp_x9k2m4a")]
    for leftover in leftovers:
        leftover.write_text(hline(time.time(), SECRET) + "\n", encoding="utf-8")
    assert cli.main(["wipe", "--yes", "--config", str(cfg)]) == 0
    assert "wiped: 3 history entries, 2 recordings, 2 leftover files\n" in capsys.readouterr().out
    assert not h.path.exists() and not any(leftover.exists() for leftover in leftovers)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_wipe_says_so_when_a_leftover_file_cannot_be_removed(only_a_leftover, capsys):
    leftover, wipe = only_a_leftover
    leftover.with_name("history.jsonl.lock").touch()
    leftover.parent.chmod(0o500)
    try:
        assert wipe("--yes") == 1
    finally:
        leftover.parent.chmod(0o700)
    assert capsys.readouterr().out == (
        "wiped: 0 history entries, 0 recordings\n"
        "left alone: 1 (not a regular file, or could not be deleted)\n")
    assert leftover.exists()


def test_wipe_without_the_lock_keeps_a_leftover_file_and_says_so(only_a_leftover, capsys):
    leftover, wipe = only_a_leftover
    leftover.with_name("history.jsonl.lock").mkdir()   # cannot be opened as a file
    assert wipe("--yes") == 1
    out, err = capsys.readouterr()
    assert "(0 history entries, 0 recordings, 1 leftover file remain)" in err and out == ""
    assert leftover.exists()


def test_wipe_waits_for_the_lock_before_it_removes_a_leftover_file(only_a_leftover):
    """It can be the live file of an app that is shortening its history right now."""
    leftover, wipe = only_a_leftover
    done = threading.Event()
    with History(leftover.with_name("history.jsonl"))._locked() as held:
        assert held
        threading.Thread(target=lambda: (wipe("--yes"), done.set()), daemon=True).start()
        assert not done.wait(0.4) and leftover.exists()
    assert done.wait(5) and not leftover.exists()


@pytest.mark.parametrize("name", [
    "history.jsonl.prune-tmp", "history.jsonl.prune-tmp.bak", "history.jsonl.prune-tmpAB12.txt",
    "history.jsonl.prune-tmpAB12 copy", "my-history.jsonl.prune-tmpAB12", "history.jsonl.bak",
    "other.jsonl.prune-tmpAB12"])
def test_wipe_leaves_a_file_with_a_similar_name(only_a_leftover, capsys, name):
    leftover, wipe = only_a_leftover
    mine = leftover.rename(leftover.with_name(name))
    assert wipe("--yes") == 0
    assert capsys.readouterr().out == "nothing to wipe\n" and mine.exists()
    leftover.write_text("{}\n", encoding="utf-8")   # and beside one that goes
    assert wipe("--yes") == 0
    assert mine.exists() and not leftover.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize("recordings", [1, 0])
def test_a_recordings_folder_that_cannot_be_read_is_left_alone_unless_it_is_empty(
        tmp_path, recordings):
    h = History(tmp_path / "history.jsonl", keep_audio_days=3)
    for _ in range(recordings):
        wav(h, 0, time.time())
    h.audio_dir.mkdir(exist_ok=True)
    h.audio_dir.chmod(0o000)
    try:
        assert h.count() == (0, 0, 0, 1)
        assert h.wipe() == (0, 0, 0, recordings)
        assert h.audio_dir.exists() == bool(recordings)
    finally:
        if h.audio_dir.exists():
            h.audio_dir.chmod(0o700)


@pytest.mark.parametrize("act, call, readable", [
    ("count", "iterdir", True), ("wipe", "iterdir", True), ("wipe", "rmdir", True),
    ("wipe", "rmdir", False)])
def test_a_recordings_folder_that_goes_by_itself_is_not_left_alone(tmp_path, monkeypatch, act, call,
                                                                   readable):
    h = History(tmp_path / "history.jsonl")
    h.audio_dir.mkdir()
    real = {name: getattr(Path, name) for name in ("iterdir", "rmdir")}

    def patched(name):
        def run(self):
            if self == h.audio_dir and name == call:
                os.rmdir(self)   # by someone else, right before
            elif self == h.audio_dir and name == "iterdir" and not readable:
                raise PermissionError
            return real[name](self)
        return run

    for name in real:
        monkeypatch.setattr(Path, name, patched(name))
    assert getattr(h, act)() == (0, 0, 0, 0) and not h.audio_dir.exists()


@pytest.mark.parametrize("name", [LEFTOVER, "history.jsonl", "recordings/20260101T000000-abcdef.wav"])
@pytest.mark.parametrize("when", ["before the stat", "before the unlink"])
def test_a_file_that_goes_by_itself_is_neither_wiped_nor_left_alone(only_a_leftover, monkeypatch,
                                                                    capsys, name, when):
    leftover, wipe = only_a_leftover
    target = leftover.parent / name
    leftover.unlink()
    target.parent.mkdir(exist_ok=True)
    target.write_text("{}\n", encoding="utf-8")
    call = "lstat" if when == "before the stat" else "unlink"
    real, armed = getattr(Path, call), []

    def gone_first(self, *args, **kwargs):
        if armed and self == target and os.path.lexists(target):
            os.remove(target)   # by someone else
        return real(self, *args, **kwargs)

    count = History.count
    monkeypatch.setattr(History, "count", lambda self: (count(self), armed.append(1))[0])
    monkeypatch.setattr(Path, call, gone_first)
    assert wipe("--yes") == 0
    assert capsys.readouterr().out == "wiped: 0 history entries, 0 recordings\n"
    assert not target.exists()


def test_the_file_a_prune_writes_is_one_that_wipe_removes(tmp_path, monkeypatch):
    """The names are made by `tempfile`: a kill right before the rename leaves such a file."""
    h = History(tmp_path / "history.jsonl", history_days=1)
    write_lines(h.path, [hline(time.time() - 9 * 86400), hline(time.time())])
    seen = []
    monkeypatch.setattr("sayso.history.os.replace",
                        lambda src, dst: seen.append(h.count()[2]) or os.rename(src, dst))
    assert h.purge_history() == 1 and seen == [1]


# ===========================================================================================
# E. the privacy line of `sayso doctor`
# ===========================================================================================

def probes():
    return dict(free_ram_gb=lambda: 8.0,
                whisper_cached=lambda size: True, input_devices=lambda: ["Mic"],
                mic_rms=lambda: 0.02, accessibility_trusted=lambda: True,
                paste_keycode=lambda: KeycodeResolution("ABC", 9, False),
                input_monitoring=lambda: True, secure_input_pid=lambda: None,
                openai_models=lambda base_url, key_env: ["m"],
                remote_health=lambda url, timeout: {"ok": True, "ready": True, "model": "m",
                                                    "device": "cuda"})


def privacy(cfg: Config):
    found = [c for c in run_checks(cfg, probes()) if c.name == "privacy"]
    assert len(found) == 1
    assert found[0].ok is True and found[0].fix == ""     # informational, never a failure
    return found[0].detail


def cfg_with(tmp_path, **overrides) -> Config:
    return load_config(tmp_path / "none.toml", overrides=overrides)


def test_doctor_privacy_line_for_a_local_only_setup(tmp_path):
    assert privacy(cfg_with(tmp_path)) == (
        "remote host: none: local only; recordings: kept 3 days; history: kept forever")


def test_doctor_privacy_line_names_the_one_server(tmp_path):
    cfg = cfg_with(tmp_path, **{"stt.backend": "remote", "stt.remote_url": "https://api.example.com", "history.recordings_days": 14,
                                "history.history_days": 90})
    assert privacy(cfg) == ("remote host: api.example.com; "
                            "recordings: kept 14 days; history: kept 90 days")


def test_doctor_privacy_line_names_the_clean_up_server_too_when_it_is_another_machine(tmp_path):
    """Audio goes to the speech server, and text to the clean-up server when the Mac
    transcribes by itself. Naming only one of them would be a false reassurance."""
    cfg = load_config(write_config(tmp_path, EXISTING_CONFIG))
    assert privacy(cfg) == ("remote hosts: api.example.com, 192.0.2.7; "
                            "recordings: kept 3 days; history: kept forever")


def test_doctor_ignores_a_clean_up_server_that_is_not_used(tmp_path):
    cfg = cfg_with(tmp_path, **{"refine.base_url": "https://10.1.2.3:8443/v1"})
    assert privacy(cfg).startswith("remote host: none: local only;")


def test_doctor_lists_a_shared_host_once(tmp_path):
    cfg = cfg_with(tmp_path, **{"stt.backend": "remote",
                                "stt.remote_url": "https://box.example.com:8443/x",
                                "refine.backend": "openai", "refine.model": "m",
                                "refine.base_url": "https://box.example.com:1234/v1"})
    assert privacy(cfg).startswith("remote host: box.example.com;")


@pytest.mark.parametrize("overrides,tail", [
    ({"history.recordings_days": 0}, "recordings: kept forever; history: kept forever"),
    ({"history.keep_audio_days": 0}, "recordings: not saved; history: kept forever"),
    ({"history.keep_audio_days": 0, "history.recordings_days": 14},
     "recordings: not saved; history: kept forever"),
    ({"history.enabled": False}, "recordings: not saved; history: off"),
    ({"history.history_days": 30}, "recordings: kept 3 days; history: kept 30 days"),
])
def test_doctor_privacy_line_states_the_retention_in_force(tmp_path, overrides, tail):
    assert privacy(cfg_with(tmp_path, **overrides)).endswith("; " + tail)


# ===========================================================================================
# F. PRIVACY.md and the README
# ===========================================================================================


def test_this_file_has_no_em_dash_and_no_literal_devanagari():
    source = Path(__file__).read_text(encoding="utf-8")
    assert "\u2014" not in source
    assert not re.search("[\u0900-\u097f]", source)
