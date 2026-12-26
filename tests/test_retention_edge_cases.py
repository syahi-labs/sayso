"""Retention and wipe edge cases.

It must stay free of the em dash (U+2014) and of literal Devanagari: every Devanagari string below is
an explicit \\u escape, per the repo's nukta warning (see CONTRIBUTING.md).

Every test works in a temp dir; none touches the real ~/.config or ~/.local/share of whoever
runs it.

Sections:
  1  non-object history lines, and retention never blocking dictation
  2  wipe and count on a history file that is not UTF-8
  3  pruning works on bytes
  4  a symlinked recordings folder is never followed
  5  seeding only on a true fresh install
  6  fsync and stale temp files
  7  cross-process locking
  8  negative retention rejected at config load
  9  recording names and a relative history.path
  10 small items (seed_config, doctor hosts, non-regular history path, stub, hourly loop)
"""
from __future__ import annotations

import ast
import dataclasses
import fcntl
import inspect
import json
import os
import re
import stat
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

from sayso import cli, config
from sayso.config import Config, load_config, seed_config
from sayso.doctor import run_checks
from sayso.history import History, start_prune_loop
from sayso.keylayout import KeycodeResolution

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400
SECRET = "confidential figures \u0917\u094b\u092a\u0928\u0940\u092f"
NAME = "20200101T000000-aaaaaa.wav"          # the shape save_audio writes


# ---- helpers --------------------------------------------------------------------------------

def stamp(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")


def hline(epoch: float, text: str = "hello") -> str:
    return json.dumps({"ts": stamp(epoch), "status": "ok", "raw": text, "refined": text},
                      ensure_ascii=False)


def put(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return path


def age(path: Path, days: float, now: float) -> None:
    when = now - days * DAY
    os.utime(path, (when, when), follow_symlinks=False)


def owned_wav(folder: Path, days: float, now: float, name: str = NAME) -> Path:
    path = put(folder / name, b"RIFF")
    age(path, days, now)
    return path


def write_config(tmp_path, body: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(body, encoding="utf-8")
    return path


def cfg_file(tmp_path, data: Path, extra: str = "") -> Path:
    return write_config(tmp_path, f'[history]\npath = "{data / "history.jsonl"}"\n{extra}')


# ---- stubs for `sayso run` ----------------------------------------------------------------

class _Warm:
    last_warmup_error = ""

    def warmup(self):
        return 0.0


class _Recorder:
    def prepare(self):
        pass


class _Session:
    def __init__(self, history):
        self.transcriber, self.refiner, self.recorder = _Warm(), _Warm(), _Recorder()
        self.history = history
        self.closed = 0

    def close(self):
        self.closed += 1


class _RaisingHistory:
    def prune(self, now=None):
        raise RuntimeError("secret text that must never be printed")


@pytest.fixture
def run_with(monkeypatch):
    """`sayso run` with everything heavy stubbed. Call it with a history factory."""
    seen = []

    def go(history_factory, *argv):
        def build(cfg, **kw):
            seen.append(cfg)
            return _Session(history_factory(cfg))

        monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
        monkeypatch.setattr(cli, "build_session", build)
        monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, s: None)
        return cli.main(["run", *argv]), seen

    return go


# ===========================================================================================
# 1. non-object history lines, and retention never blocking dictation
# ===========================================================================================

@pytest.mark.parametrize("junk", ["null", "42", "[1, 2]", '"a string"', "true", "3.5"])
def test_a_json_line_that_is_not_an_object_is_kept_and_does_not_stop_the_prune(tmp_path, junk):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=90)
    put(h.path, "\n".join([hline(now - 200 * DAY), junk, hline(now - DAY)]).encode() + b"\n")
    assert h.purge_history(now) == 1
    lines = h.path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == junk and len(lines) == 2
    assert h.prune(now) == (0, 0)


def test_run_starts_and_prunes_over_a_history_that_holds_non_object_lines(tmp_path, run_with):
    now = time.time()
    data = tmp_path / "data"
    put(data / "history.jsonl", "\n".join(["null", hline(now - 300 * DAY), "42", hline(now)]).encode()
        + b"\n")
    code, seen = run_with(cli.make_history, "--config",
                          str(cfg_file(tmp_path, data, "history_days = 90\n")))
    assert code == 0
    assert (data / "history.jsonl").read_text(encoding="utf-8").splitlines()[:2] == ["null", "42"]
    assert len((data / "history.jsonl").read_text(encoding="utf-8").splitlines()) == 3


class _ExplodingHistory(History):
    def purge_history(self, now=None):
        raise RuntimeError("secret text that must never be printed")


def test_history_prune_reports_a_failed_half_and_still_runs_the_other(tmp_path, capsys):
    now = time.time()
    h = _ExplodingHistory(tmp_path / "history.jsonl", keep_audio_days=3, recordings_days=14,
                          history_days=90)
    old = owned_wav(h.audio_dir, 30, now)
    assert h.prune(now) == (1, 0)
    assert not old.exists()
    err = capsys.readouterr().err
    assert "warning: retention" in err and "RuntimeError" in err
    assert "secret text" not in err


def test_a_start_up_prune_that_raises_never_stops_run_and_prints_one_warning(tmp_path, run_with,
                                                                             capsys):
    code, _ = run_with(lambda cfg: _RaisingHistory(), "--config", str(tmp_path / "none.toml"))
    assert code == 0
    err = capsys.readouterr().err
    assert err.count("warning: retention") == 1 and "RuntimeError" in err
    assert "secret text" not in err


def test_a_daily_prune_that_raises_is_reported_and_the_loop_goes_on(capsys):
    calls = []

    def prune():
        calls.append(1)
        raise RuntimeError("secret text that must never be printed")

    stop = start_prune_loop(prune, interval_s=0.02)
    deadline = time.monotonic() + 3
    while len(calls) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    assert len(calls) >= 3
    err = capsys.readouterr().err
    assert "warning: retention" in err and "RuntimeError" in err and "secret text" not in err


# ===========================================================================================
# 2. wipe and count on a history that is not UTF-8
# ===========================================================================================

BROKEN = b'{"ts": "2026-01-01T00:00:00+00:00", "status": "ok"}\n\xff\xfe not utf-8 \x80\n{"a": 1}\n'


def test_wipe_yes_deletes_a_history_file_that_is_not_utf8_and_counts_its_lines(tmp_path, capsys):
    data = tmp_path / "data"
    hist = put(data / "history.jsonl", BROKEN)
    assert cli.main(["wipe", "--yes", "--config", str(cfg_file(tmp_path, data))]) == 0
    assert "wiped: 3 history entries, 0 recordings" in capsys.readouterr().out
    assert not hist.exists()


def test_the_wipe_question_counts_a_non_utf8_history_without_failing(monkeypatch, tmp_path, capsys):
    data = tmp_path / "data"
    hist = put(data / "history.jsonl", BROKEN)
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt="": (prompts.append(prompt), "yes")[1])
    assert cli.main(["wipe", "--config", str(cfg_file(tmp_path, data))]) == 0
    assert "3 history entries" in prompts[0]
    assert not hist.exists()
    assert "config error" not in capsys.readouterr().err


def test_a_line_with_a_unicode_line_separator_is_one_entry_for_the_wipe_count(tmp_path, capsys):
    data = tmp_path / "data"
    two = (json.dumps({"ts": stamp(time.time()), "raw": "a\u2028b"}, ensure_ascii=False) + "\n"
           + json.dumps({"ts": stamp(time.time()), "raw": "c\u0085d"}, ensure_ascii=False) + "\n")
    put(data / "history.jsonl", two.encode("utf-8"))
    assert cli.main(["wipe", "--yes", "--config", str(cfg_file(tmp_path, data))]) == 0
    assert "wiped: 2 history entries" in capsys.readouterr().out


# ===========================================================================================
# 3. pruning works on bytes
# ===========================================================================================

def test_pruning_drops_old_lines_with_unicode_separators_and_keeps_the_rest_byte_for_byte(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=90)
    old = [json.dumps({"ts": stamp(now - 200 * DAY), "raw": "x\u2028y"}, ensure_ascii=False),
           json.dumps({"ts": stamp(now - 200 * DAY), "raw": "p\u0085q"}, ensure_ascii=False),
           json.dumps({"ts": stamp(now - 200 * DAY), "raw": "p\u2029q"}, ensure_ascii=False),
           hline(now - 200 * DAY)]
    kept = [b'{"ts": "never", "raw": "\xff\xfe broken bytes"}',
            json.dumps({"ts": stamp(now - DAY), "raw": "k\u2028l \u0917\u094b"},
                       ensure_ascii=False).encode("utf-8"),
            b"not json at all \x80", b"null"]
    put(h.path, b"\n".join([o.encode("utf-8") for o in old] + kept) + b"\n")
    assert h.purge_history(now) == 4
    assert h.path.read_bytes() == b"\n".join(kept) + b"\n"


def test_an_old_line_is_dropped_whatever_its_neighbours_encoding(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=30)
    put(h.path, b"\xff\xfe\n" + hline(now - 90 * DAY).encode() + b"\n" + hline(now).encode() + b"\n")
    assert h.purge_history(now) == 1
    assert h.path.read_bytes().startswith(b"\xff\xfe\n")


# ===========================================================================================
# 4. a symlinked recordings folder is never followed
# ===========================================================================================

def linked_recordings(tmp_path):
    now = time.time()
    outside = tmp_path / "outside"
    victim = owned_wav(outside, 900, now)
    data = tmp_path / "data"
    data.mkdir()
    (data / "recordings").symlink_to(outside, target_is_directory=True)
    return now, outside, victim, data


def test_prune_does_not_follow_a_symlinked_recordings_folder(tmp_path):
    now, outside, victim, data = linked_recordings(tmp_path)
    h = History(data / "history.jsonl", keep_audio_days=3, recordings_days=14)
    assert h.purge_audio(now) == 0 and h.prune(now) == (0, 0)
    assert victim.exists()


def test_wipe_does_not_follow_a_symlinked_recordings_folder_and_says_so(tmp_path, capsys):
    now, outside, victim, data = linked_recordings(tmp_path)
    put(data / "history.jsonl", (hline(now) + "\n").encode())
    assert cli.main(["wipe", "--yes", "--config", str(cfg_file(tmp_path, data))]) == 1
    out = capsys.readouterr().out
    assert "wiped: 1 history entries, 0 recordings" in out and "left alone: 1" in out
    assert victim.exists() and (data / "recordings").is_symlink()
    assert not (data / "history.jsonl").exists()


def test_a_second_wipe_reports_what_it_left_alone_instead_of_nothing_to_wipe(tmp_path, capsys):
    now, outside, victim, data = linked_recordings(tmp_path)
    cfg = str(cfg_file(tmp_path, data))
    assert cli.main(["wipe", "--yes", "--config", cfg]) == 1
    capsys.readouterr()
    assert cli.main(["wipe", "--yes", "--config", cfg]) == 1
    out = capsys.readouterr().out
    assert "left alone: 1" in out and "nothing to wipe" not in out
    assert victim.exists()


# ===========================================================================================
# 5. seeding only on a true fresh install
# ===========================================================================================

def test_a_true_fresh_install_gets_the_starter_config(monkeypatch, tmp_path, run_with):
    default = tmp_path / "fresh" / "config.toml"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", default)
    code, seen = run_with(cli.make_history, "--set",
                          f"history.path={tmp_path / 'fresh' / 'history.jsonl'}")
    assert code == 0 and default.exists()
    assert (seen[-1].history.recordings_days, seen[-1].history.history_days) == (3, 90)


def test_an_existing_user_on_pure_defaults_is_not_seeded_into_a_90_day_prune(monkeypatch, tmp_path,
                                                                              run_with):
    default = tmp_path / "cfg" / "config.toml"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", default)
    hist = put(tmp_path / "data" / "history.jsonl", (hline(time.time() - 400 * DAY) + "\n").encode())
    code, seen = run_with(cli.make_history, "--set", f"history.path={hist}")
    assert code == 0
    assert not default.exists()
    assert (seen[-1].history.recordings_days, seen[-1].history.history_days) == (None, 0)
    assert len(hist.read_text(encoding="utf-8").splitlines()) == 1     # nothing was pruned


def test_a_dangling_link_in_place_of_the_history_also_counts_as_existing(monkeypatch, tmp_path,
                                                                         run_with):
    default = tmp_path / "cfg" / "config.toml"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", default)
    link = tmp_path / "data" / "history.jsonl"
    link.parent.mkdir()
    link.symlink_to(tmp_path / "nowhere.jsonl")
    code, _ = run_with(cli.make_history, "--set", f"history.path={link}")
    assert code == 0 and not default.exists()


def test_init_still_seeds_when_history_exists_because_the_user_asked_for_it(tmp_path):
    put(tmp_path / "history.jsonl", b"{}\n")
    path = tmp_path / "config.toml"
    assert cli.main(["init", "--config", str(path)]) == 0
    assert path.exists()


# ===========================================================================================
# 6. fsync and stale temp files
# ===========================================================================================

def test_a_history_rewrite_is_fsynced_and_so_is_its_folder(monkeypatch, tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=90)
    put(h.path, (hline(now - 200 * DAY) + "\n" + hline(now) + "\n").encode())
    real_fsync, real_fcntl, kinds = os.fsync, fcntl.fcntl, []

    def fsync_spy(fd):
        kinds.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        return real_fsync(fd)

    def fcntl_spy(fd, cmd, *args):
        full = getattr(fcntl, "F_FULLFSYNC", None)
        if cmd == full:
            kinds.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        return real_fcntl(fd, cmd, *args)

    monkeypatch.setattr(os, "fsync", fsync_spy)
    monkeypatch.setattr(fcntl, "fcntl", fcntl_spy)
    assert h.purge_history(now) == 1
    assert "file" in kinds and "dir" in kinds
    assert kinds.index("file") < kinds.index("dir")     # the data first, then the rename


def test_a_stale_prune_temp_file_is_removed_by_prune_and_by_wipe(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=90)
    put(h.path, (hline(now) + "\n").encode())
    stale = put(tmp_path / "history.jsonl.prune-tmpabcd", b"half a rewrite")
    elsewhere = put(tmp_path / "other.jsonl.prune-tmpzzzz", b"not ours")
    assert h.purge_history(now) == 0
    assert not stale.exists() and elsewhere.exists()
    stale = put(tmp_path / "history.jsonl.prune-tmpefgh", b"half a rewrite")
    h.wipe()
    assert not stale.exists() and elsewhere.exists()


def test_a_stale_temp_name_that_is_a_symlink_is_left_alone(tmp_path):
    target = put(tmp_path / "precious", b"keep")
    link = tmp_path / "history.jsonl.prune-tmplink"
    link.symlink_to(target)
    h = History(tmp_path / "history.jsonl", history_days=90)
    put(h.path, b"{}\n")
    h.purge_history()
    h.wipe()
    assert link.is_symlink() and target.exists()


# ===========================================================================================
# 7. cross-process locking: an exclusive flock on history.jsonl.lock
# ===========================================================================================

def blocked_until_released(h: History, work) -> None:
    lock = h.path.with_name(h.path.name + ".lock")
    fd = os.open(lock, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    done = threading.Event()
    thread = threading.Thread(target=lambda: (work(), done.set()), daemon=True)
    thread.start()
    try:
        assert not done.wait(0.4), "the operation ran while another process held the lock"
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert done.wait(5), "the operation never finished after the lock was released"


def test_the_sidecar_lock_exists_after_an_append_and_is_0600(tmp_path):
    h = History(tmp_path / "history.jsonl")
    h.append({"status": "ok"})
    lock = tmp_path / "history.jsonl.lock"
    assert lock.is_file() and stat.S_IMODE(lock.stat().st_mode) == 0o600


def test_append_waits_for_another_process_holding_the_lock(tmp_path):
    h = History(tmp_path / "history.jsonl")
    h.append({"n": 0})
    blocked_until_released(h, lambda: h.append({"n": 1}))
    assert len(h.path.read_text(encoding="utf-8").splitlines()) == 2


@pytest.mark.parametrize("gets_the_lock", [True, False])
def test_history_turned_off_while_a_line_waits_for_the_lock_keeps_it_out(
        tmp_path, monkeypatch, gets_the_lock):
    h = History(tmp_path / "history.jsonl")
    h.append({"n": 0})

    def wait(fd, deadline):
        h.enabled = False   # the click
        if not gets_the_lock:
            raise BlockingIOError

    monkeypatch.setattr(h, "_flock", wait)
    h.append({"n": 1})
    assert len(h.path.read_text(encoding="utf-8").splitlines()) == 1


def test_forever_chosen_in_the_middle_of_a_prune_deletes_nothing(tmp_path):
    """The days were read twice: to see whether lines are kept forever (0), and to work out what is
    too old. With a click between the two, every line was."""
    class Clicked(History):
        answers = [30, 0]
        history_days = property(lambda self: self.answers.pop(0), lambda self, days: None)

    h = Clicked(tmp_path / "history.jsonl")
    h.append({"n": 0, "ts": "2026-01-01T09:00:00+00:00"})
    assert h.purge_history(datetime.fromisoformat("2026-01-02T09:00:00+00:00").timestamp()) == 0
    assert len(h.path.read_text(encoding="utf-8").splitlines()) == 1


def test_forever_chosen_while_a_prune_waits_for_the_lock_deletes_nothing(tmp_path, monkeypatch):
    """The days are read once the lock is held. Read before that, they would be the old ones."""
    h = History(tmp_path / "history.jsonl", history_days=30)
    h.append({"n": 0, "ts": "2026-01-01T09:00:00+00:00"})
    monkeypatch.setattr(h, "_flock", lambda fd, deadline: setattr(h, "history_days", 0))
    assert h.purge_history(datetime.fromisoformat("2026-12-01T09:00:00+00:00").timestamp()) == 0
    assert len(h.path.read_text(encoding="utf-8").splitlines()) == 1


def test_a_history_prune_waits_for_another_process_holding_the_lock(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=90)
    put(h.path, (hline(now - 200 * DAY) + "\n" + hline(now) + "\n").encode())
    h.append({"ts": stamp(now), "n": 1})            # creates the lock file
    blocked_until_released(h, lambda: h.purge_history(now))
    assert len(h.path.read_text(encoding="utf-8").splitlines()) == 2


def test_a_wipe_waits_for_another_process_holding_the_lock(tmp_path):
    h = History(tmp_path / "history.jsonl")
    h.append({"n": 0})
    blocked_until_released(h, h.wipe)
    assert not h.path.exists()


def test_a_prune_over_a_missing_data_dir_creates_no_lock_file_and_no_folder(tmp_path):
    h = History(tmp_path / "nope" / "history.jsonl", history_days=90, keep_audio_days=3)
    assert h.prune() == (0, 0)
    assert not (tmp_path / "nope").exists()


# ===========================================================================================
# 8. negative retention rejected at config load
# ===========================================================================================

@pytest.mark.parametrize("key", ["history.history_days", "history.recordings_days"])
def test_a_negative_retention_is_rejected_at_load_with_one_message(tmp_path, key):
    with pytest.raises(ValueError, match=re.escape(key)):
        load_config(tmp_path / "none.toml", overrides={key: -5})
    section, name = key.split(".")
    with pytest.raises(ValueError, match=re.escape(key)):
        load_config(write_config(tmp_path, f"[{section}]\n{name} = -1\n"))


def test_zero_and_positive_retention_still_load(tmp_path):
    cfg = load_config(tmp_path / "none.toml", overrides={"history.history_days": 0,
                                                         "history.recordings_days": 0})
    assert (cfg.history.history_days, cfg.history.recordings_days) == (0, 0)


@pytest.mark.parametrize("argv", [["doctor"], ["wipe", "--yes"], ["last"], ["vocab"], ["run"], ["init"]])
def test_every_command_rejects_a_negative_retention_the_same_way(tmp_path, capsys, argv):
    # history.path is pinned into the temp dir on purpose: on code that does not yet reject the
    # negative value, `wipe --yes` would otherwise run against the real default history path
    # (otherwise a test could empty a developer's real history and recordings).
    code = cli.main([*argv, "--config", str(tmp_path / "none.toml"),
                     "--set", f"history.path={tmp_path / 'data' / 'history.jsonl'}",
                     "--set", "history.history_days=-5"])
    captured = capsys.readouterr()
    assert code == 2
    assert "history.history_days" in captured.err and "kept -5" not in captured.out


# ===========================================================================================
# 9. recording names, and a relative history.path
# ===========================================================================================

def test_prune_and_wipe_only_touch_files_named_the_way_the_recorder_names_them(tmp_path, capsys):
    now = time.time()
    data = tmp_path / "data"
    rec = data / "recordings"
    mine = owned_wav(rec, 900, now)
    others = [owned_wav(rec, 900, now, n) for n in
              ("notes.wav", "20200101T000001-AAAAAA.wav", "20200101T000002-aaaaaaa.wav",
               "2020-01-01.wav", "20200101T000003-aaaaaa.wav.bak")]
    h = History(data / "history.jsonl", keep_audio_days=3, recordings_days=14)
    assert h.purge_audio(now) == 1 and not mine.exists()
    assert all(p.exists() for p in others)
    mine = owned_wav(rec, 900, now)
    put(data / "history.jsonl", (hline(now) + "\n").encode())
    assert cli.main(["wipe", "--yes", "--config", str(cfg_file(tmp_path, data))]) == 1
    out = capsys.readouterr().out
    assert "wiped: 1 history entries, 1 recordings" in out and "left alone: 4" in out
    assert not mine.exists() and all(p.exists() for p in others[:4])


def test_a_relative_history_path_is_rejected_at_load_and_a_home_path_is_not(tmp_path):
    with pytest.raises(ValueError, match="history.path.*absolute"):
        load_config(tmp_path / "none.toml", overrides={"history.path": "rel/history.jsonl"})
    with pytest.raises(ValueError, match="history.path.*absolute"):
        load_config(write_config(tmp_path, '[history]\npath = "history.jsonl"\n'))
    cfg = load_config(tmp_path / "none.toml", overrides={"history.path": "~/x/history.jsonl"})
    assert cfg.history.path.is_absolute()
    cfg = load_config(tmp_path / "none.toml", overrides={"history.path": str(tmp_path / "h.jsonl")})
    assert cfg.history.path == tmp_path / "h.jsonl"


# ===========================================================================================
# 10. small items
# ===========================================================================================

def test_seed_config_never_follows_a_dangling_symlink(tmp_path):
    target = tmp_path / "elsewhere.toml"
    link = tmp_path / "config.toml"
    link.symlink_to(target)
    assert seed_config(link) is False
    assert not target.exists() and link.is_symlink()


def test_seed_config_leaves_no_file_it_could_not_write(monkeypatch, tmp_path):
    """A full disk. An empty file would count as the person's own settings from then on, and those
    keep the history forever and not for 90 days."""
    path = tmp_path / "config.toml"

    def cannot_be_written(name, flags):
        return os.open(name, os.O_CREAT | os.O_RDONLY, 0o600)

    with monkeypatch.context() as m:
        m.setattr(config, "open_private", cannot_be_written)
        with pytest.raises(OSError):
            seed_config(path)
    assert not path.exists()
    assert seed_config(path) is True and load_config(path).history.history_days == 90


def test_seed_config_creates_the_file_exclusively(monkeypatch, tmp_path):
    path = tmp_path / "sub" / "config.toml"
    assert seed_config(path) is True and path.read_text(encoding="utf-8") == config.SEED_CONFIG
    assert seed_config(path) is False


def probes():
    return dict(free_ram_gb=lambda: 8.0,
                whisper_cached=lambda size: True, input_devices=lambda: ["Mic"],
                mic_rms=lambda: 0.02, accessibility_trusted=lambda: True,
                paste_keycode=lambda: KeycodeResolution("ABC", 9, False),
                input_monitoring=lambda: True, secure_input_pid=lambda: None,
                openai_models=lambda base_url, key_env: ["m"],
                remote_health=lambda url, timeout: {"ok": True, "ready": True, "model": "m",
                                                    "device": "cuda"})


def privacy(cfg: Config) -> str:
    return next(c for c in run_checks(cfg, probes()) if c.name == "privacy").detail


def cfg_with(tmp_path, **overrides) -> Config:
    return load_config(tmp_path / "none.toml", overrides=overrides)


def own_server(base_url: str) -> dict:
    return {"refine.backend": "openai", "refine.model": "m", "refine.base_url": base_url}


@pytest.mark.parametrize("url", ["http://localhost:11434/v1", "http://127.0.0.1:11434/v1",
                                 "http://127.0.0.2:11434/v1", "http://[::1]:11434/v1",
                                 "http://LOCALHOST:11434/v1", "http://localhost",
                                 "https://localhost:8443/v1"])
def test_doctor_counts_every_form_of_this_machine_as_local_for_the_refiner(tmp_path, url):
    assert privacy(cfg_with(tmp_path, **own_server(url))).startswith(
        "remote host: none: Sayso sends only to a server on this Mac;")


def speech_server_at(tmp_path, url):
    """Built by hand: the settings do not load with every one of these (#23), and doctor still has
    to read the host right."""
    cfg = cfg_with(tmp_path, **{"stt.backend": "remote"})
    return dataclasses.replace(cfg, stt=dataclasses.replace(cfg.stt, remote_url=url))


@pytest.mark.parametrize("url", ["http://127.0.0.1:8765", "localhost:8765", "http://0.0.0.0:8765",
                                 "https://[::1]:8443/x"])
def test_doctor_counts_a_server_on_this_machine_as_local_too(tmp_path, url):
    assert privacy(speech_server_at(tmp_path, url)).startswith(
        "remote host: none: Sayso sends only to a server on this Mac;")


@pytest.mark.parametrize("url,shown", [("192.0.2.7:8765", "192.0.2.7"),
                                       ("http://Box.Example.COM:8765/x", "box.example.com"),
                                       ("box.example.com", "box.example.com")])
def test_doctor_names_a_remote_host_given_with_or_without_a_scheme(tmp_path, url, shown):
    assert privacy(speech_server_at(tmp_path, url)).startswith(f"remote host: {shown};")


def test_doctor_still_names_the_speech_server_and_the_clean_up_server(tmp_path):
    cfg = cfg_with(tmp_path, **{"stt.backend": "remote", "stt.remote_url": "https://api.example.com"},
                   **own_server("https://192.0.2.7:8443/v1"))
    assert privacy(cfg).startswith("remote hosts: api.example.com, 192.0.2.7;")


def test_a_history_path_that_is_a_folder_is_left_alone_and_reported(tmp_path, capsys):
    data = tmp_path / "data"
    (data / "history.jsonl").mkdir(parents=True)
    assert cli.main(["wipe", "--yes", "--config", str(cfg_file(tmp_path, data))]) == 1
    out = capsys.readouterr().out
    assert "left alone: 1" in out and "nothing to wipe" not in out
    assert (data / "history.jsonl").is_dir()


def test_the_dead_purge_audio_stub_is_gone_from_the_cli_tests():
    tree = ast.parse((ROOT / "tests" / "test_cli.py").read_text(encoding="utf-8"))
    stub = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "StubHistory")
    names = {f.name for f in stub.body if isinstance(f, ast.FunctionDef)}
    assert "prune" in names and "purge_audio" not in names


def test_the_prune_loop_checks_every_hour_not_every_day():
    assert inspect.signature(start_prune_loop).parameters["interval_s"].default == 3600


# ===========================================================================================
# 11. PRIVACY.md accuracy
# ===========================================================================================


def paragraphs(text: str) -> list[str]:
    return [re.sub(r"\s+", " ", p) for p in text.split("\n\n")]


def test_this_file_has_no_em_dash_and_no_literal_devanagari():
    source = Path(__file__).read_text(encoding="utf-8")
    assert "\u2014" not in source
    assert not re.search("[\u0900-\u097f]", source)
