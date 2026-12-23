"""History locking and retention validation.

It must stay free of the em dash (U+2014) and of literal Devanagari: every Devanagari string below is
an explicit \\u escape, per the repo's nukta warning (see CONTRIBUTING.md).

Every test works in a temp dir; the suite runs with HOME in a temp dir (tests/conftest.py).

Sections:
  1  the cross-process lock under a symlinked data folder, and never skipped silently
  2  the in-process lock is not re-entrant, and says so
  3  whole-number retention values only
  4  seeding: an existing data folder is not fresh; the starter recordings value is 3
  5  doctor on a malformed URL
  6  `sayso init` validates the config
  7  leftover temp files are cleaned even with history_days = 0
  8  hermetic suite: the model cache is pointed at the real one, for slow tests too
  9  F_FULLFSYNC
 11  the prune interval constant
"""
from __future__ import annotations

import dataclasses
import fcntl
import inspect
import json
import os
import re
import stat
import subprocess
import sys
import threading
import time
import tomllib
from datetime import datetime
from pathlib import Path

import pytest

from sayso import cli, config
from sayso import history as history_module
from sayso.config import Config, HistoryCfg, load_config, seed_config
from sayso.doctor import run_checks
from sayso.history import PRUNE_INTERVAL_S, History
from sayso.keylayout import KeycodeResolution

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400


# ---- helpers --------------------------------------------------------------------------------

def stamp(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")


def hline(epoch: float, text: str = "hello") -> str:
    return json.dumps({"ts": stamp(epoch), "status": "ok", "raw": text}, ensure_ascii=False)


def put(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return path


def write_config(tmp_path, body: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(body, encoding="utf-8")
    return path


def cfg_file(tmp_path, data: Path, extra: str = "") -> Path:
    return write_config(tmp_path, f'[history]\npath = "{data / "history.jsonl"}"\n{extra}')


def symlinked_data(tmp_path):
    """(real data dir, a path to it through a symlink). The normal ~/.local/share arrangement."""
    real = tmp_path / "real-data"
    real.mkdir()
    link = tmp_path / "linked-data"
    link.symlink_to(real, target_is_directory=True)
    return real, link


# ===========================================================================================
# 1. the cross-process lock
# ===========================================================================================

WORKER = """
import sys, time
from datetime import datetime, timedelta
from sayso.history import History

role, path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
h = History(path, history_days=1)
old = (datetime.now().astimezone() - timedelta(days=40)).isoformat(timespec="seconds")
if role == "append":
    for i in range(n):
        h.append({"status": "ok", "n": i, "who": "keep"})
        h.append({"status": "ok", "ts": old, "who": "old"})
else:
    for _ in range(n):
        h.purge_history()
        time.sleep(0.001)
"""


def _spawn(role: str, path: Path, n: int) -> subprocess.Popen:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    return subprocess.Popen([sys.executable, "-c", WORKER, role, str(path), str(n)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _two_processes_never_lose_a_line(history_path: Path, read_path: Path) -> None:
    keep = 500
    appender, pruner = _spawn("append", history_path, keep), _spawn("prune", history_path, 400)
    for proc in (appender, pruner):
        out, err = proc.communicate(timeout=120)
        assert proc.returncode == 0, err.decode()[-400:]
    History(history_path, history_days=1).purge_history()           # one last pass
    rows = [json.loads(line) for line in read_path.read_text(encoding="utf-8").splitlines() if line]
    assert sorted(r["n"] for r in rows if r.get("who") == "keep") == list(range(keep))
    assert not [r for r in rows if r.get("who") == "old"]


def test_two_processes_appending_and_pruning_through_a_symlinked_data_folder_lose_nothing(tmp_path):
    real, link = symlinked_data(tmp_path)
    put(real / "history.jsonl", b"")
    _two_processes_never_lose_a_line(link / "history.jsonl", real / "history.jsonl")
    assert (real / "history.jsonl.lock").is_file()


def test_two_processes_without_a_symlink_still_lose_nothing(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    put(data / "history.jsonl", b"")
    _two_processes_never_lose_a_line(data / "history.jsonl", data / "history.jsonl")


def test_the_lock_is_held_while_the_rewrite_is_replaced(monkeypatch, tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=90)
    put(h.path, (hline(now - 200 * DAY) + "\n" + hline(now) + "\n").encode())
    held_during_replace = []
    real_replace = os.replace

    def spy(src, dst, *args, **kwargs):
        probe = os.open(tmp_path / "history.jsonl.lock", os.O_RDWR)
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held_during_replace.append(False)
            fcntl.flock(probe, fcntl.LOCK_UN)
        except BlockingIOError:
            held_during_replace.append(True)
        finally:
            os.close(probe)
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", spy)
    assert h.purge_history(now) == 1
    assert held_during_replace == [True]


def test_a_prune_and_a_wipe_through_a_symlinked_data_folder_take_the_lock(tmp_path):
    now = time.time()
    real, link = symlinked_data(tmp_path)
    h = History(link / "history.jsonl", history_days=90)
    put(real / "history.jsonl", (hline(now - 200 * DAY) + "\n" + hline(now) + "\n").encode())
    assert h.purge_history(now) == 1
    assert (real / "history.jsonl.lock").is_file()
    assert h.wipe()[:2] == (1, 0)
    assert not (real / "history.jsonl").exists()


def _lock_that_cannot_be_opened(data: Path) -> Path:
    """history.jsonl.lock as a symlink: opened with O_NOFOLLOW it is refused."""
    decoy = data.parent / "decoy-lock"
    decoy.write_bytes(b"")
    lock = data / "history.jsonl.lock"
    lock.symlink_to(decoy)
    return lock


def test_without_the_lock_a_prune_does_nothing_and_leaves_the_temp_files(tmp_path):
    now = time.time()
    data = tmp_path / "data"
    h = History(data / "history.jsonl", history_days=90)
    raw = (hline(now - 200 * DAY) + "\n" + hline(now) + "\n").encode()
    put(h.path, raw)
    stale = put(data / "history.jsonl.prune-tmpabcd", b"someone else's live rewrite")
    _lock_that_cannot_be_opened(data)
    assert h.purge_history(now) == 0
    assert h.path.read_bytes() == raw and stale.exists()
    assert h.prune(now) == (0, 0)


def test_without_the_lock_a_wipe_that_finds_nothing_says_so_too(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    _lock_that_cannot_be_opened(data)
    assert cli.main(["wipe", "--yes", "--config", str(cfg_file(tmp_path, data))]) == 1
    out, err = capsys.readouterr()
    assert (f"could not lock {data / 'history.jsonl.lock'}; nothing was deleted "
            "(0 history entries, 0 recordings remain)") in err and "nothing to wipe" not in out


def test_without_the_lock_a_wipe_deletes_nothing_says_so_and_exits_1(tmp_path, capsys):
    now = time.time()
    data = tmp_path / "data"
    put(data / "history.jsonl", (hline(now) + "\n" + hline(now) + "\n").encode())
    put(data / "recordings" / "20260101T000000-abcdef.wav", b"RIFF")
    _lock_that_cannot_be_opened(data)
    assert cli.main(["wipe", "--yes", "--config", str(cfg_file(tmp_path, data))]) == 1
    err = capsys.readouterr().err
    assert (f"could not lock {data / 'history.jsonl.lock'}; nothing was deleted "
            f"(2 history entries, 1 recordings remain)") in err
    assert (data / "history.jsonl").exists()
    assert (data / "recordings" / "20260101T000000-abcdef.wav").exists()


def test_the_wipe_of_a_missing_data_folder_is_still_nothing_to_wipe(tmp_path, capsys):
    cfg = cfg_file(tmp_path, tmp_path / "never-made")
    assert cli.main(["wipe", "--yes", "--config", str(cfg)]) == 0
    assert "nothing to wipe" in capsys.readouterr().out
    assert not (tmp_path / "never-made").exists()


def test_an_append_still_writes_when_the_lock_cannot_be_taken(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _lock_that_cannot_be_opened(data)
    h = History(data / "history.jsonl")
    h.append({"status": "ok", "n": 1})
    assert json.loads((data / "history.jsonl").read_text(encoding="utf-8"))["n"] == 1


# ===========================================================================================
# 2. the in-process lock
# ===========================================================================================

def test_the_in_process_lock_is_a_plain_lock_and_the_class_says_it_is_not_reentrant(tmp_path):
    h = History(tmp_path / "history.jsonl")
    assert type(h._lock) is type(threading.Lock())
    assert "not re-entrant" in inspect.getsource(History).lower()


def test_threads_mixing_append_prune_and_wipe_never_deadlock_or_lose_a_kept_line(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=1)
    put(h.path, b"")
    errors = []

    def work(who):
        try:
            for i in range(30):
                h.append({"status": "ok", "who": who, "n": i})
                h.purge_history()
        except Exception as exc:                        # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(w,), daemon=True) for w in "abcd"]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive(), "a thread is stuck: the lock deadlocked"
    assert not errors
    rows = [json.loads(line) for line in h.path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 120


# ===========================================================================================
# 3. whole-number retention values only
# ===========================================================================================

@pytest.mark.parametrize("key", ["history.history_days", "history.recordings_days"])
@pytest.mark.parametrize("value", [0.5, -0.9, 13.5, 0.0001])
def test_a_fractional_retention_is_rejected_not_truncated(tmp_path, key, value):
    with pytest.raises(ValueError, match=re.escape(key)):
        load_config(tmp_path / "none.toml", overrides={key: value})
    section, name = key.split(".")
    with pytest.raises(ValueError, match=re.escape(key)):
        load_config(write_config(tmp_path, f"[{section}]\n{name} = {value}\n"))


def test_a_whole_float_and_a_whole_int_still_load(tmp_path):
    cfg = load_config(tmp_path / "none.toml", overrides={"history.history_days": 7.0,
                                                         "history.recordings_days": 0})
    assert (cfg.history.history_days, cfg.history.recordings_days) == (7, 0)


@pytest.mark.parametrize("flag", ["history.history_days=0.5", "history.recordings_days=-0.9"])
def test_every_command_rejects_a_fractional_retention_from_the_command_line(tmp_path, capsys, flag):
    # `vocab` only reads a (temp) vocabulary file: on code that does not yet reject the value it
    # still has no side effects, unlike `doctor`, which probes the real microphone.
    code = cli.main(["vocab", "--config", str(tmp_path / "none.toml"), "--set", flag])
    assert code == 2 and flag.split("=")[0] in capsys.readouterr().err


# ===========================================================================================
# 4. seeding
# ===========================================================================================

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


class _StubHistory:
    def prune(self, now=None):
        return (0, 0)


@pytest.fixture
def run_with(monkeypatch):
    seen = []

    def go(*argv):
        def build(cfg, **kw):
            seen.append(cfg)
            return _Session(_StubHistory())

        monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
        monkeypatch.setattr(cli, "build_session", build)
        monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, s: None)
        return cli.main(["run", *argv]), seen

    return go


def test_the_starter_config_never_raises_audio_retention_above_the_code_default():
    starter = tomllib.loads(config.SEED_CONFIG)["history"]
    assert starter == {"recordings_days": 3, "history_days": 90}
    assert starter["recordings_days"] <= HistoryCfg().keep_audio_days


def test_a_first_run_seeds_three_and_ninety_and_says_so(monkeypatch, tmp_path, run_with, capsys):
    default = tmp_path / "fresh" / "config.toml"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", default)
    code, seen = run_with("--set", f"history.path={tmp_path / 'fresh' / 'data' / 'history.jsonl'}")
    assert code == 0
    assert (seen[-1].history.recordings_days, seen[-1].history.history_days) == (3, 90)
    assert "recordings 3 days" in capsys.readouterr().out


def test_an_existing_data_folder_means_not_a_fresh_install(monkeypatch, tmp_path, run_with):
    default = tmp_path / "cfg" / "config.toml"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", default)
    data = tmp_path / "data"
    data.mkdir()
    code, seen = run_with("--set", f"history.path={data / 'history.jsonl'}")
    assert code == 0 and not default.exists()
    assert (seen[-1].history.recordings_days, seen[-1].history.history_days) == (None, 0)


def test_after_a_wipe_the_next_run_is_not_seeded(monkeypatch, tmp_path, run_with):
    """The wipe leaves the (empty) data folder and its lock file; that is still an existing install."""
    default = tmp_path / "cfg" / "config.toml"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", default)
    data = tmp_path / "data"
    h = History(data / "history.jsonl")
    h.append({"status": "ok"})
    assert cli.main(["wipe", "--yes", "--config", str(cfg_file(tmp_path, data))]) == 0
    assert not (data / "history.jsonl").exists() and data.is_dir()
    code, _ = run_with("--set", f"history.path={data / 'history.jsonl'}")
    assert code == 0 and not default.exists()


# ===========================================================================================
# 5. doctor on a malformed URL
# ===========================================================================================

def probes():
    return dict(free_ram_gb=lambda: 8.0,
                whisper_cached=lambda size: True, input_devices=lambda: ["Mic"],
                mic_rms=lambda: 0.02, accessibility_trusted=lambda: True,
                paste_keycode=lambda: KeycodeResolution("ABC", 9, False),
                input_monitoring=lambda: True, secure_input_pid=lambda: None,
                remote_health=lambda url, timeout: {"ok": True, "ready": True, "model": "m",
                                                    "device": "cuda"})


def privacy(cfg: Config) -> str:
    return next(c for c in run_checks(cfg, probes()) if c.name == "privacy").detail


@pytest.mark.parametrize("bad", ["http://[::1", "http://[bad", "[::1"])
def test_a_malformed_url_does_not_crash_doctor_and_counts_as_remote(tmp_path, bad):
    cfg = load_config(tmp_path / "none.toml", overrides={"stt.backend": "remote"})
    # Built by hand: the settings do not load with such an address (#23).
    cfg = dataclasses.replace(cfg, stt=dataclasses.replace(cfg.stt, remote_url=bad))
    detail = privacy(cfg)
    assert detail.startswith("remote host: ") and "none: local only" not in detail


# ===========================================================================================
# 6. `sayso init` validates the config
# ===========================================================================================

@pytest.mark.parametrize("argv", [["init"], ["run"]])
def test_init_and_run_reject_a_negative_retention_like_every_other_command(tmp_path, capsys, argv):
    path = tmp_path / "config.toml"
    code = cli.main([*argv, "--config", str(path),
                     "--set", f"history.path={tmp_path / 'data' / 'history.jsonl'}",
                     "--set", "history.history_days=-1"])
    captured = capsys.readouterr()
    assert code == 2 and "config error" in captured.err and "history.history_days" in captured.err
    assert not path.exists()


def test_init_over_an_existing_config_with_a_bad_value_is_an_error_and_changes_nothing(tmp_path, capsys):
    path = write_config(tmp_path, "[history]\nhistory_days = -3\n")
    before = path.read_bytes()
    assert cli.main(["init", "--config", str(path)]) == 2
    assert "config error" in capsys.readouterr().err
    assert path.read_bytes() == before


def test_init_with_a_fractional_value_is_an_error_too(tmp_path, capsys):
    path = tmp_path / "config.toml"
    assert cli.main(["init", "--config", str(path), "--set", "history.recordings_days=0.5"]) == 2
    assert not path.exists()


# ===========================================================================================
# 7. leftover temp files are cleaned even with history_days = 0
# ===========================================================================================

def test_a_stale_prune_temp_file_is_removed_under_the_lock_even_when_history_is_kept_forever(tmp_path):
    h = History(tmp_path / "history.jsonl", history_days=0)
    h.append({"status": "ok"})
    before = h.path.read_bytes()
    stale = put(tmp_path / "history.jsonl.prune-tmpabcd", b"leftover")
    assert h.purge_history() == 0
    assert not stale.exists() and h.path.read_bytes() == before
    stale = put(tmp_path / "history.jsonl.prune-tmpefgh", b"leftover")
    assert h.prune() == (0, 0)
    assert not stale.exists()


def test_that_cleanup_waits_for_the_lock(tmp_path):
    h = History(tmp_path / "history.jsonl", history_days=0)
    h.append({"status": "ok"})
    stale = put(tmp_path / "history.jsonl.prune-tmpabcd", b"another process's live rewrite")
    fd = os.open(tmp_path / "history.jsonl.lock", os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    done = threading.Event()
    threading.Thread(target=lambda: (h.purge_history(), done.set()), daemon=True).start()
    try:
        assert not done.wait(0.4) and stale.exists()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    assert done.wait(5) and not stale.exists()


# ===========================================================================================
# 8. hermetic suite: the model cache
# ===========================================================================================

def test_the_model_cache_is_pointed_at_the_real_one_while_home_is_a_temp_dir():
    import conftest
    from sayso.stt import whisper_local

    assert Path.home() != conftest.REAL_HOME
    assert whisper_local.hub_cache_dir() == (conftest.REAL_HOME / ".cache" / "huggingface"
                                             / "hub").resolve()
    assert os.environ["HF_HOME"] == str(conftest.REAL_HOME / ".cache" / "huggingface")


def test_slow_tests_get_the_temp_home_too_and_the_stale_docstring_is_gone():
    import conftest

    source = inspect.getsource(conftest)
    assert 'get_closest_marker("slow")' not in inspect.getsource(conftest.isolate_home)
    assert "keep the real HOME" not in source
    assert "Redirecting HOME would" not in source


# ===========================================================================================
# 9. F_FULLFSYNC
# ===========================================================================================

def _rewrite_fixture(tmp_path):
    now = time.time()
    h = History(tmp_path / "history.jsonl", history_days=90)
    put(h.path, (hline(now - 200 * DAY) + "\n" + hline(now) + "\n").encode())
    return h, now


def _kind(fd: int) -> str:
    return "dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"


def test_the_rewrite_and_its_folder_are_flushed_with_f_fullfsync_when_it_exists(monkeypatch, tmp_path):
    h, now = _rewrite_fixture(tmp_path)
    monkeypatch.setattr(fcntl, "F_FULLFSYNC", 51, raising=False)
    full, plain, real = [], [], fcntl.fcntl
    monkeypatch.setattr(fcntl, "fcntl",
                        lambda fd, cmd, *a: (full.append(_kind(fd)) or 0) if cmd == 51
                        else real(fd, cmd, *a))
    monkeypatch.setattr(os, "fsync", lambda fd: plain.append(_kind(fd)))
    assert h.purge_history(now) == 1
    assert full == ["file", "dir"] and plain == []


def test_a_failing_f_fullfsync_falls_back_to_fsync(monkeypatch, tmp_path):
    h, now = _rewrite_fixture(tmp_path)
    monkeypatch.setattr(fcntl, "F_FULLFSYNC", 51, raising=False)
    real = fcntl.fcntl

    def refuse(fd, cmd, *a):
        if cmd == 51:
            raise OSError(22, "not supported here")
        return real(fd, cmd, *a)

    plain, real_fsync = [], os.fsync
    monkeypatch.setattr(fcntl, "fcntl", refuse)
    monkeypatch.setattr(os, "fsync", lambda fd: (plain.append(_kind(fd)), real_fsync(fd))[1])
    assert h.purge_history(now) == 1
    assert plain == ["file", "dir"]


def test_without_f_fullfsync_plain_fsync_is_used(monkeypatch, tmp_path):
    h, now = _rewrite_fixture(tmp_path)
    monkeypatch.delattr(fcntl, "F_FULLFSYNC", raising=False)
    plain, real_fsync = [], os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (plain.append(_kind(fd)), real_fsync(fd))[1])
    assert h.purge_history(now) == 1
    assert plain == ["file", "dir"]


# ===========================================================================================
# 10. PRIVACY.md and README wording
# ===========================================================================================


def paragraphs(text: str) -> list[str]:
    return [re.sub(r"\s+", " ", p) for p in text.split("\n\n")]


# ===========================================================================================
# 11. the prune interval constant
# ===========================================================================================

def test_run_starts_the_loop_at_the_named_interval_not_a_literal(monkeypatch, tmp_path, run_with):
    calls = []
    monkeypatch.setattr(cli, "start_prune_loop",
                        lambda *a, **kw: (calls.append((a, kw)), threading.Event())[1])
    code, _ = run_with("--config", str(tmp_path / "none.toml"))
    assert code == 0 and len(calls) == 1
    a, kw = calls[0]
    assert kw.get("interval_s", PRUNE_INTERVAL_S) == PRUNE_INTERVAL_S == 3600
    assert "3600" not in inspect.getsource(cli.cmd_run)


def test_this_file_has_no_em_dash_and_no_literal_devanagari():
    source = Path(__file__).read_text(encoding="utf-8")
    assert "\u2014" not in source
    assert not re.search("[\u0900-\u097f]", source)
