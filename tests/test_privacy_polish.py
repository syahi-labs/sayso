"""Final polish: the lock never hangs a dictation, and says so when it blocks upkeep."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

from sayso.history import History

DAY = 86400


def _hold_lock_in_another_process(lock: Path):
    """Start a process that holds the flock on `lock`; returns the Popen (kill it to release)."""
    code = (
        "import fcntl, os, sys\n"
        f"fd = os.open({str(lock)!r}, os.O_CREAT | os.O_RDWR, 0o600)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "print('held', flush=True)\n"
        "sys.stdin.read()\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "held"
    return proc


def _release(proc) -> None:
    proc.stdin.close()
    proc.wait(timeout=10)
    proc.stdout.close()


def _line(epoch: float, text: str = "hello") -> str:
    ts = datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")
    return json.dumps({"ts": ts, "status": "ok", "raw": text}, ensure_ascii=False)


def test_an_append_under_a_lock_held_by_another_process_returns_and_still_writes(tmp_path):
    h = History(tmp_path / "history.jsonl")
    h.append({"status": "ok", "n": 1})
    other = _hold_lock_in_another_process(tmp_path / "history.jsonl.lock")
    try:
        t0 = time.monotonic()
        h.append({"status": "ok", "n": 2})
        elapsed = time.monotonic() - t0
    finally:
        _release(other)
    assert 1.5 < elapsed < 2.5       # it did wait, and it did give up
    rows = [json.loads(x) for x in h.path.read_text(encoding="utf-8").splitlines()]
    assert [r["n"] for r in rows] == [1, 2]


def test_an_append_waits_for_a_lock_that_frees_up_inside_the_window(tmp_path):
    h = History(tmp_path / "history.jsonl")
    h.append({"status": "ok", "n": 1})
    lock = tmp_path / "history.jsonl.lock"
    fd = os.open(lock, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    import threading
    timer = threading.Timer(0.3, lambda: (fcntl.flock(fd, fcntl.LOCK_UN), os.close(fd)))
    timer.start()
    try:
        t0 = time.monotonic()
        h.append({"status": "ok", "n": 2})
        assert time.monotonic() - t0 < 1.5
    finally:
        timer.join()
    assert len(h.path.read_text(encoding="utf-8").splitlines()) == 2


def test_a_prune_skipped_for_want_of_the_lock_warns_once_naming_only_the_lock(tmp_path, capsys):
    now = time.time()
    data = tmp_path / "data"
    data.mkdir()
    (data / "history.jsonl").write_text(_line(now - 200 * DAY, "secret words") + "\n",
                                        encoding="utf-8")
    (data / "decoy").write_bytes(b"")
    (data / "history.jsonl.lock").symlink_to(data / "decoy")   # O_NOFOLLOW refuses it
    h = History(data / "history.jsonl", history_days=90)
    assert h.prune(now) == (0, 0)
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert str(data / "history.jsonl.lock") in err
    assert "secret" not in err and "dictation is not affected" in err


def test_a_fresh_install_prune_stays_quiet(tmp_path, capsys):
    h = History(tmp_path / "data" / "history.jsonl", history_days=90)
    assert h.prune() == (0, 0)
    assert capsys.readouterr().err == ""


def test_last_ok_survives_a_final_line_cut_off_inside_a_devanagari_character(tmp_path):
    p = tmp_path / "history.jsonl"
    good = json.dumps({"status": "ok", "refined": "नमस्ते"}, ensure_ascii=False).encode("utf-8")
    cut = json.dumps({"status": "ok", "refined": "दुनिया"}, ensure_ascii=False).encode("utf-8")
    p.write_bytes(good + b"\n" + cut[:-4])     # ends partway through a multi-byte character
    with pytest.raises(UnicodeDecodeError):
        (cut[:-4]).decode("utf-8")
    assert History(p).last_ok()["refined"] == "नमस्ते"


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_stale_tmp_files_of_an_unreadable_folder_is_empty_not_an_error(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    h = History(data / "history.jsonl")
    os.chmod(data, 0o300)
    try:
        assert h._stale_tmp_files() == []
    finally:
        os.chmod(data, 0o700)
