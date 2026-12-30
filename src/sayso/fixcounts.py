"""Local fix-rate counters: how many dictations were pasted, and how many of them the user then
fixed. Counts only. The file never holds text, an app name or audio, and nothing reads it but
this Mac (`sayso stats` and the menu bar app).

"Fixed" (the internal name; the user sees "said again within 30 s") is the one signal the app
can see today without reading any text: the user started another dictation within 30 seconds of
a paste, which usually means they said it again because the first try came out wrong. It is an
upper bound: two quick dictations in a row that were both fine count too. Undo to raw and the
fix strip will add their own signals when they exist.

The file is `fix-counts.json` beside `history.jsonl`, mode 0600, written whole through a temp
file, an fsync and a rename, under an exclusive flock on `fix-counts.json.lock` so two Sayso
processes never lose each other's counts. A file that cannot be read or does not look right is
treated as empty and is replaced on the next write. Counting follows `history.enabled`: with
history off nothing is written here either. The code that writes counts decides that, each time
it starts a session (`chain(..., enabled=)`); reading the counts never changes it."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import tempfile
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

from .config import Config

FILE_NAME = "fix-counts.json"
VERSION = 1
REDICTATE_WINDOW_S = 30.0
# Weekly buckets kept; older weeks drop out of the file (the all-time total keeps them).
KEEP_WEEKS = 26
# How long a count waits for another process holding the lock before it is skipped (a dictation
# must never hang on it), and how long a reset waits before it gives up and says so.
OBSERVE_LOCK_WAIT_S = 2.0
RESET_LOCK_WAIT_S = 5.0
LOCK_POLL_S = 0.05
_WEEK = re.compile(r"[0-9]{4}-W(0[1-9]|[1-4][0-9]|5[0-3])")


def sleep_counting_clock() -> float:
    """Seconds on a clock that keeps running while the Mac sleeps. time.monotonic() on macOS is
    mach_absolute_time, which stops during sleep: a paste before the lid closes and a dictation
    just after it opens would look 5 s apart and count as said again."""
    return time.clock_gettime(time.CLOCK_MONOTONIC)

# Every label that can reach the file. Anything else is written as "other", so a backend or
# model name from a server can never land in it.
_TIERS = {"basic": "basic", "smart": "smart", "openai": "power", "none": "none"}
_BACKENDS = {"whispercpp": "whispercpp", "whisper": "whisper", "remote": "remote",
             "whisper(fallback)": "fallback"}
# In the order in which `sayso stats` lists them: the levels as in the Sayso window, then servers.
TIER_LABELS = ("none", "basic", "smart", "power", "server", "other")
BACKEND_LABELS = ("whispercpp", "whisper", "remote", "fallback", "other")
# What `sayso stats` says in place of a label of the file: the names the app has for the levels.
TIER_NAMES = {"none": "Off", "basic": "Light", "smart": "Polished", "power": "your own server",
              "server": "speech server"}


def tier_label(refine_backend: object) -> str:
    name = str(refine_backend or "")
    if name.startswith("server:"):
        return "server"
    return _TIERS.get(name, "other")


def backend_label(stt_backend: object) -> str:
    return _BACKENDS.get(str(stt_backend or ""), "other")


def week_key(day: date) -> str:
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"


def _pair(value: object) -> dict[str, int]:
    """{"pasted": n, "fixed": m} from whatever was in the file; anything odd becomes 0."""
    out = {"pasted": 0, "fixed": 0}
    if isinstance(value, dict):
        for key in out:
            n = value.get(key)
            if isinstance(n, int) and not isinstance(n, bool) and n >= 0:
                out[key] = n
    out["fixed"] = min(out["fixed"], out["pasted"])
    return out


def _labelled(value: object, labels: tuple[str, ...]) -> dict[str, dict[str, int]]:
    if not isinstance(value, dict):
        return {}
    return {k: _pair(v) for k, v in value.items() if k in labels}


def _valid_week(key: object) -> bool:
    """ASCII digits, weeks 01 to 53, and a year other than 0000."""
    return isinstance(key, str) and _WEEK.fullmatch(key) is not None and key[:4] != "0000"


def empty() -> dict:
    return {"version": VERSION, "total": {"pasted": 0, "fixed": 0}, "weeks": {}}


def sanitize(data: object) -> dict:
    """Keep only what this module writes: known keys, known labels, non-negative integers."""
    if not isinstance(data, dict):
        return empty()
    version = data.get("version")
    if type(version) is not int or version != VERSION:   # not True, not 1.0
        return empty()
    out = empty()
    out["total"] = _pair(data.get("total"))
    weeks = data.get("weeks")
    if isinstance(weeks, dict):
        for key, week in weeks.items():
            if not _valid_week(key) or not isinstance(week, dict):
                continue
            entry = _pair(week)
            entry["tiers"] = _labelled(week.get("tiers"), TIER_LABELS)
            entry["backends"] = _labelled(week.get("backends"), BACKEND_LABELS)
            out["weeks"][key] = entry
    return out


def path_for(cfg: Config) -> Path:
    return cfg.history.path.parent / FILE_NAME


class FixCounts:
    def __init__(self, path: Path, enabled: bool = True,
                 clock: Callable[[], float] = sleep_counting_clock,
                 today: Callable[[], date] = date.today) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self._clock = clock
        self._today = today
        self._lock = threading.Lock()
        self._lock_path = self.path.parent / (self.path.name + ".lock")
        # The last paste not yet counted as fixed: (time on the sleep-counting clock, week, tier,
        # backend). In memory only, so a restart starts a fresh window.
        self._last: tuple[float, str, str, str] | None = None

    # ---- reading -----------------------------------------------------------------------------

    def load(self) -> dict:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return empty()
        try:
            return sanitize(json.loads(raw))
        except Exception:  # noqa: BLE001 - bad JSON, and RecursionError from a deeply nested file
            return empty()

    def current_week(self) -> str:
        return week_key(self._today())

    def this_week(self) -> dict[str, int]:
        return _pair(self.load()["weeks"].get(self.current_week()))

    # ---- writing -----------------------------------------------------------------------------

    def observe(self, rec: dict) -> None:
        """Called with every finished dictation record. Never raises: a full disk must not break
        dictation. Reads only status flags, timings and backend names from the record."""
        try:
            self._observe(rec)
        except Exception:  # noqa: BLE001 - counting is best effort
            pass

    def _observe(self, rec: dict) -> None:
        if not self.enabled or rec.get("status") != "ok" or rec.get("injected") is not True:
            return
        now = self._clock()
        # When this recording started, worked back from its own timings: the record is
        # finished just after the paste, so start = now - total time - audio length.
        latency = rec.get("latency_ms")
        total_ms = latency.get("total", 0) if isinstance(latency, dict) else 0
        audio_s = rec.get("audio_s", 0)
        try:
            started = now - float(total_ms) / 1000.0 - float(audio_s)
        except (TypeError, ValueError):
            started = now
        week = week_key(self._today())
        tier = tier_label(rec.get("refine_backend"))
        backend = backend_label(rec.get("stt_backend"))
        with self._locked(OBSERVE_LOCK_WAIT_S) as held:
            if not held:
                return   # another process held the lock throughout: skip, never hang dictation
            fixed = None
            if self._last is not None and started - self._last[0] <= REDICTATE_WINDOW_S:
                fixed = self._last
            data = self.load()
            # The fix first: after a reset (here or from `sayso stats --reset` in another
            # process) the earlier paste's week is gone, and a paste from before the reset
            # must not count.
            if fixed is not None:
                self._bump(data, fixed[1], fixed[2], fixed[3], "fixed")
            self._bump(data, week, tier, backend, "pasted")
            self._write(data)
            self._last = (now, week, tier, backend)

    @staticmethod
    def _bump(data: dict, week: str, tier: str, backend: str, key: str) -> None:
        entry = data["weeks"].get(week)
        if entry is None:
            if key == "fixed":
                return   # that paste's week has aged out of the file: nothing to fix
            entry = data["weeks"][week] = {"pasted": 0, "fixed": 0, "tiers": {}, "backends": {}}
        data["total"][key] += 1
        entry[key] += 1
        entry["tiers"].setdefault(tier, {"pasted": 0, "fixed": 0})[key] += 1
        entry["backends"].setdefault(backend, {"pasted": 0, "fixed": 0})[key] += 1

    def reset(self) -> None:
        """Zero the counts. Raises TimeoutError (an OSError) when another process kept the lock
        for RESET_LOCK_WAIT_S, so the caller can say the reset did not happen."""
        with self._locked(RESET_LOCK_WAIT_S) as held:
            if not held:
                raise TimeoutError(f"{self._lock_path} is held by another Sayso process")
            self._last = None
            self._write(empty())

    @contextlib.contextmanager
    def _locked(self, wait_s: float):
        """The in-process lock, then an exclusive flock on the lock file, like history.py.
        Yields False when either could not be had within wait_s seconds."""
        deadline = time.monotonic() + wait_s
        if not self._lock.acquire(timeout=wait_s):
            yield False
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            yield False
                            return
                        time.sleep(LOCK_POLL_S)
                yield True
            finally:
                os.close(fd)   # closing the descriptor releases the flock
        finally:
            self._lock.release()

    def _write(self, data: dict) -> None:
        weeks = data["weeks"]
        # A week more than one week ahead can only come from a clock that was set ahead. It would
        # sort last and never age out, so it is dropped here. One week of slack, so a clock set
        # back by a few days does not throw away the real current week.
        latest = week_key(self._today() + timedelta(days=7))
        for key in [k for k in weeks if k > latest]:
            del weeks[key]
        for old in sorted(weeks)[:-KEEP_WEEKS]:
            del weeks[old]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=FILE_NAME + ".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                os.fchmod(f.fileno(), 0o600)
                json.dump(data, f, indent=1, sort_keys=True)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def chain(self, on_record: Callable[[dict], None] | None,
              enabled: bool | Callable[[], bool] = True) -> Callable[[dict], None]:
        """An on_record that counts first (only when `enabled`, which callers take from
        cfg.history.enabled for this session, or a callable asked at each record so history
        turned off while running stops the counting too), then hands the record on."""
        def record(rec: dict) -> None:
            if enabled() if callable(enabled) else enabled:
                self.observe(rec)
            if on_record is not None:
                on_record(rec)
        return record


_shared: dict[Path, FixCounts] = {}
_shared_lock = threading.Lock()


def for_config(cfg: Config) -> FixCounts:
    """One counter per file in this process, so a reset from the menu also forgets the paste
    the running session would otherwise count as fixed after it. Whether a session counts is
    not decided here but by `chain(..., enabled=)`, so a menu open can never change it."""
    path = path_for(cfg)
    with _shared_lock:
        counts = _shared.get(path)
        if counts is None:
            counts = _shared[path] = FixCounts(path)
        return counts


def _rate(pair: dict[str, int]) -> str:
    if not pair["pasted"]:
        return f"{pair['fixed']} of {pair['pasted']}"
    return f"{pair['fixed']} of {pair['pasted']} ({100 * pair['fixed'] / pair['pasted']:.0f}%)"


def report(counts: FixCounts, enabled: bool = True) -> list[str]:
    """The lines `sayso stats` prints."""
    data = counts.load()
    key = counts.current_week()
    week = data["weeks"].get(key, {"pasted": 0, "fixed": 0, "tiers": {}, "backends": {}})
    lines = [f"said again within {REDICTATE_WINDOW_S:.0f} s of a paste, counts only, no text",
             f"this week ({key}): {_rate(_pair(week))}",
             f"all time: {_rate(data['total'])}"]
    for title, group, labels in (("by clean-up level", "tiers", TIER_LABELS),
                                 ("by speech backend", "backends", sorted(BACKEND_LABELS))):
        pairs = week.get(group, {})
        parts = [f"{TIER_NAMES.get(label, label)} {_rate(pairs[label])}"
                 for label in labels if label in pairs]
        if parts:
            lines.append(f"{title} this week: " + ", ".join(parts))
    if not enabled:
        lines.append("counting is off because history.enabled is false")
    lines.append(f"file: {counts.path}")
    return lines
