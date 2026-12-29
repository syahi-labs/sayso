"""One JSON line per dictation, and optionally the audio that produced it.

The file holds everything ever dictated in plaintext, so it is created 0600. The recordings
directory beside it is 0700 and each wav in it is 0600, for the same reason: a bad transcript
is only diagnosable if you can still hear what was actually said, and what was said is private.
Retention is bounded (`history.recordings_days` and `history.history_days`, purged once Sayso is
ready to dictate and then every hour). See PRIVACY.md for exactly what is kept, where, and for
how long."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
import sys
import tempfile
import threading
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

AUDIO_DIR_NAME = "recordings"
SECONDS_PER_DAY = 86400
PRUNE_INTERVAL_S = 3600  # one hour; a Mac asleep when a daily timer fires would go days between prunes
# A recording written in the last hour may belong to a dictation still in flight; do not prune it.
IN_FLIGHT_GRACE_S = 3600
# How long a new dictation waits for the cross-process lock before it is written without it.
APPEND_LOCK_WAIT_S = 2.0
LOCK_POLL_S = 0.05
# What `History.remove` returns when the line is gone and the recording it names may not be.
RECORDING_STAYED = "recording stayed"

# Filename written by save_audio: timestamp, dash, six lower-case hex digits, .wav.
REC_RE = re.compile(r"\d{8}T\d{6}-[0-9a-f]{6}\.wav")


def audio_policy(keep_audio_days: int, recordings_days: int | None) -> tuple[bool, int]:
    """Return (saved, window_days). window_days of 0 means forever."""
    if keep_audio_days <= 0:
        return False, 0
    if recordings_days is not None:
        return True, recordings_days
    return True, keep_audio_days


def describe_retention(enabled: bool, keep_audio_days: int, recordings_days: int | None,
                       history_days: int) -> tuple[str, str]:
    """Return the (recordings, history) phrases the doctor prints."""
    saved, window = audio_policy(keep_audio_days, recordings_days)
    if not enabled or not saved:
        recordings = "not saved"
    elif window == 0:
        recordings = "kept forever"
    else:
        recordings = f"kept {window} days"
    if not enabled:
        history = "off"
    elif history_days == 0:
        history = "kept forever"
    else:
        history = f"kept {history_days} days"
    return recordings, history


def _write_all(fd: int, data: bytes) -> None:
    """`os.write` until every byte is out. A single call may write less than asked (a full disk
    returns the short count instead of raising), and a short write into the temp file of a
    history rewrite would replace the history with a truncated copy."""
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def _fsync(fd: int) -> None:
    """Flush fd to permanent storage. On macOS prefer F_FULLFSYNC; fall back to os.fsync."""
    full = getattr(fcntl, "F_FULLFSYNC", None)
    if full is not None:
        try:
            fcntl.fcntl(fd, full)
            return
        except OSError:
            pass
    os.fsync(fd)


def retention_warning(exc: BaseException) -> None:
    """One-line stderr warning: a retention failure is not a dictation failure."""
    print(f"warning: retention pruning failed ({type(exc).__name__}); dictation is not affected",
          file=sys.stderr)


def retention_lock_warning(lock_path: Path) -> None:
    """One-line stderr warning: pruning was skipped because the lock could not be taken. Names
    the lock file only, never any dictated text."""
    print(f"warning: retention pruning skipped, could not lock {lock_path}; "
          f"dictation is not affected", file=sys.stderr)


class WipeLockError(Exception):
    """`History.wipe` could not take the lock, so it deleted nothing. `lock_path` is the file."""

    def __init__(self, lock_path: Path) -> None:
        super().__init__(f"could not lock {lock_path}")
        self.lock_path = lock_path


class History:
    def __init__(self, path: Path, enabled: bool = True, keep_audio_days: int = 0,
                 recordings_days: int | None = None, history_days: int = 0) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self.keep_audio_days = keep_audio_days
        self.recordings_days = recordings_days
        self.history_days = history_days
        # not re-entrant: a locked method must never call another locked method
        self._lock = threading.Lock()
        self._lock_path = self.path.parent / (self.path.name + ".lock")

    def mark(self) -> int | None:
        """A number that changes each time the history starts anew: it was wiped, or its file was
        made again after someone deleted it. Compared with an earlier one, it says whether a text
        kept in memory is older than that. None before the first time. A stat, no read."""
        try:
            return os.stat(self._lock_path).st_mtime_ns
        except OSError:
            return None

    def start_anew(self) -> None:
        """The part of `wipe` that is left when there is nothing to delete: move `mark`, so that the
        running app forgets a text that has no line. It makes no folder. Raises WipeLockError when
        the lock cannot be taken."""
        with self._locked() as held:
            if held:
                self._move_mark()
            elif os.path.isdir(self.path.parent):
                raise WipeLockError(self._lock_path)

    def _move_mark(self) -> None:
        """Move `mark` on. It is the time of the lock file, which nothing else sets and no wipe
        deletes. Every process sees it: `sayso wipe` runs beside the app."""
        with contextlib.suppress(OSError):
            os.utime(self._lock_path)

    @property
    def audio_dir(self) -> Path:
        return self.path.parent / AUDIO_DIR_NAME

    @property
    def audio_window_days(self) -> int:
        return audio_policy(self.keep_audio_days, self.recordings_days)[1]

    def _stale_tmp_files(self) -> list[Path]:
        """The files that a rewrite of this history left behind (`_replace`): regular files, with
        the name that `tempfile` gives them and nothing after it."""
        if not os.path.isdir(self.path.parent):
            return []
        name = re.compile(re.escape(self.path.name + ".prune-tmp") + "[A-Za-z0-9_]+")
        stale: list[Path] = []
        try:
            entries = list(self.path.parent.iterdir())
        except OSError:
            return []
        for entry in entries:
            if name.fullmatch(entry.name) and entry != self.path:
                try:
                    if stat.S_ISREG(entry.lstat().st_mode):
                        stale.append(entry)
                except OSError:
                    pass
        return stale

    def _history_file_exists(self) -> bool:
        try:
            self.path.lstat()
        except OSError:
            return False
        return True

    def _remove_stale_tmp(self) -> tuple[int, int]:
        """Return how many went and how many could not be deleted. One that went by itself in the
        meantime is neither, here and in `wipe`."""
        removed = kept = 0
        for tmp in self._stale_tmp_files():
            try:
                tmp.unlink()
                removed += 1
            except FileNotFoundError:
                pass
            except OSError:
                kept += 1
        return removed, kept

    @contextlib.contextmanager
    def _locked(self, create: bool = False, wait_s: float | None = None):
        """Take the in-process lock, then the cross-process flock.

        Yields True when the flock is held, False when it is not (missing data dir, the lock
        file could not be opened, or, with wait_s, the lock was still taken by someone else
        after wait_s seconds). With create=True the data dir is created if absent; with
        create=False a missing data dir yields False without creating anything. wait_s=None
        blocks until the lock is free (prune and wipe); a number polls for at most that long
        and then gives up (append, which must never hang a dictation)."""
        deadline = None if wait_s is None else time.monotonic() + wait_s
        if not (self._lock.acquire() if wait_s is None else self._lock.acquire(timeout=wait_s)):
            yield False
            return
        try:
            if create:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            else:
                if not os.path.isdir(self.path.parent):
                    yield False
                    return
            try:
                fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            except OSError:
                yield False
                return
            try:
                self._flock(fd, deadline)
            except OSError:
                try:
                    os.close(fd)
                except OSError:
                    pass
                yield False
                return
            try:
                yield True
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
        finally:
            self._lock.release()

    @staticmethod
    def _flock(fd: int, deadline: float | None) -> None:
        """LOCK_EX on fd. Blocks when deadline is None; else polls and raises BlockingIOError
        once the deadline has passed."""
        if deadline is None:
            fcntl.flock(fd, fcntl.LOCK_EX)
            return
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(LOCK_POLL_S)

    def append(self, record: dict) -> bool:
        """Write one line. False when history is off, and nothing is written. Raises OSError when
        the disk does not take it."""
        if not self.enabled:
            return False
        line = _new_line(record)
        with self._locked(create=True, wait_s=APPEND_LOCK_WAIT_S) as held:
            if not self.enabled:   # turned off while this line waited
                return False
            # The lock can be missing when another process (or a prune or wipe in this one)
            # held it for the whole wait, or when the lock file cannot be opened. The line is
            # written anyway: a dictation is never dropped for want of the lock, and a single
            # O_APPEND write cannot interleave with another. Without the lock no prune or wipe
            # of ours can run, since both block on it and neither gives up. A write failure
            # raises OSError, which Session._record swallows.
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self._history_file_exists():
                self._move_mark()
            self._append(line, held)
        return True

    def append_again(self, wanted: str, record: dict, stop: Callable[[], bool]) -> bool:
        """Write the line of a second reading (Transcribe Again) of the dictation whose line has the
        `line_id` `wanted`. Unlike a dictation's, it is written only under the lock, only while that
        line is there, and only while `stop` does not object: a text must not come back after the
        person deleted it. False when nothing was written. Raises OSError as `append` does."""
        line = _new_line(record)
        with self._locked(wait_s=APPEND_LOCK_WAIT_S) as held:
            if not held:
                return False
            if _find(self._read().split(b"\n"), wanted) is None or stop():
                return False
            self._append(line, held)
        return True

    def _append(self, line: bytes, held: bool) -> None:
        """Write `line` at the end of the file, on a line of its own also when the last one was cut
        off. A full disk can take a piece of `line`: with the lock `held` it goes again, because no
        Delete and no pruning finds a piece."""
        fd = os.open(self.path, os.O_CREAT | os.O_APPEND | os.O_RDWR, 0o600)
        try:
            size = os.fstat(fd).st_size
            if size and os.pread(fd, 1, size - 1) != b"\n":
                line = b"\n" + line
            try:
                _write_all(fd, line)
            except OSError:
                with contextlib.suppress(OSError):
                    # One byte more than the line: a dictation that did not wait for the lock can
                    # have written behind the piece, and then the piece stays.
                    piece = os.pread(fd, len(line) + 1, size)
                    if held and piece and line.startswith(piece):
                        os.ftruncate(fd, size)
                raise
        finally:
            os.close(fd)

    def _read(self) -> bytes:
        try:
            return self.path.read_bytes()
        except OSError:
            return b""

    def find(self, wanted: str) -> dict | None:
        """The record of the line whose `line_id` is `wanted`. None when it is not there (any more)."""
        lines = self._read().split(b"\n")
        index = _find(lines, wanted)
        return None if index is None else _record_of(lines[index])

    def save_audio(self, audio: np.ndarray, sample_rate: int) -> str | None:
        """Write one dictation as 16-bit PCM and return its path relative to the history dir.

        None when retention is off, which is also the default: a caller has to ask for it."""
        saved = audio_policy(self.keep_audio_days, self.recordings_days)[0]
        if not self.enabled or not saved:
            return None
        directory = self.audio_dir
        directory.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(directory, 0o700)
        except OSError:  # a directory we do not own is the user's business, not ours
            pass
        # The timestamp is for the human reading `ls`; the random suffix is what makes the name
        # unique, because two dictations can easily land inside the same second.
        name = f"{datetime.now().strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(3)}.wav"
        fd = os.open(directory / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as raw, wave.open(raw, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(sample_rate))
            w.writeframes((np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())
        return f"{AUDIO_DIR_NAME}/{name}"

    def _is_real_audio_dir(self) -> bool:
        """True only when the recordings path exists and is a real directory (not a symlink)."""
        try:
            st = self.audio_dir.lstat()
        except OSError:
            return False
        return stat.S_ISDIR(st.st_mode)

    def purge_audio(self, now: float | None = None) -> int:
        """Delete recordings older than audio_window_days; return how many went.

        Never raises: a locked, vanished or unreadable file is not a reason to refuse to start.
        The history enabled flag does not matter here; expired data is removed even when the
        session is running with --no-history. A window of 0 keeps forever and purges nothing.
        A file written within the last IN_FLIGHT_GRACE_S seconds of the real clock is kept,
        whatever the window, because the history line naming it may not have been written yet."""
        window = self.audio_window_days
        if window <= 0 or not self._is_real_audio_dir():
            return 0
        real_now = time.time()
        cutoff = (real_now if now is None else now) - window * SECONDS_PER_DAY
        removed = 0
        try:
            entries = sorted(self.audio_dir.iterdir())
        except OSError:
            return 0
        for f in entries:
            try:
                st = f.lstat()  # lstat, not stat: never judge a link by the age of its target
                if not stat.S_ISREG(st.st_mode) or not REC_RE.fullmatch(f.name):
                    # A symlink, a fifo, a directory, or any non-recorder name is not ours.
                    continue
                # Real-clock grace for dictations still in flight.
                if real_now - st.st_mtime < IN_FLIGHT_GRACE_S:
                    continue
                if st.st_mtime < cutoff:
                    f.unlink()
                    removed += 1
            except OSError:
                continue
        return removed

    def purge_history(self, now: float | None = None) -> int:
        """Drop history.jsonl lines older than history_days; return how many went.

        Lines that cannot be dated are kept byte-identical. The file is replaced atomically with a
        0600 temp file in the same directory. Only regular files are touched; symlinks and
        other paths are left alone. Never raises."""
        with self._locked() as held:
            if not held:
                # Fresh install (no history file yet) stays quiet; anything else is worth a line.
                if self._history_file_exists():
                    retention_lock_warning(self._lock_path)
                return 0
            self._remove_stale_tmp()   # under the lock: never another process's live temp file
            days = self.history_days   # read once: a click in the Sayso window can change it
            if days <= 0:
                return 0
            cutoff = (time.time() if now is None else now) - days * SECONDS_PER_DAY
            try:
                st = self.path.lstat()
            except OSError:
                return 0
            if not stat.S_ISREG(st.st_mode):
                return 0
            try:
                raw = self.path.read_bytes()
            except OSError:
                return 0
            if not raw:
                return 0
            kept: list[bytes] = []
            dropped = 0
            for line in raw.split(b"\n"):
                drop = False
                if line.strip():
                    try:
                        rec = json.loads(line.decode("utf-8"))
                        if isinstance(rec, dict):
                            ts = rec.get("ts")
                            if ts:
                                dt = datetime.fromisoformat(ts)
                                if dt.timestamp() < cutoff:
                                    drop = True
                    except Exception:
                        pass
                if drop:
                    dropped += 1
                else:
                    kept.append(line)
            if dropped == 0:
                return 0
            try:
                self._replace(b"\n".join(kept))
            except OSError:
                return 0
            return dropped

    def prune(self, now: float | None = None) -> tuple[int, int]:
        """Prune audio and history. Ignores enabled: run --no-history still removes expired data."""
        try:
            audio = self.purge_audio(now)
        except Exception as e:
            retention_warning(e)
            audio = 0
        try:
            hist = self.purge_history(now)
        except Exception as e:
            retention_warning(e)
            hist = 0
        return audio, hist

    def count(self) -> tuple[int, int, int, int]:
        """Return (history entries, recordings, leftover files, left_alone) as a wipe would count
        them, touching nothing."""
        entries = 0
        left_alone = 0
        try:
            st = self.path.lstat()
            if stat.S_ISREG(st.st_mode):
                for line in self.path.read_bytes().split(b"\n"):
                    if line.strip():
                        entries += 1
            else:
                left_alone += 1
        except OSError:
            pass
        recordings = 0
        if self._is_real_audio_dir():
            try:
                for f in self.audio_dir.iterdir():
                    if not f.name.endswith(".wav"):
                        continue
                    try:
                        fst = f.lstat()
                        if stat.S_ISREG(fst.st_mode) and REC_RE.fullmatch(f.name):
                            recordings += 1
                        else:
                            left_alone += 1
                    except FileNotFoundError:
                        pass
                    except OSError:
                        left_alone += 1
            except FileNotFoundError:   # the folder went by itself
                pass
            except OSError:   # a folder that cannot be read
                left_alone += 1
        elif self._audio_dir_exists_not_dir():
            left_alone += 1
        return entries, recordings, len(self._stale_tmp_files()), left_alone

    def _audio_dir_exists_not_dir(self) -> bool:
        """True if the recordings path exists by lstat but is not a real directory."""
        try:
            st = self.audio_dir.lstat()
        except OSError:
            return False
        return not stat.S_ISDIR(st.st_mode)

    def wipe(self) -> tuple[int, int, int, int]:
        """Delete the history file, every regular recording and what a rewrite of the history
        that was cut short left behind.

        Returns (entries, recordings, leftover files, left_alone). Only regular files are removed.
        In the place of the history or among the recordings, symlinks, directories and any other
        file are left exactly where they are and counted in left_alone, as are files that cannot
        be deleted. A symlinked recordings directory is not followed; it is counted as one
        left-alone item, and so is one that cannot be read. The lock file is left in place. Raises
        WipeLockError, having deleted nothing, when the lock cannot be taken; never raises
        otherwise."""
        data_dir_exists = os.path.isdir(self.path.parent)
        with self._locked() as held:
            if not held:
                if data_dir_exists:
                    raise WipeLockError(self._lock_path)
                return (0, 0, 0, 0)
            entries, recordings = 0, 0
            self._move_mark()
            # under the lock: never another process's live temp file
            leftovers, left_alone = self._remove_stale_tmp()
            try:
                st = self.path.lstat()
                if stat.S_ISREG(st.st_mode):
                    entries = self.count()[0]
                    try:
                        self.path.unlink()
                    except OSError as e:
                        left_alone += not isinstance(e, FileNotFoundError)
                        entries = 0
                else:
                    left_alone += 1
            except OSError:
                pass

            if self._is_real_audio_dir():
                unread = False
                try:
                    for f in self.audio_dir.iterdir():
                        if not f.name.endswith(".wav"):
                            continue
                        try:
                            fst = f.lstat()
                            if stat.S_ISREG(fst.st_mode) and REC_RE.fullmatch(f.name):
                                f.unlink()
                                recordings += 1
                            else:
                                left_alone += 1
                        except FileNotFoundError:
                            pass
                        except OSError:
                            left_alone += 1
                except FileNotFoundError:   # the folder went by itself
                    pass
                except OSError:
                    unread = True
                try:
                    self.audio_dir.rmdir()
                except FileNotFoundError:
                    pass
                except OSError:
                    left_alone += unread   # what is in it cannot be counted
            elif self._audio_dir_exists_not_dir():
                left_alone += 1

            return entries, recordings, leftovers, left_alone

    def remove(self, wanted: str) -> bool | str:
        """Delete one dictation, found by the `line_id` of its line, and the recording it names,
        unless another line names it too (Transcribe Again): then it goes with the last of them.

        For the Sayso window's Delete. The first line whose id matches goes; every other line is
        kept byte-identical. The file is replaced atomically with a 0600 temp file, under the same
        lock as a prune or a wipe. Only a regular history file is touched, and only a recording
        that `save_audio` could have written, inside the recordings folder. False when nothing
        matched or the file could not be rewritten (the history is then unchanged), and
        RECORDING_STAYED when only the recording could not be deleted."""
        with self._locked() as held:
            if not held:
                return False
            try:
                st = self.path.lstat()
                if not stat.S_ISREG(st.st_mode):
                    return False
                raw = self.path.read_bytes()
            except OSError:
                return False
            lines = raw.split(b"\n")
            index = _find(lines, wanted)
            if index is None:
                return False
            audio = (_record_of(lines.pop(index)) or {}).get("audio_path")
            try:
                self._replace(b"\n".join(lines))
            except OSError:
                return False
            if self._named_in(lines, audio) or self.remove_recording(audio):
                return True
            return RECORDING_STAYED

    def _named_in(self, lines: list[bytes], rel: object) -> bool:
        """Whether one of `lines` names the recording `rel`. Only a line with the file's name in it
        is read, so a long history costs a search."""
        ours = self._place_of(rel)
        return ours is not None and any(
            (_record_of(line) or {}).get("audio_path") == rel
            for line in lines if ours.name.encode() in line)

    def _place_of(self, rel: object) -> Path | None:
        """Where `recordings/<name>.wav` is, as a history line or `save_audio` names it. None when
        `rel` names no recording that `save_audio` could have written."""
        if not isinstance(rel, str):
            return None
        folder, _, name = rel.partition("/")
        if folder != AUDIO_DIR_NAME or not REC_RE.fullmatch(name):
            return None
        return self.audio_dir / name

    def recording(self, rel: object) -> Path | None:
        """The file of the recording that a history line names, or None when it is not there (any
        more). A link is never followed."""
        target = self._place_of(rel)
        try:
            there = target is not None and stat.S_ISREG(target.lstat().st_mode)
        except OSError:
            return None
        return target if there and self._is_real_audio_dir() else None

    def recordings(self) -> frozenset[str]:
        """Every recording that is there, as history lines name them: one look into the folder for
        the whole History page."""
        try:
            if not self._is_real_audio_dir():
                return frozenset()
            with os.scandir(self.audio_dir) as entries:
                return frozenset(f"{AUDIO_DIR_NAME}/{entry.name}" for entry in entries
                                 if REC_RE.fullmatch(entry.name)
                                 and entry.is_file(follow_symlinks=False))
        except OSError:
            return frozenset()

    def remove_recording(self, rel: object) -> bool:
        """Delete `recordings/<name>.wav`, as a history line or `save_audio` names it, if it is one
        of ours. False when it may still be there: it could not be deleted, or is a link or a
        folder, or the recordings folder cannot be read or is a link, which is never followed.
        True when `rel` names none."""
        target = self._place_of(rel)
        if target is None:
            return True
        try:
            if not stat.S_ISREG(target.lstat().st_mode) or not self._is_real_audio_dir():
                return False
            target.unlink()
        except (FileNotFoundError, NotADirectoryError):   # gone before
            pass
        except OSError:
            return False
        return True

    def _replace(self, data: bytes) -> None:
        """Replace the history file with `data`: a 0600 temp file beside it, flushed, renamed,
        then the folder flushed so the rename itself survives a crash. Shared by pruning and the
        window's Delete. Raises OSError with the history unchanged if the temp file fails."""
        fd, tmp_path = tempfile.mkstemp(prefix=self.path.name + ".prune-tmp", dir=self.path.parent)
        try:
            os.fchmod(fd, 0o600)
            _write_all(fd, data)
            _fsync(fd)
            os.close(fd)
            fd = -1
            os.replace(tmp_path, self.path)
        except BaseException:
            if fd != -1:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        try:   # best effort: the new file is already in place
            dir_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                _fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

    def last_ok(self, with_text: bool = False) -> dict | None:
        """The newest ok record. `with_text` skips one whose pasted text is blank (a dictation
        that was all fillers), as Copy and Paste Last Transcript need."""
        if not self.path.exists():
            return None
        # Bytes, decoded per line: a final line cut off mid-character (a crash, a full disk)
        # must not make every earlier good line unreadable.
        for line in reversed(self.path.read_bytes().split(b"\n")):
            if not line.strip():
                continue
            try:
                rec = json.loads(line.decode("utf-8"))
            except ValueError:  # UnicodeDecodeError and JSONDecodeError are both ValueErrors
                continue
            if isinstance(rec, dict) and rec.get("status") == "ok":
                if with_text and not (isinstance(rec.get("refined"), str)
                                      and rec["refined"].strip()):
                    continue
                return rec
        return None


def line_id(line: bytes) -> str:
    """A stable name for one history line: the SHA-256 of its bytes, as the window holds it to
    delete that line later. Two identical lines share it, and either is the same dictation."""
    return hashlib.sha256(line.strip()).hexdigest()


def _find(lines: list[bytes], wanted: str) -> int | None:
    """Which of `lines` is the first with the `line_id` `wanted`."""
    return next((i for i, line in enumerate(lines) if line.strip() and line_id(line) == wanted), None)


def _record_of(line: bytes) -> dict | None:
    """The record in a history line, or None when the line is damaged."""
    try:
        rec = json.loads(line.decode("utf-8"))
    except ValueError:   # UnicodeDecodeError and JSONDecodeError are both ValueErrors
        return None
    return rec if isinstance(rec, dict) else None


def _new_line(record: dict) -> bytes:
    """The history line of `record`, with the time of this moment when it has none."""
    rec = dict(record)
    rec.setdefault("ts", datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"))
    return (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")


def wrote_roman(rec: dict) -> bool:
    """Whether a record's dictation wrote its Hindi words in Roman script: the session records
    how many it wrote (`romanized`) only when the step ran, whatever came of it. Use Original
    then puts that dictation's original back the same way (Session.roman_original)."""
    return isinstance(rec.get("romanized"), int)


def start_prune_loop(prune, interval_s: float = PRUNE_INTERVAL_S) -> threading.Event:
    """Start a daemon that calls prune() every interval_s until the returned Event is set.

    Swallows any exception from prune so a bad pass never ends the loop and never reaches
    dictation. Does NOT call prune immediately; callers should prune once at start-up."""
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            stop.wait(interval_s)
            if stop.is_set():
                return
            try:
                prune()
            except Exception as e:
                retention_warning(e)

    t = threading.Thread(target=loop, name="sayso-prune-loop", daemon=True)
    t.start()
    return stop
