"""Audible cues, so the user knows the state without looking.

Two soft cues per dictation: one when recording starts and one when it stops. The pasted text is
the sign that it worked, so there is no third "done" cue. A dictation that heard no speech (a
breath, silence, an accidental tap) makes no sound at all; the menu says "No speech detected".
The error cue is kept for a real failure (a dead microphone, a crash, a cancelled recording), and
a warning cue plays a few seconds before the recording cap.

The sounds are the stock macOS ones in /System/Library/Sounds, played in this process through
System Sound Services (AudioToolbox): each file is loaded once, up front, and a cue is one call
with its id. No process is started per cue. System sounds play through the device chosen under
"Play sound effects through" at the alert volume, and stay quiet when "Play user interface sound
effects" is off, so Sayso is never louder than the Mac's own alerts. `audio.sound_effects =
false` (or Sound Effects in the menu) turns every cue off."""
from __future__ import annotations

import ctypes
import threading
from typing import Callable

_SOUNDS = {
    "start": "/System/Library/Sounds/Tink.aiff",
    "stop": "/System/Library/Sounds/Pop.aiff",
    "error": "/System/Library/Sounds/Basso.aiff",
    "warn": "/System/Library/Sounds/Funk.aiff",  # the recording cap is close
}

_AUDIO_TOOLBOX = "/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox"
_CORE_FOUNDATION = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"

# How long an error cue waits for the record that explains it (see Sounds.watching). The record
# follows on the same thread within microseconds; the wait only matters if none ever comes.
ERROR_SETTLE_S = 0.25

# The statuses whose error cue stays silent: nothing went wrong, nothing was heard.
QUIET_STATUSES = frozenset({"empty"})


class SystemSoundPlayer:
    """Plays sound files through System Sound Services. `load` registers a file once and keeps
    its id; calling the player with a path plays that id. Nothing here raises: a missing
    framework or a file that will not load means silence, never a broken dictation."""

    def __init__(self, libraries: Callable[[], tuple] | None = None) -> None:
        self._ids: dict[str, int] = {}
        self._lock = threading.Lock()
        try:
            self._at, self._cf = (libraries or _load_libraries)()
        except (OSError, AttributeError):
            self._at = self._cf = None

    @property
    def available(self) -> bool:
        return self._at is not None

    def load(self, path: str) -> bool:
        """Register `path` once. True when it has an id."""
        if self._at is None:
            return False
        with self._lock:
            if path in self._ids:
                return True
            raw = path.encode("utf-8")
            url = self._cf.CFURLCreateFromFileSystemRepresentation(None, raw, len(raw), False)
            if not url:
                return False
            try:
                sound_id = ctypes.c_uint32(0)
                status = self._at.AudioServicesCreateSystemSoundID(url, ctypes.byref(sound_id))
            finally:
                self._cf.CFRelease(url)
            if status != 0:
                return False
            self._ids[path] = sound_id.value
            return True

    def __call__(self, path: str) -> None:
        if path not in self._ids and not self.load(path):
            return
        # Asynchronous: returns at once, and is safe from any thread.
        self._at.AudioServicesPlaySystemSound(self._ids[path])


def _load_libraries() -> tuple:
    at = ctypes.CDLL(_AUDIO_TOOLBOX)
    cf = ctypes.CDLL(_CORE_FOUNDATION)
    cf.CFURLCreateFromFileSystemRepresentation.restype = ctypes.c_void_p
    cf.CFURLCreateFromFileSystemRepresentation.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                                           ctypes.c_long, ctypes.c_bool]
    cf.CFRelease.restype = None
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    at.AudioServicesCreateSystemSoundID.restype = ctypes.c_int32
    at.AudioServicesCreateSystemSoundID.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    at.AudioServicesPlaySystemSound.restype = None
    at.AudioServicesPlaySystemSound.argtypes = [ctypes.c_uint32]
    return at, cf


def default_player() -> Callable[[str], None]:
    return SystemSoundPlayer()


class Sounds:
    def __init__(self, player: Callable[[str], None] | None = None, *, enabled: bool = True) -> None:
        self._play = player if player is not None else default_player()
        self._enabled = enabled
        # Error cues waiting for their record, one per thread (see `watching`).
        self._pending: dict[int, tuple[object, threading.Timer]] = {}
        self._pending_lock = threading.Lock()
        self._settle = False
        load = getattr(self._play, "load", None)
        if load is not None:
            for path in _SOUNDS.values():   # preloaded, so the first cue is not late
                try:
                    load(path)
                except OSError:
                    pass

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        """The Sound Effects switch, applied to a running session at once."""
        self._enabled = bool(enabled)

    def _cue(self, name: str) -> None:
        if not self._enabled:
            return
        try:
            self._play(_SOUNDS[name])
        except OSError:  # an injected player has the same licence as the system one
            pass

    def start(self) -> None:
        self._cue("start")

    def stop(self) -> None:
        self._cue("stop")

    def done(self) -> None:
        """Silent on purpose: the pasted text says it worked."""

    def error(self) -> None:
        if not self._settle:
            self._cue("error")
            return
        # The session calls error() and then records the outcome on the same thread. Wait for
        # that record, so a dictation that only heard silence can stay quiet. If no record comes
        # (a caller that cues without recording), the timer plays the cue anyway.
        me, token = threading.get_ident(), object()
        timer = threading.Timer(ERROR_SETTLE_S, self._fire, args=(me, token))
        timer.daemon = True
        with self._pending_lock:
            earlier = self._pending.pop(me, None)
            self._pending[me] = (token, timer)
        if earlier is not None:
            earlier[1].cancel()
            self._cue("error")   # an earlier cue on this thread was never explained: play it now
        timer.start()

    def _fire(self, ident: int, token: object) -> None:
        with self._pending_lock:
            entry = self._pending.get(ident)
            if entry is None or entry[0] is not token:
                return   # already settled by its record, or replaced by a later cue
            del self._pending[ident]
        try:
            self._cue("error")
        except Exception:  # noqa: BLE001 - nothing may escape a timer thread
            pass

    def _observe(self, rec: dict) -> None:
        with self._pending_lock:
            entry = self._pending.pop(threading.get_ident(), None)
        if entry is None:
            return
        entry[1].cancel()
        if rec.get("status") not in QUIET_STATUSES:
            self._cue("error")

    def watching(self, on_record: Callable[[dict], None] | None) -> Callable[[dict], None]:
        """An on_record that shows each record to these cues first, then hands it on. Once a
        session's records come through here, an error cue waits for the record that follows it
        and stays silent when that record says no speech was heard."""
        self._settle = True

        def record(rec: dict) -> None:
            try:
                self._observe(rec)
            except Exception:  # noqa: BLE001 - a cue must never cost the record
                pass
            if on_record is not None:
                on_record(rec)

        return record

    def warn(self) -> None:
        self._cue("warn")


class NullSounds:
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def done(self) -> None: ...
    def error(self) -> None: ...
    def warn(self) -> None: ...
