"""Audible cues, so the user knows the state without looking.

Two soft cues per dictation: one when recording starts and one when it stops. The pasted text is
the sign that it worked, so there is no third "done" cue. A dictation that heard no speech (a
breath, silence, an accidental tap) makes no sound at all: the session decides that from the
dictation's own result and does not call `error()` for it, and the menu says "No speech
detected". The error cue is kept for a real failure (a dead microphone, a crash, a cancelled
recording), a warning cue plays a few seconds before the recording cap, and a busy cue answers a
press made while the last dictation is still being transcribed (the press is dropped).

The sounds are the stock macOS ones in /System/Library/Sounds, played in this process through
System Sound Services (AudioToolbox): each file is registered once per process, however often
a session is rebuilt, and freed when the process exits. A cue is one call with its id, and no
process is started per cue. System sounds play through the device chosen under "Play sound
effects through" at the alert volume, and stay quiet when "Play user interface sound effects"
is off, so Sayso is never louder than the Mac's own alerts. `audio.sound_effects = false` (or
Sound Effects in the menu) turns every cue off."""
from __future__ import annotations

import atexit
import ctypes
import functools
import threading
from typing import Callable

_SOUNDS = {
    "start": "/System/Library/Sounds/Tink.aiff",
    "stop": "/System/Library/Sounds/Pop.aiff",
    "error": "/System/Library/Sounds/Basso.aiff",
    "warn": "/System/Library/Sounds/Funk.aiff",  # the recording cap is close
    "busy": "/System/Library/Sounds/Morse.aiff",  # a press dropped: still transcribing
}

_AUDIO_TOOLBOX = "/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox"
_CORE_FOUNDATION = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"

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
        # One lookup under the lock: close() may empty the table on another thread (at exit,
        # while a pipeline thread still cues), and a cue must never raise into the session.
        with self._lock:
            sound_id = self._ids.get(path)
        if sound_id is None:
            if not self.load(path):
                return
            with self._lock:
                sound_id = self._ids.get(path)
            if sound_id is None:
                return   # closed again in between: silence
        # Asynchronous: returns at once, and is safe from any thread. A freed id plays nothing.
        self._at.AudioServicesPlaySystemSound(sound_id)

    def close(self) -> None:
        """Free every registered sound. Safe to call twice; a later cue registers again."""
        if self._at is None:
            return
        with self._lock:
            ids, self._ids = list(self._ids.values()), {}
        for sound_id in ids:
            try:
                self._at.AudioServicesDisposeSystemSoundID(sound_id)
            except (OSError, AttributeError):
                pass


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
    at.AudioServicesDisposeSystemSoundID.restype = ctypes.c_int32
    at.AudioServicesDisposeSystemSoundID.argtypes = [ctypes.c_uint32]
    return at, cf


@functools.lru_cache(maxsize=1)
def default_player() -> Callable[[str], None]:
    """One player per process: the app rebuilds its session on every Try Again, and each
    rebuild must not register the sounds again."""
    player = SystemSoundPlayer()
    atexit.register(player.close)
    return player


class Sounds:
    def __init__(self, player: Callable[[str], None] | None = None, *, enabled: bool = True) -> None:
        self._play = player if player is not None else default_player()
        self._enabled = enabled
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
        """A real failure. The session does not call this for a dictation that heard nothing."""
        self._cue("error")

    def warn(self) -> None:
        self._cue("warn")

    def busy(self) -> None:
        """A press dropped because the last dictation is still being transcribed. Its own
        sound: the cap warning means something else."""
        self._cue("busy")


class NullSounds:
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def done(self) -> None: ...
    def error(self) -> None: ...
    def warn(self) -> None: ...
    def busy(self) -> None: ...
