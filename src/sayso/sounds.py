"""Audible cues via afplay so the user knows the state without looking at a terminal."""
from __future__ import annotations

import subprocess
from typing import Callable

_SOUNDS = {
    "start": "/System/Library/Sounds/Tink.aiff",
    "stop": "/System/Library/Sounds/Pop.aiff",
    "done": "/System/Library/Sounds/Glass.aiff",
    "error": "/System/Library/Sounds/Basso.aiff",
    "warn": "/System/Library/Sounds/Funk.aiff",  # the recording cap is close
}


def _afplay(path: str) -> None:
    # Popen is not a pure syscall wrapper: it raises FileNotFoundError when afplay is
    # missing and OSError (EMFILE, ENOMEM) when the process is out of file descriptors.
    # A missing cue is cosmetic; it must never reach the session state machine.
    try:
        subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


class Sounds:
    def __init__(self, player: Callable[[str], None] | None = None) -> None:
        self._play = player or _afplay

    def _cue(self, name: str) -> None:
        try:
            self._play(_SOUNDS[name])
        except OSError:  # an injected player has the same licence as _afplay
            pass

    def start(self) -> None:
        self._cue("start")

    def stop(self) -> None:
        self._cue("stop")

    def done(self) -> None:
        self._cue("done")

    def error(self) -> None:
        self._cue("error")

    def warn(self) -> None:
        self._cue("warn")


class NullSounds:
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def done(self) -> None: ...
    def error(self) -> None: ...
    def warn(self) -> None: ...
