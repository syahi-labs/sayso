"""Restart Sayso: end this run and open the same app again. For a microphone that macOS does not
let go of (`recorder.stuck`), which only a new process gets back.

Only the person's click begins it (`AppController.restart`). Sayso never restarts by itself.

An app cannot open itself again while it runs: macOS would bring the running one to the front. So a
small helper waits for the end of this process and asks macOS to open the app then. The helper is
/bin/sh with a text that never changes. The path of the app is one of its arguments and no part of
that text, so nothing in a folder's name can be taken for a command."""
from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from ..config import Config
from .bar_model import APP_TICK_S, reading_time
from .state import AppState

# As from Finder, so macOS sees to it that there is one Sayso (a second one would need `-n`). With
# -g the app the person is working in stays in front.
OPEN = ("/usr/bin/open", "-g")

# How often the helper looks whether Sayso has ended, and how many times. Its end takes 11 s at most
# (engine.stop ends the process by force after that).
LOOK_S = 0.2
LOOKS = 150
# The seconds before each try to open it. Right after the end of an app macOS can still take it for
# open, and then `open` fails.
PAUSES = "0.5 1 2 4 8"

_WAIT_THEN_OPEN = """
pid=$1 look=$2 looks=$3 pauses=$4
shift 4
while kill -0 "$pid" 2>/dev/null; do
    looks=$((looks - 1))
    [ "$looks" -gt 0 ] || exit 1
    /bin/sleep "$look"
done
for pause in $pauses; do
    /bin/sleep "$pause"
    "$@" && exit 0
done
exit 1
"""

# How long to wait beyond `inject.paste_delay_ms` for the clipboard to settle, and how often to
# look.
SETTLE_MARGIN_S = 0.5
SETTLE_POLL_S = 0.02


class CannotRestart(RuntimeError):
    """There is no app that could be opened again."""


class NotNow(RuntimeError):
    """The dictation that the restart waited for failed, or is still being transcribed after the
    longest time that one can take. Sayso goes on: its end would take along the only line that says
    so."""


class Helper:
    """The process that opens `app` once the process `pid` (this one, by default) has ended."""

    def __init__(self, app: Path, pid: int | None = None) -> None:
        words = ["/bin/sh", "-c", _WAIT_THEN_OPEN, "sh", str(pid or os.getpid()), str(LOOK_S),
                 str(LOOKS), PAUSES, *OPEN, str(app)]
        # Not `subprocess`: it can fork, and a thread of this process hangs in macOS. A group of its
        # own, or macOS would end the helper together with Sayso.
        self.pid = os.posix_spawn(words[0], words, _environment(), setpgroup=0, file_actions=[
            (os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0),
            (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0),
            (os.POSIX_SPAWN_DUP2, 1, 2)])

    def stop(self) -> None:
        """Don't open the app. Sayso still runs, so it has not been opened either."""
        with contextlib.suppress(OSError):   # it is gone already
            os.kill(self.pid, signal.SIGTERM)


def reopen() -> Helper:
    """Have this app opened again once this process has ended."""
    return Helper(this_app())


def _environment() -> dict[str, str]:
    """What the new Sayso starts with: `open` hands its own environment on to the app. Without the
    notes that the packaging makes for this run, and without the list of certificates inside the
    app: packaging/entry.py names that one anew."""
    inside = f"{_running_app()}{os.sep}"
    return {name: value for name, value in os.environ.items()
            if not name.startswith(("_PYI_", "_MEIPASS"))
            and not (name == "SSL_CERT_FILE" and value.startswith(inside))}


def _running_app() -> Path:
    """Sayso.app, whose program is Contents/MacOS/Sayso in it."""
    return Path(sys.executable).parent.parent.parent


def this_app() -> Path:
    """The app that runs, where the person has it. Raises CannotRestart when there is none: Sayso
    runs from its source, or the app was moved or deleted meanwhile."""
    app = _running_app()
    if not getattr(sys, "frozen", False) or app.suffix != ".app":
        raise CannotRestart("not an app")
    if "AppTranslocation" in app.parts:
        app = _original_place(app)
    if app is None or not app.is_dir():
        raise CannotRestart("the app is not there")
    return app


def _original_place(app: Path) -> Path | None:
    """Where the person has an app that macOS runs from a copy with a path of its own, as it does
    with a downloaded one that nobody has moved (App Translocation). The copy goes away when the
    app ends. For any other app it is the same place. None when macOS does not say."""
    pointer = ctypes.c_void_p
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    security = ctypes.CDLL("/System/Library/Frameworks/Security.framework/Security")
    make, path_of = (cf.CFURLCreateFromFileSystemRepresentation,
                     cf.CFURLGetFileSystemRepresentation)
    make.argtypes, make.restype = [pointer, ctypes.c_char_p, ctypes.c_long, ctypes.c_bool], pointer
    path_of.argtypes = [pointer, ctypes.c_bool, ctypes.c_char_p, ctypes.c_long]
    path_of.restype = ctypes.c_bool
    cf.CFRelease.argtypes, cf.CFRelease.restype = [pointer], None
    original = security.SecTranslocateCreateOriginalPathForURL
    original.argtypes, original.restype = [pointer, pointer], pointer
    raw = os.fsencode(app)
    here = make(None, raw, len(raw), True)
    if not here:
        return None
    there = original(here, None)
    cf.CFRelease(here)
    if not there:
        return None
    path = ctypes.create_string_buffer(4096)
    found = path_of(there, True, path, len(path))
    cf.CFRelease(there)
    return Path(os.fsdecode(path.value)) if found else None


class Restart:
    """What one click on Restart Sayso begins. `session` is None when no engine runs."""

    def __init__(self, session, cfg: Config, state: AppState,
                 reopen: Callable[[], Helper] = reopen) -> None:
        self._session, self._cfg, self._state, self._reopen = session, cfg, state, reopen
        self._failures = state.failure_count()      # at the click: what failed before is known
        # The person has waited once, and the message says that this click leaves the dictation out.
        self._without = state.gave_up()
        self._lock = threading.Lock()
        self._called_off = False
        self._helper: Helper | None = None

    def get_ready(self) -> bool:
        """Finish what is under way, then see to it that the app opens again after the end of this
        process. Slow, so not on the main thread. False when Quit Sayso was chosen meanwhile. It
        raises NotNow when that dictation was not finished well, and something else when the app
        cannot be opened again. Then everything is as before."""
        try:
            self._finish_dictation()
            with self._lock:
                if self._called_off:
                    return False
                self._helper = self._reopen()
            return True
        except BaseException:
            self._hold(False)
            raise

    def call_off(self) -> None:
        """Quit Sayso was chosen: end, and don't open it again."""
        with self._lock:
            self._called_off = True
            helper, self._helper = self._helper, None
        if helper is not None:
            helper.stop()

    def _hold(self, on: bool) -> None:
        if self._session is not None:
            self._session.recorder.on_hold = on

    def _finish_dictation(self) -> None:
        """The dictation that is being transcribed, or recorded, is pasted first, and nothing new is
        recorded. Then the app in front gets the time to read the text: Sayso puts the old clipboard
        back at once when it ends, and that would be pasted instead. When nothing was pasted, the
        person gets the time to read why, or what to press."""
        from ..cli import max_grace_s

        self._hold(True)
        if self._session is None:
            return
        self._session.stop_recording()
        if not self._without and not self._session.wait_idle(max_grace_s(self._cfg)):
            self._state.waited_in_vain()
            raise NotNow("still being transcribed")
        if self._state.failure_count() != self._failures:
            raise NotNow("the dictation failed")
        settled = getattr(self._session.injector, "settled", lambda: True)
        until = time.monotonic() + self._cfg.inject.paste_delay_ms / 1000 + SETTLE_MARGIN_S
        while not settled() and time.monotonic() < until:
            time.sleep(SETTLE_POLL_S)
        came, age = self._state.result()
        needs = reading_time(came, age)
        if needs and age < needs + APP_TICK_S:      # the bar shows a line from its next look on
            self._state.lets_read(True)
            time.sleep(needs + APP_TICK_S - age)
            self._state.lets_read(False)
