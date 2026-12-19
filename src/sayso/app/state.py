"""What the menu bar icon and the status line say. No AppKit here, so it is tested directly.

Written to from several threads (the engine thread, the pipeline thread, the main thread), so
every method takes one lock and `snapshot` hands out an immutable copy.

Icon states: idle (ready, waiting for the key), listening (recording), working (turning speech
into text), error (something needs the user)."""
from __future__ import annotations

import threading
from dataclasses import dataclass

from ..session import IDLE, PROCESSING, RECORDING
from .errors import FriendlyError, friendly_error

ICON_IDLE, ICON_LISTENING, ICON_WORKING, ICON_ERROR = "idle", "listening", "working", "error"
ICON_STATES = (ICON_IDLE, ICON_LISTENING, ICON_WORKING, ICON_ERROR)

# Engine phases.
STOPPED, NEEDS_SETUP, STARTING, READY = "stopped", "needs_setup", "starting", "ready"


@dataclass(frozen=True)
class Snapshot:
    phase: str
    session_state: str
    error: FriendlyError | None
    hotkey_words: str
    last_problem: str   # the technical text of the most recent problem, for Check setup

    @property
    def icon(self) -> str:
        if self.error is not None:
            return ICON_ERROR
        if self.phase == READY:
            if self.session_state == RECORDING:
                return ICON_LISTENING
            if self.session_state == PROCESSING:
                return ICON_WORKING
            return ICON_IDLE
        if self.phase == STARTING:
            return ICON_WORKING
        return ICON_IDLE

    @property
    def status_line(self) -> str:
        if self.error is not None:
            return self.error.title
        if self.phase == NEEDS_SETUP:
            return "Setup needed"
        if self.phase == STARTING:
            return "Getting ready..."
        if self.phase == READY:
            if self.session_state == RECORDING:
                return "Listening..."
            if self.session_state == PROCESSING:
                return "Writing what you said..."
            return f"Ready. Hold {self.hotkey_words} to talk." if self.hotkey_words else "Ready"
        return "Not running"


class AppState:
    def __init__(self, hotkey_words: str = "") -> None:
        self._lock = threading.Lock()
        self._phase = STOPPED
        self._session_state = IDLE
        self._error: FriendlyError | None = None
        self._hotkey_words = hotkey_words
        self._last_problem = ""

    def snapshot(self) -> Snapshot:
        with self._lock:
            return Snapshot(self._phase, self._session_state, self._error, self._hotkey_words,
                            self._last_problem)

    def set_hotkey_words(self, words: str) -> None:
        with self._lock:
            self._hotkey_words = words

    def needs_setup(self) -> None:
        with self._lock:
            self._phase, self._error = NEEDS_SETUP, None

    def starting(self) -> None:
        with self._lock:
            self._phase, self._error, self._session_state = STARTING, None, IDLE

    def ready(self) -> None:
        with self._lock:
            self._phase, self._error, self._session_state = READY, None, IDLE

    def stopped(self) -> None:
        with self._lock:
            self._phase, self._session_state = STOPPED, IDLE

    def fail(self, problem: BaseException | str | FriendlyError, *,
             engine_stopped: bool = False) -> FriendlyError:
        """Show an error. `engine_stopped` is for a failure that ended the engine (a startup
        failure, the hotkey listener dying); a single failed dictation leaves a READY engine
        READY (see `observe_record`)."""
        err = problem if isinstance(problem, FriendlyError) else friendly_error(problem)
        with self._lock:
            self._error = err
            self._last_problem = err.title + (f" ({err.detail})" if err.detail else "")
            if engine_stopped or self._phase != READY:
                self._phase = STOPPED
        return err

    def clear_error(self) -> None:
        with self._lock:
            self._error = None

    def observe_session(self, state: str) -> None:
        """The session's own state (IDLE, RECORDING, PROCESSING), polled from the main thread."""
        with self._lock:
            self._session_state = state
            if state == RECORDING and self._phase == READY:
                self._error = None   # the user is trying again; the old complaint is stale

    def observe_record(self, rec: dict) -> None:
        """One history record, from the pipeline thread. An error shows; the next good dictation
        clears it. A cancelled recording (Esc) is not an error."""
        status = rec.get("status")
        if status == "error":
            self.fail(str(rec.get("error") or "dictation failed"))
        elif status == "ok":
            self.clear_error()
