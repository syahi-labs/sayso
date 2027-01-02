"""Transcribe Again: the recording of a dictation in the history, listened to once more with today's
settings. What comes out is one more line in the history, and nothing else changes.

The way through speech and clean-up is the session's own (`Session.process_audio`), in a second
session that has no microphone, no paste, no sounds and no history file. So the status line, the
recording bar, the counts, the clipboard and the last paste never hear of it.

A dictation goes first. The second reading uses the same loaded models, so it asks at every step of
them whether it may go on (`Turn`), and ends when a press of the key says no. That takes speech that
can stop part way: whisper.cpp and a speech server can (`stoppable`), faster-whisper cannot, and
there Sayso offers none."""
from __future__ import annotations

import dataclasses
import errno
import sys
import threading
import wave
from pathlib import Path
from typing import Callable

from . import session as session_module, status
from .config import Config, RefineCfg
from .history import History
from .sounds import NullSounds
from .stt import remote

# What came of it. The window has the words for each (app/home/text.py).
DONE = "done"                      # the new line is in the history
DICTATION = "dictation"            # a dictation began, or was under way
NOT_READY = "not_ready"            # Sayso is starting, has stopped, or is quitting
BUSY = "busy"                      # another recording is being read
ENTRY_GONE = "entry_gone"          # the dictation was deleted
HISTORY_OFF = "history_off"        # history was turned off
NO_RECORDING = "no_recording"
NO_WORDS = "no_words"
NO_ANSWER = "no_answer"            # the person's own speech server gave no text
NOT_SAVED = "not_saved"
DISK_FULL = "disk_full"            # why it was not saved
FAILED = "failed"


def possible(cfg: Config, transcriber=None) -> bool:
    """Whether a recording can be read again with the speech that runs, or, before Sayso is ready,
    with the speech in the settings."""
    if transcriber is not None:
        return hasattr(transcriber, "stoppable")
    return cfg.stt.backend != "whisper"


class Turn:
    """How long one reading, of the history line `did`, may go on. `ask` gives a reason to end, or
    None. The first one counts and stays: speech that was told to stop has a piece of the text,
    also when the tap that stopped it is over by the next look."""

    def __init__(self, did: str, ask: Callable[[], str | None]) -> None:
        self.did = did
        self.why: str | None = None
        self.finished = threading.Event()   # the models are let go of
        self._ask = ask

    def end(self, why: str | None) -> None:
        if self.why is None:
            self.why = why

    def over(self) -> bool:
        self.end(self._ask())
        return self.why is not None


class _CleanUp:
    """The session's clean-up, told to stop once `turn` is over. It hands back a text all the same,
    so `read` looks at the turn before it takes one."""

    def __init__(self, refiner, turn: Turn) -> None:
        self.name = getattr(refiner, "name", "?")
        self._refiner, self._turn = refiner, turn

    def refine(self, text: str, mode: str):
        stop = {"stop": self._turn.over} if getattr(self._refiner, "takes_stop", False) else {}
        return self._refiner.refine(text, mode, **stop)


class _Nowhere:
    """The microphone, the paste and the history of a second reading: there are none. Its text
    comes back in the record."""
    enabled = True

    def inject(self, text: str) -> bool:
        return False

    def append(self, record: dict) -> bool:
        return True


def mode_for(record: dict, refine: RefineCfg) -> str:
    """The clean-up style for `record` read again: the one it had, as long as an app is still set
    to it, else the default. The history does not say which app a dictation was for."""
    was = record.get("mode")
    return was if any(was == mode for _, mode in refine.apps) else refine.mode


def _listen(session, turn: Turn, speech, audio, rate: int, mode: str) -> dict:
    """The record of `audio` with the settings, the Dictionary and the clean-up of `session`."""
    cfg = dataclasses.replace(
        session.cfg, audio=dataclasses.replace(session.cfg.audio, sample_rate=rate),
        stt=dataclasses.replace(session.cfg.stt, transcribe_while_talking=False))
    nowhere = _Nowhere()
    second = session_module.Session(cfg, nowhere, speech, _CleanUp(session.refiner, turn), nowhere,
                                    nowhere, NullSounds(), names=session.names)
    return second.process_audio(audio, save_audio=False, mode=mode)


def read(session, path: Path, turn: Turn) -> str:
    """Read the recording of the history line `turn.did` in the file `path` with the speech and the
    clean-up of `session`, and add what comes out to that file. Returns what came of it. It takes
    about as long as a dictation of that length, so never call it on the main thread."""
    from .cli import read_wav

    if turn.over():
        return turn.why
    history = History(path)
    record = history.find(turn.did)
    if record is None:
        return ENTRY_GONE
    recording = history.recording(record.get("audio_path"))
    if recording is None:
        return NO_RECORDING
    stoppable = getattr(session.transcriber, "stoppable", None)
    speech = stoppable(turn.over) if stoppable is not None else None
    if speech is None:
        return NOT_READY
    try:
        audio, rate = read_wav(recording)
    except (OSError, EOFError, ValueError, wave.Error):
        return FAILED
    new = _listen(session, turn, speech, audio, rate, mode_for(record, session.cfg.refine))
    if turn.over():   # first: it is behind whatever else went wrong
        return turn.why
    if new["status"] == "error":
        # The kind of error, for a report: nothing about this reading is in the history.
        print(f"transcribe again: {new['error'].split(':')[0]}", file=sys.stderr, flush=True)
        return NO_ANSWER if speech.name == remote.REMOTE_NAME and "raw" not in new else FAILED
    if new["status"] != "ok" or not new["refined"].strip():
        return NO_WORDS
    # A status of its own: the last dictation, and every number, stay with the dictations.
    new.update(status="again", injected=False, audio_path=record["audio_path"])
    if record.get(status.INTERRUPTED):   # no reading brings back what the microphone left out
        new[status.INTERRUPTED] = record[status.INTERRUPTED]
    new["latency_ms"].pop("inject", None)
    try:
        if history.append_again(turn.did, new, turn.over):
            return DONE
    except OSError as exc:
        return DISK_FULL if exc.errno == errno.ENOSPC else NOT_SAVED
    if turn.over():
        return turn.why
    return NOT_SAVED if history.find(turn.did) is not None else ENTRY_GONE
