"""What the menu bar icon and the status line say. No AppKit here, so it is tested directly.

Written to from several threads (the engine thread, the pipeline thread, the main thread), so
every method takes one lock and `snapshot` hands out an immutable copy.

Icon states: idle (ready, waiting for the shortcut), listening (recording), working (turning
speech into text), setup (setup is not finished), error (something needs the user)."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from typing import Callable

from ..original import (COPIED as ORIGINAL_COPIED, FAILED as ORIGINAL_FAILED, NO_ORIGINAL,
                        SAME as ORIGINAL_SAME, SWAPPED as ORIGINAL_SWAPPED, has_original,
                        same_text, same_words)
from ..session import IDLE, PASTE_BUSY, PROCESSING, RECORDING
from ..status import (COPIED_NO_FIELD, INTERRUPTED_TEXT, ON_CLIPBOARD, REFUSED, got_there, interrupted,
                      is_dictation)
from .errors import (CANNOT_PASTE, MIC_NO_SOUND, MIC_STUCK, FriendlyError, cannot_paste,
                     friendly_error, make_error, mic_stuck, record_error, record_notice)

ICON_IDLE, ICON_LISTENING, ICON_WORKING, ICON_SETUP, ICON_ERROR = (
    "idle", "listening", "working", "setup", "error")
ICON_STATES = (ICON_IDLE, ICON_LISTENING, ICON_WORKING, ICON_SETUP, ICON_ERROR)

# What the status line says. One word per state, the same everywhere (the recording bar and the
# home window use these too).
LINE_SETUP = "Finish setting up Sayso"
LINE_STARTING = "Starting…"
LINE_LISTENING = "Listening…"
LINE_TRANSCRIBING = "Transcribing…"
LINE_NO_SPEECH = "No speech detected. Nothing was pasted."
LINE_UNSURE = "Sayso was not sure what you said. Nothing was pasted."
LINE_FILLERS = "Only filler words. Nothing was pasted."
LAST_LINES = {"empty": LINE_NO_SPEECH, "low_confidence": LINE_UNSURE}
LINE_STOPPED = "Not running"
LINE_RESTARTING = "Restarting…"

# How long a short-lived line shows before the status line goes back to its usual words: a
# dictation press dropped while transcribing ("Still working on the last dictation"), or what
# came of a Use Original press that changed nothing, also over "Listening…" and "Transcribing…".
BUSY_NOTICE_SECONDS = 2.0

# Who clicks Restart Sayso so soon after a dictation failed can't know it yet: the menu that was
# open said that it is still being transcribed.
NEW_FAILURE_S = 2.0

# Engine phases.
STOPPED, NEEDS_SETUP, STARTING, READY = "stopped", "needs_setup", "starting", "ready"
RESTARTING = "restarting"   # Restart Sayso was clicked: this run ends as soon as it may


@dataclass(frozen=True)
class Snapshot:
    phase: str
    session_state: str
    error: FriendlyError | None
    hotkey_words: str
    last_problem: str   # the technical text of the most recent problem, for Check Setup
    no_speech: bool = False   # the last dictation heard no speech; cleared by the next one
    last_text: str = ""       # the text of this run's last good dictation, kept in memory only
    notice: str = ""          # a line that is not an error ("Copied. ..."); cleared by the next
    # A short-lived line, shown for BUSY_NOTICE_SECONDS over the usual words, "Listening…" and
    # "Transcribing…" included: a dictation press dropped while transcribing, or what came of a
    # Use Original press that changed nothing. Already expired here when its time is up. The
    # result of the dictation under way clears it, and so does the start of a recording, unless
    # the line is about that dictation (a press it made busy); the ticks of a recording never do.
    transient: str = ""
    # `last_text` has no line in the history file: the write failed, or history was off then.
    last_text_unsaved: bool = False
    last_text_mark: int | None = None   # `History.mark` when it was dictated
    # `error` is why Sayso does not run. Else it is about one dictation, or the Dictionary.
    error_stopped: bool = False
    # macOS did not let go of the microphone. While Sayso is ready this stands before `error`: no
    # dictation works until it is over.
    stuck: FriendlyError | None = None
    # What came of the last dictation, whatever was pressed since: why it failed or was not pasted,
    # and the line about it, "" when there is nothing to say.
    last_error: FriendlyError | None = None
    last_line: str = ""
    reading: bool = False   # a restart waits until the person has read that line (restart.py)
    # The microphone was interrupted in the last dictation; cleared by the next. After Use
    # Original: in the dictation of the text it went back to. The menu says so also when the
    # status line has something else to say.
    interrupted: bool = False

    @property
    def beside_stuck(self) -> tuple[FriendlyError | None, str]:
        """What the menu says under `stuck`: a problem, a line, or both. First all that it would say
        without `stuck`. Where that is nothing, what came of the last dictation, which a press can
        have taken away: no later dictation can say anything then."""
        if self.session_state == PROCESSING:    # there is a newer one: `stuck` says so
            return self.error, self.transient
        line = self.transient or (LINE_NO_SPEECH if self.no_speech else self.notice)
        line = line or self.last_line
        if self.error is None or self.last_error in (None, self.error):
            return self.error or self.last_error, line
        return self.error, line or self.last_error.title

    @property
    def icon(self) -> str:
        if self.stuck is not None or self.error is not None:
            return ICON_ERROR
        if self.phase == READY:
            if self.session_state == RECORDING:
                return ICON_LISTENING
            if self.session_state == PROCESSING:
                return ICON_WORKING
            return ICON_IDLE
        if self.phase in (STARTING, RESTARTING):
            return ICON_WORKING
        if self.phase == NEEDS_SETUP:
            return ICON_SETUP
        return ICON_IDLE

    @property
    def status_line(self) -> str:
        if self.phase == RESTARTING:
            return self.reading and self.last_line or LINE_RESTARTING
        if self.stuck is not None:
            return self.stuck.title
        if self.error is not None:
            return self.error.title
        if self.phase == NEEDS_SETUP:
            return LINE_SETUP
        if self.phase == STARTING:
            return LINE_STARTING
        if self.phase == READY:
            if self.session_state == RECORDING:
                return self.transient or LINE_LISTENING
            if self.session_state == PROCESSING:
                return self.transient or LINE_TRANSCRIBING
            if self.transient:
                return self.transient
            if self.no_speech:
                return LINE_NO_SPEECH
            if self.notice:
                return self.notice
            if self.interrupted:    # else it stands below that line (menu_model.py)
                return INTERRUPTED_TEXT
            return f"Ready. Hold {self.hotkey_words} to talk." if self.hotkey_words else "Ready"
        return LINE_STOPPED


def line_about(rec: dict) -> str:
    """What the menu says of a dictation beside another line: where its text is, or that there is
    none. Filler words only are worth a line when the microphone was interrupted: with "Some of the
    text may be missing" alone, a person looks for a text."""
    line = LAST_LINES.get(rec.get("status")) or record_notice(rec) or ""
    if (not line and rec.get("status") == "ok" and interrupted(rec) and not rec.get("injected")
            and not str(rec.get("refined") or "").strip()):
        return LINE_FILLERS
    return line


@dataclass(frozen=True)
class Outcome:
    """One dictation's result, as the recording bar shows it. `seq` goes up by one per record, so
    the same text dictated twice is still two outcomes."""
    seq: int = 0
    status: str = ""        # ok, empty, low_confidence, cancelled, error
    injected: bool = False  # Cmd+V went out
    code: str = ""          # a status code (one of ON_CLIPBOARD, say), or ""
    words: int = 0          # how many words were pasted; the text itself is not kept here
    original: bool = False  # it was pasted, and what was said differs: Use Original
    app: int = 0            # it was pasted: the number of the app it went to, 0 when not known
    asking: bool = False    # which app that was is being asked right now
    interrupted: bool = False   # the microphone was interrupted: some of the text may be missing


NO_OUTCOME = Outcome()


class AppState:
    def __init__(self, hotkey_words: str = "",
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.Lock()
        self._phase = self._phase_before = STOPPED   # before: when a restart was clicked
        self._session_state = IDLE
        self._error: FriendlyError | None = None
        self._error_stopped = False
        self._last_error: FriendlyError | None = None       # these two: Snapshot
        self._last_line = ""
        self._last_interrupted = False      # and this one: also after a press, beside `stuck`
        # The same of the text that Use Original goes back to: the last dictation that got to the
        # person, or a text pasted again since with its own words before clean-up
        # (observe_paste_again). A text pasted again without them leaves this as it was: Use
        # Original then goes back to the last paste's words when the text is the same, or to none.
        self._original_interrupted = False
        self._failures = 0          # dictations of this run whose words are lost (failure_count)
        self._failed_at = float("-inf")
        self._stuck: FriendlyError | None = None
        # What a press that was refused heard: nothing. observe_microphone says it.
        self._heard_nothing: FriendlyError | None = None
        self._last_safe = False     # the last dictation of this run got there (observe_microphone)
        self._gave_up = False       # a restart waited in vain for the one that is being transcribed
        self._reading = False
        self._hotkey_words = hotkey_words
        self._last_problem = ""
        self._no_speech = self._interrupted = False
        self._last_text = ""
        self._last_text_unsaved = False
        self._last_text_mark: int | None = None
        self._outcome = self._result = NO_OUTCOME
        self._result_at = float("-inf")
        # The app the last paste went to, as the number macOS gives a running app. Never its name:
        # the bar asks macOS for that, shows it and forgets it (pasted_in.py).
        self._paste_app = 0
        self._paste_asking = False
        # Pastes are counted, because the app of one can become known after the next went out.
        self._pastes = 0
        self._outcome_paste = 0   # the paste `_outcome` is about, 0 for none
        self._notice = ""
        self._clock = clock
        self._transient = ""
        self._transient_until = 0.0
        # The line is about the dictation under way (a press it made busy): the start of its
        # recording, seen at the next tick, must not clear it.
        self._transient_busy = False
        self._dictations = 0   # pasted dictations this run: a count only, for the guide's Try it

    def dictation_count(self) -> int:
        """How many dictations with text were pasted since the app started. One left on the
        clipboard, because no text field had the focus or because macOS did not let Sayso paste, does
        not count: it did not land. No text is kept for it; the setup guide's Try it step only
        compares two counts."""
        with self._lock:
            return self._dictations

    def snapshot(self) -> Snapshot:
        with self._lock:
            if self._transient and self._clock() >= self._transient_until:
                self._transient = ""
            # "Still working on the last dictation", after a press that was dropped, is what `stuck`
            # says too, with what to do. Every other line for a few seconds stands beside it.
            transient = self._transient
            if self._stuck is not None and transient == record_notice({"status": "busy"}):
                transient = ""
            return Snapshot(self._phase, self._session_state,
                            self._error if self._phase != RESTARTING else None, self._hotkey_words,
                            self._last_problem, self._no_speech, self._last_text, self._notice,
                            transient, self._last_text_unsaved, self._last_text_mark,
                            self._error_stopped, self._stuck if self._phase == READY else None,
                            self._last_error, self._last_line, self._reading,
                            self._reading and self._last_interrupted or self._phase == READY and (
                                self._interrupted
                                or self._last_interrupted and self._stuck is not None))

    def forget_text(self, text: str | None = None) -> None:
        """The history was deleted, or the dictation with this `text`: what memory still has of it
        for Copy Last Transcript goes too."""
        with self._lock:
            if text is None or same_text(text, self._last_text):
                self._last_text, self._last_text_unsaved = "", False

    def set_hotkey_words(self, words: str) -> None:
        with self._lock:
            self._hotkey_words = words

    def needs_setup(self) -> None:
        with self._lock:
            self._phase, self._error = NEEDS_SETUP, None

    def starting(self) -> None:
        with self._lock:
            self._phase, self._error, self._session_state = STARTING, None, IDLE
            self._heard_nothing = self._last_error = None

    def ready(self) -> None:
        with self._lock:
            self._phase, self._error, self._session_state = READY, None, IDLE

    def stopped(self) -> None:
        with self._lock:
            self._phase, self._session_state = STOPPED, IDLE

    def restarting(self, on: bool) -> None:
        """Restart Sayso was clicked, or will not be done: then all is as before, but for a Sayso
        that ended by itself meanwhile."""
        with self._lock:
            if on:
                self._phase_before, self._phase = self._phase, RESTARTING
            elif self._phase == RESTARTING:
                self._phase = self._phase_before
            self._reading = False

    def lets_read(self, on: bool) -> None:
        """The restart waits until the person has read what came of the last dictation. The menu and
        the recording bar say it meanwhile."""
        with self._lock:
            self._reading = on

    def waited_in_vain(self) -> None:
        """A restart gave the dictation that is being transcribed the longest that one can take.
        The message says from now on what the next click does: it restarts without that one."""
        with self._lock:
            self._gave_up = True
            if self._stuck is not None:
                self._stuck = self._new_stuck()

    def gave_up(self) -> bool:
        with self._lock:
            return self._gave_up

    def failure_count(self) -> int:
        """How many dictations of this run came to nothing, though something was said. A restart
        that waits for one compares two of these (restart.py)."""
        with self._lock:
            return self._failures

    def failed_just_now(self) -> bool:
        """Restart Sayso was clicked, but the last dictation came to nothing so shortly ago that
        nobody can know it yet. The menu says it then, also when macOS has let go of the microphone
        since."""
        with self._lock:
            new = self._clock() - self._failed_at < NEW_FAILURE_S
            if new:
                self._notice = self._last_line
            return new

    def fail(self, problem: BaseException | str | FriendlyError, *,
             engine_stopped: bool = False, dictation: bool = False) -> FriendlyError:
        """Show an error. `engine_stopped` is for a failure that ended the engine (a startup
        failure, the hotkey listener dying); a single failed `dictation` leaves a READY engine
        READY (see `observe_record`), and one that fails after the end is not why Sayso ended."""
        err = problem if isinstance(problem, FriendlyError) else friendly_error(problem)
        with self._lock:
            if err.kind == MIC_STUCK:   # a press was refused: said again, in the place it has
                self._stuck = self._new_stuck()
                self._heard_nothing = replace(make_error(MIC_NO_SOUND), of_refused=True)
                return self._stuck
            self._last_problem = err.title + (f" ({err.detail})" if err.detail else "")
            if dictation:
                self._say(err)
                return err
            self._error = err
            self._error_stopped = engine_stopped or self._phase != READY
            if self._error_stopped:
                self._phase = STOPPED
        return err

    def _say(self, err: FriendlyError) -> None:
        """What came of a dictation or a press, unless something says why Sayso does not run. Nor
        does it hold up a setup or a start that is under way. Holds the lock."""
        if not self._has_reason() and self._phase not in (NEEDS_SETUP, STARTING):
            self._error, self._error_stopped = err, False

    def _has_reason(self) -> bool:
        """The error on show says why Sayso does not run. What comes of a dictation that was still
        under way never takes its place: the reason is what a start waits for. Holds the lock."""
        return self._error is not None and self._error_stopped

    def clear_error(self, kind: str = "") -> None:
        """Take the error away. With `kind`, only an error of that kind."""
        with self._lock:
            if not kind:
                self._heard_nothing = None
            self._over((kind,) if kind else ())

    def _over(self, kinds: tuple[str, ...]) -> None:
        """A problem of these kinds is over, () for any. Under the lock."""
        if self._error is not None and (not kinds or self._error.kind in kinds):
            self._error = None
        if self._last_error is not None and (not kinds or self._last_error.kind in kinds):
            self._last_error = None

    def observe_access(self, allowed: str) -> None:
        """How much of the permission to paste Sayso has (`access.status`), each time the guide has
        read it: when the menu opens, and while the guide's window is open. While Sayso is ready, what
        the menu says follows it both ways. Not before that: the error then says why Sayso does not
        run, and a start waits for it. During a dictation nothing new shows."""
        error = cannot_paste(allowed)
        with self._lock:
            if self._phase != READY:
                return
            if error is None:
                self._over(CANNOT_PASTE)
            elif self._error is None and self._session_state == IDLE:
                self._error, self._error_stopped = error, False

    def observe_microphone(self, stuck: bool, heard_at: float = float("-inf")) -> None:
        """Whether macOS keeps the microphone since an earlier recording (`recorder.stuck`), polled
        from the main thread. The message is one object for as long as it says the same: the
        recording bar shows each new one. When macOS lets go and a press was refused before that,
        the menu goes on as after any other press that heard nothing: "Ready" alone would leave open
        why nothing came of it.

        `heard_at` is when a recording last began to hear something (`recorder.heard_at`). When that
        is later than the last result, what came of that dictation is old: something else may be on
        the clipboard by now."""
        with self._lock:
            if heard_at > self._result_at:
                self._last_error, self._last_line, self._last_interrupted = None, "", False
            said = self._new_stuck() if stuck else None
            if said != self._stuck:
                self._stuck = said
            if said is None and self._heard_nothing is not None:
                self._say(self._heard_nothing)
                self._heard_nothing = None

    def _new_stuck(self) -> FriendlyError:
        """Holds the lock."""
        return mic_stuck(self._last_safe, transcribing=self._session_state == PROCESSING,
                         waited=self._gave_up)

    def observe_session(self, state: str) -> None:
        """The session's own state (IDLE, RECORDING, PROCESSING), polled from the main thread.
        A recording clears what was said before it; a short-lived line said during it keeps its
        time across the ticks."""
        with self._lock:
            started = state == RECORDING and self._session_state != RECORDING
            self._session_state = state
            if state != PROCESSING:
                self._gave_up = False
            if state == RECORDING and self._phase == READY:
                self._error = None   # the user is trying again; the old complaint is stale
                self._heard_nothing = None
                self._no_speech = self._interrupted = False
                self._notice = ""
                if started and not self._transient_busy:
                    self._transient = ""   # said before this recording

    def observe_record(self, rec: dict) -> None:
        """One history record, from the pipeline thread. An error shows; the next good dictation
        clears it. A cancelled recording (Esc) is not an error. A dictation that heard no
        speech is not an error either: the status line says so until the next one. One that macOS did
        not let Sayso paste is both: a good dictation, kept like any other, and an error that says
        why its words are only on the clipboard.

        The text of the last good dictation is kept here, in memory, for Copy Last Transcript
        and Paste Last Transcript. With history off, or when its history line could not be
        written, it is the only copy, and it is gone when the app quits.

        A press dropped while a dictation is being transcribed shows "Still working on the last
        dictation" over "Transcribing…" for `BUSY_NOTICE_SECONDS`; any result clears it.

        A press while Sayso restarts changes nothing: what came of the dictation is on show, and the
        restart waits until it has been read."""
        with self._lock:
            if self._phase == RESTARTING and not is_dictation(rec):
                return
        status, err = rec.get("status"), None
        notice = record_notice(rec)
        if status == "busy":
            with self._lock:
                self._transient = notice or ""
                self._transient_until = self._clock() + BUSY_NOTICE_SECONDS
                self._transient_busy = True
            return
        with self._lock:
            self._transient = ""   # the dictation the busy press waited on has its result
            self._interrupted = interrupted(rec)
        if status == "error":
            err = self.fail(record_error(rec), dictation=True)
            with self._lock:
                self._no_speech = False
                self._notice = ""
        elif status == "ok":
            text, refused = rec.get("refined"), rec.get("code") in REFUSED
            with self._lock:
                if not refused and not self._has_reason():
                    self._error = None
                self._no_speech = False
                # "Copied. Press Command-V to paste", only filler words, or nothing
                self._notice = line_about(rec)
                if isinstance(text, str) and text.strip():
                    self._last_text = text
                    self._last_text_unsaved = rec.get("history_saved") is False
                    self._last_text_mark = rec.get("history_mark")
                    if rec.get("code") not in ON_CLIPBOARD:
                        self._dictations += 1
            if refused:
                err = self.fail(record_error(rec), dictation=True)
        elif status == "empty":
            with self._lock:
                self._no_speech = True
        elif status == "low_confidence" and interrupted(rec):
            with self._lock:
                self._notice = line_about(rec)  # else the bar's Nothing pasted is enough
        self._note_outcome(rec, err)

    # ---- the last dictation's outcome, for the recording bar -----------------------------------

    def observe_paste(self, asking: bool = False) -> int:
        """A paste went out, into an app that is not known yet. `asking`: `observe_paste_app` will
        say, with the number that this returns. The record of the same dictation comes a moment
        later."""
        with self._lock:
            self._pastes += 1
            self._paste_app, self._paste_asking = 0, asking
            return self._pastes

    def observe_paste_app(self, paste: int, app: int) -> None:
        """The app that paste number `paste` went to (0: not certain), before or after its record.
        Too late for a paste that is no longer the last one."""
        with self._lock:
            if paste != self._pastes:
                return
            self._paste_app, self._paste_asking = app, False
            if self._outcome_paste == paste:
                self._outcome = replace(self._outcome, app=app, asking=False)

    def _note_outcome(self, rec: dict, err: FriendlyError | None = None) -> None:
        """Every record but a dropped busy press is the result of one dictation: keep what came
        of it. Only the word count is kept, never the text. `err` is why it failed or was not
        pasted."""
        status = rec.get("status")
        if status == "busy":
            return
        text = rec.get("refined")
        words = len(text.split()) if status == "ok" and isinstance(text, str) else 0
        code, dictation = rec.get("code"), is_dictation(rec)
        injected = rec.get("injected") is True
        raw = rec.get("raw")
        # Read here, compared and dropped: only whether there is an original is kept. The bar
        # offers one only when its words or its question marks differ from the paste's, not for
        # capitals or other marks (original.same_words); the shortcut and History still use it.
        # With Hindi words in Roman script the session has compared them in that script, as Use
        # Original puts them back, and says when they are the same (session.py, original_same).
        pasted = status == "ok" and injected and code not in ON_CLIPBOARD
        original = (pasted and has_original(text, raw) and not same_words(text, raw)
                    and not rec.get("original_same"))
        with self._lock:
            self._came(Outcome(self._outcome.seq + 1, str(status or ""), injected,
                               code if isinstance(code, str) else "", words, original,
                               self._paste_app if pasted else 0,
                               self._paste_asking if pasted else False, interrupted(rec)), dictation)
            self._outcome_paste = self._pastes if pasted else 0
            if dictation:
                self._last_safe, self._heard_nothing, self._last_error = got_there(rec), None, err
                self._last_line = line_about(rec)
                self._last_interrupted = interrupted(rec)
                if self._last_safe:
                    self._original_interrupted = self._last_interrupted
                self._failed_at = float("-inf")
                if status in ("error", "low_confidence"):
                    self._failures, self._failed_at = self._failures + 1, self._clock()
                    if self._phase == RESTARTING and not self._gave_up:
                        # The restart waited for this one, and is off now (Restart). In one step
                        # with the record, so that the bar finds the reason beside it.
                        self._phase = self._phase_before
                        self._notice = self._last_line
                self._gave_up = False

    def _came(self, outcome: Outcome, dictation: bool = True) -> None:
        """Holds the lock."""
        self._outcome = outcome
        if dictation:
            self._result, self._result_at = outcome, self._clock()

    def observe_paste_again(self, interrupted: bool) -> None:
        """A text was pasted again, from History or as the last transcript, went out (pasted, or
        on the clipboard) and handed the session its own words before clean-up, so Use Original
        goes back to them now. A paste without such words does not come here: the session keeps
        the last paste's words when the text is the same, or none, and this word stays with
        them. `interrupted`: the microphone was interrupted in its dictation
        (status.interrupted). Nothing on show changes; only what the next Use Original says."""
        with self._lock:
            self._original_interrupted = bool(interrupted)

    def observe_use_original(self, outcome: str, words: int = 0, notice: str = "") -> None:
        """What came of a Use Original (original.py), from a worker. `notice` is the status
        line's sentence, "" for none. Only counts and codes are kept, never the text.

        - In place: the bar shows Pasted with the original's word count (and no Use Original
          button: it is used), and the status line goes back to its usual words. It went into
          the field of the last paste, so into the same app.
        - On the clipboard: the bar shows "Copied. Press Command-V to paste", and the status
          line keeps that sentence until the next dictation, as after one that found no field.
        - Nothing to use (no original, or it is already in place), or it failed: the bar says
          so briefly, held as long as Nothing pasted, and the status line for
          `BUSY_NOTICE_SECONDS`.
        - A dictation under way: the status line for that long, over "Listening…" or
          "Transcribing…". The bar keeps showing that dictation ("Listening…" is the sign that
          the microphone is open), and a result there could take the place of its own."""
        with self._lock:
            if outcome in (ORIGINAL_SWAPPED, ORIGINAL_COPIED):
                self._transient = ""
                self._no_speech = False
                self._notice = self._last_line = notice
                self._last_error = None
                # It is an earlier text when nothing came of the last dictation.
                self._interrupted = self._last_interrupted = self._original_interrupted
                code = COPIED_NO_FIELD if outcome == ORIGINAL_COPIED else ""
                self._came(Outcome(self._outcome.seq + 1, "ok", True, code, words,
                                   app=0 if code else self._paste_app,
                                   asking=False if code else self._paste_asking))
                self._outcome_paste = 0 if code else self._pastes
                return
            if notice:
                self._transient = notice
                self._transient_until = self._clock() + BUSY_NOTICE_SECONDS
                self._transient_busy = outcome == PASTE_BUSY
            if outcome in (NO_ORIGINAL, ORIGINAL_SAME, ORIGINAL_FAILED):
                self._came(Outcome(self._outcome.seq + 1, "ok", False, outcome))
                self._outcome_paste = 0

    def outcome(self) -> Outcome:
        """What came of the last dictation, with a number that goes up once per dictation."""
        with self._lock:
            return self._outcome

    def result(self) -> tuple[Outcome, float]:
        """The same, and how many seconds ago it came. Never what came of a press that recorded
        nothing (`status.is_dictation`): the bar says that, but nobody waits for it."""
        with self._lock:
            return self._result, self._clock() - self._result_at
