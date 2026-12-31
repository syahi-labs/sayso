"""The recording bar, as logic with no AppKit: what it shows, how big it is, where it sits, and
how the microphone level becomes bars. `bar.py` draws what this decides; the tests drive this
directly.

Threads. `LevelMeter.feed` runs on the audio thread and does nothing else. Everything else runs
on the main thread: `read_input` (the one adapter between the app's state and the bar),
`BarModel.update`, the layout and the smoothing.

States, in the order a dictation goes through them:

    HIDDEN        nothing on screen (the setting, Hide for 1 Hour, or the app is not ready)
    RESTING       a sliver at the bottom of the screen; hovering shows the shortcut
    LISTENING     push to talk: bars from the real microphone level and a timer
    HANDS_FREE    the same, with cancel and Done
    TRANSCRIBING  "Transcribing…" with three dots
    PASTED        "Pasted in Mail" and the word count, with Use Original when clean-up changed the
                  words, then back to rest. "Pasted" alone when the app has no name or a long one
    NO_SPEECH     "No speech detected", nothing pasted
    NOTHING_PASTED  speech, but nothing to paste (only fillers, or too unsure to paste); also a
                  Use Original with nothing to use, in its own words
    COPIED        the words are only on the clipboard, because no text field had the focus:
                  "Copied. Press Command-V to paste"
    INTERRUPTED   the microphone was interrupted, so some of the text may be missing: in place of
                  PASTED and NO_SPEECH, and after COPIED, which says what to do
    ATTENTION     a problem, with one Fix… button that opens the fix for that kind of problem. When
                  macOS did not let go of the microphone, the button says Restart Sayso
"""
from __future__ import annotations

import contextlib
import math
from collections import deque
import time
from dataclasses import dataclass, replace
from typing import Callable

from ..original import FAILED as ORIGINAL_FAILED, NO_ORIGINAL, SAME as ORIGINAL_SAME
from ..session import IDLE as SESSION_IDLE
from ..session import PROCESSING as SESSION_PROCESSING
from ..session import RECORDING as SESSION_RECORDING
from ..status import COPIED_NO_FIELD, INTERRUPTED_TEXT, MIC_STUCK, ON_CLIPBOARD, REFUSED
from .errors import ACTION_RESTART, CANNOT_PASTE, mic_stuck
from .state import LINE_LISTENING, LINE_TRANSCRIBING, NO_OUTCOME, READY, Outcome

# ---- states, settings and words -------------------------------------------------------------

(HIDDEN, RESTING, LISTENING, HANDS_FREE, TRANSCRIBING, PASTED, NO_SPEECH, NOTHING_PASTED, COPIED,
 INTERRUPTED, ATTENTION) = ("hidden", "resting", "listening", "hands_free", "transcribing",
                            "pasted", "no_speech", "nothing_pasted", "copied", "interrupted",
                            "attention")
STATES = (HIDDEN, RESTING, LISTENING, HANDS_FREE, TRANSCRIBING, PASTED, NO_SPEECH, NOTHING_PASTED,
          COPIED, INTERRUPTED, ATTENTION)

# recording_bar.show
SHOW_ALWAYS, SHOW_WHILE_DICTATING, SHOW_OFF = "always", "while_dictating", "off"
SHOW_CHOICES = (SHOW_ALWAYS, SHOW_WHILE_DICTATING, SHOW_OFF)
SHOW_TITLES = {SHOW_ALWAYS: "Always", SHOW_WHILE_DICTATING: "Only While Dictating",
               SHOW_OFF: "Off"}

# recording_bar.position: along the bottom of the screen, in the centre or at a side.
EDGE_CENTRE, EDGE_LEFT, EDGE_RIGHT = "centre", "left", "right"
EDGES = (EDGE_CENTRE, EDGE_LEFT, EDGE_RIGHT)

# The status code (a record's `code`) for a dictation left on the clipboard because no text field
# had the focus. Matched as a code, never as the words shown for it.
CODE_COPIED_NO_FIELD = COPIED_NO_FIELD

LABEL_PASTED = "Pasted"
LABEL_PASTED_IN = "Pasted in {app}"
LABEL_NO_SPEECH = "No speech detected"
LABEL_NOTHING_PASTED = "Nothing pasted"
META_NOTHING_PASTED = "Nothing pasted"
# The bar's labels carry no full stop, as in the design; the status line's sentence for the same
# code ends with one.
LABEL_COPIED = "Copied. Press Command-V to paste"
LABEL_INTERRUPTED = INTERRUPTED_TEXT.removesuffix(".")
# Use Original when there is nothing to use, or it failed: shown in the Nothing pasted capsule
# and held as long, keyed by the outcome code AppState.observe_use_original records. The status
# line says the same in a sentence.
LABELS_NOTHING_TO_USE = {NO_ORIGINAL: "No original to use",
                         ORIGINAL_SAME: "Original already in place",
                         ORIGINAL_FAILED: "Could not use the original"}
ACTION_DONE_TITLE = "Done"
ACTION_CANCEL_TITLE = "Cancel"
ACTION_FIX_TITLE = "Fix…"
ACTION_USE_ORIGINAL_TITLE = "Use Original"
HIDE_FOR_AN_HOUR = "Hide for 1 Hour"
HOVER_META = "Click for hands-free mode"
# Spoken by VoiceOver for states that show no words of their own.
SPOKEN_HANDS_FREE = "Hands-free mode"
# VoiceOver action names are verbs, as every button title is.
ACTION_START_HANDS_FREE_TITLE = "Start Hands-free Mode"
SPOKEN_RESTING = "Recording bar"

# What a button does.
DO_DONE, DO_FIX, DO_USE_ORIGINAL = "done", "fix", "use_original"

# The design's colours.
LAMP_LISTENING = "#F97316"
LAMP_TRANSCRIBING = "#3B4BC8"
LAMP_DONE = "#22C55E"
LAMP_NO_SPEECH = "#A1A1AA"
LAMP_ATTENTION = "#EF4444"

# Timing, in seconds.
GROW_S = 0.12              # resting or hidden to full size
SHRINK_S = 0.2             # full size back to rest
PASTED_HOLD_S = 0.6        # how long Pasted stays before the bar shrinks back
PASTED_NAMED_HOLD_S = 1.2  # the same with the name of the app: long enough to read it
PASTED_ORIGINAL_HOLD_S = 3.0   # the same with Use Original on it: long enough to reach it
NAME_WAIT_S = 0.5          # how long VoiceOver waits for the app, longer than macOS may take to say
NEW_BUTTON_S = 0.5         # how long a button that a message brings takes no click
NO_SPEECH_HOLD_S = 1.5
COPIED_HOLD_S = 4.0        # long enough to read what to press
INTERRUPTED_HOLD_S = 8.0   # it comes when nobody expects it, and there is a lot to read
ATTENTION_HOLD_S = 8.0
HIDE_FOR_S = 3600.0
FAST_TICK_S = 1 / 30       # while the bars or the dots move
SLOW_TICK_S = 0.1          # a dictation under Reduce Motion, or a result waiting to go
APP_TICK_S = 0.2           # hidden or at rest: no timer of its own, only the app's tick (ui.py)


@dataclass(frozen=True)
class BarInput:
    """Everything the bar needs from the app, read once per tick by `read_input`."""
    ready: bool = False            # the engine is running and waiting for the shortcut
    session: str = SESSION_IDLE    # IDLE, RECORDING or PROCESSING
    hands_free: bool = False       # this recording is in hands-free mode
    error: object | None = None    # the current FriendlyError (title, action), or None
    stuck: object | None = None    # the one for a microphone that macOS did not let go of, or None
    outcome: Outcome = NO_OUTCOME  # what came of the last dictation (state.Outcome)
    reading: bool = False          # a restart waits until the person has read that
    age: float = 0.0               # then: how many seconds ago it came
    hotkey_words: str = ""         # "Fn or right Option"
    can_start: bool = False        # a click can start hands-free mode right now


@dataclass(frozen=True)
class BarView:
    """What to draw. `shape` is "none", "sliver" or "capsule"."""
    state: str = HIDDEN
    shape: str = "none"
    label: str = ""
    meta: str = ""
    action: str = ""      # button title
    action_do: str = ""   # one of the DO_ values
    cancel: bool = False
    lamp: str = ""
    wave: bool = False
    dots: bool = False
    spoken: str = ""      # for VoiceOver
    waiting: bool = False   # the line may still get the app's name: VoiceOver says it after that

    @property
    def visible(self) -> bool:
        return self.shape != "none"


def reading_time(out: Outcome, age: float = ATTENTION_HOLD_S) -> float:
    """How long the bar shows the lines about a dictation that was not pasted, or not all of it, 0
    when it shows none. Sayso does not end before that (restart.py): they would go with it. A pasted
    one needs no time, it is there to be seen, but not that words may be missing in it. `age`: how
    long ago it came when the restart begins."""
    first = 0.0
    if out.interrupted and out.code in REFUSED:
        # It says why macOS did not let Sayso paste, until a restart puts Copied in its place.
        first = min(max(age, COPIED_HOLD_S), ATTENTION_HOLD_S)
    elif out.code in ON_CLIPBOARD:
        first = COPIED_HOLD_S
    elif out.status in ("ok", "empty", "low_confidence") and not out.injected:
        first = NO_SPEECH_HOLD_S
    return first + (INTERRUPTED_HOLD_S if out.interrupted else 0.0)


def word_count(text: str) -> int:
    return len(text.split())


def words_meta(n: int) -> str:
    return "1 word" if n == 1 else f"{n} words"


def first_key(hotkey_words: str) -> str:
    """The first of the shortcut's alternatives ("Fn or right Option" is "Fn"): the hover hint
    names one, so the bar stays small. The menu's status line names them all."""
    return hotkey_words.split(" or ")[0].split(", ")[0]


def timer_text(seconds: float) -> str:
    """0:07, 1:42, 12:05."""
    whole = max(0, int(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


class BarModel:
    """The state machine. `update` is called with a fresh `BarInput` and the monotonic time, and
    returns the `BarView` to draw. Hide for 1 Hour is measured on `wall` (wall-clock seconds),
    which keeps counting while the Mac sleeps; the monotonic clock does not."""

    def __init__(self, show: str = SHOW_ALWAYS, wall: Callable[[], float] = time.time,
                 app_name: Callable[[int], str] = lambda app: "",
                 measure: Callable[[str, str], float] = lambda text, kind: 0.0) -> None:
        """`app_name`: the name of the app a paste went to, for its number (`Outcome.app`), ""
        when there is none. `measure`: the width of a text, as `layout` takes it."""
        self.show = show if show in SHOW_CHOICES else SHOW_ALWAYS
        self.state = HIDDEN
        self.hover = False
        self.hidden_until = float("-inf")   # wall clock: Hide for 1 Hour hides the resting bar
        self._wall = wall
        self._since = 0.0                   # when the current state began
        self._button: tuple = ()            # the button on show, and the message it belongs to
        self._came = 0.0                    # when that button came
        self._started = 0.0                 # when the current recording began, for the timer
        self._prev_session = SESSION_IDLE
        self._seen_error: object | None = None    # the last problem already shown or settled
        self._seen_stuck: object | None = None    # the last `BarInput.stuck` that was shown
        self._error: object | None = None         # the problem ATTENTION shows
        self._seen_seq: int | None = None   # the last dictation outcome already accounted for
        self._app_name, self._measure = app_name, measure
        self._words = 0
        self._original = False              # the Pasted state offers Use Original
        self._app = ""                      # the app Pasted names, only while it shows
        self._asked = 0                     # the number of the app whose name was asked for last
        self._nothing = LABEL_NOTHING_PASTED   # what the Nothing pasted capsule says
        self._interrupted = False           # INTERRUPTED is still to be shown
        self._input = BarInput()

    # ---- inputs from the view -----------------------------------------------------------------

    def set_show(self, show: str) -> None:
        if show in SHOW_CHOICES:
            self.show = show

    def hide_for_an_hour(self, now: float) -> None:
        self.hidden_until = self._wall() + HIDE_FOR_S
        if self.state == RESTING:
            self._enter(HIDDEN, now)

    # ---- the machine --------------------------------------------------------------------------

    def _enter(self, state: str, now: float) -> None:
        if state != self.state:
            self._result(state, now)

    def _result(self, state: str, now: float) -> None:
        """A new result shows for its full time, also when it replaces the same state (Use
        Original's own Pasted over the dictation's)."""
        self.state, self._since = state, now
        if state != PASTED:
            self._app = ""   # it was for that one line

    def _rest_state(self, inp: BarInput, now: float) -> str:
        if self.show == SHOW_ALWAYS and inp.ready and self._wall() >= self.hidden_until:
            return RESTING
        return HIDDEN

    def update(self, inp: BarInput, now: float) -> BarView:
        self._input = inp
        prev, session = self._prev_session, inp.session
        self._prev_session = session
        if self._seen_seq is None:
            self._seen_seq = inp.outcome.seq   # what happened before the bar existed is not news
        if self.show == SHOW_OFF:
            self._enter(HIDDEN, now)
            return self._on_show(now)

        if session == SESSION_RECORDING:
            if prev != SESSION_RECORDING:
                self._begin(inp, now)
            self._enter(HANDS_FREE if inp.hands_free else LISTENING, now)
        elif session == SESSION_PROCESSING:
            if prev == SESSION_IDLE:
                self._begin(inp, now)   # a recording too short to see: time it from here
            self._enter(TRANSCRIBING, now)
        elif prev in (SESSION_RECORDING, SESSION_PROCESSING) or self._is_new(inp.outcome):
            # A dictation just ended (or ended between two reads, unseen): show what came of it.
            self._finish(inp, now)
        elif inp.error is not None and inp.error is not self._seen_error and not (
                inp.stuck and self.state == ATTENTION and self._error is self._seen_stuck):
            # A problem outside a dictation (the engine could not start), or one recorded just
            # after the session went idle (a microphone that never delivered). It waits while the
            # message about the microphone is on show.
            self._new_problem(inp, now)
        elif inp.reading and self.state not in (COPIED, NO_SPEECH, NOTHING_PASTED, INTERRUPTED):
            # A press since, or the click, took it off the bar. It goes on where it would be now.
            self._interrupted = inp.outcome.interrupted
            self._show(inp.outcome, now - inp.age)

        if (self.state == PASTED and inp.outcome.seq == self._seen_seq
                and inp.outcome.app != self._asked):
            # Which app it was is found out beside the paste, so it can come a moment later.
            self._app, self._asked = self._name_that_fits(inp.outcome.app), inp.outcome.app
        self._expire(inp, now)
        return self._on_show(now)

    def _new_problem(self, inp: BarInput, now: float) -> None:
        self._seen_error = inp.error
        if (inp.stuck is not None and self.state in (COPIED, INTERRUPTED)
                and getattr(inp.error, "kind", "") in CANNOT_PASTE):
            return      # the menu was opened, asked for the access and says so. This says what to do
        in_its_place = self.state == ATTENTION and self._error is self._seen_stuck
        if getattr(inp.error, "of_refused", False):
            # macOS let go of the microphone, and the app says of a press that was refused before
            # that it heard nothing (AppState.observe_microphone). The bar says so in the place of
            # the reason that it shows for that press, and no longer than that one would have stayed.
            if in_its_place:
                self._error = inp.error
            return
        self._error = inp.error
        if in_its_place:
            self._result(ATTENTION, now)    # macOS let go: this one has a time of its own
        else:
            self._enter(ATTENTION, now)

    def _is_new(self, outcome: Outcome) -> bool:
        return self._seen_seq is not None and outcome.seq > self._seen_seq

    def _begin(self, inp: BarInput, now: float) -> None:
        self._started = now
        self._interrupted = False
        self._seen_error = inp.error        # an older problem is not this dictation's
        if self._is_new(inp.outcome):
            self._seen_seq = inp.outcome.seq   # nor an older outcome

    def _finish(self, inp: BarInput, now: float) -> None:
        """A dictation ended. Its record is already in: a dictation records its result before
        the session goes back to IDLE. What the bar says comes from that one record, never from
        what the app happened to remember of earlier ones."""
        out = inp.outcome if self._is_new(inp.outcome) else None
        if out is not None:
            self._seen_seq, self._interrupted = out.seq, out.interrupted
            if out.code == MIC_STUCK and inp.stuck is not None:
                self._show_stuck(inp, now)   # a press that was refused: the reason, at once
                return
        if (inp.error is not None and inp.error is not self._seen_error
                and (out is None or not inp.ready or out.status == "error"
                     or out.code in REFUSED)):
            self._seen_error = self._error = inp.error
            self._enter(ATTENTION, now)
            return
        self._seen_error = inp.error    # one that is not about this result: the menu says it
        if out is None:
            # Cancelled before anything was recorded, or discarded: straight back to rest. A
            # problem recorded a moment later still shows, as a fresh error on the next tick.
            self._enter(self._rest_state(inp, now), now)
        elif not self._show(out, now) and self.state != ATTENTION:
            self._enter(self._rest_state(inp, now), now)   # cancelled (Esc, the cancel button)
        # Else Sayso ended while this one was being written. The reason stays on show for its time.

    def _show(self, out: Outcome, now: float) -> bool:
        """The line about a dictation, or a Use Original. False when there is none."""
        if (out.interrupted and out.status == "ok" and out.injected
                and out.code not in ON_CLIPBOARD):
            # In place of Pasted. Where else the text is, or that there is none, comes first (`_next`).
            self._show_interrupted(now)
        elif out.status == "empty":
            self._result(NO_SPEECH, now)
        elif out.status == "ok" and out.code in ON_CLIPBOARD:
            # Also one that macOS did not let Sayso paste, when no error says so: Sayso is starting
            # again meanwhile, say (AppState.fail).
            self._result(COPIED, now)
        elif out.status == "ok" and out.injected:
            self._words, self._original = out.words, out.original
            self._app, self._asked = self._name_that_fits(out.app), out.app
            self._result(PASTED, now)
        elif out.status == "ok" and out.code in LABELS_NOTHING_TO_USE:
            # A Use Original with nothing to use: said briefly, never a silent press.
            self._nothing = LABELS_NOTHING_TO_USE[out.code]
            self._result(NOTHING_PASTED, now)
        elif out.status in ("ok", "low_confidence"):
            # Fillers only, or too unsure to paste: something was heard, nothing was pasted.
            self._nothing = LABEL_NOTHING_PASTED
            self._result(NOTHING_PASTED, now)
        else:
            self._interrupted = False
            return False
        return True

    def _name_that_fits(self, app: int) -> str:
        """The name of the app for Pasted, asked for once per result. "" when there is none, and
        when the bar would be wider with it than NAMED_MAX_W: a name is never cut."""
        try:
            name = self._app_name(app) if app else ""
            fits = name and layout(self._pasted(name), self._measure).width <= NAMED_MAX_W
        except Exception:  # noqa: BLE001 - the result has to show, with a name or without
            return ""
        return name if fits else ""

    def _show_stuck(self, inp: BarInput, now: float) -> None:
        self._seen_stuck = self._error = inp.stuck
        self._result(ATTENTION, now)

    def _show_interrupted(self, now: float) -> None:
        self._interrupted = False
        self._result(INTERRUPTED, now)

    def _next(self, inp: BarInput, now: float) -> None:
        """What was on show had its time, or nothing was: back to rest. But first what is still to
        be said about this dictation, and then a stuck microphone, if that has not been shown yet,
        or somebody points at the bar."""
        if self._interrupted:
            self._show_interrupted(now)
        elif inp.stuck is not None and (inp.stuck is not self._seen_stuck or self.hover):
            self._show_stuck(inp, now)
        else:
            self._enter(self._rest_state(inp, now), now)

    def _kept(self, inp: BarInput, now: float) -> bool:
        """The pointer keeps what it lies on, so that nobody has to hurry. But it can lie there for
        long (whoever clicked Done has it there), and a stuck microphone has to be said. So then it
        keeps only what has a button: a click meant for that one would hit Restart Sayso. And a
        restart does not wait for the pointer: who clicked the bar's own button has it there."""
        return (self.hover and not inp.reading
                and (inp.stuck is None or self.view(now).action != ""))

    def _expire(self, inp: BarInput, now: float) -> None:
        holds = {PASTED: (PASTED_ORIGINAL_HOLD_S if self._original else
                          PASTED_NAMED_HOLD_S if self._app else PASTED_HOLD_S),
                 NO_SPEECH: NO_SPEECH_HOLD_S,
                 NOTHING_PASTED: NO_SPEECH_HOLD_S, COPIED: COPIED_HOLD_S,
                 INTERRUPTED: INTERRUPTED_HOLD_S, ATTENTION: ATTENTION_HOLD_S}
        if self.state in holds:
            problem = inp.stuck if self._error is self._seen_stuck else inp.error
            if self.state == ATTENTION and problem is None:
                self._next(inp, now)   # fixed (Try Again worked, or macOS let go after all)
            elif (now - self._since >= holds[self.state] and not self._kept(inp, now)
                  and (self._interrupted or not inp.reading)):
                self._next(inp, now)
        elif self.state in (HIDDEN, RESTING):
            self._next(inp, now)
        if self.state == HIDDEN:
            self.hover = False   # nothing on screen to be over

    # ---- a click ------------------------------------------------------------------------------

    def _on_show(self, now: float) -> BarView:
        """What to draw from now on, and since when its button is there. Another message brings
        a new button, also in the same place: the next Fix… does something else."""
        view = self.view(now)
        button = view.action, self._error if view.state == ATTENTION else self._seen_seq
        if button != self._button:
            self._button, self._came = button, now
        return view

    def takes(self, what: str, pressed: float) -> bool:
        """Whether a click whose press began at `pressed` may do `what`. A message comes by itself,
        and its button can come right under a pointer that was about to click Done or the resting
        bar. So for a moment it takes no click. What begins or ends a dictation never waits."""
        return what not in (CLICK_FIX, CLICK_USE_ORIGINAL) or pressed - self._came >= NEW_BUTTON_S

    # ---- what to draw -------------------------------------------------------------------------

    def _pasted(self, app: str) -> BarView:
        label = LABEL_PASTED_IN.format(app=app) if app else LABEL_PASTED
        return BarView(PASTED, "capsule", label=label, meta=words_meta(self._words),
                       action=ACTION_USE_ORIGINAL_TITLE if self._original else "",
                       action_do=DO_USE_ORIGINAL if self._original else "",
                       lamp=LAMP_DONE, spoken=f"{label}, {words_meta(self._words)}")

    def view(self, now: float) -> BarView:
        s, inp = self.state, self._input
        if s == HIDDEN:
            return BarView(HIDDEN, "none")
        if s == RESTING:
            if self.hover and inp.hotkey_words and inp.stuck is None:
                hint = f"Hold {first_key(inp.hotkey_words)} to talk"
                return BarView(RESTING, "capsule", label=hint,
                               meta=HOVER_META if inp.can_start else "", spoken=SPOKEN_RESTING)
            return BarView(RESTING, "sliver", spoken=SPOKEN_RESTING)
        if s in (LISTENING, HANDS_FREE):
            hands_free = s == HANDS_FREE
            return BarView(s, "capsule", meta=timer_text(now - self._started),
                           action=ACTION_DONE_TITLE if hands_free else "",
                           action_do=DO_DONE if hands_free else "",
                           cancel=hands_free or self.hover, lamp=LAMP_LISTENING, wave=True,
                           spoken=SPOKEN_HANDS_FREE if hands_free else LINE_LISTENING)
        if s == TRANSCRIBING:
            return BarView(s, "capsule", label=LINE_TRANSCRIBING, lamp=LAMP_TRANSCRIBING,
                           dots=True, spoken=LINE_TRANSCRIBING)
        if s == PASTED:
            out = inp.outcome
            return replace(self._pasted(self._app), waiting=out.asking and out.seq == self._seen_seq
                           and now - self._since < NAME_WAIT_S)
        if s == NO_SPEECH:
            return BarView(s, "capsule", label=LABEL_NO_SPEECH, meta=META_NOTHING_PASTED,
                           lamp=LAMP_NO_SPEECH, spoken=f"{LABEL_NO_SPEECH}. {META_NOTHING_PASTED}.")
        if s == NOTHING_PASTED:
            return BarView(s, "capsule", label=self._nothing, lamp=LAMP_NO_SPEECH,
                           spoken=self._nothing)
        if s == COPIED:
            return BarView(s, "capsule", label=LABEL_COPIED, lamp=LAMP_DONE, spoken=LABEL_COPIED)
        if s == INTERRUPTED:
            return BarView(s, "capsule", label=LABEL_INTERRUPTED, lamp=LAMP_ATTENTION,
                           spoken=INTERRUPTED_TEXT)
        title = getattr(self._error, "title", "") or "Something went wrong"
        more = getattr(self._error, "more", "").replace("\n", " ")
        # A click on Fix… opens something. After this one Sayso is gone for a moment, so it says so.
        restarts = self.fix_action == ACTION_RESTART
        return BarView(ATTENTION, "capsule", label=title,
                       action=self._error.action_label if restarts else ACTION_FIX_TITLE,
                       action_do=DO_FIX, lamp=LAMP_ATTENTION,
                       spoken=f"{title}. {more}" if more else title)

    @property
    def fix_action(self) -> str:
        """What Fix… does: the shown problem's errors.ACTION_ value, or ""."""
        return getattr(self._error, "action", "") or ""

    def tick_interval(self, reduce_motion: bool = False) -> float | None:
        """How often the bar's own timer should run, or None for no timer at all. Hidden or at
        rest the bar has nothing to animate; the app's own tick wakes it when a dictation starts.
        Under Reduce Motion nothing moves, so nothing runs 30 times a second."""
        if self.state in (HIDDEN, RESTING):
            return None
        if self.state in (LISTENING, HANDS_FREE, TRANSCRIBING) and not reduce_motion:
            return FAST_TICK_S
        return SLOW_TICK_S


# States a VoiceOver user is told about as they happen, without moving to the bar. Only once the
# microphone has closed: spoken while it listens, VoiceOver would be recorded (on the built-in
# speakers) and could end up in the pasted text. The start cue marks the start.
ANNOUNCED = (TRANSCRIBING, PASTED, NO_SPEECH, NOTHING_PASTED, COPIED, INTERRUPTED, ATTENTION)


def announcement(previous: BarView, view: BarView) -> str:
    """What VoiceOver should say for the change from `previous` to `view`, or "". A line that may
    still get the name of the app is said once, when that is settled."""
    if view.state == previous.state and view.label == previous.label and not previous.waiting:
        return ""
    if view.waiting or view.state not in ANNOUNCED:
        return ""
    return view.spoken


# ---- the one adapter between the app and the bar --------------------------------------------

def hotkey_remote(controller):
    """The running hotkey layer's `HotkeyRemote`, or None when nothing is listening."""
    session = getattr(getattr(controller, "engine", None), "session", None)
    return getattr(session, "hotkey_remote", None) if session is not None else None


def read_input(controller) -> BarInput:
    """The bar's whole view of the app, on the main thread. It reads the session state straight
    from the engine (so the bar reacts within one tick, not at the menu's 5 Hz) and shares it
    with the app's state, exactly as the controller's own tick does."""
    engine = controller.engine
    session = engine.session_state()
    controller.state.observe_session(session)
    snap = controller.state.snapshot()
    outcome, age = controller.state.result() if snap.reading else (controller.state.outcome(), 0.0)
    remote = hotkey_remote(controller)
    hands_free = False
    if remote is not None:
        try:
            # Read on every tick, recording or not, so a stale answer can never outlive the
            # recording it belonged to.
            hands_free = bool(remote.hands_free()) and session == SESSION_RECORDING
        except Exception:  # noqa: BLE001 - a bar must never break on a read
            hands_free = False
    return BarInput(ready=snap.phase == READY, session=session, hands_free=hands_free,
                    error=snap.error, stuck=snap.stuck, outcome=outcome, reading=snap.reading,
                    age=age,
                    hotkey_words=snap.hotkey_words,
                    can_start=remote is not None and snap.phase == READY)


def accessible_actions(view: BarView) -> list[tuple[str, str]]:
    """The bar's buttons as VoiceOver actions: (name, what `click` returns), in screen order."""
    actions = []
    if view.state == RESTING:
        actions.append((ACTION_START_HANDS_FREE_TITLE, CLICK_START))
    if view.cancel or view.state in (LISTENING, HANDS_FREE):
        # The cancel button shows on hover; for VoiceOver it is always there while recording.
        actions.append((ACTION_CANCEL_TITLE, CLICK_CANCEL))
    if view.action:
        do = {DO_DONE: CLICK_FINISH, DO_FIX: CLICK_FIX,
              DO_USE_ORIGINAL: CLICK_USE_ORIGINAL}.get(view.action_do, CLICK_NONE)
        if do:
            actions.append((view.action, do))
    return actions


# ---- the microphone level -------------------------------------------------------------------

# The level is the loudest half millisecond. The recorder's blocks differ in length, and measured
# over a whole one, speech would look about 6 dB quieter.
LEVEL_SAMPLES = 8
# What is said between two looks of the bar. A MacBook's microphone gives less at a time, a headset
# up to an eighth of a second: the bar shows that over the looks until the next block.
LOOK_SAMPLES = 533
# So many looks in a row may find nothing new before the level is 0: blocks are not always on time.
LOOKS_WITHOUT_SOUND = 3


class LevelMeter:
    """The level the bars follow. `feed` runs on the audio thread for every block: a few
    microseconds while the bar is listening, one attribute read otherwise. It keeps one level for
    each look of the bar that the block covers, the loudest `LEVEL_SAMPLES` of that stretch. What
    the bar hasn't shown when the next block comes counts for that block's first level, so nothing
    loud is missed and the bar is never more than a block behind. A deque, so neither side ever
    waits for the other. Nothing else is stored, and no reference to the block is kept: it is only
    valid during the callback."""

    def __init__(self) -> None:
        self.active = False   # set by the main thread while a recording shows
        self.reset()

    def reset(self) -> None:
        """Forget what came before. Main thread, while not `active`."""
        self._levels: deque[float] = deque()    # mean squares the bar hasn't shown, oldest first
        self._last, self._without = 0.0, 0

    def feed(self, block) -> None:
        if not self.active:
            return
        try:
            x = block[:, 0] if getattr(block, "ndim", 1) == 2 else block
            size = min(LEVEL_SAMPLES, len(x))
            if size:
                pieces = x[:len(x) - len(x) % size].reshape(-1, size)
                loud = (pieces * pieces).sum(axis=1) / size
                looks, n = math.ceil(len(x) / LOOK_SAMPLES), len(loud)
                levels = [float(loud[n * i // looks:n * (i + 1) // looks].max())
                          for i in range(looks)]
                with contextlib.suppress(IndexError):    # the bar may take the last one meanwhile
                    while True:
                        levels[0] = max(levels[0], self._levels.popleft())
                self._levels.extend(levels)
        except Exception:  # noqa: BLE001 - the audio thread must never see an exception
            pass

    def take(self) -> float:
        """The RMS to show at this look of the bar. Main thread."""
        try:
            self._last, self._without = self._levels.popleft(), 0
        except IndexError:
            self._without += 1
            if self._without > LOOKS_WITHOUT_SOUND:
                self._last = 0.0
        return math.sqrt(self._last)


# The design's bar heights, in points: the shape the live bars are scaled by, and what Reduce
# Motion shows.
BAR_SHAPE = (8, 14, 20, 12, 18, 22, 10, 16, 12, 19, 9, 13)
BAR_COUNT = len(BAR_SHAPE)
BAR_MIN_H = 3.0
BAR_MAX_H = 22.0


class LevelSmoother:
    """RMS in, 0 to 1 out, on a decibel scale: quick to rise, slower to fall, so speech reads as
    speech and not as flicker. Keeps the last `BAR_COUNT` values, newest last, for the bars."""

    def __init__(self, floor_db: float = -55.0, ceil_db: float = -12.0, attack: float = 0.6,
                 release: float = 0.18) -> None:
        self.floor_db, self.ceil_db = floor_db, ceil_db
        self.attack, self.release = attack, release
        self.level = 0.0
        self.history: deque[float] = deque([0.0] * BAR_COUNT, maxlen=BAR_COUNT)

    def to_unit(self, rms: float) -> float:
        if rms <= 0:
            return 0.0
        db = 20.0 * math.log10(rms)
        return min(1.0, max(0.0, (db - self.floor_db) / (self.ceil_db - self.floor_db)))

    def push(self, rms: float) -> float:
        target = self.to_unit(rms)
        rate = self.attack if target > self.level else self.release
        self.level += rate * (target - self.level)
        self.history.append(self.level)
        return self.level

    def reset(self) -> None:
        self.level = 0.0
        self.history.extend([0.0] * BAR_COUNT)

    def heights(self) -> list[float]:
        """One height per bar, in points: the recent level, shaped like the design."""
        return [BAR_MIN_H + (BAR_MAX_H - BAR_MIN_H) * lv * (shape / BAR_MAX_H)
                for lv, shape in zip(self.history, BAR_SHAPE)]


def still_heights() -> list[float]:
    """Reduce Motion: the design's bars, standing still."""
    return [float(h) for h in BAR_SHAPE]


def dot_alpha(t: float, index: int, reduce_motion: bool = False) -> float:
    """The Transcribing… dots: each fades 0.3 to 1 and back over 1.2 s, 0.2 s apart."""
    if reduce_motion:
        return 0.8
    phase = ((t - 0.2 * index) % 1.2) / 1.2
    return 0.3 + 0.7 * (0.5 - 0.5 * math.cos(2 * math.pi * phase))


# ---- layout -----------------------------------------------------------------------------------

CAPSULE_H = 44.0
SLIVER_W, SLIVER_H = 52.0, 12.0
# An invisible margin above the sliver, so it is not a 12 pt target. Only above: the capsule that
# grows out of it on hover covers all of it, so the pointer never ends up outside both.
SLIVER_PAD_TOP = 6.0
PAD_L, PAD_L_CANCEL, PAD_R = 14.0, 8.0, 8.0
GAP = 10.0
CANCEL_D = 28.0
LAMP_D = 10.0
WAVE_BAR_W, WAVE_GAP, WAVE_H = 3.0, 2.5, 22.0
WAVE_W = BAR_COUNT * WAVE_BAR_W + (BAR_COUNT - 1) * WAVE_GAP
DOT_D, DOT_GAP = 6.0, 4.0
DOTS_W = 3 * DOT_D + 2 * DOT_GAP
ACTION_H, ACTION_PAD = 30.0, 12.0
END_SPACER = 6.0
BOTTOM_MARGIN = 16.0      # above the Dock (the screen's visible frame already leaves it out)
SIDE_MARGIN = 16.0
DRAG_SLOP = 4.0           # a press that moves less than this is a click
# How wide the bar may get with the name of an app on it. It is that wide already without one, with
# the longest hint on it (hold right Option, or click), so a name takes no more of the screen and
# Use Original stays within reach.
NAMED_MAX_W = 360.0


@dataclass(frozen=True)
class Piece:
    kind: str     # cancel, lamp, wave, dots, label, meta, action
    x: float
    width: float
    text: str = ""


@dataclass(frozen=True)
class Layout:
    width: float
    height: float
    pieces: tuple[Piece, ...] = ()


def layout(view: BarView, measure: Callable[[str, str], float]) -> Layout:
    """Sizes and x positions, left to right. `measure(text, kind)` is the text's width in
    points in the font for `kind` (label, meta or action); AppKit measures, tests pass a fake."""
    if view.shape == "sliver":
        return Layout(SLIVER_W, SLIVER_H + SLIVER_PAD_TOP)
    if view.shape != "capsule":
        return Layout(0.0, 0.0)
    items: list[tuple[str, float, str]] = []
    if view.cancel:
        items.append(("cancel", CANCEL_D, ""))
    if view.lamp:
        items.append(("lamp", LAMP_D, ""))
    if view.wave:
        items.append(("wave", WAVE_W, ""))
    if view.dots:
        items.append(("dots", DOTS_W, ""))
    if view.label:
        items.append(("label", math.ceil(measure(view.label, "label")), view.label))
    if view.meta:
        items.append(("meta", math.ceil(measure(view.meta, "meta")), view.meta))
    if view.action:
        items.append(("action", math.ceil(measure(view.action, "action")) + 2 * ACTION_PAD,
                      view.action))
    x = PAD_L_CANCEL if view.cancel else PAD_L
    pieces = []
    for i, (kind, width, text) in enumerate(items):
        if i:
            x += GAP
        pieces.append(Piece(kind, x, width, text))
        x += width
    width = x + GAP + END_SPACER + PAD_R   # the design's gap after the last item, then the end
    return Layout(width, CAPSULE_H, tuple(pieces))


def hit(lay: Layout, x: float, y: float) -> str:
    """Which button a click at (x, y) in the bar (origin top left) lands on: "cancel",
    "action", or "" for the bar itself."""
    mid = lay.height / 2
    for p in lay.pieces:
        if p.kind == "cancel" and p.x <= x <= p.x + p.width and abs(y - mid) <= CANCEL_D / 2:
            return "cancel"
        if p.kind == "action" and p.x <= x <= p.x + p.width and abs(y - mid) <= ACTION_H / 2:
            return "action"
    return ""


# What a click asks for.
CLICK_NONE, CLICK_START, CLICK_CANCEL, CLICK_FINISH, CLICK_FIX, CLICK_USE_ORIGINAL = (
    "", "start", "cancel", "finish", "fix", "use_original")


def click(view: BarView, target: str) -> str:
    """What a click on `target` (from `hit`) in `view` does. The bar carries it out."""
    if target == "cancel" and view.cancel:
        return CLICK_CANCEL
    if target == "action":
        return {DO_DONE: CLICK_FINISH, DO_FIX: CLICK_FIX,
                DO_USE_ORIGINAL: CLICK_USE_ORIGINAL}.get(view.action_do, CLICK_NONE)
    if view.state == RESTING:
        return CLICK_START   # the sliver, or the hint that grows out of it on hover
    return CLICK_NONE


Rect = tuple[float, float, float, float]   # x, y, width, height; y grows upwards (AppKit)


def bar_frame(edge: str, visible: Rect, lay: Layout) -> Rect:
    """The panel's frame on a screen whose visible frame (without the menu bar and the Dock) is
    `visible`: BOTTOM_MARGIN above its bottom, in the centre or against the left or right side.
    The sliver and the capsule share that bottom line and that anchor."""
    vx, vy, vw, _vh = visible
    w, h = lay.width, lay.height
    if edge == EDGE_LEFT:
        x = vx + SIDE_MARGIN
    elif edge == EDGE_RIGHT:
        x = vx + vw - SIDE_MARGIN - w
    else:
        x = vx + (vw - w) / 2
    return (round(x), round(vy + BOTTOM_MARGIN), w, h)


def over(frame: Rect, point: tuple[float, float]) -> bool:
    """Is the pointer at `point` on the bar at `frame`? One point around it counts as well, so the
    outermost row does not depend on how macOS rounds."""
    x, y, w, h = frame
    return x - 1 <= point[0] <= x + w + 1 and y - 1 <= point[1] <= y + h + 1


def snap_edge(mid_x: float, visible: Rect) -> str:
    """Where a dropped bar goes: the left third of the screen is left, the right third right,
    the middle the centre."""
    vx, _vy, vw, _vh = visible
    if mid_x < vx + vw / 3:
        return EDGE_LEFT
    if mid_x > vx + 2 * vw / 3:
        return EDGE_RIGHT
    return EDGE_CENTRE


def screen_for_point(point: tuple[float, float], frames: list[Rect]) -> int:
    """The index of the screen whose frame holds `point` (the pointer). Frames in AppKit's
    global coordinates, y upwards. The top edge counts: on a screen's top row (its menu bar) the
    pointer reads exactly the frame's top. Side by side screens share an x edge, which belongs
    to the right one, as the pointer reports it. A point outside every screen (possible for a
    moment while screens change) picks the nearest screen; no screens at all gives 0."""
    px, py = point
    for i, (x, y, w, h) in enumerate(frames):
        if x <= px < x + w and y <= py <= y + h:
            return i
    best, best_d = 0, math.inf
    for i, (x, y, w, h) in enumerate(frames):
        dx = max(x - px, 0.0, px - (x + w))
        dy = max(y - py, 0.0, py - (y + h))
        d = dx * dx + dy * dy
        if d < best_d:
            best, best_d = i, d
    return best


def overlaps(a: Rect, b: Rect) -> bool:
    """Whether two rectangles share any area."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def same_screen(previous: Rect, visibles: list[Rect]) -> int | None:
    """Mid-dictation the bar stays on its screen: the index of the screen whose visible frame is
    `previous`, or that overlaps it (the same screen, its Dock shown or hidden since). None when
    that screen is gone (unplugged), and the bar has to move to the pointer's screen."""
    if previous in visibles:
        return visibles.index(previous)
    for i, visible in enumerate(visibles):
        if overlaps(previous, visible):
            return i
    return None


def sample_views(hotkey_words: str = "Fn or right Option") -> list[BarView]:
    """One view of every state the design shows, plus the hover and copied ones and Pasted with
    the name of an app, for the offscreen build check (`selftest --ui`) and the tests."""

    class _Problem:
        title, action = "No microphone found", "retry"

    m = BarModel(SHOW_ALWAYS, app_name=lambda app: "Notes")
    ready = BarInput(ready=True, hotkey_words=hotkey_words, can_start=True)
    rec = BarInput(ready=True, session=SESSION_RECORDING, hotkey_words=hotkey_words)
    views = [m.update(ready, 0.0)]
    m.hover = True
    views.append(m.view(0.0))
    m.hover = False
    views.append(m.update(rec, 1.0))
    m.hover = True
    views.append(m.update(rec, 8.0))
    m.hover = False
    views.append(m.update(BarInput(ready=True, session=SESSION_RECORDING, hands_free=True), 9.0))
    views.append(m.update(BarInput(ready=True, session=SESSION_PROCESSING), 10.0))
    for seq, app in ((1, 0), (2, 1)):
        pasted = Outcome(seq, "ok", True, "", 5, original=True, app=app)
        views.append(m.update(BarInput(ready=True, outcome=pasted), 11.0))
    views.append(m.update(BarInput(ready=True, outcome=pasted, stuck=mic_stuck(True)), 15.0))
    # Use Original with nothing to use comes before "Nothing pasted", which is drawn the same.
    for seq, (out, error) in enumerate(((Outcome(0, "empty"), None),
                                        (Outcome(0, "ok", False, NO_ORIGINAL), None),
                                        (Outcome(0, "low_confidence"), None),
                                        (Outcome(0, "ok", True, CODE_COPIED_NO_FIELD, 4), None),
                                        (Outcome(0, "ok", True, interrupted=True), None),
                                        (Outcome(0, "error"), _Problem())), start=3):
        m.update(rec, 20.0)
        out = replace(out, seq=seq)
        views.append(m.update(BarInput(ready=True, outcome=out, error=error), 21.0))
    return views
