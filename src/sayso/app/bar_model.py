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
    PASTED        "Pasted" and the word count, then back to rest
    NO_SPEECH     "No speech detected", nothing pasted
    COPIED        no text field had the focus: "Copied. Press Command-V to paste"
    ATTENTION     a problem, with one Fix… button that opens the fix for that kind of problem
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

# ---- states, settings and words -------------------------------------------------------------

HIDDEN, RESTING, LISTENING, HANDS_FREE, TRANSCRIBING, PASTED, NO_SPEECH, COPIED, ATTENTION = (
    "hidden", "resting", "listening", "hands_free", "transcribing", "pasted", "no_speech",
    "copied", "attention")
STATES = (HIDDEN, RESTING, LISTENING, HANDS_FREE, TRANSCRIBING, PASTED, NO_SPEECH, COPIED,
          ATTENTION)

# recording_bar.show
SHOW_ALWAYS, SHOW_WHILE_DICTATING, SHOW_OFF = "always", "while_dictating", "off"
SHOW_CHOICES = (SHOW_ALWAYS, SHOW_WHILE_DICTATING, SHOW_OFF)
SHOW_TITLES = {SHOW_ALWAYS: "Always", SHOW_WHILE_DICTATING: "Only While Dictating",
               SHOW_OFF: "Off"}

# recording_bar.position: along the bottom of the screen.
EDGE_BOTTOM, EDGE_LEFT, EDGE_RIGHT = "bottom", "left", "right"
EDGES = (EDGE_BOTTOM, EDGE_LEFT, EDGE_RIGHT)

# The session's own states (sayso.session), copied so this module imports nothing heavy.
SESSION_IDLE, SESSION_RECORDING, SESSION_PROCESSING = "IDLE", "RECORDING", "PROCESSING"

# Status codes a dictation can report (sayso.status). Only the ones the bar acts on.
CODE_COPIED_NO_FIELD = "copied_no_field"
CODE_BUSY = "busy"

LABEL_TRANSCRIBING = "Transcribing…"
LABEL_PASTED = "Pasted"
LABEL_NO_SPEECH = "No speech detected"
META_NOTHING_PASTED = "Nothing pasted"
LABEL_COPIED = "Copied. Press Command-V to paste"
ACTION_DONE_TITLE = "Done"
ACTION_FIX_TITLE = "Fix…"
ACTION_USE_ORIGINAL_TITLE = "Use Original"
HIDE_FOR_AN_HOUR = "Hide for 1 Hour"
HOVER_META = "Click for hands-free mode"
# Spoken by VoiceOver for states that show no words of their own.
SPOKEN_LISTENING = "Listening…"
SPOKEN_HANDS_FREE = "Hands-free mode"
SPOKEN_RESTING = "Recording bar"

# What a button does.
DO_DONE, DO_FIX, DO_USE_ORIGINAL = "done", "fix", "use_original"

# Use Original ships in a later change. Until then the Pasted state shows no button.
SHOW_USE_ORIGINAL = False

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
NO_SPEECH_HOLD_S = 1.5
COPIED_HOLD_S = 4.0        # long enough to read what to press
ATTENTION_HOLD_S = 8.0
HIDE_FOR_S = 3600.0
FAST_TICK_S = 1 / 30       # while the bars or the dots move
IDLE_TICK_S = 0.1          # otherwise: watching for the next dictation


@dataclass(frozen=True)
class BarInput:
    """Everything the bar needs from the app, read once per tick by `read_input`."""
    ready: bool = False            # the engine is running and waiting for the shortcut
    session: str = SESSION_IDLE    # IDLE, RECORDING or PROCESSING
    hands_free: bool = False       # this recording is in hands-free mode
    error: object | None = None    # the current FriendlyError (title, action), or None
    no_speech: bool = False        # the last dictation heard no speech
    notice: str = ""               # a status code from the last dictation, or ""
    last_text: str = ""            # the last good dictation's text (words are counted, not kept)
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

    @property
    def visible(self) -> bool:
        return self.shape != "none"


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
    """The state machine. `update` is called on every tick with a fresh `BarInput` and the
    monotonic time, and returns the `BarView` to draw."""

    def __init__(self, show: str = SHOW_ALWAYS) -> None:
        self.show = show if show in SHOW_CHOICES else SHOW_ALWAYS
        self.state = HIDDEN
        self.hover = False
        self.hidden_until = float("-inf")   # Hide for 1 Hour hides the resting bar until then
        self._since = 0.0                   # when the current state began
        self._started = 0.0                 # when the current recording began, for the timer
        self._prev_session = SESSION_IDLE
        self._seen_error: object | None = None    # the last problem already shown or settled
        self._error: object | None = None         # the problem ATTENTION shows
        self._error_at_start: object | None = None
        self._text_at_start = ""
        self._processed = False             # this dictation went through PROCESSING
        self._words = 0
        self._input = BarInput()

    # ---- inputs from the view -----------------------------------------------------------------

    def set_show(self, show: str) -> None:
        if show in SHOW_CHOICES:
            self.show = show

    def hide_for_an_hour(self, now: float) -> None:
        self.hidden_until = now + HIDE_FOR_S
        if self.state == RESTING:
            self._enter(HIDDEN, now)

    # ---- the machine --------------------------------------------------------------------------

    def _enter(self, state: str, now: float) -> None:
        if state != self.state:
            self.state, self._since = state, now

    def _rest_state(self, inp: BarInput, now: float) -> str:
        if self.show == SHOW_ALWAYS and inp.ready and now >= self.hidden_until:
            return RESTING
        return HIDDEN

    def update(self, inp: BarInput, now: float) -> BarView:
        self._input = inp
        prev, session = self._prev_session, inp.session
        self._prev_session = session
        if self.show == SHOW_OFF:
            self._enter(HIDDEN, now)
            return self.view(now)

        if session == SESSION_RECORDING:
            if prev != SESSION_RECORDING:
                self._begin(inp, now)
            self._enter(HANDS_FREE if inp.hands_free else LISTENING, now)
        elif session == SESSION_PROCESSING:
            if prev == SESSION_IDLE:
                self._begin(inp, now)   # a recording too short to see: time it from here
            self._processed = True
            self._enter(TRANSCRIBING, now)
        elif prev in (SESSION_RECORDING, SESSION_PROCESSING):
            self._finish(inp, now)
        elif inp.error is not None and inp.error is not self._seen_error:
            # A problem outside a dictation (the engine could not start), or one recorded just
            # after the session went idle (a microphone that never delivered).
            self._seen_error = self._error = inp.error
            self._enter(ATTENTION, now)

        self._expire(inp, now)
        return self.view(now)

    def _begin(self, inp: BarInput, now: float) -> None:
        self._started = now
        self._text_at_start = inp.last_text
        self._error_at_start = inp.error
        self._processed = False

    def _finish(self, inp: BarInput, now: float) -> None:
        """A dictation just ended. Its outcome is already in the state: a dictation records its
        result before the session goes back to IDLE."""
        if inp.error is not None and inp.error is not self._error_at_start:
            self._seen_error = self._error = inp.error
            self._enter(ATTENTION, now)
            return
        self._seen_error = inp.error
        if inp.no_speech:
            self._enter(NO_SPEECH, now)
        elif inp.notice == CODE_COPIED_NO_FIELD:
            self._enter(COPIED, now)
        elif (self._processed or inp.last_text != self._text_at_start) and inp.last_text.strip():
            self._words = word_count(inp.last_text)
            self._enter(PASTED, now)
        else:
            # Cancelled (cancel button, Esc) or discarded: straight back to rest. A problem
            # recorded a moment later still shows, as a fresh error on the next tick.
            self._enter(self._rest_state(inp, now), now)

    def _expire(self, inp: BarInput, now: float) -> None:
        holds = {PASTED: PASTED_HOLD_S, NO_SPEECH: NO_SPEECH_HOLD_S, COPIED: COPIED_HOLD_S,
                 ATTENTION: ATTENTION_HOLD_S}
        if self.state in holds:
            if self.state == ATTENTION and inp.error is None:
                self._enter(self._rest_state(inp, now), now)   # fixed (Try Again worked)
            elif not self.hover and now - self._since >= holds[self.state]:
                self._enter(self._rest_state(inp, now), now)
        elif self.state in (HIDDEN, RESTING):
            self._enter(self._rest_state(inp, now), now)
        if self.state == HIDDEN:
            self.hover = False   # nothing on screen to be over

    # ---- what to draw -------------------------------------------------------------------------

    def view(self, now: float) -> BarView:
        s, inp = self.state, self._input
        if s == HIDDEN:
            return BarView(HIDDEN, "none")
        if s == RESTING:
            if self.hover and inp.hotkey_words:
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
                           spoken=SPOKEN_HANDS_FREE if hands_free else SPOKEN_LISTENING)
        if s == TRANSCRIBING:
            return BarView(s, "capsule", label=LABEL_TRANSCRIBING, lamp=LAMP_TRANSCRIBING,
                           dots=True, spoken=LABEL_TRANSCRIBING)
        if s == PASTED:
            return BarView(s, "capsule", label=LABEL_PASTED, meta=words_meta(self._words),
                           action=ACTION_USE_ORIGINAL_TITLE if SHOW_USE_ORIGINAL else "",
                           action_do=DO_USE_ORIGINAL if SHOW_USE_ORIGINAL else "",
                           lamp=LAMP_DONE, spoken=f"{LABEL_PASTED}, {words_meta(self._words)}")
        if s == NO_SPEECH:
            return BarView(s, "capsule", label=LABEL_NO_SPEECH, meta=META_NOTHING_PASTED,
                           lamp=LAMP_NO_SPEECH, spoken=f"{LABEL_NO_SPEECH}. {META_NOTHING_PASTED}.")
        if s == COPIED:
            return BarView(s, "capsule", label=LABEL_COPIED, lamp=LAMP_DONE, spoken=LABEL_COPIED)
        title = getattr(self._error, "title", "") or "Something went wrong"
        return BarView(ATTENTION, "capsule", label=title, action=ACTION_FIX_TITLE,
                       action_do=DO_FIX, lamp=LAMP_ATTENTION, spoken=title)

    @property
    def fix_action(self) -> str:
        """What Fix… does: the shown problem's errors.ACTION_ value, or ""."""
        return getattr(self._error, "action", "") or ""

    def wants_fast_ticks(self) -> bool:
        return self.state in (LISTENING, HANDS_FREE, TRANSCRIBING)


# ---- the one adapter between the app and the bar --------------------------------------------

def _notice_codes() -> dict[str, str]:
    """{status line text: status code}, for the notices the app's state carries as text. Empty
    when this build has no status codes yet."""
    try:
        from .. import status  # type: ignore[attr-defined]
    except ImportError:
        return {}
    return {text: code for code, text in getattr(status, "TEXT", {}).items()}


_NOTICE_CODES = _notice_codes()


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
    remote = hotkey_remote(controller)
    hands_free = False
    if remote is not None and session == SESSION_RECORDING:
        try:
            hands_free = bool(remote.hands_free())
        except Exception:  # noqa: BLE001 - a bar must never break on a read
            hands_free = False
    return BarInput(ready=snap.phase == "ready", session=session, hands_free=hands_free,
                    error=snap.error, no_speech=snap.no_speech,
                    notice=_NOTICE_CODES.get(getattr(snap, "notice", "") or "", ""),
                    last_text=snap.last_text or "", hotkey_words=snap.hotkey_words,
                    can_start=remote is not None and snap.phase == "ready")


# ---- the microphone level -------------------------------------------------------------------

class LevelMeter:
    """The level the bars follow. `feed` runs on the audio thread for every block: one dot
    product while the bar is listening, one attribute read otherwise. It keeps the loudest
    block since the main thread last asked, as a plain float, so neither side ever waits for
    the other. Nothing is stored beyond that one number."""

    def __init__(self) -> None:
        self.active = False   # set by the main thread while a recording shows
        self._peak = 0.0      # mean square of the loudest block since the last take()

    def feed(self, block) -> None:
        if not self.active:
            return
        try:
            x = block[:, 0] if getattr(block, "ndim", 1) == 2 else block
            n = len(x)
            if n:
                ms = float((x * x).sum()) / n
                if ms > self._peak:
                    self._peak = ms
        except Exception:  # noqa: BLE001 - the audio thread must never see an exception
            pass

    def take(self) -> float:
        """The RMS of the loudest block since the last call, and start again. Main thread."""
        peak, self._peak = self._peak, 0.0
        return math.sqrt(peak) if peak > 0 else 0.0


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
    width = x + END_SPACER + PAD_R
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


def snap_edge(center_x: float, visible: Rect) -> str:
    """Where a dropped bar goes: the left third of the screen is left, the right third right,
    the middle the bottom centre."""
    vx, _vy, vw, _vh = visible
    if center_x < vx + vw / 3:
        return EDGE_LEFT
    if center_x > vx + 2 * vw / 3:
        return EDGE_RIGHT
    return EDGE_BOTTOM


def screen_for_point(point: tuple[float, float], frames: list[Rect]) -> int:
    """The index of the screen whose frame holds `point` (the pointer), else 0 (the main
    screen). Frames in AppKit's global coordinates."""
    px, py = point
    for i, (x, y, w, h) in enumerate(frames):
        if x <= px < x + w and y <= py < y + h:
            return i
    return 0


def sample_views(hotkey_words: str = "Fn or right Option") -> list[BarView]:
    """One view of every state the design shows, plus the hover and copied ones, for the
    offscreen build check (`selftest --ui`) and the tests."""

    class _Problem:
        title, action = "No microphone found", "retry"

    m = BarModel(SHOW_ALWAYS)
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
    views.append(m.update(BarInput(ready=True, last_text="Kal ki meeting 11 baje"), 11.0))
    for outcome in (BarInput(ready=True, no_speech=True),
                    BarInput(ready=True, notice=CODE_COPIED_NO_FIELD, last_text="Kal ki meeting"),
                    BarInput(ready=True, error=_Problem())):
        m.update(rec, 20.0)
        views.append(m.update(outcome, 21.0))
    return views
