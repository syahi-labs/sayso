"""Global hotkey via pynput. Needs Accessibility (its newer names are in access.py) and Input
Monitoring for the terminal app.

Two things silently kill a pynput hotkey on macOS and neither raises: Secure Keyboard Entry
(Terminal menu, or any focused password field, or 1Password's prompt) and a missing Input
Monitoring grant. `sayso doctor` checks both.

A third one is ours to fix rather than to report, and this module handles both halves of it:
callbacks are dispatched to a worker thread so the tap callback always returns fast, and a
tap macOS disabled anyway is re-enabled from inside the handler.

pynput cannot see Fn (Globe) on its own. `FnReader` reads it from the raw flagsChanged event and
hands it on as the `FN` key, so `<fn>` works as a chord key in modes auto and hold."""
from __future__ import annotations

import re
import sys
import threading
import time
from typing import Callable

from pynput import keyboard
from pynput.keyboard import Key, KeyCode

from . import access, pynput_layout
from .activation import HELD, HOLDING, IDLE, RELEASE_PENDING, ActivationMachine, Effect
from .config import Config
from .dispatch import SessionDispatcher
from .session import PROCESSING, RECORDING

_SIDE = {
    Key.ctrl_l: Key.ctrl, Key.ctrl_r: Key.ctrl,
    Key.shift_l: Key.shift, Key.shift_r: Key.shift,
    Key.alt_l: Key.alt, Key.alt_r: Key.alt, Key.alt_gr: Key.alt,
    Key.cmd_l: Key.cmd, Key.cmd_r: Key.cmd,
}


_MODIFIERS = {Key.ctrl, Key.shift, Key.alt, Key.cmd}

HOTKEY_MODES = ("auto", "toggle", "hold")

# How often the binding asks the machine whether the release grace has run out. Only while a
# stop is pending: the ticker parks on an Event the rest of the time and costs nothing.
TICK_SECONDS = 0.010

# How long the parked ticker may sleep before it notices that close() was called.
CLOSE_POLL_SECONDS = 0.05


class CancelWatch:
    """How many times Esc has been seen, counted on the listener thread.

    A post-release buffer waits on the dispatcher's single worker thread, which is the same
    thread the queued `session.cancel` would have to run on: while the buffer sleeps, the Esc
    job is stuck behind it, and by the time it runs the dictation is already being transcribed.
    So Esc bumps this counter from the listener thread, the moment the key is seen, and the
    buffer polls it (a cancel generation counter). The queued job still
    does the actual cancelling; this only tells the buffer to get out of its way."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0

    def request(self) -> None:
        """Listener thread: Esc is down."""
        with self._lock:
            self._count += 1

    def generation(self) -> int:
        """The count as it stands. Taken before a wait, and handed back to `since`."""
        with self._lock:
            return self._count

    def since(self, generation: int) -> bool:
        with self._lock:
            return self._count != generation

    def aborter(self) -> Callable[[], bool]:
        """A predicate that answers True once Esc is pressed from here on."""
        generation = self.generation()
        return lambda: self.since(generation)


def permission_hint() -> str:
    """What to do when the listener never armed, with the setting as this macOS names it."""
    setting = access.setting_name() + (f" ({access.CHOOSE})" if access.can_choose_apps() else "")
    return (f"hotkey never armed: grant this terminal app {setting} and Input Monitoring in System "
            "Settings > Privacy & Security, turn off Secure Keyboard Entry, then restart the terminal.")


class HotkeyPermissionError(RuntimeError):
    """The listener started but never armed, so no keystroke would ever reach us."""


class ChosenAppsOnlyError(HotkeyPermissionError):
    """From macOS 27.3 on: the app is allowed for chosen apps only, so no dictation would be pasted.
    There is no start then. Nothing is said about the shortcut: whether it works is not known."""

    def __init__(self) -> None:
        super().__init__("not started: your terminal app is allowed for chosen apps only, and with "
                         f"that Sayso cannot paste. {access.terminal_fix(limited=True)}")


_UNSET = object()


def arming_error(listener) -> str | None:
    """pynput fails silently on macOS, so ask the listener whether it actually armed.

    `ListenerMixin._run` (pynput/_util/darwin.py) sets `IS_TRUSTED = AXIsProcessTrusted()`, logs a
    warning, and when `CGEventTapCreate` returns None it calls `_mark_ready()` and returns. `join()`
    then returns normally: no exception, no keys, nothing to tell the user what to fix. Not trusted
    means the Accessibility grant is missing. Trusted but no run loop (`_loop` still None once the
    listener is ready) means the event tap was refused: Input Monitoring or Secure Keyboard Entry.
    `_loop` is private, so a pynput that no longer has it degrades to the IS_TRUSTED check alone."""
    if not getattr(listener, "IS_TRUSTED", True):
        return permission_hint()
    loop = getattr(listener, "_loop", _UNSET)  # darwin sets it before _mark_ready when the tap armed
    if loop is None:
        return permission_hint()
    return None


def _listen(listener) -> None:
    """Enter the listener, refuse to pretend it works, then block until it ends."""
    if access.limited():
        raise ChosenAppsOnlyError()
    with listener as live:
        error = arming_error(live)
        if error:
            raise HotkeyPermissionError(error)
        live.join()
    # A listener can also lose trust mid-session; do not report a clean exit in that case.
    if not getattr(listener, "IS_TRUSTED", True):
        raise HotkeyPermissionError(permission_hint())


# macOS sends these two straight to the tap callback, whatever event mask the tap asked for.
TAP_DISABLED_BY_TIMEOUT = 0xFFFFFFFE
TAP_DISABLED_BY_USER_INPUT = 0xFFFFFFFF
TAP_DISABLED_EVENTS = (TAP_DISABLED_BY_TIMEOUT, TAP_DISABLED_BY_USER_INPUT)

# The volume and play keys come as system events, and so does Caps Lock, beside its own key event.
# pynput makes an NSEvent of each, on the listener's thread. For Caps Lock macOS takes that on the main
# thread only while a window of the app is in front, and ends the app (the same check as in
# keylayout.py). So pynput never gets one. The shortcut has to know of these keys all the same: another
# key under it means that the press was no dictation. `special_key` reads them from the event itself.
SYSTEM_EVENT = 14   # NSEventTypeSystemDefined
# Where such an event holds its subtype and its data1. Apple's headers have no names for these fields.
_SUBTYPE, _DATA1 = 0x53, 0x95
# From hidsystem/IOLLEvent.h and ev_keymap.h: the subtype of these keys, a key that goes down, and
# their numbers (volume, brightness, play, keyboard light and so on). Caps Lock is 4.
_AUX_CONTROL_BUTTONS, _KEY_DOWN = 8, 0x0A
_SPECIAL_KEYS = frozenset(range(24)) - {4}

TAP_DISABLED_REASON = {
    TAP_DISABLED_BY_TIMEOUT: "callback too slow",
    TAP_DISABLED_BY_USER_INPUT: "user input",
}


def enable_tap(tap) -> None:
    """Re-arm a disabled event tap. Imported lazily: Quartz exists only on macOS."""
    from Quartz import CGEventTapEnable

    CGEventTapEnable(tap, True)


def special_key(event) -> tuple | None:
    """The key of a system event and whether it goes down. None when the event is about something
    else, or about Caps Lock, which comes as a key of its own. The key itself is None when pynput has
    no name for it (brightness, say): pynput hands on a key that it cannot read in the same way."""
    from Quartz import CGEventGetIntegerValueField

    if CGEventGetIntegerValueField(event, _SUBTYPE) != _AUX_CONTROL_BUTTONS:
        return None
    data = CGEventGetIntegerValueField(event, _DATA1)
    number = data >> 16 & 0xFFFF
    if number not in _SPECIAL_KEYS:
        return None
    return keyboard.Listener._SPECIAL_KEYS.get((number, True)), data >> 8 & 0xFF == _KEY_DOWN


class TapRecovery:
    """Mixed in front of a pynput darwin listener so a disabled tap comes back by itself.

    pynput creates the tap in `ListenerMixin._run` (pynput/_util/darwin.py:225) and keeps it in a
    local, so there is no `self._tap` to reach for. It does hand the creation to an overridable
    method, `_create_event_tap` (darwin.py:267-281), which returns the tap: that is the one hook
    needed, and this class uses it only to keep the returned object.

    The disable events do reach us. `_handler` (darwin.py:283-298) forwards every event type to
    `_handle_message`, the backend's own extension point (darwin.py:300-306), and the keyboard
    implementation (pynput/keyboard/_darwin.py:279-330) has no branch for 0xFFFFFFFE or
    0xFFFFFFFF: they fall through to the modifier branch and are reported as a stray release,
    which is exactly why the hotkey stayed dead after macOS killed the tap. Intercepting them
    here re-enables the tap and drops the event. The tap is listen-only, so `_handler`'s return
    value is ignored by macOS; returning None matches what pynput itself does.

    It also keeps the system events away from pynput and hands on their keys itself (see
    SYSTEM_EVENT)."""

    _tap = None

    def _create_event_tap(self):
        tap = super()._create_event_tap()
        self._tap = tap
        return tap

    def _handle_message(self, proxy, event_type, event, refcon, *rest):
        if event_type in TAP_DISABLED_EVENTS:
            self._tap_disabled(event_type)
            return None
        if event_type == SYSTEM_EVENT:
            found = special_key(event)
            if found is not None:
                key, down = found
                (self.on_press if down else self.on_release)(key, *rest)
            return None
        return super()._handle_message(proxy, event_type, event, refcon, *rest)

    def _tap_disabled(self, event_type) -> None:
        # Nothing here may raise: pynput's _emitter would take the exception as a reason to stop
        # the listener, which is the failure this class exists to prevent. Each outcome says what
        # actually happened; a line claiming a re-enable that did not happen would send the user
        # looking in the wrong place.
        head = f"macOS disabled the hotkey tap ({TAP_DISABLED_REASON.get(event_type, event_type)});"
        if self._tap is None:
            self._note(f"{head} no tap handle to re-enable, press Ctrl+C and restart")
            return
        try:
            enable_tap(self._tap)
        except Exception as e:  # noqa: BLE001 - a tap we cannot re-arm is still not worth a crash
            self._note(f"{head} re-enabling it failed ({type(e).__name__}), press Ctrl+C and restart")
            return
        self._note(f"{head} re-enabled it")

    @staticmethod
    def _note(line: str) -> None:
        try:
            print(line, file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001 - a closed stderr must not stop the listener either
            pass


_RECOVERING: dict[type, type] = {}


def recovering(listener_cls: type) -> type:
    """The listener class with tap recovery mixed in, or the class itself off macOS."""
    if not hasattr(listener_cls, "_create_event_tap"):
        return listener_cls  # a backend without a Quartz tap has nothing to recover
    if listener_cls not in _RECOVERING:
        _RECOVERING[listener_cls] = type(
            f"TapRecovering{listener_cls.__name__}", (TapRecovery, listener_cls), {})
    return _RECOVERING[listener_cls]


# ---- Fn (Globe) -------------------------------------------------------------------------------

# kVK_Function. pynput has no Key for it, so the chord token `<fn>` and the edges FnReader reports
# both use this bare virtual-key code. `canonical` leaves it as it is.
FN_VK = 63
FN = KeyCode.from_vk(FN_VK)
FN_TOKEN = "<fn>"

# Quartz values, spelled out so `fn_edge` stays a pure function testable without Quartz. A test
# checks them against Quartz itself.
KCG_EVENT_FLAGS_CHANGED = 12          # kCGEventFlagsChanged
KCG_EVENT_FLAG_MASK_SECONDARY_FN = 0x800000  # kCGEventFlagMaskSecondaryFn


def fn_edge(event_type, keycode, flags, was_down: bool = False) -> str | None:
    """The Fn edge in one raw Quartz event: "press", "release", or None.

    Only a flagsChanged event whose keycode is Fn's own counts. The SecondaryFn flag alone is not
    proof of Fn: macOS sets it on the key-down of every arrow and function key, Fn or no Fn, so
    reading the flag off any other event would see Fn presses that never happened.

    `was_down` is the tie-break. A flag-set Fn event while Fn is already down cannot be a
    second press, so it reads as a release: edges alternate, and a release whose flag came
    through stale must not leave the chord held forever."""
    if event_type != KCG_EVENT_FLAGS_CHANGED or keycode != FN_VK:
        return None
    if flags & KCG_EVENT_FLAG_MASK_SECONDARY_FN and not was_down:
        return "press"
    return "release"


_QUARTZ_FIELDS = None


def _fn_fields(event) -> tuple[int, int]:
    """(keycode, flags) of a Quartz event. Quartz exists only on macOS, so its names are
    imported on the first event and kept, not looked up again on every keystroke."""
    global _QUARTZ_FIELDS
    if _QUARTZ_FIELDS is None:
        from Quartz import CGEventGetFlags, CGEventGetIntegerValueField, kCGKeyboardEventKeycode

        _QUARTZ_FIELDS = (CGEventGetIntegerValueField, kCGKeyboardEventKeycode, CGEventGetFlags)
    get_field, keycode_field, get_flags = _QUARTZ_FIELDS
    return get_field(event, keycode_field), get_flags(event)


class FnReader:
    """Mixed in front of a pynput darwin listener so Fn arrives as a press and a release.

    pynput's keyboard `_handle_message` (pynput/keyboard/_darwin.py) treats keycode 63 as an
    unknown modifier: it tests the event flags against its own modifier table, finds nothing for
    it, and reports every Fn edge, down or up, as a release. This class answers flagsChanged for
    keycode 63 itself, by the SecondaryFn flag, and calls `on_press` or `on_release` with `FN`.
    Every other event falls through to pynput untouched."""

    _fn_down = False  # whether the last Fn edge reported was a press

    def _handle_message(self, proxy, event_type, event, refcon, *rest):
        if event_type == KCG_EVENT_FLAGS_CHANGED:
            try:
                keycode, flags = self._fn_fields(event)
            except Exception:  # noqa: BLE001 - an unreadable event is pynput's to handle, as before
                keycode = flags = None
            edge = None if keycode is None else fn_edge(event_type, keycode, flags,
                                                         self._fn_down)
            if edge is not None:
                self._flags = flags  # what pynput's own handler records in its finally
                self._fn_down = edge == "press"
                (self.on_press if edge == "press" else self.on_release)(FN, *rest)
                return None
        return super()._handle_message(proxy, event_type, event, refcon, *rest)

    @staticmethod
    def _fn_fields(event) -> tuple[int, int]:
        return _fn_fields(event)


_LISTENING: dict[type, type] = {}


def listening(listener_cls: type) -> type:
    """The keyboard listener class for auto and hold: tap recovery plus Fn, or the class itself
    off macOS."""
    if not hasattr(listener_cls, "_create_event_tap"):
        return listener_cls
    if listener_cls not in _LISTENING:
        _LISTENING[listener_cls] = type(
            f"FnReading{listener_cls.__name__}", (FnReader, TapRecovery, listener_cls), {})
    return _LISTENING[listener_cls]


def canonical(key):
    """Mirror pynput's Listener.canonical so a parsed chord key and a delivered key event compare
    AND hash equal. On macOS HotKey.parse("<space>") yields a bare KeyCode(vk=49) while a press
    delivers Key.space; they are == but KeyCode hashes by repr, so set membership fails unless
    both sides are reduced to the same form: letters to lower-case KeyCode.from_char, modifiers to
    their side-less Key, every other named key to KeyCode.from_vk."""
    if isinstance(key, KeyCode):
        return KeyCode.from_char(key.char.lower()) if key.char is not None else key
    key = _SIDE.get(key, key)
    if key in _MODIFIERS:
        return key
    if isinstance(key, Key) and getattr(key.value, "vk", None) is not None:
        return KeyCode.from_vk(key.value.vk)
    return key


def key_forms(key) -> frozenset:
    """Every chord key a delivered key stands for: its canonical form, plus its own virtual-key
    code when it is a named key.

    The second form is what lets one side of a modifier be a chord. HotKey.parse("<alt_r>")
    yields KeyCode(vk=61), while `canonical` folds a delivered Key.alt_r into Key.alt, so the two
    never met and `<alt_r>` could not fire. A right Option press now stands for both: `<alt>`
    and `<alt_r>`. A left Option press stands for `<alt>` and its own code, never `<alt_r>`."""
    forms = {canonical(key)}
    if isinstance(key, Key) and getattr(key.value, "vk", None) is not None:
        forms.add(KeyCode.from_vk(key.value.vk))
    return frozenset(forms)


_FN_TOKEN_RE = re.compile(re.escape(FN_TOKEN), re.IGNORECASE)


def parse_chord(chord: str) -> set:
    """One chord, such as "<ctrl>+<shift>+<space>" or "<fn>". `<fn>` is Fn's virtual-key code,
    which pynput's parser knows only as "<63>"."""
    return {canonical(k) for k in keyboard.HotKey.parse(_FN_TOKEN_RE.sub(f"<{FN_VK}>", chord))}


def split_chord(chord: str) -> list[str]:
    """The alternatives of a chord string. `|` separates them; a chord without one is itself."""
    parts = [part.strip() for part in chord.split("|")]
    if not all(parts):
        raise ValueError(f"empty alternative in {chord!r}")
    return parts


def parse_chords(chord: str) -> list[frozenset]:
    """Every alternative of `chord` as a set of chord keys; any one of them triggers."""
    return [frozenset(parse_chord(part)) for part in split_chord(chord)]


def chord_has_fn(chord: str) -> bool:
    return bool(_FN_TOKEN_RE.search(chord))


# One side of a modifier. pynput's HotKey (toggle mode) folds both sides into one, so in toggle
# mode `<alt_r>` would fire on left Option too, or, as parsed, never fire at all.
_ONE_SIDED_RE = re.compile(r"<(?:alt|ctrl|shift|cmd)_[lr]>|<alt_gr>", re.IGNORECASE)

TOGGLE_FIX = 'set hotkey.chord = "<ctrl>+<shift>+<space>"'


def chord_problem(chord: str, mode: str) -> str | None:
    """Why `chord` cannot work in `mode`, as one line for a startup refusal, or None."""
    try:
        parse_chords(chord)
    except ValueError as e:
        return f"hotkey.chord {chord!r} cannot be parsed ({e})"
    if mode != "toggle":
        return None
    if chord_has_fn(chord):
        return (f"hotkey.chord {chord!r} uses <fn>, which hotkey.mode toggle cannot see; "
                f"{TOGGLE_FIX}, or use mode auto or hold")
    one_sided = _ONE_SIDED_RE.search(chord)
    if one_sided:
        return (f"hotkey.chord {chord!r} uses {one_sided.group(0)}, one side of a modifier, and "
                f"hotkey.mode toggle cannot tell the sides apart; {TOGGLE_FIX}, or use mode "
                f"auto or hold")
    return None


_KEY_WORDS = {
    "fn": "Fn", "alt": "Option", "alt_l": "left Option", "alt_r": "right Option",
    "alt_gr": "right Option", "ctrl": "Ctrl", "ctrl_l": "left Ctrl", "ctrl_r": "right Ctrl",
    "shift": "Shift", "shift_l": "left Shift", "shift_r": "right Shift", "cmd": "Cmd",
    "cmd_l": "left Cmd", "cmd_r": "right Cmd", "space": "Space", "esc": "Esc", "enter": "Return",
    "tab": "Tab", "backspace": "Delete", "caps_lock": "Caps Lock",
}


def describe_chord(chord: str) -> str:
    """The chord in words for the ready line: "<fn>|<alt_r>" is "Fn or right Option"."""

    def word(token: str) -> str:
        if len(token) > 2 and token[0] == "<" and token[-1] == ">":
            name = token[1:-1].lower()
            return _KEY_WORDS.get(name, name.upper() if re.fullmatch(r"f\d+", name) else name)
        return token.upper()

    alternatives = ["+".join(word(t) for t in part.split("+")) for part in split_chord(chord)]
    if len(alternatives) == 1:
        return alternatives[0]
    return ", ".join(alternatives[:-1]) + " or " + alternatives[-1]


class HoldTracker:
    """Push-to-talk: start when a whole chord is down, stop when any key of it lifts.

    `chord_keys` is one chord (a set of keys) or several alternatives (a list of sets)."""

    def __init__(self, chord_keys, on_start: Callable[[], None], on_stop: Callable[[], None]) -> None:
        alternatives = [chord_keys] if isinstance(chord_keys, (set, frozenset)) else chord_keys
        self.chords = [frozenset(canonical(k) for k in keys) for keys in alternatives]
        self.on_start, self.on_stop = on_start, on_stop
        self._down: set = set()
        self._active: frozenset | None = None  # the alternative that is down, while it is

    def press(self, key) -> None:
        self._down |= key_forms(key)
        if self._active is None:
            for chord in self.chords:
                if chord <= self._down:
                    self._active = chord
                    self.on_start()
                    return

    def release(self, key) -> None:
        forms = key_forms(key)
        self._down -= forms
        if self._active is not None and forms & self._active:
            self._active = None
            self.on_stop()


def toggle_bindings(chord: str, session,
                    cancels: CancelWatch | None = None) -> dict[str, Callable[[], None]]:
    # `session` here is whatever the listener may call: `run_hotkey_loop` passes a
    # SessionDispatcher, never the Session itself, so these callbacks only enqueue.
    # Esc is bound to session.cancel, which is a no-op unless the session is RECORDING,
    # so Esc while idle or processing changes nothing. It still reaches the focused app;
    # pynput observes keys, it does not swallow them. Each `|` alternative is its own binding.
    #
    # With `cancels`, Esc is also counted on the listener thread and every toggle carries an Esc
    # check snapshotted at the press, as in the other modes: an Esc while the microphone is
    # still opening, or before its first block, ends that wait instead of queueing behind it.
    if cancels is None:
        bindings: dict[str, Callable[[], None]] = {
            part: session.toggle for part in split_chord(chord)}
        bindings["<esc>"] = session.cancel
        return bindings

    def toggle() -> None:
        session.toggle(abort_if=cancels.aborter())

    def cancel() -> None:
        cancels.request()
        session.cancel()

    bindings = {part: toggle for part in split_chord(chord)}
    bindings["<esc>"] = cancel
    return bindings


def hold_tracker(chord: str, session, post_release_ms: int = 0,
                 cancels: CancelWatch | None = None) -> HoldTracker:
    """Push-to-talk. A hold release is a release like the auto binding's, so it gets the same
    `audio.post_release_ms` buffer, and the same way out of it when Esc lands mid-buffer.

    With no buffer configured (the default) the stop is the plain call it always was."""
    on_start = session.start_recording
    if cancels is not None:
        def on_start() -> None:
            # Snapshotted on the listener thread, at the press: an Esc from here on ends the
            # wait for the first block, which would otherwise hold the cancel behind it.
            session.start_recording(abort_if=cancels.aborter())

    if not post_release_ms:
        return HoldTracker(parse_chords(chord), on_start=on_start, on_stop=session.stop_recording)

    def on_stop() -> None:
        session.stop_recording(post_release_ms=post_release_ms,
                               should_abort=cancels.aborter() if cancels is not None else None)

    return HoldTracker(parse_chords(chord), on_start=on_start, on_stop=on_stop)


def hold_on_press(tracker: HoldTracker, session, cancels: CancelWatch | None = None) -> Callable:
    """Hold mode needs Esc too: the ready line and docs/guide.md both promise it in every mode.

    Cancel runs before the tracker sees the key so a recording started by the chord is
    discarded, not stopped. session.cancel is a no-op unless the session is RECORDING, and
    Esc is not a chord key, so the tracker's own bookkeeping is unaffected either way.

    The counter is bumped here, on the listener thread, ahead of the queued cancel: a stop
    already sleeping out its post-release buffer is holding the dispatcher and would not see
    that cancel until it was too late."""
    esc = canonical(Key.esc)

    def on_press(key) -> None:
        if canonical(key) == esc:
            if cancels is not None:
                cancels.request()
            session.cancel()
        tracker.press(key)

    return on_press


def _listener_factory(**kw):
    return listening(keyboard.Listener)(**kw)


class AutoBinding:
    """pynput chord edges in, ActivationMachine effects out to the session. Mode `auto`.

    Which thread does what, because three of them meet here:

    * pynput's event tap thread runs `on_press` and `on_release`. They read the clock, keep the
      set of keys currently down, and hand a job to the dispatcher. Nothing else: work done
      inline there is work done inside the CGEventTap callback, and macOS disables a tap whose
      callback overruns. The timestamp is taken there, on the edge, so a slow queue cannot make
      a tap look like a hold.
    * the dispatcher's single worker thread runs every machine call and every session call, in
      the order the edges arrived. That serialisation is what makes the machine safe without a
      lock of its own: it is only ever touched from this one thread.
    * one daemon ticker exists only to ask the machine whether the release grace has run out.
      It submits `tick` to the dispatcher (it never calls the machine itself) and parks on an
      Event whenever no stop is pending.

    The session's own `on_idle` fires on the pipeline thread; the binding's handler for it does
    nothing but submit, so the machine learns that a recording ended without a gesture of ours
    (the cap, a dead mic) on the worker like every other edge.

    A press while the session is PROCESSING is dropped with a "busy" cue (`Session.busy_press`)
    and never reaches the machine, so nothing recorded later can come of it.

    The one thing that deliberately does not go through the queue is the fact of an Esc: a
    post-release buffer runs on the worker, so a cancel queued behind it would arrive after
    the dictation it was meant to stop. `CancelWatch` is bumped on the listener thread and
    polled by the buffer; the actual `session.cancel` is still the queued job.

    The combo guard. When the chord that went down is a single key (Fn, or right Option), it is
    also a modifier the user types with: Fn+arrow, Fn+Delete, Option+letter for an accented
    character. Any other key (Esc aside) pressed while that chord is held means the press was
    never a dictation. The listener thread only notices and queues; `_combo` decides on the
    dispatcher thread, against the machine as it is there, and discards a recording that is
    still a push (HELD, HOLDING, RELEASE_PENDING). A LOCKED recording is hands-free, so typing
    during it is left alone, as it always was.

    A combo is silent. The discard is `Session.discard`: no error cue, no history line. For a
    one-key chord the start cue also waits `combo_window_ms` while the recording itself runs
    from the press: a timer thread queues the cue decision on the dispatcher, which plays it
    only if neither a combo key nor Esc landed since the chord went down (both are counted on
    the listener thread) and that same recording is still running. Multi-key chords cue as
    before."""

    def __init__(self, session, dispatcher, machine: ActivationMachine,
                 clock: Callable[[], float] = time.monotonic, *, chord: str,
                 post_release_ms: int = 0, listener_factory: Callable | None = None,
                 tick_seconds: float | None = TICK_SECONDS, combo_window_ms: int = 0,
                 schedule: Callable[[float, Callable[[], None]], None] | None = None) -> None:
        self.session, self.dispatcher, self.machine = session, dispatcher, machine
        self.combo_window_ms = combo_window_ms
        # Runs a callback after some seconds, off the tap thread and off the dispatcher. Tests
        # pass their own so no timer thread is ever left behind.
        self._schedule = schedule or _timer
        self.clock = clock
        self.chords = parse_chords(chord)
        self.post_release_ms = post_release_ms
        self.tick_seconds = tick_seconds
        self._esc = canonical(Key.esc)
        self._cancels = CancelWatch()
        self._combos = CancelWatch()  # combo keys seen; the start cue checks it, see _press
        self._starts = 0  # how many recordings this binding has started; see session_idle
        self._down: set = set()
        self._active: frozenset | None = None  # the alternative that is down, while it is
        self._pending = threading.Event()  # a stop is waiting out the grace; the ticker's gate
        self._closed = threading.Event()
        self._ticker: threading.Thread | None = None
        # The session calls this back from the pipeline thread when a dictation is done, so the
        # machine never goes on believing in a recording that the cap or a dead mic ended.
        session.on_idle = self.session_idle
        self.listener = (listener_factory or _listener_factory)(
            on_press=self.on_press, on_release=self.on_release)
        self.listener.auto_binding = self  # so run_hotkey_loop can close the ticker again

    # ---- pynput's thread: read the clock, remember the edge, return -------------------------

    def on_press(self, key) -> None:
        forms = key_forms(key)
        if self._esc in forms:
            # Counted here and now, on this thread, because a post-release buffer running on
            # the dispatcher is holding the very thread the job below has to run on. Then
            # queued ahead of the chord bookkeeping, as in hold mode: a recording started by
            # the chord must be discarded rather than stopped. Esc is not a chord key, so the
            # set below is unaffected either way.
            self._cancels.request()
            self.dispatcher.submit(self._cancel)
        elif self._active is not None and len(self._active) == 1 and not forms & self._active:
            # Another key under a single-key chord: Fn+arrow, Option+letter. Counted here, so
            # a start still waiting for audio skips its cue; decided on the dispatcher, which
            # alone may read the machine.
            self._combos.request()
            self.dispatcher.submit(self._combo)
        self._down |= forms
        if self._active is None:
            for chord in self.chords:
                if chord <= self._down:
                    self._active = chord
                    t = self._now_ms()
                    # Snapshotted on the edge: a combo key or an Esc from here on silences
                    # this start. One-key chords only; a multi-key chord has no combo.
                    quiet = self._quiet_since_now() if len(chord) == 1 else None
                    # Any chord: an Esc from here on ends the wait for the first block.
                    abort = self._cancels.aborter()
                    self.dispatcher.submit(lambda: self._press(t, quiet, abort))
                    return

    def on_release(self, key) -> None:
        forms = key_forms(key)
        self._down -= forms
        if self._active is not None and forms & self._active:
            self._active = None
            t = self._now_ms()
            self.dispatcher.submit(lambda: self._release(t))

    def session_idle(self) -> None:
        """Called on the pipeline thread by `Session.on_idle`. Queues, never acts.

        Two guards, because the machine reads an idle session as proof that nothing is
        recording and that is only true of the session as it was when this fired. A press
        landing in the microseconds between the worker setting IDLE and this call would start
        a recording that the job, arriving later, would then declare over: the machine would
        drop out of HELD and the release would no longer stop anything. So the job refuses if
        a recording began after it was queued, and refuses again if the session is recording
        by the time it runs. The second test is the one that closes the window, because it is
        evaluated on the dispatcher thread, serialised against the press that opened it."""
        started = self._starts
        t = self._now_ms()

        def replay() -> None:
            if self._starts != started:
                return  # a recording began after this was queued; it is not the one that ended
            if getattr(self.session, "state", None) == RECORDING:
                return  # and one is running right now, whoever started it
            self._drive(self.machine.session_idle, t)

        self.dispatcher.submit(replay)

    def _now_ms(self) -> float:
        return self.clock() * 1000.0

    # ---- the dispatcher's thread: the machine and the session -------------------------------

    def _quiet_since_now(self) -> Callable[[], bool]:
        combo, esc = self._combos.aborter(), self._cancels.aborter()
        return lambda: combo() or esc()

    def _press(self, t_ms: float, quiet: Callable[[], bool] | None = None,
               abort: Callable[[], bool] | None = None) -> None:
        busy = getattr(self.session, "state", None) == PROCESSING
        if busy and self.machine.state == IDLE:
            # The last dictation is still being transcribed. Dropped, not remembered: the
            # machine stays IDLE, so this press's key-up is ignored and no hold or tap made now
            # can turn into a recording later. A double-press's second half stays silent.
            if self.machine.busy_press(t_ms):
                self.session.busy_press()
            return
        # PROCESSING with the machine not IDLE: the cap ended a recording the machine still
        # holds. press() resolves it (a LOCKED stop is a no-op on the session) without starting.
        self._drive(self.machine.press, t_ms, quiet, abort)

    def _release(self, t_ms: float) -> None:
        self._drive(self.machine.release, t_ms)

    def _cancel(self) -> None:
        self.session.cancel()
        self.machine.reset()  # the recording is gone: no pending stop, no pending press
        self._sync_ticker()

    def _combo(self) -> None:
        """Another key under a held single-key chord. Dispatcher thread only."""
        state = self.machine.state
        if state in (HELD, HOLDING, RELEASE_PENDING):
            # Still a push: the recording was never a dictation. Discarded quietly, not
            # cancelled: no error cue and no history line for a keyboard shortcut.
            self.session.discard()
            self.machine.reset()
            self._sync_ticker()
        # IDLE: the press was the stop of a locked recording, or already cancelled. LOCKED:
        # hands-free, and typing during it is the user's own business.

    def _drive(self, call: Callable[[float], Effect], t_ms: float,
               quiet: Callable[[], bool] | None = None,
               abort: Callable[[], bool] | None = None) -> None:
        # Snapshotted before the transition, not after it: an Esc landing in between is an Esc
        # meant for the recording this call is about to end, and the buffer has to see it.
        aborter = self._cancels.aborter()
        before = self.machine.state
        effect = call(t_ms)
        # Before the session call, not after it: a buffered stop can sit here for
        # `audio.post_release_ms` and until the last sound is in (`LAST_SOUND_WAIT_S`), and a
        # ticker still armed would spend that time queueing ticks behind it for a machine that
        # has already left RELEASE_PENDING.
        self._sync_ticker()
        if effect is Effect.START:
            self._starts += 1  # dispatcher thread only; read by session_idle on another
            if quiet is not None and self.combo_window_ms:
                # One-key chord: record now, cue later, once a combo has had its chance.
                self.session.start_recording(quiet_if=quiet, defer_cue=True, abort_if=abort)
                started = self._starts
                self._schedule(self.combo_window_ms / 1000.0,
                               lambda: self.dispatcher.submit(lambda: self._cue(started, quiet)))
            else:
                self.session.start_recording(quiet_if=quiet, abort_if=abort)
        elif effect is Effect.STOP:
            # Out of RELEASE_PENDING the stop is a push-to-talk release, which users perform a
            # little early, so it gets the configured buffer, and an Esc landing inside that
            # buffer has to be able to reach past this thread. Out of LOCKED it is a deliberate
            # tap on the chord and means now, with the sound that is on its way.
            if before == RELEASE_PENDING and self.post_release_ms:
                self.session.stop_recording(post_release_ms=self.post_release_ms,
                                            should_abort=aborter)
            else:
                self.session.stop_recording(post_release_ms=0)

    def _cue(self, started: int, quiet: Callable[[], bool]) -> None:
        """The deferred start cue. Dispatcher thread only.

        A combo key or Esc silences it only while the gesture is still a push, which is when
        they discard (or are about to). A combo key under the held second press of a
        double-press lands in LOCKED, discards nothing, and the locked recording still gets
        its cue. A discard that already ran shows up as a session that is not RECORDING."""
        if self._closed.is_set():
            return  # shutting down: announce nothing
        if self._starts != started:
            return  # a later recording has begun; this cue belonged to one that is over
        push = self.machine.state in (HELD, HOLDING, RELEASE_PENDING)
        self.session.start_cue(quiet_if=quiet if push else None)

    def _sync_ticker(self) -> None:
        """Run the ticker exactly while a stop is pending. Dispatcher thread only, so no lock."""
        if self.machine.state == RELEASE_PENDING:
            self._start_ticker()
            self._pending.set()
        else:
            self._pending.clear()

    # ---- the ticker --------------------------------------------------------------------------

    def tick(self) -> None:
        """One tick, queued like any other edge, and timestamped here rather than on the way out.

        The ticker's own body, and the tests' hook. Reading the clock at execution time would
        let a queue that is busy stretch the release grace by however long the queue is."""
        t = self._now_ms()
        self.dispatcher.submit(lambda: self._drive(self.machine.tick, t))

    def _start_ticker(self) -> None:
        if self.tick_seconds is None:
            return  # no thread: the caller ticks (tests do, against a synthetic clock)
        if self._ticker is None and not self._closed.is_set():
            self._ticker = threading.Thread(target=self._tick_loop, name="sayso-hotkey-tick",
                                            daemon=True)
            self._ticker.start()

    def _tick_loop(self) -> None:
        while not self._closed.is_set():
            # A timeout rather than a bare wait: close() also sets `_pending` to wake this, but
            # a ticker that can only be woken by the thing it is waiting for is one lost set()
            # away from never exiting.
            if not self._pending.wait(CLOSE_POLL_SECONDS):
                continue
            if self._closed.wait(self.tick_seconds):
                return
            if self._pending.is_set():
                self.tick()

    def close(self) -> None:
        """Stop ticking. The thread is a daemon anyway; this is for a clean `run` exit."""
        self._closed.set()
        self._pending.set()  # wake the ticker so it can see that it is over

    # ---- the recording bar: the same gestures, from a click ---------------------------------
    #
    # Called on the main thread by the bar. Each one only queues, like a key edge, so the click
    # never waits for the microphone and the machine always knows what is recording.

    def bar_start(self) -> None:
        """A click on the resting bar: hands-free mode, exactly as a tap on the chord. The Esc
        check is snapshotted here, at the click, as a key press snapshots it on the listener
        thread: an Esc or the cancel button from now on ends the wait for the first block
        instead of queueing behind it."""
        t = self._now_ms()
        abort = self._cancels.aborter()

        def job() -> None:
            if getattr(self.session, "state", None) in (RECORDING, PROCESSING):
                return  # the chord got there first, or a dictation is still being written
            if self.machine.state != IDLE:
                return
            # Hands-free from the click: the start below can wait seconds for a waking
            # microphone, and the machine only reaches LOCKED with the release after it.
            self._bar_starting = True
            try:
                self._drive(self.machine.press, t, None, abort)
                self._drive(self.machine.release, t)  # inside the threshold: a tap, so LOCKED
            finally:
                self._bar_starting = False

        self.dispatcher.submit(job)

    def bar_finish(self) -> None:
        """Done: stop now and transcribe, as the second tap of hands-free mode does."""
        def job() -> None:
            if getattr(self.session, "state", None) != RECORDING:
                return
            self.machine.reset()  # the click ended it; no gesture may go on believing otherwise
            self._sync_ticker()
            self.session.stop_recording(post_release_ms=0)

        self.dispatcher.submit(job)

    def bar_cancel(self) -> None:
        """The bar's cancel button: the same path as Esc, counted now and acted on in order."""
        self._cancels.request()
        self.dispatcher.submit(self._cancel)

    # True while a click's start is still under way (see bar_start). Dispatcher thread writes it.
    _bar_starting = False

    def bar_hands_free(self) -> bool:
        """Whether the recording is in hands-free mode (a tap locked it, or a click is starting
        it). Plain reads."""
        from .activation import LOCKED

        return self._bar_starting or self.machine.state == LOCKED


class HotkeyRemote:
    """What the recording bar may ask of the hotkey layer: start hands-free mode, finish, cancel,
    and whether the recording is hands-free. `run_hotkey_loop` hangs one on the session as
    `hotkey_remote` while the listener runs.

    Every call goes through the dispatcher, like a key, so the main thread never waits for the
    microphone. In mode auto the binding's own gesture machine takes the calls, so a click and a
    tap on the chord can never disagree about what is recording. Modes toggle and hold have no
    machine: a recording started from the bar is hands-free there too, and ends with Done, Esc
    or the shortcut.

    Hold mode: whether the recording came from the bar belongs to that one recording. Every
    start is counted on the dispatcher thread (the chord's through `tracker`, the bar's in its
    own job), and the recording is hands-free only while the bar's start is the latest one. So
    however a bar recording ends (Done, the cancel button, Esc, the shortcut, the length cap, a
    silent microphone), the next push to talk is a push to talk. `cancels` is the hold
    listener's Esc counter (toggle has one too): the cancel button bumps it, so it ends a
    post-release buffer exactly as Esc does, and a start from the bar carries a check on it, so
    the cancel button or Esc ends the wait for the first block."""

    def __init__(self, mode: str, session, dispatcher, binding: "AutoBinding | None" = None, *,
                 cancels: CancelWatch | None = None, tracker: HoldTracker | None = None) -> None:
        self.mode, self.session, self.dispatcher, self.binding = mode, session, dispatcher, binding
        self.cancels = cancels
        self._starts = 0          # dispatcher thread only: every start, chord or bar
        self._bar_start = -1      # the value of _starts when the bar last started a recording
        if tracker is not None:
            chord_start = tracker.on_start

            def on_start() -> None:
                # Listener thread: queued ahead of the chord's own start, so it lands first.
                self.dispatcher.submit(self._count_start)
                chord_start()

            tracker.on_start = on_start

    def _count_start(self) -> None:
        self._starts += 1

    def start_hands_free(self) -> None:
        if self.binding is not None:
            self.binding.bar_start()
            return

        # Snapshotted at the click, as the keys snapshot theirs at the press.
        abort = self.cancels.aborter() if self.cancels is not None else None

        def job() -> None:
            if getattr(self.session, "state", None) in (RECORDING, PROCESSING):
                return
            self._count_start()
            # Hands-free from the click, not from the first block: the start below can wait
            # seconds for a waking microphone, with the session already RECORDING.
            self._bar_start = self._starts
            if abort is None:
                self.session.start_recording()
            else:
                self.session.start_recording(abort_if=abort)
            if getattr(self.session, "state", None) != RECORDING:
                self._bar_start = -1

        self.dispatcher.submit(job)

    def finish(self) -> None:
        if self.binding is not None:
            self.binding.bar_finish()
            return

        def job() -> None:
            self._bar_start = -1
            if getattr(self.session, "state", None) == RECORDING:
                self.session.stop_recording()

        self.dispatcher.submit(job)

    def cancel(self) -> None:
        if self.binding is not None:
            self.binding.bar_cancel()
            return
        if self.cancels is not None:
            self.cancels.request()   # now, as Esc does: a stop waiting out its buffer gives up

        def forget() -> None:
            self._bar_start = -1

        self.dispatcher.submit(forget)
        self.dispatcher.cancel()

    def hands_free(self) -> bool:
        """Read on the main thread, often: plain attribute reads, no lock, no queue, no writes."""
        if getattr(self.session, "state", None) != RECORDING:
            return False
        if self.binding is not None:
            return self.binding.bar_hands_free()
        return self.mode == "toggle" or self._bar_start == self._starts


def _publish_remote(session, remote: HotkeyRemote | None) -> None:
    try:
        session.hotkey_remote = remote
    except Exception:  # noqa: BLE001 - a session that takes no attributes simply has no bar
        pass


def _timer(seconds: float, fn: Callable[[], None]) -> None:
    timer = threading.Timer(seconds, fn)
    timer.daemon = True
    timer.start()


def auto_binding(chord: str, session, dispatcher, cfg: Config | None = None, **kw) -> AutoBinding:
    """The `auto` mode binding, with its machine built from the config's two timings."""
    cfg = cfg or Config()
    machine = ActivationMachine(threshold_ms=cfg.hotkey.hold_threshold_ms,
                                grace_ms=cfg.hotkey.release_grace_ms,
                                double_tap_ms=cfg.hotkey.double_tap_ms)
    return AutoBinding(session, dispatcher, machine, chord=chord,
                       post_release_ms=cfg.audio.post_release_ms,
                       combo_window_ms=cfg.hotkey.combo_window_ms, **kw)


def build_listener(chord: str, mode: str, dispatcher, session=None, cfg: Config | None = None):
    """The listener for a mode, not yet started, wired to the dispatcher rather than the session.

    `auto` also needs the session itself: the binding reads its state to decide whether a
    press can be applied now or must be dropped as busy, and it hangs its idle callback on it.
    Every call it makes still happens on the dispatcher's thread.

    `toggle` runs on pynput's GlobalHotKeys, which never sees Fn, so a chord with `<fn>` is
    refused there rather than left to never fire. `cmd_run` refuses it at start-up first."""
    pynput_layout.install()
    if mode == "toggle":
        problem = chord_problem(chord, mode)
        if problem:
            raise ValueError(problem)
        cancels = CancelWatch()
        listener = recovering(keyboard.GlobalHotKeys)(toggle_bindings(chord, dispatcher, cancels))
        listener.cancels = cancels   # for the recording bar
        return listener
    if mode == "hold":
        cfg = cfg or Config()
        cancels = CancelWatch()
        tracker = hold_tracker(chord, dispatcher, cfg.audio.post_release_ms, cancels)
        listener = listening(keyboard.Listener)(
            on_press=hold_on_press(tracker, dispatcher, cancels), on_release=tracker.release)
        listener.cancels, listener.hold_tracker = cancels, tracker   # for the recording bar
        return listener
    if session is None:
        raise ValueError("auto mode needs the session, not only the dispatcher")
    return auto_binding(chord, session, dispatcher, cfg).listener


def run_hotkey_loop(chord: str, mode: str, session) -> None:
    """Blocks until the listener ends. `session` provides toggle, cancel, start_recording, stop_recording.

    The session is reached through a SessionDispatcher, so every callback returns to pynput at
    once: work done inline here is work done inside the CGEventTap callback, and macOS disables
    a tap whose callback overruns.

    `auto` mode also reads the session's own `cfg` for its two gesture timings and the
    post-release buffer, and closes the binding's ticker on the way out.

    Raises HotkeyPermissionError when the listener never armed, so a missing grant is never
    reported as a clean run, and ChosenAppsOnlyError when Sayso could not paste."""
    if mode not in HOTKEY_MODES:  # checked first: no listener is opened for a bad mode
        raise ValueError(f"unknown hotkey mode: {mode}")
    dispatcher = SessionDispatcher(session)
    listener = None
    try:
        listener = build_listener(chord, mode, dispatcher, session=session,
                                  cfg=getattr(session, "cfg", None))
        _publish_remote(session, HotkeyRemote(
            mode, session, dispatcher, getattr(listener, "auto_binding", None),
            cancels=getattr(listener, "cancels", None),
            tracker=getattr(listener, "hold_tracker", None)))
        _listen(listener)
    finally:
        _publish_remote(session, None)
        binding = getattr(listener, "auto_binding", None)
        if binding is not None:
            binding.close()
        dispatcher.close()
