"""Use Original: the words as they were said, before clean-up, in place of the text Sayso just
pasted, but only when Sayso can see that its paste is still exactly where it put it.

The menu bar app keeps its last paste in memory, never on disk: the pasted text and the words
before clean-up (together they say which dictation it was), when, where the paste ended, and
which field of which app had the keyboard focus. Where the paste ended comes from the paste
itself: the injector's focus question reads the focused element's selected range right before
Command-V anyway, and the paste ends where that range started (`start`) plus the paste's length.
With no start (the focus question is off or could not tell), nothing is looked at and the
original is only copied. The field is looked at once the paste has settled, `SETTLE_S` later on
a timer, so the dictation never waits for it (or at the request, when that comes first). Its
insertion point must be exactly where the paste ended, or the paste is only ever copied: a click
in that moment cannot pass for the paste. When asked, Use Original looks at the field that has
the focus now, through Accessibility, and replaces the paste in place only when all of this
holds:

- the paste was at most `WINDOW_S` seconds ago, on a clock that keeps counting while the Mac
  sleeps;
- the app in front is not a terminal (`TERMINAL_APPS`): a terminal pastes at its own prompt
  whatever is selected, so a paste there could not replace anything;
- it is the same app and the same field as the paste;
- the insertion point is a plain caret (nothing is selected), exactly where the paste ended:
  the same words earlier in the field, with the caret moved just after them, are not the paste;
- the text just before the caret is exactly the pasted text (compared after NFC).

Then Sayso selects exactly that text, by setting the field's selected range through
Accessibility and reading it back, looks once more, right before Command-V, that the same field
still has the focus with exactly that text selected, and pastes the original over it through the
injector: the same clipboard path, and the same clipboard rules (password managers, remote
desktops), as a dictation. It never sends Delete or Backspace and never works out a length from
keystrokes.

Anything less certain changes nothing in the app (a selection made for nothing goes back to the
caret): the original goes on the clipboard, as the injector writes a dictation that found no text
field, with no Command-V, and the app says so with the words a dictation uses then: "Copied.
Press Command-V to paste."

A swap changes what is in the field, never which dictation the last paste was: its text and
original are kept as they were, so deleting that dictation in History still drops it, and Paste
Last Transcript still finds its original. A swap under way when the last paste is dropped stops
at its next check, with no Command-V and no copy; only a drop that lands while the injector is
writing the clipboard leaves the original there, as a dictation that found no text field leaves
its text.

With its words goes whether the microphone was interrupted in their dictation, so what the app
says after Use Original is of the words that went back: the answer (`Used`) carries it, and no
paste or record that lands in between can part the two.

Looking at the field reads no text: which element has the focus, its app, its role and subrole
(to leave a password field alone), and where its insertion point is (a number), not even that
for a password field, whose paste is then forgotten where it ended too. The field's text is read
only here, only when the person asks for the original, only when the insertion point is where
the paste ended, and only as much of it as was pasted: the characters just before the caret,
never the rest of the field. It is compared in memory and dropped. Nothing of any text is
logged.

A dictation that wrote its Hindi words in Roman script keeps its words before clean-up in that
script too (Session.roman_original): they are compared with the paste, and put back, that way.

The hot key that asks for this lives in the app (app/global_shortcut.py); `parse_shortcut`,
`shortcut_issue` and `describe_shortcut` here read, check and word its setting,
`hotkey.use_original`."""
from __future__ import annotations

import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Callable, Protocol

from . import status
from .textnorm import number_dashes

# How long after a paste Sayso may still replace it in place. Past this the original is only
# copied: the paste may be right where Sayso left it, but the person has moved on. Counted on
# `clock_with_sleep`, so time asleep counts too.
WINDOW_S = 60.0

# How long after a paste Sayso looks at which field has the focus. An app handles Command-V on its
# main thread, which is also where it answers Accessibility, and a busy one can take a few hundred
# milliseconds to get to it; by this time it has, and the person has rarely moved on yet. Nothing
# waits for it: the dictation is over before it runs.
SETTLE_S = 0.5

# Terminals. In these Command-V types at the shell's prompt whatever is selected, so the original
# could not replace the paste: with one of these in front Use Original only copies. Each entry is
# a lower-case bundle id prefix, matched as inject.REMOTE_APPS is. A starting set; add to it here.
TERMINAL_APPS = (
    "com.apple.terminal",                    # Terminal
    "com.googlecode.iterm2",                 # iTerm2
    "dev.warp",                              # Warp
    "com.mitchellh.ghostty",                 # Ghostty
    "net.kovidgoyal.kitty",                  # kitty
    "org.alacritty",                         # Alacritty
    "com.github.wez.wezterm",                # WezTerm
    "co.zeit.hyper",                         # Hyper
    "org.tabby",                             # Tabby
    "com.raphaelamorim.rio",                 # Rio
    "dev.commandline.waveterm",              # Wave
)

# What `UseOriginal.use` did. `Session.use_original` adds its own "busy" and "closing".
SWAPPED = "swapped"            # the original replaced the paste, in place
COPIED = "copied"              # the original is on the clipboard; nothing in the app changed
NO_ORIGINAL = "no_original"    # nothing to use: no paste yet, or none with its original kept
SAME = "same"                  # the original is already there: clean-up changed nothing, or used
FAILED = "failed"              # the clipboard could not be written; nothing changed

# Why a paste was not replaced in place, kept in `UseOriginal.last_reason` for the tests. Never
# shown, never logged.
(OLD, NO_FIELD, NO_CARET, TERMINAL, UNREADABLE, ELSEWHERE, MOVED, CHANGED, NOT_SELECTED, LOST,
 NOT_PASTED, ASKED, FORGOTTEN) = (
    "old", "no_field", "no_caret", "terminal", "unreadable", "elsewhere", "moved", "changed",
    "not_selected", "lost", "not_pasted", "copy_asked", "forgotten")


@dataclass(eq=False)
class LastPaste:
    """One paste, as Use Original keeps it. `text` and `original` name the dictation and, with
    `interrupted`, are never rewritten: a swap only sets `used`. `target`, `caret` and `looked`
    are set once, when the field is looked at; `end` is dropped then unless the insertion point
    was there. Changed only under the UseOriginal's lock."""
    text: str                       # what was pasted
    original: str                   # the words before clean-up, or "" when none is known
    at: float                       # when, on the UseOriginal clock
    in_field: bool = True           # False: it went to the clipboard only; no paste to replace
    end: int | None = None          # where the paste ended (UTF-16 units), or None: not known
    target: object | None = None    # the field `field.capture()` named, or None
    caret: int | None = None        # its insertion point then, kept only when it was at `end`
    looked: bool = False            # the field has been looked at (`target` may still be None)
    used: bool = False              # the original replaced this paste in place
    mark: int | None = None         # `History.mark` when it was dictated
    interrupted: bool = False       # the microphone was interrupted in its dictation


@dataclass(frozen=True)
class FieldView:
    """What Accessibility says about the focused field now, for one Use Original."""
    same_field: bool       # the focused element is the one the paste went to (app and field)
    caret: int | None      # the insertion point in UTF-16 units; None when text is selected
    before: str | None     # the text just before the caret, as long as the paste, or None


@dataclass(frozen=True)
class Used:
    """What `UseOriginal.use` (and `Session.use_original`) did. `words` counts the original's
    words when it went in, so the recording bar can say how many; never the text. `interrupted`:
    the last paste's words went in or on the clipboard, and the microphone was interrupted in
    their dictation (status.interrupted). False for any other outcome, and for a History row's
    words that are not the last paste: only the row knows that of them."""
    outcome: str
    words: int = 0
    interrupted: bool = False


class Field(Protocol):
    """Accessibility on the focused field. `axfield.AXField` is the real one. `caret` says where
    the insertion point of a field `capture` named is (None for a selection or no answer);
    `look` reads the text before the insertion point only when it is at `caret`."""

    def capture(self) -> object | None: ...
    def caret(self, target: object) -> int | None: ...
    def look(self, target: object, length: int, caret: int) -> FieldView | None: ...
    def select(self, target: object, start: int, length: int) -> bool: ...
    def still_selected(self, target: object, start: int, length: int) -> bool: ...
    def place_caret(self, target: object, offset: int) -> None: ...


def clock_with_sleep() -> float:
    """Seconds on a clock that keeps counting while the Mac sleeps. On macOS `time.monotonic` is
    mach_absolute_time, which stops during sleep, so a lid closed a moment after a dictation would
    hold its minute open for hours; CLOCK_MONOTONIC there counts sleep. `time.monotonic` where
    there is no such clock."""
    try:
        return time.clock_gettime(time.CLOCK_MONOTONIC)
    except (AttributeError, OSError):
        return time.monotonic()


def _later(seconds: float, fn: Callable[[], None]) -> object:
    timer = threading.Timer(seconds, fn)
    timer.daemon = True
    timer.start()
    return timer


def utf16_len(text: str) -> int:
    """How long `text` is in UTF-16 code units, the way Accessibility counts text ranges."""
    return len(text.encode("utf-16-le")) // 2


def same_text(text: str, other: str) -> bool:
    """Whether the two are one text for History, which shows it without the spaces around it."""
    return _nfc(text).strip() == _nfc(other).strip()


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def has_original(text: str | None, original: str | None) -> bool:
    """Whether `original` is something to use: not blank, and not the pasted text itself."""
    if not isinstance(text, str) or not isinstance(original, str):
        return False
    words = _nfc(original).strip()
    return bool(words) and words != _nfc(text).strip()


def same_words(text: str | None, original: str | None) -> bool:
    """Whether `original` has the words of `text`, the pasted text, in the same order, whatever
    their capitals, the sentence marks, quotes and brackets at either end of a word (the end
    mark, a danda or a full stop, a comma, a quote) and extra spaces, the one clean-up puts
    after a comma, a danda or a question mark included. One mark does count, a question mark
    after a word: a new one, or one that is gone, says something else. A space missing after a
    full stop still counts, since "p.m." and "example.com" are one word each. A number is a word:
    its point, minus and percent sign, and a sign such as ₹ or #, are part of it. So is a full
    stop right before a word (.env, .Md). The recording bar offers Use Original only when these
    differ (app/state.py); the shortcut and History use any original that `has_original` finds."""
    if not isinstance(text, str) or not isinstance(original, str):
        return False
    return _words(text) == _words(original)


# What a sentence puts around a word. Never a minus (- or an en dash), %, #, @, & or *: those
# belong to a number or a name.
_AROUND = frozenset(".,;:!?\u2026\u0964\u0965\u0970\u2014\"'\u201c\u201d\u2018\u2019()[]{}")
# Marks that part two words with no space between them, as clean-up writes them with one: never a
# comma in a number, and never a full stop, which stays inside "p.m." and "example.com".
_PARTS = re.compile(r"[;?!\u2026\u0964\u0965\u2014]|,(?!\d)")


def _words(text: str) -> list[str]:
    """`text` after NFC, with a long dash beside a number as the hyphen it is pasted as
    (`number_dashes`), cut at spaces and at the marks that part two words, each piece without
    the sentence marks, quotes and brackets at its ends and in lower case. A full stop right
    before a letter or a digit stays (.5, .env, .Md). It may be a slip (" .Then"), but nothing
    in the text tells the two apart. The last point of an ellipsis stays only before a digit
    (...5 may be .5). A piece of such marks only is no word. "?" stands in the list where
    question marks follow a word, one or more, alone or among other marks."""
    words = []
    for token in _PARTS.sub(r"\g<0> ", number_dashes(_nfc(text))).split():
        i, j = 0, len(token)
        while i < j and token[i] in _AROUND:
            after = token[i + 1:i + 2]
            if token[i] == "." and after.isalnum() and (after.isdigit() or token[i - 1:i] != "."):
                break
            i += 1
        while j > i and token[j - 1] in _AROUND:
            j -= 1
        if i < j:
            words.append(token[i:j].casefold())
        marks = token[j:] if i < j else token
        if "?" in marks and words and words[-1] != "?":
            words.append("?")
    return words


def is_terminal_app(bundle_id: str | None) -> bool:
    """True when `bundle_id` is one of `TERMINAL_APPS` or sits under one. Case does not matter."""
    if not bundle_id:
        return False
    bid = str(bundle_id).lower()
    return any(bid == p or bid.startswith(p + ".") for p in TERMINAL_APPS)


def check(last: LastPaste, view: FieldView | None) -> str:
    """Why the paste cannot be replaced in place, judged from what Accessibility says about the
    focused field now, or "" when it can. Pure; the caller has checked the time already."""
    if view is None:
        return UNREADABLE
    if not view.same_field:
        return ELSEWHERE
    if view.caret is None or view.caret != last.caret:
        return MOVED   # a selection, or the insertion point is not where the paste ended
    if view.before is None or view.caret < utf16_len(last.text):
        return CHANGED
    if _nfc(view.before) != _nfc(last.text):
        return CHANGED
    return ""


class UseOriginal:
    """The last paste, and the one thing to do with it. The session calls `remember` and `use`
    under its paste lock, so those two never overlap. The look at the field (on a timer),
    `forget` and `can_try` (from the Sayso window) come from other threads: what they share is
    read and changed under `_lock`, and one look at the field runs at a time."""

    def __init__(self, field: Field | None = None, *,
                 clock: Callable[[], float] = clock_with_sleep, window_s: float = WINDOW_S,
                 front_app: Callable[[], str | None] | None = None,
                 later: Callable[[float, Callable[[], None]], object] | None = None,
                 mark: Callable[[], int | None] = lambda: None) -> None:
        self.field = field
        self.window_s = window_s
        self._clock = clock
        self._front_app = front_app   # the front app's bundle id; None: never asked
        self._later = later or _later
        self._mark = mark   # `History.mark`: it moves when the history is wiped
        self._lock = threading.Lock()
        self._looking = threading.Lock()
        self._last: LastPaste | None = None
        self.last_reason = ""   # why the last `use` copied instead; for the tests

    # ---- after a paste ------------------------------------------------------------------------

    def remember(self, text: str, original: str | None, *, in_field: bool,
                 start: int | None = None, interrupted: bool = False) -> None:
        """Right after Sayso pasted `text`, under the session's paste lock. Asks nothing and
        takes no time: which field the paste went to, and where its insertion point is, are
        looked at `SETTLE_S` later, on a timer, and only when there is an original to use and
        `start`, where the selection began right before the paste, is known: the paste ends that
        far plus its length. `in_field` False: it went to the clipboard only (no text field had
        the focus, or macOS did not let Sayso paste), so there is no paste to replace, only an
        original to copy. `interrupted`: the microphone was interrupted in the dictation of
        these words; it goes with them, and `use` says it of them."""
        last = LastPaste(text, original.strip() if isinstance(original, str) else "",
                         self._clock(), in_field=in_field, mark=self._mark(),
                         interrupted=bool(interrupted))
        if (in_field and self.field is not None and has_original(last.text, last.original)
                and isinstance(start, int) and start >= 0):
            last.end = start + utf16_len(last.text)
        with self._lock:
            self._last = last
        if last.end is not None:
            try:
                self._later(SETTLE_S, lambda: self._look_at_field(last))
            except Exception:  # noqa: BLE001 - no timer: a request looks at the field itself
                pass

    def recorded(self, text: str, mark: int | None) -> None:
        """The dictation with this `text` has its history line now. That may have made the file, and
        so moved the mark that its paste was kept with."""
        with self._lock:
            if self._last is not None and same_text(self._last.text, text):
                self._last.mark = mark

    def _forget_wiped(self) -> None:
        """Drop a paste from before the last wipe of the history. `sayso wipe` runs in another
        process and cannot call `forget`, so every question about the paste starts here."""
        mark = self._mark()
        with self._lock:
            if self._last is not None and self._last.mark != mark:
                self._last = None

    def original_of(self, text: str) -> str | None:
        """The original kept for `text` when it is the last paste's text, else None. A swap does
        not change this: the last paste is still that dictation."""
        kept = self.kept_for(text)
        return kept[0] if kept is not None else None

    def kept_for(self, text: str) -> tuple[str, bool] | None:
        """The original kept for `text` and whether the microphone was interrupted in its
        dictation, read together, when `text` is the last paste's text; else None."""
        self._forget_wiped()
        with self._lock:
            last = self._last
        if last is not None and same_text(last.text, text):
            return last.original, last.interrupted
        return None

    def forget(self, text: str | None = None) -> None:
        """Drop the last paste: with no argument always (Delete All History), else whenever its
        text is `text` (a History row with those words was deleted), swapped or not. The
        original it was kept with does not count: a paste can hold none, or another dictation's
        with the same words, while the row has its own. So a row of another dictation with the
        same words drops it too, which errs on the side of forgetting."""
        with self._lock:
            last = self._last
            if text is None or (last is not None and same_text(last.text, text)):
                self._last = None

    def can_try(self, text: str, original: str) -> bool:
        """Whether a History row's dictation is the last paste, not yet replaced and recent
        enough to replace in place, so the window steps back first. Only what Sayso holds in
        memory is read, and the mark of the history."""
        self._forget_wiped()
        with self._lock:
            last = self._last
            # No `end`: where the paste ended is not known, or the field was named with the
            # insertion point elsewhere. Either way it is only copied, so History copies at once.
            if (last is None or self.field is None or last.used or not last.in_field
                    or last.end is None):
                return False
            return self._is(last, text, original) and self._clock() - last.at <= self.window_s

    def already_in_place(self, text: str, original: str) -> bool:
        """Whether a History row's dictation is the last paste and its original already replaced
        it."""
        self._forget_wiped()
        with self._lock:
            last = self._last
            return last is not None and last.used and self._is(last, text, original)

    # ---- on the person's request --------------------------------------------------------------

    def use(self, injector, text: str | None = None, original: str | None = None, *,
            in_place: bool = True) -> Used:
        """Put the original in place of the last paste when that is certain to be safe, else on
        the clipboard. `text` and `original` name a History row's dictation: unless it is the
        last paste, its original is only copied. `in_place` False copies whatever the case."""
        self._forget_wiped()
        with self._lock:
            last = self._last
            used = last is not None and last.used
        if text is not None:
            original = original or ""
            if not has_original(text, original):
                return Used(SAME if original.strip() else NO_ORIGINAL)
            if last is None or not self._is(last, text, original):
                return self._copy(injector, original, reason=ASKED)
        if last is None or not last.original.strip():
            return Used(NO_ORIGINAL)
        if used or not has_original(last.text, last.original):
            return Used(SAME)
        reason, view = self._why_not(last) if in_place else (ASKED, None)
        if not reason:
            reason = self._replace(injector, last, view)
            if not reason:
                with self._lock:
                    last.used = True   # a second request finds the original already in place
                self.last_reason = ""
                return Used(SWAPPED, len(last.original.split()), last.interrupted)
        with self._lock:
            dropped = self._last is not last
        if dropped:
            # Its History row, or all of History, was deleted while this ran: nothing to copy.
            self.last_reason = FORGOTTEN
            return Used(NO_ORIGINAL)
        return self._copy(injector, last.original, reason=reason, interrupted=last.interrupted)

    # ---- the steps ----------------------------------------------------------------------------

    @staticmethod
    def _is(last: LastPaste, text: str, original: str) -> bool:
        return (_nfc(last.text).strip() == _nfc(text).strip()
                and _nfc(last.original).strip() == _nfc(original).strip())

    def _look_at_field(self, last: LastPaste) -> None:
        """Name the field the paste went to, and where its insertion point is, once per paste:
        from the timer, or from a request that comes first. A request waits for a look already
        under way. Never for a paste that is no longer the last one."""
        with self._looking:
            with self._lock:
                if self._last is not last or last.looked:
                    return
            target, caret = self._capture()
            with self._lock:
                if caret is None or caret != last.end:
                    caret = last.end = None   # not where the paste ended: it is only copied
                last.target, last.caret, last.looked = target, caret, True

    def _capture(self) -> tuple[object | None, int | None]:
        """The field that has the focus, and where its insertion point is; None for either one
        that cannot be told. With no insertion point the paste is only ever copied."""
        if self.field is None:
            return None, None
        try:
            target = self.field.capture()
        except Exception:  # noqa: BLE001 - no field named means no swap, only a copy
            return None, None
        if target is None:
            return None, None
        try:
            caret = self.field.caret(target)
        except Exception:  # noqa: BLE001 - no insertion point means no swap, only a copy
            caret = None
        return target, (caret if isinstance(caret, int) and caret >= 0 else None)

    def _terminal_in_front(self) -> bool:
        if self._front_app is None:
            return False
        try:
            return is_terminal_app(self._front_app())
        except Exception:  # noqa: BLE001 - unknown: the Accessibility checks still decide
            return False

    def _why_not(self, last: LastPaste) -> tuple[str, FieldView | None]:
        """Checked in this order so the field is read only when everything else allows it."""
        if self._clock() - last.at > self.window_s:
            return OLD, None
        if not last.in_field or self.field is None:
            return NO_FIELD, None
        if self._terminal_in_front():
            return TERMINAL, None
        if last.end is None and not last.looked:
            return NO_CARET, None   # where the paste ended is not known: nothing is read
        self._look_at_field(last)
        if last.target is None:
            return NO_FIELD, None
        if last.caret is None:
            return NO_CARET, None   # not where the paste ended when the field was named
        try:
            view = self.field.look(last.target, utf16_len(last.text), last.caret)
        except Exception:  # noqa: BLE001 - a question that cannot be answered is a no
            view = None
        return check(last, view), view

    def _replace(self, injector, last: LastPaste, view: FieldView) -> str:
        """Select the paste, look again right before Command-V, then paste the original over it.
        "" when it went in."""
        length = utf16_len(last.text)
        start = view.caret - length
        if not self._select(last.target, start, length):
            self._put_caret_back(last.target, view.caret)
            return NOT_SELECTED

        def still_there() -> bool:
            # Asked by the injector after it wrote the clipboard, right before Command-V.
            with self._lock:
                if self._last is not last:
                    return False   # dropped meanwhile
            return self._still_selected(last.target, start, length)

        with self._lock:
            dropped = self._last is not last
        if dropped:
            self._put_caret_back(last.target, view.caret)
            return LOST
        try:
            outcome = injector.inject(last.original, send_if=still_there)
        except Exception:  # noqa: BLE001 - Command-V could not be sent: nothing replaced it
            self._put_caret_back(last.target, view.caret)
            return NOT_PASTED
        if outcome in status.ON_CLIPBOARD:
            # `still_there` said no (the focus or the selection moved, or the paste was dropped), or
            # macOS would not let Sayso paste any more. Either way no Command-V was sent, and the
            # injector left the original on the clipboard.
            self._put_caret_back(last.target, view.caret)
            return LOST
        return ""

    def _select(self, target, start: int, length: int) -> bool:
        try:
            return bool(self.field.select(target, start, length))
        except Exception:  # noqa: BLE001
            return False

    def _still_selected(self, target, start: int, length: int) -> bool:
        try:
            return bool(self.field.still_selected(target, start, length))
        except Exception:  # noqa: BLE001 - not certain: no Command-V
            return False

    def _put_caret_back(self, target, offset: int) -> None:
        """Best effort: a selection made for nothing goes back to the caret it was."""
        try:
            self.field.place_caret(target, offset)
        except Exception:  # noqa: BLE001
            pass

    def _copy(self, injector, text: str, *, reason: str, interrupted: bool = False) -> Used:
        if not text.strip():
            return Used(NO_ORIGINAL)
        self.last_reason = reason
        injector.copy(text)
        return Used(COPIED, len(text.split()), interrupted)


# ---- the shortcut setting ----------------------------------------------------------------------

# hotkey.use_original: modifiers in angle brackets, as hotkey.chord writes them, and one letter or
# digit. "" turns the shortcut off. Control or Command must be one of the modifiers: macOS no
# longer lets an app register a shortcut whose only modifiers are Option and Shift.
DEFAULT_SHORTCUT = "<ctrl>+<cmd>+z"
SHORTCUT_MODIFIERS = ("<ctrl>", "<alt>", "<shift>", "<cmd>")   # the order macOS writes them in
_MODIFIER_WORDS = {"<ctrl>": "Control", "<alt>": "Option", "<shift>": "Shift", "<cmd>": "Command"}
# hotkey.chord may name a modifier's left or right key; a registered shortcut takes either.
_EITHER_SIDE = {f"<{name}_{side}>": f"<{name}>" for name in ("ctrl", "alt", "shift", "cmd")
                for side in ("l", "r")}

# Why the menu bar app does not register `hotkey.use_original` (`shortcut_issue`). Either one turns
# that shortcut off and nothing else: dictation goes on, and `sayso run` never reads the setting.
UNUSABLE = "unusable"          # it cannot be read, or macOS would refuse it
DICTATION_KEYS = "dictation"   # it is also the dictation shortcut (hotkey.chord)


def parse_shortcut(chord: str) -> tuple[frozenset[str], str] | None:
    """(modifiers, key) for a `hotkey.use_original` value, or None for "" (off). Raises
    ValueError, with the reason, for anything else, text or not."""
    if not isinstance(chord, str):
        raise ValueError("it needs to be text, such as <ctrl>+<cmd>+z")
    tokens = [part.strip().lower() for part in chord.split("+")] if chord.strip() else []
    if not tokens:
        return None
    modifiers = [tok for tok in tokens if tok in SHORTCUT_MODIFIERS]
    keys = [tok for tok in tokens if tok not in SHORTCUT_MODIFIERS]
    if len(keys) != 1 or len(keys[0]) != 1 or not keys[0].isascii() or not keys[0].isalnum():
        raise ValueError("it needs exactly one letter or digit, such as <ctrl>+<cmd>+z")
    if len(set(modifiers)) != len(modifiers):
        raise ValueError("a modifier is named twice")
    if not {"<ctrl>", "<cmd>"} & set(modifiers):
        raise ValueError("it needs <ctrl> or <cmd>")
    return frozenset(modifiers), keys[0]


def shortcut_issue(chord: object, dictation_chord: object = "") -> str:
    """Why `hotkey.use_original` cannot be registered: UNUSABLE when `parse_shortcut` refuses it
    (or it is not text at all), DICTATION_KEYS when it is one of the dictation shortcut's
    alternatives (`hotkey.chord`); "" when it can be, or is off. Never raises."""
    try:
        parsed = parse_shortcut(chord)
    except ValueError:
        return UNUSABLE
    if parsed is None:
        return ""
    modifiers, key = parsed
    wanted = set(modifiers) | {key}
    for alternative in str(dictation_chord or "").split("|"):
        parts = {part.strip().lower() for part in alternative.split("+")}
        if {_EITHER_SIDE.get(part, part) for part in parts} == wanted:
            return DICTATION_KEYS
    return ""


def describe_shortcut(chord: str) -> str:
    """"Control-Command-Z" for "<ctrl>+<cmd>+z", in the order macOS writes modifiers; "" when off
    or unreadable."""
    try:
        parsed = parse_shortcut(chord)
    except ValueError:
        return ""
    if parsed is None:
        return ""
    modifiers, key = parsed
    words = [_MODIFIER_WORDS[m] for m in SHORTCUT_MODIFIERS if m in modifiers]
    return "-".join(words + [key.upper()])
