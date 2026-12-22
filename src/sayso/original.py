"""Use Original: the words as they were said, before clean-up, in place of the text Sayso just
pasted, but only when Sayso can see that its paste is still exactly where it put it.

The menu bar app keeps its last paste in memory, never on disk: the pasted text, the words before
clean-up, when, and which field of which app had the keyboard focus (`capture`, right after the
paste). Use Original then asks Accessibility about the field that has the focus now, and
replaces the paste in place only when all of this holds:

- it is the same app and the same field as the paste;
- the paste was at most `WINDOW_S` seconds ago;
- the insertion point is a plain caret (nothing is selected);
- the text just before the caret is exactly the pasted text (compared after NFC).

Then Sayso selects exactly that text, by setting the field's selected range through
Accessibility and reading it back, and pastes the original over it through the injector: the same
clipboard path, and the same clipboard rules (password managers, remote desktops), as a
dictation. It never sends Delete or Backspace and never works out a length from keystrokes.

Anything less certain changes nothing in the app: the original goes on the clipboard (as the
injector writes a dictation that found no text field, without the Command-V), and the app says
so with the words a dictation uses then: "Copied. Press Command-V to paste."

The field's text is read only here, only when the person asks for the original, and only as
much of it as was pasted: the characters just before the caret, never the rest of the field. It
is compared in memory and dropped. Nothing of any text is logged.

The hot key that asks for this lives in the app (app/global_shortcut.py); `parse_shortcut` and
`describe_shortcut` here read and word its setting, `hotkey.use_original`."""
from __future__ import annotations

import dataclasses
import time
import unicodedata
from dataclasses import dataclass
from typing import Callable, Protocol

from . import status

# How long after a paste Sayso may still replace it in place. Past this the original is only
# copied: the paste may be right where Sayso left it, but the person has moved on.
WINDOW_S = 60.0

# What `UseOriginal.use` did. `Session.use_original` adds its own "busy" and "closing".
SWAPPED = "swapped"            # the original replaced the paste, in place
COPIED = "copied"              # the original is on the clipboard; nothing in the app changed
NO_ORIGINAL = "no_original"    # nothing to use: no paste yet, or none with its original kept
SAME = "same"                  # clean-up changed nothing, so the original is already there
FAILED = "failed"              # the clipboard could not be written; nothing changed

# Why a paste was not replaced in place, kept in `UseOriginal.last_reason` for the tests. Never
# shown, never logged.
OLD, NO_FIELD, UNREADABLE, ELSEWHERE, MOVED, CHANGED, NOT_SELECTED, NOT_PASTED, ASKED = (
    "old", "no_field", "unreadable", "elsewhere", "moved", "changed", "not_selected",
    "not_pasted", "copy_asked")


@dataclass(frozen=True)
class LastPaste:
    text: str                # what was pasted
    original: str            # the words before clean-up, or "" when none is known
    at: float                # when, on the UseOriginal clock
    target: object | None    # what `field.capture()` named right after the paste, or None


@dataclass(frozen=True)
class FieldView:
    """What Accessibility says about the focused field now, for one Use Original."""
    same_field: bool       # the focused element is the one the paste went to (app and field)
    caret: int | None      # the insertion point in UTF-16 units; None when text is selected
    before: str | None     # the text just before the caret, as long as the paste, or None


@dataclass(frozen=True)
class Used:
    """What `UseOriginal.use` (and `Session.use_original`) did. `words` counts the original's
    words when it went in, so the recording bar can say how many; never the text."""
    outcome: str
    words: int = 0


class Field(Protocol):
    """Accessibility on the focused field. `axfield.AXField` is the real one."""

    def capture(self) -> object | None: ...
    def look(self, target: object, length: int) -> FieldView | None: ...
    def select(self, target: object, start: int, length: int) -> bool: ...
    def place_caret(self, target: object, offset: int) -> None: ...


def utf16_len(text: str) -> int:
    """How long `text` is in UTF-16 code units, the way Accessibility counts text ranges."""
    return len(text.encode("utf-16-le")) // 2


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def has_original(text: str | None, original: str | None) -> bool:
    """Whether `original` is something to use: not blank, and not the pasted text itself."""
    if not isinstance(text, str) or not isinstance(original, str):
        return False
    words = _nfc(original).strip()
    return bool(words) and words != _nfc(text).strip()


def check(last: LastPaste, view: FieldView | None) -> str:
    """Why the paste cannot be replaced in place, judged from what Accessibility says about the
    focused field now, or "" when it can. Pure; the caller has checked the time already."""
    if view is None:
        return UNREADABLE
    if not view.same_field:
        return ELSEWHERE
    if view.caret is None:
        return MOVED
    if view.before is None or view.caret < utf16_len(last.text):
        return CHANGED
    if _nfc(view.before) != _nfc(last.text):
        return CHANGED
    return ""


class UseOriginal:
    """The last paste, and the one thing to do with it. The session calls `remember` and `use`
    under its paste lock, so the two never overlap; `can_try` and `forget` are plain reads and
    writes of one attribute."""

    def __init__(self, field: Field | None = None, clock: Callable[[], float] = time.monotonic,
                 window_s: float = WINDOW_S) -> None:
        self.field = field
        self.window_s = window_s
        self._clock = clock
        self._last: LastPaste | None = None
        self.last_reason = ""   # why the last `use` copied instead; for the tests

    # ---- after a paste ------------------------------------------------------------------------

    def remember(self, text: str, original: str | None, *, in_field: bool) -> None:
        """Right after Sayso pasted `text`. `in_field` False: it went to the clipboard only (no
        text field had the focus), so there is no paste to replace, only an original to copy."""
        target = self._capture() if in_field else None
        self._last = LastPaste(text, original.strip() if isinstance(original, str) else "",
                               self._clock(), target)

    def original_of(self, text: str) -> str | None:
        """The original kept for `text` when it is the last paste's text, else None."""
        last = self._last
        if last is not None and _nfc(last.text).strip() == _nfc(text).strip():
            return last.original
        return None

    def forget(self, text: str | None = None, original: str | None = None) -> None:
        """Drop the last paste: with no arguments always (Delete All History), else only when
        it is the dictation named (its History row was deleted)."""
        last = self._last
        if text is None or (last is not None and self._is(last, text, original or "")):
            self._last = None

    def can_try(self, text: str, original: str) -> bool:
        """Whether a History row's dictation is the last paste and recent enough to replace in
        place, so the window steps back first. Only what Sayso holds in memory is read."""
        last = self._last
        return (last is not None and last.target is not None and self._is(last, text, original)
                and self._clock() - last.at <= self.window_s)

    # ---- on the person's request --------------------------------------------------------------

    def use(self, injector, text: str | None = None, original: str | None = None, *,
            in_place: bool = True) -> Used:
        """Put the original in place of the last paste when that is certain to be safe, else on
        the clipboard. `text` and `original` name a History row's dictation: unless it is the
        last paste, its original is only copied. `in_place` False copies whatever the case."""
        last = self._last
        if text is not None:
            original = original or ""
            if not has_original(text, original):
                return Used(SAME if original.strip() else NO_ORIGINAL)
            if last is None or not self._is(last, text, original):
                return self._copy(injector, original, reason=ASKED)
        if last is None or not last.original.strip():
            return Used(NO_ORIGINAL)
        if not has_original(last.text, last.original):
            return Used(SAME)
        reason, view = self._why_not(last) if in_place else (ASKED, None)
        if not reason:
            reason = self._replace(injector, last, view)
            if not reason:
                # Used: a second request finds the original already in place.
                self._last = dataclasses.replace(last, text=last.original)
                self.last_reason = ""
                return Used(SWAPPED, len(last.original.split()))
        return self._copy(injector, last.original, reason=reason)

    # ---- the steps ----------------------------------------------------------------------------

    @staticmethod
    def _is(last: LastPaste, text: str, original: str) -> bool:
        return (_nfc(last.text).strip() == _nfc(text).strip()
                and _nfc(last.original).strip() == _nfc(original).strip())

    def _capture(self) -> object | None:
        if self.field is None:
            return None
        try:
            return self.field.capture()
        except Exception:  # noqa: BLE001 - no field named means no swap, only a copy
            return None

    def _why_not(self, last: LastPaste) -> tuple[str, FieldView | None]:
        """Checked in this order so the field is read only when everything else allows it."""
        if self._clock() - last.at > self.window_s:
            return OLD, None
        if last.target is None or self.field is None:
            return NO_FIELD, None
        try:
            view = self.field.look(last.target, utf16_len(last.text))
        except Exception:  # noqa: BLE001 - a question that cannot be answered is a no
            view = None
        return check(last, view), view

    def _replace(self, injector, last: LastPaste, view: FieldView) -> str:
        """Select the paste, then paste the original over it. "" when it went in."""
        length = utf16_len(last.text)
        start = view.caret - length
        if not self._select(last.target, start, length):
            self._put_caret_back(last.target, view.caret)
            return NOT_SELECTED
        try:
            outcome = injector.inject(last.original)
        except Exception:  # noqa: BLE001 - Command-V could not be sent: nothing replaced it
            self._put_caret_back(last.target, view.caret)
            return NOT_PASTED
        if outcome == status.COPIED_NO_FIELD:
            # The focus left the field in the moment between: the injector kept the original on
            # the clipboard, which is the fallback anyway.
            self._put_caret_back(last.target, view.caret)
            return NOT_PASTED
        return ""

    def _select(self, target, start: int, length: int) -> bool:
        try:
            return bool(self.field.select(target, start, length))
        except Exception:  # noqa: BLE001
            return False

    def _put_caret_back(self, target, offset: int) -> None:
        """Best effort: a selection made for nothing goes back to the caret it was."""
        try:
            self.field.place_caret(target, offset)
        except Exception:  # noqa: BLE001
            pass

    def _copy(self, injector, text: str, *, reason: str) -> Used:
        if not text.strip():
            return Used(NO_ORIGINAL)
        self.last_reason = reason
        injector.copy(text)
        return Used(COPIED, len(text.split()))


# ---- the shortcut setting ----------------------------------------------------------------------

# hotkey.use_original: modifiers in angle brackets, as hotkey.chord writes them, and one letter or
# digit. "" turns the shortcut off. Control or Command must be one of the modifiers: macOS no
# longer lets an app register a shortcut whose only modifiers are Option and Shift.
DEFAULT_SHORTCUT = "<ctrl>+<cmd>+z"
SHORTCUT_MODIFIERS = ("<ctrl>", "<alt>", "<shift>", "<cmd>")   # the order macOS writes them in
_MODIFIER_WORDS = {"<ctrl>": "Control", "<alt>": "Option", "<shift>": "Shift", "<cmd>": "Command"}


def parse_shortcut(chord: str) -> tuple[frozenset[str], str] | None:
    """(modifiers, key) for a `hotkey.use_original` value, or None for "" (off). Raises
    ValueError, with the reason, for anything else."""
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


def shortcut_problem(chord: str, dictation_chord: str = "") -> str | None:
    """Why `hotkey.use_original` cannot be used, as one line with no full stop, or None. It may
    not be one of the dictation key's alternatives (`hotkey.chord`) either."""
    try:
        parsed = parse_shortcut(chord)
    except ValueError as exc:
        return f"hotkey.use_original {chord!r} cannot be used: {exc}"
    if parsed is None:
        return None
    modifiers, key = parsed
    wanted = set(modifiers) | {key}
    for alternative in dictation_chord.split("|"):
        if {part.strip().lower() for part in alternative.split("+")} == wanted:
            return f"hotkey.use_original {chord!r} is also the dictation shortcut (hotkey.chord)"
    return None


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
