"""The focused text field, through Accessibility, for Use Original (original.py) and nothing else.

`capture` names the field that has the keyboard focus once a paste has settled: its app's
process id and its Accessibility element, nothing more, and `caret` then reads where that field's
insertion point is (a number, no text). `look` asks later, and only when the person asks for the
original, whether that same field still has the focus and where its insertion point is, and,
only when that is where `caret` found it, what the characters just before it are, exactly as many
as were pasted (through AXStringForRange, never the field's whole value). `select` selects a
range and reads the selection back until it shows (a browser applies it a moment later),
`still_selected` checks right before Command-V that the same field has the focus with exactly that
range selected, and `place_caret` puts a plain insertion point back.

A field that macOS reports as a password field (role or subrole AXSecureTextField) is never read,
not even where its insertion point is, and neither is one whose role, or whose subrole, cannot be
read: only "no subrole" (no value, or not supported) counts as none. Every call has a messaging
timeout, stops at the first read that does not succeed, never asks for a permission and never
shows a prompt. Ranges count UTF-16 code units, as Accessibility does. Nothing is kept here: the
element and the insertion point are handed back to the caller, and the text read is returned and
forgotten.

The Accessibility functions come in through `ax` (`load_ax()` by default), so the tests stand in
for every one of them and never touch the Mac they run on."""
from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable

from . import access
from .original import FieldView

# As inject.FOCUS_TIMEOUT_S: a hung app must not hold anything up.
TIMEOUT_S = 0.2
# How long a selection may take to show in the field before Sayso gives up on it. A native text
# view applies it at once; a browser applies it in its page process, a moment later.
SELECT_WAIT_S = 0.3
SELECT_POLL_S = 0.01
SECURE = "AXSecureTextField"

_NAMES = ("AXIsProcessTrusted", "AXIsProcessTrustedWithOptions", "AXUIElementCreateSystemWide",
          "AXUIElementSetMessagingTimeout", "AXUIElementCopyAttributeValue",
          "AXUIElementCopyParameterizedAttributeValue", "AXUIElementSetAttributeValue",
          "AXUIElementGetPid", "AXValueCreate", "AXValueGetValue", "kAXErrorSuccess",
          "kAXErrorNoValue", "kAXErrorAttributeUnsupported", "kAXValueCFRangeType")


@dataclass(frozen=True)
class Target:
    """The field a paste went to: its app's process id and its Accessibility element."""
    pid: int
    element: object


def load_ax():
    """The Accessibility functions AXField uses, and CFEqual, or None where they cannot load
    (no PyObjC, not macOS). Importing them asks macOS nothing."""
    try:
        import ApplicationServices
        from CoreFoundation import CFEqual
    except Exception:  # noqa: BLE001
        return None
    return SimpleNamespace(CFEqual=CFEqual,
                           **{name: getattr(ApplicationServices, name) for name in _NAMES})


class AXField:
    """original.Field over macOS Accessibility. Never raises: a call that cannot be answered says
    None (or False), which Use Original takes as "not certain", and copies instead."""

    def __init__(self, ax=None, *, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._ax = ax
        self._sleep, self._clock = sleep, clock

    # ---- original.Field ---------------------------------------------------------------------

    def capture(self) -> Target | None:
        try:
            ax = self._trusted()
            element = self._focused(ax) if ax is not None else None
            pid = self._pid(ax, element) if element is not None else None
            return Target(pid, element) if pid is not None else None
        except Exception:  # noqa: BLE001
            return None

    def caret(self, target: object) -> int | None:
        """Where the insertion point of the field `target` names is, in UTF-16 units, when
        nothing is selected. None for a selection, a password field (or one whose role or
        subrole cannot be read) and no answer. Reads no text."""
        try:
            ax = self._trusted()
            if ax is None or not isinstance(target, Target):
                return None
            ax.AXUIElementSetMessagingTimeout(target.element, TIMEOUT_S)
            if self._secure(ax, target.element):
                return None
            selection = self._selection(ax, target.element)
            if selection is None or selection[1] != 0:
                return None
            return selection[0]
        except Exception:  # noqa: BLE001
            return None

    def look(self, target: object, length: int, caret: int) -> FieldView | None:
        """Whether the field `target` names still has the focus, where its insertion point is,
        and, only when that is `caret`, the `length` characters just before it."""
        try:
            return self._look(target, length, caret)
        except Exception:  # noqa: BLE001
            return None

    def select(self, target: object, start: int, length: int) -> bool:
        try:
            ax = self._trusted()
            if ax is None or not isinstance(target, Target) or start < 0 or length < 0:
                return False
            if not self._set_range(ax, target.element, start, length):
                return False
            deadline = self._clock() + SELECT_WAIT_S
            while True:
                if self._selection(ax, target.element) == (start, length):
                    return True
                if self._clock() >= deadline:
                    return False
                self._sleep(SELECT_POLL_S)
        except Exception:  # noqa: BLE001
            return False

    def still_selected(self, target: object, start: int, length: int) -> bool:
        """True only when the field `target` names has the keyboard focus and exactly
        (`start`, `length`) is selected in it. Reads no text."""
        try:
            ax = self._trusted()
            if ax is None or not isinstance(target, Target):
                return False
            element = self._focused(ax)
            if element is None or self._pid(ax, element) != target.pid:
                return False
            if not ax.CFEqual(element, target.element):
                return False
            return self._selection(ax, element) == (start, length)
        except Exception:  # noqa: BLE001 - not certain: no
            return False

    def place_caret(self, target: object, offset: int) -> None:
        try:
            ax = self._trusted()
            if ax is not None and isinstance(target, Target) and offset >= 0:
                self._set_range(ax, target.element, offset, 0)
        except Exception:  # noqa: BLE001 - best effort
            pass

    # ---- the reads --------------------------------------------------------------------------

    def _look(self, target: object, length: int, caret: int) -> FieldView | None:
        ax = self._trusted()
        if ax is None or not isinstance(target, Target):
            return None
        element = self._focused(ax)
        if element is None:
            return None
        if self._pid(ax, element) != target.pid or not ax.CFEqual(element, target.element):
            return FieldView(False, None, None)
        if self._secure(ax, element):
            return None   # a password field: never read
        selection = self._selection(ax, element)
        if selection is None:
            return None
        where, selected = selection
        if selected:
            return FieldView(True, None, None)
        if where != caret or length <= 0 or where < length:
            return FieldView(True, where, None)   # not where the paste ended: no text read
        span = ax.AXValueCreate(ax.kAXValueCFRangeType, (where - length, length))
        err, before = ax.AXUIElementCopyParameterizedAttributeValue(
            element, "AXStringForRange", span, None)
        if err != ax.kAXErrorSuccess or not isinstance(before, str):
            return FieldView(True, where, None)
        return FieldView(True, where, str(before))

    def _trusted(self):
        if self._ax is None:
            self._ax = load_ax() or False
        ax = self._ax or None
        if ax is None or access.status(ax) != access.FULL:
            return None
        return ax

    @staticmethod
    def _focused(ax):
        system = ax.AXUIElementCreateSystemWide()
        ax.AXUIElementSetMessagingTimeout(system, TIMEOUT_S)
        err, element = ax.AXUIElementCopyAttributeValue(system, "AXFocusedUIElement", None)
        if err != ax.kAXErrorSuccess or element is None:
            return None
        ax.AXUIElementSetMessagingTimeout(element, TIMEOUT_S)
        return element

    @staticmethod
    def _pid(ax, element) -> int | None:
        err, pid = ax.AXUIElementGetPid(element, None)
        return int(pid) if err == ax.kAXErrorSuccess and pid is not None else None

    @staticmethod
    def _secure(ax, element) -> bool:
        """True for a password field, and for an element whose role or subrole cannot be read
        (unknown is not safe to read). A subrole that is not there (no value, or the attribute
        not supported) is an answer: no subrole. A timeout or any other error is not."""
        err, role = ax.AXUIElementCopyAttributeValue(element, "AXRole", None)
        if err != ax.kAXErrorSuccess or role is None or str(role) == SECURE:
            return True
        err, subrole = ax.AXUIElementCopyAttributeValue(element, "AXSubrole", None)
        if err in (ax.kAXErrorNoValue, ax.kAXErrorAttributeUnsupported):
            return False
        return err != ax.kAXErrorSuccess or str(subrole) == SECURE

    @staticmethod
    def _selection(ax, element) -> tuple[int, int] | None:
        """(location, length) of the selected range, or None when it cannot be read."""
        err, value = ax.AXUIElementCopyAttributeValue(element, "AXSelectedTextRange", None)
        if err != ax.kAXErrorSuccess or value is None:
            return None
        ok, rng = ax.AXValueGetValue(value, ax.kAXValueCFRangeType, None)
        if not ok or rng is None:
            return None
        location = getattr(rng, "location", None)
        if location is None:
            location, length = rng[0], rng[1]
        else:
            length = rng.length
        return int(location), int(length)

    @staticmethod
    def _set_range(ax, element, start: int, length: int) -> bool:
        ax.AXUIElementSetMessagingTimeout(element, TIMEOUT_S)
        value = ax.AXValueCreate(ax.kAXValueCFRangeType, (start, length))
        return ax.AXUIElementSetAttributeValue(element, "AXSelectedTextRange", value) \
            == ax.kAXErrorSuccess
