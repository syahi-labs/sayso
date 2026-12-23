"""Which app a paste went to, for "Pasted in Mail" on the recording bar.

The bar names an app only when that is certain, because a wrong name would be worse than none. The
text field itself must have said which process it belongs to before the paste (`inject.Focus`), and
right after Command-V the field with the keyboard focus must still belong to that process. When
the two differ, or one of them gives no answer, there is no name. Which window is in front proves
nothing, so it is never asked: Spotlight, for example, floats over the app that has it.

`app_of` gives the number macOS has for the running app. The bar gets the name for it from
`name_of`, shows it and forgets it. Neither is ever written, printed, counted or sent
(PRIVACY.md)."""
from __future__ import annotations

import unicodedata

from .inject import FOCUS_TIMEOUT_S, process_of

# A page in Safari, or the text of a message in Mail, runs in a process of its own, and macOS names
# that one after the site it shows. Such a name is never used: the window the page is in says which
# app it belongs to.
WEB_PAGE_PREFIX = "com.apple.WebKit."
NO_WINDOWS = 2     # NSApplicationActivationPolicyProhibited: a helper, with no name people know
JOINERS = "\u200c\u200d"   # invisible, but part of how Hindi is written


def running_app(pid: int):
    """What macOS knows about a running app (NSRunningApplication), or None."""
    from AppKit import NSRunningApplication

    return NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)


def focused_element():
    """The element that has the keyboard focus now, or None when there is no answer. Asks for
    nothing else, never asks for a permission and never shows a prompt."""
    from ApplicationServices import (
        AXIsProcessTrusted,
        AXUIElementCreateSystemWide,
        AXUIElementSetMessagingTimeout,
    )

    if not AXIsProcessTrusted():
        return None
    system = AXUIElementCreateSystemWide()
    AXUIElementSetMessagingTimeout(system, FOCUS_TIMEOUT_S)
    return _ask(system, "AXFocusedUIElement")


def window_of(element):
    """The window an element is in, or None when there is no answer."""
    return _ask(element, "AXWindow")


def _ask(element, attribute: str):
    from ApplicationServices import AXUIElementCopyAttributeValue, kAXErrorSuccess

    err, value = AXUIElementCopyAttributeValue(element, attribute, None)
    return value if err == kAXErrorSuccess else None


def app_of(pid: int | None) -> int:
    """The number of the app that got the text, or 0 when that is not certain. `pid` is the process
    the text field belonged to before the paste, None when it did not say. Asks the app where the
    keyboard focus is, and that app may be slow, so this never runs on the way of a paste. Never
    raises."""
    try:
        element = focused_element() if pid else None
        if element is None or process_of(element) != pid:
            return 0
        app = running_app(pid)
        if _is_web_page(app):
            window = window_of(element)
            pid = process_of(window) if window is not None else None
            app = running_app(pid) if pid else None
        if app is None or _is_web_page(app) or app.activationPolicy() == NO_WINDOWS:
            return 0
        return pid
    except Exception:  # noqa: BLE001 - not known: the bar then says "Pasted"
        return 0


def _is_web_page(app) -> bool:
    return app is not None and str(app.bundleIdentifier() or "").startswith(WEB_PAGE_PREFIX)


def name_of(app: int) -> str:
    """The app's name as macOS shows it, in the language of the Mac and on one line, or "" when it
    has none (or has quit). Never raises."""
    try:
        running = running_app(app) if app else None
        name = str(running.localizedName() or "") if running is not None else ""
    except Exception:  # noqa: BLE001 - no name: the bar then says "Pasted"
        return ""
    # Some names carry marks that show nothing ("WhatsApp" starts with one). They could turn or
    # break the line, so only the joiners stay.
    name = "".join(" " if unicodedata.category(c) == "Cc" else c for c in name
                   if c in JOINERS or unicodedata.category(c) != "Cf")
    return " ".join(name.split())
