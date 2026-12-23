"""Which app a paste went to, for "Pasted in Mail" on the recording bar.

macOS answers both questions here by itself: no app is asked anything, and no permission is
needed. `app_of` is asked right after the paste and gives a number, the one macOS has for every
running app. The bar gets the name for it from `name_of`, shows it and forgets it. Neither is ever
written, printed, counted or sent (PRIVACY.md)."""
from __future__ import annotations

import unicodedata

from . import styles

# A page in Safari, or the text of a message in Mail, runs in a process of its own, and macOS names
# that one after the site it shows. Such a name is never used: the page counts as the app in front.
WEB_PAGE_PREFIX = "com.apple.WebKit."
NO_WINDOWS = 2     # NSApplicationActivationPolicyProhibited: a helper, with no name people know
JOINERS = "\u200c\u200d"   # invisible, but part of how Hindi is written


def running_app(pid: int):
    """What macOS knows about a running app (NSRunningApplication), or None."""
    from AppKit import NSRunningApplication

    return NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)


def app_of(pid: int | None) -> int:
    """The number of the app that got the text, or 0 when that is not certain: a wrong name would
    be worse than none. `pid` is the process the text field belongs to (`inject.Focus`). It is
    None when the app says nothing about its text field; then it is the app in front. Never
    raises."""
    try:
        app = running_app(pid) if pid else None
        if not pid or (app is not None
                       and str(app.bundleIdentifier() or "").startswith(WEB_PAGE_PREFIX)):
            pid = styles.frontmost_pid()
            app = running_app(pid) if pid else None
        return pid if app is not None and app.activationPolicy() != NO_WINDOWS else 0
    except Exception:  # noqa: BLE001 - not known: the bar then says "Pasted"
        return 0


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
