"""pynput gets the keyboard layout from Sayso instead of asking macOS for it.

It asks on the thread it happens to run on: a listener when it starts, and a controller, which types
the Command-V of a paste, when it is made. Once a window of the app has had the keyboard, that
question from any other thread than the main one ends the app (see keylayout.py). With the setup
guide open, the start of the shortcut was enough.

A press of Caps Lock had the same end by another way: hotkey.TapRecovery keeps it from pynput."""
from __future__ import annotations

import contextlib

from . import keylayout


@contextlib.contextmanager
def keycode_context():
    """In place of pynput's own: the type of the keyboard and the data of its layout."""
    seen = keylayout.layout()
    yield seen.keyboard_type, seen.data


def install() -> None:
    """Before a listener starts or a controller is made. A second time changes nothing."""
    try:
        from pynput._util import darwin
        from pynput.keyboard import _darwin as keyboard
    except ImportError:   # not a Mac
        return
    darwin.keycode_context = keyboard.keycode_context = keycode_context
