"""Put text at the cursor. Clipboard plus Cmd+V is the only Unicode-safe route on macOS."""
from __future__ import annotations

import subprocess
import time
from typing import Callable

from .keylayout import KVK_ANSI_V, KeycodeResolution, fallback_resolution, resolve_paste_keycode

__all__ = ["KVK_ANSI_V", "MacClipboard", "PynputPaster", "Injector"]


class MacClipboard:
    def read(self) -> str:
        r = subprocess.run(["pbpaste"], capture_output=True, check=False)
        return r.stdout.decode("utf-8", errors="replace")

    def write(self, text: str) -> None:
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)


class PynputPaster:
    """Send Cmd+V by virtual keycode, resolved against the active input source.

    KeyCode.from_char("v") asks pynput to ask the CURRENT input source which key produces
    "v". With a Devanagari (or any non-Latin) input source active there is no such key, so
    pynput posts a wrong or empty keycode and Cmd+V silently never fires. We resolve the
    keycode ourselves through Carbon instead, which also gets Dvorak and AZERTY right where
    the old hardcoded 9 did not, and falls back to 9 when the layout cannot answer.

    Resolution happens on every paste, not once at start-up: it is a scan of 128 keycodes in
    microseconds, and it means switching input source mid-session just works.
    """

    def __init__(self, resolve_keycode: Callable[[], KeycodeResolution] | None = None) -> None:
        self._resolve_keycode = resolve_keycode or resolve_paste_keycode

    def _resolution(self) -> KeycodeResolution:
        try:
            return self._resolve_keycode()
        except Exception as e:  # noqa: BLE001 - an injected resolver may raise; a paste may not
            return fallback_resolution(f"unknown ({type(e).__name__})")

    def paste(self) -> None:
        from pynput.keyboard import Controller, Key, KeyCode

        v_key = KeyCode.from_vk(self._resolution().keycode)
        kb = Controller()
        with kb.pressed(Key.cmd):
            kb.press(v_key)
            kb.release(v_key)


class Injector:
    def __init__(self, clipboard, paster, restore_clipboard: bool, paste_delay_ms: int,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.clipboard, self.paster = clipboard, paster
        self.restore_clipboard = restore_clipboard
        self.paste_delay_ms = paste_delay_ms
        self._sleep = sleep

    def inject(self, text: str) -> None:
        if not text.strip():
            return
        previous = self.clipboard.read() if self.restore_clipboard else None
        self.clipboard.write(text)
        try:
            self.paster.paste()
            if self.restore_clipboard:
                # The delay exists to let the target app read the clipboard before we
                # overwrite it. With nothing to restore there is nothing to wait for, and
                # the wait was 300 ms on every single dictation's inject latency.
                self._sleep(self.paste_delay_ms / 1000.0)
        finally:
            if self.restore_clipboard and previous is not None:
                self.clipboard.write(previous)
