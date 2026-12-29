"""The three macOS permissions, the Globe key setting and the Open at Login switch, behind small
interfaces.

`MacPermissions` and `MacLoginItem` are the only code that imports PyObjC frameworks, and they do it
inside the methods, so importing this module is free on any machine. Reading a status never opens a
system prompt. Only `request_*` and `prompt_accessibility` can, and only the guide's buttons call
those. The Globe key setting is only ever read: Sayso never changes a system setting itself."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Callable, Protocol

from .. import access, globe

# Status words for the microphone.
MIC_GRANTED, MIC_DENIED, MIC_UNDETERMINED, MIC_RESTRICTED = "granted", "denied", "undetermined", "restricted"

PANE_MICROPHONE = "Privacy_Microphone"
PANE_ACCESSIBILITY = "Privacy_Accessibility"
PANE_INPUT_MONITORING = "Privacy_ListenEvent"
PANE_LOGIN_ITEMS = "LoginItems"
PANE_KEYBOARD = "Keyboard"
PANE_DICTATION = "Dictation"

SETTINGS_URL = "x-apple.systempreferences:com.apple.preference.security?{pane}"
LOGIN_ITEMS_URL = "x-apple.systempreferences:com.apple.LoginItems-Settings.extension"
# System Settings > Keyboard, where "Press Globe key to" (or "Press fn key to") lives, and its
# Dictation section, where macOS Dictation's own shortcut is chosen.
KEYBOARD_URL = "x-apple.systempreferences:com.apple.Keyboard-Settings.extension"
DICTATION_URL = KEYBOARD_URL + "?Dictation"

# The Globe key settings are read in sayso.globe, the one reader doctor shares.
GLOBE_DO_NOTHING = globe.DO_NOTHING


def pane_url(pane: str) -> str:
    if pane == PANE_LOGIN_ITEMS:
        return LOGIN_ITEMS_URL
    if pane == PANE_KEYBOARD:
        return KEYBOARD_URL
    if pane == PANE_DICTATION:
        return DICTATION_URL
    return SETTINGS_URL.format(pane=pane)


class Permissions(Protocol):
    def mic_status(self) -> str: ...
    def request_mic(self, done: Callable[[bool], None]) -> None:
        """Ask for the microphone. `done` is called, possibly on another thread, with the answer."""
        ...
    def accessibility_status(self) -> str:
        """The permission to paste and to hear the shortcut: access.FULL, LIMITED or MISSING."""
        ...
    def prompt_accessibility(self) -> bool: ...
    def input_monitoring_granted(self) -> bool: ...
    def request_input_monitoring(self) -> bool: ...
    def globe_key_usage(self) -> int | None:
        """What macOS does when Fn (Globe) is pressed: AppleFnUsageType, None when never set.
        Raises when the setting cannot be read. Only reads; never changes it."""
        ...
    def dictation_enabled(self) -> bool:
        """Whether macOS Dictation is on. Raises when it cannot be read. Only reads."""
        ...
    def open_pane(self, pane: str) -> None: ...


class MacPermissions:
    def __init__(self, opener: Callable[[list[str]], object] | None = None) -> None:
        self._opener = opener or (lambda argv: subprocess.run(argv, check=False, timeout=10))

    def mic_status(self) -> str:
        from AVFoundation import AVCaptureDevice, AVMediaTypeAudio

        # 0 not determined, 1 restricted, 2 denied, 3 authorised
        code = int(AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeAudio))
        return {3: MIC_GRANTED, 2: MIC_DENIED, 1: MIC_RESTRICTED}.get(code, MIC_UNDETERMINED)

    def request_mic(self, done: Callable[[bool], None]) -> None:
        from AVFoundation import AVCaptureDevice, AVMediaTypeAudio

        AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            AVMediaTypeAudio, lambda granted: done(bool(granted)))

    def accessibility_status(self) -> str:
        return access.status()

    def prompt_accessibility(self) -> bool:
        from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt

        return bool(AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True}))

    def input_monitoring_granted(self) -> bool:
        from Quartz import CGPreflightListenEventAccess

        return bool(CGPreflightListenEventAccess())

    def request_input_monitoring(self) -> bool:
        from Quartz import CGRequestListenEventAccess

        return bool(CGRequestListenEventAccess())

    def globe_key_usage(self) -> int | None:
        return globe.read_usage()

    def dictation_enabled(self) -> bool:
        return globe.read_dictation_enabled()

    def open_pane(self, pane: str) -> None:
        self._opener(["open", pane_url(pane)])

    def self_check(self) -> list[str]:
        """The names of PyObjC symbols this class needs that are missing. Touches nothing."""
        import ApplicationServices
        import AVFoundation
        import CoreFoundation
        import Quartz

        need = {AVFoundation: ("AVCaptureDevice", "AVMediaTypeAudio"),
                CoreFoundation: ("CFPreferencesAppSynchronize", "CFPreferencesCopyAppValue"),
                ApplicationServices: ("AXIsProcessTrusted", "AXIsProcessTrustedWithOptions",
                                      "kAXTrustedCheckOptionPrompt"),
                Quartz: ("CGPreflightListenEventAccess", "CGRequestListenEventAccess")}
        return [f"{mod.__name__}.{name}" for mod, names in need.items() for name in names
                if not hasattr(mod, name)]


@dataclass(frozen=True)
class LoginResult:
    ok: bool
    message: str = ""


class LoginItem(Protocol):
    def status(self) -> str:
        """One of menu_model's LOGIN_ON, LOGIN_OFF, LOGIN_NEEDS_APPROVAL, LOGIN_UNAVAILABLE."""
        ...
    def set_enabled(self, enabled: bool) -> LoginResult: ...


UNSIGNED_LOGIN_HELP = ("macOS would not add Sayso to your login items. This usually happens with a "
                       "build that is not signed. You can add it yourself in System Settings > "
                       "General > Login Items: click the plus button and choose Sayso.")


class MacLoginItem:
    """Start at login through SMAppService.mainAppService (macOS 13 and later)."""

    def _service(self):
        from ServiceManagement import SMAppService

        return SMAppService.mainAppService()

    def status(self) -> str:
        from .menu_model import LOGIN_NEEDS_APPROVAL, LOGIN_OFF, LOGIN_ON, LOGIN_UNAVAILABLE

        try:
            code = int(self._service().status())
        except Exception:  # noqa: BLE001 - an unsigned or unbundled run may not answer at all
            return LOGIN_UNAVAILABLE
        # 0 not registered, 1 enabled, 2 requires approval, 3 not found
        return {1: LOGIN_ON, 2: LOGIN_NEEDS_APPROVAL, 3: LOGIN_UNAVAILABLE}.get(code, LOGIN_OFF)

    def set_enabled(self, enabled: bool) -> LoginResult:
        try:
            service = self._service()
            if enabled:
                ok, error = service.registerAndReturnError_(None)
            else:
                ok, error = service.unregisterAndReturnError_(None)
        except Exception:  # noqa: BLE001
            return LoginResult(False, UNSIGNED_LOGIN_HELP)
        if ok:
            return LoginResult(True)
        # Never show the raw NSError: it names a framework and a code, not what to do.
        return LoginResult(False, UNSIGNED_LOGIN_HELP if enabled
                           else "macOS would not remove Sayso from your login items. You can "
                                "remove it in System Settings > General > Login Items.")
