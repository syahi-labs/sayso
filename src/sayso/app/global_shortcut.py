"""The Use Original shortcut (`hotkey.use_original`, Control-Command-Z unless changed): a hot key
registered with macOS for Sayso alone, in the menu bar app.

Why not the dictation key's listener: that listener only listens, so every key it sees also
reaches the app in front. That is right for Fn and right Option, and wrong here: the app in front
would act on Control-Command-Z too, or beep at it. A hot key registered with RegisterEventHotKey
is taken by macOS for Sayso, needs no permission (no Accessibility, no Input Monitoring), and is
registered exclusively: when another app already holds the same keys as its own hot key,
registration fails, Sayso does not take them, and Settings says so. Once registered, the keys go
to Sayso in every app while it is ready: an app's own menu shortcut on the same keys, or one set
under App Shortcuts in System Settings, no longer gets them, and Sayso cannot tell.

Everything here runs on the main thread: `set` is called from the app's tick, and macOS delivers
the press to the main run loop, which the app runs. A press only calls `on_press`, which hands the
work to a worker. The Carbon functions come in through `carbon` (`_Carbon`, over ctypes, by
default), so the tests use a stand-in and never register anything on the Mac they run on."""
from __future__ import annotations

import ctypes
from typing import Callable

from .. import keylayout
from ..original import parse_shortcut

CARBON = "/System/Library/Frameworks/Carbon.framework/Carbon"

# Why the shortcut is not registered, for the Settings row. OK: it is.
OK, OFF, TAKEN, REFUSED, UNAVAILABLE = "", "off", "taken", "refused", "unavailable"


def _four_cc(code: bytes) -> int:
    return int.from_bytes(code, "big")


SIGNATURE = _four_cc(b"SyUO")         # names this app's hot key in the press macOS sends back
HOTKEY_ID = 1
KEYBOARD_CLASS = _four_cc(b"keyb")    # kEventClassKeyboard
HOTKEY_PRESSED = 5                    # kEventHotKeyPressed
DIRECT_OBJECT = _four_cc(b"----")     # kEventParamDirectObject
HOTKEY_ID_TYPE = _four_cc(b"hkid")    # typeEventHotKeyID
EXCLUSIVE = 1 << 0                    # kEventHotKeyExclusive
NO_ERR = 0
EXISTS_ERR = -9878                    # eventHotKeyExistsErr: another app holds these keys
NOT_HANDLED_ERR = -9874               # eventNotHandledErr: not ours, pass it on
# Carbon's modifier masks (Events.h: cmdKey, shiftKey, optionKey, controlKey).
MODIFIER_MASKS = {"<cmd>": 1 << 8, "<shift>": 1 << 9, "<alt>": 1 << 11, "<ctrl>": 1 << 12}
FUNCTIONS = ("GetApplicationEventTarget", "InstallEventHandler", "RemoveEventHandler",
             "RegisterEventHotKey", "UnregisterEventHotKey", "GetEventParameter")


class EventTypeSpec(ctypes.Structure):
    _fields_ = [("eventClass", ctypes.c_uint32), ("eventKind", ctypes.c_uint32)]


class EventHotKeyID(ctypes.Structure):
    _fields_ = [("signature", ctypes.c_uint32), ("id", ctypes.c_uint32)]


# OSStatus (*EventHandlerProcPtr)(EventHandlerCallRef, EventRef, void *)
_HANDLER = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)


class _Carbon:
    """The Carbon Event Manager calls this module makes, over ctypes. Loading it registers
    nothing."""

    def __init__(self) -> None:
        lib = ctypes.CDLL(CARBON)
        lib.GetApplicationEventTarget.restype = ctypes.c_void_p
        lib.GetApplicationEventTarget.argtypes = []
        lib.InstallEventHandler.restype = ctypes.c_int32
        lib.InstallEventHandler.argtypes = [ctypes.c_void_p, _HANDLER, ctypes.c_ulong,
                                            ctypes.POINTER(EventTypeSpec), ctypes.c_void_p,
                                            ctypes.POINTER(ctypes.c_void_p)]
        lib.RemoveEventHandler.restype = ctypes.c_int32
        lib.RemoveEventHandler.argtypes = [ctypes.c_void_p]
        lib.RegisterEventHotKey.restype = ctypes.c_int32
        lib.RegisterEventHotKey.argtypes = [ctypes.c_uint32, ctypes.c_uint32, EventHotKeyID,
                                            ctypes.c_void_p, ctypes.c_uint32,
                                            ctypes.POINTER(ctypes.c_void_p)]
        lib.UnregisterEventHotKey.restype = ctypes.c_int32
        lib.UnregisterEventHotKey.argtypes = [ctypes.c_void_p]
        lib.GetEventParameter.restype = ctypes.c_int32
        lib.GetEventParameter.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                          ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p,
                                          ctypes.c_void_p]
        self._lib = lib

    def install(self, on_event: Callable[[object], bool]) -> tuple:
        """Call `on_event(event)` for every hot key press sent to this app; it says whether the
        press was ours. The callback object is kept in the handle: ctypes would free it, and the
        next press would jump into freed memory."""

        def handler(_call, event, _data) -> int:
            try:
                return NO_ERR if on_event(event) else NOT_HANDLED_ERR
            except Exception:  # noqa: BLE001 - never raise into Carbon
                return NOT_HANDLED_ERR

        proc = _HANDLER(handler)
        spec = EventTypeSpec(KEYBOARD_CLASS, HOTKEY_PRESSED)
        ref = ctypes.c_void_p()
        status = self._lib.InstallEventHandler(self._lib.GetApplicationEventTarget(), proc, 1,
                                               ctypes.byref(spec), None, ctypes.byref(ref))
        if status != NO_ERR:
            raise OSError(status, "InstallEventHandler")
        return proc, ref

    def remove(self, handle: tuple) -> None:
        self._lib.RemoveEventHandler(handle[1])

    def register(self, keycode: int, modifiers: int) -> tuple[int, object]:
        ref = ctypes.c_void_p()
        status = self._lib.RegisterEventHotKey(keycode, modifiers,
                                               EventHotKeyID(SIGNATURE, HOTKEY_ID),
                                               self._lib.GetApplicationEventTarget(), EXCLUSIVE,
                                               ctypes.byref(ref))
        return int(status), ref

    def unregister(self, ref) -> None:
        self._lib.UnregisterEventHotKey(ref)

    def hotkey_id(self, event) -> tuple[int, int] | None:
        found = EventHotKeyID()
        status = self._lib.GetEventParameter(event, DIRECT_OBJECT, HOTKEY_ID_TYPE, None,
                                             ctypes.sizeof(found), None, ctypes.byref(found))
        return (int(found.signature), int(found.id)) if status == NO_ERR else None


def self_check() -> list[str]:
    """What this module needs from Carbon and cannot find, for `selftest --ui`. Loads the library
    and looks the functions up; registers nothing and installs nothing."""
    try:
        lib = ctypes.CDLL(CARBON)
    except OSError as exc:
        return [f"cannot load Carbon ({type(exc).__name__})"]
    return [f"missing Carbon function {name}" for name in FUNCTIONS if not hasattr(lib, name)]


class GlobalShortcut:
    """At most one registered hot key, calling `on_press` when it is pressed. Main thread only."""

    def __init__(self, on_press: Callable[[], None], *, carbon=None,
                 keycode_for: Callable[[str], int] | None = None) -> None:
        self._on_press = on_press
        self._carbon = carbon                 # None: the real one, loaded at the first register
        self._keycode_for = keycode_for or keylayout.keycode_for
        self._handler = None
        self._ref = None
        self.chord: str | None = None         # the setting last asked for
        self.problem = OFF                    # why it is not registered, or OK

    def set(self, chord: str) -> str:
        """Register `chord` (a `hotkey.use_original` value, "" for none) in place of the one
        before. Asking for the same chord again does nothing, so a refused one is not retried at
        every tick. Returns `problem`."""
        if chord == self.chord:
            return self.problem
        self._unregister()
        self.chord = chord
        self.problem = self._register(chord)
        return self.problem

    def close(self) -> None:
        """Let go of the keys and the handler: the app is quitting (AppKitShell.quit). macOS
        would also let them go when the process ends."""
        self._unregister()
        handler, self._handler = self._handler, None
        if handler is not None and self._carbon is not None:
            try:
                self._carbon.remove(handler)
            except Exception:  # noqa: BLE001
                pass
        self.chord, self.problem = None, OFF

    # ---- the steps ------------------------------------------------------------------------------

    def _register(self, chord: str) -> str:
        try:
            parsed = parse_shortcut(chord)
        except ValueError:
            # The controller never asks for a value it cannot use (shortcut_issue); never
            # registered half-read all the same.
            return REFUSED
        if parsed is None:
            return OFF
        modifiers, key = parsed
        mask = 0
        for modifier in modifiers:
            mask |= MODIFIER_MASKS[modifier]
        try:
            if self._carbon is None:
                self._carbon = _Carbon()
            keycode = self._keycode_for(key)
            if self._handler is None:
                self._handler = self._carbon.install(self._event)
            status, ref = self._carbon.register(keycode, mask)
        except Exception:  # noqa: BLE001 - no Carbon, no handler: no shortcut, said in Settings
            return UNAVAILABLE
        if status != NO_ERR:
            # Taken by another app, or refused, as macOS 15 refuses a shortcut whose only
            # modifiers are Option and Shift (the setting's check keeps those out already).
            return TAKEN if status == EXISTS_ERR else REFUSED
        self._ref = ref
        return OK

    def _unregister(self) -> None:
        ref, self._ref = self._ref, None
        if ref is not None and self._carbon is not None:
            try:
                self._carbon.unregister(ref)
            except Exception:  # noqa: BLE001
                pass

    def _event(self, event) -> bool:
        """One hot key press sent to this app: ours when it carries this module's id and the
        shortcut is registered now."""
        try:
            ours = self._carbon.hotkey_id(event) == (SIGNATURE, HOTKEY_ID)
        except Exception:  # noqa: BLE001
            return False
        if not ours or self._ref is None:
            return False
        try:
            self._on_press()
        except Exception:  # noqa: BLE001 - a press must never break the run loop
            pass
        return True
