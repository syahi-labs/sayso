"""Which physical key produces `v` under Command on the active macOS input source.

Pasting is done with Cmd+V, and pynput needs a virtual keycode for the V key. Hardcoding
kVK_ANSI_V (9) is right for every layout that descends from the ANSI keyboard, which is
nearly all of them, but it is an assumption, not a fact: Dvorak, AZERTY and friends put `v`
on a different physical key, and there Cmd+9-the-keycode is not Cmd+V at all.

So ask the system. Carbon's ASCII-capable layout source is asked first (macOS itself matches Cmd
shortcuts against it, so Hindi INSCRIPT resolves to the Latin layout behind it), then the plain
current layout; the first one with layout data wins. `UCKeyTranslate` maps a keycode to the
character it produces. Scan the keycodes, keep the one that yields `v` (the Command-modified
answer first, because that is what Cmd+V will actually send), and fall back to 9 with a single
stderr warning if any of that fails.

The same scan answers for any letter or digit (`keycode_for`): the menu bar app's Use Original
shortcut registers the key that types its letter, so Control-Command-Z is the key that types Z on
an AZERTY or Dvorak layout too.

Once a window of the app has had the keyboard, macOS takes the question for the layout on the main
thread only: it ends the app when another thread asks. A paste runs on another thread, and so does
the key listener. So the app reads the layout on its main thread, again and again (`keep`), and the
others get what it read last. A `sayso run` in a terminal has no window. There every thread may ask,
one at a time.

The ctypes setup lives inside the default lookup, so importing this module costs nothing and
works on a machine with no Carbon framework at all (Linux CI, a test run).
"""
from __future__ import annotations

import functools
import sys
import threading
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

KVK_ANSI_V = 9  # the V key on an ANSI keyboard; the fallback and the overwhelmingly common answer

# Where each letter and digit sits on an ANSI keyboard (the kVK_ANSI_ constants): the key tried
# first for that character, and the answer when the layout cannot be read.
ANSI_KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": KVK_ANSI_V,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20,
    "4": 21, "6": 22, "5": 23, "9": 25, "7": 26, "8": 28, "0": 29, "o": 31, "u": 32, "i": 34,
    "p": 35, "l": 37, "j": 38, "k": 40, "n": 45, "m": 46,
}

# UCKeyTranslate arguments that never vary for this question.
_KEY_ACTION_DOWN = 3  # kUCKeyActionDisplay: what the key shows, with no dead-key state carried in
_KEYBOARD_TYPE = 3  # a sane constant type; the V key does not move between keyboard types
_CMD_MODIFIER = 0x01  # cmdKey >> 8, the form UCKeyTranslate wants
_NO_MODIFIER = 0x00
_MAX_KEYCODE = 128
_CF_STRING_ENCODING_UTF8 = 0x08000100

WARNING_TEMPLATE = ("paste keycode: could not resolve Cmd+V on input source {source}; "
                    "using ANSI keycode {keycode}")

# Cmd shortcuts are matched against the ASCII-capable layout, not the active one. With Hindi
# INSCRIPT (or any non-Latin source) active, the active layout has no `v` at all, but macOS still
# sends Cmd+V to whatever key makes `v` on the ASCII-capable layout. Ask that one first, and the
# plain current layout only when the system has no ASCII-capable answer.
SOURCE_GETTERS = ("TISCopyCurrentASCIICapableKeyboardLayoutInputSource",
                  "TISCopyCurrentKeyboardLayoutInputSource")

Lookup = Callable[[], Tuple[str, Optional[int]]]


@dataclass(frozen=True)
class KeycodeResolution:
    """The answer for one paste: which input source was asked, and what it said."""

    source_name: str
    keycode: int
    fallback_used: bool


@dataclass(frozen=True)
class Layout:
    """The layout that Command shortcuts are matched against, as macOS gave it: the name of its input
    source, the type of the keyboard, and the data `UCKeyTranslate` reads (None when there is none)."""

    name: str
    keyboard_type: int
    data: bytes | None


_kept: Layout | None = None   # what the app's main thread read last
_asking = threading.Lock()    # two threads that ask at the same moment also end the app


def keep() -> None:
    """Read the layout for the threads that may not ask for it. For the main thread of the app, before
    anything else and then with every tick: it takes a few microseconds, and a switch of the
    layout is picked up."""
    global _kept
    try:
        with _asking:
            _kept = _read_layout()
    except Exception as e:  # noqa: BLE001 - no layout means the ANSI key, not an app that ends
        _kept = Layout(f"unknown ({type(e).__name__})", 0, None)


def layout() -> Layout:
    """The layout now, or the one the app's main thread read last when another of its threads asks."""
    if _kept is not None and threading.current_thread() is not threading.main_thread():
        return _kept
    with _asking:
        return _read_layout()


_warned = False


def warn_once(message: str) -> None:
    """Print `message` to stderr at most once per process.

    Resolution runs on every paste, so an input source that cannot answer would otherwise
    print a line per dictation forever. One line is a finding; a hundred is noise.
    """
    global _warned
    if _warned:
        return
    _warned = True
    try:
        print(message, file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001 - a closed stderr must never break a paste
        pass


def reset_warn_once() -> None:
    """Forget that the warning was printed. For tests only."""
    global _warned
    _warned = False


def fallback_resolution(source_name: str) -> KeycodeResolution:
    """The ANSI answer, plus the one warning that says we are guessing."""
    warn_once(WARNING_TEMPLATE.format(source=source_name, keycode=KVK_ANSI_V))
    return KeycodeResolution(source_name, KVK_ANSI_V, True)


def _pick_source(carbon, cf, getters, layout_data_key):
    """Walk `getters` and return `(source, layout_data)` for the first source that has layout data.

    A source with no `kTISPropertyUnicodeKeyLayoutData` (an IME keeps none) is released and the
    next getter tried. If none has data, the first non-null source comes back with `None` data so
    the caller can still name it in the warning. Later getters are never called once one answers.
    The caller releases whichever source it gets back."""
    fallback = None
    for getter in getters:
        source = getattr(carbon, getter)()
        if not source:
            continue
        data = carbon.TISGetInputSourceProperty(source, layout_data_key)
        if data:
            if fallback is not None:
                cf.CFRelease(fallback)
            return source, data
        if fallback is None:
            fallback = source
        else:
            cf.CFRelease(source)
    return fallback, None


@functools.cache
def _frameworks():
    """Carbon and CoreFoundation, with the types of what is called in them, and the names of the two
    properties of an input source that are read: its layout and what it is called. All of it is looked
    up once: finding a name in Carbon takes a hundred times as long as the question itself."""
    import ctypes

    carbon = ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/Carbon.framework/Carbon")
    cf = ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

    for getter in SOURCE_GETTERS:
        getattr(carbon, getter).restype = ctypes.c_void_p
    carbon.TISGetInputSourceProperty.restype = ctypes.c_void_p
    carbon.TISGetInputSourceProperty.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    carbon.LMGetKbdType.restype = ctypes.c_uint8
    carbon.UCKeyTranslate.restype = ctypes.c_int32
    # The last four are UniCharCount, which is UInt32, not a machine word: declaring them
    # c_ulong passes 8 bytes where Carbon reads 4, and reads the length back out of the wrong
    # half. It happens to work on a little-endian machine with a zeroed variable, which is the
    # worst kind of bug to leave in place.
    carbon.UCKeyTranslate.argtypes = [
        ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint16)]
    cf.CFDataGetBytePtr.restype = ctypes.c_void_p
    cf.CFDataGetBytePtr.argtypes = [ctypes.c_void_p]
    cf.CFDataGetLength.restype = ctypes.c_long
    cf.CFDataGetLength.argtypes = [ctypes.c_void_p]
    cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long,
                                      ctypes.c_uint32]
    cf.CFStringGetCString.restype = ctypes.c_bool
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    return (carbon, cf, ctypes.c_void_p.in_dll(carbon, "kTISPropertyUnicodeKeyLayoutData"),
            ctypes.c_void_p.in_dll(carbon, "kTISPropertyLocalizedName"))


def _read_layout() -> Layout:
    """Ask Carbon. The data is None when neither the ASCII-capable layout nor the current one has a
    `kTISPropertyUnicodeKeyLayoutData`. Raises if the frameworks are not there at all."""
    import ctypes

    carbon, cf, layout_data_key, name_key = _frameworks()
    source, data = _pick_source(carbon, cf, SOURCE_GETTERS, layout_data_key)
    if not source:
        return Layout("unknown", carbon.LMGetKbdType(), None)
    try:
        name_ref = carbon.TISGetInputSourceProperty(source, name_key)
        buf = ctypes.create_string_buffer(256)
        name = ""
        if name_ref and cf.CFStringGetCString(name_ref, buf, 256, _CF_STRING_ENCODING_UTF8):
            name = buf.value.decode("utf-8", errors="replace")
        start = cf.CFDataGetBytePtr(data) if data else None
        return Layout(name or "unknown", carbon.LMGetKbdType(),
                      ctypes.string_at(start, cf.CFDataGetLength(data)) if start else None)
    finally:
        cf.CFRelease(source)


def _carbon_lookup(char: str = "v") -> tuple[str, int | None]:
    """The name of the keyboard layout and the keycode that types `char` on it (a lower-case letter
    or digit; `v` for the paste).

    Returns `(name, None)` when the layout has no data or no keycode in range produces `char`. Raises
    if the frameworks are not there at all, which the caller turns into the same fallback.
    """
    import ctypes

    seen = layout()
    if not seen.data:
        return seen.name, None
    carbon = _frameworks()[0]
    dead_keys = ctypes.c_uint32(0)
    length = ctypes.c_uint32(0)  # UniCharCount
    chars = (ctypes.c_uint16 * 4)()
    # The ANSI key first (9 for `v`): on the many layouts where more than one key can yield
    # the character, the ANSI one is the one a user means by "Cmd+V". Then the rest,
    # ascending.
    first = ANSI_KEYCODES.get(char, KVK_ANSI_V)
    candidates = [first] + [vk for vk in range(_MAX_KEYCODE) if vk != first]
    for keycode in candidates:
        # Command first: on a layout where Cmd remaps the key (Cmd+Dvorak-Qwerty does
        # exactly this) the Command-modified answer is the one Cmd+V will actually send.
        for modifiers in (_CMD_MODIFIER, _NO_MODIFIER):
            dead_keys.value = 0
            status = carbon.UCKeyTranslate(
                seen.data, keycode, _KEY_ACTION_DOWN, modifiers, _KEYBOARD_TYPE, 0,
                ctypes.byref(dead_keys), 4, ctypes.byref(length), chars)
            if status == 0 and length.value == 1 and chars[0] == ord(char):
                return seen.name, keycode
    return seen.name, None


def resolve_paste_keycode(lookup: Lookup | None = None) -> KeycodeResolution:
    """Resolve the Cmd+V keycode for the active input source, never raising.

    `lookup()` returns `(source name, keycode or None)` and defaults to the Carbon probe.
    Anything that goes wrong (no keycode found, no layout data, no Carbon at all) becomes
    the ANSI fallback plus one warning, because a paste that guesses 9 is far better than a
    paste that raises.
    """
    lookup = lookup or _carbon_lookup
    try:
        name, keycode = lookup()
    except Exception as e:  # noqa: BLE001 - a dead probe must not take the paste with it
        return fallback_resolution(f"unknown ({type(e).__name__})")
    name = name or "unknown"
    if keycode is None:
        return fallback_resolution(name)
    return KeycodeResolution(name, int(keycode), False)


def keycode_for(char: str, lookup: Callable[[str], Tuple[str, Optional[int]]] | None = None) -> int:
    """The keycode that types `char` (a letter or digit) on the layout macOS matches shortcuts
    against, as `resolve_paste_keycode` finds the V key. Its ANSI keycode when the layout cannot
    say, with no warning: a shortcut on the ANSI key is the usual answer anyway. Raises KeyError
    for a character with no ANSI key, which no setting allows."""
    char = char.lower()
    fallback = ANSI_KEYCODES[char]
    try:
        _name, keycode = (lookup or _carbon_lookup)(char)
    except Exception:  # noqa: BLE001 - a dead probe means the ANSI key
        return fallback
    return fallback if keycode is None else int(keycode)
