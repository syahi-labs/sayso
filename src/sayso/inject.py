"""Put text at the cursor. Clipboard plus Cmd+V is the only Unicode-safe route on macOS.

The clipboard belongs to the user, so a paste borrows it and gives it back:

1. Take a snapshot of everything on the clipboard, every item and every type (text, rich text,
   images, files). No snapshot is taken (and so nothing is put back later) when the clipboard is
   larger than `SNAPSHOT_MAX_BYTES`, when it holds a password manager's copy (an item marked
   concealed or transient, see `SENSITIVE_TYPES`: its data is never even read, and putting it back
   would look like a fresh copy and defeat the manager's own clearing), or when reading it fails.
2. Write the dictation, marked with the nspasteboard.org types that tell clipboard managers
   (Raycast, Maccy, Paste and the like) not to record it: transient, concealed, auto-generated.
   Every dictation is marked, whether or not it is put back later. The write is for this Mac
   only, so Universal Clipboard does not offer it to the user's other devices.
3. Send Cmd+V.
4. Put the snapshot back `paste_delay_ms` later, on a timer, off the dictation's critical path.
   The app the text went to reads the clipboard when it handles Cmd+V on its own main thread,
   which a busy app (an Electron app, a Java app) can take a few hundred milliseconds to get to;
   putting the old clipboard back before that would paste the old clipboard. The default, 750
   ms, is generous for that and costs the dictation nothing, because nobody waits for it. If
   anything else wrote to the clipboard in the meantime (the user copied something), the restore
   is skipped: the newer copy wins.

Three cases keep the dictation on the clipboard instead of putting the old one back:

- Remote desktops and virtual machines (`REMOTE_APPS`, matched on the front app's bundle id at
  paste time, as a prefix, so one entry covers a vendor's builds and versions). Their clients
  copy the Mac's clipboard to the remote side on their own schedule, so a restore could reach
  the remote machine before it has read the dictation, and it would paste the user's previous
  clipboard instead. No fixed delay is long enough for every network,
  so none is guessed at.
- No text field has the keyboard focus, and Accessibility says so with certainty: the focused
  element is known and is clearly not a text input (a list, a button). Cmd+V is still sent, in
  case the app takes a paste anyway, and `inject` returns `status.COPIED_NO_FIELD` so the app can
  say "Copied. Press Command-V to paste". Anything less certain (no answer in time, an app that
  builds no Accessibility tree, such as many Electron apps and GPU terminals, an error) is
  "unknown" and pastes and restores as usual, so a wrong guess never costs the user their
  clipboard.
- macOS would drop Cmd+V, because it allows Sayso for chosen apps only, or not at all (from macOS
  27.3 on, see `access.before_paste`). None is sent then, the app in front is asked nothing, and
  `inject` returns one of `status.REFUSED`, so the app can say why and what to do about it.

A failed paste (Cmd+V could not be sent) also leaves the dictation on the clipboard. A paste made
while an earlier restore is still waiting reuses that restore's snapshot, unless the clipboard
changed in between; a no-field paste in that window keeps the new dictation, and the user's
older clipboard is not put back.

`Injector.copy` is the no-field case without the Cmd+V: Use Original (original.py) calls it when
it cannot be sure its paste is still where it put it, so it changes nothing in the app. For its
swap, Use Original passes `send_if` to `inject`: it has checked the field itself, so the focus
question is not asked, and `send_if()` is asked instead, after the clipboard is written and right
before Cmd+V. When it says no, no Cmd+V is sent and the text stays on the clipboard as a no-field
paste leaves it; `inject` then returns `status.COPIED_NO_FIELD`, which for a swap always means
that no keystroke went out. Whether macOS allows the paste is asked before all that, so nothing
comes between that last look and Cmd+V. To know where a paste ended, Use Original takes
`paste_start`: where the focused element's selection started, from the range the focus question
reads anyway."""
from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable

from . import access, pynput_layout, status
from .keylayout import KVK_ANSI_V, KeycodeResolution, fallback_resolution, resolve_paste_keycode

__all__ = ["KVK_ANSI_V", "MacClipboard", "MacPasteboard", "PynputPaster", "Injector", "Focus",
           "Snapshot", "focused_text_field", "front_app_bundle_id", "judge_focus",
           "make_clipboard"]

# The nspasteboard.org markers. Transient: do not record this at all. Concealed: sensitive, do not
# show it. Auto-generated: not something the user copied. Managers that know them skip the item.
TRANSIENT_TYPES = ("org.nspasteboard.TransientType", "org.nspasteboard.ConcealedType",
                   "org.nspasteboard.AutoGeneratedType")
# A clipboard holding any of these is a password manager's (or another app's) short-lived copy.
# It is never read into a snapshot and never put back.
SENSITIVE_TYPES = frozenset({"org.nspasteboard.ConcealedType", "org.nspasteboard.TransientType"})

# NSPasteboardContentsCurrentHostOnly: keep a write off Universal Clipboard.
CURRENT_HOST_ONLY = 1

# Remote-desktop, screen-sharing and virtual-machine clients. With one of these in front the
# restore is skipped and the dictation stays on the clipboard (see the module notes). Each entry
# is a lower-case bundle id prefix: it matches that id and any id under it (`com.microsoft.rdc`
# matches `com.microsoft.rdc.mac` and `com.microsoft.rdc.macos`), so a vendor's App Store build,
# direct build and new major version need no entry of their own. A starting set: an app missing
# from it only means its restore runs as for any other app. Add to it here.
REMOTE_APPS = (
    "com.apple.screensharing",               # Screen Sharing
    "com.apple.remotedesktop",               # Apple Remote Desktop
    "com.microsoft.rdc",                     # Microsoft Remote Desktop 8 and 10, Windows App
    "com.citrix.receiver.icaviewer.mac",     # Citrix Viewer
    "com.vmware.fusion",                     # VMware Fusion
    "com.parallels.desktop",                 # Parallels Desktop
    "com.utmapp.utm",                        # UTM
    "org.virtualbox.app.virtualboxvm",       # VirtualBox
    "com.realvnc.vncviewer",                 # RealVNC Viewer
    "com.teamviewer.teamviewer",             # TeamViewer
    "com.philandro.anydesk",                 # AnyDesk
    "com.p5sys.jump",                        # Jump Desktop
    "tv.parsec",                             # Parsec
    "com.lemonmojo.royaltsx",                # Royal TSX
    "com.nomachine",                         # NoMachine
)


def is_remote_app(bundle_id: str | None) -> bool:
    """True when `bundle_id` is one of `REMOTE_APPS` or sits under one. Case does not matter."""
    if not bundle_id:
        return False
    bid = str(bundle_id).lower()
    return any(bid == p or bid.startswith(p + ".") for p in REMOTE_APPS)


# A clipboard bigger than this (a large image, say) is not copied into memory; it is not put back
# after the paste either. Reading every type of a big copy can also make the app that owns it
# render each one, which would hold up the paste.
SNAPSHOT_MAX_BYTES = 64 * 1024 * 1024

# How long the Accessibility focus question may take before it counts as "unknown". A responsive
# app answers in a few milliseconds; a hung one must not hold the paste.
FOCUS_TIMEOUT_S = 0.2

# Roles that are text input whatever else they say about themselves.
TEXT_ROLES = frozenset({"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField",
                        "AXSecureTextField"})
# Browser content. Whether a field inside it has focus is often not exposed, so it counts as one.
WEB_ROLES = frozenset({"AXWebArea"})
# Roles that are clearly not a place to type, and so the only evidence strong enough for "no text
# field". Containers (a window, a group, a scroll area) are left out on purpose: an app that
# builds no Accessibility tree reports its whole window as focused, typing area included.
NON_TEXT_ROLES = frozenset({"AXList", "AXOutline", "AXBrowser", "AXImage", "AXButton",
                            "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXSlider",
                            "AXMenuItem", "AXMenuButton", "AXDisclosureTriangle"})


@dataclass(frozen=True)
class Snapshot:
    """What the clipboard held: one dict per item, uniform type identifier to bytes."""

    items: tuple[dict, ...]


@dataclass(frozen=True)
class Focus:
    """What the focus question found. `text_field`: True, False, or None for unknown (see
    `judge_focus`). `start`: where the element's selected range starts, in UTF-16 units, when it
    reported one and its role is not a password field; a number, never the text. `pid`: the
    process the element belongs to, a number too (see `pasted_in.app_of`)."""

    text_field: bool | None
    start: int | None = None
    pid: int | None = None


def judge_focus(role: str | None, has_selection: bool, value_settable: bool) -> bool | None:
    """Does the focused element take typed text? True, False, or None for unknown.

    False only on strong evidence: a role that is clearly not text input, with no text selection
    and no settable value. Everything else that is not clearly text is unknown, and unknown
    pastes and restores as usual. A wrong "no" would cost the user's clipboard (it is not put
    back) and, once the app shows "Copied. Press Command-V to paste", a second paste; a wrong
    "unknown" costs nothing beyond the old behaviour."""
    if role in TEXT_ROLES or role in WEB_ROLES or has_selection or value_settable:
        return True
    if role in NON_TEXT_ROLES:
        return False
    return None


def focused_text_field(allowed: str | None = None) -> Focus | None:
    """Whether the focused element takes text (`Focus.text_field`: True, False when it clearly
    does not, None when that cannot be known), and where its selection starts. None when nothing
    could be read (no Accessibility grant, no focused element reported, no answer within
    FOCUS_TIMEOUT_S, any error). Stops at the first read that does not succeed, so a slow app
    costs at most one timeout. `allowed` is `access.status()` when the caller has just asked for it:
    macOS is not asked again.

    Reads only the element's role, its text selection range (where it starts is kept, as a
    number, for Use Original), whether its value can be set, and the number of the process it
    belongs to (for the name of the app on the recording bar); never its text. Never asks for a
    permission and never shows a prompt."""
    try:
        from ApplicationServices import (
            AXUIElementCopyAttributeValue,
            AXUIElementCreateSystemWide,
            AXUIElementIsAttributeSettable,
            AXUIElementSetMessagingTimeout,
            kAXErrorAttributeUnsupported,
            kAXErrorNoValue,
            kAXErrorSuccess,
        )

        if (allowed or access.status()) != access.FULL:
            return None
        system = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(system, FOCUS_TIMEOUT_S)
        err, element = AXUIElementCopyAttributeValue(system, "AXFocusedUIElement", None)
        if err != kAXErrorSuccess or element is None:
            return None  # includes "no focused element": an app with no tree reports that too
        err, role = AXUIElementCopyAttributeValue(element, "AXRole", None)
        if err != kAXErrorSuccess or role is None:
            return None
        # "Not supported" and "no value" are answers (this element has no selection, or its
        # value cannot be set); a timeout or any other error is not.
        answered = (kAXErrorSuccess, kAXErrorNoValue, kAXErrorAttributeUnsupported)
        err, selection = AXUIElementCopyAttributeValue(element, "AXSelectedTextRange", None)
        if err not in answered:
            return None
        has_selection = err == kAXErrorSuccess
        secure = str(role) == "AXSecureTextField"   # a password field: where it starts is not kept
        start = _range_start(selection) if has_selection and not secure else None
        err, settable = AXUIElementIsAttributeSettable(element, "AXValue", None)
        if err not in answered:
            return None
        value_settable = err == kAXErrorSuccess and bool(settable)
        return Focus(judge_focus(str(role), has_selection, value_settable), start,
                     process_of(element))
    except Exception:  # noqa: BLE001 - a question that cannot be answered is "unknown"
        return None


def _range_start(selection) -> int | None:
    """Where an AXSelectedTextRange value starts, or None. Unpacks the value already read, in
    this process: it asks the app nothing more and cannot wait."""
    try:
        from ApplicationServices import AXValueGetValue, kAXValueCFRangeType

        ok, rng = AXValueGetValue(selection, kAXValueCFRangeType, None)
        if not ok or rng is None:
            return None
        start = getattr(rng, "location", None)
        start = int(rng[0] if start is None else start)
        return start if start >= 0 else None
    except Exception:  # noqa: BLE001 - not known: Use Original then only copies
        return None


def process_of(element) -> int | None:
    """The process an element belongs to, or None. macOS keeps the number in the element: this
    asks the app nothing and cannot wait."""
    try:
        from ApplicationServices import AXUIElementGetPid, kAXErrorSuccess

        err, pid = AXUIElementGetPid(element, None)
        return int(pid) if err == kAXErrorSuccess and pid > 0 else None
    except Exception:  # noqa: BLE001 - not known: the bar then names no app
        return None


def front_app_bundle_id() -> str | None:
    """The front app's bundle id, read only to check it against REMOTE_APPS (and, for Use
    Original, against original.TERMINAL_APPS), or None. Never stored, logged or sent anywhere."""
    try:
        from .styles import frontmost_bundle_id

        return frontmost_bundle_id()
    except Exception:  # noqa: BLE001 - unknown: restore as usual
        return None


# Control, Option, Shift and Command as CGEvent flags: the keys a person can still be holding from
# a shortcut. Caps Lock (it stays on with no key held) and Fn are not among them.
HELD_MODIFIER_FLAGS = 0x00040000 | 0x00080000 | 0x00020000 | 0x00100000


def held_modifiers() -> int:
    """Which of Control, Option, Shift and Command are held down on the keyboard right now, as
    CGEvent flags; 0 when none are, or when that cannot be read. A Command-V sent while the
    person still holds Control and Command from a shortcut could reach the app as another
    shortcut, so Use Original waits for this to be 0 first. Reads key state only, never a key."""
    try:
        from Quartz import CGEventSourceFlagsState, kCGEventSourceStateHIDSystemState

        return int(CGEventSourceFlagsState(kCGEventSourceStateHIDSystemState)) & HELD_MODIFIER_FLAGS
    except Exception:  # noqa: BLE001 - unknown: treated as nothing held
        return 0


class MacClipboard:
    """Text only, through pbcopy and pbpaste. Used by `sayso last`, and for the paste when AppKit
    cannot be loaded (a source run without PyObjC). It has no change count and cannot mark what it
    writes, so it never takes a snapshot: the dictation stays on the clipboard, as it always did,
    and a copy the user makes meanwhile can never be overwritten by a restore."""

    def read(self) -> str:
        r = subprocess.run(["pbpaste"], capture_output=True, check=False)
        return r.stdout.decode("utf-8", errors="replace")

    def write(self, text: str) -> None:
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)

    def snapshot(self) -> Snapshot | None:
        return None

    def write_text(self, text: str, transient: bool) -> int | None:
        self.write(text)
        return None

    def change_count(self) -> int | None:
        return None

    def restore(self, snap: Snapshot) -> None:
        data = snap.items[0].get("public.utf8-plain-text", b"") if snap.items else b""
        self.write(data.decode("utf-8", errors="replace"))


class MacPasteboard:
    """The general NSPasteboard, every item and every type."""

    def __init__(self, board=None) -> None:
        self._board_obj = board

    def _board(self):
        if self._board_obj is None:
            from AppKit import NSPasteboard

            self._board_obj = NSPasteboard.generalPasteboard()
        return self._board_obj

    def change_count(self) -> int | None:
        return int(self._board().changeCount())

    def snapshot(self) -> Snapshot | None:
        """None when nothing should be put back: a password manager's copy (its data is never
        read), or a clipboard too big to keep (see SNAPSHOT_MAX_BYTES; sizes are checked before
        any data is copied)."""
        items = list(self._board().pasteboardItems() or ())
        kinds = [[str(kind) for kind in (item.types() or ())] for item in items]
        if any(SENSITIVE_TYPES.intersection(k) for k in kinds):
            return None
        kept_items: list[dict] = []
        total = 0
        for item, item_kinds in zip(items, kinds):
            kept: dict = {}
            for kind in item_kinds:
                data = item.dataForType_(kind)
                if data is None:
                    continue
                length = data.length() if hasattr(data, "length") else len(data)
                total += int(length)
                if total > SNAPSHOT_MAX_BYTES:
                    return None
                kept[kind] = bytes(data)
            if kept:
                kept_items.append(kept)
        return Snapshot(tuple(kept_items))

    @staticmethod
    def _clear_for_this_mac(board) -> None:
        """Empty the clipboard for a write that stays on this Mac (not offered to other devices
        through Universal Clipboard). Falls back to a plain clear where that is not available."""
        prepare = getattr(board, "prepareForNewContentsWithOptions_", None)
        if prepare is not None:
            prepare(CURRENT_HOST_ONLY)
        else:
            board.clearContents()

    def write_text(self, text: str, transient: bool) -> int | None:
        from AppKit import NSPasteboardItem, NSPasteboardTypeString
        from Foundation import NSData

        board = self._board()
        self._clear_for_this_mac(board)
        item = NSPasteboardItem.alloc().init()
        item.setString_forType_(text, NSPasteboardTypeString)
        if transient:
            for kind in TRANSIENT_TYPES:
                item.setData_forType_(NSData.data(), kind)
        board.writeObjects_([item])
        return int(board.changeCount())

    def restore(self, snap: Snapshot) -> None:
        from AppKit import NSPasteboardItem
        from Foundation import NSData

        board = self._board()
        self._clear_for_this_mac(board)
        objects = []
        for kept in snap.items:
            item = NSPasteboardItem.alloc().init()
            for kind, raw in kept.items():
                item.setData_forType_(NSData.dataWithBytes_length_(raw, len(raw)), kind)
            objects.append(item)
        if objects:
            board.writeObjects_(objects)


def make_clipboard():
    """The full clipboard when AppKit loads, else the text-only one."""
    try:
        import AppKit  # noqa: F401
    except Exception:  # noqa: BLE001 - no PyObjC: text only, as before
        return MacClipboard()
    return MacPasteboard()


class PynputPaster:
    """Send Cmd+V by virtual keycode, resolved against the active input source.

    KeyCode.from_char("v") asks pynput to ask the CURRENT input source which key produces
    "v". With a Devanagari (or any non-Latin) input source active there is no such key, so
    pynput posts a wrong or empty keycode and Cmd+V silently never fires. We resolve the
    keycode ourselves through Carbon instead, which also gets Dvorak and AZERTY right where
    the old hardcoded 9 did not, and falls back to 9 when the layout cannot answer.

    Resolution happens on every paste, not once at start-up: it is a scan of 128 keycodes in
    microseconds, and it means switching input source mid-session just works. (In the app it scans the
    layout that its main thread read last, a fifth of a second ago at most: `keylayout.keep`.)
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

        pynput_layout.install()   # `Controller()` asks for the layout too
        v_key = KeyCode.from_vk(self._resolution().keycode)
        kb = Controller()
        with kb.pressed(Key.cmd):
            kb.press(v_key)
            kb.release(v_key)


def _timer(seconds: float, fn: Callable[[], None]):
    timer = threading.Timer(seconds, fn)
    timer.daemon = True
    timer.start()
    return timer


class _PendingRestore:
    def __init__(self, snapshot: Snapshot, count: int | None) -> None:
        self.snapshot, self.count = snapshot, count
        self.handle = None

    def cancel(self) -> None:
        cancel = getattr(self.handle, "cancel", None)
        if cancel is not None:
            try:
                cancel()
            except Exception:  # noqa: BLE001
                pass


# What `inject` returns for a paste that macOS would drop, by what `allowed` answered.
REFUSALS = {access.LIMITED: status.COPIED_LIMITED, access.MISSING: status.COPIED_NOT_ALLOWED}


class Injector:
    """`inject` returns `status.PASTED` or one of `status.ON_CLIPBOARD`, or None for empty text.

    `allowed` answers whether macOS lets Sayso paste (`access.before_paste`: one of `access.status`,
    or None for not asked); None means never ask. It is asked once for each paste, before anything
    else, and its answer is never kept for the next one: the person can change it at any time.
    `focus` answers whether a text field has the keyboard focus (a `Focus`, or just True, False,
    or None for unknown); None means never ask. It gets the answer of `allowed` when there is one,
    so that it need not ask macOS the same again. `front_app` answers the front app's bundle id
    (checked against REMOTE_APPS); None means never ask. `schedule(seconds, fn)` runs the
    restore later; it returns a handle with `cancel()`. All are injected so the tests touch no
    clipboard, read no app and start no timer. `last_snapshot_ms` is how long the last snapshot
    took (None when none was taken), for the history record: it is the one clipboard step on the
    paste's path. `paste_start` is where the focused element's selection started when the focus
    question was asked (`Focus.start`), set once Cmd+V went out and nothing after it raised,
    and None otherwise, for the caller to take: a paste ends that far plus its own length, which
    is all Use Original needs to know. `on_paste`, when the app sets it, is told once Command-V
    went out into a new place: it gets the process the text field belonged to when the focus
    question was asked, None when that is not known. It is called on the way of the paste, so it
    must not wait for anything."""

    def __init__(self, clipboard, paster, restore_clipboard: bool, paste_delay_ms: int,
                 focus: Callable[[], Focus | bool | None] | None = None,
                 schedule: Callable[[float, Callable[[], None]], object] | None = None,
                 front_app: Callable[[], str | None] | None = None,
                 clock: Callable[[], float] = time.perf_counter,
                 allowed: Callable[[], str | None] | None = None) -> None:
        self.clipboard, self.paster = clipboard, paster
        self.restore_clipboard = restore_clipboard
        self.paste_delay_ms = paste_delay_ms
        self._allowed = allowed
        self._focus = focus
        self._front_app = front_app
        self._schedule = schedule or _timer
        self._clock = clock
        self._lock = threading.Lock()
        self._pending: _PendingRestore | None = None
        self.last_snapshot_ms: float | None = None
        self.paste_start: int | None = None
        self.on_paste: Callable[[int | None], None] | None = None

    def _ask_allowed(self) -> str | None:
        if self._allowed is None:
            return None
        try:
            return self._allowed()
        except Exception:  # noqa: BLE001 - a question that failed is not a no: paste as usual
            return None

    def _field(self, allowed: str | None) -> Focus:
        """The focus question's answer; a plain True, False or None from `focus` is the field
        answer alone."""
        if self._focus is None:
            return Focus(None)
        try:
            answer = self._focus(allowed) if allowed else self._focus()
        except Exception:  # noqa: BLE001 - unknown, so paste as usual
            return Focus(None)
        return answer if isinstance(answer, Focus) else Focus(answer)

    def _remote_in_front(self) -> bool:
        if self._front_app is None:
            return False
        try:
            bundle = self._front_app()
        except Exception:  # noqa: BLE001 - unknown: restore as usual
            return False
        return is_remote_app(bundle)

    def _snapshot(self, pending: _PendingRestore | None) -> Snapshot | None:
        """What to put back after this paste, or None for nothing.

        A restore still waiting from the dictation before holds the user's own clipboard (the
        clipboard itself holds that dictation), so it is reused, unless the clipboard changed
        since that paste: then the user copied something, and that is what to keep. A read that
        fails means no restore; it never fails the paste."""
        try:
            if pending is not None:
                now = self.clipboard.change_count()
                if pending.count is None or now is None or now == pending.count:
                    return pending.snapshot
            t0 = self._clock()
            snap = self.clipboard.snapshot()
            self.last_snapshot_ms = round((self._clock() - t0) * 1000.0, 1)
            return snap
        except Exception:  # noqa: BLE001
            return None

    def inject(self, text: str, *, send_if: Callable[[], bool] | None = None) -> str | None:
        """Paste `text`, or leave it on the clipboard and say why (`status.REFUSED`) when macOS would
        drop Cmd+V. `send_if`, for a caller that has checked the field itself (Use
        Original's swap), replaces the focus question: it is asked right before Cmd+V, and
        anything but True (or an error) sends nothing, keeps `text` on the clipboard, puts
        nothing back and returns `status.COPIED_NO_FIELD`. Known limit: the focus question, and
        so `paste_start`, comes before the clipboard snapshot and write, so a click that moves
        the selection in that moment makes the recorded paste end wrong, which matters only if
        the caret is then put exactly there within half a second with the same words just
        before it; closing it would take a request after Cmd+V or an early text read, and this
        design rules out both."""
        if not text.strip():
            return None
        self.paste_start = None
        allowed = self._ask_allowed()
        if allowed in REFUSALS:
            self._leave_on_clipboard(text)
            return REFUSALS[allowed]
        focus = self._field(allowed) if send_if is None else Focus(None)
        keep = focus.text_field is False
        # Whether this paste puts the user's clipboard back afterwards (the setting
        # `restore_clipboard` allows it; a no-field paste or a remote app in front does not).
        put_back = self.restore_clipboard and not keep and not self._remote_in_front()
        with self._lock:
            self.last_snapshot_ms = None   # this paste's timing, written under the same lock
            pending, self._pending = self._pending, None
            if pending is not None:
                pending.cancel()
            previous = self._snapshot(pending) if put_back else None
            try:
                # Always marked, so clipboard managers skip it whether or not it is put back.
                count = self.clipboard.write_text(text, transient=True)
            except BaseException:
                # The clipboard may already be empty: give the user's copy back before failing.
                if previous is not None:
                    try:
                        self.clipboard.restore(previous)
                    except Exception:  # noqa: BLE001 - the write failure is the one to report
                        pass
                raise
            if send_if is not None and not self._may_send(send_if):
                # No Cmd+V: the text stays on the clipboard, and the user's copy (still waiting
                # or just taken) is not put back over it.
                return status.COPIED_NO_FIELD
            # Raises when Cmd+V cannot be sent; the dictation then stays on the clipboard,
            # which is the way to get it back.
            self.paster.paste()
            if previous is not None:
                waiting = _PendingRestore(previous, count)
                self._pending = waiting
                waiting.handle = self._schedule(self.paste_delay_ms / 1000.0,
                                                lambda: self._restore(waiting))
            self.paste_start = focus.start   # only once Command-V went out and nothing raised
        if self.on_paste is not None and send_if is None and not keep:
            try:
                self.on_paste(focus.pid)
            except Exception:  # noqa: BLE001 - the text is in the app; nothing else matters here
                pass
        return status.COPIED_NO_FIELD if keep else status.PASTED

    @staticmethod
    def _may_send(send_if: Callable[[], bool]) -> bool:
        try:
            return send_if() is True
        except Exception:  # noqa: BLE001 - not certain: no Cmd+V
            return False

    def copy(self, text: str) -> str | None:
        """Leave `text` on the clipboard for the user to paste, and send no Cmd+V: exactly what a
        paste does when no text field has the focus, minus the keystroke. Returns
        `status.COPIED_NO_FIELD`, or None for empty text."""
        if not text.strip():
            return None
        self._leave_on_clipboard(text)
        return status.COPIED_NO_FIELD

    def _leave_on_clipboard(self, text: str) -> None:
        """Marked like every dictation, for this Mac only. A restore still waiting is dropped, as a
        no-field paste drops it: the clipboard now holds what the user asked for."""
        with self._lock:
            self.last_snapshot_ms = None
            pending, self._pending = self._pending, None
            if pending is not None:
                pending.cancel()
            self.clipboard.write_text(text, transient=True)

    def _restore(self, restore: _PendingRestore) -> None:
        with self._lock:
            if self._pending is not restore:
                return  # a later paste took it over, or flush() already ran it
            self._pending = None
            self._put_back(restore)

    def _put_back(self, restore: _PendingRestore) -> None:
        try:
            now = self.clipboard.change_count()
            if restore.count is not None and now is not None and now != restore.count:
                return  # something else was copied after the paste: the newer copy wins
            self.clipboard.restore(restore.snapshot)
        except Exception:  # noqa: BLE001 - a missed restore must not break anything else
            pass

    def settled(self) -> bool:
        """False while the old clipboard waits to be put back: the app in front may not have read
        the text of the last paste yet, so this is no moment for `flush`."""
        with self._lock:
            return self._pending is None

    def flush(self) -> None:
        """Put a waiting restore back now. For shutdown, so quitting right after a dictation
        does not leave the dictation where the user's clipboard was."""
        with self._lock:
            restore, self._pending = self._pending, None
            if restore is None:
                return
            restore.cancel()
            self._put_back(restore)
