from contextlib import contextmanager

import pytest

from sayso import keylayout, status
from sayso.inject import (
    TRANSIENT_TYPES,
    Injector,
    MacPasteboard,
    PynputPaster,
    Snapshot,
    focused_text_field,
    judge_focus,
)
from sayso.keylayout import KeycodeResolution


class FakeClipboard:
    """A clipboard with every type, a change count, and the marker types it was written with."""

    def __init__(self, items=({"public.utf8-plain-text": b"old stuff"},), counts=True):
        self.items = list(items)
        self.count = 7
        self.counts = counts
        self.writes = []
        self.restores = 0
        self.snapshots = 0

    @property
    def text(self):
        return self.items[0].get("public.utf8-plain-text", b"").decode() if self.items else ""

    def snapshot(self):
        self.snapshots += 1
        return Snapshot(tuple(dict(i) for i in self.items))

    def write_text(self, text, transient):
        self.items = [{"public.utf8-plain-text": text.encode()}]
        self.count += 1
        self.writes.append((text, transient))
        return self.count if self.counts else None

    def change_count(self):
        return self.count if self.counts else None

    def restore(self, snap):
        self.items = [dict(i) for i in snap.items]
        self.count += 1
        self.restores += 1

    def user_copies(self, text):
        self.items = [{"public.utf8-plain-text": text.encode()}]
        self.count += 1


class FakePaster:
    def __init__(self, clipboard):
        self.clipboard = clipboard
        self.pasted = []

    def paste(self):
        self.pasted.append(self.clipboard.text)


class FakeScheduler:
    """Holds the restore instead of starting a timer; `run()` fires what is due."""

    def __init__(self):
        self.pending = []

    def __call__(self, seconds, fn):
        handle = type("H", (), {"cancelled": False})()
        handle.cancel = lambda: setattr(handle, "cancelled", True)
        self.pending.append((seconds, fn, handle))
        return handle

    def run(self):
        due, self.pending = self.pending, []
        for _, fn, handle in due:
            if not handle.cancelled:
                fn()


def injector(cb, focus=None, restore=True, delay_ms=750, paster=None):
    sched = FakeScheduler()
    inj = Injector(cb, paster or FakePaster(cb), restore_clipboard=restore,
                   paste_delay_ms=delay_ms, focus=focus, schedule=sched)
    return inj, sched


RICH = ({"public.utf8-plain-text": b"UPI id", "public.rtf": b"{\\rtf1 UPI id}"},
        {"public.png": b"\x89PNG..."})


def test_inject_pastes_then_restores_every_type_after_the_delay():
    cb = FakeClipboard(RICH)
    inj, sched = injector(cb)
    assert inj.inject("नया text") == status.PASTED
    assert inj.paster.pasted == ["नया text"]
    assert cb.writes == [("नया text", True)]   # marked so clipboard managers skip it
    assert [s for s, _, _ in sched.pending] == [0.75]
    assert cb.text == "नया text"                # nothing put back until the app has read it
    sched.run()
    assert cb.items == list(RICH)               # both items, every type


def test_the_restore_never_waits_on_the_dictation():
    """The old code slept the delay inside inject(), on every dictation's latency."""
    cb = FakeClipboard()
    inj, sched = injector(cb)
    inj.inject("hi")
    assert cb.restores == 0 and len(sched.pending) == 1


def test_a_copy_made_after_the_paste_is_never_overwritten():
    cb = FakeClipboard()
    inj, sched = injector(cb)
    inj.inject("dictated")
    cb.user_copies("something the user just copied")
    sched.run()
    assert cb.text == "something the user just copied" and cb.restores == 0


def test_a_second_paste_before_the_restore_keeps_the_users_original():
    cb = FakeClipboard()
    inj, sched = injector(cb)
    inj.inject("first")
    inj.inject("second")
    assert cb.snapshots == 1                    # the second did not snapshot "first"
    sched.run()
    assert cb.text == "old stuff" and cb.restores == 1


def test_without_restore_the_text_stays_on_the_clipboard_unmarked_and_nothing_is_scheduled():
    cb = FakeClipboard()
    inj, sched = injector(cb, restore=False)
    assert inj.inject("hi") == status.PASTED
    assert cb.text == "hi" and cb.writes == [("hi", False)]
    assert cb.snapshots == 0 and sched.pending == []


def test_with_no_text_field_the_dictation_is_kept_on_the_clipboard():
    cb = FakeClipboard()
    inj, sched = injector(cb, focus=lambda: False)
    assert inj.inject("kept") == status.COPIED_NO_FIELD
    assert inj.paster.pasted == ["kept"]        # Cmd+V still goes out, in case the app takes it
    assert cb.writes == [("kept", False)]       # unmarked: it is the user's clipboard now
    assert sched.pending == [] and cb.text == "kept"


@pytest.mark.parametrize("answer", [True, None])
def test_a_field_or_an_unknown_answer_pastes_and_restores(answer):
    cb = FakeClipboard()
    inj, sched = injector(cb, focus=lambda: answer)
    assert inj.inject("x") == status.PASTED
    sched.run()
    assert cb.text == "old stuff"


def test_a_focus_check_that_raises_counts_as_unknown():
    def boom():
        raise RuntimeError("AX")

    cb = FakeClipboard()
    inj, _ = injector(cb, focus=boom)
    assert inj.inject("x") == status.PASTED


def test_inject_empty_text_does_nothing():
    cb = FakeClipboard()
    inj, sched = injector(cb)
    assert inj.inject("   ") is None
    assert inj.paster.pasted == [] and cb.writes == [] and sched.pending == []


def test_a_failed_paste_leaves_the_dictation_on_the_clipboard():
    """Cmd+V could not be sent: the dictation on the clipboard is how the user gets it back."""
    cb = FakeClipboard()

    class Boom:
        def paste(self):
            raise RuntimeError("no accessibility")

    inj, sched = injector(cb, paster=Boom())
    with pytest.raises(RuntimeError):
        inj.inject("x")
    assert cb.text == "x" and sched.pending == []


def test_flush_puts_a_waiting_restore_back_at_once():
    cb = FakeClipboard()
    inj, sched = injector(cb)
    inj.inject("x")
    inj.flush()
    assert cb.text == "old stuff"
    sched.run()                                 # the timer was cancelled: no second restore
    assert cb.restores == 1
    inj.flush()                                 # nothing waiting: a no-op


def test_a_clipboard_too_big_to_keep_is_not_restored():
    cb = FakeClipboard()
    cb.snapshot = lambda: None
    inj, sched = injector(cb)
    assert inj.inject("x") == status.PASTED
    assert cb.writes == [("x", False)] and sched.pending == []


def test_a_clipboard_without_a_change_count_always_restores():
    cb = FakeClipboard(counts=False)
    inj, sched = injector(cb)
    inj.inject("x")
    sched.run()
    assert cb.text == "old stuff"


# ---- the focus judgement -------------------------------------------------------------------------

@pytest.mark.parametrize("role,selection,settable,expected", [
    ("AXTextField", False, False, True),
    ("AXTextArea", False, False, True),
    ("AXComboBox", False, False, True),
    ("AXSearchField", False, False, True),
    ("AXWebArea", False, False, True),        # browser content: often not described, so yes
    ("AXGroup", True, False, True),           # a contenteditable that has a selection
    ("AXCell", False, True, True),
    ("AXList", False, False, False),          # a Finder list
    ("AXButton", False, False, False),
    (None, False, False, False),
])
def test_judge_focus(role, selection, settable, expected):
    assert judge_focus(role, selection, settable) is expected


def test_focused_text_field_is_unknown_without_the_framework(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "ApplicationServices", None)
    assert focused_text_field() is None


# ---- the real pasteboard, on a fake NSPasteboard ------------------------------------------------

class FakeItem:
    def __init__(self, data=None):
        self.data = dict(data or {})

    @classmethod
    def alloc(cls):
        return cls

    @classmethod
    def init(cls):
        return cls()

    def types(self):
        return list(self.data)

    def dataForType_(self, kind):
        return self.data.get(kind)

    def setData_forType_(self, data, kind):
        self.data[kind] = bytes(data)

    def setString_forType_(self, text, kind):
        self.data[kind] = text.encode()


class FakeBoard:
    def __init__(self, items):
        self.items = [FakeItem(i) for i in items]
        self.count = 1

    def pasteboardItems(self):
        return self.items

    def changeCount(self):
        return self.count

    def clearContents(self):
        self.items = []
        self.count += 1

    def writeObjects_(self, objects):
        self.items = list(objects)


@pytest.fixture
def fake_appkit(monkeypatch):
    import sys
    import types

    appkit = types.ModuleType("AppKit")
    appkit.NSPasteboardItem = FakeItem
    appkit.NSPasteboardTypeString = "public.utf8-plain-text"
    foundation = types.ModuleType("Foundation")
    foundation.NSData = type("NSData", (), {
        "data": staticmethod(lambda: b""),
        "dataWithBytes_length_": staticmethod(lambda raw, n: bytes(raw[:n]))})
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setitem(sys.modules, "Foundation", foundation)


def test_mac_pasteboard_snapshots_writes_marked_text_and_restores(fake_appkit):
    board = FakeBoard(RICH)
    pb = MacPasteboard(board)
    snap = pb.snapshot()
    assert snap.items == RICH
    count = pb.write_text("dictated", transient=True)
    assert count == pb.change_count()
    kinds = set(board.items[0].data)
    assert "public.utf8-plain-text" in kinds and set(TRANSIENT_TYPES) <= kinds
    pb.restore(snap)
    assert [i.data for i in board.items] == list(RICH)


def test_mac_pasteboard_writes_unmarked_text_when_asked(fake_appkit):
    board = FakeBoard(())
    MacPasteboard(board).write_text("kept", transient=False)
    assert board.items[0].data == {"public.utf8-plain-text": b"kept"}


def test_mac_pasteboard_gives_up_on_a_huge_clipboard(fake_appkit, monkeypatch):
    from sayso import inject as inject_mod

    monkeypatch.setattr(inject_mod, "SNAPSHOT_MAX_BYTES", 4)
    assert MacPasteboard(FakeBoard(({"public.png": b"12345"},))).snapshot() is None


def test_mac_pasteboard_restores_an_empty_clipboard_as_empty(fake_appkit):
    board = FakeBoard(())
    pb = MacPasteboard(board)
    snap = pb.snapshot()
    pb.write_text("x", transient=True)
    pb.restore(snap)
    assert board.items == []


def fake_controller(events):
    class FakeController:
        @contextmanager
        def pressed(self, *keys):
            events.append(("hold", keys))
            yield
            events.append(("lift", keys))

        def press(self, key):
            events.append(("press", key))

        def release(self, key):
            events.append(("release", key))

    return FakeController


@pytest.fixture
def keys(monkeypatch):
    """Capture what the paster would send, and let no real key event out."""
    import pynput.keyboard as kbmod

    events = []
    monkeypatch.setattr(kbmod, "Controller", fake_controller(events))
    keylayout.reset_warn_once()
    yield events
    keylayout.reset_warn_once()


def test_pynput_paster_sends_cmd_plus_virtual_keycode_9(keys):
    import pynput.keyboard as kbmod

    PynputPaster(resolve_keycode=lambda: KeycodeResolution("ABC - India", 9, False)).paste()
    assert keys[0] == ("hold", (kbmod.Key.cmd,))
    assert keys[1] == ("press", kbmod.KeyCode.from_vk(9))
    assert keys[2] == ("release", kbmod.KeyCode.from_vk(9))
    assert keys[1][1] != kbmod.KeyCode.from_char("v")  # layout-dependent lookup is the bug


def test_pynput_paster_sends_whatever_keycode_the_layout_resolved(keys):
    """On Dvorak the V key is not keycode 9, and Cmd+9 would paste nothing."""
    import pynput.keyboard as kbmod

    PynputPaster(resolve_keycode=lambda: KeycodeResolution("Dvorak", 47, False)).paste()
    assert keys[1] == ("press", kbmod.KeyCode.from_vk(47))
    assert keys[2] == ("release", kbmod.KeyCode.from_vk(47))
    assert keys[1][1] != kbmod.KeyCode.from_char("v")


def test_a_resolver_that_raises_still_pastes_with_9_and_warns_once(keys, capsys):
    import pynput.keyboard as kbmod

    def boom():
        raise RuntimeError("TIS said no")

    paster = PynputPaster(resolve_keycode=boom)
    paster.paste()
    paster.paste()
    presses = [e for e in keys if e[0] == "press"]
    assert presses == [("press", kbmod.KeyCode.from_vk(9))] * 2
    assert capsys.readouterr().err.count("paste keycode:") == 1


def test_the_keycode_is_resolved_on_every_paste_not_once(keys):
    """So switching input source mid-session is picked up without a restart."""
    import pynput.keyboard as kbmod

    answers = [KeycodeResolution("U.S.", 9, False), KeycodeResolution("Dvorak", 47, False)]
    paster = PynputPaster(resolve_keycode=lambda: answers.pop(0))
    paster.paste()
    paster.paste()
    assert [e[1] for e in keys if e[0] == "press"] == [
        kbmod.KeyCode.from_vk(9), kbmod.KeyCode.from_vk(47)]


def test_the_default_paster_resolves_through_carbon():
    from sayso.keylayout import resolve_paste_keycode

    assert PynputPaster()._resolve_keycode is resolve_paste_keycode
