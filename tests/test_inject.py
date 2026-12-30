import sys
from contextlib import contextmanager

import pytest

from fakes import FakeTrust
from sayso import access, keylayout, status
from sayso.inject import (
    TRANSIENT_TYPES,
    Focus,
    Injector,
    MacPasteboard,
    PynputPaster,
    Snapshot,
    focused_text_field,
    judge_focus,
)
from sayso.inject import held_modifiers as real_held_modifiers   # conftest stands in for it later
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


def injector(cb, focus=None, restore=True, delay_ms=750, paster=None, allowed=None):
    sched = FakeScheduler()
    inj = Injector(cb, paster or FakePaster(cb), restore_clipboard=restore,
                   paste_delay_ms=delay_ms, focus=focus, schedule=sched, allowed=allowed)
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


def test_without_restore_the_text_stays_on_the_clipboard_marked_and_nothing_is_scheduled():
    cb = FakeClipboard()
    inj, sched = injector(cb, restore=False)
    assert inj.inject("hi") == status.PASTED
    assert cb.text == "hi" and cb.writes == [("hi", True)]
    assert cb.snapshots == 0 and sched.pending == []


def test_with_no_text_field_the_dictation_is_kept_on_the_clipboard():
    cb = FakeClipboard()
    inj, sched = injector(cb, focus=lambda: False)
    assert inj.inject("kept") == status.COPIED_NO_FIELD
    assert inj.paster.pasted == ["kept"]        # Cmd+V still goes out, in case the app takes it
    assert cb.writes == [("kept", True)]        # marked: clipboard managers still skip it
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


def test_a_paste_is_settled_once_the_old_clipboard_is_back():
    """The app in front reads the clipboard a moment after Command-V. To end Sayso before that would
    put the old text there first, and that text would be pasted."""
    cb = FakeClipboard()
    inj, sched = injector(cb)
    assert inj.settled()
    inj.inject("dictated")
    assert not inj.settled() and cb.text == "dictated"
    sched.run()
    assert inj.settled() and cb.text == "old stuff"
    inj.inject("once more")
    inj.flush()
    assert inj.settled()
    never, _ = injector(FakeClipboard(), restore=False)     # the text stays on the clipboard
    never.inject("dictated")
    assert never.settled()


def test_a_clipboard_too_big_to_keep_is_not_restored():
    cb = FakeClipboard()
    cb.snapshot = lambda: None
    inj, sched = injector(cb)
    assert inj.inject("x") == status.PASTED
    assert cb.writes == [("x", True)] and sched.pending == []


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
    ("AXList", True, False, True),            # a list that reports a text selection: text
    (None, False, False, None),               # nothing known
    ("AXWindow", False, False, None),         # an app with no tree reports its window: unknown
    ("AXGroup", False, False, None),
    ("AXScrollArea", False, False, None),
    ("AXUnknown", False, False, None),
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


# ---- a paste that macOS would drop (27.3 and later) -------------------------------------------


REFUSED = pytest.mark.parametrize("state, code", [
    (access.LIMITED, status.COPIED_LIMITED), (access.MISSING, status.COPIED_NOT_ALLOWED)])


def real_keys(monkeypatch, state):
    """A Mac that answers `state`, and the real paster on the `keys` that go nowhere."""
    mac = FakeTrust(state)
    monkeypatch.setitem(sys.modules, "ApplicationServices", mac)
    return mac, PynputPaster(resolve_keycode=lambda: KeycodeResolution("U.S.", 9, False))


@REFUSED
def test_the_text_is_copied_and_no_key_goes_out(keys, macos, monkeypatch, state, code):
    """macOS 27.3 would drop Command-V without a word, and put_back would then take the text away."""
    macos(27, 3)
    mac, paster = real_keys(monkeypatch, state)
    cb = FakeClipboard()

    def nobody(*_args):
        pytest.fail("a paste that is refused asks the app in front nothing")

    inj, sched = injector(cb, focus=nobody, paster=paster, allowed=access.before_paste)
    inj._front_app = nobody
    inj.on_paste = nobody
    assert inj.inject("Meera ko kal call karna.") == code
    assert keys == [] and cb.writes == [("Meera ko kal call karna.", True)]
    assert sched.pending == [] and cb.snapshots == 0 and inj.paste_start is None
    # Use Original's swap: its last look at the field is not asked either.
    assert inj.inject("Meera ko kal phone karna.", send_if=nobody) == code
    assert keys == [] and cb.text == "Meera ko kal phone karna."
    # Nothing of the answer is kept: the next paste asks again.
    mac.state, inj._focus, inj._front_app, inj.on_paste = access.FULL, None, None, None
    assert inj.inject("Kal milte hain.") == status.PASTED and len(keys) == 4


@REFUSED
def test_a_restore_that_waits_does_not_take_the_copied_text_away(state, code):
    cb, answers = FakeClipboard(), [access.FULL, state]
    inj, sched = injector(cb, allowed=lambda: answers.pop(0))
    assert inj.inject("first") == status.PASTED and inj.last_snapshot_ms is not None
    assert inj.inject("second") == code
    sched.run()
    assert cb.text == "second" and cb.restores == 0 and inj.paster.pasted == ["first"]
    # The history line of the second does not get the time that the first took to read the clipboard.
    assert inj.last_snapshot_ms is None


def test_the_permission_is_asked_once_and_the_focus_question_gets_the_answer():
    asked = []

    def allowed():
        asked.append("allowed")
        return access.FULL

    inj, _ = injector(FakeClipboard(), allowed=allowed,
                      focus=lambda *told: asked.append(("focus", *told)) or Focus(True, 4))
    assert inj.inject("Kal milte hain.") == status.PASTED and inj.paste_start == 4
    assert asked == ["allowed", ("focus", access.FULL)]


def test_a_paste_asks_macos_once_and_nothing_between_the_last_look_at_the_field_and_the_key(
        keys, macos, monkeypatch):
    macos(27, 3)
    mac, paster = real_keys(monkeypatch, access.FULL)
    inj, _ = injector(FakeClipboard(), paster=paster, allowed=access.before_paste)
    assert inj.inject("Kal milte hain.") == status.PASTED
    assert mac.asked == [access._for_every_app()] and len(keys) == 4
    # Use Original's swap: `send_if` is its last look.
    assert inj.inject("Kal milte hain.", send_if=lambda: mac.asked.clear() or True) == status.PASTED
    assert mac.asked == [] and len(keys) == 8


def test_a_question_about_the_permission_that_fails_does_not_stop_a_paste():
    def fails():
        raise RuntimeError("no answer")

    asked = []
    inj, _ = injector(FakeClipboard(), allowed=fails, focus=lambda *told: asked.append(told))
    assert inj.inject("Kal milte hain.") == status.PASTED
    assert asked == [()]   # it finds out by itself, as without the question


@pytest.mark.parametrize("version", [(0, 0), (26, 0), (27, 2)])
def test_before_27_3_a_paste_goes_out_and_macos_is_asked_nothing(keys, macos, monkeypatch, version):
    """A permission that is missing never stopped a paste there, and still does not."""
    macos(*version)
    mac, paster = real_keys(monkeypatch, access.MISSING)
    inj, _ = injector(FakeClipboard(), paster=paster, allowed=access.before_paste)
    assert inj.inject("Kal milte hain.") == status.PASTED
    assert len(keys) == 4 and mac.asked == []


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


# ---- round 1 review -------------------------------------------------------------------------------

def fake_ax(monkeypatch, *, trusted=True, focused=(0, "el"), role=(0, "AXTextArea"),
            selection=(0, "range"), settable=(0, True), unpack=None, pid=None, limited=False):
    """A fake ApplicationServices. Each answer is (error, value); 0 is success. `unpack`: what
    AXValueGetValue makes of the selection, as (ok, range); None leaves it out, as a framework
    that cannot unpack one. `pid`: what AXUIElementGetPid answers, None to leave it out too."""
    import types

    ax = types.ModuleType("ApplicationServices")
    ax.kAXErrorSuccess, ax.kAXErrorNoValue, ax.kAXErrorAttributeUnsupported = 0, -25212, -25205
    ax.kAXErrorCannotComplete = -25204
    reads = []
    answers = {"AXFocusedUIElement": focused, "AXRole": role, "AXSelectedTextRange": selection}

    def copy(element, attribute, _):
        reads.append(attribute)
        return answers[attribute]

    def is_settable(element, attribute, _):
        reads.append("settable:" + attribute)
        return settable

    ax.AXIsProcessTrusted = lambda: trusted
    ax.AXIsProcessTrustedWithOptions = lambda _options: trusted and not limited
    ax.AXUIElementCreateSystemWide = lambda: "system"
    ax.AXUIElementSetMessagingTimeout = lambda element, seconds: None
    ax.AXUIElementCopyAttributeValue = copy
    ax.AXUIElementIsAttributeSettable = is_settable
    if unpack is not None:
        ax.kAXValueCFRangeType = 4

        def get_value(value, kind, _):
            reads.append("unpack")   # in this process: not a question to the app
            assert value == selection[1] and kind == 4
            return unpack

        ax.AXValueGetValue = get_value
    if pid is not None:
        ax.AXUIElementGetPid = lambda element, _: pid
    monkeypatch.setitem(sys.modules, "ApplicationServices", ax)
    return reads


TIMEOUT = (-25204, None)      # kAXErrorCannotComplete: no answer within the messaging timeout
NO_VALUE = (-25212, None)
UNSUPPORTED = (-25205, None)


def test_a_text_area_is_a_field(monkeypatch):
    fake_ax(monkeypatch)
    assert focused_text_field() == Focus(True)


def test_a_finder_style_list_with_nothing_editable_is_no_field(monkeypatch):
    fake_ax(monkeypatch, role=(0, "AXList"), selection=UNSUPPORTED, settable=(0, False))
    assert focused_text_field() == Focus(False)


def test_an_electron_style_window_with_no_tree_is_unknown(monkeypatch):
    """Review C1: an app that builds no Accessibility tree reports its window (or a bare group)
    as focused, with no selection and no settable value. That is not evidence of no field."""
    fake_ax(monkeypatch, role=(0, "AXWindow"), selection=NO_VALUE, settable=(0, False))
    assert focused_text_field() == Focus(None)
    fake_ax(monkeypatch, role=(0, "AXGroup"), selection=UNSUPPORTED, settable=UNSUPPORTED)
    assert focused_text_field() == Focus(None)


def test_no_focused_element_reported_is_unknown(monkeypatch):
    fake_ax(monkeypatch, focused=NO_VALUE)
    assert focused_text_field() is None


@pytest.mark.parametrize("where", ["focused", "role", "selection", "settable"])
def test_a_read_that_times_out_is_unknown_and_stops_there(monkeypatch, where):
    """Review C1: every read timing out used to add up to "no field"."""
    answers = dict(role=(0, "AXList"), selection=UNSUPPORTED, settable=(0, False))
    answers[where] = TIMEOUT
    reads = fake_ax(monkeypatch, **answers)
    assert focused_text_field() is None
    order = ["AXFocusedUIElement", "AXRole", "AXSelectedTextRange", "settable:AXValue"]
    stop = ["focused", "role", "selection", "settable"].index(where)
    assert reads == order[:stop + 1]                 # at most one timeout is ever paid


def test_an_untrusted_process_is_unknown(monkeypatch):
    reads = fake_ax(monkeypatch, trusted=False)
    assert focused_text_field() is None and reads == []


def test_allowed_for_chosen_apps_only_no_app_is_asked(monkeypatch, macos):
    """macOS 27.3 could show the person a question for the app then. This one never may."""
    macos(27, 3)
    reads = fake_ax(monkeypatch, limited=True)
    assert focused_text_field() is None and reads == []
    assert focused_text_field(access.LIMITED) is None and reads == []
    fake_ax(monkeypatch)
    assert focused_text_field() == Focus(True)


def test_a_caller_that_has_just_asked_for_the_permission_gives_the_answer(monkeypatch, macos):
    macos(27, 3)
    fake_ax(monkeypatch)

    def again(*_args):
        pytest.fail("asked macOS the same again")

    monkeypatch.setattr(access, "status", again)
    assert focused_text_field(access.FULL) == Focus(True)


class Range:
    """What PyObjC makes of a CFRange."""

    def __init__(self, location, length):
        self.location, self.length = location, length


def test_where_the_selection_starts_comes_from_the_range_already_read(monkeypatch):
    """Use Original's paste end: the start of the range the focus question reads anyway. Taking
    it out of that value asks the app nothing more: the same four reads, in the same order."""
    reads = fake_ax(monkeypatch, unpack=(True, Range(42, 0)))
    assert focused_text_field() == Focus(True, 42)
    assert reads == ["AXFocusedUIElement", "AXRole", "AXSelectedTextRange", "unpack",
                     "settable:AXValue"]
    fake_ax(monkeypatch, unpack=(True, (7, 3)))   # a selection: where it starts
    assert focused_text_field() == Focus(True, 7)


@pytest.mark.parametrize("answers", [
    dict(role=(0, "AXSecureTextField")),          # a password field: not even where it starts
    dict(selection=NO_VALUE),                     # no range: nothing to unpack
    dict(unpack=(False, Range(42, 0))),           # a value that is not a range
    dict(unpack=(True, Range(-1, 0))),
])
def test_no_start_is_kept_for_a_password_field_or_without_a_range(monkeypatch, answers):
    answers = {"unpack": (True, Range(42, 0)), **answers}
    reads = fake_ax(monkeypatch, **answers)
    assert focused_text_field().start is None
    if "role" in answers:
        assert "unpack" not in reads   # a password field's range is not even unpacked


def test_a_framework_that_cannot_unpack_the_range_keeps_no_start(monkeypatch):
    fake_ax(monkeypatch)   # no AXValueGetValue
    assert focused_text_field() == Focus(True, None)


def test_the_process_of_the_field_is_part_of_the_answer_and_asks_the_app_nothing_more(monkeypatch):
    """For "Pasted in Mail" on the recording bar: the number of the process the field belongs to.
    macOS keeps it in the element itself, so the app gets the same four questions as before."""
    reads = fake_ax(monkeypatch, unpack=(True, Range(42, 0)), pid=(0, 4321))
    assert focused_text_field() == Focus(True, 42, 4321)
    assert reads == ["AXFocusedUIElement", "AXRole", "AXSelectedTextRange", "unpack",
                     "settable:AXValue"]
    fake_ax(monkeypatch, role=(0, "AXWindow"), selection=NO_VALUE, settable=(0, False),
            pid=(0, 77))
    assert focused_text_field() == Focus(None, None, 77)   # not known to be text: still its app


@pytest.mark.parametrize("pid", [None, (-25204, 0), (-25204, 4321), (0, 0), (0, -1), (0, None)])
def test_without_a_process_number_the_answer_about_the_field_stands(monkeypatch, pid):
    fake_ax(monkeypatch, pid=pid)
    assert focused_text_field() == Focus(True)


def test_a_password_managers_copy_is_never_put_back():
    """Review C2: putting a concealed copy back would look like a fresh copy and defeat the
    manager's own clearing. The dictation replaces it, and nothing is restored."""
    cb = FakeClipboard(({"public.utf8-plain-text": b"hunter2",
                         "org.nspasteboard.ConcealedType": b""},))
    cb.snapshot = lambda: None if any("org.nspasteboard.ConcealedType" in i for i in cb.items) \
        else Snapshot(tuple(cb.items))
    inj, sched = injector(cb)
    assert inj.inject("dictated") == status.PASTED
    assert sched.pending == [] and cb.text == "dictated"


@pytest.mark.parametrize("marker", ["org.nspasteboard.ConcealedType",
                                    "org.nspasteboard.TransientType"])
def test_mac_pasteboard_never_reads_a_sensitive_copy(fake_appkit, marker):
    board = FakeBoard(({"public.utf8-plain-text": b"hunter2", marker: b""},))
    reads = []
    board.items[0].dataForType_ = lambda kind: reads.append(kind)
    assert MacPasteboard(board).snapshot() is None
    assert reads == []                               # the secret was never copied into memory


def test_a_snapshot_that_fails_never_fails_the_paste():
    """Validator L2."""
    cb = FakeClipboard()

    def boom():
        raise RuntimeError("the owning app did not answer")

    cb.snapshot = boom
    inj, sched = injector(cb)
    assert inj.inject("x") == status.PASTED
    assert inj.paster.pasted == ["x"] and sched.pending == []


def test_a_second_paste_after_a_copy_keeps_the_new_copy():
    """Review S5: the second paste used to reuse the first snapshot and lose the copy."""
    cb = FakeClipboard()
    inj, sched = injector(cb)
    inj.inject("first")
    cb.user_copies("copied in between")
    inj.inject("second")
    sched.run()
    assert cb.text == "copied in between"


def test_a_write_that_fails_puts_the_users_clipboard_back_first():
    """Review N10."""
    cb = FakeClipboard()
    real_write = cb.write_text

    def half_write(text, transient):
        cb.items = []                                # cleared, then the write fails
        raise RuntimeError("pasteboard")

    cb.write_text = half_write
    inj, _ = injector(cb)
    with pytest.raises(RuntimeError):
        inj.inject("x")
    assert cb.text == "old stuff"
    cb.write_text = real_write


def test_with_a_remote_desktop_in_front_the_dictation_stays():
    """Review S10: a remote client syncs the clipboard on its own schedule, so a restore could
    reach the remote machine before the dictation does."""
    cb = FakeClipboard()
    sched = FakeScheduler()
    inj = Injector(cb, FakePaster(cb), restore_clipboard=True, paste_delay_ms=750,
                   schedule=sched, front_app=lambda: "com.microsoft.rdc.macos")
    assert inj.inject("x") == status.PASTED
    assert sched.pending == [] and cb.snapshots == 0 and cb.writes == [("x", True)]


@pytest.mark.parametrize("bundle", [
    "com.apple.RemoteDesktop",                 # Apple Remote Desktop
    "com.microsoft.rdc.mac",                   # Microsoft Remote Desktop 8
    "com.microsoft.rdc.macos",                 # Microsoft Remote Desktop 10, Windows App
    "com.p5sys.jump.mac.viewer",               # Jump Desktop
    "tv.parsec.www",                           # Parsec
    "com.lemonmojo.RoyalTSX.App",              # Royal TSX
    "com.nomachine.nxplayer",                  # NoMachine
])
def test_the_remote_list_covers_the_common_clients(bundle):
    """Review N14 / validator N4: entries are prefixes, so a vendor's other builds match too."""
    from sayso.inject import is_remote_app

    assert is_remote_app(bundle)


@pytest.mark.parametrize("bundle", ["com.microsoft.rdcx", "tv.parsecfake", "com.apple.notes",
                                    "", None])
def test_a_prefix_only_matches_whole_id_parts(bundle):
    from sayso.inject import is_remote_app

    assert not is_remote_app(bundle)


def test_the_snapshot_timing_is_reset_and_written_under_the_injector_lock():
    """Review N17: the reset happened before the lock, relying on the session to serialise."""
    cb = FakeClipboard()
    inj = Injector(cb, FakePaster(cb), restore_clipboard=False, paste_delay_ms=750,
                   schedule=FakeScheduler())
    inj.last_snapshot_ms = 9.0
    seen = []

    class SpyLock:
        def __enter__(self):
            seen.append(("enter", inj.last_snapshot_ms))

        def __exit__(self, *exc):
            seen.append(("exit", inj.last_snapshot_ms))

    inj._lock = SpyLock()
    inj.inject("x")
    assert seen == [("enter", 9.0), ("exit", None)]


@pytest.mark.parametrize("bundle", ["com.apple.Notes", None])
def test_any_other_front_app_restores(bundle):
    cb = FakeClipboard()
    sched = FakeScheduler()
    inj = Injector(cb, FakePaster(cb), restore_clipboard=True, paste_delay_ms=750,
                   schedule=sched, front_app=lambda: bundle)
    inj.inject("x")
    assert len(sched.pending) == 1


def test_the_snapshot_time_is_kept_for_history():
    cb = FakeClipboard()
    ticks = iter([1.000, 1.004])
    inj = Injector(cb, FakePaster(cb), restore_clipboard=True, paste_delay_ms=750,
                   schedule=FakeScheduler(), clock=lambda: next(ticks))
    inj.inject("x")
    assert inj.last_snapshot_ms == pytest.approx(4.0)
    inj.restore_clipboard = False
    inj.inject("y")
    assert inj.last_snapshot_ms is None


class SizedData(bytes):
    """NSData-like: reports its size before anything copies it."""
    copies = 0

    def length(self):
        return len(self)

    def __bytes__(self):
        SizedData.copies += 1
        return memoryview(self).tobytes()


def test_the_size_cap_is_checked_before_any_data_is_copied(fake_appkit, monkeypatch):
    """Review S6."""
    from sayso import inject as inject_mod

    monkeypatch.setattr(inject_mod, "SNAPSHOT_MAX_BYTES", 4)
    board = FakeBoard(({"public.png": b"12345"},))
    board.items[0].dataForType_ = lambda kind: SizedData(b"12345")
    SizedData.copies = 0
    assert MacPasteboard(board).snapshot() is None
    assert SizedData.copies == 0


def test_writes_stay_on_this_mac(fake_appkit):
    """Review S8: prepareForNewContentsWithOptions_(current host only) keeps the dictation and
    the restore off Universal Clipboard."""
    board = FakeBoard(RICH)
    calls = []
    board.prepareForNewContentsWithOptions_ = lambda option: (calls.append(option),
                                                              board.clearContents())
    pb = MacPasteboard(board)
    snap = pb.snapshot()
    pb.write_text("x", transient=True)
    pb.restore(snap)
    assert calls == [1, 1]


def test_the_text_only_fallback_never_restores():
    """Review N9 / validator N2: with no change count it could overwrite a copy the user made."""
    from sayso.inject import MacClipboard

    assert MacClipboard().snapshot() is None


# ---- Use Original's copy, and the keys held down -------------------------------------------------

def test_copy_leaves_the_text_on_the_clipboard_marked_and_sends_no_command_v():
    cb = FakeClipboard()
    inj, sched = injector(cb)
    assert inj.copy("umm meera ko call karna") == status.COPIED_NO_FIELD
    assert inj.paster.pasted == [] and cb.writes == [("umm meera ko call karna", True)]
    assert cb.snapshots == 0 and sched.pending == [] and cb.restores == 0


def test_copy_drops_a_restore_still_waiting_as_a_no_field_paste_does():
    # No change count: only the cancel itself keeps the restore from putting "old stuff" back.
    cb = FakeClipboard(counts=False)
    inj, sched = injector(cb)
    inj.inject("Meera ko call karna.")
    (_, _, handle), = sched.pending
    inj.copy("umm meera ko call karna")
    assert handle.cancelled
    sched.run()   # the restore timer was cancelled: the original stays for Command-V
    assert cb.text == "umm meera ko call karna" and cb.restores == 0


@pytest.mark.parametrize("answer", [False, None, 1])
def test_a_swap_whose_last_look_says_no_sends_no_command_v_and_leaves_the_text(answer):
    """Use Original's `send_if` is asked once the clipboard holds the text, right before Cmd+V.
    Anything but True: no Cmd+V, the text stays for the person to paste, nothing is put back,
    and COPIED_NO_FIELD then means that no keystroke went out."""
    cb = FakeClipboard()
    inj, sched = injector(cb, focus=lambda: True)
    seen = []
    outcome = inj.inject("umm meera ko call karna", send_if=lambda: seen.append(cb.text) or answer)
    assert outcome == status.COPIED_NO_FIELD
    assert seen == ["umm meera ko call karna"]   # asked after the write
    assert inj.paster.pasted == [] and cb.writes == [("umm meera ko call karna", True)]
    assert sched.pending == [] and cb.text == "umm meera ko call karna"


def test_a_last_look_that_raises_counts_as_no():
    def broken():
        raise RuntimeError("accessibility")

    cb = FakeClipboard()
    inj, sched = injector(cb)
    assert inj.inject("umm meera", send_if=broken) == status.COPIED_NO_FIELD
    assert inj.paster.pasted == [] and sched.pending == []


def test_a_swap_that_may_go_on_pastes_and_restores_and_asks_no_focus_question():
    asked = []
    cb = FakeClipboard()
    inj, sched = injector(cb, focus=lambda: asked.append("focus") or False)
    assert inj.inject("umm meera", send_if=lambda: True) == status.PASTED
    assert asked == []   # the caller checked the field itself
    assert inj.paster.pasted == ["umm meera"]
    sched.run()
    assert cb.text == "old stuff"


def test_a_swap_that_says_no_drops_a_restore_still_waiting():
    cb = FakeClipboard(counts=False)
    inj, sched = injector(cb)
    inj.inject("Meera ko call karna.")
    (_, _, handle), = sched.pending
    assert inj.inject("umm meera", send_if=lambda: False) == status.COPIED_NO_FIELD
    assert handle.cancelled
    sched.run()
    assert cb.text == "umm meera" and cb.restores == 0
    assert inj.paster.pasted == ["Meera ko call karna."]   # the dictation's own Cmd+V only


def test_copy_of_blank_text_does_nothing():
    cb = FakeClipboard()
    inj, _ = injector(cb)
    assert inj.copy("  \n") is None and cb.writes == []


# ---- where a paste began, for Use Original ------------------------------------------------------

@pytest.mark.parametrize("restore", [True, False], ids=["restore-on", "restore-off"])
def test_a_paste_keeps_where_the_selection_began_once_command_v_went_out(restore):
    cb = FakeClipboard()
    inj, _ = injector(cb, focus=lambda: Focus(True, 9), restore=restore)
    assert inj.paste_start is None
    assert inj.inject("Meera ko call karna.") == status.PASTED
    assert inj.paste_start == 9


@pytest.mark.parametrize("answer", [True, None, Focus(None), Focus(True)])
def test_a_focus_answer_with_no_start_keeps_none(answer):
    cb = FakeClipboard()
    inj, _ = injector(cb, focus=lambda: answer)
    assert inj.inject("Meera ko call karna.") == status.PASTED
    assert inj.paste_start is None


def test_each_paste_starts_with_no_start_kept():
    """A paste that cannot tell where it began never leaves the last one's start behind."""
    cb = FakeClipboard()
    answers = iter([Focus(True, 9), Focus(None), Focus(True, 9), Focus(False)])
    inj, _ = injector(cb, focus=lambda: next(answers))
    inj.inject("Meera ko call karna.")
    inj.inject("Kavya ko bolo.")
    assert inj.paste_start is None
    inj.inject("Meera ko call karna.")
    assert inj.inject("Kal milte hain.") == status.COPIED_NO_FIELD   # a selection means a field
    assert inj.paste_start is None


def test_a_command_v_that_could_not_be_sent_keeps_no_start():
    class Broken(FakePaster):
        def paste(self):
            raise RuntimeError("no event tap")

    cb = FakeClipboard()
    inj, _ = injector(cb, focus=lambda: Focus(True, 9), paster=Broken(cb))
    inj.paste_start = 4
    with pytest.raises(RuntimeError):
        inj.inject("Meera ko call karna.")
    assert inj.paste_start is None


def test_a_restore_that_cannot_be_scheduled_keeps_no_start():
    """Command-V went out, then the restore's timer could not start: `inject` raises, so the
    session never takes the start, and none may be left on the injector."""
    def no_thread(seconds, fn):
        raise RuntimeError("can't start new thread")

    cb = FakeClipboard()
    inj = Injector(cb, FakePaster(cb), restore_clipboard=True, paste_delay_ms=750,
                   focus=lambda: Focus(True, 9), schedule=no_thread)
    with pytest.raises(RuntimeError):
        inj.inject("Hello there.")
    assert inj.paste_start is None


def test_a_swap_keeps_no_start():
    """A swap asks no focus question, so it has no start: Use Original's own paste is never
    taken for a dictation's."""
    cb = FakeClipboard()
    inj, _ = injector(cb, focus=lambda: Focus(True, 9))
    inj.paste_start = 4
    assert inj.inject("umm meera", send_if=lambda: True) == status.PASTED
    assert inj.paste_start is None


# ---- which app a paste went to, for the recording bar -------------------------------------------

def told(inj):
    """What `on_paste` hears, with how many Command-Vs had gone out by then."""
    heard = []
    inj.on_paste = lambda pid: heard.append((pid, len(inj.paster.pasted)))
    return heard


@pytest.mark.parametrize("restore", [True, False], ids=["restore-on", "restore-off"])
def test_on_paste_hears_the_fields_process_once_command_v_went_out(restore):
    inj, _ = injector(FakeClipboard(), focus=lambda: Focus(True, 9, 4321), restore=restore)
    heard = told(inj)
    assert inj.inject("Meera ko call karna.") == status.PASTED
    assert heard == [(4321, 1)]


@pytest.mark.parametrize("focus", [None, lambda: None, lambda: True, lambda: Focus(None),
                                   lambda: 1 / 0])
def test_on_paste_hears_none_when_the_process_is_not_known(focus):
    """The app still gets its paste, and the bar then names no app."""
    inj, _ = injector(FakeClipboard(), focus=focus)
    heard = told(inj)
    assert inj.inject("Meera ko call karna.") == status.PASTED
    assert heard == [(None, 1)]


def test_on_paste_hears_nothing_when_nothing_was_pasted():
    cb = FakeClipboard()
    inj, _ = injector(cb, focus=lambda: Focus(False, None, 4321))
    heard = told(inj)
    assert inj.inject("Meera ko call karna.") == status.COPIED_NO_FIELD   # no text field
    assert inj.inject("  ") is None and inj.copy("Kal milte hain.") == status.COPIED_NO_FIELD
    # Use Original's swap goes to the field of the last paste: nothing new to say.
    assert inj.inject("umm meera", send_if=lambda: True) == status.PASTED
    assert inj.inject("umm meera", send_if=lambda: False) == status.COPIED_NO_FIELD
    assert heard == []

    class Broken(FakePaster):
        def paste(self):
            raise RuntimeError("no event tap")

    inj, _ = injector(cb, focus=lambda: Focus(True, 9, 4321), paster=Broken(cb))
    heard = told(inj)
    with pytest.raises(RuntimeError):
        inj.inject("Meera ko call karna.")
    assert heard == []


def test_an_on_paste_that_fails_never_touches_the_paste():
    cb = FakeClipboard()
    inj, sched = injector(cb, focus=lambda: Focus(True, 9, 4321))
    inj.on_paste = lambda pid: 1 / 0
    assert inj.inject("Meera ko call karna.") == status.PASTED
    assert inj.paste_start == 9
    sched.run()
    assert cb.text == "old stuff"       # and the clipboard comes back as always


def test_nobody_listens_unless_told_to():
    """`sayso run` has no bar, so it asks nothing about the app a paste went to."""
    inj, _ = injector(FakeClipboard(), focus=lambda: Focus(True, 9, 4321))
    assert inj.on_paste is None and inj.inject("Hello there.") == status.PASTED


def fake_quartz(monkeypatch, flags):
    import sys
    import types

    def state(which):
        if isinstance(flags["value"], Exception):
            raise flags["value"]
        return flags["value"]

    monkeypatch.setitem(sys.modules, "Quartz", types.SimpleNamespace(
        kCGEventSourceStateHIDSystemState=1, CGEventSourceFlagsState=state))


def test_held_modifiers_reads_only_control_option_shift_and_command(monkeypatch):
    # The real function, imported before conftest stands in for it on every test.
    caps_lock, fn = 0x00010000, 0x00800000
    flags = {"value": caps_lock | fn}
    fake_quartz(monkeypatch, flags)
    assert real_held_modifiers() == 0   # Caps Lock and Fn are not keys a shortcut leaves held
    flags["value"] = 0x00040000 | 0x00100000 | caps_lock   # Control and Command
    assert real_held_modifiers() == 0x00040000 | 0x00100000


def test_held_modifiers_that_cannot_be_read_are_none(monkeypatch):
    fake_quartz(monkeypatch, {"value": RuntimeError("no window server")})
    assert real_held_modifiers() == 0
