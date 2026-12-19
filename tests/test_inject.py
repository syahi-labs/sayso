from contextlib import contextmanager

import pytest

from sayso import keylayout
from sayso.inject import Injector, PynputPaster
from sayso.keylayout import KeycodeResolution


class FakeClipboard:
    def __init__(self, initial="old"):
        self.value = initial
        self.writes = []

    def read(self):
        return self.value

    def write(self, text):
        self.value = text
        self.writes.append(text)


class FakePaster:
    def __init__(self, clipboard):
        self.clipboard = clipboard
        self.pasted = []

    def paste(self):
        self.pasted.append(self.clipboard.value)


def test_inject_pastes_text_then_restores_clipboard_when_asked():
    cb = FakeClipboard("old stuff")
    p = FakePaster(cb)
    sleeps = []
    Injector(cb, p, restore_clipboard=True, paste_delay_ms=300, sleep=sleeps.append).inject("नया text")
    assert p.pasted == ["नया text"]
    assert cb.value == "old stuff"
    assert sleeps == [0.3]


def test_inject_without_restore_leaves_text_on_clipboard_and_never_waits():
    """The paste delay exists to let the target app read the clipboard before we overwrite
    it. With nothing to restore it was 300 ms added to every dictation for nothing."""
    cb = FakeClipboard("old")
    reads = []
    cb.read = lambda: reads.append(1) or "old"
    p = FakePaster(cb)
    sleeps = []
    Injector(cb, p, restore_clipboard=False, paste_delay_ms=300, sleep=sleeps.append).inject("hi")
    assert cb.value == "hi"
    assert reads == []
    assert sleeps == []


def test_inject_empty_text_does_nothing():
    cb = FakeClipboard("old")
    p = FakePaster(cb)
    Injector(cb, p, True, 0, sleep=lambda s: None).inject("   ")
    assert p.pasted == [] and cb.writes == []


def test_restore_happens_even_if_paste_raises():
    cb = FakeClipboard("old")

    class Boom:
        def paste(self):
            raise RuntimeError("no accessibility")

    try:
        Injector(cb, Boom(), True, 0, sleep=lambda s: None).inject("x")
    except RuntimeError:
        pass
    assert cb.value == "old"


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
