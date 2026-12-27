"""pynput must never ask macOS for the keyboard layout itself, nor make an NSEvent of Caps Lock: once a
window of the app has had the keyboard, both end the app on any other thread than the main one."""
import ast
import inspect
import subprocess
import sys
from types import SimpleNamespace

import pytest

from sayso import hotkey, inject, keylayout, pynput_layout
from sayso.config import Config
from test_keylayout import ABC, on_another_thread, strict  # noqa: F401 - a fixture

AppKit = pytest.importorskip("AppKit")
Quartz = pytest.importorskip("Quartz")

from pynput._util import darwin  # noqa: E402 - macOS only
from pynput.keyboard import Controller, Key, Listener, _darwin as keyboard  # noqa: E402

from test_hotkey import FN, fn_setup, key_down, key_up  # noqa: E402

ASKING = {"TISCopyCurrentKeyboardInputSource", "TISCopyCurrentASCIICapableKeyboardLayoutInputSource",
          "TISGetInputSourceProperty"}


@pytest.fixture(autouse=True)
def pynput_as_it_comes(monkeypatch):
    """pynput without Sayso's change, on a macOS that would end the app if pynput asked."""
    def end(*args):
        raise AssertionError("macOS ends the app here")

    for name in ASKING:
        monkeypatch.setattr(darwin.CarbonExtra, name, end)
    monkeypatch.setattr(darwin, "keycode_context", OWN)
    monkeypatch.setattr(keyboard, "keycode_context", OWN)


def own_keycode_context():
    """pynput's own function, also when another test has put Sayso's in its place."""
    scope = dict(vars(darwin))
    source = next(n for n in ast.parse(inspect.getsource(darwin)).body
                  if isinstance(n, ast.FunctionDef) and n.name == "keycode_context")
    exec(compile(ast.Module([source], []), darwin.__file__, "exec"), scope)   # noqa: S102
    return scope["keycode_context"]


OWN = own_keycode_context()

VOLUME_UP, CAPS_LOCK = 0, 4   # NX_KEYTYPE_SOUND_UP and NX_KEYTYPE_CAPS_LOCK


def special(number, *, down=True, subtype=8):
    """The system event of a special key, as macOS makes it. It is not sent."""
    edge = 0x0A if down else 0x0B
    return AppKit.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
        14, (0, 0), 0, 0, 0, None, subtype, number << 16 | edge << 8, -1).CGEvent()


def test_pynput_as_it_comes_does_ask():
    with pytest.raises(AssertionError, match="macOS ends the app"):
        Controller()


def test_a_paste_from_another_thread_never_lets_pynput_ask(strict, monkeypatch):  # noqa: F811
    keylayout.keep()
    sent = []
    monkeypatch.setattr(keyboard, "CGEventPost", lambda tap, event: sent.append(
        (keyboard.CGEventGetIntegerValueField(event, keyboard.kCGKeyboardEventKeycode),
         keyboard.CGEventGetType(event))))
    on_another_thread(inject.PynputPaster(
        resolve_keycode=lambda: keylayout.KeycodeResolution("Dvorak", 47, False)).paste)
    command = (0x37, keyboard.kCGEventFlagsChanged)
    assert sent == [command, (47, keyboard.kCGEventKeyDown), (47, keyboard.kCGEventKeyUp), command]


@pytest.mark.parametrize("mode", ["auto", "hold", "toggle"])
def test_a_listener_on_its_own_thread_never_asks(mode, strict, monkeypatch):  # noqa: F811
    keylayout.keep()
    seen = []
    monkeypatch.setattr(darwin.ListenerMixin, "_run", lambda self: seen.append(self._context))
    session = SimpleNamespace(cfg=Config(), state="IDLE", on_idle=None, toggle=None, cancel=None)
    dispatcher = hotkey.SessionDispatcher(session, start=False)
    listener = hotkey.build_listener("<ctrl>+<space>", mode, dispatcher, session=session, cfg=Config())
    on_another_thread(listener._run)
    assert seen == [(ABC.keyboard_type, ABC.data)]


@pytest.mark.parametrize("mode", ["auto", "hold", "toggle"])
def test_a_listener_never_makes_an_nsevent(mode, strict, monkeypatch):  # noqa: F811
    """Caps Lock comes as a key and as a system event. For the second one pynput asks AppKit."""
    def end(event):
        raise AssertionError("macOS ends the app here")

    monkeypatch.setattr(keyboard, "NSEvent", SimpleNamespace(eventWithCGEvent_=end))
    session = SimpleNamespace(cfg=Config(), state="IDLE", on_idle=None, toggle=None, cancel=None)
    dispatcher = hotkey.SessionDispatcher(session, start=False)
    keylayout.keep()
    listener = hotkey.build_listener("<ctrl>+<space>", mode, dispatcher, session=session, cfg=Config())
    for event in (special(CAPS_LOCK), special(CAPS_LOCK, down=False), special(VOLUME_UP)):
        assert hotkey.SYSTEM_EVENT == keyboard.NSSystemDefined == keyboard.CGEventGetType(event)
        with pytest.raises(AssertionError, match="macOS ends the app"):
            Listener()._handle_message(None, hotkey.SYSTEM_EVENT, event, None, False)
        on_another_thread(lambda: listener._handle_message(None, hotkey.SYSTEM_EVENT, event, None, False))


def press(listener, number, **kw):
    for down in (True, False):
        listener._handle_message(None, hotkey.SYSTEM_EVENT, special(number, down=down, **kw), None, False)


HELD = pytest.mark.parametrize("held", [FN, Key.alt_r], ids=["Fn", "right Option"])


@HELD
@pytest.mark.parametrize("ms", [120, 700])
@pytest.mark.parametrize("number", [VOLUME_UP, 1, 7, 16, 17, 18, 2, 3, 21, 22])
def test_a_volume_or_play_key_under_the_shortcut_means_no_dictation(number, ms, held):
    """Right Option with a volume key opens the Sound settings, and where the F keys are standard
    function keys, Fn with F12 is how the volume is changed. After a short press the microphone
    stayed open; after a long one Sayso pasted what it had heard."""
    b, session, clock, _ = fn_setup(listener_factory=hotkey._listener_factory)
    key_down(b, clock, 0, held)
    clock.at_ms(60)
    press(b.listener, number)
    key_up(b, clock, ms, held)
    clock.at_ms(ms + 100)
    b.tick()
    assert session.calls == ["start", "discard"]
    assert b.machine.state == "IDLE" and b._down == set()


@HELD
@pytest.mark.parametrize("number, kw", [(CAPS_LOCK, {}), (24, {}), (200, {}), (VOLUME_UP, {"subtype": 7})])
def test_other_system_events_leave_a_dictation_alone(number, kw, held):
    """Caps Lock comes as a key of its own. The rest is about no key."""
    b, session, clock, _ = fn_setup(listener_factory=hotkey._listener_factory)
    key_down(b, clock, 0, held)
    clock.at_ms(60)
    press(b.listener, number, **kw)
    key_up(b, clock, 700, held)
    clock.at_ms(800)
    b.tick()
    assert session.calls == ["start", ("stop", 0)]


@pytest.mark.parametrize("mode", ["auto", "hold", "toggle"])
def test_a_play_key_can_be_the_shortcut(mode):
    session = SimpleNamespace(cfg=Config(), state="IDLE", on_idle=None, toggle=None, cancel=None)
    dispatcher = SimpleNamespace(session=session, submit=lambda job: done.append(job),
                                 start_recording=lambda *a, **k: done.append("start"),
                                 stop_recording=lambda *a, **k: None,
                                 toggle=lambda *a, **k: done.append("toggle"), cancel=lambda: None)
    done = []
    assert hotkey.chord_problem("<media_play_pause>", mode) is None
    listener = hotkey.build_listener("<media_play_pause>", mode, dispatcher, session=session, cfg=Config())
    press(listener, VOLUME_UP)
    press(listener, 2)   # a brightness key, for which pynput has no name
    assert done == []
    press(listener, 16)
    assert done


def test_the_main_thread_can_look_while_a_listener_runs():
    """A listener keeps the context open for as long as it listens."""
    with pynput_layout.keycode_context():
        assert keylayout._asking.acquire(blocking=False)
    keylayout._asking.release()


def test_a_second_time_changes_nothing():
    pynput_layout.install()
    pynput_layout.install()
    assert darwin.keycode_context is keyboard.keycode_context is pynput_layout.keycode_context


def test_pynput_asks_in_no_other_place():
    """A new pynput may ask somewhere else as well. Then this file has to know of it."""
    asking = set()
    for module in (darwin, keyboard):
        for node in ast.parse(inspect.getsource(module)).body:
            names = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
            if any(name.startswith("TIS") for name in names) and node.name != "CarbonExtra":
                asking.add(node.name)
    assert asking == {"keycode_context"}


AT_ONCE = """
import sys, threading
sys.setswitchinterval(1e-6)
from pynput.keyboard import Controller
from sayso import keylayout, pynput_layout
pynput_layout.install()
def ask():
    for _ in range(150):
        Controller()
        keylayout.layout()
threads = [threading.Thread(target=ask) for _ in range(6)]
[t.start() for t in threads]
[t.join() for t in threads]
print("still here")
"""


def test_many_threads_at_once_on_this_mac():
    """The real macOS, no window and no permission: it ends a program in which two threads ask at
    the same moment."""
    ran = subprocess.run([sys.executable, "-c", AT_ONCE], capture_output=True, text=True, timeout=60)
    assert (ran.returncode, ran.stdout.strip()) == (0, "still here"), ran.stderr[-400:]
