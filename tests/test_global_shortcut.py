"""app/global_shortcut.py: the Use Original shortcut, registered with macOS for Sayso alone.
Carbon is a stand-in here (conftest fails any test that reaches the real one), so nothing is
registered on the Mac the suite runs on."""
import ctypes
import sys

import pytest

from sayso.app import global_shortcut as gs
from sayso.app.global_shortcut import GlobalShortcut

KEYS = {"z": 6, "x": 7}
OURS = (gs.SIGNATURE, gs.HOTKEY_ID)


class FakeCarbon:
    def __init__(self, status=gs.NO_ERR):
        self.status = status
        self.registered, self.unregistered, self.installed, self.removed = [], [], [], []
        self.on_event = None

    def install(self, on_event):
        self.on_event = on_event
        handle = ("handler", len(self.installed))
        self.installed.append(handle)
        return handle

    def remove(self, handle):
        self.removed.append(handle)

    def register(self, keycode, modifiers):
        self.registered.append((keycode, modifiers))
        return self.status, f"ref-{len(self.registered)}"

    def unregister(self, ref):
        self.unregistered.append(ref)

    def hotkey_id(self, event):
        if isinstance(event, Exception):
            raise event
        return event   # the stand-in event is the id it carries


def make(status=gs.NO_ERR, keycode_for=KEYS.__getitem__):
    presses = []
    carbon = FakeCarbon(status)
    shortcut = GlobalShortcut(lambda: presses.append(1), carbon=carbon, keycode_for=keycode_for)
    return shortcut, carbon, presses


CTRL_CMD = gs.MODIFIER_MASKS["<ctrl>"] | gs.MODIFIER_MASKS["<cmd>"]


def test_the_default_registers_control_command_z_exclusively_with_the_layout_keycode():
    shortcut, carbon, _ = make()
    assert shortcut.set("<ctrl>+<cmd>+z") == gs.OK and shortcut.problem == gs.OK
    assert carbon.registered == [(6, CTRL_CMD)] and len(carbon.installed) == 1


def test_a_press_of_its_own_id_calls_on_press_and_says_it_was_handled():
    shortcut, carbon, presses = make()
    shortcut.set("<ctrl>+<cmd>+z")
    assert carbon.on_event(OURS) is True and presses == [1]
    assert carbon.on_event((gs.SIGNATURE, 99)) is False
    assert carbon.on_event((0x41424344, gs.HOTKEY_ID)) is False
    assert carbon.on_event(RuntimeError("no parameter")) is False
    assert presses == [1]


def test_a_press_that_raises_never_reaches_carbon():
    carbon = FakeCarbon()
    shortcut = GlobalShortcut(lambda: 1 / 0, carbon=carbon, keycode_for=KEYS.__getitem__)
    shortcut.set("<ctrl>+<cmd>+z")
    assert carbon.on_event(OURS) is True


def test_the_same_setting_again_does_nothing():
    shortcut, carbon, _ = make()
    shortcut.set("<ctrl>+<cmd>+z")
    shortcut.set("<ctrl>+<cmd>+z")
    assert len(carbon.registered) == 1 and carbon.unregistered == []


def test_a_new_setting_lets_go_of_the_old_keys_first_and_keeps_one_handler():
    shortcut, carbon, _ = make()
    shortcut.set("<ctrl>+<cmd>+z")
    assert shortcut.set("<ctrl>+<shift>+<cmd>+x") == gs.OK
    assert carbon.unregistered == ["ref-1"]
    assert carbon.registered[-1] == (7, CTRL_CMD | gs.MODIFIER_MASKS["<shift>"])
    assert len(carbon.installed) == 1


def test_off_lets_go_and_registers_nothing():
    shortcut, carbon, presses = make()
    shortcut.set("<ctrl>+<cmd>+z")
    assert shortcut.set("") == gs.OFF
    assert carbon.unregistered == ["ref-1"] and len(carbon.registered) == 1
    assert carbon.on_event(OURS) is False and presses == []


def test_keys_another_app_holds_are_taken_and_not_retried_each_tick():
    shortcut, carbon, presses = make(status=gs.EXISTS_ERR)
    assert shortcut.set("<ctrl>+<cmd>+z") == gs.TAKEN
    assert shortcut.set("<ctrl>+<cmd>+z") == gs.TAKEN and len(carbon.registered) == 1
    assert carbon.on_event(OURS) is False and presses == []


def test_a_shortcut_macos_refuses_is_refused():
    shortcut, _, _ = make(status=-9868)   # eventInternalErr, as for an Option-only shortcut
    assert shortcut.set("<ctrl>+<cmd>+z") == gs.REFUSED


def test_a_setting_that_cannot_be_read_is_refused_without_asking_macos():
    shortcut, carbon, _ = make()
    assert shortcut.set("<alt>+z") == gs.REFUSED
    assert carbon.registered == [] and carbon.installed == []


def test_no_carbon_or_no_keycode_is_unavailable():
    def no_key(char):
        raise KeyError(char)

    shortcut, carbon, _ = make(keycode_for=no_key)
    assert shortcut.set("<ctrl>+<cmd>+z") == gs.UNAVAILABLE and carbon.registered == []

    class Broken(FakeCarbon):
        def register(self, keycode, modifiers):
            raise OSError("Carbon")

    shortcut = GlobalShortcut(lambda: None, carbon=Broken(), keycode_for=KEYS.__getitem__)
    assert shortcut.set("<ctrl>+<cmd>+z") == gs.UNAVAILABLE


def test_close_lets_go_of_the_keys_and_the_handler():
    shortcut, carbon, presses = make()
    shortcut.set("<ctrl>+<cmd>+z")
    shortcut.close()
    assert carbon.unregistered == ["ref-1"] and carbon.removed == [("handler", 0)]
    assert shortcut.problem == gs.OFF and shortcut.chord is None
    assert carbon.on_event(OURS) is False and presses == []
    shortcut.close()   # twice is fine
    assert carbon.unregistered == ["ref-1"]


def test_carbon_values_match_the_sdk_headers():
    # CarbonEvents.h and Events.h, read on macOS 15: the exclusive flag is bit 0, not bit 1.
    assert gs.EXCLUSIVE == 1 and gs.EXISTS_ERR == -9878 and gs.NOT_HANDLED_ERR == -9874
    assert gs.MODIFIER_MASKS == {"<cmd>": 0x100, "<shift>": 0x200, "<alt>": 0x800,
                                 "<ctrl>": 0x1000}
    assert gs.KEYBOARD_CLASS == int.from_bytes(b"keyb", "big") and gs.HOTKEY_PRESSED == 5
    assert gs.HOTKEY_ID_TYPE == int.from_bytes(b"hkid", "big")
    assert ctypes.sizeof(gs.EventHotKeyID) == 8 and ctypes.sizeof(gs.EventTypeSpec) == 8


@pytest.mark.skipif(sys.platform != "darwin", reason="Carbon is macOS only")
def test_the_self_check_finds_every_carbon_function_and_registers_nothing():
    assert gs.self_check() == []


# ---- the shell's tick ---------------------------------------------------------------------------

class _ShellProbe:
    """Just enough of AppKitShell to run its real `sync_shortcut`."""

    def __init__(self, wanted="<ctrl>+<cmd>+z"):
        from types import SimpleNamespace

        self.wanted = wanted
        self.controller = SimpleNamespace(use_original=lambda: None, shortcut_problem="",
                                          shortcut_wanted=lambda: self.wanted)
        self.shortcut, self._shortcut_failed = None, False


def test_each_tick_registers_what_the_controller_wants_and_reports_why_not(monkeypatch):
    pytest.importorskip("AppKit")
    from sayso.app import ui

    carbon = FakeCarbon()
    made = []

    def shortcut(on_press):
        made.append(on_press)
        return GlobalShortcut(on_press, carbon=carbon, keycode_for=KEYS.__getitem__)

    monkeypatch.setattr(gs, "GlobalShortcut", shortcut)
    probe = _ShellProbe()
    ui.AppKitShell.sync_shortcut(probe)
    ui.AppKitShell.sync_shortcut(probe)
    assert made == [probe.controller.use_original] and carbon.registered == [(6, CTRL_CMD)]
    assert probe.controller.shortcut_problem == gs.OK
    probe.wanted = ""   # not ready, or set to Off
    ui.AppKitShell.sync_shortcut(probe)
    assert carbon.unregistered == ["ref-1"] and probe.controller.shortcut_problem == gs.OFF
    carbon.status = gs.EXISTS_ERR
    probe.wanted = "<ctrl>+<cmd>+x"
    ui.AppKitShell.sync_shortcut(probe)
    assert probe.controller.shortcut_problem == gs.TAKEN


def test_a_shortcut_that_fails_says_so_once_and_leaves_the_tick_running(capsys):
    pytest.importorskip("AppKit")
    from sayso.app import ui

    class Broken:
        def set(self, chord):
            raise RuntimeError("Carbon")

    probe = _ShellProbe()
    probe.shortcut = Broken()
    for _ in range(3):
        ui.AppKitShell.sync_shortcut(probe)   # never raises into the timer
    assert capsys.readouterr().err.count("use original shortcut: RuntimeError") == 1
