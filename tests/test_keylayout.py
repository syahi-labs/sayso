import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from sayso import keylayout
from sayso.keylayout import KVK_ANSI_V, KeycodeResolution, resolve_paste_keycode


@pytest.fixture(autouse=True)
def fresh_warning():
    keylayout.reset_warn_once()
    yield
    keylayout.reset_warn_once()


def test_a_layout_that_answers_is_taken_at_its_word():
    r = resolve_paste_keycode(lookup=lambda: ("ABC - India", 9))
    assert r == KeycodeResolution("ABC - India", 9, False)


def test_a_non_ansi_layout_keeps_its_own_keycode():
    """Dvorak puts `v` somewhere else; that is the whole point of asking."""
    r = resolve_paste_keycode(lookup=lambda: ("Dvorak", 47))
    assert (r.keycode, r.fallback_used) == (47, False)


def test_no_keycode_found_falls_back_to_nine_and_names_the_source(capsys):
    r = resolve_paste_keycode(lookup=lambda: ("Hindi - Devanagari", None))
    assert r == KeycodeResolution("Hindi - Devanagari", KVK_ANSI_V, True)
    err = capsys.readouterr().err
    assert err == ("paste keycode: could not resolve Cmd+V on input source Hindi - Devanagari; "
                   "using ANSI keycode 9\n")


def test_a_probe_that_raises_falls_back_instead_of_killing_the_paste(capsys):
    def boom():
        raise OSError("no Carbon here")

    r = resolve_paste_keycode(lookup=boom)
    assert (r.keycode, r.fallback_used) == (KVK_ANSI_V, True)
    assert "OSError" in r.source_name
    assert "using ANSI keycode 9" in capsys.readouterr().err


def test_the_warning_is_printed_once_per_process_not_once_per_paste(capsys):
    for _ in range(5):
        resolve_paste_keycode(lookup=lambda: ("Kana", None))
    assert capsys.readouterr().err.count("paste keycode:") == 1


def test_a_resolution_that_succeeds_prints_nothing(capsys):
    resolve_paste_keycode(lookup=lambda: ("U.S.", 9))
    assert capsys.readouterr().err == ""


def test_an_empty_source_name_still_reads_as_something(capsys):
    r = resolve_paste_keycode(lookup=lambda: ("", None))
    assert r.source_name == "unknown"
    assert "input source unknown;" in capsys.readouterr().err


def test_importing_the_module_loads_no_frameworks():
    """The ctypes setup is inside the default lookup, so import is free off macOS."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(keylayout))
    top_level_imports = {alias.name
                         for node in tree.body if isinstance(node, ast.Import)
                         for alias in node.names}
    top_level_imports |= {node.module for node in tree.body if isinstance(node, ast.ImportFrom)}
    assert "ctypes" not in top_level_imports
    assert "ctypes" in {alias.name
                        for node in ast.walk(tree) if isinstance(node, ast.Import)
                        for alias in node.names}  # it is imported, just not at module level


class FakeCarbon:
    """Two getters and a layout-data property, with a log of what was called."""

    def __init__(self, sources, data):
        self.sources, self.data, self.calls = dict(sources), dict(data), []

    def __getattr__(self, name):
        if name in keylayout.SOURCE_GETTERS:
            def getter():
                self.calls.append(name)
                return self.sources.get(name, 0)
            return getter
        raise AttributeError(name)

    def TISGetInputSourceProperty(self, source, key):  # noqa: N802 - Carbon's name
        return self.data.get(source, 0)


class FakeCF:
    def __init__(self):
        self.released = []

    def CFRelease(self, ref):  # noqa: N802 - CoreFoundation's name
        self.released.append(ref)


ASCII, CURRENT = keylayout.SOURCE_GETTERS


def test_the_ascii_capable_layout_is_asked_first():
    assert (ASCII, CURRENT) == ("TISCopyCurrentASCIICapableKeyboardLayoutInputSource",
                                "TISCopyCurrentKeyboardLayoutInputSource")


def test_a_first_getter_that_answers_means_the_second_is_never_called():
    carbon, cf = FakeCarbon({ASCII: 11, CURRENT: 22}, {11: 111, 22: 222}), FakeCF()
    assert keylayout._pick_source(carbon, cf, keylayout.SOURCE_GETTERS, "k") == (11, 111)
    assert carbon.calls == [ASCII]
    assert cf.released == []


def test_a_first_getter_returning_null_falls_through_to_the_second():
    carbon, cf = FakeCarbon({CURRENT: 22}, {22: 222}), FakeCF()
    assert keylayout._pick_source(carbon, cf, keylayout.SOURCE_GETTERS, "k") == (22, 222)
    assert carbon.calls == [ASCII, CURRENT]


def test_a_source_without_layout_data_is_released_and_the_next_one_tried():
    carbon, cf = FakeCarbon({ASCII: 11, CURRENT: 22}, {22: 222}), FakeCF()
    assert keylayout._pick_source(carbon, cf, keylayout.SOURCE_GETTERS, "k") == (22, 222)
    assert cf.released == [11]


def test_when_no_source_has_data_the_first_is_returned_bare_for_the_warning():
    carbon, cf = FakeCarbon({ASCII: 11, CURRENT: 22}, {}), FakeCF()
    assert keylayout._pick_source(carbon, cf, keylayout.SOURCE_GETTERS, "k") == (11, None)
    assert cf.released == [22]


def test_no_source_at_all_is_none():
    assert keylayout._pick_source(FakeCarbon({}, {}), FakeCF(), keylayout.SOURCE_GETTERS,
                                  "k") == (None, None)


def test_the_answer_follows_the_input_source_between_calls(capsys):
    """No cache: the lookup is consulted on every resolve, so a switch is picked up."""
    answers = iter([("ABC - India", 9), ("Dvorak", 47), ("Hindi - Devanagari", None)])
    got = [resolve_paste_keycode(lookup=lambda: next(answers)).keycode for _ in range(3)]
    assert got == [9, 47, KVK_ANSI_V]


# ---- keycode_for: the Use Original shortcut's key ------------------------------------------------

def test_keycode_for_asks_the_layout_for_that_character():
    asked = []

    def lookup(char):
        asked.append(char)
        return "French", 13   # on AZERTY, z is typed by the key in the ANSI W place

    assert keylayout.keycode_for("Z", lookup) == 13 and asked == ["z"]


def test_keycode_for_falls_back_to_the_ansi_key_without_a_warning(capsys):
    def boom(char):
        raise OSError("no Carbon here")

    assert keylayout.keycode_for("z", lambda char: ("Hindi - Devanagari", None)) == 6
    assert keylayout.keycode_for("z", boom) == 6
    assert keylayout.keycode_for("7", boom) == 26
    assert capsys.readouterr().err == ""


def test_keycode_for_knows_every_letter_and_digit_and_nothing_else():
    import string

    assert set(keylayout.ANSI_KEYCODES) == set(string.ascii_lowercase + string.digits)
    assert len(set(keylayout.ANSI_KEYCODES.values())) == 36
    assert keylayout.ANSI_KEYCODES["v"] == KVK_ANSI_V
    with pytest.raises(KeyError):
        keylayout.keycode_for("-", lambda char: ("U.S.", 27))


def test_the_paste_still_looks_for_v():
    import inspect

    assert inspect.signature(keylayout._carbon_lookup).parameters["char"].default == "v"


# ---- which thread asks macOS ---------------------------------------------------------------------

ABC, DVORAK = keylayout.Layout("ABC - India", 91, b"abc"), keylayout.Layout("Dvorak", 91, b"dvo")


def on_another_thread(fn):
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(fn).result(timeout=10)


@pytest.fixture()
def strict(monkeypatch):
    """macOS once a window of the app has had the keyboard: a question from any other thread than the
    main one is the end of the app. Its `now` is the layout in use."""
    macos = SimpleNamespace(now=ABC, asked=0)

    def read():
        assert threading.current_thread() is threading.main_thread(), "macOS ends the app here"
        macos.asked += 1
        return macos.now

    monkeypatch.setattr(keylayout, "_read_layout", read)
    monkeypatch.setattr(keylayout, "_kept", None)
    return macos


def test_another_thread_gets_what_the_main_thread_read_last(strict):
    keylayout.keep()
    assert on_another_thread(keylayout.layout) is ABC and strict.asked == 1
    strict.now = DVORAK
    assert on_another_thread(keylayout.layout) is ABC   # nobody has looked since
    keylayout.keep()
    assert on_another_thread(keylayout.layout) is DVORAK and strict.asked == 2


def test_the_main_thread_gets_the_layout_of_this_moment(strict):
    keylayout.keep()
    strict.now = DVORAK
    assert keylayout.layout() is DVORAK


@pytest.mark.parametrize("ask", [keylayout.layout, keylayout.keep])
def test_without_an_app_every_thread_may_ask_but_only_one_at_a_time(ask, monkeypatch):
    """`sayso run` in a terminal: nobody calls `keep` there, but it holds for both."""
    inside, most = [], []

    def read():
        inside.append(1)
        most.append(len(inside))
        time.sleep(0.002)
        inside.pop()
        return ABC

    monkeypatch.setattr(keylayout, "_read_layout", read)
    monkeypatch.setattr(keylayout, "_kept", None)
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda _: ask(), range(24)))
    assert got == [ABC if ask is keylayout.layout else None] * 24 and most == [1] * 24


def test_a_layout_that_cannot_be_read_is_the_ansi_key_and_never_an_error(monkeypatch, capsys):
    asked = []

    def boom():
        asked.append(threading.current_thread() is threading.main_thread())
        raise OSError("no Carbon here")

    monkeypatch.setattr(keylayout, "_read_layout", boom)
    monkeypatch.setattr(keylayout, "_kept", None)
    keylayout.keep()
    got = on_another_thread(resolve_paste_keycode)
    assert got.keycode == KVK_ANSI_V and got.fallback_used and got.source_name == "unknown (OSError)"
    assert asked == [True]   # an error is no reason for another thread to ask


@pytest.mark.skipif(sys.platform != "darwin", reason="the layout of this Mac")
def test_the_layout_is_kept_whole_with_the_type_of_the_keyboard(monkeypatch):
    carbon, cf, *names = keylayout._frameworks()
    lengths = []

    class Cf:
        def __getattr__(self, name):
            return getattr(cf, name)

        def CFDataGetLength(self, data):   # noqa: N802 - macOS's name
            lengths.append(cf.CFDataGetLength(data))
            return lengths[-1]

    monkeypatch.setattr(keylayout, "_frameworks", lambda: (carbon, Cf(), *names))
    seen = keylayout._read_layout()
    assert [len(seen.data)] == lengths   # UCKeyTranslate reads to its end
    assert seen.keyboard_type == carbon.LMGetKbdType()


@pytest.mark.skipif(sys.platform != "darwin", reason="the layout of this Mac")
def test_the_names_in_carbon_are_looked_up_once():
    """The app looks at the layout five times a second, and finding a name takes most of a look."""
    assert keylayout._frameworks() is keylayout._frameworks()


@pytest.mark.skipif(sys.platform != "darwin", reason="the layout of this Mac")
def test_the_key_found_in_the_kept_layout_is_the_one_found_by_asking(monkeypatch):
    monkeypatch.setattr(keylayout, "_kept", None)
    asked = {char: keylayout._carbon_lookup(char) for char in "vz7"}
    keylayout.keep()
    monkeypatch.setattr(keylayout, "_read_layout", None)   # nobody may ask from here on
    assert {char: on_another_thread(lambda: keylayout._carbon_lookup(char))
            for char in "vz7"} == asked
    assert asked["v"][1] is not None


def test_only_this_module_asks_macos_for_the_layout():
    source = Path(keylayout.__file__).parent
    asking = {str(p.relative_to(source)) for p in source.rglob("*.py")
              if re.search(r"\bTIS[A-Z]\w+", p.read_text(encoding="utf-8"))}
    assert asking == {"keylayout.py"}
