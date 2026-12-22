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
