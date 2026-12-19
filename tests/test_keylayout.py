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


def test_carbon_asks_the_ascii_capable_layout_first():
    """Cmd shortcuts follow the ASCII-capable layout, so under Hindi INSCRIPT the question is
    where `v` is on that one, not on the Devanagari layout that has no `v` at all."""
    assert keylayout.SOURCE_GETTERS[0] == "TISCopyCurrentASCIICapableKeyboardLayoutInputSource"
    assert keylayout.SOURCE_GETTERS[1] == "TISCopyCurrentKeyboardLayoutInputSource"


def test_the_answer_follows_the_input_source_between_calls(capsys):
    """No cache: the lookup is consulted on every resolve, so a switch is picked up."""
    answers = iter([("ABC - India", 9), ("Dvorak", 47), ("Hindi - Devanagari", None)])
    got = [resolve_paste_keycode(lookup=lambda: next(answers)).keycode for _ in range(3)]
    assert got == [9, 47, KVK_ANSI_V]
