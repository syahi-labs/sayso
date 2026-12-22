"""Session and Use Original: each paste is remembered with the words before its clean-up, and
Use Original runs by the same rules as a paste (one at a time, never during a dictation, never
after close). Accessibility and the injector are stand-ins: no field is read, no key is sent."""
import logging
import threading

from fakes import FakeInjector, build
from sayso import original as o
from sayso.original import FieldView, UseOriginal, Used
from sayso.session import (PASTE_BUSY, PASTE_CLOSING, PASTE_COPIED, PASTE_NOT_PASTED, PASTED,
                           PROCESSING, RECORDING)

RAW, REFINED = "um hello there", "Hello there."   # what fakes.build's dictation hears and pastes


class InPlaceField:
    """The paste is still right before the caret, in the field it went to."""

    def __init__(self):
        self.captures, self.selected = 0, []

    def capture(self):
        self.captures += 1
        return "field-1"

    def look(self, target, length):
        return FieldView(True, 40, REFINED)

    def select(self, target, start, length):
        self.selected.append((start, length))
        return True

    def place_caret(self, target, offset):
        pass


def dictate(s):
    s.toggle()
    s.toggle()


def app_session(field=None, **kw):
    """A session as the menu bar app's engine leaves it: with a UseOriginal."""
    return build(originals=UseOriginal(field), **kw)


def test_a_session_with_no_way_to_ask_for_the_original_keeps_nothing():
    s, p = build()   # as `sayso run` builds it
    assert s.originals is None
    dictate(s)
    assert p["injector"].texts == [REFINED]
    assert s.use_original() == Used(o.NO_ORIGINAL) and p["injector"].copied == []
    assert s.paste_text("Meera ko call karo.", "umm meera ko call karo") == PASTED


def test_a_dictation_remembers_its_paste_and_the_words_before_clean_up():
    s, p = app_session()
    dictate(s)
    assert p["injector"].texts == [REFINED]
    assert s.originals.original_of(REFINED) == RAW


def test_without_a_field_use_original_copies_the_original_and_pastes_nothing():
    s, p = app_session()
    dictate(s)
    assert s.use_original() == Used(o.COPIED, 3)
    assert p["injector"].copied == [RAW] and p["injector"].texts == [REFINED]


def test_with_the_paste_in_place_the_original_replaces_it():
    field = InPlaceField()
    s, p = app_session(field)
    dictate(s)
    assert field.captures == 1   # named right after the paste
    assert s.use_original() == Used(o.SWAPPED, 3)
    assert p["injector"].texts == [REFINED, RAW] and p["injector"].copied == []
    assert field.selected == [(40 - len(REFINED), len(REFINED))]
    assert s.use_original() == Used(o.SAME)   # the original is already there


def test_a_dictation_that_found_no_text_field_is_remembered_with_no_field():
    class NoField(FakeInjector):
        def inject(self, text):
            super().inject(text)
            return "copied_no_field"

    field = InPlaceField()
    s, p = app_session(field, injector=NoField())
    dictate(s)
    assert field.captures == 0
    assert s.use_original().outcome == o.COPIED and p["injector"].copied == [RAW]


def test_never_during_a_dictation_and_never_after_close():
    s, p = app_session()
    dictate(s)
    for state in (RECORDING, PROCESSING):
        s.state = state
        assert s.use_original() == Used(PASTE_BUSY)
    s.state = "IDLE"
    s.close()
    assert s.use_original() == Used(PASTE_CLOSING)
    assert p["injector"].copied == []


def test_it_waits_for_a_paste_already_in_progress():
    s, p = app_session()
    dictate(s)
    done = []
    with s._inject_lock:
        t = threading.Thread(target=lambda: done.append(s.use_original()))
        t.start()
        t.join(0.1)
        assert t.is_alive() and p["injector"].copied == []
    t.join(2)
    assert done == [Used(o.COPIED, 3)]


def test_a_clipboard_that_cannot_be_written_is_a_failure_not_a_crash():
    class Broken(FakeInjector):
        def copy(self, text):
            raise OSError("pasteboard")

    s, _ = app_session(injector=Broken())
    dictate(s)
    assert s.use_original() == Used(o.FAILED)


def test_paste_text_keeps_the_original_it_is_given_or_the_one_it_had():
    s, p = app_session()
    assert s.paste_text("Meera ko call karo.", "umm meera ko call karo") == PASTED
    assert s.originals.original_of("Meera ko call karo.") == "umm meera ko call karo"
    # Paste Last Transcript again: the same text keeps its original.
    assert s.paste_text("Meera ko call karo.") == PASTED
    assert s.originals.original_of("Meera ko call karo.") == "umm meera ko call karo"
    # Another text with no original given has none.
    s.paste_text("Kavya Labs ko mail karo.")
    assert s.use_original() == Used(o.NO_ORIGINAL)


def test_a_paste_text_with_no_field_is_still_remembered_for_a_copy():
    class NoField(FakeInjector):
        def inject(self, text):
            super().inject(text)
            return "copied_no_field"

    s, p = app_session(injector=NoField())
    assert s.paste_text("Meera ko call karo.", "umm meera ko call karo") == PASTE_COPIED
    assert s.use_original().outcome == o.COPIED
    assert p["injector"].copied == ["umm meera ko call karo"]


def test_a_paste_that_did_not_happen_is_not_remembered():
    class Refusing(FakeInjector):
        def inject(self, text):
            super().inject(text)
            return False

    s, _ = app_session(injector=Refusing())
    assert s.paste_text("Meera ko call karo.", "umm meera ko call karo") == PASTE_NOT_PASTED
    assert s.originals.original_of("Meera ko call karo.") is None


def test_remembering_never_costs_the_paste():
    class Broken(UseOriginal):
        def remember(self, text, original, *, in_field):
            raise RuntimeError("accessibility")

    s, p = build(originals=Broken())
    dictate(s)
    assert p["history"].records[-1]["status"] == "ok" and p["injector"].texts == [REFINED]
    assert s.paste_text("Meera ko call karo.") == PASTED


def test_nothing_of_the_text_is_logged_or_printed(caplog, capsys):
    caplog.set_level(logging.DEBUG)
    field = InPlaceField()
    s, _ = app_session(field)
    dictate(s)
    s.use_original()
    plain, _ = app_session()
    dictate(plain)
    plain.use_original()
    out = capsys.readouterr()
    for words in ("hello", "Hello"):
        assert words not in caplog.text and words not in out.out and words not in out.err
