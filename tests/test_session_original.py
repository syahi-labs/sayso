"""Session and Use Original: each paste is remembered with the words before its clean-up, and
Use Original runs by the same rules as a paste (one at a time, never during a dictation, never
after close). Accessibility and the injector are stand-ins: no field is read, no key is sent."""
import logging
import threading

import pytest

from fakes import FakeInjector, FakeLater, build
from sayso import original as o, status
from sayso.original import FieldView, UseOriginal, Used
from sayso.session import (PASTE_BUSY, PASTE_CLOSING, PASTE_COPIED, PASTE_LIMITED,
                           PASTE_NOT_ALLOWED, PASTE_NOT_PASTED, PASTED, PROCESSING, RECORDING)

RAW, REFINED = "um hello there", "Hello there."   # what fakes.build's dictation hears and pastes


class InPlaceField:
    """The paste is still right before the caret, in the field it went to, and the caret is
    where the paste ended (40, where `app_session`'s injector says each paste ends). `on_select`
    runs while the paste is selected, as something else could happen then."""

    def __init__(self, on_select=None):
        self.captures, self.selected, self.carets, self.on_select = 0, [], [], on_select

    def capture(self):
        self.captures += 1
        return "field-1"

    def caret(self, target):
        return 40

    def look(self, target, length, caret):
        return FieldView(True, 40, REFINED)

    def select(self, target, start, length):
        self.selected.append((start, length))
        if self.on_select is not None:
            self.on_select()
        return True

    def still_selected(self, target, start, length):
        return (start, length) == self.selected[-1]

    def place_caret(self, target, offset):
        self.carets.append(offset)


def dictate(s):
    s.toggle()
    s.toggle()


def app_session(field=None, later=None, **kw):
    """A session as the menu bar app's engine leaves it: with a UseOriginal. Its look at the
    field once a paste has settled waits in `later` (a FakeLater) until the test runs it. Each
    paste ends at 40, where InPlaceField has its caret."""
    kw.setdefault("injector", FakeInjector(ends_at=40))
    return build(originals=UseOriginal(field, later=later or FakeLater()), **kw)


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
    field, later = InPlaceField(), FakeLater()
    s, p = app_session(field, later)
    dictate(s)
    assert field.captures == 0   # nothing on the dictation's path
    later.run()
    assert field.captures == 1   # named once the paste has settled
    assert s.use_original() == Used(o.SWAPPED, 3)
    assert p["injector"].texts == [REFINED, RAW] and p["injector"].copied == []
    assert field.selected == [(40 - len(REFINED), len(REFINED))]
    assert s.use_original() == Used(o.SAME)   # the original is already there


def test_where_the_paste_began_goes_with_it_and_is_taken_off_the_injector():
    """The injector's focus question says where the selection began right before the paste.
    The session hands it to Use Original (the paste ended there plus its length) and leaves no
    copy of it on the injector."""
    field, later = InPlaceField(), FakeLater()
    s, p = app_session(field, later)
    dictate(s)
    assert p["injector"].paste_start is None and s.originals._last.end == 40
    later.run()
    assert s.use_original() == Used(o.SWAPPED, 3)


def test_with_no_start_from_the_paste_the_field_is_never_named_and_it_only_copies():
    field, later = InPlaceField(), FakeLater()
    s, p = app_session(field, later, injector=FakeInjector())   # cannot tell where it began
    dictate(s)
    later.run()
    assert s.use_original() == Used(o.COPIED, 3)
    assert field.captures == 0 and field.selected == [] and p["injector"].copied == [RAW]


def test_a_session_with_no_use_original_keeps_no_start_either():
    s, p = build(injector=FakeInjector(ends_at=40))   # as `sayso run` builds it
    dictate(s)
    assert p["injector"].texts == [REFINED] and p["injector"].paste_start is None


@pytest.mark.parametrize("code", status.ON_CLIPBOARD)
def test_a_dictation_that_was_only_copied_is_remembered_with_no_field(code):
    """It found no text field, or macOS did not let Sayso paste it. There is nothing of it in the app
    to replace, whatever stands before the caret there."""
    class NoField(FakeInjector):
        def inject(self, text, **kw):
            super().inject(text, **kw)
            return code

    field, later = InPlaceField(), FakeLater()
    s, p = app_session(field, later, injector=NoField(ends_at=40))
    dictate(s)
    later.run()
    assert field.captures == 0
    assert s.use_original().outcome == o.COPIED and p["injector"].copied == [RAW]
    assert field.selected == []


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


@pytest.mark.parametrize("code, outcome", [
    (status.COPIED_NO_FIELD, PASTE_COPIED), (status.COPIED_LIMITED, PASTE_LIMITED),
    (status.COPIED_NOT_ALLOWED, PASTE_NOT_ALLOWED)])
def test_a_paste_text_that_was_only_copied_is_still_remembered_for_a_copy(code, outcome):
    class NoField(FakeInjector):
        def inject(self, text, **kw):
            super().inject(text, **kw)
            return code

    s, p = app_session(injector=NoField())
    dictate(s)   # what Use Original would bring back otherwise: the words of an older dictation
    assert s.paste_text("Meera ko call karo.", "umm meera ko call karo") == outcome
    assert s.use_original().outcome == o.COPIED
    assert p["injector"].copied == ["umm meera ko call karo"]


def test_a_paste_that_did_not_happen_is_not_remembered():
    class Refusing(FakeInjector):
        def inject(self, text, **kw):
            super().inject(text, **kw)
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
    field, later = InPlaceField(), FakeLater()
    s, _ = app_session(field, later)
    dictate(s)
    later.run()
    s.use_original()
    plain, _ = app_session()
    dictate(plain)
    plain.use_original()
    out = capsys.readouterr()
    for words in ("hello", "Hello"):
        assert words not in caplog.text and words not in out.out and words not in out.err


def test_paste_last_transcript_after_a_swap_keeps_the_original():
    """A swap never changes which dictation the last paste was: pasting it again (Paste Last
    Transcript names only the text) still has its original to use."""
    field, later = InPlaceField(), FakeLater()
    s, p = app_session(field, later)
    dictate(s)
    assert s.use_original() == Used(o.SWAPPED, 3)
    assert s.paste_text(REFINED) == PASTED
    assert s.originals.original_of(REFINED) == RAW
    later.run()
    assert s.use_original() == Used(o.SWAPPED, 3)
    assert p["injector"].texts == [REFINED, RAW, REFINED, RAW]


def test_delete_all_during_a_swap_stays_in_effect():
    """Delete All History (the Sayso window forgets the last paste without waiting for the
    paste lock) while a swap has the paste selected: no Command-V, no copy, the caret goes
    back, and nothing brings the dictation back."""
    field = InPlaceField()
    s, p = app_session(field)
    field.on_select = s.originals.forget
    dictate(s)
    assert s.use_original() == Used(o.NO_ORIGINAL)
    assert p["injector"].texts == [REFINED] and p["injector"].copied == []
    assert p["injector"].kept == [] and field.carets == [40]
    assert s.originals.original_of(REFINED) is None
    assert s.use_original() == Used(o.NO_ORIGINAL)


def test_deleting_the_dictation_after_a_swap_forgets_it():
    field = InPlaceField()
    s, p = app_session(field)
    dictate(s)
    assert s.use_original() == Used(o.SWAPPED, 3)
    s.originals.forget(REFINED)   # its History row deleted
    assert s.originals.original_of(REFINED) is None
    assert s.use_original() == Used(o.NO_ORIGINAL)


def test_a_paste_with_no_original_is_forgotten_when_its_row_is_deleted():
    """A paste held with no original is dropped by its text alone, the one argument History's
    delete now passes. The delete itself runs in test_home_actions, and those are the tests
    that fail when the original counts again."""
    s, p = app_session(InPlaceField())
    assert s.paste_text(REFINED) == PASTED
    assert s.originals.original_of(REFINED) == ""   # held, with no original
    s.originals.forget(REFINED)   # the row (REFINED, RAW) deleted in History
    assert s.originals.original_of(REFINED) is None


def test_a_paste_that_took_another_dictations_original_is_forgotten_with_its_own_row():
    """History's Paste of a row with no original, right after a dictation with the same words:
    the paste keeps that dictation's original, and deleting the row it came from drops it."""
    s, p = app_session(InPlaceField())
    dictate(s)
    assert s.paste_text(REFINED, None) == PASTED   # the row has no original
    assert s.originals.original_of(REFINED) == RAW
    s.originals.forget(REFINED)   # that row deleted
    assert s.originals.original_of(REFINED) is None
    assert s.use_original() == Used(o.NO_ORIGINAL)


# ---- whether the microphone was interrupted, kept with the paste ---------------------------------

class OnTheClipboard(FakeInjector):
    """macOS lets Sayso paste into chosen apps only, and this is not one: the text stays on the
    clipboard."""

    def inject(self, text, **kw):
        super().inject(text, **kw)
        return status.COPIED_LIMITED


def test_a_dictation_keeps_whether_the_microphone_was_interrupted_with_its_paste():
    """Review round 7: Use Original's answer says it of the words that go back (original.Used),
    so the menu speaks of them whatever lands between a paste and what the app hears of it."""
    s, p = app_session()
    p["recorder"].interrupted = "ended"
    dictate(s)
    assert s.use_original() == Used(o.COPIED, 3, True)
    p["recorder"].interrupted = ""
    dictate(s)
    assert s.use_original() == Used(o.COPIED, 3, False)


@pytest.mark.parametrize("cut", [True, False], ids=["interrupted", "whole"])
def test_paste_text_keeps_the_word_it_is_handed_with_the_words_it_is_handed(cut):
    s, p = app_session()
    p["recorder"].interrupted = "" if cut else "ended"   # the last paste before: the other word
    dictate(s)
    assert s.paste_text("Meera ko call karo.", "umm meera ko call karo", interrupted=cut) == PASTED
    assert s.use_original() == Used(o.COPIED, 5, cut)
    assert p["injector"].copied == ["umm meera ko call karo"]


def test_a_text_pasted_again_without_its_words_keeps_the_last_pastes_words_and_their_word():
    """The word goes with the words Use Original goes back to: the last paste's when the text
    is the same, or none. A word handed without words is not used."""
    s, p = app_session()
    p["recorder"].interrupted = "more"
    dictate(s)
    assert s.paste_text(REFINED, interrupted=False) == PASTED
    assert s.use_original() == Used(o.COPIED, 3, True)
    assert s.paste_text("Kavya Labs ko mail karo.", interrupted=True) == PASTED
    assert s.use_original() == Used(o.NO_ORIGINAL)


@pytest.mark.parametrize("first, clipboard, then, said", [
    ("ended", False, "whole", False), ("ended", True, "no speech", True),
    ("", False, "no speech", False), ("", False, "only filler words", False)],
    ids=["a whole one after it", "only on the clipboard", "nothing came of it",
         "only filler words came of it"])
def test_use_original_speaks_of_the_last_text_that_got_to_the_person_whatever_came_after(
        first, clipboard, then, said):
    """Review round 4, kept where the words are: Use Original goes back to the last text that got
    to the person, pasted or only copied, not to a later dictation that left nothing."""
    s, p = app_session(**({"injector": OnTheClipboard()} if clipboard else {}))
    p["recorder"].interrupted = first
    dictate(s)
    p["recorder"].interrupted = "" if then == "whole" else "more"
    if then == "no speech":
        p["transcriber"].text = ""
    elif then == "only filler words":
        p["refiner"].out = ""
    dictate(s)
    assert s.use_original() == Used(o.COPIED, 3, said)
    assert p["injector"].copied == [RAW]


@pytest.mark.parametrize("again_first", [True, False],
                         ids=["a paste again, then a dictation", "a dictation, then a paste again"])
@pytest.mark.parametrize("later_cut", [True, False],
                         ids=["the later interrupted", "the later whole"])
def test_the_last_paste_decides_in_whichever_order_a_paste_again_and_a_dictation_come(
        again_first, later_cut):
    """Review round 7: a dictation can start while a text is pasted again and paste right after
    it. Each paste keeps its words and their word under the session's paste lock, so Use
    Original goes back to the last one and says of it what is true."""
    s, p = app_session()

    def again(cut):
        assert s.paste_text("Meera ko call karo.", "umm meera ko call karo",
                            interrupted=cut) == PASTED

    def dictation(cut):
        p["recorder"].interrupted = "ended" if cut else ""
        dictate(s)

    first, last = (again, dictation) if again_first else (dictation, again)
    first(not later_cut)
    last(later_cut)
    words = RAW if again_first else "umm meera ko call karo"
    assert s.use_original() == Used(o.COPIED, len(words.split()), later_cut)
    assert p["injector"].copied == [words]
