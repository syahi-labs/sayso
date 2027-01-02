"""Use Original (original.py): the words before clean-up replace the last paste only when
Accessibility shows that paste exactly where Sayso left it; anything less certain copies the
original and changes nothing in the app. Accessibility and the injector are stand-ins here: no
real field is read and no key is sent."""
import threading
import unicodedata

import pytest

from fakes import FakeLater as Later
from sayso import original as o, status
from sayso.original import FieldView, UseOriginal

TEXT = "Meera ko kal call karna."
ORIGINAL = "umm meera ko kal call karna"
BEFORE = "Hi Kavya. "   # what the field held before the paste
END = o.utf16_len(BEFORE + TEXT)   # where the paste ended


class FakeField:
    """original.Field as data: where the insertion point is when the field is named (`at`),
    what `look` answers, whether `select` works and whether the selection is still there right
    before Command-V. Records each call; reads nothing real."""

    def __init__(self, view=None, *, select_ok=True, target="field-1", still=True, at=None):
        self.view, self.select_ok, self.target, self.still = view, select_ok, target, still
        self.at = at
        self.calls = []

    def capture(self):
        self.calls.append("capture")
        if isinstance(self.target, Exception):
            raise self.target
        return self.target

    def caret(self, target):
        self.calls.append(("caret_at", target))
        if isinstance(self.at, Exception):
            raise self.at
        return self.at

    def look(self, target, length, caret):
        self.calls.append(("look", target, length, caret))
        if isinstance(self.view, Exception):
            raise self.view
        return self.view

    def select(self, target, start, length):
        self.calls.append(("select", target, start, length))
        if isinstance(self.select_ok, Exception):
            raise self.select_ok
        return self.select_ok

    def still_selected(self, target, start, length):
        self.calls.append(("still", target, start, length))
        if callable(self.still):
            return self.still()
        if isinstance(self.still, Exception):
            raise self.still
        return self.still

    def place_caret(self, target, offset):
        self.calls.append(("caret", target, offset))

    def captures(self):
        return self.calls.count("capture")

    def selected(self):
        return [c for c in self.calls if c[0] == "select"]

    def looked(self):
        return [c for c in self.calls if c[0] == "look"]


class FakeInjector:
    """The injector's two ways out: a paste (Command-V) and a copy. Sends no key. As the real
    one, it asks `send_if` right before Command-V, and when that says no it sends nothing,
    leaves the text on the clipboard (`kept`) and answers "copied_no_field"."""

    def __init__(self, outcome="pasted"):
        self.outcome, self.pasted, self.copied, self.kept = outcome, [], [], []

    def inject(self, text, *, send_if=None):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        if send_if is not None and send_if() is not True:
            self.kept.append(text)
            return "copied_no_field"
        self.pasted.append(text)
        return self.outcome

    def copy(self, text):
        self.copied.append(text)
        return "copied_no_field"


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def in_place(text=TEXT, before=BEFORE):
    """The field as Accessibility shows it right after the paste: the caret just after it."""
    return FieldView(True, o.utf16_len(before + text), text)


IN_PLACE = object()   # make()'s default view: the paste right before the caret
AT_END = object()     # make()'s default `at`: where the paste ended


def make(view=IN_PLACE, *, select_ok=True, text=TEXT, original=ORIGINAL, in_field=True,
         target="field-1", still=True, front_app=None, settle=True, start=o.utf16_len(BEFORE),
         at=AT_END, cut=None):
    """A UseOriginal right after a paste. `start`: where the selection began right before the
    paste, as the injector's focus question found it (by default just after BEFORE), so the
    paste ended `start` plus its length later. `at`: where the insertion point was when the
    field was named (by default where the paste ended). `view`: what the request finds.
    `settle`: the timer's look at the field has run. `cut`: whether the microphone was
    interrupted in its dictation, when the test says so."""
    view = in_place(text) if view is IN_PLACE else view
    if at is AT_END:
        at = start + o.utf16_len(text) if isinstance(start, int) else o.utf16_len(BEFORE + text)
    field = FakeField(view, select_ok=select_ok, target=target, still=still, at=at)
    clock, later = Clock(), Later()
    uo = UseOriginal(field, clock=clock, front_app=front_app, later=later)
    kept = {} if cut is None else {"interrupted": cut}
    uo.remember(text, original, in_field=in_field, start=start, **kept)
    if settle:
        later.run()
    uo.later = later   # for the tests that run it themselves
    return uo, field, clock


# ---- the safe path ------------------------------------------------------------------------------

def test_the_original_replaces_the_paste_still_just_before_the_caret():
    uo, field, _ = make()
    inj = FakeInjector()
    used = uo.use(inj)
    assert used == o.Used(o.SWAPPED, 6) and uo.last_reason == ""
    length = o.utf16_len(TEXT)
    caret = o.utf16_len(BEFORE + TEXT)
    # The field and its insertion point are named once the paste settled; at the request,
    # exactly the pasted text before that same insertion point is read and selected, looked at
    # once more right before Command-V, then the original is pasted over it.
    assert field.calls == ["capture", ("caret_at", "field-1"),
                           ("look", "field-1", length, caret),
                           ("select", "field-1", caret - length, length),
                           ("still", "field-1", caret - length, length)]
    assert inj.pasted == [ORIGINAL] and inj.copied == [] and inj.kept == []


def test_a_second_request_finds_the_original_already_in_place():
    uo, field, _ = make()
    inj = FakeInjector()
    assert uo.use(inj).outcome == o.SWAPPED
    assert uo.use(inj) == o.Used(o.SAME)
    assert inj.pasted == [ORIGINAL] and inj.copied == [] and len(field.selected()) == 1


def test_lengths_count_utf16_units_as_accessibility_does():
    text = "मीरा को कल call करना 🙂"   # the emoji is two UTF-16 units
    original = "मीरा को कल call करना है"
    assert o.utf16_len(text) == len(text) + 1
    uo, field, _ = make(in_place(text), text=text, original=original)
    assert uo.use(FakeInjector()).outcome == o.SWAPPED
    length = o.utf16_len(text)
    assert field.looked() == [("look", "field-1", length, o.utf16_len(BEFORE + text))]
    assert field.selected()[0][2:] == (o.utf16_len(BEFORE + text) - length, length)


# "raaz" in Devanagari with za as one code point (U+095B), and as ja plus nukta.
RAAZ = "\u0930\u093e\u095b"
RAAZ_DECOMPOSED = "\u0930\u093e\u091c\u093c"


def test_the_text_before_the_caret_is_compared_after_nfc():
    text = RAAZ + " ko call karo."
    stored = RAAZ_DECOMPOSED + " ko call karo."   # as a field may keep it
    assert stored != text and unicodedata.normalize("NFC", stored) == unicodedata.normalize(
        "NFC", text)
    view = FieldView(True, o.utf16_len(BEFORE + text), stored)
    uo, _, _ = make(view, text=text, original="raaz ko call karo")
    assert uo.use(FakeInjector()).outcome == o.SWAPPED


def test_a_paste_at_the_very_start_of_the_field_is_replaced():
    uo, field, _ = make(FieldView(True, o.utf16_len(TEXT), TEXT), start=0)
    assert uo.use(FakeInjector()).outcome == o.SWAPPED
    assert field.selected() == [("select", "field-1", 0, o.utf16_len(TEXT))]


def test_the_original_is_stripped_and_its_words_counted():
    uo, _, _ = make(original="  umm meera ko kal call karna\n")
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.SWAPPED, 6) and inj.pasted == [ORIGINAL]


# ---- every unsafe path copies and changes nothing in the app ----------------------------------

def assert_copied_only(uo, field, inj, reason, *, looked=True):
    assert uo.last_reason == reason
    assert inj.pasted == [] and inj.copied == [ORIGINAL]
    assert field.selected() == []
    assert bool(field.looked()) is looked


def test_past_the_window_it_copies_without_reading_the_field():
    uo, field, clock = make()
    clock.now += o.WINDOW_S + 0.1
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 6)
    assert_copied_only(uo, field, inj, o.OLD, looked=False)


def test_at_the_edge_of_the_window_it_still_replaces():
    uo, _, clock = make()
    clock.now += o.WINDOW_S
    assert uo.use(FakeInjector()).outcome == o.SWAPPED


def test_with_no_accessibility_it_only_copies():
    uo = UseOriginal(None, clock=Clock())
    uo.remember(TEXT, ORIGINAL, in_field=True)
    inj = FakeInjector()
    assert uo.use(inj).outcome == o.COPIED and uo.last_reason == o.NO_FIELD
    assert inj.pasted == [] and inj.copied == [ORIGINAL]


def test_a_field_that_could_not_be_named_after_the_paste_is_only_copied():
    uo, field, _ = make(target=None)
    inj = FakeInjector()
    assert uo.use(inj).outcome == o.COPIED
    assert_copied_only(uo, field, inj, o.NO_FIELD, looked=False)


def test_a_capture_that_raises_is_no_field():
    uo, field, _ = make(target=RuntimeError("ax"))
    inj = FakeInjector()
    assert uo.use(inj).outcome == o.COPIED
    assert_copied_only(uo, field, inj, o.NO_FIELD, looked=False)


def test_a_dictation_that_went_to_the_clipboard_has_no_paste_to_replace():
    uo, field, _ = make(in_field=False)
    assert "capture" not in field.calls   # no field is even named
    inj = FakeInjector()
    assert uo.use(inj).outcome == o.COPIED
    assert_copied_only(uo, field, inj, o.NO_FIELD, looked=False)


@pytest.mark.parametrize("view, reason", [
    (None, o.UNREADABLE),                                   # a password field, or no answer
    (RuntimeError("ax"), o.UNREADABLE),                     # a read that raised
    (FieldView(False, None, None), o.ELSEWHERE),            # another field or app has the focus
    (FieldView(True, None, None), o.MOVED),                 # text is selected
    (FieldView(True, 5, None), o.MOVED),                    # the caret is inside the paste
    (FieldView(True, END + 3, None), o.MOVED),              # typed after it
    (FieldView(True, END, None), o.CHANGED),                # the text could not be read
    (FieldView(True, END, TEXT[:-1] + "!"), o.CHANGED),     # edited since
])
def test_anything_less_than_the_paste_right_before_the_caret_copies(view, reason):
    uo, field, _ = make(view)
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 6)
    assert_copied_only(uo, field, inj, reason)


# ---- the insertion point must still be where the paste ended ------------------------------------

def test_the_same_words_earlier_in_the_field_with_the_caret_moved_after_them_are_only_copied():
    """Review round 2, Critical 1: "Meera ko kal call karna." at the start of the field and
    pasted again at its end, then a click just after the first one. The characters before the
    caret are the pasted words, but that is the person's own text: copy, select nothing."""
    end = END   # where the paste ended, and the caret when the field was named
    earlier = FieldView(True, o.utf16_len(TEXT), TEXT)   # the caret now after the first copy
    uo, field, _ = make(earlier, at=end)
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 6) and uo.last_reason == o.MOVED
    assert inj.pasted == [] and inj.copied == [ORIGINAL] and inj.kept == []
    assert field.selected() == [] and not [c for c in field.calls if c[0] == "still"]
    # The field was asked about the insertion point the paste left, so the real one reads no
    # text at all when it finds the caret anywhere else (test_axfield).
    assert field.looked() == [("look", "field-1", o.utf16_len(TEXT), end)]


@pytest.mark.parametrize("at", [None, -1, RuntimeError("ax")])
def test_a_field_named_without_an_insertion_point_is_only_copied_and_never_read(at):
    """Text was selected when the field was named, the app gave no range, or it is a password
    field: nothing is read at the request, nothing in the app changes, and where the paste
    ended is not kept either."""
    uo, field, _ = make(at=at)
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 6)
    assert_copied_only(uo, field, inj, o.NO_CARET, looked=False)
    assert not uo.can_try(TEXT, ORIGINAL)   # History copies at once: no stepping back
    assert uo._last.end is None


# ---- where the paste ended comes from the paste itself -------------------------------------------

EARLIER = FieldView(True, o.utf16_len(TEXT), TEXT)   # the caret after the same words, earlier
LATER = FieldView(True, END + o.utf16_len(" " + TEXT), TEXT)   # after the same words, later


@pytest.mark.parametrize("view", [EARLIER, LATER],
                         ids=["same-words-before-the-paste", "same-words-after-the-paste"])
def test_a_click_just_after_the_same_words_before_the_field_is_named_is_only_copied(view):
    """Round 3 review, Low 1, and its mirror: the click comes in the half second before the
    field is named, just after the same words, before the paste or after it. Neither caret is
    where the paste ended (the selection's start right before the paste, plus its length), so
    it is only copied: nothing is read at the request and the person's own words stay as they
    are."""
    uo, field, _ = make(view, at=view.caret)
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 6)
    assert_copied_only(uo, field, inj, o.NO_CARET, looked=False)
    assert not uo.can_try(TEXT, ORIGINAL) and uo._last.end is None


def test_a_request_in_that_half_second_names_the_field_itself_and_only_copies():
    uo, field, _ = make(EARLIER, at=o.utf16_len(TEXT), settle=False)
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 6)
    assert_copied_only(uo, field, inj, o.NO_CARET, looked=False)
    assert field.calls == ["capture", ("caret_at", "field-1")]


@pytest.mark.parametrize("start", [None, -1])
def test_with_no_start_from_the_paste_the_field_is_never_looked_at(start):
    """The focus question was off, or could not tell where the selection began: where the paste
    ended is not known, so nothing is asked about the field and the original is only copied."""
    uo, field, _ = make(start=start, settle=False)
    assert uo.later.pending == []   # no look at the field scheduled
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 6)
    assert uo.last_reason == o.NO_CARET and field.calls == []
    assert not uo.can_try(TEXT, ORIGINAL)


def test_a_paste_with_nothing_to_use_keeps_no_start():
    uo, field, _ = make(original=TEXT.lower().rstrip("."), settle=False)
    assert uo._last.end is not None   # clean-up changed the words: kept
    uo, field, _ = make(original=TEXT, settle=False)
    assert uo._last.end is None and uo.later.pending == []


def test_check_compares_the_insertion_point_with_where_the_paste_ended():
    end = o.utf16_len(BEFORE + TEXT)
    last = o.LastPaste(TEXT, ORIGINAL, 0.0, target="field-1", caret=end, looked=True)
    assert o.check(last, FieldView(True, end, TEXT)) == ""
    assert o.check(last, FieldView(True, o.utf16_len(TEXT), TEXT)) == o.MOVED
    assert o.check(last, FieldView(True, end + 1, TEXT)) == o.MOVED
    unplaced = o.LastPaste(TEXT, ORIGINAL, 0.0, target="field-1", looked=True)
    assert o.check(unplaced, FieldView(True, end, TEXT)) == o.MOVED


def test_a_selection_that_does_not_take_puts_the_caret_back_and_copies():
    uo, field, _ = make(select_ok=False)
    inj = FakeInjector()
    assert uo.use(inj).outcome == o.COPIED and uo.last_reason == o.NOT_SELECTED
    caret = o.utf16_len(BEFORE + TEXT)
    assert field.calls[-1] == ("caret", "field-1", caret)
    assert inj.pasted == [] and inj.copied == [ORIGINAL]


def test_a_select_that_raises_is_a_selection_that_did_not_take():
    uo, field, _ = make(select_ok=RuntimeError("ax"))
    inj = FakeInjector()
    assert uo.use(inj).outcome == o.COPIED and uo.last_reason == o.NOT_SELECTED
    assert inj.pasted == []


def test_a_command_v_that_could_not_be_sent_copies_and_puts_the_caret_back():
    uo, field, _ = make()
    inj = FakeInjector(outcome=RuntimeError("no keystroke"))
    assert uo.use(inj).outcome == o.COPIED and uo.last_reason == o.NOT_PASTED
    assert field.calls[-1] == ("caret", "field-1", o.utf16_len(BEFORE + TEXT))
    assert inj.copied == [ORIGINAL]


@pytest.mark.parametrize("still", [False, RuntimeError("ax")])
def test_a_field_that_lost_the_focus_or_the_selection_before_command_v_gets_none(still):
    """The focus moved to another field (or the selection went) between the selection and
    Command-V: no Command-V is sent, the selection goes back to the caret, and the original is
    on the clipboard with the words that say to paste it."""
    uo, field, _ = make(still=still)
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 6) and uo.last_reason == o.LOST
    assert inj.pasted == [] and inj.copied == [ORIGINAL]
    caret, length = o.utf16_len(BEFORE + TEXT), o.utf16_len(TEXT)
    assert [c[0] for c in field.calls[-3:]] == ["select", "still", "caret"]
    assert field.calls[-1] == ("caret", "field-1", caret)
    # Still the last paste, not used: a later request may try again.
    assert uo.original_of(TEXT) == ORIGINAL and not uo.already_in_place(TEXT, ORIGINAL)
    assert ("still", "field-1", caret - length, length) in field.calls


def test_keys_still_held_copy_without_reading_the_field():
    uo, field, _ = make()
    inj = FakeInjector()
    assert uo.use(inj, in_place=False).outcome == o.COPIED
    assert_copied_only(uo, field, inj, o.ASKED, looked=False)


def test_a_clipboard_that_cannot_be_written_raises_to_the_session():
    class Broken(FakeInjector):
        def copy(self, text):
            raise OSError("pasteboard")

    uo, _, clock = make()
    clock.now += o.WINDOW_S + 1
    with pytest.raises(OSError):
        uo.use(Broken())


# ---- nothing to use -----------------------------------------------------------------------------

def test_before_any_paste_there_is_no_original():
    uo = UseOriginal(FakeField(), clock=Clock())
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.NO_ORIGINAL) and inj.copied == inj.pasted == []


@pytest.mark.parametrize("original", [None, "", "   "])
def test_a_paste_with_no_original_kept_has_none_to_use(original):
    uo, field, _ = make(original=original)
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.NO_ORIGINAL)
    assert inj.copied == inj.pasted == [] and field.looked() == []


def test_when_clean_up_changed_nothing_the_original_is_already_there():
    uo, field, _ = make(original=" " + TEXT)
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.SAME)
    assert inj.copied == inj.pasted == [] and field.looked() == []


def test_forget_drops_the_last_paste():
    uo, _, _ = make()
    uo.forget()
    assert uo.use(FakeInjector()).outcome == o.NO_ORIGINAL and uo.original_of(TEXT) is None


def test_forget_with_a_dictation_drops_it_only_when_it_is_the_last_paste():
    uo, _, _ = make()
    uo.forget("Kavya Labs ko mail karo.")
    assert uo.original_of(TEXT) == ORIGINAL
    uo.forget(" " + TEXT + "\n")
    assert uo.original_of(TEXT) is None


@pytest.mark.parametrize("kept", [None, "", "meera ko kal call karna hai"])
def test_forget_goes_by_the_text_whatever_original_the_paste_was_kept_with(kept):
    """Review round 2, Critical 2: a paste kept with no original, or with another dictation's
    (a History Paste of the same words after that dictation), is still dropped when a History
    row with its words is deleted."""
    uo, _, _ = make(original=kept)
    assert uo.original_of(TEXT) is not None   # held
    uo.forget(TEXT)
    assert uo.original_of(TEXT) is None and uo.use(FakeInjector()) == o.Used(o.NO_ORIGINAL)


def test_forget_compares_the_text_after_nfc():
    text = RAAZ + " ko call karo."
    uo, _, _ = make(in_place(text), text=text, original="raaz ko call karo")
    uo.forget(RAAZ_DECOMPOSED + " ko call karo.")
    assert uo.original_of(text) is None


# ---- a History row -------------------------------------------------------------------------------

def test_a_history_row_that_is_the_last_paste_is_replaced_in_place():
    uo, field, _ = make()
    inj = FakeInjector()
    assert uo.can_try(TEXT, ORIGINAL)
    assert uo.use(inj, TEXT, ORIGINAL).outcome == o.SWAPPED and inj.pasted == [ORIGINAL]


def test_any_other_history_row_only_copies_its_original():
    uo, field, _ = make()
    inj = FakeInjector()
    other, other_original = "Kavya Labs ko mail karo.", "kavya labs ko mail karo"
    assert not uo.can_try(other, other_original)
    assert uo.use(inj, other, other_original) == o.Used(o.COPIED, 5)
    assert uo.last_reason == o.ASKED and inj.copied == [other_original] and inj.pasted == []
    assert field.looked() == []
    # The last paste is still the one a shortcut would replace.
    assert uo.original_of(TEXT) == ORIGINAL


def test_a_history_row_with_the_same_text_but_another_original_is_another_dictation():
    uo, _, _ = make()
    assert not uo.can_try(TEXT, "meera ko kal call karna hai")
    inj = FakeInjector()
    assert uo.use(inj, TEXT, "meera ko kal call karna hai").outcome == o.COPIED
    assert inj.pasted == []


def test_a_history_row_with_nothing_to_use_says_so():
    uo, _, _ = make()
    inj = FakeInjector()
    assert uo.use(inj, TEXT, "") == o.Used(o.NO_ORIGINAL)
    assert uo.use(inj, TEXT, TEXT) == o.Used(o.SAME)
    assert inj.copied == inj.pasted == []


def test_a_history_row_with_no_paste_yet_is_copied():
    uo = UseOriginal(FakeField(), clock=Clock())
    inj = FakeInjector()
    assert uo.use(inj, TEXT, ORIGINAL).outcome == o.COPIED and inj.copied == [ORIGINAL]


def test_can_try_needs_a_named_field_and_a_recent_paste():
    uo, _, clock = make()
    assert uo.can_try(TEXT, ORIGINAL)
    clock.now += o.WINDOW_S + 1
    assert not uo.can_try(TEXT, ORIGINAL)
    nowhere, _, _ = make(in_field=False)
    assert not nowhere.can_try(TEXT, ORIGINAL)
    assert not UseOriginal(FakeField(), clock=Clock()).can_try(TEXT, ORIGINAL)


def test_original_of_finds_the_last_paste_by_its_text():
    uo, _, _ = make()
    assert uo.original_of(" " + TEXT + "\n") == ORIGINAL
    assert uo.original_of("Something else.") is None



# ---- whether the microphone was interrupted, kept with the words --------------------------------

@pytest.mark.parametrize("cut", [True, False], ids=["interrupted", "whole"])
def test_the_answer_says_whether_the_microphone_was_interrupted_in_the_words_that_went_back(cut):
    """Review round 7: the menu speaks of the text Use Original went back to. The word is kept
    with the paste and comes back in the answer, so nothing that lands in between can part the
    two."""
    uo, _, _ = make(cut=cut)
    assert uo.use(FakeInjector()) == o.Used(o.SWAPPED, 6, cut)
    copied, _, _ = make(view=None, cut=cut)   # the field cannot be read: only copied
    assert copied.use(FakeInjector()) == o.Used(o.COPIED, 6, cut)
    row, _, _ = make(cut=cut)   # its History row: the same dictation
    assert row.use(FakeInjector(), TEXT, ORIGINAL) == o.Used(o.SWAPPED, 6, cut)


def test_with_nothing_to_use_or_another_rows_words_the_answer_says_nothing_of_the_microphone():
    nothing, _, _ = make(original="", cut=True)
    assert nothing.use(FakeInjector()) == o.Used(o.NO_ORIGINAL, 0, False)
    same, _, _ = make(original=" " + TEXT, cut=True)
    assert same.use(FakeInjector()) == o.Used(o.SAME, 0, False)
    uo, _, _ = make(cut=True)
    assert uo.use(FakeInjector()).outcome == o.SWAPPED
    assert uo.use(FakeInjector()) == o.Used(o.SAME, 0, False)   # already in place
    other, _, _ = make(cut=True)   # a row of another dictation: only its words are known here
    assert other.use(FakeInjector(), "Kavya Labs ko mail karo.",
                     "kavya labs ko mail karo") == o.Used(o.COPIED, 5, False)


def test_kept_for_gives_the_last_pastes_words_and_their_word_by_its_text():
    uo, _, _ = make(cut=True)
    assert uo.kept_for(" " + TEXT + "\n") == (ORIGINAL, True)
    assert uo.kept_for("Something else.") is None
    whole, _, _ = make(cut=False)
    assert whole.kept_for(TEXT) == (ORIGINAL, False)
    uo.forget()
    assert uo.kept_for(TEXT) is None

# ---- check, has_original ------------------------------------------------------------------------

def test_check_is_pure_and_names_the_first_reason():
    last = o.LastPaste(TEXT, ORIGINAL, 0.0, target="field-1", caret=o.utf16_len(BEFORE + TEXT),
                       looked=True)
    assert o.check(last, in_place()) == ""
    assert o.check(last, None) == o.UNREADABLE
    assert o.check(last, FieldView(False, 40, TEXT)) == o.ELSEWHERE
    assert o.check(last, FieldView(True, None, TEXT)) == o.MOVED


def test_has_original():
    assert o.has_original(TEXT, ORIGINAL)
    assert not o.has_original(TEXT, "")
    assert not o.has_original(TEXT, None)
    assert not o.has_original(None, ORIGINAL)
    assert not o.has_original(TEXT, " " + TEXT + " ")
    assert not o.has_original(RAAZ, RAAZ_DECOMPOSED)   # the same words after NFC


def test_same_words_sets_aside_capitals_punctuation_and_spaces_only():
    """What the recording bar compares: the words, in order (app/state.py)."""
    assert o.same_words(TEXT, "meera ko kal call karna")            # a capital, the end mark
    assert o.same_words("कल मिलते हैं।", "कल  मिलते हैं ।")         # spaces, a lone danda
    assert o.same_words("Hum kal milenge, done.", 'hum kal milenge done।')
    assert o.same_words(RAAZ + ".", RAAZ_DECOMPOSED)                 # NFC
    assert not o.same_words(TEXT, ORIGINAL)                          # a filler
    assert not o.same_words("ko kal Meera call karna.", TEXT)        # the order
    assert not o.same_words("Meera ko kal call karna.", "Mira ko kal call karna")
    assert not o.same_words("don't", "dont") and not o.same_words("3.5", "35")
    assert not o.same_words(TEXT, None) and not o.same_words(None, TEXT)


@pytest.mark.parametrize("text, original", [
    ("दवाई छोटी है। 5 mg लेना।", "दवाई छोटी है। .5 mg लेना"),   # a number's point
    ("Temperature 5 hai.", "temperature -5 hai"),                 # its minus
    ("50 discount hai.", "50% discount hai"),                     # its percent sign
    ("₹500 bhejo.", "500 bhejo"),                                 # a sign before it
    ("1,000 log.", "1 000 log"), ("१,००० लोग।", "१ ००० लोग"),       # a comma inside it
    ("वो है।", "वो हैं"), ("उसका घर।", "उसकी घर"),                  # Devanagari signs count
    ("राज़ है।", "राज है"),                                          # and so does a nukta
    ("Taapman 5 hai.", "taapman \u20135 hai"),                    # a minus as an en dash
    ("Taapman, 5 hai.", "taapman \u20145 hai"),                   # and as a long one
    ("10, 12 log.", "10\u201412 log"),                            # a range pasted as two numbers
    ("10, 12 log.", "10 \u2014 12 log"),
    ("Taapman 5 hai.", "taapman - 5 hai"),                        # a minus on its own
    ("4 baje.", "5 baje"),                                        # a whole number
    ("Haan theek hai.", "haan haan theek hai"),                   # a word said twice
    ("Kal milte hain.", "kal milte hain na"),                     # a word dropped at the end
    ("Every day.", "everyday"),                                   # the space between two words
    ("Example Com kholo.", "Example.Com kholo"),                  # a full stop inside a word
    ("फाइल देखो। Env में डालो।", "फाइल देखो। .env में डालो"),        # a name's own point
    ("File PDF me do.", "file .PDF me do"),
    ("File JS me do.", "file .JS me do"),
    ("Ek. Md file chahiye.", "ek .Md file chahiye"),              # with one capital
    ("फाइल देखो। पीडीएफ में।", "फाइल देखो .पीडीएफ में"),              # in Devanagari letters
    ("Env kholo.", "“.env” kholo"),                               # inside quotes
    ("Ok. Then go.", "ok .Then go"),                              # a slipped one looks the same
    ("Ticket 46 dekho.", "ticket #46 dekho"),                     # a #, @, & or *
    ("Meera ko bolo.", "@meera ko bolo"),
    ("Kavya Meera.", "kavya & meera"),
    ("Kal aana.", "kal * aana"),
    ("५ mg लेना।", ".५ mg लेना"),                                  # the point before a Devanagari digit
    ("5 mg lena.", "...5 mg lena"),                               # an ellipsis, or a number's point
])
def test_a_changed_number_sign_or_word_counts(text, original):
    """The bar offers Use Original for each of these. Given texts, not a clean-up tier's output."""
    assert not o.same_words(text, original)


@pytest.mark.parametrize("text, original", [
    ("How we do this matters?", "How we do this matters."),        # a full stop became one
    ("क्या कमाल का मैच था?", "क्या कमाल का मैच था।"),                  # a danda
    ("Kya haal hai?", "kya haal hai"),                             # none was heard
    ("Kya haal hai.", "kya haal hai?"),                            # one is a full stop now
    ("क्या हाल है।", "क्या हाल है?"), ("Kya haal hai", "kya haal hai?"),   # a danda, or gone
    ("Haan Rohan nahi aaya tha? Dev aaya tha.", "haan Rohan nahi aaya tha Dev aaya tha."),
    ("Kya? Haan aao.", "kya haan aao?"),                           # it stands somewhere else
    ("“Theek hai?”", "“theek hai.”"),                              # inside a quote
])
def test_a_question_mark_that_is_new_or_gone_counts(text, original):
    assert not o.same_words(text, original)


@pytest.mark.parametrize("text, original", [
    ("Haan, theek hai.", "haan,theek hai"),         # the space clean-up puts after a comma
    ("कल। परसों।", "कल।परसों"),                      # after a danda
    ("Kya? Haan.", "kya?Haan"),                      # after a question mark before a capital
    ("Wah! Haan.", "wah!haan"),                      # after an exclamation mark
    ("Haan; theek.", "haan;theek"),                  # after a semicolon
    ("Haan… theek.", "haan…theek"),                  # after an ellipsis
    ("ठीक है॥ कल।", "ठीक है॥कल"),                     # after a double danda
    ("Kal, parso.", "kal\u2014parso"),               # a dash the tidy-up turns into a comma
    ("10-12 log.", "10\u201412 log"),                # and one it turns into a hyphen or a minus
    ("10 - 12 log.", "10 \u2014 12 log"),
    ("Taapman -5 hai.", "taapman \u20145 hai"),
    ("Kya haal hai?", "kya haal hai ?"),             # a space before a question mark
    ("“Kya haal hai?”", "kya haal hai”?"),            # a quote on its other side
    ("Kya?", "kya??"), ("Kya?", "kya?!"),            # one question mark or more
    ("Haan.", "?? haan"),                            # one with no word before it
    ("theek hai.", "theek hai।"), ("ठीक है।", "ठीक है"),   # another end mark, or a missing one
    ("Haan theek hai.", "haan! theek hai"),          # another mark after a word
    ("Haan theek hai.", "haan; theek hai"),
    ("Haan theek hai.", "haan: theek hai"),
    ("Aur phir chalein.", "...aur phir chalein"),    # an ellipsis in front of one
    ("और फिर चलें।", "...और फिर चलें"),
    ("Kal chalein.", "“kal” chalein"),               # quotes around a word
    ("Kal chalein.", '"kal" chalein'),               # straight ones
    ("Kal chalein.", "'kal' chalein"),
    ("Haan. “Kal” aana.", "haan .“kal” aana"),       # a full stop right before a quote
    ("Kal parso chalein.", "kal (parso) chalein"),   # brackets around one
    ("Kal 5 P.M. ko.", "kal 5 p.m. ko"),             # capitals alone, also inside a word
])
def test_a_mark_or_a_space_alone_does_not(text, original):
    assert o.same_words(text, original)


# ---- the shortcut setting -----------------------------------------------------------------------

@pytest.mark.parametrize("chord, parsed", [
    ("<ctrl>+<cmd>+z", (frozenset({"<ctrl>", "<cmd>"}), "z")),
    ("<cmd>+<ctrl>+Z", (frozenset({"<ctrl>", "<cmd>"}), "z")),
    (" <ctrl> + <shift> + <cmd> + z ", (frozenset({"<ctrl>", "<shift>", "<cmd>"}), "z")),
    ("<cmd>+<alt>+7", (frozenset({"<cmd>", "<alt>"}), "7")),
    ("", None),
    ("   ", None),
])
def test_parse_shortcut(chord, parsed):
    assert o.parse_shortcut(chord) == parsed


@pytest.mark.parametrize("chord, why", [
    ("<alt>+z", "needs <ctrl> or <cmd>"),
    ("<alt>+<shift>+z", "needs <ctrl> or <cmd>"),
    ("z", "needs <ctrl> or <cmd>"),
    ("<ctrl>+<cmd>", "exactly one letter or digit"),
    ("<ctrl>+<cmd>+zz", "exactly one letter or digit"),
    ("<ctrl>+<cmd>+z+x", "exactly one letter or digit"),
    ("<ctrl>+<cmd>+é", "exactly one letter or digit"),
    ("<ctrl>+<cmd>+-", "exactly one letter or digit"),
    ("<ctrl>+<cmd>+<space>", "exactly one letter or digit"),
    ("<fn>+<cmd>+z", "exactly one letter or digit"),
    ("<ctrl>+<ctrl>+z", "named twice"),
])
def test_a_shortcut_that_cannot_work_is_refused_with_the_reason(chord, why):
    with pytest.raises(ValueError, match=why):
        o.parse_shortcut(chord)
    assert o.shortcut_issue(chord) == o.UNUSABLE


@pytest.mark.parametrize("value", [5, None, ["<ctrl>", "z"]])
def test_a_setting_that_is_not_text_is_unusable_and_never_raises(value):
    assert o.shortcut_issue(value, "<fn>") == o.UNUSABLE
    with pytest.raises(ValueError):
        o.parse_shortcut(value)
    assert o.describe_shortcut(value) == ""


def test_the_shortcut_may_not_be_the_dictation_shortcut():
    assert o.shortcut_issue(o.DEFAULT_SHORTCUT, "<fn>|<alt_r>") == ""
    assert o.shortcut_issue("<cmd>+<ctrl>+z", "<fn>|<ctrl>+<cmd>+z") == o.DICTATION_KEYS
    # A dictation shortcut may name the left or right key; the registered one takes either.
    assert o.shortcut_issue(o.DEFAULT_SHORTCUT, "<ctrl_l>+<cmd_r>+z") == o.DICTATION_KEYS
    assert o.shortcut_issue(o.DEFAULT_SHORTCUT, "<ctrl>+<shift>+<cmd>+z") == ""
    assert o.shortcut_issue("", "<ctrl>+<cmd>+z") == ""   # off is never a clash


def test_describe_shortcut_in_the_order_macos_writes_it():
    assert o.describe_shortcut(o.DEFAULT_SHORTCUT) == "Control-Command-Z"
    assert o.describe_shortcut("<cmd>+<shift>+<ctrl>+z") == "Control-Shift-Command-Z"
    assert o.describe_shortcut("<cmd>+<alt>+7") == "Option-Command-7"
    assert o.describe_shortcut("") == "" and o.describe_shortcut("<alt>+z") == ""


def test_the_default_is_the_config_default():
    from sayso.config import HotkeyCfg

    assert HotkeyCfg().use_original == o.DEFAULT_SHORTCUT == "<ctrl>+<cmd>+z"


# ---- a swap keeps which dictation the last paste was ---------------------------------------------

def test_after_a_swap_deleting_that_dictation_drops_it():
    uo, _, _ = make()
    assert uo.use(FakeInjector()).outcome == o.SWAPPED
    uo.forget(" " + TEXT)   # its History row deleted
    assert uo.original_of(TEXT) is None and not uo.already_in_place(TEXT, ORIGINAL)
    assert uo.use(FakeInjector()) == o.Used(o.NO_ORIGINAL)


def test_after_a_swap_the_last_paste_is_still_that_dictation():
    uo, _, _ = make()
    uo.use(FakeInjector())
    assert uo.original_of(TEXT) == ORIGINAL   # so Paste Last Transcript keeps its original
    assert uo.already_in_place(TEXT, ORIGINAL) and not uo.can_try(TEXT, ORIGINAL)
    inj = FakeInjector()
    assert uo.use(inj, TEXT, ORIGINAL) == o.Used(o.SAME)   # its History row says so too
    assert inj.copied == inj.pasted == []


def test_delete_all_during_a_swap_stays_in_effect_and_nothing_is_pasted_or_copied():
    uo, field, _ = make()
    real_select = field.select

    def select_then_delete_all(target, start, length):
        uo.forget()   # Delete All History, from the Sayso window, while the swap selects
        return real_select(target, start, length)

    field.select = select_then_delete_all
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.NO_ORIGINAL) and uo.last_reason == o.FORGOTTEN
    assert inj.pasted == inj.copied == inj.kept == []
    assert field.calls[-1] == ("caret", "field-1", o.utf16_len(BEFORE + TEXT))
    assert uo.original_of(TEXT) is None


@pytest.mark.parametrize("code", status.REFUSED)
def test_a_permission_taken_away_since_the_look_at_the_field_changes_nothing_in_the_app(code):
    """From macOS 27.3 on the injector asks for it first, and then not for `send_if`."""
    class Refused(FakeInjector):
        def inject(self, text, *, send_if=None):
            self.kept.append(text)
            return code

    uo, field, _ = make()
    inj = Refused()
    assert uo.use(inj) == o.Used(o.COPIED, 6) and uo.last_reason == o.LOST
    assert inj.copied == [ORIGINAL] and inj.pasted == []
    assert field.calls[-1] == ("caret", "field-1", o.utf16_len(BEFORE + TEXT))


def test_a_delete_while_the_clipboard_is_written_sends_no_command_v():
    uo, field, _ = make()

    class Deleting(FakeInjector):
        def inject(self, text, *, send_if=None):
            uo.forget(TEXT)   # the row deleted while the injector writes
            return super().inject(text, send_if=send_if)

    inj = Deleting()
    assert uo.use(inj) == o.Used(o.NO_ORIGINAL)
    assert inj.pasted == [] and inj.copied == []
    # Already written when the drop landed: left on the clipboard, as a no-field paste leaves it.
    assert inj.kept == [ORIGINAL]
    assert not [c for c in field.calls if c[0] == "still"]   # it was not even asked
    assert uo.original_of(TEXT) is None


def test_a_swap_that_ends_after_a_delete_never_brings_the_paste_back():
    uo, field, _ = make()

    def delete_then_yes():
        uo.forget()   # past the last check: this Command-V was already on its way
        return True

    field.still = delete_then_yes
    assert uo.use(FakeInjector()).outcome == o.SWAPPED
    assert uo.original_of(TEXT) is None and not uo.already_in_place(TEXT, ORIGINAL)
    assert uo.use(FakeInjector()) == o.Used(o.NO_ORIGINAL)


# ---- the field is looked at once the paste has settled ------------------------------------------

def test_remember_asks_nothing_and_the_field_is_looked_at_once_the_paste_settles():
    uo, field, _ = make(settle=False)
    assert field.calls == []   # nothing on the dictation's path
    assert [seconds for seconds, _ in uo.later.pending] == [o.SETTLE_S]
    uo.later.run()
    assert field.captures() == 1
    assert uo.use(FakeInjector()).outcome == o.SWAPPED
    assert field.captures() == 1   # looked at once


def test_a_request_before_the_paste_settled_looks_itself_and_the_timer_then_does_nothing():
    uo, field, _ = make(settle=False)
    assert uo.use(FakeInjector()).outcome == o.SWAPPED and field.captures() == 1
    uo.later.run()
    assert field.captures() == 1


def test_a_request_waits_for_a_look_already_under_way_and_the_field_is_named_once():
    """Validator round 2, Nit 2: one look at a time. The timer's look is naming the field (its
    capture held on an event) when a request comes in on another thread: the request waits for
    that look instead of naming the field a second time, and goes on once it is done."""
    entered, release = threading.Event(), threading.Event()

    class SlowField(FakeField):
        def capture(self):
            first = self.captures() == 0
            target = super().capture()
            if first:
                entered.set()
                assert release.wait(5)
            return target

    field = SlowField(in_place(), at=END)
    later = Later()
    uo = UseOriginal(field, clock=Clock(), later=later)
    uo.remember(TEXT, ORIGINAL, in_field=True, start=o.utf16_len(BEFORE))
    timer = threading.Thread(target=later.run)
    timer.start()
    assert entered.wait(5)   # the timer's look is under way
    done = []
    request = threading.Thread(target=lambda: done.append(uo.use(FakeInjector())))
    request.start()
    request.join(0.2)
    assert request.is_alive() and done == []   # waiting for that look
    release.set()
    request.join(5)
    timer.join(5)
    assert not request.is_alive() and not timer.is_alive()
    assert done == [o.Used(o.SWAPPED, 6)] and field.captures() == 1


def test_a_newer_paste_or_a_forget_before_the_timer_means_nothing_is_looked_at():
    uo, field, _ = make(settle=False)
    (_, first), = uo.later.pending
    uo.remember("Kavya Labs ko mail karo.", "kavya labs ko mail karo", in_field=True)
    first()
    assert field.captures() == 0   # never for a paste that is no longer the last one
    uo.forget()
    uo.later.run()
    assert field.captures() == 0


@pytest.mark.parametrize("original", [None, "", TEXT])
def test_with_no_original_to_use_the_field_is_never_looked_at(original):
    uo, field, _ = make(original=original, settle=False)
    assert uo.later.pending == [] and field.calls == []


def test_a_timer_that_cannot_start_leaves_the_look_to_the_request():
    def broken(seconds, fn):
        raise RuntimeError("no thread")

    field = FakeField(in_place(), at=END)
    uo = UseOriginal(field, clock=Clock(), later=broken)
    uo.remember(TEXT, ORIGINAL, in_field=True, start=o.utf16_len(BEFORE))
    assert field.calls == [] and uo.use(FakeInjector()).outcome == o.SWAPPED


def test_can_try_is_false_once_the_field_could_not_be_named():
    uo, _, _ = make(target=None, settle=False)
    assert uo.can_try(TEXT, ORIGINAL)   # not looked at yet: worth stepping back for
    uo.later.run()
    assert not uo.can_try(TEXT, ORIGINAL)
    assert not UseOriginal(None, clock=Clock()).can_try(TEXT, ORIGINAL)


# ---- terminals ----------------------------------------------------------------------------------

@pytest.mark.parametrize("bundle", ["com.apple.Terminal", "com.googlecode.iterm2",
                                    "dev.warp.Warp-Stable", "com.mitchellh.ghostty",
                                    "net.kovidgoyal.kitty", "org.alacritty",
                                    "com.github.wez.wezterm", "co.zeit.hyper", "org.tabby",
                                    "com.raphaelamorim.rio", "dev.commandline.waveterm"])
def test_with_a_terminal_in_front_it_only_copies_and_reads_nothing(bundle):
    uo, field, _ = make(front_app=lambda: bundle, settle=False)
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 6) and uo.last_reason == o.TERMINAL
    assert inj.pasted == [] and inj.copied == [ORIGINAL]
    assert field.calls == []   # not even which field has the focus


def test_any_other_front_app_or_none_known_goes_on_to_the_checks():
    def unknown():
        raise RuntimeError("window server")

    for front in (lambda: "com.apple.TextEdit", lambda: None, unknown):
        uo, _, _ = make(front_app=front)
        assert uo.use(FakeInjector()).outcome == o.SWAPPED


def test_a_terminal_is_matched_on_whole_parts_of_its_bundle_id():
    assert o.is_terminal_app("COM.APPLE.TERMINAL") and o.is_terminal_app("dev.warp.Warp-Preview")
    assert not o.is_terminal_app("com.apple.TerminalHelper")
    assert not o.is_terminal_app(None) and not o.is_terminal_app("")


# ---- the minute counts time asleep --------------------------------------------------------------

def test_the_window_is_timed_on_a_clock_that_counts_sleep(monkeypatch):
    """On macOS time.monotonic stops while the Mac sleeps; CLOCK_MONOTONIC does not."""
    assert UseOriginal()._clock is o.clock_with_sleep
    asked = []
    monkeypatch.setattr(o.time, "clock_gettime", lambda which: asked.append(which) or 5000.0)
    assert o.clock_with_sleep() == 5000.0 and asked == [o.time.CLOCK_MONOTONIC]


def test_without_that_clock_it_falls_back_to_monotonic(monkeypatch):
    def missing(which):
        raise OSError("no such clock")

    monkeypatch.setattr(o.time, "clock_gettime", missing)
    monkeypatch.setattr(o.time, "monotonic", lambda: 42.0)
    assert o.clock_with_sleep() == 42.0
