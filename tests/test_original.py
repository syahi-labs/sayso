"""Use Original (original.py): the words before clean-up replace the last paste only when
Accessibility shows that paste exactly where Sayso left it; anything less certain copies the
original and changes nothing in the app. Accessibility and the injector are stand-ins here: no
real field is read and no key is sent."""
import unicodedata

import pytest

from sayso import original as o
from sayso.original import FieldView, UseOriginal

TEXT = "Meera ko kal call karna."
ORIGINAL = "umm meera ko kal call karna"
BEFORE = "Hi Kavya. "   # what the field held before the paste


class FakeField:
    """original.Field as data: what `look` answers and whether `select` works. Records each
    call; reads nothing real."""

    def __init__(self, view=None, *, select_ok=True, target="field-1"):
        self.view, self.select_ok, self.target = view, select_ok, target
        self.calls = []

    def capture(self):
        self.calls.append("capture")
        if isinstance(self.target, Exception):
            raise self.target
        return self.target

    def look(self, target, length):
        self.calls.append(("look", target, length))
        if isinstance(self.view, Exception):
            raise self.view
        return self.view

    def select(self, target, start, length):
        self.calls.append(("select", target, start, length))
        if isinstance(self.select_ok, Exception):
            raise self.select_ok
        return self.select_ok

    def place_caret(self, target, offset):
        self.calls.append(("caret", target, offset))

    def selected(self):
        return [c for c in self.calls if c[0] == "select"]

    def looked(self):
        return [c for c in self.calls if c[0] == "look"]


class FakeInjector:
    """The injector's two ways out: a paste (Command-V) and a copy. Sends no key."""

    def __init__(self, outcome="pasted"):
        self.outcome, self.pasted, self.copied = outcome, [], []

    def inject(self, text):
        if isinstance(self.outcome, Exception):
            raise self.outcome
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


def make(view=IN_PLACE, *, select_ok=True, text=TEXT, original=ORIGINAL, in_field=True,
         target="field-1"):
    field = FakeField(in_place(text) if view is IN_PLACE else view, select_ok=select_ok,
                      target=target)
    clock = Clock()
    uo = UseOriginal(field, clock=clock)
    uo.remember(text, original, in_field=in_field)
    return uo, field, clock


# ---- the safe path ------------------------------------------------------------------------------

def test_the_original_replaces_the_paste_still_just_before_the_caret():
    uo, field, _ = make()
    inj = FakeInjector()
    used = uo.use(inj)
    assert used == o.Used(o.SWAPPED, 6) and uo.last_reason == ""
    length = o.utf16_len(TEXT)
    caret = o.utf16_len(BEFORE + TEXT)
    # Exactly the pasted text is read and selected, then the original is pasted over it.
    assert field.looked() == [("look", "field-1", length)]
    assert field.selected() == [("select", "field-1", caret - length, length)]
    assert inj.pasted == [ORIGINAL] and inj.copied == []
    assert not [c for c in field.calls if c[0] == "caret"]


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
    assert field.looked() == [("look", "field-1", length)]
    assert field.selected()[0][2:] == (o.utf16_len(BEFORE + text) - length, length)


# "raaz" in Devanagari with za as one code point (U+095B), and as ja plus nukta.
RAAZ = "\u0930\u093e\u095b"
RAAZ_DECOMPOSED = "\u0930\u093e\u091c\u093c"


def test_the_text_before_the_caret_is_compared_after_nfc():
    text = RAAZ + " ko call karo."
    stored = RAAZ_DECOMPOSED + " ko call karo."   # as a field may keep it
    assert stored != text and unicodedata.normalize("NFC", stored) == unicodedata.normalize(
        "NFC", text)
    view = FieldView(True, o.utf16_len(BEFORE + text) + 5, stored)
    uo, _, _ = make(view, text=text, original="raaz ko call karo")
    assert uo.use(FakeInjector()).outcome == o.SWAPPED


def test_a_paste_at_the_very_start_of_the_field_is_replaced():
    uo, field, _ = make(FieldView(True, o.utf16_len(TEXT), TEXT))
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
    (FieldView(True, 40, None), o.CHANGED),                 # the text could not be read
    (FieldView(True, 5, None), o.CHANGED),                  # the caret is inside the paste
    (FieldView(True, 40, TEXT[:-1] + "!"), o.CHANGED),      # edited since
    (FieldView(True, 40, "a ko kal call karna. Hi"), o.CHANGED),   # typed after it
])
def test_anything_less_than_the_paste_right_before_the_caret_copies(view, reason):
    uo, field, _ = make(view)
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 6)
    assert_copied_only(uo, field, inj, reason)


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


def test_a_focus_that_left_the_field_at_the_paste_is_reported_as_copied():
    uo, field, _ = make()
    inj = FakeInjector(outcome="copied_no_field")
    assert uo.use(inj).outcome == o.COPIED and uo.last_reason == o.NOT_PASTED
    assert field.calls[-1][0] == "caret"
    # Still the last paste's original: a later request may try again.
    assert uo.original_of(TEXT) == ORIGINAL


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
    uo.forget("Kavya Labs ko mail karo.", "kavya labs ko mail karo")
    assert uo.original_of(TEXT) == ORIGINAL
    uo.forget(" " + TEXT, ORIGINAL + " ")
    assert uo.original_of(TEXT) is None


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


# ---- check, has_original ------------------------------------------------------------------------

def test_check_is_pure_and_names_the_first_reason():
    last = o.LastPaste(TEXT, ORIGINAL, 0.0, "field-1")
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
    assert why in o.shortcut_problem(chord)
    assert o.shortcut_problem(chord).startswith("hotkey.use_original")


def test_the_shortcut_may_not_be_the_dictation_shortcut():
    assert o.shortcut_problem(o.DEFAULT_SHORTCUT, "<fn>|<alt_r>") is None
    assert "dictation shortcut" in o.shortcut_problem("<cmd>+<ctrl>+z", "<fn>|<ctrl>+<cmd>+z")
    assert o.shortcut_problem("", "<fn>") is None


def test_describe_shortcut_in_the_order_macos_writes_it():
    assert o.describe_shortcut(o.DEFAULT_SHORTCUT) == "Control-Command-Z"
    assert o.describe_shortcut("<cmd>+<shift>+<ctrl>+z") == "Control-Shift-Command-Z"
    assert o.describe_shortcut("<cmd>+<alt>+7") == "Option-Command-7"
    assert o.describe_shortcut("") == "" and o.describe_shortcut("<alt>+z") == ""


def test_the_default_is_the_config_default():
    from sayso.config import HotkeyCfg

    assert HotkeyCfg().use_original == o.DEFAULT_SHORTCUT == "<ctrl>+<cmd>+z"
