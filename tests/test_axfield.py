"""axfield.AXField: the focused field through Accessibility, for Use Original. Every
Accessibility function is a stand-in here; nothing reads a real field or asks for a permission."""
import pytest

from fakes import FakeInjector, FakeLater
from sayso import axfield, original as o
from sayso.axfield import AXField, Target
from sayso.original import FieldView

# kAXErrorSuccess, kAXErrorNoValue, kAXErrorAttributeUnsupported, kAXErrorCannotComplete
OK, NO_VALUE, UNSUPPORTED, CANNOT = 0, -25212, -25205, -25204
LOAD_AX = axfield.load_ax   # the real one, before conftest puts its stand-in there
FIELD, OTHER = "field", "other-field"
FIELD_TEXT = "Hi Kavya. Meera ko kal call karna."
PASTE = "Meera ko kal call karna."


def units(text):
    return text.encode("utf-16-le")


class FakeAX:
    """The Accessibility calls AXField makes, over one made-up field. Every call is recorded,
    so a test can say what was read and what was not."""

    kAXErrorSuccess = OK
    kAXErrorNoValue = NO_VALUE
    kAXErrorAttributeUnsupported = UNSUPPORTED
    kAXValueCFRangeType = 4

    def __init__(self, *, trusted=True, focused=FIELD, pid=42, role="AXTextArea", subrole=None,
                 subrole_err=NO_VALUE, selection=None, text=FIELD_TEXT, settle_after=0,
                 raise_on=None, limited=False):
        """`subrole_err`: what reading the subrole answers when there is none to give. `limited`:
        trusted, but for chosen apps only (macOS 27.3)."""
        self.trusted, self.focused, self.pid = trusted, focused, pid
        self.limited = limited
        self.role, self.subrole, self.text = role, subrole, text
        self.subrole_err = subrole_err
        caret = len(units(text)) // 2
        self.selection = (caret, 0) if selection is None else selection
        self.settle_after = settle_after    # selection read-backs before a set range shows
        self.raise_on = raise_on
        self.calls, self.timeouts, self.pending = [], [], None

    def _note(self, *call):
        self.calls.append(call)
        if self.raise_on is not None and call[0] == self.raise_on:
            raise RuntimeError("accessibility")

    def AXIsProcessTrusted(self):
        self._note("trusted")
        return self.trusted

    def AXIsProcessTrustedWithOptions(self, _options):
        self._note("trusted")
        return self.trusted and not self.limited

    def AXUIElementCreateSystemWide(self):
        return "system"

    def AXUIElementSetMessagingTimeout(self, element, seconds):
        self.timeouts.append((element, seconds))
        return OK

    def AXUIElementGetPid(self, element, _):
        self._note("pid", element)
        return (OK, self.pid) if element == self.focused else (CANNOT, None)

    def AXUIElementCopyAttributeValue(self, element, name, _):
        self._note("read", element, name)
        if element == "system" and name == "AXFocusedUIElement":
            return (OK, self.focused) if self.focused else (NO_VALUE, None)
        if name == "AXRole":
            return (OK, self.role) if self.role else (CANNOT, None)
        if name == "AXSubrole":
            return (OK, self.subrole) if self.subrole else (self.subrole_err, None)
        if name == "AXSelectedTextRange":
            if self.selection is False:
                return (CANNOT, None)
            if self.pending is not None:
                if self.settle_after <= 0:
                    self.selection, self.pending = self.pending, None
                else:
                    self.settle_after -= 1
            return OK, ("range", self.selection)
        return (CANNOT, None)

    def AXUIElementCopyParameterizedAttributeValue(self, element, name, param, _):
        self._note("read_range", element, name, param[1])
        if name != "AXStringForRange":
            return CANNOT, None
        start, length = param[1]
        raw = units(self.text)[2 * start:2 * (start + length)]
        return OK, raw.decode("utf-16-le")

    def AXUIElementSetAttributeValue(self, element, name, value):
        self._note("set", element, name, value[1])
        self.pending = value[1]
        return OK

    def AXValueCreate(self, kind, rng):
        assert kind == self.kAXValueCFRangeType
        return ("range", tuple(rng))

    def AXValueGetValue(self, value, kind, _):
        assert kind == self.kAXValueCFRangeType
        return True, value[1]

    def CFEqual(self, a, b):
        return a == b

    def names_read(self):
        return [c[2] for c in self.calls if c[0] == "read"] + [
            c[2] for c in self.calls if c[0] == "read_range"]


class Clock:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def field(ax, clock=None):
    clock = clock or Clock()
    return AXField(ax, sleep=clock.sleep, clock=clock)


def caret_after(text):
    return len(units(text)) // 2


END = caret_after(FIELD_TEXT)   # FakeAX's caret: the end of its text, just after the paste


# ---- capture --------------------------------------------------------------------------------

def test_capture_names_the_focused_field_and_its_app_and_reads_no_text():
    ax = FakeAX()
    assert field(ax).capture() == Target(42, FIELD)
    assert set(ax.names_read()) == {"AXFocusedUIElement"}
    assert ("system", axfield.TIMEOUT_S) in ax.timeouts and (FIELD, axfield.TIMEOUT_S) in ax.timeouts


@pytest.mark.parametrize("ax", [FakeAX(trusted=False), FakeAX(focused=None),
                                FakeAX(raise_on="read")])
def test_capture_without_an_answer_is_none(ax):
    assert field(ax).capture() is None


@pytest.mark.parametrize("ax", [FakeAX(trusted=False), FakeAX(limited=True)])
def test_without_a_grant_for_all_apps_nothing_else_is_asked(ax, macos):
    macos(27, 3)
    f = field(ax)
    assert f.capture() is None and f.look(Target(42, FIELD), 5, END) is None
    assert f.caret(Target(42, FIELD)) is None
    assert f.select(Target(42, FIELD), 0, 5) is False
    f.place_caret(Target(42, FIELD), 3)
    assert {c[0] for c in ax.calls} == {"trusted"}


def test_the_real_functions_have_every_name_the_field_uses():
    pytest.importorskip("ApplicationServices")
    ax = LOAD_AX()
    assert all(hasattr(ax, name) for name in (*axfield._NAMES, "CFEqual"))
    assert {"AXIsProcessTrusted", "AXIsProcessTrustedWithOptions"} <= set(axfield._NAMES)


def test_with_no_pyobjc_every_answer_is_no():
    # conftest already makes load_ax answer None on every test; a field built without `ax`
    # loads it lazily and must then say no to everything.
    f = AXField()
    assert f.capture() is None and f.look(Target(42, FIELD), 5, END) is None
    assert f.caret(Target(42, FIELD)) is None
    assert f.select(Target(42, FIELD), 0, 5) is False


# ---- look -----------------------------------------------------------------------------------

def test_look_reads_only_as_many_characters_as_were_pasted_before_the_caret():
    ax = FakeAX()
    length = o.utf16_len(PASTE)
    view = field(ax).look(Target(42, FIELD), length, END)
    caret = caret_after(FIELD_TEXT)
    assert view == FieldView(True, caret, PASTE)
    ranges = [c[3] for c in ax.calls if c[0] == "read_range"]
    assert ranges == [(caret - length, length)]
    assert "AXValue" not in ax.names_read()   # never the field's whole text


def test_look_counts_utf16_units():
    text = "Hi. मीरा को call करना 🙂"
    pasted = "मीरा को call करना 🙂"
    ax = FakeAX(text=text)
    view = field(ax).look(Target(42, FIELD), o.utf16_len(pasted), caret_after(text))
    assert view == FieldView(True, caret_after(text), pasted)


@pytest.mark.parametrize("ax", [FakeAX(focused=OTHER), FakeAX(pid=7)])
def test_another_field_or_app_with_the_focus_is_elsewhere_and_not_read(ax):
    view = field(ax).look(Target(42, FIELD), 5, END)
    assert view == FieldView(False, None, None)
    assert "AXSelectedTextRange" not in ax.names_read()
    assert "AXStringForRange" not in ax.names_read()


@pytest.mark.parametrize("ax", [FakeAX(role="AXSecureTextField"),
                                FakeAX(subrole="AXSecureTextField"),
                                FakeAX(role=None),
                                FakeAX(subrole_err=CANNOT)])
def test_a_password_field_or_one_whose_role_or_subrole_is_unknown_is_never_read(ax):
    """A subrole read that fails (a timeout, a busy app) is not "no subrole": not read."""
    assert field(ax).look(Target(42, FIELD), 5, END) is None
    assert "AXSelectedTextRange" not in ax.names_read()
    assert "AXStringForRange" not in ax.names_read()


@pytest.mark.parametrize("err", [NO_VALUE, UNSUPPORTED])
def test_a_field_with_no_subrole_is_read(err):
    ax = FakeAX(subrole_err=err)
    view = field(ax).look(Target(42, FIELD), o.utf16_len(PASTE), END)
    assert view == FieldView(True, caret_after(FIELD_TEXT), PASTE)


def test_the_error_names_it_compares_are_the_ones_macos_uses():
    ApplicationServices = pytest.importorskip("ApplicationServices")
    assert (ApplicationServices.kAXErrorNoValue, ApplicationServices.kAXErrorAttributeUnsupported,
            ApplicationServices.kAXErrorCannotComplete) == (NO_VALUE, UNSUPPORTED, CANNOT)
    assert {"kAXErrorNoValue", "kAXErrorAttributeUnsupported"} <= set(axfield._NAMES)


def test_a_selection_is_not_a_caret_and_nothing_is_read():
    ax = FakeAX(selection=(10, 4))
    assert field(ax).look(Target(42, FIELD), 5, 14) == FieldView(True, None, None)
    assert "AXStringForRange" not in ax.names_read()


def test_a_caret_closer_to_the_start_than_the_paste_is_long_reads_nothing():
    ax = FakeAX(selection=(3, 0))
    assert field(ax).look(Target(42, FIELD), 5, 3) == FieldView(True, 3, None)
    assert "AXStringForRange" not in ax.names_read()


def test_an_unreadable_selection_is_no_answer():
    assert field(FakeAX(selection=False)).look(Target(42, FIELD), 5, END) is None


def test_no_focused_element_or_a_read_that_raises_is_no_answer():
    assert field(FakeAX(focused=None)).look(Target(42, FIELD), 5, END) is None
    assert field(FakeAX(raise_on="read_range")).look(Target(42, FIELD), 5, END) is None
    assert field(FakeAX()).look("not a target", 5, END) is None


def test_look_reads_no_text_unless_the_caret_is_where_the_paste_ended():
    """Review round 2, Critical 1: the caret anywhere but where the paste ended (here, just after
    the same words earlier in the field) is answered with where it is, and nothing is read."""
    ax = FakeAX()
    view = field(ax).look(Target(42, FIELD), o.utf16_len(PASTE), END - 3)
    assert view == FieldView(True, END, None)
    assert "AXStringForRange" not in ax.names_read() and "AXValue" not in ax.names_read()


# ---- caret ------------------------------------------------------------------------------------

def test_caret_says_where_the_insertion_point_is_and_reads_no_text():
    ax = FakeAX()
    assert field(ax).caret(Target(42, FIELD)) == END
    assert ax.names_read() == ["AXRole", "AXSubrole", "AXSelectedTextRange"]
    assert (FIELD, axfield.TIMEOUT_S) in ax.timeouts


@pytest.mark.parametrize("ax", [FakeAX(role="AXSecureTextField"),
                                FakeAX(subrole="AXSecureTextField"),
                                FakeAX(role=None),
                                FakeAX(subrole_err=CANNOT)])
def test_a_password_fields_insertion_point_is_never_read(ax):
    assert field(ax).caret(Target(42, FIELD)) is None
    assert "AXSelectedTextRange" not in ax.names_read()


@pytest.mark.parametrize("ax", [FakeAX(selection=(10, 4)), FakeAX(selection=False),
                                FakeAX(trusted=False), FakeAX(raise_on="read")])
def test_a_selection_or_no_answer_is_no_insertion_point(ax):
    assert field(ax).caret(Target(42, FIELD)) is None


def test_caret_refuses_anything_but_a_target():
    assert field(FakeAX()).caret("not a target") is None


# ---- Use Original over AXField ----------------------------------------------------------------

THANKS = "Thanks."
NOTE = THANKS + "\nSee you at 5.\n" + THANKS   # the same words earlier, then pasted again


def pasted(ax):
    """The real UseOriginal over AXField, right after "Thanks." was pasted at the end of NOTE
    (clean-up changed "thanks"). The paste began where the selection was right before it, as
    the injector's focus question found it; the timer has not named the field yet."""
    later = FakeLater()
    uo = o.UseOriginal(field(ax), clock=lambda: 100.0, later=later)
    uo.remember(THANKS, "thanks", in_field=True,
                start=caret_after(NOTE) - o.utf16_len(THANKS))
    uo.later = later
    return uo


def named_after_the_paste(ax):
    """As `pasted`, once the timer has named the field and its insertion point."""
    uo = pasted(ax)
    uo.later.run()
    return uo


def test_with_the_caret_moved_just_after_the_same_words_earlier_nothing_is_replaced():
    """Review round 2, Critical 1, end to end: the caret clicked to just after the first
    "Thanks." The text before it is the same words, but not the paste: the original is only
    copied, nothing is selected, and no text is read."""
    ax = FakeAX(text=NOTE)
    uo = named_after_the_paste(ax)
    ax.selection = (caret_after(THANKS), 0)   # the click
    ax.calls.clear()
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 1) and uo.last_reason == o.MOVED
    assert inj.texts == [] and inj.copied == ["thanks"]
    assert not [c for c in ax.calls if c[0] in ("set", "read_range")]   # nothing selected, read


def test_a_click_just_after_the_same_words_before_the_field_is_named_is_only_copied():
    """Round 3 review, Low 1, end to end: the click lands in the half second before the field
    is named. Where the paste ended comes from the paste, not from that look, so the caret just
    after the first "Thanks." is not taken for it: copied, nothing selected, no text read."""
    ax = FakeAX(text=NOTE)
    uo = pasted(ax)
    ax.selection = (caret_after(THANKS), 0)   # the click, before the look
    uo.later.run()
    ax.calls.clear()
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.COPIED, 1) and uo.last_reason == o.NO_CARET
    assert inj.texts == [] and inj.copied == ["thanks"]
    assert not [c for c in ax.calls if c[0] in ("set", "read_range")]
    assert "AXSelectedTextRange" not in ax.names_read()   # nothing asked at the request


def test_with_the_caret_still_after_the_paste_it_is_replaced():
    ax = FakeAX(text=NOTE)
    uo = named_after_the_paste(ax)
    inj = FakeInjector()
    assert uo.use(inj) == o.Used(o.SWAPPED, 1)
    end = caret_after(NOTE)
    length = o.utf16_len(THANKS)
    assert [c[3] for c in ax.calls if c[0] == "read_range"] == [(end - length, length)]
    assert [c[3] for c in ax.calls if c[0] == "set"] == [(end - length, length)]
    assert inj.texts == ["thanks"]


# ---- select and place_caret -------------------------------------------------------------------

def test_select_sets_the_range_and_waits_until_it_shows():
    ax = FakeAX(settle_after=3)   # as a browser, a moment later
    clock = Clock()
    assert field(ax, clock).select(Target(42, FIELD), 10, 24) is True
    assert [c for c in ax.calls if c[0] == "set"] == [("set", FIELD, "AXSelectedTextRange",
                                                       (10, 24))]
    assert clock.slept == [axfield.SELECT_POLL_S] * 3


def test_a_selection_that_never_shows_is_a_failure():
    ax = FakeAX(settle_after=10_000)
    clock = Clock()
    assert field(ax, clock).select(Target(42, FIELD), 10, 24) is False
    assert clock.now >= axfield.SELECT_WAIT_S


@pytest.mark.parametrize("start, length", [(-1, 4), (0, -1)])
def test_select_refuses_a_range_before_the_start(start, length):
    ax = FakeAX()
    assert field(ax).select(Target(42, FIELD), start, length) is False
    assert not [c for c in ax.calls if c[0] == "set"]


def test_select_never_raises():
    assert field(FakeAX(raise_on="set")).select(Target(42, FIELD), 1, 2) is False


def test_place_caret_sets_an_empty_selection_and_never_raises():
    ax = FakeAX()
    field(ax).place_caret(Target(42, FIELD), 34)
    assert [c for c in ax.calls if c[0] == "set"] == [("set", FIELD, "AXSelectedTextRange",
                                                       (34, 0))]
    field(FakeAX(raise_on="set")).place_caret(Target(42, FIELD), 34)   # no raise


def test_a_struct_shaped_range_is_read_too():
    class Range:
        location, length = 12, 0

    ax = FakeAX()
    ax.AXValueGetValue = lambda value, kind, _: (True, Range())
    assert field(ax).look(Target(42, FIELD), 50, 12) == FieldView(True, 12, None)


# ---- still_selected ---------------------------------------------------------------------------

def test_still_selected_is_true_only_for_that_range_in_that_field_and_reads_no_text():
    ax = FakeAX(selection=(10, 24))
    f = field(ax)
    assert f.still_selected(Target(42, FIELD), 10, 24) is True
    assert f.still_selected(Target(42, FIELD), 10, 23) is False   # not the same selection
    assert "AXStringForRange" not in ax.names_read() and "AXValue" not in ax.names_read()


@pytest.mark.parametrize("ax", [FakeAX(focused=OTHER, selection=(10, 24)),
                                FakeAX(pid=7, selection=(10, 24)),
                                FakeAX(focused=None),
                                FakeAX(trusted=False, selection=(10, 24)),
                                FakeAX(selection=False),
                                FakeAX(raise_on="read", selection=(10, 24))])
def test_still_selected_without_a_certain_yes_is_false(ax):
    assert field(ax).still_selected(Target(42, FIELD), 10, 24) is False


def test_still_selected_refuses_anything_but_a_target():
    assert field(FakeAX(selection=(10, 24))).still_selected("not a target", 10, 24) is False