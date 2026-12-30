"""Which app a paste went to, and what macOS calls it: for "Pasted in Mail" on the recording bar.
No real app is asked about: conftest stands in for the readers, and these tests pass their own
answers."""
import sys
import types

import pytest

from sayso import pasted_in, status
from sayso.app.engine import Engine
from sayso.app.state import AppState
from sayso.inject import FOCUS_TIMEOUT_S, Injector, focused_text_field
from test_inject import FakeClipboard, FakePaster

ASK_FOCUS = pasted_in.focused_element
ASK_MACOS = pasted_in.running_app   # the real ones, before conftest puts its stand-ins there
MAIL, SAFARI, WEB_PAGE, SPOTLIGHT, PANEL, HELPER = 11, 12, 13, 14, 15, 16
REGULAR, ACCESSORY, PROHIBITED = 0, 1, 2      # NSApplicationActivationPolicy


def app(bundle, name, policy=REGULAR):
    return types.SimpleNamespace(bundleIdentifier=lambda: bundle, localizedName=lambda: name,
                                 activationPolicy=lambda: policy)


APPS = {
    MAIL: app("com.apple.mail", "Mail"),
    SAFARI: app("com.apple.Safari", "Safari"),
    WEB_PAGE: app("com.apple.WebKit.WebContent", "https://kavyalabs.example"),
    SPOTLIGHT: app("com.apple.Spotlight", "Spotlight", ACCESSORY),
    PANEL: app("com.apple.appkit.xpc.openAndSavePanelService", "Open and Save Panel Service",
               PROHIBITED),
}


class Mac:
    """A made-up Mac behind the Accessibility functions. A field is (the process it runs in, the
    process of the window it is in). `focus` is the field that has the keyboard focus, None when
    no app says. An attribute in `silent` gets no answer in time."""

    TIMEOUT = -25204

    def __init__(self, focus=None, trusted=True):
        self.focus, self.trusted, self.silent, self.reads = focus, trusted, set(), []
        self.limited = False          # trusted, but for chosen apps only (macOS 27.3)

    def install(self, monkeypatch):
        ax = types.ModuleType("ApplicationServices")
        ax.kAXErrorSuccess, ax.kAXErrorNoValue, ax.kAXErrorAttributeUnsupported = 0, -25212, -25205
        ax.kAXValueCFRangeType = 4
        ax.AXIsProcessTrusted = lambda: self.trusted
        ax.AXIsProcessTrustedWithOptions = lambda _options: self.trusted and not self.limited
        ax.AXUIElementCreateSystemWide = lambda: "system"
        ax.AXUIElementSetMessagingTimeout = lambda element, s: self.reads.append(("timeout", s))
        ax.AXUIElementCopyAttributeValue = self.copy
        ax.AXUIElementIsAttributeSettable = lambda element, attribute, _: (0, True)
        ax.AXUIElementGetPid = lambda element, _: (0, element[0])
        ax.AXValueGetValue = lambda value, kind, _: (True, value)
        monkeypatch.setitem(sys.modules, "ApplicationServices", ax)
        monkeypatch.setattr(pasted_in, "focused_element", ASK_FOCUS)
        monkeypatch.setattr(pasted_in, "running_app", APPS.get)

    def copy(self, element, attribute, _):
        self.reads.append(attribute)
        if attribute == "AXFocusedUIElement":
            assert element == "system"
            error, answer = (0, self.focus) if self.focus else (-25212, None)
        else:
            error, answer = 0, {"AXRole": "AXTextArea", "AXSelectedTextRange": (9, 0),
                                "AXWindow": (element[1], element[1])}[attribute]
        # With an error, whatever comes along with it is not an answer.
        return (self.TIMEOUT if attribute in self.silent else error), answer


def field(pid, window=None):
    return (pid, pid if window is None else window)


@pytest.fixture
def mac(monkeypatch):
    m = Mac()
    m.install(monkeypatch)
    return m


def test_macos_is_asked_for_the_app_by_its_number(monkeypatch):
    asked = []
    appkit = types.ModuleType("AppKit")
    appkit.NSRunningApplication = types.SimpleNamespace(
        runningApplicationWithProcessIdentifier_=lambda pid: asked.append(pid) or APPS.get(pid))
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    assert ASK_MACOS(MAIL) is APPS[MAIL] and ASK_MACOS(HELPER) is None
    assert asked == [MAIL, HELPER]


def test_appkit_has_the_question_and_the_same_number_for_a_helper():
    appkit = pytest.importorskip("AppKit")
    assert hasattr(appkit.NSRunningApplication, "runningApplicationWithProcessIdentifier_")
    assert pasted_in.NO_WINDOWS == appkit.NSApplicationActivationPolicyProhibited


def test_the_app_is_named_while_the_field_in_focus_still_belongs_to_it(mac):
    mac.focus = field(MAIL)
    assert pasted_in.app_of(MAIL) == MAIL
    # One question to the app, with a limit to the wait, and none about its text.
    assert mac.reads == [("timeout", FOCUS_TIMEOUT_S), "AXFocusedUIElement"]
    mac.focus = field(SPOTLIGHT)      # it floats over the app that has the front window
    assert pasted_in.app_of(SPOTLIGHT) == SPOTLIGHT


def test_another_app_in_focus_after_the_paste_means_no_name(mac):
    mac.focus = field(SAFARI)
    assert pasted_in.app_of(MAIL) == 0


def test_a_field_that_did_not_say_before_the_paste_means_no_name_and_no_question(mac):
    mac.focus = field(MAIL)
    assert pasted_in.app_of(None) == 0 and mac.reads == []


def test_no_answer_after_the_paste_means_no_name(mac):
    assert pasted_in.app_of(MAIL) == 0                      # nothing has the focus
    mac.focus, mac.silent = field(MAIL), {"AXFocusedUIElement"}
    assert pasted_in.app_of(MAIL) == 0                      # no answer in time
    mac.silent, mac.trusted, mac.reads = set(), False, []
    assert pasted_in.app_of(MAIL) == 0 and mac.reads == []  # not allowed: not even asked


def test_allowed_for_chosen_apps_only_the_app_is_not_asked(mac, macos):
    macos(27, 3)
    mac.focus, mac.limited = field(MAIL), True
    assert pasted_in.app_of(MAIL) == 0 and mac.reads == []
    mac.limited = False
    assert pasted_in.app_of(MAIL) == MAIL


def test_a_web_page_is_named_after_the_app_whose_window_it_is_in(mac):
    """macOS runs pages in processes of their own, which it names after the site. That name is
    never used."""
    mac.focus = field(WEB_PAGE, SAFARI)
    assert pasted_in.app_of(WEB_PAGE) == SAFARI
    mac.focus = field(WEB_PAGE, MAIL)
    assert pasted_in.app_of(WEB_PAGE) == MAIL
    for window in (WEB_PAGE, PANEL, HELPER):                # not a window of an app
        mac.focus = field(WEB_PAGE, window)
        assert pasted_in.app_of(WEB_PAGE) == 0
    mac.focus, mac.silent = field(WEB_PAGE, SAFARI), {"AXWindow"}
    assert pasted_in.app_of(WEB_PAGE) == 0


@pytest.mark.parametrize("pid", [PANEL, HELPER])
def test_a_helper_without_a_name_people_know_is_not_named(mac, pid):
    mac.focus = field(pid, MAIL)
    assert pasted_in.app_of(pid) == 0


@pytest.mark.parametrize("name", ["focused_element", "window_of", "running_app"])
def test_a_question_macos_cannot_answer_is_not_an_error(mac, monkeypatch, name):
    def boom(*_):
        raise RuntimeError("no such app")

    mac.focus = field(WEB_PAGE, SAFARI)
    monkeypatch.setattr(pasted_in, name, boom)
    assert pasted_in.app_of(WEB_PAGE) == 0
    if name == "running_app":
        assert pasted_in.name_of(MAIL) == ""


# ---- from the paste to the bar ------------------------------------------------------------------

@pytest.fixture
def paste(mac):
    """One dictation through the real injector, engine wiring and state. `before` and `after` run
    just before and just after Command-V. Returns the number the bar gets, and the field that got
    the text."""
    def run(before=lambda: None, after=lambda: None, focus=focused_text_field):
        got = []

        class Paster(FakePaster):
            def paste(self):
                before()
                got.append(mac.focus)
                super().paste()
                after()

        clipboard = FakeClipboard()
        engine = Engine(AppState(), run_async=lambda fn: fn())
        injector = Injector(clipboard, Paster(clipboard), restore_clipboard=False,
                            paste_delay_ms=0, focus=focus)
        injector.on_paste, engine.bar_shows = engine._observe_paste, lambda: True
        assert injector.inject("Meera ko call karna.") == status.PASTED
        engine.state.observe_record({"status": "ok", "refined": "Meera ko call karna.",
                                     "injected": True})
        return engine.state.outcome().app, got[0]

    return run


def test_a_paste_with_nothing_in_between_names_its_app(mac, paste):
    mac.focus = field(MAIL)
    assert paste() == (MAIL, field(MAIL))


def test_a_switch_before_the_paste_names_no_app(mac, paste):
    """The field was asked before the clipboard was written. The text went to the second app."""
    mac.focus = field(MAIL)
    assert paste(before=lambda: setattr(mac, "focus", field(SAFARI))) == (0, field(SAFARI))


def test_a_switch_just_after_the_paste_names_no_app(mac, paste):
    mac.focus = field(MAIL)
    assert paste(after=lambda: setattr(mac, "focus", field(SAFARI))) == (0, field(MAIL))


def test_a_field_that_says_nothing_names_no_app(mac, paste):
    assert paste() == (0, None)


@pytest.mark.parametrize("silent", ["AXRole", "AXSelectedTextRange"])
def test_a_field_that_answers_only_in_part_names_no_app(mac, paste, silent):
    mac.focus, mac.silent = field(MAIL), {silent}
    assert paste() == (0, field(MAIL))


def test_spotlight_over_another_app_is_named_itself_or_not_at_all(mac, paste):
    mac.focus = field(SPOTLIGHT)
    assert paste() == (SPOTLIGHT, field(SPOTLIGHT))
    assert paste(focus=None) == (0, field(SPOTLIGHT))       # inject.detect_text_field = false
    mac.silent = {"AXSelectedTextRange"}
    assert paste() == (0, field(SPOTLIGHT))


def test_the_name_is_the_one_macos_shows(mac):
    assert pasted_in.name_of(MAIL) == "Mail"
    assert pasted_in.name_of(0) == "" and pasted_in.name_of(HELPER) == ""   # it has quit


@pytest.mark.parametrize("raw, shown", [
    ("\u200eWhatsApp", "WhatsApp"),                       # an invisible direction mark
    ("  Kavya\n Notes\t2 ", "Kavya Notes 2"),              # one line, single spaces
    ("Kavya\u2028Notes\u0000", "Kavya Notes"),
    ("\u202eliaM\u202c", "liaM"),                          # cannot turn the line around
    ("टिप्पणियाँ", "टिप्पणियाँ"),
    ("क्\u200dष नोट्स", "क्\u200dष नोट्स"),                  # a joiner that Hindi needs
    ("", ""), (None, ""), ("\u200e", ""), (" \n", ""),
])
def test_the_name_is_one_clean_line(monkeypatch, raw, shown):
    monkeypatch.setattr(pasted_in, "running_app", lambda pid: app("sh.example.notes", raw))
    assert pasted_in.name_of(5) == shown
