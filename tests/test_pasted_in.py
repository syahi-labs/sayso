"""Which app a paste went to, and what macOS calls it: for "Pasted in Mail" on the recording bar.
No real app is asked about: conftest stands in for the two readers, and these tests pass their
own answers."""
import sys
import types

import pytest

from sayso import pasted_in, styles

ASK_MACOS = pasted_in.running_app   # the real one, before conftest puts its stand-in there
MAIL, SAFARI, WEB_PAGE, SPOTLIGHT, PANEL, HELPER = 11, 12, 13, 14, 15, 16
REGULAR, ACCESSORY, PROHIBITED = 0, 1, 2      # NSApplicationActivationPolicy


def app(bundle, name, policy=REGULAR):
    return types.SimpleNamespace(bundleIdentifier=lambda: bundle, localizedName=lambda: name,
                                 activationPolicy=lambda: policy)


APPS = {
    MAIL: app("com.apple.mail", "Mail"),
    SAFARI: app("com.apple.Safari", "Safari"),
    WEB_PAGE: app("com.apple.WebKit.WebContent", "https://kavyalabs.example", PROHIBITED),
    SPOTLIGHT: app("com.apple.Spotlight", "Spotlight", ACCESSORY),
    PANEL: app("com.apple.appkit.xpc.openAndSavePanelService", "Open and Save Panel Service",
               PROHIBITED),
}


@pytest.fixture
def front(monkeypatch):
    """The app list above, and a front window that the test chooses."""
    owner = {"pid": None, "asked": 0}

    def frontmost_pid():
        owner["asked"] += 1
        return owner["pid"]

    monkeypatch.setattr(pasted_in, "running_app", APPS.get)
    monkeypatch.setattr(styles, "frontmost_pid", frontmost_pid)
    return owner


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


def test_the_app_is_the_one_the_field_belongs_to(front):
    """Not the one with the front window: a search field over every app has its own process."""
    front["pid"] = MAIL
    assert pasted_in.app_of(MAIL) == MAIL
    assert pasted_in.app_of(SPOTLIGHT) == SPOTLIGHT
    assert front["asked"] == 0


def test_a_web_page_counts_as_the_app_that_shows_it(front):
    """macOS runs pages in processes of their own, which it names after the site. That name is
    never used."""
    front["pid"] = SAFARI
    assert pasted_in.app_of(WEB_PAGE) == SAFARI


def test_with_no_process_known_it_is_the_app_with_the_front_window(front):
    """An app that tells Accessibility nothing about its text field (many Electron apps)."""
    front["pid"] = SAFARI
    assert pasted_in.app_of(None) == SAFARI


@pytest.mark.parametrize("pid", [PANEL, HELPER])
def test_a_helper_without_a_name_people_know_is_not_named_nor_guessed(front, pid):
    front["pid"] = MAIL
    assert pasted_in.app_of(pid) == 0


@pytest.mark.parametrize("owner", [None, PANEL, WEB_PAGE, HELPER])
def test_a_front_window_that_belongs_to_no_app_is_not_named(front, owner):
    front["pid"] = owner
    assert pasted_in.app_of(None) == 0 and pasted_in.app_of(WEB_PAGE) == 0


def test_a_question_macos_cannot_answer_is_not_an_error(front, monkeypatch):
    def boom(*_):
        raise styles.FrontAppUnavailable("no window server")

    monkeypatch.setattr(styles, "frontmost_pid", boom)
    assert pasted_in.app_of(None) == 0
    monkeypatch.setattr(pasted_in, "running_app", boom)
    assert pasted_in.app_of(MAIL) == 0 and pasted_in.name_of(MAIL) == ""


def test_the_name_is_the_one_macos_shows(front):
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
