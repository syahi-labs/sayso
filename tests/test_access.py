"""sayso.access: the name macOS has for the permission to paste, and how much of it Sayso has. macOS
is a stand-in: nothing reads the permissions of the Mac this runs on."""
import platform
import subprocess
import sys

import pytest

from fakes import FakeTrust
from sayso import access
from sayso.app import permissions as pm

# The real ones, before conftest puts its stand-ins there.
READ_VERSION, FOR_EVERY_APP, CONSTANT = (access.macos_version, access._for_every_app,
                                         access._constant)

OLD, DEVICE_CONTROL, OVERRIDE = (
    ("Accessibility", "Accessibility"),
    ("Device Control and Data Access", "Device Control"),
    ("System & App Protection Override", "Protection Override"))


@pytest.fixture
def trust(monkeypatch):
    """`trust(state)` puts a Mac there that answers so, and returns it."""
    def install(state):
        mac = FakeTrust(state)
        monkeypatch.setitem(sys.modules, "ApplicationServices", mac)
        return mac
    return install


# Apple's names for the two words of the question "is it allowed for every app?", and made-up words.
WHICH_APP, EVERY_APP = ("kAXTrustedCheckOptionTargetBundleIdentifier",
                        "kAXTrustedCheckTargetAllApplications")
BOTH = {WHICH_APP: "which app", EVERY_APP: "every app"}


@pytest.fixture
def constants(monkeypatch):
    """`constants({name: word})` puts a macOS there that has these constants and no others. It
    returns the list of the names that are looked up. An exception as the word: looking fails so."""
    def install(there):
        looked_up = []

        def constant(name):
            looked_up.append(name)
            word = there.get(name, ValueError("symbol not found"))   # as ctypes says it
            if isinstance(word, Exception):
                raise word
            return word

        FOR_EVERY_APP.cache_clear()
        monkeypatch.setattr(access, "_constant", constant)
        monkeypatch.setattr(access, "_for_every_app", FOR_EVERY_APP)
        return looked_up
    yield install
    FOR_EVERY_APP.cache_clear()


@pytest.mark.parametrize("version, names", [
    ((0, 0), OLD), ((13, 6), OLD), ((15, 7), OLD), ((26, 0), OLD), ((26, 9), OLD),
    ((27, 0), DEVICE_CONTROL), ((27, 2), DEVICE_CONTROL),
    ((27, 3), OVERRIDE), ((27, 10), OVERRIDE), ((28, 0), OVERRIDE),
])
def test_the_setting_has_the_name_that_this_macos_gives_it(macos, version, names):
    macos(*version)
    assert (access.setting_name(), access.short_name()) == names
    assert access.can_choose_apps() == (version >= (27, 3))


@pytest.mark.parametrize("said, version", [
    ("26.3.1", (26, 3)), ("27.0.1", (27, 0)), ("27.3", (27, 3)), ("27.3.1", (27, 3)),
    ("27.10", (27, 10)), ("28", (28, 0)),
    ("", (0, 0)), ("27.x", (0, 0)),   # not known: as an old one, where nothing new is asked
])
def test_the_version_is_the_one_macos_says(monkeypatch, said, version):
    monkeypatch.setattr(platform, "mac_ver", lambda: (said, ("", "", ""), "arm64"))
    assert READ_VERSION.__wrapped__() == version


@pytest.mark.parametrize("version", [(27, 3), (28, 0)])
@pytest.mark.parametrize("state", [access.FULL, access.LIMITED, access.MISSING])
def test_from_27_3_on_access_for_chosen_apps_is_told_apart(macos, trust, version, state):
    macos(*version)
    trust(state)
    assert access.status() == state
    assert access.limited() == (state == access.LIMITED)


def test_the_words_are_looked_up_once_and_the_answer_every_time(macos, trust, constants):
    macos(27, 3)
    looked_up, mac = constants(BOTH), trust(access.LIMITED)
    assert access.status() == access.LIMITED
    mac.state = access.FULL           # the person has changed it in System Settings
    assert access.status() == access.FULL
    mac.state = access.MISSING        # taken out of the list
    assert access.status() == access.MISSING
    # The new question first: with full access, as with most people, there is no second one.
    new = {"which app": "every app"}
    assert mac.asked == [new, "trusted", new, new, "trusted"]
    assert looked_up == [WHICH_APP, EVERY_APP]


@pytest.mark.parametrize("version", [(27, 3), (28, 0)])
@pytest.mark.parametrize("there", [
    {}, {WHICH_APP: "which app"}, {EVERY_APP: "every app"},     # one or both are missing
    {**BOTH, WHICH_APP: None}, {**BOTH, EVERY_APP: None},       # there, with nothing in it
    {**BOTH, WHICH_APP: OSError("no such library")}, {**BOTH, EVERY_APP: RuntimeError("other")},
])
def test_without_both_words_of_macos_a_trusted_app_has_full_access(macos, trust, constants, version,
                                                                   there):
    """A mistake here must not stop Sayso for people who did everything right."""
    macos(*version)
    looked_up, mac = constants(there), trust(access.LIMITED)
    assert access.status() == access.FULL and access.limited() is False
    assert mac.asked == ["trusted"] * 2                         # there is no other question then
    assert len(looked_up) == len(set(looked_up))                # that is known after one look, too
    mac.state = access.MISSING
    assert access.status() == access.MISSING


@pytest.mark.parametrize("version", [(27, 3), (28, 0)])
@pytest.mark.parametrize("error", [RuntimeError("other"), TypeError("no such option"),
                                   AttributeError("no such function")])
def test_a_question_that_fails_is_not_a_no(macos, trust, version, error):
    macos(*version)
    mac = trust(access.LIMITED)

    def fails(options):
        mac.asked.append(options)
        raise error

    mac.AXIsProcessTrustedWithOptions = fails
    assert access.status() == access.FULL and len(mac.asked) == 2   # it was asked
    assert access.limited() is False
    mac.state = access.MISSING
    assert access.status() == access.MISSING


def test_the_words_come_from_the_macos_this_runs_on():
    """No stand-in, and no question: the real macOS is only asked for its constants. The first has
    been there for years, the two of the question came with 27.3, and must be there since."""
    ax = pytest.importorskip("ApplicationServices")
    assert CONSTANT("kAXTrustedCheckOptionPrompt") == ax.kAXTrustedCheckOptionPrompt
    with pytest.raises(ValueError):
        CONSTANT("kAXTrustedCheckOptionThatNoMacOSHas")
    options = FOR_EVERY_APP.__wrapped__()
    if options is None:
        assert READ_VERSION() < (27, 3), "macOS has other names for the two words now"
    else:
        assert options == {CONSTANT(WHICH_APP): CONSTANT(EVERY_APP)}
        assert all(isinstance(word, str) for pair in options.items() for word in pair)


@pytest.mark.parametrize("version", [(0, 0), (26, 0), (27, 0), (27, 2)])
def test_before_27_3_macos_is_asked_nothing_new(macos, trust, version):
    """conftest's stand-in fails when somebody looks for the words of the new question."""
    macos(*version)
    mac = trust(access.LIMITED)       # an answer that no such Mac gives: it must not be looked for
    assert access.status() == access.FULL and mac.asked == ["trusted"]
    mac.state = access.MISSING
    assert access.status() == access.MISSING and mac.asked == ["trusted"] * 2
    assert access.limited() is False and mac.asked == ["trusted"] * 2   # not even the old question


def test_a_paste_asks_first_from_27_3_on_and_never_before(macos, trust):
    for version in ((0, 0), (26, 0), (27, 0), (27, 2)):
        macos(*version)
        mac = trust(access.MISSING)
        assert access.before_paste() is None and mac.asked == []   # as Sayso always pasted there
    for version in ((27, 3), (28, 0)):
        macos(*version)
        for state in (access.FULL, access.LIMITED, access.MISSING):
            trust(state)
            assert access.before_paste() == state


def test_the_app_reads_it_here_and_reading_never_shows_a_question(macos, trust):
    """FakeTrust fails on any other option, and the one that asks the person is another."""
    macos(27, 3)
    for state in (access.FULL, access.LIMITED, access.MISSING):
        mac = trust(state)
        assert pm.MacPermissions().accessibility_status() == state
        assert len(mac.asked) == (1 if state == access.FULL else 2)


def test_a_caller_with_the_functions_at_hand_gives_them(macos, monkeypatch):
    macos(27, 3)
    monkeypatch.setitem(sys.modules, "ApplicationServices", None)   # an import of it would fail
    assert access.status(FakeTrust(access.LIMITED)) == access.LIMITED


def test_importing_it_loads_no_framework():
    code = ("import sys; import sayso.access; "
            "print([m for m in ('objc', 'ApplicationServices') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
