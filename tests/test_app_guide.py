"""The setup guide: one step at a time, its buttons, polling, the Globe key and Language display
steps, Try it and the saved progress. Permissions, the model, the Globe key setting and the store
are all fakes: nothing here prompts, downloads, reads the real Globe setting or writes outside a
temp folder."""
import ast
import json
import re
import sys
import types
import unicodedata
from pathlib import Path

import pytest

from app_fakes import FakePermissions, FakeSource, run_now
from sayso import access, config, globe
from sayso.app import download as dl, errors, guide as g, menu_model as mm, permissions as pm
from sayso.app.permissions import (MIC_DENIED, MIC_GRANTED, MIC_RESTRICTED, MIC_UNDETERMINED,
                                   PANE_ACCESSIBILITY, PANE_DICTATION, PANE_INPUT_MONITORING,
                                   PANE_KEYBOARD, PANE_MICROPHONE)

EM_DASH = "\N{EM DASH}"


def make(perms=None, source="absent", running=False, store=None, opened=True, **kw):
    """A guide as the window shows it: built, then opened (`resume()`, which reads the Globe key
    settings). The Language display step is on here so its code stays covered; the tests that pin the
    shipped default pass `script_step=None`."""
    perms = perms or FakePermissions()
    if source is None:
        download = None
    else:
        download = dl.ModelDownload(FakeSource(present=(source == "present")), run_async=run_now,
                                    free_bytes=lambda _p: 10 ** 12)
    kw.setdefault("script_step", True)
    guide = g.Guide(perms, download, hotkey_words="Fn", engine_running=lambda: running,
                    store=store, **kw)
    if opened:
        guide.resume()
    return guide, perms, download


def statuses(guide):
    return {r.step: r.status for r in guide.rows()}


def every_view(guide):
    """The view of every step, as the window would draw it."""
    out = []
    for step in guide.steps():
        guide.go_to(step)
        out.append(guide.view())
    return out


def view_text(view):
    return " ".join([view.heading, view.message, view.detail, view.primary])


# ---- the Language display step: on as shipped, since the output follows it -------------------

def test_the_language_display_step_is_on_as_shipped():
    """The dictation output follows refine.hindi_script (pipeline.wants_roman), so the guide asks
    for it: a guide with everything else done still has this one question."""
    assert g.HINDI_SCRIPT_STEP is True
    perms = FakePermissions()
    perms.grant_all()
    guide, _, _ = make(perms, source="present", script_step=None,
                       store=g.MemoryStore({"welcomed": True, "tried": True}))
    assert g.SCRIPT in guide.steps() and g.SCRIPT in [r.step for r in guide.rows()]
    assert guide.status(g.SCRIPT) == "todo"
    assert not guide.finished() and guide.step == g.SCRIPT
    guide.primary()                                        # Devanagari, the default, is saved
    assert guide.status(g.SCRIPT) == "done" and guide.finished()


def test_with_the_language_display_step_switched_off_nothing_asks_for_it():
    perms = FakePermissions()
    perms.grant_all()
    guide, _, _ = make(perms, source="present", script_step=False,
                       store=g.MemoryStore({"welcomed": True, "tried": True}))
    assert g.SCRIPT not in guide.steps() and g.SCRIPT not in [r.step for r in guide.rows()]
    assert guide.status(g.SCRIPT) == "skipped"
    assert guide.finished() and guide.step == g.FINISHED   # nothing left to ask
    guide.go_to(g.SCRIPT)
    assert guide.step == g.FINISHED                         # cannot be shown at all


def test_after_the_globe_key_the_guide_asks_about_hindi_words_then_try_it():
    perms = FakePermissions(globe=2)
    perms.grant_all()
    perms.globe = 2
    guide, _, _ = make(perms, source="present", script_step=None,
                       store=g.MemoryStore({"welcomed": True}))
    assert guide.step == g.GLOBE_KEY
    guide.skip()
    assert guide.step == g.SCRIPT
    assert guide.view().total == len(g.STEPS)
    guide.primary()
    assert guide.step == g.TRY_IT


def test_with_the_language_display_step_off_globe_key_goes_straight_to_try_it():
    perms = FakePermissions(globe=2)
    perms.grant_all()
    perms.globe = 2
    guide, _, _ = make(perms, source="present", script_step=False,
                       store=g.MemoryStore({"welcomed": True}))
    assert guide.step == g.GLOBE_KEY
    guide.skip()
    assert guide.step == g.TRY_IT
    assert guide.view().total == len(g.STEPS) - 1


def test_the_language_display_step_saves_a_setting_the_config_file_accepts():
    assert ("refine", "hindi_script") in config.CHOICE_KEYS
    guide, _, _ = make(script_step=True)
    assert g.SCRIPT in guide.steps()


# ---- reading the Globe key settings ------------------------------------------------------------

def test_building_the_guide_reads_no_globe_or_dictation_setting():
    """The app builds the guide at start-up and again on Try Again; neither reads them."""
    perms = FakePermissions(globe=2, dictation=True)
    guide, _, _ = make(perms, opened=False)
    guide.refresh()
    guide.rows()
    assert perms.globe_reads == 0 and perms.dictation_reads == 0
    guide.resume()                          # the window opens
    assert perms.globe_reads == 1 and perms.dictation_reads == 1


# ---- one step at a time ------------------------------------------------------------------------

def test_a_fresh_mac_starts_at_welcome_with_every_step_open():
    guide, _, _ = make(FakePermissions(globe=2))
    assert guide.step == g.WELCOME and guide.current_step() == g.WELCOME
    assert guide.steps() == list(g.STEPS)
    assert set(statuses(guide).values()) == {"todo"}
    assert not guide.setup_complete()


def test_opening_the_guide_prompts_for_nothing_and_writes_nothing():
    store = g.MemoryStore()
    guide, perms, download = make(store=store)
    guide.refresh()
    every_view(guide)
    guide.rows()
    assert perms.calls == [] and store.data == {} and download.source.fetches == 0


def test_the_welcome_step_makes_the_promise_with_a_hinglish_example_and_the_privacy_line():
    guide, _, _ = make()
    view = guide.view()
    assert view.heading == "Welcome to Sayso" and view.primary == "Continue"
    assert "Hindi, English or both" in view.message and g.EXAMPLE in view.message
    assert view.detail == mm.PRIVACY_LINE
    assert not view.can_back and not view.can_skip


def test_continue_on_welcome_moves_to_the_microphone_and_is_remembered():
    store = g.MemoryStore()
    guide, _, _ = make(store=store)
    guide.primary()
    assert guide.step == g.MICROPHONE
    assert store.data["welcomed"] is True
    assert statuses(guide)[g.WELCOME] == "done"


def test_each_step_has_exactly_one_default_button_label():
    guide, _, _ = make()
    for view in every_view(guide):
        assert view.primary, view.step
        assert view.primary in (g.CONTINUE, g.DONE_BUTTON, "Allow Microphone",
                                "Allow Accessibility", "Allow Input Monitoring", "Download",
                                g.OPEN_KEYBOARD_SETTINGS, g.OPEN_SYSTEM_SETTINGS, "Try Again")


def test_continue_skips_steps_that_are_already_done():
    perms = FakePermissions()
    perms.grant_all()
    guide, _, _ = make(perms, source="present")
    assert guide.step == g.WELCOME
    guide.primary()
    assert guide.step == g.SCRIPT   # permissions, model and Globe key were all done already


def test_back_goes_to_the_previous_step_even_when_it_is_done():
    guide, _, _ = make()
    guide.primary()
    assert guide.can_back()
    guide.back()
    assert guide.step == g.WELCOME and not guide.can_back()
    guide.back()
    assert guide.step == g.WELCOME


def test_required_steps_cannot_be_skipped():
    guide, _, _ = make()
    for step in (g.WELCOME, g.MICROPHONE, g.ACCESSIBILITY, g.INPUT_MONITORING, g.MODEL, g.SCRIPT):
        guide.go_to(step)
        assert not guide.view().can_skip, step
        guide.skip()
        assert guide.step == step


def test_the_step_counter_counts_only_the_steps_that_apply():
    guide, _, _ = make(source=None, uses_fn=False)
    assert g.MODEL not in guide.steps() and g.GLOBE_KEY not in guide.steps()
    guide.go_to(g.FINISHED)
    view = guide.view()
    assert view.number == view.total == len(g.STEPS) - 2
    guide.go_to(g.MODEL)   # not on this Mac: ignored
    assert guide.step == g.FINISHED


# ---- permissions -------------------------------------------------------------------------------

def test_the_microphone_button_asks_once_while_undetermined():
    guide, perms, _ = make(FakePermissions(mic=MIC_UNDETERMINED))
    guide.go_to(g.MICROPHONE)
    assert guide.view().primary == "Allow Microphone"
    guide.primary()
    assert perms.calls == ["request_mic"]


def privacy_section(title):
    """The text of one `### title` section of PRIVACY.md, up to the next heading."""
    text = (Path(__file__).resolve().parents[1] / "PRIVACY.md").read_text(encoding="utf-8")
    start = text.index(f"\n### {title}\n") + len(title) + 6
    return text[start:re.search(r"\n#{2,3} ", text[start:]).start() + start]


def mic_prompt():
    """NSMicrophoneUsageDescription from the app's spec: the text of the macOS prompt that the
    Allow Microphone button raises."""
    spec = (Path(__file__).resolve().parents[1] / "packaging" / "sayso.spec").read_text(
        encoding="utf-8")
    tree = ast.parse(spec)
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "NSMicrophoneUsageDescription":
                    return ast.literal_eval(value)
    raise AssertionError("no NSMicrophoneUsageDescription in the spec")


def mic_claim(text):
    """What a piece of copy says about when the microphone is open: "dictating or testing", or
    "running". A microphone check opens it as well, so "only while you dictate" is not enough."""
    low = " ".join(text.lower().split())
    testing = ("only while you dictate or test it" in low
               or "only while you dictate, or for half a second when you start a microphone check "
                  "yourself" in low)
    running = "stays open" in low or "keeps the microphone open" in low
    assert testing != running, f"says both or neither: {text!r}"
    return "dictating or testing" if testing else "running"


def test_the_microphone_text_matches_the_privacy_page():
    """The guide's Microphone step, the macOS microphone prompt and every page must say what
    PRIVACY.md says about when the microphone is open, so they cannot drift apart again."""
    privacy = privacy_section("Microphone")
    guide, _, _ = make(FakePermissions(mic=MIC_UNDETERMINED))
    guide.go_to(g.MICROPHONE)
    message = guide.view().message
    assert message.startswith("So Sayso can hear you.")
    assert mic_claim(message) == mic_claim(privacy)
    for page in ("README.md", "docs/install.md", "docs/settings.md"):
        text = (Path(__file__).resolve().parents[1] / page).read_text(encoding="utf-8")
        said = [line for line in text.splitlines() if "microphone is open" in line.lower()]
        assert said and all(mic_claim(line) == mic_claim(privacy) for line in said), page
    assert mic_claim(mic_prompt()) == mic_claim(privacy)
    if mic_claim(privacy) == "dictating or testing":
        assert "captured" in privacy and "nothing is captured" in message.lower()
        assert "indicator is off" in privacy and "indicator" in message


def test_a_denied_microphone_opens_the_right_pane_instead_of_asking_again():
    guide, perms, _ = make(FakePermissions(mic=MIC_DENIED))
    guide.go_to(g.MICROPHONE)
    assert guide.view().primary == "Open System Settings"
    assert "Microphone access is off" in guide.view().message
    guide.primary()
    assert perms.calls == [f"open:{PANE_MICROPHONE}"]


def test_a_restricted_microphone_says_to_ask_whoever_manages_the_mac():
    guide, _, _ = make(FakePermissions(mic=MIC_RESTRICTED))
    guide.go_to(g.MICROPHONE)
    assert "manages this Mac" in guide.view().message


def test_accessibility_says_it_is_to_paste_and_prompts_first_then_opens_the_pane():
    guide, perms, _ = make()
    guide.go_to(g.ACCESSIBILITY)
    view = guide.view()
    assert view.primary == "Allow Accessibility" and "paste your words" in view.message
    assert view.detail == g.UNSIGNED_NOTE and view.link == (g.LEARN_MORE, g.UNSIGNED_LINK)
    guide.primary()
    assert perms.calls == ["prompt_ax"]
    assert guide.view().primary == "Open System Settings"
    guide.primary()
    assert perms.calls == ["prompt_ax", f"open:{PANE_ACCESSIBILITY}"]


OLD_WAY = "So Sayso can paste your words where your cursor is. Turn on Sayso in the list."
NEW_WAY = ("So Sayso can paste your words where your cursor is. In System Settings, click the plus "
           "button, choose Sayso, then choose Override System Protections, not Choose Apps. macOS then "
           "shows several warnings, because this permission covers your whole Mac. Confirm each one.")
CHOSEN_APPS_ONLY = ("Sayso is allowed for chosen apps only. That is not enough: Sayso cannot paste. In "
                    "System Settings, remove Sayso with the minus button, add it again with the plus "
                    "button, and this time choose Override System Protections, not Choose Apps.")
FIRST_OUT = "If Sayso is in the list already, remove it with the minus button first."
REOPEN = "If you already chose Override System Protections, quit and reopen Sayso."
REQUEST, PANE = "prompt_ax", f"open:{PANE_ACCESSIBILITY}"


@pytest.mark.parametrize("version, name, short, words, detail", [
    ((26, 0), "Accessibility", "Accessibility", OLD_WAY, g.UNSIGNED_NOTE),
    ((27, 0), "Device Control and Data Access", "Device Control", OLD_WAY, g.UNSIGNED_NOTE),
    ((27, 3), "System & App Protection Override", "Protection Override", NEW_WAY,
     f"{FIRST_OUT} {g.UNSIGNED_NOTE}"),
])
def test_the_step_names_the_setting_as_this_macos_does_and_says_what_to_do(macos, version, name,
                                                                           short, words, detail):
    macos(*version)
    guide, perms, _ = make()
    guide.go_to(g.ACCESSIBILITY)
    view = guide.view()
    assert (view.heading, view.primary, view.message) == (name, f"Allow {name}", words)
    assert view.detail == detail and view.status == g.TODO
    assert view.link == (g.LEARN_MORE, g.UNSIGNED_LINK)
    assert {r.step: r.title for r in guide.rows()}[g.ACCESSIBILITY] == short
    perms.ax = True
    guide.poll()
    view = guide.view()
    assert (view.heading, view.primary, view.message) == (name, "Continue", "Allowed.")
    assert view.status == g.DONE and perms.calls == []


@pytest.mark.parametrize("step, ask, pane", [
    (g.ACCESSIBILITY, REQUEST, PANE),
    (g.INPUT_MONITORING, "request_im", f"open:{PANE_INPUT_MONITORING}")])
@pytest.mark.parametrize("version", [(26, 0), (27, 0), (27, 2), (27, 3)])
def test_what_the_button_of_these_two_steps_does(macos, version, step, ask, pane):
    """From 27.3 on asking shows no question. It puts Sayso behind the plus button of the pane, also
    when the person has just taken it out of the list."""
    macos(*version)
    first, second = ([ask, pane], [ask, pane]) if version >= (27, 3) else ([ask], [pane])
    guide, perms, _ = make()
    guide.go_to(step)
    assert guide.view().primary.startswith("Allow ")
    guide.primary()
    assert perms.calls == first and guide.view().primary == "Open System Settings"
    guide.primary()
    assert perms.calls == first + second and guide.view().primary == "Open System Settings"


@pytest.mark.parametrize("version, way", [
    ((26, 0), "Turn on Sayso in the list."), ((27, 2), "Turn on Sayso in the list."),
    ((27, 3), "Turn on Sayso in the list, or add it with the plus button if it is not there."),
])
def test_input_monitoring_says_what_to_do_when_sayso_is_not_in_the_list(macos, version, way):
    macos(*version)
    guide, _, _ = make()
    guide.go_to(g.INPUT_MONITORING)
    assert guide.view().message == ("So Sayso can tell when you press your shortcut. Sayso never "
                                    f"records or keeps what you type. {way}")


def test_after_the_click_the_first_setup_says_to_quit_and_reopen_too(macos):
    """A running app can keep the answer from before. Up to 27.2 that never needed saying."""
    macos(27, 3)
    guide, _, _ = make()
    guide.go_to(g.ACCESSIBILITY)
    assert "reopen" not in guide.view().detail          # nothing was chosen yet
    guide.primary()
    view = guide.view()
    assert view.message == NEW_WAY and view.link == (g.LEARN_MORE, g.SETUP_LINK)
    assert view.detail == (f"{REOPEN} If that does not help, remove Sayso from the list with the minus "
                           "button, then add it again.")
    macos(27, 2)
    assert guide.view().detail == g.UNSIGNED_NOTE


@pytest.mark.parametrize("trusted", [True, False])
def test_a_permission_from_before_the_update_that_macos_does_not_know_has_a_way_out(macos, trusted):
    """Apple says that they stay, and there are reports of apps that had to be allowed again. Whichever
    wrong "no" macOS gives, each page says: out of the list, in again, and Override System
    Protections."""
    macos(27, 3)
    perms = FakePermissions(mic=MIC_GRANTED, ax=trusted, im=True, limited=trusted)
    guide, _, _ = make(perms, source="present", store=g.MemoryStore({"welcomed": True}))
    assert guide.step == g.ACCESSIBILITY                # it opens there
    for _click in range(2):
        view = guide.view()
        said = f"{view.message} {view.detail}"
        for words in ("with the minus button", "plus button",
                      "choose Override System Protections, not Choose Apps"):
            assert words in said, words
        guide.primary()
        assert perms.calls[-1] == PANE
    assert REOPEN in said
    assert ("Do the same if you allowed Sayso before the update to macOS 27.3." in said) == trusted
    perms.limited, perms.ax = False, True
    guide.poll()
    assert guide.view().status == g.DONE and guide.setup_complete()


def test_access_for_chosen_apps_only_leaves_the_step_open_and_says_why(macos):
    macos(27, 3)
    perms = FakePermissions(mic=MIC_GRANTED, ax=True, im=True, limited=True)
    guide, _, _ = make(perms, source="present", store=g.MemoryStore({"welcomed": True}))
    view = guide.view()
    assert guide.step == g.ACCESSIBILITY and not guide.setup_complete()
    assert view.status == statuses(guide)[g.ACCESSIBILITY] == g.TODO
    assert (view.message, view.primary) == (CHOSEN_APPS_ONLY, "Open System Settings")
    assert view.detail == ("Do the same if you allowed Sayso before the update to macOS 27.3. If you "
                           "already chose Override System Protections, quit and reopen Sayso.")
    # Learn More opens the page's part on this step, not the one on updates and unsigned builds.
    assert view.link == ("Learn More", "https://github.com/syahi-labs/sayso/blob/main/docs/install.md"
                                       "#5-the-setup-guide")
    assert perms.calls == []
    guide.primary()
    assert perms.calls == [REQUEST, PANE] and guide.step == g.ACCESSIBILITY
    perms.ax = False                 # taken out of the list: the way to add it again
    guide.poll()
    assert (guide.view().message, guide.view().primary) == (NEW_WAY, "Open System Settings")
    perms.ax, perms.limited = True, False
    guide.poll()
    assert guide.view().status == g.DONE and guide.setup_complete()


def test_input_monitoring_requests_first_then_opens_the_pane():
    guide, perms, _ = make()
    guide.go_to(g.INPUT_MONITORING)
    assert "shortcut" in guide.view().message
    assert guide.view().link == (g.LEARN_MORE, g.UNSIGNED_LINK)
    guide.primary()
    guide.primary()
    assert perms.calls == ["request_im", f"open:{PANE_INPUT_MONITORING}"]


def test_each_reading_of_the_permission_is_handed_on():
    """To the menu, which shows whether Sayso can paste (AppState.observe_access)."""
    told, perms = [], FakePermissions()
    guide = g.Guide(perms, None, hotkey_words="Fn", on_access=told.append)
    perms.ax = perms.limited = True
    guide.poll()
    perms.limited = False
    guide.refresh()
    assert told == [access.MISSING, access.LIMITED, access.FULL]


def test_polling_notices_a_grant_and_the_step_shows_a_check_and_continue():
    guide, perms, _ = make()
    guide.go_to(g.ACCESSIBILITY)
    assert guide.view().status == "todo"
    perms.ax = True
    guide.refresh()
    view = guide.view()
    assert view.status == "done" and view.message == "Allowed." and view.primary == "Continue"
    assert statuses(guide)[g.ACCESSIBILITY] == "done"
    guide.primary()
    assert guide.step == g.INPUT_MONITORING and perms.calls == []


def test_a_granted_step_asks_for_nothing_when_its_button_is_pressed():
    perms = FakePermissions(mic=MIC_GRANTED, ax=True, im=True)
    guide, _, _ = make(perms)
    for step in (g.MICROPHONE, g.ACCESSIBILITY, g.INPUT_MONITORING):
        guide.go_to(step)
        guide.primary()
    assert perms.calls == []


# ---- the speech model --------------------------------------------------------------------------

def test_an_absent_model_waits_for_the_button_and_a_present_one_is_done():
    guide, _, download = make(source="absent")
    guide.go_to(g.MODEL)
    view = guide.view()
    assert view.primary == "Download" and "offline" in view.message
    assert "Hugging Face" not in view.message and "Nothing you say is sent" in view.message
    assert download.source.fetches == 0
    guide2, _, _ = make(source="present")
    assert statuses(guide2)[g.MODEL] == "done"


def test_the_spare_model_beside_a_speech_server_does_not_say_that_nothing_is_sent():
    guide, _, _ = make(source="absent", on_server=True)
    guide.go_to(g.MODEL)
    said = guide.view().message
    assert "Sayso uses it when your speech server does not answer." in said
    assert "sent" not in said and "offline" not in said


def test_the_model_button_downloads_and_the_step_finishes():
    guide, _, download = make()
    guide.go_to(g.MODEL)
    guide.primary()
    assert download.source.fetches == 1
    assert statuses(guide)[g.MODEL] == "done"


def test_while_downloading_continue_moves_on_and_cancel_is_offered():
    download = dl.ModelDownload(FakeSource(), run_async=lambda fn: None,
                                free_bytes=lambda _p: 10 ** 12)
    guide = g.Guide(FakePermissions(), download, hotkey_words="Fn", script_step=True)
    guide.resume()
    guide.go_to(g.MODEL)
    guide.primary()
    view = guide.view()
    assert view.primary == "Continue" and view.primary_enabled and view.can_cancel
    assert view.progress.state == "downloading" and view.message == download.view().caption
    assert view.message.endswith("%).") and view.detail == g.WHILE_DOWNLOADING
    guide.primary()   # Continue: on to the next open step, no second download
    assert guide.step == g.SCRIPT and download.source.fetches == 0
    assert guide.status(g.MODEL) == "todo"
    guide.go_to(g.MODEL)
    guide.cancel_download()
    assert download._cancel.is_set()


def test_try_it_waits_for_the_download_so_continue_skips_past_it():
    perms = FakePermissions()
    perms.grant_all()
    download = dl.ModelDownload(FakeSource(), run_async=lambda fn: None,
                                free_bytes=lambda _p: 10 ** 12)
    guide = g.Guide(perms, download, hotkey_words="Fn", script_step=True)
    guide.resume()
    guide.go_to(g.MODEL)
    guide.primary()                        # start the download
    guide.go_to(g.SCRIPT)
    guide.primary()                        # Language display chosen; Try it needs the model
    assert guide.step == g.WELCOME         # the first step still open


def test_while_downloading_with_nothing_else_open_continue_is_off():
    perms = FakePermissions()
    perms.grant_all()
    store = g.MemoryStore({"welcomed": True, "script_chosen": True, "skipped": ["try_it"]})
    download = dl.ModelDownload(FakeSource(), run_async=lambda fn: None,
                                free_bytes=lambda _p: 10 ** 12)
    guide = g.Guide(perms, download, hotkey_words="Fn", store=store,
                    script_step=True)
    guide.resume()
    assert guide.step == g.MODEL
    guide.primary()
    assert not guide.view().primary_enabled and guide.view().can_cancel


def test_a_bundled_model_is_done_and_says_so():
    download = dl.ModelDownload(FakeSource(bundled=True), run_async=run_now, free_bytes=lambda _p: 1)
    guide = g.Guide(FakePermissions(), download, hotkey_words="Fn")
    guide.go_to(g.MODEL)
    view = guide.view()
    assert view.status == "done" and view.message == "Included with this app."


def test_no_local_model_needed_leaves_the_step_out():
    guide, perms, _ = make(source=None)
    assert g.MODEL not in guide.steps()
    perms.grant_all()
    guide.refresh()
    assert guide.setup_complete()


def test_a_failed_download_offers_try_again_with_the_reason():
    def boom(report, src):
        raise RuntimeError("x")

    download = dl.ModelDownload(FakeSource(script=boom), run_async=run_now,
                                free_bytes=lambda _p: 10 ** 12)
    guide = g.Guide(FakePermissions(), download, hotkey_words="Fn")
    guide.go_to(g.MODEL)
    guide.primary()
    view = guide.view()
    assert view.primary == "Try Again" and "Try again" in view.message
    assert view.progress.can_retry


def test_setup_is_complete_only_when_the_four_required_steps_are_done():
    guide, perms, _ = make(source="present")
    assert not guide.setup_complete()
    perms.grant_all()
    guide.refresh()
    assert guide.setup_complete()
    assert not guide.finished()   # welcome, Language display and Try it are still open


# ---- the Globe key -----------------------------------------------------------------------------

@pytest.mark.parametrize("usage,effect", [(2, "opens emoji"), (1, "changes the input source"),
                                          (3, "starts macOS Dictation"),
                                          (None, "may open emoji or change the input source")])
def test_the_globe_key_step_says_what_the_key_does_and_how_to_fix_it(usage, effect):
    guide, _, _ = make(FakePermissions(globe=usage))
    guide.go_to(g.GLOBE_KEY)
    view = guide.view()
    assert view.status == "todo" and view.primary == "Open Keyboard Settings"
    assert view.message.startswith(f"Your Globe key {effect}.")
    assert "Press Globe key to" in view.message and "Do Nothing" in view.message
    assert "Press fn key to" in view.message and view.can_skip


def test_the_globe_button_opens_keyboard_settings_and_changes_nothing_itself():
    perms = FakePermissions(globe=2)
    guide, _, _ = make(perms)
    guide.go_to(g.GLOBE_KEY)
    guide.primary()
    guide.primary()
    assert perms.calls == [f"open:{PANE_KEYBOARD}", f"open:{PANE_KEYBOARD}"]
    assert perms.globe == 2


def test_the_globe_step_ticks_itself_when_the_setting_becomes_do_nothing():
    perms = FakePermissions(globe=2)
    guide, _, _ = make(perms)
    guide.go_to(g.GLOBE_KEY)
    perms.globe = 0
    guide.refresh()                        # the app's timer: never reads the Globe key
    assert guide.view().status == "todo"
    guide.poll()                           # the visible window's poll does
    view = guide.view()
    assert view.status == "done" and not view.can_skip
    assert view.message == '"Press Globe key to" is set to Do Nothing.'


def test_a_globe_setting_that_cannot_be_read_is_explained_and_can_be_skipped():
    store = g.MemoryStore()
    guide, _, _ = make(FakePermissions(globe=OSError("no")), store=store)
    guide.go_to(g.GLOBE_KEY)
    view = guide.view()
    assert view.message == g.GLOBE_UNREADABLE and view.can_skip
    guide.skip()
    assert statuses(guide)[g.GLOBE_KEY] == "skipped" and guide.step == g.SCRIPT
    assert store.data["skipped"] == [g.GLOBE_KEY]


def test_no_globe_step_when_the_shortcut_does_not_use_fn():
    perms = FakePermissions(globe=2)
    guide, _, _ = make(perms, uses_fn=False)
    assert g.GLOBE_KEY not in guide.steps()
    assert guide.status(g.GLOBE_KEY) == "skipped"
    guide.resume()
    guide.poll()
    every_view(guide)
    assert perms.globe_reads == 0          # without Fn the setting is never even read


def test_the_menu_and_the_app_timer_never_read_the_globe_key():
    perms = FakePermissions(globe=2)
    guide, _, _ = make(perms)
    reads = perms.globe_reads
    for _ in range(3):
        guide.refresh()
        guide.setup_complete()
        guide.rows()
    assert perms.globe_reads == reads


def test_the_setting_names_are_quoted():
    assert '"Press Globe key to"' in g.GLOBE_HOW and '"Press fn key to"' in g.GLOBE_HOW
    assert '"Press Globe key to"' in g.GLOBE_UNREADABLE


def test_macos_dictation_on_adds_a_line_and_a_button_to_its_settings():
    perms = FakePermissions(globe=2, dictation=True)
    guide, _, _ = make(perms)
    guide.go_to(g.GLOBE_KEY)
    view = guide.view()
    assert view.detail == g.DICTATION_ON and '"Press Globe key twice"' in view.detail
    assert view.secondary == "Open Dictation Settings"
    assert view.primary == "Open Keyboard Settings"
    guide.secondary()
    assert perms.calls == [f"open:{PANE_DICTATION}"] and perms.dictation is True


def test_macos_dictation_still_shows_when_the_globe_key_is_already_right():
    guide, _, _ = make(FakePermissions(globe=0, dictation=True))
    guide.go_to(g.GLOBE_KEY)
    view = guide.view()
    assert view.status == "done" and view.detail == g.DICTATION_ON
    assert view.secondary == "Open Dictation Settings" and view.primary == "Continue"


def test_macos_dictation_that_cannot_be_read_says_what_to_check():
    guide, _, _ = make(FakePermissions(globe=2, dictation=OSError("no")))
    guide.go_to(g.GLOBE_KEY)
    view = guide.view()
    assert view.detail == g.DICTATION_UNREADABLE and view.secondary == "Open Dictation Settings"


def test_macos_dictation_off_shows_nothing_extra_and_the_button_does_nothing():
    perms = FakePermissions(globe=2, dictation=False)
    guide, _, _ = make(perms)
    guide.go_to(g.GLOBE_KEY)
    view = guide.view()
    assert view.detail == "" and view.secondary == ""
    guide.secondary()
    assert perms.calls == []


def test_the_dictation_pane_url_is_the_keyboard_dictation_section():
    assert pm.pane_url(PANE_DICTATION) == (
        "x-apple.systempreferences:com.apple.Keyboard-Settings.extension?Dictation")


def test_the_keyboard_pane_url_is_keyboard_settings():
    assert pm.pane_url(PANE_KEYBOARD) == "x-apple.systempreferences:com.apple.Keyboard-Settings.extension"
    assert pm.pane_url(PANE_MICROPHONE).endswith("?Privacy_Microphone")


@pytest.mark.parametrize("raw,expected", [(None, None), (0, 0), (2, 2), ("3", 3), (" 1 ", 1)])
def test_the_globe_setting_parser(raw, expected):
    assert globe.parse_usage(raw) == expected


@pytest.mark.parametrize("raw", [True, "emoji", 1.5j])
def test_the_globe_setting_parser_refuses_what_is_not_a_number(raw):
    with pytest.raises((ValueError, TypeError)):
        globe.parse_usage(raw)


@pytest.mark.parametrize("raw,expected", [(None, None), (True, True), (False, False), (1, True),
                                          (0, False), ("1", True)])
def test_the_dictation_flag_parser(raw, expected):
    assert globe.parse_flag(raw) == expected


def test_the_dictation_flag_parser_refuses_other_values():
    with pytest.raises(ValueError):
        globe.parse_flag(7)


def fake_prefs(monkeypatch, values):
    """CoreFoundation with a fixed {(domain, key): value} table: no test reads the real Mac."""
    calls = []
    fake = types.ModuleType("CoreFoundation")
    fake.CFPreferencesAppSynchronize = lambda domain: calls.append(("sync", domain))
    fake.CFPreferencesCopyAppValue = (lambda key, domain: calls.append(("read", key, domain))
                                      or values.get((domain, key)))
    monkeypatch.setitem(sys.modules, "CoreFoundation", fake)
    return calls


def test_the_dictation_reader_prefers_the_current_key_then_the_older_one(monkeypatch):
    calls = fake_prefs(monkeypatch, {("com.apple.assistant.support", "Dictation Enabled"): True})
    assert pm.MacPermissions(opener=lambda argv: None).dictation_enabled() is True
    assert calls == [("sync", "com.apple.assistant.support"),
                     ("read", "Dictation Enabled", "com.apple.assistant.support")]
    fake_prefs(monkeypatch, {("com.apple.HIToolbox", "AppleDictationAutoEnable"): 1})
    assert globe.read_dictation_enabled() is True
    fake_prefs(monkeypatch, {})
    assert globe.read_dictation_enabled() is False   # never set: off


def test_the_mac_reader_synchronizes_then_reads_the_hitoolbox_value(monkeypatch):
    calls = []
    fake = types.ModuleType("CoreFoundation")
    fake.CFPreferencesAppSynchronize = lambda domain: calls.append(("sync", domain))
    fake.CFPreferencesCopyAppValue = lambda key, domain: calls.append(("read", key, domain)) or 2
    monkeypatch.setitem(sys.modules, "CoreFoundation", fake)
    assert pm.MacPermissions(opener=lambda argv: None).globe_key_usage() == 2
    assert calls == [("sync", "com.apple.HIToolbox"),
                     ("read", "AppleFnUsageType", "com.apple.HIToolbox")]


def test_the_mac_reader_says_none_when_the_setting_was_never_made(monkeypatch):
    fake = types.ModuleType("CoreFoundation")
    fake.CFPreferencesAppSynchronize = lambda domain: True
    fake.CFPreferencesCopyAppValue = lambda key, domain: None
    monkeypatch.setitem(sys.modules, "CoreFoundation", fake)
    assert pm.MacPermissions(opener=lambda argv: None).globe_key_usage() is None


def test_the_keyboard_button_runs_open_with_the_keyboard_url():
    argv = []
    pm.MacPermissions(opener=argv.append).open_pane(PANE_KEYBOARD)
    assert argv == [["open", pm.KEYBOARD_URL]]


# ---- Language display --------------------------------------------------------------------------

def test_the_script_choice_defaults_to_devanagari_and_shows_both_examples():
    guide, _, _ = make()
    guide.go_to(g.SCRIPT)
    view = guide.view()
    assert view.script_choice == config.HINDI_SCRIPT_DEVANAGARI
    assert g.SCRIPT_CHOICES == ("devanagari", "roman")
    assert g.SCRIPT_EXAMPLES["roman"] == "kal milte hain"
    deva = unicodedata.normalize("NFC", g.SCRIPT_EXAMPLES["devanagari"])
    assert deva == unicodedata.normalize("NFC", "कल मिलते हैं")
    assert all(ch == " " or "ऀ" <= ch <= "ॿ" for ch in deva)
    assert g.SCRIPT_LABELS["roman"] == "Roman script, like you text"


def test_choosing_roman_and_continuing_saves_it_once_and_moves_on():
    saved, store = [], g.MemoryStore()
    guide, _, _ = make(save_script=saved.append, store=store)
    guide.go_to(g.SCRIPT)
    guide.choose_script("roman")
    guide.choose_script("klingon")   # not a choice: ignored
    assert guide.view().script_choice == "roman"
    guide.primary()
    assert saved == ["roman"] and store.data["script_chosen"] is True
    assert statuses(guide)[g.SCRIPT] == "done" and guide.step != g.SCRIPT


def test_a_choice_saved_elsewhere_finishes_the_step_with_that_choice_on_show():
    store = g.MemoryStore()
    guide, _, _ = make(store=store)
    guide.script_saved("roman")          # the Styles page of the Sayso window saved it
    guide.script_saved("klingon")        # not a choice: ignored
    assert guide.script_choice == "roman" and store.data["script_chosen"] is True
    assert statuses(guide)[g.SCRIPT] == "done"


def test_a_choice_saved_elsewhere_takes_back_that_it_could_not_be_saved():
    guide, _, _ = make(save_script=lambda script: 1 / 0)
    guide.go_to(g.SCRIPT)
    guide.primary()
    assert guide.view().detail == g.SCRIPT_NOT_SAVED
    guide.script_saved("klingon")        # not a choice: it is still not saved
    assert guide.view().detail == g.SCRIPT_NOT_SAVED
    guide.script_saved("devanagari")
    assert guide.view().detail == "" and guide.step == g.SCRIPT


def test_a_choice_that_could_not_be_saved_has_the_button_for_the_folder():
    """The text named the folder, and Continue was the only way on."""
    asked, locked = [], [True]

    def save(script):
        if locked:
            raise PermissionError(13, "locked")

    guide, _, _ = make(save_script=save, fix=asked.append)
    guide.go_to(g.SCRIPT)
    assert guide.view().secondary == ""
    guide.secondary()
    guide.primary()
    assert guide.view().secondary == "Open Settings Folder" and asked == []
    guide.secondary()
    assert asked == [errors.ACTION_OPEN_SETTINGS_FOLDER] and guide.step == g.SCRIPT
    locked.clear()
    guide.primary()
    guide.go_to(g.SCRIPT)
    assert guide.view().secondary == "" and guide.view().detail == ""


def test_the_script_step_says_plainly_the_choice_is_for_new_dictations():
    guide, _, _ = make()
    guide.go_to(g.SCRIPT)
    message = guide.view().message
    assert "applies to new dictations" in message and "later" not in message


def test_continuing_without_a_change_saves_the_default():
    saved = []
    guide, _, _ = make(save_script=saved.append)
    guide.go_to(g.SCRIPT)
    guide.primary()
    assert saved == ["devanagari"]


def test_a_failed_save_says_so_and_stays_on_the_step():
    def broken(_script):
        raise OSError("read-only")

    store = g.MemoryStore()
    guide, _, _ = make(save_script=broken, store=store)
    guide.go_to(g.SCRIPT)
    guide.primary()
    assert guide.step == g.SCRIPT and guide.view().detail == g.SCRIPT_NOT_SAVED
    assert statuses(guide)[g.SCRIPT] == "todo" and "script_chosen" not in store.data


@pytest.mark.parametrize("problem, kind", [
    (errors.UnsafeSettingsChange, errors.SETTINGS_NOT_SAVED),
    (errors.SettingsDiskFull, errors.SETTINGS_DISK_FULL),
    (errors.SettingsNotRead, errors.SETTINGS_NOT_READ)])
def test_a_choice_that_is_not_saved_for_another_reason_is_not_called_a_folder_problem(problem, kind):
    def unsafe(_script):
        raise problem("refine.hindi_script")

    guide, _, _ = make(save_script=unsafe)
    guide.go_to(g.SCRIPT)
    guide.primary()
    assert guide.step == g.SCRIPT
    assert guide.view().detail == errors.make_error(kind).help


def test_the_guide_starts_from_the_script_already_in_the_settings():
    guide, _, _ = make(script="roman")
    guide.go_to(g.SCRIPT)
    assert guide.view().script_choice == "roman"
    guide2, _, _ = make(script="nonsense")
    guide2.go_to(g.SCRIPT)
    assert guide2.view().script_choice == "devanagari"


# ---- Try it ------------------------------------------------------------------------------------

def try_guide(running=True, mode="auto", words="Fn or right Option", saved=None):
    """A guide on a Mac with everything granted. `count["n"]` is the app's dictation counter. A list
    for `running` holds what is so at the moment."""
    perms = FakePermissions()
    perms.grant_all()
    count = {"n": 0}
    store = g.MemoryStore(saved)
    download = dl.ModelDownload(FakeSource(present=True), run_async=run_now)
    guide = g.Guide(perms, download, hotkey_words=words, hotkey_mode=mode,
                    engine_running=lambda: running[0] if isinstance(running, list) else running,
                    dictation_count=lambda: count["n"],
                    store=store, script_step=True)
    guide.resume()                         # the window opens
    return guide, count, store


def test_try_it_waits_for_the_required_steps():
    guide, _, _ = make()
    guide.go_to(g.TRY_IT)
    view = guide.view()
    assert view.message == "A step still needs you. Click Continue to go to it."
    assert view.primary == "Continue" and view.primary_enabled and view.can_skip
    assert not view.shows_try_box
    assert guide.primary() is False and guide.step == g.WELCOME   # the first that is open


def test_try_it_says_starting_until_the_engine_listens():
    guide, _, _ = try_guide(running=False)
    guide.go_to(g.TRY_IT)
    view = guide.view()
    assert view.message == "Starting…" and view.shows_try_box and not view.primary_enabled


def test_ready_says_starting_until_sayso_runs():
    """It said "You are ready" right after Try Again. The next click on that button was one on Done,
    and closed the guide of a Sayso that had not started."""
    running = [False]
    guide, _, _ = try_guide(running=running, saved={"welcomed": True, "script_chosen": True,
                                                    "tried": True})
    assert guide.step == g.FINISHED
    view = guide.view()
    assert (view.heading, view.message, view.status) == ("Almost ready", "Starting…", g.TODO)
    assert view.primary == "Done" and not view.primary_enabled and guide.primary() is False
    assert statuses(guide) == {**dict.fromkeys(guide.steps(), g.DONE), g.FINISHED: g.TODO}
    assert guide.finished()                # there is nothing left for the person to do
    running[0] = True
    view = guide.view()
    assert (view.heading, view.status) == ("You are ready", g.DONE)
    assert statuses(guide)[g.FINISHED] == g.DONE
    assert view.primary == "Done" and view.primary_enabled and guide.primary() is True


def test_try_it_does_not_say_it_works_while_sayso_does_not_run():
    """The try of last week stood above everything else, right after Try Again and without the
    speech model too."""
    running = [False]
    guide, _, _ = try_guide(running=running, saved={"welcomed": True, "script_chosen": True,
                                                    "tried": True})
    guide.go_to(g.TRY_IT)
    view = guide.view()
    assert (view.message, view.status) == ("Starting…", g.TODO)
    assert view.shows_try_box and not view.primary_enabled and not view.can_skip
    running[0] = True
    view = guide.view()
    assert view.message.startswith("It works.") and view.status == g.DONE and view.primary_enabled
    guide.permissions.ax = False
    guide.poll()
    view = guide.view()
    assert (view.message, view.status) == (g.STEP_OPEN, g.TODO) and not view.shows_try_box
    assert statuses(guide)[g.TRY_IT] == g.DONE          # the step itself is done all the same
    assert guide.primary() is False and guide.step == g.ACCESSIBILITY


def not_running(kind, step):
    """A guide on `step`, everything is done, and Sayso does not run. `pressed` gets what its
    buttons ask for."""
    perms, pressed = FakePermissions(), []
    perms.grant_all()
    guide, _, _ = make(perms, source="present", fix=pressed.append,
                       store=g.MemoryStore({"welcomed": True, "script_chosen": True, "tried": True}),
                       run_problem=lambda: errors.make_error(kind) if kind else None)
    guide.go_to(step)
    return guide, pressed


@pytest.mark.parametrize("step", [g.TRY_IT, g.FINISHED])
def test_the_last_steps_say_why_sayso_does_not_run_and_offer_try_again(step):
    """Try it said "Starting…" for good, Ready said "You are ready", and only the menu knew."""
    guide, pressed = not_running(errors.OUT_OF_MEMORY, step)
    view = guide.view()
    assert view.heading == "Sayso is not running" and view.status == g.TODO
    assert view.message.startswith("Your Mac is low on memory. Close a few apps")
    assert view.primary == "Try Again" and view.primary_enabled
    # The box stays: it has the keyboard, and the first dictation after Try Again lands in it.
    assert view.shows_try_box == (step == g.TRY_IT)
    assert statuses(guide)[g.FINISHED] == g.TODO and not guide.finished()
    assert guide.primary() is False and pressed == [errors.ACTION_RETRY] and guide.step == step


@pytest.mark.parametrize("kind", errors._MESSAGES)
def test_the_second_button_is_the_one_the_problem_names(kind):
    """Except Try Again, which is always the default button, and the setup guide, which is open."""
    guide, pressed = not_running(kind, g.TRY_IT)
    problem = errors.make_error(kind)
    button = "" if problem.action_label in ("Try Again", "Open Setup Guide") else problem.action_label
    assert guide.view().secondary == button
    assert "Open Setup Guide" not in view_text(guide.view())
    guide.secondary()
    assert pressed == ([problem.action] if button else [])
    pressed.clear()
    assert guide.view().primary == "Try Again" and guide.primary() is False
    assert pressed == [errors.ACTION_RETRY]


@pytest.mark.parametrize("step", [s for s in g.STEPS if s not in (g.TRY_IT, g.FINISHED)])
def test_the_other_steps_say_nothing_of_a_sayso_that_does_not_run(step):
    guide, pressed = not_running(errors.OUT_OF_MEMORY, step)
    assert guide.view() == not_running(None, step)[0].view()
    guide.primary()
    guide.secondary()
    assert pressed == []


def test_a_step_that_is_open_comes_before_a_sayso_that_does_not_run():
    guide, pressed = not_running(errors.HOTKEY_PERMISSION, g.FINISHED)
    guide.permissions.ax = False
    guide.poll()
    assert guide.view().message.startswith("A step still needs you.")
    assert (guide.view().heading, guide.view().status) == ("Almost ready", g.TODO)
    guide.primary()
    assert pressed == [] and guide.step == g.ACCESSIBILITY


def test_try_it_names_the_shortcut_the_example_and_all_three_gestures():
    guide, _, _ = try_guide()
    guide.go_to(g.TRY_IT)
    view = guide.view()
    assert view.shows_try_box and not view.primary_enabled
    assert view.message.startswith("Hold Fn or right Option and say something")
    assert g.EXAMPLE in view.message and "box below" in view.message
    assert "hands-free mode" in view.detail and "Esc" in view.detail
    assert guide.primary() is False and guide.step == g.TRY_IT   # only a dictation leads on, or Skip


def test_try_it_in_hold_mode_does_not_promise_hands_free():
    guide, _, _ = try_guide(mode="hold")
    guide.go_to(g.TRY_IT)
    assert "hands-free" not in guide.view().detail and "Esc" in guide.view().detail


def test_try_it_in_toggle_mode_says_press_and_press_again():
    guide, _, _ = try_guide(mode="toggle", words="Control+Shift+Space")
    guide.go_to(g.TRY_IT)
    assert "press Control+Shift+Space again" in guide.view().message


def test_try_it_is_done_only_after_a_dictation_made_on_the_step():
    guide, count, store = try_guide()
    count["n"] = 4                         # made before the step came on show: does not count
    guide.go_to(g.TRY_IT)
    guide.poll()
    assert guide.view().status == "todo"
    count["n"] += 1
    guide.poll()
    view = guide.view()
    assert view.status == "done" and view.primary == "Continue" and view.primary_enabled
    assert view.shows_try_box and store.data["tried"] is True


def test_a_dictation_counts_only_through_the_visible_windows_poll():
    guide, count, _ = try_guide()
    guide.go_to(g.TRY_IT)
    count["n"] += 1
    guide.refresh()                        # the app's timer or the menu: not the window
    guide.rows()
    assert guide.status(g.TRY_IT) == "todo"


def test_a_dictation_made_while_the_window_was_closed_does_not_count():
    guide, count, _ = try_guide(saved={"welcomed": True, "script_chosen": True})
    assert guide.step == g.TRY_IT
    count["n"] += 1                        # the window is closed: nothing polls
    guide.resume()                         # the window opens again on Try it
    assert guide.step == g.TRY_IT
    guide.poll()
    assert guide.status(g.TRY_IT) == "todo"
    count["n"] += 1
    guide.poll()
    assert guide.status(g.TRY_IT) == "done"


def test_the_same_words_twice_still_count_as_a_new_try():
    guide, count, _ = try_guide()
    count["n"] = 1                         # "kal milte hain", before the step
    guide.go_to(g.TRY_IT)
    count["n"] = 2                         # "kal milte hain" again, on the step
    guide.poll()
    assert guide.status(g.TRY_IT) == "done"


def test_coming_back_to_try_it_takes_a_new_starting_count():
    guide, count, _ = try_guide()
    guide.go_to(g.TRY_IT)
    guide.back()
    count["n"] += 1                        # made on another step
    guide.go_to(g.TRY_IT)
    guide.poll()
    assert guide.status(g.TRY_IT) == "todo"


def test_a_dictation_made_on_another_step_does_not_count():
    guide, count, _ = try_guide()
    guide.go_to(g.SCRIPT)
    count["n"] += 1
    guide.poll()
    assert guide.status(g.TRY_IT) == "todo"


def test_a_dictation_before_the_engine_listens_does_not_count():
    guide, count, _ = try_guide(running=False)
    guide.go_to(g.TRY_IT)
    count["n"] += 1
    guide.poll()
    assert guide.status(g.TRY_IT) == "todo"


def test_try_it_can_be_skipped_and_is_remembered():
    guide, _, store = try_guide()
    guide.go_to(g.TRY_IT)
    guide.skip()
    assert guide.status(g.TRY_IT) == "skipped" and store.data["skipped"] == [g.TRY_IT]


@pytest.mark.parametrize("step", [g.GLOBE_KEY, g.TRY_IT])
def test_another_look_at_a_skipped_step_still_has_a_button_that_leads_on(step):
    """Only Back was left there, or the red button."""
    guide, _, store = try_guide(saved={"welcomed": True, "script_chosen": True, "tried": False,
                                       "skipped": []})
    guide.permissions.globe = 2                         # emoji, so the step is open
    guide.resume()
    guide.go_to(step)
    guide.skip()
    on = guide.step
    guide.go_to(step)
    assert guide.status(step) == g.SKIPPED and guide.view().can_skip
    guide.skip()
    assert guide.step == on and store.data["skipped"].count(step) == 1


# ---- the end, and coming back ------------------------------------------------------------------

def test_the_last_step_says_where_sayso_lives_and_done_closes_the_window():
    guide, count, _ = try_guide()
    guide.primary()                       # welcome
    assert guide.step == g.SCRIPT
    guide.primary()                       # Language display, default kept
    assert guide.step == g.TRY_IT
    count["n"] += 1                       # "Meera Iyer ko call karo"
    guide.poll()
    assert guide.primary() is False       # Continue after the try
    assert guide.step == g.FINISHED and guide.finished()
    view = guide.view()
    assert view.primary == "Done" and "menu bar" in view.message and "Setup Guide…" in view.detail
    assert guide.primary() is True


def test_a_step_undone_after_the_end_sends_continue_back_to_it():
    guide, _, _ = try_guide()
    guide.primary()
    guide.primary()
    guide.skip()
    assert guide.step == g.FINISHED
    guide.permissions.ax = False
    guide.refresh()
    assert not guide.finished() and guide.view().primary == "Continue"
    assert guide.primary() is False and guide.step == g.ACCESSIBILITY


def test_a_guide_closed_halfway_opens_again_where_it_stopped():
    store = g.MemoryStore()
    perms = FakePermissions()
    first, _, _ = make(perms, source="present", store=store)
    first.primary()                        # welcome, now at the microphone
    perms.grant_all()
    again, _, _ = make(perms, source="present", store=store)
    assert again.step == g.SCRIPT          # welcome remembered; permissions and Globe key done


def test_resume_jumps_to_the_first_open_step_when_the_window_opens_again():
    guide, perms, _ = make(source="present")
    guide.primary()
    guide.go_to(g.WELCOME)
    perms.mic = MIC_GRANTED
    guide.resume()
    assert guide.step == g.ACCESSIBILITY


def test_a_finished_guide_opens_on_ready():
    store = g.MemoryStore({"welcomed": True, "script_chosen": True, "tried": True})
    perms = FakePermissions()
    perms.grant_all()
    guide, _, _ = make(perms, source="present", store=store, running=True)
    assert guide.step == g.FINISHED and guide.finished()
    assert all(r.status == "done" for r in guide.rows())


def test_a_damaged_store_is_an_empty_one():
    class Broken:
        def load(self):
            raise RuntimeError("bad")

        def save(self, data):
            raise RuntimeError("bad")

    guide, _, _ = make(store=Broken())
    assert guide.step == g.WELCOME
    guide.primary()                        # a failed save does not stop the guide
    assert guide.step == g.MICROPHONE
    weird = g.MemoryStore({"welcomed": "yes", "skipped": ["microphone", "try_it", 3]})
    guide2, _, _ = make(store=weird)
    assert guide2.status(g.WELCOME) == "todo"
    assert guide2.status(g.MICROPHONE) == "todo" and guide2.status(g.TRY_IT) == "skipped"


@pytest.mark.parametrize("raw", [None, [], "welcomed", 3])
def test_a_store_that_loads_something_other_than_a_dict_is_an_empty_one(raw):
    class Odd:
        def load(self):
            return raw

        def save(self, data):
            pass

    guide, _, _ = make(store=Odd())
    assert guide.step == g.WELCOME and guide.status(g.WELCOME) == "todo"


def test_a_failed_write_leaves_no_half_written_file(tmp_path, monkeypatch):
    path = tmp_path / "Sayso" / "guide-state.json"
    store = g.FileStore(path)
    store.save({"welcomed": True})

    def broken(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(g.os, "replace", broken)
    store.save({"welcomed": False})        # ignored, and the old file stays
    assert sorted(p.name for p in path.parent.iterdir()) == ["guide-state.json"]
    assert json.loads(path.read_text(encoding="utf-8")) == {"welcomed": True}


def test_the_file_store_round_trips_and_survives_a_damaged_file(tmp_path):
    path = tmp_path / "Sayso" / "guide-state.json"
    store = g.FileStore(path)
    assert store.load() == {}
    store.save({"welcomed": True, "skipped": ["globe_key"]})
    assert json.loads(path.read_text(encoding="utf-8")) == {"skipped": ["globe_key"],
                                                            "welcomed": True}
    assert g.FileStore(path).load()["welcomed"] is True
    path.write_text("{not json", encoding="utf-8")
    assert g.FileStore(path).load() == {}
    path.write_text("[1, 2]", encoding="utf-8")
    assert g.FileStore(path).load() == {}


# ---- the words ---------------------------------------------------------------------------------

def all_copy(macos):
    perms = FakePermissions(mic=MIC_DENIED, globe=2)
    guide, _, _ = make(perms)
    texts = [view_text(v) for v in every_view(guide)]
    for mic in (MIC_UNDETERMINED, MIC_RESTRICTED):
        perms.mic = mic
        guide.refresh()
        guide.go_to(g.MICROPHONE)
        texts.append(view_text(guide.view()))
    guide.go_to(g.ACCESSIBILITY)
    for version, *names in access.NAMES:
        macos(*version)
        texts += [view_text(guide.view()), *names]
    macos(27, 3)
    guide.primary()                      # the page after the click
    texts.append(view_text(guide.view()))
    guide.go_to(g.INPUT_MONITORING)
    texts.append(view_text(guide.view()))
    guide.go_to(g.ACCESSIBILITY)
    perms.ax = perms.limited = True
    guide.refresh()
    texts.append(view_text(guide.view()))
    texts += list(g.TITLES.values()) + list(g.HEADINGS.values()) + list(g.SCRIPT_LABELS.values())
    texts += [g.UNSIGNED_NOTE, g.GLOBE_UNREADABLE, g.SCRIPT_NOT_SAVED, g.INTRO, g.DICTATION_ON,
              g.DICTATION_UNREADABLE, g.WHILE_DOWNLOADING, g.OPEN_DICTATION_SETTINGS]
    texts += download_captions()
    return " ".join(texts)


def download_captions():
    """Every failure caption the Speech model step can show, and the cancelled one."""
    src = FakeSource()

    class Refused(Exception):
        status = 404

    out = [dl.friendly_download_error(exc, src) for exc in (
        RuntimeError("x"), OSError("no space left on device"), RuntimeError("not published yet"),
        PermissionError("denied"), RuntimeError("sha256 mismatch"), Refused("gone"),
        RuntimeError("the certificate of the server could not be verified"))]

    def stop(report, _src):
        raise dl.DownloadCancelled()

    d = dl.ModelDownload(FakeSource(script=stop), run_async=run_now, free_bytes=lambda _p: 10 ** 12)
    d.start()
    out.append(d.view().caption)
    return out


def test_the_copy_has_no_em_dash_no_three_dots_and_no_engine_names(macos):
    text = all_copy(macos)
    for words in (CHOSEN_APPS_ONLY, NEW_WAY, OLD_WAY, FIRST_OUT, REOPEN, "if it is not there"):
        assert words in text, words
    assert EM_DASH not in text and "..." not in text
    for word in ("whisper", "Hugging Face", "hotkey", "dictation key", "mic ", "Ctrl", "Cmd"):
        assert word not in text, word


def test_nothing_about_the_permission_to_paste_says_that_the_shortcut_would_not_work(macos):
    """With chosen apps only macOS drops the keys that Sayso sends. Whether it still tells Sayso about
    the shortcut, nobody has tried yet."""
    from sayso import doctor, hotkey
    from sayso.app import report

    macos(27, 3)
    perms = FakePermissions(ax=True, limited=True)
    guide, _, _ = make(perms)
    guide.go_to(g.ACCESSIBILITY)
    said = [view_text(guide.view())]
    perms.ax = False
    guide.refresh()
    said.append(view_text(guide.view()))
    guide.primary()
    said.append(view_text(guide.view()))
    said += [report.NOT_FOR_ALL_APPS, doctor.CHOSEN_APPS_ONLY, access.terminal_fix(limited=True),
             str(hotkey.ChosenAppsOnlyError())]
    assert all("paste" in text for text in (*said[:4], said[-1]))
    for text in said:
        assert "shortcut" not in text and "hear" not in text, text


def test_the_unsigned_note_has_its_link_to_the_install_page():
    assert "not signed" in g.UNSIGNED_NOTE and "again" in g.UNSIGNED_NOTE
    assert g.UNSIGNED_LINK.endswith("docs/install.md#after-an-update")


def test_the_privacy_line_is_the_same_as_about():
    assert mm.PRIVACY_LINE in mm.ABOUT_PRIVACY
    assert "sends nothing anywhere" not in g.INTRO
    guide, _, _ = make()
    assert guide.view().detail == mm.PRIVACY_LINE
