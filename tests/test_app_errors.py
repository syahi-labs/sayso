"""Plain-English errors: a person never sees a traceback, a class name or a file path in the menu."""
import pytest

from sayso import access, status
from sayso.app import errors
from sayso.hotkey import ChosenAppsOnlyError, HotkeyPermissionError
from sayso.recorder import MicStalled, MicStuck
from sayso.stt.models import ModelDownloadError


@pytest.mark.parametrize("problem, kind", [
    (MicStalled("no audio from the microphone in 5s: allow your terminal app"), errors.MIC_PERMISSION),
    ("no audio from the microphone in 5.0s: System Settings", errors.MIC_PERMISSION),
    (MicStuck("the end of an earlier recording hangs"), errors.MIC_STUCK),
    (HotkeyPermissionError("hotkey never armed: grant this terminal app Accessibility"),
     errors.HOTKEY_PERMISSION),
    (ChosenAppsOnlyError(), errors.NO_FULL_ACCESS),
    (RuntimeError("Error querying device -1"), errors.MIC_MISSING),
    (RuntimeError("PortAudio error: no input device"), errors.MIC_MISSING),
    (ModelDownloadError("could not download tiny (URLError)"), errors.MODEL_MISSING),
    (MemoryError("3.0 GB free, need 3.0 GB"), errors.OUT_OF_MEMORY),
    ("RuntimeError: CUDA out of memory", errors.OUT_OF_MEMORY),
    (errors.ConfigError("hotkey.mode is 'x'"), errors.BAD_CONFIG),
    (errors.UnsafeSettingsChange("history.enabled"), errors.SETTINGS_NOT_SAVED),
    (errors.SettingsNotWritten("history.enabled"), errors.SETTINGS_NOT_WRITTEN),
    (errors.SettingsDiskFull("history.enabled"), errors.SETTINGS_DISK_FULL),
    (errors.SettingsNotRead("history.enabled"), errors.SETTINGS_NOT_READ),
    (ValueError("something nobody planned for"), errors.OTHER),
])
def test_each_problem_gets_its_kind(problem, kind):
    assert errors.friendly_error(problem).kind == kind


@pytest.mark.parametrize("kind", [errors.MIC_MISSING, errors.MIC_PERMISSION, errors.HOTKEY_PERMISSION,
                                  errors.MODEL_MISSING, errors.OUT_OF_MEMORY, errors.BAD_CONFIG,
                                  errors.SETTINGS_NOT_SAVED, errors.SETTINGS_NOT_WRITTEN,
                                  errors.SETTINGS_DISK_FULL, errors.SETTINGS_NOT_READ,
                                  errors.DICTIONARY_UNREADABLE, errors.PASTE_LIMITED,
                                  errors.PASTE_NOT_ALLOWED, errors.NO_FULL_ACCESS,
                                  errors.MIC_STUCK, errors.OTHER])
def test_the_words_are_short_plain_and_free_of_dashes_and_tracebacks(kind):
    err = errors.make_error(kind, "Traceback")
    for text in (err.title, err.help, err.action_label):
        assert text and "Traceback" not in text and "\N{EM DASH}" not in text and "{" not in text
        assert "terminal" not in text.lower()
    assert len(err.title) < 60
    assert err.detail == "Traceback"


def test_the_detail_is_only_the_exception_class_never_the_message():
    err = errors.friendly_error(MicStalled("he said my card number is 1234"))
    assert err.detail == "MicStalled"
    assert errors.friendly_error("a transcript fragment").detail == ""
    assert "MicStalled" not in err.title + err.help


def test_a_choice_that_was_not_saved_says_where_to_look():
    def said(kind):
        return errors.make_error(kind).help

    locked = said(errors.SETTINGS_NOT_WRITTEN)
    assert "settings folder" in locked and "config.toml" in locked and "locked" in locked
    assert "disk is full" in said(errors.SETTINGS_DISK_FULL)
    assert "folder" not in said(errors.SETTINGS_DISK_FULL)
    assert "cannot read your settings file" in said(errors.SETTINGS_NOT_READ)
    for kind in (errors.SETTINGS_NOT_WRITTEN, errors.SETTINGS_DISK_FULL, errors.SETTINGS_NOT_READ):
        assert said(kind).startswith("Sayso could not save your choice")
        assert "Check Setup" not in said(kind)


def test_deleting_the_settings_file_does_not_keep_the_history_forever_without_a_word():
    """The next start finds the data folder and writes no starter settings, so nothing says 90 days
    any more. The deleted file may have said forever, so Sayso does not choose."""
    assert ("fix or delete config.toml, then choose Try Again. If you delete it, choose again in "
            "Settings how long") in errors.make_error(errors.BAD_CONFIG).help


def test_hotkey_help_says_to_relaunch_if_input_monitoring_stays_off():
    assert "quit and reopen Sayso" in errors.make_error(errors.HOTKEY_PERMISSION).help


def test_the_words_follow_the_wording_standard():
    titles = {k: errors.make_error(k) for k in (errors.MIC_MISSING, errors.MIC_PERMISSION,
                                               errors.HOTKEY_PERMISSION, errors.MODEL_MISSING,
                                               errors.OUT_OF_MEMORY, errors.BAD_CONFIG,
                                               errors.DICTIONARY_UNREADABLE,
                                               errors.PASTE_LIMITED, errors.OTHER)}
    assert titles[errors.MIC_PERMISSION].title == "No audio from the microphone"
    assert titles[errors.HOTKEY_PERMISSION].title == "Sayso cannot detect your shortcut"
    assert titles[errors.MODEL_MISSING].title == "Speech model not downloaded"
    assert {e.action_label for e in titles.values()} == {
        "Try Again", "Open Setup Guide", "Open Settings Folder", "Open Dictionary", "Check Setup…"}
    for err in titles.values():
        text = err.title + " " + err.help + " " + err.action_label
        assert "press Try again" not in text and "..." not in text
        assert "dictation key" not in text and "Plug in" not in text
        assert "the setup guide" not in text
    assert "System Settings > Privacy & Security > Accessibility" in \
        titles[errors.HOTKEY_PERMISSION].help


@pytest.mark.parametrize("version, way", [
    ((26, 0), "Turn on Sayso in System Settings > Privacy & Security > Accessibility and Input "
              "Monitoring, then choose Try Again."),
    ((27, 0), "Turn on Sayso in System Settings > Privacy & Security > Device Control and Data Access "
              "and Input Monitoring, then choose Try Again."),
    # Sayso is not in that list before the person puts it there: nothing to turn on.
    ((27, 3), "Allow Sayso in System Settings > Privacy & Security > System & App Protection Override "
              "and Input Monitoring, then choose Try Again."),
])
def test_the_shortcut_help_names_the_setting_as_this_macos_does(macos, version, way):
    macos(*version)
    said = errors.make_error(errors.HOTKEY_PERMISSION).help
    assert said == way + (" If it still does not work, quit and reopen Sayso. If another app has "
                          "Secure Keyboard Entry on, turn it off.")


@pytest.mark.parametrize("kind, title, text", [
    (errors.PASTE_LIMITED, "Copied, not pasted: Sayso has limited access",
     "The text is on the clipboard: press Command-V to paste it. Sayso is allowed for chosen apps "
     "only, and with that it cannot paste. Choose Setup Guide to change that."),
    (errors.PASTE_NOT_ALLOWED, "Copied, not pasted: Sayso has no access",
     "The text is on the clipboard: press Command-V to paste it. Sayso is not allowed under System & "
     "App Protection Override, and without that it cannot paste. Choose Setup Guide to change that."),
    (errors.NO_FULL_ACCESS, "Sayso cannot paste: it needs full access",
     "Sayso needs System & App Protection Override for your whole Mac, and without that it cannot "
     "paste. Choose Setup Guide to change that."),
])
def test_a_paste_that_macos_would_drop_says_where_the_text_is_and_why(macos, kind, title, text):
    macos(27, 3)
    err = errors.make_error(kind)
    assert (err.title, err.help) == (title, text)
    assert (err.action, err.action_label) == (errors.ACTION_OPEN_GUIDE, "Open Setup Guide")
    # Nobody has tried yet whether the shortcut works then: nothing may say that it does not.
    assert "shortcut" not in title + text


def test_only_from_27_3_on_less_than_full_access_is_a_reason(macos):
    macos(27, 3)
    for state in (access.LIMITED, access.MISSING):
        assert errors.cannot_paste(state).kind == errors.NO_FULL_ACCESS
    assert errors.cannot_paste(access.FULL) is None
    macos(27, 2)
    assert errors.cannot_paste(access.MISSING) is None


# ---- record codes from the engine (P3) ------------------------------------------------------------

def test_a_silent_allowed_microphone_is_its_own_kind_not_a_permission_problem():
    from sayso.recorder import MIC_NO_SOUND_HINT

    err = errors.friendly_error(MIC_NO_SOUND_HINT.format(seconds=3.0))
    assert err.kind == errors.MIC_NO_SOUND
    assert "Privacy" not in err.help and err.action != errors.ACTION_OPEN_GUIDE
    # a stream that hangs in macOS ends only with the program (LATENCY_S in recorder.py)
    assert "reopen Sayso" in err.help and "start Sayso again" in MIC_NO_SOUND_HINT


@pytest.mark.parametrize("code,kind", [("mic_no_sound", errors.MIC_NO_SOUND),
                                       ("mic_permission", errors.MIC_PERMISSION),
                                       ("mic_stuck", errors.MIC_STUCK),
                                       ("copied_limited", errors.PASTE_LIMITED),
                                       ("copied_not_allowed", errors.PASTE_NOT_ALLOWED)])
def test_a_record_code_picks_the_kind(code, kind):
    rec = {"status": "error", "code": code, "error": "anything at all"}
    assert errors.record_error(rec).kind == kind


def test_a_record_without_a_code_falls_back_to_its_text():
    rec = {"status": "error", "error": "no audio from the microphone in 3.0s: System Settings"}
    assert errors.record_error(rec).kind == errors.MIC_PERMISSION


def test_busy_and_copied_are_notices_not_errors():
    assert errors.record_notice({"status": "busy", "code": "busy"}) == (
        "Still working on the last dictation. Try again in a moment.")
    for code in status.ON_CLIPBOARD:
        assert errors.record_notice({"status": "ok", "code": code}) == (
            "Copied. Press Command-V to paste.")
    assert errors.record_notice({"status": "ok"}) is None
    assert errors.record_notice({"status": "error", "code": "mic_no_sound"}) is None


# ---- macOS did not let go of the microphone (#170) ----------------------------------------------

def test_a_stuck_microphone_says_what_happened_what_is_safe_and_what_helps():
    err = errors.mic_stuck(last_is_safe=True)
    assert err.title == "macOS did not let go of the microphone"
    assert err.more == "Sayso can't hear you. Your last dictation is safe."
    assert (err.action, err.action_label) == (errors.ACTION_RESTART, "Restart Sayso")
    assert err.help == ("macOS did not let go of the microphone, so Sayso can't hear you. Your "
                        "last dictation is safe. Choose Restart Sayso in the Sayso menu.")


def test_a_dictation_that_is_still_transcribed_is_not_called_safe():
    """It can still fail, and who chooses Quit Sayso now gets no paste."""
    for the_one_before in (True, False):
        err = errors.mic_stuck(last_is_safe=the_one_before, transcribing=True)
        assert err.more == "Sayso can't hear you. Your last dictation is still being transcribed."
        assert err.help == ("macOS did not let go of the microphone, so Sayso can't hear you. Your "
                            "last dictation is still being transcribed. Choose Restart Sayso in "
                            "the Sayso menu.")


def test_a_dictation_that_failed_is_not_called_safe():
    err = errors.mic_stuck(last_is_safe=False)
    assert err.more == "Sayso can't hear you."
    assert err.help == ("macOS did not let go of the microphone, so Sayso can't hear you. Choose "
                        "Restart Sayso in the Sayso menu.")
    assert err == errors.make_error(errors.MIC_STUCK)   # nobody knows here how the last one ended


def test_no_other_problem_has_a_second_line_or_restarts_sayso():
    kinds = [k for k in errors._MESSAGES if k != errors.MIC_STUCK]
    assert len(kinds) > 10
    for kind in kinds:
        err = errors.make_error(kind)
        assert err.more == "" and err.action != errors.ACTION_RESTART
