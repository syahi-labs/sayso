"""Plain-English errors: a person never sees a traceback, a class name or a file path in the menu."""
import pytest

from sayso.app import errors
from sayso.hotkey import HotkeyPermissionError
from sayso.recorder import MicStalled
from sayso.stt.models import ModelDownloadError


@pytest.mark.parametrize("problem, kind", [
    (MicStalled("no audio from the microphone in 5s: add your terminal app"), errors.MIC_PERMISSION),
    ("no audio from the microphone in 5.0s: System Settings", errors.MIC_PERMISSION),
    (HotkeyPermissionError("hotkey never armed: grant this terminal app Accessibility"),
     errors.HOTKEY_PERMISSION),
    (RuntimeError("Error querying device -1"), errors.MIC_MISSING),
    (RuntimeError("PortAudio error: no input device"), errors.MIC_MISSING),
    (ModelDownloadError("could not download tiny (URLError)"), errors.MODEL_MISSING),
    (MemoryError("3.0 GB free, need 3.0 GB"), errors.OUT_OF_MEMORY),
    ("RuntimeError: CUDA out of memory", errors.OUT_OF_MEMORY),
    (errors.ConfigError("hotkey.mode is 'x'"), errors.BAD_CONFIG),
    (ValueError("something nobody planned for"), errors.OTHER),
])
def test_each_problem_gets_its_kind(problem, kind):
    assert errors.friendly_error(problem).kind == kind


@pytest.mark.parametrize("kind", [errors.MIC_MISSING, errors.MIC_PERMISSION, errors.HOTKEY_PERMISSION,
                                  errors.MODEL_MISSING, errors.OUT_OF_MEMORY, errors.BAD_CONFIG,
                                  errors.OTHER])
def test_the_words_are_short_plain_and_free_of_dashes_and_tracebacks(kind):
    err = errors.make_error(kind, "Traceback")
    for text in (err.title, err.help, err.action_label):
        assert text and "Traceback" not in text and "\N{EM DASH}" not in text
        assert "terminal" not in text.lower()
    assert len(err.title) < 60
    assert err.detail == "Traceback"


def test_the_detail_is_only_the_exception_class_never_the_message():
    err = errors.friendly_error(MicStalled("he said my card number is 1234"))
    assert err.detail == "MicStalled"
    assert errors.friendly_error("a transcript fragment").detail == ""
    assert "MicStalled" not in err.title + err.help


def test_hotkey_help_says_to_relaunch_if_input_monitoring_stays_off():
    assert "quit and reopen Sayso" in errors.make_error(errors.HOTKEY_PERMISSION).help


def test_the_words_follow_the_wording_standard():
    titles = {k: errors.make_error(k) for k in (errors.MIC_MISSING, errors.MIC_PERMISSION,
                                               errors.HOTKEY_PERMISSION, errors.MODEL_MISSING,
                                               errors.OUT_OF_MEMORY, errors.BAD_CONFIG, errors.OTHER)}
    assert titles[errors.MIC_PERMISSION].title == "No audio from the microphone"
    assert titles[errors.HOTKEY_PERMISSION].title == "Sayso cannot detect your shortcut"
    assert titles[errors.MODEL_MISSING].title == "Speech model not downloaded"
    assert {e.action_label for e in titles.values()} == {
        "Try Again", "Open Setup Guide", "Open Settings Folder", "Check Setup…"}
    for err in titles.values():
        text = err.title + " " + err.help + " " + err.action_label
        assert "press Try again" not in text and "..." not in text
        assert "dictation key" not in text and "Plug in" not in text
        assert "the setup guide" not in text
    assert "System Settings > Privacy & Security > Accessibility" in \
        titles[errors.HOTKEY_PERMISSION].help
