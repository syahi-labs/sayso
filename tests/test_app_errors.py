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
    err = errors.make_error(kind, "Traceback (most recent call last): boom")
    for text in (err.title, err.help, err.action_label):
        assert text and "Traceback" not in text and "\N{EM DASH}" not in text
        assert "terminal" not in text.lower()
    assert len(err.title) < 60
    assert err.detail.startswith("Traceback")   # kept for Check setup only


def test_the_detail_keeps_the_class_and_the_message_for_check_setup():
    err = errors.friendly_error(MicStalled("nothing"))
    assert err.detail == "MicStalled: nothing"
    assert "MicStalled" not in err.title + err.help
