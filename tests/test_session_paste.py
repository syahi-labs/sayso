"""Session.paste_text: Paste Last Transcript goes through the same paste rules as a dictation."""
import threading

import numpy as np
import pytest

from fakes import FakeHistory, FakeInjector, FakeRecorder, FakeRefiner, FakeSounds, FakeTranscriber
from sayso.app import errors
from sayso.config import Config
from sayso.session import (IDLE, PASTE_BLANK, PASTE_BUSY, PASTE_CLOSING, PASTE_COPIED, PASTE_LIMITED,
                           PASTE_NOT_ALLOWED, PASTE_NOT_PASTED, PASTED, PROCESSING, RECORDING, Session)
from sayso.sounds import NullSounds


def session(injector=None):
    injector = injector or FakeInjector()
    s = Session(Config(), FakeRecorder(np.zeros(16000, dtype=np.float32)), FakeTranscriber(),
                FakeRefiner(), injector, FakeHistory(), NullSounds(), run_async=lambda fn: fn())
    return s, injector


def test_it_pastes_while_idle():
    s, inj = session()
    assert s.state == IDLE and s.paste_text("Meera ko call karo.") == PASTED
    assert inj.texts == ["Meera ko call karo."]


def test_never_after_close():
    s, inj = session()
    s.close()
    assert s.paste_text("Meera ko call karo.") == PASTE_CLOSING and inj.texts == []


def test_never_during_a_dictation():
    s, inj = session()
    for state in (RECORDING, PROCESSING):
        s.state = state
        assert s.paste_text("Meera ko call karo.") == PASTE_BUSY
    assert inj.texts == []


def test_blank_text_is_not_pasted():
    s, inj = session()
    assert s.paste_text("   ") == PASTE_BLANK and inj.texts == []


def test_an_injector_that_reports_no_paste_is_reported():
    class Refusing(FakeInjector):
        def inject(self, text):
            super().inject(text)
            return False

    s, _ = session(Refusing())
    assert s.paste_text("Meera ko call karo.") == PASTE_NOT_PASTED


def test_it_waits_for_a_paste_already_in_progress():
    """It takes the same lock as a dictation's own paste, so the two never interleave."""
    s, inj = session()
    done = []
    with s._inject_lock:
        t = threading.Thread(target=lambda: done.append(s.paste_text("Kal tak bhej dena.")))
        t.start()
        t.join(0.1)
        assert t.is_alive() and inj.texts == []
    t.join(2)
    assert done == [PASTED] and inj.texts == ["Kal tak bhej dena."]


def test_a_paste_with_no_text_field_focused_is_reported_as_copied():
    """Paste Last Transcript into a place with no text field: the text is on the clipboard, but
    nothing was pasted. Its own outcome, so the menu says "Copied" instead of claiming success
    or saying it could not paste (review N13)."""
    class NoField(FakeInjector):
        def inject(self, text):
            super().inject(text)
            return "copied_no_field"

    s, _ = session(NoField())
    assert s.paste_text("Meera ko call karo.") == PASTE_COPIED


def test_an_injector_that_says_it_did_not_paste_is_not_pasted():
    class Refused(FakeInjector):
        def inject(self, text):
            super().inject(text)
            return False

    s, _ = session(Refused())
    assert s.paste_text("Meera ko call karo.") == PASTE_NOT_PASTED


class Refused(FakeInjector):
    """macOS 27.3 would drop the paste: the text is copied, no key goes out."""

    def __init__(self, code):
        super().__init__()
        self.code = code

    def inject(self, text):
        self.copied.append(text)
        return self.code


REFUSED = pytest.mark.parametrize("code, outcome, kind", [
    ("copied_limited", PASTE_LIMITED, errors.PASTE_LIMITED),
    ("copied_not_allowed", PASTE_NOT_ALLOWED, errors.PASTE_NOT_ALLOWED)])


@REFUSED
def test_a_paste_that_macos_would_drop_is_reported_as_that(code, outcome, kind):
    s, inj = session(Refused(code))
    assert s.paste_text("Meera ko call karo.") == outcome
    assert inj.copied == ["Meera ko call karo."] and s.state == IDLE


@REFUSED
def test_a_dictation_that_macos_would_drop_is_a_good_one_that_was_not_pasted(code, outcome, kind):
    """What test_refused_paste.py follows through the app: its record is as that of a dictation that
    found no text field, except that no Command-V went out."""
    s, inj = session(Refused(code))
    s.sounds = FakeSounds()
    s.toggle()
    s.toggle()
    record = s.history.records[-1]
    assert (record["status"], record["code"], record["injected"]) == ("ok", code, False)
    assert inj.copied == [record["refined"]] and "error" not in record
    assert "inject" in record["latency_ms"] and "keyup_to_paste" not in record["latency_ms"]
    assert errors.record_error(record).kind == kind and s.state == IDLE
    assert s.sounds.events[-1] == "error"   # the words are nowhere to be seen: not the done sound


def test_a_paste_that_fails_otherwise_is_not_put_down_to_the_permission():
    class Broken(FakeInjector):
        def inject(self, text):
            raise RuntimeError("the clipboard did not answer")

    s, _ = session(Broken())
    with pytest.raises(RuntimeError):   # the menu then says that it could not paste
        s.paste_text("Meera ko call karo.")
    assert s.state == IDLE


def test_the_real_injector_outcome_for_a_good_paste_is_pasted():
    class Pasting(FakeInjector):
        def inject(self, text):
            super().inject(text)
            return "pasted"

    s, _ = session(Pasting())
    assert s.paste_text("Meera ko call karo.") == PASTED
