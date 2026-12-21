"""Session.paste_text: Paste Last Transcript goes through the same paste rules as a dictation."""
import threading

import numpy as np

from fakes import FakeHistory, FakeInjector, FakeRecorder, FakeRefiner, FakeTranscriber
from sayso.config import Config
from sayso.session import (IDLE, PASTE_BLANK, PASTE_BUSY, PASTE_CLOSING, PASTE_COPIED,
                           PASTE_NOT_PASTED, PASTED, PROCESSING, RECORDING, Session)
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


def test_the_real_injector_outcome_for_a_good_paste_is_pasted():
    class Pasting(FakeInjector):
        def inject(self, text):
            super().inject(text)
            return "pasted"

    s, _ = session(Pasting())
    assert s.paste_text("Meera ko call karo.") == PASTED
