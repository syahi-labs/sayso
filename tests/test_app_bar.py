"""The recording bar's logic: its states, layout, placement, the level meter and the setting.
No AppKit, no window, no microphone: the AppKit side is built offscreen by `selftest --ui`."""
import itertools
import math
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource, run_now
from sayso import config, hotkey
from sayso.app import bar_model as bm, controller as ctl, menu_model as mm
from sayso.app.errors import (ACTION_RETRY, MIC_MISSING, MIC_NO_SOUND, NO_FULL_ACCESS, make_error,
                              mic_stuck)
from sayso.app.state import AppState, Outcome
from sayso.config import Config
from sayso.recorder import Recorder

R, P, I = bm.SESSION_RECORDING, bm.SESSION_PROCESSING, bm.SESSION_IDLE


def inp(session=I, **kw):
    kw.setdefault("ready", True)
    kw.setdefault("hotkey_words", "Fn or right Option")
    kw.setdefault("can_start", True)
    return bm.BarInput(session=session, **kw)


class Problem:
    def __init__(self, title="No microphone found", action=ACTION_RETRY):
        self.title, self.action = title, action


_seq = itertools.count(1)


def out(status="ok", injected=True, code="", words=0, original=False, app=0, asking=False,
        interrupted=False):
    """A fresh dictation outcome, as AppState.outcome() hands it out."""
    return Outcome(next(_seq), status, injected, code, words, original, app, asking, interrupted)


def dictate(m, *, start=0.0, outcome=None, error=None, through_processing=True):
    """One dictation: record, maybe transcribe, then idle with `outcome` (None: no record, as
    for a discard). Returns the view."""
    old = m._input.outcome
    m.update(inp(R, outcome=old), start)
    if through_processing:
        m.update(inp(P, outcome=old), start + 2)
    return m.update(inp(outcome=outcome or old, error=error), start + 3)


# ---- the states --------------------------------------------------------------------------------

def test_at_rest_it_is_a_sliver_and_hover_shows_the_shortcut():
    m = bm.BarModel()
    v = m.update(inp(), 0)
    assert v.state == bm.RESTING and v.shape == "sliver" and v.label == ""
    m.hover = True
    v = m.view(0)
    assert v.shape == "capsule" and v.label == "Hold Fn to talk"
    assert v.meta == "Click for hands-free mode"


def test_a_push_to_talk_dictation_goes_listening_transcribing_pasted_then_rest():
    m = bm.BarModel()
    m.update(inp(), 0)
    v = m.update(inp(R), 1.0)
    assert v.state == bm.LISTENING and v.wave and v.lamp == bm.LAMP_LISTENING
    assert not v.cancel and v.action == "" and v.meta == "0:00"
    assert m.update(inp(R), 8.2).meta == "0:07"
    v = m.update(inp(P), 9.0)
    assert v.state == bm.TRANSCRIBING and v.dots and v.label == "Transcribing…"
    done = out(words=9)
    v = m.update(inp(outcome=done), 9.5)
    assert v.state == bm.PASTED and v.label == "Pasted" and v.meta == "9 words"
    assert v.action == "" and v.lamp == bm.LAMP_DONE   # clean-up changed nothing: no original
    assert m.update(inp(outcome=done), 9.5 + bm.PASTED_HOLD_S - 0.01).state == bm.PASTED
    assert m.update(inp(outcome=done), 9.5 + bm.PASTED_HOLD_S + 0.001).state == bm.RESTING


def test_pasted_offers_use_original_when_clean_up_changed_the_words_and_stays_to_reach_it():
    m = bm.BarModel()
    m.update(inp(), 0)
    done = out(words=9, original=True)
    v = dictate(m, start=1.0, outcome=done)
    assert v.state == bm.PASTED and v.action == "Use Original"
    assert v.action_do == bm.DO_USE_ORIGINAL and bm.click(v, "action") == bm.CLICK_USE_ORIGINAL
    held = bm.PASTED_ORIGINAL_HOLD_S
    assert held > bm.PASTED_HOLD_S
    assert m.update(inp(outcome=done), 4.0 + held - 0.01).state == bm.PASTED
    assert m.update(inp(outcome=done), 4.0 + held + 0.001).state == bm.RESTING


def test_after_use_original_pasted_shows_again_with_the_originals_word_count():
    """Use Original's own result replaces the Pasted it came from and shows for its full time,
    with no button: the original is in place."""
    m = bm.BarModel()
    m.update(inp(), 0)
    first = out(words=4, original=True)
    dictate(m, start=1.0, outcome=first)
    swapped = out(words=6)   # AppState.observe_use_original, a moment later
    v = m.update(inp(outcome=swapped), 5.0)
    assert v.state == bm.PASTED and v.meta == "6 words" and v.action == ""
    assert m.update(inp(outcome=swapped), 5.0 + bm.PASTED_HOLD_S - 0.01).state == bm.PASTED
    copied = out(code=bm.CODE_COPIED_NO_FIELD, words=6)
    v = m.update(inp(outcome=copied), 5.2)
    assert v.state == bm.COPIED


# ---- where the text went -----------------------------------------------------------------------

def naming(names, **kw):
    """A bar that can look up the running apps in `names` by number. Returns it and what it asked."""
    asked = []

    def app_name(app):
        asked.append(app)
        return names.get(app, "")

    m = bm.BarModel(app_name=app_name, **kw)
    m.update(inp(), 0)
    return m, asked


def test_pasted_says_which_app_the_text_went_to():
    m, asked = naming({11: "Mail", 12: "टिप्पणियाँ"})
    done = out(words=9, app=11)
    v = dictate(m, start=1.0, outcome=done)
    assert v.state == bm.PASTED and v.label == "Pasted in Mail" and v.meta == "9 words"
    assert v.spoken == "Pasted in Mail, 9 words" and v.lamp == bm.LAMP_DONE
    for i in range(5):
        assert m.update(inp(outcome=done), 4.0 + i / 10) == v
    assert asked == [11]                      # once per result, not once per frame
    assert dictate(m, start=10.0, outcome=out(words=1, app=12)).label == "Pasted in टिप्पणियाँ"
    # Use Original's own Pasted: the same field, so the same app.
    v = m.update(inp(outcome=out(words=6, app=12)), 13.1)
    assert (v.label, v.meta, v.action) == ("Pasted in टिप्पणियाँ", "6 words", "")


def test_a_name_stays_long_enough_to_read_and_a_new_dictation_still_takes_its_place_at_once():
    assert bm.PASTED_HOLD_S == 0.6 < bm.PASTED_NAMED_HOLD_S == 1.2 < bm.PASTED_ORIGINAL_HOLD_S
    m, _ = naming({11: "Mail"})
    done = out(words=9, app=11)
    dictate(m, start=1.0, outcome=done)
    assert m.update(inp(outcome=done), 4.0 + 1.2 - 0.01).label == "Pasted in Mail"
    assert m.update(inp(outcome=done), 4.0 + 1.2 + 0.001).state == bm.RESTING
    done = out(words=9, original=True, app=11)
    dictate(m, start=11.0, outcome=done)
    assert m.update(inp(outcome=done), 14.0 + 3.0 - 0.01).label == "Pasted in Mail"
    dictate(m, start=21.0, outcome=out(words=9, app=11))
    assert m.update(inp(R, outcome=m._input.outcome), 24.1).state == bm.LISTENING


def test_a_name_that_comes_a_moment_after_the_result_joins_the_line_that_shows():
    m, asked = naming({11: "Mail"})
    done = out(words=9)
    assert dictate(m, start=1.0, outcome=done).label == "Pasted" and asked == []
    named = replace(done, app=11)
    before = m.view(4.0)
    v = m.update(inp(outcome=named), 4.1)
    assert (v.state, v.label, v.meta) == (bm.PASTED, "Pasted in Mail", "9 words")
    assert bm.announcement(before, v) == "Pasted in Mail, 9 words"
    assert m.update(inp(outcome=named), 4.0 + 1.2 - 0.01) == v and asked == [11]
    # The time counts from the result, and a name never brings the bar back.
    assert m.update(inp(outcome=named), 4.0 + 1.2 + 0.001).state == bm.RESTING
    done = out(words=9)
    dictate(m, start=11.0, outcome=done)
    m.update(inp(outcome=done), 14.7)
    assert m.update(inp(outcome=replace(done, app=11)), 14.8).state == bm.RESTING
    assert asked == [11]


def test_voiceover_says_the_line_once_when_the_app_is_settled():
    from dataclasses import replace

    def spoken(m, *steps):
        """What VoiceOver hears from the end of a dictation on, at each (time, outcome)."""
        said, view = [], m.update(inp(P), 3.9)
        for at, outcome in steps:
            before, view = view, m.update(inp(outcome=outcome), at)
            said.append(bm.announcement(before, view))
        return said

    asked = out(words=9, asking=True)
    named, plain = replace(asked, app=11, asking=False), replace(asked, asking=False)
    m, _ = naming({11: "Mail"})
    assert spoken(m, (4.0, asked), (4.1, asked), (4.2, named), (4.3, named)) == [
        "", "", "Pasted in Mail, 9 words", ""]
    assert m.view(4.3).label == "Pasted in Mail"
    m, _ = naming({11: "Mail"})
    assert spoken(m, (4.0, asked), (4.1, plain), (4.2, plain)) == ["", "Pasted, 9 words", ""]
    m, _ = naming({11: "Mail"})           # the line shows at once, whatever VoiceOver waits for
    m.update(inp(P), 3.9)
    assert m.update(inp(outcome=asked), 4.0).label == "Pasted"
    # No answer at all: said while the line still shows, also at the slow tick.
    m, _ = naming({11: "Mail"})
    said = spoken(m, *((4.0 + i / 10, asked) for i in range(6)))
    assert said == [""] * 5 + ["Pasted, 9 words"] and m.state == bm.PASTED
    assert bm.NAME_WAIT_S + bm.SLOW_TICK_S <= bm.PASTED_HOLD_S


def test_without_a_name_it_says_pasted_as_before():
    m, asked = naming({})
    v = dictate(m, start=1.0, outcome=out(words=9))
    assert (v.label, v.spoken) == ("Pasted", "Pasted, 9 words") and asked == []
    v = dictate(m, start=10.0, outcome=out(words=9, app=11))   # it has no name, or has just quit
    assert (v.label, v.spoken) == ("Pasted", "Pasted, 9 words") and asked == [11]
    assert dictate(bm.BarModel(), outcome=out(words=9, app=11)).label == "Pasted"


@pytest.mark.parametrize("fault", ["name", "measure"])
def test_a_name_that_cannot_be_read_or_measured_never_leaves_the_bar_stuck(fault):
    def boom(*_):
        raise RuntimeError("no such app")

    m = bm.BarModel(**({"app_name": boom} if fault == "name"
                       else {"app_name": lambda app: "Mail", "measure": boom}))
    m.update(inp(), 0)
    done = out(words=9, app=11)
    v = dictate(m, start=1.0, outcome=done)
    assert v.state == bm.PASTED and v.label == "Pasted"
    assert m.update(inp(outcome=done), 4.0 + bm.PASTED_HOLD_S + 0.001).state == bm.RESTING


@pytest.mark.parametrize("original", [False, True])
def test_a_name_never_makes_the_bar_wider_than_its_limit_and_is_never_cut(original):
    """The whole name, or none: never a shortened one, and Use Original stays where it can be
    reached."""
    shown = []
    for n in range(1, 60):
        name = "K" * n
        m, _ = naming({7: name}, measure=measure)
        v = dictate(m, outcome=out(words=128, original=original, app=7))
        assert v.label in ("Pasted", f"Pasted in {name}") and v.spoken.startswith(v.label + ",")
        assert bm.layout(v, measure).width <= bm.NAMED_MAX_W
        assert v.action == ("Use Original" if original else "")
        if v.label != "Pasted":
            shown.append(n)
    assert shown and shown == list(range(1, shown[-1] + 1)) and shown[-1] < 40


def test_the_name_is_gone_with_the_line_it_was_for():
    """Shown and forgotten: at rest, after the next result, or when the next dictation starts,
    nothing in the bar knows it any more."""
    def fresh():
        m, _ = naming({11: "Kavya Mail"})
        done = out(words=9, app=11)
        assert dictate(m, start=1.0, outcome=done).label == "Pasted in Kavya Mail"
        return m, done

    m, done = fresh()
    assert m.update(inp(outcome=done), 4.0 + bm.PASTED_NAMED_HOLD_S + 0.001).state == bm.RESTING
    assert "Kavya" not in repr(vars(m))
    m, done = fresh()
    m.update(inp(R, outcome=done), 4.1)
    assert m.state == bm.LISTENING and "Kavya" not in repr(vars(m))
    m, done = fresh()
    assert m.update(inp(outcome=out(code=bm.CODE_COPIED_NO_FIELD)), 4.1).label == bm.LABEL_COPIED
    assert "Kavya" not in repr(vars(m))
    m, done = fresh()
    m.set_show(bm.SHOW_OFF)
    assert not m.update(inp(outcome=done), 4.1).visible and "Kavya" not in repr(vars(m))


def test_only_a_paste_is_ever_named():
    m, asked = naming({11: "Mail"})
    for i, o in enumerate((out("empty", False, app=11), out("low_confidence", False, app=11),
                           out(code=bm.CODE_COPIED_NO_FIELD, app=11),
                           out("cancelled", False, app=11),
                           out(injected=False, code="no_original", app=11))):
        assert "Mail" not in dictate(m, start=10.0 * (i + 1), outcome=o).label
    assert asked == []


def test_voiceover_hears_the_app_with_the_result():
    m, _ = naming({11: "Mail"})
    before = m.update(inp(P), 1.0)
    assert bm.announcement(before, m.update(inp(outcome=out(words=1, app=11)), 2.0)) == \
        "Pasted in Mail, 1 word"


def test_with_the_bars_own_fonts_common_names_fit_and_the_limit_is_a_width_it_has_already():
    pytest.importorskip("AppKit")
    from functools import partial

    from sayso.app import bar

    width = partial(bar._width, bar._fonts())
    m = bm.BarModel()
    m.update(inp(hotkey_words="right Option"), 0)
    m.hover = True
    hint = bm.layout(m.view(0), width).width
    assert abs(hint - bm.NAMED_MAX_W) <= 20    # the font is not the same in every version of macOS

    def label(name, original):
        m, _ = naming({7: name}, measure=width)
        v = dictate(m, outcome=out(words=128, original=original, app=7))
        assert bm.layout(v, width).width <= bm.NAMED_MAX_W
        return v.label

    for name in ("Mail", "Notes", "Slack", "Safari", "मेल"):
        assert label(name, False) == label(name, True) == f"Pasted in {name}"
    for name in ("WhatsApp", "Messages", "Google Chrome", "Visual Studio Code", "टिप्पणियाँ"):
        assert label(name, False) == f"Pasted in {name}"
    for name in ("कविता लैब्स की साझा टिप्पणियाँ और कामों की पूरी सूची",
                 "Kavya Labs Shared Notes and Weekly Planning for Teams"):
        assert label(name, False) == label(name, True) == "Pasted"


def test_the_bar_on_screen_asks_macos_for_the_name_and_measures_it(monkeypatch):
    """The model above gets both from the test. This is the bar that the app makes."""
    AppKit = pytest.importorskip("AppKit")
    if AppKit.NSScreen.mainScreen() is None:
        pytest.skip("no window server")
    from sayso import pasted_in
    from sayso.app import bar

    names = {7: "Kavya Mail", 8: "Kavya Labs Shared Notes and Weekly Planning for Teams"}
    monkeypatch.setattr(pasted_in, "running_app",
                        lambda pid: SimpleNamespace(localizedName=lambda: names[pid]))
    b = bar.RecordingBar(make_controller()[0])      # made, never shown
    b.model.update(inp(), 0)
    assert dictate(b.model, outcome=out(words=9, app=7)).label == "Pasted in Kavya Mail"
    assert dictate(b.model, outcome=out(words=9, app=8)).label == "Pasted"
    b.close()


# ---- the pointer over the bar --------------------------------------------------------------------

@pytest.fixture()
def resting(monkeypatch):
    """The bar at rest, made and never shown: nothing on this Mac's screen changes. `at` is where the
    pointer is, `went` the size of every change the bar makes, `now` what the bar finds when it looks
    at the app, the clock and the mouse button."""
    AppKit = pytest.importorskip("AppKit")
    if AppKit.NSScreen.mainScreen() is None:
        pytest.skip("no window server")
    from sayso.app import bar

    pointer = SimpleNamespace(x=0.0, y=0.0)
    now = SimpleNamespace(app=inp(), time=100.0, button=0)
    monkeypatch.setattr(bar, "NSEvent", SimpleNamespace(
        mouseLocation=lambda: pointer, pressedMouseButtons=lambda: now.button))
    monkeypatch.setattr(bar, "time", SimpleNamespace(monotonic=lambda: now.time))
    monkeypatch.setattr(bm, "read_input", lambda controller: now.app)
    b = bar.RecordingBar(make_controller()[0])
    went = []
    b._animate = lambda duration, change, done: went.append(b._frame[2:])
    b._shown, b._visible = True, (0.0, 0.0, 1440.0, 900.0)
    b.tick()
    x, y, w, h = b._frame
    assert (w, h) == (bm.SLIVER_W, bm.SLIVER_H + bm.SLIVER_PAD_TOP) and not b.panel.isVisible()
    went.clear()

    def at(px, py):
        pointer.x, pointer.y = px, py

    yield SimpleNamespace(bar=b, at=at, went=went, now=now, middle=(x + w / 2, y + h / 2))
    assert not b.panel.isVisible()
    b.close()


def large(size):
    return size[1] == bm.CAPSULE_H


def test_the_bar_believes_the_pointer_and_not_a_wrong_message(resting):
    """While the bar grew, macOS said "gone" and "over it" in turn under a pointer that rested on it,
    and the bar went to and fro several times a second."""
    b = resting.bar
    resting.at(*resting.middle)
    b.view.mouseEntered_(None)
    for _ in range(5):
        b.view.mouseExited_(None)
        b.view.mouseEntered_(None)
        b.tick()
    assert [large(size) for size in resting.went] == [True]      # it grew once
    resting.at(resting.middle[0], resting.middle[1] + 300)
    b.view.mouseExited_(None)
    b.view.mouseExited_(None)
    assert [large(size) for size in resting.went] == [True, False]


def test_a_pointer_that_left_without_a_message_is_noticed_by_the_next_tick(resting):
    b = resting.bar
    resting.at(*resting.middle)
    b.view.mouseEntered_(None)
    b.tick()
    assert b.model.hover
    resting.at(5.0, 5.0)
    b.tick()
    assert not b.model.hover and [large(size) for size in resting.went] == [True, False]


def middle_of(bar):
    x, y, w, h = bar._frame
    return x + w / 2, y + h / 2


def test_the_cancel_button_does_not_come_and_go_under_a_resting_pointer(resting):
    """While Sayso listens, that button comes with the pointer and goes with it."""
    b = resting.bar
    resting.now.app = inp(R)
    b.tick()
    resting.went.clear()
    resting.at(*middle_of(b))
    b.view.mouseEntered_(None)
    for _ in range(5):
        b.view.mouseExited_(None)
        b.view.mouseEntered_(None)
        b.tick()
    assert b.current.cancel and len(resting.went) == 1
    resting.at(5.0, 5.0)
    b.tick()
    assert not b.current.cancel and len(resting.went) == 2


def test_a_result_stays_under_the_pointer_and_goes_once_it_has_left(resting):
    b = resting.bar
    resting.now.app = inp(R)
    b.tick()
    resting.now.app = inp(outcome=out(words=9))
    b.tick()
    resting.at(*middle_of(b))
    b.view.mouseEntered_(None)
    resting.now.time += 60
    b.tick()
    assert b.current.label == "Pasted"
    resting.at(5.0, 5.0)     # and macOS does not say so
    b.tick()
    assert b.current.state == bm.RESTING and b.current.label == ""


def test_the_bar_grows_into_the_message_under_a_resting_pointer(resting):
    b = resting.bar
    resting.now.app = inp(R)
    b.tick()
    resting.at(*middle_of(b))
    b.view.mouseEntered_(None)
    done = out("empty", False)
    for app, label in ((inp(P), "Transcribing…"), (inp(outcome=done), "No speech detected"),
                       (inp(outcome=done, stuck=mic_stuck(False)), STUCK_LABEL)):
        resting.now.app = app
        resting.now.time += 3
        b.tick()
        assert b.current.label == label and b.model.hover


def test_a_bar_in_the_hand_does_not_shrink(resting):
    """During a drag the bar follows the pointer and is not where it last went."""
    b = resting.bar
    resting.at(*resting.middle)
    b.view.mouseEntered_(None)
    resting.now.button = 1
    b.mouse_down()
    resting.at(20.0, 700.0)
    b.view.mouseExited_(None)
    b.tick()
    assert b.model.hover and [large(size) for size in resting.went] == [True]


@pytest.mark.parametrize("other_buttons", [0, 2])
def test_a_press_whose_end_got_lost_does_not_keep_the_bar_large(resting, other_buttons):
    b, did = resting.bar, []
    b.do = did.append
    resting.at(*resting.middle)
    b.view.mouseEntered_(None)
    resting.now.button = 1
    b.mouse_down()
    resting.at(5.0, 5.0)
    b.tick()
    assert [large(size) for size in resting.went] == [True]
    resting.now.button = other_buttons   # let go, and macOS does not say so
    for _ in range(3):
        b.tick()
    assert [large(size) for size in resting.went] == [True, False]
    assert did == []                     # and it is no click


@pytest.mark.parametrize("shows, reduce, soon, later", [
    (inp(), False, 2, 1), (inp(R), False, 14, 3), (inp(R), True, 4, 2)],
    ids=["at rest", "it listens", "it listens, Reduce Motion"])
def test_a_lost_press_ends_after_the_same_time_in_every_state(resting, shows, reduce, soon, later):
    """The bar ticks 5 times a second at rest and 30 times while its bars move. Three ticks were half a
    second there and a tenth of one here."""
    b = resting.bar
    b.reduce_motion = lambda: reduce
    resting.now.app = shows
    b.tick()
    resting.at(*middle_of(b))
    b.view.mouseEntered_(None)
    resting.now.button = 1
    b.mouse_down()
    b.tick()
    resting.now.button = 0
    for _ in range(soon):
        b.tick()
    assert b._drag is not None
    for _ in range(later):
        b.tick()
    assert b._drag is None


def test_the_bar_knows_how_often_the_app_looks():
    ui = pytest.importorskip("sayso.app.ui")
    assert bm.APP_TICK_S == ui.TICK_SECONDS


def test_a_press_that_goes_on_does_not_end(resting):
    """Two short looks with the button up do not add up."""
    b = resting.bar
    resting.at(*resting.middle)
    b.view.mouseEntered_(None)
    b.mouse_down()
    for button in (0, 0, 1, 0, 0):
        resting.now.button = button
        b.tick()
    assert b._drag is not None


@pytest.mark.parametrize("ticks", [0, 1, 2, 4])
@pytest.mark.parametrize("shows, button, what", [
    (inp(outcome=out(words=9, original=True)), "action", bm.CLICK_USE_ORIGINAL),
    (inp(R), "cancel", bm.CLICK_CANCEL)], ids=["a result", "it listens"])
def test_a_pointer_that_moves_on_right_after_a_click_does_not_change_it(resting, shows, button, what,
                                                                        ticks):
    """The bar shrank under the click before macOS said that the button is up. Use Original then
    started a dictation, and Cancel did nothing."""
    b, did = resting.bar, []
    b.do = did.append
    resting.now.app = inp(R)
    b.tick()
    resting.now.app = shows
    b.tick()
    resting.at(*middle_of(b))
    b.view.mouseEntered_(None)
    b.tick()
    piece = next(p for p in b.lay.pieces if p.kind == button)
    resting.now.time += 1    # a button that has just come takes no click yet
    resting.now.button = 1
    b.mouse_down()
    b.tick()
    resting.now.button = 0
    resting.now.time += 60
    resting.at(5.0, 700.0)
    for _ in range(ticks):
        b.tick()
    b.mouse_up(piece.x + piece.width / 2, b.lay.height / 2)
    assert did == [what]


@pytest.mark.parametrize("show", [bm.SHOW_ALWAYS, bm.SHOW_WHILE_DICTATING])
def test_a_drag_whose_end_got_lost_ends_where_the_bar_was_let_go(resting, show):
    """It stayed there, large and empty, and with "while dictating" it did not come back."""
    b, places = resting.bar, []
    b.controller.set_bar_position = places.append
    b.model.set_show(show)
    resting.now.app = inp(R)
    b.tick()
    x, y = middle_of(b)
    resting.at(x, y)
    b.view.mouseEntered_(None)
    resting.now.button = 1
    b.mouse_down()
    resting.at(x - 600.0, y)
    b.mouse_dragged()
    b.tick()
    resting.now.button = 0   # let go, and macOS does not say so
    b.tick()
    b.tick()
    assert places == []      # it may still say so
    for _ in range(20):
        b.tick()
    assert places == [b.edge] and b._drag is None
    resting.at(5.0, 700.0)
    b.tick()
    assert b._shown and b._frame == bm.bar_frame(b.edge, b._visible, b.lay) and not b.model.hover


def test_a_lost_drag_of_a_bar_that_is_gone_drops_nothing(resting):
    b, places = resting.bar, []
    b.controller.set_bar_position = places.append
    resting.at(*resting.middle)
    b.view.mouseEntered_(None)
    resting.now.button = 1
    b.mouse_down()
    resting.at(20.0, 700.0)
    b.mouse_dragged()
    resting.now.button = 0
    b._shown = False         # hidden for an hour, say
    for _ in range(3):
        b._end_a_lost_press()
    assert places == [] and b._drag is None
    b._shown, b.do = True, places.append     # back again before macOS tells the end
    b.mouse_up(3.0, 3.0)
    assert places == []


def test_a_click_that_is_told_late_is_still_a_click(resting):
    b, did = resting.bar, []
    b.do = did.append
    resting.at(*resting.middle)
    b.view.mouseEntered_(None)
    b.mouse_down()
    for _ in range(10):
        b.tick()
    assert b._drag is None and did == []
    b.mouse_up(3.0, 3.0)
    assert did == [bm.CLICK_START]


def test_a_second_press_has_its_own_time_to_end(resting):
    b, did = resting.bar, []
    b.do = did.append
    resting.at(*resting.middle)
    b.view.mouseEntered_(None)
    b.mouse_down()   # its end gets lost
    b.tick()
    b.tick()
    b.mouse_down()
    b.tick()
    b.tick()
    assert b._drag is not None
    b.mouse_up(3.0, 3.0)
    assert did == [bm.CLICK_START]


@pytest.mark.parametrize("ticks", [0, 1, 2, 3, 30])
@pytest.mark.parametrize("shows", [inp(), inp(R)], ids=["at rest", "it listens"])
def test_a_look_between_letting_go_and_its_message_does_not_make_a_drag_a_click(resting, ticks,
                                                                                shows):
    """A click on the bar starts a dictation, or cancels one. Also when the message comes so late that
    the bar has been dropped already."""
    b, did = resting.bar, []
    b._drop, b._click = lambda: did.append("drop"), lambda x, y: did.append("click")
    resting.now.app = shows
    b.tick()
    resting.at(*middle_of(b))
    b.view.mouseEntered_(None)
    resting.now.button = 1
    b.mouse_down()
    resting.at(20.0, 700.0)
    b.mouse_dragged()
    resting.now.button = 0
    for _ in range(ticks):
        b.tick()
    b.mouse_up(3.0, 3.0)
    for _ in range(30):
        b.tick()
    assert did == ["drop"]
    b.mouse_down()           # and the next press is a press of its own
    b.mouse_up(3.0, 3.0)
    assert did == ["drop", "click"]


def test_over_counts_the_outermost_rows_and_one_point_more():
    frame = (100.0, 50.0, 52.0, 18.0)
    for point in ((100, 50), (152, 68), (99, 60), (153, 60), (126, 49), (126, 69)):
        assert bm.over(frame, point), point
    for point in ((98.9, 60), (153.1, 60), (126, 48.9), (126, 69.1), (0, 0)):
        assert not bm.over(frame, point), point


@pytest.mark.parametrize("edge", bm.EDGES)
def test_a_pointer_on_the_small_bar_is_also_on_the_hint_that_grows_out_of_it(edge):
    """Else the bar would shrink away from the pointer, grow again, and never come to rest."""
    small = bm.bar_frame(edge, VISIBLE, bm.layout(bm.BarView(bm.RESTING, "sliver"), measure))
    hint = bm.bar_frame(edge, VISIBLE, bm.layout(
        bm.BarView(bm.RESTING, "capsule", label="Hold Fn to talk", meta=bm.HOVER_META), measure))
    x, y, w, h = small
    for px, py in itertools.product((x, x + w / 2, x + w), (y, y + h / 2, y + h)):
        assert bm.over(hint, (px, py))


def test_a_bar_that_has_faded_away_keeps_nothing_of_what_it_said():
    """The last view stays drawn while the bar fades out. After that it is dropped, with the name
    of the app in it."""
    AppKit = pytest.importorskip("AppKit")
    if AppKit.NSScreen.mainScreen() is None:
        pytest.skip("no window server")
    from sayso.app import bar

    b = bar.RecordingBar(make_controller()[0])      # made, never shown
    view = bm.BarView(bm.PASTED, "capsule", label="Pasted in Kavya Mail", meta="9 words",
                      action="Use Original", action_do=bm.DO_USE_ORIGINAL, lamp=bm.LAMP_DONE,
                      spoken="Pasted in Kavya Mail, 9 words")

    def said():
        return repr((b.current, b.lay, vars(b.model), b._a11y_for, str(b.view.accessibilityLabel()),
                     str(b.panel.accessibilityLabel())))

    b.current, b.lay, b._shown = view, bm.layout(view, b._measure), True
    b.panel.setAccessibilityLabel_(view.spoken)
    assert len(b.accessibility_actions()) == 1 and "Kavya" in said()
    fades = []
    b._animate = lambda duration, change, done: fades.append(done)
    b._render(bm.BarView())
    assert b.current is view                         # still fading
    fades.pop()()
    assert "Kavya" not in said() and "Use Original" not in repr(b.lay)
    assert b.accessibility_actions() == [] and not b.panel.isVisible()
    b.close()


@pytest.mark.parametrize("code, label", [
    ("no_original", "No original to use"),
    ("same", "Original already in place"),
    ("failed", "Could not use the original"),
])
def test_use_original_with_nothing_to_use_says_so_briefly_and_is_never_silent(code, label):
    """The hot key takes the keys from the app in front, so a press must show something. Said in
    the Nothing pasted capsule, held as long, in its own words."""
    m = bm.BarModel()
    m.update(inp(), 0)
    nothing = out(injected=False, code=code)   # AppState.observe_use_original
    v = m.update(inp(outcome=nothing), 5.0)
    assert v.state == bm.NOTHING_PASTED and v.label == label and v.spoken == label
    assert v.meta == "" and v.action == "" and v.lamp == bm.LAMP_NO_SPEECH
    assert m.update(inp(outcome=nothing), 5.0 + bm.NO_SPEECH_HOLD_S - 0.01).state == \
        bm.NOTHING_PASTED
    assert m.update(inp(outcome=nothing), 5.0 + bm.NO_SPEECH_HOLD_S + 0.001).state == bm.RESTING
    # A dictation that pastes nothing afterwards says its own words again.
    v = dictate(m, outcome=out("low_confidence", False), start=10)
    assert v.state == bm.NOTHING_PASTED and v.label == bm.LABEL_NOTHING_PASTED


def test_nothing_to_use_follows_the_outcome_codes_use_original_records():
    from sayso import original

    assert set(bm.LABELS_NOTHING_TO_USE) == {original.NO_ORIGINAL, original.SAME,
                                             original.FAILED}


def test_hover_while_listening_shows_cancel_and_hands_free_shows_cancel_and_done():
    m = bm.BarModel()
    m.update(inp(R), 0)
    m.hover = True
    v = m.update(inp(R), 1)
    assert v.cancel and v.action == ""
    m.hover = False
    v = m.update(inp(R, hands_free=True), 2)
    assert v.state == bm.HANDS_FREE and v.cancel and v.action == "Done"
    assert v.action_do == bm.DO_DONE and v.meta == "0:02"   # the timer runs from the press


def test_a_tap_turns_listening_into_hands_free_mode_without_restarting_the_timer():
    m = bm.BarModel()
    m.update(inp(R), 10)
    v = m.update(inp(R, hands_free=True), 10.2)
    assert v.state == bm.HANDS_FREE
    assert m.update(inp(R, hands_free=True), 112.5).meta == "1:42"


def test_a_cancelled_recording_goes_straight_back_to_rest():
    m = bm.BarModel()
    assert dictate(m, outcome=out("cancelled", False), through_processing=False).state == bm.RESTING
    assert dictate(m, outcome=None, through_processing=False).state == bm.RESTING   # discarded


def test_no_speech_says_so_and_pastes_nothing():
    m = bm.BarModel()
    nothing = out("empty", False)
    v = dictate(m, outcome=nothing)
    assert v.state == bm.NO_SPEECH and v.label == "No speech detected"
    assert v.meta == "Nothing pasted" and v.lamp == bm.LAMP_NO_SPEECH
    assert m.update(inp(outcome=nothing), 3 + bm.NO_SPEECH_HOLD_S).state == bm.RESTING


def test_no_text_field_says_copied_and_what_to_press():
    m = bm.BarModel()
    v = dictate(m, outcome=out(code=bm.CODE_COPIED_NO_FIELD, words=3))
    assert v.state == bm.COPIED and v.label == "Copied. Press Command-V to paste"


INTERRUPTED_LABEL = "The microphone was interrupted. Some of the text may be missing or wrong"


@pytest.mark.parametrize("result", [
    {"words": 3}, {"words": 3, "original": True, "app": 7}])
def test_an_interrupted_microphone_is_said_in_place_of_pasted(result):
    m = bm.BarModel()
    m.update(inp(), 0)
    done = out(**result, interrupted=True)
    before = m.update(inp(P), 2)
    v = m.update(inp(outcome=done), 3)
    assert (v.state, v.label) == (bm.INTERRUPTED, INTERRUPTED_LABEL)
    assert (v.meta, v.action, v.lamp) == ("", "", bm.LAMP_ATTENTION)
    assert bm.announcement(before, v) == INTERRUPTED_LABEL + "."
    held = 3 + bm.INTERRUPTED_HOLD_S
    assert m.update(inp(outcome=done), held - 0.01).state == bm.INTERRUPTED
    for later in (held, held + 1, held + 600):
        assert m.update(inp(outcome=done), later).state == bm.RESTING
    assert dictate(m, start=700, outcome=out(words=3)).label == "Pasted"


@pytest.mark.parametrize("first, says, held", [
    ({"outcome": out(code=bm.CODE_COPIED_NO_FIELD, words=3, interrupted=True)}, "Copied",
     bm.COPIED_HOLD_S),
    ({"outcome": out(code="copied_limited", words=3, injected=False, interrupted=True),
      "error": Problem("Copied, not pasted: Sayso has limited access")}, "Copied",
     bm.ATTENTION_HOLD_S),
    ({"outcome": out("empty", False, interrupted=True)}, "No speech detected", bm.NO_SPEECH_HOLD_S),
    ({"outcome": out(injected=False, interrupted=True)}, "Nothing pasted", bm.NO_SPEECH_HOLD_S),
    ({"outcome": out("low_confidence", False, interrupted=True)}, "Nothing pasted",
     bm.NO_SPEECH_HOLD_S)])
def test_where_the_text_is_or_that_there_is_none_comes_before_an_interrupted_microphone(
        first, says, held):
    """Else a person looks for a text with gaps where there is none."""
    m = bm.BarModel()
    m.update(inp(P), 0)
    where = m.update(inp(**first), 1)
    assert where.label.startswith(says)
    assert m.update(inp(**first), 1 + held - 0.01).label == where.label
    assert m.update(inp(**first), 1 + held).label == INTERRUPTED_LABEL     # no look at rest between
    assert m.update(inp(**first), 0.9 + held + bm.INTERRUPTED_HOLD_S).label == INTERRUPTED_LABEL
    for later in (1, 2, 600):
        assert m.update(inp(**first), held + bm.INTERRUPTED_HOLD_S + later).state == bm.RESTING


def test_a_cancelled_dictation_says_nothing_of_an_interrupted_microphone():
    m = bm.BarModel()
    done = out("cancelled", False, interrupted=True)
    assert dictate(m, outcome=done).state == bm.RESTING
    for later in (4, 5, 60):
        assert m.update(inp(outcome=done), later).state == bm.RESTING


@pytest.mark.parametrize("cancelled", [False, True])
def test_the_next_dictation_takes_the_place_of_what_was_still_to_be_said(cancelled):
    m = bm.BarModel()
    m.update(inp(), 0)
    first = out(code=bm.CODE_COPIED_NO_FIELD, words=3, interrupted=True)
    dictate(m, outcome=first)
    done = first if cancelled else out(words=3)     # Esc before the first sound leaves no result
    assert dictate(m, start=4, outcome=done).state == (bm.RESTING if cancelled else bm.PASTED)
    for later in (8, 12, 60):
        assert m.update(inp(outcome=done), later).state == bm.RESTING


def test_with_the_bars_own_fonts_that_an_interrupted_microphone_fits_on_every_screen():
    """The smallest a MacBook's screen can be set to is 1024 points wide."""
    pytest.importorskip("AppKit")
    from functools import partial

    from sayso.app import bar

    m = bm.BarModel()
    m.update(inp(), 0)
    v = dictate(m, outcome=out(words=3, interrupted=True))
    lay = bm.layout(v, partial(bar._width, bar._fonts()))
    assert [p.kind for p in lay.pieces] == ["lamp", "label"]
    assert lay.width < 1024 * 0.55


def test_a_failed_dictation_needs_attention_with_one_fix_button():
    m = bm.BarModel()
    problem = Problem()
    failed = out("error", False)
    v = dictate(m, outcome=failed, error=problem)
    assert v.state == bm.ATTENTION and v.label == "No microphone found"
    assert v.action == "Fix…" and v.action_do == bm.DO_FIX and v.lamp == bm.LAMP_ATTENTION
    assert m.fix_action == ACTION_RETRY
    # It goes back to rest after a while, and the same problem does not pop up again.
    assert m.update(inp(error=problem, outcome=failed), 3 + bm.ATTENTION_HOLD_S).state == bm.RESTING
    assert m.update(inp(error=problem, outcome=failed), 30).state == bm.RESTING


def test_a_problem_recorded_just_after_the_session_went_idle_still_shows():
    m = bm.BarModel()
    assert dictate(m, outcome=None, through_processing=False).state == bm.RESTING
    assert m.update(inp(error=Problem(), outcome=out("error", False)), 3.05).state == bm.ATTENTION


def test_a_problem_outside_a_dictation_shows_even_before_the_engine_is_ready():
    m = bm.BarModel()
    assert m.update(inp(ready=False), 0).state == bm.HIDDEN
    v = m.update(inp(ready=False, error=Problem("Speech model not downloaded", "guide")), 1)
    assert v.state == bm.ATTENTION and m.fix_action == "guide"
    assert m.update(inp(ready=False, error=None), 2).state == bm.HIDDEN   # fixed meanwhile


@pytest.mark.parametrize("late", ["error", "cancelled"])
def test_the_reason_why_sayso_ended_stays_when_the_last_dictation_comes_to_nothing(late):
    """Sayso ends by itself while a dictation is being written. That one fails a moment later, and
    the reason in the menu stays. So does the one in the bar."""
    m = bm.BarModel()
    m.update(inp(P), 0)
    why = Problem("Sayso cannot detect your shortcut", "guide")
    assert m.update(inp(ready=False, error=why), 1).state == bm.ATTENTION
    gone = inp(ready=False, error=why, outcome=out(late, False))
    assert m.update(gone, 3).label == "Sayso cannot detect your shortcut"
    assert m.update(gone, 0.9 + bm.ATTENTION_HOLD_S).state == bm.ATTENTION
    assert m.update(gone, 1 + bm.ATTENTION_HOLD_S).state == bm.HIDDEN      # its own time, no more


def test_a_fixed_problem_leaves_attention_at_once():
    m = bm.BarModel()
    m.update(inp(error=Problem()), 0)
    assert m.update(inp(), 1).state == bm.RESTING


# ---- macOS did not let go of the microphone ------------------------------------------------------

STUCK_LABEL = "macOS did not let go of the microphone"


def test_a_stuck_microphone_shows_by_itself_with_a_button_that_says_what_it_does():
    """Nobody has to press the shortcut to learn it: it shows a few seconds after the dictation."""
    m = bm.BarModel()
    done = out(words=3)
    dictate(m, outcome=done)                                          # ends at 3
    rest = m.update(inp(outcome=done), 5)
    assert rest.state == bm.RESTING
    stuck = mic_stuck(True)
    v = m.update(inp(outcome=done, stuck=stuck), 6)
    assert (v.state, v.label, v.action) == (bm.ATTENTION, STUCK_LABEL, "Restart Sayso")
    assert v.action_do == bm.DO_FIX and v.lamp == bm.LAMP_ATTENTION and m.fix_action == "restart"
    assert bm.announcement(rest, v) == ("macOS did not let go of the microphone. Sayso can't hear "
                                        "you. Your last dictation is safe.")
    assert bm.accessible_actions(v) == [("Restart Sayso", bm.CLICK_FIX)]
    # It goes back to rest after a while, and does not pop up again by itself.
    held = 6 + bm.ATTENTION_HOLD_S
    assert m.update(inp(outcome=done, stuck=stuck), held - 0.01).state == bm.ATTENTION
    for later in (held, held + 1, held + 600):
        assert m.update(inp(outcome=done, stuck=stuck), later).state == bm.RESTING


@pytest.mark.parametrize("result", [
    {"code": "copied_no_field"}, {"code": "copied_limited", "injected": False},
    {"code": "copied_not_allowed", "injected": False}, {"injected": False},
    {"status": "empty", "injected": False}, {"injected": False, "code": bm.NO_ORIGINAL},
    {"status": "low_confidence", "injected": False}, {"status": "error", "injected": False},
    {"status": "cancelled", "injected": False}, {"words": 3}, {"words": 3, "original": True}])
def test_the_time_that_a_line_needs_is_the_time_that_the_bar_shows_it(result):
    """Restart Sayso ends Sayso after that (restart.py). Not for a pasted one: it is there to be
    seen."""
    m, o = bm.BarModel(), out(**result)
    m.update(inp(P), 0)
    needs = bm.reading_time(o)
    first = m.update(inp(outcome=o), 1).state
    if first == bm.PASTED:
        assert needs == 0
    elif needs:
        assert m.update(inp(outcome=o), 1 + needs - 0.01).state == first != bm.RESTING
        assert m.update(inp(outcome=o), 1 + needs + 0.01).state == bm.RESTING
    else:
        assert first == bm.RESTING


def test_in_a_restart_the_pointer_does_not_hold_back_that_the_microphone_was_interrupted():
    m, o = bm.BarModel(), out(status="empty", injected=False, interrupted=True)
    m.update(inp(outcome=o), 0)
    m.hover = True      # who clicked the bar's own Restart Sayso has it there
    held = bm.NO_SPEECH_HOLD_S
    waits = inp(ready=False, outcome=o, reading=True)
    assert m.update(replace(waits, age=held - 0.1), held - 0.1).label == bm.LABEL_NO_SPEECH
    assert m.update(replace(waits, age=held + 0.1), held + 0.1).label == bm.LABEL_INTERRUPTED


@pytest.mark.parametrize("stuck, last", [
    (mic_stuck(True), " Your last dictation is safe."), (mic_stuck(False), ""),
    (mic_stuck(True, transcribing=True), " Your last dictation is still being transcribed."),
    (mic_stuck(True, transcribing=True, waited=True), " Your last dictation is still being "
     "transcribed. Click Restart Sayso again to restart without it.")])
def test_voiceover_says_of_the_last_dictation_what_is_true(stuck, last):
    m = bm.BarModel()
    rest = m.update(inp(), 0)
    assert bm.announcement(rest, m.update(inp(stuck=stuck), 1)) == (
        "macOS did not let go of the microphone. Sayso can't hear you." + last)


def test_a_resting_bar_does_not_ask_for_the_shortcut_while_the_microphone_is_stuck():
    """A look at the bar shows the message again, with its button."""
    m = bm.BarModel()
    stuck = mic_stuck(True)
    m.update(inp(stuck=stuck), 0)
    assert m.update(inp(stuck=stuck), 60).state == bm.RESTING
    m.hover = True
    assert m.view(60.1).shape == "sliver"                    # until the next tick, never the hint
    v = m.update(inp(stuck=stuck), 60.2)
    assert v.label == STUCK_LABEL and m.fix_action == "restart"
    assert m.update(inp(stuck=stuck), 120).label == STUCK_LABEL    # as long as the pointer is there
    m.hover = False
    assert m.update(inp(stuck=stuck), 121).state == bm.RESTING


@pytest.mark.parametrize("result, held", [
    ({"words": 3}, bm.PASTED_HOLD_S),
    ({"words": 3, "original": True}, bm.PASTED_ORIGINAL_HOLD_S),
    ({"words": 3, "code": bm.CODE_COPIED_NO_FIELD}, bm.COPIED_HOLD_S),
    ({"words": 3, "interrupted": True}, bm.INTERRUPTED_HOLD_S),
    ({"status": "empty"}, bm.NO_SPEECH_HOLD_S),
    ({"status": "low_confidence", "injected": False}, bm.NO_SPEECH_HOLD_S),
])
def test_a_result_has_its_full_time_before_a_stuck_microphone_is_said(result, held):
    """A dictation that takes longer than three seconds to transcribe: the hang is known before
    the text is there. Where the text went comes first, above all when it is only on the
    clipboard."""
    m = bm.BarModel()
    m.update(inp(R), 0)
    stuck, done = mic_stuck(True), out(**result)
    for t in (1, 5, 9):
        assert m.update(inp(P, stuck=stuck), t).state == bm.TRANSCRIBING
    first = m.update(inp(outcome=done, stuck=stuck), 10)
    assert first.state not in (bm.ATTENTION, bm.RESTING)
    assert m.update(inp(outcome=done, stuck=stuck), 10 + held - 0.01).state == first.state
    v = m.update(inp(outcome=done, stuck=stuck), 10 + held + 0.01)      # no look at rest between
    assert v.label == STUCK_LABEL
    assert m.update(inp(outcome=done, stuck=stuck), 9.9 + held + bm.ATTENTION_HOLD_S).label == \
        STUCK_LABEL
    assert m.update(inp(outcome=done, stuck=stuck), 10.1 + held + bm.ATTENTION_HOLD_S).state == \
        bm.RESTING


@pytest.mark.parametrize("result, held", [
    ({"words": 3}, bm.PASTED_HOLD_S),
    ({"words": 3, "code": bm.CODE_COPIED_NO_FIELD}, bm.COPIED_HOLD_S),
    ({"status": "empty"}, bm.NO_SPEECH_HOLD_S),
    ({"status": "low_confidence", "injected": False}, bm.NO_SPEECH_HOLD_S),
])
def test_a_pointer_that_lies_on_the_bar_does_not_hold_back_a_stuck_microphone(result, held):
    """Whoever ends a dictation with Done has it there. It keeps a result on show for as long as it
    lies there, and this message would never come."""
    m = bm.BarModel()
    m.hover = True
    m.update(inp(R, hands_free=True), 0)
    stuck, done = mic_stuck(True), out(**result)
    first = m.update(inp(outcome=done), 1)
    assert m.update(inp(outcome=done, stuck=stuck), 1 + held - 0.01).state == first.state
    assert m.update(inp(outcome=done, stuck=stuck), 1 + held + 0.01).label == STUCK_LABEL
    assert m.update(inp(outcome=done, stuck=stuck), 600).label == STUCK_LABEL    # kept in its turn
    m.hover = False
    assert m.update(inp(outcome=done, stuck=stuck), 601).state == bm.RESTING


def test_a_line_that_comes_later_gives_the_pointer_back_to_a_stuck_microphone():
    """The message is there under the pointer, and a Use Original finds nothing to use."""
    m = bm.BarModel()
    m.hover = True
    stuck, nothing = mic_stuck(True), out(code=bm.NO_ORIGINAL, injected=False)
    assert m.update(inp(stuck=stuck), 0).label == STUCK_LABEL
    assert m.update(inp(stuck=stuck, outcome=nothing), 20).label == "No original to use"
    assert m.update(inp(stuck=stuck, outcome=nothing), 20.1 + bm.NO_SPEECH_HOLD_S).label == \
        STUCK_LABEL


@pytest.mark.parametrize("before, button", [
    ({"outcome": out(words=3, original=True)}, "Use Original"),
    ({"outcome": out("error", False), "error": Problem("Your Mac is low on memory")}, "Fix…"),
])
def test_restart_sayso_does_not_take_the_place_of_another_button_under_the_pointer(before, button):
    """The next click may be meant for the button that is there, and the two overlap."""
    m = bm.BarModel()
    m.update(inp(P), 0)
    m.hover = True
    stuck = mic_stuck(True)
    for t in (1, 60, 600):
        assert m.update(inp(stuck=stuck, **before), t).action == button
    m.hover = False
    assert m.update(inp(stuck=stuck, **before), 601).label == STUCK_LABEL
    assert m.update(inp(stuck=stuck, **before), 600.9 + bm.ATTENTION_HOLD_S).label == STUCK_LABEL


def test_a_dictation_that_failed_says_so_before_a_stuck_microphone():
    m = bm.BarModel()
    m.update(inp(P), 0)
    problem, failed = Problem("Your Mac is low on memory"), out("error", False)
    stuck = mic_stuck(False)
    v = m.update(inp(outcome=failed, error=problem, stuck=stuck), 1)
    assert v.label == "Your Mac is low on memory" and v.action == "Fix…"
    now = inp(outcome=failed, error=problem, stuck=stuck)
    v = m.update(now, 1 + bm.ATTENTION_HOLD_S)
    assert (v.label, v.action, m.fix_action) == (STUCK_LABEL, "Restart Sayso", "restart")
    assert m.update(now, 1 + 2 * bm.ATTENTION_HOLD_S - 0.1).label == STUCK_LABEL
    assert m.update(now, 1 + 2 * bm.ATTENTION_HOLD_S).state == bm.RESTING
    # One that is settled earlier (Try Again) makes room for it at once.
    m = bm.BarModel()
    m.update(inp(error=problem), 0)
    assert m.update(inp(stuck=stuck), 1).label == STUCK_LABEL


def test_a_cancelled_dictation_shows_nothing_first():
    m = bm.BarModel()
    m.update(inp(P), 0)
    assert m.update(inp(outcome=out("cancelled", False), stuck=mic_stuck(False)), 1).label == \
        STUCK_LABEL


@pytest.mark.parametrize("at_rest", [True, False])
def test_a_press_that_was_refused_shows_it_again_for_its_full_time(at_rest):
    m = bm.BarModel()
    first = mic_stuck(True)
    m.update(inp(stuck=first), 0)
    t = 20 if at_rest else 5
    if at_rest:
        assert m.update(inp(stuck=first), t - 1).state == bm.RESTING
    again = mic_stuck(True)
    assert again == first and again is not first
    refused = inp(outcome=out("error", False, code="mic_stuck"), stuck=again)
    assert m.update(refused, t).label == STUCK_LABEL
    assert m.update(refused, t + bm.ATTENTION_HOLD_S - 0.1).label == STUCK_LABEL
    assert m.update(refused, t + bm.ATTENTION_HOLD_S).state == bm.RESTING


def test_a_refused_press_says_why_also_while_another_problem_waits():
    """An older one, whose button does not help now. Its turn comes when macOS lets go."""
    m, older, stuck = bm.BarModel(), Problem("No microphone found"), mic_stuck(True)
    refused = out("error", False, code="mic_stuck")
    m.update(inp(stuck=stuck), 0)
    assert m.update(inp(stuck=stuck, error=older), 20).state == bm.RESTING
    v = m.update(inp(stuck=mic_stuck(True), error=older, outcome=refused), 21)
    assert (v.label, v.action) == (STUCK_LABEL, "Restart Sayso")
    assert m.update(inp(error=older, outcome=refused), 22).label == "No microphone found"


@pytest.mark.parametrize("seen", [True, False])
def test_a_refused_press_goes_from_listening_to_the_reason(seen):
    """The session says RECORDING for a moment. The bar may see that, and then the end of it before
    the record is there."""
    m = bm.BarModel()
    stuck = mic_stuck(True)
    m.update(inp(stuck=stuck), 0)
    m.update(inp(stuck=stuck), 20)
    m.update(inp(R, stuck=stuck), 21)
    if seen:
        assert m.update(inp(stuck=stuck), 21.1).state == bm.RESTING
    v = m.update(inp(stuck=mic_stuck(True), outcome=out("error", False, code="mic_stuck")), 21.2)
    assert v.label == STUCK_LABEL


def test_a_stuck_microphone_goes_away_when_macos_lets_go():
    m = bm.BarModel()
    m.update(inp(stuck=mic_stuck(True)), 0)
    assert m.update(inp(), 1).state == bm.RESTING
    m.hover = True
    assert m.view(1).label == "Hold Fn to talk"
    m.hover = False
    assert m.update(inp(stuck=mic_stuck(True)), 2).label == STUCK_LABEL    # and it can come back


@pytest.mark.parametrize("after", [0.3, 5.0, 7.8])
def test_when_macos_lets_go_after_a_refused_press_the_bar_says_that_it_heard_nothing(after):
    """For the rest of the eight seconds that such a press has on the bar."""
    m, refused = bm.BarModel(), out("error", False, code="mic_stuck")
    m.update(inp(), 0)
    first = m.update(inp(stuck=mic_stuck(True), outcome=refused), 1)
    assert first.label == STUCK_LABEL
    now = inp(error=replace(make_error(MIC_NO_SOUND), of_refused=True), outcome=refused)
    v = m.update(now, 1 + after)
    assert (v.label, v.action) == ("No sound from the microphone", "Fix…")
    assert bm.announcement(first, v) == "No sound from the microphone"
    assert m.update(now, 1 + bm.ATTENTION_HOLD_S - 0.01).label == v.label
    assert m.update(now, 1 + bm.ATTENTION_HOLD_S + 0.01).state == bm.RESTING
    assert m.update(now, 60).state == bm.RESTING


@pytest.mark.parametrize("stuck, kind, cut_short", [
    (True, NO_FULL_ACCESS, False), (True, MIC_MISSING, True), (False, NO_FULL_ACCESS, True)])
def test_beside_the_message_missing_access_does_not_cut_copied_short(stuck, kind, cut_short):
    """The menu says it: it asked macOS for the access when it was opened."""
    m, copied, problem = bm.BarModel(), out(code="copied_no_field"), make_error(kind)
    beside = {"stuck": mic_stuck(True)} if stuck else {}
    m.update(inp(**beside), 0)
    m.update(inp(**beside), 60)
    assert m.update(inp(outcome=copied, **beside), 61).label == bm.LABEL_COPIED
    v = m.update(inp(outcome=copied, error=problem, **beside), 62)
    assert v.label == (problem.title if cut_short else bm.LABEL_COPIED)


def test_beside_the_message_missing_access_does_not_cut_an_interruption_short():
    m, done, stuck = bm.BarModel(), out(words=3, interrupted=True), mic_stuck(True)
    m.update(inp(stuck=stuck), 0)
    m.update(inp(stuck=stuck), 60)
    assert m.update(inp(stuck=stuck, outcome=done), 61).label == INTERRUPTED_LABEL
    now = inp(stuck=stuck, outcome=done, error=make_error(NO_FULL_ACCESS))
    assert m.update(now, 62).label == INTERRUPTED_LABEL


def test_a_press_that_heard_nothing_is_on_the_bar_also_when_the_reason_comes_after_the_result():
    """Two locks, so the bar can look between them."""
    m, silent = bm.BarModel(), out("error", False, code=MIC_NO_SOUND)
    m.update(inp(R), 0)
    m.update(inp(outcome=silent), 1)
    v = m.update(inp(outcome=silent, error=make_error(MIC_NO_SOUND)), 1.05)
    assert (v.label, v.action) == ("No sound from the microphone", "Fix…")


@pytest.mark.parametrize("before", ["nothing", "a paste", "a refused press"])
def test_a_press_that_heard_nothing_is_on_the_bar_also_when_the_result_comes_after_the_reason(
        monkeypatch, before):
    """The other way round, as `observe_record` does it. The bar looks exactly between the two."""
    m, state, looks = bm.BarModel(), AppState(), []
    state.ready()
    silent = {"status": "error", "code": MIC_NO_SOUND, "error": "the microphone sent no sound"}

    def look(t):
        s = state.snapshot()
        return m.update(inp(error=s.error, stuck=s.stuck, outcome=state.outcome()), t)

    look(0)
    if before == "a paste":
        state.observe_record({"status": "ok", "code": "pasted", "injected": True, "refined": "Hi"})
    elif before == "a refused press":
        state.observe_microphone(True)
        state.observe_record({"status": "error", "code": "mic_stuck", "error": "not let go"})
        look(1)
        state.observe_microphone(False)
        assert look(2).label == "No sound from the microphone"      # of the refused one
    look(3)
    assert look(60).state == bm.RESTING
    state.observe_session("recording")
    state.observe_session("idle")
    note = state._note_outcome
    monkeypatch.setattr(state, "_note_outcome", lambda *a: (looks.append(look(61)), note(*a)))
    state.observe_record(silent)
    for v in (looks[0], look(61.2), look(68)):
        assert (v.label, v.action) == ("No sound from the microphone", "Fix…")
    assert look(70).state == bm.RESTING


@pytest.mark.parametrize("result, label", [
    ({"code": "copied_no_field"}, "Copied. Press Command-V to paste"),
    ({"code": "copied_limited", "injected": False}, "Copied. Press Command-V to paste"),
    ({"status": "empty", "injected": False}, "No speech detected"),
    ({"injected": False}, "Nothing pasted"),
    ({"status": "low_confidence", "injected": False}, "Nothing pasted")])
@pytest.mark.parametrize("before", ["a press", "a problem", "nothing"])
def test_while_a_restart_waits_for_a_line_to_be_read_the_bar_shows_it(result, label, before):
    """A press that was refused before the click had taken it off the bar, or the click took away
    why the words were not pasted."""
    m, done = bm.BarModel(), out(**result)
    m.update(inp(), 0)
    if before == "a press":
        m.update(inp(stuck=mic_stuck(True), outcome=replace(done, code="mic_stuck", seq=2)), 1)
        done = replace(done, seq=1)
    elif before == "a problem":
        m.update(inp(error=Problem("Copied, not pasted: limited access"), outcome=done), 1)
    else:
        m.update(inp(outcome=done), 1)
    waits = inp(ready=False, reading=True, outcome=done)
    for t in (1.2, 3, 5.4):
        assert m.update(waits, t).label == label
    assert m.update(inp(ready=False, outcome=done), 5.5).state == bm.HIDDEN


def test_while_a_restart_waits_after_a_paste_the_bar_shows_nothing_new():
    m, done = bm.BarModel(), out()
    m.update(inp(), 0)
    assert m.update(inp(outcome=out("cancelled", False), ready=False, reading=True), 1).state == \
        bm.HIDDEN
    assert m.update(inp(outcome=done, ready=False, reading=True), 2).label == "Pasted"


def test_when_macos_lets_go_long_after_a_refused_press_the_bar_stays_at_rest():
    """The press had its time. The menu says it until the next recording."""
    m, refused, stuck = bm.BarModel(), out("error", False, code="mic_stuck"), mic_stuck(True)
    m.update(inp(), 0)
    m.update(inp(stuck=stuck, outcome=refused), 1)
    assert m.update(inp(stuck=stuck, outcome=refused), 20).state == bm.RESTING
    late = inp(error=replace(make_error(MIC_NO_SOUND), of_refused=True), outcome=refused)
    for t in (21, 21.2, 40):
        assert m.update(late, t).state == bm.RESTING
    other = inp(error=make_error(MIC_MISSING), outcome=refused)     # a new problem still shows
    assert m.update(other, 41).label == "No microphone found"


@pytest.mark.parametrize("lets_go", [False, True])
def test_another_problem_waits_until_the_message_about_the_microphone_had_its_time(lets_go):
    m = bm.BarModel()
    stuck, other = mic_stuck(True), Problem("Sayso cannot read your Dictionary", "dictionary")
    m.update(inp(stuck=stuck), 0)
    for t in (1, 7.8):
        assert m.update(inp(stuck=stuck, error=other), t).label == STUCK_LABEL
        assert m.fix_action == "restart"
    then = inp(error=other) if lets_go else inp(stuck=stuck, error=other)
    m.update(then, 8)
    for t in (8.2, 15.8):
        v = m.update(then, t)
        assert v.label == "Sayso cannot read your Dictionary" and v.action == "Fix…"
        assert m.fix_action == "dictionary"
    assert m.update(then, 16.3).state == bm.RESTING


def test_a_problem_that_waited_has_all_of_its_time_when_macos_lets_go():
    m = bm.BarModel()
    stuck, other = mic_stuck(True), Problem("Sayso cannot read your Dictionary", "dictionary")
    m.update(inp(stuck=stuck), 0)
    assert m.update(inp(stuck=stuck, error=other), 5).label == STUCK_LABEL
    for t in (6, 13.8):
        assert m.update(inp(error=other), t).label == "Sayso cannot read your Dictionary"
    assert m.update(inp(error=other), 14.2).state == bm.RESTING


@pytest.mark.parametrize("show, after", [(bm.SHOW_WHILE_DICTATING, bm.HIDDEN), (bm.SHOW_OFF, None)])
def test_the_setting_for_the_bar_holds_for_a_stuck_microphone_too(show, after):
    m = bm.BarModel(show)
    stuck = mic_stuck(True)
    if after is None:
        assert m.update(inp(stuck=stuck), 0).state == bm.HIDDEN
        return
    assert m.update(inp(stuck=stuck), 0).label == STUCK_LABEL
    assert m.update(inp(stuck=stuck), bm.ATTENTION_HOLD_S).state == after
    assert m.update(inp(stuck=stuck), 60).state == after


def test_with_the_bars_own_fonts_a_stuck_microphone_fits_on_every_screen():
    """The smallest a MacBook's screen can be set to is 1024 points wide."""
    pytest.importorskip("AppKit")
    from functools import partial

    from sayso.app import bar

    width = partial(bar._width, bar._fonts())
    m = bm.BarModel()
    lay = bm.layout(m.update(inp(stuck=mic_stuck(True)), 0), width)
    assert [p.kind for p in lay.pieces] == ["lamp", "label", "action"]
    assert lay.width < 1024 / 2


def test_the_bar_learns_about_the_microphone_from_the_app_and_its_button_restarts():
    c, _ = make_controller()
    c.state.ready()
    m = bm.BarModel()
    assert m.update(bm.read_input(c), 0).state == bm.RESTING
    c.state.observe_microphone(True)
    assert m.update(bm.read_input(c), 1).label == STUCK_LABEL
    fix = next(i for i in c.menu() if i.action.startswith(mm.ACT_FIX_PREFIX))
    assert fix.action == mm.ACT_FIX_PREFIX + m.fix_action and fix.title == "Restart Sayso"
    c.state.restarting(True)                       # clicked: the bar has nothing more to offer
    assert m.update(bm.read_input(c), 2).state == bm.HIDDEN


# ---- a button that has just come -----------------------------------------------------------------

BROUGHT = [   # what a message brings, its button, and what a click on that one does
    ({"outcome": out(words=9, original=True)}, "Use Original", bm.CLICK_USE_ORIGINAL),
    ({"error": Problem()}, "Fix…", bm.CLICK_FIX),
    ({"stuck": mic_stuck(True)}, "Restart Sayso", bm.CLICK_FIX),
]


def point_at_the_button(resting):
    """Near its right end: with the bar's own fonts every other button comes there too."""
    bar = resting.bar
    piece, (x, y, _, height) = bar.lay.pieces[-1], bar._frame
    assert piece.kind == "action"
    place = x + piece.x + piece.width - 12, y + height / 2
    resting.at(*place)
    bar.view.mouseEntered_(None)
    return place


def let_go(resting, place):
    bar = resting.bar
    bar.mouse_up(place[0] - bar._frame[0], place[1] - bar._frame[1])


def click_at(resting, place):
    resting.bar.mouse_down()
    let_go(resting, place)


def early_clicks(resting, place):
    """The message comes now, and is clicked again and again until just before half a second."""
    came = resting.now.time
    for after in (0, 0.25, 0.4375):
        resting.now.time = came + after
        resting.bar.tick()
        click_at(resting, place)
    resting.now.time = came + 0.5


@pytest.mark.parametrize("edge", ["centre", "right"])
@pytest.mark.parametrize("brings, button, what", BROUGHT, ids=[row[1] for row in BROUGHT])
def test_a_click_meant_for_done_does_not_hit_the_button_that_comes_there(resting, edge, brings,
                                                                         button, what):
    """A double click, say, or the shortcut had ended the dictation already."""
    b, did = resting.bar, []
    b.do, b.edge = did.append, edge
    resting.now.app = inp(R, hands_free=True)
    b.tick()
    place = point_at_the_button(resting)
    click_at(resting, place)
    assert did == [bm.CLICK_FINISH]              # Done itself is as quick as ever
    resting.now.app = inp(**brings)
    resting.now.time += 3
    early_clicks(resting, place)
    assert did == [bm.CLICK_FINISH] and b.current.action == button     # still there
    click_at(resting, place)
    assert did == [bm.CLICK_FINISH, what]


def test_a_click_meant_for_the_resting_bar_does_not_restart_sayso(resting):
    """Whoever wants to begin a dictation points at the bar, and that shows the message again. On
    the right of the screen its button comes where the resting bar was."""
    b, asked = resting.bar, []
    b.controller.handle, b.edge = asked.append, "right"
    resting.now.app = inp(stuck=mic_stuck(True))
    b.tick()
    resting.now.time += bm.ATTENTION_HOLD_S
    b.tick()
    assert b.current.state == bm.RESTING
    place = b._frame[0] + 14, b._frame[1] + b._frame[3] / 2
    resting.at(*place)
    b.view.mouseEntered_(None)
    early_clicks(resting, place)
    assert asked == [] and b.current.action == "Restart Sayso"
    click_at(resting, place)
    assert asked == [mm.ACT_FIX_PREFIX + "restart"]


def test_a_message_that_changes_under_the_pointer_has_a_new_button(resting):
    """Fix… is where it was, and does something else now."""
    b, did = resting.bar, []
    b.do, b.edge = lambda what: did.append((what, b.model.fix_action)), "right"
    resting.now.app = inp(error=Problem())
    b.tick()
    place = point_at_the_button(resting)
    for app, action in ((inp(error=Problem("Speech model not downloaded", "guide")), "guide"),
                        (inp(stuck=mic_stuck(True)), "restart")):
        resting.now.time += 3
        resting.now.app = app
        early_clicks(resting, place)
        assert did == [] and b.model.fix_action == action
        click_at(resting, place)
        assert did == [(bm.CLICK_FIX, action)]
        did.clear()


@pytest.mark.parametrize("held", [0.25, 2])
def test_a_press_that_began_before_the_button_came_does_not_count(resting, held):
    """It was meant for the line before, however long the mouse button stays down."""
    b, did, nothing = resting.bar, [], out("empty", False)
    b.do = did.append
    resting.now.app = inp(outcome=nothing)
    b.tick()
    assert b.current.label == "No speech detected"
    place = middle_of(b)[0] + 92, middle_of(b)[1]
    resting.at(*place)
    b.view.mouseEntered_(None)
    resting.now.button = 1
    b.mouse_down()
    resting.now.app = inp(outcome=nothing, stuck=mic_stuck(False))
    resting.now.time += bm.NO_SPEECH_HOLD_S
    b.tick()
    assert b.current.action == "Restart Sayso"
    resting.now.time += held
    b.tick()
    resting.now.button = 0
    let_go(resting, place)
    assert did == []
    resting.now.time += 1
    click_at(resting, place)
    assert did == [bm.CLICK_FIX]


def test_voiceover_names_the_button_and_does_not_have_to_wait(resting):
    b, asked = resting.bar, []
    b.controller.handle = asked.append
    resting.now.app = inp(stuck=mic_stuck(True))
    b.tick()
    [action] = b.accessibility_actions()
    assert action.name() == "Restart Sayso"
    action.target().perform_(action)
    assert asked == [mm.ACT_FIX_PREFIX + "restart"]


@pytest.mark.parametrize("shows, target, what", [
    (inp(), "", bm.CLICK_START),
    (inp(R, hands_free=True), "cancel", bm.CLICK_CANCEL),
    (inp(R, hands_free=True), "action", bm.CLICK_FINISH)])
def test_a_click_that_begins_or_ends_a_dictation_never_has_to_wait(shows, target, what):
    m = bm.BarModel()
    m.update(inp(P), 0)
    v = m.update(shows, 5)
    assert bm.click(v, target) == what and m.takes(what, 5)


@pytest.mark.parametrize("away", ["at rest", "listening", "turned off"])
def test_a_button_that_comes_back_is_new(away):
    m = bm.BarModel()
    stuck = mic_stuck(True)
    m.update(inp(stuck=stuck), 0)
    if away == "turned off":
        m.set_show(bm.SHOW_OFF)
    assert m.update(inp(R if away == "listening" else I, stuck=stuck), 60).action == ""
    m.set_show(bm.SHOW_ALWAYS)
    m.hover = True
    assert m.update(inp(stuck=stuck), 61).action == "Restart Sayso"
    assert not m.takes(bm.CLICK_FIX, 61.25) and m.takes(bm.CLICK_FIX, 61.5)


def test_use_original_of_the_next_dictation_is_a_new_button():
    """The bar can miss a dictation that is over quickly. The button then has another text."""
    m = bm.BarModel()
    m.update(inp(), 0)
    m.update(inp(outcome=out(words=9, original=True)), 1)
    v = m.update(inp(outcome=out(words=2, original=True)), 3)
    assert (v.meta, v.action) == ("2 words", "Use Original")
    assert not m.takes(bm.CLICK_USE_ORIGINAL, 3.25) and m.takes(bm.CLICK_USE_ORIGINAL, 3.5)


def test_a_button_that_stays_is_not_new_again():
    """A press that was refused shows the same message once more. And the name of the app can come a
    moment after Pasted."""
    from dataclasses import replace

    m = bm.BarModel()
    m.update(inp(stuck=mic_stuck(True)), 0)
    refused = out("error", False, code="mic_stuck")
    assert m.update(inp(stuck=mic_stuck(True), outcome=refused), 5).action == "Restart Sayso"
    assert m.takes(bm.CLICK_FIX, 5)
    m, _ = naming({11: "Mail"})
    done = out(words=9, original=True, asking=True)
    assert m.update(inp(outcome=done), 1).label == "Pasted"
    v = m.update(inp(outcome=replace(done, app=11, asking=False)), 1.375)
    assert (v.label, v.action) == ("Pasted in Mail", "Use Original")
    assert m.takes(bm.CLICK_USE_ORIGINAL, 1.5)


# ---- results and the pointer ---------------------------------------------------------------------

def test_the_pointer_over_the_bar_keeps_a_result_on_screen():
    m = bm.BarModel()
    done = out(words=3)
    dictate(m, outcome=done)
    m.hover = True
    assert m.update(inp(outcome=done), 60).state == bm.PASTED
    m.hover = False
    assert m.update(inp(outcome=done), 61).state == bm.RESTING


def test_a_dictation_too_quick_to_see_recording_still_reports_its_result():
    m = bm.BarModel()
    m.update(inp(), 0)
    m.update(inp(P), 0.1)
    assert m.update(inp(outcome=out(words=2)), 0.3).meta == "2 words"


def test_a_dictation_the_bar_never_saw_at_all_still_reports_its_result():
    """The bar looks in 5 times a second at rest: a short dictation can start and end between
    two looks. Its record is still news."""
    m = bm.BarModel()
    m.update(inp(), 0)
    v = m.update(inp(outcome=out(words=4)), 0.2)
    assert v.state == bm.PASTED and v.meta == "4 words"


def test_what_happened_before_the_bar_existed_is_not_shown():
    m = bm.BarModel()
    assert m.update(inp(outcome=out(words=4)), 0).state == bm.RESTING


def test_pasted_comes_from_this_dictations_record_never_from_an_earlier_text():
    """Low confidence and filler-only dictations paste nothing. The app still remembers the
    previous dictation's text for Paste Last Transcript; the bar must not call that Pasted."""
    m = bm.BarModel()
    m.update(inp(), 0)
    assert dictate(m, outcome=out(words=5), start=1).meta == "5 words"
    v = dictate(m, outcome=out("low_confidence", False), start=10)
    assert v.state == bm.NOTHING_PASTED and v.label == "Nothing pasted" and v.meta == ""
    assert v.lamp == bm.LAMP_NO_SPEECH
    v = dictate(m, outcome=out("ok", False), start=20)   # fillers only: nothing_to_paste
    assert v.state == bm.NOTHING_PASTED
    # The same text dictated twice is two dictations, two results.
    assert dictate(m, outcome=out(words=5), start=30).state == bm.PASTED
    assert dictate(m, outcome=out(words=5), start=40).state == bm.PASTED


def test_voiceover_hears_each_change_of_state_once_and_never_while_the_mic_is_open():
    m = bm.BarModel()
    rest = m.update(inp(), 0)
    listening = m.update(inp(R), 1)
    # Spoken now, VoiceOver would go into the recording and could be pasted.
    assert bm.announcement(rest, listening) == ""
    hands_free = m.update(inp(R, hands_free=True), 1.5)
    assert bm.announcement(listening, hands_free) == ""
    assert bm.announcement(listening, m.update(inp(R), 2)) == ""   # the timer ticking: quiet
    transcribing = m.update(inp(P), 3)
    assert bm.announcement(listening, transcribing) == "Transcribing…"
    pasted = m.update(inp(outcome=out(words=3)), 4)
    assert bm.announcement(transcribing, pasted) == "Pasted, 3 words"
    back = m.update(inp(outcome=m._input.outcome), 9)
    assert bm.announcement(pasted, back) == ""                     # back to rest: nothing to say
    views = {v.state: v for v in bm.sample_views()}
    assert bm.announcement(rest, views[bm.NO_SPEECH]) == "No speech detected. Nothing pasted."
    assert bm.announcement(rest, views[bm.ATTENTION]) == "No microphone found"
    assert bm.announcement(rest, views[bm.COPIED]) == bm.LABEL_COPIED


def test_the_buttons_are_voiceover_actions():
    views = {v.state: v for v in bm.sample_views()}
    # Action names are verbs, as button titles are.
    assert bm.accessible_actions(views[bm.RESTING]) == [("Start Hands-free Mode", bm.CLICK_START)]
    assert bm.accessible_actions(views[bm.HANDS_FREE]) == [("Cancel", bm.CLICK_CANCEL),
                                                           ("Done", bm.CLICK_FINISH)]
    # The cancel button only shows on hover; VoiceOver has it whenever something is recording.
    plain = bm.BarView(bm.LISTENING, "capsule", wave=True)
    assert bm.accessible_actions(plain) == [("Cancel", bm.CLICK_CANCEL)]
    assert bm.accessible_actions(views[bm.ATTENTION]) == [("Fix…", bm.CLICK_FIX)]
    assert bm.accessible_actions(views[bm.PASTED]) == [("Use Original", bm.CLICK_USE_ORIGINAL)]
    assert bm.accessible_actions(views[bm.TRANSCRIBING]) == []


def test_one_word_is_singular():
    assert bm.words_meta(1) == "1 word" and bm.words_meta(0) == "0 words"


# ---- the setting and Hide for 1 Hour -----------------------------------------------------------

def test_only_while_dictating_hides_the_resting_bar_but_not_the_dictation():
    m = bm.BarModel(bm.SHOW_WHILE_DICTATING)
    assert m.update(inp(), 0).state == bm.HIDDEN
    assert m.update(inp(R), 1).state == bm.LISTENING
    done = out(words=3)
    v = m.update(inp(outcome=done), 2)
    assert v.state == bm.PASTED
    assert m.update(inp(outcome=done), 3).state == bm.HIDDEN


def test_off_shows_nothing_ever():
    m = bm.BarModel(bm.SHOW_OFF)
    assert not dictate(m, outcome=out(words=2)).visible
    assert not m.update(inp(error=Problem()), 9).visible
    assert not m.update(inp(R), 10).visible


def test_hide_for_an_hour_hides_the_resting_bar_and_still_shows_dictation():
    wall = [1_000_000.0]
    m = bm.BarModel(wall=lambda: wall[0])
    m.update(inp(), 0)
    m.hide_for_an_hour(0)
    assert m.state == bm.HIDDEN
    wall[0] += 100
    assert m.update(inp(), 100).state == bm.HIDDEN
    assert m.update(inp(R), 200).state == bm.LISTENING
    assert m.update(inp(), 201).state == bm.HIDDEN   # cancelled: back to hidden, not resting
    wall[0] += bm.HIDE_FOR_S - 100
    assert m.update(inp(), 202).state == bm.RESTING


def test_sayso_asks_which_app_got_the_text_only_while_the_bar_can_show_it():
    """Off shows nothing, so nothing is asked. Only While Dictating and Hide for 1 Hour hide the
    resting bar alone: a dictation still shows where its text went."""
    c = make_controller()[0]
    assert c.engine.bar_shows() is True
    for show in (bm.SHOW_WHILE_DICTATING, bm.SHOW_OFF, bm.SHOW_ALWAYS):
        c.handle(mm.ACT_BAR + show)
        m, _ = naming({11: "Mail"}, show=show)
        shown = dictate(m, outcome=out(words=9, app=11)).label == "Pasted in Mail"
        assert c.engine.bar_shows() is shown is (show != bm.SHOW_OFF)
    m, _ = naming({11: "Mail"})
    m.hide_for_an_hour(0)
    assert dictate(m, outcome=out(words=9, app=11)).label == "Pasted in Mail"


def test_hide_for_an_hour_counts_the_time_the_mac_slept():
    """The monotonic clock stops while the Mac sleeps; the hour is an hour on the wall clock."""
    wall = [5_000.0]
    m = bm.BarModel(wall=lambda: wall[0])
    m.update(inp(), 10.0)
    m.hide_for_an_hour(10.0)
    wall[0] += 8 * 3600   # a night with the lid closed, while the monotonic time stood still
    assert m.update(inp(), 10.5).state == bm.RESTING


def test_the_bar_is_hidden_until_the_engine_is_ready():
    m = bm.BarModel()
    assert m.update(inp(ready=False), 0).state == bm.HIDDEN
    assert m.update(inp(), 1).state == bm.RESTING
    assert m.update(inp(ready=False), 2).state == bm.HIDDEN


def test_a_change_of_setting_applies_on_the_next_tick():
    m = bm.BarModel()
    m.update(inp(), 0)
    m.set_show(bm.SHOW_WHILE_DICTATING)
    assert m.update(inp(), 1).state == bm.HIDDEN
    m.set_show("nonsense")
    assert m.show == bm.SHOW_WHILE_DICTATING


def test_the_bars_own_timer_runs_only_while_something_is_happening():
    m = bm.BarModel()
    m.update(inp(), 0)
    assert m.tick_interval() is None                 # at rest: no timer at all
    m.update(inp(R), 1)
    assert m.tick_interval() == bm.FAST_TICK_S
    m.update(inp(P), 2)
    assert m.tick_interval() == bm.FAST_TICK_S
    m.update(inp(outcome=out(words=2)), 3)
    assert m.tick_interval() == bm.SLOW_TICK_S       # a result waiting to go
    m.update(inp(outcome=m._input.outcome), 3 + bm.PASTED_HOLD_S + 0.01)
    assert m.tick_interval() is None
    hidden = bm.BarModel(bm.SHOW_WHILE_DICTATING)
    hidden.update(inp(), 0)
    assert hidden.tick_interval() is None


def test_reduce_motion_never_asks_for_30_ticks_a_second():
    m = bm.BarModel()
    for session in (R, P):
        m.update(inp(session), 1)
        assert m.tick_interval(reduce_motion=True) == bm.SLOW_TICK_S


def test_every_word_on_the_bar_follows_the_wording_standard():
    words = [bm.LINE_TRANSCRIBING, bm.LABEL_PASTED, bm.LABEL_PASTED_IN, bm.LABEL_NO_SPEECH,
             bm.META_NOTHING_PASTED,
             bm.LABEL_NOTHING_PASTED, bm.LABEL_COPIED, bm.LABEL_INTERRUPTED,
             bm.ACTION_DONE_TITLE, bm.ACTION_FIX_TITLE,
             bm.ACTION_CANCEL_TITLE,
             bm.ACTION_USE_ORIGINAL_TITLE, bm.HIDE_FOR_AN_HOUR, bm.HOVER_META,
             *bm.SHOW_TITLES.values(), *bm.LABELS_NOTHING_TO_USE.values()]
    for w in words:
        assert "..." not in w and chr(0x2014) not in w and chr(0x2013) not in w
        assert "pill" not in w.lower() and "hud" not in w.lower()
    for label in bm.LABELS_NOTHING_TO_USE.values():   # a label, like Nothing pasted: no stop
        assert label[0].isupper() and not label.endswith(".") and len(label) <= 30
    assert bm.LINE_TRANSCRIBING.endswith("…") and bm.ACTION_FIX_TITLE.endswith("…")
    # The bar says Transcribing… with the menu's own word, not a copy of it.
    from sayso.app import state

    assert bm.LINE_TRANSCRIBING is state.LINE_TRANSCRIBING
    assert bm.SHOW_TITLES == {"always": "Always", "while_dictating": "Only While Dictating",
                              "off": "Off"}


def test_the_sample_views_cover_every_drawn_state():
    states = {v.state for v in bm.sample_views()}
    assert states == set(bm.STATES) - {bm.HIDDEN}
    assert all(v.visible for v in bm.sample_views())
    pasted = [v.label for v in bm.sample_views() if v.state == bm.PASTED]
    assert pasted == ["Pasted", "Pasted in Notes"]
    problems = [v.action for v in bm.sample_views() if v.state == bm.ATTENTION]
    assert problems == ["Restart Sayso", "Fix…"]


# ---- layout and placement ----------------------------------------------------------------------

def measure(text, kind):
    return 7.0 * len(text)


def test_the_sliver_and_the_capsule_have_the_design_sizes():
    sliver = bm.layout(bm.BarView(bm.RESTING, "sliver"), measure)
    assert (sliver.width, sliver.height) == (bm.SLIVER_W, bm.SLIVER_H + bm.SLIVER_PAD_TOP)
    assert bm.layout(bm.BarView(), measure).width == 0
    lay = bm.layout(bm.BarView(bm.LISTENING, "capsule", meta="0:07", lamp="#F97316",
                               wave=True), measure)
    assert lay.height == 44
    kinds = [(p.kind, p.x, p.width) for p in lay.pieces]
    assert kinds[0] == ("lamp", 14, 10)
    assert kinds[1] == ("wave", 34, bm.WAVE_W)
    assert kinds[2] == ("meta", 34 + bm.WAVE_W + 10, 28)
    # The design's gap after the last item, then the end spacer and the padding: 24 pt.
    assert lay.width == kinds[2][1] + 28 + bm.GAP + bm.END_SPACER + bm.PAD_R
    assert bm.GAP + bm.END_SPACER + bm.PAD_R == 24


def test_the_cancel_button_takes_the_left_padding_down_to_8():
    lay = bm.layout(bm.BarView(bm.HANDS_FREE, "capsule", meta="1:42", action="Done",
                               action_do=bm.DO_DONE, cancel=True, lamp="#F97316", wave=True),
                    measure)
    assert [p.kind for p in lay.pieces] == ["cancel", "lamp", "wave", "meta", "action"]
    assert lay.pieces[0].x == 8 and lay.pieces[0].width == 28
    assert lay.pieces[-1].width == 28 + 2 * bm.ACTION_PAD


def test_clicks_land_on_the_right_button():
    lay = bm.layout(bm.BarView(bm.HANDS_FREE, "capsule", meta="1:42", action="Done",
                               cancel=True, lamp="#F97316", wave=True), measure)
    cancel, action = lay.pieces[0], lay.pieces[-1]
    assert bm.hit(lay, cancel.x + 14, 22) == "cancel"
    assert bm.hit(lay, action.x + 5, 22) == "action"
    assert bm.hit(lay, action.x + 5, 2) == ""          # above the button, on the bar
    assert bm.hit(lay, lay.pieces[2].x + 3, 22) == ""   # the bars are not a button


def test_each_click_asks_for_one_thing():
    views = {v.state: v for v in bm.sample_views()}
    hands_free = views[bm.HANDS_FREE]
    assert bm.click(hands_free, "cancel") == bm.CLICK_CANCEL
    assert bm.click(hands_free, "action") == bm.CLICK_FINISH
    assert bm.click(hands_free, "") == bm.CLICK_NONE        # a click on the bars does nothing
    assert bm.click(views[bm.ATTENTION], "action") == bm.CLICK_FIX
    assert bm.click(views[bm.RESTING], "") == bm.CLICK_START
    assert bm.click(views[bm.PASTED], "action") == bm.CLICK_USE_ORIGINAL
    plain_pasted = bm.BarView(bm.PASTED, "capsule", label="Pasted")   # no original to use
    assert bm.click(plain_pasted, "action") == bm.CLICK_NONE
    assert bm.click(views[bm.TRANSCRIBING], "") == bm.CLICK_NONE
    listening = bm.BarView(bm.LISTENING, "capsule", wave=True)   # not hovered: no cancel
    assert bm.click(listening, "cancel") == bm.CLICK_NONE


VISIBLE = (0.0, 70.0, 1440.0, 800.0)   # a Dock at the bottom: the visible frame starts at 70


def test_the_bar_sits_at_the_bottom_centre_clear_of_the_dock():
    lay = bm.Layout(200.0, 44.0)
    x, y, w, h = bm.bar_frame(bm.EDGE_CENTRE, VISIBLE, lay)
    assert (x, y, w, h) == (620, 70 + bm.BOTTOM_MARGIN, 200.0, 44.0)


def test_left_and_right_keep_it_at_the_bottom_against_that_side():
    lay = bm.Layout(200.0, 44.0)
    assert bm.bar_frame(bm.EDGE_LEFT, VISIBLE, lay)[:2] == (bm.SIDE_MARGIN, 70 + bm.BOTTOM_MARGIN)
    assert bm.bar_frame(bm.EDGE_RIGHT, VISIBLE, lay)[0] == 1440 - bm.SIDE_MARGIN - 200


def test_the_sliver_and_the_capsule_share_their_bottom_line_and_anchor():
    sliver = bm.layout(bm.BarView(bm.RESTING, "sliver"), measure)
    hint = bm.Layout(240.0, 44.0)
    for edge in bm.EDGES:
        sx, sy, sw, sh = bm.bar_frame(edge, VISIBLE, sliver)
        cx, cy, cw, ch = bm.bar_frame(edge, VISIBLE, hint)
        # Everything the pointer can be over at rest is inside the hover capsule.
        assert cx <= sx and sx + sw <= cx + cw and cy <= sy and sy + sh <= cy + ch


def test_a_dropped_bar_snaps_by_thirds_of_the_screen():
    assert bm.snap_edge(100, VISIBLE) == bm.EDGE_LEFT
    assert bm.snap_edge(720, VISIBLE) == bm.EDGE_CENTRE
    assert bm.snap_edge(1400, VISIBLE) == bm.EDGE_RIGHT
    assert bm.snap_edge(-3000, (-3840.0, 0.0, 1920.0, 1080.0)) == bm.EDGE_CENTRE


def test_the_screen_is_the_one_the_pointer_is_on():
    screens = [(0.0, 0.0, 1440.0, 900.0), (-1920.0, 0.0, 1920.0, 1080.0),
               (1440.0, 200.0, 1280.0, 800.0)]
    assert bm.screen_for_point((10, 10), screens) == 0
    assert bm.screen_for_point((-5, 500), screens) == 1
    assert bm.screen_for_point((2000, 900), screens) == 2
    assert bm.screen_for_point((1440, 500), screens) == 2   # a shared x edge: the right screen's


def test_the_top_row_of_a_screen_is_on_that_screen():
    """In a screen's menu bar the pointer reads exactly the frame's top."""
    screens = [(0.0, 0.0, 1440.0, 900.0), (1440.0, 200.0, 1280.0, 800.0)]
    assert bm.screen_for_point((2000, 1000), screens) == 1   # top row of the second screen
    assert bm.screen_for_point((700, 900), screens) == 0     # top row of the main screen


def test_a_pointer_off_every_screen_picks_the_nearest_one():
    screens = [(0.0, 0.0, 1440.0, 900.0), (1440.0, 200.0, 1280.0, 800.0)]
    assert bm.screen_for_point((99999, 500), screens) == 1
    assert bm.screen_for_point((-50, -50), screens) == 0
    assert bm.screen_for_point((5, 5), []) == 0


def test_mid_dictation_the_bar_keeps_its_screen_unless_that_screen_is_gone():
    main, external = (0.0, 70.0, 1440.0, 830.0), (1440.0, 0.0, 1920.0, 1055.0)
    assert bm.same_screen(external, [main, external]) == 1
    # The same screen with its Dock hidden since: still that screen.
    assert bm.same_screen(external, [main, (1440.0, 0.0, 1920.0, 1080.0)]) == 1
    # Unplugged mid-dictation: the bar has to move.
    assert bm.same_screen(external, [main]) is None
    assert not bm.overlaps((0, 0, 100, 100), (100, 0, 100, 100))   # touching is not sharing


def test_the_timer_reads_minutes_and_seconds():
    assert bm.timer_text(0) == "0:00" and bm.timer_text(7.9) == "0:07"
    assert bm.timer_text(102) == "1:42" and bm.timer_text(725) == "12:05"
    assert bm.timer_text(-1) == "0:00"


# ---- the level meter and the bars --------------------------------------------------------------

def test_the_meter_does_nothing_until_the_bar_is_listening():
    meter = bm.LevelMeter()
    meter.feed(np.full((160, 1), 0.5, dtype=np.float32))
    assert meter.take() == 0.0


def test_the_meter_hands_over_the_loudest_sound_since_the_last_look_then_starts_again():
    meter = bm.LevelMeter()
    meter.active = True
    meter.feed(np.full((160, 1), 0.1, dtype=np.float32))
    meter.feed(np.full((160, 1), 0.4, dtype=np.float32))
    meter.feed(np.full((160, 1), 0.2, dtype=np.float32))
    assert math.isclose(meter.take(), 0.4, rel_tol=1e-5)
    meter.feed(np.array([0.3, -0.3, 0.3, -0.3], dtype=np.float32))   # a flat block works too
    assert math.isclose(meter.take(), 0.3, rel_tol=1e-5)


def test_a_block_that_is_late_does_not_make_the_bars_jump_and_a_silent_microphone_does_end_them():
    meter = bm.LevelMeter()
    meter.active = True
    meter.feed(np.full((160, 1), 0.4, dtype=np.float32))
    seen = [meter.take() for _ in range(6)]
    assert seen == pytest.approx([0.4] * 4 + [0.0] * 2, rel=1e-5)


def test_a_new_recording_starts_without_the_level_of_the_last_one():
    meter = bm.LevelMeter()
    meter.active = True
    meter.feed(np.full((2080, 1), 0.4, dtype=np.float32))
    meter.take()
    meter.reset()
    assert meter.take() == 0.0


def test_the_bars_of_a_new_recording_start_low_whatever_the_last_one_left(resting):
    b = resting.bar
    resting.now.app = inp(session=bm.SESSION_RECORDING)
    b.tick()
    b.meter.feed(np.full((2080, 1), 0.4, dtype=np.float32))    # from a headset, for the next four looks
    b.tick()
    assert b.smoother.level > 0.3
    resting.now.app = inp(session=bm.SESSION_PROCESSING)
    b.tick()
    resting.now.app = inp(session=bm.SESSION_RECORDING)
    b.tick()
    assert b.smoother.level == 0.0


def levels_shown(sound, step):
    """The bar's level at each of its looks, 30 a second, when the sound comes in blocks of `step`."""
    meter, shown, done = bm.LevelMeter(), [], 0
    meter.active = True
    for look in range(1, len(sound) * 30 // 16000):
        end = look * 16000 // 30 // step * step      # what the device has handed over by now
        for start in range(done, end, step):
            meter.feed(sound[start:start + step, None])
        done = max(done, end)
        shown.append(meter.take())
    return np.array(shown)


# What one step of a microphone brings: a MacBook's own, USB, two headsets and an old one (see
# LATENCY_S in recorder.py), and the 15 samples of 48,000 a second that PortAudio takes by itself.
STEPS = (5, 213, 693, 1387, 2080, 4160)


@pytest.mark.parametrize("step", STEPS)
def test_the_bars_follow_the_voice_whatever_a_microphone_brings_at_a_time(step):
    """A sound that grows all the time: each level says which moment of it is shown."""
    seconds = 6
    shown = levels_shown(np.linspace(0, 1, seconds * 16000, dtype=np.float32), step) * seconds
    now = np.arange(1, len(shown) + 1) / 30
    settled = now > 0.6
    late = (now - shown)[settled]
    assert late.min() > -0.001 and late.max() < step / 16000 + 2 / 30
    grows = np.diff(shown[settled])
    assert grows.min() >= 0 and grows.max() < 3 / 30 and (grows > 0).mean() > 0.9


@pytest.mark.parametrize("step", STEPS)
def test_a_steady_sound_gives_steady_bars_at_the_same_height(step):
    sound = np.random.default_rng(7).normal(0, 0.05, 10 * 16000).astype(np.float32)
    smooth = bm.LevelSmoother()
    shown = np.array([smooth.push(level) for level in levels_shown(sound, step)])[30:]
    assert 0.74 < shown.min() and shown.max() < 0.86


def test_one_loud_moment_is_never_missed():
    sound = np.random.default_rng(1).normal(0, 0.01, 16000).astype(np.float32)
    sound[4000:4040] = 0.5
    assert [levels_shown(sound, step).max() for step in STEPS] == pytest.approx([0.5] * 6, rel=1e-3)


def test_the_meter_never_raises_on_the_audio_thread():
    meter = bm.LevelMeter()
    meter.active = True
    meter.feed(None)
    meter.feed(np.zeros((0, 1), dtype=np.float32))
    meter.feed("not audio")
    assert meter.take() == 0.0


def test_the_smoother_maps_decibels_to_zero_to_one():
    s = bm.LevelSmoother()
    assert s.to_unit(0.0) == 0.0
    assert s.to_unit(10 ** (-60 / 20)) == 0.0    # below the floor
    assert s.to_unit(1.0) == 1.0                   # above the ceiling
    mid = s.to_unit(10 ** (((s.floor_db + s.ceil_db) / 2) / 20))
    assert math.isclose(mid, 0.5, abs_tol=1e-6)


def test_the_bars_rise_fast_and_fall_slowly():
    s = bm.LevelSmoother()
    up = s.push(1.0)
    assert up == pytest.approx(s.attack)
    after = s.push(0.0)
    assert up - after == pytest.approx(s.release * up)
    assert up - after < up   # it falls by less than it rose


def test_bar_heights_stay_inside_the_capsule_and_silence_is_flat():
    s = bm.LevelSmoother()
    assert s.heights() == [bm.BAR_MIN_H] * bm.BAR_COUNT
    for _ in range(40):
        s.push(1.0)
    hs = s.heights()
    assert len(hs) == bm.BAR_COUNT and all(bm.BAR_MIN_H <= h <= bm.BAR_MAX_H for h in hs)
    assert max(hs) > 20
    s.reset()
    assert s.level == 0.0 and s.heights() == [bm.BAR_MIN_H] * bm.BAR_COUNT


def test_reduce_motion_stills_the_bars_and_the_dots():
    assert bm.still_heights() == [float(h) for h in bm.BAR_SHAPE]
    assert {bm.dot_alpha(t / 10, i, reduce_motion=True) for t in range(30) for i in range(3)} == {0.8}
    alphas = [bm.dot_alpha(t / 100, 0) for t in range(120)]
    assert min(alphas) == pytest.approx(0.3, abs=0.01) and max(alphas) == pytest.approx(1.0, abs=0.01)
    assert bm.dot_alpha(0.2, 1) == pytest.approx(bm.dot_alpha(0.0, 0))   # 0.2 s apart


class AutofeedStream:
    def __init__(self, callback):
        self.callback = callback

    def start(self):
        self.callback(np.zeros((160, 1), dtype=np.float32), 160, None, None)

    def stop(self):
        pass

    def close(self):
        pass


def test_the_recorder_hands_every_block_to_the_level_tap_and_costs_nothing_without_one():
    streams = []

    def factory(rate, callback):
        streams.append(AutofeedStream(callback))
        return streams[-1]

    rec = Recorder(16000, 10, stream_factory=factory)
    assert rec.level_tap is None
    rec.start()
    seen = []
    rec.level_tap = seen.append
    block = np.full((160, 1), 0.25, dtype=np.float32)
    streams[-1].callback(block, 160, None, None)
    assert seen and seen[-1] is block
    rec.level_tap = None
    streams[-1].callback(block, 160, None, None)
    assert len(seen) == 1
    rec.stop()
    rec.close()


def test_a_level_tap_that_raises_never_reaches_the_audio_stream():
    """A callback that raises ends the fetching of the sound: the recorder keeps the tap's faults."""
    streams = []

    def factory(rate, callback):
        streams.append(AutofeedStream(callback))
        return streams[-1]

    def broken(block):
        raise RuntimeError("boom")

    rec = Recorder(16000, 10, stream_factory=factory)
    rec.start()
    rec.level_tap = broken
    streams[-1].callback(np.full((160, 1), 0.25, dtype=np.float32), 160, None, None)
    audio = rec.stop()
    assert len(audio) > 0   # the block still went into the recording
    rec.close()


# ---- the adapter -------------------------------------------------------------------------------

class FakeRemote:
    def __init__(self, hands_free=False):
        self._hands_free = hands_free
        self.calls = []

    def hands_free(self):
        return self._hands_free

    def start_hands_free(self):
        self.calls.append("start")


class FakeSession:
    def __init__(self, remote=None):
        self.hotkey_remote = remote


class FakeEngine:
    def __init__(self, state="IDLE", session=None):
        self.value, self.session = state, session

    def session_state(self):
        return self.value


class FakeController:
    def __init__(self, engine, state):
        self.engine, self.state = engine, state


def test_the_adapter_reads_the_session_and_shares_it_with_the_app_state():
    state = AppState("Fn or right Option")
    state.ready()
    state.observe_record({"status": "empty"})
    remote = FakeRemote(hands_free=True)
    c = FakeController(FakeEngine("RECORDING", FakeSession(remote)), state)
    got = bm.read_input(c)
    assert got.session == R and got.ready and got.hands_free and got.can_start
    assert got.outcome.status == "empty" and got.outcome.seq == 1
    assert state.snapshot().session_state == R
    assert bm.hotkey_remote(c) is remote


def test_the_adapter_with_nothing_listening_offers_no_click():
    state = AppState("Fn")
    state.ready()
    got = bm.read_input(FakeController(FakeEngine("IDLE", None), state))
    assert not got.can_start and not got.hands_free and got.outcome.seq == 0


def test_hands_free_is_only_ever_true_while_recording():
    state = AppState("Fn")
    state.ready()
    remote = FakeRemote(hands_free=True)
    got = bm.read_input(FakeController(FakeEngine("PROCESSING", FakeSession(remote)), state))
    assert not got.hands_free


def run_records(state, *records):
    for rec in records:
        state.observe_record(rec)
    return state.outcome()


def test_the_app_state_keeps_one_outcome_per_dictation_with_its_own_word_count():
    state = AppState()
    state.ready()
    o = run_records(state, {"status": "ok", "refined": "Kal ki meeting 11 baje", "injected": True})
    assert (o.seq, o.status, o.injected, o.words, o.code) == (1, "ok", True, 5, "")
    o = run_records(state, {"status": "low_confidence", "refined": "kuch", "injected": False})
    assert (o.seq, o.status, o.injected, o.words) == (2, "low_confidence", False, 0)
    o = run_records(state, {"status": "ok", "refined": "", "injected": False,
                            "inject_skipped": "nothing_to_paste"})
    assert (o.seq, o.status, o.injected, o.words) == (3, "ok", False, 0)
    assert state.snapshot().last_text == "Kal ki meeting 11 baje"   # still there for Paste Last
    o = run_records(state, {"status": "busy", "code": "busy"})        # a dropped press
    assert o.seq == 3


def test_low_confidence_and_filler_only_dictations_never_show_pasted_through_the_adapter():
    """The whole path: real AppState records, the adapter, the model."""
    state = AppState("Fn")
    state.ready()
    engine = FakeEngine("IDLE", FakeSession(FakeRemote()))
    c = FakeController(engine, state)
    m = bm.BarModel()

    def run(record, t):
        engine.value = "RECORDING"
        m.update(bm.read_input(c), t)
        engine.value = "PROCESSING"
        m.update(bm.read_input(c), t + 1)
        state.observe_record(record)   # recorded before the session goes back to IDLE
        engine.value = "IDLE"
        return m.update(bm.read_input(c), t + 2)

    m.update(bm.read_input(c), 0)
    v = run({"status": "ok", "refined": "Kal ki meeting 11 baje", "injected": True}, 1)
    assert v.state == bm.PASTED and v.meta == "5 words"
    v = run({"status": "low_confidence", "refined": "kal", "injected": False}, 10)
    assert v.state == bm.NOTHING_PASTED
    v = run({"status": "ok", "refined": "", "injected": False,
             "inject_skipped": "nothing_to_paste"}, 20)
    assert v.state == bm.NOTHING_PASTED
    v = run({"status": "ok", "refined": "Kal ki meeting 11 baje", "injected": True}, 30)
    assert v.state == bm.PASTED   # the same text again is a new dictation
    v = run({"status": "empty"}, 40)
    assert v.state == bm.NO_SPEECH


def test_copied_is_matched_by_its_code_through_the_real_app_state():
    state = AppState("Fn")
    state.ready()
    engine = FakeEngine("PROCESSING", FakeSession(FakeRemote()))
    c = FakeController(engine, state)
    m = bm.BarModel()
    m.update(bm.read_input(c), 0)
    state.observe_record({"status": "ok", "refined": "Kal ki meeting", "injected": True,
                          "code": "copied_no_field"})
    engine.value = "IDLE"
    v = m.update(bm.read_input(c), 1)
    assert v.state == bm.COPIED and v.label == bm.LABEL_COPIED


def test_a_remote_that_breaks_never_breaks_the_bar():
    class Broken(FakeRemote):
        def hands_free(self):
            raise RuntimeError("boom")

    state = AppState()
    state.ready()
    got = bm.read_input(FakeController(FakeEngine("RECORDING", FakeSession(Broken())), state))
    assert got.session == R and not got.hands_free


# ---- the hotkey remote -------------------------------------------------------------------------

class SessionSpy:
    def __init__(self):
        self.state = "IDLE"
        self.calls = []
        self.on_idle = None
        self.cfg = Config()

    def start_recording(self, quiet_if=None, defer_cue=False, **kw):
        self.calls.append("start")
        self.abort_if = kw.get("abort_if")
        self.state = "RECORDING"

    def start_cue(self, quiet_if=None):
        pass

    def stop_recording(self, post_release_ms=None, should_abort=None):
        self.calls.append(("stop", post_release_ms))
        self.state = "PROCESSING"

    def cancel(self):
        self.calls.append("cancel")
        self.state = "IDLE"

    def discard(self):
        self.calls.append("discard")
        self.state = "IDLE"


class Inline:
    def __init__(self, session):
        self.session, self.jobs = session, []

    def submit(self, fn):
        self.jobs.append(fn)
        fn()

    def cancel(self):
        self.submit(self.session.cancel)

    def start_recording(self, **kw):
        self.submit(lambda: self.session.start_recording(**kw))

    def stop_recording(self, post_release_ms=None, should_abort=None):
        self.submit(lambda: self.session.stop_recording(post_release_ms, should_abort))


class Listener:
    def __init__(self, on_press=None, on_release=None):
        self.on_press, self.on_release = on_press, on_release


def auto_remote():
    session = SessionSpy()
    dispatcher = Inline(session)
    binding = hotkey.auto_binding("<ctrl>+<space>", session, dispatcher, Config(),
                                  clock=lambda: 100.0, listener_factory=Listener,
                                  tick_seconds=None)
    return hotkey.HotkeyRemote("auto", session, dispatcher, binding), session, binding


def test_a_click_starts_hands_free_mode_through_the_gesture_machine():
    remote, session, binding = auto_remote()
    remote.start_hands_free()
    assert session.calls == ["start"] and remote.hands_free()
    # The chord's next tap stops it, as after a tap on the chord itself.
    binding.machine.press(100_000.0 + 10_000)
    assert binding.machine.state == "IDLE"


def test_a_click_while_recording_or_transcribing_starts_nothing():
    remote, session, _ = auto_remote()
    session.state = "PROCESSING"
    remote.start_hands_free()
    session.state = "RECORDING"
    remote.start_hands_free()
    assert session.calls == []


def test_done_stops_now_and_resets_the_machine():
    remote, session, binding = auto_remote()
    remote.start_hands_free()
    remote.finish()
    assert session.calls == ["start", ("stop", 0)] and binding.machine.state == "IDLE"
    remote.finish()   # nothing recording: nothing to stop
    assert session.calls == ["start", ("stop", 0)]


def test_the_cancel_button_is_esc():
    remote, session, binding = auto_remote()
    remote.start_hands_free()
    before = binding._cancels.generation()
    remote.cancel()
    assert session.calls == ["start", "cancel"] and binding.machine.state == "IDLE"
    assert binding._cancels.generation() == before + 1   # seen at once, as an Esc key is


@pytest.mark.parametrize("mode", ["toggle", "hold"])
def test_toggle_and_hold_start_finish_and_cancel_from_the_bar(mode):
    session = SessionSpy()
    remote = hotkey.HotkeyRemote(mode, session, Inline(session))
    assert not remote.hands_free()
    remote.start_hands_free()
    assert session.calls == ["start"] and remote.hands_free()
    remote.finish()
    assert session.calls == ["start", ("stop", None)] and not remote.hands_free()
    session.state = "IDLE"
    remote.start_hands_free()
    remote.cancel()
    assert session.calls[-1] == "cancel" and not remote.hands_free()


def hold_setup():
    """Hold mode as `run_hotkey_loop` builds it: the real listener, tracker and Esc counter."""
    session = SessionSpy()
    dispatcher = Inline(session)
    listener = hotkey.build_listener("<ctrl>+<space>", "hold", dispatcher)
    remote = hotkey.HotkeyRemote("hold", session, dispatcher, cancels=listener.cancels,
                                 tracker=listener.hold_tracker)
    session.hotkey_remote = remote

    class Engine:
        def __init__(self):
            self.session = session

        def session_state(self):
            return session.state

    state = AppState("Fn")
    state.ready()
    return listener, remote, session, FakeController(Engine(), state)


def hold_chord(listener, session):
    from pynput.keyboard import Key

    listener.on_press(Key.ctrl)
    listener.on_press(Key.space)
    return lambda: listener.on_release(Key.space)


def test_a_held_recording_in_hold_mode_is_not_hands_free():
    listener, remote, session, c = hold_setup()
    release = hold_chord(listener, session)
    assert session.state == "RECORDING" and not bm.read_input(c).hands_free
    release()


@pytest.mark.parametrize("ending", ["shortcut", "esc", "silent mic"])
def test_after_a_bar_recording_however_it_ended_the_next_hold_is_push_to_talk(ending):
    """The bar's hands-free flag belongs to the recording the bar started. Through the adapter,
    as the bar reads it."""
    from pynput.keyboard import Key

    listener, remote, session, c = hold_setup()
    remote.start_hands_free()
    assert bm.read_input(c).hands_free
    if ending == "shortcut":
        hold_chord(listener, session)()       # press and release the shortcut: it stops
        assert session.calls[-1][0] == "stop"   # with whatever post-release buffer is set
    elif ending == "esc":
        listener.on_press(Key.esc)
        assert session.calls[-1] == "cancel"
    else:
        session.state = "IDLE"                # the session ended it on its own
    session.state = "IDLE"
    assert not bm.read_input(c).hands_free
    release = hold_chord(listener, session)   # the next dictation: held
    assert session.state == "RECORDING"
    got = bm.read_input(c)
    assert got.session == R and not got.hands_free
    release()


def test_the_cancel_button_in_hold_mode_bumps_the_esc_counter_at_once():
    """A stop waiting out the post-release buffer watches that counter: the cancel button has to
    end the buffer exactly as the Esc key does."""
    listener, remote, session, _ = hold_setup()
    before = listener.cancels.generation()
    remote.cancel()
    assert listener.cancels.generation() == before + 1


def test_build_listener_hands_the_bar_its_hold_tracker_and_esc_counter():
    listener, *_ = hold_setup()
    assert isinstance(listener.cancels, hotkey.CancelWatch)
    assert isinstance(listener.hold_tracker, hotkey.HoldTracker)


def test_the_hotkey_loop_hangs_the_remote_on_the_session_while_it_listens(monkeypatch):
    session = SessionSpy()
    seen = {}

    def fake_listen(listener):
        seen["remote"] = session.hotkey_remote

    monkeypatch.setattr(hotkey, "build_listener", lambda *a, **k: Listener())
    monkeypatch.setattr(hotkey, "_listen", fake_listen)
    hotkey.run_hotkey_loop("<ctrl>+<space>", "toggle", session)
    assert isinstance(seen["remote"], hotkey.HotkeyRemote) and seen["remote"].mode == "toggle"
    assert session.hotkey_remote is None


@pytest.mark.parametrize("mode", ["auto", "toggle", "hold"])
def test_a_bar_start_carries_an_esc_check_taken_at_the_click(mode):
    """As a key press snapshots its Esc check at the press: an Esc before the click does not
    count, the cancel button (or Esc) after it does."""
    if mode == "auto":
        remote, session, binding = auto_remote()
        cancels = binding._cancels
    else:
        session = SessionSpy()
        cancels = hotkey.CancelWatch()
        remote = hotkey.HotkeyRemote(mode, session, Inline(session), cancels=cancels)
    cancels.request()            # an Esc from an earlier dictation
    remote.start_hands_free()
    abort = session.abort_if
    assert callable(abort) and abort() is False
    remote.cancel()
    assert abort() is True


class SlowFirstBlock(SessionSpy):
    """A session whose microphone takes its time to deliver the first block (a Bluetooth
    headset waking up), shaped like the real one: the session is RECORDING from the start of
    the call, start_recording waits up to 3 s unless its Esc check says stop, and only then
    plays the start cue. A give-up leaves the outcome to the queued cancel, which writes the
    same "cancelled" record as Esc."""

    def __init__(self):
        super().__init__()
        self.gave_up_after = None
        self.records = []

    def start_recording(self, quiet_if=None, defer_cue=False, abort_if=None, **kw):
        self.state = "RECORDING"   # claimed before the slow part, as the real session does
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3.0:
            if abort_if is not None and abort_if():
                self.gave_up_after = time.monotonic() - t0
                return              # no cue: the queued cancel owns the outcome
            time.sleep(0.005)
        self.calls.append("cue")

    def cancel(self):
        if self.state == "RECORDING":   # the real cancel is a no-op unless recording
            super().cancel()
            self.records.append({"status": "cancelled"})


def slow_remote(mode, session, dispatcher):
    if mode == "auto":
        binding = hotkey.auto_binding("<ctrl>+<space>", session, dispatcher, Config(),
                                      clock=lambda: 100.0, listener_factory=Listener,
                                      tick_seconds=None)
        return hotkey.HotkeyRemote("auto", session, dispatcher, binding), binding
    return hotkey.HotkeyRemote(mode, session, dispatcher, cancels=hotkey.CancelWatch()), None


def wait_for(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


@pytest.mark.parametrize("mode", ["auto", "toggle", "hold"])
def test_the_cancel_button_ends_a_slow_first_block_at_once_in_every_mode(mode):
    """The real dispatcher thread: the bar's start waits for the microphone on the worker, and
    the cancel queued behind it would arrive only after up to 3 s. The Esc check carried by the
    start lets the cancel button end that wait at once, exactly as Esc does."""
    from sayso.dispatch import SessionDispatcher

    session = SlowFirstBlock()
    dispatcher = SessionDispatcher(session)
    remote, binding = slow_remote(mode, session, dispatcher)
    try:
        remote.start_hands_free()
        time.sleep(0.05)              # the worker is now waiting for the first block
        clicked = time.monotonic()
        remote.cancel()
        assert wait_for(lambda: session.gave_up_after is not None, timeout=1.0)
        assert time.monotonic() - clicked < 1.0
        # No start cue; the same "cancelled" record an Esc writes; back to IDLE.
        assert wait_for(lambda: session.records == [{"status": "cancelled"}])
        assert "cue" not in session.calls and session.state == "IDLE"
        if binding is not None:
            assert wait_for(lambda: binding.machine.state == "IDLE")
    finally:
        if binding is not None:
            binding.close()
        dispatcher.close()


@pytest.mark.parametrize("mode", ["auto", "toggle", "hold"])
def test_a_bar_started_recording_is_hands_free_from_the_click_not_the_first_block(mode):
    """While a waking microphone takes up to 3 s, the bar already shows Done and the cancel
    button: that wait is when the cancel button matters most."""
    from sayso.dispatch import SessionDispatcher

    session = SlowFirstBlock()
    dispatcher = SessionDispatcher(session)
    remote, binding = slow_remote(mode, session, dispatcher)
    session.hotkey_remote = remote

    class Engine:
        def __init__(self):
            self.session = session

        def session_state(self):
            return session.state

    state = AppState("Fn")
    state.ready()
    c = FakeController(Engine(), state)
    m = bm.BarModel()
    try:
        m.update(bm.read_input(c), 0)
        remote.start_hands_free()
        assert wait_for(lambda: session.state == "RECORDING")
        time.sleep(0.05)              # inside the wait for the first block
        assert session.gave_up_after is None and "cue" not in session.calls
        got = bm.read_input(c)
        assert got.session == R and got.hands_free
        v = m.update(got, 1)
        assert v.state == bm.HANDS_FREE and v.cancel and v.action == "Done"
    finally:
        remote.cancel()
        assert wait_for(lambda: session.state == "IDLE")
        if binding is not None:
            binding.close()
        dispatcher.close()


def test_the_cancel_button_ends_a_push_to_talk_tail_as_esc_does():
    """Auto mode, a held dictation just released: the stop sleeps out the post-release buffer
    on the worker. The cancel button bumps the same Esc counter the buffer watches."""
    from test_hotkey import BufferingSessionSpy, FakeClock, auto_cfg, chord_down, chord_up

    from sayso.dispatch import SessionDispatcher

    session = BufferingSessionSpy()
    dispatcher = SessionDispatcher(session)
    clock = FakeClock()
    binding = hotkey.auto_binding("<ctrl>+<space>", session, dispatcher,
                                  auto_cfg(post_release_ms=3000), clock=clock,
                                  listener_factory=Listener, tick_seconds=None)
    remote = hotkey.HotkeyRemote("auto", session, dispatcher, binding)
    try:
        chord_down(binding, clock, 0)
        chord_up(binding, clock, 400)          # past the threshold: push to talk
        assert wait_for(lambda: session.calls == ["start"])
        clock.at_ms(460)
        binding.tick()                         # the grace is over: the buffered stop begins
        assert wait_for(lambda: "stop-begin" in session.calls)
        abort = session.aborters[-1]
        assert abort() is False
        remote.cancel()
        assert abort() is True                 # the buffer gives up now, not after 3 s
    finally:
        binding.close()
        dispatcher.close()


def test_build_listener_hands_the_bar_the_toggle_esc_counter():
    listener = hotkey.build_listener("<ctrl>+<space>", "toggle", Inline(SessionSpy()))
    assert isinstance(listener.cancels, hotkey.CancelWatch)


def test_the_bar_says_that_sayso_stopped_also_when_a_result_comes_with_it():
    state, session = AppState("Fn"), ["IDLE"]
    engine = SimpleNamespace(session_state=lambda: session[0], session=None)
    app, model = SimpleNamespace(engine=engine, state=state), bm.BarModel()
    state.ready()
    for i, session[0] in enumerate(("IDLE", "RECORDING", "PROCESSING")):
        model.update(bm.read_input(app), i / 5)
    state.observe_record({"status": "ok", "refined": "Kal milte hain.", "injected": True})
    state.fail("boom", engine_stopped=True)
    session[0] = "IDLE"
    assert model.update(bm.read_input(app), 0.6).label == "Something went wrong"


def test_the_bar_matches_copied_by_the_status_module_s_own_code():
    from sayso import status

    assert bm.CODE_COPIED_NO_FIELD is status.COPIED_NO_FIELD
    state = AppState("Fn")
    state.ready()
    state.observe_record({"status": "ok", "refined": "Kal ki meeting", "injected": True,
                          "code": status.COPIED_NO_FIELD})
    assert state.outcome().code == status.COPIED_NO_FIELD


def test_the_hotkey_loop_gives_the_hold_remote_the_listeners_esc_counter(monkeypatch):
    session = SessionSpy()
    seen = {}

    def fake_listen(listener):
        seen["remote"], seen["listener"] = session.hotkey_remote, listener

    monkeypatch.setattr(hotkey, "_listen", fake_listen)
    hotkey.run_hotkey_loop("<ctrl>+<space>", "hold", session)
    assert seen["remote"].cancels is seen["listener"].cancels


# ---- the setting: config, menu, controller -----------------------------------------------------

def test_the_setting_defaults_to_always_in_the_centre_and_shared():
    cfg = Config()
    assert cfg.recording_bar.show == "always" and cfg.recording_bar.position == "centre"
    assert cfg.recording_bar.hide_from_screen_sharing is False
    assert set(bm.SHOW_CHOICES) == set(config.CHOICE_KEYS[("recording_bar", "show")])
    assert set(bm.EDGES) == set(config.CHOICE_KEYS[("recording_bar", "position")])


def test_the_setting_round_trips_through_config_toml(tmp_path):
    from sayso.app.settings import set_config_value

    path = tmp_path / "config.toml"
    path.write_text("# mine\n[history]\nhistory_days = 90\n", encoding="utf-8")
    set_config_value(path, "recording_bar", "show", "while_dictating")
    set_config_value(path, "recording_bar", "position", "right")
    set_config_value(path, "recording_bar", "hide_from_screen_sharing", True)
    cfg = config.load_config(path)
    assert cfg.recording_bar.show == "while_dictating" and cfg.recording_bar.position == "right"
    assert cfg.recording_bar.hide_from_screen_sharing is True
    assert cfg.history.history_days == 90 and path.read_text().startswith("# mine\n")


@pytest.mark.parametrize("key,value", [("show", "sometimes"), ("position", "top"),
                                       ("position", "bottom")])
def test_a_bad_value_is_refused_by_name(tmp_path, key, value):
    path = tmp_path / "config.toml"
    path.write_text(f'[recording_bar]\n{key} = "{value}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match=f"recording_bar.{key} must be one of"):
        config.load_config(path)


def test_the_menu_no_longer_carries_the_bar_setting():
    """It lives in the Sayso window's Settings page (home/model.py), not in the menu."""
    st = AppState("Fn")
    st.ready()
    items = mm.build_menu(st.snapshot(), Config(), smart_present=False, login_status=mm.LOGIN_OFF,
                          setup_complete=True)
    assert "Recording bar" not in [i.title for i in items]
    assert not any(i.action.startswith(mm.ACT_BAR) for i in items)


def make_controller():
    shell, state = FakeShell(), AppState()

    class Engine:
        running, session = False, None

        def __init__(self, st):
            self.state = st

        def session_state(self):
            return "IDLE"

        def start(self):
            return True

    c = ctl.AppController(shell, state=state, engine=Engine(state), permissions=FakePermissions(),
                          login=FakeLogin(), load_cfg=lambda: config.load_config(
                              config.DEFAULT_CONFIG_PATH),
                          run_async=run_now, guide_seen=lambda: True,
                          mark_guide_seen=lambda: None,
                          model_source=lambda cfg: FakeSource(present=True))
    return c, shell


def test_choosing_a_setting_writes_it_and_the_running_app_follows():
    c, shell = make_controller()
    c.handle(mm.ACT_BAR + "while_dictating")
    assert c.cfg.recording_bar.show == "while_dictating"
    assert config.load_config(config.DEFAULT_CONFIG_PATH).recording_bar.show == "while_dictating"
    c.handle(mm.ACT_BAR + "nonsense")
    assert c.cfg.recording_bar.show == "while_dictating" and shell.events == []


def test_a_drag_to_an_edge_is_remembered():
    c, _ = make_controller()
    c.set_bar_position("left")
    assert c.cfg.recording_bar.position == "left"
    assert config.load_config(config.DEFAULT_CONFIG_PATH).recording_bar.position == "left"
    c.set_bar_position("top")   # not an edge: ignored
    assert c.cfg.recording_bar.position == "left"


@pytest.mark.parametrize("fault", [OSError("read-only"), UnicodeDecodeError("utf-8", b"", 0, 1,
                                                                            "bad byte")])
def test_a_drop_that_cannot_be_saved_still_holds_for_this_run(monkeypatch, fault):
    c, _ = make_controller()

    def fail(*a, **k):
        raise fault

    monkeypatch.setattr(ctl.settings, "set_config_value", fail)
    c.set_bar_position("right")
    assert c.cfg.recording_bar.position == "right"   # the next sync keeps the bar where it is


def test_the_fix_button_runs_the_same_fix_as_the_menu():
    """The bar's Fix… hands the controller the menu's own fix action for the problem shown."""
    c, shell = make_controller()
    err = make_error(MIC_MISSING)
    c.state.fail(err)
    m = bm.BarModel()
    m.update(bm.BarInput(ready=False, error=c.state.snapshot().error), 0)
    assert m.state == bm.ATTENTION and m.fix_action == err.action == ACTION_RETRY
    fix = next(i for i in c.menu() if i.action.startswith(mm.ACT_FIX_PREFIX))
    assert fix.action == mm.ACT_FIX_PREFIX + m.fix_action
    c.handle(mm.ACT_FIX_PREFIX + m.fix_action)   # Try Again: setup is not done, so the guide
    assert "guide" in shell.events


class _TickProbe:
    """Just enough of AppKitShell to run its real `tick` and bar sync without AppKit windows."""

    def __init__(self, show, *, bar_fails=False):
        from types import SimpleNamespace

        self.controller = SimpleNamespace(
            tick=lambda: None,
            cfg=SimpleNamespace(recording_bar=SimpleNamespace(show=show)))
        self._ticks, self._guide, self.bar, self._bar_failed = 0, None, None, False
        self._home_failed = False
        self.polls = 0
        self._home = SimpleNamespace(poll=self._poll)
        self.bar_fails = bar_fails
        self.shortcut_syncs = 0

    def sync_shortcut(self):
        self.shortcut_syncs += 1

    def _poll(self):
        self.polls += 1

    def update_icon(self):
        pass

    def poll_home(self):
        from sayso.app import ui

        return ui.AppKitShell.poll_home(self)

    def sync_bar(self):
        from sayso.app import ui

        return ui.AppKitShell.sync_bar(self)

    def _sync_bar(self):
        from sayso.app import ui

        if self.bar_fails:
            raise RuntimeError("panel")
        return ui.AppKitShell._sync_bar(self)


@pytest.mark.parametrize("show, bar_fails", [("off", False), ("off", True), ("always", True)])
def test_the_sayso_window_keeps_refreshing_whatever_the_bar_does(show, bar_fails, capsys):
    pytest.importorskip("AppKit")
    from sayso.app import ui

    probe = _TickProbe(show, bar_fails=bar_fails)
    for _ in range(ui.GUIDE_POLL_EVERY * 3):
        ui.AppKitShell.tick(probe)
    assert probe.polls == 3 and probe.bar is None
    assert probe.shortcut_syncs == ui.GUIDE_POLL_EVERY * 3   # the shortcut follows every tick


def test_a_window_poll_that_raises_never_stops_the_bar_following_its_setting(capsys):
    pytest.importorskip("AppKit")
    from sayso.app import ui

    probe = _TickProbe("always")
    synced = []
    probe._sync_bar = lambda: synced.append(probe.controller.cfg.recording_bar.show)

    def boom():
        probe.polls += 1
        raise ValueError("a bad record")

    probe._home.poll = boom
    for _ in range(ui.GUIDE_POLL_EVERY * 3):
        ui.AppKitShell.tick(probe)   # does not raise into the timer
    assert probe.polls == 3 and len(synced) == ui.GUIDE_POLL_EVERY * 3
    assert capsys.readouterr().err.count("sayso window: ValueError") == 1
