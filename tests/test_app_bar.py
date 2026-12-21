"""The recording bar's logic: its states, layout, placement, the level meter and the setting.
No AppKit, no window, no microphone: the AppKit side is built offscreen by `selftest --ui`."""
import math

import numpy as np
import pytest

from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource, run_now
from sayso import config, hotkey
from sayso.app import bar_model as bm, controller as ctl, menu_model as mm
from sayso.app.errors import ACTION_RETRY, MIC_MISSING, make_error
from sayso.app.state import AppState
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


def dictate(m, *, start=0.0, text="", outcome=None, through_processing=True):
    """One dictation: record, maybe transcribe, then the outcome input. Returns the view."""
    m.update(inp(R, last_text=m._input.last_text), start)
    if through_processing:
        m.update(inp(P, last_text=m._input.last_text), start + 2)
    return m.update(outcome or inp(last_text=text), start + 3)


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
    v = m.update(inp(last_text="Kal ki meeting 11 baje shift kar dete hain"), 9.5)
    assert v.state == bm.PASTED and v.label == "Pasted" and v.meta == "9 words"
    assert v.action == "" and v.lamp == bm.LAMP_DONE   # Use Original comes in a later change
    assert m.update(inp(last_text="x"), 9.5 + bm.PASTED_HOLD_S - 0.01).state == bm.PASTED
    assert m.update(inp(last_text="x"), 9.5 + bm.PASTED_HOLD_S + 0.001).state == bm.RESTING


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
    v = dictate(m, outcome=inp(), through_processing=False)
    assert v.state == bm.RESTING


def test_no_speech_says_so_and_pastes_nothing():
    m = bm.BarModel()
    v = dictate(m, outcome=inp(no_speech=True))
    assert v.state == bm.NO_SPEECH and v.label == "No speech detected"
    assert v.meta == "Nothing pasted" and v.lamp == bm.LAMP_NO_SPEECH
    assert m.update(inp(no_speech=True), 3 + bm.NO_SPEECH_HOLD_S).state == bm.RESTING


def test_no_text_field_says_copied_and_what_to_press():
    m = bm.BarModel()
    v = dictate(m, outcome=inp(notice=bm.CODE_COPIED_NO_FIELD, last_text="Kal ki meeting"))
    assert v.state == bm.COPIED and v.label == "Copied. Press Command-V to paste"


def test_a_busy_notice_is_not_an_outcome_of_its_own():
    m = bm.BarModel()
    v = dictate(m, outcome=inp(notice=bm.CODE_BUSY, last_text="Kal ki meeting"))
    assert v.state == bm.PASTED


def test_a_failed_dictation_needs_attention_with_one_fix_button():
    m = bm.BarModel()
    problem = Problem()
    v = dictate(m, outcome=inp(error=problem))
    assert v.state == bm.ATTENTION and v.label == "No microphone found"
    assert v.action == "Fix…" and v.action_do == bm.DO_FIX and v.lamp == bm.LAMP_ATTENTION
    assert m.fix_action == ACTION_RETRY
    # It goes back to rest after a while, and the same problem does not pop up again.
    assert m.update(inp(error=problem), 3 + bm.ATTENTION_HOLD_S).state == bm.RESTING
    assert m.update(inp(error=problem), 30).state == bm.RESTING


def test_a_problem_recorded_just_after_the_session_went_idle_still_shows():
    m = bm.BarModel()
    assert dictate(m, outcome=inp(), through_processing=False).state == bm.RESTING
    assert m.update(inp(error=Problem()), 3.05).state == bm.ATTENTION


def test_a_problem_outside_a_dictation_shows_even_before_the_engine_is_ready():
    m = bm.BarModel()
    assert m.update(inp(ready=False), 0).state == bm.HIDDEN
    v = m.update(inp(ready=False, error=Problem("Speech model not downloaded", "guide")), 1)
    assert v.state == bm.ATTENTION and m.fix_action == "guide"
    assert m.update(inp(ready=False, error=None), 2).state == bm.HIDDEN   # fixed meanwhile


def test_a_fixed_problem_leaves_attention_at_once():
    m = bm.BarModel()
    m.update(inp(error=Problem()), 0)
    assert m.update(inp(), 1).state == bm.RESTING


def test_the_pointer_over_the_bar_keeps_a_result_on_screen():
    m = bm.BarModel()
    dictate(m, text="ek do teen")
    m.hover = True
    assert m.update(inp(last_text="ek do teen"), 60).state == bm.PASTED
    m.hover = False
    assert m.update(inp(last_text="ek do teen"), 61).state == bm.RESTING


def test_a_dictation_too_quick_to_see_recording_still_reports_its_result():
    m = bm.BarModel()
    m.update(inp(last_text="old"), 0)
    m.update(inp(P, last_text="old"), 0.1)
    assert m.update(inp(last_text="naya text"), 0.3).meta == "2 words"


def test_a_new_text_without_a_seen_transcription_still_counts_as_pasted():
    m = bm.BarModel()
    m.update(inp(last_text="old"), 0)
    v = dictate(m, text="bilkul naya", through_processing=False)
    assert v.state == bm.PASTED and v.meta == "2 words"


def test_one_word_is_singular():
    assert bm.words_meta(1) == "1 word" and bm.words_meta(0) == "0 words"


# ---- the setting and Hide for 1 Hour -----------------------------------------------------------

def test_only_while_dictating_hides_the_resting_bar_but_not_the_dictation():
    m = bm.BarModel(bm.SHOW_WHILE_DICTATING)
    assert m.update(inp(), 0).state == bm.HIDDEN
    assert m.update(inp(R), 1).state == bm.LISTENING
    v = m.update(inp(last_text="haan theek hai"), 2)
    assert v.state == bm.PASTED
    assert m.update(inp(last_text="haan theek hai"), 3).state == bm.HIDDEN


def test_off_shows_nothing_ever():
    m = bm.BarModel(bm.SHOW_OFF)
    assert not dictate(m, text="kuch bhi").visible
    assert not m.update(inp(error=Problem()), 9).visible
    assert not m.update(inp(R), 10).visible


def test_hide_for_an_hour_hides_the_resting_bar_and_still_shows_dictation():
    m = bm.BarModel()
    m.update(inp(), 0)
    m.hide_for_an_hour(0)
    assert m.state == bm.HIDDEN
    assert m.update(inp(), 100).state == bm.HIDDEN
    assert m.update(inp(R), 200).state == bm.LISTENING
    assert m.update(inp(), 201).state == bm.HIDDEN   # cancelled: back to hidden, not resting
    assert m.update(inp(), bm.HIDE_FOR_S).state == bm.RESTING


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


def test_only_moving_states_ask_for_fast_ticks():
    m = bm.BarModel()
    m.update(inp(), 0)
    assert not m.wants_fast_ticks()
    m.update(inp(R), 1)
    assert m.wants_fast_ticks()
    m.update(inp(P), 2)
    assert m.wants_fast_ticks()
    m.update(inp(last_text="ho gaya"), 3)
    assert not m.wants_fast_ticks()


def test_every_word_on_the_bar_follows_the_wording_standard():
    words = [bm.LABEL_TRANSCRIBING, bm.LABEL_PASTED, bm.LABEL_NO_SPEECH, bm.META_NOTHING_PASTED,
             bm.LABEL_COPIED, bm.ACTION_DONE_TITLE, bm.ACTION_FIX_TITLE,
             bm.ACTION_USE_ORIGINAL_TITLE, bm.HIDE_FOR_AN_HOUR, bm.HOVER_META,
             *bm.SHOW_TITLES.values()]
    for w in words:
        assert "..." not in w and chr(0x2014) not in w and chr(0x2013) not in w
        assert "pill" not in w.lower() and "hud" not in w.lower()
    assert bm.LABEL_TRANSCRIBING.endswith("…") and bm.ACTION_FIX_TITLE.endswith("…")
    assert bm.SHOW_TITLES == {"always": "Always", "while_dictating": "Only While Dictating",
                              "off": "Off"}


def test_the_sample_views_cover_every_drawn_state():
    states = {v.state for v in bm.sample_views()}
    assert states == set(bm.STATES) - {bm.HIDDEN}
    assert all(v.visible for v in bm.sample_views())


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
    assert lay.width == kinds[2][1] + 28 + bm.END_SPACER + bm.PAD_R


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
    assert bm.click(views[bm.PASTED], "action") == bm.CLICK_NONE   # no Use Original yet
    assert bm.click(views[bm.TRANSCRIBING], "") == bm.CLICK_NONE
    listening = bm.BarView(bm.LISTENING, "capsule", wave=True)   # not hovered: no cancel
    assert bm.click(listening, "cancel") == bm.CLICK_NONE


VISIBLE = (0.0, 70.0, 1440.0, 800.0)   # a Dock at the bottom: the visible frame starts at 70


def test_the_bar_sits_at_the_bottom_centre_clear_of_the_dock():
    lay = bm.Layout(200.0, 44.0)
    x, y, w, h = bm.bar_frame(bm.EDGE_BOTTOM, VISIBLE, lay)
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
    assert bm.snap_edge(720, VISIBLE) == bm.EDGE_BOTTOM
    assert bm.snap_edge(1400, VISIBLE) == bm.EDGE_RIGHT
    assert bm.snap_edge(-3000, (-3840.0, 0.0, 1920.0, 1080.0)) == bm.EDGE_BOTTOM


def test_the_screen_is_the_one_the_pointer_is_on():
    screens = [(0.0, 0.0, 1440.0, 900.0), (-1920.0, 0.0, 1920.0, 1080.0),
               (1440.0, 200.0, 1280.0, 800.0)]
    assert bm.screen_for_point((10, 10), screens) == 0
    assert bm.screen_for_point((-5, 500), screens) == 1
    assert bm.screen_for_point((2000, 900), screens) == 2
    assert bm.screen_for_point((99999, 0), screens) == 0   # off every screen: the main one


def test_the_timer_reads_minutes_and_seconds():
    assert bm.timer_text(0) == "0:00" and bm.timer_text(7.9) == "0:07"
    assert bm.timer_text(102) == "1:42" and bm.timer_text(725) == "12:05"
    assert bm.timer_text(-1) == "0:00"


# ---- the level meter and the bars --------------------------------------------------------------

def test_the_meter_does_nothing_until_the_bar_is_listening():
    meter = bm.LevelMeter()
    meter.feed(np.full((160, 1), 0.5, dtype=np.float32))
    assert meter.take() == 0.0


def test_the_meter_hands_over_the_loudest_block_since_the_last_read_then_starts_again():
    meter = bm.LevelMeter()
    meter.active = True
    meter.feed(np.full((160, 1), 0.1, dtype=np.float32))
    meter.feed(np.full((160, 1), 0.4, dtype=np.float32))
    meter.feed(np.full((160, 1), 0.2, dtype=np.float32))
    assert math.isclose(meter.take(), 0.4, rel_tol=1e-5)
    assert meter.take() == 0.0
    meter.feed(np.array([0.3, -0.3, 0.3, -0.3], dtype=np.float32))   # a flat block works too
    assert math.isclose(meter.take(), 0.3, rel_tol=1e-5)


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
    assert not got.no_speech                       # the new recording cleared it, as the menu does
    assert state.snapshot().session_state == R
    assert bm.hotkey_remote(c) is remote


def test_the_adapter_with_nothing_listening_offers_no_click():
    state = AppState("Fn")
    state.ready()
    got = bm.read_input(FakeController(FakeEngine("IDLE", None), state))
    assert not got.can_start and not got.hands_free and got.notice == ""


def test_the_adapter_turns_a_status_line_notice_into_its_code(monkeypatch):
    class Snap:
        phase, error, no_speech, last_text, hotkey_words = "ready", None, False, "abc", "Fn"
        notice = "Copied. Press Command-V to paste."

    class State:
        def observe_session(self, s):
            pass

        def snapshot(self):
            return Snap()

    monkeypatch.setattr(bm, "_NOTICE_CODES", {Snap.notice: bm.CODE_COPIED_NO_FIELD})
    got = bm.read_input(FakeController(FakeEngine(), State()))
    assert got.notice == bm.CODE_COPIED_NO_FIELD and got.last_text == "abc"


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


def test_a_held_recording_in_hold_mode_is_not_hands_free():
    session = SessionSpy()
    remote = hotkey.HotkeyRemote("hold", session, Inline(session))
    session.state = "RECORDING"   # started by holding the shortcut
    assert not remote.hands_free()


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


# ---- the setting: config, menu, controller -----------------------------------------------------

def test_the_setting_defaults_to_always_at_the_bottom_and_shared():
    cfg = Config()
    assert cfg.recording_bar.show == "always" and cfg.recording_bar.position == "bottom"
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


@pytest.mark.parametrize("key,value", [("show", "sometimes"), ("position", "top")])
def test_a_bad_value_is_refused_by_name(tmp_path, key, value):
    path = tmp_path / "config.toml"
    path.write_text(f'[recording_bar]\n{key} = "{value}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match=f"recording_bar.{key} must be one of"):
        config.load_config(path)


def test_the_menu_offers_the_three_choices_with_the_current_one_checked():
    import dataclasses

    st = AppState("Fn")
    st.ready()
    cfg = Config()
    items = mm.build_menu(st.snapshot(), cfg, smart_present=False, login_status=mm.LOGIN_OFF,
                          setup_complete=True)
    titles = [i.title for i in items]
    at = titles.index("Recording bar")
    assert items[at].kind == mm.KIND_HEADER
    choices = items[at + 1:at + 4]
    assert [c.title for c in choices] == ["Always", "Only While Dictating", "Off"]
    assert [c.checked for c in choices] == [True, False, False]
    assert [c.action for c in choices] == ["bar:always", "bar:while_dictating", "bar:off"]
    assert all(c.indent == 1 for c in choices)
    off = dataclasses.replace(cfg, recording_bar=dataclasses.replace(cfg.recording_bar, show="off"))
    items = mm.build_menu(st.snapshot(), off, smart_present=False, login_status=mm.LOGIN_OFF,
                          setup_complete=True)
    assert next(i for i in items if i.action == "bar:off").checked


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


def test_choosing_a_setting_in_the_menu_writes_it_and_the_running_app_follows():
    c, shell = make_controller()
    c.handle(mm.ACT_BAR + "while_dictating")
    assert c.cfg.recording_bar.show == "while_dictating"
    assert config.load_config(config.DEFAULT_CONFIG_PATH).recording_bar.show == "while_dictating"
    c.handle(mm.ACT_BAR + "nonsense")
    assert c.cfg.recording_bar.show == "while_dictating" and shell.events == []
    assert next(i for i in c.menu() if i.action == "bar:while_dictating").checked


def test_a_drag_to_an_edge_is_remembered():
    c, _ = make_controller()
    c.set_bar_position("left")
    assert c.cfg.recording_bar.position == "left"
    assert config.load_config(config.DEFAULT_CONFIG_PATH).recording_bar.position == "left"
    c.set_bar_position("top")   # not an edge: ignored
    assert c.cfg.recording_bar.position == "left"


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
