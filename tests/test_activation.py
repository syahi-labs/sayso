"""Synthetic timelines for the hold-or-toggle machine. No threads, no sleeps, no pynput.

Every test is a list of (call, time in ms) and the effects it must produce. That is the whole
point of keeping the gesture pure: the 300 ms threshold and the 50 ms grace are testable
without a mic, a listener, or a wall clock.
"""
import pytest

from sayso.activation import (
    HELD,
    HOLDING,
    IDLE,
    LOCKED,
    PENDING_PRESS,
    RELEASE_PENDING,
    ActivationMachine,
    Effect,
)


def machine(threshold_ms=300, grace_ms=50):
    return ActivationMachine(threshold_ms=threshold_ms, grace_ms=grace_ms)


def test_a_press_starts_recording_immediately():
    """Chord down starts at once, so a hold loses no audio while we wait to see the gesture."""
    m = machine()
    assert m.press(0) is Effect.START
    assert m.state == HELD


def test_tap_locks_and_the_next_tap_stops():
    m = machine()
    assert m.press(1000) is Effect.START
    assert m.release(1120) is Effect.NONE   # 120 ms: under the threshold, so a tap
    assert m.state == LOCKED
    assert m.tick(9000) is Effect.NONE      # a locked recording is never stopped by time
    assert m.press(9500) is Effect.STOP
    assert m.state == IDLE
    assert m.release(9600) is Effect.NONE   # the key-up of the stopping tap changes nothing
    assert m.state == IDLE


def test_hold_stops_one_grace_after_the_release():
    m = machine()
    assert m.press(0) is Effect.START
    assert m.release(400) is Effect.NONE        # 400 ms: past the threshold, so a hold
    assert m.state == RELEASE_PENDING
    assert m.tick(430) is Effect.NONE           # still inside the 50 ms grace
    assert m.state == RELEASE_PENDING
    assert m.tick(450) is Effect.STOP           # grace elapsed exactly
    assert m.state == IDLE
    assert m.tick(500) is Effect.NONE           # and only once


def test_a_regrab_during_the_grace_is_absorbed():
    """A key-up immediately followed by a key-down is a bounce or a shifted grip, not the end
    of the gesture. Without the grace that pair would stop the recording mid-sentence."""
    m = machine()
    m.press(0)
    m.release(400)
    assert m.state == RELEASE_PENDING
    assert m.press(410) is Effect.NONE          # back down inside the grace
    assert m.state == HOLDING
    assert m.tick(600) is Effect.NONE           # the pending stop is gone, not merely deferred
    assert m.release(1000) is Effect.NONE
    assert m.tick(1060) is Effect.STOP          # the real release still stops it


def test_a_repeated_press_while_held_does_not_restart():
    m = machine()
    assert m.press(0) is Effect.START
    assert m.press(50) is Effect.NONE
    assert m.press(100) is Effect.NONE
    assert m.release(120) is Effect.NONE        # measured from the first press, so still a tap
    assert m.state == LOCKED


def test_the_threshold_boundary_is_a_hold():
    m = machine(threshold_ms=300)
    m.press(0)
    assert m.release(300) is Effect.NONE
    assert m.state == RELEASE_PENDING           # exactly at the threshold counts as a hold


def test_a_tick_past_the_threshold_promotes_a_held_chord_to_holding():
    m = machine()
    m.press(0)
    assert m.tick(299) is Effect.NONE and m.state == HELD
    assert m.tick(300) is Effect.NONE and m.state == HOLDING
    assert m.release(400) is Effect.NONE and m.state == RELEASE_PENDING


def test_zero_grace_stops_on_the_first_tick_after_the_release():
    m = machine(grace_ms=0)
    m.press(0)
    m.release(400)
    assert m.tick(400) is Effect.STOP


def test_a_press_during_processing_is_replayed_when_the_session_goes_idle():
    """A press that arrives while the session is busy is queued: dropping it desyncs the parity, and the next edge would
    start a recording nobody ever stops."""
    m = machine()
    m.press(0)
    m.release(400)
    assert m.tick(460) is Effect.STOP           # recording over, session now PROCESSING
    assert m.pending_press(2000) is Effect.NONE
    assert m.state == PENDING_PRESS
    assert m.tick(2100) is Effect.NONE          # nothing happens until the session frees up
    assert m.session_idle(3000) is Effect.START
    assert m.state == HELD                      # still held, so the hold rule applies from here
    assert m.release(3400) is Effect.NONE
    assert m.tick(3460) is Effect.STOP


def test_a_press_and_release_during_processing_is_replayed_as_a_tap():
    m = machine()
    m.pending_press(2000)
    assert m.release(2100) is Effect.NONE       # let go before the session came back
    assert m.state == PENDING_PRESS
    assert m.session_idle(3000) is Effect.START
    assert m.state == LOCKED                    # a tap locks; the next press is the stop
    assert m.press(4000) is Effect.STOP


def test_a_pending_press_taken_down_again_replays_as_a_hold():
    m = machine()
    m.pending_press(2000)
    m.release(2100)
    assert m.press(2200) is Effect.NONE         # down again before the replay
    assert m.session_idle(3000) is Effect.START
    assert m.state == HELD


def test_session_idle_drops_any_belief_that_a_recording_is_running():
    """The cap, a dead microphone and an empty take all end a recording with no gesture of
    ours. A machine that went on believing would spend the user's next press on a stop."""
    for setup, state in (
        (lambda m: m.press(0), HELD),
        (lambda m: (m.press(0), m.release(100)), LOCKED),
        (lambda m: (m.press(0), m.release(400)), RELEASE_PENDING),
        (lambda m: (m.press(0), m.release(400), m.press(410)), HOLDING),
    ):
        m = machine()
        setup(m)
        assert m.state == state
        assert m.session_idle(120_000) is Effect.NONE
        assert m.state == IDLE
        assert m.press(130_000) is Effect.START   # the next tap records, it does not vanish


def test_session_idle_on_an_idle_machine_does_nothing():
    m = machine()
    assert m.session_idle(5000) is Effect.NONE
    assert m.state == IDLE


def test_esc_resets_the_machine_from_every_state():
    """Esc cancels the recording, so a machine that still believed one was running would either
    stop a recording that is gone or refuse to start the next one."""
    for setup in (
        lambda m: m.press(0),                                      # HELD
        lambda m: (m.press(0), m.release(100)),                    # LOCKED
        lambda m: (m.press(0), m.release(400)),                    # RELEASE_PENDING
        lambda m: (m.press(0), m.release(400), m.press(410)),      # HOLDING (a regrab)
        lambda m: m.pending_press(0),                              # PENDING_PRESS
    ):
        m = machine()
        setup(m)
        m.reset()
        assert m.state == IDLE
        assert m.tick(10_000) is Effect.NONE
        assert m.session_idle(10_000) is Effect.NONE
        assert m.press(20_000) is Effect.START  # and the next gesture is a clean one


@pytest.mark.parametrize("call", ["release", "tick", "session_idle"])
def test_nothing_but_a_press_can_start_from_idle(call):
    m = machine()
    assert getattr(m, call)(0) is Effect.NONE
    assert m.state == IDLE


# ---- the double-press absorb rule ----------------------------------------------------------------


def double_tap_machine(double_tap_ms=500):
    return ActivationMachine(threshold_ms=300, grace_ms=50, double_tap_ms=double_tap_ms)


def test_a_double_press_inside_the_window_stays_locked():
    """Some users double-press to lock. Without the rule that is start, lock, stop."""
    m = double_tap_machine()
    assert m.press(0) is Effect.START
    assert m.release(80) is Effect.NONE
    assert m.state == LOCKED
    assert m.press(200) is Effect.NONE        # 200 ms after the locking press: absorbed
    assert m.state == LOCKED
    assert m.release(260) is Effect.NONE      # its key-up changes nothing either
    assert m.state == LOCKED
    assert m.press(5000) is Effect.STOP       # and the next press stops, as always
    assert m.state == IDLE


def test_the_window_is_measured_from_the_press_that_locked():
    m = double_tap_machine()
    m.press(1000)
    m.release(1100)
    assert m.press(1499) is Effect.NONE       # 499 ms: inside
    m = double_tap_machine()
    m.press(1000)
    m.release(1100)
    assert m.press(1500) is Effect.STOP       # 500 ms: outside, a deliberate stop
    assert m.state == IDLE


def test_a_press_beyond_the_window_stops_a_locked_recording():
    m = double_tap_machine()
    m.press(0)
    m.release(100)
    assert m.press(900) is Effect.STOP
    assert m.state == IDLE


def test_zero_turns_the_absorb_rule_off():
    m = double_tap_machine(0)
    m.press(0)
    m.release(80)
    assert m.press(200) is Effect.STOP        # the old behaviour, exactly
    assert m.state == IDLE


def test_the_default_machine_has_no_absorb_rule():
    """The machine's own default is 0; the binding passes the config's 500."""
    m = machine()
    m.press(0)
    m.release(80)
    assert m.press(200) is Effect.STOP


def test_the_absorb_rule_touches_only_locked():
    """A hold, a regrab inside the grace, and a press from idle are all unchanged."""
    m = double_tap_machine()
    assert m.press(0) is Effect.START
    assert m.release(400) is Effect.NONE      # a hold
    assert m.state == RELEASE_PENDING
    assert m.press(410) is Effect.NONE        # a regrab, as before
    assert m.state == HOLDING
    m.release(800)
    assert m.tick(850) is Effect.STOP
    assert m.press(900) is Effect.START       # 900 ms from the first press, but from IDLE
    assert m.state == HELD


def test_a_double_press_that_stops_does_not_start_the_next_recording():
    """Double-press to stop: the second half lands in IDLE and must not start a new take."""
    m = double_tap_machine()
    m.press(0)
    m.release(80)
    assert m.press(3000) is Effect.STOP       # stops the locked recording
    m.release(3060)
    assert m.press(3200) is Effect.NONE       # 200 ms after the stop: absorbed
    assert m.state == IDLE
    assert m.release(3260) is Effect.NONE
    assert m.press(3499) is Effect.NONE       # still inside the window
    assert m.press(3500) is Effect.START      # 500 ms: outside, a real start
    assert m.state == HELD


def test_the_stop_window_also_absorbs_a_press_during_processing():
    m = double_tap_machine()
    m.press(0)
    m.release(80)
    assert m.press(3000) is Effect.STOP
    assert m.pending_press(3150) is Effect.NONE
    assert m.state == IDLE                    # not remembered, so nothing to replay
    assert m.session_idle(4000) is Effect.NONE
    assert m.state == IDLE


def test_a_press_during_processing_outside_the_stop_window_is_remembered():
    m = double_tap_machine()
    m.press(0)
    m.release(80)
    m.press(3000)
    assert m.pending_press(3600) is Effect.NONE
    assert m.state == PENDING_PRESS


def test_only_a_locked_stop_opens_the_stop_window():
    """A push-to-talk stop is a release plus the grace: the next press is a new sentence."""
    m = double_tap_machine()
    m.press(0)
    m.release(400)
    assert m.tick(450) is Effect.STOP
    assert m.press(500) is Effect.START


def test_reset_clears_the_stop_window():
    m = double_tap_machine()
    m.press(0)
    m.release(80)
    m.press(3000)
    m.reset()
    assert m.press(3100) is Effect.START


def test_zero_also_turns_the_stop_window_off():
    m = double_tap_machine(0)
    m.press(0)
    m.release(80)
    m.press(3000)
    assert m.press(3010) is Effect.START
