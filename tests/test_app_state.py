"""The icon and the status line: what the user sees, from the engine's and the session's state."""
import pytest

from sayso.app.state import (ICON_ERROR, ICON_IDLE, ICON_LISTENING, ICON_WORKING, AppState)
from sayso.session import IDLE, PROCESSING, RECORDING


def test_a_fresh_state_is_idle_and_not_running():
    s = AppState().snapshot()
    assert s.icon == ICON_IDLE and s.status_line == "Not running"


def test_ready_says_which_key_to_hold():
    st = AppState("Fn or right Option")
    st.ready()
    snap = st.snapshot()
    assert snap.icon == ICON_IDLE
    assert snap.status_line == "Ready. Hold Fn or right Option to talk."


@pytest.mark.parametrize("session_state, icon, line", [
    (RECORDING, ICON_LISTENING, "Listening..."),
    (PROCESSING, ICON_WORKING, "Writing what you said..."),
    (IDLE, ICON_IDLE, "Ready. Hold Fn to talk."),
])
def test_the_session_state_drives_the_icon(session_state, icon, line):
    st = AppState("Fn")
    st.ready()
    st.observe_session(session_state)
    assert (st.snapshot().icon, st.snapshot().status_line) == (icon, line)


def test_starting_shows_the_working_icon():
    st = AppState()
    st.starting()
    assert st.snapshot().icon == ICON_WORKING
    assert st.snapshot().status_line == "Getting ready..."


def test_needs_setup_is_idle_with_a_clear_line():
    st = AppState()
    st.needs_setup()
    assert st.snapshot().icon == ICON_IDLE and st.snapshot().status_line == "Setup needed"


def test_a_startup_failure_is_an_error_and_stops_the_engine():
    st = AppState()
    st.starting()
    err = st.fail(RuntimeError("boom"), engine_stopped=True)
    snap = st.snapshot()
    assert snap.icon == ICON_ERROR and snap.phase == "stopped"
    assert snap.status_line == err.title
    assert snap.last_problem == "Something went wrong (RuntimeError)"
    assert "boom" not in snap.last_problem


def test_a_failed_dictation_leaves_a_ready_engine_ready_but_shows_the_error():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "error", "error": "MemoryError: out of memory"})
    snap = st.snapshot()
    assert snap.phase == "ready" and snap.icon == ICON_ERROR
    assert snap.error.kind == "out_of_memory"


def test_the_next_good_dictation_clears_the_error():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "error", "error": "boom"})
    st.observe_record({"status": "ok"})
    assert st.snapshot().error is None and st.snapshot().icon == ICON_IDLE


def test_starting_a_new_recording_clears_a_stale_error():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "error", "error": "boom"})
    st.observe_session(RECORDING)
    assert st.snapshot().icon == ICON_LISTENING


def test_a_cancelled_recording_is_not_an_error():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "cancelled"})
    assert st.snapshot().error is None


def test_an_error_beats_every_other_icon():
    st = AppState("Fn")
    st.ready()
    st.observe_session(PROCESSING)
    st.fail("boom")
    assert st.snapshot().icon == ICON_ERROR
