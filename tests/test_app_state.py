"""The icon and the status line: what the user sees, from the engine's and the session's state."""
import pytest

from sayso.app.state import (ICON_ERROR, ICON_IDLE, ICON_LISTENING, ICON_SETUP, ICON_WORKING,
                             AppState)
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
    (RECORDING, ICON_LISTENING, "Listening…"),
    (PROCESSING, ICON_WORKING, "Transcribing…"),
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
    assert st.snapshot().status_line == "Starting…"


def test_needs_setup_has_its_own_icon_and_says_what_to_do():
    st = AppState()
    st.needs_setup()
    assert st.snapshot().icon == ICON_SETUP
    assert st.snapshot().status_line == "Finish setting up Sayso"
    st.fail("boom")
    assert st.snapshot().icon == ICON_ERROR      # an error still wins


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


def test_no_speech_detected_is_a_status_not_an_error_and_the_next_press_clears_it():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "empty"})
    snap = st.snapshot()
    assert snap.error is None and snap.icon == ICON_IDLE
    assert snap.status_line == "No speech detected. Nothing was pasted."
    st.observe_session(RECORDING)
    st.observe_session(IDLE)
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."


def test_a_good_dictation_clears_no_speech_and_is_remembered_in_memory():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "empty"})
    st.observe_record({"status": "ok", "refined": "Kal ki meeting 4 baje."})
    snap = st.snapshot()
    assert not snap.no_speech and snap.last_text == "Kal ki meeting 4 baje."
    st.observe_record({"status": "ok", "refined": "   "})     # nothing pasted: keep the last
    st.observe_record({"status": "error", "error": "boom"})
    assert st.snapshot().last_text == "Kal ki meeting 4 baje."


def test_no_string_on_the_status_line_uses_three_full_stops():
    st = AppState("Fn")
    for step in (st.needs_setup, st.starting, st.ready, st.stopped):
        step()
        assert "..." not in st.snapshot().status_line


# ---- engine status codes (P3) ---------------------------------------------------------------------

def test_a_dictation_left_on_the_clipboard_says_copied_until_the_next_press():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "ok", "refined": "Kal tak bhej dena.", "code": "copied_no_field"})
    snap = st.snapshot()
    assert snap.error is None and snap.icon == ICON_IDLE
    assert snap.status_line == "Copied. Press Command-V to paste."
    assert snap.last_text == "Kal tak bhej dena."
    st.observe_session(RECORDING)
    st.observe_session(IDLE)
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."


def test_a_plain_paste_clears_the_copied_line():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "ok", "refined": "a", "code": "copied_no_field"})
    st.observe_record({"status": "ok", "refined": "b"})
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."


def test_a_dropped_busy_press_is_a_notice_not_an_error():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "busy", "code": "busy"})
    snap = st.snapshot()
    assert snap.error is None
    assert snap.status_line == "Still working on the last dictation. Try again in a moment."


def test_a_silent_allowed_microphone_shows_its_own_error():
    from sayso.app import errors

    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "error", "code": "mic_no_sound", "error": "whatever"})
    snap = st.snapshot()
    assert snap.error.kind == errors.MIC_NO_SOUND and snap.icon == ICON_ERROR
    assert snap.status_line == "No sound from the microphone"
