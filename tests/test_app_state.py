"""The icon and the status line: what the user sees, from the engine's and the session's state."""
import pytest

from sayso import access, original, status
from sayso.app.errors import make_error
from sayso.app.state import (ICON_ERROR, ICON_IDLE, ICON_LISTENING, ICON_SETUP, ICON_WORKING,
                             AppState)
from sayso.hotkey import ChosenAppsOnlyError, HotkeyPermissionError
from sayso.session import IDLE, PASTE_BUSY, PROCESSING, RECORDING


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
    assert snap.last_problem.startswith(snap.error.title)      # Check Setup shows it


@pytest.mark.parametrize("record", [{"status": "error", "error": "MemoryError: out of memory"},
                                    {"status": "ok", "refined": "Theek hai"}])
def test_a_dictation_that_ends_after_sayso_did_leaves_the_reason_alone(record):
    """Accessibility was turned off while a dictation was being transcribed. What came of that one
    took the reason away, so Sayso no longer waited for the permission."""
    st = AppState("Fn")
    st.ready()
    reason = st.fail(HotkeyPermissionError("accessibility"), engine_stopped=True)
    st.observe_record(record)
    snap = st.snapshot()
    assert (snap.phase, snap.error, snap.error_stopped) == ("stopped", reason, True)


@pytest.mark.parametrize("phase", ["needs_setup", "starting"])
def test_a_late_dictation_that_fails_does_not_hold_up_the_setup_or_a_start(phase):
    """Sayso had ended with the dictation still under way, and the person had clicked the reason
    already. The guide waited for a permission then, and Sayso took the message for a reason not
    to start once it was back. Check Setup has it all the same."""
    st = AppState("Fn")
    getattr(st, phase)()
    st.observe_record({"status": "error", "error": "boom"})
    snap = st.snapshot()
    assert (snap.phase, snap.error) == (phase, None) and snap.last_problem


def test_a_dictation_that_fails_after_sayso_ended_by_itself_is_not_why():
    st = AppState("Fn")
    st.ready()
    st.stopped()
    for error, kind in (("MemoryError: out of memory", "out_of_memory"), ("boom", "other")):
        st.observe_record({"status": "error", "error": error})
        snap = st.snapshot()
        assert (snap.phase, snap.error.kind, snap.error_stopped) == ("stopped", kind, False)
    st.observe_record({"status": "ok", "refined": "Theek hai"})
    assert st.snapshot().error is None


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


INTERRUPTED = "The microphone was interrupted. Some of the text may be missing or wrong."


@pytest.mark.parametrize("record, line", [
    ({"status": "ok", "refined": "Kal tak bhej dena.", "injected": True}, INTERRUPTED),
    # real words that were not pasted, because Sayso was ending:
    ({"status": "ok", "refined": "Kal tak bhej dena.", "injected": False}, INTERRUPTED),
    # and the new line below it:
    ({"status": "ok", "refined": "", "injected": False}, "Only filler words. Nothing was pasted."),
    ({"status": "low_confidence", "injected": False},
     "Sayso was not sure what you said. Nothing was pasted."),
    ({"status": "empty"}, "No speech detected. Nothing was pasted.")])
def test_an_interrupted_microphone_is_said_until_the_next_recording(record, line):
    st = AppState("Fn")
    st.ready()
    interrupted = {**record, "interrupted": "more"}
    st.observe_record(interrupted)
    snap = st.snapshot()
    assert snap.status_line == line and snap.icon == ICON_IDLE and snap.error is None
    assert snap.interrupted
    assert st.outcome().interrupted
    st.observe_session(RECORDING)
    st.observe_session(IDLE)
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."
    st.observe_record(interrupted)
    st.observe_record({"status": "ok", "refined": "Theek hai.", "injected": True})
    assert st.snapshot().status_line == "Ready. Hold Fn to talk." and not st.outcome().interrupted


@pytest.mark.parametrize("record", [
    {"status": "ok", "refined": "", "injected": False}, {"status": "low_confidence"}])
def test_without_an_interruption_the_bar_alone_says_that_nothing_was_pasted(record):
    st = AppState("Fn")
    st.ready()
    st.observe_record(record)
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."


def test_a_dictation_that_failed_says_why_and_not_that_the_microphone_was_interrupted():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "error", "error": "boom", "interrupted": "ended"})
    assert st.snapshot().status_line == "Something went wrong"
    assert not st.snapshot().interrupted and not st.outcome().interrupted


# ---- the permission to paste, from macOS 27.3 on ----------------------------------------------------

NO_ACCESS = "Sayso cannot paste: it needs full access"


@pytest.mark.parametrize("allowed", [access.LIMITED, access.MISSING])
def test_the_menu_follows_the_permission_both_ways(macos, allowed):
    macos(27, 3)
    st = AppState("Fn")
    st.ready()
    st.observe_access(access.FULL)
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."
    st.observe_access(allowed)
    shown = st.snapshot()
    assert shown.icon == ICON_ERROR and shown.status_line == NO_ACCESS
    assert shown.error_stopped is False   # if Sayso ends by itself later, this is not why
    for again in (access.LIMITED, access.MISSING):   # the open guide reads it once a second
        st.observe_access(again)
        assert st.snapshot().error is shown.error    # another one would be news for the bar
    st.observe_access(access.FULL)
    assert st.snapshot().icon == ICON_IDLE
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."


@pytest.mark.parametrize("code, line", [
    (status.COPIED_LIMITED, "Copied, not pasted: Sayso has limited access"),
    (status.COPIED_NOT_ALLOWED, "Copied, not pasted: Sayso has no access")])
def test_what_a_refused_dictation_said_goes_as_soon_as_access_is_full(macos, code, line):
    macos(27, 3)
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "ok", "refined": "Kal tak bhej dena.", "code": code})
    st.observe_access(access.LIMITED)
    snap = st.snapshot()
    assert (snap.icon, snap.status_line, snap.last_text) == (ICON_ERROR, line, "Kal tak bhej dena.")
    assert st.dictation_count() == 0
    st.observe_access(access.FULL)
    assert st.snapshot().icon == ICON_IDLE
    assert st.snapshot().status_line == "Copied. Press Command-V to paste."   # the text is still there


def test_the_permission_takes_no_other_message_away_and_the_place_of_none(macos):
    macos(27, 3)
    st = AppState("Fn")
    st.ready()
    other = st.fail("no input device", dictation=True)
    for allowed in (access.FULL, access.LIMITED, access.MISSING):
        st.observe_access(allowed)
        assert st.snapshot().error is other


def test_before_sayso_is_ready_the_permission_changes_nothing(macos):
    """The guide asks for it then. And the reason why Sayso did not start is what a new start waits
    for (AppController._brought): it stays until that start."""
    macos(27, 3)
    st = AppState("Fn")
    for there in (lambda: None, st.needs_setup, st.starting, st.stopped):
        there()
        st.observe_access(access.LIMITED)
        assert st.snapshot().error is None
    st.fail(ChosenAppsOnlyError(), engine_stopped=True)
    assert st.snapshot().status_line == NO_ACCESS
    st.observe_access(access.FULL)
    assert st.snapshot().status_line == NO_ACCESS


@pytest.mark.parametrize("state, line", [(RECORDING, "Listening…"), (PROCESSING, "Transcribing…")])
def test_during_a_dictation_the_permission_says_nothing_new(macos, state, line):
    macos(27, 3)
    st = AppState("Fn")
    st.ready()
    st.observe_session(state)
    st.observe_access(access.LIMITED)
    assert st.snapshot().status_line == line


def test_before_27_3_a_missing_permission_leaves_the_menu_as_it_was(macos):
    macos(27, 2)
    st = AppState("Fn")
    st.ready()
    st.observe_access(access.MISSING)
    assert st.snapshot().error is None and st.snapshot().status_line == "Ready. Hold Fn to talk."


def test_a_plain_paste_clears_the_copied_line():
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "ok", "refined": "a", "code": "copied_no_field"})
    st.observe_record({"status": "ok", "refined": "b"})
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


BUSY_LINE = "Still working on the last dictation. Try again in a moment."


def test_a_dropped_busy_press_shows_over_transcribing_then_goes_back():
    """Review S11 / validator L1, in the real order: a busy press can only land while the last
    dictation is PROCESSING, where the line used to say "Transcribing…" whatever the notice."""
    clock = Clock()
    st = AppState("Fn", clock=clock)
    st.ready()
    st.observe_session(RECORDING)
    st.observe_session(PROCESSING)
    assert st.snapshot().status_line == "Transcribing…"
    st.observe_record({"status": "busy", "code": "busy"})        # the dropped press
    snap = st.snapshot()
    assert snap.error is None and snap.icon == ICON_WORKING
    assert snap.status_line == BUSY_LINE
    clock.now += 1.9
    st.observe_session(PROCESSING)                                # the 200 ms tick
    assert st.snapshot().status_line == BUSY_LINE
    clock.now += 0.2                                              # about 2 s later
    assert st.snapshot().status_line == "Transcribing…"
    st.observe_record({"status": "ok", "refined": "Kal tak bhej dena."})
    st.observe_session(IDLE)
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."


def test_the_result_clears_a_busy_line_that_is_still_showing():
    clock = Clock()
    st = AppState("Fn", clock=clock)
    st.ready()
    st.observe_session(PROCESSING)
    st.observe_record({"status": "busy", "code": "busy"})
    st.observe_record({"status": "ok", "refined": "Kal tak bhej dena."})   # 0 s later
    st.observe_session(IDLE)
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."
    st.observe_session(PROCESSING)
    st.observe_record({"status": "busy", "code": "busy"})
    st.observe_record({"status": "empty"})
    st.observe_session(IDLE)
    assert st.snapshot().status_line == "No speech detected. Nothing was pasted."


def test_a_busy_press_never_hides_the_copied_notice_for_long():
    clock = Clock()
    st = AppState("Fn", clock=clock)
    st.ready()
    st.observe_record({"status": "ok", "refined": "Kal.", "code": "copied_no_field"})
    st.observe_record({"status": "busy", "code": "busy"})
    assert st.snapshot().status_line == BUSY_LINE
    clock.now += 2.5
    assert st.snapshot().status_line == "Copied. Press Command-V to paste."


def test_a_silent_allowed_microphone_shows_its_own_error():
    from sayso.app import errors

    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "error", "code": "mic_no_sound", "error": "whatever"})
    snap = st.snapshot()
    assert snap.error.kind == errors.MIC_NO_SOUND and snap.icon == ICON_ERROR
    assert snap.status_line == "No sound from the microphone"


def test_the_dictation_count_counts_good_dictations_with_text_and_keeps_no_text():
    state = AppState()
    assert state.dictation_count() == 0
    state.observe_record({"status": "ok", "refined": "kal milte hain"})
    state.observe_record({"status": "ok", "refined": "kal milte hain"})   # the same words again
    state.observe_record({"status": "ok", "refined": "   "})
    state.observe_record({"status": "empty"})
    state.observe_record({"status": "cancelled"})
    state.observe_record({"status": "error", "error": "boom"})
    state.observe_record({"status": "busy", "code": "busy"})
    assert state.dictation_count() == 2


def test_a_dictation_left_on_the_clipboard_is_not_counted_as_landed():
    """The Try it box lost the focus: the words were copied, not pasted, so it is not a try."""
    state = AppState()
    state.observe_record({"status": "ok", "refined": "kal milte hain", "code": "copied_no_field"})
    assert state.dictation_count() == 0
    assert state.snapshot().last_text == "kal milte hain"   # still offered by Paste Last
    state.observe_record({"status": "ok", "refined": "kal milte hain", "code": "pasted"})
    assert state.dictation_count() == 1


# ---- Use Original ------------------------------------------------------------------------------

def test_a_pasted_dictation_offers_the_original_only_when_clean_up_changed_the_words():
    from sayso import status

    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "ok", "refined": "Meera ko call karo.", "injected": True,
                       "raw": " umm meera ko call karo"})
    assert st.outcome().original is True
    st.observe_record({"status": "ok", "refined": "Meera ko call karo.", "injected": True,
                       "raw": " Meera ko call karo. "})
    assert st.outcome().original is False   # clean-up changed nothing
    st.observe_record({"status": "ok", "refined": "Meera ko call karo.", "injected": True,
                       "raw": "umm meera", "code": status.COPIED_NO_FIELD})
    assert st.outcome().original is False   # nothing was pasted to replace
    st.observe_record({"status": "ok", "refined": "", "injected": False, "raw": "umm"})
    assert st.outcome().original is False
    assert "meera" not in repr(st.outcome()).lower()   # only whether there is one


def test_the_bar_offers_the_original_only_when_its_words_differ():
    """Not for capitals, the end mark or other punctuation alone, in either script: the shortcut
    and History still put such an original back."""
    st = AppState("Fn")
    st.ready()
    for raw in ("meera ko call karo.", "Meera ko call karo", "Meera ko call karo।",
                " Meera, ko call  karo"):
        st.observe_record({"status": "ok", "refined": "Meera ko call karo.", "injected": True,
                           "raw": raw})
        assert st.outcome().original is False, raw
    st.observe_record({"status": "ok", "refined": "कल मिलते हैं।", "injected": True,
                       "raw": "कल मिलते हैं"})
    assert st.outcome().original is False
    st.observe_record({"status": "ok", "refined": "Haan, theek hai.", "injected": True,
                       "raw": "haan,theek hai"})
    assert st.outcome().original is False   # a space after a mark
    st.observe_record({"status": "ok", "refined": "Meera ko call karo.", "injected": True,
                       "raw": "mira ko call karo"})
    assert st.outcome().original is True   # a word changed
    st.observe_record({"status": "ok", "refined": "Dawai lo, 5 mg.", "injected": True,
                       "raw": "dawai lo .5 mg"})
    assert st.outcome().original is True   # a number changed
    for text, raw in (
            ("How we do this matters?", "How we do this matters."),   # a statement became a question
            ("क्या कमाल का मैच था?", "क्या कमाल का मैच था।"),
            ("Kal Nikhil ka birthday hai?", "um kal Nikhil ka birthday hai"),   # no mark was heard
            ("Kya haal hai.", "kya haal hai?")):                      # and the other way round
        st.observe_record({"status": "ok", "refined": text, "injected": True, "raw": raw})
        assert st.outcome().original is True, raw
    for raw in (None, "", "  "):   # no words before clean-up to put back
        st.observe_record({"status": "ok", "refined": "Meera ko call karo.", "injected": True,
                           "raw": raw})
        assert st.outcome().original is False, raw


def test_use_original_shows_as_a_result_with_its_word_count_and_notice():
    from sayso import original, status

    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "ok", "refined": "Meera ko call karo.", "injected": True,
                       "raw": "umm meera ko call karo"})
    seq = st.outcome().seq
    st.observe_use_original(original.SWAPPED, 5)
    out = st.outcome()
    assert (out.seq, out.status, out.injected, out.code, out.words, out.original) == (
        seq + 1, "ok", True, "", 5, False)
    st.observe_use_original(original.COPIED, 5, "Copied. Press Command-V to paste.")
    assert st.outcome().code == status.COPIED_NO_FIELD and st.outcome().seq == seq + 2
    assert st.snapshot().notice == "Copied. Press Command-V to paste."


def test_a_pasted_dictation_keeps_the_number_of_the_app_it_went_to_and_nothing_else_does():
    from sayso import original, status

    st = AppState("Fn")
    st.ready()
    pasted = {"status": "ok", "refined": "Meera ko call karo.", "injected": True}
    assert st.outcome().app == 0
    st.observe_record(pasted)
    assert st.outcome().app == 0          # nobody said where it went
    st.observe_paste_app(st.observe_paste(), 4321)
    st.observe_record(pasted)
    assert st.outcome().app == 4321
    # Nothing was pasted: no app to name.
    for rec in ({**pasted, "code": status.COPIED_NO_FIELD}, {"status": "empty"},
                {"status": "low_confidence", "injected": False}, {"status": "cancelled"},
                {"status": "ok", "refined": "", "injected": False}, {"status": "error"}):
        st.observe_record(rec)
        assert st.outcome().app == 0, rec
    # Use Original puts the words before clean-up into the field of that same paste.
    st.observe_use_original(original.SAME)
    assert st.outcome().app == 0
    st.observe_use_original(original.SWAPPED, 5)
    assert st.outcome().app == 4321
    st.observe_use_original(original.COPIED, 5, "Copied. Press Command-V to paste.")
    assert st.outcome().app == 0
    st.observe_paste()                    # the next one: not certain
    st.observe_record(pasted)
    assert st.outcome().app == 0


def test_the_app_of_a_paste_may_come_after_its_record_but_never_after_the_next_paste():
    from sayso import original

    st = AppState("Fn")
    st.ready()
    pasted = {"status": "ok", "refined": "Meera ko call karo.", "injected": True}
    first = st.observe_paste(asking=True)
    st.observe_record(pasted)
    assert st.outcome().asking
    st.observe_record({"status": "empty"})
    assert not st.outcome().asking        # nothing was pasted
    st.observe_use_original(original.COPIED, 5)
    assert not st.outcome().asking
    st.observe_use_original(original.SWAPPED, 5)
    assert st.outcome().asking            # the same paste
    st.observe_record(pasted)
    seq = st.outcome().seq
    st.observe_paste_app(first, 4321)
    assert (st.outcome().seq, st.outcome().app, st.outcome().words) == (seq, 4321, 4)
    assert not st.outcome().asking
    st.observe_record(pasted)
    assert (st.outcome().app, st.outcome().asking) == (4321, False)
    # Only the result of that paste: not one where nothing was pasted.
    second = st.observe_paste()
    for tell in (lambda: st.observe_record({"status": "empty"}),
                 lambda: st.observe_use_original(original.SAME),
                 lambda: st.observe_use_original(original.COPIED, 5)):
        st.observe_record(pasted)
        tell()
        st.observe_paste_app(second, 4321)
        assert st.outcome().app == 0
    st.observe_use_original(original.SWAPPED, 5)
    st.observe_paste_app(second, 55)
    assert st.outcome().app == 55
    # A paste with no record yet leaves the result before it alone, and an answer that comes after
    # the next paste is dropped.
    third = st.observe_paste()
    st.observe_paste_app(second, 66)
    st.observe_paste_app(third, 77)
    assert st.outcome().app == 55
    st.observe_paste()
    st.observe_paste_app(third, 88)
    st.observe_record(pasted)
    assert st.outcome().app == 0


NOTHING_TO_USE_LINE = "There is no original to use yet."


@pytest.mark.parametrize("outcome, notice", [
    ("swapped", ""), ("copied", "Copied. Press Command-V to paste.")])
@pytest.mark.parametrize("first, second, said", [
    (False, None, False), (True, None, True),       # the original has the same gaps
    (False, True, False), (True, False, True), (True, True, True)])
def test_after_use_original_the_menu_speaks_of_the_text_it_went_back_to(
        first, second, said, outcome, notice):
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "ok", "refined": "Kal tak bhej dena.", "injected": True,
                       **({"interrupted": "more"} if first else {})})
    if second is not None:      # nothing came of this one: Use Original goes back to the first
        st.observe_record({"status": "empty", **({"interrupted": "more"} if second else {})})
    st.observe_use_original(outcome, 4, notice)
    snap = st.snapshot()
    assert snap.interrupted == said
    assert snap.status_line == (notice or (INTERRUPTED if said else "Ready. Hold Fn to talk."))


PASTED_TEXT = {"status": "ok", "refined": "Kal tak bhej dena.", "injected": True}
CUT = {"interrupted": "more"}


@pytest.mark.parametrize("outcome, notice", [
    ("swapped", ""), ("copied", "Copied. Press Command-V to paste.")])
@pytest.mark.parametrize("records, said", [
    ([{**PASTED_TEXT, **CUT}, PASTED_TEXT], False),
    ([{**PASTED_TEXT, **CUT, "injected": False, "code": "copied_limited"}, {"status": "empty"}],
     True),
    ([PASTED_TEXT, {"status": "empty", **CUT}], False),
    ([PASTED_TEXT, {"status": "ok", "refined": "", "injected": False,
                    "inject_skipped": "nothing_to_paste", **CUT}], False),
], ids=["a whole one after it", "only on the clipboard", "nothing came of it",
        "only filler words came of it"])
def test_use_original_goes_by_the_text_it_went_back_to_whatever_came_after(
        records, said, outcome, notice):
    """Review round 4: Use Original goes back to the last text that got to the person, pasted or
    only copied, not to a later dictation that left nothing. The same beside a stuck microphone,
    where the menu goes by the last dictation's."""
    st = AppState("Fn")
    st.ready()
    for record in records:
        st.observe_record(record)
    st.observe_use_original(outcome, 4, notice)
    assert st.snapshot().interrupted == said
    st.observe_microphone(True)
    assert st.snapshot().interrupted == said


@pytest.mark.parametrize("first, again", [(True, False), (False, True), (True, True)])
def test_after_a_text_is_pasted_again_use_original_speaks_of_that_one(first, again):
    """Review round 4: a paste from History, or of the last transcript, is the one that Use
    Original goes back to next. Telling the state so changes nothing on show."""
    st = AppState("Fn")
    st.ready()
    st.observe_record({**PASTED_TEXT, **(CUT if first else {})})
    st.observe_record({"status": "empty"})
    shown = st.snapshot()
    st.observe_paste_again(again)
    now = st.snapshot()
    assert (now.interrupted, now.status_line) == (shown.interrupted, shown.status_line)
    st.observe_use_original("copied", 4, "Copied. Press Command-V to paste.")
    assert st.snapshot().interrupted == again


def test_use_original_with_nothing_to_use_is_a_result_on_the_bar_and_a_moment_on_the_line():
    from sayso import original
    from sayso.app.state import BUSY_NOTICE_SECONDS

    clock = Clock()
    st = AppState("Fn", clock=clock)
    st.ready()
    for outcome in (original.NO_ORIGINAL, original.SAME, original.FAILED):
        seq = st.outcome().seq
        st.observe_use_original(outcome, notice=NOTHING_TO_USE_LINE)
        out = st.outcome()
        assert (out.seq, out.status, out.injected, out.code, out.words) == (
            seq + 1, "ok", False, outcome, 0)
    snap = st.snapshot()
    assert snap.status_line == NOTHING_TO_USE_LINE and snap.notice == ""
    clock.now += BUSY_NOTICE_SECONDS
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."   # not until next dictation


def test_use_original_while_a_dictation_is_under_way_leaves_the_bar_to_it():
    from sayso import original, session

    clock = Clock()
    st = AppState("Fn", clock=clock)
    st.ready()
    st.observe_session(session.PROCESSING)
    st.observe_use_original(session.PASTE_BUSY, notice="A dictation is in progress.")
    assert st.outcome().seq == 0   # the dictation's own result is the next one on the bar
    assert st.snapshot().status_line == "A dictation is in progress."
    st.observe_use_original(session.PASTE_CLOSING)
    assert st.outcome().seq == 0
    st.observe_use_original(original.SWAPPED, 3)
    assert st.snapshot().notice == "" and st.snapshot().transient == ""


BUSY_ORIGINAL_LINE = "A dictation is in progress, so Sayso did not use the original."


def test_use_original_while_listening_shows_for_its_time_and_the_ticks_keep_it():
    """Validator round 2, Low 1: the status line says what came of the press while Listening
    too, for BUSY_NOTICE_SECONDS; the 200 ms ticks of the recording do not clear it. The icon
    stays on listening."""
    from sayso import session

    clock = Clock()
    st = AppState("Fn", clock=clock)
    st.ready()
    st.observe_session(RECORDING)
    assert st.snapshot().status_line == "Listening…"
    st.observe_use_original(session.PASTE_BUSY, notice=BUSY_ORIGINAL_LINE)
    assert st.snapshot().status_line == BUSY_ORIGINAL_LINE
    for _ in range(9):                                   # 1.8 s of ticks
        clock.now += 0.2
        st.observe_session(RECORDING)
        assert st.snapshot().status_line == BUSY_ORIGINAL_LINE
        assert st.snapshot().icon == ICON_LISTENING
    clock.now += 0.3                                     # its 2 s are up
    st.observe_session(RECORDING)
    assert st.snapshot().status_line == "Listening…"
    assert st.outcome().seq == 0                         # nothing for the bar: it shows Listening


def test_a_press_that_lands_before_the_tick_sees_the_recording_keeps_its_line():
    """The session was already recording when the press found it busy, and the tick had not
    seen the recording start yet: that first tick must not clear a line about this very
    dictation."""
    from sayso import session

    clock = Clock()
    st = AppState("Fn", clock=clock)
    st.ready()
    st.observe_use_original(session.PASTE_BUSY, notice=BUSY_ORIGINAL_LINE)
    st.observe_session(RECORDING)
    assert st.snapshot().status_line == BUSY_ORIGINAL_LINE
    st.observe_record({"status": "ok", "refined": "Kal tak bhej dena."})   # its result
    st.observe_session(IDLE)
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."


def test_a_line_from_before_a_recording_goes_when_the_recording_starts():
    from sayso import original

    clock = Clock()
    st = AppState("Fn", clock=clock)
    st.ready()
    st.observe_use_original(original.NO_ORIGINAL, notice=NOTHING_TO_USE_LINE)
    assert st.snapshot().status_line == NOTHING_TO_USE_LINE
    st.observe_session(RECORDING)
    assert st.snapshot().status_line == "Listening…"


# ---- macOS did not let go of the microphone (#170) ----------------------------------------------

STUCK_LINE = "macOS did not let go of the microphone"
OK = {"status": "ok", "refined": "Kal tak bhej dena.", "injected": True}
REFUSED_PRESS = {"status": "error", "code": "mic_stuck", "error": "whatever"}


def ready_state():
    st = AppState("Fn")
    st.ready()
    return st


def test_a_stuck_microphone_shows_until_macos_lets_go():
    st = ready_state()
    st.observe_microphone(False)
    assert st.snapshot().stuck is None and st.snapshot().icon == ICON_IDLE
    st.observe_microphone(True)
    snap = st.snapshot()
    assert (snap.icon, snap.status_line) == (ICON_ERROR, STUCK_LINE)
    assert snap.stuck.action_label == "Restart Sayso" and snap.phase == "ready"
    assert snap.error is None and snap.last_problem == ""   # it is no dictation that failed
    st.observe_microphone(False)
    snap = st.snapshot()
    assert (snap.icon, snap.status_line, snap.stuck) == (ICON_IDLE, "Ready. Hold Fn to talk.", None)


def test_the_ticks_keep_one_message_and_a_press_brings_a_new_one():
    """The bar shows what it has not shown yet, and tells that by the object."""
    st = ready_state()
    st.observe_record(OK)
    st.observe_microphone(True)
    first = st.snapshot().stuck
    for _ in range(5):
        st.observe_session(IDLE)
        st.observe_microphone(True)
        assert st.snapshot().stuck is first
    st.observe_record(REFUSED_PRESS)
    second = st.snapshot().stuck
    assert second is not first and second == first
    st.observe_microphone(True)
    assert st.snapshot().stuck is second
    assert st.snapshot().error is None and st.outcome().code == "mic_stuck"


def test_a_press_that_was_refused_before_the_tick_says_it_too():
    st = ready_state()
    st.observe_record(REFUSED_PRESS)
    assert st.snapshot().status_line == STUCK_LINE and st.snapshot().error is None


FILLERS_ONLY = {"status": "ok", "refined": "", "injected": False, "raw": "um"}


@pytest.mark.parametrize("record, safe", [
    (OK, True),
    ({"status": "ok", "refined": "Kal.", "injected": True, "code": "copied_no_field"}, True),
    ({"status": "ok", "refined": "Kal.", "injected": False, "code": "copied_limited"}, True),
    ({"status": "ok", "refined": "Kal.", "injected": False, "code": "copied_not_allowed"}, True),
    (FILLERS_ONLY, False),              # the bar says "Nothing pasted"
    ({"status": "error", "error": "boom"}, False),
    ({"status": "empty"}, False),
    ({"status": "low_confidence", "raw": "kal"}, False),
    ({"status": "cancelled"}, False),
    (None, False),
])
def test_only_a_dictation_whose_words_got_there_is_called_safe(record, safe):
    st = ready_state()
    if record is not None:
        st.observe_record(record)
    for refused in range(2):            # what a refused press says does not change that
        st.observe_microphone(True)
        assert ("Your last dictation is safe." in st.snapshot().stuck.more) is safe
        assert ("Your last dictation is safe." in st.snapshot().stuck.help) is safe
        st.observe_record(REFUSED_PRESS)
        assert ("Your last dictation is safe." in st.snapshot().stuck.more) is safe
    if record is not None:
        st.observe_record(OK)           # a later dictation, after macOS had let go for a while
        st.observe_microphone(True)
        assert "Your last dictation is safe." in st.snapshot().stuck.more


@pytest.mark.parametrize("record, then", [
    (OK, " Your last dictation is safe."), (FILLERS_ONLY, ""),
    ({"status": "error", "error": "boom"}, "")])
@pytest.mark.parametrize("the_one_before", [OK, None])
def test_of_a_dictation_that_is_still_transcribed_only_that_is_said(the_one_before, record, then):
    """The hang is known after three seconds. A long dictation takes longer than that, and can fail
    then."""
    st = ready_state()
    if the_one_before is not None:
        st.observe_record(the_one_before)
    st.observe_session(PROCESSING)
    st.observe_microphone(True)
    snap = st.snapshot()
    assert snap.status_line == STUCK_LINE
    assert snap.stuck.more == ("Sayso can't hear you. Your last dictation is still being "
                               "transcribed.")
    assert "safe" not in snap.stuck.help
    st.observe_record(record)           # the record comes before the session is idle again
    st.observe_microphone(True)
    st.observe_session(IDLE)
    st.observe_microphone(True)
    assert st.snapshot().stuck.more == "Sayso can't hear you." + then
    assert st.snapshot().stuck is not snap.stuck            # so the bar shows it


NO_SOUND_LINE = "No sound from the microphone"


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("before", [None, OK, {"status": "error", "error": "boom"}])
def test_once_macos_lets_go_a_refused_press_is_said_like_one_that_heard_nothing(known, before):
    """The person heard the error sound and talked in vain. That macOS had the microphone is over,
    and "Ready" alone would leave open why nothing came of it."""
    st = ready_state()
    if before is not None:
        st.observe_record(before)
    if known:
        st.observe_microphone(True)
    st.observe_record(REFUSED_PRESS)
    assert st.snapshot().status_line == STUCK_LINE
    st.observe_microphone(False)
    snap = st.snapshot()
    assert (snap.stuck, snap.status_line, snap.icon) == (None, NO_SOUND_LINE, ICON_ERROR)
    assert snap.error.kind == "mic_no_sound" and not snap.error_stopped
    assert (snap.last_error is None) is (before is None or before is OK)    # that is another matter
    st.observe_microphone(False)
    assert st.snapshot().error is snap.error                # the ticks keep it
    st.observe_session(RECORDING)
    st.observe_session(IDLE)
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."


@pytest.mark.parametrize("newer", [
    lambda st: (st.observe_session(RECORDING), st.observe_session(IDLE)),
    lambda st: st.observe_record(OK), lambda st: st.observe_record({"status": "empty"}),
    lambda st: st.clear_error(), lambda st: (st.stopped(), st.starting(), st.ready())])
def test_what_comes_after_a_refused_press_is_newer_than_that(newer):
    st = ready_state()
    st.observe_record(REFUSED_PRESS)
    newer(st)
    st.observe_microphone(True)
    st.observe_microphone(False)
    assert st.snapshot().error is None and st.snapshot().icon == ICON_IDLE


def test_a_refused_press_is_said_once_when_macos_lets_go():
    st = ready_state()
    st.observe_record(REFUSED_PRESS)
    st.observe_microphone(False)
    assert st.snapshot().error.kind == "mic_no_sound"
    st.fail(make_error("dictionary_unreadable"))            # a newer problem stays
    st.observe_microphone(False)
    assert st.snapshot().error.kind == "dictionary_unreadable"


def test_a_refused_press_never_takes_the_place_of_why_sayso_does_not_run():
    st = ready_state()
    st.observe_microphone(True)
    st.observe_record(REFUSED_PRESS)
    st.fail("boom", engine_stopped=True)
    why = st.snapshot().error
    st.observe_microphone(False)
    assert st.snapshot().error is why and st.snapshot().error_stopped


@pytest.mark.parametrize("before", [OK, {"status": "error", "error": "boom"}])
def test_esc_before_any_sound_is_no_dictation(before):
    """A press that waits for the microphone, taken back. Nothing was recorded since the last
    dictation, so what is said about that one stays true."""
    st = ready_state()
    st.observe_record(before)
    failures, result = st.failure_count(), st.result()[0]
    st.observe_record({"status": "cancelled", "audio_s": 0.0})
    st.observe_microphone(True)
    assert ("Your last dictation is safe." in st.snapshot().stuck.more) is (before is OK)
    assert (st.failure_count(), st.result()[0]) == (failures, result)
    st.observe_record({"status": "cancelled", "audio_s": 1.2})      # somebody spoke in this one
    st.observe_microphone(True)
    assert "safe" not in st.snapshot().stuck.more


def test_a_dictation_that_fails_after_a_new_start_is_not_why_sayso_does_not_run():
    st = ready_state()
    st.fail("boom", engine_stopped=True)
    st.starting()
    st.ready()
    st.observe_record({"status": "error", "error": "boom"})
    assert not st.snapshot().error_stopped
    st.observe_record(OK)
    assert st.snapshot().error is None


def test_a_stuck_microphone_stands_before_another_problem_and_does_not_take_its_place():
    st = ready_state()
    st.observe_record({"status": "error", "error": "MemoryError: out of memory"})
    st.observe_microphone(True)
    snap = st.snapshot()
    assert snap.status_line == STUCK_LINE and snap.error.kind == "out_of_memory"
    st.observe_microphone(False)
    assert st.snapshot().status_line == "Your Mac is low on memory"


def test_a_new_recording_does_not_take_a_stuck_microphone_away():
    """The session says RECORDING for a moment, right before the press is refused."""
    st = ready_state()
    st.observe_microphone(True)
    st.observe_session(RECORDING)
    assert st.snapshot().stuck is not None
    assert (st.snapshot().icon, st.snapshot().status_line) == (ICON_ERROR, STUCK_LINE)


@pytest.mark.parametrize("phase", ["needs_setup", "starting", "stopped"])
def test_a_stuck_microphone_is_not_said_while_sayso_does_not_run(phase):
    """The menu then says why it does not run, with the button for that. It is said as soon as
    Sayso is ready."""
    st = ready_state()
    st.observe_microphone(True)
    getattr(st, phase)()
    assert st.snapshot().stuck is None and st.snapshot().status_line != STUCK_LINE
    st.ready()
    st.observe_microphone(True)
    assert st.snapshot().status_line == STUCK_LINE


# ---- restarting ---------------------------------------------------------------------------------

def test_while_sayso_restarts_it_says_so_and_nothing_else():
    st = ready_state()
    st.observe_record({"status": "error", "error": "boom"})
    st.observe_microphone(True)
    st.restarting(True)
    st.observe_microphone(True)
    st.observe_record(REFUSED_PRESS)
    for session_state in (PROCESSING, IDLE):
        st.observe_session(session_state)
        snap = st.snapshot()
        assert (snap.icon, snap.status_line) == (ICON_WORKING, "Restarting…")
        assert (snap.phase, snap.error, snap.stuck) == ("restarting", None, None)


@pytest.mark.parametrize("record, goes_on", [
    (OK, True), (FILLERS_ONLY, True), (REFUSED_PRESS, True), ({"status": "empty"}, True),
    ({"status": "ok", "refined": "Kal.", "injected": False, "code": "copied_limited"}, True),
    ({"status": "cancelled"}, True), ({"status": "busy", "code": "busy"}, True),
    ({"status": "error", "error": "MemoryError: out of memory"}, False),
    ({"status": "low_confidence", "injected": False, "raw": "kal"}, False),    # it was not pasted
])
def test_a_restart_goes_on_only_when_no_words_are_lost(record, goes_on):
    """`Restart` waits for the dictation and asks then. The state does its part in one step with the
    record, so that the menu and the bar see why at once."""
    st = ready_state()
    st.observe_session(PROCESSING)
    st.observe_microphone(True)
    st.restarting(True)
    before = st.failure_count()
    st.observe_record(record)
    snap = st.snapshot()
    assert snap.phase == ("restarting" if goes_on else "ready")
    assert st.failure_count() == before + (not goes_on)
    assert (snap.stuck is None) is goes_on
    if record["status"] == "error" and not goes_on:
        assert snap.error.title == "Your Mac is low on memory" and snap.last_error is snap.error


COPIED = {"status": "ok", "refined": "Kal.", "injected": True, "code": "copied_no_field"}
UNSURE = {"status": "low_confidence", "injected": False, "raw": "kal"}
UNSURE_LINE = "Sayso was not sure what you said. Nothing was pasted."
NO_SPEECH_LINE = "No speech detected. Nothing was pasted."


@pytest.mark.parametrize("press", [REFUSED_PRESS, {"status": "busy", "code": "busy"},
                                   {"status": "cancelled", "audio_s": 0.0}])
def test_a_press_while_sayso_restarts_changes_nothing(press):
    """What came of the dictation is on show, and the restart gives the person the time to read
    it."""
    clock = Clock()
    st = AppState("Fn", clock=clock)
    st.ready()
    st.observe_microphone(True)
    st.restarting(True)
    st.observe_record(COPIED)
    clock.now += 1
    outcome, result, snap = st.outcome(), st.result(), st.snapshot()
    st.observe_record(press)
    assert (st.outcome(), st.result(), st.snapshot()) == (outcome, result, snap)
    assert result == (outcome, 1)
    st.restarting(False)                                    # and nothing of it comes up later
    st.observe_microphone(False)
    assert st.snapshot().status_line == "Copied. Press Command-V to paste."


@pytest.mark.parametrize("record, line", [
    (COPIED, "Copied. Press Command-V to paste."),
    ({**COPIED, "injected": False, "code": "copied_limited"}, "Copied. Press Command-V to paste."),
    ({"status": "empty"}, NO_SPEECH_LINE), (FILLERS_ONLY, "Restarting…"), (OK, "Restarting…")])
def test_while_a_restart_lets_a_line_be_read_the_menu_says_it_too(record, line):
    """Without the recording bar the menu is the only place for it."""
    st = ready_state()
    st.restarting(True)
    st.observe_record(record)
    assert st.snapshot().status_line == "Restarting…"
    st.lets_read(True)
    assert (st.snapshot().status_line, st.snapshot().icon) == (line, ICON_WORKING)
    st.lets_read(False)
    assert st.snapshot().status_line == "Restarting…"
    st.lets_read(True)
    st.restarting(False)
    st.restarting(True)
    assert st.snapshot().status_line == "Restarting…"       # the next one begins anew


def test_what_was_too_unsure_to_paste_changes_nothing_in_the_menu_without_a_stuck_microphone():
    st = ready_state()
    st.observe_record(UNSURE)
    for stuck in (True, False):
        st.observe_microphone(stuck)
    assert st.snapshot().status_line == "Ready. Hold Fn to talk." and not st.snapshot().notice


PRESSES = [lambda st: st.observe_record(REFUSED_PRESS), lambda st: st.observe_record(
    {"status": "cancelled", "audio_s": 0.0}), lambda st: st.observe_session(RECORDING)]


@pytest.mark.parametrize("record, line", [
    (COPIED, "Copied. Press Command-V to paste."), ({"status": "empty"}, NO_SPEECH_LINE),
    (UNSURE, UNSURE_LINE), (OK, ""), (FILLERS_ONLY, ""),
    ({"status": "error", "error": "boom"}, ""), ({"status": "cancelled", "audio_s": 1.2}, "")])
def test_what_came_of_the_last_dictation_is_known_until_there_is_a_newer_one(record, line):
    """For the menu, beside a stuck microphone: no press gets any further then."""
    st = ready_state()
    st.observe_record(record)
    known = st.snapshot().last_error, st.snapshot().last_line
    assert known == (st.snapshot().error, line) and (known[0] is None) is (
        record["status"] != "error")
    for press in PRESSES:
        press(st)
        assert (st.snapshot().last_error, st.snapshot().last_line) == known
    st.observe_record({**COPIED, "injected": False, "code": "copied_limited"})
    assert st.snapshot().last_error.kind == "paste_limited" and st.snapshot().last_line
    st.observe_access("full")               # which is over: the words are still on the clipboard
    assert st.snapshot().last_error is None and st.snapshot().last_line
    st.observe_record(OK)
    assert (st.snapshot().last_error, st.snapshot().last_line) == (None, "")


@pytest.mark.parametrize("over", [lambda st: (st.stopped(), st.starting(), st.ready()),
                                  lambda st: st.clear_error()])
def test_a_new_start_forgets_what_failed_before_it(over):
    st = ready_state()
    st.observe_record({"status": "error", "error": "boom"})
    over(st)
    assert st.snapshot().last_error is None


@pytest.mark.parametrize("stuck", [True, False])
def test_a_restart_that_is_called_off_for_that_has_its_line(stuck):
    """Also when macOS let go of the microphone while the restart waited."""
    st = ready_state()
    st.observe_microphone(True)
    st.restarting(True)
    st.observe_microphone(stuck)
    st.observe_record(UNSURE)
    assert st.snapshot().status_line == (STUCK_LINE if stuck else UNSURE_LINE)
    assert st.snapshot().last_line == UNSURE_LINE
    st.observe_session(RECORDING)
    st.observe_session(IDLE)
    st.observe_microphone(False)
    assert st.snapshot().status_line == "Ready. Hold Fn to talk."


def test_a_failure_is_new_for_two_seconds():
    clock = Clock()
    st = AppState("Fn", clock=clock)
    st.ready()
    assert not st.failed_just_now()
    for lost in ({"status": "error", "error": "boom"}, UNSURE):
        st.observe_record(lost)
        clock.now += 1.9
        st.observe_record(REFUSED_PRESS)
        assert st.failed_just_now()
        clock.now += 0.2
        assert not st.failed_just_now()
    st.observe_record(UNSURE)
    st.observe_record(OK)                                   # and a later one makes it old at once
    assert not st.failed_just_now()


def test_why_a_click_does_nothing_is_said_also_when_macos_lets_go_at_that_moment():
    st = ready_state()
    st.observe_microphone(True)
    st.observe_record(UNSURE)
    assert st.failed_just_now()
    st.observe_microphone(False)
    assert st.snapshot().status_line == UNSURE_LINE


@pytest.mark.parametrize("over", [
    lambda st: st.observe_session(IDLE), lambda st: st.observe_record(OK),
    lambda st: st.observe_record({"status": "error", "error": "boom"})])
def test_after_a_wait_in_vain_the_message_says_what_the_next_click_does(over):
    st = ready_state()
    st.observe_session(PROCESSING)
    st.observe_microphone(True)
    plain = st.snapshot().stuck
    st.restarting(True)
    st.waited_in_vain()
    st.restarting(False)
    st.observe_session(PROCESSING)
    st.observe_microphone(True)
    again = st.snapshot().stuck
    assert again.more == plain.more + "\nClick Restart Sayso again to restart without it."
    assert again.help == (
        "macOS did not let go of the microphone, so Sayso can't hear you. Your last dictation is "
        "still being transcribed. Choose Restart Sayso in the Sayso menu again to restart without "
        "it.")
    assert st.gave_up()
    over(st)                                                # it is about that dictation alone
    assert not st.gave_up()
    st.observe_session(PROCESSING)
    st.observe_microphone(True)
    assert st.snapshot().stuck == plain


def test_a_dictation_that_the_person_gave_up_calls_no_restart_off():
    st = ready_state()
    st.observe_session(PROCESSING)
    st.observe_microphone(True)
    st.waited_in_vain()
    st.restarting(True)
    st.observe_record({"status": "error", "error": "boom"})
    assert st.snapshot().status_line == "Restarting…"


def test_a_restart_that_is_called_off_brings_back_what_was_there_before_the_click():
    """The shortcut's listener ended by itself while the menu was open. Sayso is not ready then."""
    st = ready_state()
    st.stopped()
    st.restarting(True)
    st.observe_record({"status": "error", "error": "MemoryError: out of memory"})
    assert st.snapshot().phase == "stopped"
    assert st.snapshot().error.title == "Your Mac is low on memory"


def test_the_state_knows_how_long_ago_the_last_result_came():
    from sayso import original

    clock = Clock()
    st = AppState("Fn", clock=clock)
    st.ready()
    paste = st.observe_paste(asking=True)
    clock.now += 5
    st.observe_record(OK)
    clock.now += 3
    assert st.result()[1] == 3
    st.observe_paste_app(paste, 11)                         # no new result
    for press in ({"status": "busy", "code": "busy"}, REFUSED_PRESS,
                  {"status": "cancelled", "audio_s": 0.0}):
        st.observe_record(press)
        assert st.result()[1] == 3 and st.result()[0].status == "ok"
    for come in (original.SWAPPED, original.COPIED, original.NO_ORIGINAL):
        st.observe_use_original(come)
        clock.now += 1
        assert st.result() == (st.outcome(), 1)


def test_only_what_the_last_dictation_failed_with_is_told_apart():
    st = ready_state()
    st.fail("Error querying device -1")                     # not from a dictation
    assert st.snapshot().error is not None and st.snapshot().last_error is None
    st.observe_record({"status": "error", "error": "boom"})
    failed = st.snapshot().error
    st.fail("Error querying device -1")
    assert st.snapshot().error is not failed and st.snapshot().last_error is failed


def test_a_restart_that_cannot_be_done_leaves_everything_as_it_was():
    st = ready_state()
    st.observe_microphone(True)
    st.restarting(True)
    st.restarting(False)
    assert st.snapshot().phase == "ready" and st.snapshot().status_line == STUCK_LINE
    st.stopped()                        # clicked in a menu that was open when Sayso ended
    st.restarting(True)
    st.restarting(False)
    assert st.snapshot().phase == "stopped"


@pytest.mark.parametrize("on", [True, False])
def test_sayso_that_ended_meanwhile_stays_ended(on):
    """The shortcut's listener ended by itself while Sayso waited for a dictation."""
    st = ready_state()
    st.restarting(True)
    st.stopped()
    if on:
        st.restarting(False)
    assert st.snapshot().phase == "stopped"


def test_a_wait_in_vain_says_nothing_of_a_microphone_that_works_again():
    st = ready_state()
    st.observe_microphone(True)
    st.observe_session("PROCESSING")
    st.observe_microphone(False)
    st.waited_in_vain()
    assert st.snapshot().stuck is None


def test_asking_whether_it_failed_just_now_brings_no_older_line_back():
    st = ready_state()
    st.observe_record({"status": "ok", "refined": "Kal milte hain.", "injected": True,
                       "code": "copied_no_field"})
    st.observe_microphone(True)
    st.observe_session("RECORDING")
    st.observe_record({"status": "error", "code": "mic_stuck", "error": "-"})
    st.observe_session("IDLE")
    before = st.snapshot().notice
    assert not st.failed_just_now()
    assert st.snapshot().notice == before


def test_another_problem_that_is_over_leaves_the_press_that_heard_nothing():
    st = ready_state()
    st.observe_microphone(True)
    st.observe_record({"status": "error", "code": "mic_stuck", "error": "-"})
    st.clear_error("dictionary_unreadable")
    st.observe_microphone(False)
    assert st.snapshot().error.title == "No sound from the microphone"


def test_what_came_of_a_dictation_is_old_once_a_later_recording_heard_something():
    now = [100.0]
    st = ready_state()
    st._clock = lambda: now[0]
    st.observe_record({"status": "error", "error": "boom"})
    st.observe_microphone(True, heard_at=99.0)      # the dictation itself
    assert st.snapshot().last_error is not None
    st.observe_microphone(True, heard_at=130.0)
    assert st.snapshot().last_error is None and st.snapshot().last_line == ""


COPIED = {"status": "ok", "refined": "Kal milte hain.", "injected": True, "code": "copied_no_field"}
COPIED_LINE = "Copied. Press Command-V to paste."


def taken_back(st):
    """A press that waits for the microphone, and Esc."""
    st.observe_session(RECORDING)
    st.observe_record({"status": "cancelled", "audio_s": 0.0})
    st.observe_session(IDLE)


def test_words_on_the_clipboard_stay_in_the_menu_beside_a_microphone_that_a_test_of_it_kept():
    """Test Microphone hears something too, but it is no dictation: nothing took the words away."""
    now = [100.0]
    st = ready_state()
    st._clock = lambda: now[0]
    st.observe_record(COPIED)
    st.observe_microphone(True, heard_at=130.0)
    assert st.snapshot().beside_stuck == (None, COPIED_LINE)


def test_use_original_is_the_last_thing_said_of_a_dictation_also_after_a_press():
    st = ready_state()
    st.observe_record({"status": "low_confidence", "injected": False, "raw": "kal"})
    st.observe_microphone(True)
    st.observe_use_original(original.COPIED, 1, notice=COPIED_LINE)
    taken_back(st)
    assert st.snapshot().beside_stuck == (None, COPIED_LINE)


def test_words_on_the_clipboard_are_still_there_after_a_new_start():
    st = ready_state()
    st.observe_record(COPIED)
    st.observe_microphone(True)
    taken_back(st)
    st.starting()
    st.ready()
    assert st.snapshot().beside_stuck == (None, COPIED_LINE)


def test_below_missing_access_a_line_for_a_moment_comes_before_an_older_failure(macos):
    macos(27, 3)
    st = ready_state()
    st.observe_microphone(True)
    st.observe_record({"status": "error", "error": "boom"})
    taken_back(st)
    st.observe_access(access.MISSING)
    problem, line = st.snapshot().beside_stuck
    assert (problem.title, line) == (NO_ACCESS, "Something went wrong")
    st.observe_use_original(PASTE_BUSY, notice="A dictation is in progress.")
    assert st.snapshot().beside_stuck == (problem, "A dictation is in progress.")


def test_beside_the_message_a_press_that_heard_nothing_is_named_once():
    """Two such presses, and the second one was refused: one reason from two places."""
    st = AppState("Fn")
    st.ready()
    st.observe_record({"status": "error", "code": "mic_no_sound", "error": "whatever"})
    st.observe_session(RECORDING)
    st.observe_session(IDLE)
    st.observe_microphone(True)
    st.observe_record(REFUSED_PRESS)
    st.observe_microphone(False)
    st.observe_microphone(True)
    why, line = st.snapshot().beside_stuck
    assert why.kind == "mic_no_sound" and line == ""
