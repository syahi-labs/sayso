import threading
import time

import numpy as np
import pytest
from fakes import (
    FakeHistory,
    FakeInjector,
    FakeRecorder,
    FakeRefiner,
    FakeSounds,
    FakeTranscriber,
    StalledRecorder,
    build,
    with_own_server,
)

from sayso.config import Config, load_config
from sayso.recorder import Recorder
from sayso.session import LAST_SOUND_WAIT_S, MIC_NO_SOUND_HINT, MIC_STALL_HINT, Session
from sayso.stt.base import Transcript

READY_S = Config().audio.stall_seconds   # how long a press waits for the first block


def test_two_toggles_run_the_pipeline_and_paste_normalised_text():
    s, p = build()
    assert s.state == "IDLE"
    s.toggle()
    assert s.state == "RECORDING" and p["recorder"].started == 1
    s.toggle()
    assert s.state == "IDLE"
    assert p["injector"].texts == ["Hello there."]
    assert p["sounds"].events == ["start", "stop", "done"]
    rec = p["history"].records[0]
    assert rec["raw"] == "um hello there" and rec["refined"] == "Hello there."
    assert rec["stt_backend"] == "fake-stt" and rec["refine_backend"] == "fake-ref"
    assert rec["status"] == "ok" and rec["audio_s"] == 2.0
    assert set(rec["latency_ms"]) == {"stt", "refine", "inject", "total", "keyup_to_paste"}
    assert "live" not in rec   # transcribe while talking is off by default
    assert "avg_logprob" not in rec and "no_speech_prob" not in rec
    assert rec["injected"] is True


def test_wait_idle_returns_promptly_once_the_worker_finishes():
    """wait_idle must return as soon as the worker's own finally notifies it, not sit out its
    full timeout regardless of when PROCESSING actually cleared. Uses a real background thread
    (not build()'s synchronous run_async) and a transcriber slow enough to make PROCESSING
    genuinely still be true when wait_idle is first called."""
    class SlowTranscriber:
        name = "fake"
        last_reason = ""

        def transcribe(self, audio, sr, language):
            time.sleep(0.2)
            return Transcript("hello there", "en", len(audio) / sr, "fake")

        def warmup(self):
            return 0.0

    s = Session(Config(), FakeRecorder(np.ones(16000, dtype=np.float32) * 0.01),
               SlowTranscriber(), FakeRefiner(), FakeInjector(), FakeHistory(), FakeSounds())
    s.start_recording()
    s.stop_recording()
    assert s.state == "PROCESSING"

    t0 = time.perf_counter()
    result = s.wait_idle(5.0)
    elapsed = time.perf_counter() - t0

    assert result is True
    assert elapsed < 1.0  # well under the 5s timeout: returned as soon as notified, not polled


def test_close_before_processing_finishes_skips_the_paste_but_keeps_the_history():
    """The safety decision this pins: a Ctrl+C landing while a dictation is still being
    transcribed and refined must not let its text reach the paste once processing catches up,
    because it would land in whatever has focus (a shell, among other things, where multi-line
    text can execute rather than merely appear). The record, and the text it produced, is still
    worth keeping."""
    s, p = build()
    s.close()  # stands in for shutdown() calling this mid-dictation, from another thread
    s.toggle(); s.toggle()  # build()'s run_async is synchronous, so this still runs to completion
    assert p["injector"].texts == []  # never pasted
    rec = p["history"].records[0]
    assert rec["status"] == "ok"
    assert rec["refined"] == "Hello there."  # the text was still produced
    assert rec["inject_skipped"] == "shutdown"
    assert rec["injected"] is False
    assert "inject" not in rec["latency_ms"]  # no paste means no paste latency to report


def test_close_arriving_mid_inject_lets_the_paste_finish_but_nothing_starts_after():
    """The exact rule (not "never pasted" -- that would be false): a paste already in progress
    when close() is called completes; nothing new starts once close() has returned. Uses a
    real background thread and a slow injector so close() genuinely has to wait for the
    in-progress inject() call to finish, proving _inject_lock actually serializes the two
    rather than leaving a race window."""
    inject_started = threading.Event()
    release_inject = threading.Event()

    class SlowInjector:
        def __init__(self):
            self.texts = []

        def inject(self, text):
            inject_started.set()
            release_inject.wait(2.0)
            self.texts.append(text)

    parts = dict(recorder=FakeRecorder(np.ones(16000, dtype=np.float32) * 0.01),
                transcriber=FakeTranscriber(), refiner=FakeRefiner(), injector=SlowInjector(),
                history=FakeHistory(), sounds=FakeSounds())
    s = Session(Config(), **parts)  # real run_async: a real background worker thread
    s.start_recording()
    s.stop_recording()

    assert inject_started.wait(2.0), "worker never reached inject()"

    close_done = threading.Event()

    def do_close():
        s.close()
        close_done.set()

    closer = threading.Thread(target=do_close)
    closer.start()
    time.sleep(0.1)
    assert not close_done.is_set(), "close() must block while a paste is already in progress"

    release_inject.set()  # let the in-progress paste finish
    closer.join(2.0)

    assert close_done.is_set()
    assert parts["injector"].texts == ["Hello there."]  # the in-progress paste DID complete
    assert s._closing is True  # and nothing after this point will ever paste again


def test_explicit_start_and_stop_methods():
    s, p = build()
    s.start_recording()
    assert s.state == "RECORDING"
    s.start_recording()  # already recording: no-op
    assert p["recorder"].started == 1
    s.stop_recording()
    assert s.state == "IDLE" and p["injector"].texts == ["Hello there."]
    s.stop_recording()  # idle: no-op, nothing appended
    assert len(p["history"].records) == 1


def test_stt_language_comes_from_config(tmp_path):
    s, p = build(cfg=load_config(tmp_path / "none.toml", overrides={"stt.language": "en"}))
    s.toggle(); s.toggle()
    assert p["transcriber"].calls == ["en"]
    assert p["refiner"].modes == ["clean"]


def test_short_audio_is_empty_no_paste():
    s, p = build(audio_seconds=0.2)
    s.toggle(); s.toggle()
    assert p["injector"].texts == []
    assert p["history"].records[0]["status"] == "empty"
    assert "error" not in p["sounds"].events          # no speech heard is not a failure


def test_empty_transcript_is_empty():
    s, p = build(transcriber=FakeTranscriber(text="   "))
    s.toggle(); s.toggle()
    assert p["injector"].texts == [] and p["history"].records[0]["status"] == "empty"
    assert "fallback_reason" not in p["history"].records[0]
    assert "error" not in p["sounds"].events


def test_prompt_echo_reason_is_recorded():
    s, p = build(transcriber=FakeTranscriber(text="", last_reason="prompt_echo"))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["status"] == "empty" and rec["fallback_reason"] == "prompt_echo"
    assert p["injector"].texts == []


def test_transcript_probabilities_are_recorded_when_present():
    s, p = build(transcriber=FakeTranscriber(avg_logprob=-0.31, no_speech_prob=0.07))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["avg_logprob"] == -0.31 and rec["no_speech_prob"] == 0.07


def test_refiner_fallback_pastes_raw_and_records_reason():
    s, p = build(refiner=FakeRefiner(fallback=True))
    s.toggle(); s.toggle()
    assert p["injector"].texts == ["um hello there"]
    rec = p["history"].records[0]
    assert rec["used_fallback"] is True and rec["fallback_reason"] == "boom"


def test_short_clean_transcript_skips_the_refiner():
    s, p = build(transcriber=FakeTranscriber(text="vendor से कोई mail आया?"))
    s.toggle(); s.toggle()
    assert p["refiner"].modes == []  # never called
    rec = p["history"].records[0]
    assert rec["refine_skipped"] == "short_clean"
    assert rec["latency_ms"]["refine"] == 0
    assert rec["used_fallback"] is False and rec["fallback_reason"] == ""  # key present, empty
    assert p["injector"].texts == ["vendor से कोई mail आया?"]
    assert rec["refined"] == "vendor से कोई mail आया?"


def test_a_long_transcript_still_calls_the_refiner():
    long_text = "supplier का कोई message आया इस बारे में मुझे पता नहीं चला अब तक"  # 14 tokens, over the default 8-word limit
    s, p = build(transcriber=FakeTranscriber(text=long_text))
    s.toggle(); s.toggle()
    assert p["refiner"].modes == ["clean"]
    rec = p["history"].records[0]
    assert "refine_skipped" not in rec
    assert p["injector"].texts == ["Hello there."]


def test_skip_short_words_zero_always_calls_the_refiner(tmp_path):
    cfg = load_config(tmp_path / "none.toml", overrides={"refine.skip_short_words": 0})
    s, p = build(cfg=cfg, transcriber=FakeTranscriber(text="vendor से कोई mail आया?"))
    s.toggle(); s.toggle()
    assert p["refiner"].modes == ["clean"]
    assert "refine_skipped" not in p["history"].records[0]


def test_toggle_during_processing_is_dropped_as_busy():
    calls = []

    def deferred(fn):
        calls.append(fn)  # do not run yet: simulates the worker thread still busy

    s, p = build()
    s.run_async = deferred
    s.toggle(); s.toggle()
    assert s.state == "PROCESSING"
    s.toggle()
    assert s.state == "PROCESSING"
    assert p["history"].records[-1] == {"status": "busy", "code": "busy"}
    assert p["sounds"].events[-1] == "busy"
    assert p["recorder"].started == 1          # nothing new was recorded
    calls[0]()
    assert s.state == "IDLE"


def test_exception_in_pipeline_returns_to_idle_with_error_record():
    class Bad(FakeTranscriber):
        def transcribe(self, *a):
            raise RuntimeError("model missing")

    s, p = build(transcriber=Bad())
    s.toggle(); s.toggle()
    assert s.state == "IDLE"
    rec = p["history"].records[0]
    assert rec["status"] == "error" and "model missing" in rec["error"]
    assert p["sounds"].events[-1] == "error"


def test_recorder_start_failure_stays_idle_and_never_raises():
    s, p = build(recorder=FakeRecorder(np.zeros(16000, dtype=np.float32), start_exc=RuntimeError("no mic")))
    s.toggle()  # must not raise into the hotkey listener
    assert s.state == "IDLE"
    rec = p["history"].records[0]
    assert rec["status"] == "error" and "no mic" in rec["error"]
    assert p["sounds"].events == ["error"]


def test_recorder_stop_failure_returns_to_idle_with_error():
    class BadStop(FakeRecorder):
        def stop(self):
            raise RuntimeError("stream gone")

    s, p = build(recorder=BadStop(np.zeros(16000, dtype=np.float32)))
    s.start_recording()
    s.stop_recording()
    assert s.state == "IDLE"
    assert p["history"].records[0]["status"] == "error"
    assert p["injector"].texts == []


def test_cancel_while_recording_discards_audio():
    s, p = build()
    s.start_recording()
    s.cancel()
    assert s.state == "IDLE"
    assert p["recorder"].stopped == 1
    assert p["injector"].texts == []
    assert p["history"].records == [{"status": "cancelled", "audio_s": 2.0}]
    assert p["sounds"].events == ["start", "error"]


def test_cancel_when_idle_or_processing_is_a_noop():
    s, p = build()
    s.cancel()
    assert p["history"].records == [] and s.state == "IDLE"
    calls = []
    s.run_async = calls.append
    s.toggle(); s.toggle()
    assert s.state == "PROCESSING"
    s.cancel()
    assert s.state == "PROCESSING" and p["history"].records == []
    calls[0]()
    assert s.state == "IDLE"


def test_recorder_limit_is_wired_to_stop_recording():
    s, p = build()
    assert p["recorder"].on_limit == s.stop_recording
    s.start_recording()
    p["recorder"].on_limit()
    assert s.state == "IDLE" and p["injector"].texts == ["Hello there."]


def test_on_record_sees_every_record_and_may_fail():
    seen = []

    def printer(rec):
        seen.append(rec["status"])
        raise RuntimeError("broken printer")

    s, p = build(on_record=printer)
    s.toggle(); s.toggle()
    s.run_async = lambda fn: None
    s.toggle(); s.toggle(); s.toggle()
    assert seen == ["ok", "busy"]
    assert [r["status"] for r in p["history"].records] == ["ok", "busy"]


def arm(session, recorder):
    """Run start_recording the way the dispatcher does and wait until the recording is armed.

    start_recording blocks until the first block lands, so the feeding has to happen from
    another thread; in production that thread is PortAudio's."""
    t = threading.Thread(target=session.start_recording, daemon=True)
    t.start()
    deadline = time.monotonic() + 2.0
    while not recorder.is_recording and time.monotonic() < deadline:
        time.sleep(0.005)
    assert recorder.is_recording, "start_recording never armed the recorder"
    return t


def test_real_recorder_cap_drives_the_pipeline_end_to_end():
    """A real Recorder on a FakeStream: the cap fires on_limit on its own thread, which stops the
    session, which runs the pipeline on the default daemon-thread run_async."""
    from test_recorder import make_factory

    streams = []
    recorder = Recorder(16000, max_seconds=1.0, stream_factory=make_factory(streams))
    finished = threading.Event()
    parts = dict(recorder=recorder, transcriber=FakeTranscriber(), refiner=FakeRefiner(),
                 injector=FakeInjector(), history=FakeHistory(), sounds=FakeSounds())
    s = Session(Config(), on_record=lambda rec: finished.set(), **parts)
    starting = arm(s, recorder)
    streams[0].feed(8000)  # the block start_recording is waiting on
    starting.join(2.0)
    assert s.state == "RECORDING"
    streams[0].feed(8000)  # 1.0 s reached: cap fires here
    streams[0].feed(8000)  # late block, dropped
    assert finished.wait(2.0), "pipeline did not finish after the cap"
    deadline = time.monotonic() + 1.0
    while s.state != "IDLE" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert s.state == "IDLE"
    assert not recorder.is_open                 # the cap's stop let the microphone go
    deadline = time.monotonic() + 2.0
    while not streams[0].closed and time.monotonic() < deadline:
        time.sleep(0.005)
    assert streams[0].closed and streams[0].stop_calls == 1
    assert parts["injector"].texts == ["Hello there."]
    rec = parts["history"].records[0]
    assert rec["status"] == "ok" and rec["audio_s"] == 1.0
    assert parts["sounds"].events == ["start", "stop", "done"]
    s.close()


def test_an_interrupted_recording_is_pasted_and_its_record_says_what_happened():
    s, p = build()
    s.toggle()
    p["recorder"].interrupted = "more"
    p["recorder"].on_limit()                    # what the recorder calls when it ends one itself
    assert s.state == "IDLE" and p["injector"].texts == ["Hello there."]
    rec = p["history"].records[0]
    assert rec["status"] == "ok" and rec["interrupted"] == "more" and "code" not in rec


@pytest.mark.parametrize("audio_seconds, text", [(0.05, "um hello there"), (2.0, "")])
def test_an_interrupted_recording_with_nothing_to_paste_says_so_too(audio_seconds, text):
    s, p = build(audio_seconds, transcriber=FakeTranscriber(text))
    s.toggle()
    p["recorder"].interrupted = "ended"
    s.toggle()                                  # the key was let go before it ended by itself
    rec = p["history"].records[0]
    assert rec["status"] == "empty" and rec["interrupted"] == "ended"


def test_nobody_reads_of_an_interruption_that_was_none_or_that_esc_threw_away():
    s, p = build()
    p["recorder"].interrupted = ""
    s.toggle(); s.toggle()
    s.toggle()
    p["recorder"].interrupted = "ended"
    s.cancel()
    assert [r["status"] for r in p["history"].records] == ["ok", "cancelled"]
    assert not any("interrupted" in r for r in p["history"].records)


def test_a_real_recorder_that_is_interrupted_drives_the_pipeline_end_to_end(monkeypatch):
    from sayso import recorder as shipped
    from test_recorder import make_factory

    monkeypatch.setattr(shipped, "ENDED_WAIT_S", 1.0)       # time for a busy Mac
    streams = []
    recorder = Recorder(16000, max_seconds=10.0, stream_factory=make_factory(streams))
    finished = threading.Event()
    parts = dict(recorder=recorder, transcriber=FakeTranscriber(), refiner=FakeRefiner(),
                 injector=FakeInjector(), history=FakeHistory(), sounds=FakeSounds())
    s = Session(Config(), on_record=lambda rec: finished.set(), **parts)
    starting = arm(s, recorder)
    streams[0].feed(8000)
    starting.join(2.0)
    streams[0].callback.interrupted("ended")
    streams[0].feed(8000)                       # a last block may still come
    assert finished.wait(5.0), "the recording did not end by itself"
    assert parts["injector"].texts == ["Hello there."]
    rec = parts["history"].records[0]
    assert (rec["status"], rec["audio_s"], rec["interrupted"]) == ("ok", 1.01, "ended")
    assert parts["sounds"].events == ["start", "stop", "done"]
    s.close()


class DeadStopCue(FakeSounds):
    """afplay is gone or the process is out of file descriptors when the stop cue fires."""

    def stop(self):
        super().stop()
        raise OSError(24, "Too many open files")


class DeadStartCue(FakeSounds):
    def start(self):
        super().start()
        raise OSError(24, "Too many open files")


def test_a_failing_stop_cue_still_processes_and_returns_to_idle():
    """The cue used to run between the flip to PROCESSING and the scheduling of the worker.
    A raise there left PROCESSING set with nobody to clear it, so every later press was
    ignored_toggle until Ctrl+C."""
    s, p = build(sounds=DeadStopCue())
    s.toggle(); s.toggle()
    assert s.state == "IDLE"
    assert p["injector"].texts == ["Hello there."]
    assert p["history"].records[0]["status"] == "ok"
    assert p["sounds"].events == ["start", "stop", "done"]


def test_a_failing_start_cue_leaves_the_recorder_stopped_and_the_state_idle():
    """A cue that raises after the recording is armed must not leave it armed: the mic would
    keep filling a buffer nobody is ever going to read."""
    s, p = build(sounds=DeadStartCue())
    s.toggle()  # must not raise into the hotkey listener
    assert s.state == "IDLE"
    assert p["recorder"].started == 1 and p["recorder"].stopped == 1
    assert p["history"].records[0]["status"] == "error"
    s.toggle()  # idle for real: the next press reaches the recorder rather than being a no-op
    assert p["recorder"].started == 2 and p["recorder"].stopped == 2


def test_a_failing_run_async_returns_to_idle_instead_of_wedging_processing():
    def cannot_schedule(fn):
        raise RuntimeError("can't start new thread")

    s, p = build()
    s.run_async = cannot_schedule
    s.toggle()
    s.toggle()  # must not raise, and must not leave PROCESSING owned by nobody
    assert s.state == "IDLE"
    assert p["history"].records[-1]["status"] == "error"
    s.run_async = lambda fn: fn()
    s.toggle(); s.toggle()
    assert p["injector"].texts == ["Hello there."]


class BrokenHistory:
    """History on a full or read-only disk: append does mkdir + os.open + write, any of which can fail."""

    def __init__(self):
        self.calls = 0

    def append(self, r):
        self.calls += 1
        raise OSError(28, "No space left on device")


class BrokenSounds(FakeSounds):
    """The error cue itself fails, so the recovery path of the recovery path is exercised."""

    def error(self):
        super().error()
        raise RuntimeError("afplay missing")


def test_history_write_failure_never_reaches_the_caller():
    s, p = build(history=BrokenHistory())
    s.toggle()
    s.toggle()  # must not raise into the hotkey listener
    assert s.state == "IDLE"
    assert p["injector"].texts == ["Hello there."]  # the paste still happened
    assert p["sounds"].events == ["start", "stop", "done"]
    assert p["history"].calls == 1


def test_failing_pipeline_with_failing_history_and_sounds_stays_silent(capsys):
    class Bad(FakeTranscriber):
        def transcribe(self, *a):
            raise RuntimeError("model missing")

    s, p = build(transcriber=Bad(), history=BrokenHistory(), sounds=BrokenSounds())
    s.toggle()
    s.toggle()  # the recovery path raises too; nothing may escape or print
    assert s.state == "IDLE"
    assert p["injector"].texts == []
    out = capsys.readouterr()
    assert out.err == "" and out.out == ""


def test_toggle_during_processing_with_broken_history_keeps_processing():
    calls = []
    s, p = build(history=BrokenHistory())
    s.run_async = calls.append
    s.toggle(); s.toggle()
    assert s.state == "PROCESSING"
    s.toggle()  # busy, and its history write fails
    assert s.state == "PROCESSING"  # the worker still owns the state
    calls[0]()
    assert s.state == "IDLE"


def test_guard_does_not_steal_the_processing_state():
    """Defence in depth: whatever fails inside a guarded method, PROCESSING belongs to the worker."""
    s, p = build()
    calls = []
    s.run_async = calls.append
    s.toggle(); s.toggle()
    assert s.state == "PROCESSING"

    def boom():
        raise RuntimeError("anything at all")

    s._guarded(boom)
    assert s.state == "PROCESSING"
    assert p["history"].records[-1]["status"] == "error"
    calls[0]()
    assert s.state == "IDLE"


def test_a_microphone_that_never_delivered_a_frame_reads_as_a_permission_error():
    """Whisper would only report an empty transcript, which reads like a bad take rather than
    a missing grant, and the state machine used to sit in RECORDING forever."""
    s, p = build(recorder=StalledRecorder(elapsed_seconds=3.0))
    s.start_recording()
    assert s.state == "RECORDING"
    s.stop_recording()
    assert s.state == "IDLE"
    rec = p["history"].records[0]
    assert rec["status"] == "error"
    assert rec["error"] == ("no audio from the microphone in 3.0s: "
                            "System Settings > Privacy & Security > Microphone, "
                            "allow your terminal app")
    assert p["sounds"].events == ["start", "error"]
    assert p["injector"].texts == []          # nothing was transcribed or pasted
    assert "latency_ms" not in rec


def test_the_stall_message_names_how_long_the_recording_ran():
    s, p = build(recorder=StalledRecorder(elapsed_seconds=2.5))
    s.toggle()
    s.toggle()
    assert p["history"].records[0]["error"] == MIC_STALL_HINT.format(seconds=2.5)


def test_a_short_press_on_a_dead_mic_does_not_wait_for_the_watchdog():
    """A push-to-talk tap with no Microphone grant used to print `[empty] nothing heard (0.0s
    of audio)`, which sends the user to look at their diction instead of at System Settings."""
    s, p = build(recorder=StalledRecorder(elapsed_seconds=0.8, seconds_recorded=0))
    s.start_recording()
    s.stop_recording()
    assert s.state == "IDLE"
    rec = p["history"].records[0]
    assert rec["status"] == "error"
    assert rec["error"] == MIC_STALL_HINT.format(seconds=0.8)  # the real open time, not 5.0
    assert p["sounds"].events == ["start", "error"]


def test_a_press_too_short_to_judge_is_still_just_empty():
    """Under half a second of open stream is a tap, not evidence of a broken microphone."""
    s, p = build(recorder=StalledRecorder(elapsed_seconds=0.2, seconds_recorded=0))
    s.start_recording()
    s.stop_recording()
    assert p["history"].records[0]["status"] == "empty"


def test_an_empty_recording_from_a_healthy_mic_is_still_just_empty():
    """Only a stalled recorder gets the permission line; a short take is not a broken mic."""
    s, p = build(audio_seconds=0.1)
    s.start_recording()
    s.stop_recording()
    assert p["history"].records[0]["status"] == "empty"


def test_real_recorder_whose_stream_stays_silent_reports_the_grant_end_to_end():
    """A real Recorder whose device opens and never delivers a block. The press itself reports
    the grant, and the stream it opened is let go again."""
    from test_recorder import make_factory, released

    streams = []
    recorder = Recorder(16000, max_seconds=60.0, stream_factory=make_factory(streams, autofeed=0))
    parts = dict(recorder=recorder, transcriber=FakeTranscriber(), refiner=FakeRefiner(),
                 injector=FakeInjector(), history=FakeHistory(), sounds=FakeSounds())
    cfg = load_config(None, overrides={"audio.stall_seconds": 0.2})
    s = Session(cfg, **parts)
    s.start_recording()
    assert s.state == "IDLE"
    rec = parts["history"].records[0]
    assert rec["status"] == "error" and rec["code"] == "mic_permission"
    assert rec["error"] == MIC_STALL_HINT.format(seconds=0.2)
    assert parts["sounds"].events == ["error"]    # no start cue: it would have been a lie
    assert parts["injector"].texts == []
    assert not recorder.is_recording and not recorder.is_open
    assert released(streams[0])


def test_real_recorder_opens_on_the_press_and_closes_after_the_dictation():
    """The microphone is open only while a dictation records: nothing before the press,
    nothing after the stop."""
    from test_recorder import make_factory, released

    streams = []
    recorder = Recorder(16000, max_seconds=60.0, stream_factory=make_factory(streams, autofeed=160))
    parts = dict(recorder=recorder, transcriber=FakeTranscriber(), refiner=FakeRefiner(),
                 injector=FakeInjector(), history=FakeHistory(), sounds=FakeSounds())
    s = Session(with_own_server(Config()), run_async=lambda fn: fn(), **parts)
    assert streams == []
    s.start_recording()
    assert recorder.is_open and parts["sounds"].events == ["start"]
    streams[0].feed(16000)
    s.stop_recording()
    assert not recorder.is_open and released(streams[0])
    rec = parts["history"].records[0]
    assert rec["status"] == "ok" and rec["audio_s"] == pytest.approx(1.01)
    assert set(rec["latency_ms"]) >= {"mic_open", "mic_first_frame", "stt", "total"}


# ---- the start cue means frames are flowing ----------------------------------------------------

def test_the_start_cue_waits_for_the_first_frame():
    """The chime fires on the first real input callback, not on the press. Ours
    used to fire the moment a stream object existed, which is why `aaj ka kya plan hai` came back
    as `प्लान है` -- the first three words were spoken into a stream with nothing in it yet."""
    s, p = build()
    s.start_recording()
    # One budget from the press: the wait gets what the (instant) open left of it, and the time
    # that a sound of the last moment needs to get here.
    [waited] = p["recorder"].ready_waits
    assert READY_S - 0.5 < waited - LAST_SOUND_WAIT_S <= READY_S
    assert p["sounds"].events == ["start"]


def test_the_ready_timeout_allows_a_bluetooth_headset_to_wake():
    """The stream opens on the press now, so the grace covers a device starting, not one
    buffer: a Bluetooth headset can take a second or two to switch profile."""
    assert READY_S == 3.0


def test_an_armed_recording_that_never_gets_a_frame_reports_the_grant_and_goes_idle():
    s, p = build(recorder=FakeRecorder(np.zeros(16000, dtype=np.float32), ready=False))
    s.start_recording()   # must not raise into the hotkey listener
    assert s.state == "IDLE"
    assert p["recorder"].stopped == 1          # disarmed, not left taping into the void
    assert p["sounds"].events == ["error"]     # and no start cue: it would have been a lie
    rec = p["history"].records[0]
    assert rec["status"] == "error" and rec["code"] == "mic_permission"
    assert rec["error"] == MIC_STALL_HINT.format(seconds=READY_S)
    assert p["injector"].texts == []


def test_a_silent_press_on_an_allowed_microphone_is_not_called_a_permission_problem():
    """macOS says the microphone is allowed, so a press that heard nothing is a device that has
    not woken up yet (or is muted), and the text says so instead of sending the user to the
    privacy settings."""
    s, p = build(recorder=FakeRecorder(np.zeros(16000, dtype=np.float32), ready=False))
    s.mic_status = lambda: "granted"
    s.start_recording()
    rec = p["history"].records[0]
    assert rec["status"] == "error" and rec["code"] == "mic_no_sound"
    assert rec["error"] == MIC_NO_SOUND_HINT.format(seconds=READY_S)
    assert "Privacy" not in rec["error"] and "no audio from the microphone" not in rec["error"]
    from sayso.app import errors
    assert errors.friendly_error(rec["error"]).kind != errors.MIC_PERMISSION


@pytest.mark.parametrize("grant", ["denied", "undetermined", "restricted", None])
def test_a_silent_press_without_a_known_grant_keeps_the_permission_hint(grant):
    s, p = build(recorder=FakeRecorder(np.zeros(16000, dtype=np.float32), ready=False))
    s.mic_status = lambda: grant
    s.start_recording()
    assert p["history"].records[0]["code"] == "mic_permission"


def test_a_grant_reader_that_raises_counts_as_unknown():
    s, p = build(recorder=FakeRecorder(np.zeros(16000, dtype=np.float32), ready=False))

    def boom():
        raise RuntimeError("AVFoundation")

    s.mic_status = boom
    s.start_recording()
    assert p["history"].records[0]["code"] == "mic_permission"


def test_a_dead_press_leaves_the_session_usable():
    recorder = FakeRecorder(np.zeros(32000, dtype=np.float32), ready=False)
    s, p = build(recorder=recorder)
    s.toggle()
    assert s.state == "IDLE"
    recorder.ready = True   # the device came back
    s.toggle(); s.toggle()
    assert p["injector"].texts == ["Hello there."]
    assert [r["status"] for r in p["history"].records] == ["error", "ok"]


def test_a_stop_while_the_start_is_still_waiting_for_a_frame_does_not_wedge_processing():
    """The dispatcher serialises presses, but a cap or an on_limit can arrive from its own
    thread while start_recording is still in wait_ready."""
    gate = threading.Event()
    entered = threading.Event()

    class SlowReady(FakeRecorder):
        def wait_ready(self, timeout):
            entered.set()
            try:
                gate.wait(30)             # held open until the test releases it
            finally:
                gate.set()
            return True

    s, p = build(recorder=SlowReady(np.zeros(32000, dtype=np.float32)))
    t = threading.Thread(target=s.start_recording, daemon=True)
    t.start()
    assert entered.wait(5), "start_recording never reached wait_ready"
    assert s.state == "RECORDING"
    s.stop_recording()          # the whole pipeline runs on this thread (run_async is inline)
    gate.set()
    t.join(2.0)
    assert s.state == "IDLE"
    assert p["injector"].texts == ["Hello there."]
    # No start cue at all: by the time the frame arrived the recording was already over.
    assert p["sounds"].events == ["stop", "done"]


# ---- close -------------------------------------------------------------------------------------

def test_close_hands_the_microphone_back():
    s, p = build()
    s.close()
    assert p["recorder"].closed == 1
    s.close()
    assert p["recorder"].closed == 2   # idempotent for the caller: shutdown may run twice


def test_close_swallows_a_recorder_that_refuses_to_close():
    class Wedged(FakeRecorder):
        def close(self):
            raise RuntimeError("PortAudio: stream is not stoppable")

    s, _ = build(recorder=Wedged(np.zeros(0, dtype=np.float32)))
    s.close()   # must not raise: the force-exit fallback is the guarantee, not this


# ---- the audio is kept beside the receipt -------------------------------------------------------

def test_a_dictation_records_the_path_of_its_own_audio():
    s, p = build()
    s.toggle(); s.toggle()
    assert p["history"].saved == [(32000, 16000)]
    assert p["history"].records[0]["audio_path"] == "recordings/take-1.wav"


def test_an_empty_take_is_saved_too():
    """These are the ones worth listening to: `[empty] nothing heard` with no wav is a dead end."""
    s, p = build(audio_seconds=0.2)
    s.toggle(); s.toggle()
    assert p["history"].records[0]["status"] == "empty"
    assert p["history"].records[0]["audio_path"] == "recordings/take-1.wav"
    assert p["history"].saved == [(3200, 16000)]


def test_a_failed_dictation_keeps_its_audio():
    class Bad(FakeTranscriber):
        def transcribe(self, *a):
            raise RuntimeError("model missing")

    s, p = build(transcriber=Bad())
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["status"] == "error" and rec["audio_path"] == "recordings/take-1.wav"


def test_a_dictation_whisper_cpp_fails_on_is_an_error_and_keeps_its_audio(monkeypatch, tmp_path):
    """whisper.cpp reports such a failure only in its return code: the words it decoded before
    it failed must not be pasted as the dictation. The person sees an error, and the recording
    is kept, so it can be used again, as after any other error."""
    from cpp_fakes import CppStandIn

    from sayso.app.errors import OTHER, record_error
    from sayso.stt import whispercpp

    monkeypatch.setattr(whispercpp, "speech_spans", lambda a: [{"start": 0, "end": len(a)}])
    c = CppStandIn(monkeypatch, tmp_path, script=[(2, -7)])
    t = whispercpp.WhisperCppTranscriber("medium-q5_0", "", 1, model_factory=lambda *a: c.engine)
    seconds = np.arange(2 * 16000, dtype=np.float32) / 16000
    audio = (0.3 * np.sin(2 * np.pi * 440 * seconds)).astype(np.float32)
    s, p = build(transcriber=t, recorder=FakeRecorder(audio))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert c.decodes == [-7] and len(c.texts[0].split()) == 2
    assert rec["status"] == "error" and rec["audio_path"] == "recordings/take-1.wav"
    assert rec["error"] == "WhisperCppFailed: whisper.cpp failed (code -7)"
    assert p["injector"].texts == [] and p["injector"].copied == [] and "raw" not in rec
    assert record_error(rec).kind == OTHER


def test_a_cancelled_recording_is_not_saved():
    s, p = build()
    s.start_recording()
    s.cancel()
    assert p["history"].saved == []
    assert p["history"].records == [{"status": "cancelled", "audio_s": 2.0}]


def test_a_dead_microphone_is_not_saved():
    s, p = build(recorder=StalledRecorder(elapsed_seconds=0.8))
    s.start_recording()
    s.stop_recording()
    assert p["history"].saved == []
    assert "audio_path" not in p["history"].records[0]


def test_save_audio_false_writes_nothing():
    """`once --file` already has the file; re-saving it under a new name is just clutter."""
    s, p = build()
    rec = s.process_audio(np.zeros(16000, dtype=np.float32), save_audio=False)
    assert p["history"].saved == [] and "audio_path" not in rec


def test_a_full_disk_costs_the_recording_not_the_dictation():
    s, p = build(history=FakeHistory(save_exc=OSError(28, "No space left on device")))
    s.toggle(); s.toggle()
    assert p["injector"].texts == ["Hello there."]
    rec = p["history"].records[0]
    assert rec["status"] == "ok" and "audio_path" not in rec


def test_a_history_without_retention_is_fine():
    class NoSave:
        def __init__(self):
            self.records = []

        def append(self, r):
            self.records.append(r)

    s, p = build(history=NoSave())
    s.toggle(); s.toggle()
    assert "audio_path" not in p["history"].records[0]


# ---- a transcriber that answered under a different name fell back ----------------------------

class FallenBackTranscriber:
    """What RemoteTranscriber looks like from the session's side after an outage: the
    configured name, but a Transcript stamped with the backend that actually answered."""

    name = "remote"

    def __init__(self, text="local text", reason="remote_unreachable:TimeoutError"):
        self.text, self.last_reason = text, reason

    def transcribe(self, audio, sr, language):
        return Transcript(self.text, "hi", len(audio) / sr, "whisper(fallback)")

    def warmup(self):
        return 0.0


def test_a_fallen_back_dictation_records_the_backend_that_answered():
    s, p = build(transcriber=FallenBackTranscriber())
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["status"] == "ok"
    assert rec["stt_backend"] == "whisper(fallback)"
    assert rec["stt_fallback_reason"] == "remote_unreachable:TimeoutError"
    # used_fallback is the refiner's flag. Overloading it would make a dead box read
    # as a dead clean-up server, and the terminal line would blame the wrong thing.
    assert rec["used_fallback"] is False and rec["fallback_reason"] == ""  # key present, empty


def test_a_healthy_remote_dictation_records_no_stt_fallback():
    class RemoteOk(FallenBackTranscriber):
        def transcribe(self, audio, sr, language):
            return Transcript(self.text, "hi", len(audio) / sr, "remote")

    s, p = build(transcriber=RemoteOk(reason=""))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["stt_backend"] == "remote" and "stt_fallback_reason" not in rec


def test_the_local_backend_never_grows_an_stt_fallback_field():
    s, p = build()
    s.toggle(); s.toggle()
    assert "stt_fallback_reason" not in p["history"].records[0]


# ---- the post-release buffer and the idle callback ---------------------------------------------


class FakeClock:
    """A clock that only moves when the fake sleep moves it. No test may wait on a real one."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_the_post_release_buffer_keeps_recording_in_25_ms_slices():
    """A push-to-talk release lands slightly before the last word is finished, so the recorder
    stays armed for the configured buffer. Sliced, never one long sleep: Esc must still land."""
    clock, slept = FakeClock(), []

    def sleep(seconds):
        slept.append(round(seconds, 6))
        clock.t += seconds

    s, p = build(clock=clock, sleep=sleep)
    s.start_recording()
    s.stop_recording(post_release_ms=100)
    assert slept == [0.025, 0.025, 0.025, 0.025]
    assert p["recorder"].stopped == 1          # stopped once, after the buffer
    assert s.state == "IDLE" and p["injector"].texts == ["Hello there."]


def test_esc_inside_the_post_release_buffer_abandons_it_within_one_slice():
    clock, slept, holder = FakeClock(), [], {}

    def sleep(seconds):
        slept.append(seconds)
        clock.t += seconds
        if len(slept) == 2:
            holder["s"].cancel()  # Esc, two slices into a 1000 ms buffer

    s, p = build(clock=clock, sleep=sleep)
    holder["s"] = s
    s.start_recording()
    s.stop_recording(post_release_ms=1000)
    assert len(slept) == 2                     # not the 40 slices the buffer asked for
    assert s.state == "IDLE"
    assert p["recorder"].stopped == 1          # the cancel stopped it; the buffer did not again
    assert p["injector"].texts == []           # and nothing was transcribed or pasted
    assert p["history"].records[-1]["status"] == "cancelled"


def catching_up(s, p, meanwhile=lambda: None):
    """Give the session's recorder a last bit of sound to wait for. Returns what happened, in order."""
    seen, stop = [], p["recorder"].stop

    def takes_the_lock(got):
        got.append(s._lock.acquire(timeout=5))
        if got[0]:
            s._lock.release()

    def catch_up(timeout):
        free = []                               # can anybody else take the session's lock?
        other = threading.Thread(target=takes_the_lock, args=(free,))
        other.start()
        other.join()
        seen.append(("wait", timeout, s.state, free))
        meanwhile()

    p["recorder"].catch_up = catch_up
    p["recorder"].stop = lambda: seen.append("stop") or stop()
    return seen


def test_a_stop_waits_for_the_last_sound_first():
    """What was said until the key came up, Done was clicked or the chord was tapped again."""
    s, p = build()
    for stop in (lambda: s.stop_recording(post_release_ms=0), s.toggle):
        seen = catching_up(s, p)
        s.start_recording()
        stop()
        assert seen == [("wait", LAST_SOUND_WAIT_S, "RECORDING", [True]), "stop"]
    assert p["injector"].texts == ["Hello there."] * 2


def test_the_last_sound_is_waited_for_after_the_post_release_buffer():
    clock = FakeClock()

    def sleep(seconds):
        clock.t += seconds
        seen.append("sleep")

    s, p = build(clock=clock, sleep=sleep)
    seen = catching_up(s, p)
    s.start_recording()
    s.stop_recording(post_release_ms=50)
    assert [step if isinstance(step, str) else step[0] for step in seen] == [
        "sleep", "sleep", "wait", "stop"]


def test_esc_does_not_wait_for_the_last_sound():
    s, p = build()
    seen = catching_up(s, p)
    s.start_recording()
    s.cancel()
    assert seen == ["stop"]


def test_esc_during_that_wait_abandons_the_recording():
    s, p = build()
    esc = []
    seen = catching_up(s, p, meanwhile=lambda: esc.append(1))
    s.start_recording()
    s.stop_recording(post_release_ms=0, should_abort=lambda: bool(esc))
    assert s.state == "RECORDING" and "stop" not in seen     # the queued Esc ends it, as above
    s.cancel()
    assert p["injector"].texts == [] and p["history"].records[-1]["status"] == "cancelled"


def test_a_cancel_during_that_wait_has_ended_the_recording():
    s, p = build()
    seen = catching_up(s, p, meanwhile=lambda: s.cancel())
    s.start_recording()
    s.stop_recording(post_release_ms=0)
    assert seen[1:] == ["stop"] and p["injector"].texts == []


def test_a_stop_with_no_buffer_never_sleeps():
    slept = []
    s, p = build(sleep=slept.append)
    s.start_recording()
    s.stop_recording()                         # the cap, Esc, toggle and a tap-to-stop
    assert slept == []
    s.start_recording()
    s.stop_recording(post_release_ms=0)        # and the default config value
    assert slept == []
    assert p["injector"].texts == ["Hello there.", "Hello there."]


def test_a_buffered_stop_while_not_recording_is_still_a_no_op():
    """The guard comes first: a buffer must never arm a recording that is already over, nor
    sleep 1.5 s before finding that out."""
    slept = []
    s, p = build(sleep=slept.append)
    s.stop_recording(post_release_ms=1500)
    assert slept == [] and p["recorder"].stopped == 0 and p["history"].records == []


def test_on_idle_fires_once_the_worker_has_put_the_session_back_to_idle():
    s, p = build()
    seen = []
    s.on_idle = lambda: seen.append(s.state)
    s.toggle()
    s.toggle()
    assert seen == ["IDLE"]


def test_on_idle_does_not_fire_for_a_cancel():
    """Cancel returns to IDLE from RECORDING, not from PROCESSING; there is no press to replay."""
    s, p = build()
    calls = []
    s.on_idle = lambda: calls.append(1)
    s.start_recording()
    s.cancel()
    assert calls == [] and s.state == "IDLE"


def test_a_failing_on_idle_never_costs_the_dictation():
    def boom():
        raise RuntimeError("no")

    s, p = build()
    s.on_idle = boom
    s.toggle()
    s.toggle()
    assert s.state == "IDLE" and p["injector"].texts == ["Hello there."]
    assert p["history"].records[0]["status"] == "ok"


def test_on_idle_fires_when_a_dead_microphone_ends_the_press():
    """Every way back to IDLE has to say so, or the hotkey binding goes on believing the
    recording this press started is still running."""
    s, p = build(recorder=FakeRecorder(np.zeros(16000, dtype=np.float32), ready=False))
    calls = []
    s.on_idle = lambda: calls.append(s.state)
    s.start_recording()
    assert s.state == "IDLE" and calls == ["IDLE"]


def test_on_idle_fires_when_the_stop_finds_a_silent_microphone():
    s, p = build(recorder=StalledRecorder(elapsed_seconds=0.8, seconds_recorded=0))
    calls = []
    s.on_idle = lambda: calls.append(s.state)
    s.start_recording()
    s.stop_recording()
    assert p["history"].records[-1]["status"] == "error"
    assert calls == ["IDLE"]                   # no worker ran, so this is the only announcement


def test_on_idle_fires_when_there_is_no_worker_to_run_the_pipeline():
    def no_thread(fn):
        raise RuntimeError("cannot start a thread")

    s, p = build()
    s.run_async = no_thread
    calls = []
    s.on_idle = lambda: calls.append(s.state)
    s.start_recording()
    s.stop_recording()
    assert s.state == "IDLE" and calls == ["IDLE"]  # once: _guarded's recovery owns it


def test_on_idle_fires_when_the_guard_recovers_a_failed_press():
    s, p = build(recorder=FakeRecorder(np.zeros(0, dtype=np.float32),
                                       start_exc=RuntimeError("PortAudio said no")))
    calls = []
    s.on_idle = lambda: calls.append(s.state)
    s.start_recording()
    assert s.state == "IDLE" and calls == ["IDLE"]


def test_the_post_release_buffer_gives_way_to_an_abort_signal():
    """Esc cannot reach the session through the dispatcher while this wait holds it, so the
    hotkey layer hands in a predicate instead."""
    clock, slept, aborted = FakeClock(), [], []

    def sleep(seconds):
        slept.append(seconds)
        clock.t += seconds

    s, p = build(clock=clock, sleep=sleep)
    s.start_recording()
    s.stop_recording(post_release_ms=1000, should_abort=lambda: len(slept) >= 2)
    assert len(slept) == 2
    assert s.state == "RECORDING"              # left armed on purpose: the canceller ends it
    assert p["recorder"].stopped == 0 and p["injector"].texts == []
    s.cancel()                                 # which is what the queued Esc job then does
    assert s.state == "IDLE" and p["history"].records[-1]["status"] == "cancelled"
    assert aborted == []


def test_a_server_finalized_transcript_is_pasted_without_a_local_refine():
    from sayso.stt.base import Transcript

    class ServerStt:
        name = "remote"
        last_reason = ""

        def transcribe(self, audio, sr, language):
            return Transcript("um hello there", "hi", 2.0, "remote", final_text="Hello there.",
                              used_fallback=False, refine_reason="", refine_skipped="",
                              refine_ms=210, refine_backend="ollama")

        def warmup(self):
            return 0.0

    s, p = build(transcriber=ServerStt())
    s.toggle(); s.toggle()
    rec = p["history"].records[-1]
    assert p["injector"].texts == ["Hello there."]
    assert rec["raw"] == "um hello there" and rec["refined"] == "Hello there."
    assert rec["refine_backend"] == "server:ollama" and rec["latency_ms"]["refine"] == 210
    assert rec["used_fallback"] is False and rec["fallback_reason"] == ""  # key present, empty
    assert "refine_skipped" not in rec
    assert p["refiner"].modes == []  # the local refiner never ran


def test_a_local_path_repetition_loop_trim_is_recorded_and_shown():
    """The transcriber's own raw text can loop even though the (fake) refiner faithfully
    returns something else entirely and never looks at it: the fact that finalize() trimmed a
    loop out of the raw input must still reach the history record (refine_reason,
    loop_trimmed) and the terminal line, regardless of what the refiner itself does with it.
    Confirmed this actually depends on the fix: removing the "rec["loop_trimmed"] = fin.
    loop_trimmed" assignment in session.py makes this test fail."""
    from sayso.cli import format_record

    text = ("start " + "loop loop loop loop loop loop "
           + "end so this stays long enough to actually reach the refiner and not be skipped")
    s, p = build(transcriber=FakeTranscriber(text=text))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["refine_reason"] == "repetition_loop"
    assert rec["loop_trimmed"] is True
    assert "loop:trimmed" in format_record(rec)


def test_a_server_side_repetition_loop_trim_is_recorded_and_shown_for_a_remote_dictation():
    """The bug this pins: a server-finalized (remote) dictation used to drop any refine reason
    that was not paired with used_fallback, so a repetition-loop trim that happened on the server,
    not on the Mac, never reached format_record's loop:trimmed tag at all. refine_reason is
    recorded regardless of used_fallback; fallback_reason stays reserved for an actual
    fallback, so it must NOT be set here."""
    from sayso.cli import format_record
    from sayso.stt.base import Transcript

    class ServerStt:
        name = "remote"
        last_reason = ""

        def transcribe(self, audio, sr, language):
            return Transcript("um loop loop loop loop loop loop", "hi", 2.0, "remote",
                              final_text="loop", used_fallback=False,
                              refine_reason="repetition_loop", refine_skipped="",
                              refine_ms=90, refine_backend="ollama", loop_trimmed=True)

        def warmup(self):
            return 0.0

    s, p = build(transcriber=ServerStt())
    s.toggle(); s.toggle()
    rec = p["history"].records[-1]
    assert rec["used_fallback"] is False
    assert rec["refine_reason"] == "repetition_loop"
    assert rec["fallback_reason"] == ""  # key present, empty: reserved for a real fallback
    assert rec["loop_trimmed"] is True
    assert "loop:trimmed" in format_record(rec)


def test_a_server_fallback_and_skip_are_recorded_like_local_ones():
    from sayso.cli import format_record
    from sayso.stt.base import Transcript

    class ServerStt:
        name = "remote"
        last_reason = ""

        def __init__(self, **kw):
            self.kw = kw

        def transcribe(self, audio, sr, language):
            return Transcript("raw words here", "hi", 2.0, "remote", final_text="raw words here", **self.kw)

        def warmup(self):
            return 0.0

    s, p = build(transcriber=ServerStt(used_fallback=True, refine_reason="word_drift", refine_backend="ollama"))
    s.toggle(); s.toggle()
    rec = p["history"].records[-1]
    assert rec["used_fallback"] is True and rec["fallback_reason"] == "word_drift"

    s, p = build(transcriber=ServerStt(refine_skipped="short_clean", refine_backend="ollama"))
    s.toggle(); s.toggle()
    rec = p["history"].records[-1]
    assert rec["refine_skipped"] == "short_clean" and rec["latency_ms"]["refine"] == 0

    # A server-side yield skip (the server's refiner gave way to another GPU job) reads the same
    # way: nothing here is specific to short_clean.
    s, p = build(transcriber=ServerStt(refine_skipped="yield:gpu_busy", refine_backend="ollama"))
    s.toggle(); s.toggle()
    rec = p["history"].records[-1]
    assert rec["refine_skipped"] == "yield:gpu_busy"
    assert "skip:yield:gpu_busy" in format_record(rec)


def test_an_implausible_rate_is_recorded_and_shown_but_the_text_is_unchanged():
    from sayso.cli import format_record

    text = "one two three four five six seven eight nine ten eleven twelve"  # 2 s clip: 6 words/s
    s, p = build(transcriber=FakeTranscriber(text=text), refiner=FakeRefiner(out=text))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["implausible_rate"] is True
    assert p["injector"].texts == [text]
    assert "rate:implausible" in format_record(rec)


def test_a_normal_rate_leaves_no_implausible_rate_key_on_the_record():
    s, p = build()
    s.toggle(); s.toggle()
    assert "implausible_rate" not in p["history"].records[0]


def test_a_rate_driven_collapse_is_recorded_and_shows_the_flag():
    from sayso.cli import format_record

    doubled = "The courier is running late. We can wait. The courier is running late. We can wait."
    once = "The courier is running late. We can wait."
    s, p = build(audio_seconds=2.58, transcriber=FakeTranscriber(text=doubled),
                 refiner=FakeRefiner(out=once))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["raw"] == doubled and p["injector"].texts == [once]
    assert rec["loop_trimmed"] is True
    assert rec["collapsed_implausible_rate"] is True
    assert rec["implausible_rate"] is True  # measured on the raw text, before the collapse
    assert "rate:implausible" in format_record(rec)


def test_a_chant_at_a_plausible_rate_is_pasted_whole():
    chant = "जय श्री राम जय श्री राम"
    s, p = build(audio_seconds=2.0, transcriber=FakeTranscriber(text=chant),
                 refiner=FakeRefiner(out=chant))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert p["injector"].texts == [chant]
    assert rec["loop_trimmed"] is False
    assert "collapsed_implausible_rate" not in rec and "implausible_rate" not in rec


class BusyRetryTranscriber:
    """Stands in for a RemoteTranscriber that exposes last_busy_retry."""

    name = "remote"
    last_reason = ""

    def __init__(self, retried):
        # Starts False and is set inside transcribe(), like the real RemoteTranscriber, so a
        # session that read the flag before the call would record False and fail.
        self.retried, self.last_busy_retry = retried, False

    def transcribe(self, audio, sr, language):
        self.last_busy_retry = self.retried
        return Transcript("hello there", "en", len(audio) / sr, "remote")

    def warmup(self):
        return 0.0


def test_a_busy_retry_is_recorded_in_history_as_a_bool():
    s, p = build(transcriber=BusyRetryTranscriber(True))
    s.toggle(); s.toggle()
    assert p["history"].records[0]["busy_retry"] is True


def test_a_remote_dictation_without_a_retry_records_busy_retry_false():
    s, p = build(transcriber=BusyRetryTranscriber(False))
    s.toggle(); s.toggle()
    assert p["history"].records[0]["busy_retry"] is False


def test_a_transcriber_without_the_attribute_grows_no_busy_retry_field():
    s, p = build()
    s.toggle(); s.toggle()
    assert "busy_retry" not in p["history"].records[0]


def test_a_busy_retry_is_recorded_on_the_error_record_when_the_transcribe_raises():
    """remote_fallback = false and the retry failed too: the transcribe raises, the dictation
    is an error record, and it must still say a busy retry happened."""
    class Raises(BusyRetryTranscriber):
        def transcribe(self, audio, sr, language):
            self.last_busy_retry = True
            raise RuntimeError("HTTPError")

    s, p = build(transcriber=Raises(True))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["status"] == "error" and rec["busy_retry"] is True
    assert p["injector"].texts == []


# ---- the wait-for-ready flag, and the confidence gate on a local fallback ----------------------

class ReadyWaitTranscriber(BusyRetryTranscriber):
    """Stands in for a RemoteTranscriber that exposes last_ready_wait."""

    def __init__(self, waited):
        super().__init__(False)
        self.waited, self.last_ready_wait = waited, False

    def transcribe(self, audio, sr, language):
        self.last_ready_wait = self.waited
        return super().transcribe(audio, sr, language)


def test_a_ready_wait_is_recorded_in_history_as_a_bool_and_never_as_text():
    s, p = build(transcriber=ReadyWaitTranscriber(True))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["ready_wait"] is True and rec["busy_retry"] is False


def test_a_dictation_that_did_not_wait_records_ready_wait_false():
    s, p = build(transcriber=ReadyWaitTranscriber(False))
    s.toggle(); s.toggle()
    assert p["history"].records[0]["ready_wait"] is False


def test_a_transcriber_without_the_ready_wait_attribute_grows_no_such_field():
    s, p = build()
    s.toggle(); s.toggle()
    assert "ready_wait" not in p["history"].records[0]


def test_a_ready_wait_is_recorded_on_the_error_record_when_the_transcribe_raises():
    class Raises(ReadyWaitTranscriber):
        def transcribe(self, audio, sr, language):
            self.last_ready_wait = True
            raise RuntimeError("HTTPError")

    s, p = build(transcriber=Raises(True))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["status"] == "error" and rec["ready_wait"] is True


class FallbackTranscriber:
    """Answers the way a RemoteTranscriber does when the server was down: under the fallback's
    name, with the local model's score."""

    name = "remote"

    def __init__(self, avg_logprob, text="गलत सा कुछ text", backend="whisper(fallback)"):
        self.avg_logprob, self.text, self.backend = avg_logprob, text, backend
        self.last_reason = "remote_error:503"

    def transcribe(self, audio, sr, language):
        return Transcript(self.text, "hi", len(audio) / sr, self.backend,
                          avg_logprob=self.avg_logprob, no_speech_prob=0.1)

    def warmup(self):
        return 0.0


def test_an_unreliable_local_fallback_is_saved_but_not_pasted():
    """A known failure shape: avg_logprob about -1.5 on a long clip, pasted as nonsense."""
    refiner = FakeRefiner()
    s, p = build(transcriber=FallbackTranscriber(-1.51), refiner=refiner)
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert p["injector"].texts == []
    assert rec["status"] == "low_confidence" and rec["injected"] is False
    assert rec["raw"] == "गलत सा कुछ text"               # kept for the user, in history only
    assert rec["avg_logprob"] == -1.51
    assert rec["stt_backend"] == "whisper(fallback)"
    assert rec["stt_fallback_reason"] == "remote_error:503"
    assert "refined" not in rec and refiner.modes == []   # nothing polished, nothing pasted
    assert p["sounds"].events[-1] == "error"


def test_a_good_local_fallback_is_still_pasted():
    s, p = build(transcriber=FallbackTranscriber(-0.62, text="um hello there"))
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert p["injector"].texts == ["Hello there."]
    assert rec["status"] == "ok" and rec["injected"] is True
    assert rec["stt_backend"] == "whisper(fallback)"


def test_a_fallback_exactly_at_the_threshold_is_pasted():
    s, p = build(transcriber=FallbackTranscriber(-1.0, text="um hello there"))
    s.toggle(); s.toggle()
    assert p["history"].records[0]["status"] == "ok"


def test_a_fallback_with_no_score_is_not_gated():
    s, p = build(transcriber=FallbackTranscriber(None, text="um hello there"))
    s.toggle(); s.toggle()
    assert p["history"].records[0]["status"] == "ok" and p["injector"].texts == ["Hello there."]


def test_the_threshold_is_configurable_and_can_be_switched_off():
    off = load_config(None, {"stt.fallback_min_avg_logprob": -100.0})
    s, p = build(cfg=off, transcriber=FallbackTranscriber(-2.8, text="um hello there"))
    s.toggle(); s.toggle()
    assert p["history"].records[0]["status"] == "ok"
    strict = load_config(None, {"stt.fallback_min_avg_logprob": -0.5})
    s, p = build(cfg=strict, transcriber=FallbackTranscriber(-0.6, text="um hello there"))
    s.toggle(); s.toggle()
    assert p["history"].records[0]["status"] == "low_confidence"


def test_a_low_score_from_the_server_or_a_local_only_backend_is_never_gated():
    """Only the fallback of a remote backend is gated: a remote answer is the server's, and a
    Mac that is local-only has nothing better to paste than its own decode."""
    for backend in ("remote", "fake-stt"):
        s, p = build(transcriber=FallbackTranscriber(-2.0, text="um hello there", backend=backend))
        s.toggle(); s.toggle()
        assert p["history"].records[0]["status"] == "ok", backend


def test_the_low_confidence_record_never_puts_the_text_in_the_terminal_line():
    s, p = build(transcriber=FallbackTranscriber(-1.51, text="secret words"))
    s.toggle(); s.toggle()
    from sayso import cli
    line = cli.format_record(p["history"].records[0])
    assert "secret" not in line
    assert line == ("[low_confidence] server unavailable and the local guess looked unreliable; "
                    "not pasted, saved to history")


def test_a_low_confidence_record_says_whether_history_kept_it():
    s, p = build(transcriber=FallbackTranscriber(-1.51))
    s.toggle(); s.toggle()
    assert p["history"].records[0]["history_saved"] is True      # FakeHistory has no switch

    class OffHistory(FakeHistory):
        enabled = False

    s, p = build(transcriber=FallbackTranscriber(-1.51), history=OffHistory())
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["status"] == "low_confidence" and rec["history_saved"] is False
    from sayso import cli
    assert "discarded" in cli.format_record(rec) and "saved" not in cli.format_record(rec)


def test_a_low_confidence_record_that_could_not_be_written_does_not_say_history_is_off():
    class FullDisk(FakeHistory):
        enabled = True

        def append(self, record):
            raise OSError(28, "No space left on device")

    seen = []
    s, _ = build(transcriber=FallbackTranscriber(-1.51), history=FullDisk(), on_record=seen.append)
    s.toggle(); s.toggle()
    assert seen[0]["status"] == "low_confidence" and seen[0]["history_saved"] is False
    from sayso import cli
    line = cli.format_record(seen[0])
    assert line.endswith("not pasted, discarded, the history file could not be written")


def test_the_real_local_only_shape_is_never_gated():
    """What a Mac with stt.backend = "whisper" actually produces: the transcriber's name and the
    transcript's backend are both "whisper", whatever the score."""
    s, p = build(transcriber=FallbackTranscriber(-2.0, text="um hello there", backend="whisper"))
    s.transcriber.name = "whisper"
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["status"] == "ok" and rec["injected"] is True
    assert rec["stt_backend"] == "whisper" and "stt_fallback_reason" not in rec


# ---- the warning before the recording cap ------------------------------------------------------

def test_cap_warning_plays_the_cue_and_prints_one_stderr_line(capsys):
    s, p = build()
    s.start_recording()
    s._cap_warning()
    assert p["sounds"].events == ["start", "warn"]
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.strip() == "recording stops at 120s, 10s left"


def test_cap_warning_is_wired_to_the_recorder_and_is_silent_when_not_recording(capsys):
    s, p = build()
    assert p["recorder"].on_warn == s._cap_warning
    s._cap_warning()  # IDLE: the recording already ended
    assert p["sounds"].events == [] and capsys.readouterr().err == ""


def test_a_dead_press_tells_the_recorder_to_reopen_on_the_next_default_device():
    """AirPods unplugged mid-session: the press that heard nothing must not leave the same dead
    stream in place for the next one."""
    from fakes import FakeRecorder
    rec = FakeRecorder(np.zeros((0,), dtype=np.float32), ready=False)
    s, p = build(recorder=rec)
    s.start_recording()
    assert s.state == "IDLE"
    assert rec.stale_marks == 1
    assert p["sounds"].events == ["error"]          # no start cue for a mic that never spoke
    assert p["history"].records[0]["error"].startswith("no audio from the microphone")


def test_a_healthy_press_does_not_mark_the_recorder_stale():
    s, p = build()
    s.start_recording()
    s.stop_recording()
    assert getattr(p["recorder"], "stale_marks", 0) == 0


def test_a_release_time_silent_stop_also_marks_the_recorder_stale():
    """The mic delivered a first block, then died: the release path reports the grant hint and
    must still arrange a reopen."""
    rec = StalledRecorder(elapsed_seconds=0.8, seconds_recorded=0)
    rec.stale_marks = 0
    s, p = build(recorder=rec)
    s.start_recording()
    s.stop_recording()
    assert p["history"].records[0]["status"] == "error"
    assert rec.stale_marks == 1


# ---- P3: busy presses, microphone timings, the clipboard outcome -------------------------------


def test_busy_press_cues_and_records_without_touching_the_recorder():
    s, p = build()
    s.busy_press()
    assert p["sounds"].events == ["busy"]
    assert p["history"].records == [{"status": "busy", "code": "busy"}]
    assert p["recorder"].started == 0 and s.state == "IDLE"


def test_busy_press_falls_back_to_the_warning_cue_when_there_is_no_busy_one():
    class OldSounds(FakeSounds):
        busy = None

        def warn(self):
            self.events.append("warn")

    s, p = build(sounds=OldSounds())
    s.busy_press()
    assert p["sounds"].events == ["warn"]


def test_the_microphone_start_up_timings_go_into_latency():
    rec_ = FakeRecorder(np.zeros(32000, dtype=np.float32))
    rec_.last_open_ms, rec_.last_first_frame_ms = 42, 87
    s, p = build(recorder=rec_)
    s.toggle(); s.toggle()
    lat = p["history"].records[0]["latency_ms"]
    assert lat["mic_open"] == 42 and lat["mic_first_frame"] == 87


def test_unknown_microphone_timings_are_left_out_not_written_as_null():
    s, p = build()
    s.toggle(); s.toggle()
    assert "mic_open" not in p["history"].records[0]["latency_ms"]


def test_a_dictation_with_no_text_field_is_ok_with_the_copied_code():
    class NoField(FakeInjector):
        def inject(self, text):
            super().inject(text)
            return "copied_no_field"

    s, p = build(injector=NoField())
    s.toggle(); s.toggle()
    rec = p["history"].records[0]
    assert rec["status"] == "ok" and rec["code"] == "copied_no_field"


def test_an_ordinary_paste_carries_no_code():
    s, p = build()
    s.toggle(); s.toggle()
    assert "code" not in p["history"].records[0]


def test_close_puts_a_waiting_clipboard_restore_back():
    class Flushing(FakeInjector):
        flushed = 0

        def flush(self):
            self.flushed += 1

    s, p = build(injector=Flushing())
    s.close()
    assert p["injector"].flushed == 1


def test_every_code_with_words_has_honest_words():
    from sayso import status

    assert set(status.TEXT) <= set(status.CODES)
    assert "Command-V" in status.TEXT[status.COPIED_NO_FIELD]
    assert "Privacy" not in status.TEXT[status.MIC_NO_SOUND]
    assert "Privacy" in status.TEXT[status.MIC_PERMISSION]


# ---- round 1 review: the microphone is let go on every path --------------------------------------


def test_a_quiet_check_that_raises_after_the_open_lets_the_microphone_go():
    """Review S1 / validator L1: _guarded used to reset the state and leave the stream open."""
    from test_recorder import make_factory, released

    streams = []
    recorder = Recorder(16000, max_seconds=60.0, stream_factory=make_factory(streams, autofeed=160))
    parts = dict(recorder=recorder, transcriber=FakeTranscriber(), refiner=FakeRefiner(),
                 injector=FakeInjector(), history=FakeHistory(), sounds=FakeSounds())
    s = Session(Config(), **parts)

    def boom():
        raise RuntimeError("quiet check")

    s.start_recording(quiet_if=boom)
    assert s.state == "IDLE"
    assert not recorder.is_open and not recorder.is_recording and released(streams[0])
    assert parts["history"].records[0]["status"] == "error"


def test_a_mode_lookup_that_raises_after_the_open_lets_the_microphone_go():
    s, p = build()

    class BadStyles:
        def mode_now(self):
            raise RuntimeError("front app")

    s.styles = BadStyles()
    s.start_recording()
    assert s.state == "IDLE" and p["recorder"].stopped == 1


def test_esc_ends_the_wait_for_the_first_block_at_once():
    """Review S4: on a silent device the wait ran its full grace with Esc queued behind it."""
    s, p = build(recorder=FakeRecorder(np.zeros(16000, dtype=np.float32), ready=False))
    s.cfg = load_config(None, overrides={"audio.stall_seconds": 5.0})
    pressed = []
    t0 = time.monotonic()
    threading.Timer(0.05, lambda: pressed.append(1)).start()
    s.start_recording(abort_if=lambda: bool(pressed))
    assert time.monotonic() - t0 < 1.0
    assert s.state == "RECORDING"            # left for the queued cancel, which owns the outcome
    assert p["history"].records == [] and p["sounds"].events == []
    s.cancel()
    assert s.state == "IDLE" and p["history"].records[-1]["status"] == "cancelled"


def test_without_esc_the_sliced_wait_still_reports_a_dead_press():
    s, p = build(recorder=FakeRecorder(np.zeros(16000, dtype=np.float32), ready=False))
    s.cfg = load_config(None, overrides={"audio.stall_seconds": 0.1})
    s.start_recording(abort_if=lambda: False)
    assert s.state == "IDLE" and p["history"].records[0]["code"] == "mic_permission"


def test_an_open_that_never_finishes_is_reported_as_a_microphone_problem():
    """Review S3: a hung open used to hold the dispatcher, and every press after it, for good."""
    from sayso.recorder import MicOpenTimeout

    rec_ = FakeRecorder(np.zeros(0, dtype=np.float32),
                        start_exc=MicOpenTimeout("the microphone did not open within 3.0s"))
    rec_.open_timeout = 3.0
    s, p = build(recorder=rec_)
    s.mic_status = lambda: "granted"
    s.start_recording()
    assert s.state == "IDLE"
    rec = p["history"].records[0]
    assert rec["code"] == "mic_no_sound" and rec["error"] == MIC_NO_SOUND_HINT.format(seconds=3.0)
    assert p["sounds"].events == ["error"] and rec_.stale_marks == 1


def test_close_puts_the_clipboard_back_before_it_touches_the_microphone():
    """Review N11: a wedged close would otherwise keep the restore from ever running."""
    order = []

    class Flushing(FakeInjector):
        def flush(self):
            order.append("flush")

    class Closing(FakeRecorder):
        def close(self):
            order.append("close")

    s, _ = build(injector=Flushing(), recorder=Closing(np.zeros(0, dtype=np.float32)))
    s.close()
    assert order == ["flush", "close"]


def test_the_clipboard_snapshot_time_goes_into_latency():
    class Timed(FakeInjector):
        last_snapshot_ms = 3.5

    s, p = build(injector=Timed())
    s.toggle(); s.toggle()
    assert p["history"].records[0]["latency_ms"]["clipboard_snapshot"] == 3.5


# ---- round 2 review: hung starts, one budget, Esc during the open ----------------------------


def test_a_hung_start_through_the_real_recorder_ends_idle_with_the_microphone_let_go():
    """Review C3 / validator M1, end to end: state IDLE, a mic record, and once the stuck start
    returns, its stream is stopped and closed instead of running between dictations."""
    from test_recorder import hung_first_start, released

    gate, streams = threading.Event(), []
    recorder = Recorder(16000, max_seconds=60.0, stream_factory=hung_first_start(streams, gate),
                        open_timeout=0.1, device_probe=lambda: 41, refresh_devices=lambda: None)
    parts = dict(recorder=recorder, transcriber=FakeTranscriber(), refiner=FakeRefiner(),
                 injector=FakeInjector(), history=FakeHistory(), sounds=FakeSounds())
    s = Session(Config(), **parts)
    s.mic_status = lambda: "granted"
    s.start_recording()
    assert s.state == "IDLE" and not recorder.is_open
    assert parts["history"].records[0]["code"] == "mic_no_sound"
    gate.set()
    assert released(streams[0]) and not streams[0].started and not recorder.is_open


def test_the_open_and_the_first_block_share_one_budget():
    """Validator N1: a device that opened in 2.9 s and then sent nothing held the press for
    5.9 s, a full `stall_seconds` for each. Now the wait gets what the open left."""
    from sayso.session import FIRST_FRAME_FLOOR_S

    class SlowOpen(FakeRecorder):
        def start(self, abort_if=None):
            began = time.monotonic()
            time.sleep(0.3)
            super().start(abort_if)
            self.opened_in = time.monotonic() - began

    rec_ = SlowOpen(np.zeros(16000, dtype=np.float32), ready=False)
    s, p = build(recorder=rec_)
    s.cfg = load_config(None, overrides={"audio.stall_seconds": 1.0})
    began = time.monotonic()
    s.start_recording()
    pressed_for = time.monotonic() - began
    [waited] = rec_.ready_waits                        # the fake answers at once, so read it
    # 1.0 less what the open took, or the floor after a very slow one. Measured, not 0.3: a busy
    # machine sleeps longer than asked.
    left = waited - LAST_SOUND_WAIT_S
    assert 1.0 - pressed_for <= left <= max(FIRST_FRAME_FLOOR_S, 1.0 - rec_.opened_in)
    assert s.state == "IDLE" and p["history"].records[0]["status"] == "error"


def test_esc_while_the_microphone_is_still_opening_leaves_the_outcome_to_the_cancel():
    """Validator N2: Esc could not cut the open timeout, and the error cue then played after
    the user had already pressed Esc."""
    from sayso.recorder import MicOpenAborted

    aborted = MicOpenAborted("the wait for the microphone to open was cancelled")
    rec_ = FakeRecorder(np.zeros(0, dtype=np.float32), start_exc=aborted)
    s, p = build(recorder=rec_)
    escape = lambda: True  # noqa: E731
    s.start_recording(abort_if=escape)
    assert rec_.abort_ifs == [escape]                  # the Esc check reaches the recorder
    assert p["history"].records == [] and p["sounds"].events == []   # no error cue, no record
    s.cancel()
    assert s.state == "IDLE" and p["history"].records[-1]["status"] == "cancelled"


def test_toggle_passes_its_esc_check_to_the_start():
    s, p = build()
    escape = lambda: False  # noqa: E731
    s.toggle(abort_if=escape)
    assert s.state == "RECORDING" and p["recorder"].abort_ifs == [escape]


def test_an_open_that_used_up_the_budget_still_gives_the_first_block_a_moment():
    """Review N19: a headset that opened in stall_seconds - 0.05 was called dead before its
    first block, which lands one buffer after the start."""
    from sayso.session import FIRST_FRAME_FLOOR_S

    class SlowOpen(FakeRecorder):
        def start(self, abort_if=None):
            time.sleep(0.45)
            super().start(abort_if)

    rec_ = SlowOpen(np.zeros(16000, dtype=np.float32), ready=False)
    s, p = build(recorder=rec_)
    s.cfg = load_config(None, overrides={"audio.stall_seconds": 0.5})
    s.start_recording()
    [waited] = rec_.ready_waits
    # Without the floor it would be 0.05 at the very most.
    assert 0.05 < waited - LAST_SOUND_WAIT_S <= FIRST_FRAME_FLOOR_S


def test_an_esc_that_lands_with_the_first_block_skips_the_start_cue():
    """The open won a race with an Esc (review C4): the stream is ours and running, and the
    queued cancel ends it. No start cue for a recording the user already cancelled."""
    s, p = build()
    s.start_recording(abort_if=lambda: True)
    assert s.state == "RECORDING" and "start" not in p["sounds"].events
    s.cancel()
    assert s.state == "IDLE" and p["history"].records[-1]["status"] == "cancelled"


# ---- the end of an earlier recording hangs in macOS (#170) --------------------------------------


class StuckRecorder(FakeRecorder):
    stuck = True


@pytest.mark.parametrize("grant", ["granted", "denied", None])
@pytest.mark.parametrize("opens", [False, True])
def test_a_press_with_a_stuck_microphone_names_the_cause(grant, opens):
    """Refused at once, or opened and never heard. Whatever macOS says about the permission: a
    recording has ended in this process, so it had the microphone."""
    from sayso.recorder import MIC_STUCK_HINT, MicStuck

    rec_ = StuckRecorder(np.zeros(0, dtype=np.float32), ready=False,
                         start_exc=None if opens else MicStuck(MIC_STUCK_HINT))
    s, p = build(recorder=rec_)
    s.mic_status = lambda: grant
    told = []
    s.on_idle = lambda: told.append(s.state)
    s.start_recording()
    assert s.state == "IDLE" and told == ["IDLE"]
    [rec] = p["history"].records
    assert rec == {"status": "error", "code": "mic_stuck", "error": MIC_STUCK_HINT}
    assert p["sounds"].events == ["error"]


def test_the_words_for_a_stuck_microphone():
    from sayso import status
    from sayso.recorder import MIC_STUCK_HINT

    said = "macOS did not let go of the microphone, so Sayso can't hear you."
    assert status.TEXT[status.MIC_STUCK] == said
    # The terminal has no button.
    assert MIC_STUCK_HINT == said + " Press Ctrl+C, then start Sayso again."


def test_the_dictation_whose_end_hangs_is_pasted_and_the_next_press_is_told_at_once(monkeypatch):
    """The whole way through the real recorder: the dictation is not lost, the next press does not
    listen for three seconds, and when macOS lets go after all, dictation works again."""
    from test_recorder import wait_until, wedged_first_close

    from sayso import recorder

    now = [100.0]
    monkeypatch.setattr(recorder, "_now", lambda: now[0])
    gate, streams = threading.Event(), []
    rec_ = Recorder(16000, max_seconds=60.0, stream_factory=wedged_first_close(streams, gate),
                    open_timeout=8.0, device_probe=lambda: 41, refresh_devices=lambda: None)
    s, p = build(recorder=rec_)
    s.mic_status = lambda: "granted"

    def dictate():
        threading.Thread(target=lambda: (wait_until(lambda: rec_.is_recording and rec_.is_open),
                                         streams[-1].feed(16000)), daemon=True).start()
        s.start_recording()
        s.stop_recording()

    dictate()
    assert p["injector"].texts == ["Hello there."] and p["history"].records[0]["status"] == "ok"
    now[0] += recorder.REFUSE_AFTER_S
    pressed = time.monotonic()
    s.start_recording()
    assert time.monotonic() - pressed < 1.0
    assert s.state == "IDLE" and len(streams) == 1
    assert p["history"].records[1]["code"] == "mic_stuck"
    gate.set()
    assert wait_until(lambda: not rec_.stuck)
    dictate()
    assert p["injector"].texts == ["Hello there."] * 2
    assert [r["status"] for r in p["history"].records] == ["ok", "error", "ok"]
