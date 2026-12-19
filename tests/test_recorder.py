import threading
import time

import numpy as np
import pytest

from sayso.recorder import MicStalled, Recorder

# One 10 ms block, delivered by the fake device as soon as the stream starts, the way a real
# one does: it arrives while nothing is armed yet, so it is proof of life and nothing else.
IDLE_BLOCK = 160


class FakeStream:
    def __init__(self, callback, autofeed=IDLE_BLOCK):
        self.callback = callback
        # `callback` is the recorder's bound `_callback` method; reach through it to
        # the recorder's own lock so stop()/close() can prove they never run while
        # it is held (the deadlock this task exists to prevent).
        self._lock = callback.recorder._lock
        self.autofeed = autofeed
        self.started = False
        self.closed = False
        self.stop_calls = 0
        self.in_feed = False
        self._feed_thread = None

    def start(self):
        self.started = True
        if self.autofeed:
            # A live device delivers blocks from the moment it is started, armed or not.
            self.feed(self.autofeed, value=0.0)

    def _assert_not_from_callback(self, what):
        # The audio thread must never stop or close its own stream. Other threads may,
        # even while a block is being delivered (PortAudio serialises that itself).
        assert not (self.in_feed and threading.get_ident() == self._feed_thread), \
            f"stream.{what}() called from inside the audio callback"

    def _assert_lock_free(self, what):
        # Holding Recorder._lock while stopping/closing the stream is the other half
        # of the deadlock: the on_limit thread would block in Pa_StopStream while
        # holding the lock, and the callback thread PortAudio needs to finish would
        # block waiting for that same lock. Prove the lock is free at this point.
        got = self._lock.acquire(blocking=False)
        assert got, f"stream.{what}() called while Recorder._lock is held"
        self._lock.release()

    def stop(self):
        self._assert_not_from_callback("stop")
        self._assert_lock_free("stop")
        self.stop_calls += 1
        self.started = False

    def close(self):
        self._assert_not_from_callback("close")
        self._assert_lock_free("close")
        self.closed = True

    def feed(self, n_frames, value=0.5):
        """Deliver one block the way PortAudio would. Nothing to catch: the callback of an
        always-open stream never raises, because it never asks PortAudio to finish."""
        block = np.full((n_frames, 1), value, dtype=np.float32)
        self.in_feed, self._feed_thread = True, threading.get_ident()
        try:
            self.callback(block, n_frames, None, None)
        finally:
            self.in_feed = False


def wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def make_factory(holder, autofeed=IDLE_BLOCK):
    def factory(sample_rate, callback):
        s = FakeStream(callback, autofeed=autofeed)
        holder.append(s)
        return s
    return factory


def make_recorder(streams, max_seconds=10, sample_rate=16000, stall_seconds=5.0, autofeed=IDLE_BLOCK):
    return Recorder(sample_rate, max_seconds, stall_seconds=stall_seconds,
                    stream_factory=make_factory(streams, autofeed=autofeed))


# ---- the stream: opened once, kept open ------------------------------------------------------

def test_open_starts_the_stream_and_close_gives_it_back():
    streams = []
    r = make_recorder(streams)
    assert not r.is_open
    r.open()
    assert r.is_open and streams[0].started and not streams[0].closed
    r.close()
    assert not r.is_open and streams[0].stop_calls == 1 and streams[0].closed


def test_open_is_idempotent_and_close_is_safe_twice_and_before_any_open():
    streams = []
    r = make_recorder(streams)
    r.close()               # never opened: nothing to give back, and no stream is created
    assert streams == []
    r.open()
    r.open()
    assert len(streams) == 1
    r.close()
    r.close()
    assert streams[0].stop_calls == 1


def test_start_stop_returns_concatenated_mono_float32_and_leaves_the_stream_open():
    streams = []
    r = make_recorder(streams)
    r.open()
    r.start()
    assert r.is_recording
    streams[0].feed(1600)
    streams[0].feed(1600, value=-0.25)
    audio = r.stop()
    assert not r.is_recording
    # The whole point: stopping a dictation does not touch the device.
    assert r.is_open and streams[0].started
    assert streams[0].stop_calls == 0 and not streams[0].closed
    assert audio.dtype == np.float32
    assert audio.shape == (3200,)
    assert audio[0] == 0.5 and audio[-1] == -0.25


def test_stop_without_start_returns_empty_and_opens_nothing():
    streams = []
    r = make_recorder(streams)
    assert r.stop().shape == (0,)
    assert streams == []


def test_start_opens_the_stream_lazily_when_nobody_called_open():
    """`once`-style callers, doctor's probe and record-fixture never call open() themselves."""
    streams = []
    r = make_recorder(streams)
    r.start()
    assert r.is_open and len(streams) == 1
    streams[0].feed(800)
    assert r.stop().shape == (800,)
    r.close()


# ---- arming ----------------------------------------------------------------------------------

def test_arming_is_instant_and_does_not_touch_the_factory_when_the_stream_is_open():
    """The reason for all of this: opening a stream took seconds under memory pressure, and the
    user is already speaking by the time the first block lands."""
    streams = []
    r = make_recorder(streams)
    r.open()
    for _ in range(5):
        t0 = time.monotonic()
        r.start()
        assert time.monotonic() - t0 < 0.05
        r.stop()
    assert len(streams) == 1  # one stream for five dictations


def test_frames_before_arming_are_discarded():
    streams = []
    r = make_recorder(streams)
    r.open()
    streams[0].feed(4800, value=0.9)   # the user has not pressed anything yet
    assert r.seconds_recorded == 0
    r.start()
    streams[0].feed(1600)
    audio = r.stop()
    assert audio.shape == (1600,)
    assert float(audio.max()) == 0.5   # none of the 0.9 block leaked in


def test_frames_after_disarming_are_discarded():
    streams = []
    r = make_recorder(streams)
    r.open()
    r.start()
    streams[0].feed(1600)
    assert r.stop().shape == (1600,)
    streams[0].feed(4800, value=0.9)   # the stream is still running between dictations
    r.start()
    streams[0].feed(320)
    assert r.stop().shape == (320,)


def test_wait_ready_flips_on_the_first_armed_frame_only():
    streams = []
    r = make_recorder(streams)
    r.open()
    streams[0].feed(160)               # unarmed: proof the device works, not that we are taping
    assert r.wait_ready(0.0) is False
    r.start()
    assert r.wait_ready(0.0) is False
    streams[0].feed(160)
    assert r.wait_ready(0.0) is True
    r.stop()
    r.start()
    assert r.wait_ready(0.0) is False  # cleared by the next arming


def test_wait_ready_unblocks_a_waiting_thread_when_the_block_lands():
    streams = []
    r = make_recorder(streams)
    r.open()
    r.start()
    ready = []
    t = threading.Thread(target=lambda: ready.append(r.wait_ready(2.0)), daemon=True)
    t.start()
    time.sleep(0.05)
    assert ready == []
    streams[0].feed(160)
    t.join(2.0)
    assert ready == [True]


# ---- the duration cap --------------------------------------------------------------------------

def test_cap_runs_on_limit_on_another_thread_and_leaves_the_stream_open():
    streams = []
    r = make_recorder(streams, max_seconds=0.1)
    fired = threading.Event()
    seen = {}

    def on_limit():
        seen["thread"] = threading.get_ident()
        fired.set()

    r.on_limit = on_limit
    r.open()
    r.start()
    streams[0].feed(800)
    assert not fired.is_set()
    streams[0].feed(800)  # reaches 1600 frames = 0.1 s exactly
    assert fired.wait(1.0), "on_limit did not run within 1 s"
    assert seen["thread"] != threading.get_ident()
    assert streams[0].stop_calls == 0 and not streams[0].closed  # the cap never ends the stream
    assert not r.is_recording
    streams[0].feed(800)  # a late block after the cap must be dropped
    assert r.stop().shape == (1600,)
    assert r.is_open


def test_on_limit_fires_once():
    streams, hits = [], []
    fired = threading.Event()
    r = make_recorder(streams, max_seconds=0.1)
    r.on_limit = lambda: (hits.append(1), fired.set())
    r.open()
    r.start()
    streams[0].feed(1600)
    streams[0].feed(800)
    streams[0].feed(800)
    assert fired.wait(1.0)
    assert hits == [1]


def test_cap_without_on_limit_just_stops_appending():
    streams = []
    r = make_recorder(streams, max_seconds=0.05)
    assert r.on_limit is None
    r.open()
    r.start()
    streams[0].feed(800)
    streams[0].feed(800)
    assert not r.is_recording
    assert r.stop().shape == (800,)


def test_the_callback_never_raises_now_that_the_stream_stays_open():
    """It used to raise sounddevice.CallbackStop to make PortAudio finish the stream. With one
    stream for the whole session there is nothing to finish, and a raise would end it for good."""
    streams = []
    r = Recorder(16000, max_seconds=0.01, stall_seconds=0, stream_factory=make_factory(streams))
    r.open()
    r.start()
    streams[0].callback(np.zeros((160, 1), dtype=np.float32), 160, None, None)
    streams[0].callback(np.zeros((160, 1), dtype=np.float32), 160, None, None)
    assert streams[0].started and not streams[0].closed
    r.close()


def test_a_new_recording_after_the_cap_records_again():
    streams = []
    r = make_recorder(streams, max_seconds=0.1)
    r.open()
    r.start()
    streams[0].feed(1600)
    assert r.stop().shape == (1600,)
    r.start()
    assert r.is_recording
    streams[0].feed(320)
    assert r.stop().shape == (320,)


# ---- failure paths ------------------------------------------------------------------------------

def test_close_tolerates_a_stream_that_already_completed():
    class DeadStream(FakeStream):
        def stop(self):
            self._assert_lock_free("stop")
            raise RuntimeError("PortAudio: stream is not active")

        def close(self):
            self._assert_lock_free("close")
            raise RuntimeError("PortAudio: stream already closed")

    streams = []

    def factory(sample_rate, callback):
        s = DeadStream(callback)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stream_factory=factory)
    r.open()
    r.start()
    streams[0].feed(100)
    assert r.stop().shape == (100,)
    r.close()
    assert not r.is_open and not r.is_recording


def test_open_failure_drops_the_stream_so_the_next_open_makes_a_new_one():
    """A stream assigned before start() succeeded stayed assigned on failure: is_open reported
    True forever and every later open() returned silently."""
    streams = []

    class BadStart(FakeStream):
        def start(self):
            raise RuntimeError("PortAudio: device unavailable")

    def factory(sample_rate, callback):
        cls = BadStart if not streams else FakeStream
        s = cls(callback)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stream_factory=factory)
    with pytest.raises(RuntimeError, match="device unavailable"):
        r.open()
    assert not r.is_open
    assert streams[0].closed  # the half-open stream is released, not leaked
    r.open()
    assert len(streams) == 2 and streams[1].started and r.is_open
    r.start()
    streams[1].feed(1600)
    assert r.stop().shape == (1600,)


def test_seconds_recorded():
    streams = []
    r = make_recorder(streams)
    r.start()
    streams[0].feed(8000)
    assert abs(r.seconds_recorded - 0.5) < 1e-6


# ---- the open-time stall check -------------------------------------------------------------------

def stalling_recorder(streams, stall_seconds=0.3):
    return make_recorder(streams, stall_seconds=stall_seconds, autofeed=0)


def test_open_raises_mic_stalled_when_the_stream_never_delivers_a_frame():
    """Pa_OpenStream succeeds without the Microphone grant and the callback is never called, so
    the frame-counting cap can never fire. `run` turns this into one line before the banner."""
    streams = []
    r = stalling_recorder(streams)
    t0 = time.monotonic()
    with pytest.raises(MicStalled) as e:
        r.open()
    assert 0.3 <= time.monotonic() - t0 < 2.0
    assert str(e.value) == ("no audio from the microphone in 0.3s: "
                            "System Settings > Privacy & Security > Microphone, "
                            "add your terminal app")
    assert r.stalled is True
    assert not r.is_open
    assert wait_until(lambda: streams[0].closed), "the dead stream was leaked"
    assert streams[0].stop_calls == 1


def test_a_stall_propagates_out_of_a_lazy_start_too():
    streams = []
    r = stalling_recorder(streams)
    with pytest.raises(MicStalled):
        r.start()
    assert not r.is_recording and not r.is_open


def test_open_returns_as_soon_as_the_first_frame_lands():
    streams = []
    r = make_recorder(streams, stall_seconds=5.0)  # autofeeds one block from stream.start()
    t0 = time.monotonic()
    r.open()
    assert time.monotonic() - t0 < 0.5
    assert r.is_open and r.stalled is False
    r.close()


def test_open_waits_for_a_frame_that_arrives_late():
    streams = []
    r = stalling_recorder(streams, stall_seconds=2.0)

    def late():
        time.sleep(0.2)
        streams[0].feed(160)

    threading.Thread(target=late, daemon=True).start()
    r.open()
    assert r.is_open and r.stalled is False
    r.close()


def test_stall_seconds_zero_disables_the_open_check():
    streams = []
    r = stalling_recorder(streams, stall_seconds=0)
    r.open()  # returns at once even though nothing will ever be delivered
    assert r.is_open and r.stalled is False
    r.close()


def test_a_reopen_after_a_stall_clears_the_flag():
    streams = []

    def factory(sample_rate, callback):
        s = FakeStream(callback, autofeed=0 if not streams else IDLE_BLOCK)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stall_seconds=0.3, stream_factory=factory)
    with pytest.raises(MicStalled):
        r.open()
    assert r.stalled is True
    r.open()
    assert r.stalled is False and r.is_open
    r.close()


# ---- the stall path must not be able to wedge its caller ------------------------------------------

def test_a_stall_raises_at_once_even_when_stopping_the_dead_stream_blocks():
    """Pa_StopStream on a device that never delivered a frame is the call that hangs, and open()
    runs on the main thread at start-up where Ctrl+C is gone. It must not run there."""
    released = threading.Event()
    wedged = threading.Event()
    streams = []

    class WedgedStream(FakeStream):
        def stop(self):
            self._assert_not_from_callback("stop")
            self._assert_lock_free("stop")
            wedged.set()
            released.wait(5.0)          # stands in for a blocking Pa_StopStream
            self.stop_calls += 1

    def factory(sample_rate, callback):
        s = WedgedStream(callback, autofeed=0)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stall_seconds=0.2, stream_factory=factory)
    t0 = time.monotonic()
    with pytest.raises(MicStalled):
        r.open()
    assert time.monotonic() - t0 < 1.0   # not waiting on the wedged stop
    assert wedged.wait(2.0), "the dead stream was never handed to anyone to close"
    assert not r.is_open
    released.set()
    assert wait_until(lambda: streams[0].closed)


# ---- a block in flight belongs to the dictation it was read for ------------------------------------

class InterleavingLock:
    """The recorder's real lock with a one-shot hook that runs just before a waiter is let in.

    Lets a test drop a stop()+start() into the window between the callback's lock-free reads and
    its acquire, which is the only way that race is reachable on purpose."""

    def __init__(self, lock):
        self._lock = lock
        self._hook = None

    def arm(self, hook):
        self._hook = hook

    def acquire(self, *args, **kwargs):
        return self._lock.acquire(*args, **kwargs)

    def release(self):
        return self._lock.release()

    def __enter__(self):
        hook, self._hook = self._hook, None
        if hook is not None:
            hook()
        return self._lock.__enter__()

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)


def test_a_block_in_flight_from_the_previous_dictation_never_lands_in_the_next():
    streams = []
    r = make_recorder(streams)
    r._lock = InterleavingLock(r._lock)
    r.open()
    r.start()
    streams[0].feed(1600)
    # This block was read while take 1 was armed; the user stops and presses again before the
    # callback gets the lock. It belongs to take 1, which is over, so it belongs nowhere.
    r._lock.arm(lambda: (r.stop(), r.start()))
    streams[0].feed(4800, value=0.9)
    assert r.wait_ready(0.0) is False      # and it does not get to announce take 2 as ready
    streams[0].feed(320)
    assert r.wait_ready(0.0) is True
    audio = r.stop()
    assert audio.shape == (320,)
    assert float(audio.max()) == 0.5       # none of the 0.9 block leaked into take 2


# ---- the warning before the cap ----------------------------------------------------------------

def warning_recorder(streams, max_seconds=0.2, warn_seconds=0.1):
    return Recorder(16000, max_seconds, stall_seconds=5.0, warn_seconds=warn_seconds,
                    stream_factory=make_factory(streams))


def test_on_warn_fires_once_ahead_of_the_cap_on_another_thread():
    streams = []
    r = warning_recorder(streams)
    warned, limit = threading.Event(), threading.Event()
    hits = []
    r.on_warn = lambda: (hits.append(threading.get_ident()), warned.set())
    r.on_limit = limit.set
    r.open()
    r.start()
    streams[0].feed(1000)
    assert not warned.is_set()
    streams[0].feed(1000)  # 2000 frames, past the warning point (1600 of the 3200-frame cap)
    assert warned.wait(1.0) and not limit.is_set()
    streams[0].feed(1200)  # reaches the cap; the warning must not repeat
    assert limit.wait(1.0)
    assert len(hits) == 1 and hits[0] != threading.get_ident()


def test_the_warning_rearms_for_the_next_recording():
    streams = []
    r = warning_recorder(streams)
    count = []
    r.on_warn = lambda: count.append(1)
    r.open()
    for _ in range(2):
        r.start()
        streams[0].feed(1700)
        r.stop()
    assert wait_until(lambda: len(count) == 2)


@pytest.mark.parametrize("warn_seconds", [0, -1, 0.2, 5])
def test_no_warning_when_off_or_not_shorter_than_the_cap(warn_seconds):
    streams = []
    r = warning_recorder(streams, warn_seconds=warn_seconds)
    count = []
    r.on_warn = lambda: count.append(1)
    r.open()
    r.start()
    streams[0].feed(3200)
    time.sleep(0.05)
    assert count == []


# ---- the default input device changes between dictations ---------------------------------------

class Device:
    """A fake default input device: `.id` is what the probe reports."""

    def __init__(self, ident):
        self.id = ident


def device_recorder(streams, device, refreshes=None):
    return Recorder(16000, 10, stall_seconds=5.0, stream_factory=make_factory(streams),
                    device_probe=lambda: device.id,
                    refresh_devices=lambda: (refreshes if refreshes is not None else []).append(1))


def test_an_unchanged_default_device_keeps_the_same_stream():
    streams, dev = [], Device(41)
    r = device_recorder(streams, dev)
    r.open()
    r.start()
    r.stop()
    r.start()
    assert len(streams) == 1 and not streams[0].closed


def test_a_new_default_device_reopens_the_stream_before_the_next_dictation():
    streams, refreshes, dev = [], [], Device(41)
    r = device_recorder(streams, dev, refreshes)
    r.open()
    dev.id = 77                      # AirPods connected between two dictations
    r.start()
    assert len(streams) == 2
    assert streams[0].closed and streams[0].stop_calls == 1
    assert refreshes == [1]          # devices re-enumerated after the old stream let go
    streams[1].feed(1600)
    assert r.wait_ready(0.0) is True
    assert r.stop().shape == (1600,)
    dev.id = 41                      # and back again
    r.start()
    assert len(streams) == 3


def test_a_device_that_cannot_be_probed_never_forces_a_reopen():
    streams = []

    def broken():
        raise OSError("no CoreAudio")

    r = Recorder(16000, 10, stream_factory=make_factory(streams), device_probe=broken,
                 refresh_devices=lambda: None)
    r.open()
    r.start()
    r.stop()
    r.start()
    assert len(streams) == 1


def test_a_stream_marked_stale_is_reopened_on_the_next_start():
    streams, dev = [], Device(41)
    r = device_recorder(streams, dev)
    r.open()
    r.mark_stale()
    r.start()
    assert len(streams) == 2 and streams[0].closed
    r.stop()
    r.start()
    assert len(streams) == 2         # stale clears once a fresh stream is open


def test_a_stream_that_went_inactive_is_reopened():
    streams, dev = [], Device(41)
    r = device_recorder(streams, dev)
    r.open()
    streams[0].active = False        # PortAudio reports a device that vanished
    r.start()
    assert len(streams) == 2


def test_a_reopen_on_a_dead_new_device_raises_mic_stalled_and_recovers_later():
    streams, dev = [], Device(41)
    r = Recorder(16000, 10, stall_seconds=0.05, stream_factory=lambda sr, cb: (
        streams.append(FakeStream(cb, autofeed=IDLE_BLOCK if len(streams) == 0 else 0))
        or streams[-1]), device_probe=lambda: dev.id, refresh_devices=lambda: None)
    r.open()
    dev.id = 77
    with pytest.raises(MicStalled):
        r.start()
    assert r.stalled and not r.is_open
    dev.id = 41
    streams_before = len(streams)
    # the next press opens a fresh stream (this fake feeds nothing again, so it stalls again,
    # but it must have tried rather than stayed wedged on the dead one)
    with pytest.raises(MicStalled):
        r.start()
    assert len(streams) == streams_before + 1


# ---- a stream we let go of must not speak for the new one --------------------------------------

class SlowStopStream(FakeStream):
    """Its stop() hangs until released, the way Pa_StopStream on a vanished device can."""

    def __init__(self, callback, gate, autofeed=IDLE_BLOCK):
        super().__init__(callback, autofeed=autofeed)
        self.gate = gate

    def stop(self):
        self.gate.wait(5)
        super().stop()


def slow_first_factory(streams, gate, new_autofeed):
    def factory(sample_rate, callback):
        s = (SlowStopStream(callback, gate) if not streams
             else FakeStream(callback, autofeed=new_autofeed))
        streams.append(s)
        return s
    return factory


def test_an_old_stream_still_closing_cannot_speak_for_the_new_one(monkeypatch, capsys):
    monkeypatch.setattr("sayso.recorder.RELEASE_JOIN_SECONDS", 0.05)
    streams, refreshes, dev, gate = [], [], Device(41), threading.Event()
    r = Recorder(16000, 10, stall_seconds=5.0, device_probe=lambda: dev.id,
                 refresh_devices=lambda: refreshes.append(1),
                 stream_factory=slow_first_factory(streams, gate, new_autofeed=IDLE_BLOCK))
    r.open()
    dev.id = 77
    r.start()                          # the old stop() outlives the join; the new stream is live
    assert refreshes == []             # the join timed out, so no re-enumeration under it
    assert "old stream still closing" in capsys.readouterr().err
    streams[0].feed(1600, value=0.9)   # the old stream keeps talking
    assert r.wait_ready(0.0) is False
    streams[1].feed(320, value=0.1)
    assert r.wait_ready(0.0) is True
    audio = r.stop()
    assert audio.shape == (320,) and float(audio.max()) == pytest.approx(0.1)
    gate.set()


def test_a_dead_new_stream_still_stalls_while_the_old_one_keeps_feeding(monkeypatch):
    monkeypatch.setattr("sayso.recorder.RELEASE_JOIN_SECONDS", 0.05)
    streams, dev, gate = [], Device(41), threading.Event()
    r = Recorder(16000, 10, stall_seconds=0.2, device_probe=lambda: dev.id,
                 refresh_devices=lambda: None,
                 stream_factory=slow_first_factory(streams, gate, new_autofeed=0))
    r.open()
    dev.id = 77
    stop = threading.Event()

    def chatter():
        while not stop.is_set():
            streams[0].feed(160, value=0.9)
            time.sleep(0.005)

    t = threading.Thread(target=chatter, daemon=True)
    t.start()
    try:
        with pytest.raises(MicStalled):
            r.start()
    finally:
        stop.set()
        t.join(2)
        gate.set()
    assert r.stalled


def test_the_refresh_waits_for_a_stalled_opens_release_too(monkeypatch):
    monkeypatch.setattr("sayso.recorder.RELEASE_JOIN_SECONDS", 0.05)
    refreshes, gate, streams = [], threading.Event(), []
    made = []

    def factory(sample_rate, callback):
        s = SlowStopStream(callback, gate, autofeed=0) if not made else FakeStream(callback)
        made.append(s)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stall_seconds=0.05, stream_factory=factory,
                 device_probe=lambda: 1, refresh_devices=lambda: refreshes.append(1))
    with pytest.raises(MicStalled):
        r.open()                       # its stuck release is still running in the background
    r.open()                           # healthy stream now
    r.mark_stale()
    r.start()
    assert refreshes == []             # the first release is alive, so no refresh
    gate.set()


def test_a_failing_refresh_is_reported_once_and_the_reopen_still_happens(capsys):
    streams, dev = [], Device(41)

    def boom():
        raise RuntimeError("PortAudio")

    r = Recorder(16000, 10, stream_factory=make_factory(streams), device_probe=lambda: dev.id,
                 refresh_devices=boom)
    r.open()
    dev.id = 77
    r.start()
    assert len(streams) == 2
    assert "could not refresh the device list (RuntimeError)" in capsys.readouterr().err


def test_a_stream_whose_active_property_raises_is_treated_as_dead():
    class Exploding(FakeStream):
        @property
        def active(self):
            raise RuntimeError("PortAudio not initialized")

    streams = []

    def factory(sample_rate, callback):
        s = Exploding(callback) if not streams else FakeStream(callback)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stream_factory=factory, device_probe=lambda: 1,
                 refresh_devices=lambda: None)
    r.open()
    r.start()
    assert len(streams) == 2


def test_a_probe_that_failed_at_open_adopts_the_first_answer_as_the_baseline():
    streams, answers = [], [None, 41, 77]

    def probe():
        v = answers.pop(0) if answers else 77
        if v is None:
            raise OSError("CoreAudio busy")
        return v

    r = Recorder(16000, 10, stream_factory=make_factory(streams), device_probe=probe,
                 refresh_devices=lambda: None)
    r.open()                           # probe failed here: baseline unknown
    r.start()                          # probe says 41: adopted, no reopen
    r.stop()
    assert len(streams) == 1
    r.start()                          # probe says 77: a real change
    assert len(streams) == 2
