import contextlib
import importlib.util
import math
import pathlib
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest

from sayso import recorder, session
from sayso.config import Config
from sayso.recorder import Recorder
from sayso.recorder import mic_authorization as real_mic_authorization  # conftest stubs the module's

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


def make_recorder(streams, max_seconds=10, sample_rate=16000, autofeed=0, **kw):
    return Recorder(sample_rate, max_seconds, stream_factory=make_factory(streams, autofeed=autofeed),
                    **kw)


def released(stream):
    """stop() closes the stream on a daemon thread; wait for it."""
    return wait_until(lambda: stream.closed)


# ---- the microphone is open only while a dictation records ------------------------------------

def test_no_stream_exists_until_a_dictation_starts():
    streams = []
    r = make_recorder(streams)
    assert not r.is_open and streams == []
    r.prepare()                         # loads the audio library; still no stream
    assert not r.is_open and streams == []


def test_start_opens_a_stream_and_stop_closes_it():
    streams = []
    r = make_recorder(streams)
    r.start()
    assert r.is_open and r.is_recording and streams[0].started
    streams[0].feed(1600)
    audio = r.stop()
    assert audio.shape == (1600,) and audio.dtype == np.float32
    assert not r.is_open and not r.is_recording
    assert released(streams[0]) and streams[0].stop_calls == 1


def test_every_dictation_gets_its_own_stream_and_none_is_left_between_them():
    streams = []
    r = make_recorder(streams)
    for n in range(3):
        r.start()
        streams[n].feed(320)
        assert r.stop().shape == (320,)
        assert not r.is_open
        assert released(streams[n])
    assert len(streams) == 3


def test_the_first_block_the_device_delivers_is_kept():
    """Armed before the stream starts: the block a device hands over the instant it starts is
    the start of the first word, and it lands in the recording."""
    streams = []
    r = make_recorder(streams, autofeed=IDLE_BLOCK)   # a block arrives from inside stream.start()
    r.start()
    assert r.wait_ready(0.0) is True
    streams[0].feed(800, value=0.5)
    audio = r.stop()
    assert audio.shape == (IDLE_BLOCK + 800,)
    assert audio[0] == 0.0 and audio[-1] == 0.5


def test_stop_without_start_returns_empty_and_opens_nothing():
    streams = []
    r = make_recorder(streams)
    assert r.stop().shape == (0,)
    assert streams == []


def test_blocks_from_a_stream_already_let_go_never_land_anywhere():
    streams = []
    r = make_recorder(streams)
    r.start()
    streams[0].feed(1600)
    assert r.stop().shape == (1600,)
    streams[0].feed(4800, value=0.9)    # a late block from the closed stream
    r.start()
    assert r.wait_ready(0.0) is False   # and it is not proof of life for the new one
    streams[1].feed(320, value=0.1)
    audio = r.stop()
    assert audio.shape == (320,) and float(audio.max()) == pytest.approx(0.1)


def test_wait_ready_flips_on_the_first_block_and_clears_on_the_next_start():
    streams = []
    r = make_recorder(streams)
    r.start()
    assert r.wait_ready(0.0) is False
    streams[0].feed(160)
    assert r.wait_ready(0.0) is True
    r.stop()
    r.start()
    assert r.wait_ready(0.0) is False


def test_wait_ready_unblocks_a_waiting_thread_when_the_block_lands():
    streams = []
    r = make_recorder(streams)
    r.start()
    ready = []
    t = threading.Thread(target=lambda: ready.append(r.wait_ready(2.0)), daemon=True)
    t.start()
    time.sleep(0.05)
    assert ready == []
    streams[0].feed(160)
    t.join(2.0)
    assert ready == [True]


def test_seconds_recorded_and_elapsed():
    streams, now = [], [100.0]
    r = make_recorder(streams, clock=lambda: now[0])
    assert r.elapsed_seconds == 0.0
    r.start()
    streams[0].feed(8000)
    now[0] = 100.75
    assert abs(r.seconds_recorded - 0.5) < 1e-6
    assert r.elapsed_seconds == pytest.approx(0.75)
    r.stop()
    assert r.elapsed_seconds == 0.0


# ---- start-up timing, measured with a stub device -----------------------------------------------

class SlowDevice(FakeStream):
    """A device that takes `open_s` to start and `first_s` more to deliver its first block,
    on a fake clock: a waking Bluetooth headset, without any real waiting."""

    def __init__(self, callback, now, open_s, first_s):
        super().__init__(callback, autofeed=0)
        self.now, self.open_s, self.first_s = now, open_s, first_s

    def start(self):
        self.now[0] += self.open_s
        super().start()

    def first_block(self, n=1600):
        self.now[0] += self.first_s
        self.feed(n)


def slow_recorder(streams, now, open_s, first_s):
    def factory(sample_rate, callback):
        s = SlowDevice(callback, now, open_s, first_s)
        streams.append(s)
        return s
    return Recorder(16000, 10, stream_factory=factory, clock=lambda: now[0])


def test_the_open_and_first_block_times_are_measured_from_the_press():
    streams, now = [], [10.0]
    r = slow_recorder(streams, now, open_s=0.040, first_s=0.080)
    r.start()
    assert r.last_open_ms == pytest.approx(40.0)
    assert r.last_first_frame_ms is None
    streams[0].first_block()
    assert r.last_first_frame_ms == pytest.approx(120.0)
    assert r.stop().shape == (1600,)
    r.start()                           # reset for the next dictation
    assert r.last_first_frame_ms is None


def test_a_bluetooth_style_slow_start_loses_nothing_that_arrives():
    """A 1.2 s profile switch delays the first block, but every block that does arrive is kept,
    from the first one on, and the measurements say how long it took."""
    streams, now = [], [0.0]
    r = slow_recorder(streams, now, open_s=0.3, first_s=1.2)
    r.start()
    assert r.wait_ready(0.0) is False
    streams[0].first_block(320)
    streams[0].feed(1600)
    assert r.wait_ready(0.0) is True
    assert r.last_open_ms == pytest.approx(300.0)
    assert r.last_first_frame_ms == pytest.approx(1500.0)
    assert r.stop().shape == (1920,)


def test_arming_happens_before_the_stream_starts():
    order = []
    streams = []

    class Watching(FakeStream):
        def start(self):
            order.append(("armed at start", self.callback.recorder.is_recording))
            super().start()

    def factory(sample_rate, callback):
        s = Watching(callback, autofeed=0)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stream_factory=factory)
    r.start()
    assert order == [("armed at start", True)]


# ---- the duration cap ---------------------------------------------------------------------------

def test_cap_runs_on_limit_once_on_another_thread():
    streams, hits = [], []
    fired = threading.Event()
    r = make_recorder(streams, max_seconds=0.1)
    r.on_limit = lambda: (hits.append(threading.get_ident()), fired.set())
    r.start()
    streams[0].feed(800)
    assert not fired.is_set()
    streams[0].feed(800)                # 1600 frames = 0.1 s exactly
    streams[0].feed(800)                # late: dropped, and no second on_limit
    assert fired.wait(1.0)
    assert hits == [hits[0]] and hits[0] != threading.get_ident()
    assert not r.is_recording
    assert streams[0].stop_calls == 0   # the callback never touches the stream
    assert r.stop().shape == (1600,)
    assert released(streams[0])


def test_cap_without_on_limit_just_stops_appending():
    streams = []
    r = make_recorder(streams, max_seconds=0.05)
    r.start()
    streams[0].feed(800)
    streams[0].feed(800)
    assert not r.is_recording
    assert r.stop().shape == (800,)


def test_a_new_recording_after_the_cap_records_again():
    streams = []
    r = make_recorder(streams, max_seconds=0.1)
    r.start()
    streams[0].feed(1600)
    assert r.stop().shape == (1600,)
    r.start()
    assert r.is_recording
    streams[1].feed(320)
    assert r.stop().shape == (320,)


def warning_recorder(streams, max_seconds=0.2, warn_seconds=0.1):
    return Recorder(16000, max_seconds, warn_seconds=warn_seconds,
                    stream_factory=make_factory(streams, autofeed=0))


def test_on_warn_fires_once_ahead_of_the_cap_on_another_thread():
    streams = []
    r = warning_recorder(streams)
    warned, limit = threading.Event(), threading.Event()
    hits = []
    r.on_warn = lambda: (hits.append(threading.get_ident()), warned.set())
    r.on_limit = limit.set
    r.start()
    streams[0].feed(1000)
    assert not warned.is_set()
    streams[0].feed(1000)
    assert warned.wait(1.0) and not limit.is_set()
    streams[0].feed(1200)
    assert limit.wait(1.0)
    assert len(hits) == 1 and hits[0] != threading.get_ident()


def test_the_warning_rearms_for_the_next_recording():
    streams = []
    r = warning_recorder(streams)
    count = []
    r.on_warn = lambda: count.append(1)
    for n in range(2):
        r.start()
        streams[n].feed(1700)
        r.stop()
    assert wait_until(lambda: len(count) == 2)


@pytest.mark.parametrize("warn_seconds", [0, -1, 0.2, 5])
def test_no_warning_when_off_or_not_shorter_than_the_cap(warn_seconds):
    streams = []
    r = warning_recorder(streams, warn_seconds=warn_seconds)
    count = []
    r.on_warn = lambda: count.append(1)
    r.start()
    streams[0].feed(3200)
    time.sleep(0.05)
    assert count == []


# ---- failure paths ------------------------------------------------------------------------------

def test_a_stream_that_fails_to_start_is_closed_and_the_recording_disarmed():
    streams = []

    class BadStart(FakeStream):
        def start(self):
            raise RuntimeError("PortAudio: device unavailable")

    def factory(sample_rate, callback):
        s = (BadStart if not streams else FakeStream)(callback, autofeed=0)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stream_factory=factory)
    with pytest.raises(RuntimeError, match="device unavailable"):
        r.start()
    assert not r.is_open and not r.is_recording and r.elapsed_seconds == 0.0
    assert streams[0].closed            # released, not leaked
    r.start()                           # the next press opens a fresh stream
    streams[1].feed(1600)
    assert r.stop().shape == (1600,)


def test_a_factory_that_raises_leaves_the_recorder_idle():
    def factory(sample_rate, callback):
        raise OSError("no default input device")

    r = Recorder(16000, 10, stream_factory=factory)
    with pytest.raises(OSError):
        r.start()
    assert not r.is_recording and not r.is_open


def test_stop_returns_at_once_even_when_closing_the_stream_blocks():
    """Pa_StopStream on a wedged device can hang. stop() runs under the session's lock, on the
    dispatcher, so it must never wait for it."""
    gate, streams = threading.Event(), []

    class Wedged(FakeStream):
        def stop(self):
            self._assert_not_from_callback("stop")
            self._assert_lock_free("stop")
            gate.wait(5.0)
            super().stop()

    def factory(sample_rate, callback):
        s = Wedged(callback, autofeed=0)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stream_factory=factory)
    r.start()
    streams[0].feed(160)
    t0 = time.monotonic()
    assert r.stop().shape == (160,)
    assert time.monotonic() - t0 < 0.5
    gate.set()
    assert released(streams[0])


def test_close_gives_the_device_back_now_and_is_safe_twice():
    streams = []
    r = make_recorder(streams)
    r.close()                           # never opened: nothing to do
    r.start()
    r.close()
    assert streams[0].closed and streams[0].stop_calls == 1   # synchronous, not on a thread
    assert not r.is_recording
    r.close()


def test_close_waits_for_a_stream_that_stop_is_still_letting_go():
    """stop() closes the stream on a thread of its own. If the program ended meanwhile, sounddevice's
    exit handler would close the same stream beside it, and that ends the process with an abort."""
    gate, streams = threading.Event(), []
    r = Recorder(16000, 10, stream_factory=wedged_first_close(streams, gate))
    r.start()
    r.stop()
    threading.Timer(0.1, gate.set).start()
    r.close()
    assert streams[0].closed


def test_close_waits_only_briefly_for_streams_that_are_stuck(monkeypatch):
    """Half a second for all of them together, not for each."""
    monkeypatch.setattr("sayso.recorder.RELEASE_JOIN_SECONDS", 0.2)
    gate, streams = threading.Event(), []

    class Stuck(FakeStream):
        def stop(self):
            gate.wait(10)
            super().stop()

    def factory(sample_rate, callback):
        streams.append(Stuck(callback))
        return streams[-1]

    r = Recorder(16000, 10, stream_factory=factory)
    for _ in range(4):
        r.start()
        r.stop()
    t0 = time.monotonic()
    r.close()
    assert 0.15 < time.monotonic() - t0 < 0.5 and not any(s.closed for s in streams)
    gate.set()


@pytest.mark.parametrize("slower", ["first", "second"])
def test_close_waits_for_every_stream_that_stop_is_still_letting_go(slower):
    """Two short dictations in a row, then the end: not only the first one, nor only the last."""
    waits = [0.15, 0.05] if slower == "first" else [0.05, 0.15]
    streams = []

    class Slow(FakeStream):
        def stop(self):
            time.sleep(waits[streams.index(self)])
            super().stop()

    def factory(sample_rate, callback):
        streams.append(Slow(callback))
        return streams[-1]

    r = Recorder(16000, 10, stream_factory=factory)
    for _ in range(2):
        r.start()
        r.stop()
    r.close()
    assert [s.closed for s in streams] == [True, True]


@pytest.mark.parametrize("given_up", [True, False])
def test_close_waits_for_a_stream_that_is_still_opening(given_up):
    """Esc, or the end of the program, while the microphone still opens. The helper closes that
    stream when it gets it, and the program must not end beside it."""
    from sayso.recorder import MicOpenAborted

    gate, inside, streams = threading.Event(), threading.Event(), []

    def factory(sample_rate, callback):
        inside.set()
        gate.wait(10)
        streams.append(FakeStream(callback))
        return streams[-1]

    r = Recorder(16000, 10, stream_factory=factory, open_timeout=5.0)
    if given_up:
        with pytest.raises(MicOpenAborted):
            r.start(abort_if=inside.is_set)
    else:
        threading.Thread(target=r.start, daemon=True).start()
        assert inside.wait(2)
        r.stop()
    threading.Timer(0.1, gate.set).start()
    r.close()
    assert [s.closed for s in streams] == [True]


def test_close_looks_at_an_open_that_an_earlier_press_gave_up_on(monkeypatch):
    """Esc while the microphone opens, a short dictation after it, and the end: the first open is
    still under way, and the last close is over."""
    from sayso.recorder import MicOpenAborted

    taken_out, audio = [], types.ModuleType("sounddevice")
    audio._exit_handler = object()
    monkeypatch.setitem(sys.modules, "sounddevice", audio)
    monkeypatch.setattr("sayso.recorder.atexit.unregister", taken_out.append)
    monkeypatch.setattr("sayso.recorder.RELEASE_JOIN_SECONDS", 0.2)
    gate, inside = threading.Event(), threading.Event()

    def factory(sample_rate, callback):
        if not inside.is_set():
            inside.set()
            gate.wait(10)
        return FakeStream(callback)

    r = Recorder(16000, 10, stream_factory=factory, open_timeout=5.0)
    with pytest.raises(MicOpenAborted):
        r.start(abort_if=inside.is_set)
    r.start()
    r.stop()
    r.close()
    gate.set()
    assert taken_out == [audio._exit_handler]


STAND_IN = """
import atexit, sys, threading, time, types
audio = types.ModuleType("sounddevice")
audio._exit_handler = lambda: print("the exit handler ran")
atexit.register(audio._exit_handler)
sys.modules["sounddevice"] = audio
from sayso.recorder import Recorder
takes = {takes}
class Stream:
    start = close = lambda self: None
    def stop(self):
        time.sleep(takes.pop())
r = Recorder(16000, 10, stream_factory=lambda rate, callback: Stream())
for _ in list(takes):
    r.start()
    r.stop()
r.close()
"""


@pytest.mark.parametrize("takes, said", [([0.1], "the exit handler ran\n"), ([30], ""),
                                         ([0.1, 30], "")])
def test_a_program_ends_without_portaudio_while_a_stream_is_stuck(takes, said):
    """The exit handler beside a thread that is still inside PortAudio aborts the process, so it
    may only run when none is, also when another stream was closed in time. macOS takes the device
    back with the process either way."""
    done = subprocess.run([sys.executable, "-c", STAND_IN.format(takes=takes)], capture_output=True,
                          text=True, timeout=30)
    assert (done.returncode, done.stdout, done.stderr) == (0, said, "")


class PortAudioStream:
    """sounddevice's InputStream without a callback: the sound waits in PortAudio's buffer until it
    is read, and what doesn't fit is gone. As in PortAudio, nobody may touch it once it stopped, and
    a microphone that goes away raises nothing: there is just no more sound. `ended`: PortAudio gave
    up by itself, because macOS refused the sound."""

    ROOM = 8192

    def __init__(self, **settings):
        self.settings, self.calls, self.looks = settings, [], 0
        self._waiting, self._lost, self._lock = np.zeros(0, np.float32), False, threading.Lock()
        self.ended, self.after_this_look = False, None

    def arrive(self, sound):
        with self._lock:
            room = self.ROOM - len(self._waiting)
            self._lost |= len(sound) > room
            self._waiting = np.concatenate([self._waiting, sound[:room]])

    def _running(self):
        if self.calls != ["start"]:
            self.calls.append("used while not running")
            raise RuntimeError("PortAudio: stream is not running")

    @property
    def active(self):
        self._running()
        return not self.ended

    @property
    def read_available(self):
        self._running()
        self.looks += 1
        there, then, self.after_this_look = len(self._waiting), self.after_this_look, None
        if then is not None:
            then()
        return there

    def read(self, frames):
        self._running()
        with self._lock:
            assert frames <= len(self._waiting), "a real read would wait here for more sound"
            block, self._waiting = self._waiting[:frames], self._waiting[frames:]
            lost, self._lost = self._lost, False
        return block[:, None], lost

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")

    def close(self):
        self.calls.append("close")


def as_shipped():
    """The module in a copy of its own: conftest.py shuts the microphone in the one everybody uses."""
    spec = importlib.util.spec_from_file_location("recorder_as_shipped", recorder.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def microphone(monkeypatch):
    """The recorder as it ships, on a made-up sounddevice: (recorder, the streams it opened)."""
    streams, audio = [], types.ModuleType("sounddevice")
    audio.InputStream = lambda **settings: streams.append(PortAudioStream(**settings)) or streams[-1]
    monkeypatch.setitem(sys.modules, "sounddevice", audio)
    shipped = as_shipped()
    r = shipped.Recorder(16000, 10, device_probe=lambda: None, refresh_devices=lambda: None)
    yield r, streams
    r.close()


def until(true, seconds=5.0):
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        time.sleep(0.002)
    assert true()


def test_the_sound_thread_never_runs_python(microphone):
    """macOS gives it a few milliseconds, and Python can be held up for longer."""
    r, streams = microphone
    r.start()
    asked = streams[0].settings
    assert "callback" not in asked
    assert (asked["samplerate"], asked["channels"], asked["dtype"]) == (16000, 1, "float32")


def test_the_fetching_does_not_keep_a_program_that_ends_alive(microphone):
    r, _ = microphone
    r.start()
    assert r._stream._fetcher.daemon


class Foundation(types.ModuleType):
    """macOS's list of what an app is busy with."""
    NSActivityUserInitiatedAllowingIdleSystemSleep, NSActivityLatencyCritical = 0xEFFFFF, 0xFF00000000

    def __init__(self, streams, broken=False):
        super().__init__("Foundation")
        self.NSProcessInfo, self.busy, self.seen = self, [], []
        self._streams, self._broken = streams, broken

    def processInfo(self):
        return self

    def beginActivityWithOptions_reason_(self, options, reason):
        if self._broken:
            raise RuntimeError("no such thing")
        self.busy.append((options, reason))
        self.seen.append(list(self._streams[-1].calls))
        return self.busy[-1]

    def endActivity_(self, activity):
        self.busy.remove(activity)
        self.seen.append(list(self._streams[-1].calls))


def test_macos_does_not_slow_sayso_down_while_it_records(monkeypatch, microphone):
    """With the recording bar off Sayso shows no window, and macOS lets such an app nap: a short wait
    can then last for seconds."""
    r, streams = microphone
    monkeypatch.setitem(sys.modules, "Foundation", busy := Foundation(streams))
    for n in range(2):
        r.start()
        until(lambda: busy.busy == [(0xFF00EFFFFF, "Recording")])
        r.stop()
        until(lambda: not busy.busy)
        assert busy.seen == [["start"], ["start"]] * (n + 1)


@pytest.mark.parametrize("how", ["fails", "hangs"])
@pytest.mark.parametrize("where", ["start", "stop", "close"])
def test_a_microphone_that_breaks_does_not_keep_the_app_awake(monkeypatch, microphone, how, where):
    """macOS can hang for good while a microphone opens or closes, and nobody would ever tell it that
    the recording is over."""
    r, streams = microphone
    monkeypatch.setitem(sys.modules, "Foundation", busy := Foundation(streams))
    over, reached = threading.Event(), threading.Event()

    def broken(self):
        self.calls.append(where)
        reached.set()
        if how == "fails":
            raise OSError("no such device")
        over.wait(10)

    monkeypatch.setattr(PortAudioStream, where, broken)
    mic = r._factory(16000, lambda *args: None)

    def one_recording():
        with contextlib.suppress(OSError):
            mic.start()
            until(lambda: busy.busy)
            mic.stop()
            mic.close()

    recording = waiting(one_recording)
    try:
        assert reached.wait(5) and not busy.busy
        assert len(busy.seen) == (0 if where == "start" else 2)
    finally:
        over.set()
        recording.join(15)


@pytest.mark.parametrize("loaded", [False, True])
def test_it_records_without_that_promise_too(monkeypatch, microphone, loaded):
    """In a terminal nothing has loaded Foundation, and loading it would hold up the first press."""
    r, streams = microphone
    searched = []
    monkeypatch.setattr(sys, "meta_path", [
        types.SimpleNamespace(find_spec=lambda name, *_: searched.append(name)), *sys.meta_path])
    if loaded:
        monkeypatch.setitem(sys.modules, "Foundation", Foundation(streams, broken=True))
    else:
        monkeypatch.delitem(sys.modules, "Foundation", raising=False)
    r.start()
    streams[0].arrive(np.ones(160, np.float32))
    until(lambda: r._frames == 160)
    assert len(r.stop()) == 160 and "Foundation" not in searched


def test_nothing_is_lost_while_sayso_is_held_up_for_less_than_half_a_second(microphone):
    r, streams = microphone
    sound = np.arange(1, 16001, dtype=np.float32)
    r.start()
    for part in np.split(sound, 2):
        with r._lock:                       # nobody can add to the recording meanwhile
            for block in np.split(part, 25):
                streams[0].arrive(block)
            time.sleep(0.02)
        until(lambda end=part[-1]: r._frames >= end)
    np.testing.assert_array_equal(r.stop(), sound)


def test_a_stop_ends_the_fetching_before_it_ends_the_stream(microphone):
    """Nobody may still be reading PortAudio's stream when it ends: that can crash the app."""
    r, streams = microphone
    for n in range(3):
        r.start()
        stream, inside, go_on = streams[n], threading.Event(), threading.Event()
        read = stream.read

        def slow_read(frames, read=read, inside=inside, go_on=go_on):
            inside.set()
            go_on.wait(5)
            return read(frames)

        stream.read = slow_read
        stream.arrive(np.ones(1600, np.float32))
        assert inside.wait(5)
        r.stop()                            # closes the stream on a thread of its own
        time.sleep(0.05)
        assert stream.calls == ["start"]
        go_on.set()
        until(lambda stream=stream: stream.calls == ["start", "stop", "close"])


def test_a_stop_before_the_fetching_has_begun_still_ends_the_stream(microphone):
    r, streams = microphone
    mic = r._factory(16000, lambda *args: None)
    mic._stream.start()
    mic._fetcher = threading.Thread(target=mic._fetch)
    mic.stop()
    mic.close()
    mic._fetcher.start()                    # late: it finds that all is over
    mic._fetcher.join(5)
    assert streams[0].calls == ["start", "stop", "close"] and not mic._fetcher.is_alive()


def test_sound_that_is_lost_all_the_same_is_noted_once_a_recording(microphone, capsys):
    r, streams = microphone
    r.start()
    for _ in range(2):
        with r._lock:
            streams[0].arrive(np.ones(9000, np.float32))
        until(lambda: not len(streams[0]._waiting))
        until(lambda: r._frames % 8192 == 0 and r._frames)
    r.stop()
    assert capsys.readouterr().err.count("sound is missing") == 1


def test_what_a_microphone_gave_before_it_went_away_is_kept(microphone):
    r, streams = microphone
    r.start()
    streams[0].arrive(np.ones(800, np.float32))
    until(lambda: r._frames == 800)
    looks = streams[0].looks
    until(lambda: streams[0].looks > looks + 2)     # nothing more comes, and nothing is wrong
    r.catch_up(0.05)
    assert len(r.stop()) == 800


def test_an_error_while_fetching_ends_the_recording_with_what_it_has(monkeypatch, microphone,
                                                                     capsys):
    r, streams = microphone
    monkeypatch.setitem(sys.modules, "Foundation", busy := Foundation(streams))
    r.start()
    streams[0].arrive(np.ones(800, np.float32))
    until(lambda: r._frames == 800)
    stop = waiting(r.catch_up, 30)
    until(r._stream._asked.is_set)
    streams[0].calls.append("broken")
    stop.join(5)
    assert not stop.is_alive()                      # a stop that waits at that moment goes on
    until(lambda: not r._stream._fetcher.is_alive())
    assert r.interrupted == recorder.ENDED          # no more sound can come: see below
    assert busy.seen and not busy.busy              # and macOS may slow Sayso down again
    began = time.monotonic()
    r.catch_up(30)                                  # nobody waits for a thread that is gone
    assert time.monotonic() - began < 5
    assert len(r.stop()) == 800
    assert capsys.readouterr().err.count("the microphone stopped") == 1


def test_the_fetching_rests_while_there_is_nothing(microphone):
    """It would keep a core busy for the whole recording."""
    r, streams = microphone
    r.start()
    before, began = streams[0].looks, time.monotonic()
    time.sleep(0.2)
    looks, passed = streams[0].looks - before, time.monotonic() - began
    assert looks <= passed / recorder.FETCH_EVERY_S + 2


# ---- the microphone is interrupted ---------------------------------------------------------------
# Another program changes its rate, or the headset goes away. The recording then ends by itself with
# what it has, and says so. Nobody who dictates normally may ever see that.

def ends(r):
    """Set when the recorder ends its recording by itself."""
    over = threading.Event()
    r.on_limit = over.set
    return over


def test_a_recording_whose_sound_ended_by_itself_ends_with_all_of_it(microphone):
    r, streams = microphone
    over, ended = ends(r), []
    r.start()
    stream = streams[0]
    stream.arrive(np.ones(800, np.float32))
    until(lambda: r._frames == 800)

    def the_last_of_it():                       # comes when this look has already found nothing
        stream.arrive(np.ones(160, np.float32))
        stream.ended = True
        ended.append(time.monotonic())

    stream.after_this_look = the_last_of_it
    assert over.wait(5)
    # Not at once: an end of ours at the very moment of the refusal can hang.
    assert time.monotonic() - ended[0] >= 0.3
    assert r.interrupted == recorder.ENDED and not r.is_recording
    assert len(r.stop()) == 960


def test_a_stop_right_after_that_end_is_the_only_one(microphone, monkeypatch):
    """The key is let go before the recording ends by itself, and the next one has begun by then."""
    r, streams = microphone
    monkeypatch.setitem(type(r).start.__globals__, "ENDED_WAIT_S", 1.0)     # time for a busy Mac
    over = ends(r)
    r.start()
    streams[0].arrive(np.ones(800, np.float32))
    streams[0].ended = True
    until(lambda: r.interrupted)
    began = time.monotonic()
    r.catch_up(30)                              # no more sound is on its way
    assert time.monotonic() - began < 5
    assert len(r.stop()) == 800 and r.interrupted == recorder.ENDED
    r.start()
    assert not r.interrupted
    assert not over.wait(1.1) and r.is_recording


def test_a_stop_does_not_wait_for_a_fetching_thread_that_is_done(microphone, monkeypatch):
    """It is alive for a moment longer: it tells macOS just then that the recording is over."""
    r, streams = microphone
    here = type(r).start.__globals__
    monkeypatch.setitem(here, "ENDED_WAIT_S", 60.0)
    monkeypatch.setitem(here, "_stay_awake", lambda: lambda: time.sleep(2))
    r.start()
    streams[0].arrive(np.ones(800, np.float32))
    streams[0].ended = True
    until(lambda: r._stream._over.is_set())
    time.sleep(0.05)
    assert r._stream._fetcher.is_alive()
    began = time.monotonic()
    r.catch_up(1.5)
    assert time.monotonic() - began < 0.5
    assert len(r.stop()) == 800


def test_the_microphone_of_an_earlier_recording_says_nothing_about_this_one(monkeypatch):
    """It is let go on a thread of its own, and that can take longer than the next press. Wrong sound
    ends a recording at once: only after an end of PortAudio's own does Sayso wait a little."""
    streams = []
    r = make_recorder(streams)
    monkeypatch.setitem(type(r).start.__globals__, "ENDED_WAIT_S", 60.0)
    over = ends(r)
    r.start()
    streams[0].feed(800)
    r.stop()
    r.start()
    streams[1].feed(800)
    streams[0].callback.interrupted(recorder.MORE)
    assert not over.wait(0.1) and not r.interrupted and r.is_recording
    streams[1].callback.interrupted(recorder.MORE)
    assert over.wait(5) and r.interrupted == recorder.MORE
    r.close()


def test_a_microphone_that_ends_before_its_first_sound_is_a_press_that_heard_nothing(microphone):
    """That one has its own message, which says what to do."""
    r, streams = microphone
    over = ends(r)
    r.start()
    streams[0].ended = True
    until(lambda: not r._stream._fetcher.is_alive())
    assert not r.wait_ready(recorder.ENDED_WAIT_S + 0.1)
    assert not over.is_set() and not r.interrupted and r.is_recording


def test_at_the_length_limit_there_is_one_end_and_no_message(microphone):
    r, streams = microphone
    said, r.max_frames = [], 800
    r.on_limit = lambda: said.append(r.interrupted)
    r.start()
    streams[0].arrive(np.ones(800, np.float32))
    until(lambda: said)
    streams[0].ended = True
    until(lambda: not r._stream._fetcher.is_alive())
    time.sleep(recorder.ENDED_WAIT_S + 0.1)
    assert said == [""] and not r.interrupted


@pytest.fixture
def timed(microphone, monkeypatch):
    """The same with a clock that only the test moves: (recorder, one step of the recording)."""
    r, streams = microphone
    now = [100.0]
    monkeypatch.setitem(type(r).start.__globals__, "_now", lambda: now[0])

    def step(seconds, sound):
        """`seconds` pass, `sound` seconds of sound come, and our thread looks at both."""
        looks = streams[-1].looks
        now[0] += seconds
        streams[-1].arrive(np.ones(round(sound * 16000), np.float32))
        until(lambda: streams[-1].looks > looks + 1 or not r._stream._fetcher.is_alive())

    step.now = now
    return r, step


def test_a_microphone_whose_rate_went_up_ends_the_recording(timed):
    """PortAudio goes on with the old rate: everything is there, twice as long and half as fast."""
    r, step = timed
    over = ends(r)
    r.start()
    for _ in range(70):
        step(0.1, 0.1)
    assert not r.interrupted
    steps = 0
    while not r.interrupted and steps < 40:
        step(0.1, 0.2)
        steps += 1
    assert r.interrupted == recorder.MORE and 9 <= steps <= 12
    assert over.wait(5) and not r.is_recording
    assert len(r.stop()) == 16000 * 7 + 3200 * steps


def test_the_time_counts_from_before_the_microphone_starts(timed, monkeypatch):
    """The first of the sound is there before PortAudio is done with the start."""
    r, step = timed
    over, starts = ends(r), PortAudioStream.start

    def takes_half_a_second(stream):
        starts(stream)
        step.now[0] += 0.5
        stream.arrive(np.ones(8000, np.float32))

    monkeypatch.setattr(PortAudioStream, "start", takes_half_a_second)
    r.start()
    until(lambda: r._frames == 8000)
    for _ in range(9):
        step(0.1, 0.2)
    assert not r.interrupted
    step(0.1, 0.25)
    assert over.wait(5) and r.interrupted == recorder.MORE


@pytest.mark.parametrize("lost", [False, True])
def test_a_microphone_that_leaves_sound_out_ends_the_recording(timed, monkeypatch, lost):
    """Not when PortAudio lost some of it: then this Mac was too busy, and that is nobody's switch. The
    half second that PortAudio needs for the start is no look of ours that came late."""
    r, step = timed
    over, starts = ends(r), PortAudioStream.start
    monkeypatch.setattr(PortAudioStream, "start",
                        lambda stream: (starts(stream), step.now.append(step.now.pop() + 0.5)))
    r.start()
    for _ in range(12):
        step(0.1, 0.1)
    if lost:
        step(0.1, 0.6)                          # more than PortAudio's buffer holds
    steps = 0
    while not r.interrupted and steps < 14:
        step(0.1, 0.1 if steps in (5, 6) else 0)
        steps += 1
    if lost:
        assert not r.interrupted and r.is_recording
    else:
        assert r.interrupted == recorder.LESS and 12 <= steps <= 13
        assert over.wait(5) and len(r.stop()) == 14 * 1600


def test_a_microphone_that_gives_nothing_any_more_ends_the_recording(timed):
    """It went away, and PortAudio did not notice."""
    r, step = timed
    over = ends(r)
    r.start()
    for _ in range(12):
        step(0.1, 0.1)
    steps = 0
    while not r.interrupted and steps < 60:
        step(0.05, 0)
        steps += 1
    assert r.interrupted == recorder.LESS and 19 <= steps <= 22
    assert over.wait(5) and len(r.stop()) == 19200


# What `_Pace` says about a made-up recording. No thread and no waiting, so these can be long.

DOUBLE, NORMAL = 2.0, 1.0


def says(seconds, speed=lambda t: NORMAL, *, step=0.013, held=(), pieces=1, room=math.inf,
         loses=(), every=0.01):
    """(what, when), or ("", None) for a recording that nobody ends.

    The microphone hands over its sound every `step` seconds, `speed(t)` seconds of sound a second.
    Our thread looks `every` so many, but not from and to the times in `held`. What waited is then
    read in `pieces`, a millisecond apart. PortAudio's buffer has `room` for so many seconds. It says
    when that was too little, and also at the times in `loses`."""
    pace, held = recorder._Pace(0.0, 0.0), sorted(held)
    t = given = waiting = 0.0
    left, lost = 1, False
    while t < seconds:
        t += 0.001 if left > 1 else every
        left = max(left - 1, 1)
        while held and t >= held[0][0]:
            t, left = max(t, held[0][1]), pieces
            held = held[1:]
        while given + step <= t:
            given += step
            waiting += step * speed(given)
            waiting, lost = min(room, waiting), lost or waiting > room
        sound = waiting / left
        waiting -= sound
        what = pace.look(sound, t, lost or any(t - every < at <= t for at in loses))
        lost = False
        if what:
            return what, t
    return "", None


STEPS = [0.001, 0.013, 0.043, 0.13, 0.26]      # a MacBook, a USB microphone, a headset, an old one
PORTAUDIO = 8192 / 16000


@pytest.mark.parametrize("step", [0.013, 0.26])
@pytest.mark.parametrize("speed", [NORMAL, 0.9978, 1.001, 48000 / 44100],
                         ids=["right", "a busy Mac loses some", "a fast clock", "44,100 to 48,000"])
def test_a_normal_recording_is_never_ended_however_long_it_is(step, speed):
    """0.9978: the most sound that a busy Mac lost in our trials, second after second. The last one
    is 9% too slow: the words are all there."""
    assert says(1000, lambda t: speed, step=step, every=0.05) == ("", None)


@pytest.mark.parametrize("step", [0.013, 0.26])
@pytest.mark.parametrize("room", [PORTAUDIO, math.inf])
@pytest.mark.parametrize("pieces", [1, 7])
@pytest.mark.parametrize("held", [0.3, 1, 2, 4])
def test_sound_that_was_only_late_is_not_too_much(held, pieces, room, step):
    """Our thread did not get its turn, and then reads what waited. Right after the first piece the
    sound is far behind, and a moment later all of it is there."""
    for at in (0.0, 2.95, 8.5):
        assert says(at + held + 8, step=step, held=[(at, at + held)], pieces=pieces, room=room) \
            == ("", None)
    again = [(at, at + held) for at in np.arange(1.0, 20.0, held + 0.7)]
    assert says(30, step=step, held=again, pieces=pieces, room=room) == ("", None)


@pytest.mark.parametrize("room, latest", [(math.inf, 1.6), (PORTAUDIO, 5.2)])
@pytest.mark.parametrize("held", [1, 2, 4])
def test_a_rate_that_goes_up_right_after_that_is_still_noticed(held, room, latest):
    """What was lost meanwhile has to be made up for first: up to 3.5 s of it."""
    over = 3.0 + held
    what, when = says(30, lambda t: DOUBLE if t > over else NORMAL, held=[(3.0, over)], pieces=7,
                      room=room)
    assert what == recorder.MORE and over + 0.7 <= when <= over + latest


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("change, soonest, latest", [
    (96000 / 48000, 0.7, 1.4), (48000 / 24000, 0.7, 1.4), (24000 / 16000, 1.4, 2.6),
    (48000 / 40000, 3.5, 6.5)])
def test_a_rate_that_goes_up_is_noticed_after_one_second_too_much(change, soonest, latest, step):
    for at in (0.0, 2.0, 20.0):
        what, when = says(at + 10, lambda t, at=at: change if t > at else NORMAL, step=step)
        assert what == recorder.MORE and at + soonest <= when <= at + latest


@pytest.mark.parametrize("step", STEPS)
def test_a_microphone_that_is_gone_is_noticed_after_one_second_without_sound(step):
    """Also when this Mac was busy right before."""
    for held in [], [(5.0, 5.5)]:
        what, when = says(20, lambda t: NORMAL if t < 6 else 0, step=step, held=held)
        assert what == recorder.LESS and 6.7 <= when <= 7.1


@pytest.mark.parametrize("held, every, latest", [
    ([(n, n + 0.3) for n in range(5, 60)], 0.01, 6.9),      # held up in every second
    ([(5.0, 5.5)], 0.09, 7.3)])                             # looks far apart, but in time
def test_a_microphone_that_is_gone_is_noticed_also_on_a_busy_mac(held, every, latest):
    """A look that comes late adds nothing, but it doesn't start the count again."""
    gone = 5 if every == 0.01 else 6
    what, when = says(60, lambda t: NORMAL if t < gone else 0, held=held, every=every)
    assert what == recorder.LESS and gone + 0.7 <= when <= latest


def test_a_slow_start_delays_the_sign_for_too_much_sound():
    """The two seconds without sound have to be made up for first."""
    what, when = says(20, lambda t: DOUBLE if t > 2 else 0)
    assert what == recorder.MORE and 4.7 <= when <= 5.4


def test_sound_left_out_right_after_too_much_is_noticed():
    """A rate that goes up and right back: only what no later look reached again counts."""
    what, when = says(20, lambda t: DOUBLE if 5 < t <= 5.6 else
                      0 if 5.6 < t <= 6.2 or 6.4 < t <= 7.0 else NORMAL)
    assert what == recorder.LESS and when <= 7.1


def left_out(*holes):
    """The speed of a microphone that gives nothing in `holes`, from and to these times."""
    return lambda t: 0 if any(a < t <= b for a, b in holes) else NORMAL


# Together 1.2 s without sound, and never one second of it at a time.
HOLES = (0.0, 0.6), (0.8, 1.4)


@pytest.mark.parametrize("step", STEPS[:4])
@pytest.mark.parametrize("at", [1.5, 4.0, 30.0])
def test_sound_that_is_left_out_is_noticed_after_one_second_of_it(at, step):
    """A rate that goes up and right back can do that, also at the start of a recording."""
    what, when = says(at + 10, left_out(*((at + a, at + b) for a, b in HOLES)), step=step)
    assert what == recorder.LESS and at + 1.0 <= when <= at + 1.5


def test_sound_that_is_left_out_adds_up_for_five_seconds():
    what, when = says(20, left_out((6, 6.55), (10, 10.55)))
    assert what == recorder.LESS and 10.4 <= when <= 10.6


def test_a_start_that_takes_long_leaves_nothing_out():
    """Neither before the first sound nor for our punctual looks: the thread was not there yet."""
    late = (2.0, 2.2), (2.3, 2.6)
    assert says(20, left_out((0, 2.0), *late), step=0.043) == ("", None)
    pace, t = recorder._Pace(0.0, 2.0), 2.0     # PortAudio took two seconds for the start
    for n in range(1, 500):
        t = 2.0 + n / 100
        if pace.look(0.01 if left_out((3.5, 4.1), (4.3, 4.9))(t) else 0, t, False):
            break
    assert 4.6 <= t <= 4.75


@pytest.mark.parametrize("holes", [
    [(6, 6.6), (6.8, 7.1)],                                 # 0.9 s
    [(n, n + 0.4) for n in range(3, 60, 3)],                # 0.8 s in each five seconds
    [(n, n + 0.15) for n in range(3, 300)]])                # 0.75 s, for minutes
def test_a_little_less_sound_is_no_interruption(holes):
    assert says(holes[-1][1] + 8, left_out(*holes), step=0.013) == ("", None)


@pytest.mark.parametrize("held, loses, soonest", [
    ([(9.9, 10.15)], [], 11.0),                 # our thread came a little late, within its time
    ([(5.2, 5.6)], [], 11.0),                   # that was more than five seconds before
    ([(7.0, 7.4)], [], 12.7),                   # it counts when these five seconds are over
    ([(9.9, 10.25)], [], None), ([(11.1, 11.45)], [], None),
    ([], [5.6], 11.0), ([], [7.4], 12.7), ([], [10.7], None)])
def test_sound_left_out_does_not_count_when_this_mac_was_busy_then(held, loses, soonest):
    """One of our looks came late, or PortAudio lost some: the rest can be the Mac's doing too."""
    holes = left_out(*((10.0 + a, 10.0 + b) for a, b in HOLES))
    what, when = says(25, holes, held=held, loses=loses, every=0.005)
    assert what == (recorder.LESS if soonest else "")
    assert soonest is None or soonest <= when <= soonest + 0.5


def test_a_headset_that_wakes_up_may_pause():
    """It gives a little sound, then nothing for a while, and then goes on."""
    assert says(20, lambda t: 0 if 0.5 < t < 4 else NORMAL, step=0.13) == ("", None)


@pytest.mark.parametrize("over, still", [
    (12, [(at, at + 0.35) for at in np.arange(5.0, 12.0, 0.4)]),
    (8, [(5.0, 5.35), (9.0, 9.35), *((at, at + 0.25) for at in np.arange(5.4, 8.0, 0.3))])])
def test_a_mac_that_stands_still_is_no_microphone_that_is_gone(over, still):
    """No program gets its turn, macOS's sound included. It goes on later, and so does the
    recording."""
    assert says(30, lambda t: 0 if 5 < t < over else NORMAL, held=still) == ("", None)


# ---- the end of a recording ------------------------------------------------------------------------

def waiting(wait, *args):
    thread = threading.Thread(target=wait, args=args, daemon=True)
    thread.start()
    return thread


def test_the_recording_ends_with_the_sound_of_the_moment_it_is_stopped(microphone):
    """The device works in steps: what was said since the last one is still on its way."""
    r, streams = microphone
    r.start()
    streams[0].arrive(np.ones(160, np.float32))
    until(lambda: r._frames == 160)
    wait = waiting(r.catch_up, 30)
    wait.join(0.1)
    assert wait.is_alive()
    streams[0].arrive(np.ones(160, np.float32))
    wait.join(5)
    assert not wait.is_alive() and len(r.stop()) == 320


def test_what_piled_up_while_sayso_was_held_up_is_not_yet_the_last_of_it(microphone):
    r, streams = microphone
    r.start()
    stream, blocks = streams[0], [np.full(160, n, np.float32) for n in range(1, 15)]
    for first in (0, 7):                    # and the same again: each wait is for its own moment
        with r._lock:                       # the thread is stuck with the first of these blocks
            stream.arrive(blocks[first])
            until(lambda: not len(stream._waiting))
            for block in blocks[first + 1:first + 6]:
                stream.arrive(block)
            wait = waiting(r._stream.catch_up, 30)
            until(r._stream._asked.is_set)
        until(lambda first=first: r._frames == 160 * (first + 6))
        wait.join(0.1)
        assert wait.is_alive()
        stream.arrive(blocks[first + 6])
        wait.join(5)
        assert not wait.is_alive()
    np.testing.assert_array_equal(r.stop(), np.concatenate(blocks))


def test_a_microphone_that_gives_nothing_more_does_not_hold_up_the_stop(microphone):
    r, _ = microphone
    r.start()
    began = time.monotonic()
    r.catch_up(0.05)
    assert 0.05 <= time.monotonic() - began < 5


def test_a_look_that_began_before_the_stop_does_not_count(microphone):
    """What it brings can be older than the stop: only the next look shows what was there then."""
    r, streams = microphone
    r.start()
    stream, reading, go_on = streams[0], threading.Event(), threading.Event()
    real = stream.read

    def read(frames):
        got = real(frames)
        reading.set()
        go_on.wait(5)
        return got

    stream.read = read
    stream.arrive(np.full(160, 1, np.float32))
    assert reading.wait(5)
    stream.arrive(np.full(160, 2, np.float32))      # there when the stop comes, after that look
    wait = waiting(r._stream.catch_up, 30)
    until(r._stream._asked.is_set)
    go_on.set()
    until(lambda: r._frames == 320)
    wait.join(0.1)
    assert wait.is_alive()                          # the device was still collecting the next step
    stream.arrive(np.full(160, 3, np.float32))
    wait.join(5)
    assert not wait.is_alive() and len(r.stop()) == 480


def test_a_hold_up_longer_than_the_wait_costs_nothing(microphone):
    """Python can be held up for the whole wait. The thread then gets its turn before the stop."""
    r, streams = microphone
    r.start()
    until(lambda: streams[0].looks)
    asked = []

    class HeldUp(threading.Event):
        def wait(self, timeout=None):
            asked.append(timeout)
            if len(asked) == 1:             # the time is up, and nobody has had a turn yet
                return False
            r._lock.release()
            until(lambda: r._frames == 480)
            r._lock.acquire()
            return False

    r._stream._caught_up = HeldUp()
    with r._lock:                           # the thread can't hand over what it has
        streams[0].arrive(np.ones(480, np.float32))
        r._stream.catch_up(0.3)
    assert asked[0] == 0.3 and 0 < asked[1] < 0.1
    assert len(r.stop()) == 480


def test_a_recording_that_is_cancelled_ends_the_wait(microphone):
    r, _ = microphone
    r.start()
    wait = waiting(r.catch_up, 30)
    until(r._stream._asked.is_set)
    r.stop()
    wait.join(5)
    assert not wait.is_alive()


def test_there_is_nothing_to_wait_for_at_the_cap_or_without_a_recording(microphone):
    r, streams = microphone
    other = make_recorder([])               # a stream of another kind: it has nothing on its way
    other.start()
    began = time.monotonic()
    other.catch_up(30)
    r.catch_up(30)
    r.max_frames = 320
    r.start()
    streams[0].arrive(np.ones(480, np.float32))
    until(lambda: r._limit_fired)
    r.catch_up(30)
    assert time.monotonic() - began < 5
    assert len(r.stop()) == 320


# ---- what Sayso asks PortAudio for ---------------------------------------------------------------

# How PortAudio makes two sizes out of what Sayso asks for: the step in which the device works, in
# the device's samples (pa_mac_core.c, CalculateOptimalBufferSize), and the buffer that is read, in
# ours (pa_mac_core_utilities.c, computeRingBufferSize). `delay` is the device's own, in its samples.
def portaudio_sizes(settings, delay, smallest=15, largest=4096):
    left = max(1, math.ceil(settings["latency"] * settings["samplerate"]) - delay)
    block = settings.get("blocksize") or 1
    step = min(largest, max(smallest, -(-left // block) * block))
    room = max(int(settings["latency"] * settings["samplerate"] * 2 + 0.5), 3 * step)
    return step, 2 ** math.ceil(math.log2(room))


@pytest.mark.parametrize("rate, delay", [(48000, 1513), (48000, 0), (44100, 300), (24000, 4000),
                                         (24000, 0), (16000, 2000), (16000, 0), (8000, 0)])
def test_every_microphone_has_room_for_half_a_second_and_is_waited_for(microphone, rate, delay):
    """The first is a MacBook's own. Asked for nothing, PortAudio gives it steps of 15 samples."""
    r, streams = microphone
    r.start()
    step, room = portaudio_sizes(streams[0].settings, delay)
    assert step >= 160 and room >= 8192
    # How long a stop may have to wait: two looks for sound and the step in between.
    assert step / rate + 2 * recorder.FETCH_EVERY_S < session.LAST_SOUND_WAIT_S
    # And how much later the first sound of a press gets here: a step, one of our blocks and a look.
    first = step / rate + streams[0].settings["blocksize"] / 16000 + recorder.FETCH_EVERY_S
    assert first < session.LAST_SOUND_WAIT_S


@pytest.mark.parametrize("rate", [8000, 22050, 44100, 48000, 96000])
def test_another_sample_rate_opens_the_microphone_as_before(microphone, rate):
    """What Sayso asks PortAudio for fits 16,000 samples a second only. At 48,000 it would cost an
    old headset a third of the sound."""
    r = as_shipped().Recorder(rate, 10, device_probe=lambda: None, refresh_devices=lambda: None)
    r.start()
    (stream,) = microphone[1]
    callback = stream.settings.pop("callback")
    assert stream.settings == {"samplerate": rate, "channels": 1, "dtype": "float32"}
    sound = np.arange(1, rate + 1, dtype=np.float32)
    for at in range(0, rate, 4096):
        callback(sound[at:at + 4096, None], len(sound[at:at + 4096]), None, None)
    began = time.monotonic()
    r.catch_up(30)                                  # it comes at once or not at all: no wait
    assert time.monotonic() - began < 5
    assert np.array_equal(r.stop(), sound)
    until(lambda: stream.calls == ["start", "stop", "close"])
    assert not stream.looks                         # nobody fetches


def test_sounddevice_still_has_the_exit_handler_that_close_takes_out():
    """Read, not imported: importing it starts PortAudio."""
    source = pathlib.Path(importlib.util.find_spec("sounddevice").origin).read_text("utf-8")
    assert "\ndef _exit_handler():" in source and "atexit.register(_exit_handler)" in source


def test_close_tolerates_a_stream_that_already_completed():
    class DeadStream(FakeStream):
        def stop(self):
            raise RuntimeError("PortAudio: stream is not active")

        def close(self):
            raise RuntimeError("PortAudio: stream already closed")

    r = Recorder(16000, 10, stream_factory=lambda sr, cb: DeadStream(cb, autofeed=0))
    r.start()
    r.close()
    assert not r.is_open and not r.is_recording


def test_the_callback_never_raises():
    streams = []
    r = Recorder(16000, max_seconds=0.01, stream_factory=make_factory(streams, autofeed=0))
    r.start()
    streams[0].callback(np.zeros((160, 1), dtype=np.float32), 160, None, None)
    streams[0].callback(np.zeros((160, 1), dtype=np.float32), 160, None, None)
    r.close()


# ---- prepare --------------------------------------------------------------------------------------

def test_prepare_loads_the_audio_library_and_notes_the_device_without_a_stream():
    streams, inits = [], []
    r = Recorder(16000, 10, stream_factory=make_factory(streams), device_probe=lambda: 41,
                 audio_init=lambda: inits.append(1))
    r.prepare()
    assert inits == [1] and streams == [] and r._last_device == 41


def test_a_failing_prepare_is_a_note_not_an_error(capsys):
    def boom():
        raise OSError("PortAudio library not found")

    r = Recorder(16000, 10, stream_factory=make_factory([]), audio_init=boom)
    r.prepare()
    assert "could not load the audio library yet (OSError)" in capsys.readouterr().err


# ---- a block in flight belongs to the dictation it was read for ------------------------------------

class InterleavingLock:
    """The recorder's real lock with a one-shot hook that runs just before a waiter is let in."""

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
    r.start()
    real_lock = r._lock
    r._lock = InterleavingLock(real_lock)
    for s in streams:
        s._lock = real_lock
    streams[0].feed(1600)
    # Read while take 1 was armed; the user stops and presses again before the callback gets
    # the lock. It belongs to take 1, which is over.
    r._lock.arm(lambda: (r.stop(), r.start()))
    streams[0].feed(4800, value=0.9)
    assert r.wait_ready(0.0) is False
    streams[1].feed(320)
    assert r.wait_ready(0.0) is True
    audio = r.stop()
    assert audio.shape == (320,) and float(audio.max()) == 0.5


# ---- the default input device changes between dictations ---------------------------------------

class Device:
    def __init__(self, ident):
        self.id = ident


def device_recorder(streams, device, refreshes):
    return Recorder(16000, 10, stream_factory=make_factory(streams, autofeed=0),
                    device_probe=lambda: device.id, refresh_devices=lambda: refreshes.append(1))


def listing_recorder(streams, device):
    """PortAudio lists the devices when it is loaded, and again only when it is asked to. Without a
    microphone in its list, no stream opens."""
    listed, real = [device.id], make_factory(streams, autofeed=0)

    def factory(rate, callback):
        if listed[0] is None:
            raise RuntimeError("Error querying device -1")
        return real(rate, callback)

    return Recorder(16000, 10, stream_factory=factory, audio_init=lambda: None,
                    device_probe=lambda: device.id,
                    refresh_devices=lambda: listed.__setitem__(0, device.id))


@pytest.mark.parametrize("presses", [0, 2], ids=["no press before", "after two presses"])
def test_a_microphone_connected_after_the_start_works_on_the_next_press(presses):
    """Sayso was opened with no microphone. Every later press failed, until it was opened again."""
    streams, dev = [], Device(None)
    r = listing_recorder(streams, dev)
    r.prepare()
    for _ in range(presses):   # there is still none
        with pytest.raises(RuntimeError):
            r.start()
    dev.id = 57
    r.start()
    assert r.is_open and len(streams) == 1


def test_the_same_microphone_connected_again_works_on_the_next_press():
    """The devices were listed again while it was away. It can come back with the number it had, so
    the number does not say that the list is old: the press that failed does."""
    streams, dev = [], Device(41)
    r = listing_recorder(streams, dev)
    r.prepare()
    dev.id = None
    r.mark_stale()             # a press that heard nothing
    with pytest.raises(RuntimeError):
        r.start()
    dev.id = 41
    r.start()
    assert r.is_open and len(streams) == 1


def test_an_unchanged_device_opens_without_re_enumerating():
    streams, refreshes, dev = [], [], Device(41)
    r = device_recorder(streams, dev, refreshes)
    r.prepare()
    for _ in range(2):
        r.start()
        r.stop()
    assert refreshes == [] and len(streams) == 2


def test_a_new_default_device_is_picked_up_on_the_next_press():
    streams, refreshes, dev = [], [], Device(41)
    r = device_recorder(streams, dev, refreshes)
    r.prepare()
    r.start()
    r.stop()
    dev.id = 77                         # AirPods connected between two dictations
    r.start()
    assert refreshes == [1]             # PortAudio re-enumerated before the open
    r.stop()
    r.start()
    assert refreshes == [1]             # and only once


def test_a_device_change_since_start_up_is_seen_on_the_first_press():
    streams, refreshes, dev = [], [], Device(41)
    r = device_recorder(streams, dev, refreshes)
    r.prepare()
    dev.id = 77
    r.start()
    assert refreshes == [1]


@pytest.mark.parametrize("answers", [0, 1], ids=["never", "only at the start"])
def test_a_device_that_cannot_be_probed_never_forces_a_refresh(answers):
    streams, refreshes, known = [], [], [41] * answers

    def broken():
        if known:
            return known.pop()
        raise OSError("no CoreAudio")

    r = Recorder(16000, 10, stream_factory=make_factory(streams), device_probe=broken,
                 refresh_devices=lambda: refreshes.append(1))
    r.prepare()
    r.start()
    r.stop()
    r.start()
    assert refreshes == []


def test_a_stale_mark_re_enumerates_on_the_next_press_only():
    streams, refreshes, dev = [], [], Device(41)
    r = device_recorder(streams, dev, refreshes)
    r.mark_stale()
    r.start()
    assert refreshes == [1]
    r.stop()
    r.start()
    assert refreshes == [1]


def test_a_failing_refresh_is_reported_and_the_open_still_happens(capsys):
    streams, dev = [], Device(41)

    def boom():
        raise RuntimeError("PortAudio")

    r = Recorder(16000, 10, stream_factory=make_factory(streams), device_probe=lambda: dev.id,
                 refresh_devices=boom)
    r.prepare()
    dev.id = 77
    r.start()
    assert r.is_open
    assert "could not refresh the device list (RuntimeError)" in capsys.readouterr().err


def test_no_refresh_while_an_old_stream_is_still_closing(monkeypatch, capsys):
    monkeypatch.setattr("sayso.recorder.RELEASE_JOIN_SECONDS", 0.05)
    gate, streams, refreshes, dev = threading.Event(), [], [], Device(41)

    class SlowStop(FakeStream):
        def stop(self):
            gate.wait(5)
            super().stop()

    def factory(sample_rate, callback):
        s = (SlowStop if not streams else FakeStream)(callback, autofeed=0)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stream_factory=factory, device_probe=lambda: dev.id,
                 refresh_devices=lambda: refreshes.append(1))
    r.prepare()
    r.start()
    r.stop()                            # its close hangs in the background
    dev.id = 77
    t0 = time.monotonic()
    r.start()                           # waits only briefly, then opens anyway
    assert time.monotonic() - t0 < 1.0
    assert refreshes == [] and r.is_open
    assert "old stream still closing" in capsys.readouterr().err
    streams[0].feed(1600, value=0.9)    # the old stream keeps talking: not ours
    streams[1].feed(320, value=0.1)
    audio = r.stop()
    assert audio.shape == (320,)
    gate.set()


def wedged_first_close(streams, gate):
    """A factory whose first stream's stop() blocks until `gate` is set; the rest are healthy."""
    class SlowStop(FakeStream):
        def stop(self):
            gate.wait(10)
            super().stop()

    def factory(sample_rate, callback):
        s = (SlowStop if not streams else FakeStream)(callback, autofeed=0)
        streams.append(s)
        return s
    return factory


def test_a_wedged_close_costs_later_presses_nothing_when_no_refresh_is_needed():
    """Review M1/S2: one stuck close used to cost every later press 0.5 s of its first word."""
    gate, streams, dev = threading.Event(), [], Device(41)
    r = Recorder(16000, 10, stream_factory=wedged_first_close(streams, gate),
                 device_probe=lambda: dev.id, refresh_devices=lambda: None)
    r.prepare()
    r.start()
    r.stop()                            # its close hangs in the background for good
    for _ in range(3):
        t0 = time.monotonic()
        r.start()
        assert time.monotonic() - t0 < 0.3
        r.stop()
    gate.set()


def test_a_wedged_close_is_waited_on_once_and_never_again(monkeypatch):
    monkeypatch.setattr("sayso.recorder.RELEASE_JOIN_SECONDS", 0.6)
    gate, streams, refreshes, dev = threading.Event(), [], [], Device(41)
    r = Recorder(16000, 10, stream_factory=wedged_first_close(streams, gate),
                 device_probe=lambda: dev.id, refresh_devices=lambda: refreshes.append(1))
    r.prepare()
    r.start()
    r.stop()
    r.mark_stale()                      # a refresh is needed, so this press may wait once
    t0 = time.monotonic()
    r.start()
    assert 0.5 < time.monotonic() - t0 < 2.0
    r.stop()
    t0 = time.monotonic()
    r.start()                           # still stale, still stuck: no second wait
    assert time.monotonic() - t0 < 0.4
    assert refreshes == []
    r.stop()
    gate.set()
    assert wait_until(lambda: streams[0].closed)
    r.start()                           # the stuck close finished: the refresh runs now
    assert refreshes == [1]
    r.stop()


def test_a_device_change_put_off_by_a_slow_close_is_picked_up_later(monkeypatch):
    """Review L3: the change used to be used up by the press that could not refresh."""
    monkeypatch.setattr("sayso.recorder.RELEASE_JOIN_SECONDS", 0.02)
    gate, streams, refreshes, dev = threading.Event(), [], [], Device(41)
    r = Recorder(16000, 10, stream_factory=wedged_first_close(streams, gate),
                 device_probe=lambda: dev.id, refresh_devices=lambda: refreshes.append(1))
    r.prepare()
    r.start()
    r.stop()
    dev.id = 77
    r.start()
    assert refreshes == []
    r.stop()
    gate.set()
    assert wait_until(lambda: streams[0].closed)
    r.start()
    assert refreshes == [1]
    r.stop()
    r.start()
    assert refreshes == [1]             # and only once


def test_a_failed_refresh_is_tried_again_on_the_next_press():
    streams, dev, calls = [], Device(41), []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("PortAudio")

    r = Recorder(16000, 10, stream_factory=make_factory(streams), device_probe=lambda: dev.id,
                 refresh_devices=flaky)
    r.prepare()
    dev.id = 77
    r.start()
    r.stop()
    r.start()
    assert len(calls) == 2
    r.stop()
    r.start()
    assert len(calls) == 2


# ---- a hung open ----------------------------------------------------------------------------------

def test_a_hung_open_gives_up_after_the_timeout_and_frees_later_presses():
    """Review S3: a Pa_OpenStream that never returns used to hold the dispatcher, and every
    later press and Esc behind it, for good."""
    from sayso.recorder import MicOpenTimeout

    gate, streams, refreshes = threading.Event(), [], []

    def factory(sample_rate, callback):
        if not streams:
            streams.append("hung")
            gate.wait(10)
        s = FakeStream(callback, autofeed=0)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stream_factory=factory, open_timeout=0.1, device_probe=lambda: 41,
                 refresh_devices=lambda: refreshes.append(1))
    t0 = time.monotonic()
    with pytest.raises(MicOpenTimeout):
        r.start()
    assert time.monotonic() - t0 < 1.0
    assert not r.is_recording and not r.is_open
    r.open_timeout = 5.0                # only the stuck open has to run into it
    r.start()                           # the next press opens normally
    assert r.is_open and refreshes == []   # no refresh under the open still in flight
    second = streams[-1]
    gate.set()                          # the stuck open finally hands back a stream
    assert wait_until(lambda: len(streams) == 3)
    late = streams[-1]
    assert released(late) and not late.started   # closed at once, never this dictation's
    assert r._stream is second
    second.feed(160)
    assert r.stop().shape == (160,)


def hung_first_start(streams, gate):
    """A factory whose first stream's start() blocks until `gate` is set (Pa_StartStream on a
    headset switching profile); the rest start at once."""
    class SlowStart(FakeStream):
        def start(self):
            gate.wait(10)
            super().start()

    def factory(sample_rate, callback):
        s = (SlowStart if not streams else FakeStream)(callback, autofeed=0)
        streams.append(s)
        return s
    return factory


def test_a_start_that_hangs_past_the_timeout_never_leaves_the_microphone_running():
    """Review C3 / validator M1: the timeout gave up on the press, but the stream it had already
    made stayed the recorder's, and started running with nobody recording when the stuck
    start() finally returned. Now the press lets go of it, and the helper closes it."""
    from sayso.recorder import MicOpenTimeout

    gate, streams, refreshes = threading.Event(), [], []
    r = Recorder(16000, 10, stream_factory=hung_first_start(streams, gate), open_timeout=0.1,
                 device_probe=lambda: 41, refresh_devices=lambda: refreshes.append(1))
    with pytest.raises(MicOpenTimeout):
        r.start()
    hung = streams[0]
    assert not r.is_open and not r.is_recording      # let go of at once, for the next press
    gate.set()                                       # the stuck start() finally returns
    assert released(hung)
    assert not hung.started and hung.stop_calls == 1  # stopped and closed, not left running
    assert not r.is_open
    assert wait_until(lambda: not any(t.is_alive() for t in r._abandoned))
    r.open_timeout = 5.0                # only the stuck open has to run into it
    r.start()                                        # the next press: a normal one
    assert refreshes == [1]                          # the stale mark's refresh runs now
    assert r.is_open and r._stream is streams[1] and streams[1].started
    streams[1].feed(160)
    hung.feed(1600)                                  # a stranger now: never this dictation's
    assert r.stop().shape == (160,)


def test_a_press_during_a_hung_start_opens_a_fresh_stream():
    """The validator's second probe: a press that lands while start() is still stuck used to
    reuse that stream, wait the whole timeout for nothing, and then close it under the call."""
    from sayso.recorder import MicOpenTimeout

    gate, streams, refreshes = threading.Event(), [], []
    r = Recorder(16000, 10, stream_factory=hung_first_start(streams, gate), open_timeout=0.1,
                 device_probe=lambda: 41, refresh_devices=lambda: refreshes.append(1))
    with pytest.raises(MicOpenTimeout):
        r.start()
    r.open_timeout = 5.0                # only the stuck open has to run into it
    r.start()                                        # start() of the first is still stuck
    second = streams[1]
    assert r._stream is second and second.started
    assert refreshes == []                           # never re-enumerate under the stuck call
    assert streams[0].stop_calls == 0                # nothing touches the stuck stream
    gate.set()
    assert released(streams[0]) and not streams[0].started
    assert r._stream is second                       # the late start took nothing over
    second.feed(320)
    assert r.stop().shape == (320,)


def test_a_hung_create_then_lets_the_next_press_refresh_normally():
    from sayso.recorder import MicOpenTimeout

    gate, streams, refreshes = threading.Event(), [], []

    def factory(sample_rate, callback):
        if not streams:
            streams.append("hung")
            gate.wait(10)
        s = FakeStream(callback, autofeed=0)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stream_factory=factory, open_timeout=0.1, device_probe=lambda: 41,
                 refresh_devices=lambda: refreshes.append(1))
    with pytest.raises(MicOpenTimeout):
        r.start()
    gate.set()
    assert wait_until(lambda: len(streams) == 2)
    late = streams[1]
    assert released(late) and not late.started and not r.is_open
    assert wait_until(lambda: not any(t.is_alive() for t in r._abandoned))
    r.open_timeout = 5.0                # only the stuck open has to run into it
    r.start()
    assert refreshes == [1] and r._stream is streams[2]
    r.stop()


def test_esc_ends_the_wait_for_a_device_that_is_still_opening():
    """Validator N2: Esc could not cut the open timeout in any mode."""
    from sayso.recorder import MicOpenAborted

    gate, streams = threading.Event(), []
    r = Recorder(16000, 10, stream_factory=hung_first_start(streams, gate), open_timeout=5.0,
                 device_probe=lambda: 41, refresh_devices=lambda: None)
    escaped = threading.Event()
    threading.Timer(0.05, escaped.set).start()
    t0 = time.monotonic()
    with pytest.raises(MicOpenAborted):
        r.start(abort_if=escaped.is_set)
    assert time.monotonic() - t0 < 1.0               # not the 5 s timeout
    assert not r.is_open and not r.is_recording
    gate.set()
    assert released(streams[0]) and not streams[0].started


def test_the_still_closing_note_is_printed_once_per_stuck_call(capsys):
    """Review N16: every press that needed a refresh printed the note again."""
    from sayso.recorder import MicOpenTimeout

    gate, streams = threading.Event(), []
    r = Recorder(16000, 10, stream_factory=hung_first_start(streams, gate), open_timeout=0.1,
                 device_probe=lambda: 41, refresh_devices=lambda: None)
    with pytest.raises(MicOpenTimeout):
        r.start()
    r.open_timeout = 5.0                # only the stuck open has to run into it
    for _ in range(3):
        r.mark_stale()
        r.start()
        r.stop()
    assert capsys.readouterr().err.count("old stream still closing") == 1
    gate.set()


def open_wins_the_race(monkeypatch, gate):
    """Force review C4's order: the press has decided to give up (its helper still looked
    alive), and before it takes the lock the stuck start() returns and the helper finishes."""
    real = Recorder._give_up_open

    def late(self, take, attempt):
        gate.set()
        for t in threading.enumerate():
            if t.name == "recorder-open":
                t.join(2)
        return real(self, take, attempt)

    monkeypatch.setattr(Recorder, "_give_up_open", late)


def test_a_start_that_returns_as_the_timeout_fires_is_kept_not_orphaned(monkeypatch):
    """Review C4: the helper kept the stream, then the give-up let go of it, and a running
    stream was left that even close() could not reach. Now the give-up sees it was kept and
    the press goes on as a success."""
    gate, streams = threading.Event(), []
    r = Recorder(16000, 10, stream_factory=hung_first_start(streams, gate), open_timeout=0.1,
                 device_probe=lambda: 41, refresh_devices=lambda: None)
    open_wins_the_race(monkeypatch, gate)
    r.start()                                        # no MicOpenTimeout: the open made it
    stream = streams[0]
    assert stream.started and r.is_open and r._stream is stream and r.is_recording
    stream.feed(160)
    assert r.stop().shape == (160,)
    assert released(stream) and not stream.started


def test_a_start_that_returns_as_esc_lands_is_kept_and_closed_by_close(monkeypatch):
    gate, streams = threading.Event(), []
    r = Recorder(16000, 10, stream_factory=hung_first_start(streams, gate), open_timeout=5.0,
                 device_probe=lambda: 41, refresh_devices=lambda: None)
    open_wins_the_race(monkeypatch, gate)
    r.start(abort_if=lambda: True)                   # Esc at once; the open still won
    stream = streams[0]
    assert stream.started and r._stream is stream
    r.close()                                        # what the queued cancel or a quit does
    assert stream.closed and not stream.started and not r.is_open


@pytest.mark.parametrize("abort", [None, "esc"])
def test_a_give_up_that_wins_the_race_leaves_nothing_running(abort):
    """The other order, for the timeout and for Esc: the press gives up first, and the stream
    the late start() returns is closed by the helper, never kept."""
    from sayso.recorder import MicOpenAborted, MicOpenTimeout

    gate, streams = threading.Event(), []
    r = Recorder(16000, 10, stream_factory=hung_first_start(streams, gate),
                 open_timeout=0.1 if abort is None else 5.0,
                 device_probe=lambda: 41, refresh_devices=lambda: None)
    with pytest.raises(MicOpenTimeout if abort is None else MicOpenAborted):
        r.start(abort_if=None if abort is None else (lambda: True))
    gate.set()
    assert released(streams[0]) and not streams[0].started
    r.close()
    assert all(s.closed and not s.started for s in streams) and not r.is_open


def test_close_ends_every_stream_the_recorder_started_even_one_a_race_lost():
    """The safety net behind C4: a started stream that somehow lost its owner is still in the
    recorder's list of live streams, and close() ends it."""
    streams = []
    r = make_recorder(streams)
    r.start()
    with r._lock:                                    # ownership lost, as a race once did it
        r._stream = r._token = None
    r.close()
    assert streams[0].closed and not streams[0].started


def test_an_open_with_a_timeout_reports_its_own_failure():
    def factory(sample_rate, callback):
        raise OSError("no input device")

    r = Recorder(16000, 10, stream_factory=factory, open_timeout=1.0)
    with pytest.raises(OSError, match="no input device"):
        r.start()
    assert not r.is_recording


def test_a_start_refused_because_the_stream_was_closed_meanwhile_is_not_an_error():
    """Validator N5: a close at shutdown while stream.start() runs makes PortAudio refuse the
    start. The stream is closed and nobody is left to tell."""
    streams = []
    r = None

    class ClosedUnderUs(FakeStream):
        def start(self):
            r.close()
            raise RuntimeError("stream closed")

    def factory(sample_rate, callback):
        s = ClosedUnderUs(callback, autofeed=0)
        streams.append(s)
        return s

    r = Recorder(16000, 10, stream_factory=factory)
    r.start()
    assert not r.is_open and not r.is_recording and streams[0].closed


# ---- the end of a recording that hangs -----------------------------------------------------------
# macOS can keep the thread that ends a recording for good (#170). No microphone opens in this
# process any more then. Each press used to listen for its whole time, and then blamed the headset.

class Later:
    """The clock that tells how long an end has been running, moved by hand."""

    def __init__(self, monkeypatch):
        self.now = 100.0
        monkeypatch.setattr(recorder, "_now", lambda: self.now)


@pytest.fixture
def later(monkeypatch):
    return Later(monkeypatch)


def hangs(streams, gate, **kw):
    """A recorder whose first recording has ended, but macOS keeps that end until `gate` is set.
    Later streams are healthy."""
    r = Recorder(16000, 10, stream_factory=wedged_first_close(streams, gate), **kw)
    r.start()
    streams[0].feed(160)
    r.stop()
    assert wait_until(lambda: recorder._ending)
    return r


def test_an_end_that_hangs_is_known_after_a_while_and_forgotten_when_it_comes_through(later):
    gate, streams = threading.Event(), []
    r = hangs(streams, gate)
    assert not recorder.stuck() and not r.stuck
    later.now += recorder.STUCK_AFTER_S - 0.1
    assert not recorder.stuck()
    later.now += 0.1
    assert recorder.stuck() and r.stuck
    later.now += 3600
    assert recorder.stuck()
    gate.set()
    assert wait_until(lambda: not recorder.stuck())
    assert not r.stuck and streams[0].closed


def test_the_time_is_longer_than_a_healthy_end_and_not_longer_than_a_press_listens():
    """The slowest healthy end that was measured, on a Mac kept busy on purpose, took 1.55 s. And a
    press that began when the end hung already gets the right words when it gives up."""
    assert 1.5 * 1.55 < recorder.STUCK_AFTER_S <= Config().audio.stall_seconds


@pytest.mark.parametrize("step", ["stop", "close"])
def test_an_end_that_fails_is_over(later, step):
    class Refuses(FakeStream):
        pass

    def refuse(self):
        raise RuntimeError("PortAudio")

    setattr(Refuses, step, refuse)
    streams = []

    def factory(sample_rate, callback):
        streams.append(Refuses(callback, autofeed=0))
        return streams[-1]

    r = Recorder(16000, 10, stream_factory=factory)
    r.start()
    r._release_async(r._detach()).join(2)
    later.now += 60
    assert not recorder.stuck() and not recorder._ending


class SlowEnd:
    """A headset whose recordings take `ends` seconds to end. macOS opens no other microphone before
    that end is through. The time moves only while a press waits, a quarter of a second at each
    look, so a busy Mac changes nothing here."""

    def __init__(self, monkeypatch, ends):
        self.now, self.ends, self.through, self.streams = 0.0, ends, threading.Event(), []
        monkeypatch.setattr(recorder, "_now", lambda: self.now)
        monkeypatch.setattr(recorder, "time", types.SimpleNamespace(monotonic=lambda: self.now))
        monkeypatch.setattr(recorder, "OPEN_WAIT_SLICE_S", 0.001)
        self.recorder = Recorder(16000, 10, stream_factory=self.open,
                                 open_timeout=Config().audio.stall_seconds)
        self.recorder.start()
        self.recorder.stop()
        assert wait_until(lambda: recorder._ending)

    def open(self, sample_rate, callback):
        headset, first = self, not self.streams

        class Stream(FakeStream):
            def stop(self):
                assert not first or headset.through.wait(10)
                super().stop()

        assert first or self.through.wait(10)
        self.streams.append(Stream(callback))
        return self.streams[-1]

    def is_through(self):
        self.through.set()
        assert wait_until(lambda: not recorder._ending)

    def look(self):
        """What the recorder asks again and again while a press waits (`abort_if`)."""
        self.now += 0.25
        if self.now >= self.ends and not self.through.is_set():
            self.is_through()
            self.recorder._opener.join(5)
        return False

    def press(self, at):
        """How long this press waited, and what it raised, if it did."""
        self.now = at
        if at >= self.ends:
            self.is_through()
        try:
            self.recorder.start(abort_if=self.look)
        except recorder.MicOpenTimeout as error:
            return self.now - at, error
        return self.now - at, None


@pytest.mark.parametrize("ends", [3.6, 5.0, 9.0])
def test_a_slow_end_costs_no_press_that_would_have_recorded(monkeypatch, ends):
    """Each press waits its own three seconds, as for a headset that wakes up. When the end is
    through by then it records, although Sayso has said by now that macOS keeps the microphone.
    Before Sayso knew of such ends the same presses recorded: from 1.0, 2.0 and 6.0 seconds on."""
    for half_seconds in range(int(ends * 2) + 1):
        at = half_seconds / 2
        headset = SlowEnd(monkeypatch, ends)
        waited, error = headset.press(at)
        r = headset.recorder
        if ends - at <= 3.0:
            assert error is None and r.is_recording, at
            assert r.first_frame_seen.is_set() and not recorder.stuck()
            headset.streams[1].feed(160)
            assert r.stop().shape == (320,)         # its first block, and what was said
        else:
            assert isinstance(error, recorder.MicStuck) and waited == 3.0, at
            assert not r.is_recording and not r.is_open
            headset.is_through()
        assert all(released(stream) for stream in headset.streams) and len(headset.streams) == 2


def test_a_press_is_refused_at_once_only_after_ten_seconds(later):
    gate, streams = threading.Event(), []
    r = hangs(streams, gate, open_timeout=5.0)
    later.now += 9.9
    assert recorder.stuck()
    r.start()                           # here macOS opens a microphone beside that end
    assert r.is_recording and len(streams) == 2
    r.stop()
    gate.set()


@pytest.mark.parametrize("open_timeout", [None, 5.0])
def test_after_ten_seconds_a_press_says_it_at_once_and_opens_nothing(later, open_timeout):
    gate, streams, looks = threading.Event(), [], []
    r = hangs(streams, gate, open_timeout=open_timeout,
              device_probe=lambda: looks.append(1), refresh_devices=lambda: looks.append(2))
    looks.clear()
    later.now += 10.0
    for _ in range(2):
        t0 = time.monotonic()
        with pytest.raises(recorder.MicStuck):
            r.start()
        assert time.monotonic() - t0 < 0.5
        assert not r.is_recording and not r.is_open and r.elapsed_seconds == 0.0
    assert len(streams) == 1 and looks == []
    gate.set()
    assert wait_until(lambda: not recorder.stuck())
    r.start()                           # it came through after all: the next press records
    streams[1].feed(160)
    assert r.stop().shape == (160,)


def test_a_microphone_that_is_stuck_is_a_press_that_heard_nothing():
    """The session, the hot key and `sayso doctor` know that error already."""
    assert issubclass(recorder.MicStuck, recorder.MicOpenTimeout)


@pytest.mark.parametrize("comes_through", [True, False])
@pytest.mark.parametrize("abort_if", [None, lambda: False])
def test_a_press_that_waits_already_keeps_its_own_time(later, abort_if, comes_through):
    """Pressed again right after the recording that hangs: this open hangs as well. That becomes
    known while the press waits, also after more than ten seconds, and changes nothing for it."""
    gate, streams, inside = threading.Event(), [], threading.Event()
    wedged = wedged_first_close(streams, gate)

    def factory(sample_rate, callback):
        if streams:
            inside.set()
            gate.wait(10)
        return wedged(sample_rate, callback)

    r = Recorder(16000, 10, stream_factory=factory, open_timeout=5.0 if comes_through else 0.6)
    r.start()
    r.stop()
    assert wait_until(lambda: recorder._ending)

    def then():
        inside.wait(5)
        later.now += 2 * recorder.REFUSE_AFTER_S
        time.sleep(0.3)
        if comes_through:
            gate.set()

    threading.Thread(target=then, daemon=True).start()
    t0 = time.monotonic()
    if comes_through:
        r.start(abort_if=abort_if)
        assert r.is_recording and wait_until(lambda: not recorder.stuck())
        r.stop()
    else:
        with pytest.raises(recorder.MicStuck):
            r.start(abort_if=abort_if)
        assert time.monotonic() - t0 >= 0.6
        assert not r.is_recording and not r.is_open
        gate.set()
    assert wait_until(lambda: len(streams) == 2 and streams[1].closed)   # never left running


def test_esc_while_such_a_press_waits_is_still_an_esc(later):
    from sayso.recorder import MicOpenAborted

    gate, streams = threading.Event(), []
    wedged = wedged_first_close(streams, gate)

    def factory(sample_rate, callback):
        if streams:
            gate.wait(10)
        return wedged(sample_rate, callback)

    r = Recorder(16000, 10, stream_factory=factory, open_timeout=8.0)
    r.start()
    r.stop()
    with pytest.raises(MicOpenAborted):
        r.start(abort_if=lambda: True)
    gate.set()


def test_a_microphone_that_does_not_open_and_nothing_else_keeps_its_words(later):
    """A sleeping headset: no end hangs, so nothing says that macOS keeps the microphone."""
    gate = threading.Event()

    def factory(sample_rate, callback):
        gate.wait(10)
        return FakeStream(callback)

    r = Recorder(16000, 10, stream_factory=factory, open_timeout=0.1)
    with pytest.raises(recorder.MicOpenTimeout) as caught:
        r.start()
    assert not isinstance(caught.value, recorder.MicStuck)
    later.now += 60
    assert not recorder.stuck() and not r.stuck
    gate.set()


def test_a_later_recording_that_was_heard_says_that_the_microphone_works(later):
    """An end can hang for another reason, and the next recording works beside it."""
    gate, streams = threading.Event(), []

    def factory(sample_rate, callback):
        class Hangs(FakeStream):
            def stop(self):
                gate.wait(10)
                super().stop()
        streams.append(Hangs(callback, autofeed=0))
        return streams[-1]

    r = Recorder(16000, 10, stream_factory=factory)
    r.start()
    r.stop()
    assert wait_until(lambda: len(recorder._ending) == 1)
    later.now += 1.0
    r.start()
    later.now += 60
    assert recorder.stuck()             # it opened, but nothing came
    streams[1].feed(160)
    assert not recorder.stuck()
    r.stop()                            # and the end of this one hangs too
    assert wait_until(lambda: len(recorder._ending) == 2)
    assert not recorder.stuck()
    later.now += recorder.STUCK_AFTER_S
    assert recorder.stuck()
    gate.set()
    assert wait_until(lambda: not recorder.stuck())


def test_sound_that_came_before_the_end_does_not_count(later):
    """The clock can show the same time for the last sound and for the end after it."""
    gate, streams = threading.Event(), []
    hangs(streams, gate)
    assert recorder._heard_at == later.now
    later.now += recorder.STUCK_AFTER_S
    assert recorder.stuck()
    gate.set()


def test_every_recorder_of_this_process_knows(later):
    """Try Again builds a new one, and Test Microphone has its own: macOS keeps the microphone from
    all of them."""
    gate, streams, others = threading.Event(), [], []
    hangs(streams, gate)
    later.now += recorder.REFUSE_AFTER_S
    other = make_recorder(others, open_timeout=5.0)
    with pytest.raises(recorder.MicStuck):
        other.start()
    assert others == [] and other.stuck
    gate.set()
    assert wait_until(lambda: not other.stuck)


def test_on_hold_nothing_is_recorded():
    """While Sayso restarts: a press that would record now is cut off by the end of the process."""
    streams = []
    r = make_recorder(streams)
    r.on_hold = True
    with pytest.raises(recorder.MicStuck):
        r.start()
    assert r.stuck and streams == [] and not r.is_recording
    r.on_hold = False
    r.start()
    assert not r.stuck and r.is_recording


def test_close_knows_the_end_that_another_recorder_started(monkeypatch):
    """After Try Again the old session's recorder is gone, and its end hangs still: with
    sounddevice's exit handler beside it, the process would end with an abort."""
    taken_out, audio = [], types.ModuleType("sounddevice")
    audio._exit_handler = object()
    monkeypatch.setitem(sys.modules, "sounddevice", audio)
    monkeypatch.setattr("sayso.recorder.atexit.unregister", taken_out.append)
    monkeypatch.setattr("sayso.recorder.RELEASE_JOIN_SECONDS", 0.05)
    gate, streams, others = threading.Event(), [], []
    make_recorder(others).close()
    assert taken_out == []
    hangs(streams, gate)
    make_recorder(others).close()
    assert taken_out == [audio._exit_handler]
    gate.set()


# ---- the microphone grant ---------------------------------------------------------------------------

@pytest.mark.parametrize("code,word", [(3, "granted"), (2, "denied"), (1, "restricted"),
                                       (0, "undetermined")])
def test_mic_authorization_maps_the_avfoundation_status(monkeypatch, code, word):
    import sys
    import types

    fake = types.ModuleType("AVFoundation")
    fake.AVMediaTypeAudio = "soun"
    fake.AVCaptureDevice = type("D", (), {
        "authorizationStatusForMediaType_": staticmethod(lambda media: code)})
    monkeypatch.setitem(sys.modules, "AVFoundation", fake)
    assert real_mic_authorization() == word


def test_mic_authorization_is_none_when_it_cannot_be_read(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "AVFoundation", None)   # import fails
    assert real_mic_authorization() is None
