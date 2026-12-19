"""Microphone capture straight into memory. No temp WAV; whisper takes the array.

The PortAudio stream is opened once, by `open()`, and stays open for the recorder's lifetime.
A dictation is *armed* by `start()` and disarmed by `stop()`, which is a flag flip and costs
nothing. Opening a fresh stream on every press was the bug: frames only begin arriving some
time after `Pa_StartStream` returns (seconds, on this Mac, under memory pressure), while the
user starts speaking on the press, so the first words of the sentence were simply never in the
buffer. Blocks that arrive while nothing is armed are dropped in the callback.

The duration cap is enforced from inside the callback, which stops appending once max_frames
is reached and fires `on_limit` once, on a fresh thread. The callback never touches the stream:
doing that from the audio thread deadlocks PortAudio on macOS, and with a stream that stays
open there is nothing to stop anyway. That is also why there is no more `CallbackStop`.

Shortly before the cap (`warn_seconds` ahead of it) `on_warn` fires once per recording the same way,
so the user can wrap up instead of being cut mid-sentence.

The cap counts frames, so it is no help when frames never arrive at all: without the Microphone
grant, or with a stalled CoreAudio, `Pa_OpenStream` succeeds and the callback is never called.
`open()` covers that by wall clock instead, raising `MicStalled` when the first block does not
land inside `stall_seconds`. `run` opens the recorder at start-up, so that now reads as one line
before the ready banner rather than as a dictation the user discovers was never recorded.

The stream is bound to the default input device it was opened on. Before arming, `start()` asks
CoreAudio which device is the default now and reopens on the new one if it changed (AirPods,
a USB mic), and also reopens a stream marked stale or no longer active. No app restart."""
from __future__ import annotations

import sys
import threading
import time
from typing import Callable

import numpy as np

MIC_STALL_HINT = ("no audio from the microphone in {seconds}s: "
                  "System Settings > Privacy & Security > Microphone, add your terminal app")


# Longest start() will wait for an old stream to let go before it opens a new one.
RELEASE_JOIN_SECONDS = 2.0


class MicStalled(RuntimeError):
    """The stream opened and delivered nothing. Almost always a missing Microphone grant."""


def _default_stream_factory(sample_rate: int, callback):
    import sounddevice as sd

    return sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=callback)


def _default_input_device() -> object | None:
    """The CoreAudio id of the system default input device, or None when it cannot be read.

    Asked of CoreAudio directly, not PortAudio: PortAudio lists devices once, at initialisation,
    so it keeps naming the old default after AirPods connect or a USB mic is unplugged. This is
    one cheap property read, safe to make before every dictation."""
    import ctypes
    import struct

    ca = ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
    ca.AudioObjectGetPropertyData.restype = ctypes.c_int32
    ca.AudioObjectGetPropertyData.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    # kAudioHardwarePropertyDefaultInputDevice, kAudioObjectPropertyScopeGlobal, main element
    address = struct.pack("III", 0x64496E20, 0x676C6F62, 0)
    buf = ctypes.create_string_buffer(address, len(address))
    device = ctypes.c_uint32(0)
    size = ctypes.c_uint32(ctypes.sizeof(device))
    status = ca.AudioObjectGetPropertyData(1, buf, 0, None, ctypes.byref(size),
                                           ctypes.byref(device))  # 1 = kAudioObjectSystemObject
    return device.value if status == 0 and device.value else None


def _refresh_portaudio_devices() -> None:
    """Make PortAudio re-enumerate devices so a new default is visible. Only valid while no
    stream is open, which is the only time the recorder calls it. Re-initialises even when the
    teardown raised, so PortAudio is never left terminated."""
    import sounddevice as sd

    try:
        sd._terminate()
    finally:
        sd._initialize()


def _note(message: str) -> None:
    try:
        print(f"recorder: {message}", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001 - a closed stderr must never break a dictation
        pass


class Recorder:
    def __init__(
        self,
        sample_rate: int,
        max_seconds: float,
        stall_seconds: float = 5.0,
        stream_factory: Callable | None = None,
        clock: Callable[[], float] = time.monotonic,
        warn_seconds: float = 0.0,
        device_probe: Callable[[], object] | None = None,
        refresh_devices: Callable[[], None] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.max_frames = int(max_seconds * sample_rate)
        self.stall_seconds = stall_seconds
        self.on_limit: Callable[[], None] | None = None
        self.on_warn: Callable[[], None] | None = None
        # The frame count at which on_warn fires; None (warn_seconds off, or not shorter than the
        # cap itself) means no warning at all.
        warn_frames = self.max_frames - int(warn_seconds * sample_rate)
        self._warn_at = warn_frames if warn_seconds > 0 and 0 < warn_frames < self.max_frames else None
        self._warn_fired = False
        self.stalled = False  # public: the session turns this into the grant hint
        # Set by the first block delivered after start(). The session waits on this before it
        # plays the start cue, so Tink means frames are flowing rather than "a stream exists".
        self.first_frame_seen = threading.Event()
        self._factory = stream_factory or _default_stream_factory
        self._clock = clock
        self._chunks: list[np.ndarray] = []
        self._frames = 0
        self._limit_fired = False
        self._armed = False
        self._take = 0  # bumped by every start(): what tells a late block which dictation it is
        self._stream = None
        self._started_at: float | None = None
        self._flowing = threading.Event()  # any block at all since the stream was opened
        self._lock = threading.Lock()
        # Which default input device the open stream was bound to, and whether something has
        # said the stream is no good. start() reopens on either, so a device change between two
        # dictations costs nothing but the reopen, and never a restart of the app.
        self._device_probe = device_probe or _default_input_device
        self._refresh_devices = refresh_devices or _refresh_portaudio_devices
        self._open_device: object | None = None
        self._stale = False
        # Names the stream that currently owns the callback. Every stream gets its own closure
        # carrying its token, so a block from a stream we have let go of (its stop() may outlive
        # us) is dropped before it can touch the flowing flag, the lock or the buffers.
        self._token: object | None = None
        self._releasers: list[threading.Thread] = []

    @property
    def is_open(self) -> bool:
        return self._stream is not None

    @property
    def is_recording(self) -> bool:
        return self._armed and not self._limit_fired

    @property
    def seconds_recorded(self) -> float:
        return self._frames / self.sample_rate

    @property
    def elapsed_seconds(self) -> float:
        """Wall time since start(), 0.0 when not recording.

        The frame counter is not a clock: a mic that delivers nothing leaves it at zero however
        long the stream stayed open, which is the whole reason this exists."""
        started = self._started_at
        return 0.0 if started is None else self._clock() - started

    def _callback_for(self, token: object):
        def callback(indata, frames, time_info, status) -> None:
            if token is not self._token:
                return  # a stream we no longer own: not proof of life, not audio
            self._callback(indata, frames, time_info, status)

        callback.recorder = self  # type: ignore[attr-defined]
        return callback

    def _callback(self, indata, frames, time_info, status) -> None:
        # A few attribute reads before anything else: between dictations the stream keeps
        # running and every block lands here, so the discard path has to be free. `_take` is
        # read before `_armed` so that an interleaved stop()+start() can only ever make this
        # block look stale, never make a stale block look current.
        if not self._flowing.is_set():
            self._flowing.set()
        take = self._take
        if not self._armed:
            return
        hit = warned = False
        fire = warn = None
        with self._lock:
            # Re-checked under the lock, and first_frame_seen is set under it: a block still in
            # flight from dictation N would otherwise be appended to N+1, and announce N+1
            # ready, when stop() and start() land between the reads above and this acquire.
            if take != self._take or not self._armed or self._limit_fired:
                return
            if not self.first_frame_seen.is_set():
                self.first_frame_seen.set()
            room = self.max_frames - self._frames
            take = min(room, len(indata))
            if take > 0:
                self._chunks.append(np.asarray(indata[:take, 0], dtype=np.float32).copy())
                self._frames += take
            if self._warn_at is not None and not self._warn_fired and self._frames >= self._warn_at:
                self._warn_fired = True
                warned, warn = True, self.on_warn
            if self._frames >= self.max_frames:
                # Claim the cap under the lock so later blocks are dropped and on_limit can
                # only ever run once. The stream itself is left alone and keeps running.
                self._limit_fired = True
                hit, fire = True, self.on_limit
        if warned and warn is not None:
            threading.Thread(target=warn, name="recorder-on-warn", daemon=True).start()
        if hit and fire is not None:
            # Never run user code inline on the audio thread; it will call stop().
            threading.Thread(target=fire, name="recorder-on-limit", daemon=True).start()

    def open(self) -> None:
        """Open the stream, start it, and wait for proof that audio is flowing. Idempotent.

        Returns as soon as the first block lands (tens of milliseconds on a healthy mic).
        Raises MicStalled, having closed the stream again, if nothing arrives within
        `stall_seconds`; a stall_seconds of 0 skips the check entirely."""
        with self._lock:
            if self._stream is not None:
                return
            self._flowing.clear()
            self.stalled = False
            self._stale = False
            self._open_device = self._probe_device()
            self._token = token = object()
            self._stream = stream = self._factory(self.sample_rate, self._callback_for(token))
        try:
            stream.start()
        except Exception:
            # A stream left assigned would report is_open True forever and make the next
            # open() a silent no-op. Drop it under the lock, then close it outside the lock
            # (closing while holding it is the deadlock close() also avoids).
            with self._lock:
                if self._stream is stream:
                    self._stream = None
                    self._token = None
            try:
                stream.close()
            except Exception:  # noqa: BLE001 - a stream that never started may refuse to close
                pass
            raise
        if self.stall_seconds > 0 and not self._flowing.wait(self.stall_seconds):
            self.stalled = True
            # Pa_StopStream on a device that never delivered a frame is exactly the call that
            # blocks, and open() runs on the main thread, at start-up, where Ctrl+C is not
            # delivered. Detach the dead stream under the lock and let a daemon finish it, so
            # a missing Microphone grant cannot hand the user an unkillable process.
            self._release_async(self._detach())
            raise MicStalled(MIC_STALL_HINT.format(seconds=self.stall_seconds))

    def _probe_device(self) -> object | None:
        try:
            return self._device_probe()
        except Exception:  # noqa: BLE001 - a probe that cannot answer means "no change known"
            return None

    def mark_stale(self) -> None:
        """Say the open stream is not delivering (a dead press, a device that went away).

        The next start() closes it and opens a fresh one on the current default device. Best
        effort and lock-free: a flag write racing a reopen can at worst cost one extra reopen."""
        self._stale = True

    def _needs_reopen(self) -> bool:
        stream = self._stream
        if stream is None:
            return False
        if self._stale:
            return True
        try:
            if getattr(stream, "active", True) is False:
                return True
        except Exception:  # noqa: BLE001 - a stream that cannot say whether it is alive is not
            return True
        now = self._probe_device()
        if now is None:
            return False
        if self._open_device is None:
            self._open_device = now  # the open-time probe failed: this is the baseline now
            return False
        return now != self._open_device

    def _release_async(self, stream) -> threading.Thread:
        """End a stream on a daemon thread, remembering the thread so a device refresh can wait
        for every release in flight (a stalled open's included) before it re-enumerates."""
        thread = threading.Thread(target=self._finish, args=(stream,),
                                  name="recorder-release", daemon=True)
        self._releasers = [t for t in self._releasers if t.is_alive()] + [thread]
        thread.start()
        return thread

    def _reopen_if_needed(self) -> None:
        if not self._needs_reopen():
            return
        self._release_async(self._detach()).join(RELEASE_JOIN_SECONDS)
        if any(t.is_alive() for t in self._releasers):
            # Re-enumerating under a stream that is still open is not safe.
            _note("old stream still closing, keeping the previous device list")
        else:
            try:
                self._refresh_devices()
            except Exception as e:  # noqa: BLE001 - the old device list beats no recording
                _note(f"could not refresh the device list ({type(e).__name__})")
        self.open()

    def start(self) -> None:
        """Arm a recording. Instant, and it never opens a stream on the happy path.

        Before arming it checks that the stream still belongs to the system default input
        device and has not been marked stale; if not, it reopens (see `_reopen_if_needed`).

        The lazy open is for callers that never call open() themselves (`doctor`'s probe,
        `record-fixture`, tests); it can block and can raise MicStalled, which is exactly what
        open() would have done at start-up."""
        self._reopen_if_needed()
        if self._stream is None:
            self.open()
        with self._lock:
            self._chunks, self._frames, self._limit_fired = [], 0, False
            self._warn_fired = False
            self.stalled = False
            self.first_frame_seen.clear()
            self._take += 1
            self._started_at = self._clock()
            self._armed = True  # last: a block seen before this is still a block to discard

    def stop(self) -> np.ndarray:
        """Disarm and hand back what was captured. The stream stays open and keeps running."""
        with self._lock:
            self._armed = False
            chunks, self._chunks = self._chunks, []
            self._limit_fired = False
            self._started_at = None
        if not chunks:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def close(self) -> None:
        """Give the device back. Best effort, and safe to call twice or on a never-opened one.

        Both steps must be attempted: a stream that already finished still has to be closed, or
        sounddevice's atexit handler finds it open and blocks the interpreter inside
        Pa_Terminate. `stalled` is deliberately left set for the session to read."""
        self._finish(self._detach())

    def _detach(self):
        """Give up ownership of the stream under the lock, and hand it to the caller to end."""
        with self._lock:
            stream, self._stream = self._stream, None
            self._token = None  # from here on, blocks from that stream are strangers
            self._armed = False
            self._started_at = None
        return stream

    @staticmethod
    def _finish(stream) -> None:
        """End a stream we no longer own. Never under the lock, and never from the callback."""
        if stream is None:
            return
        for step in (stream.stop, stream.close):
            try:
                step()
            except Exception:  # noqa: BLE001 - the stream may already have finished
                pass

    def wait_ready(self, timeout: float) -> bool:
        """True once a block has arrived since the last start(); False on timeout."""
        return self.first_frame_seen.wait(timeout)
