"""Microphone capture straight into memory. No temp WAV; whisper takes the array.

The microphone is open only while a dictation is being recorded. `start()` arms the recording
and then opens and starts a fresh PortAudio stream; `stop()` disarms it, hands back the audio and
lets the stream go. Between dictations there is no stream at all, so no audio is captured, the
macOS microphone indicator is off, and a Bluetooth headset is free to stay in its music profile.

Keeping the first word. A stream only starts delivering frames some time after the press: the
device has to start, and a Bluetooth headset has to switch profile first, which can take a second
or more. Nothing can recover sound from before the device started, but nothing from after it is
lost either: the recording is armed *before* the stream is started, so the very first block the
device ever delivers for this dictation is kept. (An earlier design kept one stream open for the
whole session and armed it on the press; blocks before arming were dropped, and the always-open
mic was the price. A ring buffer of pre-press audio would only matter with a stream that is open
before the press, which this design no longer has.) `prepare()`, called once at start-up, loads
PortAudio and reads the device list so the first press pays only for the stream itself. How long
the open and the first block took is kept per dictation (`last_open_ms`, `last_first_frame_ms`)
so the session can write the numbers to history and a real-Mac check can read them.

The duration cap is enforced from inside the callback, which stops appending once max_frames
is reached and fires `on_limit` once, on a fresh thread. The callback never touches the stream:
doing that from the audio thread deadlocks PortAudio on macOS.

Shortly before the cap (`warn_seconds` ahead of it) `on_warn` fires once per recording the same way,
so the user can wrap up instead of being cut mid-sentence.

Closing a stream (Pa_StopStream, then close) can block, most of all on a device that never
delivered a frame, so `stop()` hands the stream to a daemon thread and returns at once. A press
never waits for those closes unless it has to re-enumerate devices (below), and even then it
waits for each close at most once: a close that is still stuck after that is left alone for good,
so one wedged device cannot tax every later dictation.

Opening can block too (Pa_OpenStream on a Bluetooth device that goes away mid-open). With
`open_timeout` set, the open runs on a helper thread and `start()` gives up after that long with
`MicOpenTimeout`, so a hung open costs one press, not every press after it. A stream that the
stuck open hands back later is closed at once.

PortAudio lists devices once, when it initialises, so it keeps naming the old default input after
AirPods connect or a USB mic is unplugged. Before each open, `start()` asks CoreAudio which device
is the default now and re-initialises PortAudio when it changed, or when the session marked the
last stream stale (a press that heard nothing). A refresh that cannot run yet (a close or an open
still in flight) or that fails is tried again on the next press. No app restart."""
from __future__ import annotations

import sys
import threading
import time
from typing import Callable

import numpy as np

# The press heard nothing and macOS has not (or not yet) allowed the microphone, or the grant
# could not be read. Kept word for word: `app/errors.py` recognises it as a permission problem.
MIC_STALL_HINT = ("no audio from the microphone in {seconds}s: "
                  "System Settings > Privacy & Security > Microphone, add your terminal app")
# The press heard nothing although macOS says the microphone is allowed. Honest about what is
# known: the device opened and stayed silent, which is what a Bluetooth headset that is still
# waking up, a muted or unplugged input, or a device held by another app looks like. Deliberately
# free of the words of the permission hint, so it is never shown as a permission problem.
MIC_NO_SOUND_HINT = ("the microphone sent no sound within {seconds}s of the key press: a "
                     "Bluetooth headset can take a moment to wake up, so try again; if it keeps "
                     "happening, check the input in System Settings > Sound")

# Longest a press that needs a device refresh waits for streams still closing. A healthy close
# takes about one buffer. A close still stuck after this is never waited on again; the refresh is
# put off until it finishes, and the new stream opens on the old device list meanwhile.
RELEASE_JOIN_SECONDS = 0.5

# Microphone permission words, as `mic_authorization` reports them.
MIC_GRANTED, MIC_DENIED, MIC_UNDETERMINED, MIC_RESTRICTED = (
    "granted", "denied", "undetermined", "restricted")


class MicStalled(RuntimeError):
    """The stream opened and delivered nothing. Almost always a missing Microphone grant."""


class MicOpenTimeout(MicStalled):
    """Opening the input stream did not finish within `open_timeout`. The recording is disarmed
    and the recorder marked stale; a stream the stuck open hands back later is closed."""


def _default_stream_factory(sample_rate: int, callback):
    import sounddevice as sd

    return sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=callback)


def _default_audio_init() -> None:
    """Load PortAudio. Importing sounddevice initialises it and enumerates the devices, which
    opens no stream and captures nothing."""
    import sounddevice  # noqa: F401


def mic_authorization() -> str | None:
    """What macOS says about this process and the microphone, or None when it cannot be read.

    Reading the status never shows the permission prompt; only a request does, and the setup
    guide is the only code that makes one."""
    try:
        from AVFoundation import AVCaptureDevice, AVMediaTypeAudio

        code = int(AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeAudio))
    except Exception:  # noqa: BLE001 - no AVFoundation, or it refused: unknown, not an error
        return None
    # 0 not determined, 1 restricted, 2 denied, 3 authorised
    return {3: MIC_GRANTED, 2: MIC_DENIED, 1: MIC_RESTRICTED}.get(code, MIC_UNDETERMINED)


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
        stream_factory: Callable | None = None,
        clock: Callable[[], float] = time.monotonic,
        warn_seconds: float = 0.0,
        device_probe: Callable[[], object] | None = None,
        refresh_devices: Callable[[], None] | None = None,
        audio_init: Callable[[], None] | None = None,
        open_timeout: float | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        # Longest start() waits for the stream to open, or None to open on the caller's thread
        # with no limit.
        self.open_timeout = open_timeout
        self.max_frames = int(max_seconds * sample_rate)
        self.on_limit: Callable[[], None] | None = None
        self.on_warn: Callable[[], None] | None = None
        # The frame count at which on_warn fires; None (warn_seconds off, or not shorter than the
        # cap itself) means no warning at all.
        warn_frames = self.max_frames - int(warn_seconds * sample_rate)
        self._warn_at = warn_frames if warn_seconds > 0 and 0 < warn_frames < self.max_frames else None
        self._warn_fired = False
        # Set by the first block delivered after start(). The session waits on this before it
        # plays the start cue, so Tink means frames are flowing rather than "a stream exists".
        self.first_frame_seen = threading.Event()
        # Milliseconds from start() to the stream running, and to its first block, for the last
        # dictation. None until known. Numbers only; written to history by the session.
        self.last_open_ms: float | None = None
        self.last_first_frame_ms: float | None = None
        self._factory = stream_factory or _default_stream_factory
        self._audio_init = audio_init or _default_audio_init
        self._clock = clock
        self._chunks: list[np.ndarray] = []
        self._frames = 0
        self._limit_fired = False
        self._armed = False
        self._take = 0  # bumped by every start(): what tells a late block which dictation it is
        self._stream = None
        self._started_at: float | None = None
        self._lock = threading.Lock()
        # The default input device the last stream was opened on, and whether something said the
        # last stream was no good. Either one changing makes the next open re-enumerate devices.
        self._device_probe = device_probe or _default_input_device
        self._refresh_devices = refresh_devices or _refresh_portaudio_devices
        self._last_device: object | None = None
        self._stale = False
        # Names the stream that currently owns the callback. Every stream gets its own closure
        # carrying its token, so a block from a stream we have let go of (its stop() may outlive
        # us) is dropped before it can touch the lock or the buffers.
        self._token: object | None = None
        # Closes (and timed-out opens) still running. `_releasers` may be waited on once;
        # `_abandoned` holds the ones a wait already gave up on, which are only ever polled.
        self._releasers: list[threading.Thread] = []
        self._abandoned: list[threading.Thread] = []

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

    def prepare(self) -> None:
        """Load PortAudio and note the default input device, so the first press pays only for
        its own stream. Opens no stream and captures nothing. Best effort: a failure here shows
        up again, with its real cause, on the first press."""
        try:
            self._audio_init()
        except Exception as e:  # noqa: BLE001 - the press reports a missing PortAudio properly
            _note(f"could not load the audio library yet ({type(e).__name__})")
        device = self._probe_device()
        if device is not None:
            self._last_device = device

    def _callback_for(self, token: object):
        def callback(indata, frames, time_info, status) -> None:
            if token is not self._token:
                return  # a stream we no longer own: not audio for this dictation
            self._callback(indata, frames, time_info, status)

        callback.recorder = self  # type: ignore[attr-defined]
        return callback

    def _callback(self, indata, frames, time_info, status) -> None:
        # `_take` is read before `_armed` so that an interleaved stop()+start() can only ever
        # make this block look stale, never make a stale block look current.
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
                started = self._started_at
                if started is not None:
                    self.last_first_frame_ms = round((self._clock() - started) * 1000.0, 1)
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
                # only ever run once.
                self._limit_fired = True
                hit, fire = True, self.on_limit
        if warned and warn is not None:
            threading.Thread(target=warn, name="recorder-on-warn", daemon=True).start()
        if hit and fire is not None:
            # Never run user code inline on the audio thread; it will call stop().
            threading.Thread(target=fire, name="recorder-on-limit", daemon=True).start()

    def _probe_device(self) -> object | None:
        try:
            return self._device_probe()
        except Exception:  # noqa: BLE001 - a probe that cannot answer means "no change known"
            return None

    def mark_stale(self) -> None:
        """Say the last stream did not deliver (a dead press, a device that went away).

        The next start() re-enumerates PortAudio's devices before it opens. Best effort and
        lock-free: a flag write racing an open can at worst cost one extra refresh."""
        self._stale = True

    def _release_async(self, stream) -> threading.Thread:
        """End a stream on a daemon thread, remembering the thread so a device refresh can wait
        for every release in flight before it re-enumerates."""
        thread = threading.Thread(target=self._finish, args=(stream,),
                                  name="recorder-release", daemon=True)
        self._releasers = [t for t in self._releasers if t.is_alive()] + [thread]
        thread.start()
        return thread

    def _settle_releases(self) -> bool:
        """True when no close or open is still running. Waits, briefly and at most once per
        thread, for the closes not yet waited on; a thread still alive after that wait moves to
        `_abandoned` and is never waited on again."""
        deadline = time.monotonic() + RELEASE_JOIN_SECONDS
        for thread in list(self._releasers):
            thread.join(max(0.0, deadline - time.monotonic()))
        self._abandoned = [t for t in self._abandoned + self._releasers if t.is_alive()]
        self._releasers = []
        return not self._abandoned

    def _refresh_if_needed(self) -> None:
        """Re-enumerate PortAudio's devices when the default input changed or the last stream
        was marked stale. Only a press that needs a refresh waits for closes in flight. The
        need is cleared only once a refresh has actually run, so one that had to be put off, or
        that failed, is tried again on the next press."""
        device = self._probe_device()
        changed = (device is not None and self._last_device is not None
                   and device != self._last_device)
        if not (self._stale or changed):
            if device is not None:
                self._last_device = device
            return
        if not self._settle_releases():
            # Re-enumerating under a stream that is still open is not safe.
            _note("old stream still closing, keeping the previous device list for now")
            return
        try:
            self._refresh_devices()
        except Exception as e:  # noqa: BLE001 - the old device list beats no recording
            _note(f"could not refresh the device list ({type(e).__name__}), will try again")
            return
        self._stale = False
        if device is not None:
            self._last_device = device

    def _open_stream(self, t0: float, take: int) -> None:
        self._refresh_if_needed()
        token = object()
        # Built outside the lock: Pa_OpenStream can take a while on a waking device, and no
        # callback can run before start().
        stream = self._factory(self.sample_rate, self._callback_for(token))
        with self._lock:
            # Still this dictation's open: not stopped, closed, or given up on (a timed-out open
            # whose press is over must not hand its stream to the next press).
            keep = self._armed and self._take == take and self._stream is None
            if keep:
                self._token, self._stream = token, stream
        if not keep:
            self._finish(stream)  # stopped or closed while the stream was being built
            return
        try:
            stream.start()
        except Exception:
            # Drop it under the lock, then close it outside the lock (closing while holding it
            # is the deadlock close() also avoids).
            with self._lock:
                ours = self._stream is stream
                if ours:
                    self._stream = None
                    self._token = None
            try:
                stream.close()
            except Exception:  # noqa: BLE001 - a stream that never started may refuse to close
                pass
            if not ours:
                return  # stopped or closed meanwhile (shutdown): that path owns the outcome
            raise
        self.last_open_ms = round((self._clock() - t0) * 1000.0, 1)

    def _open_with_timeout(self, t0: float, take: int) -> None:
        """`_open_stream` on a helper thread, given up on after `open_timeout`."""
        failure: list[BaseException] = []

        def run() -> None:
            try:
                self._open_stream(t0, take)
            except BaseException as e:  # noqa: BLE001 - handed to the waiting press
                failure.append(e)

        thread = threading.Thread(target=run, name="recorder-open", daemon=True)
        thread.start()
        thread.join(self.open_timeout)
        if thread.is_alive():
            # Counted with the closes in flight: no device refresh may run under it.
            self._abandoned.append(thread)
            self._stale = True
            raise MicOpenTimeout(f"the microphone did not open within {self.open_timeout}s")
        if failure:
            raise failure[0]

    def start(self) -> None:
        """Arm a recording, then open the microphone for it.

        Arming comes first, so the first block the new stream delivers is already kept. Returns
        once the stream is running, which is usually tens of milliseconds and can be longer for a
        Bluetooth headset; it does not wait for the first block (see `wait_ready`). Raises what
        PortAudio raises (no input device, for example), or `MicOpenTimeout`, with the recording
        disarmed again."""
        with self._lock:
            self._chunks, self._frames, self._limit_fired = [], 0, False
            self._warn_fired = False
            self.first_frame_seen.clear()
            self.last_open_ms = self.last_first_frame_ms = None
            self._take += 1
            take = self._take
            self._started_at = t0 = self._clock()
            self._armed = True
            need_open = self._stream is None
        if not need_open:
            return
        try:
            if self.open_timeout is None:
                self._open_stream(t0, take)
            else:
                self._open_with_timeout(t0, take)
        except BaseException:
            with self._lock:
                self._armed = False
                self._started_at = None
            raise

    def stop(self) -> np.ndarray:
        """Disarm, let the microphone go, and hand back what was captured.

        The stream is closed on a daemon thread, so a wedged device cannot hold the caller."""
        stream = self._detach()
        with self._lock:
            chunks, self._chunks = self._chunks, []
            self._limit_fired = False
        if stream is not None:
            self._release_async(stream)
        if not chunks:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def close(self) -> None:
        """Give the device back now. Best effort, and safe to call twice or on a never-opened one.

        Both steps must be attempted: a stream that already finished still has to be closed, or
        sounddevice's atexit handler finds it open and blocks the interpreter inside
        Pa_Terminate."""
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
