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

Keeping every other word. The thread on which macOS hands over sound runs PortAudio's own code and
nothing of ours: that puts the sound into a buffer, and a thread of ours fetches it from there and
calls the callback (`_Microphone` says why). Below, "the audio thread" is this thread of ours. What
is said reaches the recording a moment later, so a stop that wants all of it calls `catch_up()`
first. This holds for the usual 16,000 samples a second. With another `audio.sample_rate` there is
no such buffer (`_default_stream_factory` says why).

The duration cap is enforced from inside the callback, which stops appending once max_frames
is reached and fires `on_limit` once, on a fresh thread. The callback never touches the stream:
ending it waits for the audio thread, and a thread cannot wait for itself.

A microphone can be interrupted in the middle of a recording: another program changes its rate, or
the headset goes away. PortAudio then ends the stream by itself, or the sound no longer fits the
time that passes: there is too much of it, or too little. `_Microphone` notices all three,
`interrupted` keeps which one it was, and the recording ends the way it does at the cap, with what it
has. Nothing of this counts before the first sound: a press that hears nothing has its own answer.

Shortly before the cap (`warn_seconds` ahead of it) `on_warn` fires once per recording the same way,
so the user can wrap up instead of being cut mid-sentence.

Closing a stream (Pa_StopStream, then close) can block, most of all on a device that never
delivered a frame, so `stop()` hands the stream to a daemon thread and returns at once. A press
never waits for those closes unless it has to re-enumerate devices (below), and even then it
waits for each close at most once: a close that is still stuck after that is left alone for good,
so one wedged device cannot tax every later dictation.

Opening can block too: Pa_OpenStream on a Bluetooth device that goes away mid-open, or
Pa_StartStream while a headset switches to its microphone profile. With `open_timeout` set, the
open runs on a helper thread and `start()` gives up after that long with `MicOpenTimeout`, so a
hung open costs one press, not every press after it. Giving up also lets go of the stream for that
press, so the next press opens a fresh one, and the helper closes whatever it was holding the
moment its stuck call returns: a late open never leaves the microphone running between
dictations. Giving up and the open finishing are decided under one lock, so an open that
finishes in the instant the press gives up is kept as a success instead of being dropped by
both sides; and `close()` ends every stream the recorder started that nobody else is closing, and
waits briefly for the others, those still opening included. `start(abort_if=...)` polls the caller's
Esc check while the press waits and gives up the same way, with `MicOpenAborted`. A call that never
returns at all keeps its stream; nothing can safely stop a stream from another thread while
PortAudio is still inside it.

The trade a slow call forces. PortAudio does not promise that two of its calls can run at once,
but refusing to open until a slow one returns would cost the first words of the next dictation. So
while a close or an open is still running on its thread, later presses open new streams beside it
on the device list PortAudio already has, and the device refresh waits until that call has
returned. The note saying so is printed once per call, not on every press.

A close that hangs. A fault of PortAudio (see `LATENCY_S`) can keep the thread that ends a
recording for good, and then every open in this process hangs too: only a new start of Sayso helps.
`stuck()` says so once an end has been running for `STUCK_AFTER_S`. But a slow headset looks the
same, and its close does come through. So a press waits its own time beside such a close, as beside
any other: when its open works by then, it records, and `stuck()` is over. If not, it raises
`MicStuck`. Only from `REFUSE_AFTER_S` on does a press raise that at once. What that costs: a close
that takes even longer can come through right after such a press, which would have recorded.

PortAudio lists devices once, when it initialises, so it keeps naming the old default input after
AirPods connect or a USB mic is unplugged. Before each open, `start()` asks CoreAudio which device
is the default now and re-initialises PortAudio when it changed, or is the first one since
PortAudio was loaded, or when the last press did not work: its stream did not open, or the session
marked it stale because it heard nothing. A refresh that cannot run yet (a close or an open still
in flight) or that fails is tried again on the next press. No app restart."""
from __future__ import annotations

import atexit
import contextlib
import math
import sys
import threading
import time
from collections import deque
from typing import Callable

import numpy as np

# The press heard nothing and macOS has not (or not yet) allowed the microphone, or the grant
# could not be read. Kept word for word: `app/errors.py` recognises it as a permission problem.
MIC_STALL_HINT = ("no audio from the microphone in {seconds}s: "
                  "System Settings > Privacy & Security > Microphone, allow your terminal app")
# The press heard nothing although macOS says the microphone is allowed. Honest about what is
# known: the device opened and stayed silent, which is what a Bluetooth headset that is still
# waking up, a muted or unplugged input, or a device held by another app looks like, and also an
# open that hangs in macOS, which only a new start of Sayso ends. (An end that hangs is known, and
# has its own words below.) Deliberately free of the words of the permission hint, so it is never
# shown as a permission problem.
MIC_NO_SOUND_HINT = ("the microphone sent no sound within {seconds}s of the key press: a "
                     "Bluetooth headset can take a moment to wake up, so try again; if it keeps "
                     "happening, start Sayso again, and check the input in System Settings > "
                     "Sound")

# The end of an earlier recording hangs in macOS (`stuck`). For the terminal; the app has a button
# for it, Restart Sayso (app/errors.py).
START_AGAIN = "Press Ctrl+C, then start Sayso again."
MIC_STUCK_HINT = f"macOS did not let go of the microphone, so Sayso can't hear you. {START_AGAIN}"

# Longest that a press that needs a device refresh, and close(), wait for streams still closing. A
# healthy close takes about a quarter of a second (213 to 308 ms on GitHub's Macs). No press waits
# again for a close still stuck after this; the refresh is put off until it finishes, and the new
# stream opens on the old device list meanwhile.
RELEASE_JOIN_SECONDS = 0.5

# The end of a recording that has been running this long hangs. A healthy one takes 0.15 to 0.45 s,
# and the slowest on GitHub's Macs, kept busy on purpose, took 1.55 s: this is about twice as long.
# It is also what a press waits for a waking headset (`audio.stall_seconds`), so one made right
# after a recording that hangs knows the cause when it gives up. A headset that takes even longer to
# end gets the message too early, and the message goes away by itself.
STUCK_AFTER_S = 3.0

# From here on a press is refused at once, so that nobody talks for three seconds to a microphone
# that will not open. Not sooner: with a headset that is slow to end, a press that waits its three
# seconds can still record. Ten seconds is more than six times the slowest end measured (above).
REFUSE_AFTER_S = 10.0

# The wait for a stream to open is sliced this finely, so that the caller's Esc check can cut it.
OPEN_WAIT_SLICE_S = 0.025

# Microphone permission words, as `mic_authorization` reports them.
MIC_GRANTED, MIC_DENIED, MIC_UNDETERMINED, MIC_RESTRICTED = (
    "granted", "denied", "undetermined", "restricted")


class MicStalled(RuntimeError):
    """The stream opened and delivered nothing. Almost always a missing Microphone grant."""


class MicOpenTimeout(MicStalled):
    """Opening the input stream did not finish within `open_timeout`. The recording is disarmed,
    the stream (if one was already made) let go of, and the recorder marked stale; the helper
    closes the stream when its stuck call returns."""


class MicStuck(MicOpenTimeout):
    """macOS keeps the microphone from this process, because the end of an earlier recording hangs
    (`stuck`). Raised when a press has waited in vain, and at once when that end has been running
    for REFUSE_AFTER_S. Only a new start of Sayso helps."""


class MicOpenAborted(RuntimeError):
    """The caller's `abort_if` (Esc) ended the wait for the stream to open. Handled like a
    timeout inside the recorder, but not a microphone problem, so nothing is reported."""


_now = time.monotonic   # it stands still while the Mac sleeps

# The ends of recordings that run right now, with the time each began, and when a recording last
# heard its first sound. For the whole process, as the fault is: a new recorder (Try Again builds
# one, and Test Microphone has its own) gets no microphone either.
_ending: dict[object, float] = {}
_heard_at = float("-inf")


def _hangs(seconds: float) -> bool:
    """The end of a recording has been running for `seconds`, and no later recording has heard
    anything since that end began."""
    now = _now()
    return any(began >= _heard_at and now - began >= seconds for began in list(_ending.values()))


def stuck() -> bool:
    """True while macOS keeps the microphone from this process, as far as anybody can tell: the end
    of a recording hangs (`STUCK_AFTER_S`)."""
    return _hangs(STUCK_AFTER_S)


def heard_at() -> float:
    """When a recording last began to hear something, on the clock of `time.monotonic`."""
    return _heard_at


class _OpenAttempt:
    """One press's open, shared between the press and its helper thread.

    Both sides decide who owns the stream under the recorder's lock, so whichever decides second
    sees what the first one did, whatever the interleaving:

    * `kept`: the helper's start() returned while the press still wanted it, and the stream is
      the recorder's. A press that gives up after that finds it set and takes the open as having
      succeeded after all, so a running stream is never left without an owner.
    * `given_up`: the press stopped waiting first. A start() that returns after that never keeps
      its stream; `orphan` is the stream the press let go of, which only the helper can close,
      because it may still be inside start() on it."""

    __slots__ = ("given_up", "kept", "orphan")

    def __init__(self) -> None:
        self.given_up = False
        self.kept = False
        self.orphan: object | None = None


# What Sayso asks PortAudio for. PortAudio makes two sizes out of it (CalculateOptimalBufferSize in
# its pa_mac_core.c, computeRingBufferSize in pa_mac_core_utilities.c):
# - Its buffer: twice the latency at our rate, rounded up to a power of two. 0.13 s makes 8,192
#   samples, which is half a second at 16,000 a second. Sound comes in whole steps, so it can be
#   full one step earlier: after 0.5 s with a MacBook's microphone, 0.38 s with the slowest headset
#   of today.
# - The step in which the device hands over its sound: what is left of the latency after the device's
#   own delay, in whole blocks. That is 13 ms for a MacBook's microphone, 43 ms for a USB one, up to
#   130 ms for a headset, and up to 0.26 s for an old headset with 8,000 samples a second.
# Asked for nothing it takes the smallest step a device has, 15 samples for a MacBook's microphone:
# it subtracts a delay counted at the device's 48,000 samples a second from one counted at our 16,000.
#
# The steps stay as PortAudio sets them. macOS tells every stream of ours when the step changes
# (kAudioDevicePropertyBufferFrameSize), and a stream that is just stopping then waits for that news
# while the news waits for the stream. On GitHub's Macs both hung for good, and no microphone opened
# in that process any more. It is a known fault of PortAudio (its issue 1174), cured in its source in
# October 2026 but in no release so far. The app has a PortAudio with the cure (packaging/portaudio),
# Sayso from source has not. PortAudio asks for the same step at every open, which changes nothing
# after the first one. So all streams at 16,000 samples a second use the same two numbers: don't make
# them depend on the microphone or on the recording. An end that hangs all the same is noticed (`stuck`).
#
# Both are chosen for 16,000 samples a second, what Sayso records at, and are only used there. At
# 48,000 the buffer would last 0.34 s, and an old headset hands over up to 0.51 s at a time. With
# another `audio.sample_rate` the microphone opens as it did before (`_default_stream_factory`).
LATENCY_S = 0.13
BLOCK_SAMPLES = 160
BUFFERED_RATE = 16000

# How often the thread that fetches the sound looks for more.
FETCH_EVERY_S = 0.01

# The longest that sound is on its way from the microphone to the recording. It comes with the
# microphone's next step: after about 20 ms on a MacBook, up to 0.15 s with a headset, 0.28 s with
# the slowest one. So a press waits this much longer for its first sound, and a stop at most this
# long for its last. Only a microphone that has stopped delivering, or a very busy Mac, needs all
# of it.
LAST_SOUND_WAIT_S = 0.3

# What interrupted a microphone (`Recorder.interrupted`): PortAudio ended the stream by itself, or
# there was more or less sound than time that passed.
ENDED, MORE, LESS = "ended", "more", "less"

# How long a recording goes on after PortAudio ended its stream by itself. The one hang we still
# know needs our end at the very moment at which macOS refuses the sound: once in 4,046 recordings on
# GitHub's Macs.
ENDED_WAIT_S = 0.3

# How far sound and time have to be apart before the microphone is called interrupted. The most that
# `_Pace` counted in a normal recording was 0.12 s (577 of them on GitHub's Macs, busy ones too). The
# sound comes in steps of 0.26 s at most (see `LATENCY_S`).
APART_S = 1.0
WITHIN_S = 5.0
MARK_EVERY_S = 1.0
ON_TIME_S, LATE_S = 0.1, 0.3    # from one look to the next (see FETCH_EVERY_S)


class _Pace:
    """Compares the sound of a recording with the time that passes, look by look.

    MORE: APART_S more sound than time within WITHIN_S. The device's rate went up, and PortAudio goes
    on with the old one: double the rate makes double the sound, at half the speed. It counts against
    the most that the sound was ever ahead of the time until then. So sound that is only late never
    counts, also when we were held up and then read what waited piece by piece: it only gets back to
    where it was. For the same reason a slow start delays this sign, as lost sound does: the time
    counts from the start on, and what was missing has to be made up for first.

    LESS: the microphone left sound out, or is gone. A busy Mac loses sound too, and that is no
    interruption. So it takes one of two things, and both only after the first second of sound,
    because a headset that wakes up may pause:
    - not one sample for APART_S, counted over the looks that came on time. A late one adds nothing:
      then this Mac may have stood still, macOS's sound included,
    - APART_S less sound than time within WITHIN_S, while none of our looks was late, nor the one
      before them, and PortAudio lost nothing. A rate that goes up and right back can do that."""

    def __init__(self, began: float, now: float) -> None:
        self._began, self._looked, self._late = began, now, -math.inf
        self._sound = self._without = self._most = 0.0
        # (when, the most that the sound was ever ahead of the time until then), a second apart.
        self._marks = deque([(began, 0.0)], maxlen=round(WITHIN_S / MARK_EVERY_S) + 1)
        # (when, how far ahead) of the last WITHIN_S: only what no later one reached again.
        self._highs: deque[tuple[float, float]] = deque()

    def look(self, sound: float, now: float, lost: bool) -> str:
        """One look, over at `now`, found `sound` seconds of it, and PortAudio says whether it lost
        some. MORE, LESS or ""."""
        passed, self._looked = now - self._looked, now
        if lost or passed > LATE_S:
            self._late = now
        self._sound += sound
        ahead = self._sound - (now - self._began)
        self._most = max(self._most, ahead)
        if now - self._marks[-1][0] >= MARK_EVERY_S:
            self._marks.append((now, self._most))
        if ahead - self._marks[0][1] >= APART_S:
            return MORE
        if self._sound < APART_S:
            return ""
        if sound:
            self._without = 0.0
        elif passed <= ON_TIME_S:
            self._without += passed
        while self._highs and self._highs[-1][1] <= ahead:
            self._highs.pop()
        self._highs.append((now, ahead))
        while self._highs[0][0] < now - WITHIN_S:
            self._highs.popleft()
        left_out = self._highs[0][1] - ahead
        punctual = now - self._late > WITHIN_S + LATE_S
        return LESS if self._without >= APART_S or (left_out >= APART_S and punctual) else ""


class _Microphone:
    """The default input device, read by a thread of our own. To the recorder it looks like a
    PortAudio stream with a callback: `callback(block, frames, time_info, status)` gets every piece
    of sound, in order, and `callback.interrupted(what)` is told once when no more sound comes, or
    none that is right (ENDED, MORE or LESS).

    It is not one, because macOS gives the thread that calls back a few milliseconds each time, and
    a callback in Python first needs the interpreter. Another thread can hold that for longer (a
    finished piece being made ready for the speech engine, any work of ours on a busy Mac), and then
    macOS skips ahead and the sound is gone. PortAudio's own code needs no interpreter: it collects
    the sound in a buffer, and we may come nearly half a second late (see `LATENCY_S`)."""

    def __init__(self, sample_rate: int, callback) -> None:
        import sounddevice as sd

        self._callback = callback
        self._rate = sample_rate
        self._began = 0.0
        self._over = threading.Event()
        self._asked = threading.Event()       # somebody waits in catch_up()
        self._caught_up = threading.Event()
        self._fetcher: threading.Thread | None = None
        self._stream = sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32",
                                      blocksize=BLOCK_SAMPLES, latency=LATENCY_S)

    def start(self) -> None:
        self._began = _now()    # before the first sound can come
        self._stream.start()
        self._fetcher = threading.Thread(target=self._fetch, name="recorder-fetch", daemon=True)
        self._fetcher.start()

    def _fetch(self) -> None:
        may_nap = None      # begun and ended here: a microphone can hang while it opens or closes
        with contextlib.suppress(Exception):    # it records without that as well
            may_nap = _stay_awake()
        try:
            noted = looked = False
            pace = _Pace(self._began, _now())
            while not self._over.is_set():
                asked = self._asked.is_set()
                try:
                    # Asked before the look, which then finds all that came before an end.
                    running = self._stream.active
                    # Only what is there: a read of more would wait inside PortAudio, and for good
                    # when the device is gone.
                    frames = self._stream.read_available
                    block, lost = self._stream.read(frames) if frames else (None, False)
                except Exception as e:  # noqa: BLE001 - what was recorded so far still counts
                    _note(f"the microphone stopped ({type(e).__name__})")
                    self._callback.interrupted(ENDED)
                    return
                if lost and not noted:
                    noted = True
                    _note("this Mac was too busy to take all of the sound: some sound is missing")
                if frames:
                    self._callback(block, frames, None, None)
                what = pace.look(frames / self._rate, _now(), lost) if running else ENDED
                if what:
                    self._callback.interrupted(what)
                    return
                if asked:
                    # The first look brings what was there when somebody asked. What the device was
                    # still collecting at that moment comes with its next step.
                    if looked and frames:
                        self._asked.clear()
                        self._caught_up.set()
                    looked = not (looked and frames)
                if not frames:
                    self._over.wait(FETCH_EVERY_S)
        finally:
            self._over.set()        # first: whoever asks from now on has nothing to wait for
            self._caught_up.set()
            if may_nap is not None:
                may_nap()

    def catch_up(self, timeout: float) -> None:
        """Wait until all sound that the device has collected by now is handed over, about `timeout`
        seconds at most. Less than a block (BLOCK_SAMPLES) can stay behind in PortAudio."""
        self._caught_up.clear()
        self._asked.set()
        if self._fetcher is not None and not self._over.is_set():
            if not self._caught_up.wait(timeout):
                # Python may have been held up all that time. Then the thread gets its turn now.
                self._caught_up.wait(2 * FETCH_EVERY_S)

    def stop(self) -> None:
        """Ends the fetching first: PortAudio's stream must not be read while it ends."""
        self._over.set()
        if self._fetcher is not None and self._fetcher.is_alive():
            self._fetcher.join()
        self._stream.stop()

    def close(self) -> None:
        self._stream.close()


def _stay_awake() -> Callable[[], None] | None:
    """Tell macOS that this app is recording, and give back what tells it that this is over.

    macOS slows an app down that shows no window, as Sayso with the recording bar switched off
    (App Nap): a wait of FETCH_EVERY_S can then take longer than PortAudio's buffer lasts."""
    foundation = sys.modules.get("Foundation")  # the app has loaded it, and only an app can nap
    if foundation is None:
        return None
    process = foundation.NSProcessInfo.processInfo()
    activity = process.beginActivityWithOptions_reason_(
        foundation.NSActivityUserInitiatedAllowingIdleSystemSleep
        | foundation.NSActivityLatencyCritical, "Recording")
    return lambda: process.endActivity_(activity)


def _default_stream_factory(sample_rate: int, callback):
    if sample_rate == BUFFERED_RATE:
        return _Microphone(sample_rate, callback)
    # The way it was before the buffer: PortAudio chooses the step and calls us on macOS's thread.
    # That can lose sound on a busy Mac (`_Microphone` says why), but the buffer would be too small
    # here: with an old headset up to a third of the sound would be lost on any Mac (#171).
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


def drop_exit_handler() -> None:
    """For a process that ends while a thread is still inside PortAudio. sounddevice's exit handler
    beside that thread would abort the process, and macOS takes the device back anyway."""
    atexit.unregister(getattr(sys.modules.get("sounddevice"), "_exit_handler", None))


def _note(message: str) -> None:
    try:
        print(f"recorder: {message}", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001 - a closed stderr must never break a dictation
        pass


class Recorder:
    # Called on the audio thread with every block the stream delivers, for the recording bar's
    # level meter (`app.bar_model.LevelMeter.feed`). It must be cheap and must never block, and it
    # must not keep `indata`, which is only valid during the callback. Anything it raises is
    # swallowed here: a callback that raises ends the fetching. None (the default, and whenever
    # the bar is off) costs one attribute read.
    level_tap: Callable | None = None

    # True while Sayso restarts (app/controller.py): the process is about to end, and a recording
    # that begins now would end with it. A press gets the same answer as with a stuck microphone.
    on_hold = False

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
        # What interrupted the microphone in the last dictation: ENDED, MORE, LESS, or "".
        self.interrupted = ""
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
        # The default input device the last stream was opened on, whether there was none when
        # PortAudio was loaded, and whether something said the last stream was no good. Any of
        # them can make the next open re-enumerate devices.
        self._device_probe = device_probe or _default_input_device
        self._refresh_devices = refresh_devices or _refresh_portaudio_devices
        self._last_device: object | None = None
        self._none_listed = False
        self._stale = False
        # Names the stream that currently owns the callback. Every stream gets its own closure
        # carrying its token, so a block from a stream we have let go of (its stop() may outlive
        # us) is dropped before it can touch the lock or the buffers.
        self._token: object | None = None
        # Every stream that has started and that nobody has taken charge of closing yet: the one
        # recording, or one a race left without an owner. close() ends them all, so no stream the
        # recorder ever started can outlive it. Changed only under the lock.
        self._live: set[object] = set()
        # The helper of the latest open, running or done. Then the closes (and timed-out opens)
        # still running: a press may wait once for those in `_releasers`; `_abandoned` holds the
        # ones a wait already gave up on, which a press only ever polls. close() waits for them all.
        self._opener: threading.Thread | None = None
        self._releasers: list[threading.Thread] = []
        self._abandoned: list[threading.Thread] = []
        # The stuck threads a "still closing" note has already been printed for.
        self._noted: set[threading.Thread] = set()

    @property
    def is_open(self) -> bool:
        return self._stream is not None

    @property
    def is_recording(self) -> bool:
        return self._armed and not self._limit_fired

    @property
    def stuck(self) -> bool:
        """Whether that is why a press heard nothing: macOS keeps the microphone, or Sayso is about
        to end (`on_hold`)."""
        return self.on_hold or stuck()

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
        self._none_listed = device is None
        if device is not None:
            self._last_device = device

    def _callback_for(self, token: object):
        def callback(indata, frames, time_info, status) -> None:
            if token is not self._token:
                return  # a stream we no longer own: not audio for this dictation
            self._callback(indata, frames, time_info, status)
            tap = self.level_tap
            if tap is not None:
                try:
                    tap(indata)
                except Exception:  # noqa: BLE001 - the recording matters more than its level
                    pass

        callback.recorder = self  # type: ignore[attr-defined]
        callback.interrupted = (  # type: ignore[attr-defined]
            lambda what: self._interrupted(token, what))
        return callback

    def _callback(self, indata, frames, time_info, status) -> None:
        global _heard_at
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
                _heard_at = _now()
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

    def _interrupted(self, token: object, what: str) -> None:
        """The last word of the audio thread: no more sound comes for this dictation, or none that is
        right. Before the first sound it is a press that heard nothing (`_wait_for_frames` in the
        session)."""
        with self._lock:
            if not (token is self._token and self.is_recording and self.first_frame_seen.is_set()):
                return
            self.interrupted = what
        end = threading.Timer(ENDED_WAIT_S if what == ENDED else 0.0, self._end_interrupted,
                              (token,))
        end.name, end.daemon = "recorder-interrupted", True
        end.start()

    def _end_interrupted(self, token: object) -> None:
        """End the recording as at the cap, unless somebody has done so by now."""
        with self._lock:
            if token is not self._token:
                return
            self._limit_fired, fire = True, self.on_limit
        if fire is not None:
            fire()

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
        changed = (device is not None and device != self._last_device
                   and (self._last_device is not None or self._none_listed))
        if not (self._stale or changed):
            if device is not None:
                self._last_device = device
            return
        if not self._settle_releases():
            # Re-enumerating under a stream that is still open is not safe. Said once per stuck
            # thread (see the module notes for why the press opens anyway).
            fresh = [t for t in self._abandoned if t not in self._noted]
            self._noted = set(self._abandoned)
            if fresh:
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

    def _open_stream(self, t0: float, take: int, attempt: _OpenAttempt | None = None) -> None:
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
                given_up = attempt is not None and attempt.given_up
            try:
                stream.close()
            except Exception:  # noqa: BLE001 - a stream that never started may refuse to close
                pass
            if not ours or given_up:
                return  # stopped, closed or given up on meanwhile: that path owns the outcome
            raise
        with self._lock:
            # Re-checked now that start() has returned, which can be long after the press gave
            # up on it: a stream nobody is recording into must not keep the microphone open. The
            # same lock as the press's give-up, so exactly one of the two decides.
            ours = self._stream is stream
            given_up = attempt is not None and attempt.given_up
            wanted = ours and not given_up and self._armed and self._take == take
            if wanted:
                self._live.add(stream)
                if attempt is not None:
                    attempt.kept = True
            elif ours:
                self._stream = None
                self._token = None
            # Let go of by the press that gave up: nobody else will close it.
            orphan = attempt is not None and attempt.orphan is stream
        if not wanted:
            if ours or orphan:
                self._finish(stream)
            return  # otherwise stop() or close() took it, and closes it itself
        self.last_open_ms = round((self._clock() - t0) * 1000.0, 1)

    def _give_up_open(self, take: int, attempt: _OpenAttempt) -> bool:
        """The press stops waiting for its open. Returns True when the open won the race: its
        start() returned and kept the stream before the press got here, so the press goes on as
        if it had not given up (and nothing is left without an owner).

        Otherwise disarm, and let go of the stream the helper may already have made, so the next
        press opens a fresh one. The stream itself is not touched here, because the helper may
        still be inside start() on it; the helper closes it once that returns."""
        with self._lock:
            if attempt.kept:
                return True
            attempt.given_up = True
            if self._take == take:
                attempt.orphan, self._stream = self._stream, None
                self._token = None
                self._armed = False
                self._started_at = None
        return False

    def _open_with_timeout(self, t0: float, take: int,
                           abort_if: Callable[[], bool] | None = None) -> None:
        """`_open_stream` on a helper thread, given up on after `open_timeout`, or as soon as
        `abort_if` answers True."""
        failure: list[BaseException] = []
        attempt = _OpenAttempt()

        def run() -> None:
            try:
                self._open_stream(t0, take, attempt)
            except BaseException as e:  # noqa: BLE001 - handed to the waiting press
                failure.append(e)

        self._opener = thread = threading.Thread(target=run, name="recorder-open", daemon=True)
        thread.start()
        aborted = False
        deadline = time.monotonic() + (self.open_timeout or 0.0)
        while thread.is_alive():
            left = deadline - time.monotonic()
            if left <= 0:
                break
            thread.join(min(OPEN_WAIT_SLICE_S, left))
            if thread.is_alive() and abort_if is not None and abort_if():
                aborted = True
                break
        if thread.is_alive():
            if self._give_up_open(take, attempt):
                # The open finished between the last look and the give-up. It is ours and
                # running: a success. For an Esc, the caller's own wait sees the Esc next and
                # leaves the stream to the queued cancel, as after any other open.
                return
            # Counted with the closes in flight: no device refresh may run under it.
            self._abandoned.append(thread)
            if aborted:
                raise MicOpenAborted("the wait for the microphone to open was cancelled")
            if stuck():
                raise MicStuck(MIC_STUCK_HINT)
            raise MicOpenTimeout(f"the microphone did not open within {self.open_timeout}s")
        if failure:
            raise failure[0]

    def start(self, abort_if: Callable[[], bool] | None = None) -> None:
        """Arm a recording, then open the microphone for it.

        Arming comes first, so the first block the new stream delivers is already kept. Returns
        once the stream is running, which is usually tens of milliseconds and can be longer for a
        Bluetooth headset; it does not wait for the first block (see `wait_ready`). Raises what
        PortAudio raises (no input device, for example), `MicOpenTimeout`, or `MicOpenAborted`
        when `abort_if` (polled only with `open_timeout` set) ends the wait, with the recording
        disarmed again in every case. With a microphone that has been stuck for long, and while
        Sayso restarts, it raises `MicStuck` at once."""
        if self.on_hold or _hangs(REFUSE_AFTER_S):
            raise MicStuck(MIC_STUCK_HINT)
        with self._lock:
            self._chunks, self._frames, self._limit_fired = [], 0, False
            self._warn_fired = False
            self.first_frame_seen.clear()
            self.last_open_ms = self.last_first_frame_ms = None
            self.interrupted = ""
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
                self._open_with_timeout(t0, take, abort_if)
        except BaseException:
            # The next press lists the devices again, also when the default input is the same: a
            # microphone that was away when the list was made can come back with its old number.
            self._stale = True
            with self._lock:
                if self._take == take:
                    self._armed = False
                    self._started_at = None
            raise

    def catch_up(self, timeout: float) -> None:
        """Wait until the recording holds all sound that the device has collected by now, about
        `timeout` seconds at most.

        For a stop that keeps the recording. That sound gets here one step of the device later, more
        when this Mac is busy, and `stop()` lets go of what is still on its way. A microphone's own
        delay comes before that and is not waited for: about 30 ms on a MacBook."""
        with self._lock:
            stream, full = self._stream, self._limit_fired
        if stream is not None and not full and hasattr(stream, "catch_up"):
            stream.catch_up(timeout)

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

    def blocks_since(self, index: int) -> tuple[int, list[np.ndarray]]:
        """`(take, blocks)`: this dictation's blocks from number `index` on, for a reader on
        another thread (transcribe-while-talking, `sayso.live`). `take` names the dictation, so a
        reader can tell when a new one has started.

        The lock is held only to copy a list of references: the callback appends a fresh array
        per block and never changes one after, so the reader joins them outside the lock and the
        audio thread never waits on it for longer than that copy."""
        with self._lock:
            return self._take, self._chunks[max(0, index):]

    def close(self) -> None:
        """Give the device back now. Best effort, and safe to call twice or on a never-opened one.

        Both steps must be attempted: a stream that already finished still has to be closed, or
        sounddevice's atexit handler finds it open and blocks the interpreter inside
        Pa_Terminate.

        Also ends any other stream the recorder started and nobody took charge of, so whatever
        a race did, no stream the recorder ever started is still running after this. A stream that
        is still opening, or that a stop() is still closing, on a thread of its own is waited for:
        were the program to end first, that same handler would run beside the thread, and the
        process would abort. When one needs longer than the wait (a slow headset, a stuck device),
        or is another recorder's, the handler is taken out instead: macOS takes the device back
        with the process."""
        self._finish(self._detach())
        with self._lock:
            leftover, self._live = list(self._live), set()
        for stream in leftover:
            self._finish(stream)
        deadline = time.monotonic() + RELEASE_JOIN_SECONDS
        busy = [t for t in (self._opener, *self._releasers, *self._abandoned)
                if t is not None and t.is_alive()]
        for thread in busy:
            thread.join(max(0.0, deadline - time.monotonic()))
        if any(t.is_alive() for t in busy) or _ending:
            drop_exit_handler()

    def _detach(self):
        """Give up ownership of the stream under the lock, and hand it to the caller to end."""
        with self._lock:
            stream, self._stream = self._stream, None
            self._live.discard(stream)  # the caller closes it now
            self._token = None  # from here on, blocks from that stream are strangers
            self._armed = False
            self._started_at = None
        return stream

    @staticmethod
    def _finish(stream) -> None:
        """End a stream we no longer own. Never under the lock, and never from the callback. Every
        recording ends here, so this is where `stuck` can see one that hangs."""
        if stream is None:
            return
        ending, this = _ending, object()
        ending[this] = _now()
        try:
            for step in (stream.stop, stream.close):
                try:
                    step()
                except Exception:  # noqa: BLE001 - the stream may already have finished
                    pass
        finally:
            del ending[this]

    def wait_ready(self, timeout: float) -> bool:
        """True once a block has arrived since the last start(); False on timeout."""
        return self.first_frame_seen.wait(timeout)
