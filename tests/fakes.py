"""The doubles the session and hotkey tests share. No hardware, no threads of their own.

They live here rather than in one of the test modules because two modules need them and an
`import test_session` would be relying on how pytest happens to lay out sys.path. `pythonpath`
in pyproject puts this directory on the path explicitly.
"""
import dataclasses

import numpy as np
import pytest

from sayso import access
from sayso.config import Config
from sayso.original import utf16_len
from sayso.refine.base import RefineResult
from sayso.session import Session
from sayso.stt.base import Transcript


class FakeRecorder:
    def __init__(self, audio, start_exc=None, ready=True):
        self.audio, self.started, self.stopped = audio, 0, 0
        self.prepared = self.closed = 0
        self.start_exc = start_exc
        self.ready = ready            # does a block land after arming?
        self.ready_waits = []
        self.stale_marks = 0
        self.abort_ifs = []

    def mark_stale(self):
        self.stale_marks += 1

    def prepare(self):
        self.prepared += 1

    def start(self, abort_if=None):
        self.abort_ifs.append(abort_if)
        if self.start_exc:
            raise self.start_exc
        self.started += 1

    def wait_ready(self, timeout):
        self.ready_waits.append(timeout)
        return self.ready

    def stop(self):
        self.stopped += 1
        return self.audio

    def close(self):
        self.closed += 1


class FakeTranscriber:
    name = "fake-stt"

    def __init__(self, text="um hello there", last_reason="", avg_logprob=None, no_speech_prob=None):
        self.text, self.calls = text, []
        self.last_reason = last_reason
        self.avg_logprob, self.no_speech_prob = avg_logprob, no_speech_prob

    def transcribe(self, audio, sr, language, initial_prompt=None, vad_filter=None):
        self.calls.append(language)
        return Transcript(self.text, "hi", len(audio) / sr, self.name,
                          avg_logprob=self.avg_logprob, no_speech_prob=self.no_speech_prob)

    def probe(self):
        self.calls.append("probe")

    def warmup(self):
        return 0.0


class FakeRefiner:
    name = "fake-ref"

    def __init__(self, out="Hello there.", fallback=False, reason="boom"):
        self.out, self.fallback, self.reason, self.modes = out, fallback, reason, []
        self.last_warmup_error = ""

    def refine(self, text, mode):
        self.modes.append(mode)
        return RefineResult(self.out if not self.fallback else text, self.fallback,
                            self.reason if self.fallback else "", self.name)

    def warmup(self, timeout_s=None):
        return 0.0


class FakeTrust:
    """The two questions about the permission to paste and to hear the shortcut, as macOS 27.3
    answers them for `state` (access.FULL, LIMITED or MISSING). It stands in for
    ApplicationServices, of which it has nothing else. `asked` is every question that came."""

    def __init__(self, state):
        self.state, self.asked = state, []

    def AXIsProcessTrusted(self):
        self.asked.append("trusted")
        return self.state != access.MISSING

    def AXIsProcessTrustedWithOptions(self, options):
        self.asked.append(options)
        if options != access._for_every_app():
            # One of the other options shows the person a question. pytest.fail and not an assert:
            # `status` takes an Exception for a question that failed.
            pytest.fail(f"asked macOS with other options: {options}")
        return self.state == access.FULL


class FakeInjector:
    """Sends no key. As the real injector, it asks `send_if` (Use Original's last look at the
    field) right before Command-V; when that says no, the text stays on the clipboard (`kept`),
    nothing is pasted and the answer is "copied_no_field". `ends_at`: where each paste ends in
    the field, as Accessibility counts; it then gives `paste_start`, where the selection began
    right before the paste, as the real focus question does. None: it cannot tell."""

    def __init__(self, ends_at=None):
        self.texts = []
        self.copied = []   # Use Original's fallback: on the clipboard, no Command-V
        self.kept = []     # on the clipboard because send_if said no: no Command-V
        self.ends_at, self.paste_start = ends_at, None

    def inject(self, text, *, send_if=None):
        self.paste_start = None
        if send_if is not None and send_if() is not True:
            self.kept.append(text)
            return "copied_no_field"
        self.texts.append(text)
        if send_if is None and self.ends_at is not None:
            self.paste_start = self.ends_at - utf16_len(text)

    def copy(self, text):
        self.copied.append(text)
        return "copied_no_field"


class FakeLater:
    """Use Original's `later`: holds what it asks to run once a paste has settled (the look at
    the field) instead of starting a timer thread; `run()` runs it, as the timer would."""

    def __init__(self):
        self.pending = []

    def __call__(self, seconds, fn):
        self.pending.append((seconds, fn))
        return object()

    def run(self):
        due, self.pending = self.pending, []
        for _, fn in due:
            fn()


class FakeHistory:
    def __init__(self, save_exc=None):
        self.records = []
        self.saved = []
        self.save_exc = save_exc

    def append(self, r):
        self.records.append(r)

    def save_audio(self, audio, sample_rate):
        if self.save_exc is not None:
            raise self.save_exc
        self.saved.append((len(audio), sample_rate))
        return f"recordings/take-{len(self.saved)}.wav"


class FakeSounds:
    def __init__(self):
        self.events = []

    def busy(self):
        self.events.append("busy")

    def start(self):
        self.events.append("start")

    def stop(self):
        self.events.append("stop")

    def done(self):
        self.events.append("done")

    def error(self):
        self.events.append("error")

    def warn(self):
        self.events.append("warn")


def with_own_server(cfg):
    """The shipped default is refine.backend = basic; these tests drive a fake refiner through
    the path a refiner with a model takes, so they ask for the openai backend, and for the raw
    fallback (the Basic fallback has its own tests)."""
    return dataclasses.replace(cfg, refine=dataclasses.replace(cfg.refine, backend="openai",
                                                               fallback="raw"))


def build(audio_seconds=2.0, cfg=None, **kw):
    audio = np.zeros(int(16000 * audio_seconds), dtype=np.float32)
    parts = dict(recorder=FakeRecorder(audio), transcriber=FakeTranscriber(), refiner=FakeRefiner(),
                 injector=FakeInjector(), history=FakeHistory(), sounds=FakeSounds())
    parts.update(kw)
    s = Session(cfg or with_own_server(Config()), run_async=lambda fn: fn(), **parts)
    return s, parts


class StalledRecorder(FakeRecorder):
    """A mic that opened and never delivered a frame, handing back an empty array."""

    def __init__(self, elapsed_seconds=0.0, seconds_recorded=0):
        super().__init__(np.zeros((0,), dtype=np.float32))
        self.elapsed_seconds = elapsed_seconds
        self.seconds_recorded = seconds_recorded
