"""Doubles for transcribe-while-talking: a made-up dictation, a voice detector that runs the real
post-processing on a fake model, and a transcriber whose decode is a deterministic function of the
audio, with controllable latency. No model, no microphone, no network."""
from __future__ import annotations

import hashlib
import threading
import time

import numpy as np
from faster_whisper.vad import SileroVADModel

from sayso.stt import chunking
from sayso.stt.chunking import VAD_CONTEXT
from sayso.stt.whisper_local import DecodeAborted, WhisperLocalTranscriber
from sayso.stt.whispercpp import Seg

SR = 16000
PROMPT = "हाँ, तो आज का plan यह है: पहले meeting. Okay, done."
SPEECH_AMP = 0.2
QUIET_AMP = 0.001
# Louder speech, which `PieceTranscriber` takes for English (`english_first`): a piece at least
# ENGLISH_RMS loud is English, whatever its `hindi_share`. Speech at SPEECH_AMP never is.
ENGLISH_AMP = 0.35
ENGLISH_RMS = 0.27
GATE_S = 10.0    # no test holds a decode this long on purpose

LATIN = ("please", "send", "the", "report", "today", "meeting", "client", "numbers", "kal",
         "tak", "bhej", "dena", "Meera", "Kavya", "Labs", "review")
DEVANAGARI = ("कृपया", "आज", "रिपोर्ट", "भेज", "दीजिए", "हमें", "आंकड़े", "जांचने", "हैं",
              "ज़रूर", "बढ़िया", "ठीक")


def dictation(seed: int, seconds: float = 45.0) -> np.ndarray:
    """Bursts of noise loud enough for the fake voice detector, with pauses between them from a
    breath to a few seconds: a made-up long dictation."""
    rng = np.random.default_rng(seed)
    parts, total = [], 0
    target = int(seconds * SR)
    while total < target:
        speech = int(rng.uniform(0.4, 9.0) * SR)
        pause = int(rng.choice([rng.uniform(0.1, 0.6), rng.uniform(0.7, 1.4), rng.uniform(1.5, 3.0)])
                    * SR)
        parts.append(rng.normal(0, SPEECH_AMP, speech).astype(np.float32))
        parts.append(rng.normal(0, QUIET_AMP, pause).astype(np.float32))
        total += speech + pause
    return np.concatenate(parts)[:target]


def english_first(seed: int, english_s: float = 20.0, hindi_s: float = 8.0,
                  switch_s: float = 2.5) -> np.ndarray:
    """A made-up clip that starts in English, as `scripts/live_parity.py --english-first` makes
    them: `english_s` seconds of louder speech (English to `PieceTranscriber`), a `switch_s`
    pause, then `hindi_s` seconds at the usual loudness. The pauses within a part stay under the
    1.5 s merge gap, so each part is one chunk. The Hindi part's 8 s by default outlast the
    margin of a fast playback in the tests (0.2 s at 30 times real time: 6 s of audio), so the
    English chunk counts as reusable there."""
    rng = np.random.default_rng(seed)

    def part(seconds: float, amp: float) -> list[np.ndarray]:
        out, n, target = [], 0, int(seconds * SR)
        while n < target:
            speech = min(int(rng.uniform(2.0, 6.0) * SR), target - n)
            out.append(rng.normal(0, amp, speech).astype(np.float32))
            n += speech
            if n < target:
                pause = min(int(rng.uniform(0.2, 0.6) * SR), target - n)
                out.append(rng.normal(0, QUIET_AMP, pause).astype(np.float32))
                n += pause
        return out

    switch = rng.normal(0, QUIET_AMP, int(switch_s * SR)).astype(np.float32)
    return np.concatenate([*part(english_s, ENGLISH_AMP), switch, *part(hindi_s, SPEECH_AMP)])


class EnergySession:
    """Stands in for the silero model's ONNX session: one probability per row (64 samples of
    context, then the 512-sample window), from the window's loudness alone, and the model state
    passed through. `jitter` flips some answers, seeded by how many rows came in one call, so a
    whole pass at key-up and the background's run over new windows disagree now and then: a
    voice detector that changes its mind, to force boundaries that move."""

    def __init__(self, jitter: float = 0.0) -> None:
        self.jitter = jitter

    def run(self, _outputs, feeds):
        rows = feeds["input"]
        windows = rows[:, VAD_CONTEXT:]
        rms = np.sqrt((windows.astype(np.float64) ** 2).mean(axis=1))
        probs = np.where(rms > 0.02, 0.95, 0.05)
        if self.jitter:
            rng = np.random.default_rng(len(rows))
            flip = rng.random(len(probs)) < self.jitter
            probs = np.where(flip, 1.0 - probs, probs)
        return probs.astype(np.float32), feeds["h"], feeds["c"]


class EnergyVad:
    """Stands in for the silero model inside faster-whisper's own `get_speech_timestamps`, so
    the real thresholds, padding and splitting run, and faster-whisper's own batching
    (`SileroVADModel.__call__`) feeds the session, as `chunking.SpeechTracker` does."""

    __call__ = SileroVADModel.__call__

    def __init__(self, jitter: float = 0.0) -> None:
        self.session = EnergySession(jitter)


def install_vad(monkeypatch, jitter: float = 0.0) -> EnergyVad:
    """The fake voice detector, loaded and warm, as after the start-up warm-up."""
    vad = EnergyVad(jitter)
    monkeypatch.setattr("faster_whisper.vad.get_vad_model", lambda: vad)
    warm = threading.Event()
    warm.set()
    monkeypatch.setattr(chunking, "_VAD_WARM", warm)
    return vad


def _seed(audio: np.ndarray) -> int:
    data = np.ascontiguousarray(audio, dtype=np.float32)
    return int.from_bytes(hashlib.blake2b(data.data, digest_size=8).digest(), "little")


def fake_segments(audio: np.ndarray, language: str | None, prompt: str | None,
                  odd: bool = True) -> list[Seg]:
    """Made-up segments that are a pure function of the audio. With `odd`, some pieces come out
    the way whisper fails: the prompt handed back, a doubled block, a stock phrase at the edge,
    a word in a third script."""
    rng = np.random.default_rng(_seed(audio))
    seconds = len(audio) / SR
    vocab = DEVANAGARI if language == "hi" else LATIN if language == "en" else LATIN + DEVANAGARI
    n = max(1, int(rng.integers(1, 4)))
    texts = [" ".join(rng.choice(vocab, size=int(rng.integers(2, 9)))) for _ in range(n)]
    if odd:
        kind = int(rng.integers(0, 12))
        if kind == 0 and prompt:
            texts = [prompt]
        elif kind == 1:
            texts = [texts[0] + " " + texts[0]]
        elif kind == 2:
            texts = texts + ["Thank you."]
        elif kind == 3:
            texts = texts + ["привет"]
        elif kind == 4:
            texts = []
    step = seconds / max(1, len(texts))
    return [Seg(t, round(i * step, 2), round((i + 1) * step, 2),
                float(-rng.uniform(0.1, 0.9)), None) for i, t in enumerate(texts)]


class FakeModel:
    gpu = True


class PieceTranscriber(WhisperLocalTranscriber):
    """The real `WhisperLocalTranscriber` (chunking, guards, language vote) over a fake model.
    `gate` (an Event) holds every decode until it is set; `delay` adds seconds to each; `busy_s`
    spins pure Python for that long inside each decode, holding the GIL in turns as a decode that
    never releases it would. A decode given `abort` (only the background thread gives one) stops
    as whisper.cpp's does: it asks while it waits on `gate` or `delay`, then once for each of
    `STEPS` steps (whisper.cpp asks after the encoder pass and after each decoder step), and ends
    with DecodeAborted once told to; with `abortable=False` it cannot stop part way, as
    faster-whisper's cannot. `background_gate_only` holds only those background decodes at the
    gate. `detections` counts language detections, `aborted` the decodes cut short."""
    STEPS = 4
    name = "fake-chunked"

    def __init__(self, *, chunk_language: str = "auto", prompt: str = PROMPT, odd: bool = True,
                 gate: threading.Event | None = None, delay: float = 0.0,
                 busy_s: float = 0.0, hindi_share: float = 0.85, abortable: bool = True,
                 background_gate_only: bool = False) -> None:
        super().__init__("fake", "int8", prompt, 1, model_factory=lambda *a: FakeModel(),
                         device="cuda", chunk_language=chunk_language)
        self._get_model()   # loaded, as after warm-up
        self.odd = odd
        self.hindi_share = hindi_share
        self.gate, self.delay, self.busy_s = gate, delay, busy_s
        self.abortable, self.background_gate_only = abortable, background_gate_only
        self.decodes: list[int] = []
        self.detections = 0
        self.aborted = 0
        self.entered = threading.Event()
        self._model_lock_ = threading.Lock()   # one decode at a time, like whisper.cpp's

    def _wait(self, abort, gate) -> None:
        """The gate and the delay, asking `abort` every millisecond or so when there is one. A gate
        that stays shut for GATE_S ends the decode with an error, so a call that waits for it by
        mistake ends in a failed test, not in a suite that hangs."""
        began = time.perf_counter()
        end = began + self.delay
        while True:
            if abort is not None and abort():
                self.aborted += 1
                raise DecodeAborted()
            gate_open = gate is None or gate.is_set()
            if gate_open and time.perf_counter() >= end:
                return
            if not gate_open and time.perf_counter() - began >= GATE_S:
                raise TimeoutError(f"the gate of this decode stayed shut for {GATE_S:g} s")
            if abort is None and not gate_open:
                gate.wait(GATE_S)
            else:
                time.sleep(0.001)

    def _decode(self, audio16, *, language, prompt, vad_filter, chunk=False, abort=None):
        background = abort is not None
        with self._model_lock_:
            self.entered.set()
            self._wait(abort if self.abortable else None,
                       self.gate if background or not self.background_gate_only else None)
            if self.busy_s:
                end = time.perf_counter() + self.busy_s
                while time.perf_counter() < end:
                    pass
            if background and self.abortable:
                for _ in range(self.STEPS):
                    if abort():
                        self.aborted += 1
                        raise DecodeAborted()
            self.decodes.append(len(audio16))
            return fake_segments(audio16, language, prompt, self.odd), language or "hi"

    def _language_probs(self, audio16, vad_filter=False):
        # Mostly Hindi, as Hinglish pieces mostly are, with an English piece now and then; the
        # louder speech of `english_first` is English whatever the share.
        self.detections += 1
        if len(audio16) and np.sqrt(np.mean(np.square(audio16, dtype=np.float64))) >= ENGLISH_RMS:
            return {"hi": 0.1, "en": 0.9}
        p = (_seed(audio16) % 1000) / 1000.0
        return {"hi": 0.9, "en": 0.1} if p < self.hindi_share else {"hi": 0.1, "en": 0.9}


class GrowingRecording:
    """What `Recorder.blocks_since` returns, for a recording the test grows by hand."""

    def __init__(self, take: int = 1) -> None:
        self.take = take
        self.blocks: list[np.ndarray] = []
        self.lock = threading.Lock()

    def add(self, block: np.ndarray) -> None:
        with self.lock:
            self.blocks.append(block)

    def blocks_since(self, index: int):
        with self.lock:
            return self.take, self.blocks[index:]
