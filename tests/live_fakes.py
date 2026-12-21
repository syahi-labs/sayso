"""Doubles for transcribe-while-talking: a made-up dictation, a voice detector that runs the real
post-processing on a fake model, and a transcriber whose decode is a deterministic function of the
audio, with controllable latency. No model, no microphone, no network."""
from __future__ import annotations

import hashlib
import threading
import time

import numpy as np

from sayso.stt.whisper_local import WhisperLocalTranscriber
from sayso.stt.whispercpp import Seg

SR = 16000
PROMPT = "हाँ, तो आज का plan यह है: पहले meeting. Okay, done."
SPEECH_AMP = 0.2
QUIET_AMP = 0.001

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


class EnergyVad:
    """Stands in for the silero model inside faster-whisper's own `get_speech_timestamps`, so
    the real thresholds, padding and splitting run. Each 512-sample window's probability depends
    only on that window, as silero's depends only on the audio up to it. `jitter` makes it change
    its mind with the recording's length, to force boundaries that move."""

    def __init__(self, jitter: float = 0.0) -> None:
        self.jitter = jitter

    def __call__(self, padded: np.ndarray) -> np.ndarray:
        windows = padded.reshape(-1, 512)
        rms = np.sqrt((windows.astype(np.float64) ** 2).mean(axis=1))
        probs = np.where(rms > 0.02, 0.95, 0.05)
        if self.jitter:
            rng = np.random.default_rng(len(padded))
            flip = rng.random(len(probs)) < self.jitter
            probs = np.where(flip, 1.0 - probs, probs)
        return probs.astype(np.float32)


def install_vad(monkeypatch, jitter: float = 0.0) -> EnergyVad:
    vad = EnergyVad(jitter)
    monkeypatch.setattr("faster_whisper.vad.get_vad_model", lambda: vad)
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
    never releases it would."""
    name = "fake-chunked"

    def __init__(self, *, chunk_language: str = "auto", prompt: str = PROMPT, odd: bool = True,
                 gate: threading.Event | None = None, delay: float = 0.0,
                 busy_s: float = 0.0, hindi_share: float = 0.85) -> None:
        super().__init__("fake", "int8", prompt, 1, model_factory=lambda *a: FakeModel(),
                         device="cuda", chunk_language=chunk_language)
        self._get_model()   # loaded, as after warm-up
        self.odd = odd
        self.hindi_share = hindi_share
        self.gate, self.delay, self.busy_s = gate, delay, busy_s
        self.decodes: list[int] = []
        self.entered = threading.Event()
        self._model_lock_ = threading.Lock()   # one decode at a time, like whisper.cpp's

    def _decode(self, audio16, *, language, prompt, vad_filter, chunk=False):
        with self._model_lock_:
            self.entered.set()
            if self.gate is not None:
                self.gate.wait()
            if self.delay:
                time.sleep(self.delay)
            if self.busy_s:
                end = time.perf_counter() + self.busy_s
                while time.perf_counter() < end:
                    pass
            self.decodes.append(len(audio16))
            return fake_segments(audio16, language, prompt, self.odd), language or "hi"

    def _language_probs(self, audio16, vad_filter=False):
        # Mostly Hindi, as Hinglish pieces mostly are, with an English piece now and then.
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
