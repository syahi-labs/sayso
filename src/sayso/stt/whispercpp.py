"""whisper.cpp through pywhispercpp: the same dictation pipeline, decoded on the Mac GPU (Metal).

`WhisperCppTranscriber` subclasses `WhisperLocalTranscriber` and replaces only the model calls
(`_decode`, `_language_probs`, `probe`). Chunking, the prompt, the per-chunk language vote, the
English retry and every text guard in `guards.py` are the parent's own code, so a fix to a guard
reaches both backends and the two cannot drift apart.

What whisper.cpp does not give us, and what stands in:

- Segment `no_speech_prob`: the binding does not expose it. whisper.cpp still applies its own
  no-speech rule inside the decode (a segment is dropped when no_speech_prob is over
  `no_speech_thold` AND its avg_logprob is under `logprob_thold`). The stock-phrase guards lose
  their second signal and keep the independent audio test (voiced-frame RMS), which is the one that
  caught the clips whisper's own no_speech_prob missed. `Transcript.no_speech_prob` is None.
- `avg_logprob`: the binding gives the geometric mean of a segment's token probabilities (the
  special and timestamp tokens included). Its natural log is the same quantity faster-whisper
  reports, up to which tokens are counted. The remote-fallback gate (`fallback_min_avg_logprob`)
  was calibrated on faster-whisper; scripts/parity_whisper.py prints both backends' means so the
  floor can be checked before the two are mixed.
- `compression_ratio_threshold`: whisper.cpp has no such option (its `entropy_thold` is a floor on
  token entropy, a different test). The zlib ratio of each decode's text is checked here against
  faster-whisper's thresholds (2.4, and 2.2 for a chunk), and a decode over it is re-run once at
  temperature 0.4 and the less repetitive result is kept.
- `vad_filter`: whisper.cpp's own VAD needs a second model download. The silero VAD that ships
  inside faster-whisper (already a dependency, and what chunking uses) crops the clip to its speech
  spans before the decode, and segment times are mapped back onto the original timeline. A clip
  with no speech is never decoded.
- Language detection comes from `Model.auto_detect_language` (all language probabilities), which
  feeds the same hi-or-en vote and English-retry rule as faster-whisper's `detect_language`.
- whisper.cpp returns nothing for audio under 1 s ("input is too short"), so shorter audio is
  padded with silence to MIN_DECODE_S before it is decoded.
- whisper.cpp writes "[BLANK_AUDIO]" and "(music)" style annotations; a segment that is only such an
  annotation is dropped (`is_annotation`).

The chunking and English-retry rules were measured on CUDA (see chunking.py and whisper_local.py).
They are applied here when Metal initialised, as the nearest GPU case; this is not measured on
Metal, and `scripts/parity_whisper.py` is the way to check it. On CPU they stay off, as on CPU
faster-whisper.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .base import WHISPER_SR
from .chunking import CHUNK_COMPRESSION_RATIO_THRESHOLD, CHUNK_NO_SPEECH_THRESHOLD
from .guards import compression_ratio
from .models import DEFAULT_MODEL, ProgressCallback, ensure_model, models_dir
from .whisper_local import PROBE_MAX_NEW_TOKENS, WhisperLocalTranscriber

BACKEND_NAME = "whispercpp"
# whisper.cpp refuses anything under 1.0 s; this leaves a little over for the mel rounding.
MIN_DECODE_S = 1.1
# faster-whisper's own default for a whole-clip decode (the chunk value is chunking.py's).
COMPRESSION_RATIO_THRESHOLD = 2.4
# The temperature of the one repetition re-decode (faster-whisper's ladder step after 0.2).
REPEAT_RETRY_TEMPERATURE = 0.4
# whisper.cpp's own fallback ladder, as faster-whisper's: 0.0, 0.2, ... 1.0.
TEMPERATURE_INC = 0.2
# Where the last real load left its facts (Metal or not), for `sayso doctor`.
LOAD_STATUS_FILE = "whispercpp-last-load.json"

# Evidence in whisper.cpp's start-up log. "use gpu = 0" is the explicit off switch; a Metal device
# line or a Metal backend name is the on switch.
_GPU_OFF = re.compile(r"use gpu\s*=\s*0|no GPU found|failed to initialize (?:the )?metal", re.I)
_GPU_ON = re.compile(r"\bMTL\d*\b|ggml_metal_[a-z_]*init|using metal|found device", re.I)

_DEVICE_LINE = re.compile(r"\bgpu\b|metal|\bMTL\d*\b|backend", re.I)

_ANNOTATION = re.compile(r"^[\[(*]\s*([^\])*]{1,40}?)\s*[\])*]$")
# The words whisper.cpp puts in such a note. A bracketed phrase with any other word is speech.
_ANNOTATION_WORDS = frozenset({
    "blank", "audio", "music", "silence", "silent", "applause", "laughter", "laughs", "laughing",
    "noise", "inaudible", "sound", "sounds", "singing", "speaking", "foreign", "language",
    "background", "clapping", "sigh", "sighs", "cough", "coughs", "typing", "beep", "pause"})


@dataclass(frozen=True)
class Seg:
    """One segment in the shape the guards read (the faster-whisper Segment fields they use)."""
    text: str
    start: float
    end: float
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


def parse_gpu(log: str) -> bool | None:
    """True when whisper.cpp's start-up log shows a GPU backend in use, False when it says it
    is off or fell back, None when the log says neither."""
    if _GPU_OFF.search(log):
        return False
    if _GPU_ON.search(log):
        return True
    return None


def is_annotation(text: str) -> bool:
    """A whole segment that is a bracketed note made of those words: "[BLANK_AUDIO]",
    "(music)", "*laughs*". "(see attached)" is a sentence and is kept."""
    found = _ANNOTATION.match(text.strip())
    if not found:
        return False
    words = found.group(1).lower().replace("_", " ").split()
    return bool(words) and all(w in _ANNOTATION_WORDS for w in words)


def _logprob(probability) -> float | None:
    """ln of a segment's geometric-mean token probability, or None when it was not computed."""
    try:
        p = float(probability)
    except (TypeError, ValueError):
        return None
    if math.isnan(p):
        return None
    return math.log(max(p, 1e-9))


def speech_spans(audio16: np.ndarray) -> list[dict]:
    """Speech spans of `audio16` as `{"start", "end"}` sample indices, from the VAD that ships
    inside faster-whisper with its own whole-clip defaults (what `vad_filter=True` uses there)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    return get_speech_timestamps(audio16, VadOptions(), sampling_rate=WHISPER_SR)


def _crop_to_speech(audio16: np.ndarray, spans: list[dict]):
    """The speech spans joined, and a function from a time on the joined audio to a time on the
    original clip."""
    from faster_whisper.vad import SpeechTimestampsMap

    joined = np.concatenate([audio16[int(c["start"]):int(c["end"])] for c in spans])
    mapper = SpeechTimestampsMap(spans, WHISPER_SR)
    return joined, lambda t, is_end=False: float(mapper.get_original_time(t, is_end=is_end))


class PyWhisperCppEngine:
    """pywhispercpp's `Model` behind the two calls the transcriber needs. Loading it is the only
    place in Sayso that touches whisper.cpp, and it is only ever reached from the lazy model
    factory, never from import."""

    def __init__(self, path: Path, *, beam_size: int, use_gpu: bool, n_threads: int = 0) -> None:
        from pywhispercpp.model import Model

        fd, log_path = tempfile.mkstemp(prefix="sayso-ggml-", suffix=".log")
        os.close(fd)
        kwargs: dict = dict(context_params={"use_gpu": bool(use_gpu)}, print_progress=False,
                            redirect_whispercpp_logs_to=log_path)
        if n_threads > 0:
            kwargs["n_threads"] = n_threads
        if beam_size > 1:
            kwargs.update(params_sampling_strategy=1,
                          beam_search={"beam_size": int(beam_size), "patience": -1.0})
        try:
            self.model = Model(str(path), **kwargs)
            log = Path(log_path).read_text(encoding="utf-8", errors="replace")
        finally:
            try:
                os.unlink(log_path)
            except OSError:
                pass
        self.gpu: bool | None = parse_gpu(log) if use_gpu else False
        # The few lines about devices and backends, for a speed report. Never a path or a text.
        self.log_lines = [ln.strip() for ln in log.splitlines()
                          if _DEVICE_LINE.search(ln) and "loading model from" not in ln][:12]

    def transcribe(self, audio: np.ndarray, **params):
        """pywhispercpp Segments (`t0`/`t1` in 10 ms, `text`, `probability`)."""
        return self.model.transcribe(np.ascontiguousarray(audio, dtype=np.float32),
                                     extract_probability=True, **params)

    def language_probs(self, audio: np.ndarray) -> dict[str, float]:
        _, probs = self.model.auto_detect_language(np.ascontiguousarray(audio, dtype=np.float32))
        return {str(k): float(v) for k, v in probs.items()}


def pywhispercpp_version() -> str:
    try:
        from importlib.metadata import version

        return version("pywhispercpp")
    except Exception:  # noqa: BLE001 - a version label is never worth a failure
        return ""


def load_status_path(directory: Path) -> Path:
    return directory / LOAD_STATUS_FILE


def write_load_status(directory: Path, model: str, gpu: bool | None) -> None:
    """Remember what the last real load found. Best effort: a read-only folder must not stop
    dictation. Holds no audio and no text."""
    version = pywhispercpp_version()
    try:
        load_status_path(directory).write_text(
            json.dumps({"model": model, "gpu": gpu, "pywhispercpp": version}), encoding="utf-8")
    except OSError:
        pass


def read_load_status(directory: Path) -> dict | None:
    try:
        data = json.loads(load_status_path(directory).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def make_engine_factory(*, directory: Path | None = None, use_gpu: bool = True, n_threads: int = 0,
                        progress: ProgressCallback | None = None) -> Callable:
    """The default model factory: fetch the ggml model if it is missing (checked against its
    SHA256), then load it. Same call shape as the faster-whisper factory."""
    def factory(model_name: str, compute_type: str, device: str = "cpu", *, beam_size: int = 5):
        folder = directory if directory is not None else models_dir()
        path = ensure_model(model_name, folder, progress)
        engine = PyWhisperCppEngine(path, beam_size=beam_size, use_gpu=use_gpu, n_threads=n_threads)
        write_load_status(folder, model_name, engine.gpu)
        return engine
    return factory


class WhisperCppTranscriber(WhisperLocalTranscriber):
    name = BACKEND_NAME

    def __init__(self, model_name: str, initial_prompt: str, beam_size: int, *,
                 model_factory: Callable | None = None, chunk_language: str = "auto",
                 models_directory: Path | None = None, use_gpu: bool = True, n_threads: int = 0,
                 progress: ProgressCallback | None = None, fallback_ladder: bool = True) -> None:
        # `device` is what was asked for; whether Metal really initialised is `gpu`.
        self.use_gpu = use_gpu
        self.fallback_ladder = fallback_ladder
        self._run_lock = threading.Lock()  # one whisper.cpp context: one decode at a time
        if model_factory is None:
            default = make_engine_factory(directory=models_directory, use_gpu=use_gpu,
                                          n_threads=n_threads, progress=progress)
            model_factory = lambda name, ct, dev: default(name, ct, dev, beam_size=beam_size)  # noqa: E731
        super().__init__(model_name, "ggml", initial_prompt, beam_size, model_factory=model_factory,
                         device="metal" if use_gpu else "cpu", chunk_language=chunk_language)

    # ---- what is running on ----------------------------------------------------------------

    @property
    def gpu(self) -> bool | None:
        """True when whisper.cpp initialised a GPU backend, False when it is on the CPU, None
        until the model is loaded (or when its log said neither)."""
        return getattr(self._model, "gpu", None) if self._model is not None else None

    def gpu_note(self) -> str:
        """One line for the start-up banner, empty when all is as asked."""
        if self.gpu is True or not self.use_gpu:
            return ""
        if self.gpu is False:
            return "whisper.cpp is on the CPU: Metal did not initialise, so dictation will be slow"
        return "whisper.cpp did not say whether Metal is in use"

    def _rule_device(self) -> str:
        # chunking.should_chunk and the English retry only recognise "cuda". Metal counts as the
        # same kind of device here; an unconfirmed or CPU-only run keeps both rules off.
        return "cuda" if getattr(self._get_model(), "gpu", None) else "cpu"

    # ---- the model calls -------------------------------------------------------------------

    def _params(self, language: str | None, prompt: str | None, *, chunk: bool,
                temperature: float = 0.0) -> dict:
        # Every call sends the full set: pywhispercpp keeps whatever the last call set, so a
        # chunk's tighter threshold must not leak into the next dictation.
        return dict(
            language=language or "",
            initial_prompt=prompt or "",
            no_context=True,                 # condition_on_previous_text=False
            temperature=temperature,
            temperature_inc=TEMPERATURE_INC if self.fallback_ladder else 0.0,
            entropy_thold=2.4,
            logprob_thold=-1.0,
            no_speech_thold=CHUNK_NO_SPEECH_THRESHOLD if chunk else 0.6,
            suppress_blank=True,
            suppress_nst=True,               # faster-whisper's suppress_tokens=[-1]
            single_segment=False,
            no_timestamps=False,
            translate=False,
            max_tokens=0,
            print_progress=False,
            print_realtime=False,
            print_timestamps=False,
            print_special=False,
        )

    @staticmethod
    def _pad(audio: np.ndarray) -> np.ndarray:
        need = int(MIN_DECODE_S * WHISPER_SR)
        if len(audio) >= need:
            return audio
        return np.concatenate([audio, np.zeros(need - len(audio), dtype=np.float32)])

    def _run(self, engine, audio: np.ndarray, params: dict):
        with self._run_lock:
            return engine.transcribe(self._pad(audio), **params)

    @staticmethod
    def _segments(raw, restore: Callable | None) -> list[Seg]:
        out: list[Seg] = []
        for r in raw:
            text = str(getattr(r, "text", "")).strip()
            if not text or is_annotation(text):
                continue
            start, end = float(r.t0) / 100.0, float(r.t1) / 100.0
            if restore is not None:
                start, end = restore(start), restore(end, True)
            out.append(Seg(text, start, end, _logprob(getattr(r, "probability", None)), None))
        return out

    def _decode(self, audio16: np.ndarray, *, language: str | None, prompt: str | None,
                vad_filter: bool, chunk: bool = False):
        engine = self._get_model()
        audio, restore = audio16, None
        if vad_filter:
            spans = speech_spans(audio16)
            if not spans:
                return [], language
            audio, restore = _crop_to_speech(audio16, spans)
        if language is None:
            # The parent passes None for "let the model pick" and reads the answer back, so the
            # pick is made here, on the same cropped audio, and then fixed for the decode.
            probs = self._language_probs_of(engine, audio)
            language = max(probs, key=probs.get) if probs else None
        limit = CHUNK_COMPRESSION_RATIO_THRESHOLD if chunk else COMPRESSION_RATIO_THRESHOLD
        segs = self._segments(self._run(engine, audio, self._params(language, prompt, chunk=chunk)),
                              restore)
        if self.fallback_ladder and compression_ratio(" ".join(s.text for s in segs)) > limit:
            again = self._segments(self._run(engine, audio, self._params(
                language, prompt, chunk=chunk, temperature=REPEAT_RETRY_TEMPERATURE)), restore)
            if again and (compression_ratio(" ".join(s.text for s in again))
                          < compression_ratio(" ".join(s.text for s in segs))):
                segs = again
        return segs, language

    def _language_probs_of(self, engine, audio: np.ndarray) -> dict:
        with self._run_lock:
            return dict(engine.language_probs(self._pad(audio)))

    def _language_probs(self, audio16: np.ndarray, vad_filter: bool = False) -> dict:
        audio = audio16
        if vad_filter:
            spans = speech_spans(audio16)
            if spans:
                audio, _ = _crop_to_speech(audio16, spans)
        return self._language_probs_of(self._get_model(), audio)

    def probe(self) -> None:
        """Half a second of noise, a few decoder tokens, no fallback ladder: proves the encoder
        and decoder ran on the device (the first call also builds the Metal kernels)."""
        noise = np.random.default_rng(0).normal(0, 0.01, WHISPER_SR // 2).astype(np.float32)
        params = self._params("hi", None, chunk=False)
        params.update(temperature_inc=0.0, max_tokens=PROBE_MAX_NEW_TOKENS, single_segment=True,
                      no_timestamps=True)
        self._run(self._get_model(), noise, params)


def say_progress(stream=None) -> ProgressCallback:
    """A progress callback that prints one line per 10 percent, for a terminal run."""
    state = {"last": -1}
    out = stream if stream is not None else sys.stderr

    def report(p) -> None:
        if p.phase == "done":
            print(f"{p.model}: ready", file=out, flush=True)
            return
        step = int(p.fraction * 10)
        if step != state["last"]:
            state["last"] = step
            label = "downloading" if p.phase == "download" else "checking"
            print(f"{p.model}: {label} {step * 10}%", file=out, flush=True)
    return report


__all__ = ["WhisperCppTranscriber", "DEFAULT_MODEL", "say_progress"]
