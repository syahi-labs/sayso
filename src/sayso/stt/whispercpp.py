"""whisper.cpp through pywhispercpp: the same dictation pipeline, decoded on the Mac GPU (Metal).

`WhisperCppTranscriber` subclasses `WhisperLocalTranscriber` and replaces only the model calls
(`_decode`, `_language_probs`, `_live_detect`, `probe`). Chunking, the prompt, the per-chunk
language vote, the English retry and every text guard in `guards.py` are the parent's own code,
so a fix to a guard reaches both backends and the two cannot drift apart.

What whisper.cpp does not give us, and what stands in:

- Segment `no_speech_prob`: the binding does not expose it. whisper.cpp still applies its own
  no-speech rule inside the decode (a segment is dropped when no_speech_prob is over
  `no_speech_thold` AND its avg_logprob is under `logprob_thold`). The stock-phrase guards lose
  their model-side signal and keep the independent audio test (voiced-frame RMS), which is the one
  that caught the clips whisper's own no_speech_prob missed. A second signal replaces it here:
  a stock phrase ("Thank you.") that the model itself was unsure of (segment probability under
  `STOCK_LOW_LOGPROB`) and that sits on audio the guards themselves call mostly silent
  (`guards.is_mostly_silent` on the segment's window, called directly so the two cannot drift)
  is given a proxy
  `no_speech_prob` at the guards' silence threshold (0.6), so the shared guards drop it. The
  proxy is set only on such a flagged segment, never measured, and is the only way
  `Transcript.no_speech_prob` is not None on this backend. KNOWN GAP: a stock phrase written
  over loud non-speech (a door slam, music, a cough fit) has plenty of voiced frames and is not
  flagged; the faster-whisper backend has the same gap when its no_speech_prob stays low. Pinned
  by `test_known_gap_stock_phrase_over_loud_non_speech_is_kept`.
  The whole-clip guard (a stock phrase as the entire transcript over mostly silent audio) follows
  the shared rule, `guards.keeps_dictated_phrase`: blanked, unless the phrase is one a person
  dictates on its own (`guards.DICTATED_PHRASES`; never a subtitle outro, a bare "you" or a
  "didn't catch that" line), the clip looks like one short utterance (at most 3 s, at least 5%
  voiced), the clip has voice (3 frames at rms 0.005 or more in some 150 ms window,
  `guards.has_voice`, so a lone click never counts) and the clip-wide mean logprob is at or over
  `STOCK_LOW_LOGPROB` (-1.1). The remaining gap: a confident phrase from
  `guards.DICTATED_PHRASES` over a clip of 3 s or less with a breath or a clack that lights 5% of
  it is kept, because real short speech looks the same.
  Pinned by the whole-clip tests in tests/test_whispercpp.py.
- `avg_logprob`: the natural log of the binding's per-segment probability, which averages ALL the
  tokens whisper.cpp decoded for the segment, special and timestamp tokens included. That is not
  faster-whisper's quantity (text tokens only), and it usually reads higher, so a number from one
  backend must not be compared with a floor calibrated on the other. It gates nothing today:
  `fallback_min_avg_logprob` (-1.0) applies only to the faster-whisper fallback of a remote
  backend, and `RemoteTranscriber` refuses a fallback that is not `logprob_calibrated`, so
  whisper.cpp cannot be wired in there without recalibrating first. `scripts/parity_whisper.py`
  prints the mean of each backend and their difference.
- `compression_ratio_threshold`: whisper.cpp has no such option. Its `entropy_thold` looks at the
  last 32 tokens only: in Hindi it sees a loop of two or three words and no longer one, in English
  one of up to nine words, and a list whose lines end alike as well. Sayso looks for a loop in the
  text itself: a phrase that follows itself letter for letter (`_looped`). Not by the zlib ratio,
  which takes natural Hindi and spoken lists for loops too. A decode with a loop in it is re-run
  once at temperature 0.4, and the result with the shorter loop is kept.
- `vad_filter`: whisper.cpp's own VAD needs a second model download. The silero VAD that ships
  inside faster-whisper (already a dependency, and what chunking uses) crops the clip to its speech
  spans before the decode, and segment times are mapped back onto the original timeline. A clip
  with no speech is never decoded.
- Language detection comes from `Model.auto_detect_language` (all language probabilities), which
  feeds the same hi-or-en vote and English-retry rule as faster-whisper's `detect_language`. It
  keeps Python's GIL through the mel step and an encoder pass, so transcribe-while-talking's
  background thread never calls it: it asks `whisper_full` for the top language instead
  (`PyWhisperCppEngine.top_language`), which lets the GIL go as a decode does. Where the top
  language is Hindi or English, the vote between the two picks the same. Transcribe Again asks
  that way first too (`_detect_hi_or_en`): the key can be pressed at any moment of its work.
- A reading that fills whisper.cpp's page of 220 tokens, as dense Hindi does, is not a
  repetition loop. The sound behind its last finished sentence is read again on a page of its own
  (`_run`, `MAX_READING_TOKENS`). When a loop did fill the page, the same sound is first read again
  at the next step of the temperature ladder, and the next (`_read`).
- whisper.cpp returns nothing for audio under 1 s ("input is too short"), so shorter audio is
  padded with silence to MIN_DECODE_S before it is decoded.
- whisper.cpp reports a failure only in the code `whisper_full` returns, and pywhispercpp drops
  that code: a decode that fails part way hands back the words decoded until then, as if it had
  ended. `PyWhisperCppEngine` keeps the code and raises `WhisperCppFailed` when it is not 0, so a
  failed decode is never taken for a whole one. A call that its abort callback told to stop
  also ends with a code that is not 0; that is no failure, and `_decode` ends it with
  `DecodeAborted` as before. One call keeps going after a failure: a repetition retry that
  fails at key-up keeps the first decode, with one line in the log (in the background it raises,
  and key-up decodes the piece again). A pywhispercpp that does not decode through the replaced
  method raises `WhisperCppUnchecked`, at the warm-up already.
- whisper.cpp writes "[BLANK_AUDIO]" and "(music)" style annotations; a segment that is only such an
  annotation is dropped (`is_annotation`).

The chunking and English-retry rules were measured on CUDA (see chunking.py and whisper_local.py),
the English retry with whisper.cpp on a CPU too. They are applied here when Metal initialised, as
the nearest GPU case; this is not measured on Metal, and `scripts/parity_whisper.py` is the way to
check it. On CPU they stay off, as on CPU faster-whisper.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
import tempfile
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from .base import WHISPER_SR, DecodeAborted
from .chunking import CHUNK_NO_SPEECH_THRESHOLD
from .guards import NO_SPEECH_PROB_SILENT, is_mostly_silent, is_stock_phrase
from .models import (DEFAULT_MODEL, ProgressCallback, bundled_model_path, ensure_model,
                     models_dir)
from .whisper_local import PROBE_MAX_NEW_TOKENS, WhisperLocalTranscriber

BACKEND_NAME = "whispercpp"
# whisper.cpp refuses anything under 1.0 s; this leaves a little over for the mel rounding.
MIN_DECODE_S = 1.1
# The temperature of the one repetition re-decode (faster-whisper's ladder step after 0.2).
REPEAT_RETRY_TEMPERATURE = 0.4
# whisper.cpp's own fallback ladder, as faster-whisper's: 0.0, 0.2, ... 1.0.
TEMPERATURE_INC = 0.2
# Where one reading of up to 30 s stops, in tokens. whisper.cpp itself stops at 220 (half of its
# 448 less 4) and, when its last time mark lies in the first 15 s or there is none, takes that for
# a repetition loop: it tries every step of the ladder, gives the text of the last one with its
# unfinished end and reads that end once more, so a sentence comes twice. Hindi needs 10 to 18
# tokens a second, and a full chunk gets there without any loop. Told to stop just before,
# whisper.cpp 1.8.5 makes the model set a time mark where the page ends and goes on from there.
# That mark is often too late, and the words up to it are lost. So Sayso drops the unfinished end
# and reads its sound again, from the end of the last finished sentence, as OpenAI's own reader
# and faster-whisper do (`WhisperCppTranscriber._run`). Real loops it has to find by itself then
# (`_made_up`).
MAX_READING_TOKENS = 218
# How many of a page's time marks the count in `PyWhisperCppEngine.transcribe` may miss.
UNCOUNTED_MARKS = 4
# Readings for each 30 s of sound before whisper.cpp goes on by its own rule. The densest speech
# needs seven.
MAX_READINGS = 8
# And pages for each 30 s that stay a loop, or words the model is unsure of, at every step of the
# ladder: each further one would climb it again.
MAX_STUCK_PAGES = 2
# A loop of the model: a phrase of up to 300 letters that follows itself, letter for letter, three
# times or more, over at least so many letters ("yes, yes, yes" is speech). Of 1,666 readings of
# public recordings and spoken lists 21 hold one, with a phrase of at most 32 letters. A limit on
# the zlib ratio, whisper's own signal, finds loops as well, but it takes a spoken list for one
# when its lines end alike ("the kitchen is done, the roof is done, ..."). The list was then read
# again, and the text with more variety won.
LOOP_LETTERS = 60
_LOOP = re.compile(r"(.{1,300}?)\1{2,}", re.S)
# The end of a page cuts a loop off anywhere in a round, so two rounds and 15 letters of the third
# are enough there. Read from the end, that is those 15 letters, the rest of the round, both once
# more, and the 15 letters again.
_CUT_LOOP = re.compile(r"(.{15})(.{0,285}?)\1\2\1", re.S)
# A later piece of sound of at most this length is read without the prompt. whisper.cpp does the
# same at the end of a sound, because a prompt there makes the model repeat or invent words. A
# dictation that is itself so short keeps its prompt.
SHORT_REST_S = 5
# Under this mean log probability a reading counts as unsure (whisper.cpp's `logprob_thold`).
LOGPROB_THRESHOLD = -1.0
# No speech fills a page in a sound shorter than this.
MIN_CUT_S = 4.0
# Where the last real load left its facts (Metal or not), for `sayso doctor`.
LOAD_STATUS_FILE = "whispercpp-last-load.json"

# Evidence in whisper.cpp's start-up log. Off wins: "use gpu = 0" is the explicit switch, and a
# Metal init that says failed or error, or no GPU found, is a fallback to the CPU. On needs a
# success line that only a working device prints: its name, or the backend that was picked. A line
# that merely mentions Metal ("ggml_metal_init: allocating", which precedes a failure) is not one.
_GPU_OFF = re.compile(
    r"use gpu\s*=\s*0|no GPU found|failed to initialize (?:the )?(?:gpu|metal)"
    r"|ggml_metal[a-z_]*:\s*(?:failed|error)|failed to (?:create|init\w*) (?:the )?metal"
    r"|metal (?:is )?(?:not available|unavailable|disabled)", re.I)
_GPU_ON = re.compile(r"GPU name:\s*\S|using MTL\d* backend|found GPU device", re.I)
# Stock phrase on quiet audio, the second signal in place of no_speech_prob (see the docstring).
#
# The first version blanked 3 of 200 short real gold clips (about 1.5 s, two-word references,
# segment logprob -0.69 to -0.97). A blank for real speech is worse than an occasional
# hallucination, so the proxy errs toward keeping:
# - The whole-clip guard (`is_silence_hallucination`) is held to the same limit through the class
#   attribute `whole_clip_doubt_logprob`. On a clip with practically no voice it blanks without
#   doubt, since the engine already drops unsure text and the survivors are mostly confident.
#   A dictated phrase on a short utterance needs the model's doubt before it is blanked, because
#   without a no_speech_prob the audio test alone blanked a 1.5 s two-word stock-phrase
#   reference (logprob -0.69, 7.9% voiced) in the gold parity run.
# - The audio test is the guards' own `is_mostly_silent` (voiced under 10% AND under 1 s), not a
#   looser copy. The old 30% fired on audio the guard itself calls speech.
# - One strict limit for every segment, -1.1 (segment probability about 0.33). It is a bound
#   measured on those 3 of 200 clips only: it sits just under the worst real case (-0.97). No
#   distribution of hallucination logprobs was measured, so it is not known how many real
#   hallucinations it lets through; the tests pin -1.2 as caught. The limit is not keyed on
#   segment duration because whisper stretches a segment over trailing silence, so its timing
#   is not trusted.
STOCK_LOW_LOGPROB = -1.1
# The sound whisper hears at a time.
WINDOW_S = 30.0
UTF8_BAD = "\ufffd"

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


@dataclass(frozen=True)
class _Moved:
    """A segment of a reading that began later in the sound, with its times counted from the
    start of the sound."""
    t0: int
    t1: int
    text: str
    probability: float | None


def _moved(segment, samples: int) -> _Moved:
    by = samples * 100 // WHISPER_SR
    return _Moved(int(segment.t0) + by, int(segment.t1) + by, segment.text,
                  getattr(segment, "probability", None))


def _looped(texts, cut: bool = False) -> int:
    """How many letters the longest loop in these pieces of text fills (`LOOP_LETTERS`), 0 when
    there is none. `cut`: the text ends where a page did (`_CUT_LOOP`)."""
    text = " ".join(texts).rstrip(UTF8_BAD)
    loops = [m[0] for m in _LOOP.finditer(text + " ")]    # the space belongs to the last round
    if cut and (end := _CUT_LOOP.match(text[::-1])):
        loops.append(end[0])
    longest = max(map(len, loops), default=0)
    return longest if longest >= LOOP_LETTERS else 0


def _made_up(raw, audio: np.ndarray) -> bool:
    """Whether a page is full of words nobody said: they go round in a loop, or they are too many
    for so short a sound."""
    return (len(audio) < MIN_CUT_S * WHISPER_SR
            or _looped((r.text.strip() for r in raw), cut=True) > 0)


def _unsure(raw) -> bool:
    """Whether the model was unsure of a whole reading at every step of the ladder: noise or a
    song, more often than speech. A segment counts by its length, because whisper.cpp's own limit
    is a mean over the tokens: one unsure word says little about a long clear sentence."""
    known = [(p, len(r.text)) for r in raw
             if (p := _logprob(getattr(r, "probability", None))) is not None]
    return sum(p * n for p, n in known) < LOGPROB_THRESHOLD * sum(n for _, n in known)


def _quietest(audio: np.ndarray) -> int:
    """Where to cut a sound in two: inside the quietest tenth of a second of its middle third."""
    step, third = WHISPER_SR // 10, len(audio) // 3
    steps = np.reshape(audio[third:third + third // step * step], (-1, step))
    return third + int(np.argmin((steps ** 2).sum(axis=1))) * step + step // 2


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


class WhisperCppFailed(RuntimeError):
    """whisper.cpp reported a failure: `whisper_full` returned `code`, not 0. Whatever it decoded
    before it failed is not used. The message holds the code only, never text."""

    def __init__(self, code: int) -> None:
        super().__init__(f"whisper.cpp failed (code {code})")
        self.code = code


class WhisperCppUnchecked(RuntimeError):
    """pywhispercpp decoded without the method Sayso replaces to read whisper.cpp's code (a
    pywhispercpp other than the one in `uv.lock`): a failed decode could not be told from a
    whole one, so nothing it gave is used."""

    def __init__(self) -> None:
        super().__init__("pywhispercpp did not call the method that reads whisper.cpp's code; "
                         "Sayso needs the pywhispercpp version in uv.lock")


class PyWhisperCppEngine:
    """pywhispercpp's `Model` behind the two calls the transcriber needs. Loading it is the only
    place in Sayso that touches whisper.cpp, and it is only ever reached from the lazy model
    factory, never from import."""

    def __init__(self, path: Path, *, beam_size: int, use_gpu: bool, n_threads: int = 0) -> None:
        from pywhispercpp.model import Model

        # pywhispercpp points file descriptor 2 (stderr) at this file while the model loads, which
        # is the only way to catch whisper.cpp's C-level log, and it does so for the whole process:
        # anything else that writes to stderr during the load (a thread, a warning) goes into the
        # file too, and is lost. The load runs once, at warm-up, before any dictation, so this is
        # accepted; the file holds only device and backend lines and is deleted straight after.
        fd, log_path = tempfile.mkstemp(prefix="sayso-ggml-", suffix=".log")
        os.close(fd)
        kwargs: dict = dict(context_params={"use_gpu": bool(use_gpu)}, print_progress=False,
                            redirect_whispercpp_logs_to=log_path)
        if n_threads > 0:
            kwargs["n_threads"] = n_threads
        if beam_size > 1:
            kwargs.update(params_sampling_strategy=1,
                          beam_search={"beam_size": int(beam_size), "patience": -1.0})

        class CodeKeepingModel(Model):
            """pywhispercpp's `Model` with its own `_transcribe`, which `Model.transcribe` calls:
            pywhispercpp 1.5.1's, with one change. The code `whisper_full` returns (0 when it
            worked) is kept in `last_code`, where pywhispercpp drops it. A subclass and not a
            method set on the model, so that the model holds nothing that points back to this
            engine and is freed as soon as its last user lets go of it."""

            last_code: int | None = 0

            def _transcribe(self, audio: np.ndarray, n_processors: int | None = None,
                            extract_probability: bool = False):
                import _pywhispercpp as pw

                if n_processors:
                    self.last_code = pw.whisper_full_parallel(self._ctx, self._params, audio,
                                                              audio.size, n_processors)
                else:
                    self.last_code = pw.whisper_full(self._ctx, self._params, audio, audio.size)
                n = pw.whisper_full_n_segments(self._ctx)
                return Model._get_segments(self._ctx, 0, n, extract_probability)

        try:
            self.model = CodeKeepingModel(str(path), **kwargs)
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

    # Whether the last `transcribe` stopped at a page it had filled: its last segment is then
    # unfinished, and the sound after it is not read yet. And how many segments came before its
    # last page.
    page_full = False
    page_start = 0

    @property
    def last_code(self) -> int | None:
        """The code whisper.cpp returned for the model's last decode (`CodeKeepingModel`)."""
        return self.model.last_code

    def _code(self) -> int:
        # None: the call did not go through `CodeKeepingModel._transcribe`, so its code is
        # unknown. Said plainly, at the warm-up already, instead of a failure going unseen.
        if self.model.last_code is None:
            raise WhisperCppUnchecked()
        return self.model.last_code

    def _failed(self, abort: Callable[[], bool] | None) -> bool:
        """whisper.cpp reported a failure in the last call. Not when the call was told to stop:
        whisper.cpp then ends with a code that is not 0 too, and the caller handles the stop."""
        return self._code() != 0 and not (abort is not None and abort())

    def transcribe(self, audio: np.ndarray, **params):
        """pywhispercpp Segments (`t0`/`t1` in 10 ms, `text`, `probability`). Raises
        `WhisperCppFailed` when whisper.cpp reports a failure, unless the call's
        `abort_callback` said stop: then the words decoded until then, as before. A decode with
        `max_tokens` and time marks ends after the first page it fills (`page_full`)."""
        import _pywhispercpp as pw

        limit = 0 if params.get("no_timestamps") else params.get("max_tokens", 0)
        seen = 0                         # the segments of the pages before this one

        def go_on(*_) -> bool:
            # whisper.cpp asks this before each page of up to 30 s.
            nonlocal seen
            n = pw.whisper_full_n_segments(self.model._ctx)
            tokens = sum(pw.whisper_full_n_tokens(self.model._ctx, i) for i in range(seen, n))
            # The time mark a segment starts with is not among its tokens, except a first one at
            # 0.00. A later first one is missed here: `UNCOUNTED_MARKS` leaves room for it.
            marks = n - seen - 1
            self.page_full = n > seen and tokens + marks >= limit - UNCOUNTED_MARKS
            self.page_start, seen = seen, n
            return not self.page_full    # whisper.cpp logs a "no" as "returned false - aborting"

        self.page_full, self.page_start = False, 0
        self.model.last_code = None
        if limit:
            pw.assign_encoder_begin_callback(self.model._params, go_on)
        try:
            segments = self.model.transcribe(np.ascontiguousarray(audio, dtype=np.float32),
                                             extract_probability=True, **params)
        finally:
            if limit:
                pw.clear_encoder_begin_callback(self.model._params)
        if self._failed(params.get("abort_callback")):
            raise WhisperCppFailed(self.last_code)
        if limit and not self.page_full:
            go_on()                      # the last page: nothing is asked after it
        return segments

    def language_probs(self, audio: np.ndarray) -> dict[str, float]:
        _, probs = self.model.auto_detect_language(np.ascontiguousarray(audio, dtype=np.float32))
        return {str(k): float(v) for k, v in probs.items()}

    def top_language(self, audio: np.ndarray,
                     abort: Callable[[], bool] | None = None) -> str | None:
        """The language whisper.cpp ranks first for `audio`, found inside `whisper_full` with its
        `detect_language` parameter: the mel step, one encoder pass and the language step, and no
        decode. Unlike `language_probs` (`auto_detect_language`), it lets go of Python's GIL
        while it runs, as a decode does; it gives the top language only. `abort` goes to
        whisper.cpp as in a decode, though measured, whisper.cpp does not stop a detection part
        way: it ends after its encoder pass, about when a decode told to stop at once ends. None
        once `abort` says stop, or when whisper.cpp gives no language. `WhisperCppFailed` when
        whisper.cpp reports a failure."""
        import _pywhispercpp as pw

        extra = {"abort_callback": abort} if abort is not None else {}
        self.model.last_code = None
        try:
            self.model.transcribe(np.ascontiguousarray(audio, dtype=np.float32),
                                  detect_language=True, **extra)
        finally:
            # pywhispercpp keeps every parameter a call sets: the next call must decode.
            self.model._params.detect_language = False
        self._code()
        if abort is not None and abort():
            return None
        if self._failed(None):
            raise WhisperCppFailed(self.last_code)
        lang_id = pw.whisper_full_lang_id(self.model._ctx)
        return str(pw.whisper_lang_str(lang_id)) if lang_id >= 0 else None


def pywhispercpp_import_problem() -> str:
    """"" when pywhispercpp's compiled module imports, else one short reason. Imports the module
    (loads libwhisper and the ggml libraries) but never a model and never starts Metal."""
    try:
        import pywhispercpp.model  # noqa: F401
    except Exception as e:  # noqa: BLE001 - any failure here means "use the other backend"
        return f"{type(e).__name__}"
    return ""


def metal_library_present() -> bool | None:
    """Whether the whisper.cpp libraries next to the compiled module include the Metal backend
    (`libggml-metal*.dylib`). True or False from the files alone, so no GPU is started. None when
    the compiled module is not found."""
    from importlib import util

    try:
        spec = util.find_spec("_pywhispercpp")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    return any(Path(spec.origin).parent.glob("libggml-metal*.dylib"))


def apple_silicon() -> bool:
    import platform

    return sys.platform == "darwin" and platform.machine() == "arm64"


_FALLBACK_LOGGED: list[str] = []


def log_fallback_once(reason: str) -> None:
    """One line on stderr, the first time only, saying why the default backend fell back to
    faster-whisper. `sayso doctor` repeats the reason."""
    if not _FALLBACK_LOGGED:
        _FALLBACK_LOGGED.append(reason)
        print(f"sayso: using the slower faster-whisper speech backend: {reason}", file=sys.stderr)


def default_backend_choice() -> tuple[str, str]:
    """("whispercpp", "") when the default backend can run whisper.cpp here, else ("whisper",
    reason). It runs on Apple Silicon only, and only when pywhispercpp imports. Cheap: no model
    is loaded."""
    if not apple_silicon():
        return "whisper", "this Mac is not Apple Silicon, so whisper.cpp with Metal is not available"
    problem = pywhispercpp_import_problem()
    if problem:
        return "whisper", f"pywhispercpp did not import ({problem})"
    return "whispercpp", ""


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
    target = load_status_path(directory)
    temp = target.with_name(target.name + f".{os.getpid()}.tmp")
    try:
        # Written beside the file and renamed over it, so a reader (doctor) or a second Sayso
        # never sees half a file.
        temp.write_text(json.dumps({"model": model, "gpu": gpu, "pywhispercpp": version}),
                        encoding="utf-8")
        os.replace(temp, target)
    except OSError:
        try:
            temp.unlink()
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
        # The offline installer carries the model inside the app: found before any download.
        path = bundled_model_path(model_name)
        if path is not None:
            try:
                folder.mkdir(parents=True, exist_ok=True)  # for the load-status note only
            except OSError:
                pass
        else:
            path = ensure_model(model_name, folder, progress)
        engine = PyWhisperCppEngine(path, beam_size=beam_size, use_gpu=use_gpu, n_threads=n_threads)
        write_load_status(folder, model_name, engine.gpu)
        return engine
    return factory


class WhisperCppTranscriber(WhisperLocalTranscriber):
    name = BACKEND_NAME
    # Its avg_logprob is not faster-whisper's quantity (see the module docstring), so the
    # fallback floor calibrated on faster-whisper does not apply to it. RemoteTranscriber refuses
    # a fallback that says False here.
    logprob_calibrated = False
    # No no_speech_prob here, so the whole-clip rescue's doubt is the logprob alone: the same
    # limit as the segment proxy (faster-whisper shares it and also accepts no_speech_prob),
    # except on a clip with no voice (see `guards.has_voice`), which is blanked whatever the
    # model thought. A short clip whose "Thank you." was said with logprob -0.69 over 0.12 s of
    # voice is real speech, not a hallucination. The doubt check uses the clip-wide mean logprob,
    # while the segment proxy judges each segment on its own.
    whole_clip_doubt_logprob = STOCK_LOW_LOGPROB
    # Set on the first failure of the background's language detection (`_live_detect`), so a
    # broken one prints one line, not one per piece.
    _live_detect_failure_logged = False
    # Asked by every decode that brings no question of its own. Only `stoppable` sets it.
    _stop: Callable[[], bool] | None = None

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
            model_factory = lambda name, ct, dev: default(  # noqa: E731
                name, ct, dev, beam_size=beam_size)
        super().__init__(model_name, "ggml", initial_prompt, beam_size, model_factory=model_factory,
                         device="metal" if use_gpu else "cpu", chunk_language=chunk_language)

    def stoppable(self, stop: Callable[[], bool]) -> WhisperCppTranscriber | None:
        """This transcriber over the same model, for a reading that gives way to a dictation
        (Transcribe Again, `sayso.again`): once `stop` says so it ends with `DecodeAborted`, at the
        latest after the encoder pass under way. None while no model is loaded: a second one is
        never loaded for this."""
        if self._model is None:
            return None
        reader = copy.copy(self)
        reader._stop = stop
        return reader

    def _give_way(self) -> None:
        """End a second reading that was told to stop, also while it waited for the model."""
        if self._stop is not None and self._stop():
            raise DecodeAborted()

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
        # `_get_model()` is deliberate: whether Metal initialised is only known once the model has
        # loaded, so asking the rule loads it. That is the same load the decode that follows would
        # do (warm-up has normally done it already), never an extra one.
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
            logprob_thold=LOGPROB_THRESHOLD,
            no_speech_thold=CHUNK_NO_SPEECH_THRESHOLD if chunk else 0.6,
            suppress_blank=True,
            suppress_nst=True,               # faster-whisper's suppress_tokens=[-1]
            single_segment=False,
            no_timestamps=False,
            translate=False,
            max_tokens=MAX_READING_TOKENS,
            detect_language=False,           # a decode, never only a language detection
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

    def _run(self, engine, audio: np.ndarray, params: dict,
             abort: Callable[[], bool] | None = None):
        # `abort` goes to whisper.cpp as its abort callback (pywhispercpp's `abort_callback`),
        # which whisper.cpp asks after the encoder pass and after each decoder step; asking takes
        # Python's GIL for the moment of the call. Only transcribe-while-talking's background
        # thread and Transcribe Again pass one; every other decode runs exactly as before.
        #
        # Nearly always one reading. When it fills its page, what is finished on the page stays,
        # and the sound of the unfinished end gets a page of its own (`_after_full_page`).
        windows = math.ceil(len(audio) / (WINDOW_S * WHISPER_SR))
        parts, todo, readings, stuck = [], [(0, len(audio))], 0, 0
        with self._run_lock:
            self._give_way()
            while todo:
                start, end = todo.pop()
                if readings == MAX_READINGS * windows or stuck == MAX_STUCK_PAGES * windows:
                    params = {**params, "max_tokens": 0}
                now = params
                if start > 0 and end - start <= SHORT_REST_S * WHISPER_SR:
                    now = {**params, "initial_prompt": ""}
                raw, full, same = self._read(engine, audio[start:end], now, abort)
                readings += 1
                stuck += same
                if full:
                    raw, spans = self._after_full_page(audio[start:end], raw)
                    todo += [(start + a, start + b) for a, b in spans]
                parts += raw if start == 0 else [_moved(r, start) for r in raw]
                if todo and abort is not None and abort():
                    break                # cut short: `_decode` drops the words
        return parts

    def _read(self, engine, audio: np.ndarray, params: dict,
              abort: Callable[[], bool] | None = None) -> tuple[list, bool, bool]:
        """One reading, whether it filled its page, and whether it is stuck there. When a loop
        filled it, the same sound is read again at the next step of the ladder and the next, which
        is what whisper.cpp does with a loop that it finds itself. When no step gives better words,
        the first reading stays, stuck. Good pages before the loop are not read again: they come
        back alone, with the first segment of the loop as their unfinished end."""
        extra = {"abort_callback": abort} if abort is not None else {}
        first, temperature = None, params["temperature"]
        while True:
            raw = engine.transcribe(self._pad(audio), **{**params, "temperature": temperature},
                                    **extra)
            full, before = getattr(engine, "page_full", False), getattr(engine, "page_start", 0)
            unsure = _unsure(raw)
            if first is None:
                first = raw, full, True
                if not full or unsure:             # unsure: whisper.cpp has climbed its ladder
                    return raw, full, full
            if not unsure:
                if not full or not _made_up(raw[before:], audio):
                    return raw, full, False
                if before:
                    return raw[:before + 1], True, False
            temperature = round(temperature + TEMPERATURE_INC, 1)
            if temperature > 1.0 or not self.fallback_ladder or (abort is not None and abort()):
                return first

    @staticmethod
    def _after_full_page(audio: np.ndarray, raw) -> tuple[list, list[tuple[int, int]]]:
        """What stays of a reading that filled its page, and the spans of `audio` to read next, the
        later one first. The last segment is the unfinished one: it goes, and the sound is read
        again from where the last finished one ends, whatever the page is like. When none is
        finished, reading it again would end the same way, so the sound is cut in two at its
        quietest point. For a model that is stuck in a loop, half the sound is a new start as well.
        Only a page that the model is unsure of, or of a sound too short to cut, stays as it is
        then, and the reading goes on behind it."""
        sample = WHISPER_SR // 100       # segment times are in 10 ms
        finished = int(raw[-2].t1) * sample if len(raw) > 1 else 0
        if finished >= WHISPER_SR:
            keep, behind = list(raw[:-1]), finished
        elif _unsure(raw) or len(audio) < MIN_CUT_S * WHISPER_SR:
            keep, behind = list(raw), max(int(raw[-1].t1) * sample, WHISPER_SR)
        else:
            middle = _quietest(audio)
            return [], [(middle, len(audio)), (0, middle)]
        # whisper.cpp leaves a rest of a tenth of a second alone too.
        return keep, [(behind, len(audio))] if len(audio) - behind > WHISPER_SR // 10 else []

    @staticmethod
    def _segments(raw, restore: Callable | None) -> list[Seg]:
        # whisper.cpp can cut a multi-byte character between two segments; each half then reads
        # as U+FFFD ("हाँ \ufffd"). The lost bytes cannot be recovered from the text, but the
        # replacement must never reach a paste: a segment that ends in one is merged with the
        # next (joined with no space when that one begins with one too), and any that is left
        # over, at the very end, is stripped.
        parts = []
        for r in raw:
            parts.append([str(getattr(r, "text", "")).strip(), float(r.t0) / 100.0,
                          float(r.t1) / 100.0, [_logprob(getattr(r, "probability", None))]])
        merged: list[list] = []
        for part in parts:
            if merged and merged[-1][0].endswith(UTF8_BAD):
                head = merged[-1]
                glue = "" if part[0].startswith(UTF8_BAD) else " "
                head[0] = head[0].rstrip(UTF8_BAD).rstrip() + glue + part[0].lstrip(UTF8_BAD)
                head[2] = part[2]
                head[3] += part[3]
            else:
                merged.append(part)
        out: list[Seg] = []
        for text, start, end, probs in merged:
            text = text.replace(UTF8_BAD, "").strip()
            if not text or is_annotation(text):
                continue
            known = [p for p in probs if p is not None]
            logprob = sum(known) / len(known) if known else None
            if restore is not None:
                start, end = restore(start), restore(end, True)
            out.append(Seg(text, start, end, logprob, None))
        return out

    @staticmethod
    def _flag_quiet_stock_phrases(segs: list[Seg], audio16: np.ndarray) -> list[Seg]:
        """The stand-in for the missing no_speech_prob: a stock phrase the model was unsure of,
        over audio that is mostly quiet, gets a proxy no_speech_prob so the shared guards drop
        it. A confident one, or one over loud audio (the known gap), is left alone."""
        out = []
        for seg in segs:
            if (seg.avg_logprob is not None and seg.avg_logprob < STOCK_LOW_LOGPROB
                    and is_stock_phrase(seg.text)):
                a = max(0, int(seg.start * WHISPER_SR))
                b = min(len(audio16), int(seg.end * WHISPER_SR))
                if b > a and is_mostly_silent(audio16[a:b]):
                    seg = replace(seg, no_speech_prob=NO_SPEECH_PROB_SILENT)
            out.append(seg)
        return out

    def _decode(self, audio16: np.ndarray, *, language: str | None, prompt: str | None,
                vad_filter: bool, chunk: bool = False, abort: Callable[[], bool] | None = None):
        in_background = abort is not None
        abort = abort or self._stop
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
            if self._stop is not None:
                language = self._top_language(audio)
            else:
                probs = self._language_probs_of(engine, audio)
                language = max(probs, key=probs.get) if probs else None
        segs = self._segments(self._run(engine, audio, self._params(language, prompt, chunk=chunk),
                                        abort), restore)
        if abort is not None and abort():
            # Cut short: pywhispercpp hands back what was decoded so far, a fragment. No retry.
            raise DecodeAborted()
        looped = _looped(s.text for s in segs)
        if looped and self.fallback_ladder:
            try:
                again = self._segments(self._run(engine, audio, self._params(
                    language, prompt, chunk=chunk, temperature=REPEAT_RETRY_TEMPERATURE), abort),
                    restore)
            except WhisperCppFailed as e:
                if in_background:
                    # In the background: key-up decodes the piece again, so the text is the one
                    # the setting off gives.
                    raise
                # The first decode was whole: keep it, as when the retry does not repeat less.
                # The code only: never a word of either decode.
                print(f"repetition retry failed (whisper.cpp code {e.code}); the first decode "
                      f"is kept", file=sys.stderr, flush=True)
                again = []
            if abort is not None and abort():
                raise DecodeAborted()
            if again and _looped(s.text for s in again) < looped:
                segs = again
        return self._flag_quiet_stock_phrases(segs, audio16), language

    def _language_probs_of(self, engine, audio: np.ndarray) -> dict:
        with self._run_lock:
            self._give_way()
            return dict(engine.language_probs(self._pad(audio)))

    def _language_probs(self, audio16: np.ndarray, vad_filter: bool = False) -> dict:
        audio = audio16
        if vad_filter:
            spans = speech_spans(audio16)
            if spans:
                audio, _ = _crop_to_speech(audio16, spans)
        return self._language_probs_of(self._get_model(), audio)

    def _top_language(self, audio: np.ndarray) -> str | None:
        """For Transcribe Again: the language whisper.cpp ranks first, found without holding
        Python's GIL (`PyWhisperCppEngine.top_language`). `language_probs` holds it for a whole
        encoder pass, and a press of the key would wait that long."""
        with self._run_lock:
            self._give_way()
            top = self._get_model().top_language(self._pad(audio), self._stop)
        self._give_way()
        return top

    def _detect_hi_or_en(self, piece: np.ndarray) -> str:
        """As the parent, and for Transcribe Again the same pick from the language on top where that
        settles it. Hindi or English on top wins the vote between the two. Urdu on top is Hindi in
        another script: the vote said so on each piece it was measured on (docs/maintainers.md).
        Only another language on top, a rare thing, needs the vote itself. So does a step that
        failed: the vote goes on without it, as in a dictation."""
        if self._stop is not None:
            try:
                top = self._top_language(piece)
            except DecodeAborted:
                raise
            except Exception:  # noqa: BLE001 - one piece must not cost the whole recording
                top = None
            if top in ("hi", "en", "ur"):
                return "en" if top == "en" else "hi"
        return super()._detect_hi_or_en(piece)

    def _live_detect(self, piece: np.ndarray, abort: Callable[[], bool] | None = None) -> str:
        """Hindi or English for a piece decoded before key-up, on transcribe-while-talking's
        background thread: the language whisper.cpp ranks first for it
        (`PyWhisperCppEngine.top_language`, on the piece as key-up's vote sees it), or Hindi when
        it ranks a third language first, gives none, or fails. Not `_language_probs`:
        `auto_detect_language` keeps Python's GIL through the mel step and an encoder pass,
        which would hold up the audio callback. Where the top language is Hindi or English,
        key-up's vote between the two picks the same, so the piece is used."""
        try:
            with self._run_lock:
                top = self._get_model().top_language(self._pad(piece), abort)
        except Exception as e:  # noqa: BLE001 - a failed guess costs at most that piece's reuse
            if not self._live_detect_failure_logged:
                self._live_detect_failure_logged = True
                # The type name only: a message can carry anything the model saw.
                print(f"background language detection failed ({type(e).__name__}); pieces "
                      f"decoded while talking are decoded as hi until this clears",
                      file=sys.stderr, flush=True)
            return "hi"
        return top if top in ("hi", "en") else "hi"

    def probe(self) -> None:
        """Half a second of noise, a few decoder tokens, no fallback ladder: proves the encoder
        and decoder ran on the device (the first call also builds the Metal kernels). A failure
        whisper.cpp reports in it raises: the start ends with an error, and Try Again loads the
        model and starts again."""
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
