"""faster-whisper, CPU int8 on the Mac and CUDA fp16 on the server. Hinglish bias comes from language='hi' plus a code-switched prompt."""
from __future__ import annotations

import functools
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from ..gpu_fatal import is_fatal_gpu_error
from .base import WHISPER_SR, Transcript, is_prompt_echo, to_16k
from .chunking import (
    CHUNK_COMPRESSION_RATIO_THRESHOLD,
    CHUNK_THRESHOLD_S,
    _CUDA_DEVICE,
    CHUNK_NO_SPEECH_THRESHOLD,
    Chunk,
    get_chunks,
    majority_language,
    should_chunk,
)
from .guards import (all_devanagari, collapse_repeat, devanagari_words, drop_edge_stock_phrases,
                     drop_foreign_script, has_common_hindi_word, has_latin,
                     is_silence_hallucination, keeps_dictated_phrase, latin_only_prompt,
                     retry_echoes_prompt)

CHUNK_LANGUAGE_MODES = ("auto", "configured")

# The Hugging Face repository faster-whisper loads for each model name it accepts (its own table,
# `faster_whisper.utils._MODELS`, in faster-whisper 1.2.1). Most are
# `Systran/faster-whisper-<name>`, but not all: `large` is large-v3, large-v3-turbo comes from
# another publisher, and the distil models have names of their own. Kept here rather than imported
# so the app's download and `sayso doctor` need no faster-whisper import;
# tests/test_whisper_local.py keeps it equal to faster-whisper's table.
FASTER_WHISPER_REPOS = {
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "tiny": "Systran/faster-whisper-tiny",
    "base.en": "Systran/faster-whisper-base.en",
    "base": "Systran/faster-whisper-base",
    "small.en": "Systran/faster-whisper-small.en",
    "small": "Systran/faster-whisper-small",
    "medium.en": "Systran/faster-whisper-medium.en",
    "medium": "Systran/faster-whisper-medium",
    "large-v1": "Systran/faster-whisper-large-v1",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large": "Systran/faster-whisper-large-v3",
    "distil-large-v2": "Systran/faster-distil-whisper-large-v2",
    "distil-medium.en": "Systran/faster-distil-whisper-medium.en",
    "distil-small.en": "Systran/faster-distil-whisper-small.en",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
    "distil-large-v3.5": "distil-whisper/distil-large-v3.5-ct2",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

# What a download of each repository above weighs (model.bin, float16, and its small files), in
# bytes: approximate, for the app's progress bar and free-space check and for `sayso doctor`. Keyed
# by repository, so two names for one model (`large` and `large-v3`) cannot differ.
FASTER_WHISPER_SIZES = {
    "Systran/faster-whisper-tiny.en": 76_000_000,
    "Systran/faster-whisper-tiny": 76_000_000,
    "Systran/faster-whisper-base.en": 146_000_000,
    "Systran/faster-whisper-base": 146_000_000,
    "Systran/faster-whisper-small.en": 487_000_000,
    "Systran/faster-whisper-small": 487_000_000,
    "Systran/faster-whisper-medium.en": 1_530_000_000,
    "Systran/faster-whisper-medium": 1_530_000_000,
    "Systran/faster-whisper-large-v1": 3_090_000_000,
    "Systran/faster-whisper-large-v2": 3_090_000_000,
    "Systran/faster-whisper-large-v3": 3_090_000_000,
    "Systran/faster-distil-whisper-large-v2": 1_520_000_000,
    "Systran/faster-distil-whisper-medium.en": 790_000_000,
    "Systran/faster-distil-whisper-small.en": 340_000_000,
    "Systran/faster-distil-whisper-large-v3": 1_520_000_000,
    "distil-whisper/distil-large-v3.5-ct2": 1_520_000_000,
    "mobiuslabsgmbh/faster-whisper-large-v3-turbo": 1_620_000_000,
}

# The one-shot English retry (see WhisperLocalTranscriber._english_retry). Whether a clip is worth
# one is judged by its text, then by p(en). Not by a low p(hi) + p(ur), as before: 115 of 493 short
# public Hindi recordings that large-v3-turbo wrote all in Devanagari are under 0.5 there, and an
# English reading of them is mostly made up ("ठीक है, ठीक है।" became "Thank you. Thank you very
# much."). Only 25 of the 493 have four different words and none of guards.COMMON_HINDI_WORDS, and
# none of the 25 is over 0.9 for English. Of the 10 short English recordings (of 596) that came out
# all in Devanagari, 4 are. Without the four words 3 Hindi ones would be over it as well: a single
# "अच्छा" tells detection too little, and a word said again tells it nothing new.
ENGLISH_RETRY_MAX_S = 20.0
ENGLISH_RETRY_MIN_WORDS = 4         # different ones
ENGLISH_RETRY_P_ENGLISH_ABOVE = 0.9

# Cap on the decoder tokens of `WhisperLocalTranscriber.probe`. The old probe went through the
# request path: on noise whisper hallucinates ~220 tokens, and the temperature fallback ladder
# re-decoded them up to six times (measured on a Mac CPU base model: 6 generate calls, ~17-45 s,
# against 1 call, ~0.25-0.37 s now; 4.1-4.7 s per probe on the server).
# A few tokens are enough to prove the encoder and the decoder ran on the device.
PROBE_MAX_NEW_TOKENS = 4


def whisper_repo(model_size: str) -> str:
    """The Hugging Face repository faster-whisper loads for `model_size`. A name with a "/" in it
    is a repository id already, as faster-whisper reads it. An unknown name keeps the Systran
    pattern; faster-whisper refuses it either way."""
    if "/" in model_size:
        return model_size
    return FASTER_WHISPER_REPOS.get(model_size, f"Systran/faster-whisper-{model_size}")


def whisper_size(model_size: str) -> int | None:
    """About how many bytes the download of `model_size` takes (`FASTER_WHISPER_SIZES`), or None
    for a repository id Sayso does not know."""
    return FASTER_WHISPER_SIZES.get(whisper_repo(model_size))


def hub_cache_dir() -> Path:
    """The folder faster-whisper keeps its models in: huggingface_hub's cache, which a person
    can move with HF_HUB_CACHE, HF_HOME or XDG_CACHE_HOME (default ~/.cache/huggingface/hub).
    Asked of huggingface_hub itself, which faster-whisper downloads and loads through, so Sayso
    looks where the model is; huggingface_hub reads those variables once, when it is first
    imported. The import is light and loads no faster-whisper. Made absolute, with links followed
    and `..` taken out, as huggingface_hub does before it downloads into it or loads from it."""
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE).expanduser().resolve()


def hub_cache_writable(hub_dir: Path | None = None) -> bool:
    """True when Sayso may write to the model folder (`hub_dir`, or else `hub_cache_dir()`), or,
    while that does not exist yet, to the nearest folder above it that does, where a download
    would make it. False for a folder inside one Sayso may not open."""
    probe = hub_cache_dir() if hub_dir is None else Path(hub_dir)
    try:
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
    except OSError:   # a folder above it that Sayso may not open
        return False
    return os.access(probe, os.W_OK | os.X_OK)


def whisper_cache_present(model_size: str, hub_dir: Path | None = None) -> bool:
    """True when a snapshot of the repository faster-whisper loads for `model_size` has its
    weights file (model.bin) on disk, in `hub_dir` or else `hub_cache_dir()`. Any snapshot
    counts, not only the one `refs/main` names (#81), and nothing else in it is checked.

    faster-whisper hands an uncached-looking model id to huggingface_hub, which then calls
    huggingface.co to resolve the revision even when every file is present. Passing
    local_files_only for a model we can see on disk is what keeps `run` off the network, so the
    check looks in the folder of the repository faster-whisper itself loads (`whisper_repo`):
    for large-v3-turbo that is not a Systran one.

    huggingface_hub creates the repo directory (and `refs/`) before any model bytes are
    fetched, so a bare `models--<org>--<name>` directory is not proof of a usable cache: a
    first-run download interrupted a second in can leave exactly that. Only a snapshot that
    actually contains the CTranslate2 weights file counts. huggingface_hub lays snapshots out
    as symlinks into a `blobs/` cache, so `model.bin` being a symlink is the normal case, not a
    corruption sign; a broken symlink (missing blob) still reports absent, which is correct.

    A folder Sayso may not open (one in another person's home folder, say) holds no copy it
    could load: then the app's guide offers the download, which says why it fails there, and
    `sayso doctor` says it too (`hub_cache_writable`).
    """
    root = hub_cache_dir() if hub_dir is None else Path(hub_dir)
    snapshots = root / ("models--" + whisper_repo(model_size).replace("/", "--")) / "snapshots"
    try:
        return snapshots.is_dir() and any((snapshot / "model.bin").exists()
                                          for snapshot in snapshots.iterdir())
    except OSError:   # a folder Sayso may not open holds nothing it could load
        return False


def _default_model_factory(model_size: str, compute_type: str, device: str = "cpu"):
    from faster_whisper import WhisperModel

    local_files_only = whisper_cache_present(model_size)
    # use_auth_token=False: the models are public, so a Hugging Face token saved on this Mac
    # (`hf auth login`) never goes out with a first-run download. faster-whisper passes it on to
    # huggingface_hub as token=False; left as None, huggingface_hub sends the saved token.
    try:
        return WhisperModel(model_size, device=device, compute_type=compute_type,
                            local_files_only=local_files_only, use_auth_token=False)
    except Exception as exc:
        # A cache we believed was complete turned out stale or half-written (e.g. an
        # interrupted first-run download). Retry once over the network so it self-heals
        # instead of failing `run` forever. Never retry a first-run attempt that was
        # already online: that failure is real and retrying it would hide it.
        # A fatal GPU error (a CUDA OOM on a full GPU, a lost device) is not a stale cache:
        # retrying online would load into the same GPU a second time.
        if not local_files_only or is_fatal_gpu_error(exc):
            raise
        return WhisperModel(model_size, device=device, compute_type=compute_type,
                            local_files_only=False, use_auth_token=False)


def weights_dir(weights: str) -> Path | None:
    """The fine-tuned CTranslate2 directory `weights` names (`~` expanded), or None when it is
    unset, missing or has no model.bin. One check shared by the loader, /health and doctor, so
    they cannot disagree about which weights are really in use."""
    if not weights:
        return None
    path = Path(weights).expanduser()
    return path if (path / "model.bin").is_file() else None


def weights_label(weights: str) -> str:
    """"stock" for the hub weights (unset, or a path that fell back), else the directory name."""
    path = weights_dir(weights)
    return "stock" if path is None else path.name


def make_weights_model_factory(weights: str, loader: Callable | None = None) -> Callable:
    """A model factory that loads the fine-tuned directory `weights` instead of the hub name.

    Fail-safe: a path that is missing or lacks model.bin logs one line and takes the stock
    loader, so a bad path can never take dictation down. `loader` is WhisperModel's stand-in
    for tests."""
    def factory(model_size: str, compute_type: str, device: str = "cpu"):
        path = weights_dir(weights)
        if path is None:
            print(f"stt.whisper_weights {weights!r} has no model.bin; falling back to the stock "
                  f"{model_size} weights", file=sys.stderr, flush=True)
            return _default_model_factory(model_size, compute_type, device)
        load = loader
        if load is None:
            from faster_whisper import WhisperModel as load
        return load(str(path), device=device, compute_type=compute_type)
    return factory


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


@dataclass(frozen=True)
class Piece:
    """One chunk of a chunked dictation, decoded and cleaned on its own: everything
    `_transcribe_chunked` needs from it. A pure function of the chunk's audio, the language
    setting and the prompt, which is what lets transcribe-while-talking (`sayso.live`) decode a
    chunk before the key comes up and hand it back at key-up.

    `text` is the chunk's text after the edge stock-phrase drop and the repeat collapse, "" when
    nothing was left. `echoed` is True when that text is the prompt handed back. `language` is
    the one the chunk counts for in the language vote."""
    segs: tuple
    text: str
    language: str | None
    collapsed: bool = False
    edge_dropped: int = 0
    echoed: bool = False


class DecodeAborted(Exception):
    """A decode cut short on purpose (`decode_piece(abort=...)`): what it had so far is a fragment,
    never a result."""


class PieceReuse(Protocol):
    """What `transcribe(reuse=...)` asks, only when the clip qualifies for the chunked path.
    `plan` may hand back the chunks already found for exactly this clip (None: find them now);
    `begin` gets the final chunks before any is decoded (empty: the voice detector found none and
    the clip is decoded whole); `chunk_language` gives a chunk's language, asking `detect` when
    it does not know it yet; `lookup` may hand back a piece decoded earlier for exactly that
    chunk, audio and chunk language (None: decode it now); `decoded` is told about every piece
    decoded now."""

    def plan(self, audio16: np.ndarray) -> list[Chunk] | None: ...

    def begin(self, chunks: list[Chunk], language: str, prompt: str) -> None: ...

    def chunk_language(self, chunk: Chunk, detect: Callable[[], str | None]) -> str | None: ...

    def lookup(self, chunk: Chunk, audio: np.ndarray, chunk_language: str | None) -> Piece | None: ...

    def decoded(self, chunk: Chunk, audio: np.ndarray, chunk_language: str | None,
                piece: Piece) -> None: ...


class WhisperLocalTranscriber:
    name = "whisper"
    # True when this backend's avg_logprob is the quantity `stt.fallback_min_avg_logprob` was
    # calibrated on (faster-whisper's). Another backend sets False; see RemoteTranscriber.
    logprob_calibrated = True
    # The logprob limit of the whole-clip stock-phrase rescue. One rule for every local backend
    # (`guards.keeps_dictated_phrase`): a stock phrase over a mostly silent clip is blanked unless
    # it is a phrase a person dictates on its own (`guards.DICTATED_PHRASES`), the clip looks like
    # one short utterance (at most 3 s, at least 5% voiced), and the model does not doubt it: the
    # clip has voice (3 30 ms frames at rms 0.005 or more in some 150 ms window), its mean
    # no_speech_prob is under NO_SPEECH_PROB_SILENT and its mean avg_logprob is at or over this
    # limit.
    # whisper.cpp has no no_speech_prob, so there only the logprob counts.
    whole_clip_doubt_logprob: float = -1.1
    # True (what Sayso ships): faster-whisper's own temperature fallback, which decodes again by
    # sampling (temperature 0.2, 0.4, ...) when a decode fails its compression or logprob check,
    # so the same audio can give another text on another run. False: one decode at temperature
    # 0 and no fallback, so the same audio always gives the same text; scripts/live_parity.py
    # checks reuse for exactness that way. Never a setting. The whisper.cpp transcriber takes
    # the same switch for its own fallback and its repeat retry.
    fallback_ladder: bool = True

    def __init__(
        self,
        model_size: str,
        compute_type: str,
        initial_prompt: str,
        beam_size: int,
        model_factory: Callable | None = None,
        device: str = "cpu",
        chunk_language: str = "auto",
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.initial_prompt = initial_prompt
        self.beam_size = beam_size
        self.device = device
        # "auto": detect hi/en per chunk (_detect_hi_or_en), the measured fix for the
        # long-dictation garbling. "configured": every chunk keeps the caller's own requested
        # language instead, for a setup that would rather keep the forced language than risk a
        # wrong per-chunk pick, at the cost of reintroducing the garbling risk on that
        # language -- except when the caller's own language is itself "auto": there is no
        # forced language to keep, so "configured" falls through to whisper's own unconstrained
        # per-chunk detection (see _transcribe_chunked), not the hi/en-constrained one.
        # Validated here too, not just at the CLI's own config check, so a caller that
        # constructs this class directly (the server, a script) fails loudly at construction
        # rather than silently taking the wrong path on every long dictation.
        if chunk_language not in CHUNK_LANGUAGE_MODES:
            raise ValueError(f"chunk_language must be one of {CHUNK_LANGUAGE_MODES}, "
                             f"got {chunk_language!r}")
        self.chunk_language = chunk_language
        self.last_reason = ""
        self._factory = model_factory or _default_model_factory
        self._model = None
        # `_get_model` is the lazy load: two first callers must not each put a model on the GPU.
        self._model_lock = threading.Lock()
        # Logged once, not on every chunk: a broken detect_language would otherwise print one
        # line per chunk for the rest of the process's life, and the fallback (default "hi")
        # already keeps the dictation working either way.
        self._detect_language_failure_logged = False
        # Same idea for the whole-clip English retry's own detection (_english_retry).
        self._retry_failure_logged = False

    def _get_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = self._factory(self.model_size, self.compute_type, self.device)
        return self._model

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str,
                   initial_prompt: str | None = None, vad_filter: bool = True,
                   reuse: PieceReuse | None = None) -> Transcript:
        """`reuse` (transcribe-while-talking, `sayso.live`) is consulted on the chunked path only,
        chunk by chunk; everything around it, every guard included, runs exactly as without it."""
        self.last_reason = ""
        # A caller may bring its own prompt (the server, on behalf of a client that sent one).
        # The echo guard has to judge against the prompt whisper actually saw.
        prompt = self.initial_prompt if initial_prompt is None else initial_prompt
        if language == "en":
            # Somebody who dictates only in English. With Hindi words in the hint the model writes
            # some short English in Devanagari all the same ("10 दिसंबर, 2022.").
            prompt = latin_only_prompt(prompt)
        audio16 = to_16k(audio, sample_rate)
        duration = float(len(audio16)) / WHISPER_SR
        chunks: list = []
        if should_chunk(duration, vad_filter, language, self._rule_device()):
            planned = reuse.plan(audio16) if reuse is not None else None
            chunks = get_chunks(audio16, WHISPER_SR) if planned is None else planned
            if reuse is not None:
                reuse.begin(list(chunks), language, prompt)
        repeat_collapsed = lang_retry = False
        if chunks:
            segs, out_language, all_chunks_echoed, pieces, repeat_collapsed, edge_dropped = \
                self._transcribe_chunked(audio16, chunks, language, prompt, reuse)
            text = " ".join(pieces)
        else:
            # Either chunking was not worth trying at all (should_chunk was False: short clip,
            # forced "en"), or it was worth trying but the VAD found no usable speech to
            # split on -- both fall back to the one whole-clip, VAD-filtered
            # call in the caller's own configured language: forcing an unconstrained per-chunk
            # language pick onto audio the VAD itself could not find speech in would be a
            # hallucination risk of its own, not a fix for one.
            segs, out_language = self._transcribe_whole(audio16, language, prompt, vad_filter)
            # Segment times are on the original clip's timeline (faster-whisper restores them
            # after its VAD), so each segment is judged on the audio it actually covers.
            segs, edge_dropped = drop_edge_stock_phrases(segs, audio16)
            all_chunks_echoed = False
            text = " ".join(seg.text.strip() for seg in segs if seg.text.strip())
            text, repeat_collapsed = collapse_repeat(text)
            retried = (self._english_retry(audio16, duration, language, prompt, text)
                       if vad_filter else None)
            if retried is not None:
                segs, text, repeat_again = retried
                out_language, lang_retry = "en", True
                repeat_collapsed = repeat_collapsed or repeat_again
        # After the English retry, so a retried text is checked too. Before the echo and
        # silence checks, which then judge only the Hindi and English that is left.
        text, foreign_dropped = drop_foreign_script(text)
        logprobs = [float(v) for v in (getattr(s, "avg_logprob", None) for s in segs) if v is not None]
        no_speech = [float(v) for v in (getattr(s, "no_speech_prob", None) for s in segs) if v is not None]
        if all_chunks_echoed or is_prompt_echo(prompt, text):
            self.last_reason = "prompt_echo"
            text = ""
            repeat_collapsed = lang_retry = False  # nothing survived, so nothing was applied
        elif (is_silence_hallucination(text, audio16, _mean(no_speech))
              and not self._keeps_dictated_phrase(text, _mean(logprobs), audio16,
                                                  _mean(no_speech))):
            # A subtitle outro ("Thank you for watching.") written over a click and silence.
            # Same treatment as an echo: empty, so neither the Mac nor the server pastes it.
            # One narrow rescue (`guards.keeps_dictated_phrase`): a quiet, confident short
            # "Thank you." is kept. Outros and longer near-silent clips still blank.
            self.last_reason = "silence_phrase"
            text = ""
            repeat_collapsed = lang_retry = False
        elif not text and foreign_dropped:
            # Every word was in a third script: nothing left worth pasting.
            self.last_reason = "foreign_script"
        return Transcript(text=text, language=out_language or language,
                          duration_s=duration, backend=self.name,
                          avg_logprob=_mean(logprobs), no_speech_prob=_mean(no_speech),
                          repeat_collapsed=repeat_collapsed, lang_retry=lang_retry,
                          edge_phrases_dropped=edge_dropped, foreign_dropped=foreign_dropped)

    def _keeps_dictated_phrase(self, text: str, mean_logprob: float | None, audio16: np.ndarray,
                               mean_no_speech: float | None = None) -> bool:
        """True when the stock phrase over a mostly silent clip is kept (see
        `guards.keeps_dictated_phrase`), with this backend's `whole_clip_doubt_logprob`. It uses
        the same mean no_speech_prob as `is_silence_hallucination` (one 30 s window, so mean
        equals max here)."""
        return keeps_dictated_phrase(text, audio16, mean_logprob, mean_no_speech,
                                     self.whole_clip_doubt_logprob)

    def _transcribe_whole(self, audio16: np.ndarray, language: str, prompt: str,
                          vad_filter: bool):
        """One decode over the whole clip: the original, still-default path for anything
        short enough, for a caller that asked for `language="en"`, for a caller that turned
        the VAD off (`vad_filter=False`), or for a long clip the VAD found no usable speech
        to chunk."""
        # `or None`: an empty string would reach the model as a single space token.
        return self._decode(audio16, language=None if language == "auto" else language,
                            prompt=prompt or None, vad_filter=vad_filter)

    # The two calls below are the whole of the model-specific surface. Everything else in this
    # class (chunking, the guards, the English retry, the language vote) is shared with the
    # whisper.cpp backend (stt/whispercpp.py), which overrides only these hooks.

    def _rule_device(self) -> str:
        """The device string chunking and the English retry judge their GPU-only rules by:
        "cuda" or "cuda:N" counts as a GPU, anything else does not (see chunking.should_chunk)."""
        return self.device

    def _decode(self, audio16: np.ndarray, *, language: str | None, prompt: str | None,
                vad_filter: bool, chunk: bool = False, abort: Callable[[], bool] | None = None):
        """One decode: `(segments, detected language)`. `language=None` lets the model pick.
        Segments carry `text`, `start`, `end` (seconds on `audio16`'s own timeline) and, when
        the model has them, `avg_logprob` and `no_speech_prob`. `chunk` marks one piece of a
        chunked dictation, which takes the tighter hallucination thresholds. `abort` is not
        asked here: faster-whisper decodes a chunk in one window it cannot stop part way, so
        a piece no longer wanted is decoded to the end and dropped by the caller."""
        kwargs = dict(
            language=language,
            initial_prompt=prompt,
            beam_size=self.beam_size,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
        )
        if chunk:
            kwargs.update(compression_ratio_threshold=CHUNK_COMPRESSION_RATIO_THRESHOLD,
                          no_speech_threshold=CHUNK_NO_SPEECH_THRESHOLD)
        if not self.fallback_ladder:
            kwargs["temperature"] = 0.0   # one value: no fallback, so nothing is sampled
        segments, info = self._get_model().transcribe(audio16, **kwargs)
        return list(segments), getattr(info, "language", None)

    def _language_probs(self, audio16: np.ndarray, vad_filter: bool = False) -> dict:
        """Language probabilities for `audio16` (`{"hi": 0.9, "en": 0.04, ...}`)."""
        extra = {"vad_filter": True} if vad_filter else {}
        _, _, all_probs = self._get_model().detect_language(audio16, **extra)
        return dict(all_probs)

    def _english_retry(self, audio16: np.ndarray, duration: float, language: str, prompt: str,
                       text: str):
        """One English re-decode of a short clip that came out as Devanagari gibberish.

        Under a forced `hi`, short English ("Shall I merge the PR?") is sometimes written in
        Devanagari ("शेले मोज़ दो पियार।"), and the Devanagari words in the prompt make it more
        likely. Language detection cannot choose the language up front: it often finds neither
        Hindi nor English in a short clip. So this is a retry, not a selector, and only for a clip
        that detection is clear about. Short English that it cannot place stays in Devanagari: on
        the first clips of this kind, read with large-v3, p(en) was as low as p(hi). But that is
        what much short Hindi looks like to it as well.

        Only when all of these hold: the model runs on CUDA (the rule was measured
        there; the Mac's CPU fallback keeps the collapse but not the retry), the
        caller forced `hi` (an explicit `en` or `auto` is left alone), the clip is at most
        ENGLISH_RETRY_MAX_S long, the text is all-Devanagari (a mixed-script output such as
        "या much better." is left alone: extending the trigger to it also flipped a deliberate
        Hinglish clip) with at least ENGLISH_RETRY_MIN_WORDS different words and none of the most
        common Hindi ones, and VAD-filtered detection puts p(en) above
        ENGLISH_RETRY_P_ENGLISH_ABOVE. The text settles most clips without detection, which is one
        more pass over the sound. The decode then runs once with `language="en"` and the prompt
        with its Devanagari words removed. The caller only reaches this with the VAD on.

        Returns `(segments, text, repeat_collapsed)` for an accepted retry, else None, in which
        case the caller keeps the original. A retry is refused when it is empty, has no Latin
        letter, or is the prompt handed back (`guards.retry_echoes_prompt`: what a decoder does
        when it finds little speech and only the prompt for context). Any non-fatal error is a
        refused retry: the original text is still a transcript. A fatal GPU error is
        re-raised, because the server must see it to replace the process."""
        if not _CUDA_DEVICE.match(self._rule_device()):
            return None
        if language != "hi" or duration > ENGLISH_RETRY_MAX_S:
            return None
        if (not all_devanagari(text) or len(set(devanagari_words(text))) < ENGLISH_RETRY_MIN_WORDS
                or has_common_hindi_word(text) or is_prompt_echo(prompt, text)):
            return None
        retry_prompt = latin_only_prompt(prompt)
        try:
            probs = self._language_probs(audio16, vad_filter=True)
            if not float(probs.get("en", 0.0)) > ENGLISH_RETRY_P_ENGLISH_ABOVE:   # nan is no English
                return None
            segs, _ = self._decode(
                audio16,
                language="en",
                # An empty string would reach the model as a single space token.
                prompt=retry_prompt or None,
                vad_filter=True,
            )
        except Exception as e:  # noqa: BLE001 - a best-effort repair must not lose the clip
            if is_fatal_gpu_error(e):
                raise
            if not self._retry_failure_logged:
                self._retry_failure_logged = True
                # The type name only: a message can carry anything the model saw.
                print(f"whole-clip English retry failed ({type(e).__name__}); "
                      f"keeping the original text until this clears",
                      file=sys.stderr, flush=True)
            return None
        retried = " ".join(seg.text.strip() for seg in segs if seg.text.strip())
        retried, collapsed = collapse_repeat(retried)
        if not retried or not has_latin(retried):
            return None
        if retry_echoes_prompt(retried, retry_prompt, prompt):
            return None
        return segs, retried, collapsed

    def _detect_hi_or_en(self, piece: np.ndarray) -> str:
        """Constrain a chunk's language pick to Hindi or English: the only two settings the
        caller's forced modes ("hi", "auto") ever mean here. Whisper's own language detection
        is unconstrained across the ~99 languages it knows, and on a short or accented chunk
        can land on a close relative instead of the right one -- Urdu (Perso-Arabic script) for
        Hindi, or English for a Hindi-heavy chunk it then romanizes or translates rather than
        transcribes. Argmax over just the two real candidates costs one extra mel-spectrogram
        extraction and a separate `detect_language` call versus the unconstrained per-chunk
        auto-detect design measured in the experiment (that design's own `language=None`
        already made whisper detect a language internally as part of one `transcribe()` call,
        so this does not add an extra encoder pass on top of it); versus `chunk_language ==
        "configured"`, which skips detection entirely, it does cost one real encoder pass more.

        Falls back to "hi" (the existing Hinglish bias) if detection itself raises: a broken
        detector must not lose the chunk. The first such failure is logged (once, not once per
        chunk, so a broken detector for the rest of the process's life prints one line, not
        one per dictation); the fallback keeps every later chunk working either way."""
        try:
            probs = self._language_probs(piece)
        except Exception as e:  # noqa: BLE001 - detection is a means to a language pick, not a gate
            if not self._detect_language_failure_logged:
                self._detect_language_failure_logged = True
                print(f"detect_language failed ({type(e).__name__}); "
                     f"chunked long dictations default to hi until this clears",
                     file=sys.stderr, flush=True)
            return "hi"
        return "hi" if probs.get("hi", 0.0) >= probs.get("en", 0.0) else "en"

    def _transcribe_chunked(self, audio16: np.ndarray, chunks: list, language: str, prompt: str,
                            reuse: PieceReuse | None = None):
        """Decode each chunk (`chunking.get_chunks`) on its own. By default (`chunk_language ==
        "auto"`) each chunk is constrained to whichever of Hindi or English it actually is
        (`_detect_hi_or_en`) instead of the one forced language the whole clip would otherwise
        get; see chunking.py for why this is the fix for the long-dictation English-tail-turns-
        to-Devanagari-garbage failure. `chunk_language == "configured"` keeps the caller's own
        `language` on every chunk instead, for a setup that would rather keep the chunking
        latency and hallucination benefits without the per-chunk language pick.

        A chunk that only echoes the prompt (whisper's usual near-silence failure, now scoped
        to a much smaller window) is dropped on its own rather than blanking the whole
        transcript; `all_chunks_echoed` is True only when every chunk that said anything at all
        turned out to be an echo, which is the caller's signal to report `prompt_echo` instead
        of a merely short result.

        Returns `(segs, language, all_chunks_echoed, pieces, repeat_collapsed, edge_dropped)`:
        `edge_dropped` counts stock-phrase segments dropped from a chunk's edges
        (`guards.drop_edge_stock_phrases`), and `pieces` is the
        text of each surviving chunk with a doubled block collapsed (`guards.collapse_repeat`),
        and is what the caller joins, while `segs` still carries every segment for the logprob
        and no-speech averages."""
        segs = []
        pieces: list[str] = []
        repeat_collapsed = False
        edge_dropped = 0
        weighted_languages: list[tuple[str | None, float]] = []
        any_content = False
        any_survived = False
        for chunk in chunks:
            audio = audio16[chunk.start:chunk.end]
            if reuse is None:
                chunk_language = self.piece_language(audio, language)
            else:
                chunk_language = reuse.chunk_language(
                    chunk, functools.partial(self.piece_language, audio, language))
            result = reuse.lookup(chunk, audio, chunk_language) if reuse is not None else None
            if result is None:
                result = self.decode_piece(audio, chunk_language, prompt)
                if reuse is not None:
                    reuse.decoded(chunk, audio, chunk_language, result)
            if not result.text:
                continue
            any_content = True
            if result.echoed:
                continue  # this one chunk echoed the prompt; the rest of the clip still counts
            any_survived = True
            edge_dropped += result.edge_dropped
            segs.extend(result.segs)
            pieces.append(result.text)
            repeat_collapsed = repeat_collapsed or result.collapsed
            weighted_languages.append((result.language, (chunk.end - chunk.start) / WHISPER_SR))
        all_chunks_echoed = any_content and not any_survived
        return (segs, majority_language(weighted_languages), all_chunks_echoed, pieces,
                repeat_collapsed, edge_dropped)

    def piece_language(self, piece: np.ndarray, language: str) -> str | None:
        """The language one chunk is decoded with: Hindi or English by detection
        (`chunk_language == "auto"`), else the caller's own `language` (None for "auto": the
        model picks)."""
        if self.chunk_language == "auto":
            return self._detect_hi_or_en(piece)
        return None if language == "auto" else language

    def live_piece_language(self, piece: np.ndarray, language: str,
                            abort: Callable[[], bool] | None = None) -> str | None:
        """The chunk language transcribe-while-talking decodes `piece` in before key-up: with
        `chunk_language == "auto"`, Hindi or English, found on the background thread
        (`_live_detect`); else the caller's own `language`, as `piece_language` gives it (None
        for "auto", where the background decodes nothing: see `live_ready`). A piece decoded
        early is used only where key-up's own detection picks the same. `abort` as for
        `decode_piece`."""
        if self.chunk_language == "auto":
            return self._live_detect(piece, abort)
        return None if language == "auto" else language

    def _live_detect(self, piece: np.ndarray, abort: Callable[[], bool] | None = None) -> str:
        """Hindi or English for a piece decoded before key-up, on the background thread. Here the
        vote key-up takes (`_detect_hi_or_en`): faster-whisper's `detect_language` lets go of
        Python's GIL while it runs, so it does not hold up the audio callback (measured: the
        ticker of scripts/live_parity.py was no later during it than during a decode). It cannot
        be stopped part way, so `abort` is not asked. whisper.cpp's binding keeps the GIL through
        its detection, so the whisper.cpp transcriber finds the language another way."""
        return self._detect_hi_or_en(piece)

    def decode_piece(self, piece: np.ndarray, chunk_language: str | None, prompt: str,
                     abort: Callable[[], bool] | None = None) -> Piece:
        """One chunk of a chunked dictation (see `_transcribe_chunked`), decoded in
        `chunk_language` (`piece_language`): the decode, the edge stock-phrase drop, the repeat
        collapse and the echo check, on `piece` alone. transcribe-while-talking calls it on a
        background thread for a chunk that is already finished while the user is still speaking;
        it touches no state a dictation in flight reads (`last_reason` is left alone).

        `abort` (that background thread only) says when the piece is no longer wanted. A backend
        that can stop a decode part way asks it while decoding (whisper.cpp); once it says True
        the call ends with `DecodeAborted` instead of a piece."""
        extra = {"abort": abort} if abort is not None else {}
        chunk_segments, info_language = self._decode(
            piece,
            language=chunk_language,
            prompt=prompt,
            # get_chunks already found the speech boundaries; re-running VAD on a chunk
            # that may itself contain a short internal silence (two merged VAD spans, up to
            # MAX_MERGE_GAP_S apart) would just waste time re-finding what it already knows.
            vad_filter=False,
            chunk=True,
            **extra,
        )
        if abort is not None and abort():
            raise DecodeAborted()
        # Segment times here are relative to this chunk, so judged against `piece`.
        chunk_segs, chunk_edge = drop_edge_stock_phrases(chunk_segments, piece)
        chunk_text = " ".join(s.text.strip() for s in chunk_segs if s.text.strip())
        if not chunk_text:
            return Piece((), "", None, edge_dropped=chunk_edge)
        # Per chunk, never across chunks: a chunk is decoded on its own, so it can double
        # on its own (the whole-clip failure, same shape), while two neighbouring chunks
        # that say similar things are two real utterances.
        chunk_text, chunk_collapsed = collapse_repeat(chunk_text)
        # chunk_language itself, when set (the usual case): whisper was told exactly what
        # to decode as. Falls back to what whisper itself reported only for "configured"
        # mode with the caller's own language set to "auto" (chunk_language is then None,
        # an unconstrained per-chunk pick this class never chooses on its own).
        return Piece(tuple(chunk_segs), chunk_text, chunk_language or info_language,
                     collapsed=chunk_collapsed, edge_dropped=chunk_edge,
                     echoed=is_prompt_echo(prompt, chunk_text))

    def live_ready(self, language: str) -> bool:
        """True when a dictation in `language` that runs long enough would take the chunked path
        here and a piece can be decoded before key-up, so decoding finished chunks while the user
        speaks can pay off. Not with `chunk_language == "configured"` and `language == "auto"`,
        where key-up leaves each chunk's language to the model's own pick. Never loads the model:
        before warm-up has loaded it the answer is False."""
        if self._model is None or (self.chunk_language != "auto" and language == "auto"):
            return False
        return should_chunk(CHUNK_THRESHOLD_S, True, language, self._rule_device())

    def probe(self) -> None:
        """Half a second of low-level noise with VAD off, so the encoder and a few decoder
        steps actually run. Silence with VAD on (the old warm-up) is filtered down to zero
        content frames before the encoder ever sees it: a "ready" that never touched the GPU
        (a known readiness gap).

        A dedicated path, not `transcribe`: whisper hallucinates on noise and, left alone,
        decodes to its token limit and, through the temperature fallback ladder, re-decodes it
        several times: 4.1-4.7 s on the server while the watchdog held the GPU lock (every 30 s, so
        a request landing in that window waited out `busy_timeout_s` and got 503
        `server_busy`). So the decode is capped at PROBE_MAX_NEW_TOKENS, with one
        temperature (no fallback ladder), greedy search and no timestamps. The output is
        thrown away; none of the request path's guards, English retry or collapse apply.

        The segment generator is lazy: the encoder and decoder only run as it is consumed,
        so it is drained here. Errors (a CUDA fault above all, which `classify_gpu_error`
        must see) propagate; an empty result is not an error, since noise may yield no text."""
        noise = np.random.default_rng(0).normal(0, 0.01, WHISPER_SR // 2).astype(np.float32)
        segments, _ = self._get_model().transcribe(
            noise,
            language="hi",          # fixed: no language-detection pass
            beam_size=1,
            temperature=0.0,        # a single value, so no temperature fallback re-decodes
            vad_filter=False,
            without_timestamps=True,
            condition_on_previous_text=False,
            max_new_tokens=PROBE_MAX_NEW_TOKENS,
        )
        for _ in segments:
            pass

    def warmup(self) -> float:
        t0 = time.perf_counter()
        self.probe()
        return time.perf_counter() - t0
