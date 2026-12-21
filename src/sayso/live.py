"""Transcribe while talking: decode the finished pieces of a long dictation while the key is still
held, so the wait after key-up is mostly the last piece.

A dictation of 20 s or more in Hindi or auto is already split at real pauses and each piece is
decoded on its own (`stt/chunking.py`, `WhisperLocalTranscriber._transcribe_chunked`), with no
context carried from one piece to the next. So a piece that is finished before the key comes up
can be decoded early and give exactly the result the key-up decode would give.

How it stays exact:

- While recording, a single background thread (`LiveDecoder`, low priority) reads the audio so
  far from the recorder (`Recorder.blocks_since`, which holds the recorder's lock only to copy a
  list), runs the same voice detection, and decodes the chunks that more audio can no longer move
  (`chunking.settled_chunks`), one at a time, with the same per-piece code the key-up path runs
  (`WhisperLocalTranscriber.decode_piece`). Nothing is written to disk.
- The background never runs a language detection: whisper.cpp's binding keeps Python's GIL
  through it (and through the mel step before it), which would hold up the audio callback for the
  length of an encoder pass. With `stt.chunk_language = "auto"` it decodes a piece as Hindi
  (`WhisperLocalTranscriber.live_language`), the language most Hinglish pieces come out in.
- At key-up the normal `transcribe` runs on the whole clip, with its normal segmentation and its
  per-chunk language detection. A piece decoded early is used only for a chunk with exactly the
  same start and end, whose audio has the same digest, whose detected language is the one the
  piece was decoded in, with the same language setting and prompt. Every other chunk is decoded
  then, as today. Every guard runs on the joined text as today.
- When anything is uncertain the background pieces are thrown away and those chunks are decoded
  at key-up too, which is today's full decode: a background piece whose boundaries no longer match
  a final chunk it overlaps (`boundary_moved`), a guard that fired on a background piece or on the
  joined text (`guard`), or a language change between a background piece and its neighbour
  (`language_switch`).
- Esc (or any other end of the recording without a transcript) throws the background work away at
  once. A decode already running on the model cannot be cut short; its result is dropped.

Only the timings and the counts go to history (`rec["live"]`, `latency_ms.live_wait`), never text.

Off by default (`stt.transcribe_while_talking`). It assumes a piece decodes to the same text
whenever it is decoded, and that the background thread does not hold up the audio callback; both
are measured on a real model by `scripts/live_parity.py` before the default may change.
"""
from __future__ import annotations

import ctypes
import hashlib
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .stt.base import WHISPER_SR
from .stt.chunking import CHUNK_THRESHOLD_S, Chunk, settled_chunks
from .stt.whisper_local import Piece

# How often the background thread looks at the recording again when it has nothing to decode.
PLAN_EVERY_S = 1.0
# Most pieces one dictation may decode in the background. The 120 s cap at the 25 s chunk size
# is five; many short pieces split by long pauses stay well under this too.
MAX_PIECES = 32
# Longest key-up waits for a background decode still running before it goes on regardless (the
# key-up decode would then wait for the model's own lock instead).
FINISH_WAIT_S = 30.0
# macOS quality-of-service class for the background thread: utility, under the default class of
# the threads that record, handle keys and decode at key-up.
QOS_CLASS_UTILITY = 0x11

# Why a dictation fell back to deciding every chunk at key-up. Short words, never text.
NOT_CHUNKED = "not_chunked"
BOUNDARY_MOVED = "boundary_moved"
GUARD = "guard"
LANGUAGE_SWITCH = "language_switch"
SETTING_CHANGED = "setting_changed"


def lower_thread_priority() -> None:
    """Ask macOS to run the calling thread at utility quality of service. Best effort: anywhere
    else, or if the call is missing, nothing happens."""
    if sys.platform != "darwin":
        return
    try:
        fn = ctypes.CDLL("/usr/lib/libSystem.B.dylib").pthread_set_qos_class_self_np
        fn.argtypes = [ctypes.c_uint, ctypes.c_int]
        fn.restype = ctypes.c_int
        fn(QOS_CLASS_UTILITY, 0)
    except Exception:
        pass


def audio_digest(audio: np.ndarray) -> bytes:
    """A digest of the exact samples of a piece, so a piece decoded early is used only for the
    same audio."""
    data = np.ascontiguousarray(audio, dtype=np.float32)
    return hashlib.blake2b(data.data, digest_size=16).digest()


@dataclass(frozen=True)
class LiveStats:
    """What one dictation's transcribe-while-talking did. Numbers and short reason words only."""
    reused: int = 0        # final chunks taken from the background
    decoded: int = 0       # chunk decodes run at key-up
    background: int = 0    # pieces decoded during the recording
    fallback: str = ""     # "" or why the background pieces were not used
    wait_ms: int = 0       # key-up's wait for a background decode still running
    failed: bool = False   # a background decode raised; key-up decoded the rest

    def record(self) -> dict:
        return {"reused": self.reused, "decoded": self.decoded, "background": self.background,
                "fallback": self.fallback, "failed": self.failed}


class PieceCache:
    """The pieces decoded for one dictation, keyed by chunk boundaries, and the reuse decision
    `WhisperLocalTranscriber.transcribe(reuse=...)` asks about at key-up."""

    def __init__(self, language: str, prompt: str) -> None:
        self.language, self.prompt = language, prompt
        # (start, end) -> (digest, chunk language, piece). `background` is filled during the
        # recording, `fresh` at key-up, so a second pass (the fallback) never decodes a chunk
        # twice at key-up.
        self.background: dict[tuple[int, int], tuple[bytes, str | None, Piece]] = {}
        self.fresh: dict[tuple[int, int], tuple[bytes, str | None, Piece]] = {}
        self.use_background = True
        self.fallback = ""
        self.chunked = False
        self.decodes = 0
        # The final chunks of the last pass, in order: (chunk, piece, from the background).
        self.final: list[tuple[Chunk, Piece, bool]] = []

    # ---- the PieceReuse protocol -------------------------------------------------------------

    def begin(self, chunks: list[Chunk], language: str, prompt: str) -> None:
        self.chunked = True
        self.final = []
        if not self.use_background or not self.background:
            return
        if language != self.language or prompt != self.prompt:
            self._drop(SETTING_CHANGED)
            return
        keys = {(c.start, c.end) for c in chunks}
        for (start, end), (_, _, piece) in self.background.items():
            if (start, end) in keys:
                if piece.echoed or piece.collapsed or piece.edge_dropped:
                    self._drop(GUARD)
                    return
            elif any(start < c.end and c.start < end for c in chunks):
                self._drop(BOUNDARY_MOVED)
                return

    def lookup(self, chunk: Chunk, audio: np.ndarray, chunk_language: str | None) -> Piece | None:
        """A piece decoded earlier for this chunk, from this audio, in the language key-up chose
        for it; else None (decode it now)."""
        key = (chunk.start, chunk.end)
        found, from_background = self.fresh.get(key), False
        if found is None and self.use_background:
            found, from_background = self.background.get(key), True
        if found is None:
            return None
        digest, language, piece = found
        if language != chunk_language or digest != audio_digest(audio):
            return None
        self.final.append((chunk, piece, from_background))
        return piece

    def decoded(self, chunk: Chunk, audio: np.ndarray, chunk_language: str | None,
                piece: Piece) -> None:
        self.decodes += 1
        self.fresh[(chunk.start, chunk.end)] = (audio_digest(audio), chunk_language, piece)
        self.final.append((chunk, piece, False))

    # ---- the decision after a pass ----------------------------------------------------------

    @property
    def reused(self) -> int:
        return sum(1 for _, _, from_background in self.final if from_background)

    def language_switch(self) -> bool:
        """True when a piece from the background sits next to a piece in another language."""
        langs = [(piece.language if piece.text else None, bg) for _, piece, bg in self.final]
        for i, (lang, bg) in enumerate(langs):
            if not bg or lang is None:
                continue
            for j in (i - 1, i + 1):
                if 0 <= j < len(langs) and langs[j][0] is not None and langs[j][0] != lang:
                    return True
        return False

    def _drop(self, reason: str) -> None:
        self.use_background = False
        self.fallback = self.fallback or reason


def flagged(transcript, transcriber) -> bool:
    """True when a guard changed or blanked the joined text: the case where a piece decoded early
    is least worth trusting."""
    return bool(getattr(transcriber, "last_reason", "") or transcript.foreign_dropped
                or transcript.repeat_collapsed or transcript.edge_phrases_dropped
                or transcript.lang_retry)


class LiveTake:
    """One dictation's background work. Made by `LiveDecoder.begin`; ended by exactly one of
    `cancel` (any thread, never waits) or `finish` (the pipeline thread, at key-up)."""

    def __init__(self, owner: LiveDecoder, source: Callable[[int], tuple[int, list]],
                 language: str, prompt: str, rec_take: int, blocks: list,
                 piece_language: str | None = "hi") -> None:
        self._owner = owner
        self._source = source
        self.language, self.prompt = language, prompt
        # The chunk language background pieces are decoded with (`live_language`); key-up uses a
        # piece only when its own detection picks the same.
        self.piece_language = piece_language
        self.cache = PieceCache(language, prompt)
        self.wake = threading.Event()
        # All below are changed under the owner's condition, except the audio, which only the
        # background thread touches until the take has stopped.
        self.stopping = False
        self.cancelled = False
        self.busy = False
        self.done = False
        self.failed = False
        # Set once key-up has stopped waiting: from then on key-up reads the cache, so a decode
        # that outlived the wait is not written into it.
        self.sealed = False
        self.background = 0
        self._rec_take = rec_take
        self._blocks: list[np.ndarray] = list(blocks)
        self._samples = sum(len(b) for b in self._blocks)
        self._planned_at = -1
        self._tried: set[tuple[int, int]] = set()
        self._pending: list[tuple[Chunk, np.ndarray]] = []

    def cancel(self) -> None:
        """Throw the background work away. Returns at once, whatever the background thread is
        doing; a decode already running finishes on its own and its result is dropped."""
        with self._owner._cv:
            self.stopping = self.cancelled = True
            self.cache.background.clear()
            self._owner._release(self)
        self.wake.set()

    def finish(self, audio: np.ndarray, sample_rate: int, transcriber):
        """At key-up, on the pipeline thread: stop the background work, then transcribe the whole
        clip with the pieces that still match. Returns `(transcript, LiveStats)`."""
        owner = self._owner
        t0 = owner.clock()
        with owner._cv:
            self.stopping = True
            self.wake.set()
            owner._release(self)
            owner._cv.wait_for(lambda: not self.busy, timeout=owner.finish_wait_s)
            self.sealed = True
        wait_ms = int((owner.clock() - t0) * 1000)
        cache = self.cache
        transcript = transcriber.transcribe(audio, sample_rate, self.language, reuse=cache)
        redo = ""
        if cache.reused:
            if flagged(transcript, transcriber):
                redo = GUARD
            elif cache.language_switch():
                redo = LANGUAGE_SWITCH
        if redo:
            # Today's full decode: every chunk as decoded at key-up. The chunks already decoded at
            # key-up in the first pass are the same decode, so they are not run twice.
            cache._drop(redo)
            transcript = transcriber.transcribe(audio, sample_rate, self.language, reuse=cache)
        fallback = cache.fallback or ("" if cache.chunked else NOT_CHUNKED)
        stats = LiveStats(reused=cache.reused, decoded=cache.decodes, background=self.background,
                          fallback=fallback, wait_ms=wait_ms, failed=self.failed)
        return transcript, stats

    # ---- the background thread's side --------------------------------------------------------

    def _next_job(self) -> tuple[Chunk, np.ndarray] | None:
        """The next settled chunk not yet tried, or None. Background thread only."""
        owner = self._owner
        if not self._pending:
            rec_take, new = self._source(len(self._blocks))
            if rec_take != self._rec_take:
                self.done = True   # a newer recording: this one is over
                return None
            self._blocks.extend(new)
            self._samples += sum(len(b) for b in new)
            if not self._samples or self._samples < owner.start_after_s * WHISPER_SR:
                return None
            if self._planned_at >= 0 and self._samples - self._planned_at < owner.plan_every_s * WHISPER_SR / 2:
                return None
            prefix = np.concatenate(self._blocks) if len(self._blocks) > 1 else self._blocks[0]
            self._planned_at = len(prefix)
            for chunk in owner.planner(prefix, WHISPER_SR):
                key = (chunk.start, chunk.end)
                if key in self._tried:
                    continue
                if len(self._tried) >= owner.max_pieces:
                    break
                self._tried.add(key)
                self._pending.append((chunk, prefix[chunk.start:chunk.end]))
        return self._pending.pop(0) if self._pending else None

    def _drop_audio(self) -> None:
        self._blocks, self._pending = [], []


class LiveDecoder:
    """The one background thread that decodes finished pieces for whichever dictation is being
    recorded. Owned by the session; `begin` at key-down, then the take's `cancel` or `finish`."""

    def __init__(self, transcriber, *, sample_rate: int = WHISPER_SR,
                 plan_every_s: float = PLAN_EVERY_S, start_after_s: float = CHUNK_THRESHOLD_S,
                 max_pieces: int = MAX_PIECES, finish_wait_s: float = FINISH_WAIT_S,
                 planner: Callable[[np.ndarray, int], list[Chunk]] = settled_chunks,
                 low_priority: Callable[[], None] = lower_thread_priority,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.transcriber = transcriber
        self.sample_rate = sample_rate
        self.plan_every_s = plan_every_s
        # Below the chunking threshold the key-up decode is one whole-clip call, so nothing
        # decoded early could be used: the background thread waits until the clip is that long.
        self.start_after_s = start_after_s
        self.max_pieces = max_pieces
        self.finish_wait_s = finish_wait_s
        self.planner = planner
        self.clock = clock
        self._low_priority = low_priority
        self._cv = threading.Condition()
        self._take: LiveTake | None = None
        self._thread: threading.Thread | None = None
        self._closed = False
        self._decoding = False

    def begin(self, source: Callable[[int], tuple[int, list]], language: str) -> LiveTake | None:
        """Start background work for the recording `source` reads (`Recorder.blocks_since`).
        None when it cannot pay off: another sample rate, a backend or language that never
        chunks, or a model that is not loaded yet. Cheap, and never blocks on the thread."""
        if self._closed or self.sample_rate != WHISPER_SR:
            return None
        ready = getattr(self.transcriber, "live_ready", None)
        if ready is None or not all(hasattr(self.transcriber, name)
                                    for name in ("decode_piece", "live_language")):
            return None
        try:
            if not ready(language):
                return None
        except Exception:
            return None
        rec_take, blocks = source(0)
        take = LiveTake(self, source, language, getattr(self.transcriber, "initial_prompt", ""),
                        rec_take, blocks, self.transcriber.live_language(language))
        with self._cv:
            old, self._take = self._take, take
            if old is not None and not old.stopping:
                old.stopping = old.cancelled = True
                old.wake.set()
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, name="sayso-live", daemon=True)
                self._thread.start()
            self._cv.notify_all()
        return take

    def close(self) -> None:
        with self._cv:
            self._closed = True
            take = self._take
            self._cv.notify_all()
        if take is not None:
            take.cancel()

    def _release(self, take: LiveTake) -> None:
        """Forget `take` once it has stopped, so its audio is freed as soon as the background
        thread lets go of it. Called under the condition."""
        if self._take is take:
            self._take = None
        self._cv.notify_all()

    @property
    def busy(self) -> bool:
        """True while a background decode is running, for any take (tests and the benchmark)."""
        return self._decoding

    def _loop(self) -> None:
        self._low_priority()
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or (
                    self._take is not None and not self._take.stopping and not self._take.done))
                if self._closed:
                    return
                take = self._take
            try:
                self._serve(take)
            except Exception:
                take.failed = True
            finally:
                # Whatever ended it, this thread is done with the take: let its audio go.
                take.done = True
                take._drop_audio()

    def _serve(self, take: LiveTake) -> None:
        while True:
            if not take._pending:
                take.wake.wait(self.plan_every_s)
            with self._cv:
                if take.stopping or take.done:
                    return
            if not self._step(take) and take.done:
                return

    def _step(self, take: LiveTake) -> bool:
        """Look at the recording once and decode at most one settled piece. True when a piece
        was decoded. The background thread's unit of work; tests call it directly."""
        job = take._next_job()
        if job is None:
            return False
        chunk, audio = job
        with self._cv:
            if take.stopping:
                return False
            take.busy = self._decoding = True
        piece = digest = None
        try:
            piece = self.transcriber.decode_piece(audio, take.piece_language, take.prompt)
            digest = audio_digest(audio)
        finally:
            with self._cv:
                kept = piece is not None and not take.cancelled and not take.sealed
                if piece is None:
                    take.failed = True   # it raised: key-up decodes this chunk itself
                if kept:
                    take.cache.background[(chunk.start, chunk.end)] = (
                        digest, take.piece_language, piece)
                    take.background += 1
                take.busy = self._decoding = False
                self._cv.notify_all()
        return kept


def make_live(cfg, transcriber) -> LiveDecoder | None:
    """The session's background decoder, or None when the setting is off or the transcriber
    cannot decode pieces on their own (the remote backend, a test double)."""
    if not getattr(cfg.stt, "transcribe_while_talking", False):
        return None
    if not all(hasattr(transcriber, name)
               for name in ("decode_piece", "live_ready", "live_language")):
        return None
    return LiveDecoder(transcriber, sample_rate=cfg.audio.sample_rate)
