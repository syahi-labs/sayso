"""Transcribe while talking: decode the finished pieces of a long dictation while the key is still
held, so the wait after key-up is mostly the last piece.

A dictation of 20 s or more in Hindi or auto is already split at real pauses and each piece is
decoded on its own (`stt/chunking.py`, `WhisperLocalTranscriber._transcribe_chunked`), with no
context carried from one piece to the next. So a piece that is finished before the key comes up
can be decoded early: the same decode, of the same audio with the same settings, that key-up
would run for it.

How it stays the same decode:

- While recording, a single background thread (`LiveDecoder`, low priority) reads the audio so
  far from the recorder (`Recorder.blocks_since`, which holds the recorder's lock only to copy a
  list), finds the chunks that more audio can no longer move (`chunking.SpeechTracker`: the same
  voice detection, run only over the audio that is new since its last look), and decodes them one
  at a time with the same per-piece code the key-up path runs
  (`WhisperLocalTranscriber.decode_piece`). Nothing is written to disk. It starts nothing before
  the voice detector has been loaded by the start-up warm-up: loading it holds Python's GIL.
- Before it decodes a piece, the background finds the piece's language as key-up will, and
  decodes it in that language (`WhisperLocalTranscriber.live_piece_language`). With
  `stt.chunk_language = "auto"` that is Hindi or English. On faster-whisper it is key-up's own
  vote, whose detection lets go of the GIL. On whisper.cpp it is the language whisper.cpp ranks
  first, found inside its decode call (`PyWhisperCppEngine.top_language`), because the call
  key-up's vote uses keeps the GIL through the mel step and an encoder pass, which would hold up
  the audio callback; a third language ranked first, or none, is decoded as Hindi. Where
  whisper.cpp ranks Hindi or English first, key-up's vote picks the same.
- At key-up the normal `transcribe` runs on the whole clip, with the transcriber and the language
  setting of that moment, its own voice detection and its own per-chunk language detection. A
  background piece is used only for a chunk with exactly the same start and end, whose audio has
  the same digest and whose detected language is the one the piece was decoded in, when the
  transcriber, the language setting and the prompt are still the ones the recording started with,
  when no guard changed that piece on its own (a prompt echo, a repeat collapse, a stock phrase
  at its edge, a word in a third script), and when the piece has text. Every other chunk is
  decoded at key-up, as today, and every guard runs on the joined text as today.
- A background piece that is not used is said why, in `fallback` (the first reason seen):
  `setting_changed`, `boundary_moved` (its audio is not exactly the audio of a final chunk),
  `guard`, `empty` (it came back without text: a decode that fails inside whisper.cpp is not
  reported by pywhispercpp and leaves the piece empty), or `other_language` (key-up detected
  another language in the chunk than the piece was decoded in: on whisper.cpp, after a third
  language came first and the piece was decoded as Hindi, or after a language step that failed).
  Its chunk is then decoded at key-up like any other.
- When a guard blanks the joined text (`last_reason`) and a background piece gave some of that
  text, those chunks are decoded again at key-up and the clip is joined again. The voice
  detection, the language detections and the chunks already decoded at key-up are kept from the
  first pass, so this costs no more than the same dictation with the setting off.
- At key-up the background's work on a piece (its language, then its decode) is waited for only
  when its chunk is one of the final chunks and nothing has ruled the background out; otherwise
  it is cut short. Esc, or any other end of the recording without a transcript, cuts it short at
  once. whisper.cpp stops a decode through its abort callback, after the encoder pass or decoder
  step it is in; a language detection ends after its encoder pass, and a piece whose take ended
  meanwhile is not decoded. faster-whisper cannot stop part way, so its decode runs on and the
  result is dropped, and key-up's own decodes wait for it to end, as the model runs one decode
  at a time. `latency_ms.live_wait` does not count that wait (it counts only a wait for a piece
  key-up could use); the time to the transcript does.

Only counts, timings and short reason words go to history (`rec["live"]`, `latency_ms.live_wait`),
never text. A dictation's pieces are let go when it ends, transcribed or not.

The same decode gives the same text only where decoding is repeatable, and Sayso's default
decoding is not: whisper.cpp's beam search draws its candidates at random (and one decoder's
random state runs on from one decode to the next, background decodes included), and on both
backends a decode that fails its checks is done again by sampling (the temperature fallback). A
piece decoded early is then another draw of the same decode, as a second run with the setting
off would be. So there is no promise of the same text, only of the same decode.

Off by default (`stt.transcribe_while_talking`) until `scripts/live_parity.py` has shown on a real
model that reuse is exact under repeatable decoding, that under the default decoding the
transcripts with the setting on are no farther from today's than today's are from each other,
beyond what chance explains, and that the background thread does not hold up the audio callback.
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
from .stt.chunking import CHUNK_THRESHOLD_S, Chunk, SpeechTracker, voice_detection_warm
from .stt.guards import drop_foreign_script
from .stt.whisper_local import Piece

# How often the background thread looks at the recording again when it has nothing to decode.
PLAN_EVERY_S = 1.0
# Most pieces one dictation may decode in the background. The 120 s cap at the 25 s chunk size
# is five; many short pieces split by long pauses stay well under this too.
MAX_PIECES = 32
# Longest key-up waits for the background's work on a piece it can use (the piece's language
# step, then its decode). Past it that work is cut short (or, where it cannot be, dropped) and
# key-up decodes that chunk itself.
FINISH_WAIT_S = 30.0
# macOS quality-of-service class for the background thread: utility, under the default class of
# the threads that record, handle keys and decode at key-up.
QOS_CLASS_UTILITY = 0x11
# The take's copy of the recording grows by at least this much at a time.
GROW_S = 30.0

# Why a background piece was not used. Short words, never text.
NOT_CHUNKED = "not_chunked"
SETTING_CHANGED = "setting_changed"
BOUNDARY_MOVED = "boundary_moved"
GUARD = "guard"
OTHER_LANGUAGE = "other_language"
EMPTY = "empty"

# Why none of this can be done with the settings, or the speech, in use (`ruled_out_by`).
SERVER = "server"
LANGUAGE = "language"
AUDIO = "audio"
LENGTH = "length"
GRAPHICS = "graphics"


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
    except Exception:  # noqa: BLE001, S110 - a priority hint only: the thread works without it
        pass


def audio_digest(audio: np.ndarray) -> bytes:
    """A digest of the exact samples of a piece, so a piece decoded early is used only for the
    same audio."""
    data = np.ascontiguousarray(audio, dtype=np.float32)
    return hashlib.blake2b(data.data, digest_size=16).digest()


def decodes_pieces(transcriber) -> bool:
    """True when `transcriber` can find a chunk's language and decode it on its own (the local
    backends); not the remote backend or a test double."""
    return all(hasattr(transcriber, name)
               for name in ("decode_piece", "live_ready", "live_piece_language"))


def guard_changed(piece: Piece) -> bool:
    """True when a guard changed this piece on its own: the prompt handed back, a repeat
    collapsed, a stock phrase dropped at an edge, or a word in a third script (which the joined
    text would drop). Such a piece decoded early is not used: key-up decodes its chunk, so the
    guard acts on a key-up decode, as today."""
    return bool(piece.echoed or piece.collapsed or piece.edge_dropped
                or drop_foreign_script(piece.text)[1])


@dataclass(frozen=True)
class LiveStats:
    """What one dictation's transcribe-while-talking did. Numbers and short reason words only."""
    reused: int = 0          # final chunks taken from the background
    decoded: int = 0         # chunk decodes run at key-up
    background: int = 0      # pieces decoded during the recording
    chunks: int = 0          # final chunks at key-up; 0 when the clip was not split
    fallback: str = ""       # "" or the first reason a background piece was not used
    wait_ms: int = 0         # key-up's wait for a piece's language step or decode
    wait_unused: bool = False   # key-up waited for a piece and then did not use it
    plan_ms_max: int = 0     # background CPU time of the longest look for finished pieces
    plan_ms_total: int = 0   # and of all of them
    failed: bool = False     # a background decode raised; key-up decoded the rest

    @property
    def worked(self) -> bool:
        """True when there is anything to record: key-up split the clip, or the background
        looked at the recording, decoded a piece or failed. Never for a dictation under the
        chunking threshold, which the background does not touch."""
        return bool(self.chunks or self.background or self.failed or self.plan_ms_total)

    def record(self) -> dict:
        return {"reused": self.reused, "decoded": self.decoded, "background": self.background,
                "chunks": self.chunks, "fallback": self.fallback, "failed": self.failed,
                "wait_unused": self.wait_unused, "plan_ms_max": self.plan_ms_max,
                "plan_ms_total": self.plan_ms_total}


class PieceCache:
    """One dictation's pieces, decoded in the background or at key-up, keyed by chunk boundaries,
    and the answers `WhisperLocalTranscriber.transcribe(reuse=...)` asks for at key-up (the
    `PieceReuse` protocol)."""

    def __init__(self, language: str, prompt: str,
                 settle: Callable[[list[Chunk] | None], None] = lambda chunks: None) -> None:
        self.language, self.prompt = language, prompt
        # Called first thing at key-up with the final chunks (`LiveTake._settle`): after it
        # returns, the background thread writes nothing more here.
        self._settle = settle
        # (start, end) -> (digest, chunk language, piece), filled by the background thread.
        self.background: dict[tuple[int, int], tuple[bytes, str | None, Piece]] = {}
        # (start, end) -> (chunk language, piece) decoded at key-up, kept for the second pass.
        self.fresh: dict[tuple[int, int], tuple[str | None, Piece]] = {}
        self.use_background = True
        self.fallback = ""
        self.chunked = False
        self.chunk_count = 0
        self.decodes = 0
        # The final chunks of the last pass, in order: (chunk, piece, from the background).
        self.final: list[tuple[Chunk, Piece, bool]] = []
        # For scripts/live_parity.py only: told about each background piece used, with its chunk
        # and language, so the benchmark can decode the chunk again and compare. None in the app.
        self.on_reuse: Callable[[Chunk, str | None, Piece], None] | None = None
        self._unused: set[tuple[int, int]] = set()
        # Kept from the first pass for the second (`replay`): the clip, its chunks, and the
        # language each chunk was detected as.
        self._replay = False
        self._clip: np.ndarray | None = None
        self._chunks: list[Chunk] | None = None
        self._languages: dict[tuple[int, int], str | None] = {}

    # ---- the PieceReuse protocol -------------------------------------------------------------

    def plan(self, audio16: np.ndarray) -> list[Chunk] | None:
        if self._replay and self._chunks is not None and self._clip is not None \
                and np.array_equal(audio16, self._clip):
            return list(self._chunks)
        self._clip = audio16
        return None

    def begin(self, chunks: list[Chunk], language: str, prompt: str) -> None:
        self._settle(chunks)
        self.chunked = bool(chunks)
        self.chunk_count = len(chunks)
        self.final = []
        self._chunks = list(chunks)
        if self._replay or not self.use_background:
            return
        if not chunks:
            self.drop_all(NOT_CHUNKED)   # no speech found: the clip is decoded whole, as today
            return
        if language != self.language or prompt != self.prompt:
            self.drop_all(SETTING_CHANGED)
            return
        keys = {(c.start, c.end) for c in chunks}
        for key, (_, _, piece) in self.background.items():
            if key not in keys:
                self._set_aside(key, BOUNDARY_MOVED)
            elif guard_changed(piece):
                self._set_aside(key, GUARD)
            elif not piece.text.strip():
                # A decode that fails inside whisper.cpp is not reported by pywhispercpp: the
                # piece comes back empty. Key-up has the chunk's audio and decodes it itself.
                self._set_aside(key, EMPTY)

    def chunk_language(self, chunk: Chunk, detect: Callable[[], str | None]) -> str | None:
        key = (chunk.start, chunk.end)
        if self._replay and key in self._languages:
            return self._languages[key]
        found = detect()
        self._languages[key] = found
        return found

    def lookup(self, chunk: Chunk, audio: np.ndarray, chunk_language: str | None) -> Piece | None:
        """A piece decoded earlier for this chunk, from this audio, in the language key-up chose
        for it; else None (decode it now)."""
        key = (chunk.start, chunk.end)
        if self._replay:
            kept = self.fresh.get(key)
            if kept is None or kept[0] != chunk_language:
                return None
            self.final.append((chunk, kept[1], False))
            return kept[1]
        if not self.use_background or key in self._unused or key not in self.background:
            return None
        digest, language, piece = self.background[key]
        if language != chunk_language:
            self._set_aside(key, OTHER_LANGUAGE)
            return None
        if digest != audio_digest(audio):
            self._set_aside(key, BOUNDARY_MOVED)
            return None
        self.final.append((chunk, piece, True))
        if self.on_reuse is not None:
            self.on_reuse(chunk, chunk_language, piece)
        return piece

    def decoded(self, chunk: Chunk, audio: np.ndarray, chunk_language: str | None,
                piece: Piece) -> None:
        self.decodes += 1
        self.fresh[(chunk.start, chunk.end)] = (chunk_language, piece)
        self.final.append((chunk, piece, False))

    # ---- the decisions around a pass -----------------------------------------------------------

    @property
    def reused(self) -> int:
        return sum(1 for _, _, from_background in self.final if from_background)

    def used(self, key: tuple[int, int]) -> bool:
        """True when the last pass took the piece of chunk `key` from the background."""
        return any(from_background and (c.start, c.end) == key
                   for c, _, from_background in self.final)

    def background_text_used(self) -> bool:
        """True when a piece from the background gave some of the joined text."""
        return any(from_background and piece.text for _, piece, from_background in self.final)

    def drop_all(self, reason: str) -> None:
        """Use nothing from the background, for `reason`."""
        self.use_background = False
        self.fallback = self.fallback or reason

    def replay(self, reason: str) -> None:
        """Get ready for a second pass over the same clip with nothing from the background: the
        chunks, their languages and the chunks decoded at key-up are kept from the first pass."""
        self.drop_all(reason)
        self._replay = True

    def clear(self) -> None:
        """Let go of every piece's text, and the clip."""
        self.background.clear()
        self.fresh.clear()
        self.final = []
        self._languages.clear()
        self._clip = self._chunks = None

    def _set_aside(self, key: tuple[int, int], reason: str) -> None:
        self._unused.add(key)
        self.fallback = self.fallback or reason


class LiveTake:
    """One dictation's background work. Made by `LiveDecoder.begin`; ended by exactly one of
    `cancel` (any thread, never waits) or `finish` (the pipeline thread, at key-up). Whichever
    comes first wins: a `cancel` once `finish` has the take does nothing."""

    def __init__(self, owner: LiveDecoder, source: Callable[[int], tuple[int, list]],
                 language: str, prompt: str, rec_take: int, blocks: list) -> None:
        self._owner = owner
        self._source = source
        self.language, self.prompt = language, prompt
        self.cache = PieceCache(language, prompt, self._settle)
        self.wake = threading.Event()
        # All below are changed under the owner's condition, except the audio and the planning
        # numbers, which only the background thread writes until the take has stopped.
        self.stopping = False
        self.cancelled = False
        self.busy = False   # the background is on a piece: its language step or its decode
        self.done = False
        self.failed = False
        # Set once key-up has its final chunks and has waited (or not) for the background's work
        # on a piece (its language step or its decode): from then on key-up reads the cache, and
        # work still running is cut short and its result dropped.
        self.sealed = False
        self.background = 0
        self.wait_ms = 0
        self.waited: tuple[int, int] | None = None   # the chunk key-up waited for, if any
        self.plan_ms_max = 0.0
        self.plan_ms_total = 0.0
        # The chunk the background is on (its language step or its decode), if any.
        self._decoding: tuple[int, int] | None = None
        self._rec_take = rec_take
        self._taken = 0                       # recorder blocks read so far
        self._audio = np.zeros(0, dtype=np.float32)
        self._n = 0                           # samples of `_audio` in use
        self._planner = owner.planner()
        self._planned_at = -1
        self._tried: set[tuple[int, int]] = set()
        self._pending: list[tuple[Chunk, np.ndarray]] = []
        self._extend(blocks)
        self._taken = len(blocks)

    def stale(self) -> bool:
        """True once a background decode's piece can no longer be used: the take was cancelled,
        or key-up has sealed the cache. whisper.cpp asks it while decoding (its abort callback),
        and the background between a piece's language and its decode."""
        return self.cancelled or self.sealed

    def cancel(self) -> None:
        """Throw the background work away. Returns at once, whatever the background thread is
        doing; a decode already running is cut short where the backend can, and its result is
        dropped either way.

        Does nothing once `finish` has the take (or it was cancelled already): key-up is then
        reading the pieces, and `finish` lets go of them itself. So a `LiveDecoder.close` that
        picked the take up just before its key-up started leaves that dictation alone."""
        with self._owner._cv:
            if self.stopping:
                return
            self._abandon()
            self._owner._release(self)

    def finish(self, audio: np.ndarray, sample_rate: int, transcriber, language: str):
        """At key-up, on the pipeline thread: stop the background work, then transcribe the whole
        clip with `transcriber` in `language`, those of this moment, using the background pieces
        that still match. Returns `(transcript, LiveStats)`. Every piece is let go before it
        returns."""
        owner = self._owner
        with owner._cv:
            self.stopping = True
            owner._release(self)
        self.wake.set()
        cache = self.cache
        try:
            same = transcriber is owner.transcriber
            if (not same or language != self.language
                    or getattr(transcriber, "initial_prompt", "") != self.prompt):
                cache.drop_all(SETTING_CHANGED)
            if not cache.use_background or not _splits(transcriber, audio, sample_rate, language):
                self._settle(None)   # nothing from the background can be used: do not wait
            if same:
                transcript = transcriber.transcribe(audio, sample_rate, language, reuse=cache)
            else:
                # Another transcriber than the one the pieces came from: today's call, as is.
                transcript = transcriber.transcribe(audio, sample_rate, language)
            self._settle(None)
            if getattr(transcriber, "last_reason", "") and cache.background_text_used():
                # A guard blanked the joined text, and a background piece gave some of it: decode
                # those chunks at key-up too and join again, so the guard acts on key-up decodes
                # only. Everything else is kept from the first pass.
                cache.replay(GUARD)
                transcript = transcriber.transcribe(audio, sample_rate, language, reuse=cache)
            fallback = cache.fallback or ("" if cache.chunked else NOT_CHUNKED)
            stats = LiveStats(reused=cache.reused, decoded=cache.decodes,
                              background=self.background,
                              chunks=cache.chunk_count if cache.chunked else 0,
                              fallback=fallback, wait_ms=self.wait_ms,
                              wait_unused=self.waited is not None and not cache.used(self.waited),
                              plan_ms_max=round(self.plan_ms_max),
                              plan_ms_total=round(self.plan_ms_total), failed=self.failed)
        finally:
            self._settle(None)
            cache.clear()
        return transcript, stats

    def _settle(self, chunks: list[Chunk] | None) -> None:
        """Once, at key-up, with the final chunks (None: none can use the background): wait for
        the background's work on a piece (its language, then its decode) only when the piece can
        be used, then seal."""
        owner = self._owner
        with owner._cv:
            if self.sealed:
                return
            if self.busy and chunks and self.cache.use_background \
                    and any((c.start, c.end) == self._decoding for c in chunks):
                self.waited = self._decoding
                t0 = owner.clock()
                owner._cv.wait_for(lambda: not self.busy, timeout=owner.finish_wait_s)
                self.wait_ms = int((owner.clock() - t0) * 1000)
            self.sealed = True

    def _abandon(self) -> None:
        """Stop for good and let go of the pieces. Called under the owner's condition."""
        self.stopping = self.cancelled = True
        self.cache.clear()
        self.wake.set()

    # ---- the background thread's side --------------------------------------------------------

    def _extend(self, blocks: list) -> None:
        """Append recorder blocks to the take's copy of the recording. It grows by at least
        GROW_S at a time, so a look at the recording so far is a view, not a copy of all of it."""
        parts = [np.asarray(b, dtype=np.float32).reshape(-1) for b in blocks]
        need = self._n + sum(len(p) for p in parts)
        if need > len(self._audio):
            grown = np.empty(max(need, len(self._audio) + int(GROW_S * WHISPER_SR)),
                             dtype=np.float32)
            grown[:self._n] = self._audio[:self._n]
            self._audio = grown
        for p in parts:
            self._audio[self._n:self._n + len(p)] = p
            self._n += len(p)

    def _next_job(self) -> tuple[Chunk, np.ndarray] | None:
        """The next settled chunk not yet tried, or None. Background thread only."""
        owner = self._owner
        if not self._pending:
            rec_take, new = self._source(self._taken)
            if rec_take != self._rec_take:
                self.done = True   # a newer recording: this one is over
                return None
            self._taken += len(new)
            self._extend(new)
            n = self._n
            if not n or n < owner.start_after_s * WHISPER_SR:
                return None
            if self._planned_at >= 0 and n - self._planned_at < owner.replan_samples:
                return None
            # A view of the samples so far: the copy only grows, and never changes what it holds,
            # so a chunk cut from it stays valid however the copy grows later.
            prefix = self._audio[:n]
            self._planned_at = n
            t0 = owner.cpu_clock()
            settled = self._planner(prefix, WHISPER_SR)
            spent = (owner.cpu_clock() - t0) * 1000
            self.plan_ms_total += spent
            self.plan_ms_max = max(self.plan_ms_max, spent)
            for chunk in settled:
                key = (chunk.start, chunk.end)
                if key in self._tried:
                    continue
                if len(self._tried) >= owner.max_pieces:
                    break
                self._tried.add(key)
                self._pending.append((chunk, prefix[chunk.start:chunk.end]))
        return self._pending.pop(0) if self._pending else None

    def _drop_audio(self) -> None:
        self._audio, self._n, self._pending = np.zeros(0, dtype=np.float32), 0, []


def _splits(transcriber, audio: np.ndarray, sample_rate: int, language: str) -> bool:
    """True when `transcriber` will split this clip into chunks at key-up (`should_chunk`), so a
    background piece could be used."""
    try:
        return bool(len(audio) >= CHUNK_THRESHOLD_S * sample_rate
                    and transcriber.live_ready(language))
    except Exception:  # noqa: BLE001 - not knowing means not waiting
        return False


class LiveDecoder:
    """The one background thread that decodes finished pieces for whichever dictation is being
    recorded. Owned by the session; `begin` at key-down, then the take's `cancel` or `finish`."""

    def __init__(self, transcriber, *, sample_rate: int = WHISPER_SR,
                 plan_every_s: float = PLAN_EVERY_S, start_after_s: float = CHUNK_THRESHOLD_S,
                 max_pieces: int = MAX_PIECES, finish_wait_s: float = FINISH_WAIT_S,
                 planner: Callable[[], Callable[[np.ndarray, int], list[Chunk]]] = SpeechTracker,
                 ready: Callable[[], bool] = voice_detection_warm,
                 low_priority: Callable[[], None] = lower_thread_priority,
                 clock: Callable[[], float] = time.monotonic,
                 cpu_clock: Callable[[], float] = time.thread_time) -> None:
        self.transcriber = transcriber
        self.sample_rate = sample_rate
        self.plan_every_s = plan_every_s
        # The least new audio between two looks: half a look's worth. A look over less could
        # settle little that the last one did not, and would still cost a pass of the planner.
        self.replan_samples = int(plan_every_s * WHISPER_SR / 2)
        # Below the chunking threshold the key-up decode is one whole-clip call, so nothing
        # decoded early could be used: the background thread waits until the clip is that long.
        self.start_after_s = start_after_s
        self.max_pieces = max_pieces
        self.finish_wait_s = finish_wait_s
        # Makes the per-take predictor of finished chunks (`SpeechTracker`, which keeps state).
        self.planner = planner
        self.clock = clock
        self.cpu_clock = cpu_clock
        self._ready = ready
        self._low_priority = low_priority
        self._cv = threading.Condition()
        self._take: LiveTake | None = None
        self._thread: threading.Thread | None = None
        self._closed = False
        self._decoding = False   # on a piece, for any take: its language step or its decode

    def begin(self, source: Callable[[int], tuple[int, list]], language: str) -> LiveTake | None:
        """Start background work for the recording `source` reads (`Recorder.blocks_since`).
        None when it cannot pay off or is not safe yet: another sample rate, a backend or
        language that never chunks, a model or voice detector that is not loaded yet. Cheap, and
        never blocks on the thread."""
        if self._closed or self.sample_rate != WHISPER_SR or not decodes_pieces(self.transcriber):
            return None
        try:
            if not self._ready() or not self.transcriber.live_ready(language):
                return None
        except Exception:  # noqa: BLE001 - not knowing means no background work
            return None
        rec_take, blocks = source(0)
        take = LiveTake(self, source, language, getattr(self.transcriber, "initial_prompt", ""),
                        rec_take, blocks)
        with self._cv:
            old, self._take = self._take, take
            if old is not None and not old.stopping:
                old._abandon()
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, name="sayso-live", daemon=True)
                self._thread.start()
            self._cv.notify_all()
        return take

    def close(self) -> None:
        """Stop for good: the thread ends, and the take being recorded, if any, is cancelled. A
        take whose key-up has started is left to `finish` (see `LiveTake.cancel`)."""
        with self._cv:
            self._closed = True
            take = self._take
            self._cv.notify_all()
        if take is not None:
            take.cancel()

    def retire(self) -> None:
        """Start nothing new: the setting was turned off. The thread ends at once when no
        recording is under way, else with that recording, whose work goes on (`close` cancels
        it)."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def _release(self, take: LiveTake) -> None:
        """Forget `take` once it has stopped, so its audio is freed as soon as the background
        thread lets go of it. Called under the condition."""
        if self._take is take:
            self._take = None
        self._cv.notify_all()

    @property
    def busy(self) -> bool:
        """True while the background works on a piece (its language step or its decode), for any
        take. For tests."""
        return self._decoding

    def _loop(self) -> None:
        self._low_priority()
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or (
                    self._take is not None and not self._take.stopping and not self._take.done))
                take = self._take
                # A recording handed over just before `retire` still gets its early work: the thread
                # ends when that recording does (`close` cancels it).
                if self._closed and (take is None or take.stopping or take.done):
                    return
            try:
                self._serve(take)
            except Exception:  # noqa: BLE001 - background work is never worth a failure
                take.failed = True
            finally:
                # Whatever ended it, this thread is done with the take: let its audio go.
                take.done = True
                take._drop_audio()
            # Hold nothing of this dictation while waiting for the next long one.
            take = None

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
        """Look at the recording once and work on at most one settled piece: find its language
        (`live_piece_language`), then decode it in that language, unless the take ended
        meanwhile. True when a piece was decoded and kept. The background thread's unit of work;
        tests call it directly."""
        job = take._next_job()
        if job is None:
            return False
        chunk, audio = job
        with self._cv:
            if take.stopping:
                return False
            take.busy = self._decoding = True
            take._decoding = (chunk.start, chunk.end)
        piece = digest = language = None
        raised = False
        try:
            language = self.transcriber.live_piece_language(audio, take.language,
                                                            abort=take.stale)
            if not take.stale():
                piece = self.transcriber.decode_piece(audio, language, take.prompt,
                                                      abort=take.stale)
                digest = audio_digest(audio)
        except Exception:  # noqa: BLE001 - background work is never worth a failure
            raised = True   # DecodeAborted too: then the take is stale and this is no failure
        with self._cv:
            stale = take.stale()
            kept = piece is not None and not stale
            if kept:
                take.cache.background[(chunk.start, chunk.end)] = (digest, language, piece)
                take.background += 1
            elif raised and not stale:
                # It failed: key-up decodes this chunk itself, and the background stops here.
                take.failed = take.done = True
            take.busy = self._decoding = False
            take._decoding = None
            self._cv.notify_all()
        return kept


def make_live(cfg, transcriber) -> LiveDecoder | None:
    """The session's background decoder, or None when the setting is off, no recording gets long
    enough to be split, or the transcriber cannot decode pieces on their own (the remote backend,
    a test double)."""
    if not getattr(cfg.stt, "transcribe_while_talking", False):
        return None
    if cfg.audio.max_seconds <= CHUNK_THRESHOLD_S:
        return None
    if not decodes_pieces(transcriber):
        return None
    return LiveDecoder(transcriber, sample_rate=cfg.audio.sample_rate)


def ruled_out_by(cfg, transcriber=None) -> str:
    """Why the setting can do nothing here, whether it is on or off: SERVER, LANGUAGE, AUDIO,
    LENGTH or GRAPHICS, or "" when it can. What `make_live` or `LiveDecoder.begin` would refuse,
    for the Settings page to say beside the switch. `transcriber` is the one that runs, once its
    model is loaded; without one only the settings are judged. Loads nothing."""
    stt = cfg.stt
    if stt.backend == "remote":
        return SERVER
    if stt.language not in ("hi", "auto") or (stt.language == "auto"
                                              and stt.chunk_language != "auto"):
        return LANGUAGE   # never split at pauses, or no one language to decode a piece in
    if cfg.audio.sample_rate != WHISPER_SR:
        return AUDIO
    if cfg.audio.max_seconds <= CHUNK_THRESHOLD_S:
        return LENGTH
    if transcriber is not None and not (decodes_pieces(transcriber)
                                        and transcriber.live_ready(stt.language)):
        return GRAPHICS
    return ""
