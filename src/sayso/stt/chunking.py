"""VAD-based chunking for a long dictation.

A single forced-language whisper call on a long (over ~20 s) Hinglish clip sometimes drifts:
part way through a stretch of English speech it starts hallucinating a run of nonsense
Devanagari, occasionally locking into a repeated-token loop. Measured against a set of
clips replayed on a GPU:
splitting the clip at real silences and decoding each piece on its own, free to detect its own
language instead of the forced one, removed the garbling on 4 of 5 known-bad clips outright and
sharply reduced it on the fifth, while also being faster overall than the single call it
replaces, because that single call's own temperature-fallback retries are what made the
worst clips slow in the first place.

Chunking is deliberately narrow: below `CHUNK_THRESHOLD_S` a whole-clip call stays cheaper and
gives the model more context, and the experiment never saw the failure on a short clip.
"""
from __future__ import annotations

import re
import sys
import threading
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np

# Matches faster-whisper's own accepted CUDA device spellings: bare "cuda" or "cuda:N" for a
# specific GPU index. Nothing else (a typo, "mps", "auto") is treated as a GPU here.
_CUDA_DEVICE = re.compile(r"^cuda(:\d+)?$")

# Below this many seconds of 16 kHz audio, one whole-clip call is both cheaper and unbroken by
# a chunk boundary; the failure this rewrites was only ever observed past it.
CHUNK_THRESHOLD_S = 20.0
# A merged chunk is capped at this many seconds (see get_chunks' own merge step) and a single
# VAD span is capped here too (faster-whisper's own VAD option does that half of the splitting).
MAX_CHUNK_S = 25.0
# Only split at a pause of at least this long, so an ordinary breath between clauses is not
# a cut. A shorter default (300 ms) split far more often and introduced its own hallucinated
# filler words at the new, more numerous chunk boundaries (Whisper's well-known "hallucinate
# near a short silence" failure, now working against us instead of only for the tail); 700 ms
# was the tuned value in the tuning experiment and read faster overall, not slower.
MIN_SILENCE_MS = 700
# A span shorter than this is not "speech" at all as far as the VAD is concerned.
MIN_SPEECH_MS = 250
# Padding kept on each chunk edge so a soft word onset or offset is not clipped.
SPEECH_PAD_MS = 200
# Two adjacent VAD spans are only merged (see _merge_spans) when the gap between them is at
# most this long. Bridging a short pause (a breath mid-sentence, still well over
# MIN_SILENCE_MS) is safe; bridging a longer one risks merging across a real sentence or topic
# boundary, where the language can genuinely change -- a known failure shape: a 22.5 s clip whose
# English and Hindi halves were separated by a pause past this cap got merged into one chunk,
# labelled "en" as a whole, and the Hindi sentence vanished from the output entirely. Capped
# well under MAX_CHUNK_S so the merge stays about "close together", not "anything that fits".
MAX_MERGE_GAP_S = 1.5
# Tighter than faster-whisper's own defaults (2.4 / 0.6) for the per-chunk calls only: a short
# chunk gives the temperature-fallback loop less context to recover with on its own, so a
# stricter gate catches a chunk that is drifting before it spends a retry on the whole clip.
CHUNK_COMPRESSION_RATIO_THRESHOLD = 2.2
CHUNK_NO_SPEECH_THRESHOLD = 0.5


@dataclass(frozen=True)
class Chunk:
    """A speech span, as sample indices into 16 kHz mono audio."""
    start: int
    end: int


def should_chunk(duration_s: float, vad_filter: bool, language: str, device: str) -> bool:
    """True when the chunked path is worth taking.

    A caller that turned the VAD off always wants the single, simple call. `language="en"` is
    already reliable unchunked (measured separately: even a small whisper model transcribes
    pure English correctly with no prompt at all), so forcing per-chunk auto-detection on it
    would only add risk of a wrong language pick with none of the measured benefit; only "hi"
    and "auto" (the two settings that led to the garbling) take the chunked path.

    A non-CUDA `device` also never chunks: measured on a Mac CPU fallback
    (faster-whisper `medium`, int8), chunking was a large win on the known-bad clips (a 60.2s
    clip went from 204.0s to 21.3s, mostly because the extra encoder passes are far cheaper than
    the baseline's own hallucination-triggered retries) but a large regression on ordinary clean
    clips (a 39.2s clip went from 8.2s to 54.0s -- the fixed per-chunk overhead this Mac's CPU
    pays, with no expensive retry loop to save time on, dominates). Good long clips vastly
    outnumber garbled ones in real dictation, so unconditionally chunking on CPU would make
    the common case much slower to fix the uncommon one; the server's GPU showed the opposite
    trade-off (faster on every clip in the same experiment), so chunking there stays on.
    `device` must be exactly "cuda" or "cuda:N" (a specific GPU index) to count as CUDA;
    anything else, including a typo or "mps", is treated as not-CUDA and never chunks.
    """
    return (bool(_CUDA_DEVICE.match(device)) and vad_filter and language in ("hi", "auto")
           and duration_s >= CHUNK_THRESHOLD_S)


def _merge_spans(timestamps: list[dict], sample_rate: int) -> list[Chunk]:
    """Greedily merge adjacent VAD spans (and the silence between them) into chunks of at most
    `MAX_CHUNK_S`, so a clip with many short, closely-spaced spans (ordinary pauses between
    clauses, each just past `MIN_SILENCE_MS`) does not turn into far more separate whisper
    calls than the clip's length actually requires. Fewer, longer chunks mean fewer chunk
    boundaries, and a chunk boundary is where the independent-decode trade-off (an occasional
    hallucinated filler word) can show up.

    A span is folded into the current chunk only when BOTH doing so would not push the chunk's
    total span past `MAX_CHUNK_S`, AND the gap between the current chunk's end and this span's
    start is at most `MAX_MERGE_GAP_S`: a long gap is treated as a real boundary (see
    `MAX_MERGE_GAP_S`'s own comment for the measured reason this matters), never bridged
    regardless of how much room is left under the duration cap. `timestamps` must already be
    time-ordered, which `get_speech_timestamps` guarantees."""
    if not timestamps:
        return []
    max_samples = int(MAX_CHUNK_S * sample_rate)
    max_gap_samples = int(MAX_MERGE_GAP_S * sample_rate)
    merged: list[Chunk] = []
    cur_start, cur_end = int(timestamps[0]["start"]), int(timestamps[0]["end"])
    for ts in timestamps[1:]:
        start, end = int(ts["start"]), int(ts["end"])
        gap = start - cur_end
        if gap <= max_gap_samples and end - cur_start <= max_samples:
            cur_end = end
        else:
            merged.append(Chunk(cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append(Chunk(cur_start, cur_end))
    return merged


def get_chunks(audio16: np.ndarray, sample_rate: int = 16000) -> list[Chunk]:
    """Speech spans of at most `MAX_CHUNK_S`, adjacent spans merged together where that stays
    under the cap and within `MAX_MERGE_GAP_S` of each other (see `_merge_spans`), split only
    at silences of at least `MIN_SILENCE_MS`.

    Empty when the VAD finds no usable speech at all. The caller decides what that means -- for
    `WhisperLocalTranscriber` it means falling back to a single whole-clip call with VAD
    filtering back on and the caller's own configured language, because forcing an
    unconstrained per-chunk language pick onto audio the VAD itself could not find speech in
    would be a hallucination risk of its own, not a fix for one.

    No separate too-short-to-bother filter here: `min_speech_duration_ms` above already keeps
    the VAD from reporting anything shorter than `MIN_SPEECH_MS` in the first place, and merging
    only ever grows a span, so a leftover filter at this end of the pipeline could never fire.
    """
    return _merge_spans(speech_spans(audio16, sample_rate), sample_rate)


def _vad_options():
    from faster_whisper.vad import VadOptions

    return VadOptions(max_speech_duration_s=MAX_CHUNK_S, min_silence_duration_ms=MIN_SILENCE_MS,
                      min_speech_duration_ms=MIN_SPEECH_MS, speech_pad_ms=SPEECH_PAD_MS)


def speech_spans(audio16: np.ndarray, sample_rate: int = 16000) -> list[dict]:
    """The VAD spans `get_chunks` merges: `{"start", "end"}` sample indices, time-ordered, found
    with the tuned options above. `settled_chunks` reads the same spans on a growing recording."""
    from faster_whisper.vad import get_speech_timestamps

    spans = get_speech_timestamps(audio16, _vad_options(), sampling_rate=sample_rate)
    _VAD_WARM.set()
    return spans


# Set once a voice-detection pass has finished in this process: the start-up warm-up
# (`warm_voice_detection` below) or a dictation's own. Until then the next pass also loads the
# model, which holds Python's GIL for a few hundred ms.
_VAD_WARM = threading.Event()


def voice_detection_warm() -> bool:
    """True once the voice detector is loaded and has run (see `_VAD_WARM`). Transcribe while
    talking starts no background work before this, so loading it never stalls the audio callback
    of a recording in progress."""
    return _VAD_WARM.is_set()


def mark_voice_detection_warm() -> None:
    _VAD_WARM.set()


# Transcribers that run the voice-detection model on this machine before each decode.
LOCAL_VAD_BACKENDS = ("whispercpp", "whisper")


def warm_voice_detection(transcriber) -> float:
    """Load the voice-detection model (Silero, inside faster-whisper) and run it once on half a
    second of quiet noise, so the first dictation does not pay for the import and the model
    session. The speech model's own warm-up skips it. Best effort; seconds spent. Here and not in
    cli.py, so a script can warm up without the key listener cli.py imports."""
    if getattr(transcriber, "name", "") not in LOCAL_VAD_BACKENDS:
        return 0.0
    t0 = time.perf_counter()
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps, get_vad_model

        get_vad_model()
        noise = np.random.default_rng(0).normal(0, 0.01, 8000).astype(np.float32)
        get_speech_timestamps(noise, VadOptions(), sampling_rate=16000)
        # Transcribe while talking starts no background work before this (`sayso.live`).
        mark_voice_detection_warm()
    except Exception as e:  # noqa: BLE001 - a missed warm-up costs the first dictation time only
        print(f"voice detection warm-up skipped ({type(e).__name__})", file=sys.stderr, flush=True)
    return time.perf_counter() - t0


# The silero VAD judges 512-sample windows, each with the last 64 samples of the window before as
# context, and pads the last, partial one with zeros (zeroing its own last 64 samples too), so
# the newest window of a recording that is still growing can read differently once more audio
# arrives. A decision counts as made only when it was made this many samples before the end.
VAD_WINDOW = 512
VAD_CONTEXT = 64
SETTLE_GUARD = 2 * VAD_WINDOW
# faster-whisper runs the model over at most this many windows per call, carrying its state.
VAD_BATCH = 10000


def settled_chunks(audio16: np.ndarray, sample_rate: int = 16000) -> list[Chunk]:
    """The chunks of a recording that is still growing whose boundaries more audio cannot move,
    worked out over the whole recording in one pass. `SpeechTracker` gives the same chunks
    incrementally and is what `sayso.live` uses; this is the reference it is tested against.
    scripts/live_parity.py also uses it to count the chunks a run could have reused.

    This is a prediction only. At key-up `get_chunks` runs on the whole clip and a piece decoded
    early is used only where its boundaries, and its audio, match exactly; a wrong prediction
    costs background work, never text.

    The VAD's speech probability for a window depends only on the audio up to it, and the merge
    in `_merge_spans` is greedy and in time order, so a chunk is fixed once the span after it is
    fixed, or once no later span can ever merge into it. Two cases count:

    - Another span follows the chunk and was decided well before the end: either it is closed
      (its end, and so the merge decision, cannot change), or it started more than
      `MAX_MERGE_GAP_S` after the chunk (no merge whatever its end).
    - The chunk is the last one, its last span is closed, and the recording has run on for more
      than `MAX_MERGE_GAP_S` since, plus the padding, plus `MIN_SPEECH_MS` (speech that has only
      just begun is not reported as a span yet), plus the guard: any later speech starts too far
      away to merge.
    """
    return _settled(speech_spans(audio16, sample_rate), len(audio16), sample_rate)


def _settled(timestamps: list[dict], length: int, sample_rate: int) -> list[Chunk]:
    chunks = _merge_spans(timestamps, sample_rate)
    if not chunks:
        return []
    pad = int(SPEECH_PAD_MS * sample_rate / 1000)
    unreported = int(MIN_SPEECH_MS * sample_rate / 1000)
    # A span is closed by MIN_SILENCE_MS of quiet after its speech ends, and its end is that
    # point plus the padding, so the closing decision was taken this long after its end.
    closed_after = int((MIN_SILENCE_MS - SPEECH_PAD_MS) * sample_rate / 1000)
    max_gap = int(MAX_MERGE_GAP_S * sample_rate)
    starts = {int(ts["start"]): ts for ts in timestamps}
    settled: list[Chunk] = []
    for i, chunk in enumerate(chunks):
        if i + 1 < len(chunks):
            nxt = starts.get(chunks[i + 1].start)
            if nxt is None:
                break
            n_start, n_end = int(nxt["start"]), int(nxt["end"])
            closed = n_end < length and n_end + closed_after + SETTLE_GUARD <= length
            far = (n_start - chunk.end > max_gap
                   and n_start + pad + SETTLE_GUARD <= length)
            if not (closed or far):
                break
        else:
            quiet = length - chunk.end
            if chunk.end >= length or quiet <= max_gap + pad + unreported + SETTLE_GUARD:
                break
        settled.append(chunk)
    return settled


class SpeechTracker:
    """`settled_chunks` for one recording as it grows, paying only for the audio that is new.

    `settled_chunks` runs the voice detector over the whole recording on every look, so looking
    once a second at a long dictation costs a pass that keeps growing. This keeps the detector's
    probability for each window, and its state, from one look to the next, and runs it only over
    the windows that arrived since. That gives exactly the probabilities one pass over the whole
    recording gives: each window's probability depends only on the audio up to it, and the last,
    zero-padded window is worked out afresh on every look and never kept. The spans then come
    from the same post-processing `get_speech_timestamps` applies (`_timestamps`).

    Used only to predict, by transcribe-while-talking (`sayso.live`): key-up still runs
    `get_chunks` on the whole clip. Falls back to whole passes for good when the voice detector is
    not the silero model this follows, or anything in the incremental path raises."""

    def __init__(self) -> None:
        self._probs: list[np.ndarray] = []
        self._state: tuple | None = None   # the model's (h, c) after the windows run so far
        self._done = 0                      # windows run so far, all complete ones
        self._context = np.zeros(VAD_CONTEXT, dtype=np.float32)
        self._whole = False

    def __call__(self, audio16: np.ndarray, sample_rate: int = 16000) -> list[Chunk]:
        return _settled(self.spans(audio16, sample_rate), len(audio16), sample_rate)

    def spans(self, audio16: np.ndarray, sample_rate: int = 16000) -> list[dict]:
        """`speech_spans(audio16)`, for a recording whose earlier looks were shorter prefixes."""
        if not self._whole and sample_rate == 16000:
            try:
                from faster_whisper import vad

                probs = self.probabilities(vad.get_vad_model().session, audio16)
                return _timestamps(probs, len(audio16), sample_rate)
            except Exception:  # noqa: BLE001 - a prediction only: the whole pass still works
                self._whole = True
        return speech_spans(audio16, sample_rate)

    def probabilities(self, session, audio16: np.ndarray) -> np.ndarray:
        """The voice detector's probability for every window of `audio16`, as faster-whisper's
        `SileroVADModel.__call__` gives them for the whole of it (padded as `get_speech_timestamps`
        pads it). `audio16` must begin with the audio of every earlier call."""
        audio16 = np.asarray(audio16, dtype=np.float32).reshape(-1)
        complete = len(audio16) // VAD_WINDOW
        if complete < self._done:
            raise ValueError("the recording got shorter")
        if self._state is None:
            self._state = (np.zeros((1, 1, 128), dtype=np.float32),
                           np.zeros((1, 1, 128), dtype=np.float32))
        while self._done < complete:
            stop = min(complete, self._done + VAD_BATCH)
            windows = audio16[self._done * VAD_WINDOW:stop * VAD_WINDOW].reshape(-1, VAD_WINDOW)
            context = np.concatenate([self._context[None, :], windows[:-1, -VAD_CONTEXT:]])
            rows = np.concatenate([context, windows], axis=1)
            out, h, c = session.run(None, {"input": rows, "h": self._state[0],
                                           "c": self._state[1]})
            self._probs.append(np.asarray(out, dtype=np.float32).reshape(-1))
            self._state = (h, c)
            self._context = windows[-1, -VAD_CONTEXT:].copy()
            self._done = stop
        # The last window: whatever is left, padded with zeros and with its own last 64 samples
        # zeroed, as faster-whisper does in place. Run from the state, then thrown away.
        last = np.zeros(VAD_WINDOW, dtype=np.float32)
        rest = audio16[complete * VAD_WINDOW:]
        last[:len(rest)] = rest
        last[-VAD_CONTEXT:] = 0.0
        row = np.concatenate([self._context, last])[None, :]
        out, _, _ = session.run(None, {"input": row, "h": self._state[0], "c": self._state[1]})
        return np.concatenate(self._probs + [np.asarray(out, dtype=np.float32).reshape(-1)])


def _timestamps(speech_probs: np.ndarray, audio_length_samples: int,
                sampling_rate: int) -> list[dict]:
    """What `faster_whisper.vad.get_speech_timestamps` (faster-whisper 1.2.1) does with the
    window probabilities, with the options of `speech_spans`: the same steps in the same order,
    so the same probabilities give the same spans. tests/test_live.py checks the two agree;
    after a faster-whisper upgrade, that test says whether this still follows it."""
    opts = _vad_options()
    threshold = opts.threshold
    neg_threshold = opts.neg_threshold
    window_size_samples = VAD_WINDOW
    min_speech_samples = sampling_rate * opts.min_speech_duration_ms / 1000
    speech_pad_samples = sampling_rate * opts.speech_pad_ms / 1000
    max_speech_samples = (sampling_rate * opts.max_speech_duration_s - window_size_samples
                          - 2 * speech_pad_samples)
    min_silence_samples = sampling_rate * opts.min_silence_duration_ms / 1000
    min_silence_samples_at_max_speech = sampling_rate * 98 / 1000

    triggered = False
    speeches: list[dict] = []
    current_speech: dict = {}
    if neg_threshold is None:
        neg_threshold = max(threshold - 0.15, 0.01)
    temp_end = 0
    prev_end = next_start = 0

    for i, speech_prob in enumerate(speech_probs):
        if (speech_prob >= threshold) and temp_end:
            temp_end = 0
            if next_start < prev_end:
                next_start = window_size_samples * i

        if (speech_prob >= threshold) and not triggered:
            triggered = True
            current_speech["start"] = window_size_samples * i
            continue

        if triggered and (window_size_samples * i) - current_speech["start"] > max_speech_samples:
            if prev_end:
                current_speech["end"] = prev_end
                speeches.append(current_speech)
                current_speech = {}
                if next_start < prev_end:
                    triggered = False
                else:
                    current_speech["start"] = next_start
                prev_end = next_start = temp_end = 0
            else:
                current_speech["end"] = window_size_samples * i
                speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                continue

        if (speech_prob < neg_threshold) and triggered:
            if not temp_end:
                temp_end = window_size_samples * i
            if (window_size_samples * i) - temp_end > min_silence_samples_at_max_speech:
                prev_end = temp_end
            if (window_size_samples * i) - temp_end < min_silence_samples:
                continue
            current_speech["end"] = temp_end
            if (current_speech["end"] - current_speech["start"]) > min_speech_samples:
                speeches.append(current_speech)
            current_speech = {}
            prev_end = next_start = temp_end = 0
            triggered = False
            continue

    if current_speech and (audio_length_samples - current_speech["start"]) > min_speech_samples:
        current_speech["end"] = audio_length_samples
        speeches.append(current_speech)

    for i, speech in enumerate(speeches):
        if i == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if i != len(speeches) - 1:
            silence_duration = speeches[i + 1]["start"] - speech["end"]
            if silence_duration < 2 * speech_pad_samples:
                speech["end"] += int(silence_duration // 2)
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"]
                                                   - silence_duration // 2))
            else:
                speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"]
                                                   - speech_pad_samples))
        else:
            speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))
    return speeches


def majority_language(weighted: Sequence[tuple[str | None, float]]) -> str | None:
    """The language with the largest total duration among a set of per-chunk detections, each
    weighted by how long that chunk was, or None when none of them said anything.

    Weighted by duration rather than counted by chunk: a short chunk's language detection is
    noisier than a long one's (fewer frames for the model to judge from), so counting chunks
    equally would let one brief chunk's misdetection outvote a much longer, more reliable one.
    Ties break on first-seen order, which is deterministic rather than meaningful; a genuine
    tie has no principled winner anyway.
    """
    totals: dict[str, float] = {}
    for lang, weight in weighted:
        if not lang:
            continue
        totals[lang] = totals.get(lang, 0.0) + max(weight, 0.0)
    if not totals:
        return None
    return max(totals.items(), key=lambda kv: kv[1])[0]
