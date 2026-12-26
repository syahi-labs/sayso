"""Text-level guards for two whisper failures that no decode option fixes.

1. Doubling. On a short clip whisper sometimes writes the sentence twice inside ONE segment, at
   high confidence, so none of its own guards (compression ratio, logprob, no-speech) can see it.
   Whether it happens depends on the prompt, and no prompt shape is safe. `collapse_repeat` is a
   deterministic fix on the final text, independent of the prompt.
2. Short English as Devanagari. Under a forced `hi`, a short English clip can come out as
   Devanagari gibberish. `all_devanagari`, `devanagari_words`, `has_common_hindi_word`,
   `latin_only_prompt` and `retry_echoes_prompt` are the text helpers the transcriber's one-shot
   English retry is built from (the decision itself lives in `whisper_local.py`, next to the model
   calls).

3. Stock phrases on silence. On a clip with next to no speech whisper writes an outro it learned
   from subtitles ("Thank you for watching."), or an assistant-style "Sorry, I didn't catch
   that.", at a confidence its own guards accept (a click and then
   silence was typed into the focus window).
   `is_silence_hallucination` needs BOTH the whole transcript to be one of a handful of those
   phrases AND the clip to be mostly silent, so a clearly said "Thank you." still pastes.
   One narrow rescue on top (`keeps_dictated_phrase`): a quiet, confident short "Thank you." is
   real speech, not an outro. The local transcribers keep a phrase over mostly silent audio only
   when all three hold: it is one a person dictates on its own (DICTATED_PHRASES: thanks and
   bye, never a subtitle outro, a bare "you" or a "didn't catch that" line); the clip looks like
   one short utterance (`looks_like_short_utterance`: at most 3 s AND at least 5% voiced); and
   the model does not doubt it (`model_doubts`: the clip has voice, no_speech_prob is under
   NO_SPEECH_PROB_SILENT, and the mean avg_logprob is at or over -1.1). Everything else keeps
   the plain silence rule above.
   The same outro also lands at the edge of real speech, as an extra first or last segment
   over a silent stretch. `drop_edge_stock_phrases` drops such a segment
   on the same tests, judged on that segment's own stretch of audio, with the same rescue
   (`keeps_dictated_phrase`), so an outro at the edge is never kept. The assistant-style
   lines are whole-clip only: they are ordinary things to dictate, and an edge segment's
   timing can stretch over a pause, so they never drop a segment of a longer dictation.

4. Words in a third script. With Hindi and English the only languages a dictation carries,
   a word in any other script (a Cyrillic word mid-line) is a decoder slip,
   whatever language was forced. `drop_foreign_script` removes it.

Nothing here logs, and nothing here keeps text: the callers surface counts and flags only.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

from ..config import HINGLISH_PROMPT
from ..textstats import is_number
from .base import WHISPER_SR

# The smallest block that counts as a repeated copy. A doubling is only collapsed when the
# whole text is made of repeated blocks this long or longer (see collapse_repeat), so a short
# phrase inside a longer sentence ("thank you so much, thank you so much for coming") is never
# touched, however it is repeated.
MIN_BLOCK_WORDS = 3

# Devanagari block, by code point and never by `\w` or `\b` (house style).
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
# Latin letters: ASCII plus Latin-1 Supplement (minus the multiplication and division signs) and
# Latin Extended-A/B.
_LATIN = re.compile(r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f]")

# The ten most common words of 959 short public Hindi recordings, a quarter of all the words said
# there. A text in which one of them stands is taken for Hindi, not for English in the wrong script.
# Now and then such English holds one too ("or" written as "और"): 3 of 10 public recordings with
# faster-whisper, 1 of 3 with whisper.cpp. It then stays in the wrong script.
COMMON_HINDI_WORDS = frozenset(("है", "हैं", "और", "में", "एक", "के", "भी", "का", "की", "से"))
_DEVANAGARI_WORD = re.compile(r"[\u0900-\u0963\u0971-\u097f]+")   # no danda and no digits
_JOINERS = re.compile("[\u200c\u200d]")                              # they have no sound

# Sentence-end characters that may survive from the first copy when the last copy has no mark.
_SENTENCE_END = frozenset(".!?\u0964\u0965\u2026")


# Whole-transcript stock phrases, in `_norm` form (case, punctuation and spacing already gone).
# English: the subtitle outros whisper is documented to emit on silence. Hindi: only the two
# thanks-words whisper's Hindi decoder falls back on for the same reason (the same outro in
# the language of the forced `hi`); "धन्यवाद दोस्तों" style longer phrases are left out, and a
# bare "bye"/"you" is only ever dropped when the clip is also silent.
SILENCE_PHRASES = frozenset({
    "thank you for watching", "thanks for watching", "thank you", "thanks",
    "thank you so much for watching", "please subscribe", "subscribe", "like and subscribe",
    "bye", "you", "धन्यवाद", "शुक्रिया",
})
# Whole-clip only (never an edge segment, see the module docstring): written by whisper as the
# whole transcript of a 10 s clip with 0.24 s of voice. Keys drop apostrophes, so
# "didn't" is written "didnt".
WHOLE_CLIP_ONLY_PHRASES = frozenset({"sorry i didnt catch that", "i didnt catch that"})
# Everything the whole-clip check (`is_silence_hallucination`) accepts.
WHOLE_CLIP_PHRASES = SILENCE_PHRASES | WHOLE_CLIP_ONLY_PHRASES

# "Mostly silent" is judged on the audio itself, 30 ms frames at a fixed RMS, because whisper's
# own no_speech_prob did not catch such a clip. A frame is voiced at or above -40 dBFS
# (speech sits well over 0.02; most mic noise floors sit under 0.005, but 3 of 44 measured
# mostly silent clips that came out empty have a steady floor of 0.0056 to 0.0071, so the voice
# test below cannot lean on the floor alone). The clip is mostly silent when
# under a tenth of it is voiced AND under a second in total: a clear 0.6 s "Thank you." in a
# short clip is 40% or more voiced, and the second cap stops a long clip from qualifying on
# the fraction alone. Whisper's own no_speech_prob at or over its decoding default (0.6) is
# the second, independent signal.
VOICED_FRAME_S = 0.03
VOICED_RMS = 0.01
SILENT_MAX_FRACTION = 0.10
SILENT_MAX_VOICED_S = 1.0
# Audio counts as voice for the doubt tests only with at least VOICE_MIN_FRAMES voiced 30 ms
# frames inside any VOICE_WINDOW_FRAMES consecutive frames (a 150 ms window). "Voiced" here means
# frame rms at or over VOICE_RMS, half of VOICED_RMS (which the silence test keeps). Quiet real
# speech sits just under VOICED_RMS: a gold clip has only four frames over 0.01 and several
# neighbours at 0.008 to 0.0100. Steady noise under VOICE_RMS is still no voice; steady noise at
# or over it counts as voice and falls to the next tests. A click or a door tick, even one that
# straddles a frame boundary and lights two neighbours, or two such clicks more than 150 ms
# apart, never reaches the window count.
# Voice alone is a weak test: both founding hallucinations count as voice (a subtitle outro over
# 19.0 s with 0.18 s voiced; "Sorry, I didn't catch that." over 10.3 s with 0.24 s voiced), and
# so do 29 of 44 measured mostly silent clips that came out empty. That is why the rescue also
# needs DICTATED_PHRASES and `looks_like_short_utterance`.
VOICE_RMS = 0.005
VOICE_MIN_FRAMES = 3
VOICE_WINDOW_FRAMES = 5
# The stock phrases a person really dictates on their own, in `_norm` form: the only ones the
# rescue may keep over mostly silent audio. Subtitle outros, a bare "you" and the "didn't catch
# that" lines are never kept there; they keep the plain silence rule. NFC here, as `_norm` is.
DICTATED_PHRASES = frozenset(unicodedata.normalize("NFC", p) for p in (
    "thank you", "thanks", "bye", "धन्यवाद", "शुक्रिया"))
# One short utterance: a clip of at most RESCUE_MAX_S that is also at least
# RESCUE_MIN_VOICED_FRACTION voiced (VOICED_RMS frames). Measured: the short real "Thank you."
# that the rescue exists for is 1.52 s and 7.9% voiced; the two founding hallucinations are
# 19.0 s and 0.9%, and 10.3 s and 2.3%, so each test alone excludes both with room (over three
# times the length cap, at most half the fraction). Both are required, not either: a replay of
# 44 mostly silent clips that came out empty found one that an "either" rule would have pasted
# as a confident "Thank you.": 1.44 s but 4.2% voiced (two frames at 0.01, a 0.0041 floor). With
# both, the replay pastes none.
# Known gap, kept small on purpose: a confident phrase from DICTATED_PHRASES over a clip of 3 s or
# less with 5% or more of it at 0.01 (a breath or a clack of 0.09 s or more in a 1.5 s clip)
# pastes, because quiet real speech of that length looks the same. A likelier route through the
# same gap is at the edge: a confident "Thank you." segment of 3 s or less is kept when the
# previous word's tail spills 0.1 to 0.15 s into it (a 0.1 s spill into a 2 s segment lights four
# frames, 6% voiced). Pinned by `test_known_gap_a_short_thank_you_segment_over_a_word_tail_is_kept`.
# Accepted limits on the safe side (blank rather than paste), both from the 3 s cap:
# - a real closing "Thank you." whose segment the model stretches over a pause, so that the
#   segment is longer than 3 s, is dropped from the end of the dictation
#   (`test_a_closing_thank_you_stretched_over_a_long_pause_is_dropped`);
# - a short, confident "Thank you." alone in a key hold longer than 3 s is blanked when under
#   10% of the hold is voiced, so the clip is mostly silent (for example 0.3 s of voice in a
#   3.5 s hold, or 0.6 s in a 6.5 s hold; before this rule they pasted). Pinned at 3.5 s, 4.0 s
#   and 6.5 s (8.6% to 9.2% voiced) by
#   `test_a_confident_thank_you_alone_in_a_hold_over_3_s_is_blanked`. A normal "Thank you."
#   (about 0.5 to 0.6 s voiced, 14 to 17% of a 3.5 s hold) is not mostly silent and pastes
#   (`test_a_thank_you_over_10_percent_voiced_pastes_whatever_the_hold_length`).
RESCUE_MAX_S = 3.0
RESCUE_MIN_VOICED_FRACTION = 0.05
# Slack for the voiced-share compare: 0.15 / 3.0 lands just under 0.05 in floating point, and
# "at least 5%" must hold at exactly 5%.
_FRACTION_EPS = 1e-9
# The model's own doubt: a mean avg_logprob under this, or a no_speech_prob at the silent limit.
DOUBT_LOGPROB = -1.1
NO_SPEECH_PROB_SILENT = 0.6
# The same stock phrase repeated this many times still counts as one ("Thank you. Thank you.").
MAX_PHRASE_REPEATS = 3


def _norm(word: str) -> str:
    """Case- and punctuation-insensitive key for one word. NFC first, then only letters, marks
    and numbers survive: a Devanagari vowel sign is a mark (category M), so it stays."""
    folded = unicodedata.normalize("NFC", word).casefold()
    return "".join(ch for ch in folded if unicodedata.category(ch)[0] in "LMN")


def _is_primitive_block(keys: list[str]) -> bool:
    """False when the block is one shorter unit repeated ("no no no no", "tell me tell me").

    That shape is a short-phrase loop, which `textstats.trim_repetition_loops` already owns.
    Leaving it alone here is what keeps the two from double-handling one text: collapsing the
    first few copies could leave a residue the trim no longer recognises as a loop."""
    size = len(keys)
    for unit in range(1, size // 2 + 1):
        if size % unit == 0 and keys[:unit] * (size // unit) == keys:
            return False
    return True


def _collapsible(keys: list[str], words: list[str]) -> bool:
    """A block of real words, not a loop unit and not a number reading."""
    if not all(keys) or not _is_primitive_block(keys):
        return False
    # A PIN or a phone number read out twice is intentional repetition, exactly as
    # trim_repetition_loops treats it.
    return not all(map(is_number, words))


def _trailing_mark(word: str) -> str:
    """The non-letter tail of a word: the "," of "up," and the "।" of "है।"."""
    end = len(word)
    while end and unicodedata.category(word[end - 1])[0] not in "LMN":
        end -= 1
    return word[end:]


def _with_final_mark(first: str, last: str) -> str:
    """`first` ending in the closing mark of `last` (the same word), or in its own mark when
    `last` has none. A doubling often leaves the sentence-final mark on the second copy only.
    When `last` has no mark, only a sentence end (`.`, `!`, `?`, danda, double danda, ellipsis)
    survives from `first`; any dangling joiner (comma, semicolon, dash, colon) is dropped."""
    mark = _trailing_mark(last)
    own = _trailing_mark(first)
    chosen = mark or own
    stripped = first[:len(first) - len(own)]
    if not mark:
        if not any(ch in _SENTENCE_END for ch in own):
            chosen = ""
    return stripped + chosen


def _unit_at(keys: list[str], words: list[str], i: int) -> tuple[int, int] | None:
    """`(size, copies)` of the longest repeated block that starts at `i`, or None."""
    count = len(keys)
    for size in range((count - i) // 2, MIN_BLOCK_WORDS - 1, -1):
        # Two cheap probes first: almost every candidate fails on its first or last word, so the
        # slices below (and the cost that grows with them) are reached only by a real match.
        if keys[i] != keys[i + size] or keys[i + size - 1] != keys[i + 2 * size - 1]:
            continue
        block = keys[i:i + size]
        if (block != keys[i + size:i + 2 * size]
                or not _collapsible(block, words[i:i + size])):
            continue
        copies = 2
        while keys[i + copies * size:i + (copies + 1) * size] == block:
            copies += 1
        return size, copies
    return None


def collapse_repeat(text: str) -> tuple[str, bool]:
    """Drop the extra copies when the whole text is one block said again, or a run of such
    blocks ("A A B B"). Returns `(text, changed)`.

    The rule is narrow on purpose. Every word of the text must sit inside a block of
    MIN_BLOCK_WORDS (3) or more words that is immediately repeated; one word outside any
    repeated block and the text is returned untouched. A doubling (the decoder writing the
    sentence twice) covers the whole clip, so all 28 measured doublings have nothing left
    over; a repeat inside a real sentence ("Thank you so much, thank you so much for
    coming.", "I really want this, I really want this, please.") always has.

    Words are whitespace-separated tokens, compared NFC-normalised, casefolded, with
    punctuation ignored ("Do you need it? Do you need It?" is one doubling). A standalone mark
    ("है ।") belongs to the word before it. A block that is one shorter unit repeated ("no no
    no no", "tell me tell me") and a block of only number words are never collapsed here: the
    first is `trim_repetition_loops`'s, the second is a PIN or a phone number read out.

    The first copy of each block is kept with its own spelling. When the last block runs to the
    end of the text, its closing mark is the last copy's (or the first copy's own if the last
    has none): "Never give up, never give up, never give up." keeps the full stop.
    `text` comes back unchanged, byte for byte, when nothing matched."""
    words: list[str] = []
    for token in text.split():
        if words and not _norm(token):
            words[-1] += " " + token
        else:
            words.append(token)
    keys = [_norm(w) for w in words]
    count = len(words)

    out: list[str] = []
    i = 0
    while i < count:
        unit = _unit_at(keys, words, i)
        if unit is None:
            return text, False
        size, copies = unit
        end = i + size * copies
        block = words[i:i + size]
        if end == count:
            block[-1] = _with_final_mark(block[-1], words[end - 1])
        out.extend(block)
        i = end
    return " ".join(out), bool(out)


def all_devanagari(text: str) -> bool:
    """True when `text` has Devanagari letters and no Latin letter at all.

    A danda or a Devanagari digit alone does not count as Devanagari text, and a mixed-script
    output ("या much better.") is not all-Devanagari: only the wholly wrong-script output is a
    candidate for the English retry."""
    if _LATIN.search(text):
        return False
    return any(unicodedata.category(ch)[0] in "LM" and _DEVANAGARI.match(ch) for ch in text)


def devanagari_words(text: str) -> list[str]:
    """The Devanagari words of `text` in order, without marks and digits.

    One word has one spelling here: in NFC, and without the joiners, which would cut it in two."""
    return _DEVANAGARI_WORD.findall(_JOINERS.sub("", unicodedata.normalize("NFC", text)))


def has_common_hindi_word(text: str) -> bool:
    """True when one of COMMON_HINDI_WORDS stands in `text`, as a word of its own."""
    return not COMMON_HINDI_WORDS.isdisjoint(devanagari_words(text))


def latin_only_prompt(prompt: str) -> str:
    """`prompt` with every whitespace-separated word that contains Devanagari removed.

    The server only ever has the prompt as one flat string, so this works on words, not on the
    vocabulary entries it was built from."""
    return " ".join(tok for tok in prompt.split() if not _DEVANAGARI.search(tok))


def has_latin(text: str) -> bool:
    return bool(_LATIN.search(text))


def _squash_key(text: str) -> str:
    """Letters, marks, numbers and single spaces only, casefolded: for substring comparison."""
    folded = unicodedata.normalize("NFC", text).casefold()
    for apostrophe in "'\u2019\u02bc":  # "Let's" and "Lets" are the same word here
        folded = folded.replace(apostrophe, "")
    kept = "".join(ch if unicodedata.category(ch)[0] in "LMN" else " " for ch in folded)
    return " ".join(kept.split())


def inside_prompt(text: str, prompt: str) -> bool:
    """True when `text` is a contiguous piece of `prompt` (case and punctuation aside)."""
    heard, seen = _squash_key(text), _squash_key(prompt)
    if not heard or not seen:
        return False
    return f" {heard} " in f" {seen} "


def _base_prompt_sentences() -> frozenset[str]:
    """The Latin-only sentences of the default prompt ("Let's get started.", "Okay, done.")."""
    sentences = re.split(r"(?<=[.!?\u0964])\s+", HINGLISH_PROMPT)
    return frozenset(_squash_key(sent) for sent in sentences
                     if _LATIN.search(sent) and not _DEVANAGARI.search(sent))


_BASE_PROMPT_SENTENCES = _base_prompt_sentences()
# Below this many words a piece of the prompt is an ordinary answer ("Approve.", "Merged.",
# "Syahi.": every word of the vocabulary is in the prompt, and a one-word dictation of one is
# real), so only a longer run of the prompt counts as the prompt handed back.
ECHO_MIN_WORDS = 3


def retry_echoes_prompt(text: str, *prompts: str) -> bool:
    """True when a retry's text is the prompt handed back rather than a transcript.

    With the prompt as its only context, a decoder that finds little speech returns a prompt
    sentence ("Let's get started."). Two cases count: the text is exactly one of the default
    prompt's own sentences, or it is ECHO_MIN_WORDS or more words and a contiguous piece of any
    of `prompts`. A short piece of the vocabulary list is a real one-word answer, not an echo."""
    if _squash_key(text) in _BASE_PROMPT_SENTENCES:
        return True
    return len(text.split()) >= ECHO_MIN_WORDS and any(inside_prompt(text, p) for p in prompts)


def _phrase_key(text: str) -> str:
    # U+02BC (modifier-letter apostrophe) is a letter to `_norm`; dropped here as `_squash_key`
    # does, so "didnʼt" keys like "didn't" and "didn’t".
    return " ".join(w for w in (_norm(word) for word in text.replace("\u02bc", "").split()) if w)


def is_stock_phrase(text: str, phrases: frozenset[str] = SILENCE_PHRASES) -> bool:
    """True when the WHOLE text is one of `phrases`, said up to MAX_PHRASE_REPEATS times."""
    key = _phrase_key(text)
    if not key:
        return False
    for phrase in phrases:
        if key == phrase:
            return True
        parts = phrase.split()
        words = key.split()
        n, rem = divmod(len(words), len(parts))
        if rem == 0 and 2 <= n <= MAX_PHRASE_REPEATS and words == parts * n:
            return True
    return False


def voiced_seconds(audio16: np.ndarray) -> float:
    """Seconds of the 16 kHz clip whose 30 ms frames are at or over VOICED_RMS."""
    frame = int(VOICED_FRAME_S * WHISPER_SR)
    n = len(audio16) // frame
    if n == 0:
        return 0.0
    frames = np.asarray(audio16[: n * frame], dtype=np.float32).reshape(n, frame)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return float(np.count_nonzero(rms >= VOICED_RMS)) * VOICED_FRAME_S


def has_voice(audio16: np.ndarray) -> bool:
    """True when at least VOICE_MIN_FRAMES 30 ms frames with rms at or over VOICE_RMS (0.005)
    fall inside any VOICE_WINDOW_FRAMES consecutive frames (150 ms). Unlike `voiced_seconds`, an
    isolated click (one frame, or two when it straddles a frame boundary), however many far
    apart, does not count. Two clicks within 150 ms that light three frames together do."""
    frame = int(VOICED_FRAME_S * WHISPER_SR)
    n = len(audio16) // frame
    if n < VOICE_MIN_FRAMES:
        return False
    frames = np.asarray(audio16[: n * frame], dtype=np.float32).reshape(n, frame)
    voiced = (np.sqrt(np.mean(frames * frames, axis=1)) >= VOICE_RMS).astype(np.int32)
    w = min(VOICE_WINDOW_FRAMES, n)
    sums = np.convolve(voiced, np.ones(w, dtype=np.int32), mode="valid")
    return bool(sums.max() >= VOICE_MIN_FRAMES)


def model_doubts(audio16: np.ndarray, avg_logprob: float | None,
                 no_speech_prob: float | None = None,
                 logprob_limit: float = DOUBT_LOGPROB) -> bool:
    """The model-side test of the rescue (`keeps_dictated_phrase`): True when the audio has no
    voice (see `has_voice`), or the model agrees it was not speech: `no_speech_prob` at or over
    NO_SPEECH_PROB_SILENT, a missing `avg_logprob`, or one under `logprob_limit`. False means a
    confident phrase with voice under it; on its own that no longer keeps a stock phrase."""
    if avg_logprob is None or not has_voice(audio16):
        return True
    if no_speech_prob is not None and no_speech_prob >= NO_SPEECH_PROB_SILENT:
        return True
    return avg_logprob < logprob_limit


def looks_like_short_utterance(audio16: np.ndarray) -> bool:
    """True when the clip is at most RESCUE_MAX_S long AND at least RESCUE_MIN_VOICED_FRACTION of
    it is voiced (see `voiced_seconds`). An empty clip is not an utterance."""
    duration = len(audio16) / WHISPER_SR
    if duration <= 0 or duration > RESCUE_MAX_S:
        return False
    return voiced_seconds(audio16) / duration >= RESCUE_MIN_VOICED_FRACTION - _FRACTION_EPS


def keeps_dictated_phrase(text: str, audio16: np.ndarray, avg_logprob: float | None,
                          no_speech_prob: float | None = None,
                          logprob_limit: float = DOUBT_LOGPROB) -> bool:
    """True when a stock phrase over mostly silent audio is real speech to keep: the whole text
    is one of DICTATED_PHRASES (up to MAX_PHRASE_REPEATS times), the clip looks like one short
    utterance, and the model does not doubt it (`model_doubts` is False). A subtitle outro, a
    bare "you" or a "didn't catch that" line is never kept, however sure the model was."""
    return (is_stock_phrase(text, DICTATED_PHRASES) and looks_like_short_utterance(audio16)
            and not model_doubts(audio16, avg_logprob, no_speech_prob, logprob_limit))


def is_mostly_silent(audio16: np.ndarray, no_speech_prob: float | None = None) -> bool:
    if no_speech_prob is not None and no_speech_prob >= NO_SPEECH_PROB_SILENT:
        return True
    duration = len(audio16) / WHISPER_SR
    if duration <= 0:
        return True
    voiced = voiced_seconds(audio16)
    return voiced < SILENT_MAX_VOICED_S and voiced / duration < SILENT_MAX_FRACTION


def is_silence_hallucination(text: str, audio16: np.ndarray,
                             no_speech_prob: float | None = None) -> bool:
    """A stock phrase as the whole transcript of a clip that is mostly silent."""
    return is_stock_phrase(text, WHOLE_CLIP_PHRASES) and is_mostly_silent(audio16, no_speech_prob)


def _seg_window(audio16: np.ndarray, seg) -> np.ndarray | None:
    """The stretch of `audio16` a segment covers, by its start/end seconds, or None when the
    segment carries no usable timing."""
    start, end = getattr(seg, "start", None), getattr(seg, "end", None)
    if start is None or end is None:
        return None
    a = max(0, int(float(start) * WHISPER_SR))
    b = min(len(audio16), int(float(end) * WHISPER_SR))
    return audio16[a:b] if b > a else None


def _is_edge_filler(seg, audio16: np.ndarray) -> bool:
    if not is_stock_phrase(getattr(seg, "text", "")):
        return False
    window = _seg_window(audio16, seg)
    if window is None:
        return False
    nsp = getattr(seg, "no_speech_prob", None)
    return is_mostly_silent(window, nsp) and not keeps_dictated_phrase(
        getattr(seg, "text", ""), window, getattr(seg, "avg_logprob", None), nsp)


def drop_edge_stock_phrases(segs: list, audio16: np.ndarray) -> tuple[list, int]:
    """Drop a stock-phrase segment from the start or end of `segs` when the audio under it is
    mostly silent. Only ever the edges, and only while a segment with other text remains, so a
    clip that is nothing but the phrase stays `is_silence_hallucination`'s call (it reports the
    silence_phrase reason). `audio16` is the audio the segment times refer to. Returns the kept
    segments and how many were dropped."""
    spoken = [s for s in segs if getattr(s, "text", "").strip()]
    dropped = 0
    while len(spoken) > 1 and _is_edge_filler(spoken[-1], audio16):
        spoken.pop()
        dropped += 1
    while len(spoken) > 1 and _is_edge_filler(spoken[0], audio16):
        spoken.pop(0)
        dropped += 1
    if not dropped:
        return segs, 0
    keep = {id(s) for s in spoken}
    return [s for s in segs if id(s) in keep or not getattr(s, "text", "").strip()], dropped


def _foreign_letter(ch: str) -> bool:
    """A letter that is neither Latin nor Devanagari (Cyrillic, Arabic, Han, ...)."""
    if unicodedata.category(ch)[0] != "L":
        return False
    return not (_LATIN.match(ch) or _DEVANAGARI.match(ch))


def drop_foreign_script(text: str) -> tuple[str, int]:
    """Remove every whitespace word that holds a letter in a third script, keeping the rest
    byte for byte apart from the joining spaces. A comma left dangling before the end is
    tidied by normalize later; nothing here rewrites what it keeps. Returns `(text, dropped)`;
    `text` is returned unchanged when nothing was dropped."""
    words = text.split()
    kept = [w for w in words if not any(_foreign_letter(ch) for ch in w)]
    if len(kept) == len(words):
        return text, 0
    out = " ".join(kept)
    # "payment, <dropped>" would end on a joiner: close on the dropped word's own mark instead.
    if kept and words[-1] not in kept:
        mark = _trailing_mark(words[-1])
        tail = _trailing_mark(out)
        if tail and set(tail) <= set(",;:-\u2013"):
            out = out[: len(out) - len(tail)]
        if mark and set(mark) <= _SENTENCE_END and not _trailing_mark(out):
            out += mark
    return out, len(words) - len(kept)
