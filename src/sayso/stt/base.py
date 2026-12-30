from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import Protocol

import numpy as np

WHISPER_SR = 16000

# A fragment of the prompt is only an echo when it makes up most of the prompt.
# Below this fraction a short dictation that happens to appear inside the
# prompt ("meeting", "client call") is real speech, not whisper repeating
# itself. A word-count threshold used to flag such fragments too, but the
# balanced default prompt is built from ordinary Hinglish
# phrases a real dictation would say, so word count alone is no longer
# evidence of an echo.
ECHO_MIN_PROMPT_FRACTION = 0.6


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    duration_s: float
    backend: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    # Set by WhisperLocalTranscriber. Flags only, never text: repeat_collapsed is True when
    # guards.collapse_repeat dropped a doubled block from the text (whole clip, or any chunk;
    # on the server and the Mac fallback alike), and lang_retry when the whole-clip English
    # retry replaced an all-Devanagari output of a short clip that detection heard as English
    # (on a GPU only: CUDA, or Metal with whisper.cpp; so never set by the Mac's CPU fallback).
    repeat_collapsed: bool = False
    lang_retry: bool = False
    # Counts, never text: stock-phrase segments ("Thank you.") dropped from the edges of real
    # speech over silence, and words in a third script (not Latin, not Devanagari) dropped.
    edge_phrases_dropped: int = 0
    foreign_dropped: int = 0
    # Set only by a transcriber whose server already ran the refiner and normalized: the
    # session then pastes final_text and records these instead of running its own refine.
    final_text: str | None = None
    used_fallback: bool = False
    refine_reason: str = ""
    refine_skipped: str = ""
    refine_ms: int = 0
    refine_backend: str = ""
    # True whenever the server's own trim_repetition_loops changed something, on either the raw
    # text or the refiner's reply, independently of refine_reason (which can only ever report
    # one thing, and a real fallback reason wins that slot over "repetition_loop").
    loop_trimmed: bool = False
    # True when the server collapsed a whole-utterance duplicate because its words/s was
    # implausible for the clip (the collapse only ever runs on that evidence).
    collapsed_implausible_rate: bool = False
    # The server's count of names it turned back into Latin spelling (final_text only).
    names_corrected: int = 0


class DecodeAborted(Exception):
    """A decode cut short on purpose: what it had so far is a fragment, never a result."""


class Transcriber(Protocol):
    name: str
    last_reason: str

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> Transcript: ...

    def warmup(self) -> float: ...


def _squash(text: str) -> str:
    return " ".join(text.split())


def _words(text: str) -> set[str]:
    return {word.strip(string.punctuation + "।") for word in text.split()} - {""}


# Where a part of a hint ends: at a sign before a space, and at a full stop only behind three
# letters. "M. S. Iyer", "Dr. Rao", "Re:Zero" and "www.example.in" are one part each.
_PART_ENDS = re.compile(r"(?:[,;:!?।]|(?<=[^\s.]{3})\.)(?!\S)")


def _one_or_two_names(prompt: str) -> bool:
    """A name has at most four words. More of them are a sentence, three parts a list. A short
    sentence counts as a name too: some echo in the text is better than a lost dictation."""
    parts = [part.split() for part in _PART_ENDS.split(prompt) if part.strip()]
    return len(parts) <= 2 and all(len(words) <= 4 for words in parts)


def is_prompt_echo(prompt: str, text: str) -> bool:
    """True when the transcript is whisper handing the initial prompt back.

    Lives here, not in one backend, because the failure is whisper's and both
    backends feed it the same prompt: a model on a server echoes on near-silence
    exactly as the local one does, and a guard that existed in only one of them
    would mean the same silence pastes a sentence nobody said depending
    on which box was up.

    A hint of one or two names belongs into many sentences: there it counts only when
    nothing else was heard, once or several times.
    """
    prompt, heard = _squash(prompt), _squash(text)
    if not prompt or not heard:
        return False
    if prompt in heard and (not _one_or_two_names(prompt) or _words(heard) <= _words(prompt)):
        return True  # the prompt came back, alone or with extra text around it
    return heard in prompt and len(heard) >= ECHO_MIN_PROMPT_FRACTION * len(prompt)


def to_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Linear resample to 16 kHz mono float32. Good enough for speech; avoids a scipy dep."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sample_rate == WHISPER_SR or len(audio) == 0:
        return audio
    n_out = int(round(len(audio) * WHISPER_SR / sample_rate))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)
