"""The guard pipeline every model-backed refiner shares (Ollama, OpenAI-compatible servers).

A refiner's only job is to get a reply from a model. What happens to that reply, and to the
input before it is sent, lives here once: the repetition-loop trim, the echo collapse, and the
word-drift, length, script-flip and number guards. Any failure returns the raw text; the paste
never blocks."""
from __future__ import annotations

import re
import unicodedata

from ..textnorm import _OWN_POINT
from ..textstats import (REPETITION_LOOP_REASON, collapse_input_echo, collapse_whole_repeat,
                         latin_ratio, trim_repetition_loops, word_drift,
                         word_sequence_changed)
from .base import (REASON_LENGTH_RATIO, REASON_NUMBER_CHANGED, REASON_SCRIPT_FLIP,
                   REASON_WORD_DRIFT, RefineResult)

MIN_ALLOWANCE_CHARS = 15
ALLOWANCE_FRACTION = 0.4
SCRIPT_FLIP_MODES = ("clean", "formal")
SCRIPT_FLIP_MIN_TOKENS = 3
SCRIPT_FLIP_HIGH = 0.8
SCRIPT_FLIP_LOW = 0.2
# hindi and english modes are meant to change the words on purpose (transliteration,
# translation), so word drift is only meaningful where the content is supposed to survive
# unchanged. formal mode is excluded too: its job is to tighten wording, which legitimately
# drops and replaces words, so word_drift would reject real tightening as if it were a rewrite.
WORD_DRIFT_MODES = ("clean",)
# formal may tighten the words around a dose, a price or a code, but not the number itself.
NUMBER_MODES = ("clean", "formal")
# A letter or a digit in either script. The danda (\u0964, \u0965) is neither.
_WORD = r"A-Za-z0-9\u0900-\u0963\u0966-\u097f"
# A number with all that belongs to it: -5, ₹.50, 3.5, 1,000, 5:30, 5-6, 12/03/2026, 50%. A sign is
# its own unless a letter, a digit or a sign is right before it (covid-19), and so is a full stop
# unless a digit or another one is (wait...5). A comma is only where it groups digits: 1,2,3 is three
# numbers. The {0,5} keeps a long list of groups fast.
_NUMBER = (rf"(?:(?<![{_WORD}+\u2013\u2212-])[-+\u2013\u2212])?[₹$€£]?(?:(?<![\d.])\.)?"
           r"(?:\d{1,3}(?:,\d{2,3}){0,5},\d{3}|\d+)(?:[.:/\u2013-]\d+)*%*")
# A name that starts with a full stop: .env, .MD, ../src/build.sh.
_DOT_NAME = rf"(?<![{_WORD}.]){_OWN_POINT}[{_WORD}_./-]+"
_NUMBER_OR_DOT_NAME = re.compile(f"{_NUMBER}|{_DOT_NAME}")


def script_flipped(mode: str, text: str, out: str) -> bool:
    """True when cleanup swung a script-pure input to the opposite script entirely -- a
    stronger, more concrete failure than a length change, and hindi/english modes are meant
    to change script on purpose so they are exempt. Skipped on very short input where a
    handful of tokens make the ratio noisy."""
    if mode not in SCRIPT_FLIP_MODES:
        return False
    if len(text.split()) < SCRIPT_FLIP_MIN_TOKENS:
        return False
    in_ratio, out_ratio = latin_ratio(text), latin_ratio(out)
    return ((in_ratio >= SCRIPT_FLIP_HIGH and out_ratio <= SCRIPT_FLIP_LOW)
            or (in_ratio <= SCRIPT_FLIP_LOW and out_ratio >= SCRIPT_FLIP_HIGH))


def word_drift_detected(mode: str, text: str, out: str, strict: bool = True) -> bool:
    """True when cleanup dropped or introduced a word -- the failure a loose length-ratio
    check misses because a reworded reply can land within the character allowance. Evaluated
    ahead of length_ok/script_flipped so its reason wins when more than one guardrail trips.
    `strict` (refine.strict_word_guard) also rejects a moved, dropped or doubled copy of a word
    that still appears somewhere, which the presence check alone lets through."""
    if mode not in WORD_DRIFT_MODES:
        return False
    if strict:
        return word_sequence_changed(text, out)
    missing, added = word_drift(text, out)
    return bool(missing or added)


def _numbers(text: str) -> list[str]:
    return [found.rstrip(".")
            for found in _NUMBER_OR_DOT_NAME.findall(unicodedata.normalize("NFC", text))]


def number_changed(mode: str, text: str, out: str) -> bool:
    """True when the numbers and the names that start with a full stop in `out` are not exactly
    those of `text`, in the same order. The word check splits words at a point, a comma and a
    colon, so to it ".5" is "5", "5:30" is "5 30", and "4 4 8 2" may lose a 4 as a word said twice.
    Strict on purpose: a tidier way to write a number is a change too, since what is pasted then
    has it as heard. Not seen: a mark between two whole numbers ("5 ,600" to "5 600")."""
    return mode in NUMBER_MODES and _numbers(text) != _numbers(out)


def length_ok(mode: str, text: str, out: str) -> bool:
    if mode == "english":
        return True  # translation legitimately changes length
    allowance = max(MIN_ALLOWANCE_CHARS, ALLOWANCE_FRACTION * len(text))
    delta = len(out) - len(text)
    if mode == "formal":
        return delta <= allowance  # tightening may shorten as much as it likes
    return abs(delta) <= allowance


def prepare_input(text: str) -> tuple[str, bool]:
    """The transcript with any repetition loop trimmed out, and whether one was.

    The raw text is whisper's, not the refiner's, but a hallucinated repetition loop can just
    as easily be sitting in it; trimmed once, up front, so every fallback returns text that was
    never going to re-paste an untrimmed loop it could fix for free."""
    trimmed_text, input_notes = trim_repetition_loops(text)
    return trimmed_text, bool(input_notes)


def fallback_result(trimmed_text: str, reason: str, backend: str,
                    input_loop_trimmed: bool) -> RefineResult:
    """The refiner was asked and its answer was rejected or never came: hand back the input.

    input_loop_trimmed is carried on every RefineResult a refine call returns (even a real
    fallback for some other reason), so a caller can tell a loop was trimmed out of the pasted
    text even when `reason` holds something else: reason can only ever report one thing, and a
    real fallback reason always wins that slot."""
    return RefineResult(text=trimmed_text, used_fallback=True, reason=reason, backend=backend,
                        loop_trimmed=input_loop_trimmed)


def guard_reply(trimmed_text: str, reply: str, mode: str, backend: str,
                input_loop_trimmed: bool, strict_word_guard: bool = True) -> RefineResult:
    """Judge a model's reply against the (already trimmed) input and decide what to paste."""
    out = reply.strip()
    if not out:
        return fallback_result(trimmed_text, "empty", backend, input_loop_trimmed)
    # Trimmed here, but not acted on yet: a self-repeating hallucination the model
    # faithfully reproduced would otherwise still look, to the length/script checks below,
    # like the model rewrote or shortened the text, which it did not. The other guardrails
    # still run on the trimmed pair, though, because a loop is not a licence to skip them:
    # a reply that both loops AND drops or translates real content must still fall back on
    # that failure, not quietly report "repetition_loop" as if trimming were all that
    # happened to it.
    # The reply can also be the input said twice over (a doubled
    # transcript, cause unknown). Checked FIRST, against the input, so it needs no word
    # floor: neither word_drift (presence only: X and X+X have one token set) nor length_ok
    # (its allowance never drops below 15 characters) sees a short doubled reply.
    out, echo_notes = collapse_input_echo(trimmed_text, out)
    # Then the loop trim. A whole-utterance repeat in the reply is collapsed only when the
    # input was not itself one: the refiner has no audio to tell a real "oh my god, oh my
    # god" from a duplicate, but it can tell that it was never given a doubling, so it may
    # never ADD one and never gets to delete one the speaker said.
    input_is_repeat = bool(collapse_whole_repeat(trimmed_text)[1])
    out, out_notes = trim_repetition_loops(out, collapse_repeat=not input_is_repeat)
    out_notes = echo_notes + out_notes
    if word_drift_detected(mode, trimmed_text, out, strict_word_guard):
        return fallback_result(trimmed_text, REASON_WORD_DRIFT, backend, input_loop_trimmed)
    if not length_ok(mode, trimmed_text, out):
        return fallback_result(trimmed_text, REASON_LENGTH_RATIO, backend, input_loop_trimmed)
    if script_flipped(mode, trimmed_text, out):
        return fallback_result(trimmed_text, REASON_SCRIPT_FLIP, backend, input_loop_trimmed)
    # Last, so this reason means that no other check saw it (scripts/eval_number_check.py counts it).
    if number_changed(mode, trimmed_text, out):
        return fallback_result(trimmed_text, REASON_NUMBER_CHANGED, backend, input_loop_trimmed)
    if out_notes:
        return RefineResult(text=out, used_fallback=False, reason=REPETITION_LOOP_REASON,
                            backend=backend, loop_trimmed=True)
    return RefineResult(text=out, used_fallback=False, reason="", backend=backend,
                        loop_trimmed=input_loop_trimmed)
