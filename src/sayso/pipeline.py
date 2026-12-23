"""From whisper's text to the text that gets pasted. One function, used by the local session and
by any host application built on this engine, so a rule added for one side (the short-clean skip, a
guardrail) is a rule on both sides. Pure: no I/O, no threads; the refiner is injected."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable

from .config import HINDI_SCRIPT_ROMAN, RefineCfg
from .names import NameCorrector
from .refine.basic import BasicRefiner
from .roman import Romanized, to_roman
from .textnorm import fix_sentence_enders, normalize
from .textstats import (REPETITION_LOOP_REASON, has_whole_repeat_note, is_short_and_clean,
                        trim_repetition_loops)

SKIP_SHORT_CLEAN = "short_clean"
# Not a guardrail fallback (used_fallback stays False, same as SKIP_SHORT_CLEAN): the refiner
# was never even asked, so there is nothing to fall back from. See OllamaRefiner.should_yield.
SKIP_YIELD_GPU_BUSY = "yield:gpu_busy"


@dataclass(frozen=True)
class Finalized:
    text: str            # what gets pasted: refined (or raw on fallback), then normalized
    raw: str             # whisper's text as it arrived, untouched (audit trail)
    skipped: str         # "" or SKIP_SHORT_CLEAN: the refiner was not asked at all
    used_fallback: bool  # the refiner was asked and its answer was rejected or never came
    reason: str          # the refiner's fallback reason ("timeout", "word_drift", ...) or ""
    refine_ms: int
    refine_backend: str
    # True whenever trim_repetition_loops actually changed something, on either side (the raw
    # input, or the refiner's own reply), independently of `reason`: `reason` can only ever
    # report one thing, and a real fallback reason (word_drift, say) wins that slot over
    # "repetition_loop", which would otherwise make a trim that happened alongside a real
    # fallback invisible even though the pasted text still benefited from it.
    loop_trimmed: bool = False
    # True when the raw text was collapsed as a whole-utterance duplicate, which only ever happens
    # because its words/s was implausible for the clip (the collapse is conditional on it). Kept
    # on its own so the pre-collapse rate is still visible after the text is shortened.
    collapsed_implausible_rate: bool = False
    # Only ever non-empty alongside skipped == SKIP_YIELD_GPU_BUSY: who should_yield() named as
    # holding the GPU, for a caller (a health endpoint) that wants that name before the next
    # keepalive tick refreshes it on its own.
    yield_holding: tuple[str, ...] = ()
    # How many known names names.py turned back into their Latin spelling (a count only: the
    # names themselves never go on a record or into a log).
    names_corrected: int = 0
    # True when the refiner's answer was rejected (or never came) and the pasted text is the
    # Basic tier's cleaning of the transcript rather than the transcript itself.
    fallback_basic: bool = False
    # With refine.hindi_script = "roman": how many Devanagari words were written in Roman script
    # (a count only), and the reason code when the text was left as it was (see roman/).
    romanized: int = 0
    roman_reason: str = ""


def wants_roman(cfg: RefineCfg) -> bool:
    """Whether this dictation's Hindi words are written in Roman script: the setting says so and
    the mode is not `hindi`, which asks for every word in Devanagari and wins."""
    return getattr(cfg, "hindi_script", "") == HINDI_SCRIPT_ROMAN and cfg.mode != "hindi"


def roman_step(text: str, cfg: RefineCfg, names: NameCorrector | None,
               capitalize: bool) -> Romanized | None:
    """The Roman script step (see `wants_roman`), or None when this dictation does not take it.
    Runs after names.py, so a name it wrote in Latin letters is already Latin and stays exactly
    as it is, and before `normalize`, so a sentence whose last word is now Latin ends in ".".
    The Dictionary's own Devanagari words go in as they are written; `to_roman` folds them
    inside its guard, once for each version of the Dictionary."""
    if not wants_roman(cfg):
        return None
    kept = getattr(names, "kept_words", ()) if names is not None else ()
    return to_roman(text, kept=kept, capitalize=capitalize)


def roman_original(original: str, kept: Iterable[str] = ()) -> str:
    """A dictation's words before clean-up as Use Original puts them back (original.py) when that
    dictation wrote its Hindi words in Roman script: through the same step as the pasted text,
    with `kept`, the Dictionary's own Devanagari words, as listed, and with no capital, since the
    original is the words as heard and a capital is the clean-up's. Each sentence then ends in
    the mark of its last word's script, as in the pasted text (a danda after a word in Roman
    script is a full stop, with a space before a number or a name such as .env right after it),
    also when the step had no word to write. Nothing else changes, not a space and not a name.
    When the step fails closed (a letter it does not know, its guard, or a bug), the original as
    it is, marks included. The history keeps the words as heard, for Show Original."""
    roman = to_roman(original, kept=kept, capitalize=False)
    if roman.reason:
        return original
    return fix_sentence_enders(roman.text)


def finalize(raw: str, cfg: RefineCfg, refiner,
             clock: Callable[[], float] = time.perf_counter,
             audio_s: float | None = None,
             names: NameCorrector | None = None) -> Finalized:
    backend = getattr(refiner, "name", "?")

    def named(text: str) -> tuple[str, int]:
        # Applied to whatever text is about to be normalized, on every path that returns one
        # (short-clean, yielding, refined, refiner fallback, "none" backend), and never to the
        # text the refiner is asked about: the model sees exactly what whisper wrote. Run it
        # before normalize, so the final danda or full stop is chosen after a name is fixed.
        return names.correct(text) if names else (text, 0)

    def finish(text: str, capitalize: bool) -> tuple[str, int, dict]:
        # Names, then the Roman script step, then normalize: the same order on every path, and
        # never on the text the refiner is asked about (its guards compare scripts). Capitals
        # only where a clean-up tier had the text, as that tier capitalises a Latin word: after
        # a clean-up, and on the short-clean skip, where the tier judged the line already clean.
        # Returns the text, the names count and the Finalized fields of the Roman script step.
        text, corrected = named(text)
        roman = roman_step(text, cfg, names, capitalize)
        fields = {}
        if roman is not None:
            text = roman.text
            fields = {"romanized": roman.words, "roman_reason": roman.reason}
        return normalize(text), corrected, fields

    # A hallucinated repetition loop is whisper's own failure, not the refiner's, and can
    # already be sitting in `raw` before anything else here sees it: the short-clean skip below
    # pastes `raw` more or less verbatim, and a "none" backend's refiner is a pure passthrough
    # that would otherwise never trim anything at all. Trimmed once, here, so every path
    # benefits; `Finalized.raw` stays the true, untouched text whisper produced, for the
    # audit trail, and the refiner (when one actually runs) does its own additional trim on its
    # own reply, because a loop can originate there too, independently of the input it saw.
    # `audio_s` (the clip's length, when the caller has it) is what licenses collapsing a whole
    # utterance said twice: only an implausible words/s for the clip does (see
    # trim_repetition_loops). Without it only the run trim happens.
    trimmed_raw, loop_notes = trim_repetition_loops(raw, audio_s)
    raw_loop_trimmed = bool(loop_notes)
    collapsed_rate = has_whole_repeat_note(loop_notes)
    # Whether this trim is worth reporting as a *reason*: it is real information (a
    # hallucination was caught and the pasted text changed because of it), so it must survive
    # onto Finalized.reason rather than being thrown away with the notes -- that was the bug
    # (loop:trimmed never showed for a whisper-side loop on the skip, "none", or
    # already-fine-on-the-refiner-side paths, which is most of them, since these are STT
    # hallucinations, not refiner ones). loop_trimmed (below) is the fuller picture: it stays
    # true even when a real fallback reason takes this slot instead.
    loop_reason = REPETITION_LOOP_REASON if raw_loop_trimmed else ""
    # The Basic tier is excluded: a short, clean line still wants its capital and its end mark.
    if cfg.backend not in ("none", "basic") and is_short_and_clean(trimmed_raw, cfg.skip_short_words):
        # Already clean and short enough that the refiner could only hurt or waste time. Cheaper
        # than the yield check below too (no /api/ps round trip), so it runs first. Capitals only
        # when a clean-up tier runs: with clean-up off the refiner is the "none" one, whatever
        # tier the settings keep for when it comes back, and Off changes no case.
        text, corrected, roman_fields = finish(trimmed_raw, capitalize=backend != "none")
        return Finalized(text, raw, SKIP_SHORT_CLEAN, False, loop_reason, 0,
                         backend, loop_trimmed=raw_loop_trimmed,
                         collapsed_implausible_rate=collapsed_rate, names_corrected=corrected,
                         **roman_fields)
    # Optional: only OllamaRefiner (or a double standing in for it) defines this. A refiner
    # that gives way to other GPU work rather than fight it for the refiner's slot is skipped
    # here exactly like the short-clean case above -- not a guardrail fallback, since it was
    # never asked at all -- and the raw text still gets its loop trim and normalize.
    should_yield = getattr(refiner, "should_yield", None)
    if cfg.backend != "none" and should_yield is not None:
        try:
            yielding, holding = should_yield()
        except Exception:  # noqa: BLE001 - a broken yield check must never block a dictation
            yielding, holding = False, []
        if yielding:
            # The model is not asked, but the Basic rules are cheap and need no GPU.
            yield_text, yield_basic = trimmed_raw, False
            if cfg.fallback == "basic":
                basic = BasicRefiner.from_cfg(cfg).refine(trimmed_raw, cfg.mode)
                yield_text, yield_basic = basic.text, not basic.used_fallback
            text, corrected, roman_fields = finish(yield_text, capitalize=yield_basic)
            return Finalized(text, raw, SKIP_YIELD_GPU_BUSY, False, loop_reason,
                             0, backend, loop_trimmed=raw_loop_trimmed,
                             collapsed_implausible_rate=collapsed_rate,
                             yield_holding=tuple(holding), names_corrected=corrected,
                             fallback_basic=yield_basic, **roman_fields)
    t0 = clock()
    result = refiner.refine(trimmed_raw, cfg.mode)
    refine_ms = int((clock() - t0) * 1000)
    # The refiner's own reason wins when it has one (a real fallback, or its own separate
    # repetition-loop trim on its reply): only fall back to reporting the raw-side trim when
    # the refiner did not already report something. loop_trimmed, unlike reason, does not have
    # to choose: it is true if either side trimmed anything at all.
    reason = result.reason or loop_reason
    loop_trimmed = raw_loop_trimmed or result.loop_trimmed
    result_text, fallback_basic = result.text, False
    if result.used_fallback and cfg.fallback == "basic" and backend != "basic":
        # The model's answer was rejected: paste the transcript with the Basic rules applied
        # instead of bare. Basic has its own guards and returns the transcript untouched if
        # they trip, so this can never be worse than the raw fallback it replaces.
        basic = BasicRefiner.from_cfg(cfg).refine(result.text, cfg.mode)
        result_text, fallback_basic = basic.text, not basic.used_fallback
    cleaned = backend != "none" and (not result.used_fallback or fallback_basic)
    text, corrected, roman_fields = finish(result_text, capitalize=cleaned)
    return Finalized(text, raw, "", result.used_fallback, reason,
                     refine_ms, result.backend or backend, loop_trimmed=loop_trimmed,
                     collapsed_implausible_rate=collapsed_rate, names_corrected=corrected,
                     fallback_basic=fallback_basic, **roman_fields)
