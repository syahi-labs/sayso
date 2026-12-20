"""finalize(): the one path from whisper's text to pasted text, shared by the Mac and the server."""
import dataclasses

from fakes import FakeRefiner, YieldingRefiner

from sayso.config import RefineCfg
from sayso.pipeline import SKIP_SHORT_CLEAN, SKIP_YIELD_GPU_BUSY, Finalized, finalize
from sayso.refine.none import NoneRefiner


def ticking(step=0.05):
    t = [0.0]

    def clock():
        t[0] += step
        return t[0]

    return clock


def test_refiner_output_is_normalized_and_timed():
    ref = FakeRefiner(out="Hello there.")
    fin = finalize("um hello there", RefineCfg(backend="ollama", fallback="raw"), ref, clock=ticking())
    assert isinstance(fin, Finalized)
    assert fin.text == "Hello there." and fin.raw == "um hello there"
    assert fin.used_fallback is False and fin.reason == "" and fin.skipped == ""
    assert fin.refine_ms == 50
    assert fin.refine_backend == "fake-ref"
    assert ref.modes == ["clean"]


def test_short_clean_transcript_skips_the_refiner():
    ref = FakeRefiner(out="SHOULD NOT BE USED")
    fin = finalize("supplier का कोई message आया", RefineCfg(backend="ollama", skip_short_words=8), ref)
    assert fin.skipped == SKIP_SHORT_CLEAN
    assert fin.text == "supplier का कोई message आया"
    assert fin.used_fallback is False and fin.reason == "" and fin.refine_ms == 0
    assert ref.modes == []


def test_refiner_fallback_keeps_raw_text_and_names_the_reason():
    ref = FakeRefiner(fallback=True)
    fin = finalize("um hello there client is asking about the budget again today",
                   RefineCfg(backend="ollama", fallback="raw"), ref)
    assert fin.used_fallback is True and fin.reason == "boom"
    assert fin.text == "um hello there client is asking about the budget again today"


def test_backend_none_never_skips_and_still_normalizes():
    cfg = RefineCfg(backend="none", skip_short_words=8)
    fin = finalize("  hello  there ", cfg, NoneRefiner(), clock=ticking())
    assert fin.skipped == "" and fin.used_fallback is False
    assert fin.text == "hello there"
    assert fin.refine_backend == "none"
    assert fin.refine_ms == 50


def test_backend_none_trims_a_repetition_loop_and_reports_the_reason():
    """A "none" backend's refiner is a pure passthrough that never trims anything on its own,
    and never sets a reason either; finalize() trims once at the top so this path benefits
    too, not just a real refiner's, and must report the reason itself since NoneRefiner never
    would (this was the bug: the trim happened but the reason was thrown away)."""
    cfg = RefineCfg(backend="none")
    raw = "start " + "loop loop loop loop loop loop " + "end"
    fin = finalize(raw, cfg, NoneRefiner())
    assert fin.text == "start loop end"
    assert fin.raw == raw  # the audit trail keeps the true, untouched raw whisper produced
    assert fin.reason == "repetition_loop"
    assert fin.used_fallback is False  # trimming is not a fallback


def test_short_clean_skip_trims_a_repetition_loop_and_reports_the_reason():
    """The refiner is never asked on this path either, so the same trim has to happen ahead
    of the skip check, not just ahead of a real refiner call, and the same reason must survive
    alongside the "short_clean" skip reason rather than being overwritten by it."""
    ref = FakeRefiner(out="SHOULD NOT BE USED")
    raw = "loop loop loop loop loop loop"
    fin = finalize(raw, RefineCfg(backend="ollama", skip_short_words=8), ref)
    assert fin.skipped == SKIP_SHORT_CLEAN
    assert fin.text == "loop"
    assert fin.raw == raw
    assert fin.reason == "repetition_loop"
    assert ref.modes == []


def test_short_clean_skip_with_no_loop_reports_no_reason():
    ref = FakeRefiner(out="SHOULD NOT BE USED")
    fin = finalize("supplier का कोई message आया", RefineCfg(backend="ollama", skip_short_words=8), ref)
    assert fin.skipped == SKIP_SHORT_CLEAN
    assert fin.reason == ""


def test_refiners_own_reason_wins_over_a_raw_side_loop_but_loop_trimmed_still_shows():
    """When the refiner itself reports a real reason (a fallback, or its own separate trim on
    its reply), that wins over the raw-side trim's reason in the single reason slot: only fall
    back to reporting the raw-side trim there when the refiner did not already report
    something. loop_trimmed does not have to choose, and must stay true regardless, or the fact
    that a loop was trimmed out of the pasted text would be invisible whenever a fallback for
    some other reason happens to also be in play."""
    ref = FakeRefiner(fallback=True)  # FakeRefiner's fallback reason is "boom"
    raw = "start " + "loop loop loop loop loop loop " + "end so it stays long enough to refine"
    fin = finalize(raw, RefineCfg(backend="ollama", fallback="raw"), ref)
    assert fin.used_fallback is True
    assert fin.reason == "boom"
    assert fin.loop_trimmed is True


def test_finalized_raw_field_keeps_the_untouched_original_even_when_trimmed():
    """fin.text is trimmed; fin.raw (the audit trail) is not, so a human reading history.jsonl
    can still see exactly what whisper produced, loop and all."""
    ref = FakeRefiner(out="fine")
    raw = "loop loop loop loop loop loop end"
    fin = finalize(raw, RefineCfg(backend="ollama", fallback="raw"), ref)
    assert fin.raw == raw


def test_mode_travels_to_the_refiner():
    ref = FakeRefiner(out="x")
    finalize("um one two three four five six seven eight nine ten", dataclasses.replace(RefineCfg(backend="ollama", fallback="raw"), mode="formal"), ref)
    assert ref.modes == ["formal"]


# ---- yield-to-gpu-work: skip the refiner instantly rather than fight another GPU job ---------

def test_a_yielding_refiner_skips_instantly_and_returns_normalized_raw_text():
    ref = YieldingRefiner(out="SHOULD NOT BE USED")
    raw = "  um hello there this is a perfectly ordinary long dictation  "
    fin = finalize(raw, RefineCfg(backend="ollama", fallback="raw"), ref, clock=ticking())
    assert fin.skipped == SKIP_YIELD_GPU_BUSY
    assert fin.text == "um hello there this is a perfectly ordinary long dictation"
    assert fin.used_fallback is False and fin.reason == ""
    assert fin.refine_ms == 0
    assert ref.modes == []  # the refiner itself is never called
    assert fin.yield_holding == ("qwen3-coder:30b-64k",)


def test_yield_skip_still_trims_a_repetition_loop_and_reports_the_reason():
    ref = YieldingRefiner()
    raw = "start " + "loop loop loop loop loop loop " + "end so it stays long enough to refine"
    fin = finalize(raw, RefineCfg(backend="ollama", fallback="raw"), ref)
    assert fin.skipped == SKIP_YIELD_GPU_BUSY
    assert fin.text == "start loop end so it stays long enough to refine"
    assert fin.reason == "repetition_loop"


def test_the_short_clean_skip_wins_over_the_yield_check_and_never_asks_it():
    """Already clean and short enough that the refiner could only hurt or waste time: no need
    to spend an /api/ps round trip finding that out too."""
    ref = YieldingRefiner()
    fin = finalize("supplier का कोई message आया", RefineCfg(backend="ollama", skip_short_words=8), ref)
    assert fin.skipped == SKIP_SHORT_CLEAN
    assert ref.yield_calls == 0


def test_a_non_yielding_refiner_is_asked_and_then_refines_normally():
    ref = YieldingRefiner(yielding=False, out="Hello there.")
    fin = finalize("um hello there client is asking about the budget again today", RefineCfg(backend="ollama", fallback="raw"), ref)
    assert fin.skipped == ""
    assert fin.text == "Hello there."
    assert ref.yield_calls == 1


def test_a_refiner_with_no_should_yield_method_is_asked_as_before():
    """NoneRefiner and FakeRefiner (most of this test file) have no should_yield at all: the
    check must be optional, not a hard requirement every refiner now has to implement."""
    ref = FakeRefiner(out="Hello there.")
    assert not hasattr(ref, "should_yield")
    fin = finalize("um hello there client is asking about the budget again today", RefineCfg(backend="ollama", fallback="raw"), ref)
    assert fin.skipped == "" and fin.text == "Hello there."


def test_backend_none_never_asks_the_yield_check():
    cfg = RefineCfg(backend="none")
    fin = finalize("hello there", cfg, NoneRefiner())  # NoneRefiner has no should_yield anyway
    assert fin.skipped == ""
    ref2 = YieldingRefiner()
    # Even a "none"-backend caller handing in a refiner that DOES have should_yield (unusual,
    # but not impossible) must not have it consulted: backend "none" is a pure passthrough.
    fin2 = finalize("hello there", RefineCfg(backend="none"), ref2)
    assert fin2.skipped == "" and ref2.yield_calls == 0


def test_a_broken_should_yield_falls_back_to_attempting_the_refine():
    class BrokenRefiner(FakeRefiner):
        def should_yield(self):
            raise RuntimeError("boom")
    ref = BrokenRefiner(out="Hello there.")
    fin = finalize("um hello there client is asking about the budget again today", RefineCfg(backend="ollama", fallback="raw"), ref)
    assert fin.skipped == "" and fin.text == "Hello there."


def test_finalized_is_frozen():
    fin = finalize("a b c d e f g h i j", RefineCfg(backend="ollama", fallback="raw"), FakeRefiner(out="ok"))
    try:
        fin.text = "changed"
    except dataclasses.FrozenInstanceError:
        return
    raise AssertionError("Finalized must be frozen")


# ---- whole-utterance duplication on whisper's raw text  ---------------------

REPEATED = "The courier is running late. We can wait. The courier is running late. We can wait."
REPEATED_ONCE = "The courier is running late. We can wait."


def test_a_doubled_raw_transcript_is_collapsed_on_the_short_clean_skip():
    ref = FakeRefiner(out="SHOULD NOT BE USED")
    # The tokenizer splits "It's" in two, so the collapsed text counts 9 tokens, not 8.
    fin = finalize(REPEATED, RefineCfg(backend="ollama", skip_short_words=10), ref, audio_s=2.58)
    assert fin.skipped == SKIP_SHORT_CLEAN
    assert fin.text == REPEATED_ONCE
    assert fin.raw == REPEATED  # the audit trail keeps what whisper really produced
    assert fin.reason == "repetition_loop" and fin.loop_trimmed is True
    assert ref.modes == []


def test_a_doubled_raw_transcript_is_collapsed_before_the_refiner_sees_it():
    seen = []

    class Recording(FakeRefiner):
        def refine(self, text, mode):
            seen.append(text)
            return super().refine(text, mode)

    fin = finalize(REPEATED, RefineCfg(backend="ollama", skip_short_words=0), Recording(out=REPEATED_ONCE), audio_s=2.58)
    assert seen == [REPEATED_ONCE]
    assert fin.text == REPEATED_ONCE and fin.loop_trimmed is True


def test_a_doubled_raw_transcript_is_collapsed_on_the_none_backend():
    fin = finalize(REPEATED, RefineCfg(backend="none"), NoneRefiner(), audio_s=2.58)
    assert fin.text == REPEATED_ONCE
    assert fin.reason == "repetition_loop" and fin.loop_trimmed is True
    assert fin.used_fallback is False


def test_a_doubled_raw_transcript_is_collapsed_when_the_refiner_yields():
    fin = finalize(REPEATED, RefineCfg(backend="ollama", skip_short_words=0), YieldingRefiner(), audio_s=2.58)
    assert fin.skipped == SKIP_YIELD_GPU_BUSY
    assert fin.text == REPEATED_ONCE and fin.loop_trimmed is True


def test_a_guardrail_fallback_never_re_pastes_a_doubled_raw_transcript():
    """The refiner falls back to the text it was given, which is already the collapsed one."""
    fin = finalize(REPEATED, RefineCfg(backend="ollama", skip_short_words=0), FakeRefiner(fallback=True), audio_s=2.58)
    assert fin.used_fallback is True and fin.text == REPEATED_ONCE
    assert fin.loop_trimmed is True


def test_legitimate_short_repetition_passes_through_finalize_untouched():
    for raw in ("haan haan", "bye bye", "very very good", "PIN 1234 1234"):
        fin = finalize(raw, RefineCfg(backend="ollama", skip_short_words=8), FakeRefiner())
        assert fin.text == raw and fin.loop_trimmed is False and fin.reason == ""


def test_the_collapse_is_recorded_as_rate_driven_on_finalized():
    fin = finalize(REPEATED, RefineCfg(backend="none"), NoneRefiner(), audio_s=2.58)
    assert fin.collapsed_implausible_rate is True


def test_without_audio_s_a_doubled_transcript_is_left_alone():
    fin = finalize(REPEATED, RefineCfg(backend="none"), NoneRefiner())
    assert fin.text == REPEATED and fin.loop_trimmed is False
    assert fin.collapsed_implausible_rate is False


def test_a_chant_at_a_plausible_rate_is_untouched_by_finalize():
    chant = "जय श्री राम जय श्री राम"
    fin = finalize(chant, RefineCfg(backend="none"), NoneRefiner(), audio_s=2.0)
    assert fin.text == chant and fin.loop_trimmed is False
    assert fin.collapsed_implausible_rate is False


def test_a_run_loop_trim_is_not_reported_as_rate_driven():
    fin = finalize("loop loop loop loop loop loop", RefineCfg(backend="ollama", skip_short_words=8), FakeRefiner(),
                   audio_s=1.0)
    assert fin.loop_trimmed is True and fin.collapsed_implausible_rate is False


def test_audio_s_is_handed_to_the_raw_trim_only_not_to_the_refiner():
    """The refiner has no audio: it gets the already-collapsed text and decides its own reply."""
    seen = []

    class Recording(FakeRefiner):
        def refine(self, text, mode):
            seen.append(text)
            return super().refine(text, mode)

    finalize(REPEATED, RefineCfg(backend="ollama", skip_short_words=0), Recording(out=REPEATED_ONCE), audio_s=2.58)
    assert seen == [REPEATED_ONCE]
