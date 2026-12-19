"""Tests for scripts/asr_bench/, the model-agnostic ASR bake-off harness.

`scripts/` is not a package under `src/` and is not on `pyproject.toml`'s own `pythonpath`
(that list is for `from fakes import ...` and stays untouched here); the `sys.path` insert
below is the one sanctioned way to import the harness from a test file.

Everything below drives the harness with fakes only: no real model, no GPU, no network, no
audio file ever actually read from disk.
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from asr_bench.adapters import AsrResult
from asr_bench.report import gate_all, render_markdown, score_records
from asr_bench.runner import BenchItem, load_manifest, run_candidate
from asr_bench.scoring import Accumulator, align_ref_to_hyp, load_passages, tokenize

PASSAGES_MD = """\
## P01
Categories: hindi-heavy, names
Names: Savita
Reference: Savita ने आज दोपहर को vendor को ईमेल भेजा, delivery परसों है।

## P02
Categories: hinglish
Names:
Reference: कल बारिश बहुत तेज़ हो गई थी, हम लोग घर पर ही रुक गए।

## P03
Categories: hinglish, ca
Names: Vivek
Reference: Vivek ने invoice भेजा है, GST number एक बार फिर से check कर लेना।
"""


def write_passages(tmp_path: Path, text: str = PASSAGES_MD) -> Path:
    p = tmp_path / "passages.md"
    p.write_text(text, encoding="utf-8")
    return p


def items_from(tmp_path: Path) -> list[BenchItem]:
    passages = load_passages(write_passages(tmp_path))
    return [
        BenchItem(
            passage_id=pid,
            audio_path=tmp_path / f"{pid}.wav",
            reference=p.reference,
            categories=list(p.categories),
            names=list(p.names),
        )
        for pid, p in passages.items()
    ]


# ---- fake adapters: no model, no GPU, no file ever read -----------------------------------


class PerfectAdapter:
    """Echoes the exact reference text for every passage, keyed by the audio path's stem (the
    passage id) rather than by reading the (nonexistent) file."""

    name = "perfect"

    def __init__(self, references: dict[str, str]):
        self._references = references
        self.warmups = 0
        self.closes = 0

    def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
        return AsrResult(text=self._references[audio_path.stem], language="hi", backend=self.name)

    def warmup(self) -> float:
        self.warmups += 1
        return 0.0

    def close(self) -> None:
        self.closes += 1


class FakeClock:
    """A deterministic, injectable clock: each call advances by a fixed step. No real sleeping
    anywhere in this test file."""

    def __init__(self, step: float = 0.1):
        self._t = 0.0
        self._step = step

    def __call__(self) -> float:
        now = self._t
        self._t += self._step
        return now


class _NamedAdapter:
    """A fake adapter with a caller-chosen candidate name."""

    def __init__(self, name: str, responses: dict[str, str]):
        self.name = name
        self._responses = responses
        self.warmups = 0
        self.closes = 0

    def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
        return AsrResult(text=self._responses[audio_path.stem], language="hi", backend=self.name)

    def warmup(self) -> float:
        self.warmups += 1
        return 0.0

    def close(self) -> None:
        self.closes += 1


class RaisingAdapter:
    """Raises on every call to transcribe(); used to prove run_candidate scores a failure as a
    full miss and keeps going, instead of aborting the whole run."""

    name = "flaky"

    def __init__(self, message: str = "boom"):
        self._message = message
        self.warmups = 0
        self.closes = 0
        self.calls = 0

    def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
        self.calls += 1
        raise RuntimeError(self._message)

    def warmup(self) -> float:
        self.warmups += 1
        return 0.0

    def close(self) -> None:
        self.closes += 1


class VramTrackingAdapter:
    """Records, in call order, whether vram_reset ran immediately before each transcribe()."""

    name = "vram-tracker"

    def __init__(self, references: dict[str, str]):
        self._references = references
        self.reset_seen_before_call: list[bool] = []
        self._reset_flag = False

    def note_reset(self) -> None:
        self._reset_flag = True

    def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
        self.reset_seen_before_call.append(self._reset_flag)
        self._reset_flag = False
        return AsrResult(text=self._references[audio_path.stem], language="hi", backend=self.name)

    def warmup(self) -> float:
        return 0.0

    def close(self) -> None:
        pass


# ---- manifest loading -----------------------------------------------------------------------


def test_load_passages_parses_categories_names_and_reference(tmp_path):
    passages = load_passages(write_passages(tmp_path))
    assert list(passages.keys()) == ["P01", "P02", "P03"]
    assert passages["P01"].categories == ["hindi-heavy", "names"]
    assert passages["P01"].names == ["Savita"]
    assert passages["P01"].reference.startswith("Savita ने आज दोपहर")
    assert passages["P02"].names == []


def test_load_manifest_builds_one_item_per_passage_with_audio_path(tmp_path):
    manifest = load_manifest(write_passages(tmp_path), audio_dir=tmp_path)
    assert [item.passage_id for item in manifest] == ["P01", "P02", "P03"]
    assert manifest[0].audio_path == tmp_path / "P01.wav"
    assert manifest[0].names == ["Savita"]
    # no audio file was ever written to tmp_path; load_manifest must not have tried to read one
    assert not manifest[0].audio_path.exists()


def test_load_manifest_raises_on_a_passage_with_an_empty_reference(tmp_path):
    text = "## P01\nCategories: hinglish\nNames:\nReference:\n"
    try:
        load_manifest(write_passages(tmp_path, text), audio_dir=tmp_path)
        assert False, "expected ValueError for an empty reference"
    except ValueError as exc:
        assert "P01" in str(exc)


def test_load_manifest_raises_on_a_punctuation_only_reference(tmp_path):
    # NIT N1: the guard checks tokenize(reference), not a plain string emptiness test, so a
    # reference that is only punctuation (nothing tokenize would ever keep) is caught too.
    text = "## P01\nCategories: hinglish\nNames:\nReference: ...\n"
    try:
        load_manifest(write_passages(tmp_path, text), audio_dir=tmp_path)
        assert False, "expected ValueError for a punctuation-only reference"
    except ValueError as exc:
        assert "P01" in str(exc)


# ---- the parser's strictness ----------------------------------------------------------------


def test_parser_ignores_malformed_headers(tmp_path):
    text = (
        "### P01\n"
        "Reference: three hashes, not a passage header\n\n"
        "## Passage 1\n"
        "Reference: no P-number, not a passage header\n\n"
        "## P02 extra words\n"
        "Reference: trailing text after the id, not a passage header\n\n"
        "## P03\n"
        "Categories: hinglish\n"
        "Names:\n"
        "Reference: this is the only real passage\n"
    )
    passages = load_passages(write_passages(tmp_path, text))
    assert list(passages.keys()) == ["P03"]


def test_parser_a_non_matching_hash_line_flushes_and_ends_the_current_passage(tmp_path):
    text = (
        "## P01\n"
        "Categories: hinglish\n"
        "Reference: real one\n"
        "\n"
        "## Notes, not a passage header\n"
        "Categories: should-be-ignored\n"
        "Reference: also ignored\n"
        "\n"
        "## P02\n"
        "Reference: second real one\n"
    )
    passages = load_passages(write_passages(tmp_path, text))
    assert list(passages.keys()) == ["P01", "P02"]
    assert passages["P01"].reference == "real one"
    assert passages["P01"].categories == ["hinglish"]
    assert passages["P02"].reference == "second real one"
    assert passages["P02"].categories == []  # never picked up the stray "should-be-ignored"


def test_parser_has_no_continuation_lines(tmp_path):
    text = (
        "## P01\n"
        "Categories: hinglish\n"
        "Names:\n"
        "Reference: first line only\n"
        "this line must not be appended to the reference\n"
    )
    passages = load_passages(write_passages(tmp_path, text))
    assert passages["P01"].reference == "first line only"


# ---- tokenisation: punctuation set -----------------------------------------------------------


def test_tokenize_keeps_percent_sign():
    assert tokenize("50% ठीक है") == ["50%", "ठीक", "है"]


def test_tokenize_strips_danda_and_double_danda():
    assert tokenize("राम गया।") == ["राम", "गया"]
    assert tokenize("जय हो॥") == ["जय", "हो"]


# ---- scoring, hand-computed (mirrors the reference scorer's own self-test) --------


def test_scoring_perfect_transcript_is_zero_error():
    ref = tokenize("मुझे कल client से meeting करनी है Savita के साथ।")
    acc = Accumulator()
    acc.add(ref, ref, ["Savita"])
    assert acc.wer() == 0.0
    assert acc.eng_kept_rate() == 1.0
    assert acc.translit_count == 0
    assert acc.name_accuracy() == 1.0


def test_scoring_transliteration_is_counted_not_confused_with_deletion():
    ref = tokenize("मुझे कल client से meeting करनी है Savita के साथ।")
    hyp_translit = tokenize("मुझे कल क्लाइंट से मीटिंग करनी है सविता के साथ।")
    acc = Accumulator()
    acc.add(ref, hyp_translit, ["Savita"])
    assert acc.translit_count == 3  # client, meeting, Savita all came back in Devanagari
    assert acc.eng_kept_rate() == 0.0
    assert acc.name_accuracy() == 0.0

    hyp_deleted = tokenize("मुझे कल client से करनी है Savita के साथ।")  # "meeting" dropped
    acc2 = Accumulator()
    acc2.add(ref, hyp_deleted, ["Savita"])
    assert acc2.translit_count == 0  # a deletion, not a transliteration
    assert acc2.eng_kept_rate() == 2 / 3
    assert acc2.name_accuracy() == 1.0


def test_translit_requires_every_aligned_token_devanagari_not_any():
    # the aligned block for "client" mixes a Devanagari token with a token that is neither
    # Latin nor Devanagari (a bare number): with `all`, this is not confidently "came back
    # fully in Devanagari" so it must not count as a transliteration. A mutant swapping `all`
    # for `any` in Accumulator.add would wrongly count it.
    ref = tokenize("client ठीक")
    hyp = tokenize("ग्राहक 123")
    acc = Accumulator()
    acc.add(ref, hyp, [])
    assert acc.translit_count == 0
    assert acc.eng_kept_rate() == 0.0


def test_scoring_records_latency_and_vram_when_given():
    acc = Accumulator()
    acc.add(["a"], ["a"], [], latency_s=1.0, vram_gb=4.0)
    acc.add(["a"], ["a"], [], latency_s=3.0, vram_gb=6.0)
    assert acc.latency_p50() == 2.0
    assert acc.mean_vram_gb() == 5.0


def test_scoring_latency_is_none_when_never_given():
    acc = Accumulator()
    acc.add(["a"], ["a"], [])
    assert acc.latency_p50() is None
    assert acc.mean_vram_gb() is None


def test_scoring_excludes_failed_items_from_latency_and_vram_stats():
    # SHOULD FIX S4: a failed call's "latency" is however long it took to fail, not a real
    # transcription time, and would skew the stats with a number that means something
    # different from every other sample in them.
    acc = Accumulator()
    acc.add(["a"], ["a"], [], latency_s=1.0, vram_gb=4.0)
    acc.add(["a"], [], [], latency_s=100.0, vram_gb=99.0, error="boom")
    assert acc.latency_p50() == 1.0
    assert acc.mean_vram_gb() == 4.0


def test_scoring_empty_reference_wer():
    acc = Accumulator()
    acc.add([], [], [])
    assert acc.wer() == 0.0  # nothing to say and nothing said: zero error, not undefined

    acc2 = Accumulator()
    acc2.add([], ["surprise"], [])
    assert acc2.wer() == 1.0  # one insertion against a floor of 1 reference token


# ---- BLOCKING 1: English kept measures script, not spelling ----------------------------------


def test_eng_kept_is_script_not_spelling_case_change():
    ref = tokenize("Client aa gaya")
    hyp = tokenize("client aa gaya")  # case change only
    acc = Accumulator()
    acc.add(ref, hyp, [])
    assert acc.eng_kept_rate() == 1.0


def test_eng_kept_is_script_not_spelling_plural():
    ref = tokenize("meeting ho gayi")
    hyp = tokenize("meetings ho gayi")  # plural, still Latin script
    acc = Accumulator()
    acc.add(ref, hyp, [])
    assert acc.eng_kept_rate() == 1.0


def test_eng_kept_is_script_not_spelling_split_acronym():
    # one reference token ("GST") rendered as three hypothesis tokens; every one of them is
    # still Latin script, so English-kept must not drop to a fraction just because the token
    # count changed.
    ref = tokenize("GST number check karo")
    hyp = tokenize("G S T number check karo")
    acc = Accumulator()
    acc.add(ref, hyp, [])
    assert acc.eng_kept_rate() == 1.0


def test_eng_kept_counts_all_merged_reference_words_not_just_a_1to1_pairing():
    # 8 reference words merged into a single hypothesis token: a naive one-to-one Levenshtein
    # alignment pairs off only as many positions as the shorter side allows and silently drops
    # the rest as deletions. align_ref_to_hyp's block alignment must count all 8.
    ref = tokenize("the quick brown fox jumps over the lazy")
    hyp = tokenize("thequickbrownfoxjumpsoverthelazy")
    acc = Accumulator()
    acc.add(ref, hyp, [])
    kept, total = acc.eng_kept_counts()
    assert total == 8
    assert kept == 8


def test_eng_kept_excludes_a_token_that_mixes_latin_and_devanagari():
    # a single glued token carrying both scripts is not "kept in Latin": _is_latin must check
    # for the absence of Devanagari, not just the presence of a Latin letter, or a mixed token
    # like this would be miscounted as kept English instead of as a transliteration.
    ref = tokenize("client आ गया")
    hyp = tokenize("clientक आ गया")
    acc = Accumulator()
    acc.add(ref, hyp, [])
    assert acc.eng_kept_rate() == 0.0
    assert acc.translit_count == 1


def test_align_ref_to_hyp_gives_every_replaced_ref_position_the_full_block():
    aligned = align_ref_to_hyp(["a", "b", "c"], ["x"])
    assert aligned == [["x"], ["x"], ["x"]]


# ---- BLOCKING 2: name accuracy is per-name and case-insensitive after NFC -------------------


def test_name_accuracy_is_case_insensitive():
    ref = tokenize("Savita ने call kiya")
    hyp = tokenize("savita ने call kiya")  # lower-case in the hypothesis
    acc = Accumulator()
    acc.add(ref, hyp, ["Savita"])
    assert acc.name_accuracy() == 1.0


def test_name_accuracy_is_case_insensitive_the_other_direction():
    ref = tokenize("iyer ji aaye")
    hyp = tokenize("IYER ji aaye")  # upper-case in the hypothesis
    acc = Accumulator()
    acc.add(ref, hyp, ["Iyer"])
    assert acc.name_accuracy() == 1.0


def test_name_accuracy_scores_a_multi_name_passage_per_name():
    ref = tokenize("Savita aur Vivek dono aaye")
    hyp = tokenize("Savita aur koi aaya")  # Savita present, Vivek missing
    acc = Accumulator()
    acc.add(ref, hyp, ["Savita", "Vivek"])
    assert acc.name_accuracy() == 0.5
    assert acc.name_accuracy_counts() == (1, 2)


def test_name_accuracy_nfc_normalises_the_name_itself():
    # U+0958 (DEVANAGARI LETTER QA) is a precomposed compatibility character whose canonical
    # decomposition (KA + combining nukta, U+0915 U+093C) is on Unicode's composition exclusion
    # list: composing it back is refused, so NFC(U+0958) is the *decomposed* two-code-point
    # sequence, not U+0958 itself. `tokenize` already NFC-normalises ref/hyp text, so both turn
    # into the decomposed form here; the names list carries the raw precomposed U+0958 straight
    # from the manifest, untouched by tokenize. If `_name_hits` skipped normalising the name,
    # comparing precomposed U+0958 against the decomposed hypothesis token would never match:
    # this is what makes the NFC step on the name's own side load-bearing, not the no-op an
    # already-decomposed literal on both sides would be.
    precomposed_qa = "क़"
    ref = tokenize(f"{precomposed_qa} aaya")
    hyp = tokenize(f"{precomposed_qa} aaya")
    assert ref[0] == "क़"  # tokenize did decompose-then-refuse-to-recompose it
    acc = Accumulator()
    acc.add(ref, hyp, [precomposed_qa])
    assert acc.name_accuracy() == 1.0


def test_tokenize_nfc_normalises_regardless_of_input_form():
    precomposed_qa = "क़"
    decomposed_qa = "क़"
    assert tokenize(f"{precomposed_qa} aaya") == tokenize(f"{decomposed_qa} aaya")


# ---- BLOCKING 3: failures --------------------------------------------------------------------


def test_run_candidate_scores_a_raising_adapter_as_a_full_miss_and_continues(tmp_path):
    items = items_from(tmp_path)
    adapter = RaisingAdapter("disk on fire")
    result = run_candidate(adapter, items, clock=FakeClock())
    assert len(result.records) == 3  # every item still produced a record
    assert adapter.calls == 3  # the loop did not stop after the first failure
    for record in result.records:
        assert record.hyp_text == ""
        assert record.error == "RuntimeError: disk on fire"
        assert record.candidate == "flaky"  # fell back to adapter.name, no AsrResult to read
    assert adapter.warmups == 1
    assert adapter.closes == 1


def test_failed_records_score_as_full_misses_never_dropped(tmp_path):
    items = items_from(tmp_path)
    adapter = RaisingAdapter()
    result = run_candidate(adapter, items, clock=FakeClock())
    overall, by_category, candidates, categories = score_records(items, result.records)
    acc = overall["flaky"]
    assert acc.passages() == 3
    assert acc.failures() == 3
    assert acc.wer() == 1.0  # every reference token deleted
    assert acc.name_accuracy() == 0.0  # both tagged names (Savita, Vivek) missed
    assert acc.error_messages() == ["RuntimeError: boom"] * 3


def test_a_candidate_with_zero_successes_still_appears_in_the_report(tmp_path):
    items = items_from(tmp_path)
    baseline_records = run_candidate(
        _NamedAdapter("whisper-large-v3", {i.passage_id: i.reference for i in items}),
        items,
        clock=FakeClock(),
    ).records
    failing_records = run_candidate(RaisingAdapter("gpu oom"), items, clock=FakeClock()).records

    overall, by_category, candidates, categories = score_records(
        items, baseline_records + failing_records
    )
    assert "flaky" in overall
    acc = overall["flaky"]
    assert acc.failures() == 3

    md = render_markdown(overall, by_category, candidates, categories, baseline="whisper-large-v3")
    assert "flaky" in md
    assert "gpu oom" in md  # the error text itself is visible, not just a count
    assert "3" in md  # its failure count shows up somewhere in its row


def test_score_records_raises_on_a_duplicate_passage_id_for_one_candidate(tmp_path):
    items = items_from(tmp_path)
    references = {i.passage_id: i.reference for i in items}
    # two different adapter instances that both happen to report the same candidate name
    records_a = run_candidate(_NamedAdapter("dup-name", references), items, clock=FakeClock()).records
    records_b = run_candidate(_NamedAdapter("dup-name", references), items, clock=FakeClock()).records
    try:
        score_records(items, records_a + records_b)
        assert False, "expected ValueError for a duplicate passage_id under one candidate"
    except ValueError as exc:
        assert "dup-name" in str(exc)
        assert "P01" in str(exc) or "P02" in str(exc) or "P03" in str(exc)


# ---- BLOCKING 3: the gate's "cannot judge" cases ---------------------------------------------


def test_gate_boundary_equal_names_fails_strict_improvement():
    baseline = Accumulator()
    baseline.add(["a"], ["Savita"], ["Savita"])
    candidate = Accumulator()
    candidate.add(["a"], ["Savita"], ["Savita"])
    from asr_bench.scoring import passes_gate

    result = passes_gate(baseline, candidate)
    assert result.passed is False
    assert "not improved" in result.reason


def test_gate_boundary_equal_english_passes():
    from asr_bench.scoring import passes_gate

    # names and English are kept in separate passages on purpose: a name like "Savita" is
    # itself Latin-scripted, so a passage that puts the name and an English word in the same
    # difflib "replace" block would let the name's presence credit the English word too
    # (block alignment gives every ref position in a block the whole block, matching
    # the reference scorer's own align_ref_to_hyp). Keeping them apart isolates the two metrics.
    baseline = Accumulator()
    baseline.add(["आया"], [], ["Savita"])  # name missed, no Latin reference token here
    baseline.add(["client"], [], [])  # English dropped
    baseline.add(["invoice"], ["invoice"], [])  # English kept
    candidate = Accumulator()
    candidate.add(["आया"], ["Savita"], ["Savita"])  # name hit, still no Latin reference token
    candidate.add(["client"], [], [])  # same English dropped
    candidate.add(["invoice"], ["invoice"], [])  # same English kept

    assert baseline.eng_kept_rate() == candidate.eng_kept_rate() == 0.5
    assert candidate.name_accuracy() > baseline.name_accuracy()
    result = passes_gate(baseline, candidate)
    assert result.passed is True


def test_gate_boundary_english_lower_by_a_hair_fails():
    from asr_bench.scoring import passes_gate

    baseline = Accumulator()
    for _ in range(1000):
        baseline.add(["client"], ["client"], [])
    baseline.add(["ठीक"], [], ["Savita"])  # name miss, no Latin reference token here
    candidate = Accumulator()
    for _ in range(999):
        candidate.add(["client"], ["client"], [])
    candidate.add(["client"], ["ग्राहक"], [])  # one fewer kept: a hair below baseline's 1.0
    candidate.add(["ठीक"], ["Savita"], ["Savita"])  # candidate wins on names

    assert candidate.name_accuracy() > baseline.name_accuracy()
    assert candidate.eng_kept_rate() < baseline.eng_kept_rate()
    result = passes_gate(baseline, candidate)
    assert result.passed is False
    assert "English" in result.reason


def test_gate_boundary_none_names_cannot_judge():
    from asr_bench.scoring import passes_gate

    baseline = Accumulator()
    baseline.add(["a"], ["a"], [])
    candidate = Accumulator()
    candidate.add(["a"], ["a"], [])
    result = passes_gate(baseline, candidate)
    assert result.passed is False
    assert "no name-tagged passages" in result.reason


def test_gate_boundary_mismatched_passage_set_cannot_judge():
    from asr_bench.scoring import passes_gate

    baseline = Accumulator()
    baseline.add(["a"], ["Savita"], ["Savita"], passage_id="P01")
    baseline.add(["b"], ["Savita"], ["Savita"], passage_id="P02")
    candidate = Accumulator()
    candidate.add(["a"], ["Savita"], ["Savita"], passage_id="P01")
    candidate.add(["c"], ["Savita"], ["Savita"], passage_id="P03")

    result = passes_gate(baseline, candidate)
    assert result.passed is False
    assert "different passage sets" in result.reason


def test_gate_boundary_one_side_tracks_ids_the_other_does_not_cannot_judge():
    # NIT N4: an accumulator that tracked passage ids is not comparable to one that never did,
    # even if every other number would otherwise say "candidate wins" -- the asymmetry itself is
    # a sign these are not the same comparison (e.g. one run went through score_records and the
    # other was hand-built), not something the other checks below can safely paper over.
    from asr_bench.scoring import passes_gate

    baseline = Accumulator()
    baseline.add(["a"], [], ["Savita"], passage_id="P01")  # tracks an id
    candidate = Accumulator()
    candidate.add(["a"], ["Savita"], ["Savita"])  # never given one; candidate clearly "wins"

    result = passes_gate(baseline, candidate)
    assert result.passed is False
    assert "only one side tracked passage ids" in result.reason


def test_gate_boundary_one_sided_english_kept_none_cannot_judge():
    from asr_bench.scoring import passes_gate

    baseline = Accumulator()
    baseline.add(["ग्राहक"], ["ग्राहक"], ["Savita"])  # name missed, no Latin reference token
    baseline.add(["ठीक"], [], ["Savita"])  # name missed again, still no Latin reference token
    candidate = Accumulator()
    candidate.add(["client"], ["client"], ["Savita"])  # name missed here, but a Latin token
    candidate.add(["ठीक"], ["Savita"], ["Savita"])  # name hit, no Latin reference token

    assert candidate.name_accuracy() > baseline.name_accuracy()
    assert baseline.eng_kept_rate() is None
    assert candidate.eng_kept_rate() is not None

    result = passes_gate(baseline, candidate)
    assert result.passed is False
    assert "English-kept rate undefined" in result.reason


# ---- CRITICAL C-1: a baseline or candidate with failures is never trustworthy enough to gate -


def test_gate_cannot_judge_when_baseline_has_failures(tmp_path):
    # the probe from the finding: baseline fails P01 and P03 (both name-tagged passages),
    # candidate is a perfect echo. Before the fix, the baseline's under-scored name accuracy
    # (0/2, both name passages failed) made a merely-equal-or-better candidate look like a
    # strict improvement, and the eng-kept comparison also favoured the candidate -- a false
    # PASS on a baseline that never really ran.
    items = items_from(tmp_path)
    references = {i.passage_id: i.reference for i in items}

    class FlakyOnSome:
        name = "whisper-large-v3"

        def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
            if audio_path.stem in ("P01", "P03"):
                raise RuntimeError("transient decode error")
            return AsrResult(text=references[audio_path.stem], language="hi", backend=self.name)

        def warmup(self) -> float:
            return 0.0

        def close(self) -> None:
            pass

    baseline_records = run_candidate(FlakyOnSome(), items, clock=FakeClock()).records
    candidate_records = run_candidate(
        _NamedAdapter("name-winner", references), items, clock=FakeClock()
    ).records

    overall, by_cat, cands, cats = score_records(items, baseline_records + candidate_records)
    assert overall["whisper-large-v3"].failures() == 2
    # the old (buggy) behaviour this guards against: without the fix, this would be a PASS.
    gates = gate_all(overall, baseline="whisper-large-v3")
    result = gates["name-winner"]
    assert result.passed is False
    assert "baseline failed 2 of 3 passages" in result.reason


def test_gate_cannot_judge_when_candidate_has_failures(tmp_path):
    items = items_from(tmp_path)
    references = {i.passage_id: i.reference for i in items}
    baseline_records = run_candidate(
        _NamedAdapter("whisper-large-v3", references), items, clock=FakeClock()
    ).records
    candidate_records = run_candidate(RaisingAdapter("gpu oom"), items, clock=FakeClock()).records

    overall, by_cat, cands, cats = score_records(items, baseline_records + candidate_records)
    gates = gate_all(overall, baseline="whisper-large-v3")
    result = gates["flaky"]
    # a candidate that crashed on every item is not "bad at names" (the old default reason,
    # "name accuracy not improved over baseline", would have said exactly that) -- it never
    # really ran either, so this is "cannot judge", not a plain FAIL.
    assert result.passed is False
    assert "candidate failed 3 of 3 passages" in result.reason


# ---- run_candidate: injectable clock, injectable VRAM probe, no real time or GPU ------------


def test_run_candidate_uses_the_injected_clock_not_real_time(tmp_path):
    items = items_from(tmp_path)
    references = {item.passage_id: item.reference for item in items}
    adapter = PerfectAdapter(references)
    result = run_candidate(adapter, items, clock=FakeClock(step=0.25))
    assert len(result.records) == 3
    # FakeClock advances 0.25 per call; two calls (before and after transcribe) per item, so
    # every record's own latency is exactly one step, never a real wall-clock duration.
    assert all(rec.latency_s == 0.25 for rec in result.records)
    assert result.records[0].candidate == "perfect"
    assert result.records[0].hyp_text == references["P01"]
    assert adapter.warmups == 1
    assert adapter.closes == 1


def test_run_candidate_warmup_can_be_skipped(tmp_path):
    items = items_from(tmp_path)
    references = {item.passage_id: item.reference for item in items}
    adapter = PerfectAdapter(references)
    result = run_candidate(adapter, items, clock=FakeClock(), warmup=False)
    assert adapter.warmups == 0
    assert result.warmup_s == 0.0
    assert adapter.closes == 1


def test_run_candidate_measures_warmup_with_the_injected_clock():
    class SlowWarmupAdapter:
        name = "slow-warmup"

        def transcribe(self, audio_path, language_hint):
            return AsrResult(text="", language=None, backend=self.name)

        def warmup(self) -> float:
            return 999.0  # a self-reported figure the harness must not trust

        def close(self) -> None:
            pass

    result = run_candidate(SlowWarmupAdapter(), [], clock=FakeClock(step=0.5))
    assert result.warmup_s == 0.5  # one clock step, not the adapter's own 999.0


def test_run_candidate_survives_a_raising_close(tmp_path):
    # NIT N3: a broken close() (a real backend failing to release a GPU handle, say) must not
    # erase the records a run already collected, or mask them behind its own traceback.
    items = items_from(tmp_path)
    references = {item.passage_id: item.reference for item in items}

    class BadCloseAdapter:
        name = "bad-close"

        def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
            return AsrResult(text=references[audio_path.stem], language="hi", backend=self.name)

        def warmup(self) -> float:
            return 0.0

        def close(self) -> None:
            raise RuntimeError("handle already released")

    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_candidate(BadCloseAdapter(), items, clock=FakeClock())

    assert len(result.records) == 3
    assert result.records[0].hyp_text == references["P01"]
    assert any("close()" in str(w.message) for w in caught)


def test_run_candidate_vram_probe_is_optional(tmp_path):
    items = items_from(tmp_path)
    references = {item.passage_id: item.reference for item in items}

    without_probe = run_candidate(PerfectAdapter(references), items, clock=FakeClock())
    assert all(rec.vram_gb is None for rec in without_probe.records)

    probe_values = iter([3.5, 3.6, 3.4])
    with_probe = run_candidate(
        PerfectAdapter(references), items, clock=FakeClock(), vram_probe=lambda: next(probe_values)
    )
    assert [rec.vram_gb for rec in with_probe.records] == [3.5, 3.6, 3.4]


def test_run_candidate_calls_vram_reset_before_each_transcribe(tmp_path):
    items = items_from(tmp_path)
    references = {item.passage_id: item.reference for item in items}
    adapter = VramTrackingAdapter(references)
    run_candidate(adapter, items, clock=FakeClock(), vram_reset=adapter.note_reset)
    assert adapter.reset_seen_before_call == [True, True, True]


# ---- SHOULD FIX S1: candidate is always adapter.name, never split by a disagreeing backend ---


class _DisagreeingBackendAdapter:
    """`.name` and the `AsrResult.backend` it reports disagree on success; it also raises on
    one item. Used to prove a real adapter's self-reported backend string can never split one
    candidate's results across two report rows, and can never make a baseline= lookup by name
    raise KeyError just because a backend disagreed with itself on one item."""

    name = "whisper"

    def __init__(self, references: dict[str, str]):
        self._references = references

    def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
        if audio_path.stem == "P02":
            raise RuntimeError("decode error")
        return AsrResult(
            text=self._references[audio_path.stem], language="hi", backend="whisper-large-v3-ct2"
        )

    def warmup(self) -> float:
        return 0.0

    def close(self) -> None:
        pass


def test_run_candidate_groups_by_name_even_when_backend_disagrees_and_one_item_fails(tmp_path):
    items = items_from(tmp_path)
    references = {i.passage_id: i.reference for i in items}
    result = run_candidate(_DisagreeingBackendAdapter(references), items, clock=FakeClock())

    # every record, success or failure, is grouped under the adapter's own name...
    assert {rec.candidate for rec in result.records} == {"whisper"}
    # ...while the self-reported backend is preserved per record for diagnostics, None on the
    # one that failed.
    backends = {rec.passage_id: rec.backend for rec in result.records}
    assert backends["P01"] == "whisper-large-v3-ct2"
    assert backends["P02"] is None
    assert backends["P03"] == "whisper-large-v3-ct2"

    overall, by_category, candidates_seen, categories_seen = score_records(items, result.records)
    assert candidates_seen == ["whisper"]  # never split into two rows

    # a baseline= lookup by the adapter's own name must not KeyError just because one item's
    # self-reported backend disagreed with it.
    gates = gate_all(overall, baseline="whisper")
    assert gates == {}


# ---- the model-track decision rule -----------------------------------------------------------


def test_gate_passes_when_candidate_beats_names_and_keeps_english(tmp_path):
    items = items_from(tmp_path)
    references = {item.passage_id: item.reference for item in items}
    baseline_responses = {
        "P01": "ने आज दोपहर को vendor को ईमेल भेजा, delivery परसों है।",
        "P02": references["P02"],
        "P03": "ने invoice भेजा है, GST number एक बार फिर से check कर लेना।",
    }
    baseline_records = run_candidate(
        _NamedAdapter("whisper-large-v3", baseline_responses), items, clock=FakeClock()
    ).records
    candidate_records = run_candidate(
        _NamedAdapter("name-winner", references), items, clock=FakeClock()
    ).records

    overall, by_cat, cands, cats = score_records(items, baseline_records + candidate_records)
    gates = gate_all(overall, baseline="whisper-large-v3")
    assert gates["name-winner"].passed is True
    assert "names" in gates["name-winner"].reason


def test_gate_fails_when_candidate_transliterates_english_even_with_better_names(tmp_path):
    items = items_from(tmp_path)
    references = {item.passage_id: item.reference for item in items}
    baseline_responses = {
        "P01": "ने आज दोपहर को vendor को ईमेल भेजा, delivery परसों है।",  # drops the name
        "P02": references["P02"],
        "P03": references["P03"],
    }
    translit_responses = {
        "P01": "Savita ने आज दोपहर को वेंडर को ईमेल भेजा, डिलीवरी परसों है।",
        "P02": references["P02"],
        "P03": "Vivek ने इनवॉइस भेजा है, जीएसटी नंबर एक बार फिर से चेक कर लेना।",
    }
    baseline_records = run_candidate(
        _NamedAdapter("whisper-large-v3", baseline_responses), items, clock=FakeClock()
    ).records
    candidate_records = run_candidate(
        _NamedAdapter("transliterates-everything", translit_responses), items, clock=FakeClock()
    ).records

    overall, by_cat, cands, cats = score_records(items, baseline_records + candidate_records)
    assert (
        overall["transliterates-everything"].name_accuracy()
        > overall["whisper-large-v3"].name_accuracy()
    )
    assert (
        overall["transliterates-everything"].eng_kept_rate()
        < overall["whisper-large-v3"].eng_kept_rate()
    )

    gates = gate_all(overall, baseline="whisper-large-v3")
    result = gates["transliterates-everything"]
    assert result.passed is False
    assert "English" in result.reason


def test_gate_raises_a_plain_error_when_the_named_baseline_was_never_scored(tmp_path):
    items = items_from(tmp_path)
    references = {item.passage_id: item.reference for item in items}
    records = run_candidate(
        _NamedAdapter("some-candidate", references), items, clock=FakeClock()
    ).records
    overall, by_cat, cands, cats = score_records(items, records)
    try:
        gate_all(overall, baseline="whisper-large-v3")
        assert False, "expected KeyError for a baseline with no scored records"
    except KeyError as e:
        assert "whisper-large-v3" in str(e)


# ---- report rendering: no crash, right content, stable order -------------------------------


def test_render_markdown_includes_every_candidate_and_a_gate_verdict(tmp_path):
    items = items_from(tmp_path)
    references = {item.passage_id: item.reference for item in items}
    baseline_responses = {
        "P01": "ने आज दोपहर को vendor को ईमेल भेजा, delivery परसों है।",  # drops the name
        "P02": references["P02"],
        "P03": references["P03"],
    }
    baseline_records = run_candidate(
        _NamedAdapter("whisper-large-v3", baseline_responses), items, clock=FakeClock()
    ).records
    candidate_records = run_candidate(
        _NamedAdapter("name-winner", references), items, clock=FakeClock()
    ).records

    overall, by_category, candidates_seen, categories_seen = score_records(
        items, baseline_records + candidate_records
    )
    md = render_markdown(
        overall, by_category, candidates_seen, categories_seen, baseline="whisper-large-v3"
    )

    assert "whisper-large-v3" in md and "name-winner" in md
    assert "baseline" in md  # the baseline row is labelled, not given a spurious gate verdict
    assert "PASS" in md
    assert "hindi-heavy" in md and "hinglish" in md and "ca" in md  # per-category section present
    assert "Passages" in md and "Failures" in md and "Errors" in md


def test_render_markdown_formats_name_and_english_as_ratio_with_counts(tmp_path):
    items = items_from(tmp_path)
    references = {item.passage_id: item.reference for item in items}
    records = run_candidate(_NamedAdapter("solo", references), items, clock=FakeClock()).records
    overall, by_category, candidates_seen, categories_seen = score_records(items, records)
    # baseline == the only candidate here so the gate math doesn't matter for this assertion
    md = render_markdown(overall, by_category, candidates_seen, categories_seen, baseline="solo")
    hits, total = overall["solo"].name_accuracy_counts()
    assert f"({hits}/{total})" in md
    kept, latin_total = overall["solo"].eng_kept_counts()
    assert f"({kept}/{latin_total})" in md


def _overall_row(md: str, candidate: str) -> list[str]:
    """The stripped cell values of `candidate`'s row in the "Overall results" table."""
    in_overall = False
    for line in md.splitlines():
        if line.startswith("## Overall results"):
            in_overall = True
            continue
        if in_overall and line.startswith("## "):
            break
        if in_overall and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells and cells[0] == candidate:
                return cells
    raise AssertionError(f"no overall-results row for candidate {candidate!r}")


# ---- SHOULD FIX S2 / NIT N6 / NIT N7: table-cell escaping and error grouping -----------------


def test_escape_cell_collapses_newlines_and_escapes_pipes():
    from asr_bench.report import _escape_cell

    assert _escape_cell("line one\nline two\r\nline three\r") == "line one line two line three "
    assert _escape_cell("a | b") == "a \\| b"


def test_render_markdown_failures_column_shows_the_exact_count(tmp_path):
    items = items_from(tmp_path)
    references = {i.passage_id: i.reference for i in items}
    baseline_records = run_candidate(
        _NamedAdapter("whisper-large-v3", references), items, clock=FakeClock()
    ).records

    class FlakyTwice:
        name = "flaky-two"

        def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
            if audio_path.stem in ("P01", "P02"):
                raise RuntimeError("x")
            return AsrResult(text=references[audio_path.stem], language="hi", backend=self.name)

        def warmup(self) -> float:
            return 0.0

        def close(self) -> None:
            pass

    candidate_records = run_candidate(FlakyTwice(), items, clock=FakeClock()).records
    overall, by_category, candidates_seen, categories_seen = score_records(
        items, baseline_records + candidate_records
    )
    md = render_markdown(
        overall, by_category, candidates_seen, categories_seen, baseline="whisper-large-v3"
    )

    # header: | Candidate | Passages | Failures | WER | ...
    row = _overall_row(md, "flaky-two")
    assert row[1] == "3"
    assert row[2] == "2"


def test_render_markdown_handles_a_multiline_error_message_as_one_row(tmp_path):
    items = items_from(tmp_path)

    class MultilineFailure:
        name = "broken"

        def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
            raise RuntimeError("first line\nsecond line")

        def warmup(self) -> float:
            return 0.0

        def close(self) -> None:
            pass

    records = run_candidate(MultilineFailure(), items, clock=FakeClock()).records
    overall, by_category, candidates_seen, categories_seen = score_records(items, records)
    md = render_markdown(overall, by_category, candidates_seen, categories_seen, baseline="broken")

    overall_rows = [line for line in md.splitlines() if line.startswith("| broken")]
    assert len(overall_rows) == 1  # the embedded newline never split this into two lines
    assert "first line second line" in overall_rows[0]


def test_render_markdown_escapes_a_pipe_in_an_error_message(tmp_path):
    items = items_from(tmp_path)

    class PipeFailure:
        name = "broken"

        def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
            raise RuntimeError("bad | value")

        def warmup(self) -> float:
            return 0.0

        def close(self) -> None:
            pass

    records = run_candidate(PipeFailure(), items, clock=FakeClock()).records
    overall, by_category, candidates_seen, categories_seen = score_records(items, records)
    md = render_markdown(overall, by_category, candidates_seen, categories_seen, baseline="broken")
    assert "bad \\| value" in md


def test_render_markdown_groups_repeated_error_messages(tmp_path):
    items = items_from(tmp_path)
    records = run_candidate(RaisingAdapter("same failure"), items, clock=FakeClock()).records
    overall, by_category, candidates_seen, categories_seen = score_records(items, records)
    md = render_markdown(overall, by_category, candidates_seen, categories_seen, baseline="flaky")
    assert "RuntimeError: same failure (x3)" in md
    assert md.count("RuntimeError: same failure") == 1  # not repeated three separate times


def test_render_markdown_has_a_passages_failures_errors_legend(tmp_path):
    items = items_from(tmp_path)
    records = run_candidate(RaisingAdapter(), items, clock=FakeClock()).records
    overall, by_category, candidates_seen, categories_seen = score_records(items, records)
    md = render_markdown(overall, by_category, candidates_seen, categories_seen, baseline="flaky")
    assert "Passages:" in md and "Failures:" in md and "Errors:" in md


def test_render_markdown_per_category_table_has_a_failures_column(tmp_path):
    items = items_from(tmp_path)
    records = run_candidate(RaisingAdapter(), items, clock=FakeClock()).records
    overall, by_category, candidates_seen, categories_seen = score_records(items, records)
    md = render_markdown(overall, by_category, candidates_seen, categories_seen, baseline="flaky")
    by_category_section = md.split("## Results by category", 1)[1]
    assert "Failures" in by_category_section.splitlines()[2]  # the header row


def _category_rows(md: str, category: str, candidate: str) -> list[list[str]]:
    """Rows of the by-category table matching (category, candidate), as stripped cell lists."""
    in_section = False
    rows: list[list[str]] = []
    for line in md.splitlines():
        if line.startswith("## Results by category"):
            in_section = True
            continue
        if in_section and line.startswith("## "):
            break
        if in_section and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 4 and cells[0] == category and cells[1] == candidate:
                rows.append(cells)
    return rows


def test_render_markdown_per_category_failures_is_exact_not_passage_count(tmp_path):
    """A category with some failed passages must show the exact failure count, not Passages."""
    items = items_from(tmp_path)
    references = {i.passage_id: i.reference for i in items}
    baseline_records = run_candidate(
        _NamedAdapter("whisper-large-v3", references), items, clock=FakeClock()
    ).records

    class FailsP02Only:
        name = "fails-p02"

        def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
            if audio_path.stem == "P02":
                raise RuntimeError("decode error")
            return AsrResult(text=references[audio_path.stem], language="hi", backend=self.name)

        def warmup(self) -> float:
            return 0.0

        def close(self) -> None:
            pass

    candidate_records = run_candidate(FailsP02Only(), items, clock=FakeClock()).records
    overall, by_category, candidates_seen, categories_seen = score_records(
        items, baseline_records + candidate_records
    )
    md = render_markdown(
        overall, by_category, candidates_seen, categories_seen, baseline="whisper-large-v3"
    )

    # P02 is in "hinglish" only; P03 is in "hinglish" and "ca". Assert exact counts for the
    # fails-p02 candidate.
    hinglish_rows = _category_rows(md, "hinglish", "fails-p02")
    assert len(hinglish_rows) == 1
    # header: | Category | Candidate | Passages | Failures | ...
    assert hinglish_rows[0][2] == "2"
    assert hinglish_rows[0][3] == "1"

    ca_rows = _category_rows(md, "ca", "fails-p02")
    assert len(ca_rows) == 1
    assert ca_rows[0][2] == "1"
    assert ca_rows[0][3] == "0"

    # overall row also checks for completeness
    overall_row = _overall_row(md, "fails-p02")
    assert overall_row[1] == "3"
    assert overall_row[2] == "1"


def test_render_markdown_escapes_candidate_name_with_pipe_and_newline(tmp_path):
    """A candidate name containing "|" and a newline must be escaped and kept on one row."""
    items = items_from(tmp_path)
    references = {i.passage_id: i.reference for i in items}

    class UglyNameAdapter:
        name = "a|b\nc"

        def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
            return AsrResult(text=references[audio_path.stem], language="hi", backend=self.name)

        def warmup(self) -> float:
            return 0.0

        def close(self) -> None:
            pass

    records = run_candidate(UglyNameAdapter(), items, clock=FakeClock()).records
    overall, by_category, candidates_seen, categories_seen = score_records(items, records)
    md = render_markdown(
        overall, by_category, candidates_seen, categories_seen, baseline="a|b\nc"
    )

    escaped = "a\\|b c"
    overall_rows = [line for line in md.splitlines() if line.startswith("| " + escaped)]
    assert len(overall_rows) == 1
    overall_header = next(line for line in md.splitlines() if line.startswith("| Candidate |"))
    def _pipe_count(line: str) -> int:
        # Count cell-separating pipes, ignoring escaped pipes.
        return line.count("|") - line.count("\\|")
    assert _pipe_count(overall_rows[0]) == _pipe_count(overall_header)

    # Split on cell-separating pipes, keeping escaped pipes inside cells.
    cells = [c.strip() for c in re.split(r"(?<!\\)\|", overall_rows[0].strip().strip("|"))]
    assert cells[0] == escaped

    by_cat_header = next(line for line in md.splitlines() if line.startswith("| Category |"))
    by_cat_rows = [
        line
        for line in md.split("## Results by category", 1)[1].splitlines()
        if line.startswith("| ") and not line.startswith("| Category") and f"| {escaped} |" in line
    ]
    assert len(by_cat_rows) == len(categories_seen)
    for line in by_cat_rows:
        assert _pipe_count(line) == _pipe_count(by_cat_header)
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        assert cells[0]  # category non-empty
        assert cells[1] == escaped


# ==============================================================================================
# Parity with the reference scorer
#
# This harness reuses the reference scorer's metrics "unchanged in method". The reference
# scorer is not part of this repo, so a path-based load would make this parity test silently
# skip in CI forever, defeating the point of a parity gate. So the small slice of logic this
# test needs is vendored here instead, verbatim in method (PUNCT set minus the ॥ extension, tokenize,
# is_devanagari/is_latin, edit_distance, align_ref_to_hyp, name_hits), each function's origin
# noted in its own docstring. This is reference logic for the test only; it is never imported
# by scripts/asr_bench itself.
# ==============================================================================================

import difflib as _difflib
import random as _random
import re as _re

_BAKEOFF_PUNCT = "।.,!?;:'\"()[]{}" + chr(0x2014) + chr(0x2013) + "-…‘’“”"
_BAKEOFF_DEVANAGARI_RE = _re.compile(r"[ऀ-ॿ]")
_BAKEOFF_LATIN_RE = _re.compile(r"[A-Za-z]")


def _bakeoff_tokenize(text: str) -> list[str]:
    """Vendored from the reference scorer's tokenize()."""
    text = unicodedata.normalize("NFC", text)
    return [t for t in (tok.strip(_BAKEOFF_PUNCT) for tok in text.split()) if t]


def _bakeoff_is_devanagari(token: str) -> bool:
    return bool(_BAKEOFF_DEVANAGARI_RE.search(token))


def _bakeoff_is_latin(token: str) -> bool:
    """Vendored from the reference scorer's is_latin()."""
    return bool(_BAKEOFF_LATIN_RE.search(token)) and not _bakeoff_is_devanagari(token)


def _bakeoff_edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Vendored from the reference scorer's edit_distance()."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def _bakeoff_align_ref_to_hyp(ref: list[str], hyp: list[str]) -> list[list[str]]:
    """Vendored from the reference scorer's align_ref_to_hyp()."""
    aligned: list[list[str]] = [[] for _ in ref]
    sm = _difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                aligned[i1 + k] = [hyp[j1 + k]]
        elif tag == "replace":
            block = hyp[j1:j2]
            for k in range(i1, i2):
                aligned[k] = list(block)
        elif tag == "delete":
            for k in range(i1, i2):
                aligned[k] = []
    return aligned


def _bakeoff_name_hits(names: list[str], hyp_tokens: list[str]) -> tuple[int, int]:
    """Vendored from the reference scorer's name_hits()."""
    hyp_lower = {t.lower() for t in hyp_tokens}
    hits = sum(1 for name in names if name.lower() in hyp_lower)
    return hits, len(names)


def _bakeoff_score(ref_text: str, hyp_text: str, names: list[str]) -> dict:
    """A trimmed re-implementation of the reference scorer's Accumulator.add() plus its getters,
    just far enough to compute wer/eng_kept_rate/translit_count/name_accuracy for one passage,
    for the parity comparison below."""
    ref_tokens = _bakeoff_tokenize(ref_text)
    hyp_tokens = _bakeoff_tokenize(hyp_text)
    ref_len = max(len(ref_tokens), 1)
    edits = _bakeoff_edit_distance(ref_tokens, hyp_tokens)

    aligned = _bakeoff_align_ref_to_hyp(ref_tokens, hyp_tokens)
    latin_total = 0
    latin_kept = 0
    translit = 0
    for i, tok in enumerate(ref_tokens):
        if _bakeoff_is_latin(tok):
            latin_total += 1
            al = aligned[i]
            if any(_bakeoff_is_latin(a) for a in al):
                latin_kept += 1
            elif al and all(_bakeoff_is_devanagari(a) for a in al):
                translit += 1

    name_hits, name_total = _bakeoff_name_hits(names, hyp_tokens)

    return {
        "wer": edits / ref_len,
        "eng_kept_rate": (latin_kept / latin_total) if latin_total else None,
        "translit_count": translit,
        "name_accuracy": (name_hits / name_total) if name_total else None,
    }


_PARITY_CASES: list[tuple[str, str, str, list[str]]] = [
    (
        "near-miss name is a full miss, not a partial credit",
        "Lakshmi aaj nahi aayi",
        "Lakshi aaj nahi aayi",  # "Lakshmi" misheard as "Lakshi": no exact match
        ["Lakshmi"],
    ),
    (
        "lower-case name still hits",
        "Savita ne call kiya",
        "savita ne call kiya",
        ["Savita"],
    ),
    (
        "upper-case name still hits",
        "Iyer ji aaye the",
        "IYER ji aaye the",
        ["Iyer"],
    ),
    (
        "misspelled English word is still English-kept (script, not spelling)",
        "Vivek ne invoice bheja hai",
        "Vivek ne invoise bheja hai",
        ["Vivek"],
    ),
    (
        "a merged-word transliterated tail",
        "GST number check kar lena",
        "जीएसटी number check kar lena",
        [],
    ),
    (
        "a Devanagari English word among an otherwise-missed name",
        "Sumed ne meeting रखी है",
        "ने मीटिंग रखी है",
        ["Sumed"],
    ),
    (
        "an empty hypothesis is a full miss",
        "kuch reference text yahan hai",
        "",
        ["SomeName"],
    ),
    (
        "dash and quote punctuation stripped like the bakeoff",
        "kal aaunga",
        f"{chr(0x2014)}kal 'aaunga'{chr(0x2014)}",
        [],
    ),
]


def test_parity_with_bakeoff_score_on_crafted_cases():
    for label, ref_text, hyp_text, names in _PARITY_CASES:
        expected = _bakeoff_score(ref_text, hyp_text, names)

        ref_tokens = tokenize(ref_text)
        hyp_tokens = tokenize(hyp_text)
        acc = Accumulator()
        acc.add(ref_tokens, hyp_tokens, names)

        assert acc.wer() == expected["wer"], label
        assert acc.eng_kept_rate() == expected["eng_kept_rate"], label
        assert acc.translit_count == expected["translit_count"], label
        assert acc.name_accuracy() == expected["name_accuracy"], label


# ---- NIT N8: a small seeded fuzz loop against the vendored bakeoff reference ------------------

_FUZZ_LATIN_WORDS = ["client", "meeting", "invoice", "GST", "check", "budget", "call", "aa", "hai"]
_FUZZ_DEVANAGARI_WORDS = [
    "कल", "आज", "ठीक", "है", "गया", "ग्राहक", "मीटिंग", "इनवॉइस", "चेक",
]
_FUZZ_NAMES = ["Savita", "Vivek", "Iyer"]
_FUZZ_PUNCT_SUFFIXES = ["", ".", ",", "!", "?", "।", "..."]


def _fuzz_random_case(rng: _random.Random) -> tuple[str, str, list[str]]:
    """One random (reference, hypothesis, names) triple: a mix of Latin, Devanagari, and
    tagged-name tokens as the reference, with the hypothesis built by randomly keeping,
    dropping, case-flipping, transliterating, or inserting around each reference word."""
    ref_words: list[str] = []
    names_here: list[str] = []
    for _ in range(rng.randint(1, 8)):
        roll = rng.random()
        if roll < 0.15:
            word = rng.choice(_FUZZ_NAMES)
            names_here.append(word)
        elif roll < 0.55:
            word = rng.choice(_FUZZ_LATIN_WORDS)
        else:
            word = rng.choice(_FUZZ_DEVANAGARI_WORDS)
        ref_words.append(word)
    ref_text = " ".join(w + rng.choice(_FUZZ_PUNCT_SUFFIXES) for w in ref_words)

    hyp_words: list[str] = []
    for word in ref_words:
        roll = rng.random()
        if roll < 0.5:
            hyp_words.append(word)  # kept exactly
        elif roll < 0.65:
            continue  # dropped
        elif roll < 0.8 and word in _FUZZ_LATIN_WORDS:
            hyp_words.append(word.upper() if rng.random() < 0.5 else word.lower())
        elif roll < 0.9:
            hyp_words.append(rng.choice(_FUZZ_DEVANAGARI_WORDS))  # a stand-in transliteration
        else:
            hyp_words.append(word)
            hyp_words.append(rng.choice(_FUZZ_LATIN_WORDS + _FUZZ_DEVANAGARI_WORDS))  # insertion
    hyp_text = " ".join(w + rng.choice(_FUZZ_PUNCT_SUFFIXES) for w in hyp_words)
    return ref_text, hyp_text, names_here


def test_parity_with_bakeoff_score_fuzz():
    rng = _random.Random(20260929)
    for _ in range(300):
        ref_text, hyp_text, names = _fuzz_random_case(rng)
        expected = _bakeoff_score(ref_text, hyp_text, names)

        ref_tokens = tokenize(ref_text)
        hyp_tokens = tokenize(hyp_text)
        acc = Accumulator()
        acc.add(ref_tokens, hyp_tokens, names)

        case = (ref_text, hyp_text, names)
        assert acc.wer() == expected["wer"], case
        assert acc.eng_kept_rate() == expected["eng_kept_rate"], case
        assert acc.translit_count == expected["translit_count"], case
        assert acc.name_accuracy() == expected["name_accuracy"], case
