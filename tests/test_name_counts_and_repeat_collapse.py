"""Name counts, repeat collapse and loop trimming fixes.

It must stay free of the em dash (U+2014) and of literal Devanagari: every Devanagari string below is
an explicit \\u escape, per the repo's nukta warning (see CONTRIBUTING.md).

Contents:
  2. names.py: name_count / word_count count only entries that still have a compiled alias, and
     `@Rinki = Rinki, <Devanagari>` leaves "Rinki ji" alone with a count of 0
  3. vocabulary.py: `X =` with no alias after the `=` is reported as a problem
  5. stt/guards.py: a collapsed doubling with no final mark drops a dangling `,` or `;`
  6. stt/whisper_local.py: the per-chunk detect_language failure line names the exception type only
  7. refiner: a filler dropped and the remainder doubled ("um I agree" to "I agree. I agree.")
  8. textstats: trim_repetition_loops is idempotent on a known repeated-phrase example
"""
from __future__ import annotations

import ast
import random
import re
from pathlib import Path

import pytest

from sayso.names import NameCorrector
from sayso.refine.ollama_refiner import OllamaRefiner
from sayso.stt.guards import collapse_repeat
from sayso.stt.whisper_local import WhisperLocalTranscriber
from sayso.textstats import collapse_input_echo, trim_repetition_loops
from sayso.vocabulary import parse_vocabulary

ROOT = Path(__file__).resolve().parents[1]

RINKI = "\u092e\u0941\u0902\u0936\u0940"
SAVITA = "\u0938\u0941\u0930\u092d\u093f"
GYAN = "\u0938\u0947\u0935\u093e"
JI = "\u091c\u0940"
MAIN_THEEK_HOON = "\u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0942\u0901"
THEEK_HAI = "\u0920\u0940\u0915 \u0939\u0948"
DANDA = "\u0964"


def _vocab(tmp_path, body):
    path = tmp_path / "vocabulary.txt"
    path.write_text(body, encoding="utf-8")
    return parse_vocabulary(path)


# ===========================================================================================
# 2. names.py: counts and the canonical-as-alias case
# ===========================================================================================

def test_name_count_ignores_a_name_whose_every_alias_was_dropped(tmp_path):
    # `Rinki` is the canonical spelling of another entry, so Ghost's only alias is dropped.
    corrector = NameCorrector.from_vocabulary(_vocab(tmp_path, f"@Rinki = {RINKI}\n@Ghost = Rinki\n"))
    assert corrector.alias_count == 1
    assert corrector.name_count == 1
    assert corrector.word_count == 0


def test_word_count_ignores_a_word_whose_alias_lost_to_an_earlier_entry(tmp_path):
    # The second entry's only alias is already taken by the first, so it is dropped.
    corrector = NameCorrector.from_vocabulary(_vocab(tmp_path, f"@Rinki = {RINKI}\nGyan = {RINKI}\n"))
    assert corrector.alias_count == 1
    assert corrector.name_count == 1
    assert corrector.word_count == 0


def test_counts_for_a_healthy_file_are_unchanged(tmp_path):
    body = f"@Rinki = {RINKI}\n@Savita = {SAVITA}\nGyan = {GYAN}\n@Madhvi\nplain\n"
    corrector = NameCorrector.from_vocabulary(_vocab(tmp_path, body))
    assert (corrector.alias_count, corrector.name_count, corrector.word_count) == (3, 2, 1)


def test_an_alias_spelled_like_its_own_canonical_leaves_the_honorific_alone(tmp_path):
    corrector = NameCorrector.from_vocabulary(_vocab(tmp_path, f"@Rinki = Rinki, {RINKI}\n"))
    assert corrector.correct("Rinki ji") == ("Rinki ji", 0)
    # Control: the Devanagari spelling is still corrected, honorific included.
    assert corrector.correct(f"{RINKI} {JI}") == ("Rinki ji", 1)


# ===========================================================================================
# 3. vocabulary.py: `X =` with nothing after it
# ===========================================================================================

def test_an_equals_with_no_alias_after_it_is_reported_by_line_number(tmp_path):
    body = "payment\nGyan =\n@Rinki =   \nOK = ,\nfine = !fuzzy\n@Madhvi\nGood = x\n"
    vocab = _vocab(tmp_path, body)
    assert vocab.problems == (
        "line 2: no aliases after '='",
        "line 3: no aliases after '='",
        "line 4: no aliases after '='",
        "line 5: no aliases after '='",
    )
    # Every such line is still a plain entry and still reaches the prompt. The one real alias
    # (`Good = x`) is Latin, so it is corrector-only and stays out of the prompt.
    assert [e.canonical for e in vocab.entries] == ["payment", "Gyan", "Rinki", "OK", "fine", "Madhvi", "Good"]
    assert all(e.aliases == () for e in vocab.entries[:6])
    assert vocab.prompt_terms() == ["payment", "Gyan", "Rinki", "OK", "fine", "Madhvi", "Good"]


def test_the_empty_alias_problem_reaches_the_corrector_problems(tmp_path):
    corrector = NameCorrector.from_vocabulary(_vocab(tmp_path, f"@Rinki = {RINKI}\nGyan =\n"))
    assert "line 2: no aliases after '='" in corrector.problems


def test_a_line_with_an_alias_or_without_an_equals_has_no_such_problem(tmp_path):
    vocab = _vocab(tmp_path, f"plain\n@Madhvi\n@Rinki = {RINKI}\nGyan = {GYAN} !fuzzy\n")
    assert not any("no aliases" in p for p in vocab.problems)


# ===========================================================================================
# 5. stt/guards.py: no dangling joiner after a collapsed doubling
# ===========================================================================================

@pytest.mark.parametrize("text,expected", [
    ("Sure, let's go now, sure, let's go now", "Sure, let's go now"),
    ("Sure, let's go now; sure, let's go now", "Sure, let's go now"),
    ("Never give up, never give up, never give up", "Never give up"),
    (f"{MAIN_THEEK_HOON}, {MAIN_THEEK_HOON}", MAIN_THEEK_HOON),
])
def test_a_collapsed_doubling_with_no_final_mark_drops_the_dangling_joiner(text, expected):
    assert collapse_repeat(text) == (expected, True)


@pytest.mark.parametrize("text,expected", [
    # A real closing mark, on either copy, still wins or survives.
    ("Sure, let's go now, sure, let's go now.", "Sure, let's go now."),
    ("Sure, let's go now. Sure, let's go now", "Sure, let's go now."),
    ("Sure, let's go now? sure, let's go now", "Sure, let's go now?"),
    (f"{MAIN_THEEK_HOON}{DANDA} {MAIN_THEEK_HOON}", f"{MAIN_THEEK_HOON}{DANDA}"),
    # A joiner between two different blocks is mid-sentence and stays.
    ("Hello there friend, hello there friend, how are you how are you",
     "Hello there friend, how are you"),
])
def test_real_closing_marks_and_mid_sentence_commas_survive(text, expected):
    assert collapse_repeat(text) == (expected, True)


def test_text_that_is_not_a_doubling_is_returned_byte_for_byte():
    text = "Sure, let's go now, and then we can eat,"
    assert collapse_repeat(text) == (text, False)


# ===========================================================================================
# 6. stt/whisper_local.py: the failure line is the type name only
# ===========================================================================================

class _DetectingFakeModel:
    def __init__(self, exc):
        self.exc = exc

    def detect_language(self, audio):
        raise self.exc


def _transcriber(fake):
    return WhisperLocalTranscriber("small", "int8", initial_prompt="hello", beam_size=5,
                                   model_factory=lambda size, ct, device: fake, device="cuda")


def test_detect_language_failure_line_names_the_exception_type_and_never_its_message(tone_audio, capsys):
    audio, _ = tone_audio
    t = _transcriber(_DetectingFakeModel(RuntimeError("secret words the model just heard")))
    assert t._detect_hi_or_en(audio) == "hi"
    err = capsys.readouterr().err
    assert "detect_language failed (RuntimeError)" in err
    assert "secret words" not in err
    # Still once per process, not once per chunk.
    t._detect_hi_or_en(audio)
    assert capsys.readouterr().err == ""


# ===========================================================================================
# 7. a filler dropped, then the remainder doubled
# ===========================================================================================

@pytest.mark.parametrize("said,reply,expected", [
    ("um I agree", "I agree. I agree.", "I agree."),
    (f"uh {THEEK_HAI}", f"{THEEK_HAI}{DANDA} {THEEK_HAI}{DANDA}", f"{THEEK_HAI}{DANDA}"),
    ("um okay thanks", "Okay thanks. Okay thanks.", "Okay thanks."),
    ("so yes", "Yes. Yes.", "Yes."),
    ("um I agree", "I agree. I agree. I agree.", "I agree."),
    ("I agree", "I agree. I agree.", "I agree."),   # the existing exact case, unchanged
])
def test_a_doubled_remainder_after_a_dropped_filler_is_collapsed(said, reply, expected):
    text, notes = collapse_input_echo(said, reply)
    assert text == expected
    assert notes


@pytest.mark.parametrize("said,reply", [
    ("um I agree I agree", "I agree. I agree."),     # the speaker really said it twice
    ("um haan haan", "Haan haan."),
    ("haan haan", "haan haan"),
    ("um I agree", "I agree."),
    ("um I agree", "I agree and I agree."),
    ("I agree", "I agree and I agree."),
])
def test_a_reply_that_is_not_a_doubled_remainder_is_untouched(said, reply):
    assert collapse_input_echo(said, reply) == (reply, [])


class _FakeClient:
    def __init__(self, reply):
        self.reply = reply

    def chat(self, **kw):
        return iter([{"message": {"content": self.reply}}])


def _refine(said, reply):
    refiner = OllamaRefiner("qwen2.5:1.5b", "http://localhost:11434", 8.0, "30m",
                            client_factory=lambda host, timeout: _FakeClient(reply))
    return refiner.refine(said, "clean")


@pytest.mark.parametrize("said,reply,expected", [
    ("um I agree", "I agree. I agree.", "I agree."),
    (f"uh {THEEK_HAI}", f"{THEEK_HAI}{DANDA} {THEEK_HAI}{DANDA}", f"{THEEK_HAI}{DANDA}"),
    ("um okay thanks", "Okay thanks. Okay thanks.", "Okay thanks."),
])
def test_the_refiner_never_pastes_a_doubled_remainder(said, reply, expected):
    result = _refine(said, reply)
    assert result.used_fallback is False
    assert result.text == expected
    assert result.loop_trimmed is True


def test_the_refiner_keeps_a_repeat_the_speaker_really_made_after_a_filler():
    result = _refine("um I agree I agree", "I agree. I agree.")
    assert result.used_fallback is False
    assert result.text == "I agree. I agree."
    assert result.loop_trimmed is False


# ===========================================================================================
# 8. trim_repetition_loops is a fixed point
# ===========================================================================================

def test_trim_repetition_loops_is_idempotent_on_a_known_repeated_phrase_example():
    text = " ".join(["stop... my. problem"] * 3 + ["stop..."] * 6 + ["my. problem"])
    once, notes = trim_repetition_loops(text)
    again, more = trim_repetition_loops(once)
    assert once == "stop... my. problem"
    assert again == once and more == []
    assert notes


def test_trim_repetition_loops_is_idempotent_on_a_stuttered_sweep():
    rng = random.Random(20261001)
    units = ["stop... my. problem", "go now,", "ek do teen", "yes", "no way."]
    for _ in range(6000):
        parts = []
        for _ in range(rng.randint(1, 4)):
            parts.extend([rng.choice(units)] * rng.randint(1, 7))
        text = " ".join(parts)
        once, _ = trim_repetition_loops(text)
        again, more = trim_repetition_loops(once)
        assert again == once, text
        assert more == [], text


def test_this_file_has_no_em_dash_and_no_literal_devanagari():
    source = Path(__file__).read_text(encoding="utf-8")
    assert "\u2014" not in source
    assert not re.search("[\u0900-\u097f]", source)
