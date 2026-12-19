"""Echo collapse, joiner handling and the loop-trim cascade.

It must stay free of the em dash (U+2014) and of literal Devanagari: every Devanagari string below is
an explicit \\u escape, per the repo's nukta warning (see CONTRIBUTING.md).

Contents:
  1. collapse_input_echo must not delete a real repeat whose unit is itself a filler
  2. stt/guards.py: a dash or colon between two copies is not a closing mark
  3. trim_repetition_loops: the cascade documented and pinned
  4. names.py: owned aliases computed once, no unused parameter, lines within 100 columns
  5. vocabulary.py: `if not aliases:`
"""
from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

import pytest

from sayso.names import NameCorrector
from sayso.refine.ollama_refiner import OllamaRefiner
from sayso.stt.guards import collapse_repeat
from sayso.textstats import collapse_input_echo, trim_repetition_loops
from sayso.vocabulary import parse_vocabulary

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "sayso"

ACCHA = "\u0905\u091a\u094d\u091b\u093e"          # filler: acchha
ARE = "\u0905\u0930\u0947"                        # filler: are
MATLAB = "\u092e\u0924\u0932\u092c"               # filler: matlab
CHALO = "\u091a\u0932\u094b"                      # chalo
THEEK_HAI = "\u0920\u0940\u0915 \u0939\u0948"     # theek hai
MAIN_THEEK_HAI = "\u092e\u0948\u0902 \u0920\u0940\u0915 \u0939\u0948"   # three words
RINKI = "\u092e\u0941\u0902\u0936\u0940"
DANDA = "\u0964"


# ===========================================================================================
# 1. collapse_input_echo: a filler the unit itself uses is never "dropped"
# ===========================================================================================

@pytest.mark.parametrize("said,reply,expected", [
    ("um I agree", "I agree. I agree.", "I agree."),
    ("um okay thanks", "Okay thanks. Okay thanks.", "Okay thanks."),
    ("uh no", "No. No.", "No."),
    (f"{ACCHA} {CHALO}", f"{CHALO}{DANDA} {CHALO}{DANDA}", f"{CHALO}{DANDA}"),
    ("um haan bilkul", "Haan bilkul. Haan bilkul.", "Haan bilkul."),
    ("so yes", "Yes. Yes.", "Yes."),
    ("um okay", "Okay. Okay.", "Okay."),                 # the unit is a filler, the um is not
    (f"{ACCHA} {THEEK_HAI}", f"{THEEK_HAI}{DANDA} {THEEK_HAI}{DANDA}", f"{THEEK_HAI}{DANDA}"),
])
def test_a_filler_dropped_and_the_remainder_doubled_is_still_collapsed(said, reply, expected):
    text, notes = collapse_input_echo(said, reply)
    assert text == expected
    assert notes


@pytest.mark.parametrize("said,reply", [
    # The speaker's own repeat of a word that is also a droppable filler.
    ("okay okay", "Okay, okay."),
    ("um okay okay", "Okay, okay."),
    ("okay okay okay", "Okay, okay, okay."),
    ("okay um okay", "Okay. Okay."),
    (f"{ACCHA} {ACCHA}", f"{ACCHA}, {ACCHA}{DANDA}"),
    (f"{ARE} {ARE}", f"{ARE}, {ARE}!"),
    (f"{MATLAB} {MATLAB}", f"{MATLAB}, {MATLAB}{DANDA}"),
    ("hmm hmm", "Hmm, hmm."),
    ("well well", "Well, well."),
    ("like like", "Like, like."),
    ("so so", "So, so."),
    # Real repeats around a dropped filler, and plain repeats.
    ("um I agree I agree", "I agree. I agree."),
    ("I agree um I agree", "I agree. I agree."),
    ("haan haan theek hai", "Haan haan, theek hai."),
    ("uh no no", "No no."),
    (f"{CHALO} {CHALO}", f"{CHALO}, {CHALO}{DANDA}"),
    ("um bye bye", "Bye bye."),
    (f"{ACCHA} {ACCHA} {THEEK_HAI}", f"{ACCHA} {ACCHA}, {THEEK_HAI}{DANDA}"),
    # Not a doubling at all.
    ("um I agree", "I agree."),
    ("um I agree", "I agree and I agree."),
])
def test_a_real_repeat_is_never_collapsed(said, reply):
    assert collapse_input_echo(said, reply) == (reply, [])


def test_the_exact_echo_case_still_collapses_even_for_a_filler_unit():
    """The reply is the input said again, whole: that is the original (unchanged) echo rule."""
    assert collapse_input_echo("okay okay", "Okay, okay. Okay, okay.")[0] == "Okay, okay."


class _FakeClient:
    def __init__(self, reply):
        self.reply = reply

    def chat(self, **kw):
        return iter([{"message": {"content": self.reply}}])


def _refine(said, reply):
    refiner = OllamaRefiner("qwen2.5:1.5b", "http://localhost:11434", 8.0, "30m",
                            client_factory=lambda host, timeout: _FakeClient(reply))
    return refiner.refine(said, "clean")


@pytest.mark.parametrize("said,reply", [
    ("okay okay", "Okay, okay."),
    ("um okay okay", "Okay, okay."),
    (f"{ACCHA} {ACCHA}", f"{ACCHA}, {ACCHA}{DANDA}"),
])
def test_the_refiner_keeps_a_filler_the_speaker_said_twice(said, reply):
    result = _refine(said, reply)
    assert result.used_fallback is False
    assert result.text == reply
    assert result.loop_trimmed is False
    assert result.reason == ""


def test_the_refiner_still_collapses_a_doubled_remainder_after_a_filler():
    result = _refine("uh no", "No. No.")
    assert result.used_fallback is False and result.text == "No." and result.loop_trimmed is True


def test_the_echo_docstring_describes_the_filler_skip_and_its_rule():
    doc = inspect.getdoc(collapse_input_echo).lower()
    assert "filler" in doc
    assert "unit" in doc
    assert "okay okay" in doc            # the worked example of the rule


# ===========================================================================================
# 2. guards: only a sentence end survives from the first copy
# ===========================================================================================

@pytest.mark.parametrize("text,expected", [
    ("Sure, let's go now - sure, let's go now", "Sure, let's go now"),
    ("Sure, let's go now: sure, let's go now", "Sure, let's go now"),
    ("Sure, let's go now, sure, let's go now", "Sure, let's go now"),
    ("Sure, let's go now; sure, let's go now", "Sure, let's go now"),
    (f"{MAIN_THEEK_HAI}, {MAIN_THEEK_HAI}", MAIN_THEEK_HAI),
])
def test_a_joiner_between_the_copies_is_dropped(text, expected):
    assert collapse_repeat(text) == (expected, True)


@pytest.mark.parametrize("text,expected", [
    ("Sure, let's go now. sure, let's go now", "Sure, let's go now."),
    ("Sure, let's go now? sure, let's go now", "Sure, let's go now?"),
    ("Sure, let's go now! sure, let's go now", "Sure, let's go now!"),
    ("Sure, let's go now... sure, let's go now", "Sure, let's go now..."),
    ("Sure, let's go now - sure, let's go now.", "Sure, let's go now."),
    ("Sure, let's go now: sure, let's go now?", "Sure, let's go now?"),
    (f"{MAIN_THEEK_HAI}{DANDA} {MAIN_THEEK_HAI}", f"{MAIN_THEEK_HAI}{DANDA}"),
    ("Hello there friend, hello there friend, how are you how are you",
     "Hello there friend, how are you"),
])
def test_a_real_closing_mark_survives_from_either_copy(text, expected):
    assert collapse_repeat(text)[0] == expected


def test_with_final_mark_has_no_leftover_no_op_strip():
    from sayso.stt import guards

    source = inspect.getsource(guards._with_final_mark)
    assert "stripped.rstrip" not in source and ".strip()" not in source
    assert source.count("comma or semicolon") <= 1     # the comment no longer repeats the docstring


# ===========================================================================================
# 3. trim_repetition_loops: the cascade
# ===========================================================================================

def test_a_collapsed_run_that_pushes_a_neighbouring_repeat_over_its_threshold_is_trimmed():
    text = "very good very good very good" + " very" * 6 + " good"
    once, notes = trim_repetition_loops(text)
    assert once == "very good"
    assert notes
    assert trim_repetition_loops(once) == (once, [])


def test_the_fixpoint_helper_documents_the_cascade():
    from sayso import textstats

    doc = inspect.getdoc(textstats._trim_runs_to_fixpoint).lower()
    assert "threshold" in doc and "neighbour" in doc
    assert "very good" in doc


# ===========================================================================================
# 4. names.py: owned aliases computed once, no unused parameter, 100 columns
# ===========================================================================================

class _CountingDict(dict):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.values_calls = 0

    def values(self):
        self.values_calls += 1
        return super().values()


def _many(tmp_path, n=25):
    path = tmp_path / "vocabulary.txt"
    lines = [f"@Name{i} = alias{i}" for i in range(n)] + [f"Word{i} = other{i}" for i in range(n)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return NameCorrector.from_vocabulary(parse_vocabulary(path))


def test_the_counts_scan_the_alias_table_once_not_once_per_entry(tmp_path):
    corrector = _many(tmp_path)
    corrector._exact = _CountingDict(corrector._exact)
    assert corrector.name_count == 25
    assert corrector._exact.values_calls <= 1
    corrector._exact.values_calls = 0
    assert corrector.word_count == 25
    assert corrector._exact.values_calls <= 1


def test_the_counts_still_ignore_an_entry_whose_aliases_were_all_dropped(tmp_path):
    path = tmp_path / "vocabulary.txt"
    path.write_text(f"@Rinki = {RINKI}\n@Ghost = Rinki\nGyan = {RINKI}\n", encoding="utf-8")
    corrector = NameCorrector.from_vocabulary(parse_vocabulary(path))
    assert (corrector.alias_count, corrector.name_count, corrector.word_count) == (1, 1, 0)


def test_the_count_code_has_no_unused_parameter_and_fits_100_columns():
    source = (SRC / "names.py").read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    klass = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "NameCorrector")
    touched = [f for f in klass.body if isinstance(f, ast.FunctionDef)
               and (f.name in ("name_count", "word_count") or "compiled" in f.name
                    or "owned" in f.name)]
    assert {f.name for f in touched} >= {"name_count", "word_count"}
    for func in touched:
        used = {n.id for n in ast.walk(func) if isinstance(n, ast.Name)}
        for arg in func.args.args[1:]:
            assert arg.arg in used, f"{func.name} has an unused parameter {arg.arg}"
        for number in range(func.lineno, func.end_lineno + 1):
            assert len(lines[number - 1]) <= 100, f"names.py line {number} is {len(lines[number - 1])} long"


# ===========================================================================================
# 5 and 6. vocabulary.py cleanup, README wrap
# ===========================================================================================

def test_vocabulary_reports_a_missing_alias_without_the_redundant_sep_test():
    source = (SRC / "vocabulary.py").read_text(encoding="utf-8")
    assert "if sep and not aliases" not in source
    assert "no aliases after '='" in source


def test_this_file_has_no_em_dash_and_no_literal_devanagari():
    source = Path(__file__).read_text(encoding="utf-8")
    assert "\u2014" not in source
    assert not re.search("[\u0900-\u097f]", source)
