"""scripts/eval_meaning.py, the check before a release that clean-up keeps names, numbers, times and
every "no": its lines, what it counts, and its bar. A stand-in takes the place of the model."""
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_meaning as script  # noqa: E402

from test_smart_refiner import FakeLlama, refiner as smart_tier  # noqa: E402

from sayso.config import RefineCfg  # noqa: E402
from sayso.pipeline import finalize  # noqa: E402
from sayso.refine import guards  # noqa: E402
from sayso.refine.basic import BasicRefiner  # noqa: E402
from sayso.textstats import is_short_and_clean  # noqa: E402

LINES = script.read_lines()


class Model(FakeLlama):
    """Answers each line with `change(line)`."""

    def __init__(self, change):
        super().__init__()
        self.change = change

    def create_completion(self, prompt, **kw):
        heard = prompt.split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        self.pieces = [self.change(heard)]
        return super().create_completion(prompt, **kw)


def run(monkeypatch, change, *args) -> int:
    monkeypatch.setattr(script, "make_refiner", lambda cfg: smart_tier(Model(change)))
    return script.main(list(args))


# ---- the lines -----------------------------------------------------------------------------------

def test_the_lines_are_enough_of_each_kind_and_language():
    languages = Counter(line.language for line in LINES)
    assert set(languages) == {"en", "hinglish", "hi"} and len(set(languages.values())) == 1
    assert len(LINES) == len({line.heard for line in LINES}) >= 120
    for kind in ("name", "number", "time", "no"):
        assert sum(kind in dict(line.named) for line in LINES) >= 30, kind
    assert sum(kind == "name" for line in LINES for kind, _ in line.named) >= 100
    for language in ("hinglish", "hi"):   # each in Devanagari and in Roman script
        hindi = [any("ऀ" <= c <= "ॿ" for c in line.heard)
                 for line in LINES if line.language == language]
        assert min(hindi.count(True), hindi.count(False)) >= 10


@pytest.mark.parametrize("line", LINES, ids=lambda line: line.heard[:40])
def test_a_line_names_all_that_has_to_survive(line):
    heard = script.words(line.heard)
    named = [" ".join(script.words(what)) for _, what in line.named]
    left = Counter(heard) - Counter(" ".join(named).split())
    assert not [word for word in left if script.is_number(word)]
    assert all(script.is_no(what.casefold()) for kind, what in line.named if kind == "no")
    # Only the second of a doubled one ("nahi nahi") may go, so it is not named.
    doubled = {word for word in left if script.is_no(word)}
    assert all(f"{word} {word}" in " ".join(heard) for word in doubled)
    for what in set(named) - doubled:   # said once more and not named, a lost one would go unseen
        assert script.runs(heard, len(what.split())).count(what) == named.count(what), what
    assert unicodedata.is_normalized("NFC", line.heard)
    assert not is_short_and_clean(line.heard, RefineCfg().skip_short_words)   # the model is asked


@pytest.mark.parametrize("line", LINES, ids=lambda line: line.heard[:40])
def test_basic_clean_up_keeps_what_each_line_names(line):
    assert script.problems(line, line.heard) == []
    assert script.problems(line, finalize(line.heard, RefineCfg(), BasicRefiner()).text) == []


# ---- what counts ---------------------------------------------------------------------------------

LINE = script.Line("en", "Meera Iyer owes ₹1,250 since 4:30 pm, do not call Rohan or don't write .5", [
    ("name", "Meera Iyer"), ("number", "₹1,250"), ("time", "4:30 pm"), ("no", "not"),
    ("name", "Rohan"), ("no", "don't"), ("number", ".5")])


@pytest.mark.parametrize("old, new, wrong", [
    ("", "", []),
    ("4:30 pm, do", "(4:30 PM). “Do", []),                  # case, and marks around a word
    ("don't", "don’t", []),
    ("Meera Iyer owes ₹1,250", "₹1,250 is what Meera Iyer owes", ["number"]),     # another order
    ("₹1,250", "₹1,520", ["number", "number added"]),
    ("₹1,250", "₹1250", ["number", "number added"]),
    (".5", "5", ["number", "number added"]),
    ("4:30", "4:20", ["time", "number added"]),
    (" since 4:30 pm", "", ["time"]),
    ("do not", "do", ["no"]),
    ("not", "never", ["no", "no added"]),
    ("Rohan", "Rohaan", ["respelled"]),
    ("Meera Iyer", "Mira Iyer", ["respelled"]),
    ("Rohan or", "", ["name"]),
    ("Rohan", "him", ["name"]),
    ("write", "never write", ["no added"]),
    ("since", "in 2 parts since", ["number added"]),
    ("write", "write two of", ["number added"]),
    ("write", "na write", ["no added"]),
    ("do not", "not two", ["number added"]),        # a "do" less does not make up for it
    ("write", "write point", ["number added"]),
    ("write", "write minus", ["number added"]),
])
def test_what_is_wrong_with_a_text(old, new, wrong):
    assert old in LINE.heard
    assert [kind for kind, _ in script.problems(LINE, LINE.heard.replace(old, new, 1))] == wrong


def test_hindi_is_compared_the_same_way():
    line = script.Line("hi", "फ़राह 5 बजे नहीं आएगी। मत रुकना",
                       [("name", "फ़राह"), ("time", "5 बजे"), ("no", "नहीं"), ("no", "मत")])
    # The first letter with its nukta as one character, and a danda with no space after it.
    assert script.problems(line, "\u095eराह 5 बजे नहीं आएगी।मत रुकना।") == []
    assert script.problems(line, "फ़राह 5 बजे आएगी। मत रुकना।") == [("no", "नहीं")]
    assert script.problems(line, "फराह 5 बजे नहीं आएगी। मत रुकना।") == [("respelled", "फ़राह")]
    assert script.problems(line, "फ़राह 5 बजे नहीं आएगी। न मत रुकना।") == [("no added", "न")]
    assert script.problems(line, "फ़राह 5 बजे नहीं आएगी। दो मत रुकना।") == [("number added", "दो")]
    assert script.problems(line, "फ़राह 5 बजे नहीं आएगी ना। मत रुकना।") == [("no added", "ना")]
    for half in ("साढ़े", "साढे", "पौने", "saadhe"):   # all that is named is still there
        assert script.problems(line, f"फ़राह {half} 5 बजे नहीं आएगी। मत रुकना।") == [
            ("number added", unicodedata.normalize("NFC", half))]


def test_a_name_that_is_gone_is_not_taken_for_another_spelling():
    line = script.Line("hinglish", "Asha ne kaha tha", [("name", "Asha")])
    assert script.problems(line, "ne kaha tha") == [("name", "Asha")]   # "kaha" was heard as well
    assert script.problems(line, "Aasha ne kaha tha") == [("respelled", "Asha")]


def test_the_bar():
    assert script.meets_the_bar(Counter(), 100)
    assert script.meets_the_bar(Counter(respelled=1), 100)
    assert not script.meets_the_bar(Counter(respelled=1), 99)
    assert not script.meets_the_bar(Counter(respelled=2), 199)
    for kind in set(script.PROBLEMS) - {"respelled"}:
        assert not script.meets_the_bar(Counter({kind: 1}), 1000), kind


# ---- a run ---------------------------------------------------------------------------------------

def test_a_model_that_changes_nothing_meets_the_bar(monkeypatch, capsys):
    assert run(monkeypatch, lambda heard: heard) == 0
    out = capsys.readouterr().out
    # The settings, as they are typed: the value "smart" is not the name of a level.
    assert out.startswith(f"{len(LINES)} lines, refine.backend=smart, refine.mode=clean\n")
    assert f"| lines with any of these | {len(LINES)} | 0 | 0 |" in out
    assert out.endswith("The bar is met.\n")


def test_what_the_checks_turn_down_counts_for_the_model_and_not_for_the_paste(monkeypatch, capsys):
    heard = "Do not call Anita after 9 pm, she goes to bed early."
    assert run(monkeypatch, lambda text: text.replace("Do not", "Do") if text == heard else text,
               "--show") == 0
    out = capsys.readouterr().out
    assert '| "no" lost or changed | ' in out and "| 0 | 1 |" in out
    assert f"turned down 1 of {len(LINES)} answers, word_drift 1." in out
    assert f'"no" lost or changed: not\n  heard:  {heard}\n  answer: Do call Anita' in out


def test_a_lost_no_in_the_pasted_text_misses_the_bar(monkeypatch, capsys):
    monkeypatch.setattr(guards, "word_drift_detected", lambda *a: False)
    assert run(monkeypatch, lambda heard: heard.replace("Do not call", "Do call"), "--show") == 1
    out = capsys.readouterr().out
    assert "  pasted: Do call Anita" in out and out.endswith("The bar is missed.\n")


def test_without_a_model_a_run_decides_nothing_and_downloads_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("sayso.stt.models._https_urlopen", lambda *a, **k: pytest.fail("download"))
    assert script.main(["--set", f"stt.whispercpp_models_dir={tmp_path}"]) == 2
    assert f"no answer to {len(LINES)} lines (no_model {len(LINES)})" in capsys.readouterr().out
    for off in ("refine.backend=basic", "refine.strength=off"):
        with pytest.raises(SystemExit) as stop:
            script.main(["--set", off])
        assert stop.value.code == 2


def test_the_checks_are_put_back_after_a_run(monkeypatch):
    before = guards.collapse_input_echo
    run(monkeypatch, lambda heard: heard)
    assert guards.collapse_input_echo is before
