"""The check that a model's answer keeps every number, and every name that starts with a full stop,
exactly as it was heard (refine/guards.py), and scripts/eval_number_check.py, which counts how often
it says no."""
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_number_check as script  # noqa: E402

from sayso.config import RefineCfg  # noqa: E402
from sayso.pipeline import finalize  # noqa: E402
from sayso.refine.basic import BasicRefiner  # noqa: E402
from sayso.refine.base import GUARDRAIL_REASONS  # noqa: E402
from sayso.refine.guards import guard_reply, number_changed  # noqa: E402
from sayso.textstats import is_short_and_clean  # noqa: E402


class Model:
    """Answers from `replies` (or with the text itself), judged as every model's answer is."""
    name = "smart"

    def __init__(self, replies):
        self.replies = replies

    def refine(self, text, mode):
        return guard_reply(text, self.replies.get(text, text), mode, self.name, False)


CHANGED = [
    ("take .5 mg twice a day", "Take 5 mg twice a day."),
    ("take 5 mg twice a day", "Take .5 mg twice a day."),
    ("take 5 mg twice a day", "Take.5 mg twice a day."),        # reads as .5
    ("take this।5 mg twice a day", "Take this.5 mg twice a day."),
    ("take 3.5 mg twice a day", "Take 3 5 mg twice a day."),
    ("take 3.5 mg twice a day", "Take 3. 5 mg twice a day."),
    ("दवाई .५ mg लेना", "दवाई ५ mg लेना।"),
    ("we meet at 5:30 today", "We meet at 5.30 today."),
    ("we meet at 5 30 today", "We meet at 5:30 today."),
    ("it costs 1,000 rupees", "It costs 1 000 rupees."),
    ("it costs 1,000 rupees", "It costs 1.000 rupees."),
    ("it costs 1,00,000 rupees", "It costs 1 00,000 rupees."),
    ("the otp is 4 4 8 2", "The OTP is 4 8 2."),                 # said twice stays twice
    ("take 5 5 mg please", "Take 5 mg please."),
    ("open .env and .gitignore", "Open env and .gitignore."),
    ("open the .env.old file", "Open the .env old file."),
    ("run ../src/build now", "Run ./src/build now."),
    ("run ./build.sh now", "Run /build.sh now."),
    ("अब ../सूची.txt खोलो", "अब ../सूची txt खोलो।"),
]
# In formal mode the words may change, so no other check sees these.
CHANGED_FORMAL = [
    *[(f"it was {sign}5 yesterday", "It was 5 yesterday.") for sign in "-+\u2013\u2212₹$€£"],
    *[(f"it was 5{mark}30 yesterday", "It was 5 30 yesterday.") for mark in ".:/-\u2013"],
    ("so only .5% of them saw it", "Only .5 of them saw it."),
    ("it was -5% yesterday", "It was --5% yesterday."),
    ("it was -5% yesterday", "It was -5%% yesterday."),
    ("it costs ₹.50 only", "It costs ₹50."),
    ("room 5 and then room 6", "Rooms 6 and 5."),
    ("call 98765 43210 please", "Call 98765 43211."),
]


@pytest.mark.parametrize("mode, heard, reply",
                         [("clean", *row) for row in CHANGED]
                         + [("formal", *row) for row in CHANGED + CHANGED_FORMAL])
def test_an_answer_that_changes_a_number_or_a_dot_name_is_rejected(mode, heard, reply):
    result = guard_reply(heard, reply, mode, "smart", False)
    assert (result.used_fallback, result.reason, result.text) == (True, "number_changed", heard)


GOOD = [
    # The mark before the number, or after the name, is not part of it.
    ("take this।-5 mg twice a day", "Take this. -5 mg twice a day."),
    ("take this।-.5 mg twice a day", "Take this. -.5 mg twice a day."),
    ("take this।-५ mg twice a day", "Take this. -५ mg twice a day."),
    ("take this।+91 98765 43210 twice", "Take this. +91 98765 43210 twice."),
    ("he said ./build.sh", 'He said "./build.sh".'),
    ("the value ./build.sh is fine", "The value (./build.sh) is fine."),
    ("he said ../src", 'He said "../src".'),
    ("the value ../src is fine", "The value (../src) is fine."),
    # What a clean-up does around a number.
    ("um take .5 mg twice a day", "Take .5 mg twice a day."),
    ("only .5% of them saw it", "Only .5% of them saw it."),
    ("version 1.2 is out and 1.3 is next", "Version 1.2 is out, and 1.3 is next."),
    ("count 1,2,3 and go", "Count 1, 2, 3 and go."),
    ("the total is 5 .", "The total is 5."),
    ("we need 5. then we go", "We need 5. Then we go."),
    ("we need 5.then we go", "We need 5. Then we go."),
    ("wait...5 minutes more", "Wait... 5 minutes more."),
    ("wait...then 5 more", "Wait... Then 5 more."),
    ("ok.then 5 more", "Ok. Then 5 more."),
    ("ok .Then 5 more", "Ok. Then 5 more."),
    ("covid-19 cases are up 5%", "COVID-19 cases are up 5%."),
    ("pay +91 98765 43210 and rs. 1,250", "Pay +91 98765 43210 and Rs. 1,250."),
    ("open .env and .gitignore", "Open .env and .gitignore."),
    ("देखो।.env फ़ाइल खोलो", "देखो। .env फ़ाइल खोलो।"),
    ("ठीक है.then 5 बजे", "ठीक है। Then 5 बजे।"),
    ("../\u095eाइल यहाँ है", "../\u092b\u093cाइल यहाँ है।"),    # one spelling of फ़ and the other
    ("कल ५ बजे 1,00,000 रुपये देने हैं", "कल ५ बजे 1,00,000 रुपये देने हैं।"),
    ("उम्म 50% छूट है क्या", "50% छूट है क्या?"),
    ("um kal 5:30 baje milte hain", "Kal 5:30 baje milte hain."),
]
GOOD_FORMAL = [
    ("so basically we need 5,000 more by 10 am okay", "We need 5,000 more by 10 AM."),
    ("so gate-5 is closed now okay", "Gate 5 is closed now."),
    ("wait --5 minutes more", "Wait, 5 minutes more."),
    ("तो मतलब हमें कल ५ बजे तक 2.5 लाख चाहिए", "हमें कल ५ बजे तक 2.5 लाख चाहिए।"),
]


@pytest.mark.parametrize("mode, heard, reply",
                         [("clean", *row) for row in GOOD]
                         + [("formal", *row) for row in GOOD + GOOD_FORMAL])
def test_a_good_answer_with_a_number_is_pasted(mode, heard, reply):
    result = guard_reply(heard, reply, mode, "smart", False)
    assert (result.used_fallback, result.text) == (False, reply)


@pytest.mark.parametrize("mode", ["hindi", "english"])
def test_a_mode_that_rewrites_the_words_may_write_a_number_its_own_way(mode):
    assert not guard_reply("5 30 ko milte hain", "5:30 पर मिलते हैं", mode, "smart", False).used_fallback


def test_an_answer_another_check_rejects_keeps_that_reason():
    assert guard_reply("take 5 mg", "Take 6 mg.", "clean", "smart", False).reason == "word_drift"
    assert {"word_drift", "number_changed"} < GUARDRAIL_REASONS


@pytest.mark.parametrize("text", ["-" * 20_000 + "x", "1" + ",22" * 10_000, "." * 20_000],
                         ids=["signs", "groups", "full stops"])
def test_a_long_run_of_marks_does_not_hold_up_the_paste(text):
    start = time.perf_counter()
    assert not number_changed("clean", text, text)
    assert time.perf_counter() - start < 1


def test_the_basic_clean_up_is_pasted_instead_with_the_number_as_heard():
    heard = "um the otp is 4 4 8 2 and take .5 mg twice a day"
    model = Model({heard: "The OTP is 4 8 2 and take .5 mg twice a day."})
    fin = finalize(heard, RefineCfg(backend="smart"), model)
    assert fin.text == "The otp is 4 4 8 2 and take .5 mg twice a day."
    assert (fin.reason, fin.fallback_basic) == ("number_changed", True)


LINES = script.LINES.read_text(encoding="utf-8").splitlines()
# A number with a decimal point, a comma, a minus or a percent sign.
MARKED = re.compile(r"(?<!\S)-?[₹$]?\.\d|(?<!\S)-\d|\d[.,]\d|%")


def test_the_made_up_lines_are_ones_a_model_is_asked_about():
    assert len(LINES) == len(set(LINES)) == 150
    marked = [line for line in LINES if MARKED.search(line)]
    assert len(marked) >= 75
    skip = RefineCfg().skip_short_words
    assert [line for line in LINES if is_short_and_clean(line, skip)] == []


@pytest.mark.parametrize("mode", ["clean", "formal"])
def test_the_check_accepts_the_basic_clean_up_of_every_made_up_line(mode):
    basic = BasicRefiner()
    model = Model({line: basic.refine(line, "clean").text for line in LINES})
    assert [line for line in LINES if model.refine(line, mode).used_fallback] == []


def test_the_script_prints_counts_and_shows_lines_only_when_asked(tmp_path, monkeypatch, capsys):
    lines = tmp_path / "lines.txt"
    lines.write_text("take .5 mg\n\nroom 7 is free\ncall Meera at 5\nopen .env\n", encoding="utf-8")

    class Half(Model):
        def refine(self, text, mode):
            if text == "open .env":
                return guard_reply(text, "", mode, self.name, False)
            return super().refine(text, mode)

    model = Half({"take .5 mg": "Take 5 mg.", "call Meera at 5": "Call at 5."})
    monkeypatch.setattr(script, "make_refiner", lambda cfg: model)
    argv = [str(lines), "--set", "refine.backend=smart"]
    assert script.main(argv) == 0
    out = capsys.readouterr().out
    assert [line.split(":")[1].split()[0] for line in out.splitlines()] == ["4", "1", "1", "1", "1"]
    assert "(empty 1)" in out
    assert not any(word in out for word in ("mg", "Meera", "room", "env"))
    assert script.main([*argv, "--show"]) == 0
    assert capsys.readouterr().out == out + "    take .5 mg -> Take 5 mg.\n"


def test_the_script_fails_when_no_line_got_an_answer(tmp_path, monkeypatch, capsys):
    lines = tmp_path / "lines.txt"
    lines.write_text("take .5 mg\n", encoding="utf-8")
    monkeypatch.setattr(script, "make_refiner", lambda cfg: Model({"take .5 mg": ""}))
    assert script.main([str(lines), "--set", "refine.backend=smart"]) == 1


@pytest.mark.parametrize("tier", [[], ["--set", "refine.backend=none"]])
def test_the_script_asks_for_a_tier_with_a_model(tier, capsys):
    with pytest.raises(SystemExit):
        script.main(tier)
    assert "refine.backend" in capsys.readouterr().err
