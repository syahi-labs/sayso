"""The question-mark post-check the Smart model's gate was measured with. Made-up lines only."""
import pytest

import re

from sayso.refine import qmark
from sayso.refine.qmark import fix_question_marks, is_question, latin_danda_to_period


@pytest.mark.parametrize("line,expected", [
    ("तुम कहाँ जा रहे हो।", "तुम कहाँ जा रहे हो?"),
    ("क्या तुम कल आओगे", "क्या तुम कल आओगे?"),
    ("What time is the meeting.", "What time is the meeting?"),
    ("Can you send the file", "Can you send the file?"),
    ("आप आएँगे ना", "आप आएँगे ना?"),
    ("Okay so where are we meeting.", "Okay so where are we meeting?"),
])
def test_a_clear_question_gets_a_question_mark(line, expected):
    assert fix_question_marks(line) == expected


@pytest.mark.parametrize("line", [
    "मुझे पता नहीं क्या हुआ।",
    "I know what happened.",
    "Do not send it today.",
    "कल की meeting ठीक है।",
    "Thanks.",
])
def test_statements_and_indirect_questions_are_left_alone(line):
    assert fix_question_marks(line) == line


def test_only_the_question_sentence_changes_and_the_spacing_stays():
    text = "ठीक है।  क्या तुम आओगे।\nमैं कल आऊँगा।"
    assert fix_question_marks(text) == "ठीक है।  क्या तुम आओगे?\nमैं कल आऊँगा।"


def test_it_never_changes_a_word():
    for line in ("what is your name.", "तुम कहाँ हो।", "is it ready"):
        before = line.replace("?", "").replace("।", "").replace(".", "").split()
        after = fix_question_marks(line).replace("?", "").replace("।", "").replace(".", "").split()
        assert before == after


def test_a_one_word_line_is_not_a_question():
    assert is_question("Okay") is False


def _gated_fix(text):
    """The function the gate was measured with: the same code, rejoining with one space."""
    parts = re.split(r"(?<=[.?!।॥])\s+", text.strip())
    out = []
    for p in parts:
        core = p.rstrip()
        if core and qmark.is_question(core):
            if core[-1] in ".।॥":
                core = core[:-1] + "?"
            elif core[-1] not in "?!":
                core = core + "?"
        out.append(core)
    return " ".join(out)


GATE_STYLE_LINES = [
    "कल की meeting में client ने budget approve कर दिया।",
    "क्या तुम कल आओगे। मैं तो आऊँगा। तुम कहाँ हो।",
    "Okay so where are we meeting. I will bring the file. Can you check it.",
    "तुम ठीक हो ना। चलो फिर कल मिलते हैं।",
    "मुझे पता नहीं क्या हुआ। I know what happened.",
    "What is the plan for tomorrow. Do not send it today.",
    "hum kal milte hain",
    "आप कब आ रहे हैं। मैं इंतज़ार कर रहा हूँ",
    "   leading and trailing space.  ",
]


@pytest.mark.parametrize("line", GATE_STYLE_LINES)
def test_the_port_gives_the_same_text_as_the_gated_version_on_single_spaced_lines(line):
    assert fix_question_marks(line) == _gated_fix(line)


# ---- Roman sentences do not end in a danda ----------------------------------------------------

@pytest.mark.parametrize("line,expected", [
    ("hamein yeh kaam kal tak karna chahiye\u0964", "hamein yeh kaam kal tak karna chahiye."),
    ("We ship on Monday\u0964 hum kal milte hain\u0964", "We ship on Monday. hum kal milte hain."),
    ("kya haal hai\u0965", "kya haal hai."),
])
def test_a_roman_sentence_loses_its_danda(line, expected):
    assert latin_danda_to_period(line) == expected


@pytest.mark.parametrize("line", [
    "मैं कल दफ्तर जा रहा हूँ\u0964",
    "कल की meeting में client ने budget approve कर दिया\u0964",    # mixed: has Devanagari
    "I will go to the office, फिर घर\u0964",
])
def test_a_sentence_with_a_devanagari_letter_keeps_its_danda(line):
    assert latin_danda_to_period(line) == line


def test_only_the_roman_sentence_of_a_mixed_line_changes():
    line = "मैं कल जा रहा हूँ\u0964 see you there\u0964 ठीक है\u0964"
    assert latin_danda_to_period(line) == "मैं कल जा रहा हूँ\u0964 see you there. ठीक है\u0964"


def test_it_leaves_other_marks_and_every_word_alone():
    line = "is it ready? yes it is. done!"
    assert latin_danda_to_period(line) == line
