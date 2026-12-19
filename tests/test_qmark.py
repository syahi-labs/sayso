"""The question-mark post-check the Smart model's gate was measured with. Made-up lines only."""
import pytest

from sayso.refine.qmark import fix_question_marks, is_question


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
