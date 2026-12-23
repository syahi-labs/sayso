"""A Roman-script sentence of the Smart model's reply ends in a full stop, not a danda. Made-up lines
only."""
import pytest

from sayso.refine.danda import latin_danda_to_period


@pytest.mark.parametrize("line,expected", [
    ("hamein yeh kaam kal tak karna chahiye\u0964", "hamein yeh kaam kal tak karna chahiye."),
    ("We ship on Monday\u0964 hum kal milte hain\u0964", "We ship on Monday. hum kal milte hain."),
    ("kya haal hai\u0965", "kya haal hai."),
    ("तुम ठीक हो? see you there\u0964", "तुम ठीक हो? see you there."),   # after any end mark
])
def test_a_roman_sentence_loses_its_danda(line, expected):
    assert latin_danda_to_period(line) == expected


@pytest.mark.parametrize("line", [
    "मैं कल दफ्तर जा रहा हूँ\u0964",
    "कल की meeting में client ने budget approve कर दिया\u0964",    # mixed: has Devanagari
    "I will go to the office, फिर घर\u0964",
    "Flat ४०२\u0964",    # a Devanagari digit counts too
    "ठीक है\u0964 500\u0964 चलो\u0964",    # only a number: textnorm settles it by its neighbours
    "500\u0964", "₹1,200\u0964",
])
def test_a_sentence_with_a_devanagari_letter_keeps_its_danda(line):
    assert latin_danda_to_period(line) == line


def test_only_the_roman_sentence_of_a_mixed_line_changes():
    line = "मैं कल जा रहा हूँ\u0964 see you there\u0964 ठीक है\u0964"
    assert latin_danda_to_period(line) == "मैं कल जा रहा हूँ\u0964 see you there. ठीक है\u0964"


def test_the_spaces_and_line_breaks_between_sentences_stay():
    line = "kal milte hain\u0964\nsee you\u0964  ठीक है\u0964"
    assert latin_danda_to_period(line) == "kal milte hain.\nsee you.  ठीक है\u0964"


def test_it_leaves_other_marks_and_every_word_alone():
    line = "is it ready? yes it is. done!"
    assert latin_danda_to_period(line) == line
