import time

import pytest

from sayso.textnorm import normalize


def test_strips_wrapping_quotes():
    assert normalize('"hello there"') == "hello there"
    assert normalize("'नमस्ते'") == "नमस्ते"
    assert normalize("“quoted”") == "quoted"


def test_keeps_quotes_when_another_quote_is_inside():
    assert normalize('"she said "hi" to me"') == '"she said "hi" to me"'
    assert normalize("'it's fine'") == "'it's fine'"


def test_keeps_mismatched_wrapping_quotes():
    assert normalize("\"hello'") == "\"hello'"


def test_replaces_em_dash_with_comma_space():
    assert normalize("कल—आज") == "कल, आज"
    assert normalize("a — b") == "a, b"


def test_keeps_en_dash():
    assert normalize("2019–2021") == "2019–2021"


def test_collapses_horizontal_whitespace_but_keeps_newlines():
    assert normalize("  a   b \t c  ") == "a b c"
    assert normalize("line one  \n   line two\n\nline three") == "line one\nline two\n\nline three"


def test_no_space_before_danda_or_period():
    assert normalize("मैं आई ।") == "मैं आई।"
    assert normalize("done .") == "done."
    assert normalize("ok ,") == "ok,"


@pytest.mark.parametrize("line", [
    "take .5 mg twice a day",
    "दवाई छोटी है। .5 mg लेना",
    "रोज़ .५ गोली लेना",
    "open .env and .gitignore",
    "यह .env में है",
    "open the .MD file",
    "run ./build.sh in ../src",
    "room 5 .6, room 5 ,600",   # closed up, two numbers would read as one
    "the timer is at :30 now",
    "यह :३० पर है",
])
def test_a_mark_that_is_part_of_a_number_or_a_name_keeps_the_space_before_it(line):
    assert normalize(line) == line


@pytest.mark.parametrize("raw,want", [
    ("ok .", "ok."),
    ("है ।", "है।"),
    ("है .", "है।"),
    ("हम ।5 लोग", "हम।5 लोग"),   # a danda is never part of a number
    ("5 .", "5."),
    ("we meet at 5 :30 today", "we meet at 5:30 today"),   # one time
    ("कल ५ :३० बजे आना", "कल ५:३० बजे आना"),
    ("wait ... what", "wait... what"),
    ("we ship .Then we rest", "we ship.Then we rest"),
])
def test_a_mark_that_ends_a_sentence_still_loses_the_space_before_it(raw, want):
    assert normalize(raw) == want


@pytest.mark.parametrize("raw,want", [
    ("take this।5 mg", "take this. 5 mg"),   # not this.5
    ("take this।५ mg", "take this. ५ mg"),
    ("take this।।5 mg", "take this. 5 mg"),
    ("take this ।.5 mg", "take this. .5 mg"),
    ("call me at 4।5 pm", "call me at 4. 5 pm"),
    ("it was cold।-5 at night", "it was cold. -5 at night"),
    ("pay now।₹500 only", "pay now. ₹500 only"),
    ("pay now।$5 only", "pay now. $5 only"),
    ("pay now।€5 only", "pay now. €5 only"),
    ("pay now।£.50 only", "pay now. £.50 only"),
    ("open this।.env is there", "open this. .env is there"),
    ("look here।/usr/bin is a folder", "look here. /usr/bin is a folder"),   # not ./usr/bin
    ("see page 1।/2 is next", "see page 1. /2 is next"),
])
def test_a_full_stop_in_place_of_a_danda_never_joins_the_number_or_name_after_it(raw, want):
    assert normalize(raw) == want
    assert normalize(want) == want


@pytest.mark.parametrize("raw,want", [
    ("दवाई है।5 गोली लेना", "दवाई है।5 गोली लेना"),   # this danda stays, and is no part of a number
    ("(take this।) 5 mg", "(take this.) 5 mg"),
    ("“take this।” 5 mg", "“take this.” 5 mg"),
    ("wait।... what", "wait.... what"),
])
def test_a_danda_gets_no_space_where_it_joins_no_number(raw, want):
    assert normalize(raw) == want


def test_empty_stays_empty():
    assert normalize("") == ""
    assert normalize("   ") == ""


def test_sentence_ender_follows_last_word_script_live_examples():
    assert (
        normalize("Yes, it's ready। आगे कोई काम बाकी नहीं है।")
        == "Yes, it's ready. आगे कोई काम बाकी नहीं है।"
    )
    assert (
        normalize("Yes, honestly, it's nothing like a problem।")
        == "Yes, honestly, it's nothing like a problem."
    )
    assert (
        normalize("अक्सर तो मैं लिख रहा हूँ, it's late.")
        == "अक्सर तो मैं लिख रहा हूँ, it's late."
    )
    assert (
        normalize("हाँ, वह ऐसे चलता है, I mean, I've done that.")
        == "हाँ, वह ऐसे चलता है, I mean, I've done that."
    )


def test_hindi_sentence_ending_in_period_becomes_danda():
    assert normalize("यह ठीक है.") == "यह ठीक है।"


def test_sentence_ender_follows_last_word_script():
    assert normalize("यह okay।") == "यह okay."


def test_mixed_script_last_word_is_unchanged():
    assert normalize("कल की मीटिंगroom.") == "कल की मीटिंगroom."
    assert normalize("कल की मीटिंगroom।") == "कल की मीटिंगroom।"


def test_decimal_point_and_danda_survive_together():
    assert normalize("3.5 kg भेज दो।") == "3.5 kg भेज दो।"


def test_number_last_token_falls_back_to_last_word_with_a_letter():
    assert normalize("Total is 45.") == "Total is 45."


def test_hindi_last_word_with_english_middle_stays_danda():
    assert (
        normalize("कल की meeting में client ने budget approve कर दिया।")
        == "कल की meeting में client ने budget approve कर दिया।"
    )


def test_english_last_word_with_hindi_middle_becomes_period():
    assert normalize("यह document submit कर दो.") == "यह document submit कर दो।"


def test_abbreviation_period_is_not_a_sentence_split():
    assert normalize("e.g. this one।") == "e.g. this one."


def test_a_hindi_abbreviation_and_a_numbered_list_keep_their_full_stops():
    """The whole path is in tests/test_hindi_full_stops.py."""
    assert normalize("यह ठीक है।डॉ. मीरा आएँगी.") == "यह ठीक है।डॉ. मीरा आएँगी।"   # no space between
    assert normalize("ये लाना है।1. दूध 2. ब्रेड.") == "ये लाना है।1. दूध 2. ब्रेड।"
    assert normalize("'डॉ. मीरा' आई.") == "'डॉ. मीरा' आई।"
    assert normalize("यह (No. 5।)") == "यह (No. 5.)"
    assert normalize("ड\u093e\u0945. मीरा आई.") == "ड\u093e\u0945. मीरा आई।"   # डॉ. in two signs
    assert normalize("मैंने बी.ए. किया है.") == "मैंने बी.ए। किया है।"   # initials
    # What that costs: a sentence that ends in one gets no danda, and two sentences that end in 1
    # and in 2 are taken for a list.
    assert normalize("कुल 500 रु. ठीक है.") == "कुल 500 रु. ठीक है।"
    assert normalize("कमरा 1. कमरा 2. ठीक है.") == "कमरा 1. कमरा 2. ठीक है।"
    too_long = "1. " + "9" * 5000                                           # for int()
    assert normalize(f"{too_long}. ठीक है.") == f"{too_long}. ठीक है।"


def test_a_number_said_over_and_over_is_tidied_at_once():
    """A speech model that gets stuck can write such a row. Without the limit in `_NUMBER_ROW` this
    took 37 s."""
    row = "1. " * 20_000
    start = time.perf_counter()
    assert normalize(row) == row.strip()
    assert time.perf_counter() - start < 5


def test_mixed_sentence_follows_last_word_script():
    raw = "Look, normally वह यहाँ नहीं आता है, but मुझे नहीं पता आज वह क्यों आ गया."
    assert normalize(raw) == "Look, normally वह यहाँ नहीं आता है, but मुझे नहीं पता आज वह क्यों आ गया।"


@pytest.mark.parametrize("raw,want", [
    ("This is done। 500।", "This is done. 500."),
    ("Is it done? 500। 600। Then go.", "Is it done? 500. 600. Then go."),
    ("It is done. 500. 600।", "It is done. 500. 600."),       # past a number with a full stop
    ("Is it done?। 500।", "Is it done? 500."),                # and past a mark on its own
    ("It is done. 500?।", "It is done. 500?"),
    ("It is done. 500।5 more", "It is done. 500. 5 more"),    # not 500.5
    ("500। It is done।", "500. It is done."),                 # nothing before it: the words after
    ("500। Okay. ठीक है।", "500. Okay. ठीक है।"),             # of the next sentence, no further
    ("500। Dr. मीरा is here।", "500. Dr. मीरा is here."),     # which "Dr." does not end
    ("500। 600? Okay", "500. 600? Okay"),                     # nor need it have an end mark
    ("1 ½। It is done।", "1 ½. It is done."),                 # ½ is a number, no letter
    ("½। It is done।", "½. It is done."),
    # The words next to it are Hindi, so the danda stays, and so does a full stop.
    ("Okay? ठीक है। 500।", "Okay? ठीक है। 500।"),
    ("Okay? ठीक है. 500।", "Okay? ठीक है। 500।"),
    ("Okay? मैं... 500।", "Okay? मैं... 500।"),
    ("500। ठीक है। Okay.", "500। ठीक है। Okay."),
    ("500। ठीक है. Okay.", "500। ठीक है। Okay."),
    ("500। ठीक है? Okay।", "500। ठीक है? Okay."),
    ("500। मैं... Okay।", "500। मैं... Okay."),
    ("500। Meeting है। Okay.", "500। Meeting है। Okay."),
    ("ठीक है. 500. चलो.", "ठीक है। 500. चलो।"),
    ("मैं... 500.", "मैं... 500."),
    # Not only a number, or no words to go by.
    ("Okay? ५००।", "Okay? ५००।"),                             # digits in Devanagari are Hindi
    ("Okay? আমি আসছি। 500।", "Okay? আমি আসছি। 500।"),   # Bengali ends in a danda too
    ("500। 600।", "500। 600।"),
])
def test_the_danda_after_only_a_number_goes_by_the_words_next_to_it(raw, want):
    assert normalize(raw) == want
    assert normalize(want) == want


def test_sentence_ender_fix_is_idempotent():
    raw = "Look, normally वह यहाँ नहीं आता है, but मुझे नहीं पता आज वह क्यों आ गया."
    once = normalize(raw)
    assert normalize(once) == once


def test_sentence_ender_fix_keeps_multiple_lines():
    raw = "Line one is english.\nदूसरी पंक्ति हिंदी में है."
    assert normalize(raw) == "Line one is english.\nदूसरी पंक्ति हिंदी में है।"


def test_quote_wrapped_latin_text_with_a_trailing_danda_is_idempotent():
    # Validation case: dropping the danda left the text fully quoted, and only a second pass
    # stripped the quotes.
    danda = "।"
    for raw, want in [('"Is it ok?"' + danda, "Is it ok?"), ("'Really?'" + danda, "Really?")]:
        once = normalize(raw)
        assert once == want
        assert normalize(once) == once
