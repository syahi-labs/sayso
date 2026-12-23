import re
import unicodedata
from pathlib import Path

import pytest

from sayso.refine.basic import _HINDI_FILLERS, BasicRefiner
from sayso.refine.guards import guard_reply
from sayso.roman.convert import to_roman
from sayso.textstats import (
    _HINDI_NUMBERS,
    _NUMBER_WORDS,
    DROPPABLE_FILLERS,
    _is_number_token,
    is_short_and_clean,
    latin_ratio,
    trim_repetition_loops,
    word_drift,
    word_sequence_changed,
)


def test_droppable_fillers_cover_common_english_and_hindi_filler_sounds():
    assert {"um", "uh", "so", "okay", "like"} <= DROPPABLE_FILLERS
    assert {"अं", "हम्म", "उम्म", "अरे", "मतलब", "अच्छा"} <= DROPPABLE_FILLERS
    assert all(unicodedata.normalize("NFC", w) == w for w in DROPPABLE_FILLERS)


@pytest.mark.parametrize("raw,out", [
    ("उम्म कल की meeting है", "कल की meeting है"),
    ("कल की meeting है उम्म।", "कल की meeting है।"),
    ("कल की, उम्म, meeting है", "कल की meeting है"),
    ("अम्म कल की meeting है", "कल की meeting है"),
    ("कल की, अम्म, meeting है अम्म।", "कल की meeting है।"),
    ("umm the meeting is, uhh, tomorrow", "the meeting is tomorrow"),
])
def test_a_dropped_umm_is_not_reported_as_drift(raw, out):
    assert word_drift(raw, out) == ([], [])
    assert word_sequence_changed(raw, out) is False


def test_umm_inside_a_real_word_is_still_content():
    missing, _ = word_drift("उम्मीद है कि कल आएगा", "है कि कल आएगा")
    assert missing == ["उम्मीद"]
    assert is_short_and_clean("उम्मीद है", 5) is True
    assert is_short_and_clean("उम्म ठीक है", 5) is False
    assert is_short_and_clean("अम्म ठीक है", 5) is False


@pytest.mark.parametrize("word", ["अम्मा", "अम्मी", "अम्माँ", "अम्मां", "अम्मान", "अम्ल", "उम्मत", "उम्मीदवार"])
def test_a_word_that_only_starts_like_a_filler_is_still_content(word):
    assert word_drift(f"{word} कल आएगी", "कल आएगी")[0] == [word]
    assert word_sequence_changed(f"{word} कल आएगी", "कल आएगी")
    assert is_short_and_clean(f"{word} आई", 5) is True


def _basics_fillers() -> list[str]:
    """The filler sounds that docs/clean-up.md says Basic removes."""
    page = (Path(__file__).resolve().parents[1] / "docs" / "clean-up.md").read_text(encoding="utf-8")
    line = re.search(r"Removes standalone filler sounds: (.+?), and the Hindi (.+?)\.", page)
    return ", ".join(line.groups()).split(", ")


def test_the_three_lists_of_filler_sounds_agree():
    """Basic's, the word check's and the page's. A sound that Basic removes and the word check does
    not know makes it turn down the whole answer of a model that rightly drops it."""
    fillers = _basics_fillers()
    assert _HINDI_FILLERS <= set(fillers) and len(fillers) == 11
    for filler in fillers:
        assert BasicRefiner().refine(f"{filler} ok", "clean").text == "Ok."
        assert filler in DROPPABLE_FILLERS, filler


def test_no_filler_sound_is_a_word_of_the_hindi_word_lists():
    root = Path(__file__).resolve().parents[1]
    words = set()
    for name in ("tests/fixtures/hindi_script/hindi_words.txt", "src/sayso/roman/words.py",
                 "src/sayso/roman/english.py"):
        text = unicodedata.normalize("NFC", (root / name).read_text(encoding="utf-8"))
        words |= set(re.findall("[\u0900-\u0963\u0971-\u097f]+", text))
    assert len(words) > 2500 and "उम्मीद" in words and not words & _HINDI_FILLERS


def test_an_answer_that_drops_the_filler_is_used():
    said, answer = "अम्म मुझे याद नहीं कि मीरा कब आएगी", "मुझे याद नहीं कि मीरा कब आएगी।"
    result = guard_reply(said, answer, "clean", "smart", False)
    assert (result.text, result.used_fallback) == (answer, False)


def test_a_dropped_sentence_opening_acha_is_not_reported_as_drift():
    """A known word_drift false positive: a faithful cleanup that
    dropped a sentence-opening "अच्छा," (Hindi's "okay,"), which DROPPABLE_FILLERS did not
    yet cover. The sentence below is made up."""
    missing, added = word_drift("अच्छा, please send the file to the client",
                                "please send the file to the client")
    assert missing == []
    assert added == []


def test_added_word_and_dropped_negation_are_both_reported():
    # A known failure shape: the model adds क्या and drops कि नहीं.
    missing, added = word_drift("vendor का कुछ mail आया कि नहीं?", "क्या vendor का कुछ mail आया?")
    assert missing == ["कि", "नहीं"]
    assert added == ["क्या"]


def test_dropped_subject_is_reported_missing():
    # A known failure shape: the model drops "vendor से" outright.
    missing, added = word_drift("vendor से कोई mail आया?", "कोई mail आया।")
    assert missing == ["vendor", "से"]
    assert added == []


def test_fillers_dropped_from_the_output_are_not_reported_missing():
    missing, added = word_drift(
        "um so कल की meeting में client ने uh budget approve कर दिया",
        "कल की meeting में client ने budget approve कर दिया।",
    )
    assert missing == []
    assert added == []


def test_so_is_a_droppable_filler_even_though_it_carries_some_meaning():
    missing, added = word_drift("okay so uh we ship on on Monday", "We ship on Monday.")
    assert missing == []
    assert added == []


def test_tokens_are_compared_casefolded():
    missing, added = word_drift("Email भेज दिया क्या?", "email भेज दिया क्या?")
    assert missing == []
    assert added == []


def test_stutter_collapse_is_not_reported_as_drift():
    missing, added = word_drift("we ship on on Monday", "We ship on Monday.")
    assert missing == []
    assert added == []


def test_unchanged_bilingual_question_has_no_drift():
    text = "आप कहाँ जा रहे हैं? Where are you going?"
    missing, added = word_drift(text, text)
    assert missing == []
    assert added == []


def test_a_single_added_word_is_reported():
    missing, added = word_drift("कल मीटिंग है", "कल मीटिंग बिल्कुल है")
    assert missing == []
    assert added == ["बिल्कुल"]


def test_tokenizer_splits_on_danda_and_double_danda():
    missing, added = word_drift("नमस्ते। कैसे हो? श्लोक॥", "नमस्ते कैसे हो श्लोक")
    assert missing == []
    assert added == []


def test_tokenizer_splits_on_latin_punctuation_and_quotes():
    missing, added = word_drift('He said "hello" (loudly), didn’t he?',
                                 "He said hello loudly didn’t he")
    assert missing == []
    assert added == []


def test_nfc_normalizes_a_decomposed_nukta_before_comparing():
    # ड़ (DDA with nukta) has both a single precomposed code point (U+095C) and a two-code-point
    # decomposed form (U+0921 DA + U+093C combining nukta sign). A recorder, a keyboard, and a
    # model's own tokenizer are not guaranteed to agree on which one they emit.
    precomposed = "ब" + "ड़" + "ा"
    decomposed = "ब" + "ड" + "़" + "ा"
    assert precomposed != decomposed  # sanity check: genuinely different code points
    # U+095C is on Unicode's composition-exclusion list, so NFC does not recompose it -- it
    # normalizes *both* forms down to the same decomposed sequence instead. That is still exactly
    # what word_drift needs: the two inputs collapse to one token either way.
    assert unicodedata.normalize("NFC", precomposed) == unicodedata.normalize("NFC", decomposed)
    missing, added = word_drift(decomposed, precomposed)
    assert missing == []
    assert added == []


def test_latin_ratio_unaffected_by_the_new_imports():
    assert latin_ratio("") == 0.0
    assert latin_ratio("hello world") == 1.0
    assert latin_ratio("नमस्ते दुनिया") == 0.0


def test_exactly_eight_clean_words_is_short_and_clean():
    assert is_short_and_clean("one two three four five six seven eight", 8) is True


def test_nine_words_is_not_short_and_clean():
    assert is_short_and_clean("one two three four five six seven eight nine", 8) is False


def test_three_words_with_a_filler_is_not_short_and_clean():
    assert is_short_and_clean("um we ship", 8) is False


def test_max_words_zero_always_disables_the_skip():
    assert is_short_and_clean("hi", 0) is False


def test_devanagari_and_hinglish_tokens_are_counted_correctly():
    # 5 tokens: vendor, से, कोई, mail, आया -- well under the limit and no filler present.
    assert is_short_and_clean("vendor से कोई mail आया?", 8) is True
    # Same sentence at a limit below its token count must not pass.
    assert is_short_and_clean("vendor से कोई mail आया?", 4) is False


# ---- trim_repetition_loops ---------------------------------------------------------------
# All examples here are invented (repeated placeholder words), not spoken content: the
# failure shape is a word repeated several times in a row inside a hallucination; the mechanism
# under test is the repeat, not the specific word.


def test_a_short_run_is_left_alone():
    text = "लूप लूप शब्द यहां है"  # the same token twice is an ordinary stutter, not a loop
    assert trim_repetition_loops(text) == (text, [])


def test_a_run_of_five_is_left_alone():
    """Below REPETITION_MIN_TOKEN_RUN (6): generous on purpose, because ordinary emphatic
    speech repeats a word this many times on its own ("very very very very very good")."""
    text = "शुरुआत लूप लूप लूप लूप लूप अंत"
    assert trim_repetition_loops(text) == (text, [])


def test_a_token_repeated_past_the_minimum_run_is_collapsed_to_one():
    text = "शुरुआत लूप लूप लूप लूप लूप लूप अंत"
    out, notes = trim_repetition_loops(text)
    assert out == "शुरुआत लूप अंत"
    assert notes == ["'लूप' x6"]


def test_a_token_repeated_exactly_at_the_minimum_run_is_collapsed():
    text = "a loop loop loop loop loop loop b"
    out, notes = trim_repetition_loops(text)
    assert out == "a loop b"
    assert len(notes) == 1


def test_a_token_repeated_one_short_of_the_minimum_run_is_left_alone():
    text = "a loop loop loop loop loop b"
    assert trim_repetition_loops(text) == (text, [])


def test_a_two_word_phrase_repeated_is_collapsed_to_one_occurrence():
    text = "start मैं जा मैं जा मैं जा मैं जा end"
    out, notes = trim_repetition_loops(text)
    assert out == "start मैं जा end"
    assert notes == ["'मैं जा' x4"]


def test_a_three_word_phrase_repeated_is_collapsed_to_one_occurrence():
    text = "red blue green red blue green red blue green red blue green yellow"
    out, notes = trim_repetition_loops(text)
    assert out == "red blue green yellow"
    assert notes == ["'red blue green' x4"]


def test_a_two_word_phrase_repeated_only_three_times_is_left_alone():
    """Below REPETITION_MIN_PHRASE_REPEATS (4): three repeats of a short phrase is ordinary
    speech, not a hallucination loop."""
    text = "it was very very very good good good indeed"
    assert trim_repetition_loops(text) == (text, [])


def test_case_and_nfc_variants_of_the_same_token_still_count_as_a_repeat():
    text = "Loop LOOP loop loop loop loop end"
    out, notes = trim_repetition_loops(text)
    assert out == "Loop end"  # the first occurrence's original spelling is kept
    assert notes == ["'Loop' x6"]


def test_empty_text_is_returned_unchanged():
    assert trim_repetition_loops("") == ("", [])


def test_no_repetition_at_all_returns_the_text_unchanged():
    text = "this is an ordinary clean sentence with no repeats"
    assert trim_repetition_loops(text) == (text, [])


def test_two_separate_loops_are_both_collapsed():
    text = "a a a a a a middle b b b b b b end"
    out, notes = trim_repetition_loops(text)
    assert out == "a middle b end"
    assert len(notes) == 2


# ---- numbers are exempt, however long the run (a PIN, phone number or amount read digit by
# digit is real repetition, never a hallucination loop) --------------------------------------


def test_a_repeated_amount_is_never_collapsed():
    text = "total is 1 0 0 0 0 rupees"
    assert trim_repetition_loops(text) == (text, [])


def test_a_pin_read_as_repeated_digits_is_never_collapsed():
    text = "PIN 1 1 1 1"
    assert trim_repetition_loops(text) == (text, [])


def test_a_phone_number_with_repeated_two_digit_groups_is_never_collapsed():
    text = "call 98 00 00 00 00"
    assert trim_repetition_loops(text) == (text, [])


def test_a_digit_run_longer_than_the_token_threshold_is_still_never_collapsed():
    """Unlike an ordinary word, a run of the same digit can legitimately run past even the
    generous REPETITION_MIN_TOKEN_RUN threshold (an 8-digit PIN read one digit at a time)."""
    text = "PIN 9 9 9 9 9 9 9 9"
    assert trim_repetition_loops(text) == (text, [])


def test_a_repeated_number_word_is_never_collapsed():
    text = "room number one one one one"
    assert trim_repetition_loops(text) == (text, [])


def test_a_hindi_number_word_is_never_collapsed():
    text = "कमरा नंबर एक एक एक एक"
    assert trim_repetition_loops(text) == (text, [])


def test_a_phrase_with_only_one_number_token_among_others_is_not_exempt():
    """The exemption used to fire when ANY token in the
    phrase was a number word, which meant a phrase that merely mentions a number ("yeh 1
    rupya", repeated identically four times, saying the same amount over and over rather than
    reading out a list of different ones) escaped trimming even though it reads far more like
    a hallucination loop than a real number reading. Fixed: only an ALL-number phrase is
    exempt (see the "dो/do" tests below for why over-exempting on a homonym is the more
    dangerous direction)."""
    text = "yeh 1 rupya yeh 1 rupya yeh 1 rupya yeh 1 rupya"
    out, notes = trim_repetition_loops(text)
    assert out == "yeh 1 rupya"
    assert notes == ["'yeh 1 rupya' x4"]


def test_an_all_number_phrase_is_still_exempt():
    """The corrected rule's other half: a phrase that really is entirely numbers (reading out
    a sequence, "1 2 1 2 1 2 1 2" or similar) stays exempt, unlike the mixed case above."""
    text = "1 2 1 2 1 2 1 2 end"
    assert trim_repetition_loops(text) == (text, [])


@pytest.mark.parametrize("phrase", ["bata do", "कर दो", "to do"])
def test_a_homonym_of_a_number_word_does_not_exempt_an_ordinary_phrase(phrase):
    """The bug this fixes: दो/do is also the Hindi word for "two", but "bata do" (tell me),
    "कर दो" (do it) and "to do" (English) are ordinary phrases, not number readings, and a
    hallucination loop built from any of them must still be caught."""
    text = " ".join([phrase] * 5)
    out, notes = trim_repetition_loops(text)
    assert out == phrase
    assert notes == [f"{phrase!r} x5"]


def test_nine_oh_oh_oh_oh_oh_oh_is_kept():
    """"oh" for zero, in a phone-number-style reading: the repeated unit here is the bare
    single-token run of "oh" (six times), which -- like every other entry in the number-word
    set -- is exempt on its own, whatever precedes it."""
    text = "nine oh oh oh oh oh oh"
    assert trim_repetition_loops(text) == (text, [])


# ---- number exemption: edge punctuation, "contains a digit" not "is only digits", romanized
# Hindi numbers, Hindi scale words, and the double/triple reading convention -------------------


def test_a_repeated_digit_followed_by_a_comma_is_never_collapsed():
    text = "PIN 1, 1, 1, 1, 1, 1,"
    assert trim_repetition_loops(text) == (text, [])


def test_a_repeated_digit_followed_by_a_period_is_never_collapsed():
    text = "code 1. 1. 1. 1. 1. 1."
    assert trim_repetition_loops(text) == (text, [])


def test_a_repeated_devanagari_digit_followed_by_a_comma_is_never_collapsed():
    text = "पिन १, १, १, १, १, १,"
    assert trim_repetition_loops(text) == (text, [])


def test_a_repeated_hindi_number_word_followed_by_a_comma_is_never_collapsed():
    text = "कमरा एक, एक, एक, एक, एक, एक,"
    assert trim_repetition_loops(text) == (text, [])


def test_a_thousands_separator_inside_the_token_is_still_recognised_as_a_number():
    """"contains a digit" rather than "is only digits": an internal comma (no edge punctuation
    to strip) must not defeat the check."""
    text = "amount 1,200 1,200 1,200 1,200 1,200 1,200"
    assert trim_repetition_loops(text) == (text, [])


def test_repeated_zero_with_trailing_punctuation_is_never_collapsed():
    text = "code 0, 0, 0, 0, 0, 0,"
    assert trim_repetition_loops(text) == (text, [])


def test_double_and_triple_reading_convention_is_never_collapsed():
    """The Indian-English convention for reading out a repeated digit ("double zero" for "00",
    "triple nine" for "999"): a phone or PIN read this way repeats "double"/"triple" the same
    structural way a bare digit run does. Repeat counts here are chosen to meet the ordinary
    thresholds (6 single-token, 4 phrase), so this is a real test of the exemption, not just a
    case too short to trip the guardrail either way."""
    phrase_text = "double zero double zero double zero double zero end"
    assert trim_repetition_loops(phrase_text) == (phrase_text, [])
    token_text = "double double double double double double five"
    assert trim_repetition_loops(token_text) == (token_text, [])


@pytest.mark.parametrize("word,count_word", [
    ("ek", 1), ("do", 2), ("teen", 3), ("char", 4), ("chaar", 4), ("paanch", 5),
    ("chhe", 6), ("chhah", 6), ("saat", 7), ("aath", 8), ("nau", 9), ("das", 10),
])
def test_romanized_hindi_number_words_are_never_collapsed(word, count_word):
    text = f"room {word} {word} {word} {word} {word} {word} please"
    assert trim_repetition_loops(text) == (text, [])


@pytest.mark.parametrize("word", ["सौ", "हज़ार", "हजार", "लाख", "करोड़", "अरब"])
def test_hindi_scale_words_are_never_collapsed(word):
    text = f"paanch {word} {word} {word} {word} {word} {word} rupaye"
    assert trim_repetition_loops(text) == (text, [])


def test_hindi_teens_number_words_are_never_collapsed():
    text = "कमरा ग्यारह ग्यारह ग्यारह ग्यारह ग्यारह ग्यारह"
    assert trim_repetition_loops(text) == (text, [])


@pytest.mark.parametrize("text", [
    "room eleven eleven eleven eleven eleven eleven",
    "code twenty five twenty five twenty five twenty five",
    "code twenty-five twenty-five twenty-five twenty-five twenty-five twenty-five",
    "नंबर पचास पचास पचास पचास पचास पचास",
    "number pachees pachees pachees pachees pachees pachees",
    "5 million 5 million 5 million 5 million",
    "5 billion 5 billion 5 billion 5 billion",
    "5 crores 5 crores 5 crores 5 crores",
    "5 lakhs 5 lakhs 5 lakhs 5 lakhs",
    "5 lacs 5 lacs 5 lacs 5 lacs",
    "add ½ ½ ½ ½ ½ ½ cup",
    "कप ⅓ ⅓ ⅓ ⅓ ⅓ ⅓",
    "1 ½ 1 ½ 1 ½ 1 ½",
    "ओटीपी जीरो जीरो जीरो जीरो जीरो जीरो",
])
def test_larger_number_words_are_never_collapsed(text):
    assert trim_repetition_loops(text) == (text, [])


@pytest.mark.parametrize("text", ["the pin is four, four, four, four", "पिन पांच, पांच, पांच, पांच है",
                                  "पिन जीरो, जीरो, जीरो, जीरो है",
                                  "code twenty-five, twenty-five, twenty-five, twenty-five"])
def test_a_number_word_in_a_comma_list_is_never_collapsed(text):
    assert trim_repetition_loops(text) == (text, [])


def test_the_hindi_numbers_are_complete_and_known_in_roman_letters_too():
    assert [len(row.split()) for row in _HINDI_NUMBERS] == [9] + [10] * 8   # 11 to 19, 20 to 29, ...
    missing = [word for row in _HINDI_NUMBERS for word in row.split()
               if not _is_number_token(to_roman(word.split("/")[0]).text.casefold())]
    assert missing == ["साठ"]      # "saath" is nearly always "with", so "ek saath" is no number


@pytest.mark.parametrize("words", [
    "twelve fifteen fifty eighty पच्चीस निन्यानवे dus",
    "ज़ीरो जीरो वन टू थ्री फ़ोर फोर फ़ाइव फाइव सिक्स सेवन एट नाइन टेन इलेवन ट्वेल्व थर्टीन",
    "फ़ोर्टीन फोर्टीन फ़िफ़्टीन फिफ्टीन सिक्सटीन सेवनटीन एटीन नाइनटीन ट्वेंटी थर्टी",
    "फ़ोर्टी फोर्टी फ़िफ़्टी फिफ्टी सिक्सटी सेवेंटी एटी नाइंटी हंड्रेड थाउज़ेंड थाउजेंड मिलियन बिलियन डबल ट्रिपल",
    "आधा आधे आधी हाफ़ हाफ डेढ़ ढाई सवा half aadha aadhe aadhi dedh dhai sava",
    "पाव क्वार्टर paav pav quarter",
])
def test_the_lists_have_the_usual_number_words(words):
    words = unicodedata.normalize("NFC", words).split()
    assert [word for word in words if not _is_number_token(word)] == []


def test_every_number_word_is_nfc_as_the_words_it_is_compared_with():
    assert {unicodedata.normalize("NFC", word) for word in _NUMBER_WORDS} == _NUMBER_WORDS


@pytest.mark.parametrize("phrase, times", [("ek saath", 4), ("one-way", 6)])
def test_a_phrase_with_a_number_word_in_it_is_no_number(phrase, times):
    assert trim_repetition_loops(" ".join([phrase] * times))[0] == phrase


# ---- legitimate emphatic repetition: none of these are loops ----------------


def test_very_repeated_four_times_is_left_alone():
    assert trim_repetition_loops("very very very very good") == ("very very very very good", [])


def test_haan_repeated_four_times_is_left_alone():
    text = "haan haan haan haan theek hai"
    assert trim_repetition_loops(text) == (text, [])


def test_bye_repeated_four_times_is_left_alone():
    assert trim_repetition_loops("okay bye bye bye bye") == ("okay bye bye bye bye", [])


# ---- whitespace and line breaks survive untouched -------------------------------------------


def test_multiline_input_with_no_loop_is_byte_identical():
    text = "line one\n\nline two with   extra   spaces\tand a tab\nline three"
    assert trim_repetition_loops(text) == (text, [])


def test_a_collapsed_run_preserves_the_surrounding_line_breaks():
    text = "before\nloop loop loop loop loop loop\nafter"
    out, notes = trim_repetition_loops(text)
    assert out == "before\nloop\nafter"
    assert notes == ["'loop' x6"]


# ---- whole-utterance duplication ---------------------------------------------
# A short clip can come back as one sentence sequence twice over. The run-based thresholds above
# (6 token repeats, 4 phrase repeats) cannot see a 2x copy of a whole utterance.

REPEATED = "The courier is running late. We can wait. The courier is running late. We can wait."
REPEATED_ONCE = "The courier is running late. We can wait."

# The whole-utterance collapse is conditional on an implausible words-per-second rate (the
# caller must pass audio_s). 0.5 s is fast enough that any text of 3 or more words trips it, so
# the tests in this first block exercise the collapse RULE itself; the conditions under which it
# runs at all are pinned in the next block.
FAST = 0.5


def trim_fast(text):
    return trim_repetition_loops(text, FAST)


def test_the_doubled_string_collapses_to_one_copy():
    out, notes = trim_fast(REPEATED)
    assert out == REPEATED_ONCE
    assert notes


def test_the_same_sentence_twice_in_devanagari_collapses():
    once = "मुझे लगता है कि कुछ गड़बड़ है।"
    out, notes = trim_fast(f"{once} {once}")
    assert out == once
    assert notes


def test_the_same_sentence_twice_in_hinglish_collapses():
    once = "Kal meeting में client ने budget approve कर दिया।"
    out, notes = trim_fast(f"{once} {once}")
    assert out == once
    assert notes


def test_three_copies_collapse_to_one():
    out, notes = trim_fast(" ".join([REPEATED_ONCE] * 3))
    assert out == REPEATED_ONCE
    assert notes


def test_the_second_copy_may_differ_in_case_punctuation_and_whitespace():
    out, _ = trim_fast("Send the file to Meera today!  send the FILE to meera, today")
    assert out == "Send the file to Meera today!"


def test_a_joining_comma_is_replaced_by_the_texts_own_closing_punctuation():
    """The first copy's own text is kept, but a comma that only joined it to the second copy
    must not survive as a dangling comma: the closing punctuation of the whole text stands in."""
    out, _ = trim_fast("Send the file today, send the file today.")
    assert out == "Send the file today."
    out, _ = trim_fast("Send the file today, send the file today")
    assert out == "Send the file today"


def test_leading_and_trailing_whitespace_of_the_text_is_preserved():
    out, _ = trim_fast(f"\n{REPEATED}\n")
    assert out == f"\n{REPEATED_ONCE}\n"


def test_nukta_is_compared_after_nfc_so_a_precomposed_second_copy_still_matches():
    """U+095B (precomposed ZA) is a composition exclusion: NFC turns it into U+091C U+093C, so
    the two spellings only agree after normalisation. Built from escapes on purpose, since a
    pasted literal may already be in either form."""
    first = "यह ह\u091c\u093cार रुपये का बिल है"
    second = "यह ह\u095bार रुपये का बिल है"
    assert first != second
    out, _ = trim_fast(f"{first} {second}")
    assert out == first


def test_near_duplicates_that_differ_in_a_word_do_not_collapse():
    text = "I think there is some problem. I think there is another problem."
    assert trim_fast(text) == (text, [])
    text = "मुझे लगता है कि कुछ गड़बड़ है। मुझे लगता है कि सब ठीक है।"
    assert trim_fast(text) == (text, [])


def test_a_repeat_with_extra_words_around_it_is_not_a_whole_utterance_duplicate():
    text = "Okay so send the file today send the file today please"
    assert trim_fast(text) == (text, [])


@pytest.mark.parametrize("text", [
    "haan haan", "bye bye", "very very good", "very very very good",
    "It's fine. It's fine.",             # two words per copy: under the floor
    "Thank you. Thank you.",
    "ठीक है। ठीक है।",
])
def test_legitimate_short_repetition_is_left_alone(text):
    assert trim_fast(text) == (text, [])


def test_a_spoken_digit_sequence_repeated_is_never_collapsed():
    for text in ("1 0 0 0 1 0 0 0", "PIN 1234 1234", "98 00 00 00 00 98 00 00 00 00",
                 "एक दो तीन एक दो तीन", "one two three one two three"):
        assert trim_fast(text) == (text, [])


def test_a_pin_repeated_as_one_token_is_under_the_word_floor_and_untouched():
    assert trim_fast("PIN 1234 1234") == ("PIN 1234 1234", [])
    assert trim_fast("the code is 4821 4821") == ("the code is 4821 4821", [])


def test_a_copy_containing_a_non_number_word_is_not_exempt_even_with_digits_inside():
    out, _ = trim_fast("call me on 9 at noon call me on 9 at noon")
    assert out == "call me on 9 at noon"


def test_collapse_is_idempotent():
    for text in (REPEATED, " ".join([REPEATED_ONCE] * 3), "मुझे लगता है कि कुछ गड़बड़ है। " * 2,
                 "start loop loop loop loop loop loop end", "haan haan", "a b c a b c a b c a b c"):
        once, _ = trim_fast(text)
        assert trim_fast(once) == (once, [])


def test_a_loop_inside_each_copy_and_the_duplicate_both_collapse():
    inner = "start " + "loop " * 6 + "end"
    out, notes = trim_fast(f"{inner} {inner}")
    assert out == "start loop end"
    assert len(notes) >= 2


def test_an_ordinary_sentence_with_no_repetition_is_byte_identical():
    text = "  Please send the quarterly report to Meera by Friday evening.\n"
    assert trim_fast(text) == (text, [])


def test_collapse_reports_a_note_naming_the_copy_count():
    _, notes = trim_fast(" ".join([REPEATED_ONCE] * 3))
    assert any("x3" in n for n in notes)


# ---- the collapse is conditional on an implausible rate -------------------------------------------
# An unconditional 2x collapse deletes real speech (chants, emphasis, a read-back).
# Only an implausible words-per-second rate of the text being collapsed licenses it.

REAL_REPEATS = [
    "जय श्री राम जय श्री राम",
    "हर हर महादेव हर हर महादेव",
    "भारत माता की जय! भारत माता की जय!",
    "Oh my god, oh my god!",
    "Are you sure? Are you sure?",
    "I love you, I love you.",
    "Go team go! Go team go!",
    "milk, eggs, bread. milk, eggs, bread.",
    "testing one two three testing one two three",
    "PIN is 1234 PIN is 1234",
]


@pytest.mark.parametrize("text", REAL_REPEATS)
def test_real_repeated_speech_is_untouched_without_audio(text):
    assert trim_repetition_loops(text) == (text, [])
    assert trim_repetition_loops(text, None) == (text, [])


@pytest.mark.parametrize("text", REAL_REPEATS)
def test_real_repeated_speech_is_untouched_at_a_plausible_rate(text):
    """Slow enough that the words/s is what a person says: the longest of these is 8 words,
    given 4 s here (2 words/s, under the 4.0 line)."""
    assert trim_repetition_loops(text, 4.0) == (text, [])


def test_the_chant_at_two_seconds_is_untouched():
    text = "जय श्री राम जय श्री राम"  # 6 words in 2.0 s = 3 words/s
    assert trim_repetition_loops(text, 2.0) == (text, [])


def test_the_doubled_string_at_its_short_duration_still_collapses():
    out, notes = trim_repetition_loops(REPEATED, 2.58)  # 16 words: 6.2 words/s
    assert out == REPEATED_ONCE and notes


def test_the_tiled_threshold_is_strictly_above_four_words_per_second():
    eight = "a b c d a b c d"
    assert trim_repetition_loops(eight, 2.0) == (eight, [])      # exactly 4.0
    assert trim_repetition_loops(eight, 1.99)[0] == "a b c d"    # just over


def test_the_rate_is_measured_on_the_text_before_the_collapse():
    """16 words are implausible in 3.9 s (4.1/s) even though the collapsed 8 are not."""
    assert trim_repetition_loops(REPEATED, 3.9)[0] == REPEATED_ONCE
    assert trim_repetition_loops(REPEATED, 4.1) == (REPEATED, [])   # 3.9 words/s


def test_a_clip_of_ten_seconds_or_more_is_never_collapsed_by_rate():
    text = " ".join(["send the file today"] * 2)
    assert trim_repetition_loops(text, 10.0) == (text, [])


def test_a_very_short_text_is_not_collapsed_even_at_an_absurd_rate():
    assert trim_repetition_loops("yes yes yes", 0.1) == ("yes yes yes", [])


def test_with_no_audio_the_existing_run_trim_still_works():
    out, notes = trim_repetition_loops("start loop loop loop loop loop loop end")
    assert out == "start loop end" and notes


def test_the_collapse_is_reported_as_a_whole_repeat_note():
    from sayso.textstats import has_whole_repeat_note
    _, notes = trim_repetition_loops(REPEATED, 2.58)
    assert has_whole_repeat_note(notes)
    _, notes = trim_repetition_loops("start loop loop loop loop loop loop end", 2.0)
    assert notes and not has_whole_repeat_note(notes)


def test_collapse_repeat_can_be_forced_off_or_on_regardless_of_audio():
    assert trim_repetition_loops(REPEATED, 2.58, collapse_repeat=False) == (REPEATED, [])
    assert trim_repetition_loops(REPEATED, collapse_repeat=True)[0] == REPEATED_ONCE


def test_a_sentence_end_ellipsis_keeps_the_first_copy_as_written():
    out, _ = trim_fast("Send the file today… send the file today.")
    assert out == "Send the file today…" or out == "Send the file today…".replace("S", "S")


# ---- implausible_rate ------------------------------------------------------------------------

from sayso.textstats import implausible_rate  # noqa: E402


def test_the_doubled_string_rate_is_implausible():
    assert implausible_rate(2.58, REPEATED) is True  # 16 words in 2.58 s = 6.2 words/s


def test_ordinary_speech_rates_are_not_flagged():
    assert implausible_rate(2.0, "please send the file to the client today") is False  # 4/s
    assert implausible_rate(2.0, REPEATED_ONCE) is False  # 4 words/s


def test_the_threshold_is_strictly_above_five_words_per_second():
    ten = "a b c d e f g h i j"
    assert implausible_rate(2.0, ten) is False  # exactly 5.0
    assert implausible_rate(1.99, ten) is True


def test_a_clip_of_ten_seconds_or_more_is_never_flagged():
    text = " ".join(["word"] * 100)
    assert implausible_rate(10.0, text) is False
    assert implausible_rate(9.99, text) is True


def test_a_very_short_text_is_never_flagged():
    assert implausible_rate(0.4, "yes okay") is False
    assert implausible_rate(0.4, "") is False


def test_three_words_are_below_the_floor_however_fast():
    assert implausible_rate(0.5, "one two three") is False  # 6 words/s, but only 3 words


def test_a_custom_threshold_can_be_passed():
    ten = "a b c d e f g h i j"
    assert implausible_rate(2.0, ten, threshold=4.0) is True
    assert implausible_rate(2.0, ten) is False


def test_a_zero_length_clip_does_not_divide_by_zero():
    assert implausible_rate(0.0, "one two three four five") is False


def test_devanagari_words_count_the_same_way():
    assert implausible_rate(1.0, "मुझे लगता है कि कुछ गड़बड़ है") is True  # 6 words in 1 s


def test_a_duplicate_that_only_appears_after_the_stutters_collapse_is_caught():
    """Each copy carries its own loop; the run trim has to go first for the copies to match."""
    copy = "send the file " + "please " * 6 + "today"
    out, notes = trim_repetition_loops(f"{copy} {copy}", FAST)
    assert out == "send the file please today"


def test_idempotency_holds_across_a_randomised_sweep():
    import random
    rng = random.Random(7)
    vocab = ("a b c d the is fine हाँ है 1 0 ek . , । it's go go. go, go! x y … "
             "go go go").split()
    for _ in range(4000):
        base = " ".join(rng.choice(vocab) for _ in range(rng.randint(0, 14)))
        for text in (base, f"{base} {base}", f"{base} " * 3):
            for audio_s in (None, FAST):
                once, _ = trim_repetition_loops(text, audio_s)
                assert trim_repetition_loops(once, audio_s) == (once, [])


def test_a_joiner_rewrite_that_creates_a_new_run_is_trimmed_in_the_same_call():
    """Collapsing "go. ... go," to the first copy swaps the joiner for the closing punctuation,
    which can make six "go" words alike. The run trim goes once more after a collapse."""
    text = "x y go. go. go. go. go. go, x y go go go go go go."
    once, notes = trim_repetition_loops(text, FAST)
    assert trim_repetition_loops(once, FAST) == (once, [])
    assert once == "x y go."


# word_sequence_changed: the strict, order- and count-aware form of word_drift.

def test_strict_guard_accepts_a_faithful_cleanup_with_punctuation_and_fillers_dropped():
    assert not word_sequence_changed("um कल की meeting में client ने uh budget approve कर दिया",
                                     "कल की meeting में client ने budget approve कर दिया।")
    assert not word_sequence_changed("okay so uh we ship on on Monday", "We ship on Monday.")


def test_strict_guard_accepts_a_kept_filler_that_is_really_a_content_word():
    assert not word_sequence_changed("I like the new design", "I like the new design.")


def test_strict_guard_accepts_dandas_and_case_changes_only():
    assert not word_sequence_changed("नमस्ते कैसे हो email भेजो", "नमस्ते। कैसे हो? Email भेजो।")


def test_strict_guard_rejects_dropping_a_word_that_appears_twice():
    """word_drift passes this: "file" is still present once. A known failure shape: the
    second mention of a word disappears."""
    raw, out = "send the file and check the file today", "send the file and check today"
    assert word_drift(raw, out) == ([], [])
    assert word_sequence_changed(raw, out)


def test_strict_guard_rejects_a_moved_word():
    raw, out = "kal subah meeting hai", "meeting kal subah hai"
    assert word_drift(raw, out) == ([], [])
    assert word_sequence_changed(raw, out)


def test_strict_guard_rejects_an_added_copy_of_a_word():
    raw, out = "client ne budget approve kiya aur bhej diya", "client ne budget approve kiya aur client ne bhej diya"
    assert word_drift(raw, out) == ([], [])
    assert word_sequence_changed(raw, out)


def test_strict_guard_rejects_an_introduced_stutter():
    assert word_sequence_changed("we ship on Monday", "we ship on on Monday")


def test_strict_guard_rejects_a_stutter_collapsed_in_one_place_and_added_in_another():
    """Squashing both sides alone would pass this: both become "the file"."""
    assert word_sequence_changed("the the file", "the file file")


@pytest.mark.parametrize("raw,out", [
    ("I think I think we should go", "I think we should go."),
    ("send the send the file", "Send the file."),
    ("the meeting the meeting is today", "The meeting is today."),
    ("we should uh we should go", "We should go."),
    ("मैं कल मैं कल आऊँगा", "मैं कल आऊँगा।"),
    ("we we we ship", "We ship."),
    ("I think I I think we go", "I think we go."),
    ("send it send send it", "Send it."),
    ("मैं कल मैं मैं कल आऊँगा", "मैं कल आऊँगा।"),
])
def test_strict_guard_accepts_a_collapsed_repeat_of_up_to_three_words(raw, out):
    """Rule 1 of the refiner prompt asks for accidental repeats to go; a restart of a short
    phrase is the common long-dictation shape of one."""
    assert not word_sequence_changed(raw, out)


def test_strict_guard_does_not_collapse_a_repeat_longer_than_three_words():
    assert word_sequence_changed("please send me the file please send me the file",
                                 "Please send me the file.")


def test_strict_guard_rejects_a_repeat_the_reply_made_by_deleting_words_between_copies():
    assert word_sequence_changed("the file the file", "the the file")


def test_strict_guard_accepts_a_kept_repeat():
    assert not word_sequence_changed("we we ship I think I think", "We we ship, I think I think.")


def test_strict_guard_rejects_a_moved_filler():
    assert word_sequence_changed("so we go now", "We go now so.")


def test_strict_guard_shares_word_drift_blind_spot_for_content_fillers():
    """Documented, not wanted: a filler-list word used as content can be deleted unnoticed,
    and one between two copies of a phrase lets them collapse."""
    assert not word_sequence_changed("I like it", "I it")
    assert not word_sequence_changed("I said so I said it", "I said it")


def test_strict_guard_collapsed_form_approximation_edges():
    """Documented edges of comparing fully collapsed forms: a partial collapse of a nested
    repeat falls back to raw (safe), and an odd leftover of a real stutter passes."""
    assert word_sequence_changed("I think I I think", "I think I think")
    assert not word_sequence_changed("I think I I think", "I I think")


def test_strict_guard_rejects_an_added_filler_even_one_present_elsewhere():
    assert word_sequence_changed("so we ship on Monday", "so we ship so on Monday")
    assert word_sequence_changed("we ship on Monday", "well we ship on Monday")


def test_strict_guard_rejects_dropped_and_added_words_like_word_drift_does():
    assert word_sequence_changed("vendor से कोई mail आया?", "कोई mail आया।")
    assert word_sequence_changed("कल मीटिंग है", "कल मीटिंग बिल्कुल है")


def test_strict_guard_compares_nfc_normalised_devanagari():
    decomposed = unicodedata.normalize("NFD", "ज़रूर भेज दो")
    assert not word_sequence_changed(decomposed, unicodedata.normalize("NFC", "ज़रूर भेज दो।"))


NUMBERS_SAID_TWICE = [
    "twenty-five thirty-six forty-one",
    "two + two = four",        # a sign that stands alone is no word
    "one two nine- ।",
    "two+ three four",
    "twenty-five + thirty-six = sixty-one",
    "98-76 five twenty-five -",
    "पच्चीस, तीस, दो",
]


@pytest.mark.parametrize("line", NUMBERS_SAID_TWICE)
def test_a_text_of_only_numbers_said_twice_is_kept_whole(line):
    text = f"{line} {line}"
    assert trim_repetition_loops(text, collapse_repeat=True) == (text, [])


def test_a_hyphenated_word_that_is_no_number_is_still_collapsed():
    text = "a one-way street, a one-way street."
    assert trim_repetition_loops(text, collapse_repeat=True)[0] == "a one-way street."
