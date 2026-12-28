"""The name corrector: Devanagari or misheard forms of a known name go back to its Latin spelling.

Devanagari here is compared with NFC and never with \\w or \\b (see CONTRIBUTING.md), and every
expected string in this file is checked by Python, not by grep: grep silently misses nukta."""
import unicodedata

import pytest

from sayso.names import NameCorrector, skeleton
from sayso.vocabulary import parse_vocabulary

VOCAB = """\
# people
@Madhvi = माधवी
@Vivek = विवेक
@Savita = सविता, सवीता, सव्ता
# company words that are names
@Rinki = रिंकी
@Syahi = स्याही
@Kavya Labs = काव्य लैब्स
# company words that are ordinary Hindi
Gyan = ज्ञान
Dak = डाक
Kamal = कमल
Patang = पतंग
Sandesh = संदेश
Dhaga = धागा
Kinara = किनारा
"""


def make(tmp_path, body=VOCAB):
    p = tmp_path / "vocabulary.txt"
    p.write_text(body, encoding="utf-8")
    return NameCorrector.from_vocabulary(parse_vocabulary(p))


@pytest.fixture
def nc(tmp_path):
    return make(tmp_path)


def fix(nc, text):
    return nc.correct(text)[0]


# ---- a name with an honorific -----------------------------------------------------------------------------

def test_the_recoverable_form_of_a_name_with_an_honorific(nc):
    assert nc.correct("हाँ, बताइये, रिंकी जी") == ("हाँ, बताइये, Rinki ji", 1)


def test_a_name_whisper_garbled_beyond_recovery_is_left_alone(tmp_path):
    heard = "हाँ, बताइये, डीमिश्चू।"
    plain = make(tmp_path)
    fuzzy = make(tmp_path, "@Rinki = रिंकी !fuzzy\n")
    assert plain.correct(heard) == (heard, 0)
    assert fuzzy.correct(heard) == (heard, 0)


# ---- honorifics -------------------------------------------------------------------------------

def test_a_glued_honorific_splits_off_as_ji(nc):
    assert nc.correct("रिंकीजी आ गए") == ("Rinki ji आ गए", 1)


def test_a_latin_ji_after_a_devanagari_name_is_kept_and_the_name_is_fixed(nc):
    assert nc.correct("रिंकी ji आए") == ("Rinki ji आए", 1)
    assert nc.correct("रिंकीji आए") == ("Rinki ji आए", 1)


def test_a_standalone_ji_is_never_touched(nc):
    for text in ("जी हाँ", "हाँ जी", "जी", "जी, बताइये", "ठीक है जी।", "कल जी मिलेंगे"):
        assert nc.correct(text) == (text, 0)


def test_ji_after_a_comma_or_a_quote_is_not_attached_to_the_name(nc):
    assert nc.correct("रिंकी, जी") == ("Rinki, जी", 1)
    assert nc.correct("\"रिंकी\" जी") == ("\"Rinki\" जी", 1)


def test_ji_on_the_next_line_is_not_attached_to_the_name(nc):
    assert nc.correct("रिंकी\nजी") == ("Rinki\nजी", 1)
    assert nc.correct("ज्ञान\nजी") == ("ज्ञान\nजी", 0)


def test_ji_inside_a_longer_word_is_not_an_honorific(nc):
    assert nc.correct("रिंकी जीवन") == ("Rinki जीवन", 1)


def test_ji_after_a_name_that_was_already_latin_is_left_alone(nc):
    assert nc.correct("Rinki जी") == ("Rinki जी", 0)


# ---- names versus ordinary Hindi words --------------------------------------------------------

def test_a_name_entry_is_corrected_with_or_without_an_honorific(nc):
    assert nc.correct("रिंकी आए") == ("Rinki आए", 1)
    assert nc.correct("रिंकी जी") == ("Rinki ji", 1)
    assert nc.correct("स्याही का काम") == ("Syahi का काम", 1)


def test_an_ordinary_hindi_word_in_an_ordinary_sentence_is_untouched(nc):
    for text in ("यह ज्ञान बहुत अच्छी है", "ज्ञान", "मैंने कमल उठाई", "डाक आ गई", "पतंग लाओ",
                 "संदेश भेजो", "धागा दिखाओ", "किनारा दूर है"):
        assert nc.correct(text) == (text, 0)


def test_an_ordinary_word_becomes_the_company_name_only_before_an_honorific(nc):
    assert nc.correct("ज्ञान जी") == ("Gyan ji", 1)
    assert nc.correct("ज्ञानजी") == ("Gyan ji", 1)
    assert nc.correct("संदेश जी आए") == ("Sandesh ji आए", 1)
    assert nc.correct("किनारा जी, बताइये") == ("Kinara ji, बताइये", 1)
    assert nc.correct("ज्ञान ji") == ("Gyan ji", 1)
    assert nc.correct("ज्ञान, जी") == ("ज्ञान, जी", 0)


def test_the_ordinary_word_rule_survives_an_honorific_a_word_away(nc):
    assert nc.correct("ज्ञान में जी") == ("ज्ञान में जी", 0)


def test_the_default_for_an_alias_line_without_a_marker_is_the_safe_one(tmp_path):
    nc = make(tmp_path, "Rinki = रिंकी\n")
    assert nc.correct("रिंकी आए") == ("रिंकी आए", 0)
    assert nc.correct("रिंकी जी आए") == ("Rinki ji आए", 1)


# ---- people, multi-word, punctuation ----------------------------------------------------------

def test_people_names_come_out_in_latin_letters(nc):
    assert nc.correct("माधवी ने विवेक को बताया") == ("Madhvi ने Vivek को बताया", 2)
    assert nc.correct("सविता, सवीता और सव्ता") == ("Savita, Savita और Savita", 3)


def test_a_multi_word_alias_matches_across_a_single_space_only(nc):
    assert nc.correct("काव्य लैब्स का काम") == ("Kavya Labs का काम", 1)
    assert nc.correct("कथा, ऑडियो") == ("कथा, ऑडियो", 0)
    assert nc.correct("काव्य   लैब्स") == ("Kavya Labs", 1)


def test_attached_punctuation_is_kept_exactly(nc):
    assert nc.correct("रिंकी।") == ("Rinki।", 1)
    assert nc.correct("(रिंकी)") == ("(Rinki)", 1)
    assert nc.correct("\"रिंकी!\"") == ("\"Rinki!\"", 1)
    assert nc.correct("हाँ, रिंकी, आइये…") == ("हाँ, Rinki, आइये…", 1)
    assert nc.correct("रिंकी\nमाधवी") == ("Rinki\nMadhvi", 2)
    assert nc.correct("रिंकी जी।") == ("Rinki ji।", 1)


def test_only_whole_tokens_match_never_a_fragment(nc):
    for text in ("रिंकीगीरी", "अरिंकी", "रिंकियों", "विवेका", "माधवीण"):
        assert nc.correct(text) == (text, 0)


def test_latin_text_and_numbers_are_untouched(nc):
    text = "Rinki ji sent 3 invoices to Madhvi."
    assert nc.correct(text) == (text, 0)
    assert nc.correct("") == ("", 0)


def test_the_text_between_names_is_never_rewritten(nc):
    text = "हाँ  ,   बताइये\t,  रिंकी  जी  ;"
    assert nc.correct(text) == ("हाँ  ,   बताइये\t,  Rinki  ji  ;", 1)


# ---- NFC / NFD --------------------------------------------------------------------------------

def test_matching_is_done_after_nfc_on_both_sides(tmp_path):
    decomposed = "आढ" + "़" + "त"
    precomposed = "आ\u095dत"  # the single legacy codepoint U+095D
    assert decomposed != precomposed
    for alias, heard in ((decomposed, precomposed), (precomposed, decomposed)):
        nc = make(tmp_path, f"@Aadhat = {alias}\n")
        assert nc.correct(f"यह {heard} है") == ("यह Aadhat है", 1)


def test_nfd_text_with_a_latin_alias_matches_too(tmp_path):
    nc = make(tmp_path, "@Zoe = Zoë\n")
    decomposed = unicodedata.normalize("NFD", "Zoë")
    assert decomposed != "Zoë"
    assert nc.correct(f"hi {decomposed}") == ("hi Zoe", 1)


def test_a_latin_alias_is_case_insensitive(tmp_path):
    nc = make(tmp_path, "@Rinki = Rinkee\n")
    assert nc.correct("rinkee ji and RINKEE") == ("Rinki ji and Rinki", 2)


# ---- spelling variants (skeleton) and fuzzy ---------------------------------------------------

def test_the_skeleton_ignores_nukta_nasal_spelling_and_vowel_length():
    assert skeleton("रिंकी") == skeleton("रिन्की") == skeleton("रिँकी") == skeleton("रिंकि")
    assert skeleton("पंजाब") == skeleton("पन्जाब")
    assert skeleton("ज़रूर") == skeleton("जरुर")
    assert skeleton("ऑडियो") == skeleton("आडियो")


def test_spelling_variants_of_a_listed_alias_match_without_being_listed(nc):
    assert nc.correct("रिन्की जी") == ("Rinki ji", 1)
    assert nc.correct("रिँकी") == ("Rinki", 1)
    assert nc.correct("विवेद्ध") == ("विवेद्ध", 0)  # a different consonant cluster is not a variant
    assert nc.correct("विवेक") == ("Vivek", 1)
    assert nc.correct("सन्देश जी") == ("Sandesh ji", 1)


def test_a_name_with_a_sign_typed_as_two_is_that_name_on_both_sides(tmp_path):
    nc = make(tmp_path, "@Komal Iyer = कोमल अय्यर\n@Jon = ज\u093e\u0945न\n@Kaushik = कौशिक\n"
                        "@Kavya = काव्या !before(क\u093e\u0945फी)\n"
                        "@Gaurav = गौरव !after(क\u093e\u0945फी)\n")
    assert nc.correct("क\u093e\u0947मल अय्यर जी") == ("Komal Iyer ji", 1)
    assert nc.correct("क\u093e\u0948शीक जी") == ("Kaushik ji", 1)   # and a long i
    assert nc.correct("जॉन और ज\u093e\u200d\u0945न") == ("Jon और Jon", 2)   # too short for variants
    assert nc.correct("काव्या कॉफी") == ("Kavya कॉफी", 1)
    assert nc.correct("काव्या क\u093e\u0945फी") == ("Kavya क\u093e\u0945फी", 1)
    assert nc.correct("कॉफी गौरव") == ("कॉफी Gaurav", 1)


def test_a_skeleton_match_never_reaches_a_different_ordinary_word(nc):
    # रंक (pauper) shares its consonants with रिंकी and must not collapse into it.
    for text in ("उसकी हालत रंक जैसी है", "रंक जी", "कमाल साहब", "विवेच"):
        assert nc.correct(text)[1] == 0


def test_short_aliases_match_exactly_only(tmp_path):
    nc = make(tmp_path, "@Raj = राज\n")
    assert nc.correct("राज") == ("Raj", 1)
    assert nc.correct("राज़ की बात") == ("राज़ की बात", 0)  # nukta variant: too short to trust


def test_fuzzy_is_off_unless_the_entry_asks_for_it(tmp_path):
    assert make(tmp_path, "@Rinki = रिंकी\n").correct("रिंसी आए") == ("रिंसी आए", 0)
    opted_in = make(tmp_path, "@Rinki = रिंकी !fuzzy\n")
    assert opted_in.correct("रिंसी आए") == ("Rinki आए", 1)
    assert opted_in.correct("रिनकी जी") == ("Rinki ji", 1)


def test_fuzzy_stops_at_one_edit(tmp_path):
    nc = make(tmp_path, "@Rinki = रिंकी !fuzzy\n")
    assert nc.correct("रिंसी") == ("Rinki", 1)        # one substitution (क to स)
    assert nc.correct("रिंसु") == ("रिंसु", 0)         # two substitutions
    assert nc.correct("रिंकीनक") == ("रिंकीनक", 0)     # two insertions
    assert nc.correct("रिकी") == ("रिकी", 0)           # one deletion, but only 2 base letters left


def test_fuzzy_never_applies_to_short_aliases_or_ordinary_words(tmp_path):
    short = make(tmp_path, "@Raj = राज !fuzzy\n")
    assert short.correct("रोज आता हूँ") == ("रोज आता हूँ", 0)
    common = make(tmp_path, "Kamal = कमल !fuzzy\nRinki = रिंकी\n")
    assert common.correct("कमाल जी") == ("कमाल जी", 0)
    assert any("fuzzy" in problem for problem in common.problems)


def test_fuzzy_skips_a_token_that_is_nearly_two_different_entries(tmp_path):
    nc = make(tmp_path, "@Vivek = विवेक !fuzzy\n@Vinek = विनेक !fuzzy\n")
    assert nc.correct("विलेक") == ("विलेक", 0)          # one middle edit from both
    assert nc.correct("विवेक") == ("Vivek", 1)


def test_fuzzy_never_steals_a_word_that_is_another_entrys_alias(tmp_path):
    nc = make(tmp_path, "@Rinki = रिंकी !fuzzy\nRinsi = रिंसी\n")
    assert nc.correct("रिंसी आए") == ("रिंसी आए", 0)   # Rinsi is context-only: no honorific, no change
    assert nc.correct("रिंसी जी") == ("Rinsi ji", 1)


# ---- idempotency and stability ----------------------------------------------------------------

SAMPLES = [
    "हाँ, बताइये, रिंकी जी", "रिंकीजी", "ज्ञान जी", "ज्ञान", "रिंकी", "जी", "काव्य लैब्स",
    "माधवी, विवेक और सविता", "Rinki ji", "", "  ", "रिंकी जी।", "ज्ञानजी।", "रिन्की,जी",
    "ज्ञान ji", "रिंकीji",
]


@pytest.mark.parametrize("text", SAMPLES)
def test_correcting_twice_changes_nothing_more(nc, text):
    once, _ = nc.correct(text)
    assert nc.correct(once) == (once, 0)


def test_an_alias_that_is_another_entrys_canonical_is_dropped_so_the_output_is_stable(tmp_path):
    nc = make(tmp_path, "@Rinki = Madhvi\n@Madhvi = माधवी\n")
    assert any("canonical" in problem for problem in nc.problems)
    once, _ = nc.correct("Madhvi और माधवी")
    assert nc.correct(once)[0] == once


def test_the_same_alias_under_two_names_goes_to_the_first(tmp_path):
    nc = make(tmp_path, "@Rinki = रिंकी\n@Tarana = रिंकी\n")
    assert nc.correct("रिंकी") == ("Rinki", 1)
    assert any("twice" in problem for problem in nc.problems)


# ---- backward compatibility -------------------------------------------------------------------

def test_a_vocabulary_without_aliases_builds_a_corrector_that_does_nothing(tmp_path):
    nc = make(tmp_path, "payment\ninvoice\nरिंकी\n")
    assert not nc
    assert nc.correct("रिंकी जी payment") == ("रिंकी जी payment", 0)


def test_a_missing_file_is_an_empty_corrector(tmp_path):
    nc = NameCorrector.from_path(tmp_path / "missing.txt")
    assert not nc
    assert nc.correct("रिंकी") == ("रिंकी", 0)


# ---- zero-width joiners --------------------------------------------------------------

ZWNJ, ZWJ = "\u200c", "\u200d"


@pytest.mark.parametrize("text", [
    f"रिंकी{ZWNJ}जी", f"रिंकी{ZWJ} जी", f"रिं{ZWNJ}की जी", f"रिंकी{ZWNJ} जी", f"रिं{ZWJ}की{ZWNJ}जी",
])
def test_zero_width_joiners_do_not_hide_a_name(nc, text):
    assert nc.correct(text) == ("Rinki ji", 1)


def test_zero_width_joiners_in_an_alias_or_an_ordinary_word_are_ignored_too(tmp_path):
    assert make(tmp_path, f"@Rinki = रिं{ZWNJ}की\n").correct("रिंकी आए") == ("Rinki आए", 1)
    assert make(tmp_path).correct(f"ज्ञान{ZWJ} जी") == ("Gyan ji", 1)
    assert make(tmp_path).correct(f"यह ज्ञान{ZWNJ} अच्छी है") == (f"यह ज्ञान{ZWNJ} अच्छी है", 0)


def test_a_lone_joiner_is_not_a_word_and_breaks_attachment(nc):
    assert nc.correct(f"रिंकी {ZWNJ} जी") == (f"Rinki {ZWNJ} जी", 1)


def test_an_alias_with_punctuation_between_its_words_is_reported_because_it_can_never_match(tmp_path):
    body = "@Syahi Labs = स्याही-लैब्स\n@Dr Rao = डॉ. राव\n@Syahi Co = Syahi-Co\n@Rinki = रिंकी\n"
    nc = make(tmp_path, body)
    reported = [p for p in nc.problems if "punctuation" in p and "never match" in p]
    assert len(reported) == 3
    # The name on the left is one all the same, and डॉ. राव sounds like it (test_names_both_scripts.py).
    assert nc.correct("स्याही-लैब्स और डॉ. राव") == ("स्याही-लैब्स और Dr Rao", 1)
    assert nc.correct("रिंकी") == ("Rinki", 1)       # the other lines still work


def test_an_alias_with_plain_spaces_between_words_is_fine(tmp_path):
    assert make(tmp_path, "@Dr Rao = डॉक्टर राव\n").problems == ()


def test_ji_idioms_after_an_ordinary_word_are_not_an_honorific(nc):
    for text in ("ज्ञान जी जान से करेंगे", "ज्ञान जी भर के की", "ज्ञान जी हाँ", "ज्ञान जी हां",
                 "ज्ञान जी नहीं", "ज्ञानजी जान से", "संदेश जी भर के"):
        assert nc.correct(text) == (text, 0), text
    assert nc.correct("ज्ञान जी आइये") == ("Gyan ji आइये", 1)
    assert nc.correct("ज्ञान जी, जान") == ("Gyan ji, जान", 1)   # a comma ends the idiom


def test_the_idiom_check_is_for_ordinary_words_only_a_name_is_corrected_regardless(nc):
    assert nc.correct("रिंकी जी जान से") == ("Rinki ji जान से", 1)


@pytest.mark.parametrize("word", ["माधवन", "माधव", "स्याह", "विवेच", "सवितात", "माधवा"])
def test_fuzzy_never_turns_an_ordinary_word_that_differs_at_the_end_into_a_name(tmp_path, word):
    nc = make(tmp_path, "@Madhvi = माधवी !fuzzy\n@Syahi = स्याही !fuzzy\n@Vivek = विवेक !fuzzy\n"
                        "@Savita = सविता !fuzzy\n")
    assert nc.correct(f"यह {word} है") == (f"यह {word} है", 0)


@pytest.mark.parametrize("heard, name", [("रिंसी", "Rinki"), ("रिनकी", "Rinki"), ("सियाही", "Syahi"),
                                         ("विवक", "Vivek"), ("माधबी", "Madhvi")])
def test_fuzzy_still_catches_a_mid_word_near_miss(tmp_path, heard, name):
    nc = make(tmp_path, "@Rinki = रिंकी !fuzzy\n@Syahi = स्याही !fuzzy\n@Vivek = विवेक !fuzzy\n"
                        "@Madhvi = माधवी !fuzzy\n")
    assert nc.correct(f"यह {heard} है") == (f"यह {name} है", 1)
