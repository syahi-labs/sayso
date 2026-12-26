"""Hindi words in Roman script (sayso.roman): the spelling rules, the two word tables, the guard
that lets the step change only a word's script, and the accuracy and speed on the made-up sets in
tests/fixtures/hindi_script/. No model, no network, no file outside the repository."""
import logging
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path

import pytest

from sayso.roman import (REASON_ERROR, REASON_GUARD, REASON_UNKNOWN, convert, english, rules,
                         to_english, to_roman, words)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "hindi_script"
sys.path.insert(0, str(ROOT / "scripts"))

import eval_hindi_script as ev  # noqa: E402

SRC = ROOT / "src" / "sayso" / "roman"


def roman(text, **kw):
    result = to_roman(text, **kw)
    assert result.reason == "", result.reason
    return result.text


def is_deva(token):
    return any(rules.is_devanagari_letter(c) for c in token)


# ---- spelling by rule -------------------------------------------------------------------------

@pytest.mark.parametrize("deva, spelled", [
    ("मिलते", "milte"), ("बोलते", "bolte"), ("करना", "karna"), ("कमरा", "kamra"),
    ("समझना", "samajhna"), ("लड़की", "ladki"), ("कहना", "kehna"), ("पहले", "pehle"),
    ("गई", "gayi"), ("हुए", "hue"), ("करेंगे", "karenge"), ("बच्चे", "bacche"),
    ("हिन्दी", "hindi"), ("सड़क", "sadak"), ("मौसम", "mausam"), ("ठीक", "theek"),
    ("ज्ञान", "gyaan"), ("दुःख", "dukh"), ("विश्वास", "vishwas"), ("स्वागत", "swagat"),
    ("दोस्तों", "doston"), ("ॐ", "om"),
    ("मित्र", "mitra"), ("सत्य", "satya"),          # the vowel kept after a र or य cluster
    ("दफ्तर", "daftar"),                            # फ as f inside a word
    ("करें", "karein"), ("अतः", "atah"), ("अरेऽ", "are"),   # final nasal े, visarga, avagraha
    ("स\u095cक", "sadak"),                         # ड़ as one character
])
def test_the_rules_spell_a_word_the_way_chat_does(deva, spelled):
    """No diacritics, and the inherent vowel dropped where speakers drop it: milte, not milate."""
    assert rules.romanize(deva) == spelled


def test_every_letter_and_sign_the_rules_know_comes_out_as_plain_ascii_letters():
    for consonant in rules.CONSONANTS:
        for sign in ["", rules.VIRAMA + "क", *rules.VOWEL_SIGNS, rules.ANUSVARA, rules.VISARGA]:
            spelled = rules.romanize(consonant + sign)
            assert spelled and spelled.isascii() and spelled.isalpha(), consonant + sign
    for vowel in rules.INDEPENDENT_VOWELS:
        spelled = rules.romanize(vowel)
        assert spelled and spelled.isascii() and spelled.isalpha(), vowel


def test_a_letter_the_rules_do_not_know_is_refused_never_guessed():
    assert rules.romanize("ॻप") is None          # a Sindhi letter
    assert rules.romanize("कॅ" + "॑") is None   # a Vedic stress mark


@pytest.mark.parametrize("word", [
    "की" + "ु",                         # a second vowel sign, another one
    "अ" + "ि",                          # a vowel sign on a vowel letter
    "कि" + "्",                         # a virama after a vowel sign
    "क्" + "ं", "क्" + "ः",              # a nasal mark or a visarga after a virama
    "कँ" + "्", "कः" + "्",              # a virama after a nasal mark or a visarga
    "कः" + "ा",                         # a vowel sign after a visarga
    "त" + "\u093c",                     # a nukta on a letter that never takes one
])
def test_a_sign_where_no_word_can_have_it_is_refused_and_the_text_kept(word):
    assert rules.romanize(word) is None
    assert to_roman(f"कल {word} देखो") == convert.Romanized(f"कल {word} देखो", 0, 0,
                                                            REASON_UNKNOWN)


@pytest.mark.parametrize("typed, usual", [
    ("\u0905\u093e", "आ"), ("\u0930\u094d\u0907", "ई"), ("\u0909\u0941", "ऊ"),
    ("\u090f\u0947", "ऐ"), ("\u0905\u0949", "ऑ"), ("\u0906\u0945", "ऑ"),
    ("\u0905\u094b", "ओ"), ("\u0906\u0947", "ओ"), ("\u0905\u094c", "औ"), ("\u0906\u0948", "औ"),
    ("क\u093e\u0945", "कॉ"), ("क\u093e\u0947", "को"), ("क\u093e\u0948", "कौ"),
    ("क\u0945\u093e", "कॉ"), ("क\u0947\u093e", "को"), ("क\u0948\u093e", "कौ"),
    ("\u0905\u093e\u0947", "ओ"), ("\u0905\u0947\u093e", "ओ"),           # as three signs
    # The nasal mark, alone and next to a vowel that is typed as two signs itself.
    ("क\u0945\u0902", "कँ"), ("क\u0945\u0901", "कँ"), ("मु\u0945\u0902", "मुँ"),
    ("क\u093e\u0945\u0902", "काँ"), ("क\u0945\u093e\u0902", "काँ"), ("क\u093e\u0902\u0945", "काँ"),
    ("\u0906\u0945\u0902", "आँ"), ("\u0905\u093e\u0945\u0902", "आँ"), ("\u090f\u0945\u0902", "एँ"),
    # Marks in the wrong place: a nasal mark before the vowel sign, a nukta after it.
    ("म\u0902\u0947", "में"), ("क\u0902\u093e\u0947", "कों"), ("क\u093e\u0902\u0947", "कों"),
    ("य\u0901\u0942", "यूँ"), ("च\u0902\u094c", "चौं"),
    ("ड\u093e\u093c", "ड़ा"), ("ज\u093e\u0947\u093c", "ज़ो"), ("ढ\u0947\u0902\u093c", "ढ़ें"),
    ("क\u093e\u200d\u0945", "कॉ"), ("\u0905\u200c\u093e", "आ"),         # a joiner between them
])
def test_a_sign_typed_as_two_is_read_as_the_one_it_stands_for(typed, usual):
    """By the rules and by the lookup key of the word lists alike."""
    for after in ("", "स"):
        spelled = rules.romanize(usual + after)
        assert spelled and rules.romanize(typed + after) == spelled
        assert convert.fold(typed + after) == convert.fold(usual + after)


@pytest.mark.parametrize("typed, spelled", [
    # After ा, ॅ and ं are the ँ of हाँ, but the ॉ of लॉन्च where the English list has that word.
    ("ह\u093e\u0945\u0902", "haan"), ("ड\u093e\u0945\u0902ट", "daant"),
    ("ड\u093e\u0945\u0902स", "dance"), ("ल\u093e\u0945\u0902च", "launch"),
    ("स\u093e\u0945\u0902ग", "song"), ("क\u093e\u0945\u0902टैक्ट", "contact"),
    # ॉ and ं are also typed for ाँ.
    ("ह\u0949\u0902", "haan"), ("यह\u0949\u0902", "yahan"), ("ग\u0949\u0902व", "gaon"),
    ("ह\u0949\u0901", "haan"), ("ल\u0949\u0902च", "launch"), ("ब\u0949\u0902ड", "bond"),
])
def test_a_nasal_mark_after_an_o_goes_by_the_word_lists(typed, spelled):
    assert roman(typed) == spelled


# ---- the lookup key ---------------------------------------------------------------------------

def test_fold_merges_only_spellings_of_one_word():
    fold = convert.fold
    assert fold("ज़रूर") == fold("जरूर") and fold("फ़ोन") == fold("फोन")
    assert fold("हाँ") == fold("हां") and fold("हिन्दी") == fold("हिंदी") == "हिंदी"
    assert fold("मीटिंग‌") == fold("मीटिंग")
    assert fold("ज़रूर") == fold(unicodedata.normalize("NFD", "ज़रूर"))
    assert fold("बड़ी") != fold("बडी")             # ड़ is a letter of its own, not an optional dot
    assert fold("न्यू") == "न्यू" and fold("तुम्हें") == "तुम्हें"   # real clusters stay


# ---- whole lines ------------------------------------------------------------------------------

@pytest.mark.parametrize("deva, spelled", [
    ("कल मिलते हैं", "kal milte hain"),
    ("क्या हाल है", "kya haal hai"),
    ("जल्दी घर आ जाओ", "jaldi ghar aa jao"),
    ("मैं ऑफिस से निकल गया हूँ", "main office se nikal gaya hoon"),
    ("कल की मीटिंग कैंसिल हो गई", "kal ki meeting cancel ho gayi"),
])
def test_a_hinglish_line_reads_the_way_people_type_it(deva, spelled):
    assert roman(deva) == spelled


def test_english_words_written_in_devanagari_come_back_in_english():
    result = to_roman("कल की मीटिंग कैंसिल हो गई")
    assert result.words == 6 and result.english == 2
    assert roman("मीटिंग्स बहुत हैं, फाइलें भेज दो") == "meetings bahut hain, files bhej do"
    assert roman("मिटिंग कब है") == "meeting kab hai"            # a short vowel for the long one
    assert roman("मीटींग कब है") == "meeting kab hai"            # a variant only the table builds
    assert roman("मंडे को मिलते हैं") == "Monday ko milte hain"   # written in its own case
    assert roman("दिसंबर में ओटीपी आया") == "December mein OTP aaya"
    assert roman("क्\u200dषमा करो") == roman("क्\u200cषमा करो") == "kshama karo"   # joiners


@pytest.mark.parametrize("heard", ["हलो", "हालो"])
def test_the_hello_the_speech_model_writes_comes_back_in_english(heard):
    """Said on its own, the word came out this way in 11 of 40 public recordings."""
    assert roman(f"{heard}, मैं घर पर हूँ") == "hello, main ghar par hoon"


def test_the_everyday_words_the_reviews_found_missing_come_back_in_english():
    line = ("एक्सपीरियंस, डिफरेंस, लाइसेंस, रिस्पॉन्स, परफॉर्मेंस, अटेंडेंस, डिस्टेंस, फ्रॉम, "
            "क्वार्टर, विल")
    assert roman(line) == ("experience, difference, licence, response, performance, attendance, "
                           "distance, from, quarter, will")
    assert roman("पैन कार्ड") == "pan card"          # not "pain card"
    assert roman("कॉमन सेंस") == "common sense"


@pytest.mark.parametrize("deva, spelled", [
    ("वेट", "wait"), ("वीक", "week"), ("पेन", "pen"), ("हाई", "high"),
])
def test_a_spelling_of_two_english_words_comes_back_as_the_commoner_one(deva, spelled):
    """वेट is wait or weight, वीक week or weak, पेन pen or pain, हाई high or hi: the list picks
    one, and this pins the pick, so a later edit changes it on purpose."""
    assert roman(deva) == spelled


def test_a_plural_is_built_only_for_a_noun_and_from_the_way_the_word_ends():
    """A + in english.py marks a noun people count. Its plurals are built from its spellings: an
    s, or es where the English plural adds a syllable (class, box), or the Hindi endings ें and ों.
    An acronym marked + takes an s."""
    assert roman("टीम्स, जिम्स, गेम्स और केक्स") == "teams, gyms, games aur cakes"
    assert roman("क्लासेस और बॉक्सेज़") == "classes aur boxes"
    assert roman("मीटिंग्स बहुत हैं, फाइलों में देखो") == "meetings bahut hain, files mein dekho"
    assert roman("ओटीपीज़ और पीडीएफ्स") == "OTPs aur PDFs"
    assert roman("टीन्स और गेन्स") == "teens aur gains"
    _, table, _ = convert._tables()
    for form in ("सेम्स", "सेमेस",          # same is no noun: no plural
                 "केकेस", "केकेज़"):          # cake takes an s, not es
        assert convert.fold(form) not in table, form


def test_a_built_spelling_that_another_word_has_or_two_words_build_is_left_out():
    """Over the whole table: a spelling built from a listed one (a variant or a plural) never
    takes the place of another word's listed spelling or of a Hindi word, and one that two words
    would both build is not in the table at all, so no lookup depends on the order of the lines."""
    fold = convert.fold
    hindi, table, never = convert._tables()
    listed, built = {}, {}
    for word, countable, spellings in english._lines():
        for spelling in spellings:
            listed.setdefault(fold(spelling), word)
            forms = [(form, word) for form in english._variants(spelling)[1:]]
            if countable:
                plural = english._plural(word)
                forms += [(form, plural) for form in english._plurals(spelling, word)]
            for form, meaning in forms:
                built.setdefault(fold(form), set()).add(meaning)
    assert len(built) > 2000
    assert not table.keys() & (hindi.keys() | never)
    for key, meanings in built.items():
        if key in listed:
            assert table.get(key) in (listed[key], None), key
        elif len(meanings) > 1 or key in hindi or key in never:
            assert key not in table, (key, meanings)
        else:
            assert table[key] in meanings, key


def test_the_collision_rules_hold_on_made_up_lines(monkeypatch):
    """No spelling on today's lists collides, so the whole-table test above never reaches the
    three rules. Made-up lines reach each one: a spelling two words build, a built spelling
    another word lists, and a built spelling that is a Hindi word."""
    fold = convert.fold
    monkeypatch.setattr(english, "ACRONYMS", ())
    monkeypatch.setattr(english, "_lines", lambda: [
        ("alpha", True, ["टेबल"]), ("beta", True, ["टेबल"]),           # both build टेबल्स
        ("gamma", True, ["कुर्सी"]), ("deltas", False, ["कुर्सीज़"]),   # built against listed
        ("epsilon", True, ["घंट"]),                                     # builds घंटों, Hindi
    ])
    table = english.english_table(fold)
    assert fold("टेबल्स") not in table
    assert table[fold("कुर्सीज़")] == "deltas"
    assert fold("घंटों") not in table and fold("घंटें") in table


# A plural form a written rule keeps out of the table, with that rule: another line lists the
# form, two lines build it, or it is a Hindi word of words.py. None today; a new one is listed
# here on purpose, never left to happen.
BLOCKED_PLURALS: dict[str, str] = {}


def test_every_noun_and_acronym_marked_plus_gets_its_plural():
    """A + marks a noun people count, and each of its spellings builds a plural, however short:
    डेमोज़ is demos, डेज़ days, रिप्लाईज़ replies."""
    assert roman("डेमोज़ दिखाओ, दो डेज़ में, ऑटोज़ और सिटीज़ की मूवीज़") == \
        "demos dikhao, do days mein, autos aur cities ki movies"
    fold = convert.fold
    hindi = set(words.hindi_table(fold)) | {fold(w) for w in words.NEVER_ENGLISH}
    table = english.english_table(fold)
    marked, found = 0, {}
    for word, countable, spellings in english._lines() + english._acronym_lines(fold, hindi):
        if countable:
            marked += 1
            plural = english._plural(word)
            for spelling in spellings:
                forms = english._plurals(spelling, word)
                assert forms, (word, spelling)          # every spelling builds a plural
                found.update({form: word for form in forms if table.get(fold(form)) != plural})
    assert marked > 600
    assert found.keys() == BLOCKED_PLURALS.keys()     # each one is in the table, or blocked


def test_an_acronym_that_ends_in_the_letter_a_takes_only_the_z_plural():
    """The letter A is ए, and ए with स is एस, the letter S: सीए with स is सीएस, which is how CS
    is said. So the plural of an acronym that ends in A is built with ज़ only."""
    assert roman("मेरी बहन सीएस है, भाई सीए है और दोनों सीएज़ से मिले") == \
        "meri behen CS hai, bhai CA hai aur donon CAs se mile"
    table = english.english_table(convert.fold)
    ends_in_a = [entry for entry in english.ACRONYMS if entry.endswith("A+")]
    assert ends_in_a
    for entry in ends_in_a:
        spelling, word = english.acronym_spelling(entry), entry.removesuffix("+")
        assert english._plurals(spelling, word) == [spelling + "ज़"]
        assert table[convert.fold(spelling + "ज़")] == word + "s"
        assert table.get(convert.fold(spelling + "स")) != word + "s", word


def test_a_name_that_is_also_an_everyday_word_is_written_as_its_decision_says():
    """Which sense people dictate decides (english.py, CONTRIBUTING.md): a name whose everyday
    sense is often dictated comes back as the everyday word, in lower case, mid-sentence and
    with a capital at a sentence start like any word; a name whose name sense is what Hinglish
    dictation means keeps its own spelling everywhere. The names are in english.py, not here."""
    fold = convert.fold
    table = english.english_table(fold)
    lines = {word: spellings for word, _, spellings in english._lines()}
    assert english.EVERYDAY_SENSE and english.NAME_SENSE
    for word in (*english.EVERYDAY_SENSE, *english.NAME_SENSE):
        assert word in lines, word                    # the line has the case of its decision
        assert {table[fold(spelling)] for spelling in lines[word]} == {word}
        spelling = lines[word][0]
        assert roman(f"यह {spelling} है") == f"yeh {word} hai"
        start = word[0].upper() + word[1:] if word in english.EVERYDAY_SENSE else word
        assert roman(f"{spelling} देखो", capitalize=True) == f"{start} dekho"
    assert all(word.islower() for word in english.EVERYDAY_SENSE)
    assert not any(word.islower() for word in english.NAME_SENSE)
    # The plural of window is the everyday word: no line lists it with a capital.
    plural = english._plural("window")
    built = {table[fold(form)] for spelling in lines["window"]
             for form in english._plurals(spelling, "window")}
    assert plural.islower() and built == {plural}


def test_an_acronym_whose_letters_spell_a_hindi_word_is_never_built(monkeypatch):
    assert roman("कुकर की सीटी बजी") == "kukar ki seeti baji"     # a whistle, not CT
    monkeypatch.setattr(english, "ACRONYMS", (*english.ACRONYMS, "CT+"))
    fold = convert.fold
    hindi = set(words.hindi_table(fold)) | {fold(w) for w in words.NEVER_ENGLISH}
    built = [word for word, _, _ in english._acronym_lines(fold, hindi)]
    assert "OTP" in built and "CT" not in built
    table = english.english_table(fold)
    assert fold("सीटी") not in table and fold("सीटीज़") not in table   # nor its plural


def test_a_word_that_is_hindi_as_well_as_english_stays_hindi():
    assert roman("बस करो") == "bas karo"
    assert roman("सर, एक मिनट") == "sar, ek minute"
    assert roman("जिंस का भाव") == "jins ka bhaav"          # goods, not the plural of gym
    # A look-alike that HINDI lists is spelled from there, not by rule (aai).
    assert roman("वो आई थी") == "wo aayi thi" and rules.romanize("आई") == "aai"
    _, english_table, never = convert._tables()
    assert never and not never & english_table.keys()
    assert {convert.fold(w) for w in words.NEVER_ENGLISH} == never


def test_no_hindi_word_of_the_test_lists_comes_back_as_english():
    """Every Hindi word in dev.tsv plus everyday words: spelled as Hindi, never looked up as
    an English word that sounds the same."""
    listed = [line.strip() for line in
              (FIXTURES / "hindi_words.txt").read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.startswith("#")]
    assert len(listed) > 1000
    english_hits = [w for w in listed if convert._convert(w)[1]]
    assert english_hits == []


# ---- only the script changes ------------------------------------------------------------------

MIXED = ("Meera, मेरा email meera.iyer@example.com है, site "
         "https://kavyalabs.example.com/a?b=1&c=२ पर देखो।\n@kavya_labs को tag करो: "
         "`git push origin main` चलाओ। ₹500 दो, 12:30 बजे, ५ लोग, 10% off! «ठीक है» (अच्छा) - हाँ...")


SIGNS = str.maketrans("०१२३४५६७८९॥॰", "0123456789।.")   # the signs with a Roman form


def test_everything_but_devanagari_letters_is_copied_byte_for_byte():
    out = roman(MIXED)
    for kept in ("Meera,", "meera.iyer@example.com", "https://kavyalabs.example.com/a?b=1&c=२",
                 "@kavya_labs", "`git push origin main`", "₹500", "12:30", "5 log", "10% off!",
                 "।\n", "«", "»", "(", ")", " - ", "..."):
        assert kept in out
    assert re.findall(r"\s+", out) == re.findall(r"\s+", MIXED)
    assert len(out.split()) == len(MIXED.split())
    for before, after in zip(MIXED.split(), out.split()):
        if "://" in before:
            assert after == before                      # an address: as it came, digits and all
        elif not is_deva(before):
            assert after == before.translate(SIGNS)     # no Devanagari letter: only the signs
        else:                                           # only its Devanagari letters changed
            assert [c for c in before.translate(SIGNS) if not rules.is_devanagari_letter(c)] \
                == [c for c in after if not (c.isascii() and c.isalpha())]
    assert not is_deva(out)


def test_an_address_handle_or_code_token_is_copied_even_with_devanagari_in_it():
    for token in ("@मीरा", "मीरा@example.com", "https://example.com/हिंदी", "www.हिंदी.com",
                  "kavya.in/हिंदी", "`मीटिंग`", "http://localhost/हिंदी", "हिंदी.com",
                  "मेरी.साइट.com", "www.example.com/५"):
        assert roman(f"यह {token} देखो") == f"yeh {token} dekho"


def test_everything_between_backticks_and_in_a_fenced_block_is_copied_as_it_is():
    assert roman("यह `कल मिलते हैं` देखो") == "yeh `कल मिलते हैं` dekho"   # three words
    assert roman("यह ``कल ` मिलते`` देखो") == "yeh ``कल ` मिलते`` dekho"   # a backtick inside
    assert roman("यह `कल `` आज मिलते` देखो") == "yeh `कल `` आज मिलते` dekho"   # same width only
    assert roman("यह `मीटिंग देखो") == "yeh `मीटिंग dekho"   # a lone backtick: its own token
    assert roman("`कल\nआज मिलते` हैं") == "`कल\naaj मिलते` hain"   # never across a line break
    fenced = "कोड देखो:\n```\nकल मिलते हैं\n```\nठीक है"
    assert roman(fenced, capitalize=True) == "Code dekho:\n```\nकल मिलते हैं\n```\nTheek hai"
    assert roman("देखो:\n```\nकल मिलते हैं") == "dekho:\n```\nकल मिलते हैं"   # never closed
    crlf = "देखो:\r\n```text\r\nकल मिलते हैं\r\n```\r\nठीक"           # an info string, CRLF
    assert roman(crlf) == "dekho:\r\n```text\r\nकल मिलते हैं\r\n```\r\ntheek"
    # A line that starts with an inline span of three backticks opens no fence.
    assert roman("```कोड``` देखो\nकल मिलते हैं", capitalize=True) == \
        "```कोड``` dekho\nKal milte hain"


def test_devanagari_digits_and_signs_take_their_roman_form():
    assert roman("५ लोग, १२:३० बजे") == "5 log, 12:30 baje"
    assert roman("डॉ॰ मीरा") == "Dr. meera"                     # the abbreviation sign
    assert roman("ठीक है॥", capitalize=True) == "Theek hai।"     # normalize then writes "."
    assert to_roman("१२३ ॥") == convert.Romanized("123 ।", 0, 0, "")


def test_the_word_count_stays_the_same_on_every_test_line():
    for path in sorted(FIXTURES.glob("*.tsv")):
        for _, text, _ in ev.read_set(path):
            out = roman(text, capitalize=True)
            assert len(out.split()) == len(text.split())
            assert len(convert._words(out)) == len(convert._words(text))
            assert re.findall(r"\s+", out) == re.findall(r"\s+", text)
            assert not is_deva(out)


def test_text_without_devanagari_is_returned_as_it_came():
    for text in ("", "   ", "Please send the report by 5.", "😀 ok", "ok. next"):
        assert to_roman(text, capitalize=True) == convert.Romanized(text, 0, 0, "")


# ---- failing closed ---------------------------------------------------------------------------

def test_a_word_it_cannot_spell_leaves_the_whole_text_as_it_came():
    text = "कल ॻप खोलो, फिर मिलते हैं।"
    result = to_roman(text, capitalize=True)
    assert result == convert.Romanized(text, 0, 0, REASON_UNKNOWN)


def test_a_conversion_the_guard_rejects_leaves_the_whole_text_as_it_came(monkeypatch):
    text = "कल मिलते हैं"
    for bad in ("two words", "kal2", "kal.", "", "x" * 50, "कल"):
        monkeypatch.setattr(convert, "_convert", lambda segment, bad=bad: (bad, False))
        assert to_roman(text) == convert.Romanized(text, 0, 0, REASON_GUARD), bad


def test_a_bug_inside_the_step_never_costs_the_dictation_its_text(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(convert, "_pieces", broken)
    assert to_roman("कल मिलते हैं") == convert.Romanized("कल मिलते हैं", 0, 0, REASON_ERROR)


def test_a_bug_reading_the_dictionarys_words_never_costs_the_dictation_its_text(monkeypatch):
    def broken(words):
        raise RuntimeError("bug")

    monkeypatch.setattr(convert, "_kept_index", broken)
    assert to_roman("कल मिलते हैं", kept=["मीरा"]) == \
        convert.Romanized("कल मिलते हैं", 0, 0, REASON_ERROR)


GUARDED = "कल `ok` ५ मिलते हैं।"


def _guarded_pieces():
    pieces, _, _ = convert._pieces(GUARDED, {})
    return [list(piece) for piece in pieces]


def test_the_guard_passes_the_pieces_the_step_makes():
    pieces = _guarded_pieces()
    assert {kind for _, _, kind in pieces} == {convert.KEEP, convert.SIGN, convert.WORD}
    assert convert._guard(GUARDED, pieces)


@pytest.mark.parametrize("change", [
    lambda p: p[:-1],                                   # a piece dropped
    lambda p: p + p[-1:],                               # a piece repeated
    lambda p: [p[1], p[0], *p[2:]],                     # two pieces swapped
    lambda p: [*p[:2], ["`", "'", convert.KEEP], *p[3:]],   # a kept piece altered
    lambda p: [*p[:6], ["५", "6", convert.SIGN], *p[7:]],   # a sign given the wrong form
    lambda p: [*p[:5], [" ", "  ", convert.SIGN], *p[6:]],  # a space doubled
    lambda p: [["कल", "kál", convert.WORD], *p[1:]],        # an accented letter
    lambda p: [["कल", "kal.", convert.WORD], *p[1:]],       # punctuation added
    lambda p: [["कल", "kal2", convert.WORD], *p[1:]],       # a digit added
    lambda p: [["कल", "", convert.WORD], *p[1:]],           # the word lost
    lambda p: [["कल", "k" * 9, convert.WORD], *p[1:]],      # grown past the limit
    lambda p: [["कल", "कल", convert.WORD], *p[1:]],         # still Devanagari
    lambda p: [["कल", "kal", "other"], *p[1:]],             # a kind the guard does not know
    lambda p: [["कल ", "kal ", convert.WORD], *p[2:]],      # a space inside a converted piece
    lambda p: [*p[:6], ["५", "ek", convert.WORD], *p[7:]],  # a digit written as a word
    lambda p: [*p[:-2], ["हैं।", "hain", convert.WORD]],     # a word that swallows the danda
])
def test_the_guard_refuses_any_change_but_the_script_of_a_word(change):
    assert not convert._guard(GUARDED, change(_guarded_pieces()))


def test_the_step_never_logs_or_prints_the_text(caplog, capsys, monkeypatch):
    caplog.set_level(logging.DEBUG)
    lines = [MIXED, "कल ॐ मिलते", "कल ॻप खोलो", "मेरा नाम मीरा है"]
    for line in lines:
        to_roman(line, capitalize=True)
        to_roman(line, kept=["मीरा"])
    monkeypatch.setattr(convert, "_pieces", lambda *a: 1 / 0)
    to_roman("कल मिलते हैं")
    assert caplog.records == []
    assert capsys.readouterr() == ("", "")
    for path in SRC.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "import logging" not in source and "print(" not in source, path.name


# ---- the Dictionary's own Devanagari words ----------------------------------------------------

def test_a_kept_dictionary_word_stays_exactly_as_listed():
    kept = ["मीरा", "भेज दो", "Kavya Labs", "ज़रूर", "ई-मेल", "डॉ.मीरा"]
    # Indexed by the first word's lookup key, with the entry's own separators; Latin entries
    # need no keeping.
    assert convert.kept_phrases(kept) == {
        "मीरा": ((("मीरा",), ()),),
        "भेज": ((("भेज", "दो"), ("",)),),
        "जरूर": ((("जरूर",), ()),),
        "ई": ((("ई", "मेल"), ("-",)),),
        "डॉ": ((("डॉ", "मीरा"), (".",)),),
    }
    result = to_roman("मेरा नाम मीरा है, भेज दो", kept=kept)
    assert result.text == "mera naam मीरा hai, भेज दो" and result.words == 3
    assert roman("जरूर आना", kept=kept) == "जरूर aana"            # the same word without its nukta
    assert roman("भेज  दो", kept=kept) == "भेज  दो"               # spaces between: still the phrase
    assert roman("भेज\nदो", kept=kept) == "bhej\ndo"              # a line break between: not
    assert roman("मीराजी", kept=kept) == "meeraji"                # a whole word only
    assert roman("ई-मेल करो", kept=kept) == "ई-मेल karo"          # its own hyphen
    assert roman("ई मेल", kept=kept) == "ee mel"                  # a space for the hyphen: not
    assert roman("कल डॉ.मीरा", kept=kept) == "kal डॉ.मीरा"        # its own dot
    assert roman("कल डॉ. मीरा", kept=kept) == "kal डॉ. मीरा"      # a space after it too
    assert roman("कल डॉ मीरा", kept=kept) == "kal Dr मीरा"        # no dot: not the entry
    assert roman("ड\u093e\u0945.मीरा", kept=kept) == "ड\u093e\u0945.मीरा"   # डॉ in two signs
    for typed in ("ह\u093e\u0945\u0902", "ल\u093e\u0945\u0902च", "प\u093e\u0945\u0902च"):
        assert roman(typed, kept=["हाँ", "लॉन्च", "पाँच"]) == typed     # typed with ॅ and ं


def test_the_dictionarys_words_are_read_once_and_a_thousand_of_them_cost_little():
    """The lookup form of the kept words is built once for each version of the Dictionary (the
    words themselves are the cache key), and each word of a dictation only tries the entries
    that start with it."""
    letters = "कखगचजटडतदनपबमयरलवसह"
    made_up = [a + "ा" + b + "ी" + c for a in letters for b in letters for c in "कनर"][:1000]
    kept = tuple(made_up[:800]) + tuple(f"{a} {b}" for a, b in zip(made_up[800::2],
                                                                     made_up[801::2]))
    assert len(kept) == 900 and len(set(kept)) == 900
    lines = [text for path in sorted(FIXTURES.glob("*.tsv")) for _, text, _ in ev.read_set(path)]
    long_text = " ".join(lines[:40]) + " " + made_up[5] + " " + made_up[800] + " " + made_up[801]
    plain = to_roman(long_text)

    def median_ms(**kw):
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            to_roman(long_text, capitalize=True, **kw)
            times.append((time.perf_counter() - t0) * 1000)
        return statistics.median(times)

    convert._kept_index.cache_clear()
    result = to_roman(long_text, kept=kept, capitalize=True)
    assert result.reason == "" and result.words == plain.words - 3
    assert made_up[5] in result.text and f"{made_up[800]} {made_up[801]}" in result.text
    kept_ms = median_ms(kept=kept)
    assert convert._kept_index.cache_info().misses == 1      # built once, then reused
    bare_ms = median_ms()
    # Each word tries only the entries that start with it: 900 entries cost a fraction of the
    # text's own time (trying every entry at every word took about 12 times as long).
    assert kept_ms < 3 * bare_ms + 1, (kept_ms, bare_ms)


# ---- capitals ---------------------------------------------------------------------------------

def test_with_capitalize_a_converted_word_that_starts_a_sentence_gets_a_capital():
    assert roman("कल मिलते हैं। फिर बात करेंगे? हाँ! ठीक", capitalize=True) == \
        "Kal milte hain। Phir baat karenge? Haan! Theek"
    assert roman('मैंने कहा "ठीक है"\n(अच्छा) देखो', capitalize=True) == \
        'Maine kaha "theek hai"\n(Accha) dekho'
    assert roman("ok तो कल", capitalize=True) == "ok toh kal"   # a Latin word is never touched
    assert roman("कल मिलते हैं। फिर", capitalize=False) == "kal milte hain। phir"
    assert roman("डॉ. मीरा से मिलो। ठीक", capitalize=True) == "Dr. meera se milo। Theek"
    # The sentence goes on after an abbreviation, but a name follows a title.
    for dot in ".॰":
        assert roman(f"कुल 500 रु{dot} हुए। ठीक", capitalize=True) == "Kul 500 ru. hue। Theek"
        assert roman(f"कुल 500रु{dot} हुए। ठीक", capitalize=True) == "Kul 500ru. hue। Theek"
        assert roman(f"पं{dot} मीरा से मिलो", capitalize=True) == "Pan. Meera se milo"


def test_a_word_written_with_capitals_of_its_own_keeps_them_at_a_sentence_start(monkeypatch):
    """Like the Basic clean-up, only a word written all in lower case gets a capital: an acronym,
    a month or a name the English list writes in its own case stays exactly as listed."""
    _, english_table, _ = convert._tables()
    own = {key: word for key, word in english_table.items() if not word.islower()}
    assert len(own) > 100
    for key, word in own.items():
        assert roman(key, capitalize=True) == word, word
    monkeypatch.setattr(convert, "_convert", lambda segment: ("eKavya", True))   # made up
    assert roman("कल", capitalize=True) == "eKavya"


# ---- the word tables --------------------------------------------------------------------------

def _table_lines(table):
    """[spelling, *forms] per line, without the + that marks an English noun with a plural."""
    return [[spelled.removesuffix("+"), *forms] for spelled, *forms in
            (line.split() for line in table.strip().splitlines()
             if line.strip() and not line.startswith("#"))]


def test_every_table_line_is_one_plain_spelling_and_its_devanagari_forms():
    assert all(line.split()[0].count("+") <= 1 for line in english.ENGLISH.strip().splitlines()
               if line.strip() and not line.startswith("#"))
    assert "+" not in words.HINDI
    for table in (words.HINDI, english.ENGLISH):
        for spelled, *forms in _table_lines(table):
            assert spelled.isascii() and spelled.isalpha(), spelled
            assert forms, spelled
            for form in forms:
                assert all(rules.is_devanagari_letter(c) for c in form), (spelled, form)
                assert form == unicodedata.normalize("NFC", form), form


def test_no_devanagari_form_is_listed_twice_with_two_different_spellings():
    for table in (words.HINDI, english.ENGLISH):
        seen = {}
        for spelled, *forms in _table_lines(table):
            for form in forms:
                key = convert.fold(form)
                assert seen.setdefault(key, spelled) == spelled, (form, seen[key], spelled)


def test_the_hindi_and_english_tables_never_share_a_key():
    hindi_table, english_table, _ = convert._tables()
    assert len(hindi_table) > 300 and len(english_table) > 3500
    assert not hindi_table.keys() & english_table.keys()
    assert all(v.isascii() and v.isalpha() for v in [*hindi_table.values(),
                                                     *english_table.values()])


def test_acronyms_are_spelled_from_their_letter_names():
    assert english.acronym_spelling("OTP") == english.acronym_spelling("OTP+") == "ओटीपी"
    assert roman("यूपीआई से पेमेंट करो") == "UPI se payment karo"
    for acronym in english.ACRONYMS:
        letters = acronym.removesuffix("+")
        assert letters.isascii() and letters.isalpha() and letters.isupper(), acronym
        assert len(letters) >= 2, acronym


# A consonant skeleton of the Devanagari spelling (by rule) against one of the English word:
# a typo in a table line (a Hindi word listed as an unrelated English word) shows up as a large
# difference. These differ for a good reason: a silent letter, a sound English spells its own way,
# a short form. A name written with capitals inside it is a product's own spelling, often part
# letter names, and is left to the reader of the list.
_SOUNDS_APART = {
    "exam", "exams", "geyser", "wishes", "February", "awesome", "exactly", "withdraw",
    "choice", "news", "shows", "Delhi", "Chandigarh", "Gurgaon", "research", "browser",
    "xerox", "puncture", "drawer", "slowly", "Mr", "Mrs",
}


def _skeleton(text, pairs):
    for a, b in pairs:
        text = text.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[aeiouy]", "", text))


def _deva_skeleton(form):
    pairs = [("chh", "c"), ("ch", "c"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "d"),
             ("ph", "f"), ("bh", "b"), ("jh", "j"), ("sh", "s"), ("w", "v"), ("z", "j"),
             ("q", "k"), ("x", "ks")]
    return _skeleton((rules.romanize(form) or "").lower(), pairs)


def _english_skeleton(word):
    text = word.lower()
    for a, b in [("tch", "c"), ("dge", "j"), ("tion", "sn"), ("sion", "sn"), ("ph", "f"),
                 ("ck", "k"), ("ch", "c"), ("sh", "s"), ("th", "t"), ("qu", "kv"), ("wh", "v"),
                 ("gh", ""), ("x", "ks"), ("q", "k"), ("w", "v"), ("z", "j")]:
        text = text.replace(a, b)
    text = re.sub(r"c(?=[eiy])", "s", text)
    text = re.sub(r"g(?=[eiy])", "j", text).replace("c", "k")
    text = re.sub(r"(?<=[aeiou])s(?=[aeiou])", "j", text)
    return _skeleton(text, [])


def _distance(a, b):
    row = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        previous, row[0] = row[0], i
        for j in range(1, len(b) + 1):
            current = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, previous + (a[i - 1] != b[j - 1]))
            previous = current
    return row[-1]


def test_every_english_line_sounds_like_its_devanagari_spelling():
    apart = set()
    for word, *forms in _table_lines(english.ENGLISH):
        if word[1:] != word[1:].lower():
            continue                                  # its own capitals inside (see above)
        for form in forms:
            a, b = _deva_skeleton(form), _english_skeleton(word)
            if _distance(a, b) > max(1, len(b) // 3):
                apart.add(word)
    assert apart == _SOUNDS_APART


# ---- accuracy on the made-up sets -------------------------------------------------------------

@pytest.mark.parametrize("name, deva_misses, loan_misses", [
    # Written first; the tables were built while reading it. Its four misses are the look-alikes
    # left Hindi on purpose (सर, लेट, and बस twice), each counted as a Devanagari word and as an
    # English word that did not come back.
    ("dev.tsv", 4, 4),
    # Written separately, by someone who never saw the tables. Its first run was blind (99.5%
    # and 93.4%); the five words it found missing are in the list now, so it is no longer blind.
    ("heldout.tsv", 0, 0),
])
def test_accuracy_on_the_made_up_sets_keeps_todays_miss_counts(name, deva_misses, loan_misses):
    rows = ev.read_set(FIXTURES / name)
    assert len(rows) >= 100
    stats = ev.evaluate(rows, [])
    assert stats["misaligned"] == 0 and not stats["reasons"]
    assert stats["deva"] - stats["deva_ok"] <= deva_misses
    assert stats["loan"] - stats["loan_ok"] <= loan_misses


def test_the_sets_hold_at_least_150_lines_and_100_english_words_to_bring_back():
    rows = [r for path in sorted(FIXTURES.glob("*.tsv")) for r in ev.read_set(path)]
    assert len(rows) >= 150
    assert len({rid for rid, _, _ in rows}) == len(rows)
    loans = sum(ref.count("{") for _, _, ref in rows)
    assert loans >= 100


# ---- speed ------------------------------------------------------------------------------------

def test_a_dictation_converts_in_milliseconds_on_cpu():
    """The tables are built once, on the first Roman dictation; after that a line is a few dozen
    dictionary lookups. Generous bounds, so a slow CI runner does not flake."""
    convert._tables.cache_clear()
    t0 = time.perf_counter()
    to_roman("पहला शब्द")
    first_ms = (time.perf_counter() - t0) * 1000
    lines = [text for path in sorted(FIXTURES.glob("*.tsv")) for _, text, _ in ev.read_set(path)]

    def fastest_ms(text):
        """Of three runs, so a machine that stops for a moment does not count as slow."""
        runs = []
        for _ in range(3):
            t0 = time.perf_counter()
            to_roman(text, capitalize=True)
            runs.append((time.perf_counter() - t0) * 1000)
        return min(runs)

    times = [fastest_ms(text) for text in lines]
    long_text = " ".join(lines[:40])          # about 500 words, one long dictation
    assert to_roman(long_text, capitalize=True).reason == ""
    assert first_ms < 1000
    assert statistics.median(times) < 2 and max(times) < 50
    assert fastest_ms(long_text) < 100


# ---- odd spellings ------------------------------------------------------------------------------

@pytest.mark.parametrize("typed, spelled", [
    # ॉ or ऑ with a nasal mark is typed for ाँ or आँ, unless an English word has the sound.
    ("पॉंच बजे आना", "Paanch baje aana"),
    ("ऑंख में दर्द है", "Aankh mein dard hai"),
    ("छुट्टियॉं कब हैं?", "Chhuttiyan kab hain?"),
    ("दायॉं और बायॉं", "Dayan aur bayan"),
    ("बाॅंड भर दो", "Bond bhar do"), ("बॉंड भर दो", "Bond bhar do"),
    # Before any other letter ॉं is still an o: too many English words are written so.
    ("चॉंद निकला", "Chond nikla"), ("बॉंबर देखो", "Bombar dekho"),
    ("लॉंचिंग कल है", "Launching kal hai"), ("कॉंप्लेक्स है", "Complex hai"),
    # A colon for the sign in दुःख, a zero for the abbreviation sign.
    ("मुझे दु:ख है", "Mujhe dukh hai"), ("यह नि:शुल्क है", "Yeh nishulk hai"),
    ("डॉ० मीरा आई", "Dr. meera aayi"), ("कुल रु० 500 हुए", "Kul ru. 500 hue"),
    ("दस कि०मी० दूर", "Das ki.mi. door"),
    ("5:30 बजे", "5:30 baje"), ("3:1 से जीते", "3:1 se jeete"), ("१० लोग", "10 log"),
    ("५:३० बजे", "5:30 baje"), ("समय:शाम", "Samay:shaam"), ("कोड०", "Code0"),
    ("डॉ०१ है", "Dr01 hai"),
    # A sign in a place where no word has it.
    ("वह थ्\u093e\u093e", "Woh tha"), ("घर क\u0947\u0947 पास", "Ghar ke paas"),
    ("ए\u0945प खोलो", "App kholo"), ("अ\u0945प खोलो", "App kholo"), ("\u0972प खोलो", "App kholo"),
    # The English list has most words with that sound under ए.
    ("अ\u0945क्सेस दो", "Access do"), ("\u0972क्सेस दो", "Access do"), ("ऍक्सेस दो", "Access do"),
    ("\u0972डमिन कौन है", "Admin kaun hai"), ("\u0972ड्रेस भेजो", "Address bhejo"),
    # One English word, said either way.
    ("कॉन्टेंट", "Content"), ("कंटेंट", "Content"), ("काॅंटेंट", "Content"), ("कंसर्ट", "Concert"),
])
def test_an_odd_spelling_is_read_as_the_word_it_stands_for(typed, spelled):
    assert roman(typed, capitalize=True) == spelled


def test_a_stand_in_is_not_read_in_a_part_that_is_copied_as_it_is():
    line = "`दु:ख` और `डॉ०.` और meera@example.com/डॉ०"
    assert roman(line) == "`दु:ख` aur `डॉ०.` aur meera@example.com/डॉ०"
    assert roman("मुझे दु:ख है", kept=["दु:ख"]) == "mujhe दु:ख hai"
    unknown = "डॉ० ॻप"            # it fails closed: the text exactly as it came
    assert to_roman(unknown) == convert.Romanized(unknown, 0, 0, REASON_UNKNOWN)


def test_a_long_row_of_zeros_typed_for_the_abbreviation_sign_takes_no_time():
    began = time.perf_counter()
    convert.to_roman("क०" * 20000 + "5")
    convert.to_roman("क\u0970" * 20000 + "5")
    assert time.perf_counter() - began < 2


@pytest.mark.parametrize("word", ["अ\u0945क्टिव", "\u0972सिड", "\u0972क्शन", "ए\u0945निमल"])
def test_an_english_a_in_a_word_that_is_not_listed_leaves_the_text_as_it_came(word):
    """By the rules alone it would be a made-up word: "esid" for acid."""
    line = f"कल {word} लाना"
    assert to_roman(line) == convert.Romanized(line, 0, 0, REASON_UNKNOWN)


# ---- a "hello" on its own ------------------------------------------------------------------------

@pytest.mark.parametrize("heard, english", [
    ("हलो.", "hello."),
    ("हेलो, हैलो?", "hello, hello?"),
    ("हालो!", "hello!"),
    ("अलो?", "hello?"),
    ("ह\u200dलो", "hello"),            # a joiner is no part of a spelling
    ("हलो sir.", "hello sir."),        # beside words that are in English already
    ("हलो १ २ ३.", "hello 1 2 3."),    # digits take their Roman form too, as in Roman script
])
def test_a_hello_on_its_own_is_written_in_english(heard, english):
    assert to_english(heard) == english


@pytest.mark.parametrize("text", [
    "",
    "Hello.",                    # nothing in Devanagari
    "१२:३०",                     # signs, no word
    "हलो, कैसे हो?",               # a Hindi word
    "हलो सर",                     # सर is the Hindi word for a head as well
    "ओके",                       # an English word of the list, but Hindi text writes it so too
    "स्कूल",
    "दिल्ली",
    "झालो",                      # on no list
    "आलो",                       # "I came" in Marathi, one letter away from a spelling of hello
    "हलो www.हिंदी.com",          # an address stays as it is, and so does the text
])
def test_any_other_text_stays_as_it_is(text):
    assert to_english(text) == text


@pytest.mark.parametrize("kept", ["हलो", "हैलो", "हलो टीचर"])
def test_a_hello_stays_when_the_dictionary_writes_one_in_devanagari(kept):
    """In any listed spelling, also inside a phrase, and for every hello of the text: never two
    scripts."""
    assert to_english("हलो, हैलो.", kept=("सत्संग", kept)) == "हलो, हैलो."


def test_the_other_words_of_the_dictionary_do_not_keep_a_hello():
    assert to_english("हलो", kept=("सत्संग", "मीरा")) == "hello"


def test_with_capitalize_a_hello_starts_with_a_capital():
    assert to_english("हलो. हलो.", capitalize=True) == "Hello. Hello."


def test_words_said_alone_are_words_of_the_english_list():
    """So their Devanagari spellings are the list's, and a typing fault here cannot hide."""
    assert english.SAID_ALONE <= set(english.english_table(convert.fold).values())


@pytest.mark.parametrize("part", ["_segments", "_key", "to_roman"])
def test_a_bug_writing_a_hello_leaves_the_text_as_it_is(monkeypatch, part):
    def broken(*args, **kwargs):
        raise RuntimeError("made up")

    monkeypatch.setattr(convert, part, broken)
    assert to_english("हलो") == "हलो"


def test_a_broken_word_list_leaves_the_text_as_it_is(monkeypatch):
    monkeypatch.delattr(english, "SAID_ALONE")
    assert to_english("हलो") == "हलो"


def test_english_text_does_not_wait_for_the_word_lists(monkeypatch):
    """Building them takes about 20 ms, on the first text that needs them."""
    built = []
    monkeypatch.setattr(convert, "_tables", lambda: built.append(1))
    assert to_english("See you tomorrow.") == "See you tomorrow." and built == []


def test_a_hello_the_guard_rejects_stays_as_it_is(monkeypatch):
    monkeypatch.setattr(convert, "_guard", lambda text, pieces: False)
    assert to_english("हलो") == "हलो"


def test_no_made_up_line_is_taken_for_a_hello():
    lines = [deva for path in sorted(FIXTURES.glob("*.tsv")) for _, deva, _ in ev.read_set(path)]
    assert len(lines) >= 150
    assert [line for line in lines if to_english(line) != line] == []
