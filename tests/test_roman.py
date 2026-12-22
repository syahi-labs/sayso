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

from sayso.roman import (REASON_ERROR, REASON_GUARD, REASON_UNKNOWN, convert, english,
                         kept_phrases, rules, to_roman, words)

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
    assert rules.romanize("ॲप") is None          # candra a, a Marathi letter
    assert rules.romanize("कॅ" + "॑") is None   # a Vedic stress mark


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
    assert roman("व्हाट्सऐप पर भेजो") == "WhatsApp par bhejo"     # written in its own case
    assert roman("दिसंबर में ओटीपी आया") == "December mein OTP aaya"


def test_a_word_that_is_hindi_as_well_as_english_stays_hindi():
    assert roman("बस करो") == "bas karo"
    assert roman("सर, एक मिनट") == "sar, ek minute"
    _, english_table, never = convert._tables()
    assert never and not never & english_table.keys()
    assert {convert.fold(w) for w in words.NEVER_ENGLISH} == never


def test_no_hindi_word_of_the_test_lists_comes_back_as_english():
    """Every Hindi word in dev.tsv plus everyday words: spelled as Hindi, never looked up as
    an English word that sounds the same."""
    listed = [line.strip() for line in
              (FIXTURES / "hindi_words.txt").read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.startswith("#")]
    assert len(listed) > 500
    english_hits = [w for w in listed if convert._convert(w)[1]]
    assert english_hits == []


# ---- only the script changes ------------------------------------------------------------------

MIXED = ("Meera, मेरा email meera.iyer@example.com है, site "
         "https://kavyalabs.example.com/a?b=1&c=२ पर देखो।\n@kavya_labs को tag करो: "
         "`git push origin main` चलाओ। ₹500 दो, 12:30 बजे, ५ लोग, 10% off! «ठीक है» (अच्छा) - हाँ...")


def test_everything_but_devanagari_letters_is_copied_byte_for_byte():
    out = roman(MIXED)
    for kept in ("Meera,", "meera.iyer@example.com", "https://kavyalabs.example.com/a?b=1&c=२",
                 "@kavya_labs", "`git push origin main`", "₹500", "12:30", "५", "10% off!",
                 "।\n", "«", "»", "(", ")", " - ", "..."):
        assert kept in out
    assert re.findall(r"\s+", out) == re.findall(r"\s+", MIXED)
    assert len(out.split()) == len(MIXED.split())
    for before, after in zip(MIXED.split(), out.split()):
        if not is_deva(before):
            assert after == before                      # a token without Devanagari: untouched
        else:                                           # only its Devanagari letters changed
            assert [c for c in before if not rules.is_devanagari_letter(c)] == \
                   [c for c in after if not (c.isascii() and c.isalpha())]
    assert not is_deva(out)


def test_an_address_handle_or_code_token_is_copied_even_with_devanagari_in_it():
    for token in ("@मीरा", "मीरा@example.com", "https://example.com/हिंदी", "www.हिंदी.com",
                  "kavya.in/हिंदी", "`मीटिंग`"):
        assert roman(f"यह {token} देखो") == f"yeh {token} dekho"


def test_the_word_count_stays_the_same_on_every_test_line():
    for path in sorted(FIXTURES.glob("*.tsv")):
        for _, text, _ in ev.read_set(path):
            out = roman(text, capitalize=True)
            assert len(out.split()) == len(text.split())
            assert len(convert._words(out)) == len(convert._words(text))
            assert re.findall(r"\s+", out) == re.findall(r"\s+", text)
            assert not is_deva(out)


def test_text_without_devanagari_is_returned_as_it_came():
    for text in ("", "   ", "Please send the report by 5.", "१२३", "😀 ok"):
        result = to_roman(text, capitalize=True)
        assert result.text == text and result.words == 0 and result.reason == ""


# ---- failing closed ---------------------------------------------------------------------------

def test_a_word_it_cannot_spell_leaves_the_whole_text_as_it_came():
    text = "कल ॲप खोलो, फिर मिलते हैं।"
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


def test_the_step_never_logs_or_prints_the_text(caplog, capsys, monkeypatch):
    caplog.set_level(logging.DEBUG)
    lines = [MIXED, "कल ॐ मिलते", "कल ॲप खोलो", "मेरा नाम मीरा है"]
    for line in lines:
        to_roman(line, capitalize=True)
        to_roman(line, kept=kept_phrases(["मीरा"]))
    monkeypatch.setattr(convert, "_pieces", lambda *a: 1 / 0)
    to_roman("कल मिलते हैं")
    assert caplog.records == []
    assert capsys.readouterr() == ("", "")
    for path in SRC.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "import logging" not in source and "print(" not in source, path.name


# ---- the Dictionary's own Devanagari words ----------------------------------------------------

def test_a_kept_dictionary_word_stays_exactly_as_listed():
    kept = kept_phrases(["मीरा", "भेज दो", "Kavya Labs", "ज़रूर"])
    # Folded keys, and Latin entries need no keeping.
    assert kept == (("मीरा",), ("भेज", "दो"), (convert.fold("ज़रूर"),))
    result = to_roman("मेरा नाम मीरा है, भेज दो", kept=kept)
    assert result.text == "mera naam मीरा hai, भेज दो" and result.words == 3
    assert roman("जरूर आना", kept=kept) == "जरूर aana"         # the same word without its nukta
    assert roman("भेज  दो", kept=kept) == "भेज  दो"            # spaces between: still the phrase
    assert roman("भेज\nदो", kept=kept) == "bhej\ndo"           # a line break between: not
    assert roman("मीराजी", kept=kept) == "meeraji"             # a whole word only


# ---- capitals ---------------------------------------------------------------------------------

def test_with_capitalize_a_converted_word_that_starts_a_sentence_gets_a_capital():
    assert roman("कल मिलते हैं। फिर बात करेंगे? हाँ! ठीक", capitalize=True) == \
        "Kal milte hain। Phir baat karenge? Haan! Theek"
    assert roman('मैंने कहा "ठीक है"\n(अच्छा) देखो', capitalize=True) == \
        'Maine kaha "theek hai"\n(Accha) dekho'
    assert roman("ok तो कल", capitalize=True) == "ok toh kal"   # a Latin word is never touched
    assert roman("कल मिलते हैं। फिर", capitalize=False) == "kal milte hain। phir"


# ---- the word tables --------------------------------------------------------------------------

def _table_lines(table):
    return [line.split() for line in table.strip().splitlines()
            if line.strip() and not line.startswith("#")]


def test_every_table_line_is_one_plain_spelling_and_its_devanagari_forms():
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
    assert len(hindi_table) > 300 and len(english_table) > 5000
    assert not hindi_table.keys() & english_table.keys()
    assert all(v.isascii() and v.isalpha() for v in [*hindi_table.values(),
                                                     *english_table.values()])


def test_acronyms_are_spelled_from_their_letter_names():
    assert english.acronym_spelling("OTP") == "ओटीपी"
    assert roman("यूपीआई से पेमेंट करो") == "UPI se payment karo"


# A consonant skeleton of the Devanagari spelling (by rule) against one of the English word:
# a typo in a table line (a Hindi word listed as an unrelated English word) shows up as a large
# difference. These differ for a good reason: a silent letter, a sound English spells its own way.
_SOUNDS_APART = {
    "Windows", "exam", "exams", "geyser", "wishes", "February", "awesome", "exactly", "withdraw",
    "choice", "news", "shows", "Delhi", "Chandigarh", "Gurgaon", "research", "browser", "ChatGPT",
    "xerox", "puncture", "drawer", "slowly",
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
        for form in forms:
            a, b = _deva_skeleton(form), _english_skeleton(word)
            if _distance(a, b) > max(1, len(b) // 3):
                apart.add(word)
    assert apart == _SOUNDS_APART


# ---- accuracy on the made-up sets -------------------------------------------------------------

@pytest.mark.parametrize("name, deva_floor, loan_floor", [
    ("dev.tsv", 0.99, 0.90),       # written first; the tables were built while reading it
    ("heldout.tsv", 0.99, 0.90),   # written separately, by someone who never saw the tables
])
def test_accuracy_on_the_made_up_sets_stays_above_its_floor(name, deva_floor, loan_floor):
    rows = ev.read_set(FIXTURES / name)
    assert len(rows) >= 100
    stats = ev.evaluate(rows, [])
    assert stats["misaligned"] == 0 and not stats["reasons"]
    assert stats["deva_ok"] / stats["deva"] >= deva_floor
    assert stats["loan_ok"] / stats["loan"] >= loan_floor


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
    times = []
    for _ in range(3):
        for text in lines:
            t0 = time.perf_counter()
            to_roman(text, capitalize=True)
            times.append((time.perf_counter() - t0) * 1000)
    long_text = " ".join(lines[:40])          # about 500 words, one long dictation
    t0 = time.perf_counter()
    assert to_roman(long_text, capitalize=True).reason == ""
    long_ms = (time.perf_counter() - t0) * 1000
    assert first_ms < 1000
    assert statistics.median(times) < 2 and max(times) < 50
    assert long_ms < 100
