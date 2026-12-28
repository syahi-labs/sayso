import unicodedata
from pathlib import Path

import pytest

from sayso.app.home.text import DICTIONARY_SUBTITLE
from sayso.config import load_config
from sayso.names import NameCorrector
from sayso.vocabulary import (
    MODEL_READS,
    SEED_ENTRIES,
    SEED_HEADER,
    VocabEntry,
    build_prompt,
    effective_prompt,
    has_devanagari,
    load_vocabulary,
    parse_vocabulary,
    seed_vocabulary,
    that_fit,
    word_pieces,
)

BASE = "हाँ, तो आज का plan यह है: पहले meeting, फिर client call. Let's get started. Okay, done. ठीक है।"


def test_missing_file_is_an_empty_list(tmp_path):
    assert load_vocabulary(tmp_path / "missing.txt") == []


def test_comments_and_blank_lines_are_dropped(tmp_path):
    p = tmp_path / "vocabulary.txt"
    p.write_text("# a comment\n\npayment\n   \n# another\ninvoice\n", encoding="utf-8")
    assert load_vocabulary(p) == ["payment", "invoice"]


def test_entries_are_nfc_normalised(tmp_path):
    """A precomposed nukta letter (one legacy codepoint) and Unicode's own NFC form of the
    same letter (base consonant + combining nukta; Devanagari nukta letters are composition
    exclusions, so NFC keeps them decomposed rather than recomposing them) must load
    identically, or the same word typed via two input methods would silently duplicate
    instead of deduping, and a later grep for it would miss half the copies."""
    precomposed = "आढ़ती"  # आ + ढ़ (single legacy codepoint) + त + ी
    canonical = unicodedata.normalize("NFC", precomposed)
    assert precomposed != canonical  # the fixture actually exercises normalisation
    p = tmp_path / "vocabulary.txt"
    p.write_text(precomposed + "\n", encoding="utf-8")
    assert load_vocabulary(p) == [canonical]


def test_dedupe_is_case_insensitive_and_keeps_first_occurrence_and_order(tmp_path):
    p = tmp_path / "vocabulary.txt"
    p.write_text("Client\nbudget\nCLIENT\nApprove\nclient\nbudget\n", encoding="utf-8")
    assert load_vocabulary(p) == ["Client", "budget", "Approve"]


def test_build_prompt_with_no_entries_returns_base_unchanged():
    prompt, dropped = build_prompt(BASE, [])
    assert prompt == BASE
    assert dropped == 0


def test_build_prompt_appends_entries_joined_with_comma_and_a_trailing_period():
    prompt, dropped = build_prompt(BASE, ["payment", "invoice"])
    assert prompt == f"{BASE} payment, invoice."
    assert dropped == 0


@pytest.mark.parametrize("entries", [
    [*SEED_ENTRIES, *(f"Meera{n:02}" for n in range(80))],
    [term for n in range(30) for term in (f"Meera{n:02}", f"मीरा{n:02}")]])
def test_a_long_list_keeps_the_sentence_and_the_last_words(entries):
    """What is too much for the speech model is cut off in front: Sayso's own sentence first, and
    without it everyday Hindi comes out worse and loses its full stops."""
    prompt, dropped = build_prompt(BASE, entries)
    assert 0 < dropped < len(entries)
    assert prompt == f"{BASE} {', '.join(entries[dropped:])}."
    assert word_pieces(prompt) <= MODEL_READS < word_pieces(f"{BASE} {', '.join(entries[dropped - 1:])}.")


def test_as_many_names_fit_as_the_pages_say():
    single = "Meera Koramangala Ishaan Kavya Haridwar Arjun Pune Sameer".split() * 10
    full = ["Asha Rao", "Meera Iyer", "Kavya Menon", "Arjun Nair", "Ishaan Gupta"] * 10
    hindi = "मीरा कोरमंगला ईशान काव्या हरिद्वार अर्जुन पुणे समीर".split() * 10
    both = [term for pair in zip(single, hindi) for term in pair]
    fit = [len(that_fit(BASE, names)) for names in (single, full, hindi)]
    assert 32 <= fit[0] <= 38 and 18 <= fit[1] <= 25 and 0.4 <= fit[2] / fit[0] <= 0.6
    assert 3 <= fit[0] / (len(that_fit(BASE, both)) / 2) <= 4
    settings, guide = ((Path(__file__).parents[1] / "docs" / f"{page}.md").read_text(encoding="utf-8")
                       for page in ("settings", "guide"))
    assert ("about 35 single names in English letters, or about 20 first and last names. In Hindi "
            "letters about half as many fit, and a name that also has a Hindi spelling takes the "
            "room of three or four.") in settings
    assert ("about 35 single names in mind, or about 20 first and last names (about half as many "
            "in Hindi letters)") in guide


def test_every_text_says_that_the_end_of_the_list_counts():
    """Another end in one of them would send the names that matter most to the wrong place."""
    root = Path(__file__).parents[1]
    settings, guide, changes = ((root / page).read_text(encoding="utf-8")
                                for page in ("docs/settings.md", "docs/guide.md", "CHANGELOG.md"))
    assert "the words at the end of the file count, so the ones you added last" in settings
    assert "with a longer list the ones you added last count" in guide
    assert ("the starter words at the top are the first to go. A word that stands twice counts at "
            "its first place, so to bring an old name back, move its line to the end. `uv run sayso "
            "vocab` shows how many words and spellings are left out.") in settings
    assert "move its line to the end there" in guide
    assert "so move the names that matter most to the end." in changes
    assert "in a long list for the newest" in DICTIONARY_SUBTITLE
    assert "the words at the end of the file count, the ones you added last" in changes
    assert "are too many, the last ones in this file count." in SEED_HEADER


@pytest.mark.parametrize("word", ["ગીતા", "মীরা", "ਮੀਰਾ", "മീര", "மீரா", "é", "🙂"])
def test_other_scripts_and_emoji_count_with_their_bytes(word):
    """No word piece is shorter than a byte, and in some scripts the space in front is one of its
    own: so a list of them can't push the sentence out."""
    assert word_pieces(word) == len(word.encode()) + 1
    assert word_pieces(f"{word} {word}") == 2 * word_pieces(word)
    prompt, dropped = build_prompt(BASE, [word] * 80)
    assert dropped and prompt.startswith(f"{BASE} {word}, ") and word_pieces(prompt) <= MODEL_READS


def test_an_entry_too_long_by_itself_takes_no_other_with_it():
    prompt, dropped = build_prompt(BASE, ["Meera", "word " * 200, "Kavya"])
    assert (prompt, dropped) == (f"{BASE} Meera, Kavya.", 1)
    assert build_prompt(BASE, ["word " * 200]) == (BASE, 1)


def test_of_a_very_long_list_only_the_end_is_looked_at(monkeypatch):
    """Preparing 20,000 names took seconds when each one left out was tried by itself."""
    names, looked_at = [f"Meera{n}" for n in range(20_000)], []
    monkeypatch.setattr("sayso.vocabulary.word_pieces",
                        lambda text: looked_at.append(text) or word_pieces(text))
    prompt, dropped = build_prompt(BASE, names)
    assert prompt == f"{BASE} {', '.join(names[dropped:])}." and 0 < len(names) - dropped < 40
    assert len(looked_at) < 45


def test_a_long_sentence_of_ones_own_leaves_half_of_the_room_to_the_words():
    own = "We talk about the garden and the weather. " * 12
    names = [f"Meera{n:02}" for n in range(80)]
    prompt, dropped = build_prompt(own, names)
    words = prompt[len(own):]
    assert word_pieces(own) > MODEL_READS / 2 > word_pieces(words) > MODEL_READS / 2 - 10
    assert prompt == f"{own} {', '.join(names[dropped:])}."


@pytest.mark.parametrize("text, pieces", [      # counted with the table of large-v3-turbo itself
    (BASE, 52),
    (", ".join(SEED_ENTRIES) + ".", 39),
    ("Koramangala, Meera Iyer, Kavya Labs.", 15),
    ("कोरमंगला, मीरा अय्यर, काव्य लैब्स.", 35),
    ("Q3 FY27, ISO 9001, GSTIN, v2.1, www.example.in", 25),
    ("M. S. Iyer, Dr. Rao, IIT-B, C++", 19),
    ("O'Brien-Shah & Co.", 9),
])
def test_the_estimate_is_a_little_more_than_the_speech_model_makes(text, pieces):
    assert pieces <= word_pieces(text) <= 1.5 * pieces


def test_seed_writes_the_spec_list_with_a_comment_header(tmp_path):
    p = tmp_path / "config" / "vocabulary.txt"
    assert seed_vocabulary(p) is True
    text = p.read_text(encoding="utf-8")
    assert text.startswith("#")
    for entry in SEED_ENTRIES:
        assert entry in text
    assert "भेज दिए" in text and "Syahi" in text


def test_seed_never_overwrites_an_existing_file(tmp_path):
    p = tmp_path / "vocabulary.txt"
    p.write_text("my own words\n", encoding="utf-8")
    assert seed_vocabulary(p) is False
    assert p.read_text(encoding="utf-8") == "my own words\n"


def test_effective_prompt_reports_entry_and_drop_counts(tmp_path):
    p = tmp_path / "vocabulary.txt"
    p.write_text("payment\ninvoice\n", encoding="utf-8")
    cfg = load_config(tmp_path / "none.toml", overrides={"stt.vocabulary_path": str(p)})
    prompt, entry_count, dropped = effective_prompt(cfg)
    assert entry_count == 2
    assert dropped == 0
    assert prompt == f"{cfg.stt.initial_prompt} payment, invoice."


@pytest.mark.parametrize("names", [3, 10, 60])
def test_with_only_english_the_hindi_words_go_and_take_no_room(tmp_path, names):
    p = tmp_path / "vocabulary.txt"
    p.write_text("भेज दो\nबजट client\n" + "".join(f"@Asha Rao{n:02} = आशा राव{n:02}\n" for n in range(names))
                 + "client\nप्लान roadmap\n", encoding="utf-8")
    hint, dropped = {}, {}
    for language in ("hi", "auto", "en"):
        cfg = load_config(tmp_path / "none.toml", overrides={"stt.vocabulary_path": str(p),
                                                             "stt.language": language})
        hint[language], count, dropped[language] = effective_prompt(cfg)
        assert count == 2 * names + 4
    assert hint["hi"] == hint["auto"] and f"आशा राव{names - 1:02}" in hint["hi"]
    fit = hint["en"].count("Asha Rao")
    assert (fit < names) == (names == 60) and fit >= hint["hi"].count("Asha Rao")
    assert hint["en"] == ("plan meeting, client call. Let's get started. Okay, done. "
                          + ", ".join(f"Asha Rao{n:02}" for n in range(names - fit, names))
                          + ", client, roadmap.")         # what is English in an entry stays
    assert dropped["en"] == names - fit                # not "client": it counts at its last place


def test_with_only_english_a_hindi_spelling_takes_no_name_out(tmp_path):
    """30 names with a Hindi spelling each: with only English that spelling takes no room."""
    p = tmp_path / "vocabulary.txt"
    p.write_text("".join(f"@Meera{n:02} = मीरा{n:02}\n" for n in range(30)), encoding="utf-8")
    prompt, _, dropped = effective_prompt(load_config(tmp_path / "none.toml", overrides={
        "stt.vocabulary_path": str(p), "stt.language": "en"}))
    assert (prompt.count("Meera"), dropped) == (30, 0) and word_pieces(prompt) <= MODEL_READS


def test_with_only_english_more_names_have_room(tmp_path):
    """Names without a Hindi spelling: the Hindi half of the sentence leaves its room to them."""
    p = tmp_path / "vocabulary.txt"
    p.write_text("".join(f"Asha Rao{n:02}\n" for n in range(80)), encoding="utf-8")
    hints = [effective_prompt(load_config(tmp_path / "none.toml", overrides={
        "stt.vocabulary_path": str(p), "stt.language": language})) for language in ("hi", "en")]
    usual, english = [hint.count("Asha Rao") for hint, _, _ in hints]
    assert 0 < usual < english < 80 and [out for *_, out in hints] == [80 - usual, 80 - english]
    assert all(hint.endswith("Asha Rao79.") for hint, _, _ in hints)


def test_with_only_english_a_hint_of_hindi_words_alone_is_empty(tmp_path):
    p = tmp_path / "vocabulary.txt"
    p.write_text("भेज दो\n", encoding="utf-8")
    set_ = {"stt.vocabulary_path": str(p), "stt.language": "en", "stt.initial_prompt": "ठीक है।"}
    assert effective_prompt(load_config(tmp_path / "none.toml", overrides=set_)) == ("", 1, 0)
    p.write_text("भेज दो\nMeera\n", encoding="utf-8")
    assert effective_prompt(load_config(tmp_path / "none.toml", overrides=set_)) == ("Meera.", 2, 0)


def test_effective_prompt_with_no_vocabulary_file_is_the_bare_base_prompt(tmp_path):
    cfg = load_config(tmp_path / "none.toml",
                      overrides={"stt.vocabulary_path": str(tmp_path / "missing.txt")})
    prompt, entry_count, dropped = effective_prompt(cfg)
    assert prompt == cfg.stt.initial_prompt
    assert entry_count == 0
    assert dropped == 0


# ---- aliases (name corrector) ------------------------------------------------------

def _write(tmp_path, body):
    p = tmp_path / "vocabulary.txt"
    p.write_text(body, encoding="utf-8")
    return p


def test_plain_lines_parse_to_entries_with_no_aliases_and_the_same_prompt_terms(tmp_path):
    p = _write(tmp_path, "# c\npayment\n\ninvoice\n")
    vocab = parse_vocabulary(p)
    assert vocab.entries == (VocabEntry("payment"), VocabEntry("invoice"))
    assert vocab.problems == ()
    assert load_vocabulary(p) == ["payment", "invoice"]  # the old contract, unchanged


def test_an_alias_line_declares_canonical_left_and_aliases_right(tmp_path):
    vocab = parse_vocabulary(_write(tmp_path, "Rinki = रिंकी, रिन्की\n"))
    (entry,) = vocab.entries
    assert entry.canonical == "Rinki"
    assert entry.aliases == ("रिंकी", "रिन्की")
    assert entry.name is False and entry.fuzzy is False


def test_at_prefix_marks_a_name_and_bang_fuzzy_opts_into_near_misses(tmp_path):
    vocab = parse_vocabulary(_write(tmp_path, "@Rinki = रिंकी !fuzzy\n@Madhvi\n"))
    rinki, madhvi = vocab.entries
    assert rinki == VocabEntry("Rinki", ("रिंकी",), name=True, fuzzy=True)
    assert madhvi == VocabEntry("Madhvi", (), name=True)  # a marked name with no aliases is legal
    assert load_vocabulary(_write(tmp_path, "@Madhvi\n")) == ["Madhvi"]  # the @ never reaches whisper


def test_aliases_ride_in_the_prompt_after_their_canonical_form(tmp_path):
    p = _write(tmp_path, "payment\n@Rinki = रिंकी, रिन्की\ninvoice\n")
    assert load_vocabulary(p) == ["payment", "Rinki", "रिंकी", "रिन्की", "invoice"]
    prompt, dropped = build_prompt(BASE, load_vocabulary(p))
    assert prompt == f"{BASE} payment, Rinki, रिंकी, रिन्की, invoice."
    assert dropped == 0


def test_a_plain_devanagari_line_beside_the_alias_line_is_deduplicated_in_the_prompt(tmp_path):
    p = _write(tmp_path, "@Rinki = रिंकी\nरिंकी\n")
    assert load_vocabulary(p) == ["Rinki", "रिंकी"]


def test_the_same_canonical_on_two_lines_merges_aliases_and_keeps_the_first_position(tmp_path):
    p = _write(tmp_path, "Rinki\npayment\n@Rinki = रिंकी\nrinki = रिन्की !fuzzy\n")
    vocab = parse_vocabulary(p)
    assert [e.canonical for e in vocab.entries] == ["Rinki", "payment"]
    assert vocab.entries[0] == VocabEntry("Rinki", ("रिंकी", "रिन्की"), name=True, fuzzy=True)


def test_alias_entries_are_nfc_normalised(tmp_path):
    decomposed = "आढ" + "़" + "त"  # ढ + nukta as two codepoints
    precomposed = "आ\u095dत"       # ढ़ as the single legacy codepoint U+095D
    assert decomposed != precomposed
    vocab = parse_vocabulary(_write(tmp_path, f"Aadhat = {precomposed}\n"))
    assert vocab.entries[0].aliases == (unicodedata.normalize("NFC", precomposed),)


def test_malformed_lines_are_reported_by_line_number_and_never_break_the_load(tmp_path):
    p = _write(tmp_path, "payment\n= रिंकी\nRinki = रिंकी !bogus\nGyan =\n")
    vocab = parse_vocabulary(p)
    assert [e.canonical for e in vocab.entries] == ["payment", "Rinki", "Gyan"]
    assert vocab.entries[1].aliases == ("रिंकी",)   # the unknown flag is dropped, the line survives
    assert vocab.entries[2].aliases == ()           # "Gyan =" is just the plain entry Gyan
    assert len(vocab.problems) == 3
    assert vocab.problems[2] == "line 4: no aliases after '='"
    assert vocab.problems[0].startswith("line 2:") and vocab.problems[1].startswith("line 3:")


def test_a_file_without_any_alias_behaves_exactly_as_before(tmp_path):
    body = "Client\nbudget\nCLIENT\nApprove\nclient\nbudget\n"
    assert load_vocabulary(_write(tmp_path, body)) == ["Client", "budget", "Approve"]


def test_with_many_aliases_the_prompt_keeps_the_last_terms(tmp_path):
    lines = [f"Name{i} = नाम{i}, नामा{i}, नामी{i}" for i in range(60)]
    p = _write(tmp_path, "\n".join(lines) + "\n")
    terms = load_vocabulary(p)
    assert len(terms) == 240
    prompt, dropped = build_prompt("base prompt.", terms)
    assert word_pieces(prompt) <= MODEL_READS
    assert dropped > 0
    assert prompt == f"base prompt. {', '.join(terms[dropped:])}."  # the head went, the tail kept its order


def test_effective_prompt_counts_aliases_as_prompt_terms(tmp_path):
    p = _write(tmp_path, "@Rinki = रिंकी\ninvoice\n")
    cfg = load_config(tmp_path / "none.toml", overrides={"stt.vocabulary_path": str(p)})
    prompt, count, dropped = effective_prompt(cfg)
    assert prompt == f"{cfg.stt.initial_prompt} Rinki, रिंकी, invoice."
    assert (count, dropped) == (3, 0)


def test_a_flag_on_a_line_without_an_alias_never_reaches_the_prompt(tmp_path):
    p = _write(tmp_path, "@Solo !fuzzy\nplain !fuzzy\nother !bogus\nkeep\n")
    vocab = parse_vocabulary(p)
    assert [e.canonical for e in vocab.entries] == ["Solo", "plain", "other", "keep"]
    assert load_vocabulary(p) == ["Solo", "plain", "other", "keep"]
    assert all(not (e.fuzzy) for e in vocab.entries)
    assert vocab.problems == (
        "line 1: !fuzzy needs an alias line (name = alias)",
        "line 2: !fuzzy needs an alias line (name = alias)",
        "line 3: !bogus needs an alias line (name = alias)",
    )


# ---- Latin aliases are corrector-only  --------------------------------------------

def test_has_devanagari_looks_at_the_codepoints_not_at_a_regex_word_class():
    assert has_devanagari("केस्ट्रल") and has_devanagari("हज़ार") and has_devanagari("आढ़त")
    assert has_devanagari("Kestrel जी")           # mixed: carries a Devanagari hint
    assert not has_devanagari("Kestrol") and not has_devanagari("") and not has_devanagari("C=64")


def test_has_devanagari_counts_only_letters_and_marks_not_punctuation_digits_or_joiners():
    assert not has_devanagari("Kestrol\u0964")        # danda
    assert not has_devanagari("Kestrol\u0965")        # double danda
    assert not has_devanagari("Kestrel\u0968")        # Devanagari digit two
    assert not has_devanagari("\u0967\u0968")        # digits only
    assert not has_devanagari("\u200d") and not has_devanagari("Sig\u200dnet")   # ZWJ
    assert not has_devanagari("\u200c\u200d")
    assert has_devanagari("\u0915")                  # a letter
    assert has_devanagari("Kestrel \u0902")           # a lone mark (anusvara) is a mark
    assert has_devanagari("\u0928\u094d\u200d")     # a conjunct built with a joiner: letters count


def test_a_latin_alias_never_reaches_the_prompt_a_devanagari_one_still_does(tmp_path):
    p = _write(tmp_path, "@Kestrel = केस्ट्रल, Kestrol, केस्ट्रेल, Kestral\n")
    assert load_vocabulary(p) == ["Kestrel", "केस्ट्रल", "केस्ट्रेल"]
    prompt, dropped = build_prompt(BASE, load_vocabulary(p))
    assert prompt == f"{BASE} Kestrel, केस्ट्रल, केस्ट्रेल."
    assert "Kestrol" not in prompt and "Kestral" not in prompt and dropped == 0
    (entry,) = parse_vocabulary(p).entries
    assert entry.aliases == ("केस्ट्रल", "Kestrol", "केस्ट्रेल", "Kestral")   # the parse keeps all four
    assert entry.corrector_only_aliases() == ("Kestrol", "Kestral")


def test_an_entry_with_only_latin_aliases_contributes_just_its_canonical_spelling(tmp_path):
    p = _write(tmp_path, "@Orbit = Orbitt, Orbits\n")
    assert load_vocabulary(p) == ["Orbit"]


def test_the_canonical_spelling_is_unchanged_whatever_its_script(tmp_path):
    p = _write(tmp_path, "@Rinki = Rinchi\nज्ञान = Gyaan\n")
    assert load_vocabulary(p) == ["Rinki", "ज्ञान"]


def test_a_mixed_script_alias_still_rides_in_the_prompt(tmp_path):
    p = _write(tmp_path, "@Quillfield = क्विल field\n")
    assert load_vocabulary(p) == ["Quillfield", "क्विल field"]


def test_the_corrector_still_maps_every_latin_alias_to_the_canonical_spelling(tmp_path):
    p = _write(tmp_path, "@Kestrel = केस्ट्रल, Kestrol, Kestral\n@Orbit = Orbitt, Orbits\n"
                         "@Zorbly = Zorblee, ज़ॉर्बली\n")
    corrector = NameCorrector.from_vocabulary(parse_vocabulary(p))
    assert corrector.correct("the Kestrol deck") == ("the Kestrel deck", 1)
    assert corrector.correct("Kestral aur Orbitt") == ("Kestrel aur Orbit", 2)
    assert corrector.correct("Orbits and Zorblee") == ("Orbit and Zorbly", 2)
    assert corrector.correct("केस्ट्रल") == ("Kestrel", 1)           # the Devanagari alias too
    assert corrector.alias_count == 7                              # nothing left uncompiled


def test_the_vocabulary_counts_the_aliases_it_keeps_out_of_the_prompt(tmp_path):
    p = _write(tmp_path, "@Kestrel = केस्ट्रल, Kestrol, Kestral\n@Orbit = Orbitt\nplain\n")
    assert parse_vocabulary(p).corrector_only_alias_count() == 3


def test_a_latin_alias_that_a_plain_line_puts_in_the_prompt_anyway_is_not_counted(tmp_path):
    p = _write(tmp_path, "@Kestrel = Kestrol\nKestrol\n")
    vocab = parse_vocabulary(p)
    assert load_vocabulary(p) == ["Kestrel", "Kestrol"]       # in the prompt, via the plain line
    assert vocab.corrector_only_alias_count() == 0
    p = _write(tmp_path, "@Kestrel = Kestrol\nkestrol\n")     # case-insensitively the same
    assert parse_vocabulary(p).corrector_only_alias_count() == 0


def test_a_latin_alias_equal_to_another_entrys_canonical_is_not_counted(tmp_path):
    p = _write(tmp_path, "@Kestrel = Kestrol, Kestral\n@Kestrol\n")
    assert load_vocabulary(p) == ["Kestrel", "Kestrol"]
    assert parse_vocabulary(p).corrector_only_alias_count() == 1     # only Kestral is kept out


def test_a_latin_alias_listed_on_two_lines_is_counted_once(tmp_path):
    p = _write(tmp_path, "@Kestrel = Kestrol\n@Other = Kestrol\n")
    assert parse_vocabulary(p).corrector_only_alias_count() == 1


# A synthetic vocabulary shaped like a large user file (42 entries, 22 alias lines, 33
# Devanagari and 11 Latin aliases, 20 plain terms, a 95-character base prompt, more than the speech
# model reads). Each row is (canonical, is_name,
# [(script, length), ...]); every alias, Devanagari or Latin, is generated to the same length as
# the original. No real dictation text is in here.
_SHAPE = [
    ("Ananya", True, [("D", 5)]), ("Ishaan", True, [("D", 5)]),
    ("Kavita", True, [("D", 5), ("D", 5), ("D", 6)]),
    ("Arjun", True, [("D", 5), ("D", 6), ("D", 6)]),
    ("Syahi", True, [("D", 6), ("D", 6), ("L", 6), ("L", 7)]),
    ("Kestrel", True, [("D", 6), ("D", 6), ("D", 7), ("L", 6), ("L", 6)]),
    ("Chaat", False, [("D", 3), ("D", 4), ("L", 6)]),
    ("Haridwar", False, [("D", 7)]), ("Rel", False, [("D", 3)]), ("Mausam", False, [("D", 5)]),
    ("Sangam", False, [("D", 3)]), ("Pustakalaya", False, [("D", 8)]),
    ("Gaon", False, [("D", 4)]), ("Sitara", False, [("D", 6)]),
    ("Pahadi", False, [("D", 4), ("L", 5)]), ("Kisan", False, [("D", 4)]),
    ("Chaiwala", False, [("D", 6)]),
    ("tasks", False, []), ("task", False, []), ("review", False, []), ("Sayso", False, []),
    ("Zenith", False, []), ("Orion", False, []), ("Kavya", False, []),
    ("Kavya Labs", False, []), ("Lumen", False, []), ("Pylon", False, []),
    ("Nimbus", True, [("D", 6), ("D", 6)]),
    ("Quillfield", True, [("L", 8), ("L", 9), ("D", 10)]),
    ("Orbit", True, [("L", 5), ("L", 7), ("D", 6), ("D", 6)]),
    ("Zorbly", True, [("L", 6), ("D", 6)]),
    ("भेज दिए", False, []), ("भेज दो", False, []), ("payment", False, []),
    ("invoice", False, []), ("reply", False, []), ("client", False, []), ("budget", False, []),
    ("approve", False, []), ("meeting", False, []),
    ("pending", True, [("D", 7), ("D", 7)]), ("deadline", False, []),
]
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_CONSONANTS = "कखगघचछजझटठडढतथदधनपफबभमयरलवशसह"


def _spell(number: int, length: int, alphabet: str) -> str:
    """A fixed-length string of `alphabet` letters that is different for every `number` (a
    multiplier coprime to the alphabet size makes the mapping one-to-one), so no two generated
    aliases collide and the deduplication in `prompt_terms` never hides a term."""
    value = (number * 37 + 11) % (len(alphabet) ** length)
    letters = []
    for _ in range(length):
        value, digit = divmod(value, len(alphabet))
        letters.append(alphabet[digit])
    return "".join(letters)


def _shaped_vocabulary_text() -> str:
    lines, n = [], 0
    for canonical, is_name, aliases in _SHAPE:
        if not aliases:
            lines.append(f"{'@' if is_name else ''}{canonical}")
            continue
        out = []
        for script, length in aliases:
            n += 1
            if script == "D":
                out.append(_spell(n, length, _CONSONANTS))
            else:
                out.append("M" + _spell(n, length - 1, _LETTERS))
        lines.append(f"{'@' if is_name else ''}{canonical} = {', '.join(out)}")
    return "\n".join(lines) + "\n"


def test_the_shaped_fixture_has_the_shape_of_the_live_file(tmp_path):
    vocab = parse_vocabulary(_write(tmp_path, _shaped_vocabulary_text()))
    aliases = [a for e in vocab.entries for a in e.aliases]
    assert (len(vocab.entries), sum(1 for e in vocab.entries if e.aliases)) == (42, 22)
    assert sum(1 for a in aliases if has_devanagari(a)) == 33
    assert sum(1 for a in aliases if not has_devanagari(a)) == 11
    assert vocab.problems == ()


def test_on_a_large_file_latin_aliases_take_no_room_from_the_words(tmp_path):
    base = "x" * 95
    vocab = parse_vocabulary(_write(tmp_path, _shaped_vocabulary_text()))
    before_terms: list[str] = []
    for entry in vocab.entries:                      # what the prompt used to carry: everything
        before_terms.extend(t for t in entry.terms() if t.casefold() not in
                            {b.casefold() for b in before_terms})
    before_prompt, before_dropped = build_prompt(base, before_terms)
    after_prompt, after_dropped = build_prompt(base, vocab.prompt_terms())
    assert max(word_pieces(before_prompt), word_pieces(after_prompt)) <= MODEL_READS
    words = [e.canonical for e in vocab.entries]
    assert sum(f" {w}," in before_prompt for w in words) < sum(f" {w}," in after_prompt for w in words)
    assert after_dropped < before_dropped
    assert len(vocab.prompt_terms()) == len(before_terms) - 11     # exactly the 11 Latin aliases
