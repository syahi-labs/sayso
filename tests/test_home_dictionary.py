"""The Dictionary page: the words in vocabulary.txt, adding and removing them, and giving a running
session the new words without a restart."""
import unicodedata
from datetime import date

import pytest

from sayso import config
from sayso.app.home import dictionary as dic, text as t
from sayso.names import NameCorrector
from sayso.vocabulary import SEED_ENTRIES, parse_vocabulary

DAY = date(2026, 12, 21)


@pytest.fixture
def vocab(tmp_path):
    return tmp_path / "vocabulary.txt"


def test_the_starter_hints_are_not_listed_as_words_someone_added(vocab):
    dic.add_word(vocab, "Koramangala", today=DAY)   # seeds the file first, as `sayso run` does
    words = dic.read_words(vocab)
    assert [w.word for w in words] == ["Koramangala"]
    text = vocab.read_text(encoding="utf-8")
    assert all(entry in text for entry in SEED_ENTRIES)       # the seed stays in the file
    assert "# sayso: added by you 2026-12-21\nKoramangala\n" in text


def test_markers_say_where_a_word_came_from(vocab):
    vocab.write_text("# sayso: added from your fix 2026-12-18\n@Meera = Mira, meera\n"
                     "# sayso: added by you 2026-12-20\nKavya Labs\n"
                     "Hand written\n", encoding="utf-8")
    meera, kavya, hand = dic.read_words(vocab)
    assert meera.origin == "Added from your fix · 18 Dec" and meera.heard == 'heard as "Mira", "meera"'
    assert kavya.origin == t.ADDED_BY_YOU and kavya.added == date(2026, 12, 20)
    assert hand.origin == t.ADDED_BY_YOU and hand.added is None and hand.heard == ""


def test_a_devanagari_word_says_it_is_kept_in_devanagari(vocab):
    vocab.write_text("शुक्रिया\n", encoding="utf-8")
    (word,) = dic.read_words(vocab)
    assert word.heard == t.KEPT_IN_DEVANAGARI


def test_a_blank_line_ends_a_marker(vocab):
    vocab.write_text("# sayso: added from your fix 2026-12-18\n\nMeera Iyer\n", encoding="utf-8")
    assert dic.read_words(vocab)[0].origin == t.ADDED_BY_YOU


@pytest.mark.parametrize("raw, message", [
    ("", t.WORD_EMPTY), ("   ", t.WORD_EMPTY), ("x" * 41, t.WORD_TOO_LONG),
    ("@Meera", t.WORD_BAD_CHARACTERS), ("# note", t.WORD_BAD_CHARACTERS),
    ("Meera = Mira", t.WORD_BAD_CHARACTERS), ("a\nb", None), ("Kavya!", t.WORD_BAD_CHARACTERS),
])
def test_clean_word_refuses_what_would_change_the_file_format(raw, message):
    if message is None:   # a newline is whitespace: it folds to one space, never a second line
        assert dic.clean_word(raw) == "a b"
        return
    with pytest.raises(dic.DictionaryError) as err:
        dic.clean_word(raw)
    assert str(err.value) == message


def test_clean_word_keeps_names_and_hindi_and_normalises():
    assert dic.clean_word("  Meera   Iyer ") == "Meera Iyer"
    assert dic.clean_word("O'Brien-Shah & Co.") == "O'Brien-Shah & Co."
    nfd = unicodedata.normalize("NFD", "शुक्रिया")
    assert dic.clean_word(nfd) == unicodedata.normalize("NFC", "शुक्रिया")


def test_add_refuses_a_duplicate_in_any_case(vocab):
    dic.add_word(vocab, "Kavya Labs", today=DAY)
    with pytest.raises(dic.DictionaryError) as err:
        dic.add_word(vocab, "kavya labs", today=DAY)
    assert str(err.value) == t.WORD_EXISTS.format(word="kavya labs")


def test_adding_a_starter_word_claims_it_without_a_second_line(vocab):
    dic.add_word(vocab, "Koramangala", today=DAY)
    dic.add_word(vocab, "invoice", today=DAY)
    assert vocab.read_text(encoding="utf-8").count("\ninvoice\n") == 1
    assert [w.word for w in dic.read_words(vocab)] == ["invoice", "Koramangala"]


def test_remove_takes_the_word_its_aliases_and_its_marker(vocab):
    vocab.write_text("payment\n# sayso: added from your fix 2026-12-18\n@Meera = Mira\n"
                     "# sayso: added by you 2026-12-20\nKavya Labs\n", encoding="utf-8")
    dic.remove_word(vocab, "Meera")
    assert vocab.read_text(encoding="utf-8") == ("payment\n# sayso: added by you 2026-12-20\n"
                                                 "Kavya Labs\n")
    with pytest.raises(dic.DictionaryError):
        dic.remove_word(vocab, "Meera")


def test_remove_all_keeps_the_starter_hints_and_comments(vocab):
    dic.add_word(vocab, "Meera Iyer", today=DAY)
    dic.add_word(vocab, "Kavya Labs", today=DAY)
    assert dic.remove_all(vocab) == 2
    assert dic.read_words(vocab) == []
    text = vocab.read_text(encoding="utf-8")
    assert text.startswith("# sayso custom vocabulary") and "payment" in text
    assert "# sayso: added" not in text
    assert dic.remove_all(vocab) == 0


def test_a_write_keeps_the_file_mode(vocab):
    vocab.write_text("payment\n", encoding="utf-8")
    vocab.chmod(0o600)
    dic.add_word(vocab, "Meera Iyer", today=DAY)
    assert vocab.stat().st_mode & 0o777 == 0o600


def test_a_write_that_fails_is_one_sentence(vocab, monkeypatch):
    vocab.write_text("payment\n", encoding="utf-8")

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(dic.os, "replace", boom)
    with pytest.raises(dic.DictionaryError) as err:
        dic.add_word(vocab, "Meera Iyer", today=DAY)
    assert str(err.value) == t.DICTIONARY_WRITE_FAILED
    assert vocab.read_text(encoding="utf-8") == "payment\n"


class FakeTranscriber:
    def __init__(self, fallback=None):
        self.initial_prompt = "old"
        self.fallback = fallback


class FakeSession:
    def __init__(self, transcriber):
        self.transcriber = transcriber
        self.names = None


def test_the_running_session_gets_the_new_prompt_and_names_at_once(vocab):
    cfg = config.Config(stt=config.SttCfg(vocabulary_path=vocab, initial_prompt="Base."))
    vocab.write_text("@Meera = Mira\nKoramangala\n", encoding="utf-8")
    local = FakeTranscriber()
    session = FakeSession(FakeTranscriber(fallback=local))
    dic.apply_to_session(session, cfg)
    assert "Koramangala" in session.transcriber.initial_prompt
    assert session.transcriber.initial_prompt.startswith("Base.")
    assert local.initial_prompt == session.transcriber.initial_prompt   # the fallback too
    assert isinstance(session.names, NameCorrector)
    assert session.names.correct("call Mira now")[0] == "call Meera now"


def test_the_reload_matches_what_a_fresh_start_would_build(vocab):
    from sayso.vocabulary import effective_prompt

    cfg = config.Config(stt=config.SttCfg(vocabulary_path=vocab))
    vocab.write_text("@Kavya Labs = कव्या लैब्स\npayment\n", encoding="utf-8")
    session = FakeSession(FakeTranscriber())
    dic.apply_to_session(session, cfg)
    assert session.transcriber.initial_prompt == effective_prompt(cfg)[0]
    assert parse_vocabulary(vocab).entries   # the file itself is unchanged and still parses
