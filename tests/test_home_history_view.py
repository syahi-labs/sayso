"""The History page's data: reading history.jsonl, the week's numbers, search and the day groups."""
import dataclasses
import json
from datetime import datetime, timedelta

import pytest

from sayso.app.home import history_view as hv, text as t
from sayso.history import line_id
from sayso.names import NameCorrector

NOW = datetime(2026, 12, 23, 16, 30)   # a Wednesday


def write(path, *records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                    encoding="utf-8")


def rec(text, when, raw=None, audio_s=3.0, status="ok"):
    r = {"ts": when.isoformat(timespec="seconds"), "status": status, "refined": text,
         "audio_s": audio_s}
    if raw is not None:
        r["raw"] = raw
    return r


def test_reads_ok_dictations_with_text_newest_first_and_skips_the_rest(tmp_path):
    path = tmp_path / "history.jsonl"
    write(path, rec("Pehla wala.", NOW - timedelta(hours=2)),
          rec("", NOW - timedelta(hours=1)),
          rec("Failed one.", NOW, status="error"),
          rec("Doosra wala.", NOW - timedelta(minutes=5), raw="umm doosra wala"))
    with open(path, "a", encoding="utf-8") as f:
        f.write("{not json\n")
    got = hv.read_dictations(path)
    assert [d.text for d in got] == ["Doosra wala.", "Pehla wala."]
    assert got[0].original == "umm doosra wala" and got[1].original == ""


def test_the_id_is_the_line_id_of_its_own_line(tmp_path):
    path = tmp_path / "history.jsonl"
    write(path, rec("Meera Iyer ko call karna hai.", NOW))
    line = path.read_bytes().split(b"\n")[0]
    assert hv.read_dictations(path)[0].id == line_id(line)


def test_a_missing_file_is_an_empty_list(tmp_path):
    assert hv.read_dictations(tmp_path / "nope.jsonl") == []


def test_a_time_with_a_zone_becomes_local_time(tmp_path):
    path = tmp_path / "history.jsonl"
    when = datetime(2026, 12, 23, 10, 0).astimezone()
    write(path, {"ts": when.isoformat(), "status": "ok", "refined": "Hi."})
    assert hv.read_dictations(path)[0].when == when.replace(tzinfo=None)


def d(text, when, original="", audio_s=0.0, did=None):
    return hv.Dictation(did or f"{hash((text, when)) & 0xFFFF:064x}", when, text, original, audio_s)


def test_stats_count_only_this_week_from_monday():
    monday = datetime(2026, 12, 21, 0, 0)
    items = [d("one two three four", monday + timedelta(hours=9)),
             d("five six", monday - timedelta(minutes=1))]
    s = hv.stats(items, NOW)
    assert (s.words, s.dictations) == (4, 1)


def test_a_recording_counts_once_however_often_it_is_read():
    monday = datetime(2026, 12, 21, 0, 0)

    def said(text, hours, audio, **kw):
        return dataclasses.replace(d(text, monday + timedelta(hours=hours)), audio=audio, **kw)

    last_week = said("one two three", -1, "a")
    assert hv.stats([said("one two", 9, "a", again=True), last_week], NOW).dictations == 0
    s = hv.stats([said("one two", 9, "b", again=True), said("one", 8, "b", again=True),
                  said("x", 7, "", again=True), said("", 6, "b"), last_week], NOW)
    assert (s.words, s.dictations) == (2, 1)


def test_time_saved_is_typing_time_less_speaking_time_never_negative():
    forty = " ".join(["word"] * 40)                 # one minute of typing at 40 words a minute
    items = [d(forty, NOW, audio_s=15.0), d("hi", NOW, audio_s=60.0)]
    assert hv.stats(items, NOW).saved_s == 45.0      # the slow one counts as zero, not minus


def test_formats():
    assert hv.format_saved(45) == "1 min" and hv.format_saved(3900) == "1 h 5 min"
    assert hv.format_saved(7200) == "2 h"
    assert hv.format_time(datetime(2026, 1, 1, 16, 12)) == "4:12 pm"
    assert hv.format_time(datetime(2026, 1, 1, 0, 5)) == "12:05 am"
    today = NOW.date()
    assert hv.format_day(today, today) == t.DAY_TODAY
    assert hv.format_day(today - timedelta(days=1), today) == t.DAY_YESTERDAY
    assert hv.format_day(datetime(2026, 12, 18).date(), today) == "18 Dec"
    assert hv.format_day(datetime(2025, 12, 18).date(), today) == "18 Dec 2025"
    assert hv.format_words(1) == "1 word" and hv.format_count(12345) == "12,345"


def test_search_matches_text_and_original_ignoring_case_and_unicode_form():
    item = d("Kavya Labs ka invoice bhejo.", NOW, original="kavya labs ka invoice bhejo")
    assert hv.matches(item, "KAVYA") and hv.matches(item, "  ")
    assert not hv.matches(item, "Meera")
    hindi = d("नमस्ते", NOW)
    import unicodedata
    assert hv.matches(hindi, unicodedata.normalize("NFD", "नमस्ते"))


def test_search_finds_a_nukta_letter_typed_either_way():
    one = "\u095b"            # ज़ as one code point
    two = "\u091c\u093c"      # ज then the nukta sign
    assert one != two
    assert hv.matches(d(f"{one}rur aana", NOW), two)
    assert hv.matches(d(f"{two}rur aana", NOW), one)
    assert not hv.matches(d("\u091crur aana", NOW), one)   # ज without the nukta is another letter


def test_the_page_groups_by_day_and_hides_an_original_equal_to_the_text():
    items = [d("Aaj ka kaam.", NOW, original="umm aaj ka kaam"),
             d("Same.", NOW - timedelta(hours=1), original="Same."),
             d("Kal ka kaam.", NOW - timedelta(days=1))]
    page = hv.build_page(items, enabled=True, query="", now=NOW,
                         open_ids=frozenset({items[0].id, items[1].id}))
    assert [g.title for g in page.groups] == [t.DAY_TODAY, t.DAY_YESTERDAY]
    first, second = page.groups[0].rows
    assert first.original == "umm aaj ka kaam" and first.original_open
    assert second.original == "" and not second.original_open
    assert [label for label, _ in page.stats] == [t.STAT_WORDS, t.STAT_TIME_SAVED, t.STAT_DICTATIONS]


def test_an_original_that_differs_only_in_unicode_form_is_no_original():
    """A precomposed nukta letter (U+095B) against its NFC form (U+091C U+093C): the two look the
    same, and Use Original would have nothing to put back, so the row offers none."""
    said, pasted = "\u095brur aana", "\u091c\u093crur aana."
    items = [d(pasted.rstrip("."), NOW, original=said),
             d("Kal milte hain.", NOW - timedelta(minutes=5), original="kal milte hain")]
    page = hv.build_page(items, enabled=True, query="", now=NOW,
                         open_ids=frozenset(i.id for i in items))
    same, different = page.groups[0].rows
    assert same.original == "" and not same.original_open
    assert different.original == "kal milte hain" and different.original_open


def test_history_off_is_a_plain_empty_state_with_nothing_else():
    page = hv.build_page([d("x", NOW)], enabled=False, query="", now=NOW)
    assert page.empty == t.HISTORY_OFF and page.groups == () and page.stats == ()


def test_loading_empty_and_no_match_lines():
    assert hv.build_page(None, enabled=True, query="", now=NOW).empty == t.HISTORY_LOADING
    assert "Fn" in hv.build_page([], enabled=True, query="", now=NOW, keys="Fn").empty
    page = hv.build_page([d("x", NOW)], enabled=True, query="zzz", now=NOW)
    assert page.empty == t.HISTORY_NO_MATCH and page.stats   # the numbers stay


def test_only_the_newest_rows_are_drawn_and_it_says_so():
    items = [d(f"n {i}", NOW - timedelta(minutes=i), did=f"{i:064x}") for i in range(hv.MAX_ROWS + 5)]
    page = hv.build_page(items, enabled=True, query="", now=NOW)
    assert sum(len(g.rows) for g in page.groups) == hv.MAX_ROWS
    assert page.more and page.total == hv.MAX_ROWS + 5


# ---- what clean-up did to the words --------------------------------------------------------------

def notes(items, query=""):
    page = hv.build_page(items, enabled=True, query=query, now=NOW)
    return [row.note for group in page.groups for row in group.rows]


FORTY = " ".join(f"filler{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(40))


@pytest.mark.parametrize("text, heard, note", [
    ("Kal milte hain.", "um matlab kal milte hain", "Clean-up removed: um, matlab"),
    ("Theek hai.", "um uh hmm so like theek hai", "Clean-up removed: um, uh, hmm, so, like"),
    ("Theek hai.", "um uh hmm so like matlab theek hai",
     "Clean-up removed: um, uh, hmm, so, like and 1 more"),
    ("Theek hai.", FORTY + " theek hai",
     "Clean-up removed: filleraa, fillerab, fillerac, fillerad, fillerae and 35 more"),
    ("We ship on Monday.", "we ship on on Monday", "Clean-up removed: on"),    # said twice
    ("Kal milte hain.", "अं कल मिलते हैं", "Clean-up removed: अं"),                 # as it was heard
    ("Let us meet tomorrow.", "um kal milte hain", "Clean-up changed some words"),
    ("Hain kal milte.", "kal milte hain", "Clean-up changed some words"),      # another order
    ("Kal milte hain.", "kal milte hain", ""),                                 # marks and capitals
    ("Kal milte hain.", "कल मिलते हैं", ""),                                     # script
    ("Kal milte hain.", "Kal milte hain.", ""), ("Kal milte hain.", "", ""),   # nothing to compare
])
def test_a_row_says_what_clean_up_did_to_its_words(text, heard, note):
    assert notes([d(text, NOW, original=heard)]) == [note]


def test_a_text_that_could_not_be_pasted_says_it_too(tmp_path):
    """The menu says why it wasn't pasted. The row has the text that a person copies from there."""
    said = "The microphone was interrupted. Some of the text may be missing or wrong."
    path, name = tmp_path / "history.jsonl", "20261230T101500-abcdef.wav"
    failed = {**rec("Kal milte hain.", NOW, status="error"), "error": "boom", "audio_path": name}
    write(path, {**failed, "interrupted": "more"}, {**failed, "refined": "", "interrupted": "more"},
          failed)
    items = hv.read_dictations(path, recordings=frozenset([name]))
    assert sorted((d.text, d.interrupted) for d in items) == [
        ("", False), ("Kal milte hain.", False), ("Kal milte hain.", True)]
    page = hv.build_page(items, enabled=True, query="", now=NOW)
    assert sum(said in row.note for group in page.groups for row in group.rows) == 1


def test_a_row_says_that_the_microphone_was_interrupted(tmp_path):
    said = "The microphone was interrupted. Some of the text may be missing or wrong."
    path = tmp_path / "history.jsonl"
    write(path, {**rec("Kal milte hain.", NOW), "interrupted": "more"},
          {**rec("Theek hai.", NOW - timedelta(minutes=1), raw="um theek hai"),
           "interrupted": "ended"},
          rec("Kal milte hain.", NOW - timedelta(minutes=2), raw="um kal milte hain"))
    assert notes(hv.read_dictations(path)) == [said, f"{said} Clean-up removed: um",
                                               "Clean-up removed: um"]


def test_the_rows_that_transcribe_again_brings_say_it_too(tmp_path):
    """A second reading of such a recording, and one in which no words were heard. One that failed
    says why instead."""
    said = "The microphone was interrupted. Some of the text may be missing or wrong."
    path, name = tmp_path / "history.jsonl", "20261230T101500-abcdef.wav"
    ago = [NOW - timedelta(minutes=m) for m in range(3)]
    write(path, *({**rec(text, when, audio_s=5.0, status=status), "interrupted": "more",
                   "audio_path": name}
                  for text, when, status in zip(("Kal milte hain.", "", ""), ago,
                                                ("again", "empty", "error"))))
    items = hv.read_dictations(path, recordings=frozenset([name]))
    page = hv.build_page(items, enabled=True, query="", now=NOW)
    assert [(row.text, row.note) for group in page.groups for row in group.rows] == [
        ("Kal milte hain.", said),
        ("Sayso heard no words in this dictation.", said),
        ("Sayso could not transcribe this dictation.", "")]


def test_a_name_the_dictionary_spelled_is_not_put_down_to_clean_up(tmp_path):
    path = tmp_path / "history.jsonl"
    vocabulary = tmp_path / "vocabulary.txt"
    vocabulary.write_text("@Laxmi = लक्ष्मी, lakshmi\n", encoding="utf-8")
    names = NameCorrector.from_path(vocabulary)
    corrected = {**rec("Laxmi ji ko call karo.", NOW, raw="um lakshmi ji ko call karo"),
                 "names_corrected": 1}
    # The same words with no name corrected: there something else changed the word.
    changed = {**rec("Laxmi ji ko call karo.", NOW - timedelta(minutes=1),
                     raw="um lakshmi ji ko call karo"), "names_corrected": 0}
    write(path, corrected, changed)
    assert notes(hv.read_dictations(path, names)) == ["Clean-up removed: um",
                                                      "Clean-up changed some words"]
    assert notes(hv.read_dictations(path))[0] == "Clean-up changed some words"   # no Dictionary


def test_notes_are_worked_out_once_for_the_newest_as_the_file_is_read_and_else_when_shown(
        tmp_path, monkeypatch):
    """Reading runs on the worker. The page is drawn on the main thread, once a second."""
    path = tmp_path / "history.jsonl"
    write(path, *(rec(f"Note {i}.", NOW - timedelta(minutes=i), raw=f"um note {i}")
                  for i in range(hv.MAX_ROWS + 5)))
    asked = []
    real = hv.left_out
    monkeypatch.setattr(hv, "left_out", lambda text, heard: asked.append(text) or real(text, heard))
    items = hv.read_dictations(path)
    assert asked == [f"Note {i}." for i in range(hv.MAX_ROWS)]
    asked.clear()
    assert notes(items) == ["Clean-up removed: um"] * hv.MAX_ROWS and asked == []
    old = f"Note {hv.MAX_ROWS + 3}."
    assert notes(items, query=old) == ["Clean-up removed: um"] and asked == [old]
    assert notes(items, query=old) == ["Clean-up removed: um"] and asked == [old]


def test_a_note_that_cannot_be_worked_out_never_costs_the_page(tmp_path, monkeypatch):
    path = tmp_path / "history.jsonl"
    write(path, rec("Kal milte hain.", NOW, raw="um kal milte hain"))

    def broken(text, heard):
        raise ValueError(text)

    monkeypatch.setattr(hv, "left_out", broken)
    items = hv.read_dictations(path)
    assert [item.text for item in items] == ["Kal milte hain."] and notes(items) == [""]
