"""The History page's data: reading history.jsonl, the week's numbers, search and the day groups."""
import json
from datetime import datetime, timedelta

from sayso.app.home import history_view as hv, text as t
from sayso.history import line_id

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
