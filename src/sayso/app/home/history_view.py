"""The History page's data: the saved dictations, the week's numbers, search, and the day groups.

Everything is computed on this Mac from `history.jsonl`, read on a worker thread. Only dictations
that pasted or kept text are listed (status ok with text). The text before clean-up is the
record's `raw` field; a record without one shows no Show Original button."""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from ...history import line_id, wrote_roman
from ...original import has_original
from . import text as t

# Typing speed used for "Time saved": a common figure for typing on a keyboard, in words a minute.
TYPING_WPM = 40
# Rows drawn at once. Search reaches every saved dictation; drawing thousands of rows would not
# help anyone and slows the window.
MAX_ROWS = 200
MAX_QUERY = 200
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@dataclass(frozen=True)
class Dictation:
    id: str            # history.line_id of its line, to delete exactly that one
    when: datetime     # local time
    text: str          # what was pasted
    original: str      # the text before clean-up, or "" when the record has none
    audio_s: float
    roman: bool = False   # it wrote its Hindi words in Roman script (history.wrote_roman)

    @property
    def words(self) -> int:
        return len(self.text.split())


def _nfc_fold(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def read_dictations(path: Path) -> list[Dictation]:
    """Every saved dictation with text, newest first. A missing file is an empty list; a line that
    cannot be read is skipped, never fatal."""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return []
    out: list[Dictation] = []
    for line in raw.split(b"\n"):
        if not line.strip():
            continue
        try:
            rec = json.loads(line.decode("utf-8"))
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("status") != "ok":
            continue
        text = rec.get("refined")
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            when = datetime.fromisoformat(str(rec.get("ts", "")))
        except ValueError:
            continue
        if when.tzinfo is not None:
            when = when.astimezone().replace(tzinfo=None)
        original = rec.get("raw")
        audio_s = rec.get("audio_s")
        out.append(Dictation(line_id(line), when, text.strip(),
                             original.strip() if isinstance(original, str) else "",
                             float(audio_s) if isinstance(audio_s, (int, float)) else 0.0,
                             wrote_roman(rec)))
    out.sort(key=lambda d: d.when, reverse=True)
    return out


@dataclass(frozen=True)
class Stats:
    words: int
    saved_s: float
    dictations: int


def week_start(now: datetime) -> datetime:
    """Monday 00:00 of the week `now` is in."""
    day = now.date() - timedelta(days=now.weekday())
    return datetime(day.year, day.month, day.day)


def stats(dictations: list[Dictation], now: datetime) -> Stats:
    """This week's numbers. Time saved is the time typing the words would take at TYPING_WPM,
    less the time spent speaking them, never below zero for one dictation."""
    start = week_start(now)
    week = [d for d in dictations if d.when >= start]
    words = sum(d.words for d in week)
    saved = sum(max(0.0, d.words / TYPING_WPM * 60 - d.audio_s) for d in week)
    return Stats(words, saved, len(week))


def format_count(n: int) -> str:
    return f"{n:,}"


def format_saved(seconds: float) -> str:
    minutes = int(round(seconds / 60))
    if minutes < 60:
        return f"{minutes} min"
    hours, rest = divmod(minutes, 60)
    return f"{hours} h {rest} min" if rest else f"{hours} h"


def format_time(when: datetime) -> str:
    """4:12 pm"""
    hour = when.hour % 12 or 12
    return f"{hour}:{when.minute:02d} {'am' if when.hour < 12 else 'pm'}"


def format_day(day: date, today: date) -> str:
    if day == today:
        return t.DAY_TODAY
    if day == today - timedelta(days=1):
        return t.DAY_YESTERDAY
    label = f"{day.day} {MONTHS[day.month - 1]}"
    return label if day.year == today.year else f"{label} {day.year}"


def format_words(n: int) -> str:
    return "1 word" if n == 1 else f"{n} words"


def matches(d: Dictation, query: str) -> bool:
    q = _nfc_fold(query.strip())
    return not q or q in _nfc_fold(d.text) or q in _nfc_fold(d.original)


@dataclass(frozen=True)
class Row:
    id: str
    time: str
    words: str
    text: str
    original: str          # "" when there is none, or it is the text itself (after NFC)
    original_open: bool


@dataclass(frozen=True)
class Group:
    title: str
    rows: tuple[Row, ...]


@dataclass(frozen=True)
class HistoryPage:
    enabled: bool
    loaded: bool
    stats: tuple[tuple[str, str], ...]     # (label, value) for the three cards
    groups: tuple[Group, ...]
    empty: str = ""        # the line to show instead of rows, or ""
    more: str = ""         # the "showing the newest" line, or ""
    total: int = 0         # every saved dictation, for the sidebar
    open_ids: frozenset = field(default_factory=frozenset)


def build_page(dictations: list[Dictation] | None, *, enabled: bool, query: str, now: datetime,
               open_ids: frozenset = frozenset(), keys: str = "Fn") -> HistoryPage:
    """The History page. `dictations` None means still loading."""
    if not enabled:
        return HistoryPage(False, True, (), (), empty=t.HISTORY_OFF)
    if dictations is None:
        return HistoryPage(True, False, (), (), empty=t.HISTORY_LOADING)
    s = stats(dictations, now)
    cards = ((t.STAT_WORDS, format_count(s.words)), (t.STAT_TIME_SAVED, format_saved(s.saved_s)),
             (t.STAT_DICTATIONS, format_count(s.dictations)))
    found = [d for d in dictations if matches(d, query)]
    shown = found[:MAX_ROWS]
    groups: list[Group] = []
    today = now.date()
    for d in shown:
        title = format_day(d.when.date(), today)
        # An original to show: not blank, and not the text itself after NFC. Use Original
        # compares a Roman script row's again, in that script (home.py, _original_for_use).
        original = d.original if has_original(d.text, d.original) else ""
        row = Row(d.id, format_time(d.when), format_words(d.words), d.text, original,
                  d.id in open_ids and bool(original))
        if groups and groups[-1].title == title:
            groups[-1] = Group(title, groups[-1].rows + (row,))
        else:
            groups.append(Group(title, (row,)))
    if not dictations:
        empty = t.HISTORY_EMPTY.format(keys=keys)
    elif not found:
        empty = t.HISTORY_NO_MATCH
    else:
        empty = ""
    more = t.HISTORY_MORE.format(shown=MAX_ROWS) if len(found) > MAX_ROWS else ""
    return HistoryPage(True, True, cards, tuple(groups), empty=empty, more=more,
                       total=len(dictations), open_ids=open_ids)
