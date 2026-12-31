"""The History page's data: the saved dictations, the week's numbers, search, and the day groups.

Everything is computed on this Mac from `history.jsonl`, read on a worker thread. Listed are the
dictations that pasted or kept text (status ok with text) and the texts that came from Transcribe
Again (status again). Where recordings can be read again, so are the dictations that went wrong: one
that has a text and could not be pasted, and, while its recording is there, one that failed or a
longer one in which Sayso heard no words. The text before clean-up is the record's `raw` field; a
record without one shows no Show Original button. What clean-up did to the words is worked out from
those two texts and never saved."""
from __future__ import annotations

import functools
import json
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from ...cleaned import left_out
from ...history import line_id, wrote_roman
from ...names import NameCorrector
from ...original import has_original
from ...status import INTERRUPTED, INTERRUPTED_TEXT, interrupted
from . import text as t

# Typing speed used for "Time saved": a common figure for typing on a keyboard, in words a minute.
TYPING_WPM = 40
# Rows drawn at once. Search reaches every saved dictation; drawing thousands of rows would not
# help anyone and slows the window.
MAX_ROWS = 200
MAX_QUERY = 200
# Words named in the line about clean-up. The others are counted.
MAX_NAMED = 5
# From this length on, a dictation in which Sayso heard no words is listed. A key tapped by accident
# records until the next tap (hotkey.mode), so a second or two without a word are nobody's loss.
SILENT_S = 3.0
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@dataclass(frozen=True)
class Dictation:
    id: str            # history.line_id of its line, to delete exactly that one
    when: datetime     # local time
    text: str          # what was pasted, or "" for a dictation that failed
    original: str      # the text before clean-up, or "" when the record has none
    audio_s: float
    roman: bool = False   # it wrote its Hindi words in Roman script (history.wrote_roman)
    interrupted: bool = False   # the microphone was interrupted (status.interrupted)
    # The Dictionary, when it spelled a name in this dictation: its work is not clean-up's.
    names: NameCorrector | None = field(default=None, repr=False, compare=False)
    recording: bool = False   # its recording is there and can be read again
    again: bool = False       # Transcribe Again made this text
    unpasted: bool = False    # it has a text, and the paste failed
    silent: bool = False      # Sayso heard no words in it
    audio: str = ""           # the recording its line names, also one that is gone

    @property
    def words(self) -> int:
        return len(self.text.split())

    @functools.cached_property
    def note(self) -> str:
        """`clean_up_note` for this dictation, worked out the first time it is asked for."""
        try:
            # A name put right sounds like the word that was heard (`left_out`), whatever the
            # Dictionary says today. One that doesn't has a line with other spellings: the
            # Dictionary puts it right on both sides, also a name it did not know then.
            note = clean_up_note(self.text, self.original)
            if note == t.CLEAN_UP_CHANGED and self.names is not None:
                note = clean_up_note(*(self.names.correct(side)[0]
                                       for side in (self.text, self.original)))
            return note
        except Exception:  # noqa: BLE001 - no line about clean-up is worth losing the page
            return ""


def clean_up_note(text: str, heard: str) -> str:
    """The line under a dictation that says what clean-up did to its words, or "" when `heard`
    and `text` have the same words, whatever their marks, capitals and script."""
    if not has_original(text, heard):
        return ""
    words = left_out(text, heard)
    if words is None:
        return t.CLEAN_UP_CHANGED
    if not words:
        return ""
    named, more = ", ".join(words[:MAX_NAMED]), len(words) - MAX_NAMED
    if more > 0:
        return t.CLEAN_UP_REMOVED_MORE.format(words=named, count=more)
    return t.CLEAN_UP_REMOVED.format(words=named)


def _nfc_fold(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def read_dictations(path: Path, names: NameCorrector | None = None,
                    recordings: frozenset[str] | None = None) -> list[Dictation]:
    """Every saved dictation with text, newest first. A missing file is an empty list; a line that
    cannot be read is skipped, never fatal. `names` is the Dictionary, for the line about clean-up.
    That line is ready for as many dictations as a page shows; an older one gets its own when a
    search finds it. `recordings` are the ones that are there (`History.recordings`), and with them
    come the dictations that went wrong: one with a text that could not be pasted, and one without
    a text while its recording is there. With None, where nothing can be read again, neither kind
    is listed, on purpose: History is then as it was before there was Transcribe Again."""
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
        if not isinstance(rec, dict):
            continue
        text, status, audio = rec.get("refined"), rec.get("status"), rec.get("audio_path")
        text = text.strip() if isinstance(text, str) else ""
        audio = audio if isinstance(audio, str) else ""
        audio_s = rec.get("audio_s")
        audio_s = float(audio_s) if isinstance(audio_s, (int, float)) else 0.0
        recording = audio in (recordings or ())
        # "ok" without a text: what Sayso heard was only "um", and clean-up took it out.
        silent = not text and status in ("empty", "ok") and audio_s >= SILENT_S
        failed = (silent or status in ("error", "low_confidence")) and recordings is not None
        if not failed and status not in ("ok", "again"):
            continue
        if not text and not (failed and recording):
            continue
        try:
            when = datetime.fromisoformat(str(rec.get("ts", "")))
        except ValueError:
            continue
        if when.tzinfo is not None:
            when = when.astimezone().replace(tzinfo=None)
        original = rec.get("raw")
        out.append(Dictation(line_id(line), when, text,
                             original.strip() if text and isinstance(original, str) else "",
                             audio_s, wrote_roman(rec),
                             interrupted(rec) or bool(text and rec.get(INTERRUPTED)),
                             names if rec.get("names_corrected") else None, recording,
                             status == "again", failed and bool(text), silent, audio))
    out.sort(key=lambda d: d.when, reverse=True)
    for d in out[:MAX_ROWS]:
        d.note   # kept from here on: this is the worker, and the page is drawn on the main thread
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


def counted(dictations: list[Dictation]) -> list[Dictation]:
    """What the numbers at the top of the page count: the dictations that went well, and the newest
    text that Transcribe Again made of one that did not. A recording was spoken only once, however
    often it is read."""
    out = [d for d in dictations if d.text and not d.again and not d.unpasted]
    spoken = {d.audio for d in out} | {""}
    for d in dictations:
        if d.again and d.audio not in spoken:
            spoken.add(d.audio)
            out.append(d)
    return out


def stats(dictations: list[Dictation], now: datetime) -> Stats:
    """This week's numbers. Time saved is the time typing the words would take at TYPING_WPM,
    less the time spent speaking them, never below zero for one dictation."""
    start = week_start(now)
    week = [d for d in counted(dictations) if d.when >= start]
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
    # That the microphone was interrupted, what clean-up did to the words, that the paste failed.
    note: str = ""
    mark: str = ""         # beside the time: Transcribe Again made this text
    again: str = ""        # the title of its Transcribe Again button, "" for none
    failed: bool = False   # there is no text: `text` says so, and there is nothing to copy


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


def _row(d: Dictation, opened: bool, working: bool) -> Row:
    again = t.AGAIN_WORKING if working else t.AGAIN if d.recording else ""
    interrupted_line = INTERRUPTED_TEXT if d.interrupted else ""
    if not d.text:
        why = t.HISTORY_SILENT if d.silent else t.HISTORY_FAILED
        return Row(d.id, format_time(d.when), "", why, "", False, interrupted_line, again=again,
                   failed=True)
    # An original to show: not blank, and not the text itself after NFC. Use Original
    # compares a Roman script row's again, in that script (home.py, _original_for_use).
    original = d.original if has_original(d.text, d.original) else ""
    note = t.HISTORY_NOT_PASTED if d.unpasted else d.note if original else ""
    note = " ".join(filter(None, (interrupted_line, note)))
    return Row(d.id, format_time(d.when), format_words(d.words), d.text, original,
               opened and bool(original), note, t.AGAIN_MARK if d.again else "", again)


def build_page(dictations: list[Dictation] | None, *, enabled: bool, query: str, now: datetime,
               open_ids: frozenset = frozenset(), keys: str = "Fn",
               again_id: str | None = None) -> HistoryPage:
    """The History page. `dictations` None means still loading. `again_id` is the dictation whose
    recording is being read again."""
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
        row = _row(d, d.id in open_ids, d.id == again_id)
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
