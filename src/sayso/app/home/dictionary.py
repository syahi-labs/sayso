"""The Dictionary page: the words in `vocabulary.txt`, the same file the engine reads.

One file stays the single source. A word added in the window is written as a plain line, with a
comment line above it that says who added it and when:

    # sayso: added by you 2026-12-21
    Koramangala

The comment is ignored by the engine, survives in the file, and lets the window say "Added by
you" or "Added from your fix · 18 Dec". A line a person wrote by hand, with or without
`@Name = alias` and flags, is listed as added by you. The starter words Sayso seeds the file with
are hints for the speech model, not words anyone taught it, so the list leaves them out.

After every change the running session gets the new prompt hints and name corrections at once
(`apply_to_session`), so no restart and no file editing is needed."""
from __future__ import annotations

import os
import threading
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ...names import NameCorrector
from ...vocabulary import (MARK_WORDS, MARKER, NOT_TEXT, SOURCE_FIX, SOURCE_YOU,
                           UnreadableVocabulary, from_newer_sayso, has_devanagari, hint_for,
                           line_canonical, marker, markers, parse_vocabulary, read_lines,
                           seed_vocabulary)
from . import text as t

MAX_WORD_CHARS = 40
# Besides letters, marks (Devanagari vowel signs) and digits, a name may hold these.
_EXTRA_CHARS = set(" '.-&+")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# One change at a time, from any thread: a read-change-write must not interleave with another.
# One change at a time, and the running session is given the words under the same lock, so two
# quick adds can never leave it one change behind (see `locked`). Reentrant for that reason.
_lock = threading.RLock()


def locked():
    """Hold the Dictionary lock: for a change plus `apply_to_session` as one step."""
    return _lock


class DictionaryError(Exception):
    """A change was refused or failed. The message is one sentence for the person."""


class DictionaryUnreadable(DictionaryError):
    """There is a file and Sayso cannot read it, so nothing was changed. `help` is what the
    Dictionary page says then: which file it is, what is wrong and what to do."""

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(t.DICTIONARY_NOT_CHANGED)
        text = t.DICTIONARY_NOT_TEXT if reason == NOT_TEXT else t.DICTIONARY_CANNOT_OPEN
        self.help = text.format(file=Path(path).name)


@dataclass(frozen=True)
class Word:
    word: str
    aliases: tuple[str, ...]
    source: str              # SOURCE_YOU or SOURCE_FIX
    added: date | None       # when the window or a fix added it, if it says

    @property
    def heard(self) -> str:
        if self.aliases:
            return t.HEARD_AS.format(aliases=", ".join(f'"{a}"' for a in self.aliases))
        if has_devanagari(self.word):
            return t.KEPT_IN_DEVANAGARI
        return ""

    @property
    def origin(self) -> str:
        if self.source == SOURCE_FIX and self.added is not None:
            return t.ADDED_FROM_FIX.format(date=f"{self.added.day} {MONTHS[self.added.month - 1]}")
        return t.ADDED_BY_YOU


def _key(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _read_lines(path: Path) -> list[str]:
    try:
        return read_lines(path)
    except UnreadableVocabulary as exc:
        raise DictionaryUnreadable(path, exc.reason) from None


def read_words(path: Path) -> list[Word]:
    """The words the Dictionary page lists, in file order."""
    marks = markers(_read_lines(path))
    vocabulary = parse_vocabulary(Path(path))
    words = []
    for entry in vocabulary.entries:
        mark = marks.get(_key(entry.canonical))
        if vocabulary.is_starter(entry):
            continue   # a starter hint Sayso wrote, not a word anyone added
        source, added = mark if mark else (SOURCE_YOU, None)
        words.append(Word(entry.canonical, entry.aliases, source, added))
    return words


def read_page(path: Path) -> tuple[list[Word], str]:
    """The words, and what the page says above them when they cannot be changed there."""
    note = t.DICTIONARY_NEWER if from_newer_sayso(_read_lines(path)) else ""
    return read_words(path), note.format(file=Path(path).name)


def clean_word(raw: str) -> str:
    """The word as it will be written, or DictionaryError saying why not."""
    word = " ".join(unicodedata.normalize("NFC", raw or "").split())
    if not word:
        raise DictionaryError(t.WORD_EMPTY)
    if len(word) > MAX_WORD_CHARS:
        raise DictionaryError(t.WORD_TOO_LONG)
    if word[0] in "#@!" or not all(unicodedata.category(ch)[0] in "LMN" or ch in _EXTRA_CHARS
                                   for ch in word):
        raise DictionaryError(t.WORD_BAD_CHARACTERS)
    return word


def _write(path: Path, lines: list[str]) -> None:
    """Replace the file atomically, keeping its permissions. A vocabulary.txt that is a symbolic
    link (kept in a dotfiles folder, say) stays one: the file it points to is replaced. Every
    change is written here, so here a file from a newer Sayso is refused."""
    if from_newer_sayso(_read_lines(path)):
        raise DictionaryError(t.DICTIONARY_NEWER_NOT_CHANGED)
    path = Path(os.path.realpath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        mode = path.stat().st_mode & 0o777
    except FileNotFoundError:
        mode = 0o600
    tmp = path.with_name(path.name + ".sayso-tmp")
    data = ("\n".join(lines) + "\n").encode("utf-8")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _mark_line(source: str, today: date) -> str:
    return f"{MARKER}{MARK_WORDS[source]} {today.isoformat()}"


def add_word(path: Path, raw: str, *, source: str = SOURCE_YOU, today: date | None = None) -> str:
    """Add one word as a plain line at the end, where the newest stand: with a long list only
    those are in the hint (`vocabulary.that_fit`). Returns the word as written. A word that is
    already listed is refused; a starter word not yet listed moves to the end with its marker."""
    word = clean_word(raw)
    today = today or date.today()
    with _lock:
        try:
            seed_vocabulary(Path(path))   # the same seed `sayso run` writes, so the file is whole
            lines = _read_lines(path)
            shown = {_key(w.word) for w in read_words(path)}
            if _key(word) in shown:
                raise DictionaryError(t.WORD_EXISTS.format(word=word))
            for index, line in enumerate(lines):
                canonical = line_canonical(line)
                if canonical is not None and _key(canonical) == _key(word):
                    del lines[index]
                    break
            while lines and not lines[-1].strip():
                lines.pop()
            lines += [_mark_line(source, today), word]
            _write(path, lines)
        except OSError:
            raise DictionaryError(t.DICTIONARY_WRITE_FAILED) from None
    return word


def _drop(lines: list[str], keys: set[str]) -> tuple[list[str], int]:
    """Lines without every line of the words in `keys` (and the marker right above each)."""
    kept: list[str] = []
    removed: set[str] = set()
    for line in lines:
        canonical = line_canonical(line)
        if canonical is not None and _key(canonical) in keys:
            removed.add(_key(canonical))
            if kept and marker(kept[-1]) is not None:
                kept.pop()
            continue
        kept.append(line)
    return kept, len(removed)


def remove_word(path: Path, word: str) -> None:
    with _lock:
        try:
            lines = _read_lines(path)
            if _key(word) not in {_key(w.word) for w in read_words(path)}:
                raise DictionaryError(t.WORD_NOT_FOUND.format(word=word))
            kept, _ = _drop(lines, {_key(word)})
            _write(path, kept)
        except OSError:
            raise DictionaryError(t.DICTIONARY_WRITE_FAILED) from None


def remove_all(path: Path) -> int:
    """Remove every listed word (the starter hints stay). Returns how many went."""
    with _lock:
        try:
            keys = {_key(w.word) for w in read_words(path)}
            if not keys:
                return 0
            kept, count = _drop(_read_lines(path), keys)
            _write(path, kept)
        except OSError:
            raise DictionaryError(t.DICTIONARY_WRITE_FAILED) from None
    return count


def apply_to_session(session, cfg) -> int:
    """Give a running session the file's current prompt hints and name corrections. Nothing is
    changed unless the whole file was read and compiled. Returns how many hints did not fit the
    prompt. A dictation already under way keeps what it started with."""
    vocabulary = parse_vocabulary(cfg.stt.vocabulary_path)
    if vocabulary.unreadable:
        raise DictionaryUnreadable(cfg.stt.vocabulary_path, vocabulary.unreadable)
    names = NameCorrector.from_vocabulary(vocabulary)
    prompt, dropped = hint_for(cfg, vocabulary.prompt_terms())
    transcriber = getattr(session, "transcriber", None)
    for target in (transcriber, getattr(transcriber, "fallback", None)):
        if target is not None and hasattr(target, "initial_prompt"):
            target.initial_prompt = prompt
    session.names = names
    return dropped


def page_count(n: int) -> str:
    return "1 word" if n == 1 else f"{n} words"
