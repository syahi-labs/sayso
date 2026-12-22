"""Write the Hindi words of a dictation in Roman script, the way people type Hinglish in chat.

`to_roman` is the whole step. It changes the script of Devanagari words and nothing else:

- A word is a run of letters, marks and digits, cut by Unicode category (never a `\\w` regex).
  Inside a word only the Devanagari letters and marks change. Latin letters, digits (Devanagari
  digits too) and everything between words (spaces, line breaks, punctuation, the danda, the
  slashes of a URL, the @ of an email or a handle) are copied through byte for byte.
- A token that is an address or code (a URL, an email address, an @handle, anything with a
  backtick) is copied as it is, Devanagari and all.
- A Devanagari word is looked up in this order: a word the Dictionary keeps in Devanagari is left
  as it is; a Hindi word with a settled chat spelling (`words.py`: है hai, में mein, नहीं nahi);
  an English word that Whisper wrote in Devanagari (`english.py`: मीटिंग meeting); and otherwise
  the spelling rules in `rules.py`. The two tables are looked up by `fold`, which ignores only
  the spelling differences that never change a Hindi word: the optional nukta of क़ ख़ ग़ ज़ फ़,
  chandrabindu against anusvara, a half nasal against anusvara, and zero-width joiners.
- With `capitalize`, a converted word that starts a sentence gets a capital first letter, the way
  the Basic clean-up writes a Latin word there.

Then `_guard` checks the result against the input before anything is returned: the input is
covered piece by piece, every piece that was not converted is byte-identical, every converted
piece was Devanagari letters and marks only and became ASCII letters only, and the whitespace
and the number of words are the same. If a word cannot be converted (a letter `rules.py` does
not know) or the guard objects, the whole text comes back exactly as it arrived, with a reason
code and nothing else. Pure: no I/O, and nothing here ever logs or keeps the text.
"""
from __future__ import annotations

import functools
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

from ..refine.basic import _OPENERS, _ends_sentence
from . import rules

# Why a text was left as it arrived. A code, never the text or the word that caused it.
REASON_UNKNOWN = "unknown_letter"
REASON_GUARD = "guard"
REASON_ERROR = "error"

_ZERO_WIDTH = rules.ZERO_WIDTH
_NUKTA = rules.NUKTA
# The nukta is optional on these in everyday Hindi writing (ज़रूर / जरूर are one word). It is not
# optional on ड़ and ढ़, which are letters of their own: बड़ी (big) is not बडी.
_OPTIONAL_NUKTA = frozenset("कखगजफय")
# A nasal half letter inside a word, before a stop, a nasal or a sibilant, is the same sound as
# an anusvara (हिन्दी / हिंदी). Not at the start of a word, and not before य र ल व ह, where the
# two letters are a real cluster (न्यू, तुम्हें, उन्हें).
_HALF_NASAL = re.compile("(?<=.)[ङञणनम]्(?=[क-भमशषस])")
# A converted word longer than this many letters per input character is not a word: refuse it.
_MAX_GROWTH = 4
# A token (the text between two spaces) that is an address or code is copied as it is, even with
# Devanagari in it: a URL, a web or email address, an @handle, anything with a backtick.
_VERBATIM = re.compile(r"://|@|`|www\.|[A-Za-z0-9-]\.[A-Za-z]{2,}")


@dataclass(frozen=True)
class Romanized:
    text: str      # the converted text, or the input exactly as it came
    words: int     # Devanagari words now written in Roman script
    english: int   # of those, words written back in their English spelling
    reason: str    # "" or why the text was left as it came (REASON_*)


def fold(word: str) -> str:
    """The lookup key of a Devanagari word: NFC, without zero-width joiners, without the optional
    nukta, with every nasal written as an anusvara. Two spellings with one key are one word."""
    text = unicodedata.normalize("NFD", word)
    out: list[str] = []
    for ch in text:
        if ch in _ZERO_WIDTH:
            continue
        if ch == _NUKTA and out and out[-1] in _OPTIONAL_NUKTA:
            continue
        out.append(ch)
    text = unicodedata.normalize("NFC", "".join(out)).replace("ँ", "ं")
    return _HALF_NASAL.sub("ं", text)


@functools.lru_cache(maxsize=1)
def _tables() -> tuple[dict[str, str], dict[str, str], frozenset[str]]:
    """(Hindi chat spellings, English words, Devanagari words never read as English), built once
    on first use so importing this module costs nothing."""
    from .english import english_table
    from .words import NEVER_ENGLISH, hindi_table

    never = frozenset(fold(w) for w in NEVER_ENGLISH)
    english = {k: v for k, v in english_table(fold).items() if k not in never}
    return hindi_table(fold), english, never


def _is_word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LMN" or ch in _ZERO_WIDTH


def _segments(run: str) -> list[tuple[str, bool]]:
    """A word cut into (text, is_devanagari) pieces. A zero-width joiner goes with the Devanagari
    letters before it; anywhere else it is copied through like a Latin letter."""
    out: list[list] = []
    for ch in run:
        deva = rules.is_devanagari_letter(ch) or (ch in _ZERO_WIDTH and bool(out) and out[-1][1])
        if out and out[-1][1] == deva:
            out[-1][0] += ch
        else:
            out.append([ch, deva])
    return [(text, deva) for text, deva in out]


def _words(text: str) -> list[tuple[int, int]]:
    """(start, end) of every word: a maximal run of letters, marks, digits and joiners."""
    spans: list[tuple[int, int]] = []
    i, n = 0, len(text)
    while i < n:
        if not _is_word_char(text[i]):
            i += 1
            continue
        j = i
        while j < n and _is_word_char(text[j]):
            j += 1
        spans.append((i, j))
        i = j
    return spans


def _kept_spans(text: str, spans: list[tuple[int, int]],
                kept: tuple[tuple[str, ...], ...]) -> set[int]:
    """Indexes of the words that are part of a kept Dictionary phrase, matched whole, by fold,
    with only spaces or tabs between its words."""
    if not kept:
        return set()
    keys = [fold(text[a:b]) for a, b in spans]
    protected: set[int] = set()
    for i in range(len(spans)):
        for phrase in kept:
            end = i + len(phrase)
            if end > len(spans) or tuple(keys[i:end]) != phrase:
                continue
            if all(text[spans[k - 1][1]:spans[k][0]] and
                   all(ch in " \t\u00a0" for ch in text[spans[k - 1][1]:spans[k][0]])
                   for k in range(i + 1, end)):
                protected.update(range(i, end))
    return protected


def _verbatim_spans(text: str, spans: list[tuple[int, int]]) -> set[int]:
    """Indexes of the words inside a token `_VERBATIM` matches."""
    tokens = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)
              if _VERBATIM.search(m.group(0))]
    return {index for index, (a, b) in enumerate(spans)
            if any(start <= a and b <= end for start, end in tokens)}


def kept_phrases(words: Iterable[str]) -> tuple[tuple[str, ...], ...]:
    """Dictionary words and phrases with Devanagari in them, as tuples of folded word keys."""
    phrases = []
    for word in words:
        keys = tuple(fold(word[a:b]) for a, b in _words(word))
        if keys and any(any(rules.is_devanagari_letter(c) for c in k) for k in keys):
            phrases.append(keys)
    return tuple(dict.fromkeys(phrases))


class _Unknown(Exception):
    """A Devanagari word with a character the rules do not know."""


def _convert(segment: str) -> tuple[str, bool]:
    """(Roman spelling, came back as English) for one Devanagari segment."""
    hindi, english, never = _tables()
    key = fold(segment)
    if key in hindi:
        return hindi[key], False
    if key in english:
        return english[key], True
    roman = rules.romanize(segment)
    if roman is None:
        raise _Unknown
    return roman, False


def _pieces(text: str, kept: tuple[tuple[str, ...], ...]) -> tuple[list[list], int, int]:
    """The text as [source, result, converted] pieces in order, plus the counts."""
    spans = _words(text)
    protected = _kept_spans(text, spans, kept) | _verbatim_spans(text, spans)
    pieces: list[list] = []
    cursor = words = english = 0
    for index, (a, b) in enumerate(spans):
        if a > cursor:
            pieces.append([text[cursor:a], text[cursor:a], False])
        run = text[a:b]
        if index in protected:
            pieces.append([run, run, False])
        else:
            converted_here = False
            for seg, deva in _segments(run):
                if not deva:
                    pieces.append([seg, seg, False])
                    continue
                roman, is_english = _convert(seg)
                pieces.append([seg, roman, True])
                converted_here = True
                english += is_english
            words += converted_here
        cursor = b
    if cursor < len(text):
        pieces.append([text[cursor:], text[cursor:], False])
    return pieces, words, english


def _capitalize(pieces: list[list]) -> None:
    """Give a converted word that starts a sentence a capital first letter, in place. A sentence
    starts at the start of the text, at the start of each line, and after a token that
    `_ends_sentence` accepts: the same tests the Basic clean-up uses for a Latin word."""
    starts: dict[int, list] = {}
    offset = 0
    for piece in pieces:
        if piece[2]:
            starts[offset] = piece
        offset += len(piece[1])
    out = "".join(p[1] for p in pieces)
    at_start, previous_end = True, 0
    for match in re.finditer(r"\S+", out):
        if "\n" in out[previous_end:match.start()]:
            at_start = True
        token = match.group(0)
        if at_start:
            lead = len(token) - len(token.lstrip(_OPENERS))
            piece = starts.get(match.start() + lead)
            if piece is not None and piece[1][:1].islower():
                piece[1] = piece[1][0].upper() + piece[1][1:]
        at_start = _ends_sentence(token)
        previous_end = match.end()


def _guard(text: str, pieces: list[list]) -> bool:
    """True when the pieces change nothing but the script of Devanagari words."""
    if "".join(p[0] for p in pieces) != text:
        return False
    for source, result, converted in pieces:
        if not converted:
            if result != source:
                return False
            continue
        if not source or not all(rules.is_devanagari_letter(c) or c in _ZERO_WIDTH
                                 for c in source):
            return False
        if not result or not result.isascii() or not result.isalpha():
            return False
        if len(result) > _MAX_GROWTH * len(source):
            return False
    out = "".join(p[1] for p in pieces)
    if re.findall(r"\s+", out) != re.findall(r"\s+", text):
        return False
    if len(out.split()) != len(text.split()) or len(_words(out)) != len(_words(text)):
        return False
    return not any(rules.is_devanagari_letter(c)
                   for p in pieces if p[2] for c in p[1])


def to_roman(text: str, *, kept: tuple[tuple[str, ...], ...] = (),
             capitalize: bool = False) -> Romanized:
    """`text` with its Devanagari words in Roman script (see the module docstring). `kept` holds
    the Dictionary's Devanagari words and phrases (from `kept_phrases`), which stay as written."""
    if not text or not any(rules.is_devanagari_letter(c) for c in text):
        return Romanized(text, 0, 0, "")
    try:
        try:
            pieces, words, english = _pieces(text, kept)
        except _Unknown:
            return Romanized(text, 0, 0, REASON_UNKNOWN)
        if capitalize:
            _capitalize(pieces)
        if not _guard(text, pieces):
            return Romanized(text, 0, 0, REASON_GUARD)
        return Romanized("".join(p[1] for p in pieces), words, english, "")
    except Exception:  # noqa: BLE001 - a bug here must never cost a dictation its text
        return Romanized(text, 0, 0, REASON_ERROR)
