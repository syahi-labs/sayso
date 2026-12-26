"""Name corrector: turn Devanagari (or misheard) forms of a known name back into its Latin spelling.

Whisper under a forced `hi` writes short Hindi clips in Devanagari and ignores Latin hints, so
"Rinki ji" arrives as "रिंकी जी". The rule here is that company and people
names always come out in English letters, even inside a Hindi sentence. The aliases live in the
vocabulary file (`@Rinki = रिंकी, रिन्की`, see vocabulary.py); this module does the rewriting.

What gets corrected, in decreasing certainty:

1. An exact alias (NFC, whole token, or a whole run of tokens separated by plain spaces). A sign
   that is typed as two (ा and े) counts as the one they stand for (ो).
2. A spelling variant of an alias: same word once nukta, anusvara versus half-nasal and vowel
   length are ignored (`skeleton`). Only for aliases with at least MIN_UNITS base letters.
3. With `!fuzzy` on a name entry: a one-edit near miss of the skeleton. Never for an ordinary
   Hindi word, never for a short alias, never when the token is equally near two entries.

Names (`@`) are corrected wherever they appear. An entry without `@` is treated as an ordinary
Hindi word (ज्ञान, डाक, कमल) and is corrected only when an honorific (जी or ji) follows or is glued
on. The honorific is rewritten to `ji` only after a name this module actually corrected, and a
standalone जी anywhere else is never touched.

Devanagari is never matched with `\\w` or `\\b`: tokens are cut by Unicode category, and text
between tokens (spaces, punctuation, the danda) is copied through byte for byte.

Pure: no I/O apart from `from_path`, no state between calls, no text or name ever logged.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from .roman.rules import compose
from .vocabulary import Vocabulary, VocabEntry, has_devanagari, parse_vocabulary

# An alias shorter than this (in base letters, see `units`) is matched exactly and nothing looser:
# a two-letter skeleton such as राज/राज़/रोज cannot tell a name from an ordinary word.
MIN_UNITS = 3
# What a corrected name is followed by: token (casefolded) -> what it is written as.
HONORIFICS = {"जी": "ji", "ji": "ji"}
# Words that, right after an ordinary word plus जी, show the जी is part of an idiom and not an
# honorific: "जी जान से" (with all one's heart), "जी भर के" (to one's fill), "जी हाँ", "जी नहीं".
# Only ordinary-word entries are held back by it (a name is corrected regardless); when in doubt
# the word stays exactly as said.
JI_IDIOM_NEXT = frozenset({"जान", "भर", "हाँ", "हां", "नहीं", "नही"})
# Whitespace that keeps a name and its honorific (or the words of a two-word name) together.
# A newline, a comma or a quote between them means they are not one phrase.
_HSPACE = " \t\u00a0"  # space, tab, no-break space

_NUKTA = "\u093c"
# Zero-width non-joiner and joiner: they shape a conjunct or split a word visually and
# carry no sound, so a name written with one is still that name.
_ZERO_WIDTH = "\u200c\u200d"
_STRIP_ZW = str.maketrans("", "", _ZERO_WIDTH)
_FOLD = str.maketrans({
    "ी": "ि", "ू": "ु", "ई": "इ", "ऊ": "उ",   # vowel length
    "ऑ": "आ", "ॉ": "ा", "ऍ": "ए", "ॅ": "े",   # the English "o" and "e" vowel signs
    "ँ": "ं",                                      # chandrabindu and anusvara are one nasal
})
# A nasal consonant with a virama before another consonant is written as an anusvara by some
# writers and as a half-nasal by others (रिंकी / रिन्की, पंजाब / पन्जाब): one skeleton.
_HALF_NASAL = re.compile("[ङञणनम]्(?=[क-ह])")


class _Token(NamedTuple):
    start: int
    end: int
    text: str   # NFC, each sign that is typed as two as one (`compose`), original case
    key: str    # the same + casefold: what an alias is compared with
    gap: str = ""  # the text between the previous token and this one, punctuation included


def _is_word_char(ch: str) -> bool:
    """Letter, combining mark or digit (any script), plus the zero-width joiners that live inside
    a Devanagari conjunct. Decided by Unicode category, not by a `\\w` regex."""
    return unicodedata.category(ch)[0] in "LMN" or ch in _ZERO_WIDTH


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _key(text: str) -> str:
    return _nfc(compose(text).casefold())


def skeleton(word: str) -> str:
    """A Devanagari word with the spelling differences that do not change the sound taken out:
    nukta, anusvara versus half-nasal versus chandrabindu, long versus short i and u, the
    English "o" and "e" vowel signs. Vowel quality and every consonant stay, so रंक (pauper)
    does not collapse into रिंकी (a name). Non-Devanagari text passes through casefolded."""
    if not has_devanagari(word):
        return _key(word)
    text = unicodedata.normalize("NFD", word.translate(_STRIP_ZW)).replace(_NUKTA, "")
    text = unicodedata.normalize("NFC", text).translate(_FOLD)
    return _HALF_NASAL.sub("ं", text)


def units(skel: str) -> int:
    """Base letters in a skeleton: consonants, independent vowels and the nasal. `रिंकी` is three
    (र, nasal, क), `ज्ञान` two. The measure the "at least 3" guards count, because an akshara
    count would make रिंकी (two syllables) too short to ever be matched loosely."""
    return sum(1 for ch in skel
               if "क" <= ch <= "ह" or "ऄ" <= ch <= "औ" or ch == "ं")


def _within_one_edit(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1:] == b[i + 1:]   # one substitution
    return a[i:] == b[i + 1:]           # one insertion in the longer word


def _near_miss(heard: str, alias: str) -> bool:
    """One edit apart, and the edit is not at the last character. A word that only differs from
    a name at its end is usually another word of the same stem (माधव, माधवन, स्याह, विवेच, सवितात
    against Madhvi, Syahi, Vivek, Savita), while a slip in the middle is whisper mishearing."""
    if not _within_one_edit(heard, alias):
        return False
    if heard[:-1] == alias[:-1]:               # equal, or one substitution at the end
        return False
    return heard != alias[:-1] and alias != heard[:-1]   # an insertion or deletion at the end


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    i, n, previous_end = 0, len(text), 0
    while i < n:
        if not _is_word_char(text[i]):
            i += 1
            continue
        j = i
        while j < n and _is_word_char(text[j]):
            j += 1
        nfc = compose(text[i:j])
        if nfc:   # a lone joiner is not a word: it stays in the gap, and a gap with it is not plain space
            tokens.append(_Token(i, j, nfc, _key(nfc), text[previous_end:i]))
            previous_end = j
        i = j
    return tokens


def _phrase(text: str) -> tuple[_Token, ...]:
    return tuple(_tokenize(text))


@dataclass(frozen=True)
class _Alias:
    entry: int                     # index into NameCorrector._entries
    canonical: str
    name: bool
    keys: tuple[str, ...]          # casefolded tokens
    skels: tuple[str, ...]         # skeleton per token (casefold for a Latin token)
    units: int
    before: frozenset[str] = frozenset()   # casefolded; the next word must be one of these ...
    after: frozenset[str] = frozenset()    # ... or the previous word one of these (empty: no limit)

    @property
    def limited(self) -> bool:
        return bool(self.before or self.after)


class NameCorrector:
    def __init__(self, entries: tuple[VocabEntry, ...] = (), kept: tuple[str, ...] = ()) -> None:
        self._entries = tuple(entries)
        # The Dictionary's own Devanagari words (Vocabulary.kept_in_devanagari). This module never
        # changes them; with Hindi words in Roman script the Roman script step leaves them as
        # listed too (pipeline.script_step), reading them once for each version of the Dictionary.
        self.kept_words: tuple[str, ...] = tuple(kept)
        # Every word the Dictionary writes in Devanagari, those with "heard as" spellings too: a
        # "hello" among them is not written in English (pipeline.script_step again).
        self.devanagari_words: tuple[str, ...] = tuple(
            e.canonical for e in self._entries if has_devanagari(e.canonical))
        self.problems: tuple[str, ...] = ()
        self._exact: dict[tuple[str, ...], _Alias] = {}
        self._loose: dict[tuple[str, ...], _Alias] = {}
        self._fuzzy: list[_Alias] = []
        self._max_len = 0
        self._compile()

    # ---- construction -----------------------------------------------------------------------

    @classmethod
    def from_vocabulary(cls, vocabulary: Vocabulary) -> "NameCorrector":
        corrector = cls(vocabulary.entries, vocabulary.kept_in_devanagari())
        corrector.problems = vocabulary.problems + corrector.problems
        return corrector

    @classmethod
    def from_path(cls, path: Path) -> "NameCorrector":
        return cls.from_vocabulary(parse_vocabulary(Path(path)))

    def _compile(self) -> None:
        problems: list[str] = []
        canonicals = {tuple(t.key for t in _phrase(e.canonical)): e.canonical for e in self._entries}
        for index, entry in enumerate(self._entries):
            if entry.fuzzy and not entry.name:
                problems.append(f"!fuzzy ignored on {entry.canonical}: only a name (@) can be fuzzy")
            for alias_text in entry.aliases:
                tokens = _phrase(alias_text)
                if not tokens:
                    problems.append(f"alias {alias_text!r} of {entry.canonical} has no letters")
                    continue
                if any(not _gap_is_space(t.gap) for t in tokens[1:]):
                    problems.append(f"alias {alias_text!r} of {entry.canonical} contains punctuation "
                                    f"between its words and can never match: dropped")
                    continue
                keys = tuple(t.key for t in tokens)
                other = canonicals.get(keys)
                if other is not None and other.casefold() != entry.canonical.casefold():
                    problems.append(f"alias {alias_text!r} of {entry.canonical} is the canonical "
                                    f"spelling of {other}: dropped")
                    continue
                skels = tuple(skeleton(t.text) for t in tokens)
                alias = _Alias(index, entry.canonical, entry.name, keys, skels,
                               sum(units(s) for s in skels if has_devanagari(s)),
                               frozenset(map(_key, entry.before)),
                               frozenset(map(_key, entry.after)))
                if keys in self._exact:
                    first = self._exact[keys]
                    if first.entry != index:
                        problems.append(f"alias {alias_text!r} listed twice ({first.canonical} and "
                                        f"{entry.canonical}): {first.canonical} wins")
                    continue
                self._exact[keys] = alias
                self._max_len = max(self._max_len, len(keys))
                devanagari = any(has_devanagari(t.text) for t in tokens)
                if devanagari and alias.units >= MIN_UNITS:
                    self._loose.setdefault(skels, alias)
                    if entry.fuzzy and entry.name and len(keys) == 1:
                        self._fuzzy.append(alias)
                elif entry.fuzzy and entry.name:
                    problems.append(f"alias {alias_text!r} of {entry.canonical} is too short for "
                                    f"!fuzzy (needs {MIN_UNITS} base letters)")
        self.problems = tuple(problems)

    # ---- inspection -------------------------------------------------------------------------

    def __bool__(self) -> bool:
        return bool(self._exact)

    @property
    def alias_count(self) -> int:
        return len(self._exact)

    @property
    def name_count(self) -> int:
        """Number of marked (`@`) vocabulary entries that still have at least one compiled alias."""
        owned = {a.entry for a in self._exact.values()}
        return sum(1 for i, e in enumerate(self._entries) if e.name and i in owned)

    @property
    def word_count(self) -> int:
        """Number of ordinary (non-name) vocabulary entries that still have at least one compiled
        alias."""
        owned = {a.entry for a in self._exact.values()}
        return sum(1 for i, e in enumerate(self._entries) if not e.name and i in owned)

    # ---- matching ---------------------------------------------------------------------------

    def _lookup_one(self, token: _Token) -> _Alias | None:
        """Exact, then spelling variant, then (opt-in) one-edit near miss, for a single token."""
        alias = self._exact.get((token.key,))
        if alias is not None:
            return alias
        if not has_devanagari(token.text):
            return None
        skel = skeleton(token.text)
        alias = self._loose.get((skel,))
        if alias is not None and units(skel) >= MIN_UNITS:
            return alias
        if not self._fuzzy or units(skel) < MIN_UNITS:
            return None
        near = {a.entry: a for a in self._fuzzy if _near_miss(skel, a.skels[0])}
        return next(iter(near.values())) if len(near) == 1 else None

    def _lookup_phrase(self, tokens: list[_Token], i: int,
                       text: str = "") -> tuple[_Alias, int] | None:
        run = 1
        while (i + run < len(tokens) and run < self._max_len
               and _attached(tokens, i + run - 1, i + run)):
            run += 1
        for length in range(run, 1, -1):
            window = tokens[i:i + length]
            keys = tuple(t.key for t in window)
            alias = self._exact.get(keys)
            if alias is None:
                skels = tuple(skeleton(t.text) for t in window)
                alias = self._loose.get(skels)
            if alias is not None and self._in_context(text, tokens, i, i + length - 1, alias):
                return alias, length
        alias = self._lookup_one(tokens[i])
        if alias is not None and self._in_context(text, tokens, i, i, alias):
            return alias, 1
        return None

    @staticmethod
    def _in_context(text: str, tokens: list[_Token], first: int, last: int, alias: _Alias) -> bool:
        """An unlimited alias always; a limited one only inside its context. A limited alias that
        fails is skipped alone, so a shorter alias at the same position can still match."""
        return not alias.limited or _context_ok(text, tokens, first, last, alias)

    def _lookup_glued(self, token: _Token) -> _Alias | None:
        """`रिंकीजी` or `रिंकीji`: a name with the honorific written into the same word."""
        for suffix in HONORIFICS:
            if token.key.endswith(suffix) and len(token.text) > len(suffix):
                stem = _Token(token.start, token.end, token.text[:-len(suffix)],
                              token.key[:-len(suffix)], token.gap)
                alias = self._lookup_one(stem)
                if alias is not None:
                    return alias
        return None

    def correct(self, text: str) -> tuple[str, int]:
        """(corrected text, number of names corrected). The text is returned as it came when
        nothing matched; the count never includes an honorific."""
        if not text or not self:
            return text, 0
        tokens = _tokenize(text)
        edits: list[tuple[int, int, str]] = []
        count = 0
        i = 0
        while i < len(tokens):
            found = self._lookup_phrase(tokens, i, text)
            if found is None:
                glued = self._lookup_glued(tokens[i])
                if glued is not None and not glued.name and _idiom_follows(tokens, i):
                    glued = None
                if glued is not None and glued.limited:
                    glued = None   # no context to judge in a glued word (`cloudji`): leave it
                if glued is not None:
                    edits.append((tokens[i].start, tokens[i].end, f"{glued.canonical} ji"))
                    count += 1
                i += 1
                continue
            alias, length = found
            last = i + length - 1
            following = tokens[last + 1] if last + 1 < len(tokens) else None
            honorific = (following is not None and _attached(tokens, last, last + 1)
                         and following.key in HONORIFICS)
            if honorific and not alias.name and _idiom_follows(tokens, last + 1):
                honorific = False   # "ज्ञान जी जान से": the जी belongs to the idiom
            if not (alias.name or honorific):
                i += 1   # an ordinary Hindi word with no honorific after it: left exactly as said
                continue
            original = text[tokens[i].start:tokens[last].end]
            if original == alias.canonical:
                i += length
                continue
            edits.append((tokens[i].start, tokens[last].end, alias.canonical))
            count += 1
            if honorific:
                edits.append((following.start, following.end, HONORIFICS[following.key]))
                i = last + 2
            else:
                i += length
        if not edits:
            return text, 0
        out: list[str] = []
        cursor = 0
        for start, end, replacement in edits:
            out.append(text[cursor:start])
            out.append(replacement)
            cursor = end
        out.append(text[cursor:])
        return "".join(out), count


def _gap_is_space(gap: str) -> bool:
    return bool(gap) and all(ch in _HSPACE for ch in gap)


def _attached(tokens: list[_Token], a: int, b: int) -> bool:
    """True when tokens a and b are neighbours separated only by spaces or tabs."""
    return b == a + 1 and _gap_is_space(tokens[b].gap)


# Characters that glue a word to its neighbour into one compound (`in-cloud`, `cloud/code`).
_JOINERS = "-\u2010\u2011\u2012\u2013_/"


def _context_ok(text: str, tokens: list[_Token], first: int, last: int, alias: _Alias) -> bool:
    """A context-limited alias is rewritten only when the next word is in `alias.before` or the
    previous word is in `alias.after` (either one suffices), the neighbour being separated from
    it by plain spaces or tabs only: a comma, a full stop, a quote or a newline between them
    breaks the context ("I use cloud. Code is" is not "cloud code"). An alias glued to its
    neighbour by a hyphen (also U+2010, the non-breaking hyphen U+2011, the figure dash U+2012 and
    the en dash U+2013), an underscore or a slash (`in-cloud code`) is part of a compound and is
    left alone."""
    start, end = tokens[first].start, tokens[last].end
    if (start > 0 and text[start - 1] in _JOINERS) or (end < len(text) and text[end] in _JOINERS):
        return False
    if (alias.before and last + 1 < len(tokens) and _attached(tokens, last, last + 1)
            and tokens[last + 1].key in alias.before):
        return True
    return bool(alias.after and first > 0 and _attached(tokens, first - 1, first)
                and tokens[first - 1].key in alias.after)


def _idiom_follows(tokens: list[_Token], honorific: int) -> bool:
    """True when the token after the honorific at `honorific` (attached to it by plain space)
    is one of JI_IDIOM_NEXT. For a glued honorific pass the glued token's own index."""
    nxt = honorific + 1
    return (nxt < len(tokens) and _attached(tokens, honorific, nxt)
            and tokens[nxt].key in JI_IDIOM_NEXT)


def load_name_corrector(path: Path) -> NameCorrector:
    return NameCorrector.from_path(path)
