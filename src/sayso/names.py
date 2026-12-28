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

After the alias lines comes a rule that needs none: a Dictionary word in English letters is the
same word when it is heard in Hindi ones, so with "Sagar" listed सागर becomes Sagar (`_by_sound`,
with the sounds in roman/sound.py). Two or three words together can be one name too (राम पुर,
Rampur). What it leaves as it was said:

- an everyday word that sounds like the name (रही and Rahi), unless जी follows it directly
  (roman/everyday.py; "नाना जी" is a grandfather all the same), and a name written apart that
  ordinary words could be too;
- a word the Dictionary has in Hindi letters, on either side of a line: that line says how the
  person wants it;
- a word that sounds like two names of the Dictionary, or like letters in it: ईद is no ID;
- a word that names nobody where it stands: in a greeting or a festival of the gods ("जय श्री राम",
  "राम नवमी") and in a fixed phrase ("हार्दिक शुभकामनाएँ", "पूर्व संध्या");
- a piece of a longer word (सागरको) or of a compound (सागर-तट), an address, and code;
- every word where the clean-up mode is `hindi`, which asks for all of them in Devanagari.

Devanagari is never matched with `\\w` or `\\b`: tokens are cut by Unicode category, and text
between tokens (spaces, punctuation, the danda) is copied through byte for byte.

Pure: no I/O apart from `from_path`, no state between calls, no text or name ever logged.
"""
from __future__ import annotations

import functools
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

from .roman import sound
from .roman.convert import copied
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
# A name in Hindi letters is looked for in this many words together at most: राम पुर, Rampur. An
# abbreviation whose letters are said one by one (एच डी एफ सी) may be longer.
MAX_WORDS, MAX_SPELLED = 3, 6
# Whom जी makes no name of: "नाना जी" is a grandfather, not somebody called Nana.
FAMILY = frozenset("नाना नानी दादा दादी मामा मामी काका काकी चाचा चाची बाबा बाबू पंडित गुरु माता "
                   "पिता".split())
# Names that end in जी themselves: शिवाजी is Shivaji, not "Shiva ji".
JI_IN_NAME = frozenset({"शिवाजी", "संभाजी", "बालाजी"})
# The title that is written with a full stop and belongs to the name after it: "डॉ. मेहता".
TITLE = "डॉ"
_VIRAMA = "\u094d"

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
    def __init__(self, entries: tuple[VocabEntry, ...] = (), kept: tuple[str, ...] = (),
                 either_script: Callable[[], tuple[str, ...]] = tuple) -> None:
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
        # The words in English letters that are the same word in Hindi ones
        # (Vocabulary.either_script), by how they sound. None: two of them sound the same. The
        # second finds a name without its a's between consonants, all the names that share the rest.
        self._sounds: dict[str, str | None] = {}
        self._bare_sounds: dict[str, list[str]] = {}
        # How many words the names of more than one word have, those with a capital on each.
        self._full_names: set[int] = set()
        # The forms of a name with th that only a त may have: कार्तिक is Karthik, सेट is no Seth.
        self._soft: set[str] = set()
        try:
            self._compile_sounds(either_script())
        except Exception:  # noqa: BLE001 - a bug here must never cost the alias lines, or the start
            self._sounds, self._bare_sounds = {}, {}

    # ---- construction -----------------------------------------------------------------------

    @classmethod
    def from_vocabulary(cls, vocabulary: Vocabulary) -> "NameCorrector":
        corrector = cls(vocabulary.entries, vocabulary.kept_in_devanagari(),
                        vocabulary.either_script)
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

    def _compile_sounds(self, words: tuple[str, ...]) -> None:
        self._full_names = {len(word.split()) for word in words if _capitals(word)} - {1}
        problems = []
        first: dict[str, str] = {}   # the first name with each form
        for word in words:
            form = sound.of_name(word)
            forms = [f for f in dict.fromkeys((form, *sound.also(word))) if f]
            twin = next((first[f] for f in forms if f in first and f not in self._settled), None)
            if twin is not None:
                problems.append(f"{word} sounds the same as {twin}: a Hindi spelling that may be "
                                f"either one stays as it was heard, until an alias line says "
                                f"which one it is")
            for other in forms:
                self._sounds[other] = None if other in first else word
                first.setdefault(other, word)
                if "th" in form and "th" not in other:
                    self._soft.add(other)
        for form in self._sounds:
            if key := sound.bare(form):
                self._bare_sounds.setdefault(key, []).append(form)
        self.problems += tuple(problems)
        if self._sounds:
            sound.load()

    @functools.cached_property
    def _settled(self) -> frozenset[str]:
        """The sounds an alias line has settled: "@Mira = मीरा" says who मीरा is."""
        return frozenset(sound.together(sound.Heard(key).sound for key in keys)
                         for keys in self._exact if all(map(sound.in_hindi, keys)))

    # ---- inspection -------------------------------------------------------------------------

    def __bool__(self) -> bool:
        return bool(self._exact or self._sounds)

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
        for length in range(run, 0, -1):
            alias = self._alias_of(tokens[i:i + length])
            if alias is not None and self._in_context(text, tokens, i, i + length - 1, alias):
                return alias, length
        return None

    def _alias_of(self, window: list[_Token]) -> _Alias | None:
        """The alias that these words are, whatever stands around them."""
        if len(window) == 1:
            return self._lookup_one(window[0])
        return (self._exact.get(tuple(t.key for t in window))
                or self._loose.get(tuple(skeleton(t.text) for t in window)))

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

    def correct(self, text: str, *, either_script: bool = True) -> tuple[str, int]:
        """(corrected text, number of names corrected). The text is returned as it came when
        nothing matched; the count never includes an honorific. `either_script` False leaves out
        `_by_sound`: only the alias lines count."""
        if not text or not self:
            return text, 0
        tokens = _tokenize(text)
        edits, count, taken = self._by_alias(text, tokens)
        if either_script and self._sounds:
            try:
                more, found = self._by_sound(text, tokens, taken)
            except Exception:  # noqa: BLE001 - a bug here must never cost a dictation its text
                more, found = [], 0
            edits, count = sorted(edits + more), count + found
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

    def _by_alias(self, text: str,
                  tokens: list[_Token]) -> tuple[list[tuple[int, int, str]], int, set[int]]:
        """What the alias lines change: (start, end, replacement), how many names, and the tokens
        that are done with."""
        edits: list[tuple[int, int, str]] = []
        taken: set[int] = set()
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
                    taken.add(i)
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
            taken.update(range(i, last + 1 + honorific))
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
        return edits, count, taken

    # ---- the same word in Hindi letters -------------------------------------------------------

    def _by_sound(self, text: str, tokens: list[_Token],
                  taken: set[int]) -> tuple[list[tuple[int, int, str]], int]:
        """What a Dictionary word in English letters changes, where it stands in Hindi ones: (start,
        end, replacement) and how many names. `taken`: the tokens an alias line has seen to."""
        hindi = [i not in taken and sound.in_hindi(t.text) for i, t in enumerate(tokens)]
        if not any(hindi):
            return [], 0
        left = copied(text, self.devanagari_words)
        hindi = [yes and not any(left[t.start:t.end]) and not _in_compound(text, t.start, t.end)
                 for yes, t in zip(hindi, tokens)]
        memo: dict[str, sound.Heard] = {}   # for this text only

        def heard(token: _Token) -> sound.Heard:
            return memo.get(token.text) or memo.setdefault(token.text, sound.Heard(token.text))

        edits: list[tuple[int, int, str]] = []
        count = i = 0
        while i < len(tokens):
            spelled = self._spelled_out(tokens, i, hindi, heard)
            if spelled is not None and not _in_set_phrase(tokens, i, spelled[1], edits):
                name, last = spelled
                edits.append((tokens[i].start, tokens[last].end, name))
                count += 1
                i = last + 1
                continue
            run = 0
            while (run < MAX_WORDS and i + run < len(tokens) and hindi[i + run]
                   and (not run or _attached(tokens, i + run - 1, i + run)
                        or _after_title(tokens, i + run))):
                run += 1
            for length in range(run, 0, -1):
                last = i + length - 1
                after = tokens[last + 1] if last + 1 < len(tokens) else None
                # Not the जी of "सागर जी एस टी भरो": that one is the first letter of GST.
                ji = (after is not None and after.key in HONORIFICS and last + 1 not in taken
                      and _attached(tokens, last, last + 1) and not any(left[after.start:after.end])
                      and not _in_compound(text, after.start, after.end)
                      and not _idiom_follows(tokens, last + 1)
                      and self._spelled_out(tokens, last + 1, hindi, heard) is None)
                name = self._name_of(tokens[i:last + 1], heard, ji)
                if name is not None and not _in_set_phrase(tokens, i, last, edits):
                    edits.append((tokens[i].start, tokens[last].end, name))
                    if ji:
                        edits.append((after.start, after.end, HONORIFICS[after.key]))
                    count += 1
                    i = last + 1 + ji
                    break
            else:
                name = self._name_with_ji(tokens, i, heard) if run else None
                if name is not None:
                    edits.append((tokens[i].start, tokens[i].end, f"{name} ji"))
                    count += 1
                i += 1
        return edits, count

    def _spelled_out(self, tokens: list[_Token], i: int, hindi: list[bool],
                     heard) -> tuple[str, int] | None:
        """The abbreviation whose letters stand apart from token i on, and its last token: "जी एस
        टी" is GST. Only as a whole: यू पी आई is no UP, सी सी टी वी no TV. A के or जी right beside
        it is the word, not the letter: "डी एम के पास"."""
        def letters(k: int) -> str:
            return heard(tokens[k]).letters if 0 <= k < len(tokens) and hindi[k] else ""

        def one_more(k: int, beside: int) -> bool:
            return (letters(k) != "" and tokens[k].key not in ("के", "जी")
                    and _attached(tokens, min(k, beside), max(k, beside)))

        if not letters(i) or one_more(i - 1, i):
            return None
        found, form = None, ""
        for last in range(i, min(i + MAX_SPELLED, len(tokens))):
            if not letters(last) or (last > i and not _attached(tokens, last - 1, last)):
                break
            form += letters(last)
            name = self._sounds.get(form)
            if (name and last > i and not one_more(last + 1, last)
                    and not sound.ALSO_WORDS.fullmatch(form)):
                found = name, last
        return found

    def _name_of(self, window: list[_Token], heard, ji: bool) -> str | None:
        """The Dictionary word these Hindi words are, or None. `ji`: जी comes right after them."""
        words = list(map(heard, window))
        everyday = [word.everyday for word in words]
        # Everyday words only: one is a name with जी after it, several when the Dictionary has a
        # name of as many words, each with its capital (आशा रानी, Asha Rani). None of the small
        # ones ever is ("हाँ जी" is a yes).
        ordinary, small = all(everyday), any(word.small for word in words)
        person = (ji and window[0].key not in FAMILY if len(words) == 1
                  else len(words) in self._full_names)
        if ordinary and (small or not person):
            return None
        said = "".join(word.roman for word in words)
        if not all(word.roman for word in words):
            return None
        name = self._sounding_like("".join(word.word for word in words),
                                   sound.together(word.sound for word in words))
        if name is None or ("z" in said and "z" not in name.casefold()):   # राज़ is not Raj
            return None
        if len(words) > 1:
            if len(name.split()) == len(words):
                if ordinary and not _capitals(name):
                    return None
            # One name written apart. Ordinary words can look the same: "कृति का" is no Kritika,
            # "मनीष आ गया" no Manisha. Only the first piece may be an everyday word (हर प्रीत), or
            # the नगर of a place (इंदिरा नगर).
            elif (small or any(word.everyday and word.word != "नगर" for word in words[1:])
                  or sound.is_everyday("".join(w.word for w in words))):
                return None
        return None if self._alias_of(window) is not None else name

    def _sounding_like(self, word: str, form: str) -> str | None:
        """The one Dictionary word that sounds like the Hindi `word`, whose form is `form`."""
        soft = self._soft if "ट" in word else ()
        if form in self._sounds:
            return None if form in soft else self._sounds[form]
        near = {self._sounds[f] for f in self._bare_sounds.get(sound.bare(form), ())
                if f not in soft and sound.may_be(word, f)}
        return near.pop() if len(near) == 1 else None

    def _name_with_ji(self, tokens: list[_Token], i: int, heard) -> str | None:
        """The name in a word with जी written on it (सागरजी), or None."""
        token = tokens[i]
        stem = token.text.removesuffix("जी")
        if (stem in ("", token.text) or stem.endswith(_VIRAMA) or token.key in JI_IN_NAME
                or heard(token).everyday or _idiom_follows(tokens, i)):
            return None
        return self._name_of([token._replace(text=stem, key=_key(stem))], heard, True)


def _gap_is_space(gap: str) -> bool:
    return bool(gap) and all(ch in _HSPACE for ch in gap)


def _attached(tokens: list[_Token], a: int, b: int) -> bool:
    """True when tokens a and b are neighbours separated only by spaces or tabs."""
    return b == a + 1 and _gap_is_space(tokens[b].gap)


# Characters that glue a word to its neighbour into one compound (`in-cloud`, `cloud/code`).
_JOINERS = "-\u2010\u2011\u2012\u2013_/"


def _after_title(tokens: list[_Token], i: int) -> bool:
    """True when token i stands after the full stop of a title: "डॉ. मेहता"."""
    return (tokens[i - 1].key == TITLE and tokens[i].gap[:1] == "."
            and _gap_is_space(tokens[i].gap[1:]))


def _in_set_phrase(tokens: list[_Token], first: int, last: int,
                   edits: list[tuple[int, int, str]]) -> bool:
    """True when tokens first to last name nobody because of the words around them: "जय श्री राम",
    "राम नवमी", "हार्दिक शुभकामनाएँ" (`sound.names_nobody`). `edits`: the names put right so far.
    One of them is no worship to the next: in "वंदना सिया को बुलाओ" both are people."""
    start = first
    while start and _attached(tokens, start - 1, start):
        start -= 1
        if tokens[start].key != "श्री":
            break
    before = tokens[start].text if start < first else ""
    after: list[str] = []
    for i in range(last + 1, min(last + 3, len(tokens))):
        if not _attached(tokens, i - 1, i):
            break
        after.append(tokens[i].text)
    person = bool(edits) and edits[-1][1] == tokens[start].end
    return sound.names_nobody([t.text for t in tokens[first:last + 1]], before, after, person)


def _capitals(name: str) -> bool:
    return all(part[0].isupper() for part in name.split())


def _in_compound(text: str, start: int, end: int) -> bool:
    """True when a joiner glues this part of the text to its neighbour."""
    return ((start > 0 and text[start - 1] in _JOINERS)
            or (end < len(text) and text[end] in _JOINERS))


def _context_ok(text: str, tokens: list[_Token], first: int, last: int, alias: _Alias) -> bool:
    """A context-limited alias is rewritten only when the next word is in `alias.before` or the
    previous word is in `alias.after` (either one suffices), the neighbour being separated from
    it by plain spaces or tabs only: a comma, a full stop, a quote or a newline between them
    breaks the context ("I use cloud. Code is" is not "cloud code"). An alias glued to its
    neighbour by a hyphen (also U+2010, the non-breaking hyphen U+2011, the figure dash U+2012 and
    the en dash U+2013), an underscore or a slash (`in-cloud code`) is part of a compound and is
    left alone."""
    if _in_compound(text, tokens[first].start, tokens[last].end):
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
