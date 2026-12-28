"""How a word sounds, for a name that the Dictionary has in English letters and the speech model
wrote in Hindi ones: सागर and Sagar, मीरा and Meera are one word (names.py puts the name there).

Both are brought to one form. The Hindi word goes through the converter (`convert.spell`), and then
the ways people spell one sound count as one, in the name too: Meera and Mira, Pooja and Puja,
Farhan and Pharhan, Saxena and Saksena, Reddy and Reddi. A vowel that Hindi doesn't write may be in
the name or not (`may_be`): Koramangala has two that कोरमंगला does not show. In a word with fewer
than three consonants there would be too little left to tell it from others, so there the form has
to be the same.

Letters are no word. AI is not said the way it is written, so ऐ, which only reads like it, is not
AI, and ईद is no ID. The converter knows many of them (एआई, आईडी) and writes them in capitals: that
is their form, and no sound has one like it.

Pure: no I/O, nothing kept between calls but the lists of everyday words."""
from __future__ import annotations

import functools
import re
from typing import Iterable

from . import everyday, rules
from .convert import english_words, fold, read_typed, spell
from .words import HINDI, NEVER_ENGLISH

# Spellings of one sound, read in this order.
_ONE_SOUND = (("x", "ks"), ("ksh", "ks"), ("chh", "ch"), ("ck", "k"), ("ph", "f"), ("aa", "a"),
              ("ee", "i"), ("ii", "i"), ("oo", "u"), ("uu", "u"), ("w", "v"), ("z", "j"),
              ("q", "k"))
_TWICE = re.compile(r"([a-z])\1+")
_CONSONANTS = "bcdfghjklmnprstvy"
_LAST_Y = re.compile("(?<=[bcdfghjklmnprstv])y$")
_SHORT_A = re.compile(f"(?<=[{_CONSONANTS}])a(?=[{_CONSONANTS}])")
# An h that only belongs to the consonant before it: sh, kh and th are one consonant.
_VOWEL_OR_BREATH = re.compile("[aeiou]|(?<=[bcdgjkpst])h")
MIN_CONSONANTS = 3
# A Dictionary word in capitals with no more letters than this is an abbreviation: GST, NASA.
MAX_LETTERS = 4
# A name in English letters. One with a digit or another sign is not said as it is written.
_NAME = re.compile(r"[A-Za-z]+(?:[ .'-]+[A-Za-z]+)*\.?")


def sound(roman: str) -> str:
    """The form in which two spellings of one sound are the same. Capitals only are letters, and
    stay (the converter writes nothing else that way)."""
    if roman.isupper():
        return roman
    roman = roman.lower()
    for written, said in _ONE_SOUND:
        roman = roman.replace(written, said)
    roman = _LAST_Y.sub("i", _TWICE.sub(r"\1", roman))
    return roman[:-1] + "gh" if roman.endswith("inh") else roman   # सिंह is Singh


def bare(form: str) -> str:
    """`form` (of `sound`) without each a between two consonants, or "" when it has too few
    consonants for that. Names are looked up by this first, and then `may_be` decides."""
    if len(_VOWEL_OR_BREATH.sub("", form)) < MIN_CONSONANTS:
        return ""
    return _SHORT_A.sub("", form)


def _places(form: str) -> tuple[str, set[int]]:
    """`form` without each a between two consonants, and where they stood in what is left."""
    out, places, cursor = "", set(), 0
    for a in _SHORT_A.finditer(form):
        out += form[cursor:a.start()]
        places.add(len(out))
        cursor = a.end()
    return out + form[cursor:], places


def may_be(word: str, form: str) -> bool:
    """True when the Hindi `word` can be the name with this form (`of_name`): the two differ only in
    vowels that Hindi doesn't write. शर्त is not Sharat, which has a vowel where शर्त has a half
    letter, and बहाल is not Bahl, which has none where बहाल has its ा."""
    both = rules.unwritten(read_typed(word))
    if both is None:
        return False
    (least, must), (most, can), (name, has) = (_places(f) for f in (*map(sound, both), form))
    return least == most == name and must <= has <= can


def together(forms: Iterable[str]) -> str:
    """The form of words said as one: राम पुर is Rampur."""
    out = ""
    for form in forms:
        out += form[1:] if out[-1:] == form[:1] else form
    return out


def of_name(name: str) -> str:
    """The form of a Dictionary word in English letters, or "" when it cannot be told."""
    if not _NAME.fullmatch(name):
        return ""
    return together(word.upper() if _is_letters(word) else sound(word.lower())
                    for word in re.findall("[A-Za-z]+", name))


@functools.lru_cache(maxsize=1)
def _abbreviations() -> frozenset[str]:
    """What the converter writes in capitals only: GST, AI, SIM."""
    return frozenset(word for word in english_words() if word.isupper())


def _is_letters(word: str) -> bool:
    """True for an abbreviation in the Dictionary, also one the converter knows in small letters."""
    return (word.isupper() and len(word) <= MAX_LETTERS) or word.upper() in _abbreviations()


def in_hindi(word: str) -> bool:
    """True when `word` has only Hindi letters and marks."""
    return all(map(rules.is_devanagari_letter, word))


class Heard:
    """One Hindi word of a dictation: what it sounds like, and whether it is an everyday word."""

    def __init__(self, word: str) -> None:
        self.word = word
        self.everyday, self.small = _kind(word)

    @functools.cached_property
    def roman(self) -> str:
        """Its spelling in Roman script, or "" when it has none."""
        return spell(self.word) or ""

    @functools.cached_property
    def sound(self) -> str:
        return sound(self.roman)


def _key(word: str) -> str:
    return fold(read_typed(word))


@functools.lru_cache(maxsize=1)
def _lists() -> tuple[frozenset[str], frozenset[str]]:
    """The everyday words and the small ones among them, built once on first use."""
    known = [word for line in HINDI.strip().splitlines() for word in line.split()[1:]]
    return everyday.everyday_words(fold, (*known, *NEVER_ENGLISH)), everyday.small_words(fold)


def _kind(word: str) -> tuple[bool, bool]:
    """Whether `word` is an everyday word, and whether a small one. One letter alone (क) is both."""
    words, small = _lists()
    key = _key(word)
    return key in words or len(key) < 2, key in small or len(key) < 2


def is_everyday(word: str) -> bool:
    return _kind(word)[0]


def load() -> None:
    """Build the lists and tables now, so that the first dictation does not wait for them."""
    Heard("हाँ").roman
