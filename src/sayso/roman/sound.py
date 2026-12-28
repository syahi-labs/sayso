"""How a word sounds, for a name that the Dictionary has in English letters and the speech model
wrote in Hindi ones: सागर and Sagar, मीरा and Meera are one word (names.py puts the name there).

Both are brought to one form. The Hindi word goes through the converter (`convert.spell`), and then
the ways people spell one sound count as one, in the name too: Meera and Mira, Pooja and Puja,
Saxena and Saksena, Rao and Rav. A name may be written in ways the converter never uses (`also`):
Karthik is कार्तिक, Sonia is सोनिया, Rahman is रहमान. A vowel that Hindi doesn't write may be in the
name or not (`may_be`): Koramangala has two that कोरमंगला does not show. In a word with fewer than
three consonants there would be too little left to tell it from others, so there the form has to be
the same.

Letters are no word. AI is not said the way it is written, so ऐ, which only reads like it, is not
AI, and ईद is no ID. Their form is the capitals, which no sound has, and the Hindi word for them is
the names of the letters: केपीआई is KPI (`Heard.letters`).

Pure: no I/O, nothing kept between calls but the lists of everyday words."""
from __future__ import annotations

import functools
import re
from typing import Iterable

from . import everyday, rules
from .convert import english_words, fold, read_typed, spell
from .words import HINDI, NEVER_ENGLISH

_CONSONANTS = "bcdfghjklmnprstvy"
# Spellings of one sound, read in this order: Saxena, Rakshit; Nicky, Pharhan, Meera, Pooja; Wadia,
# Zoya, Qadir; Pandey, Rao, Reddy; सिंह, which is Singh.
_ONE_SOUND = tuple((re.compile(written), said) for written, said in (
    ("x", "ks"), ("ksh", "ks"), ("ck", "k"), ("ph", "f"), ("ee", "i"), ("oo", "u"), ("w", "v"),
    ("z", "j"), ("q", "k"), (r"([a-z])\1+", r"\1"), ("ey$", "e"), ("ao$", "av"),
    (f"(?<=[{_CONSONANTS}])y$", "i"), ("inh$", "ingh")))
# How a name may be written besides, where the converter writes a Hindi word one way only: Karthik
# (कार्तिक), Jaideep (जयदीप), Sourabh (सौरभ), Rahman (रहमान), Sonia (सोनिया), Srinivas (श्रीनिवास) and
# Omkar (ओंकार).
_ALSO = tuple((re.compile(written), said) for written, said in (
    ("th", "t"), (f"ai(?=[{_CONSONANTS}])", "ay"), ("ou", "au"), (f"ah(?=[{_CONSONANTS}])", "eh"),
    ("i(?=[aeou])", "iy"), ("^sri", "shri"), ("mk", "nk")))
_SHORT_A = re.compile(f"(?<=[{_CONSONANTS}])a(?=[{_CONSONANTS}])")
# An h that only belongs to the consonant before it: sh, kh and th are one consonant.
_VOWEL_OR_BREATH = re.compile("[aeiou]|(?<=[bcdgjkpst])h")
MIN_CONSONANTS = 3
# A Dictionary word in capitals with no more letters than this is an abbreviation: GST, NASA.
MAX_LETTERS = 4
# What the letters are called, A to Z, one of them in more than one way.
_LETTERS = {fold(said): letter for letter, names in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (
    "ए बी सी डी ई एफ जी एच आई जे के एल एम एन ओ पी क्यू आर एस टी यू वी डब्ल्यू/डब्लू/डबल्यू एक्स "
    "वाई/वाय जेड").split()) for said in names.split("/")}
# Some of them that are words as well: "चाय पी आई", "माता जी के घर", "ए जी, सुनो", "चाय पी के आई".
ALSO_WORDS = re.compile("[CEGIKOP]{2}|AG|PKI")
# One of them, and no vowel sign after it: एसी is AC, no S.
_LETTER = re.compile(f"(?:{'|'.join(sorted(_LETTERS, key=len, reverse=True))})(?![\u093a-\u094f])")
# A name in English letters. One with a digit or another sign is not said as it is written.
_NAME = re.compile(r"[A-Za-z]+(?:[ .'-]+[A-Za-z]+)*\.?")


def sound(roman: str) -> str:
    """The form in which two spellings of one sound are the same. Capitals only are letters, and
    stay (the converter writes nothing else that way)."""
    if roman.isupper():
        return roman
    roman = roman.lower()
    for written, said in _ONE_SOUND:
        roman = written.sub(said, roman)
    return roman


def also(name: str) -> list[str]:
    """The other forms a name may have in Hindi letters, besides that of `of_name`: what is written
    in capitals only may be said letter by letter, however long it is (ICICI). A word in small
    letters is no name and is spelled in one way: "fair" is not फायर."""
    forms = [of_name(name)]
    for written, said in _ALSO if name[:1].isupper() else ():
        forms += [new for f in forms if (new := written.sub(said, f)) != f]
    return forms[1:] + [name] * (name.isalpha() and name.isupper())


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
        self._key = _key(word)
        self.everyday, self.small = _kind(self._key)

    @functools.cached_property
    def roman(self) -> str:
        """Its spelling in Roman script, or "" when it has none."""
        return spell(self.word) or ""

    @functools.cached_property
    def letters(self) -> str:
        """The abbreviation whose letters it names, "KPI" for केपीआई, or ""."""
        named = _LETTER.findall(self._key)
        return "".join(map(_LETTERS.get, named)) if "".join(named) == self._key else ""

    @functools.cached_property
    def sound(self) -> str:
        return self.letters if len(self.letters) > 1 else sound(self.roman)


def loose(word: str) -> str:
    """How a word of either script sounds, in one form for all the ways a name may be written, or
    "" when it cannot be told. For History, which lays a word that was heard beside the one that was
    pasted; to find a name in ordinary text it would be too loose."""
    form = Heard(word).sound.lower() if in_hindi(word) else sound(word.lower())
    for written, said in _ALSO:
        form = written.sub(said, form)
    return _SHORT_A.sub("", form)


def _key(word: str) -> str:
    return fold(read_typed(word))


@functools.lru_cache(maxsize=1)
def _lists() -> tuple[frozenset[str], frozenset[str]]:
    """The everyday words and the small ones among them, built once on first use."""
    known = [word for line in HINDI.strip().splitlines() for word in line.split()[1:]]
    return (everyday.everyday_words(fold, (*known, *NEVER_ENGLISH)),
            everyday.keys(fold, everyday.SMALL))


@functools.lru_cache(maxsize=1)
def _phrases() -> tuple[frozenset[str], frozenset[str], dict]:
    """The gods, what stands beside them where no person is meant, and the fixed phrases."""
    gods = everyday.keys(fold, everyday.GODS)
    return (gods, gods | everyday.keys(fold, everyday.WORSHIP),
            everyday.phrases(fold, lambda name: Heard(name).sound))


def names_nobody(words: list[str], before: str, after: list[str], person: bool) -> bool:
    """True when these Hindi words name no person between the one `before` them and the two
    `after`: in a greeting or a festival (हे राम, सिया राम, राम नवमी) and in a fixed phrase (हार्दिक
    बधाई). `person`: the one before them is somebody's name."""
    gods, worship, phrases = _phrases()
    keys, said, coming = [_key(w) for w in words], _key(before), [_key(w) for w in after]
    beside = coming[:1] if person else [said, *coming[:1]]
    if gods.issuperset(keys) and not worship.isdisjoint(beside):
        return True
    left, right = phrases.get(Heard("".join(words)).sound, ((), ()))
    return said in left or any(" ".join(coming[:n]) in right for n in (1, 2))


def _kind(key: str) -> tuple[bool, bool]:
    """Whether the word with this key is an everyday word, and whether a small one. One letter alone
    (क) is both."""
    words, small = _lists()
    return key in words or len(key) < 2, key in small or len(key) < 2


def is_everyday(word: str) -> bool:
    return _kind(_key(word))[0]


def load() -> None:
    """Build the lists and tables now, so that the first dictation does not wait for them."""
    Heard("हाँ").roman
    _phrases()
