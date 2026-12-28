"""One Devanagari word into Roman script by rule, the way people type Hindi in chat.

No diacritics, plain ASCII letters only. The word is read into units (a consonant with its vowel,
or a vowel on its own), the inherent vowel is dropped where speakers drop it, and each unit is
spelled the way Hinglish chat spells it: "milte", not "milate"; "kehna", not "kahna"; "baat" with
a long vowel in a closed syllable, "khana" with a short one in an open syllable.

The inherent vowel (schwa) rules, after the usual account of schwa deletion in Hindi:

- It goes at the end of a word ("kal", "ghar"), except in a one-letter word ("na") and after a
  cluster that ends in र or य ("mitra", "satya").
- Inside a word it goes when one consonant stands between it and a vowel on each side (VC_CV),
  read from right to left, so two in a row never both go ("samajhna", "badalna").
- It never goes from the first letter of a word, or from a letter that carries a nasal mark.

`romanize` returns None for any character it does not know, so the caller can keep the text as it
was rather than guess. Pure: no I/O, no state, nothing logged.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Each consonant letter and its Roman spelling.
CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n", "ऩ": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ऱ": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
NUKTA = "़"
# A consonant with a nukta. `parse` reads the word in NFC, which always writes these as the letter
# followed by the nukta sign (the one-character forms U+0958 to U+095F never survive NFC). NFC
# writes न and र with a nukta as the single letters ऩ and ऱ, which CONSONANTS lists.
NUKTA_FORMS = {
    "क": "k", "ख": "kh", "ग": "g", "ज": "z", "ड": "d", "ढ": "dh", "फ": "f", "य": "y",
    "ल": "l",
}
LABIALS = frozenset("पफबभम")

# Vowel names. A is the inherent vowel; O and E are the English vowels of ऑ and ऍ.
A, AA, I, II, U, UU, RI, LI, E, AI, O, AU, EO, EE = (
    "a", "aa", "i", "ii", "u", "uu", "ri", "li", "e", "ai", "o", "au", "O", "E")

VOWEL_SIGNS = {
    "ा": AA, "ि": I, "ी": II, "ु": U, "ू": UU,
    "ृ": RI, "ॄ": RI, "ॢ": LI, "ॣ": LI,
    "ॅ": EE, "ॆ": E, "े": E, "ै": AI,
    "ॉ": EO, "ॊ": O, "ो": O, "ौ": AU,
}
INDEPENDENT_VOWELS = {
    "अ": A, "आ": AA, "इ": I, "ई": II, "उ": U, "ऊ": UU, "ऋ": RI, "ॠ": RI, "ऌ": LI, "ॡ": LI,
    "ऍ": EE, "ऎ": E, "ए": E, "ऐ": AI, "ऑ": EO, "ऒ": O, "ओ": O, "औ": AU,
}
VIRAMA = "्"
ANUSVARA, CHANDRABINDU, VISARGA = "ं", "ँ", "ः"
AVAGRAHA = "ऽ"   # marks a drawn-out vowel ("अरेऽ"): it adds no letter
OM = "ॐ"
ZERO_WIDTH = "\u200c\u200d"   # zero-width non-joiner and joiner
# The marks after a letter, and the place of each: the nukta, ा, another vowel sign, the nasal mark.
_MARKS = re.compile(f"[{NUKTA}ा-ौ{ANUSVARA}{CHANDRABINDU}]{{2,}}")
# The same vowel sign typed twice: केे is के.
_TWICE = re.compile("([ा-ौ])\\1+")
_PLACE = {NUKTA: 0, "ा": 1, ANUSVARA: 3, CHANDRABINDU: 3}
# Signs that are also typed as two, and the one the two stand for: ॅ and ं for the ँ of हाँ, ा and ॅ
# for the ॉ of कॉफी. NFC does not join them, and no word has such a pair for another reason. The
# order counts: ॅ belongs to a nasal mark before it belongs to ा, so हाॅं is हाँ, not हॉं. A half
# letter and ा are the full letter (थ्ा is थ), and ए or अ with ॅ is the English a of app, as is ॲ.
_TWO_SIGNS = {
    VIRAMA + "\u093e": "",
    "\u0945\u0902": "ँ", "\u0945\u0901": "ँ",
    "\u093e\u0945": "ॉ", "\u093e\u0947": "ो", "\u093e\u0948": "ौ",
    "\u0905\u093e": "आ", "\u0930\u094d\u0907": "ई", "\u0909\u0941": "ऊ", "\u090f\u0947": "ऐ",
    "\u0905\u0949": "ऑ", "\u0905\u094b": "ओ", "\u0905\u094c": "औ",
    "\u0906\u0945": "ऑ", "\u0906\u0947": "ओ", "\u0906\u0948": "औ",
    "\u090f\u0945": "ऍ", "\u0905\u0945": "ऍ", "\u0972": "ऍ",
}


@dataclass
class Unit:
    """A consonant with its vowel, or a vowel on its own."""
    cons: str | None          # the consonant letter (base form) or None for a vowel
    nukta: bool = False
    vowel: str | None = A     # None: a virama (half letter) or a dropped schwa
    nasal: bool = False
    visarga: bool = False
    dropped: bool = False     # the schwa was dropped by rule

    @property
    def is_h(self) -> bool:
        return self.cons == "ह"


def is_devanagari_letter(ch: str) -> bool:
    """A letter or mark of the Devanagari block, never the danda, a digit or the abbreviation
    sign. Decided by code point and Unicode category, not a regex."""
    return "ऀ" <= ch <= "ॿ" and unicodedata.category(ch)[0] in "LM"


def compose(word: str) -> str:
    """`word` in NFC and without joiners, with every mark in its place and every sign that is typed
    as two as the one they stand for (`_TWO_SIGNS`)."""
    for joiner in ZERO_WIDTH:
        word = word.replace(joiner, "")
    word = _MARKS.sub(lambda m: "".join(sorted(m[0], key=lambda c: _PLACE.get(c, 2))), word)
    word = unicodedata.normalize("NFC", word)
    for typed, sign in _TWO_SIGNS.items():
        word = word.replace(typed, sign)
    return _TWICE.sub(r"\1", word)


def parse(word: str) -> list[Unit] | None:
    """The word's units, or None when it holds a character this module does not know."""
    units: list[Unit] = []
    chars = compose(word)
    i, n = 0, len(chars)
    while i < n:
        ch = chars[i]
        last = units[-1] if units else None
        if ch in CONSONANTS:
            nukta = i + 1 < n and chars[i + 1] == NUKTA
            if nukta:
                if ch not in NUKTA_FORMS:
                    return None
                i += 1
            units.append(Unit(ch, nukta=nukta))
        elif ch in INDEPENDENT_VOWELS:
            units.append(Unit(None, vowel=INDEPENDENT_VOWELS[ch]))
        elif ch == OM:
            units.append(Unit(None, vowel=O))
            units.append(Unit("म", vowel=None))
        elif ch == VIRAMA or ch in VOWEL_SIGNS:
            # Only straight after a consonant (and its nukta): never on a vowel letter, after a
            # second vowel sign or a virama, or after a nasal mark or a visarga (कँ्, कः्).
            if (last is None or last.cons is None or last.vowel != A
                    or last.nasal or last.visarga):
                return None
            last.vowel = None if ch == VIRAMA else VOWEL_SIGNS[ch]
        elif ch in (ANUSVARA, CHANDRABINDU, VISARGA):
            if last is None or last.vowel is None:
                return None   # never on a half letter (क्ं, क्ः)
            if ch == VISARGA:
                last.visarga = True
            else:
                last.nasal = True
        elif ch == AVAGRAHA:
            pass
        else:
            return None
        i += 1
    return units or None


def _drop_last(units: list[Unit]) -> None:
    """Drop the inherent vowel at the end of a word, in place. After two consonants it is said when
    the second is र or य: चंद्र is "chandra"."""
    last = units[-1]
    if (last.cons is not None and last.vowel == A and not last.nasal and not last.visarga
            and len(units) > 1):
        cluster = units[-2].cons is not None and units[-2].vowel is None
        if not (cluster and last.cons in ("र", "य")):
            last.vowel, last.dropped = None, True


def _drop_schwas(units: list[Unit]) -> None:
    """Drop the inherent vowels speakers drop, in place (see the module docstring)."""
    n = len(units)
    _drop_last(units)
    for i in range(n - 2, 0, -1):
        u = units[i]
        if u.cons is None or u.vowel != A or u.nasal or u.visarga:
            continue
        before, after = units[i - 1], units[i + 1]
        if before.vowel is None:          # the second letter of a cluster
            continue
        if after.cons is None or after.vowel is None:   # a vowel or a cluster follows
            continue
        u.vowel, u.dropped = None, True


def _closed(units: list[Unit], i: int) -> bool:
    """True when the syllable of unit i ends in a consonant: a nasal on it, or a next letter
    with no vowel of its own (a half letter or a dropped schwa)."""
    if units[i].nasal:
        return True
    nxt = units[i + 1] if i + 1 < len(units) else None
    return nxt is not None and nxt.cons is not None and nxt.vowel is None


def _first_syllable(units: list[Unit], i: int) -> bool:
    """True when no unit before i carries a vowel: unit i is the word's first syllable."""
    return all(u.vowel is None for u in units[:i])


def _vowel(units: list[Unit], i: int) -> str:
    u = units[i]
    v = u.vowel
    n = len(units)
    final = i == n - 1
    prev = units[i - 1] if i > 0 else None
    after_vowel = u.cons is None and prev is not None and prev.vowel is not None
    nxt = units[i + 1] if i + 1 < n else None
    if v == A:
        # "kehna", "pehle", "reh", "yeh": the schwa before an h that closes the syllable.
        if (nxt is not None and nxt.is_h and nxt.vowel is None
                and (i + 1 < n - 1 or (i == 0 and n == 2))):
            return "e"
        return "a"
    if v == AA:
        if u.cons is None:
            return "a" if after_vowel else "aa"
        if final:
            if u.nasal and n > 1:
                return "a"                # "yahan", "kahan"
            return "aa" if u.nasal else "a"
        if nxt is not None and nxt.is_h:
            return "a"                    # "chahiye", "chahta"
        # Long in a closed first syllable ("baat", "aadmi", "paanch"), short elsewhere: an
        # open syllable ("khana", "batana") or a later closed one ("jawab", "somwar").
        return "aa" if _closed(units, i) and _first_syllable(units, i) else "a"
    if v == II:
        if u.cons is None:
            if after_vowel:
                return "yi" if prev.vowel == A else "i"   # "gayi", "nayi"; "bhai"
            return "ee"
        if final:
            return "i"
        if _closed(units, i) or _first_syllable(units, i):
            return "ee"                   # "teen", "sangeet"; "neela", "keemat"
        return "i"
    if v == UU:
        if u.cons is None:
            return "u" if after_vowel else "oo"
        if final:
            return "u"
        return "oo" if _closed(units, i) else "u"
    if v == E:
        if after_vowel:
            return "e" if prev.vowel in (U, UU) else "ye"   # "hue"; "gaye", "liye"
        if final and u.nasal:
            return "ei"                   # "mein", "karein", "baatein" (n follows)
        return "e"
    if v == EO:
        return "o"
    if v == EE:
        return "e"
    return {I: "i", U: "u", RI: "ri", LI: "li", AI: "ai", O: "o", AU: "au"}[v]


def _consonant(units: list[Unit], i: int) -> str:
    u = units[i]
    c = u.cons
    if u.nukta:
        return NUKTA_FORMS[c]
    nxt = units[i + 1] if i + 1 < len(units) else None
    prev = units[i - 1] if i > 0 else None
    if c == "ज" and u.vowel is None and nxt is not None and nxt.cons == "ञ":
        return "g"                        # ज्ञ is said "gy": "gyan"
    if c == "ञ" and prev is not None and prev.cons == "ज" and prev.vowel is None:
        return "y"
    if c == "च" and u.vowel is None and nxt is not None and nxt.cons in ("च", "छ") \
            and not nxt.nukta:
        return "c"                        # "baccha", "accha"
    if c == "छ" and i > 0:
        return "ch"                       # "kuch", "puchna", "accha"; "chhota" at the start
    if c == "फ" and i > 0:
        return "f"                        # "safar", "daftar"; "phir" at the start
    if c == "व":
        if prev is not None and prev.cons is not None and prev.vowel is None:
            return "w"                    # "swagat", "vishwas", "dwara"
        if u.vowel == AA:
            return "w"                    # "wala", "hawa", "jawab"
        if i == 0 and u.vowel in (A, O, AI, AU):
            return "w"                    # "wo", "waqt", "warna", "waise"
        return "v"
    return CONSONANTS[c]


def _nasal(units: list[Unit], i: int) -> str:
    nxt = units[i + 1] if i + 1 < len(units) else None
    if nxt is not None and nxt.cons in LABIALS and not nxt.nukta:
        return "m"                        # "sambhal", "champa"
    return "n"


def romanize(word: str) -> str | None:
    """`word` (Devanagari letters and marks only) in lower-case Roman script, or None when it
    holds a character this module does not know."""
    units = parse(word)
    if units is None:
        return None
    _drop_schwas(units)
    return _write(units)


def unwritten(word: str) -> tuple[str, str] | None:
    """`word` with none and with all of the vowels between two consonants that Hindi doesn't write:
    जिगनेश is "jignesh" and "jiganesh". The half letter of शर्त says that there is no vowel, so it
    is "shrt" and "shart", never "sharat". None when `romanize` has none."""
    units = parse(word)
    if units is None:
        return None
    _drop_last(units)
    most = _write(units)
    for u, after in zip(units, units[1:]):
        if u.cons is not None and u.vowel == A and not u.nasal and after.cons is not None:
            u.vowel = None
    least = _write(units)
    return None if least is None or most is None else (least, most)


def _write(units: list[Unit]) -> str | None:
    out: list[str] = []
    n = len(units)
    for i, u in enumerate(units):
        if u.cons is not None:
            out.append(_consonant(units, i))
        if u.vowel is not None:
            out.append(_vowel(units, i))
        if u.nasal and u.vowel is not None:
            out.append(_nasal(units, i))
        if u.visarga and i == n - 1:
            out.append("h")               # "atah"; before a consonant it is not written
    text = "".join(out)
    return text if text.isascii() and text.isalpha() else None
