"""What clean-up did to the words of a dictation, worked out from the two texts History keeps: what
was pasted, and what was heard. Pure: nothing is saved for it, and nothing is logged.

Clean-up that only takes words out leaves the others in their order. So the two texts are read
side by side, and a heard word that is not the next one in the pasted text was taken out. A word
said twice and kept once was taken out once.

Set aside, because none of it is a change of words:

- capitals, and the marks around a word or inside it (don't and dont, p.m. and pm);
- where the spaces are (web site and website, "ok.Then" and "Ok. Then");
- script: a Hindi word in Roman script is the word it was in Devanagari (`to_roman`, the step that
  writes it), and so is a name the Dictionary spells in its own way (`sound.loose`): मीरा and Mira,
  जी एस टी and GST.
  Two words that are both in Devanagari must be spelled the same: कि and की are one word in Roman
  script only. So must two that are both in English letters: off is not of.

A number is compared as it is written, with its point, minus, percent and currency sign, but without
the commas that only group its digits (1,000 and 1,00,000). It never runs together with the number
after it."""
from __future__ import annotations

import re
import unicodedata
from operator import attrgetter

from .names import MAX_SPELLED
from .roman import sound, to_roman

# Devanagari letters and signs, with the two joiners, which have no sound. Not the dandas, the
# abbreviation sign or the digits.
_DEVA = "\u0900-\u0963\u0971-\u097f\u200c\u200d"
# What stands between words: spaces, sentence marks, dashes, quotes, brackets, slashes. Signs that
# are said aloud (&, @, #, +, =) are words, or part of one.
_BETWEEN = (r"\s.,;:!?\u2026\u0964\u0965\u0970\-\u2010\u2011\u2013\u2014\u2022\u00b7"
            r"'\"\u2018\u2019\u201c\u201d\u201e\u00ab\u00bb\u2039\u203a`()\[\]{}<>/\\|*_~")
# One of these between two letters is inside a word: don't, e-mail, example.com, and/or.
_INSIDE = r"[.'\u2019\-\u2010\u2011/_]"
_OTHER = rf"[^{_BETWEEN}\d{_DEVA}]"
# A minus, a currency sign or # and a point belong to the number after them, unless a letter or a
# digit comes right before (covid-19, No.5). "5 :30" is one time, as in textnorm.
_NUMBER = (rf"(?:(?<![^\W_])(?<![{_DEVA}])[-+\u2013\u2212]?[#₹$€£]?\.?)?"
           r"\d+(?:(?:[.,/]|[ \t]*:)\d+)*(?:[ \t]*%)?")
_WORD = re.compile(rf"(?P<number>{_NUMBER})|[{_DEVA}]+(?:{_INSIDE}[{_DEVA}]+)*"
                   rf"|{_OTHER}+(?:{_INSIDE}{_OTHER}+)*")
_UNHEARD = re.compile(rf"{_INSIDE}|[\u200c\u200d]")
# A whole number in groups, the last one of three digits. Not the comma in 1,5 or 5,30.
_GROUPED = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{2,3})*,\d{3}(?!\d)")
_DIGITS = {0x0966 + digit: str(digit) for digit in range(10)}


class _Word:
    """One word as written (`text`), and as it is compared: `key`, and `roman` and `sound` once they
    are needed."""

    __slots__ = ("text", "key", "devanagari", "_roman", "_sound")

    def __init__(self, match: re.Match) -> None:
        self.text = match.group()
        self.devanagari, self._roman, self._sound = False, None, None
        if match.group("number"):
            # Between two characters no word has, so that no other word can be a part of it.
            number = "".join(self.text.split()).translate(_DIGITS)
            self.key = "\0" + _GROUPED.sub(lambda m: m[0].replace(",", ""), number) + "\0"
        else:
            self.key = _UNHEARD.sub("", self.text).casefold()
            self.devanagari = "\u0900" <= self.key[:1] <= "\u097f"

    @property
    def roman(self) -> str:
        if self._roman is None:
            self._roman = (_UNHEARD.sub("", to_roman(self.text).text).casefold()
                           if self.devanagari else self.key)
        return self._roman

    @property
    def sound(self) -> str:
        if self._sound is None:
            self._sound = sound.loose(self.key) or self.key
        return self._sound


def _words(text: str) -> list[_Word]:
    found = map(_Word, _WORD.finditer(unicodedata.normalize("NFC", text)))
    return [word for word in found if word.key]


def _step(heard: list[_Word], i: int, kept: list[_Word], j: int, form) -> tuple[int, int] | None:
    """Where to go on when `heard[i]` is `kept[j]`, or None. Either may be written as more than one
    word on the other side, so words are added to the shorter side until both are the same."""
    a, b = form(heard[i]), form(kept[j])
    while a != b:
        if len(a) < len(b):
            i += 1
            if i == len(heard) or not b.startswith(a):
                return None
            a += form(heard[i])
        else:
            j += 1
            if j == len(kept) or not a.startswith(b):
                return None
            b += form(kept[j])
    return i + 1, j + 1


def _in_pieces(heard: list[_Word], i: int, kept: list[_Word], j: int) -> tuple[int, int] | None:
    """`_step` for a name whose pieces sound another way than the one word they make: जी एस टी is
    GST, अल अमीन is Al-Amin."""
    for end in range(i + 2, min(i + MAX_SPELLED, len(heard)) + 1):
        if sound.loose("".join(word.key for word in heard[i:end])) == kept[j].sound:
            return end, j + 1
    return None


def _missing(heard: list[_Word], kept: list[_Word], *, scripts: bool) -> list[str] | None:
    """`left_out` for two lists of words. `scripts`: also compare across the two scripts."""
    out: dict[str, str] = {}
    i = j = 0
    while i < len(heard):
        step = None
        if j < len(kept):
            step = _step(heard, i, kept, j, attrgetter("key"))
            if step is None and scripts and not (heard[i].devanagari and kept[j].devanagari):
                step = _step(heard, i, kept, j, attrgetter("roman"))
                if step is None and heard[i].devanagari != kept[j].devanagari:
                    step = (_step(heard, i, kept, j, attrgetter("sound"))
                            or _in_pieces(heard, i, kept, j))
        if step is None:
            out.setdefault(heard[i].key, heard[i].text)
            i += 1
        else:
            i, j = step
    return list(out.values()) if j == len(kept) else None


def left_out(text: str, heard: str) -> list[str] | None:
    """The words of `heard` that `text` leaves out: each different one once, as it was heard, in
    that order. [] when none is missing. None when `text` is not `heard` with words left out: one
    was changed, added or moved."""
    said, kept = _words(heard), _words(text)
    out = _missing(said, kept, scripts=False)
    return _missing(said, kept, scripts=True) if out is None else out
