"""Write the Hindi words of a dictation in Roman script, the way people type Hinglish in chat.

`to_roman` is the whole step. It changes the script of Devanagari words and nothing else:

- A word is a run of letters, marks and digits, cut by Unicode category (never a `\\w` regex).
  Inside a word only the Devanagari letters and marks change. Everything else (Latin letters,
  digits, and everything between words: spaces, line breaks, punctuation, the danda, the slashes
  of a URL, the @ of an email or a handle) is copied through byte for byte, apart from three
  Devanagari signs that have a Roman form of their own (`_SIGNS`): a Devanagari digit becomes the
  digit 0 to 9 (५ 5), the abbreviation sign a full stop (डॉ॰ Dr.), and the double danda a danda,
  which `textnorm.normalize` then writes as a full stop after a Latin word, as it does a danda.
- Addresses and code are copied as they are, Devanagari, digits and all: a token (the text
  between two spaces) with a URL, a web or email address or an @handle in it (`_VERBATIM`),
  everything between a pair of backticks on one line, a token holding a backtick that has no
  pair, and a fenced code block: from a line that starts with three or more backticks and has no
  other backtick on it (a line like ```this``` holds an inline span) to the next such line.
- A Devanagari word is looked up in this order: a word the Dictionary keeps in Devanagari is left
  as it is; a Hindi word with a settled chat spelling (`words.py`: है hai, में mein, नहीं nahi);
  an English word that Whisper wrote in Devanagari (`english.py`: मीटिंग meeting); and otherwise
  the spelling rules in `rules.py`. The two tables are looked up by `fold`, which ignores only
  the spelling differences that never change a word: the optional nukta of क़ ख़ ग़ ज़ फ़,
  chandrabindu against anusvara, a half nasal against anusvara, a sign typed as two, and zero-width
  joiners. Where two signs can be read in two ways, the tables decide (`_key`), and then the
  letter after them (`read_typed`). A colon in दु:ख and a zero in डॉ० are read as the signs they
  are typed for (`_stand_ins`).
- With `capitalize`, a converted word that starts a sentence gets a capital first letter, the way
  the Basic clean-up writes a Latin word there. A word the English list writes with capitals of
  its own is left as it is.

Then `_guard` checks the result against the input before anything is returned: the pieces cover
the input in order, a piece copied as it is is byte-identical, any other piece that was not
converted differs from the input only by the signs above, and every converted piece was
Devanagari letters and marks only and became ASCII letters only. If a word cannot be converted (a
letter `rules.py` does not know), the guard objects, or anything else goes wrong, the whole text
comes back exactly as it arrived, with a reason code and nothing else. Pure: no I/O, and nothing
here logs the text or keeps it. The one thing kept between calls is the lookup form of the
Dictionary's own Devanagari words (`kept_phrases`), built once for each version of the Dictionary.

`to_english` is for a dictation that keeps its Hindi words in Devanagari: it sends one kind of text
through `to_roman`, a "hello" said on its own, and leaves every other as it is.
"""
from __future__ import annotations

import functools
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

from ..refine.basic import OPENERS, ends_sentence
from ..textnorm import _HINDI_TITLES, is_hindi_abbreviation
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
# A nasal half letter inside a word is the same sound as an anusvara (हिन्दी / हिंदी) when it is
# said where the next letter is: ङ ञ ण न before a stop, a nasal or a sibilant, and म before प फ ब
# भ म. Not at the start of a word, not before य र ल व ह, where the two letters are a real cluster
# (न्यू, तुम्हें, उन्हें), and not म before a sibilant: टीम्स (teams) is not टीन्स (teens).
_HALF_NASAL = re.compile("(?<=.)(?:[ङञणन]्(?=[क-भमशषस])|म्(?=[पफबभम]))")
# For `spelling_key` only. After the vowel a, an anusvara is a consonant of its own and makes another
# word than a chandrabindu: हंस हँस, अंगना अँगना, बंटी बँटी. After any other vowel nobody tells them
# apart. न and म before a म are two words in सन्मति (good sense) and सम्मति (consent).
_OTHER_WORD = re.compile("(?<=[अक-ह\u093c])ँ|न्म")
# On the list for their everyday meaning, food and self. With the other dot they are another word: a
# box in a form or a house (ख़ाना), and dug (खुद).
_NUKTA_COUNTS = frozenset({"खाना", "खुद"})
# A converted word longer than this many letters per input character is not a word: refuse it.
_MAX_GROWTH = 4
# ॉ or ऑ with a nasal mark where no English word has that sound: at the end of a word, before च
# (launch and its forms are on the English list) and before a letter said with a breath that English
# does not have. There it is typed for ाँ or आँ: छुट्टियॉं, पॉंच, ऑंख.
_TYPED_AA = re.compile("[ॉऑ](?=[ंँ](?:$|[चखघछझठढधभ]))")
_AA = {"ॉ": "ा", "ऑ": "आ"}
# A colon typed for the visarga of दुः and निः, the two prefixes that end in one: दु:ख, नि:शुल्क.
# Neither is a word, so it is no label before a colon. And a run of letters that each end in a
# Devanagari zero, for the abbreviation sign: डॉ०, कि०मी०. A full stop after it says the same once
# more, and goes, also after the sign itself. A point before a digit does not: रु०.५० is a number.
_LETTER = "\u0900-\u0963\u0971-\u097f"
_STAND_INS = re.compile(rf"(?<![०\u0970{_LETTER}])(?:(?:दु|नि)(:)(?=[{_LETTER}])"
                        rf"|((?:[{_LETTER}]+[०\u0970])+)(?![०-९0-9{_LETTER}]|\.\d)(?:\.(?!\.))?)")
# The English a of app at the start of a word, as it is typed for ऍ. The rules would write ॲसिड (acid)
# as "esid", so a word with it is read only if the English list has it.
_TYPED_E = ("\u0972", "\u0905\u0945", "\u090f\u0945")
# A token (the text between two spaces or dandas) with one of these in it is an address or a handle
# and is copied as it is, even with Devanagari in it: a URL, a web or email address (a dot and then
# Latin letters: meera.example.com, हिंदी.com, रिपोर्ट.pdf), an @handle.
_VERBATIM = re.compile(r"://|@|www\.|[^\s.]\.[A-Za-z]{2,}")
_BACKTICKS = re.compile(r"`+")
# A fence line, as in Markdown: three or more backticks at the start of a line (after any spaces
# or tabs) and no other backtick on it. A line that starts ```like this``` holds an inline span.
_FENCE = re.compile(r"[ \t]*`{3,}[^`]*$")
# The Devanagari signs with a Roman form of their own: the digits ० to ९, the abbreviation sign
# and the double danda (a danda, which normalize turns into a full stop after a Latin word).
_SIGNS = str.maketrans({**{chr(0x0966 + digit): str(digit) for digit in range(10)},
                        "\u0970": ".", "\u0965": "\u0964"})
_SIGN_CHARS = frozenset(chr(code) for code in _SIGNS)
# Spaces and tabs between two words of a Dictionary phrase: any run of them is one space.
_SPACES = re.compile("[ \t\u00a0]+")

# What a piece of the text is: copied as it is, copied with its signs in Roman form, or a run of
# Devanagari letters written in Roman script.
KEEP, SIGN, WORD = "keep", "sign", "word"


@dataclass(frozen=True)
class Romanized:
    text: str      # the converted text, or the input exactly as it came
    words: int     # Devanagari words now written in Roman script
    english: int   # of those, words written back in their English spelling
    reason: str    # "" or why the text was left as it came (REASON_*)


def fold(word: str, *, keep_nukta: bool = False) -> str:
    """The lookup key of a Devanagari word: composed (`rules.compose`), without the optional nukta
    unless `keep_nukta`, with every nasal written as an anusvara and the ऍ of ऍप as ऐ. Two spellings
    with one key are one word."""
    text = unicodedata.normalize("NFD", rules.compose(word))
    out: list[str] = []
    for ch in text:
        if ch == _NUKTA and not keep_nukta and out and out[-1] in _OPTIONAL_NUKTA:
            continue
        out.append(ch)
    text = unicodedata.normalize("NFC", "".join(out)).replace("ँ", "ं").replace("ऍ", "ऐ")
    return _HALF_NASAL.sub("ं", text)


def spelling_key(word: str) -> str:
    """The key of `word` for the check that a model's answer keeps every word (refine/guards.py):
    two spellings with one key are one word. As `fold`, but where a mark can make another word the
    two stay apart, even if they are mostly one word:

    - a nukta, unless the word is on one of the two lists and not in `_NUKTA_COUNTS`: ज़रा is जरा,
      but राज़ (a secret) is not राज (rule);
    - a chandrabindu on the vowel a, and न before म (`_OTHER_WORD`): हँसी (laughter) is not हंसी (a
      swan), but चाँद is चांद and मुँह is मुंह."""
    hindi, english, _ = _tables()
    if _OTHER_WORD.search(composed := rules.compose(word)):
        return composed
    key = fold(word)
    listed = (key in hindi or key in english) and key not in _NUKTA_COUNTS
    return key if listed else fold(word, keep_nukta=True)


@functools.lru_cache(maxsize=1)
def _tables() -> tuple[dict[str, str], dict[str, str], frozenset[str]]:
    """(Hindi chat spellings, English words, Devanagari words never read as English), built once
    on first use so importing this module costs nothing."""
    from .english import english_table
    from .words import NEVER_ENGLISH, hindi_table

    never = frozenset(fold(w) for w in NEVER_ENGLISH)
    english = {k: v for k, v in english_table(fold).items() if k not in never}
    return hindi_table(fold), english, never


def _key(word: str) -> str:
    """`fold(word)`, or the key of its other reading where a word list has that one: after ा, ॅ and
    ं are the ँ of हाँ or the ॉ and the nasal of लॉन्च, and ॉ and ं are also typed for ाँ. The same
    for आ and ऑ. The ऍ of ऍक्सेस is written ऐ or ए on the English list."""
    hindi, english, _ = _tables()
    key = fold(word)
    if key not in english and "ऍ" in rules.compose(word):
        key = other if (other := key.replace("ऐ", "ए")) in english else key
    if "ॅ" in word:
        other, table = key.replace("ां", "ॉं").replace("आं", "ऑं"), english
    else:
        other, table = key.replace("ॉं", "ां").replace("ऑं", "आं"), hindi
    return other if other in table else key


def read_typed(word: str) -> str:
    """`word`, which is on neither list, with an o typed for ाँ as that sign (`_TYPED_AA`)."""
    return _TYPED_AA.sub(lambda m: _AA[m[0]], rules.compose(word))


def _stand_ins(text: str, mask: bytearray) -> str:
    """`text` with the colon of दु:ख as ः and the zero of डॉ० as ॰, but not in a part copied as it
    is (`mask`). A zero only in an abbreviation that textnorm knows. A full stop right after it goes:
    डॉ०. and डॉ॰. are डॉ॰, as डॉ. is."""
    def read(match: re.Match) -> str:
        if any(mask[match.start():match.end()]):
            return match[0]
        if match[1]:
            return match[0].replace(":", rules.VISARGA)
        sign = match[2].replace("०", "\u0970")
        short = unicodedata.normalize("NFC", sign.replace("\u0970", "."))
        known = short in _HINDI_TITLES or is_hindi_abbreviation(short)
        return sign if known else match[0]
    return _STAND_INS.sub(read, text)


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


# ---- the Dictionary's own Devanagari words ------------------------------------------------------

def _kept_key(word: str) -> str:
    return _key(word).casefold()


def _separator(gap: str) -> str:
    # What stands between two words of a phrase, spaces aside: "" for a space, "-" for a hyphen,
    # "." for a dot with or without a space after it (Basic writes one), "\n" for a line break.
    return _SPACES.sub("", gap)


def kept_phrases(words: Iterable[str]) -> dict[str, tuple[tuple[tuple[str, ...], tuple[str, ...]],
                                                         ...]]:
    """The Dictionary's words and phrases with Devanagari in them, ready to match: each one as its
    words' lookup keys and the separators between them (`_separator`: spaces do not count, a
    hyphen, a dot or an apostrophe must be there, a line break never matches a space), indexed by
    its first key. `to_roman` builds it inside its guard, once for each version of the
    Dictionary: it is cached by the words themselves."""
    return _kept_index(tuple(words))


@functools.lru_cache(maxsize=4)
def _kept_index(words: tuple[str, ...]) -> dict[str, tuple[tuple[tuple[str, ...],
                                                                  tuple[str, ...]], ...]]:
    index: dict[str, list] = {}
    for word in words:
        if not any(rules.is_devanagari_letter(c) for c in word):
            continue
        spans = _words(word)
        if not spans:
            continue
        keys = tuple(_kept_key(word[a:b]) for a, b in spans)
        seps = tuple(_separator(word[spans[k - 1][1]:spans[k][0]]) for k in range(1, len(spans)))
        bucket = index.setdefault(keys[0], [])
        if (keys, seps) not in bucket:
            bucket.append((keys, seps))
    return {key: tuple(phrases) for key, phrases in index.items()}


def _kept_spans(text: str, spans: list[tuple[int, int]], index: dict) -> list[tuple[int, int]]:
    """(start, end) of every kept Dictionary phrase in the text: whole words, matched by their
    lookup keys, with the phrase's own separators between them."""
    if not index:
        return []
    keys = [_kept_key(text[a:b]) for a, b in spans]
    found: list[tuple[int, int]] = []
    for i, key in enumerate(keys):
        for phrase, seps in index.get(key, ()):
            end = i + len(phrase)
            if end > len(spans) or tuple(keys[i:end]) != phrase:
                continue
            if all(_separator(text[spans[k - 1][1]:spans[k][0]]) == seps[k - i - 1]
                   for k in range(i + 1, end)):
                found.append((spans[i][0], spans[end - 1][1]))
    return found


# ---- what is copied as it is --------------------------------------------------------------------

def _protected(text: str, spans: list[tuple[int, int]], index: dict) -> bytearray:
    """A flag per character of `text`, set where the text is copied as it is: fenced code blocks,
    backtick pairs, tokens with an address, a handle or a lone backtick, and the Dictionary's
    kept phrases (see the module docstring)."""
    mask = bytearray(len(text))

    def protect(start: int, end: int) -> None:
        mask[start:end] = b"\x01" * (end - start)

    lines, offset = [], 0
    for line in text.splitlines(keepends=True):
        lines.append((offset, line))
        offset += len(line)
    fence = None
    for start, line in lines:
        if _FENCE.match(line):
            if fence is None:
                fence = start
            else:
                protect(fence, start + len(line))
                fence = None
    if fence is not None:
        protect(fence, len(text))        # a fence never closed runs to the end, as in Markdown
    lone: list[int] = []
    for start, line in lines:
        runs = [m for m in _BACKTICKS.finditer(line) if not mask[start + m.start()]]
        i = 0
        while i < len(runs):
            width = len(runs[i].group())
            close = next((j for j in range(i + 1, len(runs)) if len(runs[j].group()) == width),
                         None)
            if close is None:
                lone.append(start + runs[i].start())
                i += 1
            else:
                protect(start + runs[i].start(), start + runs[close].end())
                i = close + 1
    for token in re.finditer(r"[^\s।॥]+", text):   # no address has a danda in it
        a, b = token.span()
        if _VERBATIM.search(token.group(0)) or any(a <= at < b for at in lone):
            protect(a, b)
    for a, b in _kept_spans(text, spans, index):
        protect(a, b)
    return mask


def copied(text: str, kept: Iterable[str] = ()) -> bytearray:
    """A flag per character of `text`, set where `to_roman` copies it as it is: an address, code,
    and what the Dictionary writes in Devanagari (`kept`)."""
    return _protected(text, _words(text), kept_phrases(kept))


# ---- the conversion -----------------------------------------------------------------------------

class _Unknown(Exception):
    """A Devanagari word with a character the rules do not know."""


def _convert(segment: str) -> tuple[str, bool]:
    """(Roman spelling, came back as English) for one Devanagari segment."""
    hindi, english, never = _tables()
    key = _key(segment)
    if key in hindi:
        return hindi[key], False
    if key in english:
        return english[key], True
    roman = rules.romanize(read_typed(segment))
    if roman is None or any(typed in segment for typed in _TYPED_E):
        raise _Unknown
    return roman, False


def spell(word: str) -> str | None:
    """One Devanagari word in Roman script, as `to_roman` writes it, or None when it cannot."""
    try:
        return _convert(word)[0]
    except _Unknown:
        return None


def english_words() -> Iterable[str]:
    """The words of the English list, spelled as it writes them."""
    return _tables()[1].values()


def _read(text: str, index: dict) -> str:
    """`text` with its stand-ins (`_stand_ins`) read, but not in a part copied as it is."""
    if not _STAND_INS.search(text):
        return text
    return _stand_ins(text, _protected(text, _words(text), index))


def _pieces(text: str, index: dict) -> tuple[list[list], int, int]:
    """The text as [source, result, kind] pieces in order, plus the counts."""
    spans = _words(text)
    mask = _protected(text, spans, index)
    pieces: list[list] = []

    def between(start: int, end: int) -> None:
        # The text between two words, cut where a part copied as it is starts or ends.
        i = start
        while i < end:
            j = i
            while j < end and mask[j] == mask[i]:
                j += 1
            chunk = text[i:j]
            pieces.append([chunk, chunk, KEEP] if mask[i] else
                          [chunk, chunk.translate(_SIGNS), SIGN])
            i = j

    cursor = words = english = 0
    for a, b in spans:
        between(cursor, a)
        run = text[a:b]
        if any(mask[a:b]):
            pieces.append([run, run, KEEP])
        else:
            converted_here = False
            for seg, deva in _segments(run):
                if not deva:
                    pieces.append([seg, seg.translate(_SIGNS), SIGN])
                    continue
                roman, is_english = _convert(seg)
                pieces.append([seg, roman, WORD])
                converted_here = True
                english += is_english
            words += converted_here
        cursor = b
    between(cursor, len(text))
    return pieces, words, english


def _capitalize(pieces: list[list]) -> None:
    """Give a converted word that starts a sentence a capital first letter, in place. A sentence
    starts at the start of the text, at the start of each line, and after a token that
    `ends_sentence` accepts: the same tests the Basic clean-up uses for a Latin word. Like Basic,
    only a word written all in lower case gets one."""
    starts: dict[int, list] = {}
    offset = 0
    for piece in pieces:
        if piece[2] == WORD:
            starts[offset] = piece
        offset += len(piece[1])
    out = "".join(p[1] for p in pieces)
    heard = re.finditer(r"\S+", "".join(p[0] for p in pieces).translate(_SIGNS))
    at_start, previous_end = True, 0
    for match, source in zip(re.finditer(r"\S+", out), heard):
        if "\n" in out[previous_end:match.start()]:
            at_start = True
        token = match.group(0)
        if at_start:
            lead = len(token) - len(token.lstrip(OPENERS))
            piece = starts.get(match.start() + lead)
            if piece is not None and piece[1].islower():
                piece[1] = piece[1][0].upper() + piece[1][1:]
        # The word as it was heard decides too: "ru." could end a sentence, "रु." does not.
        at_start = ends_sentence(token) and ends_sentence(source.group(0))
        previous_end = match.end()


def _guard(text: str, pieces: list[list]) -> bool:
    """True when the pieces change nothing but the script of Devanagari words and the signs in
    `_SIGNS`. The three checks after the loop follow from the ones in it; they stay as a second
    layer, so a change to the first ones cannot let a broken text through on its own."""
    if "".join(p[0] for p in pieces) != text:
        return False
    for source, result, kind in pieces:
        if kind == KEEP:
            if result != source:
                return False
        elif kind == SIGN:
            if result != source.translate(_SIGNS):
                return False
        elif kind == WORD:
            if not source or not all(rules.is_devanagari_letter(c) or c in _ZERO_WIDTH
                                     for c in source):
                return False
            if not result or not result.isascii() or not result.isalpha():
                return False
            if len(result) > _MAX_GROWTH * len(source):
                return False
        else:
            return False
    out = "".join(p[1] for p in pieces)
    if re.findall(r"\s+", out) != re.findall(r"\s+", text):
        return False
    if len(out.split()) != len(text.split()) or len(_words(out)) != len(_words(text)):
        return False
    return not any(rules.is_devanagari_letter(c)
                   for p in pieces if p[2] == WORD for c in p[1])


def to_roman(text: str, *, kept: Iterable[str] = (), capitalize: bool = False) -> Romanized:
    """`text` with its Devanagari words in Roman script (see the module docstring). `kept` holds
    the Dictionary's own Devanagari words and phrases, as written there: they stay as they are."""
    if not text or not any(rules.is_devanagari_letter(c) or c in _SIGN_CHARS for c in text):
        return Romanized(text, 0, 0, "")
    try:
        try:
            index = kept_phrases(kept) if kept else {}
            read = _read(text, index)
            pieces, words, english = _pieces(read, index)
        except _Unknown:
            return Romanized(text, 0, 0, REASON_UNKNOWN)
        if capitalize:
            _capitalize(pieces)
        if not _guard(read, pieces):
            return Romanized(text, 0, 0, REASON_GUARD)
        return Romanized("".join(p[1] for p in pieces), words, english, "")
    except Exception:  # noqa: BLE001 - a bug here must never cost a dictation its text
        return Romanized(text, 0, 0, REASON_ERROR)


def _devanagari_words(text: str) -> list[str]:
    return [seg for a, b in _words(text) for seg, deva in _segments(text[a:b]) if deva]


def to_english(text: str, *, kept: Iterable[str] = (), capitalize: bool = False) -> str:
    """`text`, written in English when its only Devanagari word is a "hello", once or more often:
    said on its own, the speech model often writes it the way it sounds (हलो). `to_roman` does the
    writing, so Devanagari digits and signs take their Roman form with it.
    Any other text comes back as it is. So does a "hello" when `kept`, what the Dictionary writes
    in Devanagari, has one in any listed spelling: then that is how this person wants the word."""
    try:
        heard = _devanagari_words(text)
        if not heard:                 # most English dictations: no need to build the word lists
            return text
        from .english import SAID_ALONE

        listed = _tables()[1]

        def hello(word: str) -> bool:
            return listed.get(_key(word)) in SAID_ALONE

        if not all(map(hello, heard)) or any(map(hello, _devanagari_words(" ".join(kept)))):
            return text
        return to_roman(text, capitalize=capitalize).text
    except Exception:  # noqa: BLE001 - a bug here must never cost a dictation its text
        return text
