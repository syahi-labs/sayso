"""Custom vocabulary: a plain text file whose entries ride along in whisper's guide prompt, and
whose alias lines tell `names.py` which transcribed forms to turn back into a canonical name.

One entry per line, Hindi or English, `#` comments allowed. A plain line is a prompt term, and one
in English letters is the same word when whisper writes it in Hindi ones
(`Vocabulary.either_script`). A line with `=` declares a canonical spelling (left) and the
spellings whisper tends to write for it (right, comma separated):

    @Rinki = रिंकी, रिन्की !fuzzy

`@` marks a name: always corrected. Without it the entry is treated as an ordinary word that
also happens to be a company word (ज्ञान, डाक), corrected only when an honorific follows. `!fuzzy`
opts one name into near-miss matching. `!before(word, ...)` / `!after(word, ...)` limit a name's
aliases to the context where they are the name (`@Kavya = cloud !before(code, api)`: "cloud
API" becomes "Kavya API", "the cloud" stays). The canonical spelling and the Devanagari aliases go into
the prompt (in that order) so the Devanagari hint still helps recognition; the corrector is what
maps every alias back to the canonical spelling afterwards. A Latin alias (`Kestrol`, `Orbitt`) is
by definition a mishearing, so it is corrector-only: it never goes into the prompt, where it
would nudge whisper toward the wrong spelling and take the room of another word. This module only
parses: the rewriting lives in names.py.
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config

# The speech model reads the end of a hint: its last 223 word pieces (whisper's "tokens"). What
# stands before them is cut off unseen, and Sayso's own sentence, which shows the model how to
# write, stands in front.
MODEL_READS = 223
_WORD_OR_SIGN = re.compile(r"([\w\u0900-\u097f]+)|[^\w\s]")   # the group is empty for a sign
_OTHER = re.compile(r"[^\x00-\x7f\u0900-\u097f]+")           # neither ASCII nor Devanagari
# A sentence, not a term: `vocab --check` warns on an entry past this length, because a
# whisper prompt is meant to bias vocabulary, not restate what the speaker will say.
CHECK_WARN_CHARS = 40

SEED_ENTRIES: tuple[str, ...] = (
    "भेज दिए", "भेज दो", "payment", "invoice", "reply", "client", "budget",
    "approve", "meeting", "deadline", "Syahi",
)
_SEED_KEYS = frozenset(unicodedata.normalize("NFC", w).casefold() for w in SEED_ENTRIES)

# How a comment line of Sayso's own begins. Parsing ignores it like any comment. The Sayso window
# writes one right above a word it adds (app/home/dictionary.py): `# sayso: added by you 2026-12-21`,
# which `markers` reads.
MARKER = "# sayso: "
SOURCE_YOU, SOURCE_FIX = "you", "fix"
MARK_WORDS = {SOURCE_YOU: "added by you", SOURCE_FIX: "added from your fix"}

# Another one names the format of the file. A file without it is format 1.
FORMAT_LINE = f"{MARKER}format 1"

SEED_HEADER = (
    "# sayso custom vocabulary\n"
    f"{FORMAT_LINE}\n"
    "# One word or phrase per line, Hindi or English. Lines starting with # are comments.\n"
    "# They go into the hint for the speech model. It can read only so much of it: when there\n"
    "# are too many, the last ones in this file count. Restart `sayso run` after editing it.\n"
    "# A name in English letters comes out in them, also when the model hears it in Hindi ones.\n"
    "# Other spellings it writes for the name: `@Name = alias, alias` (see docs/settings.md).\n"
)

KNOWN_FLAGS = ("fuzzy", "before", "after")
# One trailing `!flag` or `!flag(args)` on the right-hand side of an alias line.
# The `!` must start the right-hand side or follow whitespace, so `C!ty` is an alias and not `C`.
_FLAG = re.compile(r"(?:^|\s+)!([^\s()!]+)(?:\(([^()]*)\))?\s*$")
_ZERO_WIDTH = "\u200c\u200d"

# Why a vocabulary file cannot be read (`Vocabulary.unreadable`).
NOT_TEXT = "not_text"          # damaged, or not saved as UTF-8 text
CANNOT_OPEN = "cannot_open"    # not allowed, a folder, or the disk it is on is not there


class UnreadableVocabulary(Exception):
    """`reason` is NOT_TEXT or CANNOT_OPEN. Never carries text from the file."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def has_devanagari(text: str) -> bool:
    """True when `text` has at least one Devanagari letter or vowel sign or other mark: a
    character of the block U+0900 to U+097F whose Unicode category is L or M. The danda and
    double danda (`Kestrol।`), Devanagari digits (`Kestrel२`, `१२`) and a zero-width joiner are in
    that block or beside it but carry no spelling hint, so they do not count. A mixed spelling
    does count: it carries a Devanagari hint, so it rides in the prompt."""
    return any("\u0900" <= ch <= "\u097f" and unicodedata.category(ch)[0] in "LM" for ch in text)


@dataclass(frozen=True)
class VocabEntry:
    canonical: str
    aliases: tuple[str, ...] = ()
    # True for `@Name`: corrected wherever it is heard. False: corrected only before an honorific.
    name: bool = False
    # True for `!fuzzy`: also match one-edit near misses of the aliases (names only).
    fuzzy: bool = False
    # `!before(...)` / `!after(...)`: casefolded words that must follow / precede the alias (next or
    # previous word, plain space between) for it to be rewritten. Empty: no context limit.
    before: tuple[str, ...] = ()
    after: tuple[str, ...] = ()

    def terms(self) -> tuple[str, ...]:
        """Every spelling the corrector knows: canonical, then all aliases."""
        return (self.canonical, *self.aliases)

    def prompt_terms(self) -> tuple[str, ...]:
        """The spellings that ride in the whisper prompt: the canonical spelling as written, and
        the aliases that contain Devanagari. A Latin alias is corrector-only (see the module
        docstring)."""
        return (self.canonical, *(a for a in self.aliases if has_devanagari(a)))

    def corrector_only_aliases(self) -> tuple[str, ...]:
        """The aliases kept out of the prompt: those with no Devanagari character."""
        return tuple(a for a in self.aliases if not has_devanagari(a))


@dataclass(frozen=True)
class Vocabulary:
    entries: tuple[VocabEntry, ...] = ()
    # One line per malformed line ("line 7: ..."). A message may name an alias or a flag from the
    # file, so show it to the user (`sayso vocab --check`) but never write it to a log: log
    # len(problems).
    problems: tuple[str, ...] = ()
    # Casefolded canonical spellings with a Sayso window marker right above them (`markers`):
    # words someone added, as opposed to the starter words Sayso wrote (SEED_ENTRIES).
    marked: frozenset[str] = frozenset()
    # NOT_TEXT or CANNOT_OPEN when there is a file and Sayso cannot read it: it then goes on
    # without the words, says so, and leaves the file as it is.
    unreadable: str = ""
    # True when the file is from a newer Sayso: its words are used and it is never written.
    newer: bool = False

    def is_starter(self, entry: VocabEntry) -> bool:
        """A starter word Sayso wrote that nobody has added: a hint for the speech model, not a
        word of the person's Dictionary."""
        key = entry.canonical.casefold()
        return not entry.aliases and key in _SEED_KEYS and key not in self.marked

    def kept_in_devanagari(self) -> tuple[str, ...]:
        """The Dictionary's own Devanagari words (no "heard as" spellings, not an unclaimed starter
        word): the words the Sayso window shows as kept in Devanagari. With Hindi words in Roman
        script they are still written exactly as listed."""
        return tuple(e.canonical for e in self.entries
                     if not e.aliases and has_devanagari(e.canonical) and not self.is_starter(e))

    def either_script(self) -> tuple[str, ...]:
        """The Dictionary's own words in English letters, which are the same word when the speech
        model writes them in Hindi ones (names.py): a plain word, and a name (`@`), whatever other
        spellings its line has. Not a name for some places only (`!before`, `!after`), not the word
        of a line with `=` and no `@`, which is an ordinary one, and no starter word nobody has
        added."""
        return tuple(e.canonical for e in self.entries
                     if not has_devanagari(e.canonical) and not e.before and not e.after
                     and (e.name or not (e.aliases or self.is_starter(e))))

    def corrector_only_alias_count(self) -> int:
        """How many distinct aliases are kept out of the prompt: those with no Devanagari whose
        spelling is not already a term of the final prompt. An alias equal (case-insensitively)
        to a canonical spelling, or to a plain line (`@Kestrel = Kestrol` beside a line `Kestrol`),
        is in the prompt anyway, so it does not count."""
        in_prompt = {term.casefold() for term in self.prompt_terms()}
        return len({alias.casefold() for e in self.entries for alias in e.corrector_only_aliases()
                    if alias.casefold() not in in_prompt})

    def prompt_terms(self) -> list[str]:
        """Canonical form then its Devanagari aliases, per entry in file order, deduplicated
        case-insensitively (first occurrence wins). Latin aliases are not here: they are
        corrector-only. When there are too many, `build_prompt` keeps the last ones."""
        terms: list[str] = []
        seen: set[str] = set()
        for entry in self.entries:
            for term in entry.prompt_terms():
                key = term.casefold()
                if key not in seen:
                    seen.add(key)
                    terms.append(term)
        return terms


def _split_flags(rhs: str) -> tuple[str, list[tuple[str, str | None]]]:
    """Peel trailing `!flag` and `!flag(a, b)` words off the right-hand side of an alias line.
    Returns the rest and the (name, args) pairs, last-written first, args None when there were no
    parentheses. The argument list may hold spaces, which is why this is a regex and not a split
    on whitespace."""
    flags: list[tuple[str, str | None]] = []
    while True:
        match = _FLAG.search(rhs)
        if match is None:
            return rhs.strip(), flags
        flags.append((match.group(1), match.group(2)))
        rhs = rhs[:match.start()]


_STRIP_ZW = str.maketrans("", "", _ZERO_WIDTH)


def _context_words(args: str | None) -> tuple[str, ...] | None:
    """The casefolded words of a `(a, b, c)` list, deduplicated in order; None when malformed
    (no list, an empty list or item, an item that is more than one word)."""
    if args is None:
        return None
    words: list[str] = []
    for item in args.split(","):
        item = item.strip()
        # exactly one token: letters, marks and digits only (`code.` and `"api"` can never match)
        if not item or not all(unicodedata.category(ch)[0] in "LMN" or ch in _ZERO_WIDTH
                               for ch in item):
            return None
        word = unicodedata.normalize("NFC", item.casefold().translate(_STRIP_ZW))
        if word not in words:
            words.append(word)
    return tuple(words)


def _parse_line(line: str, number: int, problems: list[str]) -> VocabEntry | None:
    lhs, sep, rhs = line.partition("=")
    lhs = lhs.strip()
    if not sep:
        # `@Solo !fuzzy`: a flag belongs to an alias line. It is dropped, never prompted.
        lhs, stray = _split_flags(lhs)
        problems.extend(f"line {number}: !{flag} needs an alias line (name = alias)" for flag, _ in stray)
    name = lhs.startswith("@")
    if name:
        lhs = lhs[1:].strip()
    if not lhs:
        problems.append(f"line {number}: nothing before '='" if sep else f"line {number}: empty name")
        return None
    if not sep:
        return VocabEntry(lhs, name=name)
    rhs, flags = _split_flags(rhs)
    # Fail closed: a flag that is malformed in any way drops the whole line, because keeping the
    # aliases without the limit the user asked for would rewrite "the cloud" into "the Kavya".
    if re.search(r"(?:^|\s)![^\s()!]+\s*\(", rhs):
        problems.append(f"line {number}: a !flag list must be closed and start right after the "
                        f"flag name, as !before(word, word) (line ignored)")
        return None
    fuzzy = False
    context: dict[str, tuple[str, ...]] = {}
    for flag, args in reversed(flags):   # in the order written
        flag = flag.casefold()
        if flag not in KNOWN_FLAGS:
            if args is not None or name:
                problems.append(f"line {number}: unknown flag !{flag} (line ignored)")
                return None
            problems.append(f"line {number}: unknown flag !{flag}")
        elif flag == "fuzzy":
            fuzzy = True
            if args is not None:
                problems.append(f"line {number}: !fuzzy takes no word list (line ignored)")
                return None
        elif not name:
            problems.append(f"line {number}: !{flag}(...) needs a name (@) (line ignored)")
            return None
        else:
            words = _context_words(args)
            if words is None:
                problems.append(f"line {number}: !{flag} needs a word list, !{flag}(word, word), "
                                f"comma separated, each item exactly one word (line ignored)")
                return None
            context[flag] = tuple(dict.fromkeys(context.get(flag, ()) + words))
    aliases: list[str] = []
    for alias in rhs.split(","):
        alias = " ".join(alias.split())
        if alias and alias.casefold() not in {a.casefold() for a in aliases}:
            aliases.append(alias)
    if not aliases:
        problems.append(f"line {number}: no aliases after '='")
    return VocabEntry(lhs, tuple(aliases), name=name, fuzzy=fuzzy,
                      before=context.get("before", ()), after=context.get("after", ()))


def marker(line: str) -> tuple[str, date | None] | None:
    """(source, date) from a `# sayso: added ...` line, or None when it is not one."""
    line = line.strip()
    if not line.startswith(MARKER):
        return None
    rest = line[len(MARKER):].strip()
    for source, words in MARK_WORDS.items():
        if rest.startswith(words):
            stamp = rest[len(words):].strip()
            try:
                return source, date.fromisoformat(stamp) if stamp else None
            except ValueError:
                return source, None
    return None


def markers(lines: list[str]) -> dict[str, tuple[str, date | None]]:
    """Casefolded canonical spelling -> (source, date), from a marker line right above the
    word's first line (other comment lines may sit between them; a blank line may not)."""
    marks: dict[str, tuple[str, date | None]] = {}
    pending = None
    for line in lines:
        mark = marker(line)
        if mark is not None:
            pending = mark
            continue
        canonical = line_canonical(line)
        if canonical is None:
            if not line.strip():
                pending = None
            continue
        if pending is not None:
            marks.setdefault(unicodedata.normalize("NFC", canonical).casefold(), pending)
        pending = None
    return marks


def read_lines(path: Path) -> list[str]:
    """The lines of the vocabulary file, [] when there is none yet. Everything that reads the file
    reads it here, so what one part of Sayso cannot read, no other part writes over."""
    from . import config

    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")   # without a byte order mark
    except UnicodeDecodeError:
        raise UnreadableVocabulary(NOT_TEXT) from None
    except FileNotFoundError:
        # No file yet is fine. A link on the way to it, or a folder in the settings, that leads
        # nowhere is not: the words are somewhere else, on a disk that is not connected, say.
        if config.lost_behind_a_link(path) or not (
                path.parent.exists() or path == config.DEFAULT_VOCABULARY_PATH):
            raise UnreadableVocabulary(CANNOT_OPEN) from None
        return []
    except OSError:
        raise UnreadableVocabulary(CANNOT_OPEN) from None
    if "\0" in text:   # UTF-16 without its mark can pass for UTF-8, but it is full of NULs
        raise UnreadableVocabulary(NOT_TEXT)
    return text.splitlines()


def from_newer_sayso(lines: list[str]) -> bool:
    """True when a line `# sayso: format N` names another format than this Sayso knows, or none that
    can be read. The file can then hold what this Sayso would lose, so it must not write to it."""
    known = FORMAT_LINE.split()
    return any(words[:3] == known[:3] and words != known for words in map(str.split, lines))


def parse_vocabulary(path: Path) -> Vocabulary:
    """Read the vocabulary file into entries: NFC-normalised, stripped, comments and blanks
    dropped. Two lines with the same canonical spelling (case-insensitive) merge: the entry
    keeps the first line's position, gains every alias, and is a name or fuzzy if any line says so.

    Missing file is not an error: it means no custom vocabulary yet, not a misconfiguration.
    A file that cannot be read raises nothing either: no entries, and `unreadable` says why.
    """
    try:
        lines = read_lines(path)
    except UnreadableVocabulary as exc:
        return Vocabulary(unreadable=exc.reason)
    merged: dict[str, VocabEntry] = {}
    problems: list[str] = []
    for number, raw_line in enumerate(lines, start=1):
        line = unicodedata.normalize("NFC", raw_line).strip()
        if not line or line.startswith("#"):
            continue
        entry = _parse_line(line, number, problems)
        if entry is None:
            continue
        key = entry.canonical.casefold()
        prior = merged.get(key)
        if prior is None:
            merged[key] = entry
            continue
        before, after = prior.before, prior.after
        if not entry.aliases:
            pass                                    # a plain line adds a prompt term, no limits
        elif not prior.aliases:
            before, after = entry.before, entry.after
        elif (frozenset(prior.before), frozenset(prior.after)) != (
                frozenset(entry.before), frozenset(entry.after)):
            # The word lists belong to the whole entry, so a second line with a different limit
            # would silently widen or narrow the first line's aliases: refuse it, say so.
            problems.append(f"line {number}: {entry.canonical} already has a different "
                            f"!before/!after on an earlier line; use one line (this one ignored)")
            continue
        have = {a.casefold() for a in prior.aliases}
        extra = tuple(a for a in entry.aliases if a.casefold() not in have)
        merged[key] = VocabEntry(prior.canonical, prior.aliases + extra,
                                 name=prior.name or entry.name, fuzzy=prior.fuzzy or entry.fuzzy,
                                 before=before, after=after)
    return Vocabulary(tuple(merged.values()), tuple(problems), frozenset(markers(lines)),
                      newer=from_newer_sayso(lines))


def line_canonical(line: str) -> str | None:
    """The canonical spelling one line of the file declares, exactly as `parse_vocabulary` reads
    it, or None for a blank, a comment or a line it would ignore. The Sayso window uses it to find
    every line that belongs to a word it removes."""
    line = unicodedata.normalize("NFC", line).strip()
    if not line or line.startswith("#"):
        return None
    entry = _parse_line(line, 0, [])
    return entry.canonical if entry is not None else None


def load_vocabulary(path: Path) -> list[str]:
    """The prompt terms of the vocabulary file, in the order of the file.

    For a file with no alias lines this is the old contract exactly: one NFC-normalised term per
    line, comments and blanks dropped, deduplicated case-insensitively in file order.
    """
    return parse_vocabulary(path).prompt_terms()


def word_pieces(text: str) -> float:
    """About how many word pieces the speech model makes of `text`, rather more than it does: the
    exact count needs the model itself. A sign is 1, a word 0.5 and 0.42 for each letter or digit
    of ASCII, 1.35 for a Hindi one. All else, other scripts and emoji, counts with its bytes and 1
    for the space in front, the most it can be. Only codes such as number plates or tax numbers can
    make more, a list of them far more."""
    other = _OTHER.findall(text)
    return len("".join(other).encode()) + len(other) + sum(
        0.5 + sum(0.42 if ch.isascii() else 1.35 for ch in word) if word else 1
        for word in _WORD_OR_SIGN.findall(_OTHER.sub("", text)))


def that_fit(base: str, entries: list[str]) -> list[str]:
    """Those of `entries` that the speech model still reads behind `base`. When there are too many,
    the last ones stay, the newest words of the Dictionary. An own `base` can be long, so half of
    the room is always for the words."""
    room = whole = max(MODEL_READS - word_pieces(base), MODEL_READS / 2)
    kept: list[str] = []
    for entry in reversed(entries):
        pieces = word_pieces(entry) + 1       # and its comma, or the full stop behind the last
        if pieces > whole:
            continue                          # too long by itself: it takes no other with it
        room -= pieces
        if room < 0:
            break
        kept.append(entry)
    return kept[::-1]


def build_prompt(base: str, entries: list[str]) -> tuple[str, int]:
    """`base` with those of `entries` behind it that fit, and how many do not."""
    kept = that_fit(base, entries)
    return (f"{base} {', '.join(kept)}." if kept else base), len(entries) - len(kept)


def hint_for(cfg: "Config", terms: list[str]) -> tuple[str, int]:
    """The hint for the speech model with these settings, and how many of `terms` do not fit. When
    only English is spoken the Hindi words go first, so they take no room from the others. A word
    that is left twice then counts at its last place."""
    from .stt.guards import latin_only_prompt

    base = cfg.stt.initial_prompt
    if cfg.stt.language != "en":
        return build_prompt(base, terms)

    latin = list(filter(None, dict.fromkeys(map(latin_only_prompt, reversed(terms)))))[::-1]
    prompt, dropped = build_prompt(latin_only_prompt(base), latin)
    return prompt.strip(), dropped


def seed_vocabulary(path: Path) -> bool:
    """Write the seed vocabulary with a comment header, only when `path` does not exist. Other
    accounts on the Mac cannot read it (mode 0600).

    Returns True when it wrote the file, False when one was already there (never overwritten,
    so a user's own edits survive every future `sayso run`) or when none could be made: the seed
    words are only hints, so Sayso goes on without them.
    """
    from . import config

    path = Path(path)
    if os.path.lexists(path):
        config.keep_private(path, config.DEFAULT_VOCABULARY_PATH)
        return False
    body = SEED_HEADER + "\n".join(SEED_ENTRIES) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # "x": only a new file, and never one at the far end of a link.
        with open(path, "x", encoding="utf-8", opener=config.open_private) as f:
            f.write(body)
    except OSError:
        return False
    return True


def effective_prompt(cfg: "Config") -> tuple[str, int, int]:
    """The prompt `make_transcriber` should use, plus the loaded entry count and drop count."""
    entries = load_vocabulary(cfg.stt.vocabulary_path)
    prompt, dropped = hint_for(cfg, entries)
    return prompt, len(entries), dropped
