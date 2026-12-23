"""The Basic clean-up tier: deterministic rules, no model, cannot invent a word.

Four steps, in this order, and nothing else:

1. Remove standalone non-lexical fillers (um, uh, hmm, अं, हम्म ...) as whole tokens.
2. Tidy whitespace and punctuation, and write the English word "i" as "I".
3. Capitalise the first letter of each sentence when it is a plain Latin word.
4. Add a closing mark when there is none: "।" when the last word is Devanagari, else ".".
   That is the rule `textnorm.fix_sentence_enders` applies afterwards in `finalize`, so the two
   never disagree.

A removed filler leaves a hole, not a gap: only its letters go, and every bracket, quote and mark
around them stays until `_settle_holes` deletes a bracket pair that holds nothing but holes and
, ; : . ? ! marks, whole. So a balanced input always gives a balanced output, across lines too.

Lexical words that are only sometimes fillers (like, you know, matlab, toh, basically, so, na)
are never touched: telling the two uses apart needs a model, which is the Smart tier's job.
Short sounds that are also real words or abbreviations (mm, er, hm, हं) are not in the default
list for the same reason; add them with `refine.basic_fillers_extra`. A filler is matched in
lower case or Capitalised form only, and never next to a digit ("5 mm", "ER visit" stay).

The modes hindi, english and formal need a model. Basic treats every mode as clean: it never
translates, transliterates or tightens.

After the four steps the result is checked against the input. The content words of the output
must equal the content words of the input minus the fillers that were removed, in the same
order and in the same script; every whitespace token must keep its letters and digits, with
a space allowed only after a punctuation mark; and a mark between two digits (1,000, 3.5,
1..10) must survive exactly. Any mismatch returns the input unchanged and names the reason,
the same contract the refiners with a model have. Devanagari is compared NFC-normalised and is never
matched with \\w or \\b.

Known limits: a brand written in lower case (git, iphone) gets a capital at a sentence start;
a lone "i" in code or a list is written "I"; a sentence-final abbreviation is read as an
abbreviation, so the next word is not capitalised.
"""
from __future__ import annotations

import functools
import re
import unicodedata
from typing import Iterable

from ..textnorm import (_ABBREVIATIONS, _OWN_POINT, OPENERS, _last_letter_token_scripts,
                        is_hindi_abbreviation)
from ..textstats import _tokenize
from .base import MODES, REASON_SCRIPT_FLIP, REASON_WORD_DRIFT, RefineResult
from .guards import script_flipped

# English: the listed sounds, plus their stretched spellings (ummm, uhhh, hmmm, ahh). Matched
# against the whole token only. "err" and "huh" are real words and are not matched.
_ENGLISH_FILLER = re.compile(r"(?:u+h*m+|u+h+|hm{2,}|a+h+|erm+)")
_HINDI_FILLERS = frozenset(unicodedata.normalize("NFC", w)
                           for w in ("अं", "अम्म", "उम्म", "हम्म"))
# More than "Um" or "um": "ER" and "HM" are abbreviations, not sounds.


# Devanagari letters and signs, without the danda (U+0964), double danda and the digits.
_DEVA = "ऀ-ॣॱ-ॿ"
_LETTER = re.compile(rf"[A-Za-z{_DEVA}]")
_TERMINAL = ".?!।॥…"
_CLOSERS = "\"'”’)]}"
# What a filler token may carry around its core: sentence punctuation and quotes.
_EDGE = " \t.,;:!?()[]{}\"'“”‘’।॥…"

_HSPACE = re.compile(r"[ \t]+")
# The same exceptions as in textnorm: .5 and .env keep the space before them, "5 ,600" keeps its own.
_SPACE_BEFORE = re.compile(rf"[ \t]+(?!{_OWN_POINT}|,\d)([,.?!।])")
_PUNCT_RUN = re.compile(r"[,.?!।]{2,}")
_STARTS_WITH_POINT = re.compile(_OWN_POINT)
_COMMA_LETTER = re.compile(rf"(,)(?=[A-Za-z{_DEVA}])")
_DANDA_ALNUM = re.compile(rf"(।)(?=[A-Za-z0-9{_DEVA}])")
_MARK_CAPITAL = re.compile(rf"(?<=[a-z{_DEVA}])([.?!])(?=[A-Z{_DEVA}])")
_LONE_I = re.compile(r"(?<![A-Za-z0-9_'’\-.@/#:])i(?![A-Za-z0-9_\-]|[./@:][A-Za-z])")
_DIGIT_MARK_DIGIT = re.compile(r"(?<=[0-9])[^\w\s]+(?=[0-9])")
_CODE_CALL = re.compile(r"[A-Za-z0-9_.]\([^()]*\)\Z")
# Abbreviations whose full stop does not end a sentence, on top of the shared lists in textnorm. The
# Hindi titles are left out on purpose: in "डॉ. mehta" the next word is a name and gets its capital.
_ABBREVIATIONS_LOCAL = {"prof.", "inc.", "ltd.", "co.", "corp.", "dept.", "govt."}
_PLAIN_WORD = re.compile(r"([a-z][a-z'’\-]*)([^A-Za-z0-9" + _DEVA + r"]*)")


_PAIRS = ("()", "[]", "{}", "“”", "‘’")
_CLOSER_OF = {"(": ")", "[": "]", "{": "}", "“": "”", "‘": "’", '"': '"', "'": "'"}
_OPEN_CTX = r"(?<![^\s(\[{“‘])"  # a straight quote that opens: start, space or opener before
_BRACKET_CLOSE = r"(?=[)\]}])"
_QUOTE_CLOSE = r"(?=[”’]|[\"'](?=[\s,;:.?!।)\]}”’…]|\Z))"
_ANY_CLOSE = r"(?:[)\]}”’]|[\"'](?=[\s,;:.?!।)\]}”’…]|\Z))"


def _free_sentinels(text: str) -> tuple[str, str]:
    """Two private-use characters the text does not already contain: the hole and the blank."""
    free = [c for c in map(chr, range(0xE000, 0xE100)) if c not in text]
    return free[0], free[1]


@functools.lru_cache(maxsize=8)
def _hole_rules(hole: str):
    gap = rf"[ \t\n,;:.?!।॥…{hole}]*"
    # A removed filler takes the marks after it, but not the full stop of .5 or .env, nor the colon
    # of :30. The last full stop of "um ...then" is not one of those.
    not_own = rf"(?!(?<!\.){_OWN_POINT}|:\d)"
    pairs = [
        (re.compile(re.escape(o) + gap + hole + gap + re.escape(c)), hole) for o, c in _PAIRS
    ] + [
        (re.compile(_OPEN_CTX + q + gap + hole + gap + q), hole) for q in "\"'"
    ]

    def dangling(m: re.Match) -> str:
        """An opener beside a hole whose closer never comes later goes with the hole."""
        o = m.group(1)
        if o in "\"'":  # a straight quote has no side: dangling only when its kind is odd
            return m.group(0) if m.string.count(o) % 2 == 0 else ""
        return m.group(0) if _CLOSER_OF[o] in m.string[m.end():] else ""

    rules = [
        # The filler's own comma goes with it, unless a closing mark follows: '"Well, um,"'
        # keeps its comma, as it always did. Nor does a mark that touches a number go: without its
        # colon, ". .Um , :30" would become ". .30".
        (re.compile(rf"{hole}[ \t]*[,;:]+(?![,;:\d]|[ \t]*{_ANY_CLOSE})"), hole),
        (re.compile(rf"[,;:]+[ \t]*({hole})(?=[.?!।॥])"), r"\1"),  # "ship; um?" is "ship?"
        (re.compile(rf"(?m)^[ \t]*{hole}(?:{not_own}[ \t,;:.?!।…{hole}])*"), ""),  # a line led by one
        (re.compile(rf"([(\[{{“‘]|{_OPEN_CTX}[\"'])[ \t\n]*{hole}"), dangling),
        (re.compile(rf"([(\[{{“‘]|{_OPEN_CTX}[\"'])[ \t\n]*{hole}(?:{not_own}[ \t\n,;:.?!।…])*"),
         r"\1"),
        (re.compile(rf"[ \t]*[,;:]*[ \t]*{hole}[ \t]*{_BRACKET_CLOSE}"), ""),
        (re.compile(rf"[ \t]*{hole}[ \t]*{_QUOTE_CLOSE}"), ""),
        (re.compile(rf"([{_DEVA}][)\]}}”’\"']*)[ \t,;:]*{hole}[ \t]*{not_own}\.(?!\.)"), r"\1।"),
    ]
    return pairs, rules


def _settle_holes(text: str, hole: str) -> str:
    """Remove the holes left by dropped fillers. Only a bracket pair that holds nothing but
    holes, spaces and , ; : . ? ! is ever deleted, and then whole, so a balanced input stays
    balanced (across lines too). Everything else a filler carried stays where it was; an opener
    left with no closer anywhere later (unbalanced input) goes with its hole."""
    pairs, rules = _hole_rules(hole)
    for _ in range(200):
        before = text
        for _ in range(200):  # innermost pairs first, then the outer ones they emptied
            inner = text
            for pat, rep_ in pairs:
                text = pat.sub(rep_, text)
            if text == inner:
                break
        for pat, rep_ in rules:
            text = pat.sub(rep_, text)
        if text == before:
            break
    return text.replace(hole, "")


def _norm(word: str) -> str:
    return unicodedata.normalize("NFC", word).casefold()


def _core(token: str) -> str:
    """The token with its edge punctuation off, still in its original case."""
    return unicodedata.normalize("NFC", token.strip(_EDGE))


def _skeleton(token: str) -> str:
    """Letters, marks and digits only, NFC and casefolded: what a token is made of."""
    return "".join(c for c in _norm(token) if unicodedata.category(c)[0] in "LMN")


def _token_start(text: str, pos: int) -> int:
    i = pos
    while i > 0 and not text[i - 1].isspace():
        i -= 1
    return i


def _token_end(text: str, pos: int) -> int:
    i = pos
    while i < len(text) and not text[i].isspace():
        i += 1
    return i


def _collapse_run(match: re.Match) -> str:
    run = match.group(0)
    text, a, b = match.string, match.start(), match.end()
    if a > 0 and b < len(text) and text[a - 1].isdigit() and text[b].isdigit():
        return run  # 1..10 is a range, not a slip
    after = text[b:b + 1]
    if run[-1] == "." and run[-2] in "।?!" and _STARTS_WITH_POINT.match(text, b - 1):
        # "।.5" and "?.env" keep their own full stop, after a space
        return re.sub(r"([।?!])\1+", r"\1", run[:-1]) + " ."
    if "." in run and (after.isdigit() or after == "/"):
        return run  # so do "..5" and "../src", and ".,5" must not become .5
    if run[-2] != "." and _STARTS_WITH_POINT.match(text, b - 1):
        return run  # so does ",.env"; "ok..then" is a slip
    if len(set(run)) == 1:
        if run[0] != ".":
            return run[0]
        # "..." stays an ellipsis, ".." is a slip, a longer dotted run is left alone.
        return "." if len(run) == 2 else run
    rest = run.replace(",", "")
    if not rest:
        return ","
    if "?" in rest or "!" in rest:
        rest = "".join(c for c in rest if c in "?!")
        return re.sub(r"(.)\1+", r"\1", rest)
    if "।" in rest and is_hindi_abbreviation(_core(text[_token_start(text, a):a]) + "."):
        return "।"  # the full stop belongs to "रु.", so the danda ends the sentence
    return rest[0]  # a danda and a full stop together: the first one stands


def _is_abbreviation(bare: str) -> bool:
    low = _norm(bare.lstrip(OPENERS))
    if low in _ABBREVIATIONS or low in _ABBREVIATIONS_LOCAL or is_hindi_abbreviation(low):
        return True
    parts = low.rstrip(".").split(".")  # a.m., p.m., u.s., e.g., i.e.
    return len(parts) > 1 and all(p.isalpha() and len(p) <= 2 for p in parts)


def ends_sentence(token: str) -> bool:
    """Whether a token closes its sentence, so the next word starts one: it ends in a full stop,
    a question or exclamation mark or a danda, and is not an ellipsis or an abbreviation (e.g.).
    Shared with the Roman script step (roman/convert.py), which capitalises the same way."""
    bare = token.rstrip(_CLOSERS)
    if not bare or bare[-1] not in _TERMINAL:
        return False
    if bare.endswith("...") or bare.endswith("…"):
        return False  # an ellipsis pauses, it does not end the sentence
    if bare[-1] == "." and _is_abbreviation(bare):
        return False
    return True


def _mark_capital(match: re.Match) -> str:
    """Put the space in "ok.Then", but leave a dotted name, a call, a SHOUTED suffix and कि.मी
    alone."""
    text, a, b = match.string, match.start(), match.end()
    before = text[_token_start(text, a):a]
    after = text[b:_token_end(text, b)]
    if "." in before or "(" in before or any(c in after for c in "(.@/_-"):
        return match.group(1)
    if len(after) >= 2 and after[:2].isupper() and after[:2].isascii():
        return match.group(1)  # Node.JS
    letters = re.match(f"[{_DEVA}]+", after)
    if letters and is_hindi_abbreviation(_core(f"{before}.{letters[0]}") + "."):
        return match.group(1)  # कि.मी, written without its last full stop
    return match.group(1) + " "


def _comma_space(match: re.Match) -> str:
    text, a = match.string, match.start()
    before = text[_token_start(text, a):a]
    if before.count("(") > before.count(")"):
        return ","  # f(a,b)
    return ", "


class BasicRefiner:
    name = "basic"
    last_warmup_error = ""  # nothing to warm up, nothing to be unreachable

    def __init__(self, fillers_extra: Iterable[str] = (), keep: Iterable[str] = ()) -> None:
        self.extra = frozenset(w for w in (_norm(_core(x)) for x in fillers_extra) if w)
        self.keep = frozenset(w for w in (_norm(_core(x)) for x in keep) if w)

    @classmethod
    def from_cfg(cls, cfg) -> "BasicRefiner":
        return cls(cfg.basic_fillers_extra, cfg.basic_keep)

    def is_filler(self, core: str) -> bool:
        """`core` is a token with its edge punctuation off, in its original case."""
        if not core or core not in (core.lower(), core.capitalize()):
            return False  # "ER" and "HM" are abbreviations
        low = _norm(core)
        if low in self.keep:
            return False
        return (low in self.extra or low in _HINDI_FILLERS
                or _ENGLISH_FILLER.fullmatch(low) is not None)

    # -- step 1 ------------------------------------------------------------------------------

    def _drop_fillers(self, line: str, removed: list[str], hole: str) -> str:
        """Replace each filler's letters with a hole and keep every mark around them; the holes
        are settled afterwards by `_settle_holes`, so no bracket or quote is ever lost."""
        toks = line.split()
        out: list[str] = []
        changed = False
        for i, tok in enumerate(toks):
            prev_core = _core(toks[i - 1]) if i else ""
            next_core = _core(toks[i + 1]) if i + 1 < len(toks) else ""
            near_digit = prev_core[-1:].isdigit() or next_core[:1].isdigit()
            if near_digit or not self.is_filler(_core(tok)):
                out.append(tok)
                continue
            changed = True
            removed.append(tok)
            lead = tok[:len(tok) - len(tok.lstrip(_EDGE))]
            # A filler's own ellipsis is a pause for the filler and goes with it.
            out.append((lead + hole + tok[len(tok.rstrip(_EDGE)):]).replace("…", ""))
        return " ".join(out) if changed else line

    # -- step 2 ------------------------------------------------------------------------------

    @staticmethod
    def _tidy(line: str) -> str:
        line = _HSPACE.sub(" ", line).strip()
        line = _LONE_I.sub("I", line)
        line = _SPACE_BEFORE.sub(r"\1", line)
        line = _PUNCT_RUN.sub(_collapse_run, line)
        line = _COMMA_LETTER.sub(_comma_space, line)
        line = _DANDA_ALNUM.sub(r"\1 ", line)
        line = _MARK_CAPITAL.sub(_mark_capital, line)
        return line

    # -- step 3 ------------------------------------------------------------------------------

    @staticmethod
    def _capitalise(line: str) -> str:
        out: list[str] = []
        at_start = True
        for tok in line.split(" "):
            if at_start and tok:
                lead = len(tok) - len(tok.lstrip(OPENERS))
                m = _PLAIN_WORD.fullmatch(tok[lead:])
                if m:
                    tok = tok[:lead] + tok[lead].upper() + tok[lead + 1:]
            if tok:
                at_start = ends_sentence(tok)
            out.append(tok)
        return " ".join(out)

    # -- step 4 ------------------------------------------------------------------------------

    @staticmethod
    def _end_mark(text: str) -> str:
        if not _LETTER.search(text):
            return text
        if _CODE_CALL.search(text):
            return text  # name(...) is code, not a sentence
        body = text.rstrip(_CLOSERS)
        tail = text[len(body):]
        if body and body[-1] in _TERMINAL + ";:":
            return text
        body = body.rstrip(",")
        has_latin, has_deva = _last_letter_token_scripts(body)
        mark = "।" if has_deva and not has_latin else "."
        if tail[:1] in ('"', "”"):
            return body + mark + tail  # "ok" becomes "ok."
        return body + tail + mark  # (ok) becomes (ok).

    def clean(self, text: str) -> tuple[str, list[str]]:
        """The four steps. Returns the cleaned text and the whitespace tokens removed as fillers."""
        removed: list[str] = []
        hole, blank = _free_sentinels(text)
        parts = [self._drop_fillers(ln, removed, hole) if ln.strip() else blank
                 for ln in text.split("\n")]
        joined = "\n".join(parts)
        if hole in joined:
            joined = _settle_holes(joined, hole)
        # A line that was only fillers leaves no blank line behind; a blank input line stays.
        lines = [ln.replace(blank, "") for ln in joined.split("\n")
                 if ln.strip() or blank in ln]
        lines = [self._capitalise(self._tidy(ln)) for ln in lines]
        return self._end_mark("\n".join(lines).strip()), removed

    # -- guard + Refiner protocol --------------------------------------------------------------

    @staticmethod
    def _kept_tokens(text: str, removed: list[str]) -> list[str]:
        """The input's whitespace tokens that are not one of the removed fillers."""
        pending = list(removed)
        kept: list[str] = []
        for tok in text.split():
            if tok in pending:
                pending.remove(tok)
            else:
                kept.append(tok)
        return kept

    def _expected_words(self, text: str, removed: list[str]) -> list[str]:
        """The input's content words: every token, minus those inside the removed fillers."""
        return [w for tok in self._kept_tokens(text, removed) for w in _tokenize(tok)]

    @staticmethod
    def _tokens_intact(kept: list[str], out: str) -> bool:
        """Every kept input token reappears with the same letters and digits. An output token
        may be a piece of an input token only where the piece before it ends in a mark (the
        space "ok.Then" gains); a token that merged with its neighbour, or split elsewhere,
        fails. Tokens with no letter or digit in them (a lone comma) may come and go."""
        pieces = out.split()
        j = 0
        for tok in kept:
            want = _skeleton(tok)
            if not want:
                continue
            acc = ""
            while len(acc) < len(want):
                while j < len(pieces) and not _skeleton(pieces[j]):
                    j += 1
                if j >= len(pieces):
                    return False
                if acc and not re.search(rf"[,.?!।{re.escape(_CLOSERS)}]\Z", pieces[j - 1]):
                    return False
                acc += _skeleton(pieces[j])
                j += 1
            if acc != want:
                return False
        return all(not _skeleton(p) for p in pieces[j:])

    def refine(self, text: str, mode: str) -> RefineResult:
        if mode not in MODES:
            raise ValueError(f"unknown refine mode: {mode}")
        if not text.strip():
            return RefineResult(text, False, "", self.name)
        out, removed = self.clean(text)

        def reject(reason: str) -> RefineResult:
            return RefineResult(text=text, used_fallback=True, reason=reason, backend=self.name)

        if not all(self.is_filler(_core(r)) for r in removed):
            return reject(REASON_WORD_DRIFT)
        kept = self._kept_tokens(text, removed)
        if _tokenize(out) != self._expected_words(text, removed):
            return reject(REASON_WORD_DRIFT)
        # This skeleton check does not see a digit-mark-digit merge (1..10 and 1.10 have the same
        # skeleton); the rule that never collapses a run between digits, and the exact digit-mark
        # check just below, are what protect numbers.
        if not self._tokens_intact(kept, out):
            return reject(REASON_WORD_DRIFT)
        if sorted(_DIGIT_MARK_DIGIT.findall(" ".join(kept))) != sorted(_DIGIT_MARK_DIGIT.findall(out)):
            return reject(REASON_WORD_DRIFT)
        # Judged against the input with the removed fillers taken out: "um um um um um भाई" is
        # a Hindi word either way, however Latin the filler-laden input looked.
        if out and script_flipped("clean", " ".join(kept), out):
            return reject(REASON_SCRIPT_FLIP)
        return RefineResult(text=out, used_fallback=False, reason="", backend=self.name)

    def warmup(self, timeout_s: float | None = None) -> float:
        return 0.0
