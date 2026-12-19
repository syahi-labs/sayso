"""The Basic clean-up tier: deterministic rules, no model, cannot invent a word.

Four steps, in this order, and nothing else:

1. Remove standalone non-lexical fillers (um, uh, hmm, अं, हम्म ...) as whole tokens.
2. Tidy whitespace and punctuation, and write the English word "i" as "I".
3. Capitalise the first letter of each sentence when it is a plain Latin word.
4. Add a closing mark when there is none: "।" when the last word is Devanagari, else ".".
   That is the rule `textnorm.fix_sentence_enders` applies afterwards in `finalize`, so the two
   never disagree.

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
the same contract the Ollama refiner has. Devanagari is compared NFC-normalised and is never
matched with \\w or \\b.

Known limits: a brand written in lower case (git, iphone) gets a capital at a sentence start;
a lone "i" in code or a list is written "I"; a sentence-final abbreviation is read as an
abbreviation, so the next word is not capitalised.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from ..textnorm import _ABBREVIATIONS, _last_letter_token_scripts
from ..textstats import _tokenize
from .base import MODES, REASON_SCRIPT_FLIP, REASON_WORD_DRIFT, RefineResult
from .ollama_refiner import script_flipped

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
_OPENERS = "\"'“‘([{"
# Straight quotes map to themselves: an opener is cancelled by any later copy of the same quote
# in the filler token's own trailing run, which is safe because the run holds no letters.
_CLOSER_OF = {"(": ")", "[": "]", "{": "}", "\"": "\"", "'": "'", "“": "”", "‘": "’"}
# What a filler token may carry around its core: sentence punctuation and quotes.
_EDGE = " \t.,;:!?()[]{}\"'“”‘’।॥…"

_HSPACE = re.compile(r"[ \t]+")
_SPACE_BEFORE = re.compile(r"[ \t]+([,.?!।])")
_PUNCT_RUN = re.compile(r"[,.?!।]{2,}")
_COMMA_LETTER = re.compile(rf"(,)(?=[A-Za-z{_DEVA}])")
_DANDA_ALNUM = re.compile(rf"(।)(?=[A-Za-z0-9{_DEVA}])")
_MARK_CAPITAL = re.compile(rf"(?<=[a-z{_DEVA}])([.?!])(?=[A-Z{_DEVA}])")
_LONE_I = re.compile(r"(?<![A-Za-z0-9_'’\-.@/#:])i(?![A-Za-z0-9_\-]|[./@:][A-Za-z])")
_DIGIT_MARK_DIGIT = re.compile(r"(?<=[0-9])[^\w\s]+(?=[0-9])")
_CODE_CALL = re.compile(r"[A-Za-z0-9_.]\([^()]*\)\Z")
# Abbreviations whose full stop does not end a sentence, on top of the shared list in textnorm.
_ABBREVIATIONS_LOCAL = {"prof.", "inc.", "ltd.", "co.", "corp.", "dept.", "govt."}
_PLAIN_WORD = re.compile(r"([a-z][a-z'’\-]*)([^A-Za-z0-9" + _DEVA + r"]*)")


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
    return rest[0]  # a danda and a full stop together: the first one stands


def _is_abbreviation(bare: str) -> bool:
    low = bare.lstrip(_OPENERS).casefold()
    if low in _ABBREVIATIONS or low in _ABBREVIATIONS_LOCAL:
        return True
    parts = low.rstrip(".").split(".")  # a.m., p.m., u.s., e.g., i.e.
    return len(parts) > 1 and all(p.isalpha() and len(p) <= 2 for p in parts)


def _ends_sentence(token: str) -> bool:
    bare = token.rstrip(_CLOSERS)
    if not bare or bare[-1] not in _TERMINAL:
        return False
    if bare.endswith("...") or bare.endswith("…"):
        return False  # an ellipsis pauses, it does not end the sentence
    if bare[-1] == "." and _is_abbreviation(bare):
        return False
    return True


def _mark_capital(match: re.Match) -> str:
    """Put the space in "ok.Then", but leave a dotted name, a call or a SHOUTED suffix alone."""
    text, a, b = match.string, match.start(), match.end()
    before = text[_token_start(text, a):a]
    after = text[b:_token_end(text, b)]
    if "." in before or "(" in before or any(c in after for c in "(.@/_-"):
        return match.group(1)
    if len(after) >= 2 and after[:2].isupper() and after[:2].isascii():
        return match.group(1)  # Node.JS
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

    def _survivors(self, toks: list[str], start: int = 0) -> list[str]:
        """The tokens `_drop_fillers` keeps (a filler's own closers do not count as later ones)."""
        out = []
        for i in range(start, len(toks)):
            tok = toks[i]
            prev_core = _core(toks[i - 1]) if i else ""
            next_core = _core(toks[i + 1]) if i + 1 < len(toks) else ""
            if prev_core[-1:].isdigit() or next_core[:1].isdigit() or not self.is_filler(_core(tok)):
                out.append(tok)
        return out

    def _drop_fillers(self, line: str, removed: list[str], carry: list[str],
                      after: str = "") -> str:
        toks = line.split()
        kept: list[str] = []
        changed = False
        pending = carry[0]  # openers a removed filler carried, owed to the next kept token
        for i, tok in enumerate(toks):
            prev_core = _core(toks[i - 1]) if i else ""
            next_core = _core(toks[i + 1]) if i + 1 < len(toks) else ""
            near_digit = prev_core[-1:].isdigit() or next_core[:1].isdigit()
            if near_digit or not self.is_filler(_core(tok)):
                lead_off = tok.lstrip(",;:")
                if pending and any(c.isalnum() for c in lead_off):
                    # "(um, ok)" keeps its bracket on "ok"; a comma that led "(um ,ok)" goes.
                    # Only an opener whose closer still comes later is kept ("ok (um" + newline
                    # + "New para" drops it). A bare ",," or ":)" token waits for a real word.
                    rest = self._survivors(toks, i + 1)
                    later = " ".join([lead_off] + rest) + "\n" + after
                    keep_open = ""
                    for ch in pending:
                        pos = later.find(_CLOSER_OF[ch])
                        if pos >= 0:
                            keep_open += ch
                            later = later[:pos] + later[pos + 1:]
                    tok = keep_open + lead_off
                    pending = ""
                    changed = True
                kept.append(tok)
                continue
            changed = True
            removed.append(tok)
            lead = tok[:len(tok) - len(tok.lstrip(_OPENERS))]
            tail = tok[len(tok.rstrip(_EDGE)):]
            for ch in lead:
                # "(um)" opens and closes on the filler itself; punctuation may sit between
                # the closer and the end of the token ("(um),", '"um".', "(उम्म)।").
                if _CLOSER_OF[ch] in tail:
                    tail = tail.replace(_CLOSER_OF[ch], "", 1)
                else:
                    pending += ch
            # What is left of the tail may close an opener an earlier filler left pending:
            # "(um, um) ok" removes both and the bracket with them.
            spent = ""
            for ch in tail:
                for k in range(len(pending) - 1, -1, -1):
                    if _CLOSER_OF[pending[k]] == ch:
                        pending = pending[:k] + pending[k + 1:]
                        spent += ch
                        break
            m = re.search(rf"([.?!।॥]*)[…]*([{re.escape(_CLOSERS)}]*)\Z", tok)
            marks, closers = m.group(1), m.group(2)
            for ch in spent:  # a closer that shut a pending opener is not carried back
                closers = closers.replace(ch, "", 1)
            if kept and marks and not _ends_sentence(kept[-1]):
                # "we ship on Monday, um." keeps the full stop the filler was carrying, in the
                # script of the word it now follows.
                prev_letters = [c for c in kept[-1] if _LETTER.match(c)]
                if marks == "." and prev_letters and re.match(f"[{_DEVA}]", prev_letters[-1]):
                    marks = "।"
                kept[-1] = kept[-1].rstrip(",;:") + marks
            # A filler with its own opener "(um)" takes its closer with it; only a stray closer
            # ('"ठीक है um."') belongs to an earlier opener and is carried back.
            if kept and closers and tok[:1] not in _OPENERS \
                    and not kept[-1].endswith(closers):
                kept[-1] += closers  # '"ठीक है um."' keeps its closing quote
        carry[0] = pending
        return " ".join(kept) if changed else line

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
                lead = len(tok) - len(tok.lstrip(_OPENERS))
                m = _PLAIN_WORD.fullmatch(tok[lead:])
                if m:
                    tok = tok[:lead] + tok[lead].upper() + tok[lead + 1:]
            if tok:
                at_start = _ends_sentence(tok)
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
        lines = []
        carry = [""]  # an opener left by a filler at a line end is owed to the next line
        src = text.split("\n")
        for n, ln in enumerate(src):
            new = self._drop_fillers(ln, removed, carry, "\n".join(
                " ".join(self._survivors(x.split())) for x in src[n + 1:]))
            if ln.strip() and not new.strip():
                continue  # a line that was only fillers leaves no blank line behind
            lines.append(new)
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
