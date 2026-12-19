"""The Basic clean-up tier: deterministic rules, no model, cannot invent a word.

Four steps, in this order, and nothing else:

1. Remove standalone non-lexical fillers (um, uh, hmm, अं, हम्म ...) as whole tokens.
2. Tidy whitespace and punctuation, and write the English word "i" as "I".
3. Capitalise the first letter of each sentence when it is a plain Latin word.
4. Add a closing mark when there is none: "।" when the last sentence is mostly Devanagari,
   else ".".

Lexical words that are only sometimes fillers (like, you know, matlab, toh, basically, so, na)
are never touched: telling the two uses apart needs a model, which is the Smart tier's job.

After the four steps the result is checked against the input. The content words of the output
must equal the content words of the input minus the fillers that were removed, in the same
order and in the same script. Any mismatch returns the input unchanged and names the reason,
the same contract the Ollama refiner has. Devanagari is compared NFC-normalised and is never
matched with \\w or \\b.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from ..textnorm import _ABBREVIATIONS
from ..textstats import _tokenize
from .base import MODES, REASON_SCRIPT_FLIP, REASON_WORD_DRIFT, RefineResult
from .ollama_refiner import script_flipped

# English: the listed sounds, plus their stretched spellings (ummm, uhhh, hmmm, ahh). Matched
# against the whole token only. "err" and "huh" are real words and are not matched.
_ENGLISH_FILLER = re.compile(r"(?:u+h*m+|u+h+|h+m+|m{2,}|a+h+|erm+|er)")
_HINDI_FILLERS = frozenset(unicodedata.normalize("NFC", w)
                           for w in ("अं", "अम्म", "उम्म", "हम्म", "हं"))

# Devanagari letters and signs, without the danda (U+0964), double danda and the digits.
_DEVA = "ऀ-ॣॱ-ॿ"
_LETTER = re.compile(rf"[A-Za-z{_DEVA}]")
_TERMINAL = ".?!।॥…"
_CLOSERS = "\"'”’)]}"
_OPENERS = "\"'“‘([{"
# What a filler token may carry around its core: sentence punctuation and quotes.
_EDGE = " \t.,;:!?()[]{}\"'“”‘’।॥…"

_HSPACE = re.compile(r"[ \t]+")
_SPACE_BEFORE = re.compile(r"[ \t]+([,.?!।])")
_PUNCT_RUN = re.compile(r"[,.?!।]{2,}")
_COMMA_LETTER = re.compile(rf"(,)(?=[A-Za-z{_DEVA}])")
_DANDA_ALNUM = re.compile(rf"(।)(?=[A-Za-z0-9{_DEVA}])")
_MARK_CAPITAL = re.compile(rf"(?<=[a-z{_DEVA}])([.?!])(?=[A-Z{_DEVA}])")
_LONE_I = re.compile(r"(?<![A-Za-z0-9_'’\-.@/#:])i(?![A-Za-z0-9_\-])")
_PLAIN_WORD = re.compile(r"([a-z][a-z'’\-]*)([^A-Za-z0-9" + _DEVA + r"]*)")


def _norm(word: str) -> str:
    return unicodedata.normalize("NFC", word).casefold()


def _core(token: str) -> str:
    return _norm(token.strip(_EDGE))


def _collapse_run(match: re.Match) -> str:
    run = match.group(0)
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


def _ends_sentence(token: str) -> bool:
    bare = token.rstrip(_CLOSERS)
    if not bare or bare[-1] not in _TERMINAL:
        return False
    if bare.endswith("...") or bare.endswith("…"):
        return False  # an ellipsis pauses, it does not end the sentence
    if bare[-1] == "." and bare.casefold() in _ABBREVIATIONS:
        return False
    return True


class BasicRefiner:
    name = "basic"
    last_warmup_error = ""  # nothing to warm up, nothing to be unreachable

    def __init__(self, fillers_extra: Iterable[str] = (), keep: Iterable[str] = ()) -> None:
        self.extra = frozenset(w for w in (_core(x) for x in fillers_extra) if w)
        self.keep = frozenset(w for w in (_core(x) for x in keep) if w)

    @classmethod
    def from_cfg(cls, cfg) -> "BasicRefiner":
        return cls(cfg.basic_fillers_extra, cfg.basic_keep)

    def is_filler(self, core: str) -> bool:
        if not core or core in self.keep:
            return False
        return (core in self.extra or core in _HINDI_FILLERS
                or _ENGLISH_FILLER.fullmatch(core) is not None)

    # -- step 1 ------------------------------------------------------------------------------

    def _drop_fillers(self, line: str, removed: list[str]) -> str:
        kept: list[str] = []
        changed = False
        for tok in line.split():
            if not self.is_filler(_core(tok)):
                kept.append(tok)
                continue
            changed = True
            removed.append(tok)
            marks = re.search(rf"([{re.escape(_TERMINAL)}]+)[{re.escape(_CLOSERS)}]*$", tok)
            if marks and kept and not _ends_sentence(kept[-1]):
                # "we ship on Monday, um." keeps the full stop the filler was carrying.
                kept[-1] = kept[-1].rstrip(",;:") + marks.group(1)
        return " ".join(kept) if changed else line

    # -- step 2 ------------------------------------------------------------------------------

    @staticmethod
    def _tidy(line: str) -> str:
        line = _HSPACE.sub(" ", line).strip()
        line = _LONE_I.sub("I", line)
        line = _SPACE_BEFORE.sub(r"\1", line)
        line = _PUNCT_RUN.sub(_collapse_run, line)
        line = _COMMA_LETTER.sub(r"\1 ", line)
        line = _DANDA_ALNUM.sub(r"\1 ", line)
        line = _MARK_CAPITAL.sub(r"\1 ", line)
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
        body = text.rstrip(_CLOSERS)
        closers = text[len(body):]
        if body and body[-1] in _TERMINAL + ";:":
            return text
        body = body.rstrip(",")
        cut = max((body.rfind(c) for c in _TERMINAL), default=-1)
        words = [w for w in body[cut + 1:].split() if _LETTER.search(w)]
        deva = [bool(re.search(f"[{_DEVA}]", w)) for w in words]
        latin = [bool(re.search("[A-Za-z]", w)) for w in words]
        n_deva, n_latin = sum(deva), sum(latin)
        if n_deva != n_latin:
            hindi = n_deva > n_latin
        else:
            hindi = bool(words) and deva[-1] and not latin[-1]
        return body + ("।" if hindi else ".") + closers

    def clean(self, text: str) -> tuple[str, list[str]]:
        """The four steps. Returns the cleaned text and the whitespace tokens removed as fillers."""
        removed: list[str] = []
        lines = [self._drop_fillers(ln, removed) for ln in text.split("\n")]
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

    def refine(self, text: str, mode: str) -> RefineResult:
        if mode not in MODES:
            raise ValueError(f"unknown refine mode: {mode}")
        if not text.strip():
            return RefineResult(text, False, "", self.name)
        out, removed = self.clean(text)

        def reject(reason: str) -> RefineResult:
            return RefineResult(text=text, used_fallback=True, reason=reason, backend=self.name)

        if not all(self.is_filler(_norm(w)) for r in removed for w in _tokenize(r)):
            return reject(REASON_WORD_DRIFT)
        if _tokenize(out) != self._expected_words(text, removed):
            return reject(REASON_WORD_DRIFT)
        # Judged against the input with the removed fillers taken out: "um um um um um भाई" is
        # a Hindi word either way, however Latin the filler-laden input looked.
        kept_text = " ".join(self._kept_tokens(text, removed))
        if out and script_flipped("clean", kept_text, out):
            return reject(REASON_SCRIPT_FLIP)
        return RefineResult(text=out, used_fallback=False, reason="", backend=self.name)

    def warmup(self, timeout_s: float | None = None) -> float:
        return 0.0
