"""Scoring primitives for the Hindi/Hinglish ASR bake-off.

All text handling is Unicode-aware and works on NFC-normalised code points, never on raw bytes
or a `\\w`/`\\b` regex. A nukta-bearing character such as ज़ (Devanagari JA, U+091C, plus the
combining nukta, U+093C) does not compose into a single code point under NFC: that composition
is on Unicode's own exclusion list. The point of normalising is not to collapse it to one code
point, it is that every sane input form (typed, pasted, or produced by an ASR model) still
normalises to the same two-code-point sequence, so comparing after NFC is what makes ज़ match ज़
regardless of which form either string arrived in.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple


@dataclass(frozen=True)
class Passage:
    """One bake-off passage as parsed from a markdown manifest."""

    categories: list[str]
    names: list[str]
    reference: str


# -----------------------------------------------------------------------------
# Manifest parsing
# -----------------------------------------------------------------------------

_RE_PASSAGE_HEADER = re.compile(r"^##\s+(P\d+)\s*$")


def load_passages(path: Path) -> OrderedDict[str, Passage]:
    """Parse `## P<id> / Categories: / Names: / Reference:` blocks.

    Empty `Categories:` or `Names:` lines become empty lists. `Reference:` is a single line:
    there is no continuation-line support, matching the reference scorer's own parser exactly.
    The returned mapping preserves the order in which passages appear in the file.
    """
    passages: OrderedDict[str, Passage] = OrderedDict()
    current_id: str | None = None
    current_categories: list[str] = []
    current_names: list[str] = []
    current_reference: str = ""

    def flush() -> None:
        nonlocal current_id
        if current_id is None:
            return
        passages[current_id] = Passage(
            categories=current_categories,
            names=current_names,
            reference=current_reference,
        )

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip("\n\r")
        header_match = _RE_PASSAGE_HEADER.match(line)
        if header_match:
            flush()
            current_id = header_match.group(1)
            current_categories = []
            current_names = []
            current_reference = ""
            continue
        if line.startswith("##"):
            # A "##" line that is not a valid "## P<n>" header (a markdown subsection, a typo,
            # trailing words after the id) is not part of the passage format at all. Flush and
            # end the current passage here rather than let Categories:/Names:/Reference: lines
            # that follow it keep being folded into a passage they no longer visually belong to.
            flush()
            current_id = None
            continue
        if current_id is None:
            continue
        if line.startswith("Categories:"):
            value = line.split(":", 1)[1].strip()
            current_categories = [p.strip() for p in value.split(",") if p.strip()]
        elif line.startswith("Names:"):
            value = line.split(":", 1)[1].strip()
            current_names = [p.strip() for p in value.split(",") if p.strip()]
        elif line.startswith("Reference:"):
            current_reference = line.split(":", 1)[1].strip()

    flush()
    return passages


# -----------------------------------------------------------------------------
# Tokenisation
# -----------------------------------------------------------------------------

# Matches the reference scorer's own PUNCT set exactly, plus the Devanagari double danda (U+0965,
# "॥") as a documented extension: a couplet in the bake-off passages occasionally closes with
# it, and it should strip the same way the single danda (।, U+0964) already does. Built with
# chr() for the dashes so the em-dash (U+2014) never appears as a literal character in source,
# per house style (CONTRIBUTING.md): only src/sayso/textnorm.py may carry that literal.
_PUNCT = (
    "।.,!?;:'\"()[]{}"
    + chr(0x2014)
    + chr(0x2013)
    + "-…‘’“”"
    + "॥"
)


def _strip_edge_punctuation(token: str) -> str:
    return token.strip(_PUNCT)


def tokenize(text: str) -> list[str]:
    """NFC-normalise `text`, split on whitespace, and strip leading/trailing punctuation.

    Matches the reference scorer's own `tokenize`, plus the `॥` extension noted on `_PUNCT` above.
    Only characters in `_PUNCT` are stripped, so a percent sign ("%") is never stripped even
    though it is Unicode category Po like most punctuation: "50%" stays "50%".
    """
    normalised = unicodedata.normalize("NFC", text)
    tokens: list[str] = []
    for raw in normalised.split():
        cleaned = _strip_edge_punctuation(raw)
        if cleaned:
            tokens.append(cleaned)
    return tokens


# -----------------------------------------------------------------------------
# Script classification
# -----------------------------------------------------------------------------

_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _is_devanagari(token: str) -> bool:
    """True when `token` contains at least one Devanagari code point."""
    return bool(_DEVANAGARI_RE.search(token))


def _is_latin(token: str) -> bool:
    """True when `token` is Latin script, not merely Latin-spelled.

    Matches the reference scorer's own `is_latin`: a Latin letter is present AND no Devanagari
    code point is present. This is a script test, not a spelling test, on purpose: a
    misspelled Latin word (e.g. a hypothesis token "invoise" for a reference "invoice") still
    counts as English kept in Latin script, because the failure mode this metric exists to
    catch is a word coming back transliterated into Devanagari, not a word coming back
    misspelled.
    """
    return bool(_LATIN_RE.search(token)) and not _is_devanagari(token)


# -----------------------------------------------------------------------------
# Edit-distance alignment (word error rate)
# -----------------------------------------------------------------------------


class EditOp(NamedTuple):
    """One step of a Levenshtein edit path.

    `ref_token` is `None` for an `"ins"` op (nothing on the reference side); `hyp_token` is
    `None` for a `"del"` op (nothing on the hypothesis side). Both are set for `"match"` and
    `"sub"`.
    """

    kind: str  # "match" | "sub" | "del" | "ins"
    ref_token: str | None
    hyp_token: str | None


def _alignment(ref: list[str], hyp: list[str]) -> list[EditOp]:
    """Return the Levenshtein edit path between two token sequences, used for word error rate."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = minimum edits to align ref[:i] with hyp[:j]
    dp: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + sub_cost,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )

    path: list[EditOp] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            path.append(EditOp("match", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            path.append(EditOp("sub", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            path.append(EditOp("del", ref[i - 1], None))
            i -= 1
        else:
            path.append(EditOp("ins", None, hyp[j - 1]))
            j -= 1

    path.reverse()
    return path


# -----------------------------------------------------------------------------
# difflib alignment (English-kept / transliteration / name scoring)
# -----------------------------------------------------------------------------


def align_ref_to_hyp(ref: list[str], hyp: list[str]) -> list[list[str]]:
    """For each reference token, the hypothesis tokens `difflib` considers aligned to it.

    Ported from the reference scorer's function of the same name (stdlib `difflib`, no new
    dependency). Deliberately not the same alignment as `_alignment`'s Levenshtein path: a
    `SequenceMatcher` "replace" opcode maps *every* reference token in that block to the
    *entire* hypothesis block, not a truncated one-to-one pairing. That is what makes a
    many-words-merged-into-one hypothesis score correctly. If a backend renders 8 reference
    words as fewer hypothesis tokens, a one-to-one edit alignment pairs off only as many
    positions as the shorter side allows and silently drops the rest as insertions or
    deletions; this function instead gives all 8 reference positions the same merged block to
    check English-kept/transliteration against, so all 8 are counted, not just however many a
    1:1 pairing happened to reach.
    """
    aligned: list[list[str]] = [[] for _ in ref]
    matcher = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                aligned[i1 + k] = [hyp[j1 + k]]
        elif tag == "replace":
            block = hyp[j1:j2]
            for k in range(i1, i2):
                aligned[k] = list(block)
        elif tag == "delete":
            for k in range(i1, i2):
                aligned[k] = []
        # "insert" has no reference index to record against.
    return aligned


def _name_hits(names: list[str], hyp_tokens: list[str]) -> tuple[int, int]:
    """Per-name, case-insensitive exact-match count against the hypothesis tokens.

    Matches the reference scorer's own `name_hits` exactly, with one addition: each name is
    NFC-normalised before the comparison, the same normalisation `tokenize` already applies to
    every hypothesis token, so a manifest name typed in a different but Unicode-equivalent form
    still matches.
    """
    hyp_lower = {t.lower() for t in hyp_tokens}
    hits = 0
    for name in names:
        if unicodedata.normalize("NFC", name).lower() in hyp_lower:
            hits += 1
    return hits, len(names)


# -----------------------------------------------------------------------------
# Accumulator
# -----------------------------------------------------------------------------

class Accumulator:
    """Accumulates per-candidate (or per-category) scoring statistics."""

    def __init__(self) -> None:
        self._total_ref_tokens = 0
        self._total_edits = 0
        self._latin_ref_tokens = 0
        self._latin_kept = 0
        self.translit_count = 0
        self._name_hits = 0
        self._name_total = 0
        self._latencies: list[float] = []
        self._vrams: list[float] = []
        self._passages = 0
        self._failures = 0
        self._errors: list[str] = []
        self._passage_ids: set[str] = set()

    def add(
        self,
        ref_tokens: list[str],
        hyp_tokens: list[str],
        names: list[str],
        *,
        passage_id: str | None = None,
        latency_s: float | None = None,
        vram_gb: float | None = None,
        error: str | None = None,
    ) -> None:
        """Add one passage's worth of reference/hypothesis tokens.

        `error`, when not `None`, marks this passage as a failed transcription attempt: the
        caller is expected to have passed empty `hyp_tokens`, so every reference token scores
        as a deletion and every tagged name scores as missed (a full miss, never silently
        dropped from the totals). The failure itself is still counted separately
        (`failures()`) and its message kept (`error_messages()`) so a report can show how many
        passages a candidate actually failed on, and why. `latency_s`/`vram_gb` are recorded
        only when `error is None`: a failed call's "latency" is however long it took to fail,
        not a real transcription time, and would skew `latency_p50()`/`mean_vram_gb()` with a
        number that means something different from every other sample in the same stats.
        """
        path = _alignment(ref_tokens, hyp_tokens)
        self._total_ref_tokens += max(len(ref_tokens), 1)
        self._total_edits += sum(1 for op in path if op.kind != "match")

        aligned = align_ref_to_hyp(ref_tokens, hyp_tokens)
        for ref_token, hyp_block in zip(ref_tokens, aligned):
            if not _is_latin(ref_token):
                continue
            self._latin_ref_tokens += 1
            if any(_is_latin(tok) for tok in hyp_block):
                self._latin_kept += 1
            elif hyp_block and all(_is_devanagari(tok) for tok in hyp_block):
                self.translit_count += 1

        hits, total = _name_hits(names, hyp_tokens)
        self._name_hits += hits
        self._name_total += total

        self._passages += 1
        if error is not None:
            self._failures += 1
            self._errors.append(error)
        if passage_id is not None:
            self._passage_ids.add(passage_id)

        if error is None:
            if latency_s is not None:
                self._latencies.append(latency_s)
            if vram_gb is not None:
                self._vrams.append(vram_gb)

    def wer(self) -> float | None:
        """Aggregate word error rate, or None when nothing has ever been added."""
        if self._total_ref_tokens == 0:
            return None
        return self._total_edits / self._total_ref_tokens

    def eng_kept_rate(self) -> float | None:
        """Share of reference Latin-script tokens that stayed in Latin script."""
        if self._latin_ref_tokens == 0:
            return None
        return self._latin_kept / self._latin_ref_tokens

    def eng_kept_counts(self) -> tuple[int, int]:
        """(kept, total) behind `eng_kept_rate()`, for a report's `n (k/total)` display."""
        return self._latin_kept, self._latin_ref_tokens

    def name_accuracy(self) -> float | None:
        """Exact-match, per-name, case-insensitive name accuracy over all tagged names."""
        if self._name_total == 0:
            return None
        return self._name_hits / self._name_total

    def name_accuracy_counts(self) -> tuple[int, int]:
        """(hits, total) behind `name_accuracy()`, for a report's `n (k/total)` display."""
        return self._name_hits, self._name_total

    def passages(self) -> int:
        """Total number of `.add()` calls (successes and failures both)."""
        return self._passages

    def failures(self) -> int:
        """Number of `.add()` calls made with `error` set."""
        return self._failures

    def error_messages(self) -> list[str]:
        """The `error` text from every failed `.add()` call, in the order they were added."""
        return list(self._errors)

    def error_summary(self) -> str:
        """`error_messages()`, grouped: a repeated message renders once, as `"msg (x3)"`.

        A candidate that fails the same way on every item (the common case: one broken model
        load, not 40 unrelated crashes) should not fill a report row with 40 copies of one message.
        """
        counts: "OrderedDict[str, int]" = OrderedDict()
        for message in self._errors:
            counts[message] = counts.get(message, 0) + 1
        return "; ".join(
            f"{message} (x{count})" if count > 1 else message for message, count in counts.items()
        )

    @property
    def scored_passage_ids(self) -> frozenset[str]:
        """The set of `passage_id`s this accumulator has scored, when the caller supplied one."""
        return frozenset(self._passage_ids)

    def latency_p50(self) -> float | None:
        return self._percentile(self._latencies, 0.5)

    def latency_p90(self) -> float | None:
        return self._percentile(self._latencies, 0.9)

    def mean_vram_gb(self) -> float | None:
        if not self._vrams:
            return None
        return sum(self._vrams) / len(self._vrams)

    @staticmethod
    def _percentile(values: list[float], p: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        n = len(ordered)
        idx = (n - 1) * p
        low = int(idx)
        high = min(low + 1, n - 1)
        fraction = idx - low
        return ordered[low] + (ordered[high] - ordered[low]) * fraction


# -----------------------------------------------------------------------------
# Gate rule
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class GateResult:
    """Outcome of the model-track decision gate for one candidate vs a baseline."""

    passed: bool
    reason: str


def passes_gate(baseline: Accumulator, candidate: Accumulator) -> GateResult:
    """Apply the model-track rule: pass iff names strictly improve AND English is not lost.

    Returns a "cannot judge" failure, never raises, whenever the two sides are not actually
    comparable:

    - either side failed one or more passages. A failure scores as a full miss (see
      `Accumulator.add`), which under-scores that side rather than reporting what it actually
      would have transcribed; a baseline degraded by transient errors would otherwise let a
      merely-equal (or worse) candidate look like a strict improvement, and a candidate with its
      own failures could just as easily look like a false regression. Neither is a real
      comparison, so both directions "cannot judge" rather than one being a false PASS and the
      other a misleading FAIL.
    - they scored different passage sets -- including one side tracking passage ids at all and
      the other not, which is itself a sign the two runs are not the same comparison. The
      no-name-tagged-passages and one-sided-English-kept-undefined checks below only fire when
      this id-tracking check does not: without passage ids (an accumulator built by hand, as
      most unit tests do below), those checks are the only signal available.
    - either side has no name-tagged passages at all.
    - exactly one side's English-kept rate is undefined (no Latin-script reference tokens scored
      on that side, so there is nothing to compare the other side's rate against; both sides
      undefined is fine, there is nothing to lose either way).
    """
    if baseline.failures() > 0:
        return GateResult(
            False,
            "cannot judge gate: baseline failed "
            f"{baseline.failures()} of {baseline.passages()} passages",
        )
    if candidate.failures() > 0:
        return GateResult(
            False,
            "cannot judge gate: candidate failed "
            f"{candidate.failures()} of {candidate.passages()} passages",
        )

    baseline_ids = baseline.scored_passage_ids
    candidate_ids = candidate.scored_passage_ids
    if bool(baseline_ids) != bool(candidate_ids):
        return GateResult(
            False, "cannot judge gate: only one side tracked passage ids"
        )
    if baseline_ids and candidate_ids and baseline_ids != candidate_ids:
        return GateResult(
            False, "cannot judge gate: candidate and baseline scored different passage sets"
        )

    baseline_names = baseline.name_accuracy()
    candidate_names = candidate.name_accuracy()
    if baseline_names is None or candidate_names is None:
        return GateResult(False, "cannot judge gate: no name-tagged passages")

    if not (candidate_names > baseline_names):
        return GateResult(False, "name accuracy not improved over baseline")

    baseline_eng = baseline.eng_kept_rate()
    candidate_eng = candidate.eng_kept_rate()
    if (baseline_eng is None) != (candidate_eng is None):
        return GateResult(
            False, "cannot judge gate: English-kept rate undefined for only one side"
        )
    if candidate_eng is not None and baseline_eng is not None and candidate_eng < baseline_eng:
        return GateResult(False, "English kept rate lower than baseline")

    return GateResult(True, "names improved and English kept")
