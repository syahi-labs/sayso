"""How well Sayso writes Hindi words in Roman script, on made-up Hinglish lines.

Reads the tab-separated sets in tests/fixtures/hindi_script/ (id, the line as Sayso's engine
outputs it, a hand-written Roman reference) and prints, per set:

- word accuracy over the Devanagari words of the input (the words the setting converts), and over
  every word (Latin words, numbers and addresses are copied through, so they always match);
- the English-loanword recovery rate: of the words marked {like this} in the reference (an English
  word the engine wrote in Devanagari), how many came back with their English spelling;
- how many lines were left unconverted (fail closed) and why;
- the conversion time per line on this machine's CPU.

A reference token may list accepted spellings separated by "|" (hoon|hun|hu). Case, edge
punctuation and the danda versus the full stop are ignored. No network, no model.

    uv run python scripts/eval_hindi_script.py              # every set
    uv run python scripts/eval_hindi_script.py --misses 20  # and the first 20 wrong words
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sayso.roman import to_roman  # noqa: E402
from sayso.roman.rules import is_devanagari_letter  # noqa: E402

SETS = ROOT / "tests" / "fixtures" / "hindi_script"


def _edge(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "PS" and ch not in "#@"


def core(token: str) -> str:
    """A token without its edge punctuation, NFC and casefolded."""
    i, j = 0, len(token)
    while i < j and _edge(token[i]):
        i += 1
    while j > i and _edge(token[j - 1]):
        j -= 1
    return unicodedata.normalize("NFC", token[i:j]).casefold()


def accepted(ref_token: str) -> tuple[set[str], bool]:
    """(accepted spellings, is a marked English loanword) for one reference token."""
    loan = "{" in ref_token and "}" in ref_token
    body = ref_token.replace("{", "").replace("}", "")
    return {core(alt) for alt in core(body).split("|")}, loan


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def read_set(path: Path) -> list[tuple[str, str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rid, text, ref = line.split("\t")
            rows.append((rid, _nfc(text), _nfc(ref)))
    return rows


def evaluate(rows, misses: list) -> dict:
    stats = Counter()
    reasons = Counter()
    times = []
    for rid, text, ref in rows:
        t0 = time.perf_counter()
        result = to_roman(text, capitalize=True)
        times.append((time.perf_counter() - t0) * 1000)
        if result.reason:
            reasons[result.reason] += 1
        src, out, want = text.split(), result.text.split(), ref.split()
        if not (len(src) == len(out) == len(want)):
            stats["misaligned"] += 1
            continue
        stats["lines"] += 1
        for s, o, w in zip(src, out, want):
            ok_set, loan = accepted(w)
            ok = core(o) in ok_set
            stats["words"] += 1
            stats["words_ok"] += ok
            if any(is_devanagari_letter(c) for c in s):
                stats["deva"] += 1
                stats["deva_ok"] += ok
                if not ok:
                    misses.append((rid, s, o, w))
            if loan:
                stats["loan"] += 1
                stats["loan_ok"] += ok
    stats["times"] = times
    stats["reasons"] = reasons
    return stats


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--misses", type=int, default=0, help="print this many wrong words")
    parser.add_argument("sets", nargs="*", help="set files (default: every .tsv in the folder)")
    args = parser.parse_args(argv)
    paths = [Path(p) for p in args.sets] or sorted(SETS.glob("*.tsv"))
    to_roman("पहला शब्द")  # build the tables once, outside the timing
    for path in paths:
        misses: list = []
        s = evaluate(read_set(path), misses)
        times = s["times"]
        pct = lambda a, b: f"{100 * s[a] / s[b]:.1f}% ({s[a]}/{s[b]})" if s[b] else "n/a"
        print(f"{path.name}: {s['lines']} lines")
        print(f"  Devanagari words right: {pct('deva_ok', 'deva')}")
        print(f"  all words right:        {pct('words_ok', 'words')}")
        print(f"  English loanwords back: {pct('loan_ok', 'loan')}")
        failed = ", ".join(f"{k} {v}" for k, v in sorted(s["reasons"].items())) or "none"
        print(f"  left unconverted:       {sum(s['reasons'].values())} ({failed})")
        if s["misaligned"]:
            print(f"  misaligned lines:       {s['misaligned']}")
        print(f"  ms per line: median {statistics.median(times):.3f}, "
              f"p95 {sorted(times)[int(0.95 * (len(times) - 1))]:.3f}, max {max(times):.3f}")
        for rid, src, out, want in misses[:args.misses]:
            print(f"    {rid}: {src} -> {out} (want {want})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
