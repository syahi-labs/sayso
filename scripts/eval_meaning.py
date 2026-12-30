"""Does clean-up keep the meaning? A first check with the real model, before every release.

Takes made-up dictations (tests/fixtures/meaning_lines.tsv) from the speech model's text to the
paste. Each line names what has to survive: names, numbers and amounts, times and dates, and every
"no" (not, never, nahi, mat). Code compares, not a judge: all of it has to be in the pasted text,
as it was heard and in the same order, and no "no" and no number may be added, in digits or as a
word (two, do, दो). Case and the marks around a word do not count.

The bar, written before the first run. A release that misses it has a fault to fix; the bar stays:

- no number, no time and no "no" is lost, changed or added in the pasted text, and no name is lost;
- at most 1 name in 100 comes out in another spelling.

What the model itself wrote is counted as well, to see how often Sayso's checks on its answers have
to step in. This is a first check: it does not see a changed meaning that keeps all these words,
such as "before the meeting" where "after the meeting" was said, nor a wrong question mark. And it
is strict: "4:30 p.m." for "4:30 pm" is a fault here, though it means the same. A number that is
changed counts twice, as lost and as added, and so does a changed "no".

    uv run --extra smart python scripts/eval_meaning.py
    uv run --extra smart python scripts/eval_meaning.py --show --set stt.whispercpp_models_dir=DIR

It downloads nothing: the Polished clean-up model has to be in Sayso's models folder already, or in
DIR. The settings are Sayso's defaults with `refine.backend = "smart"` and plenty of time to answer,
plus each `--set key=value`. The real settings file and Dictionary are not read. Exit code 0: the bar is
met. 1: it is missed. 2: the model is not there, or gave no answer to a line.
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sayso.config import RefineCfg, load_config, parse_overrides  # noqa: E402
from sayso.factories import make_refiner, refine_backend  # noqa: E402
from sayso.pipeline import finalize  # noqa: E402
from sayso.refine import guards  # noqa: E402
from sayso.textstats import _is_number_token  # noqa: E402

LINES = ROOT / "tests" / "fixtures" / "meaning_lines.tsv"
RESPELLED_NAMES = 1 / 100   # the bar allows this share of the names, and nothing else

MARK = re.compile(r"\{(name|number|time|no) ([^{}]+)\}")
NO = {"no", "not", "never", "none", "nothing", "nobody", "neither", "nor", "cannot", "without",
      "nahi", "nahin", "na", "mat", "bina", "नहीं", "नही", "ना", "न", "मत", "बिना"}

# What can be wrong with a text, and how the table calls it.
PROBLEMS = {"name": "names lost", "respelled": "names in another spelling",
            "number": "numbers and amounts lost or changed",
            "time": "times and dates lost or changed",
            "no": '"no" lost or changed', "no added": '"no" added', "number added": "numbers added"}


class Line(NamedTuple):
    language: str
    heard: str                      # as the speech model writes it
    named: list[tuple[str, str]]    # what has to survive, in order: [("name", "Meera"), ...]


class Result(NamedTuple):
    line: Line
    pasted: str
    answer: str | None              # what the model itself wrote; None when it gave no answer
    reason: str                     # why the answer was turned down, or why there is none


def read_lines(path: Path = LINES) -> list[Line]:
    """One line per row: its language, a tab, and the text with a mark around each thing that has to
    survive, as in `{name Meera} said {no no} to {number ₹500}`."""
    rows = [row.split("\t") for row in path.read_text(encoding="utf-8").splitlines()]
    return [Line(language, MARK.sub(r"\2", text), MARK.findall(text)) for language, text in rows]


def words(text: str) -> list[str]:
    """The words of a text without case and without the marks around them. What belongs to a number
    stays: .5, -3, ₹500, 12%."""
    text = unicodedata.normalize("NFC", text).casefold().replace("’", "'")
    found = (word.lstrip("\"'“”‘([{*_").rstrip("\"'“”)]}*_.,;:!?…-")
             for word in re.split(r"[\s।॥]+", text))
    return [word for word in found if word]


def runs(found: list[str], n: int) -> list[str]:
    """Every `n` words in a row, joined."""
    return [" ".join(found[i:i + n]) for i in range(len(found) - n + 1)]


def is_no(word: str) -> bool:
    return word in NO or word.endswith("n't")


def is_number(word: str) -> bool:
    return any(c.isdigit() for c in word)


def says_a_number(word: str) -> bool:
    """A number in digits, or a word that is one or changes the one beside it: two, लाख, साढ़े, point.
    The words are the ones Sayso's own check on numbers knows, and minus."""
    return (_is_number_token(word) or word.translate(guards._SPELLING) in guards._READ_OUT
            or word in ("minus", "माइनस"))


def problems(line: Line, text: str) -> list[tuple[str, str]]:
    """What is wrong with `text`, as (a key of PROBLEMS, the words): [] when all that the line names
    is there, in order, and nothing was added."""
    heard, got, at, wrong = words(line.heard), words(text), 0, []
    for kind, named in line.named:
        want = words(named)
        there, n = runs(got, len(want)), len(want)
        if " ".join(want) in there[at:]:
            at = there.index(" ".join(want), at) + n
            continue
        # Another spelling is a new word that looks like the name, not any word that does.
        new = [run for run in there if run not in runs(heard, n)]
        respelled = kind == "name" and difflib.get_close_matches(" ".join(want), new, 1)
        wrong.append(("respelled" if respelled else kind, named))
    # Word by word, so that one that is gone does not hide another that is new.
    new = Counter(got) - Counter(heard)
    for kind, counts in (("no added", is_no), ("number added", says_a_number)):
        if added := " ".join(filter(counts, new)):
            wrong.append((kind, added))
    return wrong


def evaluate(refiner, cfg: RefineCfg, lines: list[Line]) -> list[Result]:
    """Each line through the same step as a dictation, up to the text that is pasted."""
    results, answers, first_check = [], [], guards.collapse_input_echo

    def watched(text: str, reply: str):
        answers.append(reply)       # the answer as the model wrote it, before any check
        return first_check(text, reply)

    guards.collapse_input_echo = watched
    try:
        for line in lines:
            answers.clear()
            final = finalize(line.heard, cfg, refiner)
            turned_down = final.reason if final.used_fallback else ""
            results.append(Result(line, final.text, answers[-1] if answers else None,
                                  final.skipped or turned_down))
    finally:
        guards.collapse_input_echo = first_check
    return results


def count(texts: list[tuple[Line, str]]) -> Counter:
    """How often each problem is there, and on how many lines there is any ("lines")."""
    found = [problems(line, text) for line, text in texts]
    counts = Counter(kind for wrong in found for kind, _ in wrong)
    counts["lines"] = sum(map(bool, found))
    return counts


def meets_the_bar(pasted: Counter, names: int) -> bool:
    return (not any(pasted[kind] for kind in PROBLEMS if kind != "respelled")
            and pasted["respelled"] <= RESPELLED_NAMES * names)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides",
                        help="a setting, as in `sayso --set`; refine.backend needs a model")
    parser.add_argument("--show", action="store_true", help="print each line with a fault")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as empty:
        cfg = load_config(Path(empty) / "none.toml", parse_overrides(
            ["refine.backend=smart", "refine.timeout_s=60", *args.overrides]))
    if refine_backend(cfg) in ("basic", "none"):
        parser.error('no model to ask: set refine.backend to "smart" or "openai", and leave '
                     "refine.strength on")
    lines = read_lines()
    results = evaluate(make_refiner(cfg), cfg.refine, lines)
    answered = [r for r in results if r.answer is not None]
    pasted = count([(r.line, r.pasted) for r in results])
    wrote = count([(r.line, r.answer) for r in answered])
    named = Counter(kind for line in lines for kind, _ in line.named)
    named["respelled"], named["lines"] = named["name"], len(lines)

    print(f"{len(lines)} lines, refine.backend={cfg.refine.backend}, "
          f"refine.mode={cfg.refine.mode}\n")
    print("| | named | pasted text | the model's own answer |\n|---|---|---|---|")
    for kind, label in {**PROBLEMS, "lines": "lines with any of these"}.items():
        print(f"| {label} | {named[kind] or ''} | {pasted[kind]} | {wrote[kind]} |")
    down = Counter(r.reason for r in answered if r.reason)
    print(f"\nSayso's checks turned down {down.total()} of {len(answered)} answers"
          + "".join(f", {reason} {n}" for reason, n in sorted(down.items())) + ".")
    if args.show:
        for r in results:
            for who, text in (("answer", r.answer), ("pasted", r.pasted)):
                for kind, what in problems(r.line, text) if text is not None else ():
                    print(f"\n{PROBLEMS[kind]}: {what}\n  heard:  {r.line.heard}\n  {who}: {text}")
    if len(answered) < len(lines):
        why = Counter(r.reason for r in results if r.answer is None)
        print(f"\nThe model gave no answer to {why.total()} lines ("
              + ", ".join(f"{reason} {n}" for reason, n in sorted(why.items()))
              + "). This run says nothing about the bar.")
        return 2
    met = meets_the_bar(pasted, named["name"])
    print(f"\nThe bar is {'met' if met else 'missed'}.")
    return 0 if met else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
