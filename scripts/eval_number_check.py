"""How often the check on numbers (src/sayso/refine/guards.py) turns a model's answer down.

Reads heard lines, one per line, asks the clean-up model for each, and prints counts only:

- accepted: the answer would be pasted;
- rejected by another check: the model changed a word, the script or the length;
- rejected only by the number check: a number, or a name such as .env, is not the one heard;
- no answer: no model, a timeout or an error, with the reasons.

`--show` also prints each line that only the number check rejected, with the answer, to judge by
hand whether the answer was a good one. The settings are Sayso's defaults plus `--set key=value`, as
`sayso --set` takes them; the real config file is not read. Every line goes to the model, also one
the app would paste without asking it. The Polished clean-up model has to be in Sayso's models
folder, or in the one `--set stt.whispercpp_models_dir=FOLDER` names.

    uv run --extra smart python scripts/eval_number_check.py --set refine.backend=smart
    uv run python scripts/eval_number_check.py LINES.txt --show \\
        --set refine.backend=openai --set refine.base_url=http://localhost:1234/v1 \\
        --set refine.model=NAME --set refine.mode=formal
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sayso.config import load_config, parse_overrides  # noqa: E402
from sayso.factories import make_refiner, refine_backend  # noqa: E402
from sayso.refine import guards  # noqa: E402
from sayso.refine.base import GUARDRAIL_REASONS, REASON_NUMBER_CHANGED  # noqa: E402

LINES = ROOT / "tests" / "fixtures" / "number_lines.txt"


def evaluate(refiner, lines: list[str], mode: str) -> tuple[Counter, Counter, list[tuple[str, str]]]:
    """(counts, why there was no answer, the lines only the number check rejected with their answers)."""
    counts, why, rejected, answers = Counter(), Counter(), [], []
    check = guards.number_changed

    def watched(mode: str, text: str, out: str) -> bool:
        answers.append(out)   # a rejected answer is not on the result
        return check(mode, text, out)

    guards.number_changed = watched
    try:
        for line in lines:
            result = refiner.refine(line, mode)
            if not result.used_fallback:
                counts["accepted"] += 1
            elif result.reason == REASON_NUMBER_CHANGED:
                counts["number"] += 1
                rejected.append((line, answers[-1]))
            elif result.reason in GUARDRAIL_REASONS:
                counts["other"] += 1
            else:
                why[result.reason] += 1
    finally:
        guards.number_changed = check
    return counts, why, rejected


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lines", nargs="?", type=Path, default=LINES,
                        help="a text file with one heard line per line (default: the made-up lines)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides",
                        help="a setting, as in `sayso --set`; refine.backend has to be one with a model")
    parser.add_argument("--show", action="store_true",
                        help="print the lines only the number check rejected, with the answers")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as empty:
        cfg = load_config(Path(empty) / "none.toml", parse_overrides(args.overrides))
    if refine_backend(cfg) in ("basic", "none"):
        parser.error('no model to ask: set refine.backend to "smart" or "openai", and leave '
                     "refine.strength on")
    lines = [line.strip() for line in args.lines.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts, why, rejected = evaluate(make_refiner(cfg), lines, cfg.refine.mode)
    reasons = ", ".join(f"{reason} {n}" for reason, n in sorted(why.items()))
    print(f"lines (refine.backend={cfg.refine.backend}, refine.mode={cfg.refine.mode}): "
          f"{len(lines)}")
    print(f"  accepted: {counts['accepted']}")
    print(f"  rejected by another check: {counts['other']}")
    print(f"  rejected only by the number check: {counts['number']}")
    print(f"  no answer: {why.total()}" + (f" ({reasons})" if reasons else ""))
    if args.show:
        for line, answer in rejected:
            print(f"    {line} -> {answer}")
    return 0 if sum(counts.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
