"""Render bake-off results into a markdown report with per-category breakdowns."""
from __future__ import annotations

from collections import OrderedDict

from .runner import BenchItem, RunRecord
from .scoring import Accumulator, GateResult, passes_gate, tokenize


def score_records(
    items: list[BenchItem],
    records: list[RunRecord],
) -> tuple[dict[str, Accumulator], dict[tuple[str, str], Accumulator], list[str], list[str]]:
    """Aggregate `RunRecord`s into per-candidate and per-category accumulators.

    Records whose `passage_id` is not present in `items` are skipped. Raises `ValueError` when
    the same candidate name scores the same `passage_id` twice: that only happens when two
    different adapters happen to report the same candidate name, and letting it through would
    silently double-count that one passage inside a single bucket and corrupt every metric for
    it. The returned candidate/category lists are in first-seen order, so reports are stable and
    reproducible.
    """
    items_by_id: dict[str, BenchItem] = {}
    for item in items:
        items_by_id.setdefault(item.passage_id, item)

    overall: dict[str, Accumulator] = {}
    by_category: dict[tuple[str, str], Accumulator] = {}
    candidates_seen: list[str] = []
    categories_seen: list[str] = []
    seen_by_candidate: dict[str, set[str]] = {}

    for record in records:
        item = items_by_id.get(record.passage_id)
        if item is None:
            continue

        candidate = record.candidate
        seen = seen_by_candidate.setdefault(candidate, set())
        if record.passage_id in seen:
            raise ValueError(
                f"duplicate passage_id {record.passage_id!r} scored twice for candidate "
                f"{candidate!r} (two adapters reporting the same candidate name?)"
            )
        seen.add(record.passage_id)

        if candidate not in overall:
            overall[candidate] = Accumulator()
            candidates_seen.append(candidate)
        ref_tokens = tokenize(item.reference)
        hyp_tokens = tokenize(record.hyp_text or "")
        overall[candidate].add(
            ref_tokens,
            hyp_tokens,
            list(item.names),
            passage_id=record.passage_id,
            latency_s=record.latency_s,
            vram_gb=record.vram_gb,
            error=record.error,
        )
        for category in item.categories:
            key = (category, candidate)
            if key not in by_category:
                by_category[key] = Accumulator()
                if category not in categories_seen:
                    categories_seen.append(category)
            by_category[key].add(
                ref_tokens,
                hyp_tokens,
                list(item.names),
                passage_id=record.passage_id,
                latency_s=record.latency_s,
                vram_gb=record.vram_gb,
                error=record.error,
            )

    return overall, by_category, candidates_seen, categories_seen


def gate_all(overall: dict[str, Accumulator], baseline: str) -> OrderedDict[str, GateResult]:
    """Evaluate the gate for every candidate except the named baseline.

    Raises `KeyError` if the baseline was never scored.
    """
    if baseline not in overall:
        raise KeyError(f"baseline '{baseline}' not found in overall scores")
    baseline_acc = overall[baseline]
    results: OrderedDict[str, GateResult] = OrderedDict()
    for candidate, acc in overall.items():
        if candidate == baseline:
            continue
        results[candidate] = passes_gate(baseline_acc, acc)
    return results


def _escape_cell(text: str) -> str:
    """Make free-form text safe inside one markdown table cell.

    A literal newline in an error message would otherwise end the table row (or the whole
    table) early, and an unescaped "|" would shift every following column, so both are handled
    here rather than trusting every caller to remember.
    """
    text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return text.replace("|", "\\|")


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _fmt_with_counts(value: float | None, counts: tuple[int, int]) -> str:
    """Render as `0.700 (7/10)`, or `n/a` when undefined."""
    if value is None:
        return "n/a"
    hits, total = counts
    return f"{value:.3f} ({hits}/{total})"


def render_markdown(
    overall: dict[str, Accumulator],
    by_category: dict[tuple[str, str], Accumulator],
    candidates_seen: list[str],
    categories_seen: list[str],
    baseline: str,
) -> str:
    """Render two markdown tables: overall results and per-category breakdown."""
    gates = gate_all(overall, baseline)

    lines: list[str] = []
    lines.append("# ASR Bake-off Report")
    lines.append("")
    lines.append("## Overall results")
    lines.append("")
    lines.append(
        "| Candidate | Passages | Failures | WER | English kept | Transliterations | "
        "Name accuracy | Latency p50 | Latency p90 | Mean VRAM (GB) | Gate | Errors |"
    )
    lines.append(
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )

    for candidate in candidates_seen:
        acc = overall[candidate]
        if candidate == baseline:
            gate_cell = "baseline"
        else:
            result = gates[candidate]
            verdict = "PASS" if result.passed else "FAIL"
            gate_cell = _escape_cell(f"{verdict}: {result.reason}")
        errors_cell = _escape_cell(acc.error_summary())
        lines.append(
            f"| {_escape_cell(candidate)} | {acc.passages()} | {acc.failures()} | "
            f"{_fmt(acc.wer())} | "
            f"{_fmt_with_counts(acc.eng_kept_rate(), acc.eng_kept_counts())} | "
            f"{acc.translit_count} | "
            f"{_fmt_with_counts(acc.name_accuracy(), acc.name_accuracy_counts())} | "
            f"{_fmt(acc.latency_p50())} | {_fmt(acc.latency_p90())} | "
            f"{_fmt(acc.mean_vram_gb())} | {gate_cell} | {errors_cell} |"
        )

    lines.append("")
    lines.append(
        "_Passages: items scored, success and failure both. Failures: of those, how many "
        "raised in the adapter and were scored as a full miss. Errors: those failures' "
        "messages, repeats grouped as \"msg (xN)\"._"
    )

    lines.append("")
    lines.append("## Results by category")
    lines.append("")
    lines.append(
        "| Category | Candidate | Passages | Failures | WER | English kept | "
        "Transliterations | Name accuracy |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")

    for category in categories_seen:
        for candidate in candidates_seen:
            key = (category, candidate)
            if key not in by_category:
                continue
            acc = by_category[key]
            lines.append(
                f"| {_escape_cell(category)} | {_escape_cell(candidate)} | {acc.passages()} | "
                f"{acc.failures()} | "
                f"{_fmt(acc.wer())} | "
                f"{_fmt_with_counts(acc.eng_kept_rate(), acc.eng_kept_counts())} | "
                f"{acc.translit_count} | "
                f"{_fmt_with_counts(acc.name_accuracy(), acc.name_accuracy_counts())} |"
            )

    return "\n".join(lines)
