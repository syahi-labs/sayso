"""Bake-off manifest and run loop.

The loop is fully injectable: `clock` and `vram_probe` let tests exercise the harness with
fakes and never touch real wall-clock time, GPUs, or audio files.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .adapters import AsrAdapter
from .scoring import load_passages, tokenize


@dataclass(frozen=True)
class BenchItem:
    """One row of the bake-off manifest."""

    passage_id: str
    audio_path: Path
    reference: str
    categories: list[str]
    names: list[str]


def load_manifest(passages_md: Path, audio_dir: Path, ext: str = ".wav") -> list[BenchItem]:
    """Build one `BenchItem` per parsed passage.

    `audio_path` is set to `audio_dir / f"{passage_id}{ext}"`. This function deliberately does
    not check that the file exists or read it; the caller is responsible for producing real
    audio in a later phase.

    Raises `ValueError`, naming the passage, if any passage's `Reference:` tokenises to nothing:
    a manifest entry with nothing to score against is a setup mistake in the passages file, not
    something the run loop should silently score as a trivial zero-token pass. Checking via
    `tokenize` rather than a plain string emptiness test also catches a reference that is
    whitespace-only or punctuation-only (e.g. just "...").
    """
    passages = load_passages(passages_md)
    manifest: list[BenchItem] = []
    for passage_id, passage in passages.items():
        if not tokenize(passage.reference):
            raise ValueError(f"passage {passage_id!r} has an empty reference")
        manifest.append(
            BenchItem(
                passage_id=passage_id,
                audio_path=audio_dir / f"{passage_id}{ext}",
                reference=passage.reference,
                categories=list(passage.categories),
                names=list(passage.names),
            )
        )
    return manifest


@dataclass(frozen=True)
class RunRecord:
    """The outcome of transcribing one manifest item with one backend.

    `candidate` is always the adapter's own `name`, the grouping key `report.score_records` and
    `passes_gate`'s `baseline=` lookup rely on. `backend` is whatever `AsrResult.backend` the
    call actually reported (`None` on a failed call): a real adapter's `backend` and `name`
    should normally agree, but if they ever do not, `candidate` is never allowed to silently
    split one candidate's results across two report rows, and a `baseline=` lookup by `name`
    never raises `KeyError` just because a backend disagreed with itself on one item.
    """

    passage_id: str
    candidate: str
    hyp_text: str
    language: str | None
    latency_s: float
    vram_gb: float | None
    error: str | None = None
    backend: str | None = None


@dataclass(frozen=True)
class RunResult:
    """The outcome of running one adapter over the full manifest.

    `warmup_s` is the wall time `run_candidate` itself measured around the one `warmup()` call
    (`0.0` when `warmup=False`), never a self-reported figure.
    """

    records: list[RunRecord]
    warmup_s: float


def run_candidate(
    adapter: AsrAdapter,
    items: list[BenchItem],
    *,
    language_hint: str | None = None,
    clock: Callable[[], float] = time.perf_counter,
    vram_probe: Callable[[], float] | None = None,
    vram_reset: Callable[[], None] | None = None,
    warmup: bool = True,
) -> RunResult:
    """Run one adapter over the manifest, in order, measuring latency and VRAM.

    One `AsrAdapter` instance is used for exactly one candidate's complete run: this is the
    harness's calling convention (one process per candidate). `warmup()` is called once,
    outside the timed loop, before the first item (unless `warmup=False`), and `close()` is
    called exactly once, after the last item, whether or not any item failed. An adapter should
    not be reused across two different candidates' runs.

    `language_hint` is an ISO 639-1 code such as `"hi"` or `"en"` (or `None`); each adapter maps
    it to whatever its own backend expects.

    `vram_probe()`, when given, is read once per item, immediately after that item's
    `transcribe()` call -- never at `warmup`, which has no VRAM reading of its own. Its contract
    is peak VRAM used *since the previous call to it* (the previous item's reading, or since the
    run started, for the first item), not peak-since-process-start. `vram_reset()`, when given,
    is called immediately before each item's `transcribe()`, so a real adapter can clear its own
    peak-memory counter and the following `vram_probe()` reading reflects only that one item.

    An adapter that raises during `transcribe()` does not abort the run: the exception is
    caught, the item is recorded with `error=str(exc)`, an empty `hyp_text`, and `latency_s`
    reflecting the wall time actually spent in the failed call, and the loop continues with the
    remaining items. A `warmup()` failure is not caught this way; it is a genuine setup error
    and is left to propagate (`close()` still runs, via the `finally` below, though a `close()`
    that itself raises only warns rather than masking whatever real exception is already in
    flight, or discarding the records a run already collected).
    """
    warmup_s = 0.0
    try:
        if warmup:
            t0 = clock()
            adapter.warmup()
            t1 = clock()
            warmup_s = t1 - t0

        records: list[RunRecord] = []
        for item in items:
            if vram_reset is not None:
                vram_reset()
            t0 = clock()
            try:
                result = adapter.transcribe(item.audio_path, language_hint)
            except Exception as exc:
                backend = None
                hyp_text = ""
                language = None
                error: str | None = f"{type(exc).__name__}: {exc}"
            else:
                backend = result.backend
                hyp_text = result.text or ""
                language = result.language
                error = None
            t1 = clock()
            latency_s = t1 - t0
            vram_gb = vram_probe() if vram_probe is not None else None
            records.append(
                RunRecord(
                    passage_id=item.passage_id,
                    candidate=adapter.name,
                    hyp_text=hyp_text,
                    language=language,
                    latency_s=latency_s,
                    vram_gb=vram_gb,
                    error=error,
                    backend=backend,
                )
            )
        return RunResult(records=records, warmup_s=warmup_s)
    finally:
        try:
            adapter.close()
        except Exception as exc:
            warnings.warn(
                f"{adapter.name}: adapter.close() raised {type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
