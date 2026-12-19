"""Adapter contract for the ASR bake-off harness."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class AsrResult:
    """A single transcription result, returned by every backend adapter."""

    text: str
    language: str | None
    backend: str


@runtime_checkable
class AsrAdapter(Protocol):
    """Protocol that any STT backend must satisfy to participate in the bake-off.

    Calling convention: one adapter instance is used for exactly one candidate's complete run
    (one process per candidate). `runner.run_candidate` calls `warmup()` once, before its timed
    loop, and `close()` once, after the last item, success or failure. An adapter should not be
    shared across two different candidates' runs, and should not expect `warmup()` or `close()`
    to be called more than once.
    """

    name: str

    def transcribe(self, audio_path: Path, language_hint: str | None) -> AsrResult:
        """Transcribe `audio_path` and return a populated `AsrResult`.

        `language_hint` is an ISO 639-1 code such as `"hi"` or `"en"` (or `None` for
        auto-detect); each adapter maps it to whatever its own backend expects.

        The `backend` field on the returned result should normally match the adapter's own
        `name`, but the runner records whatever the call reports. Raising is fine: the runner
        catches any exception here, scores that one item as a full miss, and continues with the
        rest of the manifest.
        """
        ...

    def warmup(self) -> float:
        """Run one optional warmup pass, before the runner's timed loop starts.

        The runner measures its own wall-clock time around this call and uses that figure, not
        a self-reported one, for the harness's own accounting (the same "never self-reported"
        policy `transcribe`'s latency follows). The return value is an adapter-reported
        estimate, useful for an adapter's own logging, but not read by the runner. Return `0.0`
        when there is nothing to warm up.
        """
        ...

    def close(self) -> None:
        """Release this adapter's resources at the end of its one candidate run.

        Called exactly once, after the last item in the manifest, whether or not any item
        failed. An adapter with nothing to release can make this a no-op.
        """
        ...
