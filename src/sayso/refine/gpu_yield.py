"""Whether the refiner should yield the GPU to other work rather than load or stay loaded.

The scenario this exists for: a shared box's Ollama holds the refiner (about 19 GiB at num_ctx 4096)
warm between dictations, but a daytime local-model job on the same box can ask Ollama for a
much bigger model (a 64k-context variant, about 25 GiB) and evict it. Without this check the
refiner then thrashes: every dictation times out trying to reload it, and the keepalive thread
reloads it right back, evicting the daytime job in turn. The rule: dictation yields, not
the other way round.

Two live reads feed the decision, both fallible and both cached for a few seconds, including a
failed read, so a burst of requests costs one read each, not one per request: Ollama's own
`GET /api/ps` (which models are resident, and at what context length), and the GPU's free memory
(`nvidia-smi`). A failure to read either one must never break a dictation -- but
blindly failing open (`should_yield()` answering False, attempt the refine/load) on
every failure is itself a way to evict a daytime job: a single flaky read right after a real
"yielding" decision would otherwise be indistinguishable from an all-clear. See
`GpuYieldGate._failsafe_or_open` for the fix.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Callable

GIB = 1024 ** 3
# Request-path defaults, not the generous keepalive/warm-up ones (REFINER_WARMUP_TIMEOUT_S):
# this runs inline in a real dictation's own request, ahead of finalize()'s refine() call. The
# worst case these two add together is NOT simply their sum: a failed /api/ps short-circuits
# should_yield() immediately (nvidia-smi is never even attempted, see below), so the ~1.5s worst
# case only happens when /api/ps succeeds (taking up to its own timeout) and is then followed by
# a slow or hung nvidia-smi. The result, success or failure, is cached for GpuYieldGate's own
# TTL, so this worst case is paid at most once per TTL window, not once per request.
#
# Both timeouts have a caveat worth knowing rather than assuming away: `subprocess.run`'s
# timeout is a real wall-clock deadline enforced by Python's own polling wait, so it should
# return control to the caller within NVIDIA_SMI_TIMEOUT_S even if the child process itself
# cannot be killed promptly (a kernel-wedged driver, an uninterruptible D-state process) -- but
# that is a property of CPython's implementation, not a documented guarantee for every process
# state. `urllib.request.urlopen`'s timeout, by contrast, is a per-socket-operation timeout (the
# connect, then each individual read), not a deadline on the call as a whole: a server that
# keeps the connection open and drips bytes slowly enough to reset the timeout on each read
# could in principle run past it, the same reason OllamaRefiner.refine() checks its own wall
# clock per streamed chunk rather than trusting the client's timeout alone. Not fixed here with
# a worker thread and a hard deadline (optional): the payload is
# a few hundred bytes from a service on the same host, so the realistic exposure is small next
# to the complexity of that fix.
PS_TIMEOUT_S = 0.5
NVIDIA_SMI_TIMEOUT_S = 1.0
NVIDIA_SMI_ARGS = ("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits")
# How long a "yielding" decision is still trusted after a subsequent read failure, before this
# falls back to failing open. Generous next to the cache TTL (a few seconds): a real recovery
# (the daytime job finishing) is still noticed well within this window by the next successful
# read, and it only ever matters when every read has been failing for a while, which is itself
# the rarer, already-degraded case.
FAILSAFE_HOLD_S = 120.0


def _default_log(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def parse_ps_models(payload) -> list[dict]:
    """Ollama's `GET /api/ps` body: `{"models": [{"name": ..., "model": ..., "size": ...,
    "size_vram": ..., "context_length": ..., "expires_at": ...}, ...]}`. Anything not shaped
    like that (a malformed body, an older Ollama with a different schema) is treated as no
    models resident, not an error: the caller still gets a usable, if conservative, answer.

    Not verified live whether a model still in the middle of loading (a runner just started,
    weights not yet fully in VRAM) already appears here, or only once loading finishes:
    confirming that would mean triggering a real load on a shared machine, which the read-only rule this
    was checked under forbids. Either way this stays safe: if our own refiner is mid-load and
    briefly missing from `models`, the worst case is a second, redundant load attempt, not a
    wrong eviction of someone else's job.
    """
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return []
    return [m for m in models if isinstance(m, dict)]


def _canonical_name(name) -> str:
    """Ollama treats a tagless name as an implicit ":latest" pull, so `refine.model =
    "qwen3-coder"` and `/api/ps` reporting `"qwen3-coder:latest"` name the same model.
    Normalized before every comparison, or a configured name with no tag would never match its
    own resident entry and this would yield for no reason, forever.

    The tag lives in the last path segment: a name can carry a registry host of its own with a
    port (`myregistry.example.com:5000/qwen3-coder`), and a bare ":" search over the whole
    string would mistake that port for a tag and never append ":latest" where it should."""
    name = str(name)
    last_segment = name.rsplit("/", 1)[-1]
    return name if ":" in last_segment else f"{name}:latest"


def _names_of(m: dict) -> set[str]:
    """Both `name` and `model` have carried the same tag in every live response seen so far
    (Ollama's own `/api/ps`), but nothing in the API guarantees that stays true, so both are
    compared, canonicalized, rather than trusting one field over the other."""
    return {_canonical_name(m[k]) for k in ("name", "model") if m.get(k)}


def _context_matches(context_length, expected_ctx: int) -> bool:
    """Exact match only. A "whole multiple of num_ctx" rule was tried and rejected: a same-named model genuinely loaded at a different, unrelated context for someone
    else's purpose (not a parallel-slot multiple of ours) would then be misidentified as our own
    resident refiner, and the request path or keepalive would go on to ask Ollama for num_ctx
    anyway -- which Ollama answers by reloading the model at that context, evicting exactly the
    job this feature exists to protect. `expected_ctx` already folds in
    `refine.ollama_num_parallel` (see GpuYieldGate); Ollama's own live /api/ps shows
    context_length == num_ctx, i.e. num_parallel=1 in practice, and that stays the default here
    too -- a real parallel setup has to say so explicitly."""
    if not isinstance(context_length, int) or context_length <= 0 or expected_ctx <= 0:
        return False
    return context_length == expected_ctx


def resident_model(models: list[dict], name: str, num_ctx: int, num_parallel: int = 1) -> dict | None:
    """The refiner counts as resident only when both the name and the context length match: the
    same model loaded at a context this gate does not recognize as ours (see
    `_context_matches`) is not the warm refiner this process needs, and loading the right
    context would itself evict it."""
    target = _canonical_name(name)
    expected_ctx = num_ctx * num_parallel
    for m in models:
        if target in _names_of(m) and _context_matches(m.get("context_length"), expected_ctx):
            return m
    return None


def other_model_names(models: list[dict], name: str, num_ctx: int, num_parallel: int = 1) -> list[str]:
    """Display names for the log line and `/health`'s `holding` list. Only ever called after
    `resident_model` found no match, so any entry here sharing our own (canonicalized) name is,
    by construction, the same model at a context this gate does not recognize as ours -- named
    with that context (`"name (ctx N)"`) rather than a bare name, or it would read as some
    unrelated model rather than what it actually is."""
    target = _canonical_name(name)
    out = []
    for m in models:
        display = m.get("name") or m.get("model")
        if not display:
            continue
        if target in _names_of(m):
            out.append(f"{display} (ctx {m.get('context_length')})")
        else:
            out.append(display)
    return out


def parse_free_bytes(nvidia_smi_output: str) -> int:
    """One line per GPU (`nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits`),
    each a bare number in mebibytes. A typical box has exactly one GPU; if this ever runs on a host
    with more than one, the single most-free GPU is used as the estimate of headroom, since
    Ollama cannot spread one model's weights across two separate memory pools the way summing
    them would imply."""
    lines = [ln.strip() for ln in nvidia_smi_output.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("empty nvidia-smi output")
    return max(int(ln) for ln in lines) * 1024 * 1024


def default_ps_fetcher(host: str, timeout_s: float = PS_TIMEOUT_S) -> Callable[[], dict]:
    def fetch() -> dict:
        with urllib.request.urlopen(f"{host.rstrip('/')}/api/ps", timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return fetch


def default_free_mem_fetcher(timeout_s: float = NVIDIA_SMI_TIMEOUT_S) -> Callable[[], int]:
    def fetch() -> int:
        out = subprocess.run(NVIDIA_SMI_ARGS, capture_output=True, text=True,
                             timeout=timeout_s, check=True)
        return parse_free_bytes(out.stdout)

    return fetch


class GpuYieldGate:
    """Decides, on demand, whether the refiner should yield. Stateful for four reasons: a short
    cache on both reads, including a failed one (so a burst of calls inside the TTL never
    retries a read that just failed, on top of never adding latency to a successful one);
    remembering the refiner's own VRAM footprint the one time it was actually seen resident --
    `/api/ps` reports a model's size only while it is loaded, not when it is the very model this
    gate is asking about loading; logging, once, if that footprint ever looks like a partial GPU
    offload rather than the whole model; and remembering the last successful (not failed-open)
    decision, so a single flaky read cannot masquerade as an all-clear right after a real
    "yielding" answer (see `_failsafe_or_open`).

    `should_yield()` holds a lock for its entire body: one caller's fetch blocks any other
    caller (a request and the keepalive can both call this on different threads) rather than
    both re-fetching in parallel, and it is what keeps the partial-offload log line and the
    remembered decision from racing each other. Safe to hold across the whole call because
    nothing `should_yield()` reaches -- the injected fetchers, the log callable -- ever acquires
    a lock of its own back into this gate."""

    def __init__(self, model: str, num_ctx: int, ps_fetcher: Callable[[], dict],
                free_mem_fetcher: Callable[[], int], min_free_margin_gb: float,
                default_vram_gb: float, cache_ttl_s: float = 5.0,
                clock: Callable[[], float] = time.monotonic,
                log: Callable[[str], None] | None = None, num_parallel: int = 1,
                failsafe_hold_s: float = FAILSAFE_HOLD_S) -> None:
        self.model, self.num_ctx, self.num_parallel = model, num_ctx, num_parallel
        self._ps_fetcher, self._free_mem_fetcher = ps_fetcher, free_mem_fetcher
        self.min_free_margin_gb, self.default_vram_gb = min_free_margin_gb, default_vram_gb
        self.cache_ttl_s, self._clock = cache_ttl_s, clock
        self.failsafe_hold_s = failsafe_hold_s
        self._log = log or _default_log
        self._lock = threading.Lock()
        self.last_seen_vram_gb: float | None = None
        self._logged_partial_offload = False
        # None is a legitimate cached value (a failed read), so "no cache yet" is spelled with
        # the tuple missing entirely, not with a None inside it.
        self._ps_cache: tuple[float, list[dict] | None] | None = None
        self._free_cache: tuple[float, int | None] | None = None
        # (timestamp, yielding, holding) of the last decision this gate reached from real data
        # (never from a failed-open answer). See _failsafe_or_open.
        self._last_decision: tuple[float, bool, list[str]] | None = None

    def _cached_ps_models(self) -> list[dict] | None:
        now = self._clock()
        if self._ps_cache is not None and now - self._ps_cache[0] < self.cache_ttl_s:
            return self._ps_cache[1]
        try:
            models = parse_ps_models(self._ps_fetcher())
        except Exception:  # noqa: BLE001 - a failed read must never break a dictation
            self._ps_cache = (now, None)
            return None
        self._ps_cache = (now, models)
        return models

    def _cached_free_bytes(self) -> int | None:
        now = self._clock()
        if self._free_cache is not None and now - self._free_cache[0] < self.cache_ttl_s:
            return self._free_cache[1]
        try:
            free_bytes = self._free_mem_fetcher()
        except Exception:  # noqa: BLE001 - same contract as _cached_ps_models
            self._free_cache = (now, None)
            return None
        self._free_cache = (now, free_bytes)
        return free_bytes

    def _note_resident_footprint(self, resident: dict) -> None:
        size = resident.get("size")
        size_vram = resident.get("size_vram")
        size = size if isinstance(size, (int, float)) and size > 0 else None
        size_vram = size_vram if isinstance(size_vram, (int, float)) and size_vram > 0 else None
        candidates = [v for v in (size, size_vram) if v is not None]
        if candidates:
            # The larger of the two: size_vram alone underestimates what a full GPU load needs
            # whenever Ollama partially offloaded this model to CPU RAM (low free memory at
            # load time), which is exactly the situation this gate exists to avoid repeating.
            self.last_seen_vram_gb = max(candidates) / GIB
        if size is not None and size_vram is not None and size_vram < size \
                and not self._logged_partial_offload:
            self._logged_partial_offload = True
            self._log(f"refiner resident with partial GPU offload: {size_vram / GIB:.1f} GiB in "
                      f"VRAM of {size / GIB:.1f} GiB total; using {size / GIB:.1f} GiB as its "
                      f"needed footprint")

    def _remember(self, decision: tuple[bool, list[str]]) -> tuple[bool, list[str]]:
        yielding, holding = decision
        self._last_decision = (self._clock(), yielding, list(holding))
        return yielding, list(holding)

    def _failsafe_or_open(self, fresh_holding: list[str]) -> tuple[bool, list[str]]:
        """A failed read (`/api/ps` or `nvidia-smi`) must never break a dictation on its own,
        but blindly failing open every time is itself a way to evict a daytime job: a single flaky read right after a real "yielding" decision would otherwise be
        indistinguishable from an all-clear, and the request path or keepalive would go on to
        load or refine as if nothing were resident. If the last decision this gate actually
        reached from real data was "yielding" and is still within `failsafe_hold_s`, that
        decision is trusted instead of the failed read. Only with no such recent evidence does
        this fail open (attempt the refine/load), exactly like the original behaviour."""
        if self._last_decision is not None:
            ts, yielding, holding = self._last_decision
            if yielding and self._clock() - ts < self.failsafe_hold_s:
                return yielding, list(holding)
        return False, list(fresh_holding)

    def should_yield(self) -> tuple[bool, list[str]]:
        """(yielding, holding_model_names). `holding` is only meaningful when `yielding` is
        True: it names whatever is resident instead of the refiner, for the log line and
        `/health`."""
        with self._lock:
            return self._should_yield_locked()

    def _should_yield_locked(self) -> tuple[bool, list[str]]:
        models = self._cached_ps_models()
        if models is None:
            return self._failsafe_or_open([])
        resident = resident_model(models, self.model, self.num_ctx, self.num_parallel)
        if resident is not None:
            self._note_resident_footprint(resident)
            return self._remember((False, []))
        holding = other_model_names(models, self.model, self.num_ctx, self.num_parallel)
        free_bytes = self._cached_free_bytes()
        if free_bytes is None:
            return self._failsafe_or_open(holding)
        needed_gb = self.last_seen_vram_gb if self.last_seen_vram_gb is not None \
            else self.default_vram_gb
        free_gb = free_bytes / GIB
        if free_gb >= needed_gb + self.min_free_margin_gb:
            return self._remember((False, holding))
        return self._remember((True, holding))
