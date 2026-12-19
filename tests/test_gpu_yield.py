"""GpuYieldGate: whether the refiner should yield the GPU to other work rather than load or
stay loaded. No real network or subprocess call anywhere here; both readers are injected."""
from __future__ import annotations

from sayso.refine.gpu_yield import (
    GIB,
    NVIDIA_SMI_ARGS,
    GpuYieldGate,
    default_free_mem_fetcher,
    other_model_names,
    parse_free_bytes,
    parse_ps_models,
    resident_model,
)

MODEL = "qwen3-coder:30b"
NUM_CTX = 4096
SHARED_NUM_CTX = 24576  # refine.num_ctx on a box that shares the one resident copy


def ticking(start=0.0):
    t = [start]

    def clock():
        return t[0]

    def advance(step):
        t[0] += step

    clock.advance = advance
    return clock


# ---- pure parsing -----------------------------------------------------------------------------

def test_parse_ps_models_reads_the_models_list():
    payload = {"models": [{"name": MODEL, "context_length": NUM_CTX, "size_vram": 5_000_000_000}]}
    assert parse_ps_models(payload) == payload["models"]


def test_parse_ps_models_tolerates_a_missing_or_malformed_body():
    assert parse_ps_models({}) == []
    assert parse_ps_models({"models": None}) == []
    assert parse_ps_models({"models": ["not-a-dict"]}) == []
    assert parse_ps_models("not even a dict") == []


def test_resident_model_matches_name_and_context_length():
    models = [{"name": MODEL, "context_length": NUM_CTX}]
    assert resident_model(models, MODEL, NUM_CTX) == models[0]
    assert resident_model(models, MODEL, 8192) is None  # same name, different context
    assert resident_model(models, "other:model", NUM_CTX) is None


def test_resident_model_matches_on_the_model_field_too():
    """The live /api/ps shape carries both `name` and `model`; nothing guarantees they always
    agree, so either one matching is enough."""
    models = [{"name": "an-alias:latest", "model": MODEL, "context_length": NUM_CTX}]
    assert resident_model(models, MODEL, NUM_CTX) == models[0]


def test_parse_free_bytes_reads_a_line_as_mebibytes():
    assert parse_free_bytes("12345\n") == 12345 * 1024 * 1024
    assert parse_free_bytes(" 500 \n\n") == 500 * 1024 * 1024


def test_parse_free_bytes_raises_on_empty_output():
    import pytest
    with pytest.raises(ValueError):
        parse_free_bytes("\n\n")


def test_parse_free_bytes_takes_the_most_free_gpu_on_a_multi_gpu_host():
    """One line per GPU. Ollama cannot spread one model across two separate memory pools, so
    the single most-free GPU is the right estimate of headroom, not the sum."""
    assert parse_free_bytes("1000\n9000\n3000\n") == 9000 * 1024 * 1024


# ---- name canonicalization: a tagless configured name means ":latest" -------------------------

def test_a_tagless_configured_name_matches_the_latest_tag():
    models = [{"name": "qwen3-coder:latest", "context_length": NUM_CTX}]
    assert resident_model(models, "qwen3-coder", NUM_CTX) == models[0]


def test_a_tagged_name_does_not_match_a_different_tag_with_the_same_prefix():
    """The exact failure a substring or prefix match would miss: "qwen3-coder:30b" must not be
    mistaken for the much larger "qwen3-coder:30b-64k" just because one starts with the other."""
    models = [{"name": "qwen3-coder:30b-64k", "context_length": NUM_CTX}]
    assert resident_model(models, "qwen3-coder:30b", NUM_CTX) is None


def test_canonicalization_looks_at_the_last_path_segment_for_a_tag():
    """A name can carry its own registry host with a port ("host:port/repo"): the colon in that
    port must not be mistaken for a tag separator, or a genuinely tagless name would never get
    its implicit ":latest" appended."""
    models = [{"name": "myregistry.example.com:5000/qwen3-coder:latest", "context_length": NUM_CTX}]
    assert resident_model(models, "myregistry.example.com:5000/qwen3-coder", NUM_CTX) == models[0]


# ---- context matching: exact only (a "whole multiple" rule was tried and reverted) ----

def test_context_must_match_exactly_by_default():
    """Matching any whole multiple of num_ctx let a same-named model genuinely
    loaded at a different, unrelated context (not a parallel-slot multiple of ours) be
    misidentified as our own resident refiner -- the request path or keepalive would then ask
    Ollama for num_ctx anyway, which reloads the model at that context and evicts whoever it
    actually belonged to. the server's own live /api/ps shows context_length == num_ctx (num_parallel
    is 1 in practice), and that is the default here: a multiple only counts when
    ollama_num_parallel says it should (see the test below)."""
    models = [{"name": MODEL, "context_length": 16384}]  # 4096 * 4, but num_parallel defaults to 1
    assert resident_model(models, MODEL, NUM_CTX) is None


def test_context_matches_num_ctx_times_num_parallel_when_explicitly_configured():
    models = [{"name": MODEL, "context_length": 16384}]
    assert resident_model(models, MODEL, NUM_CTX, num_parallel=4) == models[0]


def test_context_smaller_than_num_ctx_does_not_match():
    models = [{"name": MODEL, "context_length": 2048}]
    assert resident_model(models, MODEL, NUM_CTX) is None


def test_other_model_names_lists_bare_names_for_differently_named_models():
    models = [{"name": "qwen3-coder:30b-64k"}, {"name": "llama3:8b"}]
    assert other_model_names(models, MODEL, NUM_CTX) == ["qwen3-coder:30b-64k", "llama3:8b"]


def test_other_model_names_labels_the_same_name_at_the_wrong_context_with_its_context():
    """Only ever reached after resident_model found no match, so a same-named entry here is,
    by construction, at a context this gate does not recognize as ours -- named with that
    context rather than a bare name, or it would read as an unrelated model."""
    models = [{"name": MODEL, "context_length": 2048}]
    assert other_model_names(models, MODEL, NUM_CTX) == [f"{MODEL} (ctx 2048)"]


# ---- GpuYieldGate.should_yield --------------------------------------------------------------

def make_gate(ps=None, ps_exc=None, free_bytes=None, free_exc=None, last_seen_vram_gb=None,
             min_free_margin_gb=2.0, default_vram_gb=20.0, cache_ttl_s=5.0, clock=None,
             log=None, num_parallel=1, failsafe_hold_s=None, num_ctx=NUM_CTX):
    calls = {"ps": 0, "free": 0}

    def ps_fetcher():
        calls["ps"] += 1
        if ps_exc is not None:
            raise ps_exc
        return ps

    def free_mem_fetcher():
        calls["free"] += 1
        if free_exc is not None:
            raise free_exc
        return free_bytes

    kw = {}
    if failsafe_hold_s is not None:
        kw["failsafe_hold_s"] = failsafe_hold_s
    gate = GpuYieldGate(MODEL, num_ctx, ps_fetcher, free_mem_fetcher, min_free_margin_gb,
                        default_vram_gb, cache_ttl_s=cache_ttl_s, clock=clock or ticking(),
                        log=log, num_parallel=num_parallel, **kw)
    if last_seen_vram_gb is not None:
        gate.last_seen_vram_gb = last_seen_vram_gb
    return gate, calls


def test_resident_refiner_never_yields_and_records_its_own_vram():
    ps = {"models": [{"name": MODEL, "context_length": NUM_CTX, "size_vram": 19 * GIB}]}
    gate, calls = make_gate(ps=ps)
    yielding, holding = gate.should_yield()
    assert yielding is False and holding == []
    assert gate.last_seen_vram_gb == 19.0
    assert calls["free"] == 0  # resident: no need to even ask for free memory


def test_a_configured_num_ctx_is_the_context_the_resident_match_wants():
    at_shared = [{"name": MODEL, "context_length": SHARED_NUM_CTX}]
    at_default = [{"name": MODEL, "context_length": NUM_CTX}]
    assert resident_model(at_shared, MODEL, SHARED_NUM_CTX) == at_shared[0]
    assert resident_model(at_default, MODEL, SHARED_NUM_CTX) is None
    assert resident_model(at_shared, MODEL, NUM_CTX) is None
    assert resident_model(at_shared, MODEL, SHARED_NUM_CTX, num_parallel=1) == at_shared[0]
    assert other_model_names(at_default, MODEL, SHARED_NUM_CTX) == [f"{MODEL} (ctx {NUM_CTX})"]


def test_a_gate_at_the_configured_num_ctx_treats_that_runner_as_the_refiner():
    ps = {"models": [{"name": MODEL, "context_length": SHARED_NUM_CTX, "size_vram": 6 * GIB}]}
    gate, calls = make_gate(ps=ps, num_ctx=SHARED_NUM_CTX)
    assert gate.should_yield() == (False, [])
    assert gate.last_seen_vram_gb == 6.0
    assert calls["free"] == 0


def test_a_gate_at_the_configured_num_ctx_does_not_count_the_old_runner_and_yields_without_room():
    ps = {"models": [{"name": MODEL, "context_length": NUM_CTX, "size_vram": 5 * GIB}]}
    gate, _ = make_gate(ps=ps, num_ctx=SHARED_NUM_CTX, free_bytes=5 * GIB)
    yielding, holding = gate.should_yield()
    assert yielding is True
    assert holding == [f"{MODEL} (ctx {NUM_CTX})"]


def test_needed_footprint_is_the_larger_of_size_and_size_vram():
    """size_vram alone underestimates what a full GPU load needs whenever Ollama partially
    offloaded the model to CPU RAM at load time -- exactly the situation this gate exists to
    avoid repeating, so the larger of the two figures is what gets remembered."""
    ps = {"models": [{"name": MODEL, "context_length": NUM_CTX, "size": 19 * GIB,
                      "size_vram": 12 * GIB}]}
    gate, _ = make_gate(ps=ps)
    gate.should_yield()
    assert gate.last_seen_vram_gb == 19.0


def test_a_partial_offload_is_logged_exactly_once():
    logged = []
    ps = {"models": [{"name": MODEL, "context_length": NUM_CTX, "size": 19 * GIB,
                      "size_vram": 12 * GIB}]}
    gate, _ = make_gate(ps=ps, log=logged.append)
    gate.should_yield()
    gate.should_yield()
    gate.should_yield()
    assert len(logged) == 1
    assert "12.0" in logged[0] and "19.0" in logged[0]


def test_a_full_offload_is_never_logged_as_partial():
    logged = []
    ps = {"models": [{"name": MODEL, "context_length": NUM_CTX, "size": 19 * GIB,
                      "size_vram": 19 * GIB}]}
    gate, _ = make_gate(ps=ps, log=logged.append)
    gate.should_yield()
    assert logged == []


def test_evicted_with_room_loads_normally():
    ps = {"models": [{"name": "qwen3-coder:30b-64k", "context_length": 65536,
                      "size_vram": 25 * GIB}]}
    gate, _ = make_gate(ps=ps, free_bytes=30 * GIB, last_seen_vram_gb=19.0)
    yielding, holding = gate.should_yield()
    assert yielding is False
    assert holding == ["qwen3-coder:30b-64k"]


def test_evicted_without_room_yields():
    ps = {"models": [{"name": "qwen3-coder:30b-64k", "context_length": 65536,
                      "size_vram": 25 * GIB}]}
    gate, _ = make_gate(ps=ps, free_bytes=10 * GIB, last_seen_vram_gb=19.0)
    yielding, holding = gate.should_yield()
    assert yielding is True
    assert holding == ["qwen3-coder:30b-64k"]


def test_the_same_name_at_a_larger_context_is_not_resident_and_still_yields():
    """The exact scenario: qwen3-coder:30b itself, loaded at 65536 (or 8192) for
    someone else's purpose, must not be counted as our resident refiner just because it shares
    our name -- num_parallel defaults to 1, so only an exact context_length == num_ctx counts.
    Also must not update last_seen_vram_gb: that 25 GiB belongs to the other job's allocation,
    not to what our own refiner actually needs."""
    ps = {"models": [{"name": MODEL, "context_length": 65536, "size_vram": 25 * GIB}]}
    gate, _ = make_gate(ps=ps, free_bytes=5 * GIB)
    yielding, holding = gate.should_yield()
    assert yielding is True
    assert holding == [f"{MODEL} (ctx 65536)"]
    assert gate.last_seen_vram_gb is None


def test_free_memory_exactly_at_the_margin_boundary_loads_not_yields():
    ps = {"models": [{"name": "other:model"}]}
    # needed 19 + margin 2 = 21 GiB exactly
    gate, _ = make_gate(ps=ps, free_bytes=21 * GIB, last_seen_vram_gb=19.0, min_free_margin_gb=2.0)
    assert gate.should_yield() == (False, ["other:model"])


def test_never_seen_resident_falls_back_to_the_configured_default_vram():
    ps = {"models": [{"name": "other:model"}]}
    gate, _ = make_gate(ps=ps, free_bytes=15 * GIB, default_vram_gb=20.0)  # never set last_seen
    assert gate.last_seen_vram_gb is None
    yielding, _ = gate.should_yield()
    assert yielding is True  # 15 GiB free < 20 GiB default + margin


def test_nothing_else_resident_is_not_a_reason_to_yield():
    gate, _ = make_gate(ps={"models": []}, free_bytes=25 * GIB)
    assert gate.should_yield() == (False, [])


# ---- failures fall back to today's behaviour: attempt the refine/load -------------------------

def test_a_failed_ps_query_never_yields():
    gate, calls = make_gate(ps_exc=ConnectionError("down"))
    assert gate.should_yield() == (False, [])
    assert calls["ps"] == 1


def test_a_failed_free_memory_read_never_yields():
    ps = {"models": [{"name": "other:model"}]}
    gate, _ = make_gate(ps=ps, free_exc=FileNotFoundError("no nvidia-smi"))
    yielding, holding = gate.should_yield()
    assert yielding is False
    assert holding == ["other:model"]  # still reported: this much was known


# ---- caching: a burst of calls inside the TTL costs one read each, not one per call ------------
# Including a failed read: a broken /api/ps or nvidia-smi must not be retried on every single
# call inside the TTL either, or a sustained outage is exactly the case that adds the most
# latency, the opposite of what the cache is for.

def test_ps_and_free_reads_are_cached_for_a_few_seconds():
    ps = {"models": [{"name": "other:model"}]}
    clock = ticking()
    gate, calls = make_gate(ps=ps, free_bytes=25 * GIB, cache_ttl_s=5.0, clock=clock)
    gate.should_yield()
    gate.should_yield()
    clock.advance(1.0)
    gate.should_yield()
    assert calls == {"ps": 1, "free": 1}
    clock.advance(10.0)  # past the ttl
    gate.should_yield()
    assert calls == {"ps": 2, "free": 2}


def test_a_failed_ps_read_is_cached_for_the_ttl_too():
    clock = ticking()
    gate, calls = make_gate(ps_exc=ConnectionError("down"), cache_ttl_s=5.0, clock=clock)
    gate.should_yield()
    gate.should_yield()
    clock.advance(1.0)
    gate.should_yield()
    assert calls["ps"] == 1
    clock.advance(10.0)
    gate.should_yield()
    assert calls["ps"] == 2


def test_a_failed_free_memory_read_is_cached_for_the_ttl_too():
    ps = {"models": [{"name": "other:model"}]}
    clock = ticking()
    gate, calls = make_gate(ps=ps, free_exc=FileNotFoundError("no nvidia-smi"), cache_ttl_s=5.0,
                            clock=clock)
    gate.should_yield()
    gate.should_yield()
    clock.advance(1.0)
    gate.should_yield()
    assert calls["free"] == 1
    clock.advance(10.0)
    gate.should_yield()
    assert calls["free"] == 2


def test_cache_is_independent_for_ps_and_free_reads():
    """A resident refiner never reads free memory at all, so its cache must not somehow get
    populated or interfere with a later, different call that does need it."""
    ps = {"models": [{"name": MODEL, "context_length": NUM_CTX, "size_vram": 5 * GIB}]}
    gate, calls = make_gate(ps=ps, free_bytes=25 * GIB)
    gate.should_yield()
    assert calls == {"ps": 1, "free": 0}


# ---- default_free_mem_fetcher: no real subprocess call in this suite ---------------------------

def test_default_free_mem_fetcher_runs_nvidia_smi_with_its_timeout(monkeypatch):
    seen = {}

    class FakeCompleted:
        stdout = "9211\n"

    def fake_run(args, capture_output, text, timeout, check):
        seen["args"] = args
        seen["timeout"] = timeout
        seen["capture_output"] = capture_output
        seen["text"] = text
        seen["check"] = check
        return FakeCompleted()

    import subprocess
    monkeypatch.setattr(subprocess, "run", fake_run)
    fetch = default_free_mem_fetcher(timeout_s=1.0)
    assert fetch() == 9211 * 1024 * 1024
    assert seen["args"] == NVIDIA_SMI_ARGS
    assert seen["timeout"] == 1.0
    assert seen["capture_output"] is True and seen["text"] is True and seen["check"] is True


# ---- the failsafe: a single flaky read must not masquerade as an all-clear ---------------------
# should_yield() used to fail open (answer False) on
# ANY read failure, even one landing right after a real "yielding" decision -- which is itself a
# way to evict a daytime job, since the request path or keepalive would then load or refine as
# if nothing were resident. The fix remembers the last decision reached from real data and holds
# onto a recent "yielding" one across a failed read, rather than discarding it.

def test_a_failed_ps_read_holds_a_recent_yielding_decision():
    calls = {"ps": 0}
    state = {"fail": False}
    ps_ok = {"models": [{"name": "other:model"}]}

    def ps_fetcher():
        calls["ps"] += 1
        if state["fail"]:
            raise ConnectionError("down")
        return ps_ok

    clock = ticking()
    gate = GpuYieldGate(MODEL, NUM_CTX, ps_fetcher, lambda: 5 * GIB, 2.0, 20.0,
                        cache_ttl_s=5.0, clock=clock)
    # A real decision: low free memory, so this yields.
    assert gate.should_yield() == (True, ["other:model"])
    # Now /api/ps starts failing. Advance past the cache TTL so the next call actually retries
    # (and fails) the read rather than reusing the still-fresh cached success.
    state["fail"] = True
    clock.advance(6.0)
    yielding, holding = gate.should_yield()
    assert yielding is True
    assert holding == ["other:model"]
    assert calls["ps"] == 2  # the failure really was attempted, not skipped


def test_a_failed_free_memory_read_holds_a_recent_yielding_decision():
    ps = {"models": [{"name": "other:model"}]}
    state = {"fail": False}

    def free_mem_fetcher():
        if state["fail"]:
            raise TimeoutError("nvidia-smi timed out")
        return 5 * GIB

    clock = ticking()
    gate = GpuYieldGate(MODEL, NUM_CTX, lambda: ps, free_mem_fetcher, 2.0, 20.0,
                        cache_ttl_s=5.0, clock=clock)
    assert gate.should_yield() == (True, ["other:model"])
    state["fail"] = True
    clock.advance(6.0)
    assert gate.should_yield() == (True, ["other:model"])


def test_the_failsafe_does_not_apply_after_a_not_yielding_decision():
    """The held-onto decision is only ever a recent "yielding" one: a read failure right after
    a genuine "not yielding" (loads normally) must fail open exactly as it always has, not get
    stuck reporting a decision that was never "yielding" in the first place."""
    ps = {"models": [{"name": "other:model"}]}
    state = {"fail": False}

    def ps_fetcher():
        if state["fail"]:
            raise ConnectionError("down")
        return ps

    clock = ticking()
    gate = GpuYieldGate(MODEL, NUM_CTX, ps_fetcher, lambda: 30 * GIB, 2.0, 20.0,
                        cache_ttl_s=5.0, clock=clock)
    assert gate.should_yield() == (False, ["other:model"])  # plenty of free memory
    state["fail"] = True
    clock.advance(6.0)
    assert gate.should_yield() == (False, [])


def test_the_failsafe_expires_after_its_own_window():
    ps = {"models": [{"name": "other:model"}]}
    state = {"fail": False}

    def ps_fetcher():
        if state["fail"]:
            raise ConnectionError("down")
        return ps

    clock = ticking()
    gate = GpuYieldGate(MODEL, NUM_CTX, ps_fetcher, lambda: 5 * GIB, 2.0, 20.0,
                        cache_ttl_s=5.0, clock=clock, failsafe_hold_s=120.0)
    assert gate.should_yield() == (True, ["other:model"])
    state["fail"] = True
    clock.advance(121.0)  # past the failsafe window, and past the cache ttl
    assert gate.should_yield() == (False, [])  # no recent good decision left to trust


def test_a_successful_read_resets_the_failsafe_window():
    """A recovery is noticed as soon as a read actually succeeds again, and that fresh decision
    (whatever it says) is what a LATER failure would fall back on -- not the original one."""
    ps_busy = {"models": [{"name": "other:model"}]}
    ps_idle = {"models": []}
    state = {"mode": "busy"}

    def ps_fetcher():
        if state["mode"] == "fail":
            raise ConnectionError("down")
        return ps_busy if state["mode"] == "busy" else ps_idle

    def free_mem_fetcher():
        # The daytime job actually finishing frees the memory it was holding, not just its
        # /api/ps entry: modeled here so the "idle" read is unambiguously a real recovery.
        return (5 if state["mode"] == "busy" else 30) * GIB

    clock = ticking()
    gate = GpuYieldGate(MODEL, NUM_CTX, ps_fetcher, free_mem_fetcher, 2.0, 20.0,
                        cache_ttl_s=5.0, clock=clock, failsafe_hold_s=120.0)
    assert gate.should_yield() == (True, ["other:model"])
    clock.advance(6.0)
    state["mode"] = "idle"
    assert gate.should_yield() == (False, [])  # the daytime job actually finished
    clock.advance(6.0)
    state["mode"] = "fail"
    assert gate.should_yield() == (False, [])  # falls open: the last good decision was False


# ---- GpuYieldGate is shared across threads: one lock for the whole decision --------------------

def test_should_yield_serializes_concurrent_callers():
    """A burst of calls from different threads (a request and the keepalive can both call this)
    must wait on one fetch rather than both fetching in parallel, and the partial-offload log
    line (a one-shot) must never double-fire because two threads both passed the "not yet
    logged" check before either set the flag."""
    import threading as th

    from helpers import wait_until

    class CountingLock:
        """The gate's lock, saying how many callers are really blocked in acquire()."""

        def __init__(self):
            self._lock, self._guard, self.blocked = th.Lock(), th.Lock(), 0

        def __enter__(self):
            if self._lock.locked():
                with self._guard:
                    self.blocked += 1
            self._lock.acquire()
            return self

        def __exit__(self, *exc):
            self._lock.release()

    entered = []
    release = th.Event()

    def slow_ps_fetcher():
        entered.append(1)
        try:
            release.wait(30)              # held open until the test releases it
        finally:
            release.set()
        return {"models": [{"name": MODEL, "context_length": NUM_CTX, "size": 19 * GIB,
                            "size_vram": 12 * GIB}]}

    logged = []
    gate = GpuYieldGate(MODEL, NUM_CTX, slow_ps_fetcher, lambda: 30 * GIB, 2.0, 20.0,
                        log=logged.append)
    spy = gate._lock = CountingLock()
    results = []
    threads = [th.Thread(target=lambda: results.append(gate.should_yield())) for _ in range(5)]
    for t in threads:
        t.start()
    # One thread is inside the fetch and the other four are really blocked on the lock.
    assert wait_until(lambda: spy.blocked >= 4, timeout=5)
    assert len(entered) == 1  # only one thread is actually inside the fetch so far
    release.set()
    for t in threads:
        t.join(2)
    assert len(entered) == 1  # the other four waited for the lock and reused the cached result
    assert len(logged) == 1  # the partial-offload line fired exactly once, not once per thread
    assert results == [(False, [])] * 5
