"""Local Ollama cleanup with guardrails. Any failure returns the raw text; the paste never blocks."""
from __future__ import annotations

import time
from typing import Callable

from .base import RefineResult, system_prompt
# The guard pipeline lives in guards.py, shared with the OpenAI-compatible refiner. These names
# are re-exported because callers import them from here.
from .guards import (ALLOWANCE_FRACTION, MIN_ALLOWANCE_CHARS, SCRIPT_FLIP_HIGH,  # noqa: F401
                     SCRIPT_FLIP_LOW, SCRIPT_FLIP_MIN_TOKENS, SCRIPT_FLIP_MODES,
                     WORD_DRIFT_MODES, fallback_result, guard_reply, length_ok,
                     prepare_input, script_flipped, word_drift_detected)
from .gpu_yield import GpuYieldGate, default_free_mem_fetcher, default_ps_fetcher

# Ollama's server default context is 32768 tokens, and the KV cache for it is allocated up
# front: `ollama ps` showed a 4.7 GB model resident at 6.4 GB. Sized for the worst case rather
# than the typical one: a 120 s Hinglish dictation (Devanagari runs about 3 tokens per word on
# Qwen) plus a system prompt of 450 to 500 tokens plus num_predict=1024 does not fit in 2048,
# and Ollama would shift the window and drop the system prompt. 4096 costs about 110 MB more KV
# cache at the observed 53 KB per token, still a fraction of the default.
# This is the default of `refine.num_ctx`; a deployment that shares the one resident copy of the
# model with another caller sets it to whatever that caller asks Ollama for (see the README).
NUM_CTX = 4096

# How long the GPU yield gate's own /api/ps and nvidia-smi reads stay cached: long enough that a
# burst of dictations does not add latency, short enough that a change on the server (a daytime job
# starting or ending) is noticed within a few seconds either way.
YIELD_CACHE_TTL_S = 5.0


def _default_client_factory(host: str, timeout_s: float):
    import ollama

    return ollama.Client(host=host, timeout=timeout_s)


class OllamaRefiner:
    name = "ollama"

    def __init__(self, model: str, host: str, timeout_s: float, keep_alive: str,
                 client_factory: Callable | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 yield_to_gpu_work: bool = True, yield_min_free_margin_gb: float = 2.0,
                 refiner_vram_gb_default: float = 20.0,
                 ollama_num_parallel: int = 1,
                 num_ctx: int = NUM_CTX,
                 strict_word_guard: bool = True,
                 ps_fetcher: Callable[[], dict] | None = None,
                 free_mem_fetcher: Callable[[], int] | None = None) -> None:
        self.model, self.host, self.timeout_s, self.keep_alive = model, host, timeout_s, keep_alive
        self.num_ctx = num_ctx
        self.strict_word_guard = strict_word_guard
        self.last_warmup_error = ""
        self._factory = client_factory or _default_client_factory
        self._clock = clock
        self._client = None
        self.yield_to_gpu_work = yield_to_gpu_work
        self._yield_gate = GpuYieldGate(
            model, self.num_ctx,
            ps_fetcher or default_ps_fetcher(host),
            free_mem_fetcher or default_free_mem_fetcher(),
            yield_min_free_margin_gb, refiner_vram_gb_default,
            cache_ttl_s=YIELD_CACHE_TTL_S, clock=clock, num_parallel=ollama_num_parallel,
        )

    def should_yield(self) -> tuple[bool, list[str]]:
        """Whether this refiner should give way to other GPU work right now, and if so, who is
        holding it. `yield_to_gpu_work=False` skips the gate entirely (never even reads /api/ps
        or nvidia-smi), which is also what happens harmlessly on a host with no `nvidia-smi` at
        all (the Mac): the free-memory read fails, the gate answers False, and this is a no-op."""
        if not self.yield_to_gpu_work:
            return False, []
        return self._yield_gate.should_yield()

    def _get_client(self):
        if self._client is None:
            self._client = self._factory(self.host, self.timeout_s)
        return self._client

    def _chat_on(self, client, messages: list[dict], num_predict: int):
        return client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": 0.0, "num_predict": num_predict, "num_ctx": self.num_ctx},
            keep_alive=self.keep_alive,
            stream=True,
            think=False,
        )

    def _chat(self, messages: list[dict], num_predict: int):
        return self._chat_on(self._get_client(), messages, num_predict)

    def refine(self, text: str, mode: str) -> RefineResult:
        prompt = system_prompt(mode)  # raises on bad mode before any network call
        trimmed_text, input_loop_trimmed = prepare_input(text)

        def fallback(reason: str) -> RefineResult:
            return fallback_result(trimmed_text, reason, self.name, input_loop_trimmed)

        parts: list[str] = []
        t0 = self._clock()
        try:
            for chunk in self._chat([{"role": "system", "content": prompt},
                                     {"role": "user", "content": trimmed_text}], num_predict=1024):
                content = chunk["message"].get("content") or ""
                parts.append(content)  # a null content field must not splice literal "None" in
                if self._clock() - t0 > self.timeout_s:
                    return fallback("timeout")  # stop consuming; the paste must not wait
        except Exception as e:  # noqa: BLE001 - fallback is the contract
            return fallback(type(e).__name__)
        return guard_reply(trimmed_text, "".join(parts), mode, self.name, input_loop_trimmed,
                           self.strict_word_guard)

    def warmup(self, timeout_s: float | None = None) -> float:
        """Best-effort warm-up chat. When `timeout_s` is given, it runs through a fresh
        client built at that timeout instead of the cached request-path client: a cold
        model load can take several seconds, far longer than the short timeout the request
        path needs to keep the Mac client inside its own budget, and the two must not share
        a client or the request path would inherit the long timeout too.

        The loop checks its own wall clock per chunk, the same way `refine()` does: the
        client's own `timeout` is only a per-read socket timeout, so a server that keeps
        sending small chunks (a dribbling stream, or one stuck generating forever) would
        never trip it and could hold this thread -- the watchdog's keepalive thread, not a
        request thread, but one still worth bounding -- open indefinitely."""
        t0 = self._clock()
        self.last_warmup_error = ""
        budget = self.timeout_s if timeout_s is None else timeout_s
        one_off = timeout_s is not None
        client = self._factory(self.host, timeout_s) if one_off else self._get_client()
        try:
            for _ in self._chat_on(client, [{"role": "user", "content": "ok"}], num_predict=1):
                if self._clock() - t0 > budget:
                    self.last_warmup_error = "timeout"
                    break  # stop consuming; this thread must not wait on a dribbling stream
        except Exception as e:  # noqa: BLE001 - warm-up is best effort, but not silent:
            # a swallowed error here is a refiner that falls back on every dictation with
            # nothing at the terminal to say why. cmd_run reads this and prints one line.
            self.last_warmup_error = type(e).__name__
        finally:
            if one_off:
                close = getattr(client, "close", None)
                if close is not None:
                    close()
        return self._clock() - t0
