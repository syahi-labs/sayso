"""Local Ollama cleanup with guardrails. Any failure returns the raw text; the paste never blocks."""
from __future__ import annotations

import time
from typing import Callable

from ..textstats import (REPETITION_LOOP_REASON, collapse_input_echo, collapse_whole_repeat,
                         latin_ratio, trim_repetition_loops, word_drift,
                         word_sequence_changed)
from .base import (REASON_LENGTH_RATIO, REASON_SCRIPT_FLIP, REASON_WORD_DRIFT, RefineResult,
                   system_prompt)
from .gpu_yield import GpuYieldGate, default_free_mem_fetcher, default_ps_fetcher

MIN_ALLOWANCE_CHARS = 15
ALLOWANCE_FRACTION = 0.4
SCRIPT_FLIP_MODES = ("clean", "formal")
SCRIPT_FLIP_MIN_TOKENS = 3
SCRIPT_FLIP_HIGH = 0.8
SCRIPT_FLIP_LOW = 0.2
# hindi and english modes are meant to change the words on purpose (transliteration,
# translation), so word drift is only meaningful where the content is supposed to survive
# unchanged. formal mode is excluded too: its job is to tighten wording, which legitimately
# drops and replaces words, so word_drift would reject real tightening as if it were a rewrite.
WORD_DRIFT_MODES = ("clean",)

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


def script_flipped(mode: str, text: str, out: str) -> bool:
    """True when cleanup swung a script-pure input to the opposite script entirely -- a
    stronger, more concrete failure than a length change, and hindi/english modes are meant
    to change script on purpose so they are exempt. Skipped on very short input where a
    handful of tokens make the ratio noisy."""
    if mode not in SCRIPT_FLIP_MODES:
        return False
    if len(text.split()) < SCRIPT_FLIP_MIN_TOKENS:
        return False
    in_ratio, out_ratio = latin_ratio(text), latin_ratio(out)
    return ((in_ratio >= SCRIPT_FLIP_HIGH and out_ratio <= SCRIPT_FLIP_LOW)
            or (in_ratio <= SCRIPT_FLIP_LOW and out_ratio >= SCRIPT_FLIP_HIGH))


def _default_client_factory(host: str, timeout_s: float):
    import ollama

    return ollama.Client(host=host, timeout=timeout_s)


def word_drift_detected(mode: str, text: str, out: str, strict: bool = True) -> bool:
    """True when cleanup dropped or introduced a word -- the failure a loose length-ratio
    check misses because a reworded reply can land within the character allowance. Evaluated
    ahead of length_ok/script_flipped so its reason wins when more than one guardrail trips.
    `strict` (refine.strict_word_guard) also rejects a moved, dropped or doubled copy of a word
    that still appears somewhere, which the presence check alone lets through."""
    if mode not in WORD_DRIFT_MODES:
        return False
    if strict:
        return word_sequence_changed(text, out)
    missing, added = word_drift(text, out)
    return bool(missing or added)


def length_ok(mode: str, text: str, out: str) -> bool:
    if mode == "english":
        return True  # translation legitimately changes length
    allowance = max(MIN_ALLOWANCE_CHARS, ALLOWANCE_FRACTION * len(text))
    delta = len(out) - len(text)
    if mode == "formal":
        return delta <= allowance  # tightening may shorten as much as it likes
    return abs(delta) <= allowance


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
        # The raw text is whisper's, not the refiner's, but a hallucinated repetition loop can
        # just as easily be sitting in it; trimmed once, up front, so every fallback below
        # returns text that was never going to re-paste an untrimmed loop it could fix for free.
        # input_loop_trimmed is carried on every RefineResult this call returns (even a real
        # fallback for some other reason), so a caller can tell a loop was trimmed out of the
        # pasted text even when `reason` holds something else -- reason can only ever report
        # one thing, and a real fallback reason always wins that slot (see below).
        trimmed_text, input_notes = trim_repetition_loops(text)
        input_loop_trimmed = bool(input_notes)

        def fallback(reason: str) -> RefineResult:
            return RefineResult(text=trimmed_text, used_fallback=True, reason=reason,
                                backend=self.name, loop_trimmed=input_loop_trimmed)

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
        out = "".join(parts).strip()
        if not out:
            return fallback("empty")
        # Trimmed here, but not acted on yet: a self-repeating hallucination the model
        # faithfully reproduced would otherwise still look, to the length/script checks below,
        # like the model rewrote or shortened the text, which it did not. The other guardrails
        # still run on the trimmed pair, though, because a loop is not a licence to skip them:
        # a reply that both loops AND drops or translates real content must still fall back on
        # that failure, not quietly report "repetition_loop" as if trimming were all that
        # happened to it.
        # The reply can also be the input said twice over (a doubled
        # transcript, cause unknown). Checked FIRST, against the input, so it needs no word
        # floor: neither word_drift (presence only: X and X+X have one token set) nor length_ok
        # (its allowance never drops below 15 characters) sees a short doubled reply.
        out, echo_notes = collapse_input_echo(trimmed_text, out)
        # Then the loop trim. A whole-utterance repeat in the reply is collapsed only when the
        # input was not itself one: the refiner has no audio to tell a real "oh my god, oh my
        # god" from a duplicate, but it can tell that it was never given a doubling, so it may
        # never ADD one and never gets to delete one the speaker said.
        input_is_repeat = bool(collapse_whole_repeat(trimmed_text)[1])
        out, out_notes = trim_repetition_loops(out, collapse_repeat=not input_is_repeat)
        out_notes = echo_notes + out_notes
        if word_drift_detected(mode, trimmed_text, out, self.strict_word_guard):
            return fallback(REASON_WORD_DRIFT)
        if not length_ok(mode, trimmed_text, out):
            return fallback(REASON_LENGTH_RATIO)
        if script_flipped(mode, trimmed_text, out):
            return fallback(REASON_SCRIPT_FLIP)
        if out_notes:
            return RefineResult(text=out, used_fallback=False, reason=REPETITION_LOOP_REASON,
                                backend=self.name, loop_trimmed=True)
        return RefineResult(text=out, used_fallback=False, reason="", backend=self.name,
                            loop_trimmed=input_loop_trimmed)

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
