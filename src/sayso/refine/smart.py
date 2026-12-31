"""The Smart clean-up tier: our own Qwen3-0.6B LoRA (GGUF q4_k_m) run by llama.cpp on this Mac.

Nothing leaves the machine. The prompt is the exact one the model was trained on (ChatML, the
fixed system line, no thinking block), decoded greedily and stopped at `<|im_end|>`. The reply is
never trusted: a danda that ends a Roman-script sentence becomes a full stop (`danda`), then the
reply goes through the same guards openai_refiner.py uses (`guards.guard_reply`: word drift,
length, script flip, changed numbers, loop and echo trims). Any failure, a missing file, a load
error, a timeout, a reply that does not pass, returns the transcript with `used_fallback`, and the
pipeline then pastes the Basic clean-up or the raw text, exactly as it does for Power.

Smart was trained for `clean` mode only. In `hindi`, `english` and `formal` mode it steps aside
(reason `mode_unsupported`) rather than guess.

llama.cpp is imported only when the model is first loaded, so the Basic tier never pays for it,
and a Mac without the library (a source install without the `smart` extra) gets a
fallback with a clear reason, not a crash. One model object is shared and calls take a lock: it is
not safe to run two generations on it at once.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

from . import smart_model
from .base import MODES, REASON_STOPPED, RefineResult
from .danda import latin_danda_to_period
from .guards import fallback_result, guard_reply, prepare_input

SYSTEM_PROMPT = "Clean this dictation. Keep every word."
IM_END = "<|im_end|>"
NAME = "smart"

N_CTX = 2048
MAX_NEW_TOKENS = 1536
DEFAULT_TIMEOUT_S = 10.0
# Measured on an M1 Pro: about 110 generated tokens a second. A reply is about as long as the
# transcript, so the longest prompt worth sending is what the time limit can pay for, with a
# margin. Above it the dictation would burn the whole limit and fall back anyway.
GEN_TOKENS_PER_S = 110
CEILING_MARGIN = 0.7
# Quality caps, measured with the shipped GGUF on made-up English, Hindi and Hinglish lines.
# English and Hinglish lines up to about 142 words came back used; English fell at 161 words (only
# 173 tokens), so words are capped. Devanagari costs about 4 tokens a word and drifts earlier: a
# 120-word Hindi line (485 tokens) drifted after 2 to 3 s while 60 and 90 words were used, so
# Hindi is bounded by tokens. Beyond either cap Smart spends seconds and then falls back anyway.
QUALITY_MAX_TOKENS = 420
QUALITY_MAX_WORDS = 140
# How long a failure (no file, a load error) is remembered, so a broken Smart does not retry the
# load on every dictation.
FAILURE_MEMORY_S = 60.0
# How long a dictation waits for the lock while the model is not loaded yet, which means a load
# (the warm-up after choosing Smart) is holding it. Loads take seconds, so the dictation does not
# wait for one: it falls back at once with reason "loading", which history records.
LOADING_WAIT_S = 0.3
# The warm-up's dry run: long enough to pass the short-transcript skip and to build every compute
# graph the first real dictation would otherwise build. Made up, and thrown away.
WARMUP_TEXT = "um so the meeting with Kavya Labs is at four, uh, and then we review the plan"

REASON_NO_MODEL = "no_model"
REASON_NO_RUNTIME = "no_runtime"
REASON_MODE = "mode_unsupported"
REASON_TOO_LONG = "too_long"
REASON_TRUNCATED = "truncated"
REASON_LOADING = "loading"
REASON_CLOSED = "closed"

# A transcript containing "<|" would be read as a special token (the prompt is tokenised with
# special tokens on). A zero width space between the two characters stops that, and is taken out
# of the reply again.
_ESC = "<\u200b|"


def build_prompt(text: str) -> str:
    """The training format, character for character. The assistant turn is left open."""
    text = text.replace("<|", _ESC)
    return (f"<|im_start|>system\n{SYSTEM_PROMPT}{IM_END}\n"
            f"<|im_start|>user\n{text}{IM_END}\n"
            f"<|im_start|>assistant\n")


def prompt_ceiling(timeout_s: float, n_ctx: int = N_CTX) -> int:
    """The most prompt tokens Smart will take, from the time limit and the context size."""
    # (n_ctx - 64) // 2: the reply is about as long as the prompt and both must fit
    return max(32, min(int(timeout_s * GEN_TOKENS_PER_S * CEILING_MARGIN), n_ctx - 256,
                       (n_ctx - 64) // 2, QUALITY_MAX_TOKENS))


def runtime_problem() -> str:
    """"" when llama-cpp-python imports, else the reason in a few words. Imports it, so it can
    take a moment the first time; never loads a model."""
    try:
        import llama_cpp  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - ImportError, or a library that fails to link
        return type(exc).__name__
    return ""


def metal_available() -> bool | None:
    """True when llama.cpp was built with GPU offload (Metal on a Mac), False when it was not,
    None when the library does not import. Reads a flag; loads no model."""
    try:
        import llama_cpp

        return bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:  # noqa: BLE001
        return None


def llama_version() -> str:
    try:
        import llama_cpp

        return str(getattr(llama_cpp, "__version__", "") or "")
    except Exception:  # noqa: BLE001
        return ""


def _default_loader(path: Path, n_ctx: int, n_threads: int | None, use_gpu: bool):
    from llama_cpp import Llama

    return Llama(model_path=str(path), n_ctx=n_ctx, n_gpu_layers=-1 if use_gpu else 0,
                 n_threads=n_threads, verbose=False)


class SmartRefiner:
    name = NAME

    def __init__(self, path_fn: Callable[[], Path | None] = smart_model.ready_path, *,
                 timeout_s: float = DEFAULT_TIMEOUT_S, strict_word_guard: bool = True,
                 n_ctx: int = N_CTX, n_threads: int | None = None, use_gpu: bool = True,
                 loader: Callable | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._path_fn = path_fn
        self.timeout_s, self.strict_word_guard = timeout_s, strict_word_guard
        self.n_ctx, self.n_threads, self.use_gpu = n_ctx, n_threads, use_gpu
        self._loader = loader or _default_loader
        self._clock = clock
        self._llm = None
        # One lock for everything that touches the model: loading, tokenising, generating and
        # closing. llama.cpp objects are not safe to use from two threads, and a close must never
        # free the handle under a tokenise or a generation.
        self._lock = threading.Lock()
        self._closed = False
        self._failed: tuple[float, str] | None = None   # (until, reason)
        self.last_warmup_error = ""

    # ---- model (call with the lock held) -----------------------------------------------------

    def _model(self, retry: bool = False):
        if self._closed:
            raise _Unavailable(REASON_CLOSED)
        if self._llm is not None:
            return self._llm
        if retry:
            self._failed = None
        if self._failed is not None and self._clock() < self._failed[0]:
            raise _Unavailable(self._failed[1])
        try:
            path = self._path_fn()
            if path is None:
                raise _Unavailable(REASON_NO_MODEL)
            try:
                self._llm = self._loader(path, self.n_ctx, self.n_threads, self.use_gpu)
            except ImportError:
                raise _Unavailable(REASON_NO_RUNTIME) from None
            except Exception as exc:  # noqa: BLE001 - a file llama.cpp refuses, or no memory
                raise _Unavailable(type(exc).__name__) from None
        except _Unavailable as exc:
            self._failed = (self._clock() + FAILURE_MEMORY_S, str(exc))
            raise
        return self._llm

    def close(self) -> None:
        """Let go of the model (and its memory) and refuse any later use. The flag is set first, so
        a generation in flight stops at its next token and the lock comes free quickly. Call it
        off the main thread: it waits for that. Safe to call twice. Choosing Smart, Basic and Smart
        again in quick succession can briefly hold two models, because a load or a hash that is
        already running cannot be interrupted; the older one is freed when it finishes."""
        self._closed = True
        with self._lock:
            llm, self._llm = self._llm, None
            close = getattr(llm, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass

    # ---- the Refiner protocol ----------------------------------------------------------------

    # `refine` takes a `stop`, asked between tokens (Transcribe Again, sayso.again): once it says
    # so the model is let go, and what comes back is a fallback that nobody wants.
    takes_stop = True

    def refine(self, text: str, mode: str,
               stop: Callable[[], bool] | None = None) -> RefineResult:
        if mode not in MODES:
            raise ValueError(f"unknown refine mode: {mode}")
        trimmed_text, input_loop_trimmed = prepare_input(text)

        def fallback(reason: str) -> RefineResult:
            return fallback_result(trimmed_text, reason, self.name, input_loop_trimmed)

        if mode != "clean":
            return fallback(REASON_MODE)
        if not trimmed_text.strip():
            return RefineResult(text=trimmed_text, used_fallback=False, reason="",
                                backend=self.name, loop_trimmed=input_loop_trimmed)
        if len(trimmed_text.split()) > QUALITY_MAX_WORDS:   # before the lock and any model load
            return fallback(REASON_TOO_LONG)
        if self._closed:
            return fallback(REASON_CLOSED)
        started = self._clock()
        # A load that is still running (the warm-up) or another generation holds the lock. The
        # paste must not wait longer than the time limit for it, and never waits out a load.
        # One deadline for the whole call: the wait for the lock and the writing share it.
        wait = self.timeout_s if self._llm is not None else min(self.timeout_s, LOADING_WAIT_S)
        if not self._lock.acquire(timeout=wait):
            return fallback(REASON_LOADING)
        try:
            if stop is not None and stop():
                return fallback(REASON_STOPPED)
            loaded = self._llm is not None
            llm = self._model()
            # A first-use load is not charged to the writing, but the time already spent waiting
            # for the lock is.
            t0 = started if loaded else self._clock()
            raw, why = self._generate(llm, trimmed_text, t0, stop)
        except _Unavailable as exc:
            return fallback(str(exc))
        except Exception as exc:  # noqa: BLE001 - fallback is the contract
            return fallback(type(exc).__name__)
        finally:
            self._lock.release()
        if why:
            return fallback(why)
        out = raw.replace(_ESC, "<|").strip()
        if not out:
            return fallback("empty")
        return guard_reply(trimmed_text, latin_danda_to_period(out), mode, self.name,
                           input_loop_trimmed, self.strict_word_guard)

    def _generate(self, llm, text: str, t0: float,
                  stop: Callable[[], bool] | None = None) -> tuple[str, str]:
        """(reply, why-not). Called with the lock held. Streams so the clock, the closed flag and
        `stop` are checked between tokens: a slow Mac must not hold the paste."""
        prompt = build_prompt(text)
        # special=True so <|im_start|> and <|im_end|> are the single tokens the model was trained on
        n_prompt = len(llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True))
        if n_prompt > prompt_ceiling(self.timeout_s, self.n_ctx):
            return "", REASON_TOO_LONG
        budget = min(MAX_NEW_TOKENS, self.n_ctx - n_prompt)
        parts: list[str] = []
        finish = ""
        stream = llm.create_completion(prompt, max_tokens=budget, temperature=0.0,
                                       stop=[IM_END], stream=True)
        try:
            for chunk in stream:
                choice = chunk["choices"][0]
                parts.append(choice.get("text") or "")
                finish = choice.get("finish_reason") or finish
                if self._closed:
                    return "", REASON_CLOSED
                if stop is not None and stop():
                    return "", REASON_STOPPED
                if self._clock() - t0 > self.timeout_s:
                    return "", "timeout"
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()   # stop generating now, do not leave it half-run
        if finish == "length":
            return "", REASON_TRUNCATED   # cut off by the token budget: never paste half a reply
        return "".join(parts), ""

    def warmup(self, timeout_s: float | None = None) -> float:
        """Load the model so the first dictation does not pay for it, and hash a file that only
        matched in size. Best effort: a missing file or runtime is recorded in `last_warmup_error`
        and the dictation path falls back. `timeout_s` is accepted for the Refiner protocol and
        not used: a load is not cut short. Waits for the lock, so run it off the main thread."""
        t0 = self._clock()
        self.last_warmup_error = ""
        with self._lock:
            try:
                self._model(retry=True)
            except _Unavailable as exc:
                self.last_warmup_error = str(exc)
            except Exception as exc:  # noqa: BLE001
                self.last_warmup_error = type(exc).__name__
        if not self.last_warmup_error:
            self.dry_run()
        return self._clock() - t0

    def dry_run(self) -> None:
        """One throwaway clean-up of a made-up sentence, so llama.cpp builds its GPU graphs now
        and not on the first dictation. Best effort, and its reply is never pasted."""
        try:
            self.refine(WARMUP_TEXT, "clean")
        except Exception:  # noqa: BLE001 - a failed dry run costs time, never a dictation
            pass


class _Unavailable(Exception):
    """The model cannot be used right now; the message is the fallback reason."""
