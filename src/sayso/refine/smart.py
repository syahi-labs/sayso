"""The Smart clean-up tier: our own Qwen3-0.6B LoRA (GGUF q4_k_m) run by llama.cpp on this Mac.

Nothing leaves the machine. The prompt is the exact one the model was trained on (ChatML, the
fixed system line, no thinking block), decoded greedily and stopped at `<|im_end|>`. The reply is
never trusted: it goes through the deterministic question-mark pass (`qmark`, the shipped v3 +
qmark config) and then the same guards the Power tier uses (`guards.guard_reply`: word drift,
length, script flip, loop and echo trims). Any failure, a missing file, a load error, a timeout, a
reply that does not pass, returns the transcript with `used_fallback`, and the pipeline then
pastes the Basic clean-up or the raw text, exactly as it does for Power.

Smart was trained for `clean` mode only. In `hindi`, `english` and `formal` mode it steps aside
(reason `mode_unsupported`) rather than guess.

llama.cpp is imported only when the model is first loaded, so the Basic tier never pays for it,
and a Mac without the library (an Intel Mac, a source install without the `smart` extra) gets a
fallback with a clear reason, not a crash. One model object is shared and calls take a lock: it is
not safe to run two generations on it at once.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

from ..textstats import trim_repetition_loops
from . import smart_model
from .base import MODES, RefineResult
from .guards import guard_reply
from .qmark import fix_question_marks

SYSTEM_PROMPT = "Clean this dictation. Keep every word."
IM_END = "<|im_end|>"
NAME = "smart"

N_CTX = 4096
# A reply is about as long as the transcript. Past this many prompt tokens the reply could not be
# sure to fit, and a cut-off reply would be refused anyway, so the transcript is left alone.
MAX_PROMPT_TOKENS = 1800
MAX_NEW_TOKENS = 1536
DEFAULT_TIMEOUT_S = 10.0

REASON_NO_MODEL = "no_model"
REASON_NO_RUNTIME = "no_runtime"
REASON_MODE = "mode_unsupported"
REASON_TOO_LONG = "too_long"
REASON_TRUNCATED = "truncated"


def build_prompt(text: str) -> str:
    """The training format, character for character. The assistant turn is left open."""
    return (f"<|im_start|>system\n{SYSTEM_PROMPT}{IM_END}\n"
            f"<|im_start|>user\n{text}{IM_END}\n"
            f"<|im_start|>assistant\n")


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

    def __init__(self, path_fn: Callable[[], Path | None] = smart_model.usable_path, *,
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
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()
        self.last_warmup_error = ""

    # ---- model -------------------------------------------------------------------------------

    def _model(self):
        """The loaded model, loading it on first use. Raises `_Unavailable` with a reason."""
        with self._load_lock:
            if self._llm is not None:
                return self._llm
            path = self._path_fn()
            if path is None:
                raise _Unavailable(REASON_NO_MODEL)
            try:
                self._llm = self._loader(path, self.n_ctx, self.n_threads, self.use_gpu)
            except ImportError:
                raise _Unavailable(REASON_NO_RUNTIME) from None
            except Exception as exc:  # noqa: BLE001 - a file llama.cpp refuses, or no memory
                raise _Unavailable(type(exc).__name__) from None
            return self._llm

    def close(self) -> None:
        """Let go of the model (and its memory). Safe to call twice."""
        with self._load_lock, self._run_lock:
            llm, self._llm = self._llm, None
        close = getattr(llm, "close", None)
        if close is not None:
            try:
                close()
            except Exception:  # noqa: BLE001
                pass

    # ---- the Refiner protocol ----------------------------------------------------------------

    def refine(self, text: str, mode: str) -> RefineResult:
        if mode not in MODES:
            raise ValueError(f"unknown refine mode: {mode}")
        trimmed_text, input_notes = trim_repetition_loops(text)
        input_loop_trimmed = bool(input_notes)

        def fallback(reason: str) -> RefineResult:
            return RefineResult(text=trimmed_text, used_fallback=True, reason=reason,
                                backend=self.name, loop_trimmed=input_loop_trimmed)

        if mode != "clean":
            return fallback(REASON_MODE)
        if not trimmed_text.strip():
            return RefineResult(text=trimmed_text, used_fallback=False, reason="",
                                backend=self.name, loop_trimmed=input_loop_trimmed)
        try:
            llm = self._model()
            t0 = self._clock()   # the time limit is for the writing, not for a first-use load
            raw, why = self._generate(llm, trimmed_text, t0)
        except _Unavailable as exc:
            return fallback(str(exc))
        except Exception as exc:  # noqa: BLE001 - fallback is the contract
            return fallback(type(exc).__name__)
        if why:
            return fallback(why)
        out = raw.strip()
        if not out:
            return fallback("empty")
        return guard_reply(trimmed_text, fix_question_marks(out), mode, self.name,
                           input_loop_trimmed, self.strict_word_guard)

    def _generate(self, llm, text: str, t0: float) -> tuple[str, str]:
        """(reply, why-not). Streams so the clock is checked between tokens: a slow Mac must not
        hold the paste."""
        prompt = build_prompt(text)
        # special=True so <|im_start|> and <|im_end|> are the single tokens the model was trained on
        n_prompt = len(llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True))
        if n_prompt > MAX_PROMPT_TOKENS:
            return "", REASON_TOO_LONG
        budget = min(MAX_NEW_TOKENS, self.n_ctx - n_prompt)
        parts: list[str] = []
        finish = ""
        with self._run_lock:
            stream = llm.create_completion(prompt, max_tokens=budget, temperature=0.0,
                                           stop=[IM_END], stream=True)
            try:
                for chunk in stream:
                    choice = chunk["choices"][0]
                    parts.append(choice.get("text") or "")
                    finish = choice.get("finish_reason") or finish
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
        """Load the model so the first dictation does not pay for it. Best effort: a missing file
        or runtime is recorded in `last_warmup_error` and the dictation path falls back."""
        t0 = self._clock()
        self.last_warmup_error = ""
        try:
            self._model()
        except _Unavailable as exc:
            self.last_warmup_error = str(exc)
        except Exception as exc:  # noqa: BLE001
            self.last_warmup_error = type(exc).__name__
        return self._clock() - t0


class _Unavailable(Exception):
    """The model cannot be used right now; the message is the fallback reason."""
