"""Clean-up through any server that speaks POST {base_url}/chat/completions (LM Studio,
llama.cpp server, vLLM, a hosted API). Same prompt and same guards as the Ollama refiner; any
failure returns the raw text and the paste never blocks.

stdlib urllib only. The dictated text goes to refine.base_url and nowhere else: redirects are
not followed, and no failure reason ever carries a URL, a header or an exception message, so a
key cannot reach the history file or a log through this module."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable

from .base import RefineResult, system_prompt
from .endpoint import DEFAULT_KEY_ENV, is_loopback_host, validate_base_url
from .guards import fallback_result, guard_reply, prepare_input

MAX_TOKENS = 1024
MAX_BODY_BYTES = 1 << 20
READ_CHUNK = 16384
MODELS_TIMEOUT_S = 3.0


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect could move the text (and the key) to a host the user never chose."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def read_key(env_name: str = DEFAULT_KEY_ENV) -> str:
    """The key from the environment variable, or "" when unset. Never from the config file."""
    return os.environ.get(env_name or DEFAULT_KEY_ENV, "").strip()


class _Failure(Exception):
    """Carries only a short fixed reason, never a message from the network layer."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _http(method: str, url: str, key: str, timeout_s: float, clock: Callable[[], float],
          body: dict | None = None) -> object:
    """One request, bounded by an overall deadline. Returns the parsed JSON or raises _Failure."""
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = clock()
    try:
        with _OPENER.open(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise _Failure(f"http_{status}")
            chunks: list[bytes] = []
            size = 0
            while True:
                if clock() - t0 > timeout_s:
                    raise _Failure("timeout")
                chunk = resp.read(READ_CHUNK)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_BODY_BYTES:
                    raise _Failure("too_large")
                chunks.append(chunk)
    except _Failure:
        raise
    except urllib.error.HTTPError as e:
        raise _Failure(f"http_{e.code}") from None
    except TimeoutError:
        raise _Failure("timeout") from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError):
            raise _Failure("timeout") from None
        raise _Failure("unreachable") from None
    except Exception:  # noqa: BLE001 - fallback is the contract
        raise _Failure("error") from None
    try:
        return json.loads(b"".join(chunks).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise _Failure("bad_json") from None


def list_models(base_url: str, key: str, timeout_s: float = MODELS_TIMEOUT_S,
                clock: Callable[[], float] = time.monotonic) -> list[str]:
    """GET {base_url}/models. Sends no dictation text. Raises ValueError (bad URL) or _Failure."""
    url = validate_base_url(base_url) + "/models"
    doc = _http("GET", url, key, timeout_s, clock)
    items = doc.get("data") if isinstance(doc, dict) else None
    if not isinstance(items, list):
        raise _Failure("bad_json")
    return [m["id"] for m in items if isinstance(m, dict) and isinstance(m.get("id"), str)]


class OpenAIRefiner:
    name = "openai"

    def __init__(self, model: str, base_url: str, timeout_s: float, api_key: str = "",
                 strict_word_guard: bool = True,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.base_url = validate_base_url(base_url)  # refuses a bad address before any request
        self.model, self.timeout_s = model, timeout_s
        self._key = api_key
        self.strict_word_guard = strict_word_guard
        self._clock = clock
        self.last_warmup_error = ""

    def __repr__(self) -> str:  # a key must not leak through a debug print
        return f"OpenAIRefiner(model={self.model!r}, base_url={self.base_url!r})"

    def _chat(self, messages: list[dict], max_tokens: int, timeout_s: float) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": 0,
                "max_tokens": max_tokens, "stream": False}
        doc = _http("POST", self.base_url + "/chat/completions", self._key, timeout_s,
                    self._clock, body)
        return doc if isinstance(doc, dict) else {}

    @staticmethod
    def _content(doc: dict) -> tuple[str, str]:
        """(reply text, finish reason). Raises _Failure("bad_json") on an unexpected shape."""
        try:
            choice = doc["choices"][0]
            content = choice["message"].get("content")
            finish = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise _Failure("bad_json") from None
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise _Failure("bad_json")
        return content, finish if isinstance(finish, str) else ""

    def refine(self, text: str, mode: str) -> RefineResult:
        prompt = system_prompt(mode)  # raises on bad mode before any network call
        trimmed_text, input_loop_trimmed = prepare_input(text)

        def fallback(reason: str) -> RefineResult:
            return fallback_result(trimmed_text, reason, self.name, input_loop_trimmed)

        try:
            doc = self._chat([{"role": "system", "content": prompt},
                              {"role": "user", "content": trimmed_text}],
                             MAX_TOKENS, self.timeout_s)
            reply, finish = self._content(doc)
        except _Failure as e:
            return fallback(e.reason)
        except Exception:  # noqa: BLE001 - fallback is the contract
            return fallback("error")
        if finish == "length":
            return fallback("truncated")  # the model ran out of tokens mid-sentence
        return guard_reply(trimmed_text, reply, mode, self.name, input_loop_trimmed,
                           self.strict_word_guard)

    def warmup(self, timeout_s: float | None = None) -> float:
        """Best effort. A server on this Mac may load the model on first use (LM Studio does),
        so a one-token chat warms it; the text is "ok", never a dictation. A server elsewhere
        is only asked for its model list, so a hosted API is not billed for a warm-up."""
        t0 = self._clock()
        self.last_warmup_error = ""
        budget = self.timeout_s if timeout_s is None else timeout_s
        try:
            if is_loopback_host(_host_of(self.base_url)):
                self._chat([{"role": "user", "content": "ok"}], 1, budget)
            else:
                _http("GET", self.base_url + "/models", self._key, budget, self._clock)
        except _Failure as e:
            self.last_warmup_error = e.reason
        except Exception:  # noqa: BLE001 - warm-up is best effort
            self.last_warmup_error = "error"
        return self._clock() - t0


def _host_of(url: str) -> str:
    from urllib.parse import urlsplit

    return urlsplit(url).hostname or ""
