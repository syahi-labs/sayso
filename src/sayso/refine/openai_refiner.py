"""Clean-up through any server that speaks POST {base_url}/chat/completions (Ollama, LM Studio,
llama.cpp server, vLLM, a hosted API). Its answers go through the guards in guards.py; any failure
returns the raw text and the paste never blocks.

stdlib http.client only. The dictated text goes to refine.base_url and nowhere else: proxy
settings are ignored, redirects are not followed, and no failure reason ever carries a URL, a
header or an exception message, so a key cannot reach the history file or a log through this
module."""
from __future__ import annotations

import http.client
import json
import os
import ssl
import threading
import time
from typing import Callable
from urllib.parse import urlsplit

from ..connect import hang_up, whole_text, why_failed
from .base import REASON_STOPPED, RefineResult, system_prompt
from .endpoint import DEFAULT_KEY_ENV, host_of, is_loopback_host, validate_base_url
from .guards import fallback_result, guard_reply, prepare_input

MAX_TOKENS = 1024
MAX_BODY_BYTES = 1 << 20
READ_CHUNK = 16384
MODELS_TIMEOUT_S = 3.0
STOP_POLL_S = 0.05   # how often a request that has to give way looks whether to stop


def read_key(env_name: str = DEFAULT_KEY_ENV) -> str:
    """The key from the named environment variable, or "" when unset or when the name is empty.
    An empty name means "no key"; the default name applies only as the config default."""
    if not env_name:
        return ""
    return os.environ.get(env_name, "").strip()


class _Failure(Exception):
    """Carries only a short fixed reason, never a message from the network layer."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Call:
    """State shared by one request and its worker thread. Once `cancelled` is set under the
    lock the worker neither sends anything further nor publishes a result."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cancelled = False
        self.conn: http.client.HTTPConnection | None = None
        # The socket of `conn`, kept here because http.client lets go of it once it has read the
        # head of an answer after which the server closes, while the answer still comes in.
        self.line = None
        self.outcome: tuple[str, object] | None = None  # ("ok", parsed) or ("fail", reason)

    def kill(self) -> None:
        with self.lock:
            self.cancelled = True
            conn, line = self.conn, self.line
        if conn is None:
            return
        if line is not None:
            hang_up(line)  # wakes a recv blocked in the worker
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def _work(call: _Call, method: str, parts, headers: dict, data: bytes | None,
          timeout_s: float) -> None:
    """The request itself, on a worker thread. http.client is used directly so that no proxy
    setting (environment variable or macOS system proxy) is ever consulted and no redirect is
    ever followed: the text goes to the configured host and nowhere else."""
    conn = None
    try:
        cls = (http.client.HTTPSConnection if parts.scheme == "https"
               else http.client.HTTPConnection)
        conn = cls(parts.hostname, parts.port, timeout=timeout_s)
        with call.lock:
            if call.cancelled:
                return
            call.conn = conn
        conn.connect()
        # http.client would connect again by itself, and send the rest there, when `kill` has closed
        # the connection between two blocks of the request.
        conn.auto_open = 0
        with call.lock:
            call.line = conn.sock
            if call.cancelled:  # the deadline passed while connecting: send nothing
                conn.close()
                return
        path = parts.path or "/"
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            resp.close()
            conn.close()
            outcome: tuple[str, object] = ("fail", f"http_{resp.status}")
        else:
            chunks: list[bytes] = []
            size = 0
            while True:
                chunk = resp.read(READ_CHUNK)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_BODY_BYTES:
                    raise _Failure("too_large")
                chunks.append(chunk)
            conn.close()
            try:
                outcome = ("ok", json.loads(b"".join(chunks).decode("utf-8")))
            except (ValueError, UnicodeDecodeError):
                outcome = ("fail", "bad_json")
    except _Failure as e:
        outcome = ("fail", e.reason)
    except TimeoutError:
        outcome = ("fail", "timeout")
    except ssl.SSLCertVerificationError:
        outcome = ("fail", "certificate")
    except OSError:
        outcome = ("fail", "unreachable")
    except Exception:  # noqa: BLE001 - fallback is the contract
        outcome = ("fail", "error")
    with call.lock:
        if not call.cancelled:
            call.outcome = outcome
    if call.cancelled and conn is not None:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def _http(method: str, url: str, key: str, timeout_s: float, clock: Callable[[], float],
          body: dict | None = None, stop: Callable[[], bool] | None = None) -> object:
    """One request under a hard deadline covering connect, headers and body: a server that
    drips bytes cannot hold the paste past `timeout_s`, because the wait is a thread join and
    the socket is shut down when it runs out, or once `stop` says so. Returns the parsed JSON or
    raises _Failure."""
    parts = urlsplit(url)
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if key:
        headers["Authorization"] = f"Bearer {key}"
    call = _Call()
    worker = threading.Thread(target=_work, args=(call, method, parts, headers, data, timeout_s),
                              daemon=True, name="sayso-refine-http")
    worker.start()
    if stop is None:
        worker.join(max(timeout_s, 0.0))
    else:
        deadline = time.monotonic() + timeout_s
        while worker.is_alive() and time.monotonic() < deadline:
            worker.join(STOP_POLL_S)
            if stop():
                call.kill()
                raise _Failure(REASON_STOPPED)
    if worker.is_alive():
        call.kill()
        raise _Failure("timeout")
    with call.lock:
        outcome = call.outcome
    if outcome is None:
        raise _Failure("error")
    kind, value = outcome
    if kind == "fail":
        raise _Failure(str(value))
    return value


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

    def _chat(self, messages: list[dict], max_tokens: int, timeout_s: float,
              stop: Callable[[], bool] | None = None) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": 0,
                "max_tokens": max_tokens, "stream": False}
        doc = _http("POST", self.base_url + "/chat/completions", self._key, timeout_s,
                    self._clock, body, stop)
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
        return whole_text(content), finish if isinstance(finish, str) else ""

    # `refine` takes a `stop` (Transcribe Again, sayso.again): once it says so the request ends, and
    # what comes back is a fallback that nobody wants.
    takes_stop = True

    def refine(self, text: str, mode: str,
               stop: Callable[[], bool] | None = None) -> RefineResult:
        prompt = system_prompt(mode)  # raises on bad mode before any network call
        trimmed_text, input_loop_trimmed = prepare_input(text)

        def fallback(reason: str) -> RefineResult:
            return fallback_result(trimmed_text, reason, self.name, input_loop_trimmed)

        try:
            doc = self._chat([{"role": "system", "content": prompt},
                              {"role": "user", "content": trimmed_text}],
                             MAX_TOKENS, self.timeout_s, stop)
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
            if is_loopback_host(host_of(self.base_url)):
                self._chat([{"role": "user", "content": "ok"}], 1, budget)
            else:
                _http("GET", self.base_url + "/models", self._key, budget, self._clock)
        except _Failure as e:
            self.last_warmup_error = why_failed(e, e.reason)
        except Exception:  # noqa: BLE001 - warm-up is best effort
            self.last_warmup_error = "error"
        return self._clock() - t0

