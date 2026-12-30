# src/sayso/stt/remote.py
"""A remote speech server (the Syahi API or a compatible one), with the local model as the fallback.

The Mac keeps the hotkey, the microphone and the paste; one HTTPS call per dictation carries
the WAV up and the finished text back. The server address comes from
config and is empty by default: there is no built-in server, and this backend refuses to
start without one. urllib and a hand-built multipart body: the dependency list stays where it was.
The contract is POST /v1/audio/transcriptions,
response_format=verbose_json.
"""
from __future__ import annotations

import contextlib
import copy
import functools
import io
import json
import math
import secrets
import threading
import time
import urllib.error
import urllib.request
import wave
from typing import Callable

import numpy as np

from ..connect import is_unverified, open_url, whole_text, why_failed
from ..refine.endpoint import validate_remote_url
from .base import WHISPER_SR, DecodeAborted, Transcript, is_prompt_echo, to_16k
from .guards import latin_only_prompt

REMOTE_NAME = "remote"
FALLBACK_NAME = "whisper(fallback)"
UNREACHABLE = "remote_unreachable"
REMOTE_ERROR = "remote_error"
HEALTH_TIMEOUT_S = 3.0
DEFAULT_MODEL = "syahi-hinglish"
# The server's 503 for "busy past its timeout", the one error worth a second try: a request a
# moment later usually answers quickly, while the local fallback on the CPU is far slower.
# Its `Retry-After` is 1.
BUSY_ERROR_TYPE = "server_busy"
BUSY_RETRY_DEFAULT_S = 1.0
BUSY_RETRY_MAX_S = 2.0
# The server's two other 503s that mean "not now, but soon": `server_loading` (restarting, the
# model not loaded yet, or waiting for GPU memory) and `gpu_unavailable` (a fatal GPU error,
# the process is about to be restarted by its supervisor). Falling back on either at once would
# send a clip to the much slower local model, so the client first polls `/health` until the
# server says it is ready, then retries the request once. Only a server still not ready after
# the wait falls back to the local model.
#
# A reverse proxy in front of the server most likely answers 502 (or 504) with no JSON body
# while the port is closed during a restart, so an empty-body 502/504 on the first attempt is
# "not ready" too. Any other body on those statuses is some other failure and falls back.
GPU_RESTART_ERROR_TYPE = "gpu_unavailable"
LOADING_ERROR_TYPE = "server_loading"
PROXY_NOT_READY = "proxy_not_ready"      # our own name for an empty-body 502/504
PROXY_NOT_READY_STATUSES = frozenset({502, 504})
NOT_READY_KINDS = frozenset({LOADING_ERROR_TYPE, GPU_RESTART_ERROR_TYPE, PROXY_NOT_READY})
READY_POLL_INTERVAL_S = 1.0
# How long to wait for a restart: an ordinary restart is quick, a restart after a fatal GPU
# error is slower, so `gpu_unavailable` gets a longer wait; a longer outage falls back.
READY_WAIT_S = 30.0
GPU_RESTART_WAIT_S = 45.0
# After a wait that timed out, a new dictation within this long does not wait again: it makes one
# /health check and, if the server is still not ready, falls back at once. Repaying the wait
# on every dictation of a long outage would be worse than the local model.
RECENT_TIMEOUT_S = 60.0
# How often Transcribe Again looks whether a dictation has begun while it waits for the server.
STOP_POLL_S = 0.05


def error_type(err: urllib.error.HTTPError) -> str | None:
    """The JSON body's `error.type`, or None for an unreadable body, no body or a body of
    another shape. The 503s mean different things (busy, loading, GPU gone) and each has its own
    answer, so they are identified by this type, never by the status alone."""
    try:
        body = json.loads(err.read(4096).decode("utf-8"))
        kind = body["error"]["type"]
    except Exception:  # noqa: BLE001 - no body, a non-JSON body, another shape: unknown
        return None
    return kind if isinstance(kind, str) else None


def refusal_kind(err: urllib.error.HTTPError) -> str | None:
    """What the first refusal of a request says about the server: its 503 `error.type`
    (`server_busy`, `server_loading`, `gpu_unavailable`, or another), `PROXY_NOT_READY` for a
    502/504 with no usable body, and None for every other status or a 502/504 that carries a
    real error type. Reads the body once."""
    if err.code == 503:
        return error_type(err)
    if err.code in PROXY_NOT_READY_STATUSES:
        return error_type(err) or PROXY_NOT_READY
    return None


def _busy_wait_from_header(err: urllib.error.HTTPError) -> float:
    """The `Retry-After` header (seconds) of a `server_busy` reply: default 1, never over 2, so
    the retry adds a bounded delay whatever the header says."""
    try:
        wait = float(err.headers.get("Retry-After")) if err.headers is not None else math.nan
    except (TypeError, ValueError):
        wait = math.nan
    if not math.isfinite(wait):
        wait = BUSY_RETRY_DEFAULT_S
    return min(max(wait, 0.0), BUSY_RETRY_MAX_S)


def busy_retry_wait(err: urllib.error.HTTPError) -> float | None:
    """Seconds to wait before retrying `err`, or None when it is not a `server_busy` 503.

    Identified by the JSON body's error type, not by the status alone: `server_loading` and the
    poisoned-GPU `gpu_unavailable` are 503s too, with `Retry-After` of 30 and 60, and they get
    their own answer (wait for /health to say ready, see `RemoteTranscriber._wait_ready`), not
    this short sleep. A body that cannot be read or parsed is therefore "not busy"."""
    if err.code != 503 or error_type(err) != BUSY_ERROR_TYPE:
        return None
    return _busy_wait_from_header(err)


def encode_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    """float32 mono to 16-bit PCM WAV bytes, resampled to 16 kHz."""
    audio16 = to_16k(audio, sample_rate)
    pcm = (np.clip(audio16, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(WHISPER_SR)
        w.writeframes(pcm)
    return buf.getvalue()


def encode_multipart(fields: dict[str, str], file_field: str, filename: str, content: bytes,
                     content_type: str = "audio/wav") -> tuple[bytes, str]:
    """A multipart/form-data body and its Content-Type. Text fields first, the file last."""
    boundary = "syahi" + secrets.token_hex(12)
    out = io.BytesIO()
    for name, value in fields.items():
        out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n".encode())
        out.write(value.encode("utf-8"))
        out.write(b"\r\n")
    out.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; "
              f"filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n".encode())
    out.write(content)
    out.write(f"\r\n--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


class _Upload:
    """The body of a request that ends when `stop` says so: a dictation needs the server for its
    own. http.client reads it in small blocks."""

    def __init__(self, body: bytes, stop: Callable[[], bool]) -> None:
        self._body, self._size, self._stop = io.BytesIO(body), len(body), stop
        self._hang_up: Callable[[], None] | None = None

    def __len__(self) -> int:
        return self._size

    def read(self, size: int = -1) -> bytes:
        if self._stop():
            # http.client only closes the connection now. Over https something that the server sent
            # lies unread in it, macOS then resets the line instead of ending it, and a server on
            # this Mac that waits for the rest is often not told.
            self.end()
            raise DecodeAborted()
        return self._body.read(size)

    def connected(self, hang_up: Callable[[], None]) -> None:
        """The request has its connection, and `hang_up` ends it (`connect.open_url`)."""
        self._hang_up = hang_up

    def end(self) -> None:
        """Hang up, also while the server works on the answer or sends it. One that notices is then
        free for the dictation."""
        if self._hang_up is not None:
            self._hang_up()


def _until(stop: Callable[[], bool], call: Callable, *args,
           leave: Callable[[], None] = lambda: None):
    """`call(*args)`, left behind with `DecodeAborted` as soon as `stop` says so; `leave` hangs up
    then. It runs on a thread of its own, because a server can take a minute to answer."""
    done: list[tuple[bool, object]] = []

    def run() -> None:
        try:
            done.append((True, call(*args)))
        except BaseException as exc:  # noqa: BLE001 - raised below, for the one who waits
            done.append((False, exc))

    if stop():
        leave()
        raise DecodeAborted()
    worker = threading.Thread(target=run, name="sayso-again-request", daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(STOP_POLL_S)
        if stop():
            leave()
            raise DecodeAborted()
    [(ok, value)] = done
    if ok:
        return value
    # Without the trace of its thread, which can hold the connection of an answer that never ended.
    raise value.with_traceback(None)


def _default_post(url: str, body: bytes | _Upload, content_type: str, timeout_s: float) -> dict:
    # The length is said here because urllib knows it only of plain bytes.
    req = urllib.request.Request(url, data=body, headers={"Content-Type": content_type,
                                                          "Content-Length": str(len(body))})
    with open_url(req, timeout_s, body.connected if isinstance(body, _Upload) else None) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _default_get(url: str, timeout_s: float) -> dict:
    try:
        with open_url(url, timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # /health answers 503 while the server is not ready (still loading, or waiting for
        # GPU memory), with the same JSON body a 200 would carry (ok true, ready false).
        # Treating that as an ordinary error would make a box that is merely warming up look
        # identical to a dead one (M6).
        with contextlib.closing(e):   # at once, as after any other answer
            if e.code == 503:
                try:
                    return json.loads(e.read().decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    pass
            raise


class RemoteTranscriber:
    name = REMOTE_NAME

    def __init__(self, url: str, timeout_s: float, initial_prompt: str, beam_size: int,
                 fallback=None, post: Callable | None = None, get: Callable | None = None,
                 model: str = DEFAULT_MODEL, mode: str = "clean", refine: bool = True,
                 timeout_per_audio_s: float = 0.25, timeout_max_s: float = 60.0,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 ready_wait_s: float = READY_WAIT_S,
                 gpu_restart_wait_s: float = GPU_RESTART_WAIT_S,
                 ready_poll_interval_s: float = READY_POLL_INTERVAL_S,
                 on_wait: Callable[[float], None] | None = None) -> None:
        if not url or not url.strip():
            raise ValueError(
                "stt.backend = \"remote\" needs stt.remote_url, and it is empty. Sayso has no "
                "built-in server address. Set stt.remote_url in config.toml, or use "
                "stt.backend = \"whisper\" to dictate on this Mac.")
        self.url = validate_remote_url(url)   # nothing is built that could send a recording there
        self.timeout_s = timeout_s
        # See SttCfg.remote_timeout_per_audio_s / remote_timeout_max_s: the flat timeout
        # above fits a short clip but not a long one, so the effective per-request timeout
        # scales with the clip's length and is capped so a very long clip still fails fast.
        self.timeout_per_audio_s = timeout_per_audio_s
        self.timeout_max_s = timeout_max_s
        self.initial_prompt = initial_prompt
        self.beam_size = beam_size  # kept for the local fallback's sake; the server has its own
        self.model = model
        # The Mac's own [refine] settings, carried to the server as extra form fields so
        # `--set refine.mode=...` and `refine.backend = "none"` govern a server-finalized
        # dictation too, not only the local fallback (I3).
        self.mode = mode
        self.refine = refine
        if fallback is not None and getattr(fallback, "logprob_calibrated", True) is False:
            # The low-confidence gate (`stt.fallback_min_avg_logprob`) compares this fallback's
            # avg_logprob with a floor measured on faster-whisper. A backend whose score is a
            # different quantity would be gated by the wrong number, silently.
            raise ValueError(
                f"{type(fallback).__name__} cannot be the remote fallback: its avg_logprob is not "
                f"the quantity stt.fallback_min_avg_logprob was calibrated on. Recalibrate the "
                f"floor and set logprob_calibrated = True first.")
        self.fallback = fallback
        self.last_reason = ""
        # True when the last transcribe() retried once after a `server_busy` 503, whether the
        # retry then succeeded or the dictation fell back anyway. The session records it.
        self.last_busy_retry = False
        # True when the last transcribe() polled /health after a loading, restarting or
        # proxy-not-ready refusal, whether the server then came back (the request was retried)
        # or not (the dictation fell back). A flag, never text; the session records it.
        self.last_ready_wait = False
        # Called with the wait's budget in seconds once a full wait has really started: the first
        # /health poll said not ready (not for the single check made during a long outage), so the terminal can say one neutral line. The caller
        # sets it; an exception in it never reaches the dictation.
        self.on_wait = on_wait
        # When the last wait timed out (self._clock), or None; see RECENT_TIMEOUT_S.
        self._last_wait_timeout: float | None = None
        self.last_warmup_error = ""
        self._sleep = sleep
        self._clock = clock
        self.ready_wait_s = ready_wait_s
        self.gpu_restart_wait_s = gpu_restart_wait_s
        self.ready_poll_interval_s = ready_poll_interval_s
        self._post = post or _default_post
        self._get = get or _default_get
        self._refusal_kind = refusal_kind   # a second reading can leave it (`stoppable`)

    def stoppable(self, stop: Callable[[], bool]) -> RemoteTranscriber:
        """This transcriber for a reading that gives way to a dictation (Transcribe Again,
        `sayso.again`): the same requests to the same server, ended with `DecodeAborted` once `stop`
        says so. No local model stands in when the server does not answer: it cannot be stopped,
        and the dictation it would keep waiting is the one that needs it."""
        reader = copy.copy(self)
        reader.fallback = reader.on_wait = None
        upload = None

        def post(url: str, body: bytes, content_type: str, timeout_s: float) -> dict:
            nonlocal upload
            upload = _Upload(body, stop)
            return _until(stop, self._post, url, upload, content_type, timeout_s, leave=upload.end)

        def kind(refusal: urllib.error.HTTPError) -> str | None:
            # It reads the reason that the server gives, and a server can stall in that as well.
            return _until(stop, refusal_kind, refusal, leave=upload.end)

        reader._post, reader._refusal_kind = post, kind
        reader._get, reader._sleep = (functools.partial(_until, stop, call)
                                      for call in (self._get, self._sleep))
        return reader

    # The session passes `mode=` to a transcriber that sets this, so a per-app style reaches the
    # server; every other transcriber is called without it.
    supports_mode = True

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str,
                   mode: str | None = None) -> Transcript:
        self.last_reason = ""
        self.last_busy_retry = False
        self.last_ready_wait = False
        prompt = latin_only_prompt(self.initial_prompt) if language == "en" else self.initial_prompt
        fields = {"model": self.model, "language": language, "response_format": "verbose_json",
                  "prompt": prompt, "mode": mode or self.mode,
                  "refine": "true" if self.refine else "false"}
        body, content_type = encode_multipart(fields, "file", "dictation.wav",
                                              encode_wav(audio, sample_rate))
        audio_seconds = len(audio) / max(sample_rate, 1)
        # The flat base is a floor, not just a starting point: a misconfigured timeout_max_s
        # below timeout_s must not make a short clip's timeout shorter than the base.
        timeout_s = max(self.timeout_s,
                        min(self.timeout_s + self.timeout_per_audio_s * audio_seconds,
                            self.timeout_max_s))
        url = f"{self.url}/v1/audio/transcriptions"
        data = None
        for attempt in (0, 1):
            try:
                data = self._post(url, body, content_type, timeout_s)
                self._last_wait_timeout = None   # it answered: any earlier outage is over
                break
            except urllib.error.HTTPError as e:
                # The service answered and said no: 503 because the GPU was busy, 413 because
                # the clip was too long, 500 because the decode broke. Named apart from a dead
                # box because the fix is different, and because a 503 is the one worth noticing
                # if it ever becomes common. Two cases are retried, once, and only on the first
                # attempt: a `server_busy` 503 (its lock was held past busy_timeout_s, a brief
                # and rare clash) after its own Retry-After capped at BUSY_RETRY_MAX_S, and a
                # server that is restarting (`server_loading`, `gpu_unavailable`, or the proxy's
                # empty-body 502/504) after /health says ready, waited for up to
                # ready_wait_s / gpu_restart_wait_s in total (`_wait_ready`). Each attempt keeps
                # the same per-request timeout, so the worst case before the fallback is two
                # attempts plus that wait.
                kind = self._refusal_kind(e) if attempt == 0 else None
                with contextlib.suppress(Exception):
                    e.close()   # nobody reads on: one that takes one request at a time is free then
                if kind == BUSY_ERROR_TYPE and e.code == 503:
                    self.last_busy_retry = True
                    self._sleep(_busy_wait_from_header(e))
                elif kind in NOT_READY_KINDS:
                    self.last_ready_wait = True
                    budget = (self.gpu_restart_wait_s if kind == GPU_RESTART_ERROR_TYPE
                              else self.ready_wait_s)
                    if not self._wait_ready(budget):
                        return self._fall_back(audio, sample_rate, language,
                                               f"{REMOTE_ERROR}:{e.code}", e)
                else:
                    return self._fall_back(audio, sample_rate, language,
                                           f"{REMOTE_ERROR}:{e.code}", e)
            except Exception as e:  # noqa: BLE001 - the box or the network; the sentence must still land
                name = "certificate" if is_unverified(e) else type(e).__name__
                return self._fall_back(audio, sample_rate, language, f"{UNREACHABLE}:{name}", e)

        extra = data.get("syahi") or {}
        raw = whole_text(extra.get("raw") if extra.get("raw") is not None else data.get("text"))
        # Only a reply that actually ran the refiner (the refined model, and refine was asked
        # for) is treated as finished text; otherwise `final_text` stays None so `Session.
        # process_audio` runs its own local finalize, exactly as it would offline (I3).
        reply_model = str(data.get("model") or "")
        refined = reply_model == DEFAULT_MODEL and self.refine
        final = whole_text(data.get("text")) if refined else None
        if is_prompt_echo(prompt, raw):
            self.last_reason = "prompt_echo"
            raw = ""
            if final is not None:
                final = ""
        elif not raw.strip() and extra.get("reason"):
            self.last_reason = whole_text(extra["reason"])
        duration = data.get("duration")
        return Transcript(
            text=raw,
            language=whole_text(data.get("language")) or language,
            duration_s=float(duration) if duration is not None else len(audio) / max(sample_rate, 1),
            backend=self.name,
            final_text=final,
            used_fallback=bool(extra.get("used_fallback", False)),
            refine_reason=whole_text(extra.get("reason")),
            refine_skipped=whole_text(extra.get("skipped")),
            refine_ms=int(extra.get("refine_ms") or 0),
            refine_backend=whole_text(extra.get("refine_backend")),
            loop_trimmed=bool(extra.get("loop_trimmed", False)),
            collapsed_implausible_rate=bool(extra.get("collapsed_implausible_rate", False)),
            names_corrected=int(extra.get("names_corrected") or 0),
        )

    def _announce_wait(self, budget_s: float) -> None:
        if self.on_wait is None:
            return
        try:
            self.on_wait(budget_s)
        except Exception:  # noqa: BLE001 - a broken terminal line must not cost the dictation
            pass

    def _health_ready(self, timeout_s: float) -> bool:
        """One GET /health: True only for an answer that says `ready`. A refused connection, a
        timeout or a body without `ready: true` is "not ready", never an exception."""
        try:
            health = self._get(f"{self.url}/health", timeout_s)
            return health.get("ready") is True
        except Exception:  # noqa: BLE001 - not ready yet or not reachable yet
            return False

    def _wait_ready(self, budget_s: float) -> bool:
        """Poll /health until the server says `ready`, for at most `budget_s` in total.

        True when it is ready (the caller retries the request once), False when the budget ran
        out first. A failed poll (a refused connection while the server restarts, a
        timeout) is not an answer: it is polled again until the budget is spent, because a
        restart is exactly when the port is closed for a few seconds. Each poll's own timeout is
        capped by what is left, so the total wait never passes the budget; the sleep between
        polls is capped the same way. `last_reason` is not touched: the fallback names it.

        When the last wait timed out less than RECENT_TIMEOUT_S ago the outage is not over: one
        /health check, no sleeping, no on_wait line, and a fallback at once if it is not ready."""
        start = self._clock()
        if (self._last_wait_timeout is not None
                and start - self._last_wait_timeout < RECENT_TIMEOUT_S):
            ready = self._health_ready(min(HEALTH_TIMEOUT_S, self.timeout_s))
            if ready:
                self._last_wait_timeout = None
            return ready
        deadline = start + budget_s
        announced = False
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            if self._health_ready(min(HEALTH_TIMEOUT_S, self.timeout_s, remaining)):
                self._last_wait_timeout = None
                return True
            if not announced:
                # Only once the first poll has said not ready: a server that is already back
                # costs one request and prints nothing.
                announced = True
                self._announce_wait(budget_s)
            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            self._sleep(min(self.ready_poll_interval_s, remaining))
        self._last_wait_timeout = self._clock()
        return False

    def _fall_back(self, audio: np.ndarray, sample_rate: int, language: str,
                   reason: str, exc: Exception) -> Transcript:
        """Run the local model instead, or re-raise when there is nothing to fall back to."""
        if self.fallback is None:
            raise exc
        transcript = self.fallback.transcribe(audio, sample_rate, language)
        # Why the local model ran at all always goes on the record. The fallback's own
        # reason (prompt_echo) is appended rather than replaced: on an empty result the
        # session prints that reason, and "prompt_echo" alone would hide the outage.
        local_reason = getattr(self.fallback, "last_reason", "")
        self.last_reason = f"{reason},{local_reason}" if local_reason else reason
        return Transcript(text=transcript.text, language=transcript.language,
                          duration_s=transcript.duration_s, backend=FALLBACK_NAME,
                          avg_logprob=transcript.avg_logprob,
                          no_speech_prob=transcript.no_speech_prob)

    def warmup(self) -> float:
        """GET /health, and never raise: an unreachable box is a warning, not a dead start.

        Mirrors OpenAIRefiner.warmup: the error is recorded on `last_warmup_error` so
        `run` can print one line about it, and the fallback (if any) is warmed instead
        so the first dictation is not the one that pays for the model load.

        A box that answers but says `ready: false` is loading, not down: it is a warning too,
        but not one that should cost 1.5 GB of local model load for a wait that is over in
        seconds (M6).
        """
        self.last_warmup_error = ""
        t0 = time.perf_counter()
        try:
            health = self._get(f"{self.url}/health", min(HEALTH_TIMEOUT_S, self.timeout_s))
        except Exception as e:  # noqa: BLE001 - reported, not raised
            self.last_warmup_error = why_failed(e, type(e).__name__)
            if self.fallback is not None:
                try:
                    self.fallback.warmup()
                except Exception:  # noqa: BLE001 - the local model's own failure surfaces on
                    # the first dictation; it must not turn a warning into a dead start either.
                    pass
            return time.perf_counter() - t0
        if not health.get("ready", True):
            self.last_reason = "loading"
        return time.perf_counter() - t0

    def health(self, timeout_s: float = HEALTH_TIMEOUT_S) -> dict:
        """Raw /health payload. Used by `doctor`; raises so the check can name the failure."""
        return self._get(f"{self.url}/health", timeout_s)
