"""Which errors mean the CUDA context is poisoned, so the process must be replaced.

After a CUDA out-of-memory (or a lost device) CTranslate2 and faster-whisper keep raising in
the same process: the next decode fails too, or the context reports `invalid device ordinal`.
Serving on from there is worse than a restart, so a server process has to exit and let its supervisor start a
fresh one.

The match is deliberately conservative. A bare "out of memory" is host RAM, not the GPU, and
restarting fixes nothing, so it does not count. A message has to name CUDA (or cuBLAS, cuDNN)
itself, or be one of the exact device-lost strings. Anything else is an ordinary per-request
error and keeps today's HTTP 500 path.

Only the exception type and message are read. The returned signature is one of the fixed
strings below, never a slice of the message, so a log line built from it cannot carry text.
"""
from __future__ import annotations

import re

# Lower-case substrings, checked against str(exc).lower().
_SUBSTRINGS = (
    "cuda failed with error",          # CTranslate2's own wrapper, any CUDA error code
    "cuda out of memory",              # torch style
    "invalid device ordinal",
    "cudaerrorinvaliddevice",
    "cudaerrormemoryallocation",
    "cudaerrorillegaladdress",
    "cudaerrorlaunchfailure",
    "cudaerrorlaunchouttoresources",
    "cudaerrordevicesunavailable",
    "cudaerrorassert",
    "cublas_status_alloc_failed",
    "cublas_status_not_initialized",
    "cublas_status_execution_failed",
    "cublas_status_internal_error",
    "cudnn_status_alloc_failed",
    "cudnn_status_not_initialized",
    "cudnn_status_execution_failed",
    "cudnn_status_internal_error",
)
# Setup faults: the machine or driver is misconfigured, so a restart cannot help and looping on
# one would only hide it. Excluded even from the CTranslate2 "cuda failed with error" catch-all,
# consistent with not counting a missing libcublas. "invalid device function" (an architecture
# mismatch) is likewise not a lost device, which is why only "invalid device ordinal" matches.
_SETUP_FAULTS = (
    "cuda driver version is insufficient",
    "cudaerrorinsufficientdriver",
    "no cuda-capable device is detected",
    "cudaerrornodevice",
    "invalid device function",
    "cudaerrorinvaliddevicefunction",
)
# "CUDA error: <reason>" as torch words it.
_CUDA_ERROR_RE = re.compile(
    r"cuda error:\s*(out of memory|invalid device ordinal|device-side assert|an illegal memory access"
    r"|unspecified launch failure|misaligned address)")
_MAX_CHAIN = 16


def _signature_for(exc: BaseException) -> str | None:
    cls = type(exc)
    # torch.cuda.OutOfMemoryError before torch 2.5, torch.OutOfMemoryError from 2.5: match the
    # module root, not a substring, so a look-alike from another library does not count.
    if (cls.__module__ or "").split(".")[0] == "torch" and cls.__name__ == "OutOfMemoryError":
        return "torch out of memory (type)"
    message = str(exc).lower()
    if any(fault in message for fault in _SETUP_FAULTS):
        return None
    for sub in _SUBSTRINGS:
        if sub in message:
            return sub
    match = _CUDA_ERROR_RE.search(message)
    if match:
        return f"cuda error: {match.group(1)}"
    return None


def classify_gpu_error(exc: BaseException) -> str | None:
    """A fixed signature naming why `exc` (or anything in its cause or context chain) is a
    fatal GPU error, or None for an ordinary error."""
    seen: set[int] = set()
    current: BaseException | None = exc
    for _ in range(_MAX_CHAIN):
        if current is None or id(current) in seen:
            return None
        seen.add(id(current))
        sig = _signature_for(current)
        if sig:
            return sig
        current = current.__cause__ or current.__context__
    return None


def is_fatal_gpu_error(exc: BaseException) -> bool:
    return classify_gpu_error(exc) is not None
