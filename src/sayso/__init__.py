"""Sayso. The version has one source, `pyproject.toml`, read here from the installed metadata."""
import os
import sys
from importlib.metadata import PackageNotFoundError, version as _version

# onnxruntime (pulled in by faster-whisper for Silero VAD) has Microsoft's usage telemetry built
# in: it queues session events on disk and uploads them over HTTPS after a few seconds. The
# library reads this variable when it is first imported, so it is set here, before any Sayso
# module can import it, and on every install (pip and the app alike). It is set, not defaulted:
# Sayso makes no outbound connection in local mode, whatever the environment says.
# `onnxruntime.disable_telemetry_events()` alone does not stop the upload.
# Whether onnxruntime was already loaded when this ran: then the variable came too late for it.
# `sayso selftest` fails on it.
ORT_LOADED_FIRST = "onnxruntime" in sys.modules
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

try:
    __version__ = _version("syahi-sayso")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
