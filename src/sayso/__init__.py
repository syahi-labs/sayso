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

# huggingface_hub fetches faster-whisper's model the first time it is needed, and a tokenizer at
# each load when the model has no tokenizer.json (a folder in `stt.whisper_weights`, or a repository
# in `stt.whisper_model`, without one). Two of its defaults are switched off here. Its telemetry: it
# fetches a list of AI coding tools from huggingface.co and names the one Sayso was started from in
# the User-Agent of its requests. Its implicit token: a Hugging Face token saved on this Mac
# (`hf auth login`) goes along with every request that does not say otherwise, and the tokenizer
# fetch cannot say otherwise (faster-whisper gives it no token argument). Sayso's own model
# downloads pass token=False as well, so they send no token even when the second variable is set to
# 0. huggingface_hub reads both when it is first imported, which no Sayso module does before these
# lines. Defaulted, not forced: a value the person has set themselves is left alone.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

try:
    __version__ = _version("syahi-sayso")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
