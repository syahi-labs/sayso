"""Environment checks with a fix line for each failure. Non-fatal checks have an empty fix."""
from __future__ import annotations

import ctypes
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass

import numpy as np

from . import access, globe
from .config import Config
from .connect import REDIRECTS, UNVERIFIED, hostname_of, is_this_mac, why_failed
from .history import describe_retention
from .keylayout import resolve_paste_keycode
from .refine.endpoint import is_cloud_model, is_loopback_host, shown_address
from .stt.models import bundled_model_path, get_model, model_present, models_dir
from .stt.whisper_local import whisper_cache_present as _whisper_cached, weights_dir, weights_label
from .stt.whisper_local import hub_cache_dir, hub_cache_writable, whisper_repo, whisper_size

INPUT_MONITORING_FIX = ("System Settings > Privacy & Security > Input Monitoring: add your terminal app, "
                        "then restart it.")
MIC_FIX = "System Settings > Privacy & Security > Microphone: allow your terminal app."
SECURE_INPUT_FIX = "Turn off Secure Keyboard Entry in Terminal/iTerm, close password prompts"
GLOBE_KEY_FIX = 'System Settings > Keyboard > "Press Globe key to" > Do Nothing'
DICTATION_FIX = ('System Settings > Keyboard > Dictation: choose a shortcut other than "Press Globe '
                 'key twice", or turn Dictation off')
# com.apple.HIToolbox AppleFnUsageType: what macOS does on its own when Fn (Globe) is pressed.
# One table for doctor, Check Setup and the setup guide (see globe.py).
GLOBE_KEY_ACTIONS = globe.ACTIONS
CHOSEN_APPS_ONLY = "trusted for chosen apps only"   # not enough: see access.py
WHISPERCPP_INSTALL_FIX = "uv sync --extra whispercpp --extra smart (Python 3.11 or 3.12)"
# The packaged app carries pywhispercpp, so a failure to import it is a damaged install, and there
# is nothing to `uv sync` in it.
WHISPERCPP_FROZEN_FIX = ("the Sayso app could not load its bundled whisper.cpp: install Sayso again "
                         "from the latest Sayso.dmg, or set stt.backend = whisper to use "
                         "faster-whisper")


def whispercpp_install_fix() -> str:
    return WHISPERCPP_FROZEN_FIX if getattr(sys, "frozen", False) else WHISPERCPP_INSTALL_FIX
REMOTE_STT_FIX = ("check that the server is running and reachable "
                  "(or wait: /health says ready=false while it is loading or waiting for GPU memory)")
REMOTE_STT_REDIRECTS_FIX = ("let the server answer at /health itself, or put its new address into "
                            "stt.remote_url")
CERTIFICATE_FIX = ("the server needs a valid certificate for this address from a public authority; "
                   "in the terminal, SSL_CERT_FILE can name a list with your own authority in it "
                   "(it replaces the usual list, so keep the others)")
REMOTE_STT_TIMEOUT_S = 3.0
MIC_RMS_FLOOR = 1e-4
# The probe's own join: the stall allowance below (open plus first block, counted from before
# the open), plus up to 2 s for the 0.5 s capture, plus a margin. Longer than both together, so a
# dead mic always comes back as a named MicStalled rather than as the blunter "capture did not
# complete" timeout.
MIC_PROBE_TIMEOUT_S = 7.0
# The probe opens a fresh stream, like a press, so it gets the same allowance as a press for a
# waking Bluetooth headset.
MIC_PROBE_STALL_S = 3.0
# How long the probe may still take after Ctrl+C: enough for a healthy microphone to be closed.
CTRL_C_WAIT_S = 1.0
KIOHID_REQUEST_TYPE_LISTEN_EVENT = 1
KIOHID_ACCESS_TYPE_GRANTED = 0


class _MicProbeTimeout:
    """Sentinel: the real mic capture thread did not finish inside MIC_PROBE_TIMEOUT_S."""

    def __repr__(self) -> str:
        return "MIC_PROBE_TIMEOUT"


MIC_PROBE_TIMEOUT = _MicProbeTimeout()


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""


def _free_ram_gb() -> float:
    import psutil

    return psutil.virtual_memory().available / 1e9


def _openai_models(base_url: str, key_env: str) -> list[str]:
    """The model ids the OpenAI-compatible server lists. GET only: no dictation text is sent."""
    from .refine.openai_refiner import list_models, read_key

    return list_models(base_url, read_key(key_env))


def _remote_health(url: str, timeout_s: float) -> dict:
    from .stt.remote import RemoteTranscriber

    return RemoteTranscriber(url, timeout_s, "", 1).health(timeout_s)


def _whispercpp_model_present(name: str, override: str) -> bool:
    return bundled_model_path(name) is not None or model_present(name, models_dir(override))


def _backend_choice(cfg: Config) -> tuple[str, str]:
    from .factories import resolve_backend

    return resolve_backend(cfg)


def _whispercpp_runtime() -> dict:
    """What can be known about whisper.cpp without loading a model or starting the GPU: is
    pywhispercpp installed, and does its wheel carry the ggml Metal library. Nothing is imported
    or initialised (starting Metal compiles kernels, several seconds), so this reads the
    package's file list only."""
    from importlib import metadata, util

    try:
        if util.find_spec("pywhispercpp") is None:
            return {"installed": False, "error": "missing"}
        files = metadata.files("pywhispercpp") or []
    except Exception as e:  # noqa: BLE001 - a broken install is a finding, not a crash
        return {"installed": False, "error": type(e).__name__}
    from .stt.whispercpp import metal_library_present, pywhispercpp_version

    return {"installed": True, "version": pywhispercpp_version(),
            "metal_built": (any("ggml-metal" in f.name for f in files)
                            or bool(metal_library_present()))}


def _whispercpp_last_load(override: str) -> dict | None:
    from .stt.whispercpp import read_load_status

    return read_load_status(models_dir(override))


def _input_devices() -> list[str]:
    import sounddevice as sd

    return [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0]


def sound_library() -> Check:
    """Which PortAudio this is. The app has its own, with a cure (packaging/portaudio), and that one
    says so. Not in `run_checks`, because Check Setup in the app would show the line too."""
    try:
        import sounddevice as sd

        return Check("sound_library", True, sd.get_portaudio_version()[1])
    except Exception as e:  # noqa: BLE001
        return Check("sound_library", False, f"could not be loaded: {type(e).__name__}: {e}")


def _mic_rms(sample_rate: int = 16000):
    """Capture 0.5 s through the real Recorder and return its RMS.

    The capture (open the stream, record, close it) runs on a daemon thread with a bounded
    wait. Opening a real audio stream can block forever inside PortAudio/CoreAudio while a
    microphone TCC decision is undetermined -- exactly the moment this check exists to catch
    -- so the whole probe must not be allowed to hang the rest of `doctor`. If the thread has
    not finished within MIC_PROBE_TIMEOUT_S this returns MIC_PROBE_TIMEOUT instead of blocking;
    the daemon thread is left to die with the process rather than trying to force PortAudio to
    unblock. Re-raises any exception the capture itself hit, MicStalled included.

    The microphone is opened by `start()` and let go by `stop()`, as for a dictation; the
    `close()` in the finally covers a capture that raised in between, and waits until the stream is
    closed, because `sayso doctor` is over soon after this.
    """
    from .recorder import (LAST_SOUND_WAIT_S, MIC_STALL_HINT, MicOpenTimeout, MicStalled, MicStuck,
                           Recorder, drop_exit_handler)

    result: dict = {}
    # Not `Thread.is_alive()`: after a Ctrl+C in `join()`, Python 3.11 and 3.12 take a thread that
    # is still running for one that has ended.
    over = threading.Event()

    def _capture() -> None:
        rec = Recorder(sample_rate, max_seconds=0.5, open_timeout=MIC_PROBE_STALL_S)
        try:
            # One allowance for the open and the first block together, counted from before the
            # open, so a slow open cannot push the probe past its own join.
            stall_deadline = time.monotonic() + MIC_PROBE_STALL_S
            try:
                rec.start()
            except MicStuck:
                raise
            except MicOpenTimeout:
                raise MicStalled(MIC_STALL_HINT.format(seconds=MIC_PROBE_STALL_S)) from None
            # As for a press, a first sound that came in time may still be on its way.
            if not rec.wait_ready(max(0.0, stall_deadline - time.monotonic()) + LAST_SOUND_WAIT_S):
                raise MicStalled(MIC_STALL_HINT.format(seconds=MIC_PROBE_STALL_S))
            deadline = time.monotonic() + 2.0
            while rec.is_recording and time.monotonic() < deadline:
                time.sleep(0.05)
            audio = rec.stop()
            result["rms"] = 0.0 if len(audio) == 0 else float(
                np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        except Exception as e:  # noqa: BLE001 - handed back to the caller's thread below
            result["error"] = e
        finally:
            rec.close()

    def _probe() -> None:
        try:
            _capture()
        finally:
            over.set()

    try:
        threading.Thread(target=_probe, daemon=True).start()
        over.wait(MIC_PROBE_TIMEOUT_S)
    except KeyboardInterrupt:   # `sayso doctor` ends now
        over.wait(CTRL_C_WAIT_S)
        raise
    finally:
        if not over.is_set():   # the thread may be inside PortAudio
            drop_exit_handler()
    if not over.is_set():
        return MIC_PROBE_TIMEOUT
    if "error" in result:
        raise result["error"]
    return result["rms"]


def _input_monitoring() -> bool:
    lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/IOKit.framework/IOKit")
    lib.IOHIDCheckAccess.argtypes = [ctypes.c_uint]
    lib.IOHIDCheckAccess.restype = ctypes.c_uint
    return lib.IOHIDCheckAccess(KIOHID_REQUEST_TYPE_LISTEN_EVENT) == KIOHID_ACCESS_TYPE_GRANTED


def _globe_key_usage() -> int | None:
    """AppleFnUsageType, or None when it was never set (macOS then uses its own default, which
    is not Do Nothing). Raises when it cannot be read: the same reader as the setup guide."""
    return globe.read_usage()


def _dictation_enabled() -> bool:
    """Whether macOS Dictation is on. Raises when it cannot be read: the setup guide's reader."""
    return globe.read_dictation_enabled()


def _secure_input_pid() -> int | None:
    out = subprocess.run(["ioreg", "-l", "-w", "0"], capture_output=True, text=True, check=False).stdout
    m = re.search(r'"kCGSSessionSecureInputPID"\s*=\s*(\d+)', out)
    return int(m.group(1)) if m else None


def _smart_model_path(models_directory: str):
    from .refine.smart_model import usable_path

    return usable_path(models_dir(models_directory))


def _smart_runtime() -> dict:
    """llama-cpp-python's import state and whether it has Metal offload. Loads no model."""
    from .refine import smart

    problem = smart.runtime_problem()
    return {"installed": not problem, "error": problem, "version": smart.llama_version(),
            "metal": smart.metal_available()}


DEFAULT_PROBES = {
    "smart_model": _smart_model_path,
    "smart_runtime": _smart_runtime,
    "free_ram_gb": _free_ram_gb,
    "openai_models": _openai_models,
    "whisper_cached": _whisper_cached,
    "hub_cache_writable": hub_cache_writable,
    "backend_choice": _backend_choice,
    "whispercpp_model": _whispercpp_model_present,
    "whispercpp_runtime": _whispercpp_runtime,
    "whispercpp_last_load": _whispercpp_last_load,
    "remote_health": _remote_health,
    "input_devices": _input_devices,
    "mic_rms": _mic_rms,
    "accessibility_trusted": lambda: access.status() != access.MISSING,
    "accessibility_limited": access.limited,
    "paste_keycode": resolve_paste_keycode,
    "input_monitoring": _input_monitoring,
    "secure_input_pid": _secure_input_pid,
    "globe_key_usage": _globe_key_usage,
    "dictation_enabled": _dictation_enabled,
}


# Stands in place of an address in `remote_hosts` when a server on this Mac runs a cloud model.
THE_CLOUD = "the cloud that runs "


def remote_hosts(cfg: Config) -> list[str]:
    """Every machine other than this one that dictation can be sent to, as far as Sayso can know:
    with a cloud model, a clean-up server on this Mac passes the text on."""
    hosts: list[str] = []
    seen: set[str] = set()
    if cfg.stt.backend == "remote":
        h = hostname_of(cfg.stt.remote_url)
        if h and not is_this_mac(h):
            h = _shown_host(cfg.stt.remote_url, h)
            if h not in seen:
                hosts.append(h)
                seen.add(h)
    from .factories import refine_backend

    backend = refine_backend(cfg)   # clean-up off sends the text to no clean-up server
    if backend == "openai":
        # The same test the address validator applies, so the privacy line and the refusal of
        # plain http agree on what "this Mac" means (0.0.0.0 and a .localhost name are not it).
        h = hostname_of(cfg.refine.base_url)
        if h and not is_loopback_host(h):
            h = _shown_host(cfg.refine.base_url, h)
            if h not in seen:
                hosts.append(h)
                seen.add(h)
        elif h and is_cloud_model(cfg.refine.model):
            hosts.append(THE_CLOUD + cfg.refine.model.strip())
    return hosts


def uses_a_server(cfg: Config) -> bool:
    """True when dictation goes to a server, also to one on this Mac. What that one does with it,
    Sayso cannot see, so nothing may say that it stays on this Mac."""
    from .factories import refine_backend

    return cfg.stt.backend == "remote" or refine_backend(cfg) == "openai"


def _shown_host(url: str, host: str) -> str:
    """`host`, as read from `url`, unless it could be part of a user name or a password."""
    shown = shown_address(url)
    return host if shown == url else shown.lower()


def privacy_detail(cfg: Config) -> str:
    """The exact string for the privacy check's detail."""
    hosts = remote_hosts(cfg)
    if hosts:
        label = "remote hosts" if len(hosts) > 1 else "remote host"
        where = ", ".join(hosts)
    else:
        label = "remote host"
        where = ("none: Sayso sends only to a server on this Mac" if uses_a_server(cfg)
                 else "none: local only")
    recordings, history = describe_retention(
        cfg.history.enabled,
        cfg.history.keep_audio_days,
        cfg.history.recordings_days,
        cfg.history.history_days,
    )
    return f"{label}: {where}; recordings: {recordings}; history: {history}"



def _stt_backend_detail(cfg: Config, backend: str | None = None) -> str:
    backend = backend or cfg.stt.backend
    if backend == "whispercpp":
        return f"whispercpp ({cfg.stt.whispercpp_model})"
    if backend == "remote":
        return "remote"
    return f"whisper ({cfg.stt.whisper_model}, {cfg.stt.compute_type} on {cfg.stt.device})"


def _whispercpp_checks(cfg: Config, p: dict) -> list[Check]:
    """The whisper.cpp backend: the pywhispercpp install, the model file, and Metal."""
    out: list[Check] = []
    name = cfg.stt.whispercpp_model
    runtime = p["whispercpp_runtime"]()
    installed = bool(runtime.get("installed"))
    out.append(Check("whispercpp_install", installed,
                     f"pywhispercpp {runtime.get('version') or ''}".strip() if installed
                     else f"pywhispercpp not importable ({runtime.get('error', 'missing')})",
                     "" if installed else whispercpp_install_fix()))
    present = bool(p["whispercpp_model"](name, cfg.stt.whispercpp_models_dir))
    size_mb = get_model(name).size // 1_000_000
    host = urllib.parse.urlsplit(get_model(name).url).hostname
    where = ("bundled in the app" if bundled_model_path(name) is not None
             else f"in {models_dir(cfg.stt.whispercpp_models_dir)}")
    out.append(Check("whispercpp_model", present,
                     f"{name} ({size_mb} MB) {where}"
                     if present else f"{name} not downloaded yet",
                     "" if present else f"first run downloads it (about {size_mb} MB from "
                                        f"{host}, checked against a SHA256)"))
    out.append(_metal_check(cfg, runtime, p["whispercpp_last_load"](cfg.stt.whispercpp_models_dir)))
    return out


def _smart_checks(cfg: Config, p: dict) -> list[Check]:
    """Polished (refine.backend = "smart"): the model file and the llama.cpp library."""
    from .refine import smart_model

    out: list[Check] = []
    path = p["smart_model"](cfg.stt.whispercpp_models_dir)
    mb = smart_model.SIZE // 1_000_000
    where = ("bundled in the app" if smart_model.bundled_model_path() is not None
             else f"in {models_dir(cfg.stt.whispercpp_models_dir)}")
    out.append(Check("polished_model", path is not None,
                     f"{smart_model.FILENAME} ({mb} MB) {where}" if path is not None
                     else "the Polished clean-up model is not downloaded yet",
                     "" if path is not None else "choose Polished in the Sayso menu to download it "
                                                 "(Light is used until then)"))
    runtime = p["smart_runtime"]()
    ok = bool(runtime.get("installed"))
    out.append(Check("polished_runtime", ok,
                     f"llama-cpp-python {runtime.get('version') or ''}, Metal "
                     f"{'present' if runtime.get('metal') else 'MISSING (CPU only)'}".strip() if ok
                     else f"llama-cpp-python not importable ({runtime.get('error', 'missing')})",
                     "" if ok else ("the Sayso app could not load its bundled llama.cpp: install "
                                    "Sayso again" if getattr(sys, "frozen", False)
                                    else "uv sync --extra whispercpp --extra smart")))
    return out


def _metal_check(cfg: Config, runtime: dict, last: dict | None) -> Check:
    """Whether Metal is in use. Without loading a model the best evidence is the last real load,
    so that is what is reported, next to whether this build has Metal at all. A warning, never
    fatal: dictation works on the CPU, only slowly."""
    if not cfg.stt.whispercpp_gpu:
        return Check("whispercpp_metal", False, "off: stt.whispercpp_gpu is false, so whisper.cpp "
                     "runs on the CPU", "")
    built = runtime.get("metal_built")
    build = {True: "Metal is in this build", False: "this build has no Metal backend",
             None: "Metal in this build: unknown"}[built if runtime.get("installed") else None]
    if last is None:
        return Check("whispercpp_metal", False, f"{build}; not loaded yet, so use is unconfirmed "
                     "(`sayso run` warns at warm-up if it is not)", "")
    gpu = last.get("gpu")
    if gpu is True:
        return Check("whispercpp_metal", True, f"in use at the last load; {build}", "")
    state = "NOT in use at the last load (CPU)" if gpu is False else "not reported at the last load"
    return Check("whispercpp_metal", False, f"{state}; {build}", "")


def run_checks(cfg: Config, probes: dict | None = None) -> list[Check]:
    p = {**DEFAULT_PROBES, **(probes or {})}
    out: list[Check] = []

    free = p["free_ram_gb"]()
    enough = free >= cfg.safety.min_free_ram_gb
    out.append(Check("ram", enough, f"{free:.1f} GB free",
                     "" if enough else "close other apps that use a lot of memory"))

    from .factories import refine_backend

    backend = refine_backend(cfg)
    if backend == "openai":
        out += _openai_checks(cfg, p)
    elif backend == "smart":
        out += _smart_checks(cfg, p)
    return _finish_checks(cfg, p, out)


def _openai_checks(cfg: Config, p: dict) -> list[Check]:
    """The OpenAI-compatible refiner: is the server up and does it list the model. Reads the
    model list only; the key and the dictation text are never part of a check's output."""
    where = cfg.refine.base_url
    shown = shown_address(where)
    try:
        models = p["openai_models"](where, cfg.refine.api_key_env)
    except ValueError as e:  # the address itself is refused; the message is fixed text
        return [Check("refiner_server", False, str(e), "fix refine.base_url"),
                Check("refiner_model", False, "skipped", "")]
    except Exception as e:  # noqa: BLE001
        why = why_failed(e, getattr(e, "reason", type(e).__name__))
        fix = {REDIRECTS: "put that address into refine.base_url", UNVERIFIED: CERTIFICATE_FIX}.get(
            why, "start the server (LM Studio: Developer tab, Start Server) and check "
                 "refine.base_url")
        return [Check("refiner_server", False, f"unreachable: {why}", fix),
                Check("refiner_model", False, "skipped", "")]
    has = cfg.refine.model in models
    return [Check("refiner_server", True, f"{len(models)} models at {shown}"),
            Check("refiner_model", has, cfg.refine.model,
                  "" if has else "set refine.model to one of the ids the server lists")]


def _finish_checks(cfg: Config, p: dict, out: list[Check]) -> list[Check]:
    backend, why_not = p["backend_choice"](cfg)
    if cfg.stt.backend == "auto":
        out.append(Check("stt_backend", True, f"auto, running {_stt_backend_detail(cfg, backend)}", ""))
        if why_not:
            # A warning with no fix: dictation works on faster-whisper, only more slowly.
            out.append(Check("stt_fallback", False,
                             f"using the slower faster-whisper backend: {why_not}", ""))
    else:
        out.append(Check("stt_backend", True, _stt_backend_detail(cfg), ""))

    if backend == "whispercpp":
        out.extend(_whispercpp_checks(cfg, p))
    elif cfg.stt.whisper_weights:
        # Fine-tuned weights are configured: the directory is what loads, so it is what to check.
        # A bad path still dictates (on the stock weights) but is not what was asked for.
        has = weights_dir(cfg.stt.whisper_weights) is not None
        out.append(Check("whisper_cache", has,
                         f"fine-tuned weights {weights_label(cfg.stt.whisper_weights)}"
                         if has else f"no model.bin at {cfg.stt.whisper_weights}",
                         "" if has else "fix stt.whisper_weights or remove it; until then the "
                                        "stock weights load"))
    else:
        from .app.download import format_bytes

        cached = p["whisper_cached"](cfg.stt.whisper_model)
        size = whisper_size(cfg.stt.whisper_model)
        if cached:
            fix = ""
        elif not p["hub_cache_writable"]():
            # HF_HOME or HF_HUB_CACHE naming a folder Sayso may not open: no download can work.
            fix = (f"Sayso cannot write to {hub_cache_dir()}, the folder the model is kept in: "
                   f"check its permissions, or where HF_HUB_CACHE or HF_HOME point")
        else:
            fix = "first run downloads it" + (f", about {format_bytes(size)}" if size else "")
        out.append(Check("whisper_cache", cached, whisper_repo(cfg.stt.whisper_model), fix))

    # Only when the transcript is supposed to come from the server. On the local backend the
    # box is irrelevant, and a check that fails for a service you are not using is noise.
    if cfg.stt.backend == "remote":
        try:
            health = p["remote_health"](cfg.stt.remote_url, REMOTE_STT_TIMEOUT_S)
            ready = bool(health.get("ok")) and bool(health.get("ready", True))
            refiner = health.get("refiner") or {}
            state = refiner.get("state")
            if state == "yielding":
                holding = refiner.get("holding")
                if isinstance(holding, str) and holding:
                    holding = [holding]
                elif not isinstance(holding, list):
                    holding = []
                names = ", ".join(str(h) for h in holding)
                if names:
                    refiner_note = (f"; refiner yielding to other GPU work: {names}, "
                                    "cleanup skipped until the GPU frees")
                else:
                    refiner_note = ("; refiner yielding to other GPU work, "
                                    "cleanup skipped until the GPU frees")
            # An older server has no `state` at all, only the raw `ok` flag; treat that
            # the same as `cold` so an older server reads byte-for-byte as it always has.
            elif state == "cold" or (state != "ok" and not refiner.get("ok", True)):
                refiner_note = f"; refiner {refiner.get('model', '?')} not responding on the server"
            else:
                refiner_note = ""
            detail = (f"{health.get('model', '?')} on {health.get('device', '?')} "
                      f"at {shown_address(cfg.stt.remote_url)}{refiner_note}")
            out.append(Check("remote_stt", ready, detail if ready else f"not ready: {health}",
                             "" if ready else REMOTE_STT_FIX))
        except Exception as e:  # noqa: BLE001 - an unreachable box is a finding, not a crash
            why = why_failed(e, type(e).__name__)
            fix = {REDIRECTS: REMOTE_STT_REDIRECTS_FIX, UNVERIFIED: CERTIFICATE_FIX}.get(
                why, REMOTE_STT_FIX)
            out.append(Check("remote_stt", False,
                             f"unreachable at {shown_address(cfg.stt.remote_url)}: {why}", fix))

    try:
        devices = p["input_devices"]()
        out.append(Check("microphone", bool(devices), ", ".join(devices) or "none", "" if devices else MIC_FIX))
    except Exception as e:  # noqa: BLE001 - a failed device query is a finding, not a crash
        devices = []
        out.append(Check("microphone", False, f"device query failed: {type(e).__name__}: {e}", MIC_FIX))

    if not devices:
        # No point opening a stream with nothing to open it on.
        out.append(Check("mic_rms", False, "no input devices", MIC_FIX))
    else:
        try:
            rms = p["mic_rms"]()
            if rms is MIC_PROBE_TIMEOUT:
                out.append(Check("mic_rms", False,
                                 f"capture did not complete in {MIC_PROBE_TIMEOUT_S:.0f}s", MIC_FIX))
            else:
                loud_enough = rms > MIC_RMS_FLOOR
                out.append(Check("mic_rms", loud_enough, f"rms {rms:.5f} over 0.5 s",
                                 "" if loud_enough else MIC_FIX + " If it is already allowed, unmute the input "
                                                                  "device or pick another in Sound settings."))
        except Exception as e:  # noqa: BLE001 - a failed capture is a finding, not a crash
            out.append(Check("mic_rms", False, f"capture failed: {type(e).__name__}: {e}", MIC_FIX))

    try:
        trusted = p["accessibility_trusted"]()
        if trusted and p["accessibility_limited"]():
            out.append(Check("accessibility", False, CHOSEN_APPS_ONLY,
                             access.terminal_fix(limited=True)))
        else:
            out.append(Check("accessibility", trusted, "trusted" if trusted else "not trusted",
                             "" if trusted else access.terminal_fix()))
    except Exception as e:  # noqa: BLE001 - a failed probe is a finding, not a crash
        out.append(Check("accessibility", False, f"check failed: {type(e).__name__}: {e}",
                         access.terminal_fix()))

    # A warning, never fatal: the fallback keycode 9 is right on every ANSI-descended
    # layout, so "could not resolve" means "check this if pasting misbehaves", not "broken".
    try:
        res = p["paste_keycode"]()
        out.append(Check("paste_keycode", not res.fallback_used,
                         f"{res.source_name}: keycode {res.keycode}", ""))
    except Exception as e:  # noqa: BLE001 - a failed probe is a finding, not a crash
        out.append(Check("paste_keycode", False, f"check failed: {type(e).__name__}: {e}", ""))

    try:
        listening = p["input_monitoring"]()
        out.append(Check("input_monitoring", listening, "granted" if listening else "not granted",
                         "" if listening else INPUT_MONITORING_FIX))
    except Exception as e:  # noqa: BLE001 - a failed probe is a finding, not a crash
        out.append(Check("input_monitoring", False, f"check failed: {type(e).__name__}: {e}",
                         INPUT_MONITORING_FIX))

    try:
        pid = p["secure_input_pid"]()
        out.append(Check("secure_input", pid is None,
                         "off" if pid is None else
                         f"Secure Keyboard Entry is on (pid {pid}); the hotkey is silently dead",
                         "" if pid is None else SECURE_INPUT_FIX))
    except Exception as e:  # noqa: BLE001 - could not determine the state; not the same as
        # knowing it is on, so this is a warning (empty fix), not a fatal finding: SECURE_INPUT_FIX
        # would misdirect the user toward a problem we never actually observed.
        out.append(Check("secure_input", False, f"check failed: {type(e).__name__}: {e}", ""))
    # Only for a chord that uses Fn: with any other chord the Globe action is not ours to judge.
    # A warning (empty fix) either way, because dictation still works; the detail carries the
    # fix, since `doctor` prints a fix line only for a fatal finding.
    from .hotkey import chord_has_fn

    if chord_has_fn(cfg.hotkey.chord):
        try:
            usage = p["globe_key_usage"]()
            if usage == 0:
                out.append(Check("globe_key", True, "Press Globe key to: Do Nothing", ""))
            else:
                action = ("not set, so the macOS default" if usage is None
                          else GLOBE_KEY_ACTIONS.get(usage, f"setting {usage}"))
                out.append(Check("globe_key", False,
                                 f"Press Globe key to: {action}. macOS may act on the same Fn "
                                 f"press that starts a dictation. Fix: {GLOBE_KEY_FIX}", ""))
        except Exception as e:  # noqa: BLE001 - a failed probe is a finding, not a crash
            out.append(Check("globe_key", False, f"check failed: {type(e).__name__}: {e}", ""))
        # macOS Dictation's own shortcut can be "Press Globe key twice": two Fn taps, which is
        # how hands-free mode starts and ends. Sayso can read whether Dictation is on, not which
        # shortcut it has, so the line says what to check. Nothing when Dictation is off.
        try:
            if p["dictation_enabled"]():
                out.append(Check("dictation_shortcut", False,
                                 'macOS Dictation is on. If its shortcut is "Press Globe key '
                                 'twice", two taps of Fn start macOS Dictation as well. Fix: '
                                 f"{DICTATION_FIX}", ""))
        except Exception as e:  # noqa: BLE001
            out.append(Check("dictation_shortcut", False,
                             f"check failed: {type(e).__name__}: {e}", ""))
    out.append(Check("privacy", True, privacy_detail(cfg), ""))
    return out
