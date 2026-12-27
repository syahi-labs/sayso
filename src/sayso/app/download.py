"""Downloading the speech model with a progress bar, cancel and retry. No AppKit.

A `ModelSource` says what the model is, whether it is on disk and how to fetch it. There are two:
the ggml file of the whisper.cpp backend (fetched by `stt.models.ensure_model` from the model's own
address, on our host for the default one; it reports progress and verifies a SHA256) and the
faster-whisper snapshot of the default backend (fetched from Hugging Face with `huggingface_hub`,
the same place faster-whisper would fetch it from on its own first run). `ModelDownload` runs one
fetch on a worker thread and keeps a small state machine the UI reads. Nothing here touches the
network until `start()` is called."""
from __future__ import annotations

import errno
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from ..config import Config
from ..stt import models as ggml
from ..stt.whisper_local import hub_cache_dir, whisper_cache_present, whisper_repo, whisper_size

# idle -> downloading -> verifying -> done, or failed / cancelled (retry goes back to downloading)
IDLE, DOWNLOADING, VERIFYING, DONE, FAILED, CANCELLED = (
    "idle", "downloading", "verifying", "done", "failed", "cancelled")

# A faster-whisper repository id Sayso has no size for (`whisper_size`): about large-v3-turbo's.
HUB_UNKNOWN_SIZE = 1_600_000_000
HUB_ALLOW = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]
DISK_MARGIN = 0.10


class DownloadCancelled(Exception):
    """Raised inside the progress callback to stop a fetch. Not an error."""


def format_bytes(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.1f} GB"
    return f"{max(0, round(n / 1e6))} MB"


@dataclass(frozen=True)
class DownloadView:
    """What the progress bar and its caption show."""
    state: str
    fraction: float
    caption: str
    can_cancel: bool
    can_retry: bool


class ModelSource(Protocol):
    label: str
    size_bytes: int

    def present(self) -> bool: ...
    def bundled(self) -> bool: ...
    def fetch(self, report: Callable[[str, int, int], None]) -> None:
        """Download and check the model. `report(phase, done, total)` after each piece; raising
        from it stops the fetch."""
        ...
    def folder(self) -> Path: ...


class GgmlSource:
    def __init__(self, name: str, directory: Path, *, opener=None, free_bytes=None) -> None:
        self.name, self.directory = name, directory
        self._opener, self._free_bytes = opener, free_bytes   # test seams for the net and the disk
        model = ggml.get_model(name)
        self.label, self.size_bytes = f"whisper.cpp {name}", model.size

    def folder(self) -> Path:
        return self.directory

    def present(self) -> bool:
        return ggml.model_present(self.name, self.directory)

    def bundled(self) -> bool:
        """The offline installer carries the model inside the app (see stt.models)."""
        return ggml.bundled_model_path(self.name) is not None

    def fetch(self, report: Callable[[str, int, int], None]) -> None:
        def on_progress(p: ggml.Progress) -> None:
            report(p.phase, p.done, p.total)

        ggml.ensure_model(self.name, self.directory, on_progress,
                          opener=self._opener, free_bytes=self._free_bytes)


class HubSource:
    """The default backend's faster-whisper model, cached by huggingface_hub."""

    def __init__(self, size: str, hub_dir: Path | None = None) -> None:
        self.size, self.hub_dir = size, hub_dir
        self.label = f"Whisper {size}"
        self.size_bytes = whisper_size(size) or HUB_UNKNOWN_SIZE

    def folder(self) -> Path:
        # Without hub_dir, snapshot_download below keeps the model in huggingface_hub's cache.
        return Path(self.hub_dir) if self.hub_dir else hub_cache_dir()

    def present(self) -> bool:
        return whisper_cache_present(self.size, self.hub_dir)

    def bundled(self) -> bool:
        # The offline installer ships only the whisper.cpp model, never a faster-whisper one.
        return False

    def fetch(self, report: Callable[[str, int, int], None]) -> None:
        import huggingface_hub
        from huggingface_hub.utils import tqdm as hf_tqdm

        total = self.size_bytes
        done = [0]
        lock = threading.Lock()

        class Bar(hf_tqdm):
            def __init__(self, *args, **kwargs):
                # Read before tqdm can drop it: with HF_HUB_DISABLE_PROGRESS_BARS set, a disabled
                # bar never stores its attributes, but the byte counts are still ours to use.
                self._counts_bytes = kwargs.get("unit") == "B"
                super().__init__(*args, **kwargs)

            def update(self, n=1):  # noqa: D401 - tqdm hook
                if getattr(self, "_counts_bytes", False) and n:
                    with lock:
                        done[0] += int(n)
                        now = done[0]
                    report("download", min(now, total), total)   # may raise to cancel
                return super().update(n)

        # token=False: the faster-whisper models are public, so a Hugging Face token saved on
        # this Mac (`hf auth login`) never goes out with the download.
        kwargs = {"allow_patterns": HUB_ALLOW, "tqdm_class": Bar, "token": False}
        if self.hub_dir:
            kwargs["cache_dir"] = str(self.hub_dir)
        huggingface_hub.snapshot_download(whisper_repo(self.size), **kwargs)
        report("done", total, total)


def source_for(cfg: Config) -> ModelSource | None:
    """The model this config needs on disk, or None when nothing local is needed (a remote
    server without a local fallback)."""
    from ..factories import resolve_backend

    # "auto" is whisper.cpp on Apple Silicon and faster-whisper elsewhere (see factories).
    backend, _why_not = resolve_backend(cfg)
    if backend == "whispercpp":
        return GgmlSource(cfg.stt.whispercpp_model, ggml.models_dir(cfg.stt.whispercpp_models_dir))
    if backend == "whisper" or (backend == "remote" and cfg.stt.remote_fallback):
        return HubSource(cfg.stt.whisper_model)
    return None


LOW_DISK_BYTES = 50_000_000


def _noun(source) -> str:
    """What the file is called in a sentence: "speech model" unless the source says otherwise."""
    return getattr(source, "noun", "speech model")


def friendly_download_error(exc: BaseException, source: ModelSource, disk_full: bool = False) -> str:
    text = str(exc)
    low = text.lower()
    if disk_full or "not enough disk space" in low or getattr(exc, "errno", None) == errno.ENOSPC \
            or "no space left" in low:
        return (f"There is not enough free space for the {_noun(source)} ({format_bytes(source.size_bytes)}). "
                f"Free up some space, then try again.")
    if "not published yet" in low:
        return f"The {_noun(source)} has not been published yet, so there is nothing to download."
    if isinstance(exc, PermissionError) or "permission" in low:
        return "Sayso cannot write to the folder where the model is kept. Check its permissions."
    if "sha256" in low or "larger than expected" in low or "wrong size" in low:
        return "The download was damaged, so Sayso deleted it. Try again."
    if "certificate" in low:
        # A clock that is wrong, or a network that reads the connections of everybody in it.
        return ("Sayso could not make sure that it reached the right server, so it did not download "
                "anything. Check the date and time of this Mac, or try another network.")
    status = getattr(exc, "status", None)
    if (isinstance(status, int) and 400 <= status < 500) or "server redirected" in low:
        # The server is up and said no (404, 403 ...) or sent us elsewhere, which is refused: not
        # a dropped connection, and Try again will not help until the file is there.
        return getattr(source, "unavailable",
                       f"The {_noun(source)} is not available from the server right now. Try "
                       f"again later.")
    if isinstance(status, int) and 500 <= status < 600:
        return ("The server could not send the file just now. Try again later to continue where "
                "it stopped.")
    return ("The download stopped, most likely because the internet connection dropped. Try "
            "again to continue where it stopped.")


class ModelDownload:
    """One model download at a time. `view()` is safe to call from any thread."""

    def __init__(self, source: ModelSource, *,
                 run_async: Callable[[Callable[[], None]], None] | None = None,
                 free_bytes: Callable[[Path], int] | None = None,
                 on_change: Callable[[], None] | None = None) -> None:
        self.source = source
        self._run_async = run_async or self._thread
        self._free = free_bytes or self._disk_free
        self._on_change = on_change
        self._lock = threading.Lock()
        self._state = DONE if source.present() or source.bundled() else IDLE
        self._done = self._total = 0
        self._error = ""
        self._cancel = threading.Event()

    @staticmethod
    def _thread(fn: Callable[[], None]) -> None:
        threading.Thread(target=fn, name="sayso-model-download", daemon=True).start()

    @staticmethod
    def _disk_free(path: Path) -> int:
        probe = path
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        return shutil.disk_usage(probe).free

    # ---- state -------------------------------------------------------------------------------

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def view(self) -> DownloadView:
        with self._lock:
            state, done, total, error = self._state, self._done, self._total, self._error
        size = format_bytes(self.source.size_bytes)
        if state == IDLE:
            return DownloadView(state, 0.0, f"Not downloaded yet ({size}).", False, False)
        if state == DOWNLOADING:
            frac = min(1.0, done / total) if total else 0.0
            return DownloadView(state, frac,
                                f"Downloading… {format_bytes(done)} of {format_bytes(total)} "
                                f"({round(frac * 100)}%).", True, False)
        if state == VERIFYING:
            # The bytes are all here; the bar stays full while the file is checked.
            return DownloadView(state, 1.0, "Verifying download…", False, False)
        if state == DONE:
            return DownloadView(state, 1.0, "Downloaded.", False, False)
        if state == CANCELLED:
            return DownloadView(state, 0.0, "Download cancelled. Try again to continue where it "
                                            "stopped.", False, True)
        return DownloadView(state, 0.0, error, False, True)

    def _set(self, **changes) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(self, "_" + key, value)
        if self._on_change:
            try:
                self._on_change()
            except Exception:  # noqa: BLE001 - a broken UI callback must not break the download
                pass

    def look_again(self) -> None:
        """Whether the file is there now. A download under way goes on, and one that failed keeps
        saying why until the file is there."""
        if self.state in (DOWNLOADING, VERIFYING):
            return
        there = self.source.present() or self.source.bundled()
        if there != (self.state == DONE):
            self._set(state=DONE if there else IDLE)

    # ---- actions -----------------------------------------------------------------------------

    def start(self) -> bool:
        """Begin (or begin again after a failure or a cancel). False when it cannot start."""
        with self._lock:
            if self._state in (DOWNLOADING, VERIFYING):
                return False
            if self._state == DONE and (self.source.present() or self.source.bundled()):
                return False
            # DONE but the file has gone (deleted, or the folder setting changed): start again.
        if self.source.present() or self.source.bundled():
            self._set(state=DONE)
            return False
        need = int(self.source.size_bytes * (1 + DISK_MARGIN))
        try:
            free = self._free(self.source.folder())
        except OSError:
            free = need   # cannot tell: let the download try, it has its own check
        if free < need:
            self._set(state=FAILED, error=(
                f"There is not enough free space for the {_noun(self.source)}. It needs about "
                f"{format_bytes(need)} and {format_bytes(free)} is free. Free up some space, "
                f"then try again."))
            return False
        self._cancel.clear()
        self._set(state=DOWNLOADING, done=0, total=self.source.size_bytes, error="")
        self._run_async(self._work)
        return True

    def cancel(self) -> None:
        self._cancel.set()

    def _disk_is_full(self) -> bool:
        """ensure_model hides the cause of a failed write, so a disk that is nearly full after a
        failure is taken to be the cause."""
        try:
            return self._free(self.source.folder()) < LOW_DISK_BYTES
        except OSError:
            return False

    def _report(self, phase: str, done: int, total: int) -> None:
        if phase != "done" and self._cancel.is_set():
            raise DownloadCancelled()
        state = VERIFYING if phase == "verify" else DOWNLOADING
        self._set(state=state, done=done, total=total or self.source.size_bytes)

    def _work(self) -> None:
        try:
            self.source.fetch(self._report)
        except BaseException as exc:  # noqa: BLE001 - every failure becomes one sentence
            # ensure_model wraps whatever the callback raised, so the flag is the truth.
            if self._cancel.is_set() or isinstance(exc, DownloadCancelled):
                self._set(state=CANCELLED)
            else:
                self._set(state=FAILED, error=friendly_download_error(exc, self.source,
                                                                      disk_full=self._disk_is_full()))
            return
        if self.source.present() or self.source.bundled():
            self._set(state=DONE, done=self.source.size_bytes, total=self.source.size_bytes)
        else:
            self._set(state=FAILED, error=friendly_download_error(RuntimeError("incomplete"), self.source))
