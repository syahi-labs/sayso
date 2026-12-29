"""The Smart clean-up tier (Polished in the app) in the menu bar app: its one-time model download
and the checks before it is switched on. No AppKit.

Choosing Smart does one of three things. The model file is already there (downloaded earlier, or
inside the app): check that the llama.cpp library loads and switch. It is not there but a public
copy exists: start a download that reports progress (the menu shows it, and can cancel it), then
switch by itself when the file has been checked. No public copy yet: say so. The download is the
same `ModelDownload` the first-run guide uses for the speech model, so it verifies a SHA256, can
be cancelled and resumes after a failure."""
from __future__ import annotations

import platform
import threading
from pathlib import Path
from typing import Callable

from ..refine import smart as smart_refiner, smart_model
from ..stt.models import models_dir as default_models_dir
from . import download as dl

INTRO = ("Polished clean-up needs a one-time download of about {size}. Its progress shows in the "
         "Sayso menu, and Sayso switches to Polished by itself when it has finished. After that "
         "it works offline, on this Mac only.")
NOT_PUBLISHED = ("Polished clean-up cannot be downloaded yet, because its model has not been "
                 "published. Sayso keeps using your current clean-up.")
UNAVAILABLE = ("The Polished clean-up model is not available from the server right now. Sayso "
               "keeps using your current clean-up.")
ALREADY = ("The Polished clean-up model is already being downloaded. Its progress is in the Sayso "
           "menu.")
NEEDS_APPLE_SILICON = ("Polished clean-up needs a Mac with an Apple silicon chip. Sayso keeps "
                       "using your current clean-up.")
RUNTIME_BROKEN = ("Polished clean-up could not start on this Mac ({why}). Sayso keeps using your "
                  "current clean-up.")


class SmartSource:
    """The Smart model as a `download.ModelSource`."""
    label = smart_model.LABEL
    noun = smart_model.LABEL
    size_bytes = smart_model.SIZE
    # What the download says when the server answers 4xx (the file is not there).
    unavailable = UNAVAILABLE

    def __init__(self, directory: Callable[[], Path], *, opener=None, free_bytes=None) -> None:
        self._directory = directory
        self._opener, self._free_bytes = opener, free_bytes   # test seams for the net and the disk

    def folder(self) -> Path:
        return self._directory()

    def present(self) -> bool:
        return smart_model.model_present(self._directory())

    def bundled(self) -> bool:
        return smart_model.bundled_model_path() is not None

    def fetch(self, report: Callable[[str, int, int], None]) -> None:
        def on_progress(p) -> None:
            report(p.phase, p.done, p.total)

        smart_model.ensure_model(self._directory(), on_progress, opener=self._opener,
                                 free_bytes=self._free_bytes)


def default_runtime_check() -> str:
    """"" when llama.cpp can run here, else one sentence. Imports the library, which the first
    time on a Mac can take many seconds while Metal prepares its shaders: call it off the main
    thread."""
    if platform.machine() != "arm64":
        return NEEDS_APPLE_SILICON
    why = smart_refiner.runtime_problem()
    return RUNTIME_BROKEN.format(why=why) if why else ""


class SmartModelHook:
    """What `settings.SmartHook` asks for, built on the download state machine."""

    def __init__(self, directory: Callable[[], Path] = default_models_dir, *,
                 run_async: Callable[[Callable[[], None]], None] | None = None,
                 runtime_check: Callable[[], str] = default_runtime_check,
                 opener=None, free_bytes=None) -> None:
        self._directory = directory
        self._run_async = run_async or (lambda fn: threading.Thread(
            target=fn, name="sayso-smart", daemon=True).start())
        self._runtime_check = runtime_check
        self.source = SmartSource(directory, opener=opener, free_bytes=free_bytes)
        self.download = dl.ModelDownload(self.source, on_change=self._changed,
                                         run_async=run_async, free_bytes=free_bytes)
        # Whether the user still wants Smart. Read and cleared together only by `claim()`, on the
        # main thread, right before the switch; the workers only read it to stop early.
        self._wanted = False
        self._wanted_lock = threading.Lock()
        self._on_ready: Callable[[], None] = lambda: None
        self._on_message: Callable[[str], None] = lambda text: None

    # ---- what the menu reads -----------------------------------------------------------------

    def present(self) -> bool:
        return self.source.present() or self.source.bundled()

    def view(self) -> dl.DownloadView | None:
        return self.download.view() if self.download.state in (dl.DOWNLOADING, dl.VERIFYING) \
            else None

    # ---- actions -----------------------------------------------------------------------------

    def select(self, on_ready: Callable[[], None], on_message: Callable[[str], None]) -> None:
        """The user chose Smart. `on_ready` is called (on any thread) when Smart may be switched
        on, `on_message` with a sentence to show. Never blocks: the work runs on a worker, since
        checking a file can mean hashing it."""
        self._on_ready, self._on_message = on_ready, on_message
        with self._wanted_lock:
            self._wanted = True
        self._run_async(self._select)

    def _select(self) -> None:
        if not self._wanted:      # the user chose another tier before this worker got to run
            return
        if self.present():
            # A file that is there must be the right one: one that only matches in size is hashed
            # now, once. One that is not the model is removed and fetched again below.
            ok = smart_model.ready_path(self._directory()) is not None
            if not self._wanted:   # the hash took seconds; the user may have moved on
                return
            if ok:
                self._ready_when_runs()
                return
            smart_model.discard(self._directory())
        if self.download.state in (dl.DOWNLOADING, dl.VERIFYING):
            self._on_message(ALREADY)
            return
        if not smart_model.is_published():
            self._unwant()
            self._on_message(NOT_PUBLISHED)
            return
        # A state of DONE with the file gone (deleted, or another folder) starts again: see
        # ModelDownload.start.
        started = self.download.start()
        # A start that fails at once (no room on the disk) already told us through `_changed`,
        # and the intro would only contradict it.
        if started and self.download.state != dl.FAILED:
            self._on_message(INTRO.format(size=dl.format_bytes(smart_model.SIZE)))

    def unwant(self) -> None:
        """The user chose another tier. A download that is running keeps going (the file will be
        there next time) but no longer switches to Smart when it ends."""
        self._unwant()

    def cancel(self) -> None:
        self._unwant()
        self.download.cancel()

    def claim(self) -> bool:
        """True once, when the user still wants Smart: reads and clears the wish under the lock.
        The controller calls it on the main thread right before switching, so a Basic or Power
        pick handled before that switch always wins."""
        with self._wanted_lock:
            wanted, self._wanted = self._wanted, False
        return wanted

    # ---- internals ---------------------------------------------------------------------------

    def _unwant(self) -> None:
        with self._wanted_lock:
            self._wanted = False

    def _changed(self) -> None:
        """The download moved (called from its worker thread)."""
        state = self.download.state
        if not self._wanted or state in (dl.DOWNLOADING, dl.VERIFYING, dl.IDLE):
            return
        if state == dl.DONE:
            # The wish is not cleared here: the library check below takes seconds, and a pick of
            # another tier during it must still count. `claim()` decides on the main thread.
            self._ready_when_runs()
        elif state == dl.FAILED:
            self._unwant()
            self._on_message(self.download.view().caption)

    def _ready_when_runs(self) -> None:
        """The file is good: check llama.cpp loads, then ask for the switch. Gives up quietly if
        the user stopped wanting Smart meanwhile (before and after the library check). The
        switch itself happens only if `claim()` still says yes on the main thread."""
        if not self._wanted:
            return
        problem = self._runtime_check()
        if not self._wanted:
            return
        if problem:
            self._unwant()
            self._on_message(problem)
        else:
            self._on_ready()
