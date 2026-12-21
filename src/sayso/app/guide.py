"""The first-run guide as a state machine. No AppKit: the window in `ui.py` draws what `rows()`
says and forwards a click to `act(step)`.

Steps: Microphone, Accessibility (to paste), Input Monitoring (for the hotkey), Speech model, Try it.
The first four finish by themselves when macOS or the disk says so; the window polls `refresh()`
about once a second. Nothing here prompts until `act` is called for that step, and the model never
downloads until the user presses its button."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import download as dl
from .menu_model import PRIVACY_LINE
from .permissions import (MIC_DENIED, MIC_GRANTED, MIC_RESTRICTED, MIC_UNDETERMINED, PANE_ACCESSIBILITY,
                          PANE_INPUT_MONITORING, PANE_MICROPHONE, Permissions)

MICROPHONE, ACCESSIBILITY, INPUT_MONITORING, MODEL, TRY_IT = (
    "microphone", "accessibility", "input_monitoring", "model", "try_it")
STEPS = (MICROPHONE, ACCESSIBILITY, INPUT_MONITORING, MODEL, TRY_IT)

TODO, DONE, SKIPPED = "todo", "done", "skipped"

# The line under the guide's heading.
INTRO = f"A few quick steps, then you can dictate in any app. Sayso runs on this Mac. {PRIVACY_LINE}"
UNSIGNED_NOTE = ("This build is not signed, so after you install an update macOS may ask for these "
                 "permissions again.")
UNSIGNED_LINK = "https://github.com/syahi-labs/sayso#permissions-after-an-update"

TITLES = {
    MICROPHONE: "1. Microphone",
    ACCESSIBILITY: "2. Accessibility, to type for you",
    INPUT_MONITORING: "3. Input Monitoring, to hear the dictation key",
    MODEL: "4. Speech model",
    TRY_IT: "5. Try it",
}


@dataclass(frozen=True)
class StepRow:
    step: str
    title: str
    status: str            # TODO, DONE or SKIPPED
    message: str
    button: str            # label of the main button, "" for none
    current: bool          # the step the guide is asking about now
    progress: dl.DownloadView | None = None


class Guide:
    def __init__(self, permissions: Permissions, download: dl.ModelDownload | None, *,
                 hotkey_words: str, engine_running: Callable[[], bool] = lambda: False) -> None:
        self.permissions = permissions
        self.download = download           # None when no local model is needed
        self.hotkey_words = hotkey_words
        self._engine_running = engine_running
        self._mic = self.permissions.mic_status()
        self._ax = self._im = False
        self._requested: set[str] = set()   # steps whose request was already shown once
        self.refresh()

    # ---- polling -----------------------------------------------------------------------------

    def refresh(self) -> None:
        """Re-read every status. Cheap and prompt-free; the window calls it once a second."""
        self._mic = self.permissions.mic_status()
        self._ax = self.permissions.accessibility_trusted()
        self._im = self.permissions.input_monitoring_granted()

    def _status(self, step: str) -> str:
        if step == MICROPHONE:
            return DONE if self._mic == MIC_GRANTED else TODO
        if step == ACCESSIBILITY:
            return DONE if self._ax else TODO
        if step == INPUT_MONITORING:
            return DONE if self._im else TODO
        if step == MODEL:
            if self.download is None:
                return SKIPPED
            return DONE if self.download.state == dl.DONE else TODO
        return DONE if self.setup_complete() and self._engine_running() else TODO

    def setup_complete(self) -> bool:
        """Everything the app needs before it may listen. The engine starts when this is true."""
        return all(self._status(s) in (DONE, SKIPPED) for s in (MICROPHONE, ACCESSIBILITY,
                                                                 INPUT_MONITORING, MODEL))

    def current_step(self) -> str:
        for step in STEPS:
            if self._status(step) == TODO:
                return step
        return TRY_IT

    # ---- what to show ------------------------------------------------------------------------

    def _message(self, step: str) -> tuple[str, str]:
        if step == MICROPHONE:
            return {
                MIC_GRANTED: ("Allowed.", ""),
                MIC_UNDETERMINED: ("While Sayso runs, the microphone stays open and macOS shows "
                                   "its microphone indicator. Audio between dictations is thrown "
                                   "away, never stored or sent.", "Allow the microphone"),
                MIC_DENIED: ("The microphone is turned off for Sayso. Turn it on in System "
                             "Settings, then come back here.", "Open System Settings"),
                MIC_RESTRICTED: ("This Mac does not let Sayso use the microphone (a profile or "
                                 "Screen Time rule). Ask whoever manages this Mac.",
                                 "Open System Settings"),
            }[self._mic]
        if step == ACCESSIBILITY:
            if self._ax:
                return "Allowed.", ""
            return ("Sayso types your words by pressing Command and V for you, which macOS calls "
                    "Accessibility. Turn Sayso on in the list.",
                    "Open System Settings" if "accessibility" in self._requested else "Allow Accessibility")
        if step == INPUT_MONITORING:
            if self._im:
                return "Allowed.", ""
            return ("Sayso needs to notice when you press the dictation key. It does not record "
                    "or keep anything you type. Turn Sayso on in the list. If it stays off after "
                    "you turn it on, quit and reopen Sayso.",
                    "Open System Settings" if "input_monitoring" in self._requested
                    else "Allow Input Monitoring")
        if step == MODEL:
            if self.download is None:
                return "Not needed: your settings use a server for speech.", ""
            view = self.download.view()
            if view.state == dl.DONE:
                src = self.download.source
                return ("Included with this app." if src.bundled() and not src.present()
                        else "Ready."), ""
            if view.state == dl.IDLE:
                return (f"Sayso needs a speech model ({dl.format_bytes(self.download.source.size_bytes)}). "
                        f"It is downloaded once from Hugging Face, then works offline. "
                        f"No audio or text is sent."), "Download"
            if view.state in (dl.FAILED, dl.CANCELLED):
                return view.caption, "Try again"
            return view.caption, ""
        # TRY_IT
        if not self.setup_complete():
            return "Finish the steps above first.", ""
        if not self._engine_running():
            return "Getting ready...", ""
        return (f"Click in the box below, then hold {self.hotkey_words} and say something. "
                f"Let go and your words appear."), ""

    def rows(self) -> list[StepRow]:
        current = self.current_step()
        out = []
        for step in STEPS:
            message, button = self._message(step)
            progress = (self.download.view() if step == MODEL and self.download is not None else None)
            out.append(StepRow(step, TITLES[step], self._status(step), message, button,
                               step == current, progress))
        return out

    # ---- actions -----------------------------------------------------------------------------

    def act(self, step: str) -> None:
        """The main button of a step. Safe to call in any state."""
        self.refresh()
        if step == MICROPHONE:
            if self._mic == MIC_UNDETERMINED:
                self.permissions.request_mic(lambda granted: None)   # the poll sees the answer
            elif self._mic in (MIC_DENIED, MIC_RESTRICTED):
                self.permissions.open_pane(PANE_MICROPHONE)
        elif step == ACCESSIBILITY and not self._ax:
            if "accessibility" in self._requested:
                self.permissions.open_pane(PANE_ACCESSIBILITY)
            else:
                self._requested.add("accessibility")
                self.permissions.prompt_accessibility()
        elif step == INPUT_MONITORING and not self._im:
            if "input_monitoring" in self._requested:
                self.permissions.open_pane(PANE_INPUT_MONITORING)
            else:
                self._requested.add("input_monitoring")
                self.permissions.request_input_monitoring()
        elif step == MODEL and self.download is not None:
            self.download.start()
        self.refresh()

    def open_pane_for(self, step: str) -> None:
        """The "Open System Settings" link next to a permission step."""
        pane = {MICROPHONE: PANE_MICROPHONE, ACCESSIBILITY: PANE_ACCESSIBILITY,
                INPUT_MONITORING: PANE_INPUT_MONITORING}.get(step)
        if pane:
            self.permissions.open_pane(pane)

    def cancel_download(self) -> None:
        if self.download is not None:
            self.download.cancel()
