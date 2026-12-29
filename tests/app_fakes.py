"""Fakes for the menu bar app tests: permissions, the login item, the shell, a model source."""
from __future__ import annotations

from pathlib import Path

from sayso import access
from sayso.app import menu_model as mm
from sayso.app.permissions import (MIC_GRANTED, MIC_UNDETERMINED, LoginResult)


class FakePermissions:
    """`globe` is what the Globe key setting reads as: 0 (Do Nothing, the default here, so a test
    that is not about it never meets the Globe key step as open), another number, None (never
    set) or an exception to raise (the setting cannot be read). `dictation` is whether macOS
    Dictation is on (off by default), or an exception. `limited`: `ax` is there, but only for the
    apps the person chose (macOS 27.3 and later)."""

    def __init__(self, mic=MIC_UNDETERMINED, ax=False, im=False, globe=0, dictation=False,
                 limited=False):
        self.mic, self.ax, self.im, self.globe, self.dictation = mic, ax, im, globe, dictation
        self.limited = limited
        self.calls: list[str] = []
        self.globe_reads = 0       # how often "Press Globe key to" was read
        self.dictation_reads = 0   # how often the macOS Dictation setting was read

    def mic_status(self):
        return self.mic

    def request_mic(self, done):
        self.calls.append("request_mic")

    def accessibility_status(self):
        if not self.ax:
            return access.MISSING
        return access.LIMITED if self.limited else access.FULL

    def prompt_accessibility(self):
        self.calls.append("prompt_ax")
        return self.ax

    def input_monitoring_granted(self):
        return self.im

    def request_input_monitoring(self):
        self.calls.append("request_im")
        return self.im

    def globe_key_usage(self):
        self.globe_reads += 1
        if isinstance(self.globe, BaseException):
            raise self.globe
        return self.globe

    def dictation_enabled(self):
        """`dictation` is True, False or an exception to raise."""
        self.dictation_reads += 1
        if isinstance(self.dictation, BaseException):
            raise self.dictation
        return self.dictation

    def open_pane(self, pane):
        self.calls.append(f"open:{pane}")

    def grant_all(self):
        self.mic, self.ax, self.im = MIC_GRANTED, True, True


class FakeLogin:
    def __init__(self, status=mm.LOGIN_OFF, result=LoginResult(True)):
        self._status, self.result, self.calls = status, result, []

    def status(self):
        return self._status

    def set_enabled(self, enabled):
        self.calls.append(enabled)
        if self.result.ok:
            self._status = mm.LOGIN_ON if enabled else mm.LOGIN_OFF
        return self.result


class FakeShell:
    def __init__(self):
        self.events: list = []

    def on_main(self, fn):
        fn()

    def show_guide(self):
        self.events.append("guide")

    def refresh_guide(self):
        self.events.append("refresh_guide")

    def show_report(self, lines):
        self.events.append(("report", lines))

    def show_mic_result(self, text):
        self.events.append(("mic", text))

    def show_about(self, version, credits):
        self.events.append(("about", version, credits))

    alert_answer = False   # what a person picks when an alert offers an action

    def alert(self, title, text, button=""):
        self.events.append(("alert", title, text))
        return bool(button) and self.alert_answer

    def open_folder(self, path: Path):
        self.events.append(("folder", path))

    def open_link(self, url):
        self.events.append(("link", url))

    def copy_text(self, text):
        self.events.append(("copy", text))

    def show_home(self, tab=""):
        self.events.append(("home", tab) if tab else "home")

    def quit(self):
        self.events.append("quit")


class FakeSource:
    """A ModelSource whose fetch is a script."""
    label = "Fake model"
    size_bytes = 1000

    def __init__(self, present=False, bundled=False, script=None, directory=Path("/nowhere")):
        self._present, self._bundled, self.script, self.directory = present, bundled, script, directory
        self.fetches = 0

    def present(self):
        return self._present

    def bundled(self):
        return self._bundled

    def folder(self):
        return self.directory

    def fetch(self, report):
        self.fetches += 1
        if self.script:
            self.script(report, self)
        self._present = True


def run_now(fn):
    fn()
