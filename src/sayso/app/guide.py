"""The setup guide as a state machine. No AppKit: the window in `ui.py` draws `view()` and
`rows()`, and forwards clicks to `primary()`, `secondary()`, `back()`, `skip()`,
`choose_script()` and `cancel_download()`.

One step at a time, each with one default button:

Welcome, Microphone, Accessibility (to paste; from macOS 27 on under another name, see access.py),
Input Monitoring (for the shortcut), Speech model, Globe key, Language display (Roman script or
Devanagari), Try it, Ready.

The Language display step saves `refine.hindi_script`, which the dictation output follows (see
`pipeline.wants_roman`). A choice made on the Styles page of the Sayso window finishes the step
too, even one that keeps the script already set (`script_saved`). Setting `HINDI_SCRIPT_STEP` to
False hides the step and the Styles row.

The permission, model and Globe key steps finish by themselves when macOS or the disk says so.
`refresh()` re-reads the three permissions and is cheap enough for the app's own timer. The Globe
key settings are read only by `resume()` (the window opening) and `poll()` (the visible window,
about once a second), which also looks for the Try it dictation; never at a start without the
guide. Nothing here
prompts until the user presses that step's button, the model never downloads until its button is
pressed, and the Globe key settings are only read, never changed: the buttons open Keyboard
settings and the person changes them there.

What the person did (welcomed, chose a script, tried a dictation, skipped a step) is kept in a
small store, so a guide closed halfway opens again where it stopped."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from .. import access
from ..config import HINDI_SCRIPT_DEVANAGARI, HINDI_SCRIPT_ROMAN, HINDI_SCRIPTS
from . import download as dl, errors
from .menu_model import PRIVACY_LINE
from .permissions import (GLOBE_DO_NOTHING, MIC_DENIED, MIC_GRANTED, MIC_RESTRICTED,
                          MIC_UNDETERMINED, PANE_ACCESSIBILITY, PANE_DICTATION,
                          PANE_INPUT_MONITORING, PANE_KEYBOARD, PANE_MICROPHONE, Permissions)

WELCOME, MICROPHONE, ACCESSIBILITY, INPUT_MONITORING, MODEL, GLOBE_KEY, SCRIPT, TRY_IT, FINISHED = (
    "welcome", "microphone", "accessibility", "input_monitoring", "model", "globe_key", "script",
    "try_it", "finished")
STEPS = (WELCOME, MICROPHONE, ACCESSIBILITY, INPUT_MONITORING, MODEL, GLOBE_KEY, SCRIPT, TRY_IT,
         FINISHED)
# Without these the app cannot dictate; the engine starts when they are all done.
REQUIRED = (MICROPHONE, ACCESSIBILITY, INPUT_MONITORING, MODEL)
# Dictation works without these, so the person may skip them.
SKIPPABLE = (GLOBE_KEY, TRY_IT)

TODO, DONE, SKIPPED = "todo", "done", "skipped"

# The Language display step asks Roman script or Devanagari and saves `refine.hindi_script`, which the
# dictation output follows in every clean-up tier (pipeline.py). The Styles page offers the same
# choice while this is on (home/model.py, script_supported).
HINDI_SCRIPT_STEP = True

# The short names in the step list beside the step. ACCESSIBILITY has the name this macOS gives it:
# `title` and `heading` know all of them.
TITLES = {
    WELCOME: "Welcome",
    MICROPHONE: "Microphone",
    INPUT_MONITORING: "Input Monitoring",
    MODEL: "Speech model",
    GLOBE_KEY: "Globe key",
    SCRIPT: "Language display",   # for any language; the text below it names the one it is about
    TRY_IT: "Try it",
    FINISHED: "Ready",
}
# The heading of the step on show.
HEADINGS = {
    WELCOME: "Welcome to Sayso",
    MICROPHONE: "Microphone",
    INPUT_MONITORING: "Input Monitoring",
    MODEL: "Speech model",
    GLOBE_KEY: "Globe key",
    SCRIPT: "Language display",
    TRY_IT: "Try it",
    FINISHED: "You are ready",
}


def title(step: str) -> str:
    return access.short_name() if step == ACCESSIBILITY else TITLES[step]


def heading(step: str) -> str:
    return access.setting_name() if step == ACCESSIBILITY else HEADINGS[step]


# A made-up Hinglish sentence, shown on the welcome and Try it steps.
EXAMPLE = "Kal ki meeting 4 baje shift kar do"
INTRO = (f'Speak Hindi, English or both, and Sayso types it in any app, for example "{EXAMPLE}". '
         f"A few quick steps first.")
UNSIGNED_NOTE = ("This build is not signed, so macOS may ask for these permissions again after "
                 "an update.")
UNSIGNED_LINK = "https://github.com/syahi-labs/sayso/blob/main/docs/install.md#after-an-update"
SETUP_LINK = "https://github.com/syahi-labs/sayso/blob/main/docs/install.md#5-the-setup-guide"
LEARN_MORE = "Learn More"

# The permission to paste. From macOS 27.3 on Sayso is not in the list until the person adds it
# there, and it can be allowed for chosen apps only (access.py). So there are three pages: before the
# person went to System Settings, after that, and with chosen apps only. An older permission that
# macOS did not take over can end on any of them, so each says to take Sayso out of the list first.
# The last two also say to quit and reopen: a running app can keep the answer from before.
ACCESS_WAY = "So Sayso can paste your words where your cursor is. Turn on Sayso in the list."
OVERRIDE_WAY = ("So Sayso can paste your words where your cursor is. In System Settings, click the plus "
                f"button, choose Sayso, then {access.CHOOSE}. macOS then shows several warnings, "
                "because this permission covers your whole Mac. Confirm each one.")
IN_THE_LIST = "If Sayso is in the list already, remove it with the minus button first."
ALREADY_CHOSEN = "If you already chose Override System Protections, quit and reopen Sayso."
STILL_MISSING = (f"{ALREADY_CHOSEN} If that does not help, remove Sayso from the list with the minus "
                 "button, then add it again.")
CHOSEN_APPS_ONLY = ("Sayso is allowed for chosen apps only. That is not enough: Sayso cannot paste. In "
                    "System Settings, remove Sayso with the minus button, add it again with the plus "
                    f"button, and this time {access.CHOOSE}.")
ALLOWED_BEFORE = f"Do the same if you allowed Sayso before the update to macOS 27.3. {ALREADY_CHOSEN}"

CONTINUE, DONE_BUTTON, SKIP, BACK, CANCEL = "Continue", "Done", "Skip", "Back", "Cancel"
TRY_AGAIN = "Try Again"
OPEN_SYSTEM_SETTINGS = "Open System Settings"
OPEN_KEYBOARD_SETTINGS = "Open Keyboard Settings"
OPEN_DICTATION_SETTINGS = "Open Dictation Settings"
OPEN_SETTINGS_FOLDER = "Open Settings Folder"

# The two ways to write the Hindi words of a dictation, in the order they are offered. The value
# goes to `refine.hindi_script` in config.toml.
SCRIPT_CHOICES = (HINDI_SCRIPT_DEVANAGARI, HINDI_SCRIPT_ROMAN)
SCRIPT_LABELS = {HINDI_SCRIPT_DEVANAGARI: "Devanagari",
                 HINDI_SCRIPT_ROMAN: "Roman script, like you text"}
SCRIPT_EXAMPLES = {HINDI_SCRIPT_DEVANAGARI: "कल मिलते हैं",
                   HINDI_SCRIPT_ROMAN: "kal milte hain"}
SCRIPT_MESSAGE = ("Choose how Sayso writes the Hindi words you say. English words usually stay in "
                  "English letters. Your choice applies to new dictations.")
SCRIPT_NOT_SAVED = ("Sayso could not save your choice. Check that your settings folder and the "
                    "file config.toml in it can be written to and are not locked, then click "
                    "Continue again.")

# What macOS does with the Globe key, for each AppleFnUsageType, in the guide's words.
GLOBE_EFFECTS = {1: "changes the input source", 2: "opens emoji", 3: "starts macOS Dictation"}
GLOBE_HOW = ('Set "Press Globe key to" to Do Nothing so Sayso can use it. On some keyboards the '
             'setting is called "Press fn key to". Sayso does not change it for you.')
GLOBE_UNREADABLE = ('Sayso could not read this setting. If the Globe key opens emoji or changes '
                    'the input source, set "Press Globe key to" to Do Nothing in Keyboard settings.')
# macOS Dictation has its own shortcut, which can be two Fn presses: the same two taps that start
# and finish a hands-free dictation. Sayso can tell whether Dictation is on, not which shortcut it
# has, so it says what to check.
DICTATION_ON = ('macOS Dictation is on. If its shortcut is "Press Globe key twice" (or "Press fn '
                'key twice"), two taps of Fn start macOS Dictation as well. In Keyboard settings, '
                'under Dictation, choose another shortcut or turn Dictation off.')
DICTATION_UNREADABLE = ('Also check Keyboard settings, under Dictation: if macOS Dictation is on, '
                        'give it a shortcut other than "Press Globe key twice".')
MODEL_OFFLINE = "After that, Sayso works offline. Nothing you say is sent."
MODEL_BESIDE_SERVER = "Sayso uses it when your speech server does not answer."
# In place of the heading of Try it and Ready when Sayso could not start, or ended by itself. The
# reason stands below it.
NOT_RUNNING = "Sayso is not running"
# On Try it and Ready until Sayso can listen, which takes a few seconds. Ready has a heading of its
# own meanwhile.
STARTING, ALMOST_READY = "Starting…", "Almost ready"
STEP_OPEN = "A step still needs you. Click Continue to go to it."
# What the person can do while the speech model downloads.
WHILE_DOWNLOADING = "You can go on to the next steps while it downloads."


class GuideStore(Protocol):
    """Where the guide keeps what the person did. `load` returns {} when there is nothing."""

    def load(self) -> dict: ...
    def save(self, data: dict) -> None: ...


class MemoryStore:
    """Keeps the guide's state for this run only. The default, so a test or a build check never
    writes a file."""

    def __init__(self, data: dict | None = None) -> None:
        self.data = dict(data or {})

    def load(self) -> dict:
        return dict(self.data)

    def save(self, data: dict) -> None:
        self.data = dict(data)


class FileStore:
    """A small JSON file. A missing or damaged file is an empty state; a failed write is ignored
    (the guide then starts from the first open step next time, which is harmless)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def save(self, data: dict) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)   # never leave a half-written copy behind
            except OSError:
                pass


@dataclass(frozen=True)
class StepRow:
    """One line of the step list."""
    step: str
    title: str
    status: str            # TODO, DONE or SKIPPED
    current: bool          # the step on show


@dataclass(frozen=True)
class StepView:
    """Everything the window shows for the step on show."""
    step: str
    number: int            # 1-based, among the steps that apply on this Mac
    total: int
    heading: str
    status: str
    message: str
    detail: str = ""       # a second, quieter paragraph ("" for none)
    primary: str = CONTINUE
    primary_enabled: bool = True
    can_back: bool = False
    can_skip: bool = False
    can_cancel: bool = False
    progress: dl.DownloadView | None = None
    link: tuple[str, str] | None = None        # (title, url) of a quiet link button
    secondary: str = ""                        # a second, plain button ("" for none)
    script_choice: str | None = None           # set on the Language display step only
    shows_try_box: bool = False                # the text box the Try it dictation lands in


def _second_button(problem: errors.FriendlyError) -> str:
    """The button beside Try Again, "" for none: a problem may ask for Try Again itself, or for
    the setup guide, which is open here."""
    return "" if problem.action in (errors.ACTION_RETRY, errors.ACTION_OPEN_GUIDE) \
        else problem.action_label


class Guide:
    def __init__(self, permissions: Permissions, download: dl.ModelDownload | None, *,
                 hotkey_words: str, hotkey_mode: str = "auto", uses_fn: bool = True,
                 engine_running: Callable[[], bool] = lambda: False,
                 dictation_count: Callable[[], int] = lambda: 0,
                 script: str = HINDI_SCRIPT_DEVANAGARI,
                 save_script: Callable[[str], None] = lambda _script: None,
                 store: GuideStore | None = None,
                 script_step: bool | None = None,
                 on_server: bool = False,
                 run_problem: Callable[[], errors.FriendlyError | None] = lambda: None,
                 settings_known: Callable[[], bool] = lambda: True,
                 fix: Callable[[str], None] = lambda _action: None,
                 on_access: Callable[[str], None] = lambda _allowed: None) -> None:
        self.permissions = permissions
        self.download = download           # None when no local model is needed
        self.hotkey_words = hotkey_words
        self.hotkey_mode = hotkey_mode
        self.uses_fn = uses_fn              # the Globe key step only applies to a chord with Fn
        self.on_server = on_server          # speech goes to a server; the model here is its spare
        # The Language display step: HINDI_SCRIPT_STEP unless a test asks for it either way.
        self.script_step = HINDI_SCRIPT_STEP if script_step is None else script_step
        self._engine_running = engine_running
        self._dictation_count = dictation_count
        self._save_script = save_script
        self._run_problem = run_problem     # why Sayso does not run; None while it runs or starts
        self._settings_known = settings_known   # False until the settings file could be read
        self._fix = fix                     # does what the button of a problem says (errors.ACTION_)
        self._on_access = on_access         # hears the permission to paste, each time it was read
        self.store = store or MemoryStore()
        self.script_choice = script if script in HINDI_SCRIPTS else HINDI_SCRIPT_DEVANAGARI
        self._script_picked = False          # the person chose, and it is not saved yet
        self._saved = self._read_store()
        self._mic = MIC_UNDETERMINED
        self._ax, self._im = access.MISSING, False
        self._globe: int | None = None       # AppleFnUsageType; None is "never set"
        self._globe_unreadable = False
        self._dictation: bool | None = False  # macOS Dictation on; None when it cannot be read
        self._requested: set[str] = set()   # steps whose system prompt was already shown once
        self._baseline = 0                   # the dictation count when Try it came on show
        self._problem = ""                   # a failed save on the Language display step
        self.step = WELCOME
        # No Globe key read here: the guide is built at app start, and those settings are read
        # only when the window opens (`resume()`) and while it is on screen (`poll()`).
        self.refresh()
        self._go(self.current_step())

    # ---- the store ---------------------------------------------------------------------------

    def _read_store(self) -> dict:
        try:
            raw = self.store.load()
        except Exception:  # noqa: BLE001 - a broken store is an empty one
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        skipped = raw.get("skipped")
        return {
            "welcomed": raw.get("welcomed") is True,
            "script_chosen": raw.get("script_chosen") is True,
            "tried": raw.get("tried") is True,
            "skipped": sorted(s for s in skipped if isinstance(s, str) and s in SKIPPABLE)
            if isinstance(skipped, list) else [],
        }

    def _write_store(self) -> None:
        try:
            self.store.save(dict(self._saved))
        except Exception:  # noqa: BLE001 - losing the progress is harmless, crashing is not
            pass

    def _mark(self, key: str) -> None:
        if not self._saved[key]:
            self._saved[key] = True
            self._write_store()

    # ---- polling -----------------------------------------------------------------------------

    def refresh(self) -> None:
        """Re-read the three permissions. Cheap and prompt-free: the app's timer and the menu
        call it to know when setup is complete. Reads nothing else."""
        self._mic = self.permissions.mic_status()
        self._ax = self.permissions.accessibility_status()
        self._im = self.permissions.input_monitoring_granted()
        self._on_access(self._ax)

    def _read_globe(self) -> None:
        """The two Globe key settings, read only. Not on the app's timer: only when the guide
        opens and from the visible window's poll."""
        if not self.uses_fn:
            return
        try:
            self._globe, self._globe_unreadable = self.permissions.globe_key_usage(), False
        except Exception:  # noqa: BLE001 - an unreadable setting is a finding, not a crash
            self._globe, self._globe_unreadable = None, True
        try:
            self._dictation = bool(self.permissions.dictation_enabled())
        except Exception:  # noqa: BLE001
            self._dictation = None

    def poll(self) -> None:
        """The visible window's once-a-second poll: the permissions, the Globe key settings, and
        whether a dictation landed on Try it. Only the window calls it, and only while it is on
        screen, so only a dictation that finished while the window showed Try it counts (the
        starting count is taken again every time the step comes on show)."""
        self.refresh()
        self._read_globe()
        if self.step == TRY_IT and not self._saved["tried"] and self._engine_running() \
                and self._dictation_count() > self._baseline:
            self._mark("tried")

    def applies(self, step: str) -> bool:
        """False for a step that has nothing to do on this Mac: no local model to fetch, a
        shortcut without Fn, or the Language display step while it is off."""
        if step == MODEL:
            return self.download is not None
        if step == GLOBE_KEY:
            return self.uses_fn
        if step == SCRIPT:
            return self.script_step
        return True

    def steps(self) -> list[str]:
        return [s for s in STEPS if self.applies(s)]

    def status(self, step: str) -> str:
        if not self.applies(step):
            return SKIPPED
        if step == WELCOME:
            return DONE if self._saved["welcomed"] else TODO
        if step == MICROPHONE:
            return DONE if self._mic == MIC_GRANTED else TODO
        if step == ACCESSIBILITY:
            return DONE if self._ax == access.FULL else TODO
        if step == INPUT_MONITORING:
            return DONE if self._im else TODO
        if step == MODEL:
            return DONE if self.download.state == dl.DONE else TODO
        if step == GLOBE_KEY:
            if not self._globe_unreadable and self._globe == GLOBE_DO_NOTHING:
                return DONE
            return SKIPPED if GLOBE_KEY in self._saved["skipped"] else TODO
        if step == SCRIPT:
            return DONE if self._saved["script_chosen"] else TODO
        if step == TRY_IT:
            if self._saved["tried"]:
                return DONE
            return SKIPPED if TRY_IT in self._saved["skipped"] else TODO
        # FINISHED
        return DONE if self._why_not_running() is None \
            and all(self.status(s) != TODO for s in STEPS if s != FINISHED) else TODO

    def setup_complete(self) -> bool:
        """Everything the app needs before it may listen. The engine starts when this is true."""
        return all(self.status(s) in (DONE, SKIPPED) for s in REQUIRED)

    def _why_not_running(self) -> errors.FriendlyError | None:
        """The problem, when Sayso has all it needs and still does not run."""
        return self._run_problem() if self.setup_complete() else None

    def _problem_here(self) -> errors.FriendlyError | None:
        """The same on Try it and Ready. The other steps can be done without a Sayso that runs, but
        not without the settings: they would ask for what the person does not need, and write over
        what is in the file."""
        if not self._settings_known():
            return self._run_problem()
        return self._why_not_running() if self.step in (TRY_IT, FINISHED) else None

    def finished(self) -> bool:
        """Every step is done or skipped: the guide has nothing left to ask."""
        return self.status(FINISHED) == DONE

    def current_step(self) -> str:
        """The first step that still needs the person, or FINISHED."""
        for step in self.steps():
            if step != FINISHED and self.status(step) == TODO:
                return step
        return FINISHED

    # ---- moving between steps ----------------------------------------------------------------

    def _go(self, step: str) -> None:
        if step == TRY_IT:
            # Only a dictation made from here on counts as the try, every time the step shows.
            self._baseline = self._dictation_count()
        self.step = step
        self._problem = ""

    def go_to(self, step: str) -> None:
        """Show `step` if it applies on this Mac. For the window's build check and tests; the
        person moves with the buttons."""
        if self.applies(step):
            self._go(step)

    def look_again(self, download: dl.ModelDownload | None) -> None:
        """Read the permissions again, and take the download of the model that is needed now. The
        page on show stays, unless its step is gone (speech comes from a server now, so there is no
        model to fetch)."""
        self.refresh()
        self.download = download
        if not self.applies(self.step):
            self._go(self.current_step())

    def settings_read(self, download: dl.ModelDownload | None, *, hotkey_words: str,
                      hotkey_mode: str, uses_fn: bool, script: str, on_server: bool) -> None:
        """The settings changed, or were read again because Sayso is about to start: go on with
        what they say now. A choice on the Language display step that is not saved yet stays."""
        self.hotkey_words, self.hotkey_mode, self.uses_fn = hotkey_words, hotkey_mode, uses_fn
        self.on_server = on_server
        if not self._script_picked:
            self.script_choice = script
        self.look_again(download)

    def clear_problem(self) -> None:
        """Try Again takes an old message off the page."""
        self._problem = ""

    def resume(self) -> None:
        """Show the first step that still needs the person. Called when the window opens, so a
        guide closed halfway, or opened again from Check Setup, carries on from there."""
        if self.download is not None:
            self.download.look_again()   # the model can be gone, or damaged, since the last look
        self.refresh()
        self._read_globe()
        self._go(self.current_step())

    def _next_step(self) -> str:
        """Where Continue goes: the next step after this one that still needs the person. Try it
        waits for the required steps, so while they are open Continue goes back to the first of
        them. Ready when nothing is open."""
        order = self.steps()
        for step in order[order.index(self.step) + 1:]:
            if step == FINISHED or self.status(step) != TODO:
                continue
            if step == TRY_IT and not self.setup_complete():
                continue
            return step
        return self.current_step()

    def _advance(self) -> None:
        self._go(self._next_step())

    def can_back(self) -> bool:
        return self._settings_known() and self.steps().index(self.step) > 0

    def back(self) -> None:
        if self.can_back():
            order = self.steps()
            self._go(order[order.index(self.step) - 1])

    def can_skip(self) -> bool:
        # Also when it was skipped before: another look at the step needs a button that leads on.
        return self._settings_known() and self.step in SKIPPABLE and self.status(self.step) != DONE

    def skip(self) -> None:
        if self.can_skip():
            self._saved["skipped"] = sorted(set(self._saved["skipped"]) | {self.step})
            self._write_store()
            self._advance()

    def choose_script(self, script: str) -> None:
        if script in HINDI_SCRIPTS:
            self.script_choice, self._script_picked = script, True

    def script_saved(self, script: str) -> None:
        """How Hindi words are written was chosen somewhere else (the Styles page of the Sayso
        window), saved or kept as it was: the Language display step is done too, with that choice on
        show."""
        if script in HINDI_SCRIPTS:
            self.script_choice, self._script_picked = script, False
            self._mark("script_chosen")
            self._problem = ""   # a choice that could not be saved here is saved now

    def _downloading(self) -> bool:
        return self.download is not None and self.download.state in (dl.DOWNLOADING, dl.VERIFYING)

    def primary(self) -> bool:
        """The default button of the step on show. Returns True when the window should close.
        Safe to call in any state."""
        self.refresh()
        step = self.step
        if self._problem_here() is not None:
            self._fix(errors.ACTION_RETRY)
            return False
        if step == FINISHED:
            if self.finished():
                return self._engine_running()
            self._go(self.current_step())
            return False
        if step == WELCOME:
            self._mark("welcomed")
            self._advance()
        elif step == SCRIPT:
            try:
                self._save_script(self.script_choice)
            except (errors.UnsafeSettingsChange, errors.SettingsDiskFull,
                    errors.SettingsNotRead) as exc:   # not about who may write there
                self._problem = errors.friendly_error(exc).help
                return False
            except Exception:  # noqa: BLE001 - say so on the step, never crash the window
                self._problem = SCRIPT_NOT_SAVED
                return False
            self._mark("script_chosen")
            self._advance()
        elif self.status(step) == DONE or (step == TRY_IT and not self.setup_complete()):
            self._advance()
        elif step in (MICROPHONE, ACCESSIBILITY, INPUT_MONITORING):
            self._request(step)
        elif step == MODEL:
            if self._downloading():
                self._advance()   # the download carries on; the step stays open in the list
            elif self.download.view().state in (dl.IDLE, dl.FAILED, dl.CANCELLED):
                self.download.start()
        elif step == GLOBE_KEY:
            self.permissions.open_pane(PANE_KEYBOARD)
        self.refresh()
        return False

    def secondary(self) -> None:
        """The plain second button: on the Globe key step, open the Dictation settings, and on Hindi
        words the folder of a choice that could not be saved. When Sayso does not run, what helps
        with that."""
        problem = self._problem_here()
        if problem is not None and _second_button(problem):
            self._fix(problem.action)
        elif self.step == GLOBE_KEY and self._dictation is not False:
            self.permissions.open_pane(PANE_DICTATION)
        elif self.step == SCRIPT and self._problem:
            self._fix(errors.ACTION_OPEN_SETTINGS_FOLDER)

    def _request(self, step: str) -> None:
        if step == MICROPHONE:
            if self._mic == MIC_UNDETERMINED:
                self.permissions.request_mic(lambda granted: None)   # the poll sees the answer
            else:
                self.permissions.open_pane(PANE_MICROPHONE)
        elif step == ACCESSIBILITY:
            self._ask_and_open(step, self.permissions.prompt_accessibility, PANE_ACCESSIBILITY)
        elif step == INPUT_MONITORING:
            self._ask_and_open(step, self.permissions.request_input_monitoring, PANE_INPUT_MONITORING)

    def _ask_and_open(self, step: str, ask: Callable[[], object], pane: str) -> None:
        """Up to macOS 27.2 the first click asks, and the question macOS then shows leads to the list;
        later clicks open the list. From 27.3 on no question shows. Asking only puts Sayso behind the
        plus button of the pane, again after the person took it out of the list: so both, each time."""
        both, again = access.can_choose_apps(), step in self._requested
        self._requested.add(step)
        if both or not again:
            ask()
        if both or again:
            self.permissions.open_pane(pane)

    def cancel_download(self) -> None:
        if self.download is not None:
            self.download.cancel()

    # ---- what to show ------------------------------------------------------------------------

    def rows(self) -> list[StepRow]:
        done = {s: self.status(s) for s in self.steps()}
        if not self._engine_running():
            done[FINISHED] = TODO   # as its page says
        return [StepRow(s, title(s), status, s == self.step) for s, status in done.items()]

    def _try_lines(self) -> tuple[str, str]:
        keys = self.hotkey_words
        message = (f'Hold {keys} and say something, for example "{EXAMPLE}". Let go, and your '
                   f"words appear in the box below.")
        if self.hotkey_mode == "auto":
            detail = (f"Tap {keys} for hands-free mode, and tap again to finish. Press Esc to "
                      f"cancel.")
        elif self.hotkey_mode == "toggle":
            message = (f'Press {keys}, say something, for example "{EXAMPLE}", then press {keys} '
                       f"again. Your words appear in the box below.")
            detail = "Press Esc to cancel."
        else:
            detail = "Press Esc to cancel."
        return message, detail

    def view(self) -> StepView:
        step, status = self.step, self.status(self.step)
        order = self.steps()
        base = dict(step=step, number=order.index(step) + 1, total=len(order),
                    heading=heading(step), status=status, can_back=self.can_back(),
                    can_skip=self.can_skip())
        done_continue = dict(primary=CONTINUE)
        problem = self._problem_here()
        if problem is not None:
            words = problem.help.replace(errors.OPEN_GUIDE_TO_DOWNLOAD, "").rstrip()
            return StepView(**{**base, "heading": NOT_RUNNING, "status": TODO},
                            message=f"{problem.title}. {words}", primary=TRY_AGAIN,
                            secondary=_second_button(problem), shows_try_box=step == TRY_IT)
        if step == WELCOME:
            return StepView(**base, message=INTRO, detail=PRIVACY_LINE)
        if step == MICROPHONE:
            if status == DONE:
                return StepView(**base, message="Allowed.", **done_continue)
            message, button = {
                MIC_UNDETERMINED: ("So Sayso can hear you. Sayso opens the microphone only while "
                                   "you dictate or test it, so macOS shows its microphone "
                                   "indicator only then. Between dictations nothing is captured.",
                                   "Allow Microphone"),
                MIC_DENIED: ("Microphone access is off for Sayso. Turn it on in System Settings, "
                             "then come back here.", OPEN_SYSTEM_SETTINGS),
                MIC_RESTRICTED: ("This Mac does not allow Sayso to use the microphone. This is "
                                 "set by Screen Time or a device profile. Ask the person who "
                                 "manages this Mac.", OPEN_SYSTEM_SETTINGS),
            }[self._mic]
            return StepView(**base, message=message, primary=button)
        if step == ACCESSIBILITY:
            link = (LEARN_MORE, UNSIGNED_LINK)
            if status == DONE:
                return StepView(**base, message="Allowed.", detail=UNSIGNED_NOTE, link=link,
                                **done_continue)
            if self._ax == access.LIMITED:
                return StepView(**base, message=CHOSEN_APPS_ONLY, detail=ALLOWED_BEFORE,
                                link=(LEARN_MORE, SETUP_LINK), primary=OPEN_SYSTEM_SETTINGS)
            asked = step in self._requested
            button = OPEN_SYSTEM_SETTINGS if asked else f"Allow {access.setting_name()}"
            if not access.can_choose_apps():
                return StepView(**base, message=ACCESS_WAY, detail=UNSIGNED_NOTE, link=link,
                                primary=button)
            if asked:
                return StepView(**base, message=OVERRIDE_WAY, detail=STILL_MISSING,
                                link=(LEARN_MORE, SETUP_LINK), primary=button)
            return StepView(**base, message=OVERRIDE_WAY, detail=f"{IN_THE_LIST} {UNSIGNED_NOTE}",
                            link=link, primary=button)
        if step == INPUT_MONITORING:
            if status == DONE:
                return StepView(**base, message="Allowed.", **done_continue)
            button = (OPEN_SYSTEM_SETTINGS if step in self._requested
                      else "Allow Input Monitoring")
            # From macOS 27.3 on nobody may have put Sayso in the list yet (`_ask_and_open`).
            add = ", or add it with the plus button if it is not there" if access.can_choose_apps() else ""
            return StepView(**base, message="So Sayso can tell when you press your shortcut. "
                                            "Sayso never records or keeps what you type. Turn on "
                                            f"Sayso in the list{add}.",
                            detail="Your Mac may ask to quit and reopen Sayso. That is fine: "
                                   "the guide opens again when Sayso still needs something. If "
                                   "Sayso still shows as off, quit and reopen it yourself.",
                            link=(LEARN_MORE, UNSIGNED_LINK), primary=button)
        if step == MODEL:
            view = self.download.view()
            if view.state == dl.DONE:
                src = self.download.source
                return StepView(**base, message=("Included with this app."
                                                 if src.bundled() and not src.present()
                                                 else "Ready."), **done_continue)
            if view.state == dl.IDLE:
                size = dl.format_bytes(self.download.source.size_bytes)
                return StepView(**base, message=f"Download the speech model ({size}, one time). "
                                                + (MODEL_BESIDE_SERVER if self.on_server
                                                   else MODEL_OFFLINE), primary="Download")
            if view.state in (dl.FAILED, dl.CANCELLED):
                return StepView(**base, message=view.caption, primary="Try Again", progress=view)
            # Downloading: Continue moves on to the steps that do not need the model.
            return StepView(**base, message=view.caption, detail=WHILE_DOWNLOADING,
                            primary_enabled=self._next_step() != MODEL,
                            can_cancel=view.can_cancel, progress=view)
        if step == GLOBE_KEY:
            dictation = dict(detail={True: DICTATION_ON, None: DICTATION_UNREADABLE}
                             .get(self._dictation, ""),
                             secondary="" if self._dictation is False else OPEN_DICTATION_SETTINGS)
            if status == DONE:
                return StepView(**base, message='"Press Globe key to" is set to Do Nothing.',
                                **dictation, **done_continue)
            if self._globe_unreadable:
                message = GLOBE_UNREADABLE
            else:
                effect = GLOBE_EFFECTS.get(self._globe, "may open emoji or change the input "
                                                        "source")
                message = f"Your Globe key {effect}. {GLOBE_HOW}"
            return StepView(**base, message=message, primary=OPEN_KEYBOARD_SETTINGS, **dictation)
        if step == SCRIPT:
            return StepView(**base, message=SCRIPT_MESSAGE, detail=self._problem,
                            secondary=OPEN_SETTINGS_FOLDER if self._problem else "",
                            script_choice=self.script_choice)
        if step == TRY_IT:
            # A try of last week says nothing about a Sayso that does not run now.
            if not self.setup_complete():
                return StepView(**{**base, "status": TODO}, message=STEP_OPEN)
            if not self._engine_running():
                return StepView(**{**base, "status": TODO}, message=STARTING,
                                primary_enabled=False, shows_try_box=True)
            if status == DONE:
                return StepView(**base, message="It works. Sayso types the same way in any app.",
                                shows_try_box=True, **done_continue)
            message, detail = self._try_lines()
            return StepView(**base, message=message, detail=detail, primary_enabled=False,
                            shows_try_box=True)
        # FINISHED
        almost = {**base, "heading": ALMOST_READY, "status": TODO}
        if not self.finished():
            # Something was undone after the last step (a permission turned off): go to it.
            return StepView(**almost, message=STEP_OPEN)
        if not self._engine_running():
            # Right after Try Again too, where a second click must not be one on Done.
            return StepView(**almost, message=STARTING, primary=DONE_BUTTON, primary_enabled=False)
        return StepView(**base, message=f"Hold {self.hotkey_words} in any app and speak. Sayso "
                                        f"lives in the menu bar at the top of your screen.",
                        detail="To see these steps again, choose Setup Guide… from the Sayso "
                               "menu.",
                        primary=DONE_BUTTON)
