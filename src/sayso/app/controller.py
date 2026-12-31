"""The brain of the app, with no AppKit: it decides what each menu click does and when the engine
starts. The AppKit side (`ui.py`) implements `Shell` and calls `menu()`, `handle()` and `tick()`.

Threads. `handle` and `tick` run on the main thread. Anything slow (the setup check, the
microphone test) runs on a worker thread and comes back through `shell.on_main`."""
from __future__ import annotations

import dataclasses
import os
import threading
import time
from pathlib import Path
from typing import Callable, Protocol

from .. import config as config_module
from ..config import Config, SttCfg
from . import bar_model, errors, menu_model as mm, report, restart, settings
from .download import ModelDownload, source_for
from .engine import Engine, prepare_config
from .guide import ACCESSIBILITY, SCRIPT, TODO, FileStore, Guide, GuideStore
from .home.text import TAB_DICTIONARY
from .permissions import PANE_LOGIN_ITEMS, LoginItem, MacLoginItem, MacPermissions, Permissions
from .settings import TIER_BACKENDS, TIER_SMART, SmartHook
from ..session import (PASTE_BLANK, PASTE_BUSY, PASTE_CLOSING, PASTE_COPIED, PASTE_LIMITED,
                       PASTE_NOT_ALLOWED, PASTE_NOT_PASTED, PASTED, REMEMBERED)
from .. import keylayout, original as original_module, recorder, status
from .state import NEEDS_SETUP, READY, RESTARTING, STARTING, STOPPED, AppState

LOGIN_APPROVAL = ("To finish, turn on Sayso in System Settings > General > Login Items & "
                  "Extensions.")
OPEN_SYSTEM_SETTINGS = "Open System Settings"
STILL_STOPPING = "Sayso is still stopping. Wait a moment, then choose Try Again."
CANNOT_RESTART = "Sayso could not restart by itself. Choose Quit Sayso, then open it again."
MIC_IN_USE = "Sayso is using the microphone. To test it, hold your shortcut and say something."
NOTHING_TO_PASTE = "There is no dictation to paste yet."
NOTHING_TO_COPY = "There is no dictation to copy yet."
# These two follow Paste Last Transcript in the menu and Paste on a History row in the Sayso
# window alike, so they say what to do without naming either.
PASTE_FAILED = "Sayso could not paste. Click where the text should go, then try again."
PASTE_BUSY_TEXT = ("A dictation is in progress, so Sayso did not paste. Try again when it "
                   "finishes.")
PASTE_STOPPING = "Sayso is stopping, so it did not paste."
# No text field had the focus: the transcript is on the clipboard, as after a dictation.
PASTE_COPIED_TEXT = status.TEXT[status.COPIED_NO_FIELD]
# macOS would have dropped the paste: the transcript is on the clipboard too, and the message says
# why, as after a dictation.
PASTE_REFUSED = {PASTE_LIMITED: errors.PASTE_LIMITED, PASTE_NOT_ALLOWED: errors.PASTE_NOT_ALLOWED}
# Use Original (original.py). Copied says the same as a dictation that found no text field.
NOTHING_TO_USE = "There is no original to use yet."
ORIGINAL_IN_PLACE = "The original is already in place."
USE_ORIGINAL_FAILED = "Sayso could not use the original. Try again in a moment."
# Not "try again": once that dictation pastes, it is the last paste, and Use Original would put
# back its original instead of the one meant.
ORIGINAL_BUSY = "A dictation is in progress, so Sayso did not use the original."
# How long Use Original waits for the shortcut's keys to come up before it pastes, and how often it
# looks. Still held after that: it copies instead, so no Command-V meets a held key.
KEYS_UP_WAIT_S = 1.0
KEYS_UP_POLL_S = 0.01
# How often to look for the words of a Dictionary that Sayso could not read.
WORDS_LOOK_S = 1.0
ASK_S = 2.0   # how often the app asks for what a start is waiting for


class Shell(Protocol):
    """What the controller needs from the window system."""

    def on_main(self, fn: Callable[[], None]) -> None: ...
    def show_guide(self) -> None: ...
    def refresh_guide(self) -> None: ...
    def show_report(self, lines: list[report.ReportLine] | None) -> None:
        """Show the Check Setup window. None means "still checking"."""
        ...
    def show_mic_result(self, text: str | None) -> None:
        """Text under the Test Microphone button; None means the test is running."""
        ...
    def show_about(self, version: str, credits: str) -> None:
        """The standard About panel, with this version and credits text."""
        ...
    def alert(self, title: str, text: str, button: str = "") -> bool:
        """An alert. With `button`, it offers that action and Cancel, and returns True when the
        action was chosen; without it, a plain OK and False."""
        ...
    def open_folder(self, path: Path) -> None: ...
    def open_link(self, url: str) -> None:
        """Show a web page in the person's browser."""
        ...
    def show_home(self, tab: str = "") -> None:
        """Show the Sayso window (History, Dictionary, Styles, Settings), at `tab` when given."""
        ...
    def copy_text(self, text: str) -> None:
        """Put `text` on the clipboard."""
        ...
    def quit(self) -> None: ...


def paste_message(outcome: str) -> str | None:
    """What to tell the person after `Session.paste_text`; None when the text was pasted."""
    if outcome in PASTE_REFUSED:
        return errors.make_error(PASTE_REFUSED[outcome]).help
    return {PASTED: None, PASTE_BLANK: NOTHING_TO_PASTE, PASTE_BUSY: PASTE_BUSY_TEXT,
            PASTE_CLOSING: PASTE_STOPPING, PASTE_COPIED: PASTE_COPIED_TEXT}.get(outcome, PASTE_FAILED)


def use_original_message(outcome: str) -> str | None:
    """What to tell the person after `Session.use_original`; None when the original replaced the
    paste (the text in the app says so) or Sayso is stopping."""
    return {original_module.SWAPPED: None, PASTE_CLOSING: None,
            original_module.COPIED: PASTE_COPIED_TEXT,
            original_module.NO_ORIGINAL: NOTHING_TO_USE,
            original_module.SAME: ORIGINAL_IN_PLACE,
            PASTE_BUSY: ORIGINAL_BUSY}.get(outcome, USE_ORIGINAL_FAILED)


class AppController:
    def __init__(self, shell: Shell, *, state: AppState | None = None, engine: Engine | None = None,
                 permissions: Permissions | None = None, login: LoginItem | None = None,
                 smart: SmartHook | None = None, load_cfg: Callable[[], Config] = prepare_config,
                 run_async: Callable[[Callable[[], None]], None] | None = None,
                 guide_seen: Callable[[], bool] = settings.guide_seen,
                 mark_guide_seen: Callable[[], None] = settings.mark_guide_seen,
                 check_runner=report.run_setup_checks, mic_tester=report.test_microphone,
                 model_source: Callable[[Config], object] = source_for,
                 guide_store: GuideStore | None = None,
                 held_keys: Callable[[], int] | None = None,
                 reopen: Callable[[], restart.Helper] = restart.reopen,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.shell = shell
        self.state = state or AppState()
        self._load_cfg = load_cfg
        self.engine = engine or Engine(self.state, load_cfg=load_cfg)
        self.permissions = permissions or MacPermissions()
        self.login = login or MacLoginItem()
        self._run_async = run_async or (lambda fn: threading.Thread(
            target=fn, name="sayso-worker", daemon=True).start())
        self._guide_seen, self._mark_guide_seen = guide_seen, mark_guide_seen
        self._check_runner, self._mic_tester = check_runner, mic_tester
        self._model_source = model_source
        # What the person did in the setup guide, so a guide closed halfway carries on.
        self._guide_store = guide_store or FileStore(settings.guide_state_path())
        # (history file key, its last transcript, this run's last text when it was read),
        # filled on a worker; see _has_last_text.
        self._history_cache: tuple | None = None
        self._history_cache_pending = False
        # Use Original: whether one is under way (a second press waits for it), what the keys
        # held down are (inject.held_modifiers, read when asked), and whether its shortcut is
        # registered (a global_shortcut status, set by the shell's tick) for the Settings row.
        self._using_original = False
        self._held_keys = held_keys
        self._sleep, self._clock = sleep, clock
        self._reopen = reopen
        self._restart: restart.Restart | None = None   # since a click on Restart Sayso
        self.use_original_status = ""
        self._next_look = 0.0   # when to look for missing words (_look_for_words)
        self._next_ask = 0.0    # when to ask for permissions and the model again (_time_to_ask)
        self._missing = False   # a permission or the model, at the last tick (_brought)
        self._closed_at: int | None = None   # dictations at an early closing (guide_closed)
        self._settings_known = False   # they could be read once in this run
        self.cfg = self._read_cfg()
        self.engine.bar_shows = lambda: self.cfg.recording_bar.show != bar_model.SHOW_OFF
        # After the settings are read: the Smart hook finds its folder from them.
        self.smart = smart or self._default_smart()
        self._told = self.cfg   # the settings the guide goes by, see _tell_guide
        self._downloads: dict = {}   # by model, see _model_download
        self.guide = self._make_guide()
        try:   # so the first menu open already knows whether there is a transcript
            if self.cfg.history.enabled:
                self._refresh_history_cache(self._history_key())
        except Exception:  # noqa: BLE001 - the menu checks again when it opens
            pass

    # ---- set-up ------------------------------------------------------------------------------

    def _read_cfg(self) -> Config:
        try:
            cfg = self._load_cfg()
        except errors.ConfigError as exc:
            self.state.fail(errors.friendly_error(exc), engine_stopped=True)
            self._file_refused = True   # these are the defaults, not what the file says
            # Smart can be chosen now too. Its file belongs in the folder the settings name.
            return Config(stt=SttCfg(whispercpp_models_dir=settings.models_folder(
                config_module.DEFAULT_CONFIG_PATH)))
        from ..hotkey import describe_chord

        self._settings_known, self._file_refused = True, False
        self.state.set_hotkey_words(describe_chord(cfg.hotkey.chord))
        return cfg

    def _default_smart(self) -> SmartHook:
        from ..stt.models import models_dir
        from .smart import SmartModelHook

        # The folder follows the setting, so Smart's file sits beside the speech model.
        return SmartModelHook(lambda: models_dir(self.cfg.stt.whispercpp_models_dir),
                              run_async=self._run_async)

    def _model_download(self) -> ModelDownload | None:
        """The download of the model the guide's settings need, or None when they need none. There
        is one for each model in a run, so one that is under way goes on, also while the settings
        name another model."""
        source = self._model_source(self._told)
        if source is None:
            return None
        key = source.label, source.folder()
        if key in self._downloads:
            self._downloads[key].look_again()
        else:
            self._downloads[key] = ModelDownload(
                source, on_change=lambda: self.shell.on_main(self.shell.refresh_guide))
        return self._downloads[key]

    def _make_guide(self) -> Guide:
        """The one guide of this run, which the window shows."""
        return Guide(self.permissions, self._model_download(),
                     engine_running=lambda: self.engine.running and self.state.snapshot().phase == "ready",
                     dictation_count=self.state.dictation_count,
                     save_script=self.save_hindi_script, store=self._guide_store,
                     run_problem=self._run_problem,
                     settings_known=lambda: self._settings_known,
                     fix=lambda action: self.handle(mm.ACT_FIX_PREFIX + action, in_guide=True),
                     on_access=self.state.observe_access,
                     **self._guide_settings())

    def _guide_settings(self) -> dict:
        """What the guide shows of the settings."""
        from ..hotkey import chord_has_fn, describe_chord

        cfg = self._told
        return dict(hotkey_words=describe_chord(cfg.hotkey.chord), hotkey_mode=cfg.hotkey.mode,
                    uses_fn=chord_has_fn(cfg.hotkey.chord), script=cfg.refine.hindi_script,
                    on_server=cfg.stt.backend == "remote")

    def _tell_guide(self) -> None:
        """From now on the guide goes by the settings as they are. Never done while Sayso runs: a
        shortcut or a speech server chosen meanwhile works only after Sayso is opened again."""
        self._told = self.cfg
        self.guide.settings_read(self._model_download(), **self._guide_settings())

    def _read_settings_again(self) -> bool:
        """Right before a start, which reads them too: they may have changed since the last time,
        in Settings or in the file. True when Sayso can start with them."""
        self.cfg = self._read_cfg()
        if self.state.snapshot().error is not None:
            return False   # the file is no good; the guide goes on with what it knows
        self._tell_guide()
        return self.guide.setup_complete()

    def _run_problem(self) -> errors.FriendlyError | None:
        """Why Sayso does not run, for the guide. None while it starts or runs. A message about one
        dictation or the Dictionary stays in the menu when Sayso ends by itself, but it is not why."""
        snap = self.state.snapshot()
        if snap.phase != STOPPED:
            return None
        return snap.error if snap.error is not None and snap.error_stopped \
            else errors.make_error(errors.ENDED)

    def save_hindi_script(self, script: str) -> None:
        """How Hindi words are written, from the guide's Language display step or the Sayso window's
        Styles page: write the choice to config.toml and give it to the running session, which
        takes the `refine` settings live, so the next dictation follows it with no restart. Once
        saved, the guide's Language display step is done too, whichever page the choice came from."""
        settings.set_config_value(config_module.DEFAULT_CONFIG_PATH, "refine", "hindi_script",
                                  script)
        # Not re-read from disk, for the same reason as a tier switch.
        self.cfg = dataclasses.replace(self.cfg, refine=dataclasses.replace(
            self.cfg.refine, hindi_script=script))
        self.engine.apply_refine_backend(self.cfg)
        self.guide.script_saved(script)

    def launch(self) -> None:
        """Called once when the app is up. Starts listening when setup is done, and shows the
        guide while there is something left to do in it."""
        keylayout.keep()   # before the engine starts: its threads may not ask for the layout
        # With a mistake in the settings nothing can start. The menu says so, and the guide if it
        # is still open: on its first page, before it asks for anything.
        usable = self.state.snapshot().error is None
        if usable and self.guide.setup_complete():
            self.engine.start()
        elif usable:
            self.state.needs_setup()
        # Until the person closes it, even when macOS kept every permission (a reinstall): the
        # guide still has the Language display question and Try it to offer. With a mistake in the
        # settings too: on a new Mac nothing else would show. After that only when Sayso
        # cannot listen. A restart belongs to the setup (macOS offers one after Input Monitoring),
        # and without the guide only the small icon in the menu bar would say how to go on.
        waiting = self.state.snapshot().phase == NEEDS_SETUP
        if not self.guide.finished() and (waiting or not self._guide_seen()):
            self._show_guide()
        else:
            self._say_server_address()

    def _show_guide(self) -> None:
        self._closed_at = None   # an early closing is over: the next one says what the person wants
        self.shell.show_guide()

    def guide_closed(self) -> None:
        """The person closed the guide, clicked its last button or saw its last page with every
        step done. Quitting Sayso before that is none of these, so the guide opens again at the
        next start. Closing it while Sayso still needs something, or could not start, does not count
        yet: the guide comes back for that anyway, and after a restart its last steps are still to
        come. It does as soon as a dictation has worked (_count_early_closing)."""
        if self._guide_seen():
            return
        counts = self.guide.setup_complete() and self._run_problem() is None
        self._closed_at = None if counts else self.state.dictation_count()
        if counts:
            self._mark_guide_seen()

    def _count_early_closing(self) -> None:
        """Closed during the download of the speech model, say, with every other step done. Who
        dictates after that needs no guide at the next start. Closed before its question about
        Hindi words, it comes back for that."""
        if self._closed_at is not None and self.guide.status(SCRIPT) != TODO \
                and self.state.dictation_count() > self._closed_at:
            self._closed_at = None
            self._mark_guide_seen()

    def _server_address_error(self):
        """The error for a server address Sayso will not use, or None."""
        error = self.state.snapshot().error
        return error if error is not None and error.detail == errors.ServerAddress.__name__ else None

    def _say_server_address(self) -> None:
        """The menu only has room for a title. Nothing is heard until the address is right, so the
        sentence that says what to do is shown, at the start and on Try Again."""
        error = self._server_address_error()
        if error is not None:
            self.shell.alert("Sayso", error.help)

    # ---- the main-thread timer ---------------------------------------------------------------

    def tick(self) -> None:
        """About every 200 ms: keep the keyboard layout for the engine's threads, copy the session
        state to the icon, notice a microphone that macOS does not let go of, start the engine when
        the guide has just finished or brought what a start was missing, and look for the words of a
        Dictionary that Sayso could not read."""
        keylayout.keep()
        self.state.observe_session(self.engine.session_state())
        self.state.observe_microphone(recorder.stuck(), recorder.heard_at())
        snap = self.state.snapshot()
        try:
            if self._brought(snap):
                self.retry()
            elif snap.phase == NEEDS_SETUP and snap.error is None:
                self._start_when_complete()
        except Exception as exc:  # noqa: BLE001 - after an error macOS calls the timer no more
            self.state.fail(exc, engine_stopped=True)
        self._count_early_closing()
        if snap.phase == READY and self.engine.waits_for_words:
            self._look_for_words()

    def _brought(self, snap) -> bool:
        """After a start that failed for want of a permission or the speech model: whether that was
        missing at the last tick and is there now, whichever way the guide was opened. Once for
        each time, so a start that fails again is not tried for ever."""
        waits = (snap.error is not None and snap.error.action == errors.ACTION_OPEN_GUIDE
                 and not self.engine.running)
        if waits and self._time_to_ask():   # nobody else looks while the guide's window is closed
            self.guide.look_again(self._model_download())
        before, self._missing = self._missing, waits and not self.guide.setup_complete()
        if waits and before and not self._missing:
            return True
        if (waits and not snap.error_stopped and snap.error.kind in errors.CANNOT_PASTE
                and self.guide.status(ACCESSIBILITY) != TODO):
            # Sayso may paste again, and it ended for another reason: the menu must not name this one.
            self.state.clear_error(snap.error.kind)
        return False

    def _time_to_ask(self) -> bool:
        """The permissions and the model are asked for every ASK_S and not at every tick. Each
        question is work for macOS, and Sayso can wait all day for somebody to answer. The open
        guide asks by itself, once a second."""
        now = self._clock()
        if now < self._next_ask:
            return False
        self._next_ask = now + ASK_S
        return True

    def _start_when_complete(self) -> None:
        """During the setup: start Sayso as soon as nothing is missing any more."""
        if self.cfg is not self._told:   # a click in Settings: another model may be needed now
            self._tell_guide()
        if self._time_to_ask():
            self.guide.refresh()
        if self.guide.setup_complete() and self._read_settings_again():
            self.engine.start()

    def _look_for_words(self) -> None:
        """On a worker, one look at a time, WORDS_LOOK_S apart. Nothing tells Sayso that the file
        is right again, and the Dictionary page may never be opened."""
        if self._clock() < self._next_look:
            return
        self._next_look = float("inf")   # until this look is over

        def over() -> None:
            self._next_look = self._clock() + WORDS_LOOK_S

        def work() -> None:
            try:
                self.engine.look_for_words()
            finally:
                over()

        try:
            self._run_async(work)
        except Exception:  # noqa: BLE001 - no worker now; a later tick tries again
            over()

    # ---- the menu ----------------------------------------------------------------------------

    def menu(self) -> list[mm.MenuItem]:
        self.guide.refresh()
        return mm.build_menu(self.state.snapshot(), self.cfg, smart_present=self.smart.present(),
                             login_status=self.login.status(),
                             setup_complete=self.guide.setup_complete(),
                             smart_view=self.smart.view(), last=self._last_state())

    # ---- the last transcript -----------------------------------------------------------------
    #
    # One rule with history on or off: the newest good dictation whose text is not blank. With
    # history on it comes from the history file (so it survives a restart, and `sayso wipe`
    # clears it); with history off, from this run's memory only, up to the next wipe. The file is
    # never read on the main thread: the menu uses a cached answer, refreshed on a worker when the
    # file changes, and Copy and Paste read it again on a worker before they act.

    def _history_mark(self) -> int | None:
        from ..history import History

        return History(self.cfg.history.path, True).mark()

    def _history_key(self) -> tuple[int, int, int | None] | None:
        """The history file's size and mtime and `History.mark`, or None when there is no file (a
        stat of each, no read)."""
        try:
            st = self.cfg.history.path.stat()
        except FileNotFoundError:
            return None
        return (st.st_size, st.st_mtime_ns, self._history_mark())

    def _read_history_text(self) -> str:
        return self._read_history_last()[0]

    def _read_history_last(self) -> tuple[str, str, bool, bool]:
        """The newest good dictation in the history file whose text is not blank: its text, its
        words before clean-up ("" when the record has none), as History shows them, whether it
        wrote its Hindi words in Roman script (history.wrote_roman), and whether the microphone
        was interrupted in it (status.interrupted)."""
        from ..history import History, wrote_roman

        rec = History(self.cfg.history.path, True).last_ok(with_text=True)
        if not rec:
            return "", "", False, False
        raw = rec.get("raw")
        return (rec["refined"], (raw.strip() if isinstance(raw, str) else ""), wrote_roman(rec),
                status.interrupted(rec))

    def _refresh_history_cache(self, key: tuple[int, int, int | None] | None) -> None:
        cache = self._history_cache
        if (cache is not None and cache[0] == key) or self._history_cache_pending:
            return
        self._history_cache_pending = True

        def work() -> None:
            # Memory first: a dictation recorded after this point is newer than the read.
            seen = self.state.snapshot().last_text
            try:
                text = self._read_history_text() if key is not None else ""
            except Exception:  # noqa: BLE001 - an unreadable file means nothing to offer
                text = ""
            self._history_cache = (key, text, seen)
            self._history_cache_pending = False

        try:
            self._run_async(work)
        except Exception:  # noqa: BLE001 - no worker now; the next menu open tries again
            self._history_cache_pending = False
            raise

    def _has_last_text(self) -> bool:
        """Whether Copy and Paste would find a transcript: the same rule as the click path.
        With history on that is the file's answer. This run's newest text counts only when it
        arrived after the cached read: the session writes a record to the file before the
        state sees it, so the file already holds that text and the next read will find it."""
        snap_text = self._text_in_memory()
        if not self.cfg.history.enabled:
            return bool(snap_text.strip())
        key = self._history_key()
        if key is None:   # no history file, or wiped: nothing, whatever memory holds
            self._history_cache = (None, "", snap_text)
            return False
        if self._unsaved_text():
            return True
        self._refresh_history_cache(key)   # on a worker; it lands for a later menu open
        cache = self._history_cache
        wiped = cache is not None and cache[0] is not None and cache[0][2] != key[2]
        if cache is None or wiped or (snap_text.strip() and snap_text != cache[2]):
            return bool(snap_text.strip())
        return bool(cache[1])

    def _text_in_memory(self) -> str:
        """This run's last good dictation, or "" when the history started anew since
        (`History.mark`): `sayso wipe` runs in another process and cannot clear this memory."""
        snap = self.state.snapshot()
        return snap.last_text if snap.last_text_mark == self._history_mark() else ""

    def _unsaved_text(self) -> str:
        """The text in memory when history is on but has no line for it (the write failed, or
        history was off then), else "". The history file ends with an older one. No file at all
        may mean that someone deleted it: nothing then."""
        if (self.state.snapshot().last_text_unsaved and self.cfg.history.enabled
                and self._history_key() is not None):
            return self._text_in_memory()
        return ""

    def _last_state(self) -> mm.LastTranscript:
        """Runs on every menu open, so never reads the history file here. Any problem greys
        the items out; the menu must always open."""
        try:
            if not self._has_last_text():
                return mm.LastTranscript()
            session = getattr(self.engine, "session", None)
            if session is None or self.state.snapshot().phase != "ready":
                paste = mm.PASTE_NOT_RUNNING_TIP
            elif self.engine.session_state() != "IDLE":
                paste = mm.PASTE_BUSY_TIP
            else:
                paste = ""
        except Exception:  # noqa: BLE001
            return mm.LastTranscript()
        return mm.LastTranscript(copy_why_not="", paste_why_not=paste)

    def last_transcript(self) -> str:
        """The text of the last good dictation, or "". Reads the history file when history is
        on, so call it on a worker."""
        return self.last_dictation()[0]

    def last_dictation(self) -> tuple[str, str, bool, bool | None]:
        """The last good dictation's text, its words before clean-up, whether it wrote its Hindi
        words in Roman script and whether the microphone was interrupted in it, or ("", "",
        False, None). The words before clean-up, and the last, come from the history file only:
        with history off, or for a dictation with no line in the file, this run keeps no copy of
        them here (the session's Use Original keeps its last paste's, and the state what is true
        of it), so the last is None then. Reads the history file when history is on, so call it
        on a worker."""
        roman, interrupted = False, None
        if unsaved := self._unsaved_text():
            text, original = unsaved, ""
        elif self.cfg.history.enabled:
            text, original, roman, interrupted = self._read_history_last()
        else:
            text, original = self._text_in_memory(), ""
        if not (isinstance(text, str) and text.strip()):
            return "", "", False, None
        return text, (original if isinstance(original, str) else ""), roman, interrupted

    def _copy_last(self) -> None:
        def work() -> None:
            try:
                text = self.last_transcript()
            except Exception:  # noqa: BLE001 - an unreadable file means nothing to copy
                text = ""
            if text:
                self.shell.on_main(lambda: self.shell.copy_text(text))   # NSPasteboard: main
            else:
                self.shell.on_main(lambda: self.shell.alert("Sayso", NOTHING_TO_COPY))

        self._run_async(work)

    def _paste_last(self) -> None:
        """Paste into the app in front through the session's own paste path (its paste lock,
        never after it closes, never during a dictation). On a worker: the paste waits for the
        target app to read the clipboard, and the menu bar must not freeze. With history on it
        hands the session the words before clean-up too, as History's Paste does, so Use
        Original has that dictation's original, also after a restart."""
        session = getattr(self.engine, "session", None)
        paste_text = getattr(session, "paste_text", None)
        if paste_text is None:
            return   # the item was greyed out; the engine stopped since
        convert = getattr(session, "roman_original", None)

        def work() -> None:
            try:
                text, original, roman, interrupted = self.last_dictation()
                if roman and original and convert is not None:
                    # As History's Paste hands it: the original as Use Original puts it back.
                    original = convert(original)
                outcome = paste_text(text, original or None) if text else PASTE_BLANK
                if outcome in REMEMBERED and original:
                    # Use Original goes back to these words before clean-up now: what is true of
                    # their dictation. Without them (no history, or a record with none) the session
                    # keeps the last paste's own when the text is the same: so does the state.
                    self.state.observe_paste_again(bool(interrupted))
            except Exception:  # noqa: BLE001 - a worker must end in a message
                outcome = PASTE_NOT_PASTED
            message = paste_message(outcome)
            if message:
                self.shell.on_main(lambda: self.shell.alert("Sayso", message))

        self._run_async(work)

    # ---- Use Original ------------------------------------------------------------------------

    def shortcut_wanted(self) -> str:
        """The Use Original shortcut the shell should register now: the setting while Sayso is
        ready to act on it, else none, so its keys reach the app in front while Sayso could not
        do anything with them. A setting that cannot be used, or that is also the dictation
        shortcut (as saved, or as the running dictation listens for it), is none too: only this
        shortcut is off, dictation goes on, and its Settings row says why. A change in the Sayso
        window applies at the next tick."""
        if self.state.snapshot().phase != "ready" or getattr(self.engine, "session", None) is None:
            return ""
        chord = self.cfg.hotkey.use_original
        running = getattr(getattr(self.engine, "cfg", None), "hotkey", None)
        for dictation in (self.cfg.hotkey.chord, getattr(running, "chord", "")):
            if original_module.shortcut_issue(chord, dictation):
                return ""
        return chord

    def use_original(self) -> None:
        """The Use Original shortcut or the recording bar's Use Original button (main thread):
        the words before clean-up in place of the last paste, or on the clipboard when Sayso
        cannot see that paste where it left it (original.py). On a worker, one at a time, after
        the shortcut's keys come up. The bar and the status line show what came of it; nothing
        of the text is logged."""
        session = getattr(self.engine, "session", None)
        use = getattr(session, "use_original", None)
        if use is None or self.state.snapshot().phase != "ready" or self._using_original:
            return
        self._using_original = True

        def work() -> None:
            try:
                used = use(in_place=self._keys_up())
            except Exception:  # noqa: BLE001 - a worker must end in a message
                used = original_module.Used(original_module.FAILED)
            finally:
                self._using_original = False
            self.state.observe_use_original(used.outcome, used.words,
                                            use_original_message(used.outcome) or "")

        try:
            self._run_async(work)
        except Exception:
            self._using_original = False
            raise

    def _keys_up(self) -> bool:
        """True once no modifier key is held (at once for a click), False when one still is
        after KEYS_UP_WAIT_S: then Use Original only copies."""
        if self._held_keys is None:
            from .. import inject

            read = inject.held_modifiers   # looked up now, so a test's stand-in is the one used
        else:
            read = self._held_keys
        deadline = self._clock() + KEYS_UP_WAIT_S
        while read():
            if self._clock() >= deadline:
                return False
            self._sleep(KEYS_UP_POLL_S)
        return True

    # ---- sound effects -----------------------------------------------------------------------

    def _toggle_sounds(self) -> None:
        on = not self.cfg.audio.sound_effects
        settings.set_config_value(config_module.DEFAULT_CONFIG_PATH, "audio", "sound_effects", on)
        # Not re-read from disk, for the same reason as a tier switch.
        self.cfg = dataclasses.replace(self.cfg, audio=dataclasses.replace(
            self.cfg.audio, sound_effects=on))
        self.engine.apply_sounds(self.cfg)   # the running session follows at once

    # ---- the recording bar --------------------------------------------------------------------
    #
    # The controller only keeps the setting; the shell reads `self.cfg.recording_bar` on its tick
    # and builds, changes or removes the bar to match.

    def _keep_bar_value(self, key: str, value: str) -> None:
        # Not re-read from disk, for the same reason as a tier switch.
        self.cfg = dataclasses.replace(self.cfg, recording_bar=dataclasses.replace(
            self.cfg.recording_bar, **{key: value}))

    def _choose_bar(self, show: str) -> None:
        if show in bar_model.SHOW_CHOICES and show != self.cfg.recording_bar.show:
            settings.set_config_value(config_module.DEFAULT_CONFIG_PATH, "recording_bar", "show",
                                      show)
            self._keep_bar_value("show", show)

    def set_bar_position(self, edge: str) -> None:
        """The bar was dragged to an edge (main thread). Remembered in config.toml."""
        if edge not in bar_model.EDGES or edge == self.cfg.recording_bar.position:
            return
        try:
            settings.set_config_value(config_module.DEFAULT_CONFIG_PATH, "recording_bar",
                                      "position", edge)
        except (OSError, ValueError):
            pass   # an unwritable or unreadable settings file: the place still holds, this run
        self._keep_bar_value("position", edge)

    def handle(self, action: str, *, in_guide: bool = False) -> None:
        """What a click does. `in_guide`: on a button of the setup guide's own page."""
        try:
            self._handle(action, in_guide)
        except Exception as exc:  # noqa: BLE001 - a click must never crash the app
            self.shell.alert("Sayso", errors.friendly_error(exc).help)

    def _handle(self, action: str, in_guide: bool = False) -> None:
        if action.startswith(mm.ACT_TIER):
            self._choose_tier(action[len(mm.ACT_TIER):])
        elif action == mm.ACT_SMART_CANCEL:
            self.smart.cancel()
        elif action == mm.ACT_COPY_LAST:
            self._copy_last()
        elif action == mm.ACT_PASTE_LAST:
            self._paste_last()
        elif action == mm.ACT_SOUNDS:
            self._toggle_sounds()
        elif action.startswith(mm.ACT_BAR):
            self._choose_bar(action[len(mm.ACT_BAR):])
        elif action == mm.ACT_LOGIN:
            self._toggle_login()
        elif action == mm.ACT_CHECK_SETUP:
            self.check_setup()
        elif action == mm.ACT_OPEN_SETTINGS:
            folder = settings.settings_dir()
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError:   # it cannot be made: show the place where it would be
                while not os.path.isdir(folder):
                    folder = folder.parent
            self.shell.open_folder(folder)
        elif action == mm.ACT_HOME:
            self.shell.show_home()
        elif action == mm.ACT_ABOUT:
            self.shell.show_about(mm.about_version(), mm.about_credits())
        elif action == mm.ACT_DOWNLOAD_PAGE:
            self.shell.open_link(mm.DOWNLOAD_PAGE)
        elif action == mm.ACT_GUIDE or action == mm.ACT_FIX_PREFIX + errors.ACTION_OPEN_GUIDE:
            if action != mm.ACT_GUIDE and not self.engine.running:
                self.retry()   # so the guide sees what is missing, and Sayso starts once it is there
            self._show_guide()
        elif action == mm.ACT_RETRY or action == mm.ACT_FIX_PREFIX + errors.ACTION_RETRY:
            self.retry(in_guide)
        elif action == mm.ACT_FIX_PREFIX + errors.ACTION_CHECK_SETUP:
            self.check_setup()
        elif action == mm.ACT_FIX_PREFIX + errors.ACTION_OPEN_SETTINGS_FOLDER:
            self._handle(mm.ACT_OPEN_SETTINGS)
        elif action == mm.ACT_FIX_PREFIX + errors.ACTION_OPEN_DICTIONARY:
            self.shell.show_home(TAB_DICTIONARY)
        elif action == mm.ACT_FIX_PREFIX + errors.ACTION_RESTART:
            self.restart()
        elif action == mm.ACT_QUIT:
            self.quit()

    def retry(self, in_guide: bool = False) -> None:
        """Try Again. While Sayso runs, only a dictation failed: there is nothing to start, and the
        next press tries again. The guide opens when that would fail too, because a permission was
        taken away or the speech model is gone. The settings file is not read: the running session
        would not follow it, and the window would show settings that do not run. `in_guide`: its
        page has this button only where it says what is wrong, so no alert says it on top."""
        if self.engine.running and self.state.snapshot().phase in (STARTING, READY):
            self.state.clear_error()
            self.guide.clear_problem()
            self.guide.look_again(self._model_download())
            if not self.guide.setup_complete():
                self._show_guide()
            return
        self.guide.clear_problem()
        self.state.clear_error()   # the next line puts it back while the file has a mistake
        if self._read_settings_again():
            if not self.engine.start():
                self.shell.alert("Sayso", STILL_STOPPING)
        elif self.state.snapshot().error is not None:   # still broken; the menu keeps saying so
            if not in_guide:
                self._say_server_address()
        else:
            self.state.needs_setup()
            self._show_guide()

    def quit(self) -> None:
        """Stop on a worker: closing the microphone and waiting for a dictation in flight can take
        seconds, and the main thread has to keep the menu bar alive meanwhile."""
        if self._restart is not None:
            self._restart.call_off()
        self._run_async(self._end)

    def _end(self) -> None:
        try:
            self.engine.stop()
        finally:
            self.shell.on_main(self.shell.quit)

    def restart(self) -> None:
        """Restart Sayso was clicked. Nothing else may call this: Sayso never restarts by itself. A
        dictation that is still being transcribed is finished first (`Restart.get_ready`). When that
        fails, Sayso stays, and the menu and the recording bar say why. So it is when one has failed
        right before the click. After a wait in vain, the next click leaves the dictation out."""
        if self._restart is not None or self.state.failed_just_now():
            return   # clicked twice, or too soon to know
        self._restart = begun = restart.Restart(self.engine.session, self.cfg, self.state,
                                                self._reopen)
        self.state.restarting(True)

        def work() -> None:
            try:
                ready = begun.get_ready()
            except restart.NotNow:
                self.shell.on_main(self._no_restart)
                return
            except Exception:  # noqa: BLE001 - nothing has ended yet: all goes on as before
                self.shell.on_main(self._cannot_restart)
                return
            if ready:
                self._end()

        try:
            self._run_async(work)
        except Exception:  # noqa: BLE001 - no thread for it
            self._cannot_restart()

    def _no_restart(self) -> None:
        self._restart = None
        self.state.restarting(False)

    def _cannot_restart(self) -> None:
        self._no_restart()
        self.shell.alert("Sayso", CANNOT_RESTART)

    # ---- clean-up tier -----------------------------------------------------------------------

    def _choose_tier(self, tier: str) -> None:
        if tier == TIER_SMART:
            self._check_smart_can_be_saved()
            # The hook downloads the model if it is missing, checks that llama.cpp runs, and calls
            # back (from any thread) when Smart may be switched on.
            self.smart.select(lambda: self.shell.on_main(self._smart_ready),
                              lambda text: self.shell.on_main(
                                  lambda: self.shell.alert("Polished Clean-up", text)))
            return
        self._apply_tier(tier)

    def _check_smart_can_be_saved(self) -> None:
        """What `_smart_ready` writes at the end, checked before the download starts: a settings
        file that cannot take it says so now, not after 400 MB."""
        path = config_module.DEFAULT_CONFIG_PATH
        if self._file_may_differ(TIER_SMART):
            settings.set_config_value(path, "refine", "backend", TIER_BACKENDS[TIER_SMART],
                                      only_check=True)
        if self._cleanup_may_be_off():
            settings.set_config_value(path, "refine", "strength", config_module.CLEANUP_POLISHED,
                                      only_check=True)

    def _file_may_differ(self, tier: str) -> bool:
        """Another tier runs, or the file may say something else although this one does: it still
        says Ollama, or it is refused and the defaults stand in for it."""
        return (self._file_refused or self.cfg.ollama_removed
                or settings.tier_of(self.cfg.refine.backend) != tier)

    def _apply_tier(self, tier: str) -> None:
        if tier not in settings.TIERS:
            return
        backend = TIER_BACKENDS[tier]
        if tier != TIER_SMART:
            self.smart.unwant()   # a Smart download still running must not flip back at its end
        if self._file_may_differ(tier):
            settings.set_config_value(config_module.DEFAULT_CONFIG_PATH, "refine", "backend",
                                      backend)
            # Not re-read from disk: a misspelled setting elsewhere in the file must not turn a
            # tier switch into an error while dictation is running.
            self.cfg = dataclasses.replace(self.cfg, ollama_removed=False, refine=dataclasses.replace(
                self.cfg.refine, backend=backend))
            self.cleanup_on(tier, apply=False)
            self.engine.apply_refine_backend(self.cfg)
        else:
            self.cleanup_on(tier)

    def _cleanup_may_be_off(self) -> bool:
        """Clean-up is off, or the settings file is refused, so that nobody here knows what it says
        about that. The half of a choice that is left out then shows up once the file is mended."""
        return self._file_refused or self.cfg.refine.strength == config_module.CLEANUP_OFF

    def cleanup_on(self, tier: str, *, apply: bool = True) -> None:
        """Choosing a tier turns clean-up back on when the Sayso window turned it off
        (refine.strength = "off"), writing the strength that tier gives: "basic" is light, "smart"
        and a server of the person's own are polished. Clean-up that is on is left as it is, and
        the file is not touched, unless the file is refused. With `apply`, a change reaches the
        running session."""
        if not self._cleanup_may_be_off():
            return
        wanted = (config_module.CLEANUP_LIGHT if tier == settings.TIER_BASIC
                  else config_module.CLEANUP_POLISHED)
        settings.set_config_value(config_module.DEFAULT_CONFIG_PATH, "refine", "strength", wanted)
        self.cfg = dataclasses.replace(self.cfg, refine=dataclasses.replace(
            self.cfg.refine, strength=wanted))
        if apply:
            self.engine.apply_refine_backend(self.cfg)

    def _smart_ready(self) -> None:
        """The Smart model is on disk and llama.cpp runs: switch to it, on the main thread, if
        the user still wants it (`claim()`; a Basic pick handled before this wins)."""
        if not self.smart.claim():
            return
        try:
            if not self._file_may_differ(TIER_SMART):
                # The config already says smart (set by hand, or the model was removed and
                # fetched again): nothing to write, and nothing the refiner is built from
                # changed, so the rebuild is asked for. The new refiner is warmed up, and a
                # remembered "no model" failure does not linger.
                self.cleanup_on(TIER_SMART, apply=False)
                self.engine.apply_refine_backend(self.cfg, rebuild=True)
            else:
                self._apply_tier(TIER_SMART)
        except Exception as exc:  # noqa: BLE001 - called from a callback, not from handle()
            self.shell.alert("Polished Clean-up", errors.friendly_error(exc).help)

    # ---- open at login -----------------------------------------------------------------------

    def _toggle_login(self) -> None:
        turn_on = self.login.status() != mm.LOGIN_ON
        result = self.login.set_enabled(turn_on)
        if not result.ok:
            self.shell.alert("Open at Login", result.message)
        elif self.login.status() == mm.LOGIN_NEEDS_APPROVAL:
            if self.shell.alert("Open at Login", LOGIN_APPROVAL, button=OPEN_SYSTEM_SETTINGS):
                self.permissions.open_pane(PANE_LOGIN_ITEMS)

    # ---- check setup -------------------------------------------------------------------------

    def check_setup(self) -> None:
        self.shell.show_report(None)
        cfg, last = self.cfg, self.state.snapshot().last_problem
        address, stuck = self._server_address_error(), self._stuck_help()

        def work() -> None:
            try:
                lines = self._check_runner(cfg, "" if address else last)
            except Exception as exc:  # noqa: BLE001
                lines = [report.ReportLine("Check Setup", report.ATTENTION,
                                           errors.friendly_error(exc).help)]
            if address is not None:
                label = "Speech server" if "speech" in address.title else "Clean-up server"
                lines = [report.ReportLine(label, report.ATTENTION, address.help), *lines]
            if stuck:
                lines = report.with_stuck_microphone(lines, stuck)
            self.shell.on_main(lambda: self.shell.show_report(lines))

        self._run_async(work)

    def _stuck_help(self) -> str:
        """What to do about a microphone that macOS does not let go of, or "" when it does."""
        stuck = self.state.snapshot().stuck
        # While Sayso isn't ready the menu says something else, and has no Restart Sayso.
        return stuck.help if stuck is not None else report.MIC_STUCK if recorder.stuck() else ""

    def no_mic_test(self) -> str:
        """Why Test Microphone can't be used now, or ""."""
        # Ready: the session may open the microphone at any moment; a second stream would compete.
        # Else the test asks the microphone itself. It waits a little for an end that may only be
        # slow, as a press does.
        if self.state.snapshot().phase not in (READY, RESTARTING):
            return ""
        return self._stuck_help() or MIC_IN_USE

    def test_microphone(self) -> None:
        """Only reached from the Test Microphone button."""
        why_not = self.no_mic_test()
        if why_not:
            self.shell.show_mic_result(why_not)
            return
        self.shell.show_mic_result(None)

        def work() -> None:
            text = self._mic_tester(sample_rate=self.cfg.audio.sample_rate)
            self.shell.on_main(lambda: self.shell.show_mic_result(text))

        self._run_async(work)
