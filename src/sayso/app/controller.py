"""The brain of the app, with no AppKit: it decides what each menu click does and when the engine
starts. The AppKit side (`ui.py`) implements `Shell` and calls `menu()`, `handle()` and `tick()`.

Threads. `handle` and `tick` run on the main thread. Anything slow (the setup check, the
microphone test) runs on a worker thread and comes back through `shell.on_main`."""
from __future__ import annotations

import dataclasses
import threading
from pathlib import Path
from typing import Callable, Protocol

from .. import config as config_module, fixcounts
from ..config import Config
from . import errors, menu_model as mm, report, settings
from .download import ModelDownload, source_for
from .engine import Engine, prepare_config
from .guide import Guide
from .permissions import LoginItem, MacLoginItem, MacPermissions, Permissions
from .settings import TIER_BACKENDS, TIER_SMART, SmartHook
from .state import NEEDS_SETUP, AppState


RESET_BUSY = ("Could not reset the counts. Another Sayso process is writing them. Try again in a "
              "moment.")


class Shell(Protocol):
    """What the controller needs from the window system."""

    def on_main(self, fn: Callable[[], None]) -> None: ...
    def show_guide(self) -> None: ...
    def refresh_guide(self) -> None: ...
    def show_report(self, lines: list[report.ReportLine] | None) -> None:
        """Show the Check setup window. None means "still checking"."""
        ...
    def show_mic_result(self, text: str | None) -> None:
        """Text under the Test microphone button; None means the test is running."""
        ...
    def show_about(self, title: str, body: str) -> None: ...
    def alert(self, title: str, text: str) -> None: ...
    def open_folder(self, path: Path) -> None: ...
    def quit(self) -> None: ...


class AppController:
    def __init__(self, shell: Shell, *, state: AppState | None = None, engine: Engine | None = None,
                 permissions: Permissions | None = None, login: LoginItem | None = None,
                 smart: SmartHook | None = None, load_cfg: Callable[[], Config] = prepare_config,
                 run_async: Callable[[Callable[[], None]], None] | None = None,
                 guide_seen: Callable[[], bool] = settings.guide_seen,
                 mark_guide_seen: Callable[[], None] = settings.mark_guide_seen,
                 check_runner=report.run_setup_checks, mic_tester=report.test_microphone,
                 model_source: Callable[[Config], object] = source_for,
                 fix_counts: Callable[[Config], fixcounts.FixCounts] = fixcounts.for_config) -> None:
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
        self._fix_counts = fix_counts
        self.cfg = self._read_cfg()
        # After the settings are read: the Smart hook finds its folder from them.
        self.smart = smart or self._default_smart()
        self.guide = self._make_guide()

    # ---- set-up ------------------------------------------------------------------------------

    def _read_cfg(self) -> Config:
        try:
            cfg = self._load_cfg()
        except errors.ConfigError as exc:
            self.state.fail(errors.friendly_error(exc), engine_stopped=True)
            return Config()
        from ..hotkey import describe_chord

        self.state.set_hotkey_words(describe_chord(cfg.hotkey.chord))
        return cfg

    def _default_smart(self) -> SmartHook:
        from ..stt.models import models_dir
        from .smart import SmartModelHook

        # The folder follows the setting, so Smart's file sits beside the speech model.
        return SmartModelHook(lambda: models_dir(self.cfg.stt.whispercpp_models_dir),
                              run_async=self._run_async)

    def _make_guide(self) -> Guide:
        from ..hotkey import describe_chord

        source = self._model_source(self.cfg)
        download = ModelDownload(source, on_change=lambda: self.shell.on_main(self.shell.refresh_guide)) \
            if source is not None else None
        return Guide(self.permissions, download, hotkey_words=describe_chord(self.cfg.hotkey.chord),
                     engine_running=lambda: self.engine.running and self.state.snapshot().phase == "ready")

    def launch(self) -> None:
        """Called once when the app is up. Starts listening when setup is done, otherwise shows the
        guide the first time and waits."""
        if self.state.snapshot().error is None and self.guide.setup_complete():
            self.engine.start()
        elif self.state.snapshot().error is None:
            self.state.needs_setup()
        if not self._guide_seen() and not self.guide.setup_complete():
            self._mark_guide_seen()
            self.shell.show_guide()

    # ---- the main-thread timer ---------------------------------------------------------------

    def tick(self) -> None:
        """About every 200 ms: copy the session state to the icon, and start the engine when the
        guide has just finished."""
        self.state.observe_session(self.engine.session_state())
        snap = self.state.snapshot()
        if snap.phase == NEEDS_SETUP and snap.error is None:
            self.guide.refresh()
            if self.guide.setup_complete():
                self.engine.start()

    # ---- the menu ----------------------------------------------------------------------------

    def menu(self) -> list[mm.MenuItem]:
        self.guide.refresh()
        return mm.build_menu(self.state.snapshot(), self.cfg, smart_present=self.smart.present(),
                             login_status=self.login.status(),
                             setup_complete=self.guide.setup_complete(),
                             smart_view=self.smart.view(), fix_line=self._fix_line())

    def _fix_line(self) -> str | None:
        """Read on each menu open: a small file, and the engine may have counted since. Any
        problem reading it hides the line; the menu must always open."""
        if not self.cfg.history.enabled:
            return None
        try:
            return fixcounts.week_line(self._fix_counts(self.cfg).this_week())
        except Exception:  # noqa: BLE001
            return None

    def _reset_fix_counts(self) -> None:
        """On a worker: the reset may wait up to fixcounts.RESET_LOCK_WAIT_S for another Sayso
        process, and the menu bar must not freeze meanwhile."""
        counts = self._fix_counts(self.cfg)

        def work() -> None:
            try:
                counts.reset()
            except TimeoutError:   # another Sayso process held the lock
                self.shell.on_main(lambda: self.shell.alert("Sayso", RESET_BUSY))
            except OSError as exc:   # a disk problem: say what it was
                text = f"Could not reset the counts: {exc.strerror or exc}"
                self.shell.on_main(lambda: self.shell.alert("Sayso", text))
            except Exception as exc:  # noqa: BLE001 - a worker must end in a message
                help_text = errors.friendly_error(exc).help
                self.shell.on_main(lambda: self.shell.alert("Sayso", help_text))

        self._run_async(work)

    def handle(self, action: str) -> None:
        try:
            self._handle(action)
        except Exception as exc:  # noqa: BLE001 - a click must never crash the app
            self.shell.alert("Sayso", errors.friendly_error(exc).help)

    def _handle(self, action: str) -> None:
        if action.startswith(mm.ACT_TIER):
            self._choose_tier(action[len(mm.ACT_TIER):])
        elif action == mm.ACT_SMART_CANCEL:
            self.smart.cancel()
        elif action == mm.ACT_RESET_FIX_COUNTS:
            self._reset_fix_counts()
        elif action == mm.ACT_LOGIN:
            self._toggle_login()
        elif action == mm.ACT_CHECK_SETUP:
            self.check_setup()
        elif action == mm.ACT_OPEN_SETTINGS:
            folder = settings.settings_dir()
            folder.mkdir(parents=True, exist_ok=True)
            self.shell.open_folder(folder)
        elif action == mm.ACT_ABOUT:
            self.shell.show_about(*mm.about_text())
        elif action == mm.ACT_GUIDE or action == mm.ACT_FIX_PREFIX + errors.ACTION_OPEN_GUIDE:
            self.shell.show_guide()
        elif action == mm.ACT_RETRY or action == mm.ACT_FIX_PREFIX + errors.ACTION_RETRY:
            self.retry()
        elif action == mm.ACT_FIX_PREFIX + errors.ACTION_CHECK_SETUP:
            self.check_setup()
        elif action == mm.ACT_FIX_PREFIX + errors.ACTION_OPEN_SETTINGS_FOLDER:
            self._handle(mm.ACT_OPEN_SETTINGS)
        elif action == mm.ACT_QUIT:
            self.quit()

    def retry(self) -> None:
        self.cfg = self._read_cfg()
        self.guide = self._make_guide()
        if self.state.snapshot().error is not None and \
                self.state.snapshot().error.kind == errors.BAD_CONFIG:
            return   # still broken; the menu keeps saying so
        self.state.clear_error()
        if self.guide.setup_complete():
            if not self.engine.start():
                self.shell.alert("Sayso", "Sayso is still shutting down its last run. Wait a moment, "
                                          "then choose Try again.")
        else:
            self.state.needs_setup()
            self.shell.show_guide()

    def quit(self) -> None:
        """Stop on a worker: closing the microphone and waiting for a dictation in flight can take
        seconds, and the main thread has to keep the menu bar alive meanwhile."""
        def work() -> None:
            try:
                self.engine.stop()
            finally:
                self.shell.on_main(self.shell.quit)

        self._run_async(work)

    # ---- clean-up tier -----------------------------------------------------------------------

    def _choose_tier(self, tier: str) -> None:
        if tier == TIER_SMART:
            # The hook downloads the model if it is missing, checks that llama.cpp runs, and calls
            # back (from any thread) when Smart may be switched on.
            self.smart.select(lambda: self.shell.on_main(self._smart_ready),
                              lambda text: self.shell.on_main(
                                  lambda: self.shell.alert("Smart clean-up", text)))
            return
        self._apply_tier(tier)

    def _apply_tier(self, tier: str) -> None:
        backend = TIER_BACKENDS.get(tier)
        if backend is None:
            return
        if tier != TIER_SMART:
            self.smart.unwant()   # a Smart download still running must not flip back at its end
        # Already on a backend of this tier (Power on an OpenAI-compatible server): nothing to
        # write, and the person's server stays as it is.
        if settings.tier_of(self.cfg.refine.backend) != tier:
            settings.set_config_value(config_module.DEFAULT_CONFIG_PATH, "refine", "backend",
                                      backend)
            # Not re-read from disk: a typo elsewhere in the file must not turn a tier switch
            # into an error while dictation is running.
            self.cfg = dataclasses.replace(self.cfg, refine=dataclasses.replace(
                self.cfg.refine, backend=backend))
            self.engine.apply_refine_backend(self.cfg)
        if tier == "power":
            if self.cfg.refine.backend == "openai":
                what = ("Power clean-up uses your OpenAI-compatible server "
                        f"({self.cfg.refine.model}). If it is not reachable, Sayso cleans up "
                        "with Basic instead.")
            else:
                what = ("Power clean-up uses Ollama on this Mac. If Ollama is not running, "
                        "Sayso cleans up with Basic instead.")
            self.shell.alert("Power clean-up", what)

    def _smart_ready(self) -> None:
        """The Smart model is on disk and llama.cpp runs: switch to it, on the main thread, if
        the user still wants it (`claim()`; a Basic or Power pick handled before this wins)."""
        if not self.smart.claim():
            return
        try:
            if settings.tier_of(self.cfg.refine.backend) == TIER_SMART:
                # The config already says smart (set by hand, or the model was removed and
                # fetched again): nothing to write, but the refiner is rebuilt so a remembered
                # "no model" failure does not linger.
                self.engine.apply_refine_backend(self.cfg)
            else:
                self._apply_tier(TIER_SMART)
        except Exception as exc:  # noqa: BLE001 - called from a callback, not from handle()
            self.shell.alert("Smart clean-up", errors.friendly_error(exc).help)

    # ---- start at login ----------------------------------------------------------------------

    def _toggle_login(self) -> None:
        turn_on = self.login.status() != mm.LOGIN_ON
        result = self.login.set_enabled(turn_on)
        if not result.ok:
            self.shell.alert("Start at login", result.message)
        elif self.login.status() == mm.LOGIN_NEEDS_APPROVAL:
            self.shell.alert("Start at login",
                             "Approve Sayso under System Settings > General > Login Items to "
                             "finish.")

    # ---- check setup -------------------------------------------------------------------------

    def check_setup(self) -> None:
        self.shell.show_report(None)
        cfg, last = self.cfg, self.state.snapshot().last_problem

        def work() -> None:
            try:
                lines = self._check_runner(cfg, last)
            except Exception as exc:  # noqa: BLE001
                lines = [report.ReportLine("Check setup", report.ATTENTION,
                                           errors.friendly_error(exc).help)]
            self.shell.on_main(lambda: self.shell.show_report(lines))

        self._run_async(work)

    def test_microphone(self) -> None:
        """Only reached from the Test microphone button."""
        if self.state.snapshot().phase == "ready":
            # The session already holds the microphone open; a second stream would compete.
            self.shell.show_mic_result(
                "Sayso is already listening, so the microphone is in use. To test it, hold the "
                "dictation key and say something.")
            return
        self.shell.show_mic_result(None)

        def work() -> None:
            text = self._mic_tester()
            self.shell.on_main(lambda: self.shell.show_mic_result(text))

        self._run_async(work)
