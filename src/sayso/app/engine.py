"""The engine: the same dictation the `sayso run` command does, run on background threads for the
menu bar app. It never touches AppKit. It reports to an `AppState`, and every blocking call (model
load, microphone open, the hotkey listener) happens on its own thread, never the main one.

`start()` runs: load the settings, check memory, build the session, take over what was chosen
meanwhile, load the models (speech, voice detection, and the clean-up model with a dry run),
prepare the audio library, then block in the hotkey loop until it ends. The microphone itself is
opened only while a dictation records.
Any failure becomes a friendly error on the state, and `start()` can be called again (the menu's
Try again)."""
from __future__ import annotations

import dataclasses
import threading
from pathlib import Path
from typing import Callable

from .. import again, config as config_module, fixcounts, pasted_in
from ..config import Config, load_config
from ..refine.endpoint import ServerAddressError
from ..vocabulary import parse_vocabulary, seed_vocabulary
from . import errors
from ..session import IDLE, PROCESSING
from .state import AppState

QUIT_FORCE_EXIT_S = 3.0
QUIT_GRACE_S = 8.0


def prepare_config(config_path: Path | None = None) -> Config:
    """Load the settings. On a true fresh install (no config, no history, no data folder) write
    the starter config with the privacy retention defaults, as `sayso run` does. A mistake in the
    file or in a value raises errors.ConfigError with one sentence, and so does a file that cannot
    be opened or made."""
    from ..cli import config_problem

    path = Path(config_path) if config_path else config_module.DEFAULT_CONFIG_PATH
    config_module.keep_private(path, config_module.DEFAULT_CONFIG_PATH)
    try:
        cfg = load_config(path)
        if config_path is None and config_module.seed_if_new(path, cfg.history.path):
            cfg = load_config(path)
    except ServerAddressError as exc:   # its sentence says what to do, and holds no address
        raise errors.ServerAddress(str(exc)) from None
    except ValueError as exc:   # TOMLDecodeError is one
        raise errors.ConfigError(str(exc)) from None
    except OSError as exc:
        raise errors.SettingsUnreadable(type(exc).__name__) from None
    problem = config_problem(cfg)
    if problem:
        raise errors.ConfigError(problem)
    return cfg


# refine settings that `factories.make_refiner` does not read, so a change to them needs no new
# refiner and is handed to `session.cfg` as it is. The mode and the per-app styles a recording
# uses come from `session.styles`, built when the session starts, so a change to those two takes
# effect at the next start.
_NOT_REFINER_INPUTS = ("mode", "apps", "hindi_script")


def _refiner_inputs(cfg: Config) -> tuple:
    """What the running refiner is built from: the tier that runs (after refine.strength) and
    every refine setting but the ones above."""
    from ..factories import refine_backend

    fields = {f.name: getattr(cfg.refine, f.name) for f in dataclasses.fields(cfg.refine)
              if f.name not in _NOT_REFINER_INPUTS}
    return refine_backend(cfg), tuple(sorted(fields.items()))


class Engine:
    def __init__(self, state: AppState, *,
                 load_cfg: Callable[[], Config] = prepare_config,
                 build_session: Callable[..., object] | None = None,
                 run_hotkey_loop: Callable[..., None] | None = None,
                 free_ram_gb: Callable[[], float] | None = None,
                 run_async: Callable[[Callable[[], None]], None] | None = None) -> None:
        self.state = state
        self._load_cfg = load_cfg
        self._build_session = build_session
        self._run_hotkey_loop = run_hotkey_loop
        self._free_ram_gb = free_ram_gb
        self._run_async = run_async or self._thread
        self._lock = threading.Lock()
        self._running = False
        # Held while a choice is handed to the running session (_take_saved_choices says why).
        self._choices_lock = threading.RLock()
        self.session = None
        # The history of the last session that ended by itself. A dictation it had in hand can still
        # end after that, and it follows the choice to save or not too (apply_history).
        self._ended_history = None
        # The settings the running session was built with. Only the clean-up part
        # (apply_refine_backend) and transcribe while talking (apply_transcribe_while_talking)
        # change while it runs; everything else here is what runs until the next start.
        self.cfg: Config | None = None
        # The running session is to have the words of a Dictionary that Sayso could not read, as
        # soon as it can (look_for_words).
        self.waits_for_words = False
        # Whether the recording bar can show which app got the text. The controller sets it.
        self.bar_shows: Callable[[], bool] = lambda: False
        # The recording that is being read again, if one is (read_again).
        self._turn: again.Turn | None = None
        self._quitting = False   # Sayso is on its way out (stop), and stays so

    @staticmethod
    def _thread(fn: Callable[[], None]) -> None:
        threading.Thread(target=fn, name="sayso-engine", daemon=True).start()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running

    def start(self) -> bool:
        """Start the engine on its own thread. False when it is already running."""
        with self._lock:
            if self._running:
                return False
            self._running = True
        self.state.starting()
        self._run_async(self._run)
        return True

    def session_state(self) -> str:
        session = self.session
        return getattr(session, "state", "IDLE") if session is not None else "IDLE"

    # ---- live changes ------------------------------------------------------------------------
    #
    # Every setting that the session takes without a restart has a step here. A click writes the
    # choice to the file first and takes its step second. With no session the step does nothing: a
    # start reads the file again once its session is there and takes every step itself
    # (_take_saved_choices). Only apply_history also reaches the session before that one.

    def _observe_paste(self, pid: int | None) -> None:
        """Command-V just went out, into a field of this process (None: not known). Which app that
        is, is for "Pasted in Mail" on the recording bar. It means asking the app once more, so it
        happens on a thread of its own: neither the paste nor its record waits for the answer. With
        the bar off nobody would see the name, so nothing is asked."""
        asking = pid is not None and self.bar_shows()
        paste = self.state.observe_paste(asking)
        if asking:
            self._run_async(
                lambda: self.state.observe_paste_app(paste, pasted_in.app_of(pid)))

    def _take_saved_choices(self, session, cfg: Config) -> None:
        """Hand a new session what was chosen while it was being built from `cfg`: whatever a click
        can change without a restart. The session is in place first and the files are read second,
        the other way round from a click, so a choice is always seen by one of the two. The locks
        keep the older choice from being put over the newer one when both happen at once."""
        with self._choices_lock:
            saved = self._load_cfg()
            self.apply_refine_backend(saved)
            self.apply_sounds(saved)
            self.apply_history(saved)
            self.apply_transcribe_while_talking(saved)
        self._take_words(session, cfg)

    def _take_words(self, session, cfg: Config) -> None:
        """Give a session the words of the Dictionary. When Sayso cannot read the file, the session
        waits for them."""
        from .home import dictionary

        with dictionary.locked():
            try:
                dictionary.apply_to_session(session, cfg)
                self.waits_for_words = False
            except dictionary.DictionaryUnreadable:
                self.waits_for_words = True

    def look_for_words(self) -> bool:
        """Look at the Dictionary again. False when Sayso cannot read it: from then on the running
        session waits for the words. It gets them at the first look that finds a file with something
        in it. No file, or an empty one, does not end the wait and changes nothing: the damaged one
        may just have been taken out, and a good one may follow.

        The Dictionary page looks each time it reads the file, and the app about once a second for
        as long as the session waits. Not on the main thread: a disk can take long to answer."""
        from .home import dictionary

        with dictionary.locked():
            session, cfg = self.session, self.cfg
            if cfg is None:
                return True   # Sayso has not started yet
            words = parse_vocabulary(cfg.stt.vocabulary_path)
            if words.unreadable:
                self.waits_for_words = True
                return False
            self.state.clear_error(errors.DICTIONARY_UNREADABLE)
            if self.waits_for_words and words.entries and session is not None:
                self._take_words(session, cfg)
            return True

    def apply_sounds(self, cfg: Config) -> None:
        """Turn the sounds of the running session on or off."""
        with self._choices_lock:
            set_enabled = getattr(getattr(self.session, "sounds", None), "set_enabled", None)
            if set_enabled is not None:
                set_enabled(cfg.audio.sound_effects)

    def apply_history(self, cfg: Config) -> None:
        """Whether the running session, and one that ended with a dictation still in hand, saves
        dictations (and counts the said-again ones), and how many days it keeps them."""
        with self._choices_lock:
            for history in (getattr(self.session, "history", None), self._ended_history):
                if history is not None:
                    history.enabled = cfg.history.enabled
                    history.history_days = cfg.history.history_days

    def apply_refine_backend(self, cfg: Config, *, rebuild: bool = False) -> None:
        """Switch the clean-up tier on the running session, with no restart. Only `cfg.refine` is
        taken: a shortcut or speech setting saved since the start is not running yet, and
        `self.cfg` must keep saying so. The refiner is rebuilt (the old one closed, a new Smart
        one warmed up) when something it is built from changed, or when `rebuild` asks for it
        with the same settings (the Smart model file has just arrived, and the running Smart
        refiner still remembers it missing); any other refine setting is handed over with the
        running refiner kept as it is."""
        with self._choices_lock:
            self._apply_refine(cfg, rebuild)

    def _apply_refine(self, cfg: Config, rebuild: bool) -> None:
        session = self.session
        if session is None:
            return
        from ..factories import make_refiner, refine_backend

        rebuild = rebuild or _refiner_inputs(session.cfg) != _refiner_inputs(cfg)
        old = session.refiner
        if rebuild:
            session.refiner = make_refiner(cfg)
        session.cfg = dataclasses.replace(session.cfg, refine=cfg.refine)
        if self.cfg is not None:
            self.cfg = dataclasses.replace(self.cfg, refine=cfg.refine)
        transcriber = getattr(session, "transcriber", None)
        if isinstance(getattr(transcriber, "refine", None), bool):
            # A speech server that also cleans up is told whether to, as the session's own
            # refiner is (only a remote transcriber has this flag).
            transcriber.refine = refine_backend(cfg) != "none"
        if not rebuild:
            return   # the same refiner keeps running, warm (a Hindi script change, say)
        if session.refiner is not old:
            close = getattr(old, "close", None)
            if close is not None:
                self._run_async(close)   # Smart holds a model; it may wait on a generation
        if getattr(session.refiner, "name", "") == "smart":
            # Load the model now, off the main thread (the first load can take a while), with a
            # dry run, so the first dictation after the switch does not pay for it. A dictation
            # made while it loads does not wait: it gets Basic, recorded with reason "loading".
            self._run_async(session.refiner.warmup)

    def apply_transcribe_while_talking(self, cfg: Config) -> None:
        """Turn transcribing while talking on or off on the running session, from its next
        recording. Only this one speech setting is taken: any other one saved since the start is
        not running yet, and `self.cfg` must keep saying so."""
        with self._choices_lock:
            if self.session is None:
                return
            on = cfg.stt.transcribe_while_talking
            self.session.set_transcribe_while_talking(on)
            self.cfg = dataclasses.replace(self.cfg, stt=dataclasses.replace(
                self.cfg.stt, transcribe_while_talking=on))

    # ---- Transcribe Again --------------------------------------------------------------------

    def read_again(self, did: str, path: Path) -> str:
        """Listen once more to the recording of the history line `did` in the file `path`, one
        recording at a time (again.py, with what can come of it). Returns when it is over, so never
        call it on the main thread. A dictation that begins ends it."""
        session = self.session
        turn = again.Turn(did, lambda: self._ends_reading(session))
        with self._lock:
            if self._turn is not None:
                return again.BUSY
            self._turn = turn
        try:
            return again.read(session, path, turn)
        finally:
            self._turn = None
            turn.finished.set()

    def _ends_reading(self, session) -> str | None:
        """Why the models of `session` are not free for a recording of the history, or None."""
        if self._quitting or session is None or self.session is not session:
            return again.NOT_READY
        if session.state != IDLE:
            return again.DICTATION
        return None if session.history.enabled else again.HISTORY_OFF

    def stop_reading(self, did: str | None = None) -> None:
        """The history line `did` is being deleted or is gone, or, with None, every line is gone.
        Its recording is read no further."""
        turn = self._turn
        if turn is not None and did in (None, turn.did):
            turn.end(again.ENTRY_GONE)

    # ---- the end -----------------------------------------------------------------------------

    def stop(self) -> None:
        """Give the microphone back. Called as the app quits."""
        from .. import cli

        # First, and `_turn` is read after it: the window still takes clicks, and a reading that
        # begins from here on ends at its first look, before it has a model (_ends_reading). One
        # that is under way ends at its next.
        self._quitting = True
        # Same order as `sayso run` on its way out: arm the hard exit first, because closing a
        # wedged audio stream can block, then give the mic back, then let a dictation that is
        # still being written finish (briefly: the user asked to quit). Armed even when there is
        # no session yet (a model still loading): the process must end either way. It gives a
        # model that is at work for a reading as long as it gives a dictation.
        session, turn = self.session, self._turn
        cli.force_exit_after(QUIT_FORCE_EXIT_S, 0, max_grace_s=QUIT_GRACE_S, still_working=lambda: (
            getattr(session, "state", None) == PROCESSING
            or (turn is not None and not turn.finished.is_set())))
        if session is not None:
            cli.shutdown(session)
            wait_idle = getattr(session, "wait_idle", None)
            if wait_idle is not None:
                wait_idle(QUIT_GRACE_S)
        if turn is not None:   # the process must not end while a model is at work
            turn.finished.wait(QUIT_GRACE_S)

    # ---- the thread --------------------------------------------------------------------------

    def _run(self) -> None:
        try:
            self._serve()
        except BaseException as exc:  # noqa: BLE001 - the thread must end in a message, not a traceback
            self.state.fail(errors.friendly_error(exc), engine_stopped=True)
        else:
            # The hotkey loop returned without raising: the listener ended on its own. A message
            # about the last dictation stays up.
            self.state.stopped()
        finally:
            # Kept before the session is let go, so that apply_history always finds one of the two.
            self._ended_history = getattr(self.session, "history", None) or self._ended_history
            session, self.session = self.session, None
            # Cleared before the slow part, so Try again never finds a finished run still
            # marked as running while the old session closes its microphone.
            with self._lock:
                self._running = False
            if session is not None:
                try:
                    from ..cli import shutdown

                    shutdown(session)
                except Exception:  # noqa: BLE001
                    pass

    def _serve(self) -> None:
        from .. import cli
        from ..hotkey import describe_chord
        from .home import dictionary

        cfg = self._load_cfg()
        self.cfg = cfg
        self.state.set_hotkey_words(describe_chord(cfg.hotkey.chord))
        free = (self._free_ram_gb or cli.free_ram_gb)()
        if free < cfg.safety.min_free_ram_gb:
            raise MemoryError(f"{free:.1f} GB free, need {cfg.safety.min_free_ram_gb:.1f} GB")
        with dictionary.locked():   # so that it never writes over a word that is being added
            seed_vocabulary(cfg.stt.vocabulary_path)
        build = self._build_session or cli.build_session
        # Counted only while the session saves history: turning history off in the Sayso window
        # stops the counting at once, as it stops the saving.
        holder: list = []
        session = build(cfg, on_record=fixcounts.for_config(cfg).chain(
            self.state.observe_record,
            enabled=lambda: bool(getattr(getattr(holder[0], "history", None), "enabled",
                                         cfg.history.enabled)) if holder
            else cfg.history.enabled))
        holder.append(session)
        if getattr(session, "originals", False) is None:
            # Only the menu bar app has a way to ask for the original (its shortcut, the
            # recording bar, the Sayso window), so only its session keeps the last paste, and
            # notes the text field it went to (original.py, axfield.py). The front app is read
            # only to keep a terminal to a copy.
            from ..axfield import AXField
            from ..inject import front_app_bundle_id
            from ..original import UseOriginal

            session.originals = UseOriginal(AXField(), front_app=front_app_bundle_id,
                                            mark=session.history.mark)
        injector = getattr(session, "injector", None)
        if injector is not None:
            injector.on_paste = self._observe_paste
        self.session = session
        self._take_saved_choices(session, cfg)
        session.transcriber.warmup()
        cli.warm_voice_detection(session.transcriber)   # the speech warm-up skips the VAD
        session.refiner.warmup()                         # Smart: load plus a dry run
        if cfg.refine.apps:   # the first lookup imports AppKit and Quartz: not on the first press
            session.styles.warmup()
        try:
            session.history.prune()
        except Exception:  # noqa: BLE001 - retention is best effort at start-up
            pass
        stop_pruning = cli.start_prune_loop(session.history.prune)
        try:
            # The microphone opens on each press and closes after it; this only loads the audio
            # library and reads the device list, so the first press pays for its stream alone.
            session.recorder.prepare()
            with dictionary.locked():   # the app looks for the words too, as soon as it is ready
                self.state.ready()
                if not self.look_for_words():   # it may have been put right while the models loaded
                    # Said once: the next dictation clears it, and the Dictionary page keeps
                    # saying it.
                    self.state.fail(errors.make_error(errors.DICTIONARY_UNREADABLE))
            (self._run_hotkey_loop or cli.run_hotkey_loop)(cfg.hotkey.chord, cfg.hotkey.mode, session)
        finally:
            stop_pruning.set()
