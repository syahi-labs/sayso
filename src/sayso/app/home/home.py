"""The one object the Sayso window talks to. No AppKit.

The window asks it for pages (plain data) and sends clicks back as `act(action, value)`. Every
action is named in `ACTIONS` with a check on its value; anything else is ignored, so a control can
never write a setting it was not built for. Settings go through `settings.set_config_value`, as
those in the menu do, and are applied to the running engine where the engine allows. A setting it
reads only at start (the shortcut, where speech runs) shows "Quit and reopen Sayso to use this."
until the session that runs was started with it.

Threads. `act`, `refresh` and the page builders run on the main thread. File reads and writes run
on the app's worker (`app._run_async`) and come back through `shell.on_main`, then `on_change`
tells the window to redraw. One small read does not: with Sayso stopped, Use Original on a History
row that wrote its Hindi words in Roman script reads the Dictionary file on the main thread
(`_original_for_use`)."""
from __future__ import annotations

import dataclasses
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from ... import (again, config as config_module, original as original_module,
                 session as session_module)
from ...config import CLEANUP_OFF, CLEANUP_POLISHED, CLEANUP_STRENGTHS
from ...history import RECORDING_STAYED, History, WipeLockError, audio_policy
from ...live import ruled_out_by
from ...names import load_name_corrector
from ...pipeline import roman_original
from ...vocabulary import parse_vocabulary
from .. import errors, menu_model as mm, settings
from ..bar_model import SHOW_CHOICES
from . import dictionary, history_view, model as m, text as t

# The window hides Sayso before a Paste so the text lands in the app that was in front, then waits
# this long for that app to take the keyboard focus back.
PASTE_AFTER_HIDE_S = 0.4
MAX_ADD_CHARS = 200
MAX_URL_CHARS = 300
_ID = re.compile(r"[0-9a-f]{64}")


def _none(value) -> bool:
    return value is None


def _text(limit: int):
    return lambda value: isinstance(value, str) and len(value) <= limit


def _one_of(choices):
    return lambda value: isinstance(value, str) and value in choices


def _is_bool(value) -> bool:
    return isinstance(value, bool)


def _is_id(value) -> bool:
    return isinstance(value, str) and bool(_ID.fullmatch(value))


# action -> the check its value must pass. Actions that need more (a known id, a listed word, a
# setting this window offers) check that too, in their handler.
ACTIONS: dict[str, Callable[[object], bool]] = {
    m.A_COPY: _is_id, m.A_PASTE: _is_id, m.A_DELETE: _is_id, m.A_ORIGINAL: _is_id,
    m.A_USE_ORIGINAL: _is_id, m.A_AGAIN: _is_id,
    m.A_SEARCH: _text(history_view.MAX_QUERY), m.A_DELETE_ALL: _none,
    m.A_ADD: _text(MAX_ADD_CHARS), m.A_REMOVE: _text(MAX_ADD_CHARS), m.A_REMOVE_ALL: _none,
    m.A_DICTIONARY_FOLDER: _none,
    m.A_SCRIPT: _text(32), m.A_STRENGTH: _one_of(CLEANUP_STRENGTHS),
    m.A_KEY: _one_of(tuple(m.KEY_CHORDS)), m.A_MODE: _one_of(m.MODES),
    m.A_ORIGINAL_KEY: _one_of(tuple(m.USE_ORIGINAL_CHORDS)),
    m.A_SPEECH: _one_of((m.SPEECH_LOCAL,)), m.A_SERVER: _text(MAX_URL_CHARS),
    m.A_TALKING: _is_bool,
    m.A_SMART: _none, m.A_SMART_CANCEL: _none, m.A_BAR: _one_of(SHOW_CHOICES),
    m.A_SOUNDS: _is_bool, m.A_LOGIN: _is_bool, m.A_HISTORY: _one_of(tuple(m.RETENTION)),
    m.A_FOLDER: _none,
}
# With a settings file that does not load, the app runs on defaults that are not the person's:
# these would change a file with a mistake in it, so they wait until it is fixed.
NEEDS_GOOD_CONFIG = {m.A_SCRIPT, m.A_STRENGTH, m.A_KEY, m.A_MODE, m.A_SPEECH, m.A_SERVER,
                     m.A_SMART, m.A_BAR, m.A_SOUNDS, m.A_LOGIN, m.A_HISTORY, m.A_ORIGINAL_KEY,
                     m.A_TALKING}


def _stat_key(path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


def _short(folder: Path) -> str:
    """`folder` as Go to Folder in Finder takes it: ~ for the home folder."""
    home = Path.home()
    return str(Path("~") / folder.relative_to(home) if folder.is_relative_to(home) else folder)


def _deleted_all(left_alone: int, folder: Path) -> str:
    """What Delete All History says: `left_alone` is the count of History.wipe."""
    if not left_alone:
        return t.DELETED_ALL
    # A recordings folder that is a link or cannot be read is one of them, whatever is in it.
    stayed = "1 file or folder" if left_alone == 1 else f"{left_alone} files or folders"
    return t.NOT_ALL_DELETED.format(stayed=stayed, folder=_short(folder))


class Home:
    def __init__(self, app, *, load: bool = True, now: Callable[[], datetime] = datetime.now,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        """`app` is the AppController. `load` False never reads a file (the build check)."""
        self.app = app
        self._load = load
        self._now, self._sleep = now, sleep
        self.query = ""
        self.open_ids: set[str] = set()
        self.notices: dict[str, str] = {tab: "" for tab in t.TABS}
        self._dictations: list[history_view.Dictation] | None = None if load else []
        self._words: list[dictionary.Word] | None = None if load else []
        self._words_problem = ""   # why Sayso cannot read the file with the words, and what to do
        self._words_note = ""      # why the words can be read and not changed
        self._words_lost = False   # the page said that problem, and has shown no words since
        self._history_key: object = object()   # never equal to a real key: the first refresh reads
        self._vocab_key: object = object()
        self._reading: set[str] = set()
        # The dictation whose recording is being read again; what came of the last one until the
        # History page has said it; and which dictation that was about.
        self._again_id: str | None = None
        self._again_outcome = self._again_of = ""
        # The dictations somebody chose to delete in this window: the page says what came of it.
        self._deleted: set[str] = set()
        # And those that a Delete All takes with it, unless it could not start.
        self._wiped: set[str | None] = set()
        # Those that Delete took out of the history. Their rows can still be on the page.
        self._gone: set[str] = set()
        # Set when an Add went in, so the window clears the field (and keeps it on a refusal).
        self.word_added = False
        # Set by the window: redraw (main thread), hide Sayso before a paste, and the app name
        # for a bundle id (macOS knows it; the default shows the id).
        self.on_change: Callable[[], None] = lambda: None
        self.hide_app: Callable[[], None] = lambda: None
        self.app_name: Callable[[str], str] = lambda bundle: bundle

    # ---- reading ---------------------------------------------------------------------------------

    @property
    def cfg(self):
        return self.app.cfg

    def _session(self):
        return getattr(self.app.engine, "session", None)

    def running_cfg(self):
        """The settings the running session was started with, or None when none runs."""
        if self._session() is None:
            return None
        return getattr(self.app.engine, "cfg", None)

    def config_broken(self) -> str:
        """Why the settings cannot be changed here, in the menu's words. "" when they can."""
        error = self.app.state.snapshot().error
        if error is None or error.kind != errors.BAD_CONFIG:
            return ""
        return t.CONFIG_BROKEN.format(title=error.title, help=error.help)

    def refresh(self) -> None:
        """Cheap, on the main thread: re-read a file only when its size or time changed. A
        Dictionary that Sayso could not read is tried each time: allowing it to open the file
        changes neither."""
        if not self._load:
            return
        if self.cfg.history.enabled:
            now = self._history_now()
            if now != self._history_key:
                self._read("history", now, lambda: self._read_dictations(offered=now[-1]))
        key = _stat_key(self.cfg.stt.vocabulary_path)
        if key != self._vocab_key or self._words_problem:
            self._read("words", key, self._read_words)

    def _read_words(self) -> tuple[list[dictionary.Word], str]:
        """The engine looks at the file too, so that the running session has the words when the page
        shows them, or waits for them when Sayso cannot read them."""
        try:
            return dictionary.read_page(self.cfg.stt.vocabulary_path)
        finally:
            self.app.engine.look_for_words()

    def _history_now(self) -> tuple:
        """What the rows of the History page depend on: the file, whether they have Transcribe
        Again, and then the recordings."""
        path, offered = self.cfg.history.path, self._offers_again()
        return _stat_key(path), _stat_key(History(path).audio_dir) if offered else None, offered

    def _offers_again(self) -> bool:
        """Whether History has Transcribe Again: Sayso keeps recordings, and its speech can give
        way to a dictation (again.py)."""
        h = self.cfg.history
        return (audio_policy(h.keep_audio_days, h.recordings_days)[0]
                and again.possible(self.cfg, getattr(self._session(), "transcriber", None)))

    def _read_dictations(self, offered: bool) -> list[history_view.Dictation]:
        """On the worker. The Dictionary goes along, so that a name it spelled is not put down to
        clean-up. One that Sayso cannot read has no names. The recordings that are there go along
        when they can be read again."""
        path = self.cfg.history.path
        return history_view.read_dictations(path, load_name_corrector(self.cfg.stt.vocabulary_path),
                                            History(path).recordings() if offered else None)

    def forget(self) -> None:
        """The window closed: drop the dictations it read, so they are not held in memory until
        it opens again (and are read afresh then)."""
        if self._load:
            self._dictations, self._history_key = None, object()
            self.open_ids.clear()
            self.notices = {tab: "" for tab in t.TABS}
            if self._again_outcome == again.DONE:   # no news by then, and the new text says it
                self._again_outcome = ""

    def _read(self, what: str, key, reader) -> None:
        if what in self._reading:
            return
        self._reading.add(what)

        def work() -> None:
            problem = ""
            try:
                result = reader()
            except dictionary.DictionaryUnreadable as exc:
                result, problem = None, exc.help
            except Exception:  # noqa: BLE001 - an unreadable file shows as empty, never a crash
                result = None

            def done() -> None:
                self._reading.discard(what)
                if what == "history":
                    self._dictations, self._history_key = result or [], key
                else:
                    self._words_problem = problem
                    self._words, self._words_note = result or ([], "")
                    self._vocab_key = key
                    if problem:
                        self._words_lost = True
                    elif self._words_lost and self._words:
                        self._words_lost = False
                        self._notice(t.TAB_DICTIONARY, t.DICTIONARY_BACK)
                self.on_change()

            self.app.shell.on_main(done)

        try:
            self.app._run_async(work)
        except Exception:  # noqa: BLE001 - no worker now; the next refresh tries again
            self._reading.discard(what)

    def _reread(self, what: str) -> None:
        if what == "history":
            self._history_key = object()
        else:
            self._vocab_key = object()
        self.refresh()

    # ---- pages -----------------------------------------------------------------------------------

    def history_page(self) -> history_view.HistoryPage:
        from ...hotkey import describe_chord

        self._say_again_outcome()
        return history_view.build_page(self._dictations, enabled=self.cfg.history.enabled,
                                       query=self.query, now=self._now(),
                                       open_ids=frozenset(self.open_ids),
                                       keys=describe_chord(self.cfg.hotkey.chord),
                                       again_id=self._again_id)

    def words(self) -> list[dictionary.Word] | None:
        return self._words

    def words_problem(self) -> str:
        """What the Dictionary page says in place of the words when Sayso cannot read their file:
        which file it is, what is wrong and what to do. "" when all is well."""
        return self._words_problem

    def words_note(self) -> str:
        """What the page says above words that it shows and that cannot be changed there."""
        return self._words_note

    def styles_page(self) -> m.StylesPage:
        return m.styles_page(self.cfg, smart_progress=self._smart_progress(),
                             app_name=self.app_name)

    def settings_rows(self) -> tuple[m.SettingRow, ...]:
        return m.settings_rows(self.cfg, running=self.running_cfg(),
                               login_status=self.app.login.status(),
                               smart_present=self.app.smart.present(),
                               smart_view=self.app.smart.view(), smart_size=settings.smart_size(),
                               use_original_status=getattr(self.app, "use_original_status", ""),
                               talking_ruled_out=self._talking_ruled_out())

    def _talking_ruled_out(self) -> str:
        """Why transcribe while talking can do nothing here, or "". The speech that runs is asked
        only once its model is loaded, and only while the settings still name it: after a change
        of where speech runs, what counts is what runs from the next start."""
        running, transcriber = self.running_cfg(), None
        if (running is not None and running.stt.backend == self.cfg.stt.backend
                and self.app.state.snapshot().phase == "ready"):
            transcriber = getattr(self._session(), "transcriber", None)
        return ruled_out_by(self.cfg, transcriber)

    def sidebar(self) -> m.Sidebar:
        words = len(self._words) if self._words is not None else None
        history = len(self._dictations) if self._dictations is not None else None
        return m.sidebar(self.cfg, status=self.app.state.snapshot().status_line,
                         history_count=history, word_count=words, running=self.running_cfg())

    def _smart_progress(self) -> str:
        view = self.app.smart.view()
        if view is None:
            return ""
        if view.state == "verifying":
            return t.SMART_VERIFYING
        return t.SMART_PROGRESS.format(percent=round(view.fraction * 100))

    # ---- actions ---------------------------------------------------------------------------------

    def act(self, action: str, value=None) -> bool:
        """Do one action. False, and nothing done, when the action or its value is not allowed."""
        check = ACTIONS.get(action) if isinstance(action, str) else None
        if check is None or not check(value):
            return False
        if action in NEEDS_GOOD_CONFIG and self.config_broken():
            return False
        self.clear_notices()   # a notice is about the last action only
        handler = getattr(self, "_" + action.replace(".", "_"))
        try:
            return handler(value) is not False
        except Exception as exc:  # noqa: BLE001 - a click must never crash the app
            self.app.shell.alert("Sayso", errors.friendly_error(exc).help)
            return True
        finally:
            self.on_change()

    def clear_notices(self) -> None:
        self.notices = {tab: "" for tab in t.TABS}

    def _notice(self, tab: str, text: str) -> None:
        self.notices[tab] = text

    def _dictation(self, did: str) -> history_view.Dictation | None:
        for d in self._dictations or ():
            if d.id == did:
                return d
        return None

    def _with_text(self, did: str) -> history_view.Dictation | None:
        """The dictation, unless it failed: its row has no text to copy, paste or compare."""
        d = self._dictation(did)
        return d if d is not None and d.text else None

    def _write(self, section: str, key: str, value) -> None:
        """Write one setting to config.toml and keep it. Not re-read from disk, for the same reason
        as a tier switch in the menu: a misspelled setting elsewhere must not turn a click into an
        error. (A file that is not TOML at all does: `set_config_value` leaves it alone.)"""
        settings.set_config_value(config_module.DEFAULT_CONFIG_PATH, section, key, value)
        part = dataclasses.replace(getattr(self.app.cfg, section), **{key: value})
        self.app.cfg = dataclasses.replace(self.app.cfg, **{section: part})

    # History.

    def _history_search(self, query: str):
        self.query = query

    def _history_original(self, did: str):
        if self._with_text(did) is None:
            return False
        self.open_ids ^= {did}

    def _history_copy(self, did: str):
        d = self._with_text(did)
        if d is None:
            return False
        self.app.shell.copy_text(d.text)
        self._notice(t.TAB_HISTORY, t.COPIED)

    def _history_paste(self, did: str):
        from ..controller import paste_message

        d = self._with_text(did)
        if d is None:
            return False
        paste_text = getattr(self._session(), "paste_text", None)
        if paste_text is None or self.app.state.snapshot().phase != "ready":
            self._notice(t.TAB_HISTORY, t.PASTE_NOT_RUNNING)
            return
        text, original = d.text, self._original_for_use(d)
        self.hide_app()   # give the keyboard focus back to the app the text is for

        def work() -> None:
            self._sleep(PASTE_AFTER_HIDE_S)
            try:
                # With its original, so Use Original can replace this paste too.
                outcome = paste_text(text, original or None)
                if outcome in session_module.REMEMBERED and original:
                    # Use Original goes back to this row's words before clean-up now: what is true
                    # of its dictation. A row without them hands none over, and the session keeps
                    # the last paste's own when the text is the same: so does the state.
                    self.app.state.observe_paste_again(d.interrupted)
            except Exception:  # noqa: BLE001 - a worker must end in a message
                outcome = session_module.PASTE_NOT_PASTED
            message = paste_message(outcome)
            if message:
                self.app.shell.on_main(lambda: self.app.shell.alert("Sayso", message))

        self.app._run_async(work)

    def _history_use_original(self, did: str):
        """The row's original, before clean-up, written as its dictation wrote Hindi words. When
        this row is Sayso's last paste, made in the last minute, Sayso steps back (as for Paste)
        and the session puts the original in its place, by the same checks as the shortcut
        (original.py), or copies it when it cannot be sure. When its original already replaced
        that paste, or is the row's text itself, it says so. Any other row's original is copied
        at once, the way the Copy button copies: there is no paste of it to replace."""
        from ..controller import use_original_message

        d = self._with_text(did)
        if d is None or not original_module.has_original(d.text, d.original):
            return False   # the row shows no original, so no Use Original either
        # Each check below, and what is used, is the original as it goes back. Show Original
        # keeps the words as heard.
        text, original = d.text, self._original_for_use(d)
        if not original_module.has_original(text, original):
            # Written as its dictation writes Hindi words, the original is the text itself.
            self._notice(t.TAB_HISTORY, t.ORIGINAL_IN_PLACE)
            return
        session = self._session()
        use = getattr(session, "use_original", None)
        originals = getattr(session, "originals", None)
        ready = self.app.state.snapshot().phase == "ready"
        if use is not None and originals is not None and ready \
                and originals.already_in_place(text, original):
            self._notice(t.TAB_HISTORY, t.ORIGINAL_IN_PLACE)
            return
        if (use is None or originals is None or not ready
                or not originals.can_try(text, original)):
            self.app.shell.copy_text(original)
            self._notice(t.TAB_HISTORY, t.ORIGINAL_COPIED)
            return
        self.hide_app()   # give the keyboard focus back to the app the paste went to

        def work() -> None:
            self._sleep(PASTE_AFTER_HIDE_S)
            try:
                outcome = use(text, original).outcome
            except Exception:  # noqa: BLE001 - a worker must end in a message
                outcome = original_module.FAILED
            message = use_original_message(outcome)
            if message:
                self.app.shell.on_main(lambda: self.app.shell.alert("Sayso", message))

        self.app._run_async(work)

    def _original_for_use(self, d) -> str:
        """Row `d`'s words before clean-up as Use Original puts them back: written as its
        dictation wrote Hindi words, in Roman script when it did (pipeline.roman_original), with
        the Dictionary as it is now, the running session's or else its file's."""
        if not d.roman:
            return d.original
        convert = getattr(self._session(), "roman_original", None)
        if convert is not None:
            return convert(d.original)
        try:
            kept = parse_vocabulary(self.cfg.stt.vocabulary_path).kept_in_devanagari()
        except Exception:  # noqa: BLE001 - an unreadable Dictionary keeps no word in Devanagari
            kept = ()
        return roman_original(d.original, kept)

    def _history_again(self, did: str):
        """Read the recording of a dictation once more (again.py), on the worker. The new text
        comes up as the newest dictation; this one stays. The page says what came of it when it is
        shown next, which can be later: the person may look at another page meanwhile, or close the
        window."""
        d = self._dictation(did)
        if d is None or not d.recording:
            return False
        refused = ""
        if self._again_id is not None:
            refused = t.AGAIN_SAYS[again.BUSY]
        elif self.app.state.snapshot().phase != "ready":
            refused = t.AGAIN_SAYS[again.NOT_READY]
        elif self.app.engine.session_state() != session_module.IDLE:
            refused = t.AGAIN_WHILE_DICTATING
        if refused:
            self._notice(t.TAB_HISTORY, refused)
            return
        self._again_id = did
        self._deleted.discard(did)   # a Delete that failed before has no part in this reading
        path = self.cfg.history.path

        def work() -> None:
            try:
                outcome = self.app.engine.read_again(did, path)
            except Exception:  # noqa: BLE001 - a worker must end in a message
                outcome = again.FAILED
            if outcome == again.ENTRY_GONE and self._somebody_deleted(did):
                outcome = ""   # what the page says about Delete stays

            def done() -> None:
                self._again_id = None
                self._again_of = did
                if self._dictations is not None:
                    self._again_outcome = outcome
                    self._reread("history")
                elif outcome != again.DONE:   # the window is closed, and the new text shows itself
                    self._again_outcome = outcome
                self.on_change()

            self.app.shell.on_main(done)

        try:
            self.app._run_async(work)
        except Exception:
            self._again_id = None
            raise

    def _somebody_deleted(self, did: str) -> bool:
        """Whether a Delete or a Delete All in this window took this dictation, or is about to."""
        return did in self._deleted or did in self._gone or did in self._wiped

    def _say_again_outcome(self) -> None:
        """What came of the last Transcribe Again becomes the notice of the History page, once the
        page has read the file as it is now, with the new text."""
        if (not self._again_outcome or self._dictations is None
                or self._history_key != self._history_now()):
            return
        outcome, self._again_outcome = self._again_outcome, ""
        if not self.cfg.history.enabled:   # the page says that History is off
            return
        if outcome != again.DONE and self._dictation(self._again_of) is None:
            if self._somebody_deleted(self._again_of):   # the page has said so
                return
            outcome = again.ENTRY_GONE   # another program took it out since then
        if outcome != again.DONE:
            self._notice(t.TAB_HISTORY, t.AGAIN_SAYS[outcome])
            return
        new = next((d for d in self._dictations if d.again), None)
        if new is None:   # deleted by now
            return
        if not history_view.matches(new, self.query):
            words = t.AGAIN_DONE_SEARCH
        else:   # dictations can have come after it
            words = t.AGAIN_DONE if new is self._dictations[0] else t.AGAIN_DONE_BELOW
        self._notice(t.TAB_HISTORY, words)

    def _history_delete(self, did: str):
        d = self._dictation(did)
        if d is None:
            return False
        history = History(self.cfg.history.path, True)
        self._deleted.add(did)
        # At the click: only a new line that is being written now still comes.
        self.app.engine.stop_reading(did)
        rows = self._dictations

        def work() -> None:
            try:
                ok = history.remove(did)
            except Exception:  # noqa: BLE001
                ok = False
            if ok:
                self._gone.add(did)
                # Once more: while Delete waited for the history file, the row was there to click.
                self.app.engine.stop_reading(did)
            if ok and d.text:   # nothing of a dictation that failed is in memory
                # A text that Transcribe Again made was never dictated: Copy Last Transcript does
                # not mean it, and Use Original only when it was pasted from here. Often another
                # row has the same text, and the paste in memory can be that one's.
                others = [row for row in rows if d.again and row.id not in self._gone]
                # When it was the last paste, the copy held in memory for Use Original goes too,
                # whatever original that paste was kept with, unless it is that of a row that stays.
                if not self._last_paste_is_of(others, d.text):
                    self._forget_original(d.text)
                if not d.again:
                    self.app.state.forget_text(d.text)
            message = t.DELETED_ONE if ok else t.DELETE_FAILED
            if ok == RECORDING_STAYED:
                message = t.DELETED_BUT_RECORDING.format(folder=_short(history.audio_dir))

            def done() -> None:
                if ok and self._dictations is not None:   # gone from the page at once
                    self._dictations = [d for d in self._dictations if d.id != did]
                self._notice(t.TAB_HISTORY, message)
                self.open_ids.discard(did)
                self._reread("history")
                self.on_change()

            self.app.shell.on_main(done)

        self.app._run_async(work)

    def _last_paste_is_of(self, dictations: list, text: str) -> bool:
        """Whether the last paste, as memory holds it for Use Original, has this text and is one of
        `dictations`, with its words before clean-up. Two readings of one recording can come out
        with the same text and other words."""
        originals = getattr(self._session(), "originals", None)
        kept = originals.original_of(text) if originals is not None else None
        return kept is not None and any(
            original_module.same_text(d.text, text)
            and original_module.same_text(kept, self._original_for_use(d)) for d in dictations)

    def _forget_original(self, text: str | None = None) -> None:
        """Drop the last paste the running session holds for Use Original: any, or only one
        whose text is `text` (UseOriginal.forget). Best effort: the history is already
        deleted."""
        forget = getattr(getattr(self._session(), "originals", None), "forget", None)
        if forget is not None:
            try:
                forget(text)
            except Exception:  # noqa: BLE001
                pass

    def _history_delete_all(self, _value):
        if not self.app.shell.alert(t.DELETE_ALL_TITLE, t.DELETE_ALL_TEXT,
                                    button=t.DELETE_ALL_BUTTON):
            return
        h = self.cfg.history
        history = History(h.path, h.enabled, h.keep_audio_days, h.recordings_days, h.history_days)
        # The one that is read again now, the last one that was, and each that can still be chosen
        # for that while Delete waits for the history file.
        self._wiped.update([self._again_id, self._again_of,
                            *(d.id for d in self._dictations or ())])

        def work() -> None:
            busy = False
            try:
                message = _deleted_all(history.wipe()[-1], h.path.parent)
            except WipeLockError:   # nothing was deleted
                busy, message = True, t.DELETE_ALL_BUSY
                self._wiped.clear()
            except Exception:  # noqa: BLE001 - some of it may be gone
                message = t.DELETE_ALL_FAILED.format(folder=_short(h.path.parent))
            if not busy:   # also when the file itself stayed: the person asked for it to go
                self.app.engine.stop_reading()
                self._forget_original()   # the last paste, held in memory for Use Original
                self.app.state.forget_text()

            def done() -> None:
                self._notice(t.TAB_SETTINGS, message)
                self._notice(t.TAB_HISTORY, message)
                self.open_ids.clear()
                self._reread("history")
                self.on_change()

            self.app.shell.on_main(done)

        self.app._run_async(work)

    # Dictionary.

    def _dictionary_folder(self, _value):
        folder = self.cfg.stt.vocabulary_path.parent
        while not os.path.isdir(folder):   # on a disk that is not connected: where disks show up
            folder = folder.parent
        self.app.shell.open_folder(folder)

    def _change_words(self, change: Callable[[], str], *, adding: bool = False) -> None:
        """Run a Dictionary change on the worker and give the running session the new words in
        the same step, under the Dictionary lock: two quick changes on two workers can then never
        leave the session holding the older file."""
        cfg = self.cfg

        def work() -> None:
            ok = False
            with dictionary.locked():
                try:
                    message = change()
                    ok = True
                except dictionary.DictionaryError as exc:
                    message = str(exc)
                else:
                    session = self._session()
                    if session is not None:
                        try:
                            dictionary.apply_to_session(session, cfg)
                        except Exception:  # noqa: BLE001 - saved; a restart picks it up
                            message = t.DICTIONARY_RELOAD_FAILED

            def done() -> None:
                if adding and ok:
                    self.word_added, self._words_lost = True, False
                self._notice(t.TAB_DICTIONARY, message)
                self._reread("words")
                self.on_change()

            self.app.shell.on_main(done)

        self.app._run_async(work)

    def _dictionary_add(self, raw: str):
        path = self.cfg.stt.vocabulary_path
        try:
            dictionary.clean_word(raw)
        except dictionary.DictionaryError as exc:
            self._notice(t.TAB_DICTIONARY, str(exc))
            return
        self._change_words(lambda: t.WORD_ADDED.format(word=dictionary.add_word(path, raw)),
                           adding=True)

    def _dictionary_remove(self, word: str):
        if word not in {w.word for w in self._words or ()}:
            return False
        path = self.cfg.stt.vocabulary_path

        def change() -> str:
            dictionary.remove_word(path, word)
            return t.WORD_REMOVED.format(word=word)

        self._change_words(change)

    def _dictionary_remove_all(self, _value):
        count = len(self._words or ())
        if not count:
            return False
        if not self.app.shell.alert(t.REMOVE_ALL_TITLE,
                                    t.REMOVE_ALL_TEXT.format(count=dictionary.page_count(count)),
                                    button=t.REMOVE_ALL_BUTTON):
            return
        path = self.cfg.stt.vocabulary_path
        self._change_words(lambda: t.WORDS_REMOVED.format(
            count=dictionary.page_count(dictionary.remove_all(path))))

    # Styles.

    def _styles_script(self, script: str):
        if not m.script_supported(self.cfg):
            return False   # hidden with the guide's step when it is off (guide.HINDI_SCRIPT_STEP)
        from ...config import HINDI_SCRIPTS

        if script not in HINDI_SCRIPTS:
            return False
        if script != self.cfg.refine.hindi_script:
            self.app.save_hindi_script(script)   # the guide's writer; the session follows it
        else:
            # Keeping the script already set is a choice too: the guide's Language display step is
            # done, with nothing to write.
            self.app.guide.script_saved(script)

    def _styles_strength(self, strength: str):
        """Off runs no clean-up (refine.strength = "off"), with the tier kept for when it comes
        back. Light is "basic". Polished is "smart" (downloaded first if needed), or the person's
        own server when the settings name one. refine.strength is written only once the tier really
        runs."""
        tier = settings.tier_of(self.cfg.refine.backend)
        if strength == CLEANUP_OFF:
            self.app.smart.unwant()   # a Smart download still running must not switch at its end
            if self.cfg.refine.strength != CLEANUP_OFF:
                self._write("refine", "strength", CLEANUP_OFF)
                self.app.engine.apply_refine_backend(self.cfg)
        elif strength == CLEANUP_POLISHED:
            if tier == settings.TIER_POWER:
                self.app.cleanup_on(tier)   # keeps the person's server; no tier change
            else:
                self.app.handle(mm.ACT_TIER + settings.TIER_SMART)   # downloads first if needed
        else:
            self.app.handle(mm.ACT_TIER + settings.TIER_BASIC)

    # Settings.

    def _settings_key(self, kid: str):
        return self._set_shortcut(chord=m.KEY_CHORDS[kid])

    def _settings_mode(self, mode: str):
        return self._set_shortcut(mode=mode)

    def _set_shortcut(self, *, chord: str | None = None, mode: str | None = None):
        from ...cli import config_problem

        hotkey = self.cfg.hotkey
        wanted = dataclasses.replace(hotkey, chord=chord or hotkey.chord, mode=mode or hotkey.mode)
        if wanted == hotkey:
            return
        if config_problem(dataclasses.replace(self.cfg, hotkey=wanted)):
            self._notice(t.TAB_SETTINGS, t.SHORTCUT_CANNOT)
            return
        if chord is not None:
            self._write("hotkey", "chord", chord)
        if mode is not None:
            self._write("hotkey", "mode", mode)

    def _settings_use_original(self, uid: str):
        """The Use Original shortcut, or none. Written at once; the app registers it at its next
        tick, so it needs no restart. Every choice offered is a shortcut that can work, so the
        one thing to check is that it is not the dictation shortcut too."""
        chord = m.USE_ORIGINAL_CHORDS[uid]
        hotkey = self.cfg.hotkey
        if chord == hotkey.use_original:
            return
        if original_module.shortcut_issue(chord, hotkey.chord):
            self._notice(t.TAB_SETTINGS, t.USE_ORIGINAL_CANNOT)
            return
        self._write("hotkey", "use_original", chord)

    def _settings_speech(self, _local: str):
        if self.cfg.stt.backend != "remote":
            return
        # Back to what ran before the server, when that was on this Mac, so no restart is asked
        # for a change that changes nothing.
        running = self.running_cfg()
        backend = running.stt.backend if running is not None and running.stt.backend != "remote" \
            else "auto"
        self._write("stt", "backend", backend)

    def server_field_text(self) -> str:
        """What "Your Server…" fills in: the address set in the file, only when the window would
        take it and it has no @. A password is never put on the screen."""
        from ...refine.endpoint import may_hold_a_password, validate_remote_url

        url = self.cfg.stt.remote_url
        try:
            validate_remote_url(url)
        except ValueError:
            return ""
        return "" if may_hold_a_password(url) else url

    def _settings_server(self, url: str):
        from ...refine.endpoint import validate_remote_url

        url = url.strip()
        current = self.cfg.stt.remote_url
        try:
            if '"' in url:   # it could not be written to the settings file as it is
                raise ValueError(url)
            checked = validate_remote_url(url)
            if url != current:   # the address already set is not written again
                url = checked
        except ValueError:
            self._notice(t.TAB_SETTINGS, t.SERVER_BAD)
            return
        if url != current:
            self._write("stt", "remote_url", url)
        if self.cfg.stt.backend != "remote":
            self._write("stt", "backend", "remote")

    def _settings_talking(self, on: bool):
        """Transcribe while talking: written at once, and used from the next dictation. Refused
        where it can do nothing, as its dimmed switch says."""
        if self._talking_ruled_out():
            return False
        if on != self.cfg.stt.transcribe_while_talking:
            self._write("stt", "transcribe_while_talking", on)
            self.app.engine.apply_transcribe_while_talking(self.cfg)

    def _settings_smart(self, _value):
        """Download the Polished clean-up model and switch to it, also when the settings say "smart"
        already and the file is missing. Not offered while the person's own server does the
        clean-up."""
        if settings.tier_of(self.cfg.refine.backend) == settings.TIER_POWER:
            return False
        self.app.handle(mm.ACT_TIER + settings.TIER_SMART)

    def _settings_smart_cancel(self, _value):
        self.app.handle(mm.ACT_SMART_CANCEL)

    def _settings_bar(self, show: str):
        self.app.handle(mm.ACT_BAR + show)

    def _settings_sounds(self, on: bool):
        if on != self.cfg.audio.sound_effects:
            self.app.handle(mm.ACT_SOUNDS)

    def _settings_login(self, on: bool):
        if on != (self.app.login.status() == mm.LOGIN_ON):
            self.app.handle(mm.ACT_LOGIN)

    def _settings_history(self, choice: str):
        """Off stops saving (and the said-again counts) at once; a number of days turns it back on
        at once and keeps that long. Both are written and both reach the running session."""
        days = m.RETENTION[choice]
        # The days first: a start between the two writes deletes every line older than the days it
        # finds, and with the old ones that could be a line the person has just chosen to keep.
        if days is not None and days != self.cfg.history.history_days:
            self._write("history", "history_days", days)
        if self.cfg.history.enabled != (days is not None):
            self._write("history", "enabled", days is not None)
        self.app.engine.apply_history(self.cfg)
        if days is None:
            return
        history = getattr(self._session(), "history", None)
        if history is None:
            h = self.cfg.history
            history = History(h.path, True, h.keep_audio_days, h.recordings_days, days)
        prune = history.prune

        def work() -> None:   # a shorter time applies at once, not at the next hourly prune
            prune()
            self.app.shell.on_main(lambda: self._reread("history"))

        self.app._run_async(work)

    def _settings_folder(self, _value):
        self.app.handle(mm.ACT_OPEN_SETTINGS)
