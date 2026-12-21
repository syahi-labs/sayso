"""The one object the Sayso window talks to. No AppKit.

The window asks it for pages (plain data) and sends clicks back as `act(action, value)`. Every
action is named in `ACTIONS` with a check on its value; anything else is ignored, so a control can
never write a setting it was not built for. Settings go through `settings.set_config_value`, the
same line-by-line writer the menu uses, and are applied to the running engine where the engine
allows. A setting it reads only at start (the shortcut, where speech runs, history on or off)
shows "Quit and reopen Sayso to use this." until Sayso restarts.

Threads. `act`, `refresh` and the page builders run on the main thread. File reads and writes run
on the app's worker (`app._run_async`) and come back through `shell.on_main`, then `on_change`
tells the window to redraw."""
from __future__ import annotations

import dataclasses
import re
import time
from datetime import datetime
from typing import Callable

from ... import config as config_module, session as session_module
from ...config import CLEANUP_OFF, CLEANUP_POLISHED, CLEANUP_STRENGTHS
from ...history import History, WipeLockError
from .. import errors, menu_model as mm, settings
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
# build that has the setting) check that too, in their handler.
ACTIONS: dict[str, Callable[[object], bool]] = {
    m.A_COPY: _is_id, m.A_PASTE: _is_id, m.A_DELETE: _is_id, m.A_ORIGINAL: _is_id,
    m.A_SEARCH: _text(history_view.MAX_QUERY), m.A_DELETE_ALL: _none,
    m.A_ADD: _text(MAX_ADD_CHARS), m.A_REMOVE: _text(MAX_ADD_CHARS), m.A_REMOVE_ALL: _none,
    m.A_SCRIPT: _text(32), m.A_STRENGTH: _one_of(CLEANUP_STRENGTHS),
    m.A_KEY: _one_of(tuple(m.KEY_CHORDS)), m.A_MODE: _one_of(m.MODES),
    m.A_SPEECH: _one_of((m.SPEECH_LOCAL,)), m.A_SERVER: _text(MAX_URL_CHARS),
    m.A_SMART: _none, m.A_SMART_CANCEL: _none, m.A_BAR: _text(32), m.A_SOUNDS: _is_bool,
    m.A_LOGIN: _is_bool, m.A_HISTORY: _one_of(tuple(m.RETENTION)), m.A_FOLDER: _none,
}


def _stat_key(path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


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
        self._history_key: object = object()   # never equal to a real key: the first refresh reads
        self._vocab_key: object = object()
        self._reading: set[str] = set()
        # Set by the window: redraw (main thread), and hide Sayso before a paste.
        self.on_change: Callable[[], None] = lambda: None
        self.hide_app: Callable[[], None] = lambda: None

    # ---- reading ---------------------------------------------------------------------------------

    @property
    def cfg(self):
        return self.app.cfg

    def _session(self):
        return getattr(self.app.engine, "session", None)

    def refresh(self) -> None:
        """Cheap, on the main thread: re-read a file only when its size or time changed."""
        if not self._load:
            return
        self._sync_remote_refine()
        if self.cfg.history.enabled:
            key = _stat_key(self.cfg.history.path)
            if key != self._history_key:
                self._read("history", key, lambda: history_view.read_dictations(self.cfg.history.path))
        key = _stat_key(self.cfg.stt.vocabulary_path)
        if key != self._vocab_key:
            self._read("words", key, lambda: dictionary.read_words(self.cfg.stt.vocabulary_path))

    def _read(self, what: str, key, reader) -> None:
        if what in self._reading:
            return
        self._reading.add(what)

        def work() -> None:
            try:
                result = reader()
            except Exception:  # noqa: BLE001 - an unreadable file shows as empty, never a crash
                result = []

            def done() -> None:
                self._reading.discard(what)
                if what == "history":
                    self._dictations, self._history_key = result, key
                else:
                    self._words, self._vocab_key = result, key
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

        return history_view.build_page(self._dictations, enabled=self.cfg.history.enabled,
                                       query=self.query, now=self._now(),
                                       open_ids=frozenset(self.open_ids),
                                       keys=describe_chord(self.cfg.hotkey.chord))

    def words(self) -> list[dictionary.Word] | None:
        return self._words

    def styles_page(self) -> m.StylesPage:
        return m.styles_page(self.cfg, smart_progress=self._smart_progress())

    def settings_rows(self) -> tuple[m.SettingRow, ...]:
        return m.settings_rows(self.cfg, running=getattr(self.app.engine, "cfg", None),
                               login_status=self.app.login.status(),
                               smart_present=self.app.smart.present(),
                               smart_view=self.app.smart.view(), smart_size=settings.smart_size())

    def sidebar(self) -> m.Sidebar:
        words = len(self._words) if self._words is not None else None
        history = len(self._dictations) if self._dictations is not None else None
        return m.sidebar(self.cfg, status=self.app.state.snapshot().status_line,
                         history_count=history, word_count=words)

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
        handler = getattr(self, "_" + action.replace(".", "_"))
        try:
            return handler(value) is not False
        except Exception as exc:  # noqa: BLE001 - a click must never crash the app
            self.app.shell.alert("Sayso", errors.friendly_error(exc).help)
            return True
        finally:
            self.on_change()

    def _notice(self, tab: str, text: str) -> None:
        self.notices[tab] = text

    def _dictation(self, did: str) -> history_view.Dictation | None:
        for d in self._dictations or ():
            if d.id == did:
                return d
        return None

    # History.

    def _history_search(self, query: str):
        self.query = query

    def _history_original(self, did: str):
        if self._dictation(did) is None:
            return False
        self.open_ids ^= {did}

    def _history_copy(self, did: str):
        d = self._dictation(did)
        if d is None:
            return False
        self.app.shell.copy_text(d.text)
        self._notice(t.TAB_HISTORY, t.COPIED)

    def _history_paste(self, did: str):
        from ..controller import NOTHING_TO_PASTE, PASTE_BUSY_TEXT, PASTE_FAILED, PASTE_STOPPING

        d = self._dictation(did)
        if d is None:
            return False
        paste_text = getattr(self._session(), "paste_text", None)
        if paste_text is None or self.app.state.snapshot().phase != "ready":
            self._notice(t.TAB_HISTORY, t.PASTE_NOT_RUNNING)
            return
        messages = {session_module.PASTED: None, session_module.PASTE_BLANK: NOTHING_TO_PASTE,
                    session_module.PASTE_BUSY: PASTE_BUSY_TEXT,
                    session_module.PASTE_CLOSING: PASTE_STOPPING}
        copied = getattr(session_module, "PASTE_COPIED", None)
        if copied is not None:   # no text field had the focus: the text is on the clipboard
            from .. import controller

            messages[copied] = getattr(controller, "PASTE_COPIED_TEXT", None)
        self.hide_app()   # give the keyboard focus back to the app the text is for
        text = d.text

        def work() -> None:
            self._sleep(PASTE_AFTER_HIDE_S)
            try:
                outcome = paste_text(text)
            except Exception:  # noqa: BLE001 - a worker must end in a message
                outcome = session_module.PASTE_NOT_PASTED
            message = messages.get(outcome, PASTE_FAILED)
            if message:
                self.app.shell.on_main(lambda: self.app.shell.alert("Sayso", message))

        self.app._run_async(work)

    def _history_delete(self, did: str):
        if self._dictation(did) is None:
            return False
        path = self.cfg.history.path

        def work() -> None:
            try:
                ok = History(path, True).remove(did)
            except Exception:  # noqa: BLE001
                ok = False

            def done() -> None:
                self._notice(t.TAB_HISTORY, t.DELETED_ONE if ok else t.DELETE_FAILED)
                self.open_ids.discard(did)
                self._reread("history")
                self.on_change()

            self.app.shell.on_main(done)

        self.app._run_async(work)

    def _history_delete_all(self, _value):
        if not self.app.shell.alert(t.DELETE_ALL_TITLE, t.DELETE_ALL_TEXT,
                                    button=t.DELETE_ALL_BUTTON):
            return
        h = self.cfg.history
        history = History(h.path, h.enabled, h.keep_audio_days, h.recordings_days, h.history_days)

        def work() -> None:
            try:
                history.wipe()
                message = t.DELETED_ALL
            except WipeLockError:
                message = t.DELETE_ALL_BUSY

            def done() -> None:
                self._notice(t.TAB_SETTINGS, message)
                self._notice(t.TAB_HISTORY, message)
                self.open_ids.clear()
                self._reread("history")
                self.on_change()

            self.app.shell.on_main(done)

        self.app._run_async(work)

    # Dictionary.

    def _change_words(self, change: Callable[[], str]) -> None:
        """Run a Dictionary change on the worker, then give the running session the new words."""
        cfg = self.cfg

        def work() -> None:
            try:
                message = change()
            except dictionary.DictionaryError as exc:
                message = str(exc)
            else:
                session = self._session()
                if session is not None:
                    try:
                        dictionary.apply_to_session(session, cfg)
                    except Exception:  # noqa: BLE001 - the file is saved; a restart picks it up
                        message = t.DICTIONARY_RELOAD_FAILED

            def done() -> None:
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
        self._change_words(lambda: t.WORD_ADDED.format(word=dictionary.add_word(path, raw)))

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

    def _write(self, section: str, key: str, value) -> None:
        """Write one setting to config.toml and keep it. Not re-read from disk, for the same reason
        as a tier switch in the menu: a typo elsewhere must not turn a click into an error."""
        settings.set_config_value(config_module.DEFAULT_CONFIG_PATH, section, key, value)
        part = dataclasses.replace(getattr(self.app.cfg, section), **{key: value})
        self.app.cfg = dataclasses.replace(self.app.cfg, **{section: part})

    def _styles_script(self, script: str):
        if not m.script_supported(self.cfg):
            return False
        from ...config import HINDI_SCRIPTS   # present in every build that has the setting

        if script not in HINDI_SCRIPTS:
            return False
        if script == self.cfg.refine.hindi_script:
            return
        self._write("refine", "hindi_script", script)
        session = self._session()
        if session is not None:   # new dictations follow at once
            session.cfg = dataclasses.replace(session.cfg, refine=dataclasses.replace(
                session.cfg.refine, hindi_script=script))

    def _styles_strength(self, strength: str):
        if strength != self.cfg.refine.strength:
            self._write("refine", "strength", strength)
        tier = settings.tier_of(self.cfg.refine.backend)
        if strength == CLEANUP_OFF:
            self.app.smart.unwant()   # a Smart download still running must not switch at its end
            if self.cfg.refine.backend != "none":
                self._write("refine", "backend", "none")
                self.app.engine.apply_refine_backend(self.cfg)
        elif strength == CLEANUP_POLISHED:
            if tier not in (settings.TIER_SMART, settings.TIER_POWER):
                self.app.handle(mm.ACT_TIER + settings.TIER_SMART)   # downloads first if needed
        else:
            self.app.handle(mm.ACT_TIER + settings.TIER_BASIC)
        self._sync_remote_refine()

    def _sync_remote_refine(self) -> None:
        """A speech server that also cleans up is told whether to, as the session's own refiner
        is. Only a remote transcriber has the `refine` flag."""
        transcriber = getattr(self._session(), "transcriber", None)
        if transcriber is not None and isinstance(getattr(transcriber, "refine", None), bool):
            transcriber.refine = self.cfg.refine.backend != "none"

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

    def _settings_speech(self, _local: str):
        if self.cfg.stt.backend == "remote":
            self._write("stt", "backend", "auto")

    def _settings_server(self, url: str):
        from ...refine.endpoint import validate_base_url

        url = url.strip()
        try:
            if any(ch.isspace() or ch in "\"\\" for ch in url):
                raise ValueError(url)
            url = validate_base_url(url)
        except ValueError:
            self._notice(t.TAB_SETTINGS, t.SERVER_BAD)
            return
        self._write("stt", "remote_url", url)
        self._write("stt", "backend", "remote")

    def _settings_smart(self, _value):
        self._styles_strength(CLEANUP_POLISHED)

    def _settings_smart_cancel(self, _value):
        self.app.handle(mm.ACT_SMART_CANCEL)

    def _settings_bar(self, show: str):
        choices = m.bar_choices()
        choose = getattr(self.app, "_choose_bar", None)
        if choices is None or choose is None or show not in choices[0]:
            return False
        choose(show)

    def _settings_sounds(self, on: bool):
        if on != self.cfg.audio.sound_effects:
            self.app.handle(mm.ACT_SOUNDS)

    def _settings_login(self, on: bool):
        if on != (self.app.login.status() == mm.LOGIN_ON):
            self.app.handle(mm.ACT_LOGIN)

    def _settings_history(self, choice: str):
        days = m.RETENTION[choice]
        history = getattr(self._session(), "history", None)
        if days is None:
            if self.cfg.history.enabled:
                self._write("history", "enabled", False)
            if history is not None:
                history.enabled = False   # stop saving now; the rest follows at the restart
            return
        if not self.cfg.history.enabled:
            self._write("history", "enabled", True)
        if days != self.cfg.history.history_days:
            self._write("history", "history_days", days)
        if history is not None:
            history.history_days = days
            prune = history.prune
        else:
            h = self.cfg.history
            prune = History(h.path, True, h.keep_audio_days, h.recordings_days, days).prune

        def work() -> None:   # a shorter time applies at once, not at the next hourly prune
            prune()
            self.app.shell.on_main(lambda: self._reread("history"))

        self.app._run_async(work)

    def _settings_folder(self, _value):
        self.app.handle(mm.ACT_OPEN_SETTINGS)
