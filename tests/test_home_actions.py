"""What each click in the Sayso window does: the checks on every value, the settings it writes, what
it changes in the running engine, and the confirmations before anything is deleted."""
import dataclasses
import json
import os
import tomllib
import types
from datetime import datetime, timedelta

import pytest
import unicodedata

from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource, run_now
from sayso import config, session as session_module
from sayso.app import controller as ctl, errors, menu_model as mm, settings
from sayso.app.home import home as home_module, model as m, text as t
from sayso.app.home.home import ACTIONS, Home
from sayso.app.state import AppState
from sayso.config import Config
from sayso.factories import refine_backend
from sayso.history import line_id

NOW = datetime(2026, 12, 23, 16, 30)


class FakeHistory:
    def __init__(self):
        self.enabled, self.history_days, self.pruned = True, 90, 0

    def prune(self):
        self.pruned += 1


class FakeTranscriber:
    def __init__(self, graphics=True):
        self.initial_prompt = ""
        self.refine = True   # a speech server that also cleans up
        self.graphics = graphics

    # Speech on this Mac, its model loaded, as live.ruled_out_by asks it.
    def decode_piece(self, *args, **kwargs):
        raise AssertionError("the window decodes nothing")

    def live_piece_language(self, piece, language, abort=None):
        return "hi"

    def live_ready(self, language):
        return self.graphics


class FakeOriginals:
    """The session's UseOriginal, as data: which History row it would replace in place, and
    whether its original already did."""

    def __init__(self):
        self.last, self.forgot, self.used = None, 0, False   # (text, original) of the last paste

    def can_try(self, text, original):
        return not self.used and self.last == (text, original)

    def already_in_place(self, text, original):
        return self.used and self.last == (text, original)

    def original_of(self, text):
        return self.last[1] if self.last is not None and self.last[0] == text else None

    def forget(self, text=None):
        """As UseOriginal.forget: the text alone decides, whatever original the paste holds."""
        self.forgot += 1
        if text is None or (self.last is not None and self.last[0] == text):
            self.last = None


class FakeSession:
    def __init__(self):
        self.pasted, self.outcome = [], session_module.PASTED
        self.history, self.transcriber, self.names = FakeHistory(), FakeTranscriber(), None
        self.cfg = Config()
        self.originals, self.used, self.use_answer = FakeOriginals(), [], None

    def paste_text(self, text, original=None, interrupted=False):
        self.pasted.append(text)
        self.pasted_originals = getattr(self, "pasted_originals", []) + [original]
        self.pasted_cut = getattr(self, "pasted_cut", []) + [interrupted]
        return self.outcome

    def use_original(self, text=None, original=None, *, in_place=True):
        from sayso import original as original_module

        self.used.append((text, original, in_place))
        answer = self.use_answer or original_module.Used(original_module.SWAPPED, 3)
        if isinstance(answer, Exception):
            raise answer
        return answer


class FakeEngine:
    def __init__(self, state, cfg):
        self.state, self.cfg, self.session, self.applied = state, cfg, FakeSession(), []
        self.talking = []

    def start(self):
        self.state.ready()
        return True

    def stop(self):
        pass

    def session_state(self):
        return "IDLE"

    def look_for_words(self):
        pass   # the tests about that start the real one (test_dictionary_file.py)

    def stop_reading(self, did=None):
        pass   # as here (test_home_again.py)

    def apply_refine_backend(self, cfg, *, rebuild=False):
        """As the real one: only the clean-up settings reach the running session."""
        self.applied.append(cfg.refine.backend)
        self.cfg = dataclasses.replace(self.cfg, refine=cfg.refine)
        self.session.cfg = dataclasses.replace(self.session.cfg, refine=cfg.refine)
        self.session.transcriber.refine = refine_backend(cfg) != "none"

    def apply_sounds(self, cfg):
        pass   # this session has none

    def apply_history(self, cfg):
        if self.session is not None:
            history = self.session.history
            history.enabled, history.history_days = cfg.history.enabled, cfg.history.history_days

    def apply_transcribe_while_talking(self, cfg):
        """As the real one: only this one speech setting reaches the running session."""
        on = cfg.stt.transcribe_while_talking
        self.talking.append(on)
        self.cfg = dataclasses.replace(self.cfg, stt=dataclasses.replace(
            self.cfg.stt, transcribe_while_talking=on))


class FakeSmart:
    def __init__(self, present=False):
        self._present, self.selected, self.unwanted, self.cancelled = present, 0, 0, 0

    def present(self):
        return self._present

    def view(self):
        return None

    def select(self, on_ready, on_message):
        self.selected += 1
        on_ready()

    def cancel(self):
        self.cancelled += 1

    def unwant(self):
        self.unwanted += 1

    def claim(self):
        return True


@pytest.fixture
def paths(tmp_path):
    history = tmp_path / "data" / "history.jsonl"
    history.parent.mkdir()
    return {"history": history, "vocab": tmp_path / "vocabulary.txt",
            "config": config.DEFAULT_CONFIG_PATH}


def make(paths, *, cfg=None, smart=None, ready=True, **history):
    cfg = cfg or Config()
    cfg = dataclasses.replace(
        cfg, history=dataclasses.replace(cfg.history, path=paths["history"], **history),
        stt=dataclasses.replace(cfg.stt, vocabulary_path=paths["vocab"]))
    shell, state = FakeShell(), AppState()
    engine = FakeEngine(state, cfg)
    perms = FakePermissions()
    perms.grant_all()
    app = ctl.AppController(shell, state=state, engine=engine, permissions=perms, login=FakeLogin(),
                            smart=smart or FakeSmart(), load_cfg=lambda: cfg, run_async=run_now,
                            guide_seen=lambda: True, mark_guide_seen=lambda: None,
                            model_source=lambda c: FakeSource(present=True))
    if ready:
        state.ready()
    slept = []
    home = Home(app, now=lambda: NOW, sleep=slept.append)
    home.hidden = []
    home.hide_app = lambda: home.hidden.append(1)
    home.slept = slept
    return home, app, shell, engine


def saved():
    path = config.DEFAULT_CONFIG_PATH
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_history(path, *texts, raw=None, **fields):
    with open(path, "w", encoding="utf-8") as f:
        for i, text in enumerate(texts):
            rec = {"ts": (NOW - timedelta(minutes=i)).isoformat(), "status": "ok",
                   "refined": text, "raw": raw or text.lower(), "audio_s": 2.0, **fields}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return [line_id(line) for line in path.read_bytes().split(b"\n") if line.strip()]


# ---- the checks ----------------------------------------------------------------------------------

def test_every_action_the_pages_send_has_a_check():
    sent = {getattr(m, name) for name in dir(m) if name.startswith("A_")}
    assert sent == set(ACTIONS)


@pytest.mark.parametrize("action, value", [
    ("nope", None), (m.A_COPY, "abc"), (m.A_COPY, None), (m.A_COPY, "A" * 64),
    (m.A_SEARCH, "x" * 201), (m.A_SEARCH, 5), (m.A_ADD, "x" * 201), (m.A_ADD, None),
    (m.A_STRENGTH, "loud"), (m.A_KEY, "<ctrl>"), (m.A_MODE, "toggle"), (m.A_SPEECH, "server"),
    (m.A_USE_ORIGINAL, "abc"), (m.A_USE_ORIGINAL, None), (m.A_ORIGINAL_KEY, "<ctrl>+<cmd>+x"),
    (m.A_ORIGINAL_KEY, "custom"),
    (m.A_SERVER, "x" * 301), (m.A_SOUNDS, "yes"), (m.A_SOUNDS, 1), (m.A_LOGIN, None),
    (m.A_TALKING, "on"), (m.A_TALKING, 1), (m.A_TALKING, None),
    (m.A_HISTORY, "12"), (m.A_DELETE_ALL, "now"), (m.A_FOLDER, "/etc"), (None, None),
])
def test_a_value_that_fails_its_check_does_nothing(paths, action, value):
    home, app, shell, _ = make(paths)
    before = app.cfg
    assert home.act(action, value) is False
    assert app.cfg == before and shell.events == [] and not paths["config"].exists()


def test_an_id_that_is_not_in_the_list_does_nothing(paths):
    home, _, shell, _ = make(paths)
    write_history(paths["history"], "Kal milte hain.")
    home.refresh()
    assert home.act(m.A_COPY, "0" * 64) is False and shell.events == []


def test_a_handler_that_raises_becomes_an_alert_not_a_crash(paths, monkeypatch):
    home, _, shell, _ = make(paths)

    def boom(*a, **k):
        raise PermissionError("denied")

    monkeypatch.setattr(home_module.settings, "set_config_value", boom)
    assert home.act(m.A_STRENGTH, "off") is True
    assert shell.events and shell.events[-1][0] == "alert"


def settings_file(paths, text):
    paths["config"].parent.mkdir(parents=True, exist_ok=True)
    paths["config"].write_text(text, encoding="utf-8")


def test_a_setting_typed_as_section_dot_key_survives_a_click(paths):
    """A click used to add a second [history], and the next start could not read the file."""
    settings_file(paths, "history.enabled = false\n")
    home, *_ = make(paths, cfg=config.load_config())
    assert home.act(m.A_HISTORY, "30")
    assert paths["config"].read_text(encoding="utf-8") == \
        "history.enabled = true\nhistory.history_days = 30\n"
    cfg = config.load_config()   # what the next start reads
    assert cfg.history.enabled is True and cfg.history.history_days == 30


@pytest.mark.parametrize("action, value", [
    (m.A_STRENGTH, "off"), (m.A_SCRIPT, "roman"), (m.A_KEY, "fn"), (m.A_MODE, "hold"),
    (m.A_ORIGINAL_KEY, "off"), (m.A_SERVER, "https://speech.kavyalabs.example"), (m.A_BAR, "off"),
    (m.A_SOUNDS, False), (m.A_HISTORY, "off"), (m.A_HISTORY, "30")])
def test_a_choice_that_cannot_be_saved_says_so_and_changes_nothing(paths, action, value):
    """The settings file got a mistake while Sayso was running."""
    home, app, shell, engine = make(paths)
    settings_file(paths, "[history\nenabled = true\n")
    before, history = app.cfg, dict(vars(engine.session.history))
    assert home.act(action, value) is True
    assert shell.events == [("alert", "Sayso", errors.make_error(errors.SETTINGS_NOT_SAVED).help)]
    assert paths["config"].read_text(encoding="utf-8") == "[history\nenabled = true\n"
    assert app.cfg == before and engine.applied == []   # the page goes back to what applies
    assert vars(engine.session.history) == history


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_a_choice_that_the_settings_folder_does_not_take_says_what_to_check(paths):
    home, app, shell, _ = make(paths)
    settings_file(paths, "[history]\nenabled = true\n")
    before = app.cfg
    folder = paths["config"].parent
    folder.chmod(0o500)
    try:
        assert home.act(m.A_HISTORY, "off") is True
        assert app.shell.events == [
            ("alert", "Sayso", "Sayso could not save your choice. Check that your settings folder "
             "and the file config.toml in it can be written to and are not locked, then try again.")]
    finally:
        folder.chmod(0o700)
    assert app.cfg == before
    assert paths["config"].read_text(encoding="utf-8") == "[history]\nenabled = true\n"


# ---- History -------------------------------------------------------------------------------------

def test_refresh_reads_history_once_and_again_only_when_it_changes(paths, monkeypatch):
    home, *_ = make(paths)
    write_history(paths["history"], "Pehli.")
    reads = []
    real = home_module.history_view.read_dictations
    monkeypatch.setattr(home_module.history_view, "read_dictations",
                        lambda p, *names: reads.append(p) or real(p, *names))
    home.refresh()
    home.refresh()
    assert len(reads) == 1 and [d.text for d in home._dictations] == ["Pehli."]
    write_history(paths["history"], "Doosri.", "Pehli.")
    home.refresh()
    assert len(reads) == 2


def test_history_off_is_never_read(paths, monkeypatch):
    home, *_ = make(paths, enabled=False)
    write_history(paths["history"], "Secret.")
    monkeypatch.setattr(home_module.history_view, "read_dictations",
                        lambda *_: (_ for _ in ()).throw(AssertionError("read")))
    home.refresh()
    assert home.history_page().empty == t.HISTORY_OFF


def notes(home):
    return [row.note for group in home.history_page().groups for row in group.rows]


def test_a_row_says_what_clean_up_took_out_and_not_what_the_dictionary_spelled(paths):
    home, *_ = make(paths)
    paths["vocab"].write_text("@Laxmi = lakshmi\n", encoding="utf-8")
    write_history(paths["history"], "Laxmi ko call karo.", raw="um lakshmi ko call karo",
                  names_corrected=1)
    home.refresh()
    assert notes(home) == ["Clean-up removed: um"]


@pytest.mark.parametrize("unreadable", [b"\xff\xfe not text", None], ids=["not text", "a folder"])
def test_history_is_shown_whatever_the_dictionary_file_is(paths, unreadable):
    home, *_ = make(paths)
    if unreadable is None:
        paths["vocab"].mkdir()
    else:
        paths["vocab"].write_bytes(unreadable)
    write_history(paths["history"], "Kal milte hain.", raw="um kal milte hain", names_corrected=1)
    home.refresh()
    assert notes(home) == ["Clean-up removed: um"]


def test_copy_search_and_show_original(paths):
    home, _, shell, _ = make(paths)
    ids = write_history(paths["history"], "Meera Iyer ko call karo.", "Kavya Labs invoice.",
                        raw="umm original")
    home.refresh()
    assert home.act(m.A_COPY, ids[0])
    assert ("copy", "Meera Iyer ko call karo.") in shell.events
    assert home.notices[t.TAB_HISTORY] == t.COPIED
    home.act(m.A_SEARCH, "kavya")
    assert [r.text for g in home.history_page().groups for r in g.rows] == ["Kavya Labs invoice."]
    home.act(m.A_ORIGINAL, ids[1])
    assert home.history_page().groups[0].rows[0].original_open
    home.act(m.A_ORIGINAL, ids[1])
    assert not home.history_page().groups[0].rows[0].original_open


def test_paste_hides_sayso_waits_then_pastes_through_the_session(paths):
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], "Kal milte hain.")
    home.refresh()
    assert home.act(m.A_PASTE, ids[0])
    assert home.hidden == [1] and home.slept == [home_module.PASTE_AFTER_HIDE_S]
    assert engine.session.pasted == ["Kal milte hain."] and shell.events == []


@pytest.mark.parametrize("outcome, text", [
    (session_module.PASTE_BUSY, ctl.PASTE_BUSY_TEXT),
    (session_module.PASTE_COPIED, ctl.PASTE_COPIED_TEXT),
    ("something new", ctl.PASTE_FAILED),
])
def test_paste_says_why_when_it_could_not(paths, outcome, text):
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], "Kal milte hain.")
    home.refresh()
    engine.session.outcome = outcome
    home.act(m.A_PASTE, ids[0])
    assert shell.events == [("alert", "Sayso", text)]
    # The same message follows a History row's Paste and the menu's Paste Last Transcript, so it
    # names neither.
    assert "Paste Last Transcript" not in text and "menu" not in text


@pytest.mark.parametrize("outcome, why", [
    (session_module.PASTE_LIMITED, "Sayso is allowed for chosen apps only,"),
    (session_module.PASTE_NOT_ALLOWED,
     "Sayso is not allowed under System & App Protection Override,"),
])
def test_paste_says_that_macos_would_not_let_it(paths, macos, outcome, why):
    macos(27, 3)
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], "Kal milte hain.")
    home.refresh()
    engine.session.outcome = outcome
    home.act(m.A_PASTE, ids[0])
    (kind, _title, text), = shell.events
    assert kind == "alert" and why in text
    assert text.startswith("The text is on the clipboard: press Command-V to paste it. ")
    assert "Paste Last Transcript" not in text and "menu" not in text


def test_paste_hands_the_rows_original_to_the_session(paths):
    home, _, _, engine = make(paths)
    ids = write_history(paths["history"], "Kal milte hain.", "Same.", raw="umm kal milte hain")
    home.refresh()
    home.act(m.A_PASTE, ids[0])
    assert engine.session.pasted_originals == ["umm kal milte hain"]


@pytest.mark.parametrize("cut", [True, False], ids=["interrupted", "whole"])
def test_paste_hands_the_session_what_is_true_of_the_rows_dictation(paths, cut):
    """Review round 7: whether the microphone was interrupted in the row's dictation goes to the
    session with its words before clean-up, which keeps the two together for Use Original
    (original.py). The state hears nothing of it until Use Original answers."""
    home, app, _, engine = make(paths)
    ids = write_history(paths["history"], "Kal milte hain.", raw="umm kal milte hain",
                        **({"interrupted": "ended"} if cut else {}))
    home.refresh()
    shown = app.state.snapshot()
    home.act(m.A_PASTE, ids[0])
    assert engine.session.pasted_originals == ["umm kal milte hain"]
    assert engine.session.pasted_cut == [cut] and app.state.snapshot() == shown


def test_paste_of_a_row_without_words_before_clean_up_hands_the_session_none(paths):
    """Review round 5: such a row hands the session no original, so Use Original goes back to the
    last paste's own, with their word, when it has the same text (test_session_original.py)."""
    home, app, _, engine = make(paths)
    rec = {"ts": NOW.isoformat(), "status": "ok", "refined": "Kal milte hain.", "audio_s": 2.0,
           "interrupted": "ended"}
    paths["history"].write_text(json.dumps(rec) + "\n", encoding="utf-8")
    ids = [line_id(line) for line in paths["history"].read_bytes().split(b"\n") if line.strip()]
    home.refresh()
    home.act(m.A_PASTE, ids[0])
    assert engine.session.pasted == ["Kal milte hain."]
    assert engine.session.pasted_originals == [None]


def test_a_dictation_that_lands_while_a_row_is_pasted_keeps_the_menus_word(paths):
    """Review round 7 (the merge check): a dictation can start while a row is pasted and paste
    right after it, so its record reaches the state before the worker of History's Paste goes
    on. After Use Original the menu speaks of the words that went back: that dictation's."""
    home, app, _, engine = make(paths)
    ids = write_history(paths["history"], "Kal milte hain.", interrupted="ended")
    home.refresh()
    session, pasted = engine.session, engine.session.paste_text
    session.last = None

    def paste_text(text, original=None, interrupted=False):
        answer = pasted(text, original, interrupted)
        session.last = (original, interrupted)                  # this paste, kept with its word
        session.last = ("umm meera ko call karo", False)        # the dictation's, right after it
        app.state.observe_record({"status": "ok", "refined": "Meera ko call karo.",
                                  "raw": "umm meera ko call karo", "injected": True})
        return answer

    def use_original(text=None, original=None, *, in_place=True):
        words, cut = session.last
        return types.SimpleNamespace(outcome="copied", words=len(words.split()), interrupted=cut)

    session.paste_text, session.use_original = paste_text, use_original
    home.act(m.A_PASTE, ids[0])
    assert session.pasted_cut == [True]   # what is true of the row pasted
    app.use_original()
    assert app.state.snapshot().interrupted is False   # what is true of the words that went back

# ---- Use Original in History ----------------------------------------------------------------------

ROW, ROW_RAW = "Meera Iyer ko call karo.", "umm meera iyer ko call karo"


def test_use_original_on_the_last_paste_steps_back_and_replaces_it_through_the_session(paths):
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], ROW, raw=ROW_RAW)
    home.refresh()
    engine.session.originals.last = (ROW, ROW_RAW)
    assert home.act(m.A_USE_ORIGINAL, ids[0])
    assert home.hidden == [1] and home.slept == [home_module.PASTE_AFTER_HIDE_S]
    assert engine.session.used == [(ROW, ROW_RAW, True)]
    assert shell.events == []   # replaced: the text in the app says so


@pytest.mark.parametrize("outcome, text", [
    ("copied", ctl.PASTE_COPIED_TEXT),
    ("busy", ctl.ORIGINAL_BUSY),
    ("failed", ctl.USE_ORIGINAL_FAILED),
])
def test_use_original_says_why_when_it_did_not_replace_the_paste(paths, outcome, text):
    from sayso import original

    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], ROW, raw=ROW_RAW)
    home.refresh()
    engine.session.originals.last = (ROW, ROW_RAW)
    engine.session.use_answer = original.Used(outcome)
    home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [("alert", "Sayso", text)]


def test_use_original_that_raises_says_it_could_not(paths):
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], ROW, raw=ROW_RAW)
    home.refresh()
    engine.session.originals.last = (ROW, ROW_RAW)
    engine.session.use_answer = RuntimeError("boom")
    home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [("alert", "Sayso", ctl.USE_ORIGINAL_FAILED)]


def test_use_original_on_any_other_row_copies_it_at_once(paths):
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], ROW, "Kavya Labs invoice.", raw=ROW_RAW)
    home.refresh()
    engine.session.originals.last = ("Kavya Labs invoice.", "something else")
    assert home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [("copy", ROW_RAW)] and home.hidden == []
    assert engine.session.used == []
    assert home.notices[t.TAB_HISTORY] == t.ORIGINAL_COPIED == "Copied. Press Command-V to paste."


def test_use_original_on_the_last_paste_already_replaced_says_so_and_does_nothing(paths):
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], ROW, raw=ROW_RAW)
    home.refresh()
    engine.session.originals.last, engine.session.originals.used = (ROW, ROW_RAW), True
    home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [] and home.hidden == [] and engine.session.used == []
    assert home.notices[t.TAB_HISTORY] == t.ORIGINAL_IN_PLACE == ctl.ORIGINAL_IN_PLACE


def test_use_original_while_sayso_is_not_running_copies(paths):
    home, _, shell, engine = make(paths, ready=False)
    ids = write_history(paths["history"], ROW, raw=ROW_RAW)
    home.refresh()
    engine.session.originals.last = (ROW, ROW_RAW)
    home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [("copy", ROW_RAW)] and engine.session.used == []


def test_use_original_on_a_row_with_no_original_does_nothing(paths):
    home, _, shell, _ = make(paths)
    ids = write_history(paths["history"], ROW, raw=ROW)   # clean-up changed nothing
    home.refresh()
    assert home.act(m.A_USE_ORIGINAL, ids[0]) is False and shell.events == []
    assert home.act(m.A_USE_ORIGINAL, "0" * 16) is False


def test_use_original_puts_back_an_original_that_differs_only_by_capitals(paths):
    """The recording bar offers no Use Original for such a dictation (app/state.py), but
    History, like the shortcut, still puts its original back, or copies it."""
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], ROW, "Kavya Labs invoice.")   # raw: in lower case
    home.refresh()
    engine.session.originals.last = (ROW, ROW.lower())
    assert home.act(m.A_USE_ORIGINAL, ids[0])
    assert home.hidden == [1] and engine.session.used == [(ROW, ROW.lower(), True)]
    assert home.act(m.A_USE_ORIGINAL, ids[1])
    assert shell.events == [("copy", "kavya labs invoice.")]
    assert home.notices[t.TAB_HISTORY] == t.ORIGINAL_COPIED


def test_deleting_the_last_pastes_row_also_forgets_it(paths):
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], ROW, "Kavya Labs invoice.", raw=ROW_RAW)
    home.refresh()
    engine.session.originals.last = (ROW, ROW_RAW)
    home.act(m.A_DELETE, ids[1])
    assert engine.session.originals.last == (ROW, ROW_RAW)   # another dictation
    home.act(m.A_DELETE, ids[0])
    assert engine.session.originals.last is None


def real_session(engine, cfg=None):
    """A real Session with a real UseOriginal (no field: it only copies), as a fresh start of
    the menu bar app leaves it: nothing pasted yet this run."""
    from fakes import FakeLater, build
    from sayso.original import UseOriginal

    session, parts = build(cfg=cfg, originals=UseOriginal(None, later=FakeLater()))
    engine.session = session
    return session, parts["injector"]


def test_paste_last_transcript_after_a_restart_then_deleting_that_row_keeps_nothing(paths):
    """Review round 2, Critical 2 and Nit 3, end to end: after Sayso restarts, Paste Last
    Transcript pastes the newest dictation with the original History shows; deleting that
    row in History leaves nothing of it in memory."""
    home, app, _, engine = make(paths)
    ids = write_history(paths["history"], ROW, raw=ROW_RAW)
    session, injector = real_session(engine)
    home.refresh()
    app.handle(mm.ACT_PASTE_LAST)
    assert injector.texts == [ROW]
    assert session.originals.original_of(ROW) == ROW_RAW   # Use Original has it after a restart
    home.act(m.A_DELETE, ids[0])
    assert session.originals.original_of(ROW) is None
    assert session.use_original().outcome == "no_original"


def test_a_paste_held_with_no_original_goes_when_its_row_is_deleted(paths):
    """The path the review found: a paste kept with no original (as Paste Last Transcript kept
    one after a restart before it passed History's), then that dictation's row deleted."""
    home, app, _, engine = make(paths)
    ids = write_history(paths["history"], ROW, raw=ROW_RAW)
    session, _ = real_session(engine)
    home.refresh()
    assert session.paste_text(ROW) == session_module.PASTED
    assert session.originals.original_of(ROW) == ""
    home.act(m.A_DELETE, ids[0])
    assert session.originals.original_of(ROW) is None


# A dictation that wrote its Hindi words in Roman script (its record counts them): Use Original
# puts its original back that way too, whatever the setting is now. Show Original keeps the words
# as heard.
ROMAN_ROW, ROMAN_RAW, ROMAN_ORIGINAL = "Kal milte hain.", "um कल मिलते हैं", "um kal milte hain"


def test_paste_hands_the_session_a_roman_rows_original_in_roman_script(paths):
    home, _, _, engine = make(paths)
    ids = write_history(paths["history"], ROMAN_ROW, raw=ROMAN_RAW, romanized=3)
    session, injector = real_session(engine)   # Hindi words in Devanagari now
    home.refresh()
    assert home.history_page().groups[0].rows[0].original == ROMAN_RAW
    home.act(m.A_PASTE, ids[0])
    assert injector.texts == [ROMAN_ROW]
    assert session.originals.original_of(ROMAN_ROW) == ROMAN_ORIGINAL


def test_a_row_that_wrote_hindi_words_in_devanagari_keeps_its_original_so(paths):
    home, _, _, engine = make(paths)
    ids = write_history(paths["history"], "कल मिलते हैं।", raw="um कल मिलते हैं")
    roman = dataclasses.replace(Config(), refine=dataclasses.replace(
        Config().refine, hindi_script=config.HINDI_SCRIPT_ROMAN))
    session, _ = real_session(engine, roman)   # Hindi words in Roman script now
    home.refresh()
    home.act(m.A_PASTE, ids[0])
    assert session.originals.original_of("कल मिलते हैं।") == "um कल मिलते हैं"


def test_paste_last_transcript_hands_a_roman_dictations_original_in_roman_script(paths):
    _, app, _, engine = make(paths)
    write_history(paths["history"], ROMAN_ROW, raw=ROMAN_RAW, romanized=3)
    session, injector = real_session(engine)
    app.handle(mm.ACT_PASTE_LAST)
    assert injector.texts == [ROMAN_ROW]
    assert session.originals.original_of(ROMAN_ROW) == ROMAN_ORIGINAL


def test_paste_last_transcript_keeps_a_devanagari_dictations_original_so(paths):
    _, app, _, engine = make(paths)
    write_history(paths["history"], "कल मिलते हैं।", raw="um कल मिलते हैं")
    roman = dataclasses.replace(Config(), refine=dataclasses.replace(
        Config().refine, hindi_script=config.HINDI_SCRIPT_ROMAN))
    session, _ = real_session(engine, roman)   # Hindi words in Roman script now
    app.handle(mm.ACT_PASTE_LAST)
    assert session.originals.original_of("कल मिलते हैं।") == "um कल मिलते हैं"


def test_a_row_that_took_the_step_and_counted_no_word_gets_its_original_in_roman(paths):
    """`romanized` 0: names.py wrote the only Devanagari word in Latin letters, or the app's
    style was `english`. The step still ran for that dictation."""
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], "Meera please send the invoice.",
                        raw="um मीरा please send the invoice", romanized=0)
    real_session(engine)
    home.refresh()
    home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [("copy", "um meera please send the invoice")]


def test_a_row_whose_paste_the_step_left_in_devanagari_still_took_the_step(paths):
    """A reason code says the step ran and left that paste as it came: the session wrote its
    original through the step all the same, so History does too."""
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], "कल मिलते हैं।", raw="um कल मिलते हैं",
                        romanized=0, roman_reason="guard")
    real_session(engine)
    home.refresh()
    home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [("copy", "um kal milte hain")]


def test_with_sayso_running_a_roman_rows_original_follows_the_sessions_dictionary(paths):
    """The Dictionary the running session holds, which wrote its own last original, and not
    the file, which reaches the session on every save in the window."""
    home, _, shell, engine = make(paths)
    paths["vocab"].write_text("सत्संग\n", encoding="utf-8")   # not given to this session
    ids = write_history(paths["history"], "Kal satsang mein chalenge.",
                        raw="um कल सत्संग में चलेंगे", romanized=4)
    real_session(engine)   # its Dictionary keeps no word in Devanagari
    home.refresh()
    home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [("copy", "um kal satsang mein chalenge")]


def test_with_sayso_stopped_and_an_unreadable_dictionary_the_original_still_goes_back(paths):
    home, _, shell, engine = make(paths)
    paths["vocab"].write_bytes(b"\xff\xfe")   # not UTF-8
    ids = write_history(paths["history"], ROMAN_ROW, raw=ROMAN_RAW, romanized=3)
    engine.session = None
    home.refresh()
    home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [("copy", ROMAN_ORIGINAL)]


def test_use_original_copies_a_roman_rows_original_in_roman_script(paths):
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], ROMAN_ROW, raw=ROMAN_RAW, romanized=3)
    real_session(engine)
    home.refresh()
    assert home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [("copy", ROMAN_ORIGINAL)] and home.hidden == []
    assert home.notices[t.TAB_HISTORY] == t.ORIGINAL_COPIED


def test_use_original_on_a_roman_last_paste_checks_and_hands_over_its_roman_original(paths):
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], ROMAN_ROW, raw=ROMAN_RAW, romanized=3)
    home.refresh()
    engine.session.originals.last = (ROMAN_ROW, ROMAN_ORIGINAL)
    assert home.act(m.A_USE_ORIGINAL, ids[0])
    assert home.hidden == [1] and engine.session.used == [(ROMAN_ROW, ROMAN_ORIGINAL, True)]
    engine.session.originals.used = True
    home.act(m.A_USE_ORIGINAL, ids[0])
    assert home.notices[t.TAB_HISTORY] == t.ORIGINAL_IN_PLACE and len(engine.session.used) == 1
    assert shell.events == []


def test_use_original_on_a_roman_row_whose_original_is_its_text_says_so(paths):
    """Clean-up Off changed nothing but the script: Show Original still shows the Devanagari,
    and Use Original finds nothing to put back."""
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], "kal milte hain", raw="कल मिलते हैं", romanized=3)
    home.refresh()
    assert home.history_page().groups[0].rows[0].original == "कल मिलते हैं"
    home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [] and home.hidden == [] and engine.session.used == []
    assert home.notices[t.TAB_HISTORY] == t.ORIGINAL_IN_PLACE


def test_use_original_copies_a_roman_rows_original_that_differs_only_by_capitals(paths):
    """Clean-up changed only a capital and the end mark: the bar offers nothing, but History
    still has the original, in Roman script."""
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], "Kal milte hain.", raw="कल मिलते हैं", romanized=3)
    real_session(engine)
    home.refresh()
    assert home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [("copy", "kal milte hain")]
    assert home.notices[t.TAB_HISTORY] == t.ORIGINAL_COPIED


def test_with_sayso_stopped_a_roman_rows_original_keeps_the_dictionarys_word(paths):
    """No session holds the Dictionary, so the window reads its file."""
    home, _, shell, engine = make(paths)
    paths["vocab"].write_text("सत्संग\n", encoding="utf-8")
    ids = write_history(paths["history"], "Kal सत्संग mein chalenge.",
                        raw="um कल सत्संग में चलेंगे", romanized=3)
    engine.session = None
    home.refresh()
    home.act(m.A_USE_ORIGINAL, ids[0])
    assert shell.events == [("copy", "um kal सत्संग mein chalenge")]


def test_delete_all_also_forgets_the_last_paste(paths):
    home, _, shell, engine = make(paths)
    write_history(paths["history"], ROW, raw=ROW_RAW)
    home.refresh()
    engine.session.originals.last = (ROW, ROW_RAW)
    shell.alert_answer = True
    home.act(m.A_DELETE_ALL)
    assert engine.session.originals.forgot == 1 and engine.session.originals.last is None


def test_delete_all_also_forgets_a_last_dictation_that_has_no_line(paths):
    """Its line could not be written, so only memory has it."""
    home, app, shell, _ = make(paths)
    write_history(paths["history"], ROW)
    app.state.observe_record({"status": "ok", "refined": "Call Meera at five.",
                              "history_saved": False})
    assert app.last_transcript() == "Call Meera at five."
    shell.alert_answer = True
    home.act(m.A_DELETE_ALL)
    write_history(paths["history"], "")   # a dictation with no words, say
    assert app.last_transcript() == "" and app.state.snapshot().last_text == ""


@pytest.mark.parametrize("action", [m.A_DELETE_ALL, m.A_DELETE])
def test_a_deleted_dictation_does_not_come_back_when_history_is_turned_off(paths, action):
    home, app, shell, _ = make(paths)
    ids = write_history(paths["history"], ROW)
    home.refresh()
    app.state.observe_record({"status": "ok", "refined": ROW})
    shell.alert_answer = True
    home.act(action, *([ids[0]] if action == m.A_DELETE else []))
    assert app.state.snapshot().last_text == ""
    app.cfg = dataclasses.replace(app.cfg, history=dataclasses.replace(
        app.cfg.history, enabled=False))
    assert app.last_transcript() == ""


def test_delete_knows_its_text_whatever_the_spaces_and_the_unicode_form(paths):
    """The row shows it stripped, and memory has it as it was pasted."""
    home, app, *_ = make(paths)
    text = "\u095b\u0930\u0942\u0930 aana.\n"   # a letter that has a second spelling in Unicode
    ids = write_history(paths["history"], text)
    home.refresh()
    app.state.observe_record({"status": "ok", "refined": unicodedata.normalize("NFD", text)})
    home.act(m.A_DELETE, ids[0])
    assert app.state.snapshot().last_text == ""
    app.cfg = dataclasses.replace(app.cfg, history=dataclasses.replace(
        app.cfg.history, enabled=False))
    assert app.last_transcript() == ""


def test_deleting_an_older_dictation_leaves_the_last_one(paths):
    home, app, *_ = make(paths)
    ids = write_history(paths["history"], ROW)
    home.refresh()
    app.state.observe_record({"status": "ok", "refined": "Call Meera at five.",
                              "history_saved": False})
    home.act(m.A_DELETE, ids[0])
    assert app.state.snapshot().last_text == "Call Meera at five."


def test_paste_while_sayso_is_not_running_says_so_and_pastes_nothing(paths):
    home, _, _, engine = make(paths, ready=False)
    ids = write_history(paths["history"], "Kal milte hain.")
    home.refresh()
    home.act(m.A_PASTE, ids[0])
    assert engine.session.pasted == [] and home.hidden == []
    assert home.notices[t.TAB_HISTORY] == t.PASTE_NOT_RUNNING


def test_delete_one_removes_exactly_that_line(paths):
    home, *_ = make(paths)
    ids = write_history(paths["history"], "Ek.", "Do.", "Teen.")
    home.refresh()
    assert home.act(m.A_DELETE, ids[1])
    assert [d.text for d in home._dictations] == ["Ek.", "Teen."]
    assert home.notices[t.TAB_HISTORY] == t.DELETED_ONE
    assert paths["history"].stat().st_mode & 0o777 == 0o600


RECORDING = "recordings/20260101T000000-abcdef.wav"


def _locked_folder(target):
    target.write_bytes(b"RIFF")
    target.parent.chmod(0o500)


def _unreadable_folder(target):
    target.write_bytes(b"RIFF")
    target.parent.chmod(0o000)


def _folder_elsewhere(target):
    elsewhere = target.parent.parent.parent / "elsewhere"
    target.parent.rename(elsewhere)
    target.parent.symlink_to(elsewhere)
    target.write_bytes(b"RIFF")


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize("stay", [_locked_folder, _unreadable_folder, _folder_elsewhere,
                                  lambda target: target.mkdir()])
def test_delete_one_says_so_when_its_recording_stayed(paths, stay):
    home, app, _, engine = make(paths)
    ids = write_history(paths["history"], ROW, raw=ROW_RAW, audio_path=RECORDING)
    folder = paths["history"].with_name("recordings")
    folder.mkdir()
    home.refresh()
    app.state.observe_record({"status": "ok", "refined": ROW})
    engine.session.originals.last = (ROW, ROW_RAW)
    stay(paths["history"].parent / RECORDING)
    try:
        home.act(m.A_DELETE, ids[0])
    finally:
        folder.chmod(0o700)
    assert (paths["history"].parent / RECORDING).exists()
    assert home.notices[t.TAB_HISTORY] == (
        "The text is deleted, but its recording may still be there. To look, choose Go > Go to Folder "
        f"in Finder, type {folder} and press Return.")
    assert home._dictations == [] and paths["history"].read_bytes() == b""   # the text is gone
    assert (app.state.snapshot().last_text, engine.session.originals.last) == NOTHING_IN_MEMORY


@pytest.mark.parametrize("audio_path, stays", [
    (RECORDING, None), (None, None), (5, None), ("recordings/mine.wav", "recordings/mine.wav"),
    ("elsewhere/20260101T000000-abcdef.wav", "elsewhere/20260101T000000-abcdef.wav"),
    ("recordings/../20260101T000000-abcdef.wav", "20260101T000000-abcdef.wav")])
@pytest.mark.parametrize("folder", [True, False])
def test_delete_one_says_deleted_when_no_recording_of_its_own_is_left(paths, audio_path, stays,
                                                                      folder):
    """It went earlier, or the line does not name one that Sayso made in the recordings folder."""
    home, *_ = make(paths)
    data = paths["history"].parent
    if folder or stays and stays.startswith("recordings/"):
        (data / "recordings").mkdir()
    if stays:
        (data / stays).parent.mkdir(exist_ok=True)
        (data / stays).write_bytes(b"RIFF")
    ids = write_history(paths["history"], ROW, audio_path=audio_path)
    home.refresh()
    home.act(m.A_DELETE, ids[0])
    assert home.notices[t.TAB_HISTORY] == "Deleted." and home._dictations == []
    assert not stays or (data / stays).exists()


def test_delete_all_asks_first_and_does_nothing_on_cancel(paths):
    home, _, shell, _ = make(paths)
    write_history(paths["history"], "Ek.", "Do.")
    home.refresh()
    shell.alert_answer = False
    home.act(m.A_DELETE_ALL)
    assert shell.events[-1] == ("alert", t.DELETE_ALL_TITLE, t.DELETE_ALL_TEXT)
    assert len(home._dictations) == 2
    shell.alert_answer = True
    home.act(m.A_DELETE_ALL)
    assert home._dictations == [] and home.notices[t.TAB_SETTINGS] == t.DELETED_ALL
    assert home.notices[t.TAB_HISTORY] == "Your history is deleted."


@pytest.fixture
def delete_all(paths):
    """A window with one dictation, which is also the last paste and the text in memory. Calling it
    chooses Delete All History and gives the notice, the same one on both pages."""
    home, app, shell, engine = make(paths)
    write_history(paths["history"], ROW, raw=ROW_RAW)
    home.refresh()
    app.state.observe_record({"status": "ok", "refined": ROW})
    engine.session.originals.last = (ROW, ROW_RAW)
    shell.alert_answer = True

    def run():
        home.act(m.A_DELETE_ALL)
        assert home.notices[t.TAB_SETTINGS] == home.notices[t.TAB_HISTORY]
        return home.notices[t.TAB_HISTORY]

    run.home, run.app = home, app
    run.in_memory = lambda: (app.state.snapshot().last_text, engine.session.originals.last)
    return run


NOTHING_IN_MEMORY = ("", None)


@pytest.mark.parametrize("names, words", [
    (["mine.wav"], "Not everything was deleted: 1 file or folder stayed."),
    (["mine.wav", "a.wav", "b.wav"], "Not everything was deleted: 3 files or folders stayed.")])
def test_delete_all_says_how_many_files_stayed_and_where(delete_all, paths, names, words):
    folder = paths["history"].parent
    (folder / "recordings").mkdir()
    for name in names:   # not a name that Sayso gives a recording
        (folder / "recordings" / name).write_bytes(b"RIFF")
    assert delete_all() == (f"{words} To look, choose Go > Go to Folder in Finder, type {folder} "
                            "and press Return. Recordings are in the recordings folder there.")
    assert delete_all.home._dictations == [] and delete_all.in_memory() == NOTHING_IN_MEMORY


def test_the_folder_is_written_with_the_short_name_of_the_home_folder(delete_all, paths, monkeypatch):
    monkeypatch.setenv("HOME", str(paths["history"].parent.parent))
    paths["history"].with_name("recordings").write_text("not a folder")
    assert f", type ~/{paths['history'].parent.name} and press" in delete_all()


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_a_history_file_that_stays_is_still_listed_and_leaves_memory(delete_all, paths):
    """The person asked for it to go, so nothing offers it from memory. The page shows what is
    still on the disk, and Copy Last Transcript reads that file as always."""
    folder = paths["history"].parent
    paths["history"].with_name("history.jsonl.lock").touch()
    folder.chmod(0o500)
    try:
        assert delete_all().startswith("Not everything was deleted: 1 file or folder stayed. ")
    finally:
        folder.chmod(0o700)
    assert [d.text for d in delete_all.home._dictations] == [ROW]
    assert delete_all.in_memory() == NOTHING_IN_MEMORY and delete_all.app.last_transcript() == ROW


def test_delete_all_that_breaks_off_does_not_say_deleted(delete_all, paths, monkeypatch):
    def wipe(self):
        self.path.unlink()
        raise RuntimeError("half way")

    monkeypatch.setattr(home_module.History, "wipe", wipe)
    folder = paths["history"].parent
    assert delete_all() == ("Something went wrong, so part of your history may still be there. Try again "
                            "in a moment. To look, choose Go > Go to Folder in Finder, type "
                            f"{folder} and press Return.")
    assert delete_all.home._dictations == [] and delete_all.in_memory() == NOTHING_IN_MEMORY


def test_delete_all_without_the_lock_deletes_and_forgets_nothing(delete_all, paths):
    paths["history"].with_name("history.jsonl.lock").mkdir()   # cannot be opened as a file
    before = delete_all.in_memory()
    assert delete_all() == t.DELETE_ALL_BUSY
    assert [d.text for d in delete_all.home._dictations] == [ROW]
    assert delete_all.in_memory() == before == (ROW, (ROW, ROW_RAW))


# ---- Dictionary ----------------------------------------------------------------------------------

def test_add_writes_the_file_and_the_running_session_uses_it_at_once(paths):
    home, _, _, engine = make(paths)
    assert home.act(m.A_ADD, "Koramangala")
    assert "Koramangala" in paths["vocab"].read_text(encoding="utf-8")
    assert "Koramangala" in engine.session.transcriber.initial_prompt
    assert engine.session.names is not None
    assert [w.word for w in home.words()] == ["Koramangala"]
    assert home.notices[t.TAB_DICTIONARY] == t.WORD_ADDED.format(word="Koramangala")


def test_add_a_bad_word_says_why_and_writes_nothing(paths):
    home, *_ = make(paths)
    home.act(m.A_ADD, "@Meera = Mira")
    assert home.notices[t.TAB_DICTIONARY] == t.WORD_BAD_CHARACTERS
    assert not paths["vocab"].exists()


def test_a_failed_reload_says_the_word_is_saved_for_the_next_start(paths, monkeypatch):
    home, *_ = make(paths)

    def boom(session, cfg):
        raise RuntimeError("compile")

    monkeypatch.setattr(home_module.dictionary, "apply_to_session", boom)
    home.act(m.A_ADD, "Koramangala")
    assert home.notices[t.TAB_DICTIONARY] == t.DICTIONARY_RELOAD_FAILED
    assert "Koramangala" in paths["vocab"].read_text(encoding="utf-8")


def test_remove_only_a_listed_word_and_remove_all_asks_first(paths):
    home, _, shell, engine = make(paths)
    home.act(m.A_ADD, "Meera Iyer")
    home.act(m.A_ADD, "Kavya Labs")
    assert home.act(m.A_REMOVE, "Nobody") is False
    home.act(m.A_REMOVE, "Meera Iyer")
    assert [w.word for w in home.words()] == ["Kavya Labs"]
    assert "Meera Iyer" not in engine.session.transcriber.initial_prompt
    shell.alert_answer = False
    home.act(m.A_REMOVE_ALL)
    assert shell.events[-1][1] == t.REMOVE_ALL_TITLE and len(home.words()) == 1
    shell.alert_answer = True
    home.act(m.A_REMOVE_ALL)
    assert home.words() == []
    assert home.act(m.A_REMOVE_ALL) is False   # nothing to remove: no question asked


# ---- Styles --------------------------------------------------------------------------------------

def with_refine(**refine):
    return dataclasses.replace(Config(), refine=dataclasses.replace(Config().refine, **refine))


def test_strength_off_writes_strength_off_keeps_the_tier_and_tells_the_engine(paths):
    smart = FakeSmart()
    home, app, _, engine = make(paths, smart=smart)
    home.act(m.A_STRENGTH, "off")
    assert saved()["refine"] == {"strength": "off"}     # the tier is kept for when it comes back
    assert app.cfg.refine.backend == "basic" and engine.applied == ["basic"]
    assert engine.session.transcriber.refine is False and smart.unwanted == 1
    assert engine.cfg.refine.strength == "off"
    assert home.styles_page().strength == "off"


def test_strength_off_runs_no_clean_up_in_the_real_factories(paths):
    from sayso.factories import make_refiner
    from sayso.refine.none import NoneRefiner

    home, app, _, _ = make(paths)
    home.act(m.A_STRENGTH, "off")
    assert isinstance(make_refiner(app.cfg), NoneRefiner)


def test_strength_light_turns_clean_up_back_on_at_the_basic_tier(paths):
    home, app, _, engine = make(paths, cfg=with_refine(strength="off"))
    home.act(m.A_STRENGTH, "light")
    assert saved()["refine"]["strength"] == "light" and app.cfg.refine.backend == "basic"
    assert engine.session.transcriber.refine is True
    assert home.styles_page().strength == "light"


def test_strength_polished_downloads_smart_then_switches(paths):
    smart = FakeSmart()
    home, app, _, _ = make(paths, smart=smart)
    home.act(m.A_STRENGTH, "polished")
    assert smart.selected == 1 and app.cfg.refine.backend == "smart"
    assert saved()["refine"]["backend"] == "smart"
    assert home.styles_page().strength == "polished"


def test_polished_from_off_writes_the_strength_once_smart_runs(paths):
    home, app, _, _ = make(paths, cfg=with_refine(strength="off"))
    home.act(m.A_STRENGTH, "polished")
    assert saved()["refine"] == {"backend": "smart", "strength": "polished"}
    assert home.styles_page().strength == "polished"


def test_polished_on_a_server_of_ones_own_keeps_the_server_and_says_so(paths):
    smart = FakeSmart()
    home, app, shell, _ = make(paths, cfg=with_refine(backend="openai", strength="off"),
                               smart=smart)
    home.act(m.A_STRENGTH, "polished")
    assert smart.selected == 0 and app.cfg.refine.backend == "openai" and shell.events == []
    assert saved()["refine"] == {"strength": "polished"}
    page = home.styles_page()
    assert page.strength == "polished" and page.strength_note == t.STRENGTH_POLISHED_SERVER
    assert "on this Mac" not in page.strength_note


def test_light_takes_the_place_of_a_server_and_polished_is_then_the_model_on_this_mac(paths):
    smart = FakeSmart()
    home, app, *_ = make(paths, cfg=with_refine(backend="openai"), smart=smart)
    home.act(m.A_STRENGTH, "light")
    assert app.cfg.refine.backend == "basic" and home.styles_page().strength == "light"
    home.act(m.A_STRENGTH, "polished")
    assert smart.selected == 1 and app.cfg.refine.backend == "smart"
    assert home.styles_page().strength_note == t.STRENGTH_NOTES["polished"]


def test_the_hindi_script_choice_is_hidden_and_refused_while_the_guide_step_is_off(
        paths, monkeypatch):
    from sayso.app import guide

    monkeypatch.setattr(guide, "HINDI_SCRIPT_STEP", False)
    home, app, _, _ = make(paths)
    assert home.styles_page().script_supported is False
    assert home.act(m.A_SCRIPT, "roman") is False and not paths["config"].exists()


def test_the_choice_writes_refine_hindi_script_and_the_session_follows(paths):
    from sayso.app import guide

    assert guide.HINDI_SCRIPT_STEP is True   # on as shipped
    home, app, _, engine = make(paths)
    assert home.styles_page().script_supported is True
    assert home.act(m.A_SCRIPT, "roman")
    assert saved()["refine"]["hindi_script"] == "roman" and app.cfg.refine.hindi_script == "roman"
    assert engine.session.cfg.refine.hindi_script == "roman"   # the running session follows
    assert engine.cfg.refine.hindi_script == "roman"
    assert home.act(m.A_SCRIPT, "klingon") is False


@pytest.mark.parametrize("script, written", [
    (config.HINDI_SCRIPT_ROMAN, config.HINDI_SCRIPT_ROMAN),
    (config.HINDI_SCRIPT_DEVANAGARI, None),     # the script already set: kept, nothing written
])
def test_a_choice_on_the_styles_page_finishes_the_setup_guides_language_display_step(
        paths, script, written):
    from sayso.app import guide

    home, app, _, _ = make(paths)
    assert app.cfg.refine.hindi_script == config.HINDI_SCRIPT_DEVANAGARI
    assert app.guide.status(guide.SCRIPT) == guide.TODO
    assert home.act(m.A_SCRIPT, script)
    assert app.guide.status(guide.SCRIPT) == guide.DONE and app.guide.script_choice == script
    assert saved().get("refine", {}).get("hindi_script") == written


def test_by_app_styles_show_the_app_name_with_the_id_behind_it(paths):
    home, *_ = make(paths, cfg=with_refine(apps=(("com.kavyalabs.notes", "formal"),
                                                 ("com.example.gone", "hindi"))))
    home.app_name = lambda bundle, names={"com.kavyalabs.notes": "Kavya Notes"}: names.get(bundle, bundle)
    apps = home.styles_page().apps
    assert [(a.app, a.bundle) for a in apps] == [("Kavya Notes", "com.kavyalabs.notes"),
                                                 ("com.example.gone", "com.example.gone")]


# ---- Settings ------------------------------------------------------------------------------------

def test_shortcut_key_and_mode_are_written_and_need_a_restart(paths):
    home, app, _, _ = make(paths)
    home.act(m.A_KEY, "right_option")
    home.act(m.A_MODE, "hold")
    assert saved()["hotkey"] == {"chord": "<alt_r>", "mode": "hold"}
    row = {r.id: r for r in home.settings_rows()}["shortcut"]
    assert row.note == t.RESTART_NOTE
    assert [p.label for p in row.popups] == [t.SHORTCUT_KEY_LABEL, t.SHORTCUT_MODE_LABEL]


def test_changing_the_shortcut_back_clears_the_restart_note(paths):
    home, *_ = make(paths)
    home.act(m.A_MODE, "hold")
    home.act(m.A_MODE, "auto")
    assert {r.id: r for r in home.settings_rows()}["shortcut"].note == ""


def test_the_use_original_shortcut_is_written_and_applies_without_a_restart(paths):
    home, app, _, _ = make(paths)
    assert home.act(m.A_ORIGINAL_KEY, "ctrl_shift_cmd_z")
    assert saved()["hotkey"] == {"use_original": "<ctrl>+<shift>+<cmd>+z"}
    assert app.cfg.hotkey.use_original == "<ctrl>+<shift>+<cmd>+z"
    row = {r.id: r for r in home.settings_rows()}["use_original"]
    assert row.note == "" and row.popups[0].selected == "ctrl_shift_cmd_z"
    assert "Control-Shift-Command-Z" in row.desc
    assert app.shortcut_wanted() == "<ctrl>+<shift>+<cmd>+z"   # the next tick registers it
    home.act(m.A_ORIGINAL_KEY, "off")
    assert saved()["hotkey"] == {"use_original": ""} and app.shortcut_wanted() == ""


def test_the_settings_row_says_why_the_shortcut_is_not_working(paths):
    from sayso.app import global_shortcut as gs

    home, app, _, _ = make(paths)
    app.use_original_status = gs.TAKEN
    row = {r.id: r for r in home.settings_rows()}["use_original"]
    assert row.note == t.USE_ORIGINAL_PROBLEMS["taken"]


@pytest.mark.parametrize("hotkey, note", [
    ({"use_original": "<alt>+z"}, t.USE_ORIGINAL_UNUSABLE),
    ({"use_original": "ctrl-cmd-z"}, t.USE_ORIGINAL_UNUSABLE),
    ({"chord": "<fn>|<ctrl>+<cmd>+z"}, t.USE_ORIGINAL_CANNOT),
])
def test_a_setting_that_cannot_work_turns_only_this_shortcut_off_and_says_why(paths, hotkey,
                                                                              note):
    cfg = dataclasses.replace(Config(), hotkey=dataclasses.replace(Config().hotkey, **hotkey))
    home, app, _, _ = make(paths, cfg=cfg)
    row = {r.id: r for r in home.settings_rows()}["use_original"]
    assert row.note == note and row.desc == t.USE_ORIGINAL_OFF_DESC
    assert app.shortcut_wanted() == ""
    home.act(m.A_ORIGINAL_KEY, "ctrl_shift_cmd_z")   # choosing one here puts it right
    row = {r.id: r for r in home.settings_rows()}["use_original"]
    assert row.note == "" and "Control-Shift-Command-Z" in row.desc


def test_the_use_original_shortcut_may_not_be_the_dictation_shortcut(paths):
    cfg = dataclasses.replace(Config(), hotkey=dataclasses.replace(
        Config().hotkey, chord="<fn>|<ctrl>+<shift>+<cmd>+z", use_original=""))
    home, app, _, _ = make(paths, cfg=cfg)
    home.act(m.A_ORIGINAL_KEY, "ctrl_shift_cmd_z")
    assert home.notices[t.TAB_SETTINGS] == t.USE_ORIGINAL_CANNOT
    assert app.cfg.hotkey.use_original == "" and "hotkey" not in saved()


def test_a_server_url_is_checked_before_it_is_written(paths):
    home, app, _, _ = make(paths)
    for bad in ("speech.example.com", "ftp://speech.example.com", 'https://a" b',
                "https://speech.example.com/\nx"):
        home.act(m.A_SERVER, bad)
        assert home.notices[t.TAB_SETTINGS] == t.SERVER_BAD
    assert not paths["config"].exists()
    home.act(m.A_SERVER, "https://speech.example.com")
    assert saved()["stt"] == {"remote_url": "https://speech.example.com", "backend": "remote"}
    assert "speech.example.com" in home.sidebar().privacy
    home.act(m.A_SPEECH, m.SPEECH_LOCAL)
    assert saved()["stt"]["backend"] == "auto" and home.sidebar().privacy == t.PRIVACY_LOCAL


def test_a_server_already_set_with_plain_http_is_not_switched_to(paths):
    """The settings load while the speech server is not in use, so this address can be there."""
    cfg = dataclasses.replace(Config(), stt=dataclasses.replace(
        Config().stt, backend="auto", remote_url="http://speech.kavyalabs.lan:9000"))
    home, *_ = make(paths, cfg=cfg)
    home.act(m.A_SERVER, "http://speech.kavyalabs.lan:9000")
    assert home.notices[t.TAB_SETTINGS] == t.SERVER_BAD
    assert not paths["config"].exists()


def test_a_server_already_set_that_may_be_used_is_switched_to_without_a_new_write(paths):
    cfg = dataclasses.replace(Config(), stt=dataclasses.replace(
        Config().stt, backend="auto", remote_url="https://speech.kavyalabs.example/"))
    home, *_ = make(paths, cfg=cfg)
    home.act(m.A_SERVER, "https://speech.kavyalabs.example/")
    assert home.notices[t.TAB_SETTINGS] == ""
    assert saved()["stt"] == {"backend": "remote"}


def test_the_privacy_line_names_the_server_the_running_session_still_uses(paths):
    remote = dataclasses.replace(Config(), stt=dataclasses.replace(
        Config().stt, backend="remote", remote_url="https://speech.kavyalabs.example"))
    home, *_ = make(paths, cfg=remote)
    home.act(m.A_SPEECH, m.SPEECH_LOCAL)
    assert saved()["stt"]["backend"] == "auto"
    assert "speech.kavyalabs.example" in home.sidebar().privacy   # until Sayso is reopened
    assert {r.id: r for r in home.settings_rows()}["speech"].note == t.RESTART_NOTE


def talking_row(home):
    return {r.id: r for r in home.settings_rows()}["talking"]


def stt_with(**stt):
    return dataclasses.replace(Config(), stt=dataclasses.replace(Config().stt, **stt))


def test_transcribe_while_talking_is_off_until_it_is_turned_on_and_needs_no_restart(paths):
    home, app, _, engine = make(paths)
    assert talking_row(home).switch == m.Switch(m.A_TALKING, t.TALKING, on=False)
    assert home.act(m.A_TALKING, False) and not paths["config"].exists()   # already off
    for on in (True, False):
        assert home.act(m.A_TALKING, on) is True
        assert saved()["stt"] == {"transcribe_while_talking": on}
        assert app.cfg.stt.transcribe_while_talking is on and engine.talking[-1] is on
        row = talking_row(home)
        assert row.switch.on is on and row.note == ""
    assert engine.talking == [True, False]


def test_a_saved_on_stays_saved_while_speech_runs_on_a_server_and_comes_back(paths):
    home, app, _, _ = make(paths)
    home.act(m.A_TALKING, True)
    home.act(m.A_SERVER, "https://speech.kavyalabs.example")
    row = talking_row(home)
    assert row.note == t.TALKING_RULED_OUT["server"] and not row.switch.enabled and row.switch.on
    assert home.act(m.A_TALKING, False) is False   # a dimmed switch changes nothing
    assert saved()["stt"]["transcribe_while_talking"] is True
    home.act(m.A_SPEECH, m.SPEECH_LOCAL)
    row = talking_row(home)
    assert row.switch.on and row.switch.enabled and row.note == ""
    assert app.cfg.stt.transcribe_while_talking is True


def test_speech_that_still_runs_on_a_server_is_not_asked_about_this_mac(paths):
    """Back on this Mac after a start on a server: what runs until Sayso is reopened cannot use
    it, so the row asks for a restart, as the Speech row does, and the switch can be set."""
    home, _, _, engine = make(paths, cfg=stt_with(
        backend="remote", remote_url="https://speech.kavyalabs.example"))
    engine.session.transcriber = object()   # a server's decodes no piece on its own
    assert talking_row(home).note == t.TALKING_RULED_OUT["server"]
    home.act(m.A_SPEECH, m.SPEECH_LOCAL)
    row = talking_row(home)
    assert row.switch.enabled and row.note == t.RESTART_NOTE
    assert home.act(m.A_TALKING, True) is True and talking_row(home).switch.on


@pytest.mark.parametrize("transcriber", [FakeTranscriber(graphics=False), object()])
def test_running_speech_that_cannot_transcribe_while_talking_dims_the_switch(paths, transcriber):
    home, _, _, engine = make(paths)
    engine.session.transcriber = transcriber
    row = talking_row(home)
    assert row.note == t.TALKING_RULED_OUT["graphics"] and not row.switch.enabled
    assert home.act(m.A_TALKING, True) is False
    assert engine.talking == [] and not paths["config"].exists()


def test_speech_still_loading_is_not_judged_yet(paths):
    home, _, _, engine = make(paths, ready=False)
    engine.session.transcriber = FakeTranscriber(graphics=False)   # so it says until it is loaded
    engine.state.starting()
    row = talking_row(home)
    assert row.note == "" and row.switch.enabled
    engine.state.ready()
    assert not talking_row(home).switch.enabled


@pytest.mark.parametrize("stt", [{"language": "en"},
                                 {"language": "auto", "chunk_language": "configured"}])
def test_language_settings_that_rule_it_out_dim_the_switch(paths, stt):
    home, *_ = make(paths, cfg=stt_with(**stt))
    row = talking_row(home)
    assert row.note == t.TALKING_RULED_OUT["language"] and not row.switch.enabled
    assert home.act(m.A_TALKING, True) is False and not paths["config"].exists()


def test_a_talking_switch_that_cannot_be_saved_changes_nothing_that_runs(paths, monkeypatch):
    home, _, shell, engine = make(paths)

    def denied(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(home_module.settings, "set_config_value", denied)
    home.act(m.A_TALKING, True)
    assert shell.events[-1][0] == "alert"
    assert engine.talking == [] and talking_row(home).switch.on is False


def test_two_servers_are_named_together(paths):
    remote = dataclasses.replace(Config(), stt=dataclasses.replace(
        Config().stt, backend="remote", remote_url="https://a.kavyalabs.example"))
    home, *_ = make(paths, cfg=remote)
    home.act(m.A_SERVER, "https://b.kavyalabs.example")
    privacy = home.sidebar().privacy
    assert "b.kavyalabs.example and a.kavyalabs.example" in privacy   # chosen, then running
    assert "the servers you chose" in privacy


def test_sounds_and_login_switch_through_the_menu_actions(paths):
    home, app, _, _ = make(paths)
    home.act(m.A_SOUNDS, False)
    assert saved()["audio"]["sound_effects"] is False and app.cfg.audio.sound_effects is False
    home.act(m.A_SOUNDS, False)   # already off: nothing flips back
    assert app.cfg.audio.sound_effects is False
    home.act(m.A_LOGIN, True)
    assert app.login.status() == mm.LOGIN_ON


def test_the_recording_bar_row_writes_recording_bar_show(paths):
    home, app, shell, _ = make(paths)
    row = {r.id: r for r in home.settings_rows()}["bar_sounds"]
    assert [c.id for c in row.popups[0].choices] == ["always", "while_dictating", "off"]
    assert row.popups[0].selected == app.cfg.recording_bar.show and row.switch.action == m.A_SOUNDS
    for show in ("off", "always", "while_dictating"):
        home.act(m.A_BAR, show)
        assert saved()["recording_bar"]["show"] == show and app.cfg.recording_bar.show == show
        assert {r.id: r for r in home.settings_rows()}["bar_sounds"].popups[0].selected == show


def test_history_off_stops_saving_now_and_a_number_of_days_turns_it_back_on(paths):
    home, app, _, engine = make(paths)
    home.act(m.A_HISTORY, "30")
    assert saved()["history"]["history_days"] == 30
    assert engine.session.history.history_days == 30 and engine.session.history.pruned == 1
    home.act(m.A_HISTORY, "forever")
    assert saved()["history"]["history_days"] == 0
    pruned = engine.session.history.pruned
    home.act(m.A_HISTORY, "off")
    assert saved()["history"]["enabled"] is False and engine.session.history.enabled is False
    assert engine.session.history.pruned == pruned   # Off deletes nothing
    row = {r.id: r for r in home.settings_rows()}["history"]
    assert row.popups[0].selected == "off" and row.note == ""   # nothing waits for a restart
    home.act(m.A_HISTORY, "7")
    assert saved()["history"] == {"recordings_days": 3, "history_days": 7, "enabled": True}
    assert engine.session.history.enabled is True and engine.session.history.history_days == 7
    assert app.cfg.history.enabled is True
    assert {r.id: r for r in home.settings_rows()}["history"].popups[0].selected == "7"


def test_a_shorter_time_applies_at_once_also_while_sayso_does_not_run(paths):
    home, _, _, engine = make(paths)
    engine.session = None
    write_history(paths["history"], "An old line", ts="2020-01-01T09:00:00+05:30")
    home.act(m.A_HISTORY, "30")
    assert saved()["history"]["history_days"] == 30 and paths["history"].read_bytes() == b""


def test_the_days_are_saved_before_history_is_turned_on(paths, monkeypatch):
    """They are two writes. A start between them must not find the old number of days, because it
    deletes the lines older than that. And when the second one fails, history stays off."""
    paths["config"].parent.mkdir(parents=True, exist_ok=True)
    paths["config"].write_text("[history]\nenabled = false\nhistory_days = 7\n", encoding="utf-8")
    home, app, shell, engine = make(paths, cfg=config.load_config())
    engine.session.history.enabled = False
    done = []

    def save(*args, _real=settings.set_config_value):
        if done:
            raise OSError(28, "No space left on device")
        _real(*args)
        done.append(args)

    monkeypatch.setattr(settings, "set_config_value", save)
    assert home.act(m.A_HISTORY, "forever") is True
    assert saved()["history"] == {"enabled": False, "history_days": 0}
    assert [event[0] for event in shell.events] == ["alert"]
    assert not app.cfg.history.enabled and not engine.session.history.enabled
    assert {r.id: r for r in home.settings_rows()}["history"].popups[0].selected == "off"


def test_a_broken_settings_file_refuses_every_setting_but_the_folder(paths):
    home, app, shell, _ = make(paths)
    app.state.fail(errors.ConfigError("hotkey.mode is 'x'"))
    assert home.config_broken()
    for action, value in ((m.A_STRENGTH, "off"), (m.A_KEY, "fn"), (m.A_SOUNDS, False),
                          (m.A_HISTORY, "off"), (m.A_BAR, "off"), (m.A_LOGIN, True),
                          (m.A_TALKING, True)):
        assert home.act(action, value) is False
    assert not paths["config"].exists()
    assert home.act(m.A_FOLDER) and shell.events[-1][0] == "folder"


@pytest.mark.parametrize("choice", ["light", "off"])
def test_a_choice_on_styles_ends_the_line_about_ollama(paths, choice):
    paths["config"].write_text('[refine]\nbackend = "ollama"\n', encoding="utf-8")
    home, app, *_ = make(paths, cfg=config.load_config())
    said = t.OLLAMA_REMOVED
    assert said in home.styles_page().strength_note and home.styles_page().strength == "light"
    assert t.OLLAMA_REMOVED in {r.id: r for r in home.settings_rows()}["smart"].desc
    home.act(m.A_SOUNDS, False)   # another setting is saved, and is not that choice
    assert said in home.styles_page().strength_note and saved()["refine"]["backend"] == "ollama"
    home.act(m.A_STRENGTH, choice)
    assert said not in home.styles_page().strength_note
    assert t.OLLAMA_REMOVED not in {r.id: r for r in home.settings_rows()}["smart"].desc
    home.act(m.A_STRENGTH, "light")
    assert said not in home.styles_page().strength_note and saved()["refine"]["backend"] == "basic"


def test_a_notice_lasts_until_the_next_action(paths):
    home, *_ = make(paths)
    home.act(m.A_ADD, "@bad")
    assert home.notices[t.TAB_DICTIONARY] == t.WORD_BAD_CHARACTERS
    home.act(m.A_SEARCH, "x")
    assert home.notices[t.TAB_DICTIONARY] == ""


def test_an_add_says_when_to_clear_the_field(paths):
    home, *_ = make(paths)
    home.act(m.A_ADD, "@bad")
    assert home.word_added is False
    home.act(m.A_ADD, "Koramangala")
    assert home.word_added is True


def test_closing_the_window_lets_go_of_the_dictations(paths):
    home, *_ = make(paths)
    write_history(paths["history"], "Meera Iyer ko call karo.")
    home.refresh()
    assert home._dictations
    home.forget()
    assert home._dictations is None
    home.refresh()
    assert [d.text for d in home._dictations] == ["Meera Iyer ko call karo."]


def test_smart_row_is_not_offered_while_the_persons_own_server_cleans_up(paths):
    smart = FakeSmart()
    home, *_ = make(paths, cfg=with_refine(backend="openai"), smart=smart)
    row = {r.id: r for r in home.settings_rows()}["smart"]
    assert row.buttons == () and row.value == t.SMART_SERVER
    assert home.act(m.A_SMART) is False and smart.selected == 0


def test_smart_download_works_when_the_settings_say_smart_but_the_file_is_missing(paths):
    smart = FakeSmart(present=False)
    home, app, *_ = make(paths, cfg=with_refine(backend="smart"), smart=smart)
    row = {r.id: r for r in home.settings_rows()}["smart"]
    assert [b.action for b in row.buttons] == [m.A_SMART]
    home.act(m.A_SMART)
    assert smart.selected == 1 and app.cfg.refine.backend == "smart"


def test_smart_download_and_cancel_and_the_folder(paths):
    smart = FakeSmart()
    home, app, shell, _ = make(paths, smart=smart)
    home.act(m.A_SMART)
    assert smart.selected == 1
    home.act(m.A_SMART_CANCEL)
    assert smart.cancelled == 1
    home.act(m.A_FOLDER)
    assert shell.events[-1][0] == "folder"


def test_the_settings_menu_item_opens_the_window(paths):
    _, app, shell, _ = make(paths)
    app.handle(mm.ACT_HOME)
    assert shell.events == ["home"]


def test_a_build_check_home_reads_no_file(paths, monkeypatch):
    _, app, _, _ = make(paths)
    write_history(paths["history"], "Secret.")
    home = Home(app, load=False)
    monkeypatch.setattr(home_module.history_view, "read_dictations",
                        lambda *_: (_ for _ in ()).throw(AssertionError("read")))
    home.refresh()
    assert home.history_page().empty and home.words() == []
