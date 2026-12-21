"""What each click in the Sayso window does: the checks on every value, the settings it writes, what
it changes in the running engine, and the confirmations before anything is deleted."""
import dataclasses
import json
import tomllib
from datetime import datetime, timedelta

import pytest

from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource, run_now
from sayso import config, session as session_module
from sayso.app import controller as ctl, menu_model as mm
from sayso.app.home import home as home_module, model as m, text as t
from sayso.app.home.home import ACTIONS, Home
from sayso.app.state import AppState
from sayso.config import Config
from sayso.history import line_id

NOW = datetime(2026, 12, 23, 16, 30)


class FakeHistory:
    def __init__(self):
        self.enabled, self.history_days, self.pruned = True, 90, 0

    def prune(self):
        self.pruned += 1


class FakeTranscriber:
    def __init__(self):
        self.initial_prompt = ""
        self.refine = True   # a speech server that also cleans up


class FakeSession:
    def __init__(self):
        self.pasted, self.outcome = [], session_module.PASTED
        self.history, self.transcriber, self.names = FakeHistory(), FakeTranscriber(), None
        self.cfg = Config()

    def paste_text(self, text):
        self.pasted.append(text)
        return self.outcome


class FakeEngine:
    def __init__(self, state, cfg):
        self.state, self.cfg, self.session, self.applied = state, cfg, FakeSession(), []

    def start(self):
        self.state.ready()
        return True

    def stop(self):
        pass

    def session_state(self):
        return "IDLE"

    def apply_refine_backend(self, cfg):
        self.applied.append(cfg.refine.backend)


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


def write_history(path, *texts, raw=None):
    with open(path, "w", encoding="utf-8") as f:
        for i, text in enumerate(texts):
            rec = {"ts": (NOW - timedelta(minutes=i)).isoformat(), "status": "ok",
                   "refined": text, "raw": raw or text.lower(), "audio_s": 2.0}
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
    (m.A_SERVER, "x" * 301), (m.A_SOUNDS, "yes"), (m.A_SOUNDS, 1), (m.A_LOGIN, None),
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


# ---- History -------------------------------------------------------------------------------------

def test_refresh_reads_history_once_and_again_only_when_it_changes(paths, monkeypatch):
    home, *_ = make(paths)
    write_history(paths["history"], "Pehli.")
    reads = []
    real = home_module.history_view.read_dictations
    monkeypatch.setattr(home_module.history_view, "read_dictations",
                        lambda p: reads.append(p) or real(p))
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
                        lambda p: (_ for _ in ()).throw(AssertionError("read")))
    home.refresh()
    assert home.history_page().empty == t.HISTORY_OFF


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


def test_paste_says_why_when_it_could_not(paths):
    home, _, shell, engine = make(paths)
    ids = write_history(paths["history"], "Kal milte hain.")
    home.refresh()
    engine.session.outcome = session_module.PASTE_BUSY
    home.act(m.A_PASTE, ids[0])
    assert shell.events == [("alert", "Sayso", ctl.PASTE_BUSY_TEXT)]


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

def test_strength_off_writes_backend_none_and_tells_the_engine_and_the_server(paths):
    home, app, _, engine = make(paths)
    home.act(m.A_STRENGTH, "off")
    assert saved()["refine"] == {"strength": "off", "backend": "none"}
    assert engine.applied == ["none"] and app.cfg.refine.backend == "none"
    assert engine.session.transcriber.refine is False
    assert home.styles_page().strength == "off"


def test_strength_light_is_the_basic_tier(paths):
    home, app, _, engine = make(paths, cfg=dataclasses.replace(
        Config(), refine=dataclasses.replace(Config().refine, backend="none")))
    home.act(m.A_STRENGTH, "light")
    assert saved()["refine"]["backend"] == "basic" and app.cfg.refine.strength == "light"
    assert engine.session.transcriber.refine is True


def test_strength_polished_downloads_smart_then_switches(paths):
    smart = FakeSmart()
    home, app, _, _ = make(paths, smart=smart)
    home.act(m.A_STRENGTH, "polished")
    assert smart.selected == 1 and app.cfg.refine.backend == "smart"
    assert saved()["refine"]["strength"] == "polished"


def test_polished_on_a_custom_server_keeps_the_server(paths):
    smart = FakeSmart()
    cfg = dataclasses.replace(Config(), refine=dataclasses.replace(Config().refine, backend="ollama"))
    home, app, _, _ = make(paths, cfg=cfg, smart=smart)
    home.act(m.A_STRENGTH, "polished")
    assert smart.selected == 0 and app.cfg.refine.backend == "ollama"


def test_the_hindi_script_choice_is_refused_until_this_build_has_it(paths):
    home, app, _, _ = make(paths)
    if m.script_supported(app.cfg):
        pytest.skip("this build has refine.hindi_script")
    assert home.act(m.A_SCRIPT, "roman") is False and not paths["config"].exists()


# ---- Settings ------------------------------------------------------------------------------------

def test_shortcut_key_and_mode_are_written_and_need_a_restart(paths):
    home, app, _, _ = make(paths)
    home.act(m.A_KEY, "right_option")
    home.act(m.A_MODE, "hold")
    assert saved()["hotkey"] == {"chord": "<alt_r>", "mode": "hold"}
    row = {r.id: r for r in home.settings_rows()}["shortcut"]
    assert row.note == t.RESTART_NOTE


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


def test_sounds_and_login_switch_through_the_menu_actions(paths):
    home, app, _, _ = make(paths)
    home.act(m.A_SOUNDS, False)
    assert saved()["audio"]["sound_effects"] is False and app.cfg.audio.sound_effects is False
    home.act(m.A_SOUNDS, False)   # already off: nothing flips back
    assert app.cfg.audio.sound_effects is False
    home.act(m.A_LOGIN, True)
    assert app.login.status() == mm.LOGIN_ON


def test_history_retention_applies_at_once_and_off_stops_saving_now(paths):
    home, app, _, engine = make(paths)
    home.act(m.A_HISTORY, "30")
    assert saved()["history"]["history_days"] == 30
    assert engine.session.history.history_days == 30 and engine.session.history.pruned == 1
    home.act(m.A_HISTORY, "forever")
    assert saved()["history"]["history_days"] == 0
    home.act(m.A_HISTORY, "off")
    assert saved()["history"]["enabled"] is False and engine.session.history.enabled is False
    assert {r.id: r for r in home.settings_rows()}["history"].note == t.RESTART_NOTE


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
                        lambda p: (_ for _ in ()).throw(AssertionError("read")))
    home.refresh()
    assert home.history_page().empty and home.words() == []
