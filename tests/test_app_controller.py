"""The controller: what each click does, when the engine starts, and that nothing prompts."""
import dataclasses
import itertools
import os
import types
from pathlib import Path

import pytest

from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource, run_now
from sayso import access, config, recorder
from sayso.app import controller as ctl, download, errors, guide as g, menu_model as mm, report
from sayso.app.engine import Engine, prepare_config
from sayso.app.permissions import LoginResult, MIC_GRANTED
from sayso.app.settings import StubSmartHook
from sayso.app.state import AppState
from sayso.config import Config
from sayso.hotkey import ChosenAppsOnlyError, HotkeyPermissionError
from sayso.stt.models import ModelDownloadError


class FakeEngine:
    def __init__(self, state):
        self.state, self.running, self.starts, self.stopped, self.applied = state, False, 0, 0, []
        self.session, self.session_state_value = None, "IDLE"
        self.waits_for_words, self.looks = False, 0

    def look_for_words(self):
        self.looks += 1

    def start(self):
        self.starts += 1
        self.running = True
        self.state.ready()
        return True

    def stop(self):
        self.stopped += 1

    def session_state(self):
        return self.session_state_value

    def apply_refine_backend(self, cfg, *, rebuild=False):
        self.applied.append(cfg.refine.backend)

    def apply_sounds(self, cfg):
        if self.session is not None:
            self.session.sounds.set_enabled(cfg.audio.sound_effects)


def fake_model(present=True):
    # no real disk or network: the guide's model is a fake
    return lambda cfg: FakeSource(present=present)


def make(perms=None, *, cfg=None, login=None, seen=False, source_present=True, load_cfg=None,
         run_async=run_now, marks=None, **kw):
    shell, state = FakeShell(), AppState()
    engine = FakeEngine(state)
    marks = [] if marks is None else marks   # an earlier run's, to stand for a restart
    kw.setdefault("smart", StubSmartHook())   # the real one downloads its model when chosen
    kw.setdefault("clock", itertools.count(0, ctl.ASK_S).__next__)   # so every tick asks
    c = ctl.AppController(shell, state=state, engine=engine, permissions=perms or FakePermissions(),
                          login=login or FakeLogin(), load_cfg=load_cfg or (lambda: cfg or Config()),
                          run_async=run_async, guide_seen=lambda: seen or bool(marks),
                          mark_guide_seen=lambda: marks.append(1),
                          model_source=fake_model(source_present), **kw)
    return c, shell, engine, state, marks


def granted():
    p = FakePermissions()
    p.grant_all()
    return p


def test_a_model_folder_sayso_may_not_open_does_not_stop_the_app(locked_folder, monkeypatch):
    """HF_HOME or HF_HUB_CACHE naming a folder Sayso may not open, in another person's home folder
    say: the app still starts (it stopped on a PermissionError while it built its guide), and the
    guide offers the download, with the real model source."""
    import huggingface_hub.constants

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(locked_folder / "hub"))
    cfg = config.load_config(None, {"stt.backend": "whisper"})
    shell, state = FakeShell(), AppState()
    c = ctl.AppController(shell, state=state, engine=FakeEngine(state),
                          permissions=FakePermissions(), login=FakeLogin(),
                          load_cfg=lambda: cfg, run_async=run_now, guide_seen=lambda: False,
                          mark_guide_seen=lambda: None, model_source=download.source_for)
    assert c.guide.download.source.folder() == locked_folder / "hub"
    assert c.guide.download.state == download.IDLE


def test_a_first_launch_with_nothing_granted_shows_the_guide_and_does_not_listen():
    c, shell, engine, state, marks = make()
    c.launch()
    assert shell.events == ["guide"] and marks == []   # only closing it marks it as seen
    assert engine.starts == 0 and state.snapshot().phase == "needs_setup"


def test_a_later_launch_with_setup_missing_opens_the_guide_again():
    """macOS offers to quit and reopen Sayso after Input Monitoring, and the guide says the same
    when a switch still shows as off. Without the guide only the small icon in the menu bar would
    say that something is missing, and the shortcut would do nothing."""
    from sayso.app import guide as g

    perms = granted()
    perms.im = False
    store = g.MemoryStore({"welcomed": True})
    c, shell, engine, state, marks = make(perms, seen=True, guide_store=store)
    c.launch()
    assert shell.events == ["guide"] and marks == [] and engine.starts == 0
    assert c.menu()[0].title == "Finish setting up Sayso"
    c.guide.resume()   # what the window does when it opens
    assert c.guide.step == g.INPUT_MONITORING


def test_a_permission_macos_took_back_opens_a_finished_guide_again():
    """An update can lose Accessibility: Sayso cannot paste, so the guide says what to turn on."""
    from sayso.app import guide as g

    perms = granted()
    perms.ax = False
    store = g.MemoryStore({"welcomed": True, "script_chosen": True, "tried": True,
                           "skipped": ["globe_key"]})
    c, shell, engine, state, _ = make(perms, seen=True, guide_store=store)
    c.launch()
    assert shell.events == ["guide"] and engine.starts == 0
    c.guide.resume()
    assert c.guide.step == g.ACCESSIBILITY


def test_access_for_chosen_apps_only_opens_the_guide_and_starts_nothing(macos):
    """macOS 27.3: Sayso could not paste, and nothing would say so."""
    macos(27, 3)
    perms = granted()
    perms.limited = True
    c, shell, engine, _, _ = make(perms, seen=True, guide_store=g.MemoryStore({"welcomed": True}))
    c.launch()
    assert shell.events == ["guide"] and engine.starts == 0
    c.guide.resume()
    assert c.guide.step == g.ACCESSIBILITY
    perms.limited = False
    c.guide.poll()
    c.tick()
    assert engine.starts == 1


def test_a_later_launch_with_a_missing_speech_model_opens_the_guide_again():
    c, shell, engine, state, _ = make(granted(), seen=True, source_present=False)
    c.launch()
    assert shell.events == ["guide"] and engine.starts == 0


@pytest.mark.parametrize("mistake", [errors.ConfigError("hotkey.mode is 'x'"),
                                     errors.ServerAddress("stt.remote_url needs https.")])
def test_a_mistake_in_the_settings_stands_on_the_first_page_until_they_can_be_read(mistake):
    """Every step went by the standard settings: Language display showed Devanagari as chosen and
    wrote it over "roman", and with a speech server in the file the guide asked for a download of
    574 MB. Only the buttons are used here, as a person has nothing else."""
    wrong, store, marks = [mistake], g.MemoryStore(), []

    def load():
        if wrong:
            raise wrong[0]
        return Config(refine=config.RefineCfg(hindi_script="roman"))

    def start(perms):
        c, shell, engine, state, _ = make(perms, load_cfg=load, guide_store=store, marks=marks)
        c.launch()
        c.guide.resume()                     # the window opens
        return c, shell, engine, state

    for perms in (FakePermissions(), granted()):   # closing it does not count while that stands
        c, shell, engine, state = start(perms)
        assert shell.events == ["guide"] and engine.starts == 0
        view = c.guide.view()
        assert view.heading == "Sayso is not running" and view.number == 1
        assert view.message.startswith(state.snapshot().error.title)
        assert (view.primary, view.secondary) == ("Try Again", "Open Settings Folder")
        assert not view.can_back and not view.can_skip and view.script_choice is None
        c.guide.skip(), c.guide.back()
        assert c.guide.primary() is False    # Try Again, and nothing is better yet
        assert c.guide.view() == view and store.data == {}
        assert shell.events == ["guide"]     # no alert on top of the page that says it already
        c.guide.secondary()
        assert ("folder", ctl.settings.settings_dir()) in shell.events
        c.guide_closed()
        assert marks == []

    wrong.clear()
    c.guide.primary()                        # Try Again
    assert c.guide.view().heading == g.HEADINGS[g.WELCOME]
    while c.guide.step != g.SCRIPT:
        c.guide.primary()
    assert c.guide.view().script_choice == "roman"
    c.guide_closed()
    assert marks == [1]


def test_a_new_mac_with_a_locked_settings_folder_shows_the_guide(locked_folder, monkeypatch):
    """A program that ran with sudo can leave ~/.config to root. Without the guide only the small
    icon in the menu bar would show that Sayso was started at all."""
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", locked_folder / "sayso" / "config.toml")
    c, shell, engine, *_ = make(granted(), load_cfg=prepare_config, guide_store=g.MemoryStore())
    c.launch()
    assert shell.events == ["guide"] and engine.starts == 0
    view = c.guide.view()
    assert view.number == 1 and view.message.startswith("Sayso cannot open your settings file")
    assert view.secondary == "Open Settings Folder"


@pytest.mark.parametrize("done", [
    {"welcomed": True},
    {"welcomed": True, "script_chosen": True, "tried": True, "skipped": ["globe_key"]}])
def test_a_guide_opened_by_hand_says_the_same_of_a_mistake_in_the_settings(done):
    """At such a start nothing but the standard settings is known. The menu says what is wrong, and
    for a server address an alert too. No button of the guide leads around it."""
    def broken():
        raise errors.ServerAddress("stt.remote_url needs https.")

    c, shell, engine, *_ = make(granted(), seen=True, load_cfg=broken,
                                guide_store=g.MemoryStore(done))
    c.launch()
    alert = ("alert", "Sayso", c.state.snapshot().error.help)
    assert shell.events == [alert]
    c.handle("retry")                        # the one in the menu
    assert shell.events == [alert, alert]
    for step in filter(c.guide.applies, g.STEPS):
        c.guide.go_to(step)
        view = c.guide.view()
        assert (view.heading, view.secondary) == ("Sayso is not running", "Open Settings Folder")
        assert not view.can_back and not view.can_skip
        c.guide.skip(), c.guide.back()
        assert c.guide.step == step


def test_an_engine_that_fails_at_once_does_not_hide_the_guide():
    from sayso.app import guide as g

    c, shell, engine, state, _ = make(granted(), guide_store=g.MemoryStore())
    engine.start = lambda: state.fail(RuntimeError("no speech model"), engine_stopped=True)
    c.launch()
    assert shell.events == ["guide"] and state.snapshot().error is not None


def test_launch_with_everything_granted_starts_listening_and_shows_nothing():
    c, shell, engine, state, _ = make(granted(), seen=True)
    c.launch()
    assert engine.starts == 1 and shell.events == []


def test_a_first_launch_with_everything_granted_still_shows_the_guide_and_listens():
    """A reinstall where macOS kept the permissions: the guide still offers Language display and
    Try it, and the engine starts anyway."""
    c, shell, engine, state, marks = make(granted(), guide_store=g.MemoryStore())
    c.launch()
    assert engine.starts == 1 and shell.events == ["guide"] and marks == []
    assert c.guide.setup_complete() and not c.guide.finished()


def test_the_guide_opens_at_every_start_until_the_person_closes_it():
    """Quit with the guide open, which macOS does too after Input Monitoring: nobody has said yet
    that the rest of the guide is not wanted. Once closed, it leaves a working Sayso alone."""
    from sayso.app import guide as g

    store, marks = g.MemoryStore(), []
    for _ in range(2):
        c, shell, engine, *_ = make(granted(), guide_store=store, marks=marks)
        c.launch()
        assert shell.events == ["guide"] and engine.starts == 1 and marks == []
    c.guide_closed()
    c.guide_closed()                       # opened from the menu and closed again
    assert marks == [1]
    c, shell, engine, *_ = make(granted(), guide_store=store, marks=marks)
    c.launch()
    assert shell.events == [] and engine.starts == 1


def test_closing_the_guide_too_early_does_not_lose_its_last_steps():
    """Closed while Input Monitoring is missing. The next day the guide is back, the person allows
    it and macOS restarts Sayso: Globe key, Language display and Try it are still to come."""
    perms, store, marks = granted(), g.MemoryStore(), []
    perms.im = False
    c, *_ = make(perms, guide_store=store, marks=marks)
    c.launch()
    c.guide_closed()
    assert marks == []
    perms.im = True
    c, shell, engine, *_ = make(perms, guide_store=store, marks=marks)
    c.launch()
    assert shell.events == ["guide"] and engine.starts == 1
    c.guide_closed()
    assert marks == [1]


def test_a_guide_closed_during_the_download_stays_closed_once_a_dictation_worked():
    """Its page says that the next steps can be done meanwhile. Then only waiting is left, so
    people close it. Sayso starts by itself and they dictate for days: at the next start it was
    back, at Try it."""
    store, marks = g.MemoryStore({"script_chosen": True}), []
    c, shell, engine, state, _ = make(granted(), source_present=False, guide_store=store,
                                      marks=marks)
    c.launch()
    c.guide.resume()
    source = c.guide.download.source
    c.guide_closed()                       # the model is still missing
    c.tick()
    assert marks == [] and engine.starts == 0
    source._present = True                 # it has arrived
    c.guide.download.look_again()
    c.tick()                               # Sayso starts by itself
    c.tick()
    assert engine.starts == 1 and marks == []
    state.observe_record({"status": "empty"})
    c.tick()
    assert marks == []                     # nothing was typed yet
    state.observe_record({"status": "ok", "refined": "Theek hai"})
    c.tick(), c.tick()
    assert marks == [1]


def test_a_guide_closed_before_its_question_about_hindi_words_asks_once_more():
    """Closed right on the page of the download, or of a permission. Nobody was asked then how
    Hindi words should look, and whoever dictated after it never was."""
    marks = []
    c, shell, engine, state, _ = make(granted(), source_present=False,
                                      guide_store=g.MemoryStore(), marks=marks)
    c.launch()
    c.guide_closed()
    c.guide.download.source._present = True
    c.guide.download.look_again()
    c.tick()
    state.observe_record({"status": "ok", "refined": "Theek hai"})
    c.tick(), c.tick()
    assert engine.starts == 1 and marks == []
    c.save_hindi_script("roman")              # answered on the Styles page: nothing left to ask
    c.tick()
    assert marks == [1]


@pytest.mark.parametrize("again", ["guide", "retry", "retry while Sayso runs"])
def test_an_early_closing_is_forgotten_when_the_guide_opens_again(again):
    """The person came back to it, and quits Sayso while it is open: that is no closing. Try Again
    opens it too, when a permission is missing."""
    perms, marks = granted(), []
    perms.ax = False
    c, shell, engine, state, _ = make(perms, guide_store=g.MemoryStore({"script_chosen": True}),
                                      marks=marks)
    c.launch()
    c.guide_closed()
    if again == "retry while Sayso runs":
        perms.ax = True
        c.tick()
        perms.ax = False
    c.handle(again.partition(" ")[0])
    assert shell.events == ["guide", "guide"]
    perms.ax = True
    c.tick()
    state.observe_record({"status": "ok", "refined": "Theek hai"})   # into the Try it box
    c.tick()
    assert engine.starts == 1 and marks == []


def test_closing_the_guide_of_a_sayso_that_does_not_run_does_not_count():
    """It could not start, or ended. The last steps still wait for a day on which it runs, and a
    dictation of before the closing does not stand for one after it."""
    marks = []
    c, shell, engine, state, _ = make(granted(), marks=marks,
                                      guide_store=g.MemoryStore({"script_chosen": True}))
    c.launch()
    state.observe_record({"status": "ok", "refined": "Theek hai"})
    engine.running = False
    state.fail(MemoryError("out of memory"), engine_stopped=True)
    c.guide_closed()
    c.tick()
    assert marks == []
    c.handle("retry")
    state.observe_record({"status": "ok", "refined": "Theek hai"})
    c.tick()
    assert engine.starts == 2 and marks == [1]


@pytest.mark.parametrize("start", ["takes a while", "fails at once"])
def test_a_guide_closed_long_ago_stays_closed_while_the_engine_starts(start):
    c, shell, engine, state, _ = make(granted(), seen=True, guide_store=g.MemoryStore())
    engine.start = state.starting if start == "takes a while" else (
        lambda: state.fail(RuntimeError("no speech model"), engine_stopped=True))
    c.launch()
    assert shell.events == []


def test_a_first_launch_with_a_finished_guide_shows_nothing():
    # The Globe key is not read at start-up, so a finished guide is one with it skipped.
    store = g.MemoryStore({"welcomed": True, "script_chosen": True, "tried": True,
                           "skipped": ["globe_key"]})
    c, shell, engine, state, marks = make(granted(), guide_store=store)
    c.launch()
    assert engine.starts == 1 and shell.events == [] and marks == []


def test_app_start_and_try_again_read_no_globe_or_dictation_setting():
    """Only the guide window, when it opens and while it is on screen, reads them."""
    perms = granted()
    c, shell, engine, state, _ = make(perms, seen=True)
    c.launch()
    c.tick()
    c.menu()
    c.handle("retry")
    c.tick()
    assert perms.globe_reads == 0 and perms.dictation_reads == 0


def test_launch_makes_no_permission_request():
    perms = FakePermissions()
    c, *_ = make(perms)
    c.launch()
    c.menu()
    c.tick()
    assert perms.calls == []


def in_settings(c, section, **choice):
    """What a click in Settings does with the settings the app holds."""
    c.cfg = dataclasses.replace(c.cfg, **{
        section: dataclasses.replace(getattr(c.cfg, section), **choice)})


@pytest.mark.parametrize("choice,said", [(dict(chord="<alt_r>"), "Hold right Option and"),
                                         (dict(mode="hold"), "Press Esc to cancel.")])
@pytest.mark.parametrize("by_hand", [False, True])
def test_the_guide_names_the_shortcut_sayso_starts_with(by_hand, choice, said):
    """The guide was made at launch. The shortcut may have changed before the setup was over, in
    Settings or in the file, and the start reads the file again."""
    permissions, in_file = FakePermissions(), [Config()]
    c, shell, engine, state, _ = make(permissions, load_cfg=lambda: in_file[0])
    c.launch()
    c.guide.go_to(g.INPUT_MONITORING)
    in_file[0] = dataclasses.replace(in_file[0], hotkey=dataclasses.replace(in_file[0].hotkey,
                                                                            **choice))
    if not by_hand:
        in_settings(c, "hotkey", **choice)
    permissions.grant_all()
    c.tick()
    assert engine.starts == 1 and c.cfg == in_file[0]
    assert c.guide.step == g.INPUT_MONITORING and shell.events == ["guide"]   # at launch
    c.guide.go_to(g.TRY_IT)
    view = c.guide.view()
    assert view.message.startswith(said) or view.detail == said
    assert c.guide.applies(g.GLOBE_KEY) == ("chord" not in choice)


def test_the_settings_file_is_read_again_only_when_the_setup_is_over(monkeypatch):
    """The timer asks five times a second. It does not look for the speech model each time
    either."""
    permissions, reads, looks = FakePermissions(), [], []
    c, shell, engine, state, _ = make(permissions, load_cfg=lambda: reads.append(1) or Config())
    c.launch()
    reads.clear()
    monkeypatch.setattr(FakeSource, "present", lambda self: looks.append(1) or self._present)
    for _ in range(5):
        c.tick()
    assert reads == looks == []
    permissions.grant_all()
    for _ in range(5):
        c.tick()
    assert reads == [1] and engine.starts == 1


def with_spare(c):
    """Beside a speech server Sayso needs another model than without one, for the times when the
    server does not answer. It is not there."""
    spare, without = FakeSource(present=False), c._model_source
    spare.label = "Spare model"
    c._model_source = lambda cfg: spare if cfg.stt.backend == "remote" else without(cfg)
    return spare


def on_server(cfg, yes=True):
    return dataclasses.replace(cfg, stt=dataclasses.replace(
        cfg.stt, backend="remote" if yes else Config().stt.backend))


@pytest.mark.parametrize("by_hand", [False, True])
def test_sayso_does_not_start_without_the_model_the_settings_need_by_then(by_hand):
    """A speech server was chosen before the setup was over, in Settings or in the file."""
    permissions, in_file = FakePermissions(), [Config()]
    c, shell, engine, state, _ = make(permissions, load_cfg=lambda: in_file[0])
    spare = with_spare(c)
    c.launch()
    in_file[0] = on_server(c.cfg)
    if not by_hand:
        c.cfg = in_file[0]
    permissions.grant_all()
    c.tick()
    c.tick()
    assert engine.starts == 0 and state.snapshot().phase == "needs_setup"
    assert spare.fetches == 0 and c.guide.status(g.MODEL) == g.TODO
    c.guide.go_to(g.MODEL)
    c.guide.download._run_async = run_now
    c.guide.primary()                    # Download
    c.tick()
    assert engine.starts == 1 and spare.fetches == 1


def test_a_speech_server_chosen_and_taken_back_during_the_setup_holds_nothing_up():
    """Sayso went on waiting for the server's spare model, which nobody needed any more."""
    permissions, in_file = FakePermissions(), [Config()]
    c, shell, engine, state, _ = make(permissions, load_cfg=lambda: in_file[0])
    spare = with_spare(c)
    c.launch()
    c.cfg = in_file[0] = on_server(c.cfg)
    c.tick()
    assert c.guide.status(g.MODEL) == g.TODO
    permissions.grant_all()
    c.tick()
    assert engine.starts == 0 and c.guide.download.source is spare
    c.cfg = in_file[0] = on_server(c.cfg, False)
    c.tick()
    assert engine.starts == 1 and spare.fetches == 0 and c.guide.download.source is not spare


def test_a_download_goes_on_while_the_settings_name_another_model():
    c, shell, engine, state, _ = make(source_present=False)
    c.launch()
    under_way, spare = downloading(c), with_spare(c)
    c.cfg = on_server(c.cfg)
    c.tick()
    assert c.guide.download.source is spare and under_way.state == download.DOWNLOADING
    c.cfg = on_server(c.cfg, False)
    c.tick()
    assert c.guide.download is under_way


def test_the_page_of_the_speech_model_says_what_the_model_is_for():
    c, *_ = make(source_present=False)
    with_spare(c)
    c.launch()
    c.guide.go_to(g.MODEL)
    for server in (False, True, False):
        c.cfg = on_server(c.cfg, server)
        c.tick()
        said = c.guide.view().message
        assert ("Nothing you say is sent." in said) != server
        assert ("when your speech server does not answer" in said) == server


@pytest.mark.parametrize("backend", ["auto", "whispercpp", "whisper"])
def test_without_a_server_the_page_says_that_nothing_is_sent(backend):
    c, *_ = make(source_present=False, cfg=Config(stt=config.SttCfg(backend=backend)))
    c.guide.go_to(g.MODEL)
    assert "Nothing you say is sent." in c.guide.view().message


def test_a_click_in_settings_leaves_the_message_of_a_failed_download_on_the_page():
    c, shell, engine, state, _ = make(source_present=False)
    c.launch()
    c.guide.go_to(g.MODEL)
    c.guide.download._set(state=download.FAILED, error="The download stopped.")
    before = c.guide.view()
    assert before.message == "The download stopped."
    in_settings(c, "recording_bar", position="left")
    c.tick()
    assert c.guide.view() == before


@pytest.mark.parametrize("when", ["at launch", "during the setup"])
@pytest.mark.parametrize("wrong,title", [
    (errors.ConfigError("bad"), "Your settings file has a mistake"),
    (errors.SettingsUnreadable("PermissionError"), "Sayso cannot open your settings file")])
def test_a_settings_file_that_is_no_good_is_said_and_can_be_put_right(wrong, title, when):
    permissions, problems = FakePermissions(), [wrong] if when == "at launch" else []

    def load():
        if problems:
            raise problems[0]
        return Config()

    c, shell, engine, state, _ = make(permissions, load_cfg=load)
    c.launch()
    problems[:] = [wrong]
    permissions.grant_all()
    c.tick()
    c.tick()
    c.handle("retry")
    error = state.snapshot().error
    assert engine.starts == 0 and error.title == title
    assert error.kind == errors.BAD_CONFIG   # the Styles and Settings pages offer no choices
    assert error.action == errors.ACTION_OPEN_SETTINGS_FOLDER
    assert [e for e in shell.events if e != "guide"] == []   # no alert on top
    problems.clear()
    c.handle("retry")
    assert engine.starts == 1 and state.snapshot().error is None


@pytest.mark.parametrize("text", ['[stt]\nwhispercpp_models_dir = "~Documents/models"\n',
                                  '[stt]\nwhispercpp_models_dir = " ~Documents/models"\n',
                                  "[hotkey]\nmode = " + "[" * 5000], ids=["folder", "space", "brackets"])
@pytest.mark.parametrize("when", ["at launch", "during the setup"])
def test_a_mistake_that_the_model_folder_cannot_be_read_past_is_said_too(when, text):
    """Sayso looks into a file that is no good a second time, for the folder of the models."""
    file, permissions = config.DEFAULT_CONFIG_PATH, FakePermissions()
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text if when == "at launch" else "", encoding="utf-8")

    def source(cfg):
        download.source_for(cfg)   # looks for the folder
        return FakeSource(present=True)

    shell, state = FakeShell(), AppState()
    engine = FakeEngine(state)
    c = ctl.AppController(shell, state=state, engine=engine, permissions=permissions,
                          login=FakeLogin(), run_async=run_now, guide_seen=lambda: True,
                          mark_guide_seen=lambda: None, model_source=source)
    c.launch()
    file.write_text(text, encoding="utf-8")
    permissions.grant_all()
    c.tick()
    assert engine.starts == 0 and state.snapshot().error.kind == errors.BAD_CONFIG
    file.write_text("", encoding="utf-8")
    c.handle("retry")
    assert engine.starts == 1 and state.snapshot().error is None


def test_an_error_nobody_expected_on_the_timer_is_said_and_does_not_leave_it(monkeypatch):
    """macOS calls a timer no more after an error, so the icon and the guide would stand still."""
    permissions = FakePermissions()
    c, shell, engine, state, _ = make(permissions)
    c.launch()
    permissions.grant_all()
    with monkeypatch.context() as m:
        m.setattr(c, "_load_cfg", lambda: 1 / 0)
        c.tick()
        c.tick()
    snap = state.snapshot()
    assert snap.phase == "stopped" and snap.error.kind == errors.OTHER and engine.starts == 0
    c.handle("retry")
    assert engine.starts == 1 and state.snapshot().error is None


def test_when_the_guide_finishes_the_engine_starts_on_the_next_tick():
    perms = FakePermissions()
    c, shell, engine, state, _ = make(perms, seen=True)
    c.launch()
    c.tick()
    assert engine.starts == 0
    perms.grant_all()
    c.tick()
    assert engine.starts == 1
    c.tick()
    assert engine.starts == 1   # only once


def test_tick_copies_the_session_state_to_the_icon():
    c, _, engine, state, _ = make(granted())
    c.launch()
    engine.session_state_value = "RECORDING"
    c.tick()
    assert state.snapshot().icon == "listening"
    engine.session_state_value = "PROCESSING"
    c.tick()
    assert state.snapshot().icon == "working"


def test_missing_words_are_looked_for_once_a_second_on_a_worker():
    """Only while the running session waits for them, and one look at a time: the file can be on a
    disk that takes its time."""
    now, jobs, busy = [0.0], [], []

    def run_async(fn):
        if busy:
            raise RuntimeError("can't start new thread")
        jobs.append(fn)

    c, _, engine, state, _ = make(granted(), run_async=run_async, clock=lambda: now[0])
    c.launch()
    jobs.clear()

    def looks_started(at):
        now[0] = at
        for _ in range(5):
            c.tick()
        started, jobs[:] = list(jobs), []
        return started

    assert looks_started(0.0) == []   # it has its words
    engine.waits_for_words = True
    first, = looks_started(0.0)
    assert engine.looks == 0 and looks_started(60.0) == []   # the first look still lasts
    first()
    assert engine.looks == 1 and looks_started(60.9) == []
    second, = looks_started(61.0)
    second()
    busy.append(1)
    assert looks_started(62.0) == []
    busy.clear()
    third, = looks_started(63.0)   # one that could not start does not end the looking
    third()
    state.stopped()
    assert looks_started(99.0) == []   # there is no session to give them to


def test_a_broken_config_is_an_error_at_launch_not_a_crash():
    def bad():
        raise errors.ConfigError("hotkey.mode is 'x'")

    shell, state = FakeShell(), AppState()
    c = ctl.AppController(shell, state=state, engine=FakeEngine(state), permissions=granted(),
                          login=FakeLogin(), load_cfg=bad, run_async=run_now,
                          guide_seen=lambda: True, model_source=fake_model())
    c.launch()
    assert state.snapshot().error.kind == errors.BAD_CONFIG
    assert c.engine.starts == 0


@pytest.mark.parametrize("typed", ["polished", "Light", ""])
def test_a_level_typed_as_the_value_is_a_mistake_in_the_settings_file(typed):
    """It used to be "Something went wrong", with a Check Setup that found nothing."""
    config.DEFAULT_CONFIG_PATH.write_text(f'[refine]\nbackend = "{typed}"\n', encoding="utf-8")
    c, _, engine, state, _ = make(granted(), seen=True, load_cfg=prepare_config)
    c.launch()
    error = state.snapshot().error
    assert (error.title, error.action) == ("Your settings file has a mistake",
                                           errors.ACTION_OPEN_SETTINGS_FOLDER)
    assert engine.starts == 0


@pytest.mark.parametrize("typed", ["polished", "Light", ""])
def test_choosing_light_repairs_a_level_typed_as_the_value(typed):
    """Light is ticked while Sayso refuses the file, because the defaults stand in for it. A click
    on it goes into the file all the same, and Try Again starts Sayso."""
    path = config.DEFAULT_CONFIG_PATH
    path.write_text(f'# mine\n[refine]\nbackend = "{typed}"\n', encoding="utf-8")
    c, shell, engine, state, _ = make(granted(), seen=True, load_cfg=prepare_config)
    c.launch()
    assert ticked(c) == ["tier:basic"] and engine.starts == 0
    c.handle("tier:basic")
    assert path.read_text(encoding="utf-8") == ('# mine\n[refine]\nbackend = "basic"\n'
                                                'strength = "light"\n')
    c.handle(mm.ACT_RETRY)
    assert state.snapshot().error is None and engine.starts == 1
    assert ticked(c) == ["tier:basic"] and shell.events == []


# A mistake that has nothing to do with clean-up, and clean-up turned off, with a server for it.
REFUSED = ('[hotkey]\nmode = "hodl"\n\n[refine]\nbackend = "openai"\nmodel = "my-model"\n'
           'base_url = "http://localhost:1234/v1"\nstrength = "off"\n')


@pytest.mark.parametrize("chosen, backend, strength", [
    ("tier:basic", "basic", "light"), ("tier:smart", "smart", "polished")])
def test_a_level_chosen_while_the_file_is_refused_runs_once_it_is_mended(chosen, backend, strength):
    """The defaults stand in for the file, so Sayso does not know that clean-up is off in it. The
    level that was clicked is the one that runs afterwards, not Off, and not half of the choice."""
    path = config.DEFAULT_CONFIG_PATH
    path.write_text(REFUSED, encoding="utf-8")
    c, shell, engine, state, _ = make(granted(), seen=True, load_cfg=prepare_config,
                                      smart=ReadySmart())
    c.launch()
    assert state.snapshot().error.kind == errors.BAD_CONFIG
    c.handle(chosen)
    c.handle(chosen)   # a second click changes nothing more
    mended = path.read_text(encoding="utf-8").replace("hodl", "hold")
    path.write_text(mended, encoding="utf-8")
    c.handle(mm.ACT_RETRY)
    assert state.snapshot().error is None and engine.starts == 1 and shell.events == []
    assert (c.cfg.refine.backend, c.cfg.refine.strength) == (backend, strength)
    assert ticked(c) == [chosen]
    assert mended == (REFUSED.replace("hodl", "hold").replace('"openai"', f'"{backend}"')
                      .replace('"off"', f'"{strength}"'))   # and nothing else was touched


def test_a_level_chosen_again_goes_into_a_refused_file_that_was_changed_in_between():
    path = config.DEFAULT_CONFIG_PATH
    path.write_text(REFUSED, encoding="utf-8")
    c, shell, *_ = make(granted(), seen=True, load_cfg=prepare_config, smart=ReadySmart())
    c.launch()
    c.handle("tier:smart")
    path.write_text(REFUSED, encoding="utf-8")
    c.handle("tier:smart")
    text = path.read_text(encoding="utf-8")
    assert 'backend = "smart"\n' in text and 'strength = "polished"\n' in text
    assert shell.events == []


def test_choosing_light_repairs_a_strength_typed_as_the_window_shows_it():
    path = config.DEFAULT_CONFIG_PATH
    path.write_text('[refine]\nstrength = "Light"\n', encoding="utf-8")
    c, shell, engine, state, _ = make(granted(), seen=True, load_cfg=prepare_config)
    c.launch()
    assert state.snapshot().error.kind == errors.BAD_CONFIG
    c.handle("tier:basic")
    c.handle(mm.ACT_RETRY)
    assert state.snapshot().error is None and engine.starts == 1 and shell.events == []
    assert config.load_config(path).refine.strength == "light"


def test_polished_is_not_downloaded_when_a_refused_file_cannot_take_the_strength(monkeypatch):
    """Both halves of the choice are checked before the download, not only the level."""
    path = config.DEFAULT_CONFIG_PATH
    path.write_text(REFUSED, encoding="utf-8")
    write = ctl.settings.set_config_value

    def no_strength(path, section, key, value, **kw):
        if key == "strength":
            raise ctl.settings.UnsafeSettingsChange("refine.strength")
        write(path, section, key, value, **kw)

    monkeypatch.setattr(ctl.settings, "set_config_value", no_strength)
    smart = DownloadingSmart()
    c, shell, *_ = make(granted(), seen=True, load_cfg=prepare_config, smart=smart)
    c.launch()
    c.handle("tier:smart")
    assert smart.downloads == 0 and [e[0] for e in shell.events] == ["alert"]
    assert path.read_text(encoding="utf-8") == REFUSED


@pytest.mark.parametrize("text, mode", [
    ("[refine\n", 0o600),
    pytest.param('[refine]\nbackend = "smart"\n', 0o000, marks=pytest.mark.skipif(
        os.geteuid() == 0, reason="root reads every file"))], ids=["not TOML", "not allowed to open"])
def test_choosing_light_says_so_when_the_file_cannot_take_it(text, mode):
    path = config.DEFAULT_CONFIG_PATH
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    try:
        c, shell, engine, *_ = make(granted(), seen=True, load_cfg=prepare_config)
        c.launch()
        assert ticked(c) == ["tier:basic"]   # the default: nobody could read what the file says
        c.handle("tier:basic")
        assert [e[0] for e in shell.events] == ["alert"] and engine.applied == []
    finally:
        path.chmod(0o600)
    assert path.read_text(encoding="utf-8") == text


def test_choosing_light_again_writes_nothing_once_the_file_is_mended():
    path = config.DEFAULT_CONFIG_PATH
    path.write_text('[refine]\nbackend = "polished"\n', encoding="utf-8")
    c, _, _, state, _ = make(granted(), seen=True, load_cfg=prepare_config)
    c.launch()
    path.write_text("[audio]\nsound_effects = false\n", encoding="utf-8")
    c.handle(mm.ACT_RETRY)
    assert state.snapshot().error is None
    c.handle("tier:basic")
    assert path.read_text(encoding="utf-8") == "[audio]\nsound_effects = false\n"


def test_choosing_a_tier_writes_the_config_and_switches_live():
    c, shell, engine, *_ = make(granted(), cfg=openai_cfg())
    c.handle("tier:basic")
    assert config.load_config(config.DEFAULT_CONFIG_PATH).refine.backend == "basic"
    assert engine.applied == ["basic"] and shell.events == []


def test_choosing_smart_goes_to_the_stub_and_changes_nothing():
    c, shell, engine, *_ = make(granted(), smart=StubSmartHook())
    c.handle("tier:smart")
    assert not config.DEFAULT_CONFIG_PATH.exists() and engine.applied == []
    assert shell.events == [("alert", "Polished Clean-up", "Polished clean-up is not available in this version yet.")]


def test_smart_uses_a_supplied_hook():
    class Hook:
        def present(self):
            return True

        def view(self):
            return None

        def select(self, on_ready, on_message):
            on_message("hooked")

        def cancel(self):
            pass

        def unwant(self):
            pass

        def claim(self):
            return False

    c, shell, *_ = make(granted(), smart=Hook())
    assert any(i.title == "Polished" for i in c.menu())
    c.handle("tier:smart")
    assert shell.events[-1] == ("alert", "Polished Clean-up", "hooked")


def test_open_at_login_toggles_and_explains_a_failure():
    login = FakeLogin()
    c, shell, *_ = make(granted(), login=login)
    c.handle("login")
    assert login.calls == [True] and shell.events == []
    c.handle("login")
    assert login.calls == [True, False]
    bad = FakeLogin(result=LoginResult(False, "not signed, add it by hand"))
    c2, shell2, *_ = make(granted(), login=bad)
    c2.handle("login")
    assert shell2.events == [("alert", "Open at Login", "not signed, add it by hand")]


def test_open_at_login_that_needs_approval_says_where():
    class Pending(FakeLogin):
        def set_enabled(self, enabled):
            self._status = mm.LOGIN_NEEDS_APPROVAL
            return LoginResult(True)

    perms = granted()
    c, shell, *_ = make(perms, login=Pending())
    c.handle("login")
    assert "System Settings > General > Login Items & Extensions" in shell.events[-1][2]
    assert perms.calls == []                         # Cancel: nothing opens
    shell.alert_answer = True
    c.handle("login")
    assert perms.calls == ["open:LoginItems"]        # Open System Settings


def test_open_settings_folder_creates_it_and_opens_it(tmp_path, monkeypatch):
    assert ctl.settings.settings_dir() == config.DEFAULT_CONFIG_PATH.parent
    folder = tmp_path / "not" / "there" / "yet"
    monkeypatch.setattr(ctl.settings, "settings_dir", lambda: folder)
    c, shell, *_ = make(granted())
    c.handle("open_settings")
    assert shell.events == [("folder", folder)] and folder.is_dir()


def test_open_settings_folder_opens_the_nearest_one_when_it_cannot_be_made(tmp_path, monkeypatch):
    """A file is in the place of the folder above it."""
    (tmp_path / "taken").write_text("a file", encoding="utf-8")
    c, shell, *_ = make(granted())
    monkeypatch.setattr(ctl.settings, "settings_dir", lambda: tmp_path / "taken" / "sayso")
    c.handle("open_settings")
    assert shell.events == [("folder", tmp_path)]


def test_about_and_quit():
    c, shell, engine, *_ = make(granted())
    c.handle("about")
    kind, version, credits = shell.events[-1]
    assert kind == "about" and version == mm.about_version() and "Runs on this Mac" in credits
    c.handle("quit")
    assert engine.stopped == 1 and shell.events[-1] == "quit"


def test_open_download_page_hands_the_page_to_the_browser_and_does_nothing_else():
    c, shell, engine, state, _ = make(granted())
    before = state.snapshot()
    c.handle("download_page")
    assert shell.events == [("link", "https://github.com/syahi-labs/sayso/releases/latest")]
    assert engine.starts == 0 and engine.stopped == 0 and state.snapshot() == before


def test_nothing_but_its_own_item_opens_the_download_page():
    """No start, no tick, no other item: Sayso looks for a newer version only when it is asked."""
    c, shell, engine, state, _ = make(granted(), check_runner=lambda cfg, last: [])
    c.launch()
    for _ in range(5):
        c.tick()
        c.menu()
    for item in c.menu():
        if item.action and item.action != mm.ACT_DOWNLOAD_PAGE:
            c.handle(item.action)
    assert "quit" in shell.events                     # so every other item was really clicked
    assert not [e for e in shell.events if e[0] == "link"]


def test_quit_still_quits_when_stopping_the_engine_fails():
    c, shell, engine, *_ = make(granted())
    engine.stop = lambda: (_ for _ in ()).throw(RuntimeError("wedged"))
    try:
        c.handle("quit")
    except Exception:
        pass
    assert "quit" in shell.events


def test_the_guide_item_shows_the_guide():
    c, shell, *_ = make(granted())
    c.handle("guide")
    c.handle("fix:guide")
    assert shell.events == ["guide", "guide"]


def test_try_again_after_a_failed_start_reads_the_settings_again_and_starts():
    c, shell, engine, state, _ = make(
        granted(), load_cfg=lambda: config.load_config(config.DEFAULT_CONFIG_PATH))
    state.fail("boom", engine_stopped=True)
    config.DEFAULT_CONFIG_PATH.write_text("[audio]\nmax_seconds = 60.0\n", encoding="utf-8")
    c.handle("retry")
    assert engine.starts == 1 and state.snapshot().error is None and shell.events == []
    assert c.cfg.audio.max_seconds == 60.0


@pytest.mark.parametrize("corrected", ["[history]\nhistory_days = 90\n", None],
                         ids=["corrected", "deleted"])
def test_try_again_after_a_mistake_in_the_settings_file_is_gone_starts_sayso(corrected):
    """The old message was taken for a new one, so only opening Sayso again helped."""
    config.DEFAULT_CONFIG_PATH.write_text("[history\nhistory_days = 90\n", encoding="utf-8")
    c, shell, engine, state, _ = make(granted(), seen=True, load_cfg=prepare_config)
    c.launch()
    c.handle("retry")   # nothing is corrected yet
    assert state.snapshot().error.kind == errors.BAD_CONFIG and engine.starts == 0
    config.DEFAULT_CONFIG_PATH.unlink()
    if corrected is not None:
        config.DEFAULT_CONFIG_PATH.write_text(corrected, encoding="utf-8")
    c.handle("retry")
    assert engine.starts == 1 and state.snapshot().error is None and shell.events == []


@pytest.mark.parametrize("phase", ["starting", "ready"])
def test_try_again_while_sayso_runs_starts_nothing_and_reads_nothing(phase):
    """A failed dictation leaves Sayso running. Try Again took that for one that is stopping."""
    reads = []
    c, shell, engine, state, _ = make(granted(), load_cfg=lambda: reads.append(1) or Config())
    engine.running = True
    getattr(state, phase)()
    if phase == "ready":
        state.fail("no microphone")   # one dictation: the phase stays ready
    reads.clear()
    c.handle("retry")
    snap = state.snapshot()
    assert snap.error is None and snap.phase == phase
    assert shell.events == [] and reads == [] and engine.starts == 0


@pytest.mark.parametrize("missing", ["a permission", "the speech model"])
def test_try_again_while_sayso_runs_opens_the_guide_when_something_is_missing(missing):
    """Taken away since the start. With the message gone the menu says Ready, and the next press
    fails again."""
    reads, permissions = [], granted()
    c, shell, engine, state, _ = make(permissions, load_cfg=lambda: reads.append(1) or Config())
    engine.running = True
    state.ready()
    state.fail("no microphone")
    if missing == "a permission":
        permissions.ax = False
    else:
        c.guide.download.source._present = False
    reads.clear()
    c.handle("retry")
    snap = state.snapshot()
    assert [e for e in shell.events if e != "refresh_guide"] == ["guide"]
    assert not c.guide.setup_complete()
    assert snap.error is None and snap.phase == "ready"   # it still runs
    assert reads == [] and engine.starts == 0


def a_start_that_found_no_model(c, engine, state):
    """It was there at launch, so the guide has nothing left to do. The start found it damaged."""
    c.guide.primary()   # past Welcome
    c.launch()
    c.guide.download.source._present = False
    engine.running = False
    state.fail(ModelDownloadError("the speech model is damaged"), engine_stopped=True)
    error = state.snapshot().error
    assert (error.kind, error.action) == (errors.MODEL_MISSING, errors.ACTION_OPEN_GUIDE)
    return mm.ACT_FIX_PREFIX + error.action


def test_open_setup_guide_after_a_damaged_model_leads_to_the_download():
    """The guide said "You are ready". Only Try Again led to the download."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    click = a_start_that_found_no_model(c, engine, state)
    before = engine.starts
    c.handle(click)
    assert "guide" in shell.events
    c.guide.resume()   # the window does so when it opens
    assert c.guide.step == g.MODEL
    assert c.guide.view().primary == "Download" and engine.starts == before
    c.guide.primary()
    c.tick()
    assert engine.starts == before + 1 and state.snapshot().error is None


# The button in Check Setup does the same as the line in the menu.
WAYS = pytest.mark.parametrize("way", [mm.ACT_GUIDE, "its window was open"])


@WAYS
def test_every_way_to_the_guide_leads_to_the_download_when_the_model_is_gone(way):
    """Check Setup says "Choose Setup Guide to download it.", and the guide said "You are ready"."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    a_start_that_found_no_model(c, engine, state)
    before = engine.starts
    if way == mm.ACT_GUIDE:
        c.handle(way)
    c.guide.resume()   # the window does so when it opens or is shown again
    assert c.guide.step == g.MODEL and c.guide.view().primary == "Download"
    assert engine.starts == before


def a_start_without(what, c, engine, state):
    """The start fails for want of `what`, with the guide's window open since before it. Returns how
    it comes back."""
    if what == "the speech model":
        a_start_that_found_no_model(c, engine, state)
        return lambda: (c.guide.primary(), c.guide.primary())   # Download, then Continue
    c.guide.primary()   # past Welcome
    c.launch()
    c.permissions.ax = engine.running = False
    state.fail(HotkeyPermissionError("accessibility"), engine_stopped=True)

    def allow():
        c.permissions.ax = True
        c.guide.poll()   # the open window does so once a second
    return allow


MISSING = pytest.mark.parametrize("what", ["the speech model", "a permission"])


@MISSING
@WAYS
def test_sayso_starts_once_the_guide_brought_what_was_missing(what, way):
    """Only Open Setup Guide and Try Again did that. Else Try it said "Starting…" for good."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    bring = a_start_without(what, c, engine, state)
    before = engine.starts
    if way == mm.ACT_GUIDE:
        c.handle(way)
    c.guide.resume()
    for _ in range(3):
        c.tick()
    assert engine.starts == before and state.snapshot().error is not None
    bring()
    c.tick()
    assert engine.starts == before + 1 and state.snapshot().error is None


def test_a_permission_that_comes_back_starts_sayso_with_no_window_open():
    """Somebody gives it back in System Settings. Sayso only started when the menu was opened."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    c.launch()
    c.permissions.ax = engine.running = False
    state.fail(HotkeyPermissionError("accessibility"), engine_stopped=True)
    c.tick()
    before = engine.starts
    c.permissions.ax = True
    c.tick()
    assert engine.starts == before + 1 and state.snapshot().error is None


CANNOT_PASTE = "Sayso cannot paste: it needs full access"


def test_a_start_refused_for_chosen_apps_only_comes_as_soon_as_access_is_full(macos):
    """macOS 27.3. The menu reads the permission each time it opens, and says why Sayso does not run
    until it does."""
    macos(27, 3)
    c, _, engine, state, _ = make(granted(), seen=True)
    c.launch()
    c.permissions.limited, engine.running = True, False
    state.fail(ChosenAppsOnlyError(), engine_stopped=True)
    c.tick()
    before = engine.starts
    c.permissions.limited = False
    assert c.menu()[0].title == CANNOT_PASTE and engine.starts == before
    c.tick()
    assert engine.starts == before + 1 and state.snapshot().error is None


@pytest.mark.parametrize("taken", ["for the whole Mac", "altogether"])
def test_the_menu_follows_a_permission_that_changes_while_sayso_runs(macos, taken):
    """It said "Ready. Hold Fn to talk." right above "Finish Setup…"."""
    macos(27, 3)
    c, shell, engine, _, _ = make(granted(), seen=True)
    c.launch()
    ready = c.menu()[0].title
    assert ready.startswith("Ready")
    c.permissions.limited, c.permissions.ax = True, taken == "for the whole Mac"
    header, button, again = c.menu()[:3]
    assert (header.title, button.title, again.title) == (CANNOT_PASTE, "Open Setup Guide", "Try Again")
    c.handle(again.action)
    assert "guide" in shell.events and c.menu()[0].title == CANNOT_PASTE and engine.starts == 1
    c.permissions.limited, c.permissions.ax = False, True
    assert c.menu()[0].title == ready


@pytest.mark.parametrize("nothing_missing", [True, False])
@pytest.mark.parametrize("said", ["by the menu", "by a dictation"])
def test_what_the_menu_says_about_the_permission_goes_when_sayso_ended_for_another_reason(
        macos, said, nothing_missing):
    """Given back in System Settings while nobody looked, and then the listener ended by itself."""
    macos(27, 3)
    c, _, engine, state, _ = make(granted(), seen=True)
    c.launch()
    c.permissions.limited = True
    if said == "by the menu":
        assert c.menu()[0].title == CANNOT_PASTE
    else:
        state.observe_record({"status": "ok", "refined": "Kal milte hain.", "code": "copied_limited"})
    c.permissions.limited = engine.running = False
    c.permissions.im = nothing_missing
    state.stopped()
    c.tick()
    assert [item.title for item in c.menu()[:2]] == [
        "Not running", "Try Again" if nothing_missing else "Finish Setup…"]


@pytest.mark.parametrize("missing", ["limited", "ax"])
def test_what_the_menu_says_about_the_permission_stays_while_it_is_missing(macos, missing):
    """The listener ended by itself, and Sayso still may not paste: that is what the person can change."""
    macos(27, 3)
    c, _, engine, state, _ = make(granted(), seen=True)
    c.launch()
    setattr(c.permissions, missing, missing == "limited")
    assert c.menu()[0].title == CANNOT_PASTE
    engine.running = False
    state.stopped()
    c.tick()
    assert [item.title for item in c.menu()[:2]] == [CANNOT_PASTE, "Open Setup Guide"]


def test_a_start_refused_for_chosen_apps_only_waits_for_input_monitoring_too(macos):
    """Access is full again, and the reason stays all the same: without it no start would wait."""
    macos(27, 3)
    c, _, engine, state, _ = make(granted(), seen=True)
    c.launch()
    c.permissions.limited, c.permissions.im, engine.running = True, False, False
    state.fail(ChosenAppsOnlyError(), engine_stopped=True)
    c.tick()
    before = engine.starts
    c.permissions.limited = False
    c.tick()
    assert engine.starts == before
    c.permissions.im = True
    c.tick()
    assert engine.starts == before + 1


def test_a_message_that_is_not_about_the_paste_stays_when_sayso_ended():
    """Only what the menu says about the permission to paste goes with full access."""
    c, _, engine, state, _ = make(granted(), seen=True)
    c.launch()
    state.observe_record({"status": "error", "code": "mic_permission", "error": "no audio"})
    engine.running = False
    state.stopped()
    c.tick()
    assert c.menu()[0].title == "No audio from the microphone"


def test_a_dictation_that_fails_late_does_not_keep_sayso_from_starting_again():
    """Accessibility goes while a dictation is being written. The person clicks the reason in the
    menu, then the dictation fails, and then the permission is given back."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    c.launch()
    c.permissions.ax = engine.running = False
    state.fail(HotkeyPermissionError("accessibility"), engine_stopped=True)
    c.handle(mm.ACT_FIX_PREFIX + errors.ACTION_OPEN_GUIDE)
    state.observe_record({"status": "error", "error": "boom"})
    c.tick()
    assert engine.starts == 1 and state.snapshot().phase == "needs_setup"
    c.permissions.ax = True
    c.tick()
    assert engine.starts == 2 and c.guide.view().heading != g.NOT_RUNNING


@pytest.mark.parametrize("when", ["during the setup", "after a start that failed"])
def test_waiting_for_a_permission_asks_macos_only_now_and_then(when, monkeypatch):
    """At every tick, two of the three questions kept macOS's own service for them busy all day, on
    a Mac where nobody answers. What the open guide has seen counts at the next tick."""
    now, asked, permissions = [5000.0], [], granted()   # the Mac runs for a while already
    permissions.ax = when != "during the setup"
    c, shell, engine, state, _ = make(permissions, seen=True, clock=lambda: now[0])
    c.launch()
    if when != "during the setup":
        permissions.ax = engine.running = False
        state.fail(HotkeyPermissionError("accessibility"), engine_stopped=True)
    monkeypatch.setattr(permissions, "accessibility_status", lambda: asked.append(now[0])
                        or (access.FULL if permissions.ax else access.MISSING))
    for _ in range(100):                      # twenty seconds
        c.tick()
        now[0] += 0.2
    assert 9 <= len(asked) <= 11 and engine.starts == (when != "during the setup")
    now[0] = c._next_ask - 1.0                # not yet time to ask again
    permissions.ax = True
    c.tick()
    before = engine.starts
    c.guide.poll()                            # the open window does so once a second
    c.tick()
    assert engine.starts == before + 1


def test_an_open_guide_learns_that_the_speech_model_is_gone():
    """Try it is on show while a start finds the model damaged. Nobody looked at the file again, so
    the page did not lead to the download."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    a_start_that_found_no_model(c, engine, state)
    c.guide.go_to(g.TRY_IT)
    c.tick()
    assert c.guide.view().message == g.STEP_OPEN and c.guide.view().primary_enabled
    assert not c.guide.primary()
    assert c.guide.step == g.MODEL and c.guide.view().primary == "Download"


def test_a_start_by_itself_goes_by_the_settings_as_they_are_now():
    """They can change while the model downloads, in Settings or in the file."""
    now = [Config()]
    c, shell, engine, state, _ = make(granted(), seen=True, load_cfg=lambda: now[0])
    bring = a_start_without("the speech model", c, engine, state)
    c.guide.resume()
    c.tick()
    now[0] = dataclasses.replace(now[0], hotkey=dataclasses.replace(now[0].hotkey, mode="hold"))
    bring()
    c.tick()
    assert state.snapshot().error is None and c.guide.hotkey_mode == "hold"


@MISSING
def test_a_start_that_fails_again_is_not_tried_for_ever(what):
    """Nothing is missing by what the guide can see, and still it fails: the menu says why."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    bring = a_start_without(what, c, engine, state)
    c.guide.resume()
    c.tick()
    bring()
    c.tick()
    starts, error = engine.starts, HotkeyPermissionError("input monitoring")
    engine.running = False
    state.fail(error, engine_stopped=True)
    for _ in range(5):
        c.tick()
    assert engine.starts == starts and state.snapshot().error is not None


def test_what_was_missing_once_does_not_start_sayso_after_a_later_failure():
    """It came back by Try Again. The next failure has nothing to do with it."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    bring = a_start_without("the speech model", c, engine, state)
    c.guide.resume()
    c.tick()
    bring()
    c.handle(mm.ACT_RETRY)
    state.ready()
    c.tick()
    starts = engine.starts
    engine.running = False
    state.fail(HotkeyPermissionError("input monitoring"), engine_stopped=True)
    c.tick()
    assert engine.starts == starts and state.snapshot().error is not None


def test_a_start_that_is_still_ending_is_left_alone():
    """The engine says no then, and Try Again says so in a message. Nobody asked here."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    bring = a_start_without("the speech model", c, engine, state)
    engine.running, engine.start = True, lambda: False
    c.guide.resume()
    c.tick()
    bring()
    c.tick()
    assert not [e for e in shell.events if e[0] == "alert"]
    assert state.snapshot().error is not None


def test_the_guide_does_not_put_right_what_is_wrong_with_the_settings():
    """That message comes with its own button. Here it would come up out of nowhere."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    bring = a_start_without("the speech model", c, engine, state)
    state.fail(errors.ServerAddress("stt.remote_url must begin with https://"), engine_stopped=True)
    before = engine.starts
    c.guide.resume()
    c.tick()
    bring()
    c.tick()
    assert engine.starts == before and state.snapshot().error is not None


def test_the_timer_lives_on_when_that_start_goes_wrong():
    """After an error that leaves the timer macOS calls it no more: no icon, no bar, no start."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    bring = a_start_without("the speech model", c, engine, state)
    c.guide.resume()
    c.tick()
    bring()

    def no_thread():
        raise RuntimeError("can't start new thread")
    engine.start = no_thread
    c.tick()
    assert state.snapshot().phase == "stopped" and state.snapshot().error is not None


def test_the_guide_from_the_menu_starts_nothing():
    """Only the button of an error means "put this right"."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    a_start_that_found_no_model(c, engine, state)
    before = engine.starts, state.snapshot()
    c.handle(mm.ACT_GUIDE)
    assert "guide" in shell.events and (engine.starts, state.snapshot()) == before


def test_open_setup_guide_after_a_failed_dictation_does_not_start_sayso_again():
    c, shell, engine, state, _ = make(granted(), seen=True)
    c.launch()
    state.ready()
    state.fail(HotkeyPermissionError("accessibility"))
    before = engine.starts
    c.handle(mm.ACT_FIX_PREFIX + state.snapshot().error.action)
    assert "guide" in shell.events and engine.starts == before
    assert state.snapshot().error is not None


FAILED = pytest.mark.parametrize("failed", ["a dictation", "the start"])


def try_again_after(failed, c, engine, state):
    """A dictation that fails leaves Sayso running. After a start that fails it does not run."""
    engine.running = failed == "a dictation"
    if engine.running:
        state.ready()
    state.fail(MemoryError("0.5 GB free"), engine_stopped=not engine.running)
    c.handle("retry")
    assert engine.running and state.snapshot().error is None


@FAILED
@pytest.mark.parametrize("step", g.STEPS)
@pytest.mark.parametrize("globe", [2, OSError("no such setting")])
def test_try_again_changes_nothing_on_an_open_guide(globe, step, failed):
    """It went back to its first open step, and a choice that was not saved yet was lost."""
    permissions = granted()
    permissions.globe, permissions.dictation = globe, True
    c, shell, engine, state, _ = make(permissions)
    engine.start()
    c.guide.poll()   # what the window does while it is on screen
    c.guide.go_to(step)
    c.guide.choose_script("roman")
    on_show = c.guide.view()
    assert on_show.step == step != c.guide.current_step() or step == g.WELCOME
    try_again_after(failed, c, engine, state)
    assert c.guide.view() == on_show and shell.events == []
    assert c.guide.script_choice == "roman" and c.cfg.refine.hindi_script == "devanagari"


@pytest.mark.parametrize("saved", [False, True])
def test_try_again_after_a_failed_start_shows_the_script_the_settings_file_has_now(saved):
    """A choice that is saved, or that nobody made, does not hide what the file says."""
    in_file = ["devanagari"]
    c, shell, engine, state, _ = make(granted(), load_cfg=lambda: Config(
        refine=config.RefineCfg(hindi_script=in_file[0])))
    c.guide.go_to(g.SCRIPT)
    if saved:
        c.guide.choose_script("roman")
        c.guide.primary()               # Continue saves it. The file is changed by hand after that
        assert c.guide.script_choice == c.cfg.refine.hindi_script == "roman"
    else:
        in_file[0] = "roman"
    try_again_after("the start", c, engine, state)
    assert c.guide.script_choice == in_file[0]


def choice_not_saved(c, monkeypatch):
    """The Language display step before and after a Continue that could not save the choice."""
    c.guide.go_to(g.SCRIPT)
    before = c.guide.view()
    with monkeypatch.context() as m:
        m.setattr(c.guide, "_save_script", lambda script: 1 / 0)
        c.guide.primary()
    after = c.guide.view()
    assert after != before and c.guide.step == g.SCRIPT
    return before, after


@FAILED
def test_try_again_takes_an_old_message_off_the_page(failed, monkeypatch):
    c, shell, engine, state, _ = make(granted())
    before, _ = choice_not_saved(c, monkeypatch)
    try_again_after(failed, c, engine, state)
    assert c.guide.view() == before


def test_a_start_by_itself_leaves_the_message_on_the_page(monkeypatch):
    """The choice is still not saved, and nobody asked for another try."""
    permissions = FakePermissions()
    c, shell, engine, state, _ = make(permissions)
    c.launch()
    _, after = choice_not_saved(c, monkeypatch)
    permissions.grant_all()
    c.tick()
    assert engine.starts == 1 and c.guide.view() == after


@FAILED
def test_after_try_again_only_a_new_dictation_counts_as_the_try(failed):
    c, shell, engine, state, _ = make(granted())
    engine.start()
    state.observe_record({"status": "ok", "refined": "Kal tak bhej dena."})
    c.guide.go_to(g.TRY_IT)
    try_again_after(failed, c, engine, state)
    c.guide.poll()
    assert c.guide.status(g.TRY_IT) == g.TODO
    state.observe_record({"status": "ok", "refined": "Kal tak bhej dena."})
    c.guide.poll()
    assert c.guide.status(g.TRY_IT) == g.DONE


@FAILED
def test_done_right_after_try_again_closes_the_guide(failed):
    """The Globe key setting is read by the open window once a second. Until then the step
    counted as open, and Done went there."""
    store = g.MemoryStore({"welcomed": True, "script_chosen": True, "tried": True})
    c, shell, engine, state, _ = make(granted(), guide_store=store)
    engine.start()
    c.guide.resume()
    assert c.guide.step == g.FINISHED
    try_again_after(failed, c, engine, state)
    assert c.guide.primary()


def test_try_again_while_sayso_runs_names_the_shortcut_that_runs():
    """One chosen in Settings meanwhile works only after Sayso is opened again."""
    def with_chord(chord):
        return Config(hotkey=dataclasses.replace(Config().hotkey, chord=chord))

    c, shell, engine, state, _ = make(granted(), cfg=with_chord("<fn>"))
    engine.start()
    c.guide.go_to(g.TRY_IT)
    said = c.guide.view().message
    assert "Hold Fn" in said
    c.cfg = with_chord("<alt_r>")
    try_again_after("a dictation", c, engine, state)
    assert c.guide.view().message == said


def test_try_again_while_sayso_runs_asks_for_no_model_of_a_server_chosen_meanwhile():
    """The Sayso that runs turns speech into text on this Mac."""
    c, shell, engine, state, _ = make(granted(), seen=True)
    spare = with_spare(c)
    c.launch()
    c.cfg = on_server(c.cfg)
    c.tick()
    try_again_after("a dictation", c, engine, state)
    assert shell.events == [] and c.guide.download.source is not spare


@FAILED
def test_try_again_leaves_a_page_whose_step_is_gone(failed):
    """Speech comes from a server now, so there is no model to fetch. The first open step is on
    show, and not one that is done."""
    c, shell, engine, state, _ = make(granted(), guide_store=g.MemoryStore(
        {"welcomed": True, "script_chosen": True}))
    engine.start()
    c.guide.resume()
    c.guide.go_to(g.MODEL)
    c._model_source = lambda cfg: None
    try_again_after(failed, c, engine, state)
    assert c.guide.view().step == g.TRY_IT


def downloading(c):
    """The guide's download, which stays under way."""
    c.guide.download._run_async = lambda work: None
    assert c.guide.download.start()
    return c.guide.download


@pytest.mark.parametrize("phase", ["download", "verify"])
@pytest.mark.parametrize("running", [True, False])
def test_try_again_leaves_a_download_alone(running, phase):
    c, shell, engine, state, _ = make(granted(), source_present=False)
    under_way, engine.running = downloading(c), running
    under_way._report(phase, 1, 2)
    if running:
        state.ready()
    state.fail("it failed", engine_stopped=not running)
    c.handle("retry")
    assert c.guide.download is under_way and shell.events[-1] == "guide" and engine.starts == 0


@pytest.mark.parametrize("change", [dict(label="Another model"), dict(directory=Path("/elsewhere"))])
def test_a_download_of_what_the_settings_no_longer_need_is_not_the_guides(change):
    c, shell, engine, state, _ = make(granted(), source_present=False)
    under_way, needed = downloading(c), FakeSource(present=False)
    vars(needed).update(change)
    c._model_source = lambda cfg: needed
    state.fail("bad config", engine_stopped=True)
    c.handle("retry")
    assert c.guide.download is not under_way and c.guide.download.source is needed


def test_after_try_again_the_guide_knows_which_prompts_were_shown():
    """macOS shows each one only once. After that the button opens System Settings."""
    permissions = granted()
    permissions.im = False
    c, shell, engine, state, _ = make(permissions)
    c.guide.go_to(g.INPUT_MONITORING)
    c.guide.primary()
    state.fail("bad config", engine_stopped=True)
    c.handle("retry")
    c.guide.go_to(g.INPUT_MONITORING)
    assert c.guide.view().primary == g.OPEN_SYSTEM_SETTINGS


@pytest.mark.parametrize("in_file,picked", [("devanagari", "roman"), ("roman", "devanagari")])
def test_a_choice_that_is_not_saved_outlives_every_try_again(in_file, picked):
    """However many there are, and whatever is in the way meanwhile."""
    permissions, mistake = granted(), []

    def load():
        if mistake:
            raise errors.ConfigError("bad")
        return Config(refine=config.RefineCfg(hindi_script=in_file))

    c, shell, engine, state, _ = make(permissions, load_cfg=load)
    c.guide.go_to(g.SCRIPT)

    def try_again_with(in_the_way):
        mistake[:] = [1] if in_the_way == "a mistake in the file" else []
        permissions.ax = in_the_way != "a permission"
        engine.running = False
        state.fail("low memory", engine_stopped=True)
        c.handle("retry")
        assert engine.running == (in_the_way is None)
        return c.guide.script_choice

    ways = ["a mistake in the file", "a permission", None, None]
    assert [try_again_with(w) for w in ways] == [in_file] * 4   # nobody chose
    c.guide.choose_script(picked)
    assert [try_again_with(w) for w in ways] == [picked] * 4


@pytest.mark.parametrize("first_start", [True, False])
def test_a_mistake_in_the_settings_file_changes_nothing_on_the_guide(first_start):
    """The defaults that stand in for the file are not what it says."""
    permissions, mistake = FakePermissions() if first_start else granted(), []

    def load():
        if mistake:
            raise errors.ConfigError("bad")
        return Config(hotkey=config.HotkeyCfg(chord="<alt_r>", mode="hold"),
                      stt=config.SttCfg(backend="remote"),
                      refine=config.RefineCfg(hindi_script="roman"))

    c, shell, engine, state, _ = make(permissions, load_cfg=load)
    c._model_source = lambda cfg: None if cfg.stt.backend == "remote" else FakeSource(present=True)
    c.guide = c._make_guide()
    c.launch()
    permissions.grant_all()

    def pages():
        """But for the two that say why Sayso does not run."""
        seen = []
        for step in filter(c.guide.applies, g.STEPS):
            c.guide.go_to(step)
            if step not in (g.TRY_IT, g.FINISHED):
                seen.append(c.guide.view())
        return seen

    if not first_start:
        engine.running = False
        state.fail("low memory", engine_stopped=True)
    c.guide.refresh()
    before = pages()
    assert len(before) == len(g.STEPS) - 4   # no model to fetch, and the Globe key is not used
    mistake.append(1)
    c.tick() if first_start else c.handle("retry")
    assert state.snapshot().error.kind == errors.BAD_CONFIG
    assert pages() == before


def test_try_again_sees_a_model_that_came_back():
    """The guide looks at the model's file only when there is a reason to."""
    c, shell, engine, state, _ = make(granted(), source_present=False)
    engine.running = True
    state.ready()
    c.guide.download.source._present = True
    assert not c.guide.setup_complete()
    c.handle("retry")
    assert c.guide.setup_complete() and "guide" not in shell.events


def test_try_again_starts_a_sayso_that_ended_after_a_failed_dictation():
    """Whatever the phase says, a Sayso that does not run is started."""
    c, shell, engine, state, _ = make(granted())
    state.ready()
    state.fail("no microphone")
    assert not engine.running and state.snapshot().phase == "ready"
    c.handle("retry")
    assert engine.starts == 1 and state.snapshot().error is None


def test_the_guide_says_why_sayso_could_not_start_and_its_button_starts_it():
    c, shell, engine, state, _ = make(granted())
    c.guide.go_to(g.TRY_IT)
    state.starting()
    assert c.guide.view().message == "Starting…"
    state.fail(MemoryError("0.5 GB free"), engine_stopped=True)
    assert c.guide.view().message.startswith("Your Mac is low on memory.")
    assert c.guide.view().can_skip
    state.needs_setup()          # the last moment of the first setup
    assert c.guide.view().message == "Starting…"
    state.fail(MemoryError("0.5 GB free"), engine_stopped=True)
    assert not c.guide.primary()
    assert engine.starts == 1 and c.guide.step == g.TRY_IT
    assert c.guide.view().message.startswith("Hold ")
    state.fail("no microphone")   # while it runs, an error is about one dictation
    assert c.guide.view().message.startswith("Hold ")


def test_an_old_message_is_not_why_sayso_stopped():
    """The shortcut listener ends by itself after a dictation that failed, or with a Dictionary that
    Sayso cannot read. The menu goes on saying that, but Sayso ended for another reason."""
    c, shell, engine, state, _ = make(granted())
    c.launch()
    c.guide.go_to(g.TRY_IT)
    state.fail(errors.make_error(errors.DICTIONARY_UNREADABLE))
    assert c.guide.view().message.startswith("Hold ")
    state.stopped()
    assert c.guide.view().message == "Sayso stopped. Choose Try Again to start it."
    assert state.snapshot().error.kind == errors.DICTIONARY_UNREADABLE
    state.fail(errors.make_error(errors.OUT_OF_MEMORY))   # nothing runs: this one is why
    assert c.guide.view().message.startswith("Your Mac is low on memory.")


def test_the_guide_offers_try_again_when_sayso_stopped_with_nothing_wrong():
    """The shortcut listener can end on its own, and a start is refused while the last run still
    stops. The menu says "Not running" for both, and has Try Again."""
    c, shell, engine, state, _ = make(granted())
    c.launch()
    c.guide.go_to(g.TRY_IT)
    state.stopped()
    view = c.guide.view()
    assert view.message == "Sayso stopped. Choose Try Again to start it." and not view.secondary
    starts, engine.start = engine.start, lambda: False   # still stopping
    shell.events.clear()
    c.guide.primary()
    assert shell.events == [("alert", "Sayso", ctl.STILL_STOPPING)]
    assert c.guide.view().primary == "Try Again" and c.guide.step == g.TRY_IT
    engine.start = starts
    c.guide.primary()
    assert c.guide.view().message.startswith("Hold ")


def test_try_again_on_the_guide_goes_to_the_speech_model_when_that_is_gone():
    c, shell, engine, state, _ = make(granted(), guide_store=g.MemoryStore(
        {"welcomed": True, "script_chosen": True, "tried": True}))
    c.guide.go_to(g.FINISHED)
    c.guide.download.source._present = False
    state.fail("ggml model not found", engine_stopped=True)
    assert c.guide.view().message.startswith("Speech model not downloaded.")
    c.guide.primary()
    assert "guide" in shell.events and state.snapshot().phase == "needs_setup"
    c.guide.resume()                       # what the window does when it is shown
    assert c.guide.view().step == g.MODEL and c.guide.view().primary == "Download"


def test_the_guide_opens_the_settings_folder_when_the_settings_file_has_a_mistake():
    def broken():
        raise errors.ConfigError("bad")

    c, shell, engine, state, _ = make(granted(), load_cfg=broken)
    c.guide.go_to(g.TRY_IT)
    assert c.guide.view().secondary == "Open Settings Folder"
    c.guide.secondary()
    assert [name for name, _ in shell.events] == ["folder"]


def test_try_again_with_setup_missing_opens_the_guide_instead():
    """And Sayso starts by itself once nothing is missing."""
    permissions = FakePermissions()
    c, shell, engine, state, _ = make(permissions)
    state.fail("boom", engine_stopped=True)
    c.handle("fix:retry")
    c.tick()
    assert engine.starts == 0 and shell.events == ["guide"]
    permissions.grant_all()
    c.tick()
    assert engine.starts == 1


def test_try_again_with_a_still_broken_config_keeps_the_error():
    calls = [0]

    def flaky():
        calls[0] += 1
        raise errors.ConfigError("bad")

    shell, state = FakeShell(), AppState()
    c = ctl.AppController(shell, state=state, engine=FakeEngine(state), permissions=granted(),
                          login=FakeLogin(), load_cfg=flaky, run_async=run_now, guide_seen=lambda: True,
                          model_source=fake_model())
    c.guide.go_to(g.TRY_IT)
    c.handle("retry")
    assert state.snapshot().error.kind == errors.BAD_CONFIG and c.engine.starts == 0
    assert c.guide.step == g.TRY_IT and shell.events == []


def test_a_click_that_raises_becomes_a_plain_alert():
    login = FakeLogin()
    login.set_enabled = lambda enabled: (_ for _ in ()).throw(RuntimeError("kaboom"))
    c, shell, *_ = make(granted(), login=login)
    c.handle("login")
    assert shell.events[-1][0] == "alert" and "kaboom" not in shell.events[-1][2]


# ---- Check Setup ------------------------------------------------------------------------------

def test_check_setup_shows_checking_then_the_lines_and_never_opens_the_mic():
    mic = []
    runs = []
    lines = [report.ReportLine("Memory", report.OK, "6.0 GB free")]
    c, shell, *_ = make(granted(), check_runner=lambda cfg, last: runs.append(last) or lines,
                        mic_tester=lambda **asked: mic.append(1) or "x")
    c.check_setup()
    assert shell.events == [("report", None), ("report", lines)]
    assert mic == []


def test_check_setup_passes_the_last_problem_on():
    c, shell, engine, state, _ = make(granted(), check_runner=lambda cfg, last: [])
    seen = []
    c._check_runner = lambda cfg, last: seen.append(last) or []
    state.fail(RuntimeError("what she said"), engine_stopped=True)
    c.check_setup()
    assert seen == ["Something went wrong (RuntimeError)"]


FOUND = report.ReportLine("Microphone", report.OK, "Found: Built-in Microphone")
MEMORY = report.ReportLine("Memory", report.OK, "Enough free memory")
STUCK_NOT_READY = ("macOS did not let go of the microphone, so Sayso can't hear you. Quit Sayso, "
                   "then open it again.")


@pytest.mark.parametrize("ready", [True, False])
def test_check_setup_says_first_that_macos_did_not_let_go_of_the_microphone(monkeypatch, ready):
    """It is there, but it hears nothing. While Sayso isn't ready the menu has no button for it."""
    c, shell, _, state, _ = make(granted(), check_runner=lambda cfg, last: [MEMORY, FOUND])
    if ready:
        state.ready()
    monkeypatch.setattr(recorder, "stuck", lambda: True)
    c.tick()
    c.check_setup()
    text = ("macOS did not let go of the microphone, so Sayso can't hear you. Choose Restart Sayso "
            "in the Sayso menu.") if ready else STUCK_NOT_READY
    assert shell.events[-1] == ("report", [report.ReportLine("Microphone", report.ATTENTION, text),
                                           MEMORY])
    monkeypatch.setattr(recorder, "stuck", lambda: False)
    c.tick()
    c.check_setup()
    assert shell.events[-1] == ("report", [MEMORY, FOUND])


def test_the_tick_tells_the_menu_when_macos_keeps_the_microphone_and_when_it_lets_go(monkeypatch):
    c, _, engine, state, _ = make(granted())
    engine.running = True
    state.ready()
    now = [False]
    monkeypatch.setattr(recorder, "stuck", lambda: now[0])
    said = []
    for now[0] in (False, True, True, False):
        c.tick()
        said.append(c.menu()[0].title)
    ready = "Ready. Hold Fn or right Option to talk."
    stuck = "macOS did not let go of the microphone"
    assert said == [ready, stuck, stuck, ready]


def test_a_failing_check_is_a_plain_line():
    def boom(cfg, last):
        raise RuntimeError("secret detail")

    c, shell, *_ = make(granted(), check_runner=boom)
    c.check_setup()
    lines = shell.events[-1][1]
    assert lines[0].status == report.ATTENTION and "secret detail" not in lines[0].text


def test_the_microphone_is_opened_only_by_the_test_button():
    mic = []
    c, shell, *_ = make(granted(), cfg=config.load_config(None, {"audio.sample_rate": 44100}),
                        mic_tester=lambda **asked: mic.append(asked) or "The microphone works.")
    c.check_setup()
    assert mic == []
    c.test_microphone()
    assert mic == [{"sample_rate": 44100}]          # as a dictation opens it
    assert shell.events[-2:] == [("mic", None), ("mic", "The microphone works.")]


def test_the_real_engine_class_satisfies_the_controller():
    # constructing the default engine must not start anything
    shell, state = FakeShell(), AppState()
    c = ctl.AppController(shell, state=state, permissions=FakePermissions(), login=FakeLogin(),
                          load_cfg=lambda: Config(), run_async=run_now, guide_seen=lambda: True,
                          model_source=fake_model())
    assert isinstance(c.engine, Engine) and not c.engine.running


# ---- review fixes ------------------------------------------------------------------------------

def test_quit_stops_the_engine_on_a_worker_and_quits_through_on_main():
    jobs, order = [], []
    c, shell, engine, *_ = make(granted())
    c._run_async = jobs.append
    engine.stop = lambda: order.append("stop")
    shell.on_main = lambda fn: order.append("main") or fn()
    c.handle("quit")
    assert order == [] and "quit" not in shell.events      # nothing blocks the caller
    jobs[0]()
    assert order == ["stop", "main"] and shell.events[-1] == "quit"


def test_try_again_while_the_old_run_is_still_closing_says_so():
    c, shell, engine, state, _ = make(granted())
    engine.running = True
    engine.start = lambda: False   # as Engine.start while a run has not ended yet
    state.fail("boom", engine_stopped=True)
    c.handle("retry")
    assert shell.events == [("alert", "Sayso", ctl.STILL_STOPPING)]


def test_a_tier_switch_does_not_reread_a_file_that_has_a_typo_elsewhere():
    c, shell, engine, state, _ = make(granted(), cfg=openai_cfg())
    path = config.DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[hotkey]\nmdoe = "hold"\n', encoding="utf-8")
    c.handle("tier:basic")
    assert state.snapshot().error is None
    assert c.cfg.refine.backend == "basic" and engine.applied == ["basic"]
    assert path.read_text(encoding="utf-8") == \
        '[hotkey]\nmdoe = "hold"\n\n[refine]\nbackend = "basic"\n'


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_a_menu_choice_that_the_settings_folder_does_not_take_says_what_to_check():
    c, shell, engine, *_ = make(granted(), cfg=openai_cfg())
    folder = config.DEFAULT_CONFIG_PATH.parent
    folder.mkdir(parents=True, exist_ok=True)
    before = c.cfg
    folder.chmod(0o500)
    try:
        for action in ("tier:basic", mm.ACT_SOUNDS, mm.ACT_BAR + "off"):
            c.handle(action)
            assert shell.events[-1] == ("alert", "Sayso",
                                        errors.make_error(errors.SETTINGS_NOT_WRITTEN).help)
        c.set_bar_position("left")   # a drag still holds for this run
    finally:
        folder.chmod(0o700)
    assert c.cfg.recording_bar.position == "left"
    assert dataclasses.replace(c.cfg, recording_bar=before.recording_bar) == before
    assert engine.applied == []


def test_a_menu_choice_that_cannot_be_saved_says_so_and_changes_nothing():
    c, shell, engine, *_ = make(granted(), cfg=openai_cfg())
    path = config.DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[refine\n", encoding="utf-8")
    before = c.cfg
    for action in ("tier:basic", mm.ACT_SOUNDS, mm.ACT_BAR + "off"):
        c.handle(action)
        assert shell.events[-1] == ("alert", "Sayso",
                                    errors.make_error(errors.SETTINGS_NOT_SAVED).help)
    c.set_bar_position("left")   # a drag still holds for this run
    assert c.cfg.recording_bar.position == "left"
    assert dataclasses.replace(c.cfg, recording_bar=before.recording_bar) == before
    assert engine.applied == [] and path.read_text(encoding="utf-8") == "[refine\n"


class DownloadingSmart(StubSmartHook):
    """The Smart model is not on this Mac: choosing Smart starts the download."""

    def __init__(self):
        self.downloads = 0

    def select(self, on_ready, on_message):
        self.downloads += 1


def chosen_smart(text, *, strength="light", backend="basic"):
    """Smart chosen in the menu, with `text` in the settings file."""
    path = config.DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    cfg = Config()
    cfg = dataclasses.replace(cfg, refine=dataclasses.replace(
        cfg.refine, strength=strength, backend=backend))
    smart = DownloadingSmart()
    c, shell, *_ = make(granted(), cfg=cfg, smart=smart)
    c.handle("tier:smart")
    assert path.read_text(encoding="utf-8") == text   # nothing is written before the model is there
    return smart, shell


def test_smart_is_not_downloaded_when_the_choice_could_not_be_saved():
    smart, shell = chosen_smart("[refine\n")
    assert smart.downloads == 0
    assert shell.events == [("alert", "Sayso", errors.make_error(errors.SETTINGS_NOT_SAVED).help)]


def test_nor_when_clean_up_is_off_and_could_not_be_turned_on():
    """The tier is Smart already: only the strength has to be written."""
    smart, shell = chosen_smart("[refine\n", strength="off", backend="smart")
    assert smart.downloads == 0 and len(shell.events) == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_nor_when_the_settings_folder_is_read_only():
    folder = config.DEFAULT_CONFIG_PATH.parent
    folder.mkdir(parents=True, exist_ok=True)
    smart = DownloadingSmart()
    c, shell, *_ = make(granted(), smart=smart)
    folder.chmod(0o500)
    try:
        c.handle("tier:smart")
    finally:
        folder.chmod(0o700)
    assert smart.downloads == 0
    assert shell.events == [("alert", "Sayso", errors.make_error(errors.SETTINGS_NOT_WRITTEN).help)]


@pytest.mark.parametrize("text, kw", [
    ("", {}), ("[refine]\nbackend = \"basic\"\n", {}), ("# mine\n[history]\nhistory_days = 5\n", {}),
    ("[refine]\nstrength = \"off\"\n", {"strength": "off"}),
    ("[refine\n", {"backend": "smart"})],   # nothing to write: the model was removed, say
    ids=["empty", "basic", "no tier", "off", "smart already"])
def test_smart_is_downloaded_when_there_is_nothing_in_the_way(text, kw):
    smart, shell = chosen_smart(text, **kw)
    assert smart.downloads == 1 and shell.events == []


def test_test_microphone_while_listening_does_not_open_a_second_stream():
    mic = []
    c, shell, engine, state, _ = make(granted(), mic_tester=lambda **asked: mic.append(1) or "x")
    state.ready()
    c.test_microphone()
    assert mic == [] and shell.events[-1] == ("mic", ctl.MIC_IN_USE)


@pytest.mark.parametrize("record, state_of_session, last", [
    ({"injected": True}, "IDLE", " Your last dictation is safe."),
    ({"injected": False}, "IDLE", ""),
    ({"injected": True}, "PROCESSING", " Your last dictation is still being transcribed.")])
def test_check_setup_says_of_the_last_dictation_what_is_true(monkeypatch, record, state_of_session,
                                                             last):
    c, _, engine, state, _ = make(granted())
    state.ready()
    state.observe_record({"status": "ok", "refined": "", **record})
    monkeypatch.setattr(engine, "session_state", lambda: state_of_session)
    monkeypatch.setattr(recorder, "stuck", lambda: True)
    c.tick()
    assert c.no_mic_test() == ("macOS did not let go of the microphone, so Sayso can't hear you."
                               f"{last} Choose Restart Sayso in the Sayso menu.")


def test_test_microphone_opens_nothing_while_macos_keeps_the_microphone(monkeypatch):
    """"Hold your shortcut and say something" would not help, and a test would hear nothing."""
    mic = []
    c, shell, _, state, _ = make(granted(), mic_tester=lambda **asked: mic.append(1) or "x")
    state.ready()
    state.observe_record({"status": "ok", "refined": "Kal milte hain.", "injected": True})
    assert c.no_mic_test() == ctl.MIC_IN_USE
    monkeypatch.setattr(recorder, "stuck", lambda: True)
    c.tick()
    c.test_microphone()
    text = ("macOS did not let go of the microphone, so Sayso can't hear you. Your last dictation "
            "is safe. Choose Restart Sayso in the Sayso menu.")
    assert mic == [] and shell.events[-1] == ("mic", text) and c.no_mic_test() == text
    state.restarting(True)                  # Sayso ends in a moment: nothing opens beside that
    c.test_microphone()
    assert mic == [] and shell.events[-1] == ("mic", STUCK_NOT_READY)
    monkeypatch.setattr(recorder, "stuck", lambda: False)
    assert c.no_mic_test() == ctl.MIC_IN_USE


@pytest.mark.parametrize("phase", ["needs_setup", "starting", "stopped"])
def test_while_sayso_is_not_ready_the_test_asks_the_microphone_itself(monkeypatch, phase):
    """The end of an earlier test may only be slow, and then the microphone works a moment later.
    The test waits for that, as a press does (`probe_microphone`)."""
    mic = []
    c, shell, _, state, _ = make(granted(), mic_tester=lambda **asked: mic.append(1) or "x")
    getattr(state, phase)()
    monkeypatch.setattr(recorder, "stuck", lambda: True)
    assert c.no_mic_test() == ""
    c.test_microphone()
    assert mic == [1] and shell.events[-1] == ("mic", "x")


def openai_cfg():
    base = Config()
    return dataclasses.replace(base, refine=dataclasses.replace(
        base.refine, backend="openai", model="my-model", base_url="http://localhost:1234/v1"))


def test_the_menu_does_not_offer_a_server_and_a_choice_of_one_does_nothing():
    c, shell, engine, *_ = make(granted())
    c.handle("tier:power")
    assert not config.DEFAULT_CONFIG_PATH.exists() and engine.applied == []
    assert c.cfg.refine.backend == "basic" and shell.events == []


OWN_SERVER_FILE = """\
# mine
[refine]
backend = "openai"  # my server
base_url = "http://localhost:1234/v1"
model = "my-model"
"""


class ReadySmart(StubSmartHook):
    """The model is there, and the person still wants it."""

    def present(self):
        return True

    def select(self, ready, say):
        ready()

    def claim(self):
        return True


@pytest.mark.parametrize("backend", ["basic", "smart"])
def test_choosing_a_tier_in_place_of_a_server_keeps_its_address_for_later(backend):
    """And no text goes to the server any more, as PRIVACY.md says."""
    from sayso.doctor import uses_a_server

    path = config.DEFAULT_CONFIG_PATH
    path.write_text(OWN_SERVER_FILE, encoding="utf-8")
    c, _, engine, *_ = make(granted(), load_cfg=prepare_config, smart=ReadySmart())
    c.launch()
    titles = [i.title for i in c.menu()]
    assert "Clean-up goes through your server" in titles and "Polished on This Mac" in titles
    assert uses_a_server(c.cfg)
    c.handle(f"tier:{backend}")
    assert engine.applied == [backend]
    titles = [i.title for i in c.menu()]
    assert "Clean-up goes through your server" not in titles and "Polished" in titles
    assert path.read_text(encoding="utf-8") == OWN_SERVER_FILE.replace('"openai"', f'"{backend}"')
    assert not uses_a_server(prepare_config())


# ---- clean-up with Ollama, which Sayso no longer has ----------------------------------------

OLD_FILE = '[refine]\nbackend = "ollama"\nhost = "http://192.0.2.7:11434"\n'


def ticked(c):
    return [i.action for i in c.menu() if i.checked and i.action.startswith("tier:")]


def with_the_old_file(text=OLD_FILE, **kw):
    config.DEFAULT_CONFIG_PATH.write_text(text, encoding="utf-8")
    made = make(granted(), seen=True, load_cfg=prepare_config, **kw)
    made[0].launch()
    return made


def said(c):
    return "Ollama was removed. Sayso uses Light now." in [i.title for i in c.menu()]


def test_an_old_file_that_asks_for_ollama_starts_with_basic_and_says_so():
    c, shell, engine, state, _ = with_the_old_file()
    assert state.snapshot().error is None and engine.starts == 1 and shell.events == []
    assert said(c) and ticked(c) == ["tier:basic"]
    assert config.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8") == OLD_FILE


def test_choosing_basic_then_writes_it_and_ends_the_line():
    c, shell, engine, *_ = with_the_old_file()
    c.handle("tier:basic")
    assert not said(c) and ticked(c) == ["tier:basic"] and shell.events == []
    assert config.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8") == OLD_FILE.replace(
        '"ollama"', '"basic"')


def test_choosing_smart_then_switches_to_it_and_ends_the_line():
    c, _, engine, *_ = with_the_old_file(smart=ReadySmart())
    c.handle("tier:smart")
    assert engine.applied == ["smart"] and engine.starts == 1
    assert not said(c) and ticked(c) == ["tier:smart"]
    assert config.load_config(config.DEFAULT_CONFIG_PATH).refine.backend == "smart"


def test_basic_chosen_while_smart_downloads_wins_with_an_old_file_too():
    """Basic runs already then, so the choice is easy to take for no change."""
    class Smart(StubSmartHook):
        wanted, ready = False, None

        def select(self, ready, say):
            self.wanted, self.ready = True, ready

        def unwant(self):
            self.wanted = False

        def claim(self):
            return self.wanted

    smart = Smart()
    c, *_ = with_the_old_file(smart=smart)
    c.handle("tier:smart")
    assert said(c) and ticked(c) == ["tier:basic"]   # nothing changes before the model is there
    c.handle("tier:basic")
    smart.ready()
    assert not said(c) and ticked(c) == ["tier:basic"]
    assert config.load_config(config.DEFAULT_CONFIG_PATH).refine.backend == "basic"


def test_clean_up_that_was_off_stays_off_until_a_tier_is_chosen():
    c, _, engine, *_ = with_the_old_file(OLD_FILE + 'strength = "off"\n')
    assert engine.starts == 1 and ticked(c) == [] and not said(c)
    c.handle("tier:basic")
    assert ticked(c) == ["tier:basic"] and not said(c)
    saved = config.load_config(config.DEFAULT_CONFIG_PATH)
    assert (saved.refine.backend, saved.refine.strength) == ("basic", "light")
    assert not saved.ollama_removed


# ---- sound effects ------------------------------------------------------------------------------

class SessionWithSounds:
    """The parts of a Session the controller uses: its sounds and its paste path."""

    def __init__(self):
        from sayso.sounds import Sounds
        self.sounds = Sounds(player=lambda path: None)
        self.injector = RecordingInjector()
        self.paste_answer = "pasted"
        self.given = []   # (text, original) as each paste was asked for
        self.cut = []     # and whether the microphone was interrupted in that dictation

    def paste_text(self, text, original=None, interrupted=False):
        self.given.append((text, original))
        self.cut.append(interrupted)
        if self.paste_answer == "pasted":
            self.injector.inject(text)
        return self.paste_answer


class RecordingInjector:
    def __init__(self):
        self.pasted = []

    def inject(self, text):
        self.pasted.append(text)


def test_sound_effects_writes_the_config_and_flips_the_running_session():
    c, shell, engine, *_ = make(granted(), load_cfg=lambda: config.load_config(config.DEFAULT_CONFIG_PATH))
    engine.session = SessionWithSounds()
    assert next(i for i in c.menu() if i.action == mm.ACT_SOUNDS).checked
    c.handle(mm.ACT_SOUNDS)
    assert config.load_config(config.DEFAULT_CONFIG_PATH).audio.sound_effects is False
    assert "sound_effects = false" in config.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    assert not engine.session.sounds.enabled and not c.cfg.audio.sound_effects
    assert not next(i for i in c.menu() if i.action == mm.ACT_SOUNDS).checked
    c.handle(mm.ACT_SOUNDS)
    assert config.load_config(config.DEFAULT_CONFIG_PATH).audio.sound_effects is True
    assert engine.session.sounds.enabled and shell.events == []


def test_sound_effects_with_no_engine_running_only_writes_the_config():
    c, shell, engine, *_ = make(FakePermissions())
    c.handle(mm.ACT_SOUNDS)
    assert config.load_config(config.DEFAULT_CONFIG_PATH).audio.sound_effects is False


# ---- the last transcript ------------------------------------------------------------------------

def history_cfg(tmp_path, enabled=True):
    base = Config()
    return dataclasses.replace(base, history=dataclasses.replace(
        base.history, enabled=enabled, path=tmp_path / "history.jsonl"))


def write_history(path, *records):
    import json
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                    encoding="utf-8")


def last_items(c):
    return {i.action: i for i in c.menu() if i.action in (mm.ACT_COPY_LAST, mm.ACT_PASTE_LAST)}


def test_copy_last_transcript_copies_the_last_good_dictation_from_history(tmp_path):
    cfg = history_cfg(tmp_path)
    c, shell, engine, state, _ = make(granted(), cfg=cfg)
    assert not last_items(c)[mm.ACT_COPY_LAST].enabled       # no history file yet
    write_history(cfg.history.path, {"status": "ok", "refined": "Meera ko call karo."},
                  {"status": "empty"}, {"status": "error", "error": "boom"})
    assert last_items(c)[mm.ACT_COPY_LAST].enabled
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("copy", "Meera ko call karo.")


def test_an_all_filler_dictation_does_not_hide_the_one_before_it(tmp_path):
    """The same rule with history on and off: the newest dictation whose text is not blank."""
    filler = {"status": "ok", "refined": "", "inject_skipped": "nothing_to_paste"}
    good = {"status": "ok", "refined": "Meera ko call karo."}
    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, good, filler)
    c, shell, *_ = make(granted(), cfg=cfg)
    assert last_items(c)[mm.ACT_COPY_LAST].enabled
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("copy", "Meera ko call karo.")

    c2, shell2, engine2, state2, _ = make(granted(), cfg=history_cfg(tmp_path / "off", False))
    state2.observe_record(good)
    state2.observe_record(filler)
    c2.handle(mm.ACT_COPY_LAST)
    assert shell2.events[-1] == ("copy", "Meera ko call karo.")


def test_a_history_with_no_usable_text_leaves_both_items_off(tmp_path):
    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "empty"}, {"status": "error", "error": "boom"},
                  {"status": "ok", "refined": "  "})
    c, *_ = make(granted(), cfg=cfg)
    c.launch()
    items = last_items(c)
    assert not items[mm.ACT_COPY_LAST].enabled and not items[mm.ACT_PASTE_LAST].enabled
    assert items[mm.ACT_COPY_LAST].tip == mm.NO_TRANSCRIPT_TIP


def test_the_menu_never_reads_the_history_file_itself(tmp_path, monkeypatch):
    """The read runs through run_async (a worker in the app), and only when the file changed."""
    from sayso import history as history_mod

    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "ok", "refined": "Kal tak bhej dena."})
    jobs, reads = [], []
    real = history_mod.History.last_ok
    monkeypatch.setattr(history_mod.History, "last_ok",
                        lambda self, **kw: reads.append(1) or real(self, **kw))
    c, *_ = make(granted(), cfg=cfg, run_async=jobs.append)
    assert not last_items(c)[mm.ACT_COPY_LAST].enabled       # not read yet
    assert reads == [] and len(jobs) == 1
    jobs.pop()()                                             # the worker reads it
    assert last_items(c)[mm.ACT_COPY_LAST].enabled
    last_items(c)
    assert reads == [1] and jobs == []                       # unchanged file: no new read
    c.handle(mm.ACT_COPY_LAST)
    assert reads == [1] and len(jobs) == 1                   # Copy reads on a worker too


def test_the_menu_still_opens_when_the_last_transcript_check_fails(tmp_path, monkeypatch):
    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "ok", "refined": "Kal tak bhej dena."})
    c, *_ = make(granted(), cfg=cfg)

    def boom(self, *a, **kw):
        raise OSError("disk gone")

    monkeypatch.setattr(type(cfg.history.path), "stat", boom)
    items = last_items(c)
    assert set(items) == {mm.ACT_COPY_LAST, mm.ACT_PASTE_LAST}
    assert not any(i.enabled for i in items.values())


def test_with_history_off_the_last_transcript_comes_from_memory_for_this_run(tmp_path):
    cfg = history_cfg(tmp_path, enabled=False)
    c, shell, engine, state, _ = make(granted(), cfg=cfg)
    assert not last_items(c)[mm.ACT_COPY_LAST].enabled
    state.observe_record({"status": "ok", "refined": "Kavya Labs ka report bhej do."})
    assert last_items(c)[mm.ACT_COPY_LAST].enabled
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("copy", "Kavya Labs ka report bhej do.")
    assert not cfg.history.path.exists()                     # nothing written to disk


def dictating(tmp_path):
    """The app with a real session and a real history file. `say(text)` is one dictation."""
    from fakes import FakeTranscriber, build
    from sayso.history import History

    cfg = history_cfg(tmp_path)
    c, shell, engine, state, _ = make(granted(), cfg=cfg, seen=True)
    history, heard = History(cfg.history.path), FakeTranscriber()
    session, parts = build(history=history, transcriber=heard, on_record=state.observe_record)
    c.launch()
    engine.session = session

    def say(text):
        heard.text = text
        session.toggle()
        session.toggle()

    return c, shell, say, history, parts["injector"]


REPORT, CALL, NEXT = ("Send the Kavya Labs report to Meera.", "Call Meera at five.",
                      "See you on Monday.")


def test_copy_and_paste_last_take_the_newest_dictation_when_its_history_line_failed(
        tmp_path, monkeypatch):
    from sayso import history as history_module

    c, shell, say, history, injector = dictating(tmp_path)
    say(REPORT)
    with monkeypatch.context() as m:
        m.setattr(history_module, "_write_all", lambda *a: (_ for _ in ()).throw(OSError(28, "full")))
        say(CALL)
    assert history.last_ok()["refined"] == REPORT   # what the file ends with
    for _ in range(2):
        assert last_items(c)[mm.ACT_COPY_LAST].enabled
        c.handle(mm.ACT_COPY_LAST)
        assert shell.events[-1] == ("copy", CALL)
        c.handle(mm.ACT_PASTE_LAST)
        assert injector.texts[-1] == CALL
        say("")   # no speech: its line is written, and the last transcript stays the same one
    say(NEXT)
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("copy", NEXT) and history.last_ok()["refined"] == NEXT


def test_the_items_are_on_when_only_a_dictation_with_no_line_has_text(tmp_path, monkeypatch):
    from sayso import history as history_module

    c, shell, say, *_ = dictating(tmp_path)
    say("")
    with monkeypatch.context() as m:
        m.setattr(history_module, "_write_all", lambda *a: (_ for _ in ()).throw(OSError(28, "full")))
        say(CALL)
    say("")
    assert last_items(c)[mm.ACT_COPY_LAST].enabled and last_items(c)[mm.ACT_COPY_LAST].enabled
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("copy", CALL)


def test_a_dictation_made_while_history_was_off_is_still_the_last_one_after_on(tmp_path):
    c, shell, say, history, _ = dictating(tmp_path)
    say(REPORT)
    history.enabled = False
    say(CALL)
    history.enabled = True
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("copy", CALL)
    history.path.unlink()   # someone deleted the file
    nothing_to_copy(c, shell)


def nothing_to_copy(c, shell):
    assert not last_items(c)[mm.ACT_COPY_LAST].enabled   # at the first look at the menu
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("alert", "Sayso", ctl.NOTHING_TO_COPY)


def turn_history(c, history, on):
    history.enabled = on
    c.cfg = dataclasses.replace(c.cfg, history=dataclasses.replace(c.cfg.history, enabled=on))


@pytest.mark.parametrize("wipe", ["wipe", "by hand"])
@pytest.mark.parametrize("why", ["the write failed", "history was off", "saved"])
def test_a_wipe_from_another_process_takes_the_text_in_memory_too(tmp_path, monkeypatch, why, wipe):
    """`sayso wipe` runs beside the app and cannot reach its memory. A dictation after it makes a
    new history file, and the old text must not come back with that."""
    from sayso import history as history_module

    c, shell, say, history, _ = dictating(tmp_path)
    say(REPORT)
    if why == "history was off":
        turn_history(c, history, False)
        say(CALL)
        turn_history(c, history, True)
    elif why == "saved":
        say(CALL)
    else:
        with monkeypatch.context() as m:
            m.setattr(history_module, "_write_all",
                      lambda *a: (_ for _ in ()).throw(OSError(28, "full")))
            say(CALL)
    assert last_items(c)[mm.ACT_COPY_LAST].enabled
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("copy", CALL)
    if wipe == "wipe":
        history_module.History(history.path).wipe()
    else:
        history.path.unlink()
    say("")   # no speech: it has a line, but no text
    assert history.path.exists()
    nothing_to_copy(c, shell)
    turn_history(c, history, False)
    nothing_to_copy(c, shell)
    turn_history(c, history, True)
    say(NEXT)
    assert last_items(c)[mm.ACT_COPY_LAST].enabled
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("copy", NEXT)
    turn_history(c, history, False)
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("copy", NEXT)


def test_the_menu_does_not_go_by_an_answer_from_before_the_wipe(tmp_path):
    """The file is read on a worker, so until that is done the menu has only the old answer."""
    from sayso.history import History

    c, shell, say, history, _ = dictating(tmp_path)
    queue = []
    c._run_async = queue.append
    say(CALL)
    assert last_items(c)[mm.ACT_COPY_LAST].enabled
    while queue:
        queue.pop(0)()
    assert last_items(c)[mm.ACT_COPY_LAST].enabled and c._history_cache[1] == CALL
    History(history.path).wipe()
    say("")
    assert not last_items(c)[mm.ACT_COPY_LAST].enabled and queue   # not read again yet


def test_with_history_off_a_wipe_of_what_was_saved_takes_the_text_in_memory(tmp_path):
    from sayso.history import History

    c, shell, say, history, _ = dictating(tmp_path)
    say(REPORT)
    turn_history(c, history, False)
    say(CALL)
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("copy", CALL)
    History(history.path).wipe()
    nothing_to_copy(c, shell)


def test_a_wipe_that_finds_nothing_on_disk_takes_the_text_in_memory_too(
        tmp_path, wipe_with_no_history_left):
    c, shell, say, history, _ = dictating(tmp_path)
    wipe_with_no_history_left(history, lambda: say(CALL), lambda on: turn_history(c, history, on))
    nothing_to_copy(c, shell)


def test_deleting_another_dictation_keeps_the_one_that_has_no_line(tmp_path, monkeypatch):
    """The file is written anew then, but the history did not start anew."""
    from sayso import history as history_module

    c, shell, say, history, _ = dictating(tmp_path)
    say(REPORT)
    say(NEXT)
    with monkeypatch.context() as m:
        m.setattr(history_module, "_write_all", lambda *a: (_ for _ in ()).throw(OSError(28, "full")))
        say(CALL)
    lines = history.path.read_bytes().split(b"\n")
    history._replace(b"\n".join(lines[1:]))   # as Delete and the pruning do
    assert last_items(c)[mm.ACT_COPY_LAST].enabled
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("copy", CALL)


def test_a_wiped_history_turns_the_items_off(tmp_path):
    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "ok", "refined": "Kal tak bhej dena."})
    c, shell, engine, state, _ = make(granted(), cfg=cfg)
    state.observe_record({"status": "ok", "refined": "Kal tak bhej dena."})
    assert last_items(c)[mm.ACT_COPY_LAST].enabled
    cfg.history.path.unlink()                                # `sayso wipe`
    assert not last_items(c)[mm.ACT_COPY_LAST].enabled


def test_paste_last_transcript_goes_through_the_sessions_paste_path(tmp_path):
    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "ok", "refined": "Kal tak bhej dena."})
    c, shell, engine, state, _ = make(granted(), cfg=cfg, seen=True)
    assert last_items(c)[mm.ACT_PASTE_LAST].tip == mm.PASTE_NOT_RUNNING_TIP
    c.launch()
    engine.session = SessionWithSounds()
    assert last_items(c)[mm.ACT_PASTE_LAST].enabled
    c.handle(mm.ACT_PASTE_LAST)
    assert engine.session.injector.pasted == ["Kal tak bhej dena."]
    assert shell.events == []


def test_paste_last_transcript_hands_the_session_the_words_before_clean_up(tmp_path):
    """Review round 2, Nit 3: with history on, the newest record's words before clean-up go
    with its text, as History's Paste hands them over, so Use Original right after it has the
    original History shows, also after a restart. A record with none, and history off, hand
    none over."""
    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "ok", "refined": "Kal tak bhej dena.",
                                     "raw": " umm kal tak bhej dena \n"})
    c, shell, engine, state, _ = make(granted(), cfg=cfg, seen=True)
    c.launch()
    engine.session = SessionWithSounds()
    c.handle(mm.ACT_PASTE_LAST)
    assert engine.session.given == [("Kal tak bhej dena.", "umm kal tak bhej dena")]
    write_history(cfg.history.path, {"status": "ok", "refined": "Meera ko call karo."})
    c.handle(mm.ACT_PASTE_LAST)
    assert engine.session.given[-1] == ("Meera ko call karo.", None)
    assert shell.events == []

    off = history_cfg(tmp_path / "off", enabled=False)
    c2, shell2, engine2, state2, _ = make(granted(), cfg=off, seen=True)
    c2.launch()
    engine2.session = SessionWithSounds()
    state2.observe_record({"status": "ok", "refined": "Kal tak bhej dena.",
                           "raw": "umm kal tak bhej dena"})
    c2.handle(mm.ACT_PASTE_LAST)
    assert engine2.session.given == [("Kal tak bhej dena.", None)]
    assert not off.history.path.exists()


@pytest.mark.parametrize("cut", [True, False], ids=["interrupted", "whole"])
def test_paste_last_transcript_hands_the_session_what_is_true_of_its_dictation(tmp_path, cut):
    """Review round 7: whether the microphone was interrupted in the dictation goes to the
    session with its words before clean-up, which keeps the two together for Use Original
    (original.py). The state hears nothing of it until Use Original answers. Without history
    the text in memory comes with no words of its own."""
    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "ok", "refined": "Kal tak bhej dena.",
                                     "raw": "umm kal tak bhej dena",
                                     **({"interrupted": "ended"} if cut else {})})
    c, _, engine, state, _ = make(granted(), cfg=cfg, seen=True)
    c.launch()
    engine.session = SessionWithSounds()
    shown = state.snapshot()
    c.handle(mm.ACT_PASTE_LAST)
    assert engine.session.given == [("Kal tak bhej dena.", "umm kal tak bhej dena")]
    assert engine.session.cut == [cut] and state.snapshot() == shown

    off = history_cfg(tmp_path / "off", enabled=False)
    c2, _, engine2, state2, _ = make(granted(), cfg=off, seen=True)
    c2.launch()
    engine2.session = SessionWithSounds()
    state2.observe_record({"status": "ok", "refined": "Kal tak bhej dena.", "injected": True,
                           **({"interrupted": "ended"} if cut else {})})
    c2.handle(mm.ACT_PASTE_LAST)
    assert engine2.session.given == [("Kal tak bhej dena.", None)]


def test_paste_last_transcript_without_words_before_clean_up_hands_the_session_none(tmp_path):
    """Review round 5: a record without its words before clean-up hands the session no original,
    so Use Original goes back to the last paste's own, with their word, when the text is the
    same (test_session_original.py)."""
    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "ok", "refined": "Kal tak bhej dena.",
                                     "interrupted": "ended"})
    c, _, engine, state, _ = make(granted(), cfg=cfg, seen=True)
    c.launch()
    engine.session = SessionWithSounds()
    c.handle(mm.ACT_PASTE_LAST)
    assert engine.session.given == [("Kal tak bhej dena.", None)]

def test_paste_last_transcript_is_off_while_a_dictation_is_running(tmp_path):
    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "ok", "refined": "Kal tak bhej dena."})
    c, shell, engine, state, _ = make(granted(), cfg=cfg)
    c.launch()
    engine.session = SessionWithSounds()
    engine.session_state_value = "RECORDING"
    item = last_items(c)[mm.ACT_PASTE_LAST]
    assert not item.enabled and item.tip == mm.PASTE_BUSY_TIP


def test_a_refused_or_failed_paste_says_why_in_plain_words(tmp_path):
    from sayso import session as session_mod

    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "ok", "refined": "Kal tak bhej dena."})
    c, shell, engine, state, _ = make(granted(), cfg=cfg)
    c.launch()
    engine.session = SessionWithSounds()
    for answer, text in ((session_mod.PASTE_BUSY, ctl.PASTE_BUSY_TEXT),
                         (session_mod.PASTE_CLOSING, ctl.PASTE_STOPPING),
                         (session_mod.PASTE_NOT_PASTED, ctl.PASTE_FAILED),
                         (session_mod.PASTE_LIMITED, errors.make_error(errors.PASTE_LIMITED).help),
                         (session_mod.PASTE_NOT_ALLOWED,
                          errors.make_error(errors.PASTE_NOT_ALLOWED).help),
                         (session_mod.PASTE_COPIED, ctl.PASTE_COPIED_TEXT)):
        engine.session.paste_answer = answer
        c.handle(mm.ACT_PASTE_LAST)
        assert shell.events[-1] == ("alert", "Sayso", text)
    assert len({ctl.PASTE_BUSY_TEXT, ctl.PASTE_STOPPING, ctl.PASTE_FAILED,
                *(errors.make_error(kind).help for kind in ctl.PASTE_REFUSED.values()),
                ctl.PASTE_COPIED_TEXT}) == 6
    # Review N13: no text field had the focus, so the transcript is on the clipboard. The
    # message says so, as after a dictation, instead of "could not paste".
    assert ctl.PASTE_COPIED_TEXT == "Copied. Press Command-V to paste."
    engine.session.paste_text = lambda text, original=None: (_ for _ in ()).throw(
        RuntimeError("secret"))
    c.handle(mm.ACT_PASTE_LAST)
    assert shell.events[-1] == ("alert", "Sayso", ctl.PASTE_FAILED)
    assert engine.session.injector.pasted == []


def test_the_items_follow_the_same_rule_as_the_click(tmp_path):
    """History on: memory alone does not keep the items on once the file has nothing usable,
    even before the worker's re-read lands."""
    cfg = history_cfg(tmp_path)
    good = {"status": "ok", "refined": "Kal tak bhej dena."}
    write_history(cfg.history.path, good)
    jobs = []
    c, shell, engine, state, _ = make(granted(), cfg=cfg, run_async=jobs.append)
    jobs.pop()()
    state.observe_record(good)
    assert last_items(c)[mm.ACT_COPY_LAST].enabled
    cfg.history.path.unlink()                                # `sayso wipe`
    assert not last_items(c)[mm.ACT_COPY_LAST].enabled
    write_history(cfg.history.path, {"status": "ok", "refined": "", "inject_skipped": "x"})
    assert not last_items(c)[mm.ACT_COPY_LAST].enabled       # re-read not landed yet
    while jobs:
        jobs.pop()()
    assert not last_items(c)[mm.ACT_COPY_LAST].enabled       # and after it
    c.handle(mm.ACT_COPY_LAST)
    jobs.pop()()
    assert shell.events[-1] == ("alert", "Sayso", ctl.NOTHING_TO_COPY)   # the click agrees

    state.observe_record({"status": "ok", "refined": "Meera ko call karo."})
    write_history(cfg.history.path, {"status": "ok", "refined": "Meera ko call karo."})
    assert last_items(c)[mm.ACT_COPY_LAST].enabled           # a new dictation, before the re-read
    while jobs:
        jobs.pop()()
    assert last_items(c)[mm.ACT_COPY_LAST].enabled           # and after it
    c.handle(mm.ACT_COPY_LAST)
    jobs.pop()()
    assert shell.events[-1] == ("copy", "Meera ko call karo.")


def test_paste_with_no_session_does_nothing(tmp_path):
    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "ok", "refined": "Kal tak bhej dena."})
    c, shell, engine, *_ = make(granted(), cfg=cfg)
    c.handle(mm.ACT_PASTE_LAST)
    assert shell.events == []


def test_copy_with_nothing_to_copy_says_so(tmp_path):
    c, shell, *_ = make(granted(), cfg=history_cfg(tmp_path))
    c.handle(mm.ACT_COPY_LAST)
    assert shell.events[-1] == ("alert", "Sayso", ctl.NOTHING_TO_COPY)


# ---- the setup guide's wiring ------------------------------------------------------------------

def test_the_guides_hindi_words_choice_is_written_to_the_settings_file():
    c, *_ = make(granted(), load_cfg=lambda: config.load_config(config.DEFAULT_CONFIG_PATH),
                 guide_store=g.MemoryStore())
    c.guide.script_step = True   # off as shipped; the wiring is ready for when it is on
    c.guide.go_to(g.SCRIPT)
    c.guide.choose_script("roman")
    c.guide.primary()
    assert config.load_config(config.DEFAULT_CONFIG_PATH).refine.hindi_script == "roman"
    assert c.cfg.refine.hindi_script == "roman"
    assert c.guide.status(g.SCRIPT) == "done"


def test_the_guide_gets_the_shortcut_mode_fn_and_the_dictation_count_from_the_app():
    cfg = dataclasses.replace(Config(), hotkey=dataclasses.replace(
        Config().hotkey, chord="<ctrl>+<shift>+<space>", mode="toggle"))
    c, _, _, state, _ = make(granted(), cfg=cfg, guide_store=g.MemoryStore())
    assert not c.guide.uses_fn and g.GLOBE_KEY not in c.guide.steps()
    assert c.guide.hotkey_mode == "toggle"
    c.launch()
    c.guide.go_to(g.TRY_IT)
    state.observe_record({"status": "ok", "refined": "Kavya Labs ko mail karo."})
    c.guide.refresh()                      # the app's own timer does not count it
    assert c.guide.status(g.TRY_IT) == "todo"
    c.guide.poll()                         # the visible guide window's poll does
    assert c.guide.status(g.TRY_IT) == "done"


def test_the_guide_keeps_its_progress_in_application_support():
    from sayso.app import settings

    c, *_ = make()
    assert isinstance(c.guide.store, g.FileStore)
    assert c.guide.store.path == settings.guide_state_path()
    assert settings.guide_state_path().name == "guide-state.json"
    assert settings.guide_state_path().parent == settings.app_support_dir()


# ---- Use Original ---------------------------------------------------------------------------------

class OriginalSession:
    """A session's Use Original, as data: what it answers and how it was asked."""

    def __init__(self, used=None):
        from sayso import original
        self.used = used or original.Used(original.SWAPPED, 4)
        self.asked = []

    def use_original(self, text=None, original=None, *, in_place=True):
        self.asked.append(in_place)
        if isinstance(self.used, Exception):
            raise self.used
        return self.used


class KeyClock:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def ready_with(session, **kw):
    c, shell, engine, state, _ = make(granted(), seen=True, **kw)
    c.launch()
    engine.session = session
    return c, shell, engine, state


@pytest.mark.parametrize("cut", [True, False], ids=["interrupted", "whole"])
@pytest.mark.parametrize("outcome", ["swapped", "copied"])
def test_use_original_tells_the_state_the_word_of_the_words_that_went_back(outcome, cut):
    """Review round 7: the menu's line after Use Original comes from its answer, whatever the
    last dictation said."""
    from sayso import original

    c, _, _, state = ready_with(OriginalSession(original.Used(outcome, 4, cut)))
    state.observe_record({"status": "ok", "refined": "Kal tak bhej dena.", "injected": True,
                          **({} if cut else {"interrupted": "ended"})})
    c.use_original()
    assert state.snapshot().interrupted is cut


class LandingSession(SessionWithSounds):
    """Review round 7 (the merge check): a dictation can start while a text is pasted again and
    paste right after it, so its record reaches the state before the worker of the paste again
    goes on. This one lets that dictation land inside the paste again, as the paste lock orders
    the two. Use Original's answer, as data: the last paste's words and their word."""

    DICTATED = ("Meera ko call karo.", "umm meera ko call karo")

    def __init__(self, state):
        super().__init__()
        self.state, self.last = state, None

    def paste_text(self, text, original=None, interrupted=False):
        answer = super().paste_text(text, original, interrupted)
        self.last = (original, interrupted)     # this paste, kept with its word
        self.last = (self.DICTATED[1], False)   # the dictation's paste, right after it
        self.state.observe_record({"status": "ok", "refined": self.DICTATED[0],
                                   "raw": self.DICTATED[1], "injected": True})
        return answer

    def use_original(self, text=None, original=None, *, in_place=True):
        words, cut = self.last
        return types.SimpleNamespace(outcome="copied", words=len(words.split()), interrupted=cut)


def test_a_dictation_that_lands_while_a_text_is_pasted_again_keeps_the_menus_word(tmp_path):
    cfg = history_cfg(tmp_path)
    write_history(cfg.history.path, {"status": "ok", "refined": "Kal tak bhej dena.",
                                     "raw": "umm kal tak bhej dena", "interrupted": "ended"})
    c, _, engine, state, _ = make(granted(), cfg=cfg, seen=True)
    c.launch()
    engine.session = LandingSession(state)
    c.handle(mm.ACT_PASTE_LAST)
    assert engine.session.cut == [True]   # what is true of the text pasted again
    c.use_original()
    assert state.snapshot().interrupted is False   # what is true of the words that went back


def test_use_original_runs_once_on_a_worker_and_the_bar_shows_the_result():
    session = OriginalSession()
    c, shell, _, state = ready_with(session)
    before = state.outcome().seq
    c.use_original()
    assert session.asked == [True]   # no key held: in place
    out = state.outcome()
    assert (out.seq, out.status, out.injected, out.words) == (before + 1, "ok", True, 4)
    assert state.snapshot().notice == "" and shell.events == []


def test_a_copy_says_so_on_the_status_line_until_the_next_dictation():
    from sayso import original

    c, _, _, state = ready_with(OriginalSession(original.Used(original.COPIED, 4)))
    c.use_original()
    snap = state.snapshot()
    assert snap.notice == ctl.PASTE_COPIED_TEXT == "Copied. Press Command-V to paste."
    assert snap.transient == "" and snap.status_line == ctl.PASTE_COPIED_TEXT


@pytest.mark.parametrize("outcome, line, on_the_bar", [
    ("no_original", ctl.NOTHING_TO_USE, True),
    ("same", ctl.ORIGINAL_IN_PLACE, True),
    ("failed", ctl.USE_ORIGINAL_FAILED, True),
    ("busy", ctl.ORIGINAL_BUSY, False),
])
def test_a_press_with_nothing_to_use_is_never_silent(outcome, line, on_the_bar):
    """The bar says so briefly (test_app_bar has its words); the status line says it for a
    moment, not until the next dictation. A busy press leaves the bar to the dictation under
    way."""
    from sayso import original

    c, _, _, state = ready_with(OriginalSession(original.Used(outcome)))
    before = state.outcome().seq
    c.use_original()
    snap = state.snapshot()
    assert snap.transient == line and snap.status_line == line and snap.notice == ""
    out = state.outcome()
    if on_the_bar:
        assert (out.seq, out.status, out.injected, out.code) == (before + 1, "ok", False, outcome)
    else:
        assert out.seq == before


def test_a_busy_press_says_so_without_inviting_a_retry():
    """Review round 2, Nit 4: once the dictation under way pastes, it is the last paste, so
    trying again would put back its original, not the one meant. Use Original has its own
    line; Paste Last Transcript keeps its own."""
    assert ctl.use_original_message("busy") == ctl.ORIGINAL_BUSY
    assert ctl.ORIGINAL_BUSY == "A dictation is in progress, so Sayso did not use the original."
    assert "again" not in ctl.ORIGINAL_BUSY.lower()
    assert ctl.paste_message("busy") == ctl.PASTE_BUSY_TEXT != ctl.ORIGINAL_BUSY


def test_a_press_while_listening_shows_on_the_status_line_and_the_ticks_keep_it():
    """Validator round 2, Low 1: a press while Listening says so on the status line (the menu's
    first line) for its few seconds, also across the 200 ms ticks of the recording. The bar
    gets no result of its own, so it stays on Listening, the sign that the mic is open."""
    from sayso import original, session as session_module

    c, _, engine, state = ready_with(OriginalSession(original.Used(session_module.PASTE_BUSY)))
    engine.session_state_value = "RECORDING"
    c.tick()
    assert state.snapshot().status_line == "Listening…"
    before = state.outcome().seq
    c.use_original()
    for _ in range(3):
        c.tick()
        assert state.snapshot().status_line == ctl.ORIGINAL_BUSY
    assert c.menu()[0].title == ctl.ORIGINAL_BUSY
    assert state.outcome().seq == before


def test_sayso_stopping_says_nothing():
    from sayso import original, session as session_module

    c, _, _, state = ready_with(OriginalSession(original.Used(session_module.PASTE_CLOSING)))
    before = state.outcome().seq
    c.use_original()
    snap = state.snapshot()
    assert snap.transient == snap.notice == "" and state.outcome().seq == before


def test_a_session_that_raises_ends_in_the_failed_message():
    from sayso import original

    c, _, _, state = ready_with(OriginalSession(RuntimeError("boom")))
    c.use_original()
    assert state.snapshot().transient == ctl.USE_ORIGINAL_FAILED
    assert state.outcome().code == original.FAILED


def test_nothing_happens_while_sayso_is_not_ready_or_has_no_session():
    session = OriginalSession()
    c, _, engine, state = ready_with(session)
    state.stopped()
    c.use_original()
    state.ready()
    engine.session = None
    c.use_original()
    assert session.asked == []


def test_keys_still_held_after_the_wait_only_copy():
    clock = KeyClock()
    session = OriginalSession()
    c, *_ = ready_with(session, held_keys=lambda: 0x00040000 | 0x00100000, sleep=clock.sleep,
                       clock=clock)
    c.use_original()
    assert session.asked == [False]
    assert clock.now >= ctl.KEYS_UP_WAIT_S and set(clock.slept) == {ctl.KEYS_UP_POLL_S}


def test_it_waits_for_the_shortcuts_keys_to_come_up_before_pasting():
    clock = KeyClock()
    held = iter([0x00100000, 0x00100000, 0x00040000, 0])
    session = OriginalSession()
    c, *_ = ready_with(session, held_keys=lambda: next(held), sleep=clock.sleep, clock=clock)
    c.use_original()
    assert session.asked == [True] and len(clock.slept) == 3


def test_the_default_key_check_is_the_injectors(monkeypatch):
    from sayso import inject

    reads = []
    monkeypatch.setattr(inject, "held_modifiers", lambda: reads.append(1) or 0)
    session = OriginalSession()
    c, *_ = ready_with(session)
    c.use_original()
    assert reads == [1] and session.asked == [True]


def test_a_second_press_while_one_is_under_way_is_ignored():
    queued = []
    session = OriginalSession()
    c, *_ = ready_with(session, run_async=queued.append)
    c.use_original()
    first = len(queued)   # the launch may have queued its own work: count from here
    c.use_original()
    assert len(queued) == first
    queued.pop()()
    assert session.asked == [True]
    c.use_original()
    assert len(queued) == first


def test_the_shortcut_is_wanted_only_while_sayso_can_act_on_it():
    c, _, engine, state = ready_with(OriginalSession())
    assert c.shortcut_wanted() == "<ctrl>+<cmd>+z"
    engine.session = None
    assert c.shortcut_wanted() == ""
    engine.session = OriginalSession()
    state.stopped()
    assert c.shortcut_wanted() == ""
    cfg = dataclasses.replace(Config(), hotkey=dataclasses.replace(Config().hotkey,
                                                                    use_original=""))
    off, _, engine, _ = ready_with(OriginalSession(), cfg=cfg)
    assert off.shortcut_wanted() == "" and off.use_original_status == ""


@pytest.mark.parametrize("use_original, chord", [
    ("<alt>+z", "<fn>"),                       # macOS would refuse it
    ("ctrl-cmd-z", "<fn>"),                    # cannot be read
    ("<ctrl>+<cmd>+z", "<ctrl>+<cmd>+z"),      # also the dictation shortcut, valid before
    ("<cmd>+<ctrl>+z", "<fn>|<ctrl_r>+<cmd>+z"),
])
def test_a_shortcut_that_cannot_work_is_never_registered_and_dictation_still_starts(
        use_original, chord):
    cfg = dataclasses.replace(Config(), hotkey=dataclasses.replace(
        Config().hotkey, chord=chord, use_original=use_original))
    c, _, engine, state = ready_with(OriginalSession(), cfg=cfg)
    assert engine.starts == 1 and state.snapshot().phase == "ready"
    assert c.shortcut_wanted() == ""


def test_a_clash_with_the_dictation_shortcut_still_running_counts_too():
    """Settings changed the dictation shortcut, but the running dictation still listens for
    the old one until Sayso is reopened: the Use Original shortcut stays off until then."""
    from types import SimpleNamespace

    c, _, engine, _ = ready_with(OriginalSession())
    engine.cfg = SimpleNamespace(hotkey=SimpleNamespace(chord="<fn>|<ctrl>+<cmd>+z"))
    assert c.shortcut_wanted() == ""
    engine.cfg = SimpleNamespace(hotkey=SimpleNamespace(chord="<fn>"))
    assert c.shortcut_wanted() == "<ctrl>+<cmd>+z"


# ---- the keyboard layout -------------------------------------------------------------------------

def test_the_app_reads_the_keyboard_layout_before_anything_of_the_engine_runs(monkeypatch):
    """The engine's threads may not ask macOS for it: that ends the app (see keylayout.py)."""
    events = []
    monkeypatch.setattr(ctl.keylayout, "keep", lambda: events.append("layout"))
    c, _shell, engine, _state, _marks = make(granted())
    start = engine.start
    monkeypatch.setattr(engine, "start", lambda: (events.append("engine"), start())[1])
    c.launch()
    assert events == ["layout", "engine"]


def test_every_tick_looks_at_the_layout_also_during_the_setup(monkeypatch):
    looks = []
    monkeypatch.setattr(ctl.keylayout, "keep", lambda: looks.append(1))
    for perms in (FakePermissions(), granted()):
        c, _shell, _engine, _state, _marks = make(perms)
        c.launch()
        del looks[:]
        c.tick()
        c.tick()
        assert len(looks) == 2
