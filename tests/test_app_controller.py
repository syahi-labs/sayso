"""The controller: what each click does, when the engine starts, and that nothing prompts."""
import dataclasses

from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource, run_now
from sayso import config
from sayso.app import controller as ctl, errors, menu_model as mm, report
from sayso.app.engine import Engine
from sayso.app.permissions import LoginResult, MIC_GRANTED
from sayso.app.settings import StubSmartHook
from sayso.app.state import AppState
from sayso.config import Config


class FakeEngine:
    def __init__(self, state):
        self.state, self.running, self.starts, self.stopped, self.applied = state, False, 0, 0, []
        self.session_state_value = "IDLE"

    def start(self):
        self.starts += 1
        self.running = True
        self.state.ready()
        return True

    def stop(self):
        self.stopped += 1

    def session_state(self):
        return self.session_state_value

    def apply_refine_backend(self, cfg):
        self.applied.append(cfg.refine.backend)


def fake_model(present=True):
    # no real disk or network: the guide's model is a fake
    return lambda cfg: FakeSource(present=present)


def make(perms=None, *, cfg=None, login=None, seen=False, source_present=True, load_cfg=None, **kw):
    shell, state = FakeShell(), AppState()
    engine = FakeEngine(state)
    marks = []
    c = ctl.AppController(shell, state=state, engine=engine, permissions=perms or FakePermissions(),
                          login=login or FakeLogin(), load_cfg=load_cfg or (lambda: cfg or Config()),
                          run_async=run_now, guide_seen=lambda: seen,
                          mark_guide_seen=lambda: marks.append(1),
                          model_source=fake_model(source_present), **kw)
    return c, shell, engine, state, marks


def granted():
    p = FakePermissions()
    p.grant_all()
    return p


def test_a_first_launch_with_nothing_granted_shows_the_guide_once_and_does_not_listen():
    c, shell, engine, state, marks = make()
    c.launch()
    assert shell.events == ["guide"] and marks == [1]
    assert engine.starts == 0 and state.snapshot().phase == "needs_setup"


def test_a_second_launch_with_setup_missing_stays_quiet_in_the_menu():
    c, shell, engine, state, marks = make(seen=True)
    c.launch()
    assert shell.events == [] and marks == [] and engine.starts == 0
    assert c.menu()[0].title == "Setup needed"


def test_launch_with_everything_granted_starts_listening_and_shows_nothing():
    c, shell, engine, state, _ = make(granted())
    c.launch()
    assert engine.starts == 1 and shell.events == []


def test_launch_makes_no_permission_request():
    perms = FakePermissions()
    c, *_ = make(perms)
    c.launch()
    c.menu()
    c.tick()
    assert perms.calls == []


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


def test_choosing_a_tier_writes_the_config_and_switches_live():
    c, shell, engine, *_ = make(granted(), load_cfg=lambda: config.load_config(config.DEFAULT_CONFIG_PATH))
    c.handle("tier:power")
    assert config.load_config(config.DEFAULT_CONFIG_PATH).refine.backend == "ollama"
    assert engine.applied == ["ollama"]
    assert shell.events[-1][0] == "alert" and "Ollama" in shell.events[-1][2]
    c.handle("tier:basic")
    assert engine.applied == ["ollama", "basic"] and len(shell.events) == 1


def test_choosing_smart_goes_to_the_stub_and_changes_nothing():
    c, shell, engine, *_ = make(granted(), smart=StubSmartHook())
    c.handle("tier:smart")
    assert not config.DEFAULT_CONFIG_PATH.exists() and engine.applied == []
    assert shell.events == [("alert", "Smart clean-up", "Smart clean-up is not available in this version yet.")]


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
    assert any(i.title == "Smart" for i in c.menu())
    c.handle("tier:smart")
    assert shell.events[-1] == ("alert", "Smart clean-up", "hooked")


def test_start_at_login_toggles_and_explains_a_failure():
    login = FakeLogin()
    c, shell, *_ = make(granted(), login=login)
    c.handle("login")
    assert login.calls == [True] and shell.events == []
    c.handle("login")
    assert login.calls == [True, False]
    bad = FakeLogin(result=LoginResult(False, "not signed, add it by hand"))
    c2, shell2, *_ = make(granted(), login=bad)
    c2.handle("login")
    assert shell2.events == [("alert", "Start at login", "not signed, add it by hand")]


def test_start_at_login_that_needs_approval_says_where():
    class Pending(FakeLogin):
        def set_enabled(self, enabled):
            self._status = mm.LOGIN_NEEDS_APPROVAL
            return LoginResult(True)

    c, shell, *_ = make(granted(), login=Pending())
    c.handle("login")
    assert "Login Items" in shell.events[-1][2]


def test_open_settings_folder_creates_it_and_opens_it(tmp_path):
    c, shell, *_ = make(granted())
    c.handle("open_settings")
    kind, path = shell.events[-1]
    assert kind == "folder" and path == config.DEFAULT_CONFIG_PATH.parent and path.is_dir()


def test_about_and_quit():
    c, shell, engine, *_ = make(granted())
    c.handle("about")
    assert shell.events[-1][0] == "about" and "Runs on your Mac" in shell.events[-1][2]
    c.handle("quit")
    assert engine.stopped == 1 and shell.events[-1] == "quit"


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


def test_try_again_after_an_error_restarts_the_engine():
    c, shell, engine, state, _ = make(granted())
    state.fail("boom", engine_stopped=True)
    c.handle("retry")
    assert engine.starts == 1 and state.snapshot().error is None


def test_try_again_with_setup_missing_opens_the_guide_instead():
    c, shell, engine, state, _ = make(FakePermissions())
    state.fail("boom", engine_stopped=True)
    c.handle("fix:retry")
    assert engine.starts == 0 and shell.events == ["guide"]


def test_try_again_with_a_still_broken_config_keeps_the_error():
    calls = [0]

    def flaky():
        calls[0] += 1
        raise errors.ConfigError("bad")

    shell, state = FakeShell(), AppState()
    c = ctl.AppController(shell, state=state, engine=FakeEngine(state), permissions=granted(),
                          login=FakeLogin(), load_cfg=flaky, run_async=run_now, guide_seen=lambda: True,
                          model_source=fake_model())
    c.handle("retry")
    assert state.snapshot().error.kind == errors.BAD_CONFIG and c.engine.starts == 0


def test_a_click_that_raises_becomes_a_plain_alert():
    login = FakeLogin()
    login.set_enabled = lambda enabled: (_ for _ in ()).throw(RuntimeError("kaboom"))
    c, shell, *_ = make(granted(), login=login)
    c.handle("login")
    assert shell.events[-1][0] == "alert" and "kaboom" not in shell.events[-1][2]


# ---- Check setup ------------------------------------------------------------------------------

def test_check_setup_shows_checking_then_the_lines_and_never_opens_the_mic():
    mic = []
    runs = []
    lines = [report.ReportLine("Memory", report.OK, "6.0 GB free")]
    c, shell, *_ = make(granted(), check_runner=lambda cfg, last: runs.append(last) or lines,
                        mic_tester=lambda: mic.append(1) or "x")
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


def test_a_failing_check_is_a_plain_line():
    def boom(cfg, last):
        raise RuntimeError("secret detail")

    c, shell, *_ = make(granted(), check_runner=boom)
    c.check_setup()
    lines = shell.events[-1][1]
    assert lines[0].status == report.ATTENTION and "secret detail" not in lines[0].text


def test_the_microphone_is_opened_only_by_the_test_button():
    mic = []
    c, shell, *_ = make(granted(), mic_tester=lambda: mic.append(1) or "The microphone works.")
    c.check_setup()
    assert mic == []
    c.test_microphone()
    assert mic == [1]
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
    engine.start = lambda: False
    c.handle("retry")
    assert shell.events[-1][0] == "alert" and "shutting down" in shell.events[-1][2]


def test_a_tier_switch_does_not_reread_a_file_that_has_a_typo_elsewhere():
    c, shell, engine, state, _ = make(granted())
    c.handle("tier:power")
    assert state.snapshot().error is None
    assert c.cfg.refine.backend == "ollama" and engine.applied == ["ollama"]


def test_test_microphone_while_listening_does_not_open_a_second_stream():
    mic = []
    c, shell, engine, state, _ = make(granted(), mic_tester=lambda: mic.append(1) or "x")
    state.ready()
    c.test_microphone()
    assert mic == [] and "already listening" in shell.events[-1][1]


def openai_cfg():
    base = Config()
    return dataclasses.replace(base, refine=dataclasses.replace(
        base.refine, backend="openai", model="my-model", base_url="http://localhost:1234/v1"))


def test_choosing_power_on_an_openai_server_changes_nothing_and_names_the_server():
    c, shell, engine, *_ = make(granted(), cfg=openai_cfg())
    c.handle("tier:power")
    assert not config.DEFAULT_CONFIG_PATH.exists()      # config.toml untouched, not even created
    assert engine.applied == [] and c.cfg.refine.backend == "openai"
    kind, title, text = shell.events[-1]
    assert kind == "alert" and "OpenAI-compatible server (my-model)" in text and "Ollama" not in text
    assert "key" not in text.lower() and "localhost" not in text


def test_choosing_power_on_an_existing_config_file_leaves_the_file_byte_for_byte():
    path = config.DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('# mine\n[refine]\nbackend = "openai"  # my server\n', encoding="utf-8")
    before = path.read_bytes()
    c, *_ = make(granted(), cfg=openai_cfg())
    c.handle("tier:power")
    assert path.read_bytes() == before


def test_choosing_basic_from_an_openai_server_still_works():
    c, shell, engine, *_ = make(granted(), cfg=openai_cfg())
    c.handle("tier:basic")
    assert engine.applied == ["basic"]
    assert config.load_config(config.DEFAULT_CONFIG_PATH).refine.backend == "basic"
