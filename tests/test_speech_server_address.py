"""Which speech server addresses Sayso takes (#23). The recording travels to that server, so plain
http is for a server on this Mac only, by the same rule as the clean-up server's address.

Nothing here connects: the network guard of conftest.py stands behind every test, and the ones that
look at connections replace `socket.create_connection`."""
import dataclasses
import socket

import pytest

from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource, run_now
from sayso import cli, config, connect, doctor
from sayso.app import controller as ctl, errors, menu_model, report
from sayso.app.home import model as home_model
from sayso.app.engine import Engine, prepare_config
from sayso.app.state import AppState
from sayso.config import Config, load_config
from sayso.refine import endpoint
from sayso.refine.endpoint import validate_base_url, validate_remote_url
from sayso.stt.remote import RemoteTranscriber

SETTING = "stt.remote_url"
TO_THIS_MAC = '. To dictate on this Mac instead, set stt.backend = "auto" in config.toml.'

ACCEPTED = [
    "https://speech.example.com", "https://speech.example.com:8443/api/", "HTTPS://Speech.Example.com",
    "https://192.0.2.7:8000", "https://192.168.1.10", "https://meera-mac.local:8000",
    "https://[2001:db8::7]:8000", "https://localhost", "  https://speech.example.com  ",
    "http://localhost", "http://localhost:8000", "HTTP://LOCALHOST:8000", "http://localhost.:8000",
    "http://127.0.0.1:8000", "http://127.0.0.2", "http://127.0.0.1:8000/", "http://[::1]:8000",
    "http://[0:0:0:0:0:0:0:1]",
]
REFUSED = [
    # plain http to anything that is not this Mac
    "http://speech.example.com", "HTTP://speech.example.com", "http://192.0.2.7:8000",
    "http://192.168.1.10", "http://10.0.0.5", "http://meera-mac.local:8000",
    "http://[2001:db8::7]:8000", "http://[fe80::1]", "http://0.0.0.0:8000", "http://[::]:8000",
    "http://localhost.example.com", "http://box.localhost", "http://notlocalhost",
    "http://127.0.0.1.example.com", "http://127.1", "http://2130706433",
    # no scheme, or another one, or no host
    "speech.example.com", "localhost:8000", "//localhost:8000", "ftp://localhost", "ws://localhost",
    "http://", "https://", "https:///speech",
    # a user name or a password, also on this Mac and over https
    "https://meera@example.com", "https://meera:pw@example.com",
    "http://meera:pw@localhost:8000", "http://localhost@example.com",
    "http://speech.example.com\\@localhost",
    # what two readers of the address could read differently
    "http://local host:8000", "http://localhost\t:8000", "https://speech.example.com/a\nb",
    "http://localhost\\.example.com",
    "https://speech.example.com?key=x", "https://speech.example.com#x",
    "http://localhost:99999", "http://[::1",
    # a bare ? or #, which urlsplit reads as an empty part
    "https://speech.example.com?", "https://speech.example.com#", "https://speech.example.com/?",
    "http://localhost:8000?#",
    # text around the brackets, which older Python reads as the name inside them
    "http://[::1]box.example.com", "http://box.example.com[::1]", "http://[::1]%40box.example.com",
    "http://box[::1]:8",
    # a percent escape inside the brackets, which counted as this Mac
    "http://[::1%2Ebox.example.com]", "http://[::1%5Dbox.example.com]",
    "http://[::1%40box.example.com]",
    # an address with a dot after it connects nowhere
    "http://127.0.0.1.:8000", "https://192.0.2.7.",
]


@pytest.mark.parametrize("url", ACCEPTED)
def test_an_address_that_is_taken(url):
    assert validate_remote_url(url) == url.strip().rstrip("/")
    assert validate_base_url(url) == url.strip().rstrip("/")


@pytest.mark.parametrize("url", REFUSED)
def test_an_address_that_is_refused_in_one_sentence(url):
    with pytest.raises(ValueError) as speech:
        validate_remote_url(url)
    with pytest.raises(ValueError):
        validate_base_url(url)   # one rule for both
    said = str(speech.value)
    assert said.startswith(SETTING + " ") and said.endswith(".")
    assert ". " not in said.replace("e.g. ", "").replace(TO_THIS_MAC, "x") and "\n" not in said
    assert "refine" not in said and "meera" not in said and "pw" not in said.split()


def test_http_to_another_computer_says_what_is_wrong_and_what_to_do():
    with pytest.raises(ValueError) as err:
        validate_remote_url("http://192.168.1.10:8000")
    said = str(err.value)
    assert "unencrypted" in said and "https://" in said
    assert said.endswith(TO_THIS_MAC) and "for a server on this Mac write http://127.0.0.1." in said
    assert "192.168" not in said


@pytest.mark.parametrize("url", [u for u in ACCEPTED if u.strip().lower().startswith("http://")])
def test_whatever_may_use_http_is_reached_as_this_mac(url):
    """Else it would go through a web proxy, in plain text."""
    assert connect.is_this_mac(connect.hostname_of(url))


def remote(url, **more):
    return {"stt.backend": "remote", "stt.remote_url": url, **more}


def test_the_settings_do_not_load_with_http_to_another_computer(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[stt]\nbackend = "remote"\nremote_url = "http://192.0.2.7:8000"\n',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="stt.remote_url uses http"):
        load_config(path)


def test_an_override_follows_the_same_rule():
    with pytest.raises(ValueError, match="stt.remote_url uses http"):
        load_config(None, remote("http://192.0.2.7:8000"))
    assert load_config(None, remote("https://192.0.2.7:8000")).stt.backend == "remote"


@pytest.mark.parametrize("backend", ["auto", "whisper", "whispercpp"])
def test_an_address_that_is_not_used_does_not_stop_the_settings_from_loading(backend):
    cfg = load_config(None, {"stt.backend": backend, "stt.remote_url": "http://192.0.2.7:8000"})
    assert cfg.stt.backend == backend


def test_an_empty_address_is_left_to_the_message_it_has():
    assert load_config(None, remote("")).stt.remote_url == ""
    with pytest.raises(ValueError, match="it is empty"):
        RemoteTranscriber("", 5, "", 5)


def test_the_transcriber_itself_takes_no_such_address():
    """Whatever builds it, the recording cannot be sent there."""
    with pytest.raises(ValueError, match="stt.remote_url uses http"):
        RemoteTranscriber("http://192.0.2.7:8000", 5, "", 5)


@pytest.fixture
def no_connections(monkeypatch):
    wanted = []

    def refuse(address, *args, **kwargs):
        wanted.append(address[:2])
        raise ConnectionRefusedError("no test connects")

    monkeypatch.setattr(socket, "create_connection", refuse)
    return wanted


@pytest.mark.parametrize("command", [["run"], ["once", "--file", "none.wav"], ["doctor"]])
def test_a_command_says_the_sentence_and_does_nothing_else(command, tmp_path, monkeypatch, capsys,
                                                           no_connections):
    path = tmp_path / "config.toml"
    path.write_text('[stt]\nbackend = "remote"\nremote_url = "http://192.0.2.7:8000"\n',
                    encoding="utf-8")
    monkeypatch.setattr(cli, "build_session", lambda *a, **k: pytest.fail("built a session"))
    assert cli.main([*command, "--config", str(path)]) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1
    assert err.startswith("config error: stt.remote_url uses http")
    assert no_connections == []


def app(load_cfg=prepare_config):
    shell, state = FakeShell(), AppState()
    permissions = FakePermissions()
    permissions.grant_all()
    engine = Engine(state, load_cfg=load_cfg, run_async=run_now,
                    build_session=lambda *a, **k: pytest.fail("built a session"))
    starts = []
    engine.start = lambda: starts.append(1) or True
    c = ctl.AppController(shell, state=state, engine=engine, permissions=permissions,
                          login=FakeLogin(), load_cfg=load_cfg, run_async=run_now,
                          guide_seen=lambda: True, mark_guide_seen=lambda: None,
                          model_source=lambda cfg: FakeSource(present=True))
    return c, shell, state, starts


def write_settings(url):
    config.DEFAULT_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.DEFAULT_CONFIG_PATH.write_text(f'[stt]\nbackend = "remote"\nremote_url = "{url}"\n',
                                          encoding="utf-8")


def alerts(shell):
    return [e[2] for e in shell.events if e[0] == "alert"]


def test_the_app_says_the_sentence_when_it_starts_and_does_not_listen(no_connections):
    write_settings("http://192.0.2.7:8000")
    c, shell, state, starts = app()
    c.launch()
    error = state.snapshot().error
    assert starts == [] and error.kind == errors.BAD_CONFIG
    assert error.title == "Your speech server address cannot be used"
    assert error.help.startswith("stt.remote_url uses http")
    assert alerts(shell) == [error.help]
    assert c.menu()[0].title == error.title
    assert no_connections == []


def test_check_setup_puts_the_sentence_first(no_connections):
    write_settings("http://192.0.2.7:8000")
    c, shell, state, starts = app()
    c._check_runner = lambda cfg, last: [report.ReportLine("Memory", report.OK, "fine")]
    c.launch()
    c.check_setup()
    lines = shell.events[-1][1]
    assert lines[0] == report.ReportLine("Speech server", report.ATTENTION,
                                         state.snapshot().error.help)
    assert [line.label for line in lines] == ["Speech server", "Memory"]


def test_try_again_says_it_again_until_the_address_is_put_right(no_connections):
    write_settings("http://192.0.2.7:8000")
    c, shell, state, starts = app()
    c.launch()
    c.handle("retry")
    assert starts == [] and len(alerts(shell)) == 2
    write_settings("https://192.0.2.7:8000")
    c.handle("retry")
    assert starts == [1] and state.snapshot().error is None and len(alerts(shell)) == 2


def test_another_mistake_in_the_settings_gets_no_alert():
    def bad():
        raise errors.ConfigError("hotkey.mode is 'x'")

    c, shell, state, starts = app(load_cfg=bad)
    c.launch()
    c.handle("retry")
    assert state.snapshot().error.title == "Your settings file has a mistake"
    assert alerts(shell) == []


def test_the_app_and_the_window_take_the_same_sentence():
    write_settings("http://speech.example.com")
    with pytest.raises(errors.ConfigError) as err:
        prepare_config(None)
    with pytest.raises(ValueError) as rule:
        validate_remote_url("http://speech.example.com")
    assert str(err.value) == str(rule.value)
    assert errors.friendly_error(err.value).help == str(rule.value)


def test_the_clean_up_server_s_address_is_said_in_the_app_the_same_way(no_connections):
    config.DEFAULT_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.DEFAULT_CONFIG_PATH.write_text(
        '[refine]\nbackend = "openai"\nbase_url = "http://192.0.2.7:1234/v1"\nmodel = "m"\n',
        encoding="utf-8")
    c, shell, state, starts = app()
    c._check_runner = lambda cfg, last: []
    c.launch()
    error = state.snapshot().error
    assert error.title == "Your clean-up server address cannot be used"
    assert error.help.startswith("refine.base_url uses http") and alerts(shell) == [error.help]
    c.check_setup()
    assert [line.label for line in shell.events[-1][1]] == ["Clean-up server"]


# ---- a settings file that still asks for Ollama (#76) is checked like any other --------------

SECRET = "http://meera:hunter2@example.com:8000"


@pytest.mark.parametrize("how", ["file", "override"])
@pytest.mark.parametrize("url,says", [(SECRET, "user name or password"),
                                      ("http://192.0.2.7:8000", "unencrypted")])
def test_an_old_ollama_value_does_not_skip_the_check(tmp_path, how, url, says):
    path = tmp_path / "config.toml"
    old = '[refine]\nbackend = "ollama"\nhost = "http://localhost:11434"\n' if how == "file" else ""
    path.write_text(f'{old}[stt]\nbackend = "remote"\nremote_url = "{url}"\n', encoding="utf-8")
    overrides = {"refine.backend": "ollama"} if how == "override" else None
    with pytest.raises(ValueError, match=says) as err:
        load_config(path, overrides)
    assert "hunter2" not in str(err.value) and "meera" not in str(err.value)


def test_an_old_ollama_value_with_a_good_address_still_loads():
    cfg = load_config(None, remote("https://speech.example.com", **{"refine.backend": "ollama"}))
    assert cfg.ollama_removed and cfg.refine.backend == "basic"


# ---- doctor shows no user name and no password, however the settings were built ---------------

WITH_A_PASSWORD = [
    "https://meera:hunter2@example.com", "meera:hunter2@example.com",
    "http://meera:hunter2@localhost:8000", "https://meera:hunter2@[bad",
    "https://meera:hunter2/x@example.com", "https://meera:hunter2#x@example.com",
    "https://meera:12/hunter2@example.com", "meera:hunter2@",
    # a password with both @ and /: what is read as the host is a part of it
    "http://meera:p@hunter2/rest@example.com", "https://meera:p@hunter2?x@example.com",
    "https://meera:p@hunter2#x@example.com",
    "http://meera:hu@nter:2x/@box", "http://meera:p@hunter2:2x",   # no readable port
    "http://meera:hunter2%40localhost", "meera:hunter2%40localhost",   # an @ written as %40
    "http://meera:hunter2\uff20localhost",   # a full-width @
    "http://meera:hunter2%40x@example.com",
]


def all_doctor_says(cfg, answer):
    probes = dict(doctor.DEFAULT_PROBES)
    probes.update(remote_health=answer, openai_models=lambda *a: ["m"],
                  input_devices=lambda: [], backend_choice=lambda c: ("remote", ""))
    checks = doctor.run_checks(cfg, probes)
    return "\n".join(f"{c.name} {c.detail} {c.fix}" for c in checks)


def unreachable(*args):
    raise OSError("down")


@pytest.mark.parametrize("answer", [unreachable, lambda *a: {"ok": True}])
@pytest.mark.parametrize("url", WITH_A_PASSWORD)
def test_doctor_never_shows_a_user_name_or_password(url, answer):
    cfg = Config()
    cfg = dataclasses.replace(
        cfg, stt=dataclasses.replace(cfg.stt, backend="remote", remote_url=url),
        refine=dataclasses.replace(cfg.refine, backend="openai", base_url=url, model="m"))
    said = all_doctor_says(cfg, answer)
    assert "hunter2" not in said and "meera" not in said
    row = next(r for r in home_model.settings_rows(cfg, running=cfg, login_status=menu_model.LOGIN_OFF,
                                                  smart_present=False) if r.id == "speech")
    assert "hunter2" not in row.desc and "meera" not in row.desc


@pytest.mark.parametrize("url", WITH_A_PASSWORD)
def test_an_address_that_may_hold_a_password_is_shown_as_a_host_or_not_at_all(url):
    shown = endpoint.shown_address(url)
    assert "meera" not in shown and "hunter2" not in shown and "nter" not in shown.split()
    assert shown in (endpoint.NOT_SHOWN, "example.com", "speech.example.com", "localhost")


def test_a_path_is_not_a_reason_to_hide_an_address_without_an_at():
    url = "https://speech.example.com/api%20v2"
    assert endpoint.shown_address(url) == url
