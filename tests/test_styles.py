import dataclasses
import json

import pytest
from fakes import FakeRefiner, FakeTranscriber, build, with_ollama_refiner

from sayso import cli, styles
from sayso.config import Config, load_config
from sayso.stt.remote import RemoteTranscriber
from sayso.styles import StyleResolver, resolve_mode, validate_app_styles
from sayso.styles import frontmost_pid as real_frontmost_pid   # conftest stands in for it later

MAIL, SLACK = "com.apple.mail", "com.tinyspeck.slackmacgap"
TABLE = ((MAIL, "formal"), (SLACK, "clean"))


class Front:
    """A frontmost-app provider the test can change between calls."""

    def __init__(self, bundle=None):
        self.bundle, self.reads = bundle, 0

    def __call__(self):
        self.reads += 1
        return self.bundle


# ---- config ------------------------------------------------------------------------------------

def write(tmp_path, body):
    p = tmp_path / "config.toml"
    p.write_text(body, encoding="utf-8")
    return p


def test_config_reads_the_apps_table(tmp_path):
    cfg = load_config(write(tmp_path, '[refine]\nmode = "hindi"\n[refine.apps]\n'
                                      '"com.apple.mail" = "formal"\n'
                                      '"com.tinyspeck.slackmacgap" = "clean"\n'))
    assert cfg.refine.mode == "hindi"
    assert dict(cfg.refine.apps) == {MAIL: "formal", SLACK: "clean"}


def test_config_default_has_no_app_styles():
    assert Config().refine.apps == ()


def test_config_lowercases_bundle_ids(tmp_path):
    cfg = load_config(write(tmp_path, '[refine.apps]\n"Com.Apple.Mail" = "formal"\n'))
    assert cfg.refine.apps == ((MAIL, "formal"),)


@pytest.mark.parametrize("key", ["mail", "com..apple", "com.apple.", ".com.apple", "com apple.mail",
                                 "com.apple.mail!", "", "x" * 300 + ".y"])
def test_config_rejects_a_key_that_is_not_a_bundle_id(tmp_path, key):
    p = write(tmp_path, f'[refine.apps]\n"{key}" = "formal"\n')
    with pytest.raises(ValueError, match="not a bundle id"):
        load_config(p)


def test_config_rejects_an_unknown_mode_and_names_the_entry(tmp_path):
    p = write(tmp_path, '[refine.apps]\n"com.apple.mail" = "polite"\n')
    with pytest.raises(ValueError, match=r"refine\.apps\.com\.apple\.mail must be one of "
                                         r"clean, hindi, english, formal, got 'polite'"):
        load_config(p)


def test_config_rejects_a_non_string_mode(tmp_path):
    with pytest.raises(ValueError, match="must be one of"):
        load_config(write(tmp_path, '[refine.apps]\n"com.apple.mail" = 3\n'))


def test_config_rejects_apps_that_is_not_a_table(tmp_path):
    with pytest.raises(ValueError, match="must be a table"):
        load_config(write(tmp_path, '[refine]\napps = "formal"\n'))


def test_config_rejects_two_keys_that_differ_only_in_case(tmp_path):
    p = write(tmp_path, '[refine.apps]\n"com.apple.mail" = "formal"\n"COM.apple.mail" = "clean"\n')
    with pytest.raises(ValueError, match="listed twice"):
        load_config(p)


def test_bad_apps_table_is_a_config_error_on_the_command_line(tmp_path, capsys):
    p = write(tmp_path, '[refine.apps]\n"mail" = "formal"\n')
    assert cli.main(["styles", "--config", str(p)]) == 2
    assert "config error" in capsys.readouterr().err


def test_validate_returns_pairs_in_order():
    assert validate_app_styles({SLACK: "clean", MAIL: "formal"}) == (
        (SLACK, "clean"), (MAIL, "formal"))


# ---- resolver ----------------------------------------------------------------------------------

def test_resolve_mode_uses_the_table_entry():
    assert resolve_mode(TABLE, MAIL, "clean") == "formal"
    assert resolve_mode(TABLE, SLACK, "english") == "clean"


def test_resolve_mode_ignores_case_in_the_app_id():
    assert resolve_mode(TABLE, "COM.Apple.Mail", "clean") == "formal"


@pytest.mark.parametrize("bundle", ["com.example.other", "", None])
def test_unknown_or_missing_app_falls_back_to_the_default(bundle):
    assert resolve_mode(TABLE, bundle, "hindi") == "hindi"


def test_resolver_uses_the_fake_frontmost_provider():
    front = Front(MAIL)
    r = StyleResolver(TABLE, "clean", provider=front)
    assert r.mode_now() == "formal"
    front.bundle = "com.example.other"
    assert r.mode_now() == "clean"
    front.bundle = None
    assert r.mode_now() == "clean"


def test_resolver_with_no_table_never_reads_the_frontmost_app():
    front = Front(MAIL)
    assert StyleResolver((), "english", provider=front).mode_now() == "english"
    assert front.reads == 0


def test_a_broken_provider_falls_back_to_the_default():
    def boom():
        raise RuntimeError("no window server")

    r = StyleResolver(TABLE, "hindi", provider=boom)
    assert r.mode_now() == "hindi"
    assert r.describe() == (None, "hindi", False)


def win(layer, pid):
    return {"kCGWindowLayer": layer, "kCGWindowOwnerPID": pid, "kCGWindowOwnerName": "x"}


def test_the_front_window_on_layer_zero_decides_the_app():
    apps = {10: "com.apple.mail", 20: "com.example.dock", 30: "com.example.other"}
    windows = [win(25, 20), win(0, 10), win(0, 30)]     # a menu bar item, then two app windows
    assert styles.bundle_from_windows(windows, apps.get) == "com.apple.mail"


def test_windows_off_layer_zero_are_skipped():
    assert styles.bundle_from_windows([win(24, 1), win(-1, 2)], lambda pid: "x.y") is None


def test_an_empty_or_missing_window_list_is_no_app():
    assert styles.bundle_from_windows([], lambda pid: "x.y") is None
    assert styles.bundle_from_windows(None, lambda pid: "x.y") is None


def test_a_pid_with_no_running_application_is_no_app():
    assert styles.bundle_from_windows([win(0, 99)], lambda pid: None) is None


def test_a_window_without_a_pid_is_no_app():
    assert styles.bundle_from_windows([{"kCGWindowLayer": 0}], lambda pid: "x.y") is None


def test_the_front_windows_process_comes_from_the_same_list():
    assert styles.pid_from_windows([win(25, 20), win(0, 10), win(0, 30)]) == 10
    assert styles.pid_from_windows([win(24, 1)]) is None
    assert styles.pid_from_windows([{"kCGWindowLayer": 0}, win(0, 10)]) is None   # not the next one
    assert styles.pid_from_windows(None) is None


def test_the_front_app_and_its_process_are_read_from_the_window_server(monkeypatch):
    import sys
    import types

    asked = []
    quartz = types.SimpleNamespace(
        kCGNullWindowID=0, kCGWindowListExcludeDesktopElements=16,
        kCGWindowListOptionOnScreenOnly=1,
        CGWindowListCopyWindowInfo=lambda options, window: asked.append((options, window))
        or [win(25, 20), win(0, 10)])
    apps = {10: types.SimpleNamespace(bundleIdentifier=lambda: "com.apple.mail")}
    appkit = types.SimpleNamespace(NSRunningApplication=types.SimpleNamespace(
        runningApplicationWithProcessIdentifier_=apps.get))
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    assert real_frontmost_pid() == 10
    assert styles.frontmost_bundle_id() == "com.apple.mail"
    assert asked == [(17, 0)] * 2
    apps.clear()                                     # it quit in that moment
    assert styles.frontmost_bundle_id() is None


def test_missing_frameworks_raise_a_named_error(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_frameworks(name, *a, **k):
        if name in ("AppKit", "Quartz"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_frameworks)
    for read in (styles.frontmost_bundle_id, real_frontmost_pid):
        with pytest.raises(styles.FrontAppUnavailable):
            read()
    r = StyleResolver(TABLE, "english")
    assert r.mode_now() == "english"
    assert r.describe() == (None, "english", True)


def test_resolver_default_provider_is_looked_up_at_call_time(monkeypatch):
    monkeypatch.setattr(styles, "frontmost_bundle_id", lambda: MAIL)
    assert StyleResolver(TABLE, "clean").mode_now() == "formal"


def test_warmup_reads_once_and_never_raises():
    front = Front(MAIL)
    StyleResolver(TABLE, "clean", provider=front).warmup()
    assert front.reads == 1

    def boom():
        raise ImportError("x")

    StyleResolver(TABLE, "clean", provider=boom).warmup()


def test_an_unquoted_dotted_key_gets_a_hint_to_quote_it(tmp_path):
    p = write(tmp_path, '[refine.apps]\ncom.apple.mail = "formal"\n')
    with pytest.raises(ValueError, match=r'Quote it: "com\.apple\.mail" = "formal"'):
        load_config(p)


# ---- session -----------------------------------------------------------------------------------

def session_with(front, **kw):
    cfg = with_ollama_refiner(Config())
    resolver = StyleResolver(TABLE, cfg.refine.mode, provider=front)
    return build(cfg=cfg, styles=resolver, **kw)


def test_the_mode_is_chosen_when_recording_starts_not_when_it_stops():
    front = Front(MAIL)
    s, p = session_with(front)
    s.toggle()
    front.bundle = "com.example.other"      # the user switched apps before the paste
    s.toggle()
    assert p["refiner"].modes == ["formal"]
    assert p["history"].records[0]["mode"] == "formal"


def test_the_app_is_read_once_per_recording():
    front = Front(MAIL)
    s, p = session_with(front)
    s.toggle()
    s.toggle()
    assert front.reads == 1


def test_each_recording_gets_its_own_mode():
    front = Front(MAIL)
    s, p = session_with(front)
    s.toggle()
    s.toggle()
    front.bundle = SLACK
    s.toggle()
    s.toggle()
    front.bundle = "com.example.other"
    s.toggle()
    s.toggle()
    assert p["refiner"].modes == ["formal", "clean", "clean"]


def test_an_unknown_frontmost_app_uses_refine_mode():
    cfg = with_ollama_refiner(Config())
    cfg = dataclasses.replace(cfg, refine=dataclasses.replace(cfg.refine, mode="hindi"))
    s, p = build(cfg=cfg, styles=StyleResolver(TABLE, "hindi", provider=Front("com.example.other")))
    s.toggle()
    s.toggle()
    assert p["refiner"].modes == ["hindi"]
    assert p["history"].records[0]["mode"] == "hindi"


def test_a_missing_frontmost_app_uses_refine_mode():
    s, p = session_with(Front(None))
    s.toggle()
    s.toggle()
    assert p["refiner"].modes == ["clean"]


def test_the_default_session_reads_the_table_from_config():
    cfg = with_ollama_refiner(Config())
    cfg = dataclasses.replace(cfg, refine=dataclasses.replace(cfg.refine, apps=TABLE))
    s, p = build(cfg=cfg)
    assert s.styles.table == TABLE and s.styles.default == "clean"


def test_a_cancelled_recording_leaves_no_mode_behind():
    front = Front(MAIL)
    s, p = session_with(front)
    s.toggle()
    s.cancel()
    front.bundle = None
    s.toggle()
    s.toggle()
    assert p["refiner"].modes == ["clean"]


def test_history_and_log_records_never_carry_the_bundle_id():
    front = Front(MAIL)
    seen = []
    s, p = session_with(front, on_record=seen.append)
    s.toggle()
    s.toggle()
    for rec in p["history"].records + seen:
        assert MAIL not in json.dumps(rec, ensure_ascii=False)
        assert "bundle" not in json.dumps(rec).lower()
    # The record has the same keys with or without a table; only the mode value differs.
    plain, q = build(cfg=with_ollama_refiner(Config()))
    plain.toggle()
    plain.toggle()
    assert set(p["history"].records[0]) == set(q["history"].records[0])


def test_process_audio_without_a_mode_uses_refine_mode():
    s, p = session_with(Front(MAIL))
    rec = s.process_audio(p["recorder"].audio)
    assert rec["mode"] == "clean" and p["refiner"].modes == ["clean"]


def test_a_transcriber_that_does_not_take_mode_is_called_as_before():
    s, p = session_with(Front(MAIL), transcriber=FakeTranscriber())
    s.toggle()
    s.toggle()
    assert p["transcriber"].calls == ["hi"]


# ---- remote ------------------------------------------------------------------------------------

def test_a_remote_transcriber_sends_the_per_app_mode(tone_audio):
    from test_remote import PROMPT, URL, FakePost, parts_of
    audio, sr = tone_audio
    post = FakePost()
    RemoteTranscriber(URL, 6.0, PROMPT, 5, post=post, mode="clean").transcribe(
        audio, sr, "hi", mode="formal")
    _, body, content_type, _ = post.calls[0]
    assert parts_of(body, content_type)["mode"][1] == b"formal"


def test_the_session_hands_the_captured_mode_to_a_remote_transcriber():
    class Remote(FakeTranscriber):
        supports_mode = True

        def transcribe(self, audio, sr, language, mode=None):
            self.calls.append(mode)
            return super().transcribe(audio, sr, language)

    s, p = session_with(Front(MAIL), transcriber=Remote())
    s.toggle()
    s.toggle()
    assert p["transcriber"].calls == ["formal", "hi"]


# ---- command line ------------------------------------------------------------------------------

def test_styles_command_lists_the_table_and_the_frontmost_app(tmp_path, monkeypatch, capsys):
    cfg = write(tmp_path, '[refine]\nmode = "english"\n[refine.apps]\n'
                          '"com.apple.mail" = "formal"\n"com.tinyspeck.slackmacgap" = "clean"\n')
    monkeypatch.setattr(cli, "StyleResolver",
                        lambda table, default: StyleResolver(table, default, provider=lambda: MAIL))
    monkeypatch.setattr(cli, "build_session", lambda *a, **k: pytest.fail("must not record"))
    assert cli.main(["styles", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "default mode: english" in out
    assert "com.apple.mail -> formal" in out and "com.tinyspeck.slackmacgap -> clean" in out
    assert "frontmost app now: com.apple.mail -> formal" in out


def test_styles_command_with_no_table_and_no_readable_app(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "StyleResolver",
                        lambda table, default: StyleResolver(table, default, provider=lambda: None))
    assert cli.main(["styles", "--config", str(tmp_path / "none.toml")]) == 0
    out = capsys.readouterr().out
    assert "no per-app styles set" in out
    assert "frontmost app now: unknown -> clean" in out


# ---- start-up and the lock ---------------------------------------------------------------------

def test_the_front_app_is_not_read_while_the_session_lock_is_held():
    held = []
    holder = {}

    def provider():
        held.append(holder["s"]._lock._is_owned())
        return MAIL

    s, p = session_with(provider)
    holder["s"] = s
    s.toggle()
    s.toggle()
    assert held == [False]
    assert p["refiner"].modes == ["formal"]


def test_a_failed_recorder_start_keeps_no_mode():
    from fakes import FakeRecorder
    import numpy as np
    front = Front(MAIL)
    rec = FakeRecorder(np.zeros(32000, dtype=np.float32), start_exc=RuntimeError("no mic"))
    s, p = session_with(front, recorder=rec)
    s.toggle()
    assert s.state == "IDLE" and s._record_mode is None
    rec.start_exc = None
    front.bundle = None
    s.toggle()
    s.toggle()
    assert p["refiner"].modes == ["clean"]


def run_with(monkeypatch, tmp_path, config_body):
    from test_cli import FakeR, FakeT, StubRecorder
    cfgfile = tmp_path / "c.toml"
    cfgfile.write_text(config_body, encoding="utf-8")
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "make_transcriber", lambda cfg: FakeT())
    monkeypatch.setattr(cli, "make_refiner", lambda cfg: FakeR())
    monkeypatch.setattr(cli, "Recorder", StubRecorder)
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda *a: None)
    reads = []
    monkeypatch.setattr(styles, "frontmost_bundle_id", lambda: reads.append(1) or MAIL)
    code = cli.main(["run", "--no-history", "--config", str(cfgfile),
                     "--set", f"history.path={tmp_path / 'h.jsonl'}"])
    return code, reads


def test_run_warms_the_front_app_lookup_when_a_table_is_set(monkeypatch, tmp_path):
    code, reads = run_with(monkeypatch, tmp_path, '[refine.apps]\n"com.apple.mail" = "formal"\n')
    assert code == 0 and reads == [1]


def test_run_does_not_touch_the_front_app_without_a_table(monkeypatch, tmp_path):
    code, reads = run_with(monkeypatch, tmp_path, '[refine]\nmode = "clean"\n')
    assert code == 0 and reads == []


def test_styles_wait_sleeps_before_reading(tmp_path, monkeypatch, capsys):
    order = []
    monkeypatch.setattr(cli.time, "sleep", lambda s: order.append(("sleep", s)))
    monkeypatch.setattr(cli, "StyleResolver", lambda t, d: StyleResolver(
        t, d, provider=lambda: order.append("read") or MAIL))
    cfg = write(tmp_path, '[refine.apps]\n"com.apple.mail" = "formal"\n')
    assert cli.main(["styles", "--wait", "3", "--config", str(cfg)]) == 0
    assert order == [("sleep", 3.0), "read"]
    assert "switch to the app" in capsys.readouterr().out


def test_styles_says_when_the_framework_is_missing(tmp_path, monkeypatch, capsys):
    def missing():
        raise styles.FrontAppUnavailable("x")

    monkeypatch.setattr(cli, "StyleResolver", lambda t, d: StyleResolver(t, d, provider=missing))
    assert cli.main(["styles", "--config", str(tmp_path / "none.toml")]) == 0
    assert "front app unreadable (framework missing)" in capsys.readouterr().out
