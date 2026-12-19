import dataclasses
import json

import pytest
from fakes import FakeRefiner, FakeTranscriber, build, with_ollama_refiner

from sayso import cli, styles
from sayso.config import Config, load_config
from sayso.stt.remote import RemoteTranscriber
from sayso.styles import StyleResolver, resolve_mode, validate_app_styles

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
    assert r.describe() == (None, "hindi")


def test_the_real_provider_gives_none_when_appkit_cannot_be_used(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_appkit(name, *a, **k):
        if name == "AppKit":
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_appkit)
    assert styles.frontmost_bundle_id() is None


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
