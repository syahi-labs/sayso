import io
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import wave

import numpy as np
import pytest

from fakes import FakeTrust, build, with_own_server
from helpers import wait_until
from test_recorder import FakeStream

from sayso import access, cli, config, doctor, hotkey, recorder
from sayso.cli import force_exit_after as real_force_exit_after  # bound before conftest
from sayso.recorder import MIC_STUCK_HINT, RELEASE_JOIN_SECONDS
from sayso.refine.base import RefineResult
from sayso.sounds import NullSounds
from sayso.stt.base import Transcript
from sayso.stt.remote import BUSY_RETRY_MAX_S


def write_wav(path, seconds=1.0, sr=16000):
    x = (0.2 * np.sin(2 * np.pi * 440 * np.arange(int(sr * seconds)) / sr)).astype(np.float32)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


class FakeT:
    name = "fake"
    last_reason = ""

    def transcribe(self, audio, sr, language):
        return Transcript("um नमस्ते world", "hi", len(audio) / sr, "fake")

    def warmup(self):
        return 0.3


class FakeR:
    name = "fake"
    last_warmup_error = ""

    def __init__(self, warmup_error=""):
        self.last_warmup_error = warmup_error

    def refine(self, text, mode):
        return RefineResult("नमस्ते world.", False, "", "fake")

    def warmup(self):
        return 0.5


def test_once_prints_refined_text_and_writes_history(tmp_path, monkeypatch, capsys):
    wav = tmp_path / "a.wav"
    write_wav(wav)
    hist = tmp_path / "h.jsonl"
    monkeypatch.setattr(cli, "make_transcriber", lambda cfg: FakeT())
    monkeypatch.setattr(cli, "make_refiner", lambda cfg: FakeR())
    code = cli.main(["once", "--file", str(wav), "--print", "--config", str(tmp_path / "none.toml"),
                     "--set", f"history.path={hist}"])
    assert code == 0
    assert capsys.readouterr().out.strip() == "नमस्ते world."
    rec = json.loads(hist.read_text(encoding="utf-8").splitlines()[0])
    assert rec["status"] == "ok" and rec["refined"] == "नमस्ते world."


IN_SETTINGS = "System Settings > Privacy & Security > System & App Protection Override: "
REFUSED = pytest.mark.parametrize("state, code, tag, fix", [
    (access.LIMITED, "copied_limited", "copied:limited",
     IN_SETTINGS + "remove your terminal app, add it again, choose Override System Protections, not "
                   "Choose Apps, then restart it."),
    (access.MISSING, "copied_not_allowed", "copied:not-allowed",
     IN_SETTINGS + "add your terminal app (Terminal or iTerm), choose Override System Protections, "
                   "not Choose Apps, then restart it.")])


def once_on_a_mac(monkeypatch, tmp_path, state, *settings):
    """`sayso once` where macOS answers `state` about the permission to paste. The session is built as
    for the app and `sayso run` (`build_session`), except the clipboard, the keys and the models."""
    from test_inject import FakeClipboard, FakePaster

    mac, clipboard = FakeTrust(state), FakeClipboard()
    paster = FakePaster(clipboard)
    monkeypatch.setitem(sys.modules, "ApplicationServices", mac)
    monkeypatch.setattr(cli, "make_clipboard", lambda: clipboard)
    monkeypatch.setattr(cli, "PynputPaster", lambda: paster)
    monkeypatch.setattr(cli, "make_transcriber", lambda cfg: FakeT())
    monkeypatch.setattr(cli, "make_refiner", lambda cfg: FakeR())
    write_wav(tmp_path / "a.wav")
    hist = tmp_path / "h.jsonl"
    command = ["once", "--file", str(tmp_path / "a.wav"), "--config", str(tmp_path / "none.toml")]
    for setting in (f"history.path={hist}", *(settings or ["inject.restore_clipboard=false"])):
        command += ["--set", setting]

    def once():
        """The exit code, and what the history then says about the paste."""
        exit_code = cli.main(command)
        rec = json.loads(hist.read_text(encoding="utf-8").splitlines()[-1])
        return exit_code, rec["status"], rec.get("code"), rec["injected"]

    return mac, paster, once


@REFUSED
def test_once_says_so_when_macos_does_not_let_it_paste(macos, tmp_path, monkeypatch, capsys, state,
                                                       code, tag, fix):
    macos(27, 3)
    mac, paster, once = once_on_a_mac(monkeypatch, tmp_path, state)
    assert once() == (1, "ok", code, False)
    assert capsys.readouterr().err.strip() == f"not pasted, the text is on the clipboard. {fix}"
    assert paster.clipboard.text == "नमस्ते world." and paster.pasted == []
    mac.state = access.FULL
    assert once() == (0, "ok", None, True) and capsys.readouterr().err == ""
    assert paster.pasted == ["नमस्ते world."]


@pytest.mark.parametrize("setting", ["inject.restore_clipboard=true", "inject.detect_text_field=false"])
@REFUSED
def test_macos_is_asked_whatever_the_settings_of_the_paste_are(macos, tmp_path, monkeypatch, capsys, state,
                                                               code, tag, fix, setting):
    macos(27, 3)
    _, paster, once = once_on_a_mac(monkeypatch, tmp_path, state, setting)
    assert once() == (1, "ok", code, False)
    assert paster.clipboard.text == "नमस्ते world." and paster.pasted == []


@pytest.mark.parametrize("version", [(26, 0), (27, 2)])
def test_before_27_3_a_missing_permission_stops_no_paste(macos, tmp_path, monkeypatch, capsys, version):
    """What `build_session` gives the paste to ask first, for the app and `sayso run` too, asks macOS
    nothing there: Sayso pastes as it always did."""
    macos(*version)
    mac, paster, once = once_on_a_mac(monkeypatch, tmp_path, access.MISSING)
    assert once() == (0, "ok", None, True) and capsys.readouterr().err == ""
    assert paster.pasted == ["नमस्ते world."] and mac.asked == []


@REFUSED
def test_run_says_so_too_and_what_to_do(macos, capsys, state, code, tag, fix):
    macos(27, 3)
    rec = {"status": "ok", "refined": "hello", "latency_ms": {"total": 900}, "code": code}
    cli.print_record(rec)
    said = capsys.readouterr()
    assert said.out == f"[ok 0.9s {tag}] hello\n"
    assert said.err == f"not pasted, the text is on the clipboard. {fix}\n"
    cli.print_record({**rec, "code": "copied_no_field"})   # there is nothing to change then
    assert capsys.readouterr().err == ""


def test_once_never_writes_a_recording(tmp_path, monkeypatch, capsys):
    """It was handed a file; a second copy under a random name is clutter, not a receipt."""
    wav = tmp_path / "a.wav"
    write_wav(wav)
    hist = tmp_path / "h.jsonl"
    monkeypatch.setattr(cli, "make_transcriber", lambda cfg: FakeT())
    monkeypatch.setattr(cli, "make_refiner", lambda cfg: FakeR())
    assert cli.main(["once", "--file", str(wav), "--print", "--config", str(tmp_path / "none.toml"),
                     "--set", f"history.path={hist}", "--set", "history.keep_audio_days=3"]) == 0
    capsys.readouterr()
    assert not (tmp_path / "recordings").exists()
    assert "audio_path" not in json.loads(hist.read_text(encoding="utf-8").splitlines()[0])


def test_run_purges_expired_recordings_before_it_listens(monkeypatch, tmp_path):
    session = StubSession()
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: session)
    purged_before_loop = []
    monkeypatch.setattr(cli, "run_hotkey_loop",
                        lambda chord, mode, s: purged_before_loop.append(s.history.purges))
    assert cli.main(["run", "--config", str(tmp_path / "none.toml")]) == 0
    assert purged_before_loop == [1]


def test_build_session_hands_the_retention_window_to_history(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "make_transcriber", lambda cfg: FakeT())
    monkeypatch.setattr(cli, "make_refiner", lambda cfg: FakeR())
    monkeypatch.setattr(cli, "Recorder", StubRecorder)
    cfg = cli.load_config(tmp_path / "none.toml", overrides={"history.keep_audio_days": 7})
    assert cli.build_session(cfg, injector=cli.PrintInjector(),
                             sounds=NullSounds()).history.keep_audio_days == 7


def test_sayso_run_keeps_no_last_paste_for_use_original(tmp_path, monkeypatch):
    """Only the menu bar app has a way to ask for the original, so only its engine adds a
    UseOriginal; the session `sayso run` builds keeps none of it."""
    monkeypatch.setattr(cli, "make_transcriber", lambda cfg: FakeT())
    monkeypatch.setattr(cli, "make_refiner", lambda cfg: FakeR())
    monkeypatch.setattr(cli, "Recorder", StubRecorder)
    cfg = cli.load_config(tmp_path / "none.toml")
    assert cli.build_session(cfg, injector=cli.PrintInjector(),
                             sounds=NullSounds()).originals is None


def test_read_wav_resamples_to_16k(tmp_path):
    wav = tmp_path / "b.wav"
    write_wav(wav, seconds=0.5, sr=44100)
    audio, sr = cli.read_wav(wav)
    assert sr == 16000 and abs(len(audio) - 8000) <= 2


def test_set_overrides_parse_types():
    assert cli.parse_overrides(["audio.max_seconds=30", "refine.backend=none", "inject.restore_clipboard=false"]) == {
        "audio.max_seconds": 30, "refine.backend": "none", "inject.restore_clipboard": False}


def test_run_refuses_when_low_ram(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 0.8)
    code = cli.main(["run", "--config", str(tmp_path / "none.toml")])
    assert code == 2
    assert "1.0 GB" in capsys.readouterr().err


def test_run_warms_up_prints_ready_and_honours_no_history(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "make_transcriber", lambda cfg: FakeT())
    monkeypatch.setattr(cli, "make_refiner", lambda cfg: FakeR())
    loops = []
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: loops.append((chord, mode, session)))
    real_build = cli.build_session
    built = {}

    def quiet_build(cfg, injector=None, sounds=None, on_record=None):
        built["cfg"] = cfg
        return real_build(cfg, injector=cli.PrintInjector(), sounds=NullSounds(), on_record=on_record)

    monkeypatch.setattr(cli, "Recorder", StubRecorder)  # a real one would open the real mic
    monkeypatch.setattr(cli, "build_session", quiet_build)
    hist = tmp_path / "h.jsonl"
    code = cli.main(["run", "--no-history", "--config", str(tmp_path / "none.toml"),
                     "--set", f"history.path={hist}"])
    assert code == 0
    assert built["cfg"].history.enabled is False
    out = capsys.readouterr().out
    assert "warm-up: stt 0.3s, refine 0.5s" in out
    assert "ready" in out and "history=off" in out
    chord, mode, session = loops[0]
    assert chord == "<fn>|<alt_r>" and mode == "auto"
    session.process_audio(np.zeros(16000, dtype=np.float32))  # the run session prints one line per record
    printed = capsys.readouterr().out
    assert "[ok 0." in printed and "नमस्ते world." in printed
    assert not hist.exists()


class StubRecorder:
    """Stands in for the PortAudio-backed Recorder. No test may open a real input stream."""

    def __init__(self, *args, **kwargs):
        self.prepared = self.started = self.closed = 0
        self.on_limit = None

    def prepare(self):
        self.prepared += 1

    def close(self):
        self.closed += 1

    def start(self, abort_if=None):
        self.started += 1

    def wait_ready(self, timeout):
        return True

    def stop(self):
        return np.zeros((0,), dtype=np.float32)


class StubHistory:
    """`run` purges expired recordings at start-up before it listens for anything."""

    def __init__(self):
        self.purges = 0


    def prune(self):
        self.purges += 1
        return (0, 0)


class StubSession:
    """Enough of a Session for cmd_run: it warms up, opens the mic, and goes to the hotkey loop."""

    def __init__(self, transcriber=None, refiner=None, recorder=None):
        self.transcriber = transcriber or FakeT()
        self.refiner = refiner or FakeR()
        self.recorder = recorder or StubRecorder()
        self.history = StubHistory()
        self.closed = 0

    def close(self):
        self.closed += 1


def test_run_opens_no_microphone_at_startup_and_hands_it_back_on_the_way_out(monkeypatch, tmp_path):
    """The microphone opens on each press now. Start-up only loads the audio library."""
    session = StubSession()
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: session)
    seen = []
    monkeypatch.setattr(cli, "run_hotkey_loop",
                        lambda chord, mode, s: seen.append((s.recorder.prepared, s.recorder.started)))
    assert cli.main(["run", "--config", str(tmp_path / "none.toml")]) == 0
    assert seen == [(1, 0)]   # prepared before listening, and nothing recording
    assert session.closed == 1


def test_run_exits_2_when_the_hotkey_never_arms(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())

    def never_arms(chord, mode, session):
        raise cli.HotkeyPermissionError(hotkey.permission_hint())

    monkeypatch.setattr(cli, "run_hotkey_loop", never_arms)
    code = cli.main(["run", "--config", str(tmp_path / "none.toml")])
    assert code == 2
    err = capsys.readouterr().err
    assert "Accessibility" in err and "Input Monitoring" in err and "Secure Keyboard Entry" in err


@pytest.mark.parametrize("override, expected", [
    ("hotkey.mode=hodl", "hotkey.mode is 'hodl'"),
    ("refine.mode=clena", "refine.mode is 'clena'"),
    ("refine.backend=polished", "refine.backend is 'polished'"),
    ("stt.language=hindi", "stt.language is 'hindi'"),
    ("stt.chunk_language=autox", "stt.chunk_language is 'autox'"),
])
def test_run_rejects_a_bad_enum_value_before_building_anything(monkeypatch, tmp_path, capsys,
                                                               override, expected):
    """refine.mode and stt.language used to cost a full model warm-up and then fail once per
    dictation, or transcribe under a language whisper does not know."""
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)

    def must_not_build(*a, **kw):
        raise AssertionError("a config typo must not cost a model warm-up")

    monkeypatch.setattr(cli, "build_session", must_not_build)
    code = cli.main(["run", "--config", str(tmp_path / "none.toml"), "--set", override])
    assert code == 2
    err = capsys.readouterr().err
    assert expected in err and "expected one of" in err


OLD_FILE = '[refine]\nbackend = "ollama"\n'


@pytest.fixture
def old_file(monkeypatch, tmp_path):
    """A settings file that asks for Ollama, and everything a command starts replaced."""
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    monkeypatch.setattr("sayso.doctor.run_checks", lambda cfg: [])
    monkeypatch.setattr("sayso.doctor.sound_library", lambda: doctor.Check("sound_library", True, ""))
    path = tmp_path / "config.toml"

    def write(more=""):
        path.write_text(OLD_FILE + more + f'[history]\npath = "{tmp_path / "history.jsonl"}"\n',
                        encoding="utf-8")
        return path

    return write


@pytest.mark.parametrize("command", ["run", "doctor"])
def test_an_old_file_that_asks_for_ollama_runs_with_one_line(old_file, capsys, command):
    path = old_file()
    before = path.read_text(encoding="utf-8")
    assert cli.main([command, "--config", str(path)]) == 0
    err = capsys.readouterr().err
    assert len(err.splitlines()) == 1 and err.startswith("clean-up: Ollama was removed")
    assert '"basic"' in err and '"smart"' in err and '"openai"' in err
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("command", ["run", "doctor"])
def test_clean_up_off_in_an_old_file_stays_off_with_no_line(old_file, capsys, command):
    assert cli.main([command, "--config", str(old_file('strength = "off"\n'))]) == 0
    assert "Ollama" not in capsys.readouterr().err


@pytest.mark.parametrize("command", [["last"], ["stats"], ["wipe", "--yes"], ["vocab"], ["styles"]])
def test_the_other_commands_say_nothing_about_an_old_file(old_file, capsys, command):
    assert cli.main([*command, "--config", str(old_file())]) in (0, 1)   # 1: nothing saved yet
    out = capsys.readouterr()
    assert "ollama" not in (out.out + out.err).lower() and "config error" not in out.err


@pytest.mark.parametrize("settings,pasted", [
    ([], "the Light clean-up"),   # the default
    (["--set", "refine.fallback=basic"], "the Light clean-up"),
    (["--set", "refine.fallback=raw"], "raw text"),
])
def test_run_warns_once_when_the_refiner_never_reached_its_server(settings, pasted, monkeypatch,
                                                                  tmp_path, capsys):
    """And it says what is pasted until then, which `refine.fallback` decides."""
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session",
                        lambda cfg, **kw: StubSession(refiner=FakeR(warmup_error="ConnectionError")))
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    code = cli.main(["run", "--config", str(tmp_path / "none.toml"), *settings])
    assert code == 0
    assert capsys.readouterr().err.strip() == (
        f"refiner unreachable (ConnectionError); pasting {pasted} until the refiner server is up")


@pytest.mark.parametrize("why,until", [
    ("redirects to another address", "refine.base_url has that address"),
    ("the certificate of the server could not be verified", "it can be"),
])
def test_run_does_not_wait_for_a_server_that_is_running_already(why, until, monkeypatch, tmp_path,
                                                                capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    refiner = FakeR(warmup_error=why)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession(refiner=refiner))
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", "refine.backend=openai", "--set", "refine.model=m",
                     "--set", "refine.base_url=http://127.0.0.1:1234/v1"]) == 0
    assert capsys.readouterr().err.strip() == (
        f"refiner unreachable ({why}); pasting the Light clean-up until {until}")


def test_run_says_polished_when_its_model_is_not_there(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session",
                        lambda cfg, **kw: StubSession(refiner=FakeR(warmup_error="no_model")))
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", "refine.backend=smart"]) == 0
    said = capsys.readouterr()
    assert said.err.strip() == ("Polished clean-up unavailable (no_model); using the fallback until "
                                "it is")
    assert " refine=polished/clean. " in said.out


def test_run_warns_when_the_models_ate_the_ram_it_checked_for(monkeypatch, tmp_path, capsys):
    """The gate runs before anything is loaded, so it can pass and still leave the Mac swapping
    once whisper and a 7B refiner are resident. Warn, do not refuse: the session is already warm."""
    frees = iter([8.0, 0.6])
    monkeypatch.setattr(cli, "free_ram_gb", lambda: next(frees))
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    code = cli.main(["run", "--config", str(tmp_path / "none.toml")])
    assert code == 0  # a warning, not a refusal
    err = capsys.readouterr().err
    assert "0.6 GB free after warm-up" in err and "1.0 GB floor" in err
    assert "closing apps" in err and "refine.backend=none" in err


def test_run_says_nothing_when_the_refiner_is_healthy(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml")]) == 0
    assert capsys.readouterr().err == ""


def test_run_exits_130_when_ctrl_c_interrupts_the_first_run_download(monkeypatch, tmp_path, capsys):
    class Interrupted(FakeT):
        def warmup(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession(transcriber=Interrupted()))
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: pytest.fail("must not listen"))
    code = cli.main(["run", "--config", str(tmp_path / "none.toml")])
    assert code == 130
    assert capsys.readouterr().err.strip() == "interrupted"


def test_a_broken_config_file_is_one_line_not_a_traceback(tmp_path, capsys):
    bad = tmp_path / "config.toml"
    bad.write_text("[refine]\nmode = clean\n", encoding="utf-8")  # unquoted string
    code = cli.main(["run", "--config", str(bad)])
    assert code == 2
    assert capsys.readouterr().err.startswith("config error: ")


@pytest.mark.parametrize("text", ["[hotkey]\nmode = " + "[" * 5000 + "\n",
                                  "[stt]\nlanguage" + ".a" * 5000 + " = 1\n",
                                  "[stt]\nlanguage" + ".a" * 50 + " = 1\n",
                                  "[stt]\nlanguage = " + "[" * 50 + "]" * 50 + "\n"],
                         ids=["brackets", "dots", "fifty dots", "fifty brackets"])
@pytest.mark.parametrize("command", ["run", "stats", "init"])
def test_brackets_or_dots_without_end_are_one_line_not_a_traceback(tmp_path, capsys, command, text):
    bad = tmp_path / "config.toml"
    bad.write_text(text, encoding="utf-8")
    assert cli.main([command, "--config", str(bad)]) == 2
    assert capsys.readouterr().err == "config error: too many brackets or dots inside each other\n"


def test_the_depth_is_counted_in_every_part_of_the_file(tmp_path, capsys):
    deep = tmp_path / "config.toml"
    deep.write_text("[history]\nenabled = false\n[stt]\nlanguage" + ".a" * 50 + " = 1\n",
                    encoding="utf-8")
    assert cli.main(["stats", "--config", str(deep)]) == 2
    assert capsys.readouterr().err == "config error: too many brackets or dots inside each other\n"


@pytest.mark.parametrize("command", ["run", "stats", "init"])
@pytest.mark.parametrize("what", ["a link that leads nowhere", "another encoding"])
def test_a_config_file_that_is_there_but_cannot_be_used_says_what_to_do(
        tmp_path, capsys, command, what):
    path = tmp_path / "config.toml"
    if what == "another encoding":
        path.write_text("[history]\nenabled = false\n", encoding="utf-16")
        said = f"{path} is not saved as plain text in UTF-8"
    else:
        path.symlink_to(tmp_path / "disk" / "sayso.toml")
        said = (f"{path} is behind a link that leads nowhere. Put the file back or connect its disk. "
                f"To start over, delete the link, then run sayso init --config {path}")
    assert cli.main([command, "--config", str(path)]) == 2
    assert capsys.readouterr().err == f"config error: {said}\n"


@pytest.mark.parametrize("name, typed", [(None, "sayso init"),
                                         ("my files", "sayso init --config '{path}'")])
def test_starting_over_after_a_lost_link_keeps_the_usual_limits(
        tmp_path, monkeypatch, capsys, name, typed):
    """Without a settings file Sayso keeps the text of every dictation for good. So the line does
    not only say to delete the link: `sayso init` writes how long to keep what."""
    path = tmp_path / (name or "usual") / "config.toml"
    path.parent.mkdir()
    path.symlink_to(tmp_path / "disk" / "sayso.toml")
    if name is None:
        monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", path)
    named = [] if name is None else ["--config", str(path)]
    assert cli.main(["stats", *named]) == 2
    line = capsys.readouterr().err.strip()
    command = line.partition("delete the link, then run ")[2]
    assert command == typed.format(path=path)
    path.unlink()
    assert cli.main(shlex.split(command)[1:]) == 0
    assert config.load_config(path).history.history_days == 90


def test_a_file_in_place_of_the_settings_folder_is_not_a_mac_without_settings(tmp_path, capsys):
    """`ln -s dotfiles/sayso.toml ~/.config/sayso`, one word too short."""
    (tmp_path / "sayso").write_text("[history]\nenabled = false\n", encoding="utf-8")
    path = tmp_path / "sayso" / "config.toml"
    assert cli.main(["stats", "--config", str(path)]) == 2
    assert capsys.readouterr().err == (f"config error: {path} cannot be opened (Not a directory). "
                                       "Check that it is a file and that you may read it\n")


@pytest.mark.parametrize("command", ["run", "stats", "init"])
@pytest.mark.parametrize("what", ["no right to read it", "a folder in its place", "a locked folder"])
def test_a_config_file_that_cannot_be_opened_is_one_line_not_a_traceback(
        tmp_path, capsys, command, what):
    folder = tmp_path / "settings"
    path = folder / "config.toml"
    if what == "a folder in its place":
        path.mkdir(parents=True)
    else:
        folder.mkdir()
        path.write_text("[stt]\n", encoding="utf-8")
        (path if what == "no right to read it" else folder).chmod(0)
    try:
        assert cli.main([command, "--config", str(path)]) == 2
    finally:
        folder.chmod(0o700)
    said = capsys.readouterr().err
    why = "Is a directory" if what == "a folder in its place" else "Permission denied"
    assert said.startswith(f"config error: {path} cannot be opened ({why}). ") and said.count("\n") == 1
    assert "Check that it is a file and that you may read it" in said


def test_an_unknown_config_key_is_one_line_not_a_traceback(tmp_path, capsys):
    code = cli.main(["run", "--config", str(tmp_path / "none.toml"), "--set", "stt.langauge=hi"])
    assert code == 2
    assert "config error: unknown config key: stt.langauge" in capsys.readouterr().err


def test_run_exits_2_when_warmup_fails(monkeypatch, tmp_path, capsys):
    class BoomT(FakeT):
        def warmup(self):
            raise RuntimeError("model 'small' not found in cache")

    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "make_transcriber", lambda cfg: BoomT())
    monkeypatch.setattr(cli, "make_refiner", lambda cfg: FakeR())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: pytest.fail("must not listen"))
    code = cli.main(["run", "--config", str(tmp_path / "none.toml")])
    assert code == 2
    assert "startup failed: RuntimeError: model 'small' not found in cache" in capsys.readouterr().err


def test_run_exits_2_when_the_session_cannot_be_built(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)

    def boom(cfg, **kw):
        raise OSError("no space left on device")

    monkeypatch.setattr(cli, "build_session", boom)
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: pytest.fail("must not listen"))
    code = cli.main(["run", "--config", str(tmp_path / "none.toml")])
    assert code == 2
    assert "startup failed: OSError: no space left on device" in capsys.readouterr().err


class RecordingSession(StubSession):
    """A session that is mid-recording when the hotkey loop ends."""

    def __init__(self, state="RECORDING"):
        super().__init__()
        self.state = state
        self.cancelled = 0

    def cancel(self):
        self.cancelled += 1
        self.state = "IDLE"


@pytest.mark.parametrize("ending", ["ctrl_c", "permission", "clean", "crash"])
def test_run_hands_the_microphone_back_however_the_hotkey_loop_ends(monkeypatch, tmp_path, ending):
    """A stream left open makes sounddevice's atexit handler block inside Pa_Terminate, and the
    user is left with a process that ignores Ctrl+C."""
    session = RecordingSession()
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: session)

    def loop(chord, mode, s):
        if ending == "ctrl_c":
            raise KeyboardInterrupt
        if ending == "permission":
            raise cli.HotkeyPermissionError(hotkey.permission_hint())
        if ending == "crash":
            raise RuntimeError("the listener fell over")

    monkeypatch.setattr(cli, "run_hotkey_loop", loop)
    argv = ["run", "--config", str(tmp_path / "none.toml")]
    if ending == "crash":
        with pytest.raises(RuntimeError, match="fell over"):
            cli.main(argv)
    else:
        assert cli.main(argv) == (2 if ending == "permission" else 0)
    assert session.cancelled == 1
    assert session.state == "IDLE"
    assert session.closed == 1   # the stream outlives the recording now, so shutdown closes it


class Terminal:
    """`sayso run` with the steps of a test in the place of its hotkey loop. `stuck` is what
    sayso.recorder says about the microphone."""

    def __init__(self, monkeypatch, tmp_path, capsys):
        self.session, self.stuck, self.looks = RecordingSession("IDLE"), False, 0
        self._patch, self._config, self._said = monkeypatch, tmp_path / "none.toml", capsys
        monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
        monkeypatch.setattr(cli, "build_session", self._build)
        monkeypatch.setattr(cli, "microphone_stuck", self._look)
        monkeypatch.setattr(cli, "STUCK_LOOK_S", 0.005)

    def _build(self, cfg, on_record=None, **kw):
        self.record = on_record   # gets the result of each dictation
        return self.session

    def _look(self):
        self.looks += 1
        return self.stuck

    def says(self):
        """What came on stderr since the last call, once the run has looked again."""
        seen = self.looks
        assert wait_until(lambda: self.looks >= seen + 2)
        return self._said.readouterr().err

    def run(self, steps):
        self._patch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: steps())
        return cli.main(["run", "--config", str(self._config)])


@pytest.fixture
def terminal(monkeypatch, tmp_path, capsys):
    return Terminal(monkeypatch, tmp_path, capsys)


SAFE = " Your last dictation is safe."
IN_THE_WORKS = " Your last dictation is still being transcribed."
OK_RECORD = {"status": "ok", "refined": "Kal milte hain.", "injected": True,
             "latency_ms": {"total": 900}}


def cannot_hear_you(last=""):
    return (f"macOS did not let go of the microphone, so Sayso can't hear you.{last} "
            + ("Wait for it, then press Ctrl+C and start Sayso again.\n" if last == IN_THE_WORKS
               else "Press Ctrl+C, then start Sayso again.\n"))


def test_run_says_once_and_without_a_press_that_macos_keeps_the_microphone(terminal):
    """A terminal has no button: the line says what helps. And it is over when macOS lets go of the
    microphone after all."""
    def steps():
        assert "microphone" not in terminal.says()   # what a start prints
        terminal.record(OK_RECORD)
        assert terminal.says() == ""
        terminal.stuck = True
        assert terminal.says() == cannot_hear_you(SAFE)
        assert terminal.says() == ""   # once
        terminal.stuck = False
        assert terminal.says() == ("macOS let go of the microphone after all. Sayso can hear you "
                                   "again.\n")
        assert terminal.says() == ""
        terminal.stuck = True
        assert terminal.says() == cannot_hear_you(SAFE)
    assert terminal.run(steps) == 0


@pytest.mark.parametrize("records, state, last", [
    ([], "IDLE", ""),
    ([OK_RECORD], "IDLE", SAFE),
    ([{**OK_RECORD, "code": "copied_no_field"}], "IDLE", SAFE),
    ([{**OK_RECORD, "code": "copied_limited", "injected": False}], "IDLE", SAFE),
    ([{**OK_RECORD, "code": "copied_not_allowed", "injected": False}], "IDLE", SAFE),
    ([OK_RECORD, {**OK_RECORD, "refined": "", "injected": False}], "IDLE", ""),  # filler words only
    ([OK_RECORD, {"status": "error", "error": "it failed"}], "IDLE", ""),
    ([OK_RECORD, {"status": "cancelled", "audio_s": 1.2}], "IDLE", ""),
    ([OK_RECORD, {"status": "empty"}], "IDLE", ""),
    ([{"status": "empty"}, OK_RECORD], "IDLE", SAFE),
    # Presses that recorded nothing are no dictation.
    ([OK_RECORD, {"status": "busy", "code": "busy"}], "IDLE", SAFE),
    ([OK_RECORD, {"status": "error", "code": "mic_stuck", "error": "-"}], "IDLE", SAFE),
    ([OK_RECORD, {"status": "cancelled", "audio_s": 0.0}], "IDLE", SAFE),   # Esc before any sound
    # The one that is being transcribed can still fail, and Ctrl+C would cost its paste.
    ([OK_RECORD], "PROCESSING", IN_THE_WORKS),
    ([{"status": "error", "error": "it failed"}], "PROCESSING", IN_THE_WORKS),
])
def test_run_says_of_the_last_dictation_what_is_true(terminal, records, state, last):
    def steps():
        for record in records:
            terminal.record(record)
        terminal.says()   # what a start prints, and what a paste that macOS refused says itself
        terminal.session.state, terminal.stuck = state, True
        assert terminal.says() == cannot_hear_you(last)
        terminal.session.state = "IDLE"
    assert terminal.run(steps) == 0


def test_a_press_that_opens_after_all_takes_the_line_back(monkeypatch, capsys):
    """A headset can be slow to end, and no other microphone opens before that end is through."""
    monkeypatch.setattr(recorder, "STUCK_AFTER_S", 0.1)
    monkeypatch.setattr(cli, "STUCK_LOOK_S", 0.005)
    through, streams, said = threading.Event(), [], []

    class Stream(FakeStream):
        def stop(self):
            through.wait(10)
            super().stop()

    def factory(sample_rate, callback):
        assert not streams or through.wait(10)
        streams.append(Stream(callback, autofeed=160))
        return streams[-1]

    def says(what):
        said.append(capsys.readouterr().err)
        return what in "".join(said)

    watch = cli.MicrophoneWatch()
    session, parts = build(on_record=watch.on_record, recorder=recorder.Recorder(
        16000, 10, stream_factory=factory, open_timeout=5.0))
    watch.start(session)
    session.start_recording()
    streams[0].feed(16000)
    session.stop_recording()
    assert wait_until(lambda: says("macOS did not let go of the microphone"))
    threading.Thread(target=session.start_recording, daemon=True).start()
    assert wait_until(lambda: session.state == "RECORDING")
    through.set()
    assert wait_until(lambda: says("Sayso can hear you again."))
    streams[1].feed(16000)
    session.stop_recording()
    time.sleep(0.1)
    watch.stop()
    said.append(capsys.readouterr().err)
    assert [r["status"] for r in parts["history"].records] == ["ok", "ok"]
    assert "".join(said).count("\n") == 2                  # nothing after that


def test_run_looks_no_more_after_its_end(terminal, capsys):
    assert terminal.run(terminal.says) == 0
    terminal.stuck = True
    assert wait_until(lambda: not [t for t in threading.enumerate() if "microphone" in t.name])
    assert "microphone" not in capsys.readouterr().err


def test_a_run_that_ends_during_a_look_says_nothing_more(monkeypatch, capsys):
    watch = cli.MicrophoneWatch()

    def look():
        watch.stop()
        return True

    monkeypatch.setattr(cli, "microphone_stuck", look)
    monkeypatch.setattr(cli, "STUCK_LOOK_S", 0)
    watch._watch(session=None)
    assert capsys.readouterr().err == ""


def test_a_press_that_was_refused_says_what_helps_in_the_terminal(capsys):
    cli.print_record({"status": "error", "code": "mic_stuck", "error": MIC_STUCK_HINT})
    assert capsys.readouterr().out == "[error] " + cannot_hear_you()


def test_shutdown_leaves_an_idle_session_alone_but_still_closes_the_stream():
    session = RecordingSession(state="IDLE")
    cli.shutdown(session)
    assert session.cancelled == 0
    assert session.closed == 1
    cli.shutdown(StubSession())  # a session without cancel or state must not raise either


def test_shutdown_survives_a_close_that_raises():
    class Wedged(RecordingSession):
        def close(self):
            raise RuntimeError("PortAudio: Pa_StopStream blocked")

    cli.shutdown(Wedged())  # the force-exit fallback is the guarantee, not this


def test_shutdown_closes_the_stream_even_when_the_cancel_failed():
    class Wedged(RecordingSession):
        def cancel(self):
            raise RuntimeError("PortAudio: stream is not stoppable")

    session = Wedged()
    cli.shutdown(session)
    assert session.closed == 1


def test_shutdown_survives_a_cancel_that_raises():
    class Wedged(RecordingSession):
        def cancel(self):
            raise RuntimeError("PortAudio: stream is not stoppable")

    cli.shutdown(Wedged())  # the force-exit fallback is the guarantee, not this


def test_the_force_exit_is_armed_before_the_shutdown_that_can_block(monkeypatch, tmp_path):
    """shutdown -> cancel -> Recorder.stop -> Pa_StopStream is the call that can block, and it
    runs on the main thread where Ctrl+C is no longer delivered. Armed after it, the fallback
    could never rescue the case it was written for."""
    order = []
    armed = threading.Event()

    class Blocking(RecordingSession):
        def cancel(self):
            order.append("shutdown-start")
            armed.wait(0.5)   # stands in for a blocking Pa_StopStream
            super().cancel()
            order.append("shutdown-done")

    session = Blocking()
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: session)

    def interrupted(chord, mode, s):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_hotkey_loop", interrupted)

    def arm(seconds, code, **kw):
        order.append("armed")
        armed.set()   # releases the blocked shutdown, so a wrong order fails fast instead of hanging
        return None

    monkeypatch.setattr(cli, "force_exit_after", arm)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml")]) == 0
    assert order == ["armed", "shutdown-start", "shutdown-done"]
    assert session.cancelled == 1


def test_an_exception_on_the_way_out_does_not_arm_a_zero_exit(monkeypatch, tmp_path):
    """The traceback is still on its way up; force-exiting 0 for it would hide the failure."""
    armed = []
    monkeypatch.setattr(cli, "force_exit_after", lambda seconds, code, **kw: armed.append(code))
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: RecordingSession())

    def boom(chord, mode, s):
        raise RuntimeError("the listener fell over")

    monkeypatch.setattr(cli, "run_hotkey_loop", boom)
    with pytest.raises(RuntimeError, match="fell over"):
        cli.main(["run", "--config", str(tmp_path / "none.toml")])
    assert armed == [1]


def test_force_exit_after_hard_exits_with_the_return_code(monkeypatch):
    """os._exit skips atexit, which is where the blocked Pa_Terminate lives."""
    exits, flushed = [], []
    monkeypatch.setattr(cli.os, "_exit", exits.append)

    class Recording:
        def flush(self):
            flushed.append(1)

    monkeypatch.setattr(cli.sys, "stdout", Recording())
    monkeypatch.setattr(cli.sys, "stderr", Recording())
    real_force_exit_after(0.01, 7).join(5)
    assert exits == [7]
    assert len(flushed) == 2  # stdout and stderr both flushed before the hard exit


def test_a_stream_that_is_closed_already_does_not_stop_the_exit(monkeypatch):
    exits, closed = [], open(os.devnull, "w")
    closed.close()
    monkeypatch.setattr(cli.os, "_exit", exits.append)
    monkeypatch.setattr(cli.sys, "stdout", closed)
    cli.exit_now(3)
    assert exits == [3]


# ---- force_exit_after's still_working grace (the history-gap fix) ------------------
# A dictation the server had already finished and logged never reached the Mac's
# history.jsonl at all: force_exit_after fired at a flat 3 s with no idea a worker thread was
# still writing the record for a long clip. still_working gives that worker a bounded grace
# period instead. sleep/now are injected here so the grace period (up to 30 s in production)
# costs the test nothing real: `sleep` advances a fake clock instead of blocking.


def test_still_working_none_behaves_exactly_as_before(monkeypatch):
    """The default (no still_working) case: one flat sleep, then exit. Pins the pre-fix
    behaviour for the ordinary wedged-mic-stream path, which never goes PROCESSING."""
    exits = []
    monkeypatch.setattr(cli.os, "_exit", exits.append)
    sleeps = []
    real_force_exit_after(1.0, 3, sleep=sleeps.append, now=lambda: 0.0).join(5)
    assert exits == [3]
    assert sleeps == [1.0]


def test_grace_extends_while_still_working_then_exits_once_it_clears(monkeypatch):
    exits = []
    monkeypatch.setattr(cli.os, "_exit", exits.append)
    clock = {"t": 0.0}
    polls = {"n": 0}

    def still_working():
        polls["n"] += 1
        return polls["n"] <= 3  # answers True for three polls, then False

    def advancing_sleep(seconds):
        clock["t"] += seconds

    real_force_exit_after(1.0, 5, still_working=still_working, max_grace_s=10.0,
                          sleep=advancing_sleep, now=lambda: clock["t"]).join(5)
    assert exits == [5]
    assert polls["n"] == 4  # kept polling until still_working finally answered False


def test_grace_gives_up_at_the_max_even_if_still_working_never_clears(monkeypatch):
    """A genuinely wedged pipeline, not just a slow round trip, must still die: the grace is
    bounded, or this exact safety valve stops meaning anything."""
    exits = []
    monkeypatch.setattr(cli.os, "_exit", exits.append)
    clock = {"t": 0.0}

    def advancing_sleep(seconds):
        clock["t"] += seconds

    real_force_exit_after(1.0, 9, still_working=lambda: True, max_grace_s=2.0,
                          sleep=advancing_sleep, now=lambda: clock["t"]).join(5)
    assert exits == [9]
    assert clock["t"] >= 3.0  # the base second plus at least the full grace window


def test_run_arms_force_exit_with_a_still_working_check_on_the_live_session_state(monkeypatch,
                                                                                  tmp_path):
    """cmd_run must pass a callable that reads session.state at call time, not a state
    snapshot taken when force_exit_after was armed: PROCESSING can still be running when
    Ctrl+C lands and can clear before the grace period elapses."""
    from sayso.session import IDLE, PROCESSING

    session = StubSession()
    session.state = PROCESSING
    captured = {}

    def arm(seconds, code, **kw):
        captured["still_working"] = kw.get("still_working")
        return None

    monkeypatch.setattr(cli, "force_exit_after", arm)
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: session)
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, s: None)
    cli.main(["run", "--config", str(tmp_path / "none.toml")])

    still_working = captured["still_working"]
    assert still_working() is True
    session.state = IDLE
    assert still_working() is False


def test_max_grace_s_covers_a_full_valid_remote_request_with_no_local_fallback():
    """The grace must be long enough that a dictation still within a normal request's own
    budget (the remote path's own worst-case timeout, plus the refiner's) is never cut off by
    a shorter, unrelated constant: FORCE_EXIT_MAX_GRACE_S (30s, kept only as a fallback for a
    caller with no config to derive from) is itself under the default remote_timeout_max_s
    (60s) alone, let alone plus the refiner's own timeout on top -- max_grace_s(cfg) replaces
    it with a value actually derived from the config for every real call site.
    remote_fallback=False isolates the remote-only budget from the local-decode allowance
    tested separately below."""
    cfg = cli.load_config(None, {"stt.backend": "remote", "stt.remote_url": "https://api.example.com", "stt.remote_fallback": False})
    grace = cli.max_grace_s(cfg)
    assert grace >= cfg.stt.remote_timeout_max_s + cfg.refine.timeout_s
    # Two requests (one retry after a busy or not-ready refusal) and the longest wait between.
    wait = max(cfg.stt.remote_ready_wait_s, cfg.stt.remote_gpu_restart_wait_s,
               BUSY_RETRY_MAX_S)
    assert wait == 45.0
    assert grace == 2 * cfg.stt.remote_timeout_max_s + wait + cfg.refine.timeout_s \
        + cli.GRACE_MARGIN_S


def test_max_grace_s_uses_the_larger_of_remote_timeout_s_and_remote_timeout_max_s():
    """Matches the floor RemoteTranscriber itself applies: remote_timeout_max_s alone would be
    wrong if a misconfigured max ever ended up below the flat base timeout."""
    cfg = cli.load_config(None, {"stt.backend": "remote", "stt.remote_url": "https://api.example.com", "stt.remote_fallback": False,
                                 "stt.remote_timeout_s": 6.0, "stt.remote_timeout_max_s": 3.0})
    grace = cli.max_grace_s(cfg)
    assert grace == 2 * 6.0 + 45.0 + cfg.refine.timeout_s + cli.GRACE_MARGIN_S


def test_max_grace_s_covers_a_local_whisper_backend_decode():
    """A whisper-backend (local-only) config has no remote timeout to speak of, but a local
    CPU decode can run far longer than real-time (a minute of audio can take minutes) and has no timeout of its own at all, so the grace must scale with how long a
    dictation is allowed to be, not with the (irrelevant here) remote defaults."""
    cfg = cli.load_config(None, {"stt.backend": "whisper", "audio.max_seconds": 30.0})
    grace = cli.max_grace_s(cfg)
    expected = 30.0 * cli.LOCAL_CPU_RTF + cfg.refine.timeout_s + cli.GRACE_MARGIN_S
    assert grace == expected
    assert grace > cfg.stt.remote_timeout_max_s  # well past the now-irrelevant remote default


def test_max_grace_s_covers_local_fallback_even_on_a_remote_backend():
    """remote_fallback (on by default) means a remote failure falls through to the same local
    CPU decode, and the two run one after another, not at the same time: the remote request has
    to actually time out first before the local decode ever starts. The worst case is therefore
    the SUM of both budgets, not whichever one happens to be bigger."""
    cfg = cli.load_config(None, {"stt.backend": "remote", "stt.remote_url": "https://api.example.com", "stt.remote_fallback": True,
                                 "audio.max_seconds": 200.0})
    grace = cli.max_grace_s(cfg)
    remote_budget = max(cfg.stt.remote_timeout_s, cfg.stt.remote_timeout_max_s)
    remote_total = 2 * remote_budget + max(cfg.stt.remote_ready_wait_s,
                                           cfg.stt.remote_gpu_restart_wait_s, BUSY_RETRY_MAX_S)
    expected = remote_total + 200.0 * cli.LOCAL_CPU_RTF + cfg.refine.timeout_s + cli.GRACE_MARGIN_S
    assert grace == expected


def test_run_prints_a_notice_and_waits_when_still_processing_at_shutdown(monkeypatch, tmp_path,
                                                                         capsys):
    session = StubSession()
    session.state = "PROCESSING"
    waited = []
    session.wait_idle = lambda timeout: waited.append(timeout) or True
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: session)
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, s: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml")]) == 0
    err = capsys.readouterr().err
    assert "finishing the dictation in flight" in err
    assert "Ctrl+C again to abandon" in err
    assert waited  # wait_idle was actually called


def test_run_prints_no_notice_when_nothing_is_processing_at_shutdown(monkeypatch, tmp_path,
                                                                     capsys):
    session = StubSession()  # default state: not PROCESSING
    waited = []
    session.wait_idle = lambda timeout: waited.append(timeout) or True
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: session)
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, s: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml")]) == 0
    assert "finishing the dictation in flight" not in capsys.readouterr().err
    assert waited  # still called (it returns instantly when nothing is in flight)


def run_with_ctrl_c(session, monkeypatch, tmp_path, loop=lambda chord, mode, s: None,
                    handler=signal.default_int_handler):
    """`sayso run` with Ctrl+C as a terminal gives it: (its exit code, what handles Ctrl+C after).
    Set here, because a test run in the background starts with Ctrl+C switched off. A Ctrl+C that
    gets out becomes an ordinary failure: pytest would take it for its own and end the whole run."""
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: session)
    monkeypatch.setattr(cli, "run_hotkey_loop", loop)
    before = signal.signal(signal.SIGINT, handler)
    try:
        code = cli.main(["run", "--config", str(tmp_path / "none.toml")])
        return code, signal.getsignal(signal.SIGINT)
    except KeyboardInterrupt:
        pytest.fail("Ctrl+C got out of the closing, with a traceback")
    finally:
        signal.signal(signal.SIGINT, before)


def test_a_quick_second_ctrl_c_ends_neither_the_closing_nor_the_dictation_in_flight(monkeypatch,
                                                                                    tmp_path, capsys):
    """Closing takes about a quarter of a second, long enough for a second Ctrl+C. Were it to end
    the wait, the process would end beside the closing stream, with an abort. And whoever presses
    twice in a row has not given the dictation up: it was lost, and nothing was in the history."""
    session = StubSession()
    session.state = "PROCESSING"
    seen, exits = [], []

    def close():
        seen.append("finishing the dictation in flight (Ctrl+C again to abandon)"
                    in capsys.readouterr().err)   # told before anything can hang
        signal.raise_signal(signal.SIGINT)
        seen.append("closed")

    def wait_idle(timeout):
        signal.raise_signal(signal.SIGINT)
        seen.append("in the history")

    session.close, session.wait_idle = close, wait_idle
    monkeypatch.setattr(cli.os, "_exit", exits.append)
    assert run_with_ctrl_c(session, monkeypatch, tmp_path) == (0, signal.default_int_handler)
    assert (seen, exits) == ([True, "closed", "in the history"], [])


@pytest.mark.parametrize("hangs", ["close", "wait_idle"])
def test_a_later_ctrl_c_ends_a_closing_that_hangs(monkeypatch, tmp_path, hangs):
    """Closing first lets a paste finish, and when the app that owns the clipboard does not answer,
    that can take minutes. A dictation in flight can take as long. Ctrl+C ends both, with the exit
    code that is due, here that of a missing permission."""
    session, exits, seen = StubSession(), [], []

    def hang(*timeout):
        time.sleep(0.06)
        signal.raise_signal(signal.SIGINT)
        seen.append(list(exits))

    def loop(chord, mode, s):
        raise cli.HotkeyPermissionError("Input Monitoring")

    setattr(session, hangs, hang)
    monkeypatch.setattr(cli, "SECOND_CTRL_C_S", 0.05)
    monkeypatch.setattr(cli.os, "_exit", exits.append)
    assert run_with_ctrl_c(session, monkeypatch, tmp_path, loop)[0] == 2
    assert seen == [[2]]


def test_a_closing_that_nobody_reads_goes_on(monkeypatch, tmp_path):
    """`sayso run 2>&1 | tee log`: one Ctrl+C ends tee as well, so the line about the dictation in
    flight can't be printed. It decided over the closing: the microphone was not handed back, and
    nobody waited for the dictation."""
    class NobodyReads(io.StringIO):
        def write(self, text):
            raise BrokenPipeError

    session, seen = StubSession(), []
    session.state = "PROCESSING"
    session.close = lambda: seen.append("closed")
    session.wait_idle = lambda timeout: seen.append("in the history")
    code, _ = run_with_ctrl_c(session, monkeypatch, tmp_path,
                              lambda chord, mode, s: monkeypatch.setattr(sys, "stderr", NobodyReads()))
    assert (code, seen) == (0, ["closed", "in the history"])


@pytest.mark.parametrize("first", ["in the loop", "as an error ends the loop"])
def test_only_the_first_ctrl_c_interrupts_from_the_loop_to_the_end(monkeypatch, tmp_path, first):
    """No person presses twice within a ten-thousandth of a second. A program that ends Sayso may, and
    the second one came before the closing had begun: the microphone was not handed back, and the
    dictation in flight was lost. The same when the first one met an error that ends the run."""
    session, seen, exits = StubSession(), [], []
    session.state = "PROCESSING"
    session.close = lambda: seen.append("closed")
    session.wait_idle = lambda timeout: seen.append("in the history")

    def press(*args, **kwargs):
        signal.raise_signal(signal.SIGINT)

    class Clock:   # the first to ask for the time is the closing
        def monotonic(self):
            monkeypatch.setattr(cli, "time", time)
            press()
            return time.monotonic()

    def loop(chord, mode, s):
        if first == "as an error ends the loop":
            monkeypatch.setattr(cli, "time", Clock())
            raise cli.HotkeyPermissionError("Input Monitoring")
        try:
            press()
            seen.append("the first one did not interrupt")
        finally:
            press()
            seen.append("the loop has ended")

    monkeypatch.setattr(cli, "max_grace_s", lambda cfg: press() or 1.0)
    monkeypatch.setattr(cli, "force_exit_after", press)
    monkeypatch.setattr(cli.os, "_exit", exits.append)
    code, after = run_with_ctrl_c(session, monkeypatch, tmp_path, loop)
    ended = ["the loop has ended"] if first == "in the loop" else []
    assert (seen, exits) == (ended + ["closed", "in the history"], [])
    assert (code, after) == (0 if ended else 2, signal.default_int_handler)


def test_a_run_in_the_background_of_a_script_stays_deaf_to_ctrl_c(monkeypatch, tmp_path):
    """A shell without job control switches it off for `sayso run &`, so that a Ctrl+C for the script
    does not reach it."""
    seen = []

    def loop(chord, mode, s):
        signal.raise_signal(signal.SIGINT)
        seen.append("still running")

    assert run_with_ctrl_c(StubSession(), monkeypatch, tmp_path, loop, signal.SIG_IGN) == (0, signal.SIG_IGN)
    assert seen == ["still running"]


def test_ctrl_c_counts_again_after_a_healthy_closing_and_before_the_forced_end():
    assert RELEASE_JOIN_SECONDS < cli.SECOND_CTRL_C_S < cli.FORCE_EXIT_SECONDS


def test_nobody_waits_longer_for_the_microphone_check_after_ctrl_c_than_for_the_closing():
    assert 0 < doctor.CTRL_C_WAIT_S <= cli.SECOND_CTRL_C_S


def test_run_derives_the_same_grace_for_force_exit_and_wait_idle_from_config(monkeypatch,
                                                                             tmp_path):
    captured = {}

    def arm(seconds, code, **kw):
        captured["force_exit_grace"] = kw.get("max_grace_s")
        return None

    class WaitIdleSession(StubSession):
        def wait_idle(self, timeout):
            captured["wait_idle_grace"] = timeout
            return True

    session = WaitIdleSession()
    monkeypatch.setattr(cli, "force_exit_after", arm)
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: session)
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, s: None)
    cfg = cli.load_config(tmp_path / "none.toml",
                          overrides={"stt.backend": "remote", "stt.remote_url": "https://api.example.com", "stt.remote_fallback": False,
                                    "stt.remote_timeout_max_s": 45.0, "refine.timeout_s": 8.0})
    monkeypatch.setattr(cli, "_cfg_from_args", lambda args: cfg)
    cli.main(["run", "--config", str(tmp_path / "none.toml")])

    expected = 2 * 45.0 + 45.0 + 8.0 + cli.GRACE_MARGIN_S
    assert captured["force_exit_grace"] == expected
    assert captured["wait_idle_grace"] == expected


def test_run_arms_force_exit_with_a_false_check_when_the_session_was_never_processing(
        monkeypatch, tmp_path):
    session = StubSession()  # no .state at all, like the real stalled-microphone startup path
    captured = {}

    def arm(seconds, code, **kw):
        captured["still_working"] = kw.get("still_working")
        return None

    monkeypatch.setattr(cli, "force_exit_after", arm)
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: session)
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, s: None)
    cli.main(["run", "--config", str(tmp_path / "none.toml")])

    assert captured["still_working"]() is False


def test_a_dictation_still_processing_when_the_hotkey_loop_returns_is_still_written_to_history(
        monkeypatch, tmp_path):
    """A known bug, reproduced with a real Session (not a stub): a Ctrl+C landing
    while the pipeline's worker thread is still transcribing and refining a dictation used to
    let cmd_run return (and, in the real binary, the process exit and the daemon worker thread
    be killed with it) before that thread finished writing its history record. A daemon thread
    is not killed just because a function it is unrelated to returns inside a test process, so
    the meaningful, testable claim is narrower and exactly what force_exit_after's still_working
    grace and Session.wait_idle both exist to guarantee: cli.main itself must not return while
    the session is still PROCESSING (bounded), which is what makes the record land before the
    real binary's process-exit killer switch even gets a chance to run."""
    from sayso.history import History
    from sayso.session import PROCESSING, Session
    from sayso.sounds import NullSounds

    release = threading.Event()

    class SlowFakeT:
        name = "fake"
        last_reason = ""

        def transcribe(self, audio, sr, language):
            # Stands in for a slow remote round trip: still running when the hotkey loop
            # below returns, exactly like a Ctrl+C landing mid-dictation.
            release.wait(2.0)
            return Transcript("hello world", "en", len(audio) / sr, "fake")

        def warmup(self):
            return 0.0

    class RecorderWithRealAudio(StubRecorder):
        def stop(self):
            return np.ones(16000, dtype=np.float32) * 0.01  # 1s, over min_seconds

    class RecordingInjector:
        def __init__(self):
            self.texts = []

        def inject(self, text):
            self.texts.append(text)

    hist_path = tmp_path / "h.jsonl"
    injector = RecordingInjector()
    session = Session(with_own_server(cli.Config()), RecorderWithRealAudio(), SlowFakeT(), FakeR(),
                      injector, History(hist_path, enabled=True), NullSounds())
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: session)

    def run_and_return(chord, mode, s):
        s.start_recording()
        s.stop_recording()
        assert s.state == PROCESSING  # still running: the worker is blocked on `release`
        threading.Timer(0.2, release.set).start()  # unblocks it shortly after this returns

    monkeypatch.setattr(cli, "run_hotkey_loop", run_and_return)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", f"history.path={hist_path}"]) == 0

    # cmd_run's finally calls shutdown(session) (which closes the session, marking it as
    # shutting down) BEFORE wait_idle blocks for the still-PROCESSING worker above: by the
    # time that worker reaches the paste step, the session already knows it must not paste.
    assert injector.texts == []  # never injected, whatever the outcome would have been

    lines = hist_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    # Short and clean, so finalize() skips the refiner entirely (FakeR's fixed reply is not
    # what lands): the point under test is that the record exists at all, not what it says.
    assert rec["status"] == "ok" and rec["refined"] == "hello world"
    assert rec["injected"] is False
    assert rec["inject_skipped"] == "shutdown"


def test_only_run_arms_the_force_exit_fallback(monkeypatch, tmp_path, capsys):
    armed = []
    monkeypatch.setattr(cli, "force_exit_after", lambda seconds, code, **kw: armed.append((seconds, code)))
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml")]) == 0
    assert armed == [(cli.FORCE_EXIT_SECONDS, 0)]
    armed.clear()
    cli.main(["last", "--config", str(tmp_path / "none.toml"), "--set",
              f"history.path={tmp_path / 'h.jsonl'}"])
    capsys.readouterr()
    assert armed == []  # only `run` opens an audio stream, so only `run` needs the guarantee


def test_a_test_run_that_ends_itself_counts_as_failed(tmp_path):
    """os._exit(0) in the middle of it leaves no summary, and pytest's exit code was 0: passed."""
    (tmp_path / "test_ends.py").write_text("import os\n\n\ndef test_it():\n    os._exit(0)\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [os.path.dirname(__file__), os.environ.get("PYTHONPATH", "")])}
    env.pop("PYTEST_ADDOPTS", None)
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "conftest", "-p",
                           "no:cacheprovider", "--rootdir", str(tmp_path), "test_ends.py"],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=55)
    assert done.returncode == 70, done.stdout + done.stderr


def test_the_autouse_fixture_keeps_run_tests_from_arming_a_real_hard_exit(monkeypatch, tmp_path):
    """Without conftest's no_force_exit, every cli.main(["run", ...]) test would arm a real 3 s
    os._exit and kill the pytest session. cmd_run resolves force_exit_after from module globals,
    so patching the module attribute is enough; this pins that."""
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml")]) == 0
    assert [t for t in threading.enumerate() if t.name == "sayso-force-exit"] == []


def test_a_stalled_microphone_prints_as_an_error_line():
    rec = {"status": "error",
           "error": "no audio from the microphone in 5.0s: "
                    "System Settings > Privacy & Security > Microphone, allow your terminal app"}
    assert cli.format_record(rec) == (
        "[error] no audio from the microphone in 5.0s: "
        "System Settings > Privacy & Security > Microphone, allow your terminal app")


def test_format_record_lines():
    assert cli.format_record({"status": "ok", "refined": "नमस्ते world.", "latency_ms": {"total": 4120}}) \
        == "[ok 4.1s] नमस्ते world."
    assert cli.format_record({"status": "empty", "audio_s": 0.2}) == "[empty] nothing heard (0.2s of audio)"
    assert cli.format_record({"status": "empty", "audio_s": 3.0, "fallback_reason": "prompt_echo"}) \
        == "[empty] prompt_echo (3.0s of audio)"
    assert cli.format_record({"status": "error", "error": "RuntimeError: boom"}) == "[error] RuntimeError: boom"
    assert cli.format_record({"status": "cancelled", "audio_s": 1.5}) == "[cancelled] 1.5s discarded"
    assert cli.format_record({"status": "busy"}) == "[busy]"


def test_format_record_shows_when_light_cleaned_up_in_place_of_a_model():
    assert cli.format_record({"status": "ok", "refined": "Hello.", "used_fallback": True,
                              "fallback_basic": True, "fallback_reason": "timeout",
                              "latency_ms": {"total": 900}}) == "[ok 0.9s light:timeout] Hello."


def test_format_record_shows_when_cleanup_fell_back_to_raw():
    """Without this a dead clean-up server reads exactly like a healthy dictation that kept its fillers."""
    assert cli.format_record({"status": "ok", "refined": "um hello", "used_fallback": True,
                              "fallback_reason": "timeout", "latency_ms": {"total": 2100}}) \
        == "[ok 2.1s raw:timeout] um hello"
    assert cli.format_record({"status": "ok", "refined": "um hello", "used_fallback": True,
                              "latency_ms": {"total": 2100}}) == "[ok 2.1s raw:fallback] um hello"
    assert cli.format_record({"status": "ok", "refined": "hello", "used_fallback": False,
                              "fallback_reason": "", "latency_ms": {"total": 2100}}) \
        == "[ok 2.1s] hello"


def test_format_record_shows_a_trimmed_repetition_loop():
    """A repetition-loop trim is a successful refine (used_fallback stays False, the pasted
    text is the trimmed one), but it changed the text on its own initiative and deserves its
    own visible tag rather than reading as an ordinary quiet dictation."""
    assert cli.format_record({"status": "ok", "refined": "start end", "used_fallback": False,
                              "refine_reason": "repetition_loop", "loop_trimmed": True,
                              "latency_ms": {"total": 900}}) == "[ok 0.9s loop:trimmed] start end"


def test_format_record_combines_a_trimmed_loop_with_a_skipped_refiner():
    """A whisper-side loop can be trimmed on the short-clean skip path too (it is caught ahead
    of that check); both facts are true at once and both tags must show."""
    assert cli.format_record({"status": "ok", "refined": "loop", "refine_skipped": "short_clean",
                              "refine_reason": "repetition_loop", "loop_trimmed": True,
                              "latency_ms": {"total": 300}}) \
        == "[ok 0.3s skip:short_clean loop:trimmed] loop"


def test_format_record_shows_a_yield_skip_the_same_way_as_short_clean():
    """A yielding refiner is a skip like any other: format_record does not special-case its
    reason string, it just prefixes whatever refine_skipped holds with "skip:"."""
    assert cli.format_record({"status": "ok", "refined": "hello there", "used_fallback": False,
                              "refine_skipped": "yield:gpu_busy", "fallback_reason": "",
                              "latency_ms": {"total": 1000}}) \
        == "[ok 1.0s skip:yield:gpu_busy] hello there"


def test_format_record_does_not_show_loop_trimmed_when_nothing_was_trimmed():
    """No loop_trimmed key at all (the ordinary case for a ordinary fallback with no loop in
    play) means no tag; format_record reads loop_trimmed, not refine_reason, so a bare
    "word_drift" reason with no loop_trimmed flag never shows loop:trimmed on its own."""
    assert cli.format_record({"status": "ok", "refined": "loop", "used_fallback": True,
                              "fallback_reason": "word_drift", "refine_reason": "word_drift",
                              "latency_ms": {"total": 300}}) \
        == "[ok 0.3s raw:word_drift] loop"


def test_format_record_shows_loop_trimmed_alongside_raw_reason_when_both_are_true():
    """refine_reason can only ever report one thing, and a
    real fallback reason (word_drift here) wins that slot over "repetition_loop" -- but
    loop_trimmed is independent of that slot, and must still show, next to raw:<reason>, when
    a loop really was trimmed out of the pasted text alongside an unrelated fallback."""
    assert cli.format_record({"status": "ok", "refined": "loop", "used_fallback": True,
                              "fallback_reason": "word_drift", "refine_reason": "word_drift",
                              "loop_trimmed": True, "latency_ms": {"total": 300}}) \
        == "[ok 0.3s raw:word_drift loop:trimmed] loop"


def test_format_record_shows_a_skipped_paste():
    """A skipped paste (Ctrl+C landed while the dictation was still PROCESSING) is otherwise
    indistinguishable from an ordinary successful dictation in this line: same "ok" status,
    same refined text. Without this tag it would read as a normal paste that simply happened."""
    assert cli.format_record({"status": "ok", "refined": "hello there", "injected": False,
                              "inject_skipped": "shutdown",
                              "latency_ms": {"total": 500}}) == "[ok 0.5s paste:skipped] hello there"


def test_format_record_combines_a_skipped_paste_with_a_raw_fallback():
    assert cli.format_record({"status": "ok", "refined": "hello", "used_fallback": True,
                              "fallback_reason": "timeout", "injected": False,
                              "inject_skipped": "shutdown",
                              "latency_ms": {"total": 500}}) \
        == "[ok 0.5s raw:timeout paste:skipped] hello"


def test_format_record_shows_when_the_transcript_came_from_the_local_fallback():
    """A dictation that took 5 s instead of 0.4 s because the server was down must say so.
    Without the tag it reads as an ordinary dictation that happened to be slow, and the
    outage is only findable by grepping history.jsonl afterwards."""
    assert cli.format_record({"status": "ok", "refined": "नमस्ते world.",
                              "stt_backend": "whisper(fallback)",
                              "stt_fallback_reason": "remote_unreachable:URLError",
                              "used_fallback": False, "fallback_reason": "",
                              "latency_ms": {"total": 5100}}) \
        == "[ok 5.1s stt:local remote_unreachable:URLError] नमस्ते world."


def test_format_record_shows_a_refused_service_by_its_status():
    assert cli.format_record({"status": "ok", "refined": "hello",
                              "stt_fallback_reason": "remote_error:503",
                              "latency_ms": {"total": 5100}}) \
        == "[ok 5.1s stt:local remote_error:503] hello"


def test_format_record_shows_both_fallbacks_when_both_happened():
    """the server being down and the clean-up model rewriting badly are unrelated failures on
    different boxes. A line that showed only one of them would send the reader to the wrong one."""
    assert cli.format_record({"status": "ok", "refined": "um hello",
                              "stt_fallback_reason": "remote_unreachable:URLError",
                              "used_fallback": True, "fallback_reason": "word_drift",
                              "latency_ms": {"total": 5100}}) \
        == "[ok 5.1s stt:local remote_unreachable:URLError raw:word_drift] um hello"


def test_format_record_combines_a_stt_fallback_with_a_skipped_refiner():
    assert cli.format_record({"status": "ok", "refined": "hello",
                              "stt_fallback_reason": "remote_unreachable:TimeoutError",
                              "refine_skipped": "short_clean",
                              "latency_ms": {"total": 5100}}) \
        == "[ok 5.1s stt:local remote_unreachable:TimeoutError skip:short_clean] hello"


def test_format_record_shows_no_stt_tag_on_a_healthy_remote_dictation():
    assert cli.format_record({"status": "ok", "refined": "hello", "stt_backend": "remote",
                              "latency_ms": {"total": 400}}) == "[ok 0.4s] hello"


def test_format_record_shows_when_the_refiner_was_skipped_for_a_short_clean_transcript():
    assert cli.format_record({"status": "ok", "refined": "vendor से कोई mail आया?",
                              "used_fallback": False, "fallback_reason": "",
                              "refine_skipped": "short_clean", "latency_ms": {"total": 3400}}) \
        == "[ok 3.4s skip:short_clean] vendor से कोई mail आया?"


def test_last_copies_most_recent_ok_record_to_clipboard(tmp_path, monkeypatch, capsys):
    hist = tmp_path / "h.jsonl"
    hist.write_text('{"status": "ok", "refined": "पहला"}\n{"status": "ok", "refined": "दूसरा"}\n'
                    '{"status": "empty"}\n', encoding="utf-8")
    written = []

    class FakeClipboard:
        def read(self):
            return ""

        def write(self, text):
            written.append(text)

    monkeypatch.setattr(cli, "MacClipboard", FakeClipboard)
    code = cli.main(["last", "--config", str(tmp_path / "none.toml"), "--set", f"history.path={hist}"])
    assert code == 0
    assert written == ["दूसरा"]
    assert capsys.readouterr().out.strip() == "दूसरा"


def test_last_without_ok_record_exits_1_and_leaves_clipboard_alone(tmp_path, monkeypatch, capsys):
    class Untouchable:
        def __init__(self):
            raise AssertionError("must not touch the clipboard")

    monkeypatch.setattr(cli, "MacClipboard", Untouchable)
    code = cli.main(["last", "--config", str(tmp_path / "none.toml"),
                     "--set", f"history.path={tmp_path / 'none.jsonl'}"])
    assert code == 1
    assert "no successful dictation" in capsys.readouterr().err


# ---- stt.backend = "remote" ------------------------------------------------------------------

def remote_cfg(tmp_path, **overrides):
    return cli.load_config(tmp_path / "none.toml", overrides={"stt.backend": "remote", "stt.remote_url": "https://api.example.com", **overrides})


def test_make_transcriber_remote_wires_the_url_timeout_and_a_local_fallback(tmp_path):
    from sayso.stt.remote import RemoteTranscriber
    from sayso.stt.whisper_local import WhisperLocalTranscriber

    t = cli.make_transcriber(remote_cfg(tmp_path, **{"stt.remote_timeout_s": 4.5}))
    assert isinstance(t, RemoteTranscriber)
    assert t.url == "https://api.example.com"
    assert t.timeout_s == 4.5
    assert t.beam_size == 5 and t.initial_prompt.startswith("हाँ")
    assert isinstance(t.fallback, WhisperLocalTranscriber)


def test_the_local_fallback_does_not_load_a_model_while_server_is_up(tmp_path):
    """1.5 GB of insurance against an outage that has not happened is exactly what a
    16 GB Mac cannot spare. The model builds on the first transcribe, not before."""
    t = cli.make_transcriber(remote_cfg(tmp_path))
    assert t.fallback._model is None


def test_make_transcriber_remote_without_fallback_has_none(tmp_path):
    assert cli.make_transcriber(remote_cfg(tmp_path, **{"stt.remote_fallback": False})).fallback is None


def test_make_transcriber_local_is_still_the_default(tmp_path):
    from sayso.stt.whisper_local import WhisperLocalTranscriber

    cfg = cli.load_config(tmp_path / "none.toml")
    assert cfg.stt.backend == "auto"        # auto: whisper.cpp where it can run, else this
    assert isinstance(cli.make_transcriber(cfg), WhisperLocalTranscriber)


def test_make_transcriber_rejects_an_unknown_backend(tmp_path):
    with pytest.raises(ValueError, match="othercloud"):
        cli.make_transcriber(cli.load_config(tmp_path / "none.toml",
                                             overrides={"stt.backend": "othercloud"}))


class FakeRemoteT(FakeT):
    name = "remote"

    def __init__(self, warmup_error=""):
        self.last_warmup_error = warmup_error


def test_run_warns_once_when_server_is_unreachable(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session",
                        lambda cfg, **kw: StubSession(transcriber=FakeRemoteT("URLError")))
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", "stt.backend=remote", "--set", "stt.remote_url=https://api.example.com"]) == 0
    assert capsys.readouterr().err.strip() == (
        "transcriber remote unreachable (URLError); using local whisper")


@pytest.mark.parametrize("why,until", [
    ("URLError", "it is back"),
    ("redirects to another address", "stt.remote_url has that address"),
    ("the certificate of the server could not be verified", "it can be"),
])
def test_run_says_until_when_dictation_fails_without_the_local_model(why, until, monkeypatch,
                                                                     tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session",
                        lambda cfg, **kw: StubSession(transcriber=FakeRemoteT(why)))
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", "stt.backend=remote", "--set", "stt.remote_fallback=false",
                     "--set", "stt.remote_url=https://api.example.com"]) == 0
    assert capsys.readouterr().err.strip() == (
        f"transcriber remote unreachable ({why}); dictation will fail until {until}")


def test_the_warning_says_so_when_there_is_no_fallback_to_fall_back_to(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session",
                        lambda cfg, **kw: StubSession(transcriber=FakeRemoteT("URLError")))
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    cli.main(["run", "--config", str(tmp_path / "none.toml"), "--set", "stt.backend=remote", "--set", "stt.remote_url=https://api.example.com",
              "--set", "stt.remote_fallback=false"])
    assert "dictation will fail until it is back" in capsys.readouterr().err


def test_run_says_nothing_about_the_transcriber_when_server_is_up(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession(transcriber=FakeRemoteT()))
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    cli.main(["run", "--config", str(tmp_path / "none.toml"), "--set", "stt.backend=remote", "--set", "stt.remote_url=https://api.example.com"])
    assert capsys.readouterr().err == ""


# ---- custom vocabulary ------------------------------------------------------------------------

def test_make_transcriber_local_passes_the_effective_prompt_not_the_bare_one(monkeypatch, tmp_path):
    calls = {}

    class RecordingT:
        def __init__(self, model_size, compute_type, initial_prompt, beam_size, device="cpu", chunk_language="auto"):
            calls["prompt"] = initial_prompt

        def warmup(self):
            return 0.0

    monkeypatch.setattr("sayso.stt.whisper_local.WhisperLocalTranscriber", RecordingT)
    vocab = tmp_path / "vocabulary.txt"
    vocab.write_text("payment\ninvoice\n", encoding="utf-8")
    cfg = cli.load_config(tmp_path / "none.toml", overrides={"stt.vocabulary_path": str(vocab)})
    cli.make_transcriber(cfg)
    assert calls["prompt"] == f"{cfg.stt.initial_prompt} payment, invoice."


def test_make_transcriber_remote_and_its_fallback_share_the_effective_prompt(monkeypatch, tmp_path):
    remote_calls = {}
    local_calls = {}

    class RecordingRemote:
        def __init__(self, url, timeout_s, initial_prompt, beam_size, fallback=None, model=None,
                    mode=None, refine=None, timeout_per_audio_s=None, timeout_max_s=None,
                    ready_wait_s=None, gpu_restart_wait_s=None):
            remote_calls["prompt"] = initial_prompt
            remote_calls["waits"] = (ready_wait_s, gpu_restart_wait_s)
            self.fallback = fallback

    class RecordingLocal:
        def __init__(self, model_size, compute_type, initial_prompt, beam_size, device="cpu", chunk_language="auto"):
            local_calls["prompt"] = initial_prompt

        def warmup(self):
            return 0.0

    monkeypatch.setattr("sayso.stt.remote.RemoteTranscriber", RecordingRemote)
    monkeypatch.setattr("sayso.stt.whisper_local.WhisperLocalTranscriber", RecordingLocal)
    vocab = tmp_path / "vocabulary.txt"
    vocab.write_text("client\n", encoding="utf-8")
    cfg = cli.load_config(tmp_path / "none.toml",
                          overrides={"stt.backend": "remote", "stt.remote_url": "https://api.example.com", "stt.vocabulary_path": str(vocab)})
    cli.make_transcriber(cfg)
    expected = f"{cfg.stt.initial_prompt} client."
    assert remote_calls["prompt"] == expected
    assert remote_calls["waits"] == (30.0, 45.0)    # the config's budgets reach the transcriber
    assert local_calls["prompt"] == expected


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize("command", ["run", "init"])
def test_the_first_run_says_when_it_cannot_write_the_settings_file(command, monkeypatch, tmp_path,
                                                                   capsys):
    path = tmp_path / "shut" / "config.toml"
    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", path)
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: pytest.fail("it went on"))
    path.parent.mkdir()
    path.parent.chmod(0o500)
    try:
        assert cli.main([command]) == 2
    finally:
        path.parent.chmod(0o700)
    assert capsys.readouterr().err == (
        f"cannot write {path}: Permission denied. Check that its folder can be written to and that "
        "the disk is not full\n")


def test_run_seeds_the_vocabulary_file_once_and_says_so(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    vocab = tmp_path / "config" / "vocabulary.txt"
    code = cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", f"stt.vocabulary_path={vocab}"])
    assert code == 0
    assert vocab.exists()
    out = capsys.readouterr().out
    assert f"seeded custom vocabulary at {vocab}" in out

    # Second run must not print the seed line again, and must not touch the user's own edits.
    vocab.write_text("my own word\n", encoding="utf-8")
    cli.main(["run", "--config", str(tmp_path / "none.toml"), "--set", f"stt.vocabulary_path={vocab}"])
    assert "seeded custom vocabulary" not in capsys.readouterr().out
    assert vocab.read_text(encoding="utf-8") == "my own word\n"


@pytest.mark.parametrize("one", [False, True])
def test_run_warns_on_stderr_when_vocabulary_entries_are_dropped(
        monkeypatch, tmp_path, capsys, one):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    vocab = tmp_path / "vocabulary.txt"
    names = [f"Meera{n:02}" for n in range(60)]
    vocab.write_text("\n".join(names), encoding="utf-8")
    set_ = {"stt.vocabulary_path": str(vocab)}
    fit = cli.effective_prompt(cli.load_config(overrides=set_))[0].count("Meera")
    if one:
        vocab.write_text("\n".join(names[:fit + 1]), encoding="utf-8")
    code = cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", f"stt.vocabulary_path={vocab}"])
    assert code == 0 and fit < 59
    left_out = "1 word or spelling" if one else f"{60 - fit} words and spellings"
    assert (f"vocabulary: {left_out} of {vocab} left out of the hint for the speech model; when "
            "there are too many, the last ones in the file stay\n") in capsys.readouterr().err


def test_vocab_subcommand_prints_counts_and_the_effective_prompt(tmp_path, capsys):
    vocab = tmp_path / "vocabulary.txt"
    vocab.write_text("payment\ninvoice\n", encoding="utf-8")
    code = cli.main(["vocab", "--config", str(tmp_path / "none.toml"),
                     "--set", f"stt.vocabulary_path={vocab}"])
    assert code == 0
    out = capsys.readouterr().out
    assert "prompt terms: 2" in out
    assert "dropped: 0" in out
    assert "characters, about 80 word pieces (the speech model reads the last 223)" in out
    assert "payment, invoice." in out


def test_vocab_shows_the_hint_that_only_english_gets(tmp_path, capsys):
    vocab = tmp_path / "vocabulary.txt"
    vocab.write_text("@Meera = मीरा\nभेज दो\n", encoding="utf-8")
    assert cli.main(["vocab", "--config", str(tmp_path / "none.toml"),
                     "--set", f"stt.vocabulary_path={vocab}", "--set", "stt.language=en"]) == 0
    hint, = [line for line in capsys.readouterr().out.splitlines() if line.startswith("prompt: ")]
    assert hint == "prompt: plan meeting, client call. Let's get started. Okay, done. Meera."


def test_vocab_check_warns_about_long_entries(tmp_path, capsys):
    vocab = tmp_path / "vocabulary.txt"
    long_entry = "this vocabulary entry is definitely a full sentence, not a term"
    vocab.write_text(f"payment\n{long_entry}\n", encoding="utf-8")
    code = cli.main(["vocab", "--check", "--config", str(tmp_path / "none.toml"),
                     "--set", f"stt.vocabulary_path={vocab}"])
    assert code == 0
    err = capsys.readouterr().err
    assert long_entry in err
    assert "payment" not in err


def test_vocab_check_is_quiet_when_every_entry_is_short(tmp_path, capsys):
    vocab = tmp_path / "vocabulary.txt"
    vocab.write_text("payment\ninvoice\n", encoding="utf-8")
    code = cli.main(["vocab", "--check", "--config", str(tmp_path / "none.toml"),
                     "--set", f"stt.vocabulary_path={vocab}"])
    assert code == 0
    assert capsys.readouterr().err == ""


# ---- the ready line and the auto-mode config bounds -------------------------------------------


def _cfg(**hotkey_values):
    from dataclasses import replace

    from sayso.config import Config

    cfg = Config()
    return replace(cfg, hotkey=replace(cfg.hotkey, **hotkey_values))


def test_the_ready_line_says_the_auto_gesture_in_words():
    """`auto` as a mode name tells the person holding the key nothing about what to do."""
    line = cli.format_ready_line(_cfg(), version="9.9")
    assert line == ("sayso 9.9 ready: stt=auto refine=light/clean. "
                    "Fn or right Option: hold to talk, tap to lock. "
                    "Esc cancels a recording. Ctrl+C to quit.")


def test_the_ready_line_names_an_old_style_chord_in_words_too():
    line = cli.format_ready_line(_cfg(chord="<ctrl>+<shift>+<space>"), version="9.9")
    assert "Ctrl+Shift+Space: hold to talk, tap to lock. " in line


def test_the_ready_line_for_toggle_and_hold_is_unchanged():
    for mode in ("toggle", "hold"):
        line = cli.format_ready_line(_cfg(mode=mode, chord="<ctrl>+<shift>+<space>"),
                                     version="9.9")
        assert line == (f"sayso 9.9 ready: <ctrl>+<shift>+<space> ({mode}) "
                        "stt=auto refine=light/clean. Esc cancels a recording. "
                        "Ctrl+C to quit.")


def test_the_ready_line_still_reports_history_off():
    from dataclasses import replace

    cfg = _cfg()
    cfg = replace(cfg, history=replace(cfg.history, enabled=False))
    assert " history=off. " in cli.format_ready_line(cfg)


@pytest.mark.parametrize("override, expected", [
    ("hotkey.hold_threshold_ms=49", "hotkey.hold_threshold_ms is 49, expected 50 to 2000"),
    ("hotkey.hold_threshold_ms=2001", "hotkey.hold_threshold_ms is 2001, expected 50 to 2000"),
    ("hotkey.release_grace_ms=-1", "hotkey.release_grace_ms is -1, expected 0 to 500"),
    ("hotkey.release_grace_ms=501", "hotkey.release_grace_ms is 501, expected 0 to 500"),
    ("hotkey.double_tap_ms=-1", "hotkey.double_tap_ms is -1, expected 0 to 1000"),
    ("hotkey.double_tap_ms=1001", "hotkey.double_tap_ms is 1001, expected 0 to 1000"),
    ("hotkey.combo_window_ms=-1", "hotkey.combo_window_ms is -1, expected 0 to 500"),
    ("hotkey.combo_window_ms=501", "hotkey.combo_window_ms is 501, expected 0 to 500"),
    ("audio.post_release_ms=1501", "audio.post_release_ms is 1501, expected 0 to 1500"),
    ("audio.stall_seconds=0", "audio.stall_seconds is 0.0, expected 0.5 to 10.0"),
    ("audio.stall_seconds=11", "audio.stall_seconds is 11.0, expected 0.5 to 10.0"),
    ("inject.paste_delay_ms=50", "inject.paste_delay_ms is 50, expected 100 to 5000"),
])
def test_run_rejects_an_out_of_range_gesture_timing_before_building_anything(
        monkeypatch, tmp_path, capsys, override, expected):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)

    def must_not_build(*a, **kw):
        raise AssertionError("a config typo must not cost a model warm-up")

    monkeypatch.setattr(cli, "build_session", must_not_build)
    code = cli.main(["run", "--config", str(tmp_path / "none.toml"), "--set", override])
    assert code == 2
    assert expected in capsys.readouterr().err


@pytest.mark.parametrize("override", [
    # The combo window must stay under the hold threshold, so each low threshold and each high
    # window bound is paired with a value of the other that lets it through.
    ("hotkey.hold_threshold_ms=50", "hotkey.combo_window_ms=0"), ("hotkey.hold_threshold_ms=2000",),
    ("hotkey.release_grace_ms=0",), ("audio.post_release_ms=1500",),
    ("hotkey.double_tap_ms=0",), ("hotkey.double_tap_ms=1000",),
    ("hotkey.combo_window_ms=0",),
    ("hotkey.combo_window_ms=500", "hotkey.hold_threshold_ms=2000"),
    ("audio.stall_seconds=0.5",), ("audio.stall_seconds=10",),
    ("inject.paste_delay_ms=100",), ("inject.paste_delay_ms=5000",)])
def test_the_bounds_themselves_are_allowed(monkeypatch, tmp_path, capsys, override):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    sets = [arg for item in override for arg in ("--set", item)]
    assert cli.main(["run", "--config", str(tmp_path / "none.toml"), *sets]) == 0


def _must_not_build(*a, **kw):
    raise AssertionError("a config typo must not cost a model warm-up")


def test_run_refuses_fn_in_toggle_mode_before_building_anything(monkeypatch, tmp_path, capsys):
    """pynput's GlobalHotKeys never sees Fn: a toggle chord with <fn> would just never fire."""
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", _must_not_build)
    code = cli.main(["run", "--config", str(tmp_path / "none.toml"), "--set", "hotkey.mode=toggle"])
    assert code == 2
    err = capsys.readouterr().err
    assert "bad config: hotkey.chord '<fn>|<alt_r>' uses <fn>" in err
    assert "hotkey.mode toggle cannot see" in err
    assert 'set hotkey.chord = "<ctrl>+<shift>+<space>"' in err   # the exact way out


def test_run_refuses_one_side_of_a_modifier_in_toggle_mode(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", _must_not_build)
    code = cli.main(["run", "--config", str(tmp_path / "none.toml"), "--set", "hotkey.mode=toggle",
                     "--set", "hotkey.chord=<alt_r>+d"])
    assert code == 2
    err = capsys.readouterr().err
    assert "bad config: hotkey.chord '<alt_r>+d' uses <alt_r>" in err
    assert "cannot tell the sides apart" in err


def test_run_takes_a_toggle_chord_without_fn(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml"), "--set", "hotkey.mode=toggle",
                     "--set", "hotkey.chord=<ctrl>+<shift>+<space>"]) == 0


@pytest.mark.parametrize("mode", ["auto", "hold"])
def test_run_takes_fn_in_auto_and_hold(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", f"hotkey.mode={mode}"]) == 0


@pytest.mark.parametrize("window, threshold", [(300, 300), (400, 300), (60, 50)])
def test_run_refuses_a_combo_window_at_or_over_the_hold_threshold(monkeypatch, tmp_path, capsys,
                                                                  window, threshold):
    """A hold shorter than the window would stop before its own start cue ever played."""
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", _must_not_build)
    code = cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", f"hotkey.combo_window_ms={window}",
                     "--set", f"hotkey.hold_threshold_ms={threshold}"])
    assert code == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert (f"bad config: hotkey.combo_window_ms is {window}, expected 0 or under "
            f"hotkey.hold_threshold_ms ({threshold})") in err


@pytest.mark.parametrize("window, threshold", [(0, 50), (49, 50), (150, 300)])
def test_a_combo_window_under_the_threshold_or_zero_is_allowed(monkeypatch, tmp_path,
                                                              window, threshold):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", lambda cfg, **kw: StubSession())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    assert cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", f"hotkey.combo_window_ms={window}",
                     "--set", f"hotkey.hold_threshold_ms={threshold}"]) == 0


def test_run_refuses_a_chord_it_cannot_parse(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "build_session", _must_not_build)
    code = cli.main(["run", "--config", str(tmp_path / "none.toml"),
                     "--set", "hotkey.chord=<fn>|<nokey>"])
    assert code == 2
    assert "bad config: hotkey.chord '<fn>|<nokey>' cannot be parsed" in capsys.readouterr().err


def test_format_record_shows_an_implausible_rate_tag():
    assert cli.format_record({"status": "ok", "refined": "one two three four five six",
                              "implausible_rate": True, "latency_ms": {"total": 900}}) \
        == "[ok 0.9s rate:implausible] one two three four five six"


def test_format_record_says_that_the_microphone_was_interrupted():
    assert cli.format_record({"status": "ok", "refined": "hello", "interrupted": "more",
                              "latency_ms": {"total": 900}}) == "[ok 0.9s mic:interrupted] hello"
    assert cli.format_record({"status": "empty", "audio_s": 0.4, "interrupted": "ended"}) \
        == "[empty mic:interrupted] nothing heard (0.4s of audio)"
    assert cli.format_record({"status": "low_confidence", "interrupted": "less"}) \
        .startswith("[low_confidence mic:interrupted] server unavailable")
    assert cli.format_record({"status": "error", "error": "boom", "interrupted": "ended"}) \
        == "[error] boom"


def test_format_record_never_shows_a_busy_retry():
    """busy_retry is a history field for diagnosis, not something the terminal line tells the user
    about: a retried dictation reads like any other, with or without a fallback after it."""
    assert cli.format_record({"status": "ok", "refined": "hello", "busy_retry": True,
                              "latency_ms": {"total": 1700}}) == "[ok 1.7s] hello"
    assert cli.format_record({"status": "ok", "refined": "hello", "busy_retry": True,
                              "stt_fallback_reason": "remote_error:503",
                              "latency_ms": {"total": 9000}}) \
        == "[ok 9.0s stt:local remote_error:503] hello"


def test_format_record_for_a_low_confidence_fallback_is_one_line_and_has_no_text():
    line = cli.format_record({"status": "low_confidence", "raw": "do not print this",
                              "avg_logprob": -1.5, "latency_ms": {"total": 164000}})
    assert line == ("[low_confidence] server unavailable and the local guess looked unreliable; "
                    "not pasted, saved to history")
    assert "\n" not in line and "print this" not in line


def test_the_fallback_threshold_defaults_to_minus_one():
    assert cli.load_config(None, {}).stt.fallback_min_avg_logprob == -1.0


def test_the_wait_line_is_neutral_and_names_no_cause():
    line = cli.format_wait_line(30.0)
    assert line == "waiting for the server (up to 30 s)..."
    assert cli.format_wait_line(45.0) == "waiting for the server (up to 45 s)..."
    for cause in ("load", "restart", "gpu", "busy", "503", "502", "error", "ready", "down"):
        assert cause not in line.lower()


def test_print_wait_line_goes_to_stderr_so_piped_output_stays_clean(capsys):
    cli.print_wait_line(30.0)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "waiting for the server (up to 30 s)...\n"


def test_build_session_wires_the_wait_line_to_a_transcriber_that_can_wait(tmp_path, monkeypatch):
    class Waits(FakeT):
        on_wait = None

    waits = Waits()
    monkeypatch.setattr(cli, "make_transcriber", lambda cfg: waits)
    monkeypatch.setattr(cli, "make_refiner", lambda cfg: FakeR())
    monkeypatch.setattr(cli, "Recorder", StubRecorder)
    cfg = cli.load_config(tmp_path / "none.toml")
    cli.build_session(cfg, injector=cli.PrintInjector(), sounds=NullSounds())
    assert waits.on_wait is cli.print_wait_line
    plain = FakeT()                       # a local-only transcriber has nothing to wait for
    monkeypatch.setattr(cli, "make_transcriber", lambda cfg: plain)
    cli.build_session(cfg, injector=cli.PrintInjector(), sounds=NullSounds())
    assert not hasattr(plain, "on_wait")


def test_the_low_confidence_line_says_discarded_when_history_is_off():
    line = cli.format_record({"status": "low_confidence", "history_saved": False})
    assert line == ("[low_confidence] server unavailable and the local guess looked unreliable; "
                    "not pasted, discarded, history is off")
    assert "saved" not in line
    saved = cli.format_record({"status": "low_confidence", "history_saved": True})
    assert saved.endswith("not pasted, saved to history")


def test_a_low_confidence_record_is_never_what_dictate_last_returns(tmp_path, monkeypatch, capsys):
    """`last_ok` only looks at status ok: a low-confidence guess recorded after a good dictation
    leaves the good one as the answer, and on its own it is "no successful dictation"."""
    written = []

    class FakeClipboard:
        def write(self, text):
            written.append(text)

    monkeypatch.setattr(cli, "MacClipboard", FakeClipboard)
    hist = tmp_path / "h.jsonl"
    hist.write_text('{"status": "ok", "refined": "अच्छा"}\n'
                    '{"status": "low_confidence", "raw": "गलत", "refined": "गलत", '
                    '"history_saved": true}\n', encoding="utf-8")
    cfg = ["last", "--config", str(tmp_path / "none.toml"), "--set", f"history.path={hist}"]
    assert cli.main(cfg) == 0
    assert written == ["अच्छा"]
    only = tmp_path / "only.jsonl"
    only.write_text('{"status": "low_confidence", "raw": "गलत", "refined": "गलत"}\n',
                    encoding="utf-8")
    written.clear()
    assert cli.main(["last", "--config", str(tmp_path / "none.toml"),
                     "--set", f"history.path={only}"]) == 1
    assert written == []
    assert "no successful dictation" in capsys.readouterr().err


def test_selftest_loads_no_speech_model_and_runs_the_vad_once(capsys):
    from sayso.cli import main

    assert main(["selftest"]) == 0
    assert "selftest ok" in capsys.readouterr().out


def test_selftest_fails_if_onnxruntime_telemetry_is_on(capsys, monkeypatch):
    from sayso.cli import main

    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    assert main(["selftest"]) == 1
    assert "telemetry is not switched off" in capsys.readouterr().err


def test_selftest_fails_if_huggingface_hub_would_send_the_saved_token(capsys, monkeypatch):
    """The command itself, not only its helper: huggingface_hub that has not taken Sayso's
    default for the token (imported before sayso) fails the build check."""
    import huggingface_hub.constants
    from sayso.cli import main

    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False)
    assert main(["selftest"]) == 1
    assert ("huggingface_hub was loaded before sayso set HF_HUB_DISABLE_IMPLICIT_TOKEN"
            in capsys.readouterr().err)


SANDBOX_EXEC = "/usr/bin/sandbox-exec"
NO_NETWORK = "(version 1)(allow default)(deny network-outbound)"


def _run_python(code: str, tmp_path) -> "subprocess.CompletedProcess":
    """Run `code` in a child with onnxruntime's telemetry possibly on, so with all outbound
    network denied (IP and DNS alike): whatever it queues can never be uploaded. Skips where
    sandbox-exec is missing.

    The child gets a bare environment, not ours: onnxruntime keeps its telemetry off by itself
    when it sees the variables of a CI machine (`CI`, `GITHUB_ACTIONS`), and then these tests
    would say nothing about a person's Mac."""
    import subprocess

    if not os.path.exists(SANDBOX_EXEC):
        pytest.skip("needs /usr/bin/sandbox-exec to keep the telemetry-on child off the network")
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "LANG") if k in os.environ}
    env["HOME"] = str(tmp_path)
    return subprocess.run([SANDBOX_EXEC, "-p", NO_NETWORK, sys.executable, "-c", code],
                          capture_output=True, text=True, env=env, timeout=120)


def test_selftest_fails_if_onnxruntime_was_loaded_before_sayso(tmp_path):
    out = _run_python("import sys, onnxruntime, sayso\n"
                      "from sayso.cli import main\n"
                      "sys.exit(main(['selftest']))", tmp_path)
    assert out.returncode == 1
    assert "loaded before sayso switched its telemetry off" in out.stderr


def test_the_selftest_session_check_sees_telemetry_written_to_the_home_folder(tmp_path):
    # The control: with the variable taken away again before the session, onnxruntime's
    # telemetry is on, and the session check must see what it writes.
    out = _run_python("import os, sayso\n"
                      "del os.environ['ORT_DISABLE_TELEMETRY']\n"
                      "from sayso.cli import _onnxruntime_session_wrote_telemetry as t\n"
                      "print(t())", tmp_path)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("DeveloperTools/.onnxruntime")


@pytest.mark.parametrize("first", ["", "import huggingface_hub.constants\n"])
def test_selftest_fails_if_huggingface_hub_was_loaded_before_sayso(tmp_path, first):
    """huggingface_hub reads its telemetry and token settings once, when it is first imported:
    imported before sayso, it keeps both on, and the build check must say so."""
    import subprocess

    env = {k: v for k, v in os.environ.items()
           if k not in ("HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN",
                        "DISABLE_TELEMETRY", "DO_NOT_TRACK")}
    env["HOME"] = str(tmp_path)
    out = subprocess.run([sys.executable, "-c", first + "import sayso\n"
                          "from sayso.cli import _selftest_huggingface_hub as t\n"
                          "print(repr(t()))"],
                         capture_output=True, text=True, env=env, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == ("'huggingface_hub was loaded before sayso set "
                                  "HF_HUB_DISABLE_TELEMETRY'" if first else "''")


def test_the_selftest_session_check_passes_with_telemetry_off(tmp_path):
    out = _run_python("import sayso\n"
                      "from sayso.cli import _selftest_onnxruntime_telemetry as t\n"
                      "print(repr(t()))", tmp_path)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "''"
    assert not (tmp_path / "Library" / "Application Support" / "Microsoft").exists()


def test_max_grace_s_treats_whispercpp_as_a_local_backend_like_whisper():
    local = cli.max_grace_s(cli.load_config(None, {"stt.backend": "whisper"}))
    assert cli.max_grace_s(cli.load_config(None, {"stt.backend": "whispercpp"})) == local


def test_run_says_when_whispercpp_is_not_on_the_gpu(monkeypatch, tmp_path, capsys):
    class CpuOnlyT(FakeT):
        def gpu_note(self):
            return "whisper.cpp is on the CPU: Metal did not initialise, so dictation will be slow"

    monkeypatch.setattr(cli, "free_ram_gb", lambda: 8.0)
    monkeypatch.setattr(cli, "make_transcriber", lambda cfg: CpuOnlyT())
    monkeypatch.setattr(cli, "make_refiner", lambda cfg: FakeR())
    monkeypatch.setattr(cli, "run_hotkey_loop", lambda chord, mode, session: None)
    monkeypatch.setattr(cli, "Recorder", StubRecorder)
    code = cli.main(["run", "--no-history", "--config", str(tmp_path / "none.toml"),
                     "--set", f"history.path={tmp_path / 'h.jsonl'}"])
    assert code == 0
    assert "Metal did not initialise" in capsys.readouterr().err


def test_selftest_does_not_import_llama_unless_asked(capsys, monkeypatch):
    from sayso.cli import main
    from sayso.refine import smart

    monkeypatch.setattr(smart, "runtime_problem", lambda: pytest.fail("must not import llama"))
    assert main(["selftest"]) == 0
    assert "selftest llama.cpp: llama-cpp-python" in capsys.readouterr().out


def test_selftest_expect_llama_needs_the_library_and_metal(capsys, monkeypatch):
    from sayso.cli import main
    from sayso.refine import smart

    monkeypatch.setattr(smart, "runtime_problem", lambda: "ImportError")
    assert main(["selftest", "--expect-llama"]) == 1
    monkeypatch.setattr(smart, "runtime_problem", lambda: "")
    monkeypatch.setattr(smart, "metal_available", lambda: False)
    assert main(["selftest", "--expect-llama"]) == 1
    monkeypatch.setattr(smart, "metal_available", lambda: True)
    monkeypatch.setattr(smart, "llama_version", lambda: "9.9.9")
    assert main(["selftest", "--expect-llama"]) == 0
    assert "llama-cpp-python 9.9.9 imports, Metal present" in capsys.readouterr().out


def test_a_dictation_left_on_the_clipboard_says_so_on_its_line():
    rec = {"status": "ok", "refined": "hello", "latency_ms": {"total": 900},
           "code": "copied_no_field"}
    assert cli.format_record(rec) == "[ok 0.9s copied:no-field] hello"


class _NamedT:
    def __init__(self, name):
        self.name = name


def test_voice_detection_is_warmed_only_for_local_backends(monkeypatch):
    import sys
    import types

    calls = []
    vad = types.ModuleType("faster_whisper.vad")
    vad.VadOptions = lambda: "opts"
    vad.get_vad_model = lambda: calls.append("model")
    vad.get_speech_timestamps = lambda audio, opts, sampling_rate: calls.append(
        ("run", len(audio), sampling_rate))
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", vad)
    assert cli.warm_voice_detection(_NamedT("server")) == 0.0
    assert calls == []
    cli.warm_voice_detection(_NamedT("whisper"))
    assert calls == ["model", ("run", 8000, 16000)]


def test_a_voice_detection_warm_up_that_fails_is_one_line_and_never_stops_run(monkeypatch, capsys):
    import sys
    import threading

    from sayso.stt import chunking

    monkeypatch.setattr(chunking, "_VAD_WARM", threading.Event())
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", None)
    assert cli.warm_voice_detection(_NamedT("whispercpp")) >= 0.0
    assert "voice detection warm-up skipped" in capsys.readouterr().err
    # Transcribe while talking still waits: the first real pass loads the detector.
    assert not chunking.voice_detection_warm()


def test_the_voice_detection_warm_up_lets_transcribe_while_talking_start(monkeypatch):
    """Loading the detector holds Python's GIL for a few hundred ms; the background decoder
    (sayso.live) starts nothing until the warm-up, or a first pass, has done that."""
    import sys
    import threading
    import types

    from sayso.stt import chunking

    monkeypatch.setattr(chunking, "_VAD_WARM", threading.Event())
    vad = types.ModuleType("faster_whisper.vad")
    vad.VadOptions = lambda: "opts"
    vad.get_vad_model = lambda: None
    vad.get_speech_timestamps = lambda audio, opts, sampling_rate: []
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", vad)
    assert not chunking.voice_detection_warm()
    cli.warm_voice_detection(_NamedT("server"))   # nothing to warm for the remote backend
    assert not chunking.voice_detection_warm()
    cli.warm_voice_detection(_NamedT("whispercpp"))
    assert chunking.voice_detection_warm()


def test_the_ready_line_says_clean_up_is_off_when_the_window_turned_it_off():
    from dataclasses import replace

    cfg = _cfg()
    off = replace(cfg, refine=replace(cfg.refine, backend="smart", strength="off"))
    line = cli.format_ready_line(off, version="9.9")
    assert " refine=off. " in line
    none = replace(cfg, refine=replace(cfg.refine, backend="none"))   # Off in the settings file
    assert cli.format_ready_line(none, version="9.9") == line


@pytest.mark.parametrize("interrupted", ["", "more"])
def test_record_fixture_keeps_no_clip_whose_microphone_was_interrupted(
        tmp_path, monkeypatch, capsys, interrupted):
    """Every later bench would measure against it."""
    class Recorded:
        is_recording, seconds_recorded = False, 3.0

        def __init__(self, *_):
            self.interrupted = interrupted

        start = close = lambda self: None

        def stop(self):
            return np.zeros(48000, np.float32)

    monkeypatch.setattr(cli, "Recorder", Recorded)
    monkeypatch.setattr("builtins.input", lambda *_: "")
    assert cli.main(["record-fixture", "greeting", "--dir", str(tmp_path)]) == bool(interrupted)
    assert (tmp_path / "greeting.wav").exists() is not bool(interrupted)
    assert ("interrupted" in capsys.readouterr().err) is bool(interrupted)
