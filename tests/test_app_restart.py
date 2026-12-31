"""Restart Sayso (app/restart.py and AppController.restart): what is finished first, who opens the
app again, and that only a click begins it.

No test opens an app. /usr/bin/open has a stand-in that writes down what it was asked, and a small
process stands in for the Sayso that ends. The real thing needs the built app, and is tried on
GitHub's Macs (scripts/try_restart.py)."""
import dataclasses
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import pytest

from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource
from conftest import REAL_OPEN
from fakes import FakeRefiner, FakeTranscriber, build
from helpers import wait_until
from test_app_controller import FakeEngine
from test_inject import FakeClipboard, FakePaster
from test_recorder import FakeStream

from sayso import access, cli, recorder
from sayso.app import (bar_model as bm, controller as ctl, engine as engine_module,
                       menu_model as mm, restart)
from sayso.app.settings import StubSmartHook
from sayso.app.state import AppState
from sayso.config import Config
from sayso.inject import Injector
from sayso.recorder import Recorder
from sayso.status import ON_CLIPBOARD
from sayso.stt.base import Transcript
from sayso.stt.remote import FALLBACK_NAME

TRIAL = Path(__file__).resolve().parent.parent / "scripts" / "try_restart.py"
RESTART = mm.ACT_FIX_PREFIX + "restart"
STUCK_LINE = "macOS did not let go of the microphone"
CANNOT = "Sayso could not restart by itself. Choose Quit Sayso, then open it again."


# ---- the helper ---------------------------------------------------------------------------------

class Opener:
    """Stands in for /usr/bin/open. `asked()`: the words of every call. `environment()`: what the
    last one ran with, which the real one hands on to the app. `fails(n)`: the next n calls fail."""

    SCRIPT = r"""#!/bin/sh
here=${0%/*}
{ for word in "$@"; do printf '%s\0' "$word"; done; printf '\0'; } > "$here/now"
/usr/bin/env -0 > "$here/env"
cat "$here/now" >> "$here/asked"
left=$(cat "$here/fails")
[ "$left" -gt 0 ] || exit 0
echo $((left - 1)) > "$here/fails"
exit 1
"""

    def __init__(self, folder: Path):
        folder.mkdir()
        self.folder, self.command = folder, (str(folder / "open"), "-g")
        (folder / "open").write_text(self.SCRIPT)
        (folder / "open").chmod(0o755)
        self.fails(0)

    def fails(self, times: int) -> None:
        (self.folder / "fails").write_text(str(times))

    def asked(self) -> list[list[str]]:
        file = self.folder / "asked"
        calls = file.read_bytes().split(b"\0\0")[:-1] if file.exists() else []
        return [[os.fsdecode(word) for word in call.split(b"\0")] for call in calls]

    def environment(self) -> dict[str, str]:
        lines = (self.folder / "env").read_bytes().split(b"\0")[:-1]
        return dict(os.fsdecode(line).split("=", 1) for line in lines)


@pytest.fixture()
def opener(tmp_path, monkeypatch):
    stand_in = Opener(tmp_path / "opener")
    monkeypatch.setattr(restart, "OPEN", stand_in.command)
    return stand_in


@pytest.fixture()
def sayso():
    """A process that stands in for the Sayso that ends."""
    process = subprocess.Popen(["/bin/sleep", "60"])
    yield process
    end(process)


def end(process) -> None:
    process.kill()
    process.wait()


def bundle(folder: Path) -> Path:
    app = folder / "Sayso.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    return app


def ended_with(helper) -> int:
    return os.waitstatus_to_exitcode(os.waitpid(helper.pid, 0)[1])


def test_the_app_is_opened_by_macos_and_stays_in_the_background():
    """As from Finder, so there is one Sayso: a second one would need `-n`. The app the person is
    working in stays in front."""
    assert REAL_OPEN == ("/usr/bin/open", "-g")


@pytest.mark.parametrize("folder", [
    "Applications", "Meine Programme", "मेरे ऐप", "two\nlines", "-n",
    """it's "here" $(touch BAD) `touch BAD`; touch BAD & touch BAD | *?[a] \\ ~ %s"""])
def test_the_same_app_opens_again_whatever_its_folder_is_called(folder, opener, sayso, tmp_path,
                                                                monkeypatch):
    monkeypatch.chdir(tmp_path)         # where a name that is run as a command would leave its mark
    app = bundle(tmp_path / folder)
    helper = restart.Helper(app, sayso.pid)
    end(sayso)
    assert ended_with(helper) == 0
    assert opener.asked() == [["-g", str(app)]]
    assert not list(tmp_path.rglob("BAD"))


def test_the_app_opens_only_after_this_sayso_has_ended_and_only_once(opener, sayso, tmp_path):
    helper = restart.Helper(bundle(tmp_path), sayso.pid)
    time.sleep(1)
    assert opener.asked() == [] and os.waitpid(helper.pid, os.WNOHANG) == (0, 0)
    end(sayso)
    assert ended_with(helper) == 0 and len(opener.asked()) == 1


def test_calling_off_a_helper_that_is_gone_holds_up_no_quit(opener, sayso, tmp_path):
    helper = restart.Helper(bundle(tmp_path), sayso.pid)
    end(sayso)
    assert ended_with(helper) == 0
    helper.stop()


def test_it_waits_for_this_process_when_no_other_is_named(opener, tmp_path):
    helper = restart.Helper(bundle(tmp_path))
    time.sleep(1)       # longer than its first pause
    assert opener.asked() == [] and os.waitpid(helper.pid, os.WNOHANG) == (0, 0)
    helper.stop()
    assert ended_with(helper) == -signal.SIGTERM


def test_an_app_that_macos_still_takes_for_open_is_asked_for_again(opener, sayso, tmp_path,
                                                                   monkeypatch):
    """Right after its end `open` can fail, because macOS has not noticed the end yet."""
    monkeypatch.setattr(restart, "PAUSES", "0 0 0 0")
    opener.fails(2)
    helper = restart.Helper(bundle(tmp_path), sayso.pid)
    end(sayso)
    assert ended_with(helper) == 0 and len(opener.asked()) == 3
    opener.fails(99)
    helper = restart.Helper(bundle(tmp_path / "gone"), sayso.pid)
    assert ended_with(helper) == 1 and len(opener.asked()) == 3 + 4     # it does not try for ever


def test_a_sayso_that_does_not_end_is_never_opened_beside_itself(opener, sayso, tmp_path,
                                                                 monkeypatch):
    monkeypatch.setattr(restart, "LOOKS", 2)
    assert ended_with(restart.Helper(bundle(tmp_path), sayso.pid)) == 1
    assert opener.asked() == []


def test_the_helper_waits_longer_than_sayso_can_take_to_end():
    """engine.stop ends the process by force when it does not end by itself."""
    longest = engine_module.QUIT_FORCE_EXIT_S + engine_module.QUIT_GRACE_S
    assert restart.LOOKS * restart.LOOK_S > 2 * longest


def test_the_new_sayso_gets_the_persons_environment_and_nothing_of_this_runs_own(
        opener, sayso, packaged, tmp_path, monkeypatch):
    """`open` hands its environment on. What the packaging tells its own processes would make the
    new Sayso take itself for a part of the old one."""
    app = packaged(bundle(tmp_path))
    for name, value in {"_PYI_ARCHIVE_FILE": "x", "_PYI_PARENT_PROCESS_LEVEL": "1",
                        "_MEIPASS2": "x", "SAYSO_MODELS": "/Volumes/मॉडल",
                        "SSL_CERT_FILE": str(app / "Contents/Resources/cacert.pem")}.items():
        monkeypatch.setenv(name, value)
    helper = restart.Helper(app, sayso.pid)
    end(sayso)
    assert ended_with(helper) == 0
    env = opener.environment()
    assert env["SAYSO_MODELS"] == "/Volumes/मॉडल" and env["HOME"] == os.environ["HOME"]
    assert not [n for n in env if n.startswith("_PYI_") or n in ("_MEIPASS2", "SSL_CERT_FILE")]
    assert os.environ["_PYI_ARCHIVE_FILE"] == "x"       # this run keeps its own

    monkeypatch.setenv("SSL_CERT_FILE", "/etc/ssl/kavya-labs.pem")          # the person's own list
    assert ended_with(restart.Helper(app, sayso.pid)) == 0
    assert opener.environment()["SSL_CERT_FILE"] == "/etc/ssl/kavya-labs.pem"


def python(code: str, *words, **kw) -> subprocess.Popen:
    """A process of its own that runs `code` with the tests' stand-ins, in a group of its own."""
    path = os.pathsep.join([str(Path(__file__).parent), os.environ["PYTHONPATH"]])
    return subprocess.Popen([sys.executable, "-c", textwrap.dedent(code), *map(str, words)],
                            start_new_session=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": path}, **kw)


def test_the_helper_outlives_sayso_and_whoever_clears_up_after_it(opener, tmp_path):
    """When an app ends, macOS also ends what is left of its process group. And none of Sayso's
    files stays open in the helper."""
    app = bundle(tmp_path)
    process = python("""
        import os, sys, threading, time
        from pathlib import Path
        from sayso.app import restart

        restart.OPEN = (sys.argv[2], "-g")
        threading.Thread(target=time.sleep, args=(600,), daemon=True).start()
        restart.Helper(Path(sys.argv[1]))
        print("started", flush=True)
        os._exit(0)
        """, app, opener.command[0])
    assert process.communicate(timeout=30)[0] == b"started\n"
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass        # nobody is left in the group
    assert wait_until(opener.asked) and opener.asked() == [["-g", str(app)]]


# ---- which app ----------------------------------------------------------------------------------

@pytest.fixture()
def packaged(monkeypatch):
    """Sayso runs as this bundle's program."""
    def runs_from(app: Path) -> Path:
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(sys, "executable", str(app / "Contents" / "MacOS" / "Sayso"))
        return app

    return runs_from


def test_it_is_the_bundle_this_sayso_runs_from(packaged, tmp_path):
    app = packaged(bundle(tmp_path / "मेरे ऐप"))
    assert restart.this_app() == app


@pytest.mark.parametrize("missing", ["bundle", "place", "packaging"])
def test_without_a_bundle_there_is_nothing_to_open(packaged, tmp_path, monkeypatch, missing):
    if missing == "place":              # moved to another folder while it runs
        packaged(tmp_path / "Sayso.app")
    elif missing == "bundle":           # the packaged program without the app around it
        packaged(tmp_path)
    else:                               # `sayso app` from the source
        app = packaged(bundle(tmp_path))
        monkeypatch.delattr(sys, "frozen")
        assert app.is_dir()
    with pytest.raises(restart.CannotRestart):
        restart.this_app()


def test_a_downloaded_app_that_was_never_moved_opens_from_where_the_person_has_it(
        packaged, tmp_path, monkeypatch):
    """macOS runs such an app from a copy with a path of its own, and takes that away when the app
    ends."""
    copy = packaged(bundle(tmp_path / "AppTranslocation" / "1B2C3D" / "d"))
    downloads = bundle(tmp_path / "Downloads")
    monkeypatch.setattr(restart, "_original_place", lambda app: {copy: downloads}[app])
    assert restart.this_app() == downloads
    monkeypatch.setattr(restart, "_original_place", lambda app: None)       # macOS does not say
    with pytest.raises(restart.CannotRestart):
        restart.this_app()


@pytest.mark.skipif(sys.platform != "darwin", reason="asks macOS")
def test_macos_says_where_an_app_lies(tmp_path):
    """A question about a path, nothing else. A real copy of that kind needs a downloaded app."""
    app = bundle(tmp_path / "मेरे ऐप")
    assert restart._original_place(app) == app
    assert restart._original_place(tmp_path / "gone" / "Sayso.app") is None


# ---- the click ----------------------------------------------------------------------------------

class Waits(FakeTranscriber):
    """Transcribes as soon as it may, or fails then."""

    def __init__(self):
        super().__init__("um kal milte hain")
        self.began, self.may, self.fails = threading.Event(), threading.Event(), None
        self.unsure = False     # too unsure to paste: the person's own speech server is away

    def transcribe(self, *args, **kw):
        self.began.set()
        assert self.may.wait(8)
        if self.fails is not None:
            raise self.fails
        if self.unsure:
            return Transcript("kal", "hi", 1.0, FALLBACK_NAME, avg_logprob=-9.0)
        return super().transcribe(*args, **kw)


class App:
    """The app around a real session, with a real recorder on made-up streams and a real injector on
    a made-up clipboard. `happened` is everything that matters, in its order. With `real_helper` the
    app starts the helper that it starts for a person."""

    def __init__(self, *, delay_ms=300, with_session=True, refined="Hello there.",
                 real_helper=False, **paste):
        self.happened, self.streams, self.lock = [], [], threading.Lock()
        app = self

        class Clipboard(FakeClipboard):
            def restore(self, snap):
                super().restore(snap)
                app.note("old clipboard")

        class Paster(FakePaster):
            def paste(self):
                super().paste()
                app.note(f"pasted {self.pasted[-1]}")

        class Shell(FakeShell):
            def quit(self):
                super().quit()
                app.note("quit")

        class TheEngine(FakeEngine):
            def stop(self):
                super().stop()
                app.line_was_up = app.state.result()[1]     # seconds, on the bar
                app.note("stop")

        class Helper:
            def __init__(self):
                app.note("helper")

            def stop(self):
                app.note("helper stopped")

        self.through = threading.Event()        # while it is clear, the end of a recording goes on
        self.through.set()
        self.reopen = Helper
        self.shell, self.state = Shell(), AppState("Fn")
        self.engine = TheEngine(self.state)
        self.cfg = dataclasses.replace(Config(), inject=dataclasses.replace(
            Config().inject, paste_delay_ms=delay_ms))
        self.clipboard = clipboard = Clipboard()
        self.recorder = Recorder(16000, 10, stream_factory=self.stream)
        self.transcriber = Waits()
        if with_session:
            self.session, self.parts = build(
                cfg=self.cfg, recorder=self.recorder, transcriber=self.transcriber,
                refiner=FakeRefiner(refined), on_record=self.state.observe_record,
                injector=Injector(clipboard, Paster(clipboard), restore_clipboard=True,
                                  paste_delay_ms=delay_ms, **paste))
            self.session.run_async = in_a_thread
            self.engine.session = self.session
            self.engine.session_state = lambda: self.session.state
        self.controller = ctl.AppController(
            self.shell, state=self.state, engine=self.engine, permissions=FakePermissions(),
            login=FakeLogin(), load_cfg=lambda: self.cfg, run_async=in_a_thread,
            guide_seen=lambda: True, mark_guide_seen=lambda: None, smart=StubSmartHook(),
            model_source=lambda cfg: FakeSource(present=True),
            **({} if real_helper else {"reopen": lambda: self.reopen()}))
        self.engine.running = True
        self.state.ready()

    def note(self, what: str) -> None:
        with self.lock:
            self.happened.append(what)

    def stream(self, sample_rate, callback):
        app = self

        class Stream(FakeStream):
            def stop(self):
                app.through.wait(10)
                super().stop()

        self.through.wait(10)       # and no other microphone opens before that is through
        self.streams.append(Stream(callback, autofeed=160))
        return self.streams[-1]

    @property
    def let_go(self) -> bool:
        return not recorder.stuck()

    @let_go.setter
    def let_go(self, yes: bool) -> None:
        """Whether macOS lets go of the microphone. If not, it has kept it for a minute already."""
        recorder._ending.pop("macOS", None)
        if not yes:
            recorder._heard_at = float("-inf")
            recorder._ending["macOS"] = recorder._now() - 60

    def talk(self) -> None:
        """The key goes down, and something is said."""
        self.session.start_recording()
        self.streams[-1].feed(16000)

    def dictate(self) -> None:
        """Up to where it is transcribed."""
        self.talk()
        self.session.stop_recording()
        assert self.transcriber.began.wait(5) and self.session.state == "PROCESSING"

    def click(self, action=RESTART) -> None:
        self.controller.handle(action)

    def bar(self, step: float = 0.2):
        """The recording bar. Each call of what it returns is one look of it, `step` seconds after
        the last one."""
        model, now = bm.BarModel(), [0.0]

        def look() -> bm.BarView:
            now[0] += step
            self.controller.tick()
            return model.update(bm.read_input(self.controller), now[0])

        look()
        return look

    def about_the_microphone(self) -> list[str]:
        """What the menu says and offers above the first line."""
        items = self.controller.menu()
        return [i.title for i in items[:[i.kind for i in items].index(mm.KIND_SEPARATOR)]]

    def first_line(self) -> str:
        return self.controller.menu()[0].title

    def offers(self) -> list[str]:
        return [i.action for i in self.controller.menu() if i.action.startswith(mm.ACT_FIX_PREFIX)]


def in_a_thread(fn) -> None:
    threading.Thread(target=fn, daemon=True).start()


@pytest.fixture()
def app():
    app = App()
    app.dictate()
    app.let_go = False          # macOS keeps the microphone from here on
    app.controller.tick()
    assert app.first_line() == STUCK_LINE and app.offers() == [RESTART]
    yield app
    app.transcriber.may.set()


def test_a_dictation_is_finished_first_and_its_text_is_read_before_sayso_ends(app):
    app.click()
    assert app.first_line() == "Restarting…" and app.offers() == []
    time.sleep(0.3)
    assert app.happened == []                       # it waits for the dictation, however long
    app.transcriber.may.set()
    assert wait_until(lambda: "quit" in app.happened)
    # The old clipboard comes back in its own time. Ending Sayso puts it back at once, and the app
    # in front would paste that.
    assert app.happened == ["pasted Hello there.", "old clipboard", "helper", "stop", "quit"]
    assert app.parts["history"].records[-1]["status"] == "ok"


def test_it_waits_as_long_as_the_setting_says_for_the_app_to_read_the_text():
    """`inject.paste_delay_ms` can be longer than the time that comes on top."""
    app = App(delay_ms=int(1000 * restart.SETTLE_MARGIN_S) + 600)
    app.dictate()
    app.click()
    app.transcriber.may.set()
    assert wait_until(lambda: "quit" in app.happened, 5)
    assert app.happened == ["pasted Hello there.", "old clipboard", "helper", "stop", "quit"]


def lines_until_the_end(app) -> list[str]:
    """What the recording bar shows from a click on Restart Sayso during a dictation until Sayso
    ends."""
    bar, seen = bm.BarModel(), []

    def look() -> bool:
        view = bar.update(bm.read_input(app.controller), time.monotonic())
        if seen[-1:] != [view.label or view.state]:
            seen.append(view.label or view.state)
        return "stop" in app.happened

    app.dictate()
    app.click()
    look()
    app.transcriber.may.set()
    assert wait_until(look, 5)
    return seen


HOW = {"copied_no_field": {"focus": lambda: False},                 # no text field has the keyboard
       "copied_limited": {"allowed": lambda: access.LIMITED},       # macOS 27.3 refuses the paste
       "copied_not_allowed": {"allowed": lambda: access.MISSING}}


@pytest.mark.parametrize("code", ON_CLIPBOARD)
def test_copied_has_its_full_time_on_the_bar_before_sayso_ends(monkeypatch, code):
    """The person has to read there what to press, and Sayso's end takes the line along. The words
    stay on the clipboard."""
    monkeypatch.setattr(bm, "COPIED_HOLD_S", 0.8)           # longer than the wait for the clipboard
    monkeypatch.setattr(bm, "NO_SPEECH_HOLD_S", 0.1)
    app = App(**HOW[code])
    assert lines_until_the_end(app)[:2] == ["Transcribing…", "Copied. Press Command-V to paste"]
    assert app.line_was_up >= 0.8 + bm.APP_TICK_S
    assert app.state.outcome().code == code
    assert wait_until(lambda: "quit" in app.happened)
    assert app.happened[-3:] == ["helper", "stop", "quit"] and "old clipboard" not in app.happened
    assert app.clipboard.text == "Hello there."


@pytest.mark.parametrize("how, press_at, line", [
    ({"code": "copied_no_field"}, 0.3, "Copied. Press Command-V to paste"),
    ({"code": "copied_no_field"}, 0.0, "Copied. Press Command-V to paste"),
    ({"said": ""}, 0.3, "No speech detected"), ({"said": ""}, 0.0, "No speech detected")])
def test_a_press_while_sayso_restarts_takes_no_line_and_no_time_away(monkeypatch, how, press_at,
                                                                     line):
    """Somebody presses the shortcut again, right after the result or a moment later. The press is
    refused, and what there is to read stays for its full time: on the bar and in the menu."""
    monkeypatch.setattr(bm, "COPIED_HOLD_S", 1.0)
    monkeypatch.setattr(bm, "NO_SPEECH_HOLD_S", 1.0)
    app = App(**HOW.get(how.get("code"), {}))
    app.transcriber.text = how.get("said", "hello there")
    app.dictate()
    app.let_go = False
    app.controller.tick()
    app.click()
    bar, seen, times, first_lines = bm.BarModel(), [], [], []

    def look() -> bool:
        times.append(time.monotonic())
        view = bar.update(bm.read_input(app.controller), times[-1])
        seen.append(view.label or view.state)
        first_lines.append(app.first_line())
        return "stop" in app.happened

    look()
    app.transcriber.may.set()
    assert wait_until(lambda: app.state.result()[0].seq == 1)
    time.sleep(press_at)
    look()
    app.session.start_recording()
    assert app.parts["history"].records[-1]["code"] == "mic_stuck"
    assert wait_until(look, 5)
    runs = [label for label, _ in groupby(seen)]
    assert runs in (["Transcribing…", line], ["Transcribing…", line, bm.HIDDEN])
    up = [t for t, label in zip(times, seen, strict=True) if label == line]
    assert up[-1] - up[0] >= 1.0 - press_at - 0.2
    assert app.line_was_up >= 1.0 + bm.APP_TICK_S
    assert first_lines[0] == "Restarting…"
    assert (line + ("." if "code" in how else ". Nothing was pasted.")) in first_lines


@pytest.mark.parametrize("code", ON_CLIPBOARD)
def test_what_to_press_stands_in_the_menu_too_while_the_restart_waits_for_it(monkeypatch, code):
    """The recording bar can be turned off. The new Sayso says "Ready": this is the only place."""
    monkeypatch.setattr(bm, "COPIED_HOLD_S", 0.8)
    app = App(**HOW[code])
    app.dictate()
    app.let_go = False
    app.controller.tick()
    app.click()
    assert app.about_the_microphone() == ["Restarting…"]
    app.transcriber.may.set()
    assert wait_until(lambda: app.about_the_microphone() == ["Copied. Press Command-V to paste."])
    assert "helper" not in app.happened
    began = time.monotonic()
    assert wait_until(lambda: app.first_line() == "Restarting…", 5)
    assert time.monotonic() - began > 0.5
    assert wait_until(lambda: "quit" in app.happened)


def test_the_time_to_read_is_that_of_the_dictation_also_when_a_press_came_before_the_click(
        monkeypatch):
    now, slept = [100.0], []
    state = AppState("Fn", clock=lambda: now[0])
    state.ready()
    state.observe_record({"status": "ok", "refined": "Kal.", "code": "copied_no_field"})
    now[0] += 1
    for press in ({"status": "error", "code": "mic_stuck", "error": "-"},
                  {"status": "cancelled", "audio_s": 0.0}):
        state.observe_record(press)
    session = SimpleNamespace(recorder=SimpleNamespace(on_hold=False), stop_recording=lambda: None,
                              wait_idle=lambda timeout: True, injector=None)
    monkeypatch.setattr(restart, "time", SimpleNamespace(monotonic=lambda: now[0],
                                                         sleep=slept.append))
    lines = []
    monkeypatch.setattr(restart.time, "sleep",
                        lambda s: (slept.append(s), lines.append(state.snapshot().status_line)))
    state.restarting(True)
    assert restart.Restart(session, Config(), state, reopen=lambda: None).get_ready()
    assert sum(slept) == pytest.approx(3.2) and lines == ["Copied. Press Command-V to paste."]


@pytest.mark.parametrize("said, refined, line", [
    ("", "", "No speech detected"), ("um", "", "Nothing pasted")])
def test_a_line_that_nothing_was_pasted_has_its_time_too(monkeypatch, said, refined, line):
    monkeypatch.setattr(bm, "NO_SPEECH_HOLD_S", 0.8)
    app = App(refined=refined)
    app.transcriber.text = said
    assert lines_until_the_end(app)[:2] == ["Transcribing…", line]
    assert app.line_was_up >= 0.8 + bm.APP_TICK_S


@pytest.mark.parametrize("age, waits", [(0.0, 4.2), (3.0, 1.2), (4.2, 0.0), (60.0, 0.0)])
def test_the_time_to_read_a_line_counts_from_the_bars_next_look_on(monkeypatch, age, waits):
    """A line from right before the click has its full time too, and an old one holds nothing up."""
    now, slept = [100.0], []
    state = AppState("Fn", clock=lambda: now[0])
    state.observe_record({"status": "ok", "refined": "Kal.", "code": "copied_no_field"})
    now[0] += age
    session = SimpleNamespace(recorder=SimpleNamespace(on_hold=False), stop_recording=lambda: None,
                              wait_idle=lambda timeout: True, injector=None)
    monkeypatch.setattr(restart, "time", SimpleNamespace(monotonic=lambda: now[0],
                                                         sleep=slept.append))
    assert restart.Restart(session, Config(), state, reopen=lambda: None).get_ready()
    assert sum(slept) == pytest.approx(waits)


def test_a_recording_that_runs_when_the_click_comes_is_not_lost(app):
    app.transcriber.may.set()
    assert wait_until(lambda: app.session.state == "IDLE")
    app.let_go = True                               # it came through after all, right before
    app.happened.clear()
    app.talk()
    app.click()
    assert wait_until(lambda: "quit" in app.happened)
    assert app.happened == ["pasted Hello there.", "old clipboard", "helper", "stop", "quit"]


def test_nothing_is_recorded_while_sayso_restarts(app, monkeypatch):
    """Also not when macOS lets go of the microphone meanwhile: that recording would be lost."""
    may_end = threading.Event()
    stop = app.engine.stop
    monkeypatch.setattr(app.engine, "stop", lambda: (may_end.wait(5), stop()))
    app.click()
    app.let_go = True
    app.transcriber.may.set()
    assert wait_until(lambda: "helper" in app.happened)
    opened = len(app.streams)
    app.session.start_recording()
    assert len(app.streams) == opened and app.session.state == "IDLE"
    assert app.parts["history"].records[-1]["code"] == "mic_stuck"         # refused, and at once
    assert app.first_line() == "Restarting…" and app.offers() == []
    may_end.set()
    assert wait_until(lambda: "quit" in app.happened)


LOW_ON_MEMORY = "Your Mac is low on memory"


@pytest.mark.parametrize("history", ["on", "off"])
def test_a_dictation_that_fails_calls_the_restart_off(app, monkeypatch, history):
    """Its words are nowhere. Sayso says why, as after any other dictation, and stays: it would take
    the line along. The person can click again."""
    if history == "off":
        monkeypatch.setattr(app.parts["history"], "append", lambda rec: False)
    look = app.bar()
    app.transcriber.fails = MemoryError("out of memory")
    app.click()
    assert app.first_line() == "Restarting…" and look().state == bm.TRANSCRIBING
    app.transcriber.may.set()
    assert wait_until(lambda: app.session.state == "IDLE")
    shown = [look() for _ in range(100)]                    # twenty seconds
    lines = [v.label or v.state for v in shown]
    assert list(dict.fromkeys(lines)) == [LOW_ON_MEMORY, STUCK_LINE, bm.RESTING]
    assert lines.count(LOW_ON_MEMORY) >= bm.ATTENTION_HOLD_S / 0.2 - 1
    assert {v.action for v in shown if v.label == STUCK_LINE} == {"Restart Sayso"}
    assert app.about_the_microphone() == [STUCK_LINE, "Sayso can't hear you.", "Restart Sayso",
                                          LOW_ON_MEMORY]
    assert app.happened == [] and app.shell.events == []

    app.transcriber.fails, app.let_go = None, True          # and the shortcut works again
    app.talk()
    app.session.stop_recording()
    assert wait_until(lambda: "old clipboard" in app.happened)
    app.let_go = False
    app.controller.tick()
    app.click()
    assert wait_until(lambda: "quit" in app.happened)
    assert app.happened == ["pasted Hello there.", "old clipboard", "helper", "stop", "quit"]


def test_a_dictation_that_fails_is_said_also_when_the_shortcuts_listener_has_ended(app):
    app.transcriber.fails = MemoryError("out of memory")
    app.click()
    app.state.stopped()                 # by itself, while the restart waited
    app.transcriber.may.set()
    assert wait_until(lambda: app.first_line() == LOW_ON_MEMORY)
    time.sleep(0.2)
    assert app.happened == [] and app.state.snapshot().phase == "stopped"


@pytest.mark.parametrize("let_go", [True, False])
def test_a_dictation_that_is_too_unsure_to_paste_calls_the_restart_off_with_a_line(monkeypatch,
                                                                                   let_go):
    """Nothing was pasted, and the menu says so too: the recording bar can be turned off."""
    app = App()
    app.transcriber.unsure = True
    app.dictate()
    app.let_go = False
    app.controller.tick()
    look = app.bar()
    app.click()
    assert app.about_the_microphone() == ["Restarting…"]
    app.let_go = let_go                 # macOS may let go of the microphone while the restart waits
    app.controller.tick()
    app.transcriber.may.set()
    assert wait_until(lambda: app.session.state == "IDLE")
    assert app.parts["history"].records[-1]["status"] == "low_confidence"
    assert look().label == "Nothing pasted"
    line = "Sayso was not sure what you said. Nothing was pasted."
    if let_go:
        assert app.first_line() == line
    else:
        assert app.about_the_microphone() == [STUCK_LINE, "Sayso can't hear you.", "Restart Sayso",
                                              line]
    time.sleep(0.2)
    assert app.happened == [] and app.shell.events == [] and not app.recorder.on_hold


@pytest.mark.parametrize("how", ["error", "unsure"])
def test_a_click_right_after_a_dictation_failed_waits_for_a_person_who_knows_it(monkeypatch, how):
    """The open menu still says "being transcribed" when it fails, and the click comes a moment
    later. Sayso stays, and says why for its full time. The next click restarts."""
    app, now = App(), [100.0]
    app.state._clock = lambda: now[0]
    if how == "error":
        app.transcriber.fails = MemoryError("out of memory")
    else:
        app.transcriber.unsure = True
    app.dictate()
    app.let_go = False
    look = app.bar()
    app.transcriber.may.set()
    assert wait_until(lambda: app.session.state == "IDLE")
    line = LOW_ON_MEMORY if how == "error" else "Nothing pasted"
    assert look().label == line
    now[0] += 1.9
    app.click()
    shown = [look().label for _ in range(60)]
    held = (bm.ATTENTION_HOLD_S if how == "error" else bm.NO_SPEECH_HOLD_S) / 0.2
    assert held - 2 <= shown.count(line) <= held + 1 and shown[0] == line
    time.sleep(0.2)
    why = {"error": LOW_ON_MEMORY,
           "unsure": "Sayso was not sure what you said. Nothing was pasted."}[how]
    assert app.happened == [] and app.about_the_microphone()[-1] == why
    now[0] += 0.2
    app.click()
    assert wait_until(lambda: "quit" in app.happened)
    assert app.happened == ["helper", "stop", "quit"]


def test_a_second_click_restarts_without_a_dictation_that_never_ends(app, monkeypatch):
    """The person has waited as long as one can take, reads what the next click does and decides."""
    waits, wait_idle = [], app.session.wait_idle
    monkeypatch.setattr(app.session, "wait_idle", lambda s=None: waits.append(s) or wait_idle(s))
    monkeypatch.setattr(cli, "max_grace_s", lambda cfg: 0.2)
    app.click()
    assert wait_until(lambda: app.first_line() == STUCK_LINE)
    assert app.about_the_microphone() == [
        STUCK_LINE, "Sayso can't hear you. Your last dictation is still being transcribed.",
        "Click Restart Sayso again to restart without it.", "Restart Sayso"]
    assert app.happened == [] and waits == [0.2]
    app.click()
    assert wait_until(lambda: "quit" in app.happened)
    assert app.happened == ["helper", "stop", "quit"] and waits == [0.2]


def test_after_a_wait_in_vain_a_new_dictation_is_waited_for_again(app, monkeypatch):
    monkeypatch.setattr(cli, "max_grace_s", lambda cfg: 0.2)
    app.click()
    assert wait_until(lambda: app.first_line() == STUCK_LINE)
    app.transcriber.may.set()                       # it came to its end after all
    assert wait_until(lambda: "old clipboard" in app.happened)
    app.controller.tick()
    app.happened.clear()
    app.transcriber.may.clear()
    app.transcriber.began.clear()
    app.let_go = True
    app.dictate()
    app.let_go = False
    app.controller.tick()
    app.click()
    assert wait_until(lambda: app.first_line() == STUCK_LINE)
    time.sleep(0.1)
    assert app.happened == []


def test_a_dictation_that_takes_too_long_calls_the_restart_off(app, monkeypatch):
    """It gets the longest time that a dictation can take. If Sayso ended then, its words would be
    dropped without a line."""
    monkeypatch.setattr(cli, "max_grace_s", lambda cfg: 0.2)
    app.click()
    assert wait_until(lambda: app.first_line() == STUCK_LINE)
    assert app.happened == [] and app.shell.events == [] and not app.recorder.on_hold
    app.transcriber.may.set()
    assert wait_until(lambda: "old clipboard" in app.happened)
    app.click()
    assert wait_until(lambda: "quit" in app.happened)
    assert app.happened == ["pasted Hello there.", "old clipboard", "helper", "stop", "quit"]


def test_a_dictation_that_failed_before_the_click_holds_up_no_restart(app):
    app.transcriber.fails = MemoryError("out of memory")
    app.transcriber.may.set()
    assert wait_until(lambda: app.session.state == "IDLE")
    app.controller.tick()
    now = time.monotonic() + 2.1                    # the person had the time to read it
    app.state._clock = lambda: now
    app.click()
    assert wait_until(lambda: "quit" in app.happened)
    assert app.happened == ["helper", "stop", "quit"]


def test_who_chose_quit_sayso_meanwhile_gets_it_also_when_the_dictation_fails(app):
    app.transcriber.fails = MemoryError("out of memory")
    app.click()
    app.click(mm.ACT_QUIT)
    app.transcriber.may.set()
    assert wait_until(lambda: "quit" in app.happened)
    time.sleep(0.2)
    assert app.happened == ["stop", "quit"] and app.shell.events == ["quit"]


def test_a_press_that_still_waits_for_the_microphone_holds_up_no_restart(monkeypatch):
    """Nobody has been heard yet, so nothing is lost. And nothing is recorded any more."""
    monkeypatch.setattr(recorder, "STUCK_AFTER_S", 0.1)
    app = App()
    app.recorder.open_timeout = 5.0
    app.transcriber.may.set()
    app.talk()
    app.through.clear()
    app.session.stop_recording()
    assert wait_until(lambda: "old clipboard" in app.happened and not app.let_go)
    app.controller.tick()
    in_a_thread(app.session.start_recording)
    assert wait_until(lambda: app.recorder.is_recording)
    app.click()
    assert wait_until(lambda: "quit" in app.happened)
    assert app.happened == ["pasted Hello there.", "old clipboard", "helper", "stop", "quit"]
    app.through.set()
    assert wait_until(lambda: len(app.streams) == 2 and app.streams[1].closed)
    assert not app.recorder.is_recording


def test_a_click_opens_the_app_that_runs_once_it_has_ended(opener, sayso, packaged, tmp_path,
                                                           monkeypatch):
    """The click, the helper that Sayso really starts, and the end of the process, all together."""
    here = packaged(bundle(tmp_path))
    monkeypatch.setattr(os, "getpid", lambda: sayso.pid)
    app = App(real_helper=True)
    app.click()
    assert wait_until(lambda: "quit" in app.happened)
    time.sleep(1)       # longer than the helper's first pause
    assert opener.asked() == []
    end(sayso)
    assert ended_with(app.controller._restart._helper) == 0
    assert opener.asked() == [["-g", str(here)]]


def test_without_a_dictation_it_does_not_wait():
    app = App(with_session=False)
    app.click()
    assert wait_until(lambda: "quit" in app.happened, 2)
    assert app.happened == ["helper", "stop", "quit"]


def test_a_text_that_never_settles_holds_nothing_up_for_long(app, monkeypatch):
    monkeypatch.setattr(app.session.injector, "settled", lambda: False)
    app.transcriber.may.set()
    began = time.monotonic()
    app.click()
    assert wait_until(lambda: "quit" in app.happened, 5)
    assert 0.3 <= time.monotonic() - began < 3


def test_a_second_click_starts_nothing(app):
    app.click()
    app.click()
    app.transcriber.may.set()
    assert wait_until(lambda: "quit" in app.happened)
    app.click()
    time.sleep(0.2)
    assert app.happened.count("helper") == app.happened.count("stop") == 1


@pytest.mark.parametrize("when", ["during the dictation", "right before the end"])
def test_who_then_chooses_quit_sayso_wants_it_closed(app, when, monkeypatch):
    if when == "right before the end":
        app.transcriber.may.set()
        may_end = threading.Event()
        stop = app.engine.stop
        monkeypatch.setattr(app.engine, "stop", lambda: (may_end.wait(5), stop()))
        app.click()
        assert wait_until(lambda: "helper" in app.happened)
        app.click(mm.ACT_QUIT)
        assert app.happened[-1] == "helper stopped"
        may_end.set()
    else:
        app.click()
        app.click(mm.ACT_QUIT)
        app.transcriber.may.set()
    assert wait_until(lambda: "quit" in app.happened)
    time.sleep(0.6)
    assert app.happened.count("helper") == app.happened.count("helper stopped")


@pytest.mark.parametrize("fault", [restart.CannotRestart("no bundle"), OSError("no process")])
def test_a_restart_that_cannot_be_done_says_what_helps_and_changes_nothing(app, fault):
    def reopen():
        raise fault

    app.reopen, works = reopen, app.reopen
    app.transcriber.may.set()
    app.click()
    assert wait_until(lambda: ("alert", "Sayso", CANNOT) in app.shell.events)
    assert "stop" not in app.happened and "quit" not in app.happened
    assert app.first_line() == STUCK_LINE and app.offers() == [RESTART]
    app.let_go = True                       # macOS lets go after all: dictating works again
    app.controller.tick()
    assert app.first_line().startswith("Ready. ")
    app.talk()
    app.session.stop_recording()
    assert wait_until(lambda: app.happened.count("pasted Hello there.") == 2)
    app.reopen, app.let_go = works, False   # and another click tries again
    app.controller.tick()
    app.click()
    assert wait_until(lambda: "quit" in app.happened)


def test_no_thread_for_it_is_a_restart_that_cannot_be_done(app):
    def no_thread(fn):
        raise RuntimeError("can't start new thread")

    app.controller._run_async = no_thread
    app.click()
    assert app.shell.events == [("alert", "Sayso", CANNOT)] and app.offers() == [RESTART]


def test_a_press_that_opens_after_all_takes_the_message_back(monkeypatch):
    """A headset can be slow to end: Sayso has said by then that macOS keeps the microphone."""
    monkeypatch.setattr(recorder, "STUCK_AFTER_S", 0.1)
    app = App()
    look = app.bar()
    app.recorder.open_timeout = 5.0
    app.transcriber.may.set()
    app.talk()
    app.through.clear()
    app.session.stop_recording()
    assert wait_until(lambda: look().action == "Restart Sayso")
    assert app.first_line() == STUCK_LINE and app.offers() == [RESTART]

    in_a_thread(app.session.start_recording)
    assert wait_until(lambda: look().state == bm.LISTENING)
    app.through.set()
    assert wait_until(lambda: look() and app.first_line() == "Listening…")
    assert app.offers() == [] and app.state.snapshot().stuck is None
    # On a busy machine the line can come before the new microphone is open.
    assert wait_until(lambda: len(app.streams) == 2 and app.streams[1].started)
    app.streams[-1].feed(16000)
    app.session.stop_recording()
    assert wait_until(lambda: app.happened.count("pasted Hello there.") == 2
                      and app.session.state == "IDLE")
    after = [look() for _ in range(300)]                    # a minute
    assert {v.state for v in after} == {bm.PASTED, bm.RESTING} and after[-1].state == bm.RESTING
    assert app.first_line().startswith("Ready. ") and app.offers() == []


def test_sayso_never_restarts_by_itself(app):
    """However long the microphone is stuck and however often a press is refused."""
    app.transcriber.may.set()
    assert wait_until(lambda: app.session.state == "IDLE")
    for _ in range(300):
        app.controller.tick()
    for _ in range(5):
        app.session.start_recording()
    app.controller.tick()
    assert app.first_line() == STUCK_LINE
    assert not {"helper", "stop", "quit"} & set(app.happened)
    source = "".join(p.read_text(encoding="utf-8")
                     for p in Path(ctl.__file__).parent.rglob("*.py"))
    assert source.count(".restart()") == 1          # where a click is carried out
    [clicked] = [line for line in Path(ctl.__file__).read_text(encoding="utf-8").split("elif ")
                 if ".restart()" in line]
    assert clicked.startswith("action == mm.ACT_FIX_PREFIX + errors.ACTION_RESTART:")


def test_settings_history_and_a_half_finished_download_stay_as_they_were(app, tmp_path):
    from sayso import config

    home = Path(os.environ["HOME"])
    files = {config.DEFAULT_CONFIG_PATH: b"[refine]\nbackend = 'basic'\n",
             home / ".local/share/sayso/history.jsonl": '{"refined": "कल मिलते हैं"}\n'.encode(),
             home / ".local/share/sayso/models/ggml-medium.bin.part": bytes(range(256)) * 40}
    for file, content in files.items():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
        os.utime(file, (1_700_000_000, 1_700_000_000))
    app.transcriber.may.set()
    app.click()
    assert wait_until(lambda: "quit" in app.happened)
    for file, content in files.items():
        assert file.read_bytes() == content and file.stat().st_mtime == 1_700_000_000


@pytest.mark.parametrize("then", ["ends", "hangs too"])
def test_a_sayso_whose_microphone_hangs_in_macos_ends_and_opens_again(then, opener, tmp_path):
    """Everything but the windows: the real engine ends a real session whose stream never comes back
    from its end. `then`: what the process does when it is asked to end."""
    app = bundle(tmp_path / "मेरे ऐप")
    process = python("""
        import sys, threading, time
        from pathlib import Path
        from app_fakes import FakeLogin, FakePermissions, FakeShell, FakeSource
        from fakes import build
        from sayso import recorder
        from sayso.app import controller, restart
        from sayso.app.engine import Engine
        from sayso.app.state import AppState
        from sayso.config import Config
        from test_recorder import FakeStream

        restart.OPEN = (sys.argv[2], "-g")
        recorder._default_input_device = lambda: None
        recorder._refresh_portaudio_devices = lambda: None
        recorder.STUCK_AFTER_S = 0.5
        quit = threading.Event()
        streams = []

        class Stream(FakeStream):
            def __init__(self, rate, callback):
                super().__init__(callback, autofeed=160)
                streams.append(self)

            def stop(self):
                threading.Event().wait()

        class Shell(FakeShell):
            def quit(self):
                quit.set()

        state = AppState("Fn")
        engine = Engine(state, load_cfg=Config)
        session, _ = build(recorder=recorder.Recorder(16000, 10, stream_factory=Stream),
                           on_record=state.observe_record)
        engine.session = session
        c = controller.AppController(
            Shell(), state=state, engine=engine, permissions=FakePermissions(), login=FakeLogin(),
            load_cfg=Config, guide_seen=lambda: True, mark_guide_seen=lambda: None,
            model_source=lambda cfg: FakeSource(present=True),
            reopen=lambda: restart.Helper(Path(sys.argv[1])))
        state.ready()
        session.start_recording()
        streams[0].feed(16000)
        session.stop_recording()
        until = time.monotonic() + 10
        while not state.snapshot().stuck and time.monotonic() < until:
            c.tick()
            time.sleep(0.02)
        print(c.menu()[0].title, c.menu()[1].title, sep=". ", flush=True)
        c.handle("fix:restart")
        assert quit.wait(10)
        if sys.argv[3] == "hangs too":
            time.sleep(60)
        """, app, opener.command[0], then)
    out = process.communicate(timeout=40)[0].decode()
    assert out == f"{STUCK_LINE}. Sayso can't hear you. Your last dictation is safe.\n"
    assert process.returncode == 0
    assert wait_until(opener.asked) and opener.asked() == [["-g", str(app)]]


def test_the_trial_with_the_built_app_starts_nothing_on_a_persons_own_mac(tmp_path):
    """It would press keys there and open the microphone. It leaves nothing behind either."""
    pytest.importorskip("Quartz")
    app, temporary = bundle(tmp_path), tmp_path / "temporary"
    temporary.mkdir()
    program = app / "Contents" / "MacOS" / "Sayso"
    program.write_text(f"#!/bin/sh\ntouch '{tmp_path}/started'\n")
    program.chmod(0o755)
    env = {**os.environ, "HOME": str(tmp_path), "TMPDIR": str(temporary)}
    env.pop("GITHUB_ACTIONS", None)
    done = subprocess.run([sys.executable, str(TRIAL), str(app)], env=env, capture_output=True,
                          text=True, timeout=30, check=False)
    assert done.returncode == 1 and "--on-this-mac" in done.stderr
    assert not (tmp_path / "started").exists() and not list(temporary.iterdir())
