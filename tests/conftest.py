import http.server
import os
import shutil
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import traceback
import uuid
from pathlib import Path

import numpy as np
import pytest
from no_network import sitecustomize as network_guard

from sayso import cli, recorder
from sayso.app import restart

# No test reaches the network: a connection to another computer, or a name lookup for one, ends the
# test with a message that says what it tried. This starts here, so that it also holds while pytest
# reads the test files. The two variables hand it on to the Python processes that tests start. Those
# start in other folders, where PYTHONPATH=src would lead to no sayso or to another one: whole paths.
network_guard.install()
os.environ["PYTHONPATH"] = os.pathsep.join(os.path.abspath(path) for path in [
    str(Path(network_guard.__file__).parent), *os.environ.get("PYTHONPATH", "").split(os.pathsep)]
    if path)
os.environ[network_guard.RECORD] = str(Path(tempfile.gettempdir()) / f"sayso-tests-network-{uuid.uuid4()}.txt")
# A proxy on this Mac would take a request out, and the guard would only see 127.0.0.1. With "*"
# nobody reads the proxy in System Settings either. A test about proxies deletes no_proxy first.
for _name in [name for name in os.environ if name.lower().endswith("_proxy")]:
    del os.environ[_name]
os.environ["no_proxy"] = "*"

# No test opens the microphone: this stands in the place of the function that every Recorder gets it
# from, and of the class behind that function. From here on, so that it also holds while pytest
# reads the test files, in a fixture of a whole file and in a thread that outlives its test. A test
# that gets as far fails, also when its code caught the error, and says where the try came from.
# Three ways are not covered: sounddevice used without Sayso, a Python process that a test starts,
# and the rest of a test that has loaded sayso.recorder again.
NO_MICROPHONE = "A test tried to open the microphone. Give its Recorder a `stream_factory`."
_tried_the_microphone: list[str] = []


def _no_microphone(*args):
    _tried_the_microphone.append("".join(traceback.format_stack(limit=8)[:-1]))
    raise OSError(NO_MICROPHONE)


def _shut_the_microphone():
    """In both modules, when a test has loaded sayso.recorder again."""
    for module in {recorder, sys.modules.get("sayso.recorder", recorder)}:
        module._default_stream_factory = module._Microphone = _no_microphone


_shut_the_microphone()

# The real home, captured at import: before any fixture moves HOME. Only ever READ, to prove at the
# end of the session that nothing in the suite touched the data a real user keeps there. Tests get
# it with `from conftest import REAL_HOME` (pytest imports this file as the module `conftest`).
REAL_HOME = Path(os.path.expanduser("~"))
REAL_HF_HOME = REAL_HOME / ".cache" / "huggingface"
GUARDED_DIRS = (REAL_HOME / ".local" / "share" / "sayso", REAL_HOME / ".config" / "sayso")


def snapshot_real_data() -> dict[str, int]:
    """{relative path: size} of every file under the guarded dirs (no link is followed)."""
    seen: dict[str, int] = {}
    for root in GUARDED_DIRS:
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                path = Path(dirpath) / name
                try:
                    st = os.lstat(path)
                except OSError:
                    continue
                seen[str(path)] = st.st_size if stat.S_ISREG(st.st_mode) else 0
    return seen


def damage_between(before: dict[str, int], after: dict[str, int]) -> list[str]:
    """What a test run took away from the real data: a file that vanished, or a file that shrank.
    Growth and new files are a live `sayso run` doing its job and are not damage."""
    gone = [f"missing: {path}" for path in before if path not in after]
    shrunk = [f"shrank: {path} ({before[path]} -> {after[path]} bytes)"
              for path in before if path in after and after[path] < before[path]]
    return gone + shrunk


_REAL_BEFORE: dict[str, int] = {}


def pytest_sessionstart(session):
    _REAL_BEFORE.clear()
    _REAL_BEFORE.update(snapshot_real_data())


def pytest_sessionfinish(session, exitstatus):
    damage = damage_between(_REAL_BEFORE, snapshot_real_data())
    if damage:
        print("\n\nTHE TEST SUITE TOUCHED THE REAL DATA DIRECTORY (HOME is meant to be a temp dir "
              "for every test):\n  " + "\n  ".join(damage[:20]), flush=True)
        session.exitstatus = 1
    if _tried_the_microphone:   # after the last test: a fixture of a whole file, or a thread
        print(f"\n\n{NO_MICROPHONE}\n{_tried_the_microphone[0]}", flush=True)
        session.exitstatus = 1


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """A test that tried to reach the network fails, also when its code caught the error, or when it
    happened in a thread or in a child process."""
    report = yield
    tried = network_guard.tried()
    if tried and not report.failed:
        report.outcome, report.longrepr = "failed", tried
    elif tried and not (call.excinfo and call.excinfo.errisinstance(network_guard.NetworkBlocked)):
        report.sections.append(("Network", tried))   # it failed for another reason: say this too
    return report


@pytest.fixture(autouse=True)
def no_real_audio_devices(monkeypatch):
    """The recorder's default device probe talks to CoreAudio, and the refresh talks to PortAudio.
    Neither may run in the suite; tests that care pass their own fakes. Who got as far as the
    microphone since the test before fails here (_no_microphone). It is shut anew around every test:
    one that loads the module again, or leaves a stand-in behind, opens nothing for the next."""
    _shut_the_microphone()
    monkeypatch.setattr(recorder, "_default_input_device", lambda: None)
    monkeypatch.setattr(recorder, "_refresh_portaudio_devices", lambda: None)
    yield
    _shut_the_microphone()
    if _tried_the_microphone:
        first = _tried_the_microphone[0]
        _tried_the_microphone.clear()
        pytest.fail(f"{NO_MICROPHONE}\n{first}")


@pytest.fixture(autouse=True)
def no_microphone_is_stuck(monkeypatch):
    """sayso.recorder counts the ends of recordings for the whole process. A thread that a test left
    behind on purpose, in the end of a made-up stream, must not count in the next one."""
    monkeypatch.setattr(recorder, "_ending", {}, raising=False)
    monkeypatch.setattr(recorder, "_heard_at", float("-inf"), raising=False)


REAL_OPEN = restart.OPEN


@pytest.fixture(autouse=True)
def no_app_opens(monkeypatch):
    """Restart Sayso has a helper open the app (app/restart.py). A test that gets as far opens
    nothing; the ones about it have a stand-in of their own."""
    monkeypatch.setattr(restart, "OPEN", ("/usr/bin/false",))


@pytest.fixture(autouse=True)
def no_real_mic_grant_or_focus_probe(monkeypatch):
    """The microphone grant is read through AVFoundation, the focused field through
    Accessibility (once more after a paste, for the app it went to) and the front app through the
    window server. None may touch the Mac the suite runs on; all answer "unknown" here and the
    tests about them pass their own."""
    from sayso import inject, pasted_in, recorder
    monkeypatch.setattr(recorder, "mic_authorization", lambda: None)
    monkeypatch.setattr(inject, "focused_text_field", lambda allowed=None: None)
    monkeypatch.setattr(inject, "front_app_bundle_id", lambda: None)
    monkeypatch.setattr(pasted_in, "focused_element", lambda: None)
    monkeypatch.setattr(pasted_in, "running_app", lambda pid: None)
    monkeypatch.setattr(cli, "mic_authorization", lambda: None)
    monkeypatch.setattr(cli, "focused_text_field", lambda allowed=None: None)
    monkeypatch.setattr(cli, "front_app_bundle_id", lambda: None)


@pytest.fixture(autouse=True)
def no_real_text_field_or_held_keys(monkeypatch):
    """Use Original reads the focused text field through Accessibility (axfield) and the
    modifier keys held down (inject.held_modifiers). Neither may touch the Mac the suite runs on,
    and a key held while the suite runs must not change a result: there is no Accessibility
    here, and no key is held. The tests about them pass their own."""
    from sayso import axfield, inject
    from sayso.app import global_shortcut
    monkeypatch.setattr(axfield, "load_ax", lambda: None)
    monkeypatch.setattr(inject, "held_modifiers", lambda: 0)

    def no_hot_key():
        pytest.fail("a test reached the real Carbon hot key functions")   # not an Exception

    monkeypatch.setattr(global_shortcut, "_Carbon", no_hot_key)


@pytest.fixture(autouse=True)
def macos(monkeypatch):
    """The permission to paste has another name in macOS 27, and other rules from 27.3 on
    (sayso.access). The suite says the same on every Mac, so each test runs as on macOS 26.
    `macos(27, 3)` in a test: that version from there on, with made-up words for the question that
    came with it. Before 27.3 nobody may look for them."""
    from sayso import access

    def version(*number):
        def words():
            if number < (27, 3):
                pytest.fail("looked for a question of macOS 27.3 on an older one")
            return {"for which app": "for every app"}

        monkeypatch.setattr(access, "macos_version", lambda: number)
        monkeypatch.setattr(access, "_for_every_app", words)

    version(26, 0)
    return version


@pytest.fixture(autouse=True)
def default_backend_is_faster_whisper(monkeypatch):
    """`stt.backend = "auto"` would import pywhispercpp and read the CPU type of the machine the
    suite runs on. Tests get a fixed answer; the ones about the choice itself patch their own."""
    from sayso.stt import whispercpp
    monkeypatch.setattr(whispercpp, "default_backend_choice", lambda: ("whisper", ""))
    monkeypatch.setattr(whispercpp, "_FALLBACK_LOGGED", [])


@pytest.fixture(autouse=True)
def isolate_home(monkeypatch, tmp_path_factory, request):
    """Every test runs with HOME and the XDG dirs inside its own temp dir, so a command that
    resolves `~` (a default history path, `load_config()` with no path, `sayso wipe` with no
    --config) can only ever touch a throwaway. The real Hugging Face model cache is preserved by
    pointing HF_HOME at the real cache and fixing huggingface_hub's cache folder there, which
    Sayso's model lookup asks for (`whisper_local.hub_cache_dir`)."""
    home = tmp_path_factory.mktemp("home")   # beside tmp_path, so a test listing tmp_path is unaffected
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / ".cache"))
    monkeypatch.setenv("HF_HOME", str(REAL_HF_HOME))
    import huggingface_hub.constants
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(REAL_HF_HOME / "hub"))


@pytest.fixture
def locked_folder(tmp_path):
    """A folder Sayso may not open, as another person's home folder would be. Inside it, `hub`
    holds a made-up copy of the medium model in huggingface_hub's layout. It is opened again
    after the test, so it can be deleted. Root may open any folder, so these tests skip there."""
    if os.geteuid() == 0:
        pytest.skip("root may open any folder")
    folder = tmp_path / "locked"
    snapshot = folder / "hub" / "models--Systran--faster-whisper-medium" / "snapshots" / ("0" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"made up")
    folder.chmod(0)
    yield folder
    folder.chmod(0o700)


@pytest.fixture(autouse=True)
def no_force_exit(monkeypatch):
    """cmd_run arms an os._exit fallback for the real terminal. A live one inside the test
    session would hard-kill pytest three seconds later, so it is off by default; the tests that
    cover it patch it back themselves."""
    monkeypatch.setattr(cli, "force_exit_after", lambda seconds, code, **kw: None)


@pytest.fixture(autouse=True, scope="session")
def no_silent_end():
    """os._exit(0) inside a test ends the whole run without a summary, and the run counts as passed.
    Here it counts as failed."""
    real = os._exit
    os._exit = lambda code: real(code or 70)
    yield
    os._exit = real


@pytest.fixture(autouse=True)
def isolate_vocabulary_default(monkeypatch, tmp_path):
    """SttCfg.vocabulary_path defaults to the user's real, live
    ~/.config/sayso/vocabulary.txt, and `cmd_run` seeds that file on first run. Most
    `cli.main(["run", ...])` tests do not override the path, so without this a plain test run
    would create or write the user's real vocabulary file.

    Only that one default moves. The vocabulary default is patched so the file lives in the test's
    own temp dir; `isolate_home` moves HOME itself."""
    from sayso import config

    monkeypatch.setattr(config, "DEFAULT_VOCABULARY_PATH", tmp_path / "vocabulary.txt")


@pytest.fixture(autouse=True)
def isolate_config_default(monkeypatch, tmp_path):
    """`load_config(None, ...)` reads `config.DEFAULT_CONFIG_PATH` when no explicit path is
    given, and several tests (server app tests among them) call it exactly that way to get a
    Config with just their overrides applied. On this Mac that default path is a real, live
    ~/.config/sayso/config.toml, so without this the suite would pick up whatever is
    in it (a different stt.backend, a different refine.model, ...) and stop being hermetic.
    Pointing the default at a path in `tmp_path` that never exists makes `load_config(None)`
    fall through to pure code defaults plus whatever overrides the test passed."""
    from sayso import config

    monkeypatch.setattr(config, "DEFAULT_CONFIG_PATH", tmp_path / "config.toml")


@pytest.fixture(autouse=True)
def no_real_globe_key_probe(monkeypatch):
    """`doctor` reads the Mac's Globe key and macOS Dictation settings whenever the chord uses
    <fn>, which the default chord does. A test that leaves those probes out of its own probes
    would read the developer's own settings. The default probes answer "Do Nothing" and
    "Dictation off" here instead; the Globe tests inject their own values."""
    from sayso import doctor

    def fake_globe_key_usage():
        return 0

    def fake_dictation_enabled():
        return False

    monkeypatch.setitem(doctor.DEFAULT_PROBES, "globe_key_usage", fake_globe_key_usage)
    monkeypatch.setitem(doctor.DEFAULT_PROBES, "dictation_enabled", fake_dictation_enabled)


class SilentPlayer:
    """Stands in for System Sound Services: records what would have played, plays nothing."""

    def __init__(self):
        self.loaded, self.played = [], []

    def load(self, path):
        self.loaded.append(path)
        return True

    def __call__(self, path):
        self.played.append(path)


@pytest.fixture(autouse=True)
def no_real_sounds(monkeypatch):
    """A Sounds built without a player (`cli.build_session` with no sounds) would load the
    system sounds through AudioToolbox and play them. Nothing in the suite may make a sound or
    talk to CoreAudio, so the default player is a silent recorder. The tests about the real
    player pass their own fake libraries."""
    from sayso import sounds

    monkeypatch.setattr(sounds, "default_player", SilentPlayer)


@pytest.fixture
def tone_audio():
    """1.0 s of a 440 Hz tone at 16 kHz, float32 mono. Stands in for speech."""
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr


@pytest.fixture
def server_nobody_vouches_for(tmp_path):
    """A real https server on this Mac with a certificate made a moment ago. It gives `answer` to
    everything."""
    if not shutil.which("openssl"):
        pytest.skip("no openssl to make a certificate with")
    key, certificate = tmp_path / "key.pem", tmp_path / "certificate.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
                    "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost",
                    "-keyout", str(key), "-out", str(certificate)], check=True, capture_output=True)

    class Handler(http.server.BaseHTTPRequestHandler):
        def _give(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200)
            self.send_header("Content-Length", str(len(server.answer)))
            self.end_headers()
            self.wfile.write(server.answer)

        do_GET = do_POST = _give

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.answer = b"{}"
    server.address, server.certificate = f"https://localhost:{server.server_address[1]}", str(certificate)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    server.handle_error = lambda request, address: None   # a client that hangs up is the point
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture(params=["wiped twice", "deleted by hand"])
def wipe_with_no_history_left(request, tmp_path):
    """`sayso wipe` when the disk has nothing to delete and the running app still has a text in
    memory. `say` dictates, `turn` switches history on or off."""
    def run(history, say, turn):
        config = tmp_path / "wipe.toml"
        config.write_text(f'[history]\npath = "{history.path}"\n', encoding="utf-8")
        wipe = ["wipe", "--yes", "--config", str(config)]
        say()
        if request.param == "wiped twice":
            assert cli.main(wipe) == 0
            turn(False)
            say()
        else:
            turn(False)
            history.path.unlink()
        assert not history.path.exists()
        assert cli.main(wipe) == 0
    return run
