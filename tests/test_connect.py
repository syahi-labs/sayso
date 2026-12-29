"""A speech server on this Mac is never reached through a web proxy, cannot send Sayso on to another
address, and doctor says so (#74).

Nothing leaves the Mac in here. `socket.create_connection` is replaced, and each test looks at the
addresses Sayso wanted to reach: the server itself, or the made-up proxy in front of it.
"""
import ast
import contextlib
import dataclasses
import os
import re
import socket
import ssl
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import certifi
import pytest

from sayso import connect, doctor
from sayso.app import report
from sayso.config import load_config
from sayso.refine.openai_refiner import OpenAIRefiner
from sayso.stt.remote import RemoteTranscriber, _default_get, _default_post, _Upload

PROXY = ("proxy.example.com", 3128)
PROXY_URL = "http://proxy.example.com:3128"
ON_THIS_MAC = ("127.0.0.1", 8765)
LIMIT_S = 2.25


# ---- what reaches the speech server ----------------------------------------------------------

def send_the_audio(server):
    """stt/remote.py: the recording of a dictation."""
    with pytest.raises(OSError):
        _default_post(f"{server}/v1/audio/transcriptions", b"RIFF", "audio/wav", LIMIT_S)


def send_a_recording_of_the_history(server):
    """The same place, for Transcribe Again: a request that can be ended."""
    with pytest.raises(OSError):
        _default_post(f"{server}/v1/audio/transcriptions", _Upload(b"RIFF", lambda: False),
                      "audio/wav", LIMIT_S)


def ask_the_speech_server_if_it_is_ready(server):
    """stt/remote.py: `/health`, also for doctor and Check Setup."""
    with pytest.raises(OSError):
        _default_get(f"{server}/health", LIMIT_S)


every_way = pytest.mark.parametrize("ask", [
    send_the_audio, send_a_recording_of_the_history, ask_the_speech_server_if_it_is_ready])


# ---- the made-up proxy, and the address that was wanted first -------------------------------

@pytest.fixture
def no_proxy_set(monkeypatch):
    """No proxy from the machine that runs the tests, in either place where one can be set."""
    for name in [name for name in os.environ if name.lower().endswith("_proxy")]:
        monkeypatch.delenv(name)
    if sys.platform == "darwin":
        monkeypatch.setattr(urllib.request, "getproxies_macosx_sysconf", lambda: {})
        monkeypatch.setattr(urllib.request, "proxy_bypass_macosx_sysconf", lambda host: False)
    monkeypatch.setattr(urllib.request, "_opener", None)   # urllib keeps the first proxies it saw


@pytest.fixture(params=["environment", pytest.param("system settings", marks=pytest.mark.skipif(
    sys.platform != "darwin", reason="only macOS has them"))])
def proxy(request, no_proxy_set, monkeypatch):
    if request.param == "environment":
        monkeypatch.setenv("http_proxy", PROXY_URL)
        monkeypatch.setenv("https_proxy", PROXY_URL)
    else:
        monkeypatch.setattr(urllib.request, "getproxies_macosx_sysconf",
                            lambda: {"http": PROXY_URL, "https": PROXY_URL})


@pytest.fixture
def limits():
    """The time limit of each address in `wanted`."""
    return []


@pytest.fixture
def wanted(monkeypatch, limits):
    addresses = []

    def refuse(address, timeout=None, *args, **kwargs):
        addresses.append(address[:2])
        limits.append(timeout)
        raise ConnectionRefusedError("no test connects")

    monkeypatch.setattr(socket, "create_connection", refuse)
    return addresses


# ---- the rule --------------------------------------------------------------------------------

@every_way
def test_a_server_on_this_mac_is_reached_without_the_proxy(ask, proxy, wanted):
    ask("http://127.0.0.1:8765")
    assert wanted == [ON_THIS_MAC]


@every_way
@pytest.mark.parametrize("server", ["http://server.example.com:8080", "https://server.example.com"])
def test_a_server_on_another_machine_is_reached_through_the_proxy_as_before(ask, server, proxy,
                                                                            wanted):
    ask(server)
    assert wanted == [PROXY]


@every_way
def test_without_a_proxy_both_are_reached_as_before(ask, no_proxy_set, wanted):
    ask("http://127.0.0.1:8765")
    ask("http://server.example.com:8080")
    assert wanted == [ON_THIS_MAC, ("server.example.com", 8080)]


@every_way
@pytest.mark.parametrize("server", ["http://127.0.0.1:8765", "http://server.example.com:8080"])
def test_every_request_keeps_its_time_limit(ask, server, no_proxy_set, wanted, limits):
    """Without one, a server that takes the audio and never answers holds up the paste for good."""
    ask(server)
    assert limits == [LIMIT_S]


def test_hanging_up_never_sends_a_block_without_its_encryption(monkeypatch):
    """Another thread is sending the recording at that moment. ssl's own shutdown would let it."""
    ours, theirs = socket.socketpair()
    line = ssl.create_default_context().wrap_socket(ours, server_hostname="localhost",
                                                    do_handshake_on_connect=False)
    line.settimeout(0.2), theirs.settimeout(0.2)
    real, got = socket.socket.shutdown, b""

    def shutdown(sock, how):
        with contextlib.suppress(OSError):
            line.send(b"a block of the recording")
        real(sock, how)

    with monkeypatch.context() as m:
        m.setattr(socket.socket, "shutdown", shutdown, raising=False)
        connect.hang_up(line)
    while more := theirs.recv(4096):   # to the end of the line
        got += more
    line.close(), theirs.close()
    assert b"recording" not in got


def test_hanging_up_on_somebody_who_is_gone_already_is_no_error():
    """It would hide why the request ended: "error" in the history instead of "timeout"."""
    ours, theirs = socket.socketpair()
    theirs.close(), ours.close()
    connect.hang_up(ours)
    with socket.socket() as never_connected:
        connect.hang_up(never_connected)


# What opens a connection: these libraries, and these functions of urllib.
LIBRARIES = re.compile(r"(aiohttp|http\.client|httpx|ollama|pycurl|requests|socket|urllib3)(\.|$)")
FUNCTIONS = {"urlopen", "urlretrieve", "build_opener", "URLopener", "FancyURLopener"}


def what_opens_a_connection(source: str) -> set[str]:
    """What one file takes from them, whatever way it imports it."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names = [f"{node.module}.{a.name}" for a in node.names]
        else:
            names = []
            found |= {getattr(node, "attr", ""), getattr(node, "id", "")} & FUNCTIONS
        for name in names:
            library = LIBRARIES.match(name)
            found |= {library[1]} if library else {name.split(".")[-1]} & FUNCTIONS
    return found


def test_only_these_files_open_a_connection():
    """A new place that reaches a server from the settings does it through connect.py. This cannot
    see a program that Sayso starts, such as curl."""
    source = Path(connect.__file__).parent
    found = {file.relative_to(source).as_posix():
             what_opens_a_connection(file.read_text(encoding="utf-8"))
             for file in source.rglob("*.py")}
    assert {file: what for file, what in found.items() if what} == {
        "connect.py": {"build_opener", "socket"},   # the socket only to end a connection
        "refine/openai_refiner.py": {"http.client"},   # never uses a proxy
        "stt/models.py": {"build_opener"},   # downloads, always from another machine
    }


@pytest.mark.parametrize("line", [
    "from ollama import Client", "import ollama as o", "from httpx import post", "import requests",
    "from http import client", "from urllib.request import urlopen as get",
    "import urllib.request as r\nr.urlretrieve(address)",
    "from urllib import request\nrequest.build_opener()",
])
def test_another_way_to_open_a_connection_is_seen(line):
    assert what_opens_a_connection(line)


# ---- a server that sends the request on to another address ----------------------------------

@pytest.fixture
def sends_on(no_proxy_set, monkeypatch):
    """A real server on this Mac that sends every request on to `sends_on.to`, with the status
    `sends_on.code`. Only at /there it says yes. No other server can be reached."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _serve(self):
            sends_on.bodies.append(
                self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            self.send_response(200 if self.path == "/there" else sends_on.code)
            self.send_header("Location", sends_on.to)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST = _serve

    sends_on = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    sends_on.daemon_threads = True
    sends_on.port, sends_on.wanted = sends_on.server_address[1], []
    sends_on.bodies = []
    connects = socket.create_connection

    def record(address, *args, **kwargs):
        sends_on.wanted.append(address[:2])
        if address[1] != sends_on.port:
            raise ConnectionRefusedError("no test connects to another machine")
        return connects(("127.0.0.1", sends_on.port), *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", record)
    threading.Thread(target=sends_on.serve_forever, kwargs={"poll_interval": 0.02},
                     daemon=True).start()
    yield sends_on
    sends_on.shutdown()
    sends_on.server_close()


@every_way
@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("to", ["http://server.example.com/there", "/there"])
def test_a_server_on_this_mac_is_not_followed_to_another_address(ask, code, to, sends_on):
    sends_on.code, sends_on.to = code, to
    ask(f"http://127.0.0.1:{sends_on.port}")
    assert sends_on.wanted == [("127.0.0.1", sends_on.port)]


@pytest.fixture
def no_tls(monkeypatch):
    """https to the made-up server: the same stand-in, spoken to without encryption."""
    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", lambda self, sock, *args, **kwargs: sock)


@every_way
@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("to", ["http://other.example.com/there", "HTTP://other.example.com/there",
                                "http://127.0.0.1/there"])
def test_an_https_server_cannot_send_sayso_on_to_plain_http(ask, code, to, sends_on, no_tls):
    sends_on.code, sends_on.to = code, to
    ask(f"https://server.example.com:{sends_on.port}")
    assert sends_on.wanted == [("server.example.com", sends_on.port)]


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_an_https_server_is_still_followed_to_another_https_address(code, sends_on, no_tls):
    sends_on.code, sends_on.to = code, "https://other.example.com/there"
    ask_the_speech_server_if_it_is_ready(f"https://server.example.com:{sends_on.port}")
    assert sends_on.wanted == [("server.example.com", sends_on.port), ("other.example.com", 443)]


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_the_recording_is_never_sent_on_to_a_second_address(code, sends_on, no_tls):
    """A redirect of the upload is followed without the recording, or not at all."""
    sends_on.code, sends_on.to = code, f"https://server.example.com:{sends_on.port}/there"
    server = f"https://server.example.com:{sends_on.port}"
    try:
        _default_post(f"{server}/v1/audio/transcriptions", b"RIFF", "audio/wav", LIMIT_S)
    except OSError:
        pass
    assert sends_on.bodies[0] == b"RIFF" and set(sends_on.bodies[1:]) <= {b""}


# ---- a server that redirects is running, so nobody is told to start it ----------------------

redirects = pytest.mark.parametrize("code", [301, 302, 303, 307, 308])


def the_check_about(name, settings):
    """doctor's check of that name, with its real question to the server, and the line that Check
    Setup makes of it."""
    cfg = load_config(None, settings)
    real = {probe: doctor.DEFAULT_PROBES[probe]
            for probe in ("openai_models", "remote_health", "paste_keycode")}
    probes = {**dict.fromkeys(doctor.DEFAULT_PROBES, lambda *args: None), **real,
              "free_ram_gb": lambda: 8.0, "input_devices": lambda: ["Made-up Microphone"],
              "backend_choice": lambda cfg: (cfg.stt.backend, "")}
    check = next(c for c in doctor.run_checks(cfg, probes) if c.name == name)
    [line] = report.format_report([check], cfg)
    return check, (line.status, line.text)


@redirects
@pytest.mark.parametrize("settings,name,fix,in_check_setup", [
    ({"refine.backend": "openai", "refine.base_url": "http://127.0.0.1:PORT/v1",
      "refine.model": "m"}, "refiner_server", "put that address into refine.base_url",
     "Your server sends Sayso on to another address. Put that address in your settings."),
    ({"stt.backend": "remote", "stt.remote_url": "http://127.0.0.1:PORT"}, "remote_stt",
     "let the server answer at /health itself, or put its new address into stt.remote_url",
     "Your speech server sends Sayso on to another address, so Sayso cannot tell whether it is "
     "ready. If the server has moved, enter its new address in Settings."),
])
def test_doctor_and_check_setup_name_a_redirect(settings, name, fix, in_check_setup, code, sends_on):
    sends_on.code, sends_on.to = code, "http://server.example.com/there"
    check, line = the_check_about(name, {key: value.replace("PORT", str(sends_on.port))
                                         for key, value in settings.items()})
    assert not check.ok and check.detail.endswith(": redirects to another address")
    assert check.fix == fix
    assert line == (report.ATTENTION, in_check_setup)


@redirects
@pytest.mark.parametrize("client", [
    lambda server: OpenAIRefiner("m", f"{server}/v1", LIMIT_S),
    lambda server: RemoteTranscriber(server, LIMIT_S, "", 1),
])
def test_the_warm_up_names_a_redirect(client, code, sends_on):
    sends_on.code, sends_on.to = code, "http://server.example.com/there"
    client = client(f"http://127.0.0.1:{sends_on.port}")
    client.warmup()
    assert client.last_warmup_error == "redirects to another address"


# ---- so is one whose certificate cannot be verified -----------------------------------------

@pytest.fixture
def untrusted(server_nobody_vouches_for, no_proxy_set, monkeypatch):
    """That server, and `vouch_for` makes this Mac trust it."""
    server = server_nobody_vouches_for
    server.answer = b'{"ok": true, "ready": true, "data": [{"id": "m"}]}'
    # From Python 3.12 on, an opener keeps the list that was named when it was made, and Sayso
    # makes the one for this Mac only once. So make it anew each time.
    monkeypatch.setattr(connect, "_straight", connect._straight.__wrapped__)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    server.vouch_for = lambda: monkeypatch.setenv("SSL_CERT_FILE", server.certificate)
    return server


@pytest.mark.parametrize("settings,name,in_check_setup", [
    ({"refine.backend": "openai", "refine.base_url": "SERVER/v1", "refine.model": "m"},
     "refiner_server",
     "The certificate of your server could not be verified, so Sayso sends it nothing. It needs a "
     "valid certificate for this address from a public authority."),
    ({"stt.backend": "remote", "stt.remote_url": "SERVER"}, "remote_stt",
     "The certificate of your speech server could not be verified, so Sayso sends it nothing. It "
     "needs a valid certificate for this address from a public authority."),
])
def test_doctor_and_check_setup_name_a_certificate_that_cannot_be_verified(
        settings, name, in_check_setup, untrusted):
    settings = {key: value.replace("SERVER", untrusted.address) for key, value in settings.items()}
    check, line = the_check_about(name, settings)
    assert not check.ok
    assert check.detail.endswith(": the certificate of the server could not be verified")
    assert check.fix == ("the server needs a valid certificate for this address from a public "
                         "authority; in the terminal, SSL_CERT_FILE can name a list with your own "
                         "authority in it (it replaces the usual list, so keep the others)")
    assert line == (report.ATTENTION, in_check_setup)
    untrusted.vouch_for()
    assert the_check_about(name, settings)[0].ok


@pytest.mark.parametrize("client", [
    lambda server: OpenAIRefiner("m", f"{server}/v1", LIMIT_S),
    lambda server: RemoteTranscriber(server, LIMIT_S, "", 1),
])
def test_the_warm_up_names_a_certificate_that_cannot_be_verified(client, untrusted):
    client = client(untrusted.address)
    client.warmup()
    assert client.last_warmup_error == "the certificate of the server could not be verified"
    untrusted.vouch_for()
    client.warmup()
    assert client.last_warmup_error == ""


@pytest.mark.parametrize("error", [
    ConnectionRefusedError(), urllib.error.HTTPError("https://server.example.com", 404, "", {}, None),
    urllib.error.URLError(ssl.SSLError("another version of TLS")),
])
def test_every_other_failure_keeps_its_name(error):
    assert connect.why_failed(error, type(error).__name__) == type(error).__name__


@pytest.mark.parametrize("client,name", [
    (lambda server: OpenAIRefiner("m", f"{server}/v1", LIMIT_S), "unreachable"),
    (lambda server: RemoteTranscriber(server, LIMIT_S, "", 1), "URLError"),
])
def test_a_server_that_speaks_only_http_is_not_called_a_certificate_fault(client, name, sends_on):
    client = client(f"https://127.0.0.1:{sends_on.port}")
    client.warmup()
    assert client.last_warmup_error == name


# ---- doctor says "only to this Mac" for exactly the addresses that no proxy sees ------------

ONLY_HERE = "remote host: none: Sayso sends only to a server on this Mac;"


def privacy_with_a_speech_server(url):
    """Built by hand: the settings do not load with plain http to some of these (#23), and what
    reaches a server must still agree with doctor about each."""
    cfg = load_config(None, {"stt.backend": "remote"})
    return doctor.privacy_detail(dataclasses.replace(
        cfg, stt=dataclasses.replace(cfg.stt, remote_url=url)))


@pytest.mark.parametrize("address,host", [
    ("http://box.example.com:8765/x", "box.example.com"),
    ("HTTP://Box.example.com", "box.example.com"),
    ("box.example.com:8765", "box.example.com"),
    (" //box.example.com:8765 ", "box.example.com"),
    ("box.example.com//x.localhost", "box.example.com"),
    ("box.example.com/http://x.localhost", "box.example.com"),
    # these cannot be read
    ("http:///x.localhost", "http:///x.localhost"),
    ("[x.localhost", "[x.localhost"),
])
def test_the_host_is_read_from_its_place_in_the_address(address, host):
    assert connect.hostname_of(address) == host
    assert not connect.is_this_mac(host)


@pytest.mark.parametrize("url,first", [
    ("http://127.0.0.1:8765", ("127.0.0.1", 8765)),
    ("http://127.0.0.2:8765", ("127.0.0.2", 8765)),
    ("http://localhost:8765", ("localhost", 8765)),
    ("http://LOCALHOST:8765", ("LOCALHOST", 8765)),
    ("http://localhost", ("localhost", 80)),
    ("https://localhost", ("localhost", 443)),
    ("http://speech.localhost:8765", ("speech.localhost", 8765)),
    ("http://0.0.0.0:8765", ("0.0.0.0", 8765)),
    ("https://[::1]:8443/x", ("::1", 8443)),
])
def test_a_speech_server_where_doctor_says_only_to_this_mac(url, first, proxy, wanted):
    assert privacy_with_a_speech_server(url).startswith(ONLY_HERE)
    send_the_audio(url)
    ask_the_speech_server_if_it_is_ready(url)
    assert wanted == [first, first]


@pytest.mark.parametrize("url", ["http://192.0.2.7:8765", "https://api.example.com",
                                 "http://localhost.example.com:8765", "http://notlocalhost",
                                 "http://[2001:db8::7]:8765"])
def test_a_speech_server_where_doctor_names_another_machine(url, proxy, wanted):
    assert not privacy_with_a_speech_server(url).startswith(ONLY_HERE)
    send_the_audio(url)
    ask_the_speech_server_if_it_is_ready(url)
    assert wanted == [PROXY, PROXY]
