"""A server on this Mac is never reached through a web proxy, cannot send Sayso on to another
address, and doctor says so (#74).

Nothing leaves the Mac in here. `socket.create_connection` is replaced, and each test looks at the
addresses Sayso wanted to reach: the server itself, or the made-up proxy in front of it.
"""
import ast
import os
import re
import socket
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from sayso import connect, doctor
from sayso.config import load_config
from sayso.refine.gpu_yield import PS_TIMEOUT_S, default_ps_fetcher
from sayso.refine.ollama_refiner import OllamaRefiner
from sayso.stt.remote import _default_get, _default_post

PROXY = ("proxy.example.com", 3128)
PROXY_URL = "http://proxy.example.com:3128"
OLLAMA = ("127.0.0.1", 11434)
WORDS = "please tell everyone that we meet on monday at nine"
LIMIT_S = 2.25   # the time limit for the places below that are given one


# ---- the places that reach a server from the settings ---------------------------------------

def clean_up_with_ollama(server):
    """refine/ollama_refiner.py: the words of a dictation."""
    refiner = OllamaRefiner("m", server, LIMIT_S, "10m", yield_to_gpu_work=False)
    assert refiner.refine(WORDS, "clean").used_fallback


def doctor_lists_the_models(server):
    """doctor.py: which models Ollama has."""
    from ollama import ResponseError

    with pytest.raises((OSError, ResponseError)):
        doctor._ollama_models(server)


def ask_which_models_are_loaded(server):
    """refine/gpu_yield.py: before each clean-up."""
    with pytest.raises(OSError):
        default_ps_fetcher(server)()


def send_the_audio(server):
    """stt/remote.py: the recording of a dictation."""
    with pytest.raises(OSError):
        _default_post(f"{server}/v1/audio/transcriptions", b"RIFF", "audio/wav", LIMIT_S)


def ask_the_speech_server_if_it_is_ready(server):
    """stt/remote.py: `/health`, also for doctor and Check Setup."""
    with pytest.raises(OSError):
        _default_get(f"{server}/health", LIMIT_S)


every_place = pytest.mark.parametrize("ask", [
    clean_up_with_ollama, doctor_lists_the_models, ask_which_models_are_loaded, send_the_audio,
    ask_the_speech_server_if_it_is_ready])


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

@every_place
def test_a_server_on_this_mac_is_reached_without_the_proxy(ask, proxy, wanted):
    ask("http://127.0.0.1:11434")
    assert wanted == [OLLAMA]


@every_place
@pytest.mark.parametrize("server", ["http://server.example.com:8080", "https://server.example.com"])
def test_a_server_on_another_machine_is_reached_through_the_proxy_as_before(ask, server, proxy,
                                                                            wanted):
    ask(server)
    assert wanted == [PROXY]


@every_place
def test_without_a_proxy_both_are_reached_as_before(ask, no_proxy_set, wanted):
    ask("http://127.0.0.1:11434")
    ask("http://server.example.com:8080")
    assert wanted == [OLLAMA, ("server.example.com", 8080)]


@pytest.mark.parametrize("ask,limit_s", [
    (clean_up_with_ollama, LIMIT_S), (doctor_lists_the_models, 3),
    (ask_which_models_are_loaded, PS_TIMEOUT_S), (send_the_audio, LIMIT_S),
    (ask_the_speech_server_if_it_is_ready, LIMIT_S)])
@pytest.mark.parametrize("server", ["http://127.0.0.1:11434", "http://server.example.com:8080"])
def test_every_request_keeps_its_time_limit(ask, limit_s, server, no_proxy_set, wanted, limits):
    """Without one, a server that takes the audio and never answers holds up the paste for good."""
    ask(server)
    assert limits == [limit_s]


def test_the_variable_for_every_kind_of_address_is_not_used_for_this_mac_either(
        no_proxy_set, monkeypatch, wanted):
    """`all_proxy`: httpx takes it, urllib does not know it."""
    monkeypatch.setenv("all_proxy", PROXY_URL)
    clean_up_with_ollama("http://127.0.0.1:11434")
    clean_up_with_ollama("http://server.example.com:8080")
    assert wanted == [OLLAMA, PROXY]


def test_a_certificate_file_named_in_the_environment_still_counts(proxy, monkeypatch, tmp_path):
    """A server on https://localhost may need one, so the proxy has to be left out in a way that
    does not leave this out as well (httpx: `trust_env=False` does)."""
    import ollama  # noqa: F401 - makes a client of its own when it is first imported

    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))
    with pytest.raises(FileNotFoundError):
        doctor._ollama_models("https://localhost:11434")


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
        "connect.py": {"ollama", "urlopen", "build_opener"},
        "refine/openai_refiner.py": {"http.client", "socket"},   # never uses a proxy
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
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(200 if self.path == "/there" else sends_on.code)
            self.send_header("Location", sends_on.to)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST = _serve

    sends_on = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    sends_on.daemon_threads = True
    sends_on.port, sends_on.wanted = sends_on.server_address[1], []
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


@every_place
@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("to", ["http://server.example.com/there", "/there"])
def test_a_server_on_this_mac_is_not_followed_to_another_address(ask, code, to, sends_on):
    """After a 307 or 308 Ollama's client would send the words again, to a machine that doctor
    does not know of."""
    sends_on.code, sends_on.to = code, to
    ask(f"http://127.0.0.1:{sends_on.port}")
    assert sends_on.wanted == [("127.0.0.1", sends_on.port)]


@pytest.mark.parametrize("ask", [clean_up_with_ollama, ask_the_speech_server_if_it_is_ready])
def test_a_server_on_another_machine_is_followed_as_before(ask, sends_on):
    sends_on.code, sends_on.to = 307, "http://other.example.com/there"
    ask(f"http://server.example.com:{sends_on.port}")
    assert sends_on.wanted == [("server.example.com", sends_on.port), ("other.example.com", 80)]


# ---- doctor says "local only" for exactly the addresses that no proxy sees ------------------

LOCAL_ONLY = "remote host: none: local only;"


def privacy_with_ollama(host):
    return doctor.privacy_detail(load_config(None, {"refine.backend": "ollama",
                                                    "refine.host": host}))


def privacy_with_a_speech_server(url):
    return doctor.privacy_detail(load_config(None, {"stt.backend": "remote",
                                                    "stt.remote_url": url}))


@pytest.mark.parametrize("host,first", [
    ("127.0.0.1:11434", OLLAMA),
    ("http://127.0.0.2:11434", ("127.0.0.2", 11434)),
    ("LOCALHOST:11434", ("localhost", 11434)),
    ("http://localhost", ("localhost", 80)),
    ("https://localhost", ("localhost", 443)),
    ("[::1]:11434", ("::1", 11434)),
    ("0.0.0.0:11434", ("0.0.0.0", 11434)),
    ("http://ollama.localhost:11434", ("ollama.localhost", 11434)),
    ("", OLLAMA),
])
def test_ollama_where_doctor_says_local_only(host, first, proxy, wanted):
    assert privacy_with_ollama(host).startswith(LOCAL_ONLY)
    clean_up_with_ollama(host)
    doctor_lists_the_models(host)
    assert wanted == [first, first]


@pytest.mark.parametrize("host", ["192.0.2.7:11434", "http://box.example.com:11434",
                                  "http://localhost.example.com:11434", "http://notlocalhost",
                                  "[2001:db8::7]:11434", "server.example.com//x.localhost"])
def test_ollama_where_doctor_names_another_machine(host, proxy, wanted):
    assert not privacy_with_ollama(host).startswith(LOCAL_ONLY)
    clean_up_with_ollama(host)
    doctor_lists_the_models(host)
    assert wanted == [PROXY, PROXY]


@pytest.mark.parametrize("address,host", [
    ("http://box.example.com:11434/x", "box.example.com"),
    ("HTTP://Box.example.com", "box.example.com"),
    ("box.example.com:11434", "box.example.com"),
    (" //box.example.com:11434 ", "box.example.com"),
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
    ("http://localhost:8765", ("localhost", 8765)),
    ("http://0.0.0.0:8765", ("0.0.0.0", 8765)),
    ("https://[::1]:8443/x", ("::1", 8443)),
])
def test_a_speech_server_where_doctor_says_local_only(url, first, proxy, wanted):
    assert privacy_with_a_speech_server(url).startswith(LOCAL_ONLY)
    send_the_audio(url)
    ask_the_speech_server_if_it_is_ready(url)
    assert wanted == [first, first]


@pytest.mark.parametrize("url", ["http://192.0.2.7:8765", "https://api.example.com"])
def test_a_speech_server_where_doctor_names_another_machine(url, proxy, wanted):
    assert not privacy_with_a_speech_server(url).startswith(LOCAL_ONLY)
    send_the_audio(url)
    ask_the_speech_server_if_it_is_ready(url)
    assert wanted == [PROXY, PROXY]


@pytest.mark.parametrize("empty", ["", "  "])
def test_an_empty_ollama_address_is_this_mac_whatever_the_environment_says(empty, no_proxy_set,
                                                                           monkeypatch, wanted):
    """Ollama's own library then looks into OLLAMA_HOST. Doctor goes by Sayso's settings and says
    "local only", so the words must not go to a machine that is only named there."""
    monkeypatch.setenv("OLLAMA_HOST", "http://box.example.com:11434")
    assert privacy_with_ollama(empty).startswith(LOCAL_ONLY)
    clean_up_with_ollama(empty)
    assert wanted == [OLLAMA]
