"""A server on this Mac is never reached through a web proxy, and doctor says so (#74).

Nothing connects in here. `socket.create_connection` is replaced, and each test looks at the first
address Sayso wanted to reach: the server itself, or the made-up proxy in front of it.
"""
import os
import re
import socket
import sys
import urllib.request
from pathlib import Path

import pytest

from sayso import connect, doctor
from sayso.config import load_config
from sayso.refine.gpu_yield import default_ps_fetcher
from sayso.refine.ollama_refiner import OllamaRefiner
from sayso.stt.remote import _default_get, _default_post

PROXY = ("proxy.example.com", 3128)
PROXY_URL = "http://proxy.example.com:3128"
OLLAMA = ("127.0.0.1", 11434)
WORDS = "please tell everyone that we meet on monday at nine"


# ---- the places that reach a server from the settings ---------------------------------------

def clean_up_with_ollama(server):
    """refine/ollama_refiner.py: the words of a dictation."""
    refiner = OllamaRefiner("m", server, 2.0, "10m", yield_to_gpu_work=False)
    assert refiner.refine(WORDS, "clean").used_fallback


def doctor_lists_the_models(server):
    """doctor.py: which models Ollama has."""
    with pytest.raises(OSError):
        doctor._ollama_models(server)


def ask_which_models_are_loaded(server):
    """refine/gpu_yield.py: before each clean-up."""
    with pytest.raises(OSError):
        default_ps_fetcher(server)()


def send_the_audio(server):
    """stt/remote.py: the recording of a dictation."""
    with pytest.raises(OSError):
        _default_post(f"{server}/v1/audio/transcriptions", b"RIFF", "audio/wav", 2.0)


def ask_the_speech_server_if_it_is_ready(server):
    """stt/remote.py: `/health`, also for doctor and Check Setup."""
    with pytest.raises(OSError):
        _default_get(f"{server}/health", 2.0)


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
def wanted(monkeypatch):
    addresses = []

    def refuse(address, *args, **kwargs):
        addresses.append(address[:2])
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


def test_no_other_file_reaches_a_server_past_this_rule():
    """A new place that reaches a server from the settings has to do it through connect.py."""
    source = Path(connect.__file__).parent
    by_itself = {file.relative_to(source).as_posix() for file in source.rglob("*.py")
                 if re.search(r"\b(urlopen|build_opener|(ollama|httpx)\.\w+)\(",
                              file.read_text(encoding="utf-8"))}
    # models.py downloads the speech model, always from another machine
    assert by_itself == {"connect.py", "stt/models.py"}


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
                                  "[2001:db8::7]:11434"])
def test_ollama_where_doctor_names_another_machine(host, proxy, wanted):
    assert not privacy_with_ollama(host).startswith(LOCAL_ONLY)
    clean_up_with_ollama(host)
    doctor_lists_the_models(host)
    assert wanted == [PROXY, PROXY]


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
