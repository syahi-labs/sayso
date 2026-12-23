"""No test reaches the network: conftest.py turns on the guard in no_network/sitecustomize.py.

MISTAKES is what a person could write without a stand-in. It runs in a pytest of its own, and macOS
denies that pytest the network as well: nothing leaves this Mac, even when the guard is broken."""
import os
import re
import socket
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from types import SimpleNamespace

import pytest
from no_network import sitecustomize as network_guard

TESTS = Path(__file__).resolve().parent
SANDBOX_EXEC = "/usr/bin/sandbox-exec"
# The last line: a name lookup is a question to the Mac's own resolver, through this Unix socket.
ONLY_THIS_MAC = """(version 1)(allow default)(deny network-outbound)
(allow network-outbound (remote unix-socket) (remote ip "localhost:*"))
(deny network-outbound (literal "/private/var/run/mDNSResponder"))"""

MISTAKES = '''
import contextlib
import http.server
import os
import socket
import subprocess
import sys
import threading
import urllib.request

import pytest

URL = "https://models.example/model.bin"


def python(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_urllib():
    urllib.request.urlopen(URL)


def test_httpx():
    import httpx
    httpx.get(URL)


def test_huggingface_hub(tmp_path):
    import huggingface_hub
    huggingface_hub.hf_hub_download("kavya-labs/made-up", "model.bin", cache_dir=tmp_path)


@pytest.mark.parametrize("name, args", [
    ("bind", []), ("connect", []), ("connect_ex", []), ("sendto", [b"x"]),
    ("sendmsg", [[b"x"], [], 0])], ids=lambda value: value if isinstance(value, str) else "")
def test_a_name_given_to(name, args):
    with socket.socket(type=socket.SOCK_DGRAM) as s:
        getattr(s, name)(*args, ("models.example", 443))


def test_an_address():
    socket.create_connection(("192.0.2.1", 443))


def test_a_lookup():
    socket.gethostbyname("models.example")


def test_code_that_is_ready_for_a_broken_network():
    with contextlib.suppress(Exception):
        urllib.request.urlopen(URL)


def test_code_that_catches_everything():
    with contextlib.suppress(BaseException):
        urllib.request.urlopen(URL)


def test_a_thread():
    thread = threading.Thread(target=urllib.request.urlopen, args=(URL,), name="download")
    thread.start()
    thread.join()


def test_a_child_process():
    python(f"import urllib.request; urllib.request.urlopen({URL!r})")


def test_that_fails_for_another_reason():
    with contextlib.suppress(BaseException):
        urllib.request.urlopen(URL)
    assert "the model" == "never came"


def test_this_mac():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ask = "import urllib.request; print(urllib.request.urlopen({!r}).status)"
    try:
        for host in ("127.0.0.1", "localhost"):
            url = f"http://{host}:{server.server_port}/"
            assert urllib.request.urlopen(url).status == 200
            assert python(ask.format(url)).stdout.strip() == "200"
    finally:
        server.shutdown()
        server.server_close()


def test_a_unix_socket(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # the whole path would be too long for a socket
    with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as client:
        server.bind("socket")
        server.listen(1)
        client.connect("socket")


def test_a_child_process_still_has_the_path_that_this_person_set():
    assert python("import no_network.sitecustomize").returncode == 0


def test_the_proxies_of_this_person_are_gone():
    """So a test that deletes no_proxy, to set a proxy of its own, does not meet them."""
    assert [name for name in os.environ if name.lower().endswith("_proxy")] == ["no_proxy"]
'''


@pytest.fixture(scope="module")
def mistakes(tmp_path_factory) -> SimpleNamespace:
    """What a pytest run of MISTAKES says: `failure` has the text for each test ("" when it passed),
    `printed` is all that a person sees."""
    if not os.path.exists(SANDBOX_EXEC):
        pytest.skip("needs /usr/bin/sandbox-exec to keep these tests off the network for certain")
    folder = tmp_path_factory.mktemp("mistakes")
    (folder / "test_mistakes.py").write_text(MISTAKES, encoding="utf-8")
    # As a person starts pytest, so without the guard that this run gives to its child processes.
    others = [path for path in os.environ.get("PYTHONPATH", "").split(os.pathsep)
              if path and path != str(TESTS / "no_network")]
    # With a proxy on this Mac, as some people have: a test must not get out through it. Nothing
    # listens on this port, and huggingface_hub asks models.example for everything.
    proxies = {name: "http://127.0.0.1:9" for name in ("http_proxy", "HTTPS_PROXY", "ALL_PROXY")}
    env = {**os.environ, **proxies, "PYTHONPATH": os.pathsep.join([str(TESTS), *others]),
           "HF_ENDPOINT": "https://models.example", "HF_HUB_OFFLINE": "0"}
    env.pop("no_proxy", None)   # from this run, as the guard's folder above
    env.pop("PYTEST_ADDOPTS", None)
    done = subprocess.run(
        [SANDBOX_EXEC, "-p", ONLY_THIS_MAC, sys.executable, "-m", "pytest", "-q", "-p", "conftest",
         "-p", "no:cacheprovider", "--rootdir", str(folder), "--junitxml", "report.xml",
         "test_mistakes.py"], cwd=folder, env=env, capture_output=True, text=True, timeout=55)
    assert done.returncode == 1, done.stdout + done.stderr   # 1: the tests ran, and some failed
    failure = {}
    for case in ElementTree.parse(folder / "report.xml").iter("testcase"):
        parts = [part for part in case if part.tag in ("failure", "error")]
        failure[case.get("name")] = "\n".join(f"{part.get('message')}\n{part.text}" for part in parts)
    return SimpleNamespace(failure=failure, printed=done.stdout)


@pytest.mark.parametrize("name", [
    "urllib", "httpx", "huggingface_hub", "code_that_is_ready_for_a_broken_network",
    "a_name_given_to[bind-]", "a_name_given_to[connect-]", "a_name_given_to[connect_ex-]",
    "a_name_given_to[sendto-]", "a_name_given_to[sendmsg-]"])
def test_a_test_that_tries_the_network_ends_there_and_says_what_to_do(mistakes, name):
    # The guard's own error, and not one that a client made of it after it had tried again.
    assert mistakes.failure[f"test_{name}"].startswith(
        "no_network.sitecustomize.NetworkBlocked: A test tried to reach models.example, port 443. "
        + network_guard.STAND_IN)


def test_an_address_and_a_name_without_a_port_are_said_too(mistakes):
    assert "A test tried to reach 192.0.2.1, port 443. " in mistakes.failure["test_an_address"]
    assert "A test tried to reach models.example. " in mistakes.failure["test_a_lookup"]


@pytest.mark.parametrize("name, where", [("code_that_catches_everything", ""),
                                         ("a_thread", " (in the thread download)"),
                                         ("a_child_process", " (in a child process)")])
def test_a_try_that_would_go_unnoticed_fails_the_test_too(mistakes, name, where):
    assert mistakes.failure[f"test_{name}"].startswith(
        f"A test tried to reach models.example, port 443{where}. {network_guard.STAND_IN}")


def test_a_test_that_fails_for_another_reason_shows_the_try_as_well(mistakes):
    assert "never came" in mistakes.failure["test_that_fails_for_another_reason"]
    assert re.search(r"_ test_that_fails_for_another_reason _.*- Network -+\nA test tried to reach "
                     r"models\.example, port 443\. ", mistakes.printed, re.DOTALL)
    assert mistakes.printed.count("- Network -") == 1   # the others need no second mention


@pytest.mark.parametrize("name", [
    "this_mac", "a_unix_socket", "the_proxies_of_this_person_are_gone",
    "a_child_process_still_has_the_path_that_this_person_set"])
def test_what_is_no_mistake_passes(mistakes, name):
    assert mistakes.failure[f"test_{name}"] == ""


@pytest.mark.parametrize("event, args, target", [
    ("getaddrinfo", ("models.example", 443, 0, 0, 0), "models.example, port 443"),
    ("getaddrinfo", (b"models.example", None, 0, 0, 0), "models.example"),   # as async clients ask
    ("gethostbyname", ("models.example",), "models.example"),
    ("gethostbyaddr", ("192.0.2.1",), "192.0.2.1"),
    ("getnameinfo", (("192.0.2.1", 443),), "192.0.2.1, port 443"),
    ("connect", (("192.0.2.1", 443),), "192.0.2.1, port 443"),
    ("connect", (("2001:db8::1", 443, 0, 0),), "2001:db8::1, port 443")])
def test_the_guard_is_on_in_this_run_and_says_where_the_try_came_from(event, args, target):
    """Only Python's report of a call, without the call: nothing can leave this Mac here."""
    with socket.socket(socket.AF_INET6 if len(args[0]) == 4 else socket.AF_INET) as s:
        report = (f"socket.{event}", *([s] if event == "connect" else []), *args)
        with pytest.raises(network_guard.NetworkBlocked) as blocked:
            sys.audit(*report)
    line = blocked.traceback[0].lineno + 1
    said = f"A test tried to reach {target} (tests/test_no_network.py, line {line}). {network_guard.STAND_IN}"
    assert str(blocked.value) == said
    assert network_guard.tried() == said   # reading it takes it back, so this test does not fail
    assert network_guard.tried() == ""


@pytest.mark.parametrize("host", [None, "", "localhost", "LocalHost", b"localhost", "127.0.0.1",
                                  b"127.0.0.1", "127.5.5.5", "::1", "0.0.0.0", "::",
                                  "::ffff:127.0.0.1"])
def test_every_name_of_this_mac_is_let_through(host):
    sys.audit("socket.getaddrinfo", host, 443, 0, 0, 0)
    assert network_guard.tried() == ""


@pytest.mark.parametrize("host", ["models.example", "localhost.example", "127.0.0.1.example", "192.0.2.1",
                                  "10.0.0.5", "169.254.1.1", "2001:db8::1", "fe80::1", "::ffff:192.0.2.1",
                                  "studio.local"])
def test_any_other_host_is_another_computer(host):
    with pytest.raises(network_guard.NetworkBlocked):
        sys.audit("socket.getaddrinfo", host, 443, 0, 0, 0)
    assert f"tried to reach {host}, port 443 " in network_guard.tried()


PROXY = "http://127.0.0.1:9"


def test_no_proxy_of_this_mac_is_used_not_even_the_one_in_system_settings(monkeypatch):
    """A proxy on this Mac would take a request out, and the guard would only see 127.0.0.1."""
    if sys.platform == "darwin":
        monkeypatch.setattr(urllib.request, "getproxies_macosx_sysconf", lambda: {"https": PROXY})
    assert urllib.request.getproxies() == {"no": "*"}   # httpx asks this function too
    assert urllib.request.proxy_bypass("models.example")


def test_a_test_about_proxies_can_still_set_one(monkeypatch):
    monkeypatch.delenv("no_proxy")
    monkeypatch.setenv("https_proxy", PROXY)
    assert urllib.request.getproxies() == {"https": PROXY}
    assert not urllib.request.proxy_bypass("models.example")


def test_the_stand_ins_that_the_message_names_exist_and_contributing_has_the_rule():
    named = re.findall(r"tests/\w+\.py", network_guard.STAND_IN)
    assert len(named) == 2 and all((TESTS.parent / name).is_file() for name in named)
    assert "never reach the network" in (TESTS.parent / "CONTRIBUTING.md").read_text(encoding="utf-8")
