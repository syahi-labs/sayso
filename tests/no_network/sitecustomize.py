"""Keeps the tests off the network. A connection to another computer, or a name lookup for one, ends
at once with `NetworkBlocked`. This Mac itself (localhost, 127.0.0.1, ::1) and Unix sockets stay open.

tests/conftest.py turns this on for the test run. The file is called `sitecustomize` because Python
imports a module of that name when it starts, if one is on its path: conftest.py puts this folder on
PYTHONPATH, so a Python process that a test starts has the guard as well. It also turns off every
proxy, because one on this Mac would be a way out.

The Mac's own name (socket.gethostname()) counts as another computer: a lookup for it can go to the
name server of the network. So a small server gets the address 127.0.0.1, not "" or 0.0.0.0, for
which http.server looks that name up.

It covers what goes through Python's socket module, as urllib, httpx and huggingface_hub do. It does
not cover a child process that is not Python, that is given a PYTHONPATH of its own, or that starts
with -I, -E or -S. Nor does it cover a host name given to _socket itself, or compiled code that opens
its own connections (hf_xet, a macOS framework)."""
import functools
import ipaddress
import os
import socket
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
RECORD = "SAYSO_TESTS_NETWORK_RECORD"   # environment variable: the file that every attempt goes into
STAND_IN = ("Tests never reach the network. Give the code a stand-in: an opener or a client that "
            "returns made-up data, as in tests/test_ggml_models.py, or a small server on 127.0.0.1, "
            "as in tests/test_openai_refiner.py.")


class NetworkBlocked(BaseException):
    """Not an Exception, so that code which is ready for a broken network does not catch it: a
    download would try again for half a minute, and then the test might even pass."""


def install() -> None:
    """Guard this process, for as long as it lives."""
    sys.addaudithook(_guard)
    for name in ("bind", "connect", "connect_ex", "sendto", "sendmsg"):
        setattr(socket.socket, name, _reported_first(name))


def tried() -> str:
    """What was tried since the last call, in this process and its Python children, or ''."""
    record = Path(os.environ[RECORD])
    try:
        text = record.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""
    record.unlink()
    return text.strip()


def is_this_mac(host) -> bool:
    if not host or host.lower() == "localhost":   # no host is this Mac too
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    address = getattr(address, "ipv4_mapped", None) or address   # ::ffff:127.0.0.1 is 127.0.0.1
    return address.is_loopback or address.is_unspecified


def _guard(event: str, args: tuple) -> None:
    """Python calls this before every lookup and every connection (and before much else)."""
    if not event.startswith("socket."):
        return
    host, port = _asked_for(event, args)
    if isinstance(host, (bytes, bytearray)):
        host = host.decode("ascii", "replace")
    if is_this_mac(host):
        return
    target = host if port is None else f"{host}, port {port}"
    message = f"A test tried to reach {target}{_from_where()}. {STAND_IN}"
    with open(os.environ.get(RECORD, os.devnull), "a", encoding="utf-8") as record:
        record.write(message + "\n")
    raise NetworkBlocked(message)


def _asked_for(event: str, args: tuple) -> tuple:
    """The (host, port) that `event` is about; (None, None) when it is about no other computer."""
    if event == "socket.getaddrinfo":
        return args[:2]
    if event in ("socket.gethostbyname", "socket.gethostbyaddr"):
        return args[0], None
    if event == "socket.getnameinfo":
        return args[0][:2]
    if event in ("socket.bind", "socket.connect", "socket.sendto", "socket.sendmsg"):
        sock, address = args
        if sock.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple):
            return address[:2]
    return None, None


def _reported_first(name: str):
    """Given a host name, these methods look it up before Python reports them. So report them here,
    before they start."""
    method = getattr(socket.socket, name)

    @functools.wraps(method)
    def reported(self, *args):
        if args:
            sys.audit("socket." + name.removesuffix("_ex"), self, args[-1])
        return method(self, *args)

    return reported


def _from_where() -> str:
    """The line of this repository that led here, and the thread or the child process it was in."""
    found = []
    frame = sys._getframe()
    while frame is not None:
        path = Path(frame.f_code.co_filename)
        if path != HERE and path.is_relative_to(ROOT) and "site-packages" not in path.parts:
            found.append(f"{path.relative_to(ROOT)}, line {frame.f_lineno}")
            break
        frame = frame.f_back
    if threading.current_thread() is not threading.main_thread():
        found.append(f"in the thread {threading.current_thread().name}")
    if __name__ == "sitecustomize":
        found.append("in a child process")
    return f" ({', '.join(found)})" if found else ""


if __name__ == "sitecustomize":   # a child process: Python imported this by itself
    install()
