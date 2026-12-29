"""Reaching a speech server that the settings name. When it is on this Mac: never through a web
proxy, and no further when it answers with a redirect. When it is on another machine: a redirect is
followed only to https, so that no server can send Sayso on to an unencrypted address (#23).

`urllib.request` takes a proxy from the environment and from System Settings by itself, and it
follows a redirect. On the way to another machine the proxy is right. On the way to a server on this Mac
it would hand the audio of a dictation to another machine, as plain text, while `sayso doctor`
says that it goes to this Mac only (#74). So doctor and what sends the audio ask the same question, `is_this_mac`, and
cannot come to different answers.

The OpenAI-compatible clean-up opens its connections itself and never uses a proxy
(refine/openai_refiner.py). Downloads of a model go to other machines and are not in here.
"""
from __future__ import annotations

import contextlib
import functools
import ipaddress
import re
import socket
import ssl
import urllib.request
from typing import Callable
from urllib.parse import urlsplit

# What stands right before the host: "//", at the start or behind the scheme. Further on in the
# address it is part of a path.
_BEFORE_THE_HOST = re.compile(r"([a-z][a-z0-9+.-]*:)?//", re.IGNORECASE)
# What doctor and the terminal say in place of the name of an error, see `why_failed`.
REDIRECTS = "redirects to another address"
UNVERIFIED = "the certificate of the server could not be verified"


def hostname_of(url: str) -> str:
    """The host of an address, with or without a scheme. What cannot be read comes back as it is,
    so that it counts as another machine."""
    stripped = url.strip()
    if not stripped:
        return ""
    try:
        host = urlsplit(stripped if _BEFORE_THE_HOST.match(stripped) else "//" + stripped).hostname
    except ValueError:
        return stripped.lower()
    return (host or stripped).lower()


def is_this_mac(host: str) -> bool:
    """localhost and the names under it, the loopback addresses, and 0.0.0.0."""
    host = host.rstrip(".")   # "localhost." is localhost, and must not go to a proxy
    if "/" in host or "[" in host:
        return False   # an address that `hostname_of` could not read
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or int(address) == 0


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is then an HTTPError, like any other answer that is not a yes."""

    def redirect_request(self, *args, **kwargs):
        return None


class _HttpsRedirectOnly(urllib.request.HTTPRedirectHandler):
    """Follow a redirect to https; any other one is an HTTPError. urllib never sends the body of a
    request on to the new address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme.lower() != "https":
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def hang_up(line: socket.socket) -> None:
    """End a connection that another thread is using; closing it would not wake that thread. An ssl
    socket's own `shutdown` takes the encryption off first, and what the other thread sends at that
    moment would go out as plain text, so this ends the line under it."""
    with contextlib.suppress(OSError):   # it has ended by itself
        socket.socket.shutdown(line, socket.SHUT_RDWR)


class _Tells:
    """Connections of urllib that say so once they stand: `opened` gets what ends one."""

    def __init__(self, opened: Callable[[Callable[[], None]], None]) -> None:
        super().__init__()
        self._opened = opened

    def do_open(self, http_class, req, **settings):
        def connection(*args, **kwargs):
            made = http_class(*args, **kwargs)
            connect = made.connect

            def connect_and_tell() -> None:
                connect()
                self._opened(functools.partial(hang_up, made.sock))

            made.connect = connect_and_tell
            return made

        return super().do_open(connection, req, **settings)


class _TellsHttp(_Tells, urllib.request.HTTPHandler):
    pass


class _TellsHttps(_Tells, urllib.request.HTTPSHandler):
    pass


@functools.cache
def _straight() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def open_url(request: str | urllib.request.Request, timeout_s: float,
             opened: Callable[[Callable[[], None]], None] | None = None):
    """`urllib.request.urlopen`, but to this Mac without a proxy and without following redirects, and
    to another machine following them only to https. For a request that another thread may have to
    end, `opened` is called with the function that does it, as soon as there is a connection."""
    url = request if isinstance(request, str) else request.full_url
    here = is_this_mac(hostname_of(url))
    if here and opened is None:
        return _straight().open(request, timeout=timeout_s)
    rules = (urllib.request.ProxyHandler({}), _NoRedirect) if here else (_HttpsRedirectOnly,)
    tells = () if opened is None else (_TellsHttp(opened), _TellsHttps(opened))
    return urllib.request.build_opener(*rules, *tells).open(request, timeout=timeout_s)


def whole_text(value: object) -> str:
    """A text from a server's answer. JSON can hold half an emoji, which no clipboard and no file
    takes: it becomes the sign for an unknown character, and the dictation around it stays."""
    return str(value or "").encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def is_redirect(error: Exception) -> bool:
    """Whether a request failed because the server redirects and Sayso does not follow. The server
    is running then, so "start it" would be the wrong advice. urllib keeps the number of the answer
    in `code`, refine/openai_refiner.py in `reason`."""
    number = getattr(error, "code", None) or str(getattr(error, "reason", "")).removeprefix("http_")
    return str(number) in ("301", "302", "303", "307", "308")


def is_unverified(error: BaseException) -> bool:
    """Whether a request failed because nobody that Sayso trusts vouches for the server. The server is
    running then too, and nothing was sent to it. urllib keeps the error itself in `reason`,
    refine/openai_refiner.py the word for it."""
    reason = getattr(error, "reason", None)
    return reason == "certificate" or isinstance(reason, ssl.SSLCertVerificationError)


def why_failed(error: Exception, name: str) -> str:
    """Why a server gave no answer: in words where the name of the error would send people the wrong
    way, else that name."""
    if is_redirect(error):
        return REDIRECTS
    return UNVERIFIED if is_unverified(error) else name
