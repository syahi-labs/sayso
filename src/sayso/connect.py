"""Reaching a server that the settings name. When it is on this Mac: never through a web proxy, and
no further when it answers with a redirect.

`urllib.request` and httpx, which Ollama's client uses, take a proxy from the environment and from
System Settings by themselves, and they follow a redirect. On the way to another machine that is
right. On the way to a server on this Mac it would hand the words or the audio of a dictation to
another machine, as plain text, while `sayso doctor` says "local only" (#74). So doctor and the
places that send something ask the same question, `is_this_mac`, and cannot come to different
answers.

The OpenAI-compatible clean-up opens its connections itself and never uses a proxy
(refine/openai_refiner.py). Downloads of a model go to other machines and are not in here.
"""
from __future__ import annotations

import functools
import ipaddress
import re
import urllib.request
from urllib.parse import urlsplit

OLLAMA_ON_THIS_MAC = "http://127.0.0.1:11434"
# What stands right before the host: "//", at the start or behind the scheme. Further on in the
# address it is part of a path.
_BEFORE_THE_HOST = re.compile(r"([a-z][a-z0-9+.-]*:)?//", re.IGNORECASE)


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


@functools.cache
def _straight() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def open_url(request: str | urllib.request.Request, timeout_s: float):
    """`urllib.request.urlopen`, but to this Mac without a proxy and without following redirects."""
    url = request if isinstance(request, str) else request.full_url
    if is_this_mac(hostname_of(url)):
        return _straight().open(request, timeout=timeout_s)
    return urllib.request.urlopen(request, timeout=timeout_s)


def ollama_client(host: str, timeout_s: float):
    """Ollama's client for `refine.host`: to this Mac without a proxy and without following a
    redirect, which would send the words again, to the new address.

    An empty address is this Mac. Ollama's library would look into OLLAMA_HOST then, and the words
    could go to a machine that doctor does not know of."""
    import ollama

    address = host.strip() or OLLAMA_ON_THIS_MAC
    here = is_this_mac(hostname_of(address))
    # None is httpx's word for "no proxy". `trust_env=False` would do it too, but it also leaves out
    # a certificate file named in the environment, which a server on https://localhost may need.
    return ollama.Client(host=address, timeout=timeout_s, follow_redirects=not here,
                         mounts={"http://": None, "https://": None} if here else None)
