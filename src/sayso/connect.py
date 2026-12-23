"""Reaching a server that the settings name: never through a web proxy when it is on this Mac.

`urllib.request` and httpx, which Ollama's client uses, take a proxy from the environment and from
System Settings by themselves. On the way to another machine that is right. On the way to a server
on this Mac it would hand the words or the audio of a dictation to the proxy, as plain text, while
`sayso doctor` says "local only" (#74). So doctor and the places that send something ask the same
question, `is_this_mac`, and cannot come to different answers.

The OpenAI-compatible clean-up opens its connections itself and never uses a proxy
(refine/openai_refiner.py). Downloads of a model go to other machines and are not in here.
"""
from __future__ import annotations

import functools
import ipaddress
import urllib.request
from urllib.parse import urlsplit

OLLAMA_ON_THIS_MAC = "http://127.0.0.1:11434"


def hostname_of(url: str) -> str:
    """The host of an address, with or without a scheme. What cannot be read comes back as it is,
    so that it counts as another machine."""
    stripped = url.strip()
    if not stripped:
        return ""
    try:
        host = urlsplit(stripped if "//" in stripped else "//" + stripped).hostname
    except ValueError:
        return stripped.lower()
    return (host or stripped).lower()


def is_this_mac(host: str) -> bool:
    """localhost and the names under it, the loopback addresses, and 0.0.0.0."""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or int(address) == 0


@functools.cache
def _without_a_proxy() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def open_url(request: str | urllib.request.Request, timeout_s: float):
    """`urllib.request.urlopen`, but past the proxy when the address is on this Mac."""
    url = request if isinstance(request, str) else request.full_url
    if is_this_mac(hostname_of(url)):
        return _without_a_proxy().open(request, timeout=timeout_s)
    return urllib.request.urlopen(request, timeout=timeout_s)


def ollama_client(host: str, timeout_s: float):
    """Ollama's client for `refine.host`, past the proxy when that is on this Mac.

    An empty address is this Mac. Ollama's library would look into OLLAMA_HOST then, and the words
    could go to a machine that doctor does not know of."""
    import ollama

    address = host.strip() or OLLAMA_ON_THIS_MAC
    # None is httpx's word for "no proxy". `trust_env=False` would do it too, but it also leaves out
    # a certificate file named in the environment, which a server on https://localhost may need.
    direct = {"http://": None, "https://": None} if is_this_mac(hostname_of(address)) else None
    return ollama.Client(host=address, timeout=timeout_s, mounts=direct)
