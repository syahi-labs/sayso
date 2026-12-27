"""Which refiner server addresses Sayso will talk to. Stdlib only, no I/O."""
from __future__ import annotations

import ipaddress
import re
import unicodedata
from urllib.parse import unquote, urlsplit

DEFAULT_KEY_ENV = "SAYSO_REFINE_API_KEY"


_BRACKETED = re.compile(r"^\[[^\]]*\](:\d*)?$")


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def is_loopback_host(host: str) -> bool:
    """True for the exact name localhost and the IP loopback literals (127.0.0.0/8, ::1). Not
    0.0.0.0, not a LAN address, and not a name under .localhost: only the literal name is
    guaranteed to resolve to this Mac, a subdomain can be pointed anywhere by a resolver."""
    host = host.strip().lower().rstrip(".")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_cloud_model(model: str) -> bool:
    """True for a name that Ollama gives to a model in its cloud, such as gpt-oss:120b-cloud: an
    Ollama on this Mac sends the text on (#82). A cloud model with another name is not seen."""
    _, colon, tag = model.strip().lower().rpartition(":")
    return bool(colon) and (tag == "cloud" or tag.endswith("-cloud"))


def host_of(url: str) -> str:
    """The host part of a URL, lower case, or "" when there is none or it cannot be parsed."""
    try:
        return (urlsplit(url.strip()).hostname or "").lower()
    except ValueError:
        return ""


NOT_SHOWN = "an address not shown here, as it has an @ in it"


def may_hold_a_password(url: str) -> bool:
    """True with an @ anywhere, also one written as %40 or as a full-width sign."""
    return "@" in unicodedata.normalize("NFKC", unquote(url))


def shown_address(url: str) -> str:
    """`url` for a message or a screen, never with a user name or a password. Any address can end
    up here, also one that was never checked. With an @ in it, only the host is shown, and only
    when every @ is plainly before it: else what reads as the host can be part of a password."""
    if not may_hold_a_password(url):
        return url
    try:
        parts = urlsplit(url.strip() if "://" in url else "//" + url.strip())
        parts.port  # noqa: B018 - a password with a / in it leaves no readable port
        host = parts.hostname
    except ValueError:
        return NOT_SHOWN
    plain = unicodedata.normalize("NFKC", unquote(url)).count("@")
    return host if host and 0 < parts.netloc.count("@") == plain else NOT_SHOWN


class ServerAddressError(ValueError):
    """A server address Sayso will not use. The message never holds the address or any part of it,
    so it can be shown anywhere."""


# What is wrong, in the words for each setting: empty or unreadable, not http(s), a name or
# password inside, a query or fragment, and plain http to another computer.
_REFINE = {
    "empty": "refine.base_url is empty: set it to the server's address, for example "
             "http://localhost:1234/v1.",
    "unreadable": "refine.base_url is not a valid URL.",
    "scheme": "refine.base_url must start with http:// or https:// and name a host.",
    "password": "refine.base_url must not contain a user name or password; "
                f"use the {DEFAULT_KEY_ENV} environment variable for a key.",
    "query": "refine.base_url must not carry a query or a fragment.",
    "plain": "refine.base_url uses http to a host that is not on this Mac: your dictated text "
             "would cross the network unencrypted. Use https://.",
}
_REMOTE = {
    "empty": "stt.remote_url is empty: set it to the speech server's address, for example "
             "https://speech.example.com.",
    "unreadable": "stt.remote_url is not a valid address: write it like "
                  "https://speech.example.com.",
    "scheme": "stt.remote_url must start with https:// and name a host, or with http:// for a "
              "server on this Mac.",
    "password": "stt.remote_url must not contain a user name or password: take them out of the "
                "address.",
    "query": "stt.remote_url must not carry a query or a fragment: end the address before the ? "
             "or #.",
    "plain": "stt.remote_url uses http to another computer, so your recordings would cross the "
             "network unencrypted: use https://, or for a server on this Mac write http://127.0.0.1. "
             "To dictate on this Mac instead, set stt.backend = \"auto\" in config.toml.",
}


def _validate(url: str, says: dict[str, str]) -> str:
    """The one rule for every server that gets what was said. A server on this Mac (loopback) may
    use plain http. Any other host is an explicit choice and must use https. A password inside the
    address is refused so it can never reach a log or the history file."""
    stripped = (url or "").strip()
    if not stripped:
        raise ServerAddressError(says["empty"])
    # A space, a tab, a line break or a backslash inside can be read one way here and another
    # way by what opens the connection.
    if "\\" in stripped or any(ch.isspace() or not ch.isprintable() for ch in stripped):
        raise ServerAddressError(says["unreadable"])
    try:
        parts = urlsplit(stripped)
        host = parts.hostname or ""
        parts.port  # noqa: B018 - raises ValueError on a bad port
    except ValueError:
        raise ServerAddressError(says["unreadable"]) from None
    if parts.scheme not in ("http", "https") or not host:
        raise ServerAddressError(says["scheme"])
    if parts.username is not None or parts.password is not None:
        raise ServerAddressError(says["password"])
    # Text around [...] is read by older Python as the name inside the brackets alone, and a %
    # escape inside them as a part of the address that changes nothing.
    if "%" in parts.netloc or (("[" in parts.netloc or "]" in parts.netloc)
                               and not _BRACKETED.match(parts.netloc)):
        raise ServerAddressError(says["unreadable"])
    if host.endswith(".") and _is_ip(host.rstrip(".")):   # "127.0.0.1." connects nowhere
        raise ServerAddressError(says["unreadable"])
    if "?" in stripped or "#" in stripped:   # urlsplit reads a bare one as an empty part
        raise ServerAddressError(says["query"])
    if parts.scheme == "http" and not is_loopback_host(host):
        raise ServerAddressError(says["plain"])
    return stripped.rstrip("/")


def validate_base_url(url: str) -> str:
    """`refine.base_url` with no trailing slash, or ServerAddressError saying what is wrong. There
    is no default address: an empty one is an error."""
    return _validate(url, _REFINE)


def validate_remote_url(url: str) -> str:
    """`stt.remote_url`, by the same rule: the recording travels to that server."""
    return _validate(url, _REMOTE)
