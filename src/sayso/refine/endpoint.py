"""Which refiner server addresses Sayso will talk to. Stdlib only, no I/O."""
from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit

DEFAULT_KEY_ENV = "SAYSO_REFINE_API_KEY"


def is_loopback_host(host: str) -> bool:
    """True for localhost, *.localhost, 127.0.0.0/8 and ::1. Not 0.0.0.0 and not a LAN address."""
    host = host.strip().lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_base_url(url: str) -> str:
    """Return the base URL with no trailing slash, or raise ValueError saying what is wrong.

    There is no default address: an empty one is an error. A server on this Mac (loopback) may
    use plain http. Any other host is an explicit choice and must use https, because the
    dictated text and the key travel in the request. A password inside the URL is refused so it
    can never reach a log or the history file."""
    stripped = (url or "").strip()
    if not stripped:
        raise ValueError("refine.base_url is empty: set it to the server's address, for example "
                         "http://localhost:1234/v1")
    try:
        parts = urlsplit(stripped)
        host = parts.hostname or ""
        parts.port  # noqa: B018 - raises ValueError on a bad port
    except ValueError:
        raise ValueError("refine.base_url is not a valid URL") from None
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("refine.base_url must start with http:// or https:// and name a host")
    if parts.username is not None or parts.password is not None:
        raise ValueError("refine.base_url must not contain a user name or password; "
                         f"use the {DEFAULT_KEY_ENV} environment variable for a key")
    if parts.query or parts.fragment:
        raise ValueError("refine.base_url must not carry a query or a fragment")
    if parts.scheme == "http" and not is_loopback_host(host):
        raise ValueError("refine.base_url uses http to a host that is not on this Mac: your "
                         "dictated text would cross the network unencrypted. Use https://")
    return stripped.rstrip("/")
