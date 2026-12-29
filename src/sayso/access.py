"""The permission Sayso needs to paste into other apps and to hear its shortcut: what System
Settings calls it on this macOS, and how much of it Sayso has. One reader for the setup guide, Check
Setup, `sayso doctor`, the paste and the shortcut, so they cannot disagree.

macOS 27.3 changed more than the name. An app that asks shows no question any more: the person adds
it in System Settings with the plus button. And the person can allow it for chosen apps only. macOS
then still answers yes to the old question, AXIsProcessTrusted, but it drops the keys the app sends
and keeps the shortcut from it, in the chosen apps too. That is LIMITED, and not enough for Sayso.

Reading never shows a question, and before 27.3 macOS is asked nothing it was not asked before.
Only a clear no from macOS counts as LIMITED: a mistake here would stop Sayso for people who did
everything right. PyObjC loads inside the functions, so importing this module is free on any
machine."""
from __future__ import annotations

import functools
import platform

FULL, LIMITED, MISSING = "full", "limited", "missing"

CHOSEN_APPS_SINCE = (27, 3)
# The first macOS with each name, the newest first: the name under System Settings > Privacy &
# Security, and a short one for the setup guide's step list, where the long ones have no room.
NAMES = ((CHOSEN_APPS_SINCE, "System & App Protection Override", "Protection Override"),
         ((27, 0), "Device Control and Data Access", "Device Control"),
         ((0, 0), "Accessibility", "Accessibility"))
# What the person has to choose there from 27.3 on, with the names of the two buttons.
CHOOSE = "choose Override System Protections, not Choose Apps"


class PasteNotAllowed(RuntimeError):
    """Sayso is allowed for chosen apps only, so macOS would drop Command-V without a word."""

    def __init__(self) -> None:
        super().__init__("not pasted, the text is on the clipboard: in System Settings > Privacy & "
                         f"Security > {setting_name()}, {CHOOSE}")


@functools.cache
def macos_version() -> tuple[int, int]:
    """(27, 3) on macOS 27.3.1. (0, 0), older than any other, when it cannot be read."""
    try:
        major, minor = (platform.mac_ver()[0] + ".0").split(".")[:2]
        return int(major), int(minor)
    except ValueError:
        return 0, 0


def _names() -> tuple[str, str]:
    return next((name, short) for since, name, short in NAMES if macos_version() >= since)


def setting_name() -> str:
    """What System Settings > Privacy & Security calls the permission on this Mac."""
    return _names()[0]


def short_name() -> str:
    return _names()[1]


def can_choose_apps() -> bool:
    """Whether this is a macOS with the rules of 27.3."""
    return macos_version() >= CHOSEN_APPS_SINCE


def _constant(name: str):
    """A constant of macOS that PyObjC does not know yet. ValueError when macOS does not have it."""
    import ctypes

    import objc

    library = ctypes.CDLL(
        "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
    return objc.objc_object(c_void_p=ctypes.c_void_p.in_dll(library, name).value)


@functools.cache
def _for_every_app() -> dict | None:
    """The option that makes the question "is it allowed for every app?". Both of its words come
    from macOS, which has them from 27.3 on, and are looked up once. None when one is missing: then
    there is no such question."""
    try:
        which_app = _constant("kAXTrustedCheckOptionTargetBundleIdentifier")
        every_app = _constant("kAXTrustedCheckTargetAllApplications")
    except Exception:  # noqa: BLE001 - not there, or not readable: the same to us
        return None
    return {which_app: every_app} if which_app and every_app else None


def status(ax=None) -> str:
    """FULL, LIMITED or MISSING. `ax` has the functions of ApplicationServices, when the caller has
    loaded them already."""
    if ax is None:
        import ApplicationServices as ax
    if not ax.AXIsProcessTrusted():
        return MISSING
    options = _for_every_app() if can_choose_apps() else None
    if options is None:
        return FULL
    try:
        return FULL if ax.AXIsProcessTrustedWithOptions(options) else LIMITED
    except Exception:  # noqa: BLE001 - a question that failed is not a no
        return FULL


def limited() -> bool:
    """Whether Sayso is allowed for chosen apps only. Asks macOS nothing before 27.3."""
    return can_choose_apps() and status() == LIMITED
