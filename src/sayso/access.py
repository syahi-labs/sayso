"""The permission Sayso needs to paste into other apps: what System Settings calls it on this macOS,
and how much of it Sayso has. One reader for the setup guide, Check Setup, `sayso doctor`, the paste
and the start, so they cannot disagree.

macOS 27.3 changed more than the name. An app that asks shows no question any more: the person adds
it in System Settings with the plus button. And the person can allow it for chosen apps only. macOS
then still answers yes to the old question, AXIsProcessTrusted, but it drops the keys the app sends,
in the chosen apps too. That is LIMITED, and not enough for Sayso. Whether the shortcut still works
then is not known, so nothing Sayso says about LIMITED is about the shortcut.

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
    loaded them already. The new question comes first: a yes to it is all there is to know, so a
    Sayso with full access costs one question on every macOS."""
    if ax is None:
        import ApplicationServices as ax
    every_app = _for_every_app() if can_choose_apps() else None
    clear_no = False
    if every_app is not None:
        try:
            if ax.AXIsProcessTrustedWithOptions(every_app):
                return FULL
            clear_no = True
        except Exception:  # noqa: BLE001 - a question that failed is not a no
            pass
    if not ax.AXIsProcessTrusted():
        return MISSING
    return LIMITED if clear_no else FULL


def limited() -> bool:
    """Whether Sayso is allowed for chosen apps only. Asks macOS nothing before 27.3."""
    return can_choose_apps() and status() == LIMITED


def before_paste() -> str | None:
    """`status` right before a paste, from macOS 27.3 on: with less than FULL, macOS drops Command-V
    without a word. None before 27.3, where nothing is asked and Sayso pastes as it always did."""
    return status() if can_choose_apps() else None


def terminal_fix(limited: bool = False) -> str:
    """What to do about the permission in a terminal, where it belongs to the terminal app. `limited`:
    that app is in the list already, so there is nothing to choose before it has been taken out."""
    steps = ["remove your terminal app, add it again" if limited
             else "add your terminal app (Terminal or iTerm)"]
    if can_choose_apps():
        steps.append(CHOOSE)
    return (f"System Settings > Privacy & Security > {setting_name()}: "
            + ", ".join([*steps, "then restart it."]))
