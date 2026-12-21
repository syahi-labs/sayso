"""The menu as data. `build_menu` turns the app's state into a list of items; `ui.py` turns that
list into an NSMenu, and a click comes back as the item's `action` string. Tested without AppKit."""
from __future__ import annotations

from dataclasses import dataclass

from .. import __version__
from ..config import Config
from .settings import TIER_LABELS, TIERS, SMART_DOWNLOAD_LABEL, tier_of
from .state import Snapshot

# Login item states, as the shell reports them.
LOGIN_ON, LOGIN_OFF, LOGIN_NEEDS_APPROVAL, LOGIN_UNAVAILABLE = "on", "off", "needs_approval", "unavailable"

# Where dictation can go, in one sentence. The About window and the setup guide both use it, so the
# two cannot drift apart. Off this Mac means a remote speech server, or an Ollama or
# OpenAI-compatible clean-up server on another machine (doctor.remote_hosts lists exactly those).
PRIVACY_LINE = ("Your audio and text stay here unless you choose a speech or clean-up server on "
                "another machine.")
ABOUT_PRIVACY = f"Runs on your Mac. {PRIVACY_LINE}"
ABOUT_LICENCE = "Open source under the Apache License 2.0."

# Actions (the strings a click hands back).
ACT_TIER = "tier:"            # + tier name
ACT_LOGIN = "login"
ACT_CHECK_SETUP = "check_setup"
ACT_OPEN_SETTINGS = "open_settings"
ACT_ABOUT = "about"
ACT_GUIDE = "guide"
ACT_QUIT = "quit"
ACT_RETRY = "retry"
ACT_SMART_CANCEL = "smart_cancel"
ACT_RESET_FIX_COUNTS = "reset_fix_counts"
ACT_FIX_PREFIX = "fix:"       # + an errors.ACTION_ value

KIND_ITEM, KIND_SEPARATOR, KIND_HEADER = "item", "separator", "header"


@dataclass(frozen=True)
class MenuItem:
    kind: str = KIND_ITEM
    title: str = ""
    action: str = ""
    enabled: bool = True
    checked: bool = False
    indent: int = 0


def separator() -> MenuItem:
    return MenuItem(kind=KIND_SEPARATOR)


def speech_model_line(cfg: Config) -> str:
    from ..factories import resolve_backend

    backend, _why_not = resolve_backend(cfg)
    if backend == "whispercpp":
        return f"Speech model: whisper.cpp {cfg.stt.whispercpp_model}"
    if backend == "remote":
        return "Speech model: on your own server"
    return f"Speech model: Whisper {cfg.stt.whisper_model}, on this Mac"


def login_title(status: str) -> str:
    if status == LOGIN_NEEDS_APPROVAL:
        return "Start at login (approve in System Settings)"
    if status == LOGIN_UNAVAILABLE:
        return "Start at login (not available in this build)"
    return "Start at login"


def build_menu(snap: Snapshot, cfg: Config, *, smart_present: bool, login_status: str,
               setup_complete: bool, smart_view=None, fix_line: str | None = None) -> list[MenuItem]:
    """`smart_view` is the Smart model's `DownloadView` while it downloads, else None.
    `fix_line` is the said-again line ("Said again within 30 s: 3 of 41 this week"), None when
    counting is off."""
    items: list[MenuItem] = [MenuItem(KIND_HEADER, snap.status_line)]
    if snap.error is not None:
        items.append(MenuItem(title=snap.error.action_label,
                              action=ACT_FIX_PREFIX + snap.error.action))
        if snap.error.action != "retry":
            items.append(MenuItem(title="Try again", action=ACT_RETRY))
    elif snap.phase == "needs_setup" or not setup_complete:
        items.append(MenuItem(title="Open the setup guide...", action=ACT_GUIDE))
    items.append(separator())

    items.append(MenuItem(KIND_HEADER, "Clean-up"))
    current = tier_of(cfg.refine.backend)
    for tier in TIERS:
        title = TIER_LABELS[tier]
        if tier == "smart" and not smart_present:
            title = f"{title}: {SMART_DOWNLOAD_LABEL}"
        if tier == "smart" and smart_view is not None:
            # Downloading: the row shows the progress and cannot be clicked until it ends.
            items.append(MenuItem(title=f"Smart: {smart_view.caption}", action=ACT_TIER + tier,
                                  enabled=False, indent=1))
            items.append(MenuItem(title="Cancel the Smart download", action=ACT_SMART_CANCEL,
                                  indent=1))
            continue
        items.append(MenuItem(title=title, action=ACT_TIER + tier, checked=current == tier, indent=1))
    items.append(MenuItem(KIND_HEADER, speech_model_line(cfg)))
    items.append(separator())

    if fix_line is not None:
        items.append(MenuItem(KIND_HEADER, fix_line))
        items.append(MenuItem(title="Reset these counts", action=ACT_RESET_FIX_COUNTS, indent=1))
        items.append(separator())

    items.append(MenuItem(title=login_title(login_status), action=ACT_LOGIN,
                          checked=login_status == LOGIN_ON,
                          enabled=login_status != LOGIN_UNAVAILABLE))
    items.append(MenuItem(title="Check setup...", action=ACT_CHECK_SETUP))
    items.append(MenuItem(title="Setup guide...", action=ACT_GUIDE))
    items.append(MenuItem(title="Open settings folder", action=ACT_OPEN_SETTINGS))
    items.append(separator())
    items.append(MenuItem(title=f"About Sayso {__version__}", action=ACT_ABOUT))
    items.append(MenuItem(title="Quit Sayso", action=ACT_QUIT))
    return items


def about_text() -> tuple[str, str]:
    """(title, body) for the About window."""
    return (f"Sayso {__version__}",
            f"Speak English, Hindi or a mix of both and type anywhere on your Mac.\n\n"
            f"{ABOUT_PRIVACY}\n\n{ABOUT_LICENCE}")
