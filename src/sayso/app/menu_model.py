"""The menu as data. `build_menu` turns the app's state into a list of items; `ui.py` turns that
list into an NSMenu, and a click comes back as the item's `action` string. Tested without AppKit.

The words: title case for commands, "…" on an item that asks or explains something before it
acts, the names macOS uses for its own settings, and no model, library or file names."""
from __future__ import annotations

from dataclasses import dataclass

from .. import __version__
from ..config import CLEANUP_OFF, Config
from ..status import INTERRUPTED_TEXT
from .home.text import OLLAMA_REMOVED
from .settings import TIER_POWER, TIERS, tier_of, tier_title
from .state import Snapshot

# Login item states, as the shell reports them.
LOGIN_ON, LOGIN_OFF, LOGIN_NEEDS_APPROVAL, LOGIN_UNAVAILABLE = "on", "off", "needs_approval", "unavailable"

# Where dictation can go, in one sentence. The About panel and the setup guide both use it, so the
# two cannot drift apart. A server is one for speech, or one of the person's own for the clean-up.
# On this Mac or not: what it does with the text, Sayso cannot see.
PRIVACY_LINE = "Your audio and text stay on this Mac unless you set up a server."
ABOUT_PRIVACY = f"Runs on this Mac. {PRIVACY_LINE}"
ABOUT_LICENCE = "Open source under the Apache License 2.0."
ABOUT_PITCH = "Speak English, Hindi or both, and Sayso types it in any app."

# Actions (the strings a click hands back).
ACT_TIER = "tier:"            # + tier name
ACT_LOGIN = "login"
ACT_SOUNDS = "sounds"
ACT_BAR = "bar:"              # + a recording_bar.show value (the Sayso window's Settings page)
ACT_CHECK_SETUP = "check_setup"
ACT_OPEN_SETTINGS = "open_settings"
ACT_HOME = "home"             # the Sayso window
ACT_ABOUT = "about"
ACT_DOWNLOAD_PAGE = "download_page"
ACT_GUIDE = "guide"
ACT_QUIT = "quit"
ACT_RETRY = "retry"
ACT_SMART_CANCEL = "smart_cancel"
ACT_COPY_LAST = "copy_last"
ACT_PASTE_LAST = "paste_last"
ACT_FIX_PREFIX = "fix:"       # + an errors.ACTION_ value

# Where the newest version is. Sayso itself never looks: "Open Download Page" shows this page in
# the browser, and nothing else uses the address (PRIVACY.md: no update check).
DOWNLOAD_PAGE = "https://github.com/syahi-labs/sayso/releases/latest"

KIND_ITEM, KIND_SEPARATOR, KIND_HEADER = "item", "separator", "header"

# Why Copy Last Transcript or Paste Last Transcript cannot be chosen, shown as the item's tooltip.
NO_TRANSCRIPT_TIP = "No dictation yet."
PASTE_NOT_RUNNING_TIP = "Sayso is not running."
PASTE_BUSY_TIP = "A dictation is in progress."


@dataclass(frozen=True)
class MenuItem:
    kind: str = KIND_ITEM
    title: str = ""
    action: str = ""
    enabled: bool = True
    checked: bool = False
    indent: int = 0
    key: str = ""      # key equivalent, used with Command ("q" is Command-Q)
    tip: str = ""      # tooltip, for example why the item cannot be chosen


@dataclass(frozen=True)
class LastTranscript:
    """Whether the last dictation can be copied and pasted now. An empty `why_not` means yes."""
    copy_why_not: str = NO_TRANSCRIPT_TIP
    paste_why_not: str = NO_TRANSCRIPT_TIP


def separator() -> MenuItem:
    return MenuItem(kind=KIND_SEPARATOR)


def speech_line(cfg: Config) -> str:
    """Where speech becomes text, in plain words. No engine or model names."""
    from ..factories import resolve_backend

    backend, _why_not = resolve_backend(cfg)
    if backend == "remote":
        return "Speech runs on your server"
    return "Speech runs on this Mac"


def cleanup_line(cfg: Config) -> str:
    """Said when neither tier in the menu runs, because the settings file names a server, and when
    Light runs because Ollama was removed."""
    from ..factories import basic_replaces_ollama, refine_backend

    if basic_replaces_ollama(cfg):
        return OLLAMA_REMOVED
    return "Clean-up goes through your server" if refine_backend(cfg) == "openai" else ""


def login_title(status: str) -> str:
    if status == LOGIN_NEEDS_APPROVAL:
        return "Open at Login (Needs Approval)"
    if status == LOGIN_UNAVAILABLE:
        return "Open at Login (Not Available)"
    return "Open at Login"


def _smart_progress(view) -> str:
    if view.state == "verifying":
        return "Verifying Polished Download…"
    return f"Downloading Polished… {round(view.fraction * 100)}%"


def build_menu(snap: Snapshot, cfg: Config, *, smart_present: bool, login_status: str,
               setup_complete: bool, smart_view=None,
               last: LastTranscript | None = None) -> list[MenuItem]:
    """`smart_view` is the Smart model's `DownloadView` while it downloads, else None. `last`
    says whether the last dictation can be copied or pasted (both off when None)."""
    last = last or LastTranscript()
    items: list[MenuItem] = [MenuItem(KIND_HEADER, snap.status_line)]
    problem = snap.stuck or snap.error
    if snap.phase == "restarting":
        pass   # it ends in a moment, and nothing here can be done meanwhile
    elif problem is not None:
        items.extend(MenuItem(KIND_HEADER, line) for line in problem.more.splitlines())
        items.append(MenuItem(title=problem.action_label,
                              action=ACT_FIX_PREFIX + problem.action))
        # Not twice, not when Sayso runs and nothing failed: it would only hide the message. And
        # not when only a restart helps.
        if problem.action not in ("retry", "dictionary", "restart"):
            items.append(MenuItem(title="Try Again", action=ACT_RETRY))
        if snap.stuck is not None:
            why, line = snap.beside_stuck       # Restart Sayso does what Try Again would do
            if why is not None and why is snap.last_error and line == snap.last_line:
                line = ""       # the problem says what came of that dictation
            items.extend(MenuItem(KIND_HEADER, text)
                         for text in (why.title if why else "", line) if text)
            if why is not None and why.action != "retry":
                items.append(MenuItem(title=why.action_label, action=ACT_FIX_PREFIX + why.action))
    elif snap.phase == "needs_setup" or not setup_complete:
        items.append(MenuItem(title="Finish Setup…", action=ACT_GUIDE))
    elif snap.phase == "stopped":
        # Not running with nothing wrong (it stopped, or a start was refused while the last run
        # was still stopping): the way to start it again.
        items.append(MenuItem(title="Try Again", action=ACT_RETRY))
    if snap.interrupted and snap.status_line != INTERRUPTED_TEXT:
        # Where the text is, or that there is none, comes first, also when another line took its
        # place (missing access, say): else a person looks for a text that is not there. The
        # dictation's own problem says it, but only where it is in the menu: a press since can
        # stand in its place.
        shown = {item.title for item in items}
        if (snap.last_line and snap.last_line not in shown
                and (snap.last_error is None or snap.last_error.title not in shown)):
            items.append(MenuItem(KIND_HEADER, snap.last_line))
        items.append(MenuItem(KIND_HEADER, INTERRUPTED_TEXT))
    items.append(separator())

    items.append(MenuItem(title="Paste Last Transcript", action=ACT_PASTE_LAST,
                          enabled=not last.paste_why_not, tip=last.paste_why_not))
    items.append(MenuItem(title="Copy Last Transcript", action=ACT_COPY_LAST,
                          enabled=not last.copy_why_not, tip=last.copy_why_not))
    items.append(separator())

    items.append(MenuItem(KIND_HEADER, "Clean-up"))
    named = tier_of(cfg.refine.backend)   # by the settings, whether clean-up is on or off
    # Clean-up turned off in the Sayso window: no tier runs, so none is ticked.
    current = None if cfg.refine.strength == CLEANUP_OFF else named
    for tier in TIERS:
        if tier == "smart" and smart_view is not None:
            # Downloading: the row shows the progress and cannot be clicked until it ends.
            items.append(MenuItem(title=_smart_progress(smart_view), action=ACT_TIER + tier,
                                  enabled=False, indent=1))
            items.append(MenuItem(title="Cancel Polished Download", action=ACT_SMART_CANCEL,
                                  indent=1))
            continue
        items.append(MenuItem(title=tier_title(tier, smart_present, own_server=named == TIER_POWER),
                              action=ACT_TIER + tier, checked=current == tier, indent=1))
    if cleanup_line(cfg):
        items.append(MenuItem(KIND_HEADER, cleanup_line(cfg)))
    items.append(MenuItem(KIND_HEADER, speech_line(cfg)))
    items.append(separator())

    items.append(MenuItem(title=login_title(login_status), action=ACT_LOGIN,
                          checked=login_status == LOGIN_ON,
                          enabled=login_status != LOGIN_UNAVAILABLE))
    items.append(MenuItem(title="Sound Effects", action=ACT_SOUNDS,
                          checked=cfg.audio.sound_effects))
    items.append(separator())
    items.append(MenuItem(title="Check Setup…", action=ACT_CHECK_SETUP))
    items.append(MenuItem(title="Setup Guide…", action=ACT_GUIDE))
    # The Sayso window (History, Dictionary, Styles, Settings). The settings folder is a button in
    # its Settings page.
    items.append(MenuItem(title="Settings…", action=ACT_HOME, key=","))
    items.append(separator())
    items.append(MenuItem(title="About Sayso", action=ACT_ABOUT))
    items.append(MenuItem(title="Open Download Page", action=ACT_DOWNLOAD_PAGE))
    items.append(MenuItem(title="Quit Sayso", action=ACT_QUIT, key="q"))
    return items


def about_credits() -> str:
    """The credits text of the standard About panel. The panel itself shows the icon, the name
    and the version."""
    return f"{ABOUT_PITCH}\n\n{ABOUT_PRIVACY}\n\n{ABOUT_LICENCE}"


def about_version() -> str:
    return __version__
