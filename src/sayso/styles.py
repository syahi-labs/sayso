"""Per-app styles: pick the clean-up mode from the app that was in front when recording started.

The user's table (`[refine.apps]`) maps a macOS bundle id to one of the clean-up modes. Pure
apart from `frontmost_bundle_id`, the one place that touches AppKit; everything else takes the
provider as an argument, so tests never need AppKit.

Privacy: the bundle id is read once per recording, at its start, and used only to choose a mode.
It is never written to history or a log, and never sent anywhere. Only the chosen mode travels
on (to a Power or remote backend, which already receives the mode)."""
from __future__ import annotations

import re
from typing import Callable, Iterable, Mapping

from .refine.base import MODES

# Reverse-DNS shape: dot-separated labels of letters, digits, hyphens and underscores, at least
# two labels (com.apple.mail). Matched case-insensitively; keys are stored lower case.
BUNDLE_ID_RE = re.compile(r"[a-z0-9_-]+(\.[a-z0-9_-]+)+")
MAX_BUNDLE_ID_LEN = 255


def normalize_bundle_id(value: str) -> str:
    return value.strip().lower()


def validate_app_styles(table: object, where: str = "refine.apps") -> tuple[tuple[str, str], ...]:
    """The config table as a tuple of (bundle id, mode), or a ValueError that names the entry."""
    if not isinstance(table, Mapping):
        raise ValueError(f"{where} must be a table of bundle id = mode, got {table!r}")
    out: dict[str, str] = {}
    for key, mode in table.items():
        if isinstance(mode, Mapping):
            path, node = [str(key)], mode
            while isinstance(node, Mapping) and len(node) == 1:
                (k, node), = node.items()
                path.append(str(k))
            shown = node if isinstance(node, str) else "formal"
            raise ValueError(f"{where}: {key!r} is a table, probably an unquoted dotted key. "
                             f"Quote it: \"{'.'.join(path)}\" = \"{shown}\"")
        bundle = normalize_bundle_id(key) if isinstance(key, str) else key
        if (not isinstance(bundle, str) or len(bundle) > MAX_BUNDLE_ID_LEN
                or not BUNDLE_ID_RE.fullmatch(bundle)):
            raise ValueError(f"{where}: {key!r} is not a bundle id (expected something like "
                             f"\"com.apple.mail\")")
        if not isinstance(mode, str) or mode not in MODES:
            raise ValueError(f"{where}.{bundle} must be one of {', '.join(MODES)}, got {mode!r}")
        if bundle in out:
            raise ValueError(f"{where}: {bundle!r} is listed twice (bundle ids ignore case)")
        out[bundle] = mode
    return tuple(out.items())


class FrontAppUnavailable(Exception):
    """The frameworks that read the front app could not be imported."""


def pid_from_windows(windows) -> int | None:
    """The process that owns the front-most normal window, from a CGWindowList answer.

    The list is ordered front to back. Layer 0 is the ordinary application layer; the menu bar,
    the Dock and floating panels sit on other layers. Only the layer and the owner pid are read,
    never a window title, so no Screen Recording permission is involved."""
    for window in windows or ():
        try:
            if window.get("kCGWindowLayer", window.get("layer")) != 0:
                continue
            pid = window.get("kCGWindowOwnerPID", window.get("pid"))
        except AttributeError:
            continue
        return pid if isinstance(pid, int) else None
    return None


def bundle_from_windows(windows, lookup: Callable[[int], str | None]) -> str | None:
    """The bundle id of that process, as `lookup` knows it."""
    pid = pid_from_windows(windows)
    return None if pid is None else lookup(pid)


def _windows():
    """The windows on screen, front to back, read from the window server on every call. Not
    NSWorkspace.frontmostApplication: that value is KVO-backed and only refreshes while the main
    run loop runs, and `sayso run` keeps the main thread in the keyboard listener, so it can be
    stale. Raises FrontAppUnavailable when the framework is missing."""
    try:
        from Quartz import (CGWindowListCopyWindowInfo, kCGNullWindowID,
                            kCGWindowListExcludeDesktopElements, kCGWindowListOptionOnScreenOnly)
    except ImportError as e:
        raise FrontAppUnavailable(str(e)) from e
    return CGWindowListCopyWindowInfo(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements, kCGNullWindowID)


def frontmost_pid() -> int | None:
    """The process that owns the front-most window, or None when there is none. Raises
    FrontAppUnavailable when the framework is missing."""
    return pid_from_windows(_windows())


def frontmost_bundle_id() -> str | None:
    """The bundle id of the app owning the front-most window, or None when there is none. Raises
    FrontAppUnavailable when the frameworks are missing."""
    try:
        from AppKit import NSRunningApplication
    except ImportError as e:
        raise FrontAppUnavailable(str(e)) from e

    def lookup(pid: int) -> str | None:
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        bundle = app.bundleIdentifier() if app is not None else None
        return str(bundle) if bundle else None

    return bundle_from_windows(_windows(), lookup)


def resolve_mode(table: Iterable[tuple[str, str]], bundle_id: str | None, default: str) -> str:
    """The mode for `bundle_id`: its table entry, else `default`."""
    if not bundle_id:
        return default
    wanted = normalize_bundle_id(bundle_id)
    for key, mode in table:
        if key == wanted and mode in MODES:
            return mode
    return default


class StyleResolver:
    """Chooses the mode for one dictation, at the moment recording starts."""

    def __init__(self, table: Iterable[tuple[str, str]], default: str,
                 provider: Callable[[], str | None] | None = None) -> None:
        self.table = tuple(table)
        self.default = default
        # Looked up by name at call time, so a test can replace styles.frontmost_bundle_id.
        self.provider = provider or (lambda: frontmost_bundle_id())

    def mode_now(self) -> str:
        # With no table there is nothing to look up, so the frontmost app is not even read.
        if not self.table:
            return self.default
        try:
            bundle = self.provider()
        except Exception:  # noqa: BLE001 - a broken provider must never block a dictation
            return self.default
        return resolve_mode(self.table, bundle, self.default)

    def warmup(self) -> None:
        """Pay the framework import and one lookup now, not on the first press."""
        try:
            self.provider()
        except Exception:  # noqa: BLE001 - a missed warm-up costs time, never a dictation
            pass

    def describe(self) -> tuple[str | None, str, bool]:
        """(frontmost bundle id or None, the mode it would get, frameworks missing). For
        `sayso styles` only."""
        missing = False
        try:
            bundle = self.provider()
        except FrontAppUnavailable:
            bundle, missing = None, True
        except Exception:  # noqa: BLE001
            bundle = None
        return bundle, resolve_mode(self.table, bundle, self.default), missing
