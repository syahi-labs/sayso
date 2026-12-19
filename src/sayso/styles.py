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


def frontmost_bundle_id() -> str | None:
    """The bundle id of the frontmost app, or None when it cannot be read. Needs no permission."""
    try:
        from AppKit import NSWorkspace
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        bundle = app.bundleIdentifier() if app is not None else None
    except Exception:  # noqa: BLE001 - not on a Mac, or AppKit missing: use the default mode
        return None
    return str(bundle) if bundle else None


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
                 provider: Callable[[], str | None] = frontmost_bundle_id) -> None:
        self.table = tuple(table)
        self.default = default
        self.provider = provider

    def mode_now(self) -> str:
        # With no table there is nothing to look up, so the frontmost app is not even read.
        if not self.table:
            return self.default
        try:
            bundle = self.provider()
        except Exception:  # noqa: BLE001 - a broken provider must never block a dictation
            return self.default
        return resolve_mode(self.table, bundle, self.default)

    def describe(self) -> tuple[str | None, str]:
        """(frontmost bundle id or None, the mode it would get). For `sayso styles` only."""
        try:
            bundle = self.provider()
        except Exception:  # noqa: BLE001
            bundle = None
        return bundle, resolve_mode(self.table, bundle, self.default)
