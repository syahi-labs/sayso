"""Where the app keeps things, the settings it can change (the clean-up tier and sound effects),
and the Smart tier hook (the real one is in `smart.py`).

Writing config.toml is done line by line, not by loading and dumping the file, so the comments and
the order a person wrote stay exactly as they were."""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from .. import config as config_module

TIER_BASIC, TIER_SMART, TIER_POWER = "basic", "smart", "power"
TIERS = (TIER_BASIC, TIER_SMART, TIER_POWER)
# What a person sees. The "power" tier is shown as Custom Server: Ollama or another
# OpenAI-compatible server the user runs. The internal name stays "power".
TIER_LABELS = {TIER_BASIC: "Basic", TIER_SMART: "Smart", TIER_POWER: "Custom Server"}
# tier -> the value of refine.backend the menu writes. Power stands for two backends (see
# POWER_BACKENDS); the menu writes "ollama".
TIER_BACKENDS = {TIER_BASIC: "basic", TIER_SMART: "smart", TIER_POWER: "ollama"}
# Every refine.backend value that is the Power tier: Ollama, or any OpenAI-compatible server.
POWER_BACKENDS = ("ollama", "openai")


def smart_size() -> str:
    """The Smart download's size, from the pinned file size, so every place says one figure."""
    from ..refine import smart_model
    from .download import format_bytes

    return format_bytes(smart_model.SIZE)


def tier_title(tier: str, smart_present: bool) -> str:
    """A tier's menu title. An ellipsis where choosing it asks or explains something first:
    the Smart download, and the Custom Server note."""
    if tier == TIER_SMART and not smart_present:
        return f"Smart ({smart_size()} Download)…"
    if tier == TIER_POWER:
        return f"{TIER_LABELS[tier]}…"
    return TIER_LABELS[tier]


def settings_dir() -> Path:
    """The folder `config.toml` lives in (`~/.config/sayso`)."""
    return config_module.DEFAULT_CONFIG_PATH.parent


def app_support_dir() -> Path:
    """`~/Library/Application Support/Sayso` on a Mac, the XDG data folder elsewhere. The same
    parent the speech models use."""
    home = Path(os.path.expanduser("~"))
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "Sayso"
    data = os.environ.get("XDG_DATA_HOME")
    return (Path(data) if data else home / ".local" / "share") / "sayso"


def guide_marker() -> Path:
    return app_support_dir() / "guide-seen"


def guide_state_path() -> Path:
    """Where the setup guide keeps what the person did (welcomed, chose a script, tried it)."""
    return app_support_dir() / "guide-state.json"


def guide_seen() -> bool:
    return guide_marker().exists()


def mark_guide_seen() -> None:
    try:
        guide_marker().parent.mkdir(parents=True, exist_ok=True)
        guide_marker().write_text("1\n", encoding="utf-8")
    except OSError:
        pass   # showing the guide again next launch is the harmless failure


def tier_of(backend: str) -> str | None:
    """The tier a `refine.backend` value stands for. Both Power backends (ollama and openai)
    are Power. None only when clean-up is off (`none`) or the value is unknown."""
    if backend in POWER_BACKENDS:
        return TIER_POWER
    for tier, value in TIER_BACKENDS.items():
        if value == backend:
            return tier
    return None


def _toml_escape(value: str) -> str:
    """`value` as the inside of a TOML basic string: a backslash, a quote and every control
    character escaped, so a value typed in the Sayso window can never end the string early."""
    out = []
    for ch in value:
        if ch in ('"', "\\"):
            out.append("\\" + ch)
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    return "".join(out)


_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")


def set_config_value(path: Path, section: str, key: str, value: str | bool | int) -> None:
    """Set `key = "value"` (or `key = true` for a bool, `key = 90` for a whole number) under
    `[section]` in the TOML file at `path`, creating the file, the section or the key as needed.
    A string value is a plain string. Other lines are left alone."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = text.splitlines()
    if isinstance(value, bool):
        rendered = f"{key} = {'true' if value else 'false'}"
    elif isinstance(value, int):
        rendered = f"{key} = {value}"
    else:
        rendered = f'{key} = "{_toml_escape(value)}"'
    key_line = re.compile(rf"^\s*{re.escape(key)}\s*=")
    in_section, section_end, done, has_section = False, None, False, False
    for i, line in enumerate(lines):
        m = _SECTION.match(line)
        if m:
            has_section = has_section or m.group(1).strip() == section
            if in_section and section_end is None:
                section_end = i
            in_section = m.group(1).strip() == section
            continue
        if in_section and key_line.match(line):
            lines[i] = rendered
            done = True
            break
    if not done:
        if has_section:
            if section_end is None:
                section_end = len(lines)
            # keep a blank line that separates this section from the next one
            at = section_end
            while at > 0 and not lines[at - 1].strip():
                at -= 1
            lines.insert(at, rendered)
        else:
            if lines and lines[-1].strip():
                lines.append("")
            lines += [f"[{section}]", rendered]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class SmartHook(Protocol):
    """The Smart clean-up tier: its model, its download and the checks before it is switched on.
    The real one is `app.smart.SmartModelHook`; `StubSmartHook` says Smart is not there."""

    def present(self) -> bool: ...
    def view(self):
        """A `download.DownloadView` while the model is downloading, else None."""
        ...
    def select(self, on_ready: Callable[[], None], on_message: Callable[[str], None]) -> None:
        """Called when the user chooses Smart. Calls `on_ready` (any thread) when Smart may be
        switched on, and `on_message` with a sentence to show the user."""
        ...
    def cancel(self) -> None: ...
    def unwant(self) -> None:
        """The user chose another tier: a running download carries on but will not switch."""
        ...
    def claim(self) -> bool:
        """Called on the main thread right before switching to Smart. True once if the user still
        wants Smart (reads and clears that under a lock), else False and nothing switches."""
        ...


class StubSmartHook:
    def present(self) -> bool:
        return False

    def view(self):
        return None

    def select(self, on_ready: Callable[[], None], on_message: Callable[[str], None]) -> None:
        on_message("Smart clean-up is not available in this version yet.")

    def cancel(self) -> None:
        pass

    def unwant(self) -> None:
        pass

    def claim(self) -> bool:
        return False


@dataclass(frozen=True)
class TierChoice:
    tier: str
    title: str
    checked: bool
    enabled: bool


def tier_choices(backend: str, smart_present: bool) -> list[TierChoice]:
    current = tier_of(backend)
    return [TierChoice(tier, tier_title(tier, smart_present), current == tier, True)
            for tier in TIERS]
