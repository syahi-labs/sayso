"""Where the app keeps things, the one setting it can change (the clean-up tier), and the Smart
tier hook.

Writing config.toml is done line by line, not by loading and dumping the file, so the comments and
the order a person wrote stay exactly as they were."""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .. import config as config_module

TIER_BASIC, TIER_SMART, TIER_POWER = "basic", "smart", "power"
TIERS = (TIER_BASIC, TIER_SMART, TIER_POWER)
TIER_LABELS = {TIER_BASIC: "Basic", TIER_SMART: "Smart", TIER_POWER: "Power"}
# tier -> the value of refine.backend the menu writes. Smart has no backend yet: another change
# adds it. Power stands for two backends (see POWER_BACKENDS); the menu writes "ollama".
TIER_BACKENDS = {TIER_BASIC: "basic", TIER_POWER: "ollama"}
# Every refine.backend value that is the Power tier: Ollama, or any OpenAI-compatible server.
POWER_BACKENDS = ("ollama", "openai")
SMART_DOWNLOAD_LABEL = "Download (about 400 MB)"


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


_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")


def set_config_value(path: Path, section: str, key: str, value: str) -> None:
    """Set `key = "value"` under `[section]` in the TOML file at `path`, creating the file,
    the section or the key as needed. `value` is a plain string. Other lines are left alone."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = text.splitlines()
    rendered = f'{key} = "{value}"'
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
    """The Smart clean-up tier. A later change supplies the real one; this build has a stub."""

    def present(self) -> bool: ...
    def select(self) -> str:
        """Called when the user chooses Smart. Returns a sentence for the status line."""
        ...


class StubSmartHook:
    def present(self) -> bool:
        return False

    def select(self) -> str:
        return "Smart clean-up is not available in this version yet."


@dataclass(frozen=True)
class TierChoice:
    tier: str
    title: str
    checked: bool
    enabled: bool


def tier_choices(backend: str, smart_present: bool) -> list[TierChoice]:
    current = tier_of(backend)
    out = []
    for tier in TIERS:
        title = TIER_LABELS[tier]
        if tier == TIER_SMART and not smart_present:
            title = f"{title}: {SMART_DOWNLOAD_LABEL}"
        out.append(TierChoice(tier, title, current == tier, True))
    return out
