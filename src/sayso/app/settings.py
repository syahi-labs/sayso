"""Where the app keeps things, the settings it can change (the clean-up tier and sound effects),
and the Smart tier hook (the real one is in `smart.py`).

Writing config.toml changes one value in its text, not by loading and dumping the file, so the
comments and the order a person wrote stay exactly as they were."""
from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Protocol

from .. import config as config_module
from .errors import UnsafeSettingsChange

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


def _name(name: str) -> str:
    """A section or a setting as a person can type it in TOML: bare or in quotes."""
    return rf"""(?:{name}|"{name}"|'{name}')"""


# The value of a setting Sayso writes: a string in any of TOML's four quotes, or a word (true, 90).
_VALUE = "|".join((r'"""(?:[^\\]|\\[\s\S])*?"""', r"'''[\s\S]*?'''", r'"(?:[^"\\\n]|\\.)*"',
                   r"'[^'\n]*'", r"[^\s,#{}\[\]]+"))


def _edits(text: str, section: str, key: str, value: str) -> Iterator[str]:
    """`text` with one setting changed or added, in the form its section already has there. A line
    that looks like the setting or its section can be part of a multi-line string or a comment, so
    there is one result for each place that looks right, and the caller takes the first that reads
    as it should."""
    s, k = _name(section), _name(key)
    newline = "\r\n" if "\r\n" in text else "\n"
    setting = f"{key} = {value}"

    def under(at: int, line: str) -> str:
        """`text` with `line` added under the line that `at` is in."""
        at = re.compile(r"\r?\n|\Z").search(text, at).start()
        return f"{text[:at]}{newline}{line}{text[at:]}"

    # The setting is there, under [section], as section.key or in section = { ... }: change only its
    # value. (?= ) so that a value which starts inside a string cannot hide the real one after it.
    there = rf"(?:^|[{{,])[ \t]*(?:{s}[ \t]*\.[ \t]*)?{k}[ \t]*=[ \t]*"
    for m in re.finditer(rf"(?m){there}(?=({_VALUE}))", text):
        yield text[:m.start(1)] + value + text[m.end(1):]
    # It is not there. Under [section], add it last, or first when the end is inside a string.
    for m in re.finditer(rf"(?m)^[ \t]*\[[ \t]*{s}[ \t]*\]", text):
        rest = re.split(r"(?m)^[ \t]*\[", text[m.end():], maxsplit=1)[0].rstrip()
        while (last := rest.rfind("\n")) >= 0 and rest[last:].lstrip().startswith("#"):
            rest = rest[:last].rstrip()   # a comment at the end is about what comes next
        yield under(m.end() + len(rest), setting)
        yield under(m.end(), setting)
    # Among lines typed as section.key, add it after the last one, or before it when it goes on over
    # several lines.
    for m in reversed(list(re.finditer(rf"(?m)^[ \t]*{s}[ \t]*\.", text))):
        yield under(m.end(), f"{section}.{setting}")
        yield f"{text[:m.start()]}{section}.{setting}{newline}{text[m.start():]}"
    # In section = { ... }, add it at the end, after a comma unless there is nothing in it.
    for m in re.finditer(rf"(?m)^[ \t]*{s}[ \t]*=[ \t]*\{{.*", text):
        for brace in re.finditer("}", m[0]):
            at = m.start() + brace.start()
            for comma in (", ", " "):
                yield f"{text[:at].rstrip()}{comma}{setting} {text[at:]}"
    # The section is not there at all: add it at the end of the file, after one blank line.
    if text.strip():
        text += newline * (2 - text.endswith("\n") - text.endswith(newline * 2))
    yield f"{text}[{section}]{newline}{setting}{newline}"


def _reads_as(text: str, wanted: dict) -> bool:
    """Whether `text` is TOML that says exactly `wanted`, down to the kind of every value: Python
    calls 1 and true equal, and Sayso does not take one for the other."""
    def exact(data: dict) -> str:
        return json.dumps(data, sort_keys=True, default=repr)

    try:
        return exact(tomllib.loads(text)) == exact(wanted)
    except tomllib.TOMLDecodeError:
        return False


def set_config_value(path: Path, section: str, key: str, value: str | bool | int) -> None:
    """Set `key` of `[section]` in the TOML file at `path` to a string, a bool or a whole number,
    creating the file, the section or the key as needed. The setting keeps the form it was typed in
    (`section.key = value`, say), and everything else in the file stays as it is.

    The new text is read back before it replaces the file. If any other setting would change, or
    the file cannot be read to begin with, the file is left alone: `UnsafeSettingsChange`."""
    name = f"{section}.{key}"
    if isinstance(value, bool):
        rendered = "true" if value else "false"
    else:
        rendered = str(value) if isinstance(value, int) else f'"{_toml_escape(value)}"'
    try:
        # Not read_text, which would turn Windows line endings into plain ones.
        text = path.read_bytes().decode("utf-8") if path.exists() else ""
        data = tomllib.loads(text)
    except ValueError as exc:   # not UTF-8, or not TOML
        raise UnsafeSettingsChange(name) from exc
    if not isinstance(data.get(section, {}), dict):
        raise UnsafeSettingsChange(name)
    wanted = {**data, section: {**data.get(section, {}), key: value}}
    if _reads_as(text, wanted):
        return
    new = next((new for new in _edits(text, section, key, rendered) if _reads_as(new, wanted)), None)
    if new is None:
        raise UnsafeSettingsChange(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(new.encode("utf-8"))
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
