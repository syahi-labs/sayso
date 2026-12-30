"""Where the app keeps things, the settings it can change (the clean-up tier and sound effects),
and the Smart tier hook (the real one is in `smart.py`).

Writing config.toml changes one value in its text, not by loading and dumping the file, so the
comments and the order a person wrote stay exactly as they were."""
from __future__ import annotations

import errno
import json
import os
import re
import shutil
import stat
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Protocol

from .. import config as config_module
from .errors import SettingsDiskFull, SettingsNotRead, SettingsNotWritten, UnsafeSettingsChange
from .home.text import STRENGTH_TITLES

TIER_BASIC, TIER_SMART, TIER_POWER = "basic", "smart", "power"
# The tiers a person chooses from. "power" is a server of their own (refine.backend = "openai"),
# which only the settings file can turn on.
TIERS = (TIER_BASIC, TIER_SMART)
# What a person reads: the names of the Sayso window. "basic" and "smart" are for the settings file
# and the code.
TIER_LABELS = {TIER_BASIC: STRENGTH_TITLES[config_module.CLEANUP_LIGHT],
               TIER_SMART: STRENGTH_TITLES[config_module.CLEANUP_POLISHED]}
# tier -> the value of refine.backend.
TIER_BACKENDS = {TIER_BASIC: "basic", TIER_SMART: "smart", TIER_POWER: "openai"}


def smart_size() -> str:
    """The Smart download's size, from the pinned file size, so every place says one figure."""
    from ..refine import smart_model
    from .download import format_bytes

    return format_bytes(smart_model.SIZE)


def tier_title(tier: str, smart_present: bool, *, own_server: bool = False) -> str:
    """A tier's menu title. An ellipsis where choosing it asks something first: the Smart
    download. `own_server`: the settings name a server of the person's own. Polished in the window
    then keeps the server, and the row in the menu replaces it, so the row says where it runs."""
    title = TIER_LABELS[tier]
    if tier == TIER_SMART and own_server:
        title += " on This Mac"
    if tier == TIER_SMART and not smart_present:
        title += f" ({smart_size()} Download)…"
    return title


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
    return os.path.exists(guide_marker())   # no, too, when Sayso may not look into the folder


def mark_guide_seen() -> None:
    try:
        guide_marker().parent.mkdir(parents=True, exist_ok=True)
        guide_marker().write_text("1\n", encoding="utf-8")
    except OSError:
        pass   # showing the guide again next launch is the harmless failure


def tier_of(backend: str) -> str | None:
    """The tier a `refine.backend` value stands for. None only when clean-up is off (`none`) or the
    value is unknown."""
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


# A string in any of TOML's four quotes. A long one can end with one or two quotes of its own, so
# only the last three close it.
_STRING = "|".join((r'"""(?:[^\\]|\\[\s\S])*?"""(?!")', r"'''[\s\S]*?'''(?!')",
                    r'"(?:[^"\\]|\\.)*"', r"'[^']*'"))
# The value of a setting Sayso writes: a string, or a word (true, 90).
_VALUE = _STRING + r"|[^\s,#}]+"


def _closing_brace(text: str, at: int) -> int | None:
    """Where the { } that opens at `at` ends, which is some lines further on when a list in it goes
    on that long. A brace in a string or in a comment does not count."""
    depth = 0
    for m in re.compile(rf"{_STRING}|#.*|[{{}}]").finditer(text, at):
        depth += {"{": 1, "}": -1}.get(m[0], 0)
        if depth == 0:
            return m.start()
    return None


def _edits(text: str, section: str, key: str, value: str) -> Iterator[str]:
    """`text` with one setting changed or added, in the form its section already has there. A line
    that looks like the setting or its section can be part of a multi-line string or a comment, so
    there is one result for each place that looks right, and the caller takes the first that reads
    as it should."""
    s, k = _name(section), _name(key)
    newline = "\r\n" if "\r\n" in text else "\n"
    setting = f"{key} = {value}"

    def under(at: int, line: str) -> str:
        """`text` with `line` added under the line that `at` is in, which keeps its own ending."""
        end = re.compile(r"\r?\n|\Z").search(text, at)
        return f"{text[:end.start()]}{end[0] or newline}{line}{text[end.start():]}"

    def free(line: re.Match) -> bool:
        """Whether there is no comment right under this line, which could be about it."""
        return not re.compile(r"\n[ \t]*#").match(line.string, line.end())

    # The setting is there, under [section], as section.key or in section = { ... }: change only its
    # value. (?= ) so that a value which starts inside a string cannot hide the real one after it.
    there = rf"(?:^|[{{,])[ \t]*(?:{s}[ \t]*\.[ \t]*)?{k}[ \t]*=[ \t]*"
    for m in re.finditer(rf"(?m){there}(?=({_VALUE}))", text):
        yield text[:m.start(1)] + value + text[m.end(1):]
    # It is not there, so add it, but not between a comment and the setting it is about.
    # Under [section], add it after the last line that is free, or first when there is none or that
    # one is inside a longer value.
    for m in re.finditer(rf"(?m)^[ \t]*\[[ \t]*{s}[ \t]*\]", text):
        rest = re.split(r"(?m)^[ \t]*\[", text[m.end():], maxsplit=1)[0]
        lines = [x.start() for x in re.finditer(r"(?m)^[ \t]*[^\s#].*$", rest) if free(x)]
        for at in (*lines[-1:], 0):
            yield under(m.end() + at, setting)
    # Among lines typed as section.key, add it after the last one that is free. Or before the first,
    # when none is or the value goes on over several lines: above its comment, unless that is the end
    # of a string.
    lines = list(re.finditer(rf"(?m)^[ \t]*{s}[ \t]*\..*$", text))
    for m in filter(free, reversed(lines)):
        yield under(m.start(), f"{section}.{setting}")
    for m in lines:
        above = re.search(r"(?m)(^[ \t]*#.*\n)*\Z", text[:m.start()]).start()
        for at in dict.fromkeys((above, m.start())):
            yield f"{text[:at]}{section}.{setting}{newline}{text[at:]}"
    # In section = { ... }, add it at the end, after a comma unless there is nothing in it.
    for m in re.finditer(rf"(?m)^[ \t]*{s}[ \t]*=[ \t]*(?=\{{)", text):
        if at := _closing_brace(text, m.end()):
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
        return exact(config_module.read_toml(text)) == exact(wanted)
    except ValueError:
        return False


def models_folder(path: Path) -> str:
    """`stt.whispercpp_models_dir` alone, from a settings file that cannot be used because of
    another setting. "" when it is not there, when it is what is wrong, or when the file cannot be
    read at all."""
    try:
        data = config_module.read_toml(path.read_text(encoding="utf-8"))
        folder = data["stt"]["whispercpp_models_dir"]
        Path(str(folder).strip()).expanduser()
    # RuntimeError: "~" with the name of a user this Mac does not have.
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return ""
    return folder if isinstance(folder, str) else ""


def _write_new(path: Path, data: bytes) -> None:
    """A new file at `path`, for its owner only (mode 0600)."""
    with open(path, "xb", opener=config_module.open_private) as f:
        f.write(data)


def _locked(path: Path) -> bool:
    """Whether the file is locked in Finder (Get Info, Locked): macOS then refuses to replace it."""
    flags = getattr(path.stat(), "st_flags", 0) if path.exists() else 0
    return bool(flags & (stat.UF_IMMUTABLE | stat.SF_IMMUTABLE))


def _not_saved(name: str, exc: OSError) -> SettingsNotWritten:
    """What to say about a choice that macOS did not let Sayso write."""
    return (SettingsDiskFull if exc.errno == errno.ENOSPC else SettingsNotWritten)(name)


def set_config_value(path: Path, section: str, key: str, value: str | bool | int, *,
                     only_check: bool = False) -> None:
    """Set `key` of `[section]` in the TOML file at `path` to a string, a bool or a whole number,
    creating the file, the section or the key as needed. The setting keeps the form it was typed in
    (`section.key = value`, say), and everything else in the file stays as it is.

    The new text is read back before it replaces the file. If any other setting would change, or
    the file has a mistake to begin with, the file is left alone: `UnsafeSettingsChange`. So it is
    when Sayso may not read it (`SettingsNotRead`), when it or its folder cannot be written to
    (`SettingsNotWritten`) and when the disk is full (`SettingsDiskFull`).

    With `only_check` nothing changes, and what would stop the change is raised all the same.

    On a true fresh install the starter settings are written first. The first launch does that, but
    it may not have been able to, and a file with nothing but this choice in it would keep the
    history forever, not for 90 days."""
    name = f"{section}.{key}"
    if config_module.lost_behind_a_link(path):   # a new file would not hold what the old one says
        raise SettingsNotRead(name)
    if path == config_module.DEFAULT_CONFIG_PATH and not only_check:
        try:
            config_module.seed_if_new(path)
        except OSError as exc:   # not on without them: there may be room again a moment later
            raise _not_saved(name, exc) from exc
    path = path.resolve()   # a link (to a file kept with other dotfiles, say) stays one
    if isinstance(value, bool):
        rendered = "true" if value else "false"
    else:
        rendered = str(value) if isinstance(value, int) else f'"{_toml_escape(value)}"'
    try:
        # Not read_text, which would turn Windows line endings into plain ones. It also does so to a
        # CR on its own, and that is needed: Sayso can read such a file, but TOML does not allow it.
        text = path.read_bytes().decode("utf-8") if path.exists() else ""
        text = re.sub(r"\r(?!\n)", "\n", text)
        data = config_module.read_toml(text)
    except ValueError as exc:   # not UTF-8, or not TOML
        raise UnsafeSettingsChange(name) from exc
    except OSError as exc:
        raise SettingsNotRead(name) from exc
    if not isinstance(data.get(section, {}), dict):
        raise UnsafeSettingsChange(name)
    wanted = {**data, section: {**data.get(section, {}), key: value}}
    if _reads_as(text, wanted):
        return
    new = next((new for new in _edits(text, section, key, rendered) if _reads_as(new, wanted)), None)
    if new is None:
        raise UnsafeSettingsChange(name)
    tmp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.unlink(missing_ok=True)   # one left from an earlier try can be read-only
        _write_new(tmp, new.encode("utf-8"))
        if only_check:
            if _locked(path):
                raise PermissionError(errno.EPERM, "locked")
            tmp.unlink()
            return
        if path.exists():
            shutil.copymode(path, tmp)   # who may read the file stays as it was
        os.replace(tmp, path)
    except OSError as exc:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise _not_saved(name, exc) from exc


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
        on_message("Polished clean-up is not available in this version yet.")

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
    return [TierChoice(tier, tier_title(tier, smart_present, own_server=current == TIER_POWER),
                       current == tier, True)
            for tier in TIERS]
