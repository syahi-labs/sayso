"""The Styles and Settings pages and the sidebar, as plain data built from the settings. The
window draws exactly this; every control carries the action name it sends back."""
from __future__ import annotations

from dataclasses import dataclass

from typing import Callable

from ...config import CLEANUP_LIGHT, CLEANUP_OFF, CLEANUP_POLISHED, CLEANUP_STRENGTHS, Config
from ...factories import basic_replaces_ollama
from ..bar_model import SHOW_CHOICES, SHOW_TITLES
from . import text as t


# Actions. The window sends one of these with at most one value; `home.Home.act` checks both.
A_COPY, A_PASTE, A_DELETE = "history.copy", "history.paste", "history.delete"
A_ORIGINAL, A_SEARCH, A_DELETE_ALL = "history.original", "history.search", "history.delete_all"
A_USE_ORIGINAL, A_AGAIN = "history.use_original", "history.again"
A_ADD, A_REMOVE, A_REMOVE_ALL = "dictionary.add", "dictionary.remove", "dictionary.remove_all"
A_DICTIONARY_FOLDER = "dictionary.folder"
A_SCRIPT, A_STRENGTH = "styles.script", "styles.strength"
A_KEY, A_MODE, A_SPEECH, A_SERVER = "settings.key", "settings.mode", "settings.speech", "settings.server"
A_ORIGINAL_KEY = "settings.use_original"
A_TALKING = "settings.talking"
A_SMART, A_SMART_CANCEL = "settings.smart", "settings.smart_cancel"
A_BAR, A_SOUNDS, A_LOGIN, A_HISTORY = "settings.bar", "settings.sounds", "settings.login", "settings.history"
A_FOLDER = "settings.folder"

# The shortcut keys offered, as hotkey.chord values. Any other chord set by hand is shown as it is
# and kept until the person picks one of these.
KEY_CHORDS = {"fn_or_right_option": "<fn>|<alt_r>", "fn": "<fn>", "right_option": "<alt_r>"}
# auto and hold work with every key above. toggle cannot see Fn or tell right Option from left,
# so it is listed only when it is already the setting.
MODES = ("auto", "hold")
# The Use Original shortcuts offered, as hotkey.use_original values ("" is off). Neither clashes with
# a shortcut macOS lists or with Command-Z and Shift-Command-Z (undo and redo); Control-Command-V
# is left for Paste Last Transcript. Any other value set by hand is shown as it is and kept until
# the person picks one of these.
USE_ORIGINAL_CHORDS = {"ctrl_cmd_z": "<ctrl>+<cmd>+z", "ctrl_shift_cmd_z": "<ctrl>+<shift>+<cmd>+z",
                       "off": ""}
SPEECH_LOCAL, SPEECH_SERVER = "local", "server"
RETENTION = {"off": None, "7": 7, "30": 30, "90": 90, "forever": 0}


@dataclass(frozen=True)
class Choice:
    id: str
    title: str
    enabled: bool = True


@dataclass(frozen=True)
class Popup:
    action: str
    label: str                    # what VoiceOver reads for the pop-up
    choices: tuple[Choice, ...]
    selected: str


@dataclass(frozen=True)
class Switch:
    action: str
    title: str
    on: bool
    enabled: bool = True


@dataclass(frozen=True)
class Button:
    action: str
    title: str
    destructive: bool = False


@dataclass(frozen=True)
class SettingRow:
    id: str
    title: str
    desc: str
    note: str = ""                # a restart or approval note, shown under the description
    popups: tuple[Popup, ...] = ()
    switch: Switch | None = None
    buttons: tuple[Button, ...] = ()
    value: str = ""               # a plain value with nothing to click


@dataclass(frozen=True)
class AppStyle:
    app: str          # the app's name, or its bundle id when it is not on this Mac
    style: str
    bundle: str = ""  # shown as the tooltip


@dataclass(frozen=True)
class StylesPage:
    script_supported: bool
    script: str
    strengths: tuple[Choice, ...]
    strength: str
    strength_note: str
    apps: tuple[AppStyle, ...]
    apps_note: str


@dataclass(frozen=True)
class Tab:
    id: str
    title: str
    count: str


@dataclass(frozen=True)
class Sidebar:
    status: str
    tabs: tuple[Tab, ...]
    privacy: str


# ---- shared reads -------------------------------------------------------------------------------

def strength_of(cfg: Config) -> str:
    """What the clean-up does now: off when refine.strength says so or no tier runs, else read
    from the tier that runs it."""
    backend = cfg.refine.backend
    if cfg.refine.strength == CLEANUP_OFF or backend == "none":
        return CLEANUP_OFF
    if backend in ("smart", "openai"):
        return CLEANUP_POLISHED
    return CLEANUP_LIGHT


def on_own_server(cfg: Config) -> bool:
    return cfg.refine.backend == "openai"


def privacy_line(saved: Config, running: Config | None = None) -> str:
    """Every machine dictation can go to, now or after a restart: the running session's and the
    saved settings'. Choosing On This Mac does not stop audio going to a server until the session
    that sends it has stopped, so the line never gets ahead of what runs."""
    from ...doctor import THE_CLOUD, remote_hosts, uses_a_server

    hosts = list(remote_hosts(saved))
    for host in remote_hosts(running) if running is not None else ():
        if host not in hosts:
            hosts.append(host)
    if not hosts:
        here = uses_a_server(saved) or running is not None and uses_a_server(running)
        return t.PRIVACY_SERVER_HERE if here else t.PRIVACY_LOCAL
    if any(host.startswith(THE_CLOUD) for host in hosts):   # not a server the person chose
        template = t.PRIVACY_CLOUD
    else:
        template = t.PRIVACY_SERVER if len(hosts) == 1 else t.PRIVACY_SERVERS
    return template.format(hosts=" and ".join(hosts))


def script_supported(cfg: Config) -> bool:
    """Whether Styles offers "Language display" (refine.hindi_script). It follows the setup guide's
    Language display step (guide.HINDI_SCRIPT_STEP), so the two always offer the same choice, and
    the dictation output follows it (pipeline.wants_roman)."""
    from .. import guide

    return bool(guide.HINDI_SCRIPT_STEP) and hasattr(cfg.refine, "hindi_script")


def key_id(chord: str) -> str | None:
    wanted = "".join(chord.split()).lower()
    for kid, value in KEY_CHORDS.items():
        if value == wanted:
            return kid
    return None


def use_original_id(chord: str) -> str | None:
    """Which offered Use Original shortcut `chord` is, whatever order its keys are written in, or
    None for one set by hand (or one that cannot be read)."""
    from ...original import parse_shortcut

    try:
        wanted = parse_shortcut(chord)
    except ValueError:
        return None
    for uid, value in USE_ORIGINAL_CHORDS.items():
        if parse_shortcut(value) == wanted:
            return uid
    return None


def retention_id(cfg: Config) -> str:
    if not cfg.history.enabled:
        return "off"
    days = cfg.history.history_days
    if days == 0:
        return "forever"
    return str(days)


# ---- pages --------------------------------------------------------------------------------------

def styles_page(cfg: Config, *, smart_progress: str = "",
                app_name: Callable[[str], str] = lambda bundle: bundle) -> StylesPage:
    """`app_name` turns a bundle id into the app's name (the window asks macOS)."""
    strength = strength_of(cfg)
    note = t.STRENGTH_NOTES[strength]
    if strength == CLEANUP_POLISHED and on_own_server(cfg):
        note = t.STRENGTH_POLISHED_SERVER
    if basic_replaces_ollama(cfg):
        note = f"{note} {t.OLLAMA_REMOVED}"
    if smart_progress and strength != CLEANUP_POLISHED:
        note = t.STRENGTH_DOWNLOADING.format(progress=smart_progress)
    apps = tuple(AppStyle(app_name(bundle), t.APP_STYLE_TITLES.get(mode, mode), bundle)
                 for bundle, mode in cfg.refine.apps)
    if not apps:
        apps_note = t.BY_APP_NONE
    elif on_own_server(cfg):
        apps_note = ""
    else:
        apps_note = t.BY_APP_ONLY_SERVER
    return StylesPage(script_supported(cfg), getattr(cfg.refine, "hindi_script", ""),
                      tuple(Choice(s, t.STRENGTH_TITLES[s]) for s in CLEANUP_STRENGTHS), strength,
                      note, apps, apps_note)


def _shortcut_desc(cfg: Config) -> str:
    from ...hotkey import describe_chord

    keys = describe_chord(cfg.hotkey.chord)
    template = {"auto": t.SHORTCUT_AUTO, "hold": t.SHORTCUT_HOLD}.get(cfg.hotkey.mode,
                                                                      t.SHORTCUT_TOGGLE)
    return template.format(keys=keys)


def _restart_note(saved: Config, running: Config | None, fields) -> str:
    """The restart note when a setting read only at start differs from what the running session
    was started with (`Engine.cfg`; a clean-up change does not touch those parts)."""
    if running is None:
        return ""
    for section, key in fields:
        if getattr(getattr(saved, section), key) != getattr(getattr(running, section), key):
            return t.RESTART_NOTE
    return ""


def _speech_note(saved: Config, running: Config | None) -> str:
    """The server address matters only while one side uses a server."""
    if running is None:
        return ""
    if saved.stt.backend != running.stt.backend:
        return t.RESTART_NOTE
    if saved.stt.backend == "remote" and saved.stt.remote_url != running.stt.remote_url:
        return t.RESTART_NOTE
    return ""


def settings_rows(cfg: Config, *, running: Config | None, login_status: str,
                  smart_present: bool, smart_view=None, smart_size: str = "",
                  use_original_status: str = "", talking_ruled_out: str = "",
                  ) -> tuple[SettingRow, ...]:
    """`use_original_status` says whether the Use Original shortcut is registered: a
    global_shortcut status (TAKEN and the like), "" when it is or Sayso is not running.
    `talking_ruled_out` says why transcribe while talking can do nothing here
    (live.ruled_out_by), "" when it can."""
    from ...hotkey import describe_chord
    from ..menu_model import LOGIN_NEEDS_APPROVAL, LOGIN_ON, LOGIN_UNAVAILABLE

    rows: list[SettingRow] = []

    # Shortcut: the key and how it works. Read when Sayso starts.
    kid = key_id(cfg.hotkey.chord)
    keys = [Choice(k, t.KEY_TITLES[k]) for k in KEY_CHORDS]
    if kid is None:
        kid = "custom"
        keys.append(Choice(kid, describe_chord(cfg.hotkey.chord), enabled=False))
    modes = [Choice(m, t.MODE_TITLES[m]) for m in MODES]
    if cfg.hotkey.mode not in MODES:
        modes.append(Choice(cfg.hotkey.mode, t.MODE_TITLES.get(cfg.hotkey.mode, cfg.hotkey.mode),
                            enabled=False))
    rows.append(SettingRow(
        "shortcut", t.SHORTCUT, _shortcut_desc(cfg),
        note=_restart_note(cfg, running, (("hotkey", "chord"), ("hotkey", "mode"))),
        popups=(Popup(A_KEY, t.SHORTCUT_KEY_LABEL, tuple(keys), kid),
                Popup(A_MODE, t.SHORTCUT_MODE_LABEL, tuple(modes), cfg.hotkey.mode))))

    # Use Original: its own shortcut, applied at once (no restart).
    rows.append(_use_original_row(cfg, running, use_original_status))

    # Speech: on this Mac, or a server the person runs. Read when Sayso starts.
    on_server = cfg.stt.backend == "remote"
    if on_server:
        from ...refine.endpoint import host_of, shown_address

        url = cfg.stt.remote_url
        shown = shown_address(url)
        host = host_of(url) or url if shown == url else shown
        desc = t.SPEECH_SERVER_DESC.format(host=host)
    else:
        desc = t.SPEECH_LOCAL_DESC
    rows.append(SettingRow(
        "speech", t.SPEECH, desc,
        note=_speech_note(cfg, running),
        popups=(Popup(A_SPEECH, t.SPEECH, (
            Choice(SPEECH_LOCAL, t.SPEECH_LOCAL),
            Choice(SPEECH_SERVER, t.SPEECH_SERVER if on_server else t.SPEECH_SERVER_ASK)),
            SPEECH_SERVER if on_server else SPEECH_LOCAL),)))

    # Transcribe while talking (stt.transcribe_while_talking): applied from the next dictation, so
    # the restart note is there only while a change of where speech runs still waits for one. Where
    # it can do nothing the switch is dimmed and keeps showing the saved choice.
    rows.append(SettingRow(
        "talking", t.TALKING, t.TALKING_DESC,
        note=t.TALKING_RULED_OUT.get(talking_ruled_out)
        or _restart_note(cfg, running, (("stt", "backend"),)),
        switch=Switch(A_TALKING, t.TALKING, cfg.stt.transcribe_while_talking,
                      enabled=not talking_ruled_out)))

    # Polished clean-up: the one download. Not offered while the person's own server does it:
    # Download… there would change nothing.
    smart_desc = t.SMART_DESC.format(size=smart_size)
    if basic_replaces_ollama(cfg):
        smart_desc = f"{smart_desc} {t.OLLAMA_REMOVED}"
    if on_own_server(cfg) and smart_view is None:
        rows.append(SettingRow("smart", t.SMART, smart_desc, value=t.SMART_SERVER))
    elif smart_view is not None:
        progress = (t.SMART_VERIFYING if smart_view.state == "verifying"
                    else t.SMART_PROGRESS.format(percent=round(smart_view.fraction * 100)))
        rows.append(SettingRow("smart", t.SMART, smart_desc, value=progress,
                               buttons=(Button(A_SMART_CANCEL, t.SMART_CANCEL),)))
    elif smart_present:
        rows.append(SettingRow("smart", t.SMART, smart_desc, value=t.SMART_DOWNLOADED))
    else:
        rows.append(SettingRow("smart", t.SMART, smart_desc,
                               buttons=(Button(A_SMART, t.SMART_DOWNLOAD),)))

    # The recording bar (recording_bar.show) and the sound effects (audio.sound_effects).
    rows.append(SettingRow("bar_sounds", t.BAR_AND_SOUNDS, t.BAR_AND_SOUNDS_DESC,
                           popups=(Popup(A_BAR, t.BAR_LABEL,
                                         tuple(Choice(c, SHOW_TITLES[c]) for c in SHOW_CHOICES),
                                         cfg.recording_bar.show),),
                           switch=Switch(A_SOUNDS, t.SOUND_EFFECTS_SWITCH,
                                         cfg.audio.sound_effects)))

    # Open at Login.
    note = {LOGIN_NEEDS_APPROVAL: t.LOGIN_NEEDS_APPROVAL,
            LOGIN_UNAVAILABLE: t.LOGIN_UNAVAILABLE}.get(login_status, "")
    rows.append(SettingRow("login", t.LOGIN, t.LOGIN_DESC, note=note,
                           switch=Switch(A_LOGIN, t.LOGIN, login_status == LOGIN_ON,
                                         enabled=login_status != LOGIN_UNAVAILABLE)))

    # History: how long, or off. Both apply at once to the running session.
    rid = retention_id(cfg)
    choices = [Choice(r, t.RETENTION_TITLES[r]) for r in RETENTION]
    if rid not in RETENTION:
        choices.insert(-1, Choice(rid, t.RETENTION_OTHER.format(days=rid), enabled=False))
    rows.append(SettingRow(
        "history", t.HISTORY_SETTING, _history_desc(cfg),
        popups=(Popup(A_HISTORY, t.HISTORY_SETTING, tuple(choices), rid),)))
    return tuple(rows)


def _use_original_row(cfg: Config, running: Config | None, status: str) -> SettingRow:
    """A setting Sayso cannot use, or one that is also the dictation shortcut (as saved, or as
    the running Sayso still listens for it until it is reopened), leaves Use Original with no
    shortcut, and nothing else: the row says so and why, and dictation goes on as before. The
    same check as AppController.shortcut_wanted."""
    from ...original import DICTATION_KEYS, describe_shortcut, shortcut_issue

    chord = cfg.hotkey.use_original
    uid = use_original_id(chord)
    choices = [Choice(u, t.USE_ORIGINAL_TITLES[u]) for u in USE_ORIGINAL_CHORDS]
    if uid is None:
        uid = "custom"
        choices.insert(-1, Choice(uid, describe_shortcut(chord) or chord, enabled=False))
    issue = shortcut_issue(chord, cfg.hotkey.chord) or (
        shortcut_issue(chord, running.hotkey.chord) if running is not None else "")
    keys = "" if issue else describe_shortcut(chord)
    desc = t.USE_ORIGINAL_DESC.format(keys=keys) if keys else t.USE_ORIGINAL_OFF_DESC
    if issue:
        note = t.USE_ORIGINAL_CANNOT if issue == DICTATION_KEYS else t.USE_ORIGINAL_UNUSABLE
    else:
        note = t.USE_ORIGINAL_PROBLEMS.get(status, "") if keys else ""
    return SettingRow("use_original", t.USE_ORIGINAL_SHORTCUT, desc, note=note,
                      popups=(Popup(A_ORIGINAL_KEY, t.USE_ORIGINAL_SHORTCUT, tuple(choices), uid),))


def _history_desc(cfg: Config) -> str:
    from ...history import describe_retention

    if not cfg.history.enabled:
        return t.HISTORY_SETTING_OFF
    recordings, _ = describe_retention(True, cfg.history.keep_audio_days,
                                       cfg.history.recordings_days, cfg.history.history_days)
    if recordings == "not saved":
        audio = t.RECORDINGS_NOT_KEPT
    elif recordings == "kept forever":
        audio = t.RECORDINGS_KEPT_FOREVER
    else:
        audio = t.RECORDINGS_KEPT_DAYS.format(days=recordings.split()[1])
    return f"{t.HISTORY_KEPT} {audio}"


def sidebar(cfg: Config, *, status: str, history_count: int | None,
            word_count: int | None, running: Config | None = None) -> Sidebar:
    def count(n: int | None) -> str:
        return f"{n:,}" if n else ""

    tabs = (Tab(t.TAB_HISTORY, t.TAB_TITLES[t.TAB_HISTORY],
                count(history_count) if cfg.history.enabled else ""),
            Tab(t.TAB_DICTIONARY, t.TAB_TITLES[t.TAB_DICTIONARY], count(word_count)),
            Tab(t.TAB_STYLES, t.TAB_TITLES[t.TAB_STYLES], ""),
            Tab(t.TAB_SETTINGS, t.TAB_TITLES[t.TAB_SETTINGS], ""))
    return Sidebar(status, tabs, privacy_line(cfg, running))
