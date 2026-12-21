"""The Styles and Settings pages and the sidebar, as plain data built from the settings. The
window draws exactly this; every control carries the action name it sends back."""
from __future__ import annotations

from dataclasses import dataclass

from ...config import CLEANUP_LIGHT, CLEANUP_OFF, CLEANUP_POLISHED, CLEANUP_STRENGTHS, Config
from . import text as t

# Actions. The window sends one of these with at most one value; `home.Home.act` checks both.
A_COPY, A_PASTE, A_DELETE = "history.copy", "history.paste", "history.delete"
A_ORIGINAL, A_SEARCH, A_DELETE_ALL = "history.original", "history.search", "history.delete_all"
A_ADD, A_REMOVE, A_REMOVE_ALL = "dictionary.add", "dictionary.remove", "dictionary.remove_all"
A_SCRIPT, A_STRENGTH = "styles.script", "styles.strength"
A_KEY, A_MODE, A_SPEECH, A_SERVER = "settings.key", "settings.mode", "settings.speech", "settings.server"
A_SMART, A_SMART_CANCEL = "settings.smart", "settings.smart_cancel"
A_BAR, A_SOUNDS, A_LOGIN, A_HISTORY = "settings.bar", "settings.sounds", "settings.login", "settings.history"
A_FOLDER = "settings.folder"

# The shortcut keys offered, as hotkey.chord values. Any other chord set by hand is shown as it is
# and kept until the person picks one of these.
KEY_CHORDS = {"fn_or_right_option": "<fn>|<alt_r>", "fn": "<fn>", "right_option": "<alt_r>"}
# auto and hold work with every key above. toggle cannot see Fn or tell right Option from left,
# so it is listed only when it is already the setting.
MODES = ("auto", "hold")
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
    app: str
    style: str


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

def strength_of(backend: str) -> str:
    """What the clean-up does now, read from the tier that runs it."""
    if backend == "none":
        return CLEANUP_OFF
    if backend in ("smart", "ollama", "openai"):
        return CLEANUP_POLISHED
    return CLEANUP_LIGHT


def privacy_line(cfg: Config) -> str:
    from ...doctor import remote_hosts

    hosts = remote_hosts(cfg)
    if not hosts:
        return t.PRIVACY_LOCAL
    return t.PRIVACY_SERVER.format(hosts=" and ".join(hosts))


def script_supported(cfg: Config) -> bool:
    """Whether this build can write how Hindi words are written (refine.hindi_script)."""
    return hasattr(cfg.refine, "hindi_script")


def bar_choices() -> tuple[tuple[str, ...], dict[str, str]] | None:
    """The recording bar's settings, when this build has a recording bar."""
    try:
        from ..bar_model import SHOW_CHOICES, SHOW_TITLES
    except ImportError:
        return None
    return tuple(SHOW_CHOICES), dict(SHOW_TITLES)


def key_id(chord: str) -> str | None:
    wanted = "".join(chord.split()).lower()
    for kid, value in KEY_CHORDS.items():
        if value == wanted:
            return kid
    return None


def retention_id(cfg: Config) -> str:
    if not cfg.history.enabled:
        return "off"
    days = cfg.history.history_days
    if days == 0:
        return "forever"
    return str(days)


# ---- pages --------------------------------------------------------------------------------------

def styles_page(cfg: Config, *, smart_progress: str = "") -> StylesPage:
    strength = strength_of(cfg.refine.backend)
    note = t.STRENGTH_NOTES[strength]
    if smart_progress and strength != CLEANUP_POLISHED:
        note = t.STRENGTH_DOWNLOADING.format(progress=smart_progress)
    apps = tuple(AppStyle(bundle, t.APP_STYLE_TITLES.get(mode, mode)) for bundle, mode in cfg.refine.apps)
    if not apps:
        apps_note = t.BY_APP_NONE
    elif cfg.refine.backend in ("ollama", "openai"):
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
    """The restart note when a setting read only at start differs from what is running."""
    if running is None:
        return ""
    for section, key in fields:
        if getattr(getattr(saved, section), key) != getattr(getattr(running, section), key):
            return t.RESTART_NOTE
    return ""


def settings_rows(cfg: Config, *, running: Config | None, login_status: str,
                  smart_present: bool, smart_view=None, smart_size: str = "") -> tuple[SettingRow, ...]:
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
        popups=(Popup(A_KEY, t.SHORTCUT, tuple(keys), kid),
                Popup(A_MODE, t.SHORTCUT, tuple(modes), cfg.hotkey.mode))))

    # Speech: on this Mac, or a server the person runs. Read when Sayso starts.
    on_server = cfg.stt.backend == "remote"
    if on_server:
        from ...refine.endpoint import host_of

        desc = t.SPEECH_SERVER_DESC.format(host=host_of(cfg.stt.remote_url) or cfg.stt.remote_url)
    else:
        desc = t.SPEECH_LOCAL_DESC
    rows.append(SettingRow(
        "speech", t.SPEECH, desc,
        note=_restart_note(cfg, running, (("stt", "backend"), ("stt", "remote_url"))),
        popups=(Popup(A_SPEECH, t.SPEECH, (
            Choice(SPEECH_LOCAL, t.SPEECH_LOCAL),
            Choice(SPEECH_SERVER, t.SPEECH_SERVER if on_server else t.SPEECH_SERVER_ASK)),
            SPEECH_SERVER if on_server else SPEECH_LOCAL),)))

    # Smart clean-up: the one download.
    smart_desc = t.SMART_DESC.format(size=smart_size)
    if smart_view is not None:
        progress = (t.SMART_VERIFYING if smart_view.state == "verifying"
                    else t.SMART_PROGRESS.format(percent=round(smart_view.fraction * 100)))
        rows.append(SettingRow("smart", t.SMART, smart_desc, value=progress,
                               buttons=(Button(A_SMART_CANCEL, t.SMART_CANCEL),)))
    elif smart_present:
        rows.append(SettingRow("smart", t.SMART, smart_desc, value=t.SMART_DOWNLOADED))
    else:
        rows.append(SettingRow("smart", t.SMART, smart_desc,
                               buttons=(Button(A_SMART, t.SMART_DOWNLOAD),)))

    # The recording bar (when this build has one) and the sound effects.
    sounds = Switch(A_SOUNDS, t.SOUND_EFFECTS_SWITCH, cfg.audio.sound_effects)
    bar = bar_choices()
    bar_cfg = getattr(cfg, "recording_bar", None)
    if bar is not None and bar_cfg is not None:
        choices, titles = bar
        rows.append(SettingRow("bar_sounds", t.BAR_AND_SOUNDS, t.BAR_AND_SOUNDS_DESC,
                               popups=(Popup(A_BAR, t.BAR_AND_SOUNDS,
                                             tuple(Choice(c, titles[c]) for c in choices),
                                             bar_cfg.show),),
                               switch=sounds))
    else:
        rows.append(SettingRow("bar_sounds", t.SOUNDS_ONLY, t.SOUNDS_ONLY_DESC, switch=sounds))

    # Open at Login.
    note = {LOGIN_NEEDS_APPROVAL: t.LOGIN_NEEDS_APPROVAL,
            LOGIN_UNAVAILABLE: t.LOGIN_UNAVAILABLE}.get(login_status, "")
    rows.append(SettingRow("login", t.LOGIN, t.LOGIN_DESC, note=note,
                           switch=Switch(A_LOGIN, t.LOGIN, login_status == LOGIN_ON,
                                         enabled=login_status != LOGIN_UNAVAILABLE)))

    # History: how long, or off. Off and on are read when Sayso starts; how long applies at once.
    rid = retention_id(cfg)
    choices = [Choice(r, t.RETENTION_TITLES[r]) for r in RETENTION]
    if rid not in RETENTION:
        choices.insert(-1, Choice(rid, t.RETENTION_OTHER.format(days=rid), enabled=False))
    rows.append(SettingRow(
        "history", t.HISTORY_SETTING, _history_desc(cfg),
        note=_restart_note(cfg, running, (("history", "enabled"),)),
        popups=(Popup(A_HISTORY, t.HISTORY_SETTING, tuple(choices), rid),)))
    return tuple(rows)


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
            word_count: int | None) -> Sidebar:
    def count(n: int | None) -> str:
        return f"{n:,}" if n else ""

    tabs = (Tab(t.TAB_HISTORY, t.TAB_TITLES[t.TAB_HISTORY],
                count(history_count) if cfg.history.enabled else ""),
            Tab(t.TAB_DICTIONARY, t.TAB_TITLES[t.TAB_DICTIONARY], count(word_count)),
            Tab(t.TAB_STYLES, t.TAB_TITLES[t.TAB_STYLES], ""),
            Tab(t.TAB_SETTINGS, t.TAB_TITLES[t.TAB_SETTINGS], ""))
    return Sidebar(status, tabs, privacy_line(cfg))
