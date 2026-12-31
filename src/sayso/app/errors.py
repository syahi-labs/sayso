"""Plain-English errors for the menu. A person sees a sentence and what to do, never a traceback.

`friendly_error` takes an exception or the error text of a history record and picks one of a few
kinds. The technical text is kept apart (`detail`) for the Check Setup window; it never goes in the
menu."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, replace

from .. import access, status

# Kinds. The menu offers a fix button for the kinds that have an action.
MIC_MISSING = "mic_missing"            # no microphone is connected or selected
MIC_PERMISSION = "mic_permission"      # a microphone exists but gives us nothing
MIC_NO_SOUND = "mic_no_sound"          # allowed, but this press heard nothing (waking headset)
MIC_STUCK = "mic_stuck"                # macOS keeps it since an earlier recording (recorder.stuck)
HOTKEY_PERMISSION = "hotkey_permission"  # Accessibility (see access.py) or Input Monitoring is missing
# From macOS 27.3 on: copied, not pasted, because Sayso is allowed for chosen apps only, or not at
# all. And either of the two while there is no dictation yet.
PASTE_LIMITED, PASTE_NOT_ALLOWED = "paste_limited", "paste_not_allowed"
NO_FULL_ACCESS = "no_full_access"
MODEL_MISSING = "model_missing"
OUT_OF_MEMORY = "out_of_memory"
BAD_CONFIG = "bad_config"
SETTINGS_NOT_SAVED = "settings_not_saved"  # a choice that could have damaged the settings file
SETTINGS_NOT_WRITTEN = "settings_not_written"  # the settings folder or the file in it is locked
SETTINGS_DISK_FULL = "settings_disk_full"
SETTINGS_NOT_READ = "settings_not_read"    # Sayso may not open the settings file
DICTIONARY_UNREADABLE = "dictionary_unreadable"  # Sayso runs, without the words in that file
ENDED = "ended"                        # not running, with nothing wrong
OTHER = "other"

# What the "fix" button of each kind does. The shell maps these to real actions.
ACTION_OPEN_GUIDE = "guide"
ACTION_OPEN_SETTINGS_FOLDER = "settings_folder"
ACTION_CHECK_SETUP = "check_setup"
ACTION_RETRY = "retry"
ACTION_OPEN_DICTIONARY = "dictionary"
ACTION_RESTART = "restart"


class ConfigError(RuntimeError):
    """The settings file is unusable. The message is one sentence naming the setting."""


class ServerAddress(ConfigError):
    """The settings name a server address Sayso will not use. The message is the sentence a person
    is shown (refine.endpoint): it never holds the address."""


class SettingsUnreadable(ConfigError):
    """The settings file cannot be opened, or not be made at the first launch, so nobody knows what
    it says. The message is the class of the error macOS gave."""


ADDRESS_TITLES = {"stt.remote_url": "Your speech server address cannot be used",
                  "refine.base_url": "Your clean-up server address cannot be used"}


class UnsafeSettingsChange(ValueError):
    """A setting could not be changed without harm to the rest of the settings file, or the file
    already has a mistake. It was left as it was. The message names the setting."""


class SettingsNotWritten(OSError):
    """The settings file or its folder could not be written to. The message names the setting."""


class SettingsDiskFull(SettingsNotWritten):
    """The disk has no room for the new settings file. The message names the setting."""


class SettingsNotRead(OSError):
    """The settings file could not be read, so it was left as it was. The message names the
    setting."""


@dataclass(frozen=True)
class FriendlyError:
    kind: str
    title: str          # one line, shown in the menu
    help: str           # what to do, a sentence or two, shown in Check Setup
    action: str         # one of the ACTION_ constants
    action_label: str
    detail: str = ""    # exception class and message, for Check Setup only
    more: str = ""      # a second line under the title in the menu, for what cannot wait
    # About a press that was refused before: no new result comes with it (`AppState.fail`).
    of_refused: bool = field(default=False, compare=False)


# The setup guide leaves this sentence out: it is open already.
OPEN_GUIDE_TO_DOWNLOAD = "Choose Open Setup Guide to download it."
# These stand for the setting as this macOS names it (`make_error`).
ALLOW_SAYSO, SETTING = "{allow Sayso}", "{setting}"
# This one for the sentence about the last dictation, or for nothing (`mic_stuck`).
LAST_DICTATION = "{last dictation}"

_MESSAGES = {
    MIC_MISSING: ("No microphone found",
                  "Connect a microphone, or choose one in System Settings > Sound > Input. "
                  "Then choose Try Again.",
                  ACTION_RETRY, "Try Again"),
    MIC_PERMISSION: ("No audio from the microphone",
                     "Turn on Sayso in System Settings > Privacy & Security > Microphone. "
                     "If it is already on, check that the microphone is not muted.",
                     ACTION_OPEN_GUIDE, "Open Setup Guide"),
    MIC_NO_SOUND: ("No sound from the microphone",
                   status.TEXT[status.MIC_NO_SOUND] + " If it keeps happening, quit and reopen "
                   "Sayso, and check the input in System Settings > Sound.",
                   ACTION_CHECK_SETUP, "Check Setup…"),
    MIC_STUCK: ("macOS did not let go of the microphone",
                status.TEXT[status.MIC_STUCK] + LAST_DICTATION + " Choose Restart Sayso in the "
                "Sayso menu.",
                ACTION_RESTART, "Restart Sayso"),
    HOTKEY_PERMISSION: ("Sayso cannot detect your shortcut",
                        ALLOW_SAYSO + " and Input Monitoring, then choose Try Again. If it still "
                        "does not work, quit and reopen Sayso. If another app has Secure Keyboard "
                        "Entry on, turn it off.",
                        ACTION_OPEN_GUIDE, "Open Setup Guide"),
    PASTE_LIMITED: ("Copied, not pasted: Sayso has limited access",
                    "The text is on the clipboard: press Command-V to paste it. Sayso is allowed "
                    "for chosen apps only, and with that it cannot paste. Choose Setup Guide to "
                    "change that.",
                    ACTION_OPEN_GUIDE, "Open Setup Guide"),
    PASTE_NOT_ALLOWED: ("Copied, not pasted: Sayso has no access",
                        "The text is on the clipboard: press Command-V to paste it. Sayso is not "
                        f"allowed under {SETTING}, and without that it cannot paste. Choose Setup "
                        "Guide to change that.",
                        ACTION_OPEN_GUIDE, "Open Setup Guide"),
    NO_FULL_ACCESS: ("Sayso cannot paste: it needs full access",
                     f"Sayso needs {SETTING} for your whole Mac, and without that it cannot paste. "
                     "Choose Setup Guide to change that.",
                     ACTION_OPEN_GUIDE, "Open Setup Guide"),
    MODEL_MISSING: ("Speech model not downloaded",
                    "Sayso needs the speech model before it can type what you say. "
                    + OPEN_GUIDE_TO_DOWNLOAD,
                    ACTION_OPEN_GUIDE, "Open Setup Guide"),
    OUT_OF_MEMORY: ("Your Mac is low on memory",
                    "Close a few apps, then choose Try Again. Sayso needs a few GB of free "
                    "memory.",
                    ACTION_RETRY, "Try Again"),
    BAD_CONFIG: ("Your settings file has a mistake",
                 "Open the settings folder, fix or delete config.toml, then choose Try Again. "
                 "If you delete it, choose again in Settings how long Sayso keeps your history.",
                 ACTION_OPEN_SETTINGS_FOLDER, "Open Settings Folder"),
    # For an alert and the guide, which show only the second text.
    SETTINGS_NOT_SAVED: ("Your choice was not saved",
                         "Sayso could not save your choice. Your settings file may have a mistake, "
                         "so Sayso left it as it was. Open the settings folder, check config.toml, "
                         "then try again.",
                         ACTION_OPEN_SETTINGS_FOLDER, "Open Settings Folder"),
    # For an alert. The guide has words of its own for this (guide.SCRIPT_NOT_SAVED).
    SETTINGS_NOT_WRITTEN: ("Your choice was not saved",
                           "Sayso could not save your choice. Check that your settings folder and "
                           "the file config.toml in it can be written to and are not locked, then "
                           "try again.",
                           ACTION_OPEN_SETTINGS_FOLDER, "Open Settings Folder"),
    # These two are for an alert and the guide.
    SETTINGS_DISK_FULL: ("Your choice was not saved",
                         "Sayso could not save your choice, because the disk is full. Free some "
                         "space, then try again.",
                         ACTION_OPEN_SETTINGS_FOLDER, "Open Settings Folder"),
    SETTINGS_NOT_READ: ("Your choice was not saved",
                        "Sayso could not save your choice, because it cannot read your settings "
                        "file. Open the settings folder, check that you can open config.toml, then "
                        "try again.",
                        ACTION_OPEN_SETTINGS_FOLDER, "Open Settings Folder"),
    # The page names the file and says what is wrong with it (home/text.py).
    DICTIONARY_UNREADABLE: ("Sayso cannot read your Dictionary",
                            "Dictation still works, but without your words. Open the Dictionary "
                            "page to see what is wrong and what to do.",
                            ACTION_OPEN_DICTIONARY, "Open Dictionary"),
    # For the guide. The menu says "Not running" for this, with Try Again.
    ENDED: ("Sayso stopped", "Choose Try Again to start it.", ACTION_RETRY, "Try Again"),
    OTHER: ("Something went wrong",
            "Choose Check Setup to see what Sayso found, then choose Try Again.",
            ACTION_CHECK_SETUP, "Check Setup…"),
}


_MORE = {MIC_STUCK: "Sayso can't hear you." + LAST_DICTATION}


def _allow_sayso() -> str:
    # From macOS 27.3 on Sayso is not in the list before the person adds it: nothing to turn on.
    return (("Allow" if access.can_choose_apps() else "Turn on")
            + f" Sayso in System Settings > Privacy & Security > {access.setting_name()}")


def make_error(kind: str, detail: str = "", last: str = "") -> FriendlyError:
    title, help_text, action, label = _MESSAGES[kind]
    help_text = help_text.replace(ALLOW_SAYSO, _allow_sayso()).replace(SETTING, access.setting_name())
    return FriendlyError(kind, title, help_text.replace(LAST_DICTATION, last), action, label,
                         detail, _MORE.get(kind, "").replace(LAST_DICTATION, last))


def mic_stuck(last_is_safe: bool, transcribing: bool = False,
              waited: bool = False) -> FriendlyError:
    """macOS did not let go of the microphone, with what is true about the last dictation
    (`status.about_last_dictation`). `waited`: a restart has waited for it in vain, and the next one
    goes ahead without it."""
    last = status.about_last_dictation(last_is_safe, transcribing)
    err = make_error(MIC_STUCK, last=f" {last}" if last else "")
    if not (transcribing and waited):
        return err
    return replace(err, help=err.help.removesuffix(".") + " again to restart without it.",
                   more=f"{err.more}\nClick Restart Sayso again to restart without it.")


# What goes away as soon as Sayso has full access.
CANNOT_PASTE = (PASTE_LIMITED, PASTE_NOT_ALLOWED, NO_FULL_ACCESS)


def cannot_paste(allowed: str) -> FriendlyError | None:
    """Why no dictation would be pasted with this much of the permission (`access.status`). None when
    one would, and before macOS 27.3, where a paste does not ask (`access.before_paste`)."""
    return make_error(NO_FULL_ACCESS) if allowed != access.FULL and access.can_choose_apps() else None


def _kind_of(name: str, text: str) -> str:
    low = text.lower()
    if name in ("MemoryError", "OutOfMemoryError") or "out of memory" in low or "low memory" in low \
            or "free ram" in low or "refusing to start" in low:
        return OUT_OF_MEMORY
    if "microphone sent no sound" in low:
        return MIC_NO_SOUND   # allowed but silent: never sent to the permission settings
    if name == "MicStuck":
        return MIC_STUCK
    if name == "MicStalled" or "no audio from the microphone" in low:
        return MIC_PERMISSION
    if name == "HotkeyPermissionError" or "hotkey never armed" in low:
        return HOTKEY_PERMISSION
    if name == "ChosenAppsOnlyError":
        return NO_FULL_ACCESS
    if name == "ConfigError":
        return BAD_CONFIG
    if name == "UnsafeSettingsChange":
        return SETTINGS_NOT_SAVED
    if name == "SettingsNotWritten":
        return SETTINGS_NOT_WRITTEN
    if name == "SettingsDiskFull":
        return SETTINGS_DISK_FULL
    if name == "SettingsNotRead":
        return SETTINGS_NOT_READ
    if "no input device" in low or "querying device" in low or "no default input" in low or "invalid number of channels" in low \
            or ("portaudio" in low and "device" in low) or "no microphone" in low:
        return MIC_MISSING
    if name in ("ModelDownloadError", "ModelMissing") or "ggml" in low \
            or ("model" in low and ("not found" in low or "no such file" in low or "snapshot" in low)):
        return MODEL_MISSING
    if low.startswith(("bad config", "config error")):
        return BAD_CONFIG
    return OTHER


def friendly_error(problem: BaseException | str) -> FriendlyError:
    """An exception, or the `error` text of a history record, as a FriendlyError."""
    if isinstance(problem, ServerAddress):
        said = str(problem)
        title = ADDRESS_TITLES[said.split(" ", 1)[0]]
        return dataclasses.replace(make_error(BAD_CONFIG, ServerAddress.__name__),
                                   title=title, help=said)
    if isinstance(problem, SettingsUnreadable):
        return dataclasses.replace(make_error(BAD_CONFIG, str(problem)),
                                   title="Sayso cannot open your settings file",
                                   help="Open the settings folder, and check that it can be written "
                                        "to, that you can open config.toml if it is there, and that "
                                        "the disk is not full. If you keep config.toml in another "
                                        "place, check that it is still there and that its disk is "
                                        "connected. Then choose Try Again. If you delete "
                                        "config.toml, choose again in Settings how long Sayso "
                                        "keeps your history.")
    if isinstance(problem, BaseException):
        name, text = type(problem).__name__, str(problem)
    else:
        name, text = "", str(problem)
    # Only the exception class, never the message: a message can quote what someone said.
    return make_error(_kind_of(name, text), name)


# Record codes (see sayso.status) that name their own kind, so the record's text is not guessed at.
_CODE_KINDS = {status.MIC_NO_SOUND: MIC_NO_SOUND, status.MIC_PERMISSION: MIC_PERMISSION,
               status.MIC_STUCK: MIC_STUCK,
               status.COPIED_LIMITED: PASTE_LIMITED, status.COPIED_NOT_ALLOWED: PASTE_NOT_ALLOWED}


def record_error(rec: dict) -> FriendlyError:
    """The FriendlyError for a history record with status "error", or with one of `status.REFUSED`:
    by its code when it has one, else from its error text."""
    kind = _CODE_KINDS.get(rec.get("code"))
    if kind is not None:
        return make_error(kind)
    return friendly_error(str(rec.get("error") or "dictation failed"))


def record_notice(rec: dict) -> str | None:
    """A line for the status bar that is not an error: a press dropped because the last
    dictation is still being transcribed, or a dictation left on the clipboard. While an error says
    why that happened, the menu shows the error."""
    code = rec.get("code")
    if rec.get("status") == "busy" or code == status.BUSY:
        return status.TEXT[status.BUSY]
    if rec.get("status") == "ok" and code in status.ON_CLIPBOARD:
        return status.TEXT[status.COPIED_NO_FIELD]
    return None
