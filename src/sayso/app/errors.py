"""Plain-English errors for the menu. A person sees a sentence and what to do, never a traceback.

`friendly_error` takes an exception or the error text of a history record and picks one of a few
kinds. The technical text is kept apart (`detail`) for the Check Setup window; it never goes in the
menu."""
from __future__ import annotations

from dataclasses import dataclass

from .. import status

# Kinds. The menu offers a fix button for the kinds that have an action.
MIC_MISSING = "mic_missing"            # no microphone is connected or selected
MIC_PERMISSION = "mic_permission"      # a microphone exists but gives us nothing
MIC_NO_SOUND = "mic_no_sound"          # allowed, but this press heard nothing (waking headset)
HOTKEY_PERMISSION = "hotkey_permission"  # Accessibility or Input Monitoring is missing
MODEL_MISSING = "model_missing"
OUT_OF_MEMORY = "out_of_memory"
BAD_CONFIG = "bad_config"
OLLAMA_GONE = "ollama_gone"            # refine.backend = "ollama", which Sayso no longer has
SETTINGS_NOT_SAVED = "settings_not_saved"  # a choice that could have damaged the settings file
SETTINGS_NOT_WRITTEN = "settings_not_written"  # the settings folder or the file in it is locked
DICTIONARY_UNREADABLE = "dictionary_unreadable"  # Sayso runs, without the words in that file
OTHER = "other"

# What the "fix" button of each kind does. The shell maps these to real actions.
ACTION_OPEN_GUIDE = "guide"
ACTION_OPEN_SETTINGS_FOLDER = "settings_folder"
ACTION_CHECK_SETUP = "check_setup"
ACTION_RETRY = "retry"
ACTION_OPEN_DICTIONARY = "dictionary"


class ConfigError(RuntimeError):
    """The settings file is unusable. The message is one sentence naming the setting."""


class OllamaGone(ConfigError):
    """The settings file asks for clean-up with Ollama."""


class UnsafeSettingsChange(ValueError):
    """A setting could not be changed without harm to the rest of the settings file, or the file
    already has a mistake. It was left as it was. The message names the setting."""


class SettingsNotWritten(OSError):
    """The settings file or its folder could not be written to. The message names the setting."""


@dataclass(frozen=True)
class FriendlyError:
    kind: str
    title: str          # one line, shown in the menu
    help: str           # what to do, a sentence or two, shown in Check Setup
    action: str         # one of the ACTION_ constants
    action_label: str
    detail: str = ""    # exception class and message, for Check Setup only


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
                   status.TEXT[status.MIC_NO_SOUND] + " If it keeps happening, check the input "
                   "in System Settings > Sound.",
                   ACTION_CHECK_SETUP, "Check Setup…"),
    HOTKEY_PERMISSION: ("Sayso cannot detect your shortcut",
                        "Turn on Sayso in System Settings > Privacy & Security > Accessibility "
                        "and Input Monitoring, then choose Try Again. If it still does not work, "
                        "quit and reopen Sayso. If another app has Secure Keyboard Entry on, turn "
                        "it off.",
                        ACTION_OPEN_GUIDE, "Open Setup Guide"),
    MODEL_MISSING: ("Speech model not downloaded",
                    "Sayso needs the speech model before it can type what you say. "
                    "Choose Open Setup Guide to download it.",
                    ACTION_OPEN_GUIDE, "Open Setup Guide"),
    OUT_OF_MEMORY: ("Your Mac is low on memory",
                    "Close a few apps, then choose Try Again. Sayso needs a few GB of free "
                    "memory.",
                    ACTION_RETRY, "Try Again"),
    BAD_CONFIG: ("Your settings file has a mistake",
                 "Open the settings folder, fix or delete config.toml, then choose Try Again.",
                 ACTION_OPEN_SETTINGS_FOLDER, "Open Settings Folder"),
    OLLAMA_GONE: ("Clean-up with Ollama was removed",
                  "Your settings ask for clean-up with Ollama, which Sayso no longer has. In the "
                  "Sayso menu, choose Basic or Smart. To keep using Ollama, open the settings "
                  "folder. In config.toml, set refine.backend to \"openai\", refine.base_url to "
                  "Ollama's address with /v1 at the end, such as http://localhost:11434/v1, and "
                  "refine.model to your model. Then choose Try Again.",
                  ACTION_OPEN_SETTINGS_FOLDER, "Open Settings Folder"),
    # For an alert and the guide, which show only the second text.
    SETTINGS_NOT_SAVED: ("Your choice was not saved",
                         "Sayso could not save your choice. Your settings file may have a mistake, "
                         "so Sayso left it as it was. Open the settings folder, check config.toml, "
                         "then try again.",
                         ACTION_OPEN_SETTINGS_FOLDER, "Open Settings Folder"),
    # For an alert. The guide has words of its own for this (guide.SCRIPT_NOT_SAVED).
    SETTINGS_NOT_WRITTEN: ("Your choice was not saved",
                           "Sayso could not save your choice. Check that your settings folder can "
                           "be written to, then try again.",
                           ACTION_OPEN_SETTINGS_FOLDER, "Open Settings Folder"),
    # The page names the file and says what is wrong with it (home/text.py).
    DICTIONARY_UNREADABLE: ("Sayso cannot read your Dictionary",
                            "Dictation still works, but without your words. Open the Dictionary "
                            "page to see what is wrong and what to do.",
                            ACTION_OPEN_DICTIONARY, "Open Dictionary"),
    OTHER: ("Something went wrong",
            "Choose Check Setup to see what Sayso found, then choose Try Again.",
            ACTION_CHECK_SETUP, "Check Setup…"),
}


def make_error(kind: str, detail: str = "") -> FriendlyError:
    title, help_text, action, label = _MESSAGES[kind]
    return FriendlyError(kind, title, help_text, action, label, detail)


def _kind_of(name: str, text: str) -> str:
    low = text.lower()
    if name in ("MemoryError", "OutOfMemoryError") or "out of memory" in low or "low memory" in low \
            or "free ram" in low or "refusing to start" in low:
        return OUT_OF_MEMORY
    if "microphone sent no sound" in low:
        return MIC_NO_SOUND   # allowed but silent: never sent to the permission settings
    if name == "MicStalled" or "no audio from the microphone" in low:
        return MIC_PERMISSION
    if name == "HotkeyPermissionError" or "hotkey never armed" in low:
        return HOTKEY_PERMISSION
    if name == "OllamaGone":
        return OLLAMA_GONE
    if name == "ConfigError":
        return BAD_CONFIG
    if name == "UnsafeSettingsChange":
        return SETTINGS_NOT_SAVED
    if name == "SettingsNotWritten":
        return SETTINGS_NOT_WRITTEN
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
    if isinstance(problem, BaseException):
        name, text = type(problem).__name__, str(problem)
    else:
        name, text = "", str(problem)
    # Only the exception class, never the message: a message can quote what someone said.
    return make_error(_kind_of(name, text), name)


# Record codes (see sayso.status) that name their own kind, so the record's text is not guessed at.
_CODE_KINDS = {status.MIC_NO_SOUND: MIC_NO_SOUND, status.MIC_PERMISSION: MIC_PERMISSION}


def record_error(rec: dict) -> FriendlyError:
    """The FriendlyError for a history record with status "error": by its code when it has one,
    else from its error text."""
    kind = _CODE_KINDS.get(rec.get("code"))
    if kind is not None:
        return make_error(kind)
    return friendly_error(str(rec.get("error") or "dictation failed"))


def record_notice(rec: dict) -> str | None:
    """A line for the status bar that is not an error: a press dropped because the last
    dictation is still being transcribed, or a dictation left on the clipboard because no text
    field had the focus."""
    code = rec.get("code")
    if rec.get("status") == "busy" or code == status.BUSY:
        return status.TEXT[status.BUSY]
    if rec.get("status") == "ok" and code == status.COPIED_NO_FIELD:
        return status.TEXT[status.COPIED_NO_FIELD]
    return None
