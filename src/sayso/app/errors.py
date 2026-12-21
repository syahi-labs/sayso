"""Plain-English errors for the menu. A person sees a sentence and what to do, never a traceback.

`friendly_error` takes an exception or the error text of a history record and picks one of a few
kinds. The technical text is kept apart (`detail`) for the Check Setup window; it never goes in the
menu."""
from __future__ import annotations

from dataclasses import dataclass

# Kinds. The menu offers a fix button for the kinds that have an action.
MIC_MISSING = "mic_missing"            # no microphone is plugged in or selected
MIC_PERMISSION = "mic_permission"      # a microphone exists but gives us nothing
HOTKEY_PERMISSION = "hotkey_permission"  # Accessibility or Input Monitoring is missing
MODEL_MISSING = "model_missing"
OUT_OF_MEMORY = "out_of_memory"
BAD_CONFIG = "bad_config"
OTHER = "other"

# What the "fix" button of each kind does. The shell maps these to real actions.
ACTION_OPEN_GUIDE = "guide"
ACTION_OPEN_SETTINGS_FOLDER = "settings_folder"
ACTION_CHECK_SETUP = "check_setup"
ACTION_RETRY = "retry"


class ConfigError(RuntimeError):
    """The settings file is unusable. The message is one sentence naming the setting."""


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
    if name == "MicStalled" or "no audio from the microphone" in low:
        return MIC_PERMISSION
    if name == "HotkeyPermissionError" or "hotkey never armed" in low:
        return HOTKEY_PERMISSION
    if name == "ConfigError":
        return BAD_CONFIG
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
