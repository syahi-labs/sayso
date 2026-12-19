"""Plain-English errors for the menu. A person sees a sentence and what to do, never a traceback.

`friendly_error` takes an exception or the error text of a history record and picks one of a few
kinds. The technical text is kept apart (`detail`) for the Check setup window; it never goes in the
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
    help: str           # what to do, a sentence or two, shown in Check setup
    action: str         # one of the ACTION_ constants
    action_label: str
    detail: str = ""    # exception class and message, for Check setup only


_MESSAGES = {
    MIC_MISSING: ("No microphone found",
                  "Plug in a microphone, or choose one in System Settings > Sound > Input. "
                  "Then press Try again.",
                  ACTION_RETRY, "Try again"),
    MIC_PERMISSION: ("Sayso cannot hear the microphone",
                     "Allow Sayso under System Settings > Privacy & Security > Microphone. "
                     "If it is already allowed, check that the microphone is not muted.",
                     ACTION_OPEN_GUIDE, "Open the setup guide"),
    HOTKEY_PERMISSION: ("Sayso cannot see the dictation key",
                        "Allow Sayso under Privacy & Security > Accessibility and "
                        "Input Monitoring, then press Try again. If it stays off after you turn "
                        "it on, quit and reopen Sayso. If Secure Keyboard Entry is on in another "
                        "app, turn it off.",
                        ACTION_OPEN_GUIDE, "Open the setup guide"),
    MODEL_MISSING: ("The speech model is not downloaded yet",
                    "Sayso needs its speech model before it can type what you say. "
                    "The setup guide can download it.",
                    ACTION_OPEN_GUIDE, "Open the setup guide"),
    OUT_OF_MEMORY: ("Your Mac is low on memory",
                    "Close a few apps and press Try again. Sayso needs a few GB "
                    "free to listen.",
                    ACTION_RETRY, "Try again"),
    BAD_CONFIG: ("Your settings file has a mistake",
                 "Open the settings folder, fix or delete config.toml, then press Try again.",
                 ACTION_OPEN_SETTINGS_FOLDER, "Open the settings folder"),
    OTHER: ("Something went wrong",
            "Choose Check setup to see what Sayso found, then press Try again.",
            ACTION_CHECK_SETUP, "Check setup"),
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
