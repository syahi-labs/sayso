"""Status codes a dictation reports, for the menu bar app and the recording bar to show.

A history record carries one in its `code` field when there is something to say beyond `status`.
The codes are stable identifiers, never text for a person: the app turns each into its own words.
No dictated text, app name or device name is ever part of a code."""
from __future__ import annotations

# A press while the last dictation is still being transcribed. The press is dropped (nothing is
# recorded) and the record has status "busy".
BUSY = "busy"

# A press heard nothing and macOS has not allowed the microphone (or the grant could not be read).
MIC_PERMISSION = "mic_permission"

# A press heard nothing although the microphone is allowed: a Bluetooth headset still waking up,
# a muted or unplugged input, or a device another app holds. Not a permission problem.
MIC_NO_SOUND = "mic_no_sound"

# macOS did not let go of the microphone after an earlier recording: no press hears anything before
# Sayso starts again (recorder.stuck).
MIC_STUCK = "mic_stuck"

# The text was pasted and the clipboard is (or will shortly be) back to what it held before.
PASTED = "pasted"

# No text field had the keyboard focus, so the dictation was left on the clipboard. The app shows
# "Copied. Press Command-V to paste".
COPIED_NO_FIELD = "copied_no_field"

# macOS 27.3 would have dropped Command-V, so none went out and the dictation was left on the
# clipboard: Sayso is allowed for chosen apps only, or not at all (access.before_paste). The app says
# which, and how to change it (app/errors.py).
COPIED_LIMITED = "copied_limited"
COPIED_NOT_ALLOWED = "copied_not_allowed"

REFUSED = (COPIED_LIMITED, COPIED_NOT_ALLOWED)
# On the clipboard, for the person to paste. Not lost: such a dictation is in History, and it is the
# last transcript, like one that was pasted.
ON_CLIPBOARD = (COPIED_NO_FIELD, *REFUSED)

CODES = (BUSY, MIC_PERMISSION, MIC_NO_SOUND, MIC_STUCK, PASTED, *ON_CLIPBOARD)

# Plain words for each code that has something to tell the user, for whichever surface shows it
# (the menu, the recording bar, the terminal). Honest about the cause: a silent microphone that is
# allowed is never called a permission problem.
TEXT = {
    BUSY: "Still working on the last dictation. Try again in a moment.",
    MIC_PERMISSION: ("Sayso can't hear the microphone. Allow it in System Settings > "
                     "Privacy & Security > Microphone."),
    MIC_NO_SOUND: ("The microphone sent no sound. A Bluetooth headset can take a moment to wake "
                   "up, so try again."),
    MIC_STUCK: "macOS did not let go of the microphone, so Sayso can't hear you.",
    COPIED_NO_FIELD: "Copied. Press Command-V to paste.",
}


def is_dictation(rec: dict) -> bool:
    """Not so for a press that recorded nothing: dropped, refused, or ended before the microphone
    gave any sound. What is said of the last dictation is still true after one."""
    return rec.get("audio_s") != 0 and rec.get("code") not in (BUSY, MIC_STUCK)


def got_there(rec: dict) -> bool:
    """The words of this dictation got to the person: they were pasted, or are on the clipboard for
    the person to paste. Not so when only filler words were said and nothing was left to paste."""
    return rec.get("injected") is True or rec.get("code") in ON_CLIPBOARD


def about_last_dictation(safe: bool, transcribing: bool) -> str:
    """What is true about the last dictation, beside a message that only a new start of Sayso helps
    (MIC_STUCK). `safe`: `got_there` says so of it. While one is still being transcribed, only that:
    it can fail. "" when there is nothing good to say, or nothing at all."""
    if transcribing:
        return "Your last dictation is still being transcribed."
    return "Your last dictation is safe." if safe else ""


# Not a code but a field of its own, because the text can be pasted, on the clipboard or missing as
# after any dictation: a short word for what interrupted the microphone while it recorded
# (recorder.py), in the record of such a dictation only.
INTERRUPTED = "interrupted"
INTERRUPTED_TEXT = "The microphone was interrupted. Some of the text may be missing or wrong."


def interrupted(rec: dict) -> bool:
    """Whether to say that of this dictation. One that failed says why instead."""
    return bool(rec.get(INTERRUPTED)) and rec.get("status") != "error"
