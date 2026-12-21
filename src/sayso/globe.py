"""What macOS itself does with the Fn (Globe) key, read only. One reader for `sayso doctor`,
Check Setup and the setup guide, so they cannot disagree.

Two settings matter. "Press Globe key to" (com.apple.HIToolbox AppleFnUsageType) can make the
same Fn press that starts a dictation open the emoji picker, change the input source or start
macOS Dictation. And macOS Dictation, when it is on, has its own shortcut, which can be "Press
Globe key twice": two Fn taps, which is how hands-free mode starts and ends a dictation.

Sayso never writes either setting. The person changes them in System Settings > Keyboard.

The values are read through CFPreferences after a synchronize, so a change just made in System
Settings is seen by the next read. Reading needs no permission and shows nothing."""
from __future__ import annotations

DOMAIN = "com.apple.HIToolbox"
PREF_KEY = "AppleFnUsageType"
DO_NOTHING = 0
# AppleFnUsageType, in the words System Settings uses. Unset means the macOS default, which is not
# Do Nothing.
ACTIONS = {0: "Do Nothing", 1: "Change Input Source", 2: "Show Emoji & Symbols",
           3: "Start Dictation"}

# Whether macOS Dictation is on: "Dictation Enabled" on current macOS, AppleDictationAutoEnable
# on older versions. Unset means off.
DICTATION_DOMAIN, DICTATION_KEY = "com.apple.assistant.support", "Dictation Enabled"
LEGACY_DICTATION_KEY = "AppleDictationAutoEnable"   # in DOMAIN


def parse_usage(value: object) -> int | None:
    """AppleFnUsageType as read: None when it was never set. Anything that is not a whole number
    raises ValueError, which the callers show as "could not read"."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"unexpected {PREF_KEY}: {value!r}")
    return int(str(value).strip())


def parse_flag(value: object) -> bool | None:
    """A yes or no preference as read: None when it was never set. Raises ValueError for
    anything else."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    number = int(str(value).strip())
    if number not in (0, 1):
        raise ValueError(f"unexpected flag: {value!r}")
    return number == 1


def read_pref(domain: str, key: str) -> object:
    """One preference of another app's domain, fresh. Raises when CoreFoundation is missing."""
    from CoreFoundation import CFPreferencesAppSynchronize, CFPreferencesCopyAppValue

    CFPreferencesAppSynchronize(domain)
    return CFPreferencesCopyAppValue(key, domain)


def read_usage() -> int | None:
    """What "Press Globe key to" is set to, or None when it was never set. Raises when it cannot
    be read."""
    return parse_usage(read_pref(DOMAIN, PREF_KEY))


def read_dictation_enabled() -> bool:
    """Whether macOS Dictation is on. Raises when it cannot be read. Sayso cannot read which
    shortcut Dictation uses, so a caller that gets True says what to check."""
    value = parse_flag(read_pref(DICTATION_DOMAIN, DICTATION_KEY))
    if value is None:
        value = parse_flag(read_pref(DOMAIN, LEGACY_DICTATION_KEY))
    return bool(value)
