"""Check Setup, in plain English. `sayso doctor` is written for a terminal and says "add your
terminal app"; the app has its own words for the same checks. Technical detail (model and library
names, addresses, key codes) stays in `sayso doctor`; this window says what it means for the
person. No AppKit, no I/O."""
from __future__ import annotations

from dataclasses import dataclass

from .. import access
from ..config import Config
from ..connect import REDIRECTS, UNVERIFIED
from ..doctor import (CHOSEN_APPS_ONLY, GLOBE_KEY_ACTIONS, MIC_PROBE_TIMEOUT, Check, remote_hosts, run_checks,
                      uses_a_server)
from ..history import describe_retention
from ..recorder import MicStuck
from ..status import MIC_STUCK as MIC_STUCK_CODE, TEXT as STATUS_TEXT

OK, ATTENTION, NOTE = "ok", "attention", "note"

SKIP_MIC = "skip-mic"

NOT_DOWNLOADED = "Not downloaded yet. Choose Setup Guide to download it."
NOT_ALLOWED = "Not allowed yet. Choose Setup Guide and allow Sayso."
NOT_FOR_ALL_APPS = ("Allowed for chosen apps only, so Sayso cannot paste. Choose Setup Guide to change "
                    "that.")
NOT_CHECKED = "Not checked, because Sayso cannot reach your server."
MIC_STUCK = STATUS_TEXT[MIC_STUCK_CODE] + " Quit Sayso, then open it again."


class _MicSkipped(Exception):
    """Raised by the replacement mic probe so run_checks never opens the microphone."""


def _skip_mic():
    raise _MicSkipped(SKIP_MIC)


@dataclass(frozen=True)
class ReportLine:
    label: str
    status: str   # OK, ATTENTION or NOTE
    text: str


# name -> (label, text when it is not fine). Checks not listed fall back to doctor's own words.
_BAD = {
    "ram": ("Memory", "Your Mac is low on memory. Close a few apps, then check again."),
    "microphone": ("Microphone", "No microphone found. Connect one, or choose one in System "
                                 "Settings > Sound > Input."),
    "accessibility": (None, NOT_ALLOWED),   # its label is the name this macOS has for it
    "input_monitoring": ("Input Monitoring", NOT_ALLOWED),
    "secure_input": ("Secure Keyboard Entry",
                     "Another app has Secure Keyboard Entry on, which blocks your shortcut. Turn "
                     "it off in that app, often Terminal or a password manager."),
    "refiner_server": ("Clean-up server",
                       "Sayso cannot reach your server. Check that it is running."),
    "refiner_model": ("Clean-up model", "Your server does not have the model in your settings."),
    "polished_model": ("Polished clean-up model", "Not downloaded yet. Choose Polished in the Sayso "
                       "menu to download it. Sayso uses Light until then."),
    "polished_runtime": ("Polished clean-up", "Polished clean-up cannot start on this Mac."),
    "whisper_cache": ("Speech model", NOT_DOWNLOADED),
    "whispercpp_model": ("Speech model", NOT_DOWNLOADED),
    "whispercpp_install": ("Speech engine",
                           "Sayso is damaged. Download it again and replace the copy in "
                           "Applications."),
    "remote_stt": ("Speech server", "Your speech server is not ready yet. Check that it is "
                                    "running, or wait a minute while it starts."),
}
_LABELS = {
    "stt_backend": "Speech", "stt_fallback": "Speech fallback", "paste_keycode": "Keyboard layout",
    "globe_key": "Globe key", "dictation_shortcut": "macOS Dictation", "privacy": "Privacy",
    "whispercpp_metal": "Speed (graphics chip)",
}
# What a passing check says, when doctor's own detail is technical.
_OK = {
    "ram": "Enough free memory",
    "accessibility": "Allowed.",
    "input_monitoring": "Allowed.",
    "secure_input": "Off.",
    "whispercpp_install": "Installed",
    "whispercpp_model": "Ready",
    "whisper_cache": "Ready",
    "whispercpp_metal": "Using the graphics chip",
    "polished_model": "Ready",
    "refiner_server": "Running",
    "refiner_model": "Ready",
    "remote_stt": "Ready",
    "globe_key": "Set to Do Nothing",
}
# Warnings that do not stop dictation.
_NOTES = {"paste_keycode", "globe_key", "dictation_shortcut", "whispercpp_metal"}
# Failures that need the person even when doctor has no fix line for them. Any other failure with
# no fix line is a note.
_ATTENTION = {"ram", "microphone", "accessibility", "input_monitoring", "secure_input",
              "polished_model", "polished_runtime", "whisper_cache", "whispercpp_model", "remote_stt"}
# Only worth a line when Polished is chosen.
_POLISHED_ONLY = {"polished_model", "polished_runtime"}
# The OpenAI-compatible server's two checks: shown only while that server does the clean-up.
_OPENAI_ONLY = {"refiner_server", "refiner_model"}
# Problems first, then notes, then what is fine.
_ORDER = {ATTENTION: 0, NOTE: 1, OK: 2}


def _fallback_label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def _label(c: Check, cfg: Config) -> str:
    if c.name == "whisper_cache" and cfg.stt.whisper_weights:
        return "Custom speech model"
    if c.name == "accessibility":
        return access.setting_name()
    return _BAD.get(c.name, (None, ""))[0] or _LABELS.get(c.name) or _fallback_label(c.name)


def format_report(checks: list[Check], cfg: Config, last_problem: str = "") -> list[ReportLine]:
    from ..factories import refine_backend

    backend = refine_backend(cfg)   # "none" while clean-up is off, whatever the tier says
    lines: list[ReportLine] = []
    for c in checks:
        if c.name == "mic_rms":
            continue   # the microphone is only opened by the Test Microphone button
        if c.name in _POLISHED_ONLY and backend != "smart":
            continue
        if c.name in _OPENAI_ONLY and backend != "openai":
            continue
        label = _label(c, cfg)
        if c.ok:
            lines.append(ReportLine(label, OK, _ok_text(c, cfg)))
            continue
        status = NOTE if (c.name in _NOTES or not c.fix and c.name not in _ATTENTION) else ATTENTION
        lines.append(ReportLine(label, status, _bad_text(c, cfg)))
    lines.sort(key=lambda line: _ORDER[line.status])   # stable: the checks keep their order
    if last_problem:
        lines.append(ReportLine("Last problem", ATTENTION, last_problem))
    return lines


def _ok_text(c: Check, cfg: Config) -> str:
    if c.name == "stt_backend":
        return "Runs on your server" if cfg.stt.backend == "remote" else "Runs on this Mac"
    if c.name == "microphone":
        return f"Found: {c.detail}"   # the device names are the person's own words
    if c.name == "polished_runtime":
        return "Ready, but slower on this Mac" if "MISSING" in c.detail else "Ready"
    if c.name == "paste_keycode":
        return _layout_name(c.detail)
    if c.name == "privacy":
        return privacy_text(cfg)
    return _OK.get(c.name, c.detail)


def _bad_text(c: Check, cfg: Config) -> str:
    if c.detail == "skipped":
        return NOT_CHECKED
    if c.detail == CHOSEN_APPS_ONLY:
        return NOT_FOR_ALL_APPS
    if c.name == "whisper_cache" and cfg.stt.whisper_weights:
        return "Your custom speech model was not found, so Sayso uses the standard one."
    if c.detail.endswith(REDIRECTS):
        if c.name == "remote_stt":
            return ("Your speech server sends Sayso on to another address, so Sayso cannot tell "
                    "whether it is ready. If the server has moved, enter its new address in "
                    "Settings.")
        return "Your server sends Sayso on to another address. Put that address in your settings."
    if c.detail.endswith(UNVERIFIED):
        server = "speech server" if c.name == "remote_stt" else "server"
        return (f"The certificate of your {server} could not be verified, so Sayso sends it nothing. "
                "It needs a valid certificate for this address from a public authority.")
    if c.name == "refiner_server" and not c.detail.startswith("unreachable"):
        return "The server address in your settings is not valid."
    if c.name == "stt_fallback":
        return "Using the slower speech engine on this Mac."
    if c.name == "whispercpp_metal":
        if "not loaded yet" in c.detail or "not reported" in c.detail:
            return "Not checked yet. Sayso checks after it has started once."
        return "Not using the graphics chip, so dictation may be slower."
    if c.name == "paste_keycode":
        if c.detail.startswith("check failed"):
            return "Sayso could not check the keyboard layout."
        return (f"{_layout_name(c.detail)}. Sayso could not check this layout, so pasting may "
                "not work.")
    if c.name == "globe_key":
        return _globe_text(c.detail)
    if c.name == "dictation_shortcut":
        if c.detail.startswith("check failed"):
            return ('Sayso could not tell whether macOS Dictation is on. If it is, give it a '
                    'shortcut other than "Press Globe key twice" in System Settings > Keyboard.')
        return ('macOS Dictation is on. If its shortcut is "Press Globe key twice", two taps of '
                'Fn start macOS Dictation as well. In System Settings > Keyboard, under '
                'Dictation, choose another shortcut or turn Dictation off.')
    bad = _BAD.get(c.name, (None, ""))[1]
    return bad or (c.detail + (f" {c.fix}" if c.fix else ""))


def _layout_name(detail: str) -> str:
    """doctor's "U.S.: keycode 9" without the key code."""
    return detail.rsplit(": keycode", 1)[0]


def _globe_text(detail: str) -> str:
    fix = 'In System Settings > Keyboard, set "Press Globe key to" to Do Nothing.'
    prefix = "Press Globe key to: "
    action = detail[len(prefix):].split(".", 1)[0] if detail.startswith(prefix) else ""
    if action in GLOBE_KEY_ACTIONS.values():
        return (f"Your Globe key is set to {action}, so it may do that instead of starting a "
                f"dictation. {fix}")
    if detail.startswith("check failed"):
        return "Sayso could not read the Globe key setting."
    return f"Your Globe key may do something else instead of starting a dictation. {fix}"


def privacy_text(cfg: Config) -> str:
    """Where dictation goes and what is kept, in sentences."""
    hosts = remote_hosts(cfg)
    where = (f"Dictations are sent to {', '.join(hosts)}." if hosts
             else "Dictations are sent only to a server on this Mac." if uses_a_server(cfg)
             else "Everything stays on this Mac.")
    recordings, history = describe_retention(cfg.history.enabled, cfg.history.keep_audio_days,
                                             cfg.history.recordings_days, cfg.history.history_days)
    return f"{where} Recordings: {recordings}. History: {history}."


def needs_attention(lines: list[ReportLine]) -> bool:
    return any(line.status == ATTENTION for line in lines)


def run_setup_checks(cfg: Config, last_problem: str = "", *, runner=run_checks) -> list[ReportLine]:
    """The doctor checks, without the microphone capture."""
    checks = runner(cfg, probes={"mic_rms": _skip_mic})
    return format_report(checks, cfg, last_problem)


def with_stuck_microphone(lines: list[ReportLine], text: str) -> list[ReportLine]:
    """Before all others, and in the place of the line that says which microphone was found: it is
    there, but Sayso can't hear it."""
    return [ReportLine("Microphone", ATTENTION, text),
            *(line for line in lines if line.label != "Microphone")]


def mic_test_message(result) -> str:
    """The Test Microphone button's answer. `result` is the RMS float, MIC_PROBE_TIMEOUT or an
    exception."""
    if result is MIC_PROBE_TIMEOUT:
        return ("The microphone did not respond. Check that Sayso is turned on in System "
                "Settings > Privacy & Security > Microphone.")
    if isinstance(result, MicStuck):
        return MIC_STUCK
    if isinstance(result, BaseException):
        return ("Sayso could not use the microphone. Check that it is connected and that Sayso "
                "is turned on in System Settings > Privacy & Security > Microphone.")
    if result > 1e-4:
        return "The microphone works."
    return ("No audio from the microphone. Check that it is not muted, or choose another one in "
            "System Settings > Sound > Input.")


def test_microphone(probe=None, *, sample_rate: int = 16000) -> str:
    """Open the microphone for half a second, at `sample_rate` as a dictation does, and say what it
    heard. Only ever called from the Test Microphone button."""
    from ..doctor import _mic_rms

    try:
        return mic_test_message(probe() if probe else _mic_rms(sample_rate))
    except Exception as exc:  # noqa: BLE001 - MicStalled and friends read the same to a person
        return mic_test_message(exc)
