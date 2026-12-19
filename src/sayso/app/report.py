"""Check setup, in plain English. `sayso doctor` is written for a terminal and says "add your
terminal app"; the app has its own words for the same checks. No AppKit, no I/O."""
from __future__ import annotations

from dataclasses import dataclass

from ..config import Config
from ..doctor import MIC_PROBE_TIMEOUT, Check, run_checks

OK, ATTENTION, NOTE = "ok", "attention", "note"

SKIP_MIC = "skip-mic"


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
    "microphone": ("Microphone", "No microphone found. Plug one in, or choose one in System "
                                 "Settings > Sound > Input."),
    "accessibility": ("Accessibility (typing for you)",
                      "Not allowed yet. Open the setup guide and allow Sayso."),
    "input_monitoring": ("Input Monitoring (the dictation key)",
                         "Not allowed yet. Open the setup guide and allow Sayso."),
    "secure_input": ("Secure Keyboard Entry",
                     "Another app has Secure Keyboard Entry turned on, which blocks the dictation "
                     "key. Turn it off in that app, often Terminal or a password manager."),
    "ollama": ("Ollama (for Power clean-up)",
               "Not running. Power clean-up uses Basic until you start Ollama."),
    "ollama_model": ("Ollama model", ""),
    "smart_model": ("Smart clean-up model", "Not downloaded yet. Choose Smart in the Sayso menu to "
                    "download it. Basic is used until then."),
    "smart_runtime": ("Smart clean-up engine", "Smart clean-up cannot start on this Mac."),
    "whisper_cache": ("Speech model", "Not downloaded yet. Open the setup guide to download it."),
    "whispercpp_model": ("Speech model", "Not downloaded yet. Open the setup guide to download it."),
    "remote_stt": ("Speech server", ""),
}
_LABELS = {
    "stt_backend": "Speech engine", "paste_keycode": "Keyboard layout", "globe_key": "Globe key",
    "privacy": "Privacy", "whispercpp_install": "whisper.cpp", "whispercpp_metal": "Mac GPU",
}
# Warnings that do not stop dictation.
_NOTES = {"paste_keycode", "globe_key", "whispercpp_metal"}
# Only worth a line when Power clean-up is chosen.
_POWER_ONLY = {"ollama", "ollama_model"}
# Only worth a line when Smart clean-up is chosen.
_SMART_ONLY = {"smart_model", "smart_runtime"}


def _fallback_label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def format_report(checks: list[Check], cfg: Config, last_problem: str = "") -> list[ReportLine]:
    lines: list[ReportLine] = []
    for c in checks:
        if c.name == "mic_rms":
            continue   # the microphone is only opened by the Test microphone button
        if c.name in _POWER_ONLY and cfg.refine.backend != "ollama":
            continue
        if c.name in _SMART_ONLY and cfg.refine.backend != "smart":
            continue
        label = _BAD.get(c.name, (None, ""))[0] or _LABELS.get(c.name) or _fallback_label(c.name)
        if c.ok:
            lines.append(ReportLine(label, OK, _ok_text(c)))
            continue
        status = NOTE if (c.name in _NOTES or not c.fix and c.name not in _BAD) else ATTENTION
        bad = _BAD.get(c.name, (None, ""))[1]
        text = bad or (c.detail + (f" {c.fix}" if c.fix else ""))
        lines.append(ReportLine(label, status, text))
    if last_problem:
        lines.append(ReportLine("Last problem", ATTENTION, last_problem))
    return lines


def _ok_text(c: Check) -> str:
    if c.name == "accessibility" or c.name == "input_monitoring":
        return "Allowed."
    if c.name == "secure_input":
        return "Off."
    return c.detail


def needs_attention(lines: list[ReportLine]) -> bool:
    return any(line.status == ATTENTION for line in lines)


def run_setup_checks(cfg: Config, last_problem: str = "", *, runner=run_checks) -> list[ReportLine]:
    """The doctor checks, without the microphone capture."""
    checks = runner(cfg, probes={"mic_rms": _skip_mic})
    return format_report(checks, cfg, last_problem)


def mic_test_message(result) -> str:
    """The Test microphone button's answer. `result` is the RMS float, MIC_PROBE_TIMEOUT or an
    exception."""
    if result is MIC_PROBE_TIMEOUT:
        return ("The microphone did not answer in 5 seconds. Check that Sayso is allowed under "
                "System Settings > Privacy & Security > Microphone.")
    if isinstance(result, BaseException):
        return ("Sayso could not use the microphone. Check that it is plugged in and that Sayso "
                "is allowed under System Settings > Privacy & Security > Microphone.")
    if result > 1e-4:
        return "The microphone works. Sayso heard sound."
    return ("Sayso heard silence. Check that the microphone is not muted, or choose another one "
            "in System Settings > Sound > Input.")


def test_microphone(probe=None) -> str:
    """Open the microphone for half a second and say what it heard. Only ever called from the
    Test microphone button."""
    from ..doctor import _mic_rms

    try:
        return mic_test_message((probe or _mic_rms)())
    except Exception as exc:  # noqa: BLE001 - MicStalled and friends read the same to a person
        return mic_test_message(exc)
