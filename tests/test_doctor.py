import signal
import sys
import threading
import time
import types

import numpy as np
import pytest

from fakes import FakeTrust
from sayso import access, cli, doctor
from sayso.config import Config, load_config
from sayso.doctor import DEFAULT_PROBES, run_checks
from sayso.keylayout import KeycodeResolution

ALL_CHECKS = {"ram", "stt_backend", "whisper_cache", "microphone", "mic_rms",
              "accessibility", "paste_keycode", "input_monitoring", "secure_input", "globe_key",
              "privacy"}


def probes(**over):
    base = dict(free_ram_gb=lambda: 8.0, whisper_cached=lambda size: True,
                hub_cache_writable=lambda: True,
                input_devices=lambda: ["MacBook Pro Microphone"],
                mic_rms=lambda: 0.02, accessibility_trusted=lambda: True,
                paste_keycode=lambda: KeycodeResolution("ABC - India", 9, False),
                input_monitoring=lambda: True, secure_input_pid=lambda: None,
                globe_key_usage=lambda: 0, dictation_enabled=lambda: False,
                backend_choice=lambda cfg: ("whisper" if cfg.stt.backend == "auto"
                                            else cfg.stt.backend, ""))
    base.update(over)
    return base


def by_name(checks):
    return {c.name: c for c in checks}


def test_all_green():
    c = by_name(run_checks(Config(), probes()))
    assert all(x.ok for x in c.values())
    assert set(c) == ALL_CHECKS


@pytest.mark.parametrize("backend", ["basic", "none"])
def test_without_a_server_in_the_settings_no_clean_up_server_is_asked(backend):
    def never(*a):
        raise AssertionError("a clean-up server was asked")

    cfg = load_config(None, {"refine.backend": backend})
    assert set(by_name(run_checks(cfg, probes(openai_models=never)))) == ALL_CHECKS


def test_no_accessibility_has_settings_path():
    c = by_name(run_checks(Config(), probes(accessibility_trusted=lambda: False)))
    assert "Privacy & Security" in c["accessibility"].fix


ADD = "add your terminal app (Terminal or iTerm)"


@pytest.mark.parametrize("version, fix", [
    ((26, 0), f"Accessibility: {ADD}, then restart it."),
    ((27, 0), f"Device Control and Data Access: {ADD}, then restart it."),
    ((27, 3), f"System & App Protection Override: {ADD}, choose Override System Protections, not Choose "
              "Apps, then restart it."),
])
def test_the_fix_names_the_setting_as_this_macos_does(macos, version, fix):
    macos(*version)
    c = by_name(run_checks(Config(), probes(accessibility_trusted=lambda: False)))["accessibility"]
    assert (c.ok, c.detail) == (False, "not trusted")
    assert c.fix == "System Settings > Privacy & Security > " + fix


def test_a_terminal_app_allowed_for_chosen_apps_only_is_a_finding(macos):
    macos(27, 3)
    c = by_name(run_checks(Config(), probes(accessibility_limited=lambda: True)))["accessibility"]
    assert (c.ok, c.detail) == (False, "trusted for chosen apps only")
    assert c.fix == ("System Settings > Privacy & Security > System & App Protection Override: remove "
                     "your terminal app, add it again, choose Override System Protections, not Choose "
                     "Apps, then restart it.")


@pytest.mark.parametrize("state", [access.FULL, access.LIMITED, access.MISSING])
def test_doctor_reads_the_permission_where_the_app_does(macos, monkeypatch, state):
    macos(27, 3)
    monkeypatch.setitem(sys.modules, "ApplicationServices", FakeTrust(state))
    real = {name: DEFAULT_PROBES[name] for name in ("accessibility_trusted", "accessibility_limited")}
    c = by_name(run_checks(Config(), probes(**real)))["accessibility"]
    assert (c.ok, c.detail) == {access.FULL: (True, "trusted"),
                                access.LIMITED: (False, "trusted for chosen apps only"),
                                access.MISSING: (False, "not trusted")}[state]


def test_paste_keycode_shows_the_input_source_and_the_keycode():
    c = by_name(run_checks(Config(), probes()))["paste_keycode"]
    assert c.ok and c.detail == "ABC - India: keycode 9" and c.fix == ""


def test_paste_keycode_fallback_is_a_warning_naming_the_source():
    """Keycode 9 is right on every ANSI-descended layout, so this is a hint, not a failure."""
    c = by_name(run_checks(Config(), probes(
        paste_keycode=lambda: KeycodeResolution("Hindi - Devanagari", 9, True))))["paste_keycode"]
    assert not c.ok and c.fix == ""
    assert "Hindi - Devanagari" in c.detail and "keycode 9" in c.detail


def test_paste_keycode_probe_error_is_a_warning_not_fatal():
    c = by_name(run_checks(Config(), probes(
        paste_keycode=lambda: (_ for _ in ()).throw(OSError("no Carbon")))))["paste_keycode"]
    assert not c.ok and c.fix == "" and "no Carbon" in c.detail


def test_paste_keycode_comes_right_after_accessibility():
    names = [c.name for c in run_checks(Config(), probes())]
    assert names[names.index("accessibility") + 1] == "paste_keycode"


def test_input_monitoring_not_granted_has_fix():
    c = by_name(run_checks(Config(), probes(input_monitoring=lambda: False)))
    assert not c["input_monitoring"].ok and "Input Monitoring" in c["input_monitoring"].fix


def test_secure_input_names_pid_and_fix():
    c = by_name(run_checks(Config(), probes(secure_input_pid=lambda: 4242)))
    assert not c["secure_input"].ok
    assert "4242" in c["secure_input"].detail
    assert c["secure_input"].fix == "Turn off Secure Keyboard Entry in Terminal/iTerm, close password prompts"


def test_silent_mic_fails_with_mic_fix():
    c = by_name(run_checks(Config(), probes(mic_rms=lambda: 0.0)))
    assert not c["mic_rms"].ok and "Microphone" in c["mic_rms"].fix
    assert by_name(run_checks(Config(), probes(mic_rms=lambda: 1e-4)))["mic_rms"].ok is False
    assert by_name(run_checks(Config(), probes(mic_rms=lambda: 2e-4)))["mic_rms"].ok is True


def test_mic_capture_error_is_a_failed_check_not_a_crash():
    c = by_name(run_checks(Config(), probes(mic_rms=lambda: (_ for _ in ()).throw(RuntimeError("no input")))))
    assert not c["mic_rms"].ok and "no input" in c["mic_rms"].detail and c["mic_rms"].fix


def test_low_ram_fails():
    c = by_name(run_checks(Config(), probes(free_ram_gb=lambda: 0.8)))
    assert not c["ram"].ok


def test_mic_probe_timeout_sentinel_fails_with_mic_fix():
    from sayso.doctor import MIC_PROBE_TIMEOUT

    c = by_name(run_checks(Config(), probes(mic_rms=lambda: MIC_PROBE_TIMEOUT)))
    assert not c["mic_rms"].ok
    assert "Microphone" in c["mic_rms"].fix


def test_no_input_devices_skips_capture_and_fails_with_mic_fix():
    calls = []

    def boom():
        calls.append(1)
        return 0.02

    c = by_name(run_checks(Config(), probes(input_devices=lambda: [], mic_rms=boom)))
    assert not c["mic_rms"].ok and "Microphone" in c["mic_rms"].fix
    assert calls == []  # never opened a stream when there is nothing to open it on


def test_input_devices_probe_error_fails_microphone_with_mic_fix():
    c = by_name(run_checks(Config(), probes(
        input_devices=lambda: (_ for _ in ()).throw(RuntimeError("query failed")))))
    assert not c["microphone"].ok
    assert "query failed" in c["microphone"].detail
    assert c["microphone"].fix == "System Settings > Privacy & Security > Microphone: allow your terminal app."


def test_accessibility_probe_error_fails_with_settings_path():
    c = by_name(run_checks(Config(), probes(
        accessibility_trusted=lambda: (_ for _ in ()).throw(OSError("no such lib")))))
    assert not c["accessibility"].ok
    assert "no such lib" in c["accessibility"].detail
    assert "Privacy & Security" in c["accessibility"].fix


def test_input_monitoring_probe_error_fails_with_settings_path():
    c = by_name(run_checks(Config(), probes(
        input_monitoring=lambda: (_ for _ in ()).throw(OSError("no such lib")))))
    assert not c["input_monitoring"].ok
    assert "no such lib" in c["input_monitoring"].detail
    assert "Input Monitoring" in c["input_monitoring"].fix


def test_secure_input_probe_error_is_a_warning_not_fatal():
    c = by_name(run_checks(Config(), probes(
        secure_input_pid=lambda: (_ for _ in ()).throw(FileNotFoundError("ioreg missing")))))
    assert not c["secure_input"].ok
    assert "ioreg missing" in c["secure_input"].detail
    assert c["secure_input"].fix == ""


# ---- remote_stt (only when stt.backend = "remote") -------------------------------------------

REMOTE_FIX = ("check that the server is running and reachable "
             "(or wait: /health says ready=false while it is loading or waiting for GPU memory)")


def remote_cfg(tmp_path, **overrides):
    return load_config(tmp_path / "none.toml", overrides={"stt.backend": "remote", "stt.remote_url": "https://api.example.com", **overrides})


def test_no_remote_check_on_the_local_backend():
    """A check that fails for a service you are not using is noise."""
    assert "remote_stt" not in by_name(run_checks(Config(), probes()))


def test_remote_stt_ok_shows_the_model_and_device(tmp_path):
    health = {"ok": True, "model": "medium", "device": "cuda"}
    c = by_name(run_checks(remote_cfg(tmp_path),
                           probes(remote_health=lambda url, t: health)))["remote_stt"]
    assert c.ok and "medium" in c.detail and "cuda" in c.detail
    assert "api.example.com" in c.detail


def test_remote_stt_unreachable_names_the_restart_command(tmp_path):
    def boom(url, timeout_s):
        raise OSError("no route to host")

    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=boom)))["remote_stt"]
    assert not c.ok and c.fix == REMOTE_FIX
    assert "OSError" in c.detail


def test_remote_stt_health_asks_with_a_three_second_timeout(tmp_path):
    seen = []
    run_checks(remote_cfg(tmp_path),
               probes(remote_health=lambda url, t: seen.append((url, t)) or {"ok": True}))
    assert seen == [("https://api.example.com", 3.0)]


def test_a_service_answering_not_ok_is_a_failure_too(tmp_path):
    c = by_name(run_checks(remote_cfg(tmp_path),
                           probes(remote_health=lambda url, t: {"ok": False})))["remote_stt"]
    assert not c.ok and c.fix == REMOTE_FIX


@pytest.mark.parametrize("name, repo, fix", [
    ("large", "Systran/faster-whisper-large-v3", "first run downloads it, about 3.1 GB"),
    ("large-v3-turbo", "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
     "first run downloads it, about 1.6 GB"),
    ("small", "Systran/faster-whisper-small", "first run downloads it, about 487 MB"),
    ("Kavya-Labs/whisper-hinglish-ct2", "Kavya-Labs/whisper-hinglish-ct2",
     "first run downloads it")])
def test_the_model_check_names_the_repository_and_its_size(name, repo, fix):
    """The repository faster-whisper fetches, and its size from the table the app uses, not
    "faster-whisper-<name>" and the size of small for every model."""
    cfg = load_config(None, {"stt.backend": "whisper", "stt.whisper_model": name})
    c = by_name(run_checks(cfg, probes(whisper_cached=lambda size: False)))["whisper_cache"]
    assert (c.ok, c.detail, c.fix) == (False, repo, fix)
    c = by_name(run_checks(cfg, probes()))["whisper_cache"]
    assert (c.ok, c.detail, c.fix) == (True, repo, "")


def test_a_model_folder_sayso_may_not_open_is_named_in_the_report(locked_folder, monkeypatch):
    """HF_HOME or HF_HUB_CACHE naming a folder Sayso may not open: the report still comes (it
    ended in a PermissionError), and says why a first-run download cannot work there. The real
    checks, not stand-ins."""
    import huggingface_hub.constants
    from sayso.stt import whisper_local

    hub = locked_folder / "hub"
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(hub))
    cfg = load_config(None, {"stt.backend": "whisper", "stt.whisper_model": "medium"})
    real = probes(whisper_cached=whisper_local.whisper_cache_present,
                  hub_cache_writable=whisper_local.hub_cache_writable)
    c = by_name(run_checks(cfg, real))["whisper_cache"]
    assert (c.ok, c.detail) == (False, "Systran/faster-whisper-medium")
    assert c.fix == (f"Sayso cannot write to {hub}, the folder the model is kept in: check its "
                     f"permissions, or where HF_HUB_CACHE or HF_HOME point")


def test_the_local_whisper_cache_still_matters_on_the_remote_backend(tmp_path):
    """It is the fallback. A missing cache means an outage has no floor under it."""
    c = by_name(run_checks(remote_cfg(tmp_path),
                           probes(whisper_cached=lambda size: False,
                                  remote_health=lambda url, t: {"ok": True})))
    assert not c["whisper_cache"].ok


def test_remote_stt_not_ready_is_a_finding_with_the_wait_hint(tmp_path):
    c = by_name(run_checks(remote_cfg(tmp_path),
                           probes(remote_health=lambda url, t: {"ok": True, "ready": False})))["remote_stt"]
    assert c.ok is False and "ready" in c.fix


def test_remote_stt_names_a_dead_refiner_in_the_detail(tmp_path):
    """Covers an older server: no `state` field at all, just the raw `ok` flag."""
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": False}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True and "qwen3-coder:30b not responding on the server" in c.detail


def test_remote_stt_yielding_refiner_is_not_an_error_and_names_holding_models(tmp_path):
    """The real v0.4.0 shape: ok False, state yielding, holding names a model."""
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": False,
                     "state": "yielding", "holding": ["qwen3-coder:30b-64k"]}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True and c.fix == ""
    assert "not responding" not in c.detail
    assert "yielding" in c.detail and "qwen3-coder:30b-64k" in c.detail


def test_remote_stt_yielding_refiner_joins_multiple_holding_models(tmp_path):
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": False,
                     "state": "yielding", "holding": ["qwen3-coder:30b-64k", "other:model"]}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True
    assert "qwen3-coder:30b-64k" in c.detail and "other:model" in c.detail


YIELDS_AND_NAMES_NO_MODEL = "; refiner yielding to other GPU work, cleanup skipped"


def test_remote_stt_yielding_with_empty_holding_names_no_model(tmp_path):
    """VRAM is short but /api/ps shows nothing resident: another GPU job, not a model."""
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": False,
                     "state": "yielding", "holding": []}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True and c.fix == ""
    assert "not responding" not in c.detail and "another model" not in c.detail
    assert YIELDS_AND_NAMES_NO_MODEL in c.detail


def test_remote_stt_yielding_with_missing_holding_names_no_model(tmp_path):
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": False,
                     "state": "yielding"}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True and c.fix == ""
    assert "not responding" not in c.detail
    assert YIELDS_AND_NAMES_NO_MODEL in c.detail


def test_remote_stt_yielding_with_non_list_holding_does_not_crash(tmp_path):
    """`holding` isn't a list this server sent; harden it to [] instead of failing the check."""
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": False,
                     "state": "yielding", "holding": 42}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True and c.fix == ""
    assert "not responding" not in c.detail and YIELDS_AND_NAMES_NO_MODEL in c.detail


def test_remote_stt_yielding_with_string_holding_wraps_it_as_one_name(tmp_path):
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": False,
                     "state": "yielding", "holding": "qwen3-coder:30b-64k"}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True and c.fix == ""
    assert "qwen3-coder:30b-64k" in c.detail and YIELDS_AND_NAMES_NO_MODEL not in c.detail


def test_remote_stt_yielding_with_none_in_holding_list_does_not_crash(tmp_path):
    """A malformed element must not raise (join uses str()) or read as unreachable."""
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": False,
                     "state": "yielding", "holding": [None]}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True and c.fix == ""
    assert "not responding" not in c.detail


def test_remote_stt_unknown_state_with_ok_false_prints_not_responding(tmp_path):
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": False,
                     "state": "warming"}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True and "qwen3-coder:30b not responding on the server" in c.detail


def test_remote_stt_unknown_state_with_ok_true_is_silent(tmp_path):
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": True,
                     "state": "warming"}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True
    assert "not responding" not in c.detail and "yielding" not in c.detail


def test_remote_stt_yielding_never_fails_the_check(tmp_path):
    """Yielding is never treated as `ready=False`; doctor keeps exiting 0 while it waits."""
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": False,
                     "state": "yielding", "holding": ["qwen3-coder:30b-64k"]}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True


def test_remote_stt_cold_refiner_says_not_responding(tmp_path):
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": False,
                     "state": "cold"}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True and "qwen3-coder:30b not responding on the server" in c.detail
    assert "yielding" not in c.detail


def test_remote_stt_ok_state_is_silent(tmp_path):
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": True,
                     "state": "ok"}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True
    assert "not responding" not in c.detail and "yielding" not in c.detail
    assert c.detail == "large-v3 on cuda at https://api.example.com"


def test_remote_stt_missing_state_with_ok_refiner_is_silent(tmp_path):
    h = {"ok": True, "ready": True, "model": "large-v3", "device": "cuda",
         "refiner": {"backend": "ollama", "model": "qwen3-coder:30b", "ok": True}}
    c = by_name(run_checks(remote_cfg(tmp_path), probes(remote_health=lambda url, t: h)))["remote_stt"]
    assert c.ok is True
    assert "not responding" not in c.detail and "yielding" not in c.detail
    assert c.detail == "large-v3 on cuda at https://api.example.com"


# ---- globe_key (only when the chord uses <fn>) -----------------------------------------------

GLOBE_FIX = 'System Settings > Keyboard > "Press Globe key to" > Do Nothing'


def test_globe_key_do_nothing_passes():
    c = by_name(run_checks(Config(), probes(globe_key_usage=lambda: 0)))["globe_key"]
    assert c.ok is True
    assert c.detail == "Press Globe key to: Do Nothing"


@pytest.mark.parametrize("usage, action", [(1, "Change Input Source"),
                                           (2, "Show Emoji & Symbols"),
                                           (3, "Start Dictation"),
                                           (7, "setting 7"),
                                           (None, "not set, so the macOS default")])
def test_globe_key_doing_anything_warns_with_the_exact_fix(usage, action):
    """macOS would open the emoji picker, switch input source or start its own dictation on the
    very press that starts ours. A warning, not fatal: dictation itself still works."""
    c = by_name(run_checks(Config(), probes(globe_key_usage=lambda: usage)))["globe_key"]
    assert c.ok is False and c.fix == ""
    assert f"Press Globe key to: {action}." in c.detail
    assert GLOBE_FIX in c.detail


def test_globe_key_probe_error_is_a_warning_not_a_crash():
    c = by_name(run_checks(Config(), probes(
        globe_key_usage=lambda: (_ for _ in ()).throw(ValueError("bad output")))))["globe_key"]
    assert c.ok is False and c.fix == ""
    assert "bad output" in c.detail


def test_globe_key_is_not_checked_or_probed_for_a_chord_without_fn(tmp_path):
    def must_not_probe():
        raise AssertionError("the Globe setting is irrelevant to this chord")

    cfg = load_config(tmp_path / "none.toml", overrides={"hotkey.chord": "<ctrl>+<shift>+<space>"})
    c = by_name(run_checks(cfg, probes(globe_key_usage=must_not_probe)))
    assert "globe_key" not in c


def test_macos_dictation_on_is_a_warning_with_what_to_check():
    c = by_name(run_checks(Config(), probes(dictation_enabled=lambda: True)))["dictation_shortcut"]
    assert not c.ok and c.fix == ""          # a warning: dictation still works
    assert '"Press Globe key twice"' in c.detail and "Keyboard > Dictation" in c.detail


def test_macos_dictation_off_adds_no_line():
    assert "dictation_shortcut" not in by_name(run_checks(Config(), probes()))


def test_macos_dictation_probe_error_is_a_warning_not_a_crash():
    c = by_name(run_checks(Config(), probes(
        dictation_enabled=lambda: (_ for _ in ()).throw(ValueError("bad")))))["dictation_shortcut"]
    assert not c.ok and c.detail.startswith("check failed")


def test_macos_dictation_is_not_probed_for_a_chord_without_fn(tmp_path):
    cfg = load_config(tmp_path / "none.toml", overrides={"hotkey.chord": "<ctrl>+<shift>+<space>"})

    def must_not_probe():
        raise AssertionError("probed")

    assert "dictation_shortcut" not in by_name(run_checks(cfg, probes(dictation_enabled=must_not_probe)))


def test_the_default_globe_probe_reads_hitoolbox_and_maps_unset_to_none(monkeypatch):
    """The real probe, with CoreFoundation itself faked: no test reads the developer's own Mac.
    It is the same reader the setup guide uses (globe.py)."""
    import sys
    import types

    from sayso import doctor

    seen, answers = [], iter([2, None])
    fake = types.ModuleType("CoreFoundation")
    fake.CFPreferencesAppSynchronize = lambda domain: seen.append(("sync", domain))
    fake.CFPreferencesCopyAppValue = lambda key, domain: seen.append((key, domain)) or next(answers)
    monkeypatch.setitem(sys.modules, "CoreFoundation", fake)
    assert doctor._globe_key_usage() == 2
    assert doctor._globe_key_usage() is None   # never set
    assert seen[:2] == [("sync", "com.apple.HIToolbox"), ("AppleFnUsageType", "com.apple.HIToolbox")]
    assert doctor.GLOBE_KEY_ACTIONS[2] == "Show Emoji & Symbols"


# ---- the whisper.cpp backend ----------------------------------------------------------------

def cpp_probes(installed=True, metal_built=True, present=True, last=None, **over):
    return probes(
        whispercpp_runtime=lambda: ({"installed": True, "version": "1.5.1", "metal_built": metal_built}
                                    if installed else {"installed": False, "error": "ModuleNotFoundError"}),
        whispercpp_model=lambda name, directory: present,
        whispercpp_last_load=lambda directory: last, **over)


def cpp_cfg(**extra):
    return load_config(None, {"stt.backend": "whispercpp", **extra})


def test_the_backend_is_always_reported():
    assert by_name(run_checks(Config(), probes()))["stt_backend"].detail.startswith("auto, running whisper (medium")
    assert by_name(run_checks(cpp_cfg(), cpp_probes()))["stt_backend"].detail == \
        "whispercpp (large-v3-turbo-q5_0)"


def test_whispercpp_replaces_the_faster_whisper_cache_check():
    c = by_name(run_checks(cpp_cfg(), cpp_probes()))
    assert "whisper_cache" not in c
    assert {"whispercpp_install", "whispercpp_model", "whispercpp_metal"} <= set(c)
    assert c["whispercpp_model"].ok and "large-v3-turbo-q5_0" in c["whispercpp_model"].detail


def test_a_missing_model_says_the_first_run_downloads_it():
    c = by_name(run_checks(cpp_cfg(), cpp_probes(present=False)))["whispercpp_model"]
    assert not c.ok and "574 MB" in c.fix and "SHA256" in c.fix
    assert "from models.syahi.sh," in c.fix and "Hugging Face" not in c.fix


def test_a_missing_optional_model_names_the_host_it_comes_from():
    cfg = cpp_cfg(**{"stt.whispercpp_model": "medium-q5_0"})
    fix = by_name(run_checks(cfg, cpp_probes(present=False)))["whispercpp_model"].fix
    assert "from huggingface.co," in fix and "syahi" not in fix


def test_a_missing_package_names_the_extra():
    c = by_name(run_checks(cpp_cfg(), cpp_probes(installed=False)))["whispercpp_install"]
    assert not c.ok and "--extra whispercpp" in c.fix


def test_a_missing_package_in_the_packaged_app_points_at_the_whisper_backend(monkeypatch):
    monkeypatch.setattr("sys.frozen", True, raising=False)
    c = by_name(run_checks(cpp_cfg(), cpp_probes(installed=False)))["whispercpp_install"]
    assert not c.ok and "Sayso.dmg" in c.fix and "uv sync" not in c.fix
    assert c.fix.startswith("the Sayso app could not load its bundled whisper.cpp")
    assert "stt.backend = whisper" in c.fix


def test_from_source_the_advice_is_the_extra(monkeypatch):
    monkeypatch.delattr("sys.frozen", raising=False)
    c = by_name(run_checks(cpp_cfg(), cpp_probes(installed=False)))["whispercpp_install"]
    # Both extras: `uv sync` with one of them takes out the library of the other.
    assert c.fix.startswith("uv sync --extra whispercpp --extra smart")


def test_metal_in_use_at_the_last_load():
    c = by_name(run_checks(cpp_cfg(), cpp_probes(last={"gpu": True})))["whispercpp_metal"]
    assert c.ok and "in use" in c.detail


def test_metal_not_in_use_is_a_warning_not_fatal():
    c = by_name(run_checks(cpp_cfg(), cpp_probes(last={"gpu": False})))["whispercpp_metal"]
    assert not c.ok and "CPU" in c.detail and c.fix == ""


def test_metal_unconfirmed_before_the_first_load():
    c = by_name(run_checks(cpp_cfg(), cpp_probes(last=None)))["whispercpp_metal"]
    assert not c.ok and "unconfirmed" in c.detail and "Metal is in this build" in c.detail


def test_a_build_without_metal_is_said_so():
    c = by_name(run_checks(cpp_cfg(), cpp_probes(metal_built=False, last=None)))["whispercpp_metal"]
    assert "no Metal backend" in c.detail


def test_gpu_off_in_config_is_reported():
    c = by_name(run_checks(cpp_cfg(**{"stt.whispercpp_gpu": False}), cpp_probes()))["whispercpp_metal"]
    assert "stt.whispercpp_gpu" in c.detail


def test_whispercpp_dictation_is_local_only_in_the_privacy_line():
    assert "none: local only" in by_name(run_checks(cpp_cfg(), cpp_probes()))["privacy"].detail


def test_default_runtime_probe_does_not_load_a_model():
    """It may import pywhispercpp (or report it missing) and read its backend list: no model."""
    from sayso.doctor import _whispercpp_runtime
    info = _whispercpp_runtime()
    assert isinstance(info["installed"], bool)


def test_smart_checks_appear_only_for_the_smart_backend_and_say_what_is_missing():
    cfg = load_config(None, {"refine.backend": "smart"})
    c = by_name(run_checks(cfg, probes(smart_model=lambda d: None,
                                       smart_runtime=lambda: {"installed": False, "error": "ImportError"})))
    assert not c["polished_model"].ok and "Polished in the Sayso menu" in c["polished_model"].fix
    assert not c["polished_runtime"].ok and "ImportError" in c["polished_runtime"].detail
    assert c["polished_runtime"].fix == "uv sync --extra whispercpp --extra smart"
    assert "polished_model" not in by_name(run_checks(Config(), probes()))


def test_smart_checks_pass_with_the_model_and_metal(tmp_path):
    cfg = load_config(None, {"refine.backend": "smart"})
    c = by_name(run_checks(cfg, probes(smart_model=lambda d: tmp_path / "m.gguf",
                                       smart_runtime=lambda: {"installed": True, "version": "0.3.38",
                                                              "metal": True})))
    assert c["polished_model"].ok and c["polished_runtime"].ok and "Metal present" in c["polished_runtime"].detail


def test_the_mic_probe_names_a_hung_open_as_the_stall_hint(monkeypatch):
    """Review N4: the probe's allowance covers the open and the first block together, and an
    open that never finishes comes back as the named MicStalled, not the blunt timeout."""
    from sayso import doctor, recorder
    from sayso.recorder import MIC_STALL_HINT, MicOpenTimeout, MicStalled

    made = []

    class HungOpen:
        def __init__(self, *a, **kw):
            made.append(kw)

        def start(self):
            raise MicOpenTimeout("did not open")

        def close(self):
            pass

    monkeypatch.setattr(recorder, "Recorder", HungOpen)
    with pytest.raises(MicStalled) as info:
        doctor._mic_rms()
    assert str(info.value) == MIC_STALL_HINT.format(seconds=doctor.MIC_PROBE_STALL_S)
    assert made[0]["open_timeout"] == doctor.MIC_PROBE_STALL_S
    assert doctor.MIC_PROBE_TIMEOUT_S > doctor.MIC_PROBE_STALL_S + recorder.LAST_SOUND_WAIT_S + 2.0


def test_the_mic_probe_names_a_microphone_that_macos_keeps(monkeypatch):
    """Not as a permission that is missing, and at once."""
    from sayso import doctor, recorder

    recorder._ending["an end that hangs"] = recorder._now() - 60
    began = time.monotonic()
    with pytest.raises(recorder.MicStuck) as info:
        doctor._mic_rms()
    assert str(info.value) == recorder.MIC_STUCK_HINT
    assert time.monotonic() - began < 2


@pytest.mark.parametrize("comes_through", [True, False])
def test_the_mic_probe_waits_beside_an_end_that_may_only_be_slow(monkeypatch, comes_through):
    """As a press does: a headset can take five seconds to end, and the microphone works then."""
    from test_recorder import FakeStream

    from sayso import doctor, recorder

    let_go = threading.Event()

    def opens_after_the_end(sample_rate, callback):
        assert let_go.wait(5)
        return FakeStream(callback, autofeed=sample_rate)

    def end():
        recorder._ending.clear()
        let_go.set()

    recorder._ending["a slow end"] = recorder._now() - 4
    monkeypatch.setattr(recorder, "_default_stream_factory", opens_after_the_end)
    monkeypatch.setattr(doctor, "MIC_PROBE_STALL_S", 2.0 if comes_through else 0.3)
    if comes_through:
        threading.Timer(0.2, end).start()
        assert doctor._mic_rms() == 0.0     # it heard silence
    else:
        with pytest.raises(recorder.MicStuck):
            doctor._mic_rms()
        end()


@pytest.mark.parametrize("rate", [16000, 44100])
def test_the_mic_probe_waits_for_a_first_sound_that_is_on_its_way(monkeypatch, rate):
    """On top of its allowance, as a press does. It records at the rate it is asked for."""
    from sayso import doctor, recorder

    asked = []

    class Silent:
        def __init__(self, sample_rate, **kw):
            asked.append(sample_rate)

        def start(self):
            pass

        def wait_ready(self, timeout):
            asked.append(timeout)
            return False

        def close(self):
            pass

    monkeypatch.setattr(recorder, "Recorder", Silent)
    monkeypatch.setattr(doctor, "time", types.SimpleNamespace(monotonic=lambda: 100.0))
    with pytest.raises(recorder.MicStalled):
        doctor._mic_rms(rate)
    assert asked == [rate, pytest.approx(doctor.MIC_PROBE_STALL_S + recorder.LAST_SOUND_WAIT_S)]


@pytest.mark.parametrize("ends", ["after its time", "with Ctrl+C"])
def test_the_mic_probe_is_over_only_when_the_microphone_is_closed(monkeypatch, ends):
    """`sayso doctor` ends soon after it. A stream that was still closing then was closed a second
    time by sounddevice's exit handler, and one run in eight ended with "Abort trap: 6". A healthy
    microphone keeps that handler, also after Ctrl+C: nothing is left for it to close."""
    from sayso import doctor, recorder

    closed, taken_out = [], []

    class SlowToClose:
        def __init__(self, sample_rate, callback):
            self.callback = callback

        def start(self):
            self.callback(np.full((8000, 1), 0.5, dtype=np.float32), 8000, None, None)

        def stop(self):
            if ends == "with Ctrl+C":
                signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            time.sleep(0.1)

        def close(self):
            closed.append(self)

    monkeypatch.setattr(recorder.atexit, "unregister", taken_out.append)
    monkeypatch.setattr(recorder, "_default_stream_factory", SlowToClose)
    monkeypatch.setattr(recorder, "_default_audio_init", lambda: None)
    monkeypatch.setattr(recorder, "_default_input_device", lambda: 41)
    monkeypatch.setattr(recorder, "_refresh_portaudio_devices", lambda: None)
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        if ends == "with Ctrl+C":
            with pytest.raises(KeyboardInterrupt):
                doctor._mic_rms()
        else:
            assert doctor._mic_rms() == pytest.approx(0.5)
        assert len(closed) == 1 and not taken_out
    finally:
        signal.signal(signal.SIGINT, before)


@pytest.mark.parametrize("ends", ["after its time", "with Ctrl+C", "with two of them", "at once"])
def test_the_mic_probe_leaves_no_exit_handler_beside_a_stuck_microphone(monkeypatch, ends):
    """macOS has not decided about the microphone yet, so the probe never comes back. `sayso doctor`
    ends beside it, and sounddevice's exit handler would abort the process."""
    from sayso import doctor, recorder

    gate, inside, taken_out = threading.Event(), threading.Event(), []
    audio = types.ModuleType("sounddevice")
    audio._exit_handler = object()

    class Stuck:
        def __init__(self, *a, **kw):
            pass

        def start(self):
            inside.set()
            gate.wait(10)
            raise OSError("over")

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "sounddevice", audio)
    monkeypatch.setattr(recorder, "Recorder", Stuck)
    monkeypatch.setattr(recorder.atexit, "unregister", taken_out.append)
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        if ends != "after its time":
            me = threading.main_thread().ident
            for s in {"with Ctrl+C": (0.1,), "with two of them": (0.1, 0.2), "at once": ()}[ends]:
                threading.Timer(s, signal.pthread_kill, (me, signal.SIGINT)).start()
            if ends == "at once":   # Ctrl+C while the probe's thread is only just starting
                class Interrupted(threading.Thread):
                    def start(self):
                        super().start()
                        raise KeyboardInterrupt

                monkeypatch.setattr(threading, "Thread", Interrupted)
            monkeypatch.setattr(doctor, "CTRL_C_WAIT_S", 5.0 if ends == "with two of them" else 0.1)
            began = time.monotonic()
            with pytest.raises(KeyboardInterrupt):
                doctor._mic_rms()
            assert time.monotonic() - began < 2.0   # the second one is not made to wait
        else:
            monkeypatch.setattr(doctor, "MIC_PROBE_TIMEOUT_S", 0.1)
            assert doctor._mic_rms() is doctor.MIC_PROBE_TIMEOUT
        assert inside.is_set() and taken_out == [audio._exit_handler]
    finally:
        signal.signal(signal.SIGINT, before)
        gate.set()


@pytest.mark.parametrize("backend", ["openai", "smart"])
def test_clean_up_off_asks_no_clean_up_server_and_checks_no_smart_model(backend):
    """refine.strength = "off" runs no clean-up, so the checks leave every clean-up server and
    the Smart model alone, whatever tier is kept for later."""
    def never(*a):
        raise AssertionError("a clean-up server was asked")

    cfg = load_config(None, {"refine.backend": backend, "refine.strength": "off",
                             "refine.base_url": "https://llm.kavyalabs.example/v1",
                             "refine.model": "kavya-small"})
    c = by_name(run_checks(cfg, probes(openai_models=never,
                                       smart_present=never)))
    assert not {"refiner_server", "refiner_model", "polished_model",
                "polished_runtime"} & set(c)
    assert all(x.ok for x in c.values())


# ---- sound_library (the PortAudio in use) ----------------------------------------------------

def test_doctor_names_the_portaudio_it_loaded(monkeypatch, capsys):
    text = "PortAudio V19.7.0-devel, revision 147dd72+sayso.1175"
    monkeypatch.setattr(doctor, "run_checks", lambda cfg: [])
    monkeypatch.setitem(sys.modules, "sounddevice",
                        types.SimpleNamespace(get_portaudio_version=lambda: (1246976, text)))
    assert cli.main(["doctor"]) == 0
    assert capsys.readouterr().out == f"ok   sound_library    {text}\n"


def test_doctor_goes_on_when_portaudio_cannot_be_loaded(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "run_checks", lambda cfg: [])
    monkeypatch.setitem(sys.modules, "sounddevice", None)   # as if it could not be imported
    assert cli.main(["doctor"]) == 0
    assert capsys.readouterr().out.startswith("WARN sound_library    could not be loaded: ")
