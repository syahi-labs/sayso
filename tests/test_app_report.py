"""Check Setup in plain words, and the Test Microphone answers. No microphone is opened here."""
import pytest

from sayso import doctor, recorder
from sayso.keylayout import fallback_resolution
from sayso.app import report
from sayso.config import Config
import dataclasses


def checks_for(**overrides):
    cfg = Config()
    probes = {
        "free_ram_gb": lambda: 8.0,
        "whisper_cached": lambda size: True,
        "input_devices": lambda: ["Built-in Microphone"],
        "accessibility_trusted": lambda: True,
        "input_monitoring": lambda: True,
        "secure_input_pid": lambda: None,
        "paste_keycode": lambda: doctor.resolve_paste_keycode(),
    }
    probes.update(overrides)
    return cfg, probes


def test_run_setup_checks_swaps_in_a_probe_that_refuses_to_open_the_microphone():
    cfg, base = checks_for()
    seen = {}

    def runner(c, probes=None):
        seen["mic"] = probes["mic_rms"]
        return doctor.run_checks(c, {**base, **probes})

    lines = report.run_setup_checks(cfg, runner=runner)
    assert seen["mic"] is report._skip_mic
    with pytest.raises(report._MicSkipped):
        seen["mic"]()
    assert all(line.label != "Mic rms" for line in lines)
    assert any(line.label == "Microphone" for line in lines)


def test_a_real_mic_probe_is_never_reached_by_the_setup_check():
    cfg, base = checks_for()
    called = []
    base["mic_rms"] = lambda: called.append(1)   # the runner's own probes win over the default
    report.run_setup_checks(cfg, runner=lambda c, probes=None: doctor.run_checks(c, {**base, **probes}))
    assert called == []


def test_the_report_says_microphone_and_permissions_in_app_words():
    cfg, probes = checks_for(input_devices=lambda: [], accessibility_trusted=lambda: False,
                             input_monitoring=lambda: False, secure_input_pid=lambda: 321)
    checks = doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic})
    lines = {l.label: l for l in report.format_report(checks, cfg)}
    assert lines["Microphone"].status == report.ATTENTION and "System Settings > Sound" in lines["Microphone"].text
    assert lines["Accessibility"].status == report.ATTENTION
    assert lines["Input Monitoring"].status == report.ATTENTION
    assert lines["Accessibility"].text == "Not allowed yet. Choose Setup Guide and allow Sayso."
    assert "Secure Keyboard Entry" in lines["Secure Keyboard Entry"].label
    for line in lines.values():
        assert "your terminal app" not in line.text.lower()
    assert report.needs_attention(list(lines.values()))


@pytest.mark.parametrize("version, name", [((26, 0), "Accessibility"),
                                           ((27, 0), "Device Control and Data Access"),
                                           ((27, 3), "System & App Protection Override")])
def test_the_report_names_the_setting_as_this_macos_does(macos, version, name):
    macos(*version)
    for trusted, limited, text in (
            (True, False, "Allowed."),
            (False, False, "Not allowed yet. Choose Setup Guide and allow Sayso."),
            (True, True, "Allowed for chosen apps only, so Sayso cannot paste. Choose Setup Guide to "
                         "change that.")):
        cfg, probes = checks_for(accessibility_trusted=lambda t=trusted: t,
                                 accessibility_limited=lambda t=limited: t)
        lines = report.format_report(doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic}),
                                     cfg)
        line, = [found for found in lines if found.label == name]
        assert line.text == text
        assert line.status == (report.OK if text == "Allowed." else report.ATTENTION)


def test_a_healthy_setup_reads_ok_and_does_not_need_attention():
    cfg, probes = checks_for()
    checks = doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic})
    lines = report.format_report(checks, cfg)
    by = {l.label: l for l in lines}
    assert by["Microphone"].status == report.OK
    assert by["Microphone"].text == "Found: Built-in Microphone"
    assert by["Accessibility"].text == "Allowed."
    assert by["Memory"].text == "Enough free memory"
    assert by["Speech"].text == "Runs on this Mac" and by["Speech model"].text == "Ready"
    assert by["Privacy"].text.startswith("Everything stays on this Mac. Recordings: ")
    assert not report.needs_attention(lines)


def test_a_missing_speech_model_points_at_the_guide():
    cfg, probes = checks_for(whisper_cached=lambda size: False)
    checks = doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic})
    line = next(l for l in report.format_report(checks, cfg) if l.label == "Speech model")
    assert line.status == report.ATTENTION and line.text == report.NOT_DOWNLOADED


def test_the_last_problem_is_added_at_the_end():
    cfg, probes = checks_for()
    checks = doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic})
    lines = report.format_report(checks, cfg, "MicStalled: nothing")
    assert lines[-1] == report.ReportLine("Last problem", report.ATTENTION, "MicStalled: nothing")


def test_mic_test_messages():
    assert report.mic_test_message(0.02) == "The microphone works."
    assert report.mic_test_message(0.0).startswith("No audio from the microphone.")
    assert "did not respond" in report.mic_test_message(doctor.MIC_PROBE_TIMEOUT)
    err = report.mic_test_message(RuntimeError("PortAudio 1234 boom"))
    assert "Microphone" in err and "1234" not in err


def test_a_microphone_that_macos_keeps_is_no_question_of_its_cable_or_a_switch(monkeypatch):
    """Through the real probe and the real recorder. Nothing is opened."""
    recorder._ending["an end that hangs"] = recorder._now() - 60
    opened = []
    monkeypatch.setattr(recorder, "_default_stream_factory", lambda *a: opened.append(a))
    assert report.test_microphone() == (
        "macOS did not let go of the microphone, so Sayso can't hear you. Quit Sayso, then open it "
        "again.")
    assert opened == []


def test_test_microphone_uses_the_probe_and_catches_its_failures():
    assert "works" in report.test_microphone(lambda: 0.5)

    def boom():
        raise RuntimeError("x")

    assert "could not use the microphone" in report.test_microphone(boom)


def test_test_microphone_opens_it_at_the_rate_of_a_dictation(monkeypatch):
    rates = []
    monkeypatch.setattr(doctor, "_mic_rms", lambda rate: rates.append(rate) or 0.5)
    assert "works" in report.test_microphone(sample_rate=44100)
    assert rates == [44100]


def test_smart_lines_show_only_when_smart_is_chosen():
    smart_cfg = dataclasses.replace(Config(), refine=dataclasses.replace(Config().refine, backend="smart"))
    checks = [doctor.Check("polished_model", False, "x"), doctor.Check("polished_runtime", True, "llama ok")]
    assert report.format_report(checks, Config()) == []
    lines = report.format_report(checks, smart_cfg)
    assert [l.label for l in lines] == ["Polished clean-up model", "Polished clean-up"]
    assert "Choose Polished" in lines[0].text and lines[1].text == "Ready"


JARGON = ("whisper", "pywhispercpp", "llama", "metal", "gguf", "hugging face", "sha256", "keycode",
          "large-v3", "faster-whisper", "/health", "ollama pull", "refine.", "stt.", "uv sync")


def test_no_line_names_a_model_library_key_code_or_setting():
    cfg, probes = checks_for(
        backend_choice=lambda c: ("whispercpp", ""),
        whispercpp_runtime=lambda: {"installed": True, "version": "1.3.0", "metal_built": True},
        whispercpp_model=lambda name, d: True,
        whispercpp_last_load=lambda d: {"gpu": False},
        paste_keycode=lambda: fallback_resolution("U.S."),
        globe_key_usage=lambda: 2)
    checks = doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic})
    lines = report.format_report(checks, cfg)
    for line in lines:
        low = (line.label + " " + line.text).lower()
        assert not any(word in low for word in JARGON), line
    by = {l.label: l for l in lines}
    assert by["Speed (graphics chip)"].text == ("Not using the graphics chip, so dictation may be "
                                                "slower.")
    assert by["Keyboard layout"].text.startswith("U.S.")
    assert by["Globe key"].text.startswith("Your Globe key is set to Show Emoji & Symbols")
    assert by["Speech engine"].text == "Installed"


def test_macos_dictation_on_is_a_plain_note_in_check_setup():
    cfg, probes = checks_for(dictation_enabled=lambda: True)
    checks = doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic})
    by = {l.label: l for l in report.format_report(checks, cfg)}
    line = by["macOS Dictation"]
    assert line.status == report.NOTE
    assert '"Press Globe key twice"' in line.text and "Fix:" not in line.text


def test_problems_come_first_then_notes_then_what_is_fine():
    cfg, probes = checks_for(input_devices=lambda: [], globe_key_usage=lambda: 1)
    checks = doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic})
    order = [l.status for l in report.format_report(checks, cfg)]
    assert order == sorted(order, key=lambda s: {report.ATTENTION: 0, report.NOTE: 1, report.OK: 2}[s])
    assert order[0] == report.ATTENTION and order[-1] == report.OK


def test_an_openai_clean_up_server_is_described_without_its_address():
    cfg = dataclasses.replace(Config(), refine=dataclasses.replace(
        Config().refine, backend="openai", model="my-model", base_url="http://localhost:1234/v1"))
    down = [doctor.Check("refiner_server", False, "unreachable: ConnectionRefusedError", "start it"),
            doctor.Check("refiner_model", False, "skipped", "")]
    by = {l.label: l for l in report.format_report(down, cfg)}
    assert by["Clean-up server"].text == "Sayso cannot reach your server. Check that it is running."
    assert by["Clean-up server"].status == report.ATTENTION
    assert by["Clean-up model"].status == report.NOTE and by["Clean-up model"].text == report.NOT_CHECKED
    up = [doctor.Check("refiner_server", True, "3 models at http://localhost:1234/v1"),
          doctor.Check("refiner_model", False, "my-model", "set refine.model to one of the ids")]
    by = {l.label: l for l in report.format_report(up, cfg)}
    assert by["Clean-up server"].text == "Running" and "localhost" not in by["Clean-up server"].text
    assert by["Clean-up model"].text == "Your server does not have the model in your settings."


def test_privacy_names_a_server_when_dictation_leaves_this_mac():
    cfg = dataclasses.replace(Config(), refine=dataclasses.replace(
        Config().refine, backend="openai", base_url="https://studio.example.com/v1"))
    assert report.privacy_text(cfg).startswith("Dictations are sent to studio.example.com.")
    assert report.privacy_text(Config()).startswith("Everything stays on this Mac.")


def test_a_missing_custom_speech_model_says_the_standard_one_is_used():
    cfg = dataclasses.replace(Config(), stt=dataclasses.replace(Config().stt, whisper_weights="/x"))
    lines = report.format_report([doctor.Check("whisper_cache", False, "no model.bin at /x", "fix")], cfg)
    assert lines[0].label == "Custom speech model"
    assert lines[0].text == "Your custom speech model was not found, so Sayso uses the standard one."


def test_one_verb_for_the_missing_microphone_everywhere():
    from sayso.app import errors as errors_mod

    assert report._BAD["microphone"][1].startswith("No microphone found. Connect one,")
    assert errors_mod._MESSAGES[errors_mod.MIC_MISSING][1].startswith("Connect a microphone")


def test_clean_up_off_shows_no_clean_up_line_and_nothing_needs_attention():
    cfg, probes = checks_for(openai_models=lambda *a: (_ for _ in ()).throw(AssertionError("asked")))
    off = dataclasses.replace(cfg, refine=dataclasses.replace(
        cfg.refine, backend="openai", strength="off", base_url="https://llm.kavyalabs.example/v1"))
    lines = report.format_report(doctor.run_checks(off, {**probes, "mic_rms": report._skip_mic}), off)
    assert not any("Clean-up" in l.label for l in lines)
    assert all(l.status != report.ATTENTION for l in lines)
    # Clean-up checks made while it was on (a report built from older checks) are left out too.
    stale = [doctor.Check("refiner_server", False, "unreachable: x", "start the server"),
             doctor.Check("refiner_model", False, "skipped", ""),
             doctor.Check("polished_model", False, "missing", "download it")]
    for backend in ("openai", "smart"):
        kept = dataclasses.replace(off, refine=dataclasses.replace(off.refine, backend=backend))
        assert report.format_report(stale, kept) == []
