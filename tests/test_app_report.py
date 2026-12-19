"""Check setup in plain words, and the Test microphone answers. No microphone is opened here."""
import pytest

from sayso import doctor
from sayso.app import report
from sayso.config import Config
import dataclasses


def checks_for(**overrides):
    cfg = Config()
    probes = {
        "free_ram_gb": lambda: 8.0,
        "ollama_models": lambda host: (_ for _ in ()).throw(ConnectionError("down")),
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
    assert lines["Accessibility (typing for you)"].status == report.ATTENTION
    assert lines["Input Monitoring (the dictation key)"].status == report.ATTENTION
    assert "Secure Keyboard Entry" in lines["Secure Keyboard Entry"].label
    for line in lines.values():
        assert "your terminal app" not in line.text.lower()
    assert report.needs_attention(list(lines.values()))


def test_a_healthy_setup_reads_ok_and_does_not_need_attention():
    cfg, probes = checks_for()
    checks = doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic})
    lines = report.format_report(checks, cfg)
    by = {l.label: l for l in lines}
    assert by["Microphone"].status == report.OK and "Built-in Microphone" in by["Microphone"].text
    assert by["Accessibility (typing for you)"].text == "Allowed."
    assert by["Memory"].text == "8.0 GB free"
    assert not report.needs_attention(lines)


def test_ollama_is_only_mentioned_for_the_power_tier():
    cfg, probes = checks_for()
    checks = doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic})
    assert not any("Ollama" in l.label for l in report.format_report(checks, cfg))
    power = dataclasses.replace(cfg, refine=dataclasses.replace(cfg.refine, backend="ollama"))
    checks = doctor.run_checks(power, {**probes, "mic_rms": report._skip_mic})
    labels = [l.label for l in report.format_report(checks, power)]
    assert "Ollama (for Power clean-up)" in labels


def test_a_missing_speech_model_points_at_the_guide():
    cfg, probes = checks_for(whisper_cached=lambda size: False)
    checks = doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic})
    line = next(l for l in report.format_report(checks, cfg) if l.label == "Speech model")
    assert line.status == report.ATTENTION and "setup guide" in line.text


def test_the_last_problem_is_added_at_the_end():
    cfg, probes = checks_for()
    checks = doctor.run_checks(cfg, {**probes, "mic_rms": report._skip_mic})
    lines = report.format_report(checks, cfg, "MicStalled: nothing")
    assert lines[-1] == report.ReportLine("Last problem", report.ATTENTION, "MicStalled: nothing")


def test_mic_test_messages():
    assert "works" in report.mic_test_message(0.02)
    assert "silence" in report.mic_test_message(0.0)
    assert "5 seconds" in report.mic_test_message(doctor.MIC_PROBE_TIMEOUT)
    err = report.mic_test_message(RuntimeError("PortAudio 1234 boom"))
    assert "Microphone" in err and "1234" not in err


def test_test_microphone_uses_the_probe_and_catches_its_failures():
    assert "works" in report.test_microphone(lambda: 0.5)

    def boom():
        raise RuntimeError("x")

    assert "could not use the microphone" in report.test_microphone(boom)


def test_smart_lines_show_only_when_smart_is_chosen():
    smart_cfg = dataclasses.replace(Config(), refine=dataclasses.replace(Config().refine, backend="smart"))
    checks = [doctor.Check("smart_model", False, "x"), doctor.Check("smart_runtime", True, "llama ok")]
    assert report.format_report(checks, Config()) == []
    lines = report.format_report(checks, smart_cfg)
    assert [l.label for l in lines] == ["Smart clean-up model", "Smart clean-up engine"]
    assert "Choose Smart" in lines[0].text
