"""scripts/live_parity.py with a fake model and a fake voice detector: the clips, both paths, the
pass rule and the report. No model, no `say`, no audio device."""
import json
import sys
import wave
from pathlib import Path

import numpy as np
from live_fakes import SR, PieceTranscriber, dictation, install_vad

from sayso.live import LiveDecoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import live_parity as lp


def _write_wav(path, audio):
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def _fast(t):
    return LiveDecoder(t, plan_every_s=0.002, low_priority=lambda: None)


def test_identical_text_on_every_clip_is_a_pass(monkeypatch, tmp_path, capsys):
    install_vad(monkeypatch)
    for seed in (1, 2):
        _write_wav(tmp_path / f"clip{seed}.wav", dictation(seed, 30))
    out = tmp_path / "report.json"
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    code = lp.main([str(tmp_path), "--speed", "100", "--repeats", "1", "--out", str(out)],
                   transcriber=t, decoder_factory=_fast)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and report["summary"]["passed"] is True
    assert report["summary"]["identical"] == 2 and report["summary"]["errors"] == 0
    assert all(r["identical"] and r["baseline_stable"] for r in report["runs"])
    printed = capsys.readouterr().out
    assert "PASS" in printed
    # Lengths only: the report never carries the text itself.
    assert all("text" not in key for r in report["runs"] for key in r)


def test_a_different_text_is_a_fail(monkeypatch):
    install_vad(monkeypatch)

    class Liar:
        """Today's path says one thing; the decoder's finish says another."""

        def __init__(self, t):
            self.t = t

        def begin(self, source, language):
            take = _fast(self.t).begin(source, language)

            class Take:
                def finish(self, audio, sr, transcriber):
                    got, stats = take.finish(audio, sr, transcriber)
                    import dataclasses
                    return dataclasses.replace(got, text=got.text + " extra"), stats
            return Take()

        def close(self):
            pass

    t = PieceTranscriber(odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(3, 25), t, "hi", 1, speed=100,
                      decoder_factory=lambda tr: Liar(tr))
    report = lp.evaluate(lp.Report(runs=[run]))
    assert run.identical is False and report.passed is False
    assert "NO" in lp.format_table(report) and "FAIL" in lp.format_table(report)


def test_a_stall_over_the_limit_is_a_fail():
    ok = lp.Run(clip="a", repeat=1, seconds=30, today_s=8, live_s=3, identical=True,
                max_stall_ms=12)
    slow = lp.Run(clip="b", repeat=1, seconds=30, today_s=8, live_s=3, identical=True,
                  max_stall_ms=240)
    assert lp.evaluate(lp.Report(runs=[ok])).passed is True
    report = lp.evaluate(lp.Report(runs=[ok, slow]))
    assert report.passed is False and any("GIL" in n for n in report.notes)
    assert report.summary()["worst_stall_ms"] == 240


def test_an_error_on_any_clip_is_a_fail_and_named(monkeypatch):
    class Broken(PieceTranscriber):
        def transcribe(self, *a, **kw):
            raise RuntimeError("no model")

    run = lp.run_clip("c", dictation(4, 25), Broken(), "hi", 1, speed=100)
    assert run.error == "RuntimeError: no model"
    assert lp.evaluate(lp.Report(runs=[run])).passed is False


def test_a_backend_that_cannot_decode_pieces_is_reported():
    t = PieceTranscriber(odd=False)
    t.live_ready = lambda language: False
    run = lp.run_clip("c", dictation(5, 25), t, "hi", 1, speed=100)
    assert "would not start" in run.error


def test_make_clips_uses_say_with_16k_pcm_and_pauses(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(lp, "_voices", lambda: {"Lekha", "Samantha"})
    written = lp.make_clips(tmp_path, run=lambda cmd, check: calls.append(cmd))
    assert [p.name for p in written] == ["hi-once.wav", "hi-twice.wav", "en-once.wav", "mixed.wav"]
    for cmd in calls:
        assert cmd[:2] == ["say", "-o"] and "--data-format=LEI16@16000" in cmd
        assert "[[slnc " in cmd[-1]


def test_make_clips_without_a_hindi_voice_writes_english_only(monkeypatch, tmp_path):
    monkeypatch.setattr(lp, "_voices", lambda: {"Samantha"})
    written = lp.make_clips(tmp_path, run=lambda cmd, check: None)
    assert [p.name for p in written] == ["en-once.wav"]
