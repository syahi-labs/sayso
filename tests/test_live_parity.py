"""scripts/live_parity.py with a fake model and a fake voice detector: the clips, both paths, the
pass rule under both decodings and the report. No model, no `say`, no audio device."""
import dataclasses
import json
import random
import re
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from live_fakes import SR, PieceTranscriber, dictation, english_first, install_vad

from sayso.live import LiveDecoder
from sayso.stt.chunking import Chunk, get_chunks, settled_chunks
from sayso.stt.whisper_local import DecodeAborted, Piece
from sayso.stt.whispercpp import Seg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import live_parity as lp


def _write_wav(path, audio):
    lp.write_clip(path, audio)


def _fast(t):
    # Looks at the recording from its start, so a fast playback still leaves time for pieces.
    return LiveDecoder(t, plan_every_s=0.002, start_after_s=0.0, low_priority=lambda: None)


def _idle(t):
    # Never starts a background decode: in a run with it, the only decode stopped part way is
    # the check after an abort.
    return LiveDecoder(t, start_after_s=1e9, low_priority=lambda: None)


# At 30 times real time, 0.2 s of playback is 6 s of the clip: a piece that settles earlier is
# decoded long before key-up, even on a busy test machine.
FAST_MARGIN = 0.2
# The stall rule has its own tests; a busy test machine must not fail the others on it.
BUSY_MACHINE_MS = 2000.0


# What `_run` hands to each run with the setting on rather than to the run.
ON_ONLY = ({f.name for f in dataclasses.fields(lp.OnRun)}
           - {f.name for f in dataclasses.fields(lp.Run)})


def _run(on_runs=1, **kw):
    """A run that passes on its own, under either decoding: Hindi, split, could reuse and did,
    one of its reusable chunks one that key-up decodes in English (`reusable_en`), on real
    speech, the same text as both of today's runs. It has `on_runs` runs with the setting on,
    all alike; a keyword only they have (`reused`, `missed`, `max_stall_ms`...) goes to each of
    them. Unless given, their `missed` is the reusable chunks they did not reuse, with no
    reason, and their `missed_en` is empty."""
    on = {"live_s": 3.0, "same_as": [1, 2], "chunks": 3, "reused": 2, "decoded": 1,
          "background": 2, "redecoded": 2, "max_stall_ms": 30.0}
    on.update({k: kw.pop(k) for k in list(kw) if k in ON_ONLY})
    fields = {"clip": "a", "language": "hi", "repeat": 1, "seconds": 40.0, "real": True,
              "today_s": 8.0, "live_s": 3.0, "today_runs": 2, "identical": True, "hindi": True,
              "reusable": 2, "abort_cut": True, "baseline_stall_ms": 20.0, "decodes": 5}
    fields.update(kw)
    fields.setdefault("reusable_en", min(1, fields["reusable"]))
    left = fields["reusable"] - on["reused"]
    on.setdefault("missed", {lp.NO_REASON: left} if left > 0 else {})
    fields.setdefault("on", [lp.OnRun(**{**on, "same_as": list(on["same_as"]),
                                         "missed": dict(on["missed"])})
                             for _ in range(on_runs)])
    n = fields["today_runs"] + len(fields["on"])
    fields.setdefault("diffs", [[0.0] * n for _ in range(n)])
    run = lp.Run(**fields)
    lp.fill_differences(run)      # the spreads and the gap, from `diffs`, as `run_clip` does
    return run


def _speech(*seconds, seed=11):
    """Speech and pauses taking turns, from speech, in seconds: noise loud enough for the fake
    voice detector, then near silence."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0, 0.2 if i % 2 == 0 else 0.001, int(s * SR))
                           for i, s in enumerate(seconds)]).astype(np.float32)


def _evaluate(*runs, max_stall_ms=lp.DEFAULT_MAX_STALL_MS, decoding=lp.DEFAULT_DECODING, **kw):
    return lp.evaluate(lp.Report(runs=list(runs), max_stall_ms=max_stall_ms, decoding=decoding,
                                 **kw))


EXACT = lp.DETERMINISTIC


# ---- the whole script ---------------------------------------------------------------------------

def _clip_folders(tmp_path):
    """A made-up Hindi dictation, and a real clip that starts in English, in the --real folder
    as the docs' recipe has it: a set the English rule can pass."""
    made, real = tmp_path / "made", tmp_path / "real"
    made.mkdir()
    real.mkdir()
    _write_wav(made / "made1.wav", dictation(1, 30))
    _write_wav(real / "real1.wav", english_first(2))
    return made, real


def _main(made, real, out, *extra, transcriber, decoder_factory=_fast):
    # Two runs with the setting on, the least `main` takes, to keep the suite quick; the
    # headless run below uses the default three.
    return lp.main([str(made), "--real", str(real), "--speed", "30", "--repeats", "1",
                    "--on-runs", "2", "--max-stall-ms", str(BUSY_MACHINE_MS),
                    "--reuse-margin-s", str(FAST_MARGIN), "--out", str(out), *extra],
                   transcriber=transcriber, decoder_factory=decoder_factory)


@pytest.mark.parametrize("decoding", lp.DECODINGS)
def test_a_pass_has_reuse_where_it_could_real_speech_and_an_auto_run(monkeypatch, tmp_path,
                                                                     capsys, decoding):
    install_vad(monkeypatch)
    made, real = _clip_folders(tmp_path)
    out = tmp_path / "report.json"
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    code = _main(made, real, out, "--decoding", decoding, transcriber=t)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and report["summary"]["passed"] is True, report["failures"]
    runs = report["runs"]
    assert {(r["clip"], r["language"], r["real"]) for r in runs} == {
        ("made1", "hi", False), ("made1", "auto", False), ("real1", "hi", True),
        ("real1", "auto", True)}
    exact = decoding == EXACT
    for r in runs:
        assert r["identical"] and r["today_runs"] == 3 and len(r["on"]) == 2
        assert r["baseline_stable"] and r["hindi"] == (r["clip"] == "made1")
        assert r["reusable"] >= 1 and r["reusable_en"] == (r["clip"] == "real1")
        assert r["diffs"] == [[0.0] * 5] * 5     # today's three and the two with the setting on
        assert r["spread_pct"] == r["on_spread_pct"] == r["on_vs_today_pct"] == 0.0
        assert r["excess_pct"] == r["gap_pct"] == 0.0 and r["retries"] is None
        assert r["decodes"] > 0 and r["sampled"] is None     # fake segments carry no temperature
        for o in r["on"]:
            assert o["same_as"] == [1, 2, 3] and o["chunks"] >= 2 and not o["failed"]
            assert o["reused"] >= 1 and o["redecoded"] == o["reused"] and o["missed"] == {}
            assert o["redecode_mismatches"] == 0 and o["live_s"] > 0
        if exact:
            assert r["abort_cut"] is True and r["abort_mismatches"] == 0
        else:
            assert r["abort_cut"] is None and r["abort_mismatches"] == 0
    summary = report["summary"]
    assert summary["decoding"] == decoding and summary["setting_on_runs"] == 8
    assert summary["check"] == ("exact" if exact else "chance")
    assert summary["reusable_runs"] == 4 and summary["identical"] == 8
    assert summary["reused_chunk_share"] == 1.0 and summary["short_where_reusable"] == {}
    assert summary["reused_chunks"] == summary["reusable_chunks"] > 0
    assert summary["real_reusable_runs"] == summary["auto_reusable_runs"] == 2
    assert summary["abort_checks"] == summary["abort_checks_cut"] == (4 if exact else 0)
    assert summary["abort_mismatches"] == 0 and summary["reuse_margin_s"] == FAST_MARGIN
    assert summary["failed"] == 0 and summary["spread_pct"] == summary["on_vs_today_pct"] == 0.0
    assert summary["unused_waits"] == 0
    assert summary["reused_en_chunks"] == summary["reusable_en_chunks"] == 4   # real1 x 2 x 2
    assert summary["excess_pct"] == summary["gap_pct"] == 0.0
    # Every shuffle as large: no difference at all.
    assert summary["excess_p"] == summary["gap_p"] == (None if exact else 1.0)
    assert report["settings"] == {"decoding": decoding, "today_runs": 3, "on_runs": 2,
                                  "chunk_on_cpu": False, "speed": 30.0}
    printed = capsys.readouterr().out
    assert "PASS" in printed and "plan ms max/total" in printed and "base stall ms" in printed
    assert "reusable" in printed and "after abort" in printed and "on spread %" in printed
    assert "retries are not measured for this backend" in printed
    assert "| made1 #1 | hi | no | 30.0 | 1/2 |" in printed
    assert "| made1 #1 | hi | no | 30.0 | 2/2 |" in printed
    if exact:
        assert "decoding deterministic, exact: identical 8/8" in printed
        assert "same after an abort 4/4" in printed
    else:
        assert ("decoding default, against chance: excess 0.0 points, as large in 100.00%, "
                "and gap 0.0 points, as large in 100.00%, of 9999 shuffles") in printed
        assert "runs only with --decoding deterministic" in printed
    # Lengths only: the report never carries the text itself.
    assert all("text" not in key for r in runs for key in r)
    assert all("text" not in key for r in runs for o in r["on"] for key in o)


class Liar:
    """Today's path says one thing; the decoder's finish says another."""

    def __init__(self, t):
        self.inner = _fast(t)

    def begin(self, source, language):
        take = self.inner.begin(source, language)

        class Take:
            cache = take.cache

            def finish(self, audio, sr, transcriber, language):
                got, stats = take.finish(audio, sr, transcriber, language)
                return dataclasses.replace(got, text=got.text + " extra words here"), stats
        return Take()

    def close(self):
        self.inner.close()


class LiarFromTheSecond(Liar):
    """Says what today's path says at the first key-up, and lies from the second on."""

    def __init__(self, t):
        super().__init__(t)
        self.takes = 0

    def begin(self, source, language):
        self.takes += 1
        return (self.inner if self.takes == 1 else super()).begin(source, language)


@pytest.mark.parametrize("decoding", lp.DECODINGS)
def test_a_different_text_is_a_fail(monkeypatch, decoding):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    # Two runs that lie: with one, chance could still deal the texts out that way one time in
    # ten, and the check under the default decoding would rightly not call it.
    runs = [lp.run_clip("c", dictation(3, 25), t, language, 1, speed=100, on_runs=2,
                        decoding=decoding, decoder_factory=Liar) for language in lp.LANGUAGES]
    for run in runs:
        assert not run.error and run.identical is False
        assert [o.same_as for o in run.on] == [[], []]
        assert run.spread_pct == run.on_spread_pct == 0.0 and run.on_vs_today_pct > 1.0
        assert run.excess_pct == run.gap_pct == run.on_vs_today_pct
    report = _evaluate(*runs, decoding=decoding)
    assert report.passed is False
    table = lp.format_table(report)
    if decoding == EXACT:
        assert any("different from today's" in f for f in report.failures)
        assert "| NO |" in table
    else:
        assert sum("by more than chance explains" in f for f in report.failures) == 2
        assert "| none |" in table
        s = report.summary()
        assert max(s["excess_p"], s["gap_p"]) < lp.SIGNIFICANCE / 2
    assert "FAIL" in table


def test_a_different_text_at_a_later_key_up_is_a_fail(monkeypatch):
    """Review round 4, nit 4, and validation round 4, finding 4: every playback with the setting
    on is judged, not the first alone."""
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(3, 25), t, "hi", 1, speed=100, on_runs=2, decoding=EXACT,
                      decoder_factory=LiarFromTheSecond)
    assert not run.error and [o.same_as for o in run.on] == [[1, 2, 3], []]
    assert run.identical is False
    report = _evaluate(run, _run(language="auto"), decoding=EXACT,
                       max_stall_ms=BUSY_MACHINE_MS)
    assert any("different from today's under deterministic decoding: c hi #1" in f
               for f in report.failures), report.failures


@pytest.mark.parametrize("fault,decoding,why", [
    ({"failed": True}, lp.DEFAULT_DECODING, "had a background decode that raised: "),
    ({"redecode_mismatches": 1}, EXACT, "came out different when decoded again: "),
])
def test_a_fault_on_the_last_playback_only_is_a_fail(fault, decoding, why):
    """Review round 4, nit 4, and validation round 4, finding 4: a background decode that raised,
    or a piece that decoded differently again, on the third playback only, fails its run."""
    good = {"same_as": [1, 2], "reused": 2, "redecoded": 2, "max_stall_ms": 30.0}
    bad = _run(clip="late", on=[lp.OnRun(**good), lp.OnRun(**good), lp.OnRun(**good, **fault)])
    report = _evaluate(bad, _run(language="auto"), decoding=decoding)
    assert report.passed is False
    assert any(why in f and f.endswith("late hi #1") for f in report.failures), report.failures


def test_an_error_on_any_clip_is_a_fail_and_named():
    class Broken(PieceTranscriber):
        def transcribe(self, *a, **kw):
            raise RuntimeError("no model")

    run = lp.run_clip("c", dictation(4, 25), Broken(), "hi", 1, speed=100)
    assert run.error == "RuntimeError: no model"
    report = _evaluate(run, _run(), _run(language="auto"))
    assert report.passed is False and any("ended in an error: c hi #1" in f
                                          for f in report.failures)
    assert "error: RuntimeError: no model" in lp.format_table(report)


def test_a_backend_that_cannot_decode_pieces_is_reported():
    t = PieceTranscriber(odd=False)
    t.live_ready = lambda language: False
    run = lp.run_clip("c", dictation(5, 25), t, "hi", 1, speed=100)
    assert "would not start" in run.error


def test_the_decoder_is_closed_even_when_finish_raises(monkeypatch):
    install_vad(monkeypatch)
    closed = []

    class Breaks:
        def __init__(self, t):
            self.inner = _fast(t)

        def begin(self, source, language):
            take = self.inner.begin(source, language)

            class Take:
                cache = take.cache

                def finish(self, *a):
                    raise RuntimeError("finish broke")
            return Take()

        def close(self):
            closed.append(True)
            self.inner.close()

    t = PieceTranscriber(odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(6, 25), t, "hi", 1, speed=100, decoder_factory=Breaks)
    assert run.error == "RuntimeError: finish broke" and closed == [True]


# ---- the pass rule --------------------------------------------------------------------------------

@pytest.mark.parametrize("decoding", lp.DECODINGS)
def test_the_runs_the_rule_needs_pass_together(decoding):
    report = _evaluate(_run(), _run(language="auto", real=False), decoding=decoding)
    assert report.passed is True and report.failures == []


def test_too_few_reused_chunks_is_a_fail():
    """Validation round 3, finding 2: reuse is counted in chunks, each reusable chunk once for
    every run with the setting on, so a build that reuses one piece a run does not pass."""
    report = _evaluate(_run(), _run(language="auto", reused=1, redecoded=1),
                       _run(clip="b", reusable=4, reused=0, redecoded=0, fallback="guard",
                            missed={"other_language": 3, "not_decoded": 1}))
    assert report.passed is False
    assert report.failures == [(
        "3 of the 8 chunks that could have been reused were used, under the 0.5 share required "
        "(--min-chunk-share); runs that used fewer than they could: a auto #1 on 1: 1 of 2 (1 "
        "no_reason), b hi #1 on 1: 0 of 4 (1 not_decoded, 3 other_language)")]
    s = report.summary()
    assert (s["reused_chunks"], s["reusable_chunks"], s["reused_chunk_share"]) == (3, 8, 0.375)
    # Counted by chunk and by reason, whatever the take's first reason (`fallback`) was.
    assert s["short_where_reusable"] == {"no_reason": 1, "not_decoded": 1, "other_language": 3}
    # A piece reused for a chunk outside the reusable ones makes up for none of them.
    outside = _evaluate(_run(), _run(language="auto", reused=2, missed={"not_decoded": 1}))
    assert outside.summary()["reused_chunks"] == 3
    # More reused than could be counts only as many as could: no run makes up for another.
    over = _evaluate(_run(reused=5, redecoded=5), _run(language="auto", reused=0, redecoded=0),
                     _run(clip="b", language="auto"), min_chunk_share=0.75)
    assert over.passed is False and over.summary()["reused_chunks"] == 4


def test_a_set_where_nothing_could_be_reused_is_a_fail():
    """A clip whose chunks settle only near key-up decodes nothing early that key-up can use: it
    shows nothing about reuse, and a set of only those passes nothing."""
    report = _evaluate(_run(hindi=False, reusable=0, reused=0, redecoded=0,
                            fallback="other_language"),
                       _run(language="auto", hindi=False, reusable=0, reused=0, redecoded=0))
    assert report.passed is False
    assert report.failures == [(
        "no run had a chunk that settled 5 s of playback before key-up: the set shows nothing "
        "about reuse (use longer clips with longer pauses)")]


def test_a_run_with_nothing_reusable_needs_no_reuse_and_does_not_count():
    """Review round 2, S2: a run is held to reuse only when a chunk of it could have been reused
    (`reusable`), not for being Hindi and split."""
    nothing = {"chunks": 2, "reusable": 0, "reused": 0, "redecoded": 0}
    report = _evaluate(_run(), _run(language="auto"), _run(clip="late", **nothing))
    assert report.passed is True and report.summary()["reusable_runs"] == 2
    assert not _evaluate(_run(**nothing), _run(language="auto", **nothing)).passed


def test_real_speech_is_required():
    report = _evaluate(_run(real=False), _run(language="auto", real=False))
    assert report.passed is False
    assert report.failures == ["no run was on real speech: give a folder of real clips with --real"]
    # Real clips given, none of whose runs used a piece: not told to give them again.
    unused = _evaluate(_run(real=False), _run(language="auto", real=False),
                       _run(clip="r", reused=0, redecoded=0))
    assert unused.failures == ["no run on real speech used a background piece"]


def test_an_auto_run_is_required():
    report = _evaluate(_run(), _run(repeat=2))
    assert report.passed is False and any("stt.language = auto" in f for f in report.failures)


def test_a_model_that_gives_two_texts_for_one_clip_fails_only_deterministic_decoding():
    """Under sampled decoding today's runs differ from each other by design: shown, not
    judged."""
    unstable = _run(language="auto", baseline_stable=False, same_as=[1])
    report = _evaluate(_run(), unstable, decoding=EXACT)
    assert report.passed is False and any("two transcripts" in f for f in report.failures)
    assert _evaluate(_run(), unstable).passed is True


def test_a_piece_that_decodes_differently_again_fails_only_deterministic_decoding():
    report = _evaluate(_run(), _run(language="auto", redecode_mismatches=1), decoding=EXACT)
    assert report.passed is False and any("decoded again" in f for f in report.failures)
    assert "1/2 same" in lp.format_table(report)
    shown = _evaluate(_run(), _run(language="auto", redecode_mismatches=1))
    assert shown.passed is True and "1/2 same" in lp.format_table(shown)


def test_another_piece_after_a_stopped_decode_is_a_fail():
    report = _evaluate(_run(), _run(language="auto", abort_mismatches=1), decoding=EXACT)
    assert report.passed is False
    assert any("stopped part way" in f and "a auto #1" in f for f in report.failures)
    table = lp.format_table(report)
    assert "| DIFFERENT |" in table and "same after an abort 1/2" in table
    assert report.summary()["abort_mismatches"] == 1


def test_the_stall_is_judged_against_the_baseline_playback():
    # A noisy machine: as late with the decoder as twice its own noise allows.
    assert _evaluate(_run(baseline_stall_ms=90, max_stall_ms=150),
                     _run(language="auto")).passed is True
    # A quiet machine held up by the decoder.
    report = _evaluate(_run(baseline_stall_ms=20, max_stall_ms=150), _run(language="auto"))
    assert report.passed is False and any("GIL" in f for f in report.failures)
    # Under the floor whatever the baseline.
    assert _evaluate(_run(baseline_stall_ms=5, max_stall_ms=95),
                     _run(language="auto")).passed is True
    # Late past the floor again and again: a decoder that holds the GIL piece after piece, even
    # when one noisy moment in the baseline let the worst through.
    report = _evaluate(_run(baseline_stall_ms=130, baseline_late=1, max_stall_ms=200, late=4),
                       _run(language="auto"))
    assert report.passed is False and report.summary()["worst_stall_ms"] == 200
    # Review round 3, N1: late on one more tick than the baseline passes, on two more fails.
    for late, passed in ((2, True), (3, False)):
        assert _evaluate(_run(baseline_stall_ms=130, baseline_late=1, max_stall_ms=200,
                              late=late), _run(language="auto")).passed is passed
    # Any one of the runs with the setting on is enough to fail.
    held = _run(on=[lp.OnRun(same_as=[1, 2], reused=2, max_stall_ms=30.0),
                    lp.OnRun(same_as=[1, 2], reused=2, max_stall_ms=150.0)])
    assert _evaluate(held, _run(language="auto")).passed is False


# ---- what each run measures -----------------------------------------------------------------------

class GilHolder(PieceTranscriber):
    """A background decode that makes one long C call holding the GIL, as a binding that does not
    release it around its work would: `sorted` of a long shuffled list."""

    def __init__(self, items, **kw):
        super().__init__(**kw)
        self.items = items

    def _decode(self, audio16, *, language, prompt, vad_filter, chunk=False, abort=None):
        if abort is not None:
            sorted(self.items)
        return super()._decode(audio16, language=language, prompt=prompt,
                               vad_filter=vad_filter, chunk=chunk, abort=abort)


def _gil_hold(ms):
    """A shuffled list `sorted` takes at least `ms` to sort on this machine, and how long. In
    processor time, so a machine that stops for a moment does not make a short list look long."""
    n = 1_000_000
    while True:
        items = list(range(n))
        random.Random(7).shuffle(items)
        t0 = time.thread_time()
        sorted(items)
        took = (time.thread_time() - t0) * 1000
        if took >= ms or n >= 8_000_000:
            return items, took
        n = int(n * max(1.5, 1.2 * ms / max(took, 1.0)))


def test_the_ticker_catches_a_background_decode_that_holds_the_gil(monkeypatch):
    install_vad(monkeypatch)
    items, took = _gil_hold(700)     # more than twice a stop of 0.15 s in the playback without it
    t = GilHolder(items, odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(5, 30), t, "hi", 1, real=True, speed=20, on_runs=1,
                      decoder_factory=_fast)
    (on,) = run.on
    assert not run.error and on.background >= 1
    assert on.max_stall_ms >= 0.5 * took              # the hold, seen from the ticker
    assert on.max_stall_ms > max(lp.DEFAULT_MAX_STALL_MS, 2 * run.baseline_stall_ms)
    report = _evaluate(run, _run(language="auto"))
    assert report.passed is False and any("GIL" in f for f in report.failures)


def test_every_reused_piece_is_decoded_again_and_compared():
    piece = Piece(segs=(), text="कृपया भेज दीजिए", language="hi")
    chunk = Chunk(0, SR)
    audio = np.zeros(2 * SR, dtype=np.float32)

    class Same:
        def decode_piece(self, audio16, language, prompt):
            assert len(audio16) == SR and language == "hi" and prompt == "p"
            return Piece(segs=(), text="कृपया भेज दीजिए", language="hi")

    class Drifts:
        def decode_piece(self, audio16, language, prompt):
            return Piece(segs=(), text="कृपया भेज दीजिए", language="hi", edge_dropped=1)

    assert lp.redecode(Same(), audio, [(chunk, "hi", piece)], "p") == (1, 0)
    assert lp.redecode(Drifts(), audio, [(chunk, "hi", piece)] * 2, "p") == (2, 2)
    assert lp.redecode(Same(), audio, [], "p") == (0, 0)


def test_the_repeat_retry_is_counted_and_the_decode_left_as_it_was():
    class Backend:
        def _run(self, engine, audio, params, abort=None):
            return ("ran", params["temperature"], abort)

    b = Backend()
    counter = lp.RetryCount(b)
    with counter:
        assert b._run("e", "a", {"temperature": 0.0}) == ("ran", 0.0, None)
        assert b._run("e", "a", {"temperature": 0.4}, "stop") == ("ran", 0.4, "stop")
    assert counter.count == 1 and "_run" not in vars(b)
    with lp.RetryCount(PieceTranscriber()) as none:
        pass
    assert none.count is None


def test_a_run_records_the_numbers_of_both_playbacks_and_the_background(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(9, 30), t, "auto", 1, speed=30, reuse_margin_s=FAST_MARGIN,
                      on_runs=2, decoding=EXACT, decoder_factory=_fast)
    assert not run.error and run.language == "auto" and run.hindi and len(run.on) == 2
    assert run.baseline_stall_ms > 0 and run.identical and run.live_s > 0
    assert run.reusable >= 1 and run.abort_cut is True and run.abort_mismatches == 0
    assert run.today_runs == lp.TODAY_RUNS and run.today_chars > 0
    for on in run.on:     # each its own playback and key-up
        assert on.chunks >= 2 and on.max_stall_ms > 0 and on.live_s > 0
        assert on.background >= on.reused >= 1 and on.redecoded == on.reused
        assert on.plan_ms_total >= on.plan_ms_max >= 0
        assert on.same_as == [1, 2, 3] and not on.failed and on.live_chars == run.today_chars
    # Every decode of the run: today's three, the background's, key-up's, the re-decodes and the
    # three of the check after an abort but the one it stopped.
    chunks = run.on[0].chunks
    assert run.decodes >= 3 * chunks + sum(o.background + o.redecoded for o in run.on) + 2
    assert run.sampled is None


def test_the_check_after_an_abort_runs_only_under_deterministic_decoding(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(5, 30), t, "hi", 1, speed=100, max_stall_ms=BUSY_MACHINE_MS,
                      on_runs=1, decoder_factory=_idle)
    assert not run.error and run.abort_cut is None and t.aborted == 0
    report = _evaluate(run, _run(), _run(language="auto"), max_stall_ms=BUSY_MACHINE_MS)
    assert report.passed is True and report.summary()["abort_checks"] == 2   # the made-up two
    assert any("runs only with --decoding deterministic" in n for n in report.notes)
    assert "| - | - |" in lp.format_table(report)


# ---- what a run could reuse (review round 2, S2) ---------------------------------------------------

@pytest.mark.parametrize("shape", [
    (21.0, 1.0, 9.0),                 # one pause, under the merge gap, then speech to the end
    (12.0, 0.4, 10.0, 0.9, 9.0),      # --join-clips pauses: 0.4 s does not even split a span
])
def test_a_run_that_could_not_reuse_is_not_held_to_it(monkeypatch, shape):
    """Two chunks, but the first settles only once the second span closes at key-up, or a pause
    after it is past the 1.5 s merge gap: a correct build cannot decode either early."""
    install_vad(monkeypatch)
    audio = _speech(*shape)
    assert len(get_chunks(audio, SR)) == 2 and settled_chunks(audio, SR) == []
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    run = lp.run_clip("late", audio, t, "hi", 1, speed=30, reuse_margin_s=FAST_MARGIN,
                      max_stall_ms=BUSY_MACHINE_MS, on_runs=1, decoder_factory=_fast)
    (on,) = run.on
    assert not run.error and run.identical and run.hindi and on.chunks == 2
    assert run.reusable == 0 and on.reused == 0
    report = _evaluate(run, _run(), _run(language="auto"), max_stall_ms=BUSY_MACHINE_MS)
    assert report.passed is True, report.failures
    assert report.summary()["reusable_chunks"] == 4      # the two made-up runs' only


def test_reusable_counts_hindi_and_english_chunks_settled_before_the_margin(monkeypatch):
    """Issue 39: the background decodes a piece in the language key-up detects in it, English too,
    so a chunk key-up decodes in English is reusable as a Hindi one is."""
    install_vad(monkeypatch)
    audio = _speech(8.0, 2.0, 7.0, 2.5, 6.0, 3.0, 9.0)   # pauses past the merge gap
    final = get_chunks(audio, SR)
    assert len(final) == 4

    def found(t, margin_s=0.0, start_after_s=0.0, language="hi"):
        return lp.reusable_chunks(t, audio, language, final, margin_s=margin_s,
                                  start_after_s=start_after_s)

    hindi = PieceTranscriber(odd=False, hindi_share=1.0)
    # The chunks themselves, from key-up's split, with the language key-up decodes each in: the
    # last one runs to key-up.
    assert found(hindi) == [(c, "hi") for c in final[:3]]
    assert len(found(hindi, margin_s=11.0)) == 2          # the third settled under 11 s before it
    assert found(hindi, margin_s=11.0, start_after_s=30.0) == []   # nothing had started yet
    assert found(hindi, margin_s=len(audio) / SR) == []
    # Key-up detects English in every chunk: the background decodes them in English too.
    assert found(PieceTranscriber(odd=False, hindi_share=0.0), language="auto") == [
        (c, "en") for c in final[:3]]
    # One language for every chunk: no detection needed, every settled chunk counts...
    configured = PieceTranscriber(chunk_language="configured", odd=False, hindi_share=0.0)
    assert found(configured) == [(c, "hi") for c in final[:3]] and configured.detections == 0
    # ...but not with stt.language = auto: each chunk is then left to the model's own pick at
    # key-up, and the background decodes nothing.
    assert found(configured, language="auto") == []


def test_an_english_chunk_is_reusable_and_reused(monkeypatch):
    """End to end on the fake model: key-up decodes every chunk in English, the background
    decodes them in English, and each one that could be reused is."""
    install_vad(monkeypatch)
    audio = _speech(8.0, 2.0, 7.0, 2.5, 6.0, 3.0, 9.0)
    t = PieceTranscriber(odd=False, hindi_share=0.0)
    run = lp.run_clip("en", audio, t, "hi", 1, speed=30, reuse_margin_s=FAST_MARGIN,
                      max_stall_ms=BUSY_MACHINE_MS, on_runs=1, decoder_factory=_fast)
    (on,) = run.on
    assert not run.error and run.identical and not run.hindi
    assert run.reusable == run.reusable_en == 3 and on.missed == on.missed_en == {}
    assert on.reused == 3 and not on.wait_unused and on.wait_reason == ""


def test_a_build_that_decodes_every_piece_as_hindi_fails_on_english_chunks(monkeypatch):
    """The fault this rule is for: the background decoding every piece as Hindi, as it did
    before, so key-up sets each English one aside and decodes it again."""
    install_vad(monkeypatch)

    class HindiGuess(PieceTranscriber):
        def _live_detect(self, piece, abort=None):
            return "hi"

    audio = _speech(8.0, 2.0, 7.0, 2.5, 6.0, 3.0, 9.0)
    t = HindiGuess(odd=False, hindi_share=0.0)
    run = lp.run_clip("en", audio, t, "hi", 1, speed=30, reuse_margin_s=FAST_MARGIN,
                      max_stall_ms=BUSY_MACHINE_MS, on_runs=1, decoder_factory=_fast)
    (on,) = run.on
    assert not run.error and run.identical
    assert run.reusable_en == 3 and on.reused == 0
    assert on.missed == on.missed_en == {"other_language": 3}
    hindi = {"reusable_en": 0}    # the made-up runs: Hindi only
    report = _evaluate(run, _run(**hindi), _run(language="auto", **hindi),
                       _run(clip="b", **hindi), max_stall_ms=BUSY_MACHINE_MS)
    assert report.passed is False
    assert report.failures == [(
        "0 of the 3 English chunks that could have been reused were reused, under the 0.5 "
        "share required (--min-chunk-share) or none at all; runs that reused fewer than they "
        "could: en hi #1 on 1: 0 of 3 (3 other_language)")]


# ---- the decode after a stopped one (review round 2, S3) ------------------------------------------

class AbortLeavesAMark(PieceTranscriber):
    """A backend that a decode stopped part way leaves changed: the next decode comes out
    different, as if it carried something over from the stopped one."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.marked = False

    def _decode(self, audio16, *, language, prompt, vad_filter, chunk=False, abort=None):
        if self.marked:
            self.marked = False
            audio16 = audio16[1:]
        try:
            return super()._decode(audio16, language=language, prompt=prompt,
                                   vad_filter=vad_filter, chunk=chunk, abort=abort)
        except DecodeAborted:
            self.marked = True
            raise


@pytest.mark.parametrize("backend,different", [(PieceTranscriber, 0), (AbortLeavesAMark, 1)])
def test_a_decode_right_after_a_stopped_one_is_compared(monkeypatch, backend, different):
    install_vad(monkeypatch)
    t = backend(odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(5, 30), t, "hi", 1, speed=100, max_stall_ms=BUSY_MACHINE_MS,
                      on_runs=1, decoding=EXACT, decoder_factory=_idle)
    assert not run.error and run.identical and run.on[0].background == 0
    assert run.abort_cut is True and run.abort_mismatches == different
    assert t.aborted == 1
    report = _evaluate(run, _run(), _run(language="auto"), max_stall_ms=BUSY_MACHINE_MS,
                       decoding=EXACT)
    assert report.passed is (different == 0), report.failures
    assert any("stopped part way" in f for f in report.failures) is bool(different)


def test_the_check_after_an_abort_stops_the_decode_part_way():
    asks = []

    class Backend:
        def decode_piece(self, audio16, language, prompt, abort=None):
            if abort is not None:
                while True:   # asks after every step, as whisper.cpp does
                    asks.append(True)
                    if abort():
                        raise DecodeAborted()
            return Piece(segs=(), text=f"{len(audio16)} {language} {prompt}", language=language)

    audio = np.zeros(3 * SR, dtype=np.float32)
    assert lp.abort_check(Backend(), audio, Chunk(SR, 3 * SR), "hi", "p") == (True, 0)
    assert len(asks) == lp.ABORT_ON_ASK


def test_a_backend_that_cannot_stop_part_way_is_noted(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0, abortable=False)
    run = lp.run_clip("c", dictation(5, 30), t, "hi", 1, speed=100, max_stall_ms=BUSY_MACHINE_MS,
                      on_runs=1, decoding=EXACT, decoder_factory=_idle)
    assert not run.error and run.abort_cut is False and run.abort_mismatches == 0
    report = _evaluate(run, _run(), _run(language="auto"), max_stall_ms=BUSY_MACHINE_MS,
                       decoding=EXACT)
    assert report.passed is True
    assert any("ran to the end on 1 run(s)" in n for n in report.notes)
    assert "same, not cut" in lp.format_table(report)


# ---- the default decoding: the gap against chance (validation rounds 2 and 3, finding 1) -------

@dataclass(frozen=True)
class SampledSeg(Seg):
    """A segment that says at what temperature it was decoded, as faster-whisper's do."""
    temperature: float = 0.0


class Sampler(PieceTranscriber):
    """A model whose default decoding samples: every third decode falls back to sampling (its
    segments say temperature 0.2), and its transcripts end in `endings` in turn, one per call
    to `transcribe`, so today's runs disagree and the run with the setting on is one more
    draw."""

    def __init__(self, endings=("आज", "कल", "परसों", "आज"), **kw):
        super().__init__(**kw)
        self.endings = endings
        self.calls = self.decoded = 0

    def _decode(self, audio16, **kw):
        segs, language = super()._decode(audio16, **kw)
        self.decoded += 1
        temperature = 0.2 if self.decoded % 3 == 0 else 0.0
        return [SampledSeg(s.text, s.start, s.end, s.avg_logprob, s.no_speech_prob, temperature)
                for s in segs], language

    def transcribe(self, *a, **kw):
        got = super().transcribe(*a, **kw)
        self.calls += 1
        ending = self.endings[(self.calls - 1) % len(self.endings)]
        return dataclasses.replace(got, text=f"{got.text} {ending}")


def _textbook_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def test_edit_distance_is_the_textbook_one():
    assert lp.edit_distance("kitten", "sitting") == 3
    assert lp.edit_distance("", "abc") == lp.edit_distance("abc", "") == 3
    assert lp.edit_distance("आज भेज दीजिए", "कल भेज दीजिए") == 2
    rng = random.Random(5)
    letters = "ab कलआज़ "
    for _ in range(300):
        a = "".join(rng.choice(letters) for _ in range(rng.randint(0, 90)))
        b = "".join(rng.choice(letters) for _ in range(rng.randint(0, 90)))
        assert lp.edit_distance(a, b) == _textbook_distance(a, b), (a, b)
    # Longer than a machine word, both ways round.
    a = "".join(rng.choice(letters) for _ in range(400))
    b = a[:150] + "मीरा" + a[170:390]
    assert lp.edit_distance(a, b) == lp.edit_distance(b, a) == _textbook_distance(a, b)


def test_the_difference_is_a_share_of_the_longer_text():
    assert lp.diff_pct("", "") == 0.0 and lp.diff_pct("abc", "") == 100.0
    assert lp.diff_pct("abcd", "abce") == 25.0 and lp.diff_pct("same", "same") == 0.0


def test_sampled_decodes_are_counted_where_the_backend_says():
    class Backend:
        def __init__(self, temperatures):
            self.temperatures = list(temperatures)

        def _decode(self, audio16, **kw):
            return [SampledSeg("a", 0.0, 1.0, temperature=t)
                    for t in self.temperatures.pop(0)], "hi"

    b = Backend([[0.0], [0.0, 0.4], [0.2], []])
    with lp.SampledCount(b) as counter:
        for _ in range(4):
            b._decode(None, language="hi")
    assert counter.decodes == 4 and counter.sampled == 2 and "_decode" not in vars(b)

    class Plain:      # whisper.cpp's segments: no temperature, so sampling is not shown
        def _decode(self, audio16, **kw):
            return [Seg("a", 0.0, 1.0)], "hi"

    plain = Plain()
    with lp.SampledCount(plain) as counter:
        plain._decode(None)
    assert counter.decodes == 1 and counter.sampled is None
    with lp.SampledCount(object()) as none:
        pass
    assert none.decodes == 0 and none.sampled is None


def _diffs(today, on, between):
    """A run's `diffs` with today's runs, then the runs with the setting on: every pair within
    today's `today` points apart, within the others `on`, and across the two sides `between`."""
    n = len(today) + len(on)
    t = len(today)
    d = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i][j] = (between if (i < t) != (j < t) else today[0] if i < t else on[0])
    return d


def test_the_gap_is_how_much_farther_apart_the_sides_are_than_within_them():
    # Today's two runs 4 points apart, the two with the setting on 2 apart, and the sides 6 and 8.
    d = [[0, 4, 6, 6], [4, 0, 8, 8], [6, 8, 0, 2], [6, 8, 2, 0]]
    assert lp.gap(d, {2, 3}) == 7.0 - 3.0
    assert lp.gap(d, {0, 1}) == 4.0               # the same two sides, named the other way
    table = lp.gaps(d, 2)
    assert len(table) == 6 and table[0] == 4.0 and sorted(table)[-2:] == [4.0, 4.0]
    # The excess weighs today's spread only, so named the other way it is another number.
    assert lp.excess(d, {2, 3}) == 7.0 - 4.0 and lp.excess(d, {0, 1}) == 7.0 - 2.0
    assert lp.gaps(d, 2, lp.excess)[0] == 3.0
    # Three of today's and one with the setting on: no spread of its own, today's alone.
    alone = [[0, 2, 2, 5], [2, 0, 2, 5], [2, 2, 0, 5], [5, 5, 5, 0]]
    assert lp.gaps(alone, 1)[0] == lp.gaps(alone, 1, lp.excess)[0] == 3.0
    rng = random.Random(2)
    texts = ["".join(rng.choice("कलआज ") for _ in range(30)) for _ in range(5)]
    d = lp.text_diffs(texts)
    assert all(d[i][j] == d[j][i] == lp.diff_pct(texts[i], texts[j])
               for i in range(5) for j in range(5) if i != j)
    assert all(d[i][i] == 0.0 for i in range(5))


def test_the_shuffle_test_counts_how_often_chance_gives_a_gap_as_large():
    moved = lp.gaps(_diffs([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 5.0), 3)   # every on text moved
    still = lp.gaps(_diffs([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0), 3)   # nothing differs
    # One moved run: the real way and its mirror are 2 of the 20 ways to deal six texts out.
    assert lp.shuffle_p([moved]) == pytest.approx(0.1, abs=0.01)
    assert lp.shuffle_p([moved, moved]) == pytest.approx(0.01, abs=0.003)
    assert lp.shuffle_p([still]) == lp.shuffle_p([still, still]) == 1.0
    # (1 + as large) / (1 + shuffles): eight moved runs are never all dealt out the real way (or
    # its mirror) in one shuffle, and still give 1 in 10,000, not 0.
    assert lp.shuffle_p([moved] * 8) == 1 / (1 + lp.SHUFFLES)
    # The excess of one run whose own side alone spread: the real way is the largest of the 20,
    # one time in 20, over the 2.5% each check fails under.
    spread = lp.gaps(_diffs([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 5.0), 3, lp.excess)
    assert spread[0] == 5.0 and sorted(spread)[-2] < 5.0
    assert lp.shuffle_p([spread]) == pytest.approx(0.05, abs=0.01)
    assert lp.shuffle_p([spread]) > lp.SIGNIFICANCE / 2
    # A run with no differences at all adds nothing either way.
    assert lp.shuffle_p([moved, moved, still]) == pytest.approx(0.01, abs=0.003)
    # The seed is fixed: the same tables always give the same answer.
    assert lp.shuffle_p([moved, still]) == lp.shuffle_p([moved, still])


def _drawn(gap, spread=4.0, **kw):
    """A run under the default decoding whose six transcripts are `spread` points apart within
    each side and `spread + gap` apart across."""
    return _run(on_runs=3, today_runs=3, same_as=[], identical=False, baseline_stable=False,
                diffs=_diffs([spread] * 3, [spread] * 3, spread + gap), **kw)


def test_default_decoding_fails_a_gap_over_the_margin_that_chance_does_not_explain():
    far = _evaluate(_drawn(1.5), _drawn(1.5, language="auto"), _drawn(1.5, clip="b"))
    assert far.passed is False and len(far.failures) == 2
    for name, what, failure in zip(
            ("excess", "gap"),
            ("are farther from today's than today's are from each other",
             "and today's are farther apart than the transcripts within each side"),
            far.failures):
        assert re.fullmatch(
            rf"the transcripts with the setting on {what}, by more than chance explains: a mean "
            rf"{name} of 1\.50 points, over the 1-point margin \(--spread-margin\), came up as "
            r"large in only 0\.\d\d% of 9999 shuffles of the transcripts between the two sides, "
            r"under 2\.5%", failure), far.failures
    s = far.summary()
    # Three runs moved all the way: chance deals the texts out so in (2 in 20) cubed.
    assert s["check"] == "chance" and s["excess_pct"] == s["gap_pct"] == 1.5
    assert s["excess_p"] == pytest.approx(0.001, abs=0.001)
    assert s["gap_p"] == pytest.approx(0.001, abs=0.001)
    assert s["spread_pct"] == s["on_spread_pct"] == 4.0 and s["on_vs_today_pct"] == 5.5
    assert "either fails over 1 points and under 2.5%" in lp.format_table(far)
    # Under the margin: shown, not a fail, however sure the shuffles are.
    near = _evaluate(_drawn(0.9), _drawn(0.9, language="auto"), _drawn(0.9, clip="b"))
    s = near.summary()
    assert near.passed is True and max(s["excess_p"], s["gap_p"]) < lp.SIGNIFICANCE / 2
    assert _evaluate(_drawn(1.5), _drawn(1.5, language="auto"), _drawn(1.5, clip="b"),
                     spread_margin=2.0).passed is True
    # The same runs fail the exact check: under deterministic decoding any difference is a bug.
    exact = _evaluate(_drawn(0.9), _drawn(0.9, language="auto"), decoding=EXACT)
    assert exact.passed is False and any("under deterministic decoding" in f
                                         for f in exact.failures)
    assert exact.summary()["excess_p"] is exact.summary()["gap_p"] is None


def test_the_margin_the_level_and_the_runs_are_the_documented_ones(monkeypatch):
    """Validation round 4, nit 5: a mean exactly at the margin passes, as does a p exactly at
    2.5%; the defaults are those docs/maintainers.md gives."""
    assert (lp.SPREAD_MARGIN, lp.SIGNIFICANCE, lp.SHUFFLES) == (1.0, 0.05, 9999)
    assert (lp.TODAY_RUNS, lp.ON_RUNS) == (3, 3)
    at = (_drawn(1.0), _drawn(1.0, language="auto"), _drawn(1.0, clip="b"))
    s = _evaluate(*at).summary()
    assert s["excess_pct"] == s["gap_pct"] == 1.0 and s["gap_p"] < lp.SIGNIFICANCE / 2
    assert _evaluate(*at).passed is True
    over = (_drawn(1.01), _drawn(1.01, language="auto"), _drawn(1.01, clip="b"))
    assert _evaluate(*over).passed is False
    monkeypatch.setattr(lp, "shuffle_p", lambda tables, **kw: lp.SIGNIFICANCE / 2)
    assert _evaluate(*over).passed is True
    monkeypatch.setattr(lp, "shuffle_p", lambda tables, **kw: lp.SIGNIFICANCE / 2 - 1e-6)
    assert _evaluate(*over).passed is False


def test_a_set_of_one_run_cannot_fail_but_one_run_can_tip_a_larger_set():
    """Validation round 4, finding 2, and review round 4, nit 3: with three runs a side, chance
    deals one run's transcripts out the real way one time in 20, so a set of one run passes
    however far it moved. In a larger set one run that moved far fails it when chance has the
    others lean the same way, and not when they lean the other way or not at all."""
    moved = _drawn(30.0, language="auto")
    alone = _evaluate(moved)
    s = alone.summary()
    assert alone.passed is True and s["excess_pct"] == s["gap_pct"] == 30.0
    assert min(s["excess_p"], s["gap_p"]) > lp.SIGNIFICANCE / 2
    assert any("a mean excess of 30.00 points, as large in" in n for n in alone.notes)
    for other, passed in ((_drawn(0.0), True), (_drawn(-0.5), True), (_drawn(0.5), False)):
        assert _evaluate(moved, other).passed is passed, other.diffs


WORDS = ("कृपया", "आज", "दोपहर", "से", "पहले", "मीटिंग", "के", "नोट्स", "पूरी", "टीम", "को",
         "भेज", "दीजिए", "हमें", "तिमाही", "रिपोर्ट", "आंकड़े", "एक", "बार", "जांचने")
OTHERS = ("कृप्या", "आझ", "दुपहर", "सें", "पहिले", "मीटींग", "कें", "नोट", "पुरी", "टिम", "कों",
          "भेजो", "दीजिये", "हमे", "तिमाहि", "रिर्पोट", "आकडे", "इक", "वार", "जाँचने")


def _simulated_set(seed, shift=None):
    """A made-up set of eight runs (four clips, hi and auto), each with three of today's
    transcripts and three with the setting on, all drawn from the clip's own sampled decode: each
    word comes out another way with the clip's chance (0 for a clip that always decodes the same,
    up to 1 in 4). With `shift="same"`, every transcript with the setting on also has the same
    word of its first half changed, at the same place, as a build whose background pieces all
    decode a little differently would give; with `shift="each"`, each has one word changed at a
    place of its own, as a build that slips once in every dictation, somewhere, would give."""
    rng = random.Random(seed)
    runs = []
    for clip in range(4):
        words = [rng.choice(WORDS) for _ in range(20)]
        others = [OTHERS[WORDS.index(w)] for w in words]
        noise = rng.choice((0.0, 0.03, 0.1, 0.25))
        moved = rng.randrange(10)
        for language in lp.LANGUAGES:
            def draw(on, words=words, others=others, noise=noise, moved=moved):
                out = [o if rng.random() < noise else w for w, o in zip(words, others)]
                if on and shift == "same":
                    out[moved] = "ज़रा"
                elif on and shift == "each":
                    out[rng.randrange(len(out))] = "ज़रा"
                return " ".join(out)
            texts = [draw(False) for _ in range(3)] + [draw(True) for _ in range(3)]
            runs.append(_run(clip=f"c{clip}", language=language, on_runs=3, today_runs=3,
                             diffs=lp.text_diffs(texts)))
    return runs


def test_with_no_change_a_set_passes_at_the_stated_rate():
    """Validation round 3, finding 1: if the setting changes nothing, the transcripts with it on
    are more draws of today's decode, and a set fails at most one time in 20 (docs/maintainers.md),
    on any spread. Without the margin the shuffles alone hold that rate, near enough: 100 sets
    leave room for chance."""
    sets = [_simulated_set(seed) for seed in range(100)]
    assert sum(_evaluate(*runs).passed for runs in sets) >= 95
    assert sum(_evaluate(*runs, spread_margin=0.0).passed for runs in sets) >= 90


def test_a_real_shift_fails():
    """The same word changed at the same place in every transcript with the setting on, the
    kind of change a broken build makes to every piece it decodes early, fails nearly every set
    of eight runs, against today's runs that differ from each other by up to a few words."""
    assert sum(not _evaluate(*_simulated_set(seed, shift="same")).passed
               for seed in range(100)) >= 95


def test_a_change_of_its_own_in_each_transcript_fails():
    """Review round 4, finding 1, and validation round 4, finding 1: a word changed at a place
    of its own in each transcript with the setting on spreads that side out twice as far as it
    moves it from today's, so the gap stays near 0 (judged on the gap alone, 2 of these 100 sets
    failed); the excess sees it."""
    sets = [_simulated_set(seed, shift="each") for seed in range(100)]
    assert sum(not _evaluate(*runs).passed for runs in sets) >= 95
    assert sum(lp.gap_check(runs).gap > lp.SPREAD_MARGIN for runs in sets) <= 10


@pytest.mark.parametrize("odd", [{"sampled": 1}, {"retries": 2}])
def test_deterministic_decoding_fails_a_run_that_sampled_or_retried(odd):
    report = _evaluate(_run(), _run(language="auto", **odd), decoding=EXACT)
    assert report.passed is False
    assert any("was not repeatable" in f and "a auto #1" in f for f in report.failures)
    assert _evaluate(_run(), _run(language="auto", **odd)).passed is True


def test_a_sampling_model_passes_the_gap_check_and_fails_the_exact_check(monkeypatch, tmp_path,
                                                                         capsys):
    """The validator's finding on both backends: with the default decoding today's own runs
    differ, so the transcripts with the setting on are judged as more draws of today's decode,
    not for equality. Here every transcript, either side, ends in the next of four endings."""
    install_vad(monkeypatch)
    made, real = _clip_folders(tmp_path)
    out = tmp_path / "spread.json"
    assert _main(made, real, out, transcriber=Sampler(odd=False, hindi_share=1.0)) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    for r in report["runs"]:
        assert not r["error"] and not r["baseline_stable"]
        assert r["spread_pct"] > 0 and r["on_vs_today_pct"] > 0 and r["abort_cut"] is None
        assert r["sampled"] >= 1 and r["decodes"] > r["sampled"]
    # Some transcripts with the setting on equal none of today's: shown, not judged.
    assert any(not o["same_as"] for r in report["runs"] for o in r["on"])
    s = report["summary"]
    assert s["passed"] and s["sampled"] >= 4 and s["gap_pct"] <= s["spread_margin"]
    printed = capsys.readouterr().out
    assert "decodes fell back to sampling" in printed and "| none |" in printed

    # Judged exactly, the same model fails (one run is enough: `main` itself is run under
    # --decoding deterministic in the pass test above).
    run = lp.run_clip("c", dictation(1, 30), Sampler(odd=False, hindi_share=1.0), "hi", 1,
                      speed=30, reuse_margin_s=FAST_MARGIN, max_stall_ms=BUSY_MACHINE_MS,
                      on_runs=1, decoding=EXACT, decoder_factory=_fast)
    failures = _evaluate(run, _run(language="auto"), decoding=EXACT,
                         max_stall_ms=BUSY_MACHINE_MS).failures
    assert any("two transcripts" in f for f in failures)
    assert any("was not repeatable" in f for f in failures)


# ---- every one of today's runs, a background decode that raised, reuse over the set --------------

def test_the_text_is_compared_with_every_one_of_todays_runs(monkeypatch):
    """Validation round 2, finding 4: the run with the setting on may be the same draw as any of
    today's runs, not only the first."""
    install_vad(monkeypatch)
    t = Sampler(endings=("आज", "कल", "कल", "आज"), odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(9, 30), t, "hi", 1, speed=30, reuse_margin_s=FAST_MARGIN,
                      max_stall_ms=BUSY_MACHINE_MS, today_runs=2, on_runs=2,
                      decoder_factory=_fast)
    assert not run.error and run.today_runs == 2 and not run.baseline_stable
    assert [o.same_as for o in run.on] == [[2], [1]] and run.identical is True
    for o in run.on:
        assert o.on_vs_nearest_pct == 0.0
        assert o.on_vs_today_pct == pytest.approx(run.spread_pct / 2, abs=0.01)
    table = lp.format_table(lp.Report(runs=[run]))
    assert "| 1/2 | " in table and "| #2 |" in table and "| #1 |" in table


class RaisesInBackground(PieceTranscriber):
    """Every background decode raises, as one that runs out of memory would."""

    def _decode(self, audio16, *, abort=None, **kw):
        if abort is not None:
            raise RuntimeError("out of memory")
        return super()._decode(audio16, abort=abort, **kw)


def test_a_background_decode_that_raised_is_a_fail(monkeypatch):
    """Validation round 2, finding 3: the app shrugs it off (key-up decodes the rest), so the
    text is right, but the check must not."""
    install_vad(monkeypatch)
    t = RaisesInBackground(odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(9, 30), t, "hi", 1, speed=30, reuse_margin_s=FAST_MARGIN,
                      max_stall_ms=BUSY_MACHINE_MS, on_runs=1, decoder_factory=_fast)
    (on,) = run.on
    assert not run.error and on.failed is True and run.identical and on.reused == 0
    assert on.missed == {"background_failed": run.reusable} and run.reusable >= 1
    report = _evaluate(run, _run(), _run(language="auto"), max_stall_ms=BUSY_MACHINE_MS)
    assert report.passed is False
    assert any("had a background decode that raised" in f and "c hi #1" in f
               for f in report.failures)
    assert report.summary()["failed"] == 1 and "| YES |" in lp.format_table(report)
    assert "failed 1: FAIL" in lp.format_table(report)


def test_reuse_is_judged_over_the_set():
    """Validation round 2, finding 5: a guard can rightly keep a piece from being used (it did
    on a joined clip with noise, on a real model), so reuse is judged over the set, and the runs
    that used fewer chunks than they could are listed with their reasons."""
    guarded = _run(clip="noisy", reused=0, redecoded=0, fallback="guard", missed={"guard": 2})
    report = _evaluate(_run(), _run(language="auto"), _run(repeat=2), guarded)
    assert report.passed is True, report.failures
    assert any("1 run(s) with the setting on used fewer chunks than they could" in n
               and "noisy hi #1 on 1: 0 of 2 (2 guard)" in n for n in report.notes)
    s = report.summary()
    assert s["reused_chunk_share"] == 0.75 and s["short_where_reusable"] == {"guard": 2}
    other = _run(clip="b", reused=0, redecoded=0, fallback="other_language",
                 missed={"other_language": 2})
    rare = _evaluate(_run(), _run(language="auto", reused=1, redecoded=1), guarded, other)
    assert rare.passed is False
    assert any("3 of the 8 chunks" in f and "noisy hi #1 on 1: 0 of 2 (2 guard)" in f
               and "b hi #1 on 1: 0 of 2 (2 other_language)" in f for f in rare.failures)
    assert _evaluate(_run(), _run(language="auto", reused=1, redecoded=1), guarded, other,
                     min_chunk_share=0.3).passed is True


def test_reuse_that_stops_after_the_first_piece_is_a_fail(monkeypatch):
    """Validation round 3, finding 2: a build whose background decodes one piece and no more
    (`max_pieces=1`) still reuses on every run, so a rule over runs passed it; over chunks it
    fails. Each dictation has three or more chunks a correct build reuses."""
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)

    def one_piece(t):
        return LiveDecoder(t, plan_every_s=0.002, start_after_s=0.0, low_priority=lambda: None,
                           max_pieces=1)

    def runs(factory):
        return [lp.run_clip("long", _speech(8.0, 2.0, 7.0, 2.5, 6.0, 3.0, 9.0, 2.0, 8.0), t,
                            language, 1, real=True, speed=30, reuse_margin_s=FAST_MARGIN,
                            max_stall_ms=BUSY_MACHINE_MS, on_runs=1, decoder_factory=factory)
                for language in lp.LANGUAGES]

    stopped = runs(one_piece)
    assert all(r.reusable >= 3 and [o.reused for o in r.on] == [1] for r in stopped)
    # The background never reached the others: each is named so, not by the take's reason.
    assert all(o.missed == {"not_decoded": r.reusable - 1} for r in stopped for o in r.on)
    report = _evaluate(*stopped, max_stall_ms=BUSY_MACHINE_MS)
    assert report.passed is False
    assert any("chunks that could have been reused were used, under the 0.5 share" in f
               for f in report.failures), report.failures
    assert any("no playback reused more than one chunk" in f for f in report.failures)
    assert report.summary()["reused_chunk_share"] < 0.5
    whole = runs(_fast)
    assert all(o.reused >= r.reusable and o.missed == {} for r in whole for o in r.on)
    # With a run that reused an English chunk: the set then shows English pieces too.
    assert _evaluate(*whole, _run(clip="en"), max_stall_ms=BUSY_MACHINE_MS).passed is True


def test_reuse_that_stops_after_the_first_piece_fails_whatever_the_mix_of_clips():
    """Review round 4, finding 2: on runs with one or two reusable chunks, as on a real run, a
    build that reuses one piece a dictation keeps three quarters of the chunks, over the floor;
    the rule over the set still fails it, and passes a build that reuses them all."""
    shape = [("a", "hi", 1), ("a", "auto", 1), ("b", "hi", 2), ("b", "auto", 2), ("c", "hi", 1),
             ("c", "auto", 1)]

    def runs(per_playback):
        return [_run(on_runs=3, clip=clip, language=language, reusable=n,
                     reused=per_playback(n), redecoded=per_playback(n))
                for clip, language, n in shape]

    one = _evaluate(*runs(lambda n: 1))
    assert one.summary()["reused_chunk_share"] == 0.75
    assert one.passed is False and one.failures == [(
        "no playback reused more than one chunk, though 2 run(s) could reuse two or more: reuse "
        "stops after the first piece (b hi #1, b auto #1)")]
    assert _evaluate(*runs(lambda n: n)).passed is True
    # A set where no run could reuse two shows nothing about it, and is not held to it.
    assert _evaluate(*runs(lambda n: 1)[:2], *runs(lambda n: 1)[4:]).passed is True


def test_each_reusable_chunk_left_unused_gets_its_own_reason():
    """Validation round 4, finding 3: the reason is found chunk by chunk among the reusable ones,
    not the take's first reason, which can be about a chunk that was never reusable."""
    chunks = [Chunk(0, 10), Chunk(20, 30), Chunk(40, 50), Chunk(60, 70), Chunk(80, 90)]
    seen = {"decoded": {(0, 10), (20, 30), (35, 45), (100, 110)}, "used": {(0, 10)},
            "reasons": {(20, 30): "other_language", (100, 110): "guard"}, "dropped": "",
            "read": True}
    # Used; set aside as another language; only a piece with other bounds; waited for until the
    # wait ran out; never reached. The guard's piece is of a chunk that was not reusable.
    assert lp.missed_chunks(chunks, seen, waited=(60, 70), failed=False) == {
        "other_language": 1, "boundary_moved": 1, "timed_out": 1, "not_decoded": 1}
    assert lp.missed_chunks(chunks[3:], seen, waited=None, failed=True) == {
        "background_failed": 2}
    # Every piece dropped at once (a setting changed by key-up, or a guard's second pass): a
    # chunk set aside for a reason of its own first keeps that reason.
    assert lp.missed_chunks(chunks[:2], {**seen, "dropped": "setting_changed", "used": set()},
                            waited=None, failed=False) == {"other_language": 1,
                                                           "setting_changed": 1}
    # What is read off a take's own cache as key-up lets go of the pieces, without changing what
    # the cache does.
    from sayso.live import PieceCache

    cache = PieceCache("hi", "")
    seen = lp.watch_cache(cache)
    cache.background[(0, 10)] = cache.background[(20, 30)] = (b"", "hi", None)
    cache.final = [(Chunk(0, 10), None, True), (Chunk(40, 50), None, False)]
    cache._set_aside((20, 30), "boundary_moved")
    cache.drop_all("guard")
    cache.clear()
    assert seen == {"decoded": {(0, 10), (20, 30)}, "used": {(0, 10)},
                    "reasons": {(20, 30): "boundary_moved"}, "dropped": "guard", "read": True}
    assert cache.fallback == "boundary_moved" and cache.use_background is False
    assert cache.background == {} and cache.final == []


def test_key_up_waiting_for_a_piece_it_then_does_not_use_is_a_fail():
    """Issue 39: a wait that bought nothing fails the set, whatever its reason, which is named."""
    lost = _run(clip="lost", wait_ms=1200, wait_unused=True, wait_reason="other_language")
    used = _run(clip="used", wait_ms=900)
    report = _evaluate(_run(), _run(language="auto"), lost, used)
    assert report.passed is False
    assert report.failures == [
        "1 playback(s) waited at key-up for a background piece and then did not use it: "
        "lost hi #1 on 1: 1200 ms (other_language)"]
    s = report.summary()
    assert (s["waits"], s["unused_waits"]) == (2, 1)
    table = lp.format_table(report)
    assert "| 1200 unused (other_language) |" in table and "| 900 |" in table
    assert "unused waits 1 of 2" in table
    assert _evaluate(_run(), _run(language="auto"), used).passed is True
    # Any playback and any reason: here the last of three, after a guard (validation of the
    # English pieces, 4).
    last = _run(clip="last", on_runs=3)
    last.on[-1] = dataclasses.replace(last.on[-1], wait_ms=700, wait_unused=True,
                                      wait_reason="guard")
    report = _evaluate(_run(), _run(language="auto"), last)
    assert report.failures == [
        "1 playback(s) waited at key-up for a background piece and then did not use it: "
        "last hi #1 on 3: 700 ms (guard)"]
    # Except a piece that came back without text: its decode failed, which key-up could not
    # know before it waited. It is named in a note (validation of the English pieces, 7).
    empty = _run(clip="empty", wait_ms=800, wait_unused=True, wait_reason="empty")
    report = _evaluate(_run(), _run(language="auto"), empty)
    assert report.passed is True, report.failures
    assert ("1 playback(s) waited at key-up for a background piece that came back without text "
            "(a failed decode) and decoded its chunk again: empty hi #1 on 1: 800 ms"
            in report.notes)


def test_a_playback_that_waits_for_a_piece_it_then_sets_aside_fails_with_the_reason(
        monkeypatch):
    """The rule above on a real playback (review of the English pieces, 4): a background that
    calls every piece Hindi, a decode of 0.4 s, 21 s of English, a 2.5 s pause and 3 s of Hindi.
    The English chunk settles 3 s of playback before key-up, which at 30 times real time is
    0.1 s: key-up waits for its decode, then sets it aside."""
    install_vad(monkeypatch)

    class HindiGuess(PieceTranscriber):
        def _live_detect(self, piece, abort=None):
            return "hi"

    t = HindiGuess(odd=False, hindi_share=1.0, delay=0.4)
    run = lp.run_clip("lost", english_first(5, english_s=21.0, hindi_s=3.0), t, "hi", 1,
                      speed=30, reuse_margin_s=FAST_MARGIN, max_stall_ms=BUSY_MACHINE_MS,
                      on_runs=1, decoder_factory=_fast)
    (on,) = run.on
    assert not run.error and run.identical and on.reused == 0
    assert on.wait_ms > 0 and on.wait_unused and on.wait_reason == "other_language"
    report = _evaluate(run, _run(), max_stall_ms=BUSY_MACHINE_MS)
    assert report.passed is False
    assert any(f.startswith("1 playback(s) waited at key-up for a background piece and then did "
                            "not use it: lost hi #1 on 1: ") and f.endswith(" ms (other_language)")
               for f in report.failures), report.failures


def test_an_unused_wait_gets_the_reason_of_its_chunk():
    seen = {"decoded": {(0, 10), (20, 30)}, "used": {(0, 10)}, "reasons": {(20, 30): "guard"},
            "dropped": "", "read": True}
    assert lp.why_unused((20, 30), seen, waited=(20, 30), failed=False) == "guard"
    assert lp.why_unused((40, 50), seen, waited=(40, 50), failed=False) == "timed_out"
    assert lp.why_unused((40, 50), seen, waited=(40, 50), failed=True) == "background_failed"
    dropped = {**seen, "dropped": "setting_changed"}
    assert lp.why_unused((0, 10), {**dropped, "used": set()}, waited=(0, 10),
                         failed=False) == "setting_changed"


def test_english_chunks_that_could_be_reused_must_be():
    """Issue 39: when some run could reuse a chunk key-up decodes in English, at least the share
    required of those chunks, and one at least, must have been reused."""
    hindi = {"reusable_en": 0}    # the other runs: Hindi only
    english = _run(clip="en", reusable=2, reusable_en=1)
    report = _evaluate(_run(**hindi), _run(language="auto", **hindi), english)
    assert report.passed is True, report.failures
    s = report.summary()
    assert (s["reused_en_chunks"], s["reusable_en_chunks"]) == (1, 1)
    table = lp.format_table(report)
    assert "| 2 (1 en) | 2 (1 en) |" in table and "English 1 of 1" in table
    assert not any("English" in n for n in report.notes)

    missed = _run(clip="en", reusable=2, reusable_en=1, reused=1, redecoded=1,
                  missed={"other_language": 1}, missed_en={"other_language": 1})
    report = _evaluate(_run(**hindi), _run(language="auto", **hindi), missed)
    assert report.passed is False
    assert report.failures == [(
        "0 of the 1 English chunks that could have been reused were reused, under the 0.5 share "
        "required (--min-chunk-share) or none at all; runs that reused fewer than they could: "
        "en hi #1 on 1: 0 of 1 (1 other_language)")]
    # Over the set, as for all chunks: one English chunk of four left unused is within the share.
    within = _run(clip="en", reusable=4, reusable_en=4, reused=3, redecoded=3,
                  missed={"guard": 1}, missed_en={"guard": 1})
    assert _evaluate(_run(**hindi), _run(language="auto", **hindi), within).passed is True
    # And none at all fails even with no share asked for.
    report = _evaluate(_run(**hindi), _run(language="auto", **hindi), missed,
                       min_chunk_share=0.0)
    assert report.passed is False and report.failures[0].startswith("0 of the 1 English")
    # One at least is not enough: one English chunk of four is under the share, though the
    # Hindi ones carry the share of all chunks (validation of the English pieces, 4).
    one = _run(clip="en", reusable=4, reusable_en=4, reused=1, redecoded=1,
               missed={"other_language": 3}, missed_en={"other_language": 3})
    report = _evaluate(_run(**hindi), _run(language="auto", **hindi), one)
    assert report.passed is False
    assert report.failures == [(
        "1 of the 4 English chunks that could have been reused were reused, under the 0.5 share "
        "required (--min-chunk-share) or none at all; runs that reused fewer than they could: "
        "en hi #1 on 1: 1 of 4 (3 other_language)")]


def test_a_set_with_no_english_chunk_to_reuse_fails():
    """Issue 39 is about English pieces: a set where no run could reuse one shows nothing about
    them, so it fails, as a set without real speech does (review of the English pieces, 2)."""
    hindi = {"reusable_en": 0}
    report = _evaluate(_run(**hindi), _run(language="auto", **hindi))
    assert report.passed is False
    assert report.failures == [
        "no run could reuse a chunk key-up decodes in English (one settled 5 s of playback "
        "before key-up, --reuse-margin-s), so the set shows nothing about English pieces: add "
        "clips that start in English (--join-clips SRC DST --english-first EN) to the --real "
        "folder"]
    # One run with one English chunk is enough for this rule.
    assert _evaluate(_run(**hindi), _run(language="auto")).passed is True


def test_a_set_where_key_up_never_waited_says_so():
    """Whether key-up had to wait is only reported: on a fast machine the background may be done
    with every piece before the key comes up, and then the rule against an unused wait was not
    put to the test (review of the English pieces, 2)."""
    note = "no playback made key-up wait for a background piece"
    report = _evaluate(_run(), _run(language="auto"))
    assert report.passed is True and any(note in n for n in report.notes)
    waited = _evaluate(_run(), _run(language="auto", wait_ms=900))
    assert waited.passed is True and not any(note in n for n in waited.notes)


def test_a_wait_that_ran_out_is_named_and_the_beam_note_fits_the_decoding():
    """Validation round 3, nit 4: a chunk dropped after key-up waited the full time for its
    decode is listed as a timeout, not "no reason"; and the note on whisper.cpp's beam search,
    which draws at random only above beam size 1, is left out of a deterministic run. Review
    round 4, nit 5, and validation round 4, nit 6: the summary counts reasons by word, so two
    waits of different lengths are one reason; the wait itself is in the list of playbacks."""
    slow = _run(clip="slow", reused=0, redecoded=0, wait_ms=30000, wait_unused=True,
                missed={"timed_out": 1, "not_decoded": 1})
    slower = _run(clip="slower", reused=0, redecoded=0, wait_ms=30004, wait_unused=True,
                  missed={"timed_out": 1, "not_decoded": 1})
    report = _evaluate(_run(), _run(language="auto"), _run(repeat=2), _run(repeat=3), slow,
                       slower)
    assert any("slow hi #1 on 1: 0 of 2 (1 not_decoded, 1 timed_out after a 30000 ms wait)" in n
               and "slower hi #1 on 1: 0 of 2 (1 not_decoded, 1 timed_out after a 30004 ms "
               "wait)" in n for n in report.notes), report.notes
    assert report.summary()["short_where_reusable"] == {"not_decoded": 2, "timed_out": 2}
    table = lp.format_table(report)
    assert "30000 unused" in table and "| 1 not_decoded, 1 timed_out |" in table
    assert lp.why_short(lp.OnRun(missed={"guard": 1, "boundary_moved": 2})) == (
        "2 boundary_moved, 1 guard")
    assert lp.why_short(lp.OnRun(fallback="guard", wait_unused=True)) == "nothing missed"
    beam = "at a beam size above 1 whisper.cpp's beam search draws at random"
    default = _evaluate(_run(), _run(language="auto"))
    assert any(beam in n for n in default.notes)
    exact = _evaluate(_run(), _run(language="auto"), decoding=EXACT)
    assert "sampled decodes are not shown by this backend" in exact.notes
    assert not any(beam in n for n in exact.notes)


def test_run_clip_refuses_too_few_runs_on_either_side():
    """Validation round 3, nit 3: `main` refuses the flags, and `run_clip` refuses on its own."""
    with pytest.raises(ValueError, match="at least twice"):
        lp.run_clip("c", dictation(9, 25), PieceTranscriber(), "hi", 1, today_runs=1)
    with pytest.raises(ValueError, match="at least one run"):
        lp.run_clip("c", dictation(9, 25), PieceTranscriber(), "hi", 1, on_runs=0)


class Drifts(PieceTranscriber):
    """A broken build: every piece decoded in the background comes out a little different from
    the same decode at key-up (one more word at its end)."""

    def _decode(self, audio16, *, abort=None, **kw):
        segs, language = super()._decode(audio16, abort=abort, **kw)
        if abort is not None and segs:
            segs = [*segs[:-1], dataclasses.replace(segs[-1], text=segs[-1].text + " ज़रा")]
        return segs, language


def test_a_build_that_changes_every_background_piece_fails_both_decodings(monkeypatch,
                                                                         tmp_path):
    """Validation round 3, finding 1 (d): the whole script on a model that decodes every
    background piece a little differently fails both checks against chance, and a run of it
    fails the exact check."""
    install_vad(monkeypatch)
    made, real = _clip_folders(tmp_path)
    out = tmp_path / "drift.json"
    assert _main(made, real, out, transcriber=Drifts(odd=False, hindi_share=1.0)) == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    s = report["summary"]
    for name in ("excess", "gap"):
        assert s[f"{name}_pct"] > s["spread_margin"] and s[f"{name}_p"] < lp.SIGNIFICANCE / 2
    assert sum("by more than chance explains" in f for f in report["failures"]) == 2
    assert all(r["spread_pct"] == 0.0 and r["gap_pct"] > 0 for r in report["runs"])
    run = lp.run_clip("c", dictation(1, 30), Drifts(odd=False, hindi_share=1.0), "hi", 1,
                      speed=30, reuse_margin_s=FAST_MARGIN, max_stall_ms=BUSY_MACHINE_MS,
                      on_runs=1, decoding=EXACT, decoder_factory=_fast)
    failures = _evaluate(run, _run(language="auto"), decoding=EXACT,
                         max_stall_ms=BUSY_MACHINE_MS).failures
    assert any("different from today's under deterministic decoding" in f for f in failures)
    assert any("came out different when decoded again" in f for f in failures)


# ---- a run on a server with no screen (findings 6 and 7, and the whisper.cpp run) ----------------

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent / "scripts"

HEADLESS = """
import sys, threading
sys.modules["pynput"] = None          # any import of the key listener now fails
sys.path[:0] = [{tests!r}, {scripts!r}]
import faster_whisper.vad
from live_fakes import EnergyVad, PieceTranscriber, english_first
from sayso.live import LiveDecoder
from sayso.stt import chunking
import live_parity as lp

vad = EnergyVad()
faster_whisper.vad.get_vad_model = lambda: vad
warm = threading.Event()
warm.set()
chunking._VAD_WARM = warm
clips = {clips!r}
clip = english_first(1)
lp.write_clip(clips + "/c.wav", clip)
assert len(lp.load_clip(clips + "/c.wav")) == len(clip)
assert lp.load_settings(["stt.beam_size=1"]).stt.beam_size == 1
t, settings = lp.build_transcriber(["stt.backend=whisper"], decoding="deterministic")
assert settings["backend"] == "whisper" and t.beam_size == 1
code = lp.main(["--real", clips, "--speed", "30", "--repeats", "1", "--max-stall-ms", "2000",
                "--reuse-margin-s", "0.2", "--out", clips + "/report.json"],
               transcriber=PieceTranscriber(odd=False, hindi_share=1.0),
               decoder_factory=lambda t: LiveDecoder(t, plan_every_s=0.002, start_after_s=0.0,
                                                     low_priority=lambda: None))
assert "sayso.cli" not in sys.modules and sys.modules["pynput"] is None
import json
report = json.load(open(clips + "/report.json", encoding="utf-8"))
# The defaults the docs give: three runs of today's path and three with the setting on.
assert report["settings"]["today_runs"] == report["settings"]["on_runs"] == 3
assert all(len(r["on"]) == 3 for r in report["runs"])
print("exit", code)
"""


def test_the_script_runs_without_a_display(tmp_path):
    """Validation round 2, finding 6: sayso.cli imports the key listener (pynput), which needs a
    display; nothing the script runs imports it, so it runs on a server."""
    code = HEADLESS.format(tests=str(TESTS), scripts=str(SCRIPTS), clips=str(tmp_path))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=300, check=False)
    assert done.returncode == 0 and done.stdout.strip().endswith("exit 0"), done.stderr[-2000:]


def test_chunk_on_cpu_applies_the_gpu_rules_on_a_machine_without_one(monkeypatch, tmp_path):
    install_vad(monkeypatch)
    made, real = _clip_folders(tmp_path)
    cpu = PieceTranscriber(odd=False, hindi_share=1.0)
    cpu.device = "cpu"          # no GPU: no split at pauses, so nothing to decode early
    out = tmp_path / "cpu.json"
    assert _main(made, real, out, transcriber=cpu) == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert all("would not start" in r["error"] and "--chunk-on-cpu" in r["error"]
               for r in report["runs"])
    cpu = PieceTranscriber(odd=False, hindi_share=1.0)
    cpu.device = "cpu"
    assert _main(made, real, out, "--chunk-on-cpu", transcriber=cpu) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary"]["passed"] and report["settings"]["chunk_on_cpu"] is True


LOADS: list = []     # what FakeEngine was asked to load


class FakeEngine:
    """Stands in for whisper.cpp's model: records what it was asked to load in LOADS."""

    def __init__(self, path, *, beam_size, use_gpu, n_threads=0):
        LOADS.append((Path(path), beam_size, use_gpu, n_threads))
        self.gpu = False


def _files(folder):
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else None


def test_a_whispercpp_model_is_never_downloaded(monkeypatch, tmp_path):
    monkeypatch.setattr("sayso.stt.whispercpp.PyWhisperCppEngine", FakeEngine)
    empty = tmp_path / "models"
    with pytest.raises(SystemExit, match="never downloads a model"):
        lp.build_transcriber(["stt.backend=whispercpp", f"stt.whispercpp_models_dir={empty}"])
    assert _files(empty) is None


@pytest.mark.parametrize("decoding", lp.DECODINGS)
def test_a_whispercpp_model_is_loaded_as_it_is_from_the_models_folder(monkeypatch, tmp_path,
                                                                    decoding):
    from sayso.stt.models import DEFAULT_MODEL, model_path

    monkeypatch.setattr("sayso.stt.whispercpp.PyWhisperCppEngine", FakeEngine)
    LOADS.clear()
    folder = tmp_path / "models"
    folder.mkdir()
    model_path(DEFAULT_MODEL, folder).write_bytes(b"not the real model")
    before = _files(folder)
    t, settings = lp.build_transcriber(
        ["stt.backend=whispercpp", f"stt.whispercpp_models_dir={folder}",
         "stt.whispercpp_gpu=false", "stt.whispercpp_threads=8"], decoding=decoding)
    t._get_model()
    beam = 1 if decoding == EXACT else 5
    assert LOADS == [(model_path(DEFAULT_MODEL, folder), beam, False, 8)]
    assert t.fallback_ladder is (decoding != EXACT) and t.beam_size == beam
    assert settings == {"backend": "whispercpp", "beam_size": beam, "model": DEFAULT_MODEL,
                        "model_is_pinned": False, "model_file": "models folder",
                        "fallback_ladder": decoding != EXACT}
    assert _files(folder) == before          # no note, no lock, no check mark written


def test_the_app_s_own_check_of_the_model_is_trusted_and_ggml_is_hashed(monkeypatch, tmp_path):
    import hashlib

    from sayso.stt import models

    monkeypatch.setattr("sayso.stt.whispercpp.PyWhisperCppEngine", FakeEngine)
    folder = tmp_path / "models"
    folder.mkdir()
    models.model_path(models.DEFAULT_MODEL, folder).write_bytes(b"checked by the app before")
    monkeypatch.setattr(models, "model_verified", lambda name, directory: True)
    monkeypatch.setattr(lp, "file_sha256", lambda path: pytest.fail("hashed again"))
    _, settings = lp.build_transcriber(["stt.backend=whispercpp",
                                        f"stt.whispercpp_models_dir={folder}"])
    assert settings["model_is_pinned"] is True
    monkeypatch.undo()
    # A file given with --ggml is hashed and compared with the pin (here, a pin that fits it).
    monkeypatch.setattr("sayso.stt.whispercpp.PyWhisperCppEngine", FakeEngine)
    stand_in = b"a tiny stand-in for the model"
    monkeypatch.setattr(models, "get_model", lambda name: models.GgmlModel(
        name, len(stand_in), hashlib.sha256(stand_in).hexdigest(), ""))
    ggml = tmp_path / "given.bin"
    ggml.write_bytes(stand_in)
    LOADS.clear()
    t, settings = lp.build_transcriber([], ggml=ggml)
    t._get_model()
    assert settings["backend"] == "whispercpp" and settings["model_file"] == "--ggml"
    assert settings["model_is_pinned"] is True and LOADS[0][0] == ggml
    ggml.write_bytes(stand_in[::-1])        # same size, another file
    assert lp.build_transcriber([], ggml=ggml)[1]["model_is_pinned"] is False


@pytest.mark.parametrize("overrides,kw,refused", [
    (["stt.backend=whisper"], {"ggml": "given.bin"}, "--ggml loads a whisper.cpp model"),
    (["stt.beam_size=5"], {"decoding": "deterministic"}, "beam size 1"),
])
def test_settings_that_contradict_the_run_are_refused(tmp_path, overrides, kw, refused):
    if "ggml" in kw:
        kw = {**kw, "ggml": tmp_path / kw["ggml"]}
        kw["ggml"].write_bytes(b"x")
    with pytest.raises(SystemExit, match=refused):
        lp.build_transcriber(overrides, **kw)


def test_deterministic_decoding_on_faster_whisper_is_greedy_with_no_fallback():
    t, settings = lp.build_transcriber(["stt.backend=whisper", "stt.whisper_model=small"],
                                       decoding=EXACT)
    assert t.beam_size == 1 and t.fallback_ladder is False and t._model is None   # not loaded
    assert settings == {"backend": "whisper", "beam_size": 1, "model": "small",
                        "custom_weights": False, "device": "cpu", "compute_type": "int8",
                        "fallback_ladder": False}
    t, settings = lp.build_transcriber(["stt.backend=whisper"])
    assert t.beam_size == 5 and t.fallback_ladder is True and settings["fallback_ladder"]


@pytest.mark.parametrize("flags,why", [
    (["--today-runs", "1"], "--today-runs must be 2 or more"),
    (["--on-runs", "1"], "--on-runs must be 2 or more"),
    (["--spread-margin", "-0.5"], "--spread-margin cannot be negative"),
    (["--spread-margin", "inf"], "inf is not a finite number"),
    (["--min-chunk-share", "1.5"], "--min-chunk-share is a share"),
    (["--min-chunk-share", "-0.1"], "--min-chunk-share is a share"),
    (["--min-chunk-share", "nan"], "nan is not a finite number"),
    (["--speed", "0"], "--speed must be above 0"),
    (["--speed", "-1"], "--speed must be above 0"),
    (["--speed", "nan"], "nan is not a finite number"),
    (["--repeats", "0"], "--repeats must be 1 or more"),
    (["--max-stall-ms", "0"], "--max-stall-ms must be above 0"),
    (["--max-stall-ms", "nan"], "nan is not a finite number"),      # review round 4, nit 4
    (["--reuse-margin-s", "-1"], "--reuse-margin-s cannot be negative"),
    (["--decoding", "greedy"], "invalid choice"),
    (["--ggml", "{tmp}/missing.bin"], "missing.bin is not a file"),
    (["--min-reuse-share", "0.5"], "unrecognized arguments"),      # replaced in round 3
    (["--english-first", "{tmp}"], "--english-first goes with --join-clips"),
])
def test_flags_out_of_range_are_refused(tmp_path, capsys, flags, why):
    """Review round 3, N4: a bad value stops the run before it starts, with the reason."""
    _write_wav(tmp_path / "c.wav", dictation(9, 1))
    flags = [f.format(tmp=tmp_path) for f in flags]
    with pytest.raises(SystemExit) as stop:
        lp.main([str(tmp_path), *flags], transcriber=PieceTranscriber())
    assert stop.value.code == 2
    assert why in capsys.readouterr().err


# ---- settings and clips ---------------------------------------------------------------------------

def test_set_is_parsed_as_sayso_parses_it():
    cfg = lp.load_settings(["stt.beam_size=3", "stt.chunk_language=configured"])
    assert cfg.stt.beam_size == 3 and cfg.stt.chunk_language == "configured"
    with pytest.raises(SystemExit, match="key=value"):
        lp.load_settings(["stt.beam_size"])


@pytest.mark.parametrize("languages", ["en", "hi,en", ""])
def test_languages_that_never_split_are_refused(tmp_path, languages):
    _write_wav(tmp_path / "c.wav", dictation(9, 1))
    with pytest.raises(SystemExit) as stop:
        lp.main([str(tmp_path), "--languages", languages], transcriber=PieceTranscriber())
    assert stop.value.code == 2


def test_a_negative_reuse_margin_is_refused(tmp_path):
    _write_wav(tmp_path / "c.wav", dictation(9, 1))
    with pytest.raises(SystemExit) as stop:
        lp.main([str(tmp_path), "--reuse-margin-s", "-1"], transcriber=PieceTranscriber())
    assert stop.value.code == 2


def test_no_folder_of_clips_is_refused():
    with pytest.raises(SystemExit) as stop:
        lp.main([], transcriber=PieceTranscriber())
    assert stop.value.code == 2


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


def _utterances(folder, seconds):
    folder.mkdir()
    rng = np.random.default_rng(3)
    for i, s in enumerate(seconds):
        _write_wav(folder / f"u{i:03d}.wav", rng.normal(0, 0.2, int(s * SR)).astype(np.float32))


def test_join_clips_makes_dictations_of_30_to_60_s_with_pauses(tmp_path, capsys):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _utterances(src, [6, 11, 4, 9, 14, 7, 5, 12, 8, 10, 3, 13, 9, 6, 11, 7, 4, 12, 8, 10])
    (src / "notes.txt").write_text("not audio", encoding="utf-8")
    with wave.open(str(src / "u999.wav"), "wb") as w:   # 8-bit: skipped, and said why
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(SR)
        w.writeframes(b"\x80" * SR)
    written = lp.join_clips(src, dst, seed=1)
    assert len(written) >= 3
    assert "skipped u999.wav" in capsys.readouterr().err
    for i, path in enumerate(written, 1):
        audio = lp.load_clip(path)
        assert lp.JOIN_MIN_S * SR <= len(audio) <= lp.JOIN_MAX_S * SR
        quiet = np.abs(audio) < 1e-9
        if i % 2:
            assert path.name == f"joined-{i:02d}.wav" and quiet.sum() >= 0.4 * SR   # the pauses
        else:
            # Noise under everything, the pauses too, about 20 dB under the speech.
            assert path.name == f"joined-{i:02d}-noise.wav" and quiet.mean() < 0.01
            windows = audio[:len(audio) // 1600 * 1600].reshape(-1, 1600)
            quietest = float(np.sqrt((windows ** 2).mean(axis=1)).min())
            assert 0.01 < quietest < 0.04       # the speech is at 0.2


def test_join_clips_leaves_out_a_rest_too_short_to_split(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _utterances(src, [8, 9])
    assert lp.join_clips(src, dst) == []


def _zero_runs(audio, min_s=0.3):
    """`(start, end)` sample ranges of exact silence at least `min_s` long: the pauses."""
    quiet = np.concatenate([[False], audio == 0, [False]])
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8)))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_s * SR]


def test_join_clips_can_start_every_clip_in_english(monkeypatch, tmp_path):
    """Issue 39, the check on English pieces: 18 to 24 s of English, a pause past the 1.5 s merge
    gap, then 2 to 8 s of Hindi. Here each part is one chunk (on real speech usually, not
    always), so the English one settles before key-up. Clips 3 and 4, 7 and 8... end 0.5 to 2 s
    into the Hindi, so that key-up comes while the background is still on the English chunk
    (review of the English pieces, validation 2)."""
    install_vad(monkeypatch)
    hindi, english, dst = tmp_path / "hi", tmp_path / "en", tmp_path / "dst"
    _utterances(hindi, [3, 12, 2.5, 4, 9, 3.5, 5, 2, 6, 3, 14, 4, 2.5, 7, 3, 4.5, 3, 4, 2.5, 5,
                        3.5, 6])
    _utterances(english, [7, 9, 30, 8, 6, 11, 10, 5, 9, 12, 26, 8, 7, 10, 6, 13, 9, 10, 8, 11, 9,
                          7, 10, 8, 6, 12, 9, 7])
    written = lp.join_english_first(english, hindi, dst, seed=1)
    assert len(written) >= 6      # long, short, and long again
    for i, path in enumerate(written, 1):
        audio = lp.load_clip(path)
        noisy, short = i % 2 == 0, i in (3, 4, 7, 8)
        assert path.name == (f"en-first-{i:02d}{'-short' if short else ''}"
                             f"{'-noise' if noisy else ''}.wav")
        hindi_s = (0.5, 2) if short else (2, 8)
        assert (18 + 2.5 + hindi_s[0]) * SR <= len(audio) <= (24 + 2.5 + hindi_s[1]) * SR
        if noisy:
            assert (np.abs(audio) < 1e-9).mean() < 0.01      # noise under everything
            continue
        pauses = _zero_runs(audio)
        switch = max(pauses, key=lambda r: r[1] - r[0])
        assert (switch[1] - switch[0]) / SR == pytest.approx(lp.EN_FIRST_SWITCH_S, abs=0.01)
        assert all((b - a) / SR < 1.5 for a, b in pauses if (a, b) != switch)
        assert 18 * SR <= switch[0] <= 24 * SR
        assert hindi_s[0] * SR <= len(audio) - switch[1] <= hindi_s[1] * SR
        en, *hi = get_chunks(audio, SR)      # one chunk each (a short Hindi end may be none)
        assert en.end < switch[1] and len(hi) <= 1 and all(c.start > switch[0] for c in hi)
        assert hi or short


def test_english_first_clips_come_from_the_join_clips_flag(tmp_path, capsys):
    hindi, english, dst = tmp_path / "hi", tmp_path / "en", tmp_path / "dst"
    _utterances(hindi, [3, 4, 2.5, 5])
    _utterances(english, [9, 11, 10, 9])
    assert lp.main(["--join-clips", str(hindi), str(dst), "--english-first", str(english)]) == 0
    printed = capsys.readouterr().out.split()
    assert [Path(p).name for p in printed] == ["en-first-01.wav", "en-first-02-noise.wav"]


def test_join_clips_that_make_no_clip_say_so_and_exit_1(tmp_path, capsys):
    """Review of the English pieces, nit: when no clip could be made (here every Hindi recording
    is longer than the Hindi part, then too little speech for one joined clip), the flag printed
    nothing and exited 0."""
    hindi, english, dst = tmp_path / "hi", tmp_path / "en", tmp_path / "dst"
    _utterances(hindi, [9, 10])
    _utterances(english, [9, 11, 10, 9])
    assert lp.main(["--join-clips", str(hindi), str(dst), "--english-first", str(english)]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "made no clip" in err and "at most 24 s and 8 s" in err
    assert lp.main(["--join-clips", str(hindi), str(dst)]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "made no clip" in err and "30 s" in err


def test_english_first_leaves_out_what_does_not_fit_and_stops_when_a_language_runs_out(
        tmp_path):
    hindi, english, dst = tmp_path / "hi", tmp_path / "en", tmp_path / "dst"
    _utterances(hindi, [9, 3])               # the first is too long for the Hindi part
    _utterances(english, [30, 10, 10, 12])   # the first is too long for the English part
    written = lp.join_english_first(english, hindi, dst)
    assert [p.name for p in written] == ["en-first-01.wav"]
    audio = lp.load_clip(written[0])
    # English 10 s, its first pause, 10 s; the switch; Hindi 3 s.
    assert len(audio) == int((10 + 10 + lp.EN_FIRST_SWITCH_S + 3) * SR) + int(
        lp.EN_FIRST_PAUSES_MS[0] * SR / 1000)
