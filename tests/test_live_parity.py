"""scripts/live_parity.py with a fake model and a fake voice detector: the clips, both paths, the
pass rule under both decodings and the report. No model, no `say`, no audio device."""
import dataclasses
import json
import random
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from live_fakes import SR, PieceTranscriber, dictation, install_vad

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


def _run(**kw):
    """A run that passes on its own, under either decoding: Hindi, split, could reuse and did,
    on real speech, the same text as both of today's runs."""
    fields = dict(clip="a", language="hi", repeat=1, seconds=40.0, real=True, today_s=8.0,
                  live_s=3.0, today_runs=2, same_as=[1, 2], identical=True, hindi=True,
                  chunks=3, reusable=2, reused=2, decoded=1, background=2, redecoded=2,
                  abort_cut=True, baseline_stall_ms=20.0, max_stall_ms=30.0, decodes=5)
    fields.update(kw)
    return lp.Run(**fields)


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
    made, real = tmp_path / "made", tmp_path / "real"
    made.mkdir()
    real.mkdir()
    _write_wav(made / "made1.wav", dictation(1, 30))
    _write_wav(real / "real1.wav", dictation(2, 30))
    return made, real


def _main(made, real, out, *extra, transcriber, decoder_factory=_fast):
    return lp.main([str(made), "--real", str(real), "--speed", "30", "--repeats", "1",
                    "--max-stall-ms", str(BUSY_MACHINE_MS), "--reuse-margin-s", str(FAST_MARGIN),
                    "--out", str(out), *extra],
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
        assert r["identical"] and r["same_as"] == [1, 2, 3] and r["today_runs"] == 3
        assert r["baseline_stable"] and r["hindi"] and r["chunks"] >= 2 and not r["failed"]
        assert r["spread_pct"] == r["on_vs_today_pct"] == 0.0
        assert r["reusable"] >= 1 and r["reused"] >= 1 and r["redecoded"] == r["reused"]
        assert r["redecode_mismatches"] == 0 and r["retries"] is None
        assert r["decodes"] > 0 and r["sampled"] is None     # fake segments carry no temperature
        if exact:
            assert r["abort_cut"] is True and r["abort_mismatches"] == 0
        else:
            assert r["abort_cut"] is None and r["abort_mismatches"] == 0
    summary = report["summary"]
    assert summary["decoding"] == decoding
    assert summary["check"] == ("exact" if exact else "spread")
    assert summary["reusable_runs"] == summary["reusable_runs_with_reuse"] == 4
    assert summary["reuse_share"] == 1.0 and summary["unused_where_reusable"] == {}
    assert summary["real_reusable_runs"] == summary["auto_reusable_runs"] == 2
    assert summary["abort_checks"] == summary["abort_checks_cut"] == (4 if exact else 0)
    assert summary["abort_mismatches"] == 0 and summary["reuse_margin_s"] == FAST_MARGIN
    assert summary["failed"] == 0 and summary["spread_pct"] == summary["on_vs_today_pct"] == 0.0
    assert report["settings"] == {"decoding": decoding, "today_runs": 3, "chunk_on_cpu": False,
                                  "speed": 30.0}
    printed = capsys.readouterr().out
    assert "PASS" in printed and "plan ms max/total" in printed and "base stall ms" in printed
    assert "reusable" in printed and "after abort" in printed and "spread %" in printed
    assert "retries are not measured for this backend" in printed
    if exact:
        assert "decoding deterministic, exact: identical 4/4" in printed
        assert "same after an abort 4/4" in printed
    else:
        assert "decoding default, against the spread: on vs today 0.0%" in printed
        assert "runs only with --decoding deterministic" in printed
    # Lengths only: the report never carries the text itself.
    assert all("text" not in key for r in runs for key in r)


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


@pytest.mark.parametrize("decoding", lp.DECODINGS)
def test_a_different_text_is_a_fail(monkeypatch, decoding):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(3, 25), t, "hi", 1, speed=100, decoding=decoding,
                      decoder_factory=Liar)
    assert not run.error and run.identical is False and run.same_as == []
    assert run.spread_pct == 0.0 and run.on_vs_today_pct > 1.0
    report = _evaluate(run, _run(language="auto"), decoding=decoding)
    assert report.passed is False
    table = lp.format_table(report)
    if decoding == EXACT:
        assert any("different from today's" in f for f in report.failures)
        assert "| NO |" in table
    else:
        assert any("farther from today's runs than they are from each other" in f
                   for f in report.failures)
        assert "| none |" in table
    assert "FAIL" in table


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


@pytest.mark.parametrize("reusable", [1, 2])
def test_a_run_that_could_reuse_and_reused_nothing_is_a_fail(reusable):
    report = _evaluate(_run(), _run(language="auto", reusable=reusable, reused=0, redecoded=0,
                                    fallback="other_language"))
    assert report.passed is False
    assert any("used no background piece" in f and "a auto #1" in f for f in report.failures)


def test_a_set_where_nothing_could_be_reused_is_a_fail():
    """An English clip, or one whose chunks settle only near key-up, decodes nothing early that
    key-up can use: it shows nothing about reuse, and a set of only those passes nothing."""
    report = _evaluate(_run(hindi=False, reusable=0, reused=0, redecoded=0,
                            fallback="other_language"),
                       _run(language="auto", hindi=False, reusable=0, reused=0, redecoded=0))
    assert report.passed is False
    assert report.failures == [(
        "no run had a Hindi chunk that settled 5 s of playback before key-up: the set shows "
        "nothing about reuse (use longer clips with longer pauses)")]


def test_a_run_with_nothing_reusable_needs_no_reuse_and_does_not_count():
    """Review round 2, S2: a run is held to reuse only when a chunk of it could have been reused
    (`reusable`), not for being Hindi and split."""
    nothing = {"chunks": 2, "reusable": 0, "reused": 0, "redecoded": 0}
    report = _evaluate(_run(), _run(language="auto"), _run(clip="late", **nothing))
    assert report.passed is True and report.summary()["reusable_runs"] == 2
    assert not _evaluate(_run(**nothing), _run(language="auto", **nothing)).passed


def test_real_speech_is_required():
    report = _evaluate(_run(real=False), _run(language="auto", real=False))
    assert report.passed is False and any("real speech" in f for f in report.failures)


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
    """A shuffled list `sorted` takes at least `ms` to sort on this machine, and how long."""
    n = 1_000_000
    while True:
        items = list(range(n))
        random.Random(7).shuffle(items)
        t0 = time.perf_counter()
        sorted(items)
        took = (time.perf_counter() - t0) * 1000
        if took >= ms or n >= 8_000_000:
            return items, took
        n = int(n * max(1.5, 1.2 * ms / max(took, 1.0)))


def test_the_ticker_catches_a_background_decode_that_holds_the_gil(monkeypatch):
    install_vad(monkeypatch)
    items, took = _gil_hold(300)
    t = GilHolder(items, odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(5, 30), t, "hi", 1, real=True, speed=20,
                      decoder_factory=_fast)
    assert not run.error and run.background >= 1
    assert run.max_stall_ms >= 0.5 * took             # the hold, seen from the ticker
    assert run.max_stall_ms > max(lp.DEFAULT_MAX_STALL_MS, 2 * run.baseline_stall_ms)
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
                      decoding=EXACT, decoder_factory=_fast)
    assert not run.error and run.language == "auto" and run.hindi and run.chunks >= 2
    assert run.baseline_stall_ms > 0 and run.max_stall_ms > 0
    assert run.background >= run.reused >= 1 and run.redecoded == run.reused
    assert run.plan_ms_total >= run.plan_ms_max >= 0
    assert run.reusable >= 1 and run.abort_cut is True and run.abort_mismatches == 0
    assert run.today_runs == lp.TODAY_RUNS and run.same_as == [1, 2, 3] and not run.failed
    # Every decode of the run: today's three, the background's, key-up's, the re-decodes and the
    # three of the check after an abort but the one it stopped.
    assert run.decodes >= 3 * run.chunks + run.background + run.redecoded + 2
    assert run.sampled is None


def test_the_check_after_an_abort_runs_only_under_deterministic_decoding(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(5, 30), t, "hi", 1, speed=100, max_stall_ms=BUSY_MACHINE_MS,
                      decoder_factory=_idle)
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
                      max_stall_ms=BUSY_MACHINE_MS, decoder_factory=_fast)
    assert not run.error and run.identical and run.hindi and run.chunks == 2
    assert run.reusable == 0 and run.reused == 0
    report = _evaluate(run, _run(), _run(language="auto"), max_stall_ms=BUSY_MACHINE_MS)
    assert report.passed is True, report.failures
    assert not any("used no background piece" in f for f in report.failures)


def test_reusable_counts_hindi_chunks_settled_before_the_margin(monkeypatch):
    install_vad(monkeypatch)
    audio = _speech(8.0, 2.0, 7.0, 2.5, 6.0, 3.0, 9.0)   # pauses past the merge gap
    final = get_chunks(audio, SR)
    assert len(final) == 4

    def count(t, margin_s=0.0, start_after_s=0.0, language="hi"):
        return lp.reusable_chunks(t, audio, language, final, margin_s=margin_s,
                                  start_after_s=start_after_s)

    hindi = PieceTranscriber(odd=False, hindi_share=1.0)
    assert count(hindi) == 3                         # the last chunk runs to key-up
    assert count(hindi, margin_s=11.0) == 2          # the third settled under 11 s before it
    assert count(hindi, margin_s=11.0, start_after_s=30.0) == 0   # nothing had started yet
    assert count(hindi, margin_s=len(audio) / SR) == 0
    # Key-up detects English in every chunk: the background's Hindi pieces fit none of them.
    assert count(PieceTranscriber(odd=False, hindi_share=0.0), language="auto") == 0
    # One language for every chunk: no detection needed, every settled chunk counts.
    configured = PieceTranscriber(chunk_language="configured", odd=False, hindi_share=0.0)
    assert count(configured) == 3 and configured.detections == 0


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
                      decoding=EXACT, decoder_factory=_idle)
    assert not run.error and run.identical and run.background == 0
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
                      decoding=EXACT, decoder_factory=_idle)
    assert not run.error and run.abort_cut is False and run.abort_mismatches == 0
    report = _evaluate(run, _run(), _run(language="auto"), max_stall_ms=BUSY_MACHINE_MS,
                       decoding=EXACT)
    assert report.passed is True
    assert any("ran to the end on 1 run(s)" in n for n in report.notes)
    assert "same, not cut" in lp.format_table(report)


# ---- the text against the model's own spread (validation round 2, finding 1) ---------------------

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


def test_default_decoding_judges_the_text_against_the_spread():
    def drawn(**kw):
        return _run(same_as=[], identical=False, baseline_stable=False, spread_pct=4.0, **kw)

    near = _evaluate(drawn(on_vs_today_pct=4.5), drawn(language="auto", on_vs_today_pct=5.5))
    assert near.passed is True, near.failures              # 5.0 on average, 4.0 + 1 allowed
    far = _evaluate(drawn(on_vs_today_pct=5.5), drawn(language="auto", on_vs_today_pct=5.0))
    assert far.passed is False and far.failures == [(
        "the text with the setting on is farther from today's runs than they are from each "
        "other: 5.25% on average against 4.00%, over the 1-point margin (--spread-margin)")]
    s = far.summary()
    assert s["check"] == "spread" and s["spread_pct"] == 4.0 and s["on_vs_today_pct"] == 5.25
    assert _evaluate(drawn(on_vs_today_pct=5.5), drawn(language="auto", on_vs_today_pct=5.0),
                     spread_margin=2.0).passed is True
    # The same runs fail the exact check: under deterministic decoding they mean a bug.
    exact = _evaluate(drawn(on_vs_today_pct=4.5), drawn(language="auto", on_vs_today_pct=5.5),
                      decoding=EXACT)
    assert exact.passed is False and any("under deterministic decoding" in f
                                         for f in exact.failures)


@pytest.mark.parametrize("odd", [{"sampled": 1}, {"retries": 2}])
def test_deterministic_decoding_fails_a_run_that_sampled_or_retried(odd):
    report = _evaluate(_run(), _run(language="auto", **odd), decoding=EXACT)
    assert report.passed is False
    assert any("was not repeatable" in f and "a auto #1" in f for f in report.failures)
    assert _evaluate(_run(), _run(language="auto", **odd)).passed is True


def test_a_sampling_model_passes_against_the_spread_and_fails_the_exact_check(monkeypatch,
                                                                              tmp_path, capsys):
    """The validator's finding on both backends: with the default decoding today's own runs
    differ, so the text with the setting on is judged against that spread, not for equality."""
    install_vad(monkeypatch)
    made, real = _clip_folders(tmp_path)
    out = tmp_path / "spread.json"
    assert _main(made, real, out, transcriber=Sampler(odd=False, hindi_share=1.0)) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    for r in report["runs"]:
        assert not r["error"] and not r["baseline_stable"] and r["same_as"] == [1]
        assert 0 < r["on_vs_today_pct"] < r["spread_pct"] and r["on_vs_nearest_pct"] == 0.0
        assert r["sampled"] >= 1 and r["decodes"] > r["sampled"] and r["abort_cut"] is None
    s = report["summary"]
    assert s["passed"] and s["sampled"] >= 4 and s["on_vs_today_pct"] < s["spread_pct"]
    assert "decodes fell back to sampling" in capsys.readouterr().out

    exact = tmp_path / "exact.json"
    assert _main(made, real, exact, "--decoding", EXACT,
                 transcriber=Sampler(odd=False, hindi_share=1.0)) == 1
    failures = json.loads(exact.read_text(encoding="utf-8"))["failures"]
    assert any("two transcripts" in f for f in failures)
    assert any("was not repeatable" in f for f in failures)


# ---- every one of today's runs, a background decode that raised, reuse over the set --------------

def test_the_text_is_compared_with_every_one_of_todays_runs(monkeypatch):
    """Validation round 2, finding 4: the run with the setting on may be the same draw as any of
    today's runs, not only the first."""
    install_vad(monkeypatch)
    t = Sampler(endings=("आज", "कल", "कल"), odd=False, hindi_share=1.0)
    run = lp.run_clip("c", dictation(9, 30), t, "hi", 1, speed=30, reuse_margin_s=FAST_MARGIN,
                      max_stall_ms=BUSY_MACHINE_MS, today_runs=2, decoder_factory=_fast)
    assert not run.error and run.today_runs == 2 and not run.baseline_stable
    assert run.same_as == [2] and run.identical is True
    assert run.on_vs_nearest_pct == 0.0 and run.on_vs_today_pct == pytest.approx(
        run.spread_pct / 2, abs=0.01)
    assert "| #2 |" in lp.format_table(lp.Report(runs=[run]))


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
                      max_stall_ms=BUSY_MACHINE_MS, decoder_factory=_fast)
    assert not run.error and run.failed is True and run.identical and run.reused == 0
    report = _evaluate(run, _run(), _run(language="auto"), max_stall_ms=BUSY_MACHINE_MS)
    assert report.passed is False
    assert any("had a background decode that raised" in f and "c hi #1" in f
               for f in report.failures)
    assert report.summary()["failed"] == 1 and "| YES |" in lp.format_table(report)
    assert "failed 1: FAIL" in lp.format_table(report)


def test_reuse_is_judged_over_the_set():
    """Validation round 2, finding 5: a guard can rightly keep a piece from being used (it did
    on a joined clip with noise, on a real model), so reuse is judged over the set, and the runs
    that could reuse and did not are listed with their reasons."""
    guarded = _run(clip="noisy", reused=0, redecoded=0, fallback="guard")
    report = _evaluate(_run(), _run(language="auto"), _run(repeat=2), guarded)
    assert report.passed is True, report.failures
    assert any("1 of 4 runs that could reuse a piece used none" in n
               and "noisy hi #1 (guard)" in n for n in report.notes)
    s = report.summary()
    assert s["reuse_share"] == 0.75 and s["reused_chunk_share"] == 0.75
    assert s["unused_where_reusable"] == {"guard": 1}
    other = _run(clip="b", reused=0, redecoded=0, fallback="other_language")
    rare = _evaluate(_run(), _run(language="auto"), guarded, other)
    assert rare.passed is False
    assert any("2 of 4 runs that could reuse a piece used no background piece" in f
               and "noisy hi #1 (guard)" in f and "b hi #1 (other_language)" in f
               for f in rare.failures)
    assert _evaluate(_run(), _run(language="auto"), guarded, other,
                     min_reuse_share=0.5).passed is True


# ---- a run on a server with no screen (findings 6 and 7, and the whisper.cpp run) ----------------

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent / "scripts"

HEADLESS = """
import sys, threading
sys.modules["pynput"] = None          # any import of the key listener now fails
sys.path[:0] = [{tests!r}, {scripts!r}]
import faster_whisper.vad
from live_fakes import EnergyVad, PieceTranscriber, dictation
from sayso.live import LiveDecoder
from sayso.stt import chunking
import live_parity as lp

vad = EnergyVad()
faster_whisper.vad.get_vad_model = lambda: vad
warm = threading.Event()
warm.set()
chunking._VAD_WARM = warm
clips = {clips!r}
lp.write_clip(clips + "/c.wav", dictation(1, 30))
assert len(lp.load_clip(clips + "/c.wav")) == 30 * 16000
assert lp.load_settings(["stt.beam_size=1"]).stt.beam_size == 1
t, settings = lp.build_transcriber(["stt.backend=whisper"], decoding="deterministic")
assert settings["backend"] == "whisper" and t.beam_size == 1
code = lp.main([clips, "--real", clips, "--speed", "30", "--repeats", "1", "--max-stall-ms",
                "2000", "--reuse-margin-s", "0.2"],
               transcriber=PieceTranscriber(odd=False, hindi_share=1.0),
               decoder_factory=lambda t: LiveDecoder(t, plan_every_s=0.002, start_after_s=0.0,
                                                     low_priority=lambda: None))
assert "sayso.cli" not in sys.modules and sys.modules["pynput"] is None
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


@pytest.mark.parametrize("flags", [
    ["--today-runs", "1"], ["--spread-margin", "-0.5"], ["--min-reuse-share", "1.5"],
    ["--min-reuse-share", "-0.1"], ["--decoding", "greedy"], ["--ggml", "{tmp}/missing.bin"],
])
def test_flags_out_of_range_are_refused(tmp_path, flags):
    _write_wav(tmp_path / "c.wav", dictation(9, 1))
    flags = [f.format(tmp=tmp_path) for f in flags]
    with pytest.raises(SystemExit) as stop:
        lp.main([str(tmp_path), *flags], transcriber=PieceTranscriber())
    assert stop.value.code == 2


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
