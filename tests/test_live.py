"""Transcribe while talking (sayso/live.py): pieces decoded during the recording are used at key-up
only where they match exactly, the text never changes, and the audio and key threads never wait on
the background work. Fake model and fake voice detector only (tests/live_fakes.py)."""
import dataclasses
import statistics
import threading
import time

import numpy as np
import pytest
from fakes import FakeHistory, FakeInjector, FakeRefiner, FakeSounds, FakeTranscriber
from live_fakes import (
    PROMPT,
    SR,
    GrowingRecording,
    PieceTranscriber,
    dictation,
    install_vad,
)

from sayso import live as live_mod
from sayso.config import Config, load_config
from sayso.live import (
    BOUNDARY_MOVED,
    GUARD,
    LANGUAGE_SWITCH,
    NOT_CHUNKED,
    LiveDecoder,
    LiveTake,
    audio_digest,
    lower_thread_priority,
    make_live,
)
from sayso.recorder import Recorder
from sayso.session import Session
from sayso.stt import chunking
from sayso.stt.chunking import Chunk, _settled, get_chunks, settled_chunks
from sayso.stt.whisper_local import Piece

BLOCK = SR // 10    # 100 ms, fed by the tests as a device would


def _decoder(t, **kw):
    kw.setdefault("low_priority", lambda: None)
    return LiveDecoder(t, **kw)


def _manual_take(t, language="hi", **kw):
    """A take whose background work the test runs by hand (`LiveDecoder._step`), no thread."""
    dec = _decoder(t, **kw)
    rec = GrowingRecording()
    take = LiveTake(dec, rec.blocks_since, language, t.initial_prompt, rec.take, [],
                    t.live_language(language))
    return dec, rec, take


def _plain(t, audio, language):
    tr = t.transcribe(audio, SR, language)
    return tr, t.last_reason


def _simulate(t, audio, language, rng, *, plan_every_s=0.1, work=0.5):
    """Grow the recording 250 ms at a time; after each, the background gets a random share of
    steps (a slow or a fast machine). Then key-up."""
    dec, rec, take = _manual_take(t, language, plan_every_s=plan_every_s)
    step = SR // 4
    for i in range(0, len(audio), step):
        rec.add(audio[i:i + step])
        while rng.random() < work:
            if not dec._step(take):
                break
    tr, stats = take.finish(audio, SR, t)
    return tr, t.last_reason, stats


# ---- which chunks are settled ----------------------------------------------------------------

def _span(a, b):
    return {"start": int(a * SR), "end": int(b * SR)}


def test_a_chunk_followed_by_a_closed_span_is_settled():
    spans = [_span(0, 10), _span(30, 32)]   # 20 s apart: two chunks, the second one closed
    assert _settled(spans, int(34 * SR), SR) == [Chunk(0, 10 * SR)]


def test_a_chunk_is_not_settled_while_the_span_after_it_could_still_merge():
    # 1 s gap, the next span still open: whether it merges depends on where it ends.
    spans = [_span(0, 20), _span(21, 26)]
    assert _settled(spans, int(26 * SR), SR) == []


def test_a_far_span_settles_the_chunk_before_it_even_while_open():
    spans = [_span(0, 10), _span(12, 14)]
    assert _settled(spans, int(14 * SR), SR) == [Chunk(0, 10 * SR)]


def test_the_last_chunk_settles_only_after_a_long_enough_quiet():
    spans = [_span(0, 10)]
    assert _settled(spans, int(11.5 * SR), SR) == []
    assert _settled(spans, int(12.1 * SR), SR) == [Chunk(0, 10 * SR)]


def test_an_open_last_span_is_never_settled():
    assert _settled([_span(0, 30)], int(30 * SR), SR) == []


def test_settled_chunks_are_always_final_chunks_with_a_steady_voice_detector(monkeypatch):
    """The prediction itself, on the real post-processing of the voice detector: with speech
    probabilities that depend only on the audio so far, every chunk called settled on any prefix
    is one of the chunks of the whole clip."""
    install_vad(monkeypatch)
    predicted = 0
    for seed in range(30):
        audio = dictation(seed, 50)
        final = set(get_chunks(audio, SR))
        for end in range(5 * SR + seed * 512, len(audio), SR // 2):
            for chunk in settled_chunks(audio[:end], SR):
                assert chunk in final, (seed, end / SR, chunk)
                predicted += 1
    assert predicted > 100


def test_get_chunks_still_merges_the_spans_it_is_given(monkeypatch):
    monkeypatch.setattr(chunking, "speech_spans", lambda a, sr: [_span(0, 5), _span(5.5, 9)])
    assert get_chunks(np.zeros(10 * SR, dtype=np.float32), SR) == [Chunk(0, 9 * SR)]


# ---- the reuse path never changes the text ---------------------------------------------------

@pytest.mark.parametrize("language,chunk_language,jitter", [
    ("hi", "auto", 0.0), ("auto", "auto", 0.0), ("hi", "configured", 0.0), ("hi", "auto", 0.03)])
def test_reuse_gives_exactly_the_full_path_text(monkeypatch, language, chunk_language, jitter):
    """The property: for any dictation, any timing of the background work, and a voice detector
    that may change its mind as the recording grows, the transcript at key-up is identical,
    field for field, to the full decode of the same clip by the same model."""
    install_vad(monkeypatch, jitter=jitter)
    outcomes = []
    for seed in range(25):
        rng = np.random.default_rng(1000 + seed)
        audio = dictation(seed, float(rng.uniform(21, 70)))
        t = PieceTranscriber(chunk_language=chunk_language)
        want, want_reason = _plain(t, audio, language)
        got, got_reason, stats = _simulate(t, audio, language, rng, work=float(rng.uniform(0.2, 0.9)))
        assert got == want, seed
        assert got.text.encode("utf-8") == want.text.encode("utf-8")
        assert got_reason == want_reason
        outcomes.append(stats)
    # Not vacuous: background pieces were really decoded, and really used or really refused.
    assert any(s.background for s in outcomes)
    if jitter:
        assert any(s.fallback == BOUNDARY_MOVED for s in outcomes)
    else:
        assert any(s.reused and not s.fallback for s in outcomes)
        assert any(s.fallback == GUARD for s in outcomes)


def test_reuse_saves_decodes_at_key_up(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(3, 60)
    dec, rec, take = _manual_take(t)
    for i in range(0, len(audio), SR // 4):
        rec.add(audio[i:i + SR // 4])
        while dec._step(take):
            pass
    t.decodes.clear()
    got, stats = take.finish(audio, SR, t)
    finals = len(get_chunks(audio, SR))
    assert stats.fallback == "" and stats.reused >= 1
    assert stats.decoded == finals - stats.reused == len(t.decodes)
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")


def _prefilled(t, audio, language="hi", upto=None):
    """A take whose background already holds the true decode of the final chunks [:upto]."""
    dec, rec, take = _manual_take(t, language)
    chunks = get_chunks(audio, SR)
    for c in chunks[:upto if upto is not None else len(chunks) - 1]:
        lang = t.piece_language(audio[c.start:c.end], language)
        piece = t.decode_piece(audio[c.start:c.end], lang, t.initial_prompt)
        take.cache.background[(c.start, c.end)] = (audio_digest(audio[c.start:c.end]), lang, piece)
        take.background += 1
    return take, chunks


def test_a_moved_boundary_falls_back_to_the_full_decode(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(5, 50)
    take, chunks = _prefilled(t, audio)
    c = chunks[0]
    entry = take.cache.background.pop((c.start, c.end))
    take.cache.background[(c.start, c.end - 512)] = entry   # the split moved
    want = PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    t.decodes.clear()
    got, stats = take.finish(audio, SR, t)
    assert got == want and stats.fallback == BOUNDARY_MOVED and stats.reused == 0
    assert len(t.decodes) == len(chunks) == stats.decoded


def test_a_guard_flag_on_a_background_piece_falls_back(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(6, 50)
    take, chunks = _prefilled(t, audio)
    key = (chunks[0].start, chunks[0].end)
    digest, lang, piece = take.cache.background[key]
    # A background piece the echo guard flagged: never trusted at key-up.
    take.cache.background[key] = (digest, lang, dataclasses.replace(piece, echoed=True))
    want = PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    got, stats = take.finish(audio, SR, t)
    assert got == want and stats.fallback == GUARD and stats.reused == 0


def test_a_guard_on_the_joined_text_redecodes_the_background_pieces_only(monkeypatch):
    install_vad(monkeypatch)

    class ForeignTail(PieceTranscriber):
        def _decode(self, audio16, **kw):
            segs, lang = super()._decode(audio16, **kw)
            return segs + [dataclasses.replace(segs[-1], text="привет")], lang

    t = ForeignTail(odd=False)
    audio = dictation(7, 60)
    take, chunks = _prefilled(t, audio)
    assert take.cache.background
    want = ForeignTail(odd=False).transcribe(audio, SR, "hi")
    assert want.foreign_dropped   # the joined text did trip a guard
    t.decodes.clear()
    got, stats = take.finish(audio, SR, t)
    assert got == want and stats.fallback == GUARD and stats.reused == 0
    # The first pass decoded the last chunk; the fallback decoded only the background ones again.
    assert len(t.decodes) == stats.decoded == len(chunks)


def test_a_language_switch_next_to_a_background_piece_falls_back(monkeypatch):
    install_vad(monkeypatch)

    class Alternating(PieceTranscriber):
        def _language_probs(self, audio16, vad_filter=False):
            first = float(audio16[0]) > 0   # a stable, audio-only coin
            return {"hi": 0.9, "en": 0.1} if first else {"hi": 0.1, "en": 0.9}

    for seed in range(20):
        t = Alternating(odd=False)
        audio = dictation(seed, 60)
        chunks = get_chunks(audio, SR)
        langs = [t._detect_hi_or_en(audio[c.start:c.end]) for c in chunks]
        if len(set(langs[-2:])) == 2:
            break
    else:
        pytest.skip("no clip with a language change at the last boundary")
    take, _ = _prefilled(t, audio)
    want = Alternating(odd=False).transcribe(audio, SR, "hi")
    got, stats = take.finish(audio, SR, t)
    assert got == want and stats.fallback == LANGUAGE_SWITCH and stats.reused == 0


def test_a_piece_decoded_as_hindi_is_used_only_when_key_up_detects_hindi(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=0.5)
    audio = dictation(22, 60)
    dec, rec, take = _manual_take(t)
    assert take.piece_language == "hi"
    for i in range(0, len(audio), SR // 4):
        rec.add(audio[i:i + SR // 4])
        while dec._step(take):
            pass
    chunks = get_chunks(audio, SR)
    detected = {(c.start, c.end): t.piece_language(audio[c.start:c.end], "hi") for c in chunks}
    assert "en" in [detected[k] for k in take.cache.background]   # a guess that will miss
    got, stats = take.finish(audio, SR, t)
    assert got == PieceTranscriber(odd=False, hindi_share=0.5).transcribe(audio, SR, "hi")
    assert all(detected[(c.start, c.end)] == "hi" for c, _, bg in take.cache.final if bg)


def test_the_background_never_runs_language_detection(monkeypatch):
    """Detection is what whisper.cpp's binding runs with the GIL held, so it is left to key-up."""
    install_vad(monkeypatch)
    background = []

    class Spy(PieceTranscriber):
        def _language_probs(self, audio16, vad_filter=False):
            background.append(threading.current_thread().name)
            return super()._language_probs(audio16, vad_filter)

    t = Spy(odd=False)
    rec = GrowingRecording()
    dec = _decoder(t, plan_every_s=0.005, start_after_s=0.0)
    take = dec.begin(rec.blocks_since, "hi")
    audio = dictation(23, 60)
    for i in range(0, len(audio), SR):
        rec.add(audio[i:i + SR])
    _wait(lambda: take.background >= 1)
    assert "sayso-live" not in background
    take.cancel()
    dec.close()


def test_a_short_clip_is_decoded_whole_as_today(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(8, 12)
    dec, rec, take = _manual_take(t)
    for i in range(0, len(audio), SR // 4):
        rec.add(audio[i:i + SR // 4])
        assert not dec._step(take)   # under the chunking threshold: nothing to decode early
    got, stats = take.finish(audio, SR, t)
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    assert stats.fallback == NOT_CHUNKED and stats.background == 0 and stats.reused == 0


def test_a_piece_is_reused_only_for_the_same_audio(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(9, 50)
    take, chunks = _prefilled(t, audio)
    c = chunks[0]
    _, lang, piece = take.cache.background[(c.start, c.end)]
    take.cache.background[(c.start, c.end)] = (b"not the same audio", lang, piece)
    got, stats = take.finish(audio, SR, t)
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    assert stats.reused == len(chunks) - 2


def test_a_different_prompt_or_language_uses_nothing(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(10, 50)
    take, _ = _prefilled(t, audio)
    take.cache.prompt = "another prompt"
    got, stats = take.finish(audio, SR, t)
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    assert stats.reused == 0 and stats.fallback == live_mod.SETTING_CHANGED


def test_the_background_stops_at_max_pieces(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(11, 110)
    dec, rec, take = _manual_take(t, max_pieces=2)
    for i in range(0, len(audio), SR // 4):
        rec.add(audio[i:i + SR // 4])
        while dec._step(take):
            pass
    assert len(get_chunks(audio, SR)) > 3
    assert take.background == 2
    got, stats = take.finish(audio, SR, t)
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi") and stats.background == 2


def test_an_empty_recording_is_nothing_to_do():
    # The background thread can look before the first block has landed.
    dec, rec, take = _manual_take(PieceTranscriber(), start_after_s=0.0)
    assert dec._step(take) is False and take.background == 0


def test_a_newer_recording_ends_the_old_take(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    dec, rec, take = _manual_take(t, start_after_s=0.0)
    rec.take = 2   # the recorder has moved on to another dictation
    rec.add(dictation(12, 30))
    assert not dec._step(take) and take.done


# ---- threads: nothing waits on the background ------------------------------------------------

class Stream:
    """A fake input stream: the test calls `feed`, as the device's audio thread would."""

    def __init__(self, callback):
        self.callback = callback

    def start(self):
        self.feed(np.zeros(160, dtype=np.float32))   # the first block lands as the device starts

    def feed(self, block):
        self.callback(block.reshape(-1, 1), len(block), None, None)

    def stop(self):
        pass

    def close(self):
        pass


def _recorder(streams):
    def factory(sr, callback):
        streams.append(Stream(callback))
        return streams[-1]
    return Recorder(SR, 120.0, stream_factory=factory, device_probe=lambda: None,
                    refresh_devices=lambda: None, audio_init=lambda: None)


def _feed_until(stream, audio, event, timeout=10.0):
    """Feed blocks until `event` is set (a background decode has started); returns the rest."""
    deadline = time.monotonic() + timeout
    i = 0
    while not event.is_set():
        assert time.monotonic() < deadline, "the background never started a decode"
        if i < len(audio):
            stream.feed(audio[i:i + BLOCK])
            i += BLOCK
        else:
            time.sleep(0.005)
    return i


def _wait(cond, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline
        time.sleep(0.002)


def test_the_audio_callback_keeps_its_timing_while_a_background_decode_is_blocked(monkeypatch):
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate)
    streams = []
    recorder = _recorder(streams)
    recorder.start()
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    take = dec.begin(recorder.blocks_since, "hi")
    assert take is not None
    audio = dictation(13, 60)
    _feed_until(streams[0], audio, t.entered)
    assert dec.busy   # the background thread is inside a decode and cannot get out
    # It holds none of the recorder's locks while it decodes.
    assert recorder._lock.acquire(blocking=False)
    recorder._lock.release()
    times = []
    more = dictation(113, 30)
    for i in range(0, len(more), BLOCK):
        t0 = time.perf_counter()
        streams[0].feed(more[i:i + BLOCK])
        times.append(time.perf_counter() - t0)
    assert len(times) == 300
    assert max(times) < 0.02 and statistics.median(times) < 0.002
    assert dec.busy
    # Esc while the decode is stuck: returns at once and throws the work away.
    t0 = time.perf_counter()
    take.cancel()
    assert time.perf_counter() - t0 < 0.05
    gate.set()
    _wait(lambda: not dec.busy)
    _wait(lambda: take.done)
    assert take.cache.background == {} and take.background == 0
    assert take._blocks == []   # its audio let go
    recorder.stop()
    dec.close()


def test_the_audio_callback_keeps_its_timing_while_a_decode_holds_the_gil_in_turns(monkeypatch):
    """A decode that runs Python (and so holds the GIL in turns) still leaves the audio callback
    on time. A C call that holds the GIL for its whole length is another matter: that is what
    `scripts/live_parity.py` measures on the real model."""
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0, busy_s=0.4)
    streams = []
    recorder = _recorder(streams)
    recorder.start()
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    dec.begin(recorder.blocks_since, "hi")
    audio = dictation(14, 60)
    _feed_until(streams[0], audio, t.entered)
    lateness = []
    period = 0.01
    next_at = time.perf_counter()
    more = dictation(114, 6)
    for i in range(0, len(more), BLOCK):
        next_at += period
        delay = next_at - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        lateness.append(time.perf_counter() - next_at)
        streams[0].feed(more[i:i + BLOCK])
    assert max(lateness) < 0.1
    recorder.stop()
    dec.close()


def test_begin_never_waits_for_a_decode_still_running_from_the_last_take(monkeypatch):
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate)
    streams = []
    recorder = _recorder(streams)
    recorder.start()
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    old = dec.begin(recorder.blocks_since, "hi")
    _feed_until(streams[0], dictation(15, 60), t.entered)
    recorder.stop()
    old.cancel()
    recorder.start()
    t0 = time.perf_counter()
    new = dec.begin(recorder.blocks_since, "hi")
    assert time.perf_counter() - t0 < 0.05 and new is not None and dec.busy
    gate.set()
    recorder.stop()
    new.cancel()
    dec.close()


def test_finish_waits_for_the_piece_being_decoded_and_uses_it(monkeypatch):
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate)
    streams = []
    recorder = _recorder(streams)
    recorder.start()
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    take = dec.begin(recorder.blocks_since, "hi")
    audio = dictation(16, 45)
    fed = _feed_until(streams[0], audio, t.entered)
    for i in range(fed, len(audio), BLOCK):
        streams[0].feed(audio[i:i + BLOCK])
    full = recorder.stop()
    threading.Timer(0.15, gate.set).start()
    got, stats = take.finish(full, SR, t)
    assert stats.wait_ms >= 100 and stats.reused >= 1 and stats.fallback == ""
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(full, SR, "hi")
    dec.close()


def test_a_decode_that_outlives_the_key_up_wait_is_not_written_into_the_cache(monkeypatch):
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate)
    rec = GrowingRecording()
    dec = _decoder(t, plan_every_s=0.005, start_after_s=0.0, finish_wait_s=0.05)
    take = dec.begin(rec.blocks_since, "hi")
    audio = dictation(24, 50)
    for i in range(0, len(audio), SR):
        rec.add(audio[i:i + SR])
    assert t.entered.wait(10.0)
    done = []
    worker = threading.Thread(target=lambda: done.append(take.finish(audio, SR, t)))
    worker.start()
    _wait(lambda: take.sealed)
    gate.set()   # the stuck decode now finishes, while key-up is already transcribing
    worker.join(10.0)
    got, stats = done[0]
    assert stats.background == 0 and stats.reused == 0 and take.cache.background == {}
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    dec.close()


# ---- the session -----------------------------------------------------------------------------

def _live_cfg(on=True):
    return load_config(overrides={"stt.transcribe_while_talking": on, "refine.backend": "none",
                                  "history.enabled": False})


def _session(t, recorder, live, **kw):
    parts = dict(refiner=FakeRefiner(), injector=FakeInjector(), history=FakeHistory(),
                 sounds=FakeSounds())
    parts.update(kw)
    return Session(_live_cfg(), recorder, t, live=live,
                   run_async=lambda fn: threading.Thread(target=fn, daemon=True).start(),
                   **parts), parts


def test_the_setting_is_off_by_default_and_builds_nothing_when_off():
    assert Config().stt.transcribe_while_talking is False
    assert make_live(Config(), PieceTranscriber()) is None
    on = _live_cfg()
    assert isinstance(make_live(on, PieceTranscriber()), LiveDecoder)
    assert make_live(on, FakeTranscriber()) is None   # cannot decode a piece on its own


def test_a_dictation_with_the_setting_on_pastes_the_same_text_and_records_numbers_only(
        monkeypatch):
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate)
    streams = []
    recorder = _recorder(streams)
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    s, parts = _session(t, recorder, dec)
    t0 = time.perf_counter()
    s.start_recording()
    assert time.perf_counter() - t0 < 0.2 and s.state == "RECORDING"
    audio = dictation(17, 50)
    fed = _feed_until(streams[0], audio, t.entered)
    for i in range(fed, len(audio), BLOCK):
        streams[0].feed(audio[i:i + BLOCK])
    # The key comes up while a background decode is stuck: the key handling does not wait.
    t0 = time.perf_counter()
    s.stop_recording()
    assert time.perf_counter() - t0 < 0.1
    gate.set()
    assert s.wait_idle(10.0)
    rec = parts["history"].records[-1]
    assert rec["status"] == "ok"
    full = np.concatenate([np.zeros(160, dtype=np.float32), audio])
    want = PieceTranscriber(odd=False, hindi_share=1.0).transcribe(full, SR, "hi").text
    assert rec["raw"] == want and parts["injector"].texts == [rec["refined"]]
    assert set(rec["live"]) == {"reused", "decoded", "background", "fallback", "failed"}
    assert rec["live"]["reused"] >= 1 and rec["live"]["fallback"] == ""
    assert all(isinstance(v, (int, bool)) for k, v in rec["live"].items() if k != "fallback")
    assert {"keyup_to_paste", "live_wait", "stt"} <= set(rec["latency_ms"])
    s.close()


def test_esc_throws_the_background_work_away_without_waiting(monkeypatch):
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate)
    streams = []
    recorder = _recorder(streams)
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    s, parts = _session(t, recorder, dec)
    s.start_recording()
    _feed_until(streams[0], dictation(18, 50), t.entered)
    take = s._live_take
    t0 = time.perf_counter()
    s.cancel()
    assert time.perf_counter() - t0 < 0.1
    assert s.state == "IDLE" and s._live_take is None and take.cancelled
    assert parts["history"].records[-1]["status"] == "cancelled"
    # The next press starts at once, with the old decode still stuck.
    t0 = time.perf_counter()
    s.start_recording()
    assert time.perf_counter() - t0 < 0.2 and s.state == "RECORDING"
    gate.set()
    _wait(lambda: not dec.busy)
    assert take.cache.background == {}
    s.cancel()
    s.close()


def test_a_discarded_press_and_a_dead_press_cancel_the_take(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    streams = []
    recorder = _recorder(streams)
    dec = _decoder(t, plan_every_s=0.01)
    s, _ = _session(t, recorder, dec)
    s.start_recording()
    take = s._live_take
    s.discard()
    assert take.cancelled and s._live_take is None
    s.close()
    assert dec._closed


def test_with_the_setting_on_a_backend_that_cannot_chunk_works_as_today():
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    t.live_ready = lambda language: False   # say, whisper.cpp on the CPU
    streams = []
    recorder = _recorder(streams)
    dec = _decoder(t)
    s, parts = _session(t, recorder, dec)
    s.start_recording()
    assert s._live_take is None
    streams[0].feed(dictation(19, 3))
    s.stop_recording()
    assert s.wait_idle(5.0)
    rec = parts["history"].records[-1]
    assert rec["status"] == "ok" and "live" not in rec
    s.close()


def test_with_the_setting_on_no_audio_goes_to_disk_beyond_today(monkeypatch, tmp_path):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    streams = []
    recorder = _recorder(streams)
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    history = FakeHistory()
    s, _ = _session(t, recorder, dec, history=history)
    s.start_recording()
    audio = dictation(20, 40)
    for i in range(0, len(audio), BLOCK):
        streams[0].feed(audio[i:i + BLOCK])
    s.stop_recording()
    assert s.wait_idle(10.0)
    assert len(history.saved) == 1   # the one recording a dictation always keeps, nothing more
    s.close()


# ---- small pieces ----------------------------------------------------------------------------

def test_recorder_blocks_since_hands_out_this_takes_blocks():
    streams = []
    recorder = _recorder(streams)
    recorder.start()
    take, blocks = recorder.blocks_since(0)
    assert len(blocks) == 1
    streams[0].feed(np.ones(320, dtype=np.float32))
    take2, more = recorder.blocks_since(1)
    assert take2 == take and len(more) == 1 and len(more[0]) == 320
    recorder.stop()
    recorder.start()
    take3, _ = recorder.blocks_since(0)
    assert take3 != take
    recorder.stop()


def test_lower_thread_priority_never_raises():
    errors = []

    def run():
        try:
            lower_thread_priority()
        except Exception as e:
            errors.append(e)

    th = threading.Thread(target=run)
    th.start()
    th.join()
    assert errors == []


def test_the_background_thread_asks_for_low_priority(monkeypatch):
    install_vad(monkeypatch)
    called = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    dec = LiveDecoder(t, low_priority=called.set)
    take = dec.begin(GrowingRecording().blocks_since, "hi")
    assert called.wait(5.0)
    take.cancel()
    dec.close()


def test_begin_refuses_what_cannot_pay_off():
    t = PieceTranscriber()
    rec = GrowingRecording()
    assert _decoder(t, sample_rate=44100).begin(rec.blocks_since, "hi") is None
    assert _decoder(t).begin(rec.blocks_since, "en") is None   # English is never chunked
    t._model = None
    assert _decoder(t).begin(rec.blocks_since, "hi") is None   # nothing loads in the background


def test_decode_piece_is_the_chunked_paths_own_per_chunk_work(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber()
    audio = dictation(21, 40)
    seen = []

    class Spy:
        def begin(self, chunks, language, prompt):
            seen.append(("begin", len(chunks), language, prompt))

        def lookup(self, chunk, piece, lang):
            return None

        def decoded(self, chunk, piece, lang, result):
            seen.append(result)
            assert lang == t.piece_language(piece, "hi")
            assert result == t.decode_piece(piece, lang, PROMPT)

    assert t.transcribe(audio, SR, "hi", reuse=Spy()) == PieceTranscriber().transcribe(audio, SR, "hi")
    assert seen[0] == ("begin", len(get_chunks(audio, SR)), "hi", PROMPT)
    assert all(isinstance(p, Piece) for p in seen[1:])
