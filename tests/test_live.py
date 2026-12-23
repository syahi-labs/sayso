"""Transcribe while talking (sayso/live.py): pieces decoded during the recording are used at key-up
only where they match exactly, the text never changes, a fallback never costs more key-up work
than the setting off, and the audio and key threads never wait on the background work. Fake model
and fake voice detector (tests/live_fakes.py), apart from one `slow` test on the silero model that
ships inside faster-whisper."""
import dataclasses
import gc
import itertools
import statistics
import threading
import time
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from fakes import (
    FakeHistory,
    FakeInjector,
    FakeLater,
    FakeRecorder,
    FakeRefiner,
    FakeSounds,
    FakeTranscriber,
)
from faster_whisper.vad import SileroVADModel
from live_fakes import (
    PROMPT,
    SR,
    GrowingRecording,
    PieceTranscriber,
    dictation,
    install_vad,
)

from sayso import live as live_mod
from sayso import original
from sayso.config import Config, load_config
from sayso.live import (
    BOUNDARY_MOVED,
    EMPTY,
    GUARD,
    NOT_CHUNKED,
    OTHER_LANGUAGE,
    SETTING_CHANGED,
    LiveDecoder,
    LiveStats,
    LiveTake,
    audio_digest,
    decodes_pieces,
    lower_thread_priority,
    make_live,
    ruled_out_by,
)
from sayso.original import FieldView, UseOriginal
from sayso.recorder import Recorder
from sayso.session import Session
from sayso.stt import chunking
from sayso.stt import whisper_local as whisper_local_mod
from sayso.stt.base import is_prompt_echo
from sayso.stt.chunking import (
    Chunk,
    SpeechTracker,
    _settled,
    _timestamps,
    get_chunks,
    settled_chunks,
    speech_spans,
)
from sayso.stt.whisper_local import Piece
from sayso.stt.whispercpp import Seg, WhisperCppTranscriber

BLOCK = SR // 10    # 100 ms, fed by the tests as a device would
# The limit for a call that must return at once. Where a decode is running, it stays stuck until
# the test lets it go, so a call that waited for it would come back only when the decode gives up,
# after GATE_S (10 s, `live_fakes`), and fail its test. The limit only has to leave room for a
# machine that stops for a moment: GitHub's test machines do, for 0.15 s.
AT_ONCE_S = 0.5


def _decoder(t, **kw):
    kw.setdefault("low_priority", lambda: None)
    kw.setdefault("ready", lambda: True)
    return LiveDecoder(t, **kw)


def _manual_take(t, language="hi", **kw):
    """A take whose background work the test runs by hand (`LiveDecoder._step`), no thread."""
    dec = _decoder(t, **kw)
    rec = GrowingRecording()
    take = LiveTake(dec, rec.blocks_since, language, t.initial_prompt, rec.take, [])
    return dec, rec, take


def _feed_all(dec, rec, take, audio, step=SR // 4):
    """Grow the recording `step` at a time and let the background do all it can after each."""
    for i in range(0, len(audio), step):
        rec.add(audio[i:i + step])
        while dec._step(take):
            pass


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
    tr, stats = take.finish(audio, SR, t, language)
    return tr, t.last_reason, stats


def _prefilled(t, audio, language="hi", upto=None):
    """A take whose background already holds the true decode of the final chunks [:upto]: all
    but the last by default, which never settles before the key comes up."""
    _, _, take = _manual_take(t, language)
    chunks = get_chunks(audio, SR)
    for c in chunks[:upto if upto is not None else len(chunks) - 1]:
        piece_audio = audio[c.start:c.end]
        lang = t.piece_language(piece_audio, language)
        piece = t.decode_piece(piece_audio, lang, t.initial_prompt)
        take.cache.background[(c.start, c.end)] = (audio_digest(piece_audio), lang, piece)
        take.background += 1
    return take, chunks


def _reset(t):
    t.decodes.clear()
    t.detections = 0


def _costs(t, passes):
    """Key-up work so far: (decodes, language detections, voice-detection passes)."""
    return len(t.decodes), t.detections, passes.n


class VadPasses:
    """Counts whole voice-detection passes (calls of faster-whisper's `get_speech_timestamps`)."""

    def __init__(self, monkeypatch):
        import faster_whisper.vad as fv

        real = fv.get_speech_timestamps
        self.n = 0

        def counted(*args, **kwargs):
            self.n += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(fv, "get_speech_timestamps", counted)


class Scripted(PieceTranscriber):
    """Decodes a chunk whose length (in samples) is in `script` to that one text, "" for none."""

    def __init__(self, script, **kw):
        super().__init__(**kw)
        self.script = script

    def _decode(self, audio16, **kw):
        segs, language = super()._decode(audio16, **kw)
        text = self.script.get(len(audio16))
        if text is not None:
            segs = [Seg(text, 0.0, round(len(audio16) / SR, 2), -0.2, None)] if text else []
        return segs, language


def _wait(cond, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline
        time.sleep(0.002)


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


# ---- the tracker: the same voice detection, run only over the audio that is new ---------------

class StatefulSession:
    """Stands in for silero's ONNX session: each window's answer depends on the window, its 64
    samples of context and the state carried over from every window before, as silero's does.
    `rows` counts the windows it was asked about."""

    def __init__(self):
        self.rows = 0

    def run(self, _outputs, feeds):
        rows, h, c = feeds["input"], feeds["h"].copy(), feeds["c"].copy()
        self.rows += len(rows)
        out = np.empty(len(rows), dtype=np.float32)
        for i, row in enumerate(rows):
            level = (np.float32(np.abs(row[:64]).mean())
                     + np.float32(2) * np.float32(np.abs(row[64:]).mean()))
            h = (np.float32(0.9) * h + level).astype(np.float32)
            c = (c + np.float32(1)).astype(np.float32)
            out[i] = np.float32(h[0, 0, 0] % np.float32(1))
        return out, h, c


class WholePass:
    """faster-whisper's own wrapper (`SileroVADModel.__call__`) over a session: a whole pass."""
    __call__ = SileroVADModel.__call__

    def __init__(self, session):
        self.session = session


def _whole_probs(session, audio):
    return WholePass(session)(np.pad(audio, (0, 512 - len(audio) % 512))).reshape(-1)


@pytest.mark.parametrize("batch", [chunking.VAD_BATCH, 7])
def test_the_tracker_gives_the_whole_pass_probability_of_every_window(monkeypatch, batch):
    """Window for window and bit for bit on a growing recording, looked at anywhere (on a window
    edge, one sample either side, in between), with the state carried across looks and batches."""
    monkeypatch.setattr(chunking, "VAD_BATCH", batch)
    session = StatefulSession()
    audio = dictation(30, 40)
    ends = [1, 511, 512, 513, 512 * 40, 512 * 40 + 64, 512 * 41 - 1]
    rng = np.random.default_rng(3)
    while ends[-1] < len(audio):
        ends.append(min(len(audio), ends[-1] + int(rng.integers(1, 3 * SR))))
    tracker = SpeechTracker()
    for end in ends:
        got = tracker.probabilities(session, audio[:end])
        assert got.dtype == np.float32
        assert np.array_equal(got, _whole_probs(session, audio[:end])), end


def test_the_tracker_runs_the_voice_detector_once_over_each_window():
    """Review S7: a look costs the windows that are new since the last one plus the one padded
    window at the end, not a pass over the whole recording so far."""
    session = StatefulSession()
    tracker = SpeechTracker()
    audio = dictation(31, 120)
    looks = 0
    for end in range(SR, len(audio) + 1, SR):
        tracker.probabilities(session, audio[:end])
        looks += 1
    assert session.rows == len(audio) // 512 + looks
    whole_passes = sum(end // 512 + 1 for end in range(SR, len(audio) + 1, SR))
    assert session.rows * 30 < whole_passes


def test_the_tracker_finds_the_spans_and_settled_chunks_whole_passes_find(monkeypatch):
    install_vad(monkeypatch)
    for seed in range(6):
        audio = dictation(40 + seed, 70)
        tracker = SpeechTracker()
        step = int(SR * (0.37 + 0.29 * seed))
        for end in range(step, len(audio) + 1, step):
            prefix = audio[:end]
            assert tracker.spans(prefix) == speech_spans(prefix), (seed, end)
            assert tracker(prefix, SR) == settled_chunks(prefix, SR), (seed, end)
        assert not tracker._whole


def test_the_spans_follow_faster_whisper_step_for_step(monkeypatch):
    """`_timestamps` is faster-whisper's own post-processing. On any probabilities, including
    speech that runs past the 25 s cap and answers near both thresholds, it must give what
    `get_speech_timestamps` gives. After a faster-whisper upgrade this says if it still does."""
    monkeypatch.setattr(chunking, "_VAD_WARM", threading.Event())
    rng = np.random.default_rng(11)
    for _ in range(150):
        length = int(rng.integers(1, 120 * SR))
        probs = np.empty(length // 512 + 1, dtype=np.float32)
        i = 0
        while i < len(probs):
            run = int(rng.choice([rng.integers(1, 12), rng.integers(12, 120),
                                  rng.integers(120, 1500)]))
            n = min(run, len(probs) - i)
            level = float(rng.choice([0.02, 0.3, 0.36, 0.5, 0.6, 0.97]))
            probs[i:i + n] = np.clip(level + rng.normal(0, 0.04, n), 0, 1)
            i += n

        class Fixed:
            def __call__(self, padded, probs=probs):
                assert len(padded) // 512 == len(probs)
                return probs

        monkeypatch.setattr("faster_whisper.vad.get_vad_model", Fixed)
        want = speech_spans(np.zeros(length, dtype=np.float32), SR)
        assert _timestamps(probs, length, SR) == want


def test_the_tracker_falls_back_to_whole_passes_when_it_cannot_follow_the_detector(monkeypatch):
    vad = install_vad(monkeypatch)

    class Opaque:   # a voice detector with no ONNX session to feed window by window
        def __call__(self, padded):
            return vad(padded)

    monkeypatch.setattr("faster_whisper.vad.get_vad_model", Opaque)
    tracker = SpeechTracker()
    audio = dictation(42, 40)
    assert tracker(audio, SR) == settled_chunks(audio, SR) and tracker._whole


def test_the_tracker_refuses_a_recording_that_got_shorter(monkeypatch):
    install_vad(monkeypatch)
    tracker = SpeechTracker()
    audio = dictation(43, 40)
    tracker.spans(audio)
    half = audio[:len(audio) // 2]
    assert tracker.spans(half) == speech_spans(half) and tracker._whole


@pytest.mark.slow
def test_the_tracker_matches_the_silero_model_faster_whisper_ships():
    """The one check on the real voice detector (bundled with faster-whisper, nothing is
    downloaded): what a look gives is the whole pass's answer, bit for bit."""
    from faster_whisper.vad import get_vad_model

    model = get_vad_model()
    rng = np.random.default_rng(9)
    audio = dictation(44, 75)
    tracker = SpeechTracker()
    end = 0
    while end < len(audio):
        end = min(len(audio), end + int(rng.integers(SR // 3, 2 * SR)))
        got = tracker.probabilities(model.session, audio[:end])
        want = model(np.pad(audio[:end], (0, 512 - end % 512))).reshape(-1)
        assert np.array_equal(got, want), end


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
        got, got_reason, stats = _simulate(t, audio, language, rng,
                                           work=float(rng.uniform(0.2, 0.9)))
        assert got == want, seed
        assert got.text.encode("utf-8") == want.text.encode("utf-8")
        assert got_reason == want_reason
        outcomes.append(stats)
    # Not vacuous: background pieces were really decoded, and really used or really set aside.
    assert any(s.background for s in outcomes)
    assert any(s.reused for s in outcomes)
    if jitter:
        assert any(s.fallback == BOUNDARY_MOVED for s in outcomes)
    else:
        assert any(s.fallback == GUARD for s in outcomes)


def test_reuse_saves_decodes_at_key_up(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(3, 60)
    dec, rec, take = _manual_take(t)
    _feed_all(dec, rec, take, audio)
    t.decodes.clear()
    got, stats = take.finish(audio, SR, t, "hi")
    finals = len(get_chunks(audio, SR))
    assert stats.fallback == "" and stats.reused >= 1 and stats.chunks == finals
    assert stats.decoded == finals - stats.reused == len(t.decodes)
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")


def test_a_moved_boundary_costs_only_that_piece(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(5, 60)
    take, chunks = _prefilled(t, audio)
    assert len(chunks) >= 3
    c = chunks[0]
    entry = take.cache.background.pop((c.start, c.end))
    take.cache.background[(c.start, c.end - 512)] = entry   # the split moved
    want = PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    _reset(t)
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == want and stats.fallback == BOUNDARY_MOVED
    assert stats.reused == len(chunks) - 2 and stats.decoded == len(t.decodes) == 2


def test_a_piece_is_reused_only_for_the_same_audio(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(9, 60)
    take, chunks = _prefilled(t, audio)
    c = chunks[0]
    _, lang, piece = take.cache.background[(c.start, c.end)]
    take.cache.background[(c.start, c.end)] = (b"not the same audio", lang, piece)
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    assert stats.reused == len(chunks) - 2 and stats.fallback == BOUNDARY_MOVED


# ---- guards (review S2): a flagged background piece costs that piece, nothing more ------------

@pytest.mark.parametrize("flag", ["echoed", "collapsed", "edge_dropped", "foreign"])
def test_a_flagged_background_piece_is_decoded_again_on_its_own(monkeypatch, flag):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(6, 60)
    take, chunks = _prefilled(t, audio)
    assert len(chunks) >= 3
    key = (chunks[0].start, chunks[0].end)
    digest, lang, piece = take.cache.background[key]
    if flag == "foreign":
        piece = dataclasses.replace(piece, text=piece.text + " привет")
    else:
        piece = dataclasses.replace(piece, **{flag: 1 if flag == "edge_dropped" else True})
    take.cache.background[key] = (digest, lang, piece)
    want = PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    _reset(t)
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == want and stats.fallback == GUARD
    # Only the flagged chunk and the last one (never decoded early) are decoded at key-up.
    assert stats.reused == len(chunks) - 2 and stats.decoded == len(t.decodes) == 2


@pytest.mark.parametrize("text", ["", " "])
def test_a_background_piece_without_text_is_decoded_again_at_key_up(monkeypatch, text):
    """A piece whose decode ended without text. Used as it is, any words key-up would find in
    that chunk would be missing from the text; key-up has the chunk's audio, so it decodes that
    chunk itself and says why."""
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(6, 60)
    take, chunks = _prefilled(t, audio)
    assert len(chunks) >= 3
    key = (chunks[0].start, chunks[0].end)
    digest, lang, piece = take.cache.background[key]
    assert piece.text.strip()
    take.cache.background[key] = (digest, lang, dataclasses.replace(piece, segs=(), text=text))
    want = PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    _reset(t)
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == want and stats.fallback == EMPTY
    # Only the empty chunk and the last one (never decoded early) are decoded at key-up.
    assert stats.reused == len(chunks) - 2 and stats.decoded == len(t.decodes) == 2


@pytest.mark.parametrize("mess", ["doubled", "foreign"])
def test_a_guard_on_a_piece_decoded_at_key_up_is_handled_as_today(monkeypatch, mess):
    """Whisper's leftovers on the last chunk, which is always decoded at key-up (a doubled block,
    a word in a third script): the guards act on it as today, and nothing else is decoded."""
    install_vad(monkeypatch)
    audio = dictation(31, 60)
    chunks = get_chunks(audio, SR)
    said = "कृपया आज रिपोर्ट भेज दीजिए"
    script = {chunks[-1].end - chunks[-1].start:
              f"{said} {said}" if mess == "doubled" else f"{said} привет"}
    want = Scripted(script, odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    assert want.text and (want.repeat_collapsed if mess == "doubled" else want.foreign_dropped)
    t = Scripted(script, odd=False, hindi_share=1.0)
    take, _ = _prefilled(t, audio)
    _reset(t)
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == want and stats.fallback == ""
    assert stats.reused == len(chunks) - 1 and stats.decoded == len(t.decodes) == 1


def _echo_split_over(audio):
    """A script that makes the first three chunks say a third of the prompt each: no piece is an
    echo on its own, the joined text hands the prompt back."""
    chunks = get_chunks(audio, SR)
    lengths = [c.end - c.start for c in chunks]
    assert len(chunks) >= 4 and len(set(lengths)) == len(lengths)
    words = PROMPT.split()
    thirds = [" ".join(words[:4]), " ".join(words[4:8]), " ".join(words[8:])]
    assert not any(is_prompt_echo(PROMPT, third) for third in thirds)
    return chunks, {lengths[i]: thirds[i] for i in range(3)}


def test_a_guard_on_the_joined_text_costs_no_more_than_the_setting_off(monkeypatch):
    """Review S2: when a guard blanks the joined text and background pieces gave some of it,
    only those chunks are decoded again. The voice detection, every language detection and the
    chunks already decoded at key-up are kept, so the key-up work is exactly the setting off's."""
    install_vad(monkeypatch)
    passes = VadPasses(monkeypatch)
    audio = dictation(7, 75)
    chunks, script = _echo_split_over(audio)
    off = Scripted(script, odd=False, hindi_share=1.0)
    passes.n = 0
    want = off.transcribe(audio, SR, "hi")
    assert want.text == "" and off.last_reason == "prompt_echo"
    off_costs = _costs(off, passes)
    assert off_costs == (len(chunks), len(chunks), 1)

    t = Scripted(script, odd=False, hindi_share=1.0)
    take, _ = _prefilled(t, audio)
    _reset(t)
    passes.n = 0
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == want and t.last_reason == "prompt_echo"
    assert stats.fallback == GUARD and stats.reused == 0 and stats.decoded == len(chunks)
    assert _costs(t, passes) == off_costs


def test_a_guard_that_blanks_only_key_up_text_decodes_nothing_again(monkeypatch):
    """The prompt handed back by the last chunk alone (decoded at key-up), the background pieces
    saying nothing: those are not used (`empty`), so key-up decodes their chunks, the guard
    blanks the text as today, and nothing is decoded a second time: the setting off's work."""
    install_vad(monkeypatch)
    audio = dictation(8, 60)
    chunks = get_chunks(audio, SR)
    assert len({c.end - c.start for c in chunks}) == len(chunks)
    script = {c.end - c.start: "" for c in chunks[:-1]}
    script[chunks[-1].end - chunks[-1].start] = PROMPT
    want = Scripted(script, odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    assert want.text == ""
    t = Scripted(script, odd=False, hindi_share=1.0)
    take, _ = _prefilled(t, audio)
    _reset(t)
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == want and t.last_reason == "prompt_echo"
    assert stats.fallback == EMPTY and stats.reused == 0 and len(t.decodes) == len(chunks)


# ---- languages (review S3) -------------------------------------------------------------------

def test_a_language_change_next_to_a_background_piece_keeps_it(monkeypatch):
    """Each piece is decoded on its own, with no context from its neighbours, so an English chunk
    beside a Hindi one changes nothing about either: both are used."""
    install_vad(monkeypatch)
    assert not hasattr(live_mod, "LANGUAGE_SWITCH")

    class Alternating(PieceTranscriber):
        def _language_probs(self, audio16, vad_filter=False):
            self.detections += 1
            return {"hi": 0.9, "en": 0.1} if float(audio16[0]) > 0 else {"hi": 0.1, "en": 0.9}

    for seed in range(40):
        t = Alternating(odd=False)
        audio = dictation(seed, 70)
        chunks = get_chunks(audio, SR)
        langs = [t._detect_hi_or_en(audio[c.start:c.end]) for c in chunks[:-1]]
        if len(set(langs)) == 2:
            break
    else:
        pytest.skip("no clip with both languages among the background chunks")
    take, _ = _prefilled(t, audio)
    want = Alternating(odd=False).transcribe(audio, SR, "hi")
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == want and stats.fallback == "" and stats.reused == len(chunks) - 1


def test_the_background_decodes_an_english_piece_in_english_and_key_up_uses_it(monkeypatch):
    """Issue 39: the background finds each piece's language as key-up does, so an English piece
    is decoded in English and used at key-up, not set aside and decoded again."""
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=0.5)
    audio = dictation(22, 60)
    dec, rec, take = _manual_take(t)
    _feed_all(dec, rec, take, audio)
    chunks = get_chunks(audio, SR)
    detected = {(c.start, c.end): t.piece_language(audio[c.start:c.end], "hi") for c in chunks}
    early = {key: lang for key, (_, lang, _) in take.cache.background.items()}
    assert set(early.values()) == {"hi", "en"}
    assert all(detected[key] == lang for key, lang in early.items())
    used = []
    take.cache.on_reuse = lambda chunk, language, piece: used.append(
        ((chunk.start, chunk.end), language))
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == PieceTranscriber(odd=False, hindi_share=0.5).transcribe(audio, SR, "hi")
    assert sorted(used) == sorted(early.items()) and stats.fallback == ""
    assert stats.reused == len(early) == len(chunks) - 1


def test_a_piece_decoded_in_another_language_than_key_up_picks_is_set_aside(monkeypatch):
    """Where the background's language and key-up's differ (on whisper.cpp, a third language
    ranked first, which the background decodes as Hindi), the piece is not used: its chunk is
    decoded at key-up in key-up's language, and the text is today's."""
    install_vad(monkeypatch)

    class HindiGuess(PieceTranscriber):
        def _live_detect(self, piece, abort=None):
            return "hi"

    t = HindiGuess(odd=False, hindi_share=0.5)
    audio = dictation(22, 60)
    dec, rec, take = _manual_take(t)
    _feed_all(dec, rec, take, audio)
    chunks = get_chunks(audio, SR)
    detected = {(c.start, c.end): t.piece_language(audio[c.start:c.end], "hi") for c in chunks}
    assert "en" in [detected[k] for k in take.cache.background]   # a guess that will miss
    used = []
    take.cache.on_reuse = lambda chunk, language, piece: used.append((chunk, language))
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == PieceTranscriber(odd=False, hindi_share=0.5).transcribe(audio, SR, "hi")
    assert used and all(detected[(c.start, c.end)] == "hi" == lang for c, lang in used)
    assert stats.fallback == OTHER_LANGUAGE and stats.reused == len(used)


def test_a_pieces_language_in_the_background_is_key_ups_own_vote_on_faster_whisper():
    """faster-whisper's `detect_language` lets go of Python's GIL (measured), so the background
    takes the exact vote key-up takes. With one language set, nothing is detected."""
    t = PieceTranscriber(odd=False, hindi_share=0.5)
    pieces = [dictation(seed, 8) for seed in range(20)]
    background = [t.live_piece_language(p, "hi") for p in pieces]
    assert set(background) == {"hi", "en"}
    assert background == [t.piece_language(p, "hi") for p in pieces]
    configured = PieceTranscriber(chunk_language="configured", hindi_share=0.0)
    assert configured.live_piece_language(pieces[0], "hi") == "hi"
    assert configured.live_piece_language(pieces[0], "auto") is None
    assert configured.detections == 0


def test_the_background_finds_a_pieces_language_then_decodes_it_in_that_language(monkeypatch):
    """Its own call (`live_piece_language`), on the background thread, before the decode; never
    key-up's (`piece_language`)."""
    install_vad(monkeypatch)
    calls = []

    class Spy(PieceTranscriber):
        def live_piece_language(self, piece, language, abort=None):
            found = super().live_piece_language(piece, language, abort)
            calls.append(("live", threading.current_thread().name, len(piece), found,
                          abort is not None))
            return found

        def piece_language(self, piece, language):
            calls.append(("key-up", threading.current_thread().name))
            return super().piece_language(piece, language)

        def decode_piece(self, piece, chunk_language, prompt, abort=None):
            if abort is not None:
                calls.append(("decode", threading.current_thread().name, len(piece),
                              chunk_language))
            return super().decode_piece(piece, chunk_language, prompt, abort)

    t = Spy(odd=False, hindi_share=0.5)
    rec = GrowingRecording()
    dec = _decoder(t, plan_every_s=0.005, start_after_s=0.0)
    take = dec.begin(rec.blocks_since, "hi")
    audio = dictation(23, 60)
    for i in range(0, len(audio), SR):
        rec.add(audio[i:i + SR])
    _wait(lambda: take.background >= 2)
    take.cancel()
    dec.close()
    background = [c for c in calls if c[1] == "sayso-live"]
    assert background and all(c[0] != "key-up" for c in background)
    pairs = [(a, b) for a, b in zip(background, background[1:]) if b[0] == "decode"]
    assert len(pairs) >= 2
    assert all(a[0] == "live" and a[4] and a[2] == b[2] and a[3] == b[3] for a, b in pairs)


def test_a_piece_whose_take_ended_while_its_language_was_found_is_not_decoded(monkeypatch):
    install_vad(monkeypatch)

    class EscDuringDetection(PieceTranscriber):
        def live_piece_language(self, piece, language, abort=None):
            found = super().live_piece_language(piece, language, abort)
            take.cancel()   # Esc, or key-up with no use for it, while the language was found
            return found

    t = EscDuringDetection(odd=False, hindi_share=1.0)
    dec, rec, take = _manual_take(t)
    rec.add(dictation(30, 60))
    assert dec._step(take) is False
    assert t.decodes == [] and take.background == 0 and not take.failed
    # Not even started: a decode started and then stopped at its first question would leave the
    # model busy for one more encoder pass (a whole decode on faster-whisper).
    assert not t.entered.is_set() and t.aborted == 0


class CppEngine:
    """whisper.cpp's engine, faked: who called what, from which thread."""
    gpu = True

    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **params):
        self.calls.append(("transcribe", threading.current_thread().name))
        return [SimpleNamespace(t0=0, t1=100, text=" कृपया आज रिपोर्ट भेज दीजिए",
                                probability=0.8)]

    def language_probs(self, audio):
        self.calls.append(("language_probs", threading.current_thread().name))
        return {"hi": 0.9, "en": 0.1}

    def top_language(self, audio, abort=None):
        self.calls.append(("top_language", threading.current_thread().name))
        return "hi"


def test_whisper_cpp_finds_a_background_pieces_language_inside_its_decode_call(monkeypatch):
    """`auto_detect_language` (the engine's `language_probs`) keeps Python's GIL through the mel
    step and an encoder pass, which would hold up the audio callback: the background thread
    never calls it. It asks the decode call for the top language (`top_language`) instead."""
    install_vad(monkeypatch)
    engine = CppEngine()
    t = WhisperCppTranscriber("medium-q5_0", PROMPT, 1, model_factory=lambda *a: engine)
    t._get_model()   # loaded, as after warm-up
    rec = GrowingRecording()
    dec = _decoder(t, plan_every_s=0.005, start_after_s=0.0)
    take = dec.begin(rec.blocks_since, "hi")
    assert take is not None
    audio = dictation(23, 60)
    for i in range(0, len(audio), SR):
        rec.add(audio[i:i + SR])
    _wait(lambda: take.background >= 2)
    take.cancel()
    dec.close()
    background = [name for name, thread in engine.calls if thread == "sayso-live"]
    assert "top_language" in background and "transcribe" in background
    assert "language_probs" not in background


def test_a_background_piece_whisper_cpp_fails_part_way_is_decoded_again_at_key_up(
        monkeypatch, tmp_path):
    """whisper.cpp reports such a failure only in its return code. Used as if the decode had
    ended, the piece's first words would leave the rest of it out of the text. The background
    stops there, and key-up decodes what it did not keep: the text is the whole text."""
    from cpp_fakes import CppStandIn

    install_vad(monkeypatch)
    c = CppStandIn(monkeypatch, tmp_path)
    t = WhisperCppTranscriber("medium-q5_0", PROMPT, 1, model_factory=lambda *a: c.engine)
    audio = dictation(6, 60)
    want = t.transcribe(audio, SR, "hi")                # with the setting off; nothing fails
    assert len(get_chunks(audio, SR)) >= 4 and len(c.decodes) == len(get_chunks(audio, SR))
    c.decodes.clear()
    # The first piece the background decodes is whole; the second fails after two words.
    c.script = [(None, 0), (2, -7)]
    dec, rec, take = _manual_take(t)
    for i in range(0, len(audio), SR // 4):
        rec.add(audio[i:i + SR // 4])
        while not take.done and dec._step(take):    # as the thread: a failed take is done
            pass
    got, stats = take.finish(audio, SR, t, "hi")
    assert got.text == want.text
    chunks = len(get_chunks(audio, SR))
    assert c.decodes == [0, -7] + [0] * (chunks - 1) and stats.failed
    assert stats.background == stats.reused == 1 and stats.decoded == chunks - 1


def test_transcribe_uses_the_chunks_and_languages_reuse_already_knows(monkeypatch):
    install_vad(monkeypatch)
    passes = VadPasses(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=0.5)
    audio = dictation(35, 50)
    chunks = get_chunks(audio, SR)
    languages = {(c.start, c.end): t.piece_language(audio[c.start:c.end], "hi") for c in chunks}
    _reset(t)
    passes.n = 0

    class Known:
        def plan(self, audio16):
            return list(chunks)

        def begin(self, chunks, language, prompt):
            pass

        def chunk_language(self, chunk, detect):
            return languages[(chunk.start, chunk.end)]

        def lookup(self, chunk, audio, chunk_language):
            return None

        def decoded(self, chunk, audio, chunk_language, piece):
            pass

    got = t.transcribe(audio, SR, "hi", reuse=Known())
    assert _costs(t, passes) == (len(chunks), 0, 0)
    assert got == PieceTranscriber(odd=False, hindi_share=0.5).transcribe(audio, SR, "hi")


# ---- what the clip is at key-up --------------------------------------------------------------

def test_a_short_clip_is_decoded_whole_as_today(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(8, 12)
    dec, rec, take = _manual_take(t)
    for i in range(0, len(audio), SR // 4):
        rec.add(audio[i:i + SR // 4])
        assert not dec._step(take)   # under the chunking threshold: nothing to decode early
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    assert stats.fallback == NOT_CHUNKED and stats.background == 0 and stats.reused == 0
    assert stats.chunks == 0


def test_a_long_clip_with_no_speech_found_at_key_up_is_decoded_whole_as_today(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(36, 50)
    take, _ = _prefilled(t, audio)
    monkeypatch.setattr(whisper_local_mod, "get_chunks", lambda audio16, sr: [])
    want = PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == want and stats.fallback == NOT_CHUNKED and stats.reused == 0
    assert stats.chunks == 0 and stats.wait_ms == 0


# ---- settings of the moment (review S1) ------------------------------------------------------

def test_a_language_change_during_the_recording_uses_nothing(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(chunk_language="configured", odd=False)
    audio = dictation(10, 60)
    take, _ = _prefilled(t, audio)
    want = PieceTranscriber(chunk_language="configured", odd=False).transcribe(audio, SR, "auto")
    assert want != PieceTranscriber(chunk_language="configured", odd=False).transcribe(
        audio, SR, "hi")   # the change matters to the text
    got, stats = take.finish(audio, SR, t, "auto")
    assert got == want and stats.fallback == SETTING_CHANGED and stats.reused == 0


def test_a_prompt_change_during_the_recording_uses_nothing(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(10, 60)
    take, _ = _prefilled(t, audio)
    t.initial_prompt = "Kavya Labs, Meera Iyer: the review."
    want = PieceTranscriber(odd=False, hindi_share=1.0,
                            prompt=t.initial_prompt).transcribe(audio, SR, "hi")
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == want and stats.fallback == SETTING_CHANGED and stats.reused == 0


def test_another_transcriber_at_key_up_uses_nothing(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(10, 60)
    take, _ = _prefilled(t, audio)
    other = PieceTranscriber(odd=False, hindi_share=1.0)
    got, stats = take.finish(audio, SR, other, "hi")
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    assert stats.fallback == SETTING_CHANGED and stats.reused == 0 and len(other.decodes) > 0
    # One that cannot take pieces at all (the remote backend) is called exactly as today.
    take, _ = _prefilled(t, audio)
    plain = FakeTranscriber("hello there")
    got, stats = take.finish(audio, SR, plain, "hi")
    assert got.text == "hello there" and plain.calls == ["hi"]
    assert stats.fallback == SETTING_CHANGED


# ---- the background's own limits -------------------------------------------------------------

def test_the_background_stops_at_max_pieces(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(11, 110)
    dec, rec, take = _manual_take(t, max_pieces=2)
    _feed_all(dec, rec, take, audio)
    assert len(get_chunks(audio, SR)) > 3
    assert take.background == 2
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    assert stats.background == 2


def test_an_empty_recording_is_nothing_to_do():
    # The background thread can look before the first block has landed.
    dec, _, take = _manual_take(PieceTranscriber(), start_after_s=0.0)
    assert dec._step(take) is False and take.background == 0


def test_a_newer_recording_ends_the_old_take(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    dec, rec, take = _manual_take(t, start_after_s=0.0)
    rec.take = 2   # the recorder has moved on to another dictation
    rec.add(dictation(12, 30))
    assert not dec._step(take) and take.done


def test_the_take_keeps_the_recording_in_one_growing_copy(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    dec, rec, take = _manual_take(t, start_after_s=1000.0)   # never plans, only reads
    audio = dictation(37, 70)
    buffers = set()
    for i in range(0, len(audio), BLOCK):
        rec.add(audio[i:i + BLOCK])
        dec._step(take)
        buffers.add(id(take._audio))
    assert take._n == len(audio) and np.array_equal(take._audio[:take._n], audio)
    assert len(buffers) <= 1 + int(70 // live_mod.GROW_S) + 1


def test_the_background_reports_the_cpu_its_looks_took(monkeypatch):
    """Review S7: the planner's cost is measured per look (CPU time of the background thread),
    and only numbers reach the record."""
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    looks = []

    def planner():
        tracker = SpeechTracker()

        def look(audio, sr):
            looks.append(len(audio))
            return tracker(audio, sr)

        return look

    ticks = itertools.count(0.0, 0.007)   # every look takes 7 ms of CPU
    dec, rec, take = _manual_take(t, planner=planner, cpu_clock=lambda: next(ticks))
    audio = dictation(34, 50)
    _feed_all(dec, rec, take, audio)
    _, stats = take.finish(audio, SR, t, "hi")
    assert len(looks) > 10
    assert stats.plan_ms_max == 7 and stats.plan_ms_total == 7 * len(looks)
    rec_fields = stats.record()
    assert rec_fields["plan_ms_max"] == 7 and rec_fields["plan_ms_total"] == 7 * len(looks)


# ---- memory (review N2) ----------------------------------------------------------------------

def test_finish_lets_go_of_every_piece(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(32, 50)
    take, _ = _prefilled(t, audio)
    take.finish(audio, SR, t, "hi")
    cache = take.cache
    assert cache.background == {} and cache.fresh == {} and cache.final == []
    assert cache._clip is None and cache._languages == {}


def _gone(ref):
    gc.collect()
    return ref() is None


def test_nothing_of_a_finished_dictation_stays_in_memory(monkeypatch):
    """The background thread keeps no take, and so no piece text, once the dictation is over,
    while it waits for the next long one."""
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    rec = GrowingRecording()
    dec = _decoder(t, plan_every_s=0.005, start_after_s=0.0)
    take = dec.begin(rec.blocks_since, "hi")
    audio = dictation(33, 40)
    for i in range(0, len(audio), SR):
        rec.add(audio[i:i + SR])
    _wait(lambda: take.background >= 1)
    take.finish(audio, SR, t, "hi")
    _wait(lambda: take.done)
    ref = weakref.ref(take)
    take = None
    _wait(lambda: _gone(ref))
    assert dec._thread.is_alive()
    dec.close()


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
    assert dec.busy   # the background thread is inside a decode that is not going anywhere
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
    # Such a stop may hit a few of the calls. All the others are quick.
    assert max(times) < AT_ONCE_S and sorted(times)[-6] < 0.02
    assert statistics.median(times) < 0.002
    assert dec.busy
    # Esc while the decode is stuck: returns at once, and the decode is cut short (whisper.cpp's
    # abort callback) without the gate ever opening.
    t0 = time.perf_counter()
    take.cancel()
    assert time.perf_counter() - t0 < AT_ONCE_S
    _wait(lambda: not dec.busy)
    _wait(lambda: take.done)
    assert t.aborted == 1 and not take.failed
    assert take.cache.background == {} and take.background == 0
    assert take._n == 0 and len(take._audio) == 0   # its audio let go
    gate.set()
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
    assert max(lateness) < 0.25     # one decode takes 0.4 s
    recorder.stop()
    dec.close()


def test_begin_never_waits_for_a_decode_still_running_from_the_last_take(monkeypatch):
    install_vad(monkeypatch)
    gate = threading.Event()
    # A backend that cannot stop a decode part way (faster-whisper): the old decode runs on.
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate, abortable=False)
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
    assert time.perf_counter() - t0 < AT_ONCE_S and new is not None and dec.busy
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
    threading.Timer(0.6, gate.set).start()     # long enough to still be shut when finish gets there
    got, stats = take.finish(full, SR, t, "hi")
    assert stats.wait_ms >= 100 and stats.reused >= 1 and stats.fallback == ""
    assert not stats.wait_unused
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(full, SR, "hi")
    dec.close()


def test_finish_waits_for_an_english_piece_being_decoded_and_uses_it(monkeypatch):
    """Issue 39: key-up waits for the piece being decoded, an English one too, and uses it: the
    background decoded it in English, the language key-up detects in it."""
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=0.0, gate=gate)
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
    got, stats = take.finish(full, SR, t, "hi")
    assert stats.wait_ms >= 100 and stats.reused >= 1 and stats.fallback == ""
    assert not stats.wait_unused
    assert got == PieceTranscriber(odd=False, hindi_share=0.0).transcribe(full, SR, "hi")
    dec.close()


def _stuck_take(t, seed, **kw):
    """A take whose first background decode has started and is held at `t`'s gate."""
    rec = GrowingRecording()
    dec = _decoder(t, plan_every_s=0.005, start_after_s=0.0, **kw)
    take = dec.begin(rec.blocks_since, "hi")
    audio = dictation(seed, 50)
    for i in range(0, len(audio), SR):
        rec.add(audio[i:i + SR])
    assert t.entered.wait(10.0)
    return dec, take, audio


def test_a_decode_that_outlives_the_key_up_wait_is_not_written_into_the_cache(monkeypatch):
    install_vad(monkeypatch)
    gate = threading.Event()
    # faster-whisper: the decode cannot be stopped, so it runs on and its piece is dropped.
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate, abortable=False)
    dec, take, audio = _stuck_take(t, 24, finish_wait_s=0.05)
    done = []
    worker = threading.Thread(target=lambda: done.append(take.finish(audio, SR, t, "hi")))
    worker.start()
    _wait(lambda: take.sealed)
    gate.set()   # the stuck decode now finishes, while key-up is already transcribing
    worker.join(10.0)
    got, stats = done[0]
    assert stats.background == 0 and stats.reused == 0 and take.cache.background == {}
    assert stats.wait_unused
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    dec.close()


def test_a_decode_that_outlives_the_key_up_wait_is_cut_short(monkeypatch):
    install_vad(monkeypatch)
    gate = threading.Event()   # never opens for the background decode
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate, background_gate_only=True)
    dec, take, audio = _stuck_take(t, 24, finish_wait_s=0.05)
    got, stats = take.finish(audio, SR, t, "hi")
    assert t.aborted == 1 and stats.background == 0 and stats.reused == 0
    assert 40 <= stats.wait_ms < 2000 and stats.wait_unused
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    dec.close()


def test_key_up_cuts_short_a_decode_it_cannot_use_without_waiting(monkeypatch):
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate, background_gate_only=True)
    dec, take, audio = _stuck_take(t, 25)
    got, stats = take.finish(audio, SR, t, "auto")   # the language setting changed meanwhile
    assert stats.wait_ms == 0 and not stats.wait_unused and t.aborted == 1
    assert stats.fallback == SETTING_CHANGED and stats.reused == 0
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "auto")
    dec.close()


def test_key_up_does_not_wait_for_a_piece_that_is_not_a_final_chunk(monkeypatch):
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate, background_gate_only=True)
    wrong = Chunk(0, 5 * SR)   # a prediction key-up's own chunks will not have

    def planner():
        return lambda audio, sr: [wrong] if len(audio) > 6 * SR else []

    dec, take, audio = _stuck_take(t, 26, planner=planner)
    assert wrong not in get_chunks(audio, SR)
    got, stats = take.finish(audio, SR, t, "hi")
    assert stats.wait_ms == 0 and t.aborted == 1 and stats.reused == 0
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    dec.close()


def test_a_background_decode_that_raises_leaves_the_text_alone(monkeypatch):
    install_vad(monkeypatch)

    class Broken(PieceTranscriber):
        def decode_piece(self, piece, chunk_language, prompt, abort=None):
            if abort is not None:
                raise RuntimeError("the model fell over")
            return super().decode_piece(piece, chunk_language, prompt)

    t = Broken(odd=False, hindi_share=1.0)
    audio = dictation(27, 50)
    dec, rec, take = _manual_take(t)
    _feed_all(dec, rec, take, audio)
    assert take.failed and take.done
    got, stats = take.finish(audio, SR, t, "hi")
    assert stats.failed and stats.reused == 0
    assert got == Broken(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")


def test_a_close_that_lands_during_key_up_leaves_the_dictation_alone(monkeypatch):
    """Review round 2, S1: `LiveDecoder.close` (the engine stopping) picks the take up, lets go
    of the lock, then cancels it, and key-up can start in between. That cancel must leave the
    take to `finish`. On one thread, it lands here at the worst point: while key-up goes over
    the background pieces."""
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(5, 60)
    take, chunks = _prefilled(t, audio)
    guard_changed = live_mod.guard_changed
    landed = []

    def cancel_first(piece):
        if not landed:
            landed.append(True)
            take.cancel()
        return guard_changed(piece)

    monkeypatch.setattr(live_mod, "guard_changed", cancel_first)
    got, stats = take.finish(audio, SR, t, "hi")
    assert landed and not take.cancelled
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    assert stats.reused == len(chunks) - 1 > 0 and stats.fallback == ""


def test_a_take_cancelled_just_before_key_up_still_gives_the_full_path_text(monkeypatch):
    """The other order of the same race: the cancel lands first. Key-up then uses nothing from
    the background."""
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    audio = dictation(5, 60)
    take, chunks = _prefilled(t, audio)
    take.cancel()
    got, stats = take.finish(audio, SR, t, "hi")
    assert got == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(audio, SR, "hi")
    assert stats.reused == 0 and stats.decoded == len(chunks)


def test_close_cancels_a_take_still_recording(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    dec = _decoder(t)
    take = dec.begin(GrowingRecording().blocks_since, "hi")
    dec.close()
    assert take.cancelled and take.stopping and dec._take is None
    assert dec.begin(GrowingRecording().blocks_since, "hi") is None   # closed for good


# ---- warm-up (validator F3) ------------------------------------------------------------------

def test_no_background_work_starts_before_the_voice_detector_is_warm(monkeypatch):
    install_vad(monkeypatch)
    monkeypatch.setattr(chunking, "_VAD_WARM", threading.Event())
    t = PieceTranscriber()
    dec = LiveDecoder(t, low_priority=lambda: None)   # the app's own readiness check
    rec = GrowingRecording()
    assert dec.begin(rec.blocks_since, "hi") is None and dec._thread is None
    speech_spans(np.zeros(SR, dtype=np.float32))   # a first pass loads and runs the detector
    take = dec.begin(rec.blocks_since, "hi")
    assert take is not None
    take.cancel()
    dec.close()


# ---- the session -----------------------------------------------------------------------------

def _live_cfg(on=True, **overrides):
    return load_config(overrides={"stt.transcribe_while_talking": on, "refine.backend": "none",
                                  "history.enabled": False, **overrides})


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
    assert decodes_pieces(PieceTranscriber()) and not decodes_pieces(FakeTranscriber())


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
    assert time.perf_counter() - t0 < AT_ONCE_S and s.state == "RECORDING"
    audio = dictation(17, 50)
    fed = _feed_until(streams[0], audio, t.entered)
    for i in range(fed, len(audio), BLOCK):
        streams[0].feed(audio[i:i + BLOCK])
    # The key comes up while a background decode is stuck: the key handling does not wait.
    t0 = time.perf_counter()
    s.stop_recording()
    assert time.perf_counter() - t0 < AT_ONCE_S
    gate.set()
    assert s.wait_idle(10.0)
    rec = parts["history"].records[-1]
    assert rec["status"] == "ok"
    full = np.concatenate([np.zeros(160, dtype=np.float32), audio])
    want = PieceTranscriber(odd=False, hindi_share=1.0).transcribe(full, SR, "hi").text
    assert rec["raw"] == want and parts["injector"].texts == [rec["refined"]]
    assert set(rec["live"]) == set(LiveStats().record())
    assert set(rec["live"]) == {"reused", "decoded", "background", "chunks", "fallback",
                                "failed", "wait_unused", "plan_ms_max", "plan_ms_total"}
    assert rec["live"]["reused"] >= 1 and rec["live"]["fallback"] == ""
    assert all(isinstance(v, (int, bool)) for k, v in rec["live"].items() if k != "fallback")
    assert {"keyup_to_paste", "live_wait", "stt"} <= set(rec["latency_ms"])
    s.close()


class _PasteStillThere:
    """Use Original's look at the field: the paste is still right before the caret, where
    `FakeInjector(ends_at=40)` says each paste ends. No field is read and no key is sent."""

    def __init__(self, text: str) -> None:
        self.text, self.selected = text, []

    def capture(self):
        return "field-1"

    def caret(self, target):
        return 40

    def look(self, target, length, caret):
        return FieldView(True, 40, self.text)

    def select(self, target, start, length):
        self.selected.append((start, length))
        return True

    def still_selected(self, target, start, length):
        return (start, length) == self.selected[-1]

    def place_caret(self, target, offset):
        pass


def test_use_original_puts_back_the_words_of_a_dictation_decoded_while_talking(monkeypatch):
    """With the setting on, the paste and the words before its clean-up are kept for Use
    Original as with it off: the original is the transcript the background pieces went into,
    and it goes in place of the paste."""
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate)
    streams = []
    recorder = _recorder(streams)
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    field, later = _PasteStillThere("Hello there."), FakeLater()   # FakeRefiner's text
    s, parts = _session(t, recorder, dec, injector=FakeInjector(ends_at=40),
                        originals=UseOriginal(field, later=later))
    s.start_recording()
    audio = dictation(17, 50)
    fed = _feed_until(streams[0], audio, t.entered)
    for i in range(fed, len(audio), BLOCK):
        streams[0].feed(audio[i:i + BLOCK])
    s.stop_recording()
    gate.set()
    assert s.wait_idle(10.0)
    rec = parts["history"].records[-1]
    assert rec["status"] == "ok" and rec["live"]["reused"] >= 1
    assert parts["injector"].texts == ["Hello there."] and rec["raw"] != "Hello there."
    assert s.originals.original_of("Hello there.") == rec["raw"]
    later.run()   # the look at the field once the paste has settled
    used = s.use_original()
    assert used.outcome == original.SWAPPED and used.words == len(rec["raw"].split())
    assert parts["injector"].texts == ["Hello there.", rec["raw"]]
    assert field.selected == [(40 - len("Hello there."), len("Hello there."))]
    s.close()


def test_a_config_change_during_the_recording_gives_the_text_of_the_new_setting(monkeypatch):
    """Review S1: the language of key-up is what counts, as with the setting off."""
    install_vad(monkeypatch)
    t = PieceTranscriber(chunk_language="configured", odd=False)
    streams = []
    recorder = _recorder(streams)
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    s, parts = _session(t, recorder, dec)
    s.start_recording()
    take = s._live_take
    audio = dictation(28, 50)
    for i in range(0, len(audio), BLOCK):
        streams[0].feed(audio[i:i + BLOCK])
    _wait(lambda: take.background >= 1)   # pieces decoded in Hindi, the key-down setting
    s.cfg = _live_cfg(**{"stt.language": "auto"})   # as the app swaps the config of a session
    s.stop_recording()
    assert s.wait_idle(10.0)
    rec = parts["history"].records[-1]
    full = np.concatenate([np.zeros(160, dtype=np.float32), audio])
    want = PieceTranscriber(chunk_language="configured", odd=False).transcribe(full, SR, "auto")
    assert rec["raw"] == want.text
    assert rec["live"]["fallback"] == SETTING_CHANGED and rec["live"]["reused"] == 0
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
    assert time.perf_counter() - t0 < AT_ONCE_S
    assert s.state == "IDLE" and s._live_take is None and take.cancelled
    assert parts["history"].records[-1]["status"] == "cancelled"
    _wait(lambda: not dec.busy)   # the stuck decode was cut short, the gate still shut
    assert t.aborted == 1 and take.cache.background == {}
    # The next press starts at once.
    t0 = time.perf_counter()
    s.start_recording()
    assert time.perf_counter() - t0 < AT_ONCE_S and s.state == "RECORDING"
    gate.set()
    s.cancel()
    s.close()


class LiveRecorder(FakeRecorder):
    """`FakeRecorder` with the block reader transcribe-while-talking asks for."""

    def blocks_since(self, index):
        return 1, []


def _plain_session(t, recorder, dec, on=True):
    """A session that runs key-up on the calling thread."""
    parts = dict(refiner=FakeRefiner(), injector=FakeInjector(), history=FakeHistory(),
                 sounds=FakeSounds())
    return Session(_live_cfg(on), recorder, t, live=dec, run_async=lambda fn: fn(), **parts), parts


def _keeping_takes(dec):
    """Every take `dec.begin` hands out, in order."""
    takes = []
    begin = dec.begin

    def keep(*args, **kwargs):
        take = begin(*args, **kwargs)
        takes.append(take)
        return take

    dec.begin = keep
    return takes


@pytest.fixture
def live_session(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    dec = _decoder(t)
    takes = _keeping_takes(dec)

    def build(audio_s=1.0, ready=True, audio=None):
        if audio is None:
            audio = np.zeros(int(audio_s * SR), dtype=np.float32)
        recorder = LiveRecorder(audio, ready=ready)
        return _plain_session(t, recorder, dec) + (takes,)

    yield build
    dec.close()


def test_a_discarded_press_cancels_the_take(live_session):
    s, _, takes = live_session()
    s.start_recording()
    take = s._live_take
    assert take is takes[0]
    s.discard()
    assert take.cancelled and s._live_take is None
    s.close()
    assert s.live._closed


@pytest.mark.parametrize("end", ["cancel", "discard"])
def test_the_take_is_cancelled_even_when_the_microphone_fails_to_stop(live_session, end):
    """Esc and a discard stop the recorder before they let go of the take, as key-up does:
    when stop() raises, the take is still there for the recovery to cancel, so the
    dictation's audio and pieces never outlive it."""
    s, _, takes = live_session()
    s.start_recording()
    take = s._live_take
    assert take is takes[0]

    def stop():
        raise RuntimeError("the stream would not close")

    s.recorder.stop = stop
    getattr(s, end)()
    assert s.state == "IDLE" and s._live_take is None
    assert take.cancelled and s.live._take is None
    s.close()


def test_a_dead_press_cancels_the_take(live_session):
    """No block ever arrives: the first-block wait ends the press."""
    s, parts, takes = live_session(ready=False)
    s.start_recording()
    assert s.state == "IDLE" and s._live_take is None
    assert len(takes) == 1 and takes[0].cancelled
    assert parts["history"].records[-1]["status"] == "error"


def test_a_failure_while_recording_cancels_the_take(live_session):
    """`_guarded`'s recovery: a step after the microphone opened raises."""
    s, _, takes = live_session()

    class BadStyles:
        def mode_now(self):
            raise RuntimeError("front app")

    s.styles = BadStyles()
    s.start_recording()
    assert s.state == "IDLE" and s._live_take is None
    assert len(takes) == 1 and takes[0].cancelled


def test_a_key_up_that_cannot_start_its_worker_cancels_the_take(live_session):
    s, _, takes = live_session()
    s.start_recording()

    def cannot_schedule(fn):
        raise RuntimeError("can't start new thread")

    s.run_async = cannot_schedule
    s.stop_recording()
    assert s.state == "IDLE" and takes[0].cancelled


def test_a_press_too_short_to_transcribe_cancels_the_take(live_session):
    s, parts, takes = live_session(audio_s=0.1)
    s.start_recording()
    s.stop_recording()
    rec = parts["history"].records[-1]
    assert rec["status"] == "empty" and "live" not in rec
    assert takes[0].cancelled


def test_a_short_dictation_has_no_live_entry(live_session):
    """Review round 2, N4: under the chunking threshold the background has nothing to do, so a
    short dictation's history line is as with the setting off, as PRIVACY.md says."""
    audio = dictation(31, 3)
    s, parts, takes = live_session(audio=audio)
    s.start_recording()
    assert s._live_take is takes[0] is not None   # the take was there
    s.stop_recording()
    rec = parts["history"].records[-1]
    assert rec["status"] == "ok" and rec["raw"]
    assert rec["raw"] == PieceTranscriber(odd=False, hindi_share=1.0).transcribe(
        audio, SR, "hi").text
    assert takes[0].stopping and not takes[0].cancelled   # finished, not thrown away
    assert "live" not in rec and "live_wait" not in rec["latency_ms"]
    assert not LiveStats(fallback=NOT_CHUNKED).worked
    s.close()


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


# ---- the switch: on and off while Sayso runs -------------------------------------------------

def test_turned_on_while_sayso_runs_it_starts_with_the_next_recording(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    s, _ = _plain_session(t, LiveRecorder(np.zeros(SR, dtype=np.float32)), None, on=False)
    s.start_recording()
    s.set_transcribe_while_talking(True)
    assert s.state == "RECORDING" and s._live_take is None   # the one under way is left alone
    s.cancel()
    s.start_recording()
    assert s._live_take is not None and s.cfg.stt.transcribe_while_talking is True
    s.close()


def test_turned_off_during_a_recording_it_ends_with_that_recording(monkeypatch):
    """The recording under way keeps the early work it started with, down to the decode that was
    running at that moment. Once it is over the background thread ends, and the next recording
    starts none."""
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate)
    streams = []
    recorder = _recorder(streams)
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    s, parts = _session(t, recorder, dec)
    s.start_recording()
    take, thread = s._live_take, dec._thread
    audio = dictation(17, 50)
    fed = _feed_until(streams[0], audio, t.entered)   # a background decode is running
    s.set_transcribe_while_talking(False)
    gate.set()
    for i in range(fed, len(audio), BLOCK):
        streams[0].feed(audio[i:i + BLOCK])
    _wait(lambda: take.background >= 1)
    assert s._live_take is take and not take.cancelled and t.aborted == 0
    s.stop_recording()
    assert s.wait_idle(10.0)
    rec = parts["history"].records[-1]
    full = np.concatenate([np.zeros(160, dtype=np.float32), audio])
    want = PieceTranscriber(odd=False, hindi_share=1.0).transcribe(full, SR, "hi").text
    assert rec["status"] == "ok" and rec["raw"] == want and rec["live"]["reused"] >= 1
    thread.join(5.0)
    assert not thread.is_alive() and not dec.busy
    s.start_recording()
    assert s.live is None and s._live_take is None
    s.close()


def test_turned_off_right_after_a_press_that_recording_still_gets_its_early_work(monkeypatch):
    """The background thread had not looked at the new recording yet. It ended at once, and the
    recording had to do without the early work it began with."""
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    streams = []
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    s, _ = _session(t, _recorder(streams), dec)
    with dec._cv:   # the background thread cannot look before this is let go
        s.start_recording()
        s.set_transcribe_while_talking(False)
    _feed_until(streams[0], dictation(17, 50), t.entered)   # a part is decoded early
    s.cancel()
    dec._thread.join(5.0)
    assert not dec._thread.is_alive()
    s.close()


def test_turned_off_while_a_stopped_decode_still_ends_the_new_recording_keeps_its_early_work(
        monkeypatch):
    """Esc during a decode that cannot be cut short, then a new press: the background thread is
    still at the old recording when the setting goes off."""
    install_vad(monkeypatch)
    gate = threading.Event()
    t = PieceTranscriber(odd=False, hindi_share=1.0, gate=gate, abortable=False)
    streams = []
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    s, _ = _session(t, _recorder(streams), dec)
    s.start_recording()
    _feed_until(streams[0], dictation(17, 50), t.entered)
    s.cancel()
    s.start_recording()
    s.set_transcribe_while_talking(False)
    assert dec.busy   # with the old recording
    t.entered.clear()
    gate.set()
    _feed_until(streams[1], dictation(18, 50), t.entered)
    s.cancel()
    dec._thread.join(5.0)
    assert not dec._thread.is_alive()
    s.close()


def test_turned_off_after_an_early_decode_failed_the_background_thread_ends_at_once(monkeypatch):
    """There is nothing more to do for the recording under way, however long it still goes on."""
    install_vad(monkeypatch)
    t = PieceTranscriber(odd=False, hindi_share=1.0)
    monkeypatch.setattr(t, "decode_piece", lambda *a, **kw: 1 / 0)
    dec = _decoder(t, plan_every_s=0.01, start_after_s=0.0)
    rec = GrowingRecording()
    rec.add(dictation(17, 50))
    take = dec.begin(rec.blocks_since, "hi")
    _wait(lambda: take.done)
    dec.retire()
    dec._thread.join(5.0)
    assert not dec._thread.is_alive() and not take.stopping
    take.cancel()


@pytest.mark.parametrize("quits", ["before the work starts", "before the session knows of it"])
def test_a_press_still_under_way_as_sayso_quits_leaves_nothing_running(live_session, quits):
    """`Session.close` looks for the background work to end and finds none: this press is still
    starting it, on a decoder that is closed already, or that was just turned off."""
    s, _, takes = live_session()
    dec, begin = s.live, s.live.begin

    def slow(*args):
        take = begin(*args)
        s.set_transcribe_while_talking(False)
        s.close()
        return take

    if quits == "before the work starts":
        dec._ready = lambda: s.close() is None   # `begin` has seen it open
    else:
        dec.begin = slow
    s.start_recording()
    assert s._live_take is None and takes[0].cancelled
    dec._thread.join(5.0)
    assert not dec._thread.is_alive()


def test_turned_off_between_recordings_the_background_thread_ends_at_once(live_session):
    s, _, takes = live_session()
    s.start_recording()
    s.cancel()
    old, thread = s.live, s.live._thread
    _wait(lambda: old._cv._waiters)   # the thread is asleep until the next recording
    s.set_transcribe_while_talking(False)
    thread.join(5.0)
    assert not thread.is_alive() and s.live is None
    # A press that had just picked the old decoder up gets no background work from it either.
    assert old.begin(GrowingRecording().blocks_since, "hi") is None
    s.start_recording()
    assert s._live_take is None and len(takes) == 2   # no decoder was asked
    s.close()


def test_off_and_on_again_during_a_recording_leaves_that_recording_alone(live_session):
    s, _, takes = live_session()
    first = s.live
    s.set_transcribe_while_talking(True)
    assert s.live is first   # already on: nothing changes
    s.start_recording()
    take, thread = s._live_take, first._thread
    s.set_transcribe_while_talking(False)
    s.set_transcribe_while_talking(True)
    assert s._live_take is take is takes[0] and not take.cancelled
    s.cancel()
    thread.join(5.0)
    assert not thread.is_alive()
    s.start_recording()
    assert s.live is not first and s._live_take is not None
    s.close()
    assert s.live._closed


def test_turned_on_for_speech_that_cannot_use_it_nothing_is_built():
    recorder = LiveRecorder(np.zeros(SR, dtype=np.float32))
    s, _ = _plain_session(FakeTranscriber(), recorder, None, on=False)
    s.set_transcribe_while_talking(True)
    s.start_recording()
    assert s.live is None and s._live_take is None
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
        except Exception as e:  # noqa: BLE001 - whatever it raises is the failure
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
    assert _decoder(t, ready=lambda: False).begin(rec.blocks_since, "hi") is None
    configured = PieceTranscriber(chunk_language="configured")
    assert _decoder(configured).begin(rec.blocks_since, "auto") is None   # nothing to guess
    t._model = None
    assert _decoder(t).begin(rec.blocks_since, "hi") is None   # nothing loads in the background


@pytest.mark.parametrize("overrides, transcriber, reason", [
    ({}, "gpu", ""),
    ({"stt.language": "auto"}, "gpu", ""),
    ({"stt.chunk_language": "configured"}, "gpu", ""),
    ({"stt.backend": "remote"}, "remote", live_mod.SERVER),
    ({"stt.language": "en"}, "gpu", live_mod.LANGUAGE),
    ({"stt.language": "auto", "stt.chunk_language": "configured"}, "gpu", live_mod.LANGUAGE),
    ({"audio.sample_rate": 44100}, "gpu", live_mod.AUDIO),
    ({"audio.max_seconds": 20}, "gpu", live_mod.LENGTH),   # over before it is long enough
    ({"audio.max_seconds": 21}, "gpu", ""),
    ({}, "cpu", live_mod.GRAPHICS),
    ({}, "whole clips only", live_mod.GRAPHICS),
])
def test_ruled_out_by_names_what_a_recording_would_refuse(monkeypatch, overrides, transcriber,
                                                          reason):
    """The reason the Settings page shows, held to what `make_live` and `begin` do with the same
    settings and the same transcriber. The switch itself makes no difference to it."""
    install_vad(monkeypatch)
    cfg = _live_cfg(**overrides)
    if transcriber in ("gpu", "cpu"):
        t = PieceTranscriber(chunk_language=cfg.stt.chunk_language)
        t.device = {"gpu": "cuda", "cpu": "cpu"}[transcriber]
    else:
        t = FakeTranscriber()
    assert ruled_out_by(cfg, t) == ruled_out_by(_live_cfg(on=False, **overrides), t) == reason
    dec = make_live(cfg, t)
    take = dec.begin(GrowingRecording().blocks_since, cfg.stt.language) if dec else None
    assert (take is None) == bool(reason)
    if dec:
        dec.close()


def test_ruled_out_by_judges_only_the_settings_before_speech_is_loaded():
    assert ruled_out_by(_live_cfg()) == ""
    assert ruled_out_by(_live_cfg(**{"stt.backend": "remote"})) == live_mod.SERVER
    assert ruled_out_by(_live_cfg(**{"stt.language": "en"})) == live_mod.LANGUAGE


def test_decode_piece_is_the_chunked_paths_own_per_chunk_work(monkeypatch):
    install_vad(monkeypatch)
    t = PieceTranscriber()
    audio = dictation(21, 40)
    seen = []

    class Spy:
        def plan(self, audio16):
            seen.append("plan")   # and no chunks of its own: transcribe finds them

        def begin(self, chunks, language, prompt):
            seen.append(("begin", len(chunks), language, prompt))

        def chunk_language(self, chunk, detect):
            return detect()

        def lookup(self, chunk, piece, lang):
            return None

        def decoded(self, chunk, piece, lang, result):
            seen.append(result)
            assert lang == t.piece_language(piece, "hi")
            assert result == t.decode_piece(piece, lang, PROMPT)

    assert t.transcribe(audio, SR, "hi", reuse=Spy()) == PieceTranscriber().transcribe(audio, SR, "hi")
    assert seen[0] == "plan"
    assert seen[1] == ("begin", len(get_chunks(audio, SR)), "hi", PROMPT)
    assert all(isinstance(p, Piece) for p in seen[2:])
