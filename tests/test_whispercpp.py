"""What is specific to the whisper.cpp backend: the compensations for what pywhispercpp does not
give us, the parameter set, the load facts. A fake engine stands in for pywhispercpp: no model is
loaded, no GPU is touched, no network."""
import inspect
import json
import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cpp_fakes import CppStandIn, phrase_for

from sayso.stt import whispercpp
from sayso.stt.guards import NO_SPEECH_PROB_SILENT
from sayso.stt.whisper_local import DecodeAborted
from sayso.stt.whispercpp import (MIN_DECODE_S, WhisperCppTranscriber, is_annotation, parse_gpu,
                                  read_load_status, write_load_status)

SR = 16000
PROMPT = "हाँ, तो आज का plan यह है: पहले meeting, फिर client call. Let's get started. Okay, done. ठीक है।"


def raw(text, t0=0, t1=100, p=0.8):
    return SimpleNamespace(t0=t0, t1=t1, text=text, probability=p)


def tone(seconds=2.0):
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class Engine:
    def __init__(self, *results, probs=None, gpu=True, top="hi"):
        self.results = list(results) or [[raw(" hello")]]
        self.probs = {"hi": 0.9, "en": 0.05} if probs is None else probs
        self.gpu = gpu
        self.top = top
        self.calls = []          # (n_samples, params)
        self.lang_calls = []
        self.top_calls = []      # (n_samples, abort)

    def transcribe(self, audio, **params):
        self.calls.append((len(audio), params))
        return self.results[min(len(self.calls) - 1, len(self.results) - 1)]

    def language_probs(self, audio):
        self.lang_calls.append(len(audio))
        return dict(self.probs)

    def top_language(self, audio, abort=None):
        self.top_calls.append((len(audio), abort))
        return self.top


@pytest.fixture(autouse=True)
def whole_clip_is_speech(monkeypatch):
    monkeypatch.setattr(whispercpp, "speech_spans",
                        lambda a: [{"start": 0, "end": len(a)}] if len(a) else [])


def make(engine, **kw):
    return WhisperCppTranscriber("medium-q5_0", PROMPT, 5, model_factory=lambda *a: engine, **kw)


# ---- segments and confidence --------------------------------------------------------------

def test_times_are_in_seconds_and_text_is_stripped():
    e = Engine([raw("  one two ", 50, 250, 0.5)])
    segs, _ = make(e)._decode(tone(), language="en", prompt=None, vad_filter=False)
    assert segs == [whispercpp.Seg("one two", 0.5, 2.5, math.log(0.5), None)]


def test_a_missing_probability_is_no_logprob():
    e = Engine([raw("x", p=float("nan")), raw("y", p=None)])
    segs, _ = make(e)._decode(tone(), language="en", prompt=None, vad_filter=False)
    assert [s.avg_logprob for s in segs] == [None, None]


def test_a_zero_probability_does_not_blow_up():
    e = Engine([raw("x", p=0.0)])
    segs, _ = make(e)._decode(tone(), language="en", prompt=None, vad_filter=False)
    assert segs[0].avg_logprob == pytest.approx(math.log(1e-9))


@pytest.mark.parametrize("text, expect", [
    ("[BLANK_AUDIO]", True), ("(music)", True), ("[ Silence ]", True), ("*laughs*", True),
    ("[MUSIC] [BLANK_AUDIO]", False), ("(see attached)", False), ("[1] reference", False),
    ("thank you", False), ("", False)])
def test_annotation_segments(text, expect):
    assert is_annotation(text) is expect


def test_an_annotation_only_segment_is_dropped():
    e = Engine([raw(" [BLANK_AUDIO]"), raw(" real words", 100, 200)])
    t = make(e).transcribe(tone(), SR, "en")
    assert t.text == "real words"


# ---- the 1 second floor ---------------------------------------------------------------------

def test_audio_under_a_second_is_padded_with_silence():
    e = Engine([raw(" okay")])
    make(e).transcribe(tone(0.5), SR, "en")
    n, _ = e.calls[0]
    assert n == int(MIN_DECODE_S * SR)


def test_longer_audio_is_not_padded():
    e = Engine([raw(" okay")])
    make(e).transcribe(tone(3.0), SR, "en")
    assert e.calls[0][0] == 3 * SR


# ---- the VAD stand-in -----------------------------------------------------------------------

def test_a_clip_with_no_speech_is_never_decoded(monkeypatch):
    monkeypatch.setattr(whispercpp, "speech_spans", lambda a: [])
    e = Engine()
    t = make(e).transcribe(tone(), SR, "hi")
    assert t.text == "" and e.calls == []


def test_the_decode_sees_only_the_speech_and_times_map_back(monkeypatch):
    # speech from 1.0 s to 2.0 s and from 4.0 s to 5.0 s of a 6 s clip
    spans = [{"start": SR, "end": 2 * SR}, {"start": 4 * SR, "end": 5 * SR}]
    monkeypatch.setattr(whispercpp, "speech_spans", lambda a: spans)
    e = Engine([raw(" first", 0, 100), raw(" second", 100, 200)])
    segs, _ = make(e)._decode(tone(6.0), language="en", prompt=None, vad_filter=True)
    assert e.calls[0][0] == 2 * SR
    assert (segs[0].start, segs[0].end) == (1.0, 2.0)
    assert (segs[1].start, segs[1].end) == (4.0, 5.0)


def test_vad_off_decodes_the_whole_clip_and_never_asks_the_vad(monkeypatch):
    monkeypatch.setattr(whispercpp, "speech_spans",
                        lambda a: (_ for _ in ()).throw(AssertionError("VAD was used")))
    e = Engine()
    make(e).transcribe(tone(3.0), SR, "en", vad_filter=False)
    assert e.calls[0][0] == 3 * SR


# ---- the repetition re-decode ----------------------------------------------------------------

LOOP = "the same words again " * 20


def test_a_repetitive_decode_is_redone_once_at_a_higher_temperature():
    e = Engine([raw(LOOP)], [raw(" a clean sentence about the quarterly report")])
    t = make(e).transcribe(tone(), SR, "en")
    assert [c[1]["temperature"] for c in e.calls] == [0.0, 0.4]
    assert t.text == "a clean sentence about the quarterly report"


def test_a_decode_with_no_abort_question_passes_whisper_cpp_nothing_new():
    e = Engine([raw(" hello")])
    make(e)._decode(tone(), language="hi", prompt=None, vad_filter=False)
    assert "abort_callback" not in e.calls[0][1]


def test_the_abort_question_goes_to_whisper_cpp_as_its_abort_callback():
    e = Engine([raw(" hello")])

    def asked():
        return False

    segs, _ = make(e)._decode(tone(), language="hi", prompt=None, vad_filter=False, abort=asked)
    assert e.calls[0][1]["abort_callback"] is asked and [s.text for s in segs] == ["hello"]


def test_a_decode_cut_short_is_no_result_and_is_not_retried():
    """pywhispercpp hands back the segments decoded before the abort: a fragment, never used."""
    e = Engine([raw(LOOP)], [raw(" a clean sentence")])   # a kept decode would be retried
    with pytest.raises(DecodeAborted):
        make(e)._decode(tone(), language="hi", prompt=None, vad_filter=False,
                        abort=lambda: True)
    assert len(e.calls) == 1


def test_a_retry_cut_short_is_no_result_either():
    e = Engine([raw(LOOP)], [raw(" a clean sentence")])
    answers = iter([False, True])   # still wanted after the first decode, not after the retry
    with pytest.raises(DecodeAborted):
        make(e)._decode(tone(), language="hi", prompt=None, vad_filter=False,
                        abort=lambda: next(answers))
    assert [c[1]["temperature"] for c in e.calls] == [0.0, 0.4]


def test_a_piece_cut_short_raises_and_one_still_wanted_is_decoded():
    t = make(Engine([raw(" hello there friend")]))
    with pytest.raises(DecodeAborted):
        t.decode_piece(tone(), "hi", PROMPT, abort=lambda: True)
    assert t.decode_piece(tone(), "hi", PROMPT, abort=lambda: False).text == "hello there friend"


def test_the_less_repetitive_of_two_decodes_is_kept():
    e = Engine([raw(LOOP)], [raw(LOOP * 3)])
    segs, _ = make(e)._decode(tone(), language="en", prompt=None, vad_filter=False)
    assert segs[0].text == LOOP.strip()


@pytest.mark.parametrize("again", [[], [raw(LOOP + " and so on", 0, 900)]])
def test_nothing_or_just_as_long_a_loop_does_not_take_the_place_of_the_first(again):
    e = Engine([raw(LOOP, 0, 900)], again)
    segs, _ = make(e)._decode(tone(), language="en", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == [LOOP.strip()] and len(e.calls) == 2


def test_an_ordinary_decode_is_run_once():
    e = Engine([raw(" an ordinary sentence of a few different words")])
    make(e).transcribe(tone(), SR, "en")
    assert len(e.calls) == 1


def test_the_ladder_can_be_switched_off_for_timing():
    e = Engine([raw(LOOP)])
    make(e, fallback_ladder=False).transcribe(tone(), SR, "en")
    assert len(e.calls) == 1 and e.calls[0][1]["temperature_inc"] == 0.0


# ---- the parameter set -----------------------------------------------------------------------

def test_every_decode_sends_the_full_set_so_nothing_leaks_between_calls():
    e = Engine()
    tr = make(e)
    tr._decode(tone(), language="hi", prompt="p", vad_filter=False, chunk=True)
    tr._decode(tone(), language="en", prompt=None, vad_filter=False)
    chunk_params, whole_params = e.calls[0][1], e.calls[1][1]
    assert set(chunk_params) == set(whole_params)
    assert chunk_params["no_speech_thold"] == 0.5 and whole_params["no_speech_thold"] == 0.6
    assert whole_params["language"] == "en" and whole_params["initial_prompt"] == ""
    # A decode, never only a language detection (`PyWhisperCppEngine.top_language` asks for
    # that on one call): pywhispercpp would keep the flag for the next call otherwise.
    assert chunk_params["detect_language"] is False and whole_params["detect_language"] is False


def test_conditioning_on_the_previous_text_is_off_and_progress_is_silent():
    e = Engine()
    make(e).transcribe(tone(), SR, "hi")
    p = e.calls[0][1]
    assert p["no_context"] is True and p["print_progress"] is False
    assert p["language"] == "hi" and p["initial_prompt"] == PROMPT
    assert p["logprob_thold"] == -1.0 and p["suppress_nst"] is True


def test_a_reading_stops_before_whisper_cpp_would_take_it_for_a_loop():
    # whisper.cpp's own limit is half the text context less 4, and it judges a reading a loop on
    # its last token. 0 would leave that limit in charge.
    whispers_text_context = 448
    p = make(Engine())._params("hi", "p", chunk=True)
    assert 0 < p["max_tokens"] <= whispers_text_context // 2 - 4 - 2


# ---- a reading that fills its page ------------------------------------------------------------

class Pages(Engine):
    """An engine whose readings are (segments, whether they filled the page, how many segments came
    before their last page: 0 when left out)."""

    def __init__(self, *readings):
        super().__init__(*(reading[0] for reading in readings))
        self.pages = [(reading[1], sum(reading[2:])) for reading in readings]
        self.page_full, self.page_start = False, 0
        self.audio = []

    def transcribe(self, audio, **params):
        segments = super().transcribe(audio, **params)
        self.audio.append(audio)
        full, self.page_start = self.pages[min(len(self.calls), len(self.pages)) - 1]
        self.page_full = params["max_tokens"] > 0 and full
        return segments


def ramp(seconds):
    """A sound whose every sample tells where it is."""
    return np.arange(int(seconds * SR), dtype=np.float32) / (100 * SR)


def test_the_unfinished_end_of_a_full_page_is_read_again_from_its_start():
    # The page ends in the second sentence, with a time mark behind the end of the sound.
    e = Pages(([raw(" one", 10, 900), raw(" two is cut", 950, 2530)], True),
              ([raw(" two is whole", 0, 600), raw(" three", 640, 1040)], False))
    audio = ramp(20.0)
    segs, _ = make(e)._decode(audio, language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == ["one", "two is whole", "three"]
    assert [(s.start, s.end) for s in segs] == [(0.1, 9.0), (9.0, 15.0), (15.4, 19.4)]
    # From where the finished sentence ends, not from the mark the unfinished one starts with.
    assert len(e.audio) == 2 and np.array_equal(e.audio[1], audio[9 * SR:])
    assert e.calls[0][1] == e.calls[1][1]


def test_page_after_page_until_the_sound_is_read():
    e = Pages(([raw(" a", 0, 600), raw(" b", 650, 900)], True),
              ([raw(" b b", 0, 500), raw(" c", 550, 800)], True), ([raw(" c c", 0, 700)], False))
    segs, _ = make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False)
    assert [(s.text, s.start) for s in segs] == [("a", 0.0), ("b b", 6.0), ("c c", 11.0)]
    assert [len(a) / SR for a in e.audio] == [20.0, 14.0, 9.0]


def test_a_full_page_of_one_sentence_is_read_in_two_halves_cut_where_it_is_quietest():
    e = Pages(([raw(" never ends", 20, 2990)], True), ([raw(" first", 0, 480)], False),
              ([raw(" second", 10, 600)], False))
    audio = tone(12.0)
    audio[int(5.0 * SR):int(5.2 * SR)] = 0.0
    segs, _ = make(e)._decode(audio, language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == ["first", "second"]
    whole, first, second = (len(a) / SR for a in e.audio)
    assert whole == 12.0 and 5.0 < first < 5.2 and first + second == pytest.approx(12.0)
    assert segs[1].start == pytest.approx(first + 0.1, abs=0.011)


def temperatures(e):
    return [c[1]["temperature"] for c in e.calls]


LADDER = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def test_a_loop_that_fills_the_page_is_read_again_step_by_step():
    """whisper.cpp repairs a loop that way when it finds one itself. Told to stop at a full page, it
    does not find this one."""
    e = Pages(([raw(LOOP, 0, 700)], True), ([raw(LOOP, 0, 600)], True),
              ([raw(" clean", 0, 900)], False))
    segs, _ = make(e)._decode(ramp(10.0), language="en", prompt=PROMPT, vad_filter=False)
    assert temperatures(e) == [0.0, 0.2, 0.4] and [s.text for s in segs] == ["clean"]
    assert [len(a) / SR for a in e.audio] == [10.0] * 3
    assert {c[1]["initial_prompt"] for c in e.calls} == {PROMPT}


def test_a_loop_at_every_step_and_no_finished_sentence_the_sound_is_cut_in_two():
    """A list of rooms, read as "room ten" five times over at every step: the lines behind it were
    lost. Half the sound is a new start for the model."""
    e = Pages(*[([raw(LOOP, 0, 2990)], True)] * 6, ([raw(" first", 0, 480)], False),
              ([raw(" second", 10, 600)], False))
    audio = tone(12.0)
    audio[int(5.0 * SR):int(5.2 * SR)] = 0.0
    segs, _ = make(e)._decode(audio, language="en", prompt=PROMPT, vad_filter=False)
    assert [s.text for s in segs] == ["first", "second"] and temperatures(e) == LADDER + [0.0, 0.0]
    first, second = (len(a) / SR for a in e.audio[6:])
    assert 5.0 < first < 5.2 and first + second == pytest.approx(12.0)
    assert {c[1]["initial_prompt"] for c in e.calls} == {PROMPT}


def test_a_loop_that_stays_is_left_to_the_repetition_check():
    """The first half is too short to cut again. The check in `_decode` asks once more, as for any
    loop."""
    e = Pages(*[([raw(LOOP, 0, 700)], True)] * 12, ([raw(" behind it", 0, 200)], False),
              ([raw(" clean", 0, 900)], False))
    segs, _ = make(e)._decode(ramp(10.0), language="en", prompt=None, vad_filter=False)
    assert temperatures(e) == LADDER * 2 + [0.0, 0.4] and [s.text for s in segs] == ["clean"]
    assert all(3.0 < len(a) / SR < 4.0 for a in e.audio[6:12]) and len(e.audio[13]) == 10 * SR


def test_the_second_look_at_a_loop_begins_at_its_own_step():
    # The whole sound and its first half are stuck, so whisper.cpp reads the rest by its own rule.
    e = Pages(([raw(LOOP, 0, 1000)], True))
    make(e)._decode(ramp(10.0), language="en", prompt=None, vad_filter=False)
    assert temperatures(e) == LADDER * 2 + [0.0] + LADDER[2:] * 2 + [0.4]


def test_every_ordinary_decode_leaves_whisper_cpp_its_ladder():
    assert make(Engine())._params("hi", "p", chunk=True)["temperature_inc"] == 0.2


DONE = [f"{room} का काम पूरा हो गया है।" for room in "रसोई छत बिजली पानी दीवार".split()]


def test_a_page_of_a_spoken_list_is_read_once():
    """Its lines end alike, and it is no loop: reading it again could only bring worse words. The
    line at the end of the page gets a page of its own, as after any other page."""
    page = [raw(t, i * 300, i * 300 + 280) for i, t in enumerate(DONE[:4])]
    e = Pages((page + [raw("दीवार का काम", 1200, 2000)], True), ([raw(DONE[4], 0, 280)], False))
    segs, _ = make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False, chunk=True)
    assert [s.text for s in segs] == DONE and temperatures(e) == [0.0, 0.0]
    assert len(e.audio[1]) / SR == pytest.approx(20.0 - 11.8)


def test_words_said_again_and_again_keep_their_unfinished_end():
    """A slogan goes round as a loop does, and every step of the ladder gives the same words. What
    is finished stays, and the sound of the last round is read again."""
    page = [raw("भारत माता की जय,", i * 300, i * 300 + 280) for i in range(5)]
    e = Pages(*[(page + [raw("भारत माता", 1500, 2000)], True)] * 6,
              ([raw("भारत माता की जय।", 0, 280)], False))
    raws = WhisperCppTranscriber._run(make(e), e, ramp(20.0), make(e)._params("hi", "", chunk=True))
    assert [r.text for r in raws] == ["भारत माता की जय,"] * 5 + ["भारत माता की जय।"]
    assert temperatures(e) == LADDER + [0.0]


def test_only_the_page_of_a_loop_is_read_again():
    # A sound read whole has several pages. The good ones before the loop stay as they are.
    good = [raw(f" sentence {i}", i * 500, i * 500 + 480) for i in range(6)]
    e = Pages((good + [raw(LOOP, 3000, 5900)], True, 6), ([raw(LOOP, 0, 2900)], True),
              ([raw(" clean", 0, 2900)], False))
    raws = WhisperCppTranscriber._run(make(e), e, ramp(59.0), make(e)._params("en", "", chunk=False))
    assert [r.text for r in raws] == [r.text for r in good] + [" clean"]
    assert temperatures(e) == [0.0, 0.0, 0.2]
    assert [len(a) / SR for a in e.audio] == pytest.approx([59.0, 59.0 - 29.8, 59.0 - 29.8])


def test_a_loop_of_several_segments_goes_as_a_whole():
    good = [raw(f" sentence {i}", i * 500, i * 500 + 480) for i in range(6)]
    loop = [raw(" same words again and again", 3000 + 100 * i, 3100 + 100 * i) for i in range(8)]
    e = Pages((good + loop, True, 6), (loop, True), ([raw(" clean", 0, 2900)], False))
    raws = WhisperCppTranscriber._run(make(e), e, ramp(59.0), make(e)._params("en", "", chunk=False))
    assert [r.text for r in raws] == [r.text for r in good] + [" clean"]


def test_good_pages_before_a_loop_do_not_count_as_stuck():
    # One loop that no step repairs is one stuck page, so its two halves are read as any other.
    e = Pages(([raw(" one", 0, 1400), raw(LOOP, 1400, 2800)], True, 1),
              *[([raw(LOOP, 0, 300)], True)] * 6,
              ([raw(" two", 0, 300), raw(" thr", 310, 500)], True), ([raw(" three", 0, 200)], False),
              ([raw(" four", 0, 400)], False))
    raws = WhisperCppTranscriber._run(make(e), e, ramp(29.0), make(e)._params("en", "", chunk=False))
    assert [r.text for r in raws] == [" one", " two", " three", " four"]
    assert {c[1]["max_tokens"] for c in e.calls} == {218}


def test_good_pages_before_a_loop_stay_at_a_later_step_too():
    # At 0.2 the first page is fine, and the second one ends in the loop.
    good = [raw(" one", 0, 1400), raw(" two", 1420, 2900)]
    e = Pages(([raw(LOOP, 0, 2900)], True), (good + [raw(LOOP, 2900, 5800)], True, 2),
              ([raw(" three", 0, 2900)], False))
    raws = WhisperCppTranscriber._run(make(e), e, ramp(59.0), make(e)._params("en", "", chunk=False))
    assert [r.text for r in raws] == [" one", " two", " three"] and temperatures(e) == [0.0, 0.2, 0.0]


def test_a_loop_on_an_earlier_page_does_not_send_a_good_one_up_the_ladder():
    # whisper.cpp went on behind it by itself. The check in `_decode` sees it.
    e = Pages(([raw(LOOP, 0, 2900), raw(" one", 2900, 5000), raw(" tw", 5010, 5800)], True, 1),
              ([raw(" two", 0, 900)], False))
    raws = WhisperCppTranscriber._run(make(e), e, ramp(59.0), make(e)._params("en", "", chunk=False))
    assert [r.text for r in raws] == [LOOP, " one", " two"] and temperatures(e) == [0.0, 0.0]


def test_words_the_model_is_unsure_of_do_not_take_the_place_of_a_loop():
    # High up the ladder it makes words up. Those are no answer: the sound is cut in two instead.
    made_up = [([raw(" made up words", 0, 900, p=0.2)], full) for full in (True, False)]
    e = Pages(([raw(LOOP, 0, 1000)], True), *made_up, *made_up, made_up[0],
              ([raw(" first", 0, 300)], False), ([raw(" second", 0, 600)], False))
    params = make(e)._params("en", "", chunk=False)
    raws = WhisperCppTranscriber._run(make(e), e, ramp(10.0), params)
    assert temperatures(e) == LADDER + [0.0, 0.0]
    assert [r.text for r in raws] == [" first", " second"]


def test_without_the_ladder_a_loop_is_only_cut_in_two():
    e = Pages(([raw(LOOP, 0, 1000)], True))
    make(e, fallback_ladder=False)._decode(ramp(10.0), language="en", prompt=None, vad_filter=False)
    assert temperatures(e) == [0.0] * 3 and len(e.audio[1]) + len(e.audio[2]) == 10 * SR


def test_a_loop_page_among_ordinary_sentences_is_read_again():
    # The page alone scores high, the whole window does not.
    again = " ".join(NATURAL_HINDI[8].split()[:6])
    e = Pages(([raw(NATURAL_HINDI[0], 0, 400), raw(NATURAL_HINDI[1], 420, 800),
                raw(again, 820, 2400)], True),
              ([raw(" ".join([again] * 7), 0, 300)], True),
              ([raw(t, i * 400, i * 400 + 380) for i, t in enumerate(NATURAL_HINDI[2:5])], False))
    make(e)._decode(ramp(24.0), language="hi", prompt=None, vad_filter=False, chunk=True)
    assert temperatures(e) == [0.0, 0.0, 0.2]


def test_a_loop_with_time_marks_behind_an_ordinary_sentence_is_read_again():
    again = " ".join(NATURAL_HINDI[0].split()[:5])
    e = Pages(([raw(NATURAL_HINDI[1], 0, 400)]
               + [raw(again, 420 + 20 * i, 440 + 20 * i) for i in range(6)], True),
              ([raw(t, i * 400, i * 400 + 380) for i, t in enumerate(NATURAL_HINDI[2:6])], False))
    segs, _ = make(e)._decode(ramp(24.0), language="hi", prompt=None, vad_filter=False, chunk=True)
    assert temperatures(e) == [0.0, 0.2] and [s.text for s in segs] == NATURAL_HINDI[2:6]


@pytest.mark.parametrize("words", [1, 2, 4, 8, 12])
def test_a_page_that_ends_in_a_loop_is_made_up(words):
    phrase = " ".join(" ".join(NATURAL_HINDI[2:4]).split()[:words])
    page = [raw(NATURAL_HINDI[0], 0, 400), raw(" ".join([phrase] * (40 // words + 1)), 420, 2000)]
    assert whispercpp._made_up(page, ramp(20.0))


def test_five_seconds_are_enough_for_a_page_of_words():
    # Fast speech, or a pause that was cut out.
    assert not whispercpp._made_up([raw(t) for t in NATURAL_HINDI[:2]], ramp(5.0))


def test_a_page_without_a_time_of_its_own_moves_the_reading_on_by_a_second():
    e = Pages(([raw(" noise", 0, 0, p=0.2)], True), ([raw(" behind it", 0, 200)], False))
    WhisperCppTranscriber._run(make(e), e, ramp(10.0), make(e)._params("en", "", chunk=False))
    assert [len(a) / SR for a in e.audio] == [10.0, 9.0]


def test_a_page_the_model_is_unsure_of_is_not_sent_up_the_ladder():
    # Noise or a song: whisper.cpp has climbed the whole ladder already.
    e = Pages(([raw(" one", 0, 900, p=0.3), raw(" tw", 950, 1400, p=0.2)], True),
              ([raw(" two", 0, 500)], False))
    segs, _ = make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == ["one", "two"] and temperatures(e) == [0.0, 0.0]
    assert [len(a) / SR for a in e.audio] == [20.0, 11.0]


def test_an_unsure_page_without_a_finished_sentence_is_kept_and_not_read_again():
    e = Pages(([raw(" one", 0, 1400, p=0.2)], True), ([raw(" two", 0, 500)], False))
    segs, _ = make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == ["one", "two"]
    assert [len(a) / SR for a in e.audio] == [20.0, 6.0]


@pytest.mark.parametrize("p", [0.2, 0.1, 0.01])
def test_one_unsure_word_at_the_end_of_a_page_is_still_read_again(p):
    # A word counts for less than the clear sentences before it.
    e = Pages(([raw(NATURAL_HINDI[0], 0, 900), raw(" और", 950, 2000, p=p)], True),
              ([raw(" और भी", 0, 500)], False))
    segs, _ = make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == [NATURAL_HINDI[0], "और भी"]


def test_an_unsure_word_does_not_make_a_clear_page_a_stuck_one():
    # Three such pages: after two stuck ones whisper.cpp would go on by its own rule.
    e = Pages(*[([raw(NATURAL_HINDI[i], 0, 600), raw(" और", 610, 900, p=0.1)], True)
                for i in range(3)], ([raw(" और भी", 0, 100)], False))
    segs, _ = make(e)._decode(ramp(24.0), language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == NATURAL_HINDI[:3] + ["और भी"]
    assert {c[1]["max_tokens"] for c in e.calls} == {218}


@pytest.mark.parametrize("seconds, windows", [(20.0, 1), (59.0, 2)])
@pytest.mark.parametrize("page, readings", [(raw(LOOP, 0, 200), 6),
                                            (raw(" noise", 0, 200, p=0.2), 1)])
def test_after_two_stuck_pages_whisper_cpp_goes_on_by_its_own_rule(page, readings, seconds, windows):
    # Two for each 30 s: two bad moments do not decide over the rest of a long recording.
    e = Pages(([page], True))
    WhisperCppTranscriber._run(make(e), e, ramp(seconds), make(e)._params("en", "", chunk=False))
    limits, stuck = [c[1]["max_tokens"] for c in e.calls], whispercpp.MAX_STUCK_PAGES * windows
    assert limits[:readings * stuck] == [218] * readings * stuck
    assert set(limits[readings * stuck:]) == {0} and len(limits) <= readings * stuck + 1 + stuck


def test_a_page_is_unsure_by_its_mean():
    assert whispercpp._unsure([raw("a", 0, 100, p=p) for p in (0.5, 0.2, 0.2)])
    assert not whispercpp._unsure([raw("a", 0, 100, p=p) for p in (0.5, 0.5, 0.2)])
    assert not whispercpp._unsure([raw("a", 0, 100, p=None)])


def test_twelve_words_that_go_round_behind_ordinary_sentences_are_a_loop():
    phrase = " ".join(NATURAL_HINDI[11].split()[:12])
    page = [raw(" ".join(NATURAL_HINDI[:4]), 0, 900), raw(" ".join([phrase] * 3), 900, 2000)]
    assert whispercpp._made_up(page, ramp(20.0))
    assert whispercpp._looped([phrase] * 3) and not whispercpp._looped([phrase] * 2)


# 115 and 211 letters.
LONG_PHRASES = ["I think we should go ahead and finish the report by the end of the week so that everyone "
                "has time to read it first.",
                "We looked at the numbers for the last quarter, and they are better than most of us had "
                "thought, so the plan stays as it is, and I will write to the team tomorrow morning and "
                "tell them what we have decided to do."]


@pytest.mark.parametrize("phrase", LONG_PHRASES)
def test_a_long_sentence_that_goes_round_is_a_loop(phrase):
    assert whispercpp._looped([phrase] * 3) == 3 * len(phrase) + 3
    assert not whispercpp._looped([phrase] * 2)


@pytest.mark.parametrize("phrase", [DONE[0], *LONG_PHRASES])
def test_fifteen_letters_of_the_third_round_are_enough_for_a_phrase_of_any_length(phrase):
    page = f"{phrase} {phrase} "
    assert whispercpp._looped([page + phrase[:15]], cut=True)
    assert not whispercpp._looped([page + phrase[:14]], cut=True)
    # Said twice in the middle of a page: speech.
    assert not whispercpp._looped([page + phrase[:15] + "or on Monday, when the team is back"], cut=True)


@pytest.mark.parametrize("letters, loop", [(300, True), (301, False)])     # with the space behind it
def test_the_longest_phrase_that_counts_as_a_loop(letters, loop):
    """Without a limit the search takes as long as the square of the text."""
    phrase = " ".join(LONG_PHRASES)[:letters - 1] + " "
    assert bool(whispercpp._looped([phrase * 3])) is loop
    assert bool(whispercpp._looped([phrase * 2 + phrase[:40]], cut=True)) is loop


def test_the_longest_loop_counts():
    assert whispercpp._looped(["no no no no", "then we go on", "I will call you back. " * 5]) >= 100
    assert not whispercpp._looped(["हाँ " * 8 + "और " + "नहीं " * 7])      # two short ones are none


@pytest.mark.parametrize("part, loop", [("", False), ("रसोई का", False), ("रसोई का काम पूरा हो", True),
                                        ("रसोई का काम पूरा ह\ufffd", True), ("छत का काम पूरा हो", False)])
def test_a_loop_that_the_end_of_the_page_cuts_off_in_its_third_round(part, loop):
    text = f"{NATURAL_HINDI[0]} {DONE[0]} {DONE[0]} {part}"
    assert whispercpp._made_up([raw(text, 0, 2000)], ramp(20.0)) is loop
    assert not whispercpp._looped([text])        # not where a dictation ends: that was said


def test_a_loop_with_time_marks_is_not_climbed_again_and_again():
    # Each reading ends in a finished sentence, so none is kept whole. They count as stuck.
    page = [raw(t, i * 100, i * 100 + 90) for i, t in enumerate([DONE[0]] * 6)]
    e = Pages((page, True))
    WhisperCppTranscriber._run(make(e), e, ramp(24.0), make(e)._params("hi", "", chunk=True))
    limits = [c[1]["max_tokens"] for c in e.calls]
    assert limits == [218] * 6 * whispercpp.MAX_STUCK_PAGES + [0]


@pytest.mark.parametrize("rest, prompt", [(4.0, ""), (5.0, ""), (6.0, PROMPT)])
def test_a_short_rest_is_read_without_the_prompt(rest, prompt):
    """The prompt comes back as text more easily from a short sound, and that echo would cost the
    whole piece."""
    e = Pages(([raw(" one", 0, int(2000 - rest * 100)), raw(" two", 1900, 2000)], True),
              ([raw(" two", 0, 100)], False))
    make(e)._decode(ramp(20.0), language="hi", prompt=PROMPT, vad_filter=False)
    assert [c[1]["initial_prompt"] for c in e.calls] == [PROMPT, prompt]


def test_the_prompt_is_back_for_the_next_long_piece():
    # One sentence fills the page: cut in two. The first half ends in a short rest.
    e = Pages(([raw(" never ends", 20, 2990)], True),
              ([raw(" a", 0, 700), raw(" b", 710, 900)], True), ([raw(" b b", 0, 200)], False),
              ([raw(" c", 0, 900)], False))
    audio = tone(20.0)
    audio[10 * SR:int(10.2 * SR)] = 0.0
    make(e)._decode(audio, language="hi", prompt=PROMPT, vad_filter=False)
    assert [round(len(a) / SR) for a in e.audio] == [20, 10, 3, 10]
    assert [c[1]["initial_prompt"] for c in e.calls] == [PROMPT, PROMPT, "", PROMPT]


def test_a_page_of_words_in_a_sound_too_short_for_it_is_read_again_and_not_cut():
    # Nobody can say so many words in three seconds.
    e = Pages(([raw(" noise noise", 0, 2900)], True), ([raw(" hello", 0, 200)], False))
    segs, _ = make(e)._decode(tone(3.0), language="hi", prompt=None, vad_filter=False)
    assert temperatures(e) == [0.0, 0.2] and [s.text for s in segs] == ["hello"]
    e = Pages(([raw(" noise noise", 0, 2900)], True))
    segs, _ = make(e)._decode(tone(3.0), language="hi", prompt=None, vad_filter=False)
    assert temperatures(e) == LADDER and [s.text for s in segs] == ["noise noise"]


@pytest.mark.parametrize("seconds, windows", [(29.0, 1), (59.0, 2)])
def test_after_too_many_readings_whisper_cpp_goes_on_by_its_own_rule(seconds, windows):
    e = Pages(([raw(" a", 0, 110), raw(" b", 120, 2900)], True))
    make(e)._decode(ramp(seconds), language="hi", prompt=None, vad_filter=False)
    limits = [c[1]["max_tokens"] for c in e.calls if c[1]["temperature"] == 0.0]
    assert limits == [whispercpp.MAX_READING_TOKENS] * whispercpp.MAX_READINGS * windows + [0]


def test_every_reading_can_be_told_to_stop():
    e = Pages(([raw(" one", 0, 900), raw(" tw", 950, 1500)], True), ([raw(LOOP, 0, 1000)], True),
              ([raw(" two", 0, 300)], False))
    stop = lambda: False  # noqa: E731
    make(e)._decode(ramp(20.0), language="en", prompt=None, vad_filter=False, abort=stop)
    assert temperatures(e) == [0.0, 0.0, 0.2]
    assert all(c[1]["abort_callback"] is stop for c in e.calls)


def test_a_loop_told_to_stop_is_not_read_again():
    e = Pages(([raw(LOOP, 0, 900)], True))
    with pytest.raises(DecodeAborted):
        make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False,
                        abort=lambda: True)
    assert len(e.calls) == 1


def test_segments_behind_the_first_page_keep_how_sure_the_model_was():
    # The guard against stock phrases over silence needs it.
    e = Pages(([raw(" one", 0, 900), raw(" tw", 950, 2000)], True),
              ([raw(" two", 0, 500, p=0.4)], False))
    segs, _ = make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False)
    assert [s.avg_logprob for s in segs] == pytest.approx([math.log(0.8), math.log(0.4)], abs=0.01)


def test_a_reading_told_to_stop_reads_nothing_more():
    e = Pages(([raw(" one", 0, 900), raw(" two", 950, 2500)], True))
    with pytest.raises(DecodeAborted):
        make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False,
                        abort=lambda: True)
    assert len(e.calls) == 1


def test_a_first_sentence_of_under_a_second_is_not_worth_a_page():
    # Going on behind it would bring nearly the same page again, so the sound is cut in two.
    e = Pages(([raw(" a", 0, 90), raw(" b", 100, 2900)], True), ([raw(" a b", 0, 900)], False))
    make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False)
    assert len(e.audio) == 3 and all(len(a) < 14 * SR for a in e.audio[1:])


def test_a_word_in_the_last_quarter_of_a_second_is_read():
    e = Pages(([raw(" one", 0, 1975), raw(" y", 1980, 2000)], True), ([raw(" yes", 0, 20)], False))
    segs, _ = make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == ["one", "yes"]


def test_an_end_mark_behind_the_sound_leaves_nothing_to_read():
    # The words after it are the model's own: nothing was said there.
    e = Pages(([raw(" all of it", 0, 2010), raw(" made up", 2050, 2900)], True))
    segs, _ = make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False)
    assert len(e.calls) == 1 and [s.text for s in segs] == ["all of it"]


def test_a_rest_of_a_tenth_of_a_second_is_left_alone():
    # whisper.cpp does not read one either.
    e = Pages(([raw(" all of it", 0, 1995), raw(" made up", 1996, 2900)], True))
    segs, _ = make(e)._decode(ramp(20.0), language="hi", prompt=None, vad_filter=False)
    assert len(e.calls) == 1 and [s.text for s in segs] == ["all of it"]


@pytest.mark.parametrize("pages, read, full", [
    ([[(9, 60)], [(9, 80)]], 2, False),                            # both pages have room left
    ([[(9, 120)], [(9, 120)]], 2, False),                          # each page counts on its own
    ([[(9, 60)], [(5, 150), (9, 67)], [(9, 40)]], 2, True),        # the second is full: no third
    ([[(9, 60)], [(5, 100), (7, 57), (9, 60)]], 2, True),          # the last one is full
    ([[(5, 150), (9, 62)]], 1, False),                             # 213 with the mark: room left
    ([[(5, 150), (9, 63)]], 1, True)])                             # 214: marks may be uncounted
def test_whisper_cpp_stops_behind_the_first_page_it_fills(monkeypatch, tmp_path, pages, read, full):
    """A page as (end in seconds, tokens) of its segments. A segment's tokens do not count the time
    mark it starts with, but for the first: 150 and 67 are a page of 218."""
    c = CppStandIn(monkeypatch, tmp_path)
    import _pywhispercpp as pw

    said, asked = [], []

    def whisper_full(ctx, params, audio, n):
        said.clear()
        for page in pages:
            if not asked[-1](ctx):
                break
            said.extend(page)
        return 0

    monkeypatch.setattr(pw, "assign_encoder_begin_callback", lambda params, f: asked.append(f))
    monkeypatch.setattr(pw, "clear_encoder_begin_callback", lambda params: asked.append(None))
    monkeypatch.setattr(pw, "whisper_full", whisper_full)
    monkeypatch.setattr(pw, "whisper_full_n_segments", lambda ctx: len(said))
    monkeypatch.setattr(pw, "whisper_full_n_tokens", lambda ctx, i: said[i][1])
    monkeypatch.setattr(pw, "whisper_full_get_segment_t1", lambda ctx, i: said[i][0] * 100)
    monkeypatch.setattr(pw, "whisper_full_get_segment_text", lambda ctx, i: b" x")
    segs = c.engine.transcribe(tone(), language="hi", max_tokens=whispercpp.MAX_READING_TOKENS)
    assert [s.t1 / 100 for s in segs] == [end for page in pages[:read] for end, _ in page]
    assert c.engine.page_full is full and asked[-1] is None
    assert c.engine.page_start == sum(map(len, pages[:read - 1]))


def test_a_decode_without_a_limit_or_without_time_marks_has_no_page_to_fill(monkeypatch, tmp_path):
    c = CppStandIn(monkeypatch, tmp_path)
    import _pywhispercpp as pw

    monkeypatch.setattr(pw, "assign_encoder_begin_callback",
                        lambda *a: pytest.fail("nothing to ask before a page"))
    for params in ({}, {"max_tokens": 0}, {"max_tokens": 1, "no_timestamps": True}):
        c.engine.page_full, c.engine.page_start = True, 3    # what the call before may have left
        assert c.engine.transcribe(tone(), language="hi", **params)
        assert (c.engine.page_full, c.engine.page_start) == (False, 0)


def test_the_question_before_each_page_is_taken_back_when_a_decode_raises(monkeypatch, tmp_path):
    # It would go on asking in every later decode of this model.
    c = CppStandIn(monkeypatch, tmp_path)
    import _pywhispercpp as pw

    asked = []
    monkeypatch.setattr(pw, "assign_encoder_begin_callback", lambda params, f: asked.append("set"))
    monkeypatch.setattr(pw, "clear_encoder_begin_callback", lambda params: asked.append("cleared"))

    def broken(*a, **k):
        raise RuntimeError("no")

    monkeypatch.setattr(c.engine.model, "transcribe", broken)
    with pytest.raises(RuntimeError):
        c.engine.transcribe(tone(), language="hi", max_tokens=whispercpp.MAX_READING_TOKENS)
    assert asked == ["set", "cleared"]


def test_param_names_are_all_real_pywhispercpp_parameters():
    """A renamed parameter must fail here and not on the first dictation. Needs the extra."""
    pytest.importorskip("pywhispercpp")
    from pywhispercpp.model import Model

    params = make(Engine())._params("hi", "p", chunk=True)
    assert set(params) <= set(Model.get_params_schema())


def test_auto_language_is_picked_from_the_probabilities_then_fixed():
    e = Engine([raw(" hello")], probs={"en": 0.8, "hi": 0.1})
    tr = make(e)
    segs, lang = tr._decode(tone(), language=None, prompt=None, vad_filter=False)
    assert lang == "en" and e.calls[0][1]["language"] == "en" and len(e.lang_calls) == 1


def test_without_any_probabilities_auto_is_left_to_whisper_cpp():
    e = Engine([raw(" hello")], probs={})
    _, lang = make(e)._decode(tone(), language=None, prompt=None, vad_filter=False)
    assert lang is None and e.calls[0][1]["language"] == ""


# ---- the language of a piece decoded while the user is still talking ------------------------------

@pytest.mark.parametrize("top,want", [("hi", "hi"), ("en", "en"), ("ur", "hi"), ("ne", "hi"),
                                      (None, "hi")])
def test_the_background_decodes_a_piece_in_the_top_language_when_it_is_hindi_or_english(top,
                                                                                        want):
    """Issue 39: found inside whisper.cpp's decode call, never with `auto_detect_language`,
    which keeps Python's GIL through the mel step and an encoder pass. A third language ranked
    first, or none, is decoded as Hindi, as before."""
    e = Engine(top=top)
    assert make(e).live_piece_language(tone(), "hi") == want
    assert e.lang_calls == [] and len(e.top_calls) == 1 and e.calls == []


def test_the_background_language_is_found_on_the_padded_piece_with_the_abort_question():
    e = Engine(top="en")

    def asked():
        return False

    assert make(e).live_piece_language(tone(0.5), "auto", abort=asked) == "en"
    assert e.top_calls == [(int(MIN_DECODE_S * SR), asked)]   # as key-up's vote sees it


def test_a_background_language_detection_that_fails_decodes_the_piece_as_hindi(capsys):
    """A guess that fails costs at most that piece's reuse: key-up's own vote decides. Said once,
    by the error's type alone."""
    class Broken(Engine):
        def top_language(self, audio, abort=None):
            raise RuntimeError("what the model heard")

    tr = make(Broken())
    assert tr.live_piece_language(tone(), "hi") == "hi"
    assert tr.live_piece_language(tone(), "hi") == "hi"
    err = capsys.readouterr().err
    assert err.count("(RuntimeError)") == 1 and "heard" not in err


def test_configured_chunk_language_needs_no_background_detection():
    e = Engine()
    tr = make(e, chunk_language="configured")
    assert tr.live_piece_language(tone(), "hi") == "hi" and e.top_calls == []
    assert tr.live_piece_language(tone(), "auto") is None


class FakeModel:
    """Sayso's `CodeKeepingModel`, as far as `PyWhisperCppEngine.top_language` uses it:
    `transcribe` sets every parameter it is given on `_params` and keeps it, as pywhispercpp
    does, and keeps the code of its call (0) in `last_code`."""

    def __init__(self, lang_id=0, fail=False):
        self._params = SimpleNamespace(detect_language=False, language="hi")
        self._ctx = object()
        self.lang_id, self.fail = lang_id, fail
        self.calls = []

    def transcribe(self, media, **params):
        self.calls.append(dict(params))
        for name, value in params.items():
            if name != "abort_callback":
                setattr(self._params, name, value)
        if self.fail:
            raise RuntimeError("whisper.cpp failed")
        self.last_code = 0
        return []


def _top_engine(monkeypatch, model):
    names = {0: "en", 1: "hi", 6: "ur"}
    monkeypatch.setitem(sys.modules, "_pywhispercpp", SimpleNamespace(
        whisper_full_lang_id=lambda ctx: model.lang_id if ctx is model._ctx else -9,
        whisper_lang_str=lambda i: names[i]))
    engine = object.__new__(whispercpp.PyWhisperCppEngine)   # no model file, no load
    engine.model = model
    return engine


@pytest.mark.parametrize("lang_id,want", [(0, "en"), (1, "hi"), (6, "ur"), (-1, None)])
def test_top_language_asks_whisper_full_for_the_language_alone_and_sets_the_flag_back(
        monkeypatch, lang_id, want):
    model = FakeModel(lang_id)
    engine = _top_engine(monkeypatch, model)

    def asked():
        return False

    assert engine.top_language(tone(), asked) == want
    assert model.calls == [{"detect_language": True, "abort_callback": asked}]
    assert model._params.detect_language is False      # the next call decodes
    assert engine.top_language(tone()) == want and model.calls[1] == {"detect_language": True}


def test_top_language_sets_the_flag_back_when_whisper_cpp_fails(monkeypatch):
    model = FakeModel(fail=True)
    engine = _top_engine(monkeypatch, model)
    with pytest.raises(RuntimeError):
        engine.top_language(tone())
    assert model._params.detect_language is False


def test_top_language_gives_none_once_told_to_stop(monkeypatch):
    """whisper.cpp may stop inside the call; the language it then reports is its last call's."""
    engine = _top_engine(monkeypatch, FakeModel(0))
    assert engine.top_language(tone(), lambda: True) is None


def test_the_binding_has_what_top_language_reads():
    """A renamed call must fail here and not in the first dictation. Needs the extra."""
    pytest.importorskip("pywhispercpp")
    import _pywhispercpp as pw
    from pywhispercpp.model import Model

    assert callable(pw.whisper_full_lang_id) and callable(pw.whisper_lang_str)
    assert "detect_language" in Model.get_params_schema()
    source = inspect.getsource(Model)
    assert "self._ctx" in source and "self._params" in source


# ---- a failure whisper.cpp reports only in its return code ------------------------------------

@pytest.mark.parametrize("words", [2, 0])
@pytest.mark.parametrize("abort", [None, lambda: False])
def test_a_decode_whisper_cpp_fails_part_way_raises_and_gives_none_of_its_words(
        monkeypatch, tmp_path, abort, words):
    """pywhispercpp drops the code `whisper_full` returns: the words decoded before the failure
    would come back as if the decode had ended, and a failure before the first word as a piece
    with nothing said in it."""
    c = CppStandIn(monkeypatch, tmp_path, script=[(words, -7)])
    extra = {"abort_callback": abort} if abort is not None else {}
    with pytest.raises(whispercpp.WhisperCppFailed) as failed:
        c.engine.transcribe(tone(), language="hi", **extra)
    assert failed.value.code == -7 and str(failed.value) == "whisper.cpp failed (code -7)"
    assert c.decodes == [-7] and len(c.texts[0].split()) == words   # its words when it failed
    # The code is each call's own: the next decode ends normally and gives all its words, with
    # the probability whisper.cpp gave their tokens.
    segs = c.engine.transcribe(tone(), language="hi")
    assert [seg.text for seg in segs] == [phrase_for(tone())]
    assert segs[0].probability == pytest.approx(0.9)
    assert c.decodes == [-7, 0]


def test_a_decode_told_to_stop_is_no_failure_and_ends_as_before(monkeypatch, tmp_path):
    """whisper.cpp ends a call that its abort callback stopped with a code that is not 0 too. That
    is no failure: the engine hands back what was decoded, and `_decode` ends with
    `DecodeAborted`, as before."""
    c = CppStandIn(monkeypatch, tmp_path, script=[(2, -6), (2, -6)])
    segs = c.engine.transcribe(tone(), language="hi", abort_callback=lambda: True)
    assert [seg.text for seg in segs] == [" ".join(phrase_for(tone()).split()[:2])]
    with pytest.raises(DecodeAborted):
        make(c.engine)._decode(tone(), language="hi", prompt=None, vad_filter=False,
                               abort=lambda: True)
    assert c.decodes == [-6, -6]


@pytest.mark.parametrize("words", [2, 0])
def test_a_dictation_whisper_cpp_fails_on_raises_instead_of_giving_a_text_with_a_hole(
        monkeypatch, tmp_path, words):
    c = CppStandIn(monkeypatch, tmp_path, script=[(words, -7)])
    tr = make(c.engine)
    with pytest.raises(whispercpp.WhisperCppFailed):
        tr.transcribe(tone(), SR, "hi")
    # The same dictation again, and whisper.cpp does not fail: all of it.
    assert phrase_for(tone()).split()[-1] in tr.transcribe(tone(), SR, "hi").text
    assert c.decodes == [-7, 0]


def test_a_language_step_whisper_cpp_fails_raises_and_the_background_decodes_as_hindi(
        monkeypatch, tmp_path, capsys):
    c = CppStandIn(monkeypatch, tmp_path, detect_codes=[-3])
    with pytest.raises(whispercpp.WhisperCppFailed):
        c.engine.top_language(tone())
    assert c.engine.top_language(tone()) == "hi" and c.detects == [-3, 0]
    c.detect_codes = [-6]   # told to stop: no failure, and no language
    assert c.engine.top_language(tone(), lambda: True) is None
    tr = make(c.engine)
    c.detect_codes = [-3, -3]
    assert tr._live_detect(tone()) == "hi" and tr._live_detect(tone()) == "hi"
    assert capsys.readouterr().err.count(
        "background language detection failed (WhisperCppFailed)") == 1


def test_the_copy_of_pywhispercpps_call_keeps_the_code_of_a_parallel_decode_too(
        monkeypatch, tmp_path):
    """Sayso never asks for `n_processors`; the copy still does what pywhispercpp's own does."""
    c = CppStandIn(monkeypatch, tmp_path, script=[(None, -7)])
    c.engine.model.transcribe(tone(), n_processors=2)
    assert c.parallel == 1 and c.engine.last_code == -7


def _segments_seen(segs):
    return [(s.t0, s.t1, s.text, None if math.isnan(s.probability) else s.probability)
            for s in segs]


@pytest.mark.parametrize("extract_probability", [True, False])
@pytest.mark.parametrize("n_processors", [None, 2])
@pytest.mark.parametrize("words, code", [(None, 0), (2, -7), (0, -7)])
def test_the_copy_does_what_pywhispercpps_own_call_does_and_only_keeps_the_code(
        monkeypatch, tmp_path, extract_probability, n_processors, words, code):
    """`CodeKeepingModel._transcribe` replaces pywhispercpp's `Model._transcribe`. Side by side
    on the same audio, the two take the same arguments, make the same calls into whisper.cpp
    with the same arguments, and give the same segments, probabilities included; the copy also
    keeps the code. A pywhispercpp whose method changes in any of these makes them differ here."""
    c = CppStandIn(monkeypatch, tmp_path, script=[(words, code), (words, code)])
    model = c.engine.model
    own, copy = type(model).__base__._transcribe, type(model)._transcribe
    assert own is not copy

    def taken(f):
        return [(p.name, p.kind, p.default) for p in inspect.signature(f).parameters.values()]

    assert taken(own) == taken(copy)
    audio = tone()
    c.calls.clear()
    theirs = own(model, audio, n_processors=n_processors, extract_probability=extract_probability)
    their_calls = list(c.calls)
    c.calls.clear()
    model.last_code = None
    ours = copy(model, audio, n_processors=n_processors, extract_probability=extract_probability)
    assert c.calls == their_calls and their_calls
    assert _segments_seen(ours) == _segments_seen(theirs)
    assert c.decodes == [code, code] and c.engine.last_code == code
    if extract_probability and ours:
        assert ours[0].probability == pytest.approx(0.9)


def test_pywhispercpp_still_decodes_through_the_call_sayso_replaces():
    """`PyWhisperCppEngine` keeps `whisper_full`'s code with its own copy of `Model._transcribe`.
    A pywhispercpp that stops calling it, or a binding that stops returning the code, must fail
    here and not hide a failed decode in a dictation. Needs the extra."""
    pytest.importorskip("pywhispercpp")
    import _pywhispercpp as pw
    from pywhispercpp.model import Model

    assert "self._transcribe(" in inspect.getsource(Model.transcribe)
    for call in (pw.whisper_full, pw.whisper_full_parallel):
        assert call.__doc__.splitlines()[0].endswith("-> int")
    assert callable(Model._get_segments)


# ---- probe, warm-up, load ---------------------------------------------------------------------

@pytest.mark.parametrize("words", [2, 0])
def test_a_repetition_retry_whisper_cpp_fails_on_keeps_the_whole_first_decode_at_key_up(
        monkeypatch, tmp_path, capsys, words):
    """The first decode was whole; the retry it looked repetitive enough for fails. At key-up
    the dictation keeps the first decode, as when a retry does not repeat less. In the
    background the piece's decode raises, so key-up decodes it again and the text is the one
    the setting off gives."""
    c = CppStandIn(monkeypatch, tmp_path, script=[(None, 0), (words, -7)] * 2)
    tr = make(c.engine)
    monkeypatch.setattr(whispercpp, "_looped", lambda texts: 99)   # every decode has a loop
    segs, _ = tr._decode(tone(), language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == [phrase_for(tone())] and c.decodes == [0, -7]
    err = capsys.readouterr().err
    assert err.count("repetition retry failed (whisper.cpp code -7); the first decode is kept") == 1
    assert not any(word in err for word in phrase_for(tone()).split())   # never a word
    with pytest.raises(whispercpp.WhisperCppFailed):
        tr._decode(tone(), language="hi", prompt=None, vad_filter=False, abort=lambda: False)
    assert c.decodes == [0, -7, 0, -7] and capsys.readouterr().err == ""


def test_a_warm_up_probe_whisper_cpp_fails_on_raises_and_the_next_start_warms_up(
        monkeypatch, tmp_path):
    """The start ends with an error (the app: "Something went wrong", `test_app_engine.py`);
    Try Again warms up again, and with whisper.cpp working, the start goes through."""
    c = CppStandIn(monkeypatch, tmp_path, script=[(0, -7)])
    with pytest.raises(whispercpp.WhisperCppFailed):
        make(c.engine).warmup()
    assert make(c.engine).warmup() >= 0 and c.decodes == [-7, 0]


def test_a_pywhispercpp_that_skips_the_replaced_method_says_so_at_the_warm_up(
        monkeypatch, tmp_path):
    """A pywhispercpp whose `transcribe` no longer calls `_transcribe` would hand back the first
    words of a failed decode with no word said. The engine sees that the code was never read."""
    import _pywhispercpp as pw

    c = CppStandIn(monkeypatch, tmp_path, script=[(2, -7)])
    own = type(c.engine.model).__base__   # pywhispercpp's `Model` (here the stand-in for it)

    def transcribe(self, media, **params):
        pw.whisper_full(self._ctx, self._params, media, media.size)
        return own._get_segments(self._ctx, 0, pw.whisper_full_n_segments(self._ctx), True)

    monkeypatch.setattr(own, "transcribe", transcribe)
    with pytest.raises(whispercpp.WhisperCppUnchecked):
        c.engine.transcribe(tone(), language="hi")
    with pytest.raises(whispercpp.WhisperCppUnchecked):
        make(c.engine).warmup()
    with pytest.raises(whispercpp.WhisperCppUnchecked):
        c.engine.top_language(tone())
    assert len(c.decodes) == 3 and c.decodes[0] == -7   # each call did reach whisper.cpp


def test_a_model_is_freed_as_soon_as_its_engine_is(monkeypatch, tmp_path):
    """No reference loop between the engine and its model: `scripts/speed_whispercpp.py` loads
    one model after another and counts on the one before being gone."""
    import gc
    import weakref

    c = CppStandIn(monkeypatch, tmp_path)
    c.engine.transcribe(tone(), language="hi")
    model = weakref.ref(c.engine.model)
    was_on = gc.isenabled()
    gc.disable()   # freed by its count of references alone, not by a later collection
    try:
        c.engine = None
        assert model() is None
    finally:
        if was_on:
            gc.enable()


def test_the_probe_is_a_tiny_decode_with_no_ladder():
    e = Engine()
    tr = make(e)
    assert tr.warmup() >= 0
    n, p = e.calls[0]
    assert n == int(MIN_DECODE_S * SR) and p["max_tokens"] <= 4
    assert p["temperature_inc"] == 0.0 and p["single_segment"] is True


def test_the_model_loads_once_and_lazily():
    loads = []
    tr = WhisperCppTranscriber("medium-q5_0", PROMPT, 5,
                               model_factory=lambda *a: loads.append(1) or Engine())
    assert loads == [] and tr.gpu is None
    tr.transcribe(tone(), SR, "en")
    tr.transcribe(tone(), SR, "en")
    assert loads == [1]


def test_the_default_factory_is_not_called_at_construction(monkeypatch, tmp_path):
    monkeypatch.setattr(whispercpp, "ensure_model",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")))
    WhisperCppTranscriber("medium-q5_0", PROMPT, 5, models_directory=tmp_path)


def test_default_factory_fetches_with_the_progress_callback_then_loads(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(whispercpp, "ensure_model",
                        lambda name, folder, progress: seen.update(name=name, folder=folder,
                                                                   progress=progress) or tmp_path / "m.bin")
    monkeypatch.setattr(whispercpp, "PyWhisperCppEngine",
                        lambda path, **kw: SimpleNamespace(gpu=True, path=path, kw=kw))
    cb = lambda p: None  # noqa: E731
    tr = WhisperCppTranscriber("medium-q5_0", PROMPT, 3, models_directory=tmp_path, n_threads=4,
                               progress=cb)
    engine = tr._get_model()
    assert seen == {"name": "medium-q5_0", "folder": tmp_path, "progress": cb}
    assert engine.kw == {"beam_size": 3, "use_gpu": True, "n_threads": 4}
    assert read_load_status(tmp_path) == {"model": "medium-q5_0", "gpu": True,
                                          "pywhispercpp": whispercpp.pywhispercpp_version()}


# ---- Metal -------------------------------------------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures"
# Captured from a real run on the GitHub macos-15 runner (run 50477336473, pywhispercpp 1.5.1):
# the device and backend lines of a Metal load that worked, for the two models.
METAL_TURBO = (FIXTURES / "whispercpp_metal_vm_turbo.log").read_text(encoding="utf-8")
METAL_MEDIUM = (FIXTURES / "whispercpp_metal_vm_medium.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("log, expect", [
    (METAL_TURBO, True),
    (METAL_MEDIUM, True),
    ("whisper_init_with_params_no_state: use gpu    = 0\n", False),
    ("whisper_backend_init_gpu: no GPU found\n", False),
    ("ggml_metal_init: failed to initialize Metal\n", False),
    ("ggml_metal_init: error: failed to create the Metal device\n", False),
    ("ggml_metal_device_init: failed to create command queue\n", False),
    ("ggml_metal_library_init: error: failed to compile the library\n", False),
    ("whisper_init_with_params_no_state: failed to initialize the gpu\n", False),
    ("whisper_model_load: loading model\n", None),
    ("whisper_init_with_params_no_state: use gpu    = 1\n", None),     # asked for, not shown
    ("ggml_metal_init: allocating\n", None),                          # starts, proves nothing
    ("", None)])
def test_parse_gpu(log, expect):
    assert parse_gpu(log) is expect


def test_gpu_note_is_silent_when_metal_is_in_use():
    tr = make(Engine(gpu=True))
    tr._get_model()
    assert tr.gpu is True and tr.gpu_note() == ""


def test_gpu_note_says_so_when_metal_did_not_start():
    tr = make(Engine(gpu=False))
    tr._get_model()
    assert "CPU" in tr.gpu_note()


def test_gpu_note_is_silent_when_the_gpu_was_turned_off():
    tr = make(Engine(gpu=False), use_gpu=False)
    tr._get_model()
    assert tr.gpu_note() == ""


def test_an_unknown_gpu_state_says_it_does_not_know():
    tr = make(Engine(gpu=None))
    tr._get_model()
    assert "did not say" in tr.gpu_note()


def test_load_status_round_trips_and_survives_a_bad_file(tmp_path):
    write_load_status(tmp_path, "medium-q5_0", False)
    assert read_load_status(tmp_path)["gpu"] is False
    (tmp_path / whispercpp.LOAD_STATUS_FILE).write_text("{not json", encoding="utf-8")
    assert read_load_status(tmp_path) is None
    assert read_load_status(tmp_path / "missing") is None


def test_a_status_write_into_a_missing_folder_is_silent(tmp_path):
    write_load_status(tmp_path / "nope", "medium-q5_0", True)


def test_say_progress_prints_one_line_per_ten_percent():
    import io
    out = io.StringIO()
    cb = whispercpp.say_progress(out)
    from sayso.stt.models import Progress
    for done in range(0, 101, 5):
        cb(Progress("m", "download", done, 100))
    cb(Progress("m", "done", 100, 100))
    lines = out.getvalue().splitlines()
    assert lines[0] == "m: downloading 0%" and lines[-1] == "m: ready" and len(lines) == 12


def test_a_failure_after_a_start_up_line_is_still_off():
    log = METAL_TURBO + "ggml_metal_init: failed to compile pipeline kernel_mul_mm\n"
    assert parse_gpu(log) is False


def test_the_captured_logs_carry_only_device_lines():
    # They are fixtures, committed: nothing in them is a path, a user or a text.
    for log in (METAL_TURBO, METAL_MEDIUM):
        assert "Users" not in log and "loading model from" not in log


# ---- a character cut between two segments ------------------------------------------------------

BAD = "\ufffd"


def test_a_half_character_at_the_end_of_a_segment_is_merged_into_the_next():
    e = Engine([raw("हाँ " + BAD, 0, 100, 0.8), raw(BAD + "ठीक है", 100, 200, 0.6)])
    segs, _ = make(e)._decode(tone(), language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == ["हाँठीक है"]
    assert segs[0].start == 0.0 and segs[0].end == 2.0
    assert segs[0].avg_logprob == pytest.approx((math.log(0.8) + math.log(0.6)) / 2)


def test_a_half_character_followed_by_a_clean_segment_joins_with_a_space():
    e = Engine([raw("हाँ " + BAD, 0, 100), raw("ठीक है", 100, 200)])
    segs, _ = make(e)._decode(tone(), language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == ["हाँ ठीक है"]


def test_a_half_character_in_the_last_segment_is_stripped():
    e = Engine([raw("ठीक है", 0, 100), raw("हाँ " + BAD, 100, 200)])
    segs, _ = make(e)._decode(tone(), language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == ["ठीक है", "हाँ"]


def test_a_segment_that_was_only_a_half_character_vanishes():
    e = Engine([raw("ठीक है", 0, 100), raw(BAD, 100, 200)])
    segs, _ = make(e)._decode(tone(), language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == ["ठीक है"]


def test_no_replacement_character_reaches_the_paste():
    e = Engine([raw("हाँ " + BAD, 0, 100), raw(BAD + BAD + "ठीक" + BAD + " है", 100, 200),
                raw("ok " + BAD, 200, 300)])
    t = make(e).transcribe(tone(), SR, "hi")
    assert BAD not in t.text and t.text


# ---- the second signal for a stock phrase ------------------------------------------------------

def quiet(seconds=3.0):
    return np.random.default_rng(1).normal(0, 0.001, int(seconds * SR)).astype(np.float32)


def test_an_unsure_stock_phrase_over_a_quiet_clip_is_dropped_without_no_speech_prob():
    e = Engine([raw(" Thank you.", 0, 200, p=0.3)])         # logprob -1.2, under the limit
    t = make(e).transcribe(quiet(), SR, "en")
    assert t.text == "" and make(e).name == "whispercpp"


def test_the_proxy_is_set_only_on_the_flagged_segment():
    e = Engine([raw(" Thank you.", 0, 100, p=0.3), raw(" real words here", 100, 200, p=0.9)])
    segs, _ = make(e)._decode(quiet(), language="en", prompt=None, vad_filter=False)
    assert [s.no_speech_prob for s in segs] == [NO_SPEECH_PROB_SILENT, None]


def test_an_unsure_stock_phrase_at_the_edge_of_a_longer_clip_over_quiet_audio_is_dropped():
    audio = np.concatenate([tone(2.0), quiet(2.0)])
    e = Engine([raw(" the meeting is at noon", 0, 200, p=0.9), raw(" Thank you.", 200, 400, p=0.3)])
    t = make(e).transcribe(audio, SR, "en")
    assert t.text == "the meeting is at noon" and t.edge_phrases_dropped == 1


def test_a_confident_stock_phrase_over_quiet_audio_is_kept():
    e = Engine([raw(" Thank you.", 0, 200, p=0.9)])        # sure of itself: no flag
    segs, _ = make(e)._decode(quiet(), language="en", prompt=None, vad_filter=False)
    assert segs[0].no_speech_prob is None


def test_an_unsure_stock_phrase_over_real_speech_audio_is_kept():
    e = Engine([raw(" Thank you.", 0, 200, p=0.3)])
    t = make(e).transcribe(tone(2.0), SR, "en")
    assert t.text == "Thank you."


def test_an_unsure_phrase_that_is_not_a_stock_phrase_is_kept_even_over_quiet_audio():
    e = Engine([raw(" send the report", 0, 200, p=0.3)])
    segs, _ = make(e)._decode(quiet(), language="en", prompt=None, vad_filter=False)
    assert segs[0].no_speech_prob is None


def synthetic_speech(seconds=1.5):
    """Short synthetic speech: one 0.4 s voiced burst in a quiet clip, 27% voiced. That is over the
    guards' 10% silence test but under the old 30% proxy limit, so the first version blanked it."""
    out = quiet(seconds)
    out[int(0.5 * SR):int(0.9 * SR)] = tone(0.4)
    return out


@pytest.mark.parametrize("p", [0.5, 0.42, 0.38])        # logprob -0.69, -0.87, -0.97
def test_short_real_speech_that_sounds_like_a_stock_phrase_is_not_blanked(p):
    audio = synthetic_speech()
    e = Engine([raw(" Thank you.", 0, 150, p=p)])
    t = make(e).transcribe(audio, SR, "en")
    assert t.text == "Thank you." and t.no_speech_prob is None


def test_short_unsure_stock_phrase_over_voiced_audio_is_kept_even_at_a_very_low_logprob():
    e = Engine([raw(" Thank you.", 0, 150, p=0.1)])
    segs, _ = make(e)._decode(synthetic_speech(), language="en", prompt=None, vad_filter=False)
    assert segs[0].no_speech_prob is None


def voiced_clip(seconds, voiced_frames):
    """A quiet clip with `voiced_frames` 30 ms frames of loud tone starting at 0.5 s."""
    out = quiet(seconds)
    frame = int(0.03 * SR)
    start = 17 * frame                                # on a frame boundary, about 0.5 s
    out[start:start + voiced_frames * frame] = 0.3
    return out


def flagged(text, logprob, audio, start=0.0, end=None):
    end = len(audio) / SR if end is None else end
    seg = whispercpp.Seg(text, start, end, logprob, None)
    return WhisperCppTranscriber._flag_quiet_stock_phrases([seg], audio)[0].no_speech_prob \
        == NO_SPEECH_PROB_SILENT


def test_a_stock_phrase_over_a_quiet_clip_needs_a_much_lower_logprob():
    assert not flagged(" Thank you.", -0.87, quiet(1.5))
    assert flagged(" Thank you.", -1.61, quiet(1.5))


@pytest.mark.parametrize("end", [2.99, 3.0, 3.01, 6.0])
def test_the_limit_does_not_depend_on_how_long_whisper_stretched_the_segment(end):
    """Whisper stretches a segment over trailing silence: 0.1 s of voice can sit in a 3 s segment.
    Real speech at -0.6 is kept at every length, and a very unsure one is flagged at every length."""
    audio = voiced_clip(end, 3)                       # 0.09 s voiced
    assert not flagged(" Thank you.", -0.6, audio, 0.0, end)
    assert flagged(" Thank you.", -1.3, audio, 0.0, end)


def test_the_limit_itself_is_exclusive_at_minus_1_1():
    audio = quiet(1.5)
    assert not flagged(" Thank you.", -1.1, audio)
    assert flagged(" Thank you.", -1.1001, audio)


@pytest.mark.parametrize("frames", [9, 10, 11])
def test_the_audio_test_is_the_guards_own_at_the_ten_percent_boundary(frames):
    audio = voiced_clip(3.0, frames)                  # 100 frames: 9, 10 and 11 voiced
    from sayso.stt.guards import is_mostly_silent
    assert flagged(" Thank you.", -1.3, audio) == is_mostly_silent(audio)
    assert flagged(" Thank you.", -1.3, voiced_clip(3.0, 9))
    assert not flagged(" Thank you.", -1.3, voiced_clip(3.0, 11))


def test_a_long_window_with_over_a_second_voiced_is_not_flagged_even_under_ten_percent():
    """The guard needs the voiced time under 1 s AND the fraction under 10%. 1.5 s voiced in a
    20 s segment is 7.5%, so a fraction-only test would flag it."""
    audio = voiced_clip(20.0, 50)
    from sayso.stt.guards import SILENT_MAX_VOICED_S, voiced_seconds
    assert voiced_seconds(audio) > SILENT_MAX_VOICED_S and voiced_seconds(audio) / 20.0 < 0.10
    assert not flagged(" Thank you.", -1.5, audio)


def test_a_hindi_stock_phrase_follows_the_same_rule():
    import unicodedata
    for word in ("धन्यवाद", "शुक्रिया।"):
        text = unicodedata.normalize("NFC", " " + word)
        assert flagged(text, -1.3, quiet(1.5))
        assert not flagged(text, -0.9, quiet(1.5))
        assert not flagged(text, -1.3, voiced_clip(1.5, 9))     # 18% voiced: speech


def test_a_confident_stock_phrase_over_a_short_mostly_quiet_clip_is_kept_by_the_whole_clip_guard():
    """The gold-parity blank: 1.5 s, 0.12 s voiced (8%), a stock phrase as the whole transcript,
    logprob -0.69. The segment proxy did not fire; the shared whole-clip guard did."""
    audio = voiced_clip(1.5, 4)                      # 0.12 s voiced
    t = make(Engine([raw(" Thank you.", 0, 150, p=math.exp(-0.69))])).transcribe(audio, SR, "en")
    assert t.text == "Thank you." and t.no_speech_prob is None


def test_the_same_clip_with_a_very_unsure_stock_phrase_is_blanked():
    audio = voiced_clip(1.5, 4)
    tr = make(Engine([raw(" Thank you.", 0, 150, p=math.exp(-1.5))]))
    t = tr.transcribe(audio, SR, "en")
    assert t.text == "" and tr.last_reason == "silence_phrase"


def test_a_hindi_stock_phrase_gets_the_same_whole_clip_treatment():
    audio = voiced_clip(1.5, 4)
    assert make(Engine([raw(" शुक्रिया।", 0, 150, p=math.exp(-0.69))])).transcribe(
        audio, SR, "hi").text == "शुक्रिया।"
    assert make(Engine([raw(" शुक्रिया।", 0, 150, p=math.exp(-1.5))])).transcribe(
        audio, SR, "hi").text == ""


def test_a_confident_stock_phrase_over_true_silence_is_blanked():
    tr = make(Engine([raw(" Thank you.", 0, 150, p=math.exp(-0.4))]))
    t = tr.transcribe(quiet(1.5), SR, "en")
    assert t.text == "" and tr.last_reason == "silence_phrase"


@pytest.mark.parametrize("frames,blanked", [(0, True), (1, True), (2, True), (3, False), (4, False)])
def test_the_nil_voice_tier_ends_between_two_and_three_voiced_frames(frames, blanked):
    audio = voiced_clip(1.5, frames)
    tr = make(Engine([raw(" Thank you.", 0, 150, p=math.exp(-0.4))]))
    assert (tr.transcribe(audio, SR, "en").text == "") is blanked


def test_with_no_probability_at_all_a_quiet_clip_is_still_blanked():
    tr = make(Engine([raw(" Thank you.", 0, 150, p=None)]))
    t = tr.transcribe(voiced_clip(1.5, 4), SR, "en")
    assert t.text == "" and tr.last_reason == "silence_phrase"
    assert make(Engine())._keeps_dictated_phrase(" Thank you.", None, voiced_clip(1.5, 4)) is False


def test_both_backends_share_one_doubt_limit():
    from sayso.stt.whisper_local import WhisperLocalTranscriber
    assert WhisperLocalTranscriber.whole_clip_doubt_logprob == -1.1
    assert WhisperCppTranscriber.whole_clip_doubt_logprob == whispercpp.STOCK_LOW_LOGPROB


def test_known_gap_stock_phrase_over_loud_non_speech_is_kept():
    """The residual gap, pinned: "Thank you." written over loud noise (a door slam, music) has
    plenty of voiced frames, so neither signal flags it. faster-whisper has the same gap whenever
    its no_speech_prob stays low. If this starts failing, the gap was closed: update the
    docstring in whispercpp.py and delete this test."""
    loud_noise = np.random.default_rng(2).normal(0, 0.2, 3 * SR).astype(np.float32)
    e = Engine([raw(" Thank you.", 0, 300, p=0.3)])
    t = make(e).transcribe(loud_noise, SR, "en")
    assert t.text == "Thank you."


# ---- avg_logprob is not faster-whisper's -------------------------------------------------------

def test_this_backend_says_its_logprob_is_not_the_calibrated_one():
    from sayso.stt.whisper_local import WhisperLocalTranscriber
    assert WhisperLocalTranscriber.logprob_calibrated is True
    assert WhisperCppTranscriber.logprob_calibrated is False


def test_whispercpp_cannot_be_the_remote_fallback_until_the_floor_is_recalibrated():
    from sayso.stt.remote import RemoteTranscriber
    with pytest.raises(ValueError, match="recalibrate|Recalibrate"):
        RemoteTranscriber("https://x", 5, "", 5, fallback=make(Engine()))


def test_the_avg_logprob_floor_gate_still_names_only_the_faster_whisper_fallback():
    import inspect
    from sayso import session
    src = inspect.getsource(session)
    assert "FALLBACK_NAME and transcript.avg_logprob is not None" in src


# ---- what is a loop, and what is speech ---------------------------------------------------------

NATURAL_HINDI = [
    "कल की मीटिंग में हमने तय किया कि अगले हफ्ते तक रिपोर्ट तैयार हो जाएगी।",
    "क्लाइंट ने बजट के बारे में कुछ सवाल पूछे, और मैंने कहा कि हम शाम तक जवाब भेज देंगे।",
    "आप चाहें तो मैं पूरा प्लान एक बार फिर से समझा देता हूँ, ताकि कोई भ्रम न रहे।",
    "टीम के बाकी लोग भी इस काम में हाथ बँटाएँगे, लेकिन ज़िम्मेदारी मेरी ही रहेगी।",
    "सबसे पहले हमें पुराने आँकड़े जाँचने होंगे, फिर नए आँकड़ों से उनका मिलान करना होगा।",
    "अगर कहीं कोई गड़बड़ी दिखे तो तुरंत बता देना, क्योंकि समय बहुत कम बचा है।",
    "मौसम आज सुबह से ही खराब था, इसलिए दफ़्तर पहुँचने में काफ़ी देर हो गई।",
    "मुझे लगता है कि हमें नई वेबसाइट का डिज़ाइन दोबारा देखना चाहिए, वह थोड़ा पुराना लगता है।",
    "पिछले महीने की बिक्री उम्मीद से बेहतर रही, खासकर दिल्ली और पुणे के बाज़ारों में।",
    "शुक्रवार को सब लोग जल्दी निकल सकते हैं, बशर्ते सारे ज़रूरी काम खत्म हो जाएँ।",
    "ग्राहक सेवा विभाग को एक नया प्रशिक्षण देना होगा, ताकि शिकायतें जल्दी सुलझ सकें।",
    "आख़िर में, मैं सभी का धन्यवाद करना चाहूँगा जिन्होंने इस प्रोजेक्ट में मेहनत की।"]


def test_long_natural_hindi_is_not_mistaken_for_a_loop():
    # 12 distinct sentences, ten seconds each: three to a 30 s window
    results = [raw(" " + text, i * 1000, i * 1000 + 900) for i, text in enumerate(NATURAL_HINDI)]
    e = Engine(results, [raw(" should never be asked for")])
    audio = np.tile(tone(10.0), 12)                          # 120 s
    segs, _ = make(e)._decode(audio, language="hi", prompt=None, vad_filter=False)
    assert len(e.calls) == 1 and [s.text for s in segs] == NATURAL_HINDI


def test_dense_natural_hindi_in_one_chunk_is_decoded_once():
    # Five sentences in 25 s. By their zlib ratio they were a loop, and every such chunk was decoded
    # twice.
    text = " ".join(NATURAL_HINDI[:5])
    e = Engine([raw(" " + text, 0, 2500)], [raw(" should never be asked for")])
    segs, _ = make(e)._decode(np.tile(tone(5.0), 5), language="hi", prompt=None, vad_filter=False,
                              chunk=True)
    assert len(e.calls) == 1 and [s.text for s in segs] == [text]


def test_a_hindi_loop_is_still_decoded_again():
    e = Engine([raw(" " + " ".join([NATURAL_HINDI[0]] * 4), 0, 2500)], [raw(" " + NATURAL_HINDI[0])])
    segs, _ = make(e)._decode(np.tile(tone(5.0), 5), language="hi", prompt=None, vad_filter=False,
                              chunk=True)
    assert [c[1]["temperature"] for c in e.calls] == [0.0, 0.4]
    assert [s.text for s in segs] == [NATURAL_HINDI[0]]


def test_a_loop_inside_one_window_still_retries_among_long_clean_text():
    results = [raw(" " + t, i * 1000, i * 1000 + 900) for i, t in enumerate(NATURAL_HINDI[:6])]
    results.append(raw(LOOP, 6000, 6900))
    e = Engine(results, [raw(" a clean sentence", 0, 100)])
    make(e)._decode(np.tile(tone(10.0), 7), language="hi", prompt=None, vad_filter=False)
    assert [c[1]["temperature"] for c in e.calls] == [0.0, 0.4]


@pytest.mark.parametrize("words, times", [
    ("उसे दो दिन और चाहिए", 4), ("और दो पुराने वाले", 5), ("send it to the whole team", 3),
    ("हाँ", 16), ("ठीक है,", 9), (" ".join(NATURAL_HINDI[8].split()[:9]), 3),
    (NATURAL_HINDI[7], 3)])
def test_a_loop_beside_ordinary_sentences_is_found(words, times):
    loop = " ".join([words] * times)
    for texts in (NATURAL_HINDI[:4] + [loop], [loop] + NATURAL_HINDI[:4],
                  NATURAL_HINDI[:2] + [words] * times + NATURAL_HINDI[2:4]):
        assert len(loop) - 1 <= whispercpp._looped(texts) <= len(loop) + 1


@pytest.mark.parametrize("text", [
    "हाँ, हाँ, हाँ, ठीक है, ठीक है, ठीक है।", "नहीं नहीं नहीं नहीं नहीं, ऐसा नहीं है।", "wait... wait... wait...",
    "Yes, yes, yes, yes, yes, I will do it.", "मैं कल नहीं आऊँगा। मैं कल नहीं आऊँगा। मैं कल नहीं आऊँगा।",
    " ".join(NATURAL_HINDI[:1] * 2 + ["यही बात है।"]), "", "-" * 59])
def test_words_people_say_again_are_no_loop(text):
    assert whispercpp._looped([text]) == 0


def each(line, items):
    return [line.replace("_", item) for item in items.split("|")]


SPOKEN_LISTS = {
    "rooms": each("_ का काम पूरा हो गया है।", "रसोई|छत|बिजली|पानी|दीवार|फर्श|बाथरूम|बालकनी|सीढ़ी"),
    "calls": each("_ को call करना है।", "राहुल|नेहा|अमित|पूजा|संजय|कविता|विकास|अंजलि|मनोज|दीपा"),
    "shopping": each("एक किलो _,", "आलू|प्याज|टमाटर|गोभी|गाजर|मटर|बैंगन|भिंडी|पालक|मूली|खीरा|कद्दू"),
    "prices": each("_ रुपये किलो,", "आलू 30|प्याज 40|टमाटर 60|गोभी 35|गाजर 50|मटर 80|भिंडी 70"),
    "numbers": each("कमरा नंबर _ साफ हो गया है।", "1|2|3|4|5|6|7|8|9|10|11|12"),
    "days": each("_ को team के साथ meeting है।", "सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार"),
    "status": each("The _ page is done.", "home|login|search|payment|profile|help|contact|sign up"),
    "expenses": each("_ रुपये,", "चाय के बीस|समोसे के तीस|ऑटो के पचास|दूध के साठ|फल के अस्सी|दवाई के तीन सौ"),
    "invoices": each("Invoice _ is paid,", "101|102|103|104|105|106|107|108|109|110|111|112")}


@pytest.mark.parametrize("name", SPOKEN_LISTS)
def test_a_spoken_list_whose_lines_end_alike_is_no_loop(name):
    # By its zlib ratio every one of them was, and it was decoded twice.
    lines = SPOKEN_LISTS[name]
    e = Engine([raw(" " + t, i * 200, i * 200 + 190) for i, t in enumerate(lines)],
               [raw(" should never be asked for")])
    segs, _ = make(e)._decode(tone(24.0), language="hi", prompt=None, vad_filter=False, chunk=True)
    assert len(e.calls) == 1 and [s.text for s in segs] == lines


ORDINARY = {
    "hindi": NATURAL_HINDI,
    "english": ["We looked at the numbers for the last quarter and they are better than we thought.",
                "The team in Pune will take over the support calls from the first of the month.",
                "Could you send me the final version of the contract before the end of the day?",
                "I will be out of the office on Thursday, so please call Meera if it is urgent.",
                "There are three open points: the price, the delivery date and the name on the box."],
    "hinglish": ["कल की meeting में client ने budget के बारे में पूछा, तो मैंने कहा कि शाम तक email कर दूँगी।",
                 "Design team ने नया logo भेजा है, लेकिन color थोड़ा dark लग रहा है।",
                 "Server बार बार down हो रहा है, IT वालों को बोलो कि आज ही check करें।",
                 "Friday को half day है, इसलिए report Thursday तक submit करनी पड़ेगी।",
                 "Payment का status अभी pending दिखा रहा है, bank से एक बार confirm कर लो।"]}


@pytest.mark.parametrize("kind", ORDINARY)
def test_ordinary_sentences_are_no_loop(kind):
    for first in range(len(ORDINARY[kind])):
        assert whispercpp._looped((ORDINARY[kind] * 2)[first:first + 5]) == 0


# ---- one whisper.cpp context: one call at a time -----------------------------------------------

class BarrierEngine:
    """Every call waits at a two-party barrier. Two calls inside at once trip it; a call alone
    times out. So `overlapped` is True exactly when the engine was entered concurrently."""

    def __init__(self):
        self.barrier = threading.Barrier(2)
        self.overlapped = False
        self.gpu = True

    def _enter(self):
        try:
            self.barrier.wait(timeout=0.4)
            self.overlapped = True
        except threading.BrokenBarrierError:
            self.barrier.reset()

    def transcribe(self, audio, **params):
        self._enter()
        return [raw(" hello")]

    def language_probs(self, audio):
        self._enter()
        return {"hi": 0.9}

    def top_language(self, audio, abort=None):
        self._enter()
        return "hi"


def _run_both(tr, other=None):
    other = other or (lambda: tr._language_probs(tone()))
    threads = [threading.Thread(target=lambda: tr._decode(tone(), language="en", prompt=None,
                                                          vad_filter=False)),
               threading.Thread(target=other)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)


def test_a_decode_and_a_language_probe_never_run_at_the_same_time():
    engine = BarrierEngine()
    _run_both(make(engine))
    assert engine.overlapped is False


def test_a_decode_and_a_background_language_detection_never_run_at_the_same_time():
    engine = BarrierEngine()
    tr = make(engine)
    _run_both(tr, lambda: tr.live_piece_language(tone(), "hi"))
    assert engine.overlapped is False


def test_the_barrier_engine_does_catch_an_overlap_when_the_lock_is_removed():
    class NoLock:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    engine = BarrierEngine()
    tr = make(engine)
    tr._run_lock = NoLock()
    _run_both(tr)
    assert engine.overlapped is True


# ---- the status file is written atomically -----------------------------------------------------

def test_the_load_status_is_renamed_into_place_and_leaves_no_temp_file(tmp_path, monkeypatch):
    calls = []
    real = whispercpp.os.replace
    monkeypatch.setattr(whispercpp.os, "replace", lambda a, b: (calls.append((a, b)), real(a, b))[1])
    write_load_status(tmp_path, "medium-q5_0", True)
    assert [b.name for _, b in calls] == [whispercpp.LOAD_STATUS_FILE]
    assert [f.name for f in tmp_path.iterdir()] == [whispercpp.LOAD_STATUS_FILE]
    assert json.loads((tmp_path / whispercpp.LOAD_STATUS_FILE).read_text())["gpu"] is True


def test_a_failed_status_write_leaves_the_old_file_and_no_temp(tmp_path, monkeypatch):
    write_load_status(tmp_path, "medium-q5_0", True)
    monkeypatch.setattr(whispercpp.os, "replace",
                        lambda a, b: (_ for _ in ()).throw(OSError("full")))
    write_load_status(tmp_path, "large-v3-turbo", False)
    assert read_load_status(tmp_path)["model"] == "medium-q5_0"
    assert [f.name for f in tmp_path.iterdir()] == [whispercpp.LOAD_STATUS_FILE]


def _pattern_clip(seconds, runs, gap):
    out = quiet(seconds)
    frame = int(0.03 * SR)
    f = 17
    for r in runs:
        out[f * frame:(f + r) * frame] = 0.3
        f += r + gap
    return out


@pytest.mark.parametrize("gap", [1, 2])
def test_a_gold_shaped_clip_with_runs_1_2_1_is_kept(gap):
    audio = _pattern_clip(1.5, [1, 2, 1], gap)
    t = make(Engine([raw(" Thank you.", 0, 150, p=math.exp(-0.63))])).transcribe(audio, SR, "en")
    assert t.text == "Thank you."
    assert make(Engine([raw(" Thank you.", 0, 150, p=math.exp(-1.5))])).transcribe(
        audio, SR, "en").text == ""


@pytest.mark.parametrize("name, audio", [
    ("aligned click", _pattern_clip(1.5, [1], 0)),
    ("two frame straddle", _pattern_clip(1.5, [2], 0)),
    ("two clicks over 150 ms apart", _pattern_clip(1.5, [1, 1], 6)),
])
def test_clicks_are_blanked_at_any_logprob(name, audio):
    for p in (math.exp(-0.2), math.exp(-0.63)):
        tr = make(Engine([raw(" Thank you.", 0, 150, p=p)]))
        assert tr.transcribe(audio, SR, "en").text == "", name


def _gold_quiet_clip():
    frame = 480
    out = np.random.default_rng(3).normal(0, 0.003, 50 * frame).astype(np.float32)
    levels = {0: 0.020, 8: 0.081, 9: 0.017, 29: 0.011,
              1: 0.0098, 7: 0.0082, 10: 0.0086, 28: 0.0100, 30: 0.0093, 31: 0.0085}
    for f, v in levels.items():
        out[f * frame:(f + 1) * frame] = v
    return out


def test_the_quiet_gold_shaped_clip_is_kept_when_confident_and_blanked_when_not():
    audio = _gold_quiet_clip()
    assert make(Engine([raw(" Thank you.", 0, 150, p=math.exp(-0.686))])).transcribe(
        audio, SR, "en").text == "Thank you."
    assert make(Engine([raw(" Thank you.", 0, 150, p=math.exp(-1.5))])).transcribe(
        audio, SR, "en").text == ""


@pytest.mark.parametrize("sigma", [0.002, 0.004])
def test_steady_noise_under_the_voice_level_is_blanked_at_any_logprob(sigma):
    audio = np.random.default_rng(5).normal(0, sigma, 24000).astype(np.float32)
    for p in (math.exp(-0.2), math.exp(-0.63)):
        assert make(Engine([raw(" Thank you.", 0, 150, p=p)])).transcribe(audio, SR, "en").text == ""


# ---- a reading that gives way to a dictation (Transcribe Again, sayso/again.py) ------------------

class Asking(Engine):
    """As whisper.cpp does, it asks whether to stop after each step, and gives what it has so far."""

    def transcribe(self, audio, **params):
        segments = super().transcribe(audio, **params)
        for done in range(3):
            if (params.get("abort_callback") or (lambda: False))():
                return segments[:done]
        return segments

    def top_language(self, audio, abort=None):
        top = super().top_language(audio, abort)
        return None if abort is not None and abort() else top


def second(engine, stop=lambda: False, **kw):
    """A transcriber as again.py takes it: over a model that is loaded, ended by `stop`."""
    tr = make(engine, **kw)
    tr._get_model()
    return tr.stoppable(stop)


def no_for(times):
    """A question whether to stop that says no this many times, and a list as long as it was asked."""
    asked = []
    return asked, lambda: asked.append(1) or len(asked) > times


def test_there_is_no_second_reading_before_the_model_is_loaded():
    loads = []
    tr = WhisperCppTranscriber("medium-q5_0", PROMPT, 5, model_factory=lambda *a: loads.append(a))
    assert tr.stoppable(lambda: False) is None and loads == []


# What a second reading can do: one decode, a language to find first, a decode that loops and is
# read again, English that came out in Devanagari and is read again, and a long clip in pieces whose
# language the quick look does not settle. (what it hears, the engine, seconds, language, decodes)
HELLO = [raw(" hello there")]
READINGS = {
    "short": ([HELLO], dict(top="hi"), 2, "hi", 1),
    "auto": ([HELLO], dict(top="en", probs={"en": 0.9, "hi": 0.05}), 2, "auto", 1),
    "loop": ([[raw(LOOP)], [raw(" a clean sentence")]], dict(top="hi"), 2, "hi", 2),
    "gibberish": ([[raw("शेले मोज़ दो पियार।")], [raw(" Shall I merge the PR?")]],
                  dict(top="hi", probs={"en": 0.99, "hi": 0.0}), 2, "hi", 2),
    "long": ([HELLO], dict(top="ta", probs={"hi": 0.2, "en": 0.1}), 70, "hi", 3),
}


@pytest.fixture
def three_pieces(monkeypatch):
    """Where the long clip is cut: after 22 and after 45 seconds."""
    monkeypatch.setattr("sayso.stt.chunking.speech_spans", lambda audio, rate=SR: [
        {"start": a * SR, "end": b * SR} for a, b in ((0, 22), (23, 45), (46, 70)) if b * SR <= len(audio)])


def reading(kind, stop=None):
    """(the engine, a reading of that kind) with `stop`, or as a dictation reads it."""
    results, engine, seconds, language, _ = READINGS[kind]
    e = Asking(*results, **engine)
    tr = make(e) if stop is None else second(e, stop)
    return e, lambda: tr.transcribe(tone(seconds), SR, language)


@pytest.mark.parametrize("kind", READINGS)
def test_a_second_reading_hears_what_a_dictation_hears(kind, three_pieces):
    """The same sound with the same settings. Only the question whether to stop goes along."""
    (dictation, first), (e, again) = reading(kind), reading(kind, lambda: False)
    a, b = first(), again()
    assert (a.text, a.language) == (b.text, b.language) and a.text
    assert len(e.calls) == READINGS[kind][-1]
    plain = [(n, {k: v for k, v in params.items() if k != "abort_callback"}) for n, params in e.calls]
    assert plain == dictation.calls and all("abort_callback" in params for _, params in e.calls)


@pytest.mark.parametrize("kind", READINGS)
def test_told_to_stop_a_second_reading_gives_no_text(kind, three_pieces, capsys):
    """At its first question, at its second, and so on, until a reading ends before it is told."""
    for allowed in range(200):
        asked, stop = no_for(allowed)
        _, read = reading(kind, stop)
        try:
            text = read().text
            break
        except DecodeAborted:
            continue
    assert text and allowed >= 4 and len(asked) == allowed
    assert capsys.readouterr().err == ""   # a dictation went first: nothing failed


@pytest.mark.parametrize("vote", ["works", "fails too"])
def test_a_language_step_that_fails_costs_a_second_reading_no_words_either(three_pieces, vote):
    """At the second of three pieces. A dictation reads that piece as Hindi and goes on."""
    class Fails(Asking):
        def top_language(self, audio, abort=None):
            top = super().top_language(audio, abort)
            if len(self.top_calls) == 2:
                raise RuntimeError("the mel step failed")
            return top

        def language_probs(self, audio):
            probs = super().language_probs(audio)
            if vote == "fails too":
                raise RuntimeError("the mel step failed")
            return probs

    e = Fails([raw(" one")], [raw(" two")], [raw(" three")], top="en", probs={"en": 0.9})
    assert second(e).transcribe(tone(70), SR, "hi").text == "one two three"
    assert [params["language"] for _, params in e.calls] == [
        "en", "en" if vote == "works" else "hi", "en"]
    assert (len(e.top_calls), len(e.lang_calls)) == (3, 1)


@pytest.mark.parametrize("step", ["_decode", "_language_probs", "_top_language"])
def test_a_second_reading_that_waited_for_the_model_looks_before_it_takes_it(step):
    """A dictation has the model and the next one is on its way: the reading behind them must not
    begin another encoder pass."""
    e, stopped = Engine(), threading.Event()
    tr, ended = second(e, stopped.is_set), []

    def read():
        kw = dict(language="hi", prompt=None, vad_filter=False) if step == "_decode" else {}
        try:
            getattr(tr, step)(tone(), **kw)
        except DecodeAborted:
            ended.append(step)

    with tr._run_lock:
        worker = threading.Thread(target=read, daemon=True)
        worker.start()
        worker.join(0.1)
        assert worker.is_alive()
        stopped.set()
    worker.join(5)
    assert ended == [step] and (e.calls, e.lang_calls, e.top_calls) == ([], [], [])


@pytest.mark.parametrize("top, votes", [("hi", 0), ("en", 0), ("ur", 0), ("ta", 1), (None, 1)])
def test_a_second_reading_finds_the_language_without_holding_up_the_key(top, votes):
    """`language_probs` keeps Python's GIL for an encoder pass, and a press would wait that long.
    So it is asked only when neither Hindi nor English nor Urdu is on top."""
    e = Engine(top=top, probs={"hi": 0.1, "en": 0.3})
    assert second(e)._detect_hi_or_en(tone()) == ("hi" if top in ("hi", "ur") else "en")
    assert (len(e.top_calls), len(e.lang_calls)) == (1, votes)


def test_a_short_clip_in_any_language_does_not_hold_up_the_key_either():
    """With `stt.language = "auto"` the language on top is all that a short clip needs."""
    e, read = reading("auto", lambda: False)
    assert read().text and (len(e.top_calls), e.lang_calls) == (1, [])


def test_the_language_of_a_dictation_is_found_as_before():
    e = Engine(top="hi", probs={"hi": 0.1, "en": 0.3})
    assert make(e)._detect_hi_or_en(tone()) == "en" and e.top_calls == []


def test_a_failed_repetition_retry_keeps_the_first_decode_in_a_second_reading_too(
        monkeypatch, tmp_path, capsys):
    c = CppStandIn(monkeypatch, tmp_path, script=[(None, 0), (2, -7)])
    monkeypatch.setattr(whispercpp, "_looped", lambda texts: 99)   # every decode has a loop
    segs, _ = second(c.engine)._decode(tone(), language="hi", prompt=None, vad_filter=False)
    assert [s.text for s in segs] == [phrase_for(tone())] and c.decodes == [0, -7]
    assert "the first decode is kept" in capsys.readouterr().err


def test_a_second_reading_leaves_nothing_behind_for_the_next_dictation(monkeypatch, tmp_path):
    """Neither its reasons nor its question whether to stop. pywhispercpp keeps every parameter of
    a call for the next one, so this goes through its real `Model`."""
    import _pywhispercpp as pw

    asks = []
    real = pw.assign_abort_callback
    monkeypatch.setattr(pw, "assign_abort_callback",
                        lambda params, fn: (asks.append(fn), real(params, fn))[1])
    c = CppStandIn(monkeypatch, tmp_path)
    tr = make(c.engine)
    tr._get_model()
    stopped = []
    again = tr.stoppable(lambda: bool(stopped))
    again.transcribe(tone(), SR, "hi")
    assert callable(asks[-1])
    stopped.append(1)
    with pytest.raises(DecodeAborted):
        again.transcribe(tone(), SR, "hi")
    again.last_reason = "prompt_echo"
    assert tr.transcribe(tone(), SR, "hi").text == phrase_for(tone())
    assert asks[-1] is None and tr.last_reason == "" and tr._stop is None
