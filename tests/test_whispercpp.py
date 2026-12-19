"""What is specific to the whisper.cpp backend: the compensations for what pywhispercpp does not
give us, the parameter set, the load facts. A fake engine stands in for pywhispercpp: no model is
loaded, no GPU is touched, no network."""
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

from sayso.stt import whispercpp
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
    def __init__(self, *results, probs=None, gpu=True):
        self.results = list(results) or [[raw(" hello")]]
        self.probs = {"hi": 0.9, "en": 0.05} if probs is None else probs
        self.gpu = gpu
        self.calls = []          # (n_samples, params)
        self.lang_calls = []

    def transcribe(self, audio, **params):
        self.calls.append((len(audio), params))
        return self.results[min(len(self.calls) - 1, len(self.results) - 1)]

    def language_probs(self, audio):
        self.lang_calls.append(len(audio))
        return dict(self.probs)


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


def test_the_less_repetitive_of_two_decodes_is_kept():
    e = Engine([raw(LOOP)], [raw(LOOP * 3)])
    segs, _ = make(e)._decode(tone(), language="en", prompt=None, vad_filter=False)
    assert segs[0].text == LOOP.strip()


def test_an_ordinary_decode_is_run_once():
    e = Engine([raw(" an ordinary sentence of a few different words")])
    make(e).transcribe(tone(), SR, "en")
    assert len(e.calls) == 1


def test_a_chunk_uses_the_tighter_ratio():
    from sayso.stt.chunking import CHUNK_COMPRESSION_RATIO_THRESHOLD
    from sayso.stt.guards import compression_ratio
    # a text whose ratio sits between the chunk limit and the whole-clip limit
    rng = random.Random(1)
    words = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 8)))
             for _ in range(20)]
    text = " ".join([" ".join(words)] * 2)
    assert CHUNK_COMPRESSION_RATIO_THRESHOLD < compression_ratio(text) <= 2.4
    whole = Engine([raw(text)])
    make(whole)._decode(tone(), language="en", prompt=None, vad_filter=False, chunk=False)
    chunk = Engine([raw(text)])
    make(chunk)._decode(tone(), language="en", prompt=None, vad_filter=False, chunk=True)
    assert len(whole.calls) == 1 and len(chunk.calls) == 2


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


def test_conditioning_on_the_previous_text_is_off_and_progress_is_silent():
    e = Engine()
    make(e).transcribe(tone(), SR, "hi")
    p = e.calls[0][1]
    assert p["no_context"] is True and p["print_progress"] is False
    assert p["language"] == "hi" and p["initial_prompt"] == PROMPT
    assert p["logprob_thold"] == -1.0 and p["suppress_nst"] is True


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


# ---- probe, warm-up, load ---------------------------------------------------------------------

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

REAL_METAL_LOG = """ggml_metal_device_init: GPU name:   MTL0 (Apple M1 Pro)
ggml_metal_device_init: GPU family: MTLGPUFamilyApple7  (1007)
whisper_init_with_params_no_state: use gpu    = 1
whisper_backend_init_gpu: using MTL0 backend
"""


@pytest.mark.parametrize("log, expect", [
    (REAL_METAL_LOG, True),
    ("whisper_init_with_params_no_state: use gpu    = 0\n", False),
    ("whisper_backend_init_gpu: no GPU found\n", False),
    ("ggml_metal_init: failed to initialize Metal\n", False),
    ("whisper_model_load: loading model\n", None),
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
