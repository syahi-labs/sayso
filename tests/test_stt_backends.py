"""The text guards through BOTH local backends: faster-whisper and whisper.cpp.

Each test is written once, against a scripted model, and runs for each backend. The scripted
model hands back the same segments in the shape its backend returns them (faster-whisper
Segments, or pywhispercpp Segments with times in 10 ms and a token probability), so what is
compared is the transcriber's behaviour, not a fake's. No model is loaded, no network, no mic."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from sayso.stt import whisper_local, whispercpp
from sayso.stt.chunking import CHUNK_THRESHOLD_S, Chunk
from sayso.stt.whisper_local import WhisperLocalTranscriber
from sayso.stt.whispercpp import WhisperCppTranscriber

PROMPT = "हाँ, तो आज का plan यह है: पहले meeting, फिर client call. Let's get started. Okay, done. ठीक है।"
SR = 16000
LONG = int(CHUNK_THRESHOLD_S * SR) + SR
KINDS = ["whisper", "whispercpp"]


def seg(text, start=0.0, end=1.0, lp=None, nsp=None):
    return SimpleNamespace(text=text, start=start, end=end, avg_logprob=lp, no_speech_prob=nsp)


def tone(seconds=1.0):
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def silence(seconds=1.0):
    return np.zeros(int(seconds * SR), dtype=np.float32)


class Script:
    """What the model says. `calls` is a list of per-decode segment lists, used in order and
    then repeated from the last; `probs` the language probabilities."""

    def __init__(self, calls, probs=None, language="hi"):
        self.calls = [calls] if calls and not isinstance(calls[0], list) else calls
        self.probs = probs if probs is not None else {"hi": 0.9, "en": 0.05}
        self.language = language
        self.decodes = []        # (language, prompt, n_samples), as asked of the model
        self.detects = 0

    def next(self):
        i = min(len(self.decodes) - 1, len(self.calls) - 1)
        return self.calls[i]


class FasterFake:
    def __init__(self, script):
        self.s = script

    def transcribe(self, audio, **kw):
        self.s.decodes.append((kw["language"], kw.get("initial_prompt"), len(audio)))
        return iter(self.s.next()), SimpleNamespace(language=self.s.language)

    def detect_language(self, audio, vad_filter=False):
        self.s.detects += 1
        return "hi", 0.9, list(self.s.probs.items())


class CppFake:
    gpu = True

    def __init__(self, script, gpu=True):
        self.s, self.gpu = script, gpu
        self.params = []

    def transcribe(self, audio, **params):
        self.params.append(params)
        self.s.decodes.append((params["language"] or None, params["initial_prompt"] or None,
                               len(audio)))
        out = []
        for x in self.s.next():
            p = math.exp(x.avg_logprob) if x.avg_logprob is not None else float("nan")
            out.append(SimpleNamespace(t0=round(x.start * 100), t1=round(x.end * 100),
                                       text=x.text, probability=p))
        return out

    def language_probs(self, audio):
        self.s.detects += 1
        return dict(self.s.probs)


@pytest.fixture(params=KINDS)
def kind(request):
    return request.param


@pytest.fixture(autouse=True)
def vad_keeps_everything(monkeypatch):
    """whisper.cpp's VAD step: by default the whole clip counts as speech."""
    monkeypatch.setattr(whispercpp, "speech_spans",
                        lambda audio: [{"start": 0, "end": len(audio)}] if len(audio) else [])


def build(kind, script, prompt=PROMPT, gpu=True):
    if kind == "whisper":
        t = WhisperLocalTranscriber("small", "int8", prompt, 5,
                                    model_factory=lambda *a: FasterFake(script),
                                    device="cuda" if gpu else "cpu")
        return t
    return WhisperCppTranscriber("medium-q5_0", prompt, 5,
                                 model_factory=lambda *a: CppFake(script, gpu=gpu))


def patch_chunks(monkeypatch, chunks):
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: chunks)


# ---- the basics ---------------------------------------------------------------------------

def test_joins_segments_and_names_its_backend(kind):
    s = Script([seg(" मैं आज"), seg(" meeting में हूँ ")])
    t = build(kind, s).transcribe(tone(), SR, "hi")
    assert t.text == "मैं आज meeting में हूँ" and t.language == "hi"
    assert t.backend == ("whisper" if kind == "whisper" else "whispercpp")


def test_the_language_and_the_prompt_reach_the_model(kind):
    s = Script([seg(" ok")])
    build(kind, s).transcribe(tone(), SR, "hi")
    assert s.decodes[0][:2] == ("hi", PROMPT)
    s2 = Script([seg(" ok")])
    build(kind, s2).transcribe(tone(), SR, "en", initial_prompt="Latin words only.")
    assert s2.decodes[0][:2] == ("en", "Latin words only.")


def test_a_caller_prompt_is_what_the_echo_guard_judges_against(kind):
    s = Script([seg(" Latin words only.")])
    tr = build(kind, s)
    assert tr.transcribe(tone(), SR, "en", initial_prompt="Latin words only.").text == ""
    assert tr.last_reason == "prompt_echo"


@pytest.mark.parametrize("seconds", [1.0, 45.0])
def test_only_english_leaves_the_hindi_words_out_of_the_hint(kind, seconds):
    """With them, "10 December 2022" came out as "10 दिसंबर, 2022." in spite of the setting."""
    s = Script([seg(" ten")])
    build(kind, s, prompt="आज का plan यह है: meeting. ठीक है। Okay, done. invoice, भेज दो.").transcribe(
        tone(seconds), SR, "en")
    assert [d[:2] for d in s.decodes] == [("en", "plan meeting. Okay, done. invoice,")]


@pytest.mark.parametrize("language", ["hi", "auto"])
def test_hindi_and_auto_keep_the_whole_hint(kind, language):
    s = Script([seg(" ok")])
    build(kind, s, prompt="ठीक है। Okay, done.").transcribe(tone(), SR, language)
    assert s.decodes[0][1] == "ठीक है। Okay, done."


def test_only_english_with_a_caller_prompt_or_none_left(kind):
    s = Script([seg(" ok")])
    t = build(kind, s, prompt="ठीक है।")
    t.transcribe(tone(), SR, "en")                     # a hint of Hindi words alone: no hint
    t.transcribe(tone(), SR, "en", initial_prompt="ठीक है। Budget, client.")
    assert [d[1] for d in s.decodes] == [None, "Budget, client."]


def test_only_english_still_notices_when_the_hint_comes_back(kind):
    s = Script([seg(" Okay, done. Budget, client.")])
    t = build(kind, s, prompt="ठीक है। Okay, done. भेज दो, Budget, client.")
    assert t.transcribe(tone(), SR, "en").text == "" and t.last_reason == "prompt_echo"


def test_avg_logprob_is_the_mean_over_segments(kind):
    s = Script([seg(" a", lp=-0.2), seg(" b", lp=-0.4)])
    t = build(kind, s).transcribe(tone(), SR, "hi")
    assert t.avg_logprob == pytest.approx(-0.3, abs=1e-6)


def test_no_speech_prob_is_reported_only_where_the_backend_has_it(kind):
    s = Script([seg(" a", lp=-0.2, nsp=0.1), seg(" b", lp=-0.4, nsp=0.3)])
    t = build(kind, s).transcribe(tone(), SR, "hi")
    if kind == "whisper":
        assert t.no_speech_prob == pytest.approx(0.2)
    else:
        assert t.no_speech_prob is None      # the binding does not expose it


def test_avg_logprob_is_none_when_the_segments_have_none(kind):
    t = build(kind, Script([seg(" hello")])).transcribe(tone(), SR, "en")
    assert t.avg_logprob is None


# ---- prompt echo --------------------------------------------------------------------------

def test_the_prompt_handed_back_is_dropped_with_a_reason(kind):
    s = Script([seg(" हाँ, तो आज का plan यह है:"),
                seg(" पहले meeting, फिर client call. Let's get started. Okay, done. ठीक है। ")])
    tr = build(kind, s)
    assert tr.transcribe(tone(), SR, "hi").text == ""
    assert tr.last_reason == "prompt_echo"


def test_a_short_dictation_that_sits_inside_the_prompt_is_not_an_echo(kind):
    for said in ("meeting", "client call", "Let's get started"):
        tr = build(kind, Script([seg(" " + said + " ")]))
        assert tr.transcribe(tone(), SR, "hi").text == said
        assert tr.last_reason == ""


# ---- silence hallucination and edge stock phrases -----------------------------------------

def test_a_stock_phrase_over_silence_is_dropped(kind):
    tr = build(kind, Script([seg(" Thank you for watching.", 0, 2)]))
    t = tr.transcribe(silence(2.0), SR, "hi")
    assert t.text == "" and tr.last_reason == "silence_phrase"


def test_a_clearly_said_thank_you_is_pasted(kind):
    tr = build(kind, Script([seg(" Thank you.", 0, 1)]))
    assert tr.transcribe(tone(1.0), SR, "en").text == "Thank you."
    assert tr.last_reason == ""


def test_a_stock_phrase_segment_over_a_silent_tail_is_dropped(kind):
    audio = np.concatenate([tone(3.0), silence(3.0)])
    s = Script([seg(" Send it by noon today.", 0, 3), seg(" Thank you for watching.", 3.2, 5.8)])
    t = build(kind, s).transcribe(audio, SR, "en")
    assert t.text == "Send it by noon today." and t.edge_phrases_dropped == 1


def test_a_stock_phrase_over_real_speech_stays(kind):
    audio = np.concatenate([tone(3.0), tone(3.0)])
    s = Script([seg(" Send it by noon today.", 0, 3), seg(" Thank you.", 3.2, 5.8)])
    t = build(kind, s).transcribe(audio, SR, "en")
    assert t.text == "Send it by noon today. Thank you." and t.edge_phrases_dropped == 0


def _voiced_frames(seconds, frames):
    """A quiet clip with `frames` adjacent 30 ms frames at 0.3, from about 0.5 s."""
    out = np.random.default_rng(1).normal(0, 0.001, int(seconds * SR)).astype(np.float32)
    f = int(0.03 * SR)
    out[17 * f:(17 + frames) * f] = 0.3
    return out


@pytest.mark.parametrize("text, seconds, frames, lp, nsp", [
    (" Thank you for watching.", 19.0, 6, -0.3, 0.2),       # the subtitle-outro shape, 0.9%
    (" Sorry, I didn't catch that.", 10.3, 8, -0.4, 0.1),   # the assistant-line shape, 2.3%
    (" Thank you.", 19.0, 6, -0.3, 0.2),                    # a dictated phrase, still too long
    (" धन्यवाद।", 19.0, 6, -0.3, 0.2),
])
def test_both_founding_shapes_are_blanked_on_both_backends(kind, text, seconds, frames, lp, nsp):
    tr = build(kind, Script([seg(text, 0, seconds, lp=lp, nsp=nsp)]))
    t = tr.transcribe(_voiced_frames(seconds, frames), SR, "hi")
    assert t.text == "" and tr.last_reason == "silence_phrase"


@pytest.mark.parametrize("text", [" Thank you.", " धन्यवाद।"])
def test_a_short_quiet_confident_thanks_is_kept_on_both_backends(kind, text):
    tr = build(kind, Script([seg(text, 0, 1.52, lp=-0.626, nsp=3.8e-09)]))
    t = tr.transcribe(_voiced_frames(1.52, 4), SR, "hi")
    assert t.text == text.strip() and tr.last_reason == ""


def test_an_edge_outro_over_the_last_words_tail_is_dropped_on_both_backends(kind):
    """Speech runs to 3.0 s and the outro's segment starts at 2.9 s, so it has voice and a
    confident logprob. An outro is never rescued, so it is dropped."""
    audio = np.concatenate([tone(3.0), silence(9.0)])
    s = Script([seg(" Send the report.", 0.0, 2.9, lp=-0.2, nsp=0.01),
                seg(" Thanks for watching!", 2.9, 11.8, lp=-0.2, nsp=0.01)])
    tr = build(kind, s)
    t = tr.transcribe(audio, SR, "en")
    assert t.text == "Send the report." and t.edge_phrases_dropped == 1 and tr.last_reason == ""


# ---- doubling, foreign script -------------------------------------------------------------

def test_a_doubled_sentence_collapses(kind):
    s = Script([seg(" Sure, let's begin the walkthrough now. Sure, let's begin the walkthrough now.")])
    t = build(kind, s).transcribe(tone(), SR, "en")
    assert t.text == "Sure, let's begin the walkthrough now." and t.repeat_collapsed is True


def test_a_word_in_a_third_script_is_dropped(kind):
    t = build(kind, Script([seg(" Please send the отчет today.")])).transcribe(tone(), SR, "en")
    assert t.text == "Please send the today." and t.foreign_dropped == 1


def test_only_foreign_words_leave_nothing_and_a_reason(kind):
    tr = build(kind, Script([seg(" отчет сегодня")]))
    assert tr.transcribe(tone(), SR, "en").text == ""
    assert tr.last_reason == "foreign_script"


# ---- the short-English-as-Devanagari retry ------------------------------------------------

def devanagari_then_english():
    return [[seg(" शेले मोज़ दो पियार।", 0, 2)], [seg(" Shall I merge the PR?", 0, 2)]]


def test_short_english_written_as_devanagari_is_retried_in_english(kind):
    s = Script(devanagari_then_english(), probs={"hi": 0.01, "en": 0.97})
    t = build(kind, s).transcribe(tone(2.0), SR, "hi")
    assert t.text == "Shall I merge the PR?" and t.lang_retry is True and t.language == "en"
    assert s.decodes[1][0] == "en"
    assert "हाँ" not in (s.decodes[1][1] or "")          # the prompt with its Devanagari removed


def test_no_retry_when_the_clip_sounds_like_hindi(kind):
    s = Script(devanagari_then_english(), probs={"hi": 0.9, "ur": 0.02, "en": 0.05})
    t = build(kind, s).transcribe(tone(2.0), SR, "hi")
    assert t.text == "शेले मोज़ दो पियार।" and not t.lang_retry and len(s.decodes) == 1


@pytest.mark.parametrize("probs", [
    {"hi": 0.0, "ur": 0.0, "en": 0.61, "id": 0.2},
    {"id": 0.9},                      # no figure for English is no failure either
    {"hi": 0.0, "en": 0.0},           # what whisper.cpp reports when its language check failed
    {"hi": 0.0, "en": float("nan")},
])
def test_short_hindi_that_detection_finds_no_hindi_in_is_not_retried(kind, probs, capsys):
    """As English it would become "Thank you very much."."""
    s = Script([[seg(" हाँ, भेज दिए, देखेंगे।", 0, 2, lp=-0.3)],
                [seg(" Thank you very much.", 0, 2, lp=-0.6)]], probs=probs)
    t = build(kind, s).transcribe(tone(2.0), SR, "hi")
    assert t.text == "हाँ, भेज दिए, देखेंगे।" and not t.lang_retry and t.language == "hi"
    assert len(s.decodes) == 1 and s.detects == 1
    assert "retry failed" not in capsys.readouterr().err


@pytest.mark.parametrize("text", ["अच्छा।", "अच्छा, बताओ।", "नहीं, अभी नहीं।"])
def test_an_answer_of_up_to_three_words_is_never_read_in_english(kind, text):
    """A spoken "अच्छा" became "A-cha-cha-cha.": detection gave English 0.95, but it hears too little
    in so short a sound. It does not run at all here."""
    s = Script([[seg(f" {text}", 0, 1)], [seg(" A-cha-cha-cha.", 0, 1)]], probs={"hi": 0.0, "en": 0.95})
    t = build(kind, s).transcribe(tone(1.0), SR, "hi")
    assert t.text == text and not t.lang_retry and t.language == "hi"
    assert len(s.decodes) == 1 and s.detects == 0


def test_a_common_hindi_word_in_the_text_settles_it_without_the_language_check(kind):
    """Part of a real one, which became "We don't eat meat, we'll eat meat. We'll eat meat.":
    detection gave English 0.91. The check is one more pass over the sound as well, so it does not
    run at all here."""
    s = Script([[seg(" हम वतना नहीं खाते हैं।", 0, 2)],
                [seg(" We don't eat meat, we'll eat meat.", 0, 2)]], probs={"hi": 0.04, "en": 0.91})
    t = build(kind, s).transcribe(tone(2.0), SR, "hi")
    assert t.text == "हम वतना नहीं खाते हैं।" and not t.lang_retry and t.language == "hi"
    assert len(s.decodes) == 1 and s.detects == 0


def test_known_gap_short_english_with_a_common_hindi_word_in_it_stays_in_devanagari(kind):
    """Some English in the wrong script holds one of the ten words: 3 of 10 public recordings with
    faster-whisper, 1 of 3 with whisper.cpp ("or" came out as "और")."""
    s = Script([[seg(" टेक एक पिक्चर ऑफ द डोर।", 0, 2)], [seg(" Take a picture of the door.", 0, 2)]],
               probs={"hi": 0.01, "en": 0.97})
    t = build(kind, s).transcribe(tone(2.0), SR, "hi")
    assert t.text == "टेक एक पिक्चर ऑफ द डोर।" and not t.lang_retry


def test_known_gap_short_english_that_detection_cannot_place_stays_in_devanagari(kind):
    s = Script(devanagari_then_english(), probs={"cy": 0.6, "hi": 0.04, "en": 0.05})
    t = build(kind, s).transcribe(tone(2.0), SR, "hi")
    assert t.text == "शेले मोज़ दो पियार।" and not t.lang_retry


def test_no_retry_off_the_gpu(kind):
    s = Script(devanagari_then_english(), probs={"hi": 0.01, "en": 0.97})
    t = build(kind, s, gpu=False).transcribe(tone(2.0), SR, "hi")
    assert not t.lang_retry and len(s.decodes) == 1


def test_a_retry_that_only_echoes_the_prompt_is_refused(kind):
    s = Script([[seg(" शेले मोज़ दो पियार।", 0, 2)], [seg(" Let's get started.", 0, 2)]],
               probs={"hi": 0.01, "en": 0.97})
    t = build(kind, s).transcribe(tone(2.0), SR, "hi")
    assert t.text == "शेले मोज़ दो पियार।" and not t.lang_retry


# ---- chunking -----------------------------------------------------------------------------

def test_a_long_clip_is_decoded_one_chunk_at_a_time_with_a_language_each(kind, monkeypatch):
    patch_chunks(monkeypatch, [Chunk(0, LONG // 2), Chunk(LONG // 2, LONG)])
    s = Script([[seg(" पहला हिस्सा", 0, 5)], [seg(" second part", 0, 5)]])
    t = build(kind, s).transcribe(tone(LONG / SR), SR, "hi")
    assert t.text == "पहला हिस्सा second part"
    assert [d[0] for d in s.decodes] == ["hi", "hi"] and s.detects == 2
    assert t.language == "hi"


def test_chunk_languages_follow_detection_and_the_longest_wins(kind, monkeypatch):
    patch_chunks(monkeypatch, [Chunk(0, LONG // 4), Chunk(LONG // 4, LONG)])
    s = Script([seg(" some words", 0, 5)], probs={"hi": 0.1, "en": 0.8}, language="en")
    t = build(kind, s).transcribe(tone(LONG / SR), SR, "hi")
    assert [d[0] for d in s.decodes] == ["en", "en"] and t.language == "en"


def test_one_chunk_that_echoes_the_prompt_does_not_blank_the_rest(kind, monkeypatch):
    patch_chunks(monkeypatch, [Chunk(0, LONG // 2), Chunk(LONG // 2, LONG)])
    echo = [seg(" " + PROMPT + " ", 0, 5)]
    s = Script([echo, [seg(" real words here", 0, 5)]])
    tr = build(kind, s)
    t = tr.transcribe(tone(LONG / SR), SR, "hi")
    assert t.text == "real words here" and tr.last_reason == ""


def test_every_chunk_echoing_is_a_prompt_echo(kind, monkeypatch):
    patch_chunks(monkeypatch, [Chunk(0, LONG // 2), Chunk(LONG // 2, LONG)])
    tr = build(kind, Script([seg(" " + PROMPT + " ", 0, 5)]))
    assert tr.transcribe(tone(LONG / SR), SR, "hi").text == "" and tr.last_reason == "prompt_echo"


def test_a_doubled_chunk_collapses_on_its_own(kind, monkeypatch):
    patch_chunks(monkeypatch, [Chunk(0, LONG)])
    s = Script([seg(" Okay, I have repotted the plant now. Okay, I have repotted the plant now.", 0, 5)])
    t = build(kind, s).transcribe(tone(LONG / SR), SR, "hi")
    assert t.text == "Okay, I have repotted the plant now." and t.repeat_collapsed


def test_chunking_stays_off_the_gpu_free_path(kind, monkeypatch):
    called = []
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: called.append(1) or [])
    build(kind, Script([seg(" words")]), gpu=False).transcribe(tone(LONG / SR), SR, "hi")
    assert called == []


def test_forced_english_never_chunks(kind, monkeypatch):
    called = []
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: called.append(1) or [])
    build(kind, Script([seg(" words")])).transcribe(tone(LONG / SR), SR, "en")
    assert called == []


# ---- the same defaults reach each backend -------------------------------------------------

def test_auto_language_lets_the_model_pick(kind):
    s = Script([seg(" hello there")], probs={"en": 0.9, "hi": 0.05}, language="en")
    t = build(kind, s).transcribe(tone(), SR, "auto")
    assert t.language == "en"


def test_configured_chunk_language_skips_detection(kind, monkeypatch):
    patch_chunks(monkeypatch, [Chunk(0, LONG)])
    s = Script([seg(" words", 0, 5)])
    tr = build(kind, s)
    tr.chunk_language = "configured"
    tr.transcribe(tone(LONG / SR), SR, "hi")
    assert s.detects == 0 and s.decodes[0][0] == "hi"
