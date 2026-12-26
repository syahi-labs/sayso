"""WhisperLocalTranscriber's two text-level repairs, with a fake model (no GPU, no audio files):

1. a doubled block collapsed on the final text, whole-clip and per chunk;
2. the one-shot English retry of a short, forced-Hindi clip whose output is all-Devanagari.

Every clip here is zeros: the fake model never looks at it. Only its length matters, because it
decides the whole-clip path, the chunked path and the 20 s retry cap."""
import io
import wave
from contextlib import redirect_stderr
from types import SimpleNamespace

import numpy as np
import pytest

from sayso.config import load_config
from sayso.stt import whisper_local
from sayso.stt.base import Transcript
from sayso.stt.chunking import CHUNK_THRESHOLD_S, Chunk
from sayso.stt.whisper_local import (
    ENGLISH_RETRY_MAX_S,
    ENGLISH_RETRY_MIN_WORDS,
    ENGLISH_RETRY_P_ENGLISH_ABOVE,
    WhisperLocalTranscriber,
)

PROMPT = "हाँ, तो आज का plan यह है: पहले meeting, फिर client call. Let's get started. Okay, done. ठीक है।"
LATIN_PROMPT = "plan meeting, client call. Let's get started. Okay, done."
GIBBERISH = "शेले मोज़ दो पियार।"      # what forced hi wrote for a short English sentence
ENGLISH = "Shall I merge the PR?"
SR = 16000


def seg(text, **extra):
    return SimpleNamespace(text=text, **extra)


def clip(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


class RetryModel:
    """A faster-whisper stand-in. `transcribe` answers by the language it is asked for, and
    `detect_language` reports `p_en` for English and the rest for Hindi. Both record their calls."""

    def __init__(self, hi_segs, en_segs=None, p_en=0.97, detect_exc=None, en_exc=None):
        self.hi_segs = hi_segs
        self.en_segs = en_segs if en_segs is not None else [seg(ENGLISH, avg_logprob=-0.3)]
        self.p_en = p_en
        self.detect_exc, self.en_exc = detect_exc, en_exc
        self.calls = []
        self.detect_calls = []

    def detect_language(self, audio, vad_filter=False, **kw):
        self.detect_calls.append({"vad_filter": vad_filter, **kw})
        if self.detect_exc:
            raise self.detect_exc
        return "en", self.p_en, [("en", self.p_en), ("hi", 1 - self.p_en)]

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        if kw.get("language") == "en" and len(self.calls) > 1:
            if self.en_exc:
                raise self.en_exc
            segs = self.en_segs
        else:
            segs = self.hi_segs
        return iter(segs), SimpleNamespace(language=kw.get("language"), duration=len(audio) / SR)


def make(model, device="cuda", prompt=PROMPT):
    """CUDA is where the retry runs. A clip under the chunking threshold takes the whole-clip
    path on it; the tests that need a longer whole-clip decode patch `get_chunks` to find no
    speech to split, which is the case that falls back to the whole-clip call."""
    return WhisperLocalTranscriber("small", "int8", initial_prompt=prompt, beam_size=5,
                                   model_factory=lambda size, ct, dev: model, device=device)


# ---- 1. the collapse, whole clip -------------------------------------------------------------

def test_a_doubled_whole_clip_output_is_collapsed_and_flagged():
    model = RetryModel([seg(" Sure, let's pour the tea now. Sure, let's pour the tea now.",
                            avg_logprob=-0.23)], p_en=0.02)
    out = make(model).transcribe(clip(4.5), SR, "hi")
    assert out.text == "Sure, let's pour the tea now."
    assert out.repeat_collapsed is True
    assert out.lang_retry is False


def test_a_doubling_split_across_two_segments_is_collapsed_too():
    model = RetryModel([seg(" Okay, I have watered everything now."),
                        seg(" Okay, I have watered everything now.")], p_en=0.02)
    out = make(model).transcribe(clip(4.0), SR, "hi")
    assert out.text == "Okay, I have watered everything now."
    assert out.repeat_collapsed is True


def test_a_normal_output_is_untouched_and_not_flagged():
    model = RetryModel([seg(" मैं आज meeting में हूँ ")], p_en=0.02)
    out = make(model).transcribe(clip(3.0), SR, "hi")
    assert out.text == "मैं आज meeting में हूँ"
    assert out.repeat_collapsed is False and out.lang_retry is False


def test_a_legitimate_repeat_is_untouched():
    model = RetryModel([seg(" No no no, haan haan, no no no.")], p_en=0.02)
    out = make(model).transcribe(clip(3.0), SR, "hi")
    assert out.text == "No no no, haan haan, no no no."
    assert out.repeat_collapsed is False


def test_transcript_flags_default_to_false():
    t = Transcript("x", "hi", 1.0, "fake")
    assert t.repeat_collapsed is False and t.lang_retry is False


def test_a_collapsed_text_that_is_a_prompt_echo_is_still_blanked():
    model = RetryModel([seg(" " + PROMPT + " " + PROMPT)], p_en=0.02)
    t = make(model)
    out = t.transcribe(clip(3.0), SR, "hi")
    assert out.text == "" and t.last_reason == "prompt_echo"
    assert out.repeat_collapsed is False  # nothing survived, so nothing was applied


# ---- 1b. the collapse, per chunk -------------------------------------------------------------

LONG = int((CHUNK_THRESHOLD_S + 1) * SR)


class ChunkModel:
    """One response per chunk; detection agrees with the response's language."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.n_detect = self.n_decode = 0

    def detect_language(self, audio):
        _, language = self.responses[self.n_detect]
        self.n_detect += 1
        return language, 1.0, [(language, 1.0), ("hi" if language == "en" else "en", 0.0)]

    def transcribe(self, audio, **kw):
        segs, language = self.responses[self.n_decode]
        self.n_decode += 1
        return iter(segs), SimpleNamespace(language=language, duration=len(audio) / SR)


def test_a_doubled_chunk_is_collapsed_on_the_chunked_path(monkeypatch):
    audio = clip(CHUNK_THRESHOLD_S + 1)
    monkeypatch.setattr(whisper_local, "get_chunks",
                        lambda a, sr: [Chunk(0, 10 * SR), Chunk(10 * SR, len(a))])
    model = ChunkModel([
        ([seg(" I just saw some odd lights over my garden. "
              "I just saw some odd lights over my garden.")], "en"),
        ([seg(" फिर मैंने उसे बंद कर दिया।")], "hi"),
    ])
    out = make(model, device="cuda").transcribe(audio, SR, "hi")
    assert out.text == "I just saw some odd lights over my garden. फिर मैंने उसे बंद कर दिया।"
    assert out.repeat_collapsed is True


def test_an_identical_sentence_in_adjacent_chunks_stays_twice(monkeypatch):
    """Collapse works inside one chunk only: a speaker may repeat a sentence after a pause, and
    the chunk boundary marks that pause."""
    audio = clip(CHUNK_THRESHOLD_S + 1)
    monkeypatch.setattr(whisper_local, "get_chunks",
                        lambda a, sr: [Chunk(0, 10 * SR), Chunk(10 * SR, len(a))])
    same = "I will send the report to you tomorrow morning."
    model = ChunkModel([([seg(" " + same)], "en"), ([seg(" " + same)], "en")])
    out = make(model, device="cuda").transcribe(audio, SR, "hi")
    assert out.text == same + " " + same
    assert out.repeat_collapsed is False


def test_a_clean_chunked_dictation_is_not_flagged(monkeypatch):
    audio = clip(CHUNK_THRESHOLD_S + 1)
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: [Chunk(0, len(a))])
    out = make(ChunkModel([([seg(" first half")], "en")]), device="cuda").transcribe(audio, SR, "hi")
    assert out.text == "first half" and out.repeat_collapsed is False and out.lang_retry is False


def test_a_chunk_that_echoes_the_prompt_is_dropped_before_it_can_set_the_flag(monkeypatch):
    audio = clip(CHUNK_THRESHOLD_S + 1)
    monkeypatch.setattr(whisper_local, "get_chunks",
                        lambda a, sr: [Chunk(0, 10 * SR), Chunk(10 * SR, len(a))])
    model = ChunkModel([([seg(" " + PROMPT)], "hi"), ([seg(" बस इतना ही।")], "hi")])
    out = make(model, device="cuda").transcribe(audio, SR, "hi")
    assert out.text == "बस इतना ही।" and out.repeat_collapsed is False


def test_the_chunked_path_never_runs_the_english_retry(monkeypatch):
    audio = clip(CHUNK_THRESHOLD_S + 1)
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: [Chunk(0, len(a))])
    model = ChunkModel([([seg(" " + GIBBERISH)], "hi")])
    out = make(model, device="cuda").transcribe(audio, SR, "hi")
    assert out.text == GIBBERISH and out.lang_retry is False and model.n_decode == 1


# ---- 2. the English retry: when it fires -----------------------------------------------------

def test_all_devanagari_output_of_a_clip_that_sounds_english_is_retried_in_english():
    model = RetryModel([seg(" " + GIBBERISH, avg_logprob=-0.9)],
                       en_segs=[seg(" " + ENGLISH, avg_logprob=-0.3, no_speech_prob=0.01)])
    out = make(model).transcribe(clip(2.0), SR, "hi")
    assert out.text == ENGLISH
    assert out.language == "en"
    assert out.lang_retry is True
    assert len(model.calls) == 2
    # The repaired transcript reports the retry's own confidence, not the gibberish's.
    assert out.avg_logprob == pytest.approx(-0.3)


def test_the_detection_runs_with_vad_on():
    model = RetryModel([seg(" " + GIBBERISH)])
    make(model).transcribe(clip(2.0), SR, "hi")
    assert model.detect_calls == [{"vad_filter": True}]


def test_the_retry_decodes_in_english_with_the_devanagari_words_stripped_from_the_prompt():
    model = RetryModel([seg(" " + GIBBERISH)])
    make(model).transcribe(clip(2.0), SR, "hi")
    first, retry = model.calls
    assert first["language"] == "hi" and first["initial_prompt"] == PROMPT
    assert retry["language"] == "en"
    assert retry["initial_prompt"] == LATIN_PROMPT
    assert not any("ऀ" <= ch <= "ॿ" for ch in retry["initial_prompt"])
    assert retry["beam_size"] == 5 and retry["condition_on_previous_text"] is False
    assert retry["vad_filter"] is True


def test_a_caller_prompt_is_the_one_stripped_not_the_default():
    model = RetryModel([seg(" " + GIBBERISH)])
    make(model).transcribe(clip(2.0), SR, "hi", initial_prompt="नमस्ते Syahi, ज़ेनिथ zenith")
    assert model.calls[1]["initial_prompt"] == "Syahi, zenith"


def test_a_doubled_retry_is_collapsed_too():
    model = RetryModel([seg(" " + GIBBERISH)],
                       en_segs=[seg(" We are packing now. We are packing now.")])
    out = make(model).transcribe(clip(1.6), SR, "hi")
    assert out.text == "We are packing now." and out.repeat_collapsed and out.lang_retry


def test_the_limits():
    assert ENGLISH_RETRY_P_ENGLISH_ABOVE == 0.9 and ENGLISH_RETRY_MAX_S == 20.0
    assert ENGLISH_RETRY_MIN_WORDS == 4


@pytest.mark.parametrize("text, retried", [
    ("मोज़ दो पियार।", False),
    ("मोज़ दो पियार १२ ३।", False),       # digits are no words
    ("हाँ, हाँ, अच्छा, अच्छा, अच्छा।", False),  # and a word said again tells nothing new
    ("हाँ, पाँच बच्चे।", False),            # a sign over or under a letter does not end a word
    ("क्\u200dया, अच्\u200cछा हुआ।", False),  # nor does a joiner
    ("\u095bरा रुको, \u091c\u093cरा सुनो।", False),  # ज़ in both its spellings: ज़रा is one word
    ("शेले मोज़ दो पियार।", True),
])
def test_four_different_words_are_needed(text, retried):
    model = RetryModel([seg(" " + text)])
    assert make(model).transcribe(clip(2.0), SR, "hi").lang_retry is retried
    assert len(model.detect_calls) == retried


# ---- 2b. when it must not fire ---------------------------------------------------------------

def _not_retried(model, out):
    assert out.lang_retry is False and out.language == "hi"
    assert len(model.calls) == 1


@pytest.mark.parametrize("p_en", [0.0, 0.02, 0.5, 0.76, 0.9])
def test_a_clip_that_is_not_clearly_english_is_never_retried(p_en):
    """Being no Hindi is not enough. Whisper finds neither Hindi nor Urdu in many a short Hindi clip
    (0.76 for English was a "ठीक है"), and read as English it becomes "Okay." or "Thank you."."""
    model = RetryModel([seg(" हाँ, भेज दिए, देखेंगे।")], p_en=p_en)
    out = make(model).transcribe(clip(1.8), SR, "hi")
    assert out.text == "हाँ, भेज दिए, देखेंगे।"
    _not_retried(model, out)


def test_just_over_the_limit_is_retried():
    model = RetryModel([seg(" " + GIBBERISH)], p_en=0.91)
    assert make(model).transcribe(clip(2.0), SR, "hi").lang_retry is True


# ---- 2a. CUDA only: the retry was measured there -------------------------------------------

@pytest.mark.parametrize("device", ["cpu", "mps", "cuda0", ""])
def test_a_non_cuda_model_never_retries_but_still_collapses(device):
    """The Mac's CPU fallback keeps the collapse, which is text-only, and not the retry."""
    model = RetryModel([seg(" " + GIBBERISH)])
    out = make(model, device=device).transcribe(clip(2.0), SR, "hi")
    assert out.text == GIBBERISH and out.lang_retry is False
    _not_retried(model, out)
    assert model.detect_calls == []
    doubled = RetryModel([seg(" We are packing now. We are packing now.")], p_en=0.02)
    out = make(doubled, device=device).transcribe(clip(2.0), SR, "hi")
    assert out.text == "We are packing now." and out.repeat_collapsed is True


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "cuda:1"])
def test_a_cuda_model_retries(device):
    model = RetryModel([seg(" " + GIBBERISH)])
    assert make(model, device=device).transcribe(clip(2.0), SR, "hi").lang_retry is True


def test_a_clip_over_twenty_seconds_is_not_retried_and_not_even_detected(monkeypatch):
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: [])  # no speech to split on
    model = RetryModel([seg(" " + GIBBERISH)])
    out = make(model).transcribe(clip(20.5), SR, "hi")
    assert out.text == GIBBERISH
    _not_retried(model, out)
    assert model.detect_calls == []


def test_a_clip_of_exactly_twenty_seconds_is_still_retried(monkeypatch):
    monkeypatch.setattr(whisper_local, "get_chunks", lambda a, sr: [])
    model = RetryModel([seg(" " + GIBBERISH)])
    assert make(model).transcribe(clip(20.0), SR, "hi").lang_retry is True


@pytest.mark.parametrize("language", ["en", "auto"])
def test_an_explicit_en_or_auto_request_is_left_alone(language):
    model = RetryModel([seg(" " + GIBBERISH)])
    out = make(model).transcribe(clip(2.0), SR, language)
    assert out.text == GIBBERISH and out.lang_retry is False
    assert len(model.calls) == 1 and model.detect_calls == []


@pytest.mark.parametrize("text", [
    "या much better.",
    "या फिर वो much better लगा।",     # enough Hindi words: only the English ones stop it
])
def test_a_mixed_script_output_is_left_alone(text):
    model = RetryModel([seg(" " + text)])
    out = make(model).transcribe(clip(2.0), SR, "hi")
    assert out.text == text
    _not_retried(model, out)
    assert model.detect_calls == []


def test_a_latin_output_is_left_alone():
    model = RetryModel([seg(" " + ENGLISH)])
    out = make(model).transcribe(clip(2.0), SR, "hi")
    assert out.text == ENGLISH
    _not_retried(model, out)
    assert model.detect_calls == []


def test_an_empty_output_is_not_retried():
    model = RetryModel([])
    out = make(model).transcribe(clip(2.0), SR, "hi")
    assert out.text == "" and model.detect_calls == []


def test_the_warmup_probe_with_vad_off_never_retries():
    model = RetryModel([seg(" " + GIBBERISH)])
    out = make(model).transcribe(clip(2.0), SR, "hi", vad_filter=False)
    assert out.text == GIBBERISH
    _not_retried(model, out)
    assert model.detect_calls == []


def test_a_devanagari_prompt_echo_is_not_retried():
    """The original text is the prompt again, so it is blanked anyway: no detection. It has four
    different words and none of the common ones, so nothing but the echo can stop the retry."""
    model = RetryModel([seg(" हाँ, भेज दिए, भेज दो")])
    t = make(model, prompt="हाँ, भेज दिए, भेज दो")
    out = t.transcribe(clip(2.0), SR, "hi")
    assert out.text == "" and t.last_reason == "prompt_echo"
    assert model.detect_calls == [] and len(model.calls) == 1


# ---- 2c. a retry that is refused keeps the original ------------------------------------------

@pytest.mark.parametrize("echo", ["Let's get started.", "Okay, done.", "plan meeting, client call."])
def test_a_retry_that_is_the_prompt_handed_back_is_rejected(echo):
    """Little speech plus only the prompt for context: the decoder hands the prompt back."""
    model = RetryModel([seg(" " + GIBBERISH)], en_segs=[seg(" " + echo)])
    out = make(model).transcribe(clip(1.4), SR, "hi")
    assert out.text == GIBBERISH
    assert out.lang_retry is False and out.language == "hi"
    assert len(model.calls) == 2  # it did try


def test_a_mixed_script_retry_that_is_a_piece_of_the_full_prompt_is_rejected():
    """The retry decode never saw the Devanagari words, so the check also runs against the
    original prompt: "plan यह है" is three words of it, in order."""
    model = RetryModel([seg(" " + GIBBERISH)], en_segs=[seg(" plan यह है")])
    out = make(model).transcribe(clip(1.4), SR, "hi")
    assert out.text == GIBBERISH and out.lang_retry is False and len(model.calls) == 2


@pytest.mark.parametrize("word", ["Approve.", "Okay.", "Done.", "Syahi.", "Merged."])
def test_a_one_word_answer_that_is_in_the_vocabulary_is_accepted(word):
    """Every word of the vocabulary is in the prompt, and a one-word dictation of one is real."""
    prompt = PROMPT + " Syahi, zenith, Approve, Merged, Okay, Done."
    model = RetryModel([seg(" " + GIBBERISH)], en_segs=[seg(" " + word)])
    out = make(model, prompt=prompt).transcribe(clip(1.4), SR, "hi")
    assert out.text == word and out.lang_retry is True and out.language == "en"


def test_an_all_devanagari_prompt_gives_the_retry_no_prompt_at_all():
    model = RetryModel([seg(" " + GIBBERISH)])
    make(model, prompt="हाँ, तो आज ठीक है।").transcribe(clip(2.0), SR, "hi")
    assert model.calls[1]["initial_prompt"] is None


def test_a_retry_with_no_latin_letters_is_rejected():
    model = RetryModel([seg(" " + GIBBERISH)], en_segs=[seg(" 1 2 3."), seg("")])
    out = make(model).transcribe(clip(1.4), SR, "hi")
    assert out.text == GIBBERISH and out.lang_retry is False


def test_an_empty_retry_is_rejected():
    model = RetryModel([seg(" " + GIBBERISH)], en_segs=[seg("  ")])
    out = make(model).transcribe(clip(1.4), SR, "hi")
    assert out.text == GIBBERISH and out.lang_retry is False


def test_a_detection_error_keeps_the_original_and_logs_once_without_text(capsys):
    model = RetryModel([seg(" " + GIBBERISH)], detect_exc=RuntimeError("detector broke"))
    t = make(model)
    first = t.transcribe(clip(2.0), SR, "hi")
    second = t.transcribe(clip(2.0), SR, "hi")
    assert first.text == second.text == GIBBERISH and not first.lang_retry
    err = capsys.readouterr().err
    assert err.count("English retry failed") == 1
    assert "RuntimeError" in err
    assert "detector broke" not in err  # the type name only, never the message
    assert GIBBERISH not in err and "शेले" not in err


def test_a_decode_error_in_the_retry_keeps_the_original():
    model = RetryModel([seg(" " + GIBBERISH)], en_exc=ValueError("bad decode"))
    out = make(model).transcribe(clip(2.0), SR, "hi")
    assert out.text == GIBBERISH and out.lang_retry is False


@pytest.mark.parametrize("where", ["detect", "decode"])
def test_a_fatal_gpu_error_in_the_retry_is_raised_not_swallowed(where):
    """The server replaces the process on a CUDA OOM; swallowing it here would serve on from a
    poisoned context."""
    boom = RuntimeError("CUDA failed with error out of memory")
    model = RetryModel([seg(" " + GIBBERISH)],
                       detect_exc=boom if where == "detect" else None,
                       en_exc=boom if where == "decode" else None)
    with pytest.raises(RuntimeError, match="out of memory"):
        make(model).transcribe(clip(2.0), SR, "hi")


def test_a_model_without_detect_language_keeps_the_original():
    class Bare:
        def transcribe(self, audio, **kw):
            return iter([seg(" " + GIBBERISH)]), SimpleNamespace(language="hi")
    with redirect_stderr(io.StringIO()):
        out = make(Bare()).transcribe(clip(2.0), SR, "hi")
    assert out.text == GIBBERISH and out.lang_retry is False


# ---- the flags on the server's reply and log ------------------------------------------------


class FlagTranscriber:
    name = "flags"
    last_reason = ""

    def __init__(self, text, **flags):
        self.text, self.flags = text, flags

    def transcribe(self, audio, sr, language, initial_prompt=None, vad_filter=None):
        return Transcript(self.text, "en", len(audio) / sr, self.name, **self.flags)

    def warmup(self):
        return 0.0


def _wav(seconds=2.0):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(np.zeros(int(seconds * SR), dtype="<i2").tobytes())
    return buf.getvalue()


def _decode(data):
    with wave.open(io.BytesIO(data), "rb") as w:
        return np.zeros(w.getnframes(), dtype=np.float32)


