"""RemoteTranscriber: no network anywhere in here. `post` and `get` are injected."""
import dataclasses
import email
import email.policy
import gc
import io
import json
import socket
import ssl
import threading
import time
import urllib.error
import wave

import numpy as np
import pytest

from sayso.stt.base import DecodeAborted, Transcript, is_prompt_echo
from sayso.stt.remote import (
    RemoteTranscriber,
    _default_get,
    _until,
    _Upload,
    busy_retry_wait,
    encode_multipart,
    encode_wav,
)
from sayso.stt.whisper_local import WhisperLocalTranscriber

PROMPT = "हाँ, तो आज का plan यह है: पहले meeting, फिर client call. Let's get started. Okay, done. ठीक है।"
URL = "https://api.example.com"

CANNED = {
    "text": "आज क्या plan है? Let's get started.",
    "language": "hi",
    "duration": 4.5,
    "model": "syahi-hinglish",
    "syahi": {"raw": "um आज क्या plan है let's get started", "refined": True, "skipped": "",
              "used_fallback": False, "reason": "", "stt_ms": 140, "refine_ms": 210,
              "decode_ms": 12, "stt_backend": "whisper", "refine_backend": "ollama",
              "request_id": "abc"},
}


class FakePost:
    def __init__(self, reply=None, raises=None):
        self.reply, self.raises, self.calls = reply or CANNED, raises, []

    def __call__(self, url, body, content_type, timeout_s):
        self.calls.append((url, body, content_type, timeout_s))
        if self.raises is not None:
            raise self.raises
        return self.reply


def parts_of(body: bytes, content_type: str) -> dict:
    """Parse a multipart body into {field: (filename, payload bytes)} with the stdlib."""
    msg = email.message_from_bytes(b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body,
                                   policy=email.policy.HTTP)
    out = {}
    for part in msg.iter_parts():
        out[part.get_param("name", header="content-disposition")] = (
            part.get_filename(), part.get_payload(decode=True))
    return out


class FakeLocal:
    """Stands in for WhisperLocalTranscriber. Records whether it was ever used."""

    name = "whisper"

    def __init__(self, text="local text", reason=""):
        self.text, self.last_reason = text, reason
        self.transcribes, self.warmups = 0, 0

    def transcribe(self, audio, sample_rate, language):
        self.transcribes += 1
        return Transcript(text=self.text, language="hi", duration_s=1.0, backend=self.name,
                          avg_logprob=-0.5, no_speech_prob=0.2)

    def warmup(self):
        self.warmups += 1
        return 0.0


def make(post=None, fallback=None, get=None, prompt=PROMPT, timeout_s=6.0,
        timeout_per_audio_s=0.25, timeout_max_s=60.0, sleep=None, clock=None, **more):
    # `sleep` defaults to a no-op recorder, never time.sleep: no test here may really wait.
    extra = dict(more, **({"clock": clock} if clock is not None else {}))
    return RemoteTranscriber(URL, timeout_s, prompt, 5, fallback=fallback,
                             post=post or FakePost(), get=get,
                             timeout_per_audio_s=timeout_per_audio_s,
                             timeout_max_s=timeout_max_s,
                             sleep=sleep if sleep is not None else (lambda s: None), **extra)


# ---- the happy path -------------------------------------------------------------------------

def test_maps_the_response_onto_a_transcript(tone_audio):
    audio, sr = tone_audio
    t = make().transcribe(audio, sr, "hi")
    assert isinstance(t, Transcript)
    assert t.text == CANNED["syahi"]["raw"]
    assert t.final_text == CANNED["text"]
    assert t.language == "hi" and t.backend == "remote" and t.duration_s == 4.5
    assert t.used_fallback is False and t.refine_reason == "" and t.refine_skipped == ""
    assert t.refine_ms == 210 and t.refine_backend == "ollama"
    assert t.avg_logprob is None and t.no_speech_prob is None


def test_posts_multipart_wav_with_model_language_prompt_and_verbose_json(tone_audio):
    audio, sr = tone_audio
    post = FakePost()
    make(post=post).transcribe(audio, sr, "hi")
    url, body, content_type, timeout_s = post.calls[0]
    # tone_audio is 1.0 s: the base 6.0 s timeout plus 0.25 s/s of audio (the defaults) is 6.25.
    assert url == f"{URL}/v1/audio/transcriptions" and timeout_s == 6.25
    assert content_type.startswith("multipart/form-data; boundary=")
    parts = parts_of(body, content_type)
    assert parts["model"][1] == b"syahi-hinglish"
    assert parts["language"][1] == b"hi"
    assert parts["response_format"][1] == b"verbose_json"
    assert parts["prompt"][1].decode("utf-8") == PROMPT
    filename, wav = parts["file"]
    assert filename == "dictation.wav" and wav[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1


def test_with_only_english_the_server_gets_a_hint_without_hindi_words(tone_audio):
    audio, sr = tone_audio
    english = "plan meeting, client call. Let's get started. Okay, done."
    for language, hint in (("en", english), ("hi", PROMPT), ("auto", PROMPT)):
        post = FakePost()
        make(post=post).transcribe(audio, sr, language)
        assert parts_of(*post.calls[0][1:3])["prompt"][1].decode("utf-8") == hint
    reply = {**CANNED, "text": english, "syahi": {**CANNED["syahi"], "raw": english}}
    tr = make(FakePost(reply))
    assert tr.transcribe(audio, sr, "en").text == "" and tr.last_reason == "prompt_echo"


def test_posts_mode_and_refine_so_the_server_matches_the_macs_own_refine_config(tone_audio):
    """The Mac's `refine.mode` and `refine.backend = "none"` must travel to the server as
    extra form fields, or a server-finalized dictation silently ignores them (I3)."""
    audio, sr = tone_audio
    post = FakePost()
    RemoteTranscriber(URL, 6.0, PROMPT, 5, post=post, mode="hindi", refine=False).transcribe(
        audio, sr, "hi")
    _, body, content_type, _ = post.calls[0]
    parts = parts_of(body, content_type)
    assert parts["mode"][1] == b"hindi"
    assert parts["refine"][1] == b"false"


def test_resamples_before_it_sends():
    sr = 48000
    audio = np.zeros(sr, dtype=np.float32)  # one second at 48 kHz
    post = FakePost()
    make(post=post).transcribe(audio, sr, "hi")
    _, body, content_type, _ = post.calls[0]
    with wave.open(io.BytesIO(parts_of(body, content_type)["file"][1]), "rb") as w:
        assert w.getnframes() == 16000


# ---- the timeout scales with the clip, so a long dictation never times out --------------------

def test_a_short_clip_gets_the_base_timeout_plus_its_own_length():
    sr = 16000
    audio = np.zeros(sr, dtype=np.float32)  # 1.0 s
    post = FakePost()
    make(post=post, timeout_s=6.0, timeout_per_audio_s=0.25, timeout_max_s=60.0).transcribe(
        audio, sr, "hi")
    assert post.calls[0][3] == 6.25


def test_a_minute_long_clip_gets_a_proportionally_longer_timeout():
    """A known failure shape: a 59 s clip takes 5.8 s STT plus 1.2 s refine on the server under
    GPU contention, and a fixed 6.0 s client timeout fires anyway, sending a long
    dictation to the local model, which is 50 to 100 times slower."""
    sr = 16000
    audio = np.zeros(sr * 60, dtype=np.float32)  # 60.0 s
    post = FakePost()
    make(post=post, timeout_s=6.0, timeout_per_audio_s=0.25, timeout_max_s=60.0).transcribe(
        audio, sr, "hi")
    assert post.calls[0][3] == 21.0


def test_a_very_long_clip_is_capped_not_left_unbounded():
    sr = 16000
    audio = np.zeros(sr * 300, dtype=np.float32)  # 300.0 s
    post = FakePost()
    make(post=post, timeout_s=6.0, timeout_per_audio_s=0.25, timeout_max_s=60.0).transcribe(
        audio, sr, "hi")
    assert post.calls[0][3] == 60.0


def test_a_max_below_the_base_still_leaves_the_base_as_a_floor():
    """A misconfigured timeout_max_s under timeout_s must not shrink the timeout below the
    flat base every request already gets."""
    sr = 16000
    audio = np.zeros(sr, dtype=np.float32)  # 1.0 s
    post = FakePost()
    make(post=post, timeout_s=6.0, timeout_per_audio_s=0.25, timeout_max_s=2.0).transcribe(
        audio, sr, "hi")
    assert post.calls[0][3] == 6.0


def test_maps_loop_trimmed_from_the_server_reply(tone_audio):
    """CANNED carries no loop_trimmed key at all (the ordinary case), which
    test_maps_the_response_onto_a_transcript already covers via the False default; this is the
    other half, a reply that actually reports a trim."""
    audio, sr = tone_audio
    reply = {**CANNED, "syahi": {**CANNED["syahi"], "loop_trimmed": True}}
    t = make(post=FakePost(reply=reply)).transcribe(audio, sr, "hi")
    assert t.loop_trimmed is True


def test_maps_collapsed_implausible_rate_from_the_server_reply(tone_audio):
    audio, sr = tone_audio
    reply = {**CANNED, "syahi": {**CANNED["syahi"], "collapsed_implausible_rate": True}}
    t = make(post=FakePost(reply=reply)).transcribe(audio, sr, "hi")
    assert t.collapsed_implausible_rate is True
    assert make(post=FakePost()).transcribe(audio, sr, "hi").collapsed_implausible_rate is False


def test_model_name_is_configurable(tone_audio):
    audio, sr = tone_audio
    post = FakePost()
    RemoteTranscriber(URL, 6.0, PROMPT, 5, post=post, model="whisper-large-v3").transcribe(audio, sr, "hi")
    _, body, content_type, _ = post.calls[0]
    assert parts_of(body, content_type)["model"][1] == b"whisper-large-v3"


def test_encode_multipart_is_parseable_and_carries_utf8_fields():
    body, ctype = encode_multipart({"prompt": "नमस्ते"}, "file", "x.wav", b"RIFFdata")
    parts = parts_of(body, ctype)
    assert parts["prompt"][1].decode("utf-8") == "नमस्ते"
    assert parts["file"] == ("x.wav", b"RIFFdata")


def test_a_raw_model_reply_leaves_final_text_none_for_local_finalize(tone_audio):
    """A `whisper-large-v3` reply never ran the refiner server-side; `final_text` must stay
    None so `Session.process_audio` runs its own local finalize on the raw text, the way the
    README promises ("the Mac then cleans it up itself") instead of pasting normalized raw
    text with no refine at all, which is the bug I3 named (formerly this carried the server's
    unrefined text as if it were finished)."""
    audio, sr = tone_audio
    reply = {**CANNED, "model": "whisper-large-v3",
             "syahi": {**CANNED["syahi"], "refined": False, "refine_backend": ""}}
    t = make(post=FakePost(reply=reply)).transcribe(audio, sr, "hi")
    assert t.text == CANNED["syahi"]["raw"] and t.final_text is None


def test_refine_false_leaves_final_text_none_even_for_the_refined_model(tone_audio):
    """Asking for `refine=false` on the default model must not be silently promoted back to
    a finished dictation just because the reply's `model` field still says syahi-hinglish."""
    audio, sr = tone_audio
    t = RemoteTranscriber(URL, 6.0, PROMPT, 5, post=FakePost(), refine=False).transcribe(
        audio, sr, "hi")
    assert t.final_text is None


def test_encode_wav_round_trips_amplitude():
    x = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    with wave.open(io.BytesIO(encode_wav(x, 16000)), "rb") as w:
        back = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert list(back) == [0, 16383, -16383, 32767, -32767]


@pytest.mark.parametrize("half, shown", [("\\ud83d", "\ufffd"), ("\\ude00", "\ufffd"),
                                         ("\\ud83d\\ude00", "\U0001f600")])
def test_half_an_emoji_from_the_server_costs_no_dictation(tone_audio, half, shown):
    """JSON can hold half an emoji. No clipboard and no history file takes one, so the whole dictation
    was lost. A whole emoji stays what it is."""
    audio, sr = tone_audio
    said = json.loads(f'"कल मिलते हैं {half} okay"')
    reply = {**CANNED, "text": said, "language": "hi" + json.loads(f'"{half}"'),
             "syahi": {**CANNED["syahi"], "raw": said, "reason": said, "skipped": said,
                       "refine_backend": said}}
    t = make(FakePost(reply)).transcribe(audio, sr, "hi")
    whole = f"कल मिलते हैं {shown} okay"
    assert (t.text, t.final_text, t.refine_reason, t.refine_skipped, t.refine_backend) == (whole,) * 5
    assert t.language == "hi" + shown
    json.dumps(dataclasses.asdict(t), ensure_ascii=False).encode("utf-8")
    silent = make(FakePost({**reply, "text": "", "syahi": {"raw": "", "reason": said}}))
    assert silent.transcribe(audio, sr, "hi").text == "" and silent.last_reason == whole


# ---- the echo guard, shared with the local backend ------------------------------------------

def test_remote_prompt_echo_is_dropped_the_same_way(tone_audio):
    audio, sr = tone_audio
    reply = {**CANNED, "text": PROMPT, "syahi": {**CANNED["syahi"], "raw": PROMPT}}
    tr = make(FakePost(reply))
    t = tr.transcribe(audio, sr, "hi")
    assert t.text == "" and t.final_text == "" and tr.last_reason == "prompt_echo"


def test_shared_echo_helper_is_the_one_both_backends_call():
    """One implementation, one set of rules. If this ever diverges, the same silence
    pastes a sentence Savita never said on one box and not on the other."""
    assert is_prompt_echo(PROMPT, PROMPT) is True
    assert is_prompt_echo(PROMPT, f"{PROMPT} और कुछ") is True
    assert is_prompt_echo(PROMPT, "client call") is False
    assert is_prompt_echo("", PROMPT) is False
    assert is_prompt_echo(PROMPT, "") is False


@pytest.mark.parametrize("hint", ["Meera.", "Meera, Asha.", "Meera Iyer Rao.", "Meera Iyer, Asha Rao.",
                                  "Bank of Kavya Rao.", "A.R. Rao.", "M. S. Iyer.", "M. S. Iyer, Asha.",
                                  "Dr. M. Iyer, A.R. Rao.", "डॉ. एस. राव।", "www.example.co.in.",
                                  "Re:Zero, Meera.", "https://example.com:8080."])
def test_a_hint_of_one_or_two_names_takes_no_sentence_away(hint):
    """What is left with only English, a Hindi hint of one's own and one name in the Dictionary."""
    assert is_prompt_echo(hint, f"Please send the invoice to {hint}") is False
    assert is_prompt_echo(hint, hint) is True
    for again in (f"{hint} {hint} {hint}", f"{hint[:-1]}, {hint}"):   # a model that goes in circles
        assert is_prompt_echo(hint, again) is True
    assert is_prompt_echo(hint, "Meera! Meera!") is False             # somebody calls her
    assert is_prompt_echo("ठीक है।", "ठीक है, ठीक है।") is True         # the danda is no word


@pytest.mark.parametrize("hint", ["Meera, Asha, Rahul.", "Meera; Asha; Rahul", "Meera: Asha: Rahul",
                                  "Meera! Asha! Rahul", "Meera? Asha? Rahul",
                                  "Hello. Meera here. Okay.", "मीरा. आशा. राहुल.", "नमस्ते। मीरा। आशा।",
                                  "notes on the new budget"])
def test_a_list_or_a_sentence_from_the_hint_is_an_echo_also_with_words_around_it(hint):
    """Nobody says these three things in this order, or the hint of one's own word for word."""
    assert is_prompt_echo(hint, f"So {hint} Okay.") is True


# ---- the fallback ---------------------------------------------------------------------------

def test_timeout_uses_the_fallback_and_marks_the_backend(tone_audio):
    audio, sr = tone_audio
    local = FakeLocal()
    tr = make(FakePost(raises=TimeoutError("timed out")), fallback=local)
    t = tr.transcribe(audio, sr, "hi")
    assert t.text == "local text"
    assert t.backend == "whisper(fallback)"
    assert tr.last_reason == "remote_unreachable:TimeoutError"
    assert local.transcribes == 1


def test_fallback_reason_names_the_exception_type(tone_audio):
    audio, sr = tone_audio
    tr = make(FakePost(raises=ConnectionRefusedError()), fallback=FakeLocal())
    tr.transcribe(audio, sr, "hi")
    assert tr.last_reason == "remote_unreachable:ConnectionRefusedError"


def test_the_local_reason_is_appended_not_swallowed(tone_audio):
    """An empty fallback result prints last_reason. "prompt_echo" alone would hide
    the fact that the server was down at the same time."""
    audio, sr = tone_audio
    tr = make(FakePost(raises=TimeoutError()), fallback=FakeLocal(text="", reason="prompt_echo"))
    assert tr.transcribe(audio, sr, "hi").text == ""
    assert tr.last_reason == "remote_unreachable:TimeoutError,prompt_echo"


def test_without_a_fallback_the_error_is_raised(tone_audio):
    audio, sr = tone_audio
    tr = make(FakePost(raises=TimeoutError("timed out")), fallback=None)
    with pytest.raises(TimeoutError):
        tr.transcribe(audio, sr, "hi")


def test_a_good_call_never_touches_the_fallback(tone_audio):
    audio, sr = tone_audio
    local = FakeLocal()
    make(fallback=local).transcribe(audio, sr, "hi")
    assert local.transcribes == 0


def test_last_reason_is_cleared_between_dictations(tone_audio):
    audio, sr = tone_audio
    tr = make(FakePost(raises=TimeoutError()), fallback=FakeLocal())
    tr.transcribe(audio, sr, "hi")
    tr._post = FakePost()
    assert tr.transcribe(audio, sr, "hi").text == CANNED["syahi"]["raw"]
    assert tr.last_reason == ""


# ---- warmup ---------------------------------------------------------------------------------

def test_warmup_gets_health_and_returns_elapsed_seconds():
    calls = []
    tr = make(get=lambda url, timeout_s: calls.append((url, timeout_s)) or {"ok": True})
    took = tr.warmup()
    assert calls == [(f"{URL}/health", 3.0)]
    assert isinstance(took, float) and took >= 0.0
    assert tr.last_warmup_error == ""


def test_warmup_does_not_raise_and_records_the_error_type():
    def boom(url, timeout_s):
        raise OSError("no route to host")

    tr = make(get=boom)
    assert tr.warmup() >= 0.0
    assert tr.last_warmup_error == "OSError"


def test_a_failed_warmup_warms_the_fallback_instead():
    """Otherwise the first dictation of the day is the one that pays for the 1.5 GB load."""
    def boom(url, timeout_s):
        raise OSError()

    local = FakeLocal()
    make(get=boom, fallback=local).warmup()
    assert local.warmups == 1


def test_a_good_warmup_leaves_the_local_model_unloaded():
    local = FakeLocal()
    make(get=lambda url, timeout_s: {"ok": True}, fallback=local).warmup()
    assert local.warmups == 0


def real_local(loads):
    """A real WhisperLocalTranscriber whose faster-whisper model is a counter."""
    return WhisperLocalTranscriber("small", "int8", PROMPT, 5,
                                   model_factory=lambda size, ct, device: loads.append(1) or object())


def test_a_healthy_server_never_builds_the_local_model_at_startup():
    """1.5 GB into a 16 GB Mac as insurance against an outage that has not happened is
    the exact cost this backend exists to avoid. Nothing loads while the server answers."""
    loads = []
    local = real_local(loads)
    make(get=lambda url, timeout_s: {"ok": True}, fallback=local).warmup()
    assert loads == [] and local._model is None


def test_a_failed_health_check_loads_the_local_model_there_and_then():
    """The other half of the same bargain: once the server is known to be down, the load
    happens during warm-up, not in the middle of the first sentence of the day."""
    def boom(url, timeout_s):
        raise OSError()

    loads = []
    local = real_local(loads)
    make(get=boom, fallback=local).warmup()
    assert loads == [1] and local._model is not None


def test_a_broken_fallback_warmup_is_still_not_a_dead_start():
    class BadLocal(FakeLocal):
        def warmup(self):
            raise RuntimeError("no model on disk")

    def boom(url, timeout_s):
        raise OSError()

    tr = make(get=boom, fallback=BadLocal())
    assert tr.warmup() >= 0.0
    assert tr.last_warmup_error == "OSError"


# ---- M6: a server that is still loading answers 503, not "unreachable" ----------------------

def test_default_get_returns_the_body_of_a_loading_503(monkeypatch):
    from sayso.stt.remote import _default_get

    def raise_503(request, timeout=None):
        body = io.BytesIO(b'{"ok": true, "ready": false}')
        raise urllib.error.HTTPError(f"{URL}/health", 503, "loading", {}, body)

    monkeypatch.setattr("urllib.request.OpenerDirector.open", lambda self, *a, **k: raise_503(*a, **k))
    assert _default_get(f"{URL}/health", 3.0) == {"ok": True, "ready": False}


def test_default_get_still_raises_a_non_503_http_error(monkeypatch):
    from sayso.stt.remote import _default_get

    def raise_500(request, timeout=None):
        raise urllib.error.HTTPError(f"{URL}/health", 500, "boom", {}, io.BytesIO(b""))

    monkeypatch.setattr("urllib.request.OpenerDirector.open", lambda self, *a, **k: raise_500(*a, **k))
    with pytest.raises(urllib.error.HTTPError):
        _default_get(f"{URL}/health", 3.0)


def test_a_loading_server_does_not_load_the_local_fallback():
    """`ready: false` means the box is up and will answer soon; loading 1.5 GB of local
    model for a wait that is over in seconds would be the opposite of a warning."""
    local = FakeLocal()
    tr = make(get=lambda url, timeout_s: {"ok": True, "ready": False}, fallback=local)
    tr.warmup()
    assert local.warmups == 0
    assert tr.last_warmup_error == ""


def test_a_ready_server_is_not_treated_as_loading():
    local = FakeLocal()
    tr = make(get=lambda url, timeout_s: {"ok": True, "ready": True}, fallback=local)
    tr.warmup()
    assert local.warmups == 0
    assert tr.last_warmup_error == ""


# ---- the service answered and refused -------------------------------------------------------

def http_error(status):
    return urllib.error.HTTPError(f"{URL}/v1/audio/transcriptions", status, "nope", {}, None)


def test_a_503_from_a_busy_gpu_falls_back_and_is_named_by_status(tone_audio):
    """A busy GPU and a dead box are both a local dictation, but they send you to
    different places, so the record does not call them the same thing."""
    audio, sr = tone_audio
    local = FakeLocal()
    tr = make(FakePost(raises=http_error(503)), fallback=local)
    t = tr.transcribe(audio, sr, "hi")
    assert t.backend == "whisper(fallback)"
    assert tr.last_reason == "remote_error:503"
    assert local.transcribes == 1


def test_a_503_with_retry_after_from_a_restarting_server_falls_back_locally(tone_audio):
    """The server answers 503 plus Retry-After when its GPU context is poisoned and it is
    about to exit for a systemd restart. The client does not wait: the dictation runs on the
    local model now, and the record names the status."""
    audio, sr = tone_audio
    local = FakeLocal()
    err = urllib.error.HTTPError(f"{URL}/v1/audio/transcriptions", 503, "gpu_unavailable",
                                 {"Retry-After": "30"}, None)
    tr = make(FakePost(raises=err), fallback=local)
    t = tr.transcribe(audio, sr, "hi")
    assert t.backend == "whisper(fallback)" and t.text == local.text
    assert tr.last_reason == "remote_error:503" and local.transcribes == 1


def test_a_503_without_a_fallback_raises_instead_of_hiding_the_outage(tone_audio):
    audio, sr = tone_audio
    tr = make(FakePost(raises=http_error(503)), fallback=None)
    with pytest.raises(urllib.error.HTTPError):
        tr.transcribe(audio, sr, "hi")


def test_a_413_is_named_apart_from_a_503(tone_audio):
    audio, sr = tone_audio
    tr = make(FakePost(raises=http_error(413)), fallback=FakeLocal())
    tr.transcribe(audio, sr, "hi")
    assert tr.last_reason == "remote_error:413"


def test_a_transport_failure_is_still_unreachable_not_an_error_status(tone_audio):
    """HTTPError is a subclass of URLError and of OSError. If the order of those two
    except clauses ever flips, every 503 starts reporting as an unreachable box."""
    audio, sr = tone_audio
    tr = make(FakePost(raises=urllib.error.URLError("no route")), fallback=FakeLocal())
    tr.transcribe(audio, sr, "hi")
    assert tr.last_reason == "remote_unreachable:URLError"


def test_a_certificate_that_cannot_be_verified_is_noted_as_that(tone_audio):
    """The same word as for the clean-up server. `URLError` looks like a server that is away."""
    audio, sr = tone_audio
    refused = urllib.error.URLError(ssl.SSLCertVerificationError("self-signed certificate"))
    tr = make(FakePost(raises=refused), fallback=FakeLocal())
    tr.transcribe(audio, sr, "hi")
    assert tr.last_reason == "remote_unreachable:certificate"


def test_an_http_error_without_a_fallback_is_raised(tone_audio):
    audio, sr = tone_audio
    tr = make(FakePost(raises=http_error(500)), fallback=None)
    with pytest.raises(urllib.error.HTTPError):
        tr.transcribe(audio, sr, "hi")


# ---- a busy server is retried once, nothing else is --------------------------------------------

def api_error(status, type_, retry_after=None):
    """The HTTPError the real server's JSON error shape produces (server/app.py)."""
    body = io.BytesIO(json.dumps({"error": {"message": "m", "type": type_}}).encode())
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    return urllib.error.HTTPError(f"{URL}/v1/audio/transcriptions", status, "x", headers, body)


def busy(retry_after="1"):
    return api_error(503, "server_busy", retry_after)


class ScriptedPost:
    """Each call raises the next scripted exception, or returns it if it is a dict."""

    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def __call__(self, url, body, content_type, timeout_s):
        self.calls.append((url, body, content_type, timeout_s))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def test_a_server_busy_503_is_retried_once_and_the_retry_succeeds(tone_audio):
    audio, sr = tone_audio
    post, sleeps, local = ScriptedPost(busy(), CANNED), [], FakeLocal()
    tr = make(post, fallback=local, sleep=sleeps.append)
    t = tr.transcribe(audio, sr, "hi")
    assert t.backend == "remote" and t.text == CANNED["syahi"]["raw"]
    assert len(post.calls) == 2 and local.transcribes == 0
    assert sleeps == [1.0] and tr.last_busy_retry is True and tr.last_reason == ""
    # The same request goes out again, byte for byte, on the same per-request timeout.
    assert post.calls[0] == post.calls[1]


def test_a_second_server_busy_falls_back_without_a_third_try(tone_audio):
    audio, sr = tone_audio
    post, sleeps, local = ScriptedPost(busy(), busy()), [], FakeLocal()
    tr = make(post, fallback=local, sleep=sleeps.append)
    t = tr.transcribe(audio, sr, "hi")
    assert t.backend == "whisper(fallback)" and local.transcribes == 1
    assert len(post.calls) == 2 and sleeps == [1.0]
    assert tr.last_reason == "remote_error:503" and tr.last_busy_retry is True


def test_a_busy_then_unreachable_retry_falls_back_as_unreachable(tone_audio):
    audio, sr = tone_audio
    post = ScriptedPost(busy(), urllib.error.URLError("no route"))
    tr = make(post, fallback=FakeLocal())
    tr.transcribe(audio, sr, "hi")
    assert tr.last_reason == "remote_unreachable:URLError" and tr.last_busy_retry is True


def test_a_second_server_busy_without_a_fallback_raises(tone_audio):
    audio, sr = tone_audio
    tr = make(ScriptedPost(busy(), busy()), fallback=None)
    with pytest.raises(urllib.error.HTTPError):
        tr.transcribe(audio, sr, "hi")


@pytest.mark.parametrize("err", [
    api_error(503, "something_new", "1"),
    http_error(503),                       # no body at all
    api_error(500, "server_error"),
    api_error(413, "invalid_request_error"),
    api_error(429, "server_busy", "1"),    # the type alone is not enough: it has to be a 503
])
def test_other_errors_are_never_retried(tone_audio, err):
    audio, sr = tone_audio
    post, sleeps, local = ScriptedPost(err, CANNED), [], FakeLocal()
    tr = make(post, fallback=local, sleep=sleeps.append)
    t = tr.transcribe(audio, sr, "hi")
    assert t.backend == "whisper(fallback)" and local.transcribes == 1
    assert len(post.calls) == 1 and sleeps == [] and tr.last_busy_retry is False
    assert tr.last_reason == f"remote_error:{err.code}"


def test_a_transport_failure_is_not_retried(tone_audio):
    audio, sr = tone_audio
    post, sleeps = ScriptedPost(TimeoutError("slow"), CANNED), []
    tr = make(post, fallback=FakeLocal(), sleep=sleeps.append)
    tr.transcribe(audio, sr, "hi")
    assert len(post.calls) == 1 and sleeps == [] and tr.last_busy_retry is False


def test_the_busy_flag_is_cleared_between_dictations(tone_audio):
    audio, sr = tone_audio
    tr = make(ScriptedPost(busy(), CANNED, CANNED))
    tr.transcribe(audio, sr, "hi")
    assert tr.last_busy_retry is True
    tr.transcribe(audio, sr, "hi")
    assert tr.last_busy_retry is False


@pytest.mark.parametrize("header, expected", [
    ("1", 1.0),
    ("0", 0.0),
    ("0.5", 0.5),
    ("2", 2.0),
    ("30", 2.0),          # capped: the wait is bounded whatever the server says
    ("1e9", 2.0),
    ("-5", 0.0),
    (None, 1.0),          # no header: the default
    ("", 1.0),
    ("soon", 1.0),
    ("Wed, 21 Oct 2026 07:28:00 GMT", 1.0),   # the HTTP-date form is not honoured
    ("nan", 1.0),
    ("inf", 1.0),
])
def test_retry_after_is_parsed_defaulted_and_capped(header, expected):
    assert busy_retry_wait(busy(header)) == expected


def test_a_busy_503_whose_headers_are_missing_still_gets_the_default():
    err = urllib.error.HTTPError(URL, 503, "x", None,
                                 io.BytesIO(b'{"error": {"type": "server_busy"}}'))
    assert busy_retry_wait(err) == 1.0


def test_the_retry_sleeps_the_parsed_wait(tone_audio):
    audio, sr = tone_audio
    sleeps = []
    make(ScriptedPost(busy("30"), CANNED), sleep=sleeps.append).transcribe(audio, sr, "hi")
    assert sleeps == [2.0]


# ---- a loading or restarting server is waited for, bounded, then retried once ------------------

class FakeTime:
    """One clock for both `sleep` and `clock`: sleeping advances it, nothing really waits."""

    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


class ScriptedGet:
    """Each /health poll returns the next scripted dict or raises the next exception. The last
    step repeats, so "never ready" is one step. `cost` is how long each poll takes; `hang=True`
    makes a poll take the full `timeout_s` it was given (a poll that hangs to its timeout).
    `calls` holds (timeout_s, time_when_called) so a test can compare them to the time left."""

    def __init__(self, ft, *script, cost=0.0, hang=False):
        self.ft, self.script, self.cost, self.hang, self.calls = ft, list(script), cost, hang, []

    def __call__(self, url, timeout_s):
        assert url == f"{URL}/health"
        self.calls.append((timeout_s, self.ft.now))
        self.ft.now += timeout_s if self.hang else self.cost
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        return step


NOT_READY = {"ok": True, "ready": False}
READY = {"ok": True, "ready": True}
LOADING = lambda: api_error(503, "server_loading", "30")  # noqa: E731
GPU_GONE = lambda: api_error(503, "gpu_unavailable", "60")  # noqa: E731
PROXY_502 = lambda: http_error(502)  # noqa: E731  (no body: a reverse proxy with no port behind it)
PROXY_504 = lambda: http_error(504)  # noqa: E731


def waiter(ft, get, post, fallback=None, **kw):
    return make(post, fallback=fallback, get=get, sleep=ft.sleep, clock=ft.clock, **kw)


@pytest.mark.parametrize("err_factory", [LOADING, GPU_GONE, PROXY_502, PROXY_504])
def test_a_not_ready_refusal_polls_health_then_retries_once_and_succeeds(tone_audio, err_factory):
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, NOT_READY, NOT_READY, READY)
    post, local = ScriptedPost(err_factory(), CANNED), FakeLocal()
    tr = waiter(ft, get, post, local)
    t = tr.transcribe(audio, sr, "hi")
    assert t.backend == "remote" and t.text == CANNED["syahi"]["raw"]
    assert local.transcribes == 0 and len(post.calls) == 2
    assert post.calls[0] == post.calls[1]
    assert len(get.calls) == 3
    assert ft.sleeps == [1.0, 1.0]            # one second between polls, none after ready
    assert tr.last_ready_wait is True and tr.last_busy_retry is False and tr.last_reason == ""


def test_an_empty_body_502_behind_an_off_network_health_is_still_waited_for(tone_audio):
    """The proxy answers 502 while the port is closed: the first health poll may be refused too,
    then not ready, then ready. Two posts, and the dictation stays on the server."""
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, urllib.error.URLError("refused"), NOT_READY, READY)
    post, local = ScriptedPost(PROXY_502(), CANNED), FakeLocal()
    t = waiter(ft, get, post, local).transcribe(audio, sr, "hi")
    assert t.backend == "remote" and len(post.calls) == 2 and local.transcribes == 0
    assert len(get.calls) == 3


def test_a_502_that_carries_a_real_error_type_is_not_waited_for(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, READY)
    post, local = ScriptedPost(api_error(502, "something_else"), CANNED), FakeLocal()
    t = waiter(ft, get, post, local).transcribe(audio, sr, "hi")
    assert t.backend == "whisper(fallback)" and get.calls == [] and ft.sleeps == []
    assert local.transcribes == 1


def test_a_server_that_is_ready_on_the_first_poll_is_retried_without_sleeping(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    tr = waiter(ft, ScriptedGet(ft, READY), ScriptedPost(LOADING(), CANNED), FakeLocal())
    assert tr.transcribe(audio, sr, "hi").backend == "remote"
    assert ft.sleeps == [] and tr.last_ready_wait is True


@pytest.mark.parametrize("err_factory, budget", [(LOADING, 30.0), (PROXY_502, 30.0),
                                                  (PROXY_504, 30.0), (GPU_GONE, 45.0)])
def test_a_server_that_never_becomes_ready_falls_back_after_its_budget(tone_audio, err_factory,
                                                                      budget):
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, NOT_READY)
    post, local = ScriptedPost(err_factory(), CANNED), FakeLocal()
    tr = waiter(ft, get, post, local)
    t = tr.transcribe(audio, sr, "hi")
    assert t.backend == "whisper(fallback)" and local.transcribes == 1
    assert len(post.calls) == 1                       # the request is not retried
    assert ft.now == budget and len(get.calls) == int(budget)
    assert tr.last_ready_wait is True and tr.last_reason.startswith("remote_error:")


def test_the_budgets_are_configurable(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    tr = waiter(ft, ScriptedGet(ft, NOT_READY), ScriptedPost(LOADING()), FakeLocal(),
                ready_wait_s=5.0, gpu_restart_wait_s=9.0, ready_poll_interval_s=2.0)
    tr.transcribe(audio, sr, "hi")
    assert ft.sleeps == [2.0, 2.0, 1.0] and ft.now == 5.0
    ft2 = FakeTime()
    tr = waiter(ft2, ScriptedGet(ft2, NOT_READY), ScriptedPost(GPU_GONE()), FakeLocal(),
                ready_wait_s=5.0, gpu_restart_wait_s=9.0)
    tr.transcribe(audio, sr, "hi")
    assert ft2.now == 9.0


def test_a_poll_that_hangs_to_its_timeout_still_ends_within_the_budget(tone_audio):
    """Every poll takes the whole timeout it is given. Each poll's timeout is capped by the time
    left, so the wait never passes the budget and the last timeouts shrink."""
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, NOT_READY, hang=True)
    tr = waiter(ft, get, ScriptedPost(GPU_GONE()), FakeLocal())
    tr.transcribe(audio, sr, "hi")
    assert ft.now <= 45.0 + 1e-9
    assert all(timeout <= 45.0 - called_at + 1e-9 for timeout, called_at in get.calls)
    timeouts = [timeout for timeout, _ in get.calls]
    assert max(timeouts) == 3.0 and timeouts[-1] < 3.0     # the last one was cut to what was left
    assert timeouts == sorted(timeouts, reverse=True)      # never grows


def test_a_restart_that_refuses_connections_for_a_while_is_polled_through(tone_audio):
    """The unit is down between the 503 and the new process: connection refused is not an
    answer, it is polled again until the box says ready."""
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, urllib.error.URLError("refused"), urllib.error.URLError("refused"),
                      NOT_READY, READY)
    tr = waiter(ft, get, ScriptedPost(GPU_GONE(), CANNED), FakeLocal())
    assert tr.transcribe(audio, sr, "hi").backend == "remote"
    assert len(get.calls) == 4


def test_a_server_that_never_comes_back_falls_back_after_the_bound_not_before(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    tr = waiter(ft, ScriptedGet(ft, urllib.error.URLError("refused")), ScriptedPost(GPU_GONE()),
                FakeLocal())
    assert tr.transcribe(audio, sr, "hi").backend == "whisper(fallback)"
    assert ft.now == 45.0


def test_the_retry_after_a_wait_is_not_waited_for_again(tone_audio):
    """Exactly one retry: a second not-ready answer after the wait falls back at once, with no
    second round of polling."""
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, READY)
    post, local = ScriptedPost(LOADING(), LOADING()), FakeLocal()
    tr = waiter(ft, get, post, local)
    t = tr.transcribe(audio, sr, "hi")
    assert t.backend == "whisper(fallback)" and len(post.calls) == 2 and len(get.calls) == 1
    assert tr.last_reason == "remote_error:503"


def test_a_long_outage_is_not_waited_for_again_within_a_minute(tone_audio):
    """The first dictation pays the whole wait. The next ones, inside 60 s of that timing out,
    check /health once and fall back at once, with no sleeping and no wait line."""
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, NOT_READY)
    lines = []
    tr = waiter(ft, get, ScriptedPost(LOADING(), LOADING(), LOADING()), FakeLocal())
    tr.on_wait = lines.append
    tr.transcribe(audio, sr, "hi")
    assert ft.now == 30.0 and len(get.calls) == 30 and lines == [30.0]
    polls, slept, now = len(get.calls), len(ft.sleeps), ft.now
    t = tr.transcribe(audio, sr, "hi")                      # 0 s after the timeout
    assert t.backend == "whisper(fallback)" and tr.last_ready_wait is True
    assert len(get.calls) == polls + 1                      # exactly one poll
    assert len(ft.sleeps) == slept and ft.now == now        # and no sleep
    assert lines == [30.0]                                  # no second wait line
    ft.now += 59.0
    tr.transcribe(audio, sr, "hi")
    assert len(get.calls) == polls + 2 and len(ft.sleeps) == slept


def test_after_a_minute_the_next_dictation_waits_again_in_full(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, NOT_READY)
    lines = []
    tr = waiter(ft, get, ScriptedPost(LOADING(), LOADING()), FakeLocal())
    tr.on_wait = lines.append
    tr.transcribe(audio, sr, "hi")
    ft.now += 61.0
    before = ft.now
    tr.transcribe(audio, sr, "hi")
    assert ft.now == before + 30.0 and lines == [30.0, 30.0]


def test_the_quick_check_during_a_long_outage_retries_when_the_server_is_back(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, NOT_READY, NOT_READY, NOT_READY, READY)
    get.script = [NOT_READY] * 30 + [READY]
    tr = waiter(ft, get, ScriptedPost(LOADING(), LOADING(), CANNED, LOADING(), CANNED),
                FakeLocal())
    tr.transcribe(audio, sr, "hi")                          # times out, falls back
    assert tr.transcribe(audio, sr, "hi").backend == "remote"   # one check says ready: retried
    # The outage marker was cleared by the answer: the next outage waits in full again.
    now = ft.now
    get.script = [NOT_READY]
    tr.transcribe(audio, sr, "hi")
    assert ft.now - now > 1.0


def test_a_busy_retry_that_meets_a_loading_server_falls_back_at_once(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, READY)
    tr = waiter(ft, get, ScriptedPost(busy(), LOADING()), FakeLocal())
    assert tr.transcribe(audio, sr, "hi").backend == "whisper(fallback)"
    assert get.calls == [] and tr.last_busy_retry is True and tr.last_ready_wait is False


def test_busy_is_unchanged_it_sleeps_the_retry_after_and_never_polls_health(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, READY)
    tr = waiter(ft, get, ScriptedPost(busy("1"), CANNED), FakeLocal())
    assert tr.transcribe(audio, sr, "hi").backend == "remote"
    assert ft.sleeps == [1.0] and get.calls == []
    assert tr.last_busy_retry is True and tr.last_ready_wait is False


@pytest.mark.parametrize("exc", [urllib.error.URLError("no route"), TimeoutError("slow"),
                                 ConnectionRefusedError("refused")])
def test_a_transport_error_on_the_request_falls_back_immediately(tone_audio, exc):
    """A laptop away from the network must still dictate: no polling, no sleeping, no wait line."""
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, READY)
    lines = []
    post, local = ScriptedPost(exc, CANNED), FakeLocal()
    tr = waiter(ft, get, post, local)
    tr.on_wait = lines.append
    t = tr.transcribe(audio, sr, "hi")
    assert t.backend == "whisper(fallback)" and len(post.calls) == 1
    assert get.calls == [] and ft.sleeps == [] and ft.now == 0.0 and lines == []
    assert tr.last_ready_wait is False and tr.last_reason.startswith("remote_unreachable:")


def test_a_not_ready_server_without_a_fallback_raises_after_the_wait(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    tr = waiter(ft, ScriptedGet(ft, NOT_READY), ScriptedPost(LOADING()), None)
    with pytest.raises(urllib.error.HTTPError):
        tr.transcribe(audio, sr, "hi")
    assert ft.now == 30.0


def test_the_ready_wait_flag_is_cleared_between_dictations(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    tr = waiter(ft, ScriptedGet(ft, READY), ScriptedPost(LOADING(), CANNED, CANNED), None)
    tr.transcribe(audio, sr, "hi")
    assert tr.last_ready_wait is True
    tr.transcribe(audio, sr, "hi")
    assert tr.last_ready_wait is False


def test_the_wait_callback_gets_the_budget_once_and_a_broken_one_costs_nothing(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    lines = []
    tr = waiter(ft, ScriptedGet(ft, NOT_READY, READY), ScriptedPost(GPU_GONE(), CANNED), None)
    tr.on_wait = lines.append
    tr.transcribe(audio, sr, "hi")
    assert lines == [45.0]
    ft2 = FakeTime()
    tr = waiter(ft2, ScriptedGet(ft2, NOT_READY, READY), ScriptedPost(LOADING(), CANNED), None)

    def boom(seconds):
        raise RuntimeError("terminal gone")

    tr.on_wait = boom
    assert tr.transcribe(audio, sr, "hi").backend == "remote"


def test_a_health_503_body_with_ready_false_is_not_ready_and_true_is(tone_audio):
    """The real /health answers 503 with the same JSON body while loading; _default_get turns
    that into a dict, so the loop sees ready false rather than an exception."""
    err = urllib.error.HTTPError(f"{URL}/health", 503, "x", {},
                                 io.BytesIO(b'{"ok": true, "ready": false}'))
    from sayso.stt import remote as remote_mod
    import unittest.mock as mock
    with mock.patch.object(remote_mod.urllib.request.OpenerDirector, "open", side_effect=err):
        assert remote_mod._default_get(f"{URL}/health", 1.0) == {"ok": True, "ready": False}


def test_an_already_ready_server_prints_no_wait_line(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    lines = []
    tr = waiter(ft, ScriptedGet(ft, READY), ScriptedPost(LOADING(), CANNED), None)
    tr.on_wait = lines.append
    assert tr.transcribe(audio, sr, "hi").backend == "remote"
    assert lines == [] and ft.sleeps == []


def test_the_wait_line_comes_after_the_first_poll_not_before(tone_audio):
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, NOT_READY, READY)
    seen = []
    tr = waiter(ft, get, ScriptedPost(LOADING(), CANNED), None)
    tr.on_wait = lambda seconds: seen.append((seconds, len(get.calls)))
    tr.transcribe(audio, sr, "hi")
    assert seen == [(30.0, 1)]                  # once, with exactly one poll already made


def test_a_plain_success_clears_the_outage_marker(tone_audio):
    """Never ready -> timeout; then a POST that simply works; then another loading refusal: the
    third dictation waits the full budget again and the wait line fires a second time."""
    audio, sr = tone_audio
    ft = FakeTime()
    get = ScriptedGet(ft, NOT_READY)
    lines = []
    tr = waiter(ft, get, ScriptedPost(LOADING(), CANNED, LOADING()), FakeLocal())
    tr.on_wait = lines.append
    tr.transcribe(audio, sr, "hi")                       # waits 30 s, times out, falls back
    assert ft.now == 30.0 and lines == [30.0]
    assert tr.transcribe(audio, sr, "hi").backend == "remote"   # a plain success, no wait
    assert ft.now == 30.0
    tr.transcribe(audio, sr, "hi")                       # loading again, 30 s after: full wait
    assert ft.now == 60.0 and lines == [30.0, 30.0]


# ---- a reading that gives way to a dictation (Transcribe Again, sayso/again.py) ------------------

def test_a_second_reading_asks_the_server_as_a_dictation_does(tone_audio):
    """The same address, fields and sound, in one request."""
    audio, sr = tone_audio
    sent = []

    def post(url, body, content_type, timeout_s):
        size, body = len(body), body if isinstance(body, bytes) else body.read()
        assert size == len(body)
        sent.append((url, parts_of(body, content_type), timeout_s))
        return CANNED

    tr = make(post, get=lambda *args: pytest.fail("a second request"))
    first, second = (x.transcribe(audio, sr, "hi", mode="formal")
                     for x in (tr, tr.stoppable(lambda: False)))
    assert first == second and sent[0] == sent[1] and len(sent) == 2


@pytest.mark.parametrize("error", [lambda: urllib.error.URLError("refused"), LOADING])
def test_a_second_reading_has_no_stand_in_and_says_nothing_about_waiting(tone_audio, error):
    """The model on this Mac cannot be stopped, and the line about waiting belongs to a dictation. The
    dictations keep both."""
    audio, sr = tone_audio
    ft, local, lines = FakeTime(), FakeLocal(), []
    tr = waiter(ft, ScriptedGet(ft, NOT_READY), ScriptedPost(error(), error()), local,
                on_wait=lines.append)
    with pytest.raises(urllib.error.URLError):
        tr.stoppable(lambda: False).transcribe(audio, sr, "hi")
    assert (local.transcribes, lines) == (0, [])
    assert tr.transcribe(audio, sr, "hi").text == "local text" and local.transcribes == 1
    assert tr.last_reason and bool(lines) == (error is LOADING)


@pytest.mark.parametrize("silent", ["the answer", "the refusal", "the check", "the pause"])
def test_a_second_reading_does_not_wait_for_a_silent_server(tone_audio, silent):
    """A server can take a minute to answer, to say why not, or to come back. A dictation cannot
    wait for that."""
    audio, sr = tone_audio
    stopped, answers = threading.Event(), threading.Event()

    def hang(*args):
        stopped.set()   # the key is pressed now
        answers.wait(20)

    refusal = LOADING()
    if silent == "the refusal":
        refusal.read = hang
    tr = make(hang if silent == "the answer" else ScriptedPost(refusal),
              get=hang if silent == "the check" else lambda *args: NOT_READY,
              sleep=hang if silent == "the pause" else (lambda seconds: None))
    begun = time.monotonic()
    try:
        with pytest.raises(DecodeAborted):
            tr.stoppable(stopped.is_set).transcribe(audio, sr, "hi")
        assert time.monotonic() - begun < 5 and not answers.is_set()
    finally:
        answers.set()


def test_a_second_reading_sends_no_more_of_the_recording_once_it_is_stopped(tone_audio):
    audio, sr = tone_audio
    stopped, sent, ended = threading.Event(), [], threading.Event()

    def post(url, body, content_type, timeout_s):
        try:
            while block := body.read(8192):   # as http.client reads it
                sent.append(len(block))
                stopped.set()
        finally:
            ended.set()

    with pytest.raises(DecodeAborted):
        make(post).stoppable(stopped.is_set).transcribe(audio, sr, "hi")
    assert ended.wait(5) and sent == [8192]


def test_a_second_reading_that_stops_in_its_upload_hangs_up_first():
    """http.client only closes the connection. Over https something that the server sent lies unread
    in it by then, and macOS resets such a line instead of ending it: a server on the same Mac that
    waits for the rest is often not told."""
    told = []
    upload = _Upload(b"RIFF", lambda: True)
    upload.connected(lambda: told.append("the line has ended"))
    with pytest.raises(DecodeAborted):
        upload.read(4)
    assert told == ["the line has ended"]


def test_a_second_reading_looks_many_times_a_second_whether_to_stop(tone_audio):
    """Until then the server is at work for it, and the dictation waits."""
    audio, sr = tone_audio
    asked, often = [], threading.Event()

    def stop():
        asked.append(1)
        if len(asked) == 8:
            often.set()
        return False

    def post(*args):
        assert often.wait(4), "it looks too seldom"
        return CANNED

    assert make(post).stoppable(stop).transcribe(audio, sr, "hi").text


def broken_off():
    """The connection ends in the middle of the reason."""
    err = PROXY_502()
    err.read = lambda size: err.nothing_more_comes
    return err


def refused(err, reads):
    """`err`, and `reads` gets one more each time somebody reads the reason in its body."""
    read = getattr(err, "read", None)
    err.read = lambda size: reads.append(1) or read(size)
    return err


@pytest.mark.parametrize("times", [1, 2])
@pytest.mark.parametrize("refuse, asks_again, reads", [
    (LOADING, True, 1), (GPU_GONE, True, 1), (PROXY_502, True, 1), (PROXY_504, True, 1),
    (broken_off, True, 1), (lambda: busy("1.5"), True, 1),
    (lambda: api_error(503, "queue_full", "9"), False, 1), (lambda: api_error(401, "x"), False, 0),
    (lambda: api_error(413, "x"), False, 0), (lambda: api_error(500, "x"), False, 0)],
    ids=["LOADING", "GPU_GONE", "PROXY_502", "PROXY_504", "BROKEN_OFF", "BUSY", "OTHER", "401",
         "413", "500"])
def test_a_second_reading_takes_a_refusal_as_a_dictation_does(tone_audio, refuse, asks_again, reads,
                                                              times):
    """It waits for the server as long, asks as often, keeps the same marks, and reads the reason
    only where it counts: a server can stall in it."""
    audio, sr = tone_audio
    seen = []
    for second in (False, True):
        ft, read = FakeTime(), []
        get = ScriptedGet(ft, NOT_READY, READY)
        post = ScriptedPost(*[refused(refuse(), read) for _ in range(times)], CANNED)
        tr = waiter(ft, get, post)
        if second:
            tr = tr.stoppable(lambda: False)
        try:
            text = tr.transcribe(audio, sr, "hi").text
        except urllib.error.HTTPError as exc:
            text = exc.code
        seen.append((text, ft.sleeps, len(get.calls), len(post.calls), tr.last_busy_retry,
                     tr.last_ready_wait, len(read)))
    assert seen[0] == seen[1] and len(read) == reads
    assert isinstance(text, str) == (asks_again and times == 1)   # a text, or the number


def test_a_second_reading_that_is_stopped_already_asks_nobody(tone_audio):
    audio, sr = tone_audio
    post = FakePost()
    with pytest.raises(DecodeAborted):
        make(post).stoppable(lambda: True).transcribe(audio, sr, "hi")
    assert post.calls == []


def test_a_second_reading_that_is_stopped_before_it_reads_the_reason_hangs_up():
    """The refusal has come and its connection is still open. A server is told at once here too."""
    read, hung_up = [], []
    with pytest.raises(DecodeAborted):
        _until(lambda: True, read.append, "the refusal", leave=lambda: hung_up.append(True))
    assert read == [] and hung_up == [True]


def test_a_second_reading_keeps_no_line_open_after_an_answer_that_never_ends(monkeypatch):
    """A server on another machine sends `/health` on to https and does not finish that answer. Python
    reads it up to the time limit and closes the line with the last trace of the error. A server that
    takes one request at a time would miss the dictation behind it."""
    monkeypatch.setattr("sayso.connect.is_this_mac", lambda host: False)
    closed = threading.Event()

    def serve():
        line, _ = listening.accept()
        with line:
            line.settimeout(10)
            line.recv(65536)
            line.sendall(b"HTTP/1.1 302 Found\r\nLocation: https://server.example.com/health\r\n"
                         b"Content-Length: 10\r\n\r\nab")
            if line.recv(1) == b"":
                closed.set()

    with socket.create_server(("127.0.0.1", 0)) as listening:
        server = threading.Thread(target=serve, daemon=True)
        server.start()
        gc.disable()   # it would close the line some time later
        try:
            with pytest.raises(TimeoutError):
                _until(lambda: False, _default_get,
                       f"http://127.0.0.1:{listening.getsockname()[1]}/health", 0.3)
            assert closed.wait(5)
        finally:
            gc.enable()
            server.join(10)
