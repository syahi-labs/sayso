"""whisper.cpp's C calls, stood in for under pywhispercpp's real `Model` and Sayso's real
`PyWhisperCppEngine`: no model file is read and nothing runs in whisper.cpp, but every line of
Python between Sayso and `whisper_full` is the real one. Needs pywhispercpp (the `whispercpp`
extra), as the app does."""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest

# What a decode of some audio gives: one of these, picked by the audio, so the same audio always
# gives the same words and two pieces of a dictation rarely the same ones.
PHRASES = ("कृपया आज रिपोर्ट भेज दीजिए", "कल सुबह दस बजे मीटिंग है", "बिल का भुगतान हो गया है",
           "हमें आंकड़े दोबारा जांचने हैं", "सारा सामान पैक कर दिया", "टिकट दो लोगों के लिए बुक करो")


def phrase_for(audio: np.ndarray) -> str:
    data = np.ascontiguousarray(audio, dtype=np.float32).tobytes()
    return PHRASES[zlib.crc32(data) % len(PHRASES)]


class CppStandIn:
    """`engine` is a real `PyWhisperCppEngine` over the stand-in. Each decode (`whisper_full`
    without `detect_language`) takes the next step of `script`, (words, code): it decodes the
    first `words` words of its phrase (None: all of them) and returns `code`, which whisper.cpp
    makes 0 when it worked. With the script used up, a decode gives its whole phrase and 0. A
    detection (`detect_language`) finds Hindi and returns the next of `detect_codes`, else 0.
    `decodes` and `detects` keep the code of every call, in order; `whisper_full_parallel` is
    `whisper_full`, counted in `parallel`. `calls` keeps every call into the stand-in, with its
    arguments as plain values (an audio as its size and checksum, an object as its type and
    id). `gpu`: the load log says Metal is in use, as on an Apple Silicon Mac, where Sayso
    splits a long dictation into chunks."""

    def __init__(self, monkeypatch, tmp_path, script=(), detect_codes=(), gpu=True):
        model_module = pytest.importorskip("pywhispercpp.model")
        import _pywhispercpp as pw

        from sayso.stt import whispercpp

        self.script, self.detect_codes = list(script), list(detect_codes)
        self.decodes: list[int] = []
        self.detects: list[int] = []
        self.texts: list[str] = []      # what each decode wrote before it returned
        self.parallel = 0               # decodes asked for with `n_processors`
        self.calls: list[tuple] = []
        ctx, hindi = object(), pw.whisper_lang_id("hi")
        current: list[str] = []

        def whisper_full(c, params, audio, n_samples):
            assert c is ctx and n_samples == audio.size
            current.clear()
            if params.detect_language:
                code = self.detect_codes.pop(0) if self.detect_codes else 0
                self.detects.append(code)
                return code
            words, code = self.script.pop(0) if self.script else (None, 0)
            text = " ".join(phrase_for(audio).split()[:words])
            if text:
                current.append(" " + text)
            self.decodes.append(code)
            self.texts.append(text)
            return code

        def whisper_full_parallel(c, params, audio, n_samples, n_processors):
            self.parallel += 1
            return whisper_full(c, params, audio, n_samples)

        for name, fake in {
                "whisper_full": whisper_full,
                "whisper_full_parallel": whisper_full_parallel,
                "whisper_full_n_segments": lambda c: len(current),
                "whisper_full_get_segment_t0": lambda c, i: 0,
                "whisper_full_get_segment_t1": lambda c, i: 100,
                "whisper_full_get_segment_text": lambda c, i: current[i].encode("utf-8"),
                "whisper_full_n_tokens": lambda c, i: 1,
                "whisper_full_get_token_p": lambda c, i, j: 0.9,
                "whisper_full_lang_id": lambda c: hindi}.items():
            monkeypatch.setattr(pw, name, self._recorded(name, fake, ctx))

        class StandIn(model_module.Model):
            def _init_model(self):      # no model file is read; the log whisper.cpp would write
                self._ctx = ctx
                if gpu:
                    Path(self.redirect_whispercpp_logs_to).write_text(
                        "whisper_backend_init_gpu: using MTL0 backend\n", encoding="utf-8")

            def auto_detect_language(self, media, offset_ms=None, n_threads=None):
                return ("hi", np.float32(0.9)), {"hi": np.float32(0.9), "en": np.float32(0.1)}

            def __del__(self):          # nothing was loaded, so nothing to free
                pass

        # A name that is not a file would make pywhispercpp download a model: never here.
        monkeypatch.setattr(model_module.utils, "resolve_model_path", lambda name, *a, **k: name)
        monkeypatch.setattr(model_module, "Model", StandIn)
        self.engine = whispercpp.PyWhisperCppEngine(tmp_path / "ggml-stand-in.bin", beam_size=1,
                                                    use_gpu=gpu)
        assert self.engine.gpu is gpu

    def _recorded(self, name, fake, ctx):
        def seen(arg):
            if arg is ctx:
                return "ctx"
            if isinstance(arg, np.ndarray):
                data = np.ascontiguousarray(arg).tobytes()
                return ("audio", arg.dtype.str, arg.size, zlib.crc32(data))
            if isinstance(arg, (bool, int, float, str, bytes)) or arg is None:
                return arg
            return type(arg).__name__, id(arg)   # the same object in two calls: the same id

        def call(*args):
            self.calls.append((name, *map(seen, args)))
            return fake(*args)
        return call
