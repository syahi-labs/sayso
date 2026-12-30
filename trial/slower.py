"""A trial, not for main: does the text stay the same when speech comes 9% slower? So it does when the microphone's rate
goes from 44,100 to 48,000 in the middle of a dictation. And what comes out when it goes on at half speed until Sayso
ends the recording, as with 48,000 to 96,000? With Sayso's own speech model and public English recordings.
"""
import difflib
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from sayso.config import Config
from sayso.factories import make_whispercpp_transcriber
from sayso.stt.base import to_16k
from sayso.stt.models import DEFAULT_MODEL, ensure_model, models_dir
from sayso.stt.whispercpp import say_progress

BOOKS = "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/"
CLIPS = {"a book, 1": BOOKS + "1.flac", "a book, 2": BOOKS + "2.flac", "a book, 3": BOOKS + "3.flac",
         "a speech": "https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav"}


def sound(url):
    folder = tempfile.mkdtemp()
    subprocess.run(["curl", "-sSfL", "--max-time", "60", "-o", f"{folder}/clip", url], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", f"{folder}/clip", f"{folder}/clip.wav"], check=True)
    raw = Path(folder, "clip.wav").read_bytes()     # macOS 26 writes a form that Python 3.11's wave can't read
    at = raw.index(b"data") + 8
    return np.frombuffer(raw[at:at + (len(raw) - at) // 2 * 2], np.int16).astype(np.float32) / 32768


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


cfg = Config()
ensure_model(DEFAULT_MODEL, models_dir(""), say_progress(__import__("sys").stdout))
model = make_whispercpp_transcriber(cfg, "")
for name, url in CLIPS.items():
    clip = sound(url)
    half = len(clip) // 2
    first = None
    for how, audio in (("as it is", clip), ("9% slower", to_16k(clip, 14700)),
                       ("9% slower from the middle on", np.concatenate([clip[:half], to_16k(clip[half:], 14700)])),
                       ("half speed from the middle on, for 1.2 s", np.concatenate([clip[:half], to_16k(clip[half:half + 19200], 8000)]))):
        began = time.monotonic()
        said = words(model.transcribe(audio, 16000, cfg.stt.language).text)
        first = said if first is None else first
        blocks = difflib.SequenceMatcher(None, first, said, False).get_opcodes()
        other = [f"{' '.join(first[a:b]) or '-'} > {' '.join(said[c:d]) or '-'}" for what, a, b, c, d in blocks if what != "equal"]
        print(f"{name}, {how}: {len(audio) / 16000:.1f} s of sound, {len(said)} words, different: {len(other)} {other} "
              f"({time.monotonic() - began:.0f} s)", flush=True)
