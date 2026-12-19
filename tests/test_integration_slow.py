"""Real whisper on the recorded fixtures. Run: uv run pytest -m slow tests/test_integration_slow.py -v"""
from pathlib import Path

import pytest

from sayso.bench import nfc, parse_sidecar
from sayso.cli import read_wav
from sayso.config import Config
from sayso.stt.whisper_local import WhisperLocalTranscriber

FIX = Path(__file__).parent / "fixtures"
NAMES = ["english-10s", "hindi-10s", "hinglish-10s"]


@pytest.mark.slow
@pytest.mark.timeout(300)
@pytest.mark.parametrize("name", NAMES)
def test_whisper_finds_expected_keywords(name):
    wav, txt = FIX / f"{name}.wav", FIX / f"{name}.txt"
    if not wav.exists():
        pytest.skip(f"record it first: uv run sayso record-fixture {name}")
    cfg = Config()
    t = WhisperLocalTranscriber(cfg.stt.whisper_model, cfg.stt.compute_type, cfg.stt.initial_prompt, cfg.stt.beam_size)
    audio, sr = read_wav(wav)
    lang = "en" if name.startswith("english") else "hi"
    keywords, _ = parse_sidecar(txt)
    out = nfc(t.transcribe(audio, sr, lang).text)
    missing = [k for k in keywords if nfc(k) not in out]
    assert not missing, f"missing {missing} in transcript: {out!r}"
