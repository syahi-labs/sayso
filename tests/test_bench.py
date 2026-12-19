import wave

import numpy as np

from sayso.bench import keyword_hits, latin_ratio, nfc, parse_sidecar, run_bench
from sayso.config import Config
from sayso.refine.base import RefineResult
from sayso.stt.base import Transcript

PRECOMPOSED_QA = "क़"        # QA as one code point
DECOMPOSED_QA = "क़"  # KA followed by nukta


def write_wav(path, seconds=1.0, sr=16000):
    x = np.zeros(int(sr * seconds), dtype=np.float32)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


class T:
    name = "fake"
    last_reason = ""

    def transcribe(self, a, sr, lang):
        return Transcript("कल की meeting में client ने budget approve किया", "hi", len(a) / sr, "fake")

    def warmup(self):
        return 0.0


class R:
    name = "fake"

    def refine(self, text, mode):
        return RefineResult(text + "।", False, "", "fake")

    def warmup(self):
        return 0.0


def test_run_bench_counts_keyword_hits_and_latin_ratio(tmp_path):
    write_wav(tmp_path / "hinglish-10s.wav", seconds=2.0)
    (tmp_path / "hinglish-10s.txt").write_text("meeting\nbudget\nग्राहक\n", encoding="utf-8")
    rows = run_bench(Config(), tmp_path, T(), R())
    assert len(rows) == 1
    row = rows[0]
    assert row["name"] == "hinglish-10s"
    assert row["keyword_hits"] == 2 and row["keyword_total"] == 3
    assert row["refined"].endswith("।")
    assert set(row) >= {"audio_s", "stt_ms", "refine_ms", "raw", "latin_ratio", "latin_ratio_expected"}
    assert abs(row["latin_ratio"] - 4 / 9) < 1e-3  # 4 Latin tokens of 9
    assert row["latin_ratio_expected"] is None


def test_sidecar_latin_ratio_line_is_parsed_and_reported(tmp_path):
    write_wav(tmp_path / "hinglish-10s.wav")
    (tmp_path / "hinglish-10s.txt").write_text("latin_ratio=0.4\nmeeting\n", encoding="utf-8")
    row = run_bench(Config(), tmp_path, T(), R())[0]
    assert row["latin_ratio_expected"] == 0.4
    assert row["keyword_hits"] == 1 and row["keyword_total"] == 1


def test_keyword_match_ignores_case():
    """Whisper capitalises sentence starts, so a lower-case sidecar keyword used to miss."""
    assert keyword_hits("Budget approved", ["budget"]) == 1
    assert keyword_hits("the BUDGET was approved", ["Budget"]) == 1
    assert keyword_hits("कल की Meeting", ["meeting", "कल"]) == 2


def test_keyword_match_is_nfc_normalised_both_ways():
    assert PRECOMPOSED_QA != DECOMPOSED_QA
    assert nfc(PRECOMPOSED_QA) == nfc(DECOMPOSED_QA)
    assert keyword_hits(f"यह {DECOMPOSED_QA}लम है", [PRECOMPOSED_QA]) == 1
    assert keyword_hits(f"यह {PRECOMPOSED_QA}लम है", [DECOMPOSED_QA]) == 1
    assert keyword_hits("यह कलम है", [PRECOMPOSED_QA]) == 0  # no nukta at all: no match


def test_parse_sidecar_normalises_keywords_and_skips_blank_lines(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text(f"latin_ratio=0.3\n{PRECOMPOSED_QA}\n\nbudget\n", encoding="utf-8")
    keywords, expected = parse_sidecar(p)
    assert expected == 0.3
    assert keywords == [nfc(PRECOMPOSED_QA), "budget"]
    (tmp_path / "y.txt").write_text("only\n", encoding="utf-8")
    assert parse_sidecar(tmp_path / "y.txt") == (["only"], None)


def test_latin_ratio_edge_cases():
    assert latin_ratio("") == 0.0
    assert latin_ratio("नमस्ते दुनिया") == 0.0
    assert latin_ratio("hello दुनिया") == 0.5
    assert latin_ratio("१२३ 123") == 0.0  # digits are not letters


def test_run_bench_skips_wavs_without_sidecar(tmp_path):
    write_wav(tmp_path / "x.wav")
    assert run_bench(Config(), tmp_path, T(), R()) == []
