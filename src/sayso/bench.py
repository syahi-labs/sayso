"""Per-stage latency, keyword recall, and script mix over tests/fixtures. Numbers go in the history, not in prose."""
from __future__ import annotations

import time
import unicodedata
from pathlib import Path

from .config import Config
from .textnorm import normalize
from .textstats import latin_ratio

__all__ = ["nfc", "latin_ratio", "parse_sidecar", "keyword_hits", "run_bench", "format_table"]


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def parse_sidecar(path: Path) -> tuple[list[str], float | None]:
    """Optional first line `latin_ratio=0.3`, then one expected keyword per line (NFC-normalised)."""
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    expected: float | None = None
    if lines and lines[0].startswith("latin_ratio="):
        expected = float(lines[0].split("=", 1)[1])
        lines = lines[1:]
    return [nfc(ln) for ln in lines if ln], expected


def keyword_hits(transcript: str, keywords: list[str]) -> int:
    """Case-insensitive after NFC: whisper capitalises sentence starts, so a sidecar keyword
    "budget" must still match a transcript that says "Budget"."""
    heard = nfc(transcript).casefold()
    return sum(1 for k in keywords if nfc(k).casefold() in heard)


def run_bench(cfg: Config, fixture_dir: Path, transcriber, refiner) -> list[dict]:
    from .cli import read_wav

    rows: list[dict] = []
    for wav in sorted(Path(fixture_dir).glob("*.wav")):
        txt = wav.with_suffix(".txt")
        if not txt.exists():
            continue
        keywords, expected_ratio = parse_sidecar(txt)
        audio, sr = read_wav(wav)
        lang = "en" if wav.stem.startswith("english") else cfg.stt.language
        t = time.perf_counter()
        tr = transcriber.transcribe(audio, sr, lang)
        stt_ms = int((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        rf = refiner.refine(tr.text, cfg.refine.mode)
        refine_ms = int((time.perf_counter() - t) * 1000)
        rows.append({
            "name": wav.stem, "audio_s": round(len(audio) / sr, 2),
            "stt_ms": stt_ms, "refine_ms": refine_ms,
            "raw": tr.text, "refined": normalize(rf.text), "used_fallback": rf.used_fallback,
            "keyword_hits": keyword_hits(tr.text, keywords), "keyword_total": len(keywords),
            "latin_ratio": round(latin_ratio(tr.text), 3), "latin_ratio_expected": expected_ratio,
        })
    return rows


def format_table(rows: list[dict]) -> str:
    head = f"{'fixture':<16}{'audio_s':>8}{'stt_ms':>8}{'ref_ms':>8}{'kw':>7}{'latin':>12}"
    lines = [head, "-" * len(head)]
    for r in rows:
        expected = r["latin_ratio_expected"]
        latin = f"{r['latin_ratio']:.2f}" + (f"/{expected:.2f}" if expected is not None else "")
        lines.append(f"{r['name']:<16}{r['audio_s']:>8}{r['stt_ms']:>8}{r['refine_ms']:>8}"
                     f"{r['keyword_hits']:>3}/{r['keyword_total']:<3}{latin:>12}")
    return "\n".join(lines)
