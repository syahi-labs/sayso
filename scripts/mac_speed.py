"""Speech speed on a Mac: load time, seconds per clip, real-time factor.

Runs on the GitHub macOS runner (see .github/workflows/speed.yml), not on a developer Mac.
Clips are synthesised with the macOS `say` command, so no recording of a real person is
involved. The decode goes through Sayso's own WhisperLocalTranscriber (int8, CPU, beam 5),
with the temperature fixed at 0 so a retry ladder cannot inflate a timing.

    python scripts/mac_speed.py --models medium large-v3-turbo --out summary.md
"""
from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

CLIP_SECONDS = (5, 15, 30)
NOTES: list[str] = []

EN_TEXT = ("Please send the meeting notes to the team before lunch today. "
           "We still need to check the numbers for the quarterly report, and then "
           "book a room for the review on Thursday afternoon. ") * 12
HI_TEXT = ("कृपया आज दोपहर से पहले मीटिंग के नोट्स पूरी टीम को भेज दीजिए। "
           "हमें तिमाही रिपोर्ट के आंकड़े एक बार फिर जांचने हैं, और उसके बाद "
           "गुरुवार दोपहर की समीक्षा के लिए एक कमरा बुक करना है। ") * 12


def _voices() -> set[str]:
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    return {line.split()[0] for line in out.splitlines() if line.strip()}


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def synth(voice: str, text: str, workdir: Path, tag: str) -> np.ndarray:
    aiff, wav = workdir / f"{tag}.aiff", workdir / f"{tag}.wav"
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)],
                   check=True)
    return _read_wav(wav)


def make_clips(workdir: Path) -> list[tuple[str, str, np.ndarray]]:
    """(label, language, 16 kHz float32 audio) for each voice and length."""
    voices = _voices()
    plan = [("en", "en", EN_TEXT, "Samantha" if "Samantha" in voices else None)]
    if "Lekha" in voices:
        plan.append(("hi", "hi", HI_TEXT, "Lekha"))
    else:
        NOTES.append("The Hindi voice Lekha is not listed by `say -v '?'` on this runner, so Hindi rows are skipped.")
        print(NOTES[-1], flush=True)
    clips = []
    for label, lang, text, voice in plan:
        audio = synth(voice or "Alex", text, workdir, label)
        for secs in CLIP_SECONDS:
            if len(audio) < secs * 16000:
                print(f"{label}: synthesised {len(audio) / 16000:.1f} s, cannot cut {secs} s", flush=True)
                continue
            clips.append((f"{label} {secs}s", lang, audio[: secs * 16000]))
    return clips


def temperature_zero(factory):
    """Wrap a model factory so every decode runs at temperature 0 (no fallback ladder)."""
    class Fixed:
        def __init__(self, model):
            self._m = model

        def transcribe(self, *a, **kw):
            kw["temperature"] = 0.0
            return self._m.transcribe(*a, **kw)

        def __getattr__(self, name):
            return getattr(self._m, name)

    return lambda *a, **kw: Fixed(factory(*a, **kw))


def bench_model(model: str, clips, runs: int) -> dict:
    from sayso.stt.whisper_local import WhisperLocalTranscriber, _default_model_factory

    stt = WhisperLocalTranscriber(model, "int8", "", 5,
                                  model_factory=temperature_zero(_default_model_factory), device="cpu")
    t0 = time.perf_counter()
    stt._get_model()
    load_s = time.perf_counter() - t0
    # One throwaway decode so first-call setup is not billed to the first clip.
    stt.transcribe(clips[0][2], 16000, clips[0][1])
    rows = []
    for label, lang, audio in clips:
        times, text = [], ""
        for _ in range(runs):
            t = time.perf_counter()
            result = stt.transcribe(audio, 16000, lang)
            times.append(time.perf_counter() - t)
            text = result.text
        secs = sum(times) / len(times)
        dur = len(audio) / 16000
        rows.append({"clip": label, "dur": dur, "secs": secs, "rtf": secs / dur, "words": len(text.split()), "chars": len(text)})
        print(f"{model} {label}: {secs:.2f}s rtf {secs / dur:.2f} words {len(text.split())}", flush=True)
    return {"model": model, "load_s": load_s, "rows": rows}


def cpu_name() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return platform.processor()


def render(results: list[dict]) -> str:
    lines = [f"Machine: {cpu_name()}, {platform.platform()}. int8, CPU, beam 5, temperature 0, VAD on.",
             "Real-time factor (RTF) is decode seconds divided by clip seconds; under 1.0 is faster than real time.",
             "", "| Model | Load (s) | Clip | Seconds | RTF | Words out | Chars out |", "|---|---|---|---|---|---|---|"]
    for r in results:
        for i, row in enumerate(r["rows"]):
            load = f"{r['load_s']:.1f}" if i == 0 else ""
            name = r["model"] if i == 0 else ""
            lines.append(f"| {name} | {load} | {row['clip']} | {row['secs']:.2f} | {row['rtf']:.2f} | {row['words']} | {row['chars']} |")
    lines += [""] + [f"Note: {n}" for n in NOTES]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["medium", "large-v3-turbo"])
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", help="write the markdown table here")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        clips = make_clips(Path(tmp))
    if not clips:
        print("no clips could be made", file=sys.stderr)
        return 1
    results = []
    for model in args.models:
        try:
            results.append(bench_model(model, clips, args.runs))
        except Exception as exc:  # one model failing must not hide the others
            print(f"{model} failed: {exc!r}", file=sys.stderr, flush=True)
    table = render(results)
    print(table)
    if args.out:
        Path(args.out).write_text(table, encoding="utf-8")
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
