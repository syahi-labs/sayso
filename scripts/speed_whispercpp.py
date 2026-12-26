"""Speech speed of the whisper.cpp backend: load time, seconds per clip, real-time factor, and
whether Metal initialised.

Runs on the GitHub macOS runner (see .github/workflows/speed-whispercpp.yml). Clips are the same
synthetic ones scripts/mac_speed.py makes for the faster-whisper job (it is imported, not copied):
the macOS `say` command, so no recording of a real person is involved, at 5, 15 and 30 seconds,
English and Hindi. The decode goes through Sayso's own WhisperCppTranscriber, with the temperature
fallback ladder off so a retry cannot inflate a timing.

    uv sync --extra whispercpp --extra smart
    python scripts/speed_whispercpp.py --models large-v3-turbo-q5_0 --out summary.md

GitHub's macOS runners are virtual machines and may not expose Metal. The report says which it was.
"""
from __future__ import annotations

import argparse
import platform
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# The same clips as the faster-whisper job: one source, so the two jobs cannot drift apart.
from mac_speed import CLIP_SECONDS, EN_TEXT, HI_TEXT, cpu_name, make_clips  # noqa: E402,F401

def metal_state(gpu) -> str:
    return {True: "initialised", False: "NOT initialised (CPU)", None: "unknown"}[gpu]


def bench_model(model: str, clips, runs: int, beam: int, models_dir: str, use_gpu: bool) -> dict:
    from sayso.stt.models import models_dir as resolve_dir, ensure_model, get_model
    from sayso.stt.whispercpp import WhisperCppTranscriber, say_progress

    folder = resolve_dir(models_dir)
    t0 = time.perf_counter()
    ensure_model(model, folder, say_progress(sys.stdout))
    fetch_s = time.perf_counter() - t0
    stt = WhisperCppTranscriber(model, "", beam, models_directory=folder, use_gpu=use_gpu,
                                fallback_ladder=False)
    t0 = time.perf_counter()
    engine = stt._get_model()
    load_s = time.perf_counter() - t0
    # The first decode builds the Metal kernels; it is timed on its own and not billed to a clip.
    warm_s = stt.warmup()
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
        rows.append({"clip": label, "dur": dur, "secs": secs, "rtf": secs / dur,
                     "words": len(text.split())})
        print(f"{model} {label}: {secs:.2f}s rtf {secs / dur:.2f} words {len(text.split())}", flush=True)
    return {"model": model, "size_mb": get_model(model).size // 1_000_000, "fetch_s": fetch_s,
            "load_s": load_s, "warm_s": warm_s, "gpu": stt.gpu, "rows": rows,
            "log": list(getattr(engine, "log_lines", []))}


def system_info() -> str:
    try:
        from pywhispercpp.model import Model
        return str(Model.system_info()).strip()
    except Exception as exc:  # noqa: BLE001 - a report line, not a failure
        return f"unavailable ({type(exc).__name__})"


def render(results: list[dict], beam: int) -> str:
    lines = [f"Machine: {cpu_name()}, {platform.platform()}. whisper.cpp through pywhispercpp, "
             f"beam {beam}, temperature 0, no fallback ladder, VAD on.",
             f"whisper.cpp system info: {system_info()}",
             "Real-time factor (RTF) is decode seconds divided by clip seconds; under 1.0 is faster "
             "than real time.", ""]
    for r in results:
        lines.append(f"Metal for {r['model']}: **{metal_state(r['gpu'])}**. Model {r['size_mb']} MB, "
                     f"download and SHA256 check {r['fetch_s']:.1f} s, load {r['load_s']:.1f} s, "
                     f"first decode (kernel build) {r['warm_s']:.1f} s.")
        for ln in r["log"]:
            lines.append(f"    {ln}")
        lines.append("")
    lines += ["| Model | Metal | Clip | Seconds | RTF | Words out |", "|---|---|---|---|---|---|"]
    for r in results:
        for i, row in enumerate(r["rows"]):
            name = r["model"] if i == 0 else ""
            metal = {True: "yes", False: "no", None: "?"}[r["gpu"]] if i == 0 else ""
            lines.append(f"| {name} | {metal} | {row['clip']} | {row['secs']:.2f} | {row['rtf']:.2f} "
                         f"| {row['words']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["large-v3-turbo-q5_0"])
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--beam", type=int, default=5, help="beam size (the faster-whisper job uses 5)")
    ap.add_argument("--models-dir", default="", help="where the ggml models live")
    ap.add_argument("--no-gpu", action="store_true", help="keep whisper.cpp on the CPU")
    ap.add_argument("--out", help="write the markdown report here")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        clips = make_clips(Path(tmp))
    if not clips:
        print("no clips could be made", file=sys.stderr)
        return 1
    results = []
    for model in args.models:
        try:
            results.append(bench_model(model, clips, args.runs, args.beam, args.models_dir,
                                       not args.no_gpu))
        except Exception as exc:  # one model failing must not hide the others
            print(f"{model} failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    report = render(results, args.beam)
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
