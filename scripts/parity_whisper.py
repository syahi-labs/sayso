"""Parity of the two local backends: faster-whisper and whisper.cpp, on the same clips.

Both run through Sayso's own transcribers, so every guard (stock phrases, doubling, English
retry, foreign script, prompt echo, chunking) is in play on each side. The report gives word
error rate per backend and the clips on which the two disagree.

    python scripts/parity_whisper.py AUDIO_DIR REFERENCES.jsonl --language hi --out parity.json

REFERENCES.jsonl has one object per line:

    {"file": "clip01.wav", "text": "the reference transcript", "language": "hi"}

`file` may also be spelled `audio`, `path` or `id` (an id with no extension is looked for as .wav,
.flac, .mp3, .m4a, .ogg). `text` may also be `reference`, `ref` or `transcript`. `language`
(hi, en or auto) is optional and defaults to --language. Any audio format faster-whisper can
decode works.

Setup: run it from the locked environment (`uv sync --locked --extra whispercpp`, then
`uv run python scripts/parity_whisper.py ...`), not from a loose pip install. Two things differ
by platform. On Linux, pywhispercpp may have no wheel for your Python and then builds from source
(it needs cmake and a C++ compiler). And PyAV 16 or newer breaks `faster_whisper.audio.decode_audio`
(which this script uses to read the clips); the lock pins a working one, otherwise install `av<16`.

Needs both engines installed (`uv sync --extra whispercpp`). It works on Linux CPU: faster-whisper
runs on `--faster-device cpu`, and the pywhispercpp Linux wheel is a CPU build. On a CUDA box use
`--faster-device cuda --faster-compute float16`. The two sides then differ in which rules run:
chunking and the English retry are on for CUDA and for Metal, and off for a CPU. The report says
which were on for each, so a gap that comes from that is not mistaken for a model gap.

Words are compared after NFC, case-folded, with punctuation stripped from the word edges, using the
scoring code of scripts/asr_bench. Nothing here uses `\\w` or `\\b`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".m4a", ".ogg")
FILE_KEYS = ("file", "audio", "path", "id")
TEXT_KEYS = ("text", "reference", "ref", "transcript")
BACKENDS = ("whisper", "whispercpp")


@dataclass
class Row:
    name: str
    path: Path
    reference: str
    language: str


@dataclass
class Result:
    text: str = ""
    seconds: float = 0.0
    duration: float = 0.0
    avg_logprob: float | None = None
    flags: list[str] = field(default_factory=list)
    error: str = ""


def words(text: str) -> list[str]:
    from asr_bench.scoring import tokenize

    return [t.casefold() for t in tokenize(text)]


def wer_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """(word errors, reference words): substitutions, deletions and insertions."""
    from asr_bench.scoring import _alignment

    ref, hyp = words(reference), words(hypothesis)
    errors = sum(1 for op in _alignment(ref, hyp) if op.kind != "match")
    return errors, len(ref)


def load_rows(audio_dir: Path, refs: Path, default_language: str) -> list[Row]:
    rows: list[Row] = []
    for n, line in enumerate(refs.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        name = next((obj[k] for k in FILE_KEYS if obj.get(k)), None)
        text = next((obj[k] for k in TEXT_KEYS if k in obj), None)
        if name is None or text is None:
            raise ValueError(f"{refs.name} line {n}: needs a file ({'/'.join(FILE_KEYS)}) "
                             f"and a text ({'/'.join(TEXT_KEYS)})")
        path = audio_dir / name
        if not path.is_file():
            path = next((audio_dir / (name + s) for s in AUDIO_SUFFIXES
                         if (audio_dir / (name + s)).is_file()), path)
        if not path.is_file():
            raise FileNotFoundError(f"{refs.name} line {n}: no audio file for {name!r} in {audio_dir}")
        rows.append(Row(Path(name).stem, path, str(text), str(obj.get("language") or default_language)))
    return rows


def decode_audio(path: Path):
    from faster_whisper.audio import decode_audio as decode

    return decode(str(path), sampling_rate=16000)


def flags_of(transcriber, transcript) -> list[str]:
    flags = []
    if transcriber.last_reason:
        flags.append(transcriber.last_reason)
    for name in ("repeat_collapsed", "lang_retry"):
        if getattr(transcript, name):
            flags.append(name)
    if transcript.edge_phrases_dropped:
        flags.append(f"edge_dropped={transcript.edge_phrases_dropped}")
    if transcript.foreign_dropped:
        flags.append(f"foreign_dropped={transcript.foreign_dropped}")
    return flags


def run_backend(transcriber, rows: list[Row], audio: dict) -> dict[str, Result]:
    """Transcribe every row. One failing clip is recorded and does not stop the run."""
    out: dict[str, Result] = {}
    transcriber.warmup()
    for row in rows:
        samples = audio[row.name]
        t0 = time.perf_counter()
        try:
            tr = transcriber.transcribe(samples, 16000, row.language)
        except Exception as exc:  # noqa: BLE001 - recorded, not hidden
            out[row.name] = Result(error=f"{type(exc).__name__}: {exc}")
            continue
        out[row.name] = Result(tr.text, time.perf_counter() - t0, tr.duration_s, tr.avg_logprob,
                               flags_of(transcriber, tr))
        print(f"  {transcriber.name} {row.name}: {out[row.name].seconds:.2f}s", flush=True)
    return out


def rules_on(transcriber) -> dict:
    from sayso.stt.chunking import _CUDA_DEVICE

    return {"chunking_and_english_retry": bool(_CUDA_DEVICE.match(transcriber._rule_device()))}


def faster_factory(threads: int):
    """Sayso's own model factory, or one that sets the CPU thread count when asked to. That one
    loads as Sayso's does: a cached model from local files only, with no request, and no saved
    Hugging Face token on a download."""
    if threads <= 0:
        return None

    def factory(size: str, compute_type: str, device: str = "cpu"):
        from faster_whisper import WhisperModel

        from sayso.stt.whisper_local import whisper_cache_present

        return WhisperModel(size, device=device, compute_type=compute_type, cpu_threads=threads,
                            local_files_only=whisper_cache_present(size), use_auth_token=False)
    return factory


def build_transcribers(args, prompt: str) -> dict:
    from sayso.stt.whisper_local import WhisperLocalTranscriber
    from sayso.stt.whispercpp import WhisperCppTranscriber

    return {
        "whisper": lambda: WhisperLocalTranscriber(
            args.faster_model, args.faster_compute, prompt, args.beam, device=args.faster_device,
            model_factory=faster_factory(args.threads)),
        "whispercpp": lambda: WhisperCppTranscriber(
            args.cpp_model, prompt, args.beam, use_gpu=not args.cpp_cpu, n_threads=args.threads,
            models_directory=Path(args.models_dir).expanduser() if args.models_dir else None),
    }


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def compare(rows: list[Row], results: dict[str, dict[str, Result]]) -> dict:
    """Per-backend scores and the clips on which the two backends' texts differ."""
    a, b = BACKENDS
    summary: dict = {"clips": len(rows), "backends": {}, "disagreements": []}
    for name in BACKENDS:
        errors = total = failed = 0
        per_clip = []
        for row in rows:
            r = results[name][row.name]
            if r.error:
                failed += 1
                continue
            e, n = wer_counts(row.reference, r.text)
            errors, total = errors + e, total + n
            per_clip.append(e / n if n else 0.0)
        res = [r for r in results[name].values() if not r.error]
        secs, dur = sum(r.seconds for r in res), sum(r.duration for r in res)
        summary["backends"][name] = {
            "wer": errors / total if total else None,
            "mean_clip_wer": mean(per_clip),
            "word_errors": errors, "reference_words": total, "failed_clips": failed,
            "mean_avg_logprob": mean(r.avg_logprob for r in res),
            "seconds": secs, "rtf": secs / dur if dur else None,
            "guard_flags": sum(1 for r in res if r.flags),
        }
    for row in rows:
        ra, rb = results[a][row.name], results[b][row.name]
        if ra.error or rb.error:
            summary["disagreements"].append({"clip": row.name, "error": {a: ra.error, b: rb.error}})
            continue
        if words(ra.text) == words(rb.text):
            continue
        ea, n = wer_counts(row.reference, ra.text)
        eb, _ = wer_counts(row.reference, rb.text)
        summary["disagreements"].append({
            "clip": row.name, "reference_words": n,
            "wer": {a: ea / n if n else 0.0, b: eb / n if n else 0.0},
            "delta": (eb - ea) / n if n else 0.0,        # positive: whisper.cpp is worse
            "text": {a: ra.text, b: rb.text, "reference": row.reference},
            "flags": {a: ra.flags, b: rb.flags},
        })
    la = summary["backends"][a]["mean_avg_logprob"]
    lb = summary["backends"][b]["mean_avg_logprob"]
    # Not a quality number: the two avg_logprobs are different quantities (whisper.cpp averages
    # special and timestamp tokens too). It says how far apart the scales sit, for recalibration.
    summary["avg_logprob_delta"] = None if la is None or lb is None else lb - la
    summary["disagreements"].sort(key=lambda d: -abs(d.get("delta", 0.0)))
    summary["identical_clips"] = len(rows) - len(summary["disagreements"])
    return summary


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def render(summary: dict, rules: dict, limit: int = 20) -> str:
    a, b = BACKENDS
    lines = [f"Clips: {summary['clips']}. Identical text on both backends: "
             f"{summary['identical_clips']}.", "",
             "| Backend | WER | Mean clip WER | Mean avg_logprob | RTF | Clips with a guard flag "
             "| Failed |", "|---|---|---|---|---|---|---|"]
    for name in BACKENDS:
        s = summary["backends"][name]
        lp = "n/a" if s["mean_avg_logprob"] is None else f"{s['mean_avg_logprob']:.3f}"
        rtf = "n/a" if s["rtf"] is None else f"{s['rtf']:.2f}"
        lines.append(f"| {name} | {pct(s['wer'])} | {pct(s['mean_clip_wer'])} | {lp} | {rtf} "
                     f"| {s['guard_flags']} | {s['failed_clips']} |")
    delta = summary.get("avg_logprob_delta")
    lines += ["", "Mean avg_logprob, whisper.cpp minus faster-whisper: " +
              ("n/a" if delta is None else f"{delta:+.3f}") +
              " (different quantities, see whispercpp.py: do not apply a floor from one to the "
              "other; the remote-fallback floor is " + "faster-whisper's only).", "",
              "Chunking and English retry on: " +
              ", ".join(f"{k} {'yes' if v['chunking_and_english_retry'] else 'no'}"
                        for k, v in rules.items()) + ".", "",
              f"Disagreements ({len(summary['disagreements'])}, largest first; "
              f"delta is whisper.cpp WER minus faster-whisper WER, positive = whisper.cpp worse):"]
    for d in summary["disagreements"][:limit]:
        if "error" in d:
            lines.append(f"- {d['clip']}: error {d['error']}")
            continue
        lines.append(f"- {d['clip']}: {a} {pct(d['wer'][a])}, {b} {pct(d['wer'][b])} "
                     f"(delta {100 * d['delta']:+.1f} points)")
        lines.append(f"    reference: {d['text']['reference']}")
        lines.append(f"    {a}: {d['text'][a]}")
        lines.append(f"    {b}: {d['text'][b]}")
    if len(summary["disagreements"]) > limit:
        lines.append(f"... {len(summary['disagreements']) - limit} more in the JSON report")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from sayso.config import HINGLISH_PROMPT

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("audio_dir", type=Path)
    ap.add_argument("references", type=Path, help="jsonl with a file and a text per line")
    ap.add_argument("--language", default="hi", choices=("hi", "en", "auto"))
    ap.add_argument("--prompt", default=HINGLISH_PROMPT, help="initial prompt, the same on both")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--faster-model", default="large-v3-turbo")
    ap.add_argument("--faster-device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--faster-compute", default="int8")
    ap.add_argument("--cpp-model", default="large-v3-turbo-q5_0")
    ap.add_argument("--cpp-cpu", action="store_true", help="keep whisper.cpp off the GPU")
    ap.add_argument("--models-dir", default="", help="where the ggml models live")
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU threads for both backends (0: each library's own default)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips")
    ap.add_argument("--out", type=Path, help="write the full JSON report here")
    args = ap.parse_args(argv)

    rows = load_rows(args.audio_dir, args.references, args.language)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        print("no clips", file=sys.stderr)
        return 1
    audio = {row.name: decode_audio(row.path) for row in rows}
    makers = build_transcribers(args, args.prompt)
    results: dict[str, dict[str, Result]] = {}
    rules: dict[str, dict] = {}
    for name in BACKENDS:
        print(f"{name}:", flush=True)
        transcriber = makers[name]()
        results[name] = run_backend(transcriber, rows, audio)
        rules[name] = rules_on(transcriber)
        del transcriber                      # free one model before loading the next
    summary = compare(rows, results)
    summary["rules"] = rules
    report = render(summary, rules)
    print(report)
    if args.out:
        args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
