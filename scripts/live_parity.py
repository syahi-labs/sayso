"""Transcribe while talking: same text as today, and how much sooner, on a real model.

`stt.transcribe_while_talking` stays off until this passes on a Mac with the real speech model
(see docs/maintainers.md). Never run it in the test suite: it loads the model.

    uv sync --extra whispercpp
    uv run python scripts/live_parity.py --make-clips clips/           # long clips from `say`
    uv run python scripts/live_parity.py clips/ --out live-parity.json

For every clip, and every repeat:

- Today's path: the whole clip is transcribed after key-up (`transcribe`), timed.
- The same again, to see whether the model itself gives the same text twice (if it does not,
  no reuse could be exact either; the report says so).
- The new path: the clip is played into the background decoder in real time, block by block, as
  a recording would arrive (`--speed 2` plays it twice as fast). At the end of the clip comes
  key-up: the background stops and `finish` transcribes the clip with the pieces that match.
  Timed from key-up. Meanwhile a ticker thread wakes every 5 ms, as the audio callback would, and
  the worst lateness it saw is reported: the stall the audio thread would have suffered.

Times are speech-to-text only. Clean-up and the paste are the same code on both paths.

Pass, all of: the text and language of the new path equal today's on every clip and repeat, and
the worst ticker lateness is at most `--max-stall-ms` (default 50). The exit status is 0 on a
pass, 1 on a fail. A pass is what turning the setting on by default needs, with the speed numbers
in the PR that does it.

Clips: 16-bit PCM WAV, any rate (resampled to 16 kHz). `--make-clips DIR` writes made-up long
dictations with the macOS `say` command (a Hindi voice when one is installed, else the default
voice), with pauses of different lengths between sentences, so no recording of a real person is
involved. A public set (for example FLEURS Hindi clips joined to 30 to 60 s) works as well.

The speech settings are Sayso's defaults plus `--set key=value` (for example
`--set stt.whispercpp_model=large-v3-turbo`). The real config file and vocabulary are not read.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

SR = 16000
BLOCK_S = 0.01            # what the device hands over at a time
TICK_S = 0.005            # the stand-in for the audio callback
DEFAULT_MAX_STALL_MS = 50.0

# Made-up sentences: no real person, place or company.
HI_SENTENCES = (
    "कृपया आज दोपहर से पहले मीटिंग के नोट्स पूरी टीम को भेज दीजिए।",
    "हमें तिमाही रिपोर्ट के आंकड़े एक बार फिर जांचने हैं।",
    "उसके बाद गुरुवार दोपहर की समीक्षा के लिए एक कमरा बुक करना है।",
    "मीरा ने कहा कि नया डिज़ाइन अगले हफ़्ते तक तैयार हो जाएगा।",
    "क्लाइंट को बजट का नया अनुमान भी चाहिए, तो उसे भी जोड़ दीजिए।",
    "अगर कोई सवाल हो तो शाम पांच बजे तक बता दीजिए।",
    "कल सुबह दस बजे सबके साथ एक छोटी सी कॉल रखते हैं।",
    "धन्यवाद, और बाकी बातें हम कल की मीटिंग में करेंगे।",
)
EN_SENTENCES = (
    "Please send the meeting notes to the whole team before lunch today.",
    "We still need to check the numbers for the quarterly report once more.",
    "Then book a room for the review on Thursday afternoon.",
    "Meera said the new design will be ready by the end of next week.",
    "Kavya Labs also wants the revised budget estimate, so add that too.",
    "If anyone has questions, tell me before five in the evening.",
    "Let us keep a short call with everyone at ten tomorrow morning.",
    "Thanks, and we will cover the rest in tomorrow's meeting.",
)
# Pauses between sentences, in milliseconds: a breath, a short stop, a long think.
PAUSES_MS = (400, 900, 1300, 2000, 700, 1600, 500)


@dataclass
class Run:
    clip: str
    repeat: int
    seconds: float
    today_s: float = 0.0
    live_s: float = 0.0
    identical: bool = False
    baseline_stable: bool = True
    reused: int = 0
    decoded: int = 0
    background: int = 0
    fallback: str = ""
    wait_ms: int = 0
    max_stall_ms: float = 0.0
    error: str = ""
    # Never text in the report: only whether it matched, and the lengths for a quick look.
    today_chars: int = 0
    live_chars: int = 0


@dataclass
class Report:
    runs: list[Run] = field(default_factory=list)
    max_stall_ms: float = DEFAULT_MAX_STALL_MS
    passed: bool = False
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        ok = [r for r in self.runs if not r.error]
        speedups = [r.today_s / r.live_s for r in ok if r.live_s > 0]
        return {
            "runs": len(self.runs),
            "errors": sum(1 for r in self.runs if r.error),
            "identical": sum(1 for r in ok if r.identical),
            "baseline_unstable": sum(1 for r in ok if not r.baseline_stable),
            "median_today_s": round(statistics.median([r.today_s for r in ok]), 2) if ok else None,
            "median_live_s": round(statistics.median([r.live_s for r in ok]), 2) if ok else None,
            "median_speedup": round(statistics.median(speedups), 2) if speedups else None,
            "worst_stall_ms": round(max((r.max_stall_ms for r in ok), default=0.0), 1),
            "reused": sum(r.reused for r in ok),
            "fallbacks": {f: sum(1 for r in ok if r.fallback == f)
                          for f in sorted({r.fallback for r in ok if r.fallback})},
            "passed": self.passed,
        }


# ---- clips ------------------------------------------------------------------------------------

def _voices() -> set[str]:
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    return {line.split()[0] for line in out.splitlines() if line.strip()}


def _say_script(sentences: tuple[str, ...], repeats: int) -> str:
    parts = []
    for i in range(repeats * len(sentences)):
        parts.append(sentences[i % len(sentences)])
        parts.append(f"[[slnc {PAUSES_MS[i % len(PAUSES_MS)]}]]")
    return " ".join(parts)


def make_clips(out_dir: Path, run: Callable = subprocess.run) -> list[Path]:
    """Write long made-up dictations with `say`: Hindi (when a Hindi voice is installed), English,
    and the two alternating. Returns the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    voices = _voices()
    hindi = next((v for v in ("Lekha", "Kiyara") if v in voices), None)
    english = next((v for v in ("Samantha", "Daniel", "Alex") if v in voices), None)
    plan = []
    if hindi:
        plan += [("hi-once", hindi, _say_script(HI_SENTENCES, 1)),
                 ("hi-twice", hindi, _say_script(HI_SENTENCES, 2))]
    else:
        print("no Hindi voice installed (System Settings > Accessibility > Spoken Content): "
              "writing English clips only", file=sys.stderr)
    plan += [("en-once", english, _say_script(EN_SENTENCES, 1))]
    if hindi:
        mixed = []
        for i, (h, e) in enumerate(zip(HI_SENTENCES, EN_SENTENCES)):
            mixed += [h if i % 2 else e, f"[[slnc {PAUSES_MS[i % len(PAUSES_MS)]}]]"]
        # One voice reads both: the point is the language switching, not the accent.
        plan += [("mixed", hindi, " ".join(mixed))]
    written = []
    for name, voice, text in plan:
        target = out_dir / f"{name}.wav"
        cmd = ["say", "-o", str(target), "--data-format=LEI16@16000"]
        if voice:
            cmd += ["-v", voice]
        run(cmd + [text], check=True)
        written.append(target)
    return written


def load_clip(path: Path) -> np.ndarray:
    from sayso.cli import read_wav

    audio, _ = read_wav(path)
    return np.asarray(audio, dtype=np.float32)


# ---- one clip, both paths ---------------------------------------------------------------------

class Playback:
    """A recording that grows in real time: what `Recorder.blocks_since` hands the decoder."""

    def __init__(self, audio: np.ndarray, speed: float, sleep: Callable[[float], None]) -> None:
        self.audio, self.speed, self.sleep = audio, speed, sleep
        self.blocks: list[np.ndarray] = []
        self.lock = threading.Lock()

    def blocks_since(self, index: int):
        with self.lock:
            return 1, self.blocks[index:]

    def play(self) -> None:
        step = int(BLOCK_S * SR)
        start = time.perf_counter()
        for n, i in enumerate(range(0, len(self.audio), step)):
            with self.lock:
                self.blocks.append(self.audio[i:i + step])
            due = start + (n + 1) * BLOCK_S / self.speed
            left = due - time.perf_counter()
            if left > 0:
                self.sleep(left)


class Ticker:
    """Wakes every TICK_S and keeps the worst lateness: how long a thread that needs the GIL (as
    the audio callback does) could have been kept waiting."""

    def __init__(self) -> None:
        self.worst = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="live-parity-ticker", daemon=True)

    def _run(self) -> None:
        due = time.perf_counter() + TICK_S
        while not self._stop.is_set():
            left = due - time.perf_counter()
            if left > 0:
                time.sleep(left)
            now = time.perf_counter()
            self.worst = max(self.worst, now - due)
            due = max(due + TICK_S, now)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def run_clip(name: str, audio: np.ndarray, transcriber, language: str, repeat: int, *,
             speed: float = 1.0, sleep: Callable[[float], None] = time.sleep,
             decoder_factory: Callable | None = None) -> Run:
    from sayso.live import LiveDecoder

    run = Run(clip=name, repeat=repeat, seconds=round(len(audio) / SR, 2))
    try:
        t0 = time.perf_counter()
        today = transcriber.transcribe(audio, SR, language)
        run.today_s = time.perf_counter() - t0
        again = transcriber.transcribe(audio, SR, language)
        run.baseline_stable = (again.text, again.language) == (today.text, today.language)

        decoder = (decoder_factory or LiveDecoder)(transcriber)
        playback = Playback(audio, speed, sleep)
        take = decoder.begin(playback.blocks_since, language)
        if take is None:
            raise RuntimeError("the background decoder would not start: the model is not on the "
                               "GPU, the language is en, or the backend cannot decode pieces")
        with Ticker() as ticker:
            playback.play()
            run.max_stall_ms = round(ticker.worst * 1000, 1)
        t0 = time.perf_counter()
        got, stats = take.finish(audio, SR, transcriber)
        run.live_s = time.perf_counter() - t0
        decoder.close()
        run.identical = (got.text, got.language) == (today.text, today.language)
        run.reused, run.decoded, run.background = stats.reused, stats.decoded, stats.background
        run.fallback, run.wait_ms = stats.fallback, stats.wait_ms
        run.today_chars, run.live_chars = len(today.text), len(got.text)
    except Exception as e:
        run.error = f"{type(e).__name__}: {e}"
    run.today_s, run.live_s = round(run.today_s, 3), round(run.live_s, 3)
    return run


def evaluate(report: Report) -> Report:
    ok = [r for r in report.runs if not r.error]
    report.passed = bool(ok) and len(ok) == len(report.runs) and all(
        r.identical and r.max_stall_ms <= report.max_stall_ms for r in ok)
    if any(not r.baseline_stable for r in ok):
        report.notes.append("the model gave a different text for the same clip twice in a row; "
                            "no reuse can be exact on those clips until that is understood")
    if any(r.max_stall_ms > report.max_stall_ms for r in ok):
        report.notes.append("a thread that needs the GIL was held up longer than allowed: "
                            "something the background thread calls keeps the GIL, and would "
                            "stall the audio callback while recording")
    return report


def format_table(report: Report) -> str:
    lines = ["| clip | s | today s | live s | identical | reused | decoded | bg | fallback | "
             "wait ms | stall ms |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in report.runs:
        if r.error:
            lines.append(f"| {r.clip} #{r.repeat} | {r.seconds} | error: {r.error} |"
                         + " |" * 8)
            continue
        lines.append(f"| {r.clip} #{r.repeat} | {r.seconds} | {r.today_s} | {r.live_s} | "
                     f"{'yes' if r.identical else 'NO'} | {r.reused} | {r.decoded} | "
                     f"{r.background} | {r.fallback or '-'} | {r.wait_ms} | {r.max_stall_ms} |")
    s = report.summary()
    lines.append("")
    lines.append(f"identical {s['identical']}/{s['runs'] - s['errors']}, median today "
                 f"{s['median_today_s']} s, median live {s['median_live_s']} s, speed-up "
                 f"{s['median_speedup']}x, worst stall {s['worst_stall_ms']} ms "
                 f"(limit {report.max_stall_ms}), errors {s['errors']}: "
                 f"{'PASS' if report.passed else 'FAIL'}")
    lines.extend(f"note: {n}" for n in report.notes)
    return "\n".join(lines)


def build_transcriber(overrides: list[str]):
    from sayso.config import load_config
    from sayso.factories import (
        make_local_transcriber,
        make_whispercpp_transcriber,
        resolve_backend,
    )

    pairs = {}
    for item in overrides:
        key, _, value = item.partition("=")
        pairs[key] = {"true": True, "false": False}.get(value.lower(), value)
    with tempfile.TemporaryDirectory() as empty:
        cfg = load_config(Path(empty) / "none.toml", pairs)   # defaults, never the real file
    backend, why = resolve_backend(cfg)
    if why:
        print(f"backend: {backend} ({why})", file=sys.stderr)
    prompt = cfg.stt.initial_prompt          # not the real vocabulary file
    if backend == "whispercpp":
        return cfg, make_whispercpp_transcriber(cfg, prompt)
    if backend == "whisper":
        return cfg, make_local_transcriber(cfg, prompt)
    raise SystemExit(f"stt.backend {backend!r} cannot run this benchmark (local backends only)")


def main(argv: list[str] | None = None, transcriber=None,
         decoder_factory: Callable | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("clips", nargs="?", type=Path, help="folder of WAV clips")
    ap.add_argument("--make-clips", type=Path, metavar="DIR",
                    help="write made-up long clips with `say` into DIR and stop")
    ap.add_argument("--language", default=None, help="hi (default: the stt.language setting) or auto")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback speed of the simulated recording (1.0 = real time)")
    ap.add_argument("--max-stall-ms", type=float, default=DEFAULT_MAX_STALL_MS)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="a speech setting, for example stt.whispercpp_model=large-v3-turbo")
    ap.add_argument("--out", type=Path, help="write the full report as JSON here")
    args = ap.parse_args(argv)

    if args.make_clips:
        for path in make_clips(args.make_clips):
            print(path)
        return 0
    if args.clips is None:
        ap.error("give a folder of clips, or --make-clips DIR")
    clips = sorted(p for p in args.clips.iterdir() if p.suffix.lower() == ".wav")
    if not clips:
        ap.error(f"no .wav files in {args.clips}")

    language = args.language
    if transcriber is None:
        cfg, transcriber = build_transcriber(args.set)
        language = language or cfg.stt.language
        print(f"loading the model and warming up: {transcriber.warmup():.1f} s", file=sys.stderr)
    language = language or "hi"

    report = Report(max_stall_ms=args.max_stall_ms)
    for path in clips:
        audio = load_clip(path)
        for repeat in range(1, args.repeats + 1):
            run = run_clip(path.stem, audio, transcriber, language, repeat, speed=args.speed,
                           decoder_factory=decoder_factory)
            report.runs.append(run)
            print(f"{run.clip} #{repeat}: today {run.today_s} s, live {run.live_s} s, "
                  f"{'identical' if run.identical else 'DIFFERENT'}"
                  f"{', ' + run.error if run.error else ''}", file=sys.stderr)
    evaluate(report)
    print(format_table(report))
    if args.out:
        args.out.write_text(json.dumps({"summary": report.summary(), "notes": report.notes,
                                        "runs": [asdict(r) for r in report.runs]}, indent=2),
                            encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
