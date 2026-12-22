"""Transcribe while talking on a real model: does it run today's decode, and how much sooner?

`stt.transcribe_while_talking` stays off until this passes on a real speech model, with both
decodings below, on each backend the setting can run on (see docs/maintainers.md). Never run it
in the test suite: it loads the model.

    uv sync --extra whispercpp
    uv run python scripts/live_parity.py --make-clips /tmp/live-clips        # made up, with `say`
    uv run python scripts/live_parity.py --join-clips UTTERANCES /tmp/live-real
    uv run python scripts/live_parity.py /tmp/live-clips --real /tmp/live-real \\
        --decoding deterministic --out /tmp/live-exact.json
    uv run python scripts/live_parity.py /tmp/live-clips --real /tmp/live-real \\
        --out /tmp/live-default.json

What the setting promises is the same decode, of the same audio with the same settings, that
key-up would run: not the same text. Sayso's default decoding is not repeatable. whisper.cpp's
beam search draws its candidates at random, and one decoder's random state runs on from decode to
decode, background decodes included; on both backends a decode that fails its checks is done
again by sampling (the temperature fallback). So two runs of today's path on one clip can already
differ. Hence two checks, one run of this script each (`--decoding`):

- `deterministic`: greedy decoding (beam size 1) at temperature 0 with the fallback ladder off, so
  the same audio always decodes to the same text. Reuse must then be exact: the mechanism check.
- `default`: the decoding Sayso ships (`stt.beam_size`, 5, and the fallback ladder). The
  transcripts with the setting on must look like more draws of today's decode: no farther from
  today's than the transcripts of each side are from each other, beyond what chance explains.

For every clip, every language in `--languages` (`hi` and `auto` by default) and every repeat:

- Today's path: the whole clip is transcribed after key-up (`transcribe`), `--today-runs` times
  (3 by default), timed (`today s` is the median).
- A baseline playback: the clip is played in real time with no background decoder while a ticker
  thread wakes every 5 ms, as the audio callback would. How late it woke is the machine's own
  noise.
- The new path, `--on-runs` times (3 by default), each a row of the table: the clip is played
  into the background decoder in real time, block by block, as a recording arrives (`--speed 2`
  plays it twice as fast), with the same ticker. Key-up comes at the end of the clip: `finish`
  transcribes the clip with the pieces that match, timed from key-up (`live s`).
- Every transcript is compared with every other, as the edit distance in characters over the
  longer text: today's runs with each other (`spread %`), the runs with the setting on with each
  other (`on spread %`), and each run with the setting on with today's (`on vs today %`: mean and
  nearest). `same as` says which of today's runs a transcript with the setting on equals, field
  for field. `gap` is how much farther apart the two sides are than the transcripts within each
  side: the mean difference between a transcript of one side and one of the other, less the mean
  difference between two of the same side. If the setting changes nothing, the gap is 0 on
  average.
- Every piece the new path took from the background is decoded again on its own and compared with
  the piece used (`re-decode`).
- With `--decoding deterministic` only, a decode right after one stopped part way: the clip's
  first final chunk is decoded, then decoded again with whisper.cpp told to stop part way (its
  abort callback, as the background's decode is stopped at Esc or at a key-up that cannot use
  it), then once more, which must give the first piece (`after abort`). Under sampled decoding a
  third decode can differ from the first with no abort at all, so the check would show nothing.
- What a correct build could have reused, worked out without the code under test (`reusable`):
  the final chunks that whole-pass voice detection finds settled in the clip without its last
  `--reuse-margin-s` seconds of playback (5 by default: a look for finished pieces and a
  decode), once the background has started, and that key-up decodes in the language the
  background decodes in (Hindi). A chunk that settles only near key-up cannot be decoded early,
  for example the first of two when the pause between them is under 1.5 s and the speech runs
  to the end.

Times are speech-to-text only. Clean-up and the paste are the same code on both paths.

Pass, with either decoding:

- no errors, and no background decode that raised (`failed`: in the app the background stops
  there and key-up decodes the rest itself);
- on every run with the setting on, the ticker's worst lateness is at most the larger of
  `--max-stall-ms` (100 by default) and twice the baseline playback's, and it was late by more
  than `--max-stall-ms` on at most one more tick than in the baseline;
- of the chunks that could have been reused (`reusable`, counted once for each run with the
  setting on), at least `--min-chunk-share` (0.5) were, with reuse on real speech (`--real`) and
  with `stt.language = auto`. A piece is rightly left unused when key-up detects another language
  in it or a guard flags it; the runs that used fewer than they could are listed with the
  reasons.

With `--decoding deterministic`, also:

- every transcript with the setting on equals today's field for field, and today's runs gave the
  same transcript every time (`stable`);
- every piece used, decoded again, is the same piece;
- the decode right after a stopped one gave the same piece as before it;
- nothing was sampled (`sampled`, where the backend says) and Sayso's repeat retry never ran.

With `--decoding default`, also:

- the set fails when its mean gap is over `--spread-margin` points (1 by default) and a gap that
  large is rare by chance: it comes up in under 5% of 9,999 shuffles, each of which deals every
  run's transcripts out to the two sides at random, as they could fall if the setting changed
  nothing. Both thresholds are fixed before any run, and the shuffles use a fixed seed, so a
  report always gives the same answer. With no change, a set fails at most one time in 20.
  `same as`, `stable` and `re-decode` are shown, not judged.

The exit status is 0 on a pass, 1 on a fail. A pass of both decodings, on each backend, is what
turning the setting on by default needs, with the tables in the PR that does it.

Measured on the side, not part of the pass: the CPU time of the background's looks for finished
pieces (`plan ms`); the decodes that fell back to sampling (`sampled`: faster-whisper says so per
segment; whisper.cpp does not, and at a beam size above 1 its beam search draws at random in
every decode anyway); and how often Sayso's own repeat retry ran (`retries`, a second decode at a
higher temperature, whisper.cpp backend only). A backend that cannot stop a decode part way
(faster-whisper) runs the stopped decode to the end; the table says so (`not cut`), and the check
after an abort then shows nothing about it. `wait ms` is key-up waiting for a background decode
whose piece it can use; on faster-whisper, key-up's decodes also queue behind a background
decode it did not wait for, as the model runs one call at a time: `live s` includes that wait,
`wait ms` does not.

Clips: 16-bit PCM WAV, any rate (resampled to 16 kHz). `--make-clips DIR` writes made-up long
dictations with the macOS `say` command (a Hindi voice when one is installed), with pauses of
different lengths between sentences; on another system, make them on a Mac and copy them over.
Real speech goes in its own folder, given with `--real`: a public set with a licence that allows
commercial use (for example FLEURS Hindi, CC BY 4.0) or your own recordings, joined to 30 to 60 s
with `--join-clips SRC DST`. Keep real recordings out of the repository; they are never shipped.

The speech settings are Sayso's defaults plus `--set key=value`, parsed as `sayso --set` parses
them (for example `--set stt.backend=whispercpp`). The real config file and vocabulary are not
read. whisper.cpp's model is loaded from the folder the app uses (`stt.whispercpp_models_dir`,
then `SAYSO_MODELS_DIR`, then `~/Library/Application Support/Sayso/models` on a Mac and
`~/.local/share/sayso/models` elsewhere), or from the file given with `--ggml`; this script never
downloads one, and the report says whether the file is the pinned one. faster-whisper's comes
from its own Hugging Face cache (`HF_HUB_OFFLINE=1` keeps it from fetching one).

The split at pauses runs only on a GPU (CUDA, or Metal for whisper.cpp). On a machine without
one, `--chunk-on-cpu` applies the GPU-only rules (the split, and the English retry) on the CPU,
so the run decodes as the GPU would; its timings then say nothing about the GPU, and where a
decode takes longer than the margin, a larger `--reuse-margin-s` keeps `reusable` honest. On
Linux `stt.backend = auto` is faster-whisper; `--set stt.backend=whispercpp` (or `--ggml`) picks
whisper.cpp. The script imports nothing that needs a display, so it runs on a server with no
screen. The report holds no text: lengths, counts, differences and timings only.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

SR = 16000
BLOCK_S = 0.01            # what the device hands over at a time
TICK_S = 0.005            # the stand-in for the audio callback
# The stall floor. With no decoder at all, the Mac's scheduler alone has woken the ticker up to
# about 95 ms late; the GIL holds this check exists for run longer (loading the voice detector
# cold held it for about 330 ms; a language detection holds it for the mel step and an encoder
# pass).
DEFAULT_MAX_STALL_MS = 100.0
# A run may be this many times as late as its baseline playback before it fails.
BASELINE_FACTOR = 2.0
# A final chunk counts as reusable when it had settled this many seconds of playback before
# key-up: a look for finished pieces (one a second) and one decode, with room to spare.
REUSE_MARGIN_S = 5.0
# The check after an abort: the stand-in for the background's abort callback turns true on this
# ask, so the decode has started (whisper.cpp asks after the encoder pass and after each decoder
# step) and is stopped part way.
ABORT_ON_ASK = 3
# Joined real-speech clips: their length, and the noise added to every second one.
JOIN_MIN_S, JOIN_MAX_S = 30.0, 60.0
NOISE_SNR_DB = 20.0
LANGUAGES = ("hi", "auto")
# The decodings this checks under (`--decoding`): Sayso's own, judged against the model's spread,
# and a repeatable one (greedy, temperature 0, no fallback ladder), judged on exact equality.
DEFAULT_DECODING, DETERMINISTIC = "default", "deterministic"
DECODINGS = (DEFAULT_DECODING, DETERMINISTIC)
# Today's path decodes every clip this many times per run: two at least, to see its spread.
TODAY_RUNS = 3
# And the clip is played into the background decoder this many times per run, each time with its
# own key-up, so the runs with the setting on have a spread of their own.
ON_RUNS = 3
# Under the default decoding a set fails only when both hold, each fixed before any run (and
# written in docs/maintainers.md): its mean gap is over this many points of character
# difference...
SPREAD_MARGIN = 1.0
# ...and a gap that large comes up in under this share of the shuffles (`shuffle_p`). With no
# change a set fails at most this often.
SIGNIFICANCE = 0.05
SHUFFLES = 9999
SHUFFLE_SEED = 0
# The share of the reusable chunks (`reusable`, once per run with the setting on) that must have
# been reused.
MIN_CHUNK_SHARE = 0.5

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
class OnRun:
    """One playback into the background decoder and its key-up: `--on-runs` of them per run."""
    live_s: float = 0.0
    # Which of today's runs (from 1) its transcript equals, field for field.
    same_as: list[int] = field(default_factory=list)
    # Its character difference from today's runs, in percent: mean and nearest.
    on_vs_today_pct: float = 0.0
    on_vs_nearest_pct: float = 0.0
    chunks: int = 0                # chunks key-up split the clip into (0: not split)
    reused: int = 0
    decoded: int = 0
    background: int = 0
    fallback: str = ""
    failed: bool = False           # a background decode raised: the background stopped there
    wait_ms: int = 0
    wait_unused: bool = False
    plan_ms_max: int = 0
    plan_ms_total: int = 0
    redecoded: int = 0
    redecode_mismatches: int = 0
    max_stall_ms: float = 0.0      # the ticker's worst lateness during this playback
    late: int = 0                  # and how many of its ticks were late past the floor
    live_chars: int = 0            # never text in the report: its length only


@dataclass
class Run:
    """One clip in one language, once: today's runs, a baseline playback and the runs with the
    setting on (`on`)."""
    clip: str
    language: str
    repeat: int
    seconds: float
    real: bool = False
    today_s: float = 0.0           # the median of today's runs
    live_s: float = 0.0            # the median of the runs with the setting on
    today_runs: int = 0            # how many times today's path transcribed the clip
    on: list[OnRun] = field(default_factory=list)
    identical: bool = False        # every run with the setting on equals one of today's
    baseline_stable: bool = True   # today's runs all gave the same transcript
    # The character difference (`diff_pct`) between every two transcripts, today's runs first,
    # then the runs with the setting on: what the check under the default decoding reads.
    diffs: list[list[float]] = field(default_factory=list)
    # From `diffs`, in percent: between today's runs (mean and largest), between the runs with
    # the setting on (mean), between the two sides (mean), and the run's `gap`.
    spread_pct: float = 0.0
    spread_max_pct: float = 0.0
    on_spread_pct: float = 0.0
    on_vs_today_pct: float = 0.0
    gap_pct: float = 0.0
    decodes: int = 0               # decodes the run made, every path
    sampled: int | None = None     # of them, decodes that fell back to sampling; None: not shown
    hindi: bool = False            # today's path came out in Hindi
    reusable: int = 0              # final chunks a correct build could reuse (`reusable_chunks`)
    # The check after an abort (`abort_check`, deterministic decoding only): whether the decode
    # told to stop really stopped part way (None: not run), and 1 when the decode after it gave
    # another piece.
    abort_cut: bool | None = None
    abort_mismatches: int = 0
    retries: int | None = None     # Sayso's own repeat retries; None: not measured
    baseline_stall_ms: float = 0.0
    baseline_late: int = 0
    error: str = ""
    today_chars: int = 0


def could_reuse(run: Run) -> bool:
    """A run that could reuse: at least one of its final chunks settled in time to be decoded
    early, in the language the background decodes in (`reusable_chunks`)."""
    return not run.error and run.reusable >= 1


def chunk_share(runs: list[Run]) -> tuple[int, int]:
    """`(reused, reusable)` chunks over the runs that could reuse: each run with the setting on
    could have reused its run's `reusable` chunks, and a run that reused more counts as that
    many."""
    could = [r for r in runs if could_reuse(r)]
    return (sum(min(o.reused, r.reusable) for r in could for o in r.on),
            sum(r.reusable * len(r.on) for r in could))


def short_of_reusable(runs: list[Run]) -> list[tuple[Run, int, OnRun]]:
    """The runs with the setting on that reused fewer chunks than their run could have, with
    their run and number (from 1)."""
    return [(r, i, o) for r in runs if could_reuse(r) for i, o in enumerate(r.on, 1)
            if o.reused < r.reusable]


def why_short(o: OnRun) -> str:
    """Why a run with the setting on reused fewer chunks than it could, as far as it says."""
    if o.fallback:
        return o.fallback
    if o.failed:
        return "a background decode raised"
    if o.wait_unused:
        return f"timed out: key-up waited {o.wait_ms} ms, then decoded the chunk itself"
    return "no reason"


@dataclass
class Report:
    runs: list[Run] = field(default_factory=list)
    decoding: str = DEFAULT_DECODING
    max_stall_ms: float = DEFAULT_MAX_STALL_MS
    reuse_margin_s: float = REUSE_MARGIN_S
    spread_margin: float = SPREAD_MARGIN
    min_chunk_share: float = MIN_CHUNK_SHARE
    # What ran: backend, model, beam size, the fallback ladder. Names and numbers only.
    settings: dict = field(default_factory=dict)
    passed: bool = False
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        ok = [r for r in self.runs if not r.error]
        ons = [o for r in ok for o in r.on]
        could = [r for r in ok if could_reuse(r)]
        checked = [r for r in ok if r.abort_cut is not None]
        short = short_of_reusable(ok)
        reused, reusable = chunk_share(ok)
        gap = gap_check(ok, shuffle=self.decoding != DETERMINISTIC)

        def median(values):
            return round(statistics.median(values), 2) if values else None

        def mean(values):
            return round(statistics.fmean(values), 2) if values else None

        retries = [r.retries for r in ok if r.retries is not None]
        sampled = [r.sampled for r in ok if r.sampled is not None]
        return {
            "decoding": self.decoding,
            "check": "exact" if self.decoding == DETERMINISTIC else "gap",
            "runs": len(self.runs),
            "setting_on_runs": len(ons),
            "errors": sum(1 for r in self.runs if r.error),
            "failed": sum(1 for o in ons if o.failed),
            "identical": sum(1 for o in ons if o.same_as),
            "baseline_unstable": sum(1 for r in ok if not r.baseline_stable),
            "spread_pct": mean([r.spread_pct for r in ok]),
            "on_spread_pct": mean([r.on_spread_pct for r in ok]),
            "on_vs_today_pct": mean([r.on_vs_today_pct for r in ok]),
            "gap_pct": round(gap[0], 2) if gap else None,
            "gap_p": None if gap is None or gap[1] is None else round(gap[1], 4),
            "spread_margin": self.spread_margin,
            "significance": SIGNIFICANCE,
            "shuffles": SHUFFLES,
            "decodes": sum(r.decodes for r in ok),
            "sampled": sum(sampled) if sampled else None,
            "reuse_margin_s": self.reuse_margin_s,
            "reusable_runs": len(could),
            "reusable_chunks": reusable,
            "reused_chunks": reused,
            "reused_chunk_share": round(reused / reusable, 3) if reusable else None,
            "min_chunk_share": self.min_chunk_share,
            "short_where_reusable": {why: sum(1 for *_, o in short if why_short(o) == why)
                                     for why in sorted({why_short(o) for *_, o in short})},
            "real_reusable_runs": sum(1 for r in could if r.real),
            "auto_reusable_runs": sum(1 for r in could if r.language == "auto"),
            "median_today_s": median([r.today_s for r in ok]),
            "median_live_s": median([r.live_s for r in ok]),
            "median_speedup": median([r.today_s / r.live_s for r in ok if r.live_s > 0]),
            "median_speedup_reusable": median([r.today_s / r.live_s for r in could
                                               if r.live_s > 0]),
            "worst_stall_ms": round(max((o.max_stall_ms for o in ons), default=0.0), 1),
            "worst_baseline_stall_ms": round(max((r.baseline_stall_ms for r in ok), default=0.0),
                                             1),
            "reused": sum(o.reused for o in ons),
            "redecoded": sum(o.redecoded for o in ons),
            "redecode_mismatches": sum(o.redecode_mismatches for o in ons),
            "abort_checks": len(checked),
            "abort_checks_cut": sum(1 for r in checked if r.abort_cut),
            "abort_mismatches": sum(r.abort_mismatches for r in ok),
            "retries": sum(retries) if retries else None,
            "plan_ms_max": max((o.plan_ms_max for o in ons), default=0),
            "median_plan_ms_total": median([o.plan_ms_total for o in ons]),
            "fallbacks": {f: sum(1 for o in ons if o.fallback == f)
                          for f in sorted({o.fallback for o in ons if o.fallback})},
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
    """A 16-bit PCM WAV, any rate, mixed down to mono and resampled to 16 kHz, as `sayso.cli`'s
    `read_wav` reads one. Read here, with `wave`: sayso.cli imports the key listener, which needs
    a display."""
    from sayso.stt.base import to_16k

    with wave.open(str(path), "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("only 16-bit PCM WAV is supported")
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return np.asarray(to_16k(audio, rate), dtype=np.float32)


def write_clip(path: Path, audio: np.ndarray) -> None:
    """16-bit PCM, 16 kHz, mono."""
    pcm = np.round(np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def join_clips(src: Path, dst: Path, *, seed: int = 0, min_s: float = JOIN_MIN_S,
               max_s: float = JOIN_MAX_S, snr_db: float = NOISE_SNR_DB) -> list[Path]:
    """Join short real-speech utterances (16-bit PCM WAV files in `src`, taken in name order)
    into dictation-length clips in `dst`: each `min_s` to `max_s` long, with the pauses of
    `--make-clips` between utterances, and white noise `snr_db` under the speech on every second
    clip. A clip that would come out shorter than `min_s` is left out. Returns the paths
    written."""
    rng = np.random.default_rng(seed)
    groups: list[list[np.ndarray]] = []
    group: list[np.ndarray] = []
    n = pauses = 0
    target = rng.uniform(min_s, max_s) * SR

    def close() -> None:
        nonlocal group, n, target
        if n >= min_s * SR:
            groups.append(group)
        group, n = [], 0
        target = rng.uniform(min_s, max_s) * SR

    for path in sorted(p for p in src.iterdir() if p.suffix.lower() == ".wav"):
        try:
            utterance = load_clip(path)
        except (ValueError, EOFError, wave.Error) as e:
            print(f"skipped {path.name}: {e}", file=sys.stderr)
            continue
        if not len(utterance):
            continue
        pause = int(PAUSES_MS[pauses % len(PAUSES_MS)] * SR / 1000)
        if group and n + pause + len(utterance) > max_s * SR:
            close()
        if group:
            group.append(np.zeros(pause, dtype=np.float32))
            n += pause
            pauses += 1
        group.append(utterance)
        n += len(utterance)
        if n >= target:
            close()
    close()
    dst.mkdir(parents=True, exist_ok=True)
    written = []
    for i, parts in enumerate(groups, 1):
        audio = np.concatenate(parts)
        noisy = i % 2 == 0
        if noisy:
            speech = np.concatenate(parts[::2]).astype(np.float64)   # the utterances alone
            level = float(np.sqrt(np.mean(speech ** 2))) / 10 ** (snr_db / 20)
            audio = audio + (rng.standard_normal(len(audio)) * level).astype(np.float32)
        path = dst / f"joined-{i:02d}{'-noise' if noisy else ''}.wav"
        write_clip(path, audio)
        written.append(path)
    return written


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
    """Wakes every TICK_S and keeps the worst lateness, and how many wake-ups were later than
    `late_after_s`: how long, and how often, a thread that needs the GIL (as the audio callback
    does) could have been kept waiting."""

    def __init__(self, late_after_s: float = DEFAULT_MAX_STALL_MS / 1000) -> None:
        self.late_after_s = late_after_s
        self.worst = 0.0
        self.late = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="live-parity-ticker", daemon=True)

    def _run(self) -> None:
        due = time.perf_counter() + TICK_S
        while not self._stop.is_set():
            left = due - time.perf_counter()
            if left > 0:
                time.sleep(left)
            now = time.perf_counter()
            lateness = now - due
            self.worst = max(self.worst, lateness)
            if lateness > self.late_after_s:
                self.late += 1
            due = max(due + TICK_S, now)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


class RetryCount:
    """Counts Sayso's own repeat retry (`WhisperCppTranscriber._decode` decoding again at a
    higher temperature) while it is entered, by watching the backend's decode calls. `count` is
    None for a backend without them (faster-whisper's retries happen inside the library)."""

    def __init__(self, transcriber) -> None:
        self.transcriber = transcriber
        self.count: int | None = None
        self._lock = threading.Lock()

    def __enter__(self):
        run = getattr(self.transcriber, "_run", None)
        if run is None:
            return self
        self.count = 0

        def counted(engine, audio, params, *args, **kwargs):
            if float(params.get("temperature", 0.0)) > 0.0:
                with self._lock:
                    self.count += 1
            return run(engine, audio, params, *args, **kwargs)

        self.transcriber._run = counted
        return self

    def __exit__(self, *exc):
        vars(self.transcriber).pop("_run", None)


class SampledCount:
    """Counts the decodes of a run (the backend's `_decode` calls, every path) and those in which
    the model fell back to sampling, while it is entered. faster-whisper says so per segment
    (`temperature` above 0); `sampled` stays None for a backend whose segments do not
    (whisper.cpp, whose beam search at a beam size above 1 draws at random in every decode)."""

    def __init__(self, transcriber) -> None:
        self.transcriber = transcriber
        self.decodes = 0
        self.sampled: int | None = None
        self._lock = threading.Lock()
        self._wrapped = False

    def __enter__(self):
        decode = getattr(self.transcriber, "_decode", None)
        if decode is None:
            return self

        def counted(*args, **kwargs):
            out = decode(*args, **kwargs)
            temperatures = [t for t in (getattr(s, "temperature", None) for s in out[0])
                            if t is not None]
            with self._lock:
                self.decodes += 1
                if temperatures:
                    self.sampled = (self.sampled or 0) + any(t > 0 for t in temperatures)
            return out

        self.transcriber._decode = counted
        self._wrapped = True
        return self

    def __exit__(self, *exc):
        if self._wrapped:
            vars(self.transcriber).pop("_decode", None)
            self._wrapped = False


def edit_distance(a: str, b: str) -> int:
    """The Levenshtein distance between two texts, in characters (insertions, deletions and
    substitutions), by Myers' bit-parallel algorithm on Python integers: one pass over the
    longer text, the shorter one held as bits."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    m = len(b)
    peq: dict[str, int] = {}
    for i, ch in enumerate(b):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    full, top = (1 << m) - 1, 1 << (m - 1)
    pv, mv, score = full, 0, m
    for ch in a:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & full)
        mh = pv & xh
        if ph & top:
            score += 1
        elif mh & top:
            score -= 1
        ph = ((ph << 1) | 1) & full
        mh = (mh << 1) & full
        pv = mh | (~(xv | ph) & full)
        mv = ph & xv
    return score


def diff_pct(a: str, b: str) -> float:
    """How far apart two texts are: their edit distance in characters as a percentage of the
    longer one (0 for two empty texts)."""
    longest = max(len(a), len(b))
    return round(100.0 * edit_distance(a, b) / longest, 2) if longest else 0.0


def text_diffs(texts: list[str]) -> list[list[float]]:
    """`diff_pct` between every two of `texts`, as a matrix."""
    n = len(texts)
    diffs = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            diffs[i][j] = diffs[j][i] = diff_pct(texts[i], texts[j])
    return diffs


def gap(diffs: list[list[float]], side: set[int]) -> float:
    """How much farther apart two sides of a run's transcripts are than the transcripts within
    each side: the mean difference between a transcript in `side` and one outside it, less the
    mean difference between two on the same side. 0 on average when both sides are draws of the
    same decode; above 0 when one side has moved."""
    between, within = [], []
    for i in range(len(diffs)):
        for j in range(i + 1, len(diffs)):
            (between if (i in side) != (j in side) else within).append(diffs[i][j])
    return statistics.fmean(between) - statistics.fmean(within)


def gaps(diffs: list[list[float]], on_runs: int) -> list[float]:
    """`gap` of a run for every way of picking `on_runs` of its transcripts as the side with the
    setting on: the real pick (the last `on_runs`) first."""
    n = len(diffs)
    real = tuple(range(n - on_runs, n))
    picks = [real] + [c for c in itertools.combinations(range(n), on_runs) if c != real]
    return [gap(diffs, set(c)) for c in picks]


def shuffle_p(tables: list[list[float]], *, shuffles: int = SHUFFLES,
              seed: int = SHUFFLE_SEED) -> float:
    """How often a mean gap at least as large as the real one comes up when every run's
    transcripts are dealt out to the two sides at random, as they could fall if the setting
    changed nothing. `tables` holds the `gaps` of each run, the real pick first. A Monte Carlo
    p-value, (1 + as large) / (1 + shuffles), with a fixed seed, so the same report always gives
    the same answer."""
    rng = np.random.default_rng(seed)
    real = statistics.fmean(table[0] for table in tables)
    total = np.zeros(shuffles)
    for table in tables:
        total += np.asarray(table)[rng.integers(0, len(table), size=shuffles)]
    as_large = int(np.count_nonzero(total / len(tables) >= real - 1e-9))
    return (1 + as_large) / (1 + shuffles)


def gap_check(runs: list[Run], *, shuffle: bool = True) -> tuple[float, float | None] | None:
    """The mean gap over the runs without an error, and its `shuffle_p` (None when `shuffle` is
    off). None when no run has transcripts to compare."""
    tables = [gaps(r.diffs, len(r.on)) for r in runs if not r.error and r.on and r.diffs]
    if not tables:
        return None
    return statistics.fmean(t[0] for t in tables), shuffle_p(tables) if shuffle else None


def redecode(transcriber, audio: np.ndarray, used: list, prompt: str) -> tuple[int, int]:
    """Decode each piece the new path took from the background again, on its own, and count the
    ones that come out different. Returns `(decoded, different)`."""
    different = 0
    for chunk, language, piece in used:
        again = transcriber.decode_piece(audio[chunk.start:chunk.end], language, prompt)
        different += again != piece
    return len(used), different


def reusable_chunks(transcriber, audio: np.ndarray, language: str, final: list, *,
                    margin_s: float, start_after_s: float) -> int:
    """How many of the clip's final chunks (`final`, key-up's split) a correct build could have
    taken from the background, worked out without the code under test: those that whole-pass
    voice detection (`settled_chunks`) finds settled in the clip without its last `margin_s`
    seconds, when the background had started by then (`start_after_s` into the recording), and
    that key-up decodes in the language the background decodes in (`live_language`)."""
    from sayso.stt.chunking import settled_chunks

    cut = len(audio) - int(margin_s * SR)
    if cut <= 0 or cut < start_after_s * SR:
        return 0
    keys = set(final)
    early = [c for c in settled_chunks(audio[:cut], SR) if c in keys]
    want = transcriber.live_language(language)
    return sum(1 for c in early
               if transcriber.piece_language(audio[c.start:c.end], language) == want)


def abort_check(transcriber, audio: np.ndarray, chunk, chunk_language: str | None,
                prompt: str) -> tuple[bool, int]:
    """Decode `chunk` in full, then again told to stop part way (as the background's decode is
    at Esc, or at a key-up that cannot use it), then in full once more. Returns `(cut,
    different)`: whether the second decode really stopped (`DecodeAborted`; a backend that cannot
    stop part way runs it to the end), and 1 when the third decode gave another piece than the
    first, else 0."""
    from sayso.stt.whisper_local import DecodeAborted

    piece = audio[chunk.start:chunk.end]
    before = transcriber.decode_piece(piece, chunk_language, prompt)
    asked = 0

    def abort() -> bool:
        nonlocal asked
        asked += 1
        return asked >= ABORT_ON_ASK

    try:
        transcriber.decode_piece(piece, chunk_language, prompt, abort=abort)
        cut = False
    except DecodeAborted:
        cut = True
    after = transcriber.decode_piece(piece, chunk_language, prompt)
    return cut, int(after != before)


def setting_on(decoder, audio: np.ndarray, transcriber, language: str, *, speed: float,
               sleep: Callable[[float], None], late_after_s: float, prompt: str):
    """One run with the setting on: the clip played into the background decoder in real time
    (times `speed`) with the ticker running, then key-up. Returns `(transcript, OnRun)`; the
    differences from today's runs are filled in by `run_clip`."""
    playback = Playback(audio, speed, sleep)
    take = decoder.begin(playback.blocks_since, language)
    if take is None:
        raise RuntimeError("the background decoder would not start: the model is not on the GPU "
                           "(see --chunk-on-cpu), the language never splits, or the backend "
                           "cannot decode pieces")
    used: list = []
    cache = getattr(take, "cache", None)
    if cache is not None:
        cache.on_reuse = lambda chunk, chunk_language, piece: used.append(
            (chunk, chunk_language, piece))
    with Ticker(late_after_s) as ticker:
        playback.play()
    t0 = time.perf_counter()
    got, stats = take.finish(audio, SR, transcriber, language)
    on = OnRun(live_s=round(time.perf_counter() - t0, 3),
               max_stall_ms=round(ticker.worst * 1000, 1), late=ticker.late,
               chunks=stats.chunks, reused=stats.reused, decoded=stats.decoded,
               background=stats.background, fallback=stats.fallback, failed=stats.failed,
               wait_ms=stats.wait_ms, wait_unused=stats.wait_unused,
               plan_ms_max=stats.plan_ms_max, plan_ms_total=stats.plan_ms_total,
               live_chars=len(got.text))
    on.redecoded, on.redecode_mismatches = redecode(transcriber, audio, used, prompt)
    return got, on


def run_clip(name: str, audio: np.ndarray, transcriber, language: str, repeat: int, *,
             real: bool = False, speed: float = 1.0, sleep: Callable[[float], None] = time.sleep,
             max_stall_ms: float = DEFAULT_MAX_STALL_MS, reuse_margin_s: float = REUSE_MARGIN_S,
             today_runs: int = TODAY_RUNS, on_runs: int = ON_RUNS,
             decoding: str = DEFAULT_DECODING, decoder_factory: Callable | None = None) -> Run:
    """Today's path `today_runs` times, a baseline playback, then `on_runs` runs with the setting
    on, each with its own playback and key-up. `main` asks for two of each at least; a single
    run with the setting on is allowed here, for a quick look (the gap then has no spread of the
    runs with the setting on to weigh, only today's)."""
    from sayso.live import LiveDecoder
    from sayso.stt.chunking import CHUNK_THRESHOLD_S, get_chunks

    if today_runs < 2:
        raise ValueError("today's path must run at least twice to show its spread")
    if on_runs < 1:
        raise ValueError("the setting must be on for at least one run")
    run = Run(clip=name, language=language, repeat=repeat, real=real,
              seconds=round(len(audio) / SR, 2), today_runs=today_runs)
    late_after_s = max_stall_ms / 1000
    decoder = None
    retries, sampled = RetryCount(transcriber), SampledCount(transcriber)
    prompt = getattr(transcriber, "initial_prompt", "")
    try:
        with retries, sampled:
            todays, took = [], []
            for _ in range(today_runs):
                t0 = time.perf_counter()
                todays.append(transcriber.transcribe(audio, SR, language))
                took.append(time.perf_counter() - t0)
            today = todays[0]
            run.today_s = statistics.median(took)
            run.baseline_stable = all(t == today for t in todays[1:])
            run.hindi = today.language == "hi"
            run.today_chars = len(today.text)

            decoder = (decoder_factory or LiveDecoder)(transcriber)
            # Worked out before anything runs in the background: the playback below goes at
            # `speed`, so the margin in audio is the margin in playback time times `speed`.
            final = get_chunks(audio, SR)
            run.reusable = reusable_chunks(
                transcriber, audio, language, final, margin_s=reuse_margin_s * speed,
                start_after_s=getattr(decoder, "start_after_s", CHUNK_THRESHOLD_S))

            with Ticker(late_after_s) as ticker:
                Playback(audio, speed, sleep).play()
            run.baseline_stall_ms, run.baseline_late = round(ticker.worst * 1000, 1), ticker.late

            ons = []
            for _ in range(on_runs):
                got, on = setting_on(decoder, audio, transcriber, language, speed=speed,
                                     sleep=sleep, late_after_s=late_after_s, prompt=prompt)
                ons.append(got)
                run.on.append(on)
            run.live_s = statistics.median(o.live_s for o in run.on)
            # Against every one of today's runs: under sampled decoding they differ themselves.
            for got, on in zip(ons, run.on):
                on.same_as = [i for i, t in enumerate(todays, 1) if got == t]
            run.identical = all(on.same_as for on in run.on)
            run.diffs = text_diffs([t.text for t in todays] + [t.text for t in ons])
            fill_differences(run)
            if decoding == DETERMINISTIC and final:
                # Only where a decode is repeatable: otherwise the third decode can differ from
                # the first with no abort at all. In the language the background decodes in, as
                # the decodes it stops are.
                run.abort_cut, run.abort_mismatches = abort_check(
                    transcriber, audio, final[0], transcriber.live_language(language), prompt)
        run.retries = retries.count
        run.decodes, run.sampled = sampled.decodes, sampled.sampled
    except Exception as e:  # noqa: BLE001 - any failure is this run's error, shown in the table
        run.error = f"{type(e).__name__}: {e}"
    finally:
        if decoder is not None:
            decoder.close()
    run.today_s, run.live_s = round(run.today_s, 3), round(run.live_s, 3)
    return run


def fill_differences(run: Run) -> None:
    """The run's spreads, each run with the setting on against today's, and the run's `gap`,
    from `run.diffs` (today's runs first, then the runs with the setting on)."""
    d, t = run.diffs, run.today_runs
    n = len(d)
    today = [d[i][j] for i in range(t) for j in range(i + 1, t)]
    on = [d[i][j] for i in range(t, n) for j in range(i + 1, n)]
    run.spread_pct, run.spread_max_pct = round(statistics.fmean(today), 2), max(today)
    run.on_spread_pct = round(statistics.fmean(on), 2) if on else 0.0
    run.on_vs_today_pct = round(statistics.fmean(d[i][j] for i in range(t, n)
                                                 for j in range(t)), 2)
    for k, o in enumerate(run.on):
        to_today = d[t + k][:t]
        o.on_vs_today_pct, o.on_vs_nearest_pct = round(statistics.fmean(to_today), 2), min(to_today)
    run.gap_pct = round(gaps(d, n - t)[0], 2)


def stalled(run: Run, on: OnRun, floor_ms: float) -> bool:
    """True when the ticker was held up during `on`'s playback more than the machine alone
    explains: later than the floor and than twice the baseline playback's worst, or late past the
    floor on at least two more ticks than in the baseline."""
    allowed = max(floor_ms, BASELINE_FACTOR * run.baseline_stall_ms)
    return on.max_stall_ms > allowed or on.late > run.baseline_late + 1


def _names(rows) -> str:
    return ", ".join(f"{r.clip} {r.language} #{r.repeat}" for r in rows)


def _shortfall(short: list[tuple[Run, int, OnRun]]) -> str:
    return ", ".join(f"{r.clip} {r.language} #{r.repeat} on {i}: {o.reused} of {r.reusable} "
                     f"({why_short(o)})" for r, i, o in short)


def evaluate(report: Report) -> Report:
    runs = report.runs
    ok = [r for r in runs if not r.error]
    could = [r for r in ok if could_reuse(r)]
    short = short_of_reusable(ok)
    exact = report.decoding == DETERMINISTIC
    found = gap_check(ok, shuffle=not exact)
    failures: list[str] = []

    def count(rows, what: str) -> None:
        if rows:
            failures.append(f"{len(rows)} run(s) {what}: {_names(rows)}")

    if not runs:
        failures.append("no runs")
    count([r for r in runs if r.error], "ended in an error")
    count([r for r in ok if any(o.failed for o in r.on)],
          "had a background decode that raised: in the app the background stops there for the "
          "rest of the dictation and key-up decodes the rest itself")
    if exact:
        count([r for r in ok if not r.identical],
              "gave a transcript different from today's under deterministic decoding")
        count([r for r in ok if not r.baseline_stable],
              "had a model that gave two transcripts for the same clip under deterministic "
              "decoding; no reuse can be exact there until that is understood")
        count([r for r in ok if any(o.redecode_mismatches for o in r.on)],
              "used a piece that came out different when decoded again: the model does not "
              "decode a piece the same way every time")
        count([r for r in ok if r.abort_mismatches],
              "gave another piece for a chunk decoded right after a decode that was stopped part "
              "way: stopping a decode leaves something behind that changes the next one")
        count([r for r in ok if r.sampled or r.retries],
              "sampled or retried under deterministic decoding: the decoding was not repeatable, "
              "so the exact checks show nothing")
    elif found is not None:
        mean_gap, p = found
        if mean_gap > report.spread_margin and p < SIGNIFICANCE:
            failures.append(
                f"the transcripts with the setting on are farther from today's than chance "
                f"explains: a mean gap of {mean_gap:.2f} points, over the "
                f"{report.spread_margin:g}-point margin (--spread-margin), came up as large in "
                f"only {p:.2%} of {SHUFFLES} shuffles of the transcripts between the two sides, "
                f"under {SIGNIFICANCE:.0%}")
    count([r for r in ok if any(stalled(r, o, report.max_stall_ms) for o in r.on)],
          "held up a thread that needs the GIL more than the machine alone does: something the "
          "background thread calls keeps the GIL, and would stall the audio callback")
    if not could:
        failures.append(
            f"no run had a Hindi chunk that settled {report.reuse_margin_s:g} s of playback "
            "before key-up: the set shows nothing about reuse (use longer clips with longer "
            "pauses)")
    else:
        reused, reusable = chunk_share(ok)
        if reused < report.min_chunk_share * reusable - 1e-9:
            failures.append(
                f"{reused} of the {reusable} chunks that could have been reused were used, under "
                f"the {report.min_chunk_share:g} share required (--min-chunk-share); runs that "
                f"used fewer than they could: {_shortfall(short)}")
        did = [r for r in could if any(o.reused for o in r.on)]
        if not any(r.real for r in did):
            failures.append("no run on real speech used a background piece: give a folder of "
                            "real clips with --real")
        if not any(r.language == "auto" for r in did):
            failures.append("no run with stt.language = auto used a background piece: keep auto "
                            "in --languages")
    report.failures = failures
    report.passed = not failures
    notes = []
    if exact:
        notes.append("decoding: deterministic (greedy, temperature 0, no fallback ladder); "
                     "judged on exact equality")
    else:
        notes.append(
            "decoding: default (as Sayso ships); judged by the gap between the transcripts with "
            "the setting on and today's, against chance"
            + (f" (a mean gap of {found[0]:.2f} points, as large in {found[1]:.2%} of "
               f"{SHUFFLES} shuffles)" if found else "")
            + ". `same as`, `stable` and `re-decode` are shown, not judged: sampled decoding "
            "makes them differ. The check after an abort runs only with --decoding deterministic")
    sampled = [r for r in ok if r.sampled is not None]
    if sampled:
        notes.append(f"{sum(r.sampled for r in sampled)} of {sum(r.decodes for r in sampled)} "
                     "decodes fell back to sampling")
    elif ok:
        notes.append("sampled decodes are not shown by this backend" + (
            "" if exact else "; at a beam size above 1 whisper.cpp's beam search draws at random "
            "in every decode"))
    measured = [r.retries for r in ok if r.retries is not None]
    if measured:
        notes.append(
            f"Sayso's repeat retry ran on {sum(1 for n in measured if n)} of {len(measured)} "
            f"runs ({sum(measured)} retries); whisper.cpp's own temperature fallback inside one "
            "decode is not visible from Python and is not measured")
    else:
        notes.append("retries are not measured for this backend")
    ran_on = [r for r in ok if r.abort_cut is False]
    if ran_on:
        notes.append(
            f"the decode told to stop ran to the end on {len(ran_on)} run(s): this backend "
            "cannot stop a decode part way, so the check after an abort shows nothing there")
    if short and not any("chunks that could have been reused were used" in f for f in failures):
        notes.append(f"{len(short)} run(s) with the setting on used fewer chunks than they "
                     f"could, within the share allowed: {_shortfall(short)}")
    report.notes = notes
    return report


def _same_as(on: OnRun, today_runs: int, exact: bool) -> str:
    if today_runs and len(on.same_as) == today_runs:
        return "all"
    if on.same_as:
        return ",".join(f"#{i}" for i in on.same_as)
    return "NO" if exact else "none"


def format_table(report: Report) -> str:
    """One row for each run with the setting on; the columns of its run (today's path, the
    spreads, `gap`, the baseline playback) repeat on each of the run's rows."""
    exact = report.decoding == DETERMINISTIC
    head = ("clip", "lang", "real", "s", "on", "today s", "live s", "same as", "stable",
            "spread %", "on spread %", "on vs today %", "gap", "sampled", "chunks", "reusable",
            "reused", "decoded", "bg", "fallback", "failed", "wait ms", "plan ms max/total",
            "re-decode", "after abort", "retries", "base stall ms", "stall ms")
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in report.runs:
        lead = f"| {r.clip} #{r.repeat} | {r.language} | {'yes' if r.real else 'no'} | {r.seconds}"
        if r.error:
            lines.append(f"{lead} | error: {r.error} |" + " |" * (len(head) - 5))
            continue
        if r.abort_cut is None:
            after = "-"
        else:
            after = ("DIFFERENT" if r.abort_mismatches else "same") + (
                "" if r.abort_cut else ", not cut")
        stable = "yes" if r.baseline_stable else ("NO" if exact else "no")
        sampled = "-" if r.sampled is None else f"{r.sampled}/{r.decodes}"
        for i, o in enumerate(r.on, 1):
            wait = f"{o.wait_ms}{' unused' if o.wait_unused else ''}"
            redo = f"{o.redecoded - o.redecode_mismatches}/{o.redecoded} same"
            lines.append(
                f"{lead} | {i}/{len(r.on)} | {r.today_s} | {o.live_s} | "
                f"{_same_as(o, r.today_runs, exact)} | {stable} | "
                f"{r.spread_pct} (max {r.spread_max_pct}) | {r.on_spread_pct} | "
                f"{o.on_vs_today_pct} (nearest {o.on_vs_nearest_pct}) | {r.gap_pct} | "
                f"{sampled} | {o.chunks} | {r.reusable} | {o.reused} | {o.decoded} | "
                f"{o.background} | {o.fallback or '-'} | {'YES' if o.failed else '-'} | {wait} | "
                f"{o.plan_ms_max}/{o.plan_ms_total} | {redo} | {after} | "
                f"{'-' if r.retries is None else r.retries} | "
                f"{r.baseline_stall_ms} ({r.baseline_late} late) | "
                f"{o.max_stall_ms} ({o.late} late) |")
    s = report.summary()
    done, ons = s["runs"] - s["errors"], s["setting_on_runs"]
    if exact:
        check = (f"decoding deterministic, exact: identical {s['identical']}/{ons}, stable "
                 f"{done - s['baseline_unstable']}/{done}, re-decoded the same "
                 f"{s['redecoded'] - s['redecode_mismatches']}/{s['redecoded']}, same after an "
                 f"abort {s['abort_checks'] - s['abort_mismatches']}/{s['abort_checks']}")
    else:
        p = s["gap_p"]
        check = (f"decoding default, the gap against chance: gap {s['gap_pct']} points (on vs "
                 f"today {s['on_vs_today_pct']}%, today vs today {s['spread_pct']}%, on vs on "
                 f"{s['on_spread_pct']}%), as large in {'-' if p is None else f'{p:.2%}'} of "
                 f"{SHUFFLES} shuffles (a fail needs over {report.spread_margin:g} points and "
                 f"under {SIGNIFICANCE:.0%}), same as one of today's {s['identical']}/{ons}, "
                 f"stable {done - s['baseline_unstable']}/{done}")
    share = s["reused_chunk_share"]
    lines.append("")
    lines.append(
        f"{check}; reused {s['reused_chunks']} of {s['reusable_chunks']} reusable chunks "
        f"({'-' if share is None else share}, at least {report.min_chunk_share:g}; runs that "
        f"could reuse: real {s['real_reusable_runs']}, auto {s['auto_reusable_runs']}; margin "
        f"{report.reuse_margin_s:g} s), median today {s['median_today_s']} s, median live "
        f"{s['median_live_s']} s, speed-up {s['median_speedup']}x (where it could reuse "
        f"{s['median_speedup_reusable']}x), worst stall {s['worst_stall_ms']} ms (baseline "
        f"{s['worst_baseline_stall_ms']} ms, floor {report.max_stall_ms}), longest look "
        f"{s['plan_ms_max']} ms, errors {s['errors']}, failed {s['failed']}: "
        f"{'PASS' if report.passed else 'FAIL'}")
    lines.extend(f"fail: {f}" for f in report.failures)
    lines.extend(f"note: {n}" for n in report.notes)
    return "\n".join(lines)


# ---- the model ----------------------------------------------------------------------------------

def load_settings(overrides: list[str]):
    """Sayso's defaults plus `--set` values, parsed as `sayso --set` parses them. Never the real
    config file."""
    from sayso.config import load_config, parse_overrides

    pairs = parse_overrides(overrides)
    with tempfile.TemporaryDirectory() as empty:
        return load_config(Path(empty) / "none.toml", pairs)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def whispercpp_model_file(cfg, ggml: Path | None) -> tuple[Path, bool]:
    """The ggml file to load, and whether it is the pinned file of `stt.whispercpp_model` (same
    size and SHA256). `ggml` when given, else the model's file in the folder the app uses. Never
    a download: a model that is not there stops the run, and nothing is written next to it."""
    from sayso.stt.models import get_model, model_path, model_verified, models_dir

    pinned = get_model(cfg.stt.whispercpp_model)
    if ggml is None:
        folder = models_dir(cfg.stt.whispercpp_models_dir)
        path = model_path(pinned.name, folder)
        if not path.is_file():
            raise SystemExit(f"{pinned.filename} is not in {folder}, and this script never "
                             "downloads a model: put it there, or give its file with --ggml FILE")
        if model_verified(pinned.name, folder):    # the app hashed it already
            return path, True
    else:
        path = ggml
    return path, path.stat().st_size == pinned.size and file_sha256(path) == pinned.sha256


def build_transcriber(overrides: list[str], *, decoding: str = DEFAULT_DECODING,
                      ggml: Path | None = None):
    """The transcriber the app builds from Sayso's defaults and `overrides`, and the settings for
    the report (names and numbers only). Two differences: `deterministic` decoding is greedy
    (beam size 1) at temperature 0 with no fallback ladder; and whisper.cpp's model is loaded as
    it is from `ggml` or from the app's models folder, never downloaded."""
    from sayso.config import parse_overrides
    from sayso.factories import (
        make_local_transcriber,
        make_whispercpp_transcriber,
        resolve_backend,
    )

    asked = parse_overrides(overrides)
    extra = []
    if ggml is not None:
        if asked.get("stt.backend", "whispercpp") != "whispercpp":
            raise SystemExit("--ggml loads a whisper.cpp model: leave stt.backend out, or set it "
                             "to whispercpp")
        extra.append("stt.backend=whispercpp")
    if decoding == DETERMINISTIC:
        if asked.get("stt.beam_size", 1) != 1:
            raise SystemExit("--decoding deterministic decodes with beam size 1: leave "
                             "stt.beam_size out")
        extra.append("stt.beam_size=1")
    cfg = load_settings([*overrides, *extra])
    backend, why = resolve_backend(cfg)
    if why:
        print(f"backend: {backend} ({why})", file=sys.stderr)
    prompt = cfg.stt.initial_prompt          # not the real vocabulary file
    settings: dict = {"backend": backend, "beam_size": cfg.stt.beam_size}
    if backend == "whispercpp":
        from sayso.stt.whispercpp import PyWhisperCppEngine

        path, pinned = whispercpp_model_file(cfg, ggml)
        transcriber = make_whispercpp_transcriber(cfg, prompt)
        # The app's own transcriber, with only the load swapped: the file as it is, no download
        # and no note written next to it.
        transcriber._factory = lambda *_: PyWhisperCppEngine(
            path, beam_size=cfg.stt.beam_size, use_gpu=cfg.stt.whispercpp_gpu,
            n_threads=cfg.stt.whispercpp_threads)
        settings.update(model=cfg.stt.whispercpp_model, model_is_pinned=pinned,
                        model_file="--ggml" if ggml is not None else "models folder")
        if not pinned:
            print(f"note: the model file is not the pinned {cfg.stt.whispercpp_model} (another "
                  "size or SHA256)", file=sys.stderr)
    elif backend == "whisper":
        transcriber = make_local_transcriber(cfg, prompt)
        settings.update(model=cfg.stt.whisper_model, custom_weights=bool(cfg.stt.whisper_weights),
                        device=cfg.stt.device, compute_type=cfg.stt.compute_type)
    else:
        raise SystemExit(f"stt.backend {backend!r} cannot run this benchmark (local backends only)")
    if decoding == DETERMINISTIC:
        transcriber.fallback_ladder = False
    settings["fallback_ladder"] = transcriber.fallback_ladder
    return transcriber, settings


def gpu_rules_on_cpu(transcriber) -> None:
    """`--chunk-on-cpu`: the rules Sayso keeps for a GPU (the split at pauses, which this setting
    needs, and the English retry) apply on this machine too, so it decodes as the GPU would. For
    a check on a machine without the GPU only: the decodes still run where they ran."""
    transcriber._rule_device = lambda: "cuda"


def _number(text: str) -> float:
    """A float option's value: a finite number, since nan or inf would quietly switch a rule
    off (no gap is over a nan margin)."""
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text} is not a finite number")
    return value


def main(argv: list[str] | None = None, transcriber=None,
         decoder_factory: Callable | None = None) -> int:
    from sayso.stt.chunking import warm_voice_detection

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("clips", nargs="?", type=Path,
                    help="folder of WAV clips, for example the ones --make-clips writes")
    ap.add_argument("--real", type=Path, metavar="DIR",
                    help="folder of real-speech WAV clips (a public set or your own recordings)")
    ap.add_argument("--make-clips", type=Path, metavar="DIR",
                    help="write made-up long clips with `say` into DIR and stop")
    ap.add_argument("--join-clips", nargs=2, type=Path, metavar=("SRC", "DST"),
                    help="join the short WAV utterances in SRC into 30 to 60 s clips in DST and "
                         "stop")
    ap.add_argument("--decoding", choices=DECODINGS, default=DEFAULT_DECODING,
                    help="default: Sayso's own decoding, judged by the gap against chance; "
                         "deterministic: greedy, temperature 0, no fallback ladder, judged on "
                         "exact equality")
    ap.add_argument("--languages", default=",".join(LANGUAGES),
                    help="stt.language values to run every clip in: hi, auto, or both (default)")
    ap.add_argument("--repeats", type=int, default=2,
                    help="how many runs of every clip in every language (default 2)")
    ap.add_argument("--today-runs", type=int, default=TODAY_RUNS,
                    help="how many times today's path transcribes a clip in each run (at least "
                         "2; default 3)")
    ap.add_argument("--on-runs", type=int, default=ON_RUNS,
                    help="how many times each run plays the clip with the setting on, each with "
                         "its own key-up (at least 2; default 3)")
    ap.add_argument("--speed", type=_number, default=1.0,
                    help="playback speed of the simulated recording (1.0 = real time)")
    ap.add_argument("--max-stall-ms", type=_number, default=DEFAULT_MAX_STALL_MS,
                    help="the stall floor, in ms; a run may also be twice as late as its "
                         "baseline playback")
    ap.add_argument("--reuse-margin-s", type=_number, default=REUSE_MARGIN_S,
                    help="a final chunk counts as reusable when it settled this many seconds of "
                         "playback before key-up (default 5)")
    ap.add_argument("--min-chunk-share", type=_number, default=MIN_CHUNK_SHARE,
                    help="the share of the reusable chunks that must have been reused, counted "
                         "once for each run with the setting on (default 0.5)")
    ap.add_argument("--spread-margin", type=_number, default=SPREAD_MARGIN,
                    help="default decoding: a set fails only when its mean gap is over this many "
                         "points of character difference (default 1) and a gap that large is "
                         "rare by chance (under 5%% of the shuffles)")
    ap.add_argument("--chunk-on-cpu", action="store_true",
                    help="apply the GPU-only rules (the split at pauses, the English retry) on a "
                         "machine without the GPU; its timings then say nothing about the GPU")
    ap.add_argument("--ggml", type=Path, metavar="FILE",
                    help="the whisper.cpp model file to load as it is (implies "
                         "stt.backend=whispercpp); default: the app's models folder. Never "
                         "downloaded")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="a speech setting, for example stt.whispercpp_model=large-v3-turbo")
    ap.add_argument("--out", type=Path, help="write the full report as JSON here")
    args = ap.parse_args(argv)

    if args.make_clips:
        for path in make_clips(args.make_clips):
            print(path)
        return 0
    if args.join_clips:
        for path in join_clips(*args.join_clips):
            print(path)
        return 0
    if args.reuse_margin_s < 0:
        ap.error("--reuse-margin-s cannot be negative")
    if args.repeats < 1:
        ap.error("--repeats must be 1 or more")
    if args.today_runs < 2:
        ap.error("--today-runs must be 2 or more: today's spread needs two of its runs")
    if args.on_runs < 2:
        ap.error("--on-runs must be 2 or more: the runs with the setting on need a spread of "
                 "their own")
    if args.speed <= 0:
        ap.error("--speed must be above 0")
    if args.max_stall_ms <= 0:
        ap.error("--max-stall-ms must be above 0")
    if args.spread_margin < 0:
        ap.error("--spread-margin cannot be negative")
    if not 0.0 <= args.min_chunk_share <= 1.0:
        ap.error("--min-chunk-share is a share, from 0 to 1")
    if args.ggml is not None and not args.ggml.is_file():
        ap.error(f"--ggml: {args.ggml} is not a file")
    languages = [x.strip() for x in args.languages.split(",") if x.strip()]
    if not languages or any(x not in LANGUAGES for x in languages):
        ap.error("--languages takes hi, auto or both: the background works only where a "
                 "dictation splits")
    folders = [(folder, real) for folder, real in ((args.clips, False), (args.real, True))
               if folder is not None]
    if not folders:
        ap.error("give a folder of clips and/or --real DIR, or --make-clips DIR")
    clips = []
    for folder, real in folders:
        found = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".wav")
        if not found:
            ap.error(f"no .wav files in {folder}")
        clips += [(path, real) for path in found]

    settings: dict = {}
    built = transcriber is None
    if built:
        transcriber, settings = build_transcriber(args.set, decoding=args.decoding,
                                                  ggml=args.ggml)
    if args.chunk_on_cpu:
        gpu_rules_on_cpu(transcriber)
    settings.update(decoding=args.decoding, today_runs=args.today_runs, on_runs=args.on_runs,
                    chunk_on_cpu=args.chunk_on_cpu, speed=args.speed)
    if built:
        print(f"loading the model and warming up: {transcriber.warmup():.1f} s", file=sys.stderr)
        # As the app does before the first dictation: the background starts nothing before it.
        warm_voice_detection(transcriber)

    report = Report(decoding=args.decoding, max_stall_ms=args.max_stall_ms,
                    reuse_margin_s=args.reuse_margin_s, spread_margin=args.spread_margin,
                    min_chunk_share=args.min_chunk_share, settings=settings)
    for path, real in clips:
        audio = load_clip(path)
        for language in languages:
            for repeat in range(1, args.repeats + 1):
                run = run_clip(path.stem, audio, transcriber, language, repeat, real=real,
                               speed=args.speed, max_stall_ms=args.max_stall_ms,
                               reuse_margin_s=args.reuse_margin_s, today_runs=args.today_runs,
                               on_runs=args.on_runs, decoding=args.decoding,
                               decoder_factory=decoder_factory)
                report.runs.append(run)
                print(f"{run.clip} {language} #{repeat}: today {run.today_s} s, live "
                      f"{run.live_s} s, gap {run.gap_pct} (spread {run.spread_pct}%, on spread "
                      f"{run.on_spread_pct}%), reused {[o.reused for o in run.on]} (reusable "
                      f"{run.reusable}){', ' + run.error if run.error else ''}", file=sys.stderr)
    evaluate(report)
    print(format_table(report))
    if args.out:
        args.out.write_text(json.dumps({"summary": report.summary(), "settings": report.settings,
                                        "failures": report.failures, "notes": report.notes,
                                        "runs": [asdict(r) for r in report.runs]}, indent=2),
                            encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
