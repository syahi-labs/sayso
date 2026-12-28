"""Transcribe while talking on a real model: does it run today's decode, and how much sooner?

`stt.transcribe_while_talking` stays off by default until this passes on a real speech model, with
both decodings below, on each backend the setting can run on (see docs/maintainers.md). Never run
it in the test suite: it loads the model.

    uv sync --extra whispercpp --extra smart
    uv run python scripts/live_parity.py --make-clips /tmp/live-clips        # made up, with `say`
    uv run python scripts/live_parity.py --join-clips UTTERANCES /tmp/live-real
    uv run python scripts/live_parity.py --join-clips UTTERANCES /tmp/live-real \\
        --english-first ENGLISH_UTTERANCES          # start in English; the same --real folder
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
  today's than today's are from each other, and the two sides no farther apart than the
  transcripts within each side, beyond what chance explains.

For every clip, every language in `--languages` (`hi` and `auto` by default) and every repeat:

- Today's path: the whole clip is transcribed after key-up (`transcribe`), `--today-runs` times
  (3 by default), timed (`today s` is the median).
- A baseline playback: the clip is played in real time with no background decoder while a ticker
  thread wakes every 5 ms, twice as often as the recorder looks for sound. How late it woke is the
  machine's own noise.
- The new path, `--on-runs` times (3 by default), each a row of the table: the clip is played
  into the background decoder in real time, block by block, as a recording arrives (`--speed 2`
  plays it twice as fast), with the same ticker. Key-up comes at the end of the clip: `finish`
  transcribes the clip with the pieces that match, timed from key-up (`live s`).
- Every transcript is compared with every other, as the edit distance in characters over the
  longer text: today's runs with each other (`spread %`), the runs with the setting on with each
  other (`on spread %`), and each run with the setting on with today's (`on vs today %`: mean and
  nearest). `same as` says which of today's runs a transcript with the setting on equals, field
  for field. `excess` is how much farther the transcripts with the setting on are from today's
  than today's are from each other: the mean difference between a transcript with the setting on
  and one of today's, less the mean difference between two of today's (`on vs today %` less
  `spread %`). `gap` is how much farther apart the two sides are than the transcripts within each
  side: the same mean difference, less the mean difference between two of the same side, either
  side. If the setting changes nothing, both are 0 on average. A change that moves every
  transcript with the setting on the same way raises both; one that moves each its own way
  spreads that side out twice as far as it moves it from today's, which leaves the gap near 0,
  and raises the excess only.
- Every piece the new path took from the background is decoded again on its own and compared with
  the piece used (`re-decode`).
- With `--decoding deterministic` only, a decode right after one stopped part way: the clip's
  first final chunk is decoded, then decoded again with whisper.cpp told to stop part way (its
  abort callback, as the background's decode is stopped at Esc or at a key-up that cannot use
  it), then once more, which must give the first piece (`after abort`). Under sampled decoding a
  third decode can differ from the first with no abort at all, so the check would show nothing.
- What a correct build could have reused, worked out without the code under test (`reusable`):
  the final chunks that whole-pass voice detection finds settled in the clip without its last
  `--reuse-margin-s` seconds of playback (5 by default: a look for finished pieces, the piece's
  language and a decode), once the background has started, and that key-up decodes in Hindi or
  English, as the background does: it finds each piece's language as key-up does (with
  `stt.chunk_language = configured`, the language set). Those key-up decodes in English are
  counted on their own too (`en`). A chunk that settles only near key-up cannot be decoded early,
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
  setting on), at least `--min-chunk-share` (0.5) were (`reused`, with the English ones as
  `en`), with reuse on real speech (`--real`) and with `stt.language = auto`. A piece is rightly
  left unused when key-up detects another language in it, a guard flags it, or it came back
  without text; the runs that used fewer than they could are listed with the reason for each
  reusable chunk they did not use: the app's word for a piece set aside (`other_language`,
  `guard`, `empty`, `boundary_moved`...), or `not_decoded` (the background had not reached it by
  key-up), `timed_out` (key-up waited for its decode until the wait ran out),
  `background_failed`, or `no_reason` when nothing set its piece aside;
- when some run could reuse two or more chunks, some playback reused two or more: a build whose
  reuse stops after the first piece of a dictation fails here, whatever the mix of clips;
- some run could reuse a chunk key-up decodes in English (clips that start in English, from
  `--english-first`), and at least `--min-chunk-share` of those chunks (and one at least) were
  reused: a build that decodes English pieces in another language than key-up fails here, and
  so does a set that shows nothing about English pieces;
- no playback had key-up wait for a background piece and then not use it (`wait ms` says
  `unused`, with the reason): that wait bought nothing. A piece that came back without text
  (`empty`) is the exception, listed in a note: its decode gave nothing, which key-up could not know
  before it waited. Whether key-up had to wait at all is only reported (a note when no playback
  waited): on a fast machine the background may be done with every piece before the key comes
  up, and then this rule was not put to the test. The `-short` clips from `--english-first` are
  made to have key-up wait.

With `--decoding deterministic`, also:

- every transcript with the setting on equals today's field for field, and today's runs gave the
  same transcript every time (`stable`);
- every piece used, decoded again, is the same piece;
- the decode right after a stopped one gave the same piece as before it;
- nothing was sampled (`sampled`, where the backend says) and Sayso's repeat retry never ran.

With `--decoding default`, also:

- the set fails when its mean excess or its mean gap is over `--spread-margin` points (1 by
  default) and a value that large is rare by chance: it comes up in under 2.5% of 9,999
  shuffles, each of which deals every run's transcripts out to the two sides at random, as they
  could fall if the setting changed nothing. Two checks at 2.5% each: with no change, a set fails
  at most one time in 20. Both thresholds are fixed before any run, and the shuffles use a fixed
  seed, so a report always gives the same answer. With three runs a side, a set of one run cannot
  fail (chance deals its transcripts out the real way one time in 20, over 2.5%); in a larger set
  one run that moved far can fail it, when chance has the others lean the same way. `same as`,
  `stable` and `re-decode` are shown, not judged.

The exit status is 0 on a pass, 1 on a fail. A pass of both decodings, on each backend, is what
turning the setting on by default needs, with the tables in the PR that does it.

Measured on the side, not part of the pass: the CPU time of the background's looks for finished
pieces (`plan ms`); the decodes that fell back to sampling (`sampled`: faster-whisper says so per
segment; whisper.cpp does not, and at a beam size above 1 its beam search draws at random in
every decode anyway); and how often Sayso's own repeat retry ran (`retries`, a second decode at a
higher temperature, whisper.cpp backend only). A backend that cannot stop a decode part way
(faster-whisper) runs the stopped decode to the end; the table says so (`not cut`), and the check
after an abort then shows nothing about it. `wait ms` is key-up waiting for the background's work
on a piece (its language, then its decode) whose chunk is one of the final chunks; `unused`
when key-up then did not use the piece, with the reason, which fails the set. On faster-whisper,
key-up's decodes also queue behind a background decode it did not wait for, as the model runs one
call at a time: `live s` includes that wait, `wait ms` does not.

Clips: 16-bit PCM WAV, any rate (resampled to 16 kHz). `--make-clips DIR` writes made-up long
dictations with the macOS `say` command (a Hindi voice when one is installed), with pauses of
different lengths between sentences; on another system, make them on a Mac and copy them over.
Real speech goes in its own folder, given with `--real`: a public set with a licence that allows
commercial use (for example FLEURS Hindi, CC BY 4.0) or your own recordings, joined to 30 to 60 s
with `--join-clips SRC DST`. With `--english-first EN`, `--join-clips` makes clips that start in
English instead: 18 to 24 s of the utterances in EN (FLEURS English, for example), a 2.5 s
pause, then 2 to 8 s of those in SRC, so the English chunk settles in time to be reused. Every
second pair of them ends 0.5 to 2 s into the Hindi instead (`-short`), so key-up comes while the
background is still on the English chunk, also on a Mac's GPU, where it rarely does with the
longer endings. Write them into the `--real` folder, beside the other real clips. Keep real
recordings out of the repository; they are never shipped.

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
piece's language and its decode take longer than the margin, a larger `--reuse-margin-s` (15 to
20 on a CPU) keeps `reusable` honest. On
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
# about 95 ms late. The stalls this check is for last longer: loading the voice detector cold
# held the GIL for about 330 ms, and whisper.cpp's `auto_detect_language` holds it for the mel
# step and an encoder pass.
DEFAULT_MAX_STALL_MS = 100.0
# A run may be this many times as late as its baseline playback before it fails.
BASELINE_FACTOR = 2.0
# A final chunk counts as reusable when it had settled this many seconds of playback before
# key-up: a look for finished pieces (one a second), the piece's language and one decode, with
# room to spare.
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
# Under the default decoding a set is judged twice, by its mean `excess` and by its mean `gap`,
# and fails when either is over this many points of character difference...
SPREAD_MARGIN = 1.0
# ...and a value that large comes up in under half this share of the shuffles (`shuffle_p`): two
# checks at 2.5% each, so with no change a set fails at most this often. Both thresholds are
# fixed before any run, and written in docs/maintainers.md.
SIGNIFICANCE = 0.05
SHUFFLES = 9999
SHUFFLE_SEED = 0
# The share of the reusable chunks (`reusable`, once per run with the setting on) that must have
# been reused.
MIN_CHUNK_SHARE = 0.5
# Why a reusable chunk was not reused, where `sayso.live` has no word for it (it has one for a
# piece decoded early and set aside, such as `other_language`).
NOT_DECODED = "not_decoded"              # the background had not reached it by key-up
TIMED_OUT = "timed_out"                  # key-up waited for its decode until the wait ran out
BACKGROUND_FAILED = "background_failed"  # a background decode raised: the background stopped
NO_REASON = "no_reason"                  # a piece was there and nothing set it aside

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
# Clips that start in English (`--english-first`): an English part, a pause, a Hindi part, each
# part between these lengths in seconds. Within a part the pauses stay under the 1.5 s merge gap,
# so each part is usually one chunk (silence at the ends of the utterances can still split one);
# the pause between them is well past it, so the English speech is in chunks of its own, settled
# as soon as the Hindi starts. Every second pair of clips (`-short`) ends this far into the Hindi
# instead, so key-up comes while the background is still on the English chunk, also on a Mac.
EN_FIRST_EN_S = (18.0, 24.0)
EN_FIRST_HI_S = (2.0, 8.0)
EN_FIRST_SHORT_S = (0.5, 2.0)
EN_FIRST_PAUSES_MS = tuple(ms for ms in PAUSES_MS if ms < 1500)
EN_FIRST_SWITCH_S = 2.5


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
    wait_reason: str = ""          # why the piece key-up waited for was not used (`why_unused`)
    plan_ms_max: int = 0
    plan_ms_total: int = 0
    redecoded: int = 0
    redecode_mismatches: int = 0
    max_stall_ms: float = 0.0      # the ticker's worst lateness during this playback
    late: int = 0                  # and how many of its ticks were late past the floor
    live_chars: int = 0            # never text in the report: its length only
    # The run's reusable chunks (`reusable_chunks`) this playback did not reuse, counted by the
    # reason of each one: a word from `sayso.live` (`other_language`, `boundary_moved`, `guard`,
    # ...) for a piece decoded early and set aside, or one of `NOT_DECODED`, `TIMED_OUT` and
    # `BACKGROUND_FAILED` for a chunk the background never had a piece for.
    missed: dict[str, int] = field(default_factory=dict)
    # The same, for the run's reusable chunks that key-up decodes in English.
    missed_en: dict[str, int] = field(default_factory=dict)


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
    # the setting on (mean), between the two sides (mean), and the run's `excess` and `gap`.
    spread_pct: float = 0.0
    spread_max_pct: float = 0.0
    on_spread_pct: float = 0.0
    on_vs_today_pct: float = 0.0
    excess_pct: float = 0.0
    gap_pct: float = 0.0
    decodes: int = 0               # decodes the run made, every path
    sampled: int | None = None     # of them, decodes that fell back to sampling; None: not shown
    hindi: bool = False            # today's path came out in Hindi
    reusable: int = 0              # final chunks a correct build could reuse (`reusable_chunks`)
    reusable_en: int = 0           # of them, those key-up decodes in English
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
    early, in Hindi or English as key-up decodes it (`reusable_chunks`)."""
    return not run.error and run.reusable >= 1


def reused_reusable(run: Run, o: OnRun) -> int:
    """How many of the run's reusable chunks the playback `o` reused: each counted once, so a
    chunk outside them that it also reused makes up for none of them."""
    return max(0, run.reusable - sum(o.missed.values()))


def chunk_share(runs: list[Run]) -> tuple[int, int]:
    """`(reused, reusable)` chunks over the runs that could reuse: each playback with the setting
    on could have reused its run's `reusable` chunks."""
    could = [r for r in runs if could_reuse(r)]
    return (sum(reused_reusable(r, o) for r in could for o in r.on),
            sum(r.reusable * len(r.on) for r in could))


def reused_english(run: Run, o: OnRun) -> int:
    """How many of the run's reusable chunks that key-up decodes in English the playback `o`
    reused, each counted once."""
    return max(0, run.reusable_en - sum(o.missed_en.values()))


def english_share(runs: list[Run]) -> tuple[int, int]:
    """`(reused, reusable)` of the chunks key-up decodes in English, over the runs that could
    reuse one: each playback with the setting on could have reused its run's `reusable_en`."""
    could = [r for r in runs if could_reuse(r) and r.reusable_en]
    return (sum(reused_english(r, o) for r in could for o in r.on),
            sum(r.reusable_en * len(r.on) for r in could))


def short_of_reusable(runs: list[Run]) -> list[tuple[Run, int, OnRun]]:
    """The playbacks with the setting on that left some of their run's reusable chunks unused,
    with their run and number (from 1)."""
    return [(r, i, o) for r in runs if could_reuse(r) for i, o in enumerate(r.on, 1)
            if o.missed]


def why_short(o: OnRun, missed: dict[str, int] | None = None) -> str:
    """Why the playback `o` left reusable chunks unused (`missed`: its English ones only), chunk
    by chunk: for example "1 not_decoded, 1 other_language"."""
    missed = o.missed if missed is None else missed
    return ", ".join(f"{n} {why}" for why, n in sorted(missed.items())) or "nothing missed"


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
        reused_en, reusable_en = english_share(ok)
        chance = gap_check(ok, shuffle=self.decoding != DETERMINISTIC)

        def median(values):
            return round(statistics.median(values), 2) if values else None

        def mean(values):
            return round(statistics.fmean(values), 2) if values else None

        retries = [r.retries for r in ok if r.retries is not None]
        sampled = [r.sampled for r in ok if r.sampled is not None]
        return {
            "decoding": self.decoding,
            "check": "exact" if self.decoding == DETERMINISTIC else "chance",
            "runs": len(self.runs),
            "setting_on_runs": len(ons),
            "errors": sum(1 for r in self.runs if r.error),
            "failed": sum(1 for o in ons if o.failed),
            "identical": sum(1 for o in ons if o.same_as),
            "baseline_unstable": sum(1 for r in ok if not r.baseline_stable),
            "spread_pct": mean([r.spread_pct for r in ok]),
            "on_spread_pct": mean([r.on_spread_pct for r in ok]),
            "on_vs_today_pct": mean([r.on_vs_today_pct for r in ok]),
            "excess_pct": round(chance.excess, 2) if chance else None,
            "excess_p": None if chance is None or chance.excess_p is None
            else round(chance.excess_p, 4),
            "gap_pct": round(chance.gap, 2) if chance else None,
            "gap_p": None if chance is None or chance.gap_p is None else round(chance.gap_p, 4),
            "spread_margin": self.spread_margin,
            "significance": SIGNIFICANCE,      # for the two checks together: half each
            "shuffles": SHUFFLES,
            "decodes": sum(r.decodes for r in ok),
            "sampled": sum(sampled) if sampled else None,
            "reuse_margin_s": self.reuse_margin_s,
            "reusable_runs": len(could),
            "reusable_chunks": reusable,
            "reused_chunks": reused,
            "reused_chunk_share": round(reused / reusable, 3) if reusable else None,
            "min_chunk_share": self.min_chunk_share,
            "reusable_en_chunks": reusable_en,
            "reused_en_chunks": reused_en,
            # Playbacks whose key-up waited for a background piece, and of them, those that then
            # did not use it.
            "waits": sum(1 for o in ons if o.wait_ms or o.wait_unused),
            "unused_waits": sum(1 for o in ons if o.wait_unused),
            # Reusable chunks left unused, by reason: words only, never a measured number.
            "short_where_reusable": {why: sum(o.missed.get(why, 0) for *_, o in short)
                                     for why in sorted({w for *_, o in short for w in o.missed})},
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


def _utterances_in(src: Path) -> list[np.ndarray]:
    """The 16-bit PCM WAV utterances in `src`, in name order; one that cannot be read is
    skipped, and said why."""
    found = []
    for path in sorted(p for p in src.iterdir() if p.suffix.lower() == ".wav"):
        try:
            utterance = load_clip(path)
        except (ValueError, EOFError, wave.Error) as e:
            print(f"skipped {path.name}: {e}", file=sys.stderr)
            continue
        if len(utterance):
            found.append(utterance)
    return found


def _part(pool: list[np.ndarray], lo_s: float, hi_s: float, rng, pauses) -> list | None:
    """Utterances taken out of `pool`, in order, with the next of `pauses` (in ms) between two, to
    a length drawn between `lo_s` and `hi_s` seconds: utterances and pauses taking turns. One
    that would run past `hi_s` stays in the pool for a later part, and the next one that fits is
    taken instead. None when the pool cannot make `lo_s` seconds."""
    target = rng.uniform(lo_s, hi_s) * SR
    parts: list[np.ndarray] = []
    n = 0
    while n < target:
        pause = int(next(pauses) * SR / 1000) if parts else 0
        fits = next((i for i, u in enumerate(pool) if n + pause + len(u) <= hi_s * SR), None)
        if fits is None:
            break
        if parts:
            parts.append(np.zeros(pause, dtype=np.float32))
        parts.append(pool.pop(fits))
        n += pause + len(parts[-1])
    return parts if n >= lo_s * SR else None


def join_english_first(english: Path, hindi: Path, dst: Path, *, seed: int = 0,
                       snr_db: float = NOISE_SNR_DB) -> list[Path]:
    """Clips that start in English, for the checks on English pieces: 18 to 24 s of the
    utterances in `english`, a 2.5 s pause, then 2 to 8 s of those in `hindi` (16-bit PCM WAV
    files, each folder taken in name order), with short pauses within each part, so each part is
    usually one chunk, and white noise `snr_db` under the speech on every second clip. Every
    second pair of clips (3 and 4, 7 and 8...: `-short`) is cut 0.5 to 2 s into the Hindi, so
    key-up comes while the background is still on the English chunk. Written to `dst` until
    either language runs out. Returns the paths written."""
    rng = np.random.default_rng(seed)
    en, hi = _utterances_in(english), _utterances_in(hindi)
    pauses = itertools.cycle(EN_FIRST_PAUSES_MS)
    switch = np.zeros(int(EN_FIRST_SWITCH_S * SR), dtype=np.float32)
    dst.mkdir(parents=True, exist_ok=True)
    written = []
    while True:
        first = _part(en, *EN_FIRST_EN_S, rng, pauses)
        then = _part(hi, *EN_FIRST_HI_S, rng, pauses) if first is not None else None
        if then is None:
            return written
        audio = np.concatenate([*first, switch, *then])
        i = len(written) + 1
        short = (i - 1) // 2 % 2 == 1
        if short:
            hindi_s = rng.uniform(*EN_FIRST_SHORT_S)
            audio = audio[:sum(len(a) for a in first) + len(switch) + int(hindi_s * SR)]
        noisy = i % 2 == 0
        if noisy:
            speech = np.concatenate(first[::2] + then[::2]).astype(np.float64)
            level = float(np.sqrt(np.mean(speech ** 2))) / 10 ** (snr_db / 20)
            audio = audio + (rng.standard_normal(len(audio)) * level).astype(np.float32)
        path = dst / f"en-first-{i:02d}{'-short' if short else ''}{'-noise' if noisy else ''}.wav"
        write_clip(path, audio)
        written.append(path)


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


def _pairs(diffs: list[list[float]], side: set[int]) -> tuple[list, list, list]:
    """The differences between a transcript in `side` and one outside it, between two in it, and
    between two outside it."""
    between, inside, outside = [], [], []
    for i in range(len(diffs)):
        for j in range(i + 1, len(diffs)):
            if (i in side) != (j in side):
                between.append(diffs[i][j])
            else:
                (inside if i in side else outside).append(diffs[i][j])
    return between, inside, outside


def excess(diffs: list[list[float]], side: set[int]) -> float:
    """How much farther the transcripts in `side` are from the others than the others are from
    each other: the mean difference between a transcript in `side` and one outside it, less the
    mean difference between two outside it. With `side` the runs with the setting on: `on vs
    today %` less today's `spread %`. 0 on average when both sides are draws of the same decode;
    above 0 when the setting moved its transcripts, the same way each time or each its own way."""
    between, _, outside = _pairs(diffs, side)
    return statistics.fmean(between) - statistics.fmean(outside)


def gap(diffs: list[list[float]], side: set[int]) -> float:
    """How much farther apart two sides of a run's transcripts are than the transcripts within
    each side: the mean difference between a transcript in `side` and one outside it, less the
    mean difference between two on the same side. 0 on average when both sides are draws of the
    same decode; above 0 when one side has moved the same way each time. A change that moves each
    transcript its own way spreads that side out twice as far as it moves it from the other, so
    the gap does not see it: `excess` does."""
    between, inside, outside = _pairs(diffs, side)
    return statistics.fmean(between) - statistics.fmean(inside + outside)


def gaps(diffs: list[list[float]], on_runs: int,
         statistic: Callable[[list[list[float]], set[int]], float] = gap) -> list[float]:
    """`statistic` (`gap` or `excess`) of a run for every way of picking `on_runs` of its
    transcripts as the side with the setting on: the real pick (the last `on_runs`) first."""
    n = len(diffs)
    real = tuple(range(n - on_runs, n))
    picks = [real] + [c for c in itertools.combinations(range(n), on_runs) if c != real]
    return [statistic(diffs, set(c)) for c in picks]


def shuffle_p(tables: list[list[float]], *, shuffles: int = SHUFFLES,
              seed: int = SHUFFLE_SEED) -> float:
    """How often a mean at least as large as the real one comes up when every run's transcripts
    are dealt out to the two sides at random, as they could fall if the setting changed nothing.
    `tables` holds the `gaps` of each run (of `excess` or of `gap`), the real pick first. A Monte
    Carlo p-value, (1 + as large) / (1 + shuffles), with a fixed seed, so the same report always
    gives the same answer, and the same shuffles for both statistics."""
    rng = np.random.default_rng(seed)
    real = statistics.fmean(table[0] for table in tables)
    total = np.zeros(shuffles)
    for table in tables:
        total += np.asarray(table)[rng.integers(0, len(table), size=shuffles)]
    as_large = int(np.count_nonzero(total / len(tables) >= real - 1e-9))
    return (1 + as_large) / (1 + shuffles)


@dataclass(frozen=True)
class GapCheck:
    """The set's mean `excess` and mean `gap`, each with its `shuffle_p` (None when not
    shuffled)."""
    excess: float
    excess_p: float | None
    gap: float
    gap_p: float | None


def gap_check(runs: list[Run], *, shuffle: bool = True) -> GapCheck | None:
    """The mean `excess` and mean `gap` over the runs without an error, each with its
    `shuffle_p` (both from the same shuffles; None when `shuffle` is off). None when no run has
    transcripts to compare."""
    rows = [r for r in runs if not r.error and r.on and r.diffs]
    if not rows:
        return None
    found = []
    for statistic in (excess, gap):
        tables = [gaps(r.diffs, len(r.on), statistic) for r in rows]
        found += [statistics.fmean(t[0] for t in tables), shuffle_p(tables) if shuffle else None]
    return GapCheck(*found)


def redecode(transcriber, audio: np.ndarray, used: list, prompt: str) -> tuple[int, int]:
    """Decode each piece the new path took from the background again, on its own, and count the
    ones that come out different. Returns `(decoded, different)`."""
    different = 0
    for chunk, language, piece in used:
        again = transcriber.decode_piece(audio[chunk.start:chunk.end], language, prompt)
        different += again != piece
    return len(used), different


def reusable_chunks(transcriber, audio: np.ndarray, language: str, final: list, *,
                    margin_s: float, start_after_s: float) -> list:
    """The clip's final chunks (`final`, key-up's split) a correct build could have taken from
    the background, worked out without the code under test, each with the language key-up
    decodes it in: `(chunk, language)`. Those that whole-pass voice detection (`settled_chunks`)
    finds settled in the clip without its last `margin_s` seconds, when the background had
    started by then (`start_after_s` into the recording), and that key-up decodes in Hindi or
    English (`piece_language`): the background finds a piece's language as key-up does. A
    chunk key-up leaves to the model's own pick (`stt.chunk_language = configured` with
    `stt.language = auto`) is never decoded early."""
    from sayso.stt.chunking import settled_chunks

    cut = len(audio) - int(margin_s * SR)
    if cut <= 0 or cut < start_after_s * SR:
        return []
    keys = set(final)
    early = [c for c in settled_chunks(audio[:cut], SR) if c in keys]
    found = [(c, transcriber.piece_language(audio[c.start:c.end], language)) for c in early]
    return [(c, lang) for c, lang in found if lang in ("hi", "en")]


def watch_cache(cache) -> dict:
    """Read off, as key-up ends, what one take's piece cache did chunk by chunk: the chunks the
    background had a piece for (`decoded`), those the last pass took from it (`used`), why each
    piece set aside was (`reasons`), and why all of them were, if they were (`dropped`). Wraps
    the cache's own methods on this one instance: the benchmark's view, which the app never
    keeps."""
    seen: dict = {"decoded": set(), "used": set(), "reasons": {}, "dropped": "", "read": False}
    set_aside, drop_all, clear = cache._set_aside, cache.drop_all, cache.clear

    def set_aside_(key, reason):
        seen["reasons"].setdefault(key, reason)
        set_aside(key, reason)

    def drop_all_(reason):
        seen["dropped"] = seen["dropped"] or reason
        drop_all(reason)

    def clear_():
        if not seen["read"]:     # key-up's own clear, just before the pieces go
            seen["read"] = True
            seen["decoded"] = set(cache.background)
            seen["used"] = {(c.start, c.end) for c, _, from_background in cache.final
                            if from_background}
        clear()

    cache._set_aside, cache.drop_all, cache.clear = set_aside_, drop_all_, clear_
    return seen


def why_unused(key: tuple[int, int], seen: dict, *, waited, failed: bool) -> str:
    """Why the last pass did not take the chunk `key` (start, end) from the background: the word
    its piece was set aside with (or all pieces were); else, as the background had no piece with
    its bounds, `boundary_moved` when it had one overlapping it, `BACKGROUND_FAILED` when a
    background decode raised, `TIMED_OUT` when key-up waited for its decode (`waited`) until the
    wait ran out, and `NOT_DECODED` when the background had not reached it."""
    from sayso.live import BOUNDARY_MOVED

    start, end = key
    if key in seen["decoded"]:
        return seen["reasons"].get(key) or seen["dropped"] or NO_REASON
    if any(a < end and start < b for a, b in seen["decoded"]):
        return BOUNDARY_MOVED
    if failed:
        return BACKGROUND_FAILED
    if key == waited:
        return TIMED_OUT
    return NOT_DECODED


def missed_chunks(reusable: list, seen: dict, *, waited, failed: bool) -> dict[str, int]:
    """Why each chunk of `reusable` that the last pass did not take from the background was not
    (`why_unused`), counted by reason."""
    missed: dict[str, int] = {}
    for c in reusable:
        key = (c.start, c.end)
        if key in seen["used"]:
            continue
        why = why_unused(key, seen, waited=waited, failed=failed)
        missed[why] = missed.get(why, 0) + 1
    return missed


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
               sleep: Callable[[float], None], late_after_s: float, prompt: str,
               reusable: list = ()):
    """One run with the setting on: the clip played into the background decoder in real time
    (times `speed`) with the ticker running, then key-up. Returns `(transcript, OnRun)`; the
    differences from today's runs are filled in by `run_clip`. `reusable`: the run's reusable
    chunks, `(chunk, language)`, to say why each one not reused was not (`OnRun.missed`, and
    `OnRun.missed_en` for those key-up decodes in English)."""
    playback = Playback(audio, speed, sleep)
    take = decoder.begin(playback.blocks_since, language)
    if take is None:
        raise RuntimeError("the background decoder would not start: the model is not on the GPU "
                           "(see --chunk-on-cpu), the language never splits, or the backend "
                           "cannot decode pieces")
    used: list = []
    cache = getattr(take, "cache", None)
    seen = None
    if cache is not None:
        cache.on_reuse = lambda chunk, chunk_language, piece: used.append(
            (chunk, chunk_language, piece))
        seen = watch_cache(cache)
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
    chunks = [c for c, _ in reusable]
    english = [c for c, lang in reusable if lang == "en"]
    if seen is not None and seen["read"]:
        waited = getattr(take, "waited", None)
        on.missed = missed_chunks(chunks, seen, waited=waited, failed=stats.failed)
        on.missed_en = missed_chunks(english, seen, waited=waited, failed=stats.failed)
        if stats.wait_unused and waited is not None:
            on.wait_reason = why_unused(waited, seen, waited=waited, failed=stats.failed)
    elif stats.reused < len(chunks):     # a decoder that keeps no pieces cache: counts only
        on.missed = {NO_REASON: len(chunks) - stats.reused}
        if english:
            on.missed_en = {NO_REASON: min(len(english), len(chunks) - stats.reused)}
    if stats.wait_unused and not on.wait_reason:
        on.wait_reason = NO_REASON
    on.redecoded, on.redecode_mismatches = redecode(transcriber, audio, used, prompt)
    return got, on


def run_clip(name: str, audio: np.ndarray, transcriber, language: str, repeat: int, *,
             real: bool = False, speed: float = 1.0, sleep: Callable[[float], None] = time.sleep,
             max_stall_ms: float = DEFAULT_MAX_STALL_MS, reuse_margin_s: float = REUSE_MARGIN_S,
             today_runs: int = TODAY_RUNS, on_runs: int = ON_RUNS,
             decoding: str = DEFAULT_DECODING, decoder_factory: Callable | None = None) -> Run:
    """Today's path `today_runs` times, a baseline playback, then `on_runs` runs with the setting
    on, each with its own playback and key-up. `main` asks for two of each at least; a single
    run with the setting on is allowed here, for a quick look (its `excess` and `gap` are then
    the same: there is no spread of the runs with the setting on to weigh, only today's)."""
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
            reusable = reusable_chunks(
                transcriber, audio, language, final, margin_s=reuse_margin_s * speed,
                start_after_s=getattr(decoder, "start_after_s", CHUNK_THRESHOLD_S))
            run.reusable = len(reusable)
            run.reusable_en = sum(1 for _, lang in reusable if lang == "en")

            with Ticker(late_after_s) as ticker:
                Playback(audio, speed, sleep).play()
            run.baseline_stall_ms, run.baseline_late = round(ticker.worst * 1000, 1), ticker.late

            ons = []
            for _ in range(on_runs):
                got, on = setting_on(decoder, audio, transcriber, language, speed=speed,
                                     sleep=sleep, late_after_s=late_after_s, prompt=prompt,
                                     reusable=reusable)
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
                # the first with no abort at all. In the language the background decodes the
                # chunk in, as the decodes it stops are.
                first = audio[final[0].start:final[0].end]
                run.abort_cut, run.abort_mismatches = abort_check(
                    transcriber, audio, final[0],
                    transcriber.live_piece_language(first, language), prompt)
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
    """The run's spreads, each run with the setting on against today's, and the run's `excess`
    and `gap`, from `run.diffs` (today's runs first, then the runs with the setting on)."""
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
    on_side = set(range(t, n))
    run.excess_pct = round(excess(d, on_side), 2)
    run.gap_pct = round(gap(d, on_side), 2)


def stalled(run: Run, on: OnRun, floor_ms: float) -> bool:
    """True when the ticker was held up during `on`'s playback more than the machine alone
    explains: later than the floor and than twice the baseline playback's worst, or late past the
    floor on at least two more ticks than in the baseline."""
    allowed = max(floor_ms, BASELINE_FACTOR * run.baseline_stall_ms)
    return on.max_stall_ms > allowed or on.late > run.baseline_late + 1


def _names(rows) -> str:
    return ", ".join(f"{r.clip} {r.language} #{r.repeat}" for r in rows)


def _shortfall(short: list[tuple[Run, int, OnRun]]) -> str:
    """Each short playback, its reused share of the reusable chunks, and why the rest were not
    reused; a wait that ran out with its length, here only (the summary counts words)."""
    return ", ".join(
        f"{r.clip} {r.language} #{r.repeat} on {i}: {reused_reusable(r, o)} of {r.reusable} "
        f"({why_short(o)}{f' after a {o.wait_ms} ms wait' if TIMED_OUT in o.missed else ''})"
        for r, i, o in short)


def _shortfall_en(runs: list[Run]) -> str:
    """The playbacks that left English chunks unused that they could have reused, as
    `_shortfall` lists them."""
    return ", ".join(
        f"{r.clip} {r.language} #{r.repeat} on {i}: {reused_english(r, o)} of {r.reusable_en} "
        f"({why_short(o, o.missed_en)})"
        for r in runs if could_reuse(r) and r.reusable_en
        for i, o in enumerate(r.on, 1) if o.missed_en)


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
        for name, value, p, what in (
                ("excess", found.excess, found.excess_p,
                 ("the transcripts with the setting on are farther from today's than today's are "
                  "from each other")),
                ("gap", found.gap, found.gap_p,
                 ("the transcripts with the setting on and today's are farther apart than the "
                  "transcripts within each side"))):
            if value > report.spread_margin and p < SIGNIFICANCE / 2:
                failures.append(
                    f"{what}, by more than chance explains: a mean {name} of {value:.2f} points, "
                    f"over the {report.spread_margin:g}-point margin (--spread-margin), came up "
                    f"as large in only {p:.2%} of {SHUFFLES} shuffles of the transcripts between "
                    f"the two sides, under {SIGNIFICANCE / 2:.1%}")
    count([r for r in ok if any(stalled(r, o, report.max_stall_ms) for o in r.on)],
          "held up a thread that needs the GIL more than the machine alone does: something the "
          "background thread calls keeps the GIL, and would stall the audio callback")
    share_failed = False
    if not could:
        failures.append(
            f"no run had a chunk that settled {report.reuse_margin_s:g} s of playback before "
            "key-up: the set shows nothing about reuse (use longer clips with longer pauses)")
    else:
        reused, reusable = chunk_share(ok)
        if reused < report.min_chunk_share * reusable - 1e-9:
            share_failed = True
            failures.append(
                f"{reused} of the {reusable} chunks that could have been reused were used, under "
                f"the {report.min_chunk_share:g} share required (--min-chunk-share); runs that "
                f"used fewer than they could: {_shortfall(short)}")
        # English pieces on their own: a build that decodes them in another language than key-up
        # can pass the share above on the Hindi ones alone, and a set without them shows nothing
        # about them (issue 39).
        reused_en, reusable_en = english_share(ok)
        if not reusable_en:
            failures.append(
                "no run could reuse a chunk key-up decodes in English (one settled "
                f"{report.reuse_margin_s:g} s of playback before key-up, --reuse-margin-s), so "
                "the set shows nothing about English pieces: add clips that start in English "
                "(--join-clips SRC DST --english-first EN) to the --real folder")
        elif reused_en < max(1.0, report.min_chunk_share * reusable_en) - 1e-9:
            failures.append(
                f"{reused_en} of the {reusable_en} English chunks that could have been reused were "
                f"reused, under the {report.min_chunk_share:g} share required (--min-chunk-share) "
                f"or none at all; runs that reused fewer than they could: {_shortfall_en(ok)}")
        # Whatever the mix of clips: a build that stops after one piece a dictation reuses at
        # most one chunk on every playback.
        two = [r for r in could if r.reusable >= 2]
        if two and not any(o.reused >= 2 for r in could for o in r.on):
            failures.append(
                f"no playback reused more than one chunk, though {len(two)} run(s) could reuse "
                f"two or more: reuse stops after the first piece ({_names(two)})")
        did = [r for r in could if any(o.reused for o in r.on)]
        if not any(r.real for r in ok):
            failures.append("no run was on real speech: give a folder of real clips with --real")
        elif not any(r.real for r in did):
            failures.append("no run on real speech used a background piece")
        if not any(r.language == "auto" for r in did):
            failures.append("no run with stt.language = auto used a background piece: keep auto "
                            "in --languages")
    from sayso.live import EMPTY

    waits = [(r, i, o) for r in ok for i, o in enumerate(r.on, 1) if o.wait_unused]
    # A piece that came back without text: its decode gave nothing, which key-up could not know.
    no_text = [(r, i, o) for r, i, o in waits if o.wait_reason == EMPTY]
    lost = [(r, i, o) for r, i, o in waits if o.wait_reason != EMPTY]
    if lost:
        failures.append(
            f"{len(lost)} playback(s) waited at key-up for a background piece and then did not "
            "use it: " + ", ".join(f"{r.clip} {r.language} #{r.repeat} on {i}: {o.wait_ms} ms "
                                   f"({o.wait_reason or NO_REASON})" for r, i, o in lost))
    report.failures = failures
    report.passed = not failures
    notes = []
    if exact:
        notes.append("decoding: deterministic (greedy, temperature 0, no fallback ladder); "
                     "judged on exact equality")
    else:
        notes.append(
            "decoding: default (as Sayso ships); judged by how far the transcripts with the "
            "setting on are from today's, against chance"
            + (f" (a mean excess of {found.excess:.2f} points, as large in "
               f"{found.excess_p:.2%} of {SHUFFLES} shuffles; a mean gap of {found.gap:.2f} "
               f"points, as large in {found.gap_p:.2%})" if found else "")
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
    if short and not share_failed:
        notes.append(f"{len(short)} run(s) with the setting on used fewer chunks than they "
                     f"could, within the share allowed: {_shortfall(short)}")
    if no_text:
        notes.append(
            f"{len(no_text)} playback(s) waited at key-up for a background piece that came "
            "back without text and decoded its chunk again: " + ", ".join(
                f"{r.clip} {r.language} #{r.repeat} on {i}: {o.wait_ms} ms"
                for r, i, o in no_text))
    ons = [o for r in ok for o in r.on]
    if ons and not any(o.wait_ms or o.wait_unused for o in ons):
        notes.append("no playback made key-up wait for a background piece, so the rule against "
                     "an unused wait was not put to the test: the background was done with every "
                     "piece it could use before the key came up")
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
    spreads, `excess` and `gap`, the baseline playback) repeat on each of the run's rows."""
    exact = report.decoding == DETERMINISTIC
    head = ("clip", "lang", "real", "s", "on", "today s", "live s", "same as", "stable",
            "spread %", "on spread %", "on vs today %", "excess", "gap", "sampled", "chunks",
            "reusable", "reused", "missed", "decoded", "bg", "fallback", "failed", "wait ms",
            "plan ms max/total", "re-decode", "after abort", "retries", "base stall ms",
            "stall ms")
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
        reusable = f"{r.reusable}{f' ({r.reusable_en} en)' if r.reusable_en else ''}"
        for i, o in enumerate(r.on, 1):
            wait = (f"{o.wait_ms}"
                    f"{f' unused ({o.wait_reason or NO_REASON})' if o.wait_unused else ''}")
            reused = f"{o.reused}{f' ({reused_english(r, o)} en)' if r.reusable_en else ''}"
            redo = f"{o.redecoded - o.redecode_mismatches}/{o.redecoded} same"
            lines.append(
                f"{lead} | {i}/{len(r.on)} | {r.today_s} | {o.live_s} | "
                f"{_same_as(o, r.today_runs, exact)} | {stable} | "
                f"{r.spread_pct} (max {r.spread_max_pct}) | {r.on_spread_pct} | "
                f"{o.on_vs_today_pct} (nearest {o.on_vs_nearest_pct}) | {r.excess_pct} | "
                f"{r.gap_pct} | {sampled} | {o.chunks} | {reusable} | {reused} | "
                f"{why_short(o) if o.missed else '-'} | {o.decoded} | "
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
        def pct(p):
            return "-" if p is None else f"{p:.2%}"

        check = (f"decoding default, against chance: excess {s['excess_pct']} points, as large "
                 f"in {pct(s['excess_p'])}, and gap {s['gap_pct']} points, as large in "
                 f"{pct(s['gap_p'])}, of {SHUFFLES} shuffles (on vs today "
                 f"{s['on_vs_today_pct']}%, today vs today {s['spread_pct']}%, on vs on "
                 f"{s['on_spread_pct']}%; either fails over {report.spread_margin:g} points and "
                 f"under {SIGNIFICANCE / 2:.1%}), same as one of today's {s['identical']}/{ons}, "
                 f"stable {done - s['baseline_unstable']}/{done}")
    share = s["reused_chunk_share"]
    lines.append("")
    lines.append(
        f"{check}; reused {s['reused_chunks']} of {s['reusable_chunks']} reusable chunks "
        f"({'-' if share is None else share}, at least {report.min_chunk_share:g}; runs that "
        f"could reuse: real {s['real_reusable_runs']}, auto {s['auto_reusable_runs']}; margin "
        f"{report.reuse_margin_s:g} s; English {s['reused_en_chunks']} of "
        f"{s['reusable_en_chunks']}), unused waits {s['unused_waits']} of {s['waits']}, "
        f"median today {s['median_today_s']} s, median live "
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
    off (nothing is over a nan margin)."""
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
    ap.add_argument("--english-first", type=Path, metavar="EN",
                    help="with --join-clips: make clips that start in English instead, 18 to 24 "
                         "s of the WAV utterances in EN, a pause, then 2 to 8 s of those in SRC")
    ap.add_argument("--decoding", choices=DECODINGS, default=DEFAULT_DECODING,
                    help="default: Sayso's own decoding, judged against chance (the excess "
                         "and the gap); "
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
                    help="default decoding: a set fails only when its mean excess or its mean "
                         "gap is over this many points of character difference (default 1) and "
                         "a value that large is rare by chance (under 2.5%% of the shuffles)")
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
    if args.english_first is not None and not args.join_clips:
        ap.error("--english-first goes with --join-clips")
    if args.join_clips:
        src, dst = args.join_clips
        made = (join_english_first(args.english_first, src, dst) if args.english_first is not None
                else join_clips(src, dst))
        for path in made:
            print(path)
        if not made:
            print("made no clip: " + (
                f"{args.english_first} needs {EN_FIRST_EN_S[0]:g} s of English utterances and "
                f"{src} {EN_FIRST_HI_S[0]:g} s of Hindi ones for a clip, each utterance short "
                f"enough for its part (at most {EN_FIRST_EN_S[1]:g} s and {EN_FIRST_HI_S[1]:g} s)"
                if args.english_first is not None
                else f"{src} has too few readable utterances for a clip of {JOIN_MIN_S:g} s"),
                  file=sys.stderr)
            return 1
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
                      f"{run.live_s} s, excess {run.excess_pct}, gap {run.gap_pct} (spread "
                      f"{run.spread_pct}%, on spread "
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
