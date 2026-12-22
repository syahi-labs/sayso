"""Transcribe while talking: same text as today, and how much sooner, on a real model.

`stt.transcribe_while_talking` stays off until this passes on a Mac with the real speech model
(see docs/maintainers.md). Never run it in the test suite: it loads the model.

    uv sync --extra whispercpp
    uv run python scripts/live_parity.py --make-clips /tmp/live-clips        # made up, with `say`
    uv run python scripts/live_parity.py --join-clips UTTERANCES /tmp/live-real
    uv run python scripts/live_parity.py /tmp/live-clips --real /tmp/live-real \\
        --out /tmp/live-parity.json

For every clip, every language in `--languages` (`hi` and `auto` by default) and every repeat:

- Today's path: the whole clip is transcribed after key-up (`transcribe`), timed. Then once more:
  if the model does not give the same transcript twice, no reuse can be exact (`stable`).
- A baseline playback: the clip is played in real time with no background decoder while a ticker
  thread wakes every 5 ms, as the audio callback would. How late it woke is the machine's own
  noise.
- The new path: the clip is played into the background decoder in real time, block by block, as
  a recording arrives (`--speed 2` plays it twice as fast), with the same ticker. Key-up comes at
  the end of the clip: `finish` transcribes the clip with the pieces that match, timed from
  key-up.
- Every piece the new path took from the background is then decoded again on its own and
  compared with the piece used (`re-decode`).
- A decode right after one stopped part way: the clip's first final chunk is decoded, then
  decoded again with whisper.cpp told to stop part way (its abort callback, as the background's
  decode is stopped at Esc or at a key-up that cannot use it), then decoded once more, which
  must give the first piece (`after abort`).
- What a correct build could have reused, worked out without the code under test (`reusable`):
  the final chunks that whole-pass voice detection finds settled in the clip without its last
  `--reuse-margin-s` seconds of playback (5 by default: a look for finished pieces and a
  decode), once the background has started, and that key-up decodes in the language the
  background decodes in (Hindi). A chunk that settles only near key-up cannot be decoded early,
  for example the first of two when the pause between them is under 1.5 s and the speech runs
  to the end.

Times are speech-to-text only. Clean-up and the paste are the same code on both paths.

Pass, all of:

- no errors, and on every run the new path's transcript equals today's, field for field;
- today's path gave the same transcript twice on every run;
- every piece used, decoded again, is the same piece;
- on every run, the decode right after a stopped one gave the same piece as before it;
- on every run the ticker's worst lateness is at most the larger of `--max-stall-ms` (100 by
  default) and twice the baseline playback's, and it was late by more than `--max-stall-ms` at
  most once more often than in the baseline;
- every run that could reuse a piece (`reusable` 1 or more) used at least one background
  piece. There must be at least one such run, at least one on real speech (`--real`) and at
  least one with `stt.language = auto`.

The exit status is 0 on a pass, 1 on a fail. A pass is what turning the setting on by default
needs, with the table in the PR that does it.

Measured on the side, not part of the pass: the CPU time of the background's looks for finished
pieces (`plan ms`), and how often Sayso's own repeat retry ran (`retries`, a second decode at
a higher temperature, whisper.cpp backend only). whisper.cpp's own temperature fallback inside
one decode (`temperature_inc`) is not visible from Python and is not measured. A backend that
cannot stop a decode part way (faster-whisper) runs the stopped decode to the end; the table
says so (`not cut`), and the check after an abort then shows nothing about it.

Clips: 16-bit PCM WAV, any rate (resampled to 16 kHz). `--make-clips DIR` writes made-up long
dictations with the macOS `say` command (a Hindi voice when one is installed), with pauses of
different lengths between sentences. Real speech goes in its own folder, given with `--real`:
a public set with a licence that allows commercial use (for example FLEURS Hindi, CC BY 4.0) or
your own recordings, joined to 30 to 60 s with `--join-clips SRC DST`. Keep real recordings out
of the repository; they are never shipped.

The speech settings are Sayso's defaults plus `--set key=value`, parsed as `sayso --set` parses
them (for example `--set stt.whispercpp_model=large-v3-turbo`). The real config file and
vocabulary are not read. The report holds no text: lengths, counts and timings only.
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
    language: str
    repeat: int
    seconds: float
    real: bool = False
    today_s: float = 0.0
    live_s: float = 0.0
    identical: bool = False
    baseline_stable: bool = True
    hindi: bool = False            # today's path came out in Hindi
    chunks: int = 0                # chunks today's path split the clip into (0: not split)
    reusable: int = 0              # final chunks a correct build could reuse (`reusable_chunks`)
    reused: int = 0
    decoded: int = 0
    background: int = 0
    fallback: str = ""
    wait_ms: int = 0
    wait_unused: bool = False
    plan_ms_max: int = 0
    plan_ms_total: int = 0
    redecoded: int = 0
    redecode_mismatches: int = 0
    # The check after an abort (`abort_check`): whether the decode told to stop really stopped
    # part way (None: not run), and 1 when the decode after it gave another piece.
    abort_cut: bool | None = None
    abort_mismatches: int = 0
    retries: int | None = None     # Sayso's own repeat retries; None: not measured
    baseline_stall_ms: float = 0.0
    baseline_late: int = 0
    max_stall_ms: float = 0.0
    late: int = 0
    error: str = ""
    # Never text in the report: only whether it matched, and the lengths for a quick look.
    today_chars: int = 0
    live_chars: int = 0


def must_reuse(run: Run) -> bool:
    """A run that could reuse: at least one of its final chunks settled in time to be decoded
    early, in the language the background decodes in (`reusable_chunks`)."""
    return not run.error and run.reusable >= 1


@dataclass
class Report:
    runs: list[Run] = field(default_factory=list)
    max_stall_ms: float = DEFAULT_MAX_STALL_MS
    reuse_margin_s: float = REUSE_MARGIN_S
    passed: bool = False
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        ok = [r for r in self.runs if not r.error]
        could = [r for r in ok if must_reuse(r)]
        checked = [r for r in ok if r.abort_cut is not None]

        def median(values):
            return round(statistics.median(values), 2) if values else None

        retries = [r.retries for r in ok if r.retries is not None]
        return {
            "runs": len(self.runs),
            "errors": sum(1 for r in self.runs if r.error),
            "identical": sum(1 for r in ok if r.identical),
            "baseline_unstable": sum(1 for r in ok if not r.baseline_stable),
            "reuse_margin_s": self.reuse_margin_s,
            "reusable_runs": len(could),
            "reusable_runs_with_reuse": sum(1 for r in could if r.reused),
            "real_reusable_runs": sum(1 for r in could if r.real),
            "auto_reusable_runs": sum(1 for r in could if r.language == "auto"),
            "median_today_s": median([r.today_s for r in ok]),
            "median_live_s": median([r.live_s for r in ok]),
            "median_speedup": median([r.today_s / r.live_s for r in ok if r.live_s > 0]),
            "median_speedup_reusable": median([r.today_s / r.live_s for r in could
                                               if r.live_s > 0]),
            "worst_stall_ms": round(max((r.max_stall_ms for r in ok), default=0.0), 1),
            "worst_baseline_stall_ms": round(max((r.baseline_stall_ms for r in ok), default=0.0),
                                             1),
            "reused": sum(r.reused for r in ok),
            "redecoded": sum(r.redecoded for r in ok),
            "redecode_mismatches": sum(r.redecode_mismatches for r in ok),
            "abort_checks": len(checked),
            "abort_checks_cut": sum(1 for r in checked if r.abort_cut),
            "abort_mismatches": sum(r.abort_mismatches for r in ok),
            "retries": sum(retries) if retries else None,
            "plan_ms_max": max((r.plan_ms_max for r in ok), default=0),
            "median_plan_ms_total": median([r.plan_ms_total for r in ok]),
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


def run_clip(name: str, audio: np.ndarray, transcriber, language: str, repeat: int, *,
             real: bool = False, speed: float = 1.0, sleep: Callable[[float], None] = time.sleep,
             max_stall_ms: float = DEFAULT_MAX_STALL_MS, reuse_margin_s: float = REUSE_MARGIN_S,
             decoder_factory: Callable | None = None) -> Run:
    from sayso.live import LiveDecoder
    from sayso.stt.chunking import CHUNK_THRESHOLD_S, get_chunks

    run = Run(clip=name, language=language, repeat=repeat, real=real,
              seconds=round(len(audio) / SR, 2))
    late_after_s = max_stall_ms / 1000
    decoder = None
    retries = RetryCount(transcriber)
    prompt = getattr(transcriber, "initial_prompt", "")
    try:
        with retries:
            t0 = time.perf_counter()
            today = transcriber.transcribe(audio, SR, language)
            run.today_s = time.perf_counter() - t0
            again = transcriber.transcribe(audio, SR, language)
            run.baseline_stable = again == today
            run.hindi = today.language == "hi"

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

            playback = Playback(audio, speed, sleep)
            take = decoder.begin(playback.blocks_since, language)
            if take is None:
                raise RuntimeError("the background decoder would not start: the model is not on "
                                   "the GPU, the language never splits, or the backend cannot "
                                   "decode pieces")
            used: list = []
            cache = getattr(take, "cache", None)
            if cache is not None:
                cache.on_reuse = lambda chunk, chunk_language, piece: used.append(
                    (chunk, chunk_language, piece))
            with Ticker(late_after_s) as ticker:
                playback.play()
            run.max_stall_ms, run.late = round(ticker.worst * 1000, 1), ticker.late
            t0 = time.perf_counter()
            got, stats = take.finish(audio, SR, transcriber, language)
            run.live_s = time.perf_counter() - t0
            run.identical = got == today
            run.chunks, run.reused, run.decoded = stats.chunks, stats.reused, stats.decoded
            run.background, run.fallback = stats.background, stats.fallback
            run.wait_ms, run.wait_unused = stats.wait_ms, stats.wait_unused
            run.plan_ms_max, run.plan_ms_total = stats.plan_ms_max, stats.plan_ms_total
            run.today_chars, run.live_chars = len(today.text), len(got.text)
            run.redecoded, run.redecode_mismatches = redecode(transcriber, audio, used, prompt)
        run.retries = retries.count
        if final:
            # In the language the background decodes in, as the decodes it stops are.
            run.abort_cut, run.abort_mismatches = abort_check(
                transcriber, audio, final[0], transcriber.live_language(language), prompt)
    except Exception as e:  # noqa: BLE001 - any failure is this run's error, shown in the table
        run.error = f"{type(e).__name__}: {e}"
    finally:
        if decoder is not None:
            decoder.close()
    run.today_s, run.live_s = round(run.today_s, 3), round(run.live_s, 3)
    return run


def stalled(run: Run, floor_ms: float) -> bool:
    """True when the ticker was held up more than the machine alone explains: later than the
    floor and than twice the baseline playback's worst, or late past the floor at least twice
    more often than in the baseline."""
    allowed = max(floor_ms, BASELINE_FACTOR * run.baseline_stall_ms)
    return run.max_stall_ms > allowed or run.late > run.baseline_late + 1


def evaluate(report: Report) -> Report:
    runs = report.runs
    ok = [r for r in runs if not r.error]
    could = [r for r in ok if must_reuse(r)]
    failures: list[str] = []

    def count(rows, what: str) -> None:
        if rows:
            failures.append(f"{len(rows)} run(s) {what}: "
                            + ", ".join(f"{r.clip} {r.language} #{r.repeat}" for r in rows))

    if not runs:
        failures.append("no runs")
    count([r for r in runs if r.error], "ended in an error")
    count([r for r in ok if not r.identical], "gave a transcript different from today's path")
    count([r for r in ok if not r.baseline_stable],
          "had a model that gave two transcripts for the same clip; no reuse can be exact there "
          "until that is understood")
    count([r for r in ok if r.redecode_mismatches],
          "used a piece that came out different when decoded again: the model does not decode a "
          "piece the same way every time")
    count([r for r in ok if r.abort_mismatches],
          "gave another piece for a chunk decoded right after a decode that was stopped part "
          "way: stopping a decode leaves something behind that changes the next one")
    count([r for r in ok if stalled(r, report.max_stall_ms)],
          "held up a thread that needs the GIL more than the machine alone does: something the "
          "background thread calls keeps the GIL, and would stall the audio callback")
    count([r for r in could if not r.reused],
          "had a Hindi chunk that settled in time to be decoded early and used no background "
          "piece")
    if not could:
        failures.append(
            f"no run had a Hindi chunk that settled {report.reuse_margin_s:g} s of playback "
            "before key-up: the set shows nothing about reuse (use longer clips with longer "
            "pauses)")
    else:
        if not any(r.real for r in could):
            failures.append("no run that could reuse is on real speech: give a folder of real "
                            "clips with --real")
        if not any(r.language == "auto" for r in could):
            failures.append("no run that could reuse has stt.language = auto: keep auto in "
                            "--languages")
    report.failures = failures
    report.passed = not failures
    notes = []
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
    report.notes = notes
    return report


def format_table(report: Report) -> str:
    head = ("clip", "lang", "real", "s", "today s", "live s", "same", "stable", "chunks",
            "reusable", "reused", "decoded", "bg", "fallback", "wait ms", "plan ms max/total",
            "re-decode", "after abort", "retries", "base stall ms", "stall ms")
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in report.runs:
        lead = f"| {r.clip} #{r.repeat} | {r.language} | {'yes' if r.real else 'no'} | {r.seconds}"
        if r.error:
            lines.append(f"{lead} | error: {r.error} |" + " |" * (len(head) - 5))
            continue
        wait = f"{r.wait_ms}{' unused' if r.wait_unused else ''}"
        redo = f"{r.redecoded - r.redecode_mismatches}/{r.redecoded} same"
        if r.abort_cut is None:
            after = "-"
        else:
            after = ("DIFFERENT" if r.abort_mismatches else "same") + (
                "" if r.abort_cut else ", not cut")
        lines.append(
            f"{lead} | {r.today_s} | {r.live_s} | {'yes' if r.identical else 'NO'} | "
            f"{'yes' if r.baseline_stable else 'NO'} | {r.chunks} | {r.reusable} | {r.reused} | "
            f"{r.decoded} | {r.background} | {r.fallback or '-'} | {wait} | "
            f"{r.plan_ms_max}/{r.plan_ms_total} | {redo} | {after} | "
            f"{'-' if r.retries is None else r.retries} | "
            f"{r.baseline_stall_ms} ({r.baseline_late} late) | {r.max_stall_ms} ({r.late} late) |")
    s = report.summary()
    lines.append("")
    lines.append(
        f"identical {s['identical']}/{s['runs'] - s['errors']}, runs that could reuse and did "
        f"{s['reusable_runs_with_reuse']}/{s['reusable_runs']} (real {s['real_reusable_runs']}, "
        f"auto {s['auto_reusable_runs']}; margin {report.reuse_margin_s:g} s), same after an "
        f"abort {s['abort_checks'] - s['abort_mismatches']}/{s['abort_checks']}, median today "
        f"{s['median_today_s']} s, median live {s['median_live_s']} s, speed-up "
        f"{s['median_speedup']}x (where it could reuse {s['median_speedup_reusable']}x), worst "
        f"stall {s['worst_stall_ms']} ms (baseline {s['worst_baseline_stall_ms']} ms, floor "
        f"{report.max_stall_ms}), longest look {s['plan_ms_max']} ms, errors {s['errors']}: "
        f"{'PASS' if report.passed else 'FAIL'}")
    lines.extend(f"fail: {f}" for f in report.failures)
    lines.extend(f"note: {n}" for n in report.notes)
    return "\n".join(lines)


# ---- the model ----------------------------------------------------------------------------------

def load_settings(overrides: list[str]):
    """Sayso's defaults plus `--set` values, parsed as `sayso --set` parses them. Never the real
    config file."""
    from sayso.cli import parse_overrides
    from sayso.config import load_config

    pairs = parse_overrides(overrides)
    with tempfile.TemporaryDirectory() as empty:
        return load_config(Path(empty) / "none.toml", pairs)


def build_transcriber(overrides: list[str]):
    from sayso.factories import (
        make_local_transcriber,
        make_whispercpp_transcriber,
        resolve_backend,
    )

    cfg = load_settings(overrides)
    backend, why = resolve_backend(cfg)
    if why:
        print(f"backend: {backend} ({why})", file=sys.stderr)
    prompt = cfg.stt.initial_prompt          # not the real vocabulary file
    if backend == "whispercpp":
        return make_whispercpp_transcriber(cfg, prompt)
    if backend == "whisper":
        return make_local_transcriber(cfg, prompt)
    raise SystemExit(f"stt.backend {backend!r} cannot run this benchmark (local backends only)")


def main(argv: list[str] | None = None, transcriber=None,
         decoder_factory: Callable | None = None) -> int:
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
    ap.add_argument("--languages", default=",".join(LANGUAGES),
                    help="stt.language values to run every clip in: hi, auto, or both (default)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback speed of the simulated recording (1.0 = real time)")
    ap.add_argument("--max-stall-ms", type=float, default=DEFAULT_MAX_STALL_MS,
                    help="the stall floor, in ms; a run may also be twice as late as its "
                         "baseline playback")
    ap.add_argument("--reuse-margin-s", type=float, default=REUSE_MARGIN_S,
                    help="a final chunk counts as reusable when it settled this many seconds of "
                         "playback before key-up (default 5)")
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

    if transcriber is None:
        from sayso.cli import warm_voice_detection

        transcriber = build_transcriber(args.set)
        print(f"loading the model and warming up: {transcriber.warmup():.1f} s", file=sys.stderr)
        # As the app does before the first dictation: the background starts nothing before it.
        warm_voice_detection(transcriber)

    report = Report(max_stall_ms=args.max_stall_ms, reuse_margin_s=args.reuse_margin_s)
    for path, real in clips:
        audio = load_clip(path)
        for language in languages:
            for repeat in range(1, args.repeats + 1):
                run = run_clip(path.stem, audio, transcriber, language, repeat, real=real,
                               speed=args.speed, max_stall_ms=args.max_stall_ms,
                               reuse_margin_s=args.reuse_margin_s,
                               decoder_factory=decoder_factory)
                report.runs.append(run)
                print(f"{run.clip} {language} #{repeat}: today {run.today_s} s, live "
                      f"{run.live_s} s, {'identical' if run.identical else 'DIFFERENT'}, "
                      f"reused {run.reused} (reusable {run.reusable})"
                      f"{', ' + run.error if run.error else ''}",
                      file=sys.stderr)
    evaluate(report)
    print(format_table(report))
    if args.out:
        args.out.write_text(json.dumps({"summary": report.summary(), "failures": report.failures,
                                        "notes": report.notes,
                                        "runs": [asdict(r) for r in report.runs]}, indent=2),
                            encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
