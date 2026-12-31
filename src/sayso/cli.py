"""Entry point: sayso app | run | once | last | doctor | bench | record-fixture | vocab | init | wipe."""
from __future__ import annotations

import argparse
import contextlib
import os
import shlex
import signal
import sys
import threading
import time
import tomllib
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from . import __version__, access, config as config_module, fixcounts
from .config import Config, load_config, parse_overrides, seed_config
from .connect import REDIRECTS, UNVERIFIED
from .factories import make_local_transcriber, make_refiner, make_transcriber  # noqa: F401  (re-exported: tests and doctor patch them here)
from .factories import refine_backend_problem
from .history import History, WipeLockError, start_prune_loop, retention_warning
from .hotkey import (HOTKEY_MODES, HotkeyPermissionError, chord_problem, describe_chord,
                     run_hotkey_loop)
from .inject import (
    Injector,
    MacClipboard,
    PynputPaster,
    focused_text_field,
    front_app_bundle_id,
    make_clipboard,
)
from .names import NameCorrector, load_name_corrector
from .recorder import START_AGAIN, Recorder, mic_authorization, stuck as microphone_stuck
from .refine.base import MODES as REFINE_MODES
from .session import PROCESSING, RECORDING, Session
from .sounds import NullSounds, Sounds
from .status import (BUSY, COPIED_LIMITED, COPIED_NO_FIELD, COPIED_NOT_ALLOWED, MIC_STUCK, REFUSED,
                     TEXT as STATUS_TEXT, about_last_dictation, got_there, interrupted, is_dictation)
from .stt.base import to_16k
from .stt.chunking import warm_voice_detection
from .stt.remote import BUSY_RETRY_MAX_S
from .styles import StyleResolver
from .vocabulary import (CHECK_WARN_CHARS, MODEL_READS, NOT_TEXT, Vocabulary, effective_prompt,
                         hint_for, parse_vocabulary, seed_vocabulary, word_pieces)

STT_LANGUAGES = ("hi", "en", "auto")
CHUNK_LANGUAGES = ("auto", "configured")
FORCE_EXIT_SECONDS = 3.0
# How long after the first Ctrl+C the next one ends `run` at once: twice the wait of Recorder.close.
SECOND_CTRL_C_S = 1.0
# Fallback only, for a caller with no config to derive from (see max_grace_s below for the
# real, per-run value cmd_run actually uses).
FORCE_EXIT_MAX_GRACE_S = 30.0
FORCE_EXIT_POLL_S = 0.05
STUCK_LOOK_S = 1.0   # how often `run` looks whether macOS keeps the microphone (MicrophoneWatch)
# Added to a request's own worst-case budget (see max_grace_s) as slack for the local pipeline
# steps around it: decode, inject, and the thread scheduling overhead of it all.
GRACE_MARGIN_S = 5.0
# A local CPU decode has no timeout at all (unlike the remote path's own), and can run far
# longer than real-time: in the worst, retry-heavy case a 60.2s clip's
# single whole-clip decode took 204.0s. That is the number this
# multiplier is derived from (204.01 / 60.2), not a guess.
LOCAL_CPU_RTF = 204.01 / 60.2


def max_grace_s(cfg: Config) -> float:
    """How long an in-flight dictation might still legitimately be running, so a dictation
    still within a normal request's own budget is never cut off by a shorter, unrelated
    constant. Used for both force_exit_after's still_working grace and Session.wait_idle's
    bound, the same value for both, because they exist to guard the exact same window (a
    dictation still PROCESSING when the process is asked to exit).

    Which budget applies depends on what can actually run: a local `stt.backend` (auto, whisper or
    whispercpp) never touches the remote path at all, so only the local-CPU budget
    (`audio.max_seconds * LOCAL_CPU_RTF`) counts. A pure `remote` backend with `stt.remote_fallback` off never falls
    through to a local decode, so only the remote path's own worst-case timeout
    (`max(remote_timeout_s, remote_timeout_max_s)`, matching the floor RemoteTranscriber itself
    applies -- remote_timeout_max_s alone would be wrong if a misconfigured max ever ends up
    below the flat base) counts. A `remote` backend with fallback on can do both, one after the
    other: the local decode only starts once the remote request has already timed out, so the
    worst case is the SUM of both budgets, not whichever is larger. Every case gets the
    refiner's own timeout and a fixed margin added on top. The result can be generous (minutes,
    not seconds) for a long `audio.max_seconds`; that is fine, not a bug, because another
    Ctrl+C more than SECOND_CTRL_C_S after the first abandons it at once (see cmd_run)."""
    remote_budget = max(cfg.stt.remote_timeout_s, cfg.stt.remote_timeout_max_s)
    # The request can be sent twice (one retry after a busy or not-ready refusal), with the
    # longer of the two waits between them: the ready wait for a restarting server, or the
    # busy retry's own sleep.
    retry_wait = max(cfg.stt.remote_ready_wait_s, cfg.stt.remote_gpu_restart_wait_s,
                     BUSY_RETRY_MAX_S)
    remote_total = 2 * remote_budget + retry_wait
    local_budget = cfg.audio.max_seconds * LOCAL_CPU_RTF
    if cfg.stt.backend in ("auto", "whisper", "whispercpp"):
        stt_budget = local_budget
    elif cfg.stt.remote_fallback:
        stt_budget = remote_total + local_budget
    else:
        stt_budget = remote_total
    return stt_budget + cfg.refine.timeout_s + GRACE_MARGIN_S


def free_ram_gb() -> float:
    import psutil

    return psutil.virtual_memory().available / 1e9


class PrintInjector:
    def inject(self, text: str) -> None:
        print(text)


# The text is on the clipboard, waiting for Cmd+V. Why, by the record's code: no text field had focus,
# or macOS would have dropped the paste (`refused_hint` then says what to do).
COPIED_TAGS = {COPIED_NO_FIELD: "copied:no-field", COPIED_LIMITED: "copied:limited",
               COPIED_NOT_ALLOWED: "copied:not-allowed"}


def format_record(rec: dict) -> str:
    """One terminal line per dictation."""
    status = rec.get("status", "?")
    # The recording ended by itself, and some of the text may be missing or wrong (recorder.py).
    mic = ["mic:interrupted"] if interrupted(rec) else []
    if status == "ok":
        total = rec.get("latency_ms", {}).get("total", 0) / 1000.0
        tags = list(mic)
        # Two independent things can degrade, so both get a tag and they can appear
        # together: the speech server being down and the clean-up model rewriting badly are
        # unrelated failures, and a line that showed only one of them would send the reader to
        # the wrong box.
        if rec.get("stt_fallback_reason"):
            tags.append(f"stt:local {rec['stt_fallback_reason']}")
        # A refiner fallback means the cleanup never ran; say so, or a dead clean-up server
        # looks like a normal dictation that quietly kept its fillers. A record never has both of
        # these two: the skip path never calls the refiner, so it can never fall back either.
        if rec.get("refine_skipped"):
            tags.append(f"skip:{rec['refine_skipped']}")
        elif rec.get("used_fallback"):
            kind = config_module.CLEANUP_LIGHT if rec.get("fallback_basic") else "raw"
            tags.append(f"{kind}:{rec.get('fallback_reason') or 'fallback'}")
        # A trimmed repetition loop is a fact about the text on its own, independent of
        # whether the refiner ran, was skipped, or fell back: a whisper-side loop can be
        # trimmed on any of those paths (it is caught ahead of the skip check and inside a
        # "none" backend's passthrough, not only inside a real refine), so this is not part of
        # the if/elif chain above and can appear alongside either tag. Reads loop_trimmed, not
        # refine_reason == "repetition_loop": a real fallback for some other reason (word_drift,
        # say) still wins the single refine_reason slot, but loop_trimmed stays true whenever a
        # loop was actually trimmed out of the pasted text, so this tag can appear next to a
        # raw:<reason> tag too, not only on its own.
        if rec.get("loop_trimmed"):
            tags.append("loop:trimmed")
        # A warning, not a correction: the text went out as it was. Say so when a short clip
        # carries more words than anyone speaks in that time.
        if rec.get("implausible_rate"):
            tags.append("rate:implausible")
        # How many known names were put back into Latin letters: a count, never the names.
        if rec.get("names_corrected"):
            tags.append(f"names:{rec['names_corrected']}")
        # Hindi words in Roman script: how many words changed script, or, when the text was
        # left in Devanagari, why (as raw:<reason> says why the text was left bare). A count or
        # a code, never a word.
        if rec.get("roman_reason"):
            tags.append(f"devanagari:{rec['roman_reason']}")
        elif rec.get("romanized"):
            tags.append(f"roman:{rec['romanized']}")
        # A skipped paste (the dictation was still PROCESSING when Ctrl+C landed) is otherwise
        # indistinguishable from an ordinary successful dictation in this line: same "ok"
        # status, same refined text shown. Without this tag it reads as a normal paste that
        # simply happened; the text is still in history.jsonl (rec["refined"]), just never
        # sent to the injector.
        if rec.get("inject_skipped"):
            tags.append("paste:skipped")
        if rec.get("code") in COPIED_TAGS:
            tags.append(COPIED_TAGS[rec["code"]])
        tag = (" " + " ".join(tags)) if tags else ""
        return f"[ok {total:.1f}s{tag}] {rec.get('refined', '')}"
    if status == "error":
        return f"[error] {rec.get('error', '')}"
    if status == "empty":
        why = rec.get("fallback_reason") or "nothing heard"
        return f"[{' '.join(['empty', *mic])}] {why} ({rec.get('audio_s', 0)}s of audio)"
    if status == "cancelled":
        return f"[cancelled] {rec.get('audio_s', 0)}s discarded"
    if status == "low_confidence":
        # Never the transcript: it is in history.jsonl (raw), and the point is that it was not
        # trusted enough to paste.
        kept = ("saved to history" if rec.get("history_saved", True)
                else "discarded, the history file could not be written" if rec.get("history_failed")
                else "discarded, history is off")
        return (f"[{' '.join(['low_confidence', *mic])}] server unavailable and the local guess "
                f"looked unreliable; not pasted, {kept}")
    return f"[{status}]"


RANGED_HOTKEY_FIELDS = (
    # (where, lowest, highest). The bounds are the spec's, and the reason each one has a
    # ceiling is the same: past it the gesture stops being the gesture. A 3 s hold threshold
    # is not a tap, and a 2 s post-release buffer is a recording that will not end.
    ("hotkey.hold_threshold_ms", 50, 2000),
    ("hotkey.release_grace_ms", 0, 500),
    ("hotkey.double_tap_ms", 0, 1000),
    ("hotkey.combo_window_ms", 0, 500),
    ("audio.post_release_ms", 0, 1500),
    # How long a press waits for the microphone to open and deliver. Zero used to mean "skip
    # the check"; now every press would fail at once, and past 10 s a dead press holds every
    # key behind it for longer than anyone waits.
    ("audio.stall_seconds", 0.5, 10.0),
    # The clipboard restore delay. Under 100 ms the app may read the old clipboard; past 5 s a
    # copy the user makes is likely to land before the restore and cancel it.
    ("inject.paste_delay_ms", 100, 5000),
)


def cfg_value(cfg: Config, dotted: str):
    section, _, key = dotted.partition(".")
    return getattr(getattr(cfg, section), key)


def config_problem(cfg: Config) -> str | None:
    """The first thing wrong with a loaded config, as one sentence, or None when it is usable.
    Shared by `sayso run` and the menu bar app, so both refuse the same typos."""
    for where, value, allowed in (("hotkey.mode", cfg.hotkey.mode, HOTKEY_MODES),
                                  ("refine.mode", cfg.refine.mode, REFINE_MODES),
                                  ("stt.language", cfg.stt.language, STT_LANGUAGES),
                                  ("stt.chunk_language", cfg.stt.chunk_language, CHUNK_LANGUAGES)):
        if value not in allowed:
            return f"{where} is {value!r}, expected one of {', '.join(allowed)}."
    problem = refine_backend_problem(cfg)
    if problem:
        return f"{problem}."
    for where, low, high in RANGED_HOTKEY_FIELDS:
        value = cfg_value(cfg, where)
        if not low <= value <= high:
            return f"{where} is {value}, expected {low} to {high}."
    window, threshold = cfg.hotkey.combo_window_ms, cfg.hotkey.hold_threshold_ms
    if window and window >= threshold:
        return (f"hotkey.combo_window_ms is {window}, expected 0 or under "
                f"hotkey.hold_threshold_ms ({threshold}), or a short hold ends before its start "
                f"cue.")
    problem = chord_problem(cfg.hotkey.chord, cfg.hotkey.mode)
    if problem:
        return f"{problem}."
    return None


def format_ready_line(cfg: Config, version: str = __version__) -> str:
    """The one line that says what the hotkey will now do. `auto` says it in words.

    The mode name is no use to the person holding the key: `auto` reads as "something clever
    happens" rather than as the two gestures it actually is."""
    from .factories import refine_backend

    history_note = "" if cfg.history.enabled else " history=off"
    # The levels by the names the app has for them. The person's own server, "openai", is no level.
    levels = {"none": config_module.CLEANUP_OFF, "basic": config_module.CLEANUP_LIGHT,
              "smart": config_module.CLEANUP_POLISHED}
    backend = refine_backend(cfg)
    refine = levels.get(backend, backend)
    if refine != config_module.CLEANUP_OFF:
        refine += f"/{cfg.refine.mode}"
    backends = f"stt={cfg.stt.backend} refine={refine}{history_note}"
    tail = "Esc cancels a recording. Ctrl+C to quit."
    if cfg.hotkey.mode == "auto":
        return (f"sayso {version} ready: {backends}. "
                f"{describe_chord(cfg.hotkey.chord)}: hold to talk, tap to lock. {tail}")
    return (f"sayso {version} ready: {cfg.hotkey.chord} ({cfg.hotkey.mode}) "
            f"{backends}. {tail}")


def format_wait_line(seconds: float) -> str:
    """The one line printed when the client starts waiting for the server. Neutral on purpose:
    it names no cause (loading, restarting, busy), which stay in the server log."""
    return f"waiting for the server (up to {round(seconds)} s)..."


def print_wait_line(seconds: float) -> None:
    # stderr: `sayso once --print` writes the text to stdout and may be piped.
    print(format_wait_line(seconds), file=sys.stderr, flush=True)


def refused_hint(rec: dict) -> str:
    """What to do when macOS did not let a dictation be pasted, "" for any other record."""
    if rec.get("code") not in REFUSED:
        return ""
    return ("not pasted, the text is on the clipboard. "
            + access.terminal_fix(limited=rec["code"] == COPIED_LIMITED))


def print_record(rec: dict) -> None:
    print(format_record(rec), flush=True)
    if hint := refused_hint(rec):
        print(hint, file=sys.stderr, flush=True)


class MicrophoneWatch:
    """For `run`: says that macOS did not let go of the microphone (recorder.stuck) as soon as it is
    known, not at the next press only, and says so when it did after all. The app shows a button for
    it, Restart Sayso. Here the person starts Sayso again."""

    def __init__(self) -> None:
        self._last_safe = False     # the last dictation of this run got there
        self._over = threading.Event()

    def on_record(self, rec: dict) -> None:
        """The result of each dictation: printed, and kept in mind."""
        print_record(rec)
        if is_dictation(rec):
            self._last_safe = got_there(rec)

    def start(self, session) -> None:
        threading.Thread(target=self._watch, args=(session,), name="sayso-microphone-watch",
                         daemon=True).start()

    def stop(self) -> None:
        self._over.set()

    def _watch(self, session) -> None:
        said = False
        while not self._over.wait(STUCK_LOOK_S):
            stuck = microphone_stuck()
            if self._over.is_set():
                return   # the run ended during this look: nothing more is said
            if stuck == said:
                continue
            said = stuck
            if not stuck:
                text = "macOS let go of the microphone after all. Sayso can hear you again."
            else:
                transcribing = getattr(session, "state", None) == PROCESSING
                last = about_last_dictation(self._last_safe, transcribing)
                # Ctrl+C ends Sayso before a dictation in the works is pasted.
                helps = "Wait for it, then press Ctrl+C and start Sayso again." if transcribing \
                    else START_AGAIN
                text = " ".join(part for part in (STATUS_TEXT[MIC_STUCK], last, helps) if part)
            with contextlib.suppress(OSError, ValueError):   # nobody reads it any more
                print(text, file=sys.stderr, flush=True)


def shutdown(session) -> None:
    """Give the microphone stream back before returning, whatever ended the hotkey loop.

    A stream left open makes sounddevice's atexit handler (sounddevice.py:2958-2972) call
    stream.stop() and then Pa_Terminate from inside Py_FinalizeEx; on a mic that never
    delivered a frame that blocks, and the user is left with a process that ignores Ctrl+C.
    The stream is open only while a dictation records, and `session.close()` lets go of one that
    is still open, waits for one that is still closing, or that handler would close it a second time
    beside it, and puts back a clipboard restore that is still waiting; `cancel` first, so a
    recording in flight is discarded rather than left half-armed, and it is a no-op unless we are
    RECORDING.

    The other two shutdown steps own themselves and were checked rather than repeated here:
    `run_hotkey_loop` closes its SessionDispatcher in a finally, and `_listen`'s `with listener`
    calls Listener.stop on every exit path (pynput/_util/__init__.py:202-203)."""
    try:
        if getattr(session, "state", None) == RECORDING:
            session.cancel()
    except Exception:  # noqa: BLE001 - shutdown is best effort; the force-exit below is the guarantee
        pass
    try:
        session.close()
    except Exception:  # noqa: BLE001 - same: best effort, and the force-exit is the guarantee
        pass


def exit_now(code: int) -> None:
    """End the process at once. What was printed still comes out, and no exit handler runs."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001 - a closed stream must not stop the exit
            pass
    os._exit(code)


def force_exit_after(seconds: float, code: int, still_working: Callable[[], bool] | None = None,
                     max_grace_s: float = FORCE_EXIT_MAX_GRACE_S,
                     sleep: Callable[[float], None] = time.sleep,
                     now: Callable[[], float] = time.monotonic) -> threading.Thread:
    """Arm a daemon that hard-exits the process if a clean exit does not happen in `seconds`.

    Last line of defence, not the fix: `shutdown` closing the stream is what normally makes
    the atexit handler cheap. But Pa_StopStream on a wedged CoreAudio device can block, both in
    `shutdown` itself and later during interpreter finalisation, and by then Ctrl+C no longer
    helps. os._exit skips atexit entirely, so stdout and stderr are flushed first. `cmd_run`
    arms this immediately before it calls `shutdown`. The other two commands that open an audio
    stream have no such line: `doctor` does it on a daemon thread and waits only so long for that,
    and `record-fixture` is the tool that records test clips. Silent on the happy path: the process
    is already gone before this fires.

    `still_working`, when given, is polled once the base `seconds` have elapsed: while it keeps
    answering True the exit is deferred, up to `max_grace_s` more, before this gives up and
    hard-exits anyway. `cmd_run` passes `session.state == PROCESSING` here, so a Ctrl+C that
    lands while a long dictation is still in flight on the pipeline thread no longer kills the
    process out from under it (a known failure: a dictation the server had already
    finished and logged never reached the Mac's history.jsonl at all, because this fired at a
    flat 3 s with no idea a worker thread was still writing the record). A caller that never
    goes PROCESSING (the ordinary wedged-mic-stream case this was built for) sees no change at
    all: `still_working` answers False on the first poll and the exit happens at `seconds`,
    exactly as before this parameter existed."""
    def bail() -> None:
        sleep(seconds)
        if still_working is not None:
            deadline = now() + max_grace_s
            while still_working() and now() < deadline:
                sleep(FORCE_EXIT_POLL_S)
        exit_now(code)

    t = threading.Thread(target=bail, name="sayso-force-exit", daemon=True)
    t.start()
    return t


def make_history(cfg: Config) -> History:
    """Build a History from the history section of the config."""
    return History(
        cfg.history.path,
        cfg.history.enabled,
        cfg.history.keep_audio_days,
        cfg.history.recordings_days,
        cfg.history.history_days,
    )


def build_session(cfg: Config, injector=None, sounds=None, on_record=None) -> Session:
    # A press waits at most `stall_seconds` for the device to open, so a hung open costs one
    # press (reported as a microphone problem), not every press after it.
    recorder = Recorder(cfg.audio.sample_rate, cfg.audio.max_seconds,
                        warn_seconds=cfg.audio.cap_warning_s, open_timeout=cfg.audio.stall_seconds)
    injector = injector or Injector(make_clipboard(), PynputPaster(), cfg.inject.restore_clipboard,
                                    cfg.inject.paste_delay_ms,
                                    focus=focused_text_field if cfg.inject.detect_text_field
                                    else None,
                                    front_app=front_app_bundle_id, allowed=access.before_paste)
    history = make_history(cfg)
    transcriber = make_transcriber(cfg)
    if hasattr(transcriber, "on_wait"):   # a remote transcriber: say so while it waits
        transcriber.on_wait = print_wait_line
    return Session(cfg, recorder, transcriber, make_refiner(cfg), injector, history,
                   sounds or Sounds(enabled=cfg.audio.sound_effects), on_record=on_record,
                   names=load_name_corrector(cfg.stt.vocabulary_path),
                   mic_status=mic_authorization)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("only 16-bit PCM WAV is supported")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return to_16k(x, sr), 16000


def _cfg_from_args(args) -> Config:
    overrides = parse_overrides(args.set or [])
    if getattr(args, "no_history", False):
        overrides["history.enabled"] = False
    path = Path(args.config) if args.config else config_module.DEFAULT_CONFIG_PATH
    try:
        return load_config(path, overrides)
    except FileNotFoundError:   # a file that is not there is no mistake, except behind a link
        named = f" --config {shlex.quote(args.config)}" if args.config else ""
        raise ValueError(f"{path} is behind a link that leads nowhere. Put the file back or connect "
                         f"its disk. To start over, delete the link, then run "
                         f"sayso init{named}") from None   # or the text would be kept for good
    except UnicodeDecodeError:
        raise ValueError(f"{path} is not saved as plain text in UTF-8") from None
    except OSError as exc:   # said like a mistake in the file: one line, and exit code 2
        raise ValueError(f"{path} cannot be opened ({exc.strerror}). Check that it is a file and "
                         f"that you may read it") from None


def read_vocabulary(cfg: Config) -> Vocabulary:
    """The vocabulary file. One that is there and cannot be read is one line on stderr: every
    command goes on without its words, and none writes over it. So is one from a newer Sayso,
    whose words are used as far as this one can read them."""
    path = cfg.stt.vocabulary_path
    vocabulary = parse_vocabulary(path)
    if vocabulary.unreadable == NOT_TEXT:
        print(f"vocabulary: {path} is damaged or not saved as UTF-8 text, so its words are not "
              f"used. Save it as UTF-8 text, then run Sayso again", file=sys.stderr, flush=True)
    elif vocabulary.unreadable:
        print(f"vocabulary: {path} cannot be opened, so its words are not used. Check that it is "
              f"there, that it is a file and that you may read it, then run Sayso again",
              file=sys.stderr, flush=True)
    elif vocabulary.newer:
        print(f"vocabulary: {path} is from a newer version of Sayso. This one uses the words it can "
              f"read and never changes the file", file=sys.stderr, flush=True)
    return vocabulary


def say_ollama_removed(cfg: Config) -> None:
    """One line for an old settings file. `run` and `doctor` say it and go on."""
    from .factories import basic_replaces_ollama

    if basic_replaces_ollama(cfg):
        print("clean-up: Ollama was removed, so Light runs. Set refine.backend to \"basic\" (Light) or "
              "\"smart\" (Polished), or to \"openai\" to use Ollama as a server of your own (see "
              "docs/clean-up.md)",
              file=sys.stderr, flush=True)


def _cannot_write(path: Path, exc: OSError) -> int:
    print(f"cannot write {path}: {exc.strerror}. Check that its folder can be written to and that "
          f"the disk is not full", file=sys.stderr)
    return 2


def cmd_run(args) -> int:
    config_path = Path(args.config) if args.config else config_module.DEFAULT_CONFIG_PATH
    config_path_arg = bool(args.config)
    config_module.keep_private(config_path, config_module.DEFAULT_CONFIG_PATH)
    cfg = _cfg_from_args(args)
    # Seed only on a true fresh install: no config file, no history file, and no data folder.
    # An explicit --config is never seeded; sayso init still seeds on request.
    try:
        seeded = not config_path_arg and config_module.seed_if_new(config_path, cfg.history.path)
    except OSError as exc:
        return _cannot_write(config_path, exc)
    if seeded:
        print(f"seeded default config at {config_path} with privacy retention defaults "
              f"(recordings 3 days, history 90 days)", flush=True)
        cfg = _cfg_from_args(args)
    free = free_ram_gb()
    if free < cfg.safety.min_free_ram_gb:
        print(f"refusing to start: {free:.1f} GB free RAM, need {cfg.safety.min_free_ram_gb:.1f} GB. "
              f"Close other apps that use a lot of memory first.", file=sys.stderr)
        return 2
    # Checked before the warm-up: a typo must not cost a model load, and refine.mode used to
    # surface only as one raised ValueError per dictation.
    problem = config_problem(cfg)
    if problem:
        print(f"bad config: {problem}", file=sys.stderr)
        return 2
    say_ollama_removed(cfg)
    if seed_vocabulary(cfg.stt.vocabulary_path):
        print(f"seeded custom vocabulary at {cfg.stt.vocabulary_path}", flush=True)
    _, _, vocab_dropped = effective_prompt(cfg)
    if vocab_dropped:
        left_out = ("1 word or spelling" if vocab_dropped == 1
                    else f"{vocab_dropped} words and spellings")
        print(f"vocabulary: {left_out} of {cfg.stt.vocabulary_path} left out of the hint for the "
              f"speech model; when there are too many, the last ones in the file stay",
              file=sys.stderr, flush=True)
    vocab_problems = len(read_vocabulary(cfg).problems)
    if vocab_problems:
        # The count only: a problem message can quote vocabulary text, `vocab --check` shows them.
        problem_word = "problem" if vocab_problems == 1 else "problems"
        print(f"vocabulary: {vocab_problems} {problem_word} in {cfg.stt.vocabulary_path}; "
              f"run `sayso vocab --check`", file=sys.stderr, flush=True)
    watch = MicrophoneWatch()
    try:
        session = build_session(cfg, on_record=fixcounts.for_config(cfg).chain(
            watch.on_record, enabled=cfg.history.enabled))
        stt_s = session.transcriber.warmup()
        stt_s += warm_voice_detection(session.transcriber)
        refine_s = session.refiner.warmup()
        if cfg.refine.apps:   # the first lookup imports AppKit and Quartz: not on the first press
            session.styles.warmup()
    except KeyboardInterrupt:  # Ctrl+C during a cold-cache model download is a choice, not a crash
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001 - a missing model, a corrupt cache or a failed first-run
        # download must read as one line, not as a traceback.
        print(f"startup failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(f"warm-up: stt {stt_s:.1f}s, refine {refine_s:.1f}s", flush=True)
    gpu_note = getattr(session.transcriber, "gpu_note", None)
    if callable(gpu_note) and gpu_note():
        print(gpu_note(), file=sys.stderr, flush=True)
    try:
        session.history.prune()  # bounded retention is only bounded if something enforces it
    except Exception as e:
        retention_warning(e)
    stop_pruning = start_prune_loop(session.history.prune)
    watch.start(session)
    code = 0
    began = None   # when this run began to end

    def on_ctrl_c(*_) -> None:
        """The first Ctrl+C ends the run, and only the first one raises. One right after it is
        ignored, wherever the run is by then. It would cut short the wait for a stream that is still
        closing, and the process would end beside it, with an abort; and it would lose the
        dictation in flight. A later one means that something hangs, such as a paste into an app
        that does not answer, or that nobody wants to wait for the dictation any more, and ends
        the process."""
        nonlocal began
        if began is None:
            began = time.monotonic()
            raise KeyboardInterrupt
        if time.monotonic() - began > SECOND_CTRL_C_S:
            exit_now(code)

    before = signal.getsignal(signal.SIGINT)
    # Everything from here on is inside the try whose finally arms the force-exit and hands the
    # microphone back. Opening the stream is part of that on purpose: its own failure path
    # closes a device that never delivered a frame, and an early `return 2` would have left
    # `shutdown` to run with no fallback armed, on the main thread where Ctrl+C is gone.
    try:
        if before is not signal.SIG_IGN:   # a script that runs Sayso in the background switches it off
            signal.signal(signal.SIGINT, on_ctrl_c)
        # The microphone opens on each press and closes after it. This only loads the audio
        # library and reads the device list, so the first press pays for its stream alone.
        session.recorder.prepare()
        # The gate above ran before anything was loaded. The models on this Mac are
        # resident now, so ask again: warning, not a refusal, because a session that is already
        # warm is cheaper to keep than to restart.
        free_after = free_ram_gb()
        if free_after < cfg.safety.min_free_ram_gb:
            print(f"low memory: {free_after:.1f} GB free after warm-up, under the "
                  f"{cfg.safety.min_free_ram_gb:.1f} GB floor. Dictation will run but the Mac "
                  f"will swap; free some by closing apps or restart with "
                  f"--set refine.backend=none.", file=sys.stderr, flush=True)
        stt_warmup_error = getattr(session.transcriber, "last_warmup_error", "")
        if stt_warmup_error:
            # warmup() already warmed the local model instead, so this is a notice, not a
            # refusal: the first dictation will be slower than the GPU but not cold.
            until = {REDIRECTS: "stt.remote_url has that address",
                     UNVERIFIED: "it can be"}.get(stt_warmup_error, "it is back")
            tail = ("; using local whisper" if cfg.stt.remote_fallback
                    else f"; dictation will fail until {until}")
            print(f"transcriber remote unreachable ({stt_warmup_error}){tail}",
                  file=sys.stderr, flush=True)
        warmup_error = getattr(session.refiner, "last_warmup_error", "")
        if warmup_error:
            if cfg.refine.backend == "smart":
                print(f"Polished clean-up unavailable ({warmup_error}); using the fallback until "
                      f"it is", file=sys.stderr, flush=True)
            else:
                until = {REDIRECTS: "refine.base_url has that address",
                         UNVERIFIED: "it can be"}.get(warmup_error, "the refiner server is up")
                pasted = "the Light clean-up" if cfg.refine.fallback == "basic" else "raw text"
                print(f"refiner unreachable ({warmup_error}); pasting {pasted} until {until}",
                      file=sys.stderr, flush=True)
        print(format_ready_line(cfg), flush=True)
        run_hotkey_loop(cfg.hotkey.chord, cfg.hotkey.mode, session)
    except HotkeyPermissionError as e:
        print(str(e), file=sys.stderr)
        code = 2
    except KeyboardInterrupt:
        pass
    except Exception:
        code = 1  # the traceback is still on its way up; the fallback must not exit 0 for it
        raise
    finally:
        # Every way out, including an exception on its way up: the mic must be handed back, and a
        # dictation in flight must get into the history. No Ctrl+C can come between any more.
        try:
            began = began or time.monotonic()
        except KeyboardInterrupt:   # the first one, in this very moment: on_ctrl_c has the time
            pass
        try:
            # Both grace windows below share one value, derived from this run's own config: how
            # long a dictation that is still within a normal request's own budget (the remote
            # path's worst-case timeout, plus the refiner's) might legitimately still be running.
            stop_pruning.set()
            watch.stop()
            grace_s = max_grace_s(cfg)
            # Armed BEFORE shutdown, not after it. shutdown -> Session.close -> Recorder.close ->
            # Pa_StopStream is the call that can block, and it runs here on the main thread where
            # Ctrl+C is no longer delivered: a fallback armed after it could never rescue it. This
            # covers a *hung* shutdown; it does not by itself stop this function from returning
            # (and the process exiting) while a dictation is still PROCESSING on the pipeline
            # thread -- that is what the wait_idle call below is for.
            force_exit_after(FORCE_EXIT_SECONDS, code, max_grace_s=grace_s,
                             still_working=lambda: getattr(session, "state", None) == PROCESSING)
            if getattr(session, "state", None) == PROCESSING:
                # With `2>&1 | tee log`, Ctrl+C has ended tee too, and nobody reads this any more.
                with contextlib.suppress(OSError, ValueError):
                    print("finishing the dictation in flight (Ctrl+C again to abandon)",
                          file=sys.stderr, flush=True)
            shutdown(session)
            # A daemon pipeline thread is killed outright the instant the interpreter starts
            # finalizing the process, before its own `finally` (the one that writes the history
            # record) gets to run. `cmd_run` returning here, right after a Ctrl+C landed mid
            # dictation, used to be exactly that instant, even though the server had already
            # finished and logged the request (see Session.wait_idle). Blocks the thread that is
            # about to let the process die until the worker has actually finished, bounded so a
            # genuinely wedged pipeline still lets the process go.
            wait_idle = getattr(session, "wait_idle", None)
            if wait_idle is not None:
                wait_idle(grace_s)
        finally:
            signal.signal(signal.SIGINT, before)
    return code


def cmd_once(args) -> int:
    cfg = _cfg_from_args(args)
    audio, _ = read_wav(Path(args.file))
    read_vocabulary(cfg)
    session = build_session(cfg, injector=PrintInjector() if args.print else None, sounds=NullSounds())
    try:
        rec = session.process_audio(audio, save_audio=False)  # the caller already has the file
    except Exception as e:  # noqa: BLE001 - process_audio guards itself, but its own recovery
        # path (sound cue, history write) could still fault; a batch run must not traceback.
        print(f"status=error {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    if rec["status"] != "ok":
        print(f"status={rec['status']} {rec.get('error', '')}", file=sys.stderr)
        return 1
    if hint := refused_hint(rec):
        print(hint, file=sys.stderr)
        return 1
    return 0


def cmd_styles(args) -> int:
    """Show the per-app table and which app is in front now. Starts no recording."""
    cfg = _cfg_from_args(args)
    resolver = StyleResolver(cfg.refine.apps, cfg.refine.mode)
    print(f"default mode: {cfg.refine.mode}")
    if cfg.refine.apps:
        for bundle, mode in sorted(cfg.refine.apps):
            print(f"  {bundle} -> {mode}")
    else:
        print("no per-app styles set (add a [refine.apps] table to config.toml)")
    if args.wait > 0:
        print(f"reading the front app in {args.wait:g}s: switch to the app you want to check",
              flush=True)
        time.sleep(args.wait)
    bundle, mode, missing = resolver.describe()
    if missing:
        print(f"front app unreadable (framework missing) -> {mode}")
    else:
        print(f"frontmost app now: {bundle or 'unknown'} -> {mode}")
    return 0


def cmd_last(args) -> int:
    cfg = _cfg_from_args(args)
    rec = History(cfg.history.path, cfg.history.enabled).last_ok()
    if rec is None or not rec.get("refined"):
        print(f"no successful dictation in {cfg.history.path}", file=sys.stderr)
        return 1
    MacClipboard().write(rec["refined"])
    print(rec["refined"])
    return 0


def cmd_stats(args) -> int:
    """Print how often a dictation was said again within 30 s of a paste, or reset the counts.
    Counts only: the file holds no text."""
    cfg = _cfg_from_args(args)
    counts = fixcounts.for_config(cfg)
    if args.reset:
        try:
            counts.reset()
        except OSError as e:
            print(f"could not reset {counts.path}: {e.strerror or e}", file=sys.stderr)
            return 1
        print(f"counts reset in {counts.path}")
        return 0
    for line in fixcounts.report(counts, enabled=cfg.history.enabled):
        print(line)
    return 0


def cmd_record_fixture(args) -> int:
    import time as _time

    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = Recorder(16000, args.seconds)
    input(f"Press Enter, then speak for up to {args.seconds}s ...")
    try:
        rec.start()
        while rec.is_recording and rec.seconds_recorded < args.seconds:
            _time.sleep(0.1)
        audio = rec.stop()
    finally:
        rec.close()  # covers a start() or a wait that raised; after stop() it waits for the stream
    if rec.interrupted:
        print("the microphone was interrupted, so nothing was written: try again", file=sys.stderr)
        return 1
    wav_path = out_dir / f"{args.name}.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    words = input("Expected keywords, space separated (script as it should appear): ").split()
    ratio = input("Expected latin_ratio, e.g. 0.4 for Hinglish (blank to skip): ").strip()
    lines = ([f"latin_ratio={float(ratio)}"] if ratio else []) + words
    (out_dir / f"{args.name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {wav_path} ({len(audio) / 16000:.1f}s) and {len(words)} keywords")
    return 0


def cmd_bench(args) -> int:
    import json

    from .bench import format_table, run_bench

    cfg = _cfg_from_args(args)
    read_vocabulary(cfg)
    rows = run_bench(cfg, Path(args.fixtures), make_transcriber(cfg), make_refiner(cfg))
    print(format_table(rows))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def cmd_vocab(args) -> int:
    cfg = _cfg_from_args(args)
    vocabulary = read_vocabulary(cfg)  # read once, reused below for --check
    if vocabulary.unreadable:
        return 1
    entries = vocabulary.prompt_terms()
    names = NameCorrector.from_vocabulary(vocabulary)
    prompt, dropped = hint_for(cfg, entries)
    print(f"prompt terms: {len(entries)}")
    print(f"dropped: {dropped}")
    print(f"prompt length: {len(prompt)} characters, about {word_pieces(prompt):.0f} word pieces "
          f"(the speech model reads the last {MODEL_READS})")
    if names.alias_count:
        print(f"aliases: {names.alias_count} (names: {names.name_count}, "
              f"ordinary words: {names.word_count})")
    # Latin aliases are mishearings: they correct but never enter the prompt (vocabulary.py).
    kept_out = vocabulary.corrector_only_alias_count()
    if kept_out:
        print(f"corrector-only aliases: {kept_out} (Latin spellings, not in the prompt)")
    print(f"prompt: {prompt}")
    if args.check:
        for entry in entries:
            if len(entry) > CHECK_WARN_CHARS:
                print(f"warning: entry longer than {CHECK_WARN_CHARS} characters: {entry!r}",
                      file=sys.stderr)
        for problem in names.problems:
            print(f"warning: {problem}", file=sys.stderr)
    return 0


def cmd_doctor(args) -> int:
    from .doctor import run_checks, sound_library

    cfg = _cfg_from_args(args)
    say_ollama_removed(cfg)
    checks = [*run_checks(cfg), sound_library()]
    fatal = False
    for c in checks:
        mark = "ok " if c.ok else ("WARN" if not c.fix else "FAIL")
        print(f"{mark:<5}{c.name:<17}{c.detail}" + (f"\n     fix: {c.fix}" if c.fix and not c.ok else ""))
        fatal |= (not c.ok and bool(c.fix))
    return 1 if fatal else 0


def _selftest_ui() -> int:
    """`selftest --ui`: build the menu bar app's menu, icons and windows without showing any of
    them, and read (never request) the permission statuses. No prompt, no microphone, no model."""
    if sys.platform != "darwin":
        print("selftest ui skipped: the menu bar app is macOS only")
        return 0
    from .app.ui import build_for_selftest, framework_problems, window_server_available

    if not window_server_available():
        # No windows can be made here, but the bundle can still be proven to hold the frameworks.
        problems = framework_problems()
        if problems:
            print("selftest ui FAILED: " + "; ".join(problems), file=sys.stderr)
            return 1
        print("selftest ui skipped (windows): no window server in this session; the PyObjC "
              "frameworks and symbols are present")
        return 0
    problems = build_for_selftest()
    if problems:
        print("selftest ui FAILED: " + "; ".join(problems), file=sys.stderr)
        return 1
    print("selftest ui ok: menu, icons, guide, report and Sayso windows and the recording bar "
          "built, nothing shown")
    return 0


def cmd_app(args) -> int:
    """Run the menu bar app from a terminal (what double-clicking Sayso.app does)."""
    if sys.platform != "darwin":
        print("the menu bar app needs macOS; use `sayso run` here", file=sys.stderr)
        return 2
    from .app.ui import run_app

    return run_app()


def cmd_selftest(args) -> int:
    """Hidden build check: the imports a dictation needs, without loading a speech model. The
    small Silero VAD model (inside faster-whisper) runs once on silence, to prove onnxruntime's
    telemetry is off (see `_selftest_onnxruntime_telemetry`), and huggingface_hub must have taken
    Sayso's defaults for its telemetry and its saved token (`_selftest_huggingface_hub`).

    `--ui` instead builds the menu bar app's objects headless (see `_selftest_ui`).

    `--expect-stub` is what the app build runs: it asserts that the `av` module faster-whisper
    imported is the Sayso stand-in and not real PyAV. `--expect-whispercpp` asserts that pywhispercpp
    imports and its Metal library is present, `--expect-llama` that llama-cpp-python imports with
    Metal offload (the Smart tier), and `--expect-bundled-model` that the offline
    installer's model is inside the app. No speech or clean-up model is ever loaded.
    """
    if args.ui:
        return _selftest_ui()
    import numpy as np

    import faster_whisper  # noqa: F401
    import faster_whisper.audio  # noqa: F401  (the module-level `import av` lives here)
    import faster_whisper.transcribe  # noqa: F401
    import faster_whisper.vad  # noqa: F401
    import av

    telemetry = _selftest_onnxruntime_telemetry() or _selftest_huggingface_hub()
    if telemetry:
        print(f"selftest FAILED: {telemetry}", file=sys.stderr)
        return 1
    if args.expect_stub and not str(getattr(av, "__version__", "")).endswith("sayso-stub"):
        print(f"selftest FAILED: av is not the Sayso stub ({getattr(av, '__file__', '?')})",
              file=sys.stderr)
        return 1
    from .stt.base import WHISPER_SR, to_16k
    from .stt.chunking import should_chunk
    from .stt.whisper_local import WhisperLocalTranscriber

    WhisperLocalTranscriber("tiny", "int8", "", 5, model_factory=lambda *a, **k: None)
    audio = to_16k(np.zeros(8000, dtype=np.float32), 8000)
    should_chunk(len(audio) / WHISPER_SR, True, "hi", "cpu")
    print("selftest ok: faster-whisper imports, av stand-in, onnxruntime and huggingface_hub "
          "telemetry off" if args.expect_stub else
          "selftest ok: faster-whisper imports, onnxruntime and huggingface_hub telemetry off")
    code = _selftest_whispercpp(args)
    return code or _selftest_llama(args)


def _selftest_onnxruntime_telemetry() -> str:
    """Prove onnxruntime's built-in usage telemetry is off: the variable is set, onnxruntime was
    not loaded before the sayso package set it, and a real session (the Silero VAD model that
    ships inside faster-whisper, run on a few silent frames) writes nothing to the telemetry
    folder in the home folder. Takes well under a second. Returns the problem, or ""."""
    import sayso

    if os.environ.get("ORT_DISABLE_TELEMETRY") != "1":
        return "onnxruntime telemetry is not switched off (ORT_DISABLE_TELEMETRY)"
    if sayso.ORT_LOADED_FIRST:
        return "onnxruntime was loaded before sayso switched its telemetry off"
    folder = _onnxruntime_session_wrote_telemetry()
    return f"an onnxruntime session wrote telemetry data to {folder}" if folder else ""


def _selftest_huggingface_hub() -> str:
    """Prove huggingface_hub took the two defaults the sayso package sets (its telemetry off, no
    saved token sent; see sayso/__init__.py): it reads them once, when it is first imported, so a
    module that imports it before sayso would leave both on. A value the person has set
    themselves is not judged. Returns the problem, or ""."""
    from huggingface_hub import constants

    for name in ("HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        if os.environ.get(name) == "1" and not getattr(constants, name):
            return f"huggingface_hub was loaded before sayso set {name}"
    return ""


def _onnxruntime_session_wrote_telemetry() -> str:
    """Run one real onnxruntime session and return the telemetry folder if the session wrote to
    it, or "" if it did not."""
    from pathlib import Path

    folder = Path.home() / "Library" / "Application Support" / "Microsoft" / "DeveloperTools" / ".onnxruntime"

    def snapshot() -> dict[str, float]:
        try:
            return {str(p): p.stat().st_mtime for p in folder.rglob("*")}
        except OSError:
            return {}

    before = snapshot()
    import numpy as np
    from faster_whisper.vad import get_vad_model

    get_vad_model()(np.zeros(512 * 4, dtype=np.float32))
    return str(folder) if snapshot() != before else ""


def _selftest_llama(args) -> int:
    """The Smart tier's half of the selftest: llama-cpp-python and its libraries import inside the
    frozen app, and GPU offload (Metal) is built in. No model is loaded and nothing is generated.
    The import is real only with `--expect-llama` (the first one on a Mac can spend many seconds
    preparing Metal's shaders); without it the line only says whether the package is installed."""
    from .refine import smart

    if not args.expect_llama:
        import importlib.util

        found = importlib.util.find_spec("llama_cpp") is not None
        print(f"selftest llama.cpp: llama-cpp-python {'installed' if found else 'not installed'} "
              f"(not imported; use --expect-llama to import it)")
        return 0
    problem = smart.runtime_problem()
    if problem:
        print(f"selftest llama.cpp: llama-cpp-python did not import ({problem})")
    else:
        print(f"selftest llama.cpp: llama-cpp-python {smart.llama_version() or '?'} imports, "
              f"Metal {'present' if smart.metal_available() else 'MISSING'}")
    if problem or not smart.metal_available():
        print("selftest FAILED: llama.cpp is not usable in this build", file=sys.stderr)
        return 1
    return 0


def _selftest_whispercpp(args) -> int:
    """The whisper.cpp half of the selftest: pywhispercpp and its libraries import inside the
    frozen app, and the Metal library is there. No model is loaded and no GPU is started.
    Required with `--expect-whispercpp`; otherwise only reported, so a source install without the
    extra still passes."""
    from .stt import whispercpp
    from .stt.models import bundled_model_path, DEFAULT_MODEL

    problem = whispercpp.pywhispercpp_import_problem()
    metal = whispercpp.metal_library_present()
    if problem:
        print(f"selftest whisper.cpp: pywhispercpp did not import ({problem})")
    else:
        print(f"selftest whisper.cpp: pywhispercpp {whispercpp.pywhispercpp_version() or '?'} "
              f"imports, Metal library {'present' if metal else 'MISSING' if metal is False else 'not found'}")
    if args.expect_whispercpp and (problem or not metal):
        print("selftest FAILED: whisper.cpp is not usable in this build", file=sys.stderr)
        return 1
    if args.expect_bundled_model:
        if bundled_model_path(DEFAULT_MODEL) is None:
            print(f"selftest FAILED: {DEFAULT_MODEL} is not inside the app", file=sys.stderr)
            return 1
        print(f"selftest whisper.cpp: {DEFAULT_MODEL} is bundled in the app")
    return 0


def cmd_init(args) -> int:
    """Write a starter config with the privacy retention defaults."""
    _cfg_from_args(args)  # validate: init must not bless a broken config
    config_path = Path(args.config) if args.config else config_module.DEFAULT_CONFIG_PATH
    try:
        written = seed_config(config_path)
    except OSError as exc:
        return _cannot_write(config_path, exc)
    if written:
        print(f"wrote {config_path} with the privacy retention defaults "
              f"(recordings 3 days, history 90 days)")
    else:
        print(f"{config_path} already exists and was left untouched. "
              f"To change retention add recordings_days and history_days under [history] "
              f"(0 keeps everything).")
    return 0


def _leftover_files(count: int) -> str:
    return f"{count} leftover file{'' if count == 1 else 's'}"


def cmd_wipe(args) -> int:
    """Delete history.jsonl and every recording, after asking. Also the file that a rewrite of the
    history leaves behind when it is cut short: it holds dictations too.

    `sayso run` should be stopped first; the command ignores `history.enabled` because it is
    about removing data that was already written, not about whether new dictation records.
    """
    cfg = _cfg_from_args(args)
    history = make_history(cfg)
    entries, recordings, leftovers, left_alone = history.count()
    empty = not (entries or recordings or leftovers or left_alone)
    if not empty and not args.yes:
        what = (f"{entries} history entries, {recordings} recordings and "
                f"{_leftover_files(leftovers)} of the history" if leftovers
                else f"{entries} history entries and {recordings} recordings")
        prompt = (f"This deletes {what} from "
                  f"{history.path.parent}. Config and vocabulary are not touched. "
                  f"Type yes to continue: ")
        try:
            answer = input(prompt)
        except EOFError:
            print("cancelled, nothing deleted")
            return 1
        if answer.strip().lower() != "yes":
            print("cancelled, nothing deleted")
            return 1
    try:
        if empty:   # the running app may still hold a text that has no line
            history.start_anew()
            print("nothing to wipe")
            return 0
        removed_entries, removed_recordings, removed_leftovers, left_alone = history.wipe()
    except WipeLockError as e:
        print(f"could not lock {e.lock_path}; nothing was deleted "
              f"({entries} history entries, {recordings} recordings"
              f"{', ' + _leftover_files(leftovers) if leftovers else ''} remain)", file=sys.stderr)
        return 1
    print(f"wiped: {removed_entries} history entries, {removed_recordings} recordings"
          f"{', ' + _leftover_files(removed_leftovers) if removed_leftovers else ''}")
    if left_alone > 0:
        print(f"left alone: {left_alone} (not a regular file, or could not be deleted)")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sayso", description="Local-first Hinglish dictation")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--config", help="path to config.toml")
        sp.add_argument("--set", action="append", metavar="key=value", help="override, e.g. refine.backend=none")

    a = sub.add_parser("app", help="run the menu bar app (what double-clicking Sayso.app does)")
    a.set_defaults(fn=cmd_app)
    r = sub.add_parser("run", help="listen for the hotkey and dictate")
    common(r)
    r.add_argument("--no-history", action="store_true", help="do not write history.jsonl this session")
    r.set_defaults(fn=cmd_run)
    o = sub.add_parser("once", help="process one WAV file")
    common(o); o.add_argument("--file", required=True); o.add_argument("--print", action="store_true")
    o.set_defaults(fn=cmd_once)
    last = sub.add_parser("last", help="copy the last successful dictation to the clipboard")
    common(last); last.set_defaults(fn=cmd_last)
    sty = sub.add_parser("styles", help="list per-app clean-up modes and the app in front now")
    common(sty)
    sty.add_argument("--wait", type=float, default=0.0, metavar="SECONDS",
                     help="wait this long before reading the front app, to switch to it first")
    sty.set_defaults(fn=cmd_styles)
    sts = sub.add_parser("stats", help="how often you said a dictation again within 30 s "
                                       "(counts only, no text)")
    common(sts)
    sts.add_argument("--reset", action="store_true", help="set these counts back to zero")
    sts.set_defaults(fn=cmd_stats)
    f = sub.add_parser("record-fixture", help="record a test clip into tests/fixtures")
    f.add_argument("name"); f.add_argument("--seconds", type=float, default=10.0)
    f.add_argument("--dir", default="tests/fixtures"); f.set_defaults(fn=cmd_record_fixture)
    b = sub.add_parser("bench", help="latency, keyword recall, and script mix over fixtures")
    common(b); b.add_argument("--fixtures", default="tests/fixtures"); b.add_argument("--json")
    b.set_defaults(fn=cmd_bench)
    d = sub.add_parser("doctor", help="check permissions, models, mic level, and memory")
    common(d); d.set_defaults(fn=cmd_doctor)
    st = sub.add_parser("selftest", help=argparse.SUPPRESS)
    st.add_argument("--expect-stub", action="store_true")
    st.add_argument("--expect-whispercpp", action="store_true")
    st.add_argument("--expect-bundled-model", action="store_true")
    st.add_argument("--expect-llama", action="store_true")
    st.add_argument("--ui", action="store_true")
    st.set_defaults(fn=cmd_selftest)
    v = sub.add_parser("vocab", help="show the custom vocabulary and the effective prompt")
    common(v)
    v.add_argument("--check", action="store_true", help="warn about entries longer than 40 characters")
    v.set_defaults(fn=cmd_vocab)
    i = sub.add_parser("init", help="write a starter config with the privacy retention defaults")
    common(i); i.set_defaults(fn=cmd_init)
    w = sub.add_parser("wipe", help="delete history.jsonl and every recording, after asking")
    common(w); w.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    w.set_defaults(fn=cmd_wipe)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code = args.fn(args)
    except (ValueError, tomllib.TOMLDecodeError) as e:
        # A typo in config.toml or in --set is a message, not a traceback. TOMLDecodeError is
        # a ValueError subclass; both are named so the intent survives a future refactor.
        print(f"config error: {e}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
