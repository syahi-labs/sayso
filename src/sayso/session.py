"""The state machine. Owns no hardware; everything is injected so it runs in tests without a mic.

Public methods never raise: the caller is the pynput listener thread, and an exception there
kills the hotkey silently. Every method body runs under _guarded."""
from __future__ import annotations

import dataclasses
import sys
import threading
import time
import traceback
from typing import Callable

import numpy as np

from .config import Config
from .live import make_live
from .names import NameCorrector
from .original import FAILED as ORIGINAL_FAILED, NO_ORIGINAL, UseOriginal, Used, same_words
from .pipeline import (SKIP_SHORT_CLEAN, finalize, name_step, roman_original, script_step,
                       wants_roman)
from . import status
from .recorder import (LAST_SOUND_WAIT_S, MIC_GRANTED, MIC_NO_SOUND_HINT, MIC_STALL_HINT,
                       MIC_STUCK_HINT, MicOpenAborted, MicOpenTimeout)
from .status import REFUSED
from .stt.remote import FALLBACK_NAME
from .styles import StyleResolver
from .textnorm import normalize
from .textstats import implausible_rate

IDLE, RECORDING, PROCESSING = "IDLE", "RECORDING", "PROCESSING"
# What Session.paste_text did.
(PASTED, PASTE_BLANK, PASTE_CLOSING, PASTE_BUSY, PASTE_NOT_PASTED, PASTE_COPIED, PASTE_LIMITED,
 PASTE_NOT_ALLOWED) = ("pasted", "blank", "closing", "busy", "not_pasted", "copied", "limited",
                       "not_allowed")
# The three that left the text on the clipboard, by what the injector said.
_COPIED = {status.COPIED_NO_FIELD: PASTE_COPIED, status.COPIED_LIMITED: PASTE_LIMITED,
           status.COPIED_NOT_ALLOWED: PASTE_NOT_ALLOWED}

__all__ = ["IDLE", "MIC_NO_SOUND_HINT", "MIC_STALL_HINT", "PROCESSING", "RECORDING", "Session"]

# How long a recording has to have been running, counted from the key press (so the time the
# stream took to open is part of it), before having delivered nothing counts as a broken
# microphone rather than as a press too quick to catch anything.
MIN_MIC_OPEN_SECONDS = 0.5

# The wait for a press's first block is sliced this finely when Esc can cut it short.
FRAME_WAIT_SLICE_S = 0.025

# The least a press waits for its first block once the device is running, even when opening it
# used up nearly all of `stall_seconds`: a device that has just started delivers one buffer
# (10 to 50 ms) later, and must not be called dead before it had the chance.
FIRST_FRAME_FLOOR_S = 0.25

# The post-release buffer is waited out in slices this long, so an Esc during the buffer is
# acted on within 25 ms instead of at the end of it.
POST_RELEASE_SLICE_S = 0.025


def _thread_runner(fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, name="sayso-pipeline", daemon=True).start()


class Session:
    def __init__(self, cfg: Config, recorder, transcriber, refiner, injector, history, sounds,
                 run_async: Callable[[Callable[[], None]], None] | None = None,
                 clock: Callable[[], float] = time.perf_counter,
                 on_record: Callable[[dict], None] | None = None,
                 on_idle: Callable[[], None] | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 names: NameCorrector | None = None,
                 styles: StyleResolver | None = None,
                 mic_status: Callable[[], str | None] | None = None,
                 originals: UseOriginal | None = None,
                 live=None) -> None:
        self.cfg = cfg
        # What macOS says about the microphone grant (recorder.mic_authorization), asked only
        # when a press heard nothing, to tell a missing grant from a silent device. None: unknown.
        self.mic_status = mic_status
        # Picks the clean-up mode from the frontmost app, once per recording, at its start.
        self.styles = styles or StyleResolver(cfg.refine.apps, cfg.refine.mode)
        # The mode captured when the current recording started; read when it stops. Never the
        # app itself: the bundle id is not kept anywhere.
        self._record_mode: str | None = None
        # Corrects known names in the text this session pastes: its own finalize (local STT, or
        # the local fallback when the remote server was down) and a server-finalized text too,
        # since the server's vocabulary file can differ from this one.
        self.names = names
        self.recorder, self.transcriber, self.refiner = recorder, transcriber, refiner
        self.injector, self.history, self.sounds = injector, history, sounds
        # The last paste and the words before its clean-up, in memory only, for Use Original
        # (original.py). Only the menu bar app gives one (app/engine.py), as only it has a way to
        # ask for the original; without one nothing is kept.
        self.originals = originals
        self.run_async = run_async or _thread_runner
        self.clock = clock
        self.sleep = sleep
        self.on_record = on_record
        # Called once the worker has put the session back to IDLE. The auto hotkey binding uses
        # it to replay a press that arrived while we were PROCESSING; it hands the work to its
        # dispatcher, so nothing of the binding's runs on the pipeline thread.
        self.on_idle = on_idle
        self.state = IDLE
        # Set once, by close(), and never cleared: a dictation still in flight when the
        # process is shutting down must not START pasting. Checked right before process_audio
        # would otherwise call the injector, so a Ctrl+C landing mid-dictation cannot land its
        # text in whatever the user's terminal focus happens to be (a shell prompt among them,
        # where multi-line text can execute rather than merely appear). The exact rule, and the
        # reason for _inject_lock below: a paste already in progress when close() is called
        # completes (inject() itself may not be interruptible, and cutting it off partway could
        # be worse than letting it finish); nothing new starts once close() has returned.
        self._closing = False
        # Guards the read of _closing and the injector.inject() call together, and close() sets
        # _closing under this same lock: without it, the worker could read _closing as False a
        # moment before close() sets it true, then still call inject() after close() returned,
        # exactly the paste-after-shutdown this flag exists to prevent. With it, close() either
        # sets the flag before the worker's check (the common case) or blocks until an
        # already-in-progress inject() call finishes first (the rule above), never in between.
        self._inject_lock = threading.Lock()
        # A Condition, not a plain Lock: `wait_idle` needs to block on the same lock every
        # other method already takes for mutual exclusion, until the worker thread's own
        # `finally` notifies it that PROCESSING has cleared. Every existing `with self._lock:`
        # block keeps working unchanged, since Condition is a context manager over its own
        # internal lock.
        self._lock = threading.Condition()
        # Transcribe while talking (`stt.transcribe_while_talking`, see live.py): the background
        # decoder, None when the setting is off or the backend cannot use it, and the current
        # recording's share of its work. The decoder is read once, as a recording starts, so the
        # app can swap it at any time (`set_transcribe_while_talking`). The take is set and taken
        # under `_lock`, and every way a recording ends without a transcript cancels it.
        self.live = live if live is not None else make_live(cfg, transcriber)
        self._live_take = None
        recorder.on_limit = self.stop_recording
        recorder.on_warn = self._cap_warning

    # ---- public API: each one is guarded ----------------------------------------------------

    def toggle(self, abort_if: Callable[[], bool] | None = None) -> None:
        """Start or stop. `abort_if` is the same Esc check `start_recording` takes, for a
        toggle that starts a recording."""
        self._guarded(lambda: self._toggle(abort_if))

    def start_recording(self, quiet_if: Callable[[], bool] | None = None,
                        defer_cue: bool = False,
                        abort_if: Callable[[], bool] | None = None) -> None:
        """Arm a recording. `quiet_if`, when it answers True once audio is flowing, skips the
        start cue: the hotkey layer passes one so a press that turned into a keyboard shortcut
        (Fn+arrow) does not announce a recording it is about to discard. `defer_cue` skips it
        here altogether; the caller plays it later with `start_cue`. `abort_if` is polled while
        the press waits for the microphone to open and then for its first block (one budget of
        `audio.stall_seconds` for both, counted from the press), and ends that wait as soon as
        it answers True: the hotkey layer passes one that sees Esc, whose queued cancel would
        otherwise sit behind the wait."""
        self._guarded(lambda: self._start_recording(quiet_if, defer_cue, abort_if))

    def start_cue(self, quiet_if: Callable[[], bool] | None = None) -> None:
        """The start cue a `defer_cue` start left out, if that recording is still running and
        `quiet_if` does not object."""
        self._guarded(lambda: self._start_cue(quiet_if))

    def stop_recording(self, post_release_ms: float | None = None,
                       should_abort: Callable[[], bool] | None = None) -> None:
        """Stop and process. `post_release_ms` keeps capturing for that long first.

        Push-to-talk ends on a key release the user reliably performs a little early, which
        clips the last word; the buffer is the smallest fix for that. Default
        None means the caller wants no buffer at all, which is every caller but a push-to-talk
        stop: the duration cap, Esc, toggle mode and a deliberate tap-to-stop all mean "now". Toggle
        mode and a tap still wait for the sound that is on its way (`LAST_SOUND_WAIT_S`).

        `should_abort` is polled during the buffer and abandons it (leaving the recording
        armed for whoever asked) when it answers True. The hotkey layer passes one because Esc
        cannot reach this session any other way while the buffer is running: the wait happens
        on the dispatcher's single worker thread, which is the thread the queued cancel would
        have to run on."""
        self._guarded(lambda: self._stop_recording(post_release_ms, should_abort))

    def busy_press(self) -> None:
        """A press that arrived while the last dictation is still being transcribed. Nothing is
        recorded: the press is dropped, with a short cue and a `busy` record so the app can say
        why. The auto hotkey binding calls this instead of starting anything."""
        self._guarded(self._report_busy)

    def cancel(self) -> None:
        self._guarded(self._cancel)

    def discard(self) -> None:
        """Drop a live recording without a trace: no cue, no history line, no output.

        For a press that was never a dictation, such as Fn+arrow under a one-key chord. Esc is
        a decision the user wants confirmed, so it stays `cancel`; this is the quiet path."""
        self._guarded(self._discard)

    def close(self) -> None:
        """Hand the microphone back. Best effort, and safe to call on any state.

        Also the one-way switch that tells a dictation still PROCESSING on another thread not
        to START pasting once it gets there (see _closing and _inject_lock in __init__ for the
        exact rule: an already-in-progress paste still completes). Set under the same lock
        process_audio checks and injects under, before recorder.close() below, so it takes
        effect even if that call raises or blocks."""
        with self._inject_lock:
            self._closing = True
        self._drop_live()
        if self.live is not None:
            try:
                self.live.close()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                pass
        # The clipboard first: it is quick and cannot block on audio, while closing a wedged
        # device can, and the force-exit may then end the process before anything after it.
        flush = getattr(self.injector, "flush", None)   # a clipboard restore still waiting
        if flush is not None:
            try:
                flush()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.recorder.close()
        except Exception:  # noqa: BLE001 - shutdown must not raise; the force-exit is the guarantee
            pass

    def paste_text(self, text: str, original: str | None = None,
                   interrupted: bool = False) -> str:
        """Paste `text` again (the menu's Paste Last Transcript), by the same rules as a
        dictation's own paste: under `_inject_lock`, never after close(), and only while no
        dictation is under way. Returns PASTED, PASTE_COPIED when no text field had the focus,
        PASTE_LIMITED when macOS allows Sayso for chosen apps only and PASTE_NOT_ALLOWED when it
        does not allow it at all (in these three the text is on the clipboard, for Command-V), or
        why not: PASTE_BLANK, PASTE_CLOSING, PASTE_BUSY, or PASTE_NOT_PASTED when the injector
        says it did not paste.

        `original` is the text before clean-up as Use Original puts it back (`roman_original`),
        when the caller has it (a History row), so Use Original can replace this paste too;
        without it, the last paste's original is kept when this is the same text again.
        `interrupted`: the microphone was interrupted in the dictation of `original`
        (status.interrupted). It is kept with those words, so Use Original says it of them;
        without `original` the last paste's word stays with its own words."""
        if not text.strip():
            return PASTE_BLANK
        with self._inject_lock:
            if self._closing:
                return PASTE_CLOSING
            if self.state != IDLE:
                return PASTE_BUSY
            outcome = self.injector.inject(text)
            if outcome is False:
                return PASTE_NOT_PASTED
            self._remember(text, original, outcome, interrupted)
            return _COPIED.get(outcome, PASTED)

    def use_original(self, text: str | None = None, original: str | None = None, *,
                     in_place: bool = True) -> Used:
        """Use Original: the words before clean-up in place of the last paste when Sayso can see
        that paste is still exactly where it put it, else on the clipboard (original.py has the
        rules). By the same rules as a paste: under `_inject_lock`, never after close(), and
        only while no dictation is under way (outcome PASTE_CLOSING or PASTE_BUSY). `text` and
        `original` name a History row's dictation, its original as it goes back
        (`roman_original`); `in_place` False only copies. Never raises (outcome original.FAILED)
        and never logs any text."""
        try:
            with self._inject_lock:
                if self._closing:
                    return Used(PASTE_CLOSING)
                if self.state != IDLE:
                    return Used(PASTE_BUSY)
                if self.originals is None:
                    return Used(NO_ORIGINAL)
                return self.originals.use(self.injector, text, original, in_place=in_place)
        except Exception:  # noqa: BLE001 - the clipboard could not be written
            return Used(ORIGINAL_FAILED)

    def roman_original(self, original: str) -> str:
        """A dictation's words before clean-up as Use Original puts them back when that dictation
        wrote its Hindi words in Roman script (pipeline.roman_original), with the Dictionary as it
        is now. Its caller knows whether it did: from this dictation's settings, or from its
        record in History (history.wrote_roman), which a History row and Paste Last Transcript
        read before they hand an original to `paste_text` or `use_original`. Never raises, as it
        runs right after a paste: on a bug, the original as it was heard."""
        try:
            return roman_original(original, getattr(self.names, "kept_words", ()))
        except Exception:  # noqa: BLE001 - it must never cost the paste that already happened
            return original

    def _remember(self, text: str, original: str | None, outcome,
                  interrupted: bool = False) -> None:
        """After a paste, under `_inject_lock`: what Use Original may replace, and whether the
        microphone was interrupted in the dictation of `original`. `original` None: the one
        already kept, with its word, when this is the last paste's text again. Where the selection
        started right before the paste (a number the injector's focus question already read) is
        taken off the injector here, so nothing else keeps it, and goes with the paste. Takes no
        time (the field is looked at later, off this path) and is best effort: it must never cost
        the paste that already happened."""
        originals = self.originals
        try:
            start = getattr(self.injector, "paste_start", None)
            if start is not None:
                self.injector.paste_start = None
            if originals is None:
                return
            if original is None:
                kept = originals.kept_for(text)
                original, interrupted = kept if kept is not None else (None, False)
            originals.remember(text, original, in_field=outcome not in status.ON_CLIPBOARD,
                               start=start, interrupted=interrupted)
        except Exception:  # noqa: BLE001
            pass

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until PROCESSING has cleared, or `timeout` seconds pass; True either way
        except on a timeout that ran out first.

        `cmd_run` calls this on its way out. A daemon pipeline thread is killed outright the
        instant the interpreter starts finalizing the process, before its own `finally` gets a
        chance to run: a Ctrl+C that reaches `run_hotkey_loop` while a long dictation is still
        PROCESSING on that thread used to let `cmd_run` return, and the process exit that
        followed, right out from under it, discarding a history record the worker had not
        written yet even though the server had already finished and logged the request. This
        blocks the thread that is about to let the process die instead, until the worker's own
        `finally` (see `_stop_recording`) notifies it that PROCESSING has cleared -- bounded, so
        a genuinely wedged pipeline still lets the process go instead of hanging it forever."""
        with self._lock:
            return self._lock.wait_for(lambda: self.state != PROCESSING, timeout=timeout)

    def process_audio(self, audio: np.ndarray, save_audio: bool = True,
                      mode: str | None = None, mic_ms: dict | None = None,
                      live=None, keyup: float | None = None, interrupted: str = "") -> dict:
        """`mode` is the clean-up mode captured when recording started; None means refine.mode.
        `mic_ms` holds the microphone's start-up timings for this recording (`mic_open`, from the
        press to the stream running, and `mic_first_frame`, to its first block); they go in
        `latency_ms` beside the others, numbers only. `live` is the recording's
        transcribe-while-talking take, if any: finished here or, on any other way out,
        cancelled. `keyup` (this session's clock) is when the stop was asked for; the time from
        it to the paste goes in `latency_ms.keyup_to_paste`. `interrupted` is what interrupted the
        microphone in this recording (`Recorder.interrupted`), "" for nothing."""
        box = [live]
        try:
            return self._process_audio(audio, save_audio, mode, mic_ms, box, keyup, interrupted)
        finally:
            if box[0] is not None:
                try:
                    box[0].cancel()
                except Exception:  # noqa: BLE001 - background work is never worth a failure
                    pass

    def _process_audio(self, audio: np.ndarray, save_audio: bool, mode: str | None,
                       mic_ms: dict | None, live_box: list, keyup: float | None,
                       interrupted: str) -> dict:
        t0 = self.clock()
        sr = self.cfg.audio.sample_rate
        audio_s = round(len(audio) / sr, 3)
        mode = mode or self.cfg.refine.mode
        refine_cfg = (self.cfg.refine if mode == self.cfg.refine.mode
                      else dataclasses.replace(self.cfg.refine, mode=mode))
        rec: dict = {"audio_s": audio_s, "mode": mode,
                     "stt_backend": getattr(self.transcriber, "name", "?"),
                     "refine_backend": getattr(self.refiner, "name", "?"),
                     "latency_ms": {k: v for k, v in (mic_ms or {}).items() if v is not None}}
        if interrupted:
            rec[status.INTERRUPTED] = interrupted
        if save_audio:
            self._keep_audio(rec, audio, sr)
        try:
            if audio_s < self.cfg.audio.min_seconds:
                return self._finish(rec, "empty", t0)
            t = self.clock()
            try:
                live, live_box[0] = live_box[0], None
                if getattr(self.transcriber, "supports_mode", False):
                    if live is not None:
                        live.cancel()
                    transcript = self.transcriber.transcribe(audio, sr, self.cfg.stt.language,
                                                             mode=mode)
                elif live is not None:
                    # The transcriber and language of this moment, as the path without it uses:
                    # if either changed since the recording started, no background piece is used.
                    transcript, stats = live.finish(audio, sr, self.transcriber,
                                                    self.cfg.stt.language)
                    if stats.worked:
                        # Counts and short reason words only, never text. A short dictation,
                        # which the background does not touch, gets no entry (PRIVACY.md).
                        rec["live"] = stats.record()
                        rec["latency_ms"]["live_wait"] = stats.wait_ms
                else:
                    transcript = self.transcriber.transcribe(audio, sr, self.cfg.stt.language)
            finally:
                # Only a remote transcriber has last_busy_retry, so a local-only record never
                # grows the key. A flag, never text: True when the server answered 503
                # server_busy and the client waited and retried once. In a `finally` so it is
                # also on the record when the transcribe raised (remote_fallback = false and
                # the retry failed too): the error record still says a retry happened.
                busy = getattr(self.transcriber, "last_busy_retry", None)
                if isinstance(busy, bool):
                    rec["busy_retry"] = busy
                # Same rule for the wait-for-ready after a loading or restarting server
                # (stt/remote.py): a bool, True when /health was polled, whatever came of it.
                waited = getattr(self.transcriber, "last_ready_wait", None)
                if isinstance(waited, bool):
                    rec["ready_wait"] = waited
            rec["latency_ms"]["stt"] = int((self.clock() - t) * 1000)
            rec["raw"], rec["language"] = transcript.text, transcript.language
            if transcript.backend and transcript.backend != rec["stt_backend"]:
                # A transcriber that answered under a different name fell back (remote
                # whisper to local). Say so on the record, with the reason, or an outage
                # reads as an ordinary dictation that was merely slow. Its own field:
                # used_fallback/fallback_reason belong to the refiner and overloading them
                # would make a dead box look like a dead clean-up server.
                rec["stt_backend"] = transcript.backend
                stt_reason = getattr(self.transcriber, "last_reason", "")
                if stt_reason:
                    rec["stt_fallback_reason"] = stt_reason
            if transcript.avg_logprob is not None:
                rec["avg_logprob"] = transcript.avg_logprob
            if transcript.no_speech_prob is not None:
                rec["no_speech_prob"] = transcript.no_speech_prob
            if not transcript.text.strip():
                reason = getattr(self.transcriber, "last_reason", "")
                if reason:
                    rec["fallback_reason"] = reason
                return self._finish(rec, "empty", t0)
            # The local model stood in for an unavailable server and is unsure of what it heard
            # (for example a long clip decoded slowly on the CPU and pasted nonsense, at an
            # avg_logprob of about -1.5). Pasting a guess that bad is worse than pasting
            # nothing: the transcript stays in history (rec["raw"]) and the paste is skipped.
            # Before the refiner, which would only polish it. Only the fallback of a remote
            # backend is gated; a transcript with no score cannot be judged and goes through.
            floor = self.cfg.stt.fallback_min_avg_logprob
            if (transcript.backend == FALLBACK_NAME and transcript.avg_logprob is not None
                    and transcript.avg_logprob < floor):
                rec["injected"] = False
                # With history off nothing is saved, and the terminal line must not say it was.
                rec["history_saved"] = bool(getattr(self.history, "enabled", True))
                return self._finish(rec, "low_confidence", t0)
            if transcript.final_text is not None:
                # The server already ran the refiner and normalized. Record its outcome under
                # the same field names as a local refine, so history reads the same either way.
                rec["latency_ms"]["refine"] = transcript.refine_ms
                rec["used_fallback"] = transcript.used_fallback
                # refine_reason is recorded regardless of used_fallback: a repetition-loop trim
                # is a successful refine (used_fallback stays False) but still has a reason
                # worth keeping on the record and showing in the terminal line (format_record's
                # loop:trimmed tag). fallback_reason keeps its original meaning (non-empty only
                # on an actual fallback), but on an "ok" record (this branch and the matching
                # one below) the key itself is always written, empty string otherwise, so a
                # history.jsonl consumer that does rec["fallback_reason"] instead of rec.get(...)
                # still works on an ok record that never fell back. An "empty" or "error" record
                # (the earlier return paths above) still only sets this key when there is a
                # reason to report; this scoping is deliberate, not an oversight.
                rec["refine_reason"] = transcript.refine_reason
                rec["fallback_reason"] = transcript.refine_reason if transcript.used_fallback else ""
                rec["loop_trimmed"] = transcript.loop_trimmed
                collapsed_rate = transcript.collapsed_implausible_rate
                if transcript.refine_skipped:
                    rec["refine_skipped"] = transcript.refine_skipped
                rec["refine_backend"] = f"server:{transcript.refine_backend or '-'}"
                final = transcript.final_text
                # The local vocabulary file is authoritative for local dictations: the server
                # may be running a different (older or shorter) file. Idempotent, so a text the
                # server already corrected passes through unchanged and is counted once (the
                # server's count); normalized again only when something changed, because a new
                # Latin last word changes which sentence-final mark is right.
                names_corrected = transcript.names_corrected
                final, local = name_step(final, refine_cfg, self.names)
                if local:
                    final = normalize(final)
                    names_corrected += local
                rec["names_corrected"] = names_corrected
                # The server writes Hindi in Devanagari whatever this Mac's setting is: the script
                # step runs here, after the names, as finalize runs it for a local one.
                # Capitals where finalize gives them: after the server's clean-up and on its
                # short-clean skip. None after a server fallback or when the server gave way to
                # other GPU work (refine_skipped "yield:gpu_busy"): its reply does not say whether
                # its Basic tier cleaned the text then (there is no fallback_basic on it), so a
                # Latin word there may have a capital that a Roman one does not get.
                capitalize = (not transcript.used_fallback
                              and transcript.refine_skipped in ("", SKIP_SHORT_CLEAN))
                written, roman = script_step(final, refine_cfg, self.names, capitalize)
                if roman is not None:
                    rec["romanized"], rec["roman_reason"] = roman.words, roman.reason
                if roman is not None or written != final:
                    final = normalize(written, roman=roman is not None)
            else:
                fin = finalize(transcript.text, refine_cfg, self.refiner, self.clock,
                               audio_s=audio_s, names=self.names)
                rec["latency_ms"]["refine"] = fin.refine_ms
                rec["used_fallback"] = fin.used_fallback
                rec["refine_reason"] = fin.reason
                rec["fallback_reason"] = fin.reason if fin.used_fallback else ""
                rec["loop_trimmed"] = fin.loop_trimmed
                rec["fallback_basic"] = fin.fallback_basic
                collapsed_rate = fin.collapsed_implausible_rate
                rec["names_corrected"] = fin.names_corrected
                if wants_roman(refine_cfg):
                    rec["romanized"], rec["roman_reason"] = fin.romanized, fin.roman_reason
                if fin.skipped:
                    rec["refine_skipped"] = fin.skipped
                final = fin.text
            rec["refined"] = final
            # Computed here from what is about to be pasted, so it covers a local and a remote
            # dictation alike. A warning only: the text is never altered because of it.
            # Measured on the raw text as well as the pasted one: a whole-utterance collapse
            # shortens the latter and would hide the rate that licensed it.
            if collapsed_rate:
                rec["collapsed_implausible_rate"] = True
            if collapsed_rate or implausible_rate(audio_s, transcript.text) \
                    or implausible_rate(audio_s, final):
                rec["implausible_rate"] = True
            # The check and the inject() call share close()'s lock: this is what makes the rule
            # exact rather than a best-effort race. close() either sets _closing before this is
            # reached (the common Ctrl+C case: pasting now would land in whatever has focus, a
            # shell prompt among them, where multi-line text can execute rather than merely
            # appear -- skipped, the record is still worth keeping) or, if a paste was already
            # under way, waits for this block to finish first. Either way, nothing new ever
            # starts after close() has returned.
            with self._inject_lock:
                if self._closing:
                    rec["inject_skipped"] = "shutdown"
                    rec["injected"] = False
                elif not final.strip():
                    # Nothing left after clean-up (the whole dictation was fillers): there is
                    # nothing to paste, and it is not an error, so no error cue either.
                    rec["inject_skipped"] = "nothing_to_paste"
                    rec["injected"] = False
                else:
                    t = self.clock()
                    outcome = self.injector.inject(final)
                    done = self.clock()
                    refused = outcome in REFUSED   # macOS would have dropped Cmd+V: none went out
                    rec["latency_ms"]["inject"] = int((done - t) * 1000)
                    if keyup is not None and not refused:
                        rec["latency_ms"]["keyup_to_paste"] = int((done - keyup) * 1000)
                    # The clipboard snapshot is part of that time; kept on its own so a slow
                    # app that owns the clipboard shows up.
                    snap_ms = getattr(self.injector, "last_snapshot_ms", None)
                    if isinstance(snap_ms, (int, float)):
                        rec["latency_ms"]["clipboard_snapshot"] = snap_ms
                    rec["injected"] = not refused
                    if outcome in status.ON_CLIPBOARD:
                        # Refused, or Cmd+V went out but no text field had focus: the text is on
                        # the clipboard for the user to paste. The dictation itself went well, so
                        # its record is an "ok" one: that is what History and the last transcript
                        # go by.
                        rec["code"] = outcome
                    if outcome is not False:
                        # Use Original puts back the words before clean-up written as this
                        # dictation writes Hindi words, so the recording bar's check that their
                        # words differ from the paste's runs on the same script: a capital the
                        # clean-up gave a Hindi word is no reason to offer them. The record's raw
                        # text, for Show Original, stays as it was heard.
                        original = transcript.text
                        if wants_roman(refine_cfg):
                            original = self.roman_original(original)
                            if same_words(final, original):
                                rec["original_same"] = True   # nothing to offer: app/state.py
                        self._remember(final, original, outcome, status.interrupted(rec))
            return self._finish(rec, "ok", t0)
        except Exception as e:  # noqa: BLE001 - must return to IDLE no matter what
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["trace"] = traceback.format_exc(limit=3)
            return self._finish(rec, "error", t0)

    # ---- internals --------------------------------------------------------------------------

    def _guarded(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - nothing may reach the hotkey listener
            with self._lock:
                # A worker thread owns PROCESSING and clears it itself; stealing the state here
                # would let a new recording overlap an in-flight inject.
                recovered = self.state != PROCESSING
                was_recording = self.state == RECORDING
                if recovered:
                    self.state = IDLE
            if was_recording:
                # The microphone is open only while a dictation records: a failure that ends
                # the recording lets it go too, whatever raised.
                self._drop_live()
                try:
                    self.recorder.stop()
                except Exception:  # noqa: BLE001 - the recovery path may not raise either
                    pass
            if recovered:
                # Same rule as every other way back to IDLE: say so, or the hotkey layer would go
                # on believing in a recording that is over and need an extra press.
                self._went_idle()
            try:
                self.sounds.error()
            except Exception:  # noqa: BLE001 - the recovery path may not raise either
                pass
            self._record({"status": "error", "error": f"{type(e).__name__}: {e}",
                          "trace": traceback.format_exc(limit=3)})

    def _cap_warning(self) -> None:
        """Runs on the recorder's own thread, a few seconds before the duration cap. A cue and
        one stderr line (stdout may be piped, as in `once --print`); never raises."""
        try:
            with self._lock:
                if self.state != RECORDING:
                    return  # stopped or cancelled in the meantime: nothing left to warn about
            print(f"recording stops at {self.cfg.audio.max_seconds:.0f}s, "
                  f"{self.cfg.audio.cap_warning_s:.0f}s left", file=sys.stderr, flush=True)
            warn = getattr(self.sounds, "warn", None)
            if warn is not None:
                warn()
        except Exception:  # noqa: BLE001 - a missed warning is cosmetic
            pass

    def _toggle(self, abort_if: Callable[[], bool] | None = None) -> None:
        with self._lock:
            state = self.state
        if state == IDLE:
            self._start_recording(abort_if=abort_if)
        elif state == RECORDING:
            self._stop_recording()
        else:
            self._report_busy()

    def _report_busy(self) -> None:
        """Say that a press was dropped because a dictation is still being transcribed. Never
        starts anything, so it can never become a recording nobody stops."""
        busy = getattr(self.sounds, "busy", None) or getattr(self.sounds, "warn", None)
        if busy is not None:
            try:
                busy()
            except Exception:  # noqa: BLE001 - a missing cue is cosmetic
                pass
        self._record({"status": "busy", "code": status.BUSY})

    def _start_recording(self, quiet_if: Callable[[], bool] | None = None,
                         defer_cue: bool = False,
                         abort_if: Callable[[], bool] | None = None) -> None:
        with self._lock:
            state = self.state
            if state == IDLE:
                self.state = RECORDING   # claimed before the slow part, released if it fails
                self._record_mode = None
        if state == PROCESSING:
            self._report_busy()   # hold and toggle modes land here; auto mode calls busy_press
            return
        if state != IDLE:
            return
        # The microphone opens here, first thing, and outside the lock: opening a waking
        # Bluetooth headset can take a while, and every millisecond before the device runs is
        # speech that is not recorded. One budget, counted from here, covers the open and the
        # first block: a dead press costs `stall_seconds`, not that twice over.
        pressed = time.monotonic()
        try:
            if abort_if is None:
                self.recorder.start()
            else:
                self.recorder.start(abort_if=abort_if)
        except MicOpenAborted:
            # Esc while the device was still opening. The recorder has let go of it; the queued
            # cancel owns the outcome, exactly as for an Esc during the first-block wait.
            return
        except MicOpenTimeout:
            # The device never finished opening. Reported like a press that heard nothing; the
            # recorder has already disarmed and marked itself stale.
            self._report_dead_press(getattr(self.recorder, "open_timeout", None)
                                    or self.cfg.audio.stall_seconds)
            return
        except BaseException:
            with self._lock:
                self.state = IDLE   # no mode is kept; _guarded reports the failure
            raise
        # Anything that raises from here on reaches _guarded with the state still RECORDING,
        # and _guarded lets the microphone go before it reports the failure.
        self._begin_live()
        # The front app is read after the open, while it is still the app the user is
        # dictating into (the paste happens later).
        mode = self.styles.mode_now()
        with self._lock:
            if self.state == RECORDING:
                self._record_mode = mode
        # The stream is already open and running, but arming is not the same as capturing: the
        # cue has to wait for a block to actually land, or it says "go" while the buffer is
        # still empty and the first words of the sentence are lost. Off the listener thread by
        # construction (the dispatcher owns this call).
        if not self._wait_for_frames(abort_if, pressed):
            return
        with self._lock:
            if self.state != RECORDING:
                # A cap, an Esc or a release landed while we were waiting. Whoever did that owns
                # the outcome; a start cue now would announce a recording that is already over.
                return
        if abort_if is not None and abort_if():
            return  # Esc landed as the first block did: its queued cancel owns the outcome
        if defer_cue or (quiet_if is not None and quiet_if()):
            return  # cue later, or never: a combo key landed and the discard is silent
        self._play_start_cue()

    def _start_cue(self, quiet_if: Callable[[], bool] | None = None) -> None:
        with self._lock:
            if self.state != RECORDING:
                return  # cancelled, discarded, capped or stopped: nothing to announce
        if quiet_if is not None and quiet_if():
            return
        self._play_start_cue()

    def _play_start_cue(self) -> None:
        # A cue that raises reaches _guarded with the state RECORDING, which stops the recorder
        # (and so lets the microphone go) before it resets the state to IDLE.
        self.sounds.start()

    def _wait_for_frames(self, abort_if: Callable[[], bool] | None = None,
                         pressed: float | None = None) -> bool:
        """True once the armed recording is really capturing; otherwise report and go IDLE.

        Nothing coming out of the microphone is reported on the press, instead of after the user
        has finished a sentence into a dead stream. With `abort_if` the wait is sliced and ends
        early, returning False with the recording still armed, once it answers True: the Esc
        that made it True has a cancel queued behind this call, and that cancel owns the
        outcome.

        `pressed` is when the press began (time.monotonic): the wait gets whatever is left of
        `stall_seconds` after the open, so the open and the first block share one budget, but
        never less than FIRST_FRAME_FLOOR_S. LAST_SOUND_WAIT_S comes on top: a first sound that
        the microphone had in time may still be on its way to us."""
        wait_ready = getattr(self.recorder, "wait_ready", None)
        grace = self.cfg.audio.stall_seconds
        if wait_ready is None:
            return True
        now = time.monotonic()
        deadline = max((now if pressed is None else pressed) + grace, now + FIRST_FRAME_FLOOR_S)
        deadline += LAST_SOUND_WAIT_S
        if abort_if is None:
            if wait_ready(max(0.0, deadline - time.monotonic())):
                return True
        else:
            while True:
                left = deadline - time.monotonic()
                if wait_ready(max(0.0, min(FRAME_WAIT_SLICE_S, left))):
                    return True
                if abort_if():
                    return False
                if left <= 0:
                    break
        with self._lock:
            if self.state != RECORDING:
                return False  # already stopped or cancelled; that path owns the record
            self.state = IDLE
        self._drop_live()
        try:
            self.recorder.stop()
        except Exception:  # noqa: BLE001 - the diagnosis matters more than the disarm
            pass
        self._report_dead_press(grace, claimed=True)
        return False

    def _report_dead_press(self, seconds: float, claimed: bool = False) -> None:
        """A press that never got audio: back to IDLE (unless the caller already moved there),
        a stale mark for the recorder, the error cue, the record, and the idle notice."""
        if not claimed:
            with self._lock:
                if self.state == RECORDING:
                    self.state = IDLE
        self._mark_mic_stale()
        try:
            self.sounds.error()
        except Exception:  # noqa: BLE001 - a dead cue must not cost the diagnosis
            pass
        self._record(self._mic_failure(seconds))
        self._went_idle()  # a press died here: whoever waits on IDLE must hear about it

    def _mic_failure(self, seconds: float) -> dict:
        """The record for a press that heard nothing. Only a microphone macOS says is allowed
        gets the "no sound" text; a refused, undecided or unreadable grant keeps the permission
        hint, which is what a dead press has almost always meant. Before both: a microphone that
        macOS keeps since an earlier recording, which is a known cause (recorder.stuck)."""
        if getattr(self.recorder, "stuck", False):
            return {"status": "error", "code": status.MIC_STUCK, "error": MIC_STUCK_HINT}
        try:
            grant = self.mic_status() if self.mic_status is not None else None
        except Exception:  # noqa: BLE001 - unknown
            grant = None
        if grant == MIC_GRANTED:
            return {"status": "error", "code": status.MIC_NO_SOUND,
                    "error": MIC_NO_SOUND_HINT.format(seconds=seconds)}
        return {"status": "error", "code": status.MIC_PERMISSION,
                "error": MIC_STALL_HINT.format(seconds=seconds)}

    def _mark_mic_stale(self) -> None:
        """A press that heard nothing: have the recorder re-read the device list before its next
        open, so it opens the current default input instead of failing the same way until a
        restart."""
        mark = getattr(self.recorder, "mark_stale", None)
        if mark is None:
            return
        try:
            mark()
        except Exception:  # noqa: BLE001 - a missed reopen hint is not worth a second failure
            pass

    def _silent_for(self) -> float | None:
        """Seconds the mic was open with nothing coming out of it, or None if it looked fine.

        Nothing recorded although the recording had been running long enough that a working mic
        would have produced something. Without this a quick push-to-talk with no Microphone
        grant reports `[empty] nothing heard (0.0s of audio)`, which sends the user to look at
        their diction instead of at System Settings. The press-time `_wait_for_frames` check
        catches most of this first; this stays as the backstop for a stop that lands before that
        check has decided."""
        open_for = getattr(self.recorder, "elapsed_seconds", 0.0)
        if getattr(self.recorder, "seconds_recorded", None) == 0 and open_for >= MIN_MIC_OPEN_SECONDS:
            return round(open_for, 1)
        return None

    def _wait_post_release(self, post_release_ms: float,
                           should_abort: Callable[[], bool] | None = None) -> bool:
        """Keep the armed recording running for `post_release_ms`. False if it ended meanwhile.

        Sliced rather than slept in one go so Esc still cancels inside the buffer: `should_abort`
        and the state are re-read every 25 ms, and a cancel (or the duration cap, which stops the
        recording from its own thread) ends the wait at once. Returning False leaves the
        recording armed on purpose: the caller that asked to abort is the one that ends it.
        Runs on the dispatcher thread, never on the listener thread and never holding the lock
        across a sleep."""
        deadline = self.clock() + post_release_ms / 1000.0
        while True:
            if should_abort is not None and should_abort():
                return False  # Esc, seen on the listener thread before its job could get here
            with self._lock:
                if self.state != RECORDING:
                    return False  # cancelled, capped, or already stopped: that path owns it
            remaining = deadline - self.clock()
            if remaining <= 0:
                return True
            self.sleep(min(POST_RELEASE_SLICE_S, remaining))

    def _stop_recording(self, post_release_ms: float | None = None,
                        should_abort: Callable[[], bool] | None = None) -> None:
        keyup = self.clock()
        if post_release_ms and not self._wait_post_release(post_release_ms, should_abort):
            return
        # Not under the lock. After a release an Esc meanwhile still abandons the recording. After a
        # tap or Done it comes too late, as it always did.
        catch_up = getattr(self.recorder, "catch_up", None)
        if catch_up is not None:
            catch_up(LAST_SOUND_WAIT_S)
            if should_abort is not None and should_abort():
                return
        with self._lock:
            if self.state != RECORDING:
                return
            # Read before stop(): stopping clears the recorder's clock. Whisper would only
            # report an empty transcript here, which reads like a bad take, not a missing grant.
            silent_for = self._silent_for()
            mic_ms = {"mic_open": getattr(self.recorder, "last_open_ms", None),
                      "mic_first_frame": getattr(self.recorder, "last_first_frame_ms", None)}
            interrupted = getattr(self.recorder, "interrupted", "")
            audio = self.recorder.stop()
            if len(audio):
                silent_for = None  # frames arrived after all
            self.state = IDLE if silent_for is not None else PROCESSING
            mode, self._record_mode = self._record_mode, None
            live, self._live_take = self._live_take, None
        if silent_for is not None:
            self._cancel_take(live)
            self._mark_mic_stale()
            try:
                self.sounds.error()
            except Exception:  # noqa: BLE001 - a dead cue must not cost the diagnosis
                pass
            self._record(self._mic_failure(silent_for))
            self._went_idle()  # no worker will run, so this is the only exit back to IDLE
            return

        def work() -> None:
            try:
                # The stop cue rides on the worker on purpose. Nothing between the flip to
                # PROCESSING and the scheduling call below may raise: _guarded refuses to
                # clear PROCESSING, so a failed cue there would wedge every later press.
                try:
                    self.sounds.stop()
                except Exception:  # noqa: BLE001 - a dead cue must not cost the dictation
                    pass
                self.process_audio(audio, mode=mode, mic_ms=mic_ms, live=live, keyup=keyup,
                                   interrupted=interrupted)
            except Exception:  # noqa: BLE001 - best effort: never reach threading.excepthook
                pass
            finally:
                with self._lock:
                    self.state = IDLE
                    self._lock.notify_all()  # wakes anyone in wait_idle()
                self._went_idle()

        try:
            self.run_async(work)
        except Exception:
            # No worker exists, so nobody would ever clear PROCESSING. Own the reset here and
            # let it raise: _guarded's recovery is what announces the idle, once.
            self._cancel_take(live)
            with self._lock:
                self.state = IDLE
                self._lock.notify_all()
            raise

    def _went_idle(self) -> None:
        """Tell whoever is waiting that PROCESSING is over. Outside the lock, and it may not raise.

        It runs on the pipeline thread, which is why the only listener (the auto binding) does
        nothing here but queue a job on its dispatcher."""
        if self.on_idle is None:
            return
        try:
            self.on_idle()
        except Exception:  # noqa: BLE001 - a broken listener must not break the next dictation
            pass

    def _cancel(self) -> None:
        with self._lock:
            if self.state != RECORDING:
                return
            # stop() first, as key-up does: if it raises, the take is still in _live_take
            # and _guarded's recovery cancels it.
            audio = self.recorder.stop()
            live, self._live_take = self._live_take, None
            self.state = IDLE
        self._cancel_take(live)   # Esc throws the background work away at once
        self.sounds.error()
        self._record({"status": "cancelled", "audio_s": round(len(audio) / self.cfg.audio.sample_rate, 3)})

    def _discard(self) -> None:
        with self._lock:
            if self.state != RECORDING:
                return
            self.recorder.stop()   # first, for the same reason as in _cancel
            live, self._live_take = self._live_take, None
            self.state = IDLE
        self._cancel_take(live)

    # ---- transcribe while talking ------------------------------------------------------------

    def set_transcribe_while_talking(self, on: bool) -> None:
        """Turn it on or off from the next recording, with no restart (the Sayso window's switch).
        A recording under way ends as it started: its take holds its own decoder, which stops
        with it when it is turned off here."""
        self.cfg = dataclasses.replace(self.cfg, stt=dataclasses.replace(
            self.cfg.stt, transcribe_while_talking=on))
        if on and self.live is None:
            self.live = make_live(self.cfg, self.transcriber)
        elif not on and self.live is not None:
            live, self.live = self.live, None
            live.retire()

    def _begin_live(self) -> None:
        """Start the background decoding for the recording that just opened, if it is on.
        Never raises and never waits on the background thread: a failure only means the
        dictation is decoded at key-up, as with the setting off."""
        live = self.live
        source = getattr(self.recorder, "blocks_since", None)
        if live is None or source is None:
            return
        try:
            take = live.begin(source, self.cfg.stt.language)
        except Exception:  # noqa: BLE001 - the dictation itself must go on
            return
        if take is None:
            return
        with self._lock:
            if self.state == RECORDING and self._live_take is None and not self._closing:
                self._live_take, take = take, None
        self._cancel_take(take)   # the recording ended, or Sayso quits: nothing to decode for

    def _drop_live(self) -> None:
        with self._lock:
            live, self._live_take = self._live_take, None
        self._cancel_take(live)

    @staticmethod
    def _cancel_take(take) -> None:
        if take is None:
            return
        try:
            take.cancel()
        except Exception:  # noqa: BLE001 - background work is never worth a failure
            pass

    def _keep_audio(self, rec: dict, audio: np.ndarray, sr: int) -> None:
        """Park the wav beside the history line, before the pipeline runs.

        Before, deliberately: the takes worth keeping are the ones whose dictation went wrong,
        including the ones that come back empty, and an exception later must not lose the audio
        that caused it. Best effort like the history write itself: a full disk costs the
        recording, not the dictation."""
        keep = getattr(self.history, "save_audio", None)
        if keep is None:
            return
        try:
            path = keep(audio, sr)
        except Exception:  # noqa: BLE001 - a full or read-only disk must not break dictation
            return
        if path:
            rec["audio_path"] = path

    def _drop_audio(self, rec: dict) -> None:
        """History was turned off after this dictation's recording was saved: no line will name the
        recording, so it goes too."""
        path = rec.pop("audio_path", None)
        remove = getattr(self.history, "remove_recording", None)
        if path and remove is not None:
            remove(path)

    def _record(self, rec: dict) -> dict:
        """Write the dictation's history line and hand the record on. What it says about that is
        for the app (app/state.py) and the terminal, and is in no line: `history_saved` is False
        when no line was written, `history_failed` says that the disk did not take it, and
        `history_mark` is `History.mark` right after."""
        try:
            if self.history.append(rec) is False:   # history is off
                rec["history_saved"] = False
                self._drop_audio(rec)
        except Exception:  # noqa: BLE001 - a full or read-only disk must not break dictation
            rec["history_saved"], rec["history_failed"] = False, True
        mark = getattr(self.history, "mark", None)
        if mark is not None:
            rec["history_mark"] = mark()
            if self.originals is not None and rec.get("status") == "ok":
                self.originals.recorded(rec.get("refined") or "", rec["history_mark"])
        if self.on_record is not None:
            try:
                self.on_record(rec)
            except Exception:  # noqa: BLE001 - a broken printer must not break dictation
                pass
        return rec

    def _finish(self, rec: dict, status: str, t0: float) -> dict:
        rec["status"] = status
        rec["latency_ms"]["total"] = int((self.clock() - t0) * 1000)
        if status == "ok" and rec.get("code") not in REFUSED:
            self.sounds.done()
        elif status != "empty":   # no speech heard is not a failure: the status line says so
            self.sounds.error()   # a refused paste is one: the words are nowhere to be seen
        return self._record(rec)
